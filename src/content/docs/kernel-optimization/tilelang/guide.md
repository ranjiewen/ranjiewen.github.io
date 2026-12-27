---
title: 基于昇腾的高性能 TileLang 算子开发指南
sidebar:
  label: TileLang 算子开发指南
  order: 2
---

2026-12-27 · TileLang · Ascend NPU

本文迁移自本地 [sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu) 工作区的 `docs/developer_guide/tilelang_operator_guide_zh.md`。第 8 节的目录和接口约定适用于该项目。本站补充了第 14.1 节的三个参考仓库。

本文给出在昇腾 NPU 上设计、实现、验证和调优 TileLang 算子的流程。重点是先把算子语义和数据流说明白，再根据目标芯片的编译与性能证据迭代布局和 tile。TileLang、Triton、Ascend C 的能力和约束随版本变化，代码示例应以项目锁定版本及目标 CANN/TileLang 版本为准。

## 1. 先明确目标

开始编码前建立一页算子规格，至少回答以下问题。

| 项目 | 需要记录 |
|---|---|
| 调用场景 | 模型、SGLang 调用位置、Prefill/Decode/训练阶段及调用频率 |
| 数学定义 | 公式、掩码语义、归约顺序、状态更新顺序、量化规则 |
| 输入输出 | shape、dtype、stride、布局、设备、别名/原地行为 |
| 支持范围 | 芯片代际、最小/最大形状、对齐要求、动态维度及明确拒绝条件 |
| 性能目标 | 端到端延迟或吞吐目标、对比基线、生产 shape、工作负载占比 |
| 正确性参考 | 独立 PyTorch 参考、已有后端及容差设定 |

先检查已有公开接口和上游调用。若只替换一个子阶段，应定义可独立验证的边界，避免把模型层包装误当成单个内核的性能收益。

## 2. 判断是否适合 TileLang

TileLang 适合显式描述分块计算、片上数据复用和多阶段流水的算子，例如 GEMM、Attention、归约与融合计算。逐元素小算子、极短 Decode 路径或主要受随机访存限制的操作，TileLang 未必优于现有 Triton、Ascend C 或框架算子。先做基线和瓶颈分析，再决定投入。

在目标环境确认 TileLang 安装、后端选择、编译器版本、目标芯片、可用 dtype/layout/异步搬运能力。不要仅根据 CUDA 示例假设 Ascend 后端支持相同语法、布局或流水行为。用小型 smoke kernel 确认编译、加载、执行和数值结果。

## 3. 从数学分解到数据流

把算子分成输入准备、主计算、归约/状态更新、输出写回几部分。为每个中间张量记录逻辑 shape、dtype、消费者、生命周期和是否可重算。然后判断算子是计算受限、带宽受限、启动受限还是访存延迟受限。

以注意力中的分块矩阵乘为例，可把每个 query tile 对应的计算理解为：循环读取 K/V tile，更新局部 score 与归一化统计量，最后产生输出。这个分解有助于发现全量中间矩阵是否可避免、K/V 是否能复用，以及某个阶段的同步是否必要。

实现前估算数据流量和算术量。对 GEMM 用 FLOPs/字节估算计算强度；对 Gather/Scatter、KV Cache 和 TopK 等算子分别估算有效读写字节和索引开销。理论估算用于判断方向，最终仍以目标卡测量和 profiler 为准。

## 4. 设计 Tile 与片上布局

先定义逻辑坐标，再确定 tile 形状、线程/执行单元映射和片上存储布局。设计时检查以下内容。

- tile 是否足够大以摊薄启动及索引开销，又能否容纳在目标后端的片上资源中。
- 相邻执行单元是否访问相邻地址，矩阵维度是否满足高效搬运和矩阵计算的对齐条件。
- K/V、权重和中间 tile 是否在多个计算阶段中复用，复用收益是否大于保存和同步代价。
- 尾块如何掩码，非对齐 shape 下掩码是否覆盖所有读写，填充值是否符合归约语义。
- 多阶段流水中的 buffer 数、数据依赖和同步位置是否正确，是否存在覆盖尚未消费数据的情况。

避免照搬 GPU 的 warp、shared memory、Tensor Core 或 pipeline 配置。应依据 TileLang Ascend 后端当前支持的 layout/线程映射和生成代码，确认其如何落到 Ascend 的 Cube、Vector、片上缓冲和搬运机制。检查编译报告、生成代码或 profiler，确认预期的矩阵/向量指令、搬运合并、流水和资源占用确实出现。

### 4.1 Tile 选择方法

从工作负载 shape 列表出发，而不是只调一个大方阵。至少分别看小 batch、大 M/N、长 K、尾块比例高、低延迟 Decode 等场景。对每个候选配置先列出 tile 数量、尾块浪费、每个 tile 的读写字节和中间值大小，再在 NPU 上验证。Tile 大小不是越大越好，过大会减少可并行 tile 数并增加片上占用。

对 GEMM，分别扫描 `BLOCK_M/BLOCK_N/BLOCK_K`。`BLOCK_M/N` 决定输出 tile 数与复用，`BLOCK_K` 决定循环次数、搬运粒度和累加器寿命。每次只改一维，记录 Cube 利用率、计算时间和尾块代价。对 M 或 N 很小的矩阵，传统二维 tile 可能并行度不足，可评估 split-K 或更小 tile。Split-K 增加部分和写回与归约成本，必须同时测确定性归约和原子归约的正确性、重复运行误差与耗时。

对归约类算子，先确定归约维是否能在一个 tile 内完成。长维度可分层归约，第一阶段写 partial sums，第二阶段合并。要计算额外的中间读写和启动成本，避免只看到单个阶段变快。对带宽受限算子，优先检查合并搬运、重复读写、dtype 转换和融合是否减少了 GM 流量。

## 5. 高性能实现模式

以下模式是设计检查点。必须在当前 TileLang Ascend 后端与芯片上确认 API、布局和性能，不构成通用性能保证。

### 5.1 GEMM 与 Batch GEMM

1. 先实现容易验证的基础 tile，明确 A/B 的转置、stride、累加类型和尾块处理。
2. 让输入 tile 尽量复用，避免每个输出 tile 对相同输入重复从 GM 读取。
3. 再尝试多阶段搬运流水。先确认 buffer 生命周期、读写依赖和同步，然后检查 profiler 中搬运与计算是否实际重叠。
4. 大规模规则矩阵可测试 persistent grid 和 swizzle。Persistent 任务调度可以减少调度开销或改善局部性，但不适合所有 shape。按目标芯片比较 row-major、分组和蛇形等映射下的缓存命中与负载均衡。
5. 根据输入/输出 dtype 单独调累加精度和 epilogue。Bias、激活或量化只有在减少全局中间流量且没有明显降低 Cube/Vector 并行度时才融合。
6. M/N/K 不能整除 tile 时，验证掩码和性能。支持范围应与测试覆盖一致。

Batch GEMM 还要根据 batch 是否独立、矩阵大小是否一致来选择 grid 映射。小矩阵批量较大时，启动与每个矩阵的 tile 数可能比算术吞吐更关键。不能只用单个大 GEMM 的性能推断 Batch GEMM。

### 5.2 Flash Attention

Flash Attention 的关键是在线 Softmax 与分块复用，不生成完整的 `QK^T` 和概率矩阵。对一个 Q tile，迭代 K/V tile，逐块更新行最大值 `m`、归一化分母 `l` 和加权输出累加器 `acc`：

```text
m_new   = max(m, rowmax(S))
alpha   = exp(m - m_new)
P       = exp(S - m_new)
l_new   = alpha * l + rowsum(P)
acc_new = alpha * acc + P @ V
O       = acc / l
```

`S` 包含缩放和适用的 mask。实际实现要把 causal/变长边界正确编码进掩码，并处理全屏蔽行。`BLOCK_Q`、`BLOCK_KV` 与 head dimension 共同决定计算 tile、数据复用和片上占用。MHA、GQA/MQA、Prefill、Decode 的并行度和 KV 复用形态不同，通常需要不同的 tiling 或调度策略。

不要为了“单 kernel”而无条件融合预处理或反向阶段。若某项计算会在不同分区被重复执行，重复工作量可能大于少一次 launch 的收益。反向注意力要明确 dQ/dK/dV 的写入所有权、partial gradient 累加精度和 atomic 的非确定性，并测量预处理独立启动与融合方案。

### 5.3 Norm、逐元素与量化

RMSNorm/LayerNorm 适合按行或行组处理。根据 hidden size 和 batch 选每个 program 的行数，避免行数太少导致 NPU 空闲，也避免行数过多造成 Vector 寄存器或 UB 压力。Norm 的统计量要用参考语义规定的累加类型，检查非对齐 hidden size 和尾部 mask。RMSNorm 可融合 weight、bias 或残差，但需确认融合后 GM 往返减少且并行度没有明显下降。

逐元素与量化算子通常按有效带宽判断。用逻辑读写字节除以实测时间估算有效带宽，并与设备可达到的带宽水平比较。融合量化时把 scale 的计算粒度、scale 输出布局、舍入和饱和规则一并验证。SIMT 与显式 SIMD 等模式需要在相同 shape、dtype 和编译选项下直接比较，不能以代码更显式推断更快。

### 5.4 稀疏与不规则访存

稀疏 Attention、TopK、Gather/Scatter 和 KV Cache 操作受索引生成、访存合并、负载偏斜与原子冲突影响。先绘制每个 tile 实际读取的地址范围，检查相邻 lane 的访问合并和专家/序列分布。对稀疏度变化明显的场景，覆盖稀疏度和负载倾斜的 benchmark。将索引准备与主体 kernel 融合前，比较复用机会与额外寄存器/同步开销。

## 6. 具体调优与分析步骤

建立如下实验记录，每个配置一行，避免只保存“最快参数”。

| 配置 | 记录项 |
|---|---|
| 工作负载 | M/N/K 或 Q/KV/head_dim、batch、稀疏度、dtype、布局 |
| 调度 | tile shape、grid、swizzle、persistent 设置、流水级数、buffer 版本 |
| 编译 | TileLang commit/version、后端 target、芯片架构、CANN/Bisheng 版本和编译选项 |
| 结果 | 编译耗时、稳态延迟、吞吐/有效带宽、重复次数、中位数及波动 |
| 诊断 | Cube/Vector 利用率、GM/片上搬运、同步等待、spill/资源占用、launch 数 |

推荐按此顺序做优化：

1. 复现 torch_native 和当前生产后端基线，确认测量噪声范围。
2. 用 profiler 定位瓶颈，判断时间主要在 Cube、Vector、搬运、同步还是启动。
3. 先调整数据复用和访存，再调整 tile 与任务映射。
4. 在基础版本稳定后测试流水和 persistent 调度。
5. 最后尝试融合、低精度或 split-K，并重新跑完整精度矩阵。
6. 用生产 shape 集而不是一个最大 shape 汇总结果。对每项性能变化同时报告绝对时间和相对基线变化。

每轮只改变一个主要因素。若同时改 tile、流水和 dtype，即使更快也很难知道原因，之后也难以回归定位。保留可复现的编译配置和 profiler 原始结果，并确保比较双方处在相同的频率、并发和缓存状态。

## 7. 数据类型与数值稳定性

为输入、乘法、累加和输出分别指定 dtype。低精度输入常配合更高精度累加，但最终方案由参考精度、性能和后端支持共同决定。对 Softmax、Norm、长归约、递推状态和量化运算，明确最大值/缩放因子、累加次序、epsilon、舍入、饱和和 NaN/Inf 处理语义。

容差不能只为通过测试而放宽。应覆盖不同长度、不同幅值、零值、极大/极小值及随机种子，并统计最大绝对误差、相对误差或适用的归一化误差。对累积计算还要检查误差是否随序列长度增长。

## 8. 实现与仓库集成

沿用仓库统一的算子贡献流程，具体公共入口和测试要求见[贡献指南](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/contribution_guide_zh.md)。推荐把 TileLang kernel、Python wrapper、公开接口、独立参考实现、测试和双语 API 文档分别放到对应位置。

Wrapper 在 launch 前检查设备、dtype、rank、shape、stride、对齐条件和架构支持。错误提示说明实际值和限制。不要在 kernel 中依赖未声明的 host 状态或隐式 stream 行为。编译缓存 key 应包含影响生成代码的静态参数和目标配置，避免不同 shape/dtype/架构误用同一产物。

核心接口示意如下，具体装饰器和 DSL API 按项目所用 TileLang 版本调整。

```python
def example_op(x, *, impl="auto"):
    # Validate public input contract, then dispatch through project registry.
    ...


def example_op_tilelang(x):
    # Build/lookup a TileLang specialization and launch on the current stream.
    ...
```

公开接口应保持语义稳定，`impl="auto"` 的实际默认后端要在文档中写明。若 TileLang 只支持特定芯片或输入范围，应在注册层或 wrapper 中明确声明，不要让用户在设备执行阶段才遇到不透明编译错误。

## 9. 正确性验证矩阵

对照独立 PyTorch 实现和至少一个现有后端。测试包含真实生产调用 shape 和边界情况。

| 类别 | 例子 |
|---|---|
| Shape | 最小输入、典型生产形状、非对齐维度、tile 尾块、长序列/大 batch |
| dtype | 每个声明支持的 dtype，检查输出 dtype 和累加精度 |
| 布局 | 连续输入、支持的非连续输入、不同 stride；不支持时验证清晰报错 |
| 参数 | mask、因果模式、量化配置、不同 head/dimension 组合 |
| 数值 | 零值、随机值、幅值跨度、NaN/Inf（若语义定义）、长归约误差 |
| 状态 | 缓存写入、原地更新、重复调用、流/图捕获场景（若支持） |

执行顺序为先编译 smoke，再运行单测和精度矩阵，最后跑性能。测试必须通过公开接口调用，确保注册、架构选择、编译缓存和 wrapper 检查都被覆盖。项目现有 `check_accuracy` 和 `check_performance` 测试模式可参考贡献指南及 `tests/python/README.md`。

## 10. 性能调优闭环

### 10.1 建立可复现基线

固定芯片型号、CANN/驱动、PyTorch/torch_npu、TileLang/编译器版本、频率策略、进程数和输入。分别记录预热、编译时间、稳态 kernel latency、端到端 latency 和吞吐。编译时间不应混入稳态执行时间，除非用户实际工作负载包含首次编译。

### 10.2 先定位，再改参数

一次只改变一类因素，保留可复现的配置与结果。

1. 检查 kernel 是否为瓶颈，确认调用频率与输入分布。
2. 查看 NPU profiler 的执行时间、Cube/Vector 利用率、搬运时间、等待/空泡、内存流量和 launch 数。
3. 先消除多余中间张量、重复加载、过多启动和不必要同步。
4. 再搜索 tile 形状、流水深度、并行映射、融合边界和 dtype。
5. 在目标芯片和生产 shape 上做多轮测量，报告中位数/分位数及波动。

若增加流水深度后耗时变长，检查片上资源占用、并发度下降及同步成本。若大 tile 变慢，检查尾块浪费、寄存器/缓冲压力和可驻留任务数。若融合后变慢，检查融合是否导致并行度下降、访存不合并或资源溢出。不要只报告最佳单次结果。

建议性能表至少包含：算子、输入 shape、dtype、芯片、软件栈、基线实现、TileLang 配置、延迟/吞吐、重复次数、性能变化和 profiler 观察。对性能回归要说明阈值与可复现方式。

## 11. 上线前检查

- [ ] 数学语义、参数、输入输出约束和架构范围已写清楚。
- [ ] 独立参考实现及多个后端的精度对比通过。
- [ ] 覆盖生产 shape、边界 shape、尾块、dtype 和参数分支。
- [ ] 编译缓存与 stream 使用符合项目运行时约定。
- [ ] profiler 证据支持所选 tile、布局和流水设计。
- [ ] 性能数据在相同条件下与基线比较，说明波动和测量方法。
- [ ] 公开接口、注册、导出和中英文 API 文档同步更新。
- [ ] 代码风格检查及目标环境构建通过，PR 附上环境和结果。

## 12. 常见问题排查

| 现象 | 优先检查 |
|---|---|
| TileLang 与参考结果只在尾块不一致 | mask、边界索引、padding 值、尾块归约有效元素数量 |
| 长序列误差变大 | 累加 dtype、归约顺序、状态传播精度、分块边界条件 |
| 单测通过但集成失败 | 公共注册、默认 impl、架构声明、编译缓存 key、当前 stream |
| 设备利用率低 | 并行任务数量、访存合并、tile 复用、Cube/Vector 分工、同步空泡 |
| 大 shape 变慢或 OOM | tile 与 pipeline 资源占用、临时张量、同时存活 buffer、分块策略 |
| 性能结果不稳定 | 预热、频率、并发作业、温度、编译缓存和计时范围 |

## 13. DeepInfer 在 Ascend 950 上的 TileLang 实践

以下案例来自 DeepInfer 提交 [7008148](https://github.com/deepseek-ai/DeepInfer/tree/700814822b63fd04b73146b7deb346380cd90351)，其 `requirements.txt` 固定了 `tilelang==0.1.15`。源码路径相对 DeepInfer 仓库。移植到本仓库时，先核对实际安装版本和生成代码，再复用调度参数。

### 13.1 从调用点确认实际后端

从 `deepinfer/platform.py` 的 `tilelang_ops_backend="asc"` 开始，沿 `deepinfer/model_executor/layers/tilelang_ops/` 下的公共函数追到 `asc/`。例如 [state_cache.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/state_cache.py) 中的 `select_state_slice` 先用形状调用 `ops.select_state_slice_tl`，再传入两个张量和位置启动 kernel。[asc/state_cache.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py) 使用 `import tilelang.ascend.language as T`。定位性能问题时，记录实际加载的模块路径和 profiler 中的 kernel 名，避免把其他后端或库调用的耗时算到这个实现上。

|参数|状态缓存案例中的处理|迁移时的判断依据|
|---|---|---|
|两个环形缓冲区的容量、层数、特征宽度|作为 JIT 工厂参数|影响任务数、取模和 UB 大小|
|层步长、token 步长|用 int64 的 `T.dynamic` 和 `T.StridedTensor` 描述，末维步长为 1|允许带 padding 的视图，按张量元素计算步长|
|窗口结束位置|运行时 `T.int32` 标量|每步变化的位置无需逐值特化|
|输出|调用方预分配，`out_idx=None`，原地写入|测试要检查目标缓冲区及未写区域|

源码对两个层步长使用 `T.assume(stride % 32 == 0)`。这里数据是 uint8，32 个元素正好是 32 字节。迁移到其他 dtype 时重新推导对齐条件，并在 wrapper 校验或回退。`T.assume` 是编译前提，不能替代运行时检查。

### 13.2 环形状态缓存的任务划分与 UB 流水

设存储容量为 C，推理窗口为 W，窗口右端点为 E（不含），要求 0 < W ≤ C。将层和窗口内 token 展平为 `num_layers * W` 个任务，使用 `tile_kernels.get_num_vec_cores()` 获取向量核数。每个任务搬一行，按逻辑位置分别映射两个环。下面是用于核对索引的 Python 参考逻辑。

```python
for i in range(W):
    pos = E - W + i
    state_tensor[:, pos % W, :] = state_cache[:, pos % C, :]
```

例如 C=8、W=4、E=10，源槽为 6、7、0、1，目标槽为 2、3、0、1。若直接按 0、1、2、3 写入，数据内容看似齐全，下一步按逻辑位置读取时却会错位。测试应给每层每个槽填不同值，并与独立参考逐字节比较。只做读写往返可能漏掉两个方向共有的索引错误。

该实现将 uint8 行宽补齐到 32 的倍数 B，按 `min(8, (240 * 1024) // B)` 选流水级数，低于 2 触发断言。它用 `T.annotate_buffer_versions` 标记 UB 版本数，并给 `T.Persistent` 传相同的 `num_stages`。两个方向的 `T.copy` 都只搬有效宽度。以 32768 字节一行为例，预算允许 7 级，共 224 KiB。240 KiB 是此实现的预算，增加转换或规约缓冲后应重新计算。若两级都放不下，可沿特征维切块并单测尾块。

调优时固定输入和任务数，比较容量允许的 2、4 及最大级数，记录稳态带宽和编译产物的 UB 占用。源码还关闭了部分编译检查和共享内存复用。移植时先用默认配置验证，再逐项对照。关闭竞争检查前，应证明各任务写入的层和槽互不重叠，且源、目标没有危险别名。

### 13.3 分页 KV 读取先判断目标区间能否合并

[asc/load_paged_kv_cache.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/load_paged_kv_cache.py) 将段数、总长度和块数设为动态值。其批量读取分支按以下条件选择写回方式。

1. 批次必须装满且包含多个段。每段从页内第 0 行开始，长度等于整页。
2. 第 i 段的目标起始行必须等于首段目标行加上 `i * block_size`。物理源页可以离散，仍按各自页号读取，在 UB 中组织连续输出。
3. 遇到半页、目标空洞或不足一批时，退回逐段处理。不要将相邻目标地址推断为相邻源地址。

例如页长 16，源页 9 和 2 分别写到目标行 32 和 48，满足整页条件时可合并。将第二段起点改为 49 就必须保留第 48 行。测试可先用哨兵填充输出，同时比较 value 和 scale，覆盖零填充页及最后一个短批次。性能报告同时给出合并命中率、有效搬运字节和耗时，分别测连续整页与线上碎片分布。

### 13.4 在框架中复现和验收

在已配置 Ascend 后端的 DeepInfer 仓库根目录运行状态缓存回归。先查测试收集与跳过情况，再确认 profiler 中实际执行的是 Ascend kernel。

```bash
python -m pytest -q -rs tests/worker/test_state_cache_ops.py
```

结合 `select_state_slice_ref` 补测窗口跨界、不同容量、带 padding 的层步长和非 32 倍数特征宽度。对动态参数连续改变位置和步长，观察是否发生重复编译。将首次 JIT、预热后单算子、框架端到端耗时分开记录。若单算子加速但框架收益小，优先检查调用前后的连续化拷贝、临时分配及元数据构造。

## 14. 参考仓库与开发资料

### 14.1 按开发任务选择仓库

| 想解决的问题 | 参考仓库 | 建议从哪里读起 |
| --- | --- | --- |
| 如何在昇腾上验证一个新算子？ | [CANN / ops-tilelang](https://gitcode.com/cann/ops-tilelang) | 从 `tests/engram/` 的 PyTorch 参考和测试用例入手，再看 `tests/testing/` 如何生成参数、比较数值和测量性能。 |
| 如何对照不同后端的量化实现？ | [DeepSeek / TileKernels](https://github.com/deepseek-ai/TileKernels) | 从 `tests/quant/test_per_token_cast.py` 追到算子入口。切换 NVIDIA 和 Ascend 950 环境时，先核对该算子支持的类型、布局与后端，再比较精度和性能。 |
| 如何让接口、测试和基准使用同一份规格？ | [TileAI / TileOPs](https://github.com/tile-ai/TileOPs/tree/main) | 打开 `src/tileops/manifest/`，选一个算子，沿 `workloads` 查看形状与类型，再按 `source` 找到实现、测试和基准。 |

以第 5.3 节的量化为例，可以先写出每个 token 的缩放规则与舍入方式，再列出全零输入、极值和尾块用例。比较仓库中的实现时，先确认这些用例的预期结果一致，再比较同一设备上的耗时。

### 14.2 sgl-kernel-npu 与 TileLang 开发资料

- [仓库算子贡献指南](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/contribution_guide_zh.md)
- [Ascend C 算子教程](https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/developer_guide/ascendc_operator_tutorial_zh.md)，用于理解项目包装、测试和架构声明惯例
- [TileLang Ascend 950 Backend README](https://github.com/tile-ai/tilelang/blob/main/tilelang/ascend/README.md)，查阅当前安装、编译和缓存说明
- [TileLang Ascend Examples](https://github.com/tile-ai/tilelang/tree/main/examples/ascend)，从 GEMM、Split-K GEMM、Vector Add、RMSNorm 和 FP8 quantization 开始
- [TileLang Ascend Flash Attention README](https://github.com/tile-ai/tilelang/tree/main/examples/ascend/flash_attention)，阅读 MHA/GQA 前向、GQA 反向、分阶段流水、限制和结果
- [TileLang Ascend GEMM example](https://github.com/tile-ai/tilelang/blob/main/examples/ascend/example_gemm.py)，查看 persistent tile、swizzle、分阶段计算和混合核 epilogue
- [TileLang Ascend Flash Attention core](https://github.com/tile-ai/tilelang/blob/main/examples/ascend/flash_attention/core.py)，查看在线 Softmax 和 forward tiling
- [TileLang Ascend GQA backward core](https://github.com/tile-ai/tilelang/blob/main/examples/ascend/flash_attention/core_bwd.py)，查看 Delta 预处理、分阶段调度与梯度累加路径
- [TileLang Ascend test suite](https://github.com/tile-ai/tilelang/tree/main/testing/ascend)，查阅后端功能及编译回归测试
- [TileLang GitHub](https://github.com/tile-ai/tilelang)，核对版本、API 和后端变化

官方示例会更新。性能数据只适用于其注明的芯片、输入和软件环境，不能直接外推到sgl-kernel-npu 的目标卡。当前官方 Ascend 示例文档注明 Ascend 950/dav-3510；在其他代际上使用前应先验证后端支持、编译产物和目标设备性能。
