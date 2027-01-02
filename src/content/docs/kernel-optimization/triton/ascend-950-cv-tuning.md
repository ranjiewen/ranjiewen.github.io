---
title: Triton Ascend 950 CV 算子 · 矩阵分块、融合边界与流水调优
description: 从 Matmul、Bias、SiLU 的基线出发，分析 DynamicCV 回退、跨块 RMSNorm、FlashAttention 和 Paged KV。
sidebar:
  label: 950 CV 调优
  order: 50
---

当一次输出既需要 Cube 矩阵乘，又依赖 Vector 上的非线性、归约或重排时，先画出数据依赖。**判断能否融合的关键是当前 tile 是否已经拿到生成最终结果所需的全部数据。** 只有向量阶段时，参见 [VV 调优指南](../ascend-950-vv-tuning/)。

范围为 Ascend 950PR / 950DT、常规 Triton Ascend 编译路径，参考 [a5dffc25 的 CV 指南][cv]。以下给出可复核的计算预算和候选实验，未在 950 上实测。旧版后端编译开关可能不同。

## 1. 常见 CV 算子与依赖关系

| 算子 | Cube 输入和输出 | Vector 操作与最终输出 | 最小完整依赖 |
| --- | --- | --- | --- |
| GEMM + Bias + SiLU | A[M,K] × B[K,N] → C[M,N] | 加 b[N]，SiLU → Y[M,N] | 每个元素完成 K 累加 |
| 量化 GEMM | 量化 A、B → 分块累加值 | 合并 scale、偏置、转换类型 | 若 scale 随 K 组变化，每组先还原数值再累加 |
| GEMM + SwiGLU | A[M,K] × W[K,2N] → gate、up | SiLU(gate) × up → Y[M,N] | 两个分支的对应列同时就绪 |
| GEMM + RMSNorm | A[M,K] × B[K,N] → X[M,N] | 每行求平方和，乘逆均方根与 γ[N] | 全部有效 N 列的统计量 |
| FlashAttention | QKᵀ → S，PV → O | mask、在线 Softmax、缩放旧输出 | 同一 Q 行累计所有有效 KV 块 |
| MoE Grouped GEMM | 各专家 Aᵢ[Mᵢ,K] × Wᵢ[K,N] | 路由加权、散射、合并 | 多个专家可能写同一 token，必须明确归并者 |

以矩阵乘后接 SiLU 为例，下面表示**数据依赖**。实际是否直通 UB、是否拆成两个 AIV 任务，需要看编译结果。950 的 1:2 混合配置允许一个 AIC 与两个 AIV 协作，不能由 Python 中出现两段循环直接推断绑定成功。

```text
A[BM,BK] + B[BK,BN]  ← 每轮从 GM 经 L1 送入 L0A/L0B
          │
          ▼
AIC   tl.dot × ceil(K/BK) → L0C FP32 acc[BM,BN]
          │ K 完成，候选通路为 Fixpipe → UB
          ├─ AIV 分片 0 [BM/2,BN] + bias[BN] → SiLU → Y 上半块
          └─ AIV 分片 1 [BM/2,BN] + bias[BN] → SiLU → Y 下半块
```

沿 M 切可保持每行的列范围完整。若 BM 很小，另一半可能全是尾行。沿 N 切也适合逐元素操作，但遇到 RMSNorm 需要跨片交换统计量。先问依赖在哪一维，再决定分片方向。

## 2. 开箱性能与常见问题

### 2.1 建立可解释的基线

同一精度下记录四组结果。A 是厂商或框架 GEMM，作为矩阵乘参照。B 是 GEMM 加独立后处理，作为完整业务对照。C 是 Triton 只做 GEMM，隔离主循环。D 是同样分块的 Triton 融合版。**融合收益用 B 与 D 比，C 与 D 显示追加后处理的代价。** 若厂商有等价融合接口，再单独增加一组。

| 现象 | 最先排查 | 区分方法 |
| --- | --- | --- |
| C 已慢于 A | 布局、分块、尾波或重复装载 | 去掉转置复制，比较相同 B 布局与相同输出 dtype |
| C 接近 A，D 慢于 B | 后处理很重、跨核等待、额外 workspace | 逐步加 Bias、SiLU，记录每次新增的等待与写回 |
| 大 M 有收益，小 M 退化 | 独立输出块少，尾行比例高 | 固定 N/K，仅改变 M 和 BM |
| 长序列越长越慢 | 分块导致中间结果溢出片上，或因果负载不均 | 对比单块、多块、因果和非因果四条时间线 |
| 调了流水参数几乎没变化 | 选项未生效、自动回退或循环太短 | 核对编译元数据与 IR，再测更长 K 循环 |

### 2.2 最小对照脚本

保存为 `cv_silu.py`。连续 BF16 A、B，FP32 bias，FP32 累加，最后一次转 BF16。C 和 D 共用主循环。参考结果用 FP32 输入，另需确认设备的 FP32 矩阵乘精度模式。示例用较小且按 K 缩放的随机数，容差仅适用于初筛。

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu

@triton.jit
def mm_post(A, B, Bias, Y, M: tl.constexpr, N: tl.constexpr,
            K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
            BK: tl.constexpr, FUSED: tl.constexpr):
    pid = tl.program_id(0)
    nt = tl.cdiv(N, BN)
    i = (pid // nt) * BM + tl.arange(0, BM)
    j = (pid % nt) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(0, tl.cdiv(K, BK)):
        k = t * BK + tl.arange(0, BK)
        a = tl.load(A + i[:, None]*K + k[None, :],
                    mask=(i[:, None] < M) & (k[None, :] < K), other=0.)
        b = tl.load(B + k[:, None]*N + j[None, :],
                    mask=(k[:, None] < K) & (j[None, :] < N), other=0.)
        acc = tl.dot(a, b, acc)
    if FUSED:
        z = acc + tl.load(Bias + j, mask=j < N, other=0.)[None, :]
        acc = z * tl.sigmoid(z)
    tl.store(Y + i[:, None]*N + j[None, :], acc.to(tl.bfloat16),
             mask=(i[:, None] < M) & (j[None, :] < N))

torch.manual_seed(7)
m, n, k = 512, 1024, 1024
a = torch.randn((m, k), device="npu", dtype=torch.bfloat16) / k**0.5
b = torch.randn((k, n), device="npu", dtype=a.dtype)
bias = torch.randn((n,), device="npu", dtype=torch.float32)
y = a.new_empty((m, n))
base = a.float() @ b.float()
for fused in [False, True]:
    ref = torch.nn.functional.silu(base + bias) if fused else base
    for bm, bn, bk in [(64, 64, 64), (128, 128, 64)]:
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        def run():
            mm_post[grid](a, b, bias, y, m, n, k, bm, bn, bk, fused)
        y.fill_(float("nan"))
        run()
        torch.testing.assert_close(y.float(), ref, rtol=0.02, atol=0.01)
        ms = do_bench_npu(run, warmup=5, active=30)
        print(fused, bm, bn, bk, ms, "ms", 2*m*n*k/(ms*1e9), "TFLOP/s")
```

[do_bench_npu][bench] 返回设备平均毫秒。这里的 TFLOP/s 只按矩阵乘折算，分母包含整个 kernel。业务基线可用 `torch.nn.functional.silu((a @ b).float() + bias).bfloat16()`，该路径先舍入一次 BF16，需要单列误差。严格比较同舍入语义时，让分离路径也写出 FP32 中间量，或在融合路径相同位置插入 BF16 舍入。多 kernel 的端到端结果另用预热后同步计时，计入重排与分配。

### 2.3 先算分块是否值得测

对脚本形状，64×64 输出块有 8×16=128 个独立 program，128×128 只有 4×8=32 个。若 M 改成 16，后者只剩 8 个块，每块仅 1/8 行有效。实际核数以设备为准。令 P 为可用 AIC 数，T 为输出块数，等时块假设下尾波利用率估计为 `T / (ceil(T/P) × P)`，它没有计入块内 padding。

取 BM=BN=128、BK=64，按 BF16 输入、FP32 累加估算各级资源，分开核算。

| 位置 | 单份预算 | 增大分块的影响 |
| --- | --- | --- |
| A/B 输入 | 2×BK×(BM+BN) = 32 KiB | 两级输入驻留约 64 KiB，另算布局对齐与 L1 复用 |
| L0C | 4×BM×BN = 64 KiB | 256×256 已占满 950 的 256 KiB 物理容量，不能再假设可放两份 |
| 单个 AIV 的 UB | 假设沿 M 对半切，FP32 半块 32 KiB，BF16 输出 16 KiB | 再计 bias、sigmoid 临时量、布局转换和多缓冲副本 |

每个完整 K 块做 2×128×128×64 次浮点操作，仅对当轮 A/B 输入折算为 64 FLOP/B。融合消除的中间读写上限按一次写、一次读计算，脚本形状在 BF16 中间量下为 2 MiB，FP32 下为 4 MiB。缓存命中、额外工作区、同步和分块变化都会影响实测，不能由字节数直接推导加速比。

## 3. 调优实验与调试手段

### 3.1 从主循环到 950 DynamicCV

1. **固定后处理，先调矩阵乘**。候选 BM、BN 各取 64、128，BK 取 32、64、128。先过滤容量和明显空转组合。小 M 优先减 BM，再试减 BN。增大 BK 通常减少循环次数，但不改变输出块数量。对比 M 方向相邻块复用 B 和 N 方向相邻块复用 A，两种映射保持算术量相同。
2. **确定后处理位置**。Bias 与 SiLU 在 K 完成后执行一次。对照整块后处理与 [教程中的 extract_slice][mm] 按行分片。尾块必须给每个子片重新计算行号和输出 mask。不要在 K 循环内重复加 bias。
3. **判断自动流水是否生效**。该版本 [DynamicCV][dyn] 在目标 950 常规路径默认尝试开启。固定分块，依次测默认与 `enable_dynamic_cv_pipeline=False`，必要时显式设 True。编译成功也可能发生回退。检查 [后端处理逻辑][compiler] 中的 `triton_ascend.dynamic_cv_pipeline.rc`、最终 metadata 与调试输出。优化生效会接管部分混合调度、工作区和同步选项，回退时恢复原值。
4. **再试手工参数**。在关闭 DynamicCV 的对照组里，先比较 `enable_auto_bind_sub_block` 默认与显式开启，再单独比较 `multibuffer`。仅实际存在 GM workspace 时才研究 `set_workspace_multibuffer`。它控制工作区槽位，与 UB 双缓冲分开。不要直接关闭同步消除等待。选项支持范围见 [编译参数表][opts]。

理想情况下，独立输出块的稳态节拍接近搬入、Cube、跨核交接、Vector 和写回中最慢的一段。首块填充、尾块排空和同一块的数据依赖仍然存在。若只测一个输出块，几乎看不到跨块重叠收益。

### 3.2 跨块归约和 Attention 的处理

**Matmul + RMSNorm。** 假设 N=4096、BN=128，每行有 32 个部分平方和。每个 tile 单独归一化将改变数学定义。可让一个 program 顺序处理所有列并保存或重算 X，也可用第一阶段写 X 与 FP32 partial[M,32]，第二阶段按行合并后归一化。若每行全部 FP32 X 同时驻留，BM=64 时光 X 就有 1 MiB。比较分阶段与重算时，前者计入 X 的写回和重读，后者计入第二遍 GEMM。选择 BF16 存 X 时要明确平方和基于舍入前还是舍入后的数值。

**FlashAttention。** 固定 Q[BQ,D]，遍历 K[BK,D]、V[BK,Dv]。以下状态按行维护，初始化 m 为负无穷、l 和 O 为零。O 是未归一化的 FP32 分子。

```text
Cube    S[BQ,BK] = Q @ Kᵀ
Vector  S = mask(S × scale)                   无效列为负无穷
        m' = max(m, rowmax(S))                [BQ]
        α = exp(m − m')                       [BQ]
        P = exp(S − m'[:,None])               [BQ,BK]
        l' = α × l + rowsum(P)                 [BQ]
Cube    U = cast(P) @ V                       [BQ,Dv]
Vector  O' = α[:,None] × O + U                [BQ,Dv]
        所有块结束后输出 O / l[:,None]
```

某一行本块全被屏蔽时保持该行旧状态，避免计算负无穷减负无穷。最终 l 为零时按接口处理。先测非因果单块，再测多块、对角线 mask、非整页尾部。若首块正确而后续漂移，逐块核对 m、l、α 和 O，尤其检查旧分子是否也乘了 α。

**Paged KV 与稀疏选择。** 若输入为逻辑 token t，先算 `page_table[batch, t // page_size] * page_size + t % page_size`。若已给物理 slot 则直接使用。按 head 和真实 stride 取 K/V，负索引要在读页表前屏蔽。连续块可按区间搬运，跨页要拆段。随机 token 先比较原序 gather 与按页聚集，保持 K/V 配对、原始位置 mask 与偏置一致。分别测地址解析、搬运、QK、Softmax、PV，防止把离散访存慢误判为矩阵乘慢。

### 3.3 采集、定位和验收

将脚本固定到一个 shape 和一个配置。单算子采集时去掉 do_bench_npu 与打印，保留 run()、同步和校验。在独立进程运行 [调试导出][debug] 和 [上板采集][prof]。

```bash
python3 cv_silu.py
TRITON_DEBUG=1 TRITON_ALWAYS_COMPILE=1 python3 cv_silu.py
msprof op --kernel-name=mm_post --output=./prof-cv python3 cv_silu.py
```

| 证据 | 下一次改动 | 如何证伪 |
| --- | --- | --- |
| OpBasicInfo.csv 任务时间高，Block Dim 小 | 增加独立输出块 | 若逻辑块已足够，核对 auto-blockify 和尾波，避免盲目扩大 grid |
| PipeUtilization.csv 中 AIC 忙，AIV 等待 | 优先查矩阵分块、K 循环和布局 | 去掉 SiLU 后仍慢，继续查主循环 |
| AIV 忙，Cube 间歇停顿 | 分片后处理，缩短 FP32 临时量生命周期 | 若 Vector 时间下降但总时间不变，查交接与写回 |
| 两侧都有长空洞 | 看时间线中的搬运、依赖与额外 GM 中转 | 比较默认和关闭 DynamicCV 的 IR、workspace、实际任务时间 |

各流水计数可能同时增加，不能把 AIC 和 AIV 时间相加当作加速空间。仿真可查指令依赖，吞吐结论以真机为准。精度用例至少加 (M,N,K)=(17,129,65)、K 尾块、零输入非零 bias、极负激活和相同输入重复执行。对 K 很大的矩阵检查偏移乘法是否要先转 64 位。

| 用例 | BM/BN/BK | DynamicCV 实际状态 | A/B/C/D 设备 µs | 端到端 µs | workspace / 最大误差 |
| --- | --- | --- | --- | --- | --- |
| 512×1024×1024 | 128/128/64 | 待核对 | 待测 | 待测 | 待测 |
| 16×1024×1024 | 64/64/64 | 待核对 | 待测 | 待测 | 待测 |

## 4. 高性能实现参考

- [Ascend Matmul 教程][mm] 的 matmul_kernel 展示 K 累加、半块切片和激活写回。示例写 FP16，迁到 BF16 时要同步改输入、输出及参考精度。
- [Fused Attention 教程][fa] 的 _attn_fwd_inner 展示在线归约和大 HEAD_DIM 时的输出分片。重点比较普通路径与分片路径的临时量及读写，源码中的阈值只适用于相应实现。
- [Decode Grouped Attention](https://github.com/Ascend/triton-ascend-ops/blob/main/tutorial/best_practice/002-decode_grouped_attention.py) 可对照短 Q、离散 KV 与分组复用。先核对输入索引含义，再移植。
- [Ascend 调优指南第 6、7 章][perf] 和 [CANNBot Skills](https://gitcode.com/cann/cannbot-skills) 可用于组织对照实验。参考代码的形状、芯片和编译版本与本机不同，不能直接引用为 950 性能排名。

[perf]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/programming_guide/performance.md
[cv]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/programming_guide/cv_fusion_operator.md
[opts]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/environment_variable_and_compiler_options_reference.md
[dyn]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/architecture_design_and_core_features.md#dynamic-cv-pipeline
[compiler]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py#L274-L298
[mm]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/tutorials/03-matrix-multiplication.py#L46-L136
[fa]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/tutorials/06-fused-attention.py#L45-L145
[bench]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/debug_guide/do_bench_npu_guide.md
[debug]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/debug_guide/debugging.md
[prof]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/debug_guide/profiling.md
