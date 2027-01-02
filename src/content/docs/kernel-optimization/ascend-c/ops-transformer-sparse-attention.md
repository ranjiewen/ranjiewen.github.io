---
title: Ascend C 稀疏注意力 · ops-transformer 算子选型、Cube / Vector 流水与 MTE2
description: 对照 SFA、Sparse Flash MLA、块稀疏、NSA、Lightning Indexer 与训练反向，从索引语义跟到 Ascend C 数据搬运。
sidebar:
  label: 稀疏注意力源码
  order: 30
---

2026-12-31 · [CANN ops-transformer · 6c1b2622](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention) · 本地源码静态分析

## 1. Kernel 全景表

先看模型给出的**选择粒度**，再看 **Q 是否量化、KV 是否分原始与压缩两路**。表中每个名称都能跳到本文对应分析，具体模板以本次提交、设备和 tiling key 为准。

| Kernel | 适用场景与输入 | 与相邻实现的区别 | 流水与 MTE2 关注点 |
| --- | --- | --- | --- |
| [sparse_flash_attention](#sfa) | 已有 Top-K，读取单路 K/V | 普通精度，支持共享 latent；块长受芯片限制 | arch35 两行配对，AIV 整理，AIC 重读 GM |
| [kv_quant_sparse_flash_attention](#qsfa) | 缓存带内嵌 scale，Q 保持 16 位 | 分组恢复 NoPE，A2/A3 另有 TQ4 | 先读窄行；展开后是否中转取决于模板 |
| [kv_quant_sparse_flash_attention_v2](#qsfa-v2) | 上层通过 V2 接口调用打包 KV | Ascend C 复用原 QSFA；Torch 另有 DSL 分派 | 追踪实际分派，区分地址预计算与数据 Gather |
| [sparse_flash_mla](#smla) | 原始窗口、稀疏窗口或压缩历史 | 支持 SWA、CSA、HCA；配套任务表 | arch35 连续段可直读 L1，稀疏段先整理 |
| **[quant_sparse_flash_mla](#quant-sparse-flash-mla)** | **Q 和共享 KV 都为 HiFloat8** | **每张量缩放，原始与压缩侧各有 descale** | **V0 排布，V1 缩放分数，V2 缩放 PV 结果** |
| [mixed_quant_sparse_flash_mla](#mixed-smla) | Q 保持 16 位，原始与压缩 KV 可用不同位宽 | 每组或每行还原，格式由 quant_mode 决定 | 按布局读取主体、RoPE、scale，关注展开成本 |
| [block_sparse_attention](#bsa) | 有 Q 块 × KV 块可见性掩码 | 整块决定是否参与 | 跳过未选块，块内连续搬运 |
| [generic_block_sparse_attention](#gbsa) | 已有不等长块列表 | 显式块 ID、有效数和任务表 | 将选中块与 tile 的交集拼入 L1 |
| [nsa_compress_attention](#nca) | NSA 训练，先在压缩历史上打分 | 同时产出压缩分支结果与 Top-K 块 | 除注意力外还有选择及索引写出 |
| [nsa_compress_attention_infer](#ncai) | NSA 推理，复用增量压缩缓存 | 消费已维护的压缩序列 | 分开测缓存更新、注意力和选块 |
| [nsa_selected_attention](#nsa) | NSA 训练，按选中块取原始 KV | 精细分支保留反向所需信息 | 保持选中顺序与原始坐标的映射 |
| [nsa_selected_attention_infer](#nsai) | NSA 推理，按 Top-K 块访问分页缓存 | 选择和注意力在同一算子内完成 | QK 读 K，PV 另读 V，还要看中间结果回读 |

**配套算子怎么接？**

| 阶段 | 入口 | 与主核的关系 |
| --- | --- | --- |
| [动态选位置](#indexers) | LightningIndexer、QuantLightningIndexer、PoolKeyIndexer | 决定候选范围；两级方案再由 SparseLightningIndexer 或量化版本精筛 |
| [构造块掩码](#bsa) | BSASelectBlockMask | 内容打分后给 BSA 提供块级可见性 |
| [压缩与任务分配](#planning) | Compressor、QuantCompressor、各系列 Metadata | 前者改变 KV 序列，后者分配计算范围；二者并不互相替代 |
| [反向与训练统计](#backward) | SFA / MLA / BSA / GBSA / NSA Grad、Indexer KL Loss | 除读取选中位置，还要处理梯度写冲突与归一化统计 |
| [实验实现](#experimental) | SharedKV、MiniMax Split-KV、TurboQuant 等 | 用作实现对照，核对接口与构建目录后再迁移 |

同样写着“量化”，**单路打包 KV** 优先查 QSFA，**共享 KV 且 Q 也量化** 优先查 QuantSparseFlashMla，**共享 KV 且 Q 保持高精度** 优先查 MixedQuantSparseFlashMla。以上是选型入口，最终仍要核对行布局、索引单位与前置算子。

下文主线为 `attention/` 的 Ascend C 前向实现，另列训练与实验分支。数值和流量为源码推导，未做 NPU 实测。可配合[交互式 SFA 地址与 MTE2 算例](/kernel-optimization/triton/sfa/#mte2)阅读。

### 同一个整数 3，可能代表四种地址

假设逻辑页长 128，页表为 [7, 13]，稀疏块长 16，下面位置均从 0 开始。

| 字段语义 | 3 对应什么 | 首个物理行 |
| --- | --- | ---: |
| 逻辑 token | 第 3 个偏移，查页表第 0 项 | 7 × 128 + 3 = 899 |
| 物理 slot | 已包含物理页和页内位置 | 3 |
| 原始序列块号 | 逻辑位置 48 至 63 | 7 × 128 + 48 = 944 |
| 压缩序列逻辑索引 | 压缩流里的第 3 个偏移 | 需查压缩流自己的页表，原始页表不足以确定 |

[SparseFlashMla 的索引模式][mode] 在 PA_BBND 下支持以物理 token offset 表达索引。它与字节地址仍差布局、头号、行跨度和元素宽度。跨算子接线时还要核对无效值、有效长度和因果边界。把候选块编号直接当成最终 token 编号会静默地读错数据。

## 2. 从选位置到算注意力

```text
输入 Q/K 的索引特征 → LightningIndexer → token 索引 → SFA → 输出
                     ↳ 候选块 → SparseLightningIndexer ↗

原始 KV ────────────────────────────────┐
   └→ Compressor → 压缩 KV → 可选的压缩侧索引 ├→ SparseFlashMla
                 序列长度与分核参数 → Metadata ┘

Q/K → BSASelectBlockMask → 块掩码 → BlockSparseAttention
已有块列表 + 个数 → GenericBlockSparseAttentionMetadata → GBSA

NSA 压缩 KV → CompressAttention → 压缩分支输出 + Top-K 块
原始 KV ────────────────────────→ SelectedAttention → 选择分支输出
```

以上为依赖关系。模型可以提供外部索引。Metadata 与索引是两个输入，GBSA 主算子也要接收原始块列表。NSA 两个输出如何融合取决于上层网络。

<a id="indexers"></a>

### 2.1 Lightning Indexer 的计算边界

普通索引器先做索引头的点积，对分数做 ReLU，再按权重跨头归约，最后对可见位置取 Top-K。主注意力随后使用自己的 Q、K、V 计算 Softmax 与 PV。索引分数不能拿来代替注意力权重。

| 算子 | 新增职责 | 读源码时重点看 |
| --- | --- | --- |
| [lightning_indexer](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/lightning_indexer)、[lightning_indexer_v2](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/lightning_indexer_v2) | 单级选位置，支持相应接口时还可生产候选块 | 该版本 lightning_indexer_v2 目录中 aclnn V2 与 V3 并存，候选输出走 V3；[接口说明][liapi] |
| [quant_lightning_indexer](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_lightning_indexer)、[quant_lightning_indexer_v2](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_lightning_indexer_v2) | 量化索引特征并在打分中使用 scale | 索引器精度与主注意力 KV 精度分别配置。量化 Q/K 的收益要扣除 scale 搬运和归约 |
| [sparse_lightning_indexer](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer) | 消费候选块，在可达且属于候选的位置内选 token | 不足 K 个时补 −1，不能拿候选外的高分补齐 |
| [quant_sparse_lightning_indexer](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_lightning_indexer) | 量化两级选择的第二级 | 此快照文档指定 QuantLightningIndexerV2 的候选源配置；校验候选块宽度、量化模式和索引单位 |
| [pool_key_indexer](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/pool_key_indexer) | 在 Key 侧加入池化 | 检查池化粒度与原始位置的映射，区分粗筛召回率与最终注意力精度 |

**案例：为什么候选数减半，索引器耗时没减半？** arch22 的 [SparseLightningIndexer Cube][lic] 将 K 按 L0 分段需要转 NZ 写入 L1。[Vector 侧][liv] 在扫描过程中构造候选 mask，再限制排序结果。因此从输出只能证明候选外不会入选。要证明少读了 K，必须再看本次 tiling 下 Cube 扫描范围、各 tile 的有效长度及 GM→L1 读量。该目录 README 还明确限制了支持产品，不能把 arch22 的 consumer 直接套到 950。

<a id="planning"></a>

### 2.2 压缩与分核

- [compressor](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/compressor) 和 [quant_compressor](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_compressor) 面向 SMLA、QLI 的压缩前处理。源码说明中的 4 或 128 个 token 合成一个历史位置，改变了序列长度。每个位置的数据位宽由量化格式另行决定。
- [sparse_flash_mla_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla_metadata) 根据实际长度和参数在 AI CPU 生成核间任务范围。短请求和长请求即使 Q 行数相同，参与的 KV 行数也可不同。只按 Q 行数平分可能让一个核拖慢整批。
- 匹配的 Metadata 入口还包括 [mixed_quant_sparse_flash_mla_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/mixed_quant_sparse_flash_mla_metadata)、[quant_sparse_flash_mla_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla_metadata)、[generic_block_sparse_attention_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/generic_block_sparse_attention_metadata)、[lightning_indexer_v2_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/lightning_indexer_v2_metadata)、[quant_lightning_indexer_v2_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_lightning_indexer_v2_metadata) 和 [quant_sparse_lightning_indexer_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_lightning_indexer_metadata)。任务表应由对应接口产生。可复用性需逐项核对批次长度、布局、分片和接口要求，不能只按张量形状缓存。

**从压缩算子看常驻与分片。** arch35 [FullLoad][full] 判断 coff × 压缩比 × dBaseSize × 元素字节数是否不超过 16 KiB。满足条件且有 APE 时，在 batch 循环前预载该片位置编码。[Normal][normal] 则在 D 分片循环内加载当前片，随后复用于内部的压缩位置循环。两者优化的是同一份参数的读取次数。16 KiB 是此处代码的局部预算，不能拿来代表芯片 UB 容量。

## 3. SFA 与 Sparse Flash MLA 如何组织 KV

<a id="sfa"></a>

### sparse_flash_attention：单路稀疏 KV

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention)

[SFA 约束表][sfalimit] 比模板中出现的通用分支更能说明可调用范围。该快照 950PR/950DT 和 960DT 的 sparse_block_size 只支持 1；A2/A3 支持 1 至 128 的 2 次幂，分页场景还要求它整除页长。不要因为 arch35 代码里能看到块长大于 1 的回退条件就推断该入口开放块稀疏。

| 代表分支 | 索引到数据 | Vector 与 Cube 如何交接 |
| --- | --- | --- |
| [arch22 MergeKv][a22] | 两个索引一组，为 NoPE 和 RoPE 分别算间隙，遇因果尾部或非法跨度拆开 | 两块 UB 分开积累；写出前检查剩余容量，工作区按字段分区 |
| [arch35 CopyInKvSparse][a35] | 512 主体与可选 64 RoPE 分路读入，利用目的 stride 在 UB 拼成行 | [V0][a35out] 写 GM，随后 [Cube][a35c] 转 NZ 读入 L1。无 RoPE 时走 512 路径 |
| [arch92 普通 SFA][a92] | 仍可见两行配对和独立 RoPE stride 检查 | 它与后文 arch92 的 SparseFlashMla 偏移列表 Gather 是不同实现 |
<a id="qsfa"></a>

### kv_quant_sparse_flash_attention：按行取回打包 KV

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/kv_quant_sparse_flash_attention)

在带 RoPE 的 per-tile 路径中，一行包括 512 B NoPE、128 B RoPE 和 16 B FP32 scale。每 128 个通道共享一个 scale。AIV 先收集目标行，再恢复 NoPE；QK 使用拼好的 576 维，PV 只用前 512 维。比较这条路径和普通 SFA 时，除了缓存读量，还要看展开结果是否跨 GM。

| 代表分支 | 数据准备 | 交接与代价 |
| --- | --- | --- |
| [KVQuant SFA arch22][qa22] | 用打包字节数计算偏移；TQ4 主体按半字节计，再加 RoPE 与 half 参数 | 读入窄行后展开，量化输入宽度不能用于计算展开后的工作区 |
| [KVQuant SFA arch35][qa35] | 预计算物理地址分支逐项 CopyInSingleKv，普通分支尝试合并两行 | [反量化后][qout] 非 Split-G 直送 L1，Split-G 写 GM；[Cube 侧][qread] 分别等待交接或重新读入 |

<a id="qsfa-v2"></a>

### kv_quant_sparse_flash_attention_v2：先定位执行入口

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/kv_quant_sparse_flash_attention_v2)

V2 无需调用方传独立 Metadata 任务表。Torch 在部分 950 配置上可选 DSL，直接使用 aclnn 则走 Ascend C 注册和 tiling。[V2 的入口][v2src] 引用同族 arch22、35、92 内核头。比较 V1/V2 要继续核对 host 入参、选中的模板和缓存格式。仅凭 V2 后缀无法判断 MTE2 路径。

<a id="smla"></a>

### sparse_flash_mla：原始窗口和压缩历史

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla)

| 模式 | 输入组合 | 哪一段会产生离散访问 |
| --- | --- | --- |
| SWA | ori_kv + 窗口范围 | 窗口逻辑连续，PA 物理页可能不连续 |
| 稀疏 SWA | ori_kv + ori_sparse_indices + ori_topk_length | 原始侧也离散，按每条 Q 的有效长度处理 |
| CSA | ori_kv + cmp_kv + cmp_sparse_indices | 原始窗口叠加被选中的压缩行，两套地址空间 |
| HCA | ori_kv + cmp_kv | 压缩历史按连续可见段读取，无压缩侧 Top-K 列表 |

两路共同参与归一化。假设窗口与历史各只有一个有效位置，分数分别为 0 和 ln(3)，对应 V 为 2 和 10。正确输出是 (2 + 3×10)/4 = 8。分别归一化再等权平均会得到 6。流水分段时必须保留局部最大值、指数和以及分子，合并前对齐指数基准。

[arch35 CSA 的 IterateLoadQK][csaLoad] 同时覆盖两种输入。连续段直接调用 LoadKGmToL1，稀疏段等待 v0ResGm 后再搬运。一个请求就可能同时走两条路径。对压缩侧的优化收益必须按两路各自耗时评估。

<a id="quant-sparse-flash-mla"></a>

### quant_sparse_flash_mla：Q 与 KV 都量化

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla)

[主核接口][qcontract] 的 quant_mode=1 使用 **HiFloat8 的 Q、ori_kv 和可选 cmp_kv**，每张量单独提供 FP32 descale，输出为 BF16。当前约束为 D=512、KV 头数为 1。SWA 传原始 KV，CSA 增加压缩 KV 和压缩侧 Top-K，HCA 连续读取压缩历史。想用 BF16 Q 加低位宽 KV 时，应转到[混合量化](#mixed-smla)。

#### 谁决定每个核读哪几行？

调用顺序是 **QuantSparseFlashMlaMetadata → QuantSparseFlashMla**。前者在 AI CPU 生成任务表，后者还要另收真实 KV、索引、页表和 descale。[接口约束][qshape] 给出的 metadata 长度为将 9 × AIC 数 + 8 × AIV 数向上对齐到 1024 的整数倍，按元素计。

1. [分核决策][qplan] 先估计负载。非 batch consistency 分支中，960、AIC 数不超过 4 或 batch 大于 AIC 数减 4 时关闭 Flash Decode。其余情况下分别生成切与不切的方案，调用 ShouldUseFd 选择。不能从序列很长直接推出必然切分。
2. [GenMetadata][qgen] 在同一缓冲内顺序存放 FA 主任务和 FD 归约记录。Split-G 时成对的 AIC 取得相同的任务区间，再按头分工。[主核初始化][qinit] 读取起止 BN2、M、S2 及使能位。[归约阶段][qfd] 取回所属行和工作区编号、分片数。
3. [S2 区间换算][qrange] 分别处理原始与压缩两段的尾块。假设归约块宽 128，原始段 150 行、压缩段 180 行，块边界为 0、128、150、278、330。下标 2 的边界在 150（从 0 计数），直接用 2×128 会漏掉压缩段开头 106 行。

#### V0、Cube、V1 和 V2 各做什么？

| 阶段 | arch35 实现 | 检查点 |
| --- | --- | --- |
| V0 | [连续读][quant35] 或[按索引收集][qsparse35]，经过 CastNd2Nz 整理后写 v0ResGm | 此处主要改变排布，数据仍为 8 位。不能按照 QSFA 的 656 B 行尾去找 4 个 scale |
| LoadQK / C1 | [Cube 等待 V0 并重读][qreload]，按 Align32(s2RealSize) × D 装入 L1，然后做 QK | AIV 读缓存和 AIC 读工作区是两笔 MTE2 读入；尾块对齐也会增加流量 |
| V1 | [Softmax 前的分数缩放][qscore] 按 isCmp 选取该路 KV 的 descale | 同一个 Q 处理两路 KV，分数缩放系数可能不同 |
| C2 / V2 | PV 后，[输出更新][qvalue] 区分当前和上一路的 V 缩放，在线合并 | 原始段与压缩段交界处最容易暴露错误 |
| arch92 对照 | [稀疏分支][quant92] 用 gather_gm_to_ubuf 收集，转换后直送 L1 | 不能把 arch35 中转流量套到这条路径 |

举例，129 个有效位置按 128+1 处理，若两个 tile 各自走上述 arch35 重读路径，后一次 AIC 读入按 32 行计。右矩阵读量为 (128+32)×512 = 80 KiB，有效数据是 64.5 KiB。差额 15.5 KiB 只反映本次 L1 装载的对齐量，不是 HBM 实测。

#### 为什么缩放分两次？

记 Q 的反量化系数为 a，原始与压缩 KV 的系数分别为 b₀、b₁，α 为 softmax_scale。对分支 r，忽略舍入和 mask，数学上有：

```text
分数 Zᵣ = (Q₈ @ K₈ᵣᵀ) × (α × a × bᵣ)
概率 P  = softmax(concat(Z₀, Z₁))
输出 O  = (P₀ @ V₈₀) × b₀ + (P₁ @ V₈₁) × b₁
```

因为每路的系数在整个点积内相同，Q/K 的缩放可以合到 Softmax 之前，V 的缩放可以推迟到输出更新。两路用同一组归一化统计。假设两路分数相同、各有一个位置，量化 V 都是 4，b₀=0.5、b₁=2，正确结果为 0.5×2 + 0.5×8 = 5。若最终只乘压缩侧的系数，结果会变成 8。测试时要让两路 scale 不同，否则很难发现这类错误。

<a id="mixed-smla"></a>

### mixed_quant_sparse_flash_mla：Q 保持高精度

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/mixed_quant_sparse_flash_mla)

[格式定义][mixformats] 中的 quant_mode 只在本算子内解释。以 950/960 的模式 1 为例，Q 是 BF16，每 64 个 NoPE 通道共享一个 scale。不同组的系数不能统一提出 QK 点积，V0 需要按组还原。

| 模式与代表设备 | 原始侧 / 压缩侧 | 如何影响搬运 |
| --- | --- | --- |
| 1，950/960 | 每行均为 608 B | 128 B RoPE、448 B FP8 主体、14 B BF16 scale 和 18 B 填充依次存放 |
| 2，950/960 | 每行折算 584 B，仅 PA_BBND | 页内主体与 scale 分区；按页计算两套地址，不能按每行尾部找 scale |
| 3，A2/A3 的 TurboQuant CSA | 原始 512 个 16 位值，压缩侧 258 B | 仅压缩侧读 256 B 四位码和 2 B FP16 scale。与 QSFA 的 386 B 格式不同 |
| 4，950/960 | 原始 544 B，压缩 320 B | 原始侧 32 个 FP8 一组，压缩侧 16 个 FP4 一组，RoPE 也参与量化 |

[arch35 分页读取][mix35] 按 scale 布局决定整段读或分区读。[arch92 反量化出口][mix92] 先调用 DequantKv，再根据 IS_SPLIT_G 选择工作区或 L1。这里的 DequantKv 与全量化分支的 CastNd2Nz 作用不同。评测时同时记录两路有效行、scale 读量、向量解包时间和展开后的工作区流量。

## 4. 逐拍读懂 Cube / Vector 流水

先固定一个任务 t。V0 准备 KV，C1 执行 QK，V1 做掩码、在线 Softmax 和概率准备，C2 执行 PV，V2 更新输出。某些模板把加载独立提到前一拍。表中各列表示**同一次外层迭代**处理的任务编号，同格中的操作存在数据依赖。它们不是硬件周期，也不保证同时完成。

| arch35 外层循环 | 当前 t | t−1 | t−2 | t−3 |
| --- | --- | --- | --- | --- |
| [普通 SFA][sfaloop] | AIV V0 → AIC C1 | AIV V1 → AIC C2 | AIV V2 | — |
| [MLA SWA][swaloop] | AIC LoadQK | AIC C1 → AIV V1 | AIC C2 → AIV V2 | — |
| [MLA CSA][csaloop] | AIV V0（按需） | AIC LoadQK | AIC C1 → AIV V1 | AIC C2 → AIV V2 |
| [全量化 MLA][qloop] / [混合量化 MLA][mloop] 所列 CSA 模板 | AIV V0 转换或反量化 | AIC LoadQK | AIC C1 → AIV V1 | AIC C2 → AIV V2 |

**如何从源码恢复这张表？** 以 CSA 的第 7 次逻辑迭代为例，令 taskId=6。四槽 RunInfo 的索引依次为 2、1、0、3，分别保存任务 6、5、4、3。源码写成 (t+3)%4 是为了引用上一任务。V0 工作区另用 taskIdMod3，不能据此认为有四份 KV 缓冲。

```text
单个 CSA 任务沿对角线推进，忽略空任务和特殊尾块

外层迭代       0        1        2        3        4
V0 整理       A        B        C        D        ·
LoadQK        ·        A        B        C        D
QK / V1       ·        ·        A        B        C
PV / V2       ·        ·        ·        A        B
```

- **短 Decode** 可能还没形成稳态就进入排空。把 V0 和 LoadQK 拆开增加了可重叠范围，也增加了跨拍存活的数据。比较小 K 时先看首尾等待。
- **长 Prefill** 要看多个 Q 能否复用同一 KV 段。若每行 Top-K 差异很大，扩大 Q tile 不会自动带来复用。
- **arch22** 可以在 [ProcessBalance][bal] 看到 ComputeMm1 / MergeKv、ProcessVec1L / ComputeMm2、ProcessVec2L 的交错，另有 MergeSplitKV。应使用该模板自己的缓冲索引跟踪，不能照搬 arch35 的拍号。

### 四种容易混淆的等待

| 依赖 | 生产者完成了什么 | 什么时候允许覆盖 |
| --- | --- | --- |
| MTE2_V / V_MTE2 | GM 数据已进 UB，可供 Vector 计算 | Vector 不再读这一输入槽 |
| MTE2_MTE3 / MTE3_MTE2 | 无需向量计算的收集结果已可写出 | 写出端不再读 UB |
| MTE2_MTE1 / MTE1_MTE2 | L1 布局已准备完，可向 L0 供数 | 该槽最后一次依赖读取已完成 |
| SetCrossCore / WaitCrossCore | AIV 和 AIC 之间发布、消费缓冲 | 还需按协议等待消费者释放，核内 SetFlag 不能代替 |

Split-G 影响 G 维分工与数据交接。Split-KV 切分的是历史序列，通常要另做[局部统计量与输出合并][merge]。增加分片能填满更多核，也增加 partialMax、partialSum、partialOut 的读写。测量范围要包括合并核。

## 5. MTE2 的六种读法

```text
规则读       GM ── AIC MTE2 ──► L1 ── MTE1 ──► L0 ──► Cube
片上交接     GM ── AIV MTE2 ──► UB ── V ──► UB ── MTE3 ──► L1
工作区中转   GM ── AIV MTE2 ──► UB ── 可选 V ── MTE3 ──► GM
             GM ── AIC MTE2 ──► L1
```

| 输入形态 | 代码做法 | 优点 | 约束与常见误判 |
| --- | --- | --- | --- |
| 连续矩阵 | [AIC 装 L1][csaLoad]，按需要 ND→NZ | 可绕过 Vector 拼接 | 需要地址规则且格式适合计算 |
| 连续逻辑窗口跨页 | [按 PA 页切段][mix35] | 页内多行一次描述 | 页表只保证逻辑顺序。页长 128，从 120 读 20 行须拆成 8+12 |
| 等宽、分散两行 | [DataCopyPad 双行][a35] | 两个地址就能定义一个固定步长 | 距离必须可表示；调用数减少不等于读字节减少 |
| 预先算好的物理地址 | [arch22 物理缓存][phy] 或 [arch35 QSFA][qa35] | 把地址转换与搬运分离 | 前者能配对，后者所列分支逐项读，预计算并不保证批量加载 |
| 不等距多行 | [arch92 MLA GatherDataCopy][gather] | 通过偏移列表表达多段请求 | 需先生成偏移，可能先 Gather 页表；64 位偏移表也占 UB |
| 块列表 | [BSA 按块切片][bsaload]，在 L1 依次拼接 | 连续块内摊薄地址计算 | 尾块、块内低利用率和不均匀块数可能抵消收益 |

### 5.1 取八个地址与一次搬八行的区别

[arch35 CopyIn8Block][eight] 一次组织 8 个位置，尾部保留 −1。下游 [CopyInKvSparse][pair] 每次看两个地址。理想情况下单流八行可由四个双行描述完成。启用 IS_BATCH_CONSISTENCY 时使用有符号间隙，物理地址逆序可能退回单行。arch92 的 GatherDataCopy 则接受多个独立偏移。检查性能时应分别数索引批次、源码调用、编译后指令和真实事务。

例如 BF16 的 NoPE 行宽 512，两行物理位置为 5 和 9，源间隙为 (9−5−1)×512×2 = 3072 B。64 维 RoPE 的对应间隙是 384 B。若两路在 UB 合成 576 维，NoPE 与 RoPE 的目标间隙分别为 4 和 32 个 32 B 单元。保持两路关联比单独最小化每一路的地址跨度更重要。

### 5.2 用读写量解释量化加速不及预期

假设同一个 KV tile 有 R 字节输入，展开后 W 字节，C 个消费者各完整读一次同一份 GM 工作区。忽略对齐、索引、Q、输出、缓存命中。

| 路径 | GM 读 | GM 写 |
| --- | ---: | ---: |
| 单消费者片上直送 | R | 0 |
| 整理一次后经 GM 共享 | R + C × W | W |
| C 个消费者各自读入并转换 | C × R | 0 |

C=1、2048 行、576 通道、展开为 BF16 时，W=2.25 MiB。若 R=W，工作区路径总请求量 6.75 MiB。若把 R 减半而保留工作区，变成 5.625 MiB，仅降 16.7%。实际还要比较重复反量化成本、可用 L1 和跨核共享可行性。GM 请求量不能直接当成 HBM 带宽实测。

## 6. BSA、GBSA 与 NSA 的不同稀疏语义

<a id="bsa"></a>

### block_sparse_attention：按块掩码跳过计算

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/block_sparse_attention)

[bsa_select_block_mask](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/bsa_select_block_mask) 从 Q/K 内容构造块掩码，可选二次池化。BSA 的 blockSparseMask 描述每个 Q 块可见的 KV 块。[BSA arch35 的 K 装载][bsaload] 将压紧后的 tile 起点转换成选中块序号和块内偏移，再获取原始块号。

<a id="gbsa"></a>

### generic_block_sparse_attention：显式保留块列表

[源码目录](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/generic_block_sparse_attention)

GBSA 接收 sparseBlockIdx 和 sparseBlockCount，再配合 Metadata。若一行有 1024 个候选块却只保留 8 个，紧凑表只要遍历 8 个有效 ID；实际存储还要看分配宽度、索引类型和 padding。

[GBSA 转置模板][gbsaload] 可从描述信息解出当前连续长度，沿目标 tile 累加。共同点是把不连续问题放到块边界解决。假设选中块 2、7，块长 64，紧凑坐标从 48 开始读 32 行，就分别取原始 [176,192) 和 [448,464)。不能从 176 开始物理连续读满 32 行。

这类实现适合块内相关性强的场景。若只需每块的 8 行却搬入 64 行，按有效行计有 8 倍读放大。与 token 路径对照时必须保持相同可见集合，或者单独报告精度差异。

### Native Sparse Attention 的四个入口

训练用 [nsa_compress](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_compress) 沿序列压缩，反向由 [nsa_compress_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_compress_grad) 处理。推理用 [nsa_compress_with_cache](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_compress_with_cache) 在满足压缩块条件时更新缓存。[缓存更新][ncinput] 先读权重，再带步长读 KV，写回压缩结果。

<a id="nca"></a>

#### nsa_compress_attention

[nsa_compress_attention](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_compress_attention) 在压缩 KV 上计算注意力，并根据分数选择原始序列上的块。[训练端写出][nctop] 的 Top-K 索引是后续选择分支的输入。要分别统计压缩注意力本身与排序、写索引的开销。

<a id="ncai"></a>

#### nsa_compress_attention_infer

[nsa_compress_attention_infer](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_compress_attention_infer) 消费已维护的压缩 KV，输出压缩分支结果与块索引。测 Decode 时区分刚好凑满压缩块的步骤和普通步骤，记录是否触发缓存更新，否则平均时延会掩盖周期性开销。

<a id="nsa"></a>

#### nsa_selected_attention

[nsa_selected_attention](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_selected_attention) 根据 topkIndices 取原始 K/V，除输出外还返回 softmaxMaxOut、softmaxSumOut，供 [nsa_selected_attention_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_selected_attention_grad) 重建概率。测试重复命中同一块的多个 Q 时，还要核对梯度累加。

<a id="nsai"></a>

#### nsa_selected_attention_infer

[nsa_selected_attention_infer](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_selected_attention_infer) 融合取块与注意力。[QK 读 K][nsak] 和 [PV 读 V][nsav] 各自执行 PA 装载，[Softmax 附近][nsas] 还会从 GM 读回矩阵结果。这里不能按共享 latent 仅算一次 KV 读取。

NSA 的压缩注意力会产出自身分支结果。Lightning Indexer 只负责排序选位置。CSA 则可把局部窗口与选中的压缩历史放在同一归一化域。三者都可能出现 Top-K，但改变分支连接会改变模型语义。

<a id="backward"></a>

## 7. 训练反向：Gather 之后还要解决写冲突

对一条 Q，令 P 是选中位置上的注意力概率，O 是输出，dO 是上游梯度。忽略 dropout，常用的分解为：

```text
dV_selected = Pᵀ · dO                 dP = dO · V_selectedᵀ
dS = P ⊙ (dP − rowsum(dO ⊙ O))
dQ = scale × dS · K_selected          dK_selected = scale × dSᵀ · Q
最后按原索引将 dK_selected、dV_selected 累加回对应位置
```

两条 Q 都命中第 9 行时，该行收到两份梯度。覆盖写会丢一份。即使前向为提高搬运效率重排了行，反向也必须保存对应关系。

| 反向入口 | 主要差异 | 值得跟踪的开销 |
| --- | --- | --- |
| [sparse_flash_attention_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention_grad) | [arch35 调度][grad] 从 GatherKV 到多个矩阵和向量阶段，再到 ScatterAdd | 选中 K 工作区、概率重建、中间梯度回读和冲突累加 |
| [sparse_flash_mla_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla_grad)、[sparse_flash_mla_grad_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla_grad_metadata) | 支持窗口、压缩与稀疏压缩；[arch92 的索引缓冲][mg] 在 Gather 与 Scatter 间共享 | 索引生存期跨越多个阶段，需防止下个 tile 提前覆盖 |
| [block_sparse_attention_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/block_sparse_attention_grad) | 沿块掩码计算选中区域的梯度 | 多个 Q 块共享 KV 块时的写冲突 |
| [generic_block_sparse_attention_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/generic_block_sparse_attention_grad)、[generic_block_sparse_attention_grad_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/generic_block_sparse_attention_grad_metadata) | layoutSparsePattern=1 按 KV 块选择 Q 块或 token，需 GradMetadata；=0 按 Q token 选择 KV 块，无此前置调用 | 反向遍历方向决定聚合位置，不能一律沿用前向 metadata |
| [nsa_selected_attention_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_selected_attention_grad) | 对选中原始块做重排与梯度计算 | 区分原始块梯度和压缩网络的梯度 |

### 索引器训练的两套接口

| 目的 | 关联算子 | 阅读要点 |
| --- | --- | --- |
| 单独计算梯度或损失 | [lightning_indexer_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/lightning_indexer_grad)、[lightning_indexer_kl_loss](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/lightning_indexer_kl_loss) | 前者依据 sparseIndices 求索引特征与权重梯度，后者计算 teacher 与 student 分布之间的 KL |
| 融合梯度和损失 | [dense_lightning_indexer_grad_kl_loss](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/dense_lightning_indexer_grad_kl_loss)、[sparse_lightning_indexer_grad_kl_loss](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer_grad_kl_loss) | Dense 与 Sparse 分别检查打分域、选中位置和归一化统计 |
| 对 KL 目标反传 | [dense_lightning_indexer_kl_loss_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/dense_lightning_indexer_kl_loss_grad)、[sparse_lightning_indexer_kl_loss_grad](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer_kl_loss_grad) | 检查上游梯度、主注意力统计量及是否传 sparseIndices；不要仅凭名称调换 GradKlLoss 和 KlLossGrad |
| 生成统计量 | [dense_lightning_indexer_softmax_lse](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/dense_lightning_indexer_softmax_lse)、[dense_lightning_indexer_softmax_lse_v2](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/dense_lightning_indexer_softmax_lse_v2)、[sparse_flash_mla_softmax_l1_norm](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla_softmax_l1_norm) | LSE V2 增加压缩注意力和任务划分支持；SoftmaxL1Norm 为 DenseLightningIndexerKLLossGrad 提供配套输入 |
| 分核准备 | [dense_lightning_indexer_softmax_lse_v2_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/dense_lightning_indexer_softmax_lse_v2_metadata)、[sparse_flash_mla_softmax_l1_norm_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla_softmax_l1_norm_metadata)、[dense_lightning_indexer_kl_loss_grad_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/dense_lightning_indexer_kl_loss_grad_metadata)、[sparse_lightning_indexer_kl_loss_grad_metadata](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer_kl_loss_grad_metadata) | 匹配各自的任务格式。运行这些算子不会产生主注意力输出 |

这里有两处实质性的流水差异。

1. **谁生成目标分布。** [Dense 版本][dkl] 输入提前计算的 attnSoftmaxL1Norm 和 softmaxLse，遍历全部 Key；[Sparse 版本][skl] 输入 attnSoftmaxL1Norm 和 sparseIndices。两者都输出 dq、dk、dw、softmaxOut，不直接返回 loss。与融合 GradKlLoss 比较时，要把提前生成统计量的时间与额外读写计入。只测反向主核会漏算移到前面的工作。
2. **谁负责读取离散行。** [SoftmaxL1Norm 的 arch35 DSL][dsl] 在 gather_k 中逐行读取索引，遇负值停止，先装入 ND 槽，再移动到 NZ 槽。具体 MTE2 指令应以降低后的代码为准。[Sparse KL 反向的调度条件][coop] 则把 kTaskId 为 4 的倍数、且含本次在内至少还剩 4 个任务的 tile 标记为 AIC Gather 候选。[Cube 侧][coopa] 和 [Vector 侧][coopv] 都检查这一条件。可见离散行收集并不总归 AIV，核间分工还受尾块影响。

<a id="experimental"></a>

## 8. experimental 目录还提供了哪些实现？

以下是对照入口，接口成熟度、构建方式和主线不同。这里按源码用途归类，未对每一个实验组合做设备验证。

| 目录 | 能用来研究的问题 |
| --- | --- |
| [block_indexer_rearrange](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/block_indexer_rearrange)、[minimax_build_k2q_csr](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/minimax_build_k2q_csr) | 前者把块 ID 展开成 token 列表，后者将 Q→KV 的映射转换为以 KV 为行的 CSR。展开与转置解决不同问题 |
| [minimax_sparse_attention_split_kv](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/minimax_sparse_attention_split_kv) | 沿 KV 切分后输出局部 max/sum 的位置，检查短 Q 提升并行度所付出的统计量成本 |
| [sparse_attn_sharedkv](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/sparse_attn_sharedkv)、[kv_quant_sparse_attn_sharedkv](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/kv_quant_sparse_attn_sharedkv)、[turbo_quant_sparse_attn_sharedkv](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/turbo_quant_sparse_attn_sharedkv) | 比较共享 KV、量化和 TurboQuant 缓存。重点核对输入行宽、量化信息和 SCFA/SWA 入口 |
| [sparse_flash_attention_antiquant](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/sparse_flash_attention_antiquant)、[sparse_flash_attention_antiquant_v2](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/sparse_flash_attention_antiquant_v2)、[turbo_quant_sparse_flash_attention](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/turbo_quant_sparse_flash_attention) | 比较反量化与打包输入，检查同名参数是否沿用相同的 scale 布局 |
| [quant_block_sparse_attn](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/quant_block_sparse_attn)、[blitz_sparse_attention](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/blitz_sparse_attention) | 量化块稀疏与支持 sparse 优化的全量推理路径。先辨别稀疏由块列表还是可见范围表达 |
| [mixed_quant_sparse_flash_mla_v2](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/mixed_quant_sparse_flash_mla_v2)、[quant_sparse_flash_mla_v2](https://gitcode.com/cann/ops-transformer/tree/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/experimental/attention/quant_sparse_flash_mla_v2) | 此提交为 op_dsl 与 torch_extension 目录，不能据名称推断存在同名 Ascend C op_kernel |

## 9. 怎样验证选型和优化

### 先做功能对照

1. 构造相同的可见位置集合，用直接索引加 FP32 Softmax 做参考。分别覆盖逻辑与物理索引、逆序、末页、−1 填充、全无效及因果边界。全无效行按接口约定验收。
2. CSA 把窗口和压缩历史的有效分数拼接后统一归一化。量化输入用同一份解包还原结果做参考，分开记录量化误差和内核误差。
3. 两级 Top-K 检查最终位置是否全部属于候选集合，同时报告与全量打分的召回率。反向增加多个 Q 共享同一 KV 的用例，检查 dK/dV 累加。
4. 先确认实际命中的芯片、模板、数据格式、分核与 Split 数，再解释任何计时差异。

### 再做性能对照

| 想定位的瓶颈 | 固定项 | 改变项 | 观察证据 |
| --- | --- | --- | --- |
| 单行发起过多 | 有效 K、行宽和数据内容 | 物理页顺序、配对或 Gather 路径 | 发起次数、偏移生成时间、AIV MTE2 等待 |
| GM 中转过多 | 相同展开行宽、相同任务 | 合法的直送与中转模板 | MTE3 写量、AIC MTE2 重读量、跨核等待 |
| 块内浪费 | 目标可见域或统一精度门槛 | 块长、块内有效比例 | 实际读取行数、有效行数、Cube 工作量 |
| 分核不均 | batch 总有效 token 数 | 各请求长度分布、分片数 | 最慢核、空分片、Metadata 与 Merge 耗时 |
| 索引阶段抵消收益 | 主注意力形状与精度目标 | 外部固定索引、单级、两级 | 选择时间、主核时间、串联端到端延迟与召回率 |

建议每个实验保存提交号、设备、CANN、编译参数、B/S1/S2、头数、D、页长、K、有效长度分布、索引布局、warmup 和计时次数。用 msprof 区分 AIC/AIV 的 MTE2、MTE3、Vector、Cube 和事件等待。另做关闭采样的端到端 P50/P99，避免把并行阶段的忙时直接相加。

**选型结论。** 已有 token 索引先检查 SFA，原始窗口与压缩历史联合归一化先检查 SparseFlashMla，已有块级可见性先看 BSA/GBSA。对性能最有解释力的三个数字是实际读入的有效行数、同一份数据跨 GM 的次数，以及最后一个消费者等待的时间。没有这三项，单凭 Top-K、位宽或流水级数无法判定哪种实现更快。


[full]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/compressor/op_kernel/arch35/compressor_block_vec_full_load.h#L378
[normal]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/compressor/op_kernel/arch35/compressor_block_vec_normal.h#L397
[dkl]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/dense_lightning_indexer_kl_loss_grad/README.md#L17
[skl]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer_kl_loss_grad/README.md#L17
[dsl]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla_softmax_l1_norm/op_kernel/arch35/sparse_flash_mla_softmax_l1_norm.py#L170
[coop]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer_kl_loss_grad/op_kernel/arch35/sparse_lightning_indexer_kl_loss_grad_regbase_common.h#L43
[coopa]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer_kl_loss_grad/op_kernel/arch35/sparse_lightning_indexer_kl_loss_grad_cube_block.h#L234
[coopv]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer_kl_loss_grad/op_kernel/arch35/sparse_lightning_indexer_kl_loss_grad_vector_block.h#L600
[mode]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/README.md#L243
[liapi]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/lightning_indexer_v2/README.md#L31
[lic]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer/op_kernel/arch22/sparse_lightning_indexer_service_cube_arch22.h#L214
[liv]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_lightning_indexer/op_kernel/arch22/sparse_lightning_indexer_service_vector_arch22.h#L792
[sfalimit]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/README.md#L215
[a22]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch22/sparse_flash_attention_service_vector_mla.h#L973
[a35]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch35/sparse_flash_attention_service_vector_mla_arch35.h#L296
[a35out]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch35/sparse_flash_attention_service_vector_mla_arch35.h#L480
[a35c]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch35/sparse_flash_attention_service_cube_mla_arch35.h#L246
[a92]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch92/sparse_flash_attention_service_vector_mla_arch92.h#L298
[qa22]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/kv_quant_sparse_flash_attention/op_kernel/arch22/kv_quant_sparse_flash_attention_service_vector_mla.h#L1002
[qa35]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/kv_quant_sparse_flash_attention/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla_arch35.h#L294
[qout]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/kv_quant_sparse_flash_attention/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla_arch35.h#L616
[qread]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/kv_quant_sparse_flash_attention/op_kernel/arch35/kv_quant_sparse_flash_attention_service_cube_mla_arch35.h#L238
[v2src]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/kv_quant_sparse_flash_attention_v2/op_kernel/kv_quant_sparse_flash_attention_v2.cpp#L25
[csaLoad]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/op_kernel/arch35/sparse_flash_mla_csa_block_cube_arch35.h#L345
[quant35]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_block_vector.h#L650
[quant92]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch92/quant_sparse_flash_mla_csa_block_vector_arch92.h#L775
[mix35]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/mixed_quant_sparse_flash_mla/op_kernel/arch35/mixed_quant_sparse_flash_mla_csa_block_vector.h#L1062
[mix92]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/mixed_quant_sparse_flash_mla/op_kernel/arch92/mixed_quant_sparse_flash_mla_csa_block_vector_arch92.h#L1102
[sfaloop]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch35/sparse_flash_attention_kernel_mla_arch35.h#L592
[swaloop]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/op_kernel/arch35/sparse_flash_mla_swa_kernel_arch35.h#L479
[csaloop]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/op_kernel/arch35/sparse_flash_mla_csa_kernel_arch35.h#L611
[qloop]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_kernel.h#L665
[mloop]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/mixed_quant_sparse_flash_mla/op_kernel/arch35/mixed_quant_sparse_flash_mla_csa_kernel.h#L666
[bal]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch22/sparse_flash_attention_kernel_mla.h#L1176
[merge]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention/op_kernel/arch22/sfa_split_kv_merge.h#L50
[phy]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/op_kernel/arch22/sparse_flash_mla_csa_block_vector.h#L731
[gather]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/op_kernel/arch92/sparse_flash_mla_csa_block_vector_arch92.h#L799
[bsaload]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/block_sparse_attention/op_kernel/attn_infra/gemm/block/block_mmad_k_qt_st_arch35.hpp#L132
[eight]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/op_kernel/arch35/sparse_flash_mla_csa_block_vector_arch35.h#L668
[pair]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla/op_kernel/arch35/sparse_flash_mla_csa_block_vector_arch35.h#L495
[gbsaload]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/generic_block_sparse_attention/op_kernel/attn_infra/gemm/block/gbsa_block_mmad_qk_trans_arch35_ABf16_C_to_UB.hpp#L233
[ncinput]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_compress_with_cache/op_kernel/nsa_compress_with_cache.cpp#L82
[nctop]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_compress_attention/op_kernel/nsa_compress_attention_s1s2_bn2gs1_sab.h#L923
[nsak]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_selected_attention_infer/op_kernel/nsa_selected_attention_infer_kernel.h#L1096
[nsav]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_selected_attention_infer/op_kernel/nsa_selected_attention_infer_kernel.h#L1400
[nsas]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/nsa_selected_attention_infer/op_kernel/nsa_selected_attention_infer_kernel.h#L754
[grad]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_kernel.h#L76
[mg]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/sparse_flash_mla_grad/op_kernel/arch92/sparse_flash_mla_grad_block_vec_arch92.h#L155
[qcontract]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/README.md#L207
[qshape]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/README.md#L305
[qplan]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla_metadata/op_kernel_aicpu/quant_sparse_flash_mla_metadata_aicpu.cpp#L1536
[qgen]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla_metadata/op_kernel_aicpu/quant_sparse_flash_mla_metadata_aicpu.cpp#L1582
[qinit]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_kernel.h#L184
[qfd]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_kernel.h#L808
[qrange]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_kernel.h#L731
[qsparse35]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_block_vector.h#L831
[qscore]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_block_vector.h#L907
[qvalue]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_block_vector.h#L1192
[qreload]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/quant_sparse_flash_mla/op_kernel/arch35/quant_sparse_flash_mla_csa_block_cube.h#L249
[mixformats]: https://gitcode.com/cann/ops-transformer/blob/6c1b2622dcdeae677764b7025fb3c5d04903ea1d/attention/mixed_quant_sparse_flash_mla/README.md#L192
