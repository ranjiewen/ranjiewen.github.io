---
title: Ascend 950 MegaMoE · 通算融合算子实现对比
sidebar:
  label: MegaMoE 通算融合
  order: 10
---

2026-12-22 · 更新于 2026-12-28 · 经典算子 · 通算融合 · 推理前向

MegaMoE 把跨卡分发（Dispatch）、专家计算和结果聚合（Combine）放进同一条流水线。沿着一个 token 的一条路由看，目标卡要先收到输入才能执行专家计算，源卡要等结果写回才能聚合。**通算融合的关键是让已就绪的任务先执行**，例如在一批专家做矩阵乘时，继续传输下一批专家的输入。

延伸阅读：[DeepGEMM MegaMoE 源码深度解析](/ascend-npu/deepgemm-megamoe/)。通过交互式时序图查看 Cube 与 Vector 如何重叠执行，模拟跨卡回传和低延迟模式切换。

本文迁移自 sgl-kernel-npu 本地文档 `docs/developer_guide/ascend950_megamoe_research_zh.md`，以 DeepGEMM-Ascend 为主做源码静态分析。可结合[通信掩盖率的测量方法](/ascend-npu/hccl/comm/)和[核内 Cube 与 Vector 的重叠执行](/ascend-npu/architecture/cube/)阅读。

## 1. 三套可读的完整实现

三个仓库都包含从已有 Top-K 路由到输出聚合的设备侧流水。这里的 dispatch 不包括计算 router logits 和选择 Top-K。对称内存、算子融合和 wave 调度可以同时使用，区分实现时应追踪谁搬数据、谁发布完成状态、何时允许复用内存。

| 固定源码快照 | 执行方式 | 最值得看的问题 |
|---|---|---|
| [deepseek-ai/DeepGEMM-Ascend · fd5d22d][dg] | C++ 模板 JIT，底层 asc_* 指令接口、SIMT 元数据、SIMD 向量函数，单次混合核 launch | 如何让 AIC 和两个 AIV 按同一任务序列推进，并尽早归约已返回的 token |
| [cann/ops-transformer · 0ee3c91][ops] | MC2 MegaMoE，arch35 按数据类型选择 Wave 模板，另有条件编译的 Layered 分支 | 如何按 wave 交叠下一次 dispatch、本次 GMM1 与待处理的 GMM2/Combine |
| [cann/shmem · 1519ad0][shm] | ACLSHMEM 对称内存 + AscendC AIV + Catlass AIC，完整可运行示例 | 如何从源 rank 拉取量化行，按原 token 和 Top-K 槽位回写 |

SHMEM 示例明确标注 950PR 和 950DT。[DeepGEMM 官方说明][readme]给出 950DT 环境，本文只对固定提交的代码作判断。不能据此推定同一二进制、核数或性能适用于所有 950PR 配置。本文未在 NPU 上运行，未做速度排名。

## 2. DeepGEMM 的调用边界

下文路径相对 [DeepGEMM 固定提交][dg]，设备头文件以 `deep_gemm/include/deep_gemm/` 为根。Linear1/2 表示两层投影，文中的 L1 缓存表示片上存储。

1. [deep_gemm/mega/inference.py][py] 的 `SymmBuffer` 查询 workspace 大小，用 EP group 的 HCCL 通信名创建句柄。首次分配后有 NPU 同步和组 barrier。复用 base 要求同组、容量足够、按序使用并重新填写输入。初始化同步应从稳态 kernel 耗时中分开。
2. 调用方填入 `x / x_sf / topk_idx / topk_weights`。输入已量化，实际行数取自输出 `y.size(0)`。用 `transform_weights_for_mega_moe` 预排权重，再调用 `fp8_fp4_mega_moe`。结果写入传入的 y，可选本地专家累计接收计数、共享专家与 RMSNorm。
3. [csrc/apis/mega_moe.hpp][api] 校验形状、类型、句柄、地址表与容量。[csrc/jit_kernels/mega_moe.hpp][jit] 把 EP、专家数、容量、Top-K、H、I、低延迟模式、进度区大小、输出类型、是否 RMSNorm 等特化为模板参数。实际 token 数、clamp 和指针随 launch 传入。相同容量内改变实际行数通常无需为每个 T 单独编译。
4. [mega_moe.hpp:1207–1298][kernel] 的 `mega_moe_impl` 分派 AIC/AIV。源码中可见显式任务游标、事件和轮询推进，未见必须依赖 C++ coroutine 的证据。HCCL 通信名用于建立环境，热路径直接访问映射地址，不能据此把 dispatch 解释成一次 Host AllToAll。

### 2.1 入口硬约束

记 P 为 EP rank 数，E 为全局路由专家数，L=E/P，K 为 Top-K，C 为每 rank 注册容量，H 为隐藏维，I 为单专家中间维。

- 1 ≤ P < 256，E 能整除 P，0 < E ≤ 1024，L ≤ 512，1 ≤ K ≤ 32，共享专家数 0–2。C > 0 且 P×C×K < 2²⁴。高 8 位用于到达计数，低 24 位保存数值。
- H 为正且为 512 的倍数，I ≥ 512 且为 256 的倍数。该入口要求 fp8xfp4、SwiGLU、fast_math、recipe=(1,1,32)，输出连续 BF16 或 FP32。以上为主要必要条件，权重具体维序及 scale 形状还需通过 API 校验。
- [common.hpp][common] 定义 32 AIC、64 AIV、两个 locality domain。API 断言运行时核数等于 32，JIT 也按此 launch。即使库提供 set_num_sms，这个版本的 MegaMoE 也不能直接任意裁核。

## 3. 沿一条路由读设备流水

例设 P=8、E=64、K=2。rank 3 的 token 17 选择专家 9 和 42。连续分配时分别去 rank 1 的本地专家 1 和 rank 5 的本地专家 2。两份结果都回到 rank 3，分别占用 token 17 的槽 0 和 1。专家内行号可因其他 rank 的输入而变化，回写身份必须保留。

```text
源 rank     x + SF + (expert, weight, slot)
              │ 路由记录 → 目标专家前缀
目标 AIV1     └─ pull x/SF → 分组输入 GM ─────────────────────┐
目标 AIV0        FP4 权重 → FP8 NZ → L1 B                    │
目标 AIC         Linear1 ←──────────────────────────────────┘
                    ↓ FIX
目标 AIV1        SwiGLU × 路由权重 → MXFP8 + SF → GM
目标 AIC         Linear2 → BF16 行缓冲
目标 AIV1        push → 源 rank 的 (token, slot) → 发布进度
源 AIV0/1        等所需输入可读 → FP32 累加 → 可选 RMSNorm → y
```

### 3.1 路由控制信息先行，目标端拉取数据

[comm/mega_moe.hpp:95 起][comm] 把路由统计、源前缀和可选反向映射放在同一段元数据处理里。AIV0 按专家范围扫描路由，把权重与索引一起发送，避免接收方对每条路由再远程读取一个标量。接收端按来源计数做前缀，确定各来源在本地专家行区间中的位置。前缀可用和全部元数据结束是两个状态，首批专家可以先启动。

[主核:843–962][kernel] 中 AIV1 根据前缀定位源行，经 MTE2 拉入 token 和 scale，再经 MTE3 写本地分组缓冲。搬运期间复制 FP32 权重位模式，并记录高 8 位源 rank、低 24 位 combine 行号。源行遍历可用与行数互质的步长置换，避免重复或遗漏。这里改变的是访问顺序，专家计数保持不变。

以 H=7168 为例，每条远端路由的输入有效载荷约为 7168 B FP8 加 224 B scale，返回 BF16 为 14336 B。假设逐路由搬运且无复用，两向共 21728 B，其中回写约占 66%。这只估算有效数据，未计协议、元数据、对齐、本地路由和缓存效应。分析带宽时应单独测回写。

### 3.2 权重展开、MAD 和片上存储

[权重预处理][py] 将第一层 gate/up 各取 128 列交错成 256 列块，scale 同步重排。一个输出块即可成对激活。路由权重矩阵用 int8 容器打包 FP4，共享专家矩阵走 FP8。每两个 E8M0 scale 合入 int16。

[simd/mega_moe.hpp][simd] 中 AIV0 将 FP4 展开为原值除以 64 的 FP8，预处理把对应 scale 指数加 6。数学上 `(w/64) × (s×64) = w×s`。指数 255 保留，249–254 会被 Python 拒绝。漏做补偿或重复执行预处理都会破坏数值。这里的 FP8×FP4 描述外部格式，分析 Cube 输入时要计入向量展开和 NZ 搬运。

| 资源 | 固定提交的安排 | 生产与消费关系 |
|---|---|---|
| L1 A / B | 各 3×64 KiB，共享与路由 B 复用同一区域 | AIV0 的 MTE3 写路由 B，AIC 的 MTE1 读取并返还空槽 |
| L1 A/B scale | 各 4×16 KiB | scale 与矩阵数据分别管理就绪事件 |
| L0A / L0B | 各 2×32 KiB | MTE1 与 MAD 双缓冲 |
| AIV1 UB | 两个 128 行后处理槽，拉取 3 级 | FIX 交付结果，向量计算与 MTE3 写完后归还槽位 |

[主核:20–101、715–718][kernel] 将逻辑 M、N 块固定为 256。实际有效行数 ≤128 时选 MAD_M=128，否则选 256。调度计数和 GM 步长保持稳定，小专家可以用较小的计算形状。逻辑块大小和单次 MAD 形状需要分别理解。

### 3.3 为什么两次矩阵乘能交错

[scheduler/mega_moe.hpp][sched] 用非空专家游标把逻辑 M 块映射为专家、行起点和有效行数，并在该专家各块间平衡尾行。AIC 与 AIV 重放相同任务顺序。N 块分到两个域，域内 16 个 AIC 循环领任务。元数据暂缺返回 kNone，所有任务耗尽才返回 kDone。

调度器从下一波 Linear2 反推必须完成多少 Linear1。令 n1、n2 为每个 M 块在本域的两层 N 块数，b2 为 Linear2 任务游标，T2 为其总任务数。两层均有剩余时，核心判断可简化为

```text
required = ceil(min(b2 + 16, T2) / n2) × n1
lookahead = low_latency ? 2 × n1 : 16
继续发 Linear1 的条件为 b1 < required + lookahead
```

例如 H=7168、I=3072 时，第一层输出 6144 列，本域 n1=12，第二层 n2=14。若 T2≥16，首波 16 个 Linear2 任务跨两个 M 块，至少需要 24 个 Linear1 任务。普通模式判断阈值为 40，低延迟为 48。阈值控制发任务的方向，实际按域内波次推进，数据仍须等就绪信号。共享 Linear1 优先，普通模式在元数据就绪后可优先做共享 Linear2，低延迟模式将共享 Linear2 推迟到路由任务发完。

### 3.4 权重放置与回写

[主核:963–1139][kernel] 中 AIV1 等 FIX 交付 Linear1 分块，做 SwiGLU、乘路由系数、量化并存出中间激活与 scale。Linear2 完成后，路由结果进入环形缓冲，共享结果进入本地 combine 区。AIV1 将 BF16 行写回源 rank 的映射 UBMEM 地址，同一 MTE3 队列先写载荷再发布进度。即使某个参与核分到零行，也需按协议参与完成通知。

忽略 clamp 和舍入时，标量权重可以移过线性层。但对量化算子，`W2(Q(p·a))` 与 `p·W2(Q(a))` 一般不等价。这里 a 为 SwiGLU 输出，p 为路由系数，Q 含量化和反量化。对比 SHMEM 时应保留两份匹配各自量化位置的参考。FP32 输出也无法恢复已在 BF16 回写时舍弃的精度。

### 3.5 进度与跨轮复用

[layout/mega_moe.hpp][layout] 定义四类逻辑进度和四个计数分片。分片单调递增，读取其和判断进度。不同阶段计数单位可能是核或 N 块，不能把所有计数解释成 token 数。

| 进度 | 消费方可以做什么 | 过早发布的后果 |
|---|---|---|
| kDispatched | Linear1 读取分组输入 | 读取上一轮行或旧 scale |
| kLinear1Ready | Linear2 读取量化激活 | 部分列仍未写完 |
| kLinear2Ready | AIV1 取 BF16 输出 | 推送未完成的专家行 |
| kCombineSent | 跟踪生产端已完成的回写前缀 | 源端可能归约旧槽位 |

[主核:145–316、725–745、1239–1298][kernel] 将 token 按 AIV 编号轮转分配。提前归约时使用完成位图和通道游标，按路由顺序累加并纳入可选共享输出。两个 AIV 分别通知 AIC 本地工作区读操作已结束，AIC 汇合后清理控制区、记录上一轮元数据范围并发布 epoch。此时最终输出写入仍可继续。调试连续调用时，应区分跨 rank 载荷可见、本地读者退出、最终 y 写完这三个时点。

## 4. 低延迟选择的反直觉之处

[JIT 选择逻辑][jit] 使用注册容量 C，避免各 rank 因实际 T 不同走不同协议。默认开启条件为

```text
L ≤ 16 且 L × ceil(C × K / (L × 256)) ≤ 16
```

例如 P=8、E=64、K=8 时 L=8。C=512 得到 16，C=513 得到 24。即使实际都只有 32 行，默认路径也会改变。若 P=8、E=384，则 L=48，默认关闭。显式 True 要求所有 rank 一致、每 rank 实际 T≤4096、每个 token 的专家互异。4096 是快速元数据槽位上限，不能直接当作自动切换阈值。

| 机制 | 普通模式 | 低延迟模式 |
|---|---|---|
| 路由依赖 | 构建反向映射以定位生产块 | 等最终完成前缀，减少跟踪开销 |
| AIV1 | 通信及后处理后利用空隙提前归约 | 优先首批拉取和回写，尾部预取归约 |
| UB | 提前归约时 push 留 3 级 | 无提前归约时可扩至最多 32 级，受剩余 UB 限制 |

因此应把 C 和 T 分开扫描。提前归约能否获益取决于返回时序、热点专家及 UB 竞争，源码本身无法给出性能交叉点。

## 5. 两套 CANN 源码怎么读

### 5.1 ops-transformer 的 A8W4 Wave

从 [arch35 目录][ops] 依次打开以下文件。这个提交的通用主体叫 mega_moe_arch35.h，旧资料中的 mega_moe.h 路径可能失效。

1. `mega_moe_apt.cpp:24–100` 通过 MegaMoeMteWave 特化选择 A8W8、A8W4、A4W4 或 A16W16。Layered 受 ENABLE_MEGA_MOE_LAYERED_KERNEL 控制，拓扑分派另见 RunLayeredMoeByTopology。模板存在不保证安装包开启了相应分支。
2. `mega_moe_arch35.h:1517–1551` 的 ProcessWave 组织可选共享 GMM1、路由专家阶段、可选共享 GMM2 和最终 unpermute。共享 GMM1、路由 GMM1 和 GMM2 分开管理事件，尾部统一回收 ACK，逐 tile 限流和 UB 复用等待仍保留。
3. `mega_moe_wave_a8w4.h:427–499` 的 RunMoeExpertLoop 调用 ProcessNextDispatchAndCurrentGmm1，产生 ExpertTokenRange。根据分支立即执行当前范围或先消费 pendingWaveRange，退出循环时排空剩余范围。追查最后一波漏算时重点看 491 行附近。具体计算继续读 stage/mega_moe_gmm1_activation_arch35.h 和 stage/mega_moe_gmm2_combine_arch35.h。

sgl-kernel-npu 的 [mega_moe 接口说明](https://github.com/sgl-project/sgl-kernel-npu/blob/e7d1ef85aec08bd55d7ebbdbc1220fb82b3125d9/docs/api/zh/operators/moe/mega_moe.md) 与 [Python 包装](https://github.com/sgl-project/sgl-kernel-npu/blob/e7d1ef85aec08bd55d7ebbdbc1220fb82b3125d9/python/sgl_kernel_npu/sgl_kernel_npu/operators/moe/mega_moe.py) 指向 cann_ops_transformer。auto 与该 provider 共用实现。接口说明引用的上游版本为 be9c0b2，与本文内核快照不同。接入时先核对实际 provider 的版本、权重布局和 buffer 生命周期。

### 5.2 SHMEM 的完整样例

[示例目录与运行说明][shm] 中的 scripts/run_shmem_mega_moe_arch35.sh 提供运行入口。以下路径相对 kernel/arch35。

- `shmem_mega_moe_kernel.h` 负责主流程。QuantizeLocalTokens 将 BF16 输入转为 E4M3 或 E5M2，生成 E8M0 scale。CountReceivedTokens 统计各来源行数，BuildRoutingMetadataAndDispatch 在 max_received_tokens 容量内从远端拉取数据并记录源 rank、token、槽位与权重。分配容量时应检查单个热点专家的接收量。
- `shmem_mega_moe_catlass_pipeline.h` 和 `shmem_mega_moe_swiglu_epilogue.h` 对应两次 MXFP8 GEMM 与中间激活再量化。AIC/AIV 用独立标志和乒乓缓冲交接。
- `shmem_mega_moe_combine_pipeline.h` 与 `shmem_mega_moe_memory_layout.h` 对照阅读。样例 Host 固定 COMBINE_NO_QUANT，BF16 结果写回源端 combinedTokens。跨 rank 阶段同步后由 CombineRoutedTokens 加权聚合。样例仍有全局同步，不能仅凭单边地址访问推断全程无屏障。

## 6. 三种实现怎么跨卡通信

先固定比较范围。下文分别跟踪 [DeepGEMM][dg] 的普通与低延迟路径、[ops-transformer][ops] 的 arch35 A8W4 MTE Wave 直连路径（无去重、BF16 回传），以及 [SHMEM][shm] 样例默认的 COMBINE_NO_QUANT。Layered 单列讨论。这里的 **Push 和 Pull 都以发起访存的一侧为准**。例如数据从源卡到专家卡，若专家卡主动读源卡，这一步就叫 Pull。

**三条直连路径的主数据方向相同。源卡推路由信息，专家卡拉输入，专家卡再把结果推回源卡。差别最大的是两次放行条件，即专家卡何时能读输入，源卡何时能读回传结果。**

| 问题 | DeepGEMM-Ascend | ops-transformer 直连 Wave | SHMEM 示例 |
|---|---|---|---|
| 如何找到对端 | SymBuffer::map 用对端偏移映射地址 | rank 通信窗口基址加布局偏移 | GetRemoteAddress 用对称区基址、rank 和偏移 |
| 源卡先发什么 | 每条有效路由的索引和 FP32 权重位模式，另有计数 | 先发专家对应的 Top-K 下标，再发布带轮次的 count | 按专家写路由位图，槽尾附命中数 |
| 专家卡何时取数 | 来源前缀可用，快速路径还要检查记录到达位 | 检查计数表的轮次，按 wave 处理有效行 | 掩码与量化行写好，第一次跨 rank 同步完成 |
| 输入如何搬 | AIV1 拉 x 和 SF，写分组缓冲 | 从源窗口拉对齐的 token + scale 记录 | 从源对称区拉量化行，在本地拆出数据与 scale |
| 计算如何穿插 | 按 M 块推进，Linear1 前瞻，Linear2 跟进 | 下一批 Dispatch 与当前 GMM1 配合，可暂存一批待做 GMM2 | 遍历专家做第一投影和激活，收尾后再遍历做第二投影和回写 |
| 源卡何时归约 | 普通模式可按生产块完成前缀提前归约，低延迟等最终标记 | 全组完成发送后再 unpermute | 第二次跨 rank 同步后再遍历 Top-K |
| 路由系数在哪里乘 | 专家端 SwiGLU 后、中间再量化前 | 所选非去重路径在源端 unpermute 时加权 | 源端读取本地 routingWeightsBuffer 加权 |

### 6.1 同一条 token 路由在三张卡之间怎么走

沿用第 3 节，S 是 rank 3，A 是 rank 1，B 是 rank 5。token 17 的两个专家分别是 9 和 42。K=2 时，展平路由编号为 34 和 35。这个例子里 **输入只有第 17 行，返回却需要两个独立槽位**。专家内部重排后须保留源 rank 与原始路由位置。下图表示逻辑地址，物理偏移还可能含对齐、分片和缓冲轮次。

```text
时间向下       S（源）                     A（专家 9）       B（专家 42）
控制信息       为路由 34 写 A 的元数据 ───► 接收
               为路由 35 写 B 的元数据 ──────────────────► 接收
输入载荷       x[17], SF[17] ◄── 发起读 ── A
               x[17], SF[17] ◄─────────────── 发起读 ─── B
计算                                       FFN(9)           FFN(42)
回传           slot[34] ◄────── 写结果 ─── A
               slot[35] ◄──────────────────── 写结果 ─── B
本地聚合       确认两槽可见，按各自协议加权或直接求和，写 y[17]
```

图中输入行的箭头表示**读请求**，读回的数据从 S 流向 A、B。若两个专家同在 A，无去重时两条路由仍可各自读取第 17 行。若启用按目标 rank 去重，可以先搬一次再在目标侧展开。是否真的节省链路流量，还取决于具体分支、缓存和数据布局。

### 6.2 DeepGEMM 的两次通知

**第一次通知解决输入可读性。** [元数据 VF][comm] 在源 AIV0 上把 weight 的 32 位模式放入 64 位记录高半部，低半部放展平路由编号。普通模式写完记录后执行 fence 和线程同步再发 count。接收端对每个本地专家按来源做前缀和。例如四个来源的行数为 [2,0,3,1]，累计结束位置是 [2,2,5,6]，第 2 号来源占行区间 [2,5)。快速路径允许计数先行，每条记录另带到达位，不能仅凭总行数就消费尚未到达的索引。AIV1 据此拉输入，写完本地行再更新 kDispatched。

**第二次通知解决回传可读性。** [主核 1086–1204 行][kernel] 中有两层完成状态，区分它们对排查偶发错数很重要。

1. 专家卡的 AIV1 将 BF16 行写到各源卡，排在相应写操作后面的本地 kCombineSent 记录生产进度。一个核写完自己的行，尚不能代表整批生产者写完。
2. 普通模式的 advance_combine_completion 以最多 16 个路由 M 块为一段，检查段尾进度达到所需核数，执行 DSB_DDR 后向各 peer 发布 combine_ready_prefix。若共有 37 块，可观察到 16、32、最终全 1 哨兵。16 表示逻辑块 [0,16) 已完成，单位是块，不能理解为 16 个 token。
3. 源端用反向映射找到每条路由的生产块。若 A 的路由位于块 2、B 的位于块 19，则两端都只发布 16 时，token 17 仍不能归约。B 发布 32 或最终哨兵后，若其他依赖也已满足，普通模式即可计算它，其他无关路由可以继续回传。
4. 低延迟模式省去上述逐路由反查和提前归约，先在生产卡汇合 MTE3 写操作，再发最终哨兵。只有一个完成段时，中间前缀本来就无法提供额外的分段机会。这解释了为何小批量值得测试另一种协议。

### 6.3 ops-transformer 的计数表和 Wave

源码要跨两个目录读。arch35 负责调度，[arch35_92/stage][opsstage] 包含复用的通信阶段。目录名中的 92 不代表本节切换到了其他硬件。

1. **准备本地窗口。** [ProcessInputPreparationStage][opsmain] 先准备本地输入，原始输入走量化，已量化输入走打包。SendTopkIdsIndexForExperts 写出索引。等待 INPUT_RESET_DONE_FLAG 和 TOKEN_DATA_READY_FLAG 后，才由 SendTopkIdsCountForExperts 写带本轮 tag 的计数。空 token 核也要参与事件。计数为零和上一轮的旧零，必须依靠轮次区分。
2. **接收并拉取。** [WaitForCountTable][opscount] 校验预期轮次。[token_dispatch][opspull] 用 tokenIndex × quantTokenScaleAlignBytes 定位源窗口，CopyGmToUb 拉一行，保存来源和槽位。索引提前到达只说明将来需要哪一行，不能单独证明该行已写好。
3. **按 wave 计算并回传。** [RunMoeExpertLoop][opswave] 用 ExpertTokenRange 描述本批范围。ProcessNextDispatchAndCurrentGmm1 推进下一批取数和当前批第一投影。GMM2 可以消费当前范围或上一批 pendingWaveRange，末尾排空。[回传代码][opspush] 根据路由选择目标 rank 的 combineSend 窗口，通过 CopyUbToGm 写结果。Wave 是任务调度单位，不等于一次网络报文。
4. **全组汇合。** [ProcessTokenUnpermuteStage][opsmain] 先执行 CrossRankSyncInWorldSize，再按配置进入配对或常规 unpermute。即使 token 17 两个槽位都已写好，源卡仍要经过这道同步。专家侧可以边计算边回写，源侧最终聚合仍有全组等待。

**Layered 的额外依赖。** [拓扑入口][opstopo] 按编译开关和 topoType 选择 URMA、UBOE 或 URMA_ROCE 分支。追踪 [分层通信代码][opslayer] 时，应在源 rank 和目标专家之间再画出中继角色。Dispatch 分提交与确认，旧 wave 缓冲回绕前要等 peer 读完并释放 epoch。启用 Server Combine 去重时，中继按服务器构造 token 列表，检查贡献是否齐全再归约转发。这里需同时跟踪网络提交、对端确认和旧缓冲可覆盖三个时点。仅凭 A8W4 无法判断运行时走直连还是分层。

### 6.4 SHMEM 的位图和两次跨卡同步

[shmem_mega_moe_kernel.h][shkernel] 的 1095–1178 行给出了完整顺序。对称内存提供地址映射，样例自己实现了同步协议。

1. **先写位图。** BuildSendMasks 对每个全局专家比较展平的路由表，生成掩码和命中数，写到目标卡 inboundMask 的槽位 `本地专家号 × P + 源 rank`。示例中 A 收到槽 11 的第 34 位，B 收到槽 19 的第 35 位。两张卡各自在自己的地址空间取槽。
2. **再开放输入。** QuantizeLocalTokens 把本地 BF16 行量化后写入 quantizedTokens。第一次 SynchronizeRanks 让接收端能安全读取掩码和数据。每个 AIV 分担部分 peer，把递增的 generation 写到对端本 rank 对应的位置，并轮询本地相应 peer 的标记，最后通过 SyncAll 汇合本卡 AIV。这里有明确的跨卡协议，单独调用 SyncAll 不能替代它。
3. **按专家拉行。** CountReceivedTokens 统计接收量，BuildRoutingMetadataAndDispatch 从命中的路由编号恢复 tokenIndex 和 slot。例如 35 整除 2 得 17，余数为 1。GetRemoteAddress 定位源量化区，DataCopy 拉到 UB，再分开存到 receivedTokenData 和 receivedTokenScales。第一轮专家循环结束后执行 FinishFirstProjectionSync，随后第二轮专家循环执行第二投影和结果回传。
4. **再开放输出。** BF16 结果回到源端 combinedTokens。第二次 SynchronizeRanks 后，CombineRoutedTokens 按 `(token × K + slot) × H` 读取，转 FP32，使用源端保留的权重聚合。因此路由回写元数据只需要定位结果，源端仍持有加权所需信息。

### 6.5 如何判断慢在哪里

| 可观察现象 | 优先核查 | 对照实验 |
|---|---|---|
| 首次 GMM1 启动晚 | DeepGEMM 来源前缀和记录到达位、Wave 计数表轮次、SHMEM 第一次同步 | 固定总路由数，只改变非空专家数和来源分布 |
| 中间 Cube 经常断流 | 输入拉取、权重展开、激活槽归还、下一 wave 是否有可执行行 | 固定 shape，对照本地路由和跨卡路由，保持各专家行数一致 |
| 大部分回写结束但源端迟迟不聚合 | DeepGEMM 最慢依赖的完成前缀，Wave 全组同步，SHMEM 第二次同步 | 制造一个慢专家，对比依赖它和不依赖它的 token 的聚合开始时间 |
| 连续两轮才错或挂起 | count tag、generation、epoch、空核通知以及缓冲回绕 | 大小批交替，加入空 rank，逐轮检查槽位归属和旧标记 |

性能对照需同时记录每个 rank 的首行输入可读、首个 GMM1、最后一次远端写、源端开始聚合和输出完成。跨设备时间戳未校准时，先比较各卡内部时间差。上述差别是从固定版本推导出的等待关系，实际等待时长需要设备时间线验证。

## 7. 复现与选型

已有 SGL 接口优先以 ops-transformer 为基线。研究对称内存和回写正确性可从 SHMEM 示例开始。针对固定 FP8×FP4 模型研究小批量时，先验证 DeepGEMM 的权重变换和容量选择，再考虑移植调度。三者输入量化边界不同，需同时报告 kernel 与端到端耗时。

在满足 [上游安装要求][readme] 的 8 卡环境，从 DeepGEMM-Ascend 根目录运行 [上游测试][test]。以下为建议命令，未实机执行。

```bash
python tests/test_mega_moe.py --num-processes 8 --hidden 7168 \
  --intermediate-hidden 3072 --num-experts 384 --num-topk 6 \
  --num-tokens 64 256 4096 --num-shared-experts 1
```

| 验证维度 | 建议用例与判据 |
|---|---|
| 路由 | 固定随机种子，均匀、单热点、空 rank、空专家。无丢弃且全有效时，全局接收行数应为各 rank 的 T×K 之和。再检查每个源槽位恰好返回一次 |
| 分块与复用 | 构造专家接收行数 127/128/129、255/256/257，连续交替大小批，检查尾行、旧数据和挂起 |
| 数值 | 分别比对展开权重、加权激活、量化 scale、BF16 专家行、最终输出。独立开关共享专家和 RMSNorm，记录最大绝对误差、相对误差与非有限数 |
| 调度 | 用第 4 节的配置固定 T 改 C，再固定 C 改 T。合法范围内全组一致切换 True/False/None。记录首波等待与最后一条回写到输出完成的时间 |
| 性能 | 分离首次 JIT、buffer 初始化、离线排权、输入量化和稳态执行。预热后按每轮最慢 rank 汇总 P50/P99，附各专家行数直方图、芯片型号、CANN、编译器和提交号 |

可继续阅读 [msprof 脚本][prof]。若出现 AIC 空闲，先分辨是在等路由输入、AIV0 权重展开还是 AIV1 返还后处理槽。若尾部过长，对照最慢专家的 Linear2 完成、最后一次远端写和源端归约时间。仅凭整核耗时无法区分这些原因。

[dg]: https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
[ops]: https://gitcode.com/cann/ops-transformer/tree/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35
[shm]: https://gitcode.com/cann/shmem/tree/1519ad018ccdea471c14fa5e5ba94d0f5906c215/examples/shmem_mega_moe
[readme]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md
[py]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/mega/inference.py
[api]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/apis/mega_moe.hpp
[jit]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/jit_kernels/mega_moe.hpp
[test]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/tests/test_mega_moe.py
[prof]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/scripts/profiling/msprof_mega_moe.py
[kernel]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp
[common]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/common.hpp
[comm]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/comm/mega_moe.hpp
[sched]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/scheduler/mega_moe.hpp
[simd]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/simd/mega_moe.hpp
[layout]: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/layout/mega_moe.hpp

[opsstage]: https://gitcode.com/cann/ops-transformer/tree/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35_92/stage
[opsmain]: https://gitcode.com/cann/ops-transformer/blob/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35/mega_moe_arch35.h
[opscount]: https://gitcode.com/cann/ops-transformer/blob/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35_92/stage/mega_moe_expert_count.h
[opspull]: https://gitcode.com/cann/ops-transformer/blob/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35_92/stage/mega_moe_token_dispatch.h
[opswave]: https://gitcode.com/cann/ops-transformer/blob/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35/mega_moe_wave_a8w4.h
[opspush]: https://gitcode.com/cann/ops-transformer/blob/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35_92/stage/mega_moe_gmm2_combine.h
[opstopo]: https://gitcode.com/cann/ops-transformer/blob/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35/mega_moe_apt.cpp
[opslayer]: https://gitcode.com/cann/ops-transformer/tree/0ee3c9137b6edc68f4cace7b0ac3fd2977a4858b/mc2/mega_moe/op_kernel/arch35_92/stage/layered
[shkernel]: https://gitcode.com/cann/shmem/blob/1519ad018ccdea471c14fa5e5ba94d0f5906c215/examples/shmem_mega_moe/kernel/arch35/shmem_mega_moe_kernel.h
