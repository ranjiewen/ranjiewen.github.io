---
title: SGLang ReplaySSM · KDA 状态提交与 GDN 延迟合并
sidebar:
  label: ReplaySSM 延迟合并
  order: 50
---

2026-12-27 · SGLang · 线性注意力与投机解码

**ReplaySSM 延迟了哪一步？** KDA 单步解码可以延后写回完整状态。KDA 投机验证等接受长度确定后，在当轮提交时重放。GDN 的 Lazy ReplaySSM 还能让已接受的更新跨轮保留在环形缓存里。第 4 节对比两种提交时机，第 6 节讨论 Ascend KDA 的适配方案。

分析基于 SGLang 提交 `28835ce90`，入口为 [KDAAttnBackend](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/linear/kda_backend.py#L474)。原文来自本地 `sgl-kernel-npu/docs/KDA-ReplaySSM.md`。下文链接定位到该分支可公开访问的基线 `ca30f0632`，第 4.4～4.5 节补充 GDN 延迟合并机制。

Kimi Delta Attention（KDA）用 `temporal` 保存递推状态。每个 token 对状态的更新可以用一组向量表示。ReplaySSM 利用这一点，在单步解码时减少完整矩阵的写回，在投机验证时省去每个候选 token 的完整状态快照。

## 1. 两条执行路径

[![Decode 按缓冲条件分流，Extend 区分预填充和目标验证，验证时按缓存选择重放或快照。](/llm-inference/sglang/kda-replayssm/dispatch.svg)](/llm-inference/sglang/kda-replayssm/dispatch.svg)

点击任意流程图可打开原图。

| 对比项 | 单步解码 Decode | 投机验证 Spec Verify |
|---|---|---|
| 启用开关 | `--enable-linear-replayssm` | `--enable-linear-replayssm-spec` |
| 主要目标 | 减少 HBM 写带宽 | 降低验证阶段临时显存占用 |
| 缓存内容 | 修正向量 d、归一化后的 k、对数衰减 g | rawk、rawv、g、β |
| 完整状态写回 | 每 L 步一次 | 每轮接受长度确定后 |
| 额外计算 | 每步从检查点和增量重建状态 | 提交时重放接受前缀 |
| 轮次之间的状态 | 完整检查点可能落后于逻辑状态 | 提交后 temporal 就是最新状态 |

两个开关默认关闭且互斥。`--linear-replayssm-cache-len` 指定窗口容量 L，默认值为 16。参见[参数定义](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/arg_groups/fields/exec_.py#L691)和[配置检查](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/arg_groups/attention_hook.py#L414)。

| 入口 | 条件 | 状态处理 |
| --- | --- | --- |
| `forward_decode` | 缓冲解码条件满足 | 从检查点和历史向量计算输出 |
| `forward_decode` | 其他情况 | 普通递推，直接更新状态 |
| `forward_extend` | 普通 Prefill | 计算并保存状态 |
| `_forward_target_verify` | 分配了 `replayssm_rawv` | 记录递推输入，提交时重放 |
| `_forward_target_verify` | 未分配 | 保存逐步快照，提交时选取 |

## 2. 为什么可以重放

以下按单个 V 头说明。持久状态 S 的物理形状为 `[V, K]`。KDA 为每个 K 通道计算独立的衰减量 g，β 是每个 V 头的标量。忽略批次和分块细节后，每步递推等价于以下伪代码。

```python
k = rawk / sqrt(sum(rawk * rawk) + 1e-6)
q = l2norm(q) * scale
decayed = state * exp(g)[None, :]       # 沿 K 维逐列衰减
d = beta * (rawv - decayed @ k)         # 长度为 V 的修正向量
state = decayed + outer(d, k)           # [V, K] 的秩一更新
out = state @ q
```

普通解码已经算出了 d，可以直接缓存它。投机验证保留计算 d 所需的输入，等接受长度确定后重算。**Q 只用于生成输出，恢复状态时不需要 Q。**

## 3. 单步解码如何减少写回

[forward_decode](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/linear/kda_backend.py#L803) 先执行因果卷积，再把处理后的 QKV 和缓存参数传给 [TritonKDAKernel.packed_decode](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py#L64)。每个请求每步输入一个 token。

### 3.1 接口与布局

B 为批次请求数，N 为状态槽数，H 和 HV 分别为 K 头数和 V 头数，K 和 V 为对应头维度。以下均为单层视图。

| 核心参数 | 形状 | 用途 |
|---|---|---|
| `mixed_qkv` | `[B, 2*H*K + HV*V]` | 卷积和 SiLU 后的 QKV |
| `a`、`dt_bias` | `[B, HV, K]`、`[HV, K]` | 衰减门输入和偏置 |
| `b`、`A_log` | `[B, HV]`、`[HV]` | 更新门输入和衰减参数 |
| `initial_state` | `[N, HV, V, K]` | 读取检查点，写回时原地更新 |
| `d_cache` | `[N, HV, L, V]` | 历史修正向量 |
| `k_cache` | `[N, H, L, K]` | 历史归一化键 |
| `g_cache` | `[N, HV, L, K]` | FP32 逐通道对数衰减 |
| `ssm_state_indices` | `[B]` | 请求对应的物理槽号 |
| `write_pos`、`force_flush` | 各 `[B]` | int32 游标和可选强制写回标记 |
| `out` | `[B, 1, HV, V]` | 后端转置后返回 `[1, B, HV, V]` |

### 3.2 状态重建与写回

[![将衰减后的检查点与历史增量合并，计算当前输出，窗口未满追加向量，满时写回完整状态。](/llm-inference/sglang/kda-replayssm/decode.svg)](/llm-inference/sglang/kda-replayssm/decode.svg)

累计衰减由有效历史中 g 的前缀和与总和计算，按 K 通道施加。只读取下标小于 `write_pos` 的记录。

例如 L = 4 时，前三步分别在下标 0、1、2 写入向量。第四步读取这三条记录，合并当前 token 的更新并写回完整状态。游标归零后，旧记录即使仍在显存中也不会参与计算。

- [元数据管理](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py#L278)每次 forward 只推进一次游标，所有 KDA 层共享本步的游标快照。通用内核支持强制写回，当前 KDA 不使用 GDN 的 radix 边界强制写回。
- [Triton 缓冲解码内核](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/fused_recurrent_linear_replayssm.py#L262)每步仍读取完整检查点。KDA 的逐通道门控增加了缓存读量和重建计算，普通 packed decode 可能更快。
- Triton 缓冲分支要求 d、k、g、游标均存在且 `lower_bound is None`。安全门控会跳过该分支。仅看到分配了 d、k 缓冲区，不能判断缓冲解码已经生效。

## 4. 投机验证如何提交状态

### 4.1 Verify 阶段

[_forward_target_verify](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/linear/kda_backend.py#L1313) 以 `replayssm_rawv is not None` 判断是否启用重放。常规验证保存每一步的完整状态。重放模式下，`intermediate_ssm` 为空，验证仍计算所有候选 token 的输出，并保留本轮开始时的持久状态。

以 [Triton 验证接口](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py#L197)为例，`cache_ring=True` 开启窗口写入，`disable_state_update=True` 禁止覆盖持久状态，`intermediate_states_buffer=None` 关闭逐步快照。

| 单层窗口字段 | 形状 | 记录时机和类型 |
|---|---|---|
| `replayssm_rawk` | `[N, H, L, K]` | 卷积和 SiLU 后、L2 归一化前的 K，激活类型 |
| `replayssm_rawv` | `[N, HV, L, V]` | 卷积和 SiLU 后、Delta 修正前的 V，激活类型 |
| `replayssm_g` | `[N, HV, L, K]` | 已计算的逐通道对数衰减，FP32 |
| `replayssm_beta` | `[N, HV, L]` | 已计算的更新门，FP32 |

这里 N 是窗口行数，可能与持久状态槽数不同。[窗口写入逻辑](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L430)在门控计算之后、K 归一化和 V 修正之前执行。KDA 每轮从下标 0 开始覆盖窗口，提交后无须维护跨轮环形游标。

### 4.2 Commit 阶段

[![验证 8 步，接受前 3 步。SSM 重放下标 0 至 2 得到 S3，卷积复制下标 2 得到 C3。](/llm-inference/sglang/kda-replayssm/commit.svg)](/llm-inference/sglang/kda-replayssm/commit.svg)

| 时点 | SSM 状态 | 卷积窗口 |
| --- | --- | --- |
| 验证 8 步 | 从 S0 生成 8 步输出，记录各步的 rawk、rawv、g、β，保留 S0 | 保存 8 步窗口 |
| 接受 3 步（含 bonus） | 按下标 0、1、2 顺序重放，写回 S3 | 复制下标 2 的窗口，得到 C3 |
| 下一轮入口 | 从 S3 开始 | 从 C3 开始 |

对于线性候选链，`accept_lens` 已包含 bonus token，最后接受位置为 `accept_lens - 1`。上例中后五条记录不参与提交。若接受前缀跨过跟踪边界，内核还会把指定步骤更新后的状态写入跟踪槽。

两条调用路径最终汇入 [commit_kda_replayssm_after_verify](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/kda_replayssm_spec_decode.py#L347)。

- [通用提交路径](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/speculative/spec_utils.py#L1405)直接传入 `accept_lens`。
- [DSpark / DFlash 直接提交路径](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py#L1669)通过 `last_correct_step_indices + 1` 得到提交长度。

[Exact Fold 内核](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/kda_replayssm_spec_decode.py#L147)沿时间顺序执行第 2 节中的状态更新，跳过 Q 和输出计算。[多层入口](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/kda_replayssm_spec_decode.py#L264)将层号和 V 头合并到同一网格维度，一次启动处理所有层。卷积则利用已有的中间窗口，按最后接受位置直接复制。

### 4.3 接入时必须保持的约束

- **候选拓扑**：仅支持线性链，`speculative_eagle_topk` 为 1 或未设置。树形候选的接受路径未必是连续前缀。
- **行号一致性**：`state_batch_indices` 指向持久状态槽。窗口独立分配时，`ring_indices` 必须沿用本轮验证解析出的行号。变长批次按各请求的有效长度提交，跳过填充行。
- **窗口容量**：[常规 MambaPool](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/mem_cache/memory_pool.py#L867)要求 L 为 2 的幂且至少覆盖一个最大验证窗口。[统一内存声明路径](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/mem_cache/kv/decl.py#L365)要求 L 为 2 的幂且至少覆盖两个最大验证窗口。两处检查不同，部署时应按实际分配路径确认。

### 4.4 SGLang 的 Lazy ReplaySSM：何时合并完整状态

这里的 Lazy 指 GDN 投机解码中的 **lazy fold（延迟合并）**。采样一结束，系统就知道哪些 token 被接受，可以立即更新请求的逻辑进度。把这些更新合并成一整块 `temporal` 矩阵的工作可以留到后面。要判断状态是否最新，必须同时看检查点和有效历史。这个策略由 [GDN 提交分支](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/speculative/spec_utils.py#L1364)选择，不能从前缀缓存选项 `extra_buffer_lazy` 推断它是否启用。

下图以 GDN 通用 FP32 投机路径为例，假设未强制每轮合并，也没有额外的状态跟踪请求。两条分支接受的 token 相同，区别在于下一轮需要读取多少历史记录。

[![Lazy ReplaySSM 流程图：采样后根据历史长度决定保留增量还是写回检查点](/llm-inference/sglang/kda-replayssm/lazy-replayssm.svg)](/llm-inference/sglang/kda-replayssm/lazy-replayssm.svg)

**一次验证与提交**可以沿下面三步追踪。

1. **读取历史并计算输出**。[GDN Verify](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py#L10) 从检查点和环形缓存中的有效记录计算当前候选输出。它用分块 delta rule 直接求输出，无需逐个构造候选状态矩阵。历史的核心是修正向量 d、归一化键 k 和标量衰减 g，紧凑实现还保留 d 和 k 的低位残差。KDA 的 g 按通道变化，两套计算不能直接互换。
2. **只提交有效前缀**。[提交函数](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py#L1486)按请求取环形缓存行。对于从空历史开始、尚未触发合并的请求，接受 3 步就把 `write_pos` 从 0 推到 3。被拒绝的记录即使仍在显存中，也不进入下一轮有效历史，后续候选可覆盖这些位置。卷积窗口仍需恢复到最后接受的位置。
3. **按需合并**。`cache_base` 是历史起点，`write_pos` 是尚未合并的有效记录数，第 i 条记录位于 `(cache_base + i) % L`。达到容量条件时，提交阶段将有效历史合入检查点，并在[收尾内核](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py#L847)中推进起点、清零历史长度和标志。若跨过前缀缓存跟踪边界，还可以单独保存边界状态，不必截断当前请求的历史。

### 4.5 为什么窗口没满就触发合并

设窗口容量 L = 16，每轮最多验证 D = 4 步，初始检查点为 S0。假设走通用 GDN FP32 路径，不触发额外跟踪。按[游标更新内核](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py#L924)，在本轮得到新的历史长度 h 后，若 `h + 2 × D > L`，本次提交就安排合并。

[![窗口长度 16，每轮最多验证 4 步。累计接受 3、6、8 步时保留 S0，第 9 步触发合并并写回 S9。](/llm-inference/sglang/kda-replayssm/lazy-fold.svg)](/llm-inference/sglang/kda-replayssm/lazy-fold.svg)

| 轮次 | 本轮接受步数（含 bonus） | 合并前 h | 提交后的检查点 | 仍需回放的历史 |
| --- | ---: | ---: | --- | --- |
| 1 | 3 | 3 | S0 | 第 1～3 步 |
| 2 | 3 | 6 | S0 | 第 1～6 步 |
| 3 | 2 | 8 | S0 | 第 1～8 步 |
| 4 | 1 | 9 | S9 | 空，下一轮从槽位 9 开始 |

第 3 轮恰好等于 16，严格大于条件未成立。第 4 轮虽然还有 7 个空位，但若再接受一个完整窗口，就只剩 3 个位置，无法容纳之后的 4 步验证。采样器要读取整轮候选的输出，不能提前假设后几步会被拒绝。

**对照 KDA**。相同的接受序列下，第 4.2 节的 KDA Spec 每轮结束都会把 `temporal` 更新为 S3、S6、S8、S9。GDN 示例只在第 4 轮合并一次，但每轮可见的逻辑进度完全相同。收益来自减少完整状态写回，代价是每次验证要读更长的历史。上表只统计合并次数，不能据此推导加速比。

这条优化有明确的分发条件。该版本的通用 GDN 提交在 `temporal` 非 FP32 时设置 `fold_every_commit=True`，[DSpark / DFlash 的 GDN 直接提交](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py#L1722)也要求每轮合并。排查时先确认走的是 GDN 还是 KDA，再检查实际提交入口、状态类型和每轮提交后的游标。

## 5. KDA 投机验证的临时显存估算

假设单层、单请求、一个 K 头对应一个 V 头，K = V = 128，验证 8 步，L = 16，状态为 FP32，激活为 BF16。

| 存储项 | 计算方式 | 占用 |
|---|---|---:|
| 逐步保存完整状态 | 8 × 128 × 128 × 4 字节 | 512 KiB |
| 重放所需的四组记录 | 16 × (2 × 128 × 2 + 128 × 4 + 4) 字节 | 16.06 KiB |
| 当前实际分配的六组记录 | 四组记录再加 d、k 两组缓冲区 | 24.06 KiB |

[当前实现](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/mem_cache/memory_pool.py#L825)为保持解码分发行为，仍为 KDA 投机验证分配 d、k 两组缓冲区。在相同行数下，六组记录相对完整快照减少约 **95.3%**。此比例仅针对上述临时存储，不含持久状态、卷积窗口和额外槽位，不能直接用于估算整机显存或吞吐提升。

## 6. Ascend NPU 适配建议

当前 [Ascend 验证入口](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L356)要求 `intermediate_ssm` 非空。[提交路径](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L540)通过 `move_intermediate_cache_kda` 复制选定快照。直接开启 Spec ReplaySSM 会与这条验证路径的缓存要求冲突。

### 6.1 懒加载方案：在下一轮 KDA 状态更新时重放

这里的“懒加载”指延迟计算并写回完整 SSM 状态。采样结束时就确定接受了哪些 token，下一次需要使用状态时才执行重放。以下将负责递推的模块称为 KDA 状态更新模块。

三种实现的重放时机不同。

| 路径 | 本轮提交时 | 下一轮读取时 |
|---|---|---|
| [当前 KDA Spec](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/kda_replayssm_spec_decode.py#L347) | 每轮重放接受前缀并写回 | 直接读取最新 temporal |
| [GDN 循环缓存](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py#L1486) | 按接受数推进游标，按容量和跟踪需求合并状态 | 可从检查点和历史增量计算输出 |
| 建议的 Ascend KDA 延迟重放 | 记录接受长度和窗口位置，处理卷积回滚 | 在状态更新模块内先重放上一轮，再验证本轮 |

以下是建议的时序，当前 Ascend 路径尚未实现。其中 `pending_len`（接受长度）和 `pending_row`（窗口行号） 是建议新增的每请求元数据。

[![采样后保留接受前缀，回滚卷积。下轮验证或导出之前重放旧记录，写回已接受的状态，再使用新窗口。](/llm-inference/sglang/kda-replayssm/ascend.svg)](/llm-inference/sglang/kda-replayssm/ascend.svg)

例如第 r 轮从 S0 验证 8 步并接受 3 步。此时逻辑状态已是 S3，物理 `temporal` 仍是 S0。第 r+1 轮先读取旧窗口下标 0、1、2，在片上得到 S3。把 S3 保存为新的检查点后，直接用片上的 S3 计算新候选。新候选的末态尚未经过采样，不能覆盖 S3。

**实现约束**

- 旧窗口必须保留到对应层读完。复用同一窗口时应保证先读后写，存在并发覆盖时可用双缓冲。双缓冲的额外空间需单独计入第 5 节估算。
- 各层共用同一份待重放元数据，全部相关层消费后才能清除或替换。按稳定的请求行号关联窗口，避免批次重排造成错读。首次进入和已完成重放的请求直接使用检查点。
- 前缀缓存复制、状态迁移等需要完整状态的操作必须先完成重放。若接受区间跨过跟踪边界，还需在对应步保存快照，并保证读取方使用前已就绪。

融合有机会省去单独的提交内核启动和下一轮对新检查点的重复读取。重放计算仍然存在，应合并统计相邻两轮耗时。验收时以原快照路径为基准，在重放完成后比较已提交状态，并比较新一轮首步输出和卷积窗口。覆盖部分接受、全部接受、填充、请求重排、连续多轮和跨跟踪边界。

可参考现有的[窗口写入与重放一致性测试](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/test/registered/kernels/ops/attention/test_kda_replayssm_ring_fused.py#L58)、[变长验证测试](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/test/registered/kernels/ops/attention/test_kda_replayssm_ring_ragged.py#L124)和[跨层提交测试](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/test/registered/kernels/ops/attention/test_kda_replayssm_fold_batched.py#L74)。本文基于源码分析和存储量计算，未进行 GPU 或 NPU 性能实测。
