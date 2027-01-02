---
title: SGLang Radix Cache · Full KV 页与 Mamba 状态的复用和驱逐
sidebar:
  label: Radix Cache 与 Mamba
  order: 20
---

2026-12-28 更新 · [SGLang 283b26ca][sha] · 源码静态分析

两个请求的 token 分别为 `A B C D` 和 `A B C E`。假设页长为 1，缓存键相容，前三个位置的 KV 都在设备上。纯 Full Attention 可以复用 `A B C`。如果模型还包含递推层，而树上只有处理完 `A B` 和 `A B C D` 的状态，第二个请求就只能从 `A B` 的状态继续。处理过 D 的状态无法切出处理完 C 时的状态。

**Full 复用一段路径，Mamba 复用一个时间点。** 在混合模型里，两者要一起确定本次能跳过多少计算。

[![调度、统一树、Mamba 状态、Full KV 页与驱逐五条泳道](/llm-inference/sglang/radix/flow.png)](/llm-inference/sglang/radix/flow.html)

[打开交互流程图，点击节点查看源码和条件](/llm-inference/sglang/radix/flow.html) · [查看大图](/llm-inference/sglang/radix/flow.png)

图中泳道按职责划分，箭头归纳一轮请求的关键依赖。Full 和 Mamba 共用一棵压缩前缀树，混合模型会同时使用两条组件路径。图中的检查点与释放环节合并展示了分块和完成两种调用场景。

## 1. 先分清缓存入口和树实现

[registry.py][registry] 在常规路径返回 UnifiedRadixCache。纯 SWA、LMCache、FlexKV 等配置还有专门分支。能看到统一缓存对象，也不能据此判断运行时执行的是哪套树代码。

- **缓存层**管理请求、组件和存储池。本文讨论纯 Full 与 Full + Mamba 两种装配，假设启用前缀缓存、数据在设备上，暂不展开 SWA、Host 回载和外部缓存。
- **树核心**负责路径走查、节点拆分和组件校验。该提交的[环境变量默认值][env]是 Rust，[选择逻辑][backend]允许实例覆盖，并在不支持的配置下回退 Python。本文用 Python 实现解释流程，关键分支点公式可对照 [Rust Mamba 组件][rust]。

## 2. 从调度探测到实际命中

### 2.1 为什么会看到多次匹配

调度器可以先[探测等待请求][planner]来排序，部分策略会把共享未缓存前缀的后续请求暂时排到队尾。真正进入 Prefill 时再准备工作状态。[match_kv_cache][probe] 在 PROBE 模式下关闭 Mamba CoW，因此不能把探测次数当成状态复制次数。

[RadixKey][key] 除 token 外还带有额外键、盐值等信息。普通生成请求还会[限制最大可复用长度][limit]，通常至多为输入长度减一，以便计算末位结果。之后再考虑页对齐，所以即使两个提示词完全相同，也未必跳过整个输入。

### 2.2 匹配、分裂与共同边界

沿[树核心匹配循环][walk]读代码时，分别记录已经走过的 Full 长度和最近一次所有组件都有效的节点。遇到缺失快照的中间节点，仍可继续向下找更深的有效快照。若只匹配一条压缩边的前半段，就在对齐位置分裂并重新校验。

以开头的例子为例，分裂前 `C D` 共用一条边。插入 E 后，结构可以变为：

```text
根 ── A B  [状态 S₂]
         └── C  [拆边得到 KV(C)，没有自动产生 S₃]
             ├── D  [原快照 S₄]
             └── E  [新分支，可按策略保存新状态]
```

[拆边实现][split]为路径数据切分并复制索引张量，底层 KV 保持原位。状态组件直接跳过这一步。新父节点存在，不代表这里已经有递推快照。

### 2.3 Full 命中 56，为什么只复用 32

假设页长为 8，快照网格为 16，请求足够长。Full 的连续匹配深度为 56，最深可用状态在 32，后面没有有效状态。

| 位置 | 发生了什么 | 对本轮的影响 |
| --- | --- | --- |
| 32 | Full 和 Mamba 都满足复用条件 | 从 S₃₂ 恢复，前 32 个 token 可跳过 |
| 48 | 56 以内最后一个 16 的整数倍 | 可在重新计算时尝试补存 S₄₈ |
| 56 | Full 匹配到的最深位置 | 纯 Full 路径可用到这里，混合路径仍需推进状态 |

[分支点函数][branch]的等价表达如下，长度均按 token 计。

```python
def checkpoint_candidate(full_hit, state_boundary, grid):
    aligned = full_hit // grid * grid
    return aligned if aligned > state_boundary else None

assert checkpoint_candidate(56, 32, 16) == 48
assert checkpoint_candidate(40, 32, 16) is None
```

`full_kv_hit_length` 记录走查深度，`device_prefix_len` 表示本例中实际可复用的长度，`mamba_branching_seqlen` 是候选跟踪位置。[匹配结果][boundary]与[分块计划][plan]分别处理这两个问题。能否真的保存 S₄₈ 还受[剩余长度和对齐条件][track]限制。若之后 S₄₈ 成功入树且仍驻留，下个同前缀请求才可能多跳过 16 个 token。

## 3. Full 页与 Mamba 状态如何复用

| 阶段 | Full Attention 页缓存 | 线性注意力的 Mamba 状态缓存 |
| --- | --- | --- |
| 读取 | 沿有效路径收集各段 KV 索引 | 只消费最深可用节点的一份状态 |
| 隔离请求 | 共享前缀页，后缀分配新位置 | 从共享快照初始化独立工作槽，避免递推修改公共状态 |
| 分裂 | 前后两段分别持有索引 | 原快照留在原终点，不能切成两段 |
| 保护 | 从有效节点沿祖先路径加引用 | 对用到的状态节点单独加引用 |
| 插入 | 新段发布页索引，重叠段复用已有索引 | 仅在有效追踪边界提交快照 |
| 回收 | 从可驱逐叶子回收页 | 可单独驱逐内部节点状态，保留其 Full 路径 |

Full 的[索引拼接][indices]会分配索引张量，“零拷贝”只针对 KV 载荷。Mamba 的[写时复制][cow]先记录 `mamba_cow_src_index`，目标槽可当场申请或推迟到请求行绑定。[批量初始化][init]再收集源、目标和待清零槽位。若两个请求都从 S₃₂ 分叉，后续会各自更新工作槽，公共 S₃₂ 仍可服务第三个请求。

## 4. 插入、解锁和驱逐是三个动作

1. **保护与计算**。命中后分别执行 [Full 路径锁][flock]与 [Mamba 节点锁][mlock]。锁引用保护正在使用的资源，其他请求仍可命中它们。
2. **发布缓存**。分块间可以[暂存已完成段][chunk]。树在[插入走查][insert]中处理重叠、分裂和新叶，必要时[改写请求行][canonical]指向已有的规范索引。分块保存后请求还会继续运行。
3. **选择快照**。启用双槽追踪时，[完成路径][finish]检查最近的有效追踪长度。若最新状态超出可提交键长，可退回另一个有效槽；没有合格槽时可以不捐赠。[中途发布策略][defer]还会考虑分支点和共享历史。不能假设每个页边界都有快照。
4. **释放请求**。[release_kv_cache][release]按策略尝试提交，再归还仍由请求持有的资源并解锁。引用归零只表示具备回收条件，数据可继续留在树中。
5. **按压力回收**。[Full][fevict]从可回收叶子中选页；[Mamba][mevict]可移除内部快照。Mamba 在匹配结束时[只刷新消费的快照][lru]，避免一次长会话命中让所有祖先状态同时变热。若 S₄₈ 被驱逐而页仍在，下一轮就可能再次出现 56 与 32 的差距。

## 5. 如何验证命中收益

固定模型、页长、输出长度和并发，构造共享前缀长度在网格前后变化的两组请求。先用第一条请求预热，再分别记录第二条请求的 Full 匹配深度、可复用长度、候选点、实际扩展长度、首 token 延迟和两类池的占用。对照关闭复用时的输出，确认分支处没有读到其他请求更新过的状态。

如果 Full 命中很长但首 token 延迟没有明显下降，先检查共同边界和实际计算量，再定位状态槽压力或调度排队。上面的 32、48、56 是推演示例，未做实机性能测量。

延伸阅读：[KDA ReplaySSM 与 GDN 延迟合并](/llm-inference/sglang/kda-replayssm/)。这里讨论不同请求如何共享前缀；ReplaySSM 讨论递推过程何时重建和写回完整状态。

[sha]: https://github.com/sgl-project/sglang/tree/283b26ca2913e68db7fea39c20ffadd7d571f746
[registry]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/registry.py#L154
[env]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/environ.py#L907
[backend]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/tree_core_registry.py#L123
[rust]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/rust/sglang-radix-tree/src/components/mamba.rs#L390
[planner]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/managers/schedule_policies/planner.py#L441
[probe]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/common.py#L242
[key]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/common.py#L149
[limit]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/managers/req.py#L1319
[walk]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1052
[split]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/base.py#L600
[branch]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L69
[boundary]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1230
[plan]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/prefill_plan.py#L136
[track]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/prefill_checkpoint.py#L96
[indices]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1289
[cow]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L241
[init]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/prefill_match.py#L94
[flock]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/full.py#L276
[mlock]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L877
[chunk]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/common.py#L322
[insert]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1532
[canonical]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_radix_cache.py#L2504
[finish]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1108
[defer]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1142
[release]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/common.py#L598
[fevict]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/full.py#L202
[mevict]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L727
[lru]: https://github.com/sgl-project/sglang/blob/283b26ca2913e68db7fea39c20ffadd7d571f746/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L171
