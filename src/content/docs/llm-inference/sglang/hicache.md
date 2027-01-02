---
title: SGLang HiCache · 分层缓存的预取、回载与备份
description: 从一条长前缀请求追踪存储预取、主机回载、逐层同步和异步备份，分析不同写策略与等待策略的成本。
sidebar:
  label: HiCache 分层缓存
  order: 30
---

2026-12-30 · [SGLang 699b344fc][sha] · 源码静态分析

假设一次请求有 8,193 个输入 token。前 2,048 个的 KV 在 GPU 上，接下来 2,048 个只在主机内存里，再往后的 3,072 个能从共享存储读到。调度器能直接跳过 7,168 个 token 的计算吗？

**只有当这三段构成连续前缀、回载获得设备空间、计算流能按层等到数据时，才可以。** 其中 5,120 个 token 的 KV 仍要传入 GPU。理解 HiCache 的关键，是分开看树上匹配了多少、调度器承诺加载多少、每层现在能读取多少。

本文沿普通 Full Attention、原生 HiCache、非 buffer 模式展开，假设页长 64，缓存键相容，未启用外部 linker。混合模型还要检查窗口和递推状态，见[Radix Cache 与 Mamba](../radix/)。

## 1. 三层数据，两类索引

```text
Scheduler ── 请求匹配、等待、准入 ──► UnifiedRadixCache
                                      ├─ UnifiedTreeCore  前缀、驻留状态、备份决策
                                      └─ HiCacheController  传输队列、事件、存储线程

             回载 H2D                     预取 get
 L1 设备 KV ◄──────────── L2 主机 KV ◄──────────── L3 存储后端（可选）
            ────────────►            ────────────►
             备份 D2H                     写入 set
```

| 层级 | 如何定位数据 | 对请求的意义 |
| --- | --- | --- |
| L1 设备显存 | 本地树路径与设备池索引 | Attention 可复用已有 KV |
| L2 主机内存 | 同一逻辑路径关联的主机池索引 | 设备副本淘汰后仍有恢复来源 |
| L3 外部存储 | 从上一个页哈希和后续 token 推导的页键 | 本地树没有记录的后续页也可查询 |

本地树管理的是前缀及其驻留状态。一个节点可以同时有设备和主机副本，因此统计命中时要按位置去重。L3 通过后端接口查询，其他进程无需理解本进程的显存地址。相同一页 token 接在不同上下文后，Attention 产生的 KV 可能不同，这也是查询需要带入前序哈希的原因。

代码分工可从 [UnifiedTreeCore][tree]、[UnifiedRadixCache][cache] 和 [HiCacheController][ctrl] 三处对照阅读。树决定哪些节点需要备份，缓存对象维护请求与在途操作的关联，控制器负责提交搬运并报告完成。

## 2. 从请求入队到第一层 Attention

### 2.1 只向 L3 查询本地前缀之后的部分

[Scheduler 的预取入口][sched] 先检查主机锚点。在本文路径中，根节点或已有备份的节点可以作为起点。调度器计算可查询上界，再从完整输入切出待查区间。下面省略了旁支和参数。

```python
# 等价流程示意
suffix = req.full_untruncated_fill_ids[matched_len:match_end]
tree_cache.prefetch_from_storage(
    req.cache_request_handle, last_host_node, suffix,
    tree_cache.get_last_hash_value(last_host_node),
    # 其余参数省略
)
```

开篇例子中，本地连续前缀结束在 4,096。若可查询上界为 8,192，待查区间就是 64 页。最后一个输入 token 留给前向计算以产生 logits。实际边界由请求和存储预取逻辑共同决定。

[控制器的存储查询][query] 调用 `get_storage_hash_str`，分批执行 `batch_exists`。每批只接受开头连续命中的页，遇到短命中就停止。假设第 49 页缺失，即便第 50 页存在，本次也只能继续复用前 48 页。

多 rank 下，[同步查询结果][sync] 对相关通信组内的命中 token 数取最小值。若两个 rank 各自查到 48、46 页，共同可用上限就是 46 页。查询只证明后端报告存在，后续还要由 I/O 线程读取数据并确认进度。

### 2.2 到了准入时刻，还要等存储吗？

[调度器轮询][poll] 调用 `check_prefetch_progress`。在普通路径中，[停止条件][stop] 影响请求能否结束等待。这个选择决定了多少存储延迟会暴露给用户。

| 策略 | 源码行为 | 主要代价 |
| --- | --- | --- |
| `best_effort` | 轮询时允许提前终止预取 | 排队时间短时可能只拿到少量页 |
| `wait_complete` | 轮询不主动截断，等完成确认处理 | 慢存储或慢 rank 可能拉高尾延迟 |
| `timeout` | 调度周期统一判断截止时间，轮询读取结果 | 需要在等待时间与重算量之间取舍 |

例如 48 页均可查到，但准入时只有 16 页已确认可复用。若此时截断且回载成功，连续前缀为 4,096 + 1,024 = 5,120，仍需计算 3,073 个 token。等齐 48 页可以再少算 2,048 个 token，但要多等剩余 I/O，并多传 2,048 个 token 的 KV。

### 2.3 主机命中如何转成设备前缀

[Prefill 准入代码][admit] 先保存 `promised_host_hit`，再在内存预算作用域内调用 [init_load_back][load]。读取这段代码时要区分三种结果。

- 返回 `None` 时，本轮拒绝准入，稍后重试。例如同一锚点仍在回载。
- 返回零加载量时，要从可用设备锚点继续计算。不能把主机命中量直接计入设备前缀。
- 返回正数时，若小于承诺的 FULL token 数，准入代码直接抛出异常。混合状态恢复有时还会暴露更多已驻留的 FULL 页，因此代码也处理大于承诺量的情况。

这里有两个不同阶段的边界。**L3 预取可以提前结束，已经向准入逻辑承诺的 FULL 回载却不能只兑现一部分正数。** 前者改变候选前缀长度，后者会破坏已批准的计算范围和内存预算。

### 2.4 批量提交，按层消费

[组批结束时][batch]，调度器调用 `ready_to_load_host_cache`。[start_loading][start] 合并待加载操作，向传输引擎提交 H2D，将 `producer_event.complete` 注册为每层完成时的回调，并把整批完成事件放入 `ack_load_queue`。

```text
时间向右 →
H2D 流      [拷贝第 0 层][拷贝第 1 层][拷贝第 2 层]
                       ↓ event 0    ↓ event 1    ↓ event 2
计算流                 [计算第 0 层  ][计算第 1 层  ][计算第 2 层]
```

示意图假设拷贝能跟上计算。[内存池读取路径][pool] 使用 `wait_until(layer_id - start_layer)` 建立当前层依赖。若下一层拷贝较慢，计算流仍会等待。逐层事件保证本层读取安全，整批完成确认供 `loading_check` 等逻辑收尾。两者解决的问题不同。

## 3. 写路径如何决定下一次能否命中

考虑树上有一条路径 `root → A → B`。如果只有 B 备份成功，A 又从设备消失，下次请求就无法从根沿连续前缀恢复到 B。[构造备份动作时][chain]，普通直写路径会向上收集缺少备份的祖先，再反转列表，先处理 A。

| 写策略 | 本版本的触发方式 | 适合观察的负载 |
| --- | --- | --- |
| `write_through` | 节点计数阈值为 1 | 共享前缀很快会再次访问 |
| `write_through_selective` | 节点计数阈值为 2 | 一次性长输入与热点混合 |
| `write_back` | 跳过命中计数触发路径，在淘汰时处理回写 | 设备驻留期间重复访问多，主动备份成本高 |

阈值来自[缓存初始化][threshold]。[计数检查][count] 还会跳过已淘汰节点，并检查是否已有备份。计数单位是节点访问逻辑中的增量，不能直接换算成独立用户数或请求数。

普通直写流程可以沿以下函数追踪。

1. 树产生 `BackupKV`。缓存对象将节点排队，避免对已排队或正在写入的节点重复提交。
2. [批量申请主机空间][backup] 失败时，按祖先优先的顺序逐节点重试。父节点未备份时释放相应排队项，避免产生无法沿前缀到达的副本。
3. [控制器提交 D2H][write]。树侧通过 `_finish_write_through_ack` 处理完成确认。已提交的异步拷贝仍依赖源数据，回收设备槽位时必须遵守事件顺序。
4. 启用 L3 后还有独立的 [write_storage][storage] 和后台写入流程。排查跨实例复用失败时，应分别检查主机备份与后端写入确认。

因此，直写把一部分传输提前到设备仍有余量时，回写则可能让腾出显存的过程与 D2H 竞争。对一次性长文档，提前复制大量不会复用的页还会挤占主机容量。

## 4. 算清一次命中的成本

沿用开篇例子，假设 48 页全部读回，各层都使用标准 MHA 或 GQA 的 K、V 张量。单 rank 每 token 的数据量可近似为：

```text
2 × 层数 × 本 rank 的 KV 头数 × head_dim × 每元素字节数
= 2 × 32 × 8 × 128 × 2 = 128 KiB
```

| 输入位置（左闭右开） | 来源 | 本次新增传输 |
| --- | --- | --- |
| [0, 2048) | GPU | 无 |
| [2048, 4096) | 主机 | H2D 256 MiB |
| [4096, 7168) | 存储 | 读入主机 384 MiB，再 H2D 384 MiB |
| [7168, 8193) | 新计算 | Prefill 1,025 个 token |

若实测 H2D 有效带宽为 25 GiB/s，640 MiB 的纯传输时间约为 25 ms。这个估算不含分配、排队和同步，也未扣除与计算重叠的部分。MLA、量化、滑窗和跨 rank 复制需要按实际池布局重新估算。

决定是否值得等待 L3 时，应与 **L1 + L2 已开启** 的基线比较。只计算 L3 额外省下的 Prefill 时间，再减去未被排队和计算掩盖的存储读取、额外 H2D 与同步开销。剩余 token 仍要关注历史 KV，不能按跳过的 token 比例线性预测首 token 延迟。

## 5. 如何验证和定位瓶颈

固定模型、并行度、页长、输入长度和生成长度。构造一组共享长前缀且尾部不同的请求，再准备等长随机前缀作为对照。分别记录冷启动与预热后的 TTFT P50/P99、吞吐、实际 Prefill token 数、传输字节和等待时间。

| 实验 | 如何构造 | 应核对的证据 |
| --- | --- | --- |
| L1 热命中 | 同实例立即重复前缀 | 设备匹配长度增长，几乎没有回载 |
| L2 恢复 | 关闭 L3，插入其他请求挤出目标设备页，确认主机副本仍在 | 主机命中与实际回载量相符，H2D 增加 |
| L3 恢复 | 等后端写入完成，用兼容配置的空本地缓存实例读取同一后端 | 分别记录查询、读回确认、准入回载三个长度 |
| 等待策略对照 | 固定到达率和后端负载，依次切换三种停止策略 | 对比省下的计算与新增的尾延迟 |

如果查询命中高但 Prefill 量没有下降，先查各 rank 的最短前缀，再查提前终止时已确认的页数，最后看 `host_loaded_length`。如果 Prefill 已明显减少但 TTFT 变差，就在时间线上分离存储等待、H2D 和逐层等待，避免把能重叠的耗时重复相加。

## 6. 案例分析：UltraCache 如何接入 HiCache

腾讯技术工程刘金明的[《UltraCache：高性能 KV Cache 架构实践》][ultra]（2026-12-29）讨论了一个本地前缀树解决不了的问题：推理实例 A 下线后，实例 B 怎样继续复用长文档？作者把每台推理机的空闲资源组织成共享缓存池。这样扩容会同时增加计算和缓存资源，缩容也会同时带走两者。理解这个取舍，才能看懂文章为什么花大量篇幅讨论路由与冷备。

下文的 UltraCache 内部行为和实测数据来自原文。当前源码快照的 `mem_cache` 目录未找到 UltraCache 专用实现，代码对照以 HiCache 通用接口为界。

### 6.1 同一台机器上的两份主机内存

```text
推理进程 B                                      Master
  HiCache L1（GPU）                               │ 成员快照
       ↕ H2D / D2H                                ↓
  HiCache L2（本实例的 Host 页） ←→ UltraCache Client
                                     ├─ 本机 Server ─┐
                                     └─ RDMA → 远端 Server
                                                    │
                                L3 各 Server 管理自己的内存索引
                                     ├─ 可选本地 SSD
                                     └─ 可选共享 WFS
```

**区分 L2 和 L3 要看谁管理、谁能复用。** 即使请求命中了同机 Server 的 DRAM，它也算 L3 命中。规划容量时要分别给引擎主机池和 Server 留空间，不能把同一份空闲内存算两次。SSD 与 WFS 是后端内部可独立启用的副本，写 WFS 无需先写完 SSD。

原文第 2 节的路由可以拆成三个问题。

| 问题 | 决策依据 | 排障含义 |
| --- | --- | --- |
| 哪些节点互相可达？ | App ID、平台集群、资源标签共同决定缓存池 | 相同 App ID 可能落到不同 RDMA 域 |
| 哪些 KV 可以共享？ | 模型、兼容标签、PP 阶段及分片布局 | 同阶段内容相同的 MLA 主 KV 可共享，按 TP 切分的 MHA 要区分分片 |
| 哪个节点持有对象？ | Client 依据成员快照和一致性哈希环计算归属，Server 查询本地索引 | Master 无需处理每页位置查询，成员变化时要考虑新旧路由 |

HiCache 的前序哈希回答“这是哪段上下文”，UltraCache 的哈希环回答“向谁查询”。一段连续前缀可以分散在多台机器上，因此并行查询后必须恢复原页序。

### 6.2 跟踪一次跨机读，找出两处截断点

沿用原文第 2.4 节的四页案例，假设 P1、P3 在节点 A，P2、P4 在节点 B。两个节点并发返回后，Client 按页序得到 `[命中, 命中, 缺失, 命中]`。

1. **探测阶段。** [查询代码][query] 将 `batch_exists` 的返回值当作连续页数。这里正确值是 2。若返回命中总数 3，控制器会对前三个键发起读取，把缺失的 P3 也算进去。P4 虽然存在，却不能跳过 P3 使用。
2. **读取阶段。** 假如探测后 P2 又被淘汰，[通用直接读取路径][direct] 会检查 `batch_get_v1` 返回的逐页结果，遇到首个失败就停止累计。此时本批只能确认 P1。多 rank 场景还要受共同进度限制。
3. **计算阶段。** 成功读到的页进入引擎主机池，再走第 2 节的回载和逐层等待。排查性能时，建议同时记录探测命中页数、连续读回页数和最终复用 token 数。

原文第 3.2 节还解释了为什么需要知道目标 Host 页的位置。以 `page_first_direct` 为例，4 MiB 对象可能散落在四个块里。若这些块共享注册句柄，Server 可以把地址和长度列表交给 UCX，省去拼接。Client 预注册主机池并满足 RNDV 条件后，可直接接收到目标页。**这里省掉的是两端的临时复制，H2D 仍然存在。** 普通跨块写仍需中转，而且原文吞吐测试用的是 1 MiB 页，无法据此单独量化跨块优化的收益。

### 6.3 写入成功后，哪些故障还能恢复？

原文第 4、5 节中，前台 PUT 只写当前归属节点的内存，SSD 与 WFS 在后台备份。因此，HiCache 收到后端写入成功时，整机退出仍可能丢失这次复用机会。

| 事件 | 恢复路径 | 边界条件 |
| --- | --- | --- |
| Server 进程重启 | 扫描本机 SSD 文件重建索引 | 原目录和有效文件必须保留 |
| 单个 Client 与 A 断连 | 局部隔离 A，可请求其他 Server 代读 WFS | 不私自改写到 B，避免其他客户端仍向 A 查询 |
| A 退出，键改归 B | B 先查本机内存、SSD，再尝试共享目录 | WFS 备份需已完成、仍有效且有访问权限，否则从缺页处重算 |
| 纯扩容，键从 A 改归 B | 持有旧环的客户端在 B 明确未命中后可回读 A | 旧环最长保留 10 分钟，B 超时不回读，回读也不会自动回填 B |

这也解释了原文恢复实验的边界。作者先确认 704 个对象全部备份，再保留四台机器、重启服务并改变映射，其中 557 个对象更换归属，最终全部通过校验。实验验证了**已备份对象能跨归属恢复**。若要估算线上缩容的损失，还需在备份队列积压时测量退出瞬间未完成的对象，以及它们在前缀中的位置。

淘汰策略也影响故障后的可用前缀。UltraCache 将新对象放入冷队列，重复读取后升入热队列，随淘汰压力衰减历史计数。内存命中还可以通过 Touch 更新已有冷备的使用记录，单纯探测不会刷新文件时间。对比第 3 节，HiCache 的选择性直写决定哪些节点值得复制，后端冷热队列决定哪些对象值得保留。两者都偏向热点，但后端按对象独立淘汰，仍可能出现 P3 缺失、P4 留存的情况。

### 6.4 如何解读文章中的性能数字

[原文第 3、6 节][ultra] 分别测量了接口、请求和线上流量。三组数字的分母不同。

| 实验 | 原文结果 | 如何理解 |
| --- | --- | --- |
| 8 进程，每进程 8 线程，每批 256 个 1 MiB 页 | 聚合读 122.89 GiB/s，写 157.78 GiB/s | 统计接口成功处理的字节，不能直接换算成跨网流量或落盘速度 |
| GLM-5.3，TP8、PP4、FP8 KV，32K 输入，单并发 | 内存组复用 16K、31K 时，TTFT 中位数分别加速 1.34 倍、8.58 倍 | 基线为无缓存复用，预写与预热已完成。无法由此分离相对仅开 L1/L2 的增益 |
| 同模型，32K 输入，目标复用 31K，并发 4 | 吞吐从 0.215 升至 0.956 请求/秒，端到端时延中位数从 19.471 秒降至 4.096 秒 | 4.45 倍对应请求吞吐，不能作为单请求 TTFT 加速比 |

**为什么 122.89 GiB/s 的读吞吐仍会出现百毫秒批时延？** 按满批计算，单批 0.25 GiB 除以聚合带宽只有约 2.03 ms，这是全机平均完成一批的时间间隔。若 64 个线程各保持一批在途，根据 Little 定律，平均批时延约为 `64 × 0.25 / 122.89 ≈ 130.2 ms`，与原文的 129.78 ms 接近。批读 P99 达 249.25 ms，批写 P99 达 1.18 秒。配置预取等待预算时，应测实际请求批量下的读延迟分布。评估写入则要观察队列积压和主机页占用。

**WFS 带来了多少额外命中？** 原文第二组线上服务在两个各 5 小时的窗口内，整体 token 命中率从 72.48% 升至 96.52%。按来源拆开：

| 来源 | 未启用 WFS | 启用 WFS | 变化 |
| --- | ---: | ---: | ---: |
| 引擎本地缓存（按差值计算） | 30.84% | 52.30% | +21.46 个百分点 |
| UltraCache 全部介质 | 41.64% | 44.22% | +2.58 个百分点 |
| 合计 | 72.48% | 96.52% | +24.04 个百分点 |

未启用时正逢节点频繁更替，两个窗口的本地缓存热度不同。24.04 个百分点不能全部归因于 WFS，2.58 个百分点也包含内存和 SSD 的变化。要隔离冷备收益，可以固定请求回放与节点退出时间，分别开关 WFS，记录首次切换后从 WFS 成功恢复的连续 token、后续本地复用量以及 TTFT P99。这样能区分冷备直接救回的前缀和恢复后逐渐变热的本地缓存。

## 7. 从 UltraCache 到 MFlashKV：当 SSD 进入 Decode 关键路径

前面讨论的是请求到达后，能跳过多少前缀计算。[MFlashKV 论文][mf] 追问了另一个问题：长上下文的 KV 放不进显存时，生成每个新 token 所需的历史块，能否在对应的 Attention 层执行前从 SSD 取回？

| 比较维度 | HiCache + UltraCache（第 6 节） | MFlashKV 论文方案 |
| --- | --- | --- |
| 复用单位 | 从开头连续匹配的前缀页 | 当前层稀疏注意力选中的历史块，可以不相邻 |
| 何时知道读什么 | 请求入队后，根据输入 token 查询 | Decode 过程中，模型提前两层确定选择结果 |
| 读路径 | Server → 引擎 Host 页 → GPU | 本地或远端 NVMe → GPU，省去主机 DRAM 缓存层 |
| 隐藏延迟的机会 | 请求排队、组批及逐层加载 | 当前 token 内，选块与取数各有一段计算窗口 |
| 缺失的后果 | 从首个缺页处重算后缀 | 已选块未就绪会阻塞消费层，不能擅自删掉该块 |
| 主要观测量 | 连续复用长度、TTFT、请求吞吐 | 每层缺块数、等待时间、每输出 token 耗时（TPOT） |

### 7.1 为什么提前两层选块

回到 P1 至 P4 的例子。前缀恢复缺少 P3 时，P4 无法延长连续前缀。若解码时历史 KV 已经生成，某层只选中 P1 和 P4，那么该层只需拿到这两块。此处 P1 至 P4 仅用来表示逻辑位置，两套系统的物理页大小可以不同。

论文将选择时机纳入模型训练。提前得到的选择结果就是目标层实际使用的集合，因此无需等目标层再选一次并补读预测错误的块。下面以目标层 L 为例，展示依赖关系，具体耗时取决于模型和设备。

```text
计算进度       第 L−2 层             第 L−1 层              第 L 层
选择路径       利用显存中的压缩索引选块
缓存路径                            查 HBM，合并缺块
存储路径                            提交 NVMe 读取 ──────► 确认完成
消费路径                                                   稀疏 Attention
```

这解释了为什么仅把 SSD 换成更快的设备仍可能收益有限。如果直到目标层才确定读取集合，读取就很难与此前计算重叠。另一方面，提前选块也要求模型支持这种依赖关系，给普通全注意力模型挂一个存储插件无法获得同样的执行时序。

### 7.2 用每层的时间预算评估 SSD

论文把压缩后的选择索引保留在 HBM，按 4 KiB 对齐 KV 块，使一次缺块对应一次块读取。每张 GPU 上的请求和层共享一个严格按最近使用顺序淘汰的池，Prefill 阶段的选择结果用于预热。GPU 将剩余缺块批量提交到本地或远端 SSD，减少逐次 I/O 对两端 CPU 的依赖。

假设某次取数窗口为 200 微秒，合并去重后仍缺 256 块。这是容量规划算例，未引用论文实测值。

- 读量为 256 × 4 KiB = 1 MiB。
- 要在窗口内完成，平均至少需要约 4.88 GiB/s 和 128 万次 4 KiB 读取/秒。
- 即使总带宽足够，若最后一个必需块在第 260 微秒才就绪，消费层仍需额外等待 60 微秒。

所以第 6 节的 122.89 GiB/s 无法直接代入这里。那个实验测的是多进程、大批量、1 MiB 页的聚合吞吐。这里应记录每个窗口从提交到最后一个必需块就绪的时间，并统计超出预算的比例。共享池还可能让不同请求的工作集相互挤占，压测时应同时改变并发度和上下文长度。

### 7.3 对照 SGLang 源码：先接入 I/O，再讨论模型改造

[SGLang RFC #55922][mfrfc] 提议先用 MFlashKV 的设备 I/O 接口恢复前缀。本文所用源码快照未发现 MFlashKV 专用实现。下面按 [UnifiedCacheLinker 接口][mflinker] 推演适配方式，属于设计分析。

普通 HiCache 的 [批量读取][direct] 传入的是 `host_indices`，数据到达后还需 H2D。External Linker 的 `load` 接收包含设备目标位置的传输描述，更适合将 NVMe 数据读入引擎已分配的显存。SGLang 继续负责前缀匹配、调度和槽位分配。

| 接口 | 适配器要保证什么 |
| --- | --- |
| `offload` | 用页键和布局标识定位一组 SSD 块，全部写成功后再发布映射，避免读到半页 |
| `lookup` | 从块映射恢复合法的前缀终点，不能把单个成功块计作整页命中 |
| `load` / `start_layer_wise_loading` | 先排队，再批量提交读取。检查目标显存注册和布局，单独统计中转或重排开销 |
| `finish_layer_wise_loading` | 确认设备写入已停止并返回成功状态。失败时也必须等在途写结束才能复用槽位 |

以第 4 节的单 rank 布局为例，64 token 的完整跨层页占 8 MiB。若按原布局完整存储，需映射到 2,048 个 4 KiB 块。这里的块数不等于提交次数，也不能套用论文中一个稀疏块只读一次的成本。一个关键测试是在整页中注入单块读取失败，确认请求回退重算、迟到的写入不会污染下一请求，并将生成结果与无缓存基线对照。

**两种收益要分开验证。** 若目标是减少跨请求重复计算，可固定模型和复用长度，对比经 Host 回载与设备直读的 TTFT、CPU 占用和 H2D 字节数。若目标是扩大长上下文 Decode 容量，则需要支持提前选择的模型，同时比较生成质量、TPOT 尾延迟和满足延迟目标时的吞吐。前一个实验成功，只能证明前缀恢复路径可行。

## 参考资料

- [MFlashKV 论文：稀疏注意力模型与存储协同设计][mf]
- [SGLang RFC #55922：通过 Unified Cache Linker 接入 MFlashKV][mfrfc]
- [SGLang Issue #55925：SSD 缓存适配与失败处理](https://github.com/sgl-project/sglang/issues/55925)


- [SGLang 官方 HiCache 架构与优化](https://docs.sglang.io/docs/advanced_features/hicache_design)
- [本文对应的 SGLang 源码快照][sha]。第 4 节时延为算例，未运行硬件基准测试。
- 刘金明，[《UltraCache：高性能 KV Cache 架构实践》][ultra]，腾讯技术工程，2026-12-29。第 6 节引用原文实测结果，本文未独立复测。

[mf]: https://arxiv.org/abs/2612.09588
[mfrfc]: https://github.com/sgl-project/sglang/issues/55922
[mflinker]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L350-L413
[ultra]: https://mp.weixin.qq.com/s/T0dWhlu5zu6evvYvW2aw5A
[direct]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/cache_controller.py#L1422-L1437

[sha]: https://github.com/sgl-project/sglang/tree/699b344fc796b024ac3a96d2e6a167d23645d96d
[tree]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L515
[chain]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L3100
[count]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1299
[cache]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_radix_cache.py#L284
[stop]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_radix_cache.py#L4118
[load]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_radix_cache.py#L6093
[threshold]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_radix_cache.py#L792
[backup]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_radix_cache.py#L6432
[storage]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/unified_radix_cache.py#L3728
[ctrl]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/cache_controller.py#L381
[query]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/cache_controller.py#L1675
[sync]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/cache_controller.py#L1747
[start]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/cache_controller.py#L1331
[write]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/cache_controller.py#L1167
[sched]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/scheduler.py#L4920
[poll]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/scheduler.py#L6308
[batch]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/scheduler.py#L6416
[admit]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L1260
[pool]: https://github.com/sgl-project/sglang/blob/699b344fc796b024ac3a96d2e6a167d23645d96d/python/sglang/srt/mem_cache/memory_pool.py#L3432
