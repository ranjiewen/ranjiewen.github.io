---
title: 昇腾集合通信入门 · 从一次 AllReduce 读懂 HCCL、HCOMM 与 SHMEM
description: 用两个 rank、四个数字跟踪建域、算法选型、远端写入与同步，对照 HCCL Mesh OneShot 和 SHMEM TP=2 AIV-UDMA 示例。
sidebar:
  label: AllReduce 与三仓分工
  order: 1
---

假设两张 NPU 各算出了同一个输出张量的一部分贡献。卡 0 上是 `[1, 2, 3, 4]`，卡 1 上是 `[10, 20, 30, 40]`。下一层要求两卡都拿到 `[11, 22, 33, 44]`。这就是一次 **AllReduce(SUM)**。这里的“四个数”是每张卡的输入长度，归约后仍然是四个数。

这篇笔记用这四个数回答三个问题。谁决定数据怎么走？谁负责建立连接并发起搬运？如果想把加法嵌进自己的设备算子，哪些同步必须自己写？

## 1. 先选入口，再读仓库

| 你要解决的问题 | 先读哪个仓库 | 跟踪的对象 |
| --- | --- | --- |
| 在框架或 C++ 程序里调用标准集合通信，理解为什么选了某个算法 | [HCCL][hccl] | 算子参数、拓扑、选择器、执行器和算法模板 |
| 建立通信域，或为自定义通信算法申请资源、编排收发 | [HCOMM][hcomm] | 通信域、线程、通道、内存和通知 |
| 在设备 kernel 内按自己的分片规则访问远端内存 | [SHMEM][shmem] | PE、Team、对称内存、Put/Get 与完成条件 |

```text
应用需要两卡求和
  ├─ 调用 HcclAllReduce
  │    └─ HCCL 选择算法并编排步骤
  │         └─ HCOMM 管理资源，提供搬运、归约和通知原语
  │
  └─ 自己实现 TP=2 归约（本文对照样例）
       └─ SHMEM 建立 Team、分配对称内存
            └─ AIV 发起 UDMA 写，计算本地和，再交换结果
```

上图表示本文两种写法的调用入口。**SHMEM 示例与 HCCL 算子是两条可对照的实现路径**，无需假定每次 HCCL 都会再调用 SHMEM。即使在 HCCL 里搜到 `supportSymmetricMemory`，也只能说明选型考虑了对称内存能力，具体依赖还要顺着调用点查。

### 先把术语对上

- **通信域与 rank**。`HcclComm` 是本端持有的通信域句柄。rank 是参与者在这个域内的编号。设备 5 可以是某个两卡域里的 rank 0。单机示例为了方便让二者相等。
- **Stream 与 Thread**。ACL stream 给应用排任务。HCOMM 的 `ThreadHandle` 表示通信任务的执行序列。它和示例里的宿主机 `std::thread` 属于不同层次。
- **Channel 与 Notify**。Channel 表示到对端的通信通道。Notify 用来表达“现在可以写”或“这一轮数据已经就绪”等依赖。拿到通道并不意味着对端缓冲区已经可读。
- **PE 与 Team**。SHMEM 把参与者叫作 PE，Team 是一组 PE。Team 内编号和全局 PE 编号可能不同。对称内存让各端按约定的对象和偏移定位对端数据，不能把任意本地设备指针传给另一张卡直接解引用。

### 选择集合通信原语

用 `a=[1,2]`、`b=[3,4]`、`c=[10,20]`、`d=[30,40]` 表示四个分片，`‖` 表示拼接。下表各行独立，默认等长分片。

| 操作 | rank 0 / rank 1 输入 | rank 0 / rank 1 输出 | 典型需求 |
| --- | --- | --- | --- |
| AllReduce(SUM) | `a‖b` / `c‖d` | `(a+c)‖(b+d)` / 同左 | 行并行线性层的局部结果相加，后续各卡都要完整输出 |
| ReduceScatter(SUM) | `a‖b` / `c‖d` | `a+c` / `b+d` | 归约后每卡只消费一片 |
| AllGather | `a+c` / `b+d` | `(a+c)‖(b+d)` / 同左 | 把分片恢复为完整张量 |
| AllToAll | `a‖b` / `c‖d` | `a‖c` / `b‖d` | 按目的 rank 重排，如等长专家路由 |
| Broadcast，根为 0 | `a` / 接收空间 | `a` / `a` | 从一个源分发相同数据 |

如果下一层只需要本地分片，就先问能否停在 ReduceScatter。这样有机会直接省掉一次 AllGather。只有后续布局也允许分片，这个优化才能保留下来。

## 2. 跑通第一次 HCCL AllReduce

### 2.1 先跑仓库原样例

准备好匹配的 CANN 环境和至少两张可用 NPU。在三个仓库的共同父目录执行。下文命令都假设从该目录开始，默认安装路径请按实际环境替换。

```bash
source /usr/local/Ascend/cann/set_env.sh
(cd hccl/examples/02_collectives/01_allreduce && make && make test)
```

[样例源码][example] 使用一个进程，每个可见设备分配一个宿主线程。**样例会枚举可见设备**，运行前先核对分配给自己的卡。它把 `count` 设为可见卡数 P，每个 rank 都填入 `0,1,…,P−1`。因此两卡时每个 rank 应打印 `[0, 2]`，四卡时应为 `[0, 4, 8, 12]`。线程打印的先后顺序不影响结果。开头的四元素例子需要另改输入。

### 2.2 跟踪一个 rank 的生命周期

```text
主线程   选根设备 → HcclGetRootInfo → 将同一份 rootInfo 传给所有线程
                                      ├─ rank 0 绑定设备、准备输入 ┐
                                      └─ rank 1 绑定设备、准备输入 ┤
各线程   HcclCommInitRootInfo ←───────────────────────────────────┘
          ↓
         创建 stream → HcclAllReduce → 同步 stream → 拷回并核对结果
          ↓
         销毁通信域、释放缓冲区和 stream
```

下面摘出需要理解的调用顺序，省略了分配和错误处理。完整程序应检查每个 ACL 和 HCCL 返回值，并在失败时清理已创建的资源。

```cpp
// 每个 rank 都执行。sendBuf、recvBuf 是本设备的 FP32 缓冲区。
HcclComm comm;
aclrtStream stream;
HcclCommInitRootInfo(nRanks, &rootInfo, rank, &comm);
aclrtCreateStream(&stream);
HcclAllReduce(sendBuf, recvBuf, 4, HCCL_DATA_TYPE_FP32,
              HCCL_REDUCE_SUM, comm, stream);
aclrtSynchronizeStream(stream);  // 此后宿主才读取结果
// 校验结束且没有未完成任务后再释放资源。
HcclCommDestroy(comm);
aclrtDestroyStream(stream);
```

`count=4` 表示 4 个 FP32 元素，每个缓冲区至少 16 B。两个 rank 都需要以匹配的顺序参加这次通信。根 rank 只负责这里的初始化信息，AllReduce 的结果属于所有参与者。接口成功返回后，设备任务仍可能在执行。同流消费者依赖流顺序，跨流消费者要建立事件依赖，宿主读取前可按样例同步。

**如何改成多进程？** 对照 [HCOMM 单进程单卡样例][mpi]。根进程生成 rootInfo，用 `MPI_Bcast` 分发，随后各进程调用 `HcclCommInitRootInfoConfig`。这里 MPI 负责会合，真正对设备张量求和的调用仍是 `HcclAllReduce`。扩展到多机时分别记录全局 rank、节点内设备号、域大小，避免把单机示例中的 device ID 当成全局编号。

## 3. HCCL 怎样把 API 变成通信算法

从 [all_reduce.cc][entry] 的 `HcclAllReduce` 开始。下面只展开该快照的单算子多 rank 路径。图模式另有 `HcclAllReduceGraphMode`，会处理 group、tag、额外流和 scratch 资源。

```text
HcclAllReduce
  ├─ 版本或设备路径分流 → HcclAllReduceInner 等兼容分支
  └─ AllReduceInitAndCheck → AllReduceOutPlace
       └─ AllReduceOutPlaceCommon
            ├─ 填 OpParam，解析通信引擎，检查兼容分支
            ├─ 可快速执行 → CCU FastLaunch 或 AIV 缓存重放
            ├─ 单 rank → SingleRankProc
            └─ 常规多 rank → 探测可用能力 → Selector → HcclExecOp
```

这解释了两个常见现象。第一，断点打在 `Selector` 却没有命中，可能已经提前返回。第二，同一算子首轮和后续调用耗时不同，不能只用一次计时推断链路性能。缓存重放复用执行准备工作，当前输入仍会参与计算。

### 3.1 算法、引擎与链路要分开看

| 层次 | 回答的问题 | 例子 |
| --- | --- | --- |
| 算法 | 哪些 rank 在哪一步交换哪一片数据 | Mesh OneShot、TwoShot、Ring |
| 引擎 | 由谁展开或执行通信工作 | AICPU、AIV、CCU |
| 互联与传输 | 数据经什么路径到对端 | HCCS、PCIe、RoCE、UB 互联等，随设备和拓扑变化 |

这里的 UB 互联指 Unified Bus，和向量算子使用的片上 Unified Buffer 是不同概念。[选择器][selector] 的一个 UBX 分支先判断 Mesh 与 Clos 规模关系及 rank 数，再按数据类型、归约方式和字节数选择 OneShot、TwoShot 或其他组合。不要从这个分支提炼一个所有设备通用的消息阈值。

[HcclExecOp][exec] 还会处理插件和回退。排查性能时把初选算法和最终引擎都记下来。只看到一个模板文件或一个环境变量，无法确定实际走了哪条路径。

### 3.2 用 Mesh OneShot 追踪数据流

跟读 [AICPU 1D Mesh OneShot 模板][mesh] 的 `RunAllReduce` 和 `PostLocalReduce`。假设本轮处理完整四元素向量，两个 rank 的通信缓冲区各有两个槽，槽号按**来源 rank**区分。

```text
                    rank 0                         rank 1
输入                [1,2,3,4]                      [10,20,30,40]
本地复制            槽 0 ← 自己                     槽 1 ← 自己
远端写              把输入写到 rank 1 的槽 0         把输入写到 rank 0 的槽 1
收齐后的槽 0        [1,2,3,4]                      [1,2,3,4]
收齐后的槽 1        [10,20,30,40]                  [10,20,30,40]
各自归约并写出      [11,22,33,44]                  [11,22,33,44]
```

每端都能本地算出完整结果。这里无需再收集其他 rank 的归约结果。代价是每端都接收了其他参与者的贡献，也都执行完整归约。源码使用 `DataSlice` 描述地址、偏移与长度，大张量要按实际轮次理解槽的大小。

## 4. HCOMM 怎样让远端写入可用

HCOMM 分为控制面和数据面。可以从 HCCL 模板向下追，也可以从 HCOMM 的头文件反查调用者。

| 阶段 | 在源码里搜什么 | 读代码时记下什么 |
| --- | --- | --- |
| 控制面申请执行资源 | [HcclThreadAcquire][thread] | 所属引擎、线程数、每条执行序列的通知资源 |
| 控制面建立通道 | [HcclChannelAcquire][channel] | 对端 rank、连接能力、远端内存范围 |
| 数据面提交搬运 | [HcommWriteOnThread、HcommBatchTransferOnThread][prim] | 源和目标分别属于哪端，长度单位与偏移是否正确 |
| 数据面表达依赖 | [HcommChannelNotifyRecordOnThread / WaitOnThread][prim] | 哪端发信号，哪端等待，使用哪个通知槽 |

沿 `SendRecvBatchWrite` 进入 [DoSendRecvBatchTx][wrap]。在支持批量传输的分支里，两端对称地执行下面的握手。为便于阅读，只画 rank 0 向 rank 1 写的一半。

```text
rank 0（发送者）                          rank 1（接收者）
等待 ACK                 ←── ACK ──────  声明接收槽可用
向对端约定槽位写数据      ── payload ──→  接收缓冲区
提交数据就绪通知          ── DATA ─────→  等待 DATA 后才能消费
```

ACK 保护接收槽的复用，DATA 保护新数据的读取。批量接口不可用时包装层可以回退到普通写路径。这里是该模板的协议，其他算法可能合并写入和通知，不能把图中的箭头数直接当成网络报文数。

**一个容易踩的单位差异**：上层 `HcclAllReduce` 传元素数，普通写描述符使用切片字节数，带归约的描述符还要带数据类型、元素数和归约操作。四个 FP32 元素对应普通写长度 16 B。调试时先写清单位，再比较两层参数。

## 5. 换成 SHMEM，自己写一次两卡 AllReduce

[tp_allreduce_udma 样例][tp] 为相邻两个 PE 建立一个 TP 组。4 个 PE 会形成两组，各自求和。现在只看 PE 0 与 PE 1 的 baseline。每端用 `aclshmem_malloc` 申请对称工作区，[设备代码][device] 将其依次解释为 input、reduceScatterRecv 和 output 三段，每段长度为 E 个元素。

```text
每个 PE 的对称工作区，E=4
偏移       0       2       4       6       8       10      12
           ├─── input ─────┼─── 接收区 ─────┼─── output ────┤
             前半   后半     来源0   来源1     前半    后半
```

### 5.1 逐步追踪两个 kernel

| [Host 调度][host] | PE 0 | PE 1 |
| --- | --- | --- |
| 第一次启动 REDUCE_SCATTER | 发后半 `[3,4]` 到 PE 1 接收区的来源 0 槽 | 发前半 `[10,20]` 到 PE 0 接收区的来源 1 槽 |
| 第一次 Team 流上屏障 | 收到 `[10,20]` 后才能继续 | 收到 `[3,4]` 后才能继续 |
| 第二次启动 LOCAL_REDUCE_ALLGATHER，先计算 | `[1,2]+[10,20]` 写入输出前半 | `[30,40]+[3,4]` 写入输出后半 |
| 同一次启动，核间同步后发送 | 向 PE 1 输出前半写 `[11,22]` | 向 PE 0 输出后半写 `[33,44]` |
| 第二次 Team 流上屏障之后 | `[11,22,33,44]` | `[11,22,33,44]` |

第一阶段名为 `REDUCE_SCATTER`，实际只交换待归约分片。第二阶段的 `ReduceTwoShards` 才做加法。看源码时可以用三个索引自查。**发送哪半看 peerInTp，写到对端接收区哪个槽看 rankInTp，向哪个 PE 发则看 peerGlobalRank**。例如 Team 为全局 PE 2、3，组内 0 的对端是组内 1，对应全局 3。

### 5.2 三种等待各管哪件事

| 操作 | 该样例中等待什么 | 漏掉后可能出现的问题 |
| --- | --- | --- |
| `aclshmemx_udma_put_nbi` 后的 `aclshmemx_udma_quiet(targetPe)` | 直发路径由 Core 0 等待已提交的目标 PE 传输完成 | 后续流程过早使用或覆盖发送数据 |
| `PipeBarrier` 和 `SyncAll` | 本设备参与局部归约的各 AIV 核完成分片计算 | 发送核拿到其他核尚未写完的输出 |
| `aclshmemx_barrier_on_stream` | TP Team 在指定流上完成阶段会合 | 本端先进入下一阶段，读到对端上一轮数据 |

单边写省去了对端逐条配对调用 receive 的要求，接收端仍需知道何时可读。流上屏障也不等于宿主已经等到任务结束。不同协议、QP 和 API 的完成范围要查配套版本文档。

### 5.3 在 950 上复现实验

该示例要求 Ascend 950PR/950DT、UB-Mesh 和 AIV 直驱 UDMA。准备匹配的 SHMEM 构建依赖，在已获分配且编号从 0 开始的两张可用卡上运行。`elements` 必须为正偶数。四元素推演仅用于读图，功能测试用脚本支持的常规规模。

```bash
(
  cd shmem || exit 1
  bash scripts/build.sh -examples -soc_type Ascend950 &&
  bash examples/tp_allreduce_udma/scripts/run.sh --mode baseline -pes 2 -fnpu 0 -elements 1024
)
```

先检查样例自带的 golden 校验。`tailcut` 会引入其他 PE 中转，当前快照要求 Atlas 950 SuperPoD、relay 构建选项、PE 数为 4 的倍数且至少 3 个 AIV 核。中转 PE 帮忙搬运，不参与这对 PE 的求和。

## 6. 两种实现各自付出了什么代价

设每 rank 输入 S 字节，P 个 rank。仅统计有效载荷的**单 rank 发送量**，不含接收、控制信号、对齐、协议头和中转。以下公式基于均匀分片与理想直发。

| 方法 | 每 rank 发送量 | 谁做加法 |
| --- | --- | --- |
| 上述全互发 Mesh OneShot | `(P−1) × S` | 每端归约完整输入 |
| 等分的 ReduceScatter + AllGather，按 Ring 推算 | `2 × (P−1) / P × S` | 各步归约收到的分片，最后交换已归约结果 |
| 上述 SHMEM baseline，仅 TP=2 | `S/2 + S/2 = S` | 每端只归约自己负责的半段 |

**两卡时发送量相等。** 四个 FP32 数共 16 B。OneShot 每端一次发 16 B，SHMEM 分两次各发 8 B。后者少做一半本地加法，却多了分阶段同步。这个算例无法证明谁快。扩到 8 卡，前两行分别为 7S 和 1.75S，实际性能还取决于并行链路、启动时延和拥塞。这里没有把固定 TP=2 的样例外推成八卡算法。

### 第一次排障按现象走

| 现象 | 先查 | 最小验证 |
| --- | --- | --- |
| 建域不返回 | 是否所有 rank 都进入、rootInfo 是否同源、设备映射是否重复 | 每端记录域大小、全局 rank、设备号和建域前后时间，避免打印 rootInfo 原文 |
| 首个集合通信卡住 | 各端调用顺序、count、dtype、op 与通信域是否匹配 | 每端按序号记录调用，找第一处分歧 |
| 结果只有一半对 | 元素和字节单位、分片偏移、组内编号与全局编号 | 用开头的非对称输入，分别查看接收槽与输出槽 |
| 偶发读到旧值 | 传输完成、核间同步、Team 会合或跨流依赖 | 给每轮输入加不同序号，定位哪一阶段最早出现旧值 |
| 首轮慢，后续快 | 建域、首次资源申请、缓存命中与算法切换 | 分别记录初始化、首轮、预热后稳态，取各 rank 中最慢者 |

做性能对照时固定卡组、数据类型、归约操作和输入字节数，给两边相同的计时边界。SHMEM 至少覆盖两个 kernel 和两次流上屏障。HCCL 也要等设备完成。把单独测得的时间带回 [通信掩盖率测量](/ascend-npu/hccl/comm/)，再判断放进模型后能隐藏多少通信。

## 7. 源码复查路线

本文依据本地三个独立仓库的固定提交静态分析，未在 NPU 上编译或测时。仓库提交并不保证与机器上安装的 CANN 二进制完全对应。示例数字来自手算或样例初始化逻辑。

| 源码快照 | 建议阅读顺序 |
| --- | --- |
| [HCCL · fa5f0882][hccl] | [两卡入门][example] → [API 分流][entry] → [算法选择][selector] → [公共执行][exec] → [OneShot 模板][mesh] → [收发包装][wrap] |
| [HCOMM · 9671e0d4][hcomm] | [多进程建域][mpi] → [线程][thread] → [通道][channel] → [通信原语][prim] |
| [SHMEM · 084baf4c][shmem] | [样例要求][tp] → [Host 两次启动][host] → [Device 分片与同步][device] |

本地阅读时可从三个仓库的共同父目录定位这些函数。

```bash
rg -n 'AllReduceOutPlaceCommon|Selector\(|HcclExecOp\(' hccl/src/ops/all_reduce/all_reduce.cc
rg -n 'RunAllReduce|PostLocalReduce|SendRecvBatchWrite' hccl/src/ops/all_reduce/algorithm/template/aicpu
rg -n 'HcclThreadAcquire|HcclChannelAcquire|HcommBatchTransferOnThread' hcomm/include
rg -n 'LaunchTpAllReduceIteration|SendShard|ReduceTwoShards|barrier_on_stream' shmem/examples/tp_allreduce_udma
```

[hccl]: https://gitcode.com/cann/hccl/blob/fa5f08824385d8bd8582452a89c25154ee54af2d/README.md
[example]: https://gitcode.com/cann/hccl/blob/fa5f08824385d8bd8582452a89c25154ee54af2d/examples/02_collectives/01_allreduce/main.cc
[entry]: https://gitcode.com/cann/hccl/blob/fa5f08824385d8bd8582452a89c25154ee54af2d/src/ops/all_reduce/all_reduce.cc
[selector]: https://gitcode.com/cann/hccl/blob/fa5f08824385d8bd8582452a89c25154ee54af2d/src/ops/all_reduce/selector/all_reduce_auto_selector.cc
[exec]: https://gitcode.com/cann/hccl/blob/fa5f08824385d8bd8582452a89c25154ee54af2d/src/ops/op_common/op_common.cc
[mesh]: https://gitcode.com/cann/hccl/blob/fa5f08824385d8bd8582452a89c25154ee54af2d/src/ops/all_reduce/algorithm/template/aicpu/ins_temp_all_reduce_mesh_1D_one_shot.cc
[wrap]: https://gitcode.com/cann/hccl/blob/fa5f08824385d8bd8582452a89c25154ee54af2d/src/ops/op_common/algorithm/template/wrapper/alg_data_trans_wrapper.cc
[hcomm]: https://gitcode.com/cann/hcomm/blob/9671e0d43e77ade195b798b13556dbea0c8b80df/README.md
[mpi]: https://gitcode.com/cann/hcomm/blob/9671e0d43e77ade195b798b13556dbea0c8b80df/examples/01_communicators/01_one_device_per_process/main.cc
[thread]: https://gitcode.com/cann/hcomm/blob/9671e0d43e77ade195b798b13556dbea0c8b80df/include/hccl/hccl_res.h
[channel]: https://gitcode.com/cann/hcomm/blob/9671e0d43e77ade195b798b13556dbea0c8b80df/include/hccl/hccl_channel.h
[prim]: https://gitcode.com/cann/hcomm/blob/9671e0d43e77ade195b798b13556dbea0c8b80df/include/hcomm_primitives.h
[shmem]: https://gitcode.com/cann/shmem/blob/084baf4c4e405b4f8b7b355a06ec0650d11e116f/README.md
[tp]: https://gitcode.com/cann/shmem/blob/084baf4c4e405b4f8b7b355a06ec0650d11e116f/examples/tp_allreduce_udma/README.md
[host]: https://gitcode.com/cann/shmem/blob/084baf4c4e405b4f8b7b355a06ec0650d11e116f/examples/tp_allreduce_udma/main.cpp
[device]: https://gitcode.com/cann/shmem/blob/084baf4c4e405b4f8b7b355a06ec0650d11e116f/examples/tp_allreduce_udma/tp_allreduce_udma_kernel.cpp
