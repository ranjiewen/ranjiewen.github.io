---
title: 昇腾 DCache · 跨核一致性、旁路读写与预取
description: 通过同一条 64 B 缓存行上的两个写入，理解 Scalar DCache 的写回、DCCI、DSB、旁路读写以及 3510 SIMT 缓存策略。
sidebar:
  label: DCache 一致性
  order: 40
---

2026-12-28 · 更新于 2026-12-29 · Ascend NPU · 硬件架构 · Ascend C

两个核各写一个 `uint32_t`，地址相差 4 B。两个核都执行了写回，为什么有时只能看到其中一个更新？在昇腾 AI Core 上，Scalar 普通写 GM 可能先修改本核的 DCache。**代码写的是 4 B，随后写回的却可能是包含它的整条 64 B 缓存行。**

本文以 Atlas A2 / A3（2201）和 Ascend 950PR / 950DT（3510）为例。先判断谁拥有一条缓存行，再决定如何写回、通知和读取。涉及架构或 SDK 限制的地方以文末所列版本为准。

## 1. 先确认访问走哪条路径

~~~text
核 0 Scalar ── 本核 DCache ──────┐
核 1 Scalar ── 本核 DCache ──────┤
                                 ├── 共享 L2 Cache ── GM
3510 SIMT ──── SIMT DCache ─────┤
3510 SIMT ──── asc_ldcg ────────┘
~~~

Scalar 普通读先查本核 DCache，命中就返回。未命中再查 L2，两级都未命中才从 GM 取数并回填。因此，即使共享层的数据已经更新，读核也可能一直命中旧值。绕过本核 DCache 仍可能命中共享 L2。

| 架构与访问路径 | 每核容量 | 缓存行 | 普通写 GM 的行为 |
| --- | ---: | ---: | --- |
| 2201 AIC Scalar | 16 KB | 64 B | 写回 |
| 2201 AIV Scalar | 32 KB | 64 B | 写回 |
| 3510 AIC / AIV Scalar | 各 32 KB | 64 B | 写回 |
| 3510 SIMT | 32～128 KB | 128 B | 直写 |

数据来自 [asc-devkit 缓存一致性说明][coherence]。3510 的 SIMT DCache 使用部分 UB 空间，实际容量受静态、动态和预留空间影响。做 tile 预算时可对照[3510 架构说明](/ascend-npu/architecture/npu-3510/)。

- **写回（Write-Back）**。Scalar 修改缓存行后将其标脏。替换或显式 Clean 时才把修改写出。普通 Store 返回时，其他访问路径未必能看到新值。
- **直写（Write-Through）**。SIMT 带缓存写也会向下一级发起写入，写端通常没有待清理的脏副本。写入完成和读端旧副本仍要分别处理。

## 2. 为什么不同地址也会互相覆盖

假设 `base` 按 64 B 对齐，A 位于 `base + 0`，B 位于 `base + 4`，两者初值都为 0。两个核都先读过这一行。下面是一种可能的执行顺序。

| 时刻 | 核 0 的 Scalar DCache | 核 1 的 Scalar DCache | GM 可见的 (A, B) |
| --- | --- | --- | --- |
| T0 两核读取 | (0, 0) | (0, 0) | (0, 0) |
| T1 核 0 写 A | **(1, 0)**，脏 | (0, 0) | (0, 0) |
| T2 核 1 写 B | (1, 0)，脏 | **(0, 2)**，脏 | (0, 0) |
| T3 核 0 写回并失效 | 无效 | (0, 2)，脏 | (1, 0) |
| T4 核 1 写回并失效 | 无效 | 无效 | **(0, 2)** |

核 1 的副本里 A 仍然是 0。最后一次整行写回覆盖了核 0 的更新。只在两次写入之后加屏障，无法把两个已经分叉的副本合并。

**优先让一条缓存行只有一个写者。** 例如每核输出一个归约结果，分配 64 B 对齐的 workspace，令核 `r` 写 `partial[16 * r]`，其中 `partial` 是 `uint32_t*`。下一阶段统一归约。如果必须紧凑存放，可让一个核汇总后写出，或在目标支持时令所有写者对不同字段使用旁路写。多个核更新同一个计数器时，还要使用适用的原子操作或分阶段归约。

### 2.1 快速检查是否跨行

给定字节地址 `addr` 和非零字节长度 `n`，按下面的式子计算 Scalar DCache 覆盖范围。

~~~text
首行编号 = addr / 64                     （整数除法）
末行编号 = (addr + n - 1) / 64
覆盖行数 = 末行编号 - 首行编号 + 1
~~~

例如从 `0x20` 开始写 64 B，末字节为 `0x5f`。范围跨越 `0x00～0x3f` 和 `0x40～0x7f` 两行。按单行刷新时，分别传入 `0x20` 和 `0x40` 所在位置。对于 `GlobalTensor<uint64_t>`，第二个位置是 `global[4]`，因为索引按元素计数。仅看长度等于 64 B 容易漏掉后一行。

### 2.2 多核写相邻 GM，为什么加 SyncAll 仍然会丢值

假设四个核分别执行 `out.SetValue(r, result)`，`out` 是基址为 `0x1000` 的 FP32 数组。核 0～3 写入的地址依次是 `0x1000`、`0x1004`、`0x1008`、`0x100c`，全部落在 `0x1000～0x103f`。下面的执行顺序仍有风险。

~~~text
各核 SetValue(r, result)     四个核可能已经各自持有不同的脏副本
          ↓
核间 SyncAll                 所有参与核到达同步点
          ↓
各核 DCCI + DSB              各自写回并等待完成，旧字段仍可能覆盖新字段
~~~

[SyncAll][syncall] 协调参与核的执行进度，DCCI 处理本核缓存行，DSB 等待前序内存访问完成。**三者都不能把不同核的脏行按字段合并。** 即便让各核依次写回，最后一个核持有的旧字段仍可能覆盖其他核的结果。`volatile` 也无法修复这种冲突。官方 [DCCI 多核反例][collision] 展示了同样的问题。

### 2.3 按输出形态选择写法

| 输出形态 | 推荐做法 | 需要检查的条件 |
| --- | --- | --- |
| 每核一个 FP32 局部和 | 64 B 对齐的 workspace，每核独占一行，再集中汇总 | 每核间隔 16 个 FP32，读写两端都使用相同步长 |
| 每核一个紧凑整数状态字 | 不同地址可用 `WriteGmBypassDCache` | 并发前清理旧脏行，核对第 4 节的 2201 地址限制 |
| 每核一段连续向量，结果已在 UB | 用 MTE3 从 UB 搬到 GM | 各核实际写出范围不重叠，尾块单独处理 |
| 多核需要累加同一元素 | 选目标支持的原子操作，或先分核保存再归约 | 旁路写不提供原子加法语义 |

**例一，每核已有 8 个 FP32 输出。** 核 0 写 GM 的前 32 B，核 1 写后 32 B。两段共享一条 64 B Scalar 缓存行，但 UB → GM 的 MTE3 搬运不会各自产生 Scalar 脏行。下面假设每个核的 `localOut` 已计算完并完成 Vector 到 MTE3 的同步，`outGm` 已绑定同一输出数组，`r` 是唯一写者编号。

~~~cpp
constexpr uint32_t count = 8;  // 8 个 FP32，共 32 B
AscendC::DataCopy(outGm[r * count], localOut, count);
~~~

[连续 DataCopy][copy] 的 `count` 按元素计，搬运字节数会向下取整到 32 B 的整数倍。每核只有一个 FP32 时，直接传 `count = 1` 会得到 0 B；擅自传 8 又会多写七个元素。尾块可按目标支持情况使用 [DataCopyPad 的 UB → GM 接口][pad] 精确写出有效字节。还需确保没有其他核持有这些地址的 Scalar 脏副本，且在复用 UB 前等待搬运完成。

**例二，[Matmul + RMSNorm 沿 N 分核](/kernel-optimization/cce/rms/)。** 假设同一行由 P 个分片并行计算，每个分片输出一个 FP32 平方和。若直接写 `partial[row * P + rank]`，相邻分片可能相互覆盖。改用 64 B 对齐的工作区，为每个分片留出 16 个 FP32 槽位，只写第一个。

~~~text
生产者 r    slot = (row * P + r) * 16
            partial[slot] = sum(x_r²)
            DCCI 该行 → DSB(DDR) → 通知归约核
                                      ↓
归约核      等齐 P 个分片 → 处理读端旧副本
            total = Σ partial[(row * P + r) * 16]
            inv_rms = 1 / sqrt(total / N + eps)
                                      ↓
各分片      等系数发布完成 → 读取系数 → 缩放并写出
~~~

同时保存 M 行局部和时，工作区需要 `M × P × 64 B`，最终输出仍可紧凑排列。系数若也通过 Scalar 写 GM，发布它时同样要遵循下一节的交接顺序。循环复用工作区前，确认归约核已读完该槽位。

## 3. 跨核交接要完成三件事

| 问题 | 对应动作 | 使用边界 |
| --- | --- | --- |
| 新值仍留在写核的脏行里吗？ | Clean 写回；Clean + Invalid 写回后失效 | 单独 Invalid 会直接丢弃脏修改 |
| 写回完成了吗？消费者何时可以开始？ | [DataSyncBarrier][dsb] 等待前序访问完成，再用匹配的核间同步交接 | `DDR` 等待 GM 访问，`UB` 等待 UB 访问。DSB 本身不会通知另一个核 |
| 读核会继续命中旧副本吗？ | 交接后失效读端旧行，或用 [ReadGmBypassDCache][read] | 旁路读无法取回尚未从写核写出的数据 |

### 3.1 Scalar 写，另一个核的 Scalar 读

下面按**生产者独占写入，消费者只有干净旧副本**设计。若读端也持有同一行的脏副本，先解决第 2 节的写入所有权问题，否则读端清理脏行可能反向覆盖新值。

~~~text
生产者（核 0）                       消费者（核 1）
普通 Scalar 写入结果
       ↓
DCCI 写回并失效结果所在的行
       ↓
DSB(DDR) 等写回完成
       ↓
发出核间完成通知 ─────────────────→ 等到对应通知
                                          ↓
                                   DCCI 清除干净旧副本
                                          ↓
                                   普通 Scalar 读取新值
~~~

读端也可以在等到通知后直接旁路读。若生产者要循环复用同一槽位，还需等待消费者确认读完。跨流水交接时应使用对应的流水同步。把 GM 标志声明成 `volatile` 无法完成以上缓存维护。

### 3.2 Ascend C 单行写回示例

以下是设备端片段，使用 `kernel_operator.h`。调用者保证 `slot` 指向本核独占的结果行，且生产者、消费者在使用该行时已建立正确的核间时序。

~~~cpp
__aicore__ inline void FlushResultLine(AscendC::GlobalTensor<uint32_t>& slot)
{
    AscendC::DataCacheCleanAndInvalid<
        uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(slot);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

// 生产者代码片段，out 已绑定 64 B 对齐的 GM 地址
// 每个核只使用自己那一行的第一个 uint32_t
auto slot = out[16 * AscendC::GetBlockIdx()];
slot.SetValue(0, result);
FlushResultLine(slot);
// 此处再调用与消费者匹配的核间通知
~~~

示例假设普通单核类型启动。Mix 模式下同一组合内的多个 AIV 可能共享 `GetBlockIdx()`，需要为各子核分配独立槽位或指定唯一写者。核索引可参看 [CCE 开发指南](/kernel-optimization/cce/guide/)。

[DataCacheCleanAndInvalid][dcci] 有两种常用范围，参数生效规则不同。

- `SINGLE_CACHE_LINE` 按 `dst` 所在行处理，`dcciDst` 不生效。该模式不会根据 Tensor 的长度自动刷新整个数组。
- `ENTIRE_DATA_CACHE` 按 `dcciDst` 选择一致性目标，此时 `dst` 不生效。对 GM 使用 `CACHELINE_OUT`。全量操作会波及其他缓存内容，优先核算实际覆盖的行数。

## 4. 小字段什么时候适合旁路读写

跨核传递少量状态字、读取其他路径刚更新的计数值时，可以考虑 [ReadGmBypassDCache][read] 和 [WriteGmBypassDCache][write]。文档列出的类型为有符号或无符号的 8、16、32、64 位整数。旁路按操作数大小访问，仍需遵守地址和时序约束。

**从普通写切换到旁路写时，先处理遗留脏行。** 下例复用上节的函数，仅适用于当前核拥有这条行、其他核没有待写回副本的场景。

~~~cpp
__aicore__ inline void ReplaceStatus(__gm__ uint32_t* addr, uint32_t value)
{
    AscendC::GlobalTensor<uint32_t> status;
    status.SetGlobalBuffer(addr);
    FlushResultLine(status);  // DCCI + DSB，防止旧写回晚于旁路写
    AscendC::WriteGmBypassDCache<uint32_t>(addr, value);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

// 消费者在核间同步完成后读取
// uint32_t value = AscendC::ReadGmBypassDCache<uint32_t>(addr);
~~~

如果多个核需要旁路写同一条行内的不同字段，应在进入并发阶段**之前**完成旧副本清理与同步。不要让各核在其他核已写入新值后再各自清理旧脏行。已经全程采用旁路且确认没有缓存脏副本时，无需为每个字段重复清理。

:::caution[2201 的旁路写存在地址限制]
按本文核对的 [WriteGmBypassDCache 接口约束][write]，2201 上目标地址必须落在每个 128 B 对齐区间的前 32 B，即 `addr % 128 < 32`。偏移 32～127 时不执行写入。例如基址按 128 B 对齐，每核间隔 64 B，奇数核就会落在不可写区间。这样的布局可以隔离普通 Scalar 缓存行，却不适合直接改成 2201 旁路写。可改用 128 B 步长并验证实际基址。
:::

## 5. 只读热点数据怎样预取

适合预取的是即将重复访问、地址可提前算出、读取期间不会变化的元数据，例如分块描述符。依次读取大块输入时先考虑批量搬运，避免让 Scalar 逐元素加载。

~~~cpp
// meta 已绑定 GM，类型为 AscendC::GlobalTensor<uint64_t>
// 假定基址按 64 B 对齐，至少有 16 个 uint64_t
int64_t nextLineBytes = 64;
AscendC::DataCachePreload(meta, nextLineBytes);
// 在此执行与下一行无关的计算，给预取留出时间
uint64_t nextTile = meta.GetValue(8);
~~~

[DataCachePreload][preload] 每次预取一条缓存行，`cacheOffset` 按**字节**计，支持 `int16_t` 和 `int64_t`。示例偏移 64 B 对应下标 8。官方建议连续调用不超过 4 次，过密发射可能使指令队列拥塞。预取无法保证常驻，也不会自动刷新之后由其他核改写的数据。

## 6. 3510 SIMT 模式如何选择访存接口

### 6.1 先看下一次访问发生在哪里

| 数据特征 | 接口 | 访问策略 |
| --- | --- | --- |
| 反复查找的小表 | [asc_ldca][ldca] | 优先读 SIMT DCache，未命中再访问 L2 或 GM。缓存行仍可能被替换 |
| 一次性扫描的输入 | [asc_ldcg][ldcg] | 绕过 SIMT DCache，优先访问 L2，减少对热点行的挤占 |
| 本阶段写完不再读取的输出 | [asc_stcg][stcg] | 向 GM 写入，避免在 SIMT DCache 中分配输出缓存行 |
| 写完后本核很快需要再次读取的中间结果 | [asc_stwt][stwt] | 直写 GM，同时允许本核 SIMT DCache 缓存该行，后续可用 `asc_ldca` 读取 |

### 6.2 asc_stcg 和 asc_stwt 的写入路径

在 Ascend 950PR / 950DT 上，两者都写入 GM。**选型的关键是写入的数据是否值得占用当前核的 SIMT DCache。** 这里的 DCache 是第 1 节中行大小为 128 B 的 SIMT 缓存，与第 2 节讨论的 64 B Scalar 写回缓存分开处理。

| 对比项 | [asc_stcg][stcg] | [asc_stwt][stwt] |
| --- | --- | --- |
| 本核 SIMT DCache | `NON_CACHEABLE`，旁路写，不为新数据分配缓存行 | `CACHEABLE`，带缓存直写，可供本核复用 |
| 设备 GM 的 L2 策略 | `L2_CACHE_HINT_NORMAL_FV` | `L2_CACHE_HINT_NORMAL_FV` |
| 本核接下来用 `asc_ldca` 读 | 该次写入没有为读取预热 DCache | 若缓存行尚未被替换，有机会直接命中 |
| 典型负载 | 大块流式输出，后续主要由其他核消费 | 本核短时间内会反复查询的中间表 |

两个 API 的参数形式、类型重载和头文件相同。对照 asc-devkit 的 [FP32 stcg 实现][stcg-impl]和 [FP32 stwt 实现][stwt-impl]，可以直接看到传给 `__stg` 的两个模板参数。共享的 L2 参数是缓存策略提示，不能保证数据一直驻留在 L2。950 系列经 PCIe 访问 Host 内存时，两个接口都会忽略 L2 缓存策略。

~~~cpp
#include "simt_api/device_functions.h"

// SIMT 设备函数片段。两个输出各有唯一写者，idx 已通过边界检查。
asc_stcg(output + idx, value);  // 最终结果，本核不再访问
asc_stwt(table + idx, value);   // 中间表，后续本核还要查
~~~

示例使用 FP32。`half`、`half2` 使用 `simt_api/asc_fp16.h`，`bfloat16_t`、`bfloat16x2_t` 使用 `simt_api/asc_bf16.h`。SIMD 与 SIMT 混合编程时，GM 指针需要标注 `__gm__`。

### 6.3 写后复用与跨核可见性

例如一个核频繁查询小表，同时流式写出大批结果。可以让小表走 `asc_stwt`，后续查询走 `asc_ldca`，大批结果走 `asc_stcg`，减少输出挤占小表缓存行的机会。如果后续查询使用 `asc_ldcg`，读取会绕过 SIMT DCache，无法利用前一次写入留在本核的副本。

**跨核共享时，写端选择 `asc_stcg` 不能让读核已有的旧副本自动失效。** 生产者需要按通信协议保证数据写完再发布通知。消费者等到通知后，如果可能持有旧的 SIMT 缓存行，可用 `asc_ldcg` 从共享层读取，或按[缓存一致性指南][coherence]处理读端缓存。两个存储接口都不提供核间通知或原子更新。

SIMT 与 Scalar 访问同一块 GM 时要重新检查读端副本。例如 SIMT 已写完控制字段，Scalar 之前缓存过该字段，仍需在正确同步后处理 Scalar 的旧行。线程间使用 GM 标志时还要按作用域处理内存顺序，详见 [asc_threadfence][fence]。仅更换加载策略无法建立线程间的先后关系。

## 7. 怎样验证修复和性能收益

复现相邻写覆盖时，可用四个核分别写 1、2、3、4。先让各核缓存同一行初值，再同步开始写入。用相同输入对比紧凑 Scalar 写和独占行写，等设备任务完成后由 Host 分别按步长 1 和 16 取回四个结果，检查是否为 `[1, 2, 3, 4]`。重复多轮并更换初值，检查未写区域的哨兵。原写法偶尔通过不能排除竞态。

| 现象 | 优先检查 | 对照实验 |
| --- | --- | --- |
| 多核偶发丢结果，单核正常 | 是否有多个写者落在同一行 | 对齐基址，每核单独分配一行，写入核号和轮次并逐项比对 |
| 第二轮总读到第一轮的值 | 读核是否保留干净旧行，写核是否已完成写回 | 先预读旧值，再让生产者更新并通知。分别验证读前失效和旁路读 |
| 2201 上只有部分槽位写成功 | 目标地址低 7 位 | 以 128 B 对齐基址测试偏移 0、28、32、64，先填充哨兵值 |
| 加预取后反而变慢 | 是否重复预取同一行，预取与使用间隔是否过短 | 固定分核与输入，对比不预取、提前一行、提前两行的核耗时 |
| SIMT 查询表命中不稳定 | 一次性输入是否挤出热点，UB 是否压缩了缓存空间 | 固定 UB 占用，仅将流式输入从 `asc_ldca` 切到 `asc_ldcg` |
| SIMT 写出后查询变慢 | 大量输出是否挤出了本核热点表 | 固定表大小、读路径和同步方式，只切换输出的 `asc_stcg` / `asc_stwt`，核对结果后比较耗时 |

先验证完整输出，再记录预热后的耗时分布。做跨核测试时用明确的同步机制和有限的测试轮次，避免把依赖全部核同时驻留的自旋等待引入测试。

## 参考资料

[collision]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/cache_control/DataCacheCleanAndInvalid.md#example3_multi_core
[syncall]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.md
[copy]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_continuous.md
[pad]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_UBToGM.md

- CANN 9.3.0 Beta2 文档：[缓存一致性](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/930beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/memory_model/cache_coherence.md)和[系统缓存概述](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/930beta2/API/ascendcopapi/docs/zh/api/SIMD-API/basic_api/cache_control/system_cache_overview.md)。
- 本文的规格、接口与约束对照 CANN asc-devkit `00cf0c4d27` 的[内存模型][coherence]和[缓存控制概述][overview]。不同发行版请核对随包文档。
- [DataSyncBarrier 完整样例][example]、[缓存控制接口实现][impl]、[Scalar 旁路读写实现][scalar]。

[coherence]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/guide/programming_guide/advanced_programming/memory_model/cache_coherence.md
[overview]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/cache_control/system_cache_overview.md
[dcci]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/cache_control/DataCacheCleanAndInvalid.md
[preload]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/cache_control/DataCachePreload.md
[read]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/scalar_compute/ReadGmBypassDCache_ISASI.md
[write]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/scalar_compute/WriteGmBypassDCache_ISASI.md
[dsb]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/DataSyncBarrier_ISASI.md
[ldca]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMT-API/memory_access_functions/asc_ldca.md
[ldcg]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMT-API/memory_access_functions/asc_ldcg.md
[stcg]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMT-API/memory_access_functions/asc_stcg.md
[stwt]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMT-API/memory_access_functions/asc_stwt.md
[stcg-impl]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/impl/simt_api/device_functions_impl.h#L917
[stwt-impl]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/impl/simt_api/device_functions_impl.h#L1113
[fence]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/docs/zh/api/SIMT-API/sync_and_memory_fence/memory_fence/asc_threadfence.md
[example]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/examples/01_simd_cpp_api/03_basic_api/05_sync_control/data_sync_barrier/data_sync_barrier.asc
[impl]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/impl/basic_api/kernel_operator_cache_intf_impl.h#L94
[scalar]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/impl/basic_api/kernel_operator_scalar_intf_impl.h#L147
