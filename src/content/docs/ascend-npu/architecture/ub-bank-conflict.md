---
title: 昇腾 UB Bank Conflict · 地址映射与矩阵转置优化
sidebar:
  label: UB Bank 冲突
  order: 30
---

2026-12-28 · 更新于 2026-12-29 · Ascend NPU · 硬件架构

一个 Warp 的 32 个线程从 UB 读 FP32 矩阵的同一列。每行 64 个元素时，32 个读请求挤在同一个资源上。把每行扩到 65 个元素，请求分到 16 个资源。扩到 66 个元素，才分到 32 个。为什么多加一列和多加两列差这么多？

答案藏在**行跨度的字节数**里。下面先用 SIMD 的 8 个数据块解释 Bank Group，再用 Ascend 950 的 SIMT 样例算出这三个结果。文末的 Python 脚本可以直接替换行宽，检查自己的布局。

## 1. 先确定哪些请求在竞争

UB（Unified Buffer）是向量计算使用的片上存储。硬件把它分成多个 Bank，再把若干 Bank 组成一个 Bank Group（下文简称 BG）。每个 Bank 和每个 BG 都有并发访问限制。**同一时刻的请求超过某个资源的服务能力时，部分请求要等待，这就是 Bank 冲突。**

两条访问即使指向不同数据，也可能竞争同一组资源。反过来，先后发生的两次访问即使落在同一个 Bank，也未必相互阻塞。分析时先圈定并发范围。

- **SIMD** 看同一批 DataBlock，以及流水重叠时的读写请求。一个 DataBlock 为 32 B。
- **SIMT** 本文看同一 Warp 执行一条 UB 读指令时，各个活跃 Lane 发出的请求。先考虑能否合并，再判断资源竞争。
- **GM 与 DCache** 涉及另一段数据路径。这里的地址都以 UB 为基准，不能拿 GM 指针直接代入。

### 从地址生成到流水等待，冲突是怎样触发的

把一次 UB 访问拆成四步。这个模型用来判断请求能否并行，不假设芯片内部固定的仲裁优先级。

1. **生成地址**。SIMD 根据操作数基址、块步长和 Repeat 步长生成地址。SIMT 根据活跃线程的下标生成地址。Mask 掉的元素不应当作实际请求统计。
2. **确定请求粒度**。一条指令可能覆盖多个数据块。连续向量访问按所覆盖的块分析，950 的 SIMT 标量读还要先合并落在同一 8 B 区间的请求。线程数、元素数、最终请求数可能各不相同。
3. **检查并发限制**。将同一服务时段的请求映射到 Bank、BG 或 Subbank。先检查更细粒度的资源，再检查组级允许的读写组合。只要有一项超限，整批请求就无法同时完成。
4. **观察等待如何传播**。尚未得到服务的请求要等后续时段。依赖其结果的计算可能停顿，独立运算或其他流水也可能覆盖这段等待。因此局部冲突减少后，端到端耗时未必同比下降。

以 3510 的连续访问为例，假设一个 BG 内有 B0、B1 两个 Bank，三个请求来自互不重叠的数据。下面给出一种可行的服务顺序。

```text
同时到达    R(B0, 行 0)   R(B1, 行 0)   W(B0, 行 1)
时段 1      R(B0, 行 0)   R(B1, 行 0)       等待
时段 2                                  W(B0, 行 1)
```

如果只把写入从 B0 挪到 B1，仍然有两读一写留在同一组。若把写入移到另一个空闲 BG，这三个请求才有机会在同一时段完成。还有一种办法是复用寄存器中已有的 B0 数据，省去第一条读，剩下的一读一写落在不同 Bank，也能满足限制。

### 如何估算冲突下界

对一批已经拆分好的 3510 连续访问，记某个 BG 内两个 Bank 的读请求数为 `r0、r1`，写请求数为 `w0、w1`。按每 Bank 同时最多一次访问、每组最多一次写、总共最多两次访问的简化模型，服务这组请求至少需要：

```text
T_BG ≥ max(r0 + w0, r1 + w1, w0 + w1, ceil((r0 + r1 + w0 + w1) / 2))
```

前两项检查单 Bank 热点，第三项检查写入限制，最后一项检查整组的总请求量。不同 BG 可以并行，整批请求取各组下界的最大值。上例代入 `(1, 1, 1, 0)` 得到 2。这个数仅表示资源限制给出的最少服务时段，不能当作指令实测周期，也不适用于后文的 SIMT 合并读模型。

### 和数据竞争、带宽饱和有什么区别

| 现象 | 先检查什么 | 处理方向 |
| --- | --- | --- |
| 不同地址、结果正确，换步长后耗时呈周期性变化 | 请求是否集中到少数 BG | 调整布局或访问顺序 |
| 多线程写同一地址，结果随运行变化 | 写入所有权和同步语义 | 先保证正确性，按需要做归约或原子更新 |
| 各组访问均匀，增加并发后吞吐不再提高 | 总请求量和实际瓶颈所在的流水 | 减少读写、复用数据，检查 GM 搬运 |

加屏障可以改变请求重叠时间，也可能破坏原本有效的流水。只有数据依赖确实需要时才加入同步。

### 不同代际有哪些限制

按 [CANN Vector 逻辑架构](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/Vector_logical_arch/Vector_logical_arch.md)整理。表中列的是物理容量，每个 Bank 的行长都是 32 B。

| 产品 | UB | BG 数 × 每组 Bank 数 | 单 Bank | 单 Bank 行数 |
| --- | ---: | ---: | ---: | ---: |
| Atlas A2/A3（2201） | 192 KB | 16 × 3 | 4 KB | 128 |
| Ascend 950PR/DT（3510） | 256 KB | 8 × 2 | 16 KB | 512 |
| Ascend 960DT | 384 KB | 8 × 4 | 12 KB | 384 |

| 同一 BG 中的并发访问 | 2201 | 3510 | 960DT |
| --- | --- | --- | --- |
| 一读一写 | 同 Bank 冲突 | 同 Bank 冲突 | 同 Bank 冲突 |
| 两读 | 同组冲突 | 同 Bank 冲突，不同 Bank 可并行 | 同 Bank 冲突 |
| 两写 | 同组冲突 | 同组冲突 | 同 Bank 冲突，另有组级多写限制 |
| 两读一写 | 两读已触发 | 超过组级能力 | 即使分在三个 Bank 也冲突 |

[3510 专项优化指南][simd3510]进一步说明，同组一拍可服务不同 Bank 的两读或一读一写，不能完成两写。对 960DT，Vector 文档还列出了同组多读和多写限制。不要从每组有四个 Bank 推出能同时服务四次访问。后面的 Subbank 公式仅用于 950。

## 2. SIMD 算例一：为什么步长 16 会让 8 个块挤在一组

在 [2201 的交织布局](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.md) 下，Bank 0、16、32 同属 BG0。按字节地址 A 计算，连续的 32 B 块轮流落到 48 个 Bank。

```text
block = A // 32
bank  = block % 48
bg    = bank % 16
```

假设一条向量指令的一个 Repeat 读取 8 个块，起点是 UB 偏移 0。这里的 blk_stride 以 **32 B 块**为单位，第 i 个块的地址是 `i × blk_stride × 32`。

| blk_stride | 相邻块距离 | 8 个块的 BG 编号 | 最拥挤的组收到几次读 |
| ---: | ---: | --- | ---: |
| 1 | 32 B | 0, 1, 2, 3, 4, 5, 6, 7 | 1 |
| 4 | 128 B | 0, 4, 8, 12, 0, 4, 8, 12 | 2 |
| 16 | 512 B | 0, 0, 0, 0, 0, 0, 0, 0 | 8 |
| 17 | 544 B | 0, 1, 2, 3, 4, 5, 6, 7 | 1 |

步长 16 时，前三个块的地址分别为 0、512、1024 B，落在 Bank 0、16、32。虽然 Bank 各不相同，BG 却全为 0，已经触发 2201 的同组读冲突。

**怎么改才不读错数据？** 假设每行有效数据正好占 16 个块，按列取每行首块。可以在写入 UB 时把物理行跨度改为 17 个块，每行留一个空块。读取端也用 17。若原数据仍按 16 块紧密存放，只改读取参数就会从第二行开始读错。若生产者布局不能改，可考虑连续读后在寄存器内重排，再评估重排成本。

### 从一个 Repeat 推广到整个 Tile

对以 32 B 块为单位、使用固定步长的访问，可以写成：

```text
A(r, i) = base + 32 × (r × repeat_stride + i × blk_stride)
```

r 是 Repeat 编号，i 是本轮的块编号。设 BG 数为 G，每轮有 N 个连续编号的有效块，则在上述低位交织模型下，组编号的重复周期是 `G / gcd(G, blk_stride)`。本轮能覆盖的组数为 N 和周期中的较小值。

这解释了三个经常混淆的调节手段。**改基址**会把整组请求平移，适合错开两个操作数。**改块步长**才会改变单个操作数在一轮内覆盖多少组。**改 Repeat 步长**影响下一轮从哪一组开始，对当前轮内部的分布没有影响。实际 API 的步长也可能以元素、字节或块间空隙计，代入前应先换算成起点间距。

### 实际场景：ND 转 NZ 为什么只多申请 256 B

[2201 官方 ND 转 NZ 样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz)处理一个 144 × 128 的 FP16 Tile。原 Copy 的目标块步长为 144，取模后 `144 % 16 = 0`，同批 8 次写落在同组。给目标多分配一行空间，将目标块步长调为 145，`145 % 16 = 1`，8 次写就依次落到 8 组。

这里增加的空间是 `(145 − 144) × 128 × 2 = 256 B`。真正改变写入分布的是 **Copy 步长从 144 变为 145**。如果只把整个目标缓冲区后移 256 B，8 次写会一起平移 8 组，仍然挤在同一组。写回紧凑 NZ 时还要跳过内部填充。

同样的步长调整也能在 [3510 的 Regbase 实现][nz] 中看到。[官方 ND2NZ 对照实验][nd]里，3510 的向量阶段从 45.25 μs 降到 9.14 μs，整个任务却只从 141.691 μs 降到 140.403 μs，约快 0.9%。该样例的主要耗时落在 MTE2/MTE3。遇到类似情况，应继续检查搬运与计算的重叠，不能把向量阶段的加速比直接当成算子收益。

## 3. SIMD 算例二：950 上加 256 B 能解决什么

3510 的地址位可以直接拆开。下图用全局 Bank 编号 0～15，BG0 包含 Bank 0 和 Bank 8。

```text
字节地址位     17 ... 9      8       7 ... 5       4 ... 0
含义          Bank 内行号   组内 Bank   BG 编号       行内偏移
```

假设读取 src 的第一个 32 B 块，同时写入 dst 的第一个块。两个缓冲区各占 4096 B，src 起点为 0。

| dst 起点 | Bank | BG | 和 src 的一读一写 |
| ---: | ---: | ---: | --- |
| 4096 B | 0 | 0 | 同 Bank 冲突 |
| 4352 B（加 256 B） | 8 | 0 | 同组不同 Bank，允许一读一写 |
| 4128 B（加 32 B） | 1 | 1 | 这两个块分到不同组 |

因为 `bank = (A // 32) % 16`，完整的 Bank 编号每 512 B 重复，BG 编号每 256 B 重复。加 256 B 只切换组内 Bank。若把这对请求换成**两次写**，它们仍在 BG0，依然冲突。

这里仅追踪一对块。若两个操作数各自连续访问 8 个块，它们可能都覆盖全部 8 个 BG。只看首地址会漏掉块间的交叉冲突，需要把同一时刻的所有请求放在一起检查。

### 用官方 14 个 SIMD 场景定位冲突

[3510 官方 SIMD 指南][simd3510]分别讨论连续和离散访存。连续读写先看 32 B 的 Bank 与 BG，Gather / Scatter 还要看 8 B 的 Subbank。对照 [bank_conflict_3510 的测试结果][simdcases]时，先在 [config.h][cfg] 找地址和步长，再到 [vf_func.h][vf] 确认同一轮实际发出了哪些读写。

| SIMD Case | 比较什么 | 怎样解释结果 |
| --- | --- | --- |
| 1～5 | 加法的两个输入与输出改变基址，部分场景原地写回 | 对比 2 与 3、4 与 5，分别检查地址完全重叠和同 Bank 不同行。原地写回仍会占用写端口 |
| 6～8 | 固定三个基址，改变循环展开和计算量 | 6 与 7 用来观察调度改变后读写压力如何转移。8 增加了计算量，低冲突率未必代表耗时更短 |
| 9、10 | Gather 索引从连续改为 0、128 交替 | FP32 下两地址相差 512 B，同一 Bank、同一 Subbank、不同深度。对照设备计时，不能把计数器缺失当成零冲突 |
| 11、12 | 同一轮的块步长从 1 改到 8 | 32 B 步长覆盖八组，256 B 步长集中到一组。对应第 6 节的按行与按列访问 |
| 13、14 | 分别在同一轮内和不同轮之间重复读取相同地址 | 区分能合并的同地址读取与同一资源上不同行的竞争 |

## 4. SIMT 算例：不同 Bank 为什么还会撞车

在 [Ascend 950 SIMT 官方样例](https://gitcode.com/cann/asc-devkit/blob/master/examples/03_simt_api/02_features/01_api_features/00_memory_access/bank_conflict/README.md)中，32 个线程各读取一个对齐的 FP32 元素。每个 Bank 的一行分为四个 8 B 的 Subbank。下面把每个 8 B 对齐区间称作一个读块。

```text
一行 32 B    [ 0..7 ][ 8..15 ][ 16..23 ][ 24..31 ]
Subbank        0        1         2          3

bank      = (A // 32) % 16
bg        = bank % 8
subbank   = (A // 8) % 4
读块编号   = A // 8
资源编号   = bg * 4 + subbank = (A // 8) % 32
```

判断一条 Warp 读指令时分两步。先合并指向同一读块的请求，再看每个资源编号下还有多少个不同读块。

| 字节地址 | Bank | BG | Subbank | 读块编号 | 与地址 0 一起读 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 0 | 0 | 0 | 0 | 同一 8 B，可合并 |
| 8 | 0 | 0 | 1 | 1 | 使用不同 Subbank |
| 32 | 1 | 1 | 0 | 4 | 使用不同 BG |
| 256 | 8 | 0 | 0 | 32 | 不同 Bank，争用相同资源 |
| 512 | 0 | 0 | 0 | 64 | 同 Bank 不同行，争用相同资源 |

于是上一节有效的 256 B 偏移，放到这条 SIMT 读指令里就失效了。两个地址的读块编号相差 32，对 32 取模后正好相同。

### 复盘官方五组访问

令 t 为 0～31 的线程编号，数组起点为 UB 偏移 0。表中统计的是按上述公式算出的请求分布。

| Case | FP32 元素下标 | 合并后读块数 | 占用资源数 | 单个资源最多收到的读块数 |
| --- | --- | ---: | ---: | ---: |
| 0 | 0 | 1 | 1 | 1 |
| 1 | 2 × t | 32 | 32 | 1 |
| 2 | t | 16 | 16 | 1 |
| 3 | 128 × t | 32 | 1 | 32 |
| 4 | 64 × t | 32 | 1 | 32 |

Case 0 和 Case 4 都只用一个资源，结果却相反。前者能合并为一次读取，后者要服务 32 个不同读块。官方样例报告 Case 3、4 的计时均显著高于 Case 1。**32 个读块集中在同一资源，不等于整个 Kernel 慢 32 倍。** 指令开销、其他流水和延迟隐藏都会影响实测结果。这里的合并规则只用于上述读场景，不能据此判断多个线程写同一地址是否安全。

## 5. 矩阵转置：64、65、66 列的区别

[3510 官方 SIMT 指南][simt3510]和[转置内核源码][transpose]提供了一组可直接对照的实验。输入为 1024 × 1024 的 FP32 矩阵，Case 5 和 Case 6 都用 UB 中转，保证 GM 读写尽量连续。两者的逻辑 Tile 都是 32 × 32。

| 官方场景 | UB 物理行宽 | 同列相邻行间隔 | 每个 Warp 使用的读资源数 | 官方 Task Duration |
| --- | ---: | ---: | ---: | ---: |
| Case 5 | 32 个 FP32 | 128 B，即 16 个读块 | 2 | 23.912 μs |
| Case 6 | 34 个 FP32 | 136 B，即 17 个读块 | 32 | 15.152 μs |

每行增加 2 个 FP32，整个 Tile 多占 256 B。步长 16 在 32 个资源中只会交替访问两个编号，步长 17 则能遍历全部编号。官方记录的任务耗时下降约 36.6%。这里改变的是**行跨度**，与第 3 节整体平移缓冲区 256 B 的作用不同。

把同样的推导扩展到逻辑形状为 32 × 64 的 FP32 Tile。写入 UB 时按行存放，转置时让一个 Warp 的第 t 个线程读取第 t 行的第 0 列。设物理行宽为 P 个 FP32 元素，首地址按 8 B 对齐。

```cpp
// 示意代码。分配 32 * P 个 float，逻辑列数保持 64。
ub[row * P + col] = input[row * 64 + col];
// 所有写入完成并按执行范围同步后，按列读取。
float value = ub[lane * P + col];
output[col * 32 + lane] = value;
```

对第 0 列，取 UB 基址为 0，线程 t 的字节地址为 `4 × P × t`。

| P | 行跨度 | 前 8 个线程的资源编号 | 全 Warp 最拥挤资源的读块数 | 额外 UB |
| ---: | ---: | --- | ---: | ---: |
| 64 | 256 B | 0, 0, 0, 0, 0, 0, 0, 0 | 32 | 0 |
| 65 | 260 B | 0, 0, 1, 1, 2, 2, 3, 3 | 2 | 128 B |
| 66 | 264 B | 0, 1, 2, 3, 4, 5, 6, 7 | 1 | 256 B |
| 72 | 288 B | 0, 4, 8, 12, 16, 20, 24, 28 | 4 | 1024 B |

P 为 65 时，线程 0 和 1 分别读字节地址 0、260。它们属于不同读块，却落在同一资源，不能像连续读取两个 FP32 那样合并。P 为 66 时，每跨一行前进 33 个读块，等价于资源编号前进 1，正好遍历全部 32 个资源。

当行跨度是 8 B 的整数倍，且 32 个线程读取不同读块时，可令 `s = 行跨度 / 8`。资源编号的循环长度为 `32 / gcd(s, 32)`。因此让 s 为奇数可以遍历全部资源。260 B 不能整除 8，必须逐地址计算。

**落地时还要看搬运对齐。** 264 B 不是 32 B 的倍数。如果所用搬运接口要求每行起点按 32 B 对齐，不能直接采用 P=66。可以先测满足对齐的 P=72，也可以保持紧凑搬入，在 UB 内重排或调整线程分工。重排开销和增加的 UB 占用都要计入完整算子。

## 6. 从算子场景选择优化方法

### 规则逐元素运算：优先改变遍历方向

[3510 优化指南][simd3510]用 8 × 64 的 FP32 矩阵逐元素加一举例。若每次从 8 行各取一个 32 B 块，相邻块相隔 64 × 4 = 256 B，8 个块全部命中同一个 BG。若一次取一行内的 8 个连续块，刚好覆盖 8 个 BG。

```text
按列取块    0, 256, 512, 768, 1024, 1280, 1536, 1792 B → BG 0,0,0,0,0,0,0,0
按行取块    0,  32,  64,  96,  128,  160,  192,  224 B → BG 0,1,2,3,4,5,6,7
```

逐元素加一不依赖遍历次序，可以直接换方向，不必增加 UB。若改为列归约，则需要保留每列的部分和，并检查寄存器占用与浮点累加顺序。

### 多输入融合：先减少请求，再移动缓冲区

以 `y = x * x + bias` 为例，若生成代码重复加载相同的 x，先检查能否只加载一次，让乘法的两个输入复用同一寄存器。再检查 bias 能否跨行复用。若编译器已经消除了重复读取，继续改写相同表达式不会减少 UB 流量。

对于真正独立的 X、Y、Z，分别列出当前批次的读写块。若冲突只出现在同时读 X、Y 和写 Z 的阶段，可尝试错开 Z 的起点。若三者各覆盖全部 BG，平移不会降低每组的总压力，此时应考虑分批处理或调整写回时机。

### 双缓冲：检查相邻 Tile 的重叠阶段

单独执行一个 Tile 没有冲突，开启双缓冲后吞吐却下降，可以把第 k 块的计算读取、第 k+1 块的搬入写入和第 k−1 块的搬出读取画到同一时间线上。先确认实际流水确实重叠，再检查这些访问涉及的 UB 区间。

例如 3510 上两个槽位间距为 4096 B，对应位置的 Bank 编号完全相同。若热点是一对读写，可尝试在两个槽位之间留出 256 B。若热点是两次写，256 B 保留了原来的 BG 编号，应改测其他满足对齐的间距或错开写入。增加间隙后还要重新计算能否保留双缓冲。

### 动态 Gather：按实际索引分布优化

KV Cache 和 MoE 算子里，先区分索引表位于哪里、被索引的数据又在哪里。若 `cache[slot]` 直接读 GM，单凭 slot 分散不能诊断为 UB 冲突。只有数据已经搬入 UB，才对实际的 UB 偏移做统计。

对同一条 Warp 读指令，分别用连续、重复、固定间隔和真实业务索引统计合并后的读块数。重复索引可能受益于合并，固定间隔反而可能制造热点。若每个 Token 对应一段连续向量，可以让相邻 Lane 分担同一个 Token 的不同列。调整线程分工后，要检查输出顺序、尾块 Mask 和跨线程归约成本。

### 调优时先改哪一项

| 观察到的分布 | 优先尝试 | 需要复查的代价 |
| --- | --- | --- |
| 单个输入在一轮内就集中到少数组 | 换遍历方向、改物理行宽或块步长 | 生产者与消费者布局是否一致 |
| 单独访问均匀，合并后少数组过载 | 调整操作数之间的基址间隙 | 对齐、完整块覆盖范围 |
| 大部分组都被两读一写占满 | 寄存器复用、拆分访问时段 | 寄存器溢出、流水重叠率 |
| Warp 读不同块却集中到相同 Subbank | 调整行跨度、重新分配 Lane | 搬运对齐和重排成本 |
| 只有真实动态索引出现长尾 | 回放索引，按请求分布重新分工 | 分组、恢复顺序和额外访存 |

## 7. 用 Python 检查自己的地址序列

下面的脚本只依赖标准库。输入是一条 Warp 读指令中各线程的 UB 字节地址，假定每个线程读取一个 4 B 对齐的 FP32。返回三项依次为合并后的读块数、使用的资源数、最拥挤资源收到的不同读块数。

```python
from collections import Counter

def ub_read_profile(addresses):
    blocks = set()
    for addr in addresses:
        if addr < 0 or addr % 4:
            raise ValueError("需要非负且 4 B 对齐的 UB 地址")
        blocks.add(addr // 8)
    counts = Counter(block % 32 for block in blocks)
    return len(blocks), len(counts), max(counts.values(), default=0)

def column(pitch, col=0, base=0):
    return ub_read_profile(base + 4 * (t * pitch + col) for t in range(32))

for pitch in (64, 65, 66, 72):
    print(pitch, column(pitch))

assert column(32) == (32, 2, 16)  # 官方转置 Case 5
assert column(34) == (32, 32, 1)  # 官方转置 Case 6
assert column(64) == (32, 1, 32)
assert column(65) == (32, 16, 2)
assert column(66) == (32, 32, 1)
assert column(72) == (32, 8, 4)
assert ub_read_profile(4 * t for t in range(32)) == (16, 16, 1)
```

这个脚本只能预测指定模型下的地址竞争。部分 Lane 被屏蔽时只传入有效地址。若编译器生成更宽的访问，先检查实际指令覆盖的 8 B 区间和拆分方式，再决定如何建模。

## 8. 在 950 上复现并验证

以下两组命令分别从已配置 CANN 环境的 asc-devkit 仓库根目录运行。SIMD 和 SIMT 样例各自编号，不能直接按编号对应。

### SIMD：比较横向与跨行读写

先跑第 3 节的 Case 11 和 12。构建、生成数据和校验结果都需要使用匹配的场景，切换测试时保留各自的构建目录。

```bash
set -e
cd examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_3510
for case_id in 11 12; do
    build_dir="build-case-$case_id"
    cmake -S . -B "$build_dir" -DCMAKE_ASC_ARCHITECTURES=dav-3510 \
        -DSCENARIO_NUM="$case_id"
    cmake --build "$build_dir" --parallel
    (
        cd "$build_dir"
        python3 ../scripts/gen_data.py --case "$case_id"
        ./demo
        python3 ../scripts/verify_result.py output/output_z.bin output/golden.bin
    )
done
```

### SIMT：比较 Warp 内读取的合并与冲突

```bash
set -e
cd examples/03_simt_api/02_features/01_api_features/00_memory_access/bank_conflict
for case_id in 0 1 2 3 4; do
    build_dir="build-case-$case_id"
    cmake -S . -B "$build_dir" -DCMAKE_ASC_ARCHITECTURES=dav-3510 \
        -DSCENARIO_NUM="$case_id"
    cmake --build "$build_dir" --parallel
    (cd "$build_dir" && ./demo)
done
```

[样例说明](https://gitcode.com/cann/asc-devkit/blob/master/examples/03_simt_api/02_features/01_api_features/00_memory_access/bank_conflict/README.md)指出，这类 Subbank 冲突在该样例中无法由 msOpProf 直接捕获，因此用设备侧 `clock()` 包围重复读取循环，让主机取回各线程的 cycles。复现时先检查精度，再比较同一设备、相同循环次数下多轮运行的中位数。将 Case 1 作为分散访问基线，Case 2 用来观察合并，Case 3、4 用来观察冲突。

最后回到真实算子，固定输入形状和线程组织，只改变物理行宽。记录精度、UB 峰值、搬运时间和端到端延迟。如果局部读取更快但总耗时增加，优先检查额外搬运、对齐处理和双缓冲是否仍能保留。

本文中的分布表由地址公式推导，性能趋势来自官方样例，未在本地进行 NPU 性能测试。延伸阅读可参见[昇腾 950 SIMT 与 Triton 编译链](/kernel-optimization/triton/ascend-950-simt/)。

## 9. asc-devkit 参考资料索引

下表按问题选择入口，链接跟随 master。本文按官方仓库 `00cf0c4d27` 核对场景编号、参数与样例数据。

| 要排查的问题 | 指南与实现 |
| --- | --- |
| 950 连续读写、离散访问和步长 | [3510 SIMD 优化指南][simd3510] · [14 个场景与性能数据][simdcases] · [参数表][cfg] · [VF 实现][vf] |
| Atlas A2 / A3 上 Add 的源、目的地址重叠 | [2201 的 8 个 Add 场景][add2201] |
| ND 转 NZ 的目标块步长 | [2201 / 3510 对照][nd] · [3510 Regbase 实现][nz] · [Tensor API 版本][tensor] |
| 950 Warp 内离散读取和矩阵转置 | [3510 SIMT 优化指南][simt3510] · [五组读地址样例][warp] · [矩阵转置源码][transpose] |
| 迁移到 Ascend 960DT | [9201 SIMT 优化指南][simt9201] · [9201 专用样例][warp9201]，按目标架构重新核对地址映射 |

[simd3510]: https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_3510.md
[simt3510]: https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/operator_practice/simt_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_3510.md
[simt9201]: https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/operator_practice/simt_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_9201.md
[vf]: https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_3510/vf_func.h
[cfg]: https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_3510/config.h
[simdcases]: https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_3510/README.md
[add2201]: https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub/README.md
[nd]: https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz/README.md
[nz]: https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz/bank_conflict_nd2nz_3510.h
[tensor]: https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/07_tensor_api/06_best_practices/04_memory_access/00_bank_conflict/README.md
[transpose]: https://gitcode.com/cann/asc-devkit/blob/master/examples/03_simt_api/03_best_practices/00_memory_optimizations/matrix_transpose_practice/matrix_transpose.asc
[warp]: https://gitcode.com/cann/asc-devkit/blob/master/examples/03_simt_api/02_features/01_api_features/00_memory_access/bank_conflict/bank_conflict.asc
[warp9201]: https://gitcode.com/cann/asc-devkit/blob/master/examples/03_simt_api/02_features/01_api_features/00_memory_access/bank_conflict_9201/README.md
