---
title: Triton Ascend 950 · SIMT 离散访存与编译链
sidebar:
  label: 950 SIMT 编译链
  order: 30
---

2026-12-28 · NPU 算子开发 · 编译器源码分析

写 KV Cache 或 MoE 算子时，经常需要先读一个索引，再用它访问数据。放到 Triton 里，核心只有两行。

```python
idx = tl.load(Index + offsets)
x = tl.load(X + idx)
```

第一行的地址可以提前算出来。第二行要等第一行返回，才能知道下一批数据落在哪里。如果相邻元素的索引是 `[100, 5, 999, 20]`，一个连续搬运请求很难恰好覆盖它们。

昇腾 950 提供了两种处理这类访存的途径。可以保留外层 SIMD 流水，只把离散操作交给 SIMT 向量函数，也可以把整个 Triton Kernel 交给 TritonGPU 编译链，按线程分配数据。**当前分析版本默认选择前一种编译策略，具体操作能否命中 SIMT 模板还要看匹配条件。**

本文沿着三个问题读源码。谁决定访存地址？谁决定一个 Program 由哪些线程执行？当 SIMD 和 SIMT 共享一块 UB 时，谁负责安排数据依赖？

## 昇腾 950 的 SIMT 适配分为三个层次

可以沿两个方向读这套代码。写算子时，从硬件能做什么出发，选择 Triton 表达方式，再检查编译器如何实现。排查性能时，从生成的 IR 反查编译模式，最后回到实际的地址和数据依赖。

| 层次 | 核心问题 | 开发者可以控制什么 | 在哪里核对 |
| --- | --- | --- | --- |
| 硬件与 Ascend C 执行模型 | 谁算地址，数据放在哪儿？ | 核间分块、VF 线程数、UB 缓冲区、搬运顺序 | 第 1～2 节的 `asc_vf_call` 和 `SimtCompute` |
| Triton 编程接口 | 把多大范围交给 SIMT？ | Program 网格、逻辑 Tile、编译模式、显式 Scope | 第 3、6 节的 `NPUOptions` 和 TLA |
| AscendNPU-IR 编译实现 | 如何把逻辑计算映射到硬件并保持数据依赖？ | 通过形状、布局和编译选项影响后端决策 | 第 4～6 节的模板调用、TTGIR Layout 和 VF 访存分析 |

### 第一层 · 从核间分工到线程内寻址

以把一批 Token 写入 KV Cache 为例，可以把执行过程拆成三个尺度。

1. **核间分工**。外层先确定本次处理哪些 Token。矩阵乘等密集计算可以交给 Cube，索引与向量处理则关注 AIV。单独的 Cache 写入通常只需考虑向量侧。
2. **块内的数据流**。如果相邻 Token 的源数据连续，可以分块搬入 UB。要不要经过 UB，取决于复用次数、搬运成本和可用空间。直接访问 GM 的 SIMT 路径也值得对照。
3. **线程内的地址计算**。在 VF 内，每个线程从索引表取出目标槽位，结合片内偏移得到最终地址。相邻 Lane 能否访问连续地址，取决于线程分工和索引分布。

这里有两条独立的约束。UB 中的数据在最后一次读取之前不能被覆盖。即使这条依赖完全正确，多个线程仍可能把不同值写入同一 GM 地址。前者要检查缓冲区的生命周期和同步，后者要先定义重复索引的写入规则。

### 第二层 · 在 Triton 中选择 SIMT 的作用范围

普通 Triton 代码描述一组元素要做什么，`compile_mode` 决定编译策略。需要直接控制 UB 和 VF 边界时，再看 TLA。下面把同一个索引更新需求放到几种写法中比较。

| 选择 | 源码里明确表达的内容 | 留给编译器的决策 |
| --- | --- | --- |
| `simd` | 张量计算和掩码，指定 SIMD 路径 | 结构化访存、分块、向量化 |
| `simd_simt_template` | 保持普通 Triton 表达，允许使用模板 | 哪些操作满足模板的类型、形状和轴条件 |
| `simt_only` | 整个普通 Kernel 走 Pure SIMT，指定 `num_warps` 等配置 | Program 调度、元素到线程的布局、线程间通信 |
| TLA 的 `with tla.scope.simt()` | 手动标出局部 VF，明确哪些 UB 数据跨区域使用 | 区域转换、内存效果分析和后端资源安排 |

前三行是编译模式。最后一行是源码里的区域表达方式。对于已有 Triton Kernel，先比较前三种模式能隔离编译策略的影响。若需要让一次 GM 搬入的数据连续供 SIMD 和 SIMT 使用，再用 TLA 验证这块 UB 是否能按预期复用。

### 第三层 · 在 IR 中分别追踪控制流和数据流

以 `tl.load(X + idx)` 为起点，先确认编译入口，再选择要看的中间产物。

```text
普通 Triton Kernel
  ├─ 注册了 ttir_to_linalg
  │    └─ 查 parallel_mode → 查具体模板调用 → 查 VF 的读写与 UB 生命周期
  └─ 直接进入 ttir_to_npubin
       └─ 查逻辑 Program 映射 → 查 TTGIR 编码 → 查 Ascend 访存转换

显式 TLA 区域
  └─ 查 tla_to_ttadapter → 查 vector_mode → 查 UB 指针和 VF 边界
```

**控制流**回答哪个核运行哪个 Program、哪些线程参与计算。**数据流**回答线程拿到哪些元素、访问哪个地址空间、结果何时能被后续操作读取。两者要结合起来看。例如 `num_warps=4` 可以说明线程组织的配置，却无法说明一次 Gather 有多少相邻地址。

### 用一组地址串起三层

假设每个槽位有 4 个元素，目标槽位依次为 `[7, 2]`，以元素为单位计算偏移。下面只取 8 个逻辑元素，不假设它们一定由 8 个物理线程处理。

```text
逻辑元素 i       0   1   2   3   4   5   6   7
Token = i // 4   0   0   0   0   1   1   1   1
槽位 slot        7   7   7   7   2   2   2   2
片内偏移 i % 4   0   1   2   3   0   1   2   3
GM 目标下标     28  29  30  31   8   9  10  11
```

从硬件看，目标是两段各自连续的地址。从 Triton 看，可以让一个 Program 负责一个 Token，先读一次槽位，再用 `tl.arange` 生成连续偏移。从 IR 看，要验证槽位读取是否在逻辑上按 Token 共享，以及连续偏移最终如何分配给 Lane。这个例子解释了为什么看到动态索引后，还要继续检查索引粒度。

## 1. 先看硬件暴露给开发者的接口

在 A2/A3 上写向量算子，开发者通常先把全局内存（GM）中的数据分块搬到片上 Unified Buffer（UB），再安排向量运算和写回。950 的向量侧支持寄存器式 SIMD，也提供 SIMT 线程编程接口。矩阵计算仍需结合 Cube 的计算和搬运路径考虑。

| 观察角度 | SIMD | SIMT |
| --- | --- | --- |
| 代码描述的对象 | 向量、寄存器、掩码 | 单个线程处理的元素 |
| 地址生成 | 常见于连续或固定步长访问 | 每个线程可以独立算地址 |
| 控制流 | 向量掩码、外层标量控制 | 线程分支，同一 Warp 内可能发生分歧 |
| 优先考察的成本 | 搬运、分块、流水重叠 | 访存合并、分支、寄存器和线程通信 |

这是两种编程视角，不能据此推断存在两套可独立并发的物理向量单元。

950PR 和 950DT 的 Warp 包含 32 个线程，Lane ID 为 0～31。在线程块内，`threadIdx.x` 给出线程编号，`blockDim.x` 给出 x 方向线程数。`__simt_vf__` 标记 SIMT Vector Function（VF），`__launch_bounds__` 约束编译期最大线程数，实际调用的线程规模另行指定。参见 [CANN Lane ID 文档](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMT-API/Warp_functions/lane_id_functions/laneid.md) 和 [Ascend C 算子开发指南](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=75)。

### 同一段加法，两种分工

下面两段示意代码都只处理外层已经分配好的一块数据，省略队列、同步和尾块。

```cpp
// SIMD 视角
AscendC::DataCopy(xLocal, xGm[offset], tileSize);
AscendC::DataCopy(yLocal, yGm[offset], tileSize);
AscendC::Add(zLocal, xLocal, yLocal, tileSize);
AscendC::DataCopy(zGm[offset], zLocal, tileSize);
```

```cpp
// SIMT 视角，调用者已将 GM 指针移动到当前块起点
__simt_vf__ __aicore__ inline void AddSimt(
    __gm__ float* x, __gm__ float* y,
    __gm__ float* z, uint32_t n)
{
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        z[i] = x[i] + y[i];
    }
}
```

256 个线程处理 1024 个元素时，线程 0 处理 0、256、512、768，线程 1 处理 1、257、513、769。沿着一个线程看，步长为 256。沿着同一轮的相邻线程看，地址连续。**分析访存效率时，第二个视角尤其重要。** 把下标换成 `idx[i]`，这种连续性就由输入数据决定了。

## 2. 在真实 Scatter 算子里找到线程边界

打开 sgl-kernel-npu 的 [scatter_nd_update_simt.h](https://github.com/sgl-project/sgl-kernel-npu/blob/e7d1ef85aec08bd55d7ebbdbc1220fb82b3125d9/csrc/mem_cache/scatter_nd_update_hp/op_kernel/arch35/scatter_nd_update_simt.h#L33)。建议先搜索调用点 `asc_vf_call<SimtCompute`，再往回看函数体。下面摘录调用结构，省略类型转换。

```cpp
asc_vf_call<SimtCompute<INDICES_T, PARAMS_T, TYPE_T, OFFSET_T>>(
    dim3(THREAD_NUM), /* UB 索引、UB 数据、GM 输出、步长和形状等 */
    /* ... */ magic, shift);
SimdFree(idxLocal, xLocal);
```

调用者把 UB 中的索引、待写数据、步长和输出形状，以及 GM 输出指针交给 VF。进入 `SimtCompute` 后，每个线程执行以下逻辑。

```cpp
for (uint32_t index = threadIdx.x; index < currUbTilingSize; index += blockDim.x) {
    TYPE_T globalIdx = xOffSet + index;
    TYPE_T quotient = Simt::UintDiv(globalIdx, magic, shift);
    TYPE_T currIndiceIdx = quotient * rankSize;
    TYPE_T scatterAxisIdx = globalIdx - quotient * sliceSize;
    OFFSET_T idx = 0;
    bool outOfBound = false;
    for (TYPE_T dim = 0; dim < rankSize; ++dim) {
        INDICES_T indiceVal = idxLocalAddr[currIndiceIdx + dim - indiceOffSet];
        outOfBound |=
            (indiceVal < static_cast<INDICES_T>(0) || static_cast<TYPE_T>(indiceVal) > outputShapeAddr[dim]);
        idx += static_cast<OFFSET_T>(indiceVal) * strideListAddr[dim];
    }
    if (!outOfBound) {
        uint64_t dst = static_cast<uint64_t>(idx + scatterAxisIdx);
        outputGmAddr[dst] = xLocalAddr[index];
    }
}
```

例如 `sliceSize=4`、`globalIdx=9`，商为 2，片内偏移为 1。线程读取第 2 组坐标，按各维 stride 算出目标切片起点，再写入起点后的第 1 个元素。若坐标为 `[2, 3]`，步长为 `[40, 4]`，最终下标就是 `2×40 + 3×4 + 1 = 93`。

这段代码也指出了两个容易忽略的问题。

- 除法和取模发生在地址计算的关键路径上。这里给 `Simt::UintDiv` 传入预计算的 `magic` 和 `shift`，后面会看到编译器里的同类优化。
- 最后一行是普通写入。边界检查只能过滤越界坐标。如果多个线程写同一地址，必须另外核对算子的重复索引语义。可对照同目录的 [确定性实现](https://github.com/sgl-project/sgl-kernel-npu/blob/e7d1ef85aec08bd55d7ebbdbc1220fb82b3125d9/csrc/mem_cache/scatter_nd_update_hp/op_kernel/arch35/scatter_nd_update_deterministic_simt.h)。

## 3. 从 Triton Python 跟到编译分流

换成读方向的 Gather，保留同一个难点，即数据地址依赖索引值。下面的示例假定有效位置上的索引均在 X 的范围内。尾块 mask 只保护 Index 和 Y 的逻辑长度。

```python
import triton
import triton.language as tl

@triton.jit
def gather_kernel(X, Index, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    idx = tl.load(Index + offsets, mask=mask, other=0)
    x = tl.load(X + idx, mask=mask, other=0.0)
    tl.store(Y + offsets, x, mask=mask)
```

`tl.arange` 构造逻辑元素坐标，代码没有指定哪个线程处理第 100 个元素。要回答这个问题，先看 launch 时选择了哪条编译路径。

```python
BLOCK = 1024
grid = (triton.cdiv(N, BLOCK),)
for mode in ("simd", "simd_simt_template", "simt_only"):
    gather_kernel[grid](x, indices, y, N, BLOCK=BLOCK,
                        num_warps=4, compile_mode=mode)
```

这是一段模式对照示例，依赖已准备好的 NPU 张量和匹配的编译环境。不同版本对各模式的算子覆盖可能不同。

### 3.1 先读选项，再读 stages

在 [compiler.py 的模式定义](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py#L1498) 中可以找到三个规范名称。

| compile_mode | 常规 Triton Kernel 的路径 |
| --- | --- |
| `simd` | 结构化 SIMD 编译 |
| `simd_simt_template` | 默认模式，950 上允许匹配 SIMT 模板，A2/A3 保留普通 SIMD 流程 |
| `simt_only` | 显式选择 Pure SIMT，受目标架构检查约束 |

`unstructured_in_simt` 是第二种模式的别名。[NPUOptions](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py#L1644) 定义默认值。[选项初始化](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py#L1762) 在纯 SIMT 下设置 `is_pure_simt=True` 和 `parallel_mode="simt"`。

继续到 [编译阶段注册](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py#L2143)。下面保留关键分支，省略调试包装和架构选择。

```python
if options.enable_tla_mode:
    stages["ttir"] = lambda src, metadata: make_tla_ttir(src, metadata, options)
    stages["ttadapter"] = lambda src, metadata: tla_to_ttadapter(src, metadata, options)
else:
    stages["ttir"] = lambda src, metadata: make_ttir(src, metadata, options)
    if not options.is_pure_simt:
        stages["ttadapter"] = lambda src, metadata: ttir_to_linalg(src, metadata, options)

if options.is_pure_simt and not options.enable_tla_mode:
    stages["npubin"] = lambda src, metadata: ttir_to_npubin(src, metadata, options)
else:
    # 此处只展示 950 分支
    stages["npubin"] = lambda src, metadata: linalg_to_bin_enable_npu_compile_910_95(
        src, metadata, options)
```

这里的关键证据是 `ttadapter` 是否注册。普通 Pure SIMT 跳过前端的 `ttir_to_linalg`。显式 TLA 有独立分支，看到代码里出现 SIMT Scope，不能直接推断整个 Kernel 都走了 Pure SIMT。

```text
Triton Python → TTIR
                 ├─ SIMD / 模板混合 → TritonToLinalg → HFusion / HIVM
                 │                                     ├─ SIMD
                 │                                     └─ 匹配的 SIMT 模板
                 └─ Pure SIMT → TritonGPU IR → Ascend 专用转换与 LLVM 降低
两条主路径最终都生成 npubin，上图省略模板链接和部分中间阶段。
```

### 3.2 对照传给 BiShengIR 的命令行

[编译参数组装](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py#L1869) 中，纯 SIMT 分支追加了以下选项。

```python
_compile_option_list += ["--enable-hivm-compile=false"]
_compile_option_list += ["--enable-triton-ir-compile"]
_compile_option_list += ["--pure-simt"]
_compile_option_list += [f"--num-warps={opt.num_warps}"]
```

第一组开关决定编译入口，最后一个参数把并行配置交给后端。`--simt-optimization-mode` 在指定非零配置时传入。`--simt-stack-limit` 对应 [栈配置读取逻辑](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py#L1918)，优先读取 torch_npu 的 `acl_default.json` 中的 `StackSize.simt_stack_size`，源码回退值为 1152。它是这个版本的默认配置，不能当成设备硬件上限。

## 4. 沿混合路径追踪一次模板选择

要确认哪些操作实际会进入 SIMT，先读 [scan_simt_route.mlir](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/unittest/Conversion/950PR/TritonToLinalg/scan_simt_route.mlir)。这个测试对同一份输入分别打开和关闭 `compile-on-910-95`，用 FileCheck 检查转换后的函数属性。

```text
// ON-CHECK-LABEL: func.func @cumsum_1d_f32
// ON-CHECK-SAME: parallel_mode = "mix_simd_simt"
// OFF-CHECK-LABEL: func.func @cumsum_1d_f32
// OFF-CHECK-SAME: parallel_mode = "simd"
```

按测试中 `isSimtScan()` 的匹配规则整理如下。

| `tt.scan` 的形式 | 950 上该测试预期的路由 |
| --- | --- |
| 单一加法，可折叠到一维的 Cumsum | SIMT 模板 |
| 单一乘法，至少 16 位，可折叠到一维的 Cumprod | SIMT 模板 |
| 至少 16 位，沿最内轴做 Cumprod | SIMT 模板 |
| 8 位 Cumprod、非最内轴且未折叠的 Cumprod | SIMD |
| 未折叠为一维的多维 Cumsum、其他组合函数 | SIMD |

这解释了为什么同一个 Python API 改一下轴或 dtype，编译结果就可能变化。函数上的 `mix_simd_simt` 说明出现混合执行需求。要确认具体是哪条操作触发的，还要继续看转换前后的 IR 和模板调用。另一个可对照的测试是 [sin_cos_simt_route.mlir](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/unittest/Conversion/950PR/TritonToLinalg/sin_cos_simt_route.mlir)。

回到最初的 Gather。可以把规则部分交给搬运和 SIMD，把索引读取后的离散加载交给 SIMT，再由 SIMD 消费结果。这里只是候选分工，Scan 测试不能证明任意 Gather 一定命中模板。

在 AscendNPU-IR 的 [RegBase 模板实现](https://gitcode.com/Ascend/AscendNPU-IR/tree/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Template/lib/RegBase/Vector) 和 [模板头文件](https://gitcode.com/Ascend/AscendNPU-IR/tree/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Template/include/RegBase) 中，可按数据流查找具体实现。

| 数据流或运算 | 文件 |
| --- | --- |
| 从 GM 或 UB 离散读取到 UB | `SIMTGatherOutToUB.h`、`SIMTGatherUBToUB.h` |
| UB 离散写回 GM | `SIMTScatterUBToOut.cpp` |
| 索引选择与更新 | `SIMTIndexSelect.cpp`、`SIMTIndexPut.cpp` |
| 直方图与间接原子更新 | `SIMTHistogram1D.cpp`、`SIMTIndirectAtomicBlock.cpp` |
| 前缀和 | `CumsumSimtSklansky.cpp` |
| 三角函数与公共工具 | `SIMTTrigCommon.h`、`SimtUtils.h` |

## 5. 沿 Pure SIMT 路径追踪 Program 和线程

打开 [TritonPipelines.cpp](https://gitcode.com/Ascend/AscendNPU-IR/blob/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Triton/Pipelines/TritonPipelines.cpp#L115)。沿 `buildTritonLayoutPipeline` 和 `buildLowerTritonPipeline` 读，比按文件名遍历所有 Pass 更容易区分可选优化和固定阶段。

### 5.1 第一层映射，逻辑 Program 到物理核

[SIMTAutoBlockify.cpp](https://gitcode.com/Ascend/AscendNPU-IR/blob/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Triton/Transforms/SIMTAutoBlockify.cpp#L21) 的开头给出了算法。启用这个 Pass 时，编译器将逻辑网格线性化，再按物理核数切分。

```python
# 根据源码注释整理的伪代码
chunk = ceildiv(logicalGridSize, physicalCoreNum)
begin = hw_block_id * chunk
end = min(begin + chunk, logicalGridSize)
for linear in range(begin, end):
    pid_x, pid_y, pid_z = unflatten(linear, grid_x, grid_y)
    run_program(pid_x, pid_y, pid_z)
```

假设一维网格有 10 个 Program，4 个物理核参与执行，每核分到的区间上限为 3 个 Program。

| 硬件线性 Block ID | 逻辑 Program ID |
| --- | --- |
| 0 | 0、1、2 |
| 1 | 3、4、5 |
| 2 | 6、7、8 |
| 3 | 9 |

硬件编号来自 `gpu.linear_block_id`，后续降到 `ascend_dpx::BlockIdxOp`。Pass 重写 `tt.get_program_id`，保留 `tt.get_num_programs` 供后续处理。因此在这个例子中，硬件编号 1 可以先后执行逻辑编号 3、4、5。把 `tl.program_id(0)` 当成物理核号会误读整个调度过程。

### 5.2 第二层映射，Program 内的元素到线程

对于前文的 Gather，`grid` 决定 Program 数量，`BLOCK=1024` 表示每个 Program 的逻辑元素数。若按 4 个 Warp、每 Warp 32 线程分配，共 128 个逻辑线程，平均每线程 8 个元素。具体哪 8 个由 Layout 决定。

[TTIR 转 TTGIR 的配置](https://gitcode.com/Ascend/AscendNPU-IR/blob/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Triton/Pipelines/TritonPipelines.cpp#L196) 有一个容易引起误解的细节。

```cpp
// TODO: Adapt target for NPU
convertTritonToTritonGPUOpt.target = "cuda:80";
convertTritonToTritonGPUOpt.numWarps = options.numWarps;
convertTritonToTritonGPUOpt.threadsPerWarp = options.threadsPerWarp;
#if BSPUB_DAVINCI_BISHENGIR
convertTritonToTritonGPUOpt.shared = options.sharedDynamicSize;
convertTritonToTritonGPUOpt.superBlockFactor = options.superBlockFactor;
#endif
pm.addPass(mlir::triton::createConvertTritonToTritonGPU(
    convertTritonToTritonGPUOpt));
optimizeThroughLayoutAssignment(pm, options);
```

这里确实保留了 `cuda:80` 和一条 TODO。它出现在复用 TritonGPU 的中间转换配置中。判断最终目标要继续看 Ascend 专用转换和产物，单凭这个字符串不能推断生成了 PTX。

换一个便于画图的 `[4, 128]` 张量，假设使用以下示意布局。

```text
#blocked = #ttg.blocked<{
  sizePerThread = [1, 4],
  threadsPerWarp = [1, 32],
  warpsPerCTA = [4, 1],
  order = [1, 0]
}>
```

每个线程沿列持有 4 个元素，32 个线程覆盖一行，4 个 Warp 覆盖四行。下面的区间采用左闭右开写法。

```text
Warp 0   Lane 0 → row 0 [0,4)     Lane 31 → row 0 [124,128)
Warp 1   Lane 0 → row 1 [0,4)     Lane 31 → row 1 [124,128)
Warp 2   Lane 0 → row 2 [0,4)     Lane 31 → row 2 [124,128)
Warp 3   Lane 0 → row 3 [0,4)     Lane 31 → row 3 [124,128)
```

这个布局示例用于解释字段。前文 Gather 的实际布局需要查看编译得到的 TTGIR。即使输出坐标按列连续，`X + idx` 的物理地址仍可能很分散。

### 5.3 从优化 Pass 追到设备相关转换

在 [Triton Transforms](https://gitcode.com/Ascend/AscendNPU-IR/tree/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Triton/Transforms) 下，可以按问题查找以下 Pass。具体启用条件以 Pipeline 中的选项和构建宏为准。

| 要追踪的问题 | 对应 Pass |
| --- | --- |
| 优化选项如何传入 IR | `SetBishengirSimtOptAttr` |
| 表达式和访存如何改写 | `OptimizeSIMTExpressions`、`OptimizeLoads` |
| 线程间协作如何优化 | `OptimizeSIMTCollectives` |
| 整数地址计算能否简化 | `SIMTFastDiv` |
| 调试代码的初始化与结束在哪里插入 | `SIMTInsertInitAndFinishForDebug` |

以 `tl.sum(x, axis=0)` 为例，常见实现先做线程局部归约，再在 Warp 内交换数据，必要时跨 Warp 汇总。是否使用 Shuffle、共享内存以及多少次同步，要看具体 Layout 和降低结果。

再看 `row = offsets // stride` 与 `col = offsets % stride`。它们和第 2 节 Scatter 的商、余数计算完全对应。可对照 [SIMTFastDiv.cpp](https://gitcode.com/Ascend/AscendNPU-IR/blob/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Triton/Transforms/SIMTFastDiv.cpp) 阅读。该版本的 Pipeline 以 `enableSIMTFastDiv && useDPX` 为条件注册快速除法 Pass，不能假定所有整除表达式都会被替换。

[后半段 Lowering](https://gitcode.com/Ascend/AscendNPU-IR/blob/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Triton/Pipelines/TritonPipelines.cpp#L221) 中值得设置断点的调用依次包括以下几处，部分为条件分支。

```text
buildTritonLayoutPipeline
  → LowerDotBuffersAndSharedMem
  → SIMTFastDiv
  → ConvertSCFToCF
  → AllocateAscendSharedMemory
  → PopulateSharedMemoryOffsetToDPX
  → ConvertTritonAscendGPUToLLVM
  → SinkDPXLoad
  → FlattenMemDescArgs
  → ConvertTritonGPUToLLVM
  → GetTritonMetadata
```

为什么 Dot 的共享内存处理排在 Layout 优化之后？源码注释给出了原因。先确定 Dot 操作数的 LinearEncoding，再让共享内存的 `local_load` 直接生成需要的布局，有机会省掉一次 `ttg.convert_layout`，也能根据目标布局选择共享内存 swizzle。这里还可以追踪 `EnableAscendDPXMMA` 等路径，但仅凭 Pass 存在无法判断某个 `tl.dot` 形状和 dtype 是否受支持。

与 NVIDIA Triton 对照时，TTIR、TTGIR 和分布式 Layout 是可以复用的分析层。继续向下，NVIDIA 的 NVVM/PTX 路径和昇腾的 Ascend 专用转换、DPX 及设备工具链分开。两边 Warp 都是 32，也不能直接照搬寄存器预算、共享内存占用和并发度经验。

## 6. TLA 如何让 SIMD 和 SIMT 共享 UB

如果开发者已经知道哪些数据要放在 UB、哪些地址必须由线程计算，可以通过 TLA 显式划分区域。下面整理自 [to_ptr.py 的前端测试](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/unittest/tla_ut/simt/to_ptr.py#L18)。

```python
import triton.language as tl
import triton.language.extra.tla as tla

@tla.jit
def root_pointer_load_store(X, Y):
    ub = tla.alloc((256,), tl.float32)
    x_gm = tla.view(X, (256,), strides=(1,))
    y_gm = tla.view(Y, (256,), strides=(1,))
    with tla.scope.vector():
        tla.load_gm_to_ub(x_gm, ub)
        with tla.scope.simt():
            i = 1 + 2 * tl.arange(0, 128)
            p = tla.simt.to_ptr(ub)
            a = tl.load(p + i)
            b = tl.load(X + i)
            tl.store(p + i, a + b + 1.0)
        tla.store_ub_to_gm(ub, y_gm)
```

可以手算结果来检查对地址空间的理解。外层先复制整个 X，内层只更新奇数位置。若 X、Y 独立，则偶数位置保留 `X[i]`，奇数位置得到 `2 * X[i] + 1`。其中 `a` 来自 UB，`b` 来自 GM。

打开 [tla.simt.to_ptr 的实现](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/language/tla/simt.py#L12)，有三个重要约束。

1. 在 SIMT VF 内使用它，输入是外层定义的 UB Buffer。接口契约要求零逻辑偏移和连续行主序布局。
2. 返回值保留元素类型，地址空间为 6，不携带 shape 和 stride。非连续下标要自行计算。
3. 转换不会分配 Buffer、执行 DMA 或添加同步。GM 指针可直接使用。

### 共享数据后，编译器还要解决什么？

外层的搬入必须先于 VF 的读取，VF 写入必须对后续搬出可见，UB 也不能提前复用。可以从 [Scope 变换](https://gitcode.com/Ascend/AscendNPU-IR/tree/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Scope/Transforms) 和 [HIVM 变换](https://gitcode.com/Ascend/AscendNPU-IR/tree/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/HIVM/Transforms) 两个目录交叉阅读。

| 关注点 | 源码入口 |
| --- | --- |
| 传播 SIMT 执行模式、变换区域内操作 | `PropagateSIMTMode`、`TransformOpForSIMT` |
| 保留函数边界、拆分模块 | `MarkSimtScopeNoInline`、`SplitSimtModule` |
| 分块与类型合法化 | `SIMTVFSubTiling`、`LegalizeBoolForSimtVF` |
| 推导 VF 读写行为 | `InferSimtVFMemEffect` |
| 推导并落实访存作用域 | `InferSimtVFMemScopeHint`、`MaterializeSimtVFMemScope` |
| 插入内存语义 | `InsertMemSemanticForSimtVF` |

表中按职责分组。实际调度顺序要查 [HIVMRegbasePipelines.cpp](https://gitcode.com/Ascend/AscendNPU-IR/blob/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/HIVM/Pipelines/regbase/HIVMRegbasePipelines.cpp)。例如内存规划会接收 `simtVFDynamicSize`，流水优化也要考虑 SIMT 模式下可用的 UB 预算。分析性能时，除了数 VF 里的指令，还应检查外层是否因资源变化缩小了 Tile 或减少了多缓冲机会。

## 7. 回到 SGLang，如何选择要测的路径

以 KV Cache 写入为例。下面只演示单个连续向量的写入，假定 `HEAD_DIM` 是受支持的二次幂，非负槽位合法且没有写冲突。

```python
@triton.jit
def store_kv_cache(src, cache, slot_mapping, HEAD_DIM: tl.constexpr):
    token = tl.program_id(0)
    slot = tl.load(slot_mapping + token)
    if slot >= 0:
        d = tl.arange(0, HEAD_DIM)
        x = tl.load(src + token * HEAD_DIM + d)
        tl.store(cache + slot * HEAD_DIM + d, x)
```

和开头的 Gather 相比，这里每个 Program 只读一次动态槽位。槽位之间可能相隔很远，同一槽位内的 `HEAD_DIM` 个元素却是连续的。随着 Head 增大，连续搬运可能占据主要时间。因此选模式前，先问一句，**动态索引是每个元素一个，还是整段数据共享一个？**

| 算子 | 优先对照的方案 | 主要观察项 |
| --- | --- | --- |
| KV Cache Gather / Scatter、Paged Attention 页表 | 混合与 Pure SIMT | 每次索引对应的连续字节数 |
| MoE Permute / Unpermute | 混合与 Pure SIMT | 目标分散度、重复写和归约 |
| TopK Routing、Sampling | 混合与 Pure SIMT | 分支分歧、线程通信 |
| Histogram、Prefix Sum | SIMT 模板与 Pure SIMT | 原子冲突、跨 Warp 汇总 |
| RMSNorm、RoPE | 先建立 SIMD 基线 | 连续读写带宽、归约开销 |
| GEMM、Flash Attention | 先确认 Cube 路径，再看局部 SIMT | 矩阵利用率、搬运重叠、页表访问 |

### 一套可复查的实验顺序

1. 固定形状、dtype 和索引序列。先用连续索引，再用页内连续、全局随机两组分布。对 Scatter 另设重复索引用例，并明确期望的冲突语义。
2. 分别编译三种模式，记录成功与失败。对 Gather 用 `torch.index_select(x, 0, indices.long())` 校验结果，覆盖不足一个 Block 和非整块尾部。
3. 保存完整编译选项。混合路径查 `parallel_mode` 和实际模板调用，Pure SIMT 查 `--pure-simt`、TTGIR Layout 和共享内存分配，TLA 查 `scope.scope` 的 `vector_mode` 以及 VF 前后的访存依赖。
4. 分离编译与运行时间。预热后按相同方式同步设备，重复测量并报告中位数。先固定逻辑 Tile，再单独扫描 `BLOCK` 和 Pure SIMT 的 `num_warps`。
5. 若性能变化与预期相反，依次核对地址连续性、线程分歧、布局转换、UB 预算和同步。记录 CANN、驱动和仓库版本，避免把版本差异归因于执行模式。

## 8. 源码版本与复查入口

本文依据以下提交做静态分析，示意布局和调度算例均为手工推导，未在 950 真机上编译或跑分。文中的算子选型是实验起点。

- [triton-ascend · a5dffc25a](https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/backend/compiler.py) 负责模式选择、阶段注册、模板路由和 TLA 接口。
- [AscendNPU-IR · 61d9dbb3e](https://gitcode.com/Ascend/AscendNPU-IR/blob/61d9dbb3e5bf6d53db859d6ff5e0d101fc436c9a/bishengir/lib/Dialect/Triton/Pipelines/TritonPipelines.cpp) 提供 TritonGPU 编译流程、Ascend 专用变换、模板和混合 VF 管理。
- [sgl-kernel-npu · e7d1ef85a](https://github.com/sgl-project/sgl-kernel-npu/blob/e7d1ef85aec08bd55d7ebbdbc1220fb82b3125d9/csrc/mem_cache/scatter_nd_update_hp/op_kernel/arch35/scatter_nd_update_simt.h) 展示真实算子如何把 UB 数据交给 SIMT 线程并写回 GM。

三个仓库并排检出时，可以从父目录用以下命令复查关键分支。

```bash
rg -n 'compile_mode|is_pure_simt|ttir_to_npubin|--pure-simt' \
  triton-ascend/third_party/ascend/backend/compiler.py

rg -n 'SIMTAutoBlockify|ConvertTritonToTritonGPU|SIMTFastDiv|AscendGPUToLLVM' \
  AscendNPU-IR/bishengir/lib/Dialect/Triton/Pipelines/TritonPipelines.cpp

rg -n 'asc_vf_call|threadIdx.x|UintDiv|outputGmAddr\[dst\]' \
  sgl-kernel-npu/csrc/mem_cache/scatter_nd_update_hp/op_kernel/arch35/scatter_nd_update_simt.h
```

回到最初那条 `tl.load(X + idx)`，读懂它要跨过三层映射。输入索引决定实际地址，编译模式决定它进入模板还是 TritonGPU，Layout 和调度再决定由哪些线程、哪些物理核执行。把这三层分开，就能从一条 Python 语句追到值得检查的设备代码。
