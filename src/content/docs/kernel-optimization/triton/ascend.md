---
title: Triton Ascend 入门：架构设计、GPU 与 NPU 对比及调优
sidebar:
  label: Triton Ascend 入门
  order: 1
---

2026-12-26 · Triton · Ascend NPU

## Triton Ascend 的设计

Triton 让开发者以一块数据为单位描述计算。Triton Ascend 复用这套编程模型，把「这一块数据怎么算」和「在昇腾上如何搬运、调度、执行」分开。以向量加法为例，开发者给出每块的地址范围和有效元素，后端决定怎样利用片上存储和计算单元。

### 语言、编译器和运行时

Triton Ascend 在标准 Triton 语言之上提供昇腾扩展。普通向量加法直接使用标准语法即可。沿着这个例子看，编译和运行分为以下几步。

| 阶段 | 向量加法在这一层是什么样子 |
| --- | --- |
| Python 与 JIT | 主机指定网格和编译期常量。前端把块内的索引、读写和加法转换为 Triton IR（TTIR） |
| Triton Ascend 后端 | 分析指针和掩码，将规则访问转成结构化切片，用 Linalg 等 MLIR 方言表达逐元素计算 |
| 毕昇编译器 | 从 Linalg 继续降低到 AscendNPU IR，安排片上空间、搬运和指令调度，生成设备目标文件 `kernel*.o` |
| 运行时与驱动 | 加载编译产物，在设备流上提交任务。相同特化条件下可复用编译缓存 |

理解访存的关键是看地址。对于 `X + pid * BLOCK + i`，块内相邻地址只差一个元素，编译器有机会把它识别为一段连续内存。换成 `X + index[i]` 后，要先读索引才能确定地址，连续搬运的条件就可能消失。读 IR 时可以先找 TTIR 中的指针偏移，再到下一层检查是否保留了连续切片。

在典型的 SIMD 向量路径上，可以把数据流理解为从全局内存（GM）搬到片上缓冲区（UB），由 Vector 单元相加，再写回 GM。矩阵乘法才会进一步涉及 Cube。Ascend 950 的后端还提供 SIMT 和混合执行路径，混合模式可将离散访问交给 SIMT。具体支持取决于设备与编译器版本，下面使用默认模式。

## GPU Triton 与 NPU Triton 有哪些差异

下面以 NVIDIA CUDA 后端和 Ascend 的典型 SIMD 路径为例。两者都能表达同一个块程序，从 TTIR 往下，编译器需要回答的硬件问题开始不同。

| 对比项 | NVIDIA GPU | Ascend NPU |
| --- | --- | --- |
| 典型编译路径 | TTIR → TTGIR → LLVM IR → PTX → cubin | TTIR → Linalg → AscendNPU IR → 设备目标文件 |
| 块内并行 | 编译器通过布局把元素分给线程和 warp | 编译器把块计算组织成向量指令、矩阵运算及数据搬运 |
| 片上存储 | 关注寄存器、共享内存用量及其对驻留线程块数的影响 | 向量计算关注 UB 容量，矩阵计算还要考虑 L1、L0 等缓冲区 |
| 连续访问的收益 | 相邻线程的访问有机会合并为更少的内存事务 | 规则切片便于批量搬运和向量处理 |
| 调优起点 | 块形状、线程布局、`num_warps`、流水级数 | 块形状、可并行的块数、搬运对齐、片上工作集与流水重叠 |

例如，一个 program 处理 1024 个 FP32 元素。GPU 上不能据此推断它需要 1024 个线程。NPU 上，如果两份输入和一份输出同时完整驻留 UB，数据就占 `3 × 1024 × 4 = 12 KiB`。实际分配还取决于缓冲复用、对齐和流水级数。迁移时可以沿用块内索引公式，块长则需要重新测量。

[查看本站迁移的交互式架构图解](/kernel-optimization/triton/architecture/)。建议先看[两条编译路径](/kernel-optimization/triton/architecture/#overview)，再对照[同一算子的 IR](/kernel-optimization/triton/architecture/#ir)。图中的六层是用于比较的抽象分层，各后端可能跳过某些层。使用 Ascend 950 时还可以查看[执行模式分流](/kernel-optimization/triton/architecture/#ascend950)。

## 同一个向量加法如何在两端运行

假设向量有 2050 个元素，每块处理 1024 个。两端都启动 3 个 program，前两个各处理一整块，最后一个只写下标 2048 和 2049。这里的 program 是逻辑工作单元，网格大小不代表物理核心数量。

下面的 `add_kernel` 和启动表达式两端共用。分别在各自的 Python 环境中运行，主机代码有三处需要切换。

| 操作 | CUDA 环境 | Ascend 环境 |
| --- | --- | --- |
| 加载后端 | 使用支持 CUDA 的 PyTorch 和 Triton，去掉 `import torch_npu` | 导入 `torch_npu`，使用 triton-ascend |
| 创建和检查张量 | 将设备字符串设为 `"cuda"` | 使用 `"npu"` |
| 等待设备完成 | `torch.cuda.synchronize()` | `torch.npu.synchronize()` |

### 配置 Ascend 环境

先按[官方安装说明](https://github.com/triton-lang/triton-ascend#-quick-installation)匹配驱动、CANN、PyTorch 和 torch_npu，并在当前终端加载 CANN 环境。建议在独立的 Python 环境中安装，发行包名为 `triton-ascend`，导入名为 `triton`。

```bash
python -m pip install triton-ascend
python -c 'import torch, torch_npu, triton; print(triton.__version__, torch.npu.is_available())'
```

确认最后一项为 `True`。将下面的代码保存为 `add.py`，执行 `python add.py`。示例限定在当前 NPU 上的一维连续 FP32 张量。

```python
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def add_kernel(X, Y, Z, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n
    x = tl.load(X + offsets, mask=valid, other=0.0)
    y = tl.load(Y + offsets, mask=valid, other=0.0)
    tl.store(Z + offsets, x + y, mask=valid)


def add(x, y, block):
    assert x.ndim == 1 and x.shape == y.shape
    assert x.is_contiguous() and y.is_contiguous()
    assert x.device == y.device and x.device.type == "npu"
    assert x.dtype == y.dtype == torch.float32
    z = torch.empty_like(x)
    n = x.numel()
    if n:
        grid = (triton.cdiv(n, block),)
        add_kernel[grid](x, y, z, n, BLOCK=block)
    return z


def inputs(n):
    return tuple(torch.randn(n, device="npu", dtype=torch.float32)
                 for _ in range(2))


for b in (256, 512, 1024, 2048):
    for n in (0, 1, b - 1, b, b + 1, 2 * b + 2):
        x, y = inputs(n)
        actual = add(x, y, b)
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), x.cpu() + y.cpu())
    print(f"BLOCK={b} passed")
```

`triton.cdiv` 向上取整，保证尾块有人处理。`tl.arange` 生成块内下标，这里选用 2 的幂作为块长。`other=0.0` 只决定无效位置的读取结果，写回仍要单独加掩码。归约场景还要考虑填充值是否影响结果，见[尾块的掩码与归约](/kernel-optimization/triton/mask/)。

## 按故障出现的位置调试

- **导入成功但 NPU 不可用**。先执行 `npu-smi info`，再单独运行 `torch.ones(1, device="npu")`。基础张量分配失败时，先检查设备可见性和 CANN 环境。
- **第一次调用编译失败**。保留报错中的首个失败阶段，固定一个块长和输入规模。若错误涉及 TTIR，先查类型、广播与编译期常量。若错误发生在后端分配 UB 时，先把块长减半复测。
- **只在非整块长度出错**。将输入改成递增序列和全 1 向量，预期位置 i 的值为 i+1。检查第一个错误下标是否落在块边界，并核对两个 load 和一个 store 的掩码。
- **异常出现在后续拷贝处**。设备提交是异步的。像示例一样把同步放在可疑调用之后，逐个缩小范围。测速时将同步移到计时批次的边界。

## 用块长实验判断瓶颈

把下面的代码追加到同一个文件。每组先预热，再对 7 批调用取中位数。这里测的是包含 Python 提交开销的平均耗时，两个实现都复用输出缓冲区。

```python
from statistics import median
from time import perf_counter


def bench(fn, repeats=50):
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(repeats):
            fn()
        torch.npu.synchronize()
        samples.append((perf_counter() - start) / repeats)
    seconds = median(samples)
    print(f"{seconds * 1e6:.2f} us, {3 * n * x.element_size() / seconds / 1e9:.2f} GB/s")


for n in (4096, 2**22, 2**22 + 1):
    x, y = inputs(n)
    z = torch.empty_like(x)
    ref = torch.add(x, y)
    print(n, "torch")
    bench(lambda: torch.add(x, y, out=z))
    for b in (256, 512, 1024, 2048):
        grid = (triton.cdiv(n, b),)
        def run():
            add_kernel[grid](x, y, z, n, BLOCK=b)
        z.fill_(float("nan"))
        run()
        torch.testing.assert_close(z, ref)
        print(n, b)
        bench(run)
```

每个 FP32 元素读两次、写一次，逻辑流量为 12 字节。表观带宽用 `12 × n / 秒数` 计算，缓存命中和额外搬运都会让它与实际 GM 带宽有差异。

读结果时，先固定 n 比较块长，再固定块长比较形状。

| 观察 | 下一步验证 |
| --- | --- |
| 小向量耗时几乎不随块长变化 | 用 CANN 的 msprof 时间线对照主机提交和设备执行时间，判断启动开销占比 |
| 大向量增大块长后变慢 | 对照网格大小和编译器的 UB 分配信息。块长翻倍会让 program 数接近减半，也会增大单块工作集 |
| 多一个元素就明显变慢 | 交替重复测量两个形状，检查新增尾块是否引入额外调度批次或掩码开销 |

如果大向量已经接近同形状的 PyTorch 基线，可以继续试验把后续 ReLU 融入写回前的计算。与分开执行的加法和 ReLU 相比，融合能省去中间张量的一次写入和一次读取。此时要改用相同的加法加 ReLU 作为对照。

## 参考资料

- [Triton Ascend 官方架构设计与核心特性](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/architecture_design_and_core_features.md) 介绍编译阶段、访存转换和执行模式。
- [Triton 与 Triton-Ascend 六层编译架构与 IR 图解](https://notes.alexander1115.dpdns.org/triton-ascend-architecture) 对照同一算子在不同后端的 IR 表达。
