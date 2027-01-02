---
title: Triton Ascend 950 VV 算子 · 分核、归约与访存调优
description: 用 BF16 RMSNorm 建立设备基线，分析短行、超宽行和离散访存，核算 UB 与有效带宽。
sidebar:
  label: 950 VV 调优
  order: 40
---

本文把以 AIV 向量计算为主、没有矩阵乘主循环的内核统称为 VV，包括连续的多个向量阶段。VV 不表示必须启动两个 AIV。出现 QK、PV 或 GEMM 时，接着看 [CV 调优指南](../ascend-950-cv-tuning/)。

适用范围为 Ascend 950PR / 950DT 上的 Triton Ascend 常规 SIMD 路径，源码基线为 [a5dffc25 的调优指南][perf]。下文的耗时趋势是排查假设，字节数是模型推导，示例尚未在 950 上执行。旧版 wheel 若没有对应选项，先测默认路径。

## 1. 常见 VV 算子与切分方式

先确定哪些元素必须一起算，再选 program 的工作范围。一个 program 负责一行只适合部分形状。

| 类型 | 输入 → 输出 | 合理的第一刀 | 必须守住的边界 |
| --- | --- | --- | --- |
| Add、SiLU、残差相加 | 两路或单路 [M,H] → [M,H] | 连续布局展平，按元素块切 | 广播、转置或有行间空洞时按真实 stride 寻址 |
| SwiGLU、RoPE | [M,2H] → [M,H] 或 [T,heads,D] → 同形 | 同一块取齐一对操作数 | 分半与奇偶交错的配对规则不同 |
| RMSNorm、LayerNorm | X[M,H]、γ[H] 等 → Y[M,H] | 行间并行，行内归约 | 统计量覆盖有效 H，跨块时先合并统计量 |
| Softmax | S[M,H] → P[M,H] | 短行合批，长行分段 | 最大值和指数和共享同一数值基准 |
| 动态量化 | X[M,H] → Q[M,H] 和 scale[M,ceil(H/G)] | 每次处理完整量化组 G | 与参考实现统一舍入、饱和、零组和尾组定义 |
| MoE 重排、Paged KV Gather | slot[T]、cache[S,D] → [T,D] | 先解码槽位，再连续搬 D | 逻辑 token 与物理 slot 分开，重复写入要有合并规则 |

**选路示例。** 对 X[4096,4096]，按行切有 4096 份独立工作。对 X[4,4096]，同一写法只有 4 份。把 BLOCK 从 4096 改到 1024 并在 program 内循环四次，仍然只有 4 份独立工作。要增加并行度，需要把部分归约交给其他 program，并支付合并代价。

## 2. 开箱性能与常见问题

### 2.1 建立三个可比基线

用同一批数据比较框架原生融合实现、下面的朴素 Triton 和单项改动后的 Triton。拆开的 PyTorch 表达式适合验算，若用于性能对比要单列 kernel 数。记录设备型号、驱动、CANN、torch_npu、Triton 版本、输入 stride 和是否包含布局转换。先跑真实业务形状，再用下表定位拐点。

| 对照实验 | 预期观察 | 下一步验证 |
| --- | --- | --- |
| M 取 1、8、128、4096，H 固定 4096 | 小 M 延迟可能近似不变 | 对比设备时间与同步后的端到端时间，核对实际活跃核 |
| M 固定，H 取 4095、4096、4097 | 4097 可能触发耗时阶跃 | 此例的向量宽度从 4096 跳到 8192，有效比例降至约 50% |
| H 取 128、256，一行一 program | 地址计算与循环控制占比较高 | 每块改为 2、4、8 行，检查总块数是否仍充足 |
| 相同 T、D，slot 分别连续、随机、热点重复 | Gather 时间与命中率一起变化 | 保持索引分布可复现，分别计入和排除排序开销 |

### 2.2 可复制的 RMSNorm 基线

保存为 `vv_rms.py`。约束为连续 BF16、H 非零、无残差、ε 放在平方根内。计算路径为 X[M,H] → FP32 平方和 [M] → 逆均方根 [M] → 乘 γ[H] → BF16 Y[M,H]。使用 [do_bench_npu][bench] 的设备均值，输入和输出提前分配。

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu

@triton.jit
def rms_row(X, W, Y, H: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    ok = j < H
    off = r * H + j
    x = tl.load(X + off, ok, other=0.).to(tl.float32)
    w = tl.load(W + j, ok, other=0.).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / H + 1.e-6)
    tl.store(Y + off, x * inv * w, mask=ok)

torch.manual_seed(7)
for m, h in [(8, 4096), (4096, 4096), (4096, 4097)]:
    x = torch.randn((m, h), device="npu", dtype=torch.bfloat16)
    w = torch.randn((h,), device="npu", dtype=x.dtype)
    y = torch.full_like(x, float("nan"))
    def run():
        rms_row[(m,)](x, w, y, h, triton.next_power_of_2(h))
    run()
    xf = x.float()
    ref = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1.e-6)
    torch.testing.assert_close(y, (ref * w.float()).to(x.dtype),
                               rtol=0.016, atol=0.002)
    ms = do_bench_npu(run, warmup=5, active=30)
    print(m, h, ms, "ms", (4*m*h + 2*h) / (ms*1e6), "GB/s")
```

输出的有效带宽按 X 读一次、Y 写一次、γ 全局只算一次。M=H=4096 时为 64 MiB + 8 KiB。若每行独立加载 γ，逻辑读写量变成 96 MiB，L2 可吸收部分重复读取。两者均不能当作硬件实测 HBM 流量。对 Add 同样计算，两个 BF16 输入加一个输出为每元素 6 B。用同尺寸 Copy 和 Add 作为带宽参照，分别测热缓存和 `clear_l2_cache=True`。

## 3. 调优实验与调试手段

### 3.1 短行合批，长行分段

- **短行**。让行向量变成 [R,B]，行号为 `pid * R + arange(R)`，列号为 `arange(B)`，load 与 store 同时掩护两维，沿 axis=1 归约。γ 以 [1,B] 广播。grid 为 ceil(M/R)。若每核处理时间上升且尾部只剩少数块，减小 R。
- **宽行**。第一遍顺序读每段 X，累加 FP32 平方和，求出整行 inv。第二遍重读 X 并乘 inv 和 γ。每行多读 2H 字节，换来工作集从 O(H) 降到 O(B)。先试 B=1024、2048、4096。H=4097 时也应比较整行补齐和分段两遍，不能仅凭 padding 比例选方案。
- **极少行且很宽**。第一核函数写 FP32 partial[M,S]，每个切片只写自己的槽。第二核函数按行求和并输出 inv[M]，第三个按元素块归一化。若 S 很小，可让每个输出块重复合并 S 个数，省去一次启动。使用同一 stream 串起阶段。并行收益必须覆盖额外读写、同步和启动。
- **Softmax 变体**。块摘要为最大值 m 和以 m 为基准的指数和 l。合并时取 m=max(m₁,m₂)，再算 l=l₁ exp(m₁−m)+l₂ exp(m₂−m)。无效列填负无穷，整块无效时跳过，整行无效时按契约输出，避免负无穷相减。

### 3.2 用存活区间算 UB

按 [950 的内存预算说明][perf]，每 AIV 物理 UB 为 256 KiB，该版本常规非混合配置按 248 KiB 预算，SIMD/SIMT 混合上限按 216 KiB 估算。实际以目标编译配置为准。峰值近似为各阶段中最大的 `Σ(存活元素数 × 类型字节数 × 副本数) + 临时区 + 对齐`。

假设 [R,B] 上同时有 FP32 的 x 和平方临时量、BF16 的 y，另有一份共享 BF16 γ[B]，估算为 `10RB + 2B`。B=4096、R=4 时占 168 KiB，R=8 时为 328 KiB。这张假设表用于筛候选，编译器可能融合平方与归约，也可能额外物化 FP32 权重。遇到溢出先缩 R，再缩 B，检查广播是否展开，最后比较多缓冲开关。

### 3.3 按流水数据决定下一次改动

只保留一个测试 shape，先校验结果，再分别执行以下命令。调试和正式计时分进程，避免把重编译计入耗时。采集时把脚本中的 do_bench_npu 和打印行替换成一次 run() 与 torch.npu.synchronize()，避免嵌套采集。

```bash
python3 vv_rms.py
TRITON_DEBUG=1 TRITON_ALWAYS_COMPILE=1 python3 vv_rms.py
msprof op --kernel-name=rms_row --output=./prof-vv python3 vv_rms.py
```

[上板分析指南][prof]中，OpBasicInfo.csv 的 Block Dim 表示运行时任务切分。auto-blockify 可将多个逻辑 program 折叠到同一核。用 PipeUtilization.csv 对照每个 block 的时间，流水占比可以重叠。

| 观察 | 单变量实验 | 验收条件 |
| --- | --- | --- |
| aiv_scalar_ratio 高 | 把连续轴放内层，移出重复除余，检查地址乘法范围后再收窄索引 | Scalar 时间和总时间一起下降，大偏移无溢出 |
| aiv_mte2_ratio 高且带宽低 | Gather 先取 slot 再搬连续 D，比较短 D 合批和原布局 | 随机 slot 也获益，恢复顺序计入端到端 |
| aiv_vec_ratio 高 | 在 FP32 统计量不变的条件下减少往返 cast，对比默认、max-parallel 与 ub-aware-op 三种 vf_fusion_mode 策略 | 检查中间张量是否减少及精度是否保持 |
| 搬入和计算串行 | 让一个 program 循环独立行块，再比较 multibuffer 开关 | 流水出现交叠且未因 UB 紧张缩小有效块 |
| 最慢核显著慢于中位核 | 按真实 token 数切 MoE 工作，或交错分配长短段 | 比较最慢核和任务总时间，检查重复 slot 的写冲突 |

常规 SIMD 路径下，`num_warps` 不决定分核数。`num_stages=1` 会关闭自动多缓冲，做 A/B 时不要同时固定为 1。直接 launch 和自动调优的默认策略可能不同，应记录实际生效的 [编译选项][opts]。检查 [调试导出][debug] 的 TTIR 和 TTAdapter，先找多余的索引、广播和转换，再从设备流水确认成本。

### 3.4 人工复核记录

用全零行、常数行、正负混合、大幅值和尾行尾列重跑。示例容差只用于冒烟检查。逐行记录最大绝对误差、相对误差和非有限数个数。偏移可能超过有符号 32 位时，在乘法前提升索引类型。保留失败配置，不要只保存最快配置。

| shape / stride / dtype | 版本与 R、B | UB 或编译错误 | 设备均值 µs / 有效 GB/s | 最慢核 / 中位核 | 最大误差 |
| --- | --- | --- | --- | --- | --- |
| 4096×4097 连续 BF16 | 整行 1、8192 | 待测 | 待测 | 待测 | 待测 |
| 同上 | 两遍 1、2048 | 待测 | 待测 | 待测 | 待测 |

## 4. 高性能实现参考

| 源码 | 建议追踪的优化点 |
| --- | --- |
| [Softmax 的行循环][soft] | 从 row_start 和 row_step 出发，检查多行分配、尾列填充及归约轴 |
| [LayerNorm 的三段循环][ln] | 对比均值、方差、写回三次读 X 的成本，注意减均值之后再次屏蔽尾部 |
| [Ascend Gather 2D][gather] 与 [MoE Gather/Scatter](https://github.com/Ascend/triton-ascend-ops/blob/main/tutorial/best_practice/004-gather_scatter.py) | 分别看规则二维搬运和按路由索引重排，确认写回是否唯一 |
| [Mojo OpSet](https://xpu-forces.github.io/mojo_opset/) | 从 RMSNorm 的 triton 实现入口核实 target 和实际 dispatch。先确认本机命中 NPU 实现，再列作对照 |

参考实现用于挑选实验，未按 950 实测值排名。还可按 [CANNBot Skills](https://gitcode.com/cann/cannbot-skills) 的算子开发流程，分别保存输入契约、精度用例、profiling 结果及改动记录。

[perf]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/programming_guide/performance.md
[opts]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/environment_variable_and_compiler_options_reference.md
[soft]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/tutorials/02-fused-softmax.py#L53-L78
[ln]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/tutorials/05-layer-norm.py#L32-L80
[gather]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/third_party/ascend/tutorials/10-gather-2d-simd.py
[bench]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/debug_guide/do_bench_npu_guide.md
[debug]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/debug_guide/debugging.md
[prof]: https://github.com/triton-lang/triton-ascend/blob/a5dffc25a21ea2b83a2560811c68be5effa59ae1/docs/zh/debug_guide/profiling.md
