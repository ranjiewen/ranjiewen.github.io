---
title: Ascend C 编程入门：从向量加法到算子开发
sidebar:
  label: Ascend C 编程入门
  order: 1
---

2026-12-27 · Ascend C · CANN

学过 C++ 的话，可以从一行熟悉的循环开始。目标是把两个长度为 4096 的 FP16 数组逐元素相加。

```cpp
for (int i = 0; i < 4096; ++i) {
    z[i] = x[i] + y[i];
}
```

换成 Ascend C 的 SIMD C++ 写法，先把一段数据从全局内存搬到核内，再用一条 `Add` 调用描述整段加法，最后把结果搬回去。读代码时始终追踪三个问题：**哪个核在执行？数据放在哪里？一次操作多少个元素？**

按[官方学习路径][path]，本文从 SIMD C++ 向量编程入手。**第 1～4 章**用同一个向量加法练习语法、核内流水和分块。**第 5～6 章**再切换到官方工程，学习算子打包、验证和框架接入。

## 1. 理解 Ascend C 执行模型

### 1.1 区分 Host 和 Kernel

CPU 上运行的 Host 代码负责准备输入、申请设备内存和启动任务。NPU 上运行的 Kernel 处理分给自己的数据。先把下面两行放在一起看，它们分别是设备入口声明和主机端调用示意。

```cpp
// Device：函数体见第 2 章
extern "C" __global__ __aicore__ void add_demo(GM_ADDR x, GM_ADDR y, GM_ADDR z);

// Host：三个地址指向设备内存，stream 已创建
add_demo<<<4, nullptr, stream>>>(xDevice, yDevice, zDevice);
```

| 语法 | 怎么读 |
| --- | --- |
| `extern "C"` | 使用 C 链接约定，避免 C++ 名字改编 |
| `__global__` | 标记可由主机发起调用的核函数入口 |
| `__aicore__` | 函数在 AI Core 侧执行，核函数内部的辅助函数也可以这样标记 |
| `GM_ADDR` | 设备全局内存地址。还需要告诉编译器如何解释其中的元素 |
| `__gm__ half*` | 指向 GM 的 FP16 指针，加 1 前进一个 half，即 2 字节 |
| `<<<4, nullptr, stream>>>` | 本例启动 4 个逻辑块，第二项留空，任务提交到指定流 |
| `AscendC::GetBlockIdx()` | 当前逻辑块的编号，本例取 0、1、2、3 |

这里没有给每个元素写一个线程号。每个逻辑块处理 1024 个数，再用 4 轮循环，每轮处理 256 个数。一次向量 API 调用可以由硬件分多次完成。

### 1.2 绑定张量并区分长度单位

```cpp
AscendC::GlobalTensor<half> xGm;
xGm.SetGlobalBuffer((__gm__ half*)x + 1024, 1024);
```

这里的 `<half>` 是 C++ 模板实参，指定元素类型。第一行声明一个访问 GM 的视图，第二行让它从原数组第 1024 个下标开始，覆盖 1024 个元素。**绑定地址不会搬运数据。** 此时 `xGm[256]` 可作为从原数组下标 1280 开始的子视图传给搬运接口。

| 写法 | 对象或长度 |
| --- | --- |
| `GlobalTensor<half>` | 指向 GM 里的数据 |
| `LocalTensor<half>` | 本例中指向核内 UB 的一段缓冲区 |
| `pipe.InitBuffer(q, 1, 256 * sizeof(half))` | 为队列分配 1 个槽，每槽 **512 字节** |
| `DataCopy(local, gm, 256)` | 这一重载搬入 **256 个元素** |
| `Add(out, a, b, 256)` | 前 256 个元素逐项相加，结果写入第一个参数 |

最容易混淆的是最后三行。把 512 字节误当成 512 个 half 传给 DataCopy，会读写两倍的数据。

## 2. 编写向量加法核函数

### 2.1 实现搬入、计算和写回

固定输入输出各 4096 个 half，地址满足搬运对齐，启动块数固定为 4。先用单缓冲，不处理任意长度。以下是设备侧教学代码，主机分配、启动和回读沿用第 3 章的官方直调工程。

```cpp
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void add_demo(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    constexpr uint32_t perBlock = 1024;
    constexpr uint32_t tile = 256;
    const uint32_t base = GetBlockIdx() * perBlock;

    GlobalTensor<half> xGm, yGm, zGm;
    xGm.SetGlobalBuffer((__gm__ half*)x + base, perBlock);
    yGm.SetGlobalBuffer((__gm__ half*)y + base, perBlock);
    zGm.SetGlobalBuffer((__gm__ half*)z + base, perBlock);

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> qx, qy;
    TQue<QuePosition::VECOUT, 1> qz;
    pipe.InitBuffer(qx, 1, tile * sizeof(half));
    pipe.InitBuffer(qy, 1, tile * sizeof(half));
    pipe.InitBuffer(qz, 1, tile * sizeof(half));

    for (uint32_t off = 0; off < perBlock; off += tile) {
        // CopyIn：取得空槽，搬入后交给计算阶段
        auto a = qx.AllocTensor<half>();
        auto b = qy.AllocTensor<half>();
        DataCopy(a, xGm[off], tile);
        DataCopy(b, yGm[off], tile);
        qx.EnQue(a);
        qy.EnQue(b);

        // Compute：取得就绪输入，生成输出
        auto lhs = qx.DeQue<half>();
        auto rhs = qy.DeQue<half>();
        auto out = qz.AllocTensor<half>();
        Add(out, lhs, rhs, tile);
        qz.EnQue(out);
        qx.FreeTensor(lhs);
        qy.FreeTensor(rhs);

        // CopyOut：先写回，再归还输出槽
        auto ready = qz.DeQue<half>();
        DataCopy(zGm[off], ready, tile);
        qz.FreeTensor(ready);
    }
}
```

### 2.2 跟踪队列与缓冲区的生命周期

`TPipe` 管理缓冲和同步资源，`TQue` 在阶段之间传递局部张量。下表省略尾块分支，用来检查每个缓冲区由谁申请、谁释放。

| 阶段 | 对输入和输出的操作 |
| --- | --- |
| CopyIn | 两个输入队列分别 AllocTensor，从 GM 搬入后各自 EnQue |
| Compute | 从输入队列 DeQue，申请输出，执行 AscendC::Add，将输出 EnQue，释放两个输入 |
| CopyOut | 从输出队列 DeQue，写回 GM，随后 FreeTensor |

`auto` 让 C++ 从返回值推导类型，`a` 和 `lhs` 都是局部张量句柄。这里 `AllocTensor` 从已有缓冲池取槽，`EnQue` 将它交给队列，`DeQue` 取出可供下一阶段使用的张量。单槽情况下两者指向同一段 UB。进出队列建立阶段间的依赖，数据从 GM 到 UB 的传输发生在 `DataCopy`。调用 `FreeTensor` 后，旧句柄不能再拿来读写。

### 2.3 手算一次读写偏移

取 `GetBlockIdx() == 2`，第三轮循环的 `off == 512`。绑定 GM 时已加了 2048，因此这次读写原数组的下标为 2560～2815。若写成 `xGm[base + off]`，会重复加上核偏移。若忘了 `off`，每轮都会覆盖同一段。

## 3. 在 asc-devkit 中运行和调试

### 3.1 准备核函数直调工程

从 [cann/asc-devkit][devkit] 的 [SIMD C++ 直调入门目录][intro] 开始。先在配套版本中挑一个向量加法工程，按其 README 原样运行。这个阶段只需关注 Kernel 直调，可以暂时跳过算子包、ACLNN 和 PyTorch。

```bash
git clone https://gitcode.com/cann/asc-devkit.git
cd asc-devkit
# 以下为 master 的目录结构，使用发布标签时按该版本 README 查找
cd examples/01_simd_cpp_api/00_introduction
cat README.md
git grep -n -E '<<<|GetBlockIdx|::Add\(' -- '*.asc' '*.cpp' '*.h' | head -30
```

在样例副本中保留初始化、内存分配、拷贝和清理代码。替换计算部分时，同步修改入口名、实参数量、启动块数及校验逻辑。三个设备数组各需 8192 字节。提交后等待流完成，再把结果读回 Host。

### 3.2 验证结果并修改计算逻辑

1. **验证下标**。设 `x[i] = i % 97`，`y[i] = i / 1024`（整数除法）。逐项比较，特别检查下标 255、256、1023 和 1024。预期值依次为 61、62、53 和 55。
2. **换一条计算指令**。把 `Add` 换成 `Mul`，同步修改主机参考。输入输出的搬运方向和队列生命周期保持不变。
3. **改变块长**。把 tile 从 256 改为 128。每核循环从 4 次增加到 8 次，三个槽合计从 1536 字节降到 768 字节，结果应一致。

遇到陌生调用，先查 [基础 API 样例][basic] 中的参数和支持范围。若结果异常，用[调试工具样例][debug]查看指定块的编号、偏移和局部数据。可以先只观察编号为 2 的逻辑块的第 3 轮，对照上面的手算结果。

## 4. 将固定长度扩展到任意长度

### 4.1 分配核间任务并处理尾块

将输入从 4096 个元素增加到 4101 个，原来的核函数会漏掉最后 5 个。先在 Host 上计算每个核负责的左闭右开区间，再让 Kernel 按区间处理。下面用 Python 演示分配算法。设长度为 L，可用核数为 P，先处理 L 为零的情况。每块最多 B 个元素，P 和 B 均为正。

```python
def split_tiles(length, cores, block):
    tiles = (length + block - 1) // block
    active = min(tiles, cores)
    if not active:
        return []
    q, r = divmod(tiles, active)
    ranges = []
    for i in range(active):
        first = i * q + min(i, r)
        count = q + (i < r)
        ranges.append((first * block, min((first + count) * block, length)))
    return ranges

assert split_tiles(4096, 4, 256) == [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)]
assert split_tiles(4101, 3, 1024) == [(0, 2048), (2048, 4096), (4096, 4101)]
```

按整块分配后，只有最后一个核需要处理不足一块的数据。第二个用例改用 3 个核，每块 1024 个元素，末核只有 5 个 FP16，即 10 字节。若所选 DataCopy 重载要求 32 字节对齐，直接向上取整会越界。应核对目标芯片支持的 DataCopyPad 重载及方向，搬入时按有效字节读并在 UB 内补齐，写回时只写有效字节。归约还需要选择正确的填充值，例如求和补零，最大值不能对全负输入补零。

### 4.2 根据 UB 容量选择块长

第 2 章的单缓冲每核占用 1536 字节。如果保持块长为 256，只把三个队列的槽数各增加到两个，数据区就需要 3072 字节。

若两路输入和一路输出均为 FP16，每路分配两个缓冲槽，B 为 4096，数据区占用为 `3 × 2 × 4096 × 2 = 49152` 字节，即 48 KiB。还需为临时张量和对齐留空间。分配槽数和队列模板深度应分别核对。比较单缓冲和双缓冲时先保持块长不变，见[双缓冲的收益边界](/kernel-optimization/ascend-c/double/)。

## 5. 在 ops-math 中开发和验证算子

能解释每次搬运的起点、长度和缓冲区生命周期后，再从 [CANN 组织仓库列表][repos] 选择工程。下文的 AddExample 是另一个独立样例，演示如何把核函数封装为算子包，不能把上面的三参数入口直接替换进它的注册工程。

### 5.1 选择仓库和配套版本

| 任务 | GitCode 官方仓库 | 先读什么 |
| --- | --- | --- |
| 实现逐元素、数学或转换算子 | [cann/ops-math](https://gitcode.com/cann/ops-math) | [AddExample 源码](https://gitcode.com/cann/ops-math/tree/master/examples/add_example) 和 [QuickStart][quick] |
| 开发神经网络算子 | [cann/ops-nn](https://gitcode.com/cann/ops-nn) | 同类算子的 README、Host 分块和 Kernel 特化 |
| 开发注意力等 Transformer 算子 | [cann/ops-transformer](https://gitcode.com/cann/ops-transformer) | 目标算子的布局、支持矩阵与调用样例 |
| 把 CANN 接口接到框架 | [Ascend/op-plugin][plugin] | 接口配置、适配实现与 test 用例 |
| 编译并验证 torch_npu | [Ascend/pytorch][torch] | 版本配套表、子模块和源码安装指南 |

下文命令依据 [ops-math 快速入门][quick]，仅用于该仓的 AddExample。先查机器上的 CANN 版本，选择仓库 README 中配套的标签。其他仓库、历史分支和不同芯片的参数可能不同，切换后先读对应版本的文档。

### 5.2 编译并运行 AddExample

在已安装驱动和配套 CANN 开发环境的机器上执行。环境脚本路径按实际安装位置调整。以下以 Ascend 950 为例，Atlas A2 和 A3 在该指南中分别使用 `ascend910b` 和 `ascend910_93`。

```bash
source /usr/local/Ascend/cann/set_env.sh
npu-smi info
git clone https://gitcode.com/cann/ops-math.git
cd ops-math
git tag --list
# 先将 CANN_TAG 设为与本机 CANN 配套的仓库标签
git switch --detach "${CANN_TAG:?请先指定配套标签}"
git switch -c dev/add-example
git rev-parse HEAD
soc_version=ascend950
bash build.sh --pkg --soc=${soc_version} --ops=add_example -j16
ls -lh build_out/*.run
```

确认本次生成的是默认 vendor 为 `custom` 的包。在同一终端安装并启动样例。若已有同名自定义包，先确认安装位置和覆盖范围，建议在独立开发环境中操作。

```bash
./build_out/cann-ops-math-custom_linux-$(uname -m).run
bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}
```

这里 `eager` 选择单算子调用，`cust` 选择自定义包。检查样例打印的两个输入和结果。只看第一个元素可以确认调用路径，验收还需要逐元素比较。

前面的直调练习验证了乘法逻辑。这里可以用相同方法检查新算子包是否生效。在`examples/add_example/examples/test_aclnn_add_example.cpp` 中把首对输入设为 2 和 3，确认结果为 5。临时将 `examples/add_example/op_kernel/add_example.h` 中的 Add 改为 Mul，重新构建、安装并运行，结果应变成 6。如果仍为 5，检查安装包时间、vendor 和实际加载的库。实验结束后恢复 Add，重新构建安装并确认结果回到 5。

### 5.3 从 ACLNN 调用追踪到 Kernel

在仓库根目录执行以下命令，先找当前版本的真实文件和符号，再跟踪参数如何传递。

```bash
git ls-files examples/add_example
git grep -nE 'GetWorkspaceSize|aclrtSynchronizeStream' -- examples/add_example
git grep -nE 'SetBlockDim|TilingKey|GET_TILING|GetBlockIdx' -- examples/add_example
```

- **调用端**创建输入输出张量和流。典型 ACLNN 两段式接口先查询 workspace 字节数并取得 executor，再按需分配空间、提交执行。等流完成后读回结果，最后释放资源。
- **Host 侧**检查 shape、dtype、格式和属性，推导输出，依据设备资源选择使用的核数、每核范围、块长和尾块长度。若有多条实现路径，还要保证 TilingKey 与设备分支一致。
- **Kernel 入口**读取分块参数，用核索引定位本核负责的 GM 区间。检查 Host 和 Kernel 对长度的约定，尤其要区分元素数和字节数。
- **核内计算**按块搬入、计算、写回。可先阅读[官方 Ascend C 算子开发指南][manual]中的流水编程模型，再对照样例实现。

### 5.4 验证边界并分析性能

先覆盖长度 0、1、B−1、B、B+1，再测 P×B 前后各一个元素。用随下标变化的输入暴露偏移错误，避免两个输入都用常量。调试时可在输出前后留保护区并检查哨兵。开启双缓冲后，若只有长输入偶发出错，重点检查第三块首次复用缓冲槽时的依赖。

在 ops-math 根目录运行过官方样例后，可以按 [QuickStart][quick] 对生成的程序采样。

```bash
(cd build && msprof op ./test_aclnn_add_example)
```

固定形状、类型与芯片，预热后比较设备耗时。对连续 FP16 Add，逻辑流量是每元素 6 字节，表观带宽为 `6 × L / 设备秒数`。小输入先看启动开销，大输入再比较核数、块长和搬运重叠。记录 CANN 版本、仓库提交、实际输入和测量口径，分开报告端到端与设备耗时。

### 5.5 练习开发带标量参数的算子

以逐元素 `y = x * scale + bias` 为练习，先限定 x 为连续 FP16，scale 和 bias 为标量。把每个设计决定落实到一个可检查的交付件。

| 位置 | 修改内容 | 验证重点 |
| --- | --- | --- |
| 算子定义与推导 | 声明两个标量属性和输出类型、形状 | 属性顺序、默认值、非法输入 |
| Host Tiling | 传递标量、块长、核数、尾块信息 | 空输入和大尺寸下的整数范围 |
| Kernel | 一路输入，先乘标量再加标量 | 两次运算的中间舍入是否符合接口约定 |
| 样例与测试 | 更新接口调用和独立参考实现 | 负数、零、非整数标量和非对齐尾块 |

如果约定先升到 FP32 运算再转回 FP16，就要把转换和中间缓冲计入 UB。若约定每一步按 FP16 舍入，参考实现也应在乘法后显式舍入。新增正式算子还需按目标仓库规范配置构建、注册及 API，沿用 AddExample 名称只适合本地实验。

## 6. 接入 TorchNPU 并提交贡献

### 6.1 适配 OpPlugin 并验证框架调用

仅需 C++ 调用时可停在 ACLNN 验证阶段。需要 PyTorch 接口时，先查 [OpPlugin 的配置指南][config]，判断是为已有 PyTorch 算子补后端，还是新增 TorchNPU 自定义接口。自定义包安装成功不会自动生成 Python API。

按 [TorchNPU 源码构建说明][source]选择配套分支并拉取子模块。下例从主仓进入，保留主仓记录的 OpPlugin 提交。

```bash
git clone --branch "${TORCH_NPU_REF:?请指定配套分支或标签}" --recursive https://gitcode.com/Ascend/pytorch.git
cd pytorch
git submodule status third_party/op-plugin
cd third_party/op-plugin
git grep -n 'aclnnAdd' -- op_plugin | head
```

1. 找到相近接口，核对 YAML 配置中的版本范围、参数、返回值和绑定方式。检查目标版本是否已经生成适配代码。
2. 在适配层处理设备、类型、输出分配与 CANN 调用。核对目标 ACLNN 符号及其依赖库是否对运行环境可见。已有算子还要验证原有广播、类型提升和原地语义。
3. 在 OpPlugin 的 `test/` 补用例。回到 TorchNPU 根目录，按对应版本说明构建并安装 wheel。也可按 [OpPlugin 独立构建说明][install] 从插件仓构建，产物仍是 torch_npu。
4. 在新 Python 进程中确认加载位置，再用目标公开接口和 CPU 参考逐元素比较。若结果与 ACLNN 样例不同，优先核对框架传入的实际 shape、stride、dtype 及分发路径。

```python
import torch
import torch_npu

print(torch.__version__, torch_npu.__file__)
print(torch.npu.is_available())
```

### 6.2 按仓库提交改动

按 [ops-math 贡献指南][contrib] 签署 CLA，新算子先沟通需求，获接纳后按 SIG 指定的 `experimental/<分类>` 目录提交。OpPlugin 的配置、适配代码和测试在插件仓提 PR，遵循 [TorchNPU 贡献约定][pr]。跨仓改动应相互链接，并注明依赖的接口版本、验证设备和未覆盖范围。

[path]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/getting_started/ascend_c_overview_and_learning_path.md
[repos]: https://gitcode.com/org/cann/repos
[devkit]: https://gitcode.com/cann/asc-devkit
[intro]: https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/00_introduction
[basic]: https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api
[debug]: https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/01_utilities
[quick]: https://gitcode.com/cann/ops-math/blob/master/docs/QUICKSTART.md
[manual]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%209.0.0-beta2%20Ascend%20C%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97%2001.pdf#page=41
[plugin]: https://gitcode.com/Ascend/op-plugin
[torch]: https://gitcode.com/Ascend/pytorch
[config]: https://gitcode.com/Ascend/op-plugin/blob/master/op_plugin/config/README_en.md
[source]: https://gitcode.com/Ascend/pytorch/blob/master/docs/en/installation_guide/building_from_source.md
[install]: https://gitcode.com/Ascend/op-plugin/blob/master/docs/en/install.md
[contrib]: https://gitcode.com/cann/ops-math/blob/master/CONTRIBUTING.md
[pr]: https://gitcode.com/Ascend/pytorch/blob/master/CONTRIBUTING.en.md
