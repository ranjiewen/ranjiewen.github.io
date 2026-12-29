---
title: CCE 算子开发指南：从单核验证到接入 sgl-kernel-npu
sidebar:
  label: CCE 算子开发指南
  order: 1
---

2026-12-28 更新 · CCE · Ascend NPU

在 [sgl-kernel-npu 的 cce-operator skill][skill] 中，CCE 后端用 Intrinsic 直接编写设备侧 `.cce`，Host 通过 ACL Runtime 在调用方当前 NPU 流上提交任务。本文用一个简化的 RMSNorm 说明如何从数学定义推导分核、搬运和验证方案。

配套参考：[《昇腾 CCE 高性能通用算子研发脚手架》完整交互版][guide]。其中的 `core/`、`tools/` 和 Gate 0～3 属于这套脚手架。接入 sgl-kernel-npu 时，目录、注册和测试遵循目标仓库的约定。

## 1. 先写清楚算子契约

假设输入 `x` 是连续的 BF16 矩阵，形状为 `[M, N]`，权重 `w` 是长度为 N 的连续 BF16 向量。约定 M、N 均为正，epsilon 为正，按行归约，输出为新的 BF16 张量。先只支持这个范围，Host 在启动前检查设备、形状、类型和连续性。

下面的 PyTorch 实现可作为独立的数值参考。平方、求均值和缩放都使用 FP32，最后只做一次 BF16 转换。

```python
import torch

def rmsnorm_ref(x, w, eps=1e-6):
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * w.float()).to(x.dtype)
```

先查已有公开接口的公式和舍入位置。若已有接口要求先将归一化结果转回 BF16 再乘权重，就要同步调整参考实现和设备代码。性能基线另选同语义的现有实现，避免把参考代码的中间张量开销计为优化收益。

## 2. 从一行数据推导分核与空间预算

先让一个核完成一行，建立正确性基线。扩展到 P 个核时，核 p 依次处理行 `p, p + P, p + 2P, ...`，直到行号达到 M。每行只有一个写入者，无需跨核合并平方和。M 小于 P 时会有空闲核，可进一步参考[沿 N 分核的取舍](/kernel-optimization/cce/rms/)。

以 N = 4096 为例，假设以下缓冲同时驻留在 UB 中。

| 缓冲 | 元素类型 | 占用 |
| --- | --- | ---: |
| 输入行 x | BF16 | 8 KiB |
| 权重 w | BF16 | 8 KiB |
| 转换后的输入 | FP32 | 16 KiB |
| 平方结果 | FP32 | 16 KiB |
| 输出行 | BF16 | 8 KiB |

五项合计 56 KiB。若只给输入行和输出行各增加一个缓冲槽，合计变成 72 KiB。还需另计归约临时空间、权重转换、对齐填充和其他活跃变量。对照目标设备可用 UB 后再决定块长。

整行放不下时，可以沿 N 分块做两遍。第一遍累加所有有效元素的平方和，除以真实的 N，得到整行缩放系数。第二遍重读输入，乘系数和对应权重后写回。若每块单独算均值，结果就变成了分块归一化。

## 3. 写设备端之前核对指令与同步

在目标 CANN 版本中查清 Intrinsic 的参数类型、地址空间、搬运长度单位、步长和对齐要求。头文件若只有 `(...)`，继续查同版本调用点和编译器说明，按[签名核对方法][verify]做最小编译验证。不要把字节数直接当成指令的重复次数。

### 3.1 SIMD BuiltIn 关键字从哪里来

读一段 `.cce` 时，先区分语言扩展、SDK 宏和指令接口。CANN 的[《SIMD BuiltIn 关键字》][simd-builtins]把它们按用途整理，其中有些名字由编译器识别，有些来自随工具链或开发套件提供的头文件。查找时使用 `builtin` 和 `intrinsic` 两个拼写。

| 代码里的名字 | 含义 | 去哪里核对 |
| --- | --- | --- |
| `__NPU_ARCH__` | 设备侧预处理宏。Ascend 950PR / 950DT 对应 `3510`，Atlas A2 / A3 对应 `2201` | [官方架构映射][simd-builtins]和目标编译命令的宏输出 |
| `__global__`、`__aicore__`、`__mix__(1, 2)` | 标记核入口、AI Core 执行空间及混合核组合 | 官方文档的函数执行空间限定符，以及毕昇资源头和预处理结果 |
| `__simd_vf__`、`__simd_callee__` | 标记 SIMD Vector Function 及其被调函数 | 官方文档的函数标记宏，结合当前目标的调用约束 |
| `__gm__`、`__ubuf__` | 区分全局内存和 UB 地址空间，影响指针类型与重载选择 | 官方文档的地址空间限定符，资源目录中的 `__clang_cce_defines.h`、`__clang_cce_types.h` |
| `block_idx`、`block_num` | 设备侧内置变量，分别表示组合索引和任务配置的核数 | 官方文档的内置变量，工具链中的 `__clang_cce_aicore_builtin_vars.h` |
| `ASCEND_IS_AIV`、`ASCEND_IS_AIC` | Ascend C 用于区分核类型的条件宏 | [asc-devkit 的 sys_macros_impl.h][sys-macros]，C API 的 `ASC_IS_AIV` 等别名见 [macro.h][c-macros] |

例如 `__mix__(1, 2)` 的一个组合中有一个 AIC 和两个 AIV。两个 AIV 共享同一个 `block_idx`。若按 AIV 分配不同的 RMSNorm 行，还要区分组内子核。Ascend C 提供 `GetSubBlockIdx()`，C API 提供 `asc_get_sub_block_id()`。原生 CCE 工程应查目标工具链的对应入口，不能假定 `sub_block_idx` 是自动注入的变量。

### 3.2 Intrinsic 指令从哪个头文件来

看到 `vadd`、`vlds`、`copy_gm_to_ubuf` 等名字，可以先查**当前毕昇编译器的资源目录**。CCE 编译模式通常会自动引入运行时头，因此算子没有显式包含某个 `intrinsic.h` 也能使用这些接口。不同版本可能拆分为多份文件，实际包含链以设备编译的 `-H` 输出为准。

| 要找的内容 | 常见资源头文件，均相对 `bisheng -print-resource-dir` 下的 `include/` |
| --- | --- |
| 自动引入的入口和包含关系 | `__clang_cce_runtime_wrapper.h`、`__clang_cce_runtime.h` |
| Scalar、Cube 的内建接口和枚举 | `__clang_cce_aicore_intrinsics.h`、`cce_aicore_intrinsics.h` |
| 搬运函数的重载、参数换算和配置字段打包 | `__clang_cce_aicore_functions.h` |
| 向量寄存器、谓词类型和 SIMD 运算重载 | `__clang_cce_vector_types.h`、`__clang_cce_vector_intrinsics.h` |

**以 FP32 向量加法为例。** 在 [asc-devkit 的寄存器 API 实现][reg-add]中，`asc_add` 的一个重载最终调用 `vadd(dst, src0, src1, mask, MODE_ZEROING)`。原生 CCE 可以直接从 `vadd` 这一层读起。下面按一份毕昇向量头快照展示查找过程。

~~~text
Ascend C API  asc_add(...)              原生 CCE 直接调用
                    └──────────┬───────────────┘
                               ↓
                    vadd(dst, a, b, mask, mode)
                               ↓
__clang_cce_vector_intrinsics.h 的宏实例
                    __VF_MERGING_BINARY_OP(vadd, f32, f32, v64)
                               ↓
                    依据目标、类型和 mask 模式选择内建函数
                    例如 __builtin_cce_vadd_v64f32_x
                               ↓
                    毕昇后端生成目标代码
~~~

头文件用 `##` 拼接函数名，`v64` 和 `f32` 在这个实例中对应 64 个 FP32 元素。只搜 `void vadd(` 或完整 builtin 名可能没有结果，应同时搜 `vadd,` 和生成它的宏。`__builtin_cce_*` 由编译器识别，普通 C++ 代码里未必有同名函数体。不同掩码模式对未激活元素的处理可能不同，直接改写为示例中的 `_x` 会丢掉封装层的选择逻辑。要确认最终生成的机器指令，还需检查目标文件的反汇编。

### 3.3 在目标 CANN 环境复查

先加载实际构建使用的 CANN 环境。以下命令从当前 `PATH` 中的毕昇定位头文件，避免把版本号或安装目录写死。

~~~bash
command -v bisheng
bisheng --version
inc="$(bisheng -print-resource-dir)/include"
printf 'CCE headers: %s\n' "$inc"
find -L "$inc" -name '*cce*intrinsic*.h'

# 向量加法：从宏实例查到生成重载的宏体
grep -nE '__VF_MERGING_BINARY_OP\(vadd,|#define __VF_MERGING_BINARY_OP|__builtin_cce_##OP_NAME' \
  "$inc/__clang_cce_vector_intrinsics.h"

# GM → UB：按目标条件检查重载、单位换算及底层调用
grep -n 'copy_gm_to_ubuf' "$inc/__clang_cce_aicore_functions.h"
~~~

若项目里确实写了 `#include "intrinsic.h"`，需要先确认它解析到项目封装还是 SDK 文件。下面以 3510 为例，在算子构建目录执行，替换源文件路径，并保留原构建的 `-I`、`-D` 等参数。

~~~bash
src=./minimal.cce
tmp="$(mktemp -d)"
bisheng --npu-arch=dav-3510 --aicore-only -E -H "$src" \
  > "$tmp/kernel.ii" 2> "$tmp/includes.log"
grep -Ei 'intrinsic|__clang_cce_' "$tmp/includes.log"
grep -n -m 3 '__builtin_cce_vadd_v64f32' "$tmp/kernel.ii"

bisheng --npu-arch=dav-3510 --aicore-only -E -dM "$src" \
  | grep -E '__NPU_ARCH__|ASCEND_IS_AI[CV]|__simd_vf__'
bisheng --npu-arch=dav-3510 --aicore-only -O2 -c "$src" -o "$tmp/kernel.o"
~~~

`-dM` 只能列出宏，内置变量和编译器直接识别的限定符可能不会出现。`-E` 结果中也可能包含从未调用的重载。编译成功后仍要用带尾块、非默认步长的输入验证搬运和计算。若只在编辑器里找到了 [clangd-ascend 的声明桩][cce-stubs]，可用它定位拼写，实参和目标支持范围要回到 SDK 核对。

### 3.4 单缓冲与双缓冲的同步顺序

下面是单缓冲的依赖顺序，省略了随芯片变化的指令名和事件编号。

```text
GM → UB     搬入输入和权重
等待         Vector 读取前，确认搬入完成
Vector      FP32 平方归约，计算整行系数，缩放并转换输出
等待         写回引擎读取输出前，确认计算完成
UB → GM     只写回当前行的有效范围
等待         下一次覆盖输出槽前，确认写回已读完该槽
```

改成双缓冲时，按槽位分别跟踪依赖。输入槽要等最后一次 Vector 读取结束才能覆写，输出槽要等写回完成才能复用。用三块以上的输入测试，第三块会首次复用第一个槽，容易暴露漏等事件的问题。

配图可查[四层架构][arch]、[原语工具箱][tools]和[底层硬件机制][hardware]。

## 4. 接入 sgl-kernel-npu

1. 在 `csrc/cce/<op>/` 声明算子和所需编译变体，按[仓库接入说明][integration]加入统一构建。设备代码直接使用 CCE Intrinsic，避免引入 Ascend C 的 `kernel_operator.h`。
2. 在 `op_host/` 校验参数、选择变体、计算启动核数并取得当前流。正常调用保持异步，避免在 Host 包装层强制全设备同步。
3. 在公开 Python 接口注册 `cce` 和实际支持的架构。优先复用已有同语义接口。通过公开入口指定 `impl="cce"` 运行测试，覆盖注册、分发和设备执行。
4. 按[构建说明][build]重新构建安装，核对测试加载的是本次产物。补齐中英文 API 文档，说明默认后端、形状限制、精度和状态修改。

若想对照另一套工程的组织方式，可查看脚手架中的[融合算子开发实例][starter]。实例中的卡数和分块参数只适用于对应场景。

## 5. 从失败形态定位问题

使用仓库的 `generate_data → check_accuracy → check_performance` 流程。设 B 是列方向块长，P 是启动核数。

| 测试输入 | 预期与排查方向 |
| --- | --- |
| 全零输入，有限权重 | 输出全零。出现 NaN 时先检查 epsilon 的位置和计算精度 |
| 每行不同，权重随列变化 | 与参考结果逐行比较，检查行偏移和权重索引 |
| N 取 B−1、B、B+1 | 检查尾块无效元素是否按零参与平方和，分母是否仍为 N |
| M 取 P−1、P、P+1 | 检查空闲核、末行漏写和循环步长 |
| 连续运行多轮，交替使用不同输入 | 若偶发错误只在双缓冲出现，检查槽位复用和事件配对 |

调试版可在输出前后放置哨兵，执行后检查是否被改写。对不支持的非连续输入，验证公开接口按约定拒绝或回退。精度阈值遵循[仓库测试规范][tests]，同时记录最大误差的位置，便于复现。

测速时固定芯片、软件版本、形状与数据类型，复用公共计时工具。依次比较单缓冲、双缓冲和不同块长，每轮只改变一个因素。若双缓冲没有收益，先在 profiler 时间线上检查搬运与计算是否重叠，再核对额外缓冲是否迫使块长缩小。提交时附上测试环境、基线、测量结果及未验证范围。

## 参考资料

- [CANN asc-devkit · SIMD BuiltIn 关键字][simd-builtins]，本文对照仓库版本 `00cf0c4d27`。
- [毕昇 CCE 资源头文件导航][sdk-map]和[Intrinsic 调用核对方法][verify]，用于定位目标 SDK 和复查重载。
- [sgl-project/sgl-kernel-npu · cce-operator][skill]，含[开发规则][rules]和[性能验证方法][perf]。
- [昇腾 CCE 高性能通用算子研发脚手架][guide]，原文件 `CCE_Universal_Operator_Scaffold_and_Dev_Guide.html`。可直接查看[融合算子蓝图][blueprints]和[常见问题][faq]。

[guide]: /kernel-optimization/cce/CCE_Universal_Operator_Scaffold_and_Dev_Guide.html
[arch]: /kernel-optimization/cce/CCE_Universal_Operator_Scaffold_and_Dev_Guide.html#fig1-arch
[tools]: /kernel-optimization/cce/CCE_Universal_Operator_Scaffold_and_Dev_Guide.html#toolbox-ref
[hardware]: /kernel-optimization/cce/CCE_Universal_Operator_Scaffold_and_Dev_Guide.html#fig3-concepts
[starter]: /kernel-optimization/cce/CCE_Universal_Operator_Scaffold_and_Dev_Guide.html#fig2-workbench
[blueprints]: /kernel-optimization/cce/CCE_Universal_Operator_Scaffold_and_Dev_Guide.html#fig4-blueprints
[faq]: /kernel-optimization/cce/CCE_Universal_Operator_Scaffold_and_Dev_Guide.html#qa-archive
[skill]: https://github.com/sgl-project/sgl-kernel-npu/tree/main/.opencode/skills/cce-operator/
[build]: https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/build_zh.md
[tests]: https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/README.md
[rules]: https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/cce-operator/DEVELOPMENT_RULES.md
[perf]: https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/cce-operator/references/performance-validation.md
[integration]: https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/cce-operator/references/repository-integration.md
[verify]: https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/cce-operator/references/intrinsic-verification.md
[simd-builtins]: https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/programming_guide/language_extension/simd_builtin_keywords.md#simd-builtin%E5%85%B3%E9%94%AE%E5%AD%97
[sys-macros]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/impl/utils/sys_macros_impl.h#L83
[c-macros]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/include/c_api/defs/macro.h
[reg-add]: https://gitcode.com/cann/asc-devkit/blob/00cf0c4d2731785078f596bacda71d898f490736/impl/c_api/reg_base_impl/reg_arith_intf_impl.h#L280
[sdk-map]: https://github.com/sgl-project/sgl-kernel-npu/blob/main/.opencode/skills/cce-operator/references/cann-cce-sdk.md
[cce-stubs]: https://github.com/deepseek-ai/clangd-ascend/blob/master/include/cce_stubs/cce_intrinsic_stubs.h
