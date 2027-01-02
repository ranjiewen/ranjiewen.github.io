---
title: DeepInfer Ascend · 源码编译与安装
sidebar:
  label: 昇腾编译安装
  order: 10
---

2026-12-02 · DeepInfer · Ascend 构建

本文记录在昇腾开发容器中，从源码编译并安装 DeepInfer 及其 Ascend vendor 算子的完整过程、踩坑与修复。最终状态：`import torch, torch_npu, deepinfer, deep_ep, deep_gemm` 与 `import deepinfer._C` 全部通过。

> 下文以 `/workspace/deepinfer` 为仓库目录、`/workspace/wheels` 为安装包目录。运行命令前，请按实际环境替换这两个路径。

- 构建产物：`build/ascend-aarch64/vendor-wheels/*.whl`、`deepinfer/_so/ascend-aarch64/_C*.so`

## 1. 环境基线

| 组件 | 版本 / 路径 |
|---|---|
| OS | Ubuntu 22.04.5 LTS (aarch64) |
| Python | 3.12.16 (`/usr/local/python3.12.16/bin/python`) |
| CANN | 9.3.0-beta.1 (`/usr/local/Ascend/cann-9.3.0-beta.1`) |
| bisheng | clang 15.0.5（CANN 自带） |
| 系统 GCC/G++ | 15.2.0 |
| torch | 2.13.0+cpu |
| torch_npu | 2.13.0 |
| triton | 3.6.0（由 `triton_ascend 3.6.0.post2` 提供） |

容器已预置 `ASCEND_HOME_PATH`、`ASCEND_TOOLKIT_HOME`、`ASCEND_OPP_PATH`、`LD_LIBRARY_PATH`、`PYTHONPATH`，默认即指向 beta.1，无需额外设置。

## 2. 系统依赖

```bash
apt-get update
apt-get install -y libstdc++-12-dev libdw-dev libelf-dev
```

- `libstdc++-12-dev`：给 bisheng clang15 提供可解析的 GCC12 头。
- `libdw-dev` / `libelf-dev`：DeepEP-Ascend 需要 `elfutils/libdwfl.h`。
- 使用代理时，通过环境或包管理器的本地配置提供凭据，避免将密码写入命令历史。

## 3. 关键坑与修复

### 3.1 triton 被 requirements 覆盖

`requirements-ascend.txt` 固定 `triton==3.7.1`，会覆盖 `triton_ascend` 自带的 `triton 3.6.0`，导致：

```
No module named 'triton._C.libtriton.ascend'
```

修复：强制重装厂商 wheel（不要装公版 triton）：

```bash
python -m pip install --force-reinstall --no-deps \
  /workspace/wheels/26.2.0.B130/triton_ascend-3.6.0.post2-*.whl
```

验证：`python -c "import triton; print(triton.__version__)"` 应为 `3.6.0`，且存在 `triton/language/extra/cann`。

### 3.2 bisheng clang15 无法解析 GCC15 的 libstdc++ 头

典型报错：

- `stl_pair.h ... class member cannot be redeclared`
- `constexpr function's return type 'std::string' is not a literal type`
- `c++/15/format ... consteval`

原因：bisheng clang15 支持的 libstdc++ 上限约为 GCC12；GCC15 头使用了 clang15 不支持的 C++20/23 特性。

修复：创建 bisheng 包装脚本，注入 GCC12 头（GCC11 头缺 `constexpr std::string` 与 `<format>`，因此统一用 GCC12）：

```bash
mkdir -p /tmp/gcc12wrap
cat > /tmp/gcc12wrap/bisheng <<'EOF'
#!/bin/bash
exec /usr/local/Ascend/cann-9.3.0-beta.1/bin/bisheng \
  -isystem /usr/include/c++/12 \
  -isystem /usr/include/aarch64-linux-gnu/c++/12 "$@"
EOF
chmod +x /tmp/gcc12wrap/bisheng
```

> 注意：不要额外加 `/usr/lib/gcc/.../12/include`，否则会与 `arm_neon.h` 冲突。

DeepSelect 与 FlashMLA 的 `setup.py` 会强制 `CXX=CC=bisheng`，因此只需把包装脚本目录前置到 `PATH`：

```bash
PATH=/tmp/gcc12wrap:$PATH python setup.py bdist_wheel ...
```

### 3.3 DeepSelect 使用 `std::format`，GCC12 无 `<format>`

`vendor/DeepSelect/csrc/api.cpp` 中唯一一处 `std::format` 改为 `TORCH_CHECK` 变参拼接：

```cpp
TORCH_CHECK(cur_stride * itemsize % alignment_requirement_bytes == 0,
    tensor_name, ".stride(0) (currently ", cur_stride,
    " numbers) must be a multiple of ", alignment_requirement_bytes,
    " Bytes (", alignment_requirement_bytes / itemsize, " numbers)"
);
```

### 3.4 DeepEP-Ascend V1.1 需要 CANN 未提供的 `HcommChannelGetRemoteMems`

CANN 9.3.0-beta.1 只导出 `HcclChannelGetRemoteMems(HcclComm, ...)`，没有 DeepEP 调用的 4 参数 `HcommChannelGetRemoteMems(ChannelHandle, ...)`。这是 vendor 版本领先于 CANN 的真实不匹配。

修复：在 `vendor/DeepEP-Ascend/csrc/kernels/comm/hcomm.hpp` 的 `struct HCommContext {` 之前插入兼容 shim：

```cpp
// Compatibility shim: CANN 9.3.0-beta.1 does not provide
// HcommChannelGetRemoteMems (the equivalent HcclChannelGetRemoteMems needs an
// HcclComm handle that is not available here). Keep the host extension buildable;
// the UBMEM/scale-out remote-registration paths raise a clear error if used.
static inline HcommResult HcommChannelGetRemoteMems(
    ChannelHandle /*channel*/, uint32_t* /*num_mems*/, CommMem** /*remote_mems*/, char*** /*mem_tags*/) {
    EP_HOST_UNREACHABLE("HcommChannelGetRemoteMems is unavailable in the installed CANN; "
                        "UBMEM/scale-out remote registration requires a newer CANN");
    return -1;
}
```

> 备选路线（已放弃）：宿主机 `/usr/local/Ascend/cann-9.3.0` release 版含该 API，但其 aclnn 头与 DeepGEMM 不兼容（`csrc/apis/aclnn.hpp:291` 的 `uint64_t*`/`aclOpExecutor**` 类型不匹配），无法整栈替换。

### 3.5 在包源码目录里重装 wheel 会“假成功”

在 `vendor/DeepEP-Ascend` 目录内执行 `pip install ... deep_ep` 时，pip 认为当前目录 `./` 已满足 `deep_ep` 需求而跳过安装，随后 import 到源码树报：

```
ModuleNotFoundError: No module named 'deep_ep._C'
```

修复：`cd /tmp` 后再 `pip install --force-reinstall`。另外 wheel 目录里不同 local 版本（如 `+f5ea304` 与 `+local`）会互相遮蔽，重建后应把旧 wheel 移走。

## 4. 构建步骤

### 4.1 环境变量

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.3.0-beta.1
export ASCEND_TOOLKIT_HOME=$ASCEND_HOME_PATH
export ASCEND_OPP_PATH=$ASCEND_HOME_PATH/opp
export MAX_JOBS=64
export DEEPINFER_ACCELERATOR=ascend
WHEEL=/workspace/deepinfer/build/ascend-aarch64/vendor-wheels
```

### 4.2 一键脚本（仓库自带）

```bash
cd /workspace/deepinfer
DEEPINFER_ACCELERATOR=ascend bash build.sh
```

`build.sh` 会安装 requirements、调用 `scripts/build_vendor.sh` 构建并安装所有 vendor、再调用 `scripts/build.sh build` 构建主扩展。

> 但直接跑 `build.sh` 会执行 `pip install -r requirements-ascend.txt`，从而把 triton 覆盖成 3.7.1。因此实际采用下面的分步流程，并在最后恢复 triton。

### 4.3 分步构建（实际采用）

```bash
cd /workspace/deepinfer
WHEEL=build/ascend-aarch64/vendor-wheels
mkdir -p "$WHEEL"

# (1) cann-shmem：内部会 clone shmem 并 pip wheel/install
bash scripts/build_shmem.sh "$WHEEL"

# (2) DeepSelect：bisheng + GCC12 头
cd vendor/DeepSelect
PATH=/tmp/gcc12wrap:$PATH python setup.py bdist_wheel --dist-dir "$OLDPWD/$WHEEL"
cd ../..

# (3) FlashMLA：bisheng + GCC12 头
cd vendor/FlashMLA
PATH=/tmp/gcc12wrap:$PATH python setup.py bdist_wheel --dist-dir "$OLDPWD/$WHEEL"
cd ../..

# (4) DeepEP-Ascend：默认 g++15，先确保 shim 已插入
cd vendor/DeepEP-Ascend
python setup.py bdist_wheel --dist-dir "$OLDPWD/$WHEEL"
cd ../..

# (5) DeepGEMM-Ascend：默认 g++15
cd vendor/DeepGEMM-Ascend
python setup.py bdist_wheel --dist-dir "$OLDPWD/$WHEEL"
cd ../..
```

### 4.4 安装 vendor wheel

```bash
cd /tmp   # 避免 pip 把源码目录当成已安装包
python -m pip install --no-deps --no-index --force-reinstall \
  --find-links /workspace/deepinfer/build/ascend-aarch64/vendor-wheels \
  deep_select flash_mla deep_ep deep_gemm
# cann_shmem 已由 build_shmem.sh 安装
```

### 4.5 构建并安装 DeepInfer 主扩展

```bash
cd /workspace/deepinfer
DEEPINFER_ACCELERATOR=ascend MAX_JOBS=64 bash scripts/build.sh build
python -m pip install -e . --no-deps
```

`scripts/build.sh build` 会：

1. `python setup.py build --build-base build/ascend-aarch64`
2. 把 `build/ascend-aarch64/lib.linux-aarch64-cpython-312/deepinfer/*.so` 软链到 `deepinfer/_so/ascend-aarch64/`
3. `python -m compileall deepinfer`

## 5. 验证

```bash
cd /tmp
python -c "import torch, torch_npu, deepinfer, deep_ep, deep_gemm; import deepinfer._C; print('ALL IMPORTS OK')"
```

预期输出 `ALL IMPORTS OK`。已安装版本：

```
cann-shmem    1.7.0+multilink.g5d034efc
deep_ep       1.1.0+local
deep_gemm     0.1.6+fd5d22d
deep_select   1.1.0+e90f113.20261202.80642
deepinfer     0.1.0   (editable: /workspace/deepinfer)
flash_mla     1.0.0+bfba1fd
triton        3.6.0
triton_ascend 3.6.0.post2
```

## 6. 已知限制

1. **DeepEP 的 UBMEM / scale-out 远端内存注册不可用**：shim 使该路径在运行时抛出 `HcommChannelGetRemoteMems is unavailable ...`。单 rank 或不走该路径的场景不受影响。需等 CANN 升级到同时提供该 API 且 aclnn 头兼容的版本。
2. **不要用宿主机 release CANN 整栈构建**：`cann-9.3.0` release 的 aclnn 头与 DeepGEMM 不兼容。
3. **不要直接 `pip install -r requirements-ascend.txt`**：会破坏 `triton_ascend`；如已执行，用第 3.1 节命令恢复。

## 7. 关键路径速查

| 用途 | 路径 |
|---|---|
| 仓库 | `/workspace/deepinfer` |
| vendor wheel | `build/ascend-aarch64/vendor-wheels/` |
| 主扩展 so | `deepinfer/_so/ascend-aarch64/_C*.so` |
| bisheng 包装 | `/tmp/gcc12wrap/bisheng` |
