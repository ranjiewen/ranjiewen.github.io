---
title: DeepInfer 适配 DeepSeek V4.1 · Ascend 950DT 量化与算子实现
sidebar:
  label: V4.1 量化与算子
  order: 30
---

2026-12-02 · Ascend 950DT · [DeepInfer 70081482](https://github.com/deepseek-ai/DeepInfer/tree/700814822b63fd04b73146b7deb346380cd90351)

## 1. 结论与分析范围

DeepInfer 在 Ascend 950DT 上采用混合精度与多种算子实现后端。普通 Attention 和共享专家线性层主要采用 FP8 权重与动态 FP8 激活，路由专家采用 FP4 权重与 FP8 激活；Gate、LM Head、KV 压缩投影等保留 BF16，mHC 的关键参数保留 FP32。KV Cache 则分别采用 FP8 或不同 scale 格式的 FP4，不能用一句“整个模型都是 FP4”来描述。

算子实现按实际 NPU 分支判断：主要 GEMM、MegaMoE、Mega Gate、Mega-MHC、FlashMLA 和 DeepSelect 是原生 Ascend C/C++；量化、归一化、独立 SwiGLU、mHC 拆分算子、KV 压缩与大量调度辅助算子是 TileLang Ascend。ViT Attention 调用 torch_npu 库接口，主机内存和图调度则属于 C++/ACL 与 Python runtime。

本报告针对当前默认支持的 `deepseek-ai/DeepSeek-V4.1-Flash-1017`，覆盖主干、DSpark/DFlash 草稿模型、Engram 和视觉编码器，不将结论外推到未检查的其他 V4.1 变体。模型配置来源为 [官方 HF config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/main/config.json)，读取日期为上述分析日期；该 URL 的 main 分支可能更新。代码版本已固定，未下载模型权重，也未在 950DT 上运行 profiler 或性能测试。

### 1.1 版本与复核入口

| 组件 | 分析版本 | 用途 |
|---|---|---|
| DeepInfer | `700814822b63fd04b73146b7deb346380cd90351` | 模型加载与运行时调用链 |
| DeepGEMM-Ascend | `fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7` | GEMM 与融合计算 |
| DeepEP-Ascend | `f5ea3045ba7f5c181b10f804f1eabd572db7b431` | NPU 专家与其他通信原语 |
| DeepSelect | `e90f113014a2b8ad49082ecc4829c4511b1e9c13` | DSA 与采样 TopK |
| FlashMLA | `bfba1fdfafc28fd9eb9b8e91319033976339940c` | 主模型 Attention |
| TileKernels | `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18` | requirements.txt 锁定的 TileLang 算子 |

Ascend 构建时，`deep_gemm` 包实际安装自 DeepGEMM-Ascend，`deep_ep` 来自 DeepEP-Ascend，FlashMLA 和 DeepSelect 选择 ASCEND 构建。Python 中相同的包名或 `cuda` 字样不代表最终执行 CUDA。后端分派依据 `PLATFORM.tilelang_ops_backend="asc"`。证据：[S22](#s22) [S20](#s20) [S21](#s21)。

## 2. Ascend 950DT 优化特性总结

下表前九类对应 2026-11-28 更新中的专项能力，并补充当前代码中的投影与低精度融合细节。收益栏是机制分析，不是本机实测结果。更新入口：[S50](#s50)。

| 优化 | 具体实现 | 预期收益或使用条件 | 证据 |
|---|---|---|---|
| Attention 融合 | Norm、Q RoPE、Attention、输出逆 RoPE 与 FP8 cast 融合 | 减少 launch 与中间张量；按 head 数、稀疏/稠密路径等条件启用 | [S13](#s13) [S33](#s33) |
| Decode 投影融合 | `v41f_qkv_lora` 和 `v41f_wv_o_proj` | 合并输入/输出投影链；受固定维度、32 AI Core、量化格式限制，且 batch-invariant 模式关闭 | [S14](#s14) |
| Mega Gate | Gate 投影、打分、TopK、偏置和 EPLB 物理专家映射由融合调用处理 | 减少分离路由算子与临时结果 | [S27](#s27) |
| Mega-MHC | 前一子层 post、本子层 pre、RMSNorm 与可选 FP8 输出融合 | 减少残差混合和归一化访存；存在中间干预时走拆分路径 | [S16](#s16) [S28](#s28) |
| FP8 einsum 输出 | WV 收缩直接输出 FP8 与 scale，供后续 out_proj 消费 | 减少 BF16 中间结果和单独 cast；要求 granularity=32 且无 clamp | [S13](#s13) |
| 原生 DeepSelect | Ascend C BF16/FP32 TopK | 降低稀疏索引和采样选择成本；受 dtype、K 和排序模式约束 | [S34](#s34) [S35](#s35) |
| EPLB UDMA 重排 | SHMEM UDMA GET，按 peer 聚合描述符并按 QP 分摊 | 减少专家权重重排开销；小 peer 数与大 peer 数使用不同 QP 配置 | [S39](#s39) [S40](#s40) |
| KV Cache HBM 大页 | `ACL_MEM_MALLOC_HUGE1G_ONLY`，申请长度向 1 GiB 对齐 | 减少大容量缓存的地址映射压力；依赖 1 GiB 大页池容量 | [S41](#s41) |
| Batch-invariant 与确定性采样 | 控制计算路径并使用请求 seed | 目标为不同 batch 组合下的结果一致性；部分融合路径需关闭 | [S14](#s14) [S50](#s50) |
| FP8×FP4 与 MegaMoE | 低精度专家计算与融合 MoE | 降低专家权重读取成本并融合通信计算；NPU MegaMoE 要求 FP8×FP4 及合适的域内 EP 拓扑 | [S15](#s15) [S29](#s29) |

框架层还支持采样/验证设备图、pinned-host I/O、异步 CPU 调度与设备执行重叠、Prefill 后处理重叠，以及 DSpark 置信度调度和 SWA bounded replay。这些也有利于 Ascend，但属于跨硬件框架能力，不能全部标成 950DT 专属。[S49](#s49) [S50](#s50)

确定性采样的文档配置为 `DEEPINFER_BATCH_INVARIANT=1`、`DEEPINFER_ENABLE_MTP_VARLEN=0`，并为 `SamplingParams` 设置固定 `seq_seed`。固定 seed 不替代前两个运行条件。

底层 GEMM 还采用 Ascend MAD 原语、分形/NZ 布局适配、稀疏数据加载和基于协程的流水线；这些由 DeepGEMM-Ascend 提供，属于算子实现层优化。[实现说明](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md)

## 3. 模型量化方式

### 3.1 全局约束与量化含义

HF 配置及加载器共同要求：`dtype=bfloat16`，`quant_method=fp8`，`expert_dtype=fp4`，`activation_scheme=dynamic`，`weight_block_size=[32,32]`，`scale_fmt=ue8m0`。不匹配这些字段会被加载器拒绝。[S01](#s01)

这里 BF16 是默认参数与计算边界的数据类型，不能据此认为所有权重均为 BF16。模型先在 meta 上声明权重形状及 FP8 元数据，再从 HF 读取权重与 scale；加载流程不会简单地把所有 BF16 模型权重在线量化成 FP8。[S02](#s02) [S03](#s03)

- **普通线性层 FP8**：权重为 E4M3，HF 的权重 scale 网格按 32×32 块组织；激活动态按每个 token 的 32 个 channel 一组产生 E4M3 数据与 UE8M0 scale。
- **路由专家 FP4**：权重为打包 FP4，每个 int8 字节容纳两个 4 bit 值，不能把 `torch.int8` 存储误称为 INT8 量化。运行时专家 scale 使用按 K 维 32 元素分组的布局，并为后端变换/展开。
- **Scale 在 Ascend 上的物理存储**：UE8M0 scale 以两个 byte 打包进 `int16`；NVIDIA 对应四个打包进 `int32`。这是 scale 打包，不是把模型数值量化到 INT16。
- **W8A8 与 W4A8**：本报告中的 W/A 指存储/输入精度。累加和归约可能使用更高精度，不能由 W/A 标签推断整个 kernel 只做 8 bit 或 4 bit 运算。

证据：[S04](#s04) [S03](#s03) [S20](#s20)。

#### 3.1.1 MXFP8 与 MXFP4 的实际使用

**当前默认 V4.1 配置同时启用 MXFP8 和 MXFP4。** 加载器将 `quant_method=fp8` 映射为 `mxfp8=True`，将 `expert_dtype=fp4` 映射为 `mxfp4=True`；同时启用 `fp8_attn` 与 `fp8_mlp`。这说明低精度路径包含两种格式，不代表所有模块的权重和激活都采用同一种精度。[S55](#s55)

| 使用对象 | 格式与分组 | 计算路径与边界 |
|---|---|---|
| 普通线性层、Attention 投影、共享专家的激活 | MXFP8，E4M3 数据，每个 token 的 32 个 channel 共享 UE8M0 scale | 动态量化；可由独立 cast 或 Norm/SwiGLU 融合产生 |
| 普通 FP8 线性层的权重 | E4M3 数据与 UE8M0 scale，HF checkpoint 按 32×32 块组织 | 属于仓库 mxfp8 配置覆盖的 FP8 路径；描述精确存储格式时应写明 32×32 block，不能与激活每 32 元素分组混为一谈 |
| MoE 路由专家 GateUp 与 Down 的权重 | MXFP4，E2M1 数据与 UE8M0 scale，运行时沿 K 维按 32 个元素分组 | 配合 MXFP8 激活，主要是 **W4A8**；int8 仅作为两个 FP4 值的打包容器 |
| 共享专家的权重与激活 | FP8 权重、MXFP8 激活 | 主要是 **W8A8**，共享专家没有随路由专家一并改为 FP4 |
| SWA KV 与可选的主压缩 FP8 KV | E4M3，每 32 个值共享 UE8M0 scale，即 MXFP8 分组格式 | 属于缓存精度，独立于模型权重量化 |
| Index Q 与 Index K Cache | E2M1，每 32 个值共享 UE8M0 scale，即 MXFP4 分组格式 | Index Q/K 的点积路径使用 FP4；不能据此把路由专家激活也写成 FP4 |
| 默认主压缩 FP4 KV | E2M1，每 16 个值共享 **E4M3 scale** | 与上述 MXFP4 的 32 元素加 UE8M0 分组格式不同，应单独列为 FP4 KV 格式 |

路由专家的主要精度链为：`BF16 hidden → 动态 MXFP8 激活 → MXFP8 × MXFP4 专家 GEMM → 中间激活与再量化 → 下一次专家 GEMM`。也就是 **FP4 权重 × FP8 激活，而不是 W4A4**；Indexer 的 FP4 Q/K 计算是另一条路径。GEMM 的累加、归约及输出仍由相应 kernel 决定，W4A8 不等于所有内部运算都采用 4 bit 或 8 bit。[S03](#s03) [S04](#s04) [S15](#s15) [S54](#s54)

命名上应同时保留“仓库开关名”和“实际张量格式”两个层次：`mxfp8=True` 是配置事实，不能仅凭这个开关把所有 FP8 权重宣称为完全相同的 1D 32 元素布局。主压缩 FP4 KV 的 E4M3 scale 也不能被 UE8M0 一词覆盖。[S01](#s01) [S11](#s11)

### 3.2 主干各模块精度表

| 模块或参数 | 权重及参数精度 | 激活与输出路径 | 说明与证据 |
|---|---|---|---|
| Token Embedding | BF16 | ID gather 输出 BF16 | `prepare_meta_fp8` 排除 tok_emb；[S02](#s02) |
| Attention Q LoRA A/B | FP8 E4M3，32×32 权重 scale | 动态 FP8 输入，通常输出 BF16；Norm 后可再输出 FP8 | `Wq.A/B` 显式 use_fp8_gemm=True；[S05](#s05) [S04](#s04) |
| 普通 Wkv 投影 | FP8 E4M3 | FP8 输入，BF16 输出，再归一化/旋转并写缓存 | 区别于下述 PackedWkv；[S05](#s05) |
| WV 与 Attention 输出投影 | FP8 E4M3 | WV 可直接输出 FP8+scale，再由 out_proj 输出 BF16 | 也可由 Decode 融合投影替代；[S05](#s05) [S13](#s13) [S14](#s14) |
| PackedWkv 压缩投影 A/Gate | BF16 | C2 合并投影可输出 FP32；压缩后为 BF16，再写量化 KV | `use_fp8_gemm=False`；C1 单 token 权重恒为 1，只需 A；[S05](#s05) |
| Indexer q_B | FP8 E4M3 | 投影后 RoPE，并转换为 FP4 index Q | FP8 投影不代表后续 index 点积使用 FP8 Q；[S06](#s06) [S54](#s54) |
| Indexer k_proj 与 weights_proj | BF16 | K 后续量化为 FP4；weights/psum 保留高于 FP4 的精度 | `_quantize_q` 与 index cache 是独立路径；[S06](#s06) [S54](#s54) |
| 路由专家 GateUp 与 Down | MXFP4 E2M1 打包权重，UE8M0 scale，K 维每 32 元素分组 | MXFP8 激活，即 W4A8；中间 SwiGLU 可再输出 MXFP8 | 384 个逻辑专家、每 token 选 6；[S03](#s03) [S15](#s15) |
| 共享专家 GateUp 与 Down | FP8 E4M3，UE8M0 scale | MXFP8 激活，即 W8A8 | 共享专家按普通 Linear 的 FP8 路径声明，不随 routed experts 一并改成 FP4；[S07](#s07) [S02](#s02) |
| MoE Router Gate | BF16 权重，文本/图像 correction bias 为 FP32 | BF16 hidden 输入，融合打分、TopK、映射 | `Wgate` 不参与 FP8 量化；[S07](#s07) [S27](#s27) |
| RMSNorm 权重 | 通常 BF16，依参数容器定义 | BF16 输入；可输出 BF16 或 FP8+scale，归约内部使用更高精度 | 归一化与量化可融合；[S43](#s43) |
| mHC fn/base/scale | 关键参数显式 FP32 | 残差主干通常 BF16；混合、归约和量化按对应 kernel 执行 | 保留 FP32 参数不等于所有中间数据都为 FP32；[S09](#s09) [S28](#s28) |
| Attention sink logits | FP32 | 传给 Attention 的 sink 参数 | `runtime_attn_sink` 显式检查 FP32；[S05](#s05) |
| LM Head | BF16 | BF16 GEMM，输出 FP32 logits | `get_logits` 创建 torch.float 输出；[S08](#s08) [S42](#s42) |

### 3.3 KV Cache 与 Index Q 的精度表

缓存是推理时的状态量化，与模型权重的 FP4/FP8 是两套独立策略。[S11](#s11) [S12](#s12)

| 对象 | 数值格式 | Scale 格式与分组 | 逻辑数据量 | 说明 |
|---|---|---|---|---|
| SWA KV | FP8 E4M3 | UE8M0，每 32 个值一组 | 512 个值为 512+16=528 B/token | SWA 分配显式 use_fp4=False |
| 主压缩 KV 默认路径 | FP4 E2M1 | **E4M3 scale，每 16 个值一组** | 512 个值为 256+32=288 B/token | `use_fp4_sparse_kv` 缺省为 True |
| 主压缩 KV 可选路径 | FP8 E4M3 | UE8M0，每 32 个值一组 | 528 B/token | 显式关闭 use_fp4_sparse_kv 时使用 |
| Index K Cache | FP4 E2M1 | **UE8M0 scale，每 32 个值一组** | 128 个值为 64+4=68 B/token | 数据与 scale 使用 cache block 组织，非主 KV 的 token-interleaved 布局 |
| Index Q | FP4 E2M1 | UE8M0 scale | 临时张量，非持久 KV cache | 由 BF16 投影结果经过 RoPE 与量化得到 |

以上字节数按格式的有效 payload 计算，不包含页对齐、层内 padding、容量预留和状态缓存。主 KV 的 FP4 scale 是 E4M3，而 Index KV 的 FP4 scale 是 UE8M0，不能互换。Prefill 主 Attention 可以消费加载/反量化后的 BF16 KV；Decode 直接处理分页 FP8/FP4 cache，不能把 Prefill 的算术输入也一律写成 FP4。[S11](#s11) [S33](#s33)

### 3.4 Engram 草稿模型与视觉模型

| 模块 | 量化方式 | 关键例外 | 证据 |
|---|---|---|---|
| Engram Ngram 表 | FP8 E4M3，按每行每 32 channel 的 UE8M0 scale | 初始容器是 BF16，prepare_meta_fp8 根据 use_fp8_embedding 转为 FP8 元数据 | [S10](#s10) [S02](#s02) |
| Engram fused KV projection | FP8 权重与动态 FP8 激活 | 门控 weight_hidden/weight_embed 保留默认 BF16；fused_weight 可生成 FP32 中间参数 | [S10](#s10) [S47](#s47) |
| DSpark/DFlash Transformer block | 复用主干的 Attention FP8、路由专家 FP4、共享专家 FP8 和 BF16 Gate | builder 可覆写专家个数与每 token 激活个数，默认草稿为 128 选 3 | [S07](#s07) [S08](#s08) |
| DFlash 首层 target-feature projection | FP8 权重与动态 FP8 输入 | 多层主干特征拼接后投影 | [S08](#s08) |
| DFlash LM Head 与 Markov 分支 | BF16 权重/embedding | Markov W2 输出并累加到 FP32 logits | [S08](#s08) |
| DFlash Confidence Head | BF16 权重 | 独立融合预测 kernel，不是 FP4 专家 | [S08](#s08) |
| ViT PatchEmbed、QKV、输出及 MLP | BF16 | 视觉层没有 use_fp8_gemm 标记；Ascend BF16 矩阵乘通过 DeepGEMM-Ascend | [S02](#s02) [S17](#s17) |
| Vision Language Projector | BF16 Linear 与 GELU | 文本模型全局 fp8 配置不会自动量化这些视觉 Linear | [S17](#s17) |

### 3.5 主要模型结构与量化覆盖边界

默认 checkpoint 的文本主干为 40 层、hidden size 5120、64 个 Attention heads；主模型 MoE 为 384 个路由专家、每 token 选择 6 个，另有 1 个共享专家。DSpark 包含 3 个预测层，草稿 MoE 为 128 个路由专家、每 token 选择 3 个。视觉编码器为 32 层、hidden size 1024、16 heads。上述结构信息来自官方 HF config；具体每层是否持有压缩 KV/Indexer 模块，还受跨层共享配置影响，不能按所有层重复分配或重复计数。

## 4. 算子后端判定方法

本报告将“算子”按逻辑 API/工厂级列出。一个融合算子可替代多个数学算子；同一工厂又可能按形状、dtype、head 数、Prefill/Decode、是否 batch-invariant 编译成多个实例，因此本表不是某一次运行的 profiler launch 序列。

| 后端标签 | 本报告含义 | 判定依据 |
|---|---|---|
| 原生 Ascend C/C++ | 手写 NPU C/C++ kernel，包括 AscendC API、MAD、SIMD、SIMT 与低层 intrinsic；通常由 Bisheng/DeepJIT 编译 | `.asc`、`kernel_operator.h`、`__global__`、`__mix__`、Ascend SIMD/MAD 实现 |
| TileLang Ascend | Python DSL 编写，经过 TileLang Ascend 编译到 NPU | `@tilelang.jit`、`tilelang.ascend.language`、对应 asc 后端分派 |
| torch_npu / ACLNN | 调用供应商算子库 | API 可确认，仓库未包含其内部 kernel 源码，不强行标成自写 Ascend C |
| C++/ACL 主机侧 | 内存管理、描述符准备、异步 copy 提交等 | 主机扩展与 ACL API；不等于设备计算 kernel |
| Python/PyTorch/runtime | 组装、调度、view、gather 辅助及库调用 | 算子是否融合、是否转换到设备 kernel 由具体实现决定 |

三个容易误判的例子：`tf32_hc_prenorm_gemm` 在 DeepGEMM-Ascend 中实际来自 TileLang；`flash_attn.cute.interface._flash_attn_fwd` 在 NPU 视觉路径被 patch 为 torch_npu；类名 `CudaGraphRunner` 在兼容层下不能直接作为 CUDA 后端的证据。[S23](#s23) [S36](#s36) [S19](#s19) [S49](#s49)

## 5. 核心模型算子列表与实现后端

### 5.1 GEMM Attention MoE 与缓存

| 算子或 API | 使用模块与数据 | Ascend 950DT 后端 | 代码证据 |
|---|---|---|---|
| `bf16_gemm_nt` | Gate/压缩投影、LM Head、ViT，BF16 输入；输出依调用点为 BF16/FP32 | 原生 Ascend C/C++，DeepGEMM-Ascend | [S26](#s26) [S42](#s42) |
| `fp8_fp4_gemm_nt` 等普通 GEMM API | FP8 Attention/共享专家投影，按 dtype 与 scale 选择路径 | 原生 Ascend C/C++；API 名称同时包含 fp4，不表示每次 B 都是 FP4 | [S04](#s04) [S24](#s24) [S25](#s25) |
| `m_grouped_fp8_fp4_gemm_nt_contiguous` | 分组专家 GateUp/Down，FP8×FP4 | 原生 Ascend C/C++ | [S15](#s15) [S25](#s25) |
| `fp8_einsum` | Attention WV 收缩，可输出 FP8+scale | DeepGEMM-Ascend 原生 kernel 路径，由 C++ API 组织 | [S13](#s13) [S23](#s23) |
| `experimental.v41f_qkv_lora` | Decode QKV LoRA 投影与相关变换 | 原生 Ascend C/C++ 融合 | [S14](#s14) |
| `experimental.v41f_wv_o_proj` | Decode WV 与输出投影链 | 原生 Ascend C/C++ 融合 | [S14](#s14) |
| `fused_norm_rope_attn_rope_cast` | 主 Attention Norm/RoPE/Attention/输出转换 | 原生 Ascend C/C++，FlashMLA | [S32](#s32) [S33](#s33) |
| `flash_mla_sparse_fwd` / `flash_mla_with_kvcache` | 主干稀疏 Prefill/分页 Decode，按 cache/model type 分派 | 原生 Ascend C/C++，FlashMLA | [S32](#s32) [S33](#s33) |
| `fp8_fp4_mqa_logits` / `fp8_fp4_sparse_mqa_logits` | Indexer Prefill 点积与候选稀疏打分，实际 Q/K 为 FP4 | 原生 Ascend C/C++，DeepGEMM-Ascend | [S54](#s54) [S30](#s30) |
| `fp8_fp4_paged_mqa_logits` / `fp8_fp4_paged_sparse_mqa_logits` | Indexer Decode 分页打分 | 原生 Ascend C/C++ | [S54](#s54) [S31](#s31) |
| `deep_select.topk` | DSA BF16 score 的 TopK 与 FP32 采样 TopK | 原生 Ascend C/C++，BF16/FP32 不同 kernel | [S34](#s34) [S35](#s35) |
| `bf16_mega_gate` | BF16 Gate、TopK、EPLB 映射 | 原生 Ascend C/C++ | [S27](#s27) |
| `mega_moe` | 域内 EP 路由专家通信计算融合 | 原生 Ascend C/C++，含通信与矩阵计算 | [S15](#s15) [S29](#s29) |
| `EPBuffer.dispatch/combine` | 非 MegaMoE 路径的专家 all-to-all，FP8 dispatch/BF16 combine | 原生 Ascend C/C++ 与 HCOMM/UBMEM/URMA，经 DeepJIT 编译 | [S37](#s37) |
| `compress_and_update_state_prefill/decode` | C1/C2 压缩、状态更新 | TileLang Ascend | [S53](#s53) |
| `fused_norm_rope_cast_store_kvcache` | Norm、RoPE、量化、KV 写缓存的独立融合路径 | TileLang Ascend；不能与 FlashMLA 融合 Attention 混淆 | [S51](#s51) |
| `store_kv_cache` / `load_paged_kv_cache` | FP8/FP4 cache 存取与需要时反量化 | TileLang Ascend | [S52](#s52) [S11](#s11) |
| `fused_transform` 中的 KV 量化宏 | E2M1/E4M3 量化、scale、FP4 packing | TileLang Ascend SIMD 宏 | [S51](#s51) |
| EPLB fused peer dynamic GET | 专家权重重排 | 原生 Ascend C，SHMEM UDMA | [S39](#s39) |
| KV Cache 分配 | HBM 1 GiB 大页 | C++ 主机侧调用 ACL，不是 TileLang kernel | [S41](#s41) |

### 5.2 量化 mHC Engram 视觉与采样

| 算子或 API | 用途 | 实现后端 | 代码证据 |
|---|---|---|---|
| `per_token_cast` | 动态 FP8/FP4 转换，常见为 FP8 激活 | TileLang Ascend，TileKernels | [S44](#s44) |
| `norm_forward` / `norm_forward_and_per_token_cast` | RMSNorm、residual add、可选 FP8 输出 | TileLang Ascend | [S43](#s43) |
| `swiglu_forward` / `swiglu_forward_and_per_token_cast` | 独立 SwiGLU 与量化 | TileLang Ascend；MegaMoE 内部融合版本属于原生路径 | [S45](#s45) [S29](#s29) |
| `mega_mhc` | post+pre+Norm+可选 cast 融合 | 原生 Ascend C/C++，使用 AIC/AIV 混合 kernel | [S28](#s28) |
| `tf32_hc_prenorm_gemm` | mHC 拆分路径中的 prenorm GEMM | **TileLang Ascend**，不因 deep_gemm 包名而归入原生 C++ | [S36](#s36) |
| `expand_to_mhc_fwd` | 单流扩为 mHC 多流 | TileLang Ascend | [S46](#s46) |
| `mhc_post_fwd` / `mhc_pre_apply_mix_fwd` | mHC 残差混合与应用 | TileLang Ascend | [S46](#s46) |
| `mhc_pre_split_mixes_fwd` / `mhc_sinkhorn_fwd` | Mix 拆分与 Sinkhorn 归一化 | TileLang Ascend | [S46](#s46) |
| `mhc_fn_normw_merge_fwd` / `mhc_reduce_partials_and_rmsnorm_fwd` | 参数折叠、分片归约与归一化 | TileLang Ascend | [S46](#s46) |
| `engram_hash` / `engram_gate_fwd` / `engram.fused_weight` | Ngram hash、门控与参数融合 | TileLang Ascend，TileKernels | [S47](#s47) |
| `EngramBuffer` fetch | 从分片表取 embedding/scale | DeepEP-Ascend 原生通信实现；NPU CPU-backed offload 不支持 | [S47](#s47) [S38](#s38) |
| Token Embedding `gather` | BF16 token embedding gather | DeepInfer TileLang Ascend | 见第 6 节 gather 工厂 |
| ViT `_linear` | BF16 PatchEmbed/QKV/MLP/输出投影 | 原生 Ascend C/C++ GEMM；兜底别名可到 ACLNN | [S17](#s17) [S23](#s23) |
| ViT `_flash_attn_fwd` | 非 causal 变长视觉 Attention | **torch_npu.npu_fusion_attention** | [S19](#s19) |
| ViT `norm_forward` / `apply_rotary` / `swiglu_forward` | 视觉 Norm/RoPE/SwiGLU | TileLang Ascend | [S17](#s17) [S43](#s43) [S45](#s45) |
| Vision Projector GELU | 对齐器激活 | PyTorch nn.GELU，经 torch_npu 下沉；本仓库不证明其内部语言 | [S17](#s17) |
| `get_logits` | BF16 LM Head 到 FP32 logits | 原生 Ascend C/C++ GEMM | [S42](#s42) |
| `fused_sample_tl` / `random_sampling` | LSE、温度/top-p/采样等指定分支 | TileLang Ascend；TopK 部分可调用 DeepSelect 原生实现 | [S48](#s48) [S35](#s35) |
| `confidence_head_fused_tl` | DFlash confidence prediction | TileLang Ascend | 见第 6 节 dflash 工厂 |
| verification/MTP metadata kernels | 草稿验证、索引、token 与状态准备 | TileLang Ascend | 见第 6 节完整工厂列表 |
| 采样设备图与 host I/O | capture/replay、pinned buffer、stream/event 管理 | Python/torch_npu 兼容 runtime 与 C++/ACL；图内仍执行上述原生/TileLang kernel | [S49](#s49) |

## 6. DeepInfer 内置 Ascend TileLang 工厂完整清单

以下从本次固定提交的 `deepinfer/model_executor/layers/tilelang_ops/asc` 静态解析模块级 `*_tl` 工厂，逐项列出。全部归类为 **TileLang Ascend**。它们是可用实现目录，不保证每次推理均被调用；未启用的功能及替代路径也会出现在列表中。`kv_quant.py` 等仅含共享宏的文件不作为独立工厂计数。后端选择证据：[S21](#s21)。

共 **55 个工厂**。计数不含内部 `@T.prim_func`、共享宏和模板实例。

| 序号 | 模块 | 工厂函数 | 后端 |
|---|---|---|---|
| 1 | [candidate_blocks](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py#L9) | `candidate_block_max_tl` | TileLang Ascend |
| 2 | [candidate_blocks](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py#L230) | `get_candidate_compact_lens_tl` | TileLang Ascend |
| 3 | [candidate_blocks](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py#L283) | `restore_candidate_indices_inplace_tl` | TileLang Ascend |
| 4 | [compress](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/compress.py#L12) | `compress_and_update_state_prefill_tl` | TileLang Ascend |
| 5 | [compress](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/compress.py#L229) | `compress_and_update_state_decode_tl` | TileLang Ascend |
| 6 | [compute_seqlens_k_zos](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/compute_seqlens_k_zos.py#L15) | `compute_seqlens_k_zos_tl` | TileLang Ascend |
| 7 | [cp_compress_plan](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/cp_compress_plan.py#L14) | `cp_compress_plan_tl` | TileLang Ascend |
| 8 | [dflash](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/dflash.py#L14) | `confidence_head_fused_tl` | TileLang Ascend |
| 9 | [dflash](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/dflash.py#L108) | `dflash_input_store_tl` | TileLang Ascend |
| 10 | [dflash_copy](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/dflash_copy.py#L15) | `copy_dflash_decode_input_tl` | TileLang Ascend |
| 11 | [eplb_schedule](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L13) | `eplb_replicate_gain_tl` | TileLang Ascend |
| 12 | [eplb_schedule](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L120) | `eplb_replicate_apply_tl` | TileLang Ascend |
| 13 | [eplb_schedule](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L198) | `eplb_batch_greedy_score_tl` | TileLang Ascend |
| 14 | [eplb_schedule](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L265) | `eplb_batch_greedy_place_tl` | TileLang Ascend |
| 15 | [flash_mla_utils](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/flash_mla_utils.py#L14) | `convert_kv_index_tl` | TileLang Ascend |
| 16 | [fused_sample](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L94) | `fused_sample_tl` | TileLang Ascend |
| 17 | [fused_transform](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py#L663) | `fused_norm_rope_cast_store_kvcache_tl` | TileLang Ascend |
| 18 | [gather](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/gather.py#L16) | `gather_tl` | TileLang Ascend |
| 19 | [gather_engram_tokens_zos](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/gather_engram_tokens_zos.py#L29) | `gather_engram_tokens_zos_tl` | TileLang Ascend |
| 20 | [gather_input_ids_zos](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/gather_input_ids_zos.py#L15) | `gather_input_ids_zos_tl` | TileLang Ascend |
| 21 | [get_kv_index](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/get_kv_index.py#L7) | `load_kv_index_tl` | TileLang Ascend |
| 22 | [get_kv_index](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/get_kv_index.py#L115) | `get_fused_dflash_get_input_tl` | TileLang Ascend |
| 23 | [image_embed_ops](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L17) | `replace_input_embeds_tl` | TileLang Ascend |
| 24 | [image_embed_ops](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L148) | `rgb_pad_to_patches_tl` | TileLang Ascend |
| 25 | [image_embed_ops](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L252) | `batch_downsample_tl` | TileLang Ascend |
| 26 | [image_embed_ops](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L410) | `prepare_image_attn_pos_id_tl` | TileLang Ascend |
| 27 | [kv_index_cat](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_index_cat.py#L9) | `kv_index_cat_tl` | TileLang Ascend |
| 28 | [load_paged_kv_cache](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/load_paged_kv_cache.py#L17) | `load_paged_kv_cache_tl` | TileLang Ascend |
| 29 | [prepare_cp_mirror](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_mirror.py#L15) | `prepare_cp_mirror_tl` | TileLang Ascend |
| 30 | [prepare_cp_mirror](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_mirror.py#L418) | `yoco_cp_boundary_fused_tl` | TileLang Ascend |
| 31 | [prepare_cp_prefill_metadata](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_prefill_metadata.py#L15) | `prepare_cp_prefill_metadata_tl` | TileLang Ascend |
| 32 | [prepare_cp_prefill_metadata](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_prefill_metadata.py#L80) | `prepare_cp_compressed_metadata_tl` | TileLang Ascend |
| 33 | [prepare_prefill_ngram](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_prefill_ngram.py#L15) | `prepare_prefill_ngram_tl` | TileLang Ascend |
| 34 | [prepare_v4_decode_metadata](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py#L15) | `copy_block_tables_tl` | TileLang Ascend |
| 35 | [prepare_v4_decode_metadata](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py#L78) | `prepare_v4_decode_metadata_tl` | TileLang Ascend |
| 36 | [prepare_verification_input](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17) | `prepare_verification_input_tl` | TileLang Ascend |
| 37 | [random_sampling](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/random_sampling.py#L31) | `sampling_debug_config_tl` | TileLang Ascend |
| 38 | [random_sampling](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/random_sampling.py#L75) | `sampling_config_tl` | TileLang Ascend |
| 39 | [random_sampling](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/random_sampling.py#L245) | `random_sampling_tl` | TileLang Ascend |
| 40 | [random_sampling](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/random_sampling.py#L544) | `rejection_sampling_tl` | TileLang Ascend |
| 41 | [sampler](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L17) | `map_lookup_tl` | TileLang Ascend |
| 42 | [sampler](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L99) | `remap_draft_topk_tl` | TileLang Ascend |
| 43 | [sampler](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L232) | `get_accept_result_tl` | TileLang Ascend |
| 44 | [sampler](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L326) | `finalize_sampling_tl` | TileLang Ascend |
| 45 | [schedule_mtp_varlen](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17) | `compute_seqlens_q_by_confidence_rates_tl` | TileLang Ascend |
| 46 | [state_cache](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L8) | `_state_cache_copy_tl` | TileLang Ascend |
| 47 | [state_cache](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L73) | `select_state_slice_tl` | TileLang Ascend |
| 48 | [state_cache](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L90) | `load_state_to_cache_tl` | TileLang Ascend |
| 49 | [store_kv_cache](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py#L25) | `store_kv_cache_tl` | TileLang Ascend |
| 50 | [store_mtp_info](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/store_mtp_info.py#L9) | `store_mtp_info_tl` | TileLang Ascend |
| 51 | [structure_output](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17) | `apply_token_bitmask_tl` | TileLang Ascend |
| 52 | [sum_smaller_probs](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/sum_smaller_probs.py#L15) | `sum_smaller_probs_tl` | TileLang Ascend |
| 53 | [swa_index](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/swa_index.py#L12) | `expand_swa_index_tl` | TileLang Ascend |
| 54 | [swa_index](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/swa_index.py#L69) | `expand_swa_index_remap_tl` | TileLang Ascend |
| 55 | [update_eplb_step](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/update_eplb_step.py#L14) | `update_eplb_step_tl` | TileLang Ascend |

## 7. 关键调用链与可替代路径

### 7.1 普通线性层

```text
BF16 hidden
  → TileKernels per_token_cast 或 Norm 与 cast 融合输出
  → FP8 E4M3 + UE8M0 scale
  → DeepGEMM-Ascend 普通 GEMM
  → 通常 BF16 输出
```

### 7.2 MoE

```text
BF16 hidden → bf16_mega_gate → logical TopK 与物理专家映射
  ├─ 域内且满足 FP8×FP4 条件 → MegaMoE 原生通信计算融合
  └─ 其他已支持路径 → DeepEP dispatch
                      → grouped FP8×FP4 GEMM
                      → SwiGLU 与再量化
                      → grouped GEMM
                      → DeepEP combine，并合并共享专家结果
```

共享专家本身为 FP8 权重，不能把融合 MoE 中所有权重都记作 FP4。NPU 非 MegaMoE Decode dispatch 还有 low_latency 参数分支；实际使用哪条路径须结合拓扑与启动配置。[S15](#s15)

### 7.3 稀疏 Attention

```text
Q LoRA 投影 → Index Q RoPE 与 FP4 量化
Index K BF16 投影 → Index K FP4 cache
  → DeepGEMM MQA logits → DeepSelect TopK
  → 主 Attention 读取选定的主 KV 及 SWA KV
  → FlashMLA 原生 Attention，条件允许时融合 Norm/RoPE/cast
  → WV einsum / WV 与输出投影融合 → hidden
```

Indexer 的 FP4 点积、主 Attention 的 cache 格式、Attention 输出投影的 FP8 是三个不同精度边界。Prefill/Decode 和跨层共享 KV 会改变临时 tensor 及调用次数，但不改变这些格式的含义。

## 8. 适用条件与复现限制

1. **主模型与运行时配置共同决定实际分支。** 投影融合受固定维度、head 数、scale 格式、是否为 Decode 及 AI Core 预算约束；实验接口存在不等于本次部署一定启用。[S14](#s14)
2. **Mega-MHC 与拆分 mHC 是两套后端组合。** 融合用原生 Ascend C/C++，拆分 prenorm 与向量辅助用 TileLang。中间 Engram 干预可能使融合不可用。[S16](#s16) [S36](#s36)
3. **Batch-invariant 有性能取舍。** 投影融合显式检查该开关，确定性模式不能直接套用普通最快路径的性能结论。
4. **Vision epilogue 融合更新不属于 Ascend。** 当前 `supports_fused_linear_backend` 明确要求 GPU；Ascend 视觉路径使用 BF16 GEMM、独立 Norm/SwiGLU 及 torch_npu Attention。[S18](#s18) [S19](#s19)
5. **1 GiB HBM 大页不是 host 透明大页。** KV 的 ACL 大页池与 shared_memory.py 中 host 侧 hugepage/pinned 优化是不同对象。大页容量不足时不能假设自动退回普通页。[S41](#s41)
6. **依赖版本说明须分别读取。** 主仓库与 DeepGEMM-Ascend 要求 CANN 9.3；锁定的 DeepEP-Ascend README 的部分带宽测试基于 CANN 9.2.0 与特定 PoC HDK，不能直接当作相同软件栈的端到端成绩。
7. **DeepEP 支持范围不能替代 DeepInfer 整体支持范围。** 锁定 DeepEP README 将 EP hybrid communication、CPU-backed Engram 和 graph capture 列为不支持。DeepInfer 某些图执行路径使用不同融合通信实现，不能因框架有图执行器就声称 DeepEP 任意模式都可 capture。[S38](#s38)
8. **本报告为静态代码审计。** 具体每 token kernel 次数、算子耗时、带宽与吞吐提升，需要在 950DT 上结合实际 checkpoint、EP/CP 配置与 profiler 验证；目录中的备用/测试 kernel 不视为已执行证明。

## 9. 后续实机验证建议

先记录 checkpoint revision、DeepInfer/子模块 SHA、CANN/torch_npu/HDK、设备拓扑和启动环境变量，再分别采集 Prefill、Decode、DSpark 与视觉输入场景的 profiler trace。重点检查：

- 投影是否实际进入 `v41f_qkv_lora` 与 `v41f_wv_o_proj`，融合前后 launch 数和访存量是否下降。
- MoE 是否进入 MegaMoE，专家重排是否使用 UDMA，以及通信与计算是否重叠。
- WV 中间输出是否为 FP8，KV Cache 是否实际占用 1 GiB HBM 大页池。
- 固定输入下，对比普通、batch-invariant、确定性采样三组结果与性能；记录 DSpark 可变长验证开关。
- 拆分主 Attention、Indexer、TopK、mHC、Engram 与采样耗时，避免将 TopK 优化误计为整个 Attention 的同倍加速。

## 10. Ascend 950 环境搭建与运行步骤

本节提供固定提交的源码部署流程，命令在 **Linux aarch64 的 Ascend 950/950DT 服务器**上执行。本节依据源码整理，未执行设备端编译和端到端推理验证。

部署顺序为：**驱动固件及通信底座 → CANN 开发环境 → Python 3.12 与匹配的 torch_npu → 固定版本算子库和 SHMEM → DeepInfer 扩展 → 模型文件 → 分层运行验证**。

### 10.1 硬件和版本基线

| 层次 | 当前代码要求或固定版本 | 部署时需要确认的内容 |
|---|---|---|
| 主机与 NPU | Linux，aarch64 主机，Ascend 950 NPU；本报告重点为 950DT | 需在目标 950 设备上复验 |
| 驱动与固件 | 与实际 950 板卡、HDK、CANN 和互联拓扑配套 | 主仓库未锁定一个通用驱动版本；按设备厂商的配套表选择 |
| CANN | 主仓库要求 9.3；DeepGEMM-Ascend 要求 9.3.0 toolkit | 包含 Bisheng、Ascend C 头文件、ld.lld、ACL/算子库和通信开发文件 |
| 通信底座 | HCCL、HCOMM、UBMEM/URMA 等，按具体通信路径使用 | 设备支持相应 scale-up 通信域，头文件和动态库完整；单卡张量测试通过不代表通信可用 |
| Python | 3.12 | 使用独立 venv，Python 开发头文件与解释器版本一致 |
| PyTorch | `torch==2.13.0+cpu`，以仓库 requirements 为准 | Ascend 用 CPU PyTorch 加 torch_npu，不需要安装 CUDA 版 PyTorch |
| TorchNPU | `torch-npu==2.13.0` | 与 PyTorch、CANN、Python、aarch64 wheel 和 C++ ABI 同时匹配 |
| 主机编译器 | GCC/G++ >= 13.0，C++20 | 需要可用的 `<format>` 和新 libstdc++；torch 必须启用 CXX11 ABI |
| 构建工具 | Git、CMake、Ninja、setuptools、wheel、setuptools-scm | 固定版本 Python 依赖由仓库安装；bootstrap 工具先准备好 |

仓库版本依据：[S56](#s56) [S57](#s57) [S62](#s62) [S64](#s64)。子模块版本见第 1.1 节。

**需要先解决的版本配套差异。** 截至本次查阅，Ascend 官方 TorchNPU 配套表将 torch_npu 2.13.0 / PyTorch 2.13.0 列为 CANN 9.2.0 组合，而本次 DeepInfer 和 DeepGEMM-Ascend 源码要求 CANN 9.3。由此不能声称公开 PyPI wheel 与任意 9.3 安装包已经完成端到端配套验证。应优先获取设备厂商或项目方确认的 950DT 9.3 开发镜像/软件组合；若公开矩阵尚未覆盖，先完成本节的底层验证，并向厂商确认适配构建。不要仅把 CANN 降到 9.2，或单独升级 torch 到 2.14 来绕过一个报错。[TorchNPU 官方配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)

DeepEP-Ascend README 中的带宽验证另使用 CANN 9.2.0、torch_npu 2.13.0rc1 和特定 PoC HDK；它是子库历史测试组合，不是当前主仓库统一安装锁。HDK 的历史“计划发布日期”也不能作为包已公开可下载的证明。驱动、固件与 CANN 安装包从 [昇腾驱动固件入口](https://www.hiascend.com/hardware/firmware-drivers/commerc) 和 [CANN 下载入口](https://www.hiascend.com/developer/download/cann) 按实际设备选择。

主仓库没有给出适用于所有配置的最小 NPU 数。公开性能用例是 Prefill EP8、Decode EP64，默认 offline 示例为 EP8；这些是参考配置，不是所有 checkpoint 和显存利用率下均可容纳的保证。模型权重、Engram 表、冗余专家、KV 大页、通信 buffer、最大上下文和 batch 都需要计入容量。

### 10.2 系统环境准备

先按平台安装指南准备 950 驱动固件、CANN toolkit、对应芯片的 ops/算子包，以及匹配版本的通信开发组件。若发行版拆分 NNAL 等组件，按该发行版配套要求安装；仅有 runtime 镜像通常不足以编译本项目。确认能找到 `libascendcl`、`libopapi`、`libhccl`、`libhcomm`，以及 DeepEP 构建引用的 `topoaddrinfo` 库和相关头文件。[S62](#s62)

下面以安装了 Python 3.12 的 Ubuntu 24.04 aarch64 为示例；其他发行版使用对应的软件包管理方式。驱动与 CANN 本身不通过下列 apt 命令安装。

```bash
sudo apt-get update
sudo apt-get install -y build-essential gcc-13 g++-13 cmake ninja-build \
    git pkg-config python3.12-dev python3.12-venv

export CC=gcc-13
export CXX=g++-13

uname -m
gcc-13 --version
g++-13 --version
cmake --version
ninja --version
npu-smi info
```

期望架构为 `aarch64`，NPU 被正确识别。驱动安装和重启按设备维护流程进行，不能用 pip 代替。接着加载实际 CANN 安装目录；以下为仓库使用的默认路径，若平台镜像采用 `/usr/local/Ascend/cann` 等其他目录，应修改为实际路径。

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/set_env.sh"
export DEEPINFER_ACCELERATOR=ascend
export TILELANG_DEFAULT_TARGET=ascend

command -v bisheng
command -v ld.lld
test -d "${ASCEND_HOME_PATH}/aarch64-linux/asc/include"
```

`set_env.sh`、Bisheng 和头文件检查通过只证明基础开发环境存在；CANN 的具体版本、ops 包和运行库仍需按安装清单核对。CANN 环境在运行时也要保留，DeepGEMM/DeepEP/TileLang 会在首次遇到形状时 JIT 编译。

### 10.3 Python 依赖清单

顶层 `build.sh` 会执行 `pip install -r requirements-ascend.txt`，它进一步引入 `requirements-dev.txt` 与 `requirements.txt`。因此即使只做推理，按官方构建入口也会安装开发和测试依赖。[S59](#s59) [S56](#s56) [S58](#s58)

| 关键依赖 | 固定版本或来源 | 用途 |
|---|---|---|
| torch | 2.13.0+cpu | PyTorch CPU 主包与 C++ 扩展接口 |
| torch-npu | 2.13.0 | Ascend 设备、图、算子与通信适配 |
| tilelang | 0.1.15 | Ascend TileLang kernel 编译 |
| tile-kernels | Git SHA `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18` | 量化、Norm、mHC、Engram 等 |
| triton | 3.7.1 | 部分 vendor setup 的导入依赖；不代表 NPU kernel 实际用 Triton 执行 |
| apache-tvm-ffi | 0.1.11 | TVM/TileLang FFI |
| torch-c-dlpack-ext | 0.1.5 | Tensor 互操作扩展 |
| transformers / tokenizers | 4.50.0 / 0.21.4 | 模型与 tokenizer 接口 |
| huggingface_hub / safetensors | 0.36.2 / 0.8.0 | 模型下载与权重读取 |
| numpy / scipy | 2.3.5 / 1.17.0 | 数组与数值处理 |
| xgrammar | 0.2.9 | 结构化输出 |
| pybind11 / ninja | 3.0.1 / 1.13.0 | 本地扩展构建 |
| tree-sitter / tree-sitter-cpp | 0.26.0 / 0.23.4 | vendor 构建期 stub 生成 |
| matplotlib | 3.11.2 | sweep Pareto 绘图 |
| fastapi / uvicorn | 0.128.0 / 0.40.0 | runtime profiling HTTP server |

以下是该提交直接列出的其余固定 Python 依赖，部署时仍以仓库 requirements 文件为唯一安装输入，避免人工漏项或漂移：

```text
einops==0.8.2
pillow==11.3.0
posix_ipc==1.3.2
psutil==7.2.2
pytest==8.4.2
requests==2.32.5
sympy==1.14.0
tabulate==0.9.0
tqdm==4.67.3
clang-format==22.1.3
execnet==2.1.2
pybind11-stubgen==2.5.5
pytest-xdist==3.8.0
ruff==0.15.0
```

`setuptools>=77.0.3` 来自主仓库 build-system，`setuptools-scm>=8` 来自 TileKernels 构建元数据。它们和 `wheel` 应先作为构建 bootstrap 准备。CMake 等系统工具与 pip 包是不同层次。[S64](#s64)

### 10.4 建立环境并固定代码

新服务器可以按下面方式下载本报告分析的版本。已经有 checkout 时，先保留本地修改，使用当前合适目录，不必重复 clone。

```bash
mkdir -p "$HOME/work"
cd "$HOME/work"
git clone https://github.com/deepseek-ai/DeepInfer.git
cd DeepInfer
git checkout --detach 700814822b63fd04b73146b7deb346380cd90351
git submodule update --init --recursive

python3.12 -m venv "$HOME/.venvs/deepinfer-950"
source "$HOME/.venvs/deepinfer-950/bin/activate"
python -m pip install --upgrade pip 'setuptools>=77.0.3' wheel 'setuptools-scm>=8'

# 若是新终端，重新执行第 10.2 节 CANN 环境与编译器设置。
export DEEPINFER_ACCELERATOR=ascend
export TILELANG_DEFAULT_TARGET=ascend
python -m pip install -r requirements-ascend.txt
```

requirements 使用 CPU PyTorch wheel 的 find-links 入口。若解析失败，先确认目标 Python、aarch64 wheel 与安装源是否提供**相同要求的版本**。镜像自带 torch 的 local version tag 也可能与 `2.13.0+cpu` 不完全一致；需要按已确认的镜像配套与 CXX11 ABI 处理安装约束，不能仅因基础张量能运行就认定混装后的 vendor 二进制兼容。

基础 NPU 验证在构建 DeepInfer 之前进行：

```bash
python - <<'PY'
import torch
import torch_npu
print('torch:', torch.__version__)
print('torch_npu:', torch_npu.__version__)
print('CXX11 ABI:', torch.compiled_with_cxx11_abi())
assert torch.compiled_with_cxx11_abi(), 'DeepInfer requires CXX11 ABI'
assert torch.npu.is_available()
print('NPU count:', torch.npu.device_count())
torch.npu.set_device(0)
x = torch.ones((128, 128), dtype=torch.bfloat16, device='npu:0')
y = x @ x
torch.npu.synchronize()
torch.testing.assert_close(y.cpu(), torch.full((128, 128), 128, dtype=torch.bfloat16))
print('Basic NPU BF16 matmul passed')
PY
```

### 10.5 构建 SHMEM 和四个算子依赖

正常路径直接执行顶层构建入口：

```bash
export MAX_JOBS=16
set -o pipefail
bash ./build.sh 2>&1 | tee build-ascend950.log
```

内存有限的构建机可降低 `MAX_JOBS`。脚本实际顺序如下：

1. 安装 `requirements-ascend.txt` 及递归 requirements。
2. 执行 `scripts/build_vendor.sh`，初始化子模块。
3. **先构建 cann-shmem，再构建 vendor wheels**。
4. 按顺序构建 DeepSelect、FlashMLA、DeepEP-Ascend、DeepGEMM-Ascend，分别安装为 `deep_select`、`flash_mla`、`deep_ep`、`deep_gemm`。
5. 构建 DeepInfer 的 NPU 主机扩展与 `.asc` 设备对象。

这里必须使用仓库锁定的 SHMEM 分支：脚本拉取 `hicann/shmem` 的 `5d034efc5ea4f7446324c54e0a19b07981121846`，以及 nlohmann/json `9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03`。SHMEM wheel 版本为 `1.7.0+multilink.g5d034efc`，使用 `SOC_TYPE=Ascend950`、`ACLSHMEM_UDMA_SUPPORT=ON` 和 `ACLSHMEM_MULTI_LINK_SUPPORT=ON`。不能用任意 PyPI `cann-shmem` 版本替代这些 EPLB UDMA 所需能力。[S61](#s61)

vendor 脚本对子模块执行递归初始化，DeepJIT、magic_enum、kerutils 等第三方依赖通过相应 gitlink 获取。无需把这些都当作单独 pip 包手工安装。目标构建缓存主要位于 `build/ascend-aarch64/vendor-wheels/`；首次构建需要 GitHub、Python 安装源和 SHMEM 源码的网络访问。离线部署需要预先准备完整源码/子模块、精确版本 wheels，以及模型文件。[S60](#s60)

顶层脚本已处理构建环境与 `--no-build-isolation` 的 vendor 安装细节；不建议在同一环境随手再安装 NVIDIA 版 DeepGEMM/DeepEP 覆盖相同包名。DeepInfer 的本地构建产物放到 `deepinfer/_so/ascend-aarch64/`。当前推荐从仓库根目录运行示例；顶层流程的重点是本地 build，而不是自动提供一个任意工作目录下都可导入的全局安装。[S63](#s63)

只修改主仓库 C++/Ascend 扩展后，可用以下命令做局部重建；修改 vendor、SHMEM 或 Python 锁定依赖后，应重建相应层：

```bash
bash scripts/build.sh build
```

### 10.6 检查导入与自定义算子

从仓库根目录运行，先初始化 DeepInfer 的 NPU 平台适配，再导入各算子包。下面既验证 wheel 可导入，也实际运行一个自定义 BF16 GEMM：

```bash
export DEEPINFER_ACCELERATOR=ascend
export TILELANG_DEFAULT_TARGET=ascend
export CUDA_VISIBLE_DEVICES=0
export ASCEND_RT_VISIBLE_DEVICES=0

python - <<'PY'
from deepinfer import PLATFORM
assert PLATFORM.is_npu
import torch
import deepinfer._C
import deep_gemm
import deep_ep
import deep_select
import flash_mla
import tilelang
import tile_kernels

print('platform:', PLATFORM.enum)
for m in (deep_gemm, deep_ep, deep_select, flash_mla, tilelang, tile_kernels):
    print(m.__name__, m.__file__)
a = torch.ones((128, 128), dtype=torch.bfloat16, device='npu:0')
b = torch.ones_like(a)
d = torch.empty_like(a)
deep_gemm.bf16_gemm_nt(a, b, d)
torch.npu.synchronize()
torch.testing.assert_close(d.cpu(), torch.full((128, 128), 128, dtype=torch.bfloat16))
print('Vendor imports and DeepGEMM-Ascend BF16 kernel passed')
PY
```

`CUDA_VISIBLE_DEVICES` 与 `ASCEND_RT_VISIBLE_DEVICES` 必须一致；这是当前兼容层的显式检查。平台还会设置 `pinned_mem_register:True`，它与 `pinned_mem_register:False` 或 `pin_memory_expandable_segments:True` 冲突。不要从其他项目直接继承互斥的 `PYTORCH_NPU_ALLOC_CONF`。[S65](#s65)

以上测试不加载模型，也不证明所有 FP4/FP8、Attention 或分布式路径已通过。后续再用真实模型触发这些算子，并保留版本和错误日志。

### 10.7 模型文件准备

默认 checkpoint 为 `deepseek-ai/DeepSeek-V4.1-Flash-1017`。完整 HF 目录应包含 `config.json`、tokenizer 文件、safetensors 索引和所有权重分片，包括 Engram 与视觉相关文件；只复制 config 不能完成加载。下载前确认模型存储空间及访问权限。以下目录是服务器示例，请替换为有写权限的模型盘路径。

```bash
python - <<'PY'
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
repo = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
revision = HfApi().model_info(repo).sha
model_dir = Path('/data/models/DeepSeek-V4.1-Flash-1017')
snapshot_download(repo_id=repo, revision=revision, local_dir=str(model_dir))
(model_dir / 'deepinfer_model_revision.txt').write_text(revision + '\n')
print('Model revision:', revision)
print('Model directory:', model_dir)
PY

export DEEPINFER_HF_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
```

这会记录本次下载的 HF revision，避免用随时间更新的 main 做不受控对比。`DEEPINFER_HF_MODEL_DIR` 只覆盖默认模型 ID 的本地位置；显式 `--model_name /path/to/model` 优先。加载器会校验模型结构与权重量化配置。[S70](#s70)

### 10.8 单节点端到端验证

以下以同一受支持通信域内 8 张 950 为参考，前提是模型与 buffer 的总容量能够容纳。示例使用项目自带进程启动器，**不要再用 `torchrun --nproc_per_node=8` 包住这条 offline 命令**。[S66](#s66) [S67](#s67)

```bash
export WORLD_SIZE=1
export RANK=0
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export DEEPINFER_ACCELERATOR=ascend
export TILELANG_DEFAULT_TARGET=ascend
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 第一轮先检查基础模型路径，关闭推测解码和专家动态重排。
export DEEPINFER_USE_NEXTN_DECODE=0
export DEEPINFER_ENABLE_MTP_VARLEN=0
export DEEPINFER_BATCH_INVARIANT=1
python examples/offline_inference.py --ep 8 --cp 1 --dp 8 --disable_eplb
```

确认模型完成加载并输出样本，再验证草稿模型和 EPLB：

```bash
export DEEPINFER_USE_NEXTN_DECODE=5
export DEEPINFER_ENABLE_MTP_VARLEN=0
python examples/offline_inference.py --ep 8 --cp 1 --dp 8
```

offline 样本也包含图像，因此首次运行会编译视觉 kernel。仓库说明首次 Ascend 启动可能花费超过 20 分钟编译模型和图像算子；不能把持续编译误判成死锁，应结合日志与进程状态判断。Bisheng、CANN 库和 JIT 缓存目录在运行时必须可用。[S68](#s68)

官方短 PPL 回归的 Ascend 基线使用 EP16/CP8/DP2。上面的 EP8/CP1 运行是部署连通性验证，不等价于该基线；不能用不同拓扑直接比较精确 fingerprint，也不应为了让测试通过覆盖已有 golden。

### 10.9 多节点通信与显存检查

同一作业各节点需要一致的模型 revision、主仓库和子模块版本、CANN/torch_npu、算子 wheels 与量化配置。节点间同时需要主机 rendezvous 网络和所选 NPU 互联路径；普通 TCP 能连通不能证明 UBMEM/URMA 已正确配置。先验证平台的 HCCL 通信，再验证 DeepEP/MegaMoE 路径。

本项目 examples 的 `WORLD_SIZE`/`RANK` 表示**节点数/节点编号**，不是外部 torchrun 的全部设备进程数。例如 8 个节点、每节点 8 张卡做 EP64，应在每个节点各启动一次相同的示例命令，分别设置 `WORLD_SIZE=8`、`RANK=0..7`、一致可达的 `MASTER_ADDR` 和 `MASTER_PORT`，可见设备列表仍为本节点的 `0..7`。不要把 rank 编号和设备数量混在一起。[S67](#s67)

主机初始化地址不是简单地直接使用 MASTER_PORT：当前 `get_distributed_init_method` 生成的端口为 `MASTER_PORT - 50 + engine_group_rank`；并发作业和多节点网络配置应覆盖实际使用的端口，sweep 还会按扫描点递增 MASTER_PORT。[S72](#s72)

缓存与容量要检查两个维度：普通可用 HBM，以及 `ACL_HBM_MEM_HUGE1G` 池的可用容量。当前主 KV 的分配要求 1 GiB HBM 大页，不能把 `npu-smi` 的总空闲显存等同于大页池容量，也不能假定分配失败时自动退回小页。Engram 在当前 NPU 路径不能 CPU offload。

### 10.10 跑 benchmark 与 sweeps

先跑一个较短上下文和较小 batch 的功能性 benchmark；它仍会执行初始化和 warmup，不用于和 128k 公布结果直接比较：

```bash
export DEEPINFER_USE_NEXTN_DECODE=0
export DEEPINFER_ENABLE_MTP_VARLEN=0
export DEEPINFER_BATCH_INVARIANT=0
python examples/benchmark.py --ep 8 --cp 1 \
    --context_length 4096 --non_cached_tokens 2048 \
    --prefill_batch_size 4096 --decode_num_requests 8 --max_model_len 8192
```

然后按服务器容量运行 Prefill sweep。以下复用仓库的 128k EP8 用例；并行环境变量按第 10.8 节设置：

```bash
DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32 \
bash examples/sweep/run_sweep.sh prefill npu-prefill-128k 131072 \
    --sweep_values 2048 4096 8192 16384 32768 \
    --ep 8 --cp 1 --non_cached_tokens 4096 --decode_num_requests 64
```

官方 Decode sweep 使用 EP64，应在同一 scale-up 域的所有参与节点运行，而不是在只有 8 张卡的节点上直接设置 `--ep 64`：

```bash
DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=64 \
bash examples/sweep/run_sweep.sh decode npu-decode-128k 131072 3 0.75 \
    --sweep_values 8 16 32 64 128 256 \
    --ep 64 --cp 1 --yoco_clip 0 --prefill_batch_size 32768
```

脚本强制 `DEEPINFER_ENABLE_MTP_VARLEN=0`，关闭扫描点 profiler，并扫描 batch。Decode 绘图的 `0.75` 是假设的接受率，不是运行时测得值；results 和图保存到 `sweeps/<tag>/`，每次使用新 tag。[S69](#s69)

**sweeps 默认主 KV 是 FP4。** 脚本不覆盖 `use_fp4_sparse_kv`，继承默认 HF 配置的 True；SWA 保持 MXFP8，Index Q/K 为 FP4+UE8M0。自定义模型目录可以改变主 KV 配置，因此要保留启动日志中的 `Main KV: FP4` 或 `Main KV: MXFP8`。当前 benchmark JSON 的配置记录未显式包含该 KV dtype 字段，单凭 sweep tag 不能证明具体格式。[S71](#s71)

### 10.11 常见问题定位

| 现象 | 优先检查 | 处理方向 |
|---|---|---|
| 找不到 torch/torch_npu 固定版本 wheel | Python 3.12、aarch64 标签、源是否完整、local version tag | 使用对应软件栈提供的 wheel；不要静默降级核心包 |
| torch_npu 可导入但 NPU 不可用 | 驱动、设备权限、CANN、进程设备可见性 | 先通过第 10.4 节基础 BF16 测试 |
| `bisheng compiler not found` | CANN 是否为开发包，PATH 与 set_env.sh | 安装完整 toolkit 并重新加载环境 |
| `<format>` 或 CXX11 ABI 报错 | G++/libstdc++ 版本，实际 CC/CXX，torch ABI | 使用 GCC >=13 的完整工具链，并确认 ABI=True |
| 缺 `hcomm` / `hccl_fwk` / `opapi` / `topoaddrinfo` | CANN/通信包与动态库查找路径 | 补齐匹配开发组件；重新构建依赖该库的扩展 |
| 缺 `libshmem.so` 或 UDMA/QP API | 是否执行了固定版 build_shmem.sh | 通过 vendor 构建生成 multilink SHMEM；自定义安装才设置 `DEEPINFER_SHMEM_ROOT` |
| 找不到 `deepinfer._C` | 是否成功完成主扩展构建、产物目录和运行 cwd | 在仓库根目录重建 `scripts/build.sh build` 并检查 `.so` |
| 原生 kernel 变成 CUDA 编译错误 | 平台环境和 TileLang target；是否被其他项目环境污染 | 保持 DEEPINFER_ACCELERATOR=ascend 与 TILELANG_DEFAULT_TARGET=ascend |
| 两套可见设备变量冲突 | CUDA_VISIBLE_DEVICES 与 ASCEND_RT_VISIBLE_DEVICES | 在 import torch_npu/DeepInfer 之前设置相同列表 |
| 大页分配失败或初始化 OOM | 1 GiB HBM 大页池、Engram、冗余专家和通信 buffer | 校验池容量和实际配置，降低上下文/batch 或调整并行规模；按厂商方式配置大页 |
| 分布式初始化超时 | 每节点 rank、节点数、master 地址、端口、通信域与 URMA | 分层验证主机网络、HCCL，再检查专用通信路径和固件 |
| 首次启动长时间无生成输出 | JIT 编译日志、CPU 负载、缓存与磁盘权限 | 保留首次编译时间；已完成编译后再衡量稳态性能 |

排障时可临时打开下列变量，定位完成后关闭同步执行再跑性能测试：

```bash
export ASCEND_LAUNCH_BLOCKING=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1
```

最终保留 `git rev-parse HEAD`、`git submodule status --recursive`、`python -m pip freeze`、CANN/驱动/固件清单、模型 revision、启动命令与完整日志，作为“这套环境已经跑通”的复现记录。本文的安装命令和代码片段经过静态检查，尚未在 950 服务器执行，运行成功需要以上分层验证共同确认。

## 11. 源码证据索引

以下链接固定到分析提交。vendor 链接指向对应子模块提交。TileKernels 使用 requirements 锁定版本，源码仅为本次核对下载，不是额外安装到 Python 环境。

<a id="s01"></a>
**S01** [deepinfer/hugging_face/config.py:259](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/hugging_face/config.py#L259)

<a id="s02"></a>
**S02** [deepinfer/model_executor/models/v4_modules/containers.py:113](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/containers.py#L113)

<a id="s03"></a>
**S03** [deepinfer/model_executor/models/v4_modules/containers.py:72](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/containers.py#L72)

<a id="s04"></a>
**S04** [deepinfer/model_executor/layers/linear.py:17](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/linear.py#L17)

<a id="s05"></a>
**S05** [deepinfer/model_executor/models/v4_modules/mla_attn.py:26](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mla_attn.py#L26)

<a id="s06"></a>
**S06** [deepinfer/model_executor/models/v4_modules/mla_attn.py:100](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mla_attn.py#L100)

<a id="s07"></a>
**S07** [deepinfer/model_executor/models/v4_modules/moe.py:24](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/moe.py#L24)

<a id="s08"></a>
**S08** [deepinfer/model_executor/models/v4_modules/heads.py:15](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/heads.py#L15)

<a id="s09"></a>
**S09** [deepinfer/model_executor/models/v4_modules/hc_blocks.py:18](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc_blocks.py#L18)

<a id="s10"></a>
**S10** [deepinfer/model_executor/models/v4_modules/engram_parameters.py:16](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram_parameters.py#L16)

<a id="s11"></a>
**S11** [deepinfer/model_executor/layers/tilelang_ops/cache_common.py:95](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95)

<a id="s12"></a>
**S12** [deepinfer/model_executor/model_metadata_utils.py:37](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/model_metadata_utils.py#L37)

<a id="s13"></a>
**S13** [deepinfer/model_executor/models/v4_modules/attn.py:91](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L91)

<a id="s14"></a>
**S14** [deepinfer/model_executor/models/v4_modules/v41f_projections.py:23](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L23)

<a id="s15"></a>
**S15** [deepinfer/model_executor/models/v4_modules/mlp.py:183](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L183)

<a id="s16"></a>
**S16** [deepinfer/model_executor/models/v4_modules/hc.py:220](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220)

<a id="s17"></a>
**S17** [deepinfer/model_executor/models/vision_encoder/vit.py:43](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/vision_encoder/vit.py#L43)

<a id="s18"></a>
**S18** [deepinfer/model_executor/models/vision_encoder/fused_linear.py:10](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/vision_encoder/fused_linear.py#L10)

<a id="s19"></a>
**S19** [deepinfer/npu_ops/vit_attn.py:20](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/npu_ops/vit_attn.py#L20)

<a id="s20"></a>
**S20** [deepinfer/platform.py:90](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L90)

<a id="s21"></a>
**S21** [deepinfer/model_executor/layers/tilelang_ops/ops.py:18](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/ops.py#L18)

<a id="s22"></a>
**S22** [scripts/build_vendor.sh:14](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L14)

<a id="s23"></a>
**S23** [vendor/DeepGEMM-Ascend/deep_gemm/__init__.py:44](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/__init__.py#L44)

<a id="s24"></a>
**S24** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_gemm.hpp:1](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/fp8_gemm.hpp#L1)

<a id="s25"></a>
**S25** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_dequant_gemm.hpp:1](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/fp8_dequant_gemm.hpp#L1)

<a id="s26"></a>
**S26** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/bf16_gemm.hpp:1](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/bf16_gemm.hpp#L1)

<a id="s27"></a>
**S27** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mega_gate.hpp:1](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_gate.hpp#L1)

<a id="s28"></a>
**S28** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mega_mhc.hpp:17](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp#L17)

<a id="s29"></a>
**S29** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mega_moe.hpp:1](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp#L1)

<a id="s30"></a>
**S30** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mqa_logits.hpp:1](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mqa_logits.hpp#L1)

<a id="s31"></a>
**S31** [vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/paged_sparse_mqa_logits.hpp:1](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/paged_sparse_mqa_logits.hpp#L1)

<a id="s32"></a>
**S32** [vendor/FlashMLA/csrc/ascend_kernels/prefill/sparse/kernel_body.h:8](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L8)

<a id="s33"></a>
**S33** [vendor/FlashMLA/csrc/ascend_kernels/prefill/sparse/kernel.h:8](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/kernel.h#L8)

<a id="s34"></a>
**S34** [vendor/DeepSelect/csrc/ascend_kernels/bf16/kernel_body.h:16](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/ascend_kernels/bf16/kernel_body.h#L16)

<a id="s35"></a>
**S35** [vendor/DeepSelect/csrc/ascend_kernels/fp32/kernel_body.h:1](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/ascend_kernels/fp32/kernel_body.h#L1)

<a id="s36"></a>
**S36** [vendor/DeepGEMM-Ascend/deep_gemm/tilelang_ops/hc_prenorm.py:33](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/tilelang_ops/hc_prenorm.py#L33)

<a id="s37"></a>
**S37** [vendor/DeepEP-Ascend/deep_ep/include/deep_ep/impls/ep/dispatch.hpp:5](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L5)

<a id="s38"></a>
**S38** [vendor/DeepEP-Ascend/README.md:83](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/README.md#L83)

<a id="s39"></a>
**S39** [csrc/eplb/asc/udma_copy.asc:18](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18)

<a id="s40"></a>
**S40** [csrc/eplb/asc/udma_copy.cpp:52](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52)

<a id="s41"></a>
**S41** [csrc/asc_utils.cpp:90](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L90)

<a id="s42"></a>
**S42** [deepinfer/model_executor/layers/sampler_utils.py:19](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/sampler_utils.py#L19)

<a id="s43"></a>
**S43** [tile_kernels/quant/norm_forward_asc.py:32](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/norm_forward_asc.py#L32)

<a id="s44"></a>
**S44** [tile_kernels/quant/per_token_cast_asc.py:12](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_token_cast_asc.py#L12)

<a id="s45"></a>
**S45** [tile_kernels/quant/swiglu_forward_asc.py:11](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_forward_asc.py#L11)

<a id="s46"></a>
**S46** [deepinfer/model_executor/models/v4_modules/mhc_ops.py:6](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mhc_ops.py#L6)

<a id="s47"></a>
**S47** [deepinfer/model_executor/models/v4_modules/engram.py:111](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L111)

<a id="s48"></a>
**S48** [deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py:94](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L94)

<a id="s49"></a>
**S49** [deepinfer/worker/target_sampling_cuda_graph_runner.py:33](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L33)

<a id="s50"></a>
**S50** [README.md:48](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L48)

<a id="s51"></a>
**S51** [deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py#L1)

<a id="s52"></a>
**S52** [deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py#L1)

<a id="s53"></a>
**S53** [deepinfer/model_executor/layers/tilelang_ops/asc/compress.py:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/compress.py#L1)

<a id="s54"></a>
**S54** [deepinfer/model_executor/models/v4_modules/index_attn.py:85](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/index_attn.py#L85)

<a id="s55"></a>
**S55** [配置中 mxfp4 与 mxfp8 的映射 config.py:305](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/hugging_face/config.py#L305)

<a id="s56"></a>
**S56** [requirements-ascend.txt:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/requirements-ascend.txt#L1)

<a id="s57"></a>
**S57** [requirements.txt:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/requirements.txt#L1)

<a id="s58"></a>
**S58** [requirements-dev.txt:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/requirements-dev.txt#L1)

<a id="s59"></a>
**S59** [build.sh:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/build.sh#L1)

<a id="s60"></a>
**S60** [scripts/build_vendor.sh:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L1)

<a id="s61"></a>
**S61** [scripts/build_shmem.sh:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L1)

<a id="s62"></a>
**S62** [setup.py:53](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/setup.py#L53)

<a id="s63"></a>
**S63** [scripts/build.sh:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build.sh#L1)

<a id="s64"></a>
**S64** [pyproject.toml:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/pyproject.toml#L1)

<a id="s65"></a>
**S65** [deepinfer/platform.py:88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L88)

<a id="s66"></a>
**S66** [examples/offline_inference.py:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L1)

<a id="s67"></a>
**S67** [examples/_launch.py:58](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/_launch.py#L58)

<a id="s68"></a>
**S68** [examples/README.md:15](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L15)

<a id="s69"></a>
**S69** [examples/sweep/run_sweep.sh:1](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/sweep/run_sweep.sh#L1)

<a id="s70"></a>
**S70** [examples/_config.py:32](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/_config.py#L32)

<a id="s71"></a>
**S71** [deepinfer/model_executor/models/deepseek.py:504](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/deepseek.py#L504)

<a id="s72"></a>
**S72** [deepinfer/utils.py:248](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/utils.py#L248)
