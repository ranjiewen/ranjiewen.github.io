---
title: Triton 算子地图与 Ascend 迁移参考
sidebar:
  label: Triton 算子地图与 Ascend 迁移
  order: 2
---

2026-12-16 · 21 个外部仓库与本地 sgl-kernel-npu

本文迁移自 `sgl-kernel-npu/docs/triton-repositories.zh.md`。初次接触昇腾后端，可先读 [Triton Ascend 入门](/kernel-optimization/triton/ascend/)。

**优先阅读**　做 GatedDeltaNet（GDN）先对照 FLA 的 Ascend 后端实现与 vLLM-Ascend 的推理流程。做 Mamba 单步解码先读 selective_state_update，做通用归约先读 FlagGems。训练融合可直接参考 Liger-Kernel 的 Ascend 后端。

## 阅读口径

- 下表列出代表性算子族。点击仓库名查看固定提交，逐仓分析中的链接直达该提交的源码。Triton Kernels 归入 triton-lang/triton，TorchInductor 归入 pytorch/pytorch。
- 前 11 个项目按公开文件树定位，后 10 个项目在源码包中匹配 Triton 导入或 JIT 装饰器后筛选。链接包含内核、调用封装、模板和示例。文件匹配不能证明每个函数都由 Triton 编写，也不能证明默认启用。
- 这是静态调研，未逐函数审计或实测速度。下文的迁移建议是验证方向。算子、源文件和设备内核并非一一对应，不能按文件数推算性能或覆盖率。

## 仓库速查

| 仓库快照 | 使用方式 | 代表算子或工作负载 |
|---|---|---|
| [triton-lang/triton](https://github.com/triton-lang/triton/tree/957fe92afcfb25412ac09ffb2a7aed7ae1911f33) | 教程与算子库 | 向量加、Softmax、Dropout、LayerNorm、融合 Attention、分组与常驻 GEMM |
| [flagos-ai/FlagGems](https://github.com/flagos-ai/FlagGems/tree/19fb17a1465307cc3fe55a161857f1aa6ab96ac2) | 通用算子库 | 逐元素加法、求和、Softmax、Gather、TopK、矩阵乘、RMSNorm |
| [sgl-project/sglang](https://github.com/sgl-project/sglang/tree/c1afbba7d9a2711c2327c6a013842196f9ed14dd) | 推理 | Extend、Decode、Flash Attention、GELU 乘法融合、SiLU 乘法与分块量化 |
| [vllm-project/vllm](https://github.com/vllm-project/vllm/tree/b85b9a354f10fc43287152a924befa03cb1fd180) | 推理 | 统一 Attention、Triton MoE、专家负载均衡、MoE LoRA 与 FP8 变体 |
| [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention/tree/f500f05a460793ac55365dc55fb587ef2f95cdab) | 线性注意力 | Gated Delta Rule 块内计算、WY 前反向、门控、因果卷积、L2Norm、RoPE、融合线性层与交叉熵 |
| [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel/tree/b7d2917956cfdd0a5a047c472506cecc9f61b86b) | 训练融合 | RMSNorm、LayerNorm、SwiGLU、RoPE、交叉熵、融合线性层与交叉熵 |
| [triton-lang/triton-ascend](https://github.com/triton-lang/triton-ascend/tree/403a9be60872bd33f6f2b42dac4c1a3bc79417d4) | 编译器与教程 | 向量加、融合 Softmax、Matmul、LayerNorm、融合 Attention、Grouped GEMM、二维 Gather |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend/tree/394f8c79a64a20a109255ebba81d41a431b1424e) | NPU 推理 | SwiGLU 量化、槽位映射、批量复制、GDN 门控、块内 KKT、三角求解、状态更新、输出计算 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/tree/4399d10e3ec6001b596dd5d893706bab79dd60f5) | 编译生成 | 逐元素融合、归约、矩阵乘模板、FlexAttention |
| [facebookresearch/xformers](https://github.com/facebookresearch/xformers/tree/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1) | 混合后端 | Split-K Attention、带填充的 RoPE、RMSNorm、分块矩阵乘、索引选取拼接、缩放索引加 |
| [unslothai/unsloth](https://github.com/unslothai/unsloth/tree/5566d9425db9fdd5296d868124eeb61377ae8a88) | 微调 | 交叉熵、GeGLU、SwiGLU、RoPE、残差加与 RMSNorm、FP4 量化 |
| [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes/tree/43bbf8bdef94f0120dba1a7180fd4baa9e077f04) | 低精度后端 | 4 bit 量化相关操作、8 bit 量化、优化器更新 |
| [state-spaces/mamba](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa) | 状态空间模型 | 分块 BMM、Chunk Scan、块状态计算、跨块状态传递、单步状态更新、LayerNorm |
| [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/tree/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd) | 混合后端 | Triton Attention 参考实现、旋转位置编码、LayerNorm、交叉熵、Linear、MLP |
| [databricks/megablocks](https://github.com/databricks/megablocks/tree/952db33d6eac334d22c61e47a0d5d41446298784) | 稀疏 MoE | 专家路由后的 Gather、Scatter、带填充的数据重排 |
| [pytorch-labs/tritonbench](https://github.com/pytorch-labs/tritonbench/tree/faa6cf5c4dabbb47ba78999b200b095fd2287a64) | 性能评测 | AddMM、混合类型 GEMM、Flash Attention、Decode Attention、交叉熵 |
| [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles/tree/4d794abed02292081500ebf4b1e35cd5fc5fb019) | 教学练习 | 向量加、外积、归约、Softmax、矩阵计算练习 |
| [Ascend/pytorch](https://github.com/Ascend/pytorch/tree/4b1593782804fb082890e876fe1d054ed55b3261) | NPU 编译集成 | Inductor Triton 代码生成、组合内核、FlexAttention 模板、多切片拼接 |
| [Ascend/MindSpeed](https://github.com/Ascend/MindSpeed/tree/448b3ec1300710a9b60a6ffb79c828b8f38b1465) | NPU 训练 | BNSD Attention、BF16 Indexer、融合 Norm 与 Gate、mHC 前后处理 BMM、Sinkhorn |
| [Ascend/MindSpeed-LLM](https://github.com/Ascend/MindSpeed-LLM/tree/2355c3aa2460e12424ba67048865db159d3034a1) | NPU 模型集成 | 门控 LayerNorm、带限幅的 SwiGLU、mHC 前处理、Bias 与 SwiGLU 融合入口 |
| [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1) | 生成代码评测 | Triton 加法示例、候选代码检查与精度评测 |

## 逐仓分析与源码入口

### 1. triton-lang/triton

**教程与算子库**　向量加、Softmax、Dropout、LayerNorm、融合 Attention、分组与常驻 GEMM。

先看矩阵分块和访存顺序，再看 Attention 如何逐块更新最大值与归一化分母。triton_kernels 是同仓子目录，适合继续读矩阵乘的实际封装。

[02-fused-softmax.py](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/02-fused-softmax.py) · [03-matrix-multiplication.py](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/03-matrix-multiplication.py) · [06-fused-attention.py](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/06-fused-attention.py) · [08-grouped-gemm.py](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/08-grouped-gemm.py) · [09-persistent-matmul.py](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/09-persistent-matmul.py) · [matmul.py](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/triton_kernels/triton_kernels/matmul.py)

### 2. flagos-ai/FlagGems

**通用算子库**　逐元素加法、求和、Softmax、Gather、TopK、矩阵乘、RMSNorm。

用同一输入对比逐元素、归约和索引三类实现。迁移时分别检查广播步长、累加精度和非连续读取。

[add.py](https://github.com/flagos-ai/FlagGems/blob/19fb17a1465307cc3fe55a161857f1aa6ab96ac2/src/flag_gems/ops/add.py) · [sum.py](https://github.com/flagos-ai/FlagGems/blob/19fb17a1465307cc3fe55a161857f1aa6ab96ac2/src/flag_gems/ops/sum.py) · [softmax.py](https://github.com/flagos-ai/FlagGems/blob/19fb17a1465307cc3fe55a161857f1aa6ab96ac2/src/flag_gems/ops/softmax.py) · [gather.py](https://github.com/flagos-ai/FlagGems/blob/19fb17a1465307cc3fe55a161857f1aa6ab96ac2/src/flag_gems/ops/gather.py) · [topk.py](https://github.com/flagos-ai/FlagGems/blob/19fb17a1465307cc3fe55a161857f1aa6ab96ac2/src/flag_gems/ops/topk.py) · [mm.py](https://github.com/flagos-ai/FlagGems/blob/19fb17a1465307cc3fe55a161857f1aa6ab96ac2/src/flag_gems/ops/mm.py) · [rms_norm.py](https://github.com/flagos-ai/FlagGems/blob/19fb17a1465307cc3fe55a161857f1aa6ab96ac2/src/flag_gems/ops/rms_norm.py)

### 3. sgl-project/sglang

**推理**　Extend、Decode、Flash Attention、GELU 乘法融合、SiLU 乘法与分块量化。

Extend 需要处理已有前缀和新增查询，Decode 则要在查询很少时利用长 KV 序列。先看后端选择，再比较分段计算与合并开销。

[triton_backend.py](https://github.com/sgl-project/sglang/blob/c1afbba7d9a2711c2327c6a013842196f9ed14dd/python/sglang/srt/layers/attention/triton_backend.py) · [extend_attention.py](https://github.com/sgl-project/sglang/blob/c1afbba7d9a2711c2327c6a013842196f9ed14dd/python/sglang/kernels/ops/attention/extend_attention.py) · [decode_attention.py](https://github.com/sgl-project/sglang/blob/c1afbba7d9a2711c2327c6a013842196f9ed14dd/python/sglang/kernels/ops/attention/decode_attention.py) · [flash_attention.py](https://github.com/sgl-project/sglang/blob/c1afbba7d9a2711c2327c6a013842196f9ed14dd/python/sglang/kernels/ops/attention/flash_attention.py) · [gelu_and_mul_triton.py](https://github.com/sgl-project/sglang/blob/c1afbba7d9a2711c2327c6a013842196f9ed14dd/python/sglang/kernels/ops/activation/gelu_and_mul_triton.py) · [silu_and_mul_block_quant.py](https://github.com/sgl-project/sglang/blob/c1afbba7d9a2711c2327c6a013842196f9ed14dd/python/sglang/kernels/ops/activation/silu_and_mul_block_quant.py)

### 4. vllm-project/vllm

**推理**　统一 Attention、Triton MoE、专家负载均衡、MoE LoRA 与 FP8 变体。

对比普通专家路径与 LoRA 路径的 token 索引和权重布局。专家数相同也要分别测路由均匀与高度倾斜的情况。

[triton_unified_attention.py](https://github.com/vllm-project/vllm/blob/b85b9a354f10fc43287152a924befa03cb1fd180/vllm/v1/attention/ops/triton_unified_attention.py) · [triton_moe.py](https://github.com/vllm-project/vllm/blob/b85b9a354f10fc43287152a924befa03cb1fd180/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) · [eplb_triton.py](https://github.com/vllm-project/vllm/blob/b85b9a354f10fc43287152a924befa03cb1fd180/vllm/model_executor/layers/fused_moe/eplb_triton.py) · [fused_moe_lora_op.py](https://github.com/vllm-project/vllm/blob/b85b9a354f10fc43287152a924befa03cb1fd180/vllm/lora/ops/triton_ops/fused_moe_lora_op.py) · [fused_moe_lora_fp8_op.py](https://github.com/vllm-project/vllm/blob/b85b9a354f10fc43287152a924befa03cb1fd180/vllm/lora/ops/triton_ops/fused_moe_lora_fp8_op.py)

### 5. fla-org/flash-linear-attention

**线性注意力**　Gated Delta Rule 块内计算、WY 前反向、门控、因果卷积、L2Norm、RoPE、融合线性层与交叉熵。

已有 Ascend 专用文件。优先对照块内依赖与 WY 中间量，再核对分块边界处的状态和梯度，便于定位长序列误差。

[chunk_fwd_intra.py](https://github.com/fla-org/flash-linear-attention/blob/f500f05a460793ac55365dc55fb587ef2f95cdab/fla/ops/gated_delta_rule/backends/triton_ascend/chunk_fwd_intra.py) · [chunk_fwd_wy.py](https://github.com/fla-org/flash-linear-attention/blob/f500f05a460793ac55365dc55fb587ef2f95cdab/fla/ops/gated_delta_rule/backends/triton_ascend/chunk_fwd_wy.py) · [chunk_bwd_wy.py](https://github.com/fla-org/flash-linear-attention/blob/f500f05a460793ac55365dc55fb587ef2f95cdab/fla/ops/gated_delta_rule/backends/triton_ascend/chunk_bwd_wy.py) · [triton_ascend.py](https://github.com/fla-org/flash-linear-attention/blob/f500f05a460793ac55365dc55fb587ef2f95cdab/fla/modules/causal_conv1d/backends/triton_ascend.py) · [l2norm.py](https://github.com/fla-org/flash-linear-attention/blob/f500f05a460793ac55365dc55fb587ef2f95cdab/fla/modules/norm/triton_ascend/l2norm.py) · [triton_ascend.py](https://github.com/fla-org/flash-linear-attention/blob/f500f05a460793ac55365dc55fb587ef2f95cdab/fla/modules/rotary/triton_ascend.py) · [triton_ascend.py](https://github.com/fla-org/flash-linear-attention/blob/f500f05a460793ac55365dc55fb587ef2f95cdab/fla/modules/fused_linear_cross_entropy/triton_ascend.py)

### 6. linkedin/Liger-Kernel

**训练融合**　RMSNorm、LayerNorm、SwiGLU、RoPE、交叉熵、融合线性层与交叉熵。

重点看大词表如何分批处理 logits 以降低峰值内存。比较通用实现和 Ascend 专用入口时，同时测反向传播和忽略标签。

[rms_norm.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/backends/_ascend/ops/rms_norm.py) · [swiglu.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/backends/_ascend/ops/swiglu.py) · [rope.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/backends/_ascend/ops/rope.py) · [layer_norm.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/backends/_ascend/layer_norm.py) · [cross_entropy.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/backends/_ascend/cross_entropy.py) · [fused_linear_cross_entropy.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/backends/_ascend/fused_linear_cross_entropy.py)

### 7. triton-lang/triton-ascend

**编译器与教程**　向量加、融合 Softmax、Matmul、LayerNorm、融合 Attention、Grouped GEMM、二维 Gather。

用同名教程与上游对照，检查目标芯片的分块、临时存储与访存。教程可用于最小复现，不能据此断定生产性能。

[01-vector-add.py](https://github.com/triton-lang/triton-ascend/blob/403a9be60872bd33f6f2b42dac4c1a3bc79417d4/third_party/ascend/tutorials/01-vector-add.py) · [02-fused-softmax.py](https://github.com/triton-lang/triton-ascend/blob/403a9be60872bd33f6f2b42dac4c1a3bc79417d4/third_party/ascend/tutorials/02-fused-softmax.py) · [03-matrix-multiplication.py](https://github.com/triton-lang/triton-ascend/blob/403a9be60872bd33f6f2b42dac4c1a3bc79417d4/third_party/ascend/tutorials/03-matrix-multiplication.py) · [05-layer-norm.py](https://github.com/triton-lang/triton-ascend/blob/403a9be60872bd33f6f2b42dac4c1a3bc79417d4/third_party/ascend/tutorials/05-layer-norm.py) · [06-fused-attention.py](https://github.com/triton-lang/triton-ascend/blob/403a9be60872bd33f6f2b42dac4c1a3bc79417d4/third_party/ascend/tutorials/06-fused-attention.py) · [08-grouped-gemm.py](https://github.com/triton-lang/triton-ascend/blob/403a9be60872bd33f6f2b42dac4c1a3bc79417d4/third_party/ascend/tutorials/08-grouped-gemm.py) · [10-gather-2d-simd.py](https://github.com/triton-lang/triton-ascend/blob/403a9be60872bd33f6f2b42dac4c1a3bc79417d4/third_party/ascend/tutorials/10-gather-2d-simd.py)

### 8. vllm-project/vllm-ascend

**NPU 推理**　SwiGLU 量化、槽位映射、批量复制、GDN 门控、块内 KKT、三角求解、状态更新、输出计算。

与本仓 GDN 对应最直接。先对齐序列偏移、块长与状态布局，再按 KKT、三角求解、状态更新、输出逐阶段验算。

[swiglu_quant.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/activation/swiglu_quant.py) · [compute_slot_mappings.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/block_table/compute_slot_mappings.py) · [batch_memcpy.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/batch_memcpy.py) · [fused_gdn_gating.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/fused_gdn_gating.py) · [chunk_scaled_dot_kkt.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/fla/chunk_scaled_dot_kkt.py) · [solve_tril.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/fla/solve_tril.py) · [chunk_delta_h.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/fla/chunk_delta_h.py) · [chunk_o.py](https://github.com/vllm-project/vllm-ascend/blob/394f8c79a64a20a109255ebba81d41a431b1424e/vllm_ascend/ops/triton/fla/chunk_o.py)

### 9. pytorch/pytorch

**编译生成**　逐元素融合、归约、矩阵乘模板、FlexAttention。

TorchInductor 根据计算图和设备选择实现。要确认某个模型是否执行 Triton，应检查生成代码、外部库调用和实际调度。

[triton.py](https://github.com/pytorch/pytorch/blob/4399d10e3ec6001b596dd5d893706bab79dd60f5/torch/_inductor/codegen/triton.py) · [triton_heuristics.py](https://github.com/pytorch/pytorch/blob/4399d10e3ec6001b596dd5d893706bab79dd60f5/torch/_inductor/runtime/triton_heuristics.py) · [mm.py](https://github.com/pytorch/pytorch/blob/4399d10e3ec6001b596dd5d893706bab79dd60f5/torch/_inductor/kernel/mm.py) · [flex_attention.py](https://github.com/pytorch/pytorch/blob/4399d10e3ec6001b596dd5d893706bab79dd60f5/torch/_inductor/kernel/flex/flex_attention.py)

### 10. facebookresearch/xformers

**混合后端**　Split-K Attention、带填充的 RoPE、RMSNorm、分块矩阵乘、索引选取拼接、缩放索引加。

短查询可按 KV 范围拆分工作。比较并行度收益与局部结果合并成本，索引算子则要单独检查重复索引语义。

[splitk_kernels.py](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/_triton/splitk_kernels.py) · [rope_padded_kernels.py](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rope_padded_kernels.py) · [rmsnorm_kernels.py](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rmsnorm_kernels.py) · [tiled_matmul_kernels.py](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/tiled_matmul_kernels.py) · [k_index_select_cat.py](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/k_index_select_cat.py) · [k_scaled_index_add.py](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/k_scaled_index_add.py)

### 11. unslothai/unsloth

**微调**　交叉熵、GeGLU、SwiGLU、RoPE、残差加与 RMSNorm、FP4 量化。

从激活前反向追踪哪些张量被保存或复用。LoRA 模块会组合多种操作，不能把整个模块算作一个 Triton 内核。

[cross_entropy_loss.py](https://github.com/unslothai/unsloth/blob/5566d9425db9fdd5296d868124eeb61377ae8a88/unsloth/kernels/cross_entropy_loss.py) · [geglu.py](https://github.com/unslothai/unsloth/blob/5566d9425db9fdd5296d868124eeb61377ae8a88/unsloth/kernels/geglu.py) · [swiglu.py](https://github.com/unslothai/unsloth/blob/5566d9425db9fdd5296d868124eeb61377ae8a88/unsloth/kernels/swiglu.py) · [rope_embedding.py](https://github.com/unslothai/unsloth/blob/5566d9425db9fdd5296d868124eeb61377ae8a88/unsloth/kernels/rope_embedding.py) · [fused_add_rms_layernorm.py](https://github.com/unslothai/unsloth/blob/5566d9425db9fdd5296d868124eeb61377ae8a88/unsloth/kernels/fused_add_rms_layernorm.py) · [fp4_quantize.py](https://github.com/unslothai/unsloth/blob/5566d9425db9fdd5296d868124eeb61377ae8a88/unsloth/kernels/fp4_quantize.py)

### 12. bitsandbytes-foundation/bitsandbytes

**低精度后端**　4 bit 量化相关操作、8 bit 量化、优化器更新。

先核对量化块、缩放因子与打包格式，再检查尾块和零值。实际后端选择取决于设备和调用入口。

[kernels_4bit.py](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/triton/kernels_4bit.py) · [kernels_8bit_quant.py](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/triton/kernels_8bit_quant.py) · [kernels_optim.py](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/triton/kernels_optim.py)

### 13. state-spaces/mamba

**状态空间模型**　分块 BMM、Chunk Scan、块状态计算、跨块状态传递、单步状态更新、LayerNorm。

沿 SSD 分解追踪块内输出和跨块贡献。对照整段执行与逐 token 执行的最终状态，可发现缓存位置或精度错误。

[ssd_bmm.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_bmm.py) · [ssd_chunk_scan.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_scan.py) · [ssd_chunk_state.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_state.py) · [ssd_state_passing.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_state_passing.py) · [selective_state_update.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/selective_state_update.py) · [layer_norm.py](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/layer_norm.py)

### 14. Dao-AILab/flash-attention

**混合后端**　Triton Attention 参考实现、旋转位置编码、LayerNorm、交叉熵、Linear、MLP。

区分 Attention 参考代码和周边训练算子。主接口还可能使用 CUDA 等后端，做基准时应记录实际调用路径。

[flash_attn_triton.py](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/flash_attn_triton.py) · [rotary.py](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/ops/triton/rotary.py) · [layer_norm.py](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/ops/triton/layer_norm.py) · [cross_entropy.py](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/ops/triton/cross_entropy.py) · [linear.py](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/ops/triton/linear.py) · [mlp.py](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/ops/triton/mlp.py)

### 15. databricks/megablocks

**稀疏 MoE**　专家路由后的 Gather、Scatter、带填充的数据重排。

重点是 token 如何按专家分组并恢复原顺序。稀疏矩阵乘和分组矩阵乘另有后端，不能按整个 MoE 层归类。

[kernels.py](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/backend/kernels.py)

### 16. pytorch-labs/tritonbench

**性能评测**　AddMM、混合类型 GEMM、Flash Attention、Decode Attention、交叉熵。

同一工作负载可以注册多个提供方。对比前统一 dtype、形状、预热和计时范围，区分本地内核与外部实现。

[operator.py](https://github.com/pytorch-labs/tritonbench/blob/faa6cf5c4dabbb47ba78999b200b095fd2287a64/tritonbench/operators/addmm/operator.py) · [kernel.py](https://github.com/pytorch-labs/tritonbench/blob/faa6cf5c4dabbb47ba78999b200b095fd2287a64/tritonbench/operators/bf16xint16_gemm/kernel.py) · [operator.py](https://github.com/pytorch-labs/tritonbench/blob/faa6cf5c4dabbb47ba78999b200b095fd2287a64/tritonbench/operators/flash_attention/operator.py) · [triton_autows.py](https://github.com/pytorch-labs/tritonbench/blob/faa6cf5c4dabbb47ba78999b200b095fd2287a64/tritonbench/operators/decoding_attention/triton_autows.py) · [liger_cross_entropy.py](https://github.com/pytorch-labs/tritonbench/blob/faa6cf5c4dabbb47ba78999b200b095fd2287a64/tritonbench/operators/cross_entropy/liger_cross_entropy.py)

### 17. srush/Triton-Puzzles

**教学练习**　向量加、外积、归约、Softmax、矩阵计算练习。

适合检验索引、广播和掩码是否正确。练习中的待填函数不能当成可直接部署的实现。

[Triton-Puzzles.ipynb](https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb)

### 18. Ascend/pytorch

**NPU 编译集成**　Inductor Triton 代码生成、组合内核、FlexAttention 模板、多切片拼接。

从图降级到 NPU 代码生成追踪融合边界。可用小型自定义内核验证运行时接入，再检查模型图是否走同一路径。

[triton.py](https://github.com/Ascend/pytorch/blob/4b1593782804fb082890e876fe1d054ed55b3261/torch_npu/_inductor/codegen/triton.py) · [triton_combo_kernel.py](https://github.com/Ascend/pytorch/blob/4b1593782804fb082890e876fe1d054ed55b3261/torch_npu/_inductor/codegen/triton_combo_kernel.py) · [flexattention_template.py](https://github.com/Ascend/pytorch/blob/4b1593782804fb082890e876fe1d054ed55b3261/torch_npu/_inductor/kernel/flexattention_template.py) · [multi_slice_concat.py](https://github.com/Ascend/pytorch/blob/4b1593782804fb082890e876fe1d054ed55b3261/torch_npu/_inductor/kernel/multi_slice_concat.py) · [my_kernels.py](https://github.com/Ascend/pytorch/blob/4b1593782804fb082890e876fe1d054ed55b3261/examples/libtorch_triton_ascend/examples/my_kernels.py)

### 19. Ascend/MindSpeed

**NPU 训练**　BNSD Attention、BF16 Indexer、融合 Norm 与 Gate、mHC 前后处理 BMM、Sinkhorn。

mHC 将小矩阵乘和迭代归一化串联。可分别统计各阶段启动开销和中间张量写回量，再判断融合收益。

[triton_attention_bnsd.py](https://github.com/Ascend/MindSpeed/blob/448b3ec1300710a9b60a6ffb79c828b8f38b1465/mindspeed/core/transformer/flash_attention/flash_attention/triton/triton_attention_bnsd.py) · [triton_indexer_bf16.py](https://github.com/Ascend/MindSpeed/blob/448b3ec1300710a9b60a6ffb79c828b8f38b1465/mindspeed/core/transformer/flash_attention/flash_attention/triton/triton_indexer_bf16.py) · [fused_norm_gate.py](https://github.com/Ascend/MindSpeed/blob/448b3ec1300710a9b60a6ffb79c828b8f38b1465/mindspeed/lite/ops/triton/fused_norm_gate.py) · [pre_bmm.py](https://github.com/Ascend/MindSpeed/blob/448b3ec1300710a9b60a6ffb79c828b8f38b1465/mindspeed/lite/ops/triton/mhc/pre_bmm.py) · [post_bmm1.py](https://github.com/Ascend/MindSpeed/blob/448b3ec1300710a9b60a6ffb79c828b8f38b1465/mindspeed/lite/ops/triton/mhc/post_bmm1.py) · [post_bmm2.py](https://github.com/Ascend/MindSpeed/blob/448b3ec1300710a9b60a6ffb79c828b8f38b1465/mindspeed/lite/ops/triton/mhc/post_bmm2.py) · [sinkhorn_triton.py](https://github.com/Ascend/MindSpeed/blob/448b3ec1300710a9b60a6ffb79c828b8f38b1465/mindspeed/lite/ops/triton/mhc/sinkhorn_triton.py)

### 20. Ascend/MindSpeed-LLM

**NPU 模型集成**　门控 LayerNorm、带限幅的 SwiGLU、mHC 前处理、Bias 与 SwiGLU 融合入口。

比较常规与 FSDP2 路径的限幅顺序、偏置和反向梯度。mHC 前处理可与 MindSpeed 的完整阶段对照。

[layernorm_gated.py](https://github.com/Ascend/MindSpeed-LLM/blob/2355c3aa2460e12424ba67048865db159d3034a1/mindspeed_llm/ops/triton/layernorm_gated.py) · [mhc_pre_only.py](https://github.com/Ascend/MindSpeed-LLM/blob/2355c3aa2460e12424ba67048865db159d3034a1/mindspeed_llm/ops/triton/mhc_pre_only.py) · [triton_swiglu_with_limit.py](https://github.com/Ascend/MindSpeed-LLM/blob/2355c3aa2460e12424ba67048865db159d3034a1/mindspeed_llm/ops/triton/triton_swiglu_with_limit.py) · [triton_swiglu_with_limit.py](https://github.com/Ascend/MindSpeed-LLM/blob/2355c3aa2460e12424ba67048865db159d3034a1/mindspeed_llm/fsdp2/ops/triton_swiglu_with_limit.py) · [fused_bias_swiglu.py](https://github.com/Ascend/MindSpeed-LLM/blob/2355c3aa2460e12424ba67048865db159d3034a1/mindspeed_llm/core/fusions/fused_bias_swiglu.py)

### 21. ScalingIntelligence/KernelBench

**生成代码评测**　Triton 加法示例、候选代码检查与精度评测。

基准题目描述计算任务，候选解才决定实现语言。不能把所有题目统计成已提供的 Triton 算子。

[model_new_ex_add_triton.py](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/prompts/model_new_ex_add_triton.py) · [kernel_static_checker.py](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/kernel_static_checker.py) · [eval.py](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/eval.py)

## 本地 sgl-kernel-npu 对照

| 本地任务 | 优先对照 | 建议首先验证 |
|---|---|---|
| GDN 分块预填充 | FLA、vLLM-Ascend | 长度取块长减一、块长、块长加一，逐阶段比较 KKT、三角求解和最终状态 |
| Mamba 解码与投机回滚 | Mamba | 比较逐步更新和批量执行，检查拒绝 token 是否污染状态 |
| 稀疏索引与 KV 写入 | SGLang、vLLM-Ascend | 跨页、空序列和不等长请求下核对物理槽位与有效索引 |
| 激活融合与量化 | MindSpeed-LLM、vLLM-Ascend | 在限幅边界和全零量化块比较输出、缩放因子及舍入 |
| 归一化与门控 | Liger-Kernel、MindSpeed | 检查 epsilon、累加类型、门控顺序和残差输出 |

### 本地实现索引

以下按一级目录列出含直接 JIT 装饰器的 Python 文件，名称省略 .py。模块链接指向上游仓库快照 `ae205b2e` 的对应目录，文件统计沿用原文的本地调研结果。仅封装、间接装饰器和外部调用可能未收录。

| 模块 | 文件数 | 实现文件 |
|---|---:|---|
| [activation](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/activation) | 7 | `fused_sigmoid_mul`、`fused_sigmoid_mul_broadcast`、`situ`、`situ_and_mul`、`swiglu_oai`、`swiglu_oai_quant`、`swiglu_quant` |
| [attention](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/attention) | 21 | `fia_prep`、`flash_decode_bnsd_with_gqa_share_sparse`、`gdn/chunk_delta_h`、`gdn/chunk_local_cumsum`、`gdn/chunk_o`、`gdn/chunk_scaled_dot_kkt`、`gdn/fused_gdn_decode`、`gdn/fused_gdn_gating`、`gdn/fused_gdn_gating_without_sigmoid`、`gdn/fused_qkvzba_split_reshape_cat`、`gdn/gdn_utils`、`gdn/recompute_w_u_fwd`、`gdn/solve_tril`、`gqa_share_sparse_attention`、`gqa_share_sparse_decode`、`kda/kda_gate`、`kda/kda_target_verify`、`paged_mtp_attention`、`qsa_sparse_attention`、`qsa_torch_attention`、`sinks_attention` |
| [diffusion](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/diffusion) | 3 | `diffusion_utils`、`rmsnorm_cast_before_weight`、`silu_mul` |
| [elementwise](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/elementwise) | 2 | `gate_multiply`、`scale_shift` |
| [hyper_conn](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/hyper_conn) | 2 | `attn_residual_mix`、`hc_core` |
| [indexer](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/indexer) | 13 | `append_local_block_to_topk_idx`、`expand_causal_seqlens`、`expand_kpool_group_and_tail_to_topk`、`flash_decode_bnsd_with_topk_idx`、`flash_prefill_bnsd_score`、`flash_prefill_bnsd_score_attn`、`flash_prefill_bnsd_topk_from_score`、`kpool_indexer_prepare_decode_input`、`pack_pool_key_indexer_indices`、`prepare_pool_key_indexer_inputs`、`qsa_expansion`、`qsa_mqa`、`qsa_topk` |
| [mamba](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/mamba) | 4 | `causal_conv1d_update`、`mamba_state_update`、`short_conv`、`speculative_state_scatter` |
| [mem_cache](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/mem_cache) | 7 | `alloc_extend_indices`、`checksum`、`kpool_assemble_softmax_rotate_write_cache`、`kpool_decode_update_and_maybe_write_cache`、`kpool_write_tail_and_maybe_compress`、`kv_cache_store`、`scatter_kpool_tail_updates` |
| [moe](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/moe) | 5 | `lplb/dispatch_probability`、`lplb/lp_post`、`lplb/lp_prep`、`lplb/solve_ipm`、`zero_experts_compute_identity` |
| [norm](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/norm) | 12 | `add_rmsnorm_bias`、`fused_split_qk_norm`、`l1_norm`、`l2norm_fwd`、`layer_norm_fwd`、`rmsnorm_bias`、`rmsnorm_split`、`rmsnorm_without_weight`、`split_qkv_rmsnorm_mrope`、`split_qkv_rmsnorm_rope`、`split_qkv_rmsnorm_rope_pos_cache_half_npu`、`split_qkv_tp_rmsnorm_rope` |
| [rope](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/rope) | 1 | `fused_rope_qk_mqa` |
| [sample](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/sample) | 7 | `build_out_tokens`、`div_argmax`、`markov_greedy`、`markov_sample`、`probability`、`row_argmax`、`schedule_verify_lens_topk` |
| [speculative](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/speculative) | 3 | `chain_speculative_sampling`、`tree_speculative_sampling_target_only`、`verify_tree_greedy` |
| [utils](https://github.com/sgl-project/sgl-kernel-npu/tree/ae205b2e3a7db2358089bd391eed1c034fb922c7/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/utils) | 1 | `triton_utils` |
