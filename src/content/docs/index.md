---
title: Ranjiewen
template: splash
hero:
  title: Hi, I'm Ranjiewen.
  tagline: 专注大模型推理加速、高性能算子与昇腾 NPU 开发。
  image:
    file: ../../assets/npu.svg
  actions:
    - text: 浏览文章
      link: /archives/
      icon: right-arrow
    - text: 关于我
      link: /about/
      variant: minimal
---

## 技术方向

<div class="topics">
<a href="/archives/#llm-inference">LLM Inference<span>SGLang · DeepInfer</span></a>
<a href="/archives/#kernel-optimization">Kernel Optimization<span>TileLang · CCE · Triton · Ascend C</span></a>
<a href="/archives/#ascend-npu">Ascend NPU<span>硬件架构 · HCCL · 经典算子</span></a>
<a href="/archives/#engineering">Engineering<span>AI Infra · Benchmark</span></a>
<a href="/archives/#others">Others<span>论文阅读</span></a>
</div>

## 最近更新

- 2027-01-02　[HCCL 通信掩盖率 · 基线测量与重叠比例计算](/ascend-npu/hccl/comm/)
- 2027-01-02　[昇腾集合通信入门 · 从一次 AllReduce 读懂 HCCL、HCOMM 与 SHMEM](/ascend-npu/hccl/allreduce-hccl-hcomm-shmem/)
- 2026-12-31　[Sparse Flash Attention · 推理规格、Ascend Triton 与 MTE2](/kernel-optimization/triton/sfa/)
- 2026-12-31　[Triton Ascend 950 VV 算子 · 分核、归约与访存调优](/kernel-optimization/triton/ascend-950-vv-tuning/)
- 2026-12-31　[Triton Ascend 950 CV 算子 · 矩阵分块、融合边界与流水调优](/kernel-optimization/triton/ascend-950-cv-tuning/)
- 2026-12-31　[Ascend C 稀疏注意力 · ops-transformer 算子选型、Cube / Vector 流水与 MTE2](/kernel-optimization/ascend-c/ops-transformer-sparse-attention/)
- 2026-12-30　[SGLang HiCache · 分层缓存的预取、回载与备份](/llm-inference/sglang/hicache/)
- 2026-12-30　[DeepInfer 适配 DeepSeek V4.1 Flash · 计算图、量化与显存建模](/llm-inference/deepinfer/v41/)
- 2026-12-30　[AI Infra 学习地图 · 课程、技术博客、源码与 Agent 实践](/engineering/ai-infra-resources/)
- 2026-12-29　[昇腾 DCache · 跨核一致性、旁路读写与预取](/ascend-npu/architecture/dcache/)
- 2026-12-29　[昇腾 UB Bank Conflict · 地址映射与矩阵转置优化](/ascend-npu/architecture/ub-bank-conflict/)
- 2026-12-28　[SGLang PCP · 序列切分、KV 布局与共享前缀](/llm-inference/sglang/pcp/)
- 2026-12-28　[SGLang Radix Cache · Full KV 页与 Mamba 状态的复用和驱逐](/llm-inference/sglang/radix/)
