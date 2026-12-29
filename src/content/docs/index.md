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
<a href="/archives/#engineering">Engineering<span>Benchmark</span></a>
<a href="/archives/#others">Others<span>论文阅读</span></a>
</div>

## 最近更新

- 2026-12-29　[昇腾 DCache 使用指南：跨核一致性、旁路读写与预取](/ascend-npu/architecture/dcache/)
- 2026-12-29　[昇腾 UB Bank Conflict 实战：从地址映射到矩阵转置优化](/ascend-npu/architecture/ub-bank-conflict/)
- 2026-12-28　[昇腾 NPU 架构 3510 深度解析：AIC/AIV 分核、Regbase 与 SIMT](/ascend-npu/architecture/npu-3510/)
- 2026-12-28　[从一条离散访存读懂昇腾 950 SIMT 与 Triton 编译链](/kernel-optimization/triton/ascend-950-simt/)
- 2026-12-28　[SGLang PCP 全景：从 Zigzag、Interleave 到 KV 分片与共享前缀](/llm-inference/sglang/pcp/)
- 2026-12-28　[SGLang Radix Cache 源码解析：Full KV 页与 Mamba 状态](/llm-inference/sglang/radix/)
- 2026-12-28　[SGLang on Ascend 常用命令手册](/llm-inference/sglang/ascend-commands/)
- 2026-12-28　[DeepGEMM MegaMoE 源码深度解析：C/V 流水与跨卡通信](/ascend-npu/deepgemm-megamoe/)
- 2026-12-27　[Triton 算子地图与 Ascend 迁移参考](/kernel-optimization/triton/repositories/)
- 2026-12-27　[SGLang 中的 KDA ReplaySSM 与 GDN 延迟合并机制](/llm-inference/sglang/kda-replayssm/)
- 2026-12-27　[Ascend 950 上的 MegaMoE：通算融合算子实现调研](/ascend-npu/classic-operators/megamoe/)
- 2026-12-27　[基于昇腾的高性能 TileLang 算子开发指南](/kernel-optimization/tilelang/guide/)
- 2026-12-27　[Ascend C 编程入门：从向量加法到算子开发](/kernel-optimization/ascend-c/guide/)
- 2026-12-27　[CCE 算子开发指南：从单核验证到接入 sgl-kernel-npu](/kernel-optimization/cce/guide/)
- 2026-12-26　[Triton Ascend 入门：架构设计、GPU 与 NPU 对比及调优](/kernel-optimization/triton/ascend/)
- 2026-12-26　[TileLang 目标架构：GPU 与 Ascend NPU](/kernel-optimization/tilelang/design/)
- 2026-12-26　[TileLang 在 Ascend 950 上的 UB 流水设计](/kernel-optimization/tilelang/ub/)
- 2026-12-24　[Cube 与 Vector 如何重叠执行？](/ascend-npu/architecture/cube/)
- 2026-12-23　[DeepInfer 的环形状态缓存](/llm-inference/deepinfer/cache/)
- 2026-12-22　[Matmul + RMSNorm 的分核选择](/kernel-optimization/cce/rms/)
- 2026-12-02　[DeepInfer Ascend 950DT 优化与 DeepSeek V4.1 量化及算子实现分析](/llm-inference/deepinfer/ascend950dt-quantization-operators/)
- 2026-12-02　[DeepInfer Ascend 源码编译安装记录](/llm-inference/deepinfer/ascend-build-info/)
