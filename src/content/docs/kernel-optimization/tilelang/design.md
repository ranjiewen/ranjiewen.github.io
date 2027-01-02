---
title: TileLang 目标架构 · GPU 与 Ascend NPU 对比
sidebar:
  label: GPU 与 NPU 架构
  order: 10
---

2026-12-26 · TileLang · 架构图解

[打开本站完整交互图解](/kernel-optimization/tilelang/architecture/)

同一段 TileLang 代码如何生成面向不同设备的程序？建议从图 2 的同一个算子入手，沿着数据搬运、计算和写回三个步骤，比较 GPU 与 Ascend 后端生成的代码。再回到图 1，定位各次转换发生在哪一层。

## 按问题查图

| 想了解的问题 | 本地图解 |
| --- | --- |
| 从 Python 到设备代码，哪些环节由 TVM 和厂商工具链负责？ | [五层编译架构](/kernel-optimization/tilelang/architecture/#stack-map) |
| 同一个算子在各层如何表示？ | [算子逐层对照](/kernel-optimization/tilelang/architecture/#operator-path) |
| 如何查找 TIR 原语和代码模板？ | [原语速查](/kernel-optimization/tilelang/architecture/#tir-tools) |
| 片上存储与核分离如何影响分块？ | [存储层级与执行模式](/kernel-optimization/tilelang/architecture/#memory-model) |
| 不同后端怎样生成目标代码？ | [多后端与昇腾编译路线](/kernel-optimization/tilelang/architecture/#backends-map) |
| 如何与 Triton 的六层架构对照？ | [编译栈速查表](/kernel-optimization/tilelang/architecture/#stack-table) |
| 还有哪些常见疑问？ | [16 个架构问答](/kernel-optimization/tilelang/architecture/#questions-list) |

图文和交互来自 [Alexander1115 的 TileLang 与 TileLang-Ascend 架构图解](https://notes.alexander1115.dpdns.org/tilelang-ascend-architecture)。

延伸阅读：[TileLang 在 Ascend 950 上的 UB 流水设计](/kernel-optimization/tilelang/ub/) · [Triton Ascend 入门](/kernel-optimization/triton/ascend/)
