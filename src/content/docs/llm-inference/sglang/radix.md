---
title: 从前缀复用理解 SGLang RadixAttention
sidebar:
  label: SGLang · 从前缀复用理解 SGLang RadixAttention
---

2026-12-25 · SGLang · 示例笔记

## 两个请求共享了什么

假设两个请求的 token 序列为 A B C D 和 A B C E。模型及缓存条件一致时，第二个请求可以复用前三个 token 对应的 KV，分叉处才需要新的缓存位置。

## 如何测出收益

固定输出长度，逐步增加公共前缀的比例。分别记录命中 token 数、首 token 延迟和峰值缓存占用，区分预填充计算减少与排队时间变化。
