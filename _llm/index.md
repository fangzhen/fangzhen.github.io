---
layout: book_index
title: 大模型原理、推理引擎与性能工程
nav_title: LLM
date: 2026-12-03
featured: true
book: llm_book
site_header: true
---

本专题按**“基础原理与模型结构 → vLLM V1 推理引擎 → GPU 性能剖析”**的顺序组织，形成一套连贯的大模型系统工程参考。`DeepSeek-V4.1-Flash` 作为核心对照模型，贯穿主干结构、vLLM V1 启动与调度以及高效推理落地各章。

阅读路线：

- **完整学习路径**：按编号 `01 → 15` 顺序阅读，从反向传播与 Transformer 原理过渡到推理系统实现与底层性能剖析。
- **推理引擎专项**：直接从[第二部分](#vllm)（`06 → 13`）切入，重点追踪 vLLM V1 控制面、KV Cache 管理与分布式扩展；涉及具体模型维度与权重排布时回看第 `04` 章。
- **相关参考**：站点另收录了[计算机体系结构：CPU、GPU、DPU 与 FPGA]({% link _notes/CPU_Coprocessor_FPGA.md %}) 与 [LLM Agent 综述]({% link _notes/llm_agents.md %})，可作为硬件背景与应用层延伸阅读。
