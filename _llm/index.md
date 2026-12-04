---
layout: book_index
title: 大模型原理、系统架构与性能工程
nav_title: LLM
date: 2026-12-03
featured: true
book: llm_book
site_header: true
---

本专题按**“基础原理与模型结构 → 推理引擎与集群调度 → 底层硬件、算子与性能工程 → 大规模训练与后训练系统”**的顺序组织，形成一套连贯的大模型系统工程参考。`DeepSeek-V4.1-Flash` 作为核心对照模型，贯穿主干结构与 vLLM V1 引擎剖析各章。目录中标有“规划中”的条目为后续写作计划，章节间翻页会自动跳过规划中条目。

阅读路线：

- **推理系统主线**：从[第一部分](#foundations)（`01 → 05`）进入[第二部分](#vllm)（`06 → 14`），完整覆盖从模型前向机制到 vLLM V1 源码实现与集群调度。
- **底层性能专项**：结合[第三部分](#performance)（`15 → 20`），沿集群通信、低精度量化、核心算子、图编译到 Nsight Profiling 与调优实战建立端到端性能视角。
- **训练与后训练系统**：[第四部分](#training)（`21 → 23`）在前述模型、通信与推理引擎基础之上，进一步展开大规模分布式训练与 RL 训推协同架构。
- **相关参考**：站点另收录了[计算机体系结构：CPU、GPU、DPU 与 FPGA]({% link _notes/CPU_Coprocessor_FPGA.md %}) 与 [LLM Agent 综述]({% link _notes/llm_agents.md %})，可作为硬件背景与应用层延伸阅读。
