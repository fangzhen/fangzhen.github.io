---
layout: book_index
title: 大模型原理、推理系统与性能工程
nav_title: LLM 推理
date: 2026-12-03
featured: true
book: llm_inference_book
site_header: true
---

本专题按**“基础原理与模型结构 → 推理引擎与集群调度 → 底层硬件、算子与性能工程”**的顺序组织，形成一套连贯的大模型推理系统工程参考。`DeepSeek-V4.1-Flash` 作为核心对照模型，贯穿主干结构与 vLLM V1 引擎剖析各章。目录中标有“规划中”的条目为后续写作计划，章节间翻页会自动跳过规划中条目。

阅读路线：

- **推理系统主线**：从[第一部分](#foundations)进入[第二部分](#vllm)，完整覆盖从模型前向机制到 vLLM V1 源码实现与多副本集群调度。
- **底层性能专项**：结合[第三部分](#performance)，沿硬件架构与性能模型、低精度量化、核心算子、图编译与 CUDA Graph、分布式通信重叠到 Nsight Profiling 与调优实战建立端到端性能视角。
- **多模态延伸**：[延伸篇](#multimodal)围绕音视频与扩散生成架构展开，作为文本自回归主线的并行补充。
- **相关参考**：大模型全生命周期的横向综述规划见姊妹专题[《大模型技术全景与演进脉络》]({% link _llm_overview/index.md %})；站点另收录了[计算机体系结构：CPU、GPU、DPU 与 FPGA]({% link _notes/CPU_Coprocessor_FPGA.md %}) 与 [LLM Agent 综述]({% link _notes/llm_agents.md %})，可作为硬件背景与应用层延伸阅读。
