---
layout: post
title: "NVIDIA GPU 推理性能分析：从硬件架构到系统级剖析方法论"
tags: gpu cuda nvidia llm inference profiling performance
date: 2026-12-02
update: 2026-12-07
featured: false
invisible: true
---

* TOC
{:toc}

在大语言模型（LLM）推理优化中，性能问题往往以服务层指标的形式暴露：首 Token 延迟（TTFT）抖动、Token 间延迟（TPOT）偏高、多卡并行扩展效率不及预期，或者监控面板上的 `GPU-Util` 显示接近 100%，实际吞吐却远低于硬件理论上限。出现这种认知断层的原因在于，一条推理请求穿过协议接入、调度器、Python 运行时、CUDA 驱动、多卡通信库，最终落到 GPU 芯片内部的 SM 流水线与显存控制器上；不同层次的工具各自只能照亮这条链路上的一个切面。

从推理引擎与系统工程师的视角出发，高效的性能分析依托一套连贯的心智模型，将硬件机制、负载特征与观测工具串联起来。本文按从底层机理到工程闭环的顺序展开：

1. **硬件架构与执行模型**：建立 SM、存储层次、Warp 调度以及 Host–Device 异步协作的直觉，明确所有性能指标对应的物理实体。
2. **推理负载与瓶颈模型**：将 LLM 的 Prefill 与 Decode 阶段映射到 Roofline 模型，定量区分调度、访存、算力与通信四类瓶颈。
3. **工具全景与底层采集机制**：理解 NVML、CUPTI 与硬件性能计数器（PMU）如何支撑四层观测体系，明确不同工具的粒度边界。
4. **核心工具深度解析**：依次剖析 DCGM、PyTorch Profiler、Nsight Systems（`nsys`）与 Nsight Compute（`ncu`）的采集策略、关键指标语义以及观测带来的性能失真。
5. **端到端分析方法论**：将各层工具串联为自顶向下的漏斗式排查流程，并给出典型 LLM 推理瓶颈的诊断对照与测量避坑准则。

---

## 一、NVIDIA GPU 硬件架构与 CUDA 执行模型

性能分析的本质是用可观测数据推断硬件部件的忙闲状态与等待原因。阅读任何一份 Profiling 报告前，需要先对 GPU 内部“算力在哪、数据从哪来、任务怎么派发”建立清晰的物理图景。

### 1. 计算单元、存储层次与互联通路

现代 NVIDIA 数据中心 GPU（以 Ampere A100、Hopper H100 与 Blackwell B200 为代表）的核心设计哲学是**用极高的芯片面积占比堆叠算术单元与寄存器，用海量并行线程上下文切换来隐藏显存访问延迟**。与 CPU 依靠大容量多级缓存和复杂分支预测压低单线程延迟不同，GPU 的目标是将整卡吞吐推向极限。

从芯片物理拓扑自顶向下看，一颗 GPU 按 **`GPU → GPC → TPC → SM → Sub-core`** 逐级组织：

- **GPC（Graphics Processing Cluster，图形处理集群）**：芯片最高层级的计算模块分区（完整版 Hopper GH100 包含 8 个 GPC），内部集成多个 TPC 以及高速局部互连网络。
- **TPC（Texture Processing Cluster，纹理处理集群）**：位于 GPC 与 SM 之间的中间物理单元，在 Ampere、Hopper 与 Blackwell 架构中，**每个 TPC 固定包含 2 个 SM**。
- **SM（Streaming Multiprocessor，流式多处理器）**：承载指令调度与算术计算的基本核心集群。

日常编写 CUDA 程序通常直接面向 SM 级资源，而 GPC 与 TPC 两级物理组织在工程上仍带来两项实际影响：其一是**芯片良率分级（Binning）常以 TPC 为单位屏蔽瑕疵电路**，例如完整 GH100 芯片包含 8 个 GPC、72 个 TPC 共 144 个 SM，量产版 H100 SXM 启用 66 个 TPC，即 **132 个 SM**；其二是**片上物理局部性**，Hopper 引入 Thread Block Cluster 后，同一个 Cluster 内的多个线程块会被硬件调度到**同一个 GPC 内**的 SM 上，通过 GPC 内部高速网络直接互访彼此的 Shared Memory（DSMEM），减少绕行全局 L2 的开销。

![NVIDIA GPU 整芯拓扑、存储层次与互联通路（以 Hopper H100 SXM 为例）]({{ '/assets/static/gpu_profiling/gpu_chip_topology.svg' | relative_url }})

进入单个 **SM** 内部，算力资源被对称切分为 4 个 **Sub-core（Processing Block）**。每个 Sub-core 拥有独立的 **Warp Scheduler**（线程束调度器）、指令发射单元、**Register File（寄存器堆）**，以及多条专用执行流水线；4 个 Sub-core 共享同一块可动态切分的 **L1 Cache / Shared Memory** 与异步搬运引擎：

- **Tensor Core**：执行低精度矩阵乘加（MMA / WGMMA）的专用硬件单元，承载 LLM 推理中 GEMM 与 Attention 的绝大部分算力。一个算子能否逼近标称 TFLOPS，首要取决于计算是否命中 Tensor Core 流水线。
- **CUDA Core（FP32 / INT32）与 SFU（Special Function Unit）**：负责标量浮点、整数地址计算、逐元素运算（残差加、RoPE、RMSNorm）以及指数、倒数、开方等超越函数（如 Softmax 中的 $$\exp$$ 与激活函数）。
- **LD/ST 与 TMA**：负责地址翻译、缓存访问以及 Hopper 引入的张量内存加速器（Tensor Memory Accelerator，TMA）——后者支持单线程发起多维张量块在 HBM/L2 与 Shared Memory 间的异步搬运，释放普通线程的地址计算压力。

![单个 SM 内部微架构（以 Hopper H100 为例）]({{ '/assets/static/gpu_profiling/gpu_sm_architecture.svg' | relative_url }})

理解性能瓶颈时，**存储层次的容量、带宽与延迟数量级**是核心参考系。下表以 H100 SXM（Hopper 架构）为数量级参考，展示各级存储的特征差异：

| 存储层级 | 物理位置与共享范围 | 典型容量（H100 参考） | 带宽数量级 | 访问延迟数量级 | 推理中的典型数据角色 |
| --- | --- | --- | --- | --- | --- |
| **Register File** | SM 内各 Sub-core 私有，线程独占 | 256 KB / SM（全卡 ~33 MB） | 极高（单周期级，全卡百 TB/s 级） | ~1 周期 | 矩阵乘累加器、当前计算的局部 Tile |
| **Shared Memory / L1 Cache** | 单 SM 内所有线程块共享（容量可动态切分） | 256 KB / SM（全卡 ~33 MB） | 极高（全卡数十 TB/s 级） | ~20–30 周期 | FlashAttention 的 $$Q/K/V$$ 分块、GEMM Shared Tile、Block 内归约缓冲 |
| **L2 Cache** | 全卡所有 SM 共享（一致性汇聚点） | 50 MB | ~10–12 TB/s | ~200 周期 | 热点小权重、跨 Block 复用激活、高频 KV 块与小包通信数据 |
| **HBM（Global Memory）** | 片外显存堆栈，全卡共享 | 80 GB | ~3.35 TB/s | ~400–600 周期 | 模型权重、全量 KV Cache、大尺寸中间激活张量 |
| **NVLink / NVSwitch** | 节点内多卡直连网络 | — | 900 GB/s（双向，H100 NVLink 4） | 微秒级 | 张量并行 AllReduce、节点内 MoE All-to-All |
| **PCIe Gen5 x16** | CPU 与 GPU 间总线 | — | ~64 GB/s（单向理论） | 微秒级 | Token 输入输出拷贝、KV Cache 卸载（Offload） |

表格直接揭示了一个决定推理性能的基本规律：**数据每向外退一层存储，访问延迟放大一个数量级、有效带宽收缩数倍。** 因此，几乎所有算子融合（如 FlashAttention、Fused RMSNorm + Residual）的核心收益，都来自把原本要写回 HBM 再重读的中间张量留在 Register 或 Shared Memory 中消化。

在多卡与主机通信路径上，需要区分**逻辑寻址**与**物理通路**两个层面：多卡 NVLink 通信与主机 PCIe DMA 拷贝所操作的缓冲区，在编程模型中统一映射到 GPU 的显存（Global Memory）地址空间；在芯片物理通路上，这些请求均穿过全芯片共享的 **L2 Cache 一致性汇聚点（Point of Coherence）**。由于 L2 采用写回（Write-back）策略，**小块热数据**（如小 Batch Decode 阶段的几百 KB `AllReduce` 激活或步级元数据）写入 L2 后尚未刷回 HBM 即可被远端读取或本地 SM 消费，从而省去一次完整的 HBM 往返；而**大块流式数据**（如模型权重加载、大张量通信）因超过 L2 容量或采用流式策略，主要流量依然落盘到 HBM。这一机制在功能语义上对软件完全透明。

<details markdown="1">
<summary>深入解析：NVLink / PCIe 通信的数据通路与软件缓存提示</summary>

1. **NVLink 跨卡访问（GPU A 访问 GPU B 显存）中的两端 L2 行为**：
   - **归属端（GPU B 侧）**：B 的 L2 是 B 显存的一致性汇聚点。如果 B 的 SM 刚将一个小激活张量写入缓冲区，数据仍热驻留在 B 的 L2 中，A 经 NVLink 发来的读请求会在 **B 的 L2 直接命中返回**，无需读取 B 的 HBM；同理，A 写入 B 显存的小块通信数据也会先留在 B 的 L2 中供 B 的 SM 直接消费。
   - **发起端（GPU A 侧）**：传统多卡间缺乏跨卡硬件缓存嗅探失效机制，为避免 A 读到 B 已更新后的陈旧副本，A 经 NVLink 读取远端显存的数据通常绕过本地 L1，在 A 的 L2 也不长期驻留。
2. **PCIe 主机通信（常规 DMA 与 Zero-Copy）**：
   - **显式 DMA（`cudaMemcpyAsync`）**：由 Copy Engine 搬运至 GPU 显存地址并穿过 L2 控制器；几 KB 级控制元数据可留存在 L2 中被紧随的 Kernel 命中，几十 GB 模型权重或大块 KV Offload 则迅速落入 HBM，避免污染 L2。
   - **Zero-Copy（SM 直接读写 Host 锁页内存）**：数据物理载体始终在 Host DRAM，全程绕过 GPU HBM；普通 x86 PCIe 缺乏跨主机硬件缓存一致性，因此通常仅做事务合并而不在 GPU 缓存中持久驻留（Grace Hopper / Grace Blackwell 的 NVLink-C2C 则提供硬件级 CPU–GPU 缓存一致性）。
3. **软件向硬件传递缓存提示的三种手段**：
   - **L2 Persistence API（`cudaAccessPolicyWindow`）**：Ampere 起支持将指定显存窗口标为 `persisting`（优先常驻 L2，适合高频小权重或小通信缓冲），将流式大张量标为 `streaming`（用完优先驱逐回 HBM）。
   - **PTX 访存修饰符**：底层算子可在访存指令中附带 `.L2::evict_last`（提示保留在 L2）或 `.L2::evict_first` / `.cs`（提示流式过路、减少 L2 污染）。
   - **通信库按包长自动分流**：NCCL 与 Custom AllReduce 针对小包（Decode 阶段几十至几百 KB）采用 SM 细粒度 P2P 读写以吃满归属端 L2 命中与低延迟优势；针对大包则切换批量流水协议以打满 NVLink 与 HBM 带宽。

</details>

<details markdown="1">
<summary>硬件演进：从 Ampere 到 Hopper 再到 Blackwell 的三条推理主线</summary>

1. **Tensor Core 精度持续下探**：从 FP16/BF16 到 Hopper 的原生 FP8，再到 Blackwell 的 FP4（NVFP4），在缩小模型权重与 KV Cache 显存占用的同时，将矩阵计算峰值成倍推高。
2. **数据搬运与计算的异步解耦**：从 Ampere 的 `cp.async` 到 Hopper 的 TMA 与 Thread Block Cluster（支持跨 SM 共享内存直连 DSMEM），硬件允许更多搬运工作在后台与 Tensor Core 计算并行重叠。
3. **多卡互联带宽跃升**：NVLink 带宽与 NVSwitch 域规模（从单机 8 卡到 Blackwell NVL72 机柜级域）持续扩大，直接决定大规模张量并行（TP）与专家并行（EP）的扩展上限。

</details>

### 2. CUDA 执行模型：从 Kernel 到延迟隐藏与尾波效应

在 CUDA 编程模型中，**Kernel（内核函数）**是在 GPU 上以 **SPMD（Single Program, Multiple Data）** 方式运行的并行计算函数代码模板——同一段计算逻辑由成千上万个线程同时作用于不同的数据分片。PyTorch 或推理引擎中的每一个深度学习算子（如线性投影 GEMM、Attention、RMSNorm、RoPE），底层都会拆解为一次或多次 **Kernel Launch（内核启动）**。

需要区分静态定义与动态实例：**1 次 Kernel Launch 严格对应 1 个 Grid**；同一个 Kernel 函数在整次前向推理中会被多次 Launch（例如 80 层 Transformer 每步调用 160 次 `rmsnorm_kernel`），每次 Launch 各自创建一个独立的 Grid，Grid 规模也可随当前输入形状变化。

运行时，CUDA 的四级逻辑组织自顶向下映射到明确的物理硬件实体：

| 逻辑层次（CUDA 抽象） | 映射的物理硬件实体（H100 参考） | 调度与执行机制 |
| --- | --- | --- |
| **Grid（网格）**（1 次 Kernel Launch） | 整张 GPU（GigaThread Engine + 132 SM） | 硬件工作分配器将 Grid 内的全部 Thread Block 动态派发至空闲 SM |
| **Thread Block（CTA，线程块）** | 单个 **SM**（Cluster 模式落在同一 **GPC**） | 整体驻留于同一 SM，Block 内线程通过 Shared Memory 与 `__syncthreads()` 协作（同 Cluster 还可跨 SM 互访 DSMEM） |
| **Warp（线程束，32 连续线程）** | 单个 **Sub-core**（1 个 Warp Scheduler + 32 个 FP32 / 16 个 INT32 / 1 个 Tensor Core / 4 个 SFU） | Sub-core 是 **32 宽 SIMT 并行引擎**：每周期挑出 1 个就绪 Warp 齐步发射 1 条指令；FP32 单周期完成发射，硬件数少于 32 的单元（如 INT32、SFU）由硬件自动分 2 或 8 个周期流水走完；分支分化时通过 32 位谓词掩码串行化不同路径（Warp Divergence） |
| **Thread（线程）** | Sub-core 内 1 份私有寄存器 + 1 条算术通道 | 独占 Register File 中的寄存器上下文，在所属 Warp 的统一指令驱动下处理单个数据切片 |

GPU 在数百周期显存延迟下依然保持高吞吐的核心机制在于 **Latency Hiding（延迟隐藏）**。一次 HBM 读取需要 400–600 个时钟周期，如果 SM 上仅驻留 1 个 Warp，算术单元就会长时间空等。GPU 的解法是在每个 SM 上同时常驻大量活跃 Warp（Hopper 单 SM 最多支持 64 个常驻 Warp，均分至 4 个 Sub-core，每 Sub-core 最多托管 16 个常驻 Warp），且所有 Warp 的执行上下文实时保存在物理 Register File 中。当 Warp A 发出 HBM 读指令进入等待状态时，Sub-core 的 Warp Scheduler 在**下一个时钟周期以零切换开销**选中已就绪的 Warp B 发射指令。只要就绪 Warp 数量充足，访存延迟就被其他 Warp 的计算完全遮盖。

由此引出两个在性能分析中反复出现的核心概念：

- **Occupancy（占用率）**：SM 上实际活跃的 Warp 数与硬件最大支持 Warp 数（如 64）的比值。每个 SM 的物理寄存器总量（如 65,536 个 32 位寄存器）、Shared Memory 容量以及最大 Block 槽位数构成硬约束——单个线程占用寄存器越多，或者单个 Block 申请的 Shared Memory 越大，SM 能同时容纳的 Block 数量就越少，Occupancy 随之下降。需要明确：**高 Occupancy 是隐藏访存延迟的手段**；当算子已通过矩阵分块（Register Tiling）获得充足指令级并行（ILP）或填满 Tensor Core 管线时，30%–50% 的 Occupancy 往往即可跑出比强行压低寄存器用量换来的 100% Occupancy 更高的吞吐。
- **Wave Quantization（尾波效应）**：GPU 的 SM 数量固定（例如 H100 为 132 个 SM）。假设某个 Kernel 每个 SM 恰好同时运行 1 个 Block，启动 132 个 Block 时，全部 SM 在 1 个“波次（Wave）”内满载完成；若因 Batch Size 或分块设置启动了 140 个 Block，前 132 个 Block 跑完第 1 波后，余下的 8 个 Block 会开启第 2 波，导致整张卡在第二波期间有超过 90% 的 SM 空转，总耗时几乎翻倍。在 LLM 小 batch 推理的 GEMM 或 Attention 切分中，尾波效应常造成单步耗时的阶梯式跳变。

<details markdown="1">
<summary>端到端示例：从 Kernel Launch 到 Sub-core 逐周期执行</summary>

以 H100（132 个 SM）上运行 Decode 阶段的残差加算子 `H = X + Y`（Batch Size = 16，隐藏维度 $$D = 4096$$，共 $$16 \times 4096 = 65{,}536$$ 个 FP32 元素，每线程处理 1 个元素）为例，按**逻辑拆解 → 物理映射 → 时间轴执行**三层还原全过程：

1. **逻辑组织层（CUDA 抽象）**：
   - CPU 发起 1 次 `residual_add` Kernel Launch，生成 **1 个 Grid**（65,536 个线程）。
   - 按每 Block 256 线程切分，得到 **256 个 Thread Block**；每个 Block 包含 $$256 / 32 = 8$$ 个 **Warp**，每个 Warp 包含 32 个 **Thread**。
2. **物理映射层（芯片实体绑定）**：
   - **Grid → SM 阵列**：硬件工作分配器将 256 个 Block 分派给 132 个 SM（124 个 SM 各领 2 个 Block，8 个 SM 各领 1 个 Block），全部在一个波次内并发驻留。
   - **Block → SM 内 Sub-core**：以领到 2 个 Block（共 16 个 Warp、512 个线程）的 SM 0 为例，SM 将这 16 个 Warp 静态均分给 4 个 Sub-core，每个 Sub-core 固定托管 4 个 Warp（128 个线程），直至这些 Warp 执行完毕退出（寄存器上下文常驻该 Sub-core 的 64 KB Register File 中，生命周期内不跨 Sub-core 迁移）。
3. **动态时间层（单个 Sub-core 逐周期流水）**：
   - 以托管了 Warp 0、4、8、12 的 Sub-core 0 为例：周期 1 选中 Warp 0，向 LD/ST 发射读取 `X[0..31]` 的指令，Warp 0 进入等显存状态；周期 2 零开销切换至 Warp 4 发射读取 `X[128..159]`；后续周期依次为其余 Warp 发射读 `X` 与读 `Y` 指令。
   - 数百周期后 Warp 0 的数据回到寄存器，Warp Scheduler 再次选中 Warp 0：Sub-core 0 内的 **32 个 FP32 CUDA Core 在 1 个时钟周期内齐步启动**，同时算出 32 个元素的和 `H[0..31]`，随后发射写回指令。

对照观察紧随其后的 `rmsnorm` Kernel：若按“1 个 Block 负责 1 个 Token 的 4096 维归约”设计，在 Batch Size = 16 时该 Grid 仅产生 **16 个 Thread Block**，硬件分配器只能将其派给 16 个 SM，其余 116 个 SM 全程闲置——这正是第四章 DCGM 出现 `GRACT` 高但 `SMACT` 极低（仅约 12%）的物理成因。

</details>

### 3. Host–Device 异步执行、CUDA Graph 与算子融合

GPU 依赖 CPU（Host）发起全部计算与数据搬运任务，两者通过**异步命令队列**解耦：CPU 调用 `cudaLaunchKernel` 将内核启动描述符写入驱动队列后立即返回，继续执行后续 Python/C++ 逻辑；GPU 按序从队列取出命令并在芯片上执行。

这套异步流水线由三个基本构件协作运转：

- **CUDA Stream（流）**：一条有序的 GPU 命令队列。同一 Stream 内的 Kernel 与 Memcpy 严格按提交顺序串行执行；不同 Stream 相互独立，硬件在资源允许时可将计算 Stream 与通信或拷贝 Stream 并行重叠。
- **CUDA Event 与同步点**：Event 是插入 Stream 中的硬件时间戳标记，用于跨 Stream 依赖协调（`cudaStreamWaitEvent`，仅在 GPU 侧等待目标 Stream，保持 CPU 继续前进）或精确计时。与之相对，**Host 同步点**（如 `cudaDeviceSynchronize()`、`cudaStreamSynchronize()`，或 PyTorch 中将单个 GPU 标量读回 CPU 的 `.item()` 与动态条件分支拷贝）会阻塞 CPU 直至 GPU 清空队列，打断提前排队的流水线优势。
- **Launch Overhead（发射开销）**：每次从 Python 经 PyTorch 派发一个 CUDA Kernel，都要经历 Python 解释、框架分发、参数组装与驱动入队，耗时通常在数微秒到十几微秒。Prefill 阶段单个大 GEMM 耗时数百微秒，CPU 发射开销被完全隐藏；而在小 batch Decode 阶段，轻量算子（RMSNorm、RoPE、小形状投影）在 GPU 上仅执行 3–10 微秒，CPU 发射速度跟不上 GPU 消费速度，GPU 时间线上便出现密集的**执行气泡（Bubble）**。

在硬件层面，**整片 GPU 在同一时刻支持并发执行多个 Kernel**，实际并发度取决于 Stream 依赖与 SM 资源余量：
- **同 Stream 内**：严格按序串行，后一个 Kernel 需等前一个 Kernel 的全部 Thread Block 退出后才上卡（Hopper 架构引入的 **PDL，Programmatic Dependent Launch** 仅支持存在依赖的前后两核在前核收尾阶段做轻微首尾重叠）。
- **跨 Stream 或 CUDA Graph 并行分支**：无数据依赖的多个 Kernel 可同时占用整张 GPU 的不同 SM，只要单 SM 的寄存器、Shared Memory 与 Block 槽位尚有余量，甚至可以在**同一个 SM 内并发驻留**不同 Kernel 的 Block（典型如计算 Stream 的 GEMM 与 NCCL Stream 的 `AllReduce` 重叠，或基于 MPS/MIG 的多进程共享）。
- **`nsys` 时间线上多数时段呈单核排队的成因**：一方面，Transformer 主干（`Norm → QKV GEMM → Attention → O 投影 → 残差加`）天然是强依赖串行链；另一方面，单个大 GEMM 启动的 Block 数远超 132 个 SM，跨 Stream 的其他 Kernel 往往需等到大核进入尾波、空出部分 SM 时才能插缝启动（**Tail Overlap**）。因此，高性能推理引擎常通过限制计算 Kernel 的 SM 上限或借助 CUDA **Green Context** 为通信 Kernel 预留少量 SM，确保计算与通信在物理上稳定并发。

针对小算子密集执行的瓶颈，现代推理引擎广泛采用两种互补机制——**CUDA Graph** 与 **算子融合（Kernel Fusion）**：

- **CUDA Graph（计算图重放）**：保持原有各 Kernel 的实现不变，在预热阶段按若干典型 Batch Size 录制整段前向计算拓扑（包含全部 Kernel 节点、依赖边及预分配的静态显存地址）；运行期将本步输入拷入固定缓冲后，仅通过一次 `cudaGraphLaunch` 将整张图整体交由 GPU 硬件连续调度。数百次 Python 与驱动发射开销被压缩为单次提交，Decode 阶段的 CPU 侧气泡随之大幅消除。
- **算子融合（Kernel Fusion）**：将相邻多个独立算子的计算代码改写或编译合并为**单个 Kernel**（例如把 `Residual Add + RMSNorm + FP8 Quant` 合并为一核，或把 FlashAttention 中的 $$QK^\top$$、Softmax 与 $$PV$$ 合并为一核）。数据只需从 HBM 读入一次，中间张量全程保留在 SM 内部的 **Register / Shared Memory** 中直接消化，最后写回一次 HBM；在大幅削减显存带宽流量的同时，顺带减少了 Kernel Launch 次数。

![多个独立 Kernel、CUDA Graph 与算子融合的执行对比（CPU 侧 vs GPU 侧）]({{ '/assets/static/gpu_profiling/execution_modes_comparison.svg' | relative_url }})

从 CPU 侧与 GPU 侧分别审视，三者的本质区别如下表所示：

| 观察视角 | 对比维度 | 多个独立 Kernel（Eager） | CUDA Graph（重放多核） | 算子融合（合并为 1 核） |
| --- | --- | --- | --- | --- |
| **CPU 侧** | 分发与驱动发射次数 | $$N$$ 次独立 Launch，小算子下易成为瓶颈 | 整图仅 1 次 `cudaGraphLaunch` | 仅 1 次 Launch（覆盖 $$N$$ 个算子） |
| **CPU 侧** | 动态形状与控制流灵活性 | 最高，原生支持动态 Shape 与分支 | 依赖静态拓扑与固定显存地址（通常按档位预录多张图） | 支持动态 Shape，需手写 CUDA/Triton 或借助编译器生成 |
| **GPU 侧** | 实际执行的 Kernel 数量 | $$N$$ 个独立 Kernel | 仍为 **$$N$$ 个独立 Kernel** | **1 个**融合后的 Kernel |
| **GPU 侧** | Kernel 间同步与空隙 | 存在 CPU 发射气泡 + 核间硬件切换 | 消除 CPU 气泡，节点间仍存在 Grid 级硬件栅栏 | 无中间 Grid 级同步，全流程在单次 Grid 调度内完成 |
| **GPU 侧** | 中间张量存放位置 | 写回 Global Memory（经 L2 落 HBM），下核重读 | 仍经 Global Memory（小张量可命中 L2，大张量落 HBM） | 驻留在 SM 内 **Register / Shared Memory** 直接消费 |
| **GPU 侧** | 对 Roofline 算术强度的影响 | 算术强度低，HBM 流量最大 | 单个 Kernel 访存量与算术强度基本不变 | 显著降低总 HBM 读写量，**抬高有效算术强度** |
| **GPU 侧** | SM 资源压力（寄存器 / SMEM） | 各 Kernel 独立申请，压力分散 | 与 Eager 相同 | 单核逻辑变重，寄存器或 SMEM 占用上升，需权衡 Occupancy |

在 vLLM、SGLang、TensorRT-LLM 等生产推理引擎中，两者采用**叠加协作**的范式：**先通过算子融合**将高频相邻的轻量算子与 Attention 链路合并为更少、更省 HBM 带宽的粗粒度 Kernel，**再用 CUDA Graph** 将整层乃至整步前向的这批 Kernel 整体打包提交，同时压低访存流量与 CPU 发射气泡。

<details markdown="1">
<summary>工程边界：CUDA Graph 的静态约束与算子融合的代价</summary>

- **CUDA Graph 的边界**：Graph 要求录制期间全部显存地址与执行拓扑保持静态，面对变长请求或含动态分派的算子（如 PagedAttention 元数据或 MoE 路由），推理引擎通常按离散 Batch Size 档位预录多张图并做 Padding，或在动态算子处切分为**分段图（Piecewise CUDA Graph）**。此外，Graph 内部相邻节点切换时，GPU 硬件仍需等待前一个 Kernel 的全部 Thread Block 退出后再派发下一节点，尾波效应会在每个节点末尾独立出现。
- **算子融合的边界**：融合粒度受限于单 SM 的物理寄存器与 Shared Memory 预算，过度融合可能压低 Occupancy 甚至触发寄存器溢出（Register Spill 到 Local Memory/HBM），反而拖慢速度；同时要求相邻算子的并行切分维度相互兼容（例如逐元素算子易与前驱或后继融合，跨维度全局归约或矩阵乘则需借助分块重计算等专用算法，如 FlashAttention）。

</details>

---

## 二、LLM 推理负载特征与性能瓶颈模型

掌握硬件结构之后，需要将视角切回推理业务本身：不同阶段下调大 Batch Size 引起的吞吐与延迟分叉，以及 FP8 量化在 Decode 线性层与长上下文 Attention 中的收益差异，均由推理两阶段的负载特征与 **Roofline 模型**共同决定。

### 1. 业务指标与两阶段执行特征

LLM 在线推理通常关注三个核心业务指标：

- **TTFT（Time To First Token）**：用户发出请求到收到第一个输出 Token 的时间，主要由**排队等待**和 **Prefill 阶段**决定。
- **TPOT / ITL（Time Per Output Token / Inter-Token Latency）**：相邻两个生成 Token 之间的时间间隔，由 **Decode 阶段**的单步前向耗时决定。
- **系统吞吐（Tokens/s）**：单位时间内所有并发请求产出的总 Token 数，体现整张卡（或整个集群）的资源变现效率。

把单个推理步（Iteration）的端到端耗时拆开，在时间线上总可以归结为三部分之和：

$$
T_{\mathrm{step}} = T_{\mathrm{host\_exposed}} + T_{\mathrm{gpu\_exec}} + T_{\mathrm{comm\_exposed}},
$$

其中 $$T_{\mathrm{host\_exposed}}$$ 是未能被 GPU 执行隐藏的 CPU 调度、发射与同步开销，$$T_{\mathrm{gpu\_exec}}$$ 是 GPU 上实际执行计算与访存的时间，$$T_{\mathrm{comm\_exposed}}$$ 是未能与计算重叠的多卡通信等待时间。

尽管 Prefill 与 Decode 跑的是同一份模型权重和同一套 Transformer 层结构，它们在硬件眼里却是**两种截然不同的工作负载**。以单层中占比最高的线性投影 $$Y = X W$$ 为例，设输入激活 $$X$$ 包含 $$B$$ 个待处理 Token（隐藏维度 $$d_{\mathrm{in}}$$），权重矩阵 $$W$$ 的形状为 $$d_{\mathrm{in}} \times d_{\mathrm{out}}$$，单参数字节数为 $$b_w$$（FP16/BF16 时 $$b_w = 2$$，FP8 时 $$b_w = 1$$）。忽略偏置项，本次矩阵乘的浮点运算量与需要从 HBM 读取的字节数分别约为：

$$
\mathrm{FLOPs} \approx 2 B d_{\mathrm{in}} d_{\mathrm{out}}, \qquad \mathrm{Bytes} \approx b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a (B d_{\mathrm{in}} + B d_{\mathrm{out}}),
$$

其中 $$b_a$$ 为激活张量的单元素字节数。当 Token 数 $$B$$ 远小于隐藏维度 $$d_{\mathrm{in}}, d_{\mathrm{out}}$$（典型 LLM 的隐藏维度在 $$4096$$ 至 $$8192$$ 以上）时，访存流量几乎完全被权重读取主导，由此得到**算术强度（Arithmetic Intensity，每搬运 1 字节数据所做的浮点运算次数）**：

$$
I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}} \approx \frac{2 B d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}}} = \frac{2 B}{b_w}\quad (\mathrm{FLOPs/Byte}).
$$

这个极简公式直接揭示了两阶段的分野：

- **Prefill 阶段**：单个长 Prompt 或一次 Chunked Prefill 批次包含数百到数千个 Token（$$B \sim 512$$–$$8192$$），同一份从 HBM 读出的权重被复用于数千个 Token 的计算，算术强度高达数百至数千 FLOPs/Byte。此时矩阵乘牢牢落在**算力受限（Compute-bound）**区间，Tensor Core 成为决定 TTFT 的核心资源。
- **Decode 阶段**：每个活跃请求每步仅生成 1 个新 Token，并发 batch size 较小时（例如 $$B = 1$$–$$32$$），权重复用率极低，算术强度远低于硬件拐点；与此同时，Attention 算子还需要为每个请求遍历完整的历史 **KV Cache**（长度为 $$S$$），每处理 1 个查询 Token 就要流式读出整条历史 KV 序列，算术强度基本固定在极低水平（与 $$S$$ 无关，近似为常数级）。因此 Decode 阶段本质上是**显存带宽受限（Memory-Bandwidth-bound）**与**发射延迟受限（Latency-bound）**的混合体。

### 2. Roofline 模型与推理优化的力学解释

**Roofline 模型**用一条折线把算力上限与带宽上限放进同一个坐标系，给出了任意算子在特定 GPU 上的理论性能天花板：

$$
P_{\mathrm{attained}} \le \min\bigl(P_{\mathrm{peak}},\; I \cdot BW_{\mathrm{HBM}}\bigr),
$$

其中 $$P_{\mathrm{peak}}$$ 为对应数据精度的硬件计算峰值（FLOPS），$$BW_{\mathrm{HBM}}$$ 为实测可达的 HBM 显存带宽（Bytes/s），$$I$$ 为算子的算术强度（FLOPs/Byte）。斜坡段（带宽屋顶）与水平段（算力屋顶）的交点称为**硬件拐点（Ridge Point）**：

$$
I^\ast = \frac{P_{\mathrm{peak}}}{BW_{\mathrm{HBM}}}.
$$

代入 H100 SXM 的典型规格（FP16 稠密 Tensor Core 峰值约 $$989\ \mathrm{TFLOPS}$$，HBM3 理论带宽 $$3.35\ \mathrm{TB/s}$$），可以得到非常直观的数字：

- **FP16 精度下**：拐点 $$I^\ast_{\mathrm{FP16}} \approx 989 / 3.35 \approx 295\ \mathrm{FLOPs/Byte}$$。结合前面的线性层近似公式 $$I \approx 2B / b_w = B$$（$$b_w = 2$$），这意味着单次线性投影需要至少 **$$B \approx 295$$ 个有效 Token**，才能跨过拐点，真正把 H100 的 FP16 Tensor Core 算力吃满；在 $$B < 295$$ 时，无论计算单元多强，算子速度完全受限于 HBM 搬运权重的速度。
- **FP8 精度下**：Tensor Core 峰值翻倍至约 $$1979\ \mathrm{TFLOPS}$$，HBM 带宽不变，拐点翻倍至 $$I^\ast_{\mathrm{FP8}} \approx 590\ \mathrm{FLOPs/Byte}$$；由于权重字节减半（$$b_w = 1$$），线性层算术强度变为 $$2B$$，跨过拐点所需的有效 Token 数依然在 $$B \approx 295$$ 附近——但在拐点左侧的 Decode 访存受限区，FP8 直接将权重搬运体积减半，因而带来接近 2 倍的带宽加速；在拐点右侧的 Prefill 算力受限区，FP8 则利用翻倍的 Tensor Core 峰值获得提速。

![Roofline 模型与 LLM 推理优化力学图（以 Hopper H100 SXM 为例）]({{ '/assets/static/gpu_profiling/h100_roofline_model.svg' | relative_url }})

用 Roofline 坐标系可以统一解释主流 LLM 推理优化技术的底层作用机理：

| 推理优化技术 | 在 Roofline / 硬件上的直接作用 | 主要收益阶段 |
| --- | --- | --- |
| **Continuous Batching** | 增大单步有效 Token 数 $$B$$，让线性层在 Roofline 上向右移动，靠近拐点 | 提升 Decode 吞吐（分摊权重访存） |
| **权重量化（W8A8 / W4A16）** | 降低 $$b_w$$ 减少权重 HBM 搬运量（访存区直接提速）；配合低精度 Tensor Core 抬高 $$P_{\mathrm{peak}}$$ | Decode 降延迟，FP8/INT8 亦利好 Prefill |
| **GQA / MLA（注意力架构优化）** | 大幅压缩单个 Token 的 KV Cache 字节数，降低长上下文 Attention 的 HBM 读流量 | 长序列 Decode 吞吐与显存容量 |
| **算子融合（FlashAttention、Fused Norm/MoE）** | 消除中间结果回写与重读 HBM，抬高复合算子的有效算术强度，同时减少 Launch 次数 | 全阶段降访存、消气泡 |
| **投机解码（Speculative Decoding）** | 单步并行验证多个草稿 Token，将 Decode 权重读取的复用率从 $$1$$ 抬高到 $$k+1$$，把算子沿斜坡向右推 | 小 Batch Decode 显著降 TPOT |
| **Chunked Prefill（Prefill/Decode 混批）** | 将 Prefill Token 与 Decode Token 拼入同一批次，用 Prefill 的高 $$B$$ 顺带“搭便车”掩盖 Decode 权重读取 | 平衡 TTFT 与 TPOT，压榨整卡算力 |

### 3. 推理系统的四类典型瓶颈画像

基于上述硬件与负载模型，线上与线下遇到的绝大部分推理性能问题，都可以归纳到以下四类瓶颈之一（同一服务在不同阶段可能呈现不同瓶颈）：

1. **Host 与调度受限（Launch / CPU Bound）**：GPU 算力和带宽都远未吃满，时间线上充斥着段间空隙。典型诱因包括小 batch 下未启用或频繁回退 CUDA Graph、Python 侧调度器/采样后处理耗时过长、隐藏的 CPU–GPU 同步点（如 `.item()`）、以及 CPU 核争抢或 Python GIL 阻塞。
2. **显存带宽与访存受限（Memory Bound）**：GPU 连续繁忙、HBM 带宽接近硬件上限（或虽然带宽读数不高，但因非合并访问、L2 Cache 抖动、Shared Memory Bank Conflict 导致大量无效流量）。常见于 Decode 阶段的权重读取、超长上下文的 KV Cache 扫描以及未融合的逐元素操作。
3. **算力与流水线受限（Compute / Latency Bound）**：Prefill 大矩阵或大 Batch 下 Tensor Core 接近饱和；或者实际 TFLOPS 远低于理论值，根因在于数据类型未命中 Tensor Core、矩阵维度未对齐（导致 Tile 浪费）、小规模网格触发尾波效应，或同步屏障阻塞了 SM 发射。
4. **并行通信受限（Communication Bound）**：多卡张量并行（TP）每层两次 `AllReduce`、流水线并行（PP）的跨阶段气泡、或者 MoE 专家并行（EP）的 `All-to-All` 暴露在关键路径上。既可能是带宽受限（跨机 RDMA 或 PCIe 传输大张量），也可能是延迟受限（小 batch Decode 时几十 KB 的高频 AllReduce，绝大部分耗时花在通信启动与同步握手，而非数据线速传输）。

---

## 三、性能分析工具全景与底层采集机制

确定了可能存在的四类瓶颈，下一步是选择恰当的观测仪器。工程实践中常见的低效模式有两种：要么只看 `nvidia-smi`，面对虚高的利用率束手无策；要么一上来就用 `ncu` 扫整个推理进程，结果程序慢上百倍甚至触发通信超时。要做到按需取用，需要先理解这些工具共享的底层数据来源。

### 1. 共同底座：NVML、CUPTI 与硬件性能计数器

表面上看，NVIDIA 与 PyTorch 生态的性能工具繁多，底层却高度统一，主要依托芯片和驱动提供的三套基础设施：

- **硬件性能计数器（PMU / Hardware Performance Counters）**：GPU 芯片在 SM、L2 Cache、显存控制器和 NVLink 接口内部埋设了专用硬件计数电路，能够精确统计时钟周期数、Tensor Core 活跃周期、Warp 停顿原因分布、L2 缓存扇区命中次数和 HBM 读写事务数。一个关键硬件约束在于：**芯片内的物理计数器寄存器数量有限，单次执行无法同时采集所有几百项微架构事件**。这一约束直接决定了上层工具的形态——监控类工具（DCGM）只挑选少量可并发采集的宏观聚合指标常驻采样；微架构分析工具（`ncu`）则必须将同一个 Kernel 重复执行数十次（Kernel Replay），每轮切换一组计数器，最终拼出完整画像。
- **NVML（NVIDIA Management Library）**：面向系统管理与监控的轻量 C 接口，通过驱动读取功耗、温度、频率、显存占用及粗粒度硬件采样指标。`nvidia-smi` 与 DCGM 均基于 NVML 及其配套的硬件遥测引擎构建，几乎不侵入被测进程的执行路径。
- **CUPTI（CUDA Profiling Tools Interface）**：CUDA 官方提供的进程内回调与跟踪接口，提供三大核心能力——拦截每次 CUDA Runtime/Driver API 调用（Callback API）、记录 GPU 异步 Kernel/Memcpy/Sync 的高精度硬件时间戳（Activity API），以及配置和读取 PMU 计数器（Profiling API）。**PyTorch Profiler（底层为 Kineto）、Nsight Systems（`nsys`）与 Nsight Compute（`ncu`）都构建在 CUPTI 之上**，差异在于它们挂接的回调深度、采集粒度以及与 CPU/框架语义的关联方式。

在上述底层采集能力之外，工程中还常配合 **NVTX（NVIDIA Tools Extension）** 使用。NVTX 是 NVIDIA 提供的轻量级代码标注库（支持 C/C++ 与 Python，如 PyTorch 的 `torch.cuda.nvtx`），用于在应用或框架代码中主动标记业务阶段区间（Range）与瞬时事件（Marker）。CUPTI 负责捕获底层的驱动调用与 GPU Kernel，NVTX 则把上层语义（如 `prefill_step`、`layer_0/attn`）注入采集流；未挂载剖析工具时开销可忽略，启用剖析后既可在 `nsys` 中生成对齐的业务时间线标尺，也可供 `ncu` 按区间精准过滤目标 Kernel。

![NVIDIA GPU 四层性能分析工具与底层采集架构]({{ '/assets/static/gpu_profiling/profiling_tools_layers.svg' | relative_url }})

### 2. 四层工具体系对比

从上到下，四层工具呈现出清晰的权衡曲线：**观测粒度越细，定位根因越精准，运行时开销与数据体积也越大，对生产服务的侵入性越高。**

| 观测层级 | 代表工具 | 核心观测视角 | 时间/空间粒度 | 运行开销与扰动 | 生产可用性 | 核心诊断目标 |
| --- | --- | --- | --- | --- | --- | --- |
| **设备与集群监控** | `nvidia-smi`、DCGM、`dcgm-exporter` | 整卡与集群级的 SM、Tensor、HBM、NVLink、功耗/频率画像 | 毫秒至秒级，整卡聚合 | 极低（通常 < 1%） | 可长期常驻生产 | 硬件算力与带宽真实饱和度、空闲空转比例与功耗/温度降频状态 |
| **框架与应用剖析** | PyTorch Profiler（Kineto）、vLLM/SGLang 内置 Trace、Perfetto | Python 调用栈、ATen 算子、张量形状、显存分配与 CUDA Kernel 映射 | 微秒级，算子/步级 | 中到高（开 stack/memory 时显著放大 CPU 开销） | 仅适合按需短时开启 | 热点模型层与 Python 算子耗时分布、隐式同步、碎算子群与显存峰值 |
| **系统级时间线** | Nsight Systems（`nsys`）+ NVTX | CPU 线程/OS 调度、CUDA API、多 Stream、CUDA Graph、NCCL 与 GPU 指标曲线 | 纳秒~微秒级，全进程/多卡级 | 低到中（密集微秒小核时有一定 CUPTI 开销） | 线下压测首选，线上可短时定向抓取 | GPU 气泡成因、CUDA Graph 捕获与重放形态及多卡通信-计算重叠度 |
| **单 Kernel 微架构** | Nsight Compute（`ncu`） | 单次 Kernel 在 SM 内部的流水线吞吐、Roofline、Warp Stall、缓存命中与合并访存 | 时钟周期级，单个 Kernel Launch | 极高（Kernel Replay 带来数十至数百倍减速） | 严禁直接挂生产；需线下剥离单算子复现 | 热点 Kernel 偏离 Roofline 屋顶的微架构瓶颈（访存、同步或计算流水） |

### 3. 基准测时原则与 `cudaEvent`

在深入四个工具之前，必须明确一项贯穿所有优化工作的基本纪律：**诊断归诊断，基准测时归基准测时。** 任何进程内 Profiler 都会引入不同程度的观测者效应（Observer Effect），测得的绝对耗时只能用于相对占比判断，优化前后的真实收益必须依靠无侵入基准测试来确认。

而在编写推理单算子或单步微基准时，直接用 CPU 侧的 `time.perf_counter()` 包裹 GPU 调用是常见错误——由于 Host–Device 异步提交，CPU 计时器测到的往往只是任务入队耗时。规范的 GPU 计时遵循三项原则：

1. **充分 Warmup**：首次执行往往混杂 CUDA 上下文初始化、Triton/TorchInductor JIT 编译、cuBLAS 算法启发式搜索、显存分配器冷启动以及 CUDA Graph 捕获，必须在正式计时前空跑若干轮。
2. **使用 `cudaEvent` 精确记时**：在目标工作流前后向同一 Stream 插入 `start` / `end` 两个 `cudaEvent`，等待 `end` 完成后由驱动直接读取 GPU 硬件时钟差值，消除 CPU 同步唤醒抖动。若测试包含完整 Host 调度链路（如端到端 Decode 单步），则需在计时区间首尾均做 `torch.cuda.synchronize()`，把 CPU 发射与 GPU 执行一并纳入。
3. **控制缓存与多轮统计**：对于极短的独立算子，连续重复运行会命中热的 L2 Cache，测出虚高的带宽；必要时在迭代间写入一块大于 L2 容量的缓冲张量主动刷新 L2，并汇报中位数与 P95/P99 分位而非单次最小值。

---

## 四、核心工具深度解析：方法、指标与性能影响

本章逐层拆解四类核心工具。每一节均聚焦推理引擎工程中最常落地的采集方式、核心指标的硬件含义，以及必须规避的测量失真与开销边界。

### 1. 设备与集群观测：`nvidia-smi` 与 DCGM

#### `nvidia-smi` 的 `GPU-Util` 误区

排查推理性能时，工程师最容易被 `nvidia-smi` 中的 `GPU-Util`（GPU 利用率）误导。在 NVML 定义中，**`GPU-Util` 表示过去一个采样窗口（通常数百毫秒）内，至少有一个 CUDA Kernel 在 GPU 上处于执行状态的时间百分比**。

这个定义带来两个重要推论：

- 如果一个仅启动了 1 个 Thread Block（只占用 132 个 SM 中的 1 个）的小算子连续不断在卡上运行，或者一个低效算子因为严重等待访存而慢吞吞地跑满整个时间窗口，`GPU-Util` 都会显示 **100%**。
- 反过来，在小 batch Decode 阶段，如果单步执行时间里 40% 是 GPU 气泡，即便每个 Kernel 跑满全部 HBM 带宽，`GPU-Util` 也只会停留在 60%。

因此，`GPU-Util` 本质上衡量的是“卡上有没有活干（时间占有率）”，完全不能说明“卡上的算力和带宽用了多少”。要拿到真实硬件画像，必须升级到 **DCGM（Data Center GPU Manager）** 的硬件性能计数器指标（Profiling Metrics，基于芯片 DCP 硬件遥测，支持 Volta/Ampere/Hopper/Blackwell 等数据中心 GPU）。

#### DCGM 核心指标与组合判读

DCGM 通过 `dcgmi dmon`（命令行实时观测）或 `dcgm-exporter`（导出至 Prometheus/Grafana）暴露一组细粒度硬件占比指标。对 LLM 推理最具诊断价值的核心字段如下：

```bash
# 每 500ms 采集一次关键硬件指标：
# 1001:GRACT  1002:SMACT  1003:SMOCC  1004:TENSO  1005:DRAMA
# 1009:PCITX  1010:PCIRX  1011:NVLTX  1012:NVLRX
dcgmi dmon -e 1001,1002,1003,1004,1005,1009,1010,1011,1012 -d 500
```

DCGM 的上述指标均为**整张 GPU 输出 1 个汇总值**（占比类指标为 `0.0–1.0` 归一化比例，吞吐类指标为整卡链路总带宽），而非逐 SM 独立输出。各指标的精确定义与空间聚合口径自宏观到微观递进如下：

- **`GRACT`（Graphics/Compute Engine Active，整卡引擎级）**：采样周期内，GPU 计算/图形引擎处于活跃状态（至少有 1 个 SM 在执行 Kernel，不包含独立 Copy Engine 的纯 DMA 拷贝）的硬件时钟周期占比。语义上与 `nvidia-smi` 的 `GPU-Util` 同属“整卡有没有活干”（即使全卡只有 1 个 SM 跑 1 个 Block 也会显示 `1.0`），但 `GRACT` 来自芯片 PMU 时钟周期级连续计数，能准确捕捉微秒级短核间的 GPU 气泡。
- **`SMACT`（SM Active，全卡 SM 平均）**：先对每颗 SM 统计“至少驻留 1 个活跃 Warp 的周期占比”，再对**全卡全部 SM 取算术平均**。例如 H100（132 SM）上某算子仅占 16 个 SM 跑满全程、其余 116 个 SM 空闲时，`GRACT` 接近 `1.0`，而 `SMACT` 仅为 $$16 / 132 \approx 0.12$$。`GRACT` 高而 `SMACT` 偏低，直接指向**并行度不足或严重尾波效应**。
- **`SMOCC`（SM Occupancy，全卡 SM 平均）**：采样周期内，所有 SM 上实际常驻的活跃 Warp 均值与全卡硬件最大常驻 Warp 总容量（H100 为 $$132 \times 64 = 8{,}448$$ 个 Warp）的比值，等价于各 SM 各自占用率在全卡上的算术平均。恒满足 $$\mathrm{GRACT} \ge \mathrm{SMACT} \ge \mathrm{SMOCC}$$——例如全部 132 个 SM 均有任务（`SMACT = 1.0`），但每个 SM 平均仅驻留 16 个 Warp，则 `SMOCC` 为 $$16 / 64 = 0.25$$。
- **`TENSO`（Tensor Core Active，全卡 SM 平均）**：采样周期内，各 SM 的 Tensor Core 流水线处于执行指令状态的周期占比，在全卡全部 SM 上取平均（部分 GPU 与 DCGM 版本还支持按精度细分 `FP16A` / `FP32A` / `FP64A` 等）。Prefill 阶段的核心算力健康指标。
- **`DRAMA`（DRAM Active，全卡显存接口平均）**：采样周期内，全卡全部 HBM 显存控制器/通道正处于数据读或写传输状态的平均周期占比，直接近似反映实测显存带宽占理论 HBM 带宽屋顶的利用率。Decode 阶段的核心带宽健康指标。
- **`NVLTX` / `NVLRX` 与 `PCITX` / `PCIRX`（整卡物理链路聚合吞吐）**：整张 GPU 所有 NVLink 通道（或整条 PCIe 接口）在发送（TX）与接收（RX）两个方向上的**聚合字节吞吐率**（Bytes/s），用于量化 TP/EP 通信负荷以及 KV Offload/Host 传输开销。

把这几个指标组合起来看，在接入任何重型 Profiler 之前就能完成初步分流：

| 典型指标组合画像 | 硬件物理含义 | LLM 推理中的常见诱因 | 下一步优先工具 |
| --- | --- | --- | --- |
| `GRACT` 低（如 < 70%） | GPU 存在大量时间空洞 | 小 batch Eager 发射气泡、CPU 调度/分词阻塞、隐式同步或通信等待 | `nsys` / PyTorch Profiler |
| `GRACT` 高 + `SMACT` 低 | 整卡有任务在跑，但大量 SM 闲置 | 小形状算子 Grid 过小、严重尾波效应、单 Block 归约或采样算子耗时过长 | `nsys` 定位算子，再查切分逻辑 |
| `SMACT` 高 + `DRAMA` 高 + `TENSO` 低 | 显存带宽吃满，算力富余 | 典型的 Decode 访存受限（正常现象，需增大 Batch、量化或优化 KV 体积） | 优化算法/批大小；或用 `ncu` 查是否冗余访存 |
| `SMACT` 高 + `TENSO` 高 | Tensor Core 流水线高度饱和 | 健康的 Prefill 或大 Batch 矩阵计算状态 | 接近硬件屋顶，考虑更低精度（如 FP8）或算法剪枝 |
| `SMACT` 高 + `DRAMA` 低 + `TENSO` 低 | SM 都在忙，既没跑满带宽也没跑满 Tensor Core | 算子未命中 Tensor Core（退化到 CUDA Core）、大量标量/逐元素计算、共享内存 Bank Conflict 或同步停顿 | `nsys` 锁定慢算子，转入 `ncu` 查 Warp Stall |
| `GRACT` 波动 + `NVLTX/RX` 尖峰 | 计算间歇性被多卡通信打断 | TP AllReduce 或 MoE All-to-All 未重叠、负载不均产生 Straggler | 多卡 `nsys` 对比各 Rank 时间线 |

#### 性能影响与边界

DCGM 的底层计数由 GPU 硬件遥测单元周期汇总，对业务进程的运行时开销通常低于 1%，非常适合作为线上推理集群的常驻观测底座。其局限同样明确：它只提供整卡维度的宏观时间片统计，无法把低效归因到具体某个模型层或算子；此外，若在监控中同时订阅过多互斥的底层计数器，硬件会进行分时复用（Multiplexing），降低极短脉冲信号的精度，并且共享卡或 MIG 环境下需关注权限与实例隔离粒度。

---

### 2. 框架级剖析：PyTorch Profiler（Kineto）与推理引擎 Trace

当 DCGM 提示存在明显气泡或某个阶段效率异常时，需要把硬件执行与推理代码关联起来。PyTorch 内置的 **PyTorch Profiler**（底层采用 Kineto 库 + CUPTI）能直接把 Python 调用栈、PyTorch ATen 算子名、输入张量形状与 GPU Kernel 对齐到同一条时间线上，并导出为标准的 Chrome Trace JSON，用浏览器打开 [Perfetto UI](https://ui.perfetto.dev/) 即可交互式检查。

#### 精准控制采集窗口与引擎集成

推理服务不能全程打开 Profiler，必须跳过预热期、仅录制稳态下的极少数迭代步。在独立脚本中，通过 `schedule` 精确控制窗口：

```python
import torch
from torch.profiler import ProfilerActivity, profile, schedule

prof_schedule = schedule(wait=2, warmup=3, active=3, repeat=1)

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=prof_schedule,
    record_shapes=False,    # 初次排查建议先关闭，减少 CPU 开销
    with_stack=False,       # 仅在需要回溯 Python 源码行号时局部开启
    profile_memory=False,   # 排查显存峰值或 OOM 时再单独开启
    on_trace_ready=lambda p: p.export_chrome_trace("trace_decode.json"),
) as prof:
    for step in range(8):
        run_one_inference_step()
        prof.step()
```

在 vLLM、SGLang 等成熟推理引擎中，通常已内置围绕 Kineto 的控制钩子（例如 vLLM 通过设置 `VLLM_TORCH_PROFILER_DIR` 并向服务发送 `/start_profile` 与 `/stop_profile` 请求动态启停）。线上联调或压测时，可以先让服务预热至稳态并发、捕获完 CUDA Graph，再发送请求抓取 1–2 秒内的十几个连续步，避免在 trace 里混入启动噪声。

#### Perfetto 时间线读图要点

打开导出的 Trace 后，时间线自上而下依次展示 CPU 主线程（Python / ATen / CUDA Runtime）与 GPU 各个 Stream 上的 Kernel 与 Memcpy。阅读时沿着三条线索展开：

1. **利用 Flow 箭头建立因果关联**：选中 GPU 轨上某段异常漫长或位置靠后的 Kernel，Perfetto 会画出指向 CPU 侧 `cudaLaunchKernel`（或 `cudaGraphLaunch`）的连线，向上一层即对应的 `aten::` 算子或自定义 Op，一眼确认是谁触发了该 Kernel。
2. **捕捉隐式同步（CPU 侧的“长条阻断”）**：如果看到 CPU 轨上出现宽大的 `cudaStreamSynchronize` 或 `cudaMemcpyAsync`（从 Device 到 Host 拷贝 4–8 字节小标量），同时下方 GPU 在此之后出现整段空白，几乎可以断定代码里存在类似 `if tensor.item() > 0:`、`.cpu()` 或动态索引触发的隐式同步。在 LLM 推理循环中，哪怕每步只有一次提前同步，都会破坏 CPU 提前发射下一批任务的流水线。
3. **区分“碎算子群”与“单点慢算子”**：若 GPU 轨被大量 2–5 微秒的 `elementwise_kernel`、`index_kernel` 填满且中间布满间隙，说明需要算子融合或 CUDA Graph；若少数几个 `gemm` / `flash_attn` 占据了绝大部分时长，则应核对输入形状（`record_shapes=True`）是否符合预期，或进入底层工具分析算子效率。

#### 性能影响与观测失真

PyTorch Profiler 最大的陷阱在于**配置不当会严重扭曲时间线**：

- 开启 `with_stack=True` 会迫使 Python 在每个算子派发时抓取完整调用栈，开启 `record_shapes=True` 与 `profile_memory=True` 会增加大量元数据记录与锁竞争。
- 在 Prefill 阶段，单算子本身很长，这些 CPU 开销可能尚不显眼；但在小 batch Decode 阶段，原本几微秒的派发动作会被拉长数倍，**直接制造出大量“原本不存在的 GPU 气泡”**，让工程师误判为 CPU 瓶颈。

因此，最佳实践是**两阶段采集**：第一轮保持 `record_shapes=False`、`with_stack=False`、`profile_memory=False`，先拿到贴近真实的 GPU 时间线和气泡分布；确认需要归因某几个 Python 算子或排查显存峰值时，再做第二轮局部开启。此外，PyTorch Profiler 看不清 OS 线程调度、CUDA Graph 内部展开有限、对 C++/NCCL 底层细节支持较弱——当问题越过框架层，就需要切换到 Nsight Systems。

---

### 3. 系统级时间线剖析：Nsight Systems（`nsys`）

**Nsight Systems（`nsys`）** 是推理引擎与系统工程师日常使用频率最高、投入产出比最高的主力工具。它站在整个操作系统的高度，以 C++ 级极低开销将 CPU 线程调度、CUDA API、所有 Stream 上的 GPU Kernel、CUDA Graph 内部节点、NCCL 通信以及芯片硬件指标曲线对齐到纳秒级统一时间轴上。

#### 面向 LLM 推理的关键采集策略

直接用默认参数跑 `nsys profile python serve.py` 往往会踩两个坑：一是服务初始化与模型加载长达数十秒，生成的 `.nsys-rep` 文件动辄数 GB 难以打开；二是默认折叠 CUDA Graph 内部细节，看不清图内耗时分布。面向推理的推荐采集组合如下：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt,cublas,cudnn \
  --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --gpu-metrics-device=all \
  --sample=none \
  --cpuctxsw=none \
  -o llm_infer_trace \
  python benchmark_infer.py
```

每个核心开关都有明确的工程意图：

- **`--capture-range=cudaProfilerApi` + `--capture-range-end=stop`**：将采集开关交给被测代码中的 `torch.cuda.profiler.start()` / `stop()`（或推理引擎内置的 profile API）。服务启动、权重加载、Warmup 与 CUDA Graph 捕获全程零录制，只在进入稳态后精准截取 5–10 个 Prefill/Decode 步，文件体积可控且聚焦核心路径。
- **`--cuda-graph-trace=node`**：默认配置（`graph` 模式）下，整个 CUDA Graph 在时间线上只显示为一条整块区间；切换为 `node` 后，`nsys` 会展开录制并显示图内每一个 Kernel 节点的起止时间与间隙。需要注意，节点展开会略微增加 Graph 重放的观测开销，若要核对整图绝对延迟，建议以 `graph` 模式再复核一次。
- **`--gpu-metrics-device=all`**：周期性采样硬件计数器（默认几十 kHz 量级），在时间线上直接叠加 `SM Active`、`Tensor Active`、`DRAM Read/Write Throughput` 与 `NVLink` 带宽曲线。将上方的硬件曲线与下方的具体 Kernel 垂直对齐，往往几秒钟就能定位是哪一个算子拖垮了整步效率。
- **`--trace=cuda,nvtx,osrt,...` 与 NVTX 埋点**：在推理引擎的关键阶段（如 `scheduler_step`、`prepare_inputs`、`prefill_step`、`decode_step`、`layer_0/attn`、`layer_0/moe`、`sample_tokens`）用 `torch.cuda.nvtx.range_push/pop` 标注业务范围。时间线上有了 NVTX 标尺后，几千个晦涩的底层 Kernel 名称立刻变得结构清晰。
- **控制 CPU 采样开关**：初步排查 GPU 侧问题时可先设 `--sample=none --cpuctxsw=none` 保持时间线清爽与低开销；一旦发现明显的 CPU 空白或线程卡顿，再开启 CPU 周期采样与上下文切换跟踪定位具体的 Python/C++ 热点函数或抢核问题。

#### 时间线诊断的四个核心切入点

打开 Nsight Systems GUI 加载 `.nsys-rep` 后，建议按以下四个切入点系统检查：

1. **GPU 气泡（Bubble）的精确溯源**：放大任意一段 GPU 空白区间，垂直向上对齐看 CPU 线程与 CUDA API 轨。
   - 若空白期间 CPU 正在执行某段 Python 逻辑或等待锁，且直到空白结束才发出下一个 `cudaLaunchKernel`，属于 **Host 发射滞后**。
   - 若 CPU 早已提交了一串 Kernel，但 GPU 仍在等待，检查是否存在跨 Stream 的 `cudaStreamWaitEvent` 或 `ncclKernel` 阻塞，属于 **依赖/通信等待**。
   - 若 CPU 线程在此期间处于 OS 睡眠态（开启 `cpuctxsw` 后可见），则需排查进程间 IPC（如 Frontend 与 EngineCore 之间的 ZMQ/SHM 往返）、网络收发或 CPU 绑核争抢。
2. **CUDA Graph 形态与回退核查**：在 Decode 步中确认实际走的是 `cudaGraphLaunch` 而非逐算子发射；对于分段图（Piecewise CUDA Graph，如 vLLM 中在 Attention 处切分 Graph），观察每段 Graph 之间是否因 CPU 准备元数据或非图算子重新引入了大片空隙。
3. **多卡通信与计算重叠（Overlap）**：多卡推理（如 `TP=8`）时，`nsys` 可以同时采集多个进程/多张卡的时间线。把各卡的 Compute Stream 与 NCCL Stream 上下对齐，直观度量两个指标：
   - **Exposed Communication（暴露通信时间）**：计算 Stream 停下来干等 `ncclDevKernel_AllReduce` 或 `AllToAll` 完成的净时长。
   - **Straggler（慢卡效应）**：对比 8 张卡进入同一个 `AllReduce` 的起始时刻。如果 7 张卡早已进入通信等待，只有 1 张卡晚到数毫秒（常见于 MoE 专家负载不均、某张卡承担了额外的调度/采样任务，或单卡发生温度降频），那么其余 7 张卡看到的漫长 `AllReduce` 其实是在等那张慢卡，而非网络本身慢。
4. **H2D / D2H 拷贝与内存分配异常**：检查时间线上是否意外出现了耗时的 `cudaMalloc` / `cudaFree`（显存分配器未命中缓存池触发同步驱动分配）或大量分页内存（Pageable Memory）拷贝（会迫使驱动经由临时缓冲中转并引发隐式同步）。

#### 性能影响与边界

相比 PyTorch Profiler，`nsys` 的原生 C++ 捕获路径轻量许多，常规配置下对推理吞吐的影响通常在个位数百分比以内。但仍有两类边界需留意：其一，当开启 `--cuda-graph-trace=node` 且图内包含上千个微秒级短核时，节点级事件记录会拉长重放耗时；其二，开启高频率 `--python-backtrace` 或全量 `osrt` 追踪时会显著加重 CPU 负担与磁盘写压力。因此，保持小窗口录制与按需开启扩展项，是获得干净时间线的关键。

---

### 4. 单 Kernel 微架构剖析：Nsight Compute（`ncu`）

当 `nsys` 已经把范围缩小到少数几个“耗时占比高、且实测效率远低于理论预期”的关键算子（例如自定义 PagedAttention、FlashMLA、量化 GEMM、MoE GroupGEMM 或融合 Norm）时，就需要请出显微镜——**Nsight Compute（`ncu`）**。`ncu` 深入单个 Kernel 在 SM 内部的执行周期，拆解算力管线、访存层级和 Warp 停顿原因。

#### Kernel Replay 机制与单算子剥离策略

`ncu` 与 `nsys` 最大的架构差异在于 **Kernel Replay（内核重放）机制**。如第三章所述，GPU 芯片单次能同时记录的 PMU 硬件计数器数量有限，为了填满 `ncu` 默认或完整报告中的数百至上千项微架构指标，`ncu` 会自动拦截目标 Kernel，在显存中保存其涉及的输入输出状态，然后**连续重放该 Kernel 数十次**（每次采集不同组计数器），最后汇总成一份完整报告。

这一机制决定了 `ncu` 只适用于定向剥离后的局部剖析，直接作用于完整推理服务会带来三个后果：

1. **数十至数百倍的局部减速**：每个被选中的 Kernel Launch 耗时暴涨，若不对整个推理进程做严格过滤，跑完一步可能需要数十分钟。
2. **分布式通信超时与破坏**：在多卡 TP/EP 推理中，单卡被重放拖慢极易触发 NCCL Watchdog 超时；且涉及跨卡同步或非幂等原地更新（in-place 写且依赖外部状态）的 Kernel 在重放时可能挂死或产出异常。
3. **正确的工作流是“剥离复现 + 精准过滤”**：先从 `nsys` 或引擎日志中记下慢算子的准确输入 Shape、数据类型、KV Cache 布局与参数配置，写一个十几行的独立 PyTorch/Triton 单算子复现脚本，再用 `ncu` 精准狙击该算子的 1–2 次 Launch：

```bash
# 按正则匹配目标 Kernel，跳过前 5 次 Warmup Launch，只剖析 1 次
# 初次定位可用 --set roofline（重放次数少）；深度诊断再用 --set full
ncu \
  --set full \
  --kernel-name regex:"flash_fwd|cutlass.*gemm" \
  --launch-skip 5 \
  --launch-count 1 \
  -o kernel_report \
  python repro_single_op.py
```

若必须在较大流程中直接过滤，也可结合 `--nvtx --nvtx-include "decode_attn/"` 仅剖析指定 NVTX 区间内的内核。

#### 核心指标体系与逐层解读

`ncu` 完整报告包含几十张图表，按**“先定性（SOL 与 Roofline）→ 再找停顿根因（Warp Stall）→ 最后查访存与并发细节（Memory & Occupancy）”**的四步顺序阅读即可迅速定位要害：

1. **GPU Speed of Light（SOL）——先判定瓶颈归属**
   报告最顶部的两个百分比是全局罗盘：**`Compute (SM) Throughput`**（SM 内最高活跃算术流水线的峰值占比）与 **`Memory Throughput`**（各级存储系统中最高活跃路径的峰值占比）。
   - **一项显著偏高（如 > 60%–80%）**：瓶颈清晰——Memory 高则重点优化数据搬运量与压缩（算子融合、量化、访存布局），Compute 高则聚焦算术指令效率（检查是否走 Tensor Core、Tile 切分与指令流水）。
   - **两项同时偏低（如均 < 40%）**：这是最值得深挖的**延迟受限或并行度不足（Latency-bound）**信号，说明硬件既没跑满算力也没跑满带宽，资源被浪费在等待、同步、尾波或调度开销上。

2. **Roofline 图表——看清距离屋顶的余量**
   在 `--set roofline` 或 `--set full` 视图中，`ncu` 会基于实测数据绘制该 Kernel 的精确 Roofline 坐标点（同时展示 HBM、L2、L1 三层带宽屋顶以及 FP16/FP32/Tensor Core 算力屋顶）。重点观察两点：该点落在拐点左侧还是右侧（确认理论瓶颈类别），以及该点与上方屋顶之间的垂直落差（即通过算子级优化还能榨取的理论 Headroom）。

3. **Warp State Statistics——停顿周期归因分析**
   当 SOL 偏低或与 Roofline 屋顶存在显著落差时，**Warp Stall Reasons** 是最直接的病因清单。报告统计平均每发射一条指令所经历的周期数（Cycles Per Issued Instruction），并将其拆解为不同停顿原因的占比：

| 核心 Warp Stall 指标 | 硬件含义 | 推理算子中的典型根因与信号 |
| --- | --- | --- |
| **`Stall Long Scoreboard`** | 等待长延迟操作返回结果，主要是 L2 / HBM 全局显存读取（或跨 SM 访存） | Decode KV Cache / 权重读取延迟未被充分隐藏；缺乏异步预取（`cp.async` / TMA）或并发 Warp 数不足 |
| **`Stall Short Scoreboard`** | 等待短延迟操作结果，常见为 Shared Memory 读取、特殊函数或局部数据依赖 | Shared Memory Bank Conflict 导致读写延迟拉长，或紧邻指令间存在串行数据依赖链 |
| **`Stall Wait` / `Stall Barrier`** | 等待执行依赖就绪，或在 `__syncthreads()` 屏障处等待同 Block 其他 Warp 到达 | 线程块内负载不均（部分 Warp 提前到达屏障空等），或同步屏障插入过密 |
| **`Stall Math Pipe Throttle` / `MIO Throttle`** | 目标算术管线或内存指令队列（MIO）已塞满，发射器暂时无法送入同类新指令 | 若发生在 Tensor Core 管线，说明计算高度饱和；若发生在 `MIO`（Shared Memory / 特殊指令队列），说明局部访存或 SFU 指令（如密集 Softmax `exp`）过载 |
| **`Stall Drain` / `Stall LG Throttle`** | 等待本地/全局内存指令队列腾出空位（LG）或等待结束前写回落盘（Drain） | 全局访存请求发射过密且未向量化（大量窄位宽标量读写塞满队列） |
| **`Stall Not Selected`** | Warp 已经完全就绪，仅因本周期调度器选择了同 Sub-core 内另一个就绪 Warp | **健康信号**——说明 SM 上并发 Warp 充足，调度器始终有活可派，延迟隐藏良好 |

4. **Memory Workload Analysis 与 Launch / Occupancy——验证细节假设**
   - **访存合并与缓存体检**：在 Memory Chart 中观察 Global Load/Store 的 **L1/L2 命中率**以及 **Sectors per Request**。GPU 以 32 字节（Sector）为单位从显存/缓存取数；若一个 Warp 的 32 个线程访问连续 4 字节浮点数，只需 4 个 32B Sector（合并效率 100%）；若因步幅过大（Strided Access）或 Paged KV Cache 索引零散导致每个线程各自踩中不同 Sector，实际 HBM 流量会成倍放大，表象就是“HBM 带宽拉满，但有效算子吞吐极低”。在 Shared Memory 部分则重点查看是否存在 **Bank Conflict**（同一 Warp 访问落入同一 Bank 导致请求被串行拆分为多个 Wavefront）。
   - **Occupancy 与波次检查**：对照 `Theoretical Occupancy`（受限于寄存器数、Shared Memory 与 Block Size 的理论上限）与 `Achieved Occupancy`（实测均值）。若理论值很高但实测值极低，常意味着 Grid 中 Block 总数太少或 Block 之间执行时长严重不均（长尾 Block 拖垮末期 Occupancy，如变长序列 Attention 未做好负载均衡切分）。

#### 测量失真与环境控制参数

解读 `ncu` 报告里的绝对时间与带宽数字时，有两个默认行为必须心里有数：

- **锁频策略（`--clock-control`）**：`ncu` 默认采用 `--clock-control=base`，强制把 GPU 核心频率锁定在标称基础频率（Base Clock），以消除动态睿频（Boost Clock）与温度波动，保证修改代码前后的对比严格可复现。副作用是 `ncu` 报告中的 `Duration` 会明显慢于真实运行耗时。如需观察贴近真实频率的行为，可改用 `--clock-control=none`，但此时需注意散热与功耗波动带来的方差。
- **缓存刷新策略（`--cache-control`）**：`ncu` 默认采用 `--cache-control=all`，在每次 Replay 前清空 L2 Cache，避免后续重放占了前一次的缓存便宜。这保证了独立算子的冷缓存测量公平性，但如果推理流水线中某个高频权重或短 KV 块在真实端到端执行时本来就常驻 L2，`ncu` 测得的 HBM 流量就会偏保守、延迟偏高。

---

## 五、LLM 推理性能分析的端到端方法论

把硬件机制、瓶颈模型与四层工具串成一套稳定可复用的工程闭环，才能在实际优化中避免盲目试错。

### 1. 自顶向下的漏斗式排查流程

面对一次推理性能调优任务，始终坚持**从宏观到微观、先排除系统气泡再深挖算子微架构**的漏斗顺序。越靠近漏斗顶部，改动成本往往越低、整体收益往往越大——消除一半的 CPU 发射气泡或去掉一次多余的同步，通常比把单个 Kernel 的微架构效率从 75% 抠到 85% 见效快得多。

```mermaid
flowchart TB
    S0["1. 构造可复现基准负载<br/>固定 Prompt/Output 长度与并发度，记录 TTFT / TPOT / 吞吐"]
    S1["2. 设备层定性（DCGM）<br/>检查 GRACT / SMACT / TENSO / DRAMA / NVLink 与是否降频"]
    D1{"是否存在明显空洞<br/>或通信尖峰？"}
    S2["3. 系统级时间线剖析（nsys + NVTX / PyTorch Profiler）<br/>定位气泡来源、CUDA Graph 形态、同步点与多卡通信重叠"]
    D2{"耗时大头是否已收敛到<br/>特定低效 GPU Kernel？"}
    S3["4. 单算子剥离与微架构诊断（ncu）<br/>用独立复现脚本查 SOL / Roofline / Warp Stall / 合并访存"]
    S4["5. 实施针对性优化<br/>系统层（Graph/批调度/通信重叠）或算子层（融合/访存/量化）"]
    S5["6. 无侵入回归验证<br/>关闭全部 Profiler，在真实负载下复测 SLO 与吞吐"]

    S0 --> S1 --> D1
    D1 -->|"是（GRACT 偏低或抖动）"| S2
    D1 -->|"否（GPU 连续繁忙但吞吐不达预期）"| S2
    S2 --> D2
    D2 -->|"否（根因在 CPU/同步/Graph/通信调度）"| S4
    D2 -->|"是（热点 Kernel 效率远低于屋顶）"| S3 --> S4
    S4 --> S5
    S5 -.->|"未达目标，进入下一轮迭代"| S1
```

### 2. 典型 LLM 推理瓶颈速查对照

下表汇总推理引擎工程中六类高频性能症状，展示如何将服务现象、工具指标、硬件根因与优化动作一一对应：

| 典型现象 | 首选工具与关键观测信号 | 底层硬件与系统根因 | 常见优化方向 |
| --- | --- | --- | --- |
| **小 Batch Decode 的 TPOT 偏高，时间线充满间隙** | DCGM `GRACT` 偏低；`nsys` 见 GPU 轨大量微秒级空洞，CPU 侧持续发射或出现 `cudaStreamSynchronize` | Launch Overhead 超越短核执行时间，或存在 `.item()` 等隐式同步打断异步流水线 | 启用/覆盖 Full CUDA Graph；消除前向与采样链路中的 Host 同步；使用异步输出拷贝（Async Output） |
| **`nvidia-smi` 显示 100%，但服务吞吐远低于预期** | DCGM 显示 `GRACT` 高，但 `SMACT` 低或 `TENSO`/`DRAMA` 双低；`nsys` 叠加 GPU Metrics 定位低效区间 | 算子网格过小触发尾波效应、数据类型退化未走 Tensor Core，或存在大量低算术强度碎算子 | 合并细碎算子；检查矩阵维度对齐与精度回退；调整 Attention/GEMM 分块（如 Split-K / FlashDecoding 提升 Decode 并行度） |
| **长上下文场景下 Decode 延迟随长度陡增** | DCGM `DRAMA` 逼近上限；`nsys` 见 Attention Kernel 占比跃升；`ncu` 见 `Stall Long Scoreboard` 主导 | Attention 每步遍历全量历史 KV Cache，HBM 读取量随上下文长度线性膨胀 | 开启 KV Cache 量化（FP8 KV）；采用 GQA/MLA 架构与前缀缓存（Prefix Caching）；启用 FlashDecoding 分块并行减少单请求长尾 |
| **开启 FP8 量化后，Prefill TTFT 未如期接近减半** | `nsys` 发现新增大量动态量化/反量化 Kernel 或 Layout 转换；`ncu` 见 GEMM 实际未命中 FP8 Tensor Core 或受限于前驱访存 | 量化缩放开销抵消了算力收益，或短序列/小形状仍落在访存与发射开销区 | 将动态量化融合进前驱算子（如 Fused RMSNorm + FP8 Quant）；核对 GEMM 后端是否真正调度到 FP8 CUTLASS/cuBLASLt 内核 |
| **多卡 TP 推理扩展效率随卡数增加骤降** | DCGM `NVLTX/RX` 周期尖峰；多卡 `nsys` 见每层 `AllReduce` 暴露占比大，或各 Rank 进入通信时刻明显错位 | 小张量高频通信受限于延迟；PCIe/跨机拓扑瓶颈；或单卡任务不均引发全员等 Straggler | 采用融合通信（如 AllReduce + Residual + RMSNorm）；小包切换 Custom AllReduce / NVLS；检查拓扑亲和与负载平衡 |
| **MoE 模型推理吞吐波动大、多卡利用率不均** | 多卡 `nsys` 见 `All-to-All` 前后存在大段空闲，不同 Rank 的 GroupGEMM 耗时差异显著 | 路由热专家倾斜导致个别 Rank 成为 Straggler；通信与计算串行执行未重叠 | 引入专家负载均衡（EPLB）与冗余热专家；启用微批次双流通信计算重叠（Dual-Batch Overlap）；合并小专家分派减少启动次数 |

### 3. 工程实践中的常见测量陷阱

性能分析不仅依赖工具，也依赖严谨的实验纪律。以下是推理优化中容易引发误判的四个常见陷阱：

1. **混用“诊断数据”与“基准报告”**：带着 PyTorch Profiler（尤其是 `with_stack=True`）或 `nsys --cuda-graph-trace=node` 跑出来的吞吐和 TPOT 不能作为最终性能数据。每次给出优化结论前，必须在关闭全部 Profiler 的纯净环境下复测。
2. **在动态变长流量下直接对比两个版本**：Continuous Batching 引擎在真实流量下每一步的 Prefill/Decode 混合比例、KV Cache 命中率与 Batch Size 都在剧烈波动。抓 Profile 对比改动前后时，应固定请求集合、固定随机种子（或关闭采样早停 `ignore_eos=True` 固定输出长度）、预热稳定后再采集相同步数的窗口。
3. **忽略热启动与编译期污染**：首次运行时，Triton Autotune、TorchInductor 编译、cuBLAS 工作空间搜索与 CUDA Graph 捕获会造成秒级乃至分钟级抖动。若未通过 `wait`/`warmup` 或 `cudaProfilerApi` 将这些阶段切出采集窗口，时间线和统计汇总都会严重失真。
4. **遗漏硬件外围状态（降频与拓扑错配）**：在深入分析代码之前，花十秒钟核查基础环境往往能省去数小时冤枉路——通过 `nvidia-smi -q -d CLOCK,PERFORMANCE` 确认 GPU 未触发功耗墙（`SW Power Cap`）或温度墙（`HW Thermal Slowdown`）降频，通过 `nvidia-smi topo -m` 确认多卡通信走的是预期中的 NVLink/NVSwitch 而非意外降级到 PCIe 跨 NUMA 转发。

---

## 六、总结与后续衔接

NVIDIA GPU 推理性能分析是一套自上而下逐层缩小假设空间的验证体系：**硬件架构**决定了算力、带宽与异步执行的物理规律，**Roofline 模型**把 LLM 的 Prefill 与 Decode 映射到可量化的瓶颈坐标，**四层观测工具**则在极低开销的全局遥测与高侵入的微架构显微镜之间提供了逐级放大的视角。

在日常推理优化中，先用 DCGM 看清整卡资源画像，再用 `nsys`（配合 NVTX 与 CUDA Graph 展开）或轻量化 PyTorch Profiler 扫清气泡、同步与通信瓶颈，最后仅对真正拖后腿的少数关键算子剥离复现并用 `ncu` 做微架构诊断，就能以最小的观测代价稳定定位根因，把硬件潜能真正转化为服务层的低延迟与高吞吐。

### 章节前后衔接

- [GPU 集群硬件拓扑与底层通信体系]({% link _llm/gpu_cluster_topology_and_comm.md %})：补充卡间与机间互联（NVLink/NVSwitch、RDMA 与 NCCL 通信模型），与本文聚焦的单卡 SM 微架构及局部存储层次形成互补。
- [低精度数值格式与量化推理工程]({% link _llm/low_precision_quantization.md %})：结合本文 Roofline 模型中的算术强度与算力屋顶移动规律，展开 FP8/FP4/INT4 格式设计、量化误差控制与 vLLM V1 落地开销。
- [LLM 推理核心 GPU 算子原理与优化]({% link _llm/llm_gpu_kernels.md %})：承接本文 `ncu` 对单 Kernel 的诊断指标，深入 FlashAttention、PagedAttention、MLA 与 Fused MoE 内核内部的 SRAM 分块与通信-计算重叠实现。
- [推理图编译、CUDA Graph 与内核融合]({% link _llm/llm_graph_compile_and_fusion.md %})：系统展开本文第 1 章涉及的 Piecewise CUDA Graph 切分、TorchInductor 编译与算子融合机制。
- {% include book_ref.html id="tuning_cases" %}：作为第三部分收官，沿用本文的漏斗排查方法论与测量准则，拆解长上下文 Prefill、低并发 Decode 与多卡 MoE/PD 分离的端到端实战调优案例。

---

## 参考资料与版本边界

- **NVIDIA 硬件架构与编程模型**：
  - NVIDIA Hopper / Blackwell Architecture Whitepapers（GPC/TPC/SM 拓扑、WGMMA、`tcgen05`、TMA 与 Thread Block Cluster 规范）
  - *CUDA C++ Programming Guide*（执行模型、Stream/Event 同步、CUDA Graph 与内存访问合并语义）
- **性能剖析工具链文档**：
  - NVIDIA Data Center GPU Manager (DCGM) Documentation（Profiling Metrics `GRACT`/`SMACT`/`SMOCC`/`TENSO`/`DRAMA`/`NVLTX`/`PCITX` 语义）
  - NVIDIA CUPTI、Nsight Systems (`nsys`) 与 Nsight Compute (`ncu`) User Guides（PMU 采集、Kernel Replay 与 Warp Stall 指标定义）
  - PyTorch Profiler (Kineto) 文档与 Perfetto Trace 查看器
- **性能建模文献**：
  - Williams, Waterman, and Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM, 2009
