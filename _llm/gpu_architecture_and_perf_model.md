---
layout: post
title: GPU 硬件架构、互联阶梯与性能模型
tags: llm gpu cuda architecture nvlink roofline performance
date: 2026-12-09
featured: false
invisible: true
---

* TOC
{:toc}

第二部分从推理引擎视角拆解了请求控制流、KV Cache 管理、连续批处理调度与分布式并行架构；第三部分则下潜到硬件与执行底层，回答决定推理吞吐与延迟上限的根本问题：模型计算怎样落在芯片的计算单元与存储层次上，以及为什么不同阶段会撞上截然不同的物理天花板。

作为第三部分的共同前置底座，本章沿**“单卡芯片微架构 → CUDA 执行与异步流水 → 多卡及集群物理互联阶梯 → Roofline 与 $$\alpha\text{-}\beta$$ 性能建模”**建立一套统一的物理图景与定量标尺。后续的低精度量化、核心 GPU 算子、图编译与 CUDA Graph、分布式通信体系以及性能剖析工具链，都将直接复用本章确立的硬件实体与瓶颈模型。

---

## 一、单卡 GPU 硬件架构与存储层次

性能工程的起点，是将上层软件的算子与指标锚定到芯片内部的物理硬件实体。理解现代数据中心 GPU 的关键，是看清“算力分布在哪里、数据存放在哪里、二者之间存在怎样的带宽与延迟鸿沟”。

### 1. 芯片物理拓扑与 SM 内部计算单元

现代 NVIDIA 数据中心 GPU（以 Ampere A100、Hopper H100 与 Blackwell B200 为代表）的核心设计哲学是**用极高的芯片面积占比堆叠算术单元与寄存器，依靠海量并行线程的零开销切换来隐藏显存访问延迟**。与 CPU 依赖大容量多级缓存和复杂分支预测压低单线程延迟不同，GPU 的目标是将整卡吞吐推向极限。

从芯片物理拓扑自顶向下看，一颗 GPU 按 **`GPU → GPC → TPC → SM → Sub-core`** 逐级组织：

- **GPC（Graphics Processing Cluster，图形处理集群）**：芯片最高层级的计算模块分区（完整版 Hopper GH100 包含 8 个 GPC），内部集成多个 TPC 及高速局部互联网络。
- **TPC（Texture Processing Cluster，纹理处理集群）**：位于 GPC 与 SM 之间的物理单元；在 Ampere、Hopper 与 Blackwell 架构中，**每个 TPC 固定包含 2 个 SM**。
- **SM（Streaming Multiprocessor，流式多处理器）**：承载指令调度与算术计算的基本核心集群。

日常编写 CUDA 程序主要面向 SM 级资源，GPC 与 TPC 两级物理组织在工程上带来两项实际影响：其一是**芯片良率分级（Binning）常以 TPC 为单位屏蔽瑕疵电路**（例如完整 GH100 芯片包含 8 个 GPC、72 个 TPC 共 144 个 SM，量产版 H100 SXM 启用 66 个 TPC，即 **132 个 SM**）；其二是**片上物理局部性**——Hopper 引入 Thread Block Cluster 后，同一个 Cluster 内的多个线程块会被硬件调度到同一个 GPC 内的 SM 上，通过 GPC 内部高速网络互访彼此的 Shared Memory（DSMEM），减少绕行全局 L2 的开销。

![NVIDIA GPU 整芯拓扑、存储层次与互联通路（以 Hopper H100 SXM 为例）]({{ '/assets/static/gpu_profiling/gpu_chip_topology.svg' | relative_url }})

进入单个 **SM** 内部，算力资源被对称切分为 4 个 **Sub-core（Processing Block）**。每个 Sub-core 拥有独立的 **Warp Scheduler**（线程束调度器）、指令发射单元、**Register File（寄存器堆）**，以及多条专用执行流水线；4 个 Sub-core 共享同一块可动态切分的 **L1 Cache / Shared Memory** 与异步搬运引擎：

- **Tensor Core**：执行低精度矩阵乘加（MMA / WGMMA / `tcgen05`）的专用硬件单元，承载 LLM 推理中 GEMM 与 Attention 的绝大部分算力。一个算子能否逼近标称 TFLOPS，首要取决于计算是否命中 Tensor Core 流水线。
- **CUDA Core（FP32 / INT32）与 SFU（Special Function Unit）**：负责标量浮点、整数地址计算、逐元素运算（残差加、RoPE、RMSNorm）以及指数、倒数、开方等超越函数（如 Softmax 中的 $$\exp$$ 与激活函数）。
- **LD/ST 与 TMA**：负责地址翻译、缓存访问以及 Hopper 引入的张量内存加速器（Tensor Memory Accelerator，TMA）——后者支持单线程发起多维张量块在 HBM/L2 与 Shared Memory 间的异步搬运，释放普通线程的地址计算压力。

![单个 SM 内部微架构（以 Hopper H100 为例）]({{ '/assets/static/gpu_profiling/gpu_sm_architecture.svg' | relative_url }})

### 2. 存储层次：容量、带宽与延迟数量级

理解单卡性能瓶颈的核心参考系是各级存储的**容量、带宽与延迟数量级**。下表以 H100 SXM（Hopper 架构）为基准给出单卡及接口层级的典型规格：

| 存储层级 | 物理位置与共享范围 | 典型容量（H100 参考） | 带宽数量级 | 访问延迟数量级 | 推理中的典型数据角色 |
| --- | --- | --- | --- | --- | --- |
| **Register File** | SM 内各 Sub-core 私有，线程独占 | 256 KB / SM（全卡 ~33 MB） | 极高（单周期级，全卡百 TB/s 级） | ~1 周期 | 矩阵乘累加器、当前计算的局部 Tile |
| **Shared Memory / L1 Cache** | 单 SM 内所有线程块共享（容量可动态切分） | 256 KB / SM（全卡 ~33 MB） | 极高（全卡数十 TB/s 级） | ~20–30 周期 | FlashAttention 的 $$Q/K/V$$ 分块、GEMM Shared Tile、Block 内归约缓冲 |
| **L2 Cache** | 全卡所有 SM 共享（一致性汇聚点） | 50 MB | ~10–12 TB/s | ~200 周期 | 热点小权重、跨 Block 复用激活、高频 KV 块与小包通信数据 |
| **HBM（Global Memory）** | 片外显存堆栈，全卡共享 | 80 GB | ~3.35 TB/s | ~400–600 周期 | 模型权重、全量 KV Cache、大尺寸中间激活张量 |
| **NVLink / NVSwitch** | 节点内多卡直连网络 | — | 900 GB/s（双向，NVLink 4） | 微秒级 | 张量并行 AllReduce、节点内 MoE All-to-All |
| **PCIe Gen5 x16** | CPU 与 GPU 间总线 | — | ~63 GB/s（单向理论） | 微秒级 | Token 控制面拷贝、Host DRAM 分层 KV 卸载 |

表格揭示了一条决定推理优化方向的基本规律：**数据每向外退一层存储，访问延迟放大约一个数量级、有效带宽收缩数倍**。因此，后续各章的片上分块（Tiling）、FlashAttention、低比特量化与算子融合，共同目标都是把中间数据尽可能留在 Register、Shared Memory 或 L2 中消化，并缩减落盘到 HBM 的字节数。

在芯片物理通路上，NVLink 跨卡访问与主机 PCIe DMA 均穿过全芯片共享的 **L2 Cache 一致性汇聚点（Point of Coherence）**。得益于写回（Write-back）策略，Decode 阶段的小块热数据（如几百 KB 的 `AllReduce` 激活或步级元数据）写入 L2 后尚未刷回 HBM 即可被远端或本地 SM 消费；而模型权重加载或大张量流式通信因超出 L2 容量，主体流量仍落盘到 HBM。

<details markdown="1">
<summary>补充解析：NVLink / PCIe 通信的 L2 缓存行为与三代 GPU 演进主线</summary>

1. **NVLink 跨卡访问中的两端 L2 行为**：
   - **归属端（目标 GPU 侧）**：目标卡 L2 是一致性汇聚点，刚写入的小块激活或通信数据仍热驻留在目标卡 L2 时，远端经 NVLink 发来的读请求可直接在目标卡 L2 命中返回，无需回读 HBM。
   - **发起端（源 GPU 侧）**：为避免跨卡缓存一致性失效，源卡经 NVLink 读取远端显存的数据通常绕过本地 L1，在本地 L2 也不长期驻留。
2. **软件向硬件传递缓存提示的手段**：Ampere 起支持通过 L2 Persistence API（`cudaAccessPolicyWindow`）将高频小缓冲设为 `persisting`、流式大张量设为 `streaming`；底层 PTX 指令也支持 `.L2::evict_last` / `.L2::evict_first` 修饰符。
3. **从 Ampere 到 Hopper 再到 Blackwell 的三条推理演进主线**：
   - **Tensor Core 精度持续下探**：从 FP16/BF16 到 Hopper 原生 FP8，再到 Blackwell 原生 FP4（MXFP4 / NVFP4），同步压缩显存搬运与成倍推高矩阵算力峰值。
   - **数据搬运、计算与累加器解耦**：从 Ampere 的 `cp.async` 到 Hopper 的 TMA 与 Thread Block Cluster（DSMEM），再到 Blackwell 引入 256 KB/SM 专用张量内存（TMEM）与单线程异步 `tcgen05` 指令，持续加深异步重叠流水。
   - **多卡互联域持续扩张**：NVLink 带宽翻倍并从单机 8 卡拓展至 Blackwell NVL72 整机柜 72 卡无阻塞域，大幅抬高 TP 与 Wide-EP 的扩展上限。

</details>

---

## 二、CUDA 执行模型与 Host–Device 异步流水

有了硬件静态拓扑，还需要明确并行任务怎样调度到 SM 上执行，以及 CPU（Host）与 GPU（Device）之间如何协作。

### 1. 从 Kernel Launch 到 Sub-core 物理映射

在 CUDA 编程模型中，**Kernel（内核函数）**是在 GPU 上以 **SPMD（Single Program, Multiple Data）** 方式运行的并行函数模板。深度学习框架中的每一个算子（GEMM、Attention、RMSNorm、RoPE），底层都会拆解为一次或多次 **Kernel Launch（内核启动）**；**1 次 Kernel Launch 严格对应 1 个 Grid**，每次 Launch 的 Grid 规模随当前输入形状动态指定。

运行时，CUDA 四级逻辑层次自顶向下映射到明确的芯片实体：

| 逻辑层次（CUDA 抽象） | 映射的物理硬件实体（H100 参考） | 调度与执行机制 |
| --- | --- | --- |
| **Grid（网格）**（1 次 Kernel Launch） | 整张 GPU（GigaThread Engine + 132 SM） | 硬件工作分配器将 Grid 内的全部 Thread Block 动态派发至空闲 SM |
| **Thread Block（CTA，线程块）** | 单个 **SM**（Cluster 模式落在同一 **GPC**） | 整体驻留于同一 SM，Block 内线程经 Shared Memory 与 `__syncthreads()` 协作 |
| **Warp（线程束，32 连续线程）** | 单个 **Sub-core**（1 个 Warp Scheduler + 32 FP32 / 16 INT32 / 1 Tensor Core / 4 SFU） | 32 宽 SIMT 并行引擎：每周期挑出 1 个就绪 Warp 齐步发射 1 条指令；硬件数少于 32 的单元由硬件自动多周期流水走完；分支分化时按 32 位谓词掩码串行执行各路径（Warp Divergence） |
| **Thread（线程）** | Sub-core 内 1 份私有寄存器 + 1 条算术通道 | 独占 Register File 中的寄存器上下文，在所属 Warp 驱动下处理单个数据切片 |

### 2. 延迟隐藏、Occupancy 与尾波效应

一次 HBM 读取需要 400–600 个时钟周期，GPU 在高访存延迟下维持高吞吐的核心机制是 **Latency Hiding（延迟隐藏）**。每个 SM 同时常驻大量活跃 Warp（Hopper 单 SM 最多支持 64 个常驻 Warp，均分至 4 个 Sub-core，每 Sub-core 最多托管 16 个），全部执行上下文实时保存在物理 Register File 中。当 Warp A 发出 HBM 读指令进入等待状态时，Sub-core 的 Warp Scheduler 在**下一个时钟周期以零切换开销**选中已就绪的 Warp B 发射指令，从而将访存延迟遮盖在其他 Warp 的计算之下。

由此引出两项贯穿算子优化与性能剖析的关键现象：

- **Occupancy（占用率）**：SM 上实际活跃的 Warp 数与硬件上限（如 64）的比值。单 SM 的物理寄存器总量（65,536 个 32 位寄存器，单线程上限 255）、Shared Memory 容量以及最大 Block 槽位数构成硬约束——单个线程申请寄存器越多（超限会触发 Register Spill 至慢速 Local Memory/HBM），或单 Block 申请 Shared Memory 越大，可同时驻留的 Block 越少。高 Occupancy 是隐藏访存延迟的手段；当算子已通过寄存器分块获得充足指令级并行或打满 Tensor Core 管线时，30%–50% 的 Occupancy 往往即可跑出比强行压低寄存器换来的 100% Occupancy 更高的吞吐。
- **Wave Quantization（尾波效应）**：GPU 的 SM 数量固定（如 H100 为 132 个）。若某 Kernel 每个 SM 恰好同时驻留 1 个 Block，启动 132 个 Block 可在 1 个“波次（Wave）”内满载完成；若因批量或分块设置启动了 140 个 Block，余下的 8 个 Block 会开启第 2 波，导致整卡在第二波期间超过 90% 的 SM 空转，总耗时接近翻倍。

<details markdown="1">
<summary>端到端示例：从 Kernel Launch 到 Sub-core 逐周期执行</summary>

以 H100（132 个 SM）上运行 Decode 阶段的残差加算子 `H = X + Y`（Batch Size = 16，隐藏维度 $$D = 4096$$，共 $$65{,}536$$ 个 FP32 元素，每线程处理 1 个元素）为例：

1. **逻辑切分**：1 次 `residual_add` Kernel Launch 生成 1 个 Grid；按每 Block 256 线程切分，得到 **256 个 Thread Block**，每 Block 含 8 个 Warp。
2. **物理映射**：硬件分配器将 256 个 Block 派给 132 个 SM（124 个 SM 各领 2 个 Block，8 个 SM 各领 1 个 Block），1 个波次并发驻留。以领到 2 个 Block（16 个 Warp）的 SM 0 为例，4 个 Sub-core 各固定托管 4 个 Warp，上下文常驻各自 64 KB Register File 直至退出。
3. **逐周期延迟隐藏**：Sub-core 0 周期 1 发射 Warp 0 的 HBM 读指令，周期 2 零开销切至 Warp 4 发射读指令，依次铺满其余 Warp；数百周期后 Warp 0 数据返回，32 个 FP32 CUDA Core 在 1 个周期内齐步算出 32 个元素的和并写回。

对照紧随其后的 `rmsnorm` Kernel：若按“1 个 Block 负责 1 个 Token”设计，Batch Size = 16 时仅产生 **16 个 Thread Block**，其余 116 个 SM 全程空转——这就是小批量推理中“卡在运行但绝大部分 SM 闲置”的物理成因。

</details>

### 3. Host–Device 异步执行、Stream 与 Launch Overhead

GPU 依赖 CPU（Host）发起全部计算与搬运任务，两者通过**异步命令队列**解耦：CPU 调用 `cudaLaunchKernel` 将启动描述符写入驱动队列后立即返回，GPU 按序出队执行。这套流水线围绕三项基本机制运转：

- **CUDA Stream（流）与跨流并发**：一条 Stream 是一条有序 GPU 命令队列，同流内的 Kernel 严格按提交顺序串行（Hopper 的 PDL 仅允许存在依赖的相邻两核在收尾阶段轻微重叠）；不同 Stream 相互独立，在 SM 资源有余量时可在芯片上并行执行（例如计算 Stream 与通信/拷贝 Stream 重叠）。当主干大 GEMM 占满全部 SM 时，跨流核通常只能在大核尾波空出 SM 时插缝启动（Tail Overlap），因此高性能推理引擎常限制通信核的 SM 上限或使用 CUDA **Green Context** 显式切分 SM 配额。
- **CUDA Event 与 Host 同步点**：Event 是插入 Stream 的硬件时间戳，用于 GPU 侧跨流同步（`cudaStreamWaitEvent`，不阻塞 CPU）或精确计时；与之相对，**Host 同步点**（`cudaDeviceSynchronize()`、PyTorch 中将 GPU 标量读回 CPU 的 `.item()` 或分页内存拷贝）会强行卡住 CPU 直至 GPU 队列排空，破坏异步提前发射的流水优势。
- **Launch Overhead（发射开销）**：每次从 Python 经 PyTorch 派发一个 CUDA Kernel，需经过解释器、ATen 分发与驱动入队，耗时约 $$5 \sim 15\ \mu\text{s}$$。Prefill 阶段大 GEMM 耗时数百微秒，发射开销完全被隐藏；但在小 batch Decode 阶段，轻量算子（RMSNorm、RoPE、小形状投影）在 GPU 上仅执行数微秒，CPU 发射跟不上 GPU 消费速度，GPU 时间线便出现密集气泡。工程上通过**内核融合（减少发射总数与 HBM 往返）**与 **CUDA Graph（将整段算子打包为单次硬件提交）**协同治理，其完整机理与工程边界将在[推理图编译、CUDA Graph 与内核融合]({% link _llm/llm_graph_compile_and_fusion.md %})展开。

---

## 三、多卡与集群物理互联阶梯

单卡的算力与 HBM 容量很快触及大模型推理与训练的物理上限。走出单卡芯片后，多卡服务器与跨机集群的互联架构延续了同一条物理规律：**跨越的硬件边界越远，有效带宽逐级缩水约一个数量级，固定延迟逐级放大约一个数量级**。

### 1. GPU 集群的四级互联阶梯

现代 AI 集群呈现清晰的四层物理阶梯（以 NVIDIA Hopper HGX H100 与 Blackwell GB200 NVL72 为代表，AMD Instinct MI300X/MI325X 的 Infinity Fabric + RoCEv2 体系遵循相同分层原理）：

| 物理层级 | 典型硬件与技术 | 单卡单向有效带宽（参考） | 端到端单跳延迟数量级 | 适配的主力并行与数据面负载 |
| --- | --- | --- | --- | --- |
| **L1 片内显存** | HBM3（H100）/ HBM3e（B200） | $$3.35 \sim 8.0\ \text{TB/s}$$ | $$0.4 \sim 0.6\ \mu\text{s}$$ | 单卡算子访存、KV Cache 读写、模型权重流式加载 |
| **L2 机内卡间（Scale-Up）** | NVLink 4 / 5 + NVSwitch | $$450 \sim 900\ \text{GB/s}$$（双向 $$900 \sim 1{,}800\ \text{GB/s}$$） | $$1 \sim 3\ \mu\text{s}$$ | 层内张量并行（TP）、序列并行（SP）、机内专家并行（EP） |
| **L2 机内主存/外设** | PCIe Gen5 x16 / NVLink-C2C | PCIe 实测 $$50 \sim 55\ \text{GB/s}$$（C2C 可达 $$450\ \text{GB/s}$$） | $$1.5 \sim 5\ \mu\text{s}$$ | Token 控制面拷贝、Host DRAM 分层 KV 卸载、权重冷加载 |
| **L3 机柜级域（MNNVL）** | Blackwell GB200/GB300 NVL72 | $$900\ \text{GB/s}$$（每卡，72 卡总聚合 $$130\ \text{TB/s}$$） | $$2 \sim 5\ \mu\text{s}$$ | 大规模 TP（16/32）、整机柜低延迟 Wide-EP |
| **L4 机间网络（Scale-Out）** | 400G NDR IB / 400G–800G RoCEv2 | $$50 \sim 100\ \text{GB/s}$$ / NIC（常见 1 NIC 配 1 GPU） | 网卡硬件 $$2 \sim 5\ \mu\text{s}$$，集合通信 $$10 \sim 50+\ \mu\text{s}$$ | 数据并行（DP/FSDP）、流水线并行（PP）、跨机 Wide-EP、PD 分离 KV 迁移 |

两组悬殊的带宽断层决定了所有并行切分设计的硬边界：

- **NVLink 与网卡的落差（约 9×）**：H100 单卡 NVLink 单向带宽为 $$450\ \text{GB/s}$$，而单卡配属的 400 Gbps NDR 网卡单向线速仅为 $$50\ \text{GB/s}$$（B200 配 800G 网卡同样维持 $$900 : 100 = 9:1$$）。每层两次阻塞 `AllReduce` 的张量并行（TP）一旦跨出 NVLink 域落到网卡上，通信耗时立即放大近一个数量级。
- **NVLink 与 PCIe 的落差（约 8×–16×）**：纯 PCIe 服务器中跨卡通信带宽收缩至 $$\sim 50\ \text{GB/s}$$，跨 CPU Socket 时还会争抢主存与 CPU 间一致性总线。

### 2. 节点内 PCIe 层级与拓扑距离

PCIe 是连接 CPU、GPU、网卡（NIC）与 NVMe SSD 的通用串行点对点总线。PCIe Gen4 x16 标称单向约 $$31.5\ \text{GB/s}$$，PCIe Gen5 x16 标称单向约 $$63.0\ \text{GB/s}$$；扣除 TLP 包头、DLLP 校验与流控报文开销，**PCIe Gen5 x16 的实际应用层持续吞吐通常为 $$50 \sim 55\ \text{GB/s}$$**。

下图以 `GPU 0` 为参照点，展示了从 CPU 内部 `Root Complex` 到外部 `PCIe Switch` 的硬件层级，以及与 `nvidia-smi topo -m` 五级拓扑标签的对应关系：

![PCIe 硬件层级与 nvidia-smi 五级拓扑距离（PIX / PXB / PHB / NODE / SYS）]({{ '/assets/static/hw_topology_comm/pcie_hierarchy_topo.svg' | relative_url }})

在 Linux 节点运行 `nvidia-smi topo -m` 可查看任意两台设备（GPU 与网卡）的物理连接距离，按性能从高到低依次为：

| 拓扑标签 | 物理路径含义 | 性能特征与工程影响 |
| --- | --- | --- |
| **`NV#`** | 通过 `#` 条 NVLink 链路直连或经 NVSwitch 全互联（如 H100 为 `NV18`） | 机内最高带宽与最低延迟（数百 GB/s 级），TP / 机内 EP 首选 |
| **`PIX`** | 最多跨越 **1 颗 PCIe Switch**（同 Switch 下游直通，不经 Host Bridge） | **GPU–NIC 黄金配对**：GPU 与网卡在 Switch 内硬件转发，支撑满速 GPUDirect RDMA |
| **`PXB`** | 跨越 **多颗级联 PCIe Switch**（仍在同一 Root Port 下游、不经 Host Bridge） | 仍在 Switch 树内 P2P 转发，但多级跳数增加延迟且存在上行链路争抢 |
| **`PHB`** | 跨越 **单个 PCIe Host Bridge（Root Complex）**（同一 Host Bridge 下不同 Root Port 折返） | 流量进入 CPU 内该 Host Bridge 转发，易受主存带宽与平台 Root Complex 能力制约 |
| **`NODE`** | 同一 NUMA 节点内跨越 **多个 PCIe Host Bridge**（经 CPU 片内 Mesh/Fabric 互联） | 争抢与延迟进一步升高，跨机 RDMA 常被迫退回 Host 内存中转 |
| **`SYS`** | 跨越 **NUMA 边界**，经 CPU 间互联总线（Intel UPI / AMD xGMI） | **性能禁区**：延迟陡增、带宽腰斩并抢占 CPU 间一致性总线 |

<details markdown="1">
<summary>概念辨析与输出判读：PCIe Bridge vs Switch 及标准 8 卡 HGX `nvidia-smi topo -m` 示例</summary>

- **Bridge 与 Switch**：`Bridge`（桥）是 1 对 1 的协议/链路桥接抽象（`Host Bridge`、`Root Port` 及 Switch 内的每个上游/下游端口在配置空间中均呈现为独立 PCI-to-PCI Bridge）；物理 `Switch` 是 1 进多出的硬件路由器，软件枚举时建模为“1 个 Upstream Bridge + 内部虚拟总线 + 多个 Downstream Bridges”。`PIX` / `PXB` 分别对应单颗与多颗级联物理 Switch 交换层级。
- **标准双路 8 卡 HGX H100 节点健康输出节选（前 4 卡与对应网卡）**：

```text
        GPU0  GPU1  GPU2  GPU3  NIC0  NIC1  NIC2  NIC3  CPU Affinity  NUMA Affinity
GPU0     X    NV18  NV18  NV18  PIX   PIX   NODE  NODE  0-55          0
GPU1    NV18   X    NV18  NV18  PIX   PIX   NODE  NODE  0-55          0
GPU2    NV18  NV18   X    NV18  NODE  NODE  PIX   PIX   0-55          0
GPU3    NV18  NV18  NV18   X    NODE  NODE  PIX   PIX   0-55          0
```

判读要点：任意两张 GPU 交叉均为 `NV18` 确认机内 NVSwitch 全互联正常；GPU0/1 与 NIC0/1、GPU2/3 与 NIC2/3 交叉为 `PIX`，说明每两张 GPU 与两块网卡共挂在同一 PCIe Switch 下游；GPU0/1 与 NIC2/3 交叉为 `NODE`，说明两颗 Switch 接入了 CPU 0 内部的两个不同 Host Bridge（同属 NUMA 0）。

</details>

### 3. NVLink、NVSwitch 与机柜级统一域（MNNVL）

为突破 PCIe 带宽瓶颈，NVIDIA 构建了独立的片间与机柜级高速交换总线体系：

1. **多平面无阻塞 NVSwitch 矩阵**：每条 NVLink 链路为独立全双工通道（NVLink 4 单条 $$25\ \text{GB/s}$$ 单向；NVLink 5 单条 $$50\ \text{GB/s}$$ 单向）。单卡引出的 18 条链路对称分散接入所有 **NVSwitch** 交换芯片，构成单跳全无阻塞（Non-blocking All-to-All）网络——任意两张卡通信时数据切分至全部 18 条链路并行 1 跳直达。
2. **NVLink SHARP（在网硬件归约，NVLS）**：从第 3 代 NVSwitch（Hopper 世代）起，交换芯片内部集成浮点/整型算术单元与硬件多播能力，可在数据包穿过交换芯片的途中直接完成 `AllReduce` 求和并广播回各 GPU，将端侧物理流量压缩近一半并降低 GPU SM 参与归约的占用。
3. **机柜级统一内存域（MNNVL / NVL72）**：Blackwell **GB200 / GB300 NVL72** 将 18 个计算托盘（72 颗 GPU）与 9 个交换托盘（18 颗 72 口第 4 代 NVSwitch）经背部无源铜缆背板组成 **72 × 18 二分图全互联**（每张 GPU 的 18 条链路各连 1 颗交换芯片，每颗芯片 72 口各连 1 张 GPU）。在该 72 卡域内，跨托盘 GPU 可直接通过原生访存指令互访远端显存，无需经由 RDMA 网卡与外部交换机，使 TP=16/32 与整机柜低延迟 Wide-EP 得以在 NVLink 速率下运行。

![NVLink 18 链路多平面接线架构：单机 HGX 基板 vs 整机柜 GB200 NVL72]({{ '/assets/static/hw_topology_comm/nvlink_switch_fabric.svg' | relative_url }})

三代主流平台的机内与机柜级互联规格汇总如下：

| 平台型号 | NVLink 代际 | 单卡链路数 | 单卡双向带宽 | 单卡单向带宽 | NVSwitch 域规模与在网计算 |
| --- | --- | --- | --- | --- | --- |
| **DGX / HGX A100（8 卡）** | NVLink 3 | 12 links | $$600\ \text{GB/s}$$ | $$300\ \text{GB/s}$$ | 8 GPU 全互联，无硬件 SHARP |
| **DGX / HGX H100 / H200（8 卡）** | NVLink 4 | 18 links | $$900\ \text{GB/s}$$ | $$450\ \text{GB/s}$$ | 8 GPU 全互联，支持 NVLink SHARP（NVLS） |
| **HGX B200（8 卡）** | NVLink 5 | 18 links | $$1{,}800\ \text{GB/s}$$ | $$900\ \text{GB/s}$$ | 8 GPU 全互联，支持升级版 NVLS（含低精度规约） |
| **GB200 / GB300 NVL72（整机柜）** | NVLink 5（MNNVL） | 18 links / GPU | $$1{,}800\ \text{GB/s}$$ / GPU | $$900\ \text{GB/s}$$ / GPU | **72 GPU 全无阻塞域**（130 TB/s 聚合），支持全局 NVLS |

### 4. 双路 8 卡 HGX 节点内部拓扑与 NUMA 亲和性

一台标准双路 8 卡 HGX 服务器同时承载**高速数据面（NVSwitch + 8 块独立 RDMA 网卡）**与**控制面/主存面（双路 CPU + PCIe Switch 层级）**：

![双路 8 卡 HGX 节点内部拓扑：NUMA 边界、PIX 亲和与 NVSwitch 矩阵]({{ '/assets/static/hw_topology_comm/hgx_node_topology.svg' | relative_url }})

该物理拓扑决定了两项必须守住的机内亲和原则：

- **进程与 NUMA 亲和（CPU–GPU 绑定）**：管理 GPU 0–3 的 Worker 进程应绑定在 NUMA 0 的 CPU 核与本地内存，GPU 4–7 绑定在 NUMA 1。在开启 Host DRAM 分层 KV 卸载或训练 CPU Offload 时，锁页内存若误分配到对端 NUMA，所有 H2D/D2H 拷贝都会跨 CPU 间总线（UPI/xGMI），导致 PCIe 有效带宽大幅下跌且拖累调度延迟。
- **GPU 与 NIC 同 Switch 亲和（`PIX` 配对）**：GPU `k` 应优先绑定同颗 PCIe Switch 下游的 `NIC k`（如 GPU 0 对应 `mlx5_0`），确保跨机 RDMA 数据直通不绕行 CPU Root Complex（相关 RDMA 协议、PCIe ACS 陷阱与跨卡借道 PXN 机制将在[分布式通信体系与计算–通信重叠优化]({% link _llm/gpu_cluster_topology_and_comm.md %})展开）。

---

## 四、LLM 推理负载特征与统一性能建模

建立从 SM 到集群网卡的硬件直觉后，需要用简洁的数学模型把 LLM 推理负载映射回硬件边界——单卡侧使用 **Roofline 模型**，多卡侧使用 **$$\alpha\text{-}\beta$$ 模型与计算–通信重叠边界**。

### 1. 业务指标、端到端耗时拆解与两阶段特征

LLM 在线推理关注三项核心业务指标：**TTFT（首 Token 延迟）**主要由排队与 Prefill 阶段决定；**TPOT / ITL（Token 间延迟）**由 Decode 单步前向决定；**系统吞吐（Tokens/s）**衡量单位时间内全部并发请求产出的总 Token 数。

单个推理步的端到端耗时总可拆解为三项之和：

$$
T_{\mathrm{step}} = T_{\mathrm{host\_exposed}} + T_{\mathrm{gpu\_exec}} + T_{\mathrm{comm\_exposed}},
$$

分别对应未能被隐藏的 CPU 调度/发射开销、GPU 实际计算与访存耗时，以及未能与计算重叠的跨卡通信等待时间。

Prefill 与 Decode 运行同一份权重与网络结构，在硬件视角下却是截然不同的负载。以占比最高的线性投影 $$Y = X W$$ 为例，设输入激活 $$X$$ 包含 $$B$$ 个有效 Token（隐藏维 $$d_{\mathrm{in}}$$），权重 $$W$$ 形状为 $$d_{\mathrm{in}} \times d_{\mathrm{out}}$$，单参数与单激活元素字节数分别为 $$b_w, b_a$$（FP16/BF16 为 $$2$$，FP8 为 $$1$$）。本次矩阵乘的浮点运算量与 HBM 读写字节数分别约为：

$$
\mathrm{FLOPs} \approx 2 B d_{\mathrm{in}} d_{\mathrm{out}}, \qquad \mathrm{Bytes} \approx b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a (B d_{\mathrm{in}} + B d_{\mathrm{out}}).
$$

当 Token 数 $$B$$ 远小于隐藏维度 $$d_{\mathrm{in}}, d_{\mathrm{out}}$$（典型 LLM 为 $$4096 \sim 8192+$$）时，访存流量由权重读取主导，**算术强度（Arithmetic Intensity，每搬运 1 字节执行的浮点运算次数）**简化为：

$$
I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}} \approx \frac{2 B}{b_w}\quad (\mathrm{FLOPs/Byte}).
$$

两阶段的硬件特征由此一目了然：

- **Prefill 阶段**：长 Prompt 或 Chunked Prefill 批次包含数百至数千个 Token（$$B \sim 512\text{–}8192$$），一份权重被数千 Token 复用，算术强度极高，牢牢落在**算力受限（Compute-bound）**区间，Tensor Core 峰值主导 TTFT。
- **Decode 阶段**：每条请求每步仅生成 1 个 Token，并发较小时权重复用率极低；同时 Attention 每步需扫描全部历史 KV Cache，每处理 1 个查询 Token 就要流式读出整条历史 KV 序列，算术强度维持在极低常数级。因此 Decode 本质上是**显存带宽受限（Memory-Bandwidth-bound）**与**发射延迟受限（Latency-bound）**的混合负载。

### 2. 单卡 Roofline 模型与优化力学解释

**Roofline 模型**将硬件算力天花板与 HBM 带宽天花板放进同一坐标系，给出任意算子的理论性能上界：

$$
P_{\mathrm{attained}} \le \min\bigl(P_{\mathrm{peak}},\; I \cdot \mathrm{BW}_{\mathrm{HBM}}\bigr),
$$

斜坡（带宽屋顶）与水平线（算力屋顶）的交点为**硬件拐点（Ridge Point）**：

$$
I^\ast = \frac{P_{\mathrm{peak}}}{\mathrm{BW}_{\mathrm{HBM}}}.
$$

代入 H100 SXM 的规格（HBM3 带宽 $$3.35\ \mathrm{TB/s}$$，FP16 稠密峰值 $$989\ \mathrm{TFLOPS}$$，FP8 稠密峰值 $$1{,}979\ \mathrm{TFLOPS}$$）：

- **FP16 精度**：拐点 $$I^\ast_{\mathrm{FP16}} \approx 295\ \mathrm{FLOPs/Byte}$$。结合 $$I \approx 2B/b_w = B$$（$$b_w = 2$$），单次线性层需要至少 **$$B \approx 295$$ 个有效 Token** 才能跨过拐点吃满 Tensor Core；小于该阈值时速度完全受限于 HBM 读权重。
- **FP8 精度**：拐点翻倍至 $$I^\ast_{\mathrm{FP8}} \approx 590\ \mathrm{FLOPs/Byte}$$，同时权重字节减半（$$b_w = 1$$）使算术强度变为 $$2B$$，跨过拐点所需的临界 Token 数仍停留在 $$B \approx 295$$ 附近——但在拐点左侧的 Decode 访存区享受接近 2× 带宽加速，在拐点右侧的 Prefill 算力区享受翻倍的 Tensor Core 算力加速。

![Roofline 模型与 LLM 推理优化力学图（以 Hopper H100 SXM 为例）]({{ '/assets/static/gpu_profiling/h100_roofline_model.svg' | relative_url }})

主流 LLM 推理优化手段均可在 Roofline 坐标系中给出直观解释：

| 推理优化技术 | 在 Roofline / 硬件上的直接作用 | 主要收益阶段 |
| --- | --- | --- |
| **Continuous Batching** | 增大单步有效 Token 数 $$B$$，使线性层沿斜坡向右移动靠近拐点 | 提升 Decode 吞吐（分摊权重访存） |
| **低精度量化（W8A8 / W4A16 / W4A4）** | 降低 $$b_w$$ 减少权重与 KV 搬运（访存区提速）；配合低精度 Tensor Core 抬高 $$P_{\mathrm{peak}}$$ | Decode 降延迟，FP8/FP4 亦利好 Prefill |
| **GQA / MLA / 稀疏注意力** | 压缩单 Token 的 KV Cache 读流量，直接拉低长上下文访存瓶颈 | 长序列 Decode 吞吐与显存容量 |
| **算子融合（FlashAttention、Fused Norm/Quant）** | 消除中间结果回写与重读 HBM，抬高复合算子的有效算术强度并减少 Launch 次数 | 全阶段降访存、消气泡 |
| **投机解码（Speculative Decoding）** | 单步并行验证 $$k+1$$ 个 Token，抬高权重读取复用率，将小批量 Decode 向右推 | 小 Batch Decode 显著压低 TPOT |
| **Chunked Prefill（混批执行）** | 用 Prefill 的高 $$B$$ 顺带分摊 Decode 权重读取，填平算力低谷 | 平衡 TTFT 与 TPOT，提升整卡算力利用率 |

### 3. 多卡通信 $$\alpha\text{-}\beta$$ 模型与计算–通信重叠临界条件

扩展到多卡与多节点后，定量估算单次点对点传输 $$M$$ 字节耗时的基础工具是 Hockney **$$\alpha\text{-}\beta$$ 模型**：

$$
T(M) = \alpha + \frac{M}{\beta},
$$

其中 **$$\alpha$$** 为固定启动与传播延迟（单位 $$\mu\text{s}$$，涵盖内核启动、协议握手、网卡门铃触发与交换机转发），**$$\beta$$** 为有效链路吞吐带宽（单位 $$\text{GB/s}$$）。令两项相等得到**延迟受限区与带宽受限区的临界包长**：

$$
M^\ast = \alpha \cdot \beta.
$$

- **延迟受限区（$$M \ll M^\ast$$）**：耗时由 $$\alpha$$ 主导，单纯升级物理链路带宽几乎无益。以 NVLink 单向 $$\beta \approx 400\ \text{GB/s}$$、常规集合通信 $$\alpha \approx 10\ \mu\text{s}$$ 计，$$M^\ast \approx 4\ \text{MB}$$；低并发 Decode 单步激活常仅 `32 KB – 512 KB`，核心优化方向是砍掉同步步数、绕过主机代理、改用机内 Direct P2P 或 GPU 直发单边协议压低 $$\alpha$$。
- **带宽受限区（$$M \gg M^\ast$$）**：耗时由 $$M / \beta$$ 主导。Prefill 大批量激活同步、PD 分离搬运大块 KV Cache 与分布式训练梯度聚合均落在此区，核心方向是最小化总流量、避免跨轨拥塞并打满线速。

当通信与计算借助异步引擎或分 SM 并发重叠时，端到端步长近似为：

$$
T_{\text{step}} \approx \max\!\left(T_{\text{comp}},\; T_{\text{comm}}\right) + T_{\text{sync}}.
$$

以单层稠密 MLP 的张量并行（TP 大小 $$N_{\text{TP}}$$）为例，设总 Token 数为 $$B$$、隐藏维 $$h$$、FFN 中间维 $$d_{\text{ff}}$$、激活字节数 $$b_a$$、单卡实际有效算力 $$P_{\text{eff}}$$、通信总线带宽 $$\beta$$。在带宽受限区，单卡矩阵乘时间与尾部 `AllReduce` 时间分别约为：

$$
T_{\text{comp}} \approx \frac{6 B h d_{\text{ff}} / N_{\text{TP}}}{P_{\text{eff}}}, \qquad T_{\text{comm}} \approx \frac{2\frac{N_{\text{TP}}-1}{N_{\text{TP}}} B h b_a}{\beta}.
$$

令 $$T_{\text{comm}} \le T_{\text{comp}}$$ 消去 $$B$$ 与 $$h$$，得到通信可被完全掩盖的临界条件：

$$
\frac{P_{\text{eff}}}{\beta} \le \frac{3 d_{\text{ff}}}{(N_{\text{TP}} - 1)\, b_a}.
$$

这一不等式直接刻画了三条跨代际的分布式工程规律：

1. **算力带宽比（$$P_{\text{eff}} / \beta$$）决定 TP 上限**：当 FP8/FP4 使 $$P_{\text{eff}}$$ 翻倍乃至四倍时，若互联带宽 $$\beta$$ 未同步放大，原本被计算隐藏的通信会立刻暴露为主瓶颈——这正是 Hopper/Blackwell 必须将 NVLink 同步翻倍至 $$900 / 1{,}800\ \text{GB/s}$$ 的物理动因。
2. **小 Batch Decode 无法靠增大模型隐藏 $$\alpha$$**：在低并发 Decode 访存受限区，计算耗时随权重切分缩小，固定延迟 $$\alpha$$ 占比不断膨胀，盲目扩大 $$N_{\text{TP}}$$ 往往收益递减。
3. **重叠必须打破数据依赖**：单微批串行执行时，GEMM 结束才能启动 `AllReduce`，后者完成才能进入下层 `RMSNorm`；打破串行依赖需要算子级分块流水或微批交错（详见[分布式通信体系与计算–通信重叠优化]({% link _llm/gpu_cluster_topology_and_comm.md %})）。

### 4. 推理系统的四类典型瓶颈画像

基于上述单卡与多卡性能模型，工程中遇到的绝大多数 LLM 推理性能问题都可归入四类瓶颈之一（同一服务在不同请求阶段会动态切换）：

1. **Host 与调度受限（Launch / CPU Bound）**：GPU 算力与带宽均远未吃满，时间线充满核间空隙。常见于小批量未覆盖 CUDA Graph、Python 调度/采样过重、隐式 Host 同步（如 `.item()`）或 CPU 绑核争抢。
2. **显存带宽与访存受限（Memory Bound）**：GPU 持续繁忙、HBM 带宽逼近上限（或因非合并访存、L2 抖动、Shared Memory Bank Conflict 放大无效流量）。常见于 Decode 权重读取、超长上下文 KV 扫描及未融合逐元素算子链。
3. **算力与流水线受限（Compute / Latency Bound）**：Prefill 大矩阵使 Tensor Core 饱和；或实测 TFLOPS 远低于理论屋顶，根因在于未命中 Tensor Core、维度未对齐、尾波效应或同步屏障阻滞 SM 发射。
4. **并行通信受限（Communication Bound）**：TP `AllReduce`、PP 流水气泡或 MoE `All-to-All` 暴露在关键路径上，既可能受限于跨机/PCIe 带宽，也可能在小包 Decode 下受限于固定启动延迟 $$\alpha$$ 或慢卡拖尾（Straggler）。

---

## 五、总结与后续衔接

本章建立了贯通单卡与集群的底层物理与数学坐标系：

1. **单卡底座**：`GPU → GPC → TPC → SM → Sub-core` 的算力组织与 `Register → SMEM/L1 → L2 → HBM` 的存储阶梯，配合多 Warp 零开销切换实现延迟隐藏；Occupancy、尾波效应与 Host Launch Overhead 共同界定了单卡执行效率边界。
2. **集群物理阶梯**：从片内 HBM（TB/s）到机内 NVLink/NVSwitch（百 GB/s）再到机间 RDMA（数十 GB/s）存在数量级带宽断层，机内 NUMA 绑定与 GPU–NIC `PIX` 亲和是发挥硬件潜能的前提。
3. **统一性能模型**：单卡侧用 Roofline 拐点 $$I^\ast = P_{\mathrm{peak}}/\mathrm{BW}_{\mathrm{HBM}}$$ 划清访存与算力边界，多卡侧用 $$\alpha\text{-}\beta$$ 临界包长 $$M^\ast = \alpha\beta$$ 与算力带宽比划清延迟、带宽与重叠边界。

### 章节前后衔接

- [低精度数值格式与量化推理工程]({% link _llm/low_precision_quantization.md %})：沿本章 Roofline 模型从数值位宽切入，展开 FP8/FP4/INT4 格式设计、量化误差控制与推理引擎落地。
- [LLM 推理核心 GPU 算子原理与优化]({% link _llm/llm_gpu_kernels.md %})：基于本章 SM 与片上存储层次，深入 GEMM、FlashAttention-2/3/4、Paged/Split-KV、MLA 与 Fused MoE 的分块与异步流水实现。
- [推理图编译、CUDA Graph 与内核融合]({% link _llm/llm_graph_compile_and_fusion.md %})：承接本章 Host Launch Overhead 与异步流机制，系统展开 Piecewise/Full CUDA Graph、`torch.compile` 推理化改造与轻量算子融合。
- [分布式通信体系与计算–通信重叠优化]({% link _llm/gpu_cluster_topology_and_comm.md %})：在本章物理互联阶梯与 $$\alpha\text{-}\beta$$ 模型之上，深入 RDMA/RoCEv2 协议、Rail-Optimized 组网、NCCL、单边通信（DeepEP/NIXL）及核内计算–通信重叠。
- [NVIDIA GPU 推理性能剖析工具链与方法论]({% link _llm/nvidia_gpu_inference_profiling.md %})与{% include book_ref.html id="tuning_cases" %}：使用 DCGM、PyTorch Profiler、`nsys` 与 `ncu` 对本章建立的四类瓶颈进行实证定位与端到端实战调优。

---

## 参考资料与版本边界

- **NVIDIA 硬件架构与互联白皮书**：NVIDIA Ampere / Hopper / Blackwell Architecture Whitepapers 与 NVLink / NVSwitch Technical Briefs（A100、H100 HGX、B200 HGX、GB200 NVL72 规格以公开官方标称值为准）。
- **CUDA 编程模型文档**：*CUDA C++ Programming Guide*（执行层次、Warp 调度、Stream/Event 异步语义与 L2 Persistence API）。
- **性能建模经典文献**：
  - Williams, Waterman, and Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM, 2009
  - Hockney, *The Communication Challenge for MPP: Intel Paragon and Meiko CS-2*, Parallel Computing, 1994（$$\alpha\text{-}\beta$$ 通信模型）
