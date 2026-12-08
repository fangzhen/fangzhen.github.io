---
layout: post
title: LLM 推理核心 GPU 算子原理与优化
tags: llm gpu kernel flashattention pagedattention mla moe gemm
date: 2026-12-08
featured: false
invisible: true
---

* TOC
{:toc}

前两章分别确立了[GPU 集群硬件拓扑与底层通信体系]({% link _llm/gpu_cluster_topology_and_comm.md %})和[低精度数值格式与量化推理]({% link _llm/low_precision_quantization.md %})两条底座主线；[性能分析方法论篇]({% link _llm/nvidia_gpu_inference_profiling.md %})则建立了单卡 SM 微架构模型与 `nsys`/`ncu` 观测闭环。然而，即便硬件标称提供数千 TFLOPS 的低精度算力与数 TB/s 的 HBM 带宽，推理系统能否真正触及硬件 Roofline 上界，取决于核心 GPU 算子（Kernel）能否把算法结构精准映射到芯片的存储层次与异步执行流水线上。

大语言模型推理的主干耗时高度集中在四类重算子：**稠密/低精度线性投影（GEMM）**、**多形态注意力（FlashAttention、PagedAttention、MLA 与稀疏注意力）**、**稀疏混合专家（Fused MoE）**，以及打破层内同步栅栏的**计算–通信融合与重叠内核**。本章以 **NVIDIA Hopper（SM90）** 为核心微架构参照，向上溯源至 **Ampere（SM80）** 的异步演进起点，向下延伸至 **Blackwell（SM100）** 的新一代张量内存（TMEM）与微缩放原生指令，沿**“片上分块与低精度 GEMM 底座 → 标准 FlashAttention 演进 → 推理服务化 Paged/Split-KV 注意力 → MLA 与 DeepSeek-V4.1-Flash 稀疏注意力内核 → Fused MoE 分组计算 → 计算–通信核内融合与 vLLM V1 后端映射”**展开剖析。

---

## 一、GPU 算子性能底座：SRAM 分块、异步流水与低精度 GEMM

无论是 Transformer 中的线性投影、FlashAttention 内部的 $$QK^\top$$ 与 $$PV$$，还是 MoE 内部的专家前馈网络，底层都归结为在 SM 有限的片上存储预算内组织高复用分块（Tiling），并用异步数据搬运掩盖数百个时钟周期的显存访问延迟。本节建立后续各类算子共用的性能与硬件执行底座。

### 1. 分块复用、算术强度与 SM 资源边界

沿用全书行向量约定，考虑线性层核心计算 $$Y = X W^\top$$，其中输入激活 $$X \in \mathbb{R}^{M \times K}$$、权重 $$W \in \mathbb{R}^{N \times K}$$ 与输出 $$Y \in \mathbb{R}^{M \times N}$$ 的单元素字节数分别为 $$s_X, s_W, s_Y$$。若每个输出元素都直接从 HBM 读取整行 $$X$$ 与整行 $$W$$ 并写回结果，全局访存量高达 $$MNK(s_X + s_W) + MN s_Y$$；按 $$2MNK$$ FLOP 计，算术强度为 $$2/(s_X + s_W + s_Y/K)$$ FLOP/B，略低于 $$2/(s_X + s_W)$$ FLOP/B。

GPU 算子的第一条基本法是**分块驻留（Blocking / Tiling）**：将输出矩阵划分为 $$T_M \times T_N$$ 的线程块（CTA）分片（Tile），沿归约维 $$K$$ 以步长 $$T_K$$ 迭代。每次迭代从 HBM 将大小为 $$T_M \times T_K$$ 的 $$X$$ 分块与 $$T_N \times T_K$$ 的 $$W$$ 分块载入片上 Shared Memory，在片上完成全部 $$2 T_M T_N T_K$$ FLOP 的乘加（FMA）运算。单次迭代的片上算术强度跃升为：

$$
I_{\text{tile}} = \frac{2 T_M T_N T_K}{s_X T_M T_K + s_W T_N T_K} = \frac{2}{\frac{s_X}{T_N} + \frac{s_W}{T_M}}.
$$

该公式直接决定了分块尺寸的优化方向——**增大 $$T_M$$ 与 $$T_N$$ 即可线性拉高数据复用率**：

- 以 H100 SXM 运行 FP8 GEMM（$$s_X = s_W = 1\ \text{B}$$）为例，取 $$T_M = 128, T_N = 128$$ 时，单 Tile 算术强度 $$I_{\text{tile}} = 128\ \text{FLOP/B}$$；而 H100 FP8 算力（$$1{,}979\ \text{TFLOPS}$$）与 HBM3 带宽（$$3.35\ \text{TB/s}$$）构成的屋脊拐点高达 $$591\ \text{FLOP/B}$$。因此单靠 Shared Memory 分块仍不足以抹平 HBM 带宽墙，还必须配合 **L2 Cache 局部性调度（CTA Swizzling / Rasterization）** 与 Hopper 引入的 **Thread Block Cluster 多播（TMA Multicast）**，让相邻 SM 复用同一份 L2 中的 $$X$$ 或 $$W$$ 分块，把跨 SM 的有效算术强度推过拐点。
- 在 Decode 阶段，当有效批量 $$M$$ 远小于 $$T_M$$（如 $$M = 1 \sim 16$$）时，权重分块仅被 $$M$$ 行激活复用（$$s_X / T_N \ll s_W / M$$），公式简化为 $$I_{\text{tile}} \approx 2M / s_W$$，算子必然受限于权重读取带宽。这也是低比特权重量化（FP8/FP4/INT4 直接减半或缩减 $$s_W$$ 至四分之一）在 Decode 期收益近乎线性的根本原因。

分块尺寸的上界受限于单 SM 的两项硬性物理预算：

| SM 片上资源 | Hopper H100 规格 | Blackwell B200 规格 | 超限后果与内核约束 |
| --- | --- | --- | --- |
| **寄存器文件（Register File）** | 256 KB / SM（65,536 个 32-bit 寄存器，单线程上限 255） | 256 KB / SM（同左） | 累加器占用过多会压低活跃 Warp 数，超过 255 寄存器触发 Register Spill 至 Local Memory（HBM），性能骤降 |
| **Shared Memory / L1** | 最大 228 KB / SM（32 个 4-byte Bank） | 最大 228 KB / SM（32 个 4-byte Bank） | 需同时容纳多级异步预取缓冲区（Stage 2–4）与 Epilogue 暂存；过小导致流水级数不足，延迟暴露 |
| **Tensor Memory（TMEM）** | 无（累加器占用通用寄存器） | **256 KB / SM 专用片上内存** | 专为 `tcgen05.mma` 存放累加器与部分操作数，彻底释放通用寄存器压力，支持更大分块与更深流水 |

### 2. Shared Memory Bank Conflict 与 XOR Swizzle

Shared Memory 被物理划分为 **32 个宽度为 4 字节（32-bit）的独立存储体（Bank）**，连续的 4 字节字循环映射到 Bank `0..31`，因此每 **128 字节**恰好完整轮转一圈。同一 Warp 内 32 个线程在同一拍访问不同 Bank 时可并行完成；若多个线程同时访问落在同一个 Bank 的不同地址，硬件只能把这次请求拆成多拍串行执行，即 **Bank Conflict**。

面向矩阵算子时，将 32 个 Bank 按 **16 字节（128-bit 向量粒度）**划分为 8 个 Bank 组（`G0..G7`，每组含 4 个连续 Bank），一行 128 字节正好对应 8 个逻辑列块 $$c \in \{0, \ldots, 7\}$$：

- **按行写入无冲突**：从 HBM 写入 Shared Memory 时通常沿行主序按 128 字节合并写入，单行 8 个块均匀覆盖 `G0..G7` 全部 32 个 Bank，1 拍完成。
- **按列 / 微块读取触发冲突**：Tensor Core 装载指令（如 Ampere `ldmatrix` 或 Hopper `wgmma` 的共享内存描述符）需要一次取回跨 8 行的矩形微块（例如 $$8 \times 16\ \text{B}$$），或在转置计算时沿列读取。当矩阵行宽为 128 字节的整数倍时，第 $$r = 0, \ldots, 7$$ 行的同一逻辑列 $$c$$ 全部落入同一个物理 Bank 组，8 行访问叠加为 **8 路 Bank Conflict**（串行耗时扩大 8 倍）。

早期内核通过在每行末尾追加填充（Padding）错开列对齐，但这会破坏 128 字节对齐并浪费片上容量。现代高性能内核（CUTLASS / CuTe、FlashAttention、DeepGEMM）统一采用 **XOR Swizzle 地址重排**：设某 16 字节原子块的逻辑坐标为行号 $$r$$ 与列块索引 $$c \in \{0, \ldots, 7\}$$，实际存入 Shared Memory 时映射到的物理 Bank 组索引为：

$$
c' = c \oplus (r \bmod 8).
$$

![Shared Memory Bank 映射与 XOR Swizzle 地址重排]({{ '/assets/static/llm_gpu_kernels/smem_bank_xor_swizzle.svg' | relative_url }})

对固定行号 $$r$$，$$c \mapsto c \oplus (r \bmod 8)$$ 是 $$\{0, \ldots, 7\}$$ 上的双射，行主序写入仅调整了块序，仍在一拍内铺满 `G0..G7`；对固定逻辑列 $$c$$，随着 $$r$$ 取遍 $$0 \sim 7$$，$$c'$$ 同样不重复地遍历全部 8 个物理 Bank 组（例如图中 $$c = 0$$ 沿对角线落入 `G0..G7`，$$c = 1$$ 遍历 `G1, G0, G3, G2, G5, G4, G7, G6`），从而在**零额外容量开销**下实现**行写与列/微块读双向零冲突**。Hopper/Blackwell 的硬件 **TMA（Tensor Memory Accelerator）** 在硬件级原生支持 `32B` / `64B` / `128B` Swizzle 模式，搬运数据时自动完成该重排，无需线程执行额外位运算。

### 3. 三代微架构的异步流水演进：Ampere → Hopper → Blackwell

高算力 Tensor Core 要求数据像传送带一样源源不断地送入计算单元，避免等待 HBM 访存而停顿（即 `ncu` 中的 `Stall Long Scoreboard`）。近三代 NVIDIA 数据中心 GPU 的算子编程范式围绕**“搬运与计算解耦”**以及**“累加器与通用寄存器解耦”**经历了三次跃迁：

```d2
direction: right
grid-columns: 3

amp: "Ampere (SM80)\n单级同步多缓冲" {
  class: group
  direction: down
  hbm_a: "HBM\nTile K_j" {class: endpoint}
  cp: "cp.async\n(绕过寄存器)" {class: stage}
  smem_a: "SMEM 环形缓冲\n(Stage 0..3)" {class: rank}
  mma: "Warp 同步 mma.sync\n+ 寄存器累加器" {class: stage}
  hbm_a -> cp -> smem_a -> mma
}

hop: "Hopper (SM90)\nTMA + Warp Specialization" {
  class: group
  direction: down
  hbm_h: "HBM\n多维张量" {class: endpoint}
  prod: "Producer WG\n单线程发 TMA (硬件 Swizzle)" {class: stage}
  smem_h: "SMEM 环形缓冲\n+ mbarrier 相位" {class: rank}
  cons: "Consumer WG\n异步 wgmma 直接读 SMEM" {class: stage}
  hbm_h -> prod -> smem_h -> cons
}

blk: "Blackwell (SM100)\nTMEM + 单线程 UMMA" {
  class: group
  direction: down
  hbm_b: "HBM\n数据 + 块缩放" {class: endpoint}
  tma_b: "TMA Warp\n(可选 2-CTA 多播)" {class: stage}
  smem_b: "SMEM 操作数缓冲" {class: rank}
  umma: "单线程 tcgen05.mma\n原生硬件块缩放" {class: stage}
  tmem: "TMEM (256 KB)\n专用累加器" {class: rank}
  epi: "Epilogue Warps 写回" {class: stage}
  hbm_b -> tma_b -> smem_b -> umma -> tmem -> epi
}
```

1. **Ampere（SM80）：`cp.async` 软件多级流水**
   `cp.async` 允许数据从全局显存直接异步写入 Shared Memory 而不经寄存器中转。所有 Warp 扮演相同角色：在计算第 $$k$$ 步 `mma.sync` 之前，提前发射第 $$k+2$$ 或 $$k+3$$ 步的 `cp.async`，依靠循环队列（Software Pipelining）隐藏访存延迟。其瓶颈在于所有线程仍须参与地址计算，且 `mma.sync` 需要先将数据从 Shared Memory 显式 `ldmatrix` 到寄存器，寄存器压力高。
2. **Hopper（SM90）：TMA + `wgmma` + Warp Specialization**
   - **TMA 卸载地址计算**：单个线程向 TMA 硬件引擎提交多维张量描述符，硬件自动处理边界裁剪、Swizzle 重排以及 `mbarrier` 到达计数，释放绝大部分线程。
   - **Warp Group 异步矩阵乘（`wgmma`）**：以 128 线程（4 个 Warp）为一个 Warp Group，直接读取 Shared Memory 描述符执行大尺寸异步矩阵乘（如 `64×256×32` FP8），省去权重分块（甚至激活分块）经寄存器中转的搬运。
   - **Warp Specialization（角色特化）与动态寄存器重配**：将同一 CTA 内的 Warp Group 划分为 **Producer（专职 TMA 搬运）** 与 **Consumer（专职 `wgmma` 与 Epilogue）**。借助 `setmaxnreg.dec / inc`，Producer 仅保留极少寄存器（如 24–40 个），将腾出的寄存器配额全部让渡给 Consumer（可达 232–240 个），既保持大累加器又不触发溢出。
   - **Thread Block Cluster 多播**：多个 SM 组成 Cluster，单次 TMA 读入 HBM 后通过片上分布式共享内存（DSMEM）多播给同 Cluster 内的所有 SM，直接将 HBM 读带宽需求除以 Cluster 大小。
3. **Blackwell（SM100）：TMEM + 2-CTA 协同 `tcgen05.mma`（UMMA）**
   - **TMEM 消除寄存器瓶颈**：将 256 KB 专用 Tensor Memory 引入 SM，专门存放矩阵乘累加结果。Consumer 不再被累加器耗尽通用寄存器，得以大幅提升非矩阵指令（如 Softmax、量化缩放、激活函数）的流水深度。
   - **单线程异步发射与 2-CTA 协作**：`tcgen05.mma` 仅需单个线程即可驱动整组 Tensor Core 异步计算，并原生支持 **2-CTA 协作模式**——相邻两个 SM 各自仅加载一半的权重或激活分块，通过片上互联协同完成双倍尺寸的矩阵乘，进一步压低 HBM 读放大。
   - **硬件级微缩放融合**：`tcgen05.mma.block_scale` 直接接受 MXFP8 / MXFP4 / NVFP4 数据与 Swizzled 块缩放因子，在硬件乘加管线内部完成逐块缩放，消除软件逐块提升的指令开销。

### 4. 低精度与块缩放 GEMM 的内核落地模式

承接[低精度数值格式与量化推理篇]({% link _llm/low_precision_quantization.md %})定义的数值与量化方案，不同精度组合在内核层面分化为三种主流执行范式：

- **W4A16 异构权重解包流水（Marlin / Machete 范式）**：面向 Ampere 与 Hopper 上的 4-bit 权重量化（AWQ / GPTQ）。硬件不支持 INT4×FP16 混合 Tensor Core 指令，内核以 4-bit 打包格式流式读取 HBM 权重，在寄存器中借助高速位逻辑与字节重排指令（`lop3`、`prmt`）以及消除偏移的浮点魔数加法（Fast Int-to-Float）原地解包为 FP16/BF16，紧接同精度 `mma` / `wgmma`。解包指令完全隐藏在下一批权重的异步访存窗口内，使中低批量 Decode 的有效吞吐逼近理论 HBM 带宽的 85%–90%。
- **Hopper FP8 块缩放双级累加（DeepGEMM 范式）**：如上一章所述，Hopper `wgmma` FP8 指令内部累加器存在约 14-bit 有效尾数截断，在大 $$K$$ 维直接累加会引入精度漂移。以 DeepSeek `DeepGEMM` 为代表的块量化内核采用激活 `1×128` 分组与权重 `128×128` 分块：内循环沿 $$K$$ 维执行 1 次（或少量次）`K=128` 的 FP8 `wgmma`，随即在 CUDA Core 上将部分和乘以该块的标量缩放乘积 `scale_x * scale_w`，提升累加至完整的 FP32 寄存器中。为了掩盖这次 CUDA Core 提升开销，内核依靠多级流水把提升指令与下一个 `K=128` 块的 `wgmma` 交错排布，同时把缩放因子沿 MN-major 对齐存储以确保单条向量加载即可喂满整个 Warp。
- **持久化内核（Persistent Kernel）与 L2 Rasterization**：当输出矩阵的分块数不是 SM 数量（如 H100 为 132）的整数倍时，传统网格调度在最后一波会产生严重的**尾波效应（Tail Effect）**。现代 GEMM 内核（CUTLASS 3.x/4.x、DeepGEMM）普遍采用持久化内核：仅启动等于 SM 数的常驻 CTA，每个 CTA 在内部通过软件 Tile Scheduler 循环认领下一个输出块，并按 **Swizzled Rasterization**（例如固定宽度的蛇形分组扫描）安排认领顺序，最大化相邻时间窗口内不同 SM 对同一批输入块在 L2 Cache 中的共享命中率。

---

## 二、标准 Attention 内核演进：FlashAttention-2 / 3 / 4

标准缩放点积注意力将查询 $$Q \in \mathbb{R}^{N_q \times d_h}$$、键 $$K \in \mathbb{R}^{N_{kv} \times d_h}$$ 与值 $$V \in \mathbb{R}^{N_{kv} \times d_h}$$ 映射为输出：

$$
S = \frac{Q K^\top}{\sqrt{d_h}} \in \mathbb{R}^{N_q \times N_{kv}}, \qquad
P = \operatorname{softmax}(S), \qquad
O = P V \in \mathbb{R}^{N_q \times d_h}.
$$

如果按公式拆分为独立算子，中间注意力分数矩阵 $$S$$ 与概率矩阵 $$P$$ 必须写回 HBM 再重读，引入 $$\Theta(N_q N_{kv})$$ 的全局访存与显存占用——对于 $$N = 32{,}768$$ 的长序列，单头单层仅 $$S, P$$ 就要读写超过 4 GB 的 HBM 数据，远超 $$Q, K, V, O$$ 本身的流量。FlashAttention 系列通过**分块重组织 + Online Softmax + 硬件微架构流水对齐**，彻底消除了 $$N \times N$$ 中间矩阵的 HBM 物化。其中，**FlashAttention-1** 首次确立了片上分块与 Online Softmax 这一共同算法底座，在生产推理引擎中已被后续版本完全取代；本节先以更简洁的延迟归一化形式梳理这套共同底座，再依次剖析当前在役的三代内核（FA-2 / 3 / 4）的硬件演进。

### 1. Online Softmax 与片上 IO 复杂度

计算注意力输出本质上是在做**带权平均**：分子把每个值向量 $$v_k$$ 按权重 $$e^{s_k}$$ 累加，分母把所有权重 $$e^{s_k}$$ 累加，最后做一次除法。单看加法结构，分子与分母本来都可以分块流式累加、最后再除；实际工程中必须引入**全局最大值平移（Safe Softmax）**，用整行最大分数 $$M = \max_k s_k$$ 将所有分数下拉为 $$s_k - M \le 0$$，防止 $$e^{s_k}$$ 发生浮点上溢。这相当于为分子与分母选定一把统一标尺 $$e^{-M}$$（分子分母同乘 $$e^{-M}$$，最终比值不变），而传统实现为了先求 $$M$$，不得不把整张 $$N_q \times N_{kv}$$ 分数矩阵 $$S$$ 写回 HBM 并重复扫描。

**Online Softmax** 的核心直觉是**“先用局部标尺记账，遇到更大值就给旧账整体打折”**：

- 扫描到中途时，先拿**目前已见过的最大分数** $$m_{\text{old}}$$ 当作临时标尺，在片上仅维护三个轻量状态：当前标尺 $$m$$、当前分母累计 $$\ell$$，以及**尚未除以分母的分子累计输出** $$\tilde{O}_i$$。
- 每流式读入下一块 $$(K_j, V_j)$$，片上只做两步更新：
  1. **换算旧账标尺**：取新旧最大值的较大者作为新标尺 $$m_{\text{new}}$$，计算缩放系数 $$\alpha = e^{m_{\text{old}} - m_{\text{new}}} \in (0, 1]$$。由于把历史每一项从旧标尺换到新标尺只需同乘同一个 $$\alpha$$，直接把旧的 $$\ell$$ 和 $$\tilde{O}_i$$ 整体乘以 $$\alpha$$ 即可无损对齐（新块未刷新最大值时 $$\alpha = 1$$，旧账保持原值；刷新时 $$\alpha < 1$$，缩放同样安全无溢出）。
  2. **累加新块并延迟归一化**：用新标尺 $$m_{\text{new}}$$ 算出当前块的指数权重与加权值，直接累加进 $$\ell$$ 和 $$\tilde{O}_i$$。待全部 $$K, V$$ 块流过之后，手里的标尺自然就是全局最大值 $$M$$，最后统一执行一次除法 $$O_i = \tilde{O}_i / \ell$$，所得结果与全局 Safe Softmax 代数完全等价。

借助这一机制，巨大的中间矩阵 $$S, P$$ 随算随用随丢，全程停留在 SM 寄存器与 Shared Memory 中，彻底免去 $$O(N^2)$$ 的 HBM 显存分配与读写。

片上容量同样决定了 HBM 访存的缩放规律：外层将 $$Q$$ 切成每批 $$B_r$$ 行的分块 $$Q_i$$ 驻留片上，每个 $$Q_i$$ 都需要把整条 $$K, V$$ 流式扫描一遍；片上 SRAM 越大，单次能容纳的 $$B_r$$ 越大，$$Q$$ 被切出的批数 $$T_r = \lceil N / B_r \rceil$$ 就越少，$$K, V$$ 从 HBM 重复读入的遍数随之成比例下降。设 $$N_q = N_{kv} = N$$，单 SM 可用 SRAM 可存放 $$M_{\text{SRAM}}$$ 个元素，整张注意力层的 HBM 元素访问量从标准实现的 $$\Theta(N^2 + N d_h)$$ 降至：

$$
\Theta\!\left(\frac{N^2 d_h^2}{M_{\text{SRAM}}}\right).
$$

在典型 $$d_h = 128$$、BF16 精度与 $$192\ \text{KB}$$ SRAM（$$M_{\text{SRAM}} \approx 98{,}304$$ 元素）下，$$d_h^2 / M_{\text{SRAM}} \approx 1/6$$；计入多级异步缓冲与 FP32 累加器开销后，工程中常取 $$B_r = 64 \sim 128$$。相较于朴素多核实现反复读写 $$S, P$$，FlashAttention 彻底消除了 $$N \times N$$ 中间矩阵的 HBM 物化，将长序列 Prefill Attention 的 HBM 访存压低至原有的数分之一（在 $$d_h = 64$$ 或配合因果掩码、L2 复用时降幅更大），使其从访存受限转为充分释放 Tensor Core 算力的计算密集型内核。

<details markdown="1">
<summary>完整分块矩阵递推公式、等价性证明与 IO 复杂度推导</summary>

**1. 单行指数换算与循环不变式**

设前 $$j-1$$ 块已以当前最大值 $$m^{(j-1)}$$ 为基准累计得到 $$\ell^{(j-1)} = \sum_{k \in 1..j-1\text{ 块}} e^{s_k - m^{(j-1)}}$$ 与 $$\tilde{O}^{(j-1)} = \sum_{k \in 1..j-1\text{ 块}} e^{s_k - m^{(j-1)}} v_k$$。当第 $$j$$ 块更新最大值为 $$m^{(j)} \ge m^{(j-1)}$$ 时，旧块中每一项的指数可拆写为：

$$
e^{s_k - m^{(j)}}
= e^{(s_k - m^{(j-1)}) + (m^{(j-1)} - m^{(j)})}
= \underbrace{e^{m^{(j-1)} - m^{(j)}}}_{\alpha^{(j)} \in (0, 1]} \cdot e^{s_k - m^{(j-1)}}.
$$

因子 $$\alpha^{(j)}$$ 与求和下标 $$k$$ 无关，可直接提到旧求和号外部。由数学归纳法可知，每处理完第 $$j$$ 块，$$\ell^{(j)}$$ 与 $$\tilde{O}^{(j)}$$ 始终严格等于前 $$j$$ 块合并后以 $$m^{(j)}$$ 为偏移基准的 Safe Softmax 分母与未归一化分子；遍历全部 $$T_c$$ 块后 $$m^{(T_c)} = M$$，最终一次除法与全局 Safe Softmax 完全等价。

**2. 分块矩阵递推公式**

将 $$Q$$ 沿行切分为块 $$Q_i \in \mathbb{R}^{B_r \times d_h}$$，将 $$K, V$$ 沿序列维切分为 $$T_c = \lceil N_{kv} / B_c \rceil$$ 个块 $$(K_j, V_j) \in \mathbb{R}^{B_c \times d_h}$$。初始化行级统计量与未归一化累加输出：

$$
m^{(0)} = (-\infty, \ldots, -\infty)^\top \in \mathbb{R}^{B_r}, \qquad
\ell^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r}, \qquad
\tilde{O}^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r \times d_h}.
$$

对第 $$j = 1, \ldots, T_c$$ 个键–值块，计算当前分块分数 $$S^{(j)} = Q_i K_j^\top / \sqrt{d_h} \in \mathbb{R}^{B_r \times B_c}$$，按以下三式原地更新（$$\mathbf{1}_{B_c} \in \mathbb{R}^{B_c}$$ 表示全 1 列向量，即按行广播减去 $$m^{(j)}$$；首块更新约定 $$\alpha^{(1)} \odot \ell^{(0)} = \mathbf{0}$$、$$\operatorname{diag}(\alpha^{(1)})\tilde{O}^{(0)} = \mathbf{0}$$，全掩码空块由内核直接跳过以避免 $$-\infty - (-\infty)$$）：

$$
m^{(j)} = \max\!\left(m^{(j-1)},\, \operatorname{rowmax}\!\left(S^{(j)}\right)\right) \in \mathbb{R}^{B_r}, \qquad
\alpha^{(j)} = \exp\!\left(m^{(j-1)} - m^{(j)}\right) \in (0, 1]^{B_r},
$$

$$
\tilde{P}^{(j)} = \exp\!\left(S^{(j)} - m^{(j)} \mathbf{1}_{B_c}^\top\right) \in \mathbb{R}^{B_r \times B_c}, \qquad
\ell^{(j)} = \alpha^{(j)} \odot \ell^{(j-1)} + \operatorname{rowsum}\!\left(\tilde{P}^{(j)}\right) \in \mathbb{R}^{B_r},
$$

$$
\tilde{O}^{(j)} = \operatorname{diag}\!\left(\alpha^{(j)}\right) \tilde{O}^{(j-1)} + \tilde{P}^{(j)} V_j \in \mathbb{R}^{B_r \times d_h}.
$$

其中 $$\alpha^{(j)} \odot \ell^{(j-1)}$$ 与 $$\operatorname{diag}(\alpha^{(j)}) \tilde{O}^{(j-1)}$$ 分别表示将前一步每行的分母标量和输出行向量乘以该行的缩放系数 $$\alpha_r^{(j)}$$。全部 $$T_c$$ 块结束后，在 Epilogue 阶段执行单次最终归一化：

$$
O_i = \operatorname{diag}\!\left(\ell^{(T_c)}\right)^{-1} \tilde{O}^{(T_c)} \in \mathbb{R}^{B_r \times d_h}.
$$

**3. HBM IO 复杂度推导**

设 $$N_q = N_{kv} = N$$，片上 SRAM 可存放 $$M_{\text{SRAM}}$$ 个元素。为同时驻留 $$Q_i, \tilde{O}_i \in \mathbb{R}^{B_r \times d_h}$$、$$K_j, V_j \in \mathbb{R}^{B_c \times d_h}$$ 与局部分数块 $$S^{(j)} \in \mathbb{R}^{B_r \times B_c}$$，分块尺寸满足 $$B_c = \Theta(M_{\text{SRAM}} / d_h)$$ 且 $$B_r = \min\!\left(\Theta(M_{\text{SRAM}} / d_h),\, d_h\right)$$。外循环共有 $$T_r = \lceil N / B_r \rceil$$ 个行块 $$Q_i$$：读入 $$Q$$ 与写出 $$O$$ 合计搬运 $$2 N d_h$$ 个元素，每个 $$Q_i$$ 流式读取一遍完整的 $$K, V$$（$$2 N d_h$$ 个元素），因此总 HBM 元素访问量为：

$$
\Theta\!\left(N d_h + T_r \cdot N d_h\right)
= \Theta\!\left(N d_h + \frac{N^2 d_h}{B_r}\right)
= \Theta\!\left(\frac{N^2 d_h^2}{M_{\text{SRAM}}}\right)
\quad \text{（长序列且 } B_r = \Theta(M_{\text{SRAM}} / d_h) \text{ 时）}.
$$

</details>

<details markdown="1">
<summary>两块 Online Softmax 数值等价校验（算例）</summary>

设单行注意力分数为 $$s = [1, 3, 2, 4]$$，对应标量值 $$v = [10, 20, 30, 40]$$，拆成两块 $$S^{(1)} = [1, 3]$$ 与 $$S^{(2)} = [2, 4]$$（块宽 $$B_c = 2$$），初值 $$m^{(0)} = -\infty,\; \ell^{(0)} = 0,\; \tilde{O}^{(0)} = 0$$。

1. **处理块 1**：
   - $$m^{(1)} = 3$$，$$\tilde{P}^{(1)} = [e^{1-3}, e^{3-3}] = [e^{-2}, 1]$$；
   - $$\ell^{(1)} = e^{-2} + 1$$；
   - $$\tilde{O}^{(1)} = 10 e^{-2} + 20$$。
2. **处理块 2**：
   - $$m^{(2)} = \max(3, 4) = 4$$，重缩放因子 $$\alpha^{(2)} = e^{3 - 4} = e^{-1}$$；
   - $$\tilde{P}^{(2)} = [e^{2-4}, e^{4-4}] = [e^{-2}, 1]$$；
   - $$\ell^{(2)} = e^{-1}(e^{-2} + 1) + (e^{-2} + 1) = e^{-3} + e^{-1} + e^{-2} + 1$$；
   - $$\tilde{O}^{(2)} = e^{-1}(10 e^{-2} + 20) + (30 e^{-2} + 40) = 10 e^{-3} + 20 e^{-1} + 30 e^{-2} + 40$$。
3. **最终归一化**：
   $$O = \tilde{O}^{(2)} / \ell^{(2)} = \frac{10 e^{1-4} + 20 e^{3-4} + 30 e^{2-4} + 40 e^{4-4}}{e^{1-4} + e^{3-4} + e^{2-4} + e^{4-4}},$$
   与全局一次性减去最大值 $$M = 4$$ 的 Safe Softmax 结果完全一致。若后续再追加一块最大值不超过 4 的块 3，则 $$m^{(3)} = 4$$、$$\alpha^{(3)} = e^0 = 1$$，已有 $$\ell^{(2)}$$ 与 $$\tilde{O}^{(2)}$$ 保持原值直接累加新块即可。

</details>

### 2. FlashAttention-2：循环重排、Split-Q 与因果负载均衡

FlashAttention-1 虽然验证了 IO 感知思想，但在 Ampere A100 上仅达到约 25%–40% 的 FP16 理论算力，主要损失来自频繁的非矩阵乘重缩放指令、跨 Warp 的 Shared Memory 同步归约以及外循环选择不当。**FlashAttention-2** 通过三项结构重排将利用率推升至 50%–73%：

1. **外循环遍历 $$Q$$、内循环遍历 $$K, V$$ 与延迟归一化**：FA-1 原版以外循环遍历 $$K, V$$、内循环遍历 $$Q$$，导致中间输出 $$O_i$$ 与统计量需反复读写 HBM，且每步都对 $$O_i$$ 执行即时归一化；FA-2 翻转为外循环遍历 $$Q$$、内循环遍历 $$K, V$$，让每个 CTA 固定持有行块 $$Q_i$$ 与未归一化累加器 $$\tilde{O}_i$$ 于寄存器中，流式读入 $$K_j, V_j$$，全程零 HBM 中间写回，并将除分母 $$\ell$$ 推迟至循环结束后执行一次（即上一小节直接采用的简洁形式），大幅削减非 GEMM 标量运算。
2. **Split-Q 替代 Split-K 的 Warp 切分**：FA-1 让 CTA 内的 4 个 Warp 沿 $$K$$ 维切分，导致各 Warp 算出部分 $$P V$$ 后必须经 Shared Memory 同步归约；FA-2 改为沿 $$Q$$ 行维切分，每个 Warp 独占 $$Q_i$$ 的连续若干行并共享读取 $$K_j, V_j$$，各 Warp 独立维护自己的 $$\tilde{O}_i$$，**彻底消除 Warp 间的 Shared Memory 通信与同步**。
3. **序列维并行与因果掩码优化**：当批量 $$B$$ 与头数 $$H$$ 的乘积偏小时，并行网格扩展到 $$(B, H, \lceil N_q / B_r \rceil)$$ 以填满所有 SM。对于自回归因果掩码，直接跳过严格位于对角线上方的全部 $$(i, j)$$ 块（节省近一半计算），仅在对角线分块内执行元素级掩码；同时按**长行优先**的逆序调度 $$Q$$ 块，避免尾部最长的若干行集中在最后一批 SM 上引发尾波拖尾。

### 3. FlashAttention-3（Hopper SM90）：Warp Specialization、Ping-Pong 与 FP8

将 FA-2 直接迁移到 Hopper H100 上，FP16 利用率往往跌回约 35%。症结在于硬件微架构的失衡与同步阻塞：一方面，H100 引入的异步 TMA 与 `wgmma` 需要角色特化才能发挥威力；另一方面，H100 的 FP16/BF16 Tensor Core 算力相对 A100 暴涨 3 倍以上，而负责计算 Softmax 指数 `exp2` 的特殊函数单元（SFU / MUFU）吞吐几乎没有同步增长，**Tensor Core 算完 $$QK^\top$$ 后必须空等 SFU 算完 Softmax 才能进入 $$PV$$**。

**FlashAttention-3** 围绕 Hopper 特性重构了三层重叠机制：

- **Producer–Consumer Warp Specialization**：CTA 内 1 个 Producer Warp Group 专职调用 TMA 异步搬运 $$K_j, V_j$$ 至环形共享内存队列；2 个 Consumer Warp Group 专职执行 `wgmma` 与 Softmax，通过 `mbarrier` 解耦生产与消费，完全掩盖 HBM 访存延迟。
- **跨 Warp Group Ping-Pong 调度与 GEMM–Softmax 交错**：让两个 Consumer Warp Group 在时间轴上错开半个迭代周期并经由轻量硬件栅栏交替获取 Tensor Core 使用权——当 **WG1 独占 Tensor Core** 执行 $$QK^\top$$ 与 $$PV$$ 时，**WG2 在 SFU 与 CUDA Core 上执行 `exp2` 和重缩放**；下一拍二者角色互换。同一 Warp Group 内部进一步把第 $$j$$ 块的 Softmax 与第 $$j-1$$ 块的 $$PV$$ 交错发射，把原本暴露在关键路径上的 Softmax 耗时几乎完全压入矩阵乘窗口之下。
- **FP8 原生 Attention 与误差控制**：Hopper FP8 `wgmma` 吞吐是 FP16 的两倍（近 $$2\ \text{PFLOPS}$$），但要求操作数满足严格的内存布局（对 $$V$$ 需片上转置以契合 `wgmma` 乘加维），且 Softmax 后的概率矩阵 $$P$$ 需转为 E4M3 参与 $$PV$$ 计算。FA-3 引入**块级量化（Block Quantization）**配合可选的 **Hadamard 去相干变换（Incoherent Processing）**，把跨通道离群值能量打散到所有维度，使 FP8 Attention 在长上下文下的数值误差较逐张量缩放下降约 2.6 倍。

### 4. FlashAttention-4（Blackwell SM100）：TMEM 解放与非对称异步流水

进入 Blackwell（SM100）时代，硬件失衡进一步加剧：BF16 Tensor Core 算力相对 Hopper 再翻倍（达到 2.25 PFLOPS 级），而 SFU 指数单元与 Shared Memory 带宽几乎持平。即便采用 FA-3 的 Ping-Pong 调度，**Softmax 的 `exp2` 与重缩放指令仍会超过 Tensor Core 的耗时成为绝对瓶颈**。

**FlashAttention-4**（在 vLLM V1 中基于 CuTeDSL 落地）针对 SM100 做出四项深度重构：

1. **TMEM 承接全量累加器与多角色细粒度分工**：将 $$S = QK^\top$$ 与 $$O = PV$$ 的 FP32 累加器完全迁入 256 KB 专用 TMEM，释放通用寄存器供 Softmax 与重缩放使用。Warp 分工进一步细化为独立职责：TMA Load Warp（专职数据搬运）、单线程 UMMA Issue Warp（连续异步发射 `tcgen05.mma`）、Softmax / Rescale Correction Warps 以及 Epilogue Warps，配合 2-CTA 协同共享 $$K, V$$ 降低一半的片外读流量。
2. **软件多项式分流 `exp2` 打破 SFU 瓶颈**：利用被 TMEM 解放的普通 CUDA Core FMA（FFMA）流水线，对部分 Softmax 行采用低阶泰勒/切比雪夫多项式逼近 `exp2`，与硬件 MUFU 单元并行分担指数计算；同时在检测到局部最大值变化幅度极小时跳过不必要的输出重缩放（Conditional Rescaling），压缩非矩阵乘指令数。
3. **异步反向流水与 TMEM 空间复用**：在单个迭代内重叠当前块的 $$QK^\top$$ 与上一块的 $$PV$$ 写回，并按双缓冲切分 TMEM 存放交替的 $$S$$ 累加块。
4. **TMEM 容量引发的工程规格边界**：由于单 SM 的 TMEM 上限固定为 256 KB，超大头维会耗尽 TMEM 导致无法维持有效流水。在 vLLM V1 锁定基线（`vllm/v1/attention/backends/fa_utils.py`）中，Blackwell SM100 默认启用 FA-4，但明确约束在 `head_size <= 128`、专用 `hd256` 核（要求 `FA4_HD256_PAGE_SIZE = 128` 且 `num_splits = 1`）或 `(head_size=192, head_size_v=128)` 等规格；面对 DeepSeek MLA 的 `576/512` 超大吸收头维，FA-4 CuTeDSL 无法装入 TMEM，由专门针对 MLA 设计的 FlashMLA / CUTLASS MLA / FlashInfer MLA 后端接管。

```d2
direction: down

fa2: "FlashAttention-2 (Ampere SM80)：同构 Warp 串行流水" {
  class: group
  direction: right
  a1: "cp.async 载入 K_j, V_j" {class: stage}
  a2: "全部 Warp: S = QK^T\n(Split-Q 无跨 Warp 归约)" {class: stage}
  a3: "SFU Softmax + 重缩放\n(Tensor Core 空闲等待)" {class: rank}
  a4: "全部 Warp: O += PV" {class: stage}
  a1 -> a2 -> a3 -> a4
}

fa3: "FlashAttention-3 (Hopper SM90)：Warp Specialization + Ping-Pong" {
  class: group
  direction: right
  p3: "Producer WG\nTMA 异步预取 K, V" {class: endpoint}
  wg1: "Consumer WG1\n[wgmma QK^T / PV] ⇄ [SFU Softmax]" {class: stage}
  wg2: "Consumer WG2 (错开半拍)\n[SFU Softmax] ⇄ [wgmma QK^T / PV]" {class: rank}
  p3 -> wg1: "mbarrier" {class: edge-label}
  p3 -> wg2: "mbarrier" {class: edge-label}
}

fa4: "FlashAttention-4 (Blackwell SM100)：TMEM 解耦 + 软硬协同 exp2" {
  class: group
  direction: right
  tma4: "TMA Load Warp\n(2-CTA 共享 KV)" {class: endpoint}
  umma4: "UMMA Warp\n单线程发 tcgen05" {class: stage}
  tmem4: "TMEM 256 KB\n驻留 S 与 O 累加器" {class: rank}
  sfu4: "Softmax Warps\nMUFU + FMA 多项式分流 exp2" {class: stage}
  tma4 -> umma4 -> tmem4 -> sfu4
}
```

---

## 三、推理服务化注意力内核：PagedAttention、Chunked Prefill 与 Split-KV

训练与离线 Prefill 面对的是规则定长的连续张量；在线推理引擎（如第二部分剖析的 vLLM V1）则面临动态到达的变长请求、前缀缓存共享、Prefill 与 Decode 混合批处理以及极低并发下的长上下文 Decode。这些服务化约束催生了 **PagedAttention 内存排布、GQA 组内复用、Split-KV 分片归约** 与 **Ragged/Paged 统一调度** 四项核心内核技术。

### 1. Paged KV Cache 物理排布与页块大小权衡

如[KV 缓存内部机制篇]({% link _llm/vllm_v1_kv_cache_internals.md %})所述，PagedAttention 将每条请求的逻辑 KV 序列切分为固定步长 `block_size`（常见 16、32、64、128）的逻辑块，经由 `block_table` 映射到物理显存块池的非连续物理槽位。在算子内部，读入每块 KV 前需先读取一次 `block_table[req_id, logical_block_idx]` 获得物理块基址。

物理块内部维度排列对 GPU 访存效率影响极大。vLLM V1 通过统一的逻辑 5 维视图 `[L, B, H, N, C]`（`vllm/v1/kv_cache_layout.py`：`L` 层、`B` 物理块数、`H` KV 头数、`N` 块内 Token 数、`C` 通道内容）抽象了两种主流物理排布：

| 物理排布（单层视角） | 典型维度顺序 | 连续存储语义 | 访存特性与适用内核 |
| --- | --- | --- | --- |
| **NHD（Token 优先）** | `[num_blocks, block_size, num_kv_heads, head_size]`（`LBNHC`） | 同一 Token 的不同 KV 头相邻 | 写新 Token 时单次合并写入全头；常规 FlashAttention 默认视图，跨 Token 读单头存在 $$H_{kv} \cdot d_h$$ 步长 |
| **HND（Head 优先）** | `[num_blocks, num_kv_heads, block_size, head_size]`（`LBHNC` / `BLHNC`） | **同一 KV 头内跨 `block_size` 个 Token 严格物理连续** | 读取单个 KV 头的整块历史时可一次触发宽向量 / TMA 连续搬运，显著减少页内跳跃；Blackwell SM100 上 FlashInfer `trtllm-gen` 路径强制要求 HND 布局 |

物理块大小 `block_size` 与内存对齐同样需要精细权衡：

- **对齐要求**：Hopper/Blackwell 的 TMA 描述符要求多维张量的高维步长满足至少 16 字节对齐。在 vLLM `FlashAttentionImpl` 中，当单维大小为 1 时需显式规范化步长（`canonicalize_singleton_dim_strides`），防止硬件 TMA 校验异常。
- **`block_size` 选型**：较小的块（如 16）能压低尾部内存碎片并提高 Prefix Caching 命中粒度，但每次 TMA 预取的数据量太短、页表查找次数翻 4–8 倍，难以喂饱 SM90/SM100 的宽分块 Tensor Core（如 `B_c = 64` 或 `128`）。因此，现代高性能后端普遍向 `block_size = 64`（FlashMLA）或 `128`（CUTLASS MLA、FA4 `hd256`）迁移，以微小的显存碎片换取满速连续访存。

### 2. Decode 访存模型与 GQA 组内 Tensor Core 复用

Decode 阶段每条请求仅生成 1 个新 Query Token（或在投机解码/MTP 下同时验证 $$q_{\text{len}}$$ 个草稿 Token），却要扫描全部 $$L$$ 个历史 KV Token。对单个 KV 头，读取全部 $$K, V$$ 的流量为 $$2 L d_h b_{\text{kv}}$$ 字节，对应 $$g = H_q / H_{kv}$$ 个共享该 KV 头的 Query 头共完成 $$4 g q_{\text{len}} L d_h$$ 次乘加运算，因此 Decode 注意力的理论算术强度为：

$$
I_{\text{decode}} = \frac{4 g q_{\text{len}} L d_h}{2 L d_h b_{\text{kv}}} = \frac{2 g q_{\text{len}}}{b_{\text{kv}}}.
$$

这一简洁公式揭示了现代 Decode Attention 内核的三重优化杠杆：

1. **GQA 组打包进 Tensor Core（Group Packing）**：标准 MHA 下 $$g = 1, q_{\text{len}} = 1$$，FP16（$$b_{\text{kv}} = 2$$）的算术强度仅为 $$1\ \text{FLOP/B}$$，早期 PagedAttention 只能使用标量 CUDA Core（SIMT 内积）执行。现代模型普遍采用 GQA（如 $$g = 8$$），内核将同一 KV 组内的 $$g$$ 个 Query 头（连同投机解码的 $$q_{\text{len}}$$ 个位置）沿 `M` 维打包为 $$M = g \cdot q_{\text{len}}$$ 的查询矩阵，**从 HBM 读入一份 $$K, V$$ 后供整组 Query 复用**，算术强度直接放大 $$g \cdot q_{\text{len}}$$ 倍，且 `M` 维达到 8–16 以上后即可直接调用 Tensor Core 指令（这也是 FlashInfer `use_tensor_cores` 与 `XQA` 内核大幅领先标量 PagedAttention 的原因）。
2. **KV Cache 低比特压缩**：将 KV 从 BF16 压缩至 FP8（$$b_{\text{kv}} = 1$$）或 NVFP4（$$b_{\text{kv}} \approx 0.56$$），直接将带宽瓶颈减半乃至压低至近四分之一；如第 16 章所述，在 FlashInfer `trtllm-gen` 等内核中支持寄存器原地反量化甚至原生 FP8 Tensor Core 计算。
3. **掩码化草稿验证（Tree / Block Speculative Decoding）**：在 DSpark 等多 Token 投机解码下，$$q_{\text{len}} = 5 \sim 8$$ 与 $$g = 8$$ 叠加使 $$M = 40 \sim 64$$，配合紧凑位掩码（如 FlashInfer `XQA` 的 uint16 打包草稿掩码）一次读入历史 KV 同时完成全部候选 Token 的验证，几乎不增加额外 KV 访存延迟。

### 3. Split-KV（FlashDecoding）：打破长上下文低并发的 SM 闲置

在长上下文（$$L = 32\text{K} \sim 128\text{K}$$）但低并发（$$B = 1 \sim 4$$）的 Decode 场景下，即便按 `(B, H_{kv})` 切分网格，总线程块数也只有 $$B \times H_{kv}$$（例如 $$B = 2, H_{kv} = 8$$ 仅启动 16 个 CTA）。在一颗拥有 132 个 SM 的 H100 上，近 88% 的 SM 处于完全空转状态，单卡只能打出不足五分之一的 HBM 带宽！

**Split-KV（FlashDecoding）** 沿 KV 序列长度维额外引入并行度 $$S$$，将计算拆分为两个阶段：

```d2
direction: right

bt: "Paged KV 物理块池\n(Block Table 间接索引)" {
  class: group
  direction: down
  b0: "Split 0: 物理块 [7, 2, 19...]" {class: endpoint}
  b1: "Split 1: 物理块 [4, 31, 8...]" {class: endpoint}
  bs: "Split S-1: 物理块 [12, 5...]" {class: endpoint}
}

s1: "Stage 1: 并行分片注意力\nGrid = (B, H_kv, S) 填满全部 SM" {
  class: group
  direction: down
  c0: "CTA 0 → (O_0, lse_0)" {class: stage}
  c1: "CTA 1 → (O_1, lse_1)" {class: stage}
  cs: "CTA S-1 → (O_{S-1}, lse_{S-1})" {class: stage}
}

tmp: "轻量中间缓冲\n[B, H_q, S, d_h + 1]" {class: rank}

s2: "Stage 2: Combine 归约核\n按全局 LSE 精确重加权" {class: stage}

out: "最终输出 O\n[B, H_q, d_h]" {class: endpoint}

bt.b0 -> s1.c0
bt.b1 -> s1.c1
bt.bs -> s1.cs
s1.c0 -> tmp
s1.c1 -> tmp
s1.cs -> tmp
tmp -> s2 -> out
```

- **Stage 1（分片注意力）**：将长度为 $$L$$ 的历史 KV 均分为 $$S$$ 段，Grid 扩大至 $$(B, H_{kv}, S)$$ 以饱和整卡 SM。每个 CTA 独立在其分配的分片上运行 Online Softmax，输出该分片已局部归一化的结果 $$O_s \in \mathbb{R}^{g \times d_h}$$ 以及标量对数配分函数（Log-Sum-Exp）：

  $$
  \operatorname{lse}_s = m_s + \log \ell_s.
  $$

- **Stage 2（精确跨分片归约 Combine）**：独立的轻量级归约核读入 $$S$$ 份 $$(O_s, \operatorname{lse}_s)$$，算出全局 $$\operatorname{lse}_{\text{global}} = \log \sum_{s=1}^{S} e^{\operatorname{lse}_s}$$，按精确权重合成最终输出：

  $$
  O = \sum_{s=1}^{S} \exp\!\left(\operatorname{lse}_s - \operatorname{lse}_{\text{global}}\right) O_s.
  $$

由于中间缓冲的体积仅与 $$S \cdot d_h$$ 成正比而与上下文长度 $$L$$ 无关（通常仅数百 KB 到数 MB），Stage 2 的开销微乎其微，却能将长上下文小批量 Decode 的 HBM 带宽利用率从不足 20% 拉升至 80% 以上。

在工程落地中（参考 vLLM V1 实现），Split-KV 还涉及三项关键权衡：

1. **自适应分片与 AOT 持久化调度**：固定分片数面对“一条 64K 长请求 + 31 条 512 短请求”的异构批次会产生严重不均。FA-3 在元数据构建阶段通过 `get_scheduler_metadata` 提前运行启发式动态分片规划，为长请求分配更多 Split、短请求保持单 Split，并生成常驻 GPU 持久缓冲区的调度表，既消除了尾波效应，又原生兼容全量 CUDA Graph 捕获。
2. **CUDA Graph 下的静态显存上界**：在全量图捕获下，中间缓冲尺寸必须静态固定，因此 vLLM 为 FA-3 启用 `flash_attn_max_num_splits_for_cuda_graph` 限制最大分片数，避免动态扩容破坏图指针。
3. **浮点确定性约束**：跨分片浮点加法不满足严格结合律，不同的 $$S$$ 可能导致末位比特漂移；在开启批不变确定性模式（`VLLM_BATCH_INVARIANT`）时，引擎会强制固定 `num_splits = 1` 以保证逐比特可复现。

### 4. Chunked Prefill、Prefix Caching 与双范式后端调度

在连续批处理（Chunked Prefill）引擎中，同一个推理步既包含仅 1 个查询 Token 的 Decode 请求，也包含数百乃至数千个查询 Token 的 Prefill 切片，所有 Token 被紧凑拼接为无填充的 **Ragged 1D 张量 `(T, H, D)`**，通过 `cu_seqlens_q` 与 `seqused_k` 界定边界。针对这类混合批次，vLLM V1 呈现两种典型内核组织范式：

- **统一单核范式（如 `FlashAttentionBackend` FA-3/FA-4）**：同一个 Paged Varlen 内核统一接管 Decode 与 Chunked Prefill，利用 AOT Tile Scheduler 按每条请求的实际 $$(q_{\text{len}}, kv_{\text{len}})$$ 统一分配计算分片。优点是单步仅一次内核启动、跨类型请求自然填充 SM 空洞，且 Prefix Caching 命中块直接经 `block_table` 零拷贝读取。
- **前后分离特化范式（如 `FlashInferBackend`）**：批次元数据将 Decode Token 排列在前、Prefill Token 排列在后，分别派发给高带宽特化解码核（`TRTLLM_GEN` / `XQA`）与高算力上下文核（`trtllm_batch_context_with_kv_cache`）。尽管多一次内核发射，但两端可以各自启用最优的分块参数、不同的 KV 量化解包策略，甚至在 TRT-LLM 路径上把 Attention 输出直接与下一层的 FP8/NVFP4 动态量化融合写出，省去一次完整的 BF16 激活回写。

---

## 四、MLA 与稀疏注意力融合内核

当上下文长度从 32K 迈向 128K 乃至 1M 时，即便采用 GQA 与 FP8 量化，KV Cache 的容量与带宽依然是系统最大瓶颈。工业界走出两条高度互补的架构–算子协同路线：一是 **MLA（Multi-Head Latent Attention）矩阵吸收算子与 FlashMLA**，二是本专题核心对照模型 **DeepSeek-V4.1-Flash 的 CSA2 两级稀疏索引注意力**。

### 1. MLA 矩阵吸收原理与 Prefill / Decode 双路径

在标准 DeepSeek-V2/V3 的 MLA 架构中，每个历史 Token 在 KV Cache 中仅缓存一条低秩压缩潜在向量 $$c_t^{KV} \in \mathbb{R}^{1 \times d_c}$$（$$d_c = 512$$）与一条共享的 RoPE 位置键 $$k_t^R \in \mathbb{R}^{1 \times d_R}$$（$$d_R = 64$$），全头共享总计仅 **576 维**（相比 GQA-8 的 $$2 \times 8 \times 128 = 2{,}048$$ 维压缩了 3.5 倍以上）。推理时，第 $$h$$ 个头的内容键与值本应由上投影矩阵还原：

$$
k_j^{C,(h)} = c_j^{KV} W_{UK}^{(h)}, \qquad
v_j^{(h)} = c_j^{KV} W_{UV}^{(h)}.
$$

如果 Decode 阶段把全部历史 $$c_j^{KV}$$ 显式还原为多头 $$K, V$$，不仅显存临时膨胀，而且产生巨量无用算力与 HBM 读写。**矩阵吸收（Weight Absorption）**利用矩阵乘结合律改写点积与加权和：

$$
q_t^{C,(h)} \left(k_j^{C,(h)}\right)^\top
= q_t^{C,(h)} \left(W_{UK}^{(h)}\right)^\top \left(c_j^{KV}\right)^\top
= \hat{q}_t^{(h)} \left(c_j^{KV}\right)^\top,
$$

$$
o_t^{(h)} = \sum_j \alpha_{t,j}^{(h)} v_j^{(h)}
= \left(\sum_j \alpha_{t,j}^{(h)} c_j^{KV}\right) W_{UV}^{(h)}.
$$

其中吸收后的查询 $$\hat{q}_t^{(h)} = q_t^{C,(h)} (W_{UK}^{(h)})^\top \in \mathbb{R}^{1 \times 512}$$ 只需在当前步的少数 Query Token 上通过一次 Batched GEMM 算出；注意力核内部**直接以压缩潜在向量 $$c_j^{KV}$$ 充当键和值**，最后再把汇聚出的 512 维结果经 Batched GEMM 乘以 $$W_{UV}^{(h)}$$ 还原至各头输出空间。

从 GPU 算子视角看，矩阵吸收完成了惊人的形态转化：**它把 MLA Decode 变成了一个头维非对称（$$d_k = 576, d_v = 512$$）、单 KV 头（$$H_{kv} = 1$$）、超高组比（$$H_q = 128$$，TP=8 后仍有 16 个头）的 MQA 问题！** 代入前文 Decode 算术强度公式：当所有 128 个 Query 头共享同一份 576 维 KV 向量时（如采用 DP Attention 部署，每卡持有全部 128 个头），BF16 下的算术强度跃升至约 **128 FLOP/B**，FP8 压缩 KV 下更达到 **256 FLOP/B**——直接将原本严重受限于显存带宽的长上下文 Decode 推向 Tensor Core 算力边界。

与此同时，**Prefill 与 Decode 必须走截然不同的两条计算路径**（对应 vLLM `MLACommonImpl` 的 `forward_mha` 与 `forward_mqa`）：

- **Prefill 路径（不吸收，`forward_mha`）**：查询长度 $$T$$ 很大，若做矩阵吸收，每个 Query 都要在 576 维上做 $$QK^\top$$ 且在 512 维上做 $$PV$$，注意力 FLOPs 较展开后的标准头维（$$d_k = 192, d_v = 128$$）暴涨约 3 倍。因此 Prefill 阶段分块展开 $$K, V$$（利用分块上下文工作区限制临时显存峰值），直接调用标准 FlashAttention 高效完成计算。
- **Decode 路径（矩阵吸收，`forward_mqa`）**：查询长度极小、历史长度极长，访存主导一切，启用吸收路径直接读取压缩 KV Cache。

### 2. FlashMLA 与 Blackwell MLA 的非对称内核工程

直接用常规 FlashAttention 模板跑吸收后的 MLA 会遇到三道硬墙：一是头维高达 $$576 / 512$$（常规为 128），单块 Shared Memory 与寄存器瞬间爆表；二是 $$K$$（576 维）与 $$V$$（512 维）长度不等，常规内核为二者分别分配缓冲浪费一半片上空间；三是变长批量下静态按请求分配 CTA 会产生严重 SM 负载不均。

**FlashMLA**（SM90）与 **CUTLASS MLA / FlashInfer MLA**（SM100）通过四项针对性优化将其推至硬件极限：

1. **$$K/V$$ 同源零冗余片上复用**：压缩缓存中每个 Token 的存储即 $$[c_j^{KV} \;\|\; k_j^R] \in \mathbb{R}^{576}$$，其中前 512 维既是 $$K$$ 的内容部分、又是完整的 $$V$$。内核只需发起**一次** TMA 加载将 `[B_c, 576]` 载入 Shared Memory：$$QK^\top$$ 消费全部 576 列，$$PV$$ 直接复用同一片上缓冲的前 512 列，**HBM 读流量与 Shared Memory 占用双双砍半**。
2. **输出维切分（Split-D）与 Warp Group 分工**：面对 512 维宽输出累加器，FlashMLA 将 $$V$$ 的 512 维拆分为两段 256 维子块（由两个 Consumer Warp Group 分别负责前 256 维与后 256 维的 `wgmma` 与重缩放，或分两轮迭代完成），完美适配 Hopper 255 寄存器上限；在 Blackwell SM100 上，CUTLASS MLA 进一步将 512 维累加器装入 256 KB TMEM 并采用 `block_size = 128` 搭配 2-CTA 协同，大幅提升吞吐。
3. **持久化负载均衡调度（`get_mla_metadata`）**：针对批次内长短不一的请求，预先在轻量化元数据处理中按总 KV 页块数均分任务，生成精确到每个 SM 的静态工作队列 `tile_scheduler_metadata`（形状 `(num_sms, 8)`）与 `num_splits`。同一条长请求可跨多个 SM 并行切分，多个短请求可打包进同一个 SM 串行消化，彻底消除尾部 SM 空转。
4. **面向硬件对齐的混合精度紧凑 KV 打包**：vLLM V1 的 `flashmla_sparse.py` 清晰展示了三代 DeepSeek 压缩 KV 的字节级协同演进：

| KV 打包格式（锁定基线核验） | 单 Token 字节数 | 内部字节构成与缩放粒度 | 硬件对齐与设计动机 |
| --- | --- | --- | --- |
| **DeepSeek-V3.2 `fp8_ds_mla`** | **656 B** | 512 B FP8 NoPE + 16 B（4×FP32 scale，1/128）+ 128 B BF16 RoPE（64 维） | 保留 RoPE 为 BF16 防旋转精度坍塌，FP32 块缩放适配 Hopper |
| **DeepSeek-V4 `fp8_ds_mla`** | **584 B** | 448 B FP8 NoPE + 128 B BF16 RoPE + 8 B（7×UE8M0 scale，1/64 + 1 B pad） | 页内数据与缩放分离排布，对齐 576 B TMA 搬运步长 |
| **DeepSeek-V4.1 MXFP8（SM100）** | **528 B** | 512 B 全量 FP8（448 NoPE + 64 RoPE）+ 16 B（16×UE8M0 scale，1/32） | 借助 1×32 细粒度微缩放把 RoPE 维一并压入 FP8，Token 级交错紧凑排布 |
| **`nvfp4_ds_mla`（SM100）** | **352 B** | 256 B 打包 E2M1 NoPE + 64 B FP8 RoPE + 32 B 重排 E4M3 scale（1/16） | 极致压缩长上下文显存占用，缩放张量预做 8×4→4×8 转置适配硬件 |

### 3. DeepSeek-V4.1-Flash 的 CSA2 两级稀疏注意力内核

回顾[DeepSeek-V4.1-Flash 主干结构篇]({% link _llm/deepseek_v41_flash.md %})，V4.1 将传统多头 KV 进一步演化为 **CSA2（压缩稀疏注意力 2）**：每条历史条目统一为 512 维（448 NoPE + 64 RoPE，带位置旋转后兼作 Key 与 Value，聚合输出再右乘 $$\mathcal{R}_t$$ 逆旋转）；主注意力包含 64 个 512 维 Query 头，每步仅读取**最近 128 个局部滑窗条目**与由轻量索引器选出的**至多 512 个全局压缩条目**（总候选数 $$N_t \le 640$$），并在编码器/解码器跨层共享全局记忆与索引结果。

把这套稀疏架构落到百万上下文 GPU 算子上，必须攻克三项底层挑战：**避免索引器本身退化为 $$O(L^2)$$ 瓶颈**、**消除 Top-K 离散选行造成的随机访存灾难**，以及**压平小维度前后置算子的 HBM 往返**。

```d2
direction: right

q_in: "隐状态 U\n→ 潜在 Query q_lat (1280)" {class: endpoint}

idx_stage: "两级稀疏索引器 (SparseMQAIndexer)" {
  class: group
  direction: down
  l1: "Level 1 (第 20 层)：全量粗筛\n32 头 × 128 维 ReLU 点积 (FP8/MXFP4)\n每 8 条最大池化 → Top-2048 候选块" {class: stage}
  l2: "Level 2 (第 24/28/32/36 层)：受限精筛\n仅扫 2048 候选块 (≤16K 条目)\nDeepGEMM Sparse MQA + _deepselect_C → Top-512" {class: rank}
  l1 -> l2: "候选块索引表" {class: edge-label}
}

gather: "非连续候选池紧凑收集\n物理 Slot 映射 + 异步预取" {
  class: group
  direction: down
  loc: "局部滑窗 KV (≤128 条)" {class: endpoint}
  glb: "选中全局压缩 KV (≤512 条\n离散物理页 → 连续 SMEM 缓冲)" {class: endpoint}
}

mega: "SM100 Mega-Attention 单核融合\n(FlashMLAMegaAttnBackend)" {
  class: group
  direction: down
  m1: "1. 主 Query (64×512) 施加 RoPE" {class: stage}
  m2: "2. 局部+全局共同 Softmax (含 attn_sink)\n+ 512 维内容聚合 (同一条目兼作 K/V)" {class: rank}
  m3: "3. 输出逆 RoPE + 动态 MXFP8 量化\n(直接输出 TMA 对齐缩放供 wo_a)" {class: stage}
  m1 -> m2 -> m3
}

q_in -> idx_stage
q_in -> mega.m1
idx_stage.l2 -> gather.glb: "Top-512 Slot IDs" {class: edge-label}
gather -> mega.m2: "统一读取矩阵 M_t\n(N_t ≤ 640)" {class: edge-label}
```

1. **两级稀疏索引器内核（`SparseMQAIndexer`）**：
   索引器用 32 个 128 维低秩 Query 头匹配单头 128 维索引 Key（每条在 vLLM 中仅占 132 B FP8 或 68 B MXFP4），计算 $$I_{t,b} = \sum_{r=1}^{32} \omega_{t,r} \operatorname{ReLU}(\tilde{q}_t^{I,r} (\tilde{k}_b^I)^\top)$$。即便单次打分极轻，若 40 层中的多个索引层都扫描 1M 上下文，累计访存仍十分可观。
   - **Level-1 粗筛（第 20 层）**：对可见前缀全量打分后，按 `candidate_block_size = 8` 执行最大池化（并将最新未满块锚定为 $$+\infty$$ 确保必选），仅保留 **Top-2048 个候选块**（至多 16,384 个压缩条目）。
   - **Level-2 稀疏精筛（第 24、28、32、36 层）**：调用 DeepGEMM 专用稀疏索引核（`sparse_mqa_logits_prefill_chunk` / `sparse_mqa_logits_paged_decode`）配合 `_deepselect_C` 选择核，**严格限制打分范围在 2,048 个候选块之内**并挑出 Top-512 条目。这使得后续索引层的计算量与上下文长度 $$L$$ 彻底解耦，收敛为常量级复杂度。
2. **离散 Top-K 索引下的紧凑片上收集**：
   全局选中的 512 条压缩条目在 Paged KV 显存池中分布完全随机，无法像稠密 FlashAttention 那样整页连续读取。稀疏 FlashMLA 内核通过压缩槽位映射（`get_compressed_slot_mapping`）将逻辑行号转为物理 Slot ID，由 Producer Warp 按 528 B 粒度通过异步指令将离散物理条目紧凑填入连续的片上 Shared Memory 缓冲区，再与局部 128 条滑窗条目逻辑拼接为统一的 $$N_t \le 640$$ 候选矩阵 $$M_t$$，在一个融合 Softmax 循环（含每头标量 `attn_sink`）中完成全部 64 头的匹配与聚合。由于 $$N_t$$ 恒有上界 640，主注意力在 128K 与 1M 上下文下的耗时几乎持平。
3. **SM100 Mega-Attention 端到端融合核（`FlashMLAMegaAttnBackend`）**：
   因为稀疏主注意力的计算量已被压至极低，其前后的小算子——Query RoPE、输出逆 RoPE（$$\mathcal{R}_t$$）以及供下一级分组输出投影 `wo_a`（DeepGEMM `fp8_einsum`）使用的 MXFP8 动态量化——反而会占据可观比例的延迟与 HBM 读写。在 vLLM V1 面向 SM100 的 `DeepseekV4MegaAttnAttention` 实现中，单个内核 `fused_norm_rope_attn_rope_cast_decode` 将 **Q RoPE + 稀疏注意力 + 逆 RoPE + 1×32 UE8M0 MXFP8 动态量化（直接按 TMA 要求的 MN-major 布局写出缩放因子）** 合为一体，并在权重加载期离线重排 `wq_b` 与输出投影权重（`permute_q_b_proj`、`o_fused_permutation`），让相邻重算子之间彻底省去 BF16 中间激活的 HBM 往返。

---

## 五、Fused MoE 内核：路由重排、Grouped GEMM 与解码期负载均衡

稀疏混合专家（MoE）通过“总参数巨大、单 Token 仅激活少量专家”打破了算力与容量的绑定（如 DeepSeek-V4.1-Flash 每层拥有 384 个路由专家，每个 Token 仅路由激活 $$k = 6$$ 个，中间维 $$I = 2{,}304$$）。但从 GPU 执行角度看，MoE 引入了全模型最棘手的**动态不规则性**：同一批次中发往专家 $$e$$ 的 Token 散布在激活矩阵的任意行中，且每个专家收到的 Token 数量 $$T_e$$ 在运行时动态剧烈波动。

如果用传统循环逐个发射 $$E$$ 次独立 GEMM，系统会立即被数百次 CPU Kernel Launch 气泡、单专家过小导致的 SM 极度欠载以及全卡串行尾波拖垮。**Fused MoE 内核**通过“路由对齐/重排 → 分组矩阵乘（Grouped GEMM）→ 融合门控激活量化 → 加权归约”的流水线，将动态稀疏问题重新规整为高吞吐的片上分块计算。

### 1. 两种激活组织范式：Contiguous Packed 与 Batched Masked

为了适配 Prefill 大吞吐与 Decode 低延迟两种截然不同的负载形态，现代推理引擎（映射 vLLM V1 的 `FusedMoEActivationFormat`）将 MoE 激活数据抽象为两种标准物理形态：

```d2
direction: right

path_a: "路线 A：Contiguous Packed\n(Prefill / 大批量 Decode / DeepEP HT)" {
  class: group
  direction: down
  r1: "Router 输出 topk_ids [T, k]" {class: endpoint}
  align: "moe_align_block_size\n按 BLOCK_SIZE_M 对齐补零\n输出 sorted_ids & expert_ids" {class: stage}
  perm: "Permute 连续重排\n(Triton 可隐式 gather 省拷贝)" {class: stage}
  gg1: "Contiguous Grouped GEMM 1\n(Gate + Up 投影)" {class: rank}
  act1: "Fused SwiGLU + 动态 FP8/FP4 量化" {class: stage}
  gg2: "Contiguous Grouped GEMM 2\n(Down 投影)" {class: rank}
  unp: "Top-K 加权 Unpermute & Reduce" {class: endpoint}
  r1 -> align -> perm -> gg1 -> act1 -> gg2 -> unp
}

path_b: "路线 B：Batched Masked\n(小批量 Decode / DeepEP LL 单边直达)" {
  class: group
  direction: down
  ep: "DeepEP LL IBGDA 直写静态槽位\n[E_local, max_M, H] + masked_m" {class: endpoint}
  mgg1: "Masked Grouped GEMM 1\n核内按 masked_m[e] 跳过空块\n(零 Permute 开销)" {class: rank}
  mact: "Persistent Masked\nSwiGLU + 动态量化" {class: stage}
  mgg2: "Masked Grouped GEMM 2\n(Down 投影)" {class: rank}
  comb: "DeepEP LL Combine\n单边回传并按权重累加" {class: endpoint}
  ep -> mgg1 -> mact -> mgg2 -> comb
}
```

1. **Contiguous Packed（`Standard` 路由重排对齐）**：将全部 $$T \times k$$ 个专家分配按目标专家 ID 聚类，并将每个专家的有效行数向上补齐至 Tensor Core M 维分块大小 `BLOCK_SIZE_M`（如 64 或 128）的整数倍，拼成紧凑的二维张量。优点是总填充内存可控、高批量下空间效率极高，完美适配单机多卡与 Prefill / DeepEP High-Throughput 路径。
2. **Batched Masked（`BatchedExperts` 三维静态槽位）**：预分配固定三维缓冲 `[E_local, max_tokens_per_expert, H]`，配套一维有效计数张量 `masked_m[E_local]`。在跨机 Wide-EP Decode 中，DeepEP Low-Latency 通信核直接通过单边 RDMA 将到达的 Token 写进目标专家槽位并递增 `masked_m[e]`，后续 Grouped GEMM 直接原地消费、按有效计数剪枝空 Tile，**完全省去额外的全局重排（Permute）内核启动与显存拷贝**，同时静态张量形状天然兼容全量 CUDA Graph。

### 2. Token 路由对齐内核：`moe_align_block_size`

`moe_align_block_size`（位于 `vllm/model_executor/layers/fused_moe/moe_align_block_size.py`）是 Contiguous 路线的核心预处理算子，实质是一次极轻量的片上并行计数排序（Counting Sort）与块对齐前缀和：

1. **分块直方图统计**：多个线程块并行扫描展平后的 `topk_ids`（总元素数 $$N = T \cdot k$$），在 Shared Memory 中统计本卡各局部专家收到的 Token 数量 `tokens_cnts[e]`。若开启专家并行（EP），非本卡拥有的专家会经 `expert_map` 映射为 `-1` 被直接跳过。
2. **块对齐前缀和**：将每个专家的计数向上取整至 `BLOCK_SIZE_M` 的倍数，求前缀和得到对齐偏移 `cumsum[e]`，并输出单元素有效对齐总长度 `num_tokens_post_padded`（最大上界为 $$T \cdot k + E_{\text{local}} (B_M - 1)$$）。
3. **散射生成三张映射表**：
   - `sorted_token_ids`：记录对齐后每一行对应的原始 `(token_idx, topk_slot)` 索引；末尾补齐的空行填入哨兵值 `T * k`，供后续 GEMM 核加载时直接屏蔽清零；
   - `expert_ids`：长度为对齐总块数，记录第 `pid_m` 个 M-Tile 归属的专家编号；
   - **隐式 Gather vs 显式 Permute**：Triton 风格的 MoE 内核可以直接在 GEMM 内循环中按 `sorted_token_ids` 间接寻址读取原始激活，省去显式数据搬运；但在 Hopper/Blackwell 上，硬件 TMA 描述符要求二维内存行地址连续，因此 CUTLASS 与 DeepGEMM 会先执行一次轻量级的显式重排核（如 `deepgemm_moe_permute`），将激活物理打包成连续内存并生成每行归属的 `m_indices`，换取主计算阶段满速 TMA + `wgmma` / `tcgen05` 吞吐。

### 3. Grouped GEMM 与三类主流专家内核对比

完成数据准备后，MoE 核心计算由两轮 Grouped GEMM 夹着一次门控激活（SwiGLU，含 DeepSeek-V4.1 的截断限幅 `swiglu_limit = 10.0`）与再量化构成：第一轮计算 `Gate` 与 `Up` 合并投影（$$H \to 2I$$），第二轮计算 `Down` 投影（$$I \to H$$）。在单个 GPU Kernel 内同时处理所有专家的变长矩阵乘，消除了逐专家启动开销，并在 SM 间实现全局负载均衡。

| 专家内核体系 | vLLM V1 代表实现 | 调度与访存特征 | 精度支持与最佳战场 |
| --- | --- | --- | --- |
| **Triton 扁平化融合核** | `TritonExperts` / `BatchedTritonExperts` / `Mxfp8NativeTritonExperts` | 1D 网格覆盖 `(num_m_blocks × num_n_blocks)`，核内按 `expert_ids[pid_m]` 索引权重、间接 gather 激活 | BF16 / FP8 / WNA16 / MXFP8；跨硬件通用性强、改动快，但 SM90+ TMA 精细流水弱于手写汇编/CuTe |
| **CUTLASS / FlashInfer CuTeDSL Grouped GEMM** | `CutlassExpertsFp8/Fp4`、`FlashInferCuteDSLExperts`、`TrtLlm*Experts` | 持久化 CTA 轮询问题清单（`problem_sizes` + 指针数组），支持 Warp Specialization 与 Epilogue 融合 | FP8 / MXFP4 / NVFP4 / W4A8；Blackwell SM100 上结合 TMEM 与硬件块缩放表现极佳 |
| **DeepGEMM Contiguous & Masked** | `DeepGemmExperts`、`DeepGemmFP4Experts`、`BatchedDeepGemmExperts` | JIT 针对精确形状编译极简 `wgmma` / `tcgen05` 核；Contiguous 按 `m_indices` 逐块切权重，Masked 直接消费 3D 槽位并跳过超界块 | FP8 (`1×128` / `128×128`) 与 FP8×MXFP4；配合 `fused_silu_mul_fp8_quant_packed` / `persistent_masked_m_silu_mul_quant` 压榨极限吞吐 |

值得特别关注中间激活的融合处理：第一轮 Grouped GEMM 产出的 `[T_aligned, 2I]` 激活不仅要过 SwiGLU 门控相乘，还要在进入第二轮 FP8/FP4 Grouped GEMM 前完成动态分组量化与 Swizzled 缩放因子排布。vLLM 中 `fused_silu_mul_fp8_quant_packed`（Contiguous 路径）与 `persistent_masked_m_silu_mul_quant`（Masked 路径）把**门控激活、数值限幅、分组求绝对最大值与低比特量化写出**合为单核，避免了中间高精度张量的额外 HBM 往返。

### 4. 小 Batch Decode 的访存放大、Padding 浪费与负载均衡

MoE 在大批量 Prefill 下计算密集、效率极高；一旦进入中小批量 Decode，算子特性发生剧烈逆转。考虑单卡承载 $$E_{\text{local}} = 32$$ 个路由专家（如 384 专家做 EP=12），当前批次 $$B = 16$$、每 Token 激活 $$k = 6$$，总有效专家-Token 数为 96——**平均每个专家仅分到 $$T_e = 3$$ 个 Token**！

这带来三重叠加惩罚：

1. **权重读取主导与算术强度雪崩**：即便某专家仅收到 1 个 Token，GPU 也必须把该专家完整的 $$3 H I b_w$$ 字节权重（Gate/Up/Down）全量从 HBM 搬入片上。单专家算术强度坍缩至约 $$2 T_e / b_w$$：$$T_e = 3$$ 时，BF16 仅 3 FLOP/B，FP8 仅 6 FLOP/B，算子 100% 陷入 HBM 带宽墙。**总访存量不再与 Token 数成正比，而是与“本步被至少 1 个 Token 命中的去重专家总数”成正比**。
2. **Padding 计算浪费**：若 Tensor Core 强制最小块 `BLOCK_SIZE_M = 64`，仅有 3 个有效 Token 的专家仍要填充 61 行哑数据参与矩阵乘，95% 的算力做无用功（虽然此时瓶颈在权重带宽而非算力，但大 `BLOCK_SIZE_M` 会抬高片上 Shared Memory 占用并压低并行切分灵活性）。
3. **热点专家的 SM 长尾拖尾**：真实推理流量中路由分布高度偏斜，少数热门专家可能分到数十个 Token 而冷门专家仅有 0–2 个。若静态按专家 ID 绑死 SM，少数承载热门专家的 SM 就会拖垮整层的同步完成时间。

针对 Decode MoE 的系统与内核联合解法包括四个层次：

- **路由专家极低比特化（MXFP4 / NVFP4）**：直接把最致命的权重读流量砍半（对比 FP8）乃至缩减至四分之一（对比 BF16）。这正是 DeepSeek-V4.1-Flash 将共享专家保留为 FP8、而将 384 个稀疏路由专家全面采用 4-bit 权重的直接物理动因。
- **动态收缩 `BLOCK_SIZE_M` 与小 M 特化核**：根据运行时批次大小自动切换更小的 `BLOCK_SIZE_M`（如 16 或 32），或启用面向小 M 优化的 W4A8/FP4 Decode 核与沿 `K` 维切分（Split-K）策略，确保小批量下也能调度足够多 CTA 跑满 HBM 通道。
- **共享专家并发重叠**：针对包含常驻 `shared_expert` 的架构（如 DeepSeek 系列），在路由专家执行跨卡 EP 通信或稀疏重排的窗口中，把稠密的共享专家派发到独立流并发执行（对应 vLLM `can_overlap_shared_experts()`），填补 SM 利用率空洞。
- **持久化动态 Tile 窃取 + EPLB 副本分流**：在集群层由[跨引擎分布式与 MoE 篇]({% link _llm/vllm_v1_distributed_moe.md %})介绍的 EPLB 复制热门专家分摊跨卡负载；在单卡算子层依靠持久化 Grouped GEMM 将所有专家的 `(m_tile, n_tile)` 放入统一任务队列供全部 SM 动态认领，彻底拉平单卡内热门与冷门专家的执行尾波。

---

## 六、计算–通信融合与细粒度流水重叠内核

[GPU 集群硬件拓扑与底层通信体系篇]({% link _llm/gpu_cluster_topology_and_comm.md %})推导了计算–通信重叠的宏观临界条件（$$T_{\text{comp}} \ge T_{\text{comm}}$$）并拆解了 NCCL、对称内存与 DeepEP 的传输底座。在单微批朴素串行执行中，即使带宽充足，硬数据依赖仍会导致计算与通信完全无法重叠——矩阵乘必须全部写回 HBM，通信核才能启动；下一层归一化又必须等通信全部结束才能读取。本节下潜至算子边界内部，拆解打破这一硬依赖的 **TP 计算–通信核内融合** 与 **EP 细粒度流水重叠** 实现，并给出 vLLM V1 的算子后端全景映射。

### 1. TP 下的计算–通信融合：从 Epilogue 融合到 Multimem 在网归约

在张量并行（TP）中，每层注意力输出投影（`o_proj` / `wo_b`）与 MLP 下降投影（`down_proj`）末尾都紧跟一次阻塞式 `AllReduce`（或在序列并行 SP 下为 `ReduceScatter`），随后紧接 `Residual Add + RMSNorm (+ Quant)`。朴素三核串行会产生多达 3 次完整的激活 HBM 往返与多次内核启动开销。现代推理内核按三个层次逐步消融这一边界：

1. **AllReduce + Residual Add + RMSNorm（+ 量化）单核融合**
   在中小批量 Decode 下，TP 激活张量仅数百 KB 到数 MB，延迟由内核启动、跨卡同步与多次 HBM 读写主导。依托机内 NVLink P2P IPC 或对称内存，融合通信核在各卡线程完成 1-shot / 2-shot（或 NVSwitch Multimem）归约后，**不将归约结果落盘 HBM**，而是直接在寄存器中加上残差、计算块内 RMS 归约、乘以归一化权重，并顺手动态量化为下一层所需的 FP8 或 NVFP4 激活写回显存。在 vLLM V1 中，`AllReduceFusionPass`（`vllm/compilation/passes/fusion/allreduce_rms_fusion.py`）通过 `flashinfer.comm.allreduce_fusion` 自动识别并融合上述模式；针对 DeepSeek-V4.1 的四路残差，则进一步提供专用的 `all_reduce_mhc` 融合核。
2. **Tile 级细粒度流水重叠（GEMM + ReduceScatter / AllGather + GEMM）**
   在 Prefill 或大批量 SP+TP 场景下，消息体达数十 MB，单次通信时间不可忽略。**Tile 级流水（Async TP / Flux 范式）**将行并行 GEMM 的输出沿 $$M$$ 维划分为 $$P$$ 个分片（$$P$$ 为 TP 度）：GEMM 的 Epilogue 每算完发往 Rank $$r$$ 的分片，立即将其写入对称内存并原子递增硬件信号量；并发的通信流（或片内通信 Warp）检测到信号量就绪即刻对该分片执行跨卡 `ReduceScatter`，无需等待其余 $$P-1$$ 个分片算完。同理，列并行前的 `AllGather` 每从 NVLink 收到一个远端分片便置位信号，GEMM 消费侧立即对该分片启动矩阵乘，把总耗时从 $$T_{\text{GEMM}} + T_{\text{Comm}}$$ 压缩至 $$\max(T_{\text{GEMM}}, T_{\text{Comm}}) + T_{\text{1-tile}}$$。
3. **GEMM Epilogue 直驱 NVSwitch Multimem 在网规约（`Sm100GemmRsAr`）**
   在支持 NVLink SHARP / Multimem 的 Hopper/Blackwell 机柜域内，硬件已具备在 NVSwitch 交换芯片内直接完成浮点规约的能力。vLLM V1 锁定基线在 SM100 上引入了 CuTeDSL 融合核 `Sm100GemmRsAr`（`vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py`，用于 DeepSeek-V4.1 `wo_b` 等行并行层）：它在 BF16/MXFP8 GEMM 的 Epilogue 写出阶段直接借由 `torch.distributed._symmetric_memory` 发射内联 PTX 指令 `multimem.ld_reduce` / `multimem.st`，让 Tensor Core 算出的每个输出分片**离开 SM 时便由 NVSwitch 在网完成跨卡 ReduceScatter 或 AllReduce**，彻底省去独立的通信 Kernel 启动与一轮完整 HBM 读写。

### 2. Wide-EP 下的通信–计算重叠：DBO 与 Persistent MegaMoE

在跨机大规模专家并行（Wide-EP）中，MoE 前后的 `All-to-All` Dispatch 与 Combine 存在跨节点的微秒级往返延迟，无法靠单微批自身掩盖。工程上形成了**流级双微批交错**与**单核持久化融合**两种互补方案：

```d2
direction: down

dbo: "方案 A：双微批流级重叠 (vLLM V1 UBatchContext / DBO)" {
  class: group
  direction: right
  u0c: "Compute Stream:\nUBatch 0 Attention\n→ Switch" {class: stage}
  u0m: "Comm Stream:\nUBatch 0 DeepEP Dispatch\n(异步 RDMA/NVLink)" {class: rank}
  u1c: "Compute Stream (并行):\nUBatch 1 Attention\n+ UBatch 0 MoE GEMM" {class: stage}
  u1m: "Comm Stream (并行):\nUBatch 1 Dispatch\n+ UBatch 0 Combine" {class: rank}
  u0c -> u0m: "CUDA Event" {class: edge-label}
  u0c -> u1c: "CPU 线程切换" {class: edge-label}
  u0m -> u1c: "Event 就绪" {class: edge-label}
  u1c -> u1m
}

mega: "方案 B：SM100 单核持久融合 (DeepGEMM MegaMoE)" {
  class: group
  direction: right
  cw: "通信 Warp 角色\n单边 Dispatch 收发 Token\n原子递增专家计数" {class: rank}
  gw1: "计算 CTA 角色\n轮询凑满 Tile 即拉起\nGEMM1 → SwiGLU → GEMM2" {class: stage}
  sh: "同核并发分支\nShared Expert GEMM" {class: endpoint}
  cb: "通信 Warp 角色\n单边 Combine 回传加权" {class: rank}
  cw -> gw1: "片上/对称内存轮询\n无全局 Barrier" {class: edge-label}
  gw1 -> cb
  sh -> cb
}
```

- **流级双微批重叠（DBO，`vllm/v1/worker/ubatching.py`）**：`UBatchContext` 将单个调度步的输入切分为 2 个微批，由两条交替执行的 CPU 线程持有配对的 `compute_stream`、`comm_stream` 与同步事件。当 `ubatch 0` 发起 DeepEP 异步 `prepare_async`（Dispatch）或 `finalize_async`（Combine）后，立即调用 `yield_and_switch_from_compute_to_comm()` 挂起等待并将执行权让渡给 `ubatch 1` 在计算流上推进 Attention 或专家 Grouped GEMM。
  - **关键资源约束：SM 分区配额**。如果通信核（如 NCCL / DeepEP HT）占用了过多 SM，计算流将因拿不到空余 SM 而退化为事实上的串行执行。工程上必须限制通信核的 SM 上限（例如为 DeepEP HT 分配固定 16–24 个 SM，或让低延迟 IBGDA 核仅用极少 SM 驱动 NIC 队列），并通过 CUDA Green Context 或精确的流优先级确保计算流获得稳定算力配额。
- **单核持久化融合（SM100 `DeepGEMM MegaMoE`）**：在 Blackwell 架构上，`vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` 进一步把 **EP Dispatch、Grouped GEMM1、门控激活（支持 V4.1 截断 SwiGLU）、Grouped GEMM2、Shared Expert 与 Combine** 全部收入单个持久化 Mega-Kernel（支持 `MEGA_MOE_MXFP4` / `NVFP4` / `MXFP8` / `BF16`）。核内不同角色并行常驻：通信 Warp 持续通过单边原语把远端 Token 写入本地对称内存并递增计数，计算 CTA 轮询到任一专家凑满一个 Tile 即刻触发 `tcgen05` 矩阵乘并顺手消化常驻共享专家。该设计不仅将通信与计算的重叠粒度压低到单个专家 Tile 级别，还一举消除了多阶段间的全局同步栅栏、多次中间激活 HBM 落盘以及 CPU Kernel Launch 气泡。

### 3. vLLM V1 算子后端全景映射（基线 `0c81a0371`）

为了将全章原理锚定回真实生产代码，下表汇总了锁定基线中四大算子家族的核心抽象、关键文件与硬件映射关系：

| 算子家族 | 核心抽象与代表后端 | 源码路径（`vllm/`） | 目标硬件与关键机制 |
| --- | --- | --- | --- |
| **标准 / Paged Attention** | `FlashAttentionBackend`（FA-2/3/4）<br>`FlashInferBackend`（`FIPrefill` / `TRTLLM_GEN` / `XQA`） | `v1/attention/backends/flash_attn.py`<br>`v1/attention/backends/fa_utils.py`<br>`v1/attention/backends/flashinfer.py`<br>`v1/kv_cache_layout.py` | SM80→FA2、SM90→FA3（AOT Scheduler）、SM100→FA4（CuTeDSL + TMEM 约束）或 FlashInfer HND + `trtllm-gen`；支持 FP8/NVFP4 KV 与输出融合量化 |
| **稠密 MLA 与稀疏 CSA2** | `MLACommonImpl` / `FlashMLABackend` / `CutlassMLABackend` / `TritonMLABackend`<br>`SparseMQAIndexer` / `FlashMLASparseBackend` / `FlashMLAMegaAttnBackend` | `v1/attention/backends/mla/flashmla.py`<br>`v1/attention/backends/mla/cutlass_mla.py`<br>`v1/attention/backends/mla/flashmla_sparse.py`<br>`model_executor/layers/sparse_mqa_indexer.py`<br>`models/deepseek_v41/nvidia/flash_mla_mega_attn.py` | Prefill 展开 MHA、Decode 吸收 MQA；SM90/SM100 紧凑打包 KV（656/584/528/352 B/tok）；V4.1 两级索引 + SM100 Mega-Attention 单核融合 |
| **Fused MoE 正交架构** | `FusedMoEKernel` = `FusedMoEPrepareAndFinalize` × `FusedMoEExperts`<br>专家核：`TritonExperts` / `CutlassExperts*` / `DeepGemm*Experts` / `BatchedDeepGemmExperts` / `DeepGEMM MegaMoE` / `MarlinExperts` | `model_executor/layers/fused_moe/modular_kernel.py`<br>`model_executor/layers/fused_moe/moe_align_block_size.py`<br>`model_executor/layers/fused_moe/experts/`<br>`model_executor/layers/fused_moe/prepare_finalize/`<br>`model_executor/layers/fused_moe/deep_gemm_mega_moe.py` | **通信准备与矩阵计算正交解耦**：DeepEP HT/LL、FlashInfer NVLink、NIXL EP 等准备器自由组合 Contiguous/Masked 各类专家内核；支持 `moe_align_block_size` 对齐与 SM100 持久融合 |
| **计算–通信融合与重叠** | `CudaCommunicator`（SymmMem / CustomAR / FlashInfer AR / PyNCCL）<br>`AllReduceFusionPass` / `Sm100GemmRsAr` / `UBatchContext` | `distributed/device_communicators/cuda_communicator.py`<br>`distributed/device_communicators/symm_mem.py`<br>`compilation/passes/fusion/allreduce_rms_fusion.py`<br>`model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py`<br>`v1/worker/ubatching.py` | AllReduce+Residual+RMSNorm(+Quant) 单核融合；SM100 GEMM Epilogue 直驱 `multimem` 规约；DBO 双流事件切换重叠 EP 通信与计算 |

其中，vLLM V1 在 Fused MoE 上采用的**正交模块化设计**（`FusedMoEKernel` 将通信与格式准备 `FusedMoEPrepareAndFinalize` 同纯专家矩阵乘 `FusedMoEExperts` 彻底解耦）极具工程代表性：新增一种跨机通信底座（如 `DeepEPV2PrepareAndFinalize` 或 `FlashInferNVLinkOneSidedPrepareAndFinalize`）或新增一种芯片精度内核（如 `DeepGemmFP4Experts` 或 `FlashInferCuteDSLExperts`）时，二者只需通过统一的激活格式枚举（`Standard` vs `BatchedExperts`）对接，避免了 $$M \times N$$ 组合爆炸，也让 DBO 双微批异步接口（`prepare_async` / `finalize_async`）得以平滑复用到全部专家后端。

---

## 七、总结、源码导航与后续衔接

纵览从低精度 GEMM、FlashAttention-2/3/4、Paged/Split-KV、MLA/CSA2 稀疏注意力、Fused MoE 到计算–通信融合内核的全部演进，底层贯穿四条跨硬件代际不变的工程法则：

1. **片上复用优先（On-chip Reuse）**：一切融合的终极目标是削减 HBM 往返——GEMM 依靠 Shared Memory 分块与 L2 Rasterization，FlashAttention 依靠 Online Softmax 消除 $$N^2$$ 物化，MLA 依靠 $$K/V$$ 同源压缩复用，AllReduce 融合与 Mega-Attention 消除前后小算子落盘。
2. **异步解耦与角色特化（Asynchrony & Specialization）**：硬件从 Ampere `cp.async` 演进至 Hopper TMA/Warp Specialization 再到 Blackwell TMEM/单线程 UMMA，核心趋势都是把**数据搬运、矩阵乘、非矩阵乘（SFU/量化）与跨卡通信**拆给不同硬件单元和 Warp 角色并行推进，消除互相等待的气泡。
3. **化不规则为规则（Regularizing Irregularity）**：面对变长请求、非连续 Paged KV、稀疏 Top-K 选行与动态 MoE 路由，内核通过 AOT 持久化 Tile 调度、Split-KV 分片、`moe_align_block_size` 对齐补块或静态 Masked 3D 槽位，把离散碎片重新折叠为 Tensor Core 偏爱的规整稠密计算块。
4. **模型结构与硬件微架构双向奔赴（Co-design）**：DeepSeek-V4.1-Flash 的 528 B/tok MXFP8 压缩 KV、两级稀疏索引与 4-bit 路由专家，以及 SM100 上的 `Sm100GemmRsAr` 与 `DeepGEMM MegaMoE`，共同印证了前沿 LLM 推理性能的突破来自算法形态与 GPU 硬件约束的联合设计。

### 章节前后衔接

- **承接前序基础与引擎章节**：本章在算子内核层闭合了[DeepSeek-V4.1-Flash 主干结构篇]({% link _llm/deepseek_v41_flash.md %})（CSA2 压缩稀疏注意力与 MoE 门控结构）、[KV 缓存内部机制篇]({% link _llm/vllm_v1_kv_cache_internals.md %})（Paged 物理块映射）、[模型执行器篇]({% link _llm/vllm_v1_worker_model_runner.md %})（Attention 与 MoE 算子调度调用）、[跨引擎分布式与 MoE 篇]({% link _llm/vllm_v1_distributed_moe.md %})（Wide-EP 与 DBO）、[集群通信篇]({% link _llm/gpu_cluster_topology_and_comm.md %})（NCCL / SymmMem / DeepEP 原语）以及[低精度量化篇]({% link _llm/low_precision_quantization.md %})（FP8/FP4 块缩放）的底层计算机理。
- **衔接后续性能工程与训练章节**：
  - [推理图编译、CUDA Graph 与内核融合]({% link _llm/llm_graph_compile_and_fusion.md %})把视角从单个重算子拉高到整图执行层，剖析 `torch.compile`、Piecewise CUDA Graph、Elementwise/Norm/mHC 轻量算子融合与 CPU Launch 开销治理；
  - [性能分析方法论篇]({% link _llm/nvidia_gpu_inference_profiling.md %})提供用 `nsys` 与 `ncu` 实证诊断本章各类内核（如 Tensor Core 利用率、Bank Conflict、`Stall Long Scoreboard` 与尾波效应）的系统方法；
  - {% include book_ref.html id="tuning_cases" %}将结合真实压测与 Profiling 取证，把量化、算子选型、图编译与通信重叠串联为端到端调优闭环；
  - 第四部分{% include book_ref.html id="distributed_training" %}还将继续复用本章的 FlashAttention、Grouped GEMM 与通信掩盖内核底座（并扩展至反向传播与梯度累加路径）。

---

## 参考资料与版本边界

- **vLLM 源码基线**：锁定修订 `0c81a0371f586cc50a0daad6d216fbac21cf1a2d`（2026-10-29），重点核对目录与文件：
  - Attention 与布局：`vllm/v1/kv_cache_layout.py`、`vllm/v1/attention/backends/flash_attn.py`、`fa_utils.py`、`flashinfer.py`、`registry.py`
  - MLA 与稀疏注意力：`vllm/v1/attention/backends/mla/`（`flashmla.py`、`cutlass_mla.py`、`triton_mla.py`、`flashinfer_mla.py`、`flashmla_sparse.py`、`sparse_indexer.py`、`compressor_utils.py`）、`vllm/model_executor/layers/sparse_mqa_indexer.py`、`vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`
  - Fused MoE：`vllm/model_executor/layers/fused_moe/`（`modular_kernel.py`、`moe_align_block_size.py`、`deep_gemm_mega_moe.py`、`experts/triton_moe.py`、`experts/cutlass_moe.py`、`experts/deep_gemm_moe.py`、`experts/batched_deep_gemm_moe.py`、`prepare_finalize/`）
  - 通信融合与重叠：`vllm/distributed/device_communicators/`（`cuda_communicator.py`、`symm_mem.py`、`flashinfer_all_reduce.py`、`custom_all_reduce.py`）、`vllm/compilation/passes/fusion/allreduce_rms_fusion.py`、`vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py`、`vllm/v1/worker/ubatching.py`
- **对照模型基线**：`DeepSeek-V4.1-Flash-1017` 锁定修订 `1bae0e1088993b9b82de08f59de5be5a34e42170`（2026-10-17），核对 CSA2 两级索引器（`candidate_block_size=8`、`candidate_topk_blocks=2048`、`index_topk=512`）、压缩条目与 384 路由专家结构。
- **核心文献与开源内核参考**：
  - Tri Dao et al., *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*; Jay Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*; FlashAttention-4 / CuTeDSL（Blackwell SM100 TMEM 与异步流水设计）
  - Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*; FlashDecoding（Split-KV）与 FlashInfer（Unified Paged/Ragged Attention & XQA / `trtllm-gen`）
  - DeepSeek-AI, *DeepSeek-V2 / V3 / V4.1 Technical Reports* 及开源 `FlashMLA`、`DeepGEMM`、`DeepEP` 内核架构
  - Elias Frantar et al., *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*; NVIDIA CUTLASS 3.x / 4.x（CuTe / TMA / `wgmma` / `tcgen05`）与 Hopper / Blackwell Tuning Guides
