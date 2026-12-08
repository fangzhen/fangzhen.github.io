---
layout: post
title: 低精度数值格式与量化推理工程
tags: llm quantization fp8 fp4 int4 kv-cache vllm
date: 2026-12-04
update: 2026-12-07
featured: false
invisible: true
---

* TOC
{:toc}

大模型推理存在两类截然不同的硬件约束：长提示词的 Prefill 阶段主要受限于 Tensor Core 浮点吞吐（Compute-bound），逐 token 自回归的 Decode 阶段则主要受限于 HBM 显存带宽与容量（Memory-bound）（详见后文[性能分析方法论篇]({% link _llm/nvidia_gpu_inference_profiling.md %})中的 Roofline 系统建模）。**低精度量化（Quantization）**是同时撬动这两道天花板的最直接工程手段：降低参数与 KV Cache 的存储位宽可以直接压缩显存占用并成倍提升 Decode 有效带宽；配合 Hopper/Blackwell 架构原生的 FP8 与 FP4 Tensor Core 指令，Prefill 与大 Batch Decode 的矩阵计算峰值也能同步翻倍甚至四倍提升。

然而，比特数的压缩伴随着动态范围收缩与舍入噪声放大。在千亿参数、超长上下文和复杂推理链场景下，粗粒度的截断会迅速引发激活离群值失真、注意力分布偏移乃至长程推理崩塌。本章沿**“数值编码与硬件算力 → 量化数学与误差控制 → 权重/激活/KV 分层策略 → vLLM V1 引擎落地与开销剖析”**的主线，建立一套可直接用于工程选型与源码落地的低精度推理体系。

---

## 一、浮点与整型数值格式：位宽、动态范围与硬件算力

量化工程的起点是理解底层比特的物理含义。现代 GPU 推理围绕两套表示体系展开：**低比特浮点**（`FP16`、`BF16`、`FP8`、`MXFP4`、`NVFP4`）与**定点数/整型**（`INT8`、`INT4`）。二者在动态范围、数值分布密度和硬件计算路径上存在本质差异。

在进入具体格式之前，先统一量化工程中最常用的组合记法 **`WxAy`**（扩展形式 **`WxAyKVz`**）：**`W`** 表示权重（Weight）位宽，**`A`** 表示线性层/MoE 输入激活（Activation）位宽，**`KV`** 表示 KV Cache 位宽。例如，`W4A16` 指 4-bit 权重搭配 16-bit（BF16/FP16）激活的仅权重量化；`W8A8` 指权重与激活均压至 8-bit 的权激联合量化；`W4A8` 指 4-bit 权重搭配 8-bit 激活；`W4A4` 指权重与激活均采用 4-bit。该记法只标明位宽而不区分整型与浮点，工程中通常会补注具体编码类型（如 `W4A16-INT4`、`W8A8-FP8`、`W4A4-NVFP4`），累加器默认采用 FP32、输出写回 BF16/FP16，一般不在简称中写出。

### 1. IEEE-754 浮点编码与位宽分工

一个遵循 IEEE-754 思路的浮点数由三部分比特拼接而成：1 位符号位 $$S$$、$$e$$ 位指数位 $$E$$（含偏置 $$\text{bias}$$）以及 $$m$$ 位尾数位 $$M$$。对规格化数（Normal），其真实数值为：

$$
x = (-1)^S \times 2^{E - \text{bias}} \times \left(1 + \frac{M}{2^m}\right).
$$

当指数位全为 $$0$$ 时进入次规格化数（Subnormal），隐藏的整数位由 $$1$$ 变为 $$0$$，用于平滑填补零点附近的空隙，避免突然下溢：

$$
x_{\text{sub}} = (-1)^S \times 2^{1 - \text{bias}} \times \frac{M}{2^m}.
$$

在总比特数固定时，**指数位宽 $$e$$ 决定动态范围（能表示的最大值与最小值跨度）**，**尾数位宽 $$m$$ 决定相对精度（相邻两个可表示数的步长比例）**。大模型参数与激活跨层变化剧烈，动态范围不足会直接导致大量数值溢出截断（Overflow）或归零（Underflow），因此现代 AI 硬件的演进趋势是**优先保证足够的指数位，或通过外部共享缩放因子弥补指数位宽的不足**。

### 2. 从 FP32/FP16/BF16 到 FP8 双格式

16 位浮点中，`FP16` 与 `BF16` 的取舍最能体现这一原则：

- **FP16（`E5M10`）**：拥有 10 位尾数，相对精度较高，但最大可表示值仅 $$65{,}504$$；在深层 Transformer 的残差累积与大激活通道上容易上溢为 `Inf`。
- **BF16（`E8M7`）**：直接保留与 `FP32` 相同的 8 位指数（动态范围高达 $$\approx 3.4\times 10^{38}$$），仅将尾数截短至 7 位。它消除了推理与训练中的绝大多数溢出风险，成为当前大模型默认的高精度基准格式。

当位宽进一步压缩至 8 位（**FP8**）时，仅剩 7 位可供指数与尾数分配，单一格式已无法同时覆盖前向推理与反向梯度的需求。业界（NVIDIA / Arm / Intel 联合规范与 OCP FP8 标准）由此确立了双格式分工：

- **`E4M3`（`float8_e4m3fn`）**：4 位指数（$$\text{bias}=7$$）、3 位尾数，无 `Inf` 编码，仅保留 `NaN`（编码为 `S.1111.111`），将原本用于无穷大的码点让给有限值，最大表示值达到 **$$448$$**。其 3 位尾数保证了相对步长不超过 $$12.5\%$$，专用于**推理与训练前向的权重、激活和 KV Cache**。
- **`E5M2`（`float8_e5m2`）**：5 位指数（$$\text{bias}=15$$）、2 位尾数，动态范围与 `FP16` 完全一致（最大 $$57{,}344$$），但每档指数内只有 4 个均匀刻度，主要服务于**反向传播中动态范围跨越多个数量级的梯度张量**。

> **平台变体提示（`E4M3FNUZ`）**：早期 AMD MI300 系列硬件采用 `float8_e4m3fnuz`（无负零、偏置 $$\text{bias}=8$$），其最大可表示值为 $$240$$ 而非 `e4m3fn` 的 $$448$$，整体数值缩小了一半。在推理引擎跨平台加载标准 `e4m3fn` 权重或 KV Cache 缩放因子时（如后文 vLLM `BaseKVCacheMethod` 中的 `current_platform.is_fp8_fnuz()` 分支），必须对静态 `scale` 乘以 $$2$$ 才能保证数值语义等价。

### 3. FP4 与微缩放格式：OCP MXFP4 vs NVIDIA NVFP4

降至 4 位浮点（**FP4**）后，总编码空间只有 $$2^4 = 16$$ 个状态。当前主流硬件统一采用 **`E2M1`**（1 位符号、2 位指数、1 位尾数，$$\text{bias}=1$$，无 `Inf`/`NaN`），其全部 16 个离散码点仅覆盖 $$[-6, 6]$$ 的极窄区间。

<details markdown="1">
<summary>FP4 E2M1 全部 16 个码点解码表（正半轴 8 个值与负半轴对称）</summary>

| 4-bit 编码（`S.EE.M`） | 数值类型 | 计算公式 | 十进制值 |
| --- | --- | --- | --- |
| `0.00.0` / `1.00.0` | 零 | $$\pm 0$$ | $$+0.0$$ / $$-0.0$$ |
| `0.00.1` / `1.00.1` | 次规格化 | $$\pm 2^{1-1} \times (0 + 0.5)$$ | $$+0.5$$ / $$-0.5$$ |
| `0.01.0` / `1.01.0` | 规格化 | $$\pm 2^{1-1} \times (1 + 0.0)$$ | $$+1.0$$ / $$-1.0$$ |
| `0.01.1` / `1.01.1` | 规格化 | $$\pm 2^{1-1} \times (1 + 0.5)$$ | $$+1.5$$ / $$-1.5$$ |
| `0.10.0` / `1.10.0` | 规格化 | $$\pm 2^{2-1} \times (1 + 0.0)$$ | $$+2.0$$ / $$-2.0$$ |
| `0.10.1` / `1.10.1` | 规格化 | $$\pm 2^{2-1} \times (1 + 0.5)$$ | $$+3.0$$ / $$-3.0$$ |
| `0.11.0` / `1.11.0` | 规格化 | $$\pm 2^{3-1} \times (1 + 0.0)$$ | $$+4.0$$ / $$-4.0$$ |
| `0.11.1` / `1.11.1` | 规格化 | $$\pm 2^{3-1} \times (1 + 0.5)$$ | $$+6.0$$ / $$-6.0$$ |

观察步长分布可见：`E2M1` 在零点附近密集（步长 $$0.5$$），在边缘区域稀疏（$$4.0 \to 6.0$$ 步长 $$2.0$$），天然贴合神经网络权重和激活的钟形集中分布；但离开外部缩放因子，$$[-6, 6]$$ 的窄范围无法独立承载真实张量。

</details>

为了让 `E2M1` 在真实大模型中可用，现代硬件引入了**微缩放（Microscaling，MX）**架构：沿矩阵乘法的规约维度（$$K$$ 维）将极短的一组元素打包为一个微块（Micro-block），共享一个高精度缩放因子，并由 Tensor Core 在硬件指令内部自动完成“逐块乘缩放因子 + 高精度累加”。目前形成两套主流工业规范：

1. **OCP MXFP4（以及同系列的 MXFP8）**：
   - **分组粒度**：每 **32** 个连续元素共享 1 个 8 位纯指数缩放因子 **`UE8M0`**（无符号、8 位指数、0 位尾数，$$\text{bias}=127$$，即严格的 $$2^k$$ 幂次缩放，覆盖 $$2^{-127} \sim 2^{127}$$）。
   - **有效位宽**：$$4 + \frac{8}{32} = 4.25\ \text{bit/元素}$$（MXFP8 为 $$8 + \frac{8}{32} = 8.25\ \text{bit/元素}$$）。
   - **硬件特征**：`UE8M0` 乘法在硬件中退化为指数位整数加法，电路面积极小；代价是缩放因子只能取 2 的整数次幂，若某块的最大值刚好略大于 $$6 \times 2^k$$，被迫上调一档至 $$2^{k+1}$$ 后，块内有效数值利用率最高损失近一半。

2. **NVIDIA NVFP4（Blackwell 原生两级缩放）**：
   - **分组粒度**：将微块缩小一半至每 **16** 个元素，共享 1 个带尾数的 **`E4M3`** 局部缩放因子（取代纯幂次 `UE8M0`），并在整个张量（或矩阵）层面叠加一个 **`FP32` 二级全局缩放因子** $$s_{\text{global}}$$，以弥补 `E4M3` 本身动态范围小于 `UE8M0` 的短板：
     $$
     \hat{x}_{b,i} = s_{\text{global}} \cdot s_{\text{block}, b}^{(\text{E4M3})} \cdot q_{b,i}^{(\text{E2M1})}.
     $$
   - **有效位宽**：忽略摊薄后近乎为零的张量级 FP32 缩放，每元素有效载荷为 $$4 + \frac{8}{16} = 4.5\ \text{bit/元素}$$。
   - **精度优势**：分组减半（$$32 \to 16$$）大幅削弱单个离群值污染邻近元素的半径，而 `E4M3` 的 3 位尾数消除了 `UE8M0` 向上取 2 的幂次造成的量化区间浪费，使 NVFP4 在 W4A4 原生推理中显著缩小了与 FP8 的精度差距。

### 4. 低比特浮点与整型格式全景对比

整型格式（`INT8`、`INT4`）在整个值域内采用**均匀间距**，对均匀分布信号误差最小；而大模型权重与激活高度集中在零点附近、尾部拖长，低比特浮点的**对数间距**把更多码点配置在零点周围，在 4-bit 及 8-bit 下的信噪比（SQNR）通常优于同位宽整型。下表汇总主流推理数值格式的关键参数：

| 格式 | 位分布（S/E/M） | 典型缩放结构 | 有效位宽（bit/元素） | 有限值范围（未缩放） | 核心适用场景 |
| --- | --- | --- | --- | --- | --- |
| `FP32` | 1 / 8 / 23 | 无 | $$32$$ | $$\pm 3.4\times 10^{38}$$ | Tensor Core 累加器、归一化、Router Gate |
| `FP16` | 1 / 5 / 10 | 无 | $$16$$ | $$\pm 65{,}504$$ | Ampere 及更早平台默认半精度 |
| `BF16` | 1 / 8 / 7 | 无 | $$16$$ | $$\pm 3.4\times 10^{38}$$ | 现代大模型默认基准精度与激活格式 |
| `INT8` | 1 符号 + 7 值 | Per-Channel / Per-Token | $$\approx 8$$ | $$[-128, 127]$$ | Ampere/Turing W8A8 推理（需平滑离群值） |
| `FP8 (E4M3)` | 1 / 4 / 3 | Per-Tensor / Block `128×128` | $$\approx 8.0$$ | $$\pm 448$$ | Hopper/Blackwell 主力 W8A8 权重、激活与 KV |
| `FP8 (E5M2)` | 1 / 5 / 2 | Per-Tensor / Block | $$\approx 8.0$$ | $$\pm 57{,}344$$ | 反向梯度、极端大动态范围张量 |
| `MXFP8` | 1 / 4 / 3 | 每 32 元素 `UE8M0` | $$8.25$$ | $$\pm 448 \times 2^{\pm 127}$$ | Blackwell 硬件微缩放线性层与 MoE 激活 |
| `INT4` | 4-bit 补码/无符号 | Group-size 64/128 + FP16 Scale | $$4.125 \sim 4.5$$ | $$[-8, 7]$$ 或 $$[0, 15]$$ | W4A16 仅权重量化（AWQ / GPTQ / Marlin） |
| `MXFP4` | 1 / 2 / 1 | 每 32 元素 `UE8M0` | $$4.25$$ | $$\pm 6 \times 2^{\pm 127}$$ | Blackwell MoE 专家权重与 W4A8/W4A4 推理 |
| `NVFP4` | 1 / 2 / 1 | 每 16 元素 `E4M3` + `FP32` 全局 | $$4.50$$ | $$\pm 6 \times 448 \times s_{\text{global}}$$ | Blackwell 高精度 W4A4 原生推理 |

### 5. 硬件 Roofline 与 Tensor Core 代际收益

量化能否转化为真实端到端加速，取决于**所选量化方案压缩的开销是否命中当前负载的主导瓶颈**（访存受限区需要减少 HBM 搬运字节数，算力受限区需要提升 Tensor Core 峰值吞吐）。以单层线性投影 $$Y = XW$$ 的算术强度模型为例（详见后文[性能分析方法论篇]({% link _llm/nvidia_gpu_inference_profiling.md %})，设输入含 $$B$$ 个有效 Token，权重单参数字节数为 $$b_w$$）：当批大小 $$B$$ 远小于权重维度时，矩阵乘的算术强度（每搬运 1 字节权重执行的浮点运算数）近似为：

$$
I \approx \frac{2 B}{b_w}\ \text{FLOPs/Byte}.
$$

同时，GPU 的 Roofline 拐点为硬件算力峰值与 HBM 带宽之比 $$I^\ast = P_{\text{peak}} / \mathrm{BW}_{\text{HBM}}$$。对比三代 NVIDIA 数据中心 GPU 的稠密（Dense，非 2:4 稀疏）Tensor Core 峰值与低精度支持：

| GPU 架构（代表型号） | HBM 带宽 | BF16 / FP16 稠密峰值 | FP8 稠密峰值 | FP4 稠密峰值 | 原生低精度执行特征 |
| --- | --- | --- | --- | --- | --- |
| **Ampere（A100 80GB SXM）** | $$2.0\ \text{TB/s}$$ | $$312\ \text{TFLOPS}$$ | 无原生支持 | 无原生支持 | 支持 `INT8`（$$624\ \text{TOPS}$$）；`INT4`/`FP8` 权重须反量化为 FP16/BF16 后执行 |
| **Hopper（H100 SXM）** | $$3.35\ \text{TB/s}$$ | $$989\ \text{TFLOPS}$$ | $$1{,}979\ \text{TFLOPS}$$ | 无原生支持 | 原生 `FP8` WGMMA（FP32 累加器存在周期性精度截断，见下文）；无硬件微缩放 |
| **Blackwell（B200 SXM）** | $$8.0\ \text{TB/s}$$ | $$2{,}250\ \text{TFLOPS}$$ | $$4{,}500\ \text{TFLOPS}$$ | $$9{,}000\ \text{TFLOPS}$$ | 原生 `tcgen05` 支持硬件级 `MXFP8` / `MXFP4` / `NVFP4` 块缩放融合乘加 |

从 Roofline 视角可以立刻得出两条关键工程结论：

1. **仅权重量化（W4A16）只移动带宽边界，不提高算力天花板**：在 `B` 很小的 Decode 区间（$$I < I^\ast$$），将权重从 BF16（$$b_w=2$$）压到 INT4/FP4（$$b_w \approx 0.5$$）使 HBM 权重搬运量降为 $$1/4$$，带来接近 3–4 倍的理论带宽加速；但一旦进入大 Batch Decode 或 Prefill（$$I > I^\ast$$），因为计算仍走 BF16/FP16 Tensor Core（且多出寄存器内反量化指令），W4A16 的算力上限与 BF16 持平甚至略慢。
2. **权激联合低精度（W8A8 / W4A4）同步释放算力与带宽**：在 Hopper FP8 或 Blackwell NVFP4 上，$$b_w$$ 减半/减至 $$1/4$$ 的同时，$$P_{\text{peak}}$$ 翻倍/增至 4 倍，Roofline 拐点 $$I^\ast$$ 与算术强度 $$I$$ 同比例右移——跨过拐点所需的临界 Batch Size 基本保持稳定，而在拐点左侧享受 2×–4× 带宽加速，在拐点右侧享受 2×–4× Tensor Core 算力加速。

### 6. 混合精度执行模型：量化时机、异构计算与微缩放软硬件分工

在真实推理与训练流水线中，低精度运算由**不同生命周期的量化/反量化动作**、**混合精度矩阵乘指令**以及**内核库对硬件约束的显式适配**共同组成。

#### 1. 权重、激活与 KV Cache 的量化与反量化时机

| 张量类型 | 量化发生时机 | 反量化 / 反缩放发生时机 |
| --- | --- | --- |
| **权重（Weights）** | 绝大多数在**离线导出 checkpoint 时**完成（PTQ 校准或 QAT/原生低精度训练）；少数在线量化方案在**引擎启动加载期**完成，推理热路径不量化权重 | **W4A16/W8A16**：前向 GEMM 内核在**片上寄存器内实时解包反量化**为 BF16/FP16（绝不写回 HBM）；<br/>**原生 W8A8/W4A8/W4A4**：直接由 Tensor Core 读取低精度比特，在硬件微缩放单元或 GEMM Epilogue 中乘以 `scale` |
| **激活（Activations）** | **推理热路径中实时在线量化**（进入各层 Linear/MoE 前将 BF16 激活转为 FP8/FP4；静态量化乘预存常量，动态量化在线归约 `amax`，理想形态为融合在上游 `RMSNorm`/`SwiGLU` 末尾） | **无独立反量化步骤**：GEMM 在 FP32 累加器内完成计算并在 Epilogue 乘以 `scale` 后直接写出 BF16，自然汇入高精度残差流 |
| **KV Cache** | **Attention 写缓存时实时量化**：当前步算出新 $$K,V$$（施加 RoPE 后）时，由 `reshape_and_cache` 融合核量化为 FP8/FP4 写入物理块池 | **Attention 读历史 KV 时**：BF16 $$Q$$ 搭配 FP8/FP4 $$K,V$$ 时，在 FlashAttention/FlashMLA 内核的**SRAM/寄存器内实时反量化**；原生 FP8 Attention 则连 $$Q$$ 一并量化为 FP8，直接走 FP8 Tensor Core 并在 Softmax 前后重缩放 |

*(在 FP8/FP4 混合精度训练中，主权重与优化器状态保留 FP32，每步前向/反向前由软件将权重与激活在线量化为低精度工作副本，反向梯度通常量化为 `E5M2`。)*

在满足硬件 MMA 格式配对与联合分布变换约束的前提下，权重、激活与 KV Cache 的量化工作流可按需组合选型：

- **权重生成路径（PTQ vs QAT / 原生低精度训练）**：**后训练量化（PTQ，Post-Training Quantization）**在模型训练完成后仅凭少量校准数据（甚至零数据）离线计算缩放因子与等价权重变换，成本低、上线快；**量化感知训练（QAT，Quantization-Aware Training）**与**原生低精度训练**在训练或继续预训练阶段将权重与激活的量化约束纳入前向与梯度优化，使权重数值与中间激活分布共同适应低比特网格，适合 W4A4 等极低比特高精度诉求。两者在推理部署阶段最终都交付已离线量化的权重 checkpoint。
- **激活与 KV Cache 的缩放因子确定方式（静态 vs 动态）**：由于用户输入在推理时才产生，激活与 KV Cache 的张量本体始终在推理热路径中实时量化；**静态（Static）**与**动态（Dynamic）**区分的是**缩放因子 `scale` 的确定时机**。静态方案利用离线校准集提前固化每层 `input_scale` 或 `k_scale`/`v_scale`，推理热路径直接乘常量完成转型，无归约开销，但面对分布漂移易截断；动态方案在推理热路径按当前输入实时归约 `amax` 计算缩放因子，精度稳健，依赖算子融合消解额外访存。

#### 2. 混合精度矩阵乘 $$C = A \times B$$ 的处理机制

大模型中几乎每一次低精度矩阵乘都涉及不同精度的协作，分为两类典型形态：

- **低精度输入 + 高精度累加与输出（常态）**：如 `FP8 × FP8 → FP32 累加 → BF16 输出` 或 `NVFP4 × NVFP4 → FP32 累加 → BF16 输出`。内积沿规约维 $$K$$ 需累加数千项，低精度直接累加会迅速溢出或损失有效位，因此由**硬件 Tensor Core MMA 指令**原生完成“低精度乘 + FP32 寄存器累加”，全部 $$K$$-tile 累加结束后，再由**软件 Kernel Epilogue（CUDA Core 尾部后处理）**乘上缩放因子、加偏置并转型为 `BF16` 写回 HBM。
- **异构精度输入（$$A$$ 与 $$B$$ 位宽或格式不同）**：在 `W4A16`（BF16 激活 × INT4/FP4 权重）、`W4A8`（MXFP8 激活 × MXFP4 权重）、`BF16 Q × FP8 KV` Attention 以及训练反向传播（`E5M2` 梯度 × `E4M3` 激活/权重）中极为普遍。其执行路径取决于硬件代际：
  1. **硬件原生异构 MMA**：Hopper 与 Blackwell 原生支持 `E5M2 × E4M3`；Blackwell `tcgen05` 进一步支持微缩放异构输入直乘（如 `MXFP8 × MXFP4`），硬件电路直接对齐双侧操作数与各自块缩放并累加到 FP32。
  2. **软件寄存器即时升精度（Upcast / Dequant）**：当硬件不支持对应异构组合时（如 Ampere/Hopper 运行 W4A16，或 Hopper 运行 W4A8），定制内核（Marlin、CUTLASS Mixed-Input GEMM、Machete、FlashAttention）以低比特紧凑格式从 HBM 读入较窄一侧以吃满带宽红利，在 SM 内部寄存器中通过高效位运算指令即时解包转换为与另一侧相同的精度，再送入同精度 Tensor Core 指令，并借助双缓冲流水将解包开销隐藏在访存与计算之后。

#### 3. MXFP / NVFP 的软硬件职责边界

Blackwell 对 MXFP8/MXFP4/NVFP4 的“硬件原生支持”聚焦在底层矩阵乘加指令，**仍需上层内核与框架栈显式适配**：

- **硬件承担**：在单条 `tcgen05` MMA 指令内同步读取低精度数据块与对应的 8-bit 块缩放因子（`UE8M0` 或 `E4M3`），在电路内完成逐块缩放与高精度累加，省去了 Hopper 软件级 `K=128` tile 搬出至 CUDA Core 重缩放的开销。
- **软件必须承担**：
  1. **在线量化与位打包**：硬件 MMA 只消费低精度数据，软件必须编写独立的或融合进 `RMSNorm`/`SwiGLU` 的量化内核，沿 $$K$$ 维每 16/32 元素归约 `amax`、计算块 scale 并将每两个 FP4 打包进一个 `uint8`。
  2. **硬件专用交错布局（Swizzled Scale Layout）**：Tensor Core 要求块缩放张量在显存中按特定 tile 交错排布，权重侧需在加载后离线重排 `weight_scale`，激活侧动态量化内核写出 `act_scale` 时须直接按 swizzled 地址写入。
  3. **NVFP4 二级全局缩放**：硬件 MMA 仅处理 16 元素粒度的 `E4M3` 块缩放，张量级 `FP32` 全局缩放乘积 $$s_{\text{global}, A} \cdot s_{\text{global}, B}$$ 仍由软件在 GEMM Epilogue 中手动乘入。
  4. **训练反向转置重分块**：微缩放沿规约维 $$K$$ 切分，训练反向计算 $$dX$$ 与 $$dW$$ 时规约维切换，软件必须沿新维度重新量化并生成对应的块缩放张量。

真正向上层模型与业务屏蔽这些复杂度的，是 CUTLASS、cuBLASLt、FlashInfer、DeepGEMM 与 vLLM 等底层内核库和推理引擎。

---

## 二、量化数学原理、粒度体系与误差控制

理解硬件收益后，核心工程问题转化为：**在给定比特预算下，如何设计映射关系、缩放粒度与前处理变换，使模型输出分布的扰动最小化**。

### 1. 对称与非对称量化映射

给定浮点张量 $$x$$ 及其目标量化整数/低精度浮点区间 $$[q_{\min}, q_{\max}]$$，线性量化包含两类基本形式：

- **非对称（仿射）量化**：同时引入缩放因子 $$s > 0$$ 与零点偏移 $$z \in \mathbb{Z}$$，将真实范围 $$[\alpha, \beta]$$ 线性映射到 $$[q_{\min}, q_{\max}]$$：
  $$
  s = \frac{\beta - \alpha}{q_{\max} - q_{\min}}, \qquad z = \operatorname{round}\!\left(q_{\min} - \frac{\alpha}{s}\right), \qquad q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right).
  $$
  反量化恢复为 $$\hat{x} = s (q - z)$$。当激活分布经过 ReLU/SiLU 呈现明显单侧偏态时，非对称量化能充分利用码点空间；但在矩阵乘 $$(q_X - z_X)(q_W - z_W)$$ 展开时会引入额外的交叉偏移项 $$z_X q_W$$ 与 $$q_X z_W$$，增加在线计算开销。
- **对称量化**：固定 $$z = 0$$，令范围对称取 $$[-\alpha, \alpha]$$（最常见为绝对值最大值 $$\alpha = \max \lvert x \rvert$$），则：
  $$
  s = \frac{\alpha}{q_{\max}}, \qquad q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right),\; -q_{\max},\; q_{\max}\right), \qquad \hat{x} = s \cdot q.
  $$
  对称量化让矩阵乘直接简化为 $$s_X s_W \cdot (q_X q_W)$$，无需偏移补偿，因此**现代 FP8、MXFP4、NVFP4 硬件路径几乎全部采用对称量化**。工程实现中还需处理两项边界保护：对全零块或 padding 区域设置下界 $$s = \max(\alpha / q_{\max},\; \epsilon)$$ 避免 $$0 / 0$$ 产生 `NaN`；对超界元素使用饱和截断（硬件 `satfinite` 转换模式），防止在无 `Inf` 编码的 `E4M3` 格式中上溢为 `NaN` 并沿残差流污染整条序列。

量化引入的总均方误差可分解为两项互斥来源：

$$
\mathbb{E}\!\left[(x - \hat{x})^2\right] = \underbrace{\mathbb{E}\!\left[(x - \operatorname{clip}(x, -\alpha, \alpha))^2\right]}_{\text{截断误差（Clipping Error）}} + \underbrace{\mathbb{E}\!\left[(\operatorname{clip}(x, -\alpha, \alpha) - \hat{x})^2\right]}_{\text{舍入误差（Rounding Error）}}.
$$

若将截断阈值 $$\alpha$$ 设为整个张量的绝对最大值（AbsMax），截断误差为零，但单个极端离群值会撑大步长 $$s$$，导致绝大多数正常数值落入粗糙刻度、舍入误差暴增；反之若激进压低 $$\alpha$$，正常值精度提高，但头部离群值被暴力削平同样会毁掉语义。所有高级量化算法（粒度细分、裁剪搜索、通道平滑、旋转变换）的本质，都是在优化这两项误差的帕累托边界。

### 2. 量化粒度谱系与规约维度分块

缩小每个缩放因子 $$s$$ 覆盖的元素数量，是压缩动态范围跨度最直接的方法。以线性层矩阵乘 $$Y = XW$$ 为例，设输入激活 $$X \in \mathbb{R}^{M \times K}$$、权重 $$W \in \mathbb{R}^{K \times N}$$，其中 $$M$$ 为当前批次的 Token 数，$$K$$ 为输入特征维（即内积求和 $$\sum_{k=1}^{K} x_{m,k} w_{k,n}$$ 的**规约维**），$$N$$ 为输出特征维（对应权重的 $$N$$ 个输出通道）。按共享同一缩放因子的元素范围从粗到细，量化粒度分为五个层级：

| 粒度层级 | 共享同一 `scale` 的元素范围 | 缩放因子形状 | 硬件执行与典型组合 |
| --- | --- | --- | --- |
| **Per-Tensor（逐张量）** | 整个激活矩阵（$$M \times K$$）或整个权重矩阵（$$K \times N$$）全部元素 | 标量 $$1$$ | 元数据开销最低；单个极端值会撑大全局步长，常见于早期静态校准 FP8 |
| **Per-Token / Per-Channel** | 激活中**单个 Token 的整行**（$$K$$ 个通道）；权重中**单个输出通道的整列**（$$K$$ 个参数） | 激活 $$M \times 1$$，权重 $$1 \times N$$ | 保持规约维 $$K$$ 完整，缩放因子可提至求和号外（$$Y_{m,n} = s^X_m s^W_n \sum_k q^X_{m,k} q^W_{k,n}$$），在 GEMM 结束后的 Epilogue 一次性乘入，兼容所有标准 Tensor Core 指令（常见于 W8A8-INT8 / FP8） |
| **Group-wise（1D 分组）** | 沿 $$K$$ 维每连续 $$G$$ 个元素为一组（典型 $$G \in \{64, 128\}$$） | 权重 $$(K / G) \times N$$（或激活 $$M \times (K / G)$$） | 沿 $$K$$ 维切分；在 W4A16 仅权重量化中最常见，寄存器将 INT4/FP4 权重解包为 FP16 时顺手乘以组内 `scale` 完成反缩放 |
| **Block-wise（2D 分块）** | 权重沿 $$K$$、$$N$$ 双向切成 $$B \times B$$ 二维方块，激活常配沿 $$K$$ 维 $$1 \times B$$ 分组（典型 $$B = 128$$） | 激活 $$M \times (K / B)$$，权重 $$(K / B) \times (N / B)$$ | 沿 $$K$$ 维切分；缩放因子无法提至总求和号外，GEMM 主循环每完成一个 $$K=B$$ tile 需在 CUDA Core 上做 FP32 级别重缩放再累加（典型如 Hopper FP8 权激联合） |
| **Microscaling（硬件微块）** | 激活与权重均沿 $$K$$ 维每 $$g$$ 个连续元素为一个超短微块（$$g \in \{32, 16\}$$） | 激活 $$M \times (K / g)$$，权重 $$(K / g) \times N$$（8-bit `scale`） | 沿 $$K$$ 维极限细化；Blackwell `tcgen05` Tensor Core 在单条 MMA 指令内部直接消化块缩放，消除软件级 tile 重缩放瓶颈（对应 `MXFP8` / `MXFP4` / `NVFP4`） |

这五个层级在硬件实现上以**“是否切分规约维 $$K$$”**为分水岭：前两级保持规约维 $$K$$ 完整，整个内积共享一对缩放因子，反缩放推迟到矩阵乘尾部后处理阶段（Epilogue，负责缩放、加偏置并写回显存）即可；从 Group-wise 开始沿规约维 $$K$$ 切分后，每段内积拥有各自独立的 `scale`，必须在累加过程中借助寄存器解包、CUDA Core 逐 tile 重缩放或硬件微缩放电路实时完成缩放融合。

逻辑上，**量化粒度与数值精度相互独立**——任何位宽理论上都能搭配不同粒度（例如 FP8 同样可做 1D 分组，OCP Microscaling 标准亦覆盖 `MXFP8`/`MXFP6`/`MXFP4`/`MXINT8`）。工程实践中收敛出上表的代表性组合，主要受三项现实约束驱动：

1. **低比特倒逼细粒度**：8-bit 拥有 256 个码点，Per-Token/Per-Channel 或 `128×128` 分块已足够稳健；4-bit 仅有 16 个码点（FP4 `E2M1` 未缩放范围仅 $$[-6, 6]$$），必须细化到 Group-wise（64/128）或 Microscaling（32/16）才能守住精度。
2. **指令集与解包路径约束**：W4A16 原本就在寄存器执行权重解包，顺手乘入 1D 组缩放几乎零额外开销；而 32/16 元素级别的微缩放若全靠软件逐块重缩放代价过高，只有由 Blackwell `tcgen05` 将块长与 8-bit `scale` 格式固化进硅片指令后才具备实用价值，因此落地时直接对应硬件支持的 `MXFP8` / `MXFP4` / `NVFP4`。
3. **Hopper FP8 累加精度与 Block-wise 缩放的协同**：Hopper 架构的 `wgmma` FP8 指令虽标称采用 FP32 累加器，但其内部高位累加截断至约 14 位有效尾数（约等于 22 位浮点精度），在大 $$K$$ 维长累加时会出现可观的漂移。DeepSeek-V3/V4 采用 `1×128` 激活分组与 `128×128` 权重分块，在数值上隔离离群值的同时，让软件内核每完成一个 `K=128` tile 的 Tensor Core 乘加，便将部分和提升到 CUDA Core 的完整 FP32 寄存器中乘以块缩放因子再累加，从根源上消除了 Hopper FP8 硬件累加误差。

### 3. 量化误差来源与四类主流控制算法

细化缩放粒度能缩小局部动态范围，但在极低比特下仍面临两类性质不同、彼此叠加的误差来源：

- **低比特固有舍入误差**：将连续实数映射到有限离散刻度时必然产生离散化误差（对应第二章第 1 节中的舍入误差项）。即使张量分布平滑、无极端尖峰（例如近似高斯分布的线性层权重 $$W$$），压至 4-bit（总共仅 16 个码点）时，刻度本身的粗糙度仍会造成显著的层输出漂移。
- **激活系统性离群值（分布放大器）**：大量实证研究表明，一旦 Transformer 参数规模超过约 6.7B，隐藏层激活张量 $$X \in \mathbb{R}^{M \times K}$$ 中会稳定涌现**系统性离群值（Emergent Outliers）**——幅值超出均值 20–100 倍的极大值稳定集中在极少数固定特征通道（不到总维度的 $$0.1\% \sim 1\%$$），且几乎对每一个输入 Token 都会触发，而线性层权重 $$W$$ 沿通道的分布则相对平缓。在 Per-Token 激活量化下，同一 Token 的全部 $$K$$ 个通道共享一个缩放因子 $$s^X_m$$：只要其中 1 个离群通道的值高达 $$80$$，其余 $$4095$$ 个通道都在 $$[-1, 1]$$ 内，整个 Token 的刻度就会被撑大 80 倍，使上节所述的“截断 vs 舍入”矛盾急剧恶化——保留离群值会让超过 $$99\%$$ 的正常通道遭遇严重舍入压缩，压低截断阈值则会暴力削平关键离群特征。

围绕**激活离群值重塑**与**低比特舍入误差补偿**，工业界演化出四类主流控制算法，沿“对角缩放 → 局部误差补偿 → 正交旋转 → 训练期端到端适应”的路径层层递进，并随目标位宽与粒度按需组合：

#### 1. 等价通道缩放迁移（SmoothQuant 与 AWQ）
针对**激活离群通道**，利用矩阵乘法的对角缩放不变性，对任意正对角矩阵 $$\operatorname{diag}(s)$$ 均有严格代数恒等式：

$$
Y = X W = \bigl(X \operatorname{diag}(s)^{-1}\bigr)\bigl(\operatorname{diag}(s) W\bigr) = \hat{X} \hat{W}.
$$

等价变换 $$\operatorname{diag}(s)$$ 与量化缩放因子 `scale` 各自作用于正交维度：硬件友好的激活量化（Per-Token）必须让同一 Token 的全部 $$K$$ 个通道共享一个标量 `scale`（按**行**缩放），受第二章第 2 节规约维 $$K$$ 约束，无法在推理矩阵乘里给激活按列单独配 `scale`；而等价变换 $$\operatorname{diag}(s)^{-1}$$ 恰恰沿输入通道维（按**列**）逐通道调整幅值，并将 $$s_j^{-1}$$ 离线吸收进前一层 LayerNorm/RMSNorm 的仿射权重、把 $$s_j$$ 乘进权重对应行，推理期引入零额外计算。基于同一恒等式，两大经典方法面向不同量化目标：

- **SmoothQuant（面向 W8A8）**：通过迁移系数 $$\alpha \in [0, 1]$$（典型取 $$0.5$$）定义 $$s_j = \max(\lvert X_{:,j} \rvert)^\alpha / \max(\lvert W_{j,:} \rvert)^{1-\alpha}$$，利用“激活尖、权重平”的不对称性，把激活单侧高达数十上百倍的动态跨度开方分摊给权重，使 $$\hat{X}$$ 与 $$\hat{W}$$ 在 8-bit 刻度下同时落入舒适区。
- **AWQ（Activation-aware Weight Quantization，面向 W4A16）**：在 W4A16 中激活保持 FP16/BF16、无需压平，核心洞见在于**与高幅值激活通道相乘的那 $$0.1\% \sim 1\%$$ 显著权重通道哪怕出现微小舍入误差，也会被大激活放大百倍**。AWQ 用少量校准集统计激活通道均值，以网格搜索确定最优 $$s_j = \bar{x}_j^\alpha$$ 主动放大显著权重通道（在不撑大或微调组内 `scale` 的前提下让显著权重占据更多 4-bit 刻度、提升相对分辨率），同时将高精度激活对应缩小 $$s_j^{-1}$$，无需反向传播即可稳住 4-bit 权重精度。

<details markdown="1">
<summary>手算示例：SmoothQuant 的跨度分摊与 AWQ 的显著权重保护</summary>

**示例 A（SmoothQuant，简化整数刻度 $$[-10, 10]$$）**：设 1 个 Token、2 个输入通道的激活 $$X = [100,\; 1]$$（通道 1 为 100 倍离群值），权重 $$W = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$$，真实输出 $$Y = XW = [101,\; 101]$$。

- **直接 Per-Token 量化 $$X$$**：整行共享 `scale` $$= 100 / 10 = 10$$，得到 $$q_X = \operatorname{round}([100/10,\; 1/10]) = [10,\; 0]$$，通道 2 的信息完全丢失，输出退化为 $$[100,\; 100]$$。
- **SmoothQuant 迁移（$$\alpha = 0.5$$，$$s = [10,\; 1]$$）**：$$\hat{X} = [10,\; 1]$$，$$\hat{W} = \begin{bmatrix} 10 & 10 \\ 1 & 1 \end{bmatrix}$$。此时激活从 `100:1` 拆分为激活 `10:1` 与权重 `10:1`，两侧以 $$[-10, 10]$$ 量化时 `scale` 均为 $$1$$，得到 $$q_{\hat{X}} = [10,\; 1]$$ 与 $$q_{\hat{W}} = \begin{bmatrix} 10 & 10 \\ 1 & 1 \end{bmatrix}$$，零误差还原 $$Y = [101,\; 101]$$。

**示例 B（AWQ，W4A16 激活保 FP16，权重简化刻度 $$[-7, 7]$$）**：设激活 $$X = [100,\; 1]$$，单输出通道权重 $$w = [0.08,\; 1.0]^\top$$，真实输出 $$y = 100 \times 0.08 + 1 \times 1.0 = 9.0$$。

- **直接量化 $$w$$**：`scale` $$= 1.0 / 7 \approx 0.1429$$。$$w_1 = 0.08 \to \operatorname{round}(0.56) = 1$$（反量化 $$1/7 \approx 0.1429$$），$$w_2 = 1.0 \to 7$$。$$w_1$$ 的舍入误差被大激活 $$100$$ 放大，输出变为 $$100 \times 0.1429 + 1.0 = 15.29$$（误差高达 $$+6.29$$）。
- **AWQ 放大显著通道（取 $$s = [7,\; 1]$$）**：$$\hat{w} = [0.56,\; 1.0]^\top$$，$$\hat{x} = [100/7,\; 1]$$。量化 $$\hat{w}$$ 时最大幅值仍为 $$1.0$$、`scale` 维持 $$1/7$$ 不变，$$\hat{w}_1 = 0.56 \to \operatorname{round}(3.92) = 4$$（反量化 $$4/7$$），通道 1 的有效分辨率提升 7 倍；输出变为 $$(100/7)\times(4/7) + 1.0 \approx 9.16$$，误差骤降至 $$+0.16$$。

</details>

#### 2. 二阶海森误差补偿（GPTQ）
与 AWQ 通过通道缩放“事前保护显著权重”不同，**GPTQ** 直接针对**权重的低比特固有舍入误差**做“事中补偿”。朴素逐元素四舍五入（RTN）只最小化权重自身误差 $$\lVert W - \widehat{W} \rVert_2^2$$，而 GPTQ 直接最小化层输出重构误差：

$$
\min_{\widehat{W}} \lVert X W - X \widehat{W} \rVert_2^2.
$$

其直觉在于**利用特征通道间的相关性让未量化权重“补位”**：真实激活的各输入通道高度相关，当第 $$q$$ 个输入通道对应的权重产生舍入误差 $$\delta_q$$ 时，可以按输入二阶矩（海森矩阵 $$H = 2 X^\top X + \lambda I \in \mathbb{R}^{K\times K}$$，同一层全部输出通道共享同一 $$H$$）算出最优调整量，实时微调尚未量化的权重分量来抵消输出漂移。以单个输出通道的权重向量 $$w \in \mathbb{R}^K$$ 为例，第 $$q$$ 维量化后，对剩余未量化集合 $$F$$ 的闭式最优更新为：

$$
\Delta w_F = - \frac{w_q - \operatorname{quant}(w_q)}{[H^{-1}]_{q,q}} \cdot (H^{-1})_{F, q}.
$$

GPTQ 借助 Cholesky 分解高效维护逆海森矩阵，并配合按 $$B=128$$ 维批处理的 Lazy Batch Update，在单张 GPU 上数小时内即可完成数百亿参数模型的 W4A16 校准。由于它作用于权重离散化阶段，在工程上还可接在缩放或旋转变换之后串联使用。

<details markdown="1">
<summary>手算示例：GPTQ 利用相关通道抵消舍入误差</summary>

设两样本校准输入 $$X = \begin{bmatrix} 1 & 1 \\ 2 & 2 \end{bmatrix}$$（两通道完全正相关），加阻尼 $$\lambda = 0.01$$ 得海森矩阵：

$$
H = 2 X^\top X + 0.01 I = \begin{bmatrix} 10.01 & 10 \\ 10 & 10.01 \end{bmatrix}, \qquad -\frac{(H^{-1})_{2,1}}{[H^{-1}]_{1,1}} = \frac{10}{10.01} \approx 1.
$$

设权重 $$w = [1.4,\; 1.4]^\top$$，真实输出 $$Xw = [2.8,\; 5.6]^\top$$，目标量化至整数网格 $$\mathbb{Z}$$：

- **朴素四舍五入（RTN）**：两分量各自舍入为 $$\hat{w} = [1,\; 1]^\top$$，输出变为 $$[2.0,\; 4.0]^\top$$，两项舍入误差同向叠加，输出误差达 $$[-0.8,\; -1.6]^\top$$。
- **GPTQ 顺序补偿**：先量化 $$w_1 = 1.4 \to 1$$（误差 $$\delta_1 = +0.4$$）；根据闭式公式将未量化的 $$w_2$$ 补偿更新为 $$w_2' = 1.4 + 0.4 \times \frac{10}{10.01} \approx 1.80$$；再量化 $$w_2' \to 2$$，得 $$\hat{w}_{\text{GPTQ}} = [1,\; 2]^\top$$。最终输出 $$[3.0,\; 6.0]^\top$$，误差缩减至 $$[+0.2,\; +0.4]^\top$$（仅为 RTN 的 $$1/4$$）。在 $$K=4096$$ 的真实模型中，大量相关通道共同分摊误差，输出漂移可进一步压低一个数量级。

</details>

#### 3. 正交旋转平滑（QuaRot / SpinQuant）
SmoothQuant 的本质是把激活的动态跨度按比例“搬家”到权重上，两侧跨度乘积并未减小；一旦进入 **W4A4**（权重与激活均压至 4-bit，正半轴仅 7–8 格）或 **4-bit KV Cache**，把 `100:1` 拆成两边各 `10:1` 后**两侧都扛不住**。**计算不变性旋转（Computational Invariance）**提供了几何级升级：对任意正交矩阵 $$Q$$（满足 $$Q^\top Q = I$$，工程上常选用满足快速变换 $$O(K \log K)$$ 的随机 Hadamard 矩阵，SpinQuant 进一步用少量梯度学习最优旋转 $$Q$$），有：

$$
Y = X W = (X Q)(Q^\top W), \qquad \operatorname{RMSNorm}(X Q) = \operatorname{RMSNorm}(X) Q.
$$

直觉上，正交旋转保持向量长度（$$\ell_2$$ 范数）不变，却把原本集中在 1–2 个坐标轴上的极端尖峰旋转到对角方向，使能量按 $$1/\sqrt{K}$$ 的比例均匀平摊至全部 $$K$$ 个维度——无需权重替激活“背锅”，**激活与权重同时趋近于无尖峰的各向同性高斯分布**。由于 RMSNorm 仅依赖向量 $$\ell_2$$ 范数，绝大多数旋转矩阵可以穿过整个残差流并离线融合进线性层权重中（仅在无法穿透的非线性边界处做极低开销的在线快速 Hadamard 变换）。实践中，QuaRot/SpinQuant 往往作为前处理与 GPTQ 串联，构成高精度 W4A4 PTQ 的标准流水线。

<details markdown="1">
<summary>手算示例：Hadamard 正交旋转平摊离群尖峰</summary>

取 $$K = 4$$，含离群尖峰的激活向量 $$x = [8.0,\; 0.2,\; -0.2,\; 0.0]$$（通道 1 为 40 倍尖峰），构造 4 维正交 Hadamard 矩阵：

$$
H_4 = \frac{1}{2}\begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & -1 & 1 & -1 \\ 1 & 1 & -1 & -1 \\ 1 & -1 & -1 & 1 \end{bmatrix}.
$$

- **旋转前量化（简化刻度 $$[-4, 4]$$）**：`scale` $$= 8.0 / 4 = 2.0$$，量化结果 $$q_x = \operatorname{round}([4.0,\; 0.1,\; -0.1,\; 0.0]) = [4,\; 0,\; 0,\; 0]$$，正常通道的 $$\pm 0.2$$ 细节全部归零。
- **旋转后**：$$\hat{x} = x H_4 = [4.0,\; 3.8,\; 4.2,\; 4.0]$$（$$\ell_2$$ 范数平方保持 $$64.08$$ 不变），最大幅值直接减半，全部 4 个分量集中在 $$[3.8, 4.2]$$ 窄区间内，所有通道均能获得充分的刻度精度。推演至真实隐藏维 $$K = 4096$$，单通道尖峰经 $$H_{4096}$$ 旋转后幅值直接按 $$\sqrt{4096} = 64$$ 倍压低；同时将下一层权重离线左乘 $$H_4^\top$$（$$\hat{W} = H_4^\top W$$），矩阵乘结果 $$\hat{x}\hat{W} = xW$$ 严格等价。

</details>

#### 4. 原生低精度感知训练（QAT / Native FP8 & FP4）
前三类均属于**后训练量化（PTQ）**，只能在 BF16 模型权重定型后通过变换与补偿修补分布；而对于从零训练或持续预训练的新一代前沿模型（如 DeepSeek-V3/V4 与主流 Blackwell 适配模型），更彻底的做法是在预训练或退火阶段直接引入**细粒度块量化前向（Fake Quant / Native FP8-FP4）**，让损失函数直接“看见”低精度离散化后果。

训练时的核心障碍在于离散取整函数 `round` 呈阶梯状，导数几乎处处为零，按严格链式法则反向梯度会中断。QAT 借助**直通估计器（STE，Straight-Through Estimator）**解决这一问题：前向仍使用真实的离散取整值计算损失，反向传播则近似令 $$\frac{\partial \operatorname{round}(u)}{\partial u} \approx 1$$，将梯度完整透传回一份始终维护在 **FP32 精度下的主权重**。通过持续累积微小梯度，主权重得以跨越离散刻度边界，并从源头抑制极端激活离群值的涌现，从而取得高于纯 PTQ 的精度上限。

<details markdown="1">
<summary>手算示例：STE 帮助 FP32 主权重跨越离散取整台阶</summary>

设 FP32 主权重 $$w = 1.3$$，目标离散网格为整数 $$\mathbb{Z}$$，损失函数 $$L(q) = \frac{1}{2}(q - 2)^2$$（理想量化值应为 $$2$$），学习率 $$\eta = 0.5$$：

1. **前向（带离散量化）**：$$q = \operatorname{round}(1.3) = 1$$，算出损失 $$L = \frac{1}{2}(1 - 2)^2 = 0.5$$，对量化值的梯度 $$\frac{\partial L}{\partial q} = q - 2 = -1$$。
2. **反向（STE 透传梯度）**：严格导数 $$\frac{\partial q}{\partial w} = 0$$ 会让梯度归零、权重卡死；STE 近似令 $$\frac{\partial q}{\partial w} \approx 1$$，从而把 $$\frac{\partial L}{\partial w} \approx -1$$ 传回 FP32 主权重。
3. **更新与跃迁**：$$w_{\text{new}} = 1.3 - 0.5 \times (-1) = 1.8$$。下一步前向 $$q_{\text{new}} = \operatorname{round}(1.8) = 2$$，权重成功跨过取整边界 $$1.5$$，损失降为 $$0$$。

</details>

---

## 三、权重、激活与 KV Cache 的分层量化策略

真实生产模型极少对全网所有张量“一刀切”使用单一精度，而是结合并发场景、硬件代际和模块数值敏感度做分层组合。

### 1. 权重与激活的粒度-算法协同与组合选型

将第一章的位宽、第二章第 2 节的**细化粒度**与第二章第 3 节的**控制算法**组装为具体部署方案时，核心在于把握两条路径的协同边界：细化粒度走**空间隔离**路线，缩小每个 `scale` 覆盖范围以压缩离群值污染半径；控制算法走**分布重塑与误差补偿**路线，直接改造数值分布或通过优化抵消离散误差。二者在不同位宽下呈现**“8-bit 逐步替代、4-bit 深度互补”**的规律：

- **8-bit 区间（细粒度逐步替代离群值搬运算法）**：`SmoothQuant` 专为不切分规约维 $$K$$ 的粗粒度硬件（如 Ampere `Per-Token / Per-Channel` INT8 与早期静态 FP8）设计；演进至 Hopper `Block-wise (1×128 / 128×128)` 与 Blackwell `MXFP8 (1×32)` 后，沿 $$K$$ 维的空间隔离已将单个离群通道锁在局部块内，现代 FP8 生产推理普遍直接采用在线动态块量化，不再需要 SmoothQuant 等离线平滑变换。
- **4-bit 区间（细粒度与控制算法强互补）**：降至 4-bit 后整个值域仅有 16 个离散码点，即便微块缩小至 16 或 32 个元素，仍面临**块内离群值**（块内混入 1 个大值就会压扁同块其余元素）与 **16 码点固有舍入误差**，因此各控制算法与目标粒度深度配合：
  - **AWQ** 高度匹配 W4A16 的 `Group-wise (64/128)`，其网格搜索系数 $$\alpha$$ 在既定 `group_size` 下平衡“显著通道分辨率提升”与“同组其他权重步长微增”（粒度粗至 Per-Channel 易撑大整列 `scale`，细至 16 元素微块则按整输入通道缩放的边际收益减弱）；
  - **GPTQ** 的二阶补偿公式在数学上与粒度解耦，但在 `Group-wise` 校准中须每进入新分组便基于前面补偿更新后的最新权重重定该组 `scale`，粒度越细叠加后的重构精度越高，且可接在缩放或旋转之后串联使用；
  - **QuaRot / SpinQuant** 与 `Microscaling` 强互补，全局旋转或对齐 16/32/128 块长的**分块 Hadamard 旋转**可有效拉平微块内尖峰，常与 GPTQ 串联构成高精度 W4A4 PTQ 流水线；
  - **QAT / 原生微块训练**与部署粒度**强绑定（训推粒度一致）**，训练前向直接模拟目标部署的块/微块格式（如 DeepSeek-V3/V4 的 `1×128`/`128×128` FP8 或 Blackwell `16`/`32` 微块 FP4），粒度越细收敛越逼近 BF16 基线，部署时切回粗粒度则会破坏训练收益。

综合上述协同规律与第一章第 5 节的 Roofline 约束，主流权重与激活组合方案的显存与吞吐选型如下：

| 量化方案 | 典型粒度与算法组合 | 显存压缩比 | 低并发 Decode 表现 | 高并发 / Prefill 表现 | 典型适用场景 |
| --- | --- | --- | --- | --- | --- |
| **W4A16** | `Group-wise (64/128)` + AWQ / GPTQ（Marlin） | $$\sim 3.5\times$$ | 极佳（HBM 权重搬运减至 $$1/4$$） | 持平或略逊 BF16（无低精度算力加成） | 显存受限的边缘/单机部署、中小并发在线服务、Ampere GPU |
| **W8A8-INT8** | `Per-Token / Per-Channel` + SmoothQuant | $$\sim 1.9\times$$ | 良好（2× 带宽） | 良好（Ampere INT8 Tensor Core） | A100/L40 等无原生 FP8 硬件的高并发服务 |
| **W8A8-FP8** | `Block 128×128` / `MXFP8`（细粒度替代 SmoothQuant） | $$\sim 1.95\times$$ | 良好（2× 带宽） | 极佳（Hopper/Blackwell 2× 算力） | 当前 Hopper 集群最通用、精度最稳健的生产主力 |
| **W4A8** | `MXFP4` 专家 + `MXFP8` 激活 | $$\sim 3.5\times$$（MoE 主体） | 极佳（大幅压缩超多专家权重体积） | 极佳（激活保持 8-bit 稳住精度） | 超大规模 MoE 模型（如 DeepSeek-V4.1-Flash 的路由专家层） |
| **W4A4** | `NVFP4 / MXFP4` + Hadamard 旋转 / QAT | $$\sim 3.5\times$$ | 极佳 | 极致（Blackwell 4× FP4 算力） | Blackwell（B200/GB200）高吞吐服务与大规模 RL Rollout |

表中 4-bit 与 8-bit 的实际显存压缩比约为 $$3.5\times$$ 和 $$1.9\times$$（略低于理论上的 $$4\times$$ 与 $$2\times$$），差额来自三项固定开销：块/组缩放因子元数据（如每元素 $$0.25 \sim 0.5\ \text{bit}$$）、下文保留高精度的敏感模块权重，以及硬件访存对齐填充。对于 MoE 模型，**W4A8（专家权重 FP4 + 激活与稠密层 FP8）**往往呈现极高的工程性价比：MoE 模型 $$90\%$$ 以上的静态参数量集中在路由专家（如 DeepSeek-V4.1-Flash 每层 384 个路由专家），将其压至 MXFP4/NVFP4 即可大幅减少部署所需卡数并提速 Decode；同时保留 8-bit 激活避免了 4-bit 激活在极端长思维链下的精度抖动。

### 2. 敏感模块保护（Ignored Layers）

无论主干采用 FP8 还是 FP4，以下模块的参数占比极小（通常不足全网 $$1\% \sim 3\%$$），但对输出质量高度敏感，在生产配置中应通过忽略列表保留 `BF16` 或 `FP32`：

- **词表嵌入与输出头（`embed_tokens`、`lm_head`）**：`lm_head` 直接决定 Top-K 采样概率排序，微小 logit 噪声即可能翻转采样结果。
- **MoE 路由门控（`router` / `gate`）**：路由器将隐藏状态映射到离散专家索引；若门控分数因量化发生排序翻转，整个 Token 会被送往完全不同的专家子网络，引发不可逆的离散跳变。
- **注意力局部轻量投影与压缩器**：例如 MLA 的压缩/升维小矩阵、稀疏索引器的轻量 `wk`/`wq` 投影以及所有 RMSNorm/LayerNorm 权重。
- **首尾关键层或特定敏感层**：在极低比特（W4A4）PTQ 场景下，首层与末层线性投影也常视评测结果保持 FP8/BF16。

### 3. KV Cache 低比特量化与不对称敏感度

在长上下文（$$32\mathrm{k} \sim 128\mathrm{k}+$$）与高并发批处理下，KV Cache 取代模型权重成为第一大显存与带宽开销（详见[KV Cache 内部机制篇]({% link _llm/vllm_v1_kv_cache_internals.md %})）。将 KV Cache 从 BF16 压缩至 FP8 甚至 FP4，能直接把并发容量翻倍至四倍，但工程落地需处理好两个特性：

1. **Key 与 Value 的不对称分布**：
   - **Key（$$K$$）**在施加 RoPE 旋转位置编码后，不同维度仍存在显著的通道级幅值差异（尤其在低频旋转维度上常出现稳定离群通道），因此 Key 对粗粒度 Per-Tensor 量化更敏感，更受益于沿 head 维度的细粒度分组或 Per-Token-Head 动态缩放。
   - **Value（$$V$$）**的通道分布更平滑，但不同 Token（如 BOS 起始符和承担高注意力权重的 Attention Sink 锚点位置）之间的幅值跨度较大，因此沿 Token 维度缩放更为有效。
2. **静态缩放与在线动态缩放权衡**：
   - **静态 Per-Tensor FP8（`fp8_e4m3`）**：每层仅维护一对标量 `k_scale` / `v_scale`（由离线校准或默认 `1.0` 提供），KV 写入与读取零元数据膨胀，兼容最广泛的 FlashAttention/FlashInfer 内核；但在长上下文或分布偏移输入下存在截断风险。
   - **在线 Per-Token-Head / Block 动态量化**：在将新 Token 写入 Paged KV Cache 的融合核中实时计算当前 `(token, head)` 或微块的 `amax` 与缩放因子，并与量化后的数据紧凑打包存放在同一物理槽位内，精度几乎无损，仅引入数个百分点（约 $$3\% \sim 12\%$$）的元数据字节开销。

### 4. 案例剖析：DeepSeek-V4.1-Flash 的混合低比特 KV 与权重体系

作为全书对照模型，**DeepSeek-V4.1-Flash** 展示了模型架构（CSA2 压缩潜在向量 + 局部滑窗 + 稀疏索引）与低比特存储协同设计的两种典型工程口径——**技术报告的极致打包设计**与 **vLLM V1 在 SM100 上的生产物理布局**（与[启动篇第三章]({% link _llm/vllm_v1_startup.md %}#startup-flash-four-groups)数值严格一致）：

1. **技术报告中的分层混合精度缓存设计**：
   - **主全局 Latent KV（512 维）**：RoPE 之后执行 FP4 `E2M1` 量化，每 **16** 个通道配备 1 个 FP8 `E4M3` 缩放因子（无需二级全局缩放），理想打包载荷为 $$4 + 8/16 = 4.5\ \text{bit/通道}$$，单条 512 维全局状态仅占 $$288\ \text{B}$$（对比标准 40 层 64 头 FP16 MHA 在 $$128\mathrm{k}$$ 上下文下需约 $$171.8\ \text{GB}$$，压缩比达两个数量级）。
   - **局部滑窗 KV（SWA，窗口 $$w=128$$）**：因近邻上下文直接决定局部语法与精确指代，且窗口填满后显存恒定（不随序列长度 $$T$$ 增长），保留 **FP8（`E4M3`）** 精度以守住近邻保真度。
   - **稀疏索引 Q / K（128 维）**：按每 **32** 个通道分组采用 FP4 量化，理想载荷为 $$4.25\ \text{bit/通道}$$，专为加速大规模 Top-K 候选块打分服务。

2. **vLLM V1 生产路径（SM100 FlashMLA MXFP8 packed 场景）的物理字节落地**：
   在真实 GPU 显存中，除了理想比特数，还必须兼顾 Tensor Core 访存对齐与内核支持的打包格式。如[启动篇]({% link _llm/vllm_v1_startup.md %})所核对，vLLM V1 在 SM100 上启用 `fp8_ds_mla` packed 路径时：
   - **主压缩 KV 与 SWA 缓存**：每条 512 维状态以 `uint8` 紧凑打包为 **`528 B`**（`512 B` E4M3 数据 + `16 B` 分组 scale，对应每 32 维一个 1 字节 scale，页对齐 `512 B`）；
   - **Indexer K 缓存**：默认 FP8 路径下每条 128 维状态占 **`132 B`**（`128 B` 数据 + `4 B` scale）；切换至 MXFP4 路径时进一步压缩至 **`68 B`**（`64 B` 打包 FP4 数据 + `4 B` scale）；
   - **主干权重分层**：线性层走 `32×32` 块 `UE8M0` 缩放的静态 MXFP8 权重 + 动态 MXFP8 激活，MoE 路由专家走 MXFP4（或 NVFP4）权重 + 动态 MXFP8 激活，压缩器与 Indexer `wk` 等敏感小层保持高精度。

可以看到，“理想比特宽度”代表信息论下限，而生产推理引擎里的真实占用永远是 **数据位宽 + 缩放元数据 + 硬件对齐填充** 三者之和。

---

## 四、推理引擎落地：vLLM V1 量化架构与执行开销

算法和数值格式最终必须落到推理引擎的模块树、权重加载管线与 CUDA 内核上。本节基于全书统一的 vLLM 提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)，拆解其量化抽象如何做到“模型定义与量化后端正交解耦”，并剖析在线量化/反量化的真实执行成本。

### 1. `QuantizationConfig` 与 `QuantizeMethodBase` 三阶段契约

在 vLLM V1 中，模型代码（如 `LinearBase`、`RoutedExperts`、`Attention`）将具体低精度算子统一委托给配置对象 `QuantizationConfig`（`vllm/model_executor/layers/quantization/base_config.py`），实现模型结构与量化后端解耦。整个量化体系围绕两个核心抽象展开：

1. **策略工厂 `QuantizationConfig`**：
   - 在启动期通过 `override_quantization_method()` 与 `from_config()` 从 checkpoint 的 `quantization_config` 解析并实例化具体配置（例如 `Fp8Config`、`Mxfp4Config`、`ModelOptNvFp4Config`、`DeepseekV4FP8Config`）。
   - 在构建 `nn.Module` 模块树时，每一层调用 `quant_config.get_quant_method(layer, prefix)`，按**子模块基类**与**层名前缀**动态返回对应的 `QuantizeMethodBase` 实例；命中 `ignored_layers` 的敏感层则回落到 `UnquantizedLinearMethod` / `UnquantizedFusedMoEMethod`。

2. **执行方法 `QuantizeMethodBase` 的三阶段生命周期**：
   - **`create_weights(layer, ...)`**：在模型初始化期为该层注册符合量化布局的参数张量（例如 FP8 权重、块级 `weight_scale`、可选静态 `input_scale`；或 `BaseKVCacheMethod` 注册的 `q_scale`/`k_scale`/`v_scale` 哨兵参数，默认初始化为 `-1.0`）。若启用在线量化（`uses_meta_device = True`），可先在 meta 设备占位以降低加载峰值显存。
   - **`process_weights_after_loading(layer)`**：在 checkpoint 权重全部载入后执行一次性的**离线重整**——这是将“存储友好布局”转化为“内核计算友好布局”的关键步骤：
     - 权重转置与内存排布重排（如 Marlin INT4/FP8 重打包、CUTLASS / DeepGEMM 对齐格式）；
     - 融合模块多尺度统一：像 `QKVParallelLinear` 或 `MergedColumnParallelLinear` 在 checkpoint 中可能带有多个逻辑分片的独立 `weight_scale` / `input_scale`，若后端 `torch._scaled_mm` 要求单个 Per-Tensor scale，`Fp8LinearMethod.process_weights_after_loading()` 会调用 `process_fp8_weight_tensor_strategy()` 将各逻辑分片重量化合并为单一 scale（静态 `input_scale` 取最大值 `input_scale.max()`）；
     - KV Cache 缩放后处理：`BaseKVCacheMethod.process_weights_after_loading()` 判断当前 `kv_cache_dtype` 是否需要量化及是否采用 Per-Token-Head 动态缩放；对静态量化路径从 checkpoint 读取有效正数 `k_scale`/`v_scale`（若平台为 `fp8_fnuz` 则乘以 2），无校准值时回退至 `1.0`。
   - **`apply(layer, x, ...)`**：推理前向热路径，负责调用具体内核后端（CUTLASS、Marlin、DeepGEMM、Triton 或 FlashInfer）完成激活量化与低精度矩阵乘。

```d2
direction: down

vllm_cfg: "VllmConfig.quant_config\n(如 DeepseekV4FP8Config / Fp8Config / ModelOptNvFp4Config)" {
  class: endpoint
}

dispatch: "模块树构造：quant_config.get_quant_method(layer, prefix)" {
  class: rank
}

vllm_cfg -> dispatch

linear: "LinearBase\n(QKV / O / GateUp / Down)" {
  class: stage
}
moe: "RoutedExperts\n(MoE 路由专家组)" {
  class: stage
}
attn: "Attention / MLA\n(KV Cache 读写层)" {
  class: stage
}
skip: "Ignored / 敏感层\n(lm_head / router / compressor)" {
  class: group
}

dispatch -> linear: "块量化 / MXFP8" {class: edge-label}
dispatch -> moe: "expert_dtype 路由" {class: edge-label}
dispatch -> attn: "KV 缩放契约" {class: edge-label}
dispatch -> skip: "命中 ignored_layers" {class: edge-label}

m_linear: "ModelOptLinearMethod / Fp8LinearMethod\n(Static MXFP8/FP8 W + Dynamic Act)" {
  class: rank
}
m_moe: "Mxfp4MoEMethod / ModelOptNvFp4FusedMoE\n(MXFP4/NVFP4 W + Dynamic MXFP8/FP4 Act)" {
  class: rank
}
m_kv: "Fp8KVCacheMethod / BaseKVCacheMethod\n(k_scale / v_scale 与动态每头缩放)" {
  class: rank
}
m_unq: "UnquantizedLinearMethod\n(保持 BF16/FP32 原精度)" {
  class: group
}

linear -> m_linear
moe -> m_moe
attn -> m_kv
skip -> m_unq

lifecycle: "统一生命周期：create_weights() → 权重加载 → process_weights_after_loading() → apply()" {
  class: endpoint
}

m_linear -> lifecycle
m_moe -> lifecycle
m_kv -> lifecycle
m_unq -> lifecycle
```

以 `DeepseekV4FP8Config`（`vllm/models/deepseek_v41/quant_config.py`）为例，同一份 `QuantizationConfig` 在一次加载中完成了三路异构分派：
- 检测到 `weight_block_size == [32, 32]` 且 `is_scale_e8m0`（对应 `expert_dtype == "fp4"`）时，普通 `LinearBase` 分派至 `ModelOptLinearMethod`（静态 MXFP8 权重 + 动态 MXFP8 激活）；
- `RoutedExperts` 按 `moe_quant_algo` 与忽略模式分别路由至 `ModelOptNvFp4FusedMoE`（NVFP4，16 通道组缩放）或 `Mxfp4MoEMethod`（MXFP4 权重 + 动态 MXFP8 激活）；当 checkpoint 为 `expert_dtype == "fp8"` 时，则回落到基类 `Fp8Config` 的 `Fp8MoEMethod`（`float32` 块级 scale）；
- 位于忽略列表的敏感层自动回退为 `UnquantizedLinearMethod` / `UnquantizedFusedMoEMethod`。

### 2. 在线动态量化与反量化的执行开销剖析

在线推理路径中，**激活的动态量化**与 **W4A16 的权重反量化**都会引入额外指令和显存流量，在中小 Batch 下若缺乏融合优化，这部分开销可能抵消过半的低精度收益。

```mermaid
flowchart LR
    subgraph UNFUSED["未融合路径（额外 2 次 HBM 读写 + 多 1 次 Launch）"]
        A1["Residual Add + RMSNorm<br/>写回 BF16 到 HBM"] --> A2["独立 Dynamic Quant Kernel<br/>读 BF16 → 归约 amax → 写 FP8/FP4 + Scale"]
        A2 --> A3["低精度 GEMM<br/>读 FP8/FP4 + Weight"]
    end

    subgraph FUSED["融合路径（零中间 HBM 往返）"]
        B1["Fused Add + RMSNorm + Dynamic Quant<br/>SRAM/寄存器内直接求 amax 并输出 FP8/FP4 + Scale"] --> B2["低精度 GEMM<br/>读 FP8/FP4 + Weight"]
    end
```

工程上必须关注三类关键开销：

1. **动态激活量化的归约与 HBM 往返成本**：
   - 静态激活量化只需逐元素乘以预存常量 `1 / input_scale` 并转型，无需全局归约；而动态量化（Per-Token、Block `1×128` 或 Microscaling `1×16`/`1×32`）必须先沿归约维度扫描求 `amax`，再除以新算出的 `scale` 完成量化。
   - 若把动态量化写成独立 Kernel，会凭空增加一次 `BF16` 全张量 HBM 读与一次 `FP8/FP4` 写，外加一次 GPU Kernel Launch（在小 Batch Decode 场景尤为致命）。
   - **解法**：将动态量化与上游访存密集算子合并为单一融合核（如 `Fused Residual Add + RMSNorm + Dynamic FP8/MXFP8/NVFP4 Quant` 或 `Fused SwiGLU + Dynamic Quant`）。由于 `RMSNorm` 本身就要在线程块内完成整行归约，`amax` 计算与量化写回几乎可以免费搭车，中间 `BF16` 张量彻底不落 HBM，具体编译融合机制见[推理图编译、CUDA Graph 与内核融合]({% link _llm/llm_graph_compile_and_fusion.md %})。

2. **W4A16 权重反量化的指令瓶颈与 Marlin 思路**：
   - 在 W4A16 路径下，压缩权重以 `uint32` 打包形式（每 32 位装 8 个 INT4）从 HBM 读入寄存器，进入 Tensor Core 之前必须在 CUDA Core/寄存器中解包为 FP16/BF16。
   - 朴素逐位移位与类型转换会迅速撞上整数/位运算指令吞吐墙；高性能内核（如 **Marlin**、**Machete**）在 `process_weights_after_loading()` 阶段预先按 Tensor Core MMA 寄存器片段排布重排比特顺序，运行期利用 `LOP3`（三元位逻辑指令）和 `PRMT`（字节重排）以极少指令将 `INT4` 直接拼装为合法 `FP16` 浮点位模式，并通过双缓冲异步拷贝（`cp.async`）将反量化指令完全隐藏在 Tensor Core 矩阵乘与 HBM 加载流水线之后。

3. **W4A16 vs W8A8/W4A4 的批大小收益拐点**：
   - 在极小 Batch（例如 $$B \le 16 \sim 32$$）下，Decode 处于深度访存受限区，W4A16 凭借最低的权重字节搬运量常常跑赢 W8A8；
   - 随着 Batch 增大（通常跨过 $$B \approx 64 \sim 128$$，具体取决于模型隐藏维度与硬件代际），W4A16 触及 BF16 Tensor Core 算力天花板或反量化指令瓶颈，而原生 W8A8-FP8 与 Blackwell NVFP4 开始凭借 2×–4× Tensor Core 算力拉开显著差距。生产选型必须结合真实并发分布而非单一 Batch=1 延迟做决策。

4. **量化与分布式并行（TP / EP）的协同约束**：
   - **切分粒度对齐**：采用组量化（如 `group_size=128`）或块量化（`128×128`、`32×32`、`16`）时，张量并行（TP）切分到单卡的局部矩阵维度必须整除对应分组/块大小，且 `weight_scale` 随权重按同一分片维度同步切分（衔接[单引擎分布式篇]({% link _llm/vllm_v1_distributed_single_engine.md %})）。
   - **低精度通信减半**：在大规模 MoE 的 Wide-EP 中（衔接[大规模 MoE 分布式篇]({% link _llm/vllm_v1_distributed_moe.md %})），Dispatch 阶段可先将 Token 激活量化为 FP8/MXFP8 再执行跨卡 All-to-All 发送，使通信载荷直接减半；Combine 阶段汇总多专家加权输出时则通常保持 BF16/FP32 精度以防止跨专家累加误差放大。

### 3. 量化精度评估与退化排查清单

量化上线前最常见的工程失误，是**仅看短文本困惑度（PPL）就放行模型**。经验表明，很多在 WikiText-2 PPL 上仅上升 $$0.02$$ 的激进量化方案，会在长思维链推理、多步工具调用或超长上下文检索中出现明显退化。建议按以下三层建立回归验收与排障闭环：

1. **分布漂移快速体检（秒级/分钟级）**：在固定校准集上对比 BF16 基线与量化模型的逐 token Logits 的 **KL 散度**与 **Top-1 / Top-5 吻合率**。相比最终抽样结果，KL 散度对细微数值退化极度敏感，能快速定位是哪一层、哪一个算子或 `scale` 转换出了错（例如平台 `fnuz` 2 倍缩放漏乘、融合权重 scale 广播维度错位）。
2. **高敏感业务基准（分钟级/小时级）**：重点覆盖对单 token 翻转零容忍的任务——数学/代码多步推理（GSM8K / MATH / LiveCodeBench）、长上下文大海捞针（NIAH / RULER，专门暴露 KV Cache 量化截断）以及结构化 JSON / Tool Calling 准确率。
3. **异常排查定位顺序**：遇到精度骤降时，按“**敏感层排除检查**（`lm_head` / Router Gate / 压缩器是否被误量化）→ **KV Cache 单独退回 BF16 对照**（隔离权重激活误差与 KV 缓存误差）→ **激活切换为动态量化或缩小块粒度**（排查离线静态 `input_scale` 失配与离群值截断）→ **启用确定性/逐层反量化对照**（如 vLLM `VLLM_BATCH_INVARIANT` 路径核对自定义融合核是否引入数值 bug）”四步二分定位。

---

## 五、总结与后续衔接

低精度量化是横跨**硬件微架构、数值分析与推理引擎工程**的系统性权衡：

1. **格式与硬件对齐**：从 `BF16` 到 `FP8 (E4M3)` 再到微缩放 `MXFP4` / `NVFP4`，演进的核心是以极低的块级缩放元数据换取指数动态范围，从而同时兑现 HBM 带宽压缩与 Tensor Core 原生算力翻倍。
2. **误差控制兼顾舍入精度与离群值**：对称与细粒度分块是硬件友好的基石；面对低比特固有舍入误差与系统性激活离群值，通道缩放（SmoothQuant/AWQ）、二阶补偿（GPTQ）、正交旋转（QuaRot/SpinQuant）与原生块量化训练构成了互补工具箱。
3. **引擎落地决胜于细节**：在 vLLM V1 中，`QuantizationConfig` 与 `QuantizeMethodBase` 将存储加载、离线重排与热路径算子解耦；而线上真实吞吐是否达标，取决于动态量化融合、敏感层保护、对齐打包以及面向目标并发区间的精度组合选型。

本章确立了数值格式与量化策略的边界。后续[LLM 推理核心 GPU 算子原理与优化]({% link _llm/llm_gpu_kernels.md %})下潜至 GPU 算子内部，拆解低精度数据如何在 FlashAttention、PagedAttention、MLA 与 Fused MoE 内核中通过 SRAM 分块与寄存器排布跑满 Tensor Core；[推理图编译、CUDA Graph 与内核融合]({% link _llm/llm_graph_compile_and_fusion.md %})进一步展开动态量化与上游算子的图编译融合及 Piecewise CUDA Graph 执行；[性能分析方法论篇]({% link _llm/nvidia_gpu_inference_profiling.md %})则会通过 Roofline 与 `nsys`/`ncu` 实证方法度量低精度方案的真实端到端收益。

---

## 参考资料与版本边界

- **vLLM 源码基线**：[`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)，重点核对文件：
  - `vllm/model_executor/layers/quantization/base_config.py`（`QuantizeMethodBase`、`QuantizationConfig`）
  - `vllm/model_executor/layers/quantization/fp8.py`（`Fp8Config`、`Fp8LinearMethod`、`Fp8MoEMethod`、`Fp8KVCacheMethod`）
  - `vllm/model_executor/layers/quantization/mxfp4.py` 与 `modelopt.py`（`Mxfp4MoEMethod`、`ModelOptNvFp4Config`、`ModelOptLinearMethod`）
  - `vllm/model_executor/layers/quantization/kv_cache.py`（`KVCacheScaleParameter`、`BaseKVCacheMethod`）
  - `vllm/models/deepseek_v41/quant_config.py`（`DeepseekV4FP8Config` 混合量化分派）
- **标准与硬件规范**：
  - OCP Microscaling Formats (MX) Specification v1.0（MXFP8 / MXFP4 / UE8M0 定义）
  - NVIDIA Hopper / Blackwell Tensor Core Architecture Whitepaper（FP8 `wgmma` 与 NVFP4 两级缩放规范）
- **代表性量化算法文献**：
  - Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*
  - Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*
  - Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*
  - Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*; Liu et al., *SpinQuant*
  - DeepSeek-AI, *DeepSeek-V3 Technical Report*（`1×128` / `128×128` FP8 块量化与 Hopper 累加精度分析）与 *DeepSeek-V4.1 Technical Report*（CSA2 低比特 KV 与混合精度设计）
