---
layout: post
title: 推理图编译、CUDA Graph 与内核融合
tags: llm gpu torch-compile cudagraph triton fusion vllm
date: 2026-12-08
featured: false
invisible: true
---

* TOC
{:toc}

[LLM 推理核心 GPU 算子原理与优化]({% link _llm/llm_gpu_kernels.md %})深入单算子内部，展示了 GEMM、FlashAttention、MLA 与 Fused MoE 借片上分块与异步流水逼近硬件算力或显存带宽极限的机理。然而，将数十个顶级单算子拼接成完整的 40–80 层大模型并在 PyTorch Eager 模式下执行时，端到端 Decode 吞吐往往仍远低于算子耗时之和。问题出在**算子之外的执行框架层**：每层重算子之间夹杂着十余个轻量访存算子（残差加、RMSNorm、RoPE、动态量化、SwiGLU、张量视图重排），在中小批量 Decode 场景下，单步推理需要从 CPU 发射数千个微秒级 Kernel，导致 **Host 端发射开销压过 GPU 实际计算时间**，并在各小算子间反复读写 HBM 浪费带宽。

解决这一系统瓶颈需要把优化视角从“单个 Kernel”抬升到**“整图执行与编译编排”**。本章承接[启动与模型抽象篇]({% link _llm/vllm_v1_startup.md %})的图捕获预热、[模型执行器篇]({% link _llm/vllm_v1_worker_model_runner.md %})的运行时图派发与[低精度量化篇]({% link _llm/low_precision_quantization.md %})的动态量化开销问题，沿**“CPU Launch 瓶颈与静态 CUDA Graph 冲突 → vLLM V1 分段/全量/可中断图体系 → TorchDynamo/Inductor 一次追踪与自定义算子契约 → 内核融合与 PostGrad Pass 流水线 → DeepSeek-V4.1-Flash 的 mHC/Engram/CED 软硬协同 → 编译缓存、冷启动与显存权衡”**展开系统剖析。

---

## 一、CPU Launch 开销与静态 CUDA Graph 的工程边界

在[性能分析方法论篇]({% link _llm/nvidia_gpu_inference_profiling.md %})的 `nsys` 时间线诊断中，中小批量 Decode 常呈现一类特征鲜明的现象：GPU 算子条块细碎且彼此之间存在大量空白缝隙，而同一时刻 CPU 线程满载忙碌。本节定量拆解这一现象的成因，并确立静态 CUDA Graph 在在线推理中的适用边界。

### 1. Decode 阶段的 Host 发射瓶颈与双重治理路径

在 PyTorch Eager 模式下，每执行一次算子调用都需要走完完整的 Host 链路：**Python 解释器帧与模块派发 → C++ ATen Dispatcher 键值查表 → 形状与步幅检查 → 显存分配器查询 → CUDA Runtime `cudaLaunchKernel` 写入驱动命令缓冲**。即便单个算子在 CPU 侧平均仅耗费 $$5 \sim 15\ \mu\text{s}$$，对一个 40–80 层、每层包含 15–25 个独立 Kernel 的现代 MoE/注意力模型而言，单步生成 1 个 Token 的纯 CPU 发射成本就高达：

$$
T_{\text{launch}} \approx (40 \sim 80) \times 20 \times 10\ \mu\text{s} = 8 \sim 16\ \text{ms}.
$$

与此同时，在 Hopper H100 或 Blackwell B200 上配合 FP8/FP4 量化执行低并发 Decode，GPU 侧完成整层计算的实际耗时往往只有数十微秒，单个细碎小核（如逐元素激活或动态缩放）更是短至 $$2 \sim 5\ \mu\text{s}$$。当平均单核 GPU 执行时间 $$T_{\text{gpu_op}}$$ 低于 Host 发射间隔 $$T_{\text{cpu_op}}$$ 时，GPU 命令队列持续抽干，整个推理步退化为 **CPU Launch-bound**。

治理这一瓶颈依赖两条正交且互补的技术路径：

| 治理路径 | 核心作用机理 | 削减目标 | 典型适用范围 |
| --- | --- | --- | --- |
| **内核融合（Kernel Fusion）** | 将相邻多个访存密集型小算子合并为单个 Kernel（经由 Inductor 生成 Triton 核或图模式匹配替换手写融合核） | 同时削减 **Kernel 发射总数 $$K$$** 与 **中间激活 HBM 往返流量** | 全阶段（Prefill 与 Decode 均受益），尤其是 Residual/Norm/RoPE/Quant/SwiGLU 等轻量算子链 |
| **CUDA Graph（图捕获与重放）** | 提前录制整段算子 DAG 与固定设备参数，运行时仅用单次 `cudaGraphLaunch`（约 $$5 \sim 10\ \mu\text{s}$$）交由 GPU 硬件命令处理器连续派发 | 将 $$K$$ 次 CPU Launch 与 Python 派发成本**压缩为常量 $$O(1)$$** | 中小批量 Decode 与可分桶的混合批次；重放本身几乎消除内核间气泡，但不减少单个内核的 HBM 读写量 |

将二者叠加——先用图编译与融合 Pass 把每层 Kernel 数压缩一半并消除冗余 HBM 读写，再用 CUDA Graph 把剩余算子打包为单次硬件提交——是现代推理引擎把 Decode TPOT 压至毫秒级的核心手段。

### 2. CUDA Graph 的捕获、重放与显存池复用机理

CUDA Graph 的生命周期分为三个阶段：

1. **流捕获（Stream Capture）**：在隔离的非默认 CUDA Stream 上开启捕获（`cudaStreamBeginCapture`），运行一次完整的模型前向。期间所有 GPU 算子并不会真正执行，CUDA 驱动把每个内核函数指针、Grid/Block 维度、标量参数以及输入输出张量的**固定设备虚拟地址（`data_ptr`）**记录为有向无环图（DAG）节点。
2. **实例化（Instantiation）**：调用 `cudaGraphInstantiate` 将逻辑 DAG 编译为面向硬件命令处理器（GSP / Front-End）的可执行图对象（`cudaGraphExec_t`），完成节点拓扑校验与底层命令缓冲预装填。
3. **重放（Replay）**：运行时将新的批量数据拷入（或原地更新至）捕获期绑定的静态输入缓冲区，调用一次 `cudaGraphLaunch` 即可触发整张图连续执行，中途彻底绕过 Python 解释器与逐核驱动调用。

大规模模型通常需要为数十个不同批量尺寸捕获独立图实例。如果每个图各自独占一份临时激活显存，数十张图将迅速耗尽本应留给 KV Cache 的显存。PyTorch 与 vLLM 通过**全局共享图显存池（Global Graph Pool，`current_platform.get_global_graph_pool()`）**化解这一矛盾：所有 CUDA Graph 在捕获时传入同一个 `pool` 句柄，且**严格按批量尺寸从大到小依次捕获**。最大批量图向缓存分配器申请并锁定峰值临时激活块后，后续捕获的小批量图只要生命周期互不重叠，就能直接复用同一块物理显存地址区间，将额外显存开销压到最低。

### 3. 静态 CUDA Graph 与连续批处理动态性的四类冲突

静态图要求“拓扑固定、参数地址固定、网格维度固定、无 Host 介入”，而在线 LLM 推理引擎（如 vLLM V1 连续批处理）天然充满动态性。二者在四个维度上产生直接冲突：

1. **动态批量与变长张量形状**：每一步调度器打包的 Token 总数 $$T$$、请求数 $$B$$ 以及各请求历史 KV 长度都在实时变化，静态图无法直接适配任意形状。
2. **动态 Attention 元数据与主机控制流**：Chunked Prefill 混合批次与部分 Attention 后端（例如需在 CPU 侧计算分片数、选择不同内核分支或依赖动态步长的实现）在每次前向时都会改变发射的内核或网格配置，无法原样固化进静态图。
3. **捕获期禁用同步、动态分配与引用泄漏**：捕获期间严禁调用 `cudaStreamSynchronize`、`.item()` 主机回读或触发 `cudaMalloc`；此外，图捕获阶段若让 Python 对象强引用了某个临时输出张量，缓存分配器就会永久锁住对应内存池块（因此 vLLM 的 `CUDAGraphWrapper` 统一使用 `weak_ref_tensors` 弱引用输出，避免图池显存泄漏）。
4. **跨设备异步副作用**：现代服务常在层间嵌入 Host 参与的异步动作——如 PD 分离的 KVConnector 层级传输钩子、权重 CPU Offload 预取，以及 DeepSeek-V4.1-Flash 的 CPU 端 Engram 查表预取与 CED 批裁剪——这些依赖 Host 线程调度或运行时条件分支的操作一旦落入静态捕获流，轻则语义失效、重则导致流死锁。

---

## 二、vLLM V1 图切分体系：Piecewise、Full 与 Breakable CUDA Graph

为了在不牺牲连续批处理动态性的前提下最大化图重放覆盖率，vLLM V1（锁定基线 `0c81a0371`）构建了一套涵盖**模式协商、三种图切分机制、分桶填充与跨 DP 同步**的完整 CUDA Graph 体系。

### 1. 模式谱系与自动降级协商（`CUDAGraphMode`）

vLLM 在 `vllm/config/compilation.py` 中定义了三类运行时具体模式与两类复合模式：

| `CUDAGraphMode` 枚举值 | 运行时解码 / 混合批次行为 | 典型适用场景与前置条件 |
| --- | --- | --- |
| **`NONE`** | 全程 Eager（或仅 `torch.compile` 无图） | 调试、极少数完全不支持图捕获的通信/算子组合（如 `dp > 1` 搭配 `deepep_high_throughput`） |
| **`PIECEWISE`** | 所有批次均按切分算子分段重放 CUDA Graph，动态 Attention 在段间 Eager 执行 | 优化级别 `O1` 默认值；支持任意变长 Chunked Prefill 混合批次，兼容几乎全部 Attention 后端 |
| **`FULL`** | 整张模型前向（含 Attention）作为单一完整图重放 | 要求后端申报 `AttentionCGSupport.ALWAYS`（如 FA-3 / FA-4 / FlashMLA）且无不兼容动态分支 |
| **`FULL_DECODE_ONLY`** | 复合模式 `(FULL, NONE)`：纯均匀 Decode 走 `FULL`，混合/Prefill 退回 Eager | 兼容 `UNIFORM_SINGLE_TOKEN_DECODE` 或 `UNIFORM_BATCH` 后端，降低分段图捕获显存与启动时间 |
| **`FULL_AND_PIECEWISE`** | 复合模式 `(FULL, PIECEWISE)`：**均匀 Decode 走整图 `FULL`，Chunked Prefill 混合批次自动切至分段 `PIECEWISE`** | **vLLM V1 `O2`/`O3` 生产默认模式**；同时吃满 Decode 零气泡极限延迟与混合批次的高吞吐加速 |

引擎启动时，`CompilationConfig.resolve_cudagraph_mode_and_sizes()` 会自动询问已选定的 Attention 后端所声明的能力等级 `AttentionCGSupport`（`ALWAYS` / `UNIFORM_BATCH` / `UNIFORM_SINGLE_TOKEN_DECODE` / `NEVER`）、投机解码的均匀验证长度 `uniform_decode_query_len` 以及 Mamba 状态块约束，在硬件或算子不满足 `FULL` 条件时自动平滑降级为 `FULL_AND_PIECEWISE`、`PIECEWISE` 或 `NONE`。

`FULL` 与 `PIECEWISE` 共享同一套嵌套包装路径：`CUDAGraphWrapper` 在运行时检查 `get_forward_context().cudagraph_runtime_mode`，若当前批次命中外层 `FULL` 图，内层所有 `PIECEWISE` 包装器自动透明直通，由最外层整图一次性捕获或重放全部子图。

### 2. 三种图切分机制的演进与对照

围绕“把动态/不可捕获算子从静态 CUDA Graph 中剥离出来”，vLLM V1 演化出三条递进的工程路线：

```d2
direction: right
grid-columns: 3

fx: "路线 1：Dynamo FX 级静态切分\n(默认，split_graph)" {
  class: group
  direction: down
  f1: "Dynamo 追踪整图 FX IR" {class: endpoint}
  f2: "按 splitting_ops 静态切分\n拆出 N+1 个子模块" {class: stage}
  f3: "非切分子图：PiecewiseBackend\n+ CUDAGraphWrapper(PIECEWISE)" {class: rank}
  f4: "切分子图 (Attention 等)\n段间 Eager 运行" {class: stage}
  f5: "codegen.py 生成纯 Python 拼接函数\n+ 活跃度 del 释放中间张量" {class: endpoint}
  f1 -> f2 -> f3 -> f4 -> f5
}

ind: "路线 2：Inductor 分区切分\n(use_inductor_graph_partition=True)" {
  class: group
  direction: down
  i1: "保留完整 FX 图不做前置拆解" {class: endpoint}
  i2: "全图跑完 PostGrad 融合 Pass\n(支持跨 Attention 边界融合)" {class: rank}
  i3: "Inductor Codegen 期按规则分区\ncustom_should_partition_ops" {class: stage}
  i4: "自动为各分区注入\npartition wrapper 包装图捕获" {class: stage}
  i5: "单次统一编译产物执行" {class: endpoint}
  i1 -> i2 -> i3 -> i4 -> i5
}

brk: "路线 3：运行时可中断图捕获\n(VLLM_USE_BREAKABLE_CUDAGRAPH=1)" {
  class: group
  direction: down
  b1: "BreakableCUDAGraphCapture\n在单捕获上下文中启动全前向" {class: endpoint}
  b2: "常规算子直接录进当前图段" {class: rank}
  b3: "命中 @eager_break_during_capture\n结束当前图段 → Eager 运行该算子" {class: stage}
  b4: "开启下一段 CUDA Graph 捕获\n追加至 segments 执行列表" {class: rank}
  b5: "重放期顺序遍历 segments()\n天然支持运行时分支与异步预取" {class: endpoint}
  b1 -> b2 -> b3 -> b4 -> b5
}
```

1. **Dynamo FX 级静态切分（`use_inductor_graph_partition=False`，默认）**
   在 `VllmBackend` 收到完整 FX 图后，`split_graph()` 首先将 `x.size()` 拆解为逐维 `aten.sym_size.int` 标量节点（防止 `torch.Size` 跨越子模块边界），随后在 `splitting_ops` 处把计算图切成若干子模块（`SplitItem`）。在 vLLM V1 中，`set_splitting_ops_for_v1()` 将默认切分点设为各类动态注意力与状态空间算子，包括 `vllm::unified_attention_with_output`、`vllm::unified_mla_attention_with_output`、`vllm::deepseek_v4_attention`、`vllm::sparse_attn_indexer` 以及 Mamba/GDN 算子；而 **`vllm::moe_forward` 并不在切分列表内**，保留在可捕获的静态子图中以享受完整图重放加速。此外，`_merge_empty_only_subgraphs` 会把仅含空张量分配的碎片分区并回前驱子图，避免浪费空图对象。最后，`vllm/compilation/codegen.py` 将外层拼接图编译为纯 Python 函数并插入基于活跃度分析的 `del` 语句，彻底省去 `fx.GraphModule` 调度开销并尽早归还中间显存。
2. **Inductor Codegen 级分区（`use_inductor_graph_partition=True`）**
   FX 级静态切分存在一项固有局限：一旦计算图在 `unified_attention_with_output` 处被提前切开，跨越注意力边界的融合 Pass（如将输出量化融合进注意力写回的 `AttnQuantFusionPass`）便无法同时看到两侧节点。启用 Inductor 分区（需 PyTorch >= 2.9）后，整张 FX 图保持完整通过全部融合 Pass，直到 Inductor 代码生成阶段才依据 `custom_should_partition_ops` 或算子标签 `torch._C.Tag.cudagraph_unsafe` 自动划分分区，并经由 `set_customized_partition_wrappers` 为各分区挂载图捕获包装器。
3. **运行时可中断捕获（`BreakableCUDAGraphWrapper`）**
   当模型前向存在**依赖运行时状态的动态宿主交互**——例如 PD 分离的层间 KV 传输同步、Engram CPU 端动态查表预取、或根据批量大小动态决定是否裁剪后半段层输入的 CED 有界重放——静态 FX 切分难以覆盖。通过环境变量 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 启用的 `BreakableCUDAGraphCapture` 将切分时机推迟到**实际捕获流运行期间**：整段模型在一个捕获上下文内推进，每当执行到被 `@eager_break_during_capture` 装饰的函数时，框架自动截断当前 `torch.cuda.CUDAGraph`、在捕获流上以 Eager 模式执行该操作（写回调用方提供的固定输出缓冲）并把弱引用闭包追加进 `self.segments`，随即开启下一段图捕获。运行时重放只需简单迭代 `for r in self.segments: r()`。这一机制还有一条严格的装饰器顺序不变量：`@eager_break_during_capture` 必须位于最外层（包裹 `@maybe_transfer_kv_layer` 等同步钩子），确保主机同步发生在 Eager 段内而非卡死捕获流。

### 3. Bucket 填充策略、显存治理与跨 DP 协同

面对连续变化的 Token 数量 $$T$$，vLLM 通过离散**捕获桶（Bucket / `cudagraph_capture_sizes`）**将无限形状空间折叠为有限个图实例：

- **默认分桶阶梯**：`[1, 2, 4]` + `[8, 16, ..., 248]`（步长 8）+ `[256, 272, ..., max_cudagraph_capture_size]`（步长 16），默认上限为 **512**（数据中心 Blackwell GPU 上提升至 **1024**）。小批量区步长极密以压低 Padding 浪费（Decode 延迟敏感），大批量区放宽步长以控制图总数与显存占用。
- **$$O(1)$$ 派发与降级链（`CudagraphDispatcher`）**：启动期预先生成查表数组 `_bs_to_padded_graph_size`，将任意真实 `num_tokens` 映射至不小于它的最小捕获桶（同时校验不会破坏 `compile_sizes` 特化点）。运行时 `dispatch()` 按**“优先匹配 `FULL` 均匀解码键 → 其次回退至放宽约束的 `PIECEWISE` 键（`num_reqs=None, uniform=False`） → 超出最大捕获桶则退回 `NONE`”**的顺序决策；若启用 LoRA 数量特化（`cudagraph_specialize_lora`），还会同步按 `bisect_left` 向上对齐活跃 LoRA 数。
- **捕获顺序与 GC 冻结**：`get_capture_descs()` 严格按**先 `PIECEWISE` 后 `FULL`、每组内按 `(num_tokens, num_active_loras)` 降序**排列，确保小图复刻大图的共享显存池；同时在捕获全程通过 `_freeze_gc()` 冻结 Python 垃圾回收，并为非首个分段子图设置 `gc_disable = True`，避免捕获中途意外触发 `empty_cache()` 破坏内存地址稳定性。捕获完成后锁定临时工作区（`lock_workspace()`）。
- **跨 DP 副本协商与元数据图化**：在多副本 DP + Wide-EP 部署中，不同 DP Rank 当前步的批量大小可能各异，而跨卡通信要求全部 Rank 走齐同步路径；`coordinate_batch_across_dp()` 负责在步首快速同步全局一致的图模式与填充批量。在极致低延迟场景（如 DeepSeek-V4.1 的 `specialized_decode` 执行器）中，连 Attention 元数据的构造内核本身也被捕获为独立 CUDA Graph（`runtime/metadata_graphs.py`），把 Host 准备延迟进一步压至数十微秒内。

---

## 三、TorchDynamo、Inductor 图捕获与自定义算子接入

CUDA Graph 消除了 CPU 发射气泡，但不会自动合并相邻的小算子，也不会消除算子间写回再重读的 HBM 流量。将离散 PyTorch 算子重整为融合内核的底层引擎，是经过深度推理改造的 **`torch.compile`（TorchDynamo + TorchInductor）** 编译栈。

### 1. 推理场景的“一次追踪、丢弃 Guard”范式

标准训练向 `torch.compile` 面临两项与高并发推理格格不入的开销：其一，TorchDynamo 会在每次进入编译函数前执行数十至数百条 Python/C++ Guard 检查（验证张量类型、设备、步幅、全局变量未变），在毫秒级 Decode 中平添数百微秒 Host 开销；其二，动态形状稍有偏差就可能触发在线重编译，导致线上服务突现数秒级 P99 尖刺。

vLLM 的默认编译模式 `CompilationMode.VLLM_COMPILE` 通过 `@support_torch_compile` 与 `TorchCompileWithNoGuardsWrapper` 确立了**“离线一次追踪、动态符号抽象、运行时零 Guard”**的推理范式：

1. **自动符号化第 0 维**：模型类挂载 `@support_torch_compile` 后，框架默认将输入张量（以及流水线并行 `IntermediateTensors` 与 `is_padding` 掩码）的第 0 维（即扁平化的 `num_tokens`）标记为动态符号维度（支持 `backed`、`unbacked` 与 `backed_size_oblivious` 三种符号模式），使同一份 FX 图覆盖全部合法批量。
2. **丢弃运行时 Guard**：首次追踪完成后，wrapper 通过 `options["guard_filter_fn"] = torch.compiler.skip_all_guards_unsafe` 彻底关闭运行时 Guard 校验，并禁用 C++ 符号形状 Guard（调试验证假设正确性时，可开启 `evaluate_guards=True`，仅保留 `SHAPE_ENV` Guard 并切换 `fail_on_recompile` 强制暴露意外重编译）。
3. **单点特化与区间泛化双轨分派（`PiecewiseBackend`）**：收到符号化子图后，`PiecewiseBackend` 会按配置提前编译两类目标——
   - **单点特化（`compile_sizes`）**：将符号尺寸具体化为确定整数（`create_concrete_args`），并仅对单点特化启用 Inductor 的 `max_autotune` 与坐标下降调优（`coordinate_descent_tuning`），生成面向核心 Decode 批量的极致内核；
   - **区间泛化（`compile_ranges`）**：按 `compile_ranges_endpoints` 划分 `[1, e_0], [e_0+1, e_1], ..., [e_{k-1}+1, max_num_batched_tokens]` 连续区间，以动态符号模式编译通用内核。运行时 `__call__` 直接读取 `runtime_shape`，优先精确命中 `compile_sizes`，否则落入对应 `compile_ranges`。

### 2. 自定义算子注册契约与函数化往返机制

大模型推理严重依赖外部手写高性能内核（FlashAttention、FlashMLA、DeepGEMM、MARLIN、AllReduce）。若在 `forward()` 中直接调用未经注册的 C++/CUDA 扩展函数，TorchDynamo 无法理解其副作用与输出形状，会立刻触发 **Graph Break**，将整图撕裂为无法跨界融合的碎片。

vLLM 通过 `vllm/utils/torch_utils.py` 中的 **`direct_register_custom_op`** 将全部核心定制算子无缝纳入 `vllm::` 命名空间：

- **轻量注册跳过分发开销**：相比标准 `torch.library.custom_op` 的高层封装，`direct_register_custom_op` 直接推导 Schema（`infer_schema`）、注册实际实现并绑定 `fake_impl`，显著降低运行时调度开销。
- **三项核心契约字段**：
  1. `mutates_args`：显式声明会被原地修改的参数名（如 `vllm::unified_attention_with_output` 声明 `mutates_args=["output", "output_block_scale"]`，`vllm::moe_forward` 声明 `mutates_args=["hidden_states"]`），保证编译器在做依赖分析与死代码消除时不误删带副作用的节点；
  2. `fake_impl`：在 `FakeTensorMode` 编译追踪期仅按符号元数据推导输出形状、dtype 与步幅，不分配真实显存也不发射 GPU 内核；
  3. `tags`：向 Inductor 传递底层约束，例如 `torch.Tag.needs_exact_strides` 阻止编译器重排输入步幅，或 `torch._C.Tag.cudagraph_unsafe` 标记需要被 Inductor 分区隔离的动态算子。

**函数化（Functionalization）往返机制**是理解 vLLM 融合 Pass 正确性的钥匙：TorchInductor 要求图变换在**无副作用的纯函数图（Functional IR）**上进行，否则模式匹配极易因别名（Aliasing）与原地写顺序出错。因此，PyTorch 会把声明了 `mutates_args` 的自定义算子自动包裹为 `auto_functionalized` 节点（vLLM 在 `CompilationConfig.__post_init__` 中显式固定 `enable_auto_functionalized_v2 = False`，确保所有自定义匹配规则对齐 V1 语义），使其表现得像返回新张量的纯函数；待所有融合 Pass 匹配重写完毕后，再由流水线绝对末尾的 **`FixFunctionalizationPass`** 将这些受支持算子安全还原为原地调用，彻底抹除函数化引入的额外张量拷贝。

### 3. 全链路编译架构与关键 Inductor 推理调优

```d2
direction: right

ct: "编译期（启动预热，支持缓存跳过）" {
  class: group
  direction: down
  d1: "@support_torch_compile\n标记 dim0 动态符号，跳过运行时 Guard" {class: endpoint}
  d2: "VllmBackend\n4 因子缓存键 (env/cfg/code/compiler)" {class: stage}
  d3: "图切分与融合 Pass\nFX Split / Inductor Partition\n+ PostGradPassManager" {class: rank}
  d4: "InductorStandaloneAdaptor\n按 compile_sizes & ranges\n编译 Triton / AOT 产物" {class: stage}
  d1 -> d2 -> d3 -> d4
}

rt: "运行期（单步前向执行闭环）" {
  class: group
  direction: down
  r1: "CudagraphDispatcher\nO(1) 查表填充桶，选定 FULL / PIECEWISE / NONE" {class: endpoint}
  r2: "codegen.py 拼接函数\n无 FX 调度开销 + 活跃度 del" {class: stage}
  r3: "PiecewiseBackend\n按 runtime_shape 分派特化 / 区间核" {class: rank}
  r4: "CUDAGraphWrapper\n或 Breakable 段单次驱动重放" {class: stage}
  r1 -> r2 -> r3 -> r4
}

ct.d4 -> rt.r3: "持久化缓存 / 内存复用\n(StandaloneCompiledArtifacts)" {class: edge-label}
```

在默认 Inductor 参数之上，vLLM 针对大模型推理额外落地了两项经线上实测验证的编译配置：

- **关闭运行时形状断言开销**：在 PyTorch < 2.12 上，Inductor 默认在生成代码中插入大量 `size_asserts`、`alignment_asserts` 与 `scalar_asserts`，在 DeepSeek-R1 等超深模型上每步会平白消耗约 **2 ms CPU 时间**。vLLM 在非 `DEBUG` 日志级别下默认关闭这三项断言。
- **启用水平融合（`combo_kernels = True`）**：对计算图中彼此独立、同属访存密集的并行小算子（如分别作用于 `Q` 和 `K` 的 `QK-Norm` 与 `QK-RoPE`），Inductor 将其水平合并为同一个 Triton Combo Kernel 一次性发射，在非确定性模式下开启 `benchmark_combo_kernel` 自动择优。

---

## 四、内核融合范式：Triton 生成与 Pattern-Matcher Pass 流水线

如果说前两节搭好了“编译与图重放”的骨架，本节则聚焦骨肉本身：**轻量算子融合究竟省掉了多少 HBM 带宽，以及 vLLM V1 如何将 Inductor 自动代码生成与规则驱动的 Pattern-Matcher Pass 组合成一套严格的融合流水线**。

### 1. 轻量算子链的访存账本与两类融合分工

考虑 Transformer 每层出现两次的经典边界链（以 $$d = 5120$$、BF16 激活 $$2\ \text{B/elem}$$、目标输入 FP8 $$1\ \text{B/elem}$$ 为例）：**`Residual Add` → `RMSNorm` → `Dynamic Per-Token FP8 Quant`**。设当前步处理 $$T$$ 个 Token，单份完整隐藏状态字节数为 $$S_{\text{bf16}} = 2Td$$：

- **未融合（3 个独立 Kernel）**：
  1. `Residual Add`：读 `x`、`residual` 各 1 份，写 `residual_new` 1 份 → $$3 S_{\text{bf16}}$$；
  2. `RMSNorm`：读 `residual_new` 1 份（加极小权重 `w`），写归一化输出 `y` 1 份 → $$2 S_{\text{bf16}}$$；
  3. `Dynamic FP8 Quant`：先扫描 `y` 求每行绝对最大值 `amax`（1 份），再写出 FP8 张量与 scale（$$0.5 S_{\text{bf16}}$$），若分两遍读则达 $$2.5 S_{\text{bf16}}$$；
  - **合计**：约 **$$6.5 \sim 7.5\, S_{\text{bf16}}$$ HBM 流量 + 3 次 Kernel Launch**。
- **单核融合（如 `FusedAddRMSNorm + Dynamic FP8 Quant`）**：
  每个线程块（CTA）加载一行或若干行 `x` 与 `residual` 进寄存器/Shared Memory，原地相加并写回更新后的 `residual_new`（供下一子层残差使用），同时在片上完成平方和规约（Warp Shuffle + Block Reduce）、乘以 `rsqrt` 与权重 `w`、顺手在寄存器内做一次行内 `amax` 规约并直接量化为 FP8 写出！
  - **合计**：读 `x, residual`（$$2 S_{\text{bf16}}$$）+ 写 `residual_new`（$$1 S_{\text{bf16}}$$）+ 写 FP8 结果（$$0.5 S_{\text{bf16}}$$）= **$$3.5\, S_{\text{bf16}}$$ HBM 流量 + 1 次 Kernel Launch**——访存流量直接砍半以上，发射数缩减 3 倍，且彻底消除中间 `BF16` 归一化张量落盘。

在工程落地中，**Inductor 自动生成 Triton 核**与 **FX 模式匹配替换手写融合核**各擅胜场、紧密互补：

- **Inductor Triton 自动代码生成**：擅长一切由标准 ATen 原语组成的逐元素链（Add、Mul、Clamp、Cast、Mask、Residual）、简单单维规约以及并行小核的水平合并（`combo_kernels`）。开发者无需为每个新模型的细微公式改动维护手写 CUDA 代码。
- **FX Pattern-Matcher 替换手写融合核（`VllmFusionPatternMatcherPass`）**：当融合跨越了自定义算子边界（如 `vllm::fused_add_rms_norm` 与 `vllm::scaled_fp8_quant`）、涉及跨卡通信（`AllReduce + RMSNorm`）、涉及硬件专用交错缩放排布（MXFP8/NVFP4 的 TMA Swizzled 缩放因子写出）或涉及复杂非连续 Paged KV 散射写入（`RoPE + KV Cache Update`）时，通用编译器难以生成媲美手写汇编/CuTe/FlashInfer 的极速实现，此时由图匹配 Pass 将子图整段替换为高度特化的手写融合核。

### 2. vLLM V1 `PostGradPassManager` 融合流水线全景

在 `vllm/compilation/passes/pass_manager.py` 中，vLLM 的图优化遵循严格的前后依赖顺序——**前置规范化清除障碍 → 跨度更大的宏观融合优先抢占 → 局部量化与注意力边界融合跟进 → IR 降级与去原地化收尾**。

```d2
direction: down

p0: "Pre-grad Pass：VllmIRInplaceFunctionalizationPass\n将 vllm_ir.*.maybe_inplace 转为纯函数重载并校验无复用冲突" {class: endpoint}

p1: "阶段 1：图清理与规范化 (Post-grad，Auto-Functionalized V1)" {
  class: group
  direction: right
  n1: "NoOpEliminationPass\n消除冗余 reshape / slice" {class: stage}
  n2: "AddRMSNormFusionPass\n& RMSNormReshapeFusionPass\n统一残差加与展平顺序" {class: stage}
  n1 -> n2
}

p2: "阶段 2：核心算子融合 Pass（大跨度优先）" {
  class: group
  direction: right
  f1: "AllReduceFusionPass\nAR + Add + RMSNorm\n(+ FP8/NVFP4)" {class: rank}
  f2: "RMSNormQuantFusion\n& ActivationQuantFusion\nNorm/SwiGLU + 低比特量化" {class: rank}
  f3: "Attention 边界融合\nQKNorm+RoPE / MLA RoPE+KV\n/ Attn+Quant" {class: rank}
  f1 -> f2 -> f3
}

p3: "阶段 3：IR 降级与收尾还原（固定尾部，顺序不可逆）" {
  class: group
  direction: right
  t1: "PostCleanupPass\n→ VllmIRLoweringPass\n→ UnsafeCloneElimination" {class: stage}
  t2: "FixFunctionalizationPass\n(绝对末尾，禁跑后续 DCE)\n还原原地写消除拷贝" {class: endpoint}
  t1 -> t2
}

p0 -> p1 -> p2 -> p3
```

下表总结了锁定基线中核心融合 Pass 的匹配模式、目标融合核与触发标志：

| 融合 Pass 类名（`vllm/compilation/passes/fusion/`） | 匹配源子图模式 | 替换目标融合算子与特性 | 启用标志与主要收益 |
| --- | --- | --- | --- |
| **`AllReduceFusionPass`** | TP `AllReduce` +（可选 `Residual Add`）+ `RMSNorm`/`GemmaRMSNorm` +（可选 `Static FP8`/`NVFP4`） | FlashInfer `flashinfer_trtllm_fused_allreduce_norm`（1-shot/2-shot + PDL，按 SM90/100/103 尺寸阈值生效） | `fuse_allreduce_rms`（O2/O3 默认）；省去通信与归一化间 2–3 次 HBM 往返与多核 Launch |
| **`RMSNormQuantFusionPass`** | `rms_norm` / `fused_add_rms_norm` + `Static/Dynamic/Group FP8` 或 `NVFP4` 量化 | 融合 Norm+Quant 内核（支持 64/128 块缩放、UE8M0/TMA 排布及 `flashinfer_fused_add_rms_norm_nvfp4_quant`） | `fuse_norm_quant`（O1+ 默认）；彻底消除 BF16 归一化中间激活落盘 |
| **`ActivationQuantFusionPass`** | `silu_and_mul` + `Static FP8` / `NVFP4` / `Group FP8 (64/128)` | `silu_and_mul_quant` / `silu_and_mul_nvfp4_quant` / `silu_and_mul_per_block_quant` | `fuse_act_quant`（O1+ 默认）；直接对接 MoE/MLP 第二级低精度 GEMM |
| **`QKNormRoPEFusionPass`** | `Split` 拆分 QKV + `Q/K RMSNorm` + `RoPE`（前置 `SplitCoalescingPass`） | `torch.ops._C.fused_qk_norm_rope`（支持 head dim 64/128/256） | `enable_qk_norm_rope_fusion`；单核完成 Q/K 归一化与位置旋转 |
| **`MLARoPEKVCacheCatFusionPass`** | MLA 位置旋转 `RoPE` + `unified_mla_kv_cache_update` | `vllm::fused_rope_unified_mla_kv_cache_update`（`concat_and_cache_mla_rope_fused`） | `fuse_rope_kvcache_cat_mla`（O2/O3 默认）；合并 RoPE 写回与压缩 KV 入池 |
| **`AttnQuantFusionPass` / `MLAAttnQuantFusionPass`** | Attention 输出 + `FP8`/`NVFP4` 量化（配合无切分 `FULL` 或 Inductor 分区） | 注意力核 Epilogue 直接量化写回 | `fuse_attn_quant`（O2/O3 量化模型默认）；消除注意力后 BF16 激活落盘 |

流水线排序背后蕴含清晰的工程逻辑：例如 `NoOpEliminationPass` 必须排在最前面，因为模型代码里常存在无实际搬运的 `view`/`reshape` 节点，若不先折叠，模式匹配器便无法看到相邻的 `RMSNorm` 与 `Quant`；同理 `AllReduceFusionPass` 必须先于 `RMSNormQuantFusionPass` 执行，否则局部 Norm+Quant 先行合并后会阻断更长链路的 `AllReduce + Add + RMSNorm + Quant` 整体融合；而 `FixFunctionalizationPass` 必须锁定为最后一步且之后禁止运行死代码消除（DCE），防止误删带有原地写副作用的节点。

### 3. 融合边界与微架构负优化陷阱

算子融合在大多数内存受限环节收益显著，但存在明确的硬件物理边界：

1. **寄存器溢出悬崖（Register Spill）**：单个 CUDA 线程上限为 255 个 32-bit 寄存器。若强行把过多需要保留长生命周期状态的算子塞进同一个 Triton/CUDA 核，寄存器用量跨过阈值后编译器会把多余变量溢出至 Local Memory（底层即 HBM），融合反而引发剧烈降速。
2. **重算子前后的 Occupancy 折损**：对已经高度受限于寄存器与 Shared Memory 的计算密集型重核（如大型 GEMM 或 FlashAttention），在其 Prologue 强行并入复杂非线性逻辑可能迫使活跃 CTA 数从 2 个/SM 跌至 1 个/SM，损失延迟隐藏能力。
3. **规约维度正交冲突**：沿隐藏维 $$d$$ 归约的算子（如 `RMSNorm` 与 Per-Token 量化）天然契合单核融合；而跨 Token 维归约（如全局 Batch 级统计）与逐 Token 归约之间存在全局栅栏，无法在常规单 CTA 内无缝合流。

---

## 五、模型–系统软硬协同案例：DeepSeek-V4.1-Flash 的编译与图编排

通用图编译与融合 Pass 足以把标准 Dense/GQA 模型（如 Llama / Qwen）优化到极高水准；而面对像 **DeepSeek-V4.1-Flash** 这样集成了四路残差（mHC）、百 GB 级条件记忆表（Engram）与编解码两段式主干（CED）的前沿稀疏架构，极致推理性能更进一步依赖于**算法错移、可中断 CUDA Graph 与多流异步重叠的深度协同**。本节承接[DeepSeek-V4.1-Flash 主干结构篇]({% link _llm/deepseek_v41_flash.md %})的数学定义，追踪其在 vLLM V1 锁定基线（`vllm/models/deepseek_v41/`）中的系统落地。

### 1. Single-Pass 错移 mHC 融合与副流系数重叠

回顾第 4 章，mHC 维护四路并行残差流（`hc_mult = 4`，单 Token 残差状态达 $$4 \times 5120 \times 2\ \text{B} = 40\ \text{KB}$$，是标准残差的 4 倍）。如果在每个子层前后分别读取四路残差做系数预测、再读一次做收缩与归一化、子层结束后再读一次写回混合，仅残差维护本身就会制造灾难性的 HBM 带宽压力与大量小核启动。

DeepSeek-V4.1-Flash 在模型定义阶段即采用了**错移解耦（Staggered / Single-Pass mHC）**：每个子层读入使用的是**上一子层提前算好的读入系数**，因此本层写回四路残差、预测下一子层系数以及为下一子层做四路收缩和归一化得以在同一次残差遍历中完成。在 vLLM V1（`vllm/models/deepseek_v41/nvidia/ops/mhc.py`）中，这一算法特性通过三层后端转化为极致内核融合：

1. **DeepGEMM 单遍 `mega_mhc`（`mega_mhc.py`）**：针对 SM100 族大批量吞吐路径，单个 `mega_mhc` 内核一次性完成“上一子层四路写回混合 + 下一子层 Sinkhorn 双随机系数计算 + 四路收缩 + BF16 RMSNorm”，把四路残差的 HBM 往返压缩至单遍。
2. **CuTe DSL Lamport `AllReduceMHC`（`cute_dsl/all_reduce_mhc.py`）**：面向 TP 低延迟边界，利用 NVLink Multicast 三代 Lamport 邮箱与 PDL（Programmatic Dependent Launch）硬件链式启动——发布核（在 MoE 末尾可直接融合路由 Top-K 加权归约与共享专家相加，在极小批量 1–8 行下 `wo_b` 的 `publishing_gemm.py` 甚至直接写进 Lamport 邮箱）把各卡贡献广播落箱；紧随的消费者核自旋收齐后，在**同一个核内完成跨卡归约、mHC `post` 混合、`pre` 收缩、RMSNorm，并可选直接写出供下一层注意力消费的 MXFP8 + UE8M0 `128×4` Swizzled 激活**，把原本 5–6 个串行内核与跨卡通信压成无缝接力。
3. **`mhc_pre_delayed_overlap()` 副流重叠**：在低并发 Decode 场景（常规路径阈值 `MHC_OVERLAP_MAX_TOKENS = 16`，`specialized_decode` 扩展至 48 行），直接把下一子层的系数预测（`tf32_hc_prenorm_gemm` + 统计核）卸载到独立 `mhc_stream` 与主计算流并发执行，彻底隐藏系数组装延迟。

### 2. Engram 条件记忆的 CPU 卸载、异步预取与可中断图协同

DeepSeek-V4.1-Flash 在第 1、14 层挂载了 `Engram` N-gram 条件记忆表（每层约 3.84 亿行，8 头 × 256 维），整表体积远超单卡显存，生产部署通常开启 `cpu_offload=True` 将表常驻主机内存（多 DP 副本间通过 `DPSharedEngramStorage` 搭配透明大页 THP 共享同一份物理主机内存）。

如果等到进入第 1 层或第 14 层时再同步查表拷贝，PCIe 跨总线延迟将直接卡死 GPU 流水线；而若尝试把 CPU 端查表逻辑直接塞进静态 CUDA Graph，又会违背图捕获禁用主机侧动态调度的铁律。vLLM（`vllm/models/deepseek_v41/common/engram.py`）给出了漂亮的软硬协同解法：

- **前置集中哈希与串行预取流**：在进入第 0 层前，借助 `NgramHashState`（连同 V2 Runner 的跨块前驱 `lookback_token_ids`）一次性算出第 1、14 层全部 N-gram 哈希 ID；随后在独立的 `_prefetch_stream` 上提前发起主机内存查表并写入持久 `staged_rows` 缓冲（1 层与 14 层共用同一条预取流串行执行，避免两个大查表同时抢占主解码器的 SM 与 PCIe 带宽），各自绑定 `_prefetch_done` CUDA Event 供对应层精准等待。
- **借 `@eager_break_during_capture` 穿透分段图**：`_start_prefetch` 与 `_finish_prefetch` 均标记为 `@eager_break_during_capture`。在 Breakable Piecewise CUDA Graph 捕获与重放期间，主图遇到它们时短暂切出至 Eager 段触发或等待异步预取，随后立刻无缝切回下一段图重放；更妙的是，由于落在 Eager 段内，每次重放都能依据当前真实 Token 数动态决策执行策略（例如在 SM100/GB200 上，`>= 4096` Token 自动切换内联查表，`>= 36864` Token 对主机行号排序以大幅提升 CPU L3/内存缓存命中率）。
- **小批量解码 `wkv` 副流前移**：在低延迟路径（`specialized_decode/engram/prefetch.py`，`<= 16` 行）中，甚至不等主计算流走到 Engram 层，查表一结束便在副流上提前跑完整条 TP `AllGather + MXFP8 wkv` 投影链，主计算流只需在 `_fused_engram_post_wkv_kernel` 门控融合前等待一次事件。

### 3. CED 有界重放（Bounded Replay）与嵌套专用 Replay CUDA Graph

在 DeepSeek-V4.1-Flash 的 CED（因果编码器–解码器）结构中，所有全局压缩 KV 的来源层为 `kv_source_layer_ids = [2, 8, 14, 20]`——**跨过第 20 层（`cut = 20`）之后，第 21–39 层不再产生任何全局 KV，仅维护长度为 128 的局部滑动窗口（`sliding_window = 128`）**。

这一结构蕴含着巨大的 Prefill 算力红利：对一个长度 4,096 的 Chunked Prefill 批次，第 0–20 层必须处理全部 4,096 个 Token 以构建完整全局压缩记忆；但在第 20 层写完本批全局 KV（`write_batch_kv`）之后，第 20 层剩余部分及第 21–39 层仅需为每条请求保留**末尾至多 128 个 Token**（即 **CED Bounded Replay 有界重放**，除非请求显式要求 `prompt_logprobs` 或导出路由专家统计），其余前序 Token 在后半段 20 层中的计算可被完全裁剪省去！

然而，**在同一趟前向中途把批量从 4,096 动态裁成 128，会直接撕毁固定形状 CUDA Graph 的前提**。vLLM（`decoder_replay_layers.py` + `nvidia/decoder_replay_cudagraph.py`）通过**“主图中断 + 嵌套专用 Replay CUDA Graph”**彻底打通了这一矛盾：

```d2
direction: right

stage1: "主 Breakable PIECEWISE 图\n（全批 N 个 Token，如 N=4096）" {
  class: group
  direction: down
  e0: "步首 Eager Break\n算 Engram 哈希 + 启动 _prefetch_stream" {class: endpoint}
  l0: "Layers 0..19\nSingle-Pass mHC 融合\n(L1 / L14 等待 Engram 事件)" {class: stage}
  l20kv: "Layer 20 前半段：write_batch_kv\n写全批全局压缩 KV" {class: rank}
  e0 -> l0 -> l20kv
}

brk: "Layer 20 图中断与嵌套重放\n(@eager_break_during_capture，N ≥ 768)" {
  class: group
  direction: down
  trim: "按请求裁剪末尾 ≤128 行\nGather 进 Replay 静态缓冲" {class: stage}
  rcg: "嵌套专用 Replay CUDA Graph\n(DecoderReplayCudaGraphManager)\n128 倍数分桶，共享主图显存池\n执行 Layer 20 后半段 + Layers 21..39" {class: rank}
  scat: "写回固定 _break_outputs 缓冲\n→ 主图尾部四路收缩 + RMSNorm + LM Head" {class: endpoint}
  trim -> rcg -> scat
}

stage1.l20kv -> brk.trim: "切出至 Eager 段" {class: edge-label}
```

- **裁剪阈值守卫**：当进入 `FULL` 解码图或小批量 `PIECEWISE` 图（`num_tokens < decoder_replay_trim_threshold`，默认 `768`）时，裁剪节省的算力不足以抵消图切换与 Gather 开销，20–39 层直接随主图整批运行。
- **双图嵌套与显存池共享**：当 `num_tokens >= 768` 且启用 `cudagraph_decoder_replay=True` 搭配 Breakable CUDA Graph 时，主图在 `write_batch_kv` 后经 `_run_in_graph_break` 暂退，收集保留行装入 `DecoderReplayCudaGraphManager.input_buffers`，按向上对齐的 128 倍数桶（默认步长 128，超过 `16 × 128` 后步长放粗）重放一套**专属于第 20–39 层的嵌套 Breakable CUDA Graph**，最后将结果交还主图静态缓冲。该嵌套 Replay 图直接复用主模型图的共享显存池，几乎不额外侵占 KV Cache 空间。

---

## 六、编译缓存、冷启动治理与显存权衡

图编译与 CUDA Graph 带来了显著的稳态延迟与吞吐红利，但在生产部署中同时引入了**冷启动编译时间**与**图捕获显存占用**两项工程成本。理解缓存体系与资源账本，是把编译优化稳定送上生产集群的关键。

### 1. 冷启动瓶颈与多级缓存加速体系

对一个 40–80 层、开启 `compile_sizes` 与多区间 `compile_ranges` 的大模型，若每次容器重启都从零执行 Dynamo 追踪与 Inductor Triton 代码生成（甚至开启 `max_autotune` 基准测速），冷启动耗时可达数分钟，严重拖慢弹性扩缩容（Autoscaling）与故障恢复。vLLM V1 通过三层机制将温启动编译耗时压至数秒级：

1. **编译期同构层内存去重（`CompilerManager`）**：Transformer 的绝大多数解码器层结构完全同构，仅权重地址不同。`CompilerManager` 在调用 Inductor 前开启 `autograd_cache_normalize_inputs=True` 对输入元数据做归一化，并借拦截机制（`StopCompiling`）在编译第 1 个标准层后直接把内存中的已编译产物复用给其余几十个同构层，单这一项即可将冷编译时间削减一个数量级。
2. **四因子内容寻址与两级 SHA-256 持久化缓存（`StandaloneCompiledArtifacts`）**：`VllmBackend` 综合环境哈希（PyTorch/Triton/CUDA 版本与环境变量）、配置哈希（模型与编译参数）、源码哈希（追踪期通过挂钩 `InliningInstructionTranslator.inline_call_` 自动记录的 `traced_files`）以及编译器哈希构造 4 因子目录键 `{VLLM_CACHE_ROOT}/torch_compile_cache/{hash[:10]}/rank_{rank}_{dp_rank}/`。底层 `StandaloneCompiledArtifacts` 对所有子图产物执行两级 SHA-256 去重存储（同构层磁盘只落盘一份字节码）；在启用 `VLLM_USE_STANDALONE_COMPILE=1` 与 `VLLM_USE_MEGA_AOT_ARTIFACT=1`（或实验性 `VLLM_USE_AOT_COMPILE=1`）时，温启动通过 `ThreadPoolExecutor` 并行反序列化加载（ROCm 平台串行加载以规避 `hipModuleLoad` 动态链接锁竞争），绕过全部图追踪与代码生成直接重建可执行对象。
3. **特化尺寸克制原则**：切忌把几十个 `cudagraph_capture_sizes` 全部无脑塞进 `compile_sizes` 并开启 `max_autotune`。实践中仅对核心低延迟解码档位保留单点特化，其余批量区间交给通用符号 `compile_ranges`，即可在 98%+ 性能与极短冷启动间取得平衡。

### 2. CUDA Graph 显存账本与生产配置选型指南

尽管全局共享显存池让大中小图复用了绝大部分临时激活空间，CUDA Graph 仍会产生三类不可忽略的显存占用：一是每个图实例在 CUDA 驱动内部的节点描述与参数常驻显存；二是 `PIECEWISE` 切分后段间传递所需的静态输入输出缓冲（以及 `cudagraph_copy_inputs=True` 下的复制缓冲）；三是过大的 `max_cudagraph_capture_size` 会在显存池中永久钉住一个极大批量的峰值激活高水位线，直接压缩可用的 KV Cache 块数。

结合 vLLM V1 的分层优化预设，生产部署可参照下表做清晰取舍：

| 部署场景与目标 | 推荐编译与图策略 | 关键权衡与避坑要点 |
| --- | --- | --- |
| **常规高吞吐在线服务（生产默认）** | 优化级别 **`O2`/`O3`**（`VLLM_COMPILE` + `FULL_AND_PIECEWISE` + 默认融合 Pass） | 均匀 Decode 走 `FULL` 零气泡，混合 Chunked Prefill 走 `PIECEWISE`；持久化挂载 `VLLM_CACHE_ROOT` 消除重启冷编译 |
| **极致低延迟 Decode（PD 分离 D 节点）** | `FULL` / `FULL_DECODE_ONLY`（配合紧致小步长 Bucket 与小 `max_cudagraph_capture_size`）；特定平台启用 `specialized_decode` | D 节点基本无长 Prefill，去掉大尺寸 `PIECEWISE` 捕获既加快启动又释放显存给 KV Cache；缩小最大捕获桶防高水位挤压显存 |
| **长上下文 Prefill 节点（PD 分离 P 节点）** | `VLLM_COMPILE`（融合 Pass 开启）+ `NONE` 或轻量 `PIECEWISE` | P 节点单步达数千 Token、完全处于 Compute-bound，CPU Launch 占比微乎其微，省去大量 CUDA Graph 捕获可腾出更多显存与启动时间 |
| **功能开发 / 模型调试 / 精度逐比特复现** | 调试期用 **`O0`**（`NONE` Eager）或 `evaluate_guards=True`；确定性复现时开启 `VLLM_BATCH_INVARIANT` | 确定性模式会自动关闭 `benchmark_combo_kernel` 等非确定调优；调试 `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` 时优先检查同步点、动态分配与 `@eager_break_during_capture` 嵌套顺序 |

---

## 七、总结、源码导航与后续衔接

推理图编译、CUDA Graph 与内核融合共同解决了“顶级单算子如何高效编排为低气泡整图执行”的系统工程难题，其核心思想可归结为四点：

1. **分离动态规划与静态执行**：以 `FULL_AND_PIECEWISE` 双态切换与 Bucket 查表填充，让动态连续批处理无缝享受静态 CUDA Graph 的 $$O(1)$$ 硬件发射红利；面对跨设备异步预取与批中途裁剪等高级形态，用运行时 `BreakableCUDAGraphWrapper` 替代僵硬的静态切分。
2. **为推理裁剪编译器假设**：通过“符号化 Token 维 + 一次追踪 + 丢弃运行时 Guard + 同构层去重缓存”，把通用训练编译器 `torch.compile` 驯化为低延迟、可预测、无在线重编译抖动的推理底座。
3. **自动代码生成与规则融合双轮驱动**：借助 `direct_register_custom_op` 与函数化往返（`auto_functionalized` → 融合 Pass → `FixFunctionalizationPass`），在无副作用纯函数 IR 上安全串联 Inductor Triton 自动融合与高价值手写融合核（AllReduce/Norm/Quant/RoPE/KV），同步削减内核发射数与中间激活 HBM 流量。
4. **把图编排前置到模型架构设计**：DeepSeek-V4.1-Flash 的错移 Single-Pass mHC、Engram 异步主机预取以及 CED 层间有界重放嵌套图，证明前沿模型与推理编译器已形成双向协同——算法主动暴露可融合、可预取、可裁剪的结构边界，执行引擎则用图中断、副流与特化融合核将其兑现为真实吞吐。

### 章节前后衔接

- **承接前序章节**：本章在编译与整图执行层面闭环了[DeepSeek-V4.1-Flash 主干结构篇]({% link _llm/deepseek_v41_flash.md %})（Single-Pass mHC、Engram 与 CED 架构机理）、[启动与模型抽象篇]({% link _llm/vllm_v1_startup.md %})（图捕获预热与静态资产）、[模型执行器篇]({% link _llm/vllm_v1_worker_model_runner.md %})（`GPUModelRunner` 单步派发与图匹配）、[低精度量化篇]({% link _llm/low_precision_quantization.md %})（动态量化与上游算子融合）以及[核心 GPU 算子篇]({% link _llm/llm_gpu_kernels.md %})（重算子内核与通信融合）。
- **衔接后续章节**：
  - [性能分析方法论篇]({% link _llm/nvidia_gpu_inference_profiling.md %})提供了用 `nsys`（含 CUDA Graph 节点展开 `--cuda-graph-trace=node`）量化观测 CPU Launch 气泡、内核融合前后 HBM 读流量变化与副流重叠效果的实操工具链；
  - {% include book_ref.html id="tuning_cases" %}将把前四章的通信、量化、核心算子与图编译/CUDA Graph 串联起来，通过中低并发 Decode、长上下文 Prefill 与多卡 MoE 实战案例演示完整调优闭环；
  - 第四部分{% include book_ref.html id="distributed_training" %}还将对比推理静态图与训练期 `torch.compile`（含反向传播、Activation Checkpointing 与梯度同步融合）的异同。

---

## 参考资料与版本边界

- **vLLM 源码基线**：锁定修订 `0c81a0371f586cc50a0daad6d216fbac21cf1a2d`（2026-10-29），重点核对文件：
  - 配置与优化级别：`vllm/config/compilation.py`（`CompilationMode`、`CUDAGraphMode`、`CompilationConfig`）、`vllm/config/vllm.py`（`O0`–`O3` 预设）
  - 图追踪、切分与缓存：`vllm/compilation/decorators.py`、`wrapper.py`、`backends.py`（`VllmBackend`、`PiecewiseCompileInterpreter`、`CompilerManager`）、`piecewise_backend.py`、`codegen.py`、`compiler_interface.py`、`caching.py`（`StandaloneCompiledArtifacts`、`VllmSerializableFunction`）
  - CUDA Graph 与运行时派发：`vllm/compilation/cuda_graph.py`（`CUDAGraphWrapper`）、`breakable_cudagraph.py`（`BreakableCUDAGraphCapture`、`@eager_break_during_capture`）、`vllm/v1/cudagraph_dispatcher.py`（`CudagraphDispatcher`）、`vllm/v1/worker/gpu_model_runner.py`、`vllm/v1/worker/gpu/cudagraph_utils.py`
  - 自定义算子与融合 Pass：`vllm/utils/torch_utils.py`（`direct_register_custom_op`）、`vllm/compilation/passes/pass_manager.py`（`PostGradPassManager`）、`passes/fusion/`（`allreduce_rms_fusion.py`、`rms_quant_fusion.py`、`act_quant_fusion.py`、`qk_norm_rope_fusion.py`、`mla_rope_kvcache_cat_fusion.py`、`attn_quant_fusion.py`）、`passes/utility/fix_functionalization.py`
  - DeepSeek-V4.1-Flash 软硬协同：`vllm/models/deepseek_v41/nvidia/ops/mhc.py`、`mega_mhc.py`、`cute_dsl/all_reduce_mhc.py`、`common/engram.py`、`decoder_replay_layers.py`、`nvidia/decoder_replay_cudagraph.py`、`nvidia/specialized_decode/`
- **对照模型基线**：`DeepSeek-V4.1-Flash-1017` 锁定修订 `1bae0e1088993b9b82de08f59de5be5a34e42170`（2026-10-17），核对 Single-Pass 错移 mHC、Engram（第 1、14 层）与 CED 全局源层边界（`cut = 20`、`sliding_window = 128`）。
- **框架与硬件文档**：
  - PyTorch 2 Architecture Docs（TorchDynamo、AOTAutograd / Functionalization、TorchInductor、Standalone Compile & Combo Kernels）
  - NVIDIA CUDA C++ Programming Guide（CUDA Graphs、Stream Capture、Memory Pools 与 Hopper/Blackwell Programmatic Dependent Launch）
