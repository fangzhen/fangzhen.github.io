---
layout: post
title: NVIDIA GPU 推理性能剖析工具链与方法论
tags: gpu cuda nvidia llm inference profiling performance dcgm nsys ncu
date: 2026-12-02
update: 2026-12-09
featured: false
invisible: true
---

* TOC
{:toc}

前五章依次构建了[GPU 硬件架构、互联阶梯与性能模型]({% link _llm/gpu_architecture_and_perf_model.md %})、[低精度量化]({% link _llm/low_precision_quantization.md %})、[核心 GPU 算子]({% link _llm/llm_gpu_kernels.md %})、[推理图编译与 CUDA Graph]({% link _llm/llm_graph_compile_and_fusion.md %})以及[分布式通信与重叠优化]({% link _llm/gpu_cluster_topology_and_comm.md %})。然而，在真实压测与线上服务中，性能问题往往只以宏观症状暴露：TTFT 抖动、TPOT 偏高、多卡扩展效率不及预期，或者 `nvidia-smi` 显示 `GPU-Util` 接近 100%，实际吞吐却远低于硬件理论上限。

出现这种认知断层的根因在于，一条请求穿过协议接入、调度器、Python 运行时、CUDA 驱动、通信库与 SM 流水线，单一工具只能照亮其中一个切面。本章沿**“采集底座与测时纪律 → 设备遥测 DCGM → 框架剖析 PyTorch Profiler → 系统时间线 `nsys` → 单核微架构 `ncu` → 自顶向下漏斗方法论与避坑”**展开，把前五章的底层机理转化为可观测、可归因、可复现的工程剖析闭环。

---

## 一、性能分析工具全景与底层采集机制

工程实践中常见的两种低效模式，一是只看 `nvidia-smi` 对虚高利用率束手无策，二是一上来就用 `ncu` 扫整个推理服务导致百倍减速乃至通信超时。按需选用工具的前提，是理解四层工具共享的底层数据底座与观测开销边界。

### 1. 共同底座：NVML、CUPTI、PMU 与 NVTX

NVIDIA 与 PyTorch 生态的性能工具虽多，底层高度统一，主要依托芯片与驱动提供的四项基础设施：

- **硬件性能计数器（PMU / Hardware Performance Counters）**：GPU 在 SM、L2 Cache、显存控制器与 NVLink 接口内埋设了专用硬件计数电路，精确统计时钟周期、Tensor Core 活跃度、Warp 停顿原因、L2 命中率与 HBM 事务数。芯片内物理计数器寄存器数量有限，单次执行无法同时采集全部数百项微架构事件——因此监控类工具（DCGM）只挑选少量可并发采集的宏观指标常驻采样，而微架构工具（`ncu`）须将同一 Kernel 重复执行数十次（Kernel Replay），每轮切换一组计数器再拼出完整画像。
- **NVML（NVIDIA Management Library）**：面向系统管理与监控的轻量 C 接口，通过驱动读取功耗、温度、频率、显存占用及粗粒度遥测。`nvidia-smi` 与 DCGM 均基于 NVML 及配套遥测引擎构建，几乎不侵入业务进程。
- **CUPTI（CUDA Profiling Tools Interface）**：CUDA 官方进程内回调与跟踪接口，涵盖 API 拦截（Callback API）、GPU 异步活动高精度硬件时间戳（Activity API）与 PMU 配置读取（Profiling API）。**PyTorch Profiler（Kineto）、Nsight Systems（`nsys`）与 Nsight Compute（`ncu`）全部构建在 CUPTI 之上**，区别在于挂接深度、采集粒度与上层语义关联方式。
- **NVTX（NVIDIA Tools Extension）**：轻量级代码标注库（如 `torch.cuda.nvtx`），用于在引擎代码中主动标记业务阶段（如 `prefill_step`、`layer_0/attn`）。未挂载剖析工具时开销可忽略，启用剖析后既可在 `nsys` 中生成对齐的时间线标尺，也可供 `ncu` 按区间精准过滤目标 Kernel。

![NVIDIA GPU 四层性能分析工具与底层采集架构]({{ '/assets/static/gpu_profiling/profiling_tools_layers.svg' | relative_url }})

### 2. 四层工具体系对比

从上到下，四层工具呈现出清晰的权衡曲线：**观测粒度越细，定位根因越精准，但运行时开销与侵入性也越高。**

| 观测层级 | 代表工具 | 核心观测视角 | 时间/空间粒度 | 运行开销与扰动 | 生产可用性 | 核心诊断目标 |
| --- | --- | --- | --- | --- | --- | --- |
| **设备与集群监控** | `nvidia-smi`、DCGM、`dcgm-exporter` | 整卡与集群级的 SM、Tensor、HBM、NVLink、功耗/频率画像 | 毫秒至秒级，整卡聚合 | 极低（通常 < 1%） | 可长期常驻生产 | 算力与带宽真实饱和度、空闲空转比例与功耗/温度降频状态 |
| **框架与应用剖析** | PyTorch Profiler（Kineto）、vLLM 内置 Trace、Perfetto | Python 调用栈、ATen 算子、张量形状、显存分配与 CUDA Kernel 映射 | 微秒级，算子/步级 | 中到高（开 stack/memory 时显著放大 CPU 开销） | 仅适合按需短时开启 | 热点模型层与 Python 算子耗时分布、隐式同步、碎算子群与显存峰值 |
| **系统级时间线** | Nsight Systems（`nsys`）+ NVTX | CPU 线程/OS 调度、CUDA API、多 Stream、CUDA Graph、NCCL 与硬件指标曲线 | 纳秒~微秒级，全进程/多卡级 | 低到中（密集微秒小核时有一定 CUPTI 开销） | 线下压测首选，线上可短时定向抓取 | GPU 气泡成因、CUDA Graph 捕获与重放形态及多卡通信-计算重叠度 |
| **单 Kernel 微架构** | Nsight Compute（`ncu`） | 单次 Kernel 在 SM 内部的流水线吞吐、Roofline、Warp Stall、缓存命中与合并访存 | 时钟周期级，单个 Kernel Launch | 极高（Kernel Replay 带来数十至数百倍减速） | 严禁直接挂生产；需线下剥离单算子复现 | 热点 Kernel 偏离 Roofline 屋顶的微架构瓶颈（访存、同步或计算流水） |

### 3. 基准测时纪律与 `cudaEvent`

贯穿所有性能分析工作的一条铁律是：**诊断归诊断，基准测时归基准测时**。任何进程内 Profiler 都会引入不同程度的观测者效应（Observer Effect），测得的绝对耗时仅用于相对占比判断，优化前后的真实收益必须在关闭全部 Profiler 的纯净环境下确认。

编写单算子或单步微基准时，直接用 CPU `time.perf_counter()` 包裹异步 GPU 调用测到的往往只是任务入队耗时。规范测时遵循三项原则：

1. **充分 Warmup**：预热空跑若干轮，将 CUDA 上下文初始化、Triton/Inductor 编译、cuBLAS 算法搜索、显存池冷启动与 CUDA Graph 捕获移出计时窗。
2. **使用 `cudaEvent` 精确计时**：在目标工作流前后向同一 Stream 插入 `start` / `end` 两个 `cudaEvent`，等待 `end` 完成后读取 GPU 硬件时钟差值，消除 CPU 唤醒抖动；若评估含 CPU 调度的端到端单步延迟，则在区间首尾均做 `torch.cuda.synchronize()`。
3. **控制缓存状态与多轮统计**：极短算子连续复跑会命中热 L2 Cache 测出虚高带宽，必要时在迭代间写入大于 L2 容量的张量刷新缓存，并汇报中位数与 P95/P99 分位而非单次最小值。

---

## 二、设备与集群观测：`nvidia-smi` 与 DCGM

### 1. `nvidia-smi` 的 `GPU-Util` 误区

排查推理性能时，工程师最容易被 `nvidia-smi` 中的 `GPU-Util` 误导。在 NVML 定义中，**`GPU-Util` 表示过去一个采样窗口（通常数百毫秒）内，至少有一个 CUDA Kernel 在 GPU 上处于执行状态的时间百分比**。

- 即使一个仅启动 1 个 Thread Block（仅占 H100 132 个 SM 中的 1 个）的小算子持续运行，或者低效算子因严重访存停顿拖满时间窗，`GPU-Util` 也会显示 **100%**；
- 反之，小 batch Decode 单步里若有 40% 是 CPU 发射气泡，即便每个 Kernel 都打满 HBM 带宽，`GPU-Util` 也只有 60%。

`GPU-Util` 只衡量“卡上有没有活干（时间占有率）”，不说明算力和带宽的真实利用率。获取硬件真实画像须升级至 **DCGM（Data Center GPU Manager）** 的硬件遥测指标（DCP Profiling Metrics，支持 Volta/Ampere/Hopper/Blackwell 等数据中心 GPU）。

### 2. DCGM 核心指标与组合判读

通过 `dcgmi dmon`（命令行实时观测）或 `dcgm-exporter`（对接 Prometheus/Grafana）采集核心字段：

```bash
# 每 500ms 采集一次关键硬件指标：
# 1001:GRACT  1002:SMACT  1003:SMOCC  1004:TENSO  1005:DRAMA
# 1009:PCITX  1010:PCIRX  1011:NVLTX  1012:NVLRX
dcgmi dmon -e 1001,1002,1003,1004,1005,1009,1010,1011,1012 -d 500
```

上述指标均为**整张 GPU 输出 1 个汇总值**（占比类为 `0.0–1.0`，吞吐类为整卡聚合字节率），各指标口径自宏观到微观递进如下：

- **`GRACT`（Graphics/Compute Engine Active，整卡引擎级）**：采样期内计算引擎处于活跃态（至少 1 个 SM 在执行 Kernel，不含纯 Copy Engine DMA）的时钟周期占比。与 `GPU-Util` 语义类似，但来自芯片 PMU 时钟周期级连续计数，能准确捕捉微秒级核间气泡。
- **`SMACT`（SM Active，全卡 SM 平均）**：每颗 SM“至少驻留 1 个活跃 Warp”的周期占比在全卡全部 SM 上的算术平均。例如 H100 上某算子仅启用 16 个 SM、其余 116 个空转时，`GRACT ≈ 1.0` 而 `SMACT ≈ 16/132 ≈ 0.12`。`GRACT` 高而 `SMACT` 低直接指向**并行度不足或严重尾波效应**。
- **`SMOCC`（SM Occupancy，全卡 SM 平均）**：全卡实际常驻活跃 Warp 均值与硬件最大常驻容量（H100 为 $$132 \times 64 = 8{,}448$$）之比，恒满足 $$\mathrm{GRACT} \ge \mathrm{SMACT} \ge \mathrm{SMOCC}$$。
- **`TENSO`（Tensor Core Active，全卡 SM 平均）**：各 SM 的 Tensor Core 流水线处于执行态的平均周期占比，是 Prefill 与大批量计算的算力健康标尺。
- **`DRAMA`（DRAM Active，全卡显存接口平均）**：全部 HBM 显存控制器处于数据读写态的平均周期占比，近似反映实测带宽占 HBM 理论屋顶的比例，是 Decode 阶段的带宽健康标尺。
- **`NVLTX` / `NVLRX` 与 `PCITX` / `PCIRX`（整卡链路聚合吞吐）**：全部 NVLink 或 PCIe 通道收发聚合带宽（Bytes/s），用于量化 TP/EP 通信负荷与 Host KV 卸载开销。

在挂接任何重型 Profiler 之前，组合判读这些指标即可完成初步分流：

| 典型指标组合画像 | 硬件物理含义 | LLM 推理中的常见诱因 | 下一步优先工具 |
| --- | --- | --- | --- |
| `GRACT` 低（如 < 70%） | GPU 存在大量时间空洞 | 小 batch Eager 发射气泡、CPU 调度/分词阻塞、隐式同步或通信等待 | `nsys` / PyTorch Profiler |
| `GRACT` 高 + `SMACT` 低 | 整卡有任务在跑，但大量 SM 闲置 | 小形状算子 Grid 过小、严重尾波效应、单 Block 归约或采样算子耗时过长 | `nsys` 定位算子，再查切分逻辑 |
| `SMACT` 高 + `DRAMA` 高 + `TENSO` 低 | 显存带宽吃满，算力富余 | 典型的 Decode 访存受限（正常现象，需增大 Batch、量化或压缩 KV） | 优化算法/批大小；或用 `ncu` 查是否冗余访存 |
| `SMACT` 高 + `TENSO` 高 | Tensor Core 流水线高度饱和 | 健康的 Prefill 或大 Batch 矩阵计算状态 | 接近硬件屋顶，考虑更低精度（FP8/FP4）或算法剪枝 |
| `SMACT` 高 + `DRAMA` 低 + `TENSO` 低 | SM 都在忙，既没吃满带宽也没吃满 Tensor Core | 未命中 Tensor Core（退化到 CUDA Core）、标量逐元素过重、Bank Conflict 或同步停顿 | `nsys` 锁定慢算子，转入 `ncu` 查 Warp Stall |
| `GRACT` 波动 + `NVLTX/RX` 尖峰 | 计算间歇性被多卡通信打断 | TP AllReduce 或 MoE All-to-All 未重叠、负载不均产生 Straggler | 多卡 `nsys` 对比各 Rank 时间线 |

### 3. 性能影响与使用边界

DCGM 遥测对业务进程的开销通常低于 1%，非常适合作为生产集群常驻监控底座。其边界同样明确：它只提供整卡维度的宏观时间片聚合，无法归因到具体模型层或算子；同时订阅过多互斥底层计数器会触发硬件分时复用（Multiplexing）降低短脉冲精度，共享卡或 MIG 场景下需注意实例隔离粒度。

---

## 三、框架级剖析：PyTorch Profiler（Kineto）与推理引擎 Trace

当 DCGM 指示存在明显气泡或阶段低效时，需要把硬件执行与推理代码关联起来。PyTorch 内置的 **PyTorch Profiler**（Kineto + CUPTI）将 Python 调用栈、ATen 算子名、输入张量形状与 GPU Kernel 对齐到同一时间轴，导出 Chrome Trace JSON 后可用 [Perfetto UI](https://ui.perfetto.dev/) 交互检查。

### 1. 精准控制采集窗口与引擎集成

推理服务严禁全程开启 Profiler，须跳过预热期、仅录制稳态下的极少数迭代步：

```python
import torch
from torch.profiler import ProfilerActivity, profile, schedule

prof_schedule = schedule(wait=2, warmup=3, active=3, repeat=1)

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=prof_schedule,
    record_shapes=False,    # 初次排查先关闭，减少 CPU 开销
    with_stack=False,       # 仅回溯 Python 源码行号时局部开启
    profile_memory=False,   # 排查显存峰值或 OOM 时单独开启
    on_trace_ready=lambda p: p.export_chrome_trace("trace_decode.json"),
) as prof:
    for step in range(8):
        run_one_inference_step()
        prof.step()
```

在 vLLM、SGLang 等引擎中已内置 Kineto 启停接口（如 vLLM 配置 `VLLM_TORCH_PROFILER_DIR` 并经 `/start_profile` 与 `/stop_profile` 动态抓取），压测时应待稳态并发与 CUDA Graph 捕获完成后再录制 1–2 秒内的连续步。

### 2. Perfetto 时间线读图要点

沿三条线索解读 CPU 线程与 GPU Stream 时间线：

1. **用 Flow 箭头建立因果关联**：选中 GPU 轨上的慢 Kernel，顺着指向 CPU 侧 `cudaLaunchKernel`（或 `cudaGraphLaunch`）的连线向上定位对应 `aten::` 或自定义 Op。
2. **捕捉隐式同步阻断**：若 CPU 轨出现宽大的 `cudaStreamSynchronize` 或小尺寸 D2H `cudaMemcpyAsync`（4–8 字节标量），紧随其后 GPU 出现整段空白，几乎可断定存在 `.item()`、`.cpu()` 或动态条件分支触发的隐式同步。
3. **区分“碎算子群”与“单点慢算子”**：GPU 轨被大量 2–5 微秒的 `elementwise_kernel` / `index_kernel` 填满且缝隙密布，指向算子融合或 CUDA Graph 覆盖不足；若少数几个 `gemm` / `flash_attn` 占据主体时长，则核对张量形状是否符合预期并下潜到底层工具。

### 3. 性能影响与观测失真

PyTorch Profiler 的最大陷阱在于**参数开启过重会人为制造假气泡**：开启 `with_stack=True`、`record_shapes=True` 与 `profile_memory=True` 会大幅拖慢 Python 算子派发；在小 batch Decode 下，原本微秒级发射被拉长数倍，时间线上会凭空冒出大片 GPU 气泡误导归因。工程上应坚持**两阶段采集**——先三项全关拿贴近真实的 GPU 时间线，锁定热点后再按需单独开启形状或栈回溯。对于 OS 线程调度、CUDA Graph 内部展开与跨卡 NCCL 细节，则需切换至 Nsight Systems。

---

## 四、系统级时间线剖析：Nsight Systems（`nsys`）

**Nsight Systems（`nsys`）** 是推理引擎与系统工程师日常投入产出比最高的主力工具。它以极低开销的 C++ 路径把 OS 线程调度、CUDA API、多 Stream、CUDA Graph 内部节点、NCCL 通信以及芯片硬件指标曲线对齐到纳秒级统一时间轴。

### 1. 面向 LLM 推理的关键采集策略

面向推理服务的推荐命令行组合如下（避免全生命周期录制生成数 GB 文件，同时保留 CUDA Graph 内部可视性）：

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

关键开关的工程意图：

- **`--capture-range=cudaProfilerApi` + `--capture-range-end=stop`**：将开关交由代码中的 `torch.cuda.profiler.start()` / `stop()`，跳过启动、权重加载、编译与图捕获，只截取稳态下 5–10 个 Prefill/Decode 步。
- **`--cuda-graph-trace=node`**：展开 CUDA Graph 内部每个 Kernel 节点的起止时间与核间空隙（默认 `graph` 模式折叠为单块）。因节点展开会略微放大重放开销，核对整图绝对耗时时建议切回 `graph` 模式复核。
- **`--gpu-metrics-device=all`**：在时间线上方叠加高频采样的 `SM Active`、`Tensor Active`、`DRAM Throughput` 与 `NVLink` 曲线，与下方具体 Kernel 垂直对齐即可秒级定位低效区段。
- **NVTX 业务标尺与按需 CPU 采样**：在 `scheduler_step`、`prepare_inputs`、`prefill_step`、`decode_step`、`layer_0/attn`、`sample_tokens` 处埋设 NVTX 区间；初查先关闭 `--sample` 与 `--cpuctxsw` 保持低开销，确认存在 CPU 空白后再打开定位热点函数或线程抢核。

### 2. 时间线诊断的四个核心切入点

1. **GPU 气泡的精确溯源**：放大任意空白段并垂直向上看 CPU 与 CUDA API 轨——若 CPU 忙于 Python 逻辑或锁等待直至空白结束才发 `cudaLaunchKernel`，属 **Host 发射滞后**；若命令早已入队但 GPU 停等 `cudaStreamWaitEvent` 或 `ncclKernel`，属 **依赖/通信等待**；若 CPU 线程处于 OS 睡眠态，排查进程间 IPC（如 ZMQ/SHM 往返）或 CPU 绑核争抢。
2. **CUDA Graph 形态与回退核查**：确认 Decode 步命中 `cudaGraphLaunch`；对分段图（Piecewise CUDA Graph），检查段间 Eager Attention 或元数据准备是否引入大段空隙。
3. **多卡通信重叠与慢卡（Straggler）定位**：多卡并行时上下对齐各 Rank 的 Compute Stream 与 NCCL Stream，直接度量 **Exposed Communication（暴露通信净时长）**；同时核对各卡进入同一 `AllReduce` / `All-to-All` 的起始时刻——若 7 张卡早已等待而 1 张卡晚到数毫秒（常见于 MoE 热专家倾斜、额外采样负载或单卡降频），表面漫长的通信实则是等待慢卡。
4. **意外内存分配与拷贝**：排查是否出现耗时的 `cudaMalloc`/`cudaFree`（缓存池未命中触发同步驱动分配）或分页内存（Pageable Memory）同步拷贝。

### 3. 性能影响与使用边界

常规配置下 `nsys` 对吞吐影响通常在个位数百分比以内；仅在开启 `--cuda-graph-trace=node` 叠加海量微秒小核，或高频开启 `--python-backtrace` / 全量 `osrt` 时开销明显上升。保持短窗口稳态录制与按需开启扩展项即可获得干净时间线。

---

## 五、单 Kernel 微架构剖析：Nsight Compute（`ncu`）

当 `nsys` 已将瓶颈收敛到少数耗时占比高且效率偏低的核心算子（如 PagedAttention、FlashMLA、量化 GEMM、Fused MoE 或融合 Norm）时，切入显微镜 **Nsight Compute（`ncu`）**，深入单次 Kernel 在 SM 内的指令流水、缓存行为与停顿周期。

### 1. Kernel Replay 机制与单算子剥离策略

因单次执行只能采集有限 PMU 计数器，`ncu` 通过 **Kernel Replay（内核重放）**保存目标 Kernel 的输入输出显存状态并连续重放数十次以汇总完整报告。这一机制带来两项硬约束：被测 Kernel 局部减速数十至数百倍，且多卡通信核或非幂等原地更新核在重放时极易触发 NCCL 超时或挂死。

因此，**标准工作流是“剥离单算子复现 + 精准过滤”**：依据 `nsys` 记录的准确输入 Shape、dtype 与布局写十几行独立复现脚本，再用 `ncu` 狙击 1 次 Launch（初查用 `--set roofline` 减少重放次数，深查再用 `--set full`）：

```bash
ncu \
  --set full \
  --kernel-name regex:"flash_fwd|cutlass.*gemm" \
  --launch-skip 5 \
  --launch-count 1 \
  -o kernel_report \
  python repro_single_op.py
```

若须在较大流程中局部过滤，可结合 `--nvtx --nvtx-include "decode_attn/"` 仅剖析指定区间。

### 2. 核心指标体系与逐层解读

面对 `ncu` 报告中的几十张图表，按**“SOL 定性 → Roofline 看余量 → Warp Stall 找病因 → Memory/Occupancy 验证细节”**四步阅读即可快速直击要害：

1. **GPU Speed of Light（SOL）——先判定瓶颈归属**：顶部的 **`Compute (SM) Throughput`** 与 **`Memory Throughput`** 是全局罗盘。一项偏高（> 60%–80%）说明主导瓶颈清晰（分别优化算术管线或访存字节）；**两项同时偏低（均 < 40%）**是最值得深挖的 **Latency-bound / 并行度不足**信号，表明硬件资源被浪费在停顿、同步或尾波上。
2. **Roofline 图表——度量与屋顶的垂直落差**：同时展示 HBM/L2/L1 带宽屋顶与各精度算力屋顶，直观确认算子位于拐点左/右侧及算子级优化的理论 Headroom。
3. **Warp State Statistics——停顿周期归因**：拆解平均每发射一条指令所耗周期的各类停顿原因：

| 核心 Warp Stall 指标 | 硬件含义 | 推理算子中的典型根因与信号 |
| --- | --- | --- |
| **`Stall Long Scoreboard`** | 等待长延迟操作返回，主要是 L2 / HBM 全局显存读取 | Decode KV Cache / 权重读取延迟未隐藏；缺少 `cp.async`/TMA 异步预取或活跃 Warp 不足 |
| **`Stall Short Scoreboard`** | 等待短延迟操作结果，常见为 Shared Memory 读取或短依赖链 | Shared Memory Bank Conflict 拉长延迟，或紧邻指令存在串行数据依赖 |
| **`Stall Wait` / `Stall Barrier`** | 等待执行依赖就绪，或在 `__syncthreads()` 等同 Block 其他 Warp | Block 内负载不均（部分 Warp 空等）或同步屏障过密 |
| **`Stall Math Pipe Throttle` / `MIO Throttle`** | 目标算术管线或内存指令队列（MIO）塞满 | Tensor Core 管线满载属健康饱和；`MIO` 过载常指向 Shared Memory 或 SFU（密集 Softmax `exp`）瓶颈 |
| **`Stall Drain` / `Stall LG Throttle`** | 等待全局访存指令队列空位（LG）或写回落盘（Drain） | 大量未向量化的窄位宽标量访存塞满队列 |
| **`Stall Not Selected`** | Warp 已就绪，仅因本周期调度器选中同 Sub-core 其他就绪 Warp | **健康信号**——并发 Warp 充足，延迟隐藏良好 |

4. **Memory Workload Analysis 与 Launch / Occupancy**：
   - **访存合并与 Bank Conflict**：重点核对 Global Load/Store 的 **L1/L2 命中率**与 **Sectors per Request**（GPU 以 32 B Sector 取数；步幅访存或离散页表读取会成倍放大有效扇区数，表现为“HBM 带宽拉满但有效吞吐很低”）；在 Shared Memory 视图核对是否存在 Bank Conflict（触发多 Wavefront 串行）。
   - **Occupancy 与负载不均**：对照 `Theoretical Occupancy`（受限于寄存器、SMEM 与 Block Size）与 `Achieved Occupancy`；若理论高而实测极低，多为 Grid Block 数过少触发尾波，或变长序列切分不均导致长尾拖累。

### 3. 测量失真与环境控制参数

解读 `ncu` 绝对时间与流量时须留意两项默认行为：
- **锁频策略（`--clock-control=base`）**：默认锁定基础频率消除睿频波动以保证前后对比严格可复现，副作用是报告 `Duration` 慢于真实运行耗时（查看贴近真实频率表现可设 `--clock-control=none`）。
- **缓存刷新（`--cache-control=all`）**：每次 Replay 前默认清空 L2 Cache 保证冷缓存公平性；若某热点小权重在真实流水线中本就常驻 L2，`ncu` 测得的 HBM 流量会偏保守。

---

## 六、LLM 推理性能分析的端到端方法论

将四层工具与前五章的系统优化手段串联起来，形成可稳定复用的排查闭环。

### 1. 自顶向下的漏斗式排查流程

始终遵循**从宏观到微观、先扫系统气泡再抠微架构细节**的顺序：越靠近漏斗顶部，改动投入产出比往往越高——砍掉一半 CPU Launch 气泡或一次隐式同步，通常远比把单个 Kernel 的微架构效率从 75% 抠到 85% 见效更快。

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

下表将六类高频推理症状映射到观测信号、底层根因与前五章对应的优化抓手：

| 典型现象 | 首选工具与关键观测信号 | 底层硬件与系统根因 | 优化方向（对应前序章节） |
| --- | --- | --- | --- |
| **小 Batch Decode TPOT 偏高，时间线充满间隙** | DCGM `GRACT` 低；`nsys` 见 GPU 轨大量微秒空洞，CPU 忙碌或现 `cudaStreamSynchronize` | Launch Overhead 压过短核耗时，或 `.item()` 等隐式同步打断异步流水 | 覆盖 Full / Piecewise CUDA Graph；清除前向与采样 Host 同步；异步输出拷贝（图编译篇） |
| **`nvidia-smi` 显示 100%，但服务吞吐远低于预期** | DCGM `GRACT` 高，但 `SMACT` 低或 `TENSO`/`DRAMA` 双低；`nsys` GPU Metrics 锁定低效段 | 网格过小触发尾波、未命中 Tensor Core，或大量低算术强度碎算子 | 合并碎算子与核内融合；核对维度对齐与精度；启用 Split-KV / FlashDecoding 提升并行度（算子/图编译篇） |
| **长上下文 Decode 延迟随长度陡增** | DCGM `DRAMA` 逼近上限；`nsys` 见 Attention 占比跃升；`ncu` 见 `Stall Long Scoreboard` 主导 | Attention 每步流式扫全量历史 KV Cache，HBM 读取量随上下文线性膨胀 | 启用 FP8/FP4 KV 量化、MLA/稀疏注意力、Prefix Caching 与 Split-KV（量化/算子篇） |
| **开启 FP8 量化后 Prefill TTFT 未如期接近减半** | `nsys` 见新增大量独立动态量化或布局转换核；`ncu` 见 GEMM 未命中 FP8 Tensor Core | 独立动态量化 HBM 往返与 Launch 抵消算力收益，或小形状仍在访存/发射区 | 将动态量化融合进 `RMSNorm`/`SwiGLU`；核对 GEMM 后端是否命中 FP8 内核（量化/图编译篇） |
| **多卡 TP 扩展效率随卡数增加骤降** | DCGM `NVLTX/RX` 尖峰；多卡 `nsys` 见 `AllReduce` 暴露占比大或各 Rank 进场错位 | 小包通信受固定延迟 $$\alpha$$ 主导、PCIe/ACS 拓扑降级或存在 Straggler 慢卡 | 启用 `AllReduce + RMSNorm` 融合、CustomAR/SymmMem/NVLS；核查 `PIX` 亲和与 ACS（通信篇） |
| **MoE 推理吞吐波动大、多卡利用率不均** | 多卡 `nsys` 见 `All-to-All` 前后大片空闲，各 Rank 的 Grouped GEMM 耗时差异明显 | 热专家路由倾斜引发 Straggler；通信与计算串行未重叠，或通信核抢占过多 SM | 启用 EPLB 负载均衡、DBO 双微批重叠或 SM100 MegaMoE，并限制通信 SM 配额（通信/算子篇） |

### 3. 工程实践中的常见测量陷阱

1. **混用“诊断数据”与“基准报告”**：带 PyTorch Profiler（尤其 `with_stack=True`）或 `nsys --cuda-graph-trace=node` 跑出的吞吐与 TPOT 不能作为最终验收数字，务必在纯净环境复测。
2. **在动态变长流量下对比两版改动**：连续批处理每步的 Prefill/Decode 混合比、前缀命中率与 Batch Size 实时波动；抓 Profile 对照改动前后须固定请求集、固定输出长度（`ignore_eos=True`）并在稳态取等长步窗。
3. **忽略冷启动与编译期污染**：首次运行混杂 Triton/Inductor 编译、cuBLAS 搜索与图捕获，未用 `wait`/`warmup` 或 `cudaProfilerApi` 切出窗口会导致统计严重失真。
4. **遗漏硬件外围状态**：动手剖析代码前先花十秒核查环境——用 `nvidia-smi -q -d CLOCK,PERFORMANCE` 确认未触发功耗墙（`SW Power Cap`）或温度墙（`HW Thermal Slowdown`）降频，用 `nvidia-smi topo -m` 确认未发生 NVLink/PCIe 拓扑错配。

---

## 七、总结与后续衔接

NVIDIA GPU 推理性能剖析是一套由粗到细、逐层证伪假设的实证体系：**DCGM** 以不足 1% 的代价给整卡算力、带宽与通信定性，**PyTorch Profiler** 与 **`nsys`** 把时间线气泡、隐式同步、CUDA Graph 形态与多卡 Straggler 精准锚定到代码与 Stream，**`ncu`** 则仅在剥离出的少数慢 Kernel 上打开 SM 微架构显微镜，配合纯净基准测时纪律形成完整优化闭环。

### 章节前后衔接

- **承接前序章节**：本章直接以[GPU 硬件架构、互联阶梯与性能模型]({% link _llm/gpu_architecture_and_perf_model.md %})建立的 SM、存储、Roofline 与 $$\alpha\text{-}\beta$$ 物理模型为指标语义底座，并为[低精度量化]({% link _llm/low_precision_quantization.md %})、[核心 GPU 算子]({% link _llm/llm_gpu_kernels.md %})、[推理图编译与 CUDA Graph]({% link _llm/llm_graph_compile_and_fusion.md %})以及[分布式通信与重叠优化]({% link _llm/gpu_cluster_topology_and_comm.md %})提供全套实证观测与归因工具。
- **衔接收官与训练章节**：
  - {% include book_ref.html id="tuning_cases" %}作为第三部分集大成收官章，直接沿用本章的漏斗排查法与测量纪律，完整复盘长上下文 Prefill、中低并发 Decode 与多卡 MoE/PD 分离三类端到端调优实战；
  - 第四部分{% include book_ref.html id="distributed_training" %}也将复用本章的 DCGM 与多卡 `nsys` 方法论进行千卡级 MFU 拆解与慢节点定位。

---

## 参考资料与版本边界

- **性能剖析工具链文档**：
  - NVIDIA Data Center GPU Manager (DCGM) Documentation（Profiling Metrics `GRACT`/`SMACT`/`SMOCC`/`TENSO`/`DRAMA`/`NVLTX`/`PCITX` 语义）
  - NVIDIA CUPTI、NVTX、Nsight Systems (`nsys`) 与 Nsight Compute (`ncu`) User Guides（PMU 采集、Kernel Replay 与 Warp Stall 指标定义）
  - PyTorch Profiler (Kineto) 文档与 Perfetto Trace 查看器
