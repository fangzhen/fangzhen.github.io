---
layout: post
title: "vLLM V1 架构与实现：大规模 MoE 分布式并行（跨引擎 DP 协同、Wide-EP、DBO 与弹性伸缩）"
tags: llm vllm architecture distributed-systems moe
date: 2026-11-24
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm (baseline: 0c81a0371) -->

## 跨引擎 MoE 分布式并行的整体视角

在[单引擎分布式并行篇]({% link _drafts/vllm_v1_distributed_single_engine.md %})中，唯一一个 `EngineCore` 做出调度决策，再把同一份 `SchedulerOutput` 广播下发给旗下的所有 Worker 共同执行。然而在部署具备上百个路由专家的大规模稀疏混合专家模型（MoE，例如 DeepSeek-V3 架构）时，Attention 与 MoE 两个子模块对并行维度的需求明显分叉：

- **Attention 与 KV Cache 倾向数据并行（DP）**：若把几十张 GPU 全部放入同一个 TP 组，单卡分得的注意力头数会过少（甚至退化为 KV 头复制），而且每层都需要跨机 AllReduce。将集群拆分为多个独立的 `EngineCore`（DP 副本），每个引擎使用较小的本地 TP 独立维护请求队列与 KV Cache，可以控制单引擎通信域规模并扩展并发吞吐。
- **MoE 路由专家倾向跨引擎大专家并行（Wide-EP）**：若每个 DP 副本都完整保存全部路由专家权重，单卡显存开销成倍放大，且单副本路由到单个专家的 token 批量偏小。把路由专家分散到跨 $\mathrm{DP} \times \mathrm{PCP} \times \mathrm{TP}$ 的全部 GPU 上，让多个 DP 引擎共享同一套分布式专家池，既分摊单卡权重显存，又汇聚多副本的 token 提升专家 GEMM 利用率。

按跨副本耦合程度，vLLM V1 中的多副本与 MoE 部署可分为四类形态：

1. **完全独立部署 / Dense 内置 DP**：普通稠密模型即便开启内置 DP 负载均衡，各引擎在启动期也会调用 `reconfigure_for_independent_dp_rank()` 独立运行，没有跨引擎前向锁步（Coordinator 仅聚合与转发队列统计）；把 MoE 部署为彼此独立的多个服务实例时，各实例同样互不锁步。
2. **单引擎内 EP（$\mathrm{DP}=1, \mathrm{TP}>1, \mathrm{EP}=\text{True}$）**：属于单 `EngineCore` 范畴，借助 Attention 结束后已存在的完整激活执行本地专家，再经 TP 归约合并，不涉及跨引擎协调。
3. **离线 SPMD 多引擎 MoE**：无须常驻 `DPCoordinator` 进程，但多个引擎在前向执行 MoE 层时仍须通过跨 DP 集合通信保持步调一致。
4. **在线多引擎跨 DP MoE（本文焦点）**：多个 `EngineCore` 各自调度不同的请求、持有独立的 KV Cache，但在进入跨 DP 专家层时必须按一致次序共同参与集合通信。需要注意，在基线 `0c81a0371` 中，内置多引擎 MoE DP 即使将 `enable_expert_parallel` 设为 `False`，仍会跨 DP 维度切分路由专家权重并参与跨引擎同步与通信。

```mermaid
flowchart TB
    subgraph Frontend["接入层与跨引擎控制面"]
        direction LR
        IntClient["Internal / Hybrid LB<br/>DPLBAsyncMPClient<br/>按队列与 KV 压力选路"]
        ExtGW["External LB<br/>外部网关 + DPAsyncMPClient<br/>路由在 vLLM 之外完成"]
        Coord["DPCoordinator<br/>Wave 唤醒广播；仅 Internal/Hybrid 汇聚统计"]
        IntClient <-->|"XPUB/XSUB 统计与波次"| Coord
    end

    subgraph Engines["多 EngineCore 独立调度层（DP = 2）"]
        EC0["DPEngineCoreProc (DP 0)<br/>独立 Scheduler + KV Cache<br/>请求集 A（例：5 物理 token 行）"]
        EC1["DPEngineCoreProc (DP 1)<br/>独立 Scheduler + KV Cache<br/>请求集 B（例：8 物理 token 行或 0）"]
        EC0 <-->|"CPU Gloo dp_group<br/>第 1 步及每 16 步完成与暂停共识"| EC1
    end

    subgraph Workers["Worker 数据面（4 卡教学例：DP=2, TP=2, EP=4）"]
        subgraph DP0W["DP 0 本地 Attention 域（TP 组 [0, 1]）"]
            R0["Rank 0 (DP 0, TP 0)<br/>本地专家 E0..E1"]
            R1["Rank 1 (DP 0, TP 1)<br/>本地专家 E2..E3"]
        end
        subgraph DP1W["DP 1 本地 Attention 域（TP 组 [2, 3]）"]
            R2["Rank 2 (DP 1, TP 0)<br/>本地专家 E4..E5"]
            R3["Rank 3 (DP 1, TP 1)<br/>本地专家 E6..E7"]
        end
        DP0W <-->|"EP 组 [0, 1, 2, 3]：MoE 通信<br/>DP 组 [0,2]/[1,3]：每步元信息协商"| DP1W
    end

    IntClient -.->|"内置选路"| EC0
    IntClient -.->|"内置选路"| EC1
    ExtGW -.->|"直达对应 rank"| EC0
    ExtGW -.->|"直达对应 rank"| EC1
    Coord -.->|"START_DP_WAVE"| EC0
    Coord -.->|"START_DP_WAVE"| EC1
    EC0 --> DP0W
    EC1 --> DP1W
```

为让后续的协调协议、张量切分与优化分支都有具体落点，全文采用一组最小 4 卡拓扑作为教学主例：**$\mathrm{DP}=2, \mathrm{TP}=2, \mathrm{PP}=\mathrm{PCP}=1$**（共 4 个 Worker：DP 0 含 Rank 0、Rank 1，DP 1 含 Rank 2、Rank 3，合并构成 $N_{\mathrm{EP}}=4$ 的专家组）。该拓扑用于推演机制与维度变化，不代表某一特定模型或后端的默认生产配置。

---

## 一、多引擎请求路由与跨 DP 步调锁步 {#moe-dp-lockstep}

当两个 `EngineCore` 各自接收不同请求时，核心工程问题随之出现：若 DP 0 收到请求开始前向，而 DP 1 队列为空没有进入前向，DP 0 走到第一层 MoE 的跨引擎集合通信时就会因缺少对端参与而阻塞。vLLM V1 通过**接入层选路**、**Coordinator 波次唤醒**与**Worker 逐步元信息协商**三层机制化解这一问题。

### 1. 三种请求负载均衡模式与路由打分

请求路由与前向锁步是两件独立的事情。`EngineCoreClient.make_async_mp_client`（`vllm/v1/engine/core_client.py`）依据 `data_parallel_external_lb` 与 `data_parallel_hybrid_lb` 映射到三种接入形态（`local_engines_only = external_lb or hybrid_lb`）：

| 维度 | Internal LB（纯内部） | Hybrid LB（混合） | External LB（纯外部） |
| --- | --- | --- | --- |
| **Client 实现** | `DPLBAsyncMPClient` | `DPLBAsyncMPClient`（每节点前端） | `DPAsyncMPClient`（每 DP rank 前端） |
| **管理的引擎范围** | 全局全部 `dp_size` 个引擎 | 本节点 `[dp_rank, dp_rank + dp_local_size)` | 仅本地单个引擎 `[dp_rank]` |
| **请求分发职责** | vLLM 前端统一分发 | 外部网关跨节点分发，节点内由前端二级分发 | 外部网关直达具体 DP rank |
| **队列统计上报（`publish_dp_lb_stats`）** | 开启 | 开启（前端按本地范围切片） | 关闭 |
| **Elastic EP / Fault Tolerance** | 支持 Elastic EP；不支持 FT | 二者均不支持 | 二者均支持 |

在 Internal LB 与 Hybrid LB 下，`DPLBAsyncMPClient.get_core_engine_for_request()` 先处理短路规则（同 `request_id` 的流式会话亲和、显式指定 `data_parallel_rank` 或 late-interaction pooling 路由），随后从轮转起点 `self.eng_start_index` 扫描候选引擎并计算负载分。设 Coordinator 最近推送的第 $i$ 号引擎状态为 `(waiting, running, kv_cache_usage)`，本前端本地记录的在途请求数为 `inflight`，前端并发进程数为 `client_count`：

$$
\text{score}_{\text{base}} = \max\!\left(\text{client\_count} \times \text{inflight},\; \text{waiting} + \text{running}\right)
$$

$$
\text{score} = \text{score}_{\text{base}} + \text{waiting} \times 6.0 \times \max\!\left(0.0,\; \text{kv\_cache\_usage} - 0.5\right)
$$

该打分机制包含两项工程考量：
- **KV 水位拥塞避让**：一旦引擎出现排队（`waiting > 0`）且 KV 使用率高于 $50\%$，惩罚项随使用率线性上升（满载时最高附加 $3 \times \text{waiting}$），引导新请求流向 KV 余量更充裕的引擎。
- **节流快照与本地乐观记账**：Coordinator 在队列统计发生变化时按默认最小间隔 `100ms`（`min_stats_update_interval_ms`）节流发布聚合快照（无变化时回落到 `5s` 刷新一次）。每次选定最低分引擎后，前端立即乐观递增本地缓存的 `waiting` 与 `engine_inflight`；下界 `client_count * inflight` 确保即便下一次周期快照覆盖了本地计数，短时突发流量仍能近似打散。

> **External LB 与前向协调的边界**：External LB 仅将**请求路由**与队列统计移出 vLLM，底层共享专家池依然跨 DP 耦合。因此 `VllmConfig.needs_dp_coordinator`（`vllm/config/vllm.py`）规定：只要在线部署 `dp_size > 1` 且模型为 MoE，即使在 External LB 模式下仍须启动 `DPCoordinator` 负责 wave 唤醒与暂停协调，各引擎依然运行 `DPEngineCoreProc`。非 MoE 模型则禁止开启 `--data-parallel-external-lb`，直接部署完全独立的 vLLM 实例即可。

### 2. `DPCoordinator` 与 `DPEngineCoreProc` 的 Wave 唤醒协议

为协调“部分引擎忙碌、其余引擎空闲”的启动与休眠边界，所有 `DPEngineCoreProc` 与 `DPCoordinatorProc`（`vllm/v1/engine/coordinator.py`、`vllm/v1/engine/core.py`）共同维护单调递增的波次号 `current_wave` 与全局运行态 `engines_running`：

- 全部引擎均无未完成请求时，`engines_running = False`，各 `DPEngineCoreProc` 阻塞在输入队列上，避免 GPU 空转。
- 任意引擎（例如 DP 0）收到新请求后，由该实际接单的引擎上报 `start_wave`，经 `DPCoordinator` 向其余引擎广播 `START_DP_WAVE`；空闲引擎（例如 DP 1）被唤醒后在主循环中执行 `execute_dummy_batch()`，陪伴忙碌引擎共同穿越每一层 MoE 通信，直到全局确认所有请求结束再集体退回休眠。

```mermaid
sequenceDiagram
    participant C as Client / 外部 LB
    participant CO as DPCoordinator (ZMQ)
    participant E0 as DPEngineCoreProc (DP 0)
    participant E1 as DPEngineCoreProc (DP 1, 空闲)

    Note over E0,E1: 初始休眠：engines_running = False, current_wave = W
    C->>E0: add_request(req, current_wave=W)
    Note over E0: 置 engines_running = True
    E0->>CO: PUSH EngineCoreOutputs(start_wave=W)
    CO-->>E1: XPUB START_DP_WAVE(wave=W, exclude=0)
    Note over E1: input_thread 唤醒主循环<br/>置 engines_running = True

    loop 每步前向（step_counter = 1, 2, ...）
        par 数据面步调一致（Worker 另在每步入口用 DP 组协商执行形态）
            E0->>E0: 调度并执行真实 Batch
        and
            E1->>E1: 无真实请求 → execute_dummy_batch()
        end
        Note over E0,E1: 控制面同步（第 1 步及默认每 16 步）：<br/>EngineCore CPU Gloo dp_group AllReduce([has_unfinished, pending_pause])
    end

    Note over E0,E1: 周期同步确认全员无未完成请求 → engines_running = False
    E0->>CO: rank 0 上报 EngineCoreOutputs(wave_complete=W)
    Note over E0,E1: 各引擎 current_wave = W + 1, step_counter = 0
    CO-->>C: XPUB (None, current_wave=W+1, engines_running=False)
```

该协议包含四项实现细节：
1. **EngineCore 独立的 CPU Gloo 组**：`DPEngineCoreProc._init_data_parallel()` 经 `stateless_init_dp_group()` 在各 EngineCore 进程之间创建 CPU Gloo 组 `self.dp_group`。该控制面通信组与下文 **Worker 逐步元信息协商组**分属不同进程层级与时间尺度。
2. **波次第 1 步与周期性完成同步**：`DPEngineCoreProc._has_global_unfinished_reqs()` 仅在 `step_counter == 1` 或 `step_counter % dp_sync_interval == 0`（默认 `dp_sync_interval = 16`）时做跨 DP 同步，其余步默认继续步进。第 1 步强制同步让空闲期触发引擎暂停只需 1 个 dummy step 即可达成共识；相应地，波次末尾所有请求结束后，全体引擎最多多执行不足一个周期的 dummy batch 才会集体退出波次。
3. **两阶段合并暂停共识**：`ParallelConfig.sync_dp_state()` 用单次 2 元素 `int32` 张量 `[int(has_unfinished), int(pending_pause)]` 的 CPU `SUM` AllReduce 同时判定活跃状态与暂停共识——只要仍有引擎存在未完成请求，或仅部分引擎进入 `pending_pause`（`pause_count % dp_size != 0`），全体继续步进；一旦达成 `pause_count == dp_size`，所有引擎同步置 `ignore_start_dp_wave = True` 拦截在途唤醒消息，进入暂停态。
4. **空闲引擎的 Dummy Batch 构造**：`Worker.execute_dummy_batch()` 调用 `model_runner._dummy_run(num_tokens=uniform_decode_query_len or 1, ...)`，通常送入至少 1 个合成 token（投机解码时按 query 长度），保证能完整走过 Attention 与 MoE 集合通信。配置 `VLLM_RANDOMIZE_DP_DUMMY_INPUTS` 时会随机化合成 `input_ids`，避免全 0 输入集中命中同一专家。

### 3. Worker 逐步元信息协商与 Padding 策略

即便所有 DP 引擎进入了同一执行步，各引擎本地的批次形态仍存在显著差异：DP 0 可能处理 256 个 Prefill token，DP 1 只有 4 个 Decode 请求甚至 1 个 dummy token。如果两个引擎各自选用了不同的执行模式（例如一方 Eager、一方 FULL CUDA Graph，或一方拆微批、一方不拆），跨 DP 集合通信就会因算子次序或形状不一致而失败。

因此，**Worker 逐步协商的不是请求内容，而是这一步共同遵守的执行描述（执行模式、微批开关与张量形状元数据）**。在 V2 `GPUModelRunner`（`vllm/v1/worker/gpu/dp_utils.py::sync_cudagraph_and_dp_padding`）中，所有 Worker 在每步前向入口通过 `get_dp_group().cpu_all_reduce_()` 一次性交换一张 `7 × dp_size` 的 CPU `int32` 表（正常跨 DP 路径固定走 CPU Gloo，免去 GPU→CPU 同步），汇总三类决议：

- **各 rank 物理 token 行数与请求上限**：汇总每个 DP rank 的实际输入行数 `num_tokens_across_dp` 与最大请求数 `num_reqs`；若全员为 0 则直接跳过前向。
- **执行模式与图形状参数**：图模式取全局最小交集（`NONE < PIECEWISE < FULL`），任一 rank 要求 Eager 则全员回退 Eager；同步全员一致的 `uniform_token_count` 与 Decode `max_query_len`，用于匹配统一或变长 Decode CUDA Graph；另同步 `allow_skip_drafts` 投票以决定投机解码是否集体跳过 drafting。
- **Microbatching（DBO）准入投票**：仅当全员 `allow_ubatching == 1` 且各 rank 中的最小 token 数满足 DBO 阈值时，才集体进入微批路径。

协商结果封装为不可变的 `DPSyncState`（可在同一步的后续子前向复用，如投机解码 drafter prefill），并按三种执行态决定各 rank 的张量行数与填充方式：

1. **命中 CUDA Graph 捕获桶**：全体 DP rank（含 dummy rank）统一向上填充到共同选中的捕获桶大小 `synced_desc.num_tokens`，使图回放与固定容量通信核的输入形状一致。
2. **开启 Microbatching 但回退至 Eager**（例如某 rank 的第二微批为空、放弃微批 FULL CUDA Graph）：不按图捕获桶填充，而是把各 rank 的执行行数统一对齐到全局最大 token 数 `max(num_tokens_across_dp)`，使双微批切分与跨 DP 通信保持对齐。
3. **无 Microbatching 的 Eager 路径**：保留各 rank 各自原有的异构行数（例如 `[5, 8]` 或 `[512, 1]`），通过 `DPMetadata.num_tokens_across_dp_cpu`（`vllm/forward_context.py`）把每个 rank 的精确切片长度传给后续 MoE 通信算子。

> **区分普通填充、全 Dummy 与真实 Token 上限**：填充对齐会引入无效行，vLLM V1 按用途区分三类信号——`ForwardContext.is_padding`（V1 与 V2 Runner 均有维护）供部分专用 MoE/megamoe 内核屏蔽填充行的专家路由与权重，并非所有下游算子逐行跳过计算的通用掩码；全 dummy 批次由引擎层的 dummy 路径显式标记；EPLB 负载统计等组件则通过显式传入真实 token 上限与 dummy 标志来剔除无效负载。

<details markdown="1">
<summary>补充：V1 Legacy Runner 与 V2 GPUModelRunner 逐步同步的差异</summary>

V1 Legacy Runner（`vllm/v1/worker/dp_utils.py::coordinate_batch_across_dp`）与 V2 Runner 在以下四点存在实现差异：

1. **通信后端**：V1 在 CUDA 上默认走设备组（NCCL），配置 `disable_nccl_for_dp_synchronization=True`（开启 `async_scheduling` 时默认置位）时切换 CPU Gloo；V2 正常跨 DP 路径固定走 CPU Gloo。
2. **同步字段**：V1 同步 `4 × dp_size`（原始 token 数、填充 token 数、微批投票、图模式），不含 V2 的 `uniform_token_count`、`max_query_len`、`num_reqs` 与 `allow_skip_drafts`。
3. **尾部空微批处理**：V1 在 `(padded_max // num_ubatches) * (num_ubatches - 1) >= orig_min` 时直接否决微批；V2 在 `2 * min_tokens < ubatch_desc.num_tokens` 时仅放弃微批 FULL CUDA Graph、回退至 Eager 微批。
4. **状态复用**：V2 可将协商生成的 `DPSyncState` 复用至同一步的后续子前向，省去重复的跨 DP AllReduce。

</details>

---

## 二、FusedMoE 管线、Wide-EP、MoE SP 与 All-to-All 后端 {#moe-ep-sp}

步前协商完成后，每个 Worker 独立跑完各自的本地 Attention，接着同一 PP Stage 内的所有 rank 共同进入 MoE 层。理解 vLLM V1 的 MoE 执行，关键在于把**EP 组、专家放置、通信器与层内内核**拆成四层，并沿着一个 token 看清它怎样去到专家再回到源卡。

### 1. 专家放置与通信条件的四层解耦

vLLM V1 将并行建组、权重放置与通信器开关解耦为四个独立层次：

1. **EP 进程组构建**（`vllm/distributed/parallel_state.py`）：对 MoE 模型，固定 `(ExternalDP, PP)` 后始终构建 `_EP` 进程组，规模为：
   $$
   N_{\mathrm{EP}} = \mathrm{DP} \times \mathrm{PCP} \times \mathrm{TP}
   $$
   组内线性编号为 `dp_rank * PCP * TP + pcp_rank * TP + tp_rank`。`_EP` 组只定义通信域，不单独决定权重切分方式。
2. **专家放置模式**（`vllm/model_executor/layers/fused_moe/config.py::FusedMoEParallelConfig`）：将 `(DP, PCP, TP)` 展平为 $N = N_{\mathrm{EP}}$ 后，由 `use_ep = enable_expert_parallel and (N > 1)` 决定路由专家放置（Attention 侧的本地 TP 切分保持不变）：
   - **`use_ep = False`（专家内展平分片）**：每张卡持有全部路由专家 ID，每个路由专家的中间隐藏维按 $N$ 等分；
   - **`use_ep = True`（专家并行放置）**：按 `expert_map`（默认 `linear` 连续分配，余数专家依次分给前 $E \bmod N$ 个 rank）把完整路由专家分散到各卡，非本地专家记为 `-1`。
3. **全局 All-to-All 通信器初始化**（`ParallelConfig.use_all2all`）：当且仅当满足 `DP > 1 or use_sequence_parallel_moe or (enable_expert_parallel and PCP > 1)` 时，在 `_EP` 组的 `CudaCommunicator` 上实例化 `All2AllManagerBase`。
4. **层内 A2A Prepare/Finalize 启用**（`FusedMoEParallelConfig.use_all2all_kernels`）：要求 `use_ep and (dp_size > 1 or pcp_size > 1 or is_sequence_parallel)`。特例是 `all2all_backend == "passthrough"`，在匹配 FlashInfer MoE-EP megakernel 时有专用自动绑定判定，纯 TP 下也可启用。

四层条件组合成四种常见运行形态：

| 典型配置 | `use_ep` | `use_all2all` | `use_all2all_kernels` | 专家放置与实际通信行为 |
| --- | --- | --- | --- | --- |
| `DP > 1, EP = False` | `False` | `True` | `False` | 每卡存全部路由专家的 $1/N_{\mathrm{EP}}$ 切片；跨 DP 聚合输入激活、本地计算、归约回源 |
| `TP > 1, DP = PCP = 1, EP = True` | `True` | `False` | `False` | 单引擎内 EP：直接消费 Attention 结束后的全量激活算本地专家，末尾做 TP AllReduce（`passthrough` 除外） |
| `DP > 1, EP = True`（默认后端） | `True` | `True` | `True` | `AgRsAll2AllManager` 执行变长 `all_gatherv` → 本地筛选计算 → `reduce_scatterv` 回源 |
| `DP > 1, EP = True`（定向 A2A 后端） | `True` | `True` | `True` | 按 top-$k$ 路由向命中专家所在 rank 定向 `dispatch` / `combine` |

### 2. `FusedMoEKernel` 三阶段模块化管线

为了把多种量化格式、硬件专家 GEMM 内核与跨卡通信后端解耦，vLLM V1 在 `vllm/model_executor/layers/fused_moe/modular_kernel.py` 中将 MoE 计算抽象为 **`FusedMoEKernel(prepare_finalize, experts)`**（外层由 `MoERunner` 驱动，具体实现分路由在外侧的 `Modular` 与内核内置路由的 `Monolithic`）。以 `FusedMoEKernelModularImpl.apply()` 为例，单层 MoE 沿三阶段流动：

```mermaid
flowchart LR
    In["输入激活 hidden_states<br/>（MoE SP 下为本卡分片）"] --> Router["Router.select_experts()<br/>产出 topk_ids, topk_weights"]
    Router --> Prep["① _prepare (PrepareAndFinalize)<br/>可选激活量化 + 跨 EP rank dispatch<br/>产出本地激活与 ExpertTokensMetadata"]
    Prep --> Gemm["② _fused_experts (FusedMoEExperts)<br/>按专家分组排列 → w13 GEMM → 激活<br/>→ w2 GEMM"]
    Gemm --> Fin["③ _finalize (PrepareAndFinalize)<br/>top-k 加权归约 + combine 回源 rank"]
    In -.->|"直接消费源 rank 激活"| Shared["SharedExperts MLP<br/>可串行、辅流并发或与异步阶段重叠"]
    Fin --> Add["routed + shared 输出相加"]
    Shared --> Add
```

两项核心接口抽象决定了通信与计算内核能否配对：
- **激活布局协议（`FusedMoEActivationFormat`）**：`Standard` 为变长二维布局 `[M, H]`，按实际命中的 token 行紧凑排布，适配 Prefill 与变长后端（如 AG/RS、DeepEP HT）；`BatchedExperts` 为固定容量三维布局 `[E_local, capacity, H]` 加每专家有效计数，形状静态，适合低延迟解码与 CUDA Graph（如 DeepEP LL、`nixl_ep`）。`FusedMoEKernel` 初始化时会强制校验两端布局一致。
- **Top-$k$ 加权归约时机（`TopKWeightAndReduce`）**：不同后端在何时用路由权重加权合并 $k$ 个专家输出存在差异，代码解耦为三类：`NoOP`（专家算子内部已完成加权）、本地显式归约（如 AG/RS、DeepEP HT 在 combine 前本地加权），或 `Delegate`（把权重交给 combine 通信核在回传聚合阶段融合完成，如 DeepEP LL）。独立 Shared Experts MLP 通常直接消费源 rank 的激活，不经路由专家 dispatch。

### 3. MoE Sequence Parallel（MoE SP）端到端张量追踪

在跨 DP 的 Wide-EP 部署中，只要满足 $\mathrm{DP} > 1$、$\mathrm{TP} > 1$、`enable_expert_parallel=True` 且 `all2all_backend` 在白名单内（含默认 `allgather_reducescatter`、`deepep_*`、`flashinfer_nvlink_one_sided`、`mori_*`、`nixl_ep`、`passthrough`），`ParallelConfig.use_sequence_parallel_moe` 即自动开启。

为什么跨 DP + TP 的 Wide-EP 需要 MoE SP？回到 4 卡教学主例（`DP=2, TP=2, EP=4`）：若关闭 MoE SP，DP 0 内的 Rank 0 与 Rank 1 在 Attention 末尾做完 TP AllReduce 后，各自都持有同一份完整的源 token 副本；继续以 EP 组面向全部 rank 做路由和定向 All-to-All 时，同一份源 token 会由同一 DP 组内的每个 TP rank 重复执行路由与发送，带来 $\mathrm{TP}$ 倍冗余计算与跨卡流量。开启 MoE SP 后，系统在 Attention 输出处跳过 AllReduce，改用 **补齐 + TP `reduce_scatter(dim=0)`** 将 token 沿序列维切分到各 TP rank，确保**每个真实 token 只从一个 TP rank 进入 EP 路由**（它选中的 top-$k$ 专家仍可能分布在多个目标 rank）。

以 `DeepseekV2DecoderLayer`（直连 SP 路径要求 `PP = 1` 且该层为 MoE 层，`vllm/model_executor/models/deepseek_v2.py`）为例，在**允许跨 DP 保留异构行数的执行路径（例如无 DBO 的 Eager 模式）**下，追踪 **DP 0 进入 Attention 为 $T_0 = 5$ 个物理 token 行、DP 1 为 $T_1 = 8$ 个物理 token 行**（隐藏维 $H$、选 top-$k$ 专家）的张量形状变化（若命中 CUDA Graph 桶或 DBO，步前协商会先对齐各 DP rank 的执行行数）：

| 执行阶段 | Rank 0 (DP0, TP0) | Rank 1 (DP0, TP1) | Rank 2 (DP1, TP0) | Rank 3 (DP1, TP1) | 关键动作与意义 |
| --- | --- | --- | --- | --- | --- |
| Attention 输入 | `[5, H]` | `[5, H]` | `[8, H]` | `[8, H]` | 同 DP 组内 TP 持有相同源激活 |
| `o_proj` 输出（`reduce_results=False`） | `[5, H]` | `[5, H]` | `[8, H]` | `[8, H]` | 跳过 TP AllReduce，保留各卡部分和 |
| 沿 token 维补齐 `(-T) % TP` | `[6, H]` | `[6, H]` | `[8, H]` | `[8, H]` | DP 0 补 1 行，DP 1 补 0 行 |
| TP `reduce_scatter(dim=0)` | `[3, H]` | `[3, H]` | `[4, H]` | `[4, H]` | 同步切分 `residual`；`sp_local_sizes = [3, 3, 4, 4]` |
| Router 输出 `topk_ids/weights` | `[3, k]` | `[3, k]` | `[4, k]` | `[4, k]` | 每个真实 token 仅从 1 个 TP rank 路由 |
| EP Dispatch（以 AG/RS 为例） | `[14, H]` | `[14, H]` | `[14, H]` | `[14, H]` | 沿 EP 组收集 14 行（含 1 补齐行）；定向 A2A 仅收命中行 |
| EP Combine 后（`DeepseekV2MoE` 返回） | `[3, H]` | `[3, H]` | `[4, H]` | `[4, H]` | Shared MLP（复制权重、无 TP 通信）在本地分片上相加 |
| 下一 SP 层 `input_layernorm` + TP `all_gather` | `[6, H]` → `[5, H]` | `[6, H]` → `[5, H]` | `[8, H]` → `[8, H]` | `[8, H]` → `[8, H]` | **延迟恢复**：只 gather `hidden_states` 并截断，`residual` 保持分片 |
| 离开 SP 区域 / 最终 norm 前 | `[5, H]` + `[5, H]` | `[5, H]` + `[5, H]` | `[8, H]` + `[8, H]` | `[8, H]` + `[8, H]` | 合并 `[hidden_states, residual]` 一次 TP `all_gather` 还原 |

该接线包含两项实用设计：
- **跨层延迟恢复**：连续的 MoE SP 层之间不会立即还原全量激活，而是先在分片态执行下一层 `input_layernorm`，仅对归一化后的 `hidden_states` 做 `all_gather(dim=0)` 喂给 Attention，`residual` 全程保持分片，直到离开 SP 区域再统一恢复。
- **模块内回退路径**：当 `PP > 1` 等条件不满足 `DeepseekV2DecoderLayer` 的直连前提时，`DeepseekV2MoE` 模块内部另有一条本地分块（chunk）→ EP 执行 → TP `all_gather` 的回退路径；跨层直连优化本身仅限 `PP = 1` 的 MoE 层，不能泛化为任意 PP 组合皆可直连。

### 4. 代表性 All-to-All 后端范式与选型取舍

跨卡通信由 `CudaCommunicator` 构造的 `All2AllManagerBase`（`vllm/distributed/device_communicators/all2all.py`）与 `all2all_utils.py::maybe_make_prepare_finalize()` 共同绑定，核心分为两类通信范式：

1. **默认非定向全收集：`allgather_reducescatter`**（对应 `AgRsAll2AllManager`；旧配置项 `naive` 与 `pplx` 在校验期统一改写为此后端）：
   - **机制**：使用变长 `all_gatherv(dim=0)` 在通信组内收集全部 token 与路由表，各卡仅计算命中本地专家的部分并做本地 top-$k$ 加权，再用 `reduce_scatterv(dim=0)` 归约回源 rank。启用 MoE SP 时走 `_EP` 组；非 SP 且 `DP > 1` 时通常走 `_DP` 组（存在 PCP 等特例）。
   - **取舍**：通用性强、支持 CUDA Graph 且不挑互联硬件，但全组聚合流量随 EP 规模与活跃 token 总数增长，在较大 EP 规模下容易成为互联瓶颈。
2. **定向点对点 All-to-All：以 DeepEP 双模式为代表**：
   - **`deepep_high_throughput`（高吞吐变长模式）**：采用 `Standard` 变长二维布局，先统计路由分布再仅把 token 发送给命中的专家 rank，显著压缩无关流量，适合 Prefill 或大批量混合负载；**在基线 `0c81a0371` 中，`DP > 1` 时禁用 CUDA Graph**（`cudagraph_mode` 强制置为 `NONE`）。
   - **`deepep_low_latency`（低延迟固定容量模式）**：采用 `BatchedExperts` 固定容量三维布局，基于低延迟单边原语执行 `low_latency_dispatch`（支持 FP8 压缩传输）与融合 top-$k$ 加权的 `low_latency_combine`，支持受配置约束的 CUDA Graph 路径，适合小批量低延迟 Decode。
   - **部署级静态选型**：`deepep_high_throughput` 与 `deepep_low_latency` 是启动期静态配置，不会按单个请求或单个 step 自动切换。在结合 PD 分离部署时，可将 P 池配置为高吞吐后端、D 池配置为低延迟后端作为一种条件性组合方案。

<details markdown="1">
<summary>补充：基线 0c81a0371 中其余 All-to-All 后端谱系</summary>

| `all2all_backend` 值 | 对应 Manager / 特征 | 适用场景与关键约束 |
| --- | --- | --- |
| `deepep_v2` | `DeepEPV2All2AllManager`（基于 `ElasticBuffer` / NCCL GIN） | 支持 MoE SP，非 `enforce_eager` 时允许 CUDA Graph |
| `flashinfer_nvlink_one_sided` | `FlashInferNVLinkOneSidedManager`（NVLink 单边 EP 封装） | 支持 MoE SP |
| `flashinfer_nvlink_two_sided`（旧别名 `flashinfer_all2allv`） | `FlashInferNVLinkTwoSidedManager`（`MnnvlMoe` 双边交换） | 不在 MoE SP 白名单 |
| `mori_high_throughput` / `mori_low_latency` | `MoriAll2AllManager`（AMD ROCm 定向 A2A，支持 FP8/MXFP4） | 支持 MoE SP；单机 `IntraNode`，跨机区分 `InterNodeV1` 与 `InterNodeV1LL` |
| `nixl_ep` | `NixlEPAll2AllManager`（`BatchedExperts` 布局） | 支持 MoE SP、CUDA Graph、DBO、Elastic EP（可复用 MoE 内核）与 Fault Tolerance |
| `moonep` | `MoonEPAll2AllManager`（配合动态冗余专家） | 强制 eager-only（禁用 CUDA Graph），不在 MoE SP 白名单 |
| `passthrough`（内部自动绑定） | `PassThroughAll2AllManager`（空壳占位） | 匹配 FlashInfer MoE-EP megakernel 时自动绑定，由 megakernel 内部完成 dispatch/combine |

</details>

---

## 三、通信重叠、负载均衡与弹性伸缩三大分支 {#moe-opt-ops}

打通跨 DP 锁步与 Wide-EP 通信后，大规模 MoE 在生产中还会面对三类不同的瓶颈：**跨卡 All-to-All 通信拉长单步耗时**、**热门专家负载偏斜拖慢整步**，以及**潮汐流量下的计划内节点扩缩**。vLLM V1 分别提供 **DBO**、**EPLB** 和 **Elastic EP** 三个独立分支来应对（其中 Elastic EP 依赖 EPLB，其余可按需组合）。

### 1. DBO（Dual-Batch Overlap）：单步双微批计算与通信重叠

在 Wide-EP 中，若单步内所有 token 同步等待整批 dispatch 完成再跑专家 GEMM、等整批 combine 完成再进下一层，计算与网络通信就会串行排队。**DBO**（`enable_dbo=True`，`num_ubatches = 2`）在 Worker 前向内部把**单次调度步的输入切分为两个微批（`U0` 与 `U1`）**，借助双线程单发射与双流/异步接收钩子交替推进：当一个微批发起跨卡通信后立即让出 CPU 发射权，切换去发射另一个微批的本地计算，争取在 GPU 上掩盖通信耗时。

以采用异步接收钩子的后端（如 `deepep_low_latency` 与 `nixl_ep`，对应 `modular_kernel.py` 的 `prepare_async` / `finalize_async` 路径）为例，下面展示单个 MoE 层内 **CPU 单线程交替发射与钩子交接的示意图**：注意 `dbo_register_recv_hook(hook)` 并非把钩子存在当前微批，而是**挂到对端微批的 `UBatchContext` 上**，由对端在进入自己的下一次通信前通过 `dbo_maybe_run_recv_hook()` 代为触发。

```mermaid
sequenceDiagram
    participant U0 as U0 线程（CPU 发射）
    participant U1 as U1 线程（CPU 发射）
    participant GPU as GPU 计算流 / 异步 A2A

    Note over U0,U1: 同一时刻仅一个线程持 CPU 发射权；以下为异步 recv_hook 后端示意
    U0->>GPU: 发射 U0 Attention + Router + prepare_async (U0 Dispatch)
    Note over U0,U1: U0 调用 dbo_register_recv_hook(U0_disp_hook) 挂入 U1 上下文 → dbo_yield()
    U1->>GPU: 发射 U1 Attention + Router
    U1->>GPU: dbo_maybe_run_recv_hook() 触发 U0_disp_hook；发射 U1 Dispatch
    Note over U1,U0: U1 将 U1_disp_hook 挂入 U0 上下文 → dbo_yield()
    U0->>GPU: U0 receiver() 取回激活 + 发射 U0 本地专家 GEMM
    U0->>GPU: dbo_maybe_run_recv_hook() 触发 U1_disp_hook；发射 U0 Combine
    Note over U0,U1: U0 将 U0_comb_hook 挂入 U1 上下文 → dbo_yield()
    U1->>GPU: U1 receiver() 取回激活 + 发射 U1 本地专家 GEMM
    U1->>GPU: dbo_maybe_run_recv_hook() 触发 U0_comb_hook；发射 U1 Combine
    Note over U1,U0: U1 将 U1_comb_hook 挂入 U0 上下文 → dbo_yield()
    U0->>GPU: U0 receiver() 汇合结果，进入下一层（U1_comb_hook 留待后续触发）
```

> **发射交错不等于 GPU 自动完全重叠**：上图刻画的是 CPU 侧双线程通过 `threading.Event` 交接发射权的先后次序；GPU 上计算与通信实际重叠的程度，取决于底层异步 A2A 原语是否真正异步非阻塞、流间事件同步点以及两微批的计算/通信耗时比例。对于 `deepep_high_throughput` 等同步核阻塞路径，代码改用 `dbo_yield_and_switch_from_compute_to_comm()` 搭配 CUDA Event 在 compute stream 与 comm stream 之间显式交接。

DBO 的工程定位与约束如下：
- **与 PP `batch_queue` 处于不同层级**：PP `batch_queue` 位于 `EngineCore` 调度层，通过连续调度多个独立批次维持多步在途；DBO 位于 Worker 前向层，只消费**单次** `scheduler.schedule()` 的输出，在模型执行期切分两微批，不增加额外调度步。
- **双线程单发射隔离竞态（`vllm/v1/worker/ubatching.py`）**：`make_ubatch_contexts()` 为两个微批创建各自的 `ForwardContext` 与环形唤醒事件。`UBatchContext._cpu_yield()` 唤醒对端并挂起自身，保证任意时刻只有一个线程操作 PyTorch 发射队列。
- **准入条件与 Runner 现状**：
  - 需经全 DP 步前协商一致：默认触发阈值为统一 Decode 至少 `32` tokens、其他批次至少 `512` tokens（开启投机解码时下限随查询步长提高）；
  - CUDA 平台允许 `deepep_low_latency`、`deepep_high_throughput` 与 `nixl_ep`；ROCm 另允许 `allgather_reducescatter`（其流间重叠仅限 eager 模式）；
  - **Runner 选择约束**：在基线 `0c81a0371` 中，未显式设置 `VLLM_USE_V2_MODEL_RUNNER` 时，开启 DBO 会自动回退到 V1 `GPUModelRunner`（支持同批前缀缓存块冲突检测 `_allow_microbatching`）；显式启用 V2 Runner 跑 DBO 时，不支持 PP、PCP、LoRA、多模态、Hybrid 模型与纯 `PIECEWISE` 图模式。

### 2. EPLB（Expert Parallelism Load Balancing）：冗余副本与后台热迁移

线上请求的语义分布往往存在偏斜，少数热门逻辑专家可能承接成倍的 token，拉长整步耗时。**EPLB**（`vllm/distributed/eplb/`）在不改变模型数学等价性的前提下，为热门逻辑专家配置多个物理副本并周期性重排专家布局。

#### （1）逻辑专家、物理槽位与三张映射表

开启 `enable_eplb=True`（要求启用 EP 且 $N_{\mathrm{EP}} > 1$）并设置额外冗余副本数 `num_redundant_experts`（默认 0）后，总物理专家槽位变为 $E_{\mathrm{phys}} = E_{\mathrm{logic}} + E_{\mathrm{redundant}}$。`EplbState` 为每层 MoE 维护三张映射表：
- `physical_to_logical_map`：每个物理槽位当前存放的逻辑专家 ID；
- `logical_to_physical_map`：每个逻辑专家拥有的物理副本槽位列表（无效项填 `-1`）；
- `logical_replica_count`：每个逻辑专家的有效副本数。

前向路由时，`eplb_map_to_physical_and_record()`（`vllm/model_executor/layers/fused_moe/router/base_router.py`）把 Router 选出的逻辑专家 ID 分散映射到其对应的物理槽位，并累加物理负载计数（`EplbState.prepare_forward` 传入真实 token 上限以排除填充行）。

#### （2）窗口统计、重排算法与独立 `_EPLB` 进程组

1. **滑动窗口与 Dummy Step 同步**：`EplbState.step()` 用环形缓冲统计最近 `window_size`（默认 1000）步的负载，每 `step_interval`（默认 3000，首轮预推进约 $3/4$ 以加快冷启动均衡）步触发重排。面对 DP dummy step，系统清零该步负载防止污染统计，但**依然推进全局步数计数**，保证所有 EP rank 在同一 step 触发重排。
2. **分层与全局重排（`DefaultEplbPolicy.rebalance_experts`）**：先把物理负载归回逻辑专家并跨 rank 汇总得到全局分布；专家组数与 rank 数均整除节点数时采用**分层放置**——先将专家组打包到节点，再在节点内按最大 `load / replica_count` 贪心分配冗余副本并打包到单卡；否则退化为全局放置。可选 `preserve_intragpu_slots` 尽量复用原有卡内槽位以减少搬运。
3. **同步与异步热迁移（默认 `use_async = True`）**：同步模式在主前向路径原地完成全部层权重搬移；默认异步模式由后台工作循环（`async_worker.py::transfer_run_periodically`）在独立 CUDA 流上逐层把新权重搬入 staging buffer，全组确认某层传输就绪后，主线程才原子切换该层权重与映射表（并用 CUDA Event 防止后台覆写正在切换的缓冲区）。
4. **独立 `_EPLB` 进程组与通信分工**：`_EPLB` 与 `_EP` 成员完全一致，但拥有独立的进程组与后端，专门承载后台权重迁移，防止其与主前向每步的 `_EP` 集合通信交错死锁（基线禁止异步 EPLB 显式使用 NCCL/PyNCCL，默认优先 NIXL；Elastic EP 搭配异步 EPLB 强制要求 NIXL）。需要区分的是，并非所有 EPLB 同步都走 `_EPLB`——负载统计全局汇总走 `_EP` 设备组，主线程就绪检查走 `_EP.cpu_group`，后台异步 worker 内部同步走 `_EPLB.cpu_group`。

### 3. Elastic EP 计划内扩缩容与故障容错边界

传统 PyTorch 分布式推理把所有进程绑定在启动期的全局 `WORLD` 进程组中，调整 DP 副本数必须重启整套集群。vLLM V1 提供了 **Elastic EP** 应对计划内扩缩容，并另设一套 **Fault Tolerance** 链路处理特定数据面通信故障。两者职责与前提条件截然不同。

#### （1）计划内弹性扩缩容：`StatelessGroupCoordinator` 与四阶段切换

开启 `enable_elastic_ep=True` 有明确的前置约束：**必须同时开启 EPLB**，不支持 Hybrid LB、PP 或单 DP 副本跨节点。在该模式下，`init_distributed_environment` 将进程组分为固定与动态两层：
- **本地固定组**：PyTorch 默认进程组收缩到单个 DP 副本内部，`_TP`、`_DCP`、`_PCP`、`_PP` 仅覆盖本副本 GPU，扩缩容期间保持不变。
- **跨 DP 动态组**：`_WORLD`、`_DP`、`_EP`、`_EPLB` 全部交由 `StatelessGroupCoordinator`（`vllm/distributed/stateless_coordinator.py`）托管。每次建组由新组 rank 0 脱离默认全局 WORLD 动态分配独立的 device、Gloo 与 TCPStore 端口并通过协调存储公布，使**新旧两套跨 DP 通信组能够在准备阶段并存**。

经 `POST /scale_elastic_ep` 触发扩缩容时，`AsyncLLM.scale_elastic_ep` 通过 `_elastic_ep_lock` 串行执行四阶段状态机（`vllm/distributed/elastic_ep/elastic_execute.py`）：

```mermaid
flowchart LR
    P["1. Prepare 阶段<br/>建备用 WORLD/DP/EP/EPLB 组<br/>扩容经备用 DP 组传非路由权重<br/>同步 KV 块容量上限"] --> Pause["2. Pause 边界<br/>开启请求门控（可排空或中止在途）<br/>pause_scheduler 达成全 DP 暂停共识"]
    Pause --> Commit["3. Commit 原子切换<br/>扩容：切新组 → 在新 EP 组重排专家<br/>缩容：在旧 EP 组含退出 rank 重排 → 切新组并退出"]
    Commit --> Resume["4. Resume 恢复<br/>按后端要求复用或重建内核/重捕图<br/>新 DP 组 resume_scheduler 恢复服务"]
```

这一过程有四点关键行为边界：
- **服务暂停与 KV 边界**：切换并非零停顿透明迁移——Pause 阶段会暂停新请求接入并等待全 DP 暂停共识，在途请求按模式被排空或中止。Prepare 阶段的 `SYNC_KV_CACHE_MEMORY_SIZE` 只对齐各 rank 的 KV 块容量上限，不迁移运行中请求的 KV Cache 数据。
- **扩容与缩容的重排次序相反**：扩容时先切换到新 EP 组，再把路由专家重排到新加入的 rank；**缩容时必须在旧 EP 组内由保留 rank 与退出 rank 共同完成同步重排**（将退出 rank 的目标映射置 `-1`、迁回其独有专家权重），之后保留 rank 才切入新组、退出 rank 销毁退出。因此退出 rank 在缩容完成前必须保持存活，且缩容后的剩余物理槽位仍须满足冗余专家数 $\ge 0$。
- **内核复用条件**：`can_reuse_fused_moe_kernel` 仅对 `nixl_ep` 返回 `True`，表示该后端在 EP rank 变化时可保留其 `FusedMoEKernel` 与对应图项；其他后端切换后需重热内核或重捕图，也不能把 `nixl_ep` 的内核复用泛化为任意配置组合皆免重捕。
- **控制面实现差异**：Internal LB 的扩缩容基于 Ray（由 `CoreEngineActorManager` 启停 EngineCore Actor）；External LB 由 `ExternalElasticEPScaleCoordinator` 借助共享 store epoch 推进阶段，扩容时 rank 0 拉起 ZMQ 握手服务接收新 rank 的 `HELLO / READY` 注册。`DPCoordinatorProc` 不参与通信器重建，仅按新 DP 规模更新统计表维度。

#### （2）故障容错（Fault Tolerance）的实现现状与严格边界

在基线 `0c81a0371` 中，故障容错（`enable_fault_tolerance=True`）是一套独立链路，仅支持 **External LB、单 API 进程**，且 All-to-All 后端限定为 **`deepep_low_latency` 或 `nixl_ep`**：

1. **数据面异步检错**：受支持后端提供 `query_active_mask()`、`query_fault()` 与 `clean_buffers()`。Worker 在异步输出拷贝路径中轮询故障状态，检测到异常后抛出携带故障 rank 信息的 `RuntimeError` 上报 `EngineCore`。
2. **哨兵拦截与挂起**：`EngineCoreSentinel`（`vllm/v1/fault_tolerance/engine_core_sentinel.py`）截获异常并中止当前在途请求；若本地 Executor 仍存活则转入 `UNHEALTHY` 状态挂起等待外部控制面指令（默认超时 `120s`），若 Executor 已失效则转入 `DEAD`。
3. **外部触发的同成员 `retry` 恢复**：外部控制面仅能对 `UNHEALTHY` 引擎下发 `retry` 指令（`DEAD` 状态无法如此恢复）。收到 `retry` 后，引擎与 `WorkerSentinel` 清理在途状态与缓冲（`clean_buffers()`），以**原 `dp_rank` 与 `dp_size` 成员集合**重建 CPU DP 组并恢复主循环。

> **区分计划内扩缩容与节点崩溃容错**：
> - Elastic EP 缩容要求退出 rank 存活并参与暂停共识与旧组权重重排，无法用于摘除已经崩溃失联的节点；
> - 当前基线的 Fault Tolerance 面向外部控制面触发的**同成员清理恢复（`retry`）**，在途请求会被中止，不包含自动摘除死 rank、故障自动缩容、自动拉起替代 Worker 或失败请求自动重放。

---

## 四、设计总结与源码导航

大规模 MoE 分布式并行可以沿三条主线串联理解：
- **多引擎为何以及怎样同步**：每个 DP `EngineCore` 独立调度请求与管理 KV Cache，External LB 仅剥离请求路由；只要共享跨 DP 专家池，就由 `DPCoordinator` 的 Wave 协议唤醒空闲引擎执行 dummy batch、EngineCore CPU Gloo 组周期性达成完成/暂停共识，再由 Worker 在每步前向入口通过 CPU Gloo 协商一致的执行模式、微批开关与张量行数（图桶与微批按需对齐，无微批 Eager 保留异构行数）。
- **一个 token 怎样去到专家并回来**：EP 组建立、专家放置（EP vs 展平分片）、全局通信器与层内 Prepare/Finalize 逐层解耦；`FusedMoEKernel(prepare_finalize, experts)` 用 `Standard` / `BatchedExperts` 两种布局协议统一变长与固定容量后端；MoE SP 在 Attention 末尾改做补齐 + `reduce_scatter(dim=0)` 并在连续 SP 层间延迟 `all_gather`，确保每个真实 token 只从一个 TP rank 进入 EP 路由。
- **三类按需组合的优化与运维能力**：DBO 在 Worker 单步前向内拆双微批，通过单发射双线程与异步钩子/双流交接争取掩盖 All-to-All 耗时；EPLB 用逻辑—物理—副本三张映射表、滑动窗口与独立 `_EPLB` 进程组热迁移热门专家；Elastic EP 借 `StatelessGroupCoordinator` 实现计划内无须重启进程的扩缩容（扩容先切组再重排、缩容先重排再切组），而 Fault Tolerance 负责受限场景下由外部触发的原成员集 `retry` 恢复。

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| DP 客户端路由与三种 LB 模式 | `vllm/v1/engine/core_client.py::{make_async_mp_client,DPAsyncMPClient,DPLBAsyncMPClient}`、`vllm/config/parallel.py` |
| Wave 唤醒、周期同步与暂停共识 | `vllm/v1/engine/coordinator.py::{DPCoordinator,DPCoordinatorProc}`、`vllm/v1/engine/core.py::DPEngineCoreProc` |
| Worker 逐步元信息协商与 Padding | `vllm/v1/worker/gpu/dp_utils.py::{sync_cudagraph_and_dp_padding,DPSyncState}`、`vllm/v1/worker/dp_utils.py::coordinate_batch_across_dp`、`vllm/forward_context.py::DPMetadata` |
| FusedMoE 模块化管线与专家放置 | `vllm/model_executor/layers/fused_moe/{layer.py,config.py,expert_map_manager.py,modular_kernel.py,topk_weight_and_reduce.py,all2all_utils.py}`、`runner/moe_runner.py` |
| MoE SP 模型接线与延迟 AllGather | `vllm/model_executor/models/deepseek_v2.py::{DeepseekV2DecoderLayer,DeepseekV2MoE,DeepseekV2Model}`、`vllm/config/parallel.py::ParallelConfig.use_sequence_parallel_moe` |
| All-to-All 后端管理器与 P/F | `vllm/distributed/device_communicators/all2all.py`、`vllm/model_executor/layers/fused_moe/prepare_finalize/` |
| DBO 单步双微批重叠 | `vllm/v1/worker/ubatching.py`、`vllm/v1/worker/ubatch_utils.py`、`vllm/v1/worker/gpu/ubatch_utils.py` |
| EPLB 负载窗口、重排与异步热迁移 | `vllm/distributed/eplb/{eplb_state.py,policy/default.py,rebalance_execute.py,async_worker.py,eplb_communicator.py}` |
| Elastic EP 与无状态通信组 | `vllm/distributed/stateless_coordinator.py`、`vllm/distributed/elastic_ep/{elastic_state.py,elastic_execute.py,standby_state.py,external_elastic_ep.py}` |
| Fault Tolerance 哨兵与同成员恢复 | `vllm/v1/fault_tolerance/engine_core_sentinel.py`、`vllm/v1/worker/sentinel/gpu_worker_sentinel.py`、`vllm/entrypoints/serve/fault_tolerance/api_router.py` |

### 系列前后衔接

- [单引擎分布式并行]({% link _drafts/vllm_v1_distributed_single_engine.md %})：分布式体系第一层，讲清五维 Rank 网格、通信原语、Executor 控制面广播下发以及引擎内的 TP/SP/PP/PCP/DCP，是本文跨引擎 Wide-EP 与 MoE SP 的前置基础。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：单卡与单引擎 V2 `GPUModelRunner` 数据面主线，本文的 `sync_cudagraph_and_dp_padding`、DBO 微批执行与 `EplbState` 均挂载在其前向执行周期中。
- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-distributed)：多引擎 DP 下每个 `EngineCore` 独立持有各自的 `KVCacheManager` 与块池，第五章交代了单引擎内分布式 KV 规划与外部传输对接契约。
- [外部 KV 传输、PD 分离与分层卸载]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})：分布式体系第三层（跨实例松耦合数据面）；大规模 MoE 可按需与 PD 分离组合（例如 P 池与 D 池采用不同 All-to-All 后端），经由 `KVConnector` 在两池之间交接 KV 状态。
