---
layout: post
title: "vLLM V1 架构与实现：外部 KV 传输、PD 分离与分层卸载（KV Connector）"
tags: llm vllm architecture distributed-systems memory-management
date: 2026-11-23
update: 2026-11-27
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm (baseline: 0c81a0371) -->

当推理服务进入长上下文与高并发阶段，单实例 GPU 显存往往同时承受两重压力：其一，Prefill 阶段的计算密集特性与 Decode 阶段的访存带宽特性相互干扰，集群需要将二者拆分到独立的 Prefill 池与 Decode 池（PD 分离）；其二，多轮对话与热点系统提示词的复用跨度远超单机显存容量，需要把冷热 KV Cache 分层卸载到主机内存（CPU RAM）乃至共享文件、对象存储或邻近节点。

vLLM V1 将这两类看似不同的需求收口到同一套运行时扩展层——**V1 KV Connector**（`vllm/distributed/kv_transfer/kv_connector/v1/`），源码基线固定在 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)。全文按 **“全局定位与双路径（一） → 统一单步底座与协议（二） → 横向 PD 分离实现（三）与纵向分层卸载实现（四） → HMA/多后端组合/多卡容错横切层（五） → 可观测性与路由协同（六）”** 的层次递进展开。

---

## 一、架构定位、双侧拓扑与两条端到端路径 {#connector-lifecycle}

在 vLLM V1 体系中，KV Connector 位于单引擎执行内核与外部存储/对端实例的交界处，是运行时主循环的**横向扩展层**：

- **与单引擎并行的关系**：TP、PP、PCP 与 DCP 共同决定单个 `EngineCore` 内各 Worker 的 KV 张量切分方式（见[单引擎分布式并行篇]({% link _drafts/vllm_v1_distributed_single_engine.md %})）。KV Connector 站在这些并行拓扑之上，把调度侧的逻辑块号映射到 Worker 侧已注册的显存或主机内存页。
- **与跨引擎 DP / Wide-EP 的关系**：在 PD 分离部署中，Prefill 池与 Decode 池各自内部可以独立运行数据并行或大规模 Wide-EP（见[大规模 MoE 分布式并行篇]({% link _drafts/vllm_v1_distributed_moe.md %})）；两池之间各自推进前向步进，按请求粒度经由 KV Connector 交接 KV 状态，无跨池前向锁步。
- **与本地块池的关系**：分层卸载（Offloading / Tiering）挂接在单实例的 `KVCacheManager` 与 `BlockPool` 外围，把 GPU 显存扩展为“GPU 热区 → CPU 固定预算主机池 → 二级共享介质”的多级缓存。

### 1. 同引擎控制面与跨实例数据面拓扑

在一个启用了 KV Connector 的 vLLM V1 实例内，Connector 以**双侧镜像**形态存在：Scheduler 持有 `KVConnectorRole.SCHEDULER` 实例，负责外部命中查询、块表记账、生命周期保留与传输计划编排；每个 Worker 持有 `KVConnectorRole.WORKER` 实例，负责内存注册与实际字节搬运。Scheduler 与 Worker 既可以在 `MultiprocExecutor` 下分处独立进程，也可以在 `UniProcExecutor` 下共享同一进程，控制信令统一复用单步调度通道。

```d2
direction: right

router: 外部 Router / Proxy {
  class: endpoint
}

engine: 单个 vLLM V1 EngineCore 实例 {
  class: group
  direction: right

  sched_side: Scheduler 侧 {
    class: stage
    direction: down
    sched: Scheduler + KVCacheManager {class: stage}
    s_conn: KVConnector (SCHEDULER)\n查询 / 块表 / 传输计划 / 源块保留 {class: rank}
    sched <-> s_conn
  }

  worker_side: Worker 侧 (TP × PP × PCP Ranks) {
    class: stage
    direction: down
    w_conn: KVConnector (WORKER)\n注册显存 / DMA / RDMA / 通知 {class: rank}
    gpu_kv: 已注册 GPU KV Cache 张量 {class: stage}
    runner: GPUModelRunner + ActiveKVConnector {class: stage}
    runner <-> w_conn
    w_conn <-> gpu_kv
  }

  sched_side.s_conn -> worker_side.w_conn: SchedulerOutput.kv_connector_metadata {class: edge-label}
  worker_side.w_conn -> sched_side.s_conn: ModelRunnerOutput.kv_connector_output\n(终态 / 失败 / WorkerMetadata / Stats) {class: edge-label}
}

peer: 对端引擎 (Prefill / Decode)\nNIXL ZMQ 握手 + RDMA/NVLink + Notify {
  class: endpoint
  near: engine.worker_side.w_conn
}

tier: 主机内存与多级存储\nCPU Host Pool → FS / Object / P2P {
  class: endpoint
  near: engine.worker_side.w_conn
}

router <-> engine.sched_side.sched: 路由层 kv_transfer_params\n(API → Request / RequestOutput) {class: edge-label}
engine.worker_side.w_conn <-> peer: 跨实例 ZMQ 握手 / 单边读写 / Notify {class: edge-label}
engine.worker_side.w_conn <-> tier: 异步 CUDA DMA / Promotion & Cascade {class: edge-label}
```

理解整套框架的首要前提，是清晰区分三条职责不同的消息通道：

| 通道与载体 | 作用范围 | 典型载荷 |
| --- | --- | --- |
| **路由层 `kv_transfer_params`** | 跨实例请求交接（Router ↔ P / D） | `do_remote_decode`、`do_remote_prefill`、`remote_engine_id`、`remote_request_id`、`remote_host`/`remote_port`、`remote_block_ids` 等 |
| **每步 Connector 元数据** | 同引擎 Scheduler ↔ Worker（复用单步控制通道） | 下行 `SchedulerOutput.kv_connector_metadata`（本步读写计划、抢占与 flush 列表）；上行 `ModelRunnerOutput.kv_connector_output`（`finished_sending`、`finished_recving`、`failed_recving`、`invalid_block_ids` 及可跨 rank 聚合的 `KVConnectorWorkerMetadata`） |
| **握手元数据 `KVConnectorHandshakeMetadata`** | 跨实例首次建连或显存重建后（ZMQ 握手通道） | `compatibility_hash`、已注册显存/主机缓冲描述符、TP/PP/DCP 拓扑、块大小、层布局与 NIXL Agent 元信息 |

复用单步控制通道消除了同引擎内额外的每步 RPC 往返；在 PD 分离部署中，NIXL 仍会独立建立带外（Out-of-Band）ZMQ 握手通道以在数据面建连前交换显存描述符与拓扑元信息，随后再通过 RDMA/NVLink 数据面执行单边读写与 Notify。

### 2. 启动期初始化、角色正交与休眠恢复

在理解启动调用链之前，先区分两组正交的角色维度：`KVConnectorRole`（`SCHEDULER` / `WORKER`）标明对象位于调度侧还是执行侧；`KVTransferConfig.kv_role`（`kv_producer` / `kv_consumer` / `kv_both`）标明实例在业务上产出、消费还是双向流转 KV。即便是纯 `kv_producer` 实例，其内部也同时实例化 `SCHEDULER` 侧与 `WORKER` 侧 Connector。

启动期由 `EngineCore.__init__()` 按“**先 Worker 创建与显存注册、再 Scheduler 绑定、最后汇总握手元数据**”的次序完成初始化：

```text
EngineCore.__init__()                                                # vllm/v1/engine/core.py
  ├─ _initialize_kv_caches() → model_executor.initialize_from_config()
  │    └─ Worker.initialize_from_config()                            # vllm/v1/worker/gpu_worker.py
  │         ├─ ensure_kv_transfer_initialized(vllm_config, kv_cache_config)
  │         │    └─ KVConnectorFactory.create_connector(..., KVConnectorRole.WORKER)
  │         │       （早于显存分配执行，使后端可经 get_mem_pool_context() 注入自定义分配池）
  │         └─ model_runner.initialize_kv_cache(kv_cache_config, kv_cache_allocation_context)
  │              └─ get_kv_connector(vllm_config, kv_caches_dict)    # vllm/v1/worker/gpu/kv_connector.py
  │                   └─ ActiveKVConnector.__init__()
  │                        ├─ kv_connector.register_kv_caches(kv_caches_dict)   # 注册 RDMA MR / DMA 缓冲
  │                        └─ kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)
  ├─ Scheduler.__init__()                                            # vllm/v1/core/sched/scheduler.py
  │    ├─ KVConnectorFactory.create_connector(..., KVConnectorRole.SCHEDULER)
  │    └─ connector.bind_kv_cache_manager(self.kv_cache_manager)     # 内部同步绑定 gpu_block_pool
  ├─ model_executor.init_kv_output_aggregator(scheduler.connector)   # 建立多 Rank 终态聚合器
  ├─ _set_kv_connector_handshake_metadata()
  │    ├─ model_executor.get_kv_connector_handshake_metadata()       # 采集各 Worker 内存与拓扑描述符
  │    └─ connector.set_xfer_handshake_metadata_pp_aware(content)    # 交由调度侧监听线程响应 ZMQ 握手
  └─ 初始化 request_block_hasher（enable_prefix_caching 或 kv_connector 启用时均开启）
```

休眠与唤醒（Sleep Mode）由各后端通过类方法 `supports_sleep_mode(kv_transfer_config)` 显式声明支持，执行链如下：

```text
# 进入休眠：先排空在途请求，再注销显存句柄并挂起显存池
EngineCore.sleep(level, mode)                                        # vllm/v1/engine/core.py
  ├─ 暂停调度器并等待在途请求完成 → model_executor.sleep(level)
  └─ Worker.sleep(level)                                             # vllm/v1/worker/gpu_worker.py
       ├─ get_kv_transfer_group().unregister_kv_caches()             # 解除 RDMA/DMA 内存注册
       └─ sleep_mode_backend.suspend(level)

# 唤醒恢复：恢复显存映射后重注册并刷新握手元数据，淘汰对端持有的旧内存句柄
EngineCore.wake_up(tags)                                             # vllm/v1/engine/core.py
  ├─ model_executor.wake_up(tags) → Worker.wake_up(tags)             # vllm/v1/worker/gpu_worker.py
  │    ├─ sleep_mode_backend.resume(tags)
  │    └─ [tags is None 或含 "kv_cache"] get_kv_transfer_group().restore_kv_caches()
  └─ _set_kv_connector_handshake_metadata()                          # 重新采集并刷新握手元数据
```

### 3. 两条端到端路径

在业务维度上，**PD 分离（路径 A）**与**分层卸载（路径 B）**解决两个正交方向的扩展问题：前者面向**同一条请求**的跨实例水平接力（P 引擎 → D 引擎），后者面向**跨请求历史前缀复用**的单实例纵向扩容（GPU ↔ CPU RAM ↔ 二级共享介质）。正因为正交，二者既可独立部署，也可经 `MultiConnector` 叠加在同一实例中（例如 D 实例既用 NIXL 从 P 拉取新算的 KV，又用 Offloading 将热点前缀沉淀到本地内存或共享存储）。

在引擎内部挂载点与接口契约上，两条路径共用**同一组 `KVConnectorBase_V1` 方法**，挂接在完全相同的位置（单个 `EngineCore` 的 `Scheduler` 与 `GPUModelRunner` / `ActiveKVConnector` 之间）。引擎核心调用方（`Scheduler`、`GPUModelRunner`）统一依据接口返回值与能力声明驱动流程，按“同步/异步加载、是否保留源块、是否返回 `kv_transfer_params` 或自定义 `WorkerMetadata`”推进状态机，而无需按“PD 分离 vs 分层卸载”硬编码分叉；真正分化的是外部接入方式以及两类后端对同一组接口的使用重心：

| 对比维度 | 路径 A：PD 分离（如 NIXL） | 路径 B：分层卸载（如 OffloadingConnector） |
| --- | --- | --- |
| **外部调用方感知** | 需由外部 Router 编排 P / D 两次请求并透传 `kv_transfer_params` | 对外部客户端与 Router 透明，按普通单实例请求发送 |
| **引擎内接口使用重心** | `kv_transfer_params`、跨实例握手元数据、`request_finished()` 返 `keep_blocks=True` + `finished_sending` 锁放源块 | 异步探测 `(None, False)`、同步小命中快路径、`wait_for_save()` 错峰登记、`handle_preemptions(jobs_to_flush)` 与 `build_connector_worker_meta()` 聚合发布 |

#### 路径 A：PD 分离的跨实例请求交接

PD 分离由引擎外部的 Router/Proxy 协调 Prefill 实例与 Decode 实例。下面 1 → 2 → 3 三步是**同一条用户请求跨越 P 实例、外部 Router 与 D 实例的时间顺序接力**：步骤 1 在 P 侧产出 KV 并锁定源块、步骤 2 经 Router 传递定位票据 `kv_transfer_params`、步骤 3 在 D 侧凭票据完成搬运并触发 P 侧释放源块：

```text
# 1. Prefill 实例入站、执行与源块锁定
OpenAI API (kv_transfer_params: do_remote_decode=True)
  → SamplingParams.extra_args["kv_transfer_params"] → EngineCoreRequest
  → Request.from_engine_core_request()                               # vllm/v1/request.py（提取为 Request.kv_transfer_params）
  → Prefill 阶段计算（Mamba / SWA / 特定投机配置下由 NIXL _prefill_backoff() 扣除尾部重算 Token）
  → Scheduler._connector_finished() → connector.request_finished[_all_groups]()
       └─ 返回 (keep_blocks=True, kv_transfer_params)                # 锁定源物理块，附带远端引擎 ID、握手地址与源块号

# 2. 参数回传与 Router 转发
EngineCoreOutput.kv_transfer_params
  → OutputProcessor.process_outputs() → RequestOutput / OpenAI SSE 结束 chunk  # vllm/v1/engine/output_processor.py
  → 外部 Router/Proxy 提取参数，置 do_remote_prefill=True 后转发至 Decode 实例

# 3. Decode 实例接管或边界清理
Decode Scheduler.schedule() → 分配目的块，进入 WAITING_FOR_REMOTE_KVS，拉取/接收 KV 后转入常规 Decode
  └─ [若 D 侧校验失败或队列拒绝] 发送清理通知至 P 侧，尽快释放锁定源块而不必死等租约超时
```

两条实现约定值得明确：其一，`kv_transfer_params` 入站时寄存在 `SamplingParams.extra_args` 内，由 `Request.from_engine_core_request()` 提取，并非 `EngineCoreRequest` 顶层字段；其二，代理通常为 P 侧设置 `max_tokens=1`，至于首个生成 Token 由 P 直接返回客户端还是由 D 重新采样返回，由外部 Router/Proxy 策略决定。

#### 路径 B：单实例分层卸载与外部共享缓存

分层卸载无需外部 Router 改写请求参数，请求按标准路径进入单个 vLLM V1 实例，读写双路在调度与后台 DMA 之间异步衔接（详细跨步调用链见第四章第 2 节）：

```text
# 读路径（冷热分级命中）
Scheduler.schedule()
  ├─ kv_cache_manager.get_computed_blocks()                          # 先查 GPU 本地 BlockPool 前缀
  └─ OffloadingConnector.get_num_new_matched_tokens()                # 再查 CPU Host Pool / 二级共享存储
       ├─ 小命中（同步快路径）→ expedited CUDA stream 同步 DMA，同一步直接前向
       └─ 大命中（异步路径）  → 进入 WAITING_FOR_REMOTE_KVS，按需自二级存储异步 Promotion 至 CPU，再 DMA 回 GPU

# 写路径（错峰回写与级联下沉）
前向产出完整块 → 步尾登记 store_jobs → 下步错峰 GPU→CPU DMA 写入固定预算 Host Pool
  → 多 Rank 写完聚合 → manager.complete_store() 发布主机索引 → 按配置异步 Cascade 至 FS / Object / P2P / KVCR
```

### 4. 后端生态速览

在基线 `0c81a0371` 中，`vllm/distributed/kv_transfer/kv_connector/v1/` 聚合了三类核心后端：

| 类别 | 代表后端 | 核心传输介质与定位 |
| --- | --- | --- |
| **PD 分离** | `NixlConnector`（`NixlPullConnector` / `NixlPushConnector`） | 基于 NIXL/UCX 自动适配 RDMA、NVLink（MNNVL）、CUDA IPC 与 TCP，支持异构 TP 与块大小 |
| **PD 分离** | `MooncakeConnector`、`MoriIOConnector` | 分别对接 Mooncake 传输引擎与 MoriIO 网络栈的跨实例 KV 传输 |
| **分层卸载与共享缓存** | `OffloadingConnector`（`vllm/v1/kv_offload/{cpu,tiering}/`） | 内置主机内存固定预算池（LRU/ARC）、批量 CUDA DMA 与 FS/Object/P2P/KVCR 多级 Tiering |
| **分层卸载与共享缓存** | `LMCacheConnectorV1`、`HF3FSConnector`、`HiSparseConnector`、`FlexKVConnector` | 分别对接 LMCache（支持逐层流水）、HF3FS 分布式文件系统、HiSparse 主机池与 FlexKV 外部缓存 |
| **组合编排** | `MultiConnector` | 顺序组合多个子 Connector（如 NIXL PD 拉取 + 本地 Offloading 持久化） |

---

## 二、单步执行闭环与双侧接口契约 {#connector-step-loop}

将镜头拉近到单个 `EngineCore.step()`，KV Connector 的所有行为都严格嵌入“**Scheduler 调度准入 → 下发 `SchedulerOutput` → Worker 执行前向与搬运 → 回传 `ModelRunnerOutput` → Scheduler 结算终态**”的闭环之中。本章第 1 节的三段调用链（① `Scheduler.schedule()`、② `GPUModelRunner` / `ActiveKVConnector`、③ `Scheduler.update_from_output()`）构成所有后端共用的**单步执行骨架与固定插槽**，第三章（NIXL）、第四章（Offloading）与第五章的具体调用链均直接填入这些插槽中运行。

### 1. 单步交接时序与调用链
{: id="1-单步交接时序谁在什么时机交接什么"}

单步执行闭环先以一张宏观时序图呈现四方角色的跨边界交接节拍，再通过三段函数调用链展开各阶段的条件分支与源码入口。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant SC as 调度侧 Connector
    participant R as GPUModelRunner<br/>/ ActiveKVConnector
    participant WC as 执行侧 Connector

    S->>SC: 1. 查外部命中、交接块表<br/>build_connector_meta()
    S->>R: 2. SchedulerOutput<br/>(携带 kv_connector_metadata)
    R->>WC: 3. pre_forward()<br/>抢占处理、绑定元数据 [同步加载]
    R->>WC: 4. 前向执行 [可选逐层加载/保存]<br/>→ finish_forward()
    R->>WC: 5. post_forward()<br/>提交异步加载、等待/登记保存、收集终态
    WC-->>R: KVConnectorOutput<br/>(终态 / 失败 / WorkerMetadata / Stats)
    R->>S: 6. ModelRunnerOutput<br/>(携带 kv_connector_output)
    S->>SC: 7. 处理失败 → update_connector_output()<br/>/ request_finished() → 释放源块或登记就绪
```

#### ① 调度准入与元数据下发（`Scheduler.schedule()`）

```text
Scheduler.schedule()                                                 # vllm/v1/core/sched/scheduler.py
  ├─ [阶段 1] 恢复已就绪的远程 KV 请求
  │    └─ _update_waiting_for_remote_kv(req)                         # 登记延迟前缀哈希、判定 HMA 重放、转回 WAITING/PREEMPTED
  ├─ [阶段 2] WAITING 准入与外部前缀查询
  │    ├─ kv_cache_manager.get_computed_blocks(req)                  # 查本地显存前缀命中
  │    ├─ connector.get_num_new_matched_tokens(req, num_computed)    # 查外部可追加前缀
  │    │    ├─ (None, False) → 异步探针在途，留在 WAITING 推迟本步查询
  │    │    ├─ (0, False)    → 无外部命中，走常规本地路径
  │    │    └─ (N, load_async)
  │    │         ├─ load_async=True  → allocate_slots(..., delay_cache_blocks=True)，置 WAITING_FOR_REMOTE_KVS
  │    │         └─ load_async=False → allocate_slots(...)，置 has_sync_kv_loads=True 并进入本步前向批次
  │    └─ 交接目的块表：
  │         ├─ 常规路径 → connector.update_state_after_alloc(req, blocks, num_external_tokens)
  │         └─ 遇异步步序栅栏（如 HiSparse 写冲突防护）→ 加入 deferred_loads，待后续步排空提交
  └─ [阶段 3] 打包本步 Connector 元数据
       ├─ 暂存 scheduler_output.kv_connector_block_state = KVConnectorBlockState(...)
       ├─ _build_kv_connector_meta() → connector.build_connector_meta(scheduler_output)
       └─ 清空 scheduler_output.kv_connector_block_state = None      # 避免冗余块表跨进程序列化发往 Worker
```

#### ② Worker 前向与搬运（`GPUModelRunner` 与 `ActiveKVConnector`）

```text
GPUModelRunner.execute_model(scheduler_output)                       # vllm/v1/worker/gpu/model_runner.py
  ├─ update_requests(scheduler_output)                               # 更新批次状态，含物理块清零与 CoW 拷贝
  ├─ [分支 A：本步无前向 Token（零计算活跃步）]
  │    └─ kv_connector.no_forward(scheduler_output)                  # vllm/v1/worker/gpu/kv_connector.py
  │         ├─ pre_forward(scheduler_output)                         # handle_preemptions → bind_connector_metadata
  │         ├─ finish_forward()
  │         └─ post_forward(finished_req_ids)                        # 启动纯异步加载 + 收集 KVConnectorOutput
  └─ [分支 B：本步有模型前向]
       ├─ kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata)
       │    ├─ handle_preemptions(kv_connector_metadata)             # 响应抢占或冲刷冲突写任务
       │    ├─ bind_connector_metadata(kv_connector_metadata)
       │    └─ [若 has_sync_kv_loads=True] _start_load_kv() → start_load_kv()
       ├─ 模型前向执行
       │    └─ [若逐层流水后端] 注意力层装饰器逐层调用 wait_for_layer_load() / save_kv_layer()
       └─ kv_connector.finish_forward()

GPUModelRunner.sample_tokens(grammar_output)                         # vllm/v1/worker/gpu/model_runner.py
  ├─ kv_connector.post_forward(finished_req_ids, defer_finalize=use_spec_decode)
  │    ├─ [若存在挂起的纯异步加载] _start_load_kv() → start_load_kv()  # 避开前向算子发射关键路径
  │    ├─ [若 not defer_finalize] wait_for_save()
  │    ├─ get_transfer_results(finished_req_ids)                     # 汇总 finished_sending / finished_recving / failed_recving
  │    ├─ get_block_ids_with_load_errors() / get_kv_connector_stats() / get_kv_connector_kv_cache_events()
  │    ├─ build_connector_worker_meta()                              # 可选跨 Rank 聚合的自定义元数据
  │    └─ [若 not defer_finalize] clear_connector_metadata()
  └─ [开启投机解码：草稿模型执行完毕后] kv_connector.finalize_step()
       ├─ wait_for_save()
       └─ clear_connector_metadata()
```

#### ③ Scheduler 结算与资源回收（`Scheduler.update_from_output()`）

```text
Scheduler.update_from_output(scheduler_output, model_runner_output)  # vllm/v1/core/sched/scheduler.py
  ├─ [步骤 1] 推进安全栅栏并排空延迟操作
  │    └─ 推进 processed_step_seq → _drain_deferred_frees() / _drain_deferred_loads()
  │                                                           # 越过栅栏后调用 update_state_after_alloc()
  ├─ [步骤 2] 优先处理接收异常（按 kv_load_failure_policy）
  │    ├─ kv_connector_output.failed_recving    → _handle_failed_recving()
  │    └─ kv_connector_output.invalid_block_ids → _handle_invalid_blocks()
  ├─ [步骤 3] 请求终态交接与源块保留
  │    └─ _free_request() → _connector_finished()
  │         ├─ request_finished() / SupportsHMA.request_finished_all_groups()
  │         └─ 返回 (keep_blocks, kv_transfer_params)                # keep_blocks=True 时暂缓归还源块
  └─ [步骤 4] 消费传输终态与自定义 Worker 元数据
       └─ _update_from_kv_xfer_finished(kv_connector_output)
            ├─ connector.update_connector_output(kv_connector_output)
            ├─ finished_recving → 登记接收就绪集合（下步 schedule() 恢复）
            └─ finished_sending → 解除源块锁定并归还 BlockPool
```

沿着上述三段调用链，需要重点把握四条决定系统正确性的细粒度边界：

1. **三类不同机制的延迟与栅栏**：
   - **延迟前缀哈希登记（`delay_cache_blocks=True`）**：保护外部异步加载的目的块，避免其他请求误命中尚未写完的脏页，直至接收完成后的下一次 `schedule()` 才在 `_update_waiting_for_remote_kv()` 中调用 `cache_blocks()` 公开索引。
   - **前序执行步序号栅栏（`processed_step_seq`）**：用于异步调度（`max_concurrent_batches > 1`）下的跨步安全。`deferred_frees` 延迟归还仍有前序批次在途读取的物理块；`deferred_loads` 则在存在前序在途批次且处于需要防写入冲突的路径（如 `HiSparseConnector` 主机池）时暂缓提交加载，待 `processed_step_seq` 越过栅栏后由 `_drain_deferred_loads()` 调用 `update_state_after_alloc()`，传输计划随后在下一步构造下发。
   - **Offloading 源块复用 Flush（`jobs_to_flush`）**：属于卸载后端内部的数据面冲突栅栏，在被释放的 GPU 物理块即将被新分配覆盖前强制冲刷挂起的 GPU→CPU DMA 读任务（详见第四章第 4 节）。
2. **接收完成后的二次 `update_state_after_alloc()`**：当 Worker 回报 `finished_recving` 并在下一次 `schedule()` 经 `_update_waiting_for_remote_kv()` 登记前缀哈希、完成重放判定并将请求转回 `WAITING` 或 `PREEMPTED` 后，该请求再次准入计算时会为其新增后缀槽位再次调用 `update_state_after_alloc(request, blocks, num_external_tokens=0)`。此时外部 Token 数为 `0`，所有后端仍会收到更新后的完整块表，并按需触发各自的状态通知或保存跟踪。
3. **`update_requests()` 与 `handle_preemptions()` 的精确先后**：在 V2 `GPUModelRunner` 中，`update_requests()`（含块清零与 CoW 拷贝）先于 `ActiveKVConnector.pre_forward()` 执行；`pre_forward()` 传入 `handle_preemptions()` 的参数为本步 `kv_connector_metadata` 而非整个 `SchedulerOutput`。
4. **零计算活跃步的 `no_forward()` 边界**：当某一步无须执行模型前向（例如全部请求都处于 `WAITING_FOR_REMOTE_KVS` 或等待异步发送收尾），只要调度器下发了需要推进的执行步，`no_forward()` 就会完整走通 `pre_forward()` → `finish_forward()` → `post_forward()` 并返回仅含 `KVConnectorOutput` 的结果以持续驱动传输回收；完全空闲的引擎则由调度器自然停步。

### 2. 请求状态机与三种传输重叠模式 {#connector-timing}

围绕“加载何时阻塞前向”与“传输按整批还是逐层驱动”，状态机与重叠策略如下：

```mermaid
flowchart TD
    Lookup["WAITING 查询本地 + 外部命中"] -->|"返回 (None, False)<br/>异步探针在途"| Defer["留在 WAITING<br/>推迟至后续步再查"]
    Lookup -->|"load_async = False<br/>分配目的块并立即入本步批次"| SyncExec["同步加载执行<br/>pre_forward 阻塞加载后同一步前向"]
    Lookup -->|"load_async = True<br/>delay_cache_blocks = True"| WaitingRemote["WAITING_FOR_REMOTE_KVS<br/>其他请求正常前向；post_forward / no_forward 推进传输"]
    SyncExec --> Running["RUNNING<br/>正常调度推进"]
    WaitingRemote -->|"Worker 上报 finished_recving<br/>(全 Rank 聚合终态)"| Ready["下步 _update_waiting_for_remote_kv()<br/>登记前缀哈希 + 按组判定重放"]
    Ready -->|"转回 WAITING / PREEMPTED<br/>二次准入计算"| Running
    WaitingRemote -->|"上报 failed_recving<br/>(按 kv_load_failure_policy)"| Failed["fail 中止请求 /<br/>recompute 回退重算"]
```

| 维度 | 同步加载（含小命中快路径） | 整批异步模式（NIXL、OffloadingConnector） | 逐层流水模式（如 LMCache `use_layerwise`） |
| --- | --- | --- | --- |
| `start_load_kv` 触发时机 | `has_sync_kv_loads=True`，在 `pre_forward()` 阻塞完成 | 纯异步步推迟到 `post_forward()` 提交，避开算子发射关键路径 | `pre_forward()` 初始化逐层加载生成器 |
| 逐层注意力钩子 | 空实现 | 空实现 | 注意力层装饰器（`kv_transfer_utils.py`）在单层算前调 `wait_for_layer_load()`，算后调 `save_kv_layer()` |
| 计算/I/O 重叠对象 | 依赖极低延迟（如小字节 DMA），无跨步排队 | 请求 A 的整批远程传输与请求 B 的完整模型前向并发重叠 | 同一请求内部第 $$k$$ 层前向与第 $$k+1$$ 层加载、第 $$k-1$$ 层保存逐层重叠 |
| CUDA Graph 兼容性 | 兼容 `FULL` 整图与 `PIECEWISE` 分段图 | 兼容 `FULL` 整图与 `PIECEWISE` 分段图 | 依赖层间 Python 钩子推进生成器，强制要求 `PIECEWISE` 分段图（`requires_piecewise_for_cudagraph`） |
| `wait_for_save()` 语义 | 视具体后端而定 | 后端自定义：NIXL 可做主机中转拷贝，Offloading 仅登记下步 DMA 写队列 | 等待当前步逐层写出完成或推进保存生成器 |

`wait_for_save()` 的具体语义由各后端自行界定，因此不能将其理解为所有后端统一的“全部 I/O 落盘阻塞屏障”。

### 3. `KVConnectorBase_V1` 双侧接口速查

在理清交接时机后，`KVConnectorBase_V1`（`vllm/distributed/kv_transfer/kv_connector/v1/base.py`）与可选混入 `SupportsHMA` 的窄契约可以浓缩为两张速查表：

#### Scheduler 侧契约

| 接口方法 | 调用时机与核心不变量 |
| --- | --- |
| `bind_kv_cache_manager(mgr)` / `bind_gpu_block_pool(pool)` | 启动期绑定块管理器或 GPU 块池，供查询与块状态追踪 |
| `get_num_new_matched_tokens(req, num_computed)` | `schedule()` 查询本地前缀之外可增加的连续外部前缀；返回 `(int \| None, bool)`，命中 `0` 时 `load_async` 必为 `False` |
| `get_loaded_kv_cache_group_ids(req)` | 声明本次外部加载实际恢复的缓存组 ID 集合，供调度器判断是否跳过有界重放 |
| `update_state_after_alloc(req, blocks, num_ext)` | 交接刚分配的目的块表；异步加载路径在“分配接收块”与“就绪后追加块（`num_ext=0`）”可能调用两次 |
| `build_connector_meta(scheduler_output)` | 消费调度侧暂存状态并生成本步下发给 Worker 的 `KVConnectorMetadata`；仅在同步读取保证全覆盖时调整清零名单 |
| `request_finished(req, block_ids)` / `SupportsHMA.request_finished_all_groups(req, block_ids)` | 请求结束前恰调用一次，返回 `(keep_blocks, kv_transfer_params)`；`keep_blocks=True` 暂缓释放源块直至 `finished_sending` 到达 |
| `update_connector_output(connector_output)` | `update_from_output()` 消费聚合后的发送/接收终态与自定义 `KVConnectorWorkerMetadata` |

#### Worker 侧契约

| 接口方法 | 调用时机与核心不变量 |
| --- | --- |
| `register_kv_caches(kv_caches)` / `unregister_kv_caches()` / `restore_kv_caches()` | 启动期注册显存张量；休眠排空注销，唤醒后重新注册 |
| `handle_preemptions(kv_connector_metadata)` | `pre_forward()` 最先调用，响应抢占或冲刷冲突的挂起 DMA 写任务 |
| `bind_connector_metadata(meta)` / `clear_connector_metadata()` | 绑定与清理本步下发的传输元数据（投机解码延后至 `finalize_step()` 清理） |
| `start_load_kv(forward_context, **kwargs)` | 启动本步加载；同步加载在 `pre_forward()` 执行，纯异步加载在 `post_forward()` 执行 |
| `wait_for_layer_load(layer_name)` / `save_kv_layer(layer_name, kv_layer, attn_metadata)` | 逐层流水钩子，由注意力层装饰器在单层计算前后触发 |
| `finish_forward()` / `wait_for_save()` | 前向返回后调用 `finish_forward()`；步尾（或投机 `finalize_step()`）调用 `wait_for_save()` |
| `get_transfer_results(finished_req_ids)` / `get_block_ids_with_load_errors()` | 返回本步 `finished_sending`、`finished_recving`、`failed_recving` 以及单组块级加载错误 |
| `build_connector_worker_meta()` | 可选返回支持跨 rank `aggregate()` 归约的自定义上行元数据（如 Offloading `completed_jobs`） |

---

## 三、PD 分离核心实现：NIXL Connector（Pull 与 Push） {#connector-nixl}

NIXL Connector（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/`）面向高吞吐 Prefill/Decode 分离部署，底层借助 NIXL/UCX 传输栈按硬件拓扑自动选择 RDMA、跨节点 NVLink（MNNVL）、CUDA IPC 或 TCP。基线 `0c81a0371` 将其拆分为两种独立的数据驱动模式：**`NixlPullConnector`（默认）** 与 **`NixlPushConnector`**。

### 1. Pull 模式：D 侧主导单边读取

在默认 Pull 模式下，Decode 实例收到 `kv_transfer_params` 并分配本地目的块后，主动向 Prefill 源块发起单边异步 READ：

```mermaid
sequenceDiagram
    participant R as Router / Proxy
    participant P as Prefill 实例 (源)
    participant D as Decode 实例 (目的)

    R->>P: 发送 Prefill 请求<br/>do_remote_decode=True
    P->>P: 完成 Prefill<br/>request_finished() 锁定源块<br/>生成 kv_transfer_params
    P-->>R: RequestOutput / SSE 结束 chunk<br/>携带 kv_transfer_params
    R->>D: 转发请求与 kv_transfer_params<br/>do_remote_prefill=True
    D->>D: 分配目的物理块<br/>delay_cache_blocks=True<br/>进入 WAITING_FOR_REMOTE_KVS
    D->>P: 首次建连：ZMQ 握手拉取<br/>(PP, TP) 握手元数据
    D->>P: 单边异步 NIXL READ<br/>源 VRAM/Host → 目的块
    D->>P: READ 完成后发送完成 Notify
    P->>P: 收齐预期消费者 Notify<br/>上报 finished_sending，释放源块
    D->>D: 可选 H2D / 布局转换 / 尾部清零<br/>上报 finished_recving<br/>下步进入 Decode
```

Pull 模式的完成判据在两端完全解耦：
- **P 侧释放判据**：收齐由异构拓扑计算出的全部预期消费者 Notify（例如某源块被 2 个 D rank 读取时须收齐 2 份 Notify）才释放源块。
- **D 侧就绪判据**：本地全部 READ 句柄完成，且必要的主机中转 H2D 拷贝、布局重排或未覆盖尾部清零全部落盘后，才上报 `finished_recving` 宣告目的 KV 可消费。

对应的 Worker 侧关键调用链如下（NIXL 为整批异步加载，`start_load_kv()` 与 `get_transfer_results()` 均挂载在**第二章 ② `GPUModelRunner.sample_tokens()` → `ActiveKVConnector.post_forward()`**，零计算步则落在 `no_forward()` → `post_forward()`，产出结果经 `KVConnectorOutput` 送入**第二章 ③ `Scheduler.update_from_output()`**）：

```text
NixlPullWorker.start_load_kv(metadata)                               # vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py
  ├─ [D 侧] 遍历 metadata.reqs_to_recv → _logical_to_kernel_block_ids() 展开物理页
  │    └─ _read_blocks_for_req(req_id, meta)
  │         ├─ 远端未建连或注册代数过期 → _background_nixl_handshake()（后台线程完成 ZMQ 握手后入 _ready_requests）
  │         └─ 已建连 → 按 TPMapping 切分源块并调用 _read_blocks() / _read_blocks_mixed() 发起单边 NIXL READ
  ├─ 消费已完成握手队列 self._ready_requests → _read_blocks_for_req()
  ├─ [P 侧] 登记 metadata.reqs_to_send 租约过期时间（换算至本机时钟）
  └─ _send_heartbeats(metadata)                                      # D 侧向 P 发送心跳续期

NixlConnectorWorkerBase.get_transfer_results()                       # vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
  ├─ [P 侧] _get_new_notifs() 累加消费者 Notify，收齐预期数或租约超时 → finished_sending
  └─ [D 侧] 轮询 READ 句柄完成 → 按需执行 H2D 拷贝与 post_process_device_kv_on_receive() → finished_recving / failed_recving
```

### 2. Push 模式：D 侧注册目的页，P 侧后台主动写入

在 Push 模式下，数据搬运由 Prefill 侧的后台 writer 线程主导，适合希望由发送侧统一调度出向带宽或尽快将算完的 KV 推走释放显存的部署：

```mermaid
sequenceDiagram
    participant R as Router / Proxy
    participant P as Prefill 实例<br/>源 / 后台 Writer
    participant D as Decode 实例 (目的)

    R->>P: 发送 Prefill 请求<br/>完成后锁定源块<br/>加入 _push_finished_blocks
    P-->>R: 返回 kv_transfer_params
    R->>D: 转发请求 + kv_transfer_params
    D->>D: 分配目的物理块<br/>进入 WAITING_FOR_REMOTE_KVS
    D->>P: 完成 ZMQ 握手后发 PUSH_REG Notify<br/>前缀 PUSH_REG: + msgpack 目的块信息
    P->>P: 后台 writer 将 PUSH_REG<br/>与已完成的源块配对
    P->>D: 单边异步 NIXL WRITE<br/>源块 → 目的块，完成后发 Notify
    P->>P: WRITE 句柄全部完成<br/>上报 finished_sending，释放源块
    D->>D: 收齐生产者 Notify，按需后处理<br/>上报 finished_recving<br/>下步进入 Decode
```

在 Push 模式下，D 侧后台线程只负责发出 `PUSH_REG` 通知与接收完成通知，不主动发起 RDMA 读写；P 侧以 WRITE 句柄完成作为源块释放判据，D 侧以收齐预期生产者 Notify（及必要接收后处理完成）作为目的块就绪判据。

对应的 Worker 主线程与后台 writer 线程分工如下（`start_load_kv()` 与 `get_transfer_results()` 挂载点与 Pull 相同，均在**第二章 ② `post_forward()`**；`_push_writer_loop()` 则于**第一章第 2 节** Worker 初始化期拉起并常驻后台，由 `start_load_kv()` 投递队列唤醒，不阻塞单步主循环）：

```text
NixlPushWorker.start_load_kv(metadata)                               # vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py
  ├─ [D 侧] 登记 reqs_to_recv，将 push_registrations 入 _reg_send_inbox 并唤醒 writer 线程
  ├─ [P 侧] 将 push_finished_blocks 入 _finished_blocks_inbox 并唤醒 writer 线程；登记源块租约
  └─ _send_heartbeats(metadata)

NixlPushWorker._push_writer_loop()                                   # 独立后台线程，避免阻塞前向主线程
  ├─ [D 侧] _send_registration_to_p() → _ensure_handshake() → _do_send_reg_notif()（发送 PUSH_REG: Notify）
  ├─ [P 侧] 收到 PUSH_REG Notify → _handle_push_reg_notif() 与 _push_finished_blocks 配对
  │    └─ 两侧齐备 → _do_start_push_kv() → _ensure_handshake() → _xfer_blocks_for_req() → _xfer_blocks()（发起单边 WRITE）
  └─ 非 PUSH_REG 的完成 Notify → 转发至 _pending_completion_notifs

NixlPushWorker.get_transfer_results()                                # vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py
  ├─ [P 侧] 轮询 WRITE 句柄完成或租约超时 → finished_sending（并通知 writer 清理源块记录）
  └─ [D 侧] _get_new_notifs() 消费完成通知 → 按需执行接收后处理 → finished_recving / failed_recving
```

### 3. 跨实例握手与异构 TP / 布局页映射 {#kv-nixl-layout}

首次跨实例通信前，Worker 后台线程经 ZMQ `REQ` 向对端 Scheduler 的 ZMQ `ROUTER` 按 `(PP rank, TP rank)` 拉取封装为 msgpack 的 `NixlHandshakePayload`：首先校验 `compatibility_hash`（由 `compute_nixl_compatibility_hash()` 计算），再逐项校验运行时 TP 规模、块大小比值与 KV 内存布局是否落在受支持的兼容组合边界之内，校验通过后注册远端 NIXL Agent 与内存描述符。

在受支持的兼容组合内，NIXL 通过 `TPMapping` / `TransferTopology`（`nixl/tp_mapping.py` 与 `kv_connector/utils.py`）和页展开/后处理完成精确映射（单引擎内布局细节见[单引擎分布式并行篇 TP 副本]({% link _drafts/vllm_v1_distributed_single_engine.md %}#dist-tp)与 [DCP 交错寻址]({% link _drafts/vllm_v1_distributed_single_engine.md %}#dist-dcp)；说明：`kv_cache_groups_tp_replicas()` 也供 Offloading 配置推导副本数，NIXL 具体的源 rank 与槽位选择由 `compute_tp_mapping()` 统一计算）：

![NIXL 异构 TP 切片映射与增量页展开]({{ '/assets/static/vllm_v1/kv_nixl_tp_mapping.svg' | relative_url }})

以 **4 个 KV Head（$$H_{\mathrm{kv}} = 4$$、无头复制、无 CP）的通用 GQA 模型** 为锚点，可以将 NIXL 的地址映射拆解为四个层次：

1. **异构 TP 切片与汇聚（`compute_tp_mapping()`）**：
   - **TP 放大（$$\mathrm{TP}_{P} = 2 \to \mathrm{TP}_{D} = 4$$）**：P-Rank 0 持有 KV Head `{0, 1}`，P-Rank 1 持有 `{2, 3}`。每个 D rank 按 `remote_rank` $$= \lfloor \mathrm{tp}_{d} \cdot \mathrm{TP}_{P} / \mathrm{TP}_{D} \rfloor$$ 选定唯一源 rank，按 `compute_head_offset()` 计算远端块内的头切片偏移（此处 `tp_d % 2`），从 P-Rank 0/1 拉取各自对应的单个 Head；同时 `local_consumers = 2`，P 侧每个源块须收齐 2 份 Notify 才能释放。
   - **TP 缩小（$$\mathrm{TP}_{P} = 4 \to \mathrm{TP}_{D} = 2$$）**：D-Rank 0 向 P-Rank 0 和 P-Rank 1 并发发起 READ，分别写入本地 split handle 的 `fa_slot 0` 和 `fa_slot 1` 拼回完整 2 个 Head。当 P 端存在复制 KV 头（$$\mathrm{TP}_{P} > H_{\mathrm{kv}}$$）时，D 端通过 `np.unique` 对唯一头去重，每个逻辑头只读一份源 rank，避免重复网络流量。
   - **独立边界架构**：复制型 MLA 组各 TP rank 持有完整 Latent，跳过按头切分，直接按对等源 rank 传输；MLA 启用 DCP 交错时走 `TransferTopology.dcp_source_ranks()` 与 `dcp_consumer_count()` 单独计算源 rank 与消费者计数；Mamba Conv/SSM 状态组走独立分片路径，在 $$\mathrm{TP}_{D} < \mathrm{TP}_{P}$$ 时读取全部对应子分片且不做去重。
2. **增量前缀扣除**：当 D 侧本地 `BlockPool` 已缓存部分前缀块时，传输前会跳过已命中的前缀段，仅拉取缺失增量。常规同构/按组路径直接按本地命中块数裁剪源/目的块表；仅在按区域分别维护块表（`block_ids_by_region`）的受限路径下才走 `_apply_prefix_caching_by_region()` 逐区域扣除。
3. **逻辑块号到 Kernel 物理页展开（`_logical_to_kernel_block_ids()`）**：当调度器使用的逻辑块大小大于注意力 kernel 物理页大小（分割比 $$\text{ratio} > 1$$）时，每个待传输的物理全局块号 `blk` 展开为 $$\text{ratio}$$ 个连续 kernel 页 `blk * ratio + {0, ..., ratio - 1}`（如图三中 `blk 12 → k24, k25`）。Mamba/SSM 状态槽维持 1:1 映射，不按 attention ratio 展开。
4. **接收后处理**：若 P 与 D 的块大小不同、布局方向不同（如 `enable_permute_local_kv` 开启 HND↔NHD 转换）或存在异构注意力层，D 侧在字节落地后调用 `post_process_device_kv_on_receive()` 或 `post_process_device_kv_on_receive_heterogeneous_attn()` 完成就地重排，并将尾部未覆盖的子块清零，随后才将请求标记为 `finished_recving`。

### 4. 源块租约、心跳续期与防泄漏回收

在 PD 分离网络中，Router 崩溃、D 实例宕机或请求被拒都可能导致预期的完成 Notify 永不到达。为防止 P 侧显存永久泄漏，NIXL 为每个被 `keep_blocks=True` 锁定的源块附加租约超时（lease timeout）机制：

- 正常在途传输期间，消费端可通过心跳（Heartbeat）通知延长源块租约；
- 一旦超过租约期限仍未收齐通知，P 侧强制触发超时回收，将源块归还本地 `BlockPool`；
- **安全边界**：租约与心跳用于**源端防泄漏与超时回收**，不等价于跨机分布式互斥锁；目的端始终以本地数据接收、后处理与通知判据确认可用性，绝不把源端释放或超时视为目的端就绪。

---

## 四、分层卸载与多级存储：OffloadingConnector 与 Tiering {#connector-offloading}

`OffloadingConnector`（`vllm/distributed/kv_transfer/kv_connector/v1/offloading/`）与底层主机池/分层存储库（`vllm/v1/kv_offload/{cpu,tiering}/`）协同工作，在单引擎 GPU 显存之外构建容量大、延迟可控的多级 KV 缓存体系。

### 1. 卸载键、查找三态与后台异步探测

调度侧使用 `OffloadKey` 唯一索引外部缓存块：其底层编码为 **（前缀块哈希，缓存组编号 `group_idx`）**。配置中的块对齐粒度（如多块聚合为一个 offload chunk）决定参与编码的 chunk 末端块哈希或边界位置，本身并不作为额外第三字段拼入 key。

查询外部命中时，后端区分三种明确状态：
- **`HIT`**：目标 chunk 已在 CPU Primary Pool 就绪，可直接 pin 住并下发加载；
- **`HIT_PENDING`**：目标 chunk 正在从二级存储提升（promotion）或正在由前序请求回写（store in-flight），数据尚未发布，当前不可直接触发 GPU 读取；
- **`RETRY`**：二级存储（如分布式文件系统或对象存储）的存在性探测仍在后台进行。

当启用需要高延迟元数据探测的二级存储时，`AsyncLookupManager` 在后台批量执行存在性查询，期间 `get_num_new_matched_tokens()` 向调度器返回 `(None, False)` 推迟本步准入，待后台探针收齐结果后，下一步调度即可直接命中并启动加载，避免阻塞主调度线程。

### 2. 三类 Worker 作业、错峰提交与同步/异步边界

Scheduler 侧在每步将外部卸载指令拆分为三类作业随元数据下发给 Worker，底层由 `CPUOffloadingWorker`（`vllm/v1/kv_offload/cpu/gpu_worker.py`）管理的三条独立单向传输流（`SingleDirectionOffloadingHandler`）执行批量拷贝（`ops.swap_blocks_batch` 及面向小块 H2D 的 Triton 变体）：`_store_handler`（GPU→CPU 回写）、`_load_handler`（CPU→GPU 常规异步加载）与 `_expedited_load_handler`（CPU→GPU 高优加急加载，避免排在常规大块加载之后）。

| 作业类型 | 触发条件与流分发 | 完成结算方式 |
| --- | --- | --- |
| **`load_jobs`** | 常规命中走 `_load_handler` 异步加载，请求入 `WAITING_FOR_REMOTE_KVS`；命中字节落在 `sync_load_budget_bytes` 内且本步仍至少保留 1 个待算 Token 时，经 `_reserve_sync_load()` 切入 `_expedited_load_handler` 同步等待后同一步直接前向 | 异步路径通过 `end_event.query()` 轮询完成后上报 `finished_recving`；调度侧按 job 聚合后调 `complete_load()` 解 pin CPU 源 chunk |
| **`store_jobs`** | `wait_for_save()` 仅将本步新产出的完整块登记入 `_unsubmitted_store_jobs`，错峰推迟至下一步开头再提交至 `_store_handler`（由 CUDA 流事件保证读到计算流已写完的 KV） | **不经 `finished_sending`**；各 Worker 轮询完成后经 `OffloadingWorkerMetadata.aggregate()` 按 job 聚合 `completed_jobs`，所有预期 Worker 均完成后调度侧调用 `complete_store()` 发布 CPU chunk 索引 |
| **`jobs_to_flush`** | 调度侧检测到即将新分配的 GPU `block_id` 仍处于未完成的 `store_jobs` 读源集合中 | 在 `pre_forward()` 的 `handle_preemptions()` 中强制提交并同步等待对应 `store` DMA event 完成 |

将三类作业放进连续两步（Step $$t$$ → Step $$t+1$$）的执行链，即可看到“**错峰提交写回、按需冲刷复用冲突、多卡聚合后发布索引**”的完整闭环。下述各方法与**第二章单步骨架**一一对应：`OffloadingConnectorScheduler` 三个方法落在**第二章 ① `Scheduler.schedule()`** 的外部查询、块表交接与元数据打包阶段；`OffloadingConnectorWorker` 五个方法依次填入**第二章 ②** 的 `pre_forward()`、`start_load_kv()`（含同步加载时落于 `pre_forward`，纯异步步落于 `post_forward`）、`wait_for_save()`、`get_transfer_results()` 与 `build_connector_worker_meta()`；`KVOutputAggregator.aggregate()` 位于**第二章 ② → ③ 之间**的 Executor 汇总层（创建于第一章第 2 节），`update_connector_output()` 落在**第二章 ③ 步骤 4**：

```text
# Step t：探测命中、执行加载，并在步尾错峰登记写回
OffloadingConnectorScheduler                                         # vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
  ├─ get_num_new_matched_tokens() → _lookup() / _reserve_sync_load() # 查 CPU Primary / 二级异步探测，并按预算判定同步快路径
  ├─ update_state_after_alloc()                                      # 绑定目的块与源块追踪
  └─ build_connector_meta() → _build_store_jobs()                    # 生成本步 load_jobs / store_jobs / jobs_to_flush

OffloadingConnectorWorker                                            # vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py
  ├─ handle_preemptions(meta)                                        # 弹出 jobs_to_flush 并提交上步 _unsubmitted_store_jobs，wait(jobs_to_flush)
  ├─ start_kv_transfers(meta)                                        # 兜底提交未发写任务；同步 load 走 expedited=True + wait()，异步 load 直接 submit_load()
  ├─ prepare_store_kv(meta)                                          # wait_for_save() 调用：仅将本步 store_jobs 暂存入 _unsubmitted_store_jobs（推迟至 Step t+1）
  ├─ get_finished()                                                  # 非阻塞轮询 end_event.query()：记录 completed_jobs，仅对异步 load 上报 finished_recving
  └─ build_connector_worker_meta()                                   # 上报本步 OffloadingWorkerMetadata(completed_jobs, transfer_stats)

# Step t+1：冲突冲刷、多 Rank 聚合与索引发布
OffloadingConnectorWorker.handle_preemptions(meta)                   # 提交 Step t 滞留写任务；若新分配复用未写完的 GPU block_id，在此 wait(jobs_to_flush)
KVOutputAggregator.aggregate()                                       # 跨 Rank 累加 OffloadingWorkerMetadata.completed_jobs
OffloadingConnectorScheduler.update_connector_output()
  └─ job_status.pending_count 递减至 0
       ├─ store 作业 → manager.complete_store()                      # 正式发布 CPU chunk 索引，并异步触发二级 Cascade
       └─ load  作业 → manager.complete_load()                       # 解除 CPU 源 chunk 的 pin 保护
```

围绕上述闭环，三项核心设计决定了 Offloading 的延迟与正确性边界：

1. **全链路同步与异步边界**：整个 Offloading 数据面默认全异步推进——包括三条 handler 上的 `transfer_async()` 提交、`get_finished()` 的 `end_event.query()` 非阻塞轮询，以及二级存储的 `AsyncLookupManager` 探测、Promotion 提升与 Cascade 级联下沉。整个生命周期内**仅有两处会调用 `worker.wait()`（底层 `event.synchronize()`）阻塞主线程**：
   - `handle_preemptions()` 中的 `wait(jobs_to_flush)`：保护即将被新分配覆写的 GPU 源块；
   - `start_kv_transfers()` 中的 `wait(sync_job_ids)`：等待本步走 `_expedited_load_handler` 的同步小命中加载完毕，确保紧随其后的模型前向直接读到完整 KV。
2. **`store_jobs` 错峰推迟至 Step $$t+1$$ 提交的机理**：Step $$t$$ 步尾 `wait_for_save()` 所处的时间点紧贴模型前向结束与 Token 采样结果 GPU→CPU（D2H）回传。若在此刻立刻发射大块 KV 的 GPU→CPU DMA，会与采样回传争抢同一条 PCIe D2H 通道，直接拉长当步出词延迟。`prepare_store_kv()` 仅将任务入队 `_unsubmitted_store_jobs` 而不发射 DMA，延后至 Step $$t+1$$ 开头的 `handle_preemptions()` 再调用 `submit_store()`，既避开了 Step $$t$$ 的采样回传关键路径，又使 Step $$t$$ 的 KV 回写与 Step $$t+1$$ 的模型前向计算在独立 stream 上并发重叠。数据安全由两道机制共同守住：
   - **GPU 侧流依赖（防提前读）**：`transfer_async()` 提交前调用 `stream.wait_stream(current_platform.current_stream())`（仅在设备侧挂接流事件依赖，不阻塞 CPU），同时 GPU→CPU 写方向保持 `CU_MEMCPY_SRC_ACCESS_ORDER_STREAM`（`is_src_access_order_any=False`），严格保证 DMA 仅在计算流写完 KV 后才启动读取；
   - **冲突屏障（防复用覆盖）**：若 Step $$t+1$$ 新分配的块号命中仍在排期或搬运中的源块，调度侧将其列入 `jobs_to_flush`，在 `handle_preemptions()` 强制先提交并同步等完 DMA，再进入本步前向。
3. **异步 `load` 跨步推进与小命中同步快路径的权衡**：
   - **发射时机（H2D 与 D2H 分离）**：与 `store_jobs` 不同，`load_jobs` 属于 CPU→GPU（H2D）方向，不与步尾采样 D2H 回传竞争带宽。纯异步步中，`ActiveKVConnector` 在 Step $$t$$ 的 `post_forward()` 立刻调用 `start_kv_transfers()` 发射 H2D DMA（若同一步存在同步加载，则随 `pre_forward()` 一并异步入队 `_load_handler`，`wait()` 仅等待 `sync_job_ids`），既避开前向算子发射关键路径，又尽早启动拷贝。同时，`load` 流同样挂接 `stream.wait_stream(compute_stream)` 以避免与前序步骤的物理块清零发生写竞争，且因源端主机内存不受并发 GPU 写入影响，可安全开启 `CU_MEMCPY_SRC_ACCESS_ORDER_ANY` 允许驱动流水化源端读取。
   - **跨步执行与同步快路径的取舍**：在连续批处理下，大上下文 KV 的 CPU→GPU 拷贝耗时可达毫秒级，若在当步同步等待会拖慢同批全部其他活跃请求；将单个异步加载请求置入 `WAITING_FOR_REMOTE_KVS` 跨步完成，可让其他请求照常前向，把 DMA 隐藏在批次计算之中（若遇到二级存储后台探测/Promotion 未就绪或异步调度 `deferred_loads` 栅栏，加载发射亦顺延至后续步）。反之，当命中字节量很小（落在每步每卡 `sync_load_budget_bytes` 预算内且该请求仍至少有 1 个待算 Token）时，DMA 仅需微秒级，跨步排队反而会凭空增加 1–2 个调度步的 TTFT；此时 `_reserve_sync_load()` 将其切入 `_expedited_load_handler` 同步快路径，以微秒级等待换取同一步即刻前向。

对比 NIXL 与 Offloading 保护源块的两种截然不同的工程取舍：NIXL 在跨机 RDMA 读取期间通过 `keep_blocks=True` 与 `finished_sending` 长期锁定请求级源块；而 Offloading 的 GPU→CPU 带宽远高于网络且属于本机异步缓存，因此允许请求先归还 GPU 块给 `BlockPool`，再以细粒度的 `block_id` 冲突追踪 + `jobs_to_flush` 按需屏障避免覆盖，同时以 `completed_jobs` 聚合确保多卡全部写完后才对外暴露主机缓存。

### 3. Host Pool 淘汰保护与多级 Tiering 中转

```d2
direction: right

gpu: GPU BlockPool\n(显存热区) {
  class: stage
}

cpu: CPU Host Pool (Primary)\n固定预算 Pinned RAM · LRU / ARC {
  class: group
  direction: down
  active: Pin 保护区\n(加载 / 回写 / Promotion 在途) {class: rank}
  evictable: 可驱逐缓存区\n(已发布，可命中或淘汰) {class: stage}
}

tier2: Secondary Tier (多级共享介质)\nLocal FS / Object Store / P2P / KVCR {
  class: endpoint
}

gpu <-> cpu: 异步 DMA / Expedited 同步\n(swap_blocks_batch) {class: edge-label}
cpu -> tier2: GPU→CPU 完成后异步 Cascade\n(背压时降采样或跳过) {class: edge-label}
tier2 -> cpu: 二级命中先异步 Promotion\n(不直接走二级→GPU) {class: edge-label}
```

- **固定预算 Host Pool（`cpu/manager.py`）**：启动期一次性分配固定容量的 pinned host memory chunk 池，按 LRU 或 ARC 维护可驱逐队列。任何正在被加载、回写或 promotion 引用的 chunk 都会被 pin 住而免于淘汰。若池内所有 chunk 均被保护、无空闲额度可分配，系统直接放弃本次缓存写入（优雅降级），绝不阻塞 GPU 主推理链路。
- **两级中转枢纽**：二级存储始终以 CPU Primary Pool 为中转层。读取命中二级存储时先异步提升至 CPU Host Pool，再触发 Host → GPU DMA；写入则在 GPU → CPU 完成后异步级联下沉至二级介质，二级写入遇到 I/O 背压时按策略降采样或跳过，保持主机热区与 GPU 前向的延迟稳定。

### 4. GPU 源块复用冲突与 V2 Runner 顺序边界

当请求结束后 GPU 块归还 `BlockPool`，后台 `store_jobs` 可能仍在排期等待读取这些块。调度侧持续维护仍在被后台写任务引用的 GPU `block_id` 集合：一旦后续分配重新选出其中的块号，调度侧立即将对应写任务加入本步 `jobs_to_flush`，指示 Worker 同步等完 DMA。

需要留意 V2 Runner 中的一个精确执行顺序边界：在 `GPUModelRunner` 的单步执行中，`update_requests()`（包含输入批次同步以及特定混合/稀疏架构需要的物理块清零与 CoW 拷贝）发生在 `ActiveKVConnector.pre_forward()` 之前，而 `jobs_to_flush` 是在 `pre_forward()` 的 `handle_preemptions()` 内触发的。这意味着 `jobs_to_flush` 严格保证位于本步模型前向计算之前，但晚于 `update_requests()` 中的清零/CoW 动作；当混合模型同时启用后台卸载与块清零/CoW 路径时，须明确这一边界并以分配层约束或配置隔离保证安全。

### 5. 规范化页映射（`CanonicalPageMapping`）与跨拓扑共享

为了让不同并行拓扑的实例能共享二级存储中持久化的 KV 文件，`offloading/canonical_mapping.py` 引入了 `CanonicalPageMapping`：它是整个卸载栈中唯一感知 `(TP, DCP, PCP)` 并行参数的模块，通过字节级描述原语 `CopyRun(local_offset, canonical_offset, fragment_size, num_fragments, local_stride, canonical_stride)` 将每个 Worker 的局部页映射到去并行化的**规范页（Canonical Page）**（涵盖该层全部 KV head 与 $$B \times \text{DCP} \times \text{PCP}$$ 个连续逻辑 Token），下游存储层仅执行字节搬运。

![Offloading 规范化页映射 CanonicalPageMapping]({{ '/assets/static/vllm_v1/kv_offload_canonical_page.svg' | relative_url }})

结合上图纯 MLA 示例（写方 `TP=2, DCP=2, interleave=2, block_size=4` 与同模型读方 `TP=2, DCP=1, block_size=8`，双方覆盖相同的 8 Token 逻辑块与兼容页几何），其核心机制包含四项要点：

1. **字节坐标规约与合并**：`_interleave_cp_tokens()` 按 `interleave` 步幅把各 DCP rank 交错持有的局部字节行放回连续规范位置，再由 `_coalesce_runs()` 合并相邻片段（单 rank 连续读取如读方实例 B 可合并为 1 条整页 `CopyRun`）。图中的 `T0–T7` 仅用于直观示意逻辑位置，实际 `CopyRun` 全程按字节偏移与字节步幅执行。
2. **多副本写方选举**：当多个 TP rank 持有相同的规范页副本（如 MLA 且 $$\text{TP} > \text{DCP}$$，或复制 GQA 头）时，通过 `num_writers` 与 `writer_index` 按 `block_id % num_writers` 轮询选出唯一写方，将写带宽分摊到各 rank 且消除重复写入。
3. **启动期严格校验与 Fail-Closed 降级**：注册显存时，`_verify_tiling()` 对每一层执行双重精确划分断言——每个 rank 的 `CopyRun` 须无重叠无遗漏覆盖 `[0, local_page_size)`，且对任意 `block_id` 选出的写方集合须精确铺满 `[0, canonical_page_size)`。对于逐 token-head 量化、Mamba/SSM 或未识别布局，`_opaque_fallback_mapping()` 采取 Fail-Closed 降级，按 `canonical_offset = rank * page_size` 独立拼接并标记 `parallelism_agnostic=False`，安全退回同拓扑复用。
4. **基线 `0c81a0371` 的跨实例复用前提**：共享规范页要求两侧不仅具备相同的 `canonical_format_id`（`v1-nhd` 或 `v1-hnd`），还必须匹配模型名称、dtype、`tokens_per_hash`、`kv_cache_groups` 定义以及兼容的页几何。此外，在固定基线 `0c81a0371` 中，`CanonicalPageMapping` 已支持推导出 `DCP/PCP > 1` 的去交错字节映射，但 `FileMapper` 的跨并行拓扑命名空间放开条件 `is_parallelism_agnostic` 目前仍要求 `DCP = PCP = 1` 且 `world_size == tp_size`（即面向异构 TP 的 GQA/MLA 共享；启用 CP 时 `parallelism_agnostic=False`，命名空间仍保留并行参数以保证隔离）。

---

## 五、HMA 混合架构、多后端组合与容错语义 {#connector-multi-fault}

第三章与第四章分别展开了横向 PD 分离与纵向分层卸载的单一后端实现；在真实生产集群中，二者之上还会叠加三类正交的横切复杂度——异构多组模型（HMA）、多后端组合（`MultiConnector`）与多 Rank 故障收敛。对应到**第二章单步骨架**，第 1 节 HMA 重放判定落在**第二章 ① 阶段 1**（`_update_waiting_for_remote_kv()`），第 2 节 `MultiConnector` 作为透明代理壳包在**第二章 ①②③ 全部 Connector 钩子外层**，第 3 节失败聚合与恢复落在**第二章 ② → ③ 之间**（`KVOutputAggregator`）及 **③ 步骤 2**（`_handle_failed_recving()` / `_handle_invalid_blocks()`）。

### 1. HMA 多组部分恢复与有界重放 {#connector-hma}

在混合内存架构（HMA）模型中，不同缓存组保存着语义截然不同的状态。沿用[调度器篇]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})中的 **DeepSeek-V4.1 Flash（`G0`–`G3`）** 案例（`G0`/`G1` 为 128 Token 滑动窗口组，`G2` 为全历史长上下文组，`G3` 为环形压缩器工作组）：外部共享缓存或 `OffloadingConnector` 通常仅持久化跨请求可复用的长历史组 `G2`，而 PD 分离传输（如 NIXL）则会迁移全部 `G0`–`G3` 物理块。

当外部加载完成后，调度器在下一次 `schedule()` 中按缓存组集合精确判定是否触发有界重放：

```text
Scheduler._handle_blocked_waiting_request(req)                       # vllm/v1/core/sched/scheduler.py
  └─ _update_waiting_for_remote_kv(req)
       ├─ kv_cache_manager.cache_blocks(req, req.num_computed_tokens)
       ├─ window_loaded = _load_restores_replay_window(req)          # 检查重放组 ID 集合 ⊆ connector.get_loaded_kv_cache_group_ids(req)
       └─ _mark_prefix_replay(req, num_computed_tokens, window_loaded)
            ├─ window_loaded=False（如仅恢复 G2 的 8192 Token）
            │    └─ 置 replay_start = 8064，num_computed_tokens 回退 128 至 8064
            │       → 前向阶段在 [8064, 8192) 掩码 G2 写槽位以保护已加载块，同时重算重建 G0/G1 滑窗与 G3 状态
            └─ window_loaded=True（如 NIXL 完整迁移 G0–G3）
                 └─ replay_start = 0，直接从 8192 推进，无需重放
```

对于 Attention 与 Mamba/SSM 混合模型，存在另一套独立的边界对齐机制：当本地缓存与外部存储的命中边界出现分歧时，声明了 `supports_divergent_local_hybrid_hits=True` 的 Connector 允许调度器协调对齐局部命中与边界 Mamba 状态恢复，服务于循环状态型混合模型。

### 2. `MultiConnector` 的多后端组合规则

生产部署经常需要将两个正交的 Connector 组合在同一实例中（例如在 Decode 实例上用 NIXL 从 Prefill 池拉取新算的 KV，同时用 `OffloadingConnector` 将热点前缀沉淀到主机内存与共享存储）。`MultiConnector`（`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`）通过如下分发链编排子 Connector 列表：

```text
MultiConnector                                                       # vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py
  ├─ [查询阶段] get_num_new_matched_tokens(req, num_computed)
  │    └─ 按配置顺序遍历全部子 Connector：
  │         ├─ 任一子返回 None → 立即返回 (None, False) 推迟本步查询
  │         └─ 全子返回确定整数 → 选中配置顺序中首个 toks > 0 的子负责加载（不取最大、不拼接）
  ├─ [分配通知] update_state_after_alloc(req, blocks, num_ext)
  │    └─ 向全部子传递真实 KVCacheBlocks：仅选中加载者收到 num_ext > 0，其余子均收到 0（供保存/追踪）
  └─ [终态释放] request_finished[_all_groups](req, block_ids)
       ├─ 遍历全部子：若两子返回的 kv_transfer_params 存在键名冲突 → 抛出 RuntimeError
       ├─ 若 k > 1 个子返回 keep_blocks=True → 记录 _extra_async_saves[req_id] = k - 1
       ├─ build_connector_meta() → 经 MultiKVConnectorMetadata.extra_async_saves 下发 Worker
       └─ Worker.get_transfer_results() → 每收到一个子 finished_sending 即递减计数，归零后统一上报释放源块
```

除上述分发链外，`MultiConnector` 还施加两条静态与运行期约束：
- **属性交集与并集**：仅当全部子均支持 HMA（`all_children_support_hma`）时才允许混合多组；仅当全部子均支持休眠时 `supports_sleep_mode()` 为真；任意子要求分段图时 `requires_piecewise_for_cudagraph()` 为真；所有子声明的非空 `get_required_kvcache_layout()` 必须一致，否则启动即报错。
- **失败不跨子重试**：子 Connector 上报的 `failed_recving` 与 `invalid_block_ids` 直接取并集上报调度器，不自动切换至下一个子 Connector 重新加载。

### 3. 多 Rank 失败聚合与恢复策略

跨多卡并行部署时，任何单个 Worker 的网络读取异常都必须收敛为全局一致的调度决策，防止部分 rank 推进、部分 rank 挂起引发集合通信死锁。多 Rank 聚合与调度侧恢复的完整调用链如下：

```text
# 1. 多 Rank 终态聚合（Executor 层）
各 Worker.post_forward() → get_transfer_results() / get_block_ids_with_load_errors()
  └─ KVOutputAggregator.aggregate(outputs)                           # vllm/distributed/kv_transfer/kv_connector/utils.py
       ├─ 按 get_finished_count()（默认等于参与计算的 Worker 数）对 finished_sending / finished_recving 计齐
       ├─ 暂存各 rank 上报的 failed_recving，待该请求收齐全部所需 rank 终态后一并输出（失败本身计入接收终态）
       └─ 合并 invalid_block_ids 与可归约的 kv_connector_worker_meta

# 2. 调度侧按 kv_load_failure_policy（默认 "fail"，可选 "recompute"）恢复
Scheduler.update_from_output()                                       # vllm/v1/core/sched/scheduler.py
  ├─ [请求级失败：failed_recving，所有 HMA 多组模型强制使用]
  │    └─ _handle_failed_recving(failed_recving)
  │         ├─ policy="fail"      → 返回受影响请求集合，主循环直接中止请求并输出错误终态
  │         └─ policy="recompute" → 清零 request.num_computed_tokens 并记入 failed_recving_kv_req_ids
  │                                  → 下步 _update_waiting_for_remote_kv() 调 kv_cache_manager.free() 释放块并重入队
  └─ [块级失败：invalid_block_ids，仅限单组扁平块路径]
       └─ _handle_invalid_blocks(invalid_block_ids, num_scheduled_tokens)
            ├─ 多组缓存（len(kv_cache_groups) > 1）→ 直接抛出 RuntimeError（块号仅组内唯一）
            ├─ policy="fail"      → 同步加载路径调 kv_cache_manager.evict_blocks() 逐出坏块及下游块，抑制采样并中止请求
            └─ policy="recompute" → 截断至首个坏块前保留完好前缀，下步按需 record_blocks_for_zeroing() 后重调度
```

> **后端容错能力边界**：`recompute` 恢复路径面向网络/跨实例传输异常（如 NIXL 远端断连或租约超时），请求重调度时仍可复用本地已缓存的健康前缀；在基线 `0c81a0371` 中，`OffloadingConnector` 的本地 GPU-CPU DMA Worker 对搬运任务采用直接断言成功，不作为通用失败回退路径。

---

## 六、可观测性、KV Events 与源码导航 {#connector-observability}

### 1. 运行期指标与排查信号

KV Connector 体系内置了与引擎统计和 Prometheus 指标打通的可观测接口（`KVConnectorStats`、`KVConnectorPromMetrics` 与 `CacheHitSource`）：

- **外部命中归因**：`get_external_cache_hit_sources()` 区分本地显存前缀命中与外部不同层级/后端的命中来源，`MultiConnector` 自动按被选中的加载子 Connector 归因，便于评估 CPU Host Pool、二级共享存储或 P 池命中的实际收益。
- **传输性能与容量压力**：核心排查维度包括外部传输延迟与字节吞吐、`WAITING_FOR_REMOTE_KVS` 队列滞留时长、NIXL 源块租约超时计数（定位 D 侧掉线或 Router 漏转发），以及 Offloading Host Pool 的写入丢弃（drop）与 `jobs_to_flush` 冲刷频率（定位主机内存预算不足或二级写入背压）。

### 2. KV Events 与外部缓存感知路由

为了帮助集群上游的缓存感知路由器（Cache-Aware Router）把具有相同前缀的请求路由到已经热缓存该前缀的实例，Connector 支持经 `take_events()` 与 `get_kv_connector_kv_cache_events()` 对外发布 `KVCacheEvent`（路由器本身独立于 vLLM 引擎之外运行）：

- **自描述事件负载（`OffloadingEventsTracker`）**：Offloading 后端提供 opt-in 的事件追踪器，在块写入/驱逐主机与多级缓存时向外部广播事件。在基线 `0c81a0371` 中，Full Attention 缓存组已支持完整的自描述负载，而 SWA 与 SSM 组仍保留占位负载。
- **消费者幂等与引用计数要求**：当多个请求或并行副本共享同一前缀哈希时，同一个块的发布事件可能被重复推送；外部路由器或事件消费者在维护全局前缀索引时必须执行幂等去重或引用计数。

### 3. 设计总结与源码导航

vLLM V1 KV Connector 通过“**控制面窄状态机 + 数据面零侵入钩子**”，将跨机 PD 分离与本地多级卸载收敛为一套高度可组合的运行时架构：
- **清晰的关注点分离**：Scheduler 仅面对“外部命中长度、是否异步、恢复组集合、块表交接、源块延迟释放与失败集合”六个原语；所有网络握手、DMA stream、页重排与存储淘汰均收敛在各后端内部。
- **严格的安全不变量**：延迟哈希登记阻断脏页可见性，序号栅栏与 `jobs_to_flush` 阻断跨步与复用覆盖，多 Rank 终态聚合确保失败不致死锁，`_verify_tiling()` 与 Fail-Closed 降级守住跨拓扑共享的字节正确性底线。

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| 配置、失败策略与工厂 | `vllm/config/kv_transfer.py::KVTransferConfig`；`vllm/distributed/kv_transfer/kv_connector/factory.py::KVConnectorFactory` |
| 顶层协议、HMA 与指标 | `vllm/distributed/kv_transfer/kv_connector/v1/base.py::{KVConnectorBase_V1,SupportsHMA}`；`vllm/distributed/kv_transfer/kv_connector/v1/metrics.py` |
| 调度接入、延迟加载与恢复 | `vllm/v1/core/sched/scheduler.py::Scheduler.{schedule,update_from_output,_drain_deferred_loads,_update_waiting_for_remote_kv,_handle_failed_recving,_handle_invalid_blocks}`；`vllm/v1/core/sched/output.py::{SchedulerOutput,KVConnectorBlockState}` |
| Worker 驱动与逐层钩子 | `vllm/v1/worker/gpu/kv_connector.py::ActiveKVConnector`；`vllm/v1/worker/gpu/model_runner.py`；`vllm/model_executor/layers/attention/kv_transfer_utils.py` |
| API 与引擎参数透传 | `vllm/v1/request.py::Request`；`vllm/v1/engine/output_processor.py`；`vllm/entrypoints/openai/{chat_completion,completion}/` |
| NIXL PD 分离（Pull / Push） | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/{connector,metadata,tp_mapping,base_scheduler,base_worker,pull_scheduler,pull_worker,push_scheduler,push_worker}.py` |
| Offloading 与多级 Tiering | `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`；`vllm/distributed/kv_transfer/kv_connector/v1/offloading/{config,scheduler,worker,canonical_mapping}.py`；`vllm/v1/kv_offload/{base.py,file_mapper.py,cpu/,tiering/}` |
| 组合编排与多 Rank 聚合 | `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py::MultiConnector`；`vllm/distributed/kv_transfer/kv_connector/utils.py::{KVOutputAggregator,TransferTopology}` |

### 系列前后衔接

- [启动与模型抽象]({% link _drafts/vllm_v1_startup.md %})：静态配置、模型构建、`G0`–`G3` 分组规划与显存张量绑定，是 KV Connector 注册显存与校验兼容性的起点。
- [请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})：串联 OpenAI API、`SamplingParams`、`EngineCoreRequest`、`OutputProcessor` 与流式响应主线，承接本文 `kv_transfer_params` 的端到端流转。
- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %})：本地 `BlockPool`、链式前缀哈希、`MambaManager` 边界状态与分布式块映射，是理解外部键构造与源块保护的基础。
- [调度器与单步执行闭环]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})：聚焦单步预算、抢占、异步调度占位与 DeepSeek-V4.1 Flash 的 SWA 有界重放主干。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：展开 V2 Runner 组织输入批次、执行块清零/CoW、模型前向与驱动 `ActiveKVConnector` 的精确上下文。
- [单引擎分布式并行]({% link _drafts/vllm_v1_distributed_single_engine.md %})：分布式体系第一层，剖析单个 `EngineCore` 内的 TP、PP、PCP 与 DCP 张量布局，与本文 NIXL 异构映射及 `CanonicalPageMapping` 直接对接。
- [大规模 MoE 分布式并行]({% link _drafts/vllm_v1_distributed_moe.md %})：分布式体系第二层，展开跨引擎 DP 锁步与 Wide-EP；PD 分离集群中 P 池与 D 池可各自独立运行 Wide-EP，两池之间经本文的 KV Connector 按请求交接状态。
