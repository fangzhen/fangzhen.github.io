---
layout: post
title: "vLLM V1 架构与实现：外部 KV 传输、PD 分离与分层卸载（KV Connector）"
tags: llm vllm architecture distributed-systems memory-management
date: 2026-11-23
update: 2026-11-26
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm (baseline: 0c81a0371) -->

## 外部 KV 传输的整体抽象与接口契约

当推理负载超出单实例 GPU 显存容量，或集群采用 Prefill 与 Decode 物理分离（PD 分离）架构时，KV Cache 需要跨越进程、主机内存乃至节点边界流转。vLLM V1 将 PD 分离、主机内存/多级存储卸载以及外部共享缓存系统统一收口至 **V1 KV Connector** 框架（`vllm/distributed/kv_transfer/kv_connector/v1/`），源码基线沿用提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)。

### 1. 外部传输面临的四项核心问题

1. **跨实例与跨介质寻址**：P 与 D 各自维护独立的物理块池，且可能存在异构 TP、异构块大小、不同布局或混合多组（HMA）；Connector 必须把控制面的逻辑块号精确映射到对端或次级介质的物理字节区域。
2. **I/O 与计算重叠**：网络 RDMA/NVLink 与 PCIe DMA 延迟远高于单步 Decode，系统需要通过异步状态机或逐层流水把搬运隐藏在其余请求的前向计算之后。
3. **源块生命周期保护**：请求在源端完成后，其物理块若仍在被异步发送或 DMA 读出，必须延迟归还本地 `BlockPool`，防止新请求覆写正在传输的页面。
4. **部分覆盖、HMA 重放与容错**：外部加载可能只覆盖部分缓存组（例如仅搬运长历史组而不搬运滑窗组），或在网络故障时中途失败，系统需要清晰的状态回退与重算语义。

### 2. 后端全景与 `KVConnectorBase_V1` 双侧契约

在基线 `0c81a0371` 中，`kv_connector/v1/` 收录了多类生产后端：
- **PD 分离**：`nixl/`（拆分为 `NixlPullConnector` 与 `NixlPushConnector`）、`mooncake/`、`moriio/`；
- **分层卸载与外部缓存**：`offloading_connector.py` + `offloading/`（底层主机池与多级 tiering 位于 `vllm/v1/kv_offload/{cpu,tiering}/`，包含 CPU、P2P、文件、对象存储等）、`lmcache_connector.py`、`hf3fs/`、`hisparse/`、`flexkv_connector.py`；
- **组合编排**：`multi_connector.py`（`MultiConnector`）。

所有后端均在 Scheduler 进程与 Worker 进程中各实例化一份对应 `role`（`SCHEDULER` 或 `WORKER`；该角色表示进程位置，正交于 `kv_producer`/`kv_consumer` 业务身份），并通过 `KVConnectorBase_V1`（`vllm/distributed/kv_transfer/kv_connector/v1/base.py`）与可选混入 `SupportsHMA` 履行窄接口契约：

#### Scheduler 侧外部接口

| 接口方法 | 核心语义与不变量 |
| --- | --- |
| `get_num_new_matched_tokens(request, num_computed_tokens)` | 查询在本地前缀之外、外部当下可提供的最大连续前缀长度，返回 `(num_tokens, load_async)`（首项为 `int` 或 `None`）；首项为 `None` 表示推迟至后续步再查；命中为 `0` 时 `load_async` 必为 `False` |
| `get_loaded_kv_cache_group_ids(request)` | 声明本次外部加载实际恢复的缓存组集合；调度器据此决定是否仍需触发 SWA bounded replay |
| `update_state_after_alloc(request, blocks, num_external_tokens)` | 交接调度器刚分配的目的块表；异步加载路径在“分配接收块”与“接收完成后追加块”两个时机可能被调用两次；`num_external_tokens == 0` 时不发起加载 |
| `build_connector_meta(scheduler_output)` | 快照并消费本步待下发的传输指令；原则上不修改 `scheduler_output`（同步读取保证完整覆盖时可排除对应块的清零名单） |
| `request_finished(request, block_ids)` / `SupportsHMA.request_finished_all_groups(request, block_ids)` | 请求结束前恰调用一次，返回 `(keep_blocks, kv_transfer_params)`；`keep_blocks=True` 指示调度器暂缓释放源块，直至后续 `finished_sending` 聚合到达 |
| `update_connector_output(connector_output)` | 消费 Worker 聚合回传的发送完成、接收完成与失败状态，驱动等待态恢复或源块释放 |

#### Worker 侧外部接口

| 接口方法 | 核心语义与不变量 |
| --- | --- |
| `register_kv_caches(kv_caches)` / `unregister_kv_caches()` | 启动期注册 GPU/Host KV 内存区域（如 RDMA MR 或 pinned memory），休眠/恢复时解绑与重建 |
| `bind_connector_metadata(metadata)` / `clear_connector_metadata()` | 绑定与清理本步由 Scheduler 下发的传输元数据 |
| `handle_preemptions(scheduler_output)` | 在前向之前响应被抢占请求或冲刷冲突的挂起 DMA 写任务 |
| `start_load_kv(forward_context)` | 启动本步加载任务（同步加载在 forward 前执行，纯异步加载可延后至 post-forward 避免阻塞计算启动） |
| `wait_for_layer_load(layer_name)` / `save_kv_layer(layer_name, kv_layer, attn_metadata)` | 逐层流水钩子，由注意力层装饰器在单层计算前后触发 |
| `wait_for_save()` | 步尾保存收尾钩子，具体语义由后端界定（如提交 host staging、准备下步异步 store 或等待逐层写出完成） |
| `get_transfer_results()` / `get_block_ids_with_load_errors()` | 上报本步已完成的发送集合、接收终态集合以及加载失败的请求或块 ID |

---

## 一、传输时序模型：同步、整批异步与逐层流水 {#connector-timing}

Scheduler 与 V2 Worker（`vllm/v1/worker/gpu/kv_connector.py::ActiveKVConnector`）围绕“加载何时阻塞前向”和“传输按整批还是逐层驱动”形成三种运行模式。

### 1. 同步加载与异步加载状态机

当请求在 `WAITING` 队列查得外部命中后，状态机按 `load_async` 分叉：

```mermaid
flowchart TD
    Lookup["WAITING 查询本地 + 外部命中"] -->|"load_async = False<br/>分配目的块并立即入本步批次"| SyncExec["同步加载执行<br/>pre_forward 阻塞加载后同一步前向"]
    Lookup -->|"load_async = True<br/>delay_cache_blocks = True"| WaitingRemote["WAITING_FOR_REMOTE_KVS<br/>其他请求正常前向；post_forward / 无计算步推进异步传输"]
    SyncExec --> Running["RUNNING<br/>正常调度推进"]
    WaitingRemote -->|"Worker 上报 finished_recving<br/>(含全 rank 聚合)"| Ready["接收就绪<br/>下步登记前缀哈希并按组判定重放"]
    Ready --> Running
    WaitingRemote -->|"上报 failed_recving<br/>(按 fail / recompute 处理)"| Failed["加载失败回退 / 报错"]
```

异步加载路径有两项关键安全不变量：
- **延迟登记前缀哈希（`delay_cache_blocks=True`）**：目的物理块虽已分配给请求，但在外部字节真正落盘前禁止写入本地 `BlockPool` 哈希索引，防止其他请求提前命中未就绪的脏块。
- **无前向步仍驱动传输**：即使某一步没有常规计算 Token（所有请求均在等待远程 KV），Worker 仍执行完整的 Connector 前后置钩子推进挂起传输并回收完成通知。

### 2. 整批异步传输 vs 逐层流水重叠

| 维度 | 整批异步模式（NIXL、OffloadingConnector） | 逐层流水模式（如 LMCache `use_layerwise`） |
| --- | --- | --- |
| 逐层钩子 | `wait_for_layer_load` 与 `save_kv_layer` 为空实现 | 注意力层装饰器每层触发 `wait_for_layer_load`（算前等当前层）与 `save_kv_layer`（算后异步发当前层） |
| 重叠粒度 | 请求 A 的整批远程读写与请求 B 的完整前向计算重叠 | 同一请求内部第 $k$ 层的计算与第 $k+1$ 层的加载、第 $k-1$ 层的保存流水重叠 |
| CUDA Graph 兼容 | 不依赖层间 Python 钩子，兼容整图（`FULL`）与分段图 | 依赖层间 Python 钩子推进生成器，须使用 `PIECEWISE` 分段图（`requires_piecewise_for_cudagraph`） |
| `start_load_kv` 触发点 | 若本步含 `has_sync_kv_loads` 则在 `pre_forward` 启动；纯异步步延至 `post_forward` 避免阻塞算子发射 | `pre_forward` 初始化逐层拉取生成器，随后逐层推进 |

需要特别留意 `wait_for_save()` 的语义边界：**它并非所有后端统一的“全部 I/O 落盘同步屏障”**——例如 NIXL 可在此执行主机中转拷贝，而 `OffloadingConnector` 在此仅缓存待回写任务、推迟至下一步启动阶段再提交 DMA，避免拖慢本步采样关键路径。

---

## 二、PD 分离：NIXL Connector（Pull 与 Push） {#connector-nixl}

NIXL Connector（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/`）面向高吞吐 Prefill/Decode 分离部署，默认通过 UCX 后端自动适配底层拓扑（RDMA、TCP、CUDA IPC 或启用 GB/VMM 分配器后的跨节点 NVLink MNNVL）。基线实现按数据流主导方拆分为 **`NixlPullConnector`（默认）** 与 **`NixlPushConnector`** 两族。

### 1. Pull 模式与 Push 模式的控制流

两种模式均由路由层先将请求发往 P 实例完成 Prefill；P 在请求结束时经 `request_finished` 锁定源块并返回携带远端引擎标识、请求 ID、握手地址及分组块 ID 的 `kv_transfer_params`，路由层随即将该参数透传给 D 实例：

```mermaid
sequenceDiagram
    participant P as "Prefill 实例 (源)"
    participant D as "Decode 实例 (目的)"

    Note over P,D: "Pull 模式（默认）：D 主动 RDMA/NVLink READ"
    P-->>D: "通过 Router 传递 kv_transfer_params (源块 ID + 握手地址)"
    D->>D: "分配本地目的块，置 WAITING_FOR_REMOTE_KVS"
    D->>P: "首次跨实例通信：ZMQ OOB 元数据握手"
    D->>P: "异步 NIXL READ (源 VRAM/Host → 目的块) + 完成后发 Notify"
    P->>P: "收齐预期消费者 Notify → 释放源块租约"
    D->>D: "可选后处理/H2D → 退出等待态进入 Decode"

    Note over P,D: "Push 模式：D 注册目的页，P 后台主动 WRITE"
    D->>P: "分配目的块后发送 PUSH_REG (目的块地址与信息)"
    P->>D: "后台 writer 配对本地已完成块与 PUSH_REG → 异步 NIXL WRITE"
    P->>P: "WRITE 完成 → 释放源块租约并通知 D 就绪"
```

- **Pull 模式**解耦了 P 与 D 的调度节奏，P 只需持有源块等待远端拉取通知；
- **Push 模式**让 P 端更精细地掌控发送队列与写带宽节奏，适合发送侧网络拥塞控制或 P 完成后尽快推走数据释放显存的场景。

### 2. OOB 元数据握手与异构 TP / 布局页映射算法 {#kv-nixl-layout}

跨实例传输前，D 的 Worker 后台线程通过 ZMQ `REQ` 向 P 侧 Scheduler 的 ZMQ `ROUTER` 按 `(PP rank, TP rank)` 拉取远端元数据（msgpack 封装，先校验 `compatibility_hash`，再核对运行时 TP、块大小与内存布局），据此注册远端 NIXL agent 与预备传输描述符。

当 P 与 D 在**受支持的兼容布局边界内**存在并行度、注意力架构或缓存布局差异时，NIXL 通过三层几何映射完成精确搬运（单引擎内的布局见分布式篇的 [TP 副本说明]({% link _drafts/vllm_v1_distributed_single_engine.md %}#dist-tp)与 [DCP 交错寻址]({% link _drafts/vllm_v1_distributed_single_engine.md %}#dist-dcp)）：

1. **异构 TP 切片映射（`tp_mapping.py`）**：按缓存组分别计算目标 rank 需要对接的源 rank 集合、head 切片范围（offset/length）以及每个 P 源块预期的消费者计数。布局兼容时，Connector 可根据 `kv_cache_groups_tp_replicas()` 提供的组级副本数选择源 rank，避免重复传输相同的 KV：
   - **$\text{TP}_D > \text{TP}_P$**：多个 D rank 从同一个 P rank 拉取不同的 KV head 子切片，P 源块的预期完成通知数相应倍增；
   - **$\text{TP}_P > \text{TP}_D$**：单个 D rank 从多个 P rank 汇集各自持有的 KV head 分片并拼回本地页；
   - **复制型 MLA 组**：各 TP rank 持有完整副本，不按 head 切分，按组直接选择对等源 rank 传输；packed 或压缩成员则按各自注册的 region 几何结构映射。
2. **逻辑块到物理 Region 页展开**：Worker 将每组逻辑块列表按逻辑/物理分割比展开为 kernel 物理页（`_logical_to_kernel_block_ids`），同时按各 region 扣除 D 侧已本地命中的前缀尾部（`_apply_prefix_caching_by_region`），只传输真正缺失的增量页。对块大小或布局不同的远端，数据落地后先经主机中转或就地后处理（layout/block-size 转换及未覆盖页清零）再标记可消费。
3. **Mamba 状态传输**：SSM/Conv 状态走独立描述符路径，在通过运行时能力校验的前提下支持异构 TP 下的状态分片传输。

### 3. 源块租约（Lease）与防泄漏回收

P 端完成 Prefill 后，`request_finished` 返回 `keep_blocks=True` 阻止本地 `BlockPool` 回收源块。源块的释放遵循两道保障：
- **正常释放**：Pull 模式按 `tp_mapping` 算出的预期消费者通知计数收齐全部 Notify 后释放；Push 模式在全部 WRITE 句柄完成后释放。
- **租约过期兜底**：为防 D 端宕机或路由放弃导致 P 端显存永久泄漏，源块附带可由心跳续期的租约超时（lease timeout）；超时后强制回收（租约用于防泄漏回收，不等价于 GPU 互斥锁；超时或失败场景下 D 端不将块视作可用）。

---

## 三、分层卸载：OffloadingConnector 与多级存储 {#connector-offloading}

`OffloadingConnector`（`vllm/distributed/kv_transfer/kv_connector/v1/offloading/`）将 GPU KV Cache 扩展至主机内存（CPU pinned RAM）乃至二级存储（文件、对象存储、P2P 节点），底层主机池与多级分层实现位于 `vllm/v1/kv_offload/{cpu,tiering}/`。

### 1. GPU ↔ CPU 异步搬运与同步小命中快路径

Scheduler 侧按 `(前缀哈希, 缓存组, 对齐粒度)` 构造卸载键（offload key），查找最大可恢复前缀并区分已在途的加载任务，为命中请求 pin 住 CPU 源 chunk 后打包成三类作业清单下发 Worker：`load_jobs`、`store_jobs` 与 `jobs_to_flush`。

在 Worker 侧，底层通过独立 transfer CUDA stream 上的批量描述符搬运内核（`swap_blocks_batch` 或 Triton 变体）执行 GPU 与主机间的异步 DMA，并按三类场景分流调度：

1. **同步小命中快路径**：当加载字节数落在 `sync_load_budget_bytes` 预算内且本步请求仍有额外 Token 需计算时，任务提交至高优 expedited stream 并阻塞等待对应 CUDA event 完成，使请求无需切入 `WAITING_FOR_REMOTE_KVS` 而在同一步直接前向。
2. **常规异步加载**：大段历史前缀走独立 load handler 异步搬运，请求进入等待态，由后续步轮询 CUDA event query 回报 `completed_jobs` 后解 pin CPU 源并恢复调度。
3. **错峰异步回写（Store）**：为避免与步尾采样争抢关键路径，`wait_for_save()` 仅登记待回写任务，推迟至下一步前置阶段提交至 store handler（依赖本步计算 stream 事件保证读到已写完的 KV）。注意：**Offloading 的回写完成不走 `finished_sending` 路径**，而是通过 `completed_jobs` 在全部 Worker 聚合完成后调用 `complete_store()`，此时 CPU chunk 才正式发布进主机缓存索引并可供后续请求命中。

### 2. Host Pool 管理与多级 Tiering

```mermaid
flowchart LR
    GPU["GPU BlockPool<br/>(显存热区)"] <-->|"异步 DMA / Expedited 同步<br/>(swap_blocks_batch)"| CPU["CPU Host Pool (Primary)<br/>(固定预算 pinned RAM, LRU / ARC)"]
    CPU <-->|"命中先 Promotion 到 CPU<br/>GPU->CPU 完成后异步 Cascade"| Tier2["Secondary Tier<br/>(文件 / 对象存储 / P2P / KVCR)"]
```

- **固定预算 Host Pool（`cpu/manager.py`）**：管理已注册的主机内存 chunk 池，支持 LRU / ARC 淘汰策略，并对处于加载/回写在途或被 pin 引用的 chunk 施加保护。当池内没有可驱逐的空闲 chunk 时，系统直接放弃本次持久化写入（背压降级），绝不阻塞 GPU 主推理链路。
- **两级中转（Tiering）**：所有二级存储均以 CPU Primary Pool 为中转枢纽：
  - **读取路径**：命中二级存储时先将其异步提升（promotion）至 CPU Host Pool，再由 Host → GPU 搬运；
  - **写入路径**：GPU → CPU 回写完成后，按策略异步级联（cascade）下沉至文件、对象存储或 P2P 节点；次级介质出现背压时按策略降采样或跳过写入。

### 3. GPU 源块复用冲突与 Flush 栅栏

因为 Offloading 回写并不长期通过 `finished_sending` 锁死请求，被释放回 GPU `BlockPool` 的物理块可能在后台 DMA 尚未读完前就被重新分配。Scheduler 侧持续追踪仍在被 DMA 读取的 GPU `block_id` 集合：一旦发现即将复用冲突块，立刻将对应回写作业列入 `jobs_to_flush`，指示 Worker 强制提交并同步等待其 CUDA event 完成。

> **V2 Runner 顺序边界**：在基线 V2 Runner 中，`update_requests()` 内的物理块清零与 CoW 拷贝先于 `ActiveKVConnector.pre_forward()` 中的 `handle_preemptions()` 执行。因此 `jobs_to_flush` 栅栏天然保证落在本步模型前向之前；若同时启用需要清零/CoW 的混合模型与后台卸载，需依赖分配层不变量或独立校验避免同一块在 pending store 未完成时被提前清零。

---

## 四、组合编排与故障恢复：`MultiConnector` 与容错语义 {#connector-multi-fault}

### 1. `MultiConnector` 的组合规则

生产集群常需要同时组合两个正交能力（例如用 NIXL 从 Prefill 实例拉取新计算的 KV，同时用 OffloadingConnector 将热点前缀持久化到本地主机内存）。`MultiConnector`（`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`）按四条明确规则编排子 Connector 列表：

1. **首个正命中优先加载**：查询外部命中时按配置顺序依次询问各子 Connector；**选中第一个返回正命中长度的子 Connector 负责本次加载**（不跨子取最大值，也不拼接不同子 Connector 的分段命中）。若任一子 Connector 返回 `None`（暂时忙碌），则整体推迟本步查询。
2. **全子分配通知**：分配目的块后，所有子 Connector 都会收到真实的 `KVCacheBlocks`，但仅被选中的加载者收到 `num_external_tokens > 0`，其余子 Connector 收到 `0`——由此未承担加载的子 Connector（如 Offloading）仍可感知该请求的块表以便后续持久化保存。
3. **联合源块保留**：前向/后向钩子向所有子 Connector 分发，元数据按子索引对位打包；请求结束时通过 `extra_async_saves` 追踪所有返回 `keep_blocks=True` 的子 Connector，**待全部声明保留块的子都回报发送完成后才释放源块**。任意两子返回的 `kv_transfer_params` 存在键冲突时直接报错；仅当所有子均实现 `SupportsHMA` 且布局相容时才允许启用混合多组。
4. **失败不跨子降级**：子 Connector 上报的失败集合取并集直接上报，不自动切换至下一个子 Connector 重试。

### 2. 多 Rank 失败聚合与恢复算法

在分布式多卡部署中，某一张卡的 RDMA/网络读取失败必须安全收敛为调度侧的一致决策：

- **多 Rank 聚合（`kv_connector/utils.py`）**：跨 Worker 聚合输出时，将 `failed_recving` 暂存直至收齐所需 rank 数量的 `finished_recving` 终态后统一上报。**加载失败本身也被视为接收终态**，确保请求必定退出 `WAITING_FOR_REMOTE_KVS` 而不会永久挂死。
- **失败恢复策略（`kv_load_failure_policy`）**：调度器在 `update_from_output()` 主循环前按策略处理失败集合：
  - **`fail`（默认）**：立即中止对应请求并返回错误，同时在单组同步失败路径下抑制该步采样并逐出坏块及其下游依赖；
  - **`recompute`（回退重算）**：
    - **请求级失败（`failed_recving`，所有 HMA 多组路径强制使用）**：采取保守回退策略——将请求进度清零、释放失效的目的块并重新入队调度（重调度时仍可重新命中本地健康的前缀块，仅重算缺失部分）；
    - **块级失败（`invalid_block_ids`，仅单组扁平块路径，如非 HMA 的 NIXL）**：精确截断至首个坏块之前，保留已经完好的前缀部分，待异步终态到达后重调度并按需补做清零。

> **后端容错能力边界**：`recompute` 恢复路径面向网络/远端传输异常（如 NIXL 断连或远端租约超时）；当前基线中 Offloading 本地 GPU-CPU 搬运 Worker 对搬运作业采用直接断言成功，不作为通用失败回退路径。

---

## 五、设计总结与源码导航

V1 KV Connector 体系通过“控制面状态机 + 数据面零侵入钩子”的设计，将截然不同的跨实例网络传输与本地分级卸载统一到同一套引擎主循环中：
- **窄契约隔离**：Scheduler 仅感知外部命中长度、是否异步、恢复组集合、块表交接与源块延迟释放五个原语；
- **按需重叠**：整批异步模式与 `FULL` CUDA Graph 兼容，逐层流水模式以 `PIECEWISE` 图换取单请求内的层间计算/通信重叠；
- **清晰边界**：NIXL 以 OOB 握手 + `tp_mapping` 解决异构拓扑搬运并以租约防泄漏，Offloading 以固定预算 Host Pool + `jobs_to_flush` 解决容量背压与复用竞争，`MultiConnector` 则以“首命中加载 + 全子分配 + 联合保留”实现正交组合。

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| 顶层协议与 HMA 标记 | `vllm/distributed/kv_transfer/kv_connector/v1/base.py::{KVConnectorBase_V1,SupportsHMA}`；`vllm/distributed/kv_transfer/kv_connector/factory.py` |
| Worker 侧驱动与逐层装饰器 | `vllm/v1/worker/gpu/kv_connector.py::ActiveKVConnector`；`vllm/model_executor/layers/attention/kv_transfer_utils.py` |
| NIXL PD 分离（Pull / Push） | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/{connector,metadata,tp_mapping,base_scheduler,base_worker,pull_scheduler,pull_worker,push_scheduler,push_worker}.py` |
| Offloading 与多级 Tiering | `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`；`vllm/distributed/kv_transfer/kv_connector/v1/offloading/{scheduler,worker,canonical_mapping}.py`；`vllm/v1/kv_offload/{cpu,tiering}/` |
| 组合编排与失败聚合恢复 | `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py::MultiConnector`；`vllm/distributed/kv_transfer/kv_connector/utils.py`；`vllm/v1/core/sched/scheduler.py` |

### 系列前后衔接

- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %})：本地 `BlockPool`、链式前缀哈希、`MambaManager` 边界状态卸载与分布式块映射，是理解外部 KV 键构造与源块锁定的基础。
- [调度器与单步执行闭环]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})：本文协议在 `Scheduler.schedule()` 与 `update_from_output()` 中的完整单步接入点，以及 DeepSeek-V4.1 Flash 的 HMA 重放判定。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：V2 Runner 在 `execute_model()` 前后驱动 `ActiveKVConnector` 与执行块清零/CoW 的精确位置。
- [单引擎分布式并行]({% link _drafts/vllm_v1_distributed_single_engine.md %})：分布式体系第一层，深入单个 `EngineCore` 内的 TP、PP、PCP 与 DCP 并行执行，以及面向外部传输的 TP 副本数与 DCP 本地块对齐约束。
- [大规模 MoE 分布式并行]({% link _drafts/vllm_v1_distributed_moe.md %})：分布式体系第二层，展开跨引擎 DP 锁步协同与 Wide-EP；PD 分离部署中 P 池与 D 池各自内部可运行跨引擎 Wide-EP，两池之间无共同前向锁步，而是借本文的 `KVConnector` 按请求协议交接 KV 状态。
