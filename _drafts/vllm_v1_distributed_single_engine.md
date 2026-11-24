---
layout: post
title: "vLLM V1 架构与实现：单引擎分布式并行（通信底座、Executor、TP/PP 与上下文并行）"
tags: llm vllm architecture distributed-systems
date: 2026-11-24
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm (baseline: 0c81a0371) -->

## 单引擎分布式并行的整体视角

在前序的[启动与模型抽象篇]({% link _drafts/vllm_v1_startup.md %})、[调度器与单步执行闭环篇]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})与[Worker 与 ModelRunner 篇]({% link _drafts/vllm_v1_worker_model_runner.md %})中，主干推演聚焦在 $\text{PP}=\text{PCP}=\text{DCP}=1$ 的单段执行路径上。`EngineCore` 本质上是**调度边界**而非 GPU 数量或物理节点边界：单个 `EngineCore` 可以驱动一张卡，也可以同时驱动跨多卡甚至多节点的多个 Worker。

按**控制面边界与步内同步耦合度**，vLLM V1 的分布式体系分为三层：

1. **单 `EngineCore` 内紧耦合并行（本文焦点）**：唯一一个 `Scheduler` 与 `KVCacheManager` 产出同一份调度决策，由单个 `Executor` 向 $\text{PP} \times \text{PCP} \times \text{TP}$ 个 Worker 广播下发指令，各 rank 执行各自的计算与状态切片并收敛结果。这一层涵盖张量并行（TP）、序列并行（SP）、流水线并行（PP）以及上下文并行（PCP / DCP）。
2. **多 `EngineCore` 锁步协同（[大规模 MoE 分布式并行篇]({% link _drafts/vllm_v1_distributed_moe.md %})）**：多个独立 `EngineCore` 各自调度不同请求并维护独立 KV 状态，但在共享 MoE 专家池的层上通过跨 DP 的专家并行（Wide-EP）与步调同步（`DPCoordinator`、Dummy Forward、DBO 与 EPLB）保持集合通信次序一致。
3. **跨实例松耦合数据面（[外部 KV 传输篇]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})）**：Prefill 池、Decode 池与外部缓存池之间各自独立前向，通过 `KVConnector`（如 NIXL、分层 Offload）按请求与传输协议交接 KV 状态（分层卸载也可在单实例内部跨内存层级发生）。

```mermaid
flowchart TB
    subgraph Control["单 EngineCore 控制面"]
        Sched["Scheduler / AsyncScheduler<br/>统一逻辑块号与令牌预算"]
        BQ["batch_queue<br/>深度 max_concurrent_batches"]
        Exec["Executor<br/>Multiproc / RayExecutorV2"]
        Sched --> BQ --> Exec
    end

    subgraph Broadcast["控制面广播下发与输出回传"]
        MQ["rpc_broadcast_mq<br/>SHM 环形队列 / ZMQ XPUB"]
        Resp["worker_response_mq<br/>默认仅 output_rank 回传"]
    end

    subgraph Mesh["单引擎 Worker 网格（8 卡例：PP=2, PCP=1, TP=4）"]
        subgraph Stage0["PP Stage 0（前序层）"]
            S0R0["Rank 0 (TP 0)"]
            S0R1["Rank 1 (TP 1)"]
            S0R2["Rank 2 (TP 2)"]
            S0R3["Rank 3 (TP 3)"]
        end
        subgraph Stage1["PP Stage 1（末级层 + 采样）"]
            S1R4["Rank 4 (TP 0) ★output_rank"]
            S1R5["Rank 5 (TP 1)"]
            S1R6["Rank 6 (TP 2)"]
            S1R7["Rank 7 (TP 3)"]
        end
    end

    Exec -->|"enqueue RPC"| MQ
    MQ --> Stage0
    MQ --> Stage1
    Stage0 -->|"IntermediateTensors (P2P + TP 切片)"| Stage1
    Stage1 -.->|"PPHandler 侧流广播 sampled / draft tokens"| Stage0
    S1R4 -->|"ModelRunnerOutput"| Resp --> Exec
```

全文使用两组具体拓扑建立直觉：
- **主案例（8 卡模型并行）**：$\text{TP}=4, \text{PP}=2, \text{PCP}=1, \text{DCP}=1$，用于贯穿五维网格编号、Executor 指令下发、TP 算子切分以及 PP 异步流水线。
- **上下文并行案例（4 卡）**：$\text{TP}=4, \text{PCP}=1, \text{DCP}=4$ 与 $\text{TP}=2, \text{PCP}=2, \text{DCP} \in \{1, 2, 4\}$，在第四章专门用于拆解 PCP 双块负载均衡、DCP 虚拟块交错存储与注意力结果合并（具体可用模型与后端约束在第四章逐一列出）。

---

## 一、五维 Rank 拓扑、通信组与底层通信原语 {#dist-topology-comm}

分布式推理的起点，是把参与计算的进程编号组织成正交的通信子群，并为 GPU 张量通信与 CPU 控制面广播匹配各自的传输底座。

### 1. 基础概念：Rank、通信原语与逻辑拓扑边界

进入源码细节前，先明确三个贯穿全文的基础概念：

- **全局 rank 与组内 rank（`rank_in_group`）**：系统内每个 Worker 进程拥有唯一的全局编号 `0 .. world_size - 1`。当若干进程划入某个并行通信组（如 TP 组或 PP 组）后，每个成员在该组内还拥有从 `0` 开始的局部编号 `rank_in_group`。例如在 8 卡例（$\text{PP}=2, \text{TP}=4$）中，全局 Rank 5 在 PP 组中是 `pp_rank = 1`，在所属 TP 组 `[4, 5, 6, 7]` 中是 `tp_rank = 1`。
- **四类核心集合通信原语**：
  - **AllReduce**：每张卡各持有一份局部张量（如部分和），通信后所有卡都拿到按元素求和（或其他规约）后的完整结果；
  - **AllGather**：每张卡各持有一块切片，通信后所有卡都按指定维度拼出全组完整张量；
  - **ReduceScatter**：先像 AllReduce 一样对所有卡的张量求和，再把结果均匀切成多份，每张卡只保留属于自己的那一份（等价于 AllReduce 后切片，但通信量与显存占用更低）；
  - **All-to-All**：每张卡把自己的数据按目标 rank 拆成若干块，与其他卡一对一互换，常用于转置并行维度（例如把“按词表切分”转为“按请求切分”，或把“按 KV 序列切分”转为“按注意力头切分”）。
- **逻辑通信组与物理硬件拓扑解耦**：下文的五维网格决定的是**软件通信组的成员划分顺序**；逻辑编号相邻的 rank 是否真的落在同一台物理机的 NVLink 域内，仍取决于进程拉起方式、GPU 绑定顺序以及多机编排（如 Ray Placement Group 或节点内 rank 分配）。通信组轴序的意义在于：当按常规顺序逐节点填满 GPU 时，最内层轴自然优先落入同一节点内部。

### 2. 五维 Rank 网格与通信组切片

在 `vllm/distributed/parallel_state.py::initialize_model_parallel()` 中，所有进程的全局编号重排为一个五维张量，轴顺序从外到内固定为 `ExternalDP × DP × PP × PCP × TP`：

```python
# 轴序: (dim0=ExternalDP, dim1=DP, dim2=PP, dim3=PCP, dim4=TP)
all_ranks = torch.arange(world_size).reshape(
    -1,
    data_parallel_size,
    pipeline_model_parallel_size,
    prefill_context_model_parallel_size,
    tensor_model_parallel_size,
)
```

该轴序按通信频次与带宽敏感度由内向外排列：`TP` 位于最内层（步长 $1$），使同组 rank 在常规放置下优先共享单机高带宽互联；向外依次是每层需交换上下文信息的 `PCP`、层段边界做点对点传输的 `PP`，以及最外层的跨引擎 `DP` 与外部框架集成用的 `ExternalDP`。

构造每个并行维度的通信组遵循统一规则：**把目标维度经 `transpose` 换到最内侧，再 `reshape(-1, group_size).unbind(0)` 切出各组成员列表**。

| 通信组 | `group_name` | 切片规则（基于 `all_ranks`） | 关键属性与作用域 |
| --- | --- | --- | --- |
| `_WORLD` | `"world"` | `[0 .. world_size - 1]` | 全局基础组，`use_device_communicator=False` |
| `_INNER_DP_WORLD` | `"inner_dp_world"` | 仅 `nnodes_within_dp > 1` 创建，按单个 DP 副本内的 $\text{PP} \times \text{PCP} \times \text{TP}$ 分组 | 启用 `mq_broadcaster`，多机 `mp` 模式下传递广播队列句柄 |
| `_TP` | `"tp"` | `all_ranks.view(-1, TP).unbind(0)` | 步长 $1$；启用设备通信器与 `mq_broadcaster` |
| `_PCP` | `"pcp"` | `all_ranks.transpose(3, 4).reshape(-1, PCP).unbind(0)` | 步长 $\text{TP}$；同 `(ExtDP, DP, PP, TP)` 构成一组 |
| `_PP` | `"pp"` | `all_ranks.transpose(2, 4).reshape(-1, PP).unbind(0)` | 步长 $\text{PCP} \times \text{TP}$；层段接力 P2P 传输 |
| `_DP` | `"dp"` | `all_ranks.transpose(1, 4).reshape(-1, DP).unbind(0)` | 步长 $\text{PP} \times \text{PCP} \times \text{TP}$；跨引擎步调同步 |
| `_DCP` | `"dcp"` | `dcp_size > 1` 时先 `transpose(-1, -2)` 交换 `PCP` 与 `TP`，再 `reshape(-1, dcp_size)` | 复用已有进程（不增加总卡数）；启用设备通信器与 `mq_broadcaster` |
| `_EP` | `"ep"` | `all_ranks.transpose(1, 2).reshape(-1, DP * PCP * TP).unbind(0)` | 仅 MoE 模型创建；固定 PP stage 内跨 `DP × PCP × TP`（建组仅表示通信域存在，是否启用 EP 放置与 All-to-All 后端另由配置决定） |
| `_EPLB` | `"eplb"` | 与 `_EP` 成员完全相同 | 仅 `enable_eplb=True` 创建；独立 `ProcessGroup` 隔离专家迁移通信 |

> 特定模型架构还会挂载专用通信组（如 DeepSeek-V4.1 Engram 表的 `_ETP` 与节点内 `_ENGRAM_DP`）；开启 Elastic EP 时，跨引擎组改用无状态协调器，详见后续大规模 MoE 篇。

**`_DCP` 复用拓扑的数值演算**：DCP 不额外增加进程，而是在现有 `TP` 与 `PCP` 进程上叠加分组。因为切片前先执行 `transpose(-1, -2)`，在 `dcp_size > 1` 时 **`PCP` 成为组内变化最快的轴，`TP` 次之**：
- 当 $\text{TP}=4, \text{PCP}=1, \text{DCP}=2$ 时，交换后 `PCP` 轴长为 1，切出 `[0, 1]` 与 `[2, 3]`；
- 当 $\text{TP}=2, \text{PCP}=2$（原始 `(PCP, TP)` 矩阵为 `[[0, 1], [2, 3]]`）时，交换轴后变为 `[[0, 2], [1, 3]]`：
  - $\text{DCP}=2$ 时切出 `[0, 2]` 与 `[1, 3]`（与 `_PCP` 组一致）；
  - $\text{DCP}=4$ 时切出 `[0, 2, 1, 3]`，组内顺序依次遍历 `PCP`、再遍历 `TP`。

### 3. `GroupCoordinator` 双进程组与 `torch.compile` 自定义算子

每个通信组在运行期封装为 `GroupCoordinator`（`vllm/distributed/parallel_state.py`），承担两项核心职责：

1. **数据面与控制面双 `ProcessGroup` 隔离**：
   - `device_group`（CUDA 上通常为 NCCL）专门执行 GPU 张量集合通信与 P2P 传输；
   - `cpu_group`（Gloo）专门执行 CPU 控制面元数据交换、`barrier()`（避开 NCCL barrier 附带的 GPU 同步开销），以及初始化期引导 `PyNccl`、`CustomAllreduce` 与 `MessageQueue`。
   - 设置 `VLLM_DISTRIBUTED_USE_SPLIT_GROUP=1` 时，子组经 `torch.distributed.split_group()` 从默认组直接分裂创建，加快大集群初始化。
2. **用自定义算子让 `torch.compile` 跟踪通信节点**：
   - 导入阶段通过 `direct_register_custom_op()` 注册三个函数式算子：`torch.ops.vllm.all_reduce(tensor, group_name)`、`torch.ops.vllm.reduce_scatter(tensor, dim, world_size, group_name)` 与 `torch.ops.vllm.all_gather(tensor, dim, world_size, group_name)`。
   - 由于 TorchDynamo 无法直接追踪 Python 通信组实例，每个 `GroupCoordinator` 登记在全局弱引用表 `_groups[unique_name]` 中；计算图只携带字符串 `group_name` 和整型 `world_size`，配合 `fake_impl` 在编译期推导输出 `FakeTensor` 形状。模型代码通过 `vllm/distributed/communication_op.py` 调用这些算子，使通信调用本身能够被纳入 FX 图而不会主动引发图中断；当 `world_size == 1` 时所有调用直接返回原张量。

### 4. GPU 低延迟通信：`CudaCommunicator` 与 `CustomAllreduce`

解码阶段单步激活张量往往只有数十 KiB 到数 MiB，处于延迟敏感区。`CudaCommunicator`（`vllm/distributed/device_communicators/cuda_communicator.py`）仅对 **`unique_name` 前缀精确为 `"tp"` 的组**开启低延迟 AllReduce 快速路径，按平台、互联条件与张量尺寸依次尝试：专用/对称内存路径（如 NCCL Symmetric Memory、FlashInfer AllReduce 或 ROCm 专用后端）→ vLLM 内置 `CustomAllreduce` → PyTorch `SymmMemCommunicator` → `PyNcclCommunicator`（经 `ctypes` 直接向当前 CUDA stream 投递 `ncclAllReduce`）→ `torch.distributed.all_reduce` 兜底。

其中单机 NVLink 场景下的主力路径是 **`CustomAllreduce`**（`vllm/distributed/device_communicators/custom_all_reduce.py`），它通过 CUDA IPC 让各卡直接读写对端显存完成一步或两步归约：
- **启用门槛**：运行期 `all_reduce` 支持 $\text{world\_size} \in \{2, 4, 6, 8\}$（16 卡路径仅限多节点 Blackwell MNNVL 的 `all_gather`/`reduce_scatter`）；超过 2 卡时要求节点内全互联（`is_fully_connected`），启动期通过真实子进程 IPC 读写测试（`gpu_p2p_access_check`）校验驱动可用性；张量需为 `fp32/fp16/bf16`、字节数 16 对齐、弱连续且不超过 `max_size`（默认 8 MiB）。
- **CUDA Graph 捕获与缓冲区注册闭环**：
  1. 捕获前 `parallel_state.graph_capture(device, stream)` 依次进入 `_TP`、`_PP`、`_DP` 上下文，`CustomAllreduce.capture()` 置位 `_IS_CAPTURING = True`；
  2. 捕获期间调用 `custom_all_reduce(input)` 时，直接登记 `input` 显存地址（默认 `registered=True`，跳过拷贝至临时中转区；启用 `use_cumem_cudagraph_pool=True` 时因 cuMem 内存池不支持 IPC 导出而退回中转区）；
  3. 退出捕获后 `register_graph_buffers()` 提取所有已登记缓冲区的 IPC 句柄与偏移，经 Gloo `cpu_group` 全组交换，再由 `ops.register_graph_buffers()` 打开对端句柄写入 `rank_data` 指针表。后续回放 CUDA Graph 时，自定义核直接对捕获缓冲区做零拷贝归约。

<details markdown="1">
<summary>补充：CudaCommunicator 完整分发顺序与特殊标志（ROCm / Batch Invariant）</summary>

`CudaCommunicator.all_reduce(input_)` 的完整探测顺序如下（`use_fi_ar` 会提前求值以优先抢占 NCCL Symmetric Memory）：

1. `NCCL_SYMM_MEM`（`torch.ops.vllm.all_reduce_symmetric_with_copy`；`world_size == 4` 跳过 `(16 KiB, 512 KiB)`，`world_size == 8` 跳过 `(16 KiB, 128 KiB)` 留给 CustomAR）；
2. `QuickAllReduce`（ROCm MI300）；
3. `FlashInferPcieIpcAllReduce`（`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`）；
4. `FlashInferAllReduce`（`VLLM_ALLREDUCE_USE_FLASHINFER`）；
5. `AiterCustomAllreduce`（ROCm AITER）；
6. `CustomAllreduce`；
7. ROCm `VLLM_BATCH_INVARIANT` 浮点确定性归约兜底；
8. PyTorch `SymmMemCommunicator`（`VLLM_ALLREDUCE_USE_SYMM_MEM`）；
9. `PyNcclCommunicator`；
10. `torch.distributed.all_reduce`。

开启 `VLLM_BATCH_INVARIANT=1` 时，FlashInfer AR、AITER AR、QuickReduce 与 NCCL SymmMem 均被禁用，`CustomAllreduce` 按 `max_size` 分块处理超大张量以保持确定性规约次序。

</details>

### 5. CPU 控制面广播：`MessageQueue` 共享内存与 ZMQ 混合队列

每个调度步 `EngineCore` 都需要把 `SchedulerOutput` 下发给所有 Worker。为减少反复序列化、跨进程拷贝与网络协议栈开销，vLLM 在 `vllm/distributed/device_communicators/shm_broadcast.py` 中实现了**单写多读、本地共享内存 + 远端 ZMQ 混合传输**的 `MessageQueue`：

- **本地共享内存环形缓冲（`ShmRingBuffer`）**：同节点读端共享一块连续 POSIX 共享内存（默认 10 个 24 MiB 槽位，`GroupCoordinator.mq_broadcaster` 为 6 个 4 MiB 槽位），写端一次性写入载荷，所有本地读端直接原地反序列化，并通过 `PickleBuffer` 对大块连续 CPU 张量做带外传输。
- **溢出与跨节点路由**：单条消息超出槽位上限时，写端在槽位首字节写溢出标记并改经本地 IPC ZMQ `XPUB` 发出；跨节点读端直接订阅写端的 TCP `XPUB` 套接字，对上层调用方完全透明。
- **热点自旋 + 空闲休眠（`SpinCondition`）**：读端在最近一次读操作后的 `busy_loop_s`（默认 1.0 秒）内直接轮询共享内存状态位并配合 `sched_yield()` 让出时间片，缩短唤醒延迟；超时转入空闲态后改为 `zmq.Poller.poll()` 阻塞等待唤醒或退出信号，避免空转占满 CPU。
- **大张量共享视图（`ShmTensorArena`）**：在全本地读端且开启 `enable_shm_tensor_arena=True` 时，8 MiB 到 256 MiB 的连续 CPU 张量（如多模态 `pixel_values`）由写端单次写入 8 槽 Arena，消息中只传递元数据存根；读端经 `cudaHostRegister` 锁定页内存并构建零拷贝视图，待异步 H2D DMA 的 CUDA `Event` 完成后再随对象回收释放槽位。

<details markdown="1">
<summary>补充：ShmRingBuffer 内存布局与无锁状态机</summary>

写端申请共享内存前会检查 `/dev/shm` 与 cgroup 剩余配额（防止访问时触发 `SIGBUS`），内存按数据区与元数据区拼接排布：

```text
[ chunk_0 | chunk_1 | ... | chunk_{M-1} | meta_0 | meta_1 | ... | meta_{M-1} ]
|<----- max_chunks * max_chunk_bytes -->|<-- max_chunks * (1 + n_local_reader) B -->|
```

每个槽位的元数据 `meta_i` 为 `1 + n_local_reader` 字节，依次存放 `[written_flag, reader_0_flag, ..., reader_{N-1}_flag]`：
- `0???...`：槽位空闲（写端可写，读端等待）；
- `1000...` / `1???...`：数据已发布且仍有本地读端未取走（未读端可读，写端不可覆盖）；
- `1111...`：所有本地读端均已读完（写端可回收复用）。

写端发布严格遵循“写数据 → 清空全部 `reader_flags` → `memory_fence()` → 置位 `written_flag = 1` → `memory_fence()`”的顺序，防止读端观察到未写完的载荷或上一轮残留标志。

</details>

---

## 二、Executor 控制面广播下发、KV 规划汇总与输出回传 {#dist-executor}

通信底座就绪后，`EngineCore` 通过 `Executor` 抽象层（`vllm/v1/executor/abstract.py`）统一托管 Worker 生命周期、启动期 KV 规格聚合、运行期指令广播与结果收集。

### 1. 四类 Executor 选型与统一热路径

`ParallelConfig.__post_init__()` 按进程规模与集群配置决议 `distributed_executor_backend`，`Executor.get_class()` 映射到四类实现：

| Executor 实现 | `supports_pp` | 进程组织方式 | 典型场景 |
| --- | --- | --- | --- |
| `UniProcExecutor` | `False` | `EngineCore` 进程内直接持有唯一 `WorkerWrapperBase(rpc_rank=0)` | 单卡部署（`world_size_across_dp == 1`）或 TPU SPMD |
| `ExecutorWithExternalLauncher` | `False` | 继承 `UniProcExecutor`，按外部 `RANK`/`LOCAL_RANK`（`env://`）启动单进程 Worker | `torchrun` 或外部作业编排（需 `VLLM_ENABLE_V1_MULTIPROCESSING=0`） |
| `MultiprocExecutor` | `True` | `multiprocessing` 子进程 `WorkerProc`，支持单机与原生多机 `nnodes` | 单机多卡默认后端，以及无需 Ray 的多机 `mp` 部署 |
| `RayExecutorV2` | `True` | **直接继承 `MultiprocExecutor`**，以 Ray Placement Group 托管 `RayWorkerProc` Actor | 多机集群编排与异构节点调度 |

两项设计让单机、多机 `mp` 与 Ray 共享同一条热路径：

1. **原生多机 `mp` 主从汇流（`nnodes_within_dp > 1`）**：Leader 节点（`node_rank_within_dp == 0`）创建跨节点 `rpc_broadcast_mq`（本地 Worker 走 SHM，远端 Worker 走 ZMQ TCP），Follower 节点仅启动本机对应的 `WorkerProc` 子进程。各 Worker 完成 `init_device()` 后，经 `_INNER_DP_WORLD` 的 Gloo `cpu_group` 交换队列句柄：远端 Worker 订阅 Leader 的广播队列，每个 Worker 的单读端 `worker_response_mq` 句柄汇总给 rank 0 转交 Leader `EngineCore`。
2. **`RayExecutorV2` 复用 `MultiprocExecutor` 协议栈**：`RayExecutorV2`（`vllm/v1/executor/ray_executor_v2.py`）仅在启动期使用 Ray 编排 Placement Group、发现各节点物理卡与 `TCPStore` 地址并挂载 `MessageQueue`；随后 `RayWorkerProc` 调用继承自 `WorkerProc` 的 `worker_busy_loop()`。运行期所有步内调度绕过 Ray GCS，完全复用 `MultiprocExecutor` 的广播队列、`FutureWrapper` 与 `output_rank` 收敛机制。

### 2. 启动期桥接：分布式 Worker 到统一逻辑 KV 视图

在模型加载完成后、`Scheduler` 启动前，`EngineCore` 借助 `Executor.collective_rpc("get_kv_cache_spec")` 与 `determine_available_memory` 收集全部 Worker 的显存余量与本地 `KVCacheSpec`。即便在 PP 下不同 stage 持有的模型层完全不同、或在 TP/DCP 下每张卡持有的 KV 头数与序列分片各不相同，`EngineCore` 侧仍会在规划阶段完成三步收敛（详见[KV Cache 篇第五章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-distributed)）：

1. **全局缓存组并集与本地投影**：把所有 Worker 上报的层按注意力规格归并为统一的全局逻辑 `KVCacheGroup` 编号，再回发各 Worker 所需的本地组映射；
2. **跨 rank 容量木桶对齐**：取所有 Worker 可容纳块数的最小值作为全局 `num_blocks`，保证任意逻辑块号在每张卡上都有对应物理槽位；
3. **保存并行布局元信息**：记录 TP KV 头复制倍数（`kv_cache_groups_tp_replicas()`）与 DCP 虚拟块跨度，向上对 `Scheduler` 暴露稳定的逻辑组号与统一块容量。

### 3. 运行期指令广播、唯一 `output_rank` 汇聚与异步回传

热路径上，`MultiprocExecutor` 通过 `collective_rpc(method, args, kwargs, non_block, unique_reply_rank)` 向所有 Worker 下发指令。在常规生成路径中，每个调度步由 **`execute_model` 与 `sample_tokens` 两次 RPC** 配合完成（V2 `GPUModelRunner` 在非异步或结构化输出语法受限时分开驱动采样；即使异步调度连续派发，二者仍各自作为独立 RPC 入队）：

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant EX as MultiprocExecutor
    participant MQ as rpc_broadcast_mq
    participant W0 as 其他 Worker (非 output_rank)
    participant WO as output_rank (末 PP, PCP 0, TP 0)
    participant AT as WorkerAsyncOutputCopy 线程

    EC->>EX: execute_model(scheduler_output, non_block=True)
    EX->>MQ: enqueue(("execute_model", ..., output_rank))
    EX-->>EC: exec_future (入队 futures_queue)

    par 全员并行执行前向
        MQ->>W0: dequeue() → execute_model() (跳过回传)
    and
        MQ->>WO: dequeue() → execute_model()
        WO->>EX: enqueue response (若需中间占位回复)
    end

    EC->>EX: sample_tokens(grammar_output, non_block=True)
    EX->>MQ: enqueue(("sample_tokens", ..., output_rank))
    EX-->>EC: sample_future (入队 futures_queue)

    par 全员并行执行采样步
        MQ->>W0: dequeue() → sample_tokens() (跳过回传)
    and
        MQ->>WO: dequeue() → sample_tokens()
        WO->>AT: handle_output(AsyncModelRunnerOutput)
        Note over WO: 主线程立即去消费下一条 RPC
        AT->>AT: get_output() 等待 GPU→CPU 拷贝事件
        AT->>EX: enqueue worker_response_mq[output_rank]
    end

    EC->>EX: sample_future.result() (按 FIFO 先排空更早 future)
    EX-->>EC: ModelRunnerOutput
```

这一指令广播与结果回传链路包含三项关键机制：

- **唯一 `output_rank` 过滤**：`MultiprocExecutor._get_output_rank()` 计算：
  ```python
  output_rank = world_size - tensor_parallel_size * prefill_context_parallel_size
  ```
  在 `(PP, PCP, TP)` 网格中，该编号恰好是**末级 PP Stage 的 `(PCP=0, TP=0)` 代表进程**（在 8 卡主案例 `TP=4, PP=2, PCP=1` 中为 Rank `4`）。对 `execute_model`、`sample_tokens`、`execute_dummy_batch`、`take_draft_token_ids`，载荷内携带 `output_rank`，其他 Worker 完成本卡计算后跳过回复，省去冗余序列化与回传竞争。
- **聚合器放行（全员收集）**：当实例挂载外部 KV Connector 或 Encoder Cache Connector（`kv_output_aggregator` / `ec_output_aggregator` 非空）时，每个 rank 都需要汇报各自完成的 Connector 状态（如异步 KV 传输状态或 Encoder Cache 元数据）。此时 `collective_rpc` 将 `output_rank` 置为 `None` 收集全员回复，经 `_aggregate(outputs)` 原位合并进代表输出再返回给 `EngineCore`。
- **异步拷贝线程与 FIFO `FutureWrapper`**：开启 `async_scheduling` 时，`WorkerProc` 的守护线程 `WorkerAsyncOutputCopy` 负责等待 GPU→CPU 拷贝完成事件并写入 `worker_response_mq`，让 Worker 主线程提前消费下一条 RPC。与此同时，Executor 维护一条与 `EngineCore.batch_queue` 相互独立的 `futures_queue`：每次调用 `future.result()` 都会先按 FIFO 顺序将更早的 RPC 响应从 `response_mqs` 读出定稿，防止多批次在途时响应错位。

---

## 三、引擎内模型并行：TP、SP 与 PP 异步流水线 {#dist-tp-pp}

在单个 `EngineCore` 与 `Executor` 之下，模型计算沿三个正交维度切分：层内宽度切分（TP）、层内 token 维切分（SP）以及层间深度切分（PP）。

### 1. Tensor Parallel（TP）：层内切分、KV 头复制与分片采样

#### （1）列并行与行并行配对

用一个 2 卡 MLP 线性投影对直观理解 TP 为何采用“列并行接行并行”：设输入激活 $X \in \mathbb{R}^{T \times d}$ 在两张卡上完整复制，第一层权重 $W_1 \in \mathbb{R}^{d \times 4d}$ 沿输出列切成两半 $[W_{1,0}, W_{1,1}]$（各为 $d \times 2d$），第二层权重 $W_2 \in \mathbb{R}^{4d \times d}$ 沿输入行切成上下两半 $[W_{2,0}; W_{2,1}]$（各为 $2d \times d$）：
1. **列并行（无通信）**：Rank 0 计算 $Y_0 = \sigma(X W_{1,0}) \in \mathbb{R}^{T \times 2d}$，Rank 1 计算 $Y_1 = \sigma(X W_{1,1}) \in \mathbb{R}^{T \times 2d}$；逐元素激活函数 $\sigma$ 可直接在各自半宽切片上独立执行。
2. **行并行（1 次 AllReduce）**：Rank 0 计算部分和 $Z_0 = Y_0 W_{2,0} \in \mathbb{R}^{T \times d}$，Rank 1 计算 $Z_1 = Y_1 W_{2,1} \in \mathbb{R}^{T \times d}$；末尾执行一次 `all_reduce` 得到 $Z = Z_0 + Z_1 = [Y_0, Y_1] W_2$，两张卡重新持有相同的完整输出，无缝衔接下一层。

在典型的稠密 Transformer 块（1 个 Attention + 1 个列/行配对 MLP）中，这种配对把每层 TP 集合通信控制在 **2 次 `all_reduce`**（`vllm/model_executor/layers/linear.py`）：
- **Attention 子块**：`QKVParallelLinear`（`ColumnParallelLinear` 子类）按注意力头切分输出维度，各 rank 独立执行局部 Attention；随后的 `RowParallelLinear`（`o_proj`）按输入维度切分并在末尾触发第 1 次 `tensor_model_parallel_all_reduce`。
- **MLP 子块**：`MergedColumnParallelLinear`（`gate_up_proj`）按中间隐藏维切分并局部执行门控激活；随后的 `RowParallelLinear`（`down_proj`）触发第 2 次 `all_reduce`。
- **Bias 防重复累加**：`RowParallelLinear` 仅在 `tp_rank == 0` 时将偏置并入 GEMM，其余 rank 跳过偏置，避免 AllReduce 后偏置被重复相加 $\text{TP}$ 次。

#### （2）GQA / MQA 下的 KV 头复制边界

在分组查询注意力（GQA）中，查询头数 $H_q$ 通常大于键值头数 $H_{\text{kv}}$：
- 当 $\text{TP} \le H_{\text{kv}}$ 时，每张卡分得 $H_{\text{kv}} / \text{TP}$ 个互不重复的 KV 头（当 $\text{TP} = H_{\text{kv}}$ 时每卡恰好 1 个头，复制倍数为 1）；
- 当 **$\text{TP} > H_{\text{kv}}$** 时，`QKVParallelLinear` 将每卡设为 `num_kv_heads = 1`，并设定复制倍数 `num_kv_head_replicas = TP // total_num_kv_heads`（$> 1$）。权重加载期按 `shard_rank = tp_rank // num_kv_head_replicas` 映射，每组相邻的 `num_kv_head_replicas` 张 TP 卡持有相同的 KV 投影权重与物理 KV Cache 副本。
- 该复制倍数经 `kv_cache_groups_tp_replicas()`（详见[KV Cache 篇第五章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-distributed)）透传给外部 KV Connector，以便 PD 分离在支持的兼容布局下避免对同一副本做冗余传输。

#### （3）词表并行与分片采样（Batch-Sharded Sampling）

- **词表嵌入与 LM Head**（`vllm/model_executor/layers/vocab_parallel_embedding.py`）：`VocabParallelEmbedding` 将基础词表与 LoRA 扩展词表各自按 64 对齐后沿词表行切分，查表时对越界 token ID 掩码清零，再经一次 `all_reduce` 汇总。`ParallelLMHead` 沿词表列切分输出；常规路径下，`LogitsProcessor._get_logits()` 局部算出 `[num_logits, vocab_shard]` 后通过 `all_gather` 拼出完整词表 logits，再由各 TP rank 重复执行相同的采样逻辑。
- **可选分片采样（`enable_batch_sharded_sampling`）**：面对超大词表、高并发批次或开销较大的语法掩码/logprobs 计算时，V2 `GPUModelRunner` 对实现了 `compute_logits_local` 的模型（如 Llama、Qwen3.5、GPT-OSS）支持按请求分摊采样（`vllm/v1/worker/gpu/sample/batch_shard.py`）：
  1. **零通信归属规划**：`BatchSharder` 按持久槽位号 `owner = req_state_idx % tp_size` 确定每个请求的唯一归属 rank，Triton 核 `_build_shard_plan_kernel` 在本地生成按归属排序的索引；
  2. **All-to-All 转置并行维度**：各 rank 局部计算 `compute_logits_local` 得到 `[total_logits, vocab_shard]`，再通过一次 `torch.distributed.all_to_all_single` 转置，使每个 rank 仅拿到己方负责请求的完整词表 `[num_local_logits, full_vocab]`；
  3. **分摊采样与结果回拼**：各 rank 只对归属请求执行掩码与采样，最后经 `tensor_model_parallel_all_gather` 还原全局批次顺序。

### 2. Sequence Parallel（SP）：token 维分片与 MoE 桥接接口

所谓 **Sequence Parallel（SP）**，是在原本各 TP rank 持有完全相同 `[T, d]` 激活的位置（如 LayerNorm、残差连接或跨引擎专家路由入口），把激活沿 **token 维（第 0 维）** 均分给各个 TP rank，每张卡只保存和处理 `[T / TP, d]` 切片，避免多张 TP 卡重复计算或重复路由相同的 token。

在基线 `0c81a0371` 中，`vllm/compilation/passes/` 针对 TP 的编译期优化是 `AllReduceFusionPass`（将 `all_reduce` 与随后的 `RMSNorm` 融合以减少显存往返），尚未提供通用编译期 SP Pass。当前 SP 以**模型显式接入原语**形式服务两类场景：

1. **TP 到 MoE EP 的接口桥接（`ParallelConfig.use_sequence_parallel_moe`）**：在同时启用 `enable_expert_parallel`、$\text{TP}>1$、$\text{DP}>1$，且模型实现与 All-to-All 后端均支持该路径时激活。以 `DeepseekV2DecoderLayer` 为例：
   - Attention 层设 `reduce_results=False`，跳过末尾 `all_reduce`，改为 `tensor_model_parallel_reduce_scatter(..., dim=0)`（残差流经 `sequence_parallel_chunk` 切片），把激活按 token 维切分到各 TP rank；
   - 各 rank 局部执行 `post_attention_layernorm` 与 `mlp(..., already_sequence_parallel=True)`，向 EP 专家网络送入互不重复的 token 切片；
   - MoE 结束后在进入下一层 Attention 前通过 `tensor_model_parallel_all_gather(..., dim=0)` 恢复全量 token。其端到端路由收益与 4 卡张量追踪见[大规模 MoE 篇第二章]({% link _drafts/vllm_v1_distributed_moe.md %}#moe-ep-sp)。
2. **模型专用 HyperConnection SP（`enable_hc_sp`）**：针对具备高开销残差流变换的特定架构（如 Qwen4Exp，要求 $\text{TP}>1, \text{PP}=1$）沿序列维分摊 HyperConnection 计算。

### 3. Pipeline Parallel（PP）：层切分与中间张量 P2P 传输

当单机显存不足以存放完整权重，或跨机互联带宽不足以承载跨机 TP 时，Pipeline Parallel 将模型按层纵向切分到多个 stage。

#### （1）层分配策略与 `PPMissingLayer` 占位

- **`get_pp_indices(num_hidden_layers, pp_rank, pp_size)`**（`vllm/distributed/utils.py`）：支持通过环境变量 `VLLM_PP_LAYER_PARTITION` 自定义各 stage 层数；默认策略为均分并将余数 $r = L \bmod \text{PP}$ 从倒数第二段往前分配（`partitions[-2], partitions[-3], ...`，在 $\text{PP} \ge 2$ 时优先避开承载 `LM Head` 的末级与承载 `Embedding` 的首级），平衡各段显存占用。
- **`make_layers()` 与 `PPMissingLayer`**（`vllm/model_executor/models/utils.py`）：每个 stage 构造完整长度的 `nn.ModuleList`，非本级 `[start_layer, end_layer)` 区间填入轻量级占位模块 `PPMissingLayer`（继承自 `nn.Identity`）。这样所有实际层的权重路径编号与原始检查点保持一致，权重加载器直接跳过缺失槽位，前向循环仅迭代 `islice(self.layers, start_layer, end_layer)`。

#### （2）`IntermediateTensors` 异步懒等待与 TP 切片优化

相邻 stage 之间通过 `IntermediateTensors` 字典（常规含 `hidden_states` 与 `residual`，特定投机解码如 EAGLE3 时附带辅助隐藏状态）接力，Worker 侧（`vllm/v1/worker/gpu_worker.py`）包含三项核心优化：

1. **固定地址缓冲支持 CUDA Graph**：非首级 rank 在 `load_model()` 阶段按 `max_num_tokens` 预分配持久化 `self.intermediate_tensors`；运行期将收到的张量拷入该固定地址，使各 PP stage 能够稳定捕获与回放 CUDA Graph。
2. **异步收发与懒等待（`AsyncIntermediateTensors`）**：`Worker.execute_model()` 在进入 `model_runner` 前先调用 `get_pp_group().irecv_tensor_dict(all_gather_group=get_tp_group())` 发起非阻塞接收并包装为 `AsyncIntermediateTensors`，直到 `model_runner` 完成本步输入元数据准备、首次访问 `.tensors` 时才触发 `wait_for_comm()`，让跨级 P2P 传输与主机准备阶段重叠；发送端调用 `isend_tensor_dict`，在下一步 `execute_model()` 入口等待前一步 `_pp_send_work` 完成以保护发送缓冲。
3. **TP 切片传输优化**：在同组 TP rank 持有相同激活的前提下，传入 `all_gather_group=get_tp_group()` 后，凡满足 `tensor.numel() % tp_size == 0`（且未被 `all_gather_tensors` 关闭）的张量，发送端每个 TP rank 仅发送 `reshape(tp_size, -1)[tp_rank]` 这 $1/\text{TP}$ 切片，将跨级 P2P 流量压降为 $1/\text{TP}$；接收端收到切片后再在节点内经 `tp_group.all_gather` 拼回完整张量。不满足整除条件的张量则自动回退为完整发送。

### 4. V1 流水线重叠：`step_with_batch_queue()` 与 `PPHandler`

自回归解码中，单条请求需要拿到第 $t$ 步采样结果才能启动第 $t+1$ 步。若 `EngineCore` 每步都同步等末级 stage 返回后再调度下一步，同一时刻只有 1 个 stage 在计算，其余 $\text{PP}-1$ 个 stage 全部空转。vLLM V1 通过**控制面多批次在途队列（`batch_queue`）**与**数据面 GPU 侧令牌回传（`PPHandler`）**大幅压缩流水线气泡。

#### （1）控制面：`step_with_batch_queue()` 与防重调度错拍

`vllm_config.max_concurrent_batches` 决定允许同时在途的调度批次数：
- 同步 PP（`async_scheduling=False`）：`batch_queue_size = pp_size`；
- 异步 PP（`async_scheduling=True`，仅 V2 `GPUModelRunner` 支持）：`batch_queue_size = pp_size + 1`（额外 1 槽用于掩盖 CPU 调度与 GPU 执行的异步重叠）。

当 `batch_queue_size > 1` 时，`EngineCore` 切入 `step_with_batch_queue()`（`vllm/v1/engine/core.py`）：
1. **填满在途队列**：队列未满且存在可调度请求时，连续调用 `scheduler.schedule()`，以 `non_block=True` 发出 `execute_model` 与 `sample_tokens`（若结构化输出语法依赖前步采样结果，则延迟到弹出最老批次后再发 `sample_tokens`），将 `(future, scheduler_output, exec_future)` 压入 `batch_queue` 左侧；队列尚未填满时直接返回 `(None, model_executed)`，继续塞入下一批。
2. **满队定稿最老批次**：队列达到 `batch_queue_size`（或暂无新批可调）时，从右侧弹出最老批次，等待 `future.result()` 并执行 `scheduler.update_from_output()`。

为防止**同一请求在采样完成前被重复塞进相邻在途批次**，`Scheduler` 在同步与异步模式下采取不同约束：
- **同步 PP**：`_update_after_schedule()` 推进 `num_computed_tokens` 与 `num_in_flight_tokens`，而 `num_output_placeholders == 0`。对 Decode 或 Prefill 末块，在 `update_from_output()` 追回新 token 前，剩余待算 token 为 0，调度器自然跳过该请求，挑选其他请求填充剩余 $\text{PP}-1$ 个微批；Prefill 中间块仍有剩余 prompt token，可连续流水进入后续批次。
- **异步 PP（`AsyncScheduler`）**：因为异步调度预先递增 `num_output_placeholders`，调度器显式写入错拍步号：
  ```python
  request.next_decode_eligible_step = self.current_step + pp_size
  ```
  后续调度检查 `current_step < request.next_decode_eligible_step` 即跳过该请求，保证同一 Decode 请求每隔 $\text{PP}$ 步才再次入队，与数据面 `PPHandler` 的环形接收深度严格对齐。

#### （2）数据面：`PPHandler` 侧流异步回传采样与草稿

异步 PP 下，第 $T+\text{PP}$ 步的 `SchedulerOutput` 下发时，CPU 尚未从末级 stage 取回第 $T$ 步的真实采样结果。`PPHandler`（`vllm/v1/worker/gpu/pp_utils.py`）直接在 GPU 侧完成“末级采样 → 回传前序 stage → 写回占位符”闭环：

```mermaid
sequenceDiagram
    participant S0 as PP Stage 0 (前序)
    participant S1 as PP Stage 1 (末级采样)

    Note over S0,S1: 以 PP=2 为例，环形接收深度 ring_depth = 2
    rect rgb(245, 248, 255)
        Note over S0,S1: Step T（Batch A 进入）
        S0->>S1: main_stream: 前向 + P2P isend IntermediateTensors (A)
        Note over S0: sample_tokens():<br/>在 broadcast_stream 挂起 recv(A) 并记入 queue[-1]
        S1->>S1: main_stream: 末级前向 + sample(A) [+ speculator.propose]
        S1-->>S0: broadcast_stream (pp_broadcast 兄弟组):<br/>broadcast(sampled_tokens, num_sampled/rejected, draft_tokens)
    end
    rect rgb(248, 252, 245)
        Note over S0,S1: Step T+1（Batch B 填充流水线）
        S0->>S1: main_stream: 处理 Batch B（与 A 的回传广播并行）
    end
    rect rgb(255, 248, 242)
        Note over S0,S1: Step T+2（Batch A 下一轮解码到达）
        Note over S0: execute_model() 入口:<br/>pop queue[0] (A)，校验 req_idx_gen_np<br/>main_stream.wait_event(A.event) 写入真实 token/draft
        S0->>S1: main_stream: 使用真实 token 开展 Batch A 新一轮前向
    end
```

`PPHandler` 的四项设计确保回传稳定且与前向计算重叠：
1. **兄弟通信组与独立侧流**：经 `get_pp_group().make_sibling_device_group("pp_broadcast")` 建立独立 NCCL 通信器，并在专用 `broadcast_stream` 上收发，避免反向广播与前向 `IntermediateTensors` P2P 通信互相阻塞。
2. **深度 `pp_size` 的 `PendingRecv` 环形队列**：非末级 rank 在第 $T$ 步 `sample_tokens()` 中，仅为需要采样的批次（`compute_need_sampled_mask` 过滤掉非末段 Prefill）在侧流挂起 `torch.distributed.broadcast` 并记录 CUDA Event 至队尾；$\text{PP}$ 步后，在第 $T+\text{PP}$ 步 `execute_model()` 入口从队头弹出，通过 `main_stream.wait_event(slot.event)` 完成 GPU 侧同步，由 `postprocess_sampled()` 将真实采样 token、拒绝统计修正后的 `num_computed_tokens` 与投机草稿写回 `req_states`。
3. **代际计数器防槽位复用污染（`req_idx_gen_np`）**：在 $T$ 到 $T+\text{PP}$ 步之间，请求可能已中止、抢占或完成，其 `req_idx` 槽位可能已被新请求复用。`PPHandler` 挂起接收时快照 `gen_at_receive_np`，释放槽位时递增 `req_idx_gen_np[req_idx]`；消费时一旦代际号不匹配，直接将对应行置 `idx_mapping = -1` 跳过写回。
4. **中间 stage 辅助隐藏状态中继（`relay_aux_hidden_states`）**：启用 EAGLE3 等需要浅层特征的投机解码时，中间 PP stage 自动将上游收到的辅助隐藏状态键合并进本级输出字典，沿前向 P2P 链路传递到末级 stage 供 speculator 消费。

---

## 四、长上下文并行：PCP、DCP 与分布式 KV 布局 {#dist-cp-kv}

当上下文推进到数十万乃至百万 token 时，Prefill 与 Decode 暴露出截然不同的资源瓶颈：
- **Prefill 是计算受限**：超长 prompt 的二次注意力计算集中在单 TP 组内会显著拉高 TTFT；
- **Decode 是显存容量与访存带宽受限**：每步生成都要读取全部历史 KV Cache，单卡显存容量与 HBM 带宽成为瓶颈。

vLLM V1 针对这两个阶段分别设计了 **PCP（Prefill Context Parallel）** 与 **DCP（Decode Context Parallel）**。

### 1. PCP 与 DCP 的拓扑边界及模型约束

| 维度 | PCP（Prefill Context Parallel） | DCP（Decode Context Parallel） |
| --- | --- | --- |
| **核心目标** | 切分超长 Prefill 计算，降低 TTFT | 沿序列维切分历史 KV Cache，扩容显存并聚合多卡 HBM 带宽 |
| **是否扩大 `world_size`** | **是**（`world_size = PP × PCP × TP`） | **否**（复用现有 `TP` 或 `PCP / TP×PCP` 进程） |
| **物理 KV 布局** | 纯 PCP（`DCP=1`）时各 rank 复制完整 KV | 按 `cp_kv_cache_interleave_size` 交错切分 KV |
| **调度器逻辑块跨度** | 保持单卡 `block_size`（传 `pcp_world_size=1`） | 虚拟块扩张（`virtual_block_size = block_size * dcp_world_size`） |
| **基线支持边界** | V2 `PCPManager` 仅支持 **MLA**（暂不支持多模态/LoRA/Encoder-Decoder）；**PCP+DCP** 进一步要求**稀疏 MLA**（具 `index_topk`）与 `dcp_comm_backend="ag_rs"` | **MLA**（`ag_rs` / `a2a`）及标准 GQA（`FlashAttention` / `FlashInfer`） |

`ParallelConfig._validate_parallel_config()` 规定三轴配置的合法拓扑约束：
- 当 $\text{PCP} = 1$ 时，要求 $\text{TP} \bmod \text{DCP} = 0$（DCP 复用 TP 组内相邻卡）；
- 当 $\text{PCP} > 1$ 时，要求 $\text{DCP} \in \{1, \text{PCP}, \text{TP} \times \text{PCP}\}$。

需要强调的是，拓扑配置公式通过并不代表任意模型都能开启 PCP 或 PCP+DCP；实际可用组合由 `PCPManager.validate_config()` 在启动期按模型类型、稀疏 MLA 属性、投机解码类型与 CUDA Graph 模式（PCP 仅支持 decode-only 全图或分段图）逐项把关。

### 2. PCP（Prefill Context Parallel）：双块交错切分与全收集写缓存

PCP 的切分、映射与还原逻辑全部收口在 Worker 侧的 `PCPManager`（`vllm/v1/worker/gpu/pcp_manager.py`），向上对 `Scheduler` 与 `KVCacheManager` 保持透明。

#### （1）因果注意力负载均衡：双块交错切分（DualChunkSwap）

在因果掩码下，位置靠后的 token 需关注全部前序 token，计算量随位置线性增加。若将长度 $L$ 的 Prefill 序列顺序切成 $P$ 份发给 $P$ 个 rank，末号 rank 的算力开销会远大于首号 rank。

`PCPManager._iter_rank_chunks()` 采用对称双块配对：
- 将查询长度 $L$ 切分为 $2P$ 个块，块长 `chunk_size = ceil(L / (2 * P))`；
- 每个 rank $r \in [0, P - 1]$ 领取首尾对称的两块 `(r, 2P - 1 - r)`。

以 $P = 4$（8 块 $C_0 \dots C_7$）为例，Rank 0 至 Rank 3 依次负责 $(C_0, C_7)$、$(C_1, C_6)$、$(C_2, C_5)$ 与 $(C_3, C_4)$，每卡承担的块索引之和均为 $7$，有效均衡各卡的因果注意力计算量。开启 DCP 时，若短 Prefill 导致末尾块为空（`(2P - 1) * chunk_size >= L`），则退化为全员复制处理该短请求（`replicated_requests`）。

#### （2）全链路协同与 AllGather 写缓存

面向推理期 MLA（压缩后的 latent KV 维度远小于标准 MHA 的完整 K/V），vLLM V1 的 PCP 跳过复杂的 Ring Attention，采用**切分计算 + 全收集 latent 写缓存**路径：

```mermaid
flowchart LR
    GB["全局 InputBatch<br/>(SchedulerOutput)"] --> Part["PCPManager.partition_batch()<br/>双块切分 + 解码排前重排<br/>生成 _padded_gather_idx / _hidden_restore_idx"]
    Part --> Proj["各 PCP rank 独立前向<br/>局部 Q 投影与 latent KV 计算"]
    Proj --> AGKV["pcp_group.all_gather(kv_c_normed, k_pe)<br/>按 _gathered_kv_write_mask 写入 KV Cache"]
    AGKV --> Attn["各 rank 局部注意力<br/>凭 num_computed_tokens_np 复用分块上下文"]
    Attn --> Restore["restore_for_sampling()<br/>pcp_group.all_gather(hidden)[_hidden_restore_idx]"]
    Restore --> Sample["还原全局批次<br/>进入 LM Head 与采样"]
```

关键协同点如下：
1. **局部批次重构与索引缓存**：`partition_batch()` 按“Decode 在前、Prefill 在后”重排局部 token 并填充至各 rank 最大 token 数 `padded_num_tokens`，同时生成三个索引张量：`_padded_gather_idx`（全收集空间到全局 token 映射）、`_hidden_restore_idx`（采样前还原全局顺序）与 `_gathered_kv_write_mask`（标记有效写槽；复制请求仅 rank 0 为 `True`，防止重复写入）。
2. **AllGather 写入与复用分块上下文注意力**：进入 MLA 注意力前，`maybe_gather_mla_latent_cache_inputs()`（`vllm/v1/attention/ops/pcp.py`）沿 `pcp_group` 对 `kv_c_normed` 和 `k_pe` 执行 `all_gather`，各 rank 按 `gathered_kv_slot_mappings`（非归属槽位填 `PAD_SLOT_ID = -1`）写入本地 KV Cache。随后每个局部段只需以自身起始位置作为 `num_computed_tokens_np`，即可直接复用现有的分块上下文注意力路径完成计算。
3. **Decode 阶段的行为分叉**：
   - **纯 PCP（$\text{PCP} > 1, \text{DCP} = 1$）**：`pcp_shard_decode_requests = True`。由于每个 PCP rank 都持有完整 KV 副本，Decode 请求按紧凑序号 `decode_ordinal % P` 轮询分摊给单个归属 rank 计算，再在 `update_kv_cache` 中将所有 token（Decode + Prefill）一并 AllGather 写入，维持各卡 KV 副本一致。
   - **PCP + DCP（$\text{PCP} > 1, \text{DCP} > 1$）**：`pcp_shard_decode_requests = False`。此时 KV Cache 按 DCP 切分，所有参与 rank 共同执行 Decode 请求；`update_kv_cache` 仅对 Prefill 段执行 `pcp_group.all_gather`，Decode 段留在本地按 DCP 归属槽位写入。

### 3. DCP（Decode Context Parallel）：虚拟块映射与低集合通信合并

#### （1）控制面虚拟块扩张、交错槽位与 NIXL 本地配置对齐

[KV Cache 篇第五章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-distributed)已以 $B=16, N_{\mathrm{dcp}}=2, I=4$ 的数值例说明了控制面块跨度与交错排布。将控制面与 Worker 数据面合起来看，整条映射链路的职责清晰分层：

- **控制面（统一逻辑块号）**：对 `dcp_sharded=True` 的缓存组，`resolve_dcp_kv_block_size()` 将每个逻辑块号在 `Scheduler` 与 `KVCacheManager` 中的逻辑跨度扩大为 $B_{\mathrm{virt}} = B \cdot N_{\mathrm{dcp}}$（$B$ 为单卡物理 `block_size`，$N_{\mathrm{dcp}}$ 为 `dcp_world_size`）。所有 DCP rank 共享同一份块表编号，单卡物理页仍按 $B$ 分配。
- **Worker 数据面（交错归属与本地长度）**：给定交错粒度 $I = \text{cp\_kv\_cache\_interleave\_size}$（满足 $I \le B$ 且 $B \bmod I = 0$），全局位置 $p$ 在 `_COMPUTE_SLOT_MAPPING_KERNEL`（`vllm/v1/worker/gpu/block_table.py`）中按如下规则映射：
  - 虚拟块下标 $k = \lfloor p / (B \cdot N_{\mathrm{dcp}}) \rfloor$，块内虚拟偏移 $v = p \bmod (B \cdot N_{\mathrm{dcp}})$；
  - 归属 rank 为 $\lfloor v / I \rfloor \bmod N_{\mathrm{dcp}}$；归属本 rank 时写入物理偏移 $\lfloor v / (I \cdot N_{\mathrm{dcp}}) \rfloor \cdot I + (v \bmod I)$，非归属 rank 置 `PAD_SLOT_ID = -1` 跳过；
  - 长度 $L$ 的序列在 `dcp_rank` $r$ 上实际持有的本地 KV 长度由 `_dcp_local_seq_lens_kernel`（`vllm/v1/worker/gpu/cp_utils.py`）算出：

$$
L_{\mathrm{local}}(r) = \left\lfloor \frac{L}{N_{\mathrm{dcp}} \cdot I} \right\rfloor \cdot I + \operatorname{clip}\!\left(\left(L \bmod (N_{\mathrm{dcp}} \cdot I)\right) - r \cdot I,\; 0,\; I\right).
$$

- **两种典型交错粒度与 NIXL 自动配置解析**：
  - **$I = 1$（默认，Token 级交错）**：第 $i$ 个 token 归属 rank $i \bmod N_{\mathrm{dcp}}$，任意两张卡的本地 KV 长度差不超过 $1$，Decode 访存最均衡；
  - **$I = B$（块级对齐）**：先写满 `(rank 0, block j)` 再写 `(rank 1, block j)`。当实例启用 `NixlConnector` 且用户未显式指定 `--cp-kv-cache-interleave-size` 时，`VllmConfig.adjust_dcp_kv_cache_interleave_size()`（`vllm/config/vllm.py`）会在本实例 Profiling 前自动把 $I$ 解析为各缓存组物理 `block_size` 的最小值，使 DCP 物理页与 NIXL 块级传输直接对齐。该逻辑属于满足条件时的**单实例本地配置解析**，而非 P/D 池之间的在线协商。

#### （2）在线 LogSumExp 合并原理与 MLA 通信路径

Decode 阶段，每个 DCP rank $r$ 只持有序列的部分历史 KV，无法直接对局部输出做简单平均。设 rank $r$ 针对完整查询头集合在本地 KV 分片 $S_r$ 上算出的局部注意力输出为 $O_r$、局部对数和指数为 $m_r$（空分片取 $-\infty$），则全局对数和指数 $m$ 与精确全局输出 $O$ 满足：

$$
m_r = \mathrm{LSE}_r = \log \sum_{j \in S_r} e^{s_j}, \qquad
m = \log \sum_{r=0}^{N_{\mathrm{dcp}}-1} e^{m_r}, \qquad
O = \sum_{r=0}^{N_{\mathrm{dcp}}-1} \exp(m_r - m)\, O_r.
$$

以 **代表性 MLA 模型、`PCP = 1`** 的 Decode 路径（`vllm/v1/attention/ops/dcp.py` 与 `vllm/model_executor/layers/attention/mla_attention.py`）为例，围绕上述公式有两条核心通信后端及一项权重复制优化，每层集合通信次数可从 **3 次压减至 1 次**：

```mermaid
flowchart TB
    subgraph Path1["路径 A：ag_rs（代表 MLA、PCP=1 默认，3 次集合通信 / 层）"]
        A1["① Q AllGather<br/>收集组内全部 Q 头"] --> A2["局部 MQA<br/>产出 (O_r, LSE_r)"]
        A2 --> A3["② LSE AllGather<br/>汇总全组 LSE"]
        A3 --> A4["Triton CorrectAttnCPOut<br/>按 exp(m_r - m) 重标定 O_r"]
        A4 --> A5["③ Output ReduceScatter<br/>求和并按头散回本 rank"]
    end

    subgraph Path2["路径 B：a2a + dcp_q_replicate（代表 MLA、PCP=1，1 次集合通信 / 层）"]
        B1["DCPGroupColumnParallelLinear<br/>加载期复制 Q 权重，本地直出全组 Q 头<br/>(省去 Q AllGather)"] --> B2["局部 MQA<br/>产出 (O_r, LSE_r)"]
        B2 --> B3["Triton Pack<br/>将 (O_r, fp32 LSE_r) 按目标头归属打包"]
        B3 --> B4["① 单次 all_to_all_single<br/>各 rank 收齐己方头的全部 KV 分片贡献"]
        B4 --> B5["Triton Unpack & Combine<br/>数值稳定 LSE 加权归约"]
    end
```

下表汇总 **代表性 MLA 模型在 `PCP = 1` 下** 的 Decode 通信配置：

| 配置组合（`PCP = 1`） | Query 获取方式 | 局部结果合并方式 | 每层集合通信次数 | 工程权衡 |
| --- | --- | --- | --- | --- |
| `ag_rs`（默认） | `dcp_group.all_gather` | `all_gather(LSE)` + Triton 重标定 + `reduce_scatter(O)` | **3** | 通用默认路径 |
| `ag_rs` + `dcp_q_replicate` | 组内复制 Q 投影权重，本地生成 | 同上 | **2** | 用少量 Q 投影冗余算力换取省去 Q 通信 |
| `a2a` | `dcp_group.all_gather` | Triton 打包 `(O, LSE)` + `all_to_all_single` + Triton 合并 | **2** | 将 LSE 与输出合并为单次 All-to-All |
| `a2a` + `dcp_q_replicate` | 组内复制 Q 投影权重，本地生成 | 同上（支持对称内存 `DirectDCPA2AWorkspace` 快速核） | **1** | 每层通信次数最少（部分支持模型如 `GlmMoeDsaForCausalLM` 可采用该组合） |

其中 **`dcp_q_replicate=True`**（限 $\text{DCP}>1, \text{PCP}=1$）的权衡尤为典型：MLA 的查询投影权重体积相对较小，加载期改用 `DCPGroupColumnParallelLinear`（按 `tp_rank = rank // dcp_size` 在 DCP 组内复制权重）并在权重后处理阶段把 `W_UK_T` 沿组内 AllGather 备好；Decode 时各卡直接本地算出组内全部 $N_h \cdot N_{\mathrm{dcp}}$ 个查询头，省去每层的 Query AllGather（Prefill 时仍经 `_local_view(q)` 只取本卡 TP 头分片）。

- **PCP + DCP 组合下的差异路径（不套用上表计数）**：当 $\text{PCP} > 1$ 且 $\text{DCP} > 1$（要求稀疏 MLA 与 `ag_rs`）时，Decode 路径在 Query 对齐与输出收尾上与 `PCP = 1` 不同：
  1. 若 $\text{DCP} > \text{PCP}$（即 $\text{DCP} = \text{TP} \times \text{PCP}$），先沿 `tp_group` 执行 `all_gather` 补齐 Query 头；若 $\text{DCP} = \text{PCP}$，各 rank 本地已持有对应 TP 头，跳过 Query AllGather；
  2. 局部 MQA 完成后先经 `dcp_manager.combine()`（`ag_rs` 归约），再由 `finalize_mla_pcp_decode()`（`vllm/v1/attention/ops/pcp.py`）按输出头数与本卡 `num_heads` 的关系做对齐——不足时沿 `pcp_group.all_gather`，超出时按 `tp_rank` 切片回本地头数。

#### （3）MLA 带缓存 Prefill 与标准 GQA 注意力后端的 DCP 路径

- **MLA Prefill 命中历史前缀**：当 Prefill 存在已缓存上下文时，`_context_parallel_compute_prefill_context()` 先经 `ops.cp_gather_cache` 收集本地分片，调用 `dcp_manager.kv_gather` 拼回完整上下文 KV 并按 `reorg_kvcache` 还原顺序，完成历史上下文注意力后再与当前新增 suffix 注意力经 `merge_attn_states` 合并。
- **标准 GQA 注意力（`FlashAttentionImpl` 与 `FlashInferImpl` 分开处理）**：两个后端均声明 `supports_dcp=True`，但实现拆分粒度有所不同：
  - **`FlashAttentionImpl`**（`vllm/v1/attention/backends/flash_attn.py`）：Prefill 与 Decode 统一经 `_forward_with_dcp()` 执行**两段式拆分**：先在 `max_dcp_context_kv_len > 0` 时沿 `dcp_group` 收集 `query`，对本地分页历史 KV 执行非因果注意力（`seqused_k = dcp_context_kv_lens`）并用 `dcp_combine`（`dcp_a2a_lse_reduce` 或 `cp_lse_ag_out_rs`）归约；再在本地对当前步新增的 `query, key, value` 执行因果注意力；最后由 `merge_attn_states` 合并两段输出。
  - **`FlashInferImpl`**（`vllm/v1/attention/backends/flashinfer.py`）：Prefill 与 Decode 走两条独立路径：
    1. **Prefill 路径**（原生 FlashInfer Wrapper）：由 `BatchDCPPrefillWrapper` 执行两段式——历史上下文非因果 Pass（`dcp_group.all_gather(query)` + 本地分页 KV + `dcp_combine`）与新 token 因果 Pass，再经 `merge_attn_states` 合并（其中通过 `log2_lse_to_ln` 将 FlashInfer 的以 2 为底的 LSE 统一转换为自然对数底）；
    2. **Decode 路径**（原生 `FIDecode` Wrapper；TRT-LLM XQA 因不返回 LSE 而不支持 DCP，自动回退原生路径）：直接在 `decode_query` 上执行 `dcp_group.all_gather`，调用 `decode_wrapper.run(..., return_lse=True)` 一次性算完含最新写入 token 的本地分页 KV，再通过 `self.dcp_combine(..., is_lse_base_on_e=False)` 归约，无需拆出独立的新 token 因果 Pass。

---

## 五、设计总结与源码导航

单引擎分布式并行的核心架构可以概括为四条设计主线：
- **拓扑与通信分层**：以 `ExternalDP × DP × PP × PCP × TP` 五维网格定义所有通信组，用 `device_group` / `cpu_group` 分离 GPU 数据面与 CPU 控制面，经 `torch.ops.vllm.*` 自定义算子让 `torch.compile` 跟踪通信节点与形状，并用 `CustomAllreduce`（含 CUDA Graph IPC 缓冲区注册）和 `ShmRingBuffer` 混合队列分别压低 GPU 与 CPU 控制面通信开销。
- **控制面协议统一**：`RayExecutorV2` 直接继承 `MultiprocExecutor`，原生多机 `mp` 经 `_INNER_DP_WORLD` 交换队列句柄，最终汇流为“单广播队列下发 + 默认唯一 `output_rank`（末级 PP 代表卡）回传 + 异步拷贝线程解耦”的控制闭环，并在启动期向 `Scheduler` 屏蔽底层分片差异。
- **流水线气泡压缩与侧流回传**：控制面借助 `step_with_batch_queue()` 与 `next_decode_eligible_step` 维持 $\text{PP}$ 至 $\text{PP}+1$ 个批次在途；数据面借助 `AsyncIntermediateTensors`（满足整除条件时启用 TP 切片传输）与 `PPHandler`（独立 `pp_broadcast` 兄弟组、侧流 `PendingRecv` 队列及 `req_idx_gen_np` 代际校验）将跨级前向传输与反向采样回传尽量与计算流重叠。
- **长上下文非对称切分**：PCP 由 `PCPManager` 通过双块交错切分均衡因果 Prefill 算力、AllGather latent 写缓存并维持单卡调度块长；DCP 通过虚拟块扩张保持单一逻辑块号空间，结合交错槽位映射（启用 NIXL 时支持单实例本地块对齐解析）与 LSE 加权归约，在代表性 MLA、`PCP=1` 场景下可将 Decode 每层集合通信压减至 1 次。

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| 五维 Rank 网格、通信组与自定义算子 | `vllm/distributed/parallel_state.py::{initialize_model_parallel,GroupCoordinator,graph_capture,all_reduce,reduce_scatter,all_gather}` |
| GPU 通信分发与 CustomAllreduce | `vllm/distributed/device_communicators/{cuda_communicator.py::CudaCommunicator,custom_all_reduce.py::CustomAllreduce,pynccl.py::PyNcclCommunicator}` |
| CPU 共享内存广播与零拷贝大张量 | `vllm/distributed/device_communicators/{shm_broadcast.py::{ShmRingBuffer,MessageQueue,SpinCondition},shm_tensor_arena.py::ShmTensorArena}` |
| 四类 Executor 与 Worker 事件循环 | `vllm/v1/executor/{abstract.py::Executor,uniproc_executor.py::{UniProcExecutor,ExecutorWithExternalLauncher},multiproc_executor.py::{MultiprocExecutor,WorkerProc,FutureWrapper},ray_executor_v2.py::{RayExecutorV2,RayWorkerProc}}` |
| TP 线性层、词表并行与分片采样 | `vllm/model_executor/layers/{linear.py::{ColumnParallelLinear,QKVParallelLinear,RowParallelLinear},vocab_parallel_embedding.py::{VocabParallelEmbedding,ParallelLMHead}}`、`vllm/v1/worker/gpu/sample/batch_shard.py::BatchSharder` |
| PP 层切分、流水线队列与侧流回传 | `vllm/distributed/utils.py::get_pp_indices`、`vllm/v1/engine/core.py::EngineCore.step_with_batch_queue`、`vllm/v1/core/sched/async_scheduler.py::AsyncScheduler`、`vllm/v1/worker/gpu/pp_utils.py::PPHandler` |
| PCP 双块切分与全收集 | `vllm/v1/worker/gpu/pcp_manager.py::PCPManager`、`vllm/v1/attention/ops/pcp.py` |
| DCP 虚拟块、交错槽位与 MLA/GQA 合并 | `vllm/v1/worker/gpu/{block_table.py,cp_utils.py}`、`vllm/v1/attention/ops/dcp.py::{cp_lse_ag_out_rs,dcp_a2a_lse_reduce}`、`vllm/model_executor/layers/attention/mla_attention.py`、`vllm/v1/attention/backends/{flash_attn.py,flashinfer.py}`、`vllm/config/vllm.py::VllmConfig.adjust_dcp_kv_cache_interleave_size` |

### 系列前后衔接

- [启动流程与模型抽象]({% link _drafts/vllm_v1_startup.md %})：上游配置解析与静态规划流程，本文的分布式通信组、TP/PP 权重切分与全局 KV 规划在其阶段内完成初始化。
- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-distributed)：控制面逻辑块表与物理块池实现，第五章从控制面视角交代了 TP/PP 全局组对齐、容量木桶对齐与 DCP 虚拟块跨度，与本文第四章的数据面执行与通信闭环互为补充。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：V2 `GPUModelRunner` 数据面主线，本文的 `PPHandler`、`PCPManager` 与 `BatchSharder` 均挂接在其 `execute_model` / `sample_tokens` 生命周期中。
- [外部 KV 传输、PD 分离与分层卸载]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})：分布式体系第三层（跨实例松耦合数据面），通过 `kv_cache_groups_tp_replicas()` 与 `cp_kv_cache_interleave_size` 在支持的布局兼容边界与本文单引擎并行对接。
- [大规模 MoE 分布式并行]({% link _drafts/vllm_v1_distributed_moe.md %})：分布式体系第二层，展开跨引擎 `DP` 锁步协同、Wide-EP、MoE SP、All-to-All 后端谱系、DBO 微批重叠与 EPLB / Elastic EP。
