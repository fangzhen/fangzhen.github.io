---
layout: post
title: "vLLM V1 架构与实现：Worker 与 ModelRunner（以 DeepSeek-V4.1 Flash 为例）"
tags: llm vllm architecture distributed-systems deepseek gpu-kernel
date: 2026-10-30
update: 2026-11-25
featured: false
---

* TOC
{:toc}

## 模型执行的整体视角

[启动与模型抽象篇]({% link _drafts/vllm_v1_startup.md %})在 GPU Worker 上建立了模型模块树、绑定了物理 KV Cache 张量并预热捕获了 CUDA Graph 候选；[调度器与单步执行闭环篇]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})在每个调度步为活跃请求分配了 Token 预算与各组物理块号，并打包出 `SchedulerOutput`。本文承接这两个上游产出，聚焦单个执行步在 GPU 侧的完整闭环：**V2 `GPUModelRunner` 同步持久请求状态、匹配执行图、构造输入与注意力元数据、驱动 Flash 40 层前向计算，并完成 GPU 采样与异步回传**。

在 V2 执行架构中，Worker 进程内围绕两类对象分工协作：**启动就绪的静态资产**跨全生命周期复用于每一轮前向，**运行期动态容器**则基于预分配缓冲承接每个批次的增量调度指令：

| 类别 | 核心对象 | 驻留位置与生命周期 | 核心职责 |
| --- | --- | --- | --- |
| 启动静态资产 | `model`、`kv_cache` 绑定视图、`ModelCudaGraphManager`、`ModelState` | 模块树、管理器与状态对象驻留 CPU Python 运行时；权重参数、已绑定 `kv_cache` 张量与模型持久缓冲驻留 GPU 显存，CUDA Graph 由运行时管理图资源并复用静态设备缓冲（详见[启动篇第二、三章]({% link _drafts/vllm_v1_startup.md %}#startup-execution-layer)） | 提供模型前向与词表投影权重、物理块底层显存视图、已捕获 `FULL`/`PIECEWISE` 执行图以及模型专属准备钩子 |
| 跨步持久状态 | `RequestState`、`BlockTables` | CPU 控制结构 + UVA / GPU 持久预分配张量，按请求槽位跨步保留 | 保存请求全量 Token 历史、已算进度、`last_sampled_tokens` 与各组块表；每步仅做增量写入 |
| 单步批次容器 | `InputBuffers`、`InputBatch`、`BatchExecutionDescriptor` | GPU 预分配复用缓冲 + 单步 Python 描述符 | 承接本步的 `input_ids`、`positions`、`query_start_loc`、`seq_lens`、`logits_indices` 与选中图模式 |
| 阶段交接与回传 | `ExecuteModelState`、`SamplerOutput`、`AsyncOutput`、`ModelRunnerOutput` | 单步暂存 → GPU copy stream 异步 D2H → CPU 结果 | 衔接 `execute_model()` 与 `sample_tokens()`，非阻塞回传有效采样 Token 与传输结果 |

```mermaid
flowchart LR
    SO["SchedulerOutput<br/>(增量请求、Token 数、新增块号)"] --> S1["一、状态同步与图派发<br/>RequestState / BlockTables / CudaGraphManager"]
    S1 --> S2["二、输入与元数据构建<br/>InputBatch / slot_mappings / ModelState"]
    S2 --> S3["三、模式分发与模型前向<br/>FULL / PIECEWISE / Eager → Flash 40 层"]
    S3 --> S4["四、词表投影、采样与回传<br/>compute_logits / Sampler / AsyncOutput"]
    S4 --> MRO["ModelRunnerOutput<br/>回传 Scheduler.update_from_output()"]
```

### 1. 端到端单步执行与采样调用总链

单步执行被 EngineCore 拆成两次紧邻的 RPC 调用——`execute_model()` 与 `sample_tokens()`（便于 CPU 在 GPU 前向期间并行计算结构化输出语法掩码）。底层工作进程中的类名为 `Worker`（`vllm/v1/worker/gpu_worker.py`），其持有的 V2 Runner 为 `vllm/v1/worker/gpu/model_runner.py::GPUModelRunner`（别名 `GPUModelRunnerV2`，区别于旧版 `vllm/v1/worker/gpu_model_runner.py`）：

```text
[启动就绪前提（详见启动篇第二、三章）]
Worker.init_device() → load_model() / init_model_state() → initialize_kv_cache() → compile_or_warm_up_model() / capture_model()

[单步前向调用链：Worker.execute_model(scheduler_output)]      # vllm/v1/worker/gpu_worker.py:1330
  ├─ 非首 PP rank：irecv_tensor_dict() 异步接收上一级中间张量
  ├─ GPUModelRunner.execute_model(scheduler_output, intermediate_tensors) # vllm/v1/worker/gpu/model_runner.py:1794
  │    ├─ [第一章放大] 状态清理与增量同步
  │    │    ├─ update_pp_decode_requests() → finish_requests() → free_states()
  │    │    ├─ add_requests() → update_requests() → block_tables.apply_staged_writes()
  │    │    └─ gather_batch_req_state() → dispatch_cg_and_sync_dp()       # 匹配 BatchExecutionDescriptor
  │    ├─ [第二章放大] 输入缓冲、槽位映射与模型专属准备
  │    │    ├─ prepare_inputs() → prepare_attn() → model_state.preprocess_state()
  │    │    └─ build_slot_mappings_by_layer() → model_state.prepare_attn() → model_state.prepare_inputs()
  │    └─ [第三章放大] 执行模式分发与前向计算
  │         ├─ FULL：kv_connector.pre_forward() → cudagraph_manager.run_fullgraph(batch_desc)
  │         ├─ PIECEWISE / NONE：set_forward_context() → kv_connector.pre_forward() → run_pw_graph() / self.model(**model_inputs)
  │         └─ kv_connector.finish_forward() → 暂存 ExecuteModelState（非末 PP rank 返回中间张量）
  └─ 非末 PP rank：isend_tensor_dict() 异步发送中间张量给下一级

[单步采样与回传调用链：Worker.sample_tokens(grammar_output)]   # vllm/v1/worker/gpu_worker.py:579
  └─ GPUModelRunner.sample_tokens(grammar_output)              # vllm/v1/worker/gpu/model_runner.py:2181
       └─ [第四章放大] 词表投影、GPU 采样、异步复制与原地状态更新
            ├─ 消费 ExecuteModelState → sample()（按 logits_indices 切片 → compute_logits() → 语法掩码 → Sampler.__call__()）
            ├─ 构造 ModelRunnerOutput → AsyncOutput（copy stream 启动非阻塞 D2H 复制）
            ├─ kv_connector.post_forward() → postprocess_sampled()        # GPU 原地更新进度与 last_sampled_tokens
            └─ 返回 AsyncOutput；消费方调用 AsyncOutput.get_output() 同步取出最终 ModelRunnerOutput
```

### 2. 源码基线与贯穿请求

本文沿用同系列固定基线与场景参数：

- **源码与配置基线**：vLLM 提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)（2026-10-29），模型为 **DeepSeek-V4.1-Flash-1017**（简称 Flash，配置提交 `1bae0e1088993b9b82de08f59de5be5a34e42170`）；执行路径为 V2 `GPUModelRunner`，40 层主干、无投机解码、`PP=PCP=DCP=1`、SM100 FlashMLA MXFP8 packed 路径（`G0`–`G3` 四组，物理块步幅 422,400 B，详见[启动篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-flash-four-groups)）。
- **贯穿请求 A**：512 Token Prompt（`[t0, ..., t511]`）、无前缀命中；重点追踪首步 Prefill Chunk `[0, 64)`（携带 `G0`–`G3` 块表 `([1,2], [3,4], [5], [6])`）如何穿过前向管道，并在第四章衔接末块 `[448, 512)` 产出首个生成 Token `y0` 与首次 Decode 位置 `512`。

---

## 一、状态同步与执行模式选择 {#worker-state-dispatch}

本章放大 `GPUModelRunner.execute_model()` 的前半段：将 CPU 传来的增量 `SchedulerOutput` 写入按请求槽位索引的 GPU/UVA 状态缓冲与块表，并依据本批真实工作量在已捕获的 CUDA Graph 候选中敲定执行模式与填充尺寸。

### 1. 核心数据结构：`RequestState`、`BlockTables` 与 `BatchExecutionDescriptor`

**（1）`RequestState`（`vllm/v1/worker/gpu/states.py`）：跨步持久请求槽位池**

**请求槽位是 Runner 为已登记请求分配的整数下标 `req_idx`。** 同一个下标定位多张预分配表中的对应行。例如 A 占用槽位 `7`，其 Token 历史在 `all_token_ids[7, :]`，各缓存组也用块表第 `7` 行记录 A 的物理块号。这里的 `7` 是状态行号，块表里记录的 `5` 才是 KV Cache 物理块号。

`RequestState.add_request()` 从 `free_indices` 取出空闲下标，登记请求 ID 与下标的双向映射，再写入初始状态。只要 A 仍登记在 Runner 中，它的批内位置可以随调度变化，`req_idx` 保持不变。请求结束或被抢占时，`finish_requests()` 触发 `RequestState.remove_request()` 删除映射、归还下标，预分配的缓冲留给后续请求复用。

```python
# vllm/v1/worker/gpu/states.py（精简核心字段）
class RequestState:
    req_id_to_index: dict[str, int]        # req_id → 持久槽位下标
    index_to_req_id: dict[int, str]
    free_indices: list[int]                # 可复用空闲槽位池

    prompt_len: UvaBackedTensor            # [max_reqs] int32，Prompt 长度
    prefill_len: UvaBackedTensor           # [max_reqs] int32，需要完成 Prefill 的目标长度
    all_token_ids: StagedWriteTensor       # [max_reqs, max_model_len] int32，默认使用 UVA 主机内存
    total_len: StagedWriteTensor           # [max_reqs] int32，当前已知总 Token 数
    num_computed_tokens: StagedWriteTensor # [max_reqs] int32，GPU 侧精确已算 Token 数
    num_computed_tokens_np: np.ndarray     # CPU 乐观上界副本

    last_sampled_tokens: torch.Tensor      # [max_reqs, 1] int64，GPU 常驻最近采样 Token ID
    draft_tokens: torch.Tensor             # [max_reqs, num_spec_steps] int64
```

<details markdown="1">
<summary>张量封装、存储位置与更新路径</summary>

`torch.Tensor` 是底层张量类型。`UvaBackedTensor` 和 `StagedWriteTensor` 是 vLLM 的封装，各自持有一个供 GPU 算子使用的 `torch.Tensor`（`.gpu`）。`.gpu` 表示使用方；数据实际可以在 GPU 显存，也可以在 GPU 能直接访问的主机内存。

| 类型与字段 | 底层存储 | 更新路径 |
| --- | --- | --- |
| `torch.Tensor`：`last_sampled_tokens`、`draft_tokens` | `torch.zeros(..., device=device)` 分配的显存 | GPU 路径直接读写；例如下一步 Decode 直接读上一步的采样结果。 |
| `UvaBackedTensor`：`prompt_len`、`prefill_len` | 普通 CPU 张量保存原表，`.np` 是原表的 NumPy 视图；`.gpu` 指向轮转缓冲中的当前快照 | `prompt_len.np[7] = 512` 先改原表；`copy_to_uva()` 将指定范围复制到下一个页锁定缓冲，再把 `.gpu` 切换到该缓冲的 CUDA 视图。复用缓冲前，调用方须确保旧的 GPU 读取已结束。 |
| `StagedWriteTensor`：`all_token_ids` | 默认是一张固定的页锁定主机内存表，`.gpu` 持有其 CUDA 视图 | `stage_write(7, 0, token_ids)` 先登记待写差量；`apply_write()` 将行号、起始列和数据等打包到独立的暂存缓冲，再由 Triton 内核写入目标表的第 `7` 行。目标表原地更新，`.gpu` 无需切换。 |
| `StagedWriteTensor`：`num_computed_tokens`、`total_len` | 固定的 GPU 显存张量 | CPU 更新走同一套差量提交路径，区别在于内核写入的目标地址位于显存。 |

在 CUDA 的 UVA 路径上，`UvaBuffer` 分配页锁定 CPU 张量，再通过 `get_accelerator_view_from_cpu_tensor()` 为同一块内存创建 CUDA 张量视图。这一步不复制数据到显存。`StagedWriteTensor` 根据 `uva_instead_of_gpu` 选择目标的分配方式：`all_token_ids` 默认开启以节省显存，不支持 UVA 或要求 Token 历史常驻显存时改用设备分配；`num_computed_tokens` 和 `total_len` 沿用默认的设备分配。

</details>

**（2）`BlockTables`（`vllm/v1/worker/gpu/block_table.py`）：按缓存组维护的物理块页表与槽位计算器**

`BlockTables` 按 KV Cache 缓存组（`num_kv_cache_groups`，如 Flash 的 `G0`–`G3`）保存两类索引数据：**请求逻辑块到物理块号的页表映射**，以及**本步待算 Token 的线性物理写入槽位**（表内仅保存整数块号与槽位索引，实际 KV 张量驻留在启动期绑定的显存缓冲中）。

在索引维度上，它承接 `RequestState` 的持久请求槽位，同时维护按批次排列的前向工作视图：例如请求 A 占用持久槽 `7`、`G0` 分配到物理块 `[1, 2]`、`G2` 分配到 `[5]`，则持久表 `block_tables[0]` 第 `7` 行前两列存 `[1, 2]`、`block_tables[2]` 第 `7` 行首列存 `[5]`；当 A 排在本批第 `0` 位时，前向视图 `input_block_tables[0]` 与 `input_block_tables[2]` 的第 `0` 行会分别收集出 `[1, 2]` 与 `[5]`。

```python
# vllm/v1/worker/gpu/block_table.py（精简核心字段）
class BlockTables:
    # 1. 组级布局与策略配置（按 num_kv_cache_groups 对齐）
    block_sizes: list[int]                   # 各组逻辑块跨度 B（如 Flash G0/G1=32, G2=256）
    sliding_window_reach: torch.Tensor       # 各组滑窗保留跨度；0 表示不做滑窗前缀屏蔽
    slot_mapping_enabled: torch.Tensor       # 各组是否生成通用逐 Token 写入槽位（环形缓存等为 False）
    dcp_sharded: torch.Tensor                # 各组是否启用 DCP 切分（配合 cp_size/cp_rank/cp_interleave）

    # 2. 跨步持久块表（按持久槽 req_idx 索引）
    block_tables: list[StagedWriteTensor]    # 每组 [max_num_reqs, max_num_blocks_g] int32，GPU 显存
    num_blocks: UvaBackedTensor              # [num_kv_cache_groups, max_num_reqs] int32，各请求有效块数

    # 3. 单步前向静态缓冲（固定 GPU 地址，供 CUDA Graph 复用）
    input_block_tables: list[torch.Tensor]   # 每组 [max_num_reqs, max_num_blocks_g] int32，按 batch_idx 排列
    slot_mappings: torch.Tensor              # [num_kv_cache_groups, max_num_batched_tokens] int64，线性写入槽位
```

围绕这份结构，各模块按**增量写入 → 单步组装 → 前向读写**三段分工协作：

- **控制面写入**：`GPUModelRunner` 在 `add_requests()` / `update_requests()` 调用 `append_block_ids()` 暂存调度器下发的新块号，再经 `apply_staged_writes()` 批量提交到 `block_tables` 与 `num_blocks`（详见下文[数据面块维护机制](#worker-block-ops)）。
- **单步组装**：`GPUModelRunner.prepare_attn()`（以及 PCP 场景的 `PCPManager`、投机解码 `Speculator`）在每步前向准备期调用 `gather_block_tables()` 与 `compute_slot_mappings()`，分别填充本批 `input_block_tables` 与 `slot_mappings` 切片；预热与 CUDA Graph 捕获阶段则调用 `get_dummy_block_tables()` / `get_dummy_slot_mappings()` 复用同一设备地址（详见[第二章步骤 7](#worker-inputs)）。
- **前向读写消费**：`input_block_tables` 切片经 `ModelState.prepare_attn()` → `build_attn_metadata()` 写入 `CommonAttentionMetadata.block_table_tensor`，翻译为各层 `AttentionMetadata`，供注意力内核（FlashMLA / FlashInfer）按页**读取历史 KV**，也供禁用通用槽位映射的特殊组（如 Flash 的 `G3` 压缩器环或 Mamba 状态层）自行定位物理块；`slot_mappings` 切片一路进入 `CommonAttentionMetadata.slot_mapping`（供后端构建器执行重放掩码或压缩槽位折算），另一路经 `build_slot_mappings_by_layer()` 注入 `forward_context`，供前向 KV 写入算子定位本步新 KV 的**物理写入位置**（详见[第二章步骤 8](#worker-inputs)与[第三章](#worker-forward)）。

**（3）`BatchExecutionDescriptor`（`vllm/v1/worker/gpu/cudagraph_utils.py`）：单步执行模式描述符**

```python
# vllm/v1/worker/gpu/cudagraph_utils.py（精确定义）
@dataclass(frozen=True)
class BatchExecutionDescriptor:
    cg_mode: CUDAGraphMode                 # NONE / PIECEWISE / FULL
    num_tokens: int                        # 本步执行容量（含对齐补齐位置）
    num_reqs: int | None                   # 图要求的请求容量；PIECEWISE 常为 None（按真实请求数）
    uniform_token_count: int | None = None # 限定每请求相同输入长度时非空（如常规 Decode 为 1）
    max_query_len: int | None = None       # 可变长度 Decode 图允许的每请求最大输入长度
    num_active_loras: int = 0
    num_ubatches: int = 1
```

### 2. 调用流水线：状态更新、块表提交与 CUDA Graph 派发

放大 `GPUModelRunner.execute_model()`（`vllm/v1/worker/gpu/model_runner.py:1794–1920`）的前五个步骤：

```text
GPUModelRunner.execute_model(scheduler_output, intermediate_tensors)
  │  [步骤 1] 回收结束请求与挂起状态
  ├─ update_pp_decode_requests()                            # 流水线并行下同步前步 Decode 状态
  ├─ finish_requests(scheduler_output)                      # 移除完成或被抢占的请求，归还持久槽位
  ├─ free_states(scheduler_output)                          # 清理调度器指定的多模态编码器缓存
  │
  │  [步骤 2] 登记新请求并应用已有请求增量
  ├─ add_requests(scheduler_output)
  │    ├─ 为 scheduled_new_reqs 分配持久槽位，写入 prefill_token_ids、prompt_len、采样参数
  │    ├─ block_tables.append_block_ids(...) 暂存各组初始块表
  │    └─ model_state.add_request(...)                      ◀── 扩展点 A：记录模型专属请求状态（如 replay_start）
  ├─ update_requests(scheduler_output)
  │    ├─ 更新 scheduled_cached_reqs 的进度、新增 Token 与新增块号
  │    └─ 按 SchedulerOutput 指令先执行新块清零（new_block_ids_to_zero），再执行 CoW 块拷贝（kv_cache_block_copies）
  │
  │  [步骤 3] 批量提交块表更新与空批次快速返回
  ├─ block_tables.apply_staged_writes()                     # 将步骤 2 暂存的块表变更一次提交至设备
  └─ 若本步无前向计算（如纯异步 KV 传输步）：走零工作量 Connector 路径提前返回
  │
  │  [步骤 4] 收集本步批次工作量
  ├─ batch_req_state, uniform_tok_count = gather_batch_req_state(scheduler_output, dummy_run)
  │    └─ 构建本批请求顺序到持久槽位的 idx_mapping；统计 num_reqs、num_toks、是否含 Prefill
  │       （若批次含 Prefill，将传给派发函数的 max_query_len 置为 None，避免误入 Decode 专用图）
  │
  │  [步骤 5] CUDA Graph 候选匹配与 DP 副本协同
  └─ batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(   # vllm/v1/worker/gpu/dp_utils.py:215
         self.cudagraph_manager, num_reqs, num_toks, uniform_tok_count, self.dp_size, self.dp_rank, ...)
       ├─ 若 need_eager=True（如显存 profiling 或跳过编译）：直接返回 cg_mode=NONE
       ├─ 否则调用 cudagraph_manager.dispatch(...)          # vllm/v1/worker/gpu/cudagraph_utils.py:529
       │    └─ 按 FULL → PIECEWISE 优先级遍历已捕获候选表，核对 num_tokens / num_reqs /
       │       uniform_token_count / max_query_len / LoRA / ubatch 兼容性；无兼容项则回退 NONE
       └─ 若 dp_size > 1：跨 DP 副本同步执行模式与对齐尺寸（任一副本需 NONE 则全体回退 NONE）
```

这条流水线体现出 V2 Runner 的两项核心工程优化：

- **持久槽位与批次索引分离（`idx_mapping`）**：请求 A 一旦登记在 `RequestState` 的第 $$k$$ 个持久槽位，直到完成或抢占前始终不动；每步 `gather_batch_req_state()` 仅构建一个轻量的整数映射数组 `idx_mapping`，把本批第 $$0, 1, \dots$$ 个请求指向各自的持久槽位。
- **图匹配前置到输入构建之前**：在步骤 5 确定 `batch_desc.num_tokens`（含填充尺寸）和 `cg_mode` 后，第二章的 `prepare_inputs()` 才能一次性把真实输入与 padding 槽位写入与该捕获图匹配的静态缓冲区。

#### 数据面块维护机制：差量提交、物理清零与 CoW 拷贝 {#worker-block-ops}

步骤 2 与步骤 3 承载了控制面块号指令向 GPU 物理显存落地的三项关键机制（控制面触发条件见[KV Cache 管理与核心算法篇]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-block-pool)）：

1. **`BlockTables` 差量块号提交**：每个缓存组持有一张按持久请求槽位索引的 GPU `StagedWriteTensor[max_num_reqs, group_row_capacity]` 与一份 CPU/UVA 同步的 `num_blocks` 计数。新请求覆盖写入（`overwrite=True` 从列 0 起写，逻辑长度由计数约束，不清表尾），续跑请求按当前计数追加。调用 `apply_staged_writes()` 时，Runner 仅将本步变动的 `(row, start, payload)` 打包进轮转 UVA staging 缓冲，由 Triton `_apply_write_kernel`（多组由 `FusedStagedWriter` 合并为单次 kernel launch）scatter 写入目标行，再发布 `num_blocks` 的 UVA 快照。该路径仅同步整数块 ID 元数据，不搬运 KV 显存内容。
2. **物理块清零（`new_block_ids_to_zero`）**：仅当模型启用 `needs_kv_cache_zeroing`（如含 Mamba 层或混合精度 KV）时由调度器下发。`KVBlockZeroer` 在初始化时枚举各 `AttentionSpec` 的真实物理存储段 `(base, block_stride, page_span)`（跳过 Mamba 规格并处理 overlay / 虚拟拆块），每步仅做一次索引 H2D，再由 Triton `_zero_kv_blocks_kernel` 按 `(block, segment, chunk)` 批量写零。同步外部读取 Connector 若保证完整覆盖某些注意力块，可在下发前将其从清零名单排除。
3. **写时拷贝（`kv_cache_block_copies`）**：面对 Partial Block Caching 触发的 `(src, dst)` 整块拷贝列表，`copy_kv_cache_blocks_inplace` 对全部层张量视图按几何结构去别名（当底层存储恰好按完整调度块连续平铺时直接转 `uint8` storage view 按底层存储对象去重，否则将虚拟 kernel 块折回调度块粒度），随后经 PyTorch CUDA 高级索引 `blocks[dst] = blocks[src]` 完成整块复制。

步骤 2 内必须维持**严格执行序：先 `apply` 暂存记录 → 再物理清零 → 再 CoW 拷贝 → 最后进入前向（零 Token 纯传输快路径亦在维护完成后返回）**。先清零后 CoW 防止清零指令抹掉刚复制出的目标块；CoW 在前向之前完成保证模型只读到私有副本；清零与 CoW 均落在模型计算之前，使调度器持有的共享源块在步序安全栅栏后即可归还块池。

### 3. 实例追踪：请求 A 首步的槽位登记与图模式匹配

请求 A 首步的 `SchedulerOutput` 仅包含一条新请求记录与四组初始块表：

```text
scheduled_new_reqs:
  - req_id: "A"
    prefill_token_ids: [t0, t1, ..., t511]     # 完整 512 Token 写入持久 UVA 缓冲
    num_computed_tokens: 0
    block_ids: ([1, 2], [3, 4], [5], [6])      # 对应 G0(SWA偶) / G1(SWA奇) / G2(主latent+索引K) / G3(压缩环)
num_scheduled_tokens: {"A": 64}
total_num_scheduled_tokens: 64
```

沿着步骤 1–5 追踪请求 A 的落位：

- **步骤 2–3**：`add_requests()` 从空闲池为 A 分配示例持久槽位 `7`，将全部 512 个 Prompt Token 写入 `all_token_ids[7, :512]`，四组块表写入 `BlockTables` 暂存区并由 `apply_staged_writes()` 一次同步到 GPU。同时 `DeepseekV41ModelState.add_request()` 记录本请求的 `replay_start`（首步无前缀重放，为 `0`）。
- **步骤 4**：`gather_batch_req_state()` 产出 `req_ids=["A"]`、`idx_mapping=[7]`（批内第 0 个请求指向持久槽 7）、`num_reqs=1`、`num_toks=64`、`has_prefill=True`，并清空 `max_query_len`。
- **步骤 5**：`CudaGraphManager.dispatch()` 按启动期捕获的候选表匹配结果如下：

| 启动期已捕获候选配置 | 请求 A 首步（1 req、64 Token、含 Prefill） | 匹配结果 |
| --- | --- | --- |
| `FULL` 仅限 `uniform_token_count=1`，另有容量 $$\ge 64$$ 的 `PIECEWISE` 候选 | 每请求长度 64，跳过单步 Decode 整图，命中分段图候选 | `PIECEWISE` |
| 存在容量 $$\ge 64$$、允许混合批次形状的 `FULL` 候选 | 满足整图候选全部约束 | `FULL` |
| 仅捕获单 Token Decode 图，或最大捕获尺寸 $$< 64$$ | 超出所有已捕获候选范围 | `NONE`（直接执行） |

> **与标准模型的对照**：步骤 1–5 属于 Runner 通用控制面，标准 Llama 与 Flash 执行完全相同的槽位管理、块表提交与图模式派发逻辑；唯一差异在于步骤 2 中 Flash 的 `DeepseekV41ModelState.add_request()` 会额外记录 `replay_start` 等模型专属元信息。

---

## 二、输入缓冲区、注意力元数据与模型专属准备 {#worker-inputs}

确定 `batch_desc` 后，Runner 进入 `execute_model()` 的中段：将本步待算 Token 填入 GPU 静态输入缓冲，按缓存组算出物理写入槽位，并经由通用构建器与 `ModelState` 扩展点组装出每层注意力所需的元数据与模型专属输入。

### 1. 核心数据结构：`InputBuffers`、`InputBatch` 与 `CommonAttentionMetadata`

**（1）`InputBuffers` 与 `InputBatch`（`vllm/v1/worker/gpu/input_batch.py`）**：

`InputBuffers` 是启动期按 `max_num_tokens` 预分配的 GPU 静态张量池（含 `input_ids`、`positions`、`is_padding`、`query_start_loc`、`seq_lens`、`dcp_local_seq_lens`）。每步 `prepare_inputs()` 原地填好这些缓冲的切片视图，再封装成单步 `InputBatch`：

| `InputBatch` 核心字段 | 含义与作用 |
| --- | --- |
| `req_ids`、`idx_mapping` / `idx_mapping_np` | 本批请求顺序及其对应的持久 `RequestState` 槽位索引 |
| `input_ids`、`positions`、`is_padding` | 本步待算的 Token ID、各 Token 在所属请求完整序列中的原始位置、Graph padding 标记 |
| `query_start_loc` / `query_start_loc_np` | CSR 风格前缀和边界（相邻两项界定单个请求在 `input_ids` 中的切片范围） |
| `seq_lens`、`num_computed_tokens_np`、`prefill_len_np` | 本步结束时的因果可见总长度、已算进度与 Prefill 目标长度 |
| `logits_indices`、`cu_num_logits` | 指示第四章词表投影时应从 `hidden_states` 中抽取哪些行（每个常规请求取自身尾位置） |
| `num_tokens` / `num_tokens_after_padding`、`has_prefill` | 真实输入 Token 数、图对齐填充后的执行长度以及批次含 Prefill 标记 |

**（2）`CommonAttentionMetadata`（`vllm/v1/attention/backend.py:395–480`）与 `ModelState`**：

- `CommonAttentionMetadata` 是 Runner 向各个 `AttentionBackend` 元数据构建器传递的标准输入契约，核心字段包括 `query_start_loc`、`seq_lens`、`num_reqs`、`num_actual_tokens`、`max_query_len`、`max_seq_len`、`block_table_tensor`、`slot_mapping`、`positions`、`is_prefilling`、`causal`。
- `ModelState`（默认 `DefaultModelState`，`vllm/v1/worker/gpu/model_states/default.py`）封装模型特有的前向准备钩子：`preprocess_state()`、`prepare_attn()`、`prepare_inputs_embeds()`、`prepare_inputs()` 与采样后的 `postprocess_state()`。

### 2. 调用流水线：输入填充、槽位映射与 `ModelState` 扩展点

放大 `GPUModelRunner.execute_model()` 的输入与注意力准备阶段（`vllm/v1/worker/gpu/model_runner.py:1422–1649, 1920–2060`）：

```text
GPUModelRunner.execute_model()（续）
  │  [步骤 6] 填充 GPU 输入缓冲区，构造 InputBatch
  ├─ input_batch = prepare_inputs(scheduler_output, batch_req_state, batch_desc, ...)
  │    ├─ 按 VLLM_MOE_SKIP_PADDING 条件填充 is_padding 掩码，按 num_scheduled_tokens 前缀和经 async_tensor_h2d() 写入 query_start_loc
  │    ├─ [若 has_prefill] prepare_prefill_inputs()         # 从 RequestState.all_token_ids 抽取本步 Prefill Token
  │    ├─ prepare_pos_seq_lens()                            # 填充每个 Token 的 positions 与每请求 seq_lens
  │    ├─ combine_sampled_and_draft_tokens()                # 合并 GPU last_sampled_tokens / 草稿并生成 logits_indices
  │    └─ 封装返回 InputBatch
  │
  │  [步骤 7] 收集本批块表并计算各组物理写入槽位
  ├─ block_tables, slot_mappings = prepare_attn(input_batch) # 返回 input_block_tables 与 slot_mappings 的本批切片
  │    ├─ block_tables.gather_block_tables(idx_mapping, num_reqs_padded=..., num_computed_tokens=...)
  │    │    └─ 按组抽出本批二维块表 [num_reqs_padded, max_blocks]，并在前向批次视图中把滑窗窗口外旧块屏蔽为 null_block（物理块归还由 Scheduler 控制）
  │    └─ block_tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, num_tokens_padded=...)
  │         └─ 输出 [num_groups, num_tokens_padded] 物理槽位；Graph padding 及禁写组位置填 PAD_SLOT_ID
  ├─ model_state.preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens.gpu)
  │
  │  [步骤 8] 层级写入映射与后端注意力元数据构建             ◀── 扩展点 B：AttentionBackend.MetadataBuilder + ModelState.prepare_attn()
  ├─ slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, kv_cache_config)
  │    └─ 按 kv_cache_groups 将组级 slot_mappings[g] 别名为每个 layer_name 的视图
  ├─ attn_metadata = model_state.prepare_attn(input_batch, batch_desc.cg_mode, block_tables, slot_mappings, attn_groups, ...)
  │    └─ 默认委派 build_attn_metadata()                     # vllm/v1/worker/gpu/attn_utils.py:447
  │         ├─ 按缓存组打包 CommonAttentionMetadata
  │         └─ 调用各 AttentionBackend 元数据构建器（build_metadata() / build_metadata_for_cudagraph_capture()）
  │              产出 dict[layer_name, AttentionMetadata]
  │
  │  [步骤 9] 多模态嵌入与模型专属额外输入                   ◀── 扩展点 C：ModelState.prepare_inputs()
  ├─ [首 PP rank 若含多模态输入] model_state.prepare_inputs_embeds(...)（若模型声明 requires_raw_input_tokens 则同时保留 input_ids）
  └─ model_inputs = {"input_ids": ..., "positions": ..., "inputs_embeds": ..., "intermediate_tensors": ...,
                     **model_state.prepare_inputs(input_batch, req_states)}
```

关于步骤 6–8 有四点底层机制决定运行期正确性：

- **多请求拼接与 Graph padding 隔离**：同一个 `InputBatch` 可无缝拼接 Prefill Chunk 与 Decode 请求（例如 A 的 64 个 Token 拼上 B 在位置 900 的 1 个 Decode Token，则 `query_start_loc=[0, 64, 65]`、`seq_lens=[64, 901]`）。当图尺寸大于真实 Token 数时，补齐位置的 `slot_mapping` 被填为 `PAD_SLOT_ID = -1`，使缓存写入算子直接跳过这些占位行。
- **滑窗前缀视图屏蔽（`gather_block_tables()`）**：每个 GPU program 负责一对 `(group, batch_row)`，通过 `idx_mapping` 读取持久块表并写入固定地址的批次前向视图 `input_block_tables`。对于具有滑窗保留长度 $$R$$（即 `sliding_window - 1 + extra_retained_tokens`）的缓存组，给定请求首 query 位置 $$p_{\mathrm{first}}$$（即 `num_computed_tokens[req_idx]`），内核将前 $$\lfloor \max(p_{\mathrm{first}} - R, 0) / B \rfloor$$ 个完整逻辑页掩码填充为 `0`（即 `null_block`）。该屏蔽保留绝对列号、仅作用于前向工作视图而不改动持久块表，防止注意力内核跨窗左边界读取已被调度器回收重用的物理块（`cp_size > 1` 时列不再对应连续 Token 区间，禁用该屏蔽）。padding 行及旧 batch 尾行同步清零，实请求仅覆写有效列区间。
- **通用槽位映射与压缩槽位分层（`compute_slot_mappings()`）**：通用内核直接读取未 gather 的持久块表，按 `query_start_loc` 切分各请求 Token 区间并产出线性槽位 $$s = \mathrm{table}[\text{req}, \lfloor p / B \rfloor] \cdot B + (p \bmod B)$$。在启用 DCP 切分（并行度 $$D$$、交错粒度 $$I$$）的组上，内核计算块内虚拟偏移 $$v = p \bmod (B \cdot D)$$，仅归属当前 rank（$$\lfloor v / I \rfloor \bmod D = \text{rank}$$）的 Token 按本地位置 $$p_{\text{local}} = \lfloor p / (B \cdot D) \rfloor \cdot B + \lfloor v / (I \cdot D) \rfloor \cdot I + (v \bmod I)$$ 写入物理槽位，非本 rank、禁写组与图填充行统一写 `PAD_SLOT_ID = -1`（注意与 `null_block = 0` 概念区分）。需要留意的是，**V2 `BlockTables` 本身不携带 `tokens_per_state` 参数**；压缩层槽位由具体注意力后端（如 MLA 索引器调用 `CompressedSlotMappingKernel`）二次折算：对整数压缩比 $$r$$ 与页宽 $$B_{\text{state}} = B / r$$，仅当 $$(p + 1) \bmod r = 0$$ 且基础槽非 `PAD_SLOT_ID` 时，按 $$s_{\text{comp}} = \lfloor p_{\text{local}} / r \rfloor$$ 查批次块表得到 $$b \cdot B_{\text{state}} + (s_{\text{comp}} \bmod B_{\text{state}})$$，其余位置填 `PAD_SLOT_ID`。
- **注意力后端（Attention Backend）的三阶段贯通**：启动期决定兼容的内核实现与缓存布局，步骤 8 通过各自的 `MetadataBuilder` 把通用 `CommonAttentionMetadata` 翻译为后端专属元数据，第三章前向时再驱动对应 GPU 内核（如 FlashMLA / FlashInfer）读取这些元数据和已绑定缓存张量完成注意力运算。

### 3. 实例追踪：Flash 的四组元数据、压缩寻址与 `DeepseekV41ModelState` {#worker-flash-model-state}

沿步骤 6–9 追踪请求 A 首步 `[0, 64)` 在 Flash 上的精确张量内容与模型特化准备：

- **步骤 6（`InputBatch` 内容）**：仅列出真实输入部分：

```text
input_batch.input_ids       = [t0, t1, ..., t63]
input_batch.positions       = [0, 1, ..., 63]
input_batch.query_start_loc = [0, 64]
input_batch.seq_lens        = [64]
input_batch.logits_indices  = [63]          # 指向本步最后一个输入位置
```

- **步骤 7（四组批次块表与写入槽位消费）**：承接步骤 2 同步入卡的持久块表，`gather_block_tables()` 将持久槽 `7` 收集至批次行 `0`（供后续注意力内核与压缩器读页），`compute_slot_mappings()` 按各组逻辑块跨度 $$B$$ 将 `[0, 64)` 编码为本步物理写入槽位（后续跨块推进如 `p=300` 在 `G2` 与 `G0` 的压缩寻址复算见[KV Cache 管理与核心算法篇第一章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#flash-four-groups)）：

```text
input_block_tables[0][0, :2] = [1, 2]             # G0（批行 0 ← 持久槽 7）→ 供 SWA 注意力读历史页
input_block_tables[1][0, :2] = [3, 4]             # G1（批行 0 ← 持久槽 7）
input_block_tables[2][0, :1] = [5]                # G2（批行 0 ← 持久槽 7）→ 供 FlashMLA / Indexer 读主 latent 与索引页
input_block_tables[3][0, :1] = [6]                # G3（批行 0 ← 持久槽 7）→ 供压缩器元数据构建器定位循环环块
slot_mappings[0, :64]        = [32, ..., 95]      # G0（B=32）：块 1 (32..63) 与块 2 (64..95)
slot_mappings[1, :64]        = [96, ..., 159]     # G1（B=32）：块 3 (96..127) 与块 4 (128..159)
slot_mappings[2, :64]        = [1280, ..., 1343]  # G2（B=256）：块 5 (5*256 + 0..63)，仍按原始位置编码
slot_mappings[3, :64]        = [-1, ..., -1]      # G3 禁用通用逐 Token 槽位映射，由压缩器依 input_block_tables[3] 自算环形槽位
```

- **步骤 8 与步骤 9（扩展点 B / C：`DeepseekV41ModelState` 的两项核心特化）**：
  Flash 在启动期经 `init_model_state()` 挂载 `DeepseekV41ModelState`（`vllm/models/deepseek_v41/nvidia/model_state.py`），在两个扩展点介入通用流程：
  1. **前缀有界重放保护（`prepare_attn()`）**：当长上下文请求命中长历史前缀并触发 SWA bounded replay（如[调度器与单步执行闭环篇第二章切片 C]({% link _drafts/vllm_v1_scheduler_kv_cache.md %}#slice-c-replay)中回退 128 Token 重算 `[8064, 8192)`），`DeepseekV41ModelState.prepare_attn()` 对 prefix-cacheable 缓存组（`G2`）将重放区对应的 `slot_mapping` 掩码为 `PAD_SLOT_ID`，避免重复覆写已共享的长历史页面；同时把记录的 `replay_start` 经 `ReplayAttnMetadata` 注入 `DeepseekSparseSWAMetadataBuilder`，产出含 `replay_start`、`prefill_left_visible`、`prefill_right_visible`、`decode_swa_indices`、`cache_slot_mapping` 等字段的 `DeepseekSparseSWAMetadata`（`vllm/v1/attention/backends/mla/sparse_swa.py`），在重建私有 SWA 与压缩器状态的同时限制 SWA 可见窗口。
  2. **跨块前驱 Token 回看（`prepare_inputs()`）**：Flash 的第 1、14 层 Engram 模块需要结合当前 Token 及其紧邻前驱构造 N-gram 哈希。当请求处于后续分块（如 `[64, 128)`）时，块首 Token 的前驱位于上一块中；`DeepseekV41ModelState.prepare_inputs()` 调用 `_gather_lookback_kernel` 从 `req_states.all_token_ids.gpu` 采集每个 Chunk 起点之前的历史 Token 填入持久缓冲 `lookback_token_ids`，并作为额外关键字参数并入 `model_inputs`。

> **与标准模型的对照**：标准 Llama 使用 `DefaultModelState`，仅有一组 `block_tables[0]` / `slot_mappings[0]`，不注入 `lookback_token_ids` 也不存在前缀重放槽位掩码，全部 32 层直接消费标准 FlashAttention/FlashInfer 元数据。

---

## 三、执行模式分发与 Flash 前向计算 {#worker-forward}

输入张量与各层注意力元数据就绪后，Runner 按步骤 5 选定的 `cg_mode` 启动模型计算，并将主干输出的隐藏状态暂存进 `ExecuteModelState` 等待采样阶段消费。

### 1. 调用流水线：图模式分发与 `ExecuteModelState` 暂存

放大 `GPUModelRunner.execute_model()` 后段（`vllm/v1/worker/gpu/model_runner.py:2060–2177`）：

```text
GPUModelRunner.execute_model()（续）
  │  [步骤 10] 按 batch_desc.cg_mode 分发前向计算
  ├─ 若 batch_desc.cg_mode == CUDAGraphMode.FULL：
  │    ├─ kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
  │    └─ model_output = cudagraph_manager.run_fullgraph(batch_desc)
  │         └─ 回放启动期捕获的整图（输入已原位写入静态缓冲），返回按真实 Token 切片后的静态输出
  └─ 否则（PIECEWISE 或 NONE）：
       └─ with set_forward_context(attn_metadata, vllm_config, slot_mappings_by_layer, ...):
            ├─ kv_connector.pre_forward(scheduler_output, input_batch)
            ├─ PIECEWISE：model_output = cudagraph_manager.run_pw_graph(self.model, model_inputs)
            │    └─ 进入编译/breakable graph 包装器，兼容算子段复用分段图回放，动态注意力按元数据执行
            └─ NONE：model_output = self.model(**model_inputs)
                 └─ 直接调用模型 forward()（其他编译优化按配置生效）
  │
  │  [步骤 11] 结束前向钩子并暂存状态供采样消费
  ├─ kv_connector.finish_forward()
  ├─ 末 PP rank 提取 hidden_states（及投机解码时的 aux_hidden_states）
  └─ 写入 self.execute_model_state = ExecuteModelState(input_batch, attn_metadata, slot_mappings_by_layer,
                                                       hidden_states, aux_hidden_states, ...)
     （末 PP rank 返回 None，交由后续 sample_tokens() 返回结果；非末 PP rank 返回中间张量发送给下级）
```

这里需区分两个正交概念：**Attention backend 决定注意力算子本身如何计算**（如 FlashMLA / FlashInfer），**CUDA Graph 决定兼容的计算算子序列如何被发射**（整图回放 `FULL` 消除 CPU 逐核发射开销，分段图 `PIECEWISE` 在动态注意力边界处切分并加速周边 GEMM/Norm/MoE）。即使命中 `FULL` 整图，步骤 1–9 的状态同步、输入填充与元数据准备仍由 CPU 与轻量准备内核完成。

### 2. 实例追踪：Flash 40 层主干与第 2 层前向调用链

需要说明执行模式与调用链的对应边界：若步骤 10 命中 `FULL` 整图，运行期 `run_fullgraph()` 直接在 GPU 回放启动期录制的算子图，不再重复穿过下方的 Python 函数栈；`PIECEWISE` 模式则在 `@eager_break_during_capture` 标注的 `_sparse_indexer_and_attn()` 边界处切分分段图回放与动态注意力。三者执行的底层逻辑计算一致，下面按 Python 侧真实函数调用链（`NONE` 模式直接执行、也是图捕获录制的原始路径）展开 Flash 主干前向：

```text
DeepseekV41ForCausalLM.forward(input_ids, positions, ..., lookback_token_ids=...)  # vllm/models/deepseek_v41/nvidia/vl_model.py:287
  └─ DeepseekV41LLMForCausalLM.forward(...)                                        # vllm/models/deepseek_v41/nvidia/model.py:1737
       └─ DeepseekV4Model.forward(...)                                             # vllm/models/deepseek_v41/nvidia/model.py:980
            ├─ embed_input_ids(input_ids)（首 PP rank，或多模态直接消费 inputs_embeds）
            ├─ [若启用 Engram] 基于 input_ids、positions、lookback_token_ids 计算扁平流 engram_hash 并预取嵌入
            ├─ _run_layers() → 依次执行 layers[0..39]: DeepseekV4DecoderLayer.forward() # model.py:487
            │    ├─ mHC 4 路残差混合输入（首层广播；常规层 mhc_shifted_post_pre；第 1/14 层先完成 mhc_post_tilelang 并注入 self.engram）
            │    ├─ self.attn(positions, x, None)                                  # 进入 DeepseekV4Attention.forward()
            │    ├─ mhc_shifted_post_pre() 混合残差并归一化送入前馈
            │    └─ self.ffn(x, input_ids, ...)                                    # 384 路由专家（top-6）+ 1 共享专家 MoE（保留 input_ids 供图像偏置）
            ├─ hc_collapse_triton(hidden_states, pre_mix)                          # 末 PP rank 合并 4 路 mHC 残差流
            └─ self.norm(hidden_states) → 返回形状 [num_tokens, 5120] 的最终隐藏状态
```

进一步放大 **第 2 层（ratio-2 KV 源层 + Indexer 源层）的 `DeepseekV4Attention.forward()`**（`vllm/models/deepseek_v41/attention.py:860–1058, 1547–1595`）。在请求 A 首步 `[0, 64)` 中，这一层同时读写 `G0`、`G2`、`G3` 三个缓存组的物理块；`_prepare_and_attn()` 分为两轮可重叠准备，再接 `@eager_break_during_capture` 标注的 `_sparse_indexer_and_attn()`：

```text
DeepseekV4Attention.forward(positions, hidden_states, ...)
  ├─ _run_parallel_input_projections()        # 融合 Q/KV GEMM + 压缩器 kv_score 投影 + Indexer 权重投影
  ├─ _split_qkv_and_norm()                    # 切分 Q/KV 与归一化
  ├─ _prepare_and_attn()
  │    ├─ [第一轮重叠] project_query_and_cache_kv() || DeepseekCompressor.forward(kv_score, positions)
  │    │    ├─ _wq_b_proj() → _fused_qnorm_rope_kv_insert()：准备 Query 并写 64 条 SWA → G0 块 1、2
  │    │    └─ compressor(kv_score, positions)：读写 G3 块 6 环形工作区，合并相邻 Token 产出 32 条主 latent
  │    ├─ [第二轮重叠，共享 latent 分叉，两路缓存写入互不等待]
  │    │    ├─ compressor.insert_cache(cache_latent, ...)：将 32 条主 latent 写入 G2 块 5 主缓存页
  │    │    └─ DeepseekV4Indexer.forward(..., latent, cache_latent=...)：
  │    │         ├─ _produce_k(cache_latent, ...)：依据共享 latent 将 32 条索引 K 写入 G2 块 5 索引页
  │    │         ├─ 短上下文快捷路径（max_seq_len // compress_ratio <= topk_tokens 且非 CUDA stream capture，
  │    │         │   单跑请求 A 首块 64 // 2 = 32 <= 512 命中此分支）：
  │    │         │   直接经 _fill_short_context_topk_indices 填充共享 topk_indices_buffer，返回空检索 Query
  │    │         └─ 一般路径（长历史或图捕获）：调 forward_q() 准备检索 Query
  │    └─ _sparse_indexer_and_attn()          # 等待两路缓存写入汇合后执行（@eager_break_during_capture）
  │         ├─ [若返回非空检索 Query] indexer.indexer_op(...)：选出 Top-512 历史候选写入 topk_indices_buffer
  │         └─ forward_mqa(...)               # 委派后端（如 SM100 FlashMLA / FlashInfer）读 SWA 窗口与候选主 latent
  └─ _o_proj(attn_out, positions)             # 输出投影返回本层注意力结果
```

各子模块之间的数据依赖与物理块归属关系如下（箭头 `COMP → INS` 与 `COMP → IDX` 表示两条分支共同依赖压缩器产出的 `latent`，索引 K 写入与主缓存写入可并列重叠，二者均在进入稀疏注意力读取前汇合完成）：

```mermaid
flowchart TD
    X["第 2 层归一化输入<br/>(请求 A 位置 0..63)"] --> P["_run_parallel_input_projections()<br/>_split_qkv_and_norm()"]
    P --> SWA["_fused_qnorm_rope_kv_insert()<br/>准备 Q 并写 64 条 SWA → G0 块 1/2"]
    P --> COMP["DeepseekCompressor.forward()<br/>读写循环环 G3 块 6 → 产 32 条 latent"]
    COMP -->|"共享 latent"| INS["compressor.insert_cache()<br/>写 32 条主 latent → G2 块 5 主页"]
    COMP -->|"共享 latent (并列重叠)"| IDX["DeepseekV4Indexer._produce_k()<br/>写 32 条索引 K → G2 块 5 索引页"]
    IDX -->|"短历史且非图捕获"| SHORT["_fill_short_context_topk_indices<br/>直接填候选，跳过 indexer_op"]
    P -->|"一般长历史或图捕获"| IQ["forward_q() 准备检索 Query"]
    IDX -->|"一般路径"| OP["indexer.indexer_op()<br/>打分选出 Top-512 候选"]
    IQ --> OP
    SHORT --> TOPK["共享 topk_indices_buffer"]
    OP --> TOPK
    SWA --> MQA["forward_mqa()<br/>按块表读 G0 滑窗与 G2 候选页"]
    INS --> MQA
    TOPK --> MQA
    MQA --> O["_o_proj()<br/>返回本层注意力输出"]
```

离开第 2 层后，后续消费者层（如第 3–7 层）在各自的 `DeepseekV4Attention.forward()` 与后端 `forward_mqa()` 中通过三个入口复用第 2 层产物：调用 `_compressed_kv_cache()` 从 `static_forward_context[compressed_cache_prefix]` 取得第 2 层绑定的主 latent 张量，从 `get_forward_context().attn_metadata` 按 `compressed_cache_prefix` 查找源层元数据，并直接读取模型各层共享的 `topk_indices_buffer` 复用当前 Indexer 源层写入的候选索引；同时每层独立写入并读取本层 SWA 缓存。全部 40 层依次推进并在主干末端合并 mHC 残差流与归一化，产出 `[64, 5120]` 的 `hidden_states`。

> **与标准模型的对照**：标准 Llama 的单层 `LlamaDecoderLayer.forward()` 仅执行标准 QKV 投影、RoPE、单次 GQA Attention（向唯一缓存组写入 K/V 并按因果掩码读取）和稠密 SwiGLU MLP；无 mHC 多路残差混合、无 Engram 查表、无源/消费层分离，也无压缩器与稀疏索引器。

---

## 四、词表投影、GPU 采样与异步回传 {#worker-sampling}

`execute_model()` 将隐藏状态留在 GPU 上的 `ExecuteModelState` 后即返回控制权；随后 EngineCore 带着可选的结构化输出语法掩码调用 `Worker.sample_tokens()` → `GPUModelRunner.sample_tokens()`，完成词表投影、GPU 采样、异步 D2H 复制以及 GPU 侧请求状态的原地推进。

### 1. 核心数据结构：`ExecuteModelState`、`SamplerOutput`、`ModelRunnerOutput` 与 `AsyncOutput`

```python
# vllm/v1/worker/gpu/model_runner.py:2510（精确 NamedTuple 签名，标注核心用途）
class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None        # [num_tokens, hidden_size]
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync_state: DPSyncState | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    num_spec_tokens_to_schedule: int
```

```python
# vllm/v1/worker/gpu/sample/output.py:16（V2 内部 SamplerOutput，区别于公共 outputs.py 精简版）
@dataclass
class SamplerOutput:
    sampled_token_ids: torch.Tensor           # [num_reqs, max_sampled] int64，原始采样结果
    logprobs_tensors: LogprobsTensors | None
    num_nans: torch.Tensor | None
    num_sampled: torch.Tensor                 # [num_reqs] int32，每个请求本步有效接纳的 Token 数
    num_rejected: torch.Tensor                # [num_reqs] int32，投机拒绝计数
```

```python
# vllm/v1/outputs.py:267（核心字段示意，跨进程发往 EngineCore / Scheduler）
@dataclass
class ModelRunnerOutput:
    req_ids: list[str]                        # 本步批次中的请求列表
    req_id_to_index: dict[str, int]
    sampled_token_ids: list[list[int]]        # 每个请求本步有效生成的 Token ID 列表（未完成 Prefill 为 []）
    logprobs: LogprobsLists | None = None
    prompt_logprobs_dict: dict[str, LogprobsTensors | None] = field(default_factory=dict)
    kv_connector_output: KVConnectorOutput | None = None
    cudagraph_stats: CUDAGraphStat | None = None
```

- **`AsyncOutput`（`vllm/v1/worker/gpu/async_utils.py:116`）**：衔接 GPU 侧 `SamplerOutput` 与 CPU 侧 `ModelRunnerOutput` 的非阻塞交接对象。构造时持有预建的 `ModelRunnerOutput` 壳子与 CUDA `copy_event`，在独立 GPU copy stream 上等待主计算流后发起 `sampled_token_ids`、`num_sampled`、`logprobs` 等小张量的非阻塞 D2H 复制并记录事件；消费方调用 `AsyncOutput.get_output()` 时等待该事件完成，再依据每个请求的 `num_sampled` 截取每行有效 Token 列表填回 `ModelRunnerOutput.sampled_token_ids`。与引擎侧对接时，`AsyncOutput` 经由 Executor 封装为异步 `future`（`UniProcExecutor` 在 `AsyncOutputFuture.result()` 中调用 `get_output()`，`MultiprocExecutor` 在 Worker 侧 `WorkerProc.enqueue_output()` 中先解包再经 RPC 返回），对应 `EngineCore.step_with_batch_queue()` 暂存在 `batch_queue` 中并延后调用 `future.result()` 结算给 `Scheduler.update_from_output()` 的批次结果（详见[调度器与单步执行闭环篇第三章]({% link _drafts/vllm_v1_scheduler_kv_cache.md %}#kv-async-scheduling)）。

### 2. 调用流水线：`GPUModelRunner.sample_tokens()` 与 `Sampler`

放大 `GPUModelRunner.sample_tokens()`（`vllm/v1/worker/gpu/model_runner.py:1667–1782, 2181–2382`）与 V2 `Sampler`（`vllm/v1/worker/gpu/sample/sampler.py:134–359`）：

```text
GPUModelRunner.sample_tokens(grammar_output)                  # vllm/v1/worker/gpu/model_runner.py:2181
  ├─ 取出并清空 self.execute_model_state（非末 PP rank 仅接收广播并同步本地计数后提前返回）
  │
  │  [步骤 12] 尾位置切片与词表投影（sample()）
  ├─ sample_hidden_states = hidden_states[input_batch.logits_indices]  # 常规请求各取自身末位置行
  ├─ logits = self.model.compute_logits(sample_hidden_states)
  │    └─ Flash 调用 logits_processor(lm_head, sample_hidden_states) → [num_logits, vocab_size]（TP 下汇集词表）
  ├─ [若存在 grammar_output] structured_outputs_worker.apply_grammar_bitmask(logits, ...) 原地屏蔽非法 Token
  │
  │  [步骤 13] GPU 采样与未完成 Prefill 有效数掩码
  ├─ sampler_output = self.sampler(logits, input_batch)       # 投机路径走 self.rejection_sampler(...)
  │    └─ Sampler.__call__()                                  # vllm/v1/worker/gpu/sample/sampler.py:134
  │         ├─ Sampler.sample()                               # 生成原始候选与处理后 logits
  │         │    ├─ apply_sampling_params()                   # 惩罚、思考预算、温度缩放、min_p 等
  │         │    └─ 贪心（temperature=0）直接 argmax；随机采样进入 _sample_random()
  │         │         └─ 融合采样内核，或通用路径 apply_top_k_top_p() → gumbel_sample()（Triton _gumbel_sample_kernel）
  │         ├─ [可选] compute_topk_scores() 计算 logprobs_tensors
  │         ├─ get_num_sampled_and_rejected()                 # vllm/v1/worker/gpu/input_batch.py:517
  │         │    └─ 若请求满足 seq_len < prefill_len（Chunked Prefill 未完成），将 num_sampled 与 num_rejected 均置 0
  │         └─ 组装返回 SamplerOutput
  │
  │  [步骤 14] 可选 Prompt logprobs 与非阻塞异步回传启动
  ├─ [若请求启用 prompt_logprobs] compute_prompt_logprobs() 单独计算已知 Prompt Token 的对数概率
  ├─ 组装 ModelRunnerOutput 壳子 → 创建 AsyncOutput（先于后处理在 copy stream 启动 D2H 拷贝）
  │
  │  [步骤 15] KV Connector 后置提交与 GPU 原地状态更新
  ├─ kv_connector.post_forward()                              # 启动挂起异步加载、wait_for_save() 并收集 KVConnectorOutput
  ├─ postprocess_sampled(idx_mapping, sampled_token_ids, num_sampled, num_rejected, query_start_loc)
  │    ├─ post_update()：在 GPU 原地推进 req_states.num_computed_tokens、写入 last_sampled_tokens、
  │    │                 追加 all_token_ids 与更新 total_len
  │    └─ model_state.postprocess_state(...)
  └─ 返回 AsyncOutput（供 EngineCore 经 get_output() 取得 ModelRunnerOutput 后喂给 Scheduler.update_from_output()）
```

这条采样管线中有三项直接决定吞吐与正确性的 V2 工程设计：

- **统一批量投影 + 采样器内有效数掩码**：在普通无投机路径下，未完成 Prefill 的 Chunk 请求仍随同批 Decode 请求一起走 `logits_indices` 切片、词表投影和采样，避免为了跳过少数未完成请求而拆散批量内核；真正的有效接纳控制发生在 `Sampler.__call__()` 内部的 `get_num_sampled_and_rejected()` 中——只要 `seq_len < prefill_len`，即将该请求对应的 `num_sampled` 置 0，随后 `AsyncOutput.get_output()` 按 `num_sampled` 将其返回列表截断为空 `[]`，丢弃无用候选。
- **Gumbel-max 无显式 Softmax 采样**：通用 GPU 随机采样使用与 softmax 抽样数学等价的 **Gumbel-max** 技巧（`gumbel_sample()` 在 Triton 内核中直接向过滤后的 logits 加入基于请求种子与位置生成的 Gumbel 噪声再取 `argmax`），省去大词表上的显式概率归一化与多项式抽样开销。
- **异步 D2H 与 GPU 原地状态闭环**：`AsyncOutput` 先在 copy stream 启动小体积结果拷贝，主计算流紧接着在 `postprocess_sampled()` 中把新采样的 Token ID 写进 `RequestState.last_sampled_tokens` 与 `all_token_ids`。因此在异步调度下，下一步 Decode 到达时无需等待本步 Token 经 CPU 绕回，直接从 GPU 槽位取出 `last_sampled_tokens` 即可衔接前向。

<details markdown="1">
<summary>采样数学原理与参数过滤顺序补充</summary>

设抽取出的隐藏状态为 $$H \in \mathbb{R}^{1 \times d}$$，词表投影层 LM Head 权重为 $$W \in \mathbb{R}^{V \times d}$$（Flash 中 $$d=5120, V=129280$$），词表分数为 $$L = H W^{\mathsf T} \in \mathbb{R}^{1 \times V}$$。在温度 $$T > 0$$ 下，第 $$j$$ 个候选 Token 对应的概率分布为

$$
p_j = \frac{\exp(L_j / T)}{\sum_{k=0}^{V-1} \exp(L_k / T)}.
$$

`Sampler` 对 `logits` 按顺序施加规则：
1. **语法掩码与惩罚**：结构化输出将非法候选分数设为 $$-\infty$$，重复惩罚按历史 Token 缩放对应分数；
2. **温度与概率裁剪**：`temperature=0` 直接取最大分数（贪心）；随机采样按 $$T$$ 缩放分数，再经 `min_p`、`top_k`（仅保留最高的 $$K$$ 个候选）与 `top_p`（保留累计概率达到阈值的头部集合，与 `top_k` 共存时在其后继续筛选）屏蔽尾部候选为 $$-\infty$$；
3. **Gumbel-max 等价抽样**：对保留集合施加独立标准 Gumbel 噪声 $$g_j$$ 后取 $$\arg\max_j (L_j / T + g_j)$$，其选中概率与上述 softmax 分布严格一致。

</details>

### 3. 实例追踪：请求 A 从首块到首个生成 Token 的四步闭环

把请求 A（Prompt 长 512，按 64 分块）的四个代表性步骤串起来，完整对照 `InputBatch`、KV 写入、采样输出与下一步衔接：

| 执行阶段 | `input_ids` 与 `positions` | `logits_indices` 与 `num_sampled` | GPU 留存状态 | `ModelRunnerOutput.sampled_token_ids` |
| --- | --- | --- | --- | --- |
| 首步 Chunk 1 | `t0..t63`，位置 `0..63` | `[63]`；因 `64 < 512` 置 `num_sampled=0` | 建立 `[0, 64)` 的 `G0`/`G1`/`G2` 页面与 `G3` 工作环 | `[[]]`（不接纳生成输出） |
| 中间 Chunk 2–7 | `t64..t447`，位置 `64..447`（附 `lookback_token_ids` 供 Engram） | 各自块尾下标；`num_sampled=0` | 上下文持续写入各组物理块 | `[[]]` |
| 末步 Chunk 8 | `t448..t511`，位置 `448..511` | `[63]`；`seq_len == prefill_len == 512`，`num_sampled=1` | Prompt 全部 512 位置缓存就绪；`last_sampled_tokens[7] = y0` | `[[y0]]` |
| 首次 Decode | GPU 直接读取 `y0`，位置 `512` | `[0]`；`num_sampled=1` | 沿[调度篇切片 B]({% link _drafts/vllm_v1_scheduler_kv_cache.md %}#slice-b-decode)新增 `G2` 第 3 块、回收 `G0`/`G1` 旧块，写入位置 `512` 缓存并更新 `last_sampled_tokens[7] = y1` | `[[y1]]` |

可见，**采样的结果是下一个 Token 的整数 ID，该 Token 对应的各层 KV 记录在下一步把它作为输入送进模型前向时才生成**。当 `AsyncOutput.get_output()` 将 `sampled_token_ids` 交回 `Scheduler.update_from_output()`，整个单步执行与调度形成闭环。

> **与标准模型的对照**：第四章的词表投影、GPU 采样、`get_num_sampled_and_rejected()` 过滤、`AsyncOutput` 异步复制与 `postprocess_sampled()` 完全属于 V2 Runner 通用机制，Flash 与标准 Llama 共享同一条实现路径（仅在开启 DSpark 投机解码时切换到 `rejection_sampler` 与 `DSparkSpeculator` 路径）。

---

## 五、架构设计总结与源码导航

回看整个单步执行主线，V2 `GPUModelRunner` 通过四类清晰扩展点把高度异构的模型计算（如 Flash 的 40 层混合压缩、mHC、Engram、SWA bounded replay）装进统一的 GPU 批处理框架中：

| 执行期模型差异类型 | 对应的 V2 Runner 扩展点 | Runner 通用层看到的抽象 | DeepSeek-V4.1-Flash-1017 实例 |
| --- | --- | --- | --- |
| 模型专属请求元信息与前向额外输入 | `ModelState`（`add_request` / `prepare_inputs` / `preprocess_state` / `postprocess_state`） | `**model_state.prepare_inputs()` 自动并入 `model_inputs` | `DeepseekV41ModelState` 记录 `replay_start`，调用 `_gather_lookback_kernel` 产出 `lookback_token_ids` 供 Engram 使用 |
| 前缀重放保护与异构注意力元数据 | `ModelState.prepare_attn()` + `AttentionBackend.MetadataBuilder` | 统一的 `CommonAttentionMetadata` → `dict[layer_name, AttentionMetadata]` | 重放区对 `G2` 掩码 `PAD_SLOT_ID` 保护共享历史，经 `ReplayAttnMetadata` 构建 `DeepseekSparseSWAMetadata` |
| 层间计算拓扑、压缩/索引流水与混合专家 | `nn.Module` 模块树与 `forward()` 协议 | `self.model(**model_inputs)` → `hidden_states` | 40 层 mHC 4 路残差、Engram、第 2/8/14/20 源层压缩器与索引器、36 层跨层复用、384 专家 MoE |
| 执行发射加速与外部 KV 流水重叠 | `ModelCudaGraphManager` + `ActiveKVConnector` | `BatchExecutionDescriptor`（`FULL`/`PIECEWISE`/`NONE`）与 `pre_forward`/`post_forward` 钩子 | 依据后端图支持与批次形状自动匹配整图/分段图；通过 `forward_context` 驱动逐层异步加载与保存 |

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| Worker 入口与 PP 中间张量收发 | `vllm/v1/worker/gpu_worker.py::Worker.{execute_model,sample_tokens}()` |
| V2 ModelRunner 单步主线与采样 | `vllm/v1/worker/gpu/model_runner.py::GPUModelRunner.{execute_model,prepare_inputs,prepare_attn,sample_tokens,sample,postprocess_sampled}()`；`ExecuteModelState` |
| 持久槽位、批次缓冲与块表 | `vllm/v1/worker/gpu/states.py::RequestState`；`vllm/v1/worker/gpu/input_batch.py::{InputBuffers,InputBatch,get_num_sampled_and_rejected}`；`vllm/v1/worker/gpu/block_table.py::BlockTables`；`vllm/v1/worker/gpu/buffer_utils.py::{StagedWriteTensor,FusedStagedWriter}`；`vllm/v1/worker/utils.py::{KVBlockZeroer,copy_kv_cache_blocks_inplace}` |
| CUDA Graph 派发与 DP 同步 | `vllm/v1/worker/gpu/cudagraph_utils.py::{BatchExecutionDescriptor,CudaGraphManager,ModelCudaGraphManager}`；`vllm/v1/worker/gpu/dp_utils.py::dispatch_cg_and_sync_dp()` |
| 注意力元数据与默认 ModelState | `vllm/v1/attention/backend.py::CommonAttentionMetadata`；`vllm/v1/worker/gpu/attn_utils.py::{build_attn_metadata,build_slot_mappings_by_layer}()`；`vllm/v1/worker/gpu/model_states/default.py` |
| Flash 专属状态与前向计算 | `vllm/models/deepseek_v41/nvidia/{vl_model,model,model_state}.py`；`vllm/models/deepseek_v41/{attention,compressor}.py`；`vllm/v1/attention/backends/mla/sparse_swa.py::DeepseekSparseSWAMetadata` |
| 词表投影、GPU 采样与异步回传 | `vllm/model_executor/layers/logits_processor.py`；`vllm/v1/worker/gpu/sample/{sampler,output,gumbel}.py`；`vllm/v1/worker/gpu/async_utils.py::AsyncOutput`；`vllm/v1/outputs.py::ModelRunnerOutput` |

<details markdown="1">
<summary>初次跟读 V2 Runner 源码的三项切入任务</summary>

1. 沿 `GPUModelRunner.execute_model()` 追踪请求 A 的 `SchedulerOutput`，定位 `add_requests()` 的槽位分配、`idx_mapping` 构建以及 `BlockTables.apply_staged_writes()` 的批量提交。
2. 从 `block_tables[2]`（块号 5）追到 `build_slot_mappings_by_layer()` 与 `DeepseekV41ModelState.prepare_attn()`，核对重放区 `PAD_SLOT_ID` 掩码以及第 2 层 `DeepseekV4Attention.forward()` 中压缩记录偏移的消费位置。
3. 对照请求 A 首步 Chunk 与末步 Chunk，沿 `sample()` → `Sampler.__call__()` → `get_num_sampled_and_rejected()` → `AsyncOutput.get_output()` 追踪 `logits_indices`、`num_sampled` 置零以及 `postprocess_sampled()` 更新 `last_sampled_tokens` 的完整路径。

</details>

### 系列前后衔接

- [启动与模型抽象]({% link _drafts/vllm_v1_startup.md %})：本文依赖的静态执行资产（模块树、`G0`–`G3` 物理布局、51 份已绑定张量、已捕获 CUDA Graph 与 `DeepseekV41ModelState`）的规划与构建过程。
- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %})：控制面逻辑块表寻址、`BlockPool`、前缀哈希、CoW 触发与 DCP 虚拟块对齐算法，与本文数据面块清零、CoW 拷贝和槽位映射构成完整闭环。
- [调度器与单步执行闭环]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})：本文消费的 `SchedulerOutput` 的单步编排过程，以及 `ModelRunnerOutput` 返回后调度侧的进度清算、抢占与释放。
- [外部 KV 传输、PD 分离与分层卸载]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})：承接本文 `ActiveKVConnector` 的 `pre_forward` / `post_forward` 钩子，展开 NIXL 与 OffloadingConnector 等外部搬运机制。
- [请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})：将 Frontend、EngineCore、Scheduler 与本文的 GPU 执行闭环串联为一次完整的端到端流式生成。
