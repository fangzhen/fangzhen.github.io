---
layout: post
title: "vLLM V1 架构与实现：调度器与单步执行闭环（以 DeepSeek-V4.1 Flash 为例）"
tags: llm vllm architecture distributed-systems deepseek scheduling
date: 2026-10-30
update: 2026-11-23
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm
huggingface repo for deepseek v4.1 flash: ~/develop/upstream/DeepSeek-V4.1-Flash-1017
-->

## 调度器与单步执行闭环的整体视角

[启动与模型抽象篇]({% link _drafts/vllm_v1_startup.md %}#startup-state-layer)完成了模型加载、显存张量绑定与静态分组规划；[KV Cache 管理与核心算法篇]({% link _drafts/vllm_v1_kv_cache_internals.md %})承接静态规划产物，建立了共享 `BlockPool`、多组协调器、各组专用 Manager 与逻辑块表寻址，并向上暴露请求级 `KVCacheManager` 窄接口。

本文承接这一控制面边界，聚焦 EngineCore 中 `Scheduler` / `AsyncScheduler` 的核心职责：**维护请求调度状态机与进度账本，在每步受双执行预算与 KV 容量双重约束下编排混合批次（Chunked Prefill + Decode），打包 `SchedulerOutput` 驱动 GPU 前向，并在 `ModelRunnerOutput` 返回后完成进度清算、抢占恢复、异步在途保护与资源释放**。

```mermaid
flowchart LR
    Req["EngineCore.add_request()<br/>请求进入 WAITING 队列"] --> Sched["Scheduler.schedule()<br/>预算扣减 + 窄接口查/借块 + SWA 重放决策"]
    Sched <-->|"请求级窄接口<br/>get_computed_blocks / allocate_slots / free"| KVMgr["KVCacheManager<br/>(内部算法见 KV Cache 篇)"]
    Sched --> Out["SchedulerOutput<br/>Token 推进量与块号增量下发 Worker"]
    Out --> Exec["Executor → Worker / ModelRunner<br/>GPU 前向与采样 (见 Worker 篇)"]
    Exec --> Update["Scheduler.update_from_output()<br/>清算输出与占位、回滚草稿、释放完成请求"]
```

### 1. 端到端单步调度主线

`EngineCore.__init__()` 据启动期规划实例化 `Scheduler` 与 `KVCacheManager`（实例化调用链与四层缓存对象详见[KV Cache 管理与核心算法篇第一章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-runtime-objects)）。进入服务态后，每次 `EngineCore.step()` 沿如下闭环推进：

```text
EngineCore.add_request() → Scheduler.add_request()           # 新请求进入 WAITING 队列
EngineCore.step() / step_with_batch_queue()                  # vllm/v1/engine/core.py
  ├─ Scheduler.schedule()                                    # vllm/v1/core/sched/scheduler.py
  │    ├─ RUNNING 队列：算推进缺口 → KVCacheManager.allocate_slots()（容量不足则触发抢占）
  │    ├─ WAITING 队列：get_computed_blocks() [+ Connector 外部查询] → SWA 重放决策 → allocate_slots()
  │    ├─ 构建 SchedulerOutput（NewRequestData / CachedRequestData / block_ids / connector_meta）
  │    └─ _update_after_schedule()                           # 提前推进 num_computed_tokens 与在途计数
  ├─ future = model_executor.execute_model(scheduler_output, non_block=True) # 非阻塞提交 GPU 前向（见 Worker 篇）
  ├─ grammar_output = scheduler.get_grammar_bitmask(scheduler_output)        # 与 GPU 前向并行准备结构化输出掩码
  ├─ model_output = future.result()                                          # 取回前向结果（生成模型常规路径为 None）
  ├─ [若 model_output is None] model_output = model_executor.sample_tokens(grammar_output) # 词表投影与采样
  └─ Scheduler.update_from_output(scheduler_output, model_output)            # 清算输出与占位、回滚拒绝草稿、释放完成请求
       └─ _free_request() → _free_blocks() → KVCacheManager.free() / pop_blocks_for_free()
```

### 2. 源码基线、Flash 前置资产与贯穿场景

本文沿用全系列同一代码基线与 SM100 固定场景（vLLM 提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)，**DeepSeek-V4.1-Flash-1017** 40 层主干，无投机解码、`PP=PCP=DCP=1`，开启混合缓存管理、前缀缓存与 SWA bounded replay，SM100 FlashMLA MXFP8 packed 路径）。

进入单步调度时，`KVCacheManager` 已将 Flash 的 51 份层缓存封装为 `G0`–`G3` 四个逻辑组（四组物理布局与查块表公式见[启动篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-flash-four-groups)与[KV Cache 篇第一章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#flash-four-groups)）：

| 组简称 | 逻辑块跨度与策略类型 | 对调度决策的直接影响 |
| --- | --- | --- |
| `G0` / `G1` | 32 Token（`SlidingWindowManager`，滑窗 128，`prefix_cacheable=False`，`prefix_replay_tokens=128`） | 随已落盘进度安全回收滑窗外旧块；前缀命中时驱动 SWA bounded replay |
| `G2` | 256 Token（`FullAttentionManager`，4 份主 latent + 4 份索引 K） | 承担长历史前缀复用，随序列单调增长 |
| `G3` | 8 工作行/请求（`CircularBufferManager`，请求私有） | 每条活跃请求恒定占用 1 个物理块，不参与前缀缓存 |

后文以两条请求贯穿全篇：
- **贯穿请求 A**：512 个 Prompt Token、无前缀命中；首步调度 Chunk `[0, 64)`，随后追踪进入 Decode 跨块 `512 → 513` 时的调度决策与块号变化；
- **长历史前缀请求**：命中 `8192` Token 历史前缀，演示调度器如何协同 `KVCacheManager` 触发 SWA bounded replay。

---

## 一、调度器状态模型与 KV Cache 交互边界 {#sched-state-model}

vLLM V1 调度器采用“**原始 Token 统一记账 + `KVCacheManager` 窄接口守门**”的设计：调度主循环只追踪请求状态、Token 进度与本步执行预算，将物理块所有权与异构组策略全部下沉给缓存管理器。

### 1. 调度队列状态机与 `Request` 进度账本

调度器维护 `waiting`（等待准入或恢复的请求队列）与 `running`（当前已持有 KV 块槽位的在途请求队列）两个核心集合。一条 `Request` 在调度器中的状态流转如下：

```mermaid
flowchart TD
    Start(["add_request()"]) --> W["WAITING"]
    W -->|"allocate_slots() 成功"| R["RUNNING"]
    W -->|"发起异步外部 KV 加载"| RKV["WAITING_FOR_REMOTE_KVS"]
    RKV -->|"finished_recving 就绪<br/>登记缓存并按需标记 replay"| W
    R -->|"容量不足抢占<br/>释放块插回队首"| P["PREEMPTED"]
    P -->|"重新准入<br/>(前缀复用/重算)"| R
    P -->|"恢复时触发异步加载"| RKV
    R -->|"check_stop() 命中停止条件"| F(["FINISHED"])
    W -->|"abort_requests()"| F
```

调度主循环围绕 `Request`（`vllm/v1/request.py`）的六组进度字段做精确加减：

| 字段 | 类型与含义 |
| --- | --- |
| `status` | 生命周期状态（`WAITING`、`RUNNING`、`PREEMPTED`、`WAITING_FOR_REMOTE_KVS`、各类终态） |
| `_all_token_ids` / `_output_token_ids` / `spec_token_ids` | 完整序列（Prompt + 已接纳输出）、已生成输出、待验证草稿；属性 `num_tokens_with_spec = len(_all_token_ids) + len(spec_token_ids)` |
| `num_computed_tokens` | 已安排计算的乐观进度边界（`schedule()` 末尾即提前递增，异步模式下可超前于 GPU 实际完成边界） |
| `num_output_placeholders` | 异步调度中已排期、真实输出尚未回传 CPU 的占位 Token 数 |
| `num_in_flight_tokens` | CPU 已提交、GPU 尚未完成执行的在途 Token 数，用于约束滑窗安全回收与延迟释放 |
| `replay_start` | 触发 SWA bounded replay 时记录的重放起点位置，通过 `NewRequestData` 下发至 Worker |

### 2. 两本单步执行预算与 `SchedulerOutput` 契约

每个调度步开始时，调度器重置两本互相独立但协同约束的执行预算：

| 预算变量 | 初始容量 | 限制目标与扣减规则 |
| --- | --- | --- |
| `token_budget` | `max_num_scheduled_tokens`（默认同 `max_num_batched_tokens`） | 限制本步实际调度的计算 Token 总量；每入选一个请求扣减 `num_new_tokens` |
| `input_budget` | `max_num_batched_tokens` | 限制 ModelRunner 输入缓冲区容纳的槽位总数；每入选一个请求扣减 `num_new_tokens + draft_slots`（无投机时 `draft_slots=0`） |

执行预算每步重置，约束单步 GPU 计算与输入缓冲区容量；KV 缓存容量跨步持续，由 `KVCacheManager` 统一裁决。

调度步结束时，调度器将本步决策封装为不可变的 `SchedulerOutput`（`vllm/v1/core/sched/output.py`）发往 Executor 与 Worker：

```python
# vllm/v1/core/sched/output.py（核心字段示意，省略多模态/编码器/LoRA 等可选字段）
@dataclass
class NewRequestData:
    req_id: str
    prompt_token_ids: list[int] | None
    prefill_token_ids: list[int] | None
    sampling_params: SamplingParams | None
    block_ids: tuple[list[int], ...]             # 按缓存组排列的完整初始物理块号
    num_computed_tokens: int
    replay_start: int = 0                        # 前缀有界重放起点（无重放时为 0）

@dataclass
class CachedRequestData:
    req_ids: list[str]
    resumed_req_ids: set[str]                    # 抢占/恢复请求集合（替换而非追加块表）
    new_token_ids: list[list[int]]               # PP 模式下跨阶段补充的新 Token
    new_block_ids: list[tuple[list[int], ...] | None]  # 本步新增的增量物理块号
    num_computed_tokens: list[int]
    num_output_tokens: list[int]

@dataclass
class SchedulerOutput:
    scheduled_new_reqs: list[NewRequestData]     # 本步首次进入 Worker 的请求
    scheduled_cached_reqs: CachedRequestData     # Worker 已保留状态的续跑/恢复请求
    num_scheduled_tokens: dict[str, int]         # 每个入选请求本步计算的原始 Token 数
    total_num_scheduled_tokens: int
    finished_req_ids: set[str]                   # 通知 Worker 释放请求槽位
    preempted_req_ids: set[str] | None = None
    new_block_ids_to_zero: list[int] | None = None
    kv_cache_block_copies: ...                   # CoW 物理块拷贝指令（如存在）
    kv_connector_metadata: KVConnectorMetadata | None = None
    has_sync_kv_loads: bool = False
```

### 3. 调度器与 `KVCacheManager` 的接口咬合边界

调度器不直接访问 `BlockPool`、哈希表或各组专用 Manager，而是通过五个核心调用动词与 `KVCacheManager` 交互：

| 交互动词 | 调度器调用时机 | 调度器传入信息 | 调度器消费的结果与控制动作 | 底层算法详情 |
| --- | --- | --- | --- | --- |
| `new_step_starts()` | `schedule()` 开头 | 无 | 重置单步缓存追踪态（如 Mamba 同一步新缓存防护集合） | [KV Cache 篇第四章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-hma) |
| `get_computed_blocks(req)` | `WAITING` / 恢复请求首次查前缀 | `Request`（含增量块哈希） | 获得可复用本地前缀块列表、命中 Token 数与 `shared_prefix_boundary`；据此叠加外部 Connector 查询与 SWA 重放决策 | [KV Cache 篇第三、四章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-apc-cow) |
| `allocate_slots(req, ...)` | `RUNNING` 推进与 `WAITING` 准入守门 | `num_new_tokens`、本地命中块、外部命中长度、Lookahead 与 `reserved_blocks` | 返回本步新增 `KVCacheBlocks` 用于打包 `SchedulerOutput`；返回 `None` 时 `RUNNING` 触发抢占、`WAITING` 停止本轮准入 | [KV Cache 篇第一、二章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-runtime-objects) |
| `take_new_block_ids()` / `take_kv_cache_block_copies()` / `take_events()` | `schedule()` 打包阶段与事件发布 | 无 | 写入 `SchedulerOutput.new_block_ids_to_zero`、`kv_cache_block_copies` 及对外 `KVEventBatch` | [KV Cache 篇第二、三章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-block-pool) |
| `free(req)` / `pop_blocks_for_free(req)` | `update_from_output()` 请求完成或抢占 | `Request` | 同步安全时立即归还块；异步 Consumer 存在未结步序栅栏时先剥离块表并排入延迟释放队列 | [KV Cache 篇第二章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-block-pool) |

---

## 二、单步调度闭环（`schedule()` 与 `update_from_output()`）

每次 `EngineCore.step()` 触发一轮完整的“**调度（`schedule()`）→ Worker 执行与采样 → 清算与回收（`update_from_output()`）**”。本章按编号拆解两条核心调度流水线，随后以 DeepSeek-V4.1 Flash 的三个典型切片观察调度决策与块号契约如何落地。

### 1. `Scheduler.schedule()` 主循环调用流水线

一次 `Scheduler.schedule()`（`vllm/v1/core/sched/scheduler.py:699–1784`）遵循“**先推进 `RUNNING`、再准入 `WAITING`、每次入选都经过 `allocate_slots()` 守门、最后打包 `SchedulerOutput` 并提前推进账面进度**”的严格顺序：

```text
Scheduler.schedule()                                         # vllm/v1/core/sched/scheduler.py:699–1784
  │  [步骤 1] 初始化本步预算与缓存步态
  ├─ 初始化 token_budget / input_budget / encoder_budget
  ├─ kv_cache_manager.new_step_starts()
  │
  │  [步骤 2] 推进 RUNNING 队列（在途请求优先）
  ├─ 遍历 self.running：检查可执行前提（PP 间隔、编码器就绪、Prefill 限制）
  ├─ 算推进缺口：num_new_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens
  │    └─ 按 token_budget、input_budget - draft_slots、max_model_len 与 chunk 阈值截断
  ├─ new_blocks = kv_cache_manager.allocate_slots(req, num_new_tokens, num_lookahead_tokens=...)
  │    │  （内部 A–E 五步编排：安全回收旧块 → 汇总需求与水位检查 → 两阶段锁复用+借新块 → 登记哈希，详见 KV Cache 篇第一章）
  │    ├─ 成功：加入本步批次，扣减 token_budget 与 input_budget
  │    └─ 失败（返回 None）：触发抢占循环 → _preempt_request() 回收最低优先级/队尾受害者后重试
  │
  │  [步骤 3] 准入 WAITING 队列（若本步未发生抢占且有剩余预算）
  ├─ 遍历 self.waiting：先经 _handle_blocked_waiting_request() 处理远程 KV 等待态请求
  ├─ 对 num_computed_tokens == 0 的请求查询前缀缓存
  │    ├─ _get_local_prefix_cache_hit() → KVCacheManager.get_computed_blocks(req)
  │    ├─ [若启用 KV Connector] connector.get_num_new_matched_tokens() 查询额外外部历史
  │    └─ [若开启 SWA bounded replay 且窗口未由外部恢复]
  │         └─ _mark_prefix_replay()：设置 req.replay_start = hit - min(window, hit)，回退计算起点
  ├─ 按重放区间 + 未命中后缀与剩余预算截断得到 num_new_tokens
  ├─ new_blocks = kv_cache_manager.allocate_slots(req, num_new_tokens, new_computed_blocks=..., ...)
  │    ├─ 成功：转入 RUNNING（或异步外部加载进入 WAITING_FOR_REMOTE_KVS），扣减预算
  │    └─ 失败：停止本轮 WAITING 准入
  │
  │  [步骤 4] 打包输出与推进调度账面
  ├─ 收集 kv_cache_manager.take_new_block_ids() 与 take_kv_cache_block_copies()
  ├─ 构造 NewRequestData / CachedRequestData 与 SchedulerOutput
  ├─ [若启用 KV Connector] _build_kv_connector_meta() 填充 kv_connector_metadata
  └─ _update_after_schedule()                                # 提前递增 num_computed_tokens 与 num_in_flight_tokens
```

步骤 2 与步骤 3 之间存在清晰的反抖动护栏：只要步骤 2 在推进 `RUNNING` 请求期间发生过抢占，步骤 3 立即跳过 `WAITING` 准入，避免刚抢占腾出的显存马上被新请求占满。

### 2. `Scheduler.update_from_output()` 进度清算与释放流水线

Worker 执行前向并完成采样后，EngineCore 将 `ModelRunnerOutput` 交回 `Scheduler.update_from_output()` 完成状态清算与资源释放：

```mermaid
sequenceDiagram
    participant EC as "EngineCore"
    participant S as "Scheduler"
    participant K as "KVCacheManager"
    participant W as "Worker / ModelRunner"

    EC->>S: "schedule()"
    S->>K: "get_computed_blocks() / allocate_slots()"
    K-->>S: "各组新增 block_id 更新"
    S-->>EC: "SchedulerOutput"
    EC->>W: "execute_model(SchedulerOutput)"
    opt "本步需要采样"
        EC->>W: "sample_tokens(grammar_output)"
    end
    W-->>EC: "ModelRunnerOutput (+ KVConnectorOutput)"
    EC->>S: "update_from_output()"
    S->>K: "请求完成且栅栏安全时调用 free()"
```

对应的核心源码调用链如下：

```text
Scheduler.update_from_output(scheduler_output, model_runner_output) # vllm/v1/core/sched/scheduler.py:2260–2665
  ├─ [步骤 1] 推进安全释放栅栏并排空延迟操作
  │    └─ 推进 processed_step_seq → _drain_deferred_frees() / _drain_deferred_loads()
  ├─ [步骤 2] 处理传输异常、在途计数与草稿回滚
  │    ├─ 若存在 failed_recving / invalid_block_ids，按 kv_load_failure_policy 报错或回退重算
  │    ├─ 结算本步完成的 num_in_flight_tokens 与被抢占请求的 stale 输出
  │    └─ 若启用投机解码且存在被拒绝草稿，回退 num_computed_tokens 与对应输出占位
  ├─ [步骤 3] 接纳输出 Token 与停止条件判定
  │    └─ _update_request_with_output()
  │         ├─ request.append_output_token_ids(...)          # 追加有效输出并增量更新块哈希
  │         ├─ check_stop()                                  # 校验 EOS、停止 Token 与 max_tokens
  │         └─ 清算对应的 num_output_placeholders
  ├─ [步骤 4] 结束请求资源释放
  │    └─ _handle_stopped_request() → _free_request()        # 仅当请求进入终态且无未结在途工作时释放
  │         ├─ [若启用 KV Connector] _connector_finished() → request_finished() / request_finished_all_groups()
  │         └─ 若 Connector 未要求延迟保留：_free_blocks() → _free_request_blocks()
  │              ├─ 安全栅栏已满足：KVCacheManager.free(req)
  │              └─ 异步 Consumer 尚有前序步未完：KVCacheManager.pop_blocks_for_free(req) 入延迟队列
  └─ [步骤 5] 处理 KV 传输完成通知
       └─ _update_from_kv_xfer_finished() → connector.update_connector_output(kv_connector_output)
            ├─ finished_recving：标记就绪，待下步 _update_waiting_for_remote_kv() 恢复调度
            └─ finished_sending：解除 Connector 源块锁定并释放物理块
```

### 3. 实例追踪：请求 A 与长前缀在 Flash 上的三个典型切片

把上述调度流水线代入 DeepSeek-V4.1 Flash 的 `G0`–`G3` 四组，观察三个关键运行时刻的调度决策与块号契约：

#### 切片 A：首步 Prefill Chunk `[0, 64)`（无前缀命中）

请求 A（Prompt 长 512）位于 `WAITING` 队列，本步被分块调度 `num_new_tokens=64`（无投机，`draft_slots=0`、`num_lookahead_tokens=0`）：

1. **预算扣减（步骤 3）**：原始 Token 为调度统一单位，`token_budget` 与 `input_budget` 各自扣减 `64`（与层数、组数及 ratio-2 压缩无关）。
2. **窄接口借块结果**：调度器调用 `allocate_slots(A, 64)`，缓存管理器汇总四组增量需求后共借出 **6 个物理块**：

| 组 | 借出块数 | 计算依据 | 分配后的块号序列 |
| --- | --- | --- | --- |
| `G0` | 2 块 | $\lceil 64 / 32 \rceil = 2$（20 个偶数层 SWA） | `[1, 2]` |
| `G1` | 2 块 | $\lceil 64 / 32 \rceil = 2$（20 个奇数层 SWA） | `[3, 4]` |
| `G2` | 1 块 | $\lceil 64 / 256 \rceil = 1$（4 份主 latent + 4 份索引 K 共用块 5） | `[5]` |
| `G3` | 1 块 | 每请求 1 个环形工作块 | `[6]` |

3. **打包下发与回填**：`SchedulerOutput` 通过 `NewRequestData` 携带 `block_ids=([1, 2], [3, 4], [5], [6])`，在顶层记录 `num_scheduled_tokens={"A": 64}` 发往 Worker，随后 `_update_after_schedule()` 将 `A.num_computed_tokens` 推进至 `64`。首步结束时 Prompt 尚未处理完，Worker 侧返回 `sampled_token_ids=[[]]`（详见[Worker 与 ModelRunner 篇第四章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-sampling)），请求 A 留在 `RUNNING` 队列继续推进后续 Chunk。

#### 切片 B：Decode 跨块 `512 → 513`（异构组行为分化与增量同步契约） {#slice-b-decode}

请求 A 在前序末块 `[448, 512)` 执行完后已采样得到首个输出 Token `y0`；假定无在途工作，下一步 Decode 将 `y0` 作为位置 `512` 的输入，计算进度由 `512` 推进至 `513`（并在前向后采样 `y1`）。调度器调用 `allocate_slots(A, 1)` 触发三类组截然不同的块表动作：

- **`G2` 新增 1 块**：$\lceil 512 / 256 \rceil = 2 \to \lceil 513 / 256 \rceil = 3$，跨越原始 Token 边界 512，为全部 8 份源层长历史与索引 K 共同借出第 3 块。
- **`G0`/`G1` 回收窗口外旧块并续增新块**：前序推进到 `448` 时安全边界 `448 - 128 + 1 = 321` 已将早期逻辑块 `0–9` 归还；本步 `allocate_slots()` 收到已处理边界 `512`，将安全边界推进至 `512 - 128 + 1 = 385`（$\lfloor 385 / 32 \rfloor = 12$），先将刚滑出窗口的逻辑块 `10–11` 归还并改填 `null_block`，再为位置 `512` 借出逻辑块 `16`（逻辑块表共 17 项，仅逻辑块 `12–16` 持有真实物理块）。若存在 GPU 在途工作，安全边界需额外扣除 `num_in_flight_tokens`，推迟回收仍可能被读取的旧窗口页。
  - **跨进程增量同步边界**：调度器归还旧块后，`CachedRequestData.new_block_ids` 仅按增量向 Worker 追加本步新增的逻辑块 `16`，不回传整张含 `null_block` 的块表；Worker 侧在 `BlockTables.gather_block_tables()` 中依据各组滑窗保留长度（`SlidingWindowSpec.num_retained_tokens`）与当前 `num_computed_tokens`，于前向工作块表视图中自行将窗口外前缀项屏蔽为 `null_block`（`0`），避免读取已回收重用的物理块（详见[Worker 与 ModelRunner 篇第二章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-inputs)）。
- **`G3` 块数不变**：请求 A 已持有物理块 6，增量块列表为空。

#### 切片 C：独立长请求命中 `8192` 前缀与 SWA bounded replay {#slice-c-replay}

另取一条命中长历史前缀的新请求观察 SWA bounded replay 的调度决策流程。在开启该特性的场景下，`G0`/`G1` 声明 `prefix_cacheable=False`、`prefix_replay_tokens=128`，`G3` 为请求私有，因此步骤 3 的本地前缀命中全部由 `G2` 贡献：

1. **长历史命中查询**：`get_computed_blocks()` 返回 `G2` 命中的 `H = 8192` 个 Token（对应 32 个共享物理块；ratio-2 源层含 4096 条记录，ratio-1 源层含 8192 条记录）。
2. **有界重放决策**：若无外部 Connector 恢复滑窗，`Scheduler._mark_prefix_replay()` 设置 `req.replay_start = 8192 - 128 = 8064`，把本步实际需要计算的起点从 `8192` 回退 128 个 Token 至 `8064`。
3. **混合槽位分配与前向屏蔽**：`allocate_slots()` 锁定 `G2` 的 32 个共享物理块，同时为 `G0`/`G1` 分配覆盖重放区 `[8064, 8192)` 及未命中后缀的滑窗块、为 `G3` 分配 1 个私有工作块。`NewRequestData.replay_start = 8064` 下发至 Worker 后，由 Flash 的 `DeepseekV41ModelState.prepare_attn()` 在重放区将 `G2` 的写入 `slot_mapping` 掩码为 `PAD_SLOT_ID`，在复用长历史的同时重建私有 SWA 与压缩器状态（详见[Worker 与 ModelRunner 篇第二章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-flash-model-state)）。

> **与标准模型的对照**：标准 Llama 仅含 1 个全历史组；切片 A 只借出 $\lceil 64 / B \rceil$ 块；切片 B 仅单调增块、无滑窗旧块淘汰与环形单块；切片 C 命中 `8192` 后直接从 `8192` 继续计算，无需 `replay_start` 回退重放。

---

## 三、进阶调度机制：异步调度、抢占、外部 KV 与投机回滚

第二章覆盖了同步、本地、无投机的核心主干。生产部署中还涉及四项高频进阶调度机制，它们都在同一套 `Request` 进度账本与 `KVCacheManager` 窄接口之上扩展。

### 1. 异步调度与在途进度保护 {#kv-async-scheduling}

为了掩盖 CPU 调度开销，当 `max_concurrent_batches > 1` 时，`EngineCore.step_with_batch_queue()`（`vllm/v1/engine/core.py:715–828`）允许 CPU 在 GPU 执行批次 $t$ 的同时提前调度批次 $t+1$，把 `(future, scheduler_output, exec_future)` 压入双端队列，按 FIFO 顺序调用 `future.result()` 消费最早完成的结果并回填给 `Scheduler.update_from_output()`。其中，该 `future` 对应的底层执行结果正是 Worker 侧 `GPUModelRunner.sample_tokens()` 返回的 `AsyncOutput`（在独立 copy stream 上异步搬运采样小张量）：`UniProcExecutor` 在 `AsyncOutputFuture.result()` 内调用 `AsyncOutput.get_output()` 解包出 `ModelRunnerOutput`，`MultiprocExecutor` 则在 Worker 侧 `WorkerProc.enqueue_output()` 先解包再经 RPC 回传（详见[Worker 与 ModelRunner 篇第四章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-sampling)）。

提前调度引入两个需要正交解决的调度记账问题：

- **长度记账（`AsyncScheduler` 与 `num_output_placeholders`）**：调用 `schedule()` 规划下一步时，批次 $t$ 刚采样的真实 Token ID 尚未回传到 CPU。`AsyncScheduler._update_after_schedule()`（`vllm/v1/core/sched/async_scheduler.py:13–56`）对会产生输出的非 Prefill Chunk 请求递增 `num_output_placeholders`（常规无投机增 1，投机路径另计草稿槽），使下一步缺口公式 `num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 能准确算出增量；GPU 侧则由 `RequestState.last_sampled_tokens` 直接衔接真实 Token ID（见[Worker 与 ModelRunner 篇第四章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-sampling)）。
- **释放安全（`num_in_flight_tokens` 与 deferred free）**：GPU 仍可能正在读取批次 $t$ 所需的历史页面。`num_in_flight_tokens` 约束 `allocate_slots()` 内部滑窗回收的安全跳过边界，同时 `_free_blocks()` 在存在未结算在途工作时借助 `pop_blocks_for_free()` 将块暂存至延迟队列，待 `update_from_output()` 推进 `processed_step_seq` 栅栏后由 `_drain_deferred_frees()` 真正归还块池。

### 2. 抢占与前缀恢复

当 `RUNNING` 队列中某请求调用 `allocate_slots()` 返回 `None` 且无可等待的 Connector 释放时，调度器按优先级（最大 `(priority, arrival_time)`）或 FCFS 队尾挑选可立即释放的受害者请求，撤销其本步已排期工作并调用 `_preempt_request()`（`vllm/v1/core/sched/scheduler.py:1799–1843`）：

1. 调用 `_free_request_blocks()` 释放该请求的全部块引用，并清理编码器缓存；
2. 将状态置为 `PREEMPTED`，将 `num_computed_tokens`、草稿与输出占位归零，在途旧输出标记为 `stale` 待结算时丢弃；
3. 将其重新插回 `WAITING` 队首，同时保留完整的 `_all_token_ids`（Prompt + 已接纳输出）。

再次轮到该请求准入时，它沿标准 `WAITING` 路径经 `get_computed_blocks()` 查询本地前缀（及可选外部历史）。由于 `BlockPool` 在归还已缓存前缀块时将其放入空闲队列尾部并保留哈希索引（见[KV Cache 篇第二章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-block-pool)），只要这些块尚未被后续分配淘汰，就能以零重算方式重新绑定恢复；已被淘汰的后缀部分则重新计算，对 Flash 同样按需触发 SWA bounded replay 重建近期窗口。

### 3. 外部 KV 交接调度状态机（PD 分离与缓存卸载）

PD 分离（Prefill 实例向 Decode 实例交接状态）与外部 KV 缓存卸载共用同一套 **V1 KV Connector** 框架（`vllm/distributed/kv_transfer/kv_connector/v1/base.py::KVConnectorBase_V1`）。P 与 D 各自独立管理物理块池，块号仅在本地有效；调度器通过如下跨进程状态机编排外部查询、目的块分配、Worker 加载保存与延迟释放：

```text
[Scheduler 侧：查询、分配与下发传输元数据]
Scheduler.schedule()（WAITING / 恢复请求）
  ├─ KVCacheManager.get_computed_blocks()                    # 1. 先查本地前缀命中
  ├─ connector.get_num_new_matched_tokens(req, local_hit)    # 2. 查外部可额外提供的长度与是否异步加载（返回 None 则推迟）
  ├─ KVCacheManager.allocate_slots(..., delay_cache_blocks=load_kv_async)
  │    └─ 锁定本地命中块并分配外部接收物理块；异步加载时暂缓前缀哈希登记
  ├─ connector.update_state_after_alloc(req, blocks, num_external_tokens) # 3. 交接目的块表（必要时延迟至 _drain_deferred_loads）
  ├─ 若异步加载且本步无计算：置状态 WAITING_FOR_REMOTE_KVS，暂不进入前向批次
  └─ connector.build_connector_meta(scheduler_output)        # 4. 写入 SchedulerOutput.kv_connector_metadata

[Worker 侧：加载、逐层流水与保存（V2 ActiveKVConnector）]
GPUModelRunner.execute_model() / sample_tokens()
  ├─ kv_connector.pre_forward() → 同步路径立即启动 _start_load_kv()
  ├─ 模型前向 → wait_for_layer_load() → Attention 计算 → save_kv_layer()
  └─ kv_connector.post_forward() → 异步路径启动 _start_load_kv()，汇总 KVConnectorOutput

[Scheduler 侧：失败处理、延迟释放与接收完成通知]
Scheduler.update_from_output()
  ├─ 主循环前处理加载失败：
  │    ├─ failed_recving → _handle_failed_recving()（按 kv_load_failure_policy 报错或回退重算）
  │    └─ invalid_block_ids → _handle_invalid_blocks()（单组/扁平块 ID 路径）
  ├─ 请求结束时：_connector_finished()（多组走 SupportsHMA.request_finished_all_groups()）
  │    └─ 若需异步发送完再释放，延迟保留源块至 finished_sending 到达
  └─ 步尾完成通知：_update_from_kv_xfer_finished()
       ├─ finished_recving：标记就绪；下次 schedule() 在 _update_waiting_for_remote_kv() 中登记缓存块、
       │    按 get_loaded_kv_cache_group_ids() 判断是否仍需 SWA bounded replay，再转回 WAITING/PREEMPTED
       └─ finished_sending：解除源块锁定并归还块池
```

在 Flash 这类多缓存组（HMA）模型上接入外部 KV Connector 时，调度侧强制校验两个契约边界：
- **按组声明恢复范围**：Scheduler 通过 `_load_restores_replay_window()` 比对重放组 ID 与 `connector.get_loaded_kv_cache_group_ids()`；若外部传输仅搬运了 `G2` 长历史，接收完成后仍自动触发 128 Token 的 SWA bounded replay 重建 `G0`/`G1` 与 `G3`。
- **请求级失败上报与多组释放接口**：多组布局要求 Connector 实现 `SupportsHMA.request_finished_all_groups()`，并在加载异常时通过 `KVConnectorOutput.failed_recving` 按请求上报失败（基线拒绝多组路径使用扁平的 `invalid_block_ids`）。

`KVConnectorBase_V1` 完整双侧协议、NIXL Pull/Push、异构 TP 切片映射、`OffloadingConnector` 多级卸载与 `MultiConnector` 编排见专门展开的[外部 KV 传输、PD 分离与分层卸载篇]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})。

### 4. 投机解码的 Lookahead 预留与回滚

开启投机解码时，单步中主模型验证 $K$ 个草稿后可能紧接着继续生成下一轮草稿，调度侧据此区分两类预留并在验证后回滚：

- **输入容量 vs 缓存容量**：`draft_slots` 从 `input_budget` 中预留 ModelRunner 输入缓冲区位置；`num_lookahead_tokens` 传入 `allocate_slots()`，扩大缓存预留边界 `min(本步终点 + Lookahead, max_model_len)`，确保草稿写入路径已有物理块可用。
- **拒绝回滚**：若验证 $K$ 个草稿仅接受 $M$ 个，`update_from_output()` 从 `num_computed_tokens` 与输出占位中扣回 $K - M$ 个进度。全量历史组已分配的物理块保留供下一步覆写，无需立即退块。
- **对 Flash 的配置影响**：开启投机（如 DSpark）时，压缩器环形工作行数按 `max(8, next_power_of_two(num_speculative_tokens + 2))` 增长，同时草稿解码阶段会额外申报 3 份 `SlidingWindowMLASpec`，物理块步幅与分组结果需按实际投机配置重新规划。

---

## 四、架构设计总结与源码导航

vLLM V1 调度器将“请求编排与执行预算”同“异构 KV 缓存物理存储”清晰解耦：**上游由 `KVCacheManager` 吸收块池、前缀哈希、CoW 与多组策略，下游向 Worker 交付标准化的 `SchedulerOutput`**。面对 DeepSeek-V4.1 Flash 这类异构混合架构，调度器仅通过三处窄契约即可无缝适配：

| 调度与部署扩展维度 | 调度器看到的窄契约 | DeepSeek-V4.1-Flash-1017 落地表现 |
| --- | --- | --- |
| 异构多组槽位分配与回收 | `KVCacheManager.allocate_slots()` / `free()` 返回整数块号元组 | 原始 Token 预算统一扣减，底层自动分化为 `G0`/`G1` 滑窗、`G2` 长历史与 `G3` 环形块 |
| 共享长历史与私有滑窗混合复用 | `prefix_replay_tokens`、`_mark_prefix_replay()` 与 `NewRequestData.replay_start` | 命中 `G2` 8192 前缀后回退 128 Token 重放重建 `G0`/`G1` 与 `G3` |
| 外部 KV 交接与异步在途安全 | `WAITING_FOR_REMOTE_KVS`、`SupportsHMA`、`num_output_placeholders`、`num_in_flight_tokens` 与延迟释放栅栏 | 通过 `get_loaded_kv_cache_group_ids()` 判定重放需求，`failed_recving` 上报异常 |

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| 请求状态与调度输出契约 | `vllm/v1/request.py::Request`；`vllm/v1/core/sched/output.py::{NewRequestData,CachedRequestData,SchedulerOutput}` |
| 调度主循环、抢占与回填释放 | `vllm/v1/core/sched/scheduler.py::Scheduler.{schedule,update_from_output,_preempt_request,_mark_prefix_replay,_free_request}` |
| 异步调度与 EngineCore 批队列 | `vllm/v1/core/sched/async_scheduler.py::AsyncScheduler`；`vllm/v1/engine/core.py::EngineCore.{step,step_with_batch_queue}` |
| KV Cache 窄接口与外部 Connector 接入 | `vllm/v1/core/kv_cache_manager.py::KVCacheManager`；`vllm/distributed/kv_transfer/kv_connector/v1/base.py::KVConnectorBase_V1`；`vllm/v1/outputs.py::KVConnectorOutput` |

<details markdown="1">
<summary>运行期排查边界与源码跟读建议</summary>

**运行期核对边界**：
- **物理记录宽度与块步幅随配置重算**：不同硬件与注意力后端下的记录宽度与页对齐规则见[启动篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-flash-four-groups)；切换后端、dtype 或开启投机解码时，`G0`–`G3` 的规划结果会重新生成。
- **非块池管理的缓冲**：candidate/top-k 临时工作区不生成 `KVCacheSpec` 或 Manager；视觉编码器缓存走独立的编码器缓存预算与管理路径。
- **排查证据链**：定位吞吐抖动、频繁抢占或前缀未命中时，按“`Scheduler.schedule()` 两本预算与 `num_in_flight_tokens` → `KVCacheManager.allocate_slots()` 水位线与 `reserved_blocks` → 各组 `req_to_blocks` 与 `BlockPool` 队列”顺序核查。

**初次跟读源码的三项切入任务**：
1. 在 `Scheduler.schedule()` 中定位请求 A 从 `WAITING` 准入 `RUNNING` 的分支，对照 `token_budget` / `input_budget` 扣减与 `_update_after_schedule()` 中 `num_computed_tokens` 的提前推进。
2. 追踪 `AsyncScheduler._update_after_schedule()` 与 `Scheduler.update_from_output()` 中 `num_output_placeholders`、`num_in_flight_tokens` 和 `_drain_deferred_frees()` 如何协同保证异步调度安全。
3. 在 `Scheduler._mark_prefix_replay()` 与 `_update_waiting_for_remote_kv()` 中核对 `replay_start` 的计算与外部加载完成后的重放判定逻辑。

</details>

### 系列前后衔接

- [启动与模型抽象]({% link _drafts/vllm_v1_startup.md %})：静态配置、模型构建、`G0`–`G3` 分组规划与显存张量绑定。
- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %})：本文调用的 `KVCacheManager` 窄接口之下的完整实现，包括逻辑块表寻址、`allocate_slots()` 五步编排、`BlockPool` 双端淘汰与防自驱逐、链式哈希与 CoW、HMA 不动点收敛、全谱系 Manager 及 DCP/PCP 块映射。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：承接本文产出的 `SchedulerOutput`（请求 A 推进 64 Token 与四组块号 `[1,2]`、`[3,4]`、`[5]`、`[6]`），追踪 V2 Runner 如何组织 GPU 输入、执行块清零/CoW 与 Flash 40 层前向并异步回传 `ModelRunnerOutput`。
- [外部 KV 传输、PD 分离与分层卸载]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})：承接本文第三章第 3 节的调度状态机，深入 `KVConnectorBase_V1` 协议、NIXL Pull/Push、OffloadingConnector 多级卸载与 `MultiConnector` 故障恢复。
- [请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})：串联 Frontend、EngineCore、Scheduler 与 Worker 的端到端流式生成主线。
