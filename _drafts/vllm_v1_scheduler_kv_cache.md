---
layout: post
title: "vLLM V1 架构与实现：调度与 KV Cache 管理（以 DeepSeek-V4.1 Flash 为例）"
tags: llm vllm architecture distributed-systems deepseek memory-management
date: 2026-10-30
update: 2026-11-23
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm
huggingface repo for deepseek v4.1 flash: ~/develop/upstream/DeepSeek-V4.1-Flash-1017
-->

## 调度与缓存管理的整体视角

[启动与模型抽象篇]({% link _drafts/vllm_v1_startup.md %}#startup-state-layer)完成了模型加载、51 份 `KVCacheSpec` 收集、分组规划、跨 Worker 统一 `num_blocks` 计算以及设备显存张量绑定，最终向调度侧交付精简后的 `scheduler_kv_cache_config`。本文承接这一静态规划产物，聚焦 EngineCore 运行期侧的两大职责：**实例化共享块池与多组管理器并建立逻辑块表寻址**，以及**在每个调度步把请求 Token 进度换算为各组物理块的借出、复用与回收**。

在 vLLM V1 架构中，调度与缓存管理分为四层职责清晰的组件，逐级屏蔽异构模型差异：

| 架构层次 | 核心类 | 持有与协作关系 | 解决的核心问题 |
| --- | --- | --- | --- |
| 调度决策层 | `Scheduler` / `AsyncScheduler` | 由 `EngineCore` 持有；内部持有 `KVCacheManager` 与可选 `KVConnector` | 维护等待/运行队列、本步 Token 与输入缓冲预算、分块 Prefill、抢占决策与进度回填 |
| 请求缓存入口层 | `KVCacheManager` | 由 `Scheduler` 持有；代理 `KVCacheCoordinator` 与 `BlockPool` | 向调度器提供请求级统一契约：`get_computed_blocks()`、`allocate_slots()`、`free()` |
| 多组协调与策略层 | `HybridKVCacheCoordinator`、`SingleTypeKVCacheManager` 子类 | 协调器按规划后的每个缓存组持有一个专用管理器实例 | 协调跨组前缀命中边界、按组计算增量块需求、执行滑窗淘汰与环形单块策略 |
| 物理块池层 | `BlockPool`、`KVCacheBlock` | 全实例共享一个块池，所有组管理器共同向其借还物理块 | 管理物理块号 `block_id`、引用计数 `ref_cnt`、空闲队列及前缀哈希复用索引 |

这四层构成了清晰的控制面边界：**Scheduler 以原始 Token 推进计算进度，各组 Manager 将同一进度翻译为各自的块需求，共享 `BlockPool` 统一裁决物理块所有权**。

```mermaid
flowchart LR
    Cfg["scheduler_kv_cache_config<br/>(启动期分组与统一 num_blocks)"] --> Mgr["KVCacheManager<br/>Coordinator + 各组 Manager + 共享 BlockPool"]
    Mgr --> Sched["Scheduler.schedule()<br/>预算扣减、前缀复用与 allocate_slots()"]
    Sched --> Out["SchedulerOutput<br/>推进量与块号增量下发 Worker"]
    Out --> Update["Scheduler.update_from_output()<br/>进度清算、停止判定与 free()"]
```

### 1. 端到端调用总链

启动期模块规格收集、分组规划、跨 Worker 容量对齐及物理张量绑定见[启动与模型抽象篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-kv-planning)。承接其交付的 `scheduler_kv_cache_config`，调度与 KV Cache 管理的主线调用链涵盖“管理器构建”与“运行期单步调度闭环”两段：

```text
[启动前提（详见启动篇第三章）]
EngineCore._initialize_kv_caches() → 收集 51 份 KVCacheSpec、分组规划、统一 num_blocks、绑定显存并交付 scheduler_kv_cache_config

[运行期准备：调度器与缓存管理器构建（第一章放大）]
EngineCore.__init__() → 实例化 Scheduler / AsyncScheduler
  └─ KVCacheManager(kv_cache_config, ...)                    # vllm/v1/core/kv_cache_manager.py
       └─ get_kv_cache_coordinator()                         # 创建共享 BlockPool 与各组 SingleTypeKVCacheManager

[运行期：请求驱动的单步调度闭环（第二章放大；异步/抢占/外部 KV/投机在第三章展开）]
EngineCore.add_request() → Scheduler.add_request()           # 新请求进入 WAITING 队列
EngineCore.step() / step_with_batch_queue()                  # vllm/v1/engine/core.py
  ├─ Scheduler.schedule()                                    # vllm/v1/core/sched/scheduler.py
  │    ├─ RUNNING 队列：算推进缺口 → KVCacheManager.allocate_slots()（容量不足则触发抢占）
  │    ├─ WAITING 队列：get_computed_blocks() [+ Connector 外部查询] → allocate_slots()
  │    ├─ 构建 SchedulerOutput（NewRequestData / CachedRequestData / block_ids / connector_meta）
  │    └─ _update_after_schedule()                           # 提前推进 num_computed_tokens 与在途计数
  ├─ future = model_executor.execute_model(scheduler_output, non_block=True) # 非阻塞提交 GPU 前向（详见 Worker 篇）
  ├─ grammar_output = scheduler.get_grammar_bitmask(scheduler_output)        # 与 GPU 前向并行准备结构化输出掩码
  ├─ model_output = future.result()                                          # 取回前向结果（生成模型常规路径为 None）
  ├─ [若 model_output is None] model_output = model_executor.sample_tokens(grammar_output) # 词表投影与采样
  └─ Scheduler.update_from_output(scheduler_output, model_output)            # 清算输出与占位、回滚拒绝草稿、释放完成请求
       └─ _free_request() → _free_blocks() → KVCacheManager.free()
```

### 2. 源码基线、Flash 前置资产与贯穿场景

本文沿用[启动与模型抽象篇]({% link _drafts/vllm_v1_startup.md %}#startup-baseline)的同一代码基线与 SM100 固定场景（vLLM 提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)，**DeepSeek-V4.1-Flash-1017** 40 层主干，无投机解码、`PP=PCP=DCP=1`，开启混合缓存管理、前缀缓存与 SWA bounded replay，SM100 FlashMLA MXFP8 packed 路径）。

启动期静态规划已将 Flash 上报的 51 份 `KVCacheSpec` 归并成 `G0`–`G3` 四个共享块池缓存组，并算得统一物理块步幅 `422,400 B`（412.5 KiB；分组规划原理、各层页面字节复算与不同后端宽度对照见[启动篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-flash-four-groups)）。进入运行期时，Scheduler 直接承接如下四组前置资产：

| 组简称 | 包含的层缓存成员 | 逻辑块跨度 | 实例化 Manager |
| --- | --- | --- | --- |
| `G0` | 20 个偶数层的 SWA（`.swa_cache`） | 32 Token（滑窗 128） | `manager_g0` (`SlidingWindowManager`) |
| `G1` | 20 个奇数层的 SWA（`.swa_cache`） | 32 Token（滑窗 128） | `manager_g1` (`SlidingWindowManager`) |
| `G2` | 源层 `2/8/14/20` 的 4 份主 latent + 4 份索引 K | 256 Token（层 2/8/14 压缩比 2，层 20 为 1） | `manager_g2` (`FullAttentionManager`) |
| `G3` | 源层 `2/8/14` 的 3 份压缩器工作环 | 8 工作行/请求 | `manager_g3` (`CircularBufferManager`) |

后文以两条请求贯穿全篇：

- **贯穿请求 A**：512 个 Prompt Token、无前缀命中；首步调度 Chunk `[0, 64)`，随后追踪进入 Decode 跨块 `512 → 513` 时的缓存演变；
- **长历史前缀请求**：命中 `8192` Token 历史前缀，演示混合缓存下的 SWA bounded replay 行为。

---

## 一、运行期缓存对象、管理器层次与逻辑寻址 {#kv-runtime-objects}

本章放大总链中的第一段：**承接启动期交付的 `scheduler_kv_cache_config`，确立运行期逻辑块表寻址契约，并在 Scheduler 侧实例化共享 `BlockPool`、多组协调器与各组管理器**。

### 1. 逻辑块表与压缩寻址契约 {#kv-block-table}

Token、state、page、group 与物理块的静态粒度定义以及物理显存偏移公式见[启动与模型抽象篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-kv-granularity)。运行期中，每个请求在每个缓存组 $g$ 内由对应 Manager 维护一张逻辑块表 $\mathrm{table}_g$（即 `req_to_blocks[req_id]`），按逻辑块下标映射到 `BlockPool` 中的整数 `block_id`：

- **正常活跃区间**：逻辑块与物理块一一对应；
- **前缀共享**：多个拥有相同前缀哈希的请求同时引用同一个 `block_id`（`ref_cnt > 1`）；
- **滑窗淘汰**：移出保留范围的逻辑块在块表中改写为保留的 `null_block`（`block_id=0`）占位，原物理块归还池中，逻辑块下标保持连续不变。

由此，任意一次历史缓存逻辑寻址由三个输入唯一确定——**请求标识、缓存模块、原始 Token 位置 $p$**：缓存模块确定所属缓存组 $g$，请求标识定位该组的块表 $\mathrm{table}_g$，在逻辑块跨度 $B$ 与压缩比 $r$（`tokens_per_state`）下：

$$
j = \lfloor p / B \rfloor, \qquad b = \mathrm{table}_g[j], \qquad o = p \bmod B, \qquad s = \lfloor o / r \rfloor.
$$

其中 $j$ 是逻辑块号，$b$ 是物理块号，$s$ 是物理块 $b$ 内对应层页面中的记录号。环形工作状态（`CircularBufferSpec`）按独立规则访问：每请求在该组持有一块，在块内按固定工作行数循环覆写。

### 2. 核心数据结构：`KVCacheBlock`、`BlockPool` 与管理器层次

承接 `scheduler_kv_cache_config` 后，Scheduler 侧通过四类核心数据结构维护全部物理块所有权与请求块表：

```python
# vllm/v1/core/kv_cache_utils.py（精简核心槽位）
class KVCacheBlock:
    block_id: int                      # 物理块唯一编号（0 号固定为 null_block）
    ref_cnt: int                       # 当前活跃请求引用数；归零后回归空闲队列
    _block_hash: BlockHash | None      # 关联的前缀内容哈希（含前块哈希与当前块 Token）
    _block_hash_num_tokens: int        # 该哈希覆盖的有效 Token 数
    prev_free_block: KVCacheBlock | None
    next_free_block: KVCacheBlock | None
    is_null: bool                      # 是否为占位空块
```

```python
# vllm/v1/core/block_pool.py（精简核心字段）
class BlockPool:
    num_gpu_blocks: int                # 物理块总数（含 1 个保留的 null_block）
    blocks: list[KVCacheBlock]         # 全量块元数据表，按 block_id 索引
    free_block_queue: FreeKVCacheBlockQueue        # 双向链表维护零引用可借块（LRU 淘汰顺序）
    cached_block_hash_to_block: BlockHashToBlockMap # 前缀哈希 → 物理块查找表
    cached_block_hashes_by_block: dict[int, ...]   # 块重用时反向清理旧哈希
    null_block: KVCacheBlock           # 滑窗/占位专用空块
```

`BlockPool` 将**空闲链表**与**前缀哈希索引**解耦：当一个已缓存前缀块的 `ref_cnt` 降为 0 时，它被放入 `free_block_queue` 尾部供后续借用，同时保留在 `cached_block_hash_to_block` 中；若在新分配淘汰它之前有新请求命中同一前缀哈希，`BlockPool.touch()` 会把它从空闲队列取出并重新递增 `ref_cnt`，实现零拷贝前缀复用；若因容量紧张被重新借作他用，则先按 `cached_block_hashes_by_block` 清除旧哈希索引再分配。

在 `BlockPool` 之上，管理层次与注册表分工如下：

| 类 / 模块 | 源码位置 | 核心状态与职责 |
| --- | --- | --- |
| `KVCacheManager` | `vllm/v1/core/kv_cache_manager.py` | 持有 `coordinator`、`block_pool`、`watermark_blocks`、`prefix_cache_stats`；对外暴露请求级查缓存、借块与释放入口 |
| `HybridKVCacheCoordinator` | `vllm/v1/core/kv_cache_coordinator.py` | 由 `get_kv_cache_coordinator()` 按组数选用（单组选 `UnitaryKVCacheCoordinator`，多组选 `HybridKVCacheCoordinator`）；持有 `single_type_managers: list[SingleTypeKVCacheManager]`，负责多组一致前缀命中收敛（decreasing fixed point）与跨组批量操作 |
| `SingleTypeKVCacheManager` | `vllm/v1/core/single_type_kv_cache_manager.py` | 每组独立实例化；持有该组的 `req_to_blocks: defaultdict[str, list[KVCacheBlock]]`、`num_cached_block`、`kv_cache_group_id` 与共享 `block_pool` 引用 |
| `FullAttentionManager` / `SlidingWindowManager` / `CircularBufferManager` | `vllm/v1/core/single_type_kv_cache_manager.py` | 分别实现全历史前缀增长、滑窗安全边界跳过与 `null_block` 替换、每请求单块 `_claim_ring_block()` 策略 |
| `KVCacheSpecRegistry` | `vllm/v1/kv_cache_spec_registry.py` | 维护 `KVCacheSpec` 子类到 `manager_class` 与 `uniform_type_base_spec` 的映射；工厂 `get_manager_for_kv_cache_spec()` 优先按组 `role` 覆写、再沿 Python MRO 解析具体 Manager 类 |

`Scheduler.__init__()` 据启动期交付的 `scheduler_kv_cache_config` 构建整套运行期管理层次：

```text
Scheduler.__init__() → KVCacheManager(kv_cache_config, ...)  # vllm/v1/core/sched/scheduler.py:351
  │                                                          ◀── 扩展点 A：KVCacheSpecRegistry.get_manager_class()
  └─ get_kv_cache_coordinator(kv_cache_config, ...)          # vllm/v1/core/kv_cache_coordinator.py
       ├─ 初始化共享 BlockPool(num_gpu_blocks=kv_cache_config.num_blocks, ...)
       └─ 遍历 kv_cache_groups，调用 get_manager_for_kv_cache_spec() 为每组创建独立 Manager 实例
```

```mermaid
flowchart TD
    C["scheduler_kv_cache_config<br/>(来自启动期规划)"] --> S["KVCacheManager"]
    S --> H["HybridKVCacheCoordinator"]
    H --> B["共享 BlockPool<br/>(num_blocks 个物理块，含 1 个 null_block)"]
    H --> M["各组独立 Manager 实例<br/>(持有各自的 req_to_blocks)"]
    M -->|"借还物理块号"| B
    B -.->|"跨 Worker 统一 block_id 约定"| W["Worker：已按 KVCacheTensor 绑定的 51 个层缓存视图"]
```

### 3. 实例追踪：Flash 四组管理器实例化与 `p=300` 查块表示例 {#flash-four-groups}

沿上述构建流程承接 Flash 的四组配置（示例设启动期规划出 `num_blocks=1024`，则 `block_id=0` 保留给 `null_block`，其余 `1..1023` 进入 `BlockPool.free_block_queue`）：

1. **多组管理器实例化**：`HybridKVCacheCoordinator` 依据 `G0`–`G3` 各自的代表规格，经 `KVCacheSpecRegistry` 分别实例化 `manager_g0`、`manager_g1`（`SlidingWindowManager`）、`manager_g2`（`FullAttentionManager`）与 `manager_g3`（`CircularBufferManager`）。四个管理器各自维护所有请求在本组的 `req_to_blocks`，共同向同一 `BlockPool` 借还整数块号。
2. **跨组跨压缩比查块表示例**：以请求 A 在 `G2` 块表为 `[5, 9]`、访问原始位置 `p=300` 为例，按逻辑寻址公式分别落位到不同层缓存的页内记录：
   - **第 2 层主 latent**（属 `G2`、`B=256`、`r=2`）：逻辑块号 `300 // 256 = 1` → 查 `G2` 块表得物理块 `9` → 块内 Token 偏移 `300 % 256 = 44` → 页内记录号 `44 // 2 = 22`，定位物理块 `9` 中第 2 层主 latent 页的第 22 条记录。
   - **第 20 层主 latent**（属 `G2`、`B=256`、`r=1`）：同样命中物理块 `9`，访问第 20 层页面中的第 `44` 条记录。
   - **第 2 层 SWA**（属 `G0`、`B=32`、`r=1`）：查 `G0` 块表第 `300 // 32 = 9` 项，页内记录号为 `300 % 32 = 12`（受 128 滑窗保留范围约束）。

> **与标准模型的对照**：一个 32 层的标准 Llama 模型启动期仅规划出 1 个缓存组，`get_kv_cache_coordinator()` 相应创建 `UnitaryKVCacheCoordinator`、1 个 `FullAttentionManager` 与 1 个 `BlockPool`，所有层共用同一张块表且 $r=1$。

---

## 二、单步调度与块分配闭环

缓存池与管理器就绪后，每次 `EngineCore.step()` 触发一轮**调度（`schedule()`）→ 执行/采样 → 回填与释放（`update_from_output()`）**闭环。本章先确立单步调度操纵的核心数据结构，再按编号展开两条核心调用链，最后追踪请求 A 在 Flash 上的三个典型运行切片。

### 1. 核心数据结构：`Request` 进度、执行预算与 `SchedulerOutput`

**（1）`Request` 进度字段（`vllm/v1/request.py`）**：

| 字段 | 类型与含义 |
| --- | --- |
| `status` | 生命周期状态（`WAITING`、`RUNNING`、`PREEMPTED`、`WAITING_FOR_REMOTE_KVS`、各类完成态） |
| `_all_token_ids` / `_output_token_ids` / `spec_token_ids` | 完整序列（Prompt + 已接纳输出）、已生成输出、待验证草稿；属性 `num_tokens_with_spec = len(_all_token_ids) + len(spec_token_ids)` |
| `num_computed_tokens` | 已安排计算的乐观进度边界（`schedule()` 末尾即提前递增，可能超前于 GPU 实际完成边界） |
| `num_output_placeholders` | 异步调度中已排期、真实输出尚未回填的占位 Token 数 |
| `num_in_flight_tokens` | CPU 已提交、GPU 尚未完成执行的在途 Token 数，用于保护滑窗旧块不被提前回收 |
| `replay_start` | 触发 SWA bounded replay 时记录的重放起点位置，通过 `NewRequestData` 下发至 Worker |

**（2）每步重置的两类执行预算**：

| 预算变量 | 初始容量 | 限制目标与扣减规则 |
| --- | --- | --- |
| `token_budget` | `max_num_scheduled_tokens`（默认同 `max_num_batched_tokens`） | 限制本步实际调度的计算 Token 总量；每入选一个请求扣减 `num_new_tokens` |
| `input_budget` | `max_num_batched_tokens` | 限制 ModelRunner 输入缓冲区容纳的槽位总数；每入选一个请求扣减 `num_new_tokens + draft_slots`（无投机时 `draft_slots=0`） |

执行预算每步重置，约束单步计算量；KV 缓存容量跨步持续，约束所有活跃请求的历史驻留总量。

**（3）调度输出 `SchedulerOutput`（`vllm/v1/core/sched/output.py`）**：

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

### 2. `Scheduler.schedule()` 与 `KVCacheManager.allocate_slots()` 调用流水线

一次 `Scheduler.schedule()` 遵循“**先推进 RUNNING、再准入 WAITING、每次入选都经过 `allocate_slots()` 守门、最后打包 `SchedulerOutput` 并推进账面进度**”的严格顺序：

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
  │    ├─ 成功：加入本步批次，扣减 token_budget 与 input_budget
  │    └─ 失败（返回 None）：触发抢占循环 → _preempt_request() 回收最低优先级/队尾受害者后重试
  │
  │  [步骤 3] 准入 WAITING 队列（若本步未发生抢占且有剩余预算）
  ├─ 遍历 self.waiting：先经 _handle_blocked_waiting_request() 处理远程 KV 等待态请求
  ├─ 对 num_computed_tokens == 0 的请求查询前缀缓存          ◀── 扩展点 B：本地前缀命中 + 外部 KV Connector 查询
  │    ├─ _get_local_prefix_cache_hit() → KVCacheManager.get_computed_blocks(req)
  │    │    ├─ req.get_max_cache_hit_length()                # 最多命中 num_tokens - 1，保留末 Token 产 logits
  │    │    └─ coordinator.find_longest_cache_hit() → 各组 Manager 扫描并收敛出共同最长命中边界
  │    ├─ [若启用 KV Connector] connector.get_num_new_matched_tokens() 查询额外外部历史
  │    └─ [若开启 SWA bounded replay 且窗口未由外部恢复]
  │         └─ _mark_prefix_replay()：设置 req.replay_start = hit - min(window, hit)，回退计算起点
  ├─ 按重放区间 + 未命中后缀与剩余预算截断得到 num_new_tokens
  ├─ new_blocks = kv_cache_manager.allocate_slots(req, num_new_tokens, new_computed_blocks=..., ...)
  │    ├─ 成功：转入 RUNNING（或异步外部加载进入 WAITING_FOR_REMOTE_KVS），扣减预算
  │    └─ 失败：停止本轮 WAITING 准入
  │
  │  [步骤 4] 打包输出与推进调度账面
  ├─ 构造 NewRequestData / CachedRequestData 与 SchedulerOutput
  ├─ [若启用 KV Connector] _build_kv_connector_meta() 填充 kv_connector_metadata
  └─ _update_after_schedule()                                # 提前递增 num_computed_tokens 与 num_in_flight_tokens
```

放大步骤 2 与步骤 3 共同依赖的资源守门入口 **`KVCacheManager.allocate_slots()`**（`vllm/v1/core/kv_cache_manager.py:379–626`），其内部按严格顺序执行五步操作。由于步骤 B 先回收可安全跳过的滑窗旧块以腾出空闲块，步骤 C 容量不足返回 `None` 时不会向本请求绑定或借出新块，而已经超出滑窗边界的旧块可能已先一步归还块池：

```text
KVCacheManager.allocate_slots(request, num_new_tokens, num_new_computed_tokens=0, new_computed_blocks=None, num_lookahead_tokens=0, num_external_computed_tokens=0, delay_cache_blocks=False, ...)
  ├─ [A] 计算进度边界与可选准入全量检查：
  │      num_local_computed_tokens = request.num_computed_tokens + num_new_computed_tokens
  │      total_computed_tokens = min(num_local_computed_tokens + num_external_computed_tokens, max_model_len)
  │      num_tokens_need_slot = min(total_computed_tokens + num_new_tokens + num_lookahead_tokens, max_model_len)
  │      （若开启 full_sequence_must_fit，先试算完整当前输入是否可容纳，不足直接返回 None）
  ├─ [B] 提前安全回收旧块：
  │      coordinator.remove_skipped_blocks(req_id, max(0, total_computed_tokens - num_in_flight_tokens), num_prompt_tokens=...)
  │        └─ 按已落盘处理边界通知各组（如 SlidingWindowManager）将安全窗口外的完整旧块替换为 null_block 并归还 BlockPool
  ├─ [C] 汇总各组新增需求并做共享池容量检查：
  │      num_blocks_to_allocate = coordinator.get_num_blocks_to_allocate(req_id, num_tokens_need_slot, new_computed_blocks, ...)
  │        └─ 遍历各组 Manager 累加：新增逻辑块 + 零引用本地命中块重新持有数 + 外部接收块 + CoW 私有块
  │      available_blocks = block_pool.get_num_free_blocks() - reserved_blocks
  │      （watermark_blocks 仅在已有已排期请求且当前请求处于 WAITING/PREEMPTED 时计入）
  │      若 num_blocks_to_allocate + watermark_blocks > available_blocks → 返回 None
  ├─ [D] 绑定复用块并借出新块：
  │      ├─ coordinator.allocate_new_computed_blocks()
  │      │    └─ 先为所有组执行 add_local_computed_blocks() → BlockPool.touch() 锁定本地命中块引用
  │      │       再执行 allocate_external_computed_blocks() → BlockPool.get_new_blocks() 分配外部接收块
  │      └─ coordinator.allocate_new_blocks(req_id, num_tokens_need_slot)
  │           └─ 各组 Manager.allocate_new_blocks() → BlockPool.get_new_blocks() 借出物理块并追加至 req_to_blocks
  └─ [E] 登记前缀缓存并返回本步新增块：
         除非 delay_cache_blocks=True（如异步外部加载尚未就绪），按 num_tokens_to_cache = min(total_computed_tokens + num_new_tokens, request.num_tokens)
         调用 coordinator.cache_blocks()（排除未验证草稿 Token）
           └─ 各组 Manager.cache_blocks() → BlockPool.cache_full_blocks() 写入前缀哈希映射表
```

步骤 D 刻意**先对所有组锁定本地命中块（`touch`），再借出新块（`get_new_blocks`）**，防止本请求刚要借出的新块意外从空闲队列中淘汰掉自己正要复用的零引用前缀块。

### 3. `Scheduler.update_from_output()` 与资源释放流水线

Worker 执行前向并完成采样后，EngineCore 将 `ModelRunnerOutput` 交回 `Scheduler.update_from_output()` 完成状态清算与块归还：

```mermaid
sequenceDiagram
    participant EC as "EngineCore"
    participant S as "Scheduler"
    participant K as "KVCacheManager / BlockPool"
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
    S->>K: "请求完成且安全时调用 free()"
```

对应的核心源码调用链如下：

```text
Scheduler.update_from_output(scheduler_output, model_runner_output) # vllm/v1/core/sched/scheduler.py:2260–2665
  ├─ [步骤 1] 推进安全释放栅栏并排空延迟操作
  │    └─ 推进 processed fence → _drain_deferred_frees() / _drain_deferred_loads()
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
  │              └─ KVCacheManager.free(req)                 # vllm/v1/core/kv_cache_manager.py:628
  │                   └─ coordinator.free(req_id) → 各组 Manager.free()
  │                        ├─ pop_blocks_for_free()          # 剥离请求块表与前导 null_block
  │                        └─ BlockPool.free_blocks(reversed(blocks))
  │                             └─ 递减 ref_cnt；归零时未缓存块放队列头、已缓存块放队列尾并保留哈希索引
  └─ [步骤 5] 处理 KV 传输完成通知
       └─ _update_from_kv_xfer_finished() → connector.update_connector_output()
            ├─ finished_recving：标记就绪，待下步 _update_waiting_for_remote_kv() 恢复调度
            └─ finished_sending：解除 Connector 源块锁定并释放物理块
```

`BlockPool.free_blocks()` 按**逆序**释放请求的块列表，并将有前缀哈希的零引用块插入空闲队列尾部（无哈希块插入头部优先复用），确保高频共享的早期前缀块最后被淘汰。

### 4. 实例追踪：请求 A 在 Flash 上的三个典型切片

把第二章的调用链代入 Flash 的 `G0`–`G3` 四组管理器，观察三个关键时刻的状态落位：

#### 切片 A：首步 Prefill Chunk `[0, 64)`（无前缀命中）

请求 A（Prompt 长 512）位于 `WAITING` 队列，本步被分块调度 `num_new_tokens=64`（无投机，`draft_slots=0`、`num_lookahead_tokens=0`）：

1. **预算扣减（步骤 3）**：原始 Token 为调度统一单位，`token_budget` 与 `input_budget` 各自扣减 `64`（与层数、组数及 ratio-2 压缩无关）。
2. **`allocate_slots()` 汇总需求（步骤 C–D）**：计算终点与缓存预留边界均为 `64`，四组原有块表为空，经 `HybridKVCacheCoordinator` 汇总后共向共享 `BlockPool` 借出 **6 个物理块**：

| 组 | 借出块数 | 计算依据 | 分配后的 `req_to_blocks["A"]` |
| --- | --- | --- | --- |
| `G0` | 2 块 | $\lceil 64 / 32 \rceil = 2$（20 个偶数层 SWA） | `[1, 2]` |
| `G1` | 2 块 | $\lceil 64 / 32 \rceil = 2$（20 个奇数层 SWA） | `[3, 4]` |
| `G2` | 1 块 | $\lceil 64 / 256 \rceil = 1$（4 份主 latent + 4 份索引 K 共用块 5） | `[5]` |
| `G3` | 1 块 | `CircularBufferManager._claim_ring_block()` 每请求 1 块 | `[6]` |

3. **下发与回填（步骤 4 与 `update_from_output`）**：`SchedulerOutput` 通过 `NewRequestData` 携带 `block_ids=([1, 2], [3, 4], [5], [6])`，并在顶层记录 `num_scheduled_tokens={"A": 64}` 发往 Worker。首步结束时 Prompt 尚未处理完，Worker 侧返回 `sampled_token_ids=[[]]`（详见[Worker 与 ModelRunner 篇第四章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-sampling)），请求 A 留在 `RUNNING` 队列继续推进后续 Chunk。

#### 切片 B：Decode 跨块 `512 → 513`（异构管理器的行为分化） {#slice-b-decode}

请求 A 在前序末块 `[448, 512)` 执行完后已采样得到首个输出 Token `y0`；假定无在途工作，下一步 Decode 将 `y0` 作为位置 `512` 的输入，计算进度由 `512` 推进至 `513`（并在前向后采样 `y1`）。本步 `allocate_slots()` 触发三类管理器截然不同的生命周期动作：

- **`G2`（`FullAttentionManager`）新增 1 块**：$\lceil 512 / 256 \rceil = 2 \to \lceil 513 / 256 \rceil = 3$，跨越原始 Token 边界 512，为全部 8 份源层长历史与索引 K 共同借出第 3 块。
- **`G0`/`G1`（`SlidingWindowManager`）增量回收与续增**：前序按 64 分块推进到 `448` 时，安全跳过边界 `448 - 128 + 1 = 321` 已将早期逻辑块 `0–9` 陆续归还并置为 `null_block`；本步 `remove_skipped_blocks()` 收到 `processed = 512`，将边界推进至 `512 - 128 + 1 = 385`（$\lfloor 385 / 32 \rfloor = 12$），于是把刚滑出窗口的逻辑块 `10–11` 归还 `BlockPool` 并改填 `null_block`，同时为位置 `512` 借出逻辑块 `16`。至此块表共 17 项，前 12 项（`0–11`）累计处于 `null_block` 占位，仅保留覆盖滑动窗口及边缘页的逻辑块 `12–16`（共 5 个真实物理块）。若存在 GPU 在途工作，安全边界需额外扣除 `num_in_flight_tokens`，推迟回收仍可能被读取的旧窗口页。需要留意跨进程同步边界：Scheduler 归还旧块后，`CachedRequestData.new_block_ids` 仅按增量向 Worker 追加本步新增的逻辑块 `16`，无需回传整张含 `null_block` 的块表；Worker 侧在 `BlockTables.gather_block_tables()` 中依据各组滑窗保留长度（`SlidingWindowSpec.num_retained_tokens`）与当前 `num_computed_tokens`，于前向工作块表视图中自行将窗口外前缀项屏蔽为 `null_block`（`0`），避免读取已回收重用的物理块（详见[Worker 与 ModelRunner 篇第二章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-inputs)）。
- **`G3`（`CircularBufferManager`）块数不变**：请求 A 已持有物理块 6，压缩器继续在块内 8 行中循环覆写，块数始终为 1。

#### 切片 C：独立长请求命中 `8192` 前缀与 SWA bounded replay {#slice-c-replay}

请求 A 无前缀命中；另取一条更长的新请求观察 SWA bounded replay。在开启该特性的场景下，`G0`/`G1` 的 `SlidingWindowMLASpec` 声明 `prefix_cacheable=False`、`prefix_replay_tokens=128`，`G3` 的 `CircularBufferSpec` 同样为请求私有；因此步骤 3 的 `get_computed_blocks()` 主要由 `G2` 贡献前缀命中：

1. **长历史命中**：该请求在 `G2` 命中 `H = 8192` 个 Token，锁定 32 个物理块（ratio-2 源层含 4096 条记录，ratio-1 源层含 8192 条记录）。
2. **有界重放回退**：若无外部加载恢复滑窗，`Scheduler._mark_prefix_replay()` 设置 `req.replay_start = 8192 - 128 = 8064`，将计算起点回退 128 个 Token。
3. **混合槽位分配**：`allocate_slots()` 由 `G2` 通过 `touch()` 绑定这 32 个共享物理块，由 `G0`/`G1` 为 `[8064, 8192)` 重放区及后续未命中后缀分配滑窗块，由 `G3` 分配 1 个私有工作块。运行期前向由 Flash 的 `DeepseekV41ModelState` 在重放区屏蔽对共享 `G2` 的重复写入（详见[Worker 与 ModelRunner 篇第二章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-flash-model-state)），从而在复用长历史的同时重建私有 SWA 与压缩器工作状态。

> **与标准模型的对照**：标准 Llama 在切片 A 中仅向唯一组 `G0` 借出 $\lceil 64 / B \rceil$ 块；切片 B 中仅做单调增长、无旧块 `null_block` 替换与环形单块分支；切片 C 中全部 32 层均参与完整前缀命中，命中 `8192` 后直接从 `8192` 继续计算，无需 `replay_start` 回退重放。

---

## 三、进阶运行机制：异步调度、抢占、外部 KV 与投机回滚

第二章覆盖了同步、本地、无投机的核心主干。生产部署中还涉及四项高频进阶机制，它们都在同一套 `Request` 进度账本与 `KVCacheManager` 契约之上扩展，无需改动底层块表模型。

### 1. 异步调度与在途进度保护 {#kv-async-scheduling}

为了掩盖 CPU 调度开销，当 `max_concurrent_batches > 1` 时，`EngineCore.step_with_batch_queue()`（`vllm/v1/engine/core.py:715–828`）允许 CPU 在 GPU 执行批次 $t$ 的同时提前调度批次 $t+1$，把 `(future, scheduler_output, exec_future)` 压入双端队列，按 FIFO 顺序调用 `future.result()` 消费最早完成的结果并回填给 `Scheduler.update_from_output()`。其中，该 `future` 对应的底层执行结果正是 Worker 侧 `GPUModelRunner.sample_tokens()` 返回的 `AsyncOutput`（在 copy stream 上异步搬运采样小张量）：`UniProcExecutor` 在 `AsyncOutputFuture.result()` 内调用 `AsyncOutput.get_output()` 解包出 `ModelRunnerOutput`，`MultiprocExecutor` 则在 Worker 侧 `WorkerProc.enqueue_output()` 先解包再经 RPC 回传（详见[Worker 与 ModelRunner 篇第四章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-sampling)）。

提前调度引入两个需要正交解决的记账问题：

- **长度记账（`AsyncScheduler` 与 `num_output_placeholders`）**：调用 `schedule()` 规划下一步时，批次 $t$ 刚采样的真实 Token ID 尚未回传到 CPU。`AsyncScheduler._update_after_schedule()`（`vllm/v1/core/sched/async_scheduler.py:13–56`）对会产生输出的非 Prefill Chunk 请求递增 `num_output_placeholders`（常规无投机增 1，投机路径另计草稿槽），使下一步缺口公式 `num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 能准确算出增量；GPU 侧则由 `RequestState.last_sampled_tokens` 直接衔接真实 Token ID（见[Worker 与 ModelRunner 篇第四章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-sampling)）。
- **释放安全（`num_in_flight_tokens` 与 deferred free）**：GPU 仍可能正在读取批次 $t$ 所需的历史页面。`num_in_flight_tokens` 约束 `remove_skipped_blocks()` 的安全跳过边界，同时 `_free_blocks()` 在存在未结算在途工作时借助 `pop_blocks_for_free()` 将块暂存至延迟队列，待 `update_from_output()` 推进安全栅栏后由 `_drain_deferred_frees()` 真正归还 `BlockPool`。

### 2. 抢占与前缀恢复

当 `RUNNING` 队列中某请求调用 `allocate_slots()` 返回 `None` 且无可等待的 Connector 释放时，调度器按优先级（最大 `(priority, arrival_time)`）或 FCFS 队尾挑选可立即释放的受害者请求，撤销其本步已排期工作并调用 `_preempt_request()`（`vllm/v1/core/sched/scheduler.py:1799–1843`）：

1. 调用 `_free_request_blocks()` 释放该请求的全部块引用，并清理编码器缓存；
2. 将状态置为 `PREEMPTED`，将 `num_computed_tokens`、草稿与输出占位归零，在途旧输出标记为 `stale` 待结算时丢弃；
3. 将其重新插回 `WAITING` 队首，同时保留完整的 `_all_token_ids`（Prompt + 已接纳输出）。

再次轮到该请求准入时，它沿标准 `WAITING` 路径经 `get_computed_blocks()` 查询本地前缀（及可选外部历史）。由于释放块引用时已缓存前缀块留在空闲队列尾部并保留哈希索引，只要这些块尚未被后续分配淘汰，就能以零重算方式重新绑定恢复；已被淘汰的后缀部分则重新计算，对 Flash 同样按需触发 SWA bounded replay 重建近期窗口。

### 3. 外部 KV 交接：PD 分离与缓存卸载

PD 分离（Prefill 实例向 Decode 实例交接状态）与外部 KV 缓存卸载（GPU 与主机内存或外部存储交换页面）共用同一套 **V1 KV Connector** 框架（`vllm/distributed/kv_transfer/kv_connector/v1/base.py::KVConnectorBase_V1`），由具体后端实现（如 NIXL Connector、`OffloadingConnector`）决定传输介质与粒度。

P 与 D 各自独立管理物理块池，块号仅在本地有效；Connector 负责将源块表中的页面内容搬运到目的块表的对应页面中。完整的跨进程调用链横跨 Scheduler 与 V2 Worker（`vllm/v1/worker/gpu/kv_connector.py::ActiveKVConnector`）：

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
  ├─ kv_connector.pre_forward(scheduler_output, input_batch)
  │    ├─ handle_preemptions() → bind_connector_metadata()
  │    └─ 若 has_sync_kv_loads：立即调用 _start_load_kv() 启动同步加载
  ├─ 模型前向（注意力层装饰器 vllm/model_executor/layers/attention/kv_transfer_utils.py）
  │    └─ wait_for_layer_load() → Attention 计算 → save_kv_layer()
  ├─ kv_connector.finish_forward()
  └─ kv_connector.post_forward()
       ├─ 若存在挂起的异步加载：在此启动 _start_load_kv()
       ├─ wait_for_save()（非延迟路径）→ get_transfer_results() 组装 KVConnectorOutput
       └─ clear_connector_metadata()（延迟路径延后至 finalize_step()）

[Scheduler 侧：失败处理、延迟释放与接收完成通知]
Scheduler.update_from_output()
  ├─ 主循环前处理加载失败（独立于完成通知分支）：
  │    ├─ kv_connector_output.failed_recving → _handle_failed_recving()
  │    │    └─ 按 kv_load_failure_policy 报错（默认 fail）或清零进度重算（recompute）
  │    └─ kv_connector_output.invalid_block_ids → _handle_invalid_blocks()（单组/扁平块 ID 路径）
  ├─ 请求结束时：_connector_finished()
  │    └─ 单组调用 request_finished()；混合多组（SupportsHMA）调用 request_finished_all_groups()
  │       若后端需异步发送完再释放，则返回延迟标记，待 finished_sending 到达后再归还源块
  └─ 步尾完成通知：_update_from_kv_xfer_finished() → connector.update_connector_output(kv_connector_output)
       ├─ finished_recving：标记就绪；下次 schedule() 在 _update_waiting_for_remote_kv() 中登记缓存块、
       │    按 get_loaded_kv_cache_group_ids() 判断是否仍需 SWA bounded replay，再转回 WAITING/PREEMPTED
       └─ finished_sending：解除源块锁定并归还 BlockPool
```

在 Flash 这类多缓存组（HMA）模型上接入外部 KV Connector 时，有两个必须满足的契约边界：

- **按组声明恢复范围**：Scheduler 通过 `_load_restores_replay_window()` 比对重放组 ID 与 `connector.get_loaded_kv_cache_group_ids()`；若外部传输仅搬运了 `G2` 长历史，接收完成后仍自动触发 128 Token 的 SWA bounded replay 重建 `G0`/`G1` 与 `G3`。
- **请求级失败上报与多组释放接口**：多组布局要求 Connector 实现 `SupportsHMA.request_finished_all_groups()`，并在加载异常时通过 `KVConnectorOutput.failed_recving` 按请求上报失败（基线拒绝多组路径使用扁平的 `invalid_block_ids`）。

### 4. 投机解码的 Lookahead 预留与回滚

开启投机解码时，单步中主模型验证 $K$ 个草稿后可能紧接着继续生成下一轮草稿，由此在调度侧引入两项不同维度的预留与回滚逻辑：

- **输入容量 vs 缓存容量**：`draft_slots` 从 `input_budget` 中预留 ModelRunner 输入缓冲区位置；`num_lookahead_tokens` 传入 `allocate_slots()`，扩大缓存预留边界 `min(本步终点 + Lookahead, max_model_len)`，确保草稿写入路径已有物理块可用。
- **拒绝回滚**：若验证 $K$ 个草稿仅接受 $M$ 个，`update_from_output()` 从 `num_computed_tokens` 与输出占位中扣回 $K - M$ 个进度。全量历史组已分配的物理块保留供下一步覆写，无需立即退块。
- **对 Flash 的配置影响**：开启投机（如 DSpark）时，压缩器环形工作行数按 `max(8, next_power_of_two(num_speculative_tokens + 2))` 增长，同时草稿解码阶段会额外申报 3 份 `SlidingWindowMLASpec`，物理块步幅与分组结果需按实际投机配置重新规划。

---

## 四、架构设计总结与源码导航

回顾运行期调度与缓存管理全链路，vLLM V1 应对异构缓存模型的核心手段在于**窄接口解耦**：静态规格申报与分组打包在[启动篇第三、四章]({% link _drafts/vllm_v1_startup.md %}#startup-kv-planning)收口为 `scheduler_kv_cache_config`，进入运行期后，调度器只认原始 Token 进度与请求块号，所有模型特有缓存行为经由管理器注册表、前缀重放契约与 Connector 接口吸收。

| 运行期模型或部署差异类型 | 对应的 vLLM 扩展点 | 调度器通用层看到的抽象 | DeepSeek-V4.1-Flash-1017 实例 |
| --- | --- | --- | --- |
| 不同的缓存淘汰、前缀命中或私有块生命周期 | `KVCacheSpecRegistry` + `SingleTypeKVCacheManager` 子类（扩展点 A） | 统一的 `get_num_blocks_to_allocate()` / `remove_skipped_blocks()` / `allocate_new_blocks()` | `SlidingWindowManager`（`G0`/`G1`）、`FullAttentionManager`（`G2`）、`CircularBufferManager`（`G3`） |
| 共享长历史与私有滑窗混合的前缀复用 | `prefix_cacheable`、`prefix_replay_tokens` 与 `_mark_prefix_replay()`（扩展点 B） | `NewRequestData.replay_start` 与统一重算区间 | 命中 `G2` 长历史后回退 128 Token 重放重建 `G0`/`G1` 与 `G3` |
| 外部 KV 传输（PD 分离 / 主机与外部存储卸载） | `KVConnectorBase_V1` + `SupportsHMA` + V2 `ActiveKVConnector`（扩展点 B） | `WAITING_FOR_REMOTE_KVS`、`KVConnectorMetadata` 与 `KVConnectorOutput` | 通过 `get_loaded_kv_cache_group_ids()` 判定窗口是否需重放，`failed_recving` 上报异常 |

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| 规格映射与管理器注册表 | `vllm/v1/kv_cache_spec_registry.py::KVCacheSpecRegistry`（静态规格定义、分组与张量规划入口见[启动篇源码导航]({% link _drafts/vllm_v1_startup.md %}#源码导航)） |
| 管理器、协调器与块池 | `vllm/v1/core/kv_cache_manager.py::KVCacheManager`；`vllm/v1/core/kv_cache_coordinator.py::HybridKVCacheCoordinator`；`vllm/v1/core/single_type_kv_cache_manager.py`；`vllm/v1/core/block_pool.py::BlockPool`；`vllm/v1/core/kv_cache_utils.py::{KVCacheBlock,hash_block_tokens}` |
| 请求状态、调度主循环与异步调度 | `vllm/v1/request.py::Request`；`vllm/v1/core/sched/output.py::SchedulerOutput`；`vllm/v1/core/sched/scheduler.py::Scheduler`；`vllm/v1/core/sched/async_scheduler.py::AsyncScheduler`；`vllm/v1/engine/core.py::{step,step_with_batch_queue}()` |
| 外部 KV Connector | `vllm/distributed/kv_transfer/kv_connector/v1/base.py::KVConnectorBase_V1`；`vllm/v1/worker/gpu/kv_connector.py::ActiveKVConnector`；`vllm/model_executor/layers/attention/kv_transfer_utils.py`；`vllm/v1/outputs.py::KVConnectorOutput` |

<details markdown="1">
<summary>运行期排查边界与源码跟读建议</summary>

**运行期核对边界**：
- **物理记录宽度与块步幅随配置重算**：不同硬件与注意力后端下的记录宽度与页对齐规则见[启动篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-flash-four-groups)；切换后端、dtype 或开启投机解码时，`G0`–`G3` 的规划结果会重新生成。
- **非块池管理的缓冲**：candidate/top-k 临时工作区不生成 `KVCacheSpec` 或 Manager；视觉编码器缓存走独立的编码器缓存预算与管理路径。
- **并行共享约束**：PP 切分需保证非源消费层与其 KV / Indexer K 源层位于同一 PP rank。
- **排查证据链**：定位容量不足或前缀命中异常时，按“`scheduler_kv_cache_config` 分组 → 各组 Manager 的 `req_to_blocks` → `BlockPool` 空闲队列与哈希映射 → `Scheduler.schedule()` 预算与 `num_in_flight_tokens`”顺序核查。

**初次跟读源码的三项切入任务**：
1. 在 `Scheduler.schedule()` 中定位请求 A 从 `WAITING` 准入 `RUNNING` 的分支，对照两本执行预算扣减与 `_update_after_schedule()` 中 `num_computed_tokens` 的提前推进。
2. 沿 `KVCacheManager.allocate_slots()` 追到 `HybridKVCacheCoordinator` 与四个 `SingleTypeKVCacheManager`，复算 A 首步 6 块需求并观察 `req_to_blocks` 更新。
3. 在 `BlockPool.free_blocks()` 与 `get_new_blocks()` 中追踪零引用缓存块如何保留前缀哈希，以及在被重新借用时如何清除旧索引。

</details>

### 系列前后衔接

- [启动与模型抽象]({% link _drafts/vllm_v1_startup.md %})：本文消费的 4 组 `scheduler_kv_cache_config` 与统一 `num_blocks` 的静态规划过程，以及 Worker 侧如何分配显存并反向绑定至 51 个持有者模块。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：承接本文产出的 `SchedulerOutput`（请求 A 推进 64 Token 与四组块号 `[1,2]`、`[3,4]`、`[5]`、`[6]`），追踪 V2 Runner 如何组织 GPU 输入、执行 Flash 40 层前向与采样并异步回传 `ModelRunnerOutput`。
- [请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})：串联 Frontend、EngineCore、Scheduler 与 Worker 的端到端流式生成主线。
