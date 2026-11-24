---
layout: post
title: "vLLM V1 架构与实现：KV Cache 管理与核心算法"
tags: llm vllm architecture distributed-systems memory-management
date: 2026-11-23
update: 2026-11-24
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm (baseline: 0c81a0371) -->

## 整体抽象与控制面接口边界

[启动与模型抽象篇]({% link _drafts/vllm_v1_startup.md %}#startup-state-layer)完成了模型模块树构建、`KVCacheSpec` 收集、分组规划、跨 Worker 统一 `num_blocks` 计算及物理显存张量绑定，向 EngineCore 交付精简后的 `scheduler_kv_cache_config`。本文承接这一静态规划产物，完整展开 vLLM V1 控制面 KV Cache 管理系统的**对象模型、逻辑寻址、接口、核心算法不变量与关键函数调用链**，并介绍[调度器与单步执行闭环篇]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})用到的 `KVCacheManager` 请求级接口。

在 EngineCore 控制面中，调度器只以原始 Token 进度推进请求并通过 `KVCacheManager` 接口管理显存块；不同注意力与状态空间架构的生命周期差异、前缀哈希索引、写时拷贝以及物理块所有权全部收口在四层内部抽象之下：

```mermaid
flowchart TD
    Cfg["scheduler_kv_cache_config<br/>(启动期分组与统一 num_blocks)"] --> Mgr["KVCacheManager<br/>(准入水位、预留块、allocate_slots 五步编排与事件汇集)"]
    Sched["Scheduler"] -->|"请求级接口<br/>get_computed_blocks / allocate_slots / free"| Mgr
    Mgr --> Coord["KVCacheCoordinator<br/>(Unitary / Hybrid 多组前缀收敛与防自驱逐)"]
    Coord --> STM["SingleTypeKVCacheManager 子类<br/>(Full / SWA / Mamba / Circular / HiSparse)"]
    STM -->|"块号借还与前缀哈希索引"| Pool["BlockPool<br/>(KVCacheBlock / FreeKVCacheBlockQueue / BlockHashToBlockMap)"]
    Pool -.->|"跨 Worker 统一 block_id 约定"| Worker["Worker：已绑定物理显存张量视图"]
```

本文源码基线与系列其余文章保持一致，为 vLLM 提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)。文中穿插的异构缓存实例沿用 **DeepSeek-V4.1-Flash-1017**（SM100 FlashMLA MXFP8 packed 路径、`PP=PCP=DCP=1`、开启混合缓存管理与前缀缓存），其启动期规划已将 51 份 `KVCacheSpec` 归并成 `G0`–`G3` 四个共享块池缓存组（统一物理块步幅 `422,400 B`，详细字节复算见[启动篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-flash-four-groups)）：

| 组简称 | 包含的层缓存成员 | 逻辑块跨度 | 实例化 Manager |
| --- | --- | --- | --- |
| `G0` | 20 个偶数层的 SWA（`.swa_cache`） | 32 Token（滑窗 128） | `manager_g0`（`SlidingWindowManager`） |
| `G1` | 20 个奇数层的 SWA（`.swa_cache`） | 32 Token（滑窗 128） | `manager_g1`（`SlidingWindowManager`） |
| `G2` | 源层 `2/8/14/20` 的 4 份主 latent + 4 份索引 K | 256 Token（层 2/8/14 压缩比 2，层 20 为 1） | `manager_g2`（`FullAttentionManager`） |
| `G3` | 源层 `2/8/14` 的 3 份压缩器工作环 | 8 工作行/请求 | `manager_g3`（`CircularBufferManager`） |

---

## 一、运行期缓存对象、逻辑寻址与 `KVCacheManager` 契约 {#kv-runtime-objects}

承接 `scheduler_kv_cache_config` 后，控制面首先确立“逻辑块表 → 物理块号 → 页内记录号”的寻址契约，实例化共享 `BlockPool`、多组协调器与各组专用 Manager，并对外提供统一的请求级缓存契约。

### 1. 逻辑块表与压缩寻址契约 {#kv-block-table}

Token、state、page、group 与物理块的静态粒度定义以及物理显存字节偏移公式见[启动与模型抽象篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-kv-granularity)。运行期中，每个请求在每个缓存组（`kv_cache_group_id`）内由对应 Manager 维护一张逻辑块表 `block_table = req_to_blocks[req_id]`，按逻辑块下标映射到 `BlockPool` 中的物理块 `KVCacheBlock`（持有整数 `block_id`）：

- **正常活跃区间**：逻辑块与物理块一一对应；
- **前缀共享**：多个拥有相同前缀哈希的请求同时引用同一个 `block_id`（`ref_cnt > 1`）；
- **历史跳过或未常驻槽位**：滑窗淘汰的旧块、Mamba 被跳过的前导位置以及稀疏未常驻页，在逻辑块表中改写为保留哨兵 `null_block`（`block_id=0`）占位，原物理块归还池中，逻辑块下标保持连续不变。

由此，任意一次历史缓存逻辑寻址由三个输入唯一确定——**请求标识 `req_id`、缓存模块、原始 Token 位置 `pos`**：缓存模块确定所属缓存组 `kv_cache_group_id`，`req_id` 定位该组的块表 `block_table`，在逻辑块跨度 `block_size` 与压缩比 `tokens_per_state` 下：

```python
block_idx = pos // block_size              # 逻辑块号
block_id = block_table[block_idx].block_id # 物理块号
block_offset = pos % block_size            # 块内 Token 偏移
state_idx = block_offset // tokens_per_state  # 物理块内对应层页面中的记录号
```

环形工作状态（`CircularBufferSpec`）按独立规则访问：每请求在该组恒定持有一块，在块内按固定工作行数循环覆写。

### 2. 核心数据结构、四层分工与实例化调用链

控制面以 `KVCacheBlock` 与 `BlockPool` 作为底层元数据承载，其上依次叠加专用 Manager、多组协调器与顶层 `KVCacheManager`：

```python
# vllm/v1/core/kv_cache_utils.py（精简核心槽位）
class KVCacheBlock:
    block_id: int                      # 物理块唯一编号（0 号固定为 null_block）
    ref_cnt: int                       # 当前活跃请求引用数；归零后回归空闲队列
    _block_hash: BlockHash | None      # 主前缀内容哈希（含前块哈希与当前块 Token）
    _block_hash_num_tokens: int        # 主哈希覆盖的累计 Token 边界
    prev_free_block: KVCacheBlock | None
    next_free_block: KVCacheBlock | None
    is_null: bool                      # 是否为占位空块
```

```python
# vllm/v1/core/block_pool.py（精简核心字段）
class BlockPool:
    num_gpu_blocks: int                # 物理块总数（含 1 个保留的 null_block）
    blocks: list[KVCacheBlock]         # 全量块元数据表，按 block_id 索引
    free_block_queue: FreeKVCacheBlockQueue        # 双向链表维护零引用可借块
    cached_block_hash_to_block: BlockHashToBlockMap # 前缀哈希 → 物理块查找表
    cached_block_hashes_by_block: dict[int, ...]   # 块淘汰或升级时反向清理 alias 哈希
    null_block: KVCacheBlock           # 滑窗/跳过/未常驻专用占位块
```

四层核心类与注册表的职责分工如下：

| 类 / 模块 | 源码位置 | 核心状态与职责 |
| --- | --- | --- |
| `KVCacheManager` | `vllm/v1/core/kv_cache_manager.py` | 持有 `coordinator`、`block_pool`、`watermark_blocks`、`prefix_cache_stats`；提供请求级查前缀、五步分配、释放与事件收集入口 |
| `KVCacheCoordinator`（`Unitary` / `Hybrid` / `NoPrefixCache`） | `vllm/v1/core/kv_cache_coordinator.py` | 由 `get_kv_cache_coordinator()` 按组数与前缀缓存开关选用；持有全部 `single_type_managers`，负责多组前缀命中不动点收敛与两阶段防自驱逐分配 |
| `SingleTypeKVCacheManager` 子类 | `vllm/v1/core/single_type_kv_cache_manager.py` | 每组独立实例化；持有该组的 `req_to_blocks: defaultdict[str, list[KVCacheBlock]]`、`num_cached_block`、`kv_cache_group_id` 与共享 `block_pool` 引用，吸收各架构的命中、淘汰与 CoW 策略 |
| `KVCacheSpecRegistry` | `vllm/v1/kv_cache_spec_registry.py` | 维护 `KVCacheSpec` 子类到 `manager_class` 与 `uniform_type_base_spec` 的映射；工厂 `get_manager_for_kv_cache_spec()` 优先按组 `role` 覆写、再沿 Python MRO 解析具体 Manager 类 |
| `BlockPool` | `vllm/v1/core/block_pool.py` | 全实例共享的物理块分配器（Host 分层卸载或 `HiSparse` 额外拥有独立 CPU `BlockPool`）；管理块引用计数、双端空闲队列与前缀哈希表 |

`EngineCore.__init__()` 将启动期生成的 `scheduler_kv_cache_config` 作为 `kv_cache_config` 传给调度器，同时传入调度块长和哈希块长（`vllm/v1/engine/core.py:183–195`）。下面只列出 `Scheduler.__init__()` 中与 KV Cache 管理器装配相关的步骤：

```text
Scheduler.__init__()                                          # sched/scheduler.py:87
  ├─ 若配置了 KV 传输，调用 KVConnectorFactory.create_connector()  # :179
  ├─ KVCacheManager(kv_cache_config, ..., pcp_world_size=1)      # sched/scheduler.py:351
  │    ├─ get_kv_cache_coordinator(kv_cache_config, ...)         # kv_cache_manager.py:168
  │    │    └─ 构造选定的协调器子类                              # kv_cache_coordinator.py:990
  │    │         （禁用前缀缓存 → KVCacheCoordinatorNoPrefixCache；
  │    │           启用且恰有一组 → UnitaryKVCacheCoordinator；
  │    │           其余情况 → HybridKVCacheCoordinator）
  │    │         ├─ super().__init__() → KVCacheCoordinator.__init__()
  │    │         │    ├─ BlockPool(num_gpu_blocks=kv_cache_config.num_blocks, ...)  # :120
  │    │         │    └─ 遍历缓存组，构建 single_type_managers                     # :161
  │    │         │         └─ get_manager_for_kv_cache_spec(...)  # single_type_kv_cache_manager.py:2608
  │    │         │              （传入组规格、group.role 与共享 block_pool）
  │    │         │              ├─ KVCacheSpecRegistry.get_manager_class(spec, role)
  │    │         │              │    （优先查组角色，未匹配则沿规格类的 MRO 查找）
  │    │         │              ├─ 为支持回收的指定规格计算每请求准入块数上限
  │    │         │              └─ manager_class(spec, **kwargs)
  │    │         └─ Hybrid 分支：初始化命中对齐，调用 verify_and_split_kv_cache_groups()  # :703–706
  │    ├─ self.block_pool = self.coordinator.block_pool          # kv_cache_manager.py:199
  │    └─ self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)  # :210
  ├─ 按各组块长计算 _spec_decode_step_blocks，跳过 Mamba 组          # sched/scheduler.py:377
  └─ 如已创建 Connector，调用 connector.bind_kv_cache_manager()    # :384
```

共享 GPU 块池和各组 Manager 都在协调器基类中创建。协调器构造完成后，`KVCacheManager` 保存同一个块池的引用，再根据配置计算准入水位。

### 3. 实例追踪：Flash 四组管理器实例化与 `pos=300` 查块表示例 {#flash-four-groups}

沿上述装配流程承接 Flash 的四组配置（示例设启动期规划出 `num_blocks=1024`，则 `block_id=0` 保留给 `null_block`，其余 `1..1023` 进入 `BlockPool.free_block_queue`）：

1. **多组管理器实例化**：`HybridKVCacheCoordinator` 依据 `G0`–`G3` 各自的代表规格，经 `KVCacheSpecRegistry` 分别实例化 `manager_g0`、`manager_g1`（`SlidingWindowManager`）、`manager_g2`（`FullAttentionManager`）与 `manager_g3`（`CircularBufferManager`）。四个管理器各自维护所有请求在本组的 `req_to_blocks`，共同向同一 `BlockPool` 借还整数块号。
2. **跨组跨压缩比查块表示例**：以请求 A 在 `G2` 块表为 `[5, 9]`、访问原始位置 `pos=300` 为例，按逻辑寻址计算分别落位到不同层缓存的页内记录：
   - **第 2 层主 latent**（属 `G2`、`block_size=256`、`tokens_per_state=2`）：`block_idx = 300 // 256 = 1` → 查 `G2` 块表得 `block_id = 9` → `block_offset = 300 % 256 = 44` → `state_idx = 44 // 2 = 22`，定位物理块 `9` 中第 2 层主 latent 页的第 `22` 条记录；
   - **第 20 层主 latent**（属 `G2`、`block_size=256`、`tokens_per_state=1`）：同样命中物理块 `9`，访问第 20 层页面中的第 `44` 条记录；
   - **第 2 层 SWA**（属 `G0`、`block_size=32`、`tokens_per_state=1`）：查 `G0` 块表第 `300 // 32 = 9` 项，页内记录号为 `300 % 32 = 12`（受 128 滑窗保留范围约束）。

> **与标准模型的对照**：一个 32 层的标准 Llama 模型启动期仅规划出 1 个缓存组，`get_kv_cache_coordinator()` 相应创建 `UnitaryKVCacheCoordinator`、1 个 `FullAttentionManager` 与 1 个 `BlockPool`，所有层共用同一张块表且 `tokens_per_state=1`。

### 4. `KVCacheManager` 接口与核心入口调用链

调度器与外部运维控制面仅通过 `KVCacheManager`（`vllm/v1/core/kv_cache_manager.py`）暴露的请求级契约操纵全部缓存资源：

| 接口方法 | 核心语义与边界 |
| --- | --- |
| `get_computed_blocks(request)` | 在本地块池中查询请求可复用的最长合法前缀块列表、命中 Token 数及 `shared_prefix_boundary`；最多匹配至 `num_tokens - 1` 以保留末 Token 产出 logits |
| `allocate_slots(request, num_new_tokens, ...)` | 按本步计算终点与可选 Lookahead 汇总各组增量需求，执行安全跳过回收与容量/水位/预留检查；成功则锁定复用块、借出新块并可选登记前缀哈希，容量不足返回 `None` |
| `free(request)` | 立即释放请求的各组块表与块引用，按逆序归还 `BlockPool` |
| `pop_blocks_for_free(request)` | 从各组 Manager 剥离请求块表与元数据，同时保持物理块引用计数不变，返回块列表供调度器延后至安全步序再释放 |
| `evict_blocks(block_ids)` | 仅从前缀哈希索引中移除指定物理块的缓存记录并发出移除事件，保持引用计数、空闲队列位置与显存内容不变（可作用于仍在使用的块） |
| `reset_prefix_cache()` | 在独立块池仅剩 `null_block` 占用时清空全部前缀哈希索引与指标，并发出 `AllBlocksCleared` 事件 |
| `take_events()` / `take_kv_cache_block_copies()` / `take_new_block_ids()` / `take_boundary_state_offloads()` | 排空本步累积的 KV 事件、CoW 物理块拷贝对、需清零的新块 ID 以及 Mamba 边界状态卸载清单，交由调度器打包进 `SchedulerOutput` 或事件流 |

三大核心入口 `get_computed_blocks()`、`allocate_slots()` 与 `free()` 向下串起协调器、各组 Manager 与共享块池：

```text
[1] 前缀查询入口
KVCacheManager.get_computed_blocks(request, max_cache_hit_length)  # kv_cache_manager.py:266
  ├─ prefix_cache_lookup_enabled(request)                          # 禁用 APC 或跳过读缓存直接返空
  ├─ request.get_max_cache_hit_length(max_cache_hit_length)        # 封顶于 num_tokens - 1
  ├─ coordinator.find_longest_cache_hit(block_hashes, max_hit)     # 多组不动点收敛（见第四章）
  └─ [若 report_mode == "full"] coordinator.emit_cached_block_events()

[2] 五步槽位分配总控
KVCacheManager.allocate_slots(request, num_new_tokens, ...)        # kv_cache_manager.py:379
  ├─ [A] 计算边界与全量预检：
  │      num_local_computed = request.num_computed_tokens + num_new_computed_tokens
  │      total_computed = min(num_local_computed + num_external_computed_tokens, max_model_len)
  │      num_tokens_need_slot = min(total_computed + num_new_tokens + num_lookahead_tokens, max_model_len)
  │      （开启 full_sequence_must_fit 时先试算整条序列需求，不足即返回 None）
  ├─ [B] 安全回收窗口外旧块：
  │      coordinator.remove_skipped_blocks(req_id, max(0, total_computed - num_in_flight_tokens), ...)
  │        └─ SlidingWindowManager / RSWAManager / MambaManager 等将安全边界外整块换为 null_block 并归还
  ├─ [C] 汇总增量需求并校验共享池容量：
  │      num_blocks_to_allocate = coordinator.get_num_blocks_to_allocate(...)
  │      available_blocks = block_pool.get_num_free_blocks() - reserved_blocks
  │      若 num_blocks_to_allocate + watermark_blocks > available_blocks → 返回 None
  ├─ [D] 两阶段锁定复用块 + 借出新块（防自驱逐，见第二章第 3 节）：
  │      ├─ coordinator.allocate_new_computed_blocks()
  │      │    ├─ 阶段 1：全组 add_local_computed_blocks() → BlockPool.touch()
  │      │    └─ 阶段 2：全组 allocate_external_computed_blocks() → BlockPool.get_new_blocks()
  │      └─ coordinator.allocate_new_blocks(req_id, num_tokens_need_slot)
  │           └─ 各组 allocate_new_blocks() → BlockPool.get_new_blocks() [+ CoW 重定向]
  └─ [E] 登记前缀哈希（delay_cache_blocks=True 时推迟）：
         coordinator.cache_blocks(request, min(total_computed + num_new_tokens, request.num_tokens))
           └─ 各组 cache_blocks() → BlockPool.cache_full_blocks() / cache_partial_block()

[3] 立即释放与延迟释放剥离入口
KVCacheManager.free(request)                                       # kv_cache_manager.py:628
  └─ coordinator.free(req_id) → 各组 Manager.free()
       ├─ pop_blocks_for_free(req_id)                              # 剥离块表、跳过 null_block、清理缓存进度
       └─ BlockPool.free_blocks(reversed(blocks))                  # 逆序减引用并分流回空闲队列
KVCacheManager.pop_blocks_for_free(request)                        # kv_cache_manager.py:659
  └─ coordinator.pop_blocks_for_free(req_id)                       # 仅剥离块表，物理块留待步序栅栏后归还
```

步骤 B 在步骤 C 容量检查之前执行，目的是先把安全滑窗外已无用的历史块归还 `BlockPool` 腾出配额；因此当步骤 C 因容量不足返回 `None` 时，本请求不会新增任何绑定块，而此前超出滑窗边界的旧块可能已先一步归还块池。

### 5. 端到端读—写路径总览 {#kv-rw-overview}

上述接口在运行期并非孤立调用，而是由四层控制面共同拼出**前缀读路径**、**槽位与缓存写路径**以及**跨请求反馈闭环**。当前 vLLM V1 生产部署中，主流纯注意力 / MLA 与 Full + SWA 混合模型均沿**标准整块主干**运行（命中边界对齐 `scheduler_block_size`）；仅当模型含 `MambaSpec`（`align` 模式）且配置了更细 `hash_block_size` 时，才激活 Partial Block Caching 与 CoW 扩展分支。

```mermaid
flowchart TB
    subgraph Read["前缀读路径 (Prefix Read Path)"]
        direction LR
        R1["Request.block_hashes<br/>链式哈希 + extra_keys (3.1)"] --> R2["get_computed_blocks()<br/>封顶 num_tokens - 1 (1.4)"]
        R2 --> R3["Coordinator.find_longest_cache_hit()<br/>多组不动点收敛 + 各组查表 (4.2 / 4.3)"]
        R3 --> R4["allocate_slots 步骤 D<br/>两阶段 touch() 防自驱逐 (2.3)"]
    end

    subgraph Write["槽位分配与缓存写路径 (Slot & Cache Write Path)"]
        direction LR
        W1["allocate_slots 步骤 B/C<br/>安全回收旧块 + 容量/水位校验 (2.4 / 4.3)"] --> W2["allocate_slots 步骤 D<br/>BlockPool 队头借新块 (2.2)"]
        W2 --> W3["allocate_slots 步骤 E<br/>reachable_block_mask() 过滤 (4.2)"]
        W3 --> W4["BlockHashToBlockMap 登记<br/>满块写入正向索引 (3.2)"]
        W4 --> W5["free_blocks() 逆序归还<br/>无哈希进队头 LIFO / 已缓存进队尾 LRU (2.2)"]
    end

    Ext["细粒度扩展分支 (3.3)<br/>仅 Mamba align + 细粒度启用:<br/>块内逆序探测 + 消费端/生产端 CoW"]

    R3 -.->|"输出 (hit_blocks, L*)"| W1
    R3 -.->|"num_uncached > 0:<br/>回传 shared_prefix_boundary (4.2)"| W3
    W5 -.->|"已缓存块驻留 LRU 队尾<br/>供后续请求零拷贝复活"| R3
    R4 -.->|"部分尾块命中"| Ext
    Ext -.->|"块内尾边界登记与拷贝"| W4
```

下表将端到端路径拆解为五个连续阶段，对应后文二至四章的展开位置：

| 路径阶段 | 关键入口与数据结构 | 核心约束与不变量 | 对应展开章节 |
| --- | --- | --- | --- |
| **读 1：块哈希构造** | `Request.block_hashes`、`hash_block_tokens()` | 链式哈希 + 多维 `extra_keys`（LoRA、多模态偏移、租户盐值、lookahead）隔离语义 | 第三章 3.1 |
| **读 2：前缀查表与多组收敛** | `get_computed_blocks()` → `find_longest_cache_hit()` | 单组直接查 `BlockHashToBlockMap`；多组沿 `alignment_tokens` 做单调递减不动点收敛，产出统一 `hit_length` 与 `shared_prefix_boundary` | 第三章 3.2、第四章 4.2 / 4.3 |
| **读 3 / 写 1：回收、准入与锁定** | `allocate_slots()` 步骤 B、C、D（阶段 1） | 先回收安全边界外历史块腾配额，再校验水位/预留；全组先 `touch()` 锁定本地命中块，防止后继借块自驱逐 | 第二章 2.3 / 2.4、第四章 4.1 |
| **写 2：借新块与选择性登记** | `allocate_slots()` 步骤 D（阶段 2）、E → `cache_blocks()` | 队头借出物理块；经 `reachable_block_mask()` 过滤不可达中间块并补录 `replay_boundaries` 与 `shared_prefix_boundary` | 第二章 2.2、第三章 3.2、第四章 4.2 |
| **写 3：释放分流与反馈闭环** | `free()` / `pop_blocks_for_free()` → `BlockPool.free_blocks()` | 逆序归还保护公共前缀；无哈希块回队头 LIFO 速收，已缓存块入队尾 LRU 等待后续读路径复活 | 第二章 2.1 / 2.2 |

后文第二章先向下夯实 `BlockPool` 的物理块状态机与双端队列底座，第三章展开链式哈希、索引及细粒度 Partial Block / CoW 扩展，第四章聚焦多组异构场景下的收敛算法、稀疏掩码与专用 Manager 策略，第五章将整套逻辑映射扩展到分布式并行拓扑。

---

## 二、物理块池与生命周期管理 {#kv-block-pool}

`BlockPool`（`vllm/v1/core/block_pool.py`）是全实例共享的物理块分配器。启动期规划得到的统一块数 `num_gpu_blocks`（来自 `kv_cache_config.num_blocks`）中，`block_id = 0` 固定保留给哨兵块 `null_block`，其余 `1 .. num_gpu_blocks - 1` 共 `num_gpu_blocks - 1` 个块参与实际分配与复用。

### 1. 块状态机与 `null_block` 哨兵

每个物理块由 `KVCacheBlock` 描述。物理块在运行期只处于三种合法状态之一（`null_block` 游离于状态机之外，永远不参与引用计数、空闲链表与前缀哈希）：

```mermaid
flowchart LR
    Init(["初始化<br/>1..num_gpu_blocks-1 入队头"]) --> FU["FreeUnhashed<br/>ref_cnt = 0，无哈希<br/>位于空闲队列头"]
    FU -->|"get_new_blocks()<br/>ref_cnt: 0 → 1"| A["Active<br/>ref_cnt ≥ 1，占用中<br/>共享命中 touch(): ref_cnt += 1"]
    A -->|"free_blocks() 归零无哈希<br/>插至队头 (LIFO)"| FU
    A -->|"free_blocks() 归零带哈希<br/>插至队尾 (LRU)"| FC["FreeCached<br/>ref_cnt = 0，带哈希<br/>位于空闲队列尾"]
    FC -->|"touch() 摘链复活<br/>或 get_new_blocks() 淘汰清哈希<br/>(ref_cnt: 0 → 1)"| A
```

系统围绕 `KVCacheBlock` 维护三条核心不变量：

1. **队列互斥不变量**：一个普通块位于 `FreeKVCacheBlockQueue` 中，当且仅当 `ref_cnt == 0`。
2. **可写性判定不变量**：`is_block_writable(block)` 成立的充要条件为“非 `null_block`、独占引用（`ref_cnt == 1`）且尚未登记主前缀哈希”。一旦块被写入前缀索引或被多个请求共享，直接原地覆写即被禁止（详见第三章 CoW）。
3. **哨兵占位不变量**：滑窗淘汰的历史块、Mamba 被跳过的前导位置以及稀疏未常驻页均以 `null_block` 填槽，逻辑块下标保持连续而不占用可分配配额。

### 2. 空闲队列、双端淘汰算法与借还调用链

`FreeKVCacheBlockQueue`（`vllm/v1/core/kv_cache_utils.py`）以带头尾哨兵节点的双向链表组织所有零引用块，支持已知节点的 $O(1)$ 摘除，以及按批次顺序执行的 `popleft_n`、`prepend_n` 与 `append_n`。

`BlockPool` 将“快速回收无用块”与“尽量留住高频前缀块”统一在一条双向队列上：

- **分配方向固定从队头取**：`get_new_blocks(num_blocks)` 总是从队列头部弹出 `num_blocks` 个块。若弹出块带有旧前缀哈希，系统先触发其重用回调（如 `unpin_blocks` 登记的 `on_reuse`），再清除其在哈希索引中的所有条目，最后断言 `ref_cnt == 0` 并置为 `1`。
- **归还方向按是否有哈希分流**：`free_blocks(ordered_blocks)` 逐块递减 `ref_cnt`，仅收集引用数由 `1` 降为 `0` 的块：
  - **无哈希块（或禁用前缀缓存）**：成批插入**队列头部**（批次间呈 LIFO 行为），保证没有复用价值的脏块或未满尾块最先被下一轮分配回收；
  - **已缓存前缀块**：成批插入**队列尾部**（近似 LRU 行为），在显存充裕时保留哈希映射等待后续请求以 `touch()` 零拷贝复活。
- **逆序归还保护公共前缀**：当请求释放块表 $[b_0, b_1, \dots, b_{k-1}]$ 时，各组 Manager 将 `reversed(blocks)` 传入 `free_blocks()`，即按 $b_{k-1} \to \dots \to b_0$ 顺序追加至队列尾部。由此，**越靠近序列尾部的私有或长后缀块越靠近队头、越早被淘汰，而最靠近序列开头的系统提示词与公共前缀块落在队尾、最后被淘汰**。

```text
空闲队列（从左向右分配）：
  Head ──► [无哈希块: 优先复用] ──► [已缓存尾块 b_{k-1}] ──► ... ──► [已缓存首块 b_0: 最后淘汰] ──► Tail
             ▲ prepend_n                                           ▲ append_n (reversed)
             └── free_blocks(无哈希)                               └── free_blocks(有哈希)
```

对应的借块、复活与归还调用链如下：

```text
BlockPool.get_new_blocks(num_blocks)                         # block_pool.py:706
  ├─ free_block_queue.popleft_n(num_blocks)                  # 从队头批量弹出零引用块
  └─ 逐块处理：
       ├─ _notify_reuse(block)                               # 触发 unpin_blocks 登记的 on_reuse 回调
       ├─ _maybe_evict_cached_block(block)                   # 清除主哈希与反向 alias 表，记录 BlockRemoved
       └─ 断言 ref_cnt == 0 → 置 ref_cnt = 1

BlockPool.touch(blocks)                                      # block_pool.py:792
  └─ 跳过 null_block：若 ref_cnt == 0 先 free_block_queue.remove(block)，再 ref_cnt += 1

BlockPool.free_blocks(ordered_blocks)                        # block_pool.py:816
  ├─ 跨池块按 block.pool 自动分流至所属池处理
  ├─ 逐块 ref_cnt -= 1，收集归零块并按是否带主哈希分为 unhashed / cached 两批
  └─ free_block_queue.prepend_n(unhashed) + free_block_queue.append_n(cached)
```

### 3. 防自驱逐不变量（两阶段多组锁定）

在混合缓存（HMA）或启用外部 KV 传输的场景下，同一条请求在 `allocate_slots()` 中既要复用部分组的零引用本地命中块，又要为另一些组向共享 `BlockPool` 借出全新物理块。若按组顺序逐组执行“锁定本地命中 + 借出新块”，前一组借出的新块就可能从空闲队列头部把后一组正准备复用的零引用本地命中块驱逐并抹除哈希。

`KVCacheCoordinator.allocate_new_computed_blocks()`（`vllm/v1/core/kv_cache_coordinator.py:265`）通过严格的两阶段顺序消除自驱逐：

```text
KVCacheCoordinator.allocate_new_computed_blocks(req_id, new_computed_blocks, num_external_computed_tokens)
  ├─ [阶段 1：全组锁定本地命中]
  │    for manager, blocks in zip(single_type_managers, new_computed_blocks):
  │        manager.add_local_computed_blocks(req_id, blocks)
  │          └─ 过滤窗口跳过位 + BlockPool.touch(valid_blocks)   # 全部摘出空闲队列并 ref_cnt += 1
  └─ [阶段 2：全组分配外部接收块]
       for manager in single_type_managers:
           manager.allocate_external_computed_blocks(req_id, num_external_computed_tokens)
             └─ BlockPool.get_new_blocks(...)                    # 此时已不可能驱逐任一组本地命中块
  （随后 KVCacheManager.allocate_slots() 再调用全组 allocate_new_blocks() 借出本步增量新块）
```

与此同时，准入容量估算函数 `get_num_blocks_to_allocate()` 会把“当前 `ref_cnt == 0`、即将因 `touch()` 而退出空闲队列的本地命中块”计入净消耗，确保剩余空闲块足以同时覆盖阶段一锁定与阶段二借出。

### 4. 水位线、预留块、块清零与延迟释放

`KVCacheManager.allocate_slots()` 在物理借块前通过四项控制机制维护调度稳定性与并发安全：

- **准入水位线（`watermark_blocks`）**：取 `int(watermark * kv_cache_config.num_blocks)`。仅当本调度步已有至少一条请求入批、且当前请求处于 `WAITING` 或 `PREEMPTED` 状态时才启用水位检查，防止新请求耗尽最后一块空闲显存从而引发运行中请求连续抢占。
- **异步加载预留块（`reserved_blocks`）**：调度器在存在异步外部 KV 加载时传入 `reserved_blocks`（包含在途 Prefill 完成所需块数与投机解码步预留块数）。该值为账面预留而非预先借块，实际容量判定条件为：

  ```python
  num_blocks_to_allocate + watermark_blocks <= num_free_blocks - reserved_blocks
  ```

  开启 `full_sequence_must_fit` 选项时，准入前会额外以完整序列需求与 `watermark_blocks` 对照 `num_free_blocks`（不扣减 `reserved_blocks`）。
- **物理块清零标记（`new_block_ids_to_zero`）**：当模型含 Mamba 层或混合精度 KV 缓存（`needs_kv_cache_zeroing=True`）时，各组 Manager 记录本步新借出的 GPU 物理块 ID（外部异步写入组与 Host Source 池除外），调度器经 `take_new_block_ids()` 每步汇总写入 `SchedulerOutput.new_block_ids_to_zero`，由 Worker 在前向与 CoW 之前清零。
- **步序栅栏与延迟释放（Deferred Free）**：当异步多批次并发（`max_concurrent_batches > 1`）且实例作为 KV Consumer 运行时，直接释放已完成请求的块可能导致新到达的异步外部 KV 写入覆盖 GPU 尚未执行完的前序批次。调度器在 `last_sched_seq > processed_step_seq` 时调用 `pop_blocks_for_free()` 摘除请求块表而保留物理块引用，将 `(sched_step_seq, blocks)` 排入延迟队列；待 `update_from_output()` 推进 `processed_step_seq` 越过栅栏后，再统一倒序归还 `BlockPool`。

### 5. `BlockPool` 外部接口摘要

| 接口方法 | 契约说明 |
| --- | --- |
| `get_new_blocks(num_blocks)` | 从空闲队列头弹出指定数量块，不足抛出 `ValueError`；依次执行重用回调、清除旧哈希并置 `ref_cnt = 1` |
| `touch(blocks)` | 跳过 `null_block`；对 `ref_cnt == 0` 的块先从空闲队列摘除，再统一递增 `ref_cnt` |
| `free_blocks(ordered_blocks)` | 跨池自动路由至 `block.pool`；逐块减引用，仅 `1 → 0` 入队（无哈希插队头，有哈希插队尾） |
| `evict_blocks(block_ids)` | 从前缀索引清除指定块并生成 `BlockRemoved` 事件，不改动 `ref_cnt` 或队列状态 |
| `unpin_blocks(blocks, on_reuse)` | 递减引用，将归零块移至队尾并绑定 `on_reuse` 回调（块被重用或缓存重置时触发），不等价于阻止驱逐的强 pin |
| `cache_full_blocks(...)` / `cache_partial_block(...)` | 将满块或对齐的部分尾块登记到前缀哈希表并按需生成 `BlockStored` 事件 |

---

## 三、自动前缀缓存、块哈希与写时拷贝 {#kv-apc-cow}

承接第一章第 5 节的[端到端读—写路径总览](#kv-rw-overview)，自动前缀缓存（Automatic Prefix Caching，APC）在读路径上负责将请求前缀映射为可检索的唯一键并查出物理块，在写路径上负责把定稿的满块（及细粒度扩展下的部分尾块）登记进 `BlockPool` 索引。其核心机制由三层构成：**链式块哈希与多维语义隔离**（读/写标识层）、**正反向哈希索引**（块池存储层），以及面向大块混合架构的 **Partial Block Caching 与写时拷贝**（细粒度扩展层）。

### 1. 链式块哈希算法与多维 `extra_keys` 隔离

系统按固定哈希单元长度（`hash_block_size`）切分完整序列，第 `i` 个哈希单元的块哈希由前驱哈希、当前单元 Token 序列与附加隔离键递归计算（`vllm/v1/core/kv_cache_utils.py::hash_block_tokens`）：

```python
H[i] = hash_fn((H[i - 1] or NONE_HASH, tuple(tokens[i]), extra_keys[i]))
```

- **根种子 `NONE_HASH`**：取 `hash_fn(seed)`。若设置了环境变量 `PYTHONHASHSEED` 则优先使用；否则非加密哈希算法（如 xxhash）使用进程随机种子防哈希碰撞攻击，加密算法（如 sha256）使用固定默认种子以支持跨实例一致前缀哈希。
- **多维隔离键 `extra_keys`**：仅依赖 Token ID 会导致不同适配器、多模态内容或租户之间误共享缓存。`generate_block_hash_extra_keys(request, start_token_idx, end_token_idx, start_mm_idx)` 按确定顺序组装附加元组（全部为空时置 `None`）：
  1. **LoRA 隔离**：`('lora', lora_name, lora_path)`；
  2. **多模态特征**：与当前哈希区间 `[start_token_idx, end_token_idx)` 相交的每个多模态项生成 `('mm', identifier, offset - start_token_idx)`（相对偏移可为负，保证跨块切分的多模态对象位置敏感）；
  3. **租户隔离盐值**：仅在首块（`start_token_idx == 0`）且请求指定 `cache_salt` 时加入 `('cache_salt', salt)`，借链式哈希自动传递至整条序列；
  4. **Prompt Embeddings**：存在自定义嵌入输入时，对切片原始字节做 SHA-256 摘要并缓存，加入 `('prompt_embeds', digest)`；
  5. **Lookahead 扩展**：当架构需要 `num_hash_lookahead_tokens` 个后瞻 Token（如受后续词影响的压缩或特征提取）时，须等区间 `[start_token_idx, end_token_idx + num_hash_lookahead_tokens)` 的 Token 全部就绪才生成哈希；常规 `extra_keys` 扫描范围扩至 `end_token_idx + num_hash_lookahead_tokens`，并将 lookahead Token 附于 `extra_keys` 末尾（主 Token 元组仍仅含 `[start_token_idx, end_token_idx)`），同时回拨多模态扫描游标以免下一块漏计相交特征。
- **细哈希到粗块映射**：当某缓存组的物理块跨度 `block_size` 是 `hash_block_size` 的整数倍（`scale_factor = block_size // hash_block_size`）时，粗块直接复用其内部最后一个细单元（第 `scale_factor` 个）的链式哈希，保证细粒度哈希列表可无缝支撑不同块大小的缓存组。

### 2. 哈希索引结构与反向清理

`BlockPool` 的前缀索引由两张互补结构组成：

- **正向索引 `BlockHashToBlockMap`**：键为 `BlockHashWithGroupId`（打包块哈希与缓存组 ID，隔离不同组的命名空间）。同一键在单块命中时直接存储 `KVCacheBlock` 对象，出现多个同内容物理副本时自动升级为 `{block_id: block}` 字典，避免在发布阶段强行修改已分配块号做原地去重。
- **反向别名表 `cached_block_hashes_by_block`**：每个 `KVCacheBlock` 自带主哈希字段 `_block_hash`，反向表仅额外记录该块关联的其余 alias 键（例如多粒度或升级前的辅助索引）。当块被驱逐、覆盖、由 partial 升级为 full、搬迁或全池重置时，系统经 `_remove_cached_block_hashes()` 按 `block_id` 精确删除对应条目，既清理彻底又不误删同哈希键下的其他物理副本。

### 3. 细粒度扩展：Partial Block Caching 与写时拷贝（CoW）

在标准整块主干上（所有纯 Full Attention / MLA 单组模型，以及 Gemma、DeepSeek-V4.1-Flash、gpt-oss 等 Full + SWA 混合模型），前缀命中严格对齐物理整块或 `scheduler_block_size`，`enable_partial_hash_hits` 恒为 `False`，请求无需进入块内探测或写时拷贝。

仅当模型包含 `MambaSpec`（`mamba_cache_mode == "align"`，涵盖 GDN、KDA、Mamba2 等线性注意力混合架构），满足 `Mamba.block_size > hash_block_size`（例如配置 `--prefix-match-unit` 打破 HMA 页对齐放大后的大块，或各组块长不均，或在 DCP 下 `>=`），且其余所有可缓存组均支持细粒度查表或有效块长等于 `hash_block_size` 时（`kv_cache_utils.py:762::partial_hash_hits_enabled`），混合协调器才启用细粒度部分命中（`enable_partial_hash_hits = True`）。**部分块缓存只能命中已登记的块内前缀边界。**

#### 部分块的登记与查询

以 `FullAttentionManager` 为例，当某缓存组的物理块跨度 `block_size` 大于前缀哈希粒度 `hash_block_size` 且满足整除倍率 `scale_factor = block_size // hash_block_size`（`scale_factor > 1`）时，每个物理块逻辑上涵盖 `scale_factor` 个细粒度哈希边界：常规满块缓存仅在整块末尾（`block_size` 的整数倍）登记前缀哈希；部分块缓存则把同一物理块额外登记在某个**块内**细粒度边界上。整块条目与部分块条目共用同一张前缀索引 `BlockHashToBlockMap`，索引键均为 `(前缀哈希, kv_cache_group_id)`，索引值均指向物理块 `KVCacheBlock`；区别仅在于该键覆盖的前缀长度是否落在整块边界。

```text
物理块与哈希边界示意（block_size = 256, hash_block_size = 64, scale_factor = 4；h 为 request.block_hashes）：
  逻辑块 0: [   0..64   |  64..128  | 128..192  | 192..256 ] ──► 满块登记 h[3] (256)
  逻辑块 1: [ 256..320  | 320..384  | 384..448  | 448..512 ]
                 ▲           ▲           ▲           ▲
               h[4]        h[5]        h[6]        h[7]
            (块内 320)  (块内 384)  (块内 448)  (整块 512)
            ◄─────── 阶段 2 逆序探测方向 ──────────┘（阶段 1 查 h[7] 未命中后转入块内）
```

**写入侧（登记块内尾边界与满块升级）**

`FullAttentionManager.cache_blocks(request, num_tokens)` 先通过 `cache_full_blocks()` 登记全部已满整块；当 `block_size > hash_block_size` 时，再调用 `_cache_partial_tail_block()` 处理落在物理块内部的 Prompt 尾部：

1. **选定唯一块内边界**：常规路径的 `token_limit` 取 `request.num_prompt_tokens - 1`（预留末 Token 产出 logits），启用 EAGLE 时取 `request.num_prompt_tokens`（查询侧会额外回退一个哈希单元）。将其向下对齐到 `hash_block_size` 的整数倍并受限于当前请求已生成的哈希数 `len(request.block_hashes)`，得到候选边界 `boundary_tokens`：

   ```python
   token_limit = (
       request.num_prompt_tokens
       if self.use_eagle
       else request.num_prompt_tokens - 1
   )
   boundary_tokens = (
       min(token_limit // hash_block_size, len(request.block_hashes))
       * hash_block_size
   )
   ```

   仅当 `boundary_tokens > 0`、`boundary_tokens <= num_tokens` 且 `boundary_tokens % block_size != 0` 时执行登记（已对齐整块边界的情况由 `cache_full_blocks()` 覆盖；分块 Prefill 尚未算到 `boundary_tokens` 时留待后续步登记）。每个 Prompt 至多选定这一个块内边界，中间其余细粒度边界刻意跳过以控制索引体积。
2. **原地复用物理块写入索引**：按 `block_idx = boundary_tokens // block_size` 从 `blocks = req_to_blocks[req_id]` 取出已绑定的物理块 `blocks[block_idx]`，再用覆盖前缀 `[0, boundary_tokens)` 的链式哈希 `request.block_hashes[boundary_tokens // hash_block_size - 1]` 搭配当前 `kv_cache_group_id`，经 `BlockPool.cache_partial_block()` 写入 `BlockHashToBlockMap`。该操作仅新增索引映射，直接复用已有物理块。
3. **满块升级（Partial → Full Promotion）**：若该请求在后续 Decode 中继续向 `blocks[block_idx]` 写入新 Token 并将其填满至 `(block_idx + 1) * block_size`，`cache_full_blocks()` 会清除该块原有的部分哈希条目并升级登记为整块哈希条目。

**查询侧（两阶段查找与收尾裁剪）**

`FullAttentionManager.find_longest_cache_hit()` 在查询上限 `max_length` 与对齐粒度 `alignment_tokens` 下按两阶段执行查找：

1. **阶段 1（整块顺序匹配）**：按 `block_size` 从细粒度哈希列表中取出各整块末尾哈希，从逻辑块 `0` 开始逐块调用 `BlockPool.get_cached_block()`，在首个未命中块或达到 `max_length // block_size` 时停止。连续命中 `len(computed_blocks[0])` 个整块后，当前命中长度为 `hit_length = len(computed_blocks[0]) * block_size`。
2. **阶段 2（块内细粒度逆序探测）**：当细粒度模式生效（`alignment_tokens == hash_block_size < block_size`）时，下一逻辑块覆盖区间 `[hit_length, hit_length + block_size)`。管理器按块内细粒度哈希下标 `fine_idx` **从大到小**依次用新请求的 `block_hashes[fine_idx]` 查询同一张 `BlockHashToBlockMap`，首次命中时将返回的物理块追加至块表末尾并更新 `hit_length` 后结束探测：

   ```python
   scale_factor = block_size // alignment_tokens
   first_partial_idx = len(computed_blocks[0]) * scale_factor
   max_partial_idx = min(
       first_partial_idx + scale_factor - 1,
       max_length // alignment_tokens,
       len(block_hashes),
   )
   for fine_idx in range(max_partial_idx - 1, first_partial_idx - 1, -1):
       cached_tail = block_pool.get_cached_block(
           block_hashes[fine_idx], kv_cache_group_ids
       )
       if not cached_tail:
           continue
       for computed, cached in zip(computed_blocks, cached_tail):
           computed.append(cached)
       hit_length = (fine_idx + 1) * alignment_tokens
       break
   ```

   若块内探测全部未命中，`hit_length` 保持阶段 1 的整块命中长度。
3. **收尾裁剪**：若启用 EAGLE 尾块回退（`drop_eagle_block=True`）且 `hit_length > 0`，细粒度模式下仅退一个哈希单元 `alignment_tokens`（尾块 KV 仍覆盖缩短后的前缀）；最后按 `alignment_tokens` 向下取整并裁剪块表：

   ```python
   if drop_eagle_block and hit_length > 0:
       hit_length -= min(alignment_tokens, block_size)
   hit_length -= hit_length % alignment_tokens
   num_blocks = cdiv(hit_length, block_size)
   for computed in computed_blocks:
       del computed[num_blocks:]
   ```

<details markdown="1">
<summary>示例：相同 384 Token 共享前缀在不同登记状态下的命中结果</summary>

沿用上图参数 `block_size = 256`、`hash_block_size = 64`、`scale_factor = 4`，假设细粒度查询已启用、无需 EAGLE 回退，新请求 Prompt 长 512，且与旧请求共享 `[0, 384)`、在 `[384, 512)` 分叉（缓存组与 `extra_keys` 均一致）：

- **场景 A（旧请求只登记了整块边界 256 与 512）**：阶段 1 中，新请求查 `block_hashes[3]`（256）命中整块 0，查 `block_hashes[7]`（512）因后缀不同而未命中，此时已命中 1 个整块、`hit_length = 256`。阶段 2 在逻辑块 1 内按 `fine_idx = 6, 5, 4` 依次探测 `block_hashes[6]`（448）、`block_hashes[5]`（384）、`block_hashes[4]`（320），均无索引条目，最终仅复用前 256 Token。尽管旧物理块内实际存有 `[256, 384)` 的 KV，但 512 的整块索引条目不会自动派生出 384 的映射。
- **场景 B（旧请求在 384 处登记了部分块）**：例如一条 Prompt 长 400 的旧请求算完 Prompt 后，写入侧选定 `boundary_tokens = (399 // 64) * 64 = 384`，按 `block_idx = 384 // 256 = 1` 取出自身块表对应的物理块 `17`，用 `block_hashes[5]` 登记部分块条目。若此时物理块 `17` 尚未因后续 Decode 写满而升级，新请求在阶段 1 命中整块 0（`hit_length = 256`）后，阶段 2 探测 `block_hashes[6]`（448）未命中、探测 `block_hashes[5]`（384）命中物理块 `17`，于是复用该块前 128 Token，总命中长度推进至 `hit_length = 384`（随后通过下文消费端写时拷贝隔离为私有块，再继续写入 `[384, 512)`）。

</details>

#### 消费端写时拷贝：共享部分块的通用隔离

当新入批请求命中非整块边界（本地命中长度非 `block_size` 的整数倍）时，其命中的尾块 `src` 已挂载在前缀缓存索引中，属于只读共享块，禁止直接往里追加后缀 Token 或覆写状态。此时所有支持部分块命中的管理器——包括 `FullAttentionManager` 与新入批的 `MambaManager`——均复用基类 `SingleTypeKVCacheManager._apply_cow()` 完成消费端写时拷贝：

1. **命中标记与额外预留**：`add_local_computed_blocks()` 识别到部分块命中后，先通过 `touch()` 锁定 `src`，将其记入 `_partial_hit_reqs[req_id] = (block_idx, src)`，并把 `num_cached_block` 回退至已满整块数（使后续写满私有块时重新登记整块哈希）；`get_num_blocks_to_allocate()` 相应多预留 1 个物理块。
2. **控制面改绑与登记拷贝**：`allocate_new_blocks()` 从 `BlockPool` 借出私有块 `dst`（`ref_cnt = 1`），调用 `_apply_cow()` 将请求块表槽位 `req_to_blocks[req_id][block_idx]` 由 `src` 原地替换为 `dst`，并向 `_pending_cow_copies` 追加 `(src, dst)`。
3. **双端保活与 Worker 步前复制**：为防止同一步的抢占或结束提前回收拷贝端点，`_apply_cow()` 保持 `src` 的命中引用，同时给 `dst` 额外执行一次 `dst.ref_cnt += 1`。调度器经 `take_kv_cache_block_copies()` 汇总 `(src, dst)` 物理块号对写入 `SchedulerOutput.kv_cache_block_copies`（不区分组或子范围），由 Worker 在本步前向之前完成整块复制（数据面实现见[Worker 与 ModelRunner 篇第一章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-state-dispatch)）；双端保留引用挂入 `sched_step_seq + 1` 的步序栅栏，待该步执行完成后统一归还 `BlockPool`（`src` 归零后回到空闲队尾继续等待后续请求命中，`dst` 仍保留当前请求的持有引用）。

```mermaid
flowchart LR
    Src["共享源块 src<br/>(前缀已缓存，只读)"] -->|"1. 新请求命中部分块<br/>块表改绑为 dst，登记 Copy(src, dst)"| Copy["Worker 步前整块复制<br/>blocks[dst] = blocks[src]"]
    Copy --> Dst["请求私有块 dst<br/>(保留共享前缀，安全续写后缀)"]
    Src -.->|"2. 步序栅栏通过后释放保留引用"| Pool["继续留在 BlockPool 供后续命中"]
```

#### 生产端写入保护：追加写零拷贝与 Mamba 反向写时拷贝

消费端写时拷贝覆盖了新请求“读取共享部分块后分叉写入”的通用场景；而**生产端（写出该部分块的原请求自己继续往前推进）**是否需要拷贝，取决于缓存层的写入语义：

- **注意力 KV（追加写，生产端零拷贝）**：`FullAttentionManager` 严格按槽位追加写。旧请求登记部分块条目后，后续 Decode 只写入后面的空槽而不触碰已缓存前缀，写满整块后原地完成 Partial → Full 升级即可。
- **Mamba `align` 模式（原地覆写 + 运行中块表只追加 → 反向 CoW）**：Mamba 的循环状态会在同一物理槽位被后续 Token 原地覆写，而 Worker 侧块表对运行中请求仅支持追加、不支持原地替换历史槽位（非位置稳定语义见第四章第 3 节）。因此 `MambaManager` 在下一步覆写前，会借出只读副本 `dst`、将前缀哈希从 `src` 迁至 `dst` 并登记步前拷贝 `(src, dst)`，让请求继续在 `src` 上原地推进，同时保住 `dst` 供后续命中与卸载。

<details markdown="1">
<summary>源码调用链：通用消费端 CoW 与 Mamba 生产端反向 CoW</summary>

Mamba 生产端反向 CoW 的四步控制面操作：
1. **保留原槽继续演进**：运行中请求（`blocks_allocated == True`）继续持有 `src` 供本步前向原地覆写；
2. **复制检查点并迁移哈希**：借出只读副本 `dst`，调用 `BlockPool.move_block_hashes(src, dst)` 迁移前缀哈希归属，并登记步前拷贝 `(src, dst)`；
3. **镜像双端保活**：`src` 额外递增一次 `ref_cnt`，与刚借出的 `dst`（自带 `ref_cnt = 1`、未进入请求块表）共同交给 `sched_step_seq + 1` 步序栅栏；栅栏通过后 `src` 保留请求引用，`dst` 归零并凭迁移后的哈希进入空闲队尾等待命中；
4. **防同一步误命中与边界卸载**：将 `dst` 的哈希写入 `cached_blocks_this_step` 推迟同一步其他请求命中尚未拷贝完成的副本，同时将 `(req_id, group_id, dst, boundary_tokens)` 放入 `_pending_boundary_state_offloads` 交由外部 Connector 导出。

```text
[通用消费端 CoW：FullAttentionManager 及新入批 Mamba 请求]
add_local_computed_blocks()                                  # single_type_kv_cache_manager.py:271
  └─ 命中部分尾块 → touch(src)，记入 _partial_hit_reqs[req_id]，回退 num_cached_block
allocate_new_blocks()                                        # single_type_kv_cache_manager.py:370
  └─ _apply_cow(req_id, block_idx, src, dst)                 # single_type_kv_cache_manager.py:455
       ├─ req_to_blocks[req_id][block_idx] = dst             # 替换请求块表槽位
       ├─ _pending_cow_copies.append((src, dst))             # 登记步前拷贝指令
       └─ dst.ref_cnt += 1（与 src 的命中引用共同受步序栅栏保护）

[特例——Mamba 生产端反向 CoW：运行中请求保留部分尾检查点]
Step t 末尾：MambaManager.cache_blocks() → _cache_partial_tail_block()  # single_type_kv_cache_manager.py:2028
  ├─ BlockPool.cache_partial_block(request, src, num_tokens, ...)
  └─ 记录 _partial_hit_reqs[req_id] 与 _producer_partial_tail_reqs[req_id]
Step t+1 分配：MambaManager.allocate_new_blocks()            # single_type_kv_cache_manager.py:1797
  ├─ [blocks_allocated == True] 请求保持在原槽 src 继续覆写前向
  ├─ BlockPool.move_block_hashes(src, dst)                   # 将前缀哈希归属迁至只读副本 dst
  ├─ _pending_cow_copies.append((src, dst)) + src.ref_cnt += 1（与 dst 共同受步序栅栏保护）
  ├─ _pending_boundary_state_offloads.append((req_id, group_id, dst, boundary_tokens))
  └─ cached_blocks_this_step.add(dst.block_hash)             # 推迟同一步后续请求命中该尚未拷贝的副本
```

</details>

### 4. 前缀缓存运维与事件广播接口

- **全池重置 `reset_prefix_cache(reset_running_requests=False, reset_connector=False)`**：经 `LLMEngine` / `AsyncLLM` → `EngineCore` → `Scheduler` 触发，典型用于 RLHF 权重热更新。若启用 `reset_running_requests`，先抢占所有运行中请求释放占用块；随后遍历每个独立块池（含 Host 池），仅当该池除 `null_block` 外全部块均已空闲时清空其前缀索引、重置统计并发出 `AllBlocksCleared`（多池之间不构成原子事务）。
- **KV Events 外部契约**：启用事件发布时，`BlockPool` 在登记满/部分块时生成 `BlockStored`（含哈希链、父哈希、Token 列表与长度、LoRA、存储介质、附加键与组 ID），在哈希被驱逐或显式移除时生成 `BlockRemoved`（仅引用计数归零入空闲队不发此事件，真正失去缓存索引才发）。调度器每步经 `take_events()` 收集块池与 Connector 事件，统一打包为 `KVEventBatch(timestamp, events)` 推送给集群级 Prefix-Aware Router。

---

## 四、异构多组协调与专用 Manager 策略 {#kv-hma}

现代混合架构模型会在同一前向中并存生命周期截然不同的缓存层：全历史注意力（含 MLA、Attention Sink、R-SWA）、有限窗口或分块局部注意力（SWA、Chunked Local）、固定工作区（压缩器环形缓冲）、非位置稳定的循环状态（Mamba / SSM）、编码器跨注意力（Cross-Attention）以及分层稀疏页（HiSparse）。如果让顶层 `KVCacheManager` 或调度器逐一适配这些组合，控制面逻辑将随模型组合爆炸。

vLLM V1 用**“上层协调器屏蔽异构性 + 下层专用 Manager 封装单组语义”**两层边界化解这一复杂度：`KVCacheCoordinator` 对上把多组异构缓存折叠成极简的请求级标量契约，对下裁决单个 `SingleTypeKVCacheManager` 无法自解的跨组冲突；各组 Manager 则只需沿少数正交钩子实现本组的局部策略。

### 1. `KVCacheCoordinator` 的分层定位与四项跨组契约

在四层控制面架构中，`KVCacheCoordinator`（`vllm/v1/core/kv_cache_coordinator.py`）位于 `KVCacheManager` 与各组 `SingleTypeKVCacheManager` 之间，承担承上启下的收口角色：

```mermaid
flowchart TB
    KVM["KVCacheManager / Scheduler<br/>只消费请求级标量：hit_length、num_blocks_to_allocate<br/>只发出请求级指令：查前缀 / 回收 / 锁定分配 / 登记 / 释放"]

    KVM <-->|"上层契约：标量结果 + 不透明 KVCacheBlocks 句柄"| Coord

    Coord["KVCacheCoordinator（NoPrefixCache / Unitary / Hybrid）<br/>对下裁决三类跨组冲突：<br/>① 前缀边界收敛  ② 写读留存反馈  ③ 共享池两阶段锁定与特殊组转译"]

    Coord --> M1["FullAttentionManager<br/>全历史向下封闭基准"]
    Coord --> M2["SlidingWindowManager<br/>有限窗口可回收范式"]
    Coord --> M3["其余特化与扩展 Manager<br/>RSWA / Circular / Cross / Mamba / HiSparse"]

    M1 & M2 & M3 --> Pool["共享 GPU BlockPool（HiSparseSource 可路由至独立 Host 池）"]
```

为避免简单模型承担多余的协调开销，工厂 `get_kv_cache_coordinator()` 按配置选用三级退化实现：

| 协调器实现 | 选用条件 | 职责边界 |
| --- | --- | --- |
| `KVCacheCoordinatorNoPrefixCache` | 禁用 APC（支持任意组数，含 0 组） | 前缀查询直接返空，其余生命周期指令按组分发 |
| `UnitaryKVCacheCoordinator` | 启用 APC 且仅 1 组（`hash_block_size == block_size`） | 直通委派唯一 Manager 查前缀，零跨组协调开销 |
| `HybridKVCacheCoordinator` | 启用 APC 的多组异构模型 | 承载跨组前缀收敛、写读留存反馈与共享池两阶段锁定 |

无论底层是单组 Llama 还是四组异构模型，`KVCacheManager` 与协调器之间始终依赖四项稳定的跨组契约协同工作：

#### （1）统一执行起点 `hit_length` 与超长命中截断

- **单一标量契约**：一次模型前向只能沿同一序列进度 `request.num_computed_tokens` 推进。`KVCacheManager.get_computed_blocks()` 仅向上交付公共命中长度 `hit_length` 与不透明块句柄 `KVCacheBlocks`；调度器用 `hit_length` 扣减本步计算预算并透传句柄，分配阶段再交回协调器按组解包锁定，上层全程无需解析单组块号或 `block_size`。
- **超长命中必须截断重算**：在常规本地前缀命中路径中，所有参与收敛的缓存组统一按收敛后的 $L^\ast$ 使用缓存。若某组命中长于 $L^\ast$（例如全历史组命中 `640` 而 Mamba 仅命中 `512`），协调器在返回前直接截断多出的块（`del blks[cdiv(L*, block_size):]`），本次请求不会 `touch()` 或复用 `[512, 640)`，而是从 `512` 起重新前向计算。这是因为 **KV Cache 仅保存各层 K/V，不保存逐层输出的 hidden states**——落后组要算出 `[512, 640)` 的状态，这 `128` 个 Token 必须完整走过所有层的前向，期间全历史层也自然重新生成 KV。
- **差值保留与边界特例**：多命中的长度并未浪费，而是换算为 `shared_prefix_boundary` 留给写路径为后续请求补录稀疏检查点。仅三类场景允许单组偏离统一截断：主动退出收敛的短窗/工作环组（见第 4 节 Flash 有界重放）、声明 `retains_longer_hit=True` 的独立池组（见第 4 节 HiSparse 折叠说明），以及带外部 KV Connector 的 Hybrid Mamba 路径（`get_computed_blocks_for_connector()` 在外部能补齐 Mamba 状态时保留 `Full` 组更长命中，否则回退统一截断）。

#### （2）统一配额准入 `num_blocks_to_allocate`

- **同池原子准入**：启动期规划已通过调整各组 `block_size` 完成 Page Size 对齐（见[启动与模型抽象篇]({% link _drafts/vllm_v1_startup.md %}#startup-flash-four-groups)），所有 GPU 缓存组共用同一个 `BlockPool`，任意组借块消耗的是同一面值的显存配额。协调器汇总全部组的净增量块数（含零引用本地命中转活跃、外部接收、新增块与 CoW 块）后，`KVCacheManager.allocate_slots()` 只需一条不等式即可原子准入或拒绝，避免半途分配回滚：

  ```python
  num_blocks_to_allocate + watermark_blocks <= block_pool.get_num_free_blocks() - reserved_blocks
  ```

- **不可准入哨兵**：若个别组打破“共享 GPU 池且立即可用”的前提——例如 `MambaManager` 命中本步刚登记但 GPU 尚未算完的状态块，或 `HiSparseSourceManager` 独占的 Host 池余量不足——该组无需向上新增字段，直接返回 `pool_capacity + 1` 哨兵值，让同一条不等式自然判定失败并延后调度。

#### （3）全局对齐网格 `alignment_tokens`

协调器经 `_cache_hit_alignment_tokens` 规定跨组前缀命中所允许落脚的最小 Token 步长，并同步写入各组 Manager 的 `cache_hit_alignment_tokens`。按是否启用细粒度部分命中（`enable_partial_hash_hits`），它承担两套明确职责：

| 维度 | 常规模式（`alignment_tokens = scheduler_block_size`） | 细粒度模式（`enable_partial_hash_hits=True`，降至 `hash_block_size`） |
| --- | --- | --- |
| **取值与核心作用** | 取各组 `block_size` 的最小公倍数（LCM）；无部分块 CoW 时，确保最终 `hit_length` 在每一组都落于整块边界，消除如 `SWA`（`32`）停在 `96` 却切入 `Full`（`256`）块中段的半块错位 | 降至 `hash_block_size`（如 `16`）；`alignment_tokens < block_size` 本身充当块内探测的模式开关与步长，允许命中落在块内细哈希边界，半块分叉写由 CoW 兜底 |
| **读路径查表** | `resolve_block_hashes()` 将哈希折叠至 `block_size` 视图；各组命中按 `alignment_tokens` 向下对齐并在同一粗网格收敛 | `resolve_block_hashes()` 保留原始细哈希列表；`FullAttention` 与 `Mamba` 在块内按 `hash_block_size` 探测部分尾块与精确检查点 |
| **EAGLE 回退步长** | 非 Mamba 组回退一整块 `block_size` 重算草稿层隐状态 | 回退步长缩为 `min(alignment_tokens, block_size)`（单个细哈希单元），减少重算开销 |
| **写路径约束** | 指导 `reachable_block_mask()` 跳过永远落不到对齐边界的前导块；`_align_cacheable()` 按 `scheduler_block_size` 向下取整 | Mamba 尾检查点定位与 `reachable_boundaries` 对齐沿用 `hash_block_size`；`_align_cacheable()` 不做向下取整以免重登已私有化尾块（`retention_interval` 与 `replay_boundaries` 仍以 `scheduler_block_size` 为基准） |

#### （4）共享资源次序与参数转译

- **两阶段锁定防自驱逐**：多组共用同一 `BlockPool` 时，`allocate_new_computed_blocks()` 强制“先全组 `touch()` 锁定本地命中 → 再全组借出外部/新增块”，防止前一组借块从空闲队列驱逐后一组尚未锁定的零引用命中块（详见第二章第 3 节）。
- **特殊组参数转译**：对不按解码 Token 长度配块的组（如 `CrossAttentionManager` 按编码器长度 `num_encoder_tokens` 静态配块），协调器在容量估算与按组分发分配指令时完成参数替换，避免编码器特判泄漏到 `KVCacheManager`。

### 2. `HybridKVCacheCoordinator` 读—写协同闭环

在第一章第 5 节的[端到端读—写路径总览](#kv-rw-overview)中，单组模型只需直接读写 `BlockHashToBlockMap`；而多组异构模型会在**读路径（阶段「读 2」）**与**写路径（阶段「写 2」）**两处穿过 `HybridKVCacheCoordinator` 的跨组协调逻辑：

- **读路径（`get_computed_blocks()` → `find_longest_cache_hit()`）**：执行跨组不动点收敛交付统一 `hit_length`，同时将“全历史组已命中、稀疏组尚未留存”的共享分叉位置换算为 `shared_prefix_boundary` 记在请求上。
- **写路径（`allocate_slots()` 步骤 E → `cache_blocks()`）**：结合读路径回传的 `shared_prefix_boundary` 与 Prompt 重放边界执行掩码过滤，决定各组满块是写入 `BlockHashToBlockMap`（释放后进 `BlockPool` 空闲队尾 LRU 等待复用），还是跳过登记（释放后直接回队头迅速回收）。

读路径暴露跨请求分叉点、写路径按掩码定向补录、后续请求在读路径直接命中，两条路径由此跨请求闭合为完整的读—写反馈环。

#### （1）读路径：`SpecGroup` 归并与单调递减不动点收敛

异构模型中各组的 `block_size`、前缀命中形状与淘汰进度各不相同，`HybridKVCacheCoordinator` 在 `get_computed_blocks()` 中通过两步求出所有可缓存组共同合法的最长前缀：

1. **初始化归并（`verify_and_split_kv_cache_groups`）**：剔除 `prefix_cacheable=False` 的组（命中槽恒为空列表）；将 `kv_cache_spec`、`manager_cls` 与 `block_pool` 均相同的组归并为一个 `SpecGroup` 批量查表；将 `FullAttentionSpec` 组排在最前——既利用其廉价的左向右扫描尽早收紧初始上界，又利用其**向下封闭性**使后续轮次免重查哈希表。
2. **单调递减不动点迭代（`find_longest_cache_hit`，`kv_cache_coordinator.py:806`）**：
   - **不动点含义**：把“持当前候选上界 $L$ 让所有可缓存组依次查前缀，并不断用更短命中收紧 $L$”视为一轮映射 $f(L)$。满足 $f(L^\ast) = L^\ast$ 的稳定长度即为不动点——整轮检查下来所有组都认可当前 $L^\ast$ 合法、不再有任一组继续下缩的最大公共前缀。
   - **单轮取最小值的失效反例**：非全历史组（SWA、ChunkedLocal、Mamba）**不满足向下封闭性**——某组在较长位置合法，并不代表在更短位置也合法。假设组 A（SWA）在 `512` 和 `256` 处能凑齐完整滑窗、在 `384` 处缺块不合法，而组 B（ChunkedLocal 或 Mamba）仅在 `384` 和 `256` 处合法。从 `640` 出发，第 1 轮查组 A 缩到 `512`、查组 B 缩到 `384` 后无法直接采用 `384`（组 A 尚未验证 `384`）；必须带 `384` 进第 2 轮重查组 A 缩到 `256`，直至下一轮两组均返回 `256` 才收敛到不动点 `L* = 256`。
   - **终止性与二元短路**：候选长度 $L$ 为有下界 `0` 的非负整数且每轮严格不增，迭代必在有限步终止且停在最大共同合法命中。当模型仅有 `1` 个 `FullAttention` 组与 `1` 个其它组（`is_simple_hybrid`）时，第 1 轮先查全历史组得 `L_full`、再查另一组得 `L_other <= L_full`——凭全历史组的向下封闭性，`L_other` 天然使两组同时不再收缩，可直接短路跳出。

```text
HybridKVCacheCoordinator.find_longest_cache_hit(block_hashes, max_cache_hit_length)
  ├─ [初始化] L = max_cache_hit_length，记录 eagle_verified = set() 与各组命中缓存
  ├─ [不动点循环] while True:
  │    ├─ 逐 SpecGroup 检查：
  │    │    ├─ FullAttention 组（非首轮）：利用向下封闭性直接 L ← min(L, L_full)，免重查
  │    │    └─ 首轮 Full / 非 Full 组（SWA、ChunkedLocal、Mamba 等）：
  │    │         ├─ 若需 EAGLE 回退且非 Mamba：放宽查询上界 +eagle_proof_margin
  │    │         ├─ 调用 manager_cls.find_longest_cache_hit(..., alignment_tokens) 得 L_q ≤ L
  │    │         ├─ 若 L_q 收缩则清空 eagle_verified，令 L ← L_q
  │    │         └─ 更新全局最长单组命中 longest_hit_length = max(longest_hit_length, L_q)
  │    └─ 若本轮 L 未再收缩，或属简单二元混合（1 Full + 1 其它，is_simple_hybrid）→ 跳出
  └─ [收敛裁剪与差异上报]
       ├─ 对 retains_longer_hit == False 的 FullAttention 组按 cdiv(L*, block_size) 截断块表
       └─ 返回 (per_group_blocks, L*, num_uncached_common_prefix_tokens = longest_hit_length - L*)
```

**数值收敛示例**：以 `G_full`（`FullAttention`, `block_size=64`）与 `G_swa`（`SlidingWindow`, `block_size=32`, 滑窗需连续 `2` 块且仅在 `256`、`512` 处存有完整滑窗尾）组成二元混合模型为例，Prompt 长度 `700`，`alignment_tokens = 64`：

| 迭代阶段 | 当前上界 $L$ | 查询组动作 | 更新后 $L$ |
| --- | --- | --- | --- |
| 初始化 | `699` | 以 `max_cache_hit_length` 作为候选上界 | `699` |
| 轮次 1：`G_full` | `699` | 从 0 连续命中 10 个整块 `[0, 640)` | `640` |
| 轮次 1：`G_swa` | `640` | 在 `<= 640` 内由右向左找对齐的完整 2 块滑窗，命中 `512` | `512` |
| `is_simple_hybrid` 短路 | `512` | `G_full` 向下封闭，无需第二轮查表 | `512` |
| 收敛裁剪与上报 | `512` | `G_full` 截断为前 `512 // 64 = 8` 块；上报 `num_uncached = 640 - 512 = 128` | **$L^\ast = 512$** |

按第 1 节的统一截断契约，本次请求丢弃 `G_full` 多命中的 `[512, 640)` 并从 `512` 起重算；`KVCacheManager.get_computed_blocks()` 依据 `num_uncached > 0` 算出 `shared_prefix_boundary = L* + num_uncached = 640`（`num_uncached == 0` 时置 `0`）记在请求上，交由随后的写路径消费。若启用 EAGLE / 多模块 MTP，非 Mamba 组还需额外回退一个对齐单元以重算草稿层隐状态。

<details markdown="1">
<summary>补充细节：EAGLE / 多模块 MTP 的边界验证与写侧偏移</summary>

- **读侧余量与防重复回退**：EAGLE / 多模块 MTP 草稿层需要上一验证步的隐状态。非 Mamba 组查前缀时通过 `eagle_proof_margin()` 临时多匹配一个对齐单元（见第 1 节对齐表）再将其丢弃，从而恰好落回候选边界；`eagle_verified` 集合记录当前候选长度下已完成丢弃的组，一旦 $L$ 收缩即清空该集合，防止不动点循环对同一边界重复回退。Mamba 组不含草稿层，读侧不加余量，仅在 `drop_eagle_checkpoint_block=True` 时随全局重放边界对齐检查点。
- **写侧重放与分叉偏移**：`replay_boundaries()` 启用 EAGLE 时额外回退一个 `scheduler_block_size`；`SingleTypeKVCacheManager.cache_blocks()` 组装 `reachable_boundaries` 时，对 `use_eagle=True` 的组除 `shared_prefix_boundary` 外一并纳入 `shared_prefix_boundary - block_size`，确保分叉后的后续请求在回退一格后仍能命中。

</details>

#### （2）写路径：稀疏留存掩码与跨请求反馈闭环

在 `allocate_slots()` 步骤 E 中，`KVCacheCoordinator.cache_blocks()` 负责把本步已定稿的满块登记进 `BlockHashToBlockMap`。按第二章的块池分流规则，**已登记哈希的块释放后进 `BlockPool` 空闲队尾（LRU）等待复用，未登记哈希的块则直接插回空闲队头优先回收**。这在混合模型写路径中形成一对直接张力：

- **全量写污染 LRU 队尾**：`FullAttention` 组需全量登记每个满块以维持向下封闭性，但 `SlidingWindow`（及 `Mamba`）组的大量中间块在读路径跨组收敛中根本不可达（例如 SWA `block_size = 32`、滑窗仅需末 `2` 块而 `alignment_tokens = 256`，每段前 `6` 块永远落不到对齐边界的末尾滑窗）；全量登记会把无效块塞进 LRU 队尾，挤出有价值的全历史前缀块。
- **单纯稀疏导致前缀穿透**：若稀疏组仅在 Prompt 末尾保留状态，多条请求共享的中间前缀分叉点（如共同系统提示词末尾）在稀疏组内将缺失记录，后续请求在全历史组命中后仍会被稀疏组截断。

为同时规避无效占位与分叉点穿透，`SingleTypeKVCacheManager.cache_blocks()` 在向 `BlockPool` 登记区间 `[num_cached_blocks, num_full_blocks)` 前，先调用 `reachable_block_mask()` 生成逐块布尔掩码：`True` 对应的块写入 `BlockHashToBlockMap` 进入 LRU 体系，`False` 对应的块跳过登记并在释放后直接回队头回收。`FullAttentionManager` 返回 `None` 执行全量登记；`SlidingWindowManager` 与 `MambaManager` 仅对两类读路径可达的位置置 `True`：

1. **固定周期留存（受 `prefix_cache_retention_interval` 控制）**：

   | `prefix_cache_retention_interval` | `SlidingWindowManager` 留存策略 | `MambaManager` 留存策略 |
   | --- | --- | --- |
   | `None`（默认） | 仅保留每个 `alignment_tokens` 对齐段末尾凑齐滑窗的块，跳过不可达前导块 | 全量登记所有满块 |
   | 正整数（`scheduler_block_size` 的倍数） | 每隔该步长在段末保留一个完整滑窗尾 | 每隔该步长在段末保留单个状态检查点 |
   | `0`（按需稀疏 / Marconi 模式） | 取消固定步长留存，仅保留下文两类显式可达边界 | 取消固定步长留存，仅保留下文两类显式可达边界 |

2. **显式可达边界（`reachable_boundaries`）**：
   - **`replay_boundaries`（Prompt 尾重放边界）**：由 `KVCacheCoordinator.cache_blocks()` 按 `num_prompt_tokens` 与 `scheduler_block_size` 计算，覆盖同 Prompt 复发（封顶于 `num_prompt_tokens - 1`）与长延续的落脚点，确保请求至少在 Prompt 末尾留有可恢复状态；
   - **`shared_prefix_boundary`（读路径反馈分叉点）**：由读路径发现并记在请求上，专门把稀疏留存漏掉的跨请求共享前缀分叉点强制补录为 `True`。

**跨请求闭环演进**：以 `FullAttention`（`block_size = 64`）+ `SlidingWindow`（`block_size = 32`、滑窗需末 `2` 块、按需稀疏 `prefix_cache_retention_interval = 0`）连续处理三条共享 `512` Token 系统提示词的请求为例（`MambaManager` 在单块检查点粒度上遵循完全相同的闭环）：

1. **请求 A（`512` 系统提示词 + `488` 问题 A，总长 `1000`）**：写路径进入 `cache_blocks()`。`FullAttention` 全量登记 `[0, 960)`；`SlidingWindow` 按掩码仅将 `replay_boundaries` 对应的 Prompt 尾对齐滑窗（结束于 `960` 的末 `2` 块）标为 `True` 留存，中间位置 `512` 标 `False` 跳过。
2. **请求 B（相同 `512` 系统提示词 + 问题 B）**：
   - **读路径发现分叉点**：`get_computed_blocks()` 收敛中，`FullAttention` 命中 `[0, 512)`，`SlidingWindow` 在 `<= 512` 内无完整滑窗，共同命中收为 `L* = 0`。协调器上报 `num_uncached = 512`，`KVCacheManager` 在请求 B 上记下 `shared_prefix_boundary = 512`。
   - **写路径定向补录**：重算前 `512` Token 后进入 `cache_blocks()`，`SlidingWindowManager.reachable_block_mask()` 收到 `shared_prefix_boundary = 512`，将结束于 `512` 的末 `2` 个滑窗块标 `True` 补录进 `BlockHashToBlockMap`，其余无共享中间块仍保持 `False` 不占 LRU 配额。
3. **请求 C（相同 `512` 系统提示词 + 问题 C）**：读路径收敛时，`FullAttention` 与 `SlidingWindow` 在位置 `512` 双双命中，不动点直接收于 `L* = 512`。此后所有共享该系统提示词的请求均直接复用这 `512` Token，而无复用价值的中间块继续沿空闲队头快速回收。

<details markdown="1">
<summary>边界分析：非对齐 Prompt 长度与固定周期留存（1024 / 1025 / 1300 对照）</summary>

在常规模式（`enable_partial_hash_hits = False`、`use_eagle = False`）下，设 `alignment_tokens = scheduler_block_size = 256`，固定周期 `prefix_cache_retention_interval = 512`。

1. **零头 Token 经两道截断不参与缓存**：协调器先由 `_align_cacheable(num_tokens) = round_down(num_tokens, 256)` 向下取整，再由各 Manager 按 `num_full_blocks = min(num_tokens, num_hashed_tokens) // block_size` 仅登记满块。因此末尾不足 `256` 的零头（如 `1025` 的第 `1025` 个 Token）连满块哈希都尚未生成，保持未缓存态，待后续 Decode 填满至下一个对齐边界再处理。
2. **`replay_boundaries` 兜底复发上限**：非 EAGLE 时 `replay_boundaries(num_prompt_tokens) = (num_prompt_tokens - 1,)`，在掩码内向下对齐到 `256`（`aligned = (num_prompt_tokens - 1) // 256 * 256`），与固定周期 `512` 共同决定最终留存点：

| Prompt 长度 | `_align_cacheable` | 固定周期 `512` 留存点 | `replay_boundaries` 对齐点 | 最终留存点与复发效果 |
| --- | --- | --- | --- | --- |
| **`1024`**（恰落周期边界） | `1024` | `512, 1024` | `768` | **`512, 768, 1024`**：`1024` 服务更长延续；`768` 专门服务相同 `1024` Prompt 复发（受 `max_cache_hit_length = 1023` 封顶，无法命中 `1024`） |
| **`1025`**（多出 `1` Token） | `1024`（零头截掉） | `512, 1024` | `1024` | **`512, 1024`**（无需再钉 `768`）：复发 `1025` 时上限为 `1024`，直接命中 `1024` 仅重算末 Token |
| **`1300`**（跨过 `1280`） | `1280`（零头截掉） | `512, 1024` | `1280` | **`512, 1024, 1280`**：`1280` 虽不在 `512` 周期上，但由 `replay_boundaries` 兜底钉住，避免复发退回 `1024` |

`replay_boundaries` 始终基于 `request.num_prompt_tokens` 计算，因此后续 Decode 跨过的新对齐边界仅受固定周期 `retention_interval` 制约。

</details>

<details markdown="1">
<summary>进阶联动：启用 Partial Block Caching 时的掩码与检查点差异</summary>

当混合模型满足 `partial_hash_hits_enabled`（含 `Mamba align` 且 `alignment_tokens` 降至 `hash_block_size`）时，满块固定周期留存不变，但写路径有四处联动变化：

1. **协调器取消粗取整**：`_align_cacheable(num_tokens)` 直接返回 `num_tokens`（避免重复登记已私有化的 Mamba 尾块），各组满块按自身 `block_size` 推进。
2. **满块掩码中 `reachable_boundaries` 按 `hash_block_size` 对齐**：`MambaManager.reachable_block_mask()` 的固定周期仍按 `retention_interval`（`scheduler_block_size` 的倍数）工作；`reachable_boundaries` 先向下取整到 `hash_block_size` 再映射至 `aligned // block_size - 1`（若 `aligned` 落在块内，则仅覆盖前一个满块，真正的块内边界交由 `_cache_partial_tail_block()` 登记）。若模型同时存在 `SWA` 组（仅当 `SWA.block_size == hash_block_size` 才允许开启细粒度），`retention_interval = None` 退化为全量登记，`>= 0` 仍按周期稀疏。
3. **`FullAttentionManager._cache_partial_tail_block()` 忽略 `retention_interval`**：全历史组始终密集缓存，直接登记 Prompt 末唯一的块内细哈希边界。
4. **`MambaManager._cache_partial_tail_block()` 按检查点来源分流**：
   - **内核导出内部 Prefill 检查点（`_checkpoints` 非空）**：仅当位置匹配 Prompt 可复用检查点、或落于满块边界且显式调用 `reachable_block_mask(..., retention_interval)` 返回保留、或等于 `shared_prefix_boundary` 时才覆写登记；三者皆不满足时主动调用 `_maybe_evict_cached_block()` 清除该槽位哈希。
   - **运行态尾槽（无内部检查点）**：要求 `num_tokens % hash_block_size == 0` 且等于 `latest_prompt_hash_boundary` 或 `shared_prefix_boundary`（不看 `retention_interval`）；落于块内时登记部分哈希并在下一步触发生产端反向 CoW。

</details>

### 3. `SingleTypeKVCacheManager` 契约边界与核心范式

协调器能够保持架构无关，依赖下层 `SingleTypeKVCacheManager`（`vllm/v1/core/single_type_kv_cache_manager.py:49`）提供的统一模板。基类为每个缓存组维护请求块表 `req_to_blocks`、前缀登记进度 `num_cached_block` 与 CoW/清零/卸载待提交队列，并沿五项正交契约向协调器暴露架构差异（装配时 `KVCacheSpecRegistry.get_manager_class()` 优先按组 `role` 覆写匹配，再沿 `KVCacheSpec` 的 MRO 解析）：

| 正交契约维度 | 关键方法 / 属性 | 向上屏蔽的架构差异 |
| --- | --- | --- |
| 前缀查询形状与粒度 | `find_longest_cache_hit` / `supports_fine_grained_hash_lookup` / `retains_longer_hit` | 连续前缀、定长尾窗、单点检查点以及细粒度/异池保留 |
| 历史跳过与回收上限 | `get_num_skipped_tokens` / `remove_skipped_blocks` / `max_admission_blocks_per_request` | 窗口外替换 `null_block` 与 `full_sequence_must_fit` 峰值上限 |
| 稀疏留存掩码 | `reachable_block_mask` | 写路径跳过不可达块并定向补录共享分叉点 |
| 块位置稳定性 | `has_positionally_stable_blocks` | 区分追加写块表与原地覆写循环状态（Mamba `align`） |
| 块池归属 | `block_pool` / 组 `role` 路由 | 共享 GPU 池与独立 Host 池分流 |

主流部署中的全部位置稳定注意力层均归结为**两类核心主干范式**，其余特化管理器与非位置稳定状态扩展（`MambaManager`、`HiSparse`）仅在特定正交维度上覆写基类契约。

#### （1）全历史向下封闭基准：`FullAttentionManager`

`FullAttentionManager` 是整个体系的基线实现：块表严格按位置追加写、随请求结束释放、写侧全量登记所有满块。它在异构协调中的核心地位来自两点：
- **向下封闭性**：若前缀 $[0, L)$ 合法命中，任意更短前缀 $[0, L')$ 自动合法且只需截断尾部块表。这使 `HybridKVCacheCoordinator` 能把全历史组置于不动点循环首位快速收紧上界，并在后续轮次直接截断免重查；
- **细粒度扩展支持**：在启用 `enable_partial_hash_hits` 时，配合第三章的 `_cache_partial_tail_block()` 与消费端 CoW 将命中精度对齐到 `hash_block_size`。

#### （2）有限窗口可回收范式：`SlidingWindowManager`

`SlidingWindowManager` 代表所有“位置稳定、历史可回收”的局部注意力族，围绕滑窗依赖半径（`sliding_window - 1`，多模块 MTP 存在写入滞后时额外累加 `extra_retained_tokens`）改写了三项行为：
- **右向左定长窗口查询**：不要求从块 `0` 连续命中，而是按对齐边界由右向左扫描，找到连续 `cdiv(sliding_window - 1, block_size)` 个命中块即截停，左侧全以 `null_block` 占位；若无完整窗口段，则退回检查从块 `0` 开始的连续段。
- **安全边界外替换 `null_block`**：随 `safe_pos = max(0, total_computed - num_in_flight)` 推进，`remove_skipped_blocks()` 将结束位置早于保留起点的整块换为 `null_block` 并归还 `BlockPool`，保持逻辑下标连续的同时持续释放显存。
- **回收感知准入上限（`max_admission_blocks_per_request`）**：工厂 `get_manager_for_kv_cache_spec()` 按与启动期显存池测算同源的峰值公式注入单请求块数上限，防止开启 `full_sequence_must_fit` 时按全序列长度高估引发死锁或低估导致运行中途 OOM。

#### （3）其余特化与扩展范式速查

除两类主流位置稳定范式外，其余专用 Manager 在单一维度上覆写基类契约（`MambaManager` 与 `HiSparse` 细则见下方与第 4 节折叠说明）：

| Manager 类 | 覆写维度 | 核心机制 |
| --- | --- | --- |
| `SinkFullAttentionManager` | 构造期块对齐约束 | 继承 `FullAttentionManager`；断言 `sink_len` 为正且整除 `block_size`，保证前导 Sink 整块常驻 |
| `RSWAManager` | 中段掏空回收 | 继承 `FullAttentionManager`；`remove_skipped_blocks()` 掏空 `[cdiv(num_prompt_tokens, block_size), max(num_prompt_tokens, processed_computed_tokens - rswa_window) // block_size)` 换为 `null_block`，峰值显存压至 `O(num_prompt_tokens + rswa_window)` |
| `ChunkedLocalAttentionManager` | 分段起点匹配与越段释放 | 针对 Llama 4 分段局部注意力；跳至当前段起点 `(max_length // attention_chunk_size) * attention_chunk_size` 向右匹配，越段整体释放前段并带准入上限（要求禁用 EAGLE、`DCP = PCP = 1` 且块长等于对齐粒度） |
| `CircularBufferManager` | 固定单块环 + 退出 APC | 针对 Flash `G3` 压缩器环；关闭细粒度查询并退出 APC，经 `_claim_ring_block()` 为每条请求一次性借出 1 块循环覆写至释放 |
| `CrossAttentionManager` | 编码器静态配块 + 退出 APC | 针对 Whisper / Mllama；退出本地 APC，由协调器将配块长度切换为 `num_encoder_tokens` 一次性分配至结束 |
| `MambaManager`（`align` 模式） | 非位置稳定原地状态 | 唯一声明 `has_positionally_stable_blocks = False` 的管理器，服务 Mamba / GDN / KDA 等线性注意力状态缓存 |

<details markdown="1">
<summary>扩展范式细节：非位置稳定状态管理器 MambaManager（align 模式）</summary>

Mamba / SSM / 线性注意力维护随序列单向演进的循环压缩状态，同一物理槽位会被后续 Token 原地覆写。当前基线开启 APC 要求 `mamba_cache_mode == "align"`（非 `align` 模式走位置稳定常规分配），由此衍生出五项特化机制：

1. **最右单点检查点命中**：`find_longest_cache_hit()` 不要求连续块，仅在 `max_length` 内由右向左找到**最右的单个精确 checkpoint 块**（支持按 `hash_block_size` 细粒度探测），左侧所有槽位填 `null_block`。
2. **Prefill 末段内部检查点与反向 CoW**：Prefill 末尾满足预算条件时通过 `_needs_internal_checkpoint()` 保留对齐边界检查点；若运行中请求为 Prompt 部分尾边界登记了检查点，下一步覆写前触发第三章所述的生产端反向 CoW 保留只读副本。
3. **同一步未算完准入哨兵**：`cached_blocks_this_step` 记录本步刚登记哈希但 GPU 尚未算完的状态块（每步开头由 `new_step_starts()` 清空）；同一步后续请求若命中该块，`get_num_blocks_to_allocate()` 返回 `pool_capacity + 1` 哨兵将其延后至下一步。
4. **投机解码零拷贝重定位**：投机验证移动状态槽位时，若旧槽持有独占且未登记哈希的真实块，`_relocate_speculative_block()` 直接将旧槽置 `null_block` 并把原 `block_id` 移至新槽，免除显存拷贝。
5. **精确边界状态卸载**：因非位置稳定块表无法供外部 Connector 按位置扫描，已提交检查点与反向 CoW 副本经 `take_boundary_state_offloads()` 以 `(req_id, group_id, block, boundary_tokens)` 精确交接（生产请求恰落该边界且无在途 Token 时经 `finalize_partial_tail_offload()` 零拷贝移交原块）。

</details>

### 4. 典型异构协同闭环

将上述跨组契约、读—写闭环与专用 Manager 放回真实模型，主流全历史 + 局部窗口架构的典型代表为 **DeepSeek-V4.1-Flash（`Full + SWA + Circular`）**：

Flash 的四个缓存组分别由 `SlidingWindowManager`（`G0`/`G1`）、`FullAttentionManager`（`G2`）与 `CircularBufferManager`（`G3`）管理，共享同一个 GPU `BlockPool`：
- **主动退出收敛防短板**：若让仅保留 128 Token 窗口的 `G0`/`G1` 或单块工作环 `G3` 参与跨组收敛，`G2` 数万 Token 的长历史命中会被短窗截断甚至清零。因此 `G0`/`G1` 声明 `prefix_cacheable=False` 与 `prefix_replay_tokens=128`，`G3` 声明 `prefix_cacheable=False`，在 `verify_and_split_kv_cache_groups()` 中移出收敛集合。
- **主干收敛 + 调度有界重放**：`HybridKVCacheCoordinator` 仅对 `G2` 查前缀并交付完整长历史 `hit_length`；调度器再依据 `prefix_replay_tokens` 回退至 `replay_start = hit - min(128, hit)`，通过 128 Token 的有界重算（Bounded Replay）现场重建 `G0`/`G1` 滑窗状态与 `G3` 压缩器工作环（完整单步追踪见[调度器与单步执行闭环篇第二章]({% link _drafts/vllm_v1_scheduler_kv_cache.md %}#slice-c-replay)）。

<details markdown="1">
<summary>进阶扩展：Hybrid SSM（Full + Mamba align）的全历史与检查点协同</summary>

Attention 与 Mamba / 线性注意力混合架构（如 Qwen3-Next、Kimi-Linear、Jamba）在开启细粒度部分命中（`enable_partial_hash_hits = True`）时，完整串起第二至四章的扩展机制：
- **读路径细粒度收敛与反馈**：`HybridKVCacheCoordinator` 将 `FullAttentionManager` 与 `MambaManager` 编入 `attention_groups`，把 `alignment_tokens` 降至 `hash_block_size`，经一轮不动点迭代收敛至 $L^\ast$，同时经 `longest_hit_length - L*` 反馈 `shared_prefix_boundary`。
- **准入锁定与双模式 CoW**：`allocate_new_computed_blocks()` 以两阶段锁定防止 `Full` 组借块驱逐 `Mamba` 组尚未 `touch()` 的命中检查点；命中落在块内边界时，`Full` 组与新入批 `Mamba` 组触发消费端 CoW，运行中 `Mamba` 组为持久化部分尾检查点触发生产端反向 CoW，并经 `cached_blocks_this_step` 哨兵延后同一步后续请求的过早命中。
- **写路径稀疏留存与精确卸载**：`MambaManager` 经 `reachable_block_mask()` 仅在周期边界、重放边界与共享分叉点保留检查点，投机推进中零拷贝重定位状态槽，并经 `take_boundary_state_offloads()` 向外部 Connector 精确交接检查点。

</details>

<details markdown="1">
<summary>进阶扩展：HiSparse 异池协同对统一协调契约的复用（Source + Hot + Resident）</summary>

面向超长上下文稀疏注意力的 **HiSparse** 展示了这套协调协议的可扩展边界——它将同一套逻辑稀疏缓存横向拆成三个互补的 `SingleTypeKVCacheManager`，叠加旁路 `HiSparseCoordinator`（`vllm/v1/hisparse/coordinator.py:88`）管理 Host 与 GPU 间的异步写回与取回，同时**无需改动 `KVCacheManager` 与 `HybridKVCacheCoordinator` 的顶层契约**：

- **`HiSparseSourceManager`（`role=HISPARSE_SOURCE`）**：继承 `FullAttentionManager` 复用全历史前缀命中与 CoW，经 `bind_host_pool()` 绑定独立 CPU `SharedEventQueueBlockPool`（独立容量与块号空间，共享 KV 事件队列）。它通过两项已有钩子融入主流程：声明 `retains_longer_hit = True` 在收敛裁剪阶段保留更长的 Host 前缀命中；GPU 准入估算平时返回 `0`，仅在 Host 池余量不足时返回 `gpu_capacity + 1` 哨兵阻塞主流程。页面落盘 Host 后由 `HiSparseCoordinator.publish_when_ready()` 发布哈希，Host CoW 经 `take_host_cow_copies()` 走专用 Connector。
- **`HiSparseResidentManager`**：退出本地 APC，在共享 GPU `BlockPool` 中充当写回缓存与常驻页表（未常驻页以 `null_block` 占位）。Host 写回完成后，`HiSparseCoordinator` 调用 `BlockPool.unpin_blocks()` 释放引用并挂接 `on_reuse` 回调——未覆写前仍可直接 GPU 命中，块池回收时回调 `drop_resident_page()` 将页表槽置回 `null_block` 并经 `take_residency_updates()` 增量下发 Worker。
- **`HiSparseHotManager`**：退出本地 APC，仅在请求恢复 Host 前缀、外部导入或被 `require_hot()` 激活时，按 `blocks_per_request` 从共享 GPU `BlockPool` 按需借出热区 scratch 块，使纯 GPU 阶段保持零热区开销。

</details>

---

## 五、分布式并行下的 KV 块映射与对齐 {#kv-distributed}

在多卡分布式部署中，核心设计目标是**让 EngineCore 调度侧始终面对单一、统一的逻辑块号空间，将切分与重排细节封装在规划期与 Worker 侧**。本章聚焦控制面契约与块映射规则；单引擎内 TP、PP、PCP 与 DCP 的数据面计算与集合通信闭环见[单引擎分布式并行篇]({% link _drafts/vllm_v1_distributed_single_engine.md %}#dist-cp-kv)，多引擎 DP 各自维护独立 KV 池的跨引擎协同机制见[大规模 MoE 分布式并行篇]({% link _drafts/vllm_v1_distributed_moe.md %}#moe-dp-lockstep)。

### 1. TP 与 PP 的全局组统一与容量对齐

启动规划阶段（`vllm/v1/core/kv_cache_planning.py`）通过三步抹平多卡拓扑差异：

1. **全局组并集与本地投影**：`get_global_kv_cache_groups()` 汇总所有 Worker 上报的层规格——同名层在 TP 间断言规格完全一致，不同 PP stage 的层取并集后统一完成分组编号；随后 `_project_kv_cache_groups_to_worker()` 为每个 rank 保留完全一致的全局组编号与顺序，仅过滤保留本 rank 实际持有的层名（不含本地层的组允许为空组）。
2. **跨 Rank 容量木桶对齐**：各 rank 按本地显存与张量布局独立测算可用块数（扣除 1 个 `null_block`），全局取最小值 $N = \min_r N_r$，并对显存更充裕的 rank 按统一的 $N$ 重新规划张量步幅与偏移。最终 `generate_scheduler_kv_cache_config()` 校验所有 rank 的 GPU/Host 容量一致，抽取代表规格交付调度器。
3. **TP 副本数识别**：`kv_cache_groups_tp_replicas()` 按各层 KV 头切分上限计算每组持有完全相同 KV 副本的连续 TP rank 数（取各层 `max(1, tp // max_tp_shards)` 的最大公约数；在 DCP 切分组上强制为 1），供外部 KV Connector 避免冗余传输。

### 2. DCP 与 PCP 的块粒度映射差异

上下文并行在 Decode 阶段（DCP）与 Prefill 阶段（PCP）采用截然不同的块视图策略，二者的边界需严格区分：

#### （1）DCP（Decode Context Parallel）：调度侧虚拟块扩张 + Worker 侧交错切分

对于开启 DCP 切分（`dcp_sharded=True`）的缓存组，涉及单卡物理块跨度 `block_size`、DCP 并行度 `dcp_world_size` 与交错粒度 `cp_kv_cache_interleave_size`：

- **控制面虚拟块跨度**：`resolve_dcp_kv_block_size()` 将单个物理块号在调度侧与各 Manager 中的逻辑跨度扩张为：

  ```python
  virtual_block_size = block_size * dcp_world_size  # dcp_sharded=True 时
  ```

  所有 DCP rank 共享同一整数块号 `block_id`，调度器与前缀缓存按虚拟块跨度 `virtual_block_size` 分配与对齐（`resolve_dcp_kv_cache_spec()` 仅构造逻辑规格副本供外部存储等组件查询，不改变 Worker 物理张量尺寸）。
- **Worker 侧物理归属与本地偏移**：每个 DCP rank（`0 <= dcp_rank < dcp_world_size`）在本地显存中仍只保存物理长度 `block_size` 的页。给定全局原始位置 `pos`，Worker 在 `_COMPUTE_SLOT_MAPPING_KERNEL` 中计算其逻辑块下标、归属 rank 与本地块内偏移：

  ```python
  virtual_block_idx = pos // virtual_block_size
  virtual_block_offset = pos % virtual_block_size
  owner_rank = (virtual_block_offset // cp_kv_cache_interleave_size) % dcp_world_size
  local_block_offset = (
      virtual_block_offset // (dcp_world_size * cp_kv_cache_interleave_size)
  ) * cp_kv_cache_interleave_size + (
      virtual_block_offset % cp_kv_cache_interleave_size
  )
  ```

  仅当 `owner_rank == dcp_rank` 时，该 rank 将该 Token 写入物理块 `block_table[virtual_block_idx]` 的本地槽位 `local_block_offset`（最终槽位号 `block_id * block_size + local_block_offset`）；其余 rank 写入 `PAD_SLOT_ID = -1` 跳过。未启用 DCP 切分的复制组直接按原位置本地写入。

**数值示例**：设 `block_size = 16`、`dcp_world_size = 2`、`cp_kv_cache_interleave_size = 4`，则控制面单个虚拟块跨度 `virtual_block_size = 32`：
- 位置 `[0, 3]`、`[8, 11]`、`[16, 19]`、`[24, 27]` 归属 rank 0，紧凑映射到 rank 0 物理块的 `[0, 15]`；
- 位置 `[4, 7]`、`[12, 15]`、`[20, 23]`、`[28, 31]` 归属 rank 1，紧凑映射到 rank 1 物理块的 `[0, 15]`。

#### （2）PCP（Prefill Context Parallel）：不扩张调度块跨度

与 DCP 不同，**PCP 不会把调度侧的逻辑块跨度乘以 PCP 并行度**。`Scheduler` 虽然持有实际的 `pcp_world_size` 用于批次协同，但在构造 `KVCacheManager` 时显式传入 `pcp_world_size=1`，使各组 Manager 的块长公式始终只受 DCP 影响。

Prefill 阶段的上下文并行切分完全在 Worker Runner 侧由 `PCPManager` 完成（负责按 rank 切分 Prefill 计算片段、收集并重排 slot mapping 与隐藏状态，当前主要面向 MLA，与 DCP 组合时面向稀疏 MLA），从而避免了调度块表与前缀哈希跨度在 Prefill 与 Decode 阶段之间发生不兼容变换。

---

## 六、设计总结与源码导航

vLLM V1 的 KV Cache 控制面由四层抽象协同管理异构缓存，各层的关键设计如下：
- **对象与契约层**：以统一逻辑块表寻址（`block_idx` → `block_id` → `state_idx`）、`KVCacheSpecRegistry` 策略路由与 `KVCacheManager` 五步编排，向上屏蔽不同注意力与压缩架构差异；
- **物理块池层**：以 `ref_cnt == 0` 队列互斥、双端 LIFO/LRU 分流、逆序归还和两阶段防自驱逐，实现 $O(1)$ 分配与零拷贝前缀复活；
- **前缀缓存层**：以链式哈希 + `extra_keys` 隔离多维上下文，沿整块主干完成索引读写；并在大块混合线性注意力场景下以 Partial Block Caching、消费端 CoW 与 Mamba 生产端反向 CoW 支持块内续写与状态导出；
- **异构协调与分布式层**：由 `KVCacheCoordinator` 对上以 `hit_length` 与 `num_blocks_to_allocate` 标量契约屏蔽异构性、对下通过 `SpecGroup` 归并、单调递减不动点收敛与写读留存闭环裁决跨组冲突，由 `SingleTypeKVCacheManager` 聚焦全历史与有限窗口两类主流范式并可扩展至单维特化、Mamba 非位置稳定状态与 HiSparse 异池协同，再经全局组编号、跨 rank 最小 `num_blocks` 对齐与 DCP 虚拟块扩张将多卡内存布局隐藏在单一整数块号空间之后。

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| 规格映射与管理器注册表 | `vllm/v1/kv_cache_spec_registry.py::KVCacheSpecRegistry` |
| 块对象、空闲队列与链式哈希 | `vllm/v1/core/kv_cache_utils.py::{KVCacheBlock,FreeKVCacheBlockQueue,hash_block_tokens,generate_block_hash_extra_keys,resolve_dcp_kv_block_size,resolve_cache_hit_alignment_tokens}` |
| 物理块池与前缀索引 | `vllm/v1/core/block_pool.py::{BlockPool,BlockHashToBlockMap}` |
| 准入水位、预留块与顶层契约 | `vllm/v1/core/kv_cache_manager.py::KVCacheManager` |
| 多组不动点收敛与两阶段防自驱逐 | `vllm/v1/core/kv_cache_coordinator.py::{KVCacheCoordinator,HybridKVCacheCoordinator,get_kv_cache_coordinator,replay_boundaries}` |
| 全谱系专用管理器与 CoW | `vllm/v1/core/single_type_kv_cache_manager.py::{SingleTypeKVCacheManager,FullAttentionManager,SlidingWindowManager,RSWAManager,ChunkedLocalAttentionManager,CircularBufferManager,MambaManager,SinkFullAttentionManager,CrossAttentionManager,HiSparseSourceManager,HiSparseHotManager,HiSparseResidentManager}` |
| 分层稀疏 Host/GPU 三元协调 | `vllm/v1/hisparse/coordinator.py::HiSparseCoordinator` |
| 全局分组、容量对齐与 TP 副本数 | `vllm/v1/core/kv_cache_planning.py::{get_global_kv_cache_groups,kv_cache_groups_tp_replicas}` |

### 系列前后衔接

- [启动与模型抽象]({% link _drafts/vllm_v1_startup.md %})：上游静态规划过程，完成 51 份 `KVCacheSpec` 收集、分组、Page Size 对齐、物理显存张量绑定并交付 `scheduler_kv_cache_config`。
- [调度器与单步执行闭环]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})：下游控制面消费方，围绕 `Scheduler.schedule()` / `update_from_output()` 追踪执行预算、队列状态机、DeepSeek-V4.1 Flash 运行切片、异步调度与抢占。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：数据面执行闭环，追踪 V2 `GPUModelRunner` 如何通过 `BlockTables` 同步增量块号、屏蔽滑窗前缀、计算物理槽位并执行块清零与 CoW 物理拷贝。
- [单引擎分布式并行]({% link _drafts/vllm_v1_distributed_single_engine.md %})：分布式体系第一层，承接本章第五章的全局组编号、TP 副本数与 DCP 虚拟块契约，展开单 `EngineCore` 内的通信底座、Executor 指令下发与 TP/PP/PCP/DCP 数据面执行。
- [大规模 MoE 分布式并行]({% link _drafts/vllm_v1_distributed_moe.md %})：分布式体系第二层，展开多个各自持有独立 `KVCacheManager` 与块池的 DP `EngineCore` 如何通过 Wave 协议与 Wide-EP 协同执行。
- [外部 KV 传输、PD 分离与分层卸载]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})：横向扩展篇，深入 KV Cache 超出单实例 GPU 显存边界后的 Connector 协议、NIXL PD 分离与多级分层卸载。
- [请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})：串联 Frontend、EngineCore、Scheduler 与 Worker 的端到端流式生成主线。
