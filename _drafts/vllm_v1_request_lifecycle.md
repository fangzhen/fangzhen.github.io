---
layout: post
title: "vLLM V1 架构与实现：请求生命周期"
tags: llm vllm architecture distributed-systems
date: 2026-10-30
update: 2026-11-23
featured: false
---

* TOC
{:toc}

## 请求生命周期的整体视角

将 decoder-only 语言模型变成可持续并发服务多用户的推理系统，核心问题在于跨进程分工与状态归属：协议接入与文本解码需要高并发非阻塞事件循环，调度决策需要集中掌握所有请求的进度与显存账本，模型前向与采样则需要贴近 GPU 显存做批量张量计算。

本文作为 vLLM V1 架构精读系列的总览与端到端闭环篇，沿一条流式 `POST /v1/chat/completions` 请求走完完整生命周期：**Frontend 负责协议接入、模板渲染、增量解码与 SSE 封装，ZMQ IPC 衔接跨进程消息，EngineCore 驱动调度与缓存账本，Worker 内的 V2 `GPUModelRunner` 将调度计划落实为模型前向与 GPU 采样。** 全文保持模型无关，完整覆盖端到端机制；涉及启动资源建立、异构缓存管理器和 GPU 核级执行的深度展开，分别衔接同系列其余三篇。

### 1. 核心组件职责与进程布局

Frontend 与 EngineCore 各自持有面向本层职责的请求对象：前端围绕文本增量、停止字符串与 HTTP 流状态展开，后端围绕 Token 进度、执行预算与物理块归属展开。

| 组件或对象 | 创建与持有者 | 核心职责与状态 |
| --- | --- | --- |
| API / Serving 层（`OpenAIServingChat`） | Frontend API Server 启动时创建 | 解析 OpenAI HTTP 协议、触发对话模板渲染与分词、封装 SSE 流式响应 |
| `AsyncLLM` / `InputProcessor` / `OutputProcessor` | Frontend 创建并持有 | 校验与封装输入、登记前端 `RequestState` 与 `RequestOutputCollector`、执行增量反分词与停止字符串检查 |
| `AsyncMPClient`（`EngineCoreClient`） | `AsyncLLM` 持有 | 通过 ZeroMQ 与 `MsgpackEncoder` / `MsgpackDecoder` 转发请求/中止指令并接收批量引擎输出 |
| `EngineCoreProc` / `EngineCore` | 独立后端进程初始化 | 用后台收发线程解耦 IPC，主循环串联请求登记、调度推进、模型执行与结果回填 |
| `Scheduler` / `KVCacheManager` | `EngineCore` 创建并持有 | 维护后端 `Request`、`WAITING` / `RUNNING` 队列、每步执行预算、前缀哈希索引与跨步物理块表 |
| `Executor` | `EngineCore` 创建并持有 | 按并行拓扑组织 Worker 调用（单卡 `UniProcExecutor` 同进程，多卡 `MultiprocExecutor` 独立进程） |
| `Worker` / V2 `GPUModelRunner` | `Executor` 初始化 `Worker`，`Worker` 创建 Runner | 管理 GPU 设备、模型权重与已绑定物理 KV Cache 张量；维护持久请求槽位、图派发、前向计算与 GPU 采样 |

这里的缓存管理存在清晰的跨进程边界：**CPU 侧 `KVCacheManager` 与 `BlockPool` 只分配和回收整数块号，GPU 侧已绑定缓存张量保存各层实际历史状态。** 运行期申请缓存块是在启动期预分配好的设备显存中获得块号使用权并更新映射表（详见[启动与模型抽象篇第三章]({% link _drafts/vllm_v1_startup.md %}#startup-state-layer)）。

```mermaid
flowchart TB
    subgraph FE["Frontend 进程（API Server / AsyncLLM）"]
        API["API Router / OpenAIServingChat<br/>HTTP 协议、OnlineRenderer 与 SSE"] --> LLM["AsyncLLM<br/>InputProcessor / OutputProcessor / Collector"]
        LLM --> Client["AsyncMPClient<br/>ZMQ ROUTER (出站) / PULL (入站)"]
    end
    subgraph BE["EngineCore 进程（EngineCoreProc）"]
        IO["收发线程<br/>ZMQ DEALER (入站) / PUSH (出站)"] --> Core["EngineCore 主循环<br/>step() / step_with_batch_queue()"]
        Core --> S["Scheduler / KVCacheManager<br/>请求进度账本与共享 BlockPool"]
        Core --> E["Executor<br/>UniProcExecutor / MultiprocExecutor"]
    end
    subgraph WK["GPU Worker 进程（位置由 Executor 决定）"]
        W["Worker / V2 GPUModelRunner<br/>RequestState / BlockTables / CUDA Graph / Sampler"]
        M["nn.Module 模型权重与已绑定 GPU KV Cache 张量"]
        W --> M
    end
    Client -->|"ADD / ABORT / UTILITY (Msgpack 帧)"| IO
    IO -->|"EngineCoreOutputs (Msgpack 帧)"| Client
    E -->|"execute_model() / sample_tokens()"| W
    W -->|"AsyncOutput → ModelRunnerOutput"| E
```

### 2. 端到端请求调用总链

下面用一张四段式调用树固定完整主线，并标明后文各章放大区域与同系列其余三篇的深入入口：

```text
[阶段 1：Frontend 接入与预处理（第二章放大）]
POST /v1/chat/completions (stream=true)
  → api_router.py::create_chat_completion() → OpenAIServingChat.create_chat_completion()
    ├─ OnlineRenderer.render_chat() → BaseRenderer.render_chat_async()      # 模板渲染与分词，产出 EngineInput
    └─ AsyncLLM.generate() → AsyncLLM.add_request()
         ├─ InputProcessor.process_inputs()                                 # 构造 EngineCoreRequest
         ├─ OutputProcessor.add_request() + RequestOutputCollector          # 登记前端状态与流式接收器
         └─ AsyncMPClient.add_request_async()                               # ZMQ ROUTER 发送 ADD 帧

[阶段 2：ZMQ IPC 与后端登记（第二章放大）]
EngineCoreProc.process_input_sockets() (DEALER 收帧线程)
  ├─ MsgpackDecoder 解码 → EngineCore.preprocess_add_request()              # Request.from_engine_core_request()
  └─ 写入 input_queue → 主循环 run_busy_loop() → EngineCore.add_request() → Scheduler.add_request()

[阶段 3：EngineCore 调度与 GPU 执行循环（第三、四章精讲；深入见调度篇 / Worker 篇）]
EngineCoreProc._process_engine_step() → EngineCore.step() / step_with_batch_queue()
  ├─ Scheduler.schedule() → KVCacheManager.{get_computed_blocks,allocate_slots}() → SchedulerOutput
  ├─ Executor.execute_model(SchedulerOutput) → Worker / V2 GPUModelRunner.execute_model()
  │    └─ 同步 RequestState / BlockTables → 匹配 CUDA Graph → prepare_inputs / prepare_attn → model forward
  ├─ Executor.sample_tokens(grammar_output) → GPUModelRunner.sample_tokens()
  │    └─ logits_indices 切片 → compute_logits() → Sampler → AsyncOutput (copy stream D2H) → ModelRunnerOutput
  └─ Scheduler.update_from_output()                                         # 结算进度、校验停止条件、释放安全块 → EngineCoreOutputs

[阶段 4：结果回传、增量解码与 SSE 出站（第五章放大）]
EngineCoreProc.process_output_sockets() (PUSH 发帧线程) → AsyncMPClient (PULL 接收任务)
  → AsyncLLM._run_output_handler() → OutputProcessor.process_outputs()
    ├─ IncrementalDetokenizer.update() + check_stop_strings()               # UTF-8 增量解码与前端停止串判定
    ├─ req_state.queue.put(RequestOutput)                                   # 合并写入 RequestOutputCollector
    └─ [若前端命中停止串且后端未停] AsyncMPClient.abort_requests_async()    # 回发 ABORT 帧中止后端
  → AsyncLLM.generate() 产出 RequestOutput → OpenAIServingChat 封装 SSE chunk → 客户端（终结发送 [DONE]）
```

### 3. 源码基线与阅读边界

- **固定源码基线**：vLLM 提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)（2026-10-29），所有代码路径均相对于该仓库根目录。
- **运行拓扑与执行器路径**：单个 Python API Server、多进程 EngineCore（`AsyncMPClient` ↔ `EngineCoreProc`）、执行侧统一采用 **V2 Runner**，即 `vllm/v1/worker/gpu/model_runner.py::GPUModelRunner`。**V1 是引擎架构名称，V2 Runner 是该架构下的新一代 GPU 执行侧实现**（同一提交保留的旧版 `vllm/v1/worker/gpu_model_runner.py` 不在本文主线内）。
- **场景假设**：以纯文本、无投机解码、使用本地 KV 缓存的流式对话请求作为主线；多模态特征、投机草稿与外部 KV Connector 作为扩展分支在对应接口处点出。

---

## 一、跨层请求表示与端到端协作

同一个请求在穿过协议层、调度层、执行层与输出层时，形态逐级收敛又逐级还原。协议层面向文本与 HTTP 参数，引擎与调度层面向整数 Token ID 与块号，执行层面向批次展平张量，输出层再恢复面向用户的 UTF-8 文本流：

```text
ChatCompletionRequest               HTTP 协议载荷（messages、stream、temperature 等）
  → EngineInput                     Renderer 渲染与分词后的前端输入封装
  → EngineCoreRequest               前端标准化后的跨进程请求（含内部 request_id 与 SamplingParams）
  → Request                         调度侧跨步持久维护的可变状态对象
  → SchedulerOutput                 单调度步的工作分配与增量块表指令
  → ModelRunnerOutput               执行侧回传的有效采样 Token 与可选概率/传输结果
  → EngineCoreOutputs               按 client_index 聚合的批量引擎输出
  → RequestOutput                   前端完成增量解码后的单请求输出对象
  → SSE (text/event-stream)         符合 OpenAI 协议的流式文本帧
```

| 交接边界 | 表示转换目的 | 携带数据与下游消费者 |
| --- | --- | --- |
| HTTP → `EngineInput` → `EngineCoreRequest` | 将对话消息和 HTTP 参数归一化为与协议解耦的引擎输入 | 内部/外部请求 ID、`prompt_token_ids`、`SamplingParams`、到达时间等，经 IPC 发往 EngineCore |
| `EngineCoreRequest` → `Request` | 为请求建立跨调度步持续演进的可变进度账本 | 完整 Token 序列、输出列表、已算进度、在途计数与状态机，由 `Scheduler` 持有 |
| `Request` → `SchedulerOutput` | 将多请求长期状态投影为单次前向的增量执行计划 | 新请求初始化数据、续跑请求增量块号、每请求 `num_scheduled_tokens` 与终结列表，交予 `Worker` |
| 执行 → `ModelRunnerOutput` | 历史 KV 留驻显存，仅将轻量采样结果回传控制面 | 批次 `req_ids`、每请求有效 `sampled_token_ids`、可选 `logprobs` 与 Connector 结果，交予 `Scheduler` |
| 回填 → `EngineCoreOutputs` | 按客户端标识打包同一步内多个请求的更新，减少 IPC 次数 | 单请求 `EngineCoreOutput` 列表、统计信息与结束集合，发回 `AsyncMPClient` |
| `EngineCoreOutputs` → `RequestOutput` → SSE | 完成跨 Token 边界的文本反分词、增量合并与协议序列化 | 文本增量、Token 列表、结束原因与统计，由 `OpenAIServingChat` 输出为 SSE 帧 |

这条演进链对应两类不同的生命周期：**`Request`（后端）与前端 `RequestState` 跨步持续存在，`SchedulerOutput` 与 `InputBatch` 仅描述当前单个调度步。** 后续步骤中，Worker 已常驻保存请求历史与块表，仅接收增量更新。

```mermaid
sequenceDiagram
    autonumber
    actor User as "HTTP 客户端"
    participant FE as "Serving / AsyncLLM / AsyncMPClient"
    participant Core as "EngineCoreProc / EngineCore"
    participant S as "Scheduler / KVCacheManager"
    participant W as "Executor / Worker / V2 Runner"

    User->>FE: "POST /v1/chat/completions (stream=true)"
    FE->>FE: "Chat Template 渲染、分词、构造 EngineCoreRequest"
    FE->>FE: "登记 OutputProcessor 与 RequestOutputCollector"
    FE->>Core: "ZMQ ROUTER→DEALER：ADD + EngineCoreRequest"
    Core->>Core: "preprocess_add_request() → Request 入 WAITING"

    loop "每个调度步，直至请求终结"
        Core->>S: "schedule()"
        S->>S: "扣减预算、查前缀缓存、allocate_slots() 借块"
        S-->>Core: "SchedulerOutput"
        Core->>W: "execute_model(SchedulerOutput)"
        W->>W: "同步状态、匹配 CUDA Graph、前向并写 GPU KV"
        Core->>W: "sample_tokens(grammar_output)"
        W-->>Core: "AsyncOutput → ModelRunnerOutput"
        Core->>S: "update_from_output()"
        S->>S: "接纳有效 Token、校验后端停止条件、安全释放块"
        S-->>Core: "EngineCoreOutputs"
        opt "本步产出有效输出或状态结束"
            Core-->>FE: "ZMQ PUSH→PULL：EngineCoreOutputs"
            FE->>FE: "增量反分词、Stop String 检查、写入 Collector"
            opt "前端命中 Stop String 且后端尚未终止"
                FE->>Core: "ZMQ ROUTER→DEALER：ABORT"
            end
            FE-->>User: "SSE data: {delta chunk}"
        end
    end
    FE-->>User: "SSE data: [DONE]"
```

上图呈现单个请求的逻辑依赖。实际运行中，批队列异步调度可让下一个批次的 CPU 调度准备与当前批次的 GPU 计算重叠；同时，尚未处理完的 Prompt Chunk 只写入 KV 缓存，本步无有效生成 Token。

---

## 二、请求入站预处理与 IPC 传输 {#lifecycle-ingress}

本章放大请求从进入 FastAPI 路由到落入后端 `Scheduler.waiting` 队列的完整前端与跨进程路径。模型配置、分词器与 Renderer 实例在服务启动期即已就绪（见[启动与模型抽象篇第一章]({% link _drafts/vllm_v1_startup.md %}#startup-baseline)），运行期直接复用。

### 1. 核心数据结构：`EngineCoreRequest`

Frontend 与 EngineCore 之间的入站契约是 `EngineCoreRequest`（`vllm/v1/engine/__init__.py:137`）。它剥离了 HTTP 协议与原始对话文本，仅保留后端调度和执行所需的标准化字段：

```python
# vllm/v1/engine/__init__.py:137（核心字段示意，保留基线真实命名）
class EngineCoreRequest(msgspec.Struct, array_like=True, omit_defaults=True):
    request_id: str                           # 内部唯一 ID（默认在外部 ID 后追加 8 字符随机后缀）
    prompt_token_ids: list[int] | None        # 已分词的 Prompt Token ID 序列
    mm_features: list[MultiModalFeatureSpec] | None  # 按占位符排序的多模态特征列表（纯文本为 None）
    sampling_params: SamplingParams | None    # 采样规则，内含 temperature / max_tokens / stop / eos_token_id 等
    pooling_params: PoolingParams | None      # 池化模型参数（生成路径为 None）
    arrival_time: float                       # 请求到达时间戳
    lora_request: LoRARequest | None          # 可选 LoRA 适配器标识
    cache_salt: str | None                    # 前缀缓存隔离盐值
    data_parallel_rank: int | None            # 可选 DP 路由目标 rank
    client_index: int = 0                     # AsyncMPClient 发送前填入，标识回传目标前端
    priority: int = 0                         # 调度优先级
    external_req_id: str | None = None        # 面向外部协议的原始请求 ID
    resumable: bool = False
```

需要注意两处实现细节：第一，**`EngineCoreRequest` 没有顶层 `eos_token_id` 字段**，默认 EOS Token ID 由 `InputProcessor.process_inputs()` 从 Renderer / generation config 读取后写入 `SamplingParams.eos_token_id`；第二，`AsyncLLM` 通过 `assign_request_id()` 将外部请求 ID 保存在 `external_req_id`，并为后端分配带随机后缀的内部 `request_id`，防止外部重用 ID 引发引擎内状态碰撞。

### 2. HTTP 接入、对话渲染与 `AsyncLLM` 登记

流式对话请求进入 FastAPI 后，沿 Serving 层 → Renderer → `AsyncLLM` → `InputProcessor` / `OutputProcessor` 依次完成协议校验、文本转 Token 与前端状态登记：

```text
POST /v1/chat/completions
  → vllm/entrypoints/openai/chat_completion/api_router.py::create_chat_completion()  # 路由入口
    → OpenAIServingChat.create_chat_completion()                                     # serving.py:287
      ├─ render_chat_request() → OnlineRenderer.render_chat()                        # renderers/online_renderer.py:234
      │    └─ OnlineRenderer.preprocess_chat() → BaseRenderer.render_chat_async()    # renderers/base.py:1382
      │         ├─ render_messages_async()     # 应用 Chat Template（如 HfRenderer.safe_apply_chat_template）
      │         ├─ tokenize_prompts_async()    # 将渲染后文本编码为 Token IDs（复用已转发 prompt IDs 时跳过）
      │         └─ process_for_engine_async()  # 组装带到达时间的 EngineInput
      ├─ 构造请求 ID 与 SamplingParams（映射 temperature / top_p / stop / max_tokens 等）
      ├─ 调用 engine_client.generate(engine_input, sampling_params, sub_request_id, ...)
      │    └─ AsyncLLM.generate()                                                    # v1/engine/async_llm.py:726（异步生成器）
      │         └─ AsyncLLM.add_request()                                            # v1/engine/async_llm.py:397
      │              ├─ 构造 EngineCoreRequest：
      │              │    ├─ 已渲染 EngineInput → 直接调用 InputProcessor.process_inputs() # input_processor.py:382
      │              │    └─ 原始文本 prompt → 走 process_inputs_async()（转入线程池避免阻塞事件循环）
      │              ├─ assign_request_id() 保存 external_req_id 并生成内部 request_id
      │              ├─ 确保后台输出处理协程 _run_output_handler() 已启动
      │              ├─ 创建 RequestOutputCollector(output_kind, request.request_id)
      │              │    （若 n > 1，通过 ParentRequest 分裂子请求并共享同一个 collector）
      │              └─ _add_request()                                               # async_llm.py:567
      │                   ├─ output_processor.add_request(request, prompt_str, parent_req, ..., queue=collector)
      │                   └─ await engine_core.add_request_async(request)            # 移交 IPC 客户端
      └─ 将异步生成器包装进 chat_completion_stream_generator() 与 StreamingResponse 返回
```

这条前端管线有三个工程设计要点：

- **避免重复分词与事件循环阻塞**：OpenAI Serving 路径在 `OnlineRenderer.render_chat()` 阶段已完成模板展开与分词，产出 `EngineInput` 后进入 `AsyncLLM.add_request()` 直接走同步 `InputProcessor.process_inputs()` 组装 `EngineCoreRequest`；若调用方直接传入未渲染的原始字符串，`AsyncLLM` 则经 `process_inputs_async()` 将分词等 CPU 密集工作放入线程池执行，保持 asyncio 事件循环畅通。
- **先登记前端再发往后端**：`_add_request()` 先调用 `output_processor.add_request()` 建立前端 `RequestState` 并绑定 `RequestOutputCollector`，再发送后端 `ADD` 消息。这样可以保证即便后端极快返回首帧输出，前端输出协程也能立即查到对应的接收队列。
- **`RequestOutputCollector` 的定位**：它由 `AsyncLLM` 为每个用户请求创建，内部仅维护单个暂存输出与一个 `asyncio.Event`，承担前端后台输出协程与 `AsyncLLM.generate()` 之间的无锁式异步交接，并能在下游消费较慢时合并未消费增量；后端的等待与运行队列则由 `Scheduler` 独立维护。

### 3. ZMQ IPC 通道与 `EngineCoreProc` 请求初始化 {#lifecycle-ipc}

多进程部署下，`AsyncMPClient`（`vllm/v1/engine/core_client.py:1159`）与 `EngineCoreProc`（`vllm/v1/engine/core.py:1207`）通过两条独立的 ZeroMQ 通道隔离入站控制与出站结果，配合 `vllm/v1/serial_utils.py` 中的 `MsgpackEncoder` / `MsgpackDecoder` 完成零拷贝友好的多帧序列化（主结构体走 Msgpack，大张量或缓冲区附加为独立二进制帧）：

| IPC 通道 | Socket 角色与拓扑 | 帧结构与承载消息 |
| --- | --- | --- |
| 请求与控制通道（Frontend → EngineCore） | 前端 bind `ZMQ ROUTER` → 后端 connect `ZMQ DEALER` | 发出 `[engine_identity, request_type.value, *msgpack_frames]`（`DEALER` 剥离首帧路由标识）；`EngineCoreRequestType` 为单字节枚举：`ADD=0x00`、`ABORT=0x01`、`START_DP_WAVE=0x02`、`UTILITY=0x03`（另有 `EXECUTOR_FAILED=0x04`、`WAKEUP=0x05` 内部哨兵） |
| 结果回传通道（EngineCore → Frontend） | 后端 connect `ZMQ PUSH` → 前端 bind `ZMQ PULL` | 序列化后的 `EngineCoreOutputs` 帧；由 `AsyncMPClient` 后台接收协程 `recv_multipart()` 解码，将普通输出放入 `outputs_queue`，`UtilityOutput` 单独结算 |

> 多实例数据并行（DP）下还存在可选的 DP Coordinator 控制与统计链路（`XPUB`/`XSUB` 与 `PUSH`/`PULL`），用于波次协调与负载均衡统计，与单请求的 `ROUTER`/`DEALER` 数据通道相互独立。

后端 `EngineCoreProc` 用“**独立收发线程 + 内存队列 + 主循环**”结构把网络 I/O、反序列化与核心调度/GPU 执行解耦：

```text
[后端输入线程：EngineCoreProc.process_input_sockets()]           # v1/engine/core.py:1990
  ├─ 从 DEALER socket 接收多帧，按首字节 EngineCoreRequestType 分发 MsgpackDecoder 解码
  ├─ ADD：调用 EngineCore.preprocess_add_request(request)        # v1/engine/core.py:1168
  │    ├─ 更新多模态接收端缓存
  │    ├─ Request.from_engine_core_request(request)              # 构造后端可变 Request 对象
  │    └─ 若启用结构化输出，初始化 grammar 编译器
  │    → 将 (ADD, (req, current_wave)) 写入 self.input_queue
  └─ ABORT：同时写入 self.aborts_queue（供模型执行后优先结算）与 self.input_queue（与 ADD 保序）

[后端主线程：EngineCoreProc.run_busy_loop()]                     # v1/engine/core.py:1669
  ├─ _process_input_queue() → _handle_client_request()           # v1/engine/core.py:1799
  │    ├─ ADD → EngineCore.add_request(req, current_wave) → Scheduler.add_request(req)  # 入 WAITING 队列
  │    ├─ ABORT → EngineCore.abort_requests(req_ids) → Scheduler.finish_requests(..., FINISHED_ABORTED)
  │    └─ UTILITY → 执行控制方法并返回 UtilityOutput
  ├─ _process_engine_step() → 调用 self.step_fn()                # step() 或 step_with_batch_queue()
  └─ 将非空 (client_index, EngineCoreOutputs) 写入 self.output_queue

[后端输出线程：EngineCoreProc.process_output_sockets()]          # v1/engine/core.py:2099
  └─ 从 output_queue 取出结果 → 填入 engine_index → MsgpackEncoder 编码 → 经 PUSH socket 发回对应前端
```

请求进入 `Scheduler.waiting` 队列后，前端入站与跨进程交接全部完成，何时进入 GPU 批次以及每步计算多少 Token 均交由调度循环决策。

---

## 三、调度循环、动态组批与前缀复用 {#lifecycle-scheduling}

进入后端循环后，`EngineCore` 持续把活跃请求编排为一个个计算批次。本节提炼驱动主线、双约束调度规则、A/B/C 动态组批实例与前缀缓存复用机制；关于多组异构缓存管理器、块池与前缀缓存算法的完整展开见[KV Cache 管理与核心算法篇]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-runtime-objects)，关于单步调度闭环、抢占与外部 KV 接入见[调度器与单步执行闭环篇]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})。

### 1. `EngineCore` 驱动循环与预算/缓存约束

一次单步推进在同步路径（`EngineCore.step()`，`vllm/v1/engine/core.py:674`）上呈现清晰的四步闭环：

```text
Scheduler.schedule()                                 # 选出本步批次与增量块表，产出 SchedulerOutput
  → Executor.execute_model(SchedulerOutput)          # 提交模型前向计算（CPU 并行准备可选语法掩码）
  → Executor.sample_tokens(grammar_output)           # 词表投影与 GPU 采样，产出 ModelRunnerOutput
  → Scheduler.update_from_output(...)                # 接纳有效输出、检查停止条件、回收安全块，产出 EngineCoreOutputs
```

当 `max_concurrent_batches > 1`（例如开启异步调度或流水线并发）时，`EngineCoreProc` 自动切换为 `EngineCore.step_with_batch_queue()`（`vllm/v1/engine/core.py:715`）：主循环把每个已提交批次的 `(future, scheduler_output, exec_future)` 压入有界双端队列 `batch_queue`，在队未满时先返回继续调度下一批，从而将批次 $$t+1$$ 的 CPU 调度准备与批次 $$t$$ 的 GPU 计算重叠；随后按 FIFO 顺序弹出最早批次并调用 `future.result()`（由 Executor 将 Worker 侧 `AsyncOutput` 解包为 `ModelRunnerOutput`）结算给 `Scheduler.update_from_output()`（详见[调度器与单步执行闭环篇第三章]({% link _drafts/vllm_v1_scheduler_kv_cache.md %}#kv-async-scheduling)）。

`Scheduler.schedule()` 用统一的 Token 进度衡量所有请求：未处理完 Prompt 的请求缺口来自已知输入，Decode 请求缺口来自刚采样得到、尚未写入 KV 缓存的新 Token。每步严格执行“**先推进 `RUNNING`、再准入 `WAITING`**”的次序，并受两类性质不同的资源共同约束：

| 资源维度 | 生命周期 | 作用机制与典型表现 |
| --- | --- | --- |
| 执行预算（`token_budget` / `input_budget`） | 每步重置（上限由 `max_num_batched_tokens` 等配置决定） | 限制单步前向总计算量与 Runner 输入槽位；超长 Prompt 由此被自动切分为多个 Prefill Chunk 跨步推进 |
| KV 缓存容量（`KVCacheManager.allocate_slots()`） | 跨步持续占用，直至请求结束或抢占后安全归还 | 每次入选候选请求都须先通过块池容量检查；一个单 Token Decode 跨越块边界时需借新块，一大段 Prefill Chunk 若命中前缀则可能几乎不耗新块 |

理解调度状态时需把握两点核心边界：

- **`RUNNING` 包含正在分块 Prefill 的请求**：只要请求从 `WAITING` 被准入执行，状态即转为 `RUNNING`，后续分块按在途请求优先推进，直到整个 Prompt 与生成阶段全部完成。
- **进度账本与异步安全保护**：`Request.num_computed_tokens` 是调度侧的乐观推进边界，在 `schedule()` 末尾即提前递增；在异步调度（`AsyncScheduler`）下，调度器额外通过 `num_output_placeholders` 记录尚未回传的占位生成长度，并通过 `num_in_flight_tokens` 与延迟释放队列确保 GPU 仍在读取的历史页面不会被提前回收。若 `RUNNING` 请求分配新块失败，调度器按优先级或队尾抢占受害者请求，回收其块引用并将它放回 `WAITING` 队首等待恢复。

### 2. 多请求动态组批与展平张量示例

以一个模型无关的三请求场景直观说明批次如何跨步演化：请求 A 含 128 Token Prompt，按每块 64 Token 分块 Prefill；请求 B 已在 Decode 阶段，本步待处理位置 900；请求 C 含 32 Token Prompt，在第 1 步结束后到达。假设预算与缓存均充足、无前缀命中且 A、C 在 Prompt 完成后均继续生成：

| 调度步 | 请求 A 的工作 | 请求 B 的工作 | 请求 C 的工作 | 本批实际输入 Token 数 |
| --- | --- | --- | --- | --- |
| 第 1 步 | Prefill `[0, 64)`，仅建缓存、无有效生成输出 | Decode 位置 `900`，产出新 Token | 尚未到达 | `65` |
| 第 2 步 | Prefill `[64, 128)`，产出首个生成 Token `y0` | Decode 位置 `901`，产出新 Token | Prefill `[0, 32)`，产出首个生成 Token `z0` | `97` |
| 第 3 步 | Decode 位置 `128`（输入 `y0`），建 `y0` 缓存并产 `y1` | Decode 位置 `902`，产出新 Token | Decode 位置 `32`（输入 `z0`），建 `z0` 缓存并产 `z1` | `3` |

第 2 步在同一次前向中同时混合了两个 Prefill（A 的末块与 C 的全量）和一个 Decode（B）；到第 3 步，三者自然收敛为三个单 Token Decode。为了消除不同长度请求之间的填充浪费，Runner 将本步所有选中 Token 拼接成一维展平数组，再通过 CSR 前缀和边界 `query_start_loc` 与各请求可见总长 `seq_lens` 区分归属。以第 1 步为例：

```text
input_ids       = [A 的 64 个 Token | B 的 1 个 Token]     # 长度 65 的扁平输入向量
positions       = [0, 1, ..., 63    | 900]                # 每个输入 Token 在各自序列中的绝对位置
query_start_loc = [0, 64, 65]                             # A 占切片 [0, 64)，B 占切片 [64, 65)
seq_lens        = [64, 901]                               # 本步结束时两请求各自的因果可见总长度
```

由此可见，vLLM 中的“一个 batch”并非固定绑定在一起的静态请求组，而是**每个调度步按预算与缓存实时拼装出的 Token 工作集合**；每个请求的完整历史与块表跨步保留，本步只计算尚未覆盖的增量区间。

### 3. 前缀缓存复用与边界约束

新到达或被抢占后恢复的请求进入准入阶段时，调度器先调用 `KVCacheManager.get_computed_blocks()` 查询可复用的已有前缀。`BlockPool` 为完整填满的逻辑块建立内容前缀哈希索引，通过引用计数保护在途请求正使用的物理块，并用空闲队列管理可借出容量：

- **零引用保活与 LRU 淘汰**：请求结束释放块引用时，引用计数归零的已缓存块不会立即清除内容，而是保留哈希映射并插入空闲队列尾部（无哈希块放头部优先复用）。后续请求只要在该块被新分配淘汰前命中同一前缀哈希，即可直接递增引用计数并挂入自身块表，省去重复计算。
- **末 Token 重算约束**：对生成请求，即便整段 Prompt 全部命中本地前缀缓存，`get_max_cache_hit_length()` 仍将最大复用长度限制在 `len(prompt) - 1`，刻意保留最后一个 Prompt Token 参与一次前向计算以产出首步采样所需的 logits。

对于 DeepSeek-V4.1-Flash 这类同时包含全量压缩历史、滑动窗口与环形缓冲的混合缓存模型，前缀复用还受各组缓存类型与对齐边界共同约束（例如命中长历史后触发 128 Token 的 SWA bounded replay 重建私有滑窗状态），完整追踪见[KV Cache 管理与核心算法篇第一章块表寻址]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-block-table)及[调度器与单步执行闭环篇第二章切片 B、C]({% link _drafts/vllm_v1_scheduler_kv_cache.md %}#slice-c-replay)。

---

## 四、模型执行、图匹配与 GPU 采样 {#lifecycle-execution}

`SchedulerOutput` 经由 `Executor` 下发到 GPU `Worker` 后，V2 `GPUModelRunner`（`vllm/v1/worker/gpu/model_runner.py`）负责在 GPU 上完成单步状态同步、输入构建、模型前向与采样。完整的四步执行管道、Flash 40 层前向及 `DeepseekV41ModelState` 特化见[Worker 与 ModelRunner 篇]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-state-dispatch)。

### 1. V2 Runner 状态维护与执行准备四要素

为了避免每步重新搬运整段 Prompt 或重复分配设备显存，V2 Runner 将运行期状态分为三层：

- **跨步持久容器**：`RequestState`（`vllm/v1/worker/gpu/states.py`）为每个活跃请求分配固定槽位下标，在 UVA/GPU 上持久保存 `all_token_ids`、`prefill_len`、`num_computed_tokens` 与 GPU 常驻的 `last_sampled_tokens`；`BlockTables`（`vllm/v1/worker/gpu/block_table.py`）持久维护各缓存组块表，每步通过 `apply_staged_writes()` 批量提交新增块号。
- **预分配复用缓冲**：`InputBuffers`（`vllm/v1/worker/gpu/input_batch.py`）在启动期按最大批容量预分配静态 GPU 张量，供每步原地覆写，同时作为 CUDA Graph 的固定输入地址。
- **单步批次视图**：`InputBatch` 封装本步 `idx_mapping`（批次序号到持久槽位的轻量映射）、填充后的输入视图与 `logits_indices`。

进入 `GPUModelRunner.execute_model()` 后，执行准备阶段（`prepare_inputs()` 与 `prepare_attn()`）围绕四项核心输入就绪模型前向：

| 准备要素 | GPU 侧核心张量与数据结构 | 作用说明 |
| --- | --- | --- |
| 本步待算输入 | `input_ids`（来自 `all_token_ids` 或 `last_sampled_tokens`） | 提供本步所有 Prefill Chunk 与 Decode 位置对应的 Token ID |
| 序列位置与请求边界 | `positions`、`query_start_loc`、`seq_lens`、`logits_indices` | 标识每个 Token 的位置编码坐标、展平张量中的请求切片边界、因果可见总长及待采样行索引 |
| 历史缓存定位 | `BlockTables.gather_block_tables()` 产出的各组二维块表 | 定位每个请求各缓存组已有的物理块号；滑动窗口组在前向视图中将窗口外旧项屏蔽为 `null_block` |
| 新状态写入位置 | `BlockTables.compute_slot_mappings()` 产出的 `slot_mappings` | 将原始位置与物理块号映射为线性写入槽位，Graph padding 槽位填 `PAD_SLOT_ID` 跳过写入 |

### 2. CUDA Graph 匹配、模型前向与采样闭环

在填充静态输入缓冲区之前，Runner 先调用 `dispatch_cg_and_sync_dp()`（`vllm/v1/worker/gpu/dp_utils.py`）依据本步真实请求数、Token 数、是否包含 Prefill 以及是否均匀单 Token，在启动期捕获的候选表中选定 `BatchExecutionDescriptor` 的运行期执行模式（`CUDAGraphMode` 的三类运行模式）：

- **`FULL`（整图回放）**：输入与元数据原位写入静态缓冲后直接调用 `run_fullgraph()` 回放整张计算图，最大限度消除 CPU 逐核发射开销。
- **`PIECEWISE`（分段图回放）**：将动态注意力算子与周边固定形状算子（GEMM、Norm、MLP/MoE）切分，固定段复用分段图、注意力段按本步元数据动态执行。
- **`NONE`（直接执行）**：超出已捕获候选形状或跳过图捕获时，直接执行 `self.model(**model_inputs)`。

需要注意：**CUDA Graph 优化的是模型前向中兼容算子的 GPU 发射开销，CPU 侧的调度、增量状态同步、输入缓冲准备与注意力元数据构建仍在每步按需完成。**

前向与采样由 EngineCore 拆成紧邻的两次调用，以便 CPU 在 GPU 前向期间并行计算结构化输出的语法掩码：

1. **模型前向与隐藏状态暂存（`execute_model()`）**：各层算子按元数据从已绑定 GPU KV Cache 中读取历史并写入当前位置的 K/V（或压缩/索引/滑窗等异构状态）。末 PP rank 将主干输出的 `hidden_states` 连同 `input_batch` 暂存进 `ExecuteModelState` 后返回控制权，历史缓存继续留驻设备显存。
2. **尾位置切片、词表投影与 GPU 采样（`sample_tokens()`）**：Runner 按 `logits_indices` 从 `hidden_states` 抽取每个请求的末尾位置向量，经 `model.compute_logits()` 投影至词表维，按需施加结构化输出 `grammar_output` 掩码，再由 `Sampler` 在 GPU 上依次执行惩罚、温度缩放、`min_p`/`top_k`/`top_p` 过滤与贪心或 Gumbel-max 随机抽样。
3. **未完成 Prefill 的有效数屏蔽**：普通无投机路径下，未完成分块 Prefill 的请求仍随同批请求一起走批量投影和采样内核，避免拆分批次；`Sampler.__call__()` 内部经 `get_num_sampled_and_rejected()` 对满足 `seq_len < prefill_len` 的请求将 `num_sampled` 置 0，回传结果随之被截断为空列表 `[]`，其候选 Token 不会被接纳为生成输出。
4. **末块产 `y0` 与下一步建缓存的时序**：当请求 A 最后一个 Prompt Chunk 执行完毕时，尾位置隐藏状态预测出首个生成 Token `y0`；**此时 `y0` 本身尚未写入 KV Cache**。直到下一步 Decode 以 `y0` 作为输入（位置 `len(prompt)`）再次穿过模型前向，才为 `y0` 建立各层 KV 缓存并预测 `y1`。
5. **异步 D2H 与 GPU 原地衔接**：`sample_tokens()` 构造 `AsyncOutput`（`vllm/v1/worker/gpu/async_utils.py`）在独立 copy stream 上启动采样小张量的非阻塞 D2H 拷贝；主计算流紧接着执行 `postprocess_sampled()`，原地更新 GPU 上的 `RequestState.num_computed_tokens` 与 `last_sampled_tokens`。因此在异步调度下，下一步 Decode 无需等待 CPU 绕回即可直接从 GPU 取出刚采样的 `y0` 继续前向（详见[Worker 与 ModelRunner 篇第四章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-sampling)）。

---

## 五、输出回传、增量解码、SSE 与取消闭环 {#lifecycle-output-sse}

Worker 产出 `ModelRunnerOutput` 后，结果沿 `Scheduler.update_from_output()` → ZMQ `PUSH`/`PULL` → `AsyncLLM` / `OutputProcessor` → `OpenAIServingChat` 逆向穿过系统，最终变为客户端收到的 SSE 文本流，并在正常结束或连接断开时完成全链路资源回收。

### 1. 核心数据结构：`EngineCoreOutput`、`EngineCoreOutputs` 与 `RequestOutput`

后端向前端回传的批量载体是 `EngineCoreOutputs` 与单请求条目 `EngineCoreOutput`（`vllm/v1/engine/__init__.py:227,290`）：

```python
# vllm/v1/engine/__init__.py:227,290（核心字段示意）
class EngineCoreOutput(msgspec.Struct, array_like=True, omit_defaults=True):
    request_id: str                           # 内部请求 ID
    new_token_ids: list[int]                  # 本步新接纳的生成 Token ID（未完成 Prefill 通常为空）
    new_logprobs: LogprobsLists | None = None
    new_prompt_logprobs_tensors: LogprobsTensors | None = None
    finish_reason: FinishReason | None = None # 非 None 即表示后端已判定请求终结（finished 属性）
    stop_reason: int | str | None = None      # 触发停止的 Token ID 或原因
    prefill_stats: PrefillStats | None = None # 内含 num_cached_tokens 等前缀命中统计
    events: list[EngineCoreEvent] | None = None

class EngineCoreOutputs(msgspec.Struct, array_like=True, omit_defaults=True):
    engine_index: int = 0
    outputs: list[EngineCoreOutput] = []      # 归属于同一 client_index 的单步输出列表
    scheduler_stats: SchedulerStats | None = None
    utility_output: UtilityOutput | None = None
    finished_requests: set[str] | None = None
```

需要留意：`EngineCoreOutput` 通过 `finish_reason is not None` 表达 `finished` 状态，且缓存命中数位于 `prefill_stats.num_cached_tokens`，经前端透传为 `RequestOutput.num_cached_tokens`。前端完成增量反分词后，交付给 `AsyncLLM.generate()` 与 Serving 层的对象是 `RequestOutput` 与 `CompletionOutput`（`vllm/outputs.py:59,137`）：

```python
# vllm/outputs.py:59,137（核心字段示意）
class CompletionOutput:
    index: int                                # 候选序号（n=1 时为 0）
    text: str                                 # 增量模式为本步新增文本片段，累计模式为完整已生成文本
    token_ids: GenericSequence[int]           # 对应 Token ID 序列
    cumulative_logprob: float | None = None
    logprobs: SampleLogprobs | None = None
    finish_reason: str | None = None          # "stop" / "length" / "abort" 等
    stop_reason: int | str | None = None      # 命中的停止 Token ID 或 Stop String

class RequestOutput:
    request_id: str                           # 还原为外部请求 ID
    prompt: str | None
    prompt_token_ids: list[int] | None
    outputs: list[CompletionOutput]
    finished: bool
    metrics: RequestStateStats | None = None
    num_cached_tokens: int | None = None
```

### 2. 后端结算、`OutputProcessor` 增量解码与 Stop String 中止

后端与前端分担不同类型的终止判定：**EOS Token、停止 Token ID、`max_tokens` 长度上限与重复惩罚截断仅依赖 Token ID，由 `Scheduler.update_from_output()` 调用 `check_stop()`（`vllm/v1/core/sched/utils.py:98`）即时判定；涉及解码文本的 Stop String 则由前端 `OutputProcessor` 在反分词后判定，并在命中时向后端回发 `ABORT`。**

```text
[后端结算与发帧]
Scheduler.update_from_output(scheduler_output, model_runner_output)  # v1/core/sched/scheduler.py:2260
  ├─ 接纳有效输出 Token → request.append_output_token_ids(...) → check_stop()
  ├─ 终态且无未结在途工作时调用 _free_request() → KVCacheManager.free(req)
  └─ 按 client_index 汇总 EngineCoreOutputs → output_queue → process_output_sockets() (ZMQ PUSH)

[前端接收、增量解码与停止串协调]
AsyncMPClient 输出接收任务 (ZMQ PULL) → recv_multipart() → MsgpackDecoder → outputs_queue
  → AsyncLLM._run_output_handler()                                   # v1/engine/async_llm.py:876
       ├─ outputs = await engine_core.get_output_async()
       ├─ output_processor.process_outputs(outputs.outputs, ...)     # v1/engine/output_processor.py:728
       │    ├─ 用内部 request_id 查找前端 RequestState（忽略已取消请求的残留输出）
       │    ├─ detokenizer.update(new_token_ids, stop_terminated)    # v1/engine/detokenizer.py
       │    │    ├─ FastIncrementalDetokenizer（DecodeStream.step）或
       │    │    │  SlowIncrementalDetokenizer（detokenize_incrementally 维护 prefix_offset / read_offset）
       │    │    ├─ 多字节 UTF-8 保护：解码尾出现替代字符（U+FFFD）时暂缓输出并保留偏移，等待后续 Token 补齐
       │    │    └─ check_stop_strings()：
       │    │         ├─ 未终结且存在排除型 stop string 时，保留 len(longest_stop)-1 尾部防止提前吐出半截停止串
       │    │         └─ 命中后按 include_stop_str_in_output 裁剪文本、丢弃 stop 后多余 Token、设 FinishReason.STOP
       │    ├─ 若前端命中停止串且后端尚未终结：结束本地 RequestState，并将内部 ID 加入 reqs_to_abort
       │    └─ 组装 RequestOutput → 直接调用 req_state.queue.put(request_output) 推入 Collector
       └─ 若返回的 OutputProcessorOutput.reqs_to_abort 非空：
            └─ await engine_core.abort_requests_async(reqs_to_abort) # 经 ZMQ ROUTER 发送 ABORT 终止后端
```

这里有两点极易忽略的流式语义：第一，**单次 Token 更新并不必然产生可发送的文本增量**——例如一个汉字跨越多个字节级 BPE Token 时，前几个 Token 解码末尾会出现未闭合的 UTF-8 替代字符，增量解码器会暂缓输出直至完整字符闭合；存在需要剔除的 Stop String 时，解码器也会暂留一段尾部缓冲区直到确认前缀不会匹配停止串。第二，异步模式下 `OutputProcessor.process_outputs()` 内部直接把 `RequestOutput` 投入每个请求的 `RequestOutputCollector`，再由 `output_handler` 统一对 `reqs_to_abort` 发起后端中止请求。

### 3. `RequestOutputCollector` 合并与 SSE 流式封装

当下游网络发送或事件循环调度暂时慢于 GPU 生成速度时，`RequestOutputCollector`（`vllm/v1/engine/output_processor.py:53`）避免队列无界堆积：它仅维护**单个暂存 `RequestOutput` 与一个 `asyncio.Event`**，通过 `RequestOutput.add()`（`vllm/outputs.py:211`）合并尚未被消费者取走的连续更新：

- **`DELTA` 模式（流式默认）**：按 `CompletionOutput.index` 逐项累加未消费的文本增量、`token_ids` 与 `logprobs`，并保留最新完成状态，保证上游高频推送与下游单次 `await` 消费之间不丢增量。
- **`CUMULATIVE` 模式**：对相同 `index` 用最新全量快照覆盖，不同 `index` 各自保留。

`AsyncLLM.generate()` 在协程循环中优先执行 `q.get_nowait()`，无暂存输出时 `await q.get()` 让出事件循环，持续产出 `RequestOutput` 直至 `out.finished` 为真。随后 Serving 层将单请求输出翻译为 OpenAI SSE 帧：

1. `OpenAIServingChat.chat_completion_stream_generator_raw()`（`vllm/entrypoints/openai/chat_completion/serving.py:509`）消费每个 `RequestOutput`，按协议补发首帧 `role`、内容 `delta`、推理/工具调用字段（若启用）、最终 `finish_reason` 与可选 `usage` 统计 chunk。
2. `chat_completion_stream_generator()`（`:472`）将每个 chunk 序列化为 `data: {json}\n\n`，在流正常结束时追加终结帧 `data: [DONE]\n\n`；路由层以 `StreamingResponse(..., media_type="text/event-stream")`（按需包装 `with_sse_keep_alive`）返回客户端。

例如一次普通的文本增量 SSE 帧格式如下：

```text
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"你好"},"finish_reason":null}]}

```

至此可以看出，**单步生成的 Token、增量反分词后的文本片段与出站 SSE 帧各自拥有独立边界**：多个字节级 Token 可能合并为一个汉字才产出增量，多次高频输出可能在 Collector 中合并为单次读取，而单个 `RequestOutput` 也可能伴随角色头或统计尾拆出多条 SSE 消息。

### 4. 请求正常结束、客户端取消与资源回收

完整生命周期的收尾分为“正常终结”与“主动取消/客户端断连”两条收敛路径，两者最终都遵循同一原则：**先阻断后续排期，再在 GPU 在途读取安全完成后回收物理块。**

- **正常终结与块回收入池**：后端判定达到停止条件后停止为该请求安排新计算；若异步调度下仍有在途批次在 GPU 执行，释放操作暂存至延迟释放队列，待 `update_from_output()` 推进安全栅栏后才调用 `KVCacheManager.free()` 释放各组块引用。`BlockPool.free_blocks()` 按逆序归还请求块表，引用归零且带有前缀哈希的块进入空闲队列尾部，继续保留前缀缓存身份以服务后续请求。
- **客户端断连与任务取消闭环**：
  1. HTTP 路由层的 `@with_cancellation`（`vllm/entrypoints/serve/utils/api_utils.py:68`）监听请求处理阶段的客户端断连；进入 `StreamingResponse` 后，由响应流层在连接关闭时取消底层异步生成器。
  2. `AsyncLLM.generate()` 在捕获 `asyncio.CancelledError` 或 `GeneratorExit` 且 `RequestOutputCollector` 已建立时，调用 `abort(q.request_id, internal=True)` 后重新抛出异常；`finally` 块执行 `q.close()` 关闭关联的流式输入辅助任务。
  3. `AsyncLLM.abort()`（`vllm/v1/engine/async_llm.py:948`）先调用 `OutputProcessor.abort_requests()` 清除前端状态并收集对应的内部请求 ID，再经 `AsyncMPClient.abort_requests_async()` 发送 `EngineCoreRequestType.ABORT` 帧（客户端仅在 ID 非空且引擎存活时发包）。
  4. 后端 `EngineCoreProc` 收到 `ABORT` 后同时写入 `aborts_queue`（在当前模型执行返回后由 `_process_aborts_queue()` 优先处理，避免浪费下一轮结算）与 `input_queue`（保证与同通道 `ADD` 的先后顺序），最终调用 `Scheduler.finish_requests(..., RequestStatus.FINISHED_ABORTED)` 终止请求并安全归还缓存块。

---

## 六、架构总结与源码导航

回看一条请求穿越 vLLM V1 系统的全貌，高吞吐与代码可维护性来源于四个清晰的跨进程职责切分：

| 层次 | 核心抽象与数据结构 | 架构解耦收益 |
| --- | --- | --- |
| 协议与文本层（Frontend） | `OnlineRenderer`、`InputProcessor`、`OutputProcessor`、`RequestOutputCollector`、`EngineCoreRequest` / `RequestOutput` | 把 HTTP/SSE、Chat Template、UTF-8 增量解码与 Stop String 留在异步事件循环中，避免阻塞 GPU 调度主循环 |
| 跨进程 IPC 层 | `AsyncMPClient` ↔ `EngineCoreProc`（`ROUTER`/`DEALER` + `PUSH`/`PULL` + `MsgpackEncoder` + 独立收发线程） | 请求收发、反序列化与引擎主循环并发推进，多请求输出按批次聚合回传降低 IPC 频次 |
| 调度与缓存控制层（EngineCore） | `Request`、`SchedulerOutput`、`Scheduler`、`KVCacheManager`、`BlockPool`、`batch_queue` | CPU 统一以 Token 进度和整数块号编排动态组批、前缀复用与在途安全边界，支持异步调度掩盖 CPU 开销 |
| GPU 执行层（Worker / V2 Runner） | `RequestState`、`BlockTables`、`InputBuffers`、`InputBatch`、`BatchExecutionDescriptor`、`AsyncOutput` | 历史 KV 与请求槽位常驻 GPU/UVA，每步仅接收增量更新并通过 CUDA Graph、统一采样与 copy stream 异步 D2H 压榨吞吐 |

贯穿全链路的两条基本原则是：**请求状态跨步持续存在，计算批次按每步预算动态拼装；历史缓存留在 GPU 显存中，控制面仅交换轻量 Token ID、块号与进度更新。**

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| HTTP 路由、对话渲染与 SSE 流式封装 | `vllm/entrypoints/openai/chat_completion/{api_router,serving}.py`；`vllm/entrypoints/serve/utils/api_utils.py::with_cancellation`；`vllm/renderers/{online_renderer,base,hf}.py` |
| 前端请求登记、输入处理与取消控制 | `vllm/v1/engine/async_llm.py::AsyncLLM.{generate,add_request,_add_request,_run_output_handler,abort}()`；`vllm/v1/engine/input_processor.py::InputProcessor.process_inputs()` |
| 跨进程消息结构与 ZMQ IPC 通道 | `vllm/v1/engine/__init__.py::{EngineCoreRequest,EngineCoreOutput,EngineCoreOutputs,EngineCoreRequestType}`；`vllm/v1/engine/core_client.py::{MPClient,AsyncMPClient}`；`vllm/v1/serial_utils.py::{MsgpackEncoder,MsgpackDecoder}` |
| 后端主循环、收发线程与异步批队列 | `vllm/v1/engine/core.py::EngineCoreProc.{run_busy_loop,process_input_sockets,process_output_sockets}()`；`EngineCore.{preprocess_add_request,add_request,abort_requests,step,step_with_batch_queue}()` |
| 调度器、请求进度账本与块池管理 | `vllm/v1/request.py::Request`；`vllm/v1/core/sched/{scheduler,async_scheduler,output,utils}.py`；`vllm/v1/core/{kv_cache_manager,block_pool}.py` |
| V2 GPUModelRunner 前向、图派发与采样 | `vllm/v1/worker/gpu_worker.py::Worker.{execute_model,sample_tokens}()`；`vllm/v1/worker/gpu/model_runner.py::GPUModelRunner`；`vllm/v1/worker/gpu/{states,block_table,input_batch,cudagraph_utils,async_utils}.py`；`vllm/v1/outputs.py::ModelRunnerOutput` |
| 增量反分词、停止串检查与 Collector 合并 | `vllm/v1/engine/output_processor.py::{OutputProcessor,RequestOutputCollector}`；`vllm/v1/engine/detokenizer.py`；`vllm/tokenizers/detokenizer_utils.py::detokenize_incrementally()`；`vllm/outputs.py::{RequestOutput,CompletionOutput}` |

<details markdown="1">
<summary>初次跟读请求生命周期源码的三项切入任务</summary>

1. **入站与 IPC 追踪**：沿 `OpenAIServingChat.create_chat_completion()` → `AsyncLLM.add_request()` → `AsyncMPClient.add_request_async()` → `EngineCoreProc.process_input_sockets()` → `preprocess_add_request()` 走通一条请求如何生成内部 `request_id`、序列化过 ZMQ `ROUTER`/`DEALER` 并进入 `Scheduler.waiting`。
2. **动态组批与执行准备对照**：对照第三章 A/B/C 三步组批表，在 `Scheduler.schedule()` 中定位 `num_scheduled_tokens` 与 `KVCacheManager.allocate_slots()`，再进入 V2 `GPUModelRunner.prepare_inputs()` 与 `prepare_attn()` 核对 `query_start_loc`、`seq_lens` 与 `slot_mappings` 的构造位置。
3. **出站解码与双向终止追踪**：沿 `ModelRunnerOutput` → `Scheduler.update_from_output()`（后端 `check_stop()`）→ `EngineCoreOutputs` → `OutputProcessor.process_outputs()`（`IncrementalDetokenizer.update()` 与 `check_stop_strings()`）→ `RequestOutputCollector` → `chat_completion_stream_generator()` 区分 Token 边界、UTF-8 文本边界与 SSE 帧边界，并顺路查看 `reqs_to_abort` 如何回发 `ABORT`。

</details>

### 系列阅读导航

本文串联了单条流式请求的端到端主线；若需深入启动期资源构建、KV Cache 核心算法、调度器闭环、GPU 执行细节与外部 KV 传输（主干均以 DeepSeek-V4.1-Flash-1017 为完整实例），可按以下顺序继续阅读：

- [启动与模型抽象]({% link _drafts/vllm_v1_startup.md %})：从 `vllm serve` 到配置层（`VllmConfig`）、执行层（模块树与权重加载）与状态层（`KVCacheSpec` → `KVCacheConfig` 规划、物理张量绑定、CUDA Graph 捕获与调度器就绪）的完整建立过程。
- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %})：深入运行期逻辑块表寻址、共享 `BlockPool`、自动前缀缓存与 CoW、异构多组协调（HMA）、全谱系专用 Manager 与分布式块映射。
- [调度器与单步执行闭环]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})：承接 `KVCacheManager` 窄接口，深入 `Scheduler.schedule()` / `update_from_output()` 闭环、两本执行预算、Flash 运行切片、异步调度、抢占与外部 KV 接入。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：承接 `SchedulerOutput`，深入 V2 `GPUModelRunner` 的持久槽位同步、CUDA Graph 派发、`ModelState` 扩展点、40 层混合前向与 GPU 采样异步回传。
- [外部 KV 传输、PD 分离与分层卸载]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})：展开 KV Cache 跨越单实例 GPU 显存边界后的 `KVConnectorBase_V1` 协议、NIXL PD 分离与多级分层卸载。

