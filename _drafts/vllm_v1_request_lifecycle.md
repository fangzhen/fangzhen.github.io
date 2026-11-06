---
layout: post
title: "vLLM V1 架构与实现：请求生命周期"
tags: llm vllm architecture distributed-systems
date: 2026-10-30
update: 2026-11-06
featured: false
---

* TOC
{:toc}

## 请求处理概览

读者已经知道 decoder-only 模型怎样根据上下文预测下一个 Token。把这个模型变成可以同时服务多个请求的系统，还需要解决另外几个问题：谁接收输入，谁决定本步计算哪些请求，历史状态放在哪里，模型执行后又怎样把结果交回用户？

本文沿一个流式 `POST /v1/chat/completions` 请求建立这条主线：**Frontend 处理协议和文本，EngineCore 衔接调度与执行，Scheduler 决定工作量和缓存使用，Worker 内的 ModelRunner 将计划落实为模型计算。**

建议先读本文认识组件和数据交接，再读[启动篇]({% link _drafts/vllm_v1_startup.md %})理解资源怎样建立，接着用[调度与 KV Cache 篇]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})和[Worker 与 ModelRunner 篇]({% link _drafts/vllm_v1_worker_model_runner.md %})深入实现。后两篇以 DeepSeek-V4.1-Flash-1017 为实例；本文聚焦它们共享的服务与引擎主线。

### 阅读边界与源码版本

源码基线为 vLLM 提交 `0c81a0371f586cc50a0daad6d216fbac21cf1a2d`（2026-10-29），路径均相对于该仓库。本文以单个 Python API Server、启用 EngineCore 多进程通信的 GPU 服务路径为主，执行侧统一使用 **V2 Runner**，即 `vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner`。

**V1 是引擎架构的名称，V2 Runner 是该架构下的一套执行侧实现。** 同一提交还保留 `vllm/v1/worker/gpu_model_runner.py` 中的旧 Runner；本文不展开它的状态组织。多模态、投机解码、远程 KV 传输和复杂并行配置会增加分支，读主线时先假设纯文本、无投机、使用本地缓存。

## 一、组件职责与进程布局

### 1. 核心对象与状态归属

下面的表先按职责划分对象。Frontend 和 EngineCore 各有自己的请求表示；前者需要组织文本和输出，后者需要管理计算进度与资源。

| 组件或对象 | 谁创建、谁持有 | 主要职责与数据 |
| --- | --- | --- |
| API / Serving 层 | API Server 构建应用和 Serving 对象 | 解析 HTTP 协议、处理对话模板与采样参数、组织 SSE |
| `AsyncLLM` | Frontend 创建并持有 | 组织输入处理、输出处理和引擎客户端，将请求与异步结果关联 |
| `EngineCoreClient` | `AsyncLLM` 持有；本文使用 `AsyncMPClient` | 传递引擎请求、控制消息和批量输出 |
| `EngineCore` | 后端 `EngineCoreProc` 初始化 | 持有 Scheduler 和 Executor，驱动计划提交与结果回填 |
| `Scheduler` | EngineCore 创建并持有 | 管理后端 `Request`、等待与运行队列、每步预算和计算进度 |
| `KVCacheManager` | Scheduler 创建并持有 | 通过 Coordinator、各组 Manager 和块池管理请求块表及块引用 |
| `Executor` | EngineCore 创建并持有 | 按执行拓扑组织 Worker 调用 |
| `Worker` / `ModelRunner` | Executor 初始化 Worker，Worker 创建 Runner | Worker 准备设备和通信；Runner 持有模型与执行状态，准备输入、缓存访问和采样 |

这里的缓存管理还分成两侧：**CPU 上的管理对象决定块号归谁使用，GPU 上的缓存张量保存模型实际产生的历史。** 运行时申请缓存块，主要是在已分配存储中取得使用权并更新映射。

### 2. 典型进程布局

```mermaid
flowchart TD
    subgraph FE["Frontend 进程"]
        API["API / Serving"] --> LLM["AsyncLLM<br/>输入与输出处理"]
        LLM --> Client["AsyncMPClient"]
    end
    subgraph BE["EngineCore 进程"]
        Core["EngineCore"] --> S["Scheduler / KVCacheManager"]
        Core --> E["Executor"]
    end
    Client <-->|"请求、控制与输出消息"| Core
    E --> W["Worker / ModelRunner / 模型<br/>进程位置由 Executor 决定"]
```

每个框表示一种职责。单 GPU 的 `UniProcExecutor` 可以让 Worker 与 EngineCore 同进程；`MultiprocExecutor` 则用独立 Worker 进程组织多 GPU 执行。ModelRunner 是 Worker 内的对象，模型是 Runner 加载和调用的 `torch.nn.Module`。

这种划分让 HTTP、文本处理与引擎控制循环可以独立推进；Executor 再将执行拓扑封装在统一接口后。具体资源的建立顺序见启动篇。

## 二、请求流转与数据结构

同一个请求在各层使用不同表示：协议层关心消息和参数，调度层关心进度和资源，执行层关心本步输入和地址，输出层再恢复面向用户的文本。

```text
ChatCompletionRequest
  → EngineCoreRequest             前端整理后的引擎输入
  → Request                       后端持续维护的请求状态
  → SchedulerOutput               本步工作量与缓存映射
  → ModelRunnerOutput             执行侧返回的有效输出等结果
  → EngineCoreOutputs             引擎批量输出
  → RequestOutput                 前端面向单请求的输出
  → SSE                           HTTP 流中的协议消息
```

| 交接 | 为什么换一种表示 | 关键内容与使用者 |
| --- | --- | --- |
| HTTP → `EngineCoreRequest` | 将对话和协议参数整理为引擎可处理的输入 | 请求标识、Prompt Token ID、采样参数等，发往后端 |
| `EngineCoreRequest` → `Request` | 后端需要跨调度步维护可变状态 | Prompt、输出、计算进度和请求状态，交给 Scheduler |
| `Request` → `SchedulerOutput` | 一次执行只需要本步选出的工作 | 新请求初始化数据、各请求调度 Token 数、块映射和状态更新 |
| 执行 → `ModelRunnerOutput` | 历史缓存留在设备上，控制侧接收所需结果 | 请求 ID、有效采样 Token、按配置返回的概率信息等 |
| 回填 → `EngineCoreOutputs` | 将同一步产生的输出按接收端组织传输 | 单请求引擎输出、完成信息及可选统计 |
| 引擎输出 → `RequestOutput` → SSE | 增量解码后恢复请求级输出和 HTTP 协议 | 文本增量、Token 信息和结束原因，由 Serving 层封装 |

这个链条还区分了两种生命周期：**`Request` 跨步存在，`SchedulerOutput` 描述某一个调度步。** 后续步骤中，Worker 已保存的请求状态可以通过增量数据更新。

### 端到端协作

```mermaid
sequenceDiagram
    autonumber
    actor User as HTTP 客户端
    participant FE as Serving / AsyncLLM
    participant Core as EngineCore
    participant S as Scheduler
    participant W as Executor / Worker / Runner
    User->>FE: POST /v1/chat/completions，stream=true
    FE->>FE: 模板与输入处理，准备 Token 和采样参数
    FE->>Core: EngineCoreRequest
    Core->>Core: 转成 Request 并加入调度器
    loop 每个调度步，直到完成
        Core->>S: schedule()
        S->>S: 选择请求和推进量，确认缓存容量
        S-->>Core: SchedulerOutput
        Core->>W: execute_model()，需要时接续 sample_tokens()
        W->>W: 准备输入与地址，前向并写入缓存
        W-->>Core: ModelRunnerOutput
        Core->>S: update_from_output()
        S-->>Core: 本步引擎输出
        opt 有可返回的输出
            Core-->>FE: EngineCoreOutputs
            FE->>FE: 增量解码，组织 RequestOutput
            FE-->>User: SSE 文本增量或完成消息
        end
    end
    FE-->>User: SSE [DONE]
```

这张图展示逻辑依赖；异步执行可以让多个步骤的 CPU 准备与 GPU 工作重叠。一个未完成的 Prompt Chunk 可以只建立缓存，本步没有有效生成 Token。

## 三、请求接入与预处理

### 1. 从结构化对话到模型输入

HTTP 路由位于 `vllm/entrypoints/openai/chat_completion/api_router.py`，进入 `OpenAIServingChat.create_chat_completion()` 后，Serving 层校验参数、应用 Chat Template，并准备 `SamplingParams` 等引擎参数。模型和分词器等服务资源在启动期间建立，请求处理使用这些资源。

模板把 `messages` 中的角色和内容整理成模型约定的输入。输入渲染路径可以直接提供 Token 化后的输入；若交给 `AsyncLLM` 的仍是原始文本，则由输入处理继续编码。**分词发生在哪里要沿实际输入类型判断，进入 `AsyncLLM` 的每个请求无需重复分词。**

`AsyncLLM.add_request()` 将输入整理为 `EngineCoreRequest`，分配内部使用的请求标识，向 `OutputProcessor` 注册前端请求状态与输出接收对象，再提交引擎请求。`InputProcessor.process_inputs_async` 将可能阻塞的原始输入处理放到 renderer 的线程池执行，让事件循环能够继续处理其他任务。

`RequestOutputCollector` 将该请求的结果交给等待它的协程；流式输出可以合并尚未被消费的增量。它承担前端结果交接的职责，后端调度队列由 Scheduler 另行维护。

### 2. IPC 通信与后端请求初始化

本文多进程路径中，`AsyncMPClient` 与 `EngineCoreProc` 使用 ZeroMQ 通信：请求侧为前端 `ROUTER` 与后端 `DEALER`，输出侧为后端 `PUSH` 与前端 `PULL`。`vllm/v1/serial_utils.py` 负责消息序列化及附加数据帧处理。具体消息是否涉及其他共享存储，取决于载荷和配置。

后端的 `preprocess_add_request()` 调用 `Request.from_engine_core_request()`，建立调度侧的 `Request`，再由 `EngineCore.add_request()` 交给 Scheduler。到这一步，请求已有 Token 和参数，但何时进入本步批次、获得多少计算量，还要等待调度。

前端输出接收任务持续读取引擎输出，`AsyncLLM` 的输出处理任务再将它们交给 `OutputProcessor`。输入提交和结果消费由各自的异步路径衔接，等待输出的协程会让出事件循环。

## 四、调度与动态组批

### 1. Token 预算与缓存约束

`EngineCore` 的基础驱动关系可以简写为：

```text
Scheduler.schedule()
  → Executor.execute_model(SchedulerOutput)
  → 需要时接续 Executor.sample_tokens()
  → Scheduler.update_from_output(...)
```

这是删减分支后的调用关系，完整实现还包括无工作、异步结果和批次队列等路径。`step_with_batch_queue()` 组织在飞批次，使 CPU 调度准备与 GPU 执行重叠。

Scheduler 以 Token 进度统一表示工作：Prompt 尚未处理完时，缺口来自已知输入；普通 Decode 时，刚采样得到的 Token 还要在下一次前向中计算。它先尝试推进 RUNNING 请求，再按条件准入 WAITING 请求，为每个候选请求确定本步 Token 数，并通过 `KVCacheManager.allocate_slots()` 检查和分配缓存容量。

**RUNNING 表示请求已准入执行，也包括仍在分块 Prefill 的请求。** 请求在调度准入时进入这个状态。`num_computed_tokens` 是调度侧维护的进度边界；异步路径中，调度器会提前推进它，并用输出占位、在飞计数和结果回填处理尚未结算的工作。

执行预算每步重新建立，缓存容量则跨步占用。本步只计算一个 Token，也可能因跨过块边界而需要新块；一段较长的 Chunk 也可能复用已有页面。预算、准入、抢占和各组分配规则详见调度篇。

### 2. 多请求动态组批示例

用一个教学场景说明批次怎样变化。假设 A 有 128 Token Prompt，按每块 64 Token 推进；B 已进入 Decode，下一步处理位置 900；C 有 32 Token Prompt，在第一个步骤后到达。假设本例预算、缓存和准入条件均满足，无抢占、无前缀命中，A、C 在 Prompt 完成后都继续生成。

| 调度步 | A 的工作 | B 的工作 | C 的工作 | 本批实际输入 Token 数 |
| --- | --- | --- | --- | --- |
| 第 1 步 | Prefill `[0,64)`，无有效生成输出 | Decode 位置 900 | 尚未到达 | 65 |
| 第 2 步 | Prefill `[64,128)`，产生首个输出 | Decode 位置 901 | Prefill `[0,32)`，产生首个输出 | 97 |
| 第 3 步 | 输入刚生成的 Token，位置 128 | Decode 位置 902 | 输入刚生成的 Token，位置 32 | 3 |

这些数字只演示可成立的调度结果，实际 Chunk 大小由配置和资源条件决定。第二步同时包含 Prefill 和 Decode；第三步则变成三个单 Token 输入。请求完成后退出，后续步骤可继续准入其他请求。

Runner 将本步输入展平成数组，再用请求边界区分它们。例如第一步：

```text
input_ids       = [A 的 64 个 Token | B 的 1 个 Token]
positions       = [0..63           | 900]
query_start_loc = [0, 64, 65]
seq_lens        = [64, 901]
```

这说明“一个 batch”指本次执行组织出的工作集合。A 的完整 Prompt、已生成输出和缓存映射跨步保留，本步只取需要计算的位置。各请求的块表和注意力边界让它们分别读取自己的上下文。

### 3. 前缀缓存复用

新请求或恢复请求可以通过 `get_computed_blocks()` 查询已有前缀。该提交的 `BlockPool` 使用块哈希索引查找缓存，引用计数保护正在使用的块，空闲队列管理可重新分配的容量。

零引用块可以保留有效前缀身份，直到重新分配或淘汰。命中后，管理器建立引用和请求块表映射，减少需要重算的历史；可复用边界还受缓存类型和对齐规则约束。对生成请求，Prompt 全命中时通常仍需重新计算末尾位置以得到采样分数；Flash 的短期状态还可能需要有界重放。这些实现边界在调度篇展开。

## 五、模型执行

### 1. Runner 的输入与缓存地址准备

`SchedulerOutput` 携带新请求初始化数据、`num_scheduled_tokens`、各组块号及其他控制更新。V2 Runner 用 `RequestState` 保存跨步请求状态，用 `InputBuffers` 复用输入缓冲区，再通过本步 `InputBatch` 关联批次顺序、请求状态和输入区间。

执行准备回答四个问题：

- **算什么？** 将本步 Token ID 填入 `input_ids`。
- **处于哪里？** 用 `positions` 和请求边界描述各输入位置。
- **历史在哪？** 用各缓存组的块表定位已有状态。
- **新记录写哪？** 用写入映射及缓存对象自身的存储布局定位目标位置。

Runner 还根据批次形状、配置和后端能力，匹配 `NONE`、`PIECEWISE` 或 `FULL` 执行方式，先确定容量，再准备相应输入与元数据。图回放减少兼容计算中的重复启动开销，CPU 仍需完成调度、数据准备和结果处理。

### 2. 模型前向与采样

模型类在启动时已经选定并加载权重。Runner 调用模型前向，各层计算 Attention、前馈和残差等操作，按自己的实现读写缓存。**Scheduler 决定计算哪些位置，具体模型的 `forward()` 决定这些位置怎样经过网络。**

普通 Attention 保存 K/V；后两篇的 Flash 实例还包含 SWA、压缩历史、索引 K 和压缩器工作状态。框架通过规格、缓存组和执行侧元数据管理这些需求；Flash 的压缩、检索和源层共享则由模型实现决定。

前向产生隐藏状态，词表投影将选定位置的向量转换为 logits，GPU 采样再按各请求的规则选出 Token。V2 普通路径可以统一执行候选采样，但未完成 Prefill 的请求有效采样数为 0，其候选不会作为生成结果接纳。

最后一个 Prompt Chunk 执行完时，尾位置可预测第一个生成 Token `y0`；下一步以 `y0` 为输入，才为这个新位置形成缓存并预测 `y1`。各层缓存留在设备上，执行侧将有效 Token 和按配置需要的辅助结果组织成 `ModelRunnerOutput`。详细数组、图匹配、Flash 前向和采样过程见 Worker 篇。

## 六、输出处理与请求结束

### 1. 进度回填与增量解码

Scheduler 接纳有效输出，追加输出 Token，结算进度并检查 EOS、停止 Token 和长度上限，生成面向前端的引擎输出。异步路径还需清算占位和在飞工作。

Frontend 收到 `EngineCoreOutputs` 后，`OutputProcessor` 找到对应请求，进行增量解码和概率信息处理。增量解码需要结合此前状态：一个 Token 可能只表示字符的一部分，一次 Token 更新也可能暂时没有可发送的完整文本。

停止字符串在这里根据解码文本检查。若前端发现停止字符串而后端仍在运行，会经中止路径通知引擎结束请求。因此，请求的终止由不同层分别处理适合它的条件，再通过消息完成协调。

### 2. 请求输出与 SSE 封装

`OutputProcessor` 将结果组织为 `RequestOutput` 并交给该请求的 collector，等待输出的 `AsyncLLM.generate()` 继续执行。Serving 层再按 OpenAI 协议组织 SSE，例如一个简化的文本增量：

```text
data: {"choices":[{"index":0,"delta":{"content":"你好"},"finish_reason":null}]}

```

Token、文本增量和 SSE 消息各有自己的边界，三者无需一一对应。Serving 层还会按协议发送角色、完成原因及可选统计等消息，最后发送 `[DONE]`。

### 3. 请求结束、取消与资源回收

后端检测到完成条件后停止继续推进请求，并在满足在飞执行安全条件时释放块引用。引用归零的块重新成为可借用容量，其中仍有效的完整缓存块可以继续保留前缀身份。

客户端取消所关联的生成任务时，`AsyncLLM` 的取消处理调用中止路径；`abort()` 清理前端请求状态并通过客户端发送后端中止消息。具体 HTTP 断连何时转成任务取消，取决于服务层处理路径。理解主线时，抓住“停止产生新工作，再安全回收已有资源”即可。

## 七、源码导航

| 想确认的问题 | 源码入口 |
| --- | --- |
| HTTP 路由和 SSE 在哪里？ | `vllm/entrypoints/openai/chat_completion/api_router.py`、`serving.py` |
| 如何整理输入、登记输出并提交请求？ | `vllm/v1/engine/async_llm.py` 的 `add_request()`、`generate()`；`input_processor.py` |
| 引擎消息包含什么？ | `vllm/v1/engine/__init__.py` 的 `EngineCoreRequest`、`EngineCoreOutput`、`EngineCoreOutputs` |
| IPC 通道和输出接收如何组织？ | `vllm/v1/engine/core_client.py`、`serial_utils.py` |
| 后端如何建立请求并驱动循环？ | `vllm/v1/engine/core.py` 的 `preprocess_add_request()`、`step()`、`step_with_batch_queue()`；`vllm/v1/request.py` |
| 本步计划和跨步状态怎样对应？ | `vllm/v1/core/sched/scheduler.py`、`output.py` |
| 缓存块怎样分配和复用？ | `vllm/v1/core/kv_cache_manager.py`、`block_pool.py` |
| V2 如何执行计划并返回结果？ | `vllm/v1/worker/gpu/model_runner.py`；`vllm/v1/outputs.py` 的 `ModelRunnerOutput` |
| 文本解码、停止字符串与 collector 怎样协作？ | `vllm/v1/engine/output_processor.py`、`detokenizer.py` |

第一次跟读可以选择三项任务：

1. 沿 `EngineCoreRequest → Request → SchedulerOutput` 找到请求在哪一步进入 RUNNING，以及哪一个字段决定本步工作量。
2. 对照上面的多请求表，在 Runner 中找到请求边界、输入位置和块表怎样同时进入执行准备。
3. 沿 `ModelRunnerOutput → EngineCoreOutputs → RequestOutput` 区分有效 Token、解码文本和协议消息。

## 总结

vLLM 将生成服务拆成几种不同职责：Frontend 把协议和文本整理为引擎输入；Scheduler 维护长期请求状态，每步选择工作并确认缓存容量；Executor 驱动 Worker，Runner 将计划转换为模型输入和缓存访问；结果回填后，前端再将 Token 恢复为文本流。

贯穿这条链的两个重点是：**请求跨步持续存在，批次随本步工作重新组织；历史状态留在设备上，控制消息持续更新进度和资源归属。** 接着读启动篇，可以看到这些对象和存储怎样建立；再沿 Flash 实例读后两篇，就能把这张架构图落实到块表、输入张量和实际模型调用。
