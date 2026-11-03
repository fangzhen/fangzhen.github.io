---
layout: post
title: "深入浅出 vLLM V1：从 HTTP 请求到流式 Token 的完整生命周期剖析"
tags: llm vllm architecture distributed-systems
date: 2026-10-30
featured: false
---

* TOC
{:toc}

## 架构演进与设计哲学

本文沿请求的运行期链路展开。请求到来前的资源准备见[启动流程概况]({% link _drafts/vllm_v1_startup.md %})；启动期缓存规划与运行期块分配的实现见[调度与 KV Cache 专题]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})。

在现代大语言模型（LLM）推理系统中，**高吞吐（Throughput）**与**低延迟（Time-To-First-Token / Time-Per-Output-Token）**是一对天然的矛盾。在早期 vLLM（V0 经典架构）中，推理引擎的核心控制逻辑（请求接收、Tokenize、Batch 调度、PagedAttention 显存管理、GPU Worker 调度、Detokenize）都高度耦合在同一个 Python 进程中，虽然通过异步事件循环（AsyncIO）实现了并发，但随着硬件性能的极速提升（如 Hopper / Blackwell 架构的纳秒级 Kernel 延迟），**Python GIL 开销与 CPU 调度延迟**逐渐成为制约 GPU 计算核心利用率的致命瓶颈。

为了解决这一问题，vLLM 推出了全新的 **V1 架构（`vllm/v1`）**。V1 的核心设计哲学可以概括为三点：

1. **控制面与执行面完全解耦（Process Isolation）**：
   - **Frontend 进程（API Server / AsyncLLM）**：专注于非 GPU 的 I/O 密集型任务，包括 HTTP 路由解析、Chat Template 渲染、Tokenizer 分词、Detokenizer 增量解码以及 Server-Sent Events（SSE）流式响应推送。
   - **Backend 进程（EngineCore）**：专注于纯粹的推理控制循环，独立管理 Request 队列、KV Cache 显存映射、Step 级别调度决策以及驱动底层的 GPU Worker。
   - 二者通过基于 ZeroMQ / 共享内存的高性能 IPC 进行无锁化（Lock-free）、微秒级的消息传递。
2. **统一调度模型（Unified Scheduling Loop）**：
   - 摒弃了 V0 架构中将调度割裂为“Prefill 阶段队列”与“Decode 阶段队列”的做法。
   - 在 V1 中，调度器只关注每个请求的两个核心数值：**已计算 Token 数量（`num_computed_tokens`）**与**目标 Token 数量（`num_tokens_with_spec`）**。每个调度 Step 只需要计算 Token 预算，分配物理 KV Block，让已计算 Token 追赶目标 Token。该模型天然统一了 Chunked Prefill、Prefix Caching（Radix Cache）、自回归生成与投机解码（Speculative Decoding）。
3. **极简单序列状态机与零拷贝 GPU Batch**：
   - V1 取消了臃肿的 `SequenceGroup` / `Sequence` 嵌套抽象，以扁平的 `Request` 作为最小调度单元。
   - 在 GPU Worker 端，采用常驻显存的 `GPUInputBatch` 结构，避免每一步在 CPU 和 GPU 之间重复创建张量与传递大结构体。

### 端到端数据流向全景

从客户端发起一个 OpenAI 格式的 HTTP POST 请求，到最终拿到流式返回结果，全流程的组件协作关系如下图所示：

```mermaid
sequenceDiagram
    autonumber
    actor Client as 客户端 (HTTP Client)
    participant FE as 前端进程 (AsyncLLM)
    participant Core as 推理核心 (EngineCore)
    participant GPU as 执行引擎 (GPU Worker)

    Client->>FE: POST /v1/chat/completions<br/>(stream=True)
    activate FE
    Note over FE: 1. Jinja2 模板渲染 Prompt<br/>2. InputProcessor 异步分词<br/>3. 打包 EngineCoreRequest
    FE->>Core: IPC (ZMQ):<br/>提交 EngineCoreRequest
    deactivate FE
    activate Core
    Note over Core: 入队 WAITING 队列<br/>等待调度器 Step

    rect rgb(240, 248, 255)
    Note over Core,GPU: 阶段一：首字生成 (Prefill / Chunked Prefill)
    Core->>Core: Scheduler.schedule()<br/>分配 KV Block，计算预算
    Core->>GPU: 下发 SchedulerOutput<br/>(Prompt Tokens)
    activate GPU
    Note over GPU: 1. GPUInputBatch 增量组批<br/>2. PagedAttention 前向推理<br/>3. GPU Sampler 并行采样
    GPU-->>Core: 回传 首个 Token ID
    deactivate GPU
    Core->>Core: Scheduler.update_from_output()<br/>更新请求状态为 RUNNING
    Core-->>FE: IPC (ZMQ):<br/>EngineCoreOutputs (首字)
    activate FE
    Note over FE: OutputProcessor 增量解码<br/>IncrementalDetokenizer -> UTF-8
    FE-->>Client: SSE: 推送首个 Token Chunk
    deactivate FE
    end

    rect rgb(245, 255, 245)
    loop 阶段二：自回归流式迭代 (Decode Steps 直至结束)
        Core->>Core: 调度 Decode Step<br/>(追加 1 Token 显存)
        Core->>GPU: 下发 SchedulerOutput<br/>(CUDA Graph 回放)
        activate GPU
        Note over GPU: 重放 CUDA Graph / PagedAttn<br/>采样生成 Next Token ID
        GPU-->>Core: 回传 Token ID
        deactivate GPU
        Core->>Core: 检查 Stop Token / Max Tokens
        Core-->>FE: IPC (ZMQ):<br/>EngineCoreOutputs (新 Token)
        activate FE
        Note over FE: 增量解码提取文本 Delta
        FE-->>Client: SSE: 流式推送 Token Chunk
        deactivate FE
    end
    end

    Core->>Core: 释放已结束请求的物理 KV Block
    deactivate Core
    FE-->>Client: SSE 推送 [DONE] 结束流
```

以下将沿着请求的生命周期，逐层剖析各个关键阶段的源码实现细节。

---

## 阶段一：入口接收与请求预处理（Frontend Layer）

### 1. HTTP 路由解析与协议转换

当客户端向服务端口发送 `POST /v1/chat/completions` 请求时，FastAPI 应用路由首先命中：
- **源码文件**：`vllm/entrypoints/openai/chat_completion/api_router.py`
- **处理函数**：`create_chat_completion(request: ChatCompletionRequest, raw_request: Request)`

```python
# vllm/entrypoints/openai/chat_completion/api_router.py
@router.post("/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    raw_request: Request,
) -> Response:
    handler = chat(raw_request)
    generator = await handler.create_chat_completion(request, raw_request)
    if isinstance(generator, ErrorResponse):
        return JSONResponse(content=generator.model_dump(), status_code=generator.code)
    elif isinstance(generator, AsyncGenerator):
        return StreamingResponse(
            content=generator,
            media_type="text/event-stream",
        )
    return JSONResponse(content=generator.model_dump())
```

进入 `OpenAIServingChat.create_chat_completion()`（位于 `vllm/entrypoints/openai/chat_completion/serving.py`）：
1. 校验请求参数，加载模型配置与对应分词器。
2. 提取 OpenAI 规范的 `messages` 数组，应用 Hugging Face Chat Template（Jinja2 模板），将结构化对话（System/User/Assistant）渲染为标准 Prompt 字符串。
3. 构建 `SamplingParams`（包含 `temperature`, `top_p`, `max_tokens`, `stop`, `presence_penalty` 等采样超参数）。

### 2. 异步分词与 EngineCoreRequest 打包

在 V1 架构中，分词逻辑封装在 `InputProcessor` 中，它保证了分词过程是非阻塞的，不会饿死 AsyncIO 事件循环：
- **源码文件**：`vllm/v1/engine/input_processor.py`、`vllm/v1/engine/async_llm.py`
- **核心方法**：`AsyncLLM.generate()` -> `AsyncLLM.add_request()`

```python
# vllm/v1/engine/async_llm.py
async def generate(
    self,
    prompt: PromptType | EngineInput,
    sampling_params: SamplingParams,
    request_id: str,
    ...
) -> AsyncGenerator[RequestOutput, None]:
    # 1. 将请求加入调度准备队列
    q = await self.add_request(request_id, prompt, sampling_params, ...)

    # 2. 从本地 output collector 队列中异步轮询生成的 Token
    finished = False
    while not finished:
        out = q.get_nowait() or await q.get()
        finished = out.finished
        if out is not STREAM_FINISHED:
            yield out
```

在 `add_request()` 内部：
1. **分词处理**：调用 `self.input_processor.process_inputs_async(...)`。如果传入的是文本 Prompt，在线程池或异步分词器中将其编码为 `prompt_token_ids: list[int]`。
2. **打包请求对象**：将请求抽象为轻量级的 `EngineCoreRequest`，内部包含：
   - `request_id`: 请求全局唯一标识符（如 `chatcmpl-xxxx`）。
   - `prompt_token_ids`: 经过分词后的整数列表。
   - `sampling_params`: 采样参数。
   - `arrival_time`: 到达时间戳（用于 FCFS 先来先服务公平调度）。
3. **注册输出接收端**：
   - 实例化 `queue = RequestOutputCollector(output_kind, request_id)`，这是一个专属于该请求的线程/协程安全队列。
   - 在前端的 `OutputProcessor` 中注册该请求的状态机：`self.output_processor.add_request(...)`，绑定增量 Detokenizer。
4. **提交跨进程下发**：
   - 调用 `await self.engine_core.add_request_async(request)`，将请求投递至跨进程 IPC 管道。

---

## 阶段二：跨进程 IPC 通信（Frontend <-> Backend）

在 V1 架构的默认多进程模式下，`self.engine_core` 实际上是一个 `AsyncMPClient` 实例：
- **源码文件**：`vllm/v1/engine/core_client.py`

### 1. 双向通讯拓扑

`AsyncMPClient`（前端）与 `EngineCoreProc`（后端后台进程）之间通过 ZeroMQ 建立双向通道：
- **请求通道（Request Channel）**：
  - 前端持有 `ZMQ_PUSH` 套接字，后端持有 `ZMQ_PULL` 套接字。
  - 请求使用 Msgpack 高性能二进制序列化格式（`vllm/v1/serial_utils.py`）打包，单向推送进队列。
- **输出通道（Output Channel）**：
  - 后端持有 `ZMQ_PUSH` 套接字，前端持有 `ZMQ_PULL` 套接字。
  - 后端每完成一个推理 step，将该 step 产生的所有活跃请求输出打包为 `EngineCoreOutputs`，批量广播回前端。

### 2. 前端输出监听循环

前端在初始化时启动了一个专属后台协程任务：`process_outputs_socket()`：

```python
# vllm/v1/engine/core_client.py
async def process_outputs_socket():
    while True:
        # 零拷贝拉取 multipart 帧
        frames = await output_socket.recv_multipart(copy=False)
        outputs: EngineCoreOutputs = decoder.decode(frames)
        
        # 将解码出的输出推入前端缓冲队列
        if outputs.outputs or outputs.scheduler_stats:
            outputs_queue.put_nowait(outputs)
```

在 `AsyncLLM` 这一层，后台任务 `_run_output_handler` 从 `outputs_queue` 取出 `EngineCoreOutputs`，转交给 `OutputProcessor`。这使得前后端完全实现异步流水线（Pipelining），前端永远不需要同步等待 GPU 前向传播完成。

---

## 阶段三：调度与显存分配（Scheduler & KVCacheManager）

请求到达 Backend 进程后，进入了系统的“大脑”——`EngineCore` 的循环逻辑。
- **源码文件**：`vllm/v1/engine/core.py`、`vllm/v1/core/sched/scheduler.py`、`vllm/v1/core/kv_cache_manager.py`

### 1. 核心步进循环（EngineCore.step）

`EngineCore` 维持一个极度精简的主循环，不断调用 `step()`：

```python
# vllm/v1/engine/core.py
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
    # 1. 调度：决定当前 step 运行哪些请求，分配多少 token 预算
    scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
    
    # 2. 异步下发模型推理：驱动 GPU Worker 执行前向
    future = self.model_executor.execute_model(scheduler_output, non_block=True)
    
    # 3. 同步/等待 GPU 完成推理并采样得到 output
    model_output = future.result()
    if model_output is None:
        model_output = self.model_executor.sample_tokens(...)
        
    # 4. 状态回写与显存释放
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )
    return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

### 2. V1 统一调度机制（Unified Scheduling）

在 `Scheduler.schedule()` 中，V1 废弃了传统的 Prefill/Decode 状态隔离，而是使用连续的 Token 计算进度来统一步调：

- 每个请求定义两个核心指针：
  - `request.num_computed_tokens`：已在 GPU KV Cache 中计算完成的 Token 长度。
  - `request.num_tokens`：总共有待处理的 Token 长度（`len(prompt_tokens) + len(output_tokens)`）。
- 调度目标：**在每一步分配预算，让 `num_computed_tokens` 逼近 `num_tokens`**。

#### 调度优先顺序与两阶段策略

```mermaid
flowchart TD
    Start([进入 Scheduler.schedule]) --> CheckRunning{遍历 RUNNING 队列}
    CheckRunning -->|显存充足| AllocRunning[为 Decode/Prefill 追加计算 Token]
    CheckRunning -->|显存不足 OOM| Preempt[触发抢占 Preemption: 换出释放尾部请求]
    
    AllocRunning --> CheckBudget{Token / Block 预算仍有富余?}
    CheckBudget -->|是| CheckWaiting{遍历 WAITING 队列}
    CheckBudget -->|否| BuildOutput[生成 SchedulerOutput]
    
    CheckWaiting --> MatchPrefix[查询 RadixTree: 匹配共享前缀 KV Cache]
    MatchPrefix --> AllocNew[分配新 KV Blocks: 开启首次 Prefill/Chunked Prefill]
    AllocNew --> BuildOutput
```

1. **优先保障 RUNNING 队列**：
   - 处于生成状态的请求具有最高优先级，防止长文本生成因为频繁中断而劣化吞吐。
   - 检查该请求是否需要继续计算后续 Token（对于已在 Decode 阶段的请求，单步通常需要计算 1 个 Token；如果处于投机解码则为若干个 Speculative Token）。
   - 向 `KVCacheManager` 申请对应的 KV 存储槽位。
2. **显存不足时的抢占（Preemption）**：
   - 若系统剩余物理块不足以容纳 RUNNING 请求下一步所需的新 Block，调度器会按照优先级（或后进先出 LIFO）对 RUNNING 队列尾部的请求执行**抢占**。
   - 被抢占的请求释放其独占的物理 KV Block，退回 `WAITING`（或挂起队列），待显存释放后通过重计算（Recompute）或前缀复用重新恢复执行。
3. **调度 WAITING 队列（新请求准入）**：
   - 在满足 `max_num_batched_tokens` 和空闲 Block 阈值的前提下，从 `WAITING` 队列取出新请求。
   - **Chunked Prefill（分块预填充）**：如果新请求的 Prompt 极长（例如 32k tokens），调度器不会一次性吃光所有计算预算，而是将其按 `token_budget` 拆分成多个分块（Chunk），单步只计算一个 Chunk，与 Decode 请求混合并发，彻底抹平了长 Prompt Prefill 引起的系统停顿（Bubble）。

### 3. KV Cache 物理块管理与 Radix 树前缀复用

`KVCacheManager` 摒弃了 V0 繁重的哈希表管理，采用树状拓扑实现显存与缓存复用：
- **Block Pool**：物理显存以固定尺寸（如 16 或 32 个 Token）划分为多个 Page Block。
- **Radix Tree（基数树 Prefix Caching）**：
  - 所有计算过的 Token 序列在 CPU 端维护一棵前缀基数树。
  - 新请求进入时，首先在 Radix 树上进行最长公共前缀匹配（Prefix Matching）。
  - 若命中已有前缀（如系统提示词 System Prompt、Few-shot 示例或多轮对话历史），则直接将对应节点的物理 Block 映射给当前请求，并增加 Block 引用计数（Reference Count），**完全跳过该部分 Prompt 的计算**。
  - 这种机制实现了即插即用的零开销前缀共享。

---

## 阶段四：模型执行与 GPU 推理（Worker & ModelRunner）

调度器生成的 `SchedulerOutput` 下发后，工作移交给执行核心：
- **源码文件**：`vllm/v1/worker/gpu_worker.py`、`vllm/v1/worker/gpu_model_runner.py`
- **核心入口**：`GPUWorker.execute_model()` -> `GPUModelRunner.execute_model()` 与 `GPUModelRunner.sample_tokens()`

### 执行全流程整体视角

在传统推理引擎中，CPU 通常需要为每次前向传播在内存中重新拼装巨大的 Batch Tensor，再拷贝到 GPU，且每次的小算子启动（Kernel Launch）开销很大；推理完成后还要将巨额 Logits 张量拷回 CPU 进行采样，带来严重的 CPU 瓶颈和显存带宽浪费。

vLLM V1 在模型执行层打通了一条精密的四段式流水线，实现了**常驻张量增量同步**、**CUDA Graph 极致低延迟分发**以及**显存就地采样**的深度协同：

```mermaid
flowchart TD
    subgraph Step1["步骤 1：输入准备与常驻张量增量更新"]
        In([收到 SchedulerOutput]) --> UpdateBatch["_update_states(): 增量更新 GPUInputBatch<br/>(新请求分配槽位，已有请求仅追加新 Token ID)"]
        UpdateBatch --> PrepMeta["_prepare_inputs(): 构建 AttentionMetadata<br/>计算 slot_mapping 与采样索引 logits_indices"]
    end

    subgraph Step2["步骤 2：执行模式判定与分发"]
        PrepMeta --> CheckMode{"_determine_batch_execution_and_padding()<br/>批次构成与尺寸判定"}
        CheckMode -->|"纯 Decode 且可对齐分桶"| PadGraph["微量 Padding 对齐 Bucket 规格"]
        PadGraph --> ReplayGraph["重放预录制的 CUDA Graph<br/>(消除 CPU Kernel Launch 开销)"]
        CheckMode -->|"含 Prefill Chunk 或大 Batch"| EagerExec["切入 Eager 动态前向模式<br/>(FlashAttention-3 / FlashInfer)"]
    end

    subgraph Step3["步骤 3：模型前向与 PagedAttention"]
        ReplayGraph --> Forward["_model_forward(): 模型前向传播"]
        EagerExec --> Forward
        Forward --> PagedAttn["PagedAttention: 寻址离散物理 KV Block<br/>完成多头注意力计算，产出 hidden_states"]
    end

    subgraph Step4["步骤 4：后处理、采样与极小量回传"]
        PagedAttn --> SliceHidden["提取待采样位置表征向量:<br/>sample_hidden_states = hidden_states[logits_indices]"]
        SliceHidden --> ComputeLogits["compute_logits(): 计算词表概率分布"]
        ComputeLogits --> GPUSample["GPU Sampler: 显存就地完成 Top-K / Top-P 并行采样"]
        GPUSample --> DtoH["DtoH 拷贝: 仅回传 Next Token ID (每请求仅 4 字节)"]
        DtoH --> Out([封装 ModelRunnerOutput 返回 EngineCore])
    end
```

下面逐一剖析该流水线中四个关键环节的源码实现与底层优化机制：

### 1. 输入准备：常驻显存 GPUInputBatch 与增量更新

传统框架每步都在 Host 端分配新张量并通过 `cudaMemcpy` 整体刷入显存。而在 V1 中，`GPUModelRunner` 在 GPU 显存中开辟了预分配且大小固定的常驻结构体 **`GPUInputBatch`**：
- **请求槽位池化（Request Slots）**：每个并发请求在进入 `RUNNING` 时被分配一个固定的 `req_state_idx`（0 到 `max_num_seqs - 1`）。
- **增量维护（`_update_states`）**：
  - **新录入的请求（`scheduled_new_reqs`）**：在显存常驻数组中初始化该请求的 Prompt Token 列表、起始位置、以及对应的初始物理 Block 映射。
  - **已运行中的请求（`scheduled_cached_reqs`）**：**无需重新传递历史 Prompt 或旧的 Block 映射**，仅需写入上一步生成的 1 个 Token ID，并在 GPU 缓冲区中递增该序列的长度指针。
- **精确定位采样位置（`logits_indices`）**：
  - 前向传播会输入混合 Batch（含 Prefill Chunk 与 Decode Tokens），但模型最终只有特定位置需要预测下一个 Token。
  - `_prepare_inputs()` 提前扫描计算出所有需要预测位置在 Flat Input 中的偏移量下标，存入 `logits_indices`，避免模型后处理遍历冗余张量。

### 2. 模式决断：CUDA Graph 分桶回放 vs. Eager 动态执行

自回归 Decode 阶段算子尺寸极小（单步每请求只算 1 个 Token），GPU Kernel 执行可能仅需十几微秒，此时 CPU 端频繁调用 CUDA Runtime API 发起 Kernel Launch 的开销会反客为主成为瓶颈。

`GPUModelRunner` 在 `_determine_batch_execution_and_padding()` 中对 Batch 进行动态裁决：
1. **尺寸分桶（Bucket Dispatching）**：
   - 引擎预先为常见 Batch 大小（如 1, 2, 4, 8, 16, 32, 64, 128, 256...）捕获（Capture）并固化好对应的完整 CUDA Graph。
2. **执行路由分支**：
   - **Full CUDA Graph 分支**：如果当前批次全部由单步 Decode 请求组成，系统将总 Token 数微量 Padding 对齐到最近的高位分桶，**直接通过单个指针重放录制好的 CUDA Graph**。整个前向过程零 CPU 介入，Kernel 流水线紧密衔接。
   - **Eager 动态分支**：如果批次中混杂了由 WAITING 准入的 Prefill 分块（Chunked Prefill）或超大 Batch，系统则路由至 Eager 动态执行分支，调用专为可变长度优化的底层算子库（如 FlashAttention-3 或 FlashInfer）。

### 3. 核心前向：PagedAttention 离散寻址与隐藏层表征

进入 `_model_forward()` 后，输入张量穿透 Transformer 各层：
1. **输入嵌入与位置编码**：根据 `input_ids` 与 `positions` 索引 Embedding，并施加 RoPE（Rotary Position Embedding）。
2. **离散寻址 PagedAttention**：
   - 核心注意力层使用映射好的 `slot_mapping` 和 `block_table`，直接按页寻址非连续分布在 GPU 显存中的物理 KV Cache 块。
   - 将当前步新生成的 Key/Value 向量原子写入指定的物理槽位，同时并行为每个 Query 汇聚历史所有 Page Block 中的键值向量，计算出注意力输出。
3. **隐藏层输出**：经过 MLP/FFN 层前向投影，产出整个 Batch 的最终隐向量 `hidden_states`。

### 4. 尾部采样：GPU 原生 Sampler 与极致精简的 DtoH 数据回传

传统流程中，将整个 Batch 的 Logits（Batch Size × 128k Vocab 大小）拷贝回 CPU 内存计算 Softmax 采样极为缓慢。V1 将整个采样后处理完全下沉到 GPU：
1. **仅投影需要采样的位置**：
   - 通过之前计算的 `logits_indices`，只从 `hidden_states` 中截取对应的尾部向量：`sample_hidden_states = hidden_states[logits_indices]`。
   - 仅对这部分切片与 `lm_head` 权重做矩阵乘，生成紧凑的 `logits`（尺寸为 `num_reqs × vocab_size`），跳过所有中间 Prompt Token 的 Logits 计算。
2. **GPU Sampler 就地采样（`sample_tokens`）**：
   - 在 GPU 上调用并行 Sampler Kernel，就地完成温度缩放（Temperature）、Top-K 截断、Top-P 累积概率过滤。
   - 在显存中通过随机数或 Argmax 采样出下一个 Token 的 ID。
3. **极小量 DtoH 传输**：
   - GPU 到 CPU 之间仅需传输每个请求采样出的 **1 个 32-bit 整型 Token ID**（若请求需要则附带极小量 Logprob）。
   - 数据被组装成轻量级的 `ModelRunnerOutput`，返回给 `EngineCore` 进行后续的状态回写与终止检查。

---

## 阶段五：输出反馈、增量解码与流式响应（Output & Streaming）

GPU 完成一步计算后，数据开始沿着链路逆向回传给客户端。

```mermaid
sequenceDiagram
    autonumber
    participant GPU as GPU Worker
    participant Core as EngineCore Loop
    participant IPC as AsyncMPClient
    participant OutProc as OutputProcessor
    participant API as ServingChat
    participant Client as 客户端

    GPU-->>Core: 返回采样 Token ID
    Note over Core: Scheduler.update_from_output()<br/>1. 检查 Stop / Max Tokens<br/>2. 释放已结束请求 KV Cache<br/>3. 打包 EngineCoreOutputs
    Core->>IPC: ZMQ Push (Msgpack):<br/>EngineCoreOutputs
    IPC->>OutProc: 唤醒 process_engine_outputs()
    Note over OutProc: IncrementalDetokenizer<br/>拼接 Token ID & 提取 UTF-8 文本增量
    OutProc->>API: put() 写入<br/>RequestOutputCollector
    Note over API: await queue.get()<br/>封装 SSE 格式 Chunk
    API-->>Client: data: {"choices":[{"delta":...}]}\n\n
```

### 1. 状态回写与终止判定（Scheduler.update_from_output）

`EngineCore` 拿到采样结果后，调用：
```python
# vllm/v1/core/sched/scheduler.py
def update_from_output(
    self,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[int, EngineCoreOutputs]:
```
1. **追加 Token**：将新生成的 Token ID 追加到 `request.output_token_ids`，递增 `num_computed_tokens`。
2. **终止条件判定（Stop Checking）**：
   - 检查新 Token 是否命中了模型内置的 `<|endoftext|>`、`stop_token_ids` 或用户自定义的 `stop` 字符串。
   - 检查当前生成长度是否达到了 `max_tokens` 阈值。
   - 若终止，将请求状态标记为 `FINISHED`，并设定 `finish_reason`（`stop` 或 `length`）。
3. **显存回收与缓存固化**：
   - 对于 `FINISHED` 的请求，`KVCacheManager` 释放请求所占用的私有物理块。
   - 同时将该请求完整的 Prompt + Output 序列挂载到 Radix Tree 的前缀缓存节点中，使其转为可被后续请求命中的缓存（在显存紧张时由 LRU 策略淘汰）。
4. **输出打包**：构造 `EngineCoreOutputs`，通过 IPC 发回前端。

### 2. 增量分词还原（Incremental Detokenization）

在前端进程中，`OutputProcessor` 拿到 `EngineCoreOutputs`：
- **源码文件**：`vllm/v1/engine/detokenizer.py`、`vllm/v1/engine/output_processor.py`

在流式响应中，简单地对每个新 Token 调用 `tokenizer.decode([token_id])` 是错误的，因为在 UTF-8 编码下，一个多字节字符（例如汉字占 3 个字节，Emoji 占 4 个字节）常常被 BPE 分词器切分成多个跨越不同 Token 的独立字节片段。如果单独解码某个 Byte Token，会出现 ``（乱码替换符）。

`IncrementalDetokenizer` 维护了精细的前缀解码状态：
- 保存历史解码文本与剩余未决字节缓存（Unfinished Bytes）。
- 每次收到新的 Token ID，尝试拼合未决字节并进行增量解码。
- 只有当构成完整有效的 UTF-8 字符边界时，才输出新增的文本切片（`new_text`）。

### 3. 唤醒协程与 Server-Sent Events（SSE）推送

1. 解码得到的增量文本与 Token 元信息被封装成 `RequestOutput`。
2. `OutputProcessor` 将其推入该请求初始绑定的 `RequestOutputCollector` 队列中。
3. 之前挂起在 `AsyncLLM.generate()` 中的 `await queue.get()` 被立即唤醒，`yield` 出该对象。
4. `OpenAIServingChat` 将其序列化为符合 OpenAI 规范的 SSE 数据包：
   ```text
   data: {"id":"chatcmpl-a1b2c3","object":"chat.completion.chunk","created":1730275200,"model":"meta-llama/Llama-3-8B-Instruct","choices":[{"index":0,"delta":{"content":"你"},"finish_reason":null}]}

   ```
5. 数据经由底层 HTTP 传输流写入 TCP Socket，最终实时呈现在用户的终端或前端界面上。

---

## 异构模型架构支持：计算与多态 Cache 的统一抽象

在前文剖析的端到端生命周期中，调度器分配显存、执行器驱动前向推理、状态机回写结果，整套流程顺畅运转的前提是系统对模型结构有一套通用的抽象。然而，当前主流大语言模型在网络结构上呈现出高度异构性：

- **标准密集 Transformer（如 LLaMA、Mistral）**：采用多查询/分组查询注意力（MHA/GQA）与密集 FFN，自回归生成时 KV Cache 体积随上下文长度严格线性递增。
- **混合专家模型（MoE，如 Mixtral、DeepSeek-V3、Qwen-MoE）**：保留 Transformer 骨干，但在前馈层引入路由门控网络，单步仅稀疏激活少数专家（Top-K Experts）。
- **潜变量低秩注意力（MLA，如 DeepSeek-V2/V3）**：通过低秩投影将庞大的 Key/Value 矩阵压缩为极低维度的隐向量（Latent Vector），单 Token 的 Cache 显存占用降低 80% 以上。
- **状态空间与循环混合模型（SSM，如 Mamba、Jamba）**：摒弃了全局自注意力机制，依赖一阶线性递推方程维护上下文，其所需的隐状态（Conv State 与 SSM State）尺寸固定，不随生成步数增长。

为了在统一的控制流水线中支持这些计算模式与缓存需求迥异的模型，vLLM V1 在显存、计算和控制三个层次建立了分层抽象机制。

```mermaid
flowchart TD
    subgraph SchedLayer["1. 调度控制层 (Scheduler)"]
        TokenBudget["Token 预算追踪<br/>num_computed_tokens 追赶 num_tokens"]
        BlockAlloc["物理 Block 粒度申请<br/>allocate_slots(num_new_tokens)"]
    end

    subgraph CacheLayer["2. 缓存状态抽象层 (KVCacheSpec)"]
        FullSpec["FullAttentionSpec<br/>(标准 MHA/GQA 键值对)"]
        MLASpec["MLAAttentionSpec<br/>(低秩潜向量压缩缓存)"]
        MambaSpec["MambaSpec<br/>(固定尺寸循环隐状态)"]
        SWASpec["SlidingWindowSpec<br/>(滑动窗口局部循环缓存)"]
    end

    subgraph ExecLayer["3. 算子与执行层 (Model Runner)"]
        AttnDispatch["Attention 多态包装<br/>(FlashAttention / FlashMLA / PagedAttn)"]
        MoEDispatch["FusedMoE 算子<br/>(门控路由 / 稀疏专家并行执行)"]
        SSMDispatch["Mamba Mixer<br/>(causal_conv1d / selective_scan)"]
    end

    SchedLayer --> CacheLayer
    CacheLayer --> ExecLayer
```

### 1. 显存状态抽象：多态 `KVCacheSpec` 体系

在经典推理框架中，引擎通常假设模型每层都需要存储 `[key, value]` 两个形状固定的张量。这种强假设使得系统在面对 MLA 或 Mamba 等新型架构时难以复用显存调度逻辑。

在 V1 架构中，系统通过 `KVCacheSpec` 抽象基类（源码位于 `vllm/v1/kv_cache_interface.py`）将显存管理从具体的“KV 键值对”泛化为“广义上下文状态（Context State）”：

- **标准注意力（`FullAttentionSpec`）**：
  对应传统的 MHA 与 GQA 结构。Spec 中记录层数、KV 头数、头维度以及数据精度，计算出单个 Token 所需的物理字节数，进而映射到固定大小的 Page Block 中。
- **潜变量压缩注意力（`MLAAttentionSpec`）**：
  针对 DeepSeek MLA 架构，KV Cache 不再单独保存多头的 Key 与 Value，而是仅保存压缩后的低维潜变量向量（如 512 维）以及解耦的 RoPE Key。在显存管理器视角下，每个 Token 的状态尺寸大幅缩减，但对外依然呈现为离散的物理 Block，完美兼容既有的分页显存管理与基数树前缀复用逻辑。
- **循环与状态空间模型（`MambaSpec`）**：
  针对 SSM 架构，模型每层维护固定尺寸的一维卷积状态（`conv_state`）和连续状态（`ssm_state`）。由于该状态的大小仅与并发请求数相关、与序列长度无关，`MambaSpec` 将其对齐到请求槽位（Request Slot）上预开辟的固定缓冲区，或通过块对齐（Block-aligned）模式纳入 Page 管理，从而避免为非 Attention 架构单独重写调度器。
- **局部与滑动窗口缓存（`SlidingWindowSpec`）**：
  针对 Mistral 等带有滑动窗口限制的模型，Spec 显式定义窗口长度（`sliding_window`）。底层的 Cache 管理器仅在窗口跨度内轮转分配物理块，超出版图的历史 Block 被自动复用或回收。

通过 `KVCacheSpec` 的多态转换，底层的 `KVCacheManager` 无需关注不同网络层究竟在写入什么数据，始终只负责维护全局统一大小的物理 Block 池。

### 2. 计算执行抽象：统一模型契约与算子多态

在模型执行层（`vllm/model_executor/models/`），所有模型必须遵循标准的前向接口契约，对外屏蔽内部神经元连接的复杂性：

```python
def forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    # 无论模型内部是 Dense、MoE 还是 SSM，最终统一输出隐藏层张量
    return hidden_states
```

为了兼顾通用契约与特定架构的执行效率，系统引入了两项关键设计：

1. **上下文隐式解耦（`set_forward_context`）**：
   不同架构在执行注意力或状态更新时，所需的寻址元数据存在显著差异（例如标准 Attention 需要每层完整的 `block_table`，而部分混合模型仅在特定层需要寻址）。ModelRunner 在执行前向之前，将当前步所需的寻址映射、批次分桶描述符统一挂载到线程局部的 `forward_context` 中。各网络层在内部按需拉取所需元数据，避免了在模型前向参数中逐层透传复杂的控制变量。
2. **多态算子包装（Operator Abstraction）**：
   模型的各个子模块被解耦为通用构件：
   - **`Attention` 算子包装**：网络定义中仅声明统一的 Attention 层，底层由 Runner 根据加载的模型 Spec 和硬件特性，自动路由到最适合的专用 Kernel。例如标准模型分发至 PagedAttention 或 FlashAttention-3，DeepSeek 模型分发至 FlashMLA，滑动窗口模型分发至 Chunked Local Attention。
   - **`FusedMoE` 算子包装**：对于混合专家模型，路由器的门控打分（Softmax / Top-K）、输入 Token 的重排分发（Dispatch）、专家的稀疏矩阵乘法以及输出结果的加权求和，被全部封装进统一的高性能融合 Kernel 中。在模型主干看来，MoE 结构与标准 FFN 层在调用方式和输入输出维度上完全等价。

### 3. 调度控制抽象：Token 进度推进模型

不同模型在生成阶段的单步行为是完全一致的：每处理一个输入 Token，状态机便前进一步。vLLM V1 将调度器的控制核心高度抽象为**Token 进度的数学追赶**，从而彻底脱离具体模型架构：

- **状态解耦**：调度器仅维护 `num_computed_tokens`（模型已消化的上下文长度）与 `num_tokens`（当前序列的目标长度）。
- **预算驱动**：在每一步调度中，调度器根据系统的 `token_budget` 计算出当前请求允许推进的步长：
  
  $$\Delta n = \min(\text{num\_tokens} - \text{num\_computed\_tokens}, \quad \text{budget})$$

- **按需索取**：调度器调用 `KVCacheManager.allocate_slots(request, \Delta n)`。此时，显存管理器根据当前模型绑定的 `KVCacheSpec`，自动将 $\Delta n$ 个 Token 换算为需要新申请的物理 Block 数量。对于传统 Transformer，该操作分配新的 KV 页块；对于 Mamba 等固定状态模型，该操作直接确认槽位就绪，无需额外申请序列显存。

这种控制与物理细节的分离，使得同一套调度循环能够零改动地支持从小型 Dense 模型到数千亿参数异构 MoE / SSM 模型的平稳调度。

### 异构模型架构支持对比

下表总结了典型异构模型架构在计算、状态与 vLLM 统一抽象机制上的映射关系：

| 模型架构类型 | 代表模型 | 核心计算与神经元特征 | 上下文状态（Cache）特征 | vLLM 统一适配策略 |
| :--- | :--- | :--- | :--- | :--- |
| **标准 Dense Transformer** | LLaMA-3, Mistral | 密集 SwiGLU FFN，标准 MHA / GQA 注意力 | $K, V$ 矩阵随序列长度线性膨胀 | 绑定 `FullAttentionSpec`；按 Block 分配 PagedAttention 物理槽位 |
| **潜变量压缩注意力 (MLA)** | DeepSeek-V2 / V3 | 512 维低秩压缩投影，解耦 RoPE 运算 | 仅缓存低维隐向量 $c_t^{KV}$ 与 RoPE Key | 绑定 `MLAAttentionSpec`；复用统一物理 Block，底层路由至 FlashMLA |
| **混合专家模型 (MoE)** | Mixtral, Qwen-MoE | Router 动态门控路由，Top-K 专家稀疏激活 | 取决于底层注意力类型，FFN 层无额外持久状态 | 封装 `FusedMoE` 算子；对外暴露标准 FFN 契约，调度器视为黑盒 |
| **状态空间 / 循环混合 (SSM)** | Mamba, Jamba | 线性递推方程，无全局自注意力矩阵乘 | **固定尺寸**的卷积状态与循环状态，不随长度增长 | 绑定 `MambaSpec`；将隐状态分配给请求常驻槽位，跳过传统 KV 申请 |
| **局部滑动窗口 (SWA)** | Mistral (部分层) | 仅在固定窗口 $W$ 范围内计算局部自注意力 | 仅保留最近 $W$ 个 Token 的局部键值缓存 | 绑定 `SlidingWindowSpec`；显存管理器以 Block 为单位执行环形滚动复用 |

---

## 核心机制速查表：V1 对比 V0 架构演进

| 维度 | 经典 V0 架构 (`vllm/engine`) | 全新 V1 架构 (`vllm/v1`) | 架构优势 |
| :--- | :--- | :--- | :--- |
| **进程模型** | 单进程 AsyncIO 事件循环混合运行所有逻辑 | Frontend 进程与 EngineCore 后端进程物理隔离（IPC 通信） | 消除 Python GIL 竞争，彻底隔离 Tokenizer/Detokenizer CPU 抖动 |
| **调度抽象** | `SequenceGroup` / `Sequence` 复杂两级嵌套 | 纯扁平的 `Request` 实体 | 降低 80% 以上的 Python 控制流开销，调度逻辑大幅简化 |
| **调度阶段** | 严格区分 Prefill 队列与 Decode 队列 | 统一基于 Token Budget 追赶目标长度 | 原生融合 Chunked Prefill、Prefix Cache 与投机解码 |
| **前缀缓存** | 基于哈希表的 `BlockSpaceManagerV2` | 统一的基数树（Radix Tree）Prefix Cache 内存管理器 | 树状前缀查找更快，自动实现多轮对话显存零拷贝复用 |
| **GPU 张量准备** | 每个 Step 重新在 CPU 端构造 Batch 张量并拷贝到 GPU | 常驻显存的 `GPUInputBatch` 增量更新 | 避免了每一步巨大的 Host-to-Device 张量组装与传输开销 |
| **CUDA Graph** | 针对固定几个 batch 尺寸粗粒度 capture | 灵活的分桶（Bucket）与精细化的 Micro-batching Padding | 提升小 Batch Decode 阶段的 GPU Kernel 占空比 |

---

## 关键源码定位索引

便于在本地仓库 `/home/daneel/develop/upstream/vllm` 中逐行对照阅读：

| 阶段 / 核心职责 | 核心类 / 模块 | 关键源文件相对路径 | 核心入口函数 |
| :--- | :--- | :--- | :--- |
| **HTTP 入口** | `OpenAIServingChat` | `vllm/entrypoints/openai/chat_completion/serving.py` | `create_chat_completion()` |
| **异步引擎包装** | `AsyncLLM` | `vllm/v1/engine/async_llm.py` | `generate()`, `add_request()` |
| **输入预处理/分词** | `InputProcessor` | `vllm/v1/engine/input_processor.py` | `process_inputs_async()` |
| **跨进程客户端** | `AsyncMPClient` | `vllm/v1/engine/core_client.py` | `add_request_async()`, `process_outputs_socket()` |
| **后端引擎主循环** | `EngineCore` | `vllm/v1/engine/core.py` | `step()` |
| **统一调度器** | `Scheduler` | `vllm/v1/core/sched/scheduler.py` | `schedule()`, `update_from_output()` |
| **显存与前缀缓存** | `KVCacheManager` | `vllm/v1/core/kv_cache_manager.py` | `allocate_slots()`, `free()` |
| **多态 Cache 规范** | `KVCacheSpec` | `vllm/v1/kv_cache_interface.py` | `FullAttentionSpec`, `MLAAttentionSpec` |
| **GPU Worker** | `GPUWorker` | `vllm/v1/worker/gpu_worker.py` | `execute_model()` |
| **模型执行与 Graph** | `GPUModelRunner` | `vllm/v1/worker/gpu_model_runner.py` | `execute_model()`, `_prepare_inputs()` |
| **输出与增量解码** | `OutputProcessor` | `vllm/v1/engine/output_processor.py` | `process_outputs()` |
| **流式 Detokenizer** | `IncrementalDetokenizer` | `vllm/v1/engine/detokenizer.py` | `update()` |
