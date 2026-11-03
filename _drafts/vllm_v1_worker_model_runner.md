---
layout: post
title: "深入浅出 vLLM V1：Worker 与 ModelRunner 怎样执行一次模型计算"
tags: llm vllm architecture distributed-systems deepseek gpu-kernel
date: 2026-10-30
update: 2026-11-06
featured: false
---

* TOC
{:toc}

## 接着上一篇：块已经分好，GPU 怎么开始计算？

[上一篇]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})讲到，Scheduler 决定了请求 A 本步计算多少个 Token，并为它分配了缓存块。接下来，Runner 还要将请求数据整理成 GPU 输入，并将物理块号转换为各层可用的缓存访问信息。

本篇沿着同一个请求，把中间这段过程接起来。读者只需了解 Transformer 的嵌入、注意力、前馈和自回归生成；块、页和缓存组沿用上一篇的含义，遇到具体地址时再简要回顾。

先认识三个角色：

- **Scheduler** 在 CPU 上决定：本步算谁、算多少、允许使用哪些缓存块。
- **Worker** 是负责某个 GPU 的工作进程中的执行对象：选择设备、建立跨 GPU 通信，并接收执行调用。
- **ModelRunner** 是 Worker 内组织模型计算的对象：保存请求数据，把调度计划整理成 GPU 数组，调用已经加载的模型，再组织采样与结果回传。

```mermaid
flowchart TD
    S["Scheduler 的计划<br/>A 计算前 64 个 Token，使用指定缓存块"] --> B["Runner 登记请求、收集工作量<br/>选择本步执行方式与尺寸"]
    B --> R["Runner 准备输入<br/>Token ID、位置、请求边界、缓存地址"]
    R --> M["模型前向<br/>逐层计算，并读写各层缓存"]
    M --> H["隐藏状态<br/>每个输入位置经过模型后的向量"]
    H --> P["词表投影与采样<br/>需要生成时，选出下一个 Token"]
    P --> O["返回有效结果<br/>Scheduler 决定继续还是结束"]
```

全文按执行顺序展开：**启动准备 → 接收计划并登记请求 → 选择执行方式和尺寸 → 填充输入并准备缓存地址 → 模型前向 → 采样与回传。**

这里有两种会留下来的结果：**各层缓存留在 GPU 上供后续前向读取；生成的 Token 等少量结果返回调度侧。**

### 本文固定追踪的 A 和源码版本

模型仍是 **DeepSeek-V4.1-Flash-1017**，下文简称 Flash；A 的 Prompt 有 512 个 Token，首步只算位置 `[0,64)`，没有前缀命中，不启用投机解码。先把 Tokenizer 的结果写成：

下面使用调度数据中的字段名表示 A，`t0` 等记号代表整数 Token ID：

```text
prompt_token_ids = [t0, t1, ..., t511]  # 完整 Prompt，共 512 个 Token
num_computed_tokens = 0               # 已计算的 Token 数
num_scheduled_tokens["A"] = 64       # 本步计算 t0..t63
```

本文核对的是本地 vLLM 提交 `0c81a0371f586cc50a0daad6d216fbac21cf1a2d`（2026-10-29），模型配置提交为 `1bae0e1088993b9b82de08f59de5be5a34e42170`，下文以这两个版本为准。下文源码路径均相对于 vLLM 仓库。

使用的是 **V2 Runner**：`vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner`。旧实现位于 `vllm/v1/worker/gpu_model_runner.py`；两者类名相同，本文的方法和状态组织均以 V2 为准。

缓存数值继续沿用上一篇的固定条件：40 层主干，PP/PCP/DCP 为 1，hybrid 缓存管理，SM100 上选用 FlashMLA MXFP8 packed 路径，主缓存格式 `fp8_ds_mla`、索引 K 为 FP8、布局 `BLHNC`。这些数值来自源码规划。PP/PCP/DCP 为 1 表示流水线和上下文维度均保持完整，张量并行规模由其自身配置决定。

## 一、先看启动：请求到达前，Worker 和 Runner 准备了什么？

如果每来一个请求都加载一次权重、分配一次全部历史存储，执行成本会很高。vLLM 将这些工作提前完成；A 到达时，主要是登记请求和取得已有存储中的块。

### 1. Worker 选定 GPU，并让参与计算的进程能够通信

`GPUWorker.init_device()` 主要解决三个具体问题：

1. **这个进程往哪张 GPU 放张量？** 根据本地 rank 和设备映射确定 CUDA 设备，设置当前设备，并检查 GPU 是否支持模型的数据类型。
2. **需要与哪些进程交换数据？** `init_worker_distributed_environment()` 建立分布式通信环境，再按配置建立模型并行通信组。例如，张量并行将一次层计算分到多张 GPU，这些进程需要在指定组内交换或合并结果。
3. **还能留多少显存给缓存？** 通信库会占用显存，因此先初始化 NCCL 等资源，再取显存快照；后续结合权重占用、运行时工作空间和显存分析确定缓存预算。最终缓存容量由这些信息共同确定。

这一步结束后，Worker 知道自己负责的设备，参与并行计算的进程也知道如何通信。A 的历史将在请求进入系统并执行前向时建立。

### 2. Runner 先构造模型对象，再把权重装进去

`GPUModelRunner.load_model()` 调用模型加载器。可以把加载过程理解成两步：

- **构造网络**：读取模型配置中的架构等信息，由模型注册表找到具体 Python 类，创建嵌入层、各个 Decoder Layer、注意力、前馈等对象。
- **填入参数**：读取权重文件，将参数装入这些对象；必要时进行量化格式等加载后处理。

Flash 在本文路径中的模型入口类是 `DeepseekV41LLMForCausalLM`。它里面有主干 `DeepseekV4Model`，主干里有 `self.layers`；每一个元素是具体的 `DeepseekV4DecoderLayer`，层里又有 `self.attn` 和 `self.ffn`。以后说“第 2 层注意力对象”，指的就是这里实际创建出来的对象。

**权重来自模型文件，供所有请求计算使用；KV Cache 中的记录由请求的前向计算产生。** 随着 A 的输入逐步经过模型，各层会生成相应的缓存记录，供后续位置计算注意力时读取。

### 3. Flash 需要保存哪几类数据？

理解存储规格前，先看模型要保存什么。普通 Transformer 为后续位置保留历史 K/V；Flash 将“附近的细节”和“较远的历史”分开处理，还需要检索与压缩的辅助数据。

| 保存的数据 | 为什么需要它 | 用第 2 层和 A 来理解 |
| --- | --- | --- |
| SWA，即滑动窗口缓存 | 最近的上下文保留逐 Token 的细节 | 本例窗口 128；A 首步有 64 个位置，就保存这 64 个位置的记录 |
| 主 latent，即压缩后的历史表示 | 用较少记录保留长历史，供注意力读取；latent 在这里是承载 K/V 信息的紧凑向量 | 第 2 层将每两个原始 Token 汇成一条记录，64 个位置产生 32 条 |
| 索引 K | 先用较小的检索表示筛选相关历史，再读取对应主 latent，避免每次都仔细读取全部长历史 | 与那 32 条主记录对应，建立 32 条索引记录 |
| 压缩器工作状态 | 一组 Token 的压缩可能尚未完成，需要保存中间的向量和分数，供后续计算接上 | 若 Chunk 边界切开一个待压缩组，需要将尚未合并的数据保留到后续计算 |

压缩器工作状态用请求私有、可循环复用的固定空间保存。即使 A 的首个 64 Token 恰好对齐压缩边界，运行时也要为这种跨步状态预留空间。

长历史由源层生产，供相应的消费者层读取。本文配置中，层 2/8/14/20 是**源层**：它们生成并保存主 latent 与索引 K；相应的其他层可以读取源层的缓存，复用同一来源的历史。层 2/8/14 的压缩比为 2，层 20 为 1。各层自己的 SWA 则另行保存。

### 4. `KVCacheSpec` 是缓存对象回答的“我要什么存储”

模型构造时，需要缓存的对象会用名字登记到 `compilation_config.static_forward_context`。先把这个长名字理解成一个字典即可：**缓存对象的名字 → 实际对象**。例如 `CompressorStateCache` 创建时会登记自己，此时它的 `kv_cache` 还是一个空张量。

接下来，Runner 的 `get_kv_cache_spec()` 经由 `gpu/attn_utils.py` 遍历这些对象，调用各自的 `get_kv_cache_spec(vllm_config)`，得到“名字 → 存储规格”的字典。需要独占存储的对象返回相应规格，其余对象可返回空值。

因此，**`KVCacheSpec` 由模型实现中的方法，根据模型配置、缓存配置及后端要求生成**。以第 2 层主 latent 为例，省略部分字段后的规格含义如下：

```python
MLAAttentionSpec(
    block_size=256,           # 一个逻辑块覆盖的原始 Token 数
    num_kv_heads=1,
    head_size=512,            # 向量的语义维度
    tokens_per_state=2,       # 每条压缩记录对应的原始 Token 数
    cache_dtype_str="fp8_ds_mla",
    dtype=torch.uint8,        # 打包字节存储
    state_content_bytes=528, # 每条记录的内容字节数
)
```

这里最值得理解的是四点：

- `block_size=256`：一个逻辑块覆盖 **256 个原始 Token**。
- `tokens_per_state=2`：每条记录对应两个原始 Token，所以这一层每页容纳 `256 / 2 = 128` 条记录。
- `head_size=512` 描述向量的语义维度；`state_content_bytes=528` 才是本路径中每条打包记录的实际内容字节数，其中还包含量化格式需要的信息。
- `dtype=torch.uint8` 表示这份缓存按打包字节存放，模型计算使用的数据类型则由各算子决定。

于是，这一层的主 latent 页面内容为 `128 × 528 = 67,584` 字节。具体页对齐要求也由规格和后端决定，其他格式应按各自规格计算。

缓存的保留方式由规格类型和相应字段共同描述：SWA 对象返回 `SlidingWindowMLASpec`，本例含 `block_size=32`、`sliding_window=128`；压缩器返回 `CircularBufferSpec`，本例为 8 行、每行 1024 个 FP32 值。规格类型及其字段一起告诉缓存管理代码：这是窗口历史、长历史，还是可以循环使用的工作空间。

### 5. 分配显存，再把实际张量交给缓存对象

有了规格和显存预算，缓存规划代码决定组、每组的页面安排和可用块数，生成 `KVCacheConfig`。Runner 的 `initialize_kv_cache()` 收到它后，才真正建立缓存张量与访问它们需要的结构。

关键调用在 `gpu/attn_utils.py` 的 `init_kv_cache()`：

```text
allocate_kv_cache(...)        分配缓存存储，得到各份缓存的张量
map_kv_caches_to_kernel_blocks(...)  按内核需要整理访问视图
bind_kv_cache_to_layers(...)  按名字找到对象，把对应张量交给它
```

绑定时会调用 `forward_context[layer_name].bind_kv_cache(kv_cache)`。例如压缩器工作状态的实现就是：

```python
self.kv_cache = kv_cache.squeeze(1)
```

它把分配好的张量保存到对象字段，并去掉大小为 1 的维度。这里的**张量视图**指同一份底层存储的形状和步长解释，与原张量共享底层数据。以后压缩器调用 `self.kv_cache`，就能访问这片存储。

此时还要区分两件事：

- **启动时**：第 2 层的缓存对象拿到了能访问许多物理块的存储张量；各请求使用哪些块，由运行时调度决定。
- **调度 A 时**：Scheduler 给 A 分配块号。Runner 将这些块号写入 A 的块表，模型才知道本次该访问存储中的哪些部分。

本例共有 51 份缓存规格：40 份 SWA、4 份主 latent、4 份索引 K、3 份压缩器工作状态。它们按上一篇的规则组成四组；这些张量在启动时分配，随后跨步复用。

### 6. 另外两类常驻数据：请求状态和输入缓冲区

除权重、缓存外，Runner 还准备了可复用的数据容量：

| 对象 | 放什么 | A 执行完首步后如何处理 |
| --- | --- | --- |
| `RequestState` | 请求的 Token 历史、进度、采样信息、最近采样结果等跨步状态 | 保留，下一步还要找回 A |
| `InputBuffers` | 本次计算用的 Token ID、位置等 GPU 数组 | 下步可以重新填写 |
| `InputBatch` | 描述本步哪些请求参与，以及它们在输入数组中的区间等信息 | 随本步批次组织 |
| 各层 KV Cache | 模型前向算出的历史及压缩工作状态 | 按 Scheduler 的持有、共享和回收规则保留 |

### 7. 准备执行候选，再用模拟批次预热和捕获 CUDA Graph

GPU 一次模型前向包含很多算子。若 CPU 每步都逐个发起相似操作，会产生重复开销。**CUDA Graph** 将兼容的一段 GPU 操作及其依赖提前记录下来；运行时把新数据填进约定的缓冲区，再回放这些操作。这里的准备发生在启动过程中，主线可以分成两个阶段：

1. **缓存初始化时，先建立“准备捕获什么”的候选表。** `GPUModelRunner.initialize_kv_cache()` 在建立缓存、块表和注意力后端相关结构后，调用 `resolve_cudagraph_mode_and_sizes()`，结合配置中的 `cudagraph_capture_sizes`、后端支持能力等确定模式和尺寸，再创建 `ModelCudaGraphManager`。其基类 `CudaGraphManager` 的构造函数调用 `_init_candidates()`，建立待捕获的描述符和运行时匹配用的候选表。例如，配置可以为 Decode 准备 `FULL` 整图候选，为 Prefill 或混合批次准备 `PIECEWISE` 分段图候选。此时保存的是模式、容量和适用条件等描述。
2. **后续编译与预热阶段，真正运行模型并捕获图。** `GPUWorker.compile_or_warm_up_model()` 组织编译和算子预热，在启用图捕获时调用 `GPUModelRunner.capture_model()`，再进入管理器的 `capture()`。管理器按候选描述符组织模拟输入、块表和注意力元数据，使用已加载的模型及可复用缓冲区执行预热，然后捕获相应计算。`FULL` 保存整段前向的图，`PIECEWISE` 通过编译路径或相应包装器捕获计算片段；捕获完成后，管理器将 `_graphs_captured` 置为 `True`，运行时才能匹配这些图候选。

例如，为容量 64 准备图时，启动阶段用模拟批次记录兼容的计算；A 到达后再把它的 Token ID、位置和缓存访问信息填进约定缓冲区。**启动时准备可复用的执行方式，运行时按本批数据选择其中兼容的一种。** 第三节将沿 A 说明如何匹配 `NONE`、`PIECEWISE` 和 `FULL`。

以上是正式执行前的准备主线。显存预算评估也可能临时试捕获部分图以估算开销，正式运行使用的图随后重新捕获。完整启动过程见[启动篇]({% link _drafts/vllm_v1_startup.md %})。

## 二、A 的计划到达：登记请求，收集本步工作量

### 1. `SchedulerOutput` 携带哪些数据？

上一篇给 A 首步分配了下面这些块。组内缓存共用请求块表，但每一层、每一种缓存使用物理块内各自的页面。

| 组 | 保存内容 | 逻辑块跨度 | A 的首步块表 |
| --- | --- | --- | --- |
| G0 | 偶数层的 20 份 SWA | 32 个原始 Token | `[1,2]` |
| G1 | 奇数层的 20 份 SWA | 32 个原始 Token | `[3,4]` |
| G2 | 源层 2/8/14/20 的主 latent 和索引 K | 256 个原始 Token | `[5]` |
| G3 | 源层 2/8/14 的压缩器工作状态 | 每请求的循环空间 | `[6]` |

`G0`–`G3` 是本例组号，具体分组随缓存规划确定。块表 `[1,2]` 的意思是：这个请求在该组的逻辑块 0、1，分别位于物理块 1、2。

下面只展示 `SchedulerOutput` 的关键字段和含义，其余构造字段省略：

```text
scheduled_new_reqs:
  - req_id: "A"
    prompt_token_ids: [t0, ..., t511]
    prefill_token_ids: [t0, ..., t511]
    num_computed_tokens: 0
    block_ids: ([1,2], [3,4], [5], [6])
    sampling_params: A 的采样规则

num_scheduled_tokens: {"A": 64}
total_num_scheduled_tokens: 64
```

`prefill_token_ids` 是 V2 建立待计算 Token 历史时使用的字段；本例新请求未命中前缀，它与完整 Prompt 相同。**512 个已知 Token 构成请求的输入历史，本步计算其中的 64 个**，工作量由 `num_scheduled_tokens` 指定。

计划提供请求数据、进度、块号及其他控制信息。Runner 使用已加载的权重执行计算，将 A 新产生的历史写入已分配的缓存存储。

### 2. Runner 把 A 放入可跨步找到的状态位置

`execute_model()` 先清理已结束或需要释放的状态，再通过 `add_requests()`、`update_requests()` 登记新请求和更新已有请求，最后提交块表的暂存写入。

假设 A 被放在请求状态数组的第 7 个位置，下步 A 仍可以通过这个位置找到自己的历史。本批若只执行 A，它在批次中却是第 0 个请求。因此 Runner 需要一个映射：

```text
input_batch.req_ids = ["A"]
input_batch.idx_mapping = [7]  # 本批第 0 个请求对应持久请求状态的第 7 个位置
```

这里的 7 是示例状态位置。`idx_mapping` 将本步批次顺序与跨步保存的请求状态关联起来。

以后 A 再执行，可以复用已登记的 Prompt，并按调度计划更新计算进度、追加缓存块或恢复请求状态。若 Scheduler 指定了块清零、写时复制，`update_requests()` 也会在前向之前执行，先清零相应新块，再做计划中的块复制。

### 3. 收集本步请求数、Token 数和输入长度条件

登记好请求后，Runner 读取 `num_scheduled_tokens`，并调用 `gather_batch_req_state()` 收集参与本步的请求状态及工作量。对只调度 A 的首步，此时已经知道：本批有 1 个请求、64 个输入 Token，并且包含 Prefill。

这些数量足以用于下一步选择执行方式和容量。具体的 `input_ids`、`positions` 等 GPU 输入数组，将在尺寸确定后填写。

## 三、先选执行方式和尺寸：直接调用，还是回放 CUDA Graph？

Runner 已知道 A 本步计算 64 个 Token。接下来先调用 `dispatch_cg_and_sync_dp()`，决定使用哪种执行方式，以及输入缓冲区需要填到多大；第四节再按这个结果准备具体数组和缓存地址。

### 1. 先确定本步执行描述符

启动时已经准备好可用的图候选；现在 Runner 根据 A 所在批次的实际工作量进行匹配。**本步选择是在已准备的候选范围内进行的。** 返回的 `BatchExecutionDescriptor` 描述本次执行，关键字段如下：

| 字段 | 含义 |
| --- | --- |
| `cg_mode` | 本步使用 `NONE`、`PIECEWISE` 或 `FULL` |
| `num_tokens` | 本次执行的 Token 容量，可能包含补齐位置 |
| `num_reqs` | 图要求的请求容量；`PIECEWISE` 候选通常为 `None`，表示按真实请求数组织 |
| `uniform_token_count` | 候选若限定每请求相同的输入长度，则记录该长度，例如普通 Decode 为 1 |
| `max_query_len` | 某些 Decode 图允许的每请求输入长度上限 |

### 2. 本步大致怎样选择？

先看单个数据并行副本、普通批次的主线。`dispatch_cg_and_sync_dp()` 组织派发，候选匹配由 `CudaGraphManager.dispatch()` 完成：

1. **有明确的直接执行要求时，选 `NONE`。** 函数参数 `need_eager=True` 会直接生成 `cg_mode=NONE` 的描述符。例如显存分析运行会使用这个入口；某些需要动态处理的输入也会要求直接执行。
2. **其余情况，查询本批 Token 数对应的候选。** 候选表由配置中的 `cudagraph_capture_sizes` 等信息预先建立，可以将实际 Token 数映射到一个捕获容量。
3. **按 `FULL`、`PIECEWISE` 的优先顺序检查兼容性。** 候选必须容纳本批 Token 数和所需请求数；若限定 `uniform_token_count`，本批也要满足相同的每请求输入长度；若限定 `max_query_len`，本批需要满足对应上限。启用 LoRA、微批次时，还要匹配相应条件。
4. **返回第一个兼容候选；候选匹配失败时返回 `NONE`。** 例如图尚未完成捕获、批次超出捕获容量，或当前批次形状与已有候选要求不同，都会落到直接执行。

因此，常见的“Decode 使用整图、Prefill 使用分段图”来自具体配置下的候选与匹配结果。`FULL` 也可以在配置和后端支持时服务于混合批次。

A 的首步可以这样代入。下面假设只调度 A，且 `need_eager=False`，各行分别表示一种可能的候选配置：

| 已准备的候选 | A 首步：1 个请求、64 个输入 Token | 选择结果 |
| --- | --- | --- |
| `FULL` 候选限定 `uniform_token_count=1`，另有容量 64 的兼容 `PIECEWISE` 候选 | A 本步每请求输入长度为 64，匹配分段候选 | `PIECEWISE` |
| 有容量至少为 64、允许本批形状的混合批次 `FULL` 候选 | A 满足整图候选的要求 | `FULL` |
| 只准备了单 Token Decode 专用图，或捕获容量小于 64 | A 超出这些候选的适用范围 | `NONE` |

源码还会保护 Prefill 的匹配边界：当本批包含 Prefill，Runner 将传给派发函数的 `max_query_len` 设为 `None`；限定了该字段的可变长度 Decode 专用图因此会被跳过。这样即使某个 Prefill 很短，也会继续匹配适用于它的候选。

若 `dp_size > 1`，`dispatch_cg_and_sync_dp()` 还要协调各数据并行副本的执行方式和补齐尺寸。普通协调路径中，任一副本需要 `NONE`，各副本就共同采用直接执行；其余情况按协调后的尺寸与条件重新匹配。这样参与通信的副本可以遵守一致的执行安排。

## 四、按选定尺寸准备输入、缓存地址和元数据

### 1. 把本步要算的 Token 填进 GPU 数组

`prepare_inputs()` 接收调度计划、已收集的请求状态和选定的 `batch_desc`，据此填充输入缓冲区。对 A 的第一步，`InputBatch` 中的相关字段如下。示例以列表展示张量内容，只列出真实输入部分；下文使用这些字段的短名。

```text
input_batch.input_ids       = [t0, t1, ..., t63]  # 本步 Token ID
input_batch.positions       = [0, 1, ..., 63]     # 在 A 中的原始位置
input_batch.query_start_loc = [0, 64]            # A 使用 input_ids[0:64]
input_batch.seq_lens        = [64]               # 本步结束时的序列长度
```

这四个名字分别回答四个不同问题：

- `input_ids`：本步算哪些 Token？数组元素是整数 Token ID。
- `positions`：这些 Token 在 A 的完整序列里处于哪里？位置编码和缓存寻址都需要它。
- `query_start_loc`：每个请求在 `input_ids` 中的起止下标。相邻两项给出一个请求的输入区间，末项是整个数组的结束边界。例如 `[0,64]` 表示 A 使用 `input_ids[0:64]`，共 64 个 Token。
- `seq_lens`：本步执行到的序列边界是多少？A 本步到 64，各位置按因果规则读取截至自身的可见历史。

**`input_ids` 只包含本步待计算的位置。** 下一块若计算 `[64,128)`，输入只需要 `t64..t127`，而位置 0..63 的历史由缓存提供。

多个请求可以拼进同一条输入数组。若同时有请求 B 做一个 Decode Token，原始位置为 900，就会变成：

```text
input_ids       = [A 的 64 个 Token | B 的 1 个 Token]
positions       = [0..63           | 900]
query_start_loc = [0, 64, 65]
seq_lens        = [64, 901]
```

请求边界和块表让注意力知道哪些数据属于 A、哪些属于 B，使各请求分别在自己的上下文内计算。Prefill 与 Decode 也因此可以进入同一个批次：前者处理已知输入，后者处理刚生成但尚未经过模型的 Token。

例如某次有 3 个真实 Decode 输入，匹配到的图尺寸为 4，Runner 可以补一个位置。补齐位置仅服务于执行尺寸对齐，其缓存写入映射使用无效标记。请求的历史分配、有效输出与进度均按真实输入数量计算。

### 2. 读历史需要块表，写新记录需要写入映射

模型前向会产生本步的新记录，也会读取此前的历史。因此 `prepare_attn()` 会准备两类地址信息：

- **`block_tables`（按组组织的块表）**告诉注意力：A 的各段历史放在哪些物理块里。`block_tables[g]` 是第 `g` 组的本批请求块表。
- **`slot_mappings`（按组组织的写入映射）**告诉插入缓存的算子：本步某个位置对应哪个物理块及块内位置。`slot_mappings[g]` 是第 `g` 组的映射；放入单组元数据时，字段名为 `slot_mapping`。

先看逐 Token 保存的 SWA。A 的 G0 块跨度为 32，块表为 `[1,2]`，则：

```text
原始位置 0  -> 逻辑块 0 -> 物理块 1，块内位置 0
原始位置 31 -> 逻辑块 0 -> 物理块 1，块内位置 31
原始位置 32 -> 逻辑块 1 -> 物理块 2，块内位置 0
原始位置 63 -> 逻辑块 1 -> 物理块 2，块内位置 31
```

在本文无上下文分片的条件下，原始位置 $p$、逻辑块跨度 $B$ 对应：

$$
j=\lfloor p/B\rfloor,\qquad o=p\bmod B,\qquad b=\mathrm{table}[j].
$$

按组生成的写入索引可表示为 $s=bB+o$。它编码了“哪个物理块、哪个原始位置”，具体字节地址还要结合缓存页面与存储布局确定。第 2 层 SWA 与第 4 层 SWA 使用同一张 G0 块表，但访问各自的缓存页面，各层的数据分别存放。

### 3. 压缩缓存还要把原始位置换成记录位置

再沿 A 向后走。等它执行到包含位置 300 的区间，假设 G2 块表已经增长为 `[5,9]`，第 2 层主 latent 的定位过程是：

为便于手算，下面的 `p`、`j`、`b`、`o`、`r` 是本文辅助记号；`block_tables` 是 Runner 的实际变量。假设 A 在本批排第 0 个请求：

```text
block_tables[2][0, :2] = [5, 9]  # G2 中 A 的两个有效块号
p = 300                         # 原始 Token 位置
j = p // 256 = 1                # 逻辑块编号
b = block_tables[2][0, j] = 9    # 物理块号
o = p % 256 = 44                # 原始块内位置
r = o // 2 = 22                 # ratio-2 压缩记录偏移
```

目标是物理块 9 中，第 2 层主 latent 页面的第 22 条记录。

位置 300 属于这条压缩记录；压缩器按分组规则完成整组计算后，再将记录写出。

第 20 层也使用 G2 块表，但压缩比为 1，所以访问自己的页面、记录偏移 44。第 2 层 SWA 则使用 G0，逻辑块编号为 `300 // 32 = 9`，块内位置为 12。

因此完整地址来自三个来源：**请求块表决定物理块，具体缓存对象决定页面和存储布局，模型的压缩规则决定记录偏移。** G3 的工作状态则按循环空间自身的规则定位。

### 4. 把地址和边界交给注意力

源码把块表、序列边界、写入映射及后端需要的其他执行信息组织为 **attention metadata（注意力元数据）**。它是本次注意力调用的说明书。先看 `prepare_attn(input_batch)` 的输入与返回值；下面展示 A 首步的张量内容，块表只列出已分配部分，写入映射只列出 64 个真实输入位置：

```text
input_batch.query_start_loc = [0, 64]  # A 使用 input_ids[0:64]
input_batch.seq_lens = [64]            # A 本步结束时的序列长度

block_tables[0][0, :2] = [1, 2]  # G0：本批第 0 个请求 A 的 SWA 块号
block_tables[1][0, :2] = [3, 4]  # G1：A 的另一组 SWA 块号
block_tables[2][0, :1] = [5]     # G2：A 的主 latent 与索引 K 块号
block_tables[3][0, :1] = [6]     # G3：A 的压缩器工作状态块号

slot_mappings[0, :64] = [32, ..., 95]     # G0：块 1、2，每块 32 个位置
slot_mappings[1, :64] = [96, ..., 159]    # G1：块 3、4，每块 32 个位置
slot_mappings[2, :64] = [1280, ..., 1343] # G2：块 5，跨度 256，仍按原始位置编码
```

`block_tables` 是按缓存组排列的二维张量元组，每个张量按“本批请求、逻辑块”索引；`slot_mappings` 是按“缓存组、本批 Token”索引的二维张量。G3 的工作状态使用循环空间自身的寻址规则，此处只展示它的块表。

随后，`gpu/attn_utils.py` 的 `build_attn_metadata()` 遍历各缓存组，将相应数据放入 `CommonAttentionMetadata`。下面保留源码字段和赋值关系，省略其他构造参数：

```python
block_table = block_tables[i]  # 当前缓存组的本批请求块表
slot_mapping = slot_mappings[i]
common_attn_metadata = CommonAttentionMetadata(
    query_start_loc=query_start_loc_gpu, # 来自 input_batch.query_start_loc
    seq_lens=seq_lens,                   # 来自 input_batch.seq_lens
    block_table_tensor=block_table,
    slot_mapping=slot_mapping,
    positions=positions,                 # 来自 input_batch.positions
)
```

后端构建器再将通用元数据转换成自己的类型。例如，SWA 后端生成 `DeepseekSparseSWAMetadata`，其中 `query_start_loc`、`seq_lens`、`slot_mapping` 沿用相应名字，块表字段名为 `block_table`。Runner 最终得到 `attn_metadata[layer_name]`，即缓存对象名字到本次后端元数据的映射。

Flash 的 `model_state.prepare_attn()` 负责组织上述构建过程，并补充模型需要的约束；`build_slot_mappings_by_layer()` 另外生成 `slot_mappings_by_layer[layer_name]`，将每组写入映射关联到具体缓存对象。执行期间通过 `forward_context` 提供元数据和写入映射，注意力对象可以按自己的名字取得它们。

这也连接了上一篇的前缀重放：若命中到 8192，却要重算 `[8064,8192)` 来恢复私有 SWA 与工作状态，这些位置仍会成为模型输入；但 Flash 的相关准备逻辑会禁止重复写入已共享的 G2 历史，并限制 SWA 的可读范围。**重放时重新计算输入，同时保护已共享的历史缓存。**

### 5. 补齐模型专属输入，准备进入前向

模型还可能需要 `input_ids`、`positions` 之外的输入。Runner 加载模型后通过 `init_model_state()` 选择专门的准备对象；Flash 的普通路径返回 `DeepseekV41ModelState`。

例如 A 的下一块从位置 64 开始，Engram 可能需要块起点前的几个 Token 来识别跨边界组合。`model_state.prepare_inputs()` 会准备相应的 `lookback_token_ids`。这些历史 ID 用于补齐 Engram 分支跨块边界所需的信息。`model_state.prepare_attn()` 则处理前面提到的窗口和前缀重放约束。

因此换一个模型，可能同时改变三处：**Runner 要补什么输入、具体模型 `forward()` 怎样连接各层、各层调用什么计算内核。**

## 五、进入 Flash：这些数组怎样变成一层层计算？

### 1. 按已选模式进入模型计算

此时执行方式与尺寸已经选定，输入、缓存地址和注意力元数据也已准备就绪。Runner 读取第三节得到的 `batch_desc.cg_mode`，进入执行分支。省略上下文设置、微批次和缓存传输等代码后，关系如下：

```python
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
    model_output = self.cudagraph_manager.run_pw_graph(self.model, model_inputs)
else:
    model_output = self.model(**model_inputs)
```

| 模式 | 怎样执行模型计算 |
| --- | --- |
| `NONE` | 当前步调用模型 `forward()`，其他编译优化仍按配置生效 |
| `PIECEWISE` | 通过模型的编译路径或 breakable graph 包装器执行，兼容部分使用分段图回放，动态边界保留相应调用 |
| `FULL` | 回放启动时捕获的整段前向；本步输入已写入图使用的缓冲区 |

**FlashMLA 决定注意力怎么计算，CUDA Graph 决定兼容的计算怎么被启动。** 图回放减少的是重复启动算子的开销。CPU 仍需要组织请求、填写输入、准备元数据和处理结果。

### 2. 从执行分支追到 Flash 的 `forward()`

前四节完成了启动、请求登记、执行方式选择和输入准备；本节继续展开 **Flash 前向内部算什么**。三种模式都执行相应的 Flash 模型计算，区别在于当前步如何进入和复用这段计算：

- `NONE`：从 `self.model(**model_inputs)` 进入，最容易直接追踪下面的 Python 调用链。
- `PIECEWISE`：从 `run_pw_graph()` 进入模型编译路径或包装器，执行中复用捕获好的计算片段。
- `FULL`：由 `run_fullgraph()` 回放捕获时记录的模型计算；当前步直接执行图中的 GPU 操作。下面的 `forward()` 链用于理解这段计算的来源与结构。

下文用 `NONE` 路径展示函数关系。模型输入包含本步 Token ID、位置等数据；Python/PyTorch 的 `对象(...)` 会进入该对象的 `forward()`。对于本文 Flash，普通文本主线是：

```text
DeepseekV41LLMForCausalLM.forward()
  -> DeepseekV4Model.forward()
     -> embed_input_ids()：把 Token ID 转为向量
     -> _run_layers()：依次调用 self.layers[idx](...)
        -> DeepseekV4DecoderLayer.forward()
           -> self.attn(...)：注意力
           -> self.ffn(...)：前馈 / MoE
     -> 合并残差表示，最终归一化
  -> 返回隐藏状态
```

这条链回答了“不同模型结构怎样进入执行”：加载阶段就选好了模型类；**层的排列、注意力和前馈怎么连接，由这个模型的 `forward()` 决定，Scheduler 则负责选择本步请求和计算量。**

对 A，嵌入层先把 64 个整数转换成 64 个位置的向量表示；各层再结合当前位置与历史不断更新它们。最后返回的隐藏状态是这些位置经过主干后的表示；随后通过词表投影和采样得到输出 Token ID。

Flash 的层间状态比最简单的 Transformer 稍复杂：mHC 在本配置中维护 4 路残差表示，注意力和前馈前后需要做混合；指定层还有 Engram 分支，从相邻 Token 的组合取得额外嵌入信息。层间变量因此包含多路表示及相应状态，整体仍沿着“输入位置 → 各层计算 → 最终隐藏状态”的主线运行。

### 3. 第 2 层的注意力究竟读写了什么？

追到第 2 层，`DeepseekV4DecoderLayer.forward()` 准备好归一化后的输入，调用 `self.attn(positions, x, None)`，进入 `DeepseekV4Attention.forward()`。

先做输入投影和归一化，形成注意力 Query 及生成缓存所需的向量、分数。随后可以按下面的依赖理解：

```mermaid
flowchart TD
    X["第 2 层的本步输入向量<br/>A 的位置 0..63"] --> Q["准备 Query<br/>写入本层 SWA 的 64 条记录"]
    X --> C["压缩器处理相邻 Token<br/>更新循环工作状态，产生 32 条 latent"]
    C --> L["把 32 条主记录<br/>写入 G2 块 5 的本层页面"]
    C --> K["生成并写入 32 条索引 K<br/>供历史筛选使用"]
    X --> IQ["准备检索用 Query"]
    K --> I["索引器选择历史候选<br/>结果是历史位置"]
    IQ --> I
    Q --> A["注意力读取局部窗口和候选主记录<br/>遵守因果及窗口边界"]
    L --> A
    I --> A
    A --> O["输出投影<br/>返回本层注意力结果"]
```

用已经认识的地址解释这张图：

1. **局部记录**写进第 2 层 SWA，属于 G0，所以 A 的前 32 个位置用物理块 1，后 32 个位置用物理块 2。
2. **压缩过程**使用 G3 物理块 6 中第 2 层的工作空间；完成的 32 条主 latent 写入 G2 物理块 5 中本层的主缓存页面。
3. **索引 K**也放在 G2 物理块 5，但使用自己的页面，与主 latent 分别存放。
4. **注意力读取**时，先确定要读的历史位置，再利用块表找到物理存储。A 的首步历史还短，索引器可以走直接构造候选的路径。

索引器解决“哪些历史相关”，Scheduler 解决“历史可以存在哪些块”。检索选中的压缩位置需要经块表映射到物理存储。

源码中，投影入口为 `_run_parallel_input_projections()`、`_split_qkv_and_norm()`；常规准备路径为 `_prepare_and_attn()`；压缩结果由 `compressor.insert_cache()` 写入主缓存，`indexer.forward()` 准备检索数据，随后 `_sparse_indexer_and_attn()` 调用 `indexer_op(...)` 与 `forward_mqa(...)`，最后 `_o_proj()` 返回输出。

这些函数有可重叠的部分，但读取有依赖：**注意力需要的新缓存必须先就绪，压缩结果是注意力读取的前置依赖之一。** 即使本批记录已写入，注意力读取仍须遵守因果和压缩可见性规则。

### 4. 注意力之后还要做前馈，再进入下一层

第 2 层拿到注意力结果，结合残差与归一化，再调用 `self.ffn(...)`。Flash 使用 MoE：路由器为输入选择部分专家，结合相关专家分支得到前馈结果。它改变的是这层如何计算；A 的原始位置和调度工作量保持一致。

结果继续交给后续层；相应消费者层可以读取源层留下的长历史，各层仍维护自己的局部窗口。主干末端合并多路残差表示并归一化，才得到返回 Runner 的隐藏状态。

以上是理解普通主线的逻辑展开。实际实现还可使用后段层重放包装、延迟融合等优化，具体调用路径随执行模式和优化配置变化。多卡时还会有张量或专家通信；若启用流水线并行，非首级接收中间表示，最终级才负责输出采样。

## 六、隐藏状态怎样成为输出，A 何时开始生成？

### 1. 从隐藏状态算出词表分数，再选出一个 Token

V2 的 `execute_model()` 保存 `ExecuteModelState`，其中包含本步隐藏状态和采样要用的批次信息。随后，执行驱动另行调用 Worker/Runner 的 `sample_tokens()`，由 `GPUModelRunner.sample()` 接续处理前向结果。普通无投机路径可以拆成下面五步。

#### 第一步：取出用于预测下一个 Token 的那一行隐藏状态

先沿 A 走到最后一个 Prompt Chunk：本步输入 `t448..t511`，共 64 个 Token。主干返回的 `hidden_states` 为每个输入位置保存一个最终向量。设隐藏维度为 $d$，只看真实输入部分，其形状为 `[64, d]`。

因果模型中，位置 511 的最终向量已经结合了此前可见的上下文，用它预测紧随其后的 `y0`。它在本步数组中位于第 63 行，所以 Runner 通过 `input_batch.logits_indices` 选出这一行：

```text
input_batch.positions = [448, 449, ..., 511]
input_batch.logits_indices = [63]
hidden_states.shape = [64, d]
sample_hidden_states.shape = [1, d]
```

这里的 `d` 是本文用于说明张量形状的隐藏维度。核心源码关系为：

```python
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model.compute_logits(sample_hidden_states)
```

若同批还有 B 的一个 Decode 输入，且紧接在 A 的 64 个输入后面，那么 `logits_indices=[63,64]`，一次选出 A、B 各自的预测向量。**普通无投机采样中，每个请求用自己的尾位置预测一个下一个 Token。** Prompt logprobs 和投机验证的额外计算按各自路径处理。

#### 第二步：LM Head 为词表里的每个 Token 算一个分数

Flash 的 `compute_logits()` 调用 `self.logits_processor(self.lm_head, hidden_states)`。其中 **LM Head 是已加载权重中的词表投影层**：输入一个长度为 $d$ 的向量，输出长度为 $V$ 的分数数组，$V$ 为词表大小。

可以用下面的矩阵乘法理解这一层。$H$ 表示选出的隐藏状态，$W$ 表示 LM Head 的权重；这是本文解释计算的数学记号，具体量化和并行实现由投影层处理：

$$
L=HW^{\mathsf T},\qquad H\in\mathbb{R}^{1\times d},\quad W\in\mathbb{R}^{V\times d},\quad L\in\mathbb{R}^{1\times V}.
$$

$L$ 对应 `logits`。其中 `logits[0, j]` 是词表 ID 为 `j` 的 Token 作为 A 下一个 Token 的分数；每一列对应一个候选 Token。张量并行时，词表投影可分布在多个 rank，普通路径会汇集相应分数，供后续采样使用。

为便于手算，下面假设一个**仅有 4 个 Token 的教学词表**。这些 ID 和分数只演示采样，均为假设值：

| 词表 Token ID | `logits[0, j]` | 在温度为 1、保留全部候选时的概率，约值 |
| --- | --- | --- |
| 0 | -0.511 | 0.60 |
| 1 | -1.386 | 0.25 |
| 2 | -2.303 | 0.10 |
| 3 | -2.996 | 0.05 |

logits 可以为负数。将它们解释为概率时，使用 softmax：设温度为 $T>0$，第 $j$ 个候选的概率为

$$
p_j=\frac{\exp(L_j/T)}{\sum_{k=0}^{V-1}\exp(L_k/T)}.
$$

这里 $L_j$ 是这一行中第 $j$ 个分数，$p_j$ 是对应概率。分数越高，候选得到的概率越大；所有概率之和为 1。

#### 第三步：按 A 的采样参数调整分数和候选集合

Runner 将 `logits` 与 `input_batch` 交给 GPU 上的 `Sampler`。后者利用批次到请求状态的映射，取回 A 的 `sampling_params`；同批 B 可以使用另一套参数。

普通路径先在需要时应用分数处理规则，再处理温度和候选过滤：

- **约束和惩罚**：例如结构化输出把语法不允许的候选分数设为负无穷；重复惩罚等规则根据请求的 Token 数据调整分数。具体规则以该请求启用的配置为准。语法掩码由 Runner 在进入 sampler 前应用。
- **温度 `temperature`**：随机采样时，将分数除以 $T$。$0<T<1$ 会扩大候选间的相对差距，使分布更集中；$T>1$ 使分布更平缓。`temperature=0` 走贪心选择，直接取处理后分数最大的 Token。
- **`top_k`**：只保留分数最高的 K 个候选。例如上表设置 `top_k=2`，留下 ID 0、1，其余候选被屏蔽；保留候选的相对分数继续决定抽样概率，归一化后约为 `0.706`、`0.294`。
- **`top_p`**：按概率从高到低，保留累计概率达到阈值的高概率候选集合。例如上表单独设置 `top_p=0.8`，ID 0 的概率为 0.60，加上 ID 1 后为 0.85，因此保留这两个候选。若同时启用 Top-K 和 Top-P，Top-P 在 Top-K 过滤后的分布上继续筛选。

这些步骤得到用于选择的 `processed_logits`。它仍然按词表列组织，被屏蔽的列为负无穷；启用的其他采样规则也会在相应处理阶段生效。

#### 第四步：从剩余候选中选出一个 Token ID

**贪心选择**每次取最大分数。在上表中结果是 ID 0。**随机采样**按处理后分数所代表的概率抽取：若只留下 ID 0、1，那么两者都有机会被选中，概率约为 70.6% 和 29.4%。

数学上可以把随机采样理解为“算出 softmax 概率，再按概率抽取”。本文版本的通用 GPU 实现还采用等价的 **Gumbel-max** 方法，直接在分数上完成抽样：给每个有效候选加一个随机 Gumbel 噪声，再取最大值。因此追踪源码时，会看到 `gumbel_sample()` 和 `argmax`；这里的 `argmax` 作用于**加过随机噪声的分数**。

例如沿用过滤后的两个分数 `[-0.511,-1.386]`，假设某次噪声分别为 `[0.1,1.2]`，相加后是 `[-0.411,-0.186]`，这次就选中 ID 1。多次独立抽取时，选择频率对应上述概率分布；请求种子、当前位置和候选 ID 参与源码中的伪随机数生成。

`Sampler.sample()` 的通用路径经 `_sample_random()` 调用 `apply_top_k_top_p()` 和 `gumbel_sample()`；满足条件时也可使用融合采样内核，把候选过滤和抽取合在一起。**softmax 描述这里的概率含义，实际内核可以直接用等价算法完成选择。**

#### 第五步：将选中的 ID 与有效采样数一起交回 Runner

假设本次为 A 选中 ID 1。`SamplerOutput.sampled_token_ids` 将选出的 ID 按请求排列，普通无投机路径形状为 `[num_reqs,1]`；`num_sampled` 另外记录各请求本步有效接纳多少个 Token。

对已经完成 Prompt 的 A，这个 ID 就成为 `y0`，后续保存到请求状态并返回调度侧。返回值是 Token ID，文本解码由后续输出处理完成。对 A 首个 Chunk，采样流程也可以算出候选 ID，但 `num_sampled=0`，本步仅接纳新建立的缓存上下文；下一小节继续解释这个边界。

### 2. 完成 Prompt 后，开始接纳生成结果

A 的首块只处理到位置 63，后面还有已知的 Prompt Token `t64..t511`。A 需要先处理完这些已知输入，再开始生成正式回答。

本文普通无投机路径会统一为本批请求选择尾位置、计算 logits 并调用 sampler，再将未完成 Prefill 请求的**有效采样数设为 0**。因此，对尚未处理完 Prompt 的 A，这次候选 logits 和抽出的 ID 对继续处理 Prompt 没有实际用途，属于该统一执行路径中的额外计算。

具体到首块，位置 63 的 logits 描述“给定 `t0..t63` 后，下一个 Token 的预测分布”。但 A 的下一个输入已经由 Prompt 指定为 `t64`，下一步直接取已知的 `t64..t127`；本次抽出的候选不会替换 `t64`，也不会作为生成结果追加到 A 的 Token 历史。首块真正要留下的是各层为这些输入建立的缓存上下文。

这样组织可以让未完成 Prefill、刚完成 Prefill 和 Decode 请求进入同一套批量词表投影与采样流程，再通过有效数量控制结果接纳。这是对当前代码组织的理解；从算法需要看，未完成 Prefill 的这次生成候选可以省略，本文版本的普通路径仍统一执行它。

另外，若请求启用 **Prompt logprobs**，系统会计算已知 Prompt Token 在其前文条件下的对数概率，例如 `t64` 在 `t0..t63` 条件下的分数。这类分数用于返回输入概率信息，由 `prompt_logprobs_worker` 另行组织计算；应与这里统一采样后不接纳的生成候选区分。A 的正式生成结果从 Prompt 完成后开始接纳。

把 A 的几步连起来，就能区分输入、缓存和输出：

| 这一步 | 模型输入 | 执行后留下的历史 | 有效输出 |
| --- | --- | --- | --- |
| 首个 Chunk | `t0..t63`，位置 0..63 | 到序列边界 64 的各类缓存 | 无，Prompt 未完成 |
| 中间 Chunk | 后续已知 Prompt Token | 上下文继续向前建立 | 无，直到 Prompt 完成 |
| 最后一个 Prompt Chunk | 假设仍按 64 分块，则为 `t448..t511` | Prompt 的 512 个位置已处理 | 第一个生成 Token，记为 `y0` |
| 第一次 Decode | `y0`，位置 512 | 为位置 512 建立相应缓存 | 第二个生成 Token `y1` |

**采样得到 `y0` 的 ID，下一次前向再为它建立各层缓存。** 将它作为位置 512 的输入送进模型后，就会形成该位置的历史。

这正好接上上一篇的块增长：执行 512→513 前，Scheduler 为 G2 增加第三个逻辑块所需的空间；SWA 更新窗口对应的块映射；G3 继续复用请求私有循环空间。Runner 按这些更新后的块号执行读写。

### 3. 保存下一步要用的 ID，同时把有效结果交回 Scheduler

`sample_tokens()` 创建 `AsyncOutput`，启动生成结果等数据向 CPU 的异步复制；`postprocess_sampled()` 更新 GPU 上的请求状态，包括有效输出数量、Token 历史和 `last_sampled_tokens`。

因此，下一步 Decode 可以直接从 GPU 保存的最近采样 ID 取得输入。请求选择、块表更新等控制准备仍由 CPU 组织。

消费方通过 `AsyncOutput.get_output()` 等待所需依赖，得到 `ModelRunnerOutput`。其 `req_ids` 保存本批请求 ID，`req_id_to_index` 将请求 ID 映射到输出行，`sampled_token_ids` 保存各请求本步的有效输出 Token，`logprobs` 等字段按配置携带辅助数据。A 首步对应的内容为：

```text
req_ids = ["A"]
req_id_to_index = {"A": 0}
sampled_token_ids = [[]]  # A 的 Prompt 仍在处理，有效输出数为 0
```

隐藏状态和词表 logits 通常保留在 GPU 侧完成处理。

Scheduler 的 `update_from_output()` 接纳这些有效 Token，检查停止条件，并决定后续调度或回收。A 首块完成的工作，是为前 64 个位置建立后续计算需要的上下文。

## 七、理解之后，再按调用关系查源码

下面的源码导航可供按需查阅。它将“谁调用谁”与前面的数据过程对应起来；省略零 Token、流水线中间结果和其他可选分支。

```text
GPUWorker.init_device()
  -> init_worker_distributed_environment()
GPUModelRunner.load_model()
  -> model_loader.load_model()：构造具体模型并加载权重
  -> init_model_state()：选择模型专属准备对象
GPUModelRunner.get_kv_cache_spec()
  -> attn_utils.get_kv_cache_spec()
     -> 各缓存对象.get_kv_cache_spec()
规划完成后：GPUModelRunner.initialize_kv_cache(KVCacheConfig)
  -> init_kv_cache() -> allocate / map / bind
  -> resolve_cudagraph_mode_and_sizes()
  -> ModelCudaGraphManager(...) -> _init_candidates()
GPUWorker.compile_or_warm_up_model()
  -> 编译、预热
  -> GPUModelRunner.capture_model()
     -> cudagraph_manager.capture()：模拟输入、预热、捕获图

GPUWorker.execute_model(SchedulerOutput)
  -> GPUModelRunner.execute_model()
     -> update_pp_decode_requests()
     -> finish_requests() / free_states()
     -> add_requests() / update_requests()
     -> block_tables.apply_staged_writes()
     -> gather_batch_req_state()
     -> dispatch_cg_and_sync_dp()
     -> prepare_inputs()
     -> prepare_attn() / build_slot_mappings_by_layer()
     -> model_state.prepare_attn() / prepare_inputs()
     -> run_fullgraph() / run_pw_graph() / self.model(...)
     -> 保存 ExecuteModelState

执行驱动另行调用 GPUWorker.sample_tokens()
  -> GPUModelRunner.sample_tokens()
     -> sample()：按 logits_indices 选行，调用 model.compute_logits()
        -> logits_processor(lm_head, ...)：词表投影
        -> sampler(...) -> Sampler.sample()
           -> apply_sampling_params()：惩罚、温度等分数处理
           -> _sample_random()：Top-K/Top-P 与抽样
              -> 通用路径：apply_top_k_top_p() -> gumbel_sample()
     -> 创建 AsyncOutput，启动回传
     -> postprocess_sampled()
消费方取得 AsyncOutput.get_output()
  -> ModelRunnerOutput
Scheduler.update_from_output() 接纳结果
```

| 想进一步理解的问题 | 源码位置 |
| --- | --- |
| Worker 如何选设备、选 Runner、衔接调用？ | `vllm/v1/worker/gpu_worker.py` |
| 一步执行和采样怎样组织？ | `vllm/v1/worker/gpu/model_runner.py` |
| 配置如何变成模型类和权重？ | `vllm/model_executor/model_loader/utils.py`、`base_loader.py` |
| 请求与输入数组如何保存？ | `vllm/v1/worker/gpu/states.py`、`input_batch.py` |
| 缓存规格、分配、块表与绑定在哪里？ | `vllm/v1/kv_cache_interface.py`；`gpu/attn_utils.py`、`gpu/block_table.py`、`vllm/v1/worker/utils.py` |
| 执行图怎样选择和回放？ | `vllm/v1/worker/gpu/dp_utils.py`、`cudagraph_utils.py` |
| Flash 的主干和单层如何连接？ | `vllm/models/deepseek_v41/nvidia/model.py` |
| Flash 如何准备额外输入和重放约束？ | `vllm/models/deepseek_v41/nvidia/model_state.py` |
| 压缩、缓存插入、索引和注意力如何衔接？ | `vllm/models/deepseek_v41/attention.py`、`compressor.py` |
| SWA 规格与注意力后端如何实现？ | `vllm/v1/attention/backends/mla/sparse_swa.py` |
| 词表投影与采样的中间计算在哪里？ | `vllm/model_executor/layers/logits_processor.py`；`gpu/sample/sampler.py`、`states.py`、`gumbel.py` |
| 采样输出与异步返回怎么组织？ | `vllm/v1/worker/gpu/sample/output.py`、`gpu/async_utils.py` |

最后回看 A 的首步，可以用六句话把两篇文章连成闭环：

1. **启动时先有模型和存储**：模型对象与权重已加载，具体缓存对象已取得实际张量，可用执行图也已准备；各请求的块归属由 Scheduler 在运行时分配。
2. **Scheduler 给出本步计划**：A 计算前 64 个 Token，取得 G0–G3 的六个物理块。
3. **Runner 先选执行方式和尺寸，再准备数据与地址**：从 512 个已知 Token 中取前 64 个，填入位置、请求边界、块表和写入映射。
4. **模型执行自己的结构**：每层计算注意力和前馈，按自身规则读写 SWA、压缩历史、索引和工作状态。
5. **采样只接纳合法的生成结果**：A 首步建立的上下文留在 GPU 上，正式输出从 Prompt 完成后开始接纳。
6. **下一步接着已有状态往前走**：直到完整 Prompt 处理完，产生 `y0`；再把 `y0` 作为下一步输入，建立它自己的历史并预测 `y1`。

Worker/Runner 的作用，就是把“请求 A 获准向前计算 64 个位置”落实成这一次有正确输入、正确历史地址、正确结果边界的模型调用。
