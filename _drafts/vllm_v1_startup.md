---
layout: post
title: "vLLM V1 架构与实现：服务启动与引擎初始化"
tags: llm vllm architecture distributed-systems
date: 2026-11-04
update: 2026-11-06
featured: false
---

* TOC
{:toc}

## 启动流程概览

[请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})先建立组件职责和数据交接的总览。本文沿时间线向前一步：**vLLM 如何把启动参数、模型权重和 GPU 资源组织成一个可以执行请求的推理引擎？**

源码基线为 vLLM 提交 `0c81a0371f586cc50a0daad6d216fbac21cf1a2d`。下文以单个 Python API Server、启用 EngineCore 多进程通信的常见 GPU 服务路径为主，路径均相对于该仓库。执行侧统一采用 `vllm/v1/worker/gpu/model_runner.py` 中的 V2 `GPUModelRunner`；V1 引擎架构与 V2 Runner 分属不同层次的版本称谓。数据并行、多 API Server、Ray 和弹性扩容会增加进程协调或改变初始化分支；这里聚焦普通启动的依赖关系。

启动过程建立两类基础：一类是 Frontend、EngineCore 与 Worker 之间的通信和控制关系；另一类是模型、设备缓存与执行图等推理资源。两者准备完成后，请求才能沿运行期流水线推进。

## 初始化阶段与资源依赖

Frontend 通过 `AsyncLLM` 使用引擎，EngineCore 通过 Executor 管理 Workers，Worker 内的 ModelRunner 负责模型执行。这是职责划分；具体进程布局由 Executor 决定。单 GPU 的 `UniProcExecutor` 可以让 Worker 与 EngineCore 同进程，多 GPU 的 `MultiprocExecutor` 则创建独立 Worker 进程。

下面的时序图按职责划分参与者，展示普通启动主线：

```mermaid
sequenceDiagram
    autonumber
    participant API as API Server / AsyncLLM
    participant Client as EngineCoreClient
    participant Core as EngineCoreProc
    participant Exec as Executor
    participant Worker as Worker / ModelRunner
    API->>API: 读取 config.json，合成 VllmConfig
    API->>Client: 创建引擎客户端
    Client->>Core: 启动进程，完成初始握手
    Note over Client,Core: EngineHandshakeMetadata：通信地址与并行信息
    Core->>Exec: 创建 Executor
    Exec->>Worker: 初始化设备与通信，加载模型
    Worker-->>Exec: 模型结构与权重就绪
    Core->>Exec: 收集 KVCacheSpec 与支持的布局
    Exec->>Worker: 查询各层缓存需求
    Core->>Core: 确定布局与全局缓存分组
    Core->>Exec: 测算可用 KV 显存
    Exec->>Worker: profile_run() 等
    Core->>Core: 生成 KVCacheConfig
    Core->>Exec: initialize_from_config()
    Exec->>Worker: 分配并绑定设备缓存
    Core->>Exec: compile_or_warm_up_model()
    Exec->>Worker: 按配置编译、预热与捕获执行图
    Core->>Core: 创建 Scheduler 与缓存管理器
    Core-->>Client: READY
    Client-->>API: 引擎客户端可用
    API->>API: 完成 Serving 状态初始化，启动 HTTP 服务
```

其中最重要的依赖是：**模型加载提供层级缓存需求，缓存规划将需求落实为设备资源，Scheduler 再依据这些资源建立运行期管理状态。** 编译和预热也会在 profiling 等路径中提前发生；图中的 `compile_or_warm_up_model()` 表示正式缓存初始化后的执行准备入口。

## 阶段一：引擎配置生成

### 模型配置读取

`vllm serve` 的命令入口位于 `vllm/entrypoints/cli/serve.py`。在本文的单 API Server 路径中，控制流进入 `vllm/entrypoints/launchers/api_server/entry.py`，由 `build_async_engine_client()` 将参数转换为 `AsyncEngineArgs`，再调用 `create_engine_config()`。

**Hugging Face 模型的 `config.json` 就在这一阶段读取，早于 EngineCore 和 GPU Worker 的创建。** 具体调用链是：

```text
AsyncEngineArgs.create_engine_config()
  → create_model_config()
    → ModelConfig 初始化
      → transformers_utils.config.get_config()
        → HFConfigParser.parse()
          → PreTrainedConfig.get_config_dict()
          → 已注册配置类或 AutoConfig.from_pretrained()
```

`get_config()` 根据配置格式选择解析器。HF 路径从模型本地目录或 Hub 仓库解析配置，复用本地缓存；`revision` 指定模型版本，`hf_config_path` 可单独指定配置来源。配置解析器读取原始字典，再构造对应的 Transformers `PreTrainedConfig` 对象，供 vLLM 后续读取字段。自定义配置代码的加载受 `trust_remote_code` 等设置控制。

例如，一个用于说明数据流的 Llama 风格配置可以写成下面这样。它是省略了其他字段的示意片段：

```json
{
  "model_type": "llama",
  "architectures": ["LlamaForCausalLM"],
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "vocab_size": 128256,
  "max_position_embeddings": 8192,
  "torch_dtype": "bfloat16"
}
```

这些数据既用于构建网络，也影响启动资源的规划：

| 配置字段 | 后续用途 |
| --- | --- |
| `model_type` | 识别配置类型，参与选择配置解析与架构转换逻辑 |
| `architectures` | 供模型注册表解析具体模型实现类，如 `LlamaForCausalLM` |
| `hidden_size`、`intermediate_size`、`num_hidden_layers` | 决定网络宽度、FFN 中间维度与层数，影响参数形状及权重加载 |
| `num_attention_heads`、`num_key_value_heads`、可选 `head_dim` | 决定注意力头布局，并结合 TP 配置确定每个 rank 的本地头数与缓存需求 |
| `vocab_size` | 决定 Embedding 和输出投影的词表维度，也用于执行侧批次与采样准备 |
| `max_position_embeddings`、RoPE 相关配置 | 参与上下文长度推导和位置编码构建；最终服务长度还要经过参数与容量校验 |
| `torch_dtype` / `dtype`、`quantization_config` | 提供默认精度和量化信息，再结合启动选项确定实际加载与计算方式 |
| 可选 `sliding_window`、`layer_types` 等 | 描述局部注意力或混合层结构，影响模型层构建与缓存规格 |

字段名称随架构而异。多模态模型还可能将语言模型配置嵌在 `text_config` 中，因此 vLLM 会同时保留完整配置和提取出的文本配置。

### 模型配置解析与校验

`ModelConfig` 将读取结果保存为 `hf_config`，通过 `get_hf_text_config()` 得到 `hf_text_config`，再生成供 vLLM 使用的 `ModelArchitectureConfig`。后者统一保存 `hidden_size`、`total_num_hidden_layers`、`total_num_attention_heads`、`total_num_kv_heads`、`head_size` 等架构信息，让上层代码按一致的字段访问不同模型。

因此，Worker 后续拿到的是包含这些对象的 `ModelConfig`，实际模型实现仍可读取 `hf_config` 中的架构专属字段：

```text
ModelConfig
  ├─ hf_config: PreTrainedConfig          完整模型配置
  ├─ hf_text_config: PreTrainedConfig     语言模型配置，纯文本时通常与上者相同
  ├─ model_arch_config: ModelArchitectureConfig
  ├─ dtype: torch.dtype                  解析、校验后的模型精度
  └─ max_model_len: int                   当前配置允许的上下文长度
```

例如，前面的 32 个 Query heads 和 4096 隐藏维度，在该 Llama 实现未显式指定 `head_dim` 时得到 128 的头维度。若设置 TP=2，则每个 rank 有 16 个 Query heads、4 个 KV heads；本地注意力层之后据此声明自己的缓存规格。

`--dtype`、`--max-model-len` 和 `hf_overrides` 等选项参与配置合成与校验。`max_position_embeddings=8192` 提供长度推导依据；在其他约束允许时，`--max-model-len 4096` 可将服务长度限制为 4096。自动容量适配还可能在后续缓存规划阶段调整长度，并同步给 Workers。

### 引擎配置对象 `VllmConfig`

`create_engine_config()` 继续构造并关联各子配置，最终返回 `VllmConfig`。模型文件提供网络描述，启动参数和默认策略提供部署方式，两者在这里汇合：

| 子配置 | 代表数据 | 后续使用者 |
| --- | --- | --- |
| `ModelConfig` | `hf_config`、架构信息、`dtype`、`max_model_len` | 模型加载器、ModelRunner、Scheduler |
| `ParallelConfig` | TP/PP/DP 规模、执行后端 | Executor、通信初始化、模型分片 |
| `LoadConfig` | 权重格式、下载目录、加载器选项 | 模型加载器 |
| `CacheConfig` | `cache_dtype`、`block_size`、显存比例或显式缓存预算 | Worker 显存测算、缓存规划 |
| `SchedulerConfig` | `max_num_seqs`、`max_num_batched_tokens`、调度策略 | Scheduler 和执行侧缓冲区准备 |
| `DeviceConfig`、`CompilationConfig` | 设备类型、编译与 CUDA Graph 选项 | Worker 和 ModelRunner |

其中 `ModelConfig.dtype` 描述模型精度，`CacheConfig.cache_dtype` 描述 KV 存储精度；默认值可能关联，两者各有配置入口。`max_model_len` 描述单请求长度边界，`max_num_batched_tokens` 描述单步批次预算，也分别服务于不同约束。

这个阶段产出的是可传递给后端的配置对象。模型权重随后在 Worker 中加载，缓存块数则等待实际显存预算确定。该提交的 API 启动实现集中在 `vllm/entrypoints/launchers/`，旧的 `openai/api_server.py` 保留兼容导出。

## 阶段二：Frontend 与 EngineCore 连接

API 启动代码调用 `AsyncLLM.from_vllm_config()`。`AsyncLLM` 组织输入处理、输出处理与引擎客户端；在多进程模式下，客户端通过 IPC 与后端 `EngineCoreProc` 通信。

`vllm/v1/engine/core_client.py` 与 `vllm/v1/engine/utils.py` 负责进程启动和连接协调。`VllmConfig` 作为启动参数传入后端；初始握手再使用 `EngineHandshakeMetadata` 交换连接信息，包含两部分：

- `addresses: EngineZmqAddresses`：包含请求通道 `inputs`、输出通道 `outputs`，以及可选的 DP 协调与统计地址。
- `parallel_config`：需要在握手中更新的并行配置字段。

EngineCore 收到元数据后更新相应配置，并用这些地址建立通信通道。Frontend 持有 `AsyncMPClient`，后端持有对应 Socket 与队列；后续请求和输出经由这些端点传递。随后，EngineCore 在握手上下文内执行自身初始化。

**地址交换和引擎就绪是两个时间点。** `EngineCoreProc._perform_handshake()` 先完成启动握手，在上下文退出时发送 `READY`。因此，Frontend 可以等待后端完成模型、缓存和调度器准备，再继续完成服务初始化。多 Engine 场景还要协调相应实例的就绪状态。

## 阶段三：执行器创建与模型加载

`EngineCore.__init__()` 首先创建 `model_executor`。Executor 把引擎层的操作转换为 Worker 调用，并负责对应的执行拓扑。

以 `UniProcExecutor._init_executor()` 为例，主线依次是创建 Worker 包装器、初始化 Worker、初始化设备，再调用 `load_model()`。多进程 Executor 把这些职责分布到 Worker 进程中；EngineCore 使用的上层接口保持统一。

在 GPU Worker 中，设备初始化准备 GPU 上下文、分布式通信环境和 ModelRunner。模型加载器随后将第一阶段的配置变成真正的 `torch.nn.Module`：`initialize_model()` 通过 `get_model_architecture(model_config)` 解析模型类，再将 `VllmConfig` 传给模型构造函数。

以 Llama 实现为例，构造函数读取 `hf_config` 的词表大小、层数、头数等字段，创建 Embedding、Attention、MLP 和输出投影。TP/PP 配置进一步决定本地持有的参数分片和网络层范围。接着，加载器读取权重文件，调用模型的 `load_weights()` 写入参数，并执行必要的量化或算子格式后处理。

**这一阶段的结果是 ModelRunner 持有的模型实例及已加载参数。** 与之配套的 Attention 层还会注册到静态 forward context，供后续收集缓存规格。V2 Runner 还按并发数、批次容量和长度限制准备可复用的请求状态与输入缓冲区；缓存布局确定后，再完成块表和相关执行配置。各对象怎样协作，留到 [Worker 篇]({% link _drafts/vllm_v1_worker_model_runner.md %}#6-请求状态与输入缓冲区)结合运行期输入展开。

这一步还为缓存规划提供了信息来源：Attention 或状态层通过 `get_kv_cache_spec()` 声明各自需要保存的上下文状态。模型结构决定“需要哪些缓存”，设备显存预算则决定“这些缓存能容纳多少块”。后者在下一阶段确定。

## 阶段四：缓存规划与设备存储分配

模型加载完成后，`EngineCore._initialize_kv_caches()` 编排缓存初始化。它通过 Executor 向 Workers 收集 `KVCacheSpec`，确定所有相关后端支持的缓存布局，并调用 Core 中的规划函数生成全局缓存组。

收集结果是按 Worker 组织的 `list[dict[str, KVCacheSpec]]`：字典键为层名，值为该层的块大小、页面布局、精度和状态保留规则。前述 TP=2 的 Llama 示例，每个本地 Attention 层的规格会反映本地 4 个 KV heads；缓存 dtype 和后端布局再共同影响页面字节数。

分组先于显存测算：部分执行路径在 profiling 期间就需要最小缓存和已确定的布局。Worker 随后通过 `determine_available_memory()` 获取缓存预算；常见自动预算路径会运行模拟前向，测量非 KV 显存消耗，并按配置处理 CUDA Graph 的显存估算。

Core 将缓存组投影到各 Worker，结合其预算生成 `KVCacheConfig`，再统一块数。这个配置连接了三个层次：层级规格描述状态规则，缓存组组织兼容层，张量布局与 `num_blocks` 则描述实际存储。

这一阶段的主要规划结果是每个 Worker 的 `KVCacheConfig`：

| 字段 | 保存的结果 |
| --- | --- |
| `num_blocks` | 跨 Worker 统一的块池容量 |
| `kv_cache_groups` | 各组的层名、状态规格和角色等 |
| `kv_cache_tensors` | 底层缓冲区大小、层偏移、层步长与块步长 |
| `kv_cache_layout` | 已选定并由 Workers 共同采用的布局 |
| `hash_block_size`、`cache_hit_alignment_tokens` | 前缀哈希和命中边界的粒度 |

`CacheConfig` 保存预算和策略，`KVCacheConfig` 保存落实后的容量与布局。例如 `gpu_memory_utilization` 是预算输入，最终 `num_blocks` 是结合实测开销和布局计算出的结果。

最后，`model_executor.initialize_from_config()` 将各 Worker 的配置下发。Worker 分配缓存缓冲区，建立层级视图并绑定到执行侧。后续请求使用块号寻址这些已分配的存储。

缓存分组、跨 Worker 容量收敛，以及 CPU 块池与 GPU 张量的对应关系，详见[调度与 KV Cache 专题]({% link _drafts/vllm_v1_scheduler_kv_cache.md %}#二启动期缓存规划)。

## 阶段五：执行准备与调度器创建

在普通启动路径中，`_initialize_kv_caches()` 还会调用 `model_executor.compile_or_warm_up_model()`。Workers 根据配置和 ModelRunner 实现执行编译、预热与 CUDA Graph 捕获等准备工作。profiling 中也可能触发编译或图显存测量，因此这些工作围绕缓存规划分阶段进行。

`_initialize_kv_caches()` 返回后，EngineCore 解析调度与哈希所需的块粒度，创建 Scheduler。Scheduler 再创建 `KVCacheManager`，由 Coordinator 建立共享 `BlockPool` 和各缓存组的单类型管理器。

这时，GPU 侧已有模型和缓存存储，CPU 侧也有了管理缓存容量、请求块表和前缀索引的对象。其初始状态可以概括为：

```text
Scheduler
  ├─ 请求队列与请求状态：等待首批请求
  ├─ 每步预算与准入上限：来自 SchedulerConfig 等
  └─ KVCacheManager
      └─ KVCacheCoordinator
          ├─ BlockPool：块元数据、空闲队列、前缀索引
          └─ 各组管理器：请求块表 req_to_blocks
```

`BlockPool` 建立 `num_blocks` 个块的元数据，并保留一个 null block，其余块进入初始空闲队列。各组请求块表与前缀索引在新引擎启动时尚无请求缓存。收到请求后，`schedule()` 才会计算推进量，`allocate_slots()` 再借用块号并建立请求映射。

因此，启动结束时准备好的是“容量和管理规则”；请求持有哪些块，以及哪些块可以作为前缀复用，则随运行期不断变化。

## 阶段六：就绪通知与服务启动

EngineCoreProc 完成初始化和通信准备后，通过启动握手通道发送包含 `status="READY"` 的消息；DP 等模式还会附带配置校验或协调信息。引擎客户端完成连接，API Server 继续获取支持的任务、构建应用并初始化 Serving 状态，随后由 HTTP 服务处理请求。

启动代码可能较早创建并绑定监听 Socket；模型服务具备请求处理能力，还依赖后续引擎与应用初始化完成。排查启动状态时，可以沿着“进程建立 → 模型加载 → 缓存与执行准备 → Engine READY → HTTP 服务运行”定位进度。

运行期随后接手这些资源：Frontend 把请求提交给 EngineCore，Scheduler 生成执行计划，Executor 驱动 Worker 前向和采样，输出再回到 Frontend。完整链路可接着阅读[请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})；调度和块管理细节则见[调度专题]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})。

## 源码导航

| 阶段 | 关键文件 | 阅读入口 |
| --- | --- | --- |
| CLI 分流 | `vllm/entrypoints/cli/serve.py` | `ServeSubcommand.cmd()` |
| API 启动与引擎构建 | `vllm/entrypoints/launchers/api_server/entry.py` | `run_server_worker()`、`build_async_engine_client_from_engine_args()`、`build_and_serve()` |
| 配置生成 | `vllm/engine/arg_utils.py` | `create_engine_config()`、`create_model_config()` |
| HF 配置读取 | `vllm/transformers_utils/config.py` | `get_config()`、`HFConfigParser.parse()` |
| 模型配置与架构信息 | `vllm/config/model.py`、`vllm/config/model_arch.py` | `ModelConfig`、`ModelArchitectureConfig` |
| 配置组合 | `vllm/config/vllm.py` | `VllmConfig` |
| 模型实例与权重加载 | `vllm/model_executor/model_loader/utils.py`、`vllm/model_executor/model_loader/base_loader.py` | `initialize_model()`、`BaseModelLoader.load_model()` |
| 前端引擎包装 | `vllm/v1/engine/async_llm.py` | `AsyncLLM.from_vllm_config()` |
| 引擎进程与客户端 | `vllm/v1/engine/core_client.py`、`vllm/v1/engine/utils.py` | `AsyncMPClient`、`launch_core_engines()` |
| 后端初始化与握手 | `vllm/v1/engine/core.py` | `EngineCore.__init__()`、`_initialize_kv_caches()`、`EngineCoreProc._perform_handshake()` |
| 执行器 | `vllm/v1/executor/abstract.py`、`uniproc_executor.py`、`multiproc_executor.py` | `Executor`、`_init_executor()` |
| GPU 设备、模型与预算 | `vllm/v1/worker/gpu_worker.py` | `init_device()`、`load_model()`、`determine_available_memory()` |
| 缓存规划 | `vllm/v1/core/kv_cache_planning.py` | `get_global_kv_cache_groups()`、`get_kv_cache_configs()` |
| 调度器资源建立 | `vllm/v1/core/sched/scheduler.py` | `Scheduler.__init__()` |

第一次跟读启动代码，可以完成三项检查：

1. 在 `create_engine_config()` 的返回值中找到模型描述、执行并行方式和缓存预算各自存放的位置。
2. 沿 `_initialize_kv_caches()` 区分 Worker 上报的规格、规划后的 `KVCacheConfig`，以及最终分配的设备张量。
3. 找到 Scheduler 创建与 `READY` 发送的位置，确认它们依赖哪些资源已经就绪。

## 总结

vLLM 的启动过程沿着资源依赖逐步收敛：配置确定执行方式，Executor 建立 Workers 并加载模型，缓存规划把模型状态需求转换为设备存储，执行准备与 Scheduler 初始化再把这些资源连接到运行期循环。

读启动代码时，抓住两个交接点最有帮助：**模型加载向缓存规划提供实际层级需求，缓存初始化向调度器提供可管理的容量和布局。** 当引擎发出就绪信号后，请求处理便在这套已准备好的资源上持续进行。
