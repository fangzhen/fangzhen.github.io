---
layout: post
title: "vLLM V1 架构与实现：启动流程与模型抽象（以 DeepSeek-V4.1 Flash 为例）"
tags: llm vllm architecture deepseek distributed-systems
date: 2026-11-04
update: 2026-11-23
featured: false
---

* TOC
{:toc}

## 模型抽象的整体视角

给 `vllm serve` 一个模型目录，vLLM 在接收请求之前，需要跨越 Frontend、EngineCore 和 GPU Worker 三个进程角色，依次建立三层递进的模型表示：

1. **配置层（配置与查询视图）**：向引擎和调度侧提供统一的静态属性查询接口（词表大小、层数、最大长度、多模态能力、量化与后端策略），落地为 **`ModelConfig`（归属于 `VllmConfig`）**。
2. **执行层（可执行计算结构）**：在每个 GPU Worker 上定义每一层的实际前向计算、并行分片权重与层间拓扑连接，落地为 **`torch.nn.Module` 模块树、权重参数与模型协议**。
3. **状态层（推理状态契约）**：声明请求跨步推进时需要长期保存的历史状态及其粒度、格式与保留规则，落地为 **`dict[str, KVCacheSpec]` → `KVCacheConfig` → 绑定设备张量**。

这三层按依赖顺序依次物化，每一层都在前一层作出决策后获得构造所需的完整信息：

| 抽象层次 | 核心数据结构 | 构造位置与时机 | 面向的下游消费者 | 解决的核心问题 |
| --- | --- | --- | --- | --- |
| 配置层 | `ModelArchitectureConfig`、`ModelConfig`、`VllmConfig` | Frontend 启动期解析 CLI 与 checkpoint `config.json`，随后随进程参数传入后端 | Frontend（Renderer/Tokenizer）、EngineCore（规划/调度配置）、Worker（模型构造） | 统一引擎跨模型查询接口，同时保留原生架构字段与部署选项 |
| 执行层 | `torch.nn.Module` 模块树、参数张量、模型协议（Protocol/Mixin） | GPU Worker 初始化分布式环境后，由 `BaseModelLoader` 构造并装填权重 | V2 `GPUModelRunner` 的前向、多模态编码、投机解码与编译捕获路径 | 定义逐层算子、并行分片、跨层拓扑与运行期调用契约 |
| 状态层 | `dict[str, KVCacheSpec]` → `KVCacheConfig`（含 `KVCacheGroupSpec`、`KVCacheTensor`）→ 绑定张量 | 模块树建成后由 Worker 汇报规格，EngineCore 统一规划容量与布局，Worker 分配并绑定回模块 | EngineCore 的 `KVCacheManager` / `Scheduler` 与各层 Attention 后端 | 把异构模块的缓存需求转化为可统一调度与复用的块池和设备显存 |

这种三层拆分同时满足**进程隔离**与**关注点分离**的要求。Frontend 和 EngineCore 进程只持有可序列化的配置与规格对象，无需访问 GPU 显存与权重；GPU Worker 持有具体模块树与设备张量，负责执行并把实际创建的有状态模块自底向上汇报给 EngineCore。

```mermaid
flowchart TB
    subgraph FE["Frontend 进程（API Server / AsyncLLM）"]
        CLI["CLI 参数 + config.json"] --> MC["ModelConfig<br/>(hf_config + ModelArchitectureConfig)"]
        MC --> VC["VllmConfig<br/>(聚合 Parallel / Cache / Load / Speculative 等)"]
        VC --> REND["Tokenizer / Renderer / MM Processor"]
    end

    subgraph EC["EngineCore 进程（EngineCoreProc）"]
        VC2["接收 VllmConfig 副本"] --> EX["实例化 Executor"]
        PLAN["kv_cache_planning<br/>合并多 Rank 规格、分组、计算 num_blocks"] --> KVC["KVCacheConfig<br/>(KVCacheGroupSpec + KVCacheTensor)"]
        KVC --> SCH["初始化 Scheduler 与 KVCacheManager"]
    end

    subgraph WK["GPU Worker 进程（WorkerProc + V2 GPUModelRunner）"]
        VC3["接收 VllmConfig 副本"] --> DEV["init_device()<br/>设备映射与分布式通信组"]
        DEV --> LOAD["BaseModelLoader.load_model()<br/>ModelRegistry 解析类 → 实例化 → 加载权重"]
        LOAD --> TREE["nn.Module 模块树<br/>有状态层登记至 static_forward_context"]
        TREE --> SPEC["get_kv_cache_spec()<br/>收集 dict[layer_name, KVCacheSpec]"]
        PROF["determine_available_memory()<br/>显存分析与预算上报"]
        BIND["initialize_from_config()<br/>分配物理张量并 bind_kv_cache_to_layers()"]
    end

    VC -->|"multiprocessing 启动参数<br/>(fork COW / spawn cloudpickle)"| VC2
    EX -->|"multiprocessing 启动参数"| VC3
    SPEC -->|"Executor RPC 汇总规格"| PLAN
    PROF -->|"Executor RPC 上报预算"| PLAN
    KVC -->|"Executor RPC 下发每 Rank 配置"| BIND
```

从读取磁盘文件到显存绑定就绪，vLLM 在不同阶段布置了职责独立的扩展点——配置文件适配、架构字段归一化、配置校验钩子、多模态与量化注册表、模型类内部层工厂、缓存规格与注意力后端——把通用引擎框架与模型特有逻辑分层解耦。

### 1. 启动进程拓扑与跨进程交接

单 API Server 模式的启动入口位于 `vllm/entrypoints/cli/serve.py::ServeSubcommand.cmd()`。整个启动主线依次穿越 Frontend、EngineCore 与 Worker 三个进程；下面给出端到端调用链，并显式标出后三章各自放大的核心节点：

```text
[Frontend 进程]
vllm/entrypoints/cli/serve.py::ServeSubcommand.cmd()
  → uvloop.run(run_server(args))                            # entrypoints/launchers/api_server/entry.py
    → run_server_worker()
      ├─ build_async_engine_client()
      │    ├─ AsyncEngineArgs.from_cli_args(args)           # engine/arg_utils.py
      │    ├─ engine_args.create_engine_config()            # [第一章放大] 构造 ModelConfig 与聚合 VllmConfig
      │    └─ AsyncLLM.from_vllm_config(vllm_config)        # v1/engine/async_llm.py
      │         ├─ Executor.get_class(vllm_config)          # 根据 parallel_config 确定 Executor 类（如 MultiprocExecutor）
      │         ├─ 初始化 Tokenizer / Renderer / InputProcessor / OutputProcessor
      │         └─ make_async_mp_client()                   # v1/engine/core_client.py
      │              └─ launch_core_engines(vllm_config, ...)  # v1/engine/utils.py::CoreEngineProcManager
      │                   └─ Process(target=EngineCoreProc.run_engine_core, kwargs={vllm_config, ...})
      └─ 收到 READY 后执行 build_and_serve()                # [第三章放大] 初始化 FastAPI / OpenAI Serving 并开放接流

[EngineCore 进程]
EngineCoreProc.run_engine_core(vllm_config, ...)            # v1/engine/core.py
  ├─ EngineCore.__init__(vllm_config, executor_class)
  │    ├─ model_executor = executor_class(vllm_config)      # v1/executor/multiproc_executor.py
  │    │    └─ MultiprocExecutor._init_executor()
  │    │         └─ WorkerProc.make_worker_process(vllm_config=self.vllm_config, ...)
  │    │
  │    │    ┌────────────────────────────────────────────────────────────────────────────┐
  │    │    │ [GPU Worker 进程]（每个本地 Rank 独立运行；类名 vllm/v1/worker/gpu_worker.py::Worker）│
  │    │    │ WorkerProc.worker_main()                                                   │
  │    │    │   └─ WorkerWrapperBase.init_worker() → 实例化 Worker + V2 GPUModelRunner     │
  │    │    │        ├─ Worker.init_device()             # 绑定 CUDA 设备与分布式通信组     │
  │    │    │        └─ Worker.load_model() → GPUModelRunner.load_model()   # [第二章放大] │
  │    │    └────────────────────────────────────────────────────────────────────────────┘
  │    │
  │    ├─ EngineCore._initialize_kv_caches(vllm_config)     # [第三章放大] 规格收集、规划、张量绑定与编译/图捕获
  │    └─ 初始化 Scheduler / KVCacheManager                 # [第三章放大]
  ├─ EngineCoreProc 向 Frontend 发送 READY 信号             # [第三章放大] 握手完成后开放接流
  │
  └─ EngineCoreProc.run_busy_loop()                         # 就绪后进入运行期请求驱动循环
       └─ EngineCore.step() / step_with_batch_queue()
            ├─ Scheduler.schedule()                         # 分配预算与逻辑块，产出 SchedulerOutput
            ├─ model_executor.execute_model(scheduler_output)
            │    └─ Worker.execute_model() → GPUModelRunner.execute_model() → model.forward()
            ├─ model_executor.sample_tokens()               # 需要采样时接续调用，返回 ModelRunnerOutput
            │    └─ Worker.sample_tokens() → GPUModelRunner.sample_tokens()
            └─ Scheduler.update_from_output(...)            # 回填进度并生成 EngineCoreOutputs 发回 AsyncLLM
```

> **文中的 `rank`（并行进程编号）**：在分布式执行中，每个承担模型计算的 Worker 进程（通常绑定一张 GPU）都分配一个从 `0` 开始的整数编号，称为 **rank**。按作用域分为三类：**global rank** 是整个并行实例内的全局编号；**local rank** 是单台机器内的编号，用于绑定本机具体 GPU（如 `cuda:0`、`cuda:1`）；**维度内 rank**（如 **TP rank**、**PP rank**、**EP rank**）是各并行通信组内的编号，决定该 Worker 持有的计算切分——例如张量并行中各 TP rank 分担同一层的权重分片，流水线并行中各 PP rank 各自实例化连续的一段模型层（其余层以 `PPMissingLayer` 占位）。

关于这套跨进程交接，有两个关键实现边界：

- **完整 `VllmConfig` 随 `multiprocessing.Process` 参数传递**：Frontend 与 EngineCore 之间的 ZMQ 握手（`vllm/v1/engine/core.py:1400–1505`）使用 msgpack 仅交换通信端点地址与轻量并行元数据。完整的 `VllmConfig` 通过子进程启动 `kwargs` 逐级传入 EngineCore 与 Worker——采用 `fork` 时子进程通过写时复制（COW）共享内存对象；采用 `spawn` 时，vLLM 通过 `multiprocessing.reducer.register(VllmConfig, ...)`（`vllm/transformers_utils/config.py:1169–1233`）注册了基于 `cloudpickle` 的序列化规约器，使包含动态加载 HF 配置类的 `VllmConfig` 能够按值还原，子进程直接复原已有配置对象，省去重复解析 CLI 与磁盘 JSON 的开销。
- **多 API Server 模式的启动分工**：开启多前端进程（`run_multi_api_server`）时，CLI 父进程构造一份配置启动 EngineCore，随后向各个子前端进程传递原始 CLI `args` 与 `client_config`（ZMQ 地址），由各子前端自行构建本地配置并连接到已有 EngineCore。

### 2. 源码基线与贯穿案例 {#startup-baseline}

本文与同系列文章保持同一固定基线：

- **vLLM 代码基线**：提交 [`0c81a0371`](https://github.com/vllm-project/vllm/tree/0c81a0371f586cc50a0daad6d216fbac21cf1a2d)（2026-10-29），文中源码路径均相对于 vLLM 仓库根目录。
- **执行路径**：单 Python API Server、独立 `EngineCoreProc` 进程、`MultiprocExecutor`、GPU Worker 上的 **V2 `GPUModelRunner`**（`vllm/v1/worker/gpu/model_runner.py`），硬件分支以 NVIDIA 为主线。
- **实例模型**：**DeepSeek-V4.1-Flash-1017**（下文简称 Flash），配置取自本地 Hugging Face 仓库提交 `1bae0e1088993b9b82de08f59de5be5a34e42170` 的 `config.json`。

Flash 在同一份 checkpoint 中叠加了嵌套视觉/文本配置、MXFP8 线性层与 MXFP4 专家混合量化、40 层非均质滑窗/压缩 MLA 拓扑、跨层 KV 与 Indexer K 共享、压缩器环形工作状态、Engram 查表、mHC 残差流以及 DSpark 草稿头。下文每一章都先确立该层的核心数据结构与契约，再放大总览调用链中的对应节点并标明扩展点，最后严格按流水线步骤追踪 Flash 的落位，并附标准 Dense/GQA 模型（如 Llama）作为基线参照。

---

## 一、配置层抽象：从启动参数到 `ModelConfig` 与 `VllmConfig`

本章放大总览调用链中的第一个核心节点——Frontend 进程内的 **`engine_args.create_engine_config()`**。此时尚未初始化 GPU 分布式通信，也未加载模型权重；核心任务是将磁盘上的 `config.json` 与用户 CLI 选项合成为类型化配置对象 `VllmConfig`，作为跨进程传递和各子系统初始化的唯一事实来源。

### 1. 核心数据结构与职责分工

配置层由三个紧密配合的数据结构构成，各自承担明确边界：

**（1）`ModelArchitectureConfig`（`vllm/config/model_arch.py`）：纯静态、跨模型归一化的架构字段集**

不同厂商的 checkpoint 字段命名存在差异（例如层数可能叫 `num_hidden_layers`、`n_layer` 或嵌套在 `text_config` 下，头维度可能是显式 `head_dim` 或由 `hidden_size // num_attention_heads` 推导）。`ModelArchitectureConfig` 将 vLLM 运行时关心的共性指标抽离为标准化 dataclass：

```python
# vllm/config/model_arch.py（精简示意，保留核心字段）
@dataclass
class ModelArchitectureConfig:
    architectures: list[str]
    model_type: str
    text_model_type: str | None

    hidden_size: int
    total_num_hidden_layers: int
    total_num_attention_heads: int
    head_size: int
    vocab_size: int
    total_num_kv_heads: int
    num_experts: int
    num_experts_per_token: int

    quantization_config: dict[str, Any] | None
    is_deepseek_mla: bool
    is_mm_prefix_lm: bool
    rswa_window: int | None
    derived_max_model_len_and_key: tuple[float, str | None]
    per_layer_overrides: list[dict[str, Any]] | None = None
```

该对象支持用 `arch_cfg[layer_idx]` 按层索引：同构模型直接返回 `self`，部分维度逐层变化的模型则通过 `from_layers()` 在顶层保留最大值（供缓冲区按上限规划），并在 `per_layer_overrides` 中记录差异层。`ModelArchitectureConfig` 仅保存归一化后的静态元数据，并行切分逻辑交由上层 `ModelConfig` 处理。

`ModelArchitectureConfig` 主要服务于**模型无关**的引擎决策与资源预分配，下游组件通常通过 `ModelConfig` 的 `get_*()` 与 `use_mla` 等代理方法读取：

- **配置校验与路由**：在模型实例化前完成 `ModelRegistry` 匹配、`max_model_len` 推导、量化识别以及 TP/PP/EP 并行整除约束校验；
- **Frontend 与 EngineCore 外围组件**：依据 `vocab_size` 构建结构化输出（Structured Output）掩码表，依据 `hidden_size`、`head_size`、`num_experts` 等指标做统计与预算估算；
- **Worker 缓冲预分配与后端选择**：依据 `vocab_size`、`hidden_size`、`num_experts` 预分配采样器、投机解码词表映射、PP 中间张量与 EPLB 负载均衡表；依据 `use_mla`、`head_size`、`num_kv_heads` 路由 Attention 后端；
- **通用权重加载辅助**：通用头重排或 GQA 切片工具读取 `total_num_attention_heads` 与 `total_num_kv_heads`。

相对地，具体模型类在构造自身特有层拓扑时直接读取 `hf_config` / `hf_text_config`，仅将跨模型通用指标归一化进 `ModelArchitectureConfig`。

**（2）`ModelConfig`（`vllm/config/model.py`）：模型描述总入口与运行时查询接口**

`ModelConfig` 将来源定位、原生配置、通用视图与服务约束装在同一对象中，按消费者划分为六组字段：

| 类别 | 代表字段 | 职责说明 |
| --- | --- | --- |
| 来源与覆盖 | `model`、`model_weights`、`hf_config_path`、`tokenizer`、`revision`、`hf_overrides` | 定位 checkpoint、权重与分词器，合并外部字典覆盖 |
| 原生架构对象 | `hf_config`、`hf_text_config`（`init=False` 派生） | 保留完整 HF 配置与文本视图，供模型实现读取专属拓扑字段 |
| 通用架构视图 | `model_arch_config` | 持有上述 `ModelArchitectureConfig`，隔离不同 checkpoint 的字段命名差异 |
| 实现与任务解析 | `model_impl`、`runner`、`convert`、`tokenizer_mode`、`architectures`（候选列表）、`architecture`（解析后的单一架构名）、`runner_type` | 决定执行实现、任务形态（生成/池化）与分词器模式 |
| 精度与执行约束 | `dtype`、`quantization`、`max_model_len`、`enforce_eager`、`seed` | 确立默认浮点精度、生效量化方法、服务序列上限与执行模式 |
| 输入输出策略 | `multimodal_config`、`pooler_config`、`generation_config`、`max_logprobs` | 描述多模态限制、池化设置与生成默认策略 |

所有面向引擎组件的运行时查询方法均挂载在 `ModelConfig` 上：`get_vocab_size()`、`get_hidden_size()`、`get_head_size()`、`get_total_num_hidden_layers()` 直接代理 `model_arch_config`；涉及并行切分的查询则结合 `ParallelConfig` 动态计算——`get_num_layers(parallel_config)` 返回当前 PP rank 的本地层数，`get_num_kv_heads(parallel_config)` 按 TP 切分（当 `is_deepseek_mla` 为真时固定返回 `1`）。

**（3）`VllmConfig`（`vllm/config/vllm.py`）：模型与部署策略的顶层聚合容器**

`VllmConfig` 将 `model_config` 与其余二十余个正交子配置组合在一起，包括 `cache_config`、`parallel_config`、`scheduler_config`、`device_config`、`load_config`、`attention_config`、`quant_config`、`speculative_config`、`compilation_config`、`engram_config`、`lora_config`、`kv_transfer_config` 等。正交拆解让同一份 `ModelConfig` 可以自由搭配不同的并行拓扑、KV 缓存精度、加载方式与编译等级。

### 2. 配置构造流水线与扩展点触发时机

放大总览调用链中的 `engine_args.create_engine_config()`（`vllm/engine/arg_utils.py`），配置层沿着 `create_model_config()` → `ModelConfig.__post_init__()`（步骤 1–8）→ `VllmConfig.__post_init__()`（步骤 9）的严格依赖顺序构建，在关键位置预留了四类模型特化扩展点：

```text
engine_args.create_engine_config()                          # vllm/engine/arg_utils.py
  ├─ model_config = self.create_model_config()              # 触发 ModelConfig.__post_init__()
  │    │
  │    │  [步骤 1] 路径与覆盖整理
  │    ├─ 解析 model / model_weights / revision / hf_overrides
  │    │
  │    │  [步骤 2] 解析原生配置对象                         ◀── 扩展点 A：_CONFIG_REGISTRY / HFConfigParser
  │    ├─ HFConfigParser.parse() → 生成 hf_config，并经 get_hf_text_config() 派生 hf_text_config
  │    │
  │    │  [步骤 3] 首次归一化通用架构视图                    ◀── 扩展点 B：MODEL_ARCH_CONFIG_CONVERTORS
  │    ├─ get_model_arch_config() → 通过 ModelArchConfigConvertor 构建 model_arch_config
  │    │
  │    │  [步骤 4] 懒加载探测模型类元信息                    ◀── 扩展点 C：ModelRegistry.inspect_model_cls()
  │    ├─ 推导 runner_type → 查询 _LazyRegisteredModel 得 (_model_info, architecture)
  │    └─ 依据 architecture 自动推导默认 tokenizer_mode
  │    │
  │    │  [步骤 5] 精度与序列长度推导
  │    ├─ _get_and_verify_dtype() → 结合 checkpoint dtype 与目标硬件确定运行 dtype
  │    └─ 依据 model_arch_config.derived_max_model_len_and_key 推导 max_model_len
  │    │
  │    │  [步骤 6] 多模态配置与架构视图刷新
  │    ├─ 若 _model_info.supports_multimodal：构造 MultiModalConfig
  │    └─ 重建 model_arch_config，使多模态门控开关生效
  │    │
  │    │  [步骤 7] 模型级配置校验与原地改写                  ◀── 扩展点 D1：MODELS_CONFIG_MAP
  │    ├─ verify_and_update_model_config(model_config)
  │    │
  │    │  [步骤 8] 量化标识与执行模式校验
  │    └─ _verify_quantization() → _verify_cuda_graph()
  │
  ├─ 依次构造 cache_config / parallel_config / scheduler_config / load_config /
  │  attention_config / speculative_config / compilation_config 等子配置
  │
  └─ VllmConfig(...)                                        # 触发 VllmConfig.__post_init__()
       │
       │  [步骤 9] 全配置级联动校验与量化后端对象构造         ◀── 扩展点 D2：MODELS_CONFIG_MAP
       ├─ verify_and_update_config(vllm_config)             # 联合多子配置与硬件能力探测并改写
       ├─ _get_quantization_config() → 实例化 quant_config 后端对象
       └─ 完成跨子配置一致性校验，返回就绪的 VllmConfig
```

这条流水线的编排顺序决定了各扩展点的可见上下文与介入窗口：

- **步骤 7（扩展点 D1）紧贴步骤 8 之前**：此时 `architecture`、多模态配置和 `dtype` 均已确定，模型钩子可以在 `_verify_quantization()` 查表之前改写 `quantization_config` 或默认参数。
- **步骤 9（扩展点 D2）位于 `quant_config` 构造之前**：此时 `parallel_config`、`attention_config`、`device_config` 等全部子配置已就位，模型钩子得以联合硬件算力、并行度和内核可用性完成联动开关决策。

### 3. 实例追踪：DeepSeek-V4.1-Flash-1017 在配置流水线中的落位

Flash 的 `config.json` 顶层声明了 `"architectures": ["DeepseekV41ForCausalLM"]`、`"model_type": "deepseek_v41"`、`"dtype": "bfloat16"`，同时包含顶层 `quantization_config`（`quant_method="fp8"`、`weight_block_size=[32, 32]`、`scale_fmt="ue8m0"`、`expert_dtype="fp4"`）以及嵌套的 `text_config` 和 `vision_config`。按上述步骤号顺序追踪，它在每一站的精确落位如下：

#### 步骤 2（扩展点 A）：`HFConfigParser` 与 `DeepseekV41Config` 扁平化适配

`vllm/transformers_utils/config.py` 中的 `_CONFIG_REGISTRY` 将 `"deepseek_v41"` 延迟映射到内置配置类 `DeepseekV41Config`（`vllm/transformers_utils/configs/deepseek_v41.py`）。`HFConfigParser.parse()` 读取 JSON 中的 `model_type` 命中注册表后，将该类注册给 Transformers `AutoConfig` 并以 `trust_remote_code=False` 解析目录。

`DeepseekV41Config.__init__()` 完成三项结构适配：

- 将嵌套 `text_config` 中的字段扁平化提升为顶层属性（跳过内部 `"model_type": "deepseek_v41_text"` 与父类 property），并在调用 `super().__init__()` 后将 `rope_scaling` 写回 Transformers v5 的 `rope_parameters`；
- 将 `quantization_config["expert_dtype"]`（`"fp4"`）提升为顶层属性 `expert_dtype`，供模型代码直接读取；
- 将 `vision_config` 展平为 `vision_n_layers=32`、`vision_dim=1024`、`vision_n_heads=16`、`vision_patch_size=14`、`vision_downsample_ratio=3` 等 `vision_*` 属性。

由于对象内部直接扁平化了文本配置，`get_hf_text_config()` 调用 `hf_config.get_text_config()` 时返回自身。因此对 Flash 而言，**`hf_text_config is hf_config`**，两者的 `model_type` 均为 `"deepseek_v41"`。

#### 步骤 3（扩展点 B）：`ModelArchConfigConvertor` 归一化通用架构属性

`ModelConfig.get_model_arch_config()` 按 `model_type` 查询 `MODEL_ARCH_CONFIG_CONVERTORS`（`vllm/transformers_utils/model_arch_config_convertor.py`）。注册表中只有 `"deepseek_v4"` 映射了专用子类，**`"deepseek_v41"` 直接复用基类 `ModelArchConfigConvertorBase`**。

基类已将 `"deepseek_v41"` 列入 `is_deepseek_mla()` 的识别名单，并通过 `get_compress_ratios(hf_text_config)` 检测到非空压缩比数组及显式 `head_dim=512`，由此得到归一化架构字段：

| `ModelArchitectureConfig` 字段 | Flash 归一化取值 | 来源与转换逻辑 |
| --- | --- | --- |
| `total_num_hidden_layers` | `40` | 读取 `num_hidden_layers`，仅含主干层（不含 3 个 DSpark 草稿阶段） |
| `hidden_size` / `vocab_size` | `5120` / `129280` | 直接取扁平化后的文本主干配置 |
| `total_num_attention_heads` / `total_num_kv_heads` | `64` / `1` | 读取 `num_attention_heads` 与 `num_key_value_heads` |
| `head_size` | `512` | 读取显式 `head_dim`，跳过 `5120 / 64` 默认推算 |
| `num_experts` / `num_experts_per_token` | `384` / `6` | 读取 `n_routed_experts` 与 `num_experts_per_tok` |
| `is_deepseek_mla` | `True` | `model_type="deepseek_v41"` 且 `compress_ratios` 非空、存在 `head_dim` |
| `derived_max_model_len_and_key` | `(1048576, "max_position_embeddings")` | `rope_type="yarn"` 排除 factor 二次相乘（`1048576` 已为 `65536 × 16`） |

#### 步骤 4（扩展点 C）：`ModelRegistry` 懒加载能力探测

`vllm/model_executor/models/registry.py` 中的全局 `ModelRegistry`（类名为 `_ModelRegistry`）维护从架构名到 `_LazyRegisteredModel(module_name, class_name)` 的映射。Flash 在注册表中登记两条记录：

- 多模态主模型：`"DeepseekV41ForCausalLM"` → `("vllm.models.deepseek_v41", "DeepseekV41ForCausalLM")`
- 投机草稿模型：`"DSparkV41DraftModel"` → `("vllm.models.deepseek_v41", "DSparkDeepseekV4ForCausalLM")`

步骤 4 调用 `ModelRegistry.inspect_model_cls()` 获取 `(_ModelInfo, architecture)`。`_LazyRegisteredModel` 按模型源码文件的 `.py` 哈希在 `$VLLM_CACHE_ROOT/modelinfos` 下查询缓存的 JSON 元数据；缓存未命中时通过 `_run_in_subprocess()` 拉起独立子进程导入模型类、运行 `_ModelInfo.from_model_cls()` 检查协议接口（生成/池化、`SupportsMultiModal`、`SupportsPP` 等）并写回缓存，从而避免在探测阶段直接向当前进程加载大量模型代码。

凭借返回的 `_model_info` 与解析后的单一 `architecture="DeepseekV41ForCausalLM"`，`ModelConfig` 确定 `runner_type="generate"`，并将 `tokenizer_mode` 自动设为 `"deepseek_v41"`（进而命中 `TokenizerRegistry` 中的 `DeepseekV41Tokenizer` 和 `RENDERER_REGISTRY` 中的 `DeepseekV41Renderer`）。

> **导入时机边界**：`inspect_model_cls()` 借助缓存/子进程避免导入模型包；在随后的量化校验（步骤 8/9 解析 `"deepseek_v4_fp8"`）及 Frontend 多模态处理器装配时，进程仍会按需导入 `vllm.models.deepseek_v41`。真正严格延迟到 GPU Worker 侧执行的是**模型类实例化与权重加载**。

#### 步骤 5 与步骤 6：`dtype`、YaRN 上下文长度与 `MultiModalConfig`

- **步骤 5**：`dtype="auto"` 根据 checkpoint 中的 `"dtype": "bfloat16"` 解析为 `torch.bfloat16`；`max_model_len` 依据步骤 3 推导的 `derived_max_model_len_and_key` 确定上限 `1048576`（受用户 CLI `--max-model-len` 约束）。
- **步骤 6**：由于步骤 4 探测到 `_model_info.supports_multimodal=True`，`ModelConfig` 构造 `MultiModalConfig` 并重新执行一次 `get_model_arch_config()`，刷新多模态相关视图标记。

#### 步骤 7（扩展点 D1）与步骤 9（扩展点 D2）：`MODELS_CONFIG_MAP` 两阶段配置钩子

`vllm/model_executor/models/config.py` 中的 `MODELS_CONFIG_MAP` 将 `"DeepseekV41ForCausalLM"` 映射到 `DeepseekV4ForCausalLMConfig`，在配置流水线的两个关键节点执行特化改写：

1. **步骤 7（`verify_and_update_model_config`）**：检查 `model_type in ("deepseek_v4", "deepseek_v41")` 且 `quantization_config["quant_method"] == "fp8"`，将其原地改写为 `"deepseek_v4_fp8"`。因为 `model_arch_config.quantization_config` 与 `hf_config.quantization_config` 指向同一字典对象，紧接着的步骤 8（`_verify_quantization()`）立即按 `"deepseek_v4_fp8"` 命中量化注册表，在 CUDA/ROCm 下映射到 `vllm.models.deepseek_v41.quant_config.DeepseekV4FP8Config`。
2. **步骤 9（`verify_and_update_config`）**：在 `attention_config.indexer_sparse_logits is None` 时，联合检查候选块参数（`candidate_block_size=8`、`candidate_topk_blocks=2048`、`index_topk=512`）、CUDA SM100 架构、上下文并行条件（`DCP ≤ 1` 且 `PCP ≤ 1`）以及 DeepGEMM sparse MQA 与 DeepSelect 内核及布局兼容性，自动决定是否开启两级稀疏 logits 索引器（用户显式指定 `True`/`False` 时保持用户取值）；随后 `VllmConfig` 完成 `quant_config` 实例化。

#### 步骤 2–9 之外：保留在 `hf_config` 中留给第二章的专属字段

配置流水线完成后，引擎侧已通过 `ModelConfig` 与 `VllmConfig` 取得全部共性查询信息。其余描述 Flash 内部拓扑的专属字段原样保存在 `hf_config` 中，由 Worker 侧在第二章构造模块树时直接消费：

| `hf_config` 专属字段 | Flash 取值 | 消费阶段与用途 |
| --- | --- | --- |
| `compress_ratios` | 长度 43：`[0, 0, 2×18, 1×20, 0×3]` | 逐层决定纯滑窗（0）、2:1 压缩 MLA（2）、1:1 稀疏 MLA（1）；末尾 3 项供 DSpark 草稿阶段读取 |
| `kv_source_layer_ids` / `index_source_layer_ids` | `[2, 8, 14, 20]` / `[2, 8, 14, 20, 24, 28, 32, 36]` | 决定哪几层拥有主压缩 KV、哪几层构造 Indexer 以及非源层的跨层引用目标 |
| `candidate_source_layer_id` / `candidate_topk_blocks` / `candidate_block_size` | `20` / `2048` / `8` | 第 20 层发布粗粒度候选块，供后续 Indexer 源层做两级稀疏选址 |
| `sliding_window` / `index_n_heads` / `index_head_dim` / `index_topk` | `128` / `32` / `128` / `512` | 构造每层 SWA 与 Indexer 子模块 |
| `engram_layer_ids` / `engram_num_embeddings` 等 | `[1, 14]` / `[384006168, 384016682]` | 仅在第 1、14 层挂载 `Engram` 查表模块 |
| `hc_mult` / `hc_sinkhorn_iters` / `hc_eps` | `4` / `20` / `1e-6` | 在各 Decoder 层构造 mHC（Manifold-Constrained Hyper-Connections）多流残差参数 |
| `dspark_*` / `num_nextn_predict_layers` | `block_size=5`、`target_layer_ids=[37, 38, 39]`、3 层 | 开启 `method="dspark"` 时构造独立草稿模型并指定主干特征提取层 |

> **与标准模型的对照**：加载标准 Llama 模型时，步骤 2 直接命中 Transformers 内置 `LlamaConfig`，步骤 3 由 `ModelArchConfigConvertorBase` 按通用规则提取层数与头维度，步骤 4 识别为纯文本生成模型后跳过步骤 6，步骤 7 与步骤 9 无需特殊配置钩子改写即可完成 `VllmConfig` 构造。

---

<a id="阶段三执行器创建与模型加载"></a>

## 二、执行层抽象：从 `VllmConfig` 到 `nn.Module` 模块树与权重加载 {#startup-execution-layer}

本章放大总览调用链中的第二个核心环节：从 `EngineCore` 创建 `Executor`、拉起 GPU Worker，到 **`GPUModelRunner.load_model()`** 完成模块树构造与权重装填。执行层依赖一组分层解耦的运行时组件承接配置分发、调度决策、分布式调用与单卡计算；模块树正是在这条调用链的末端依据 `VllmConfig` 构造并装填权重，再通过统一协议暴露给 Runner。

### 1. 运行时核心组件与协作关系

贯穿启动期与运行期的五个核心组件——**Engine**（前端 `AsyncLLM` 与后端 `EngineCore`）、**Scheduler**、**Executor**、**Worker** 与 **ModelRunner**——承担各自明确的职责边界：

| 组件 | 持有与进程归属 | 启动期职责 | 运行期职责 |
| --- | --- | --- | --- |
| **Engine**（`AsyncLLM` / `EngineCore`） | `AsyncLLM` 位于 Frontend 进程；`EngineCore` 位于后端 `EngineCoreProc`，由 `EngineCoreClient` 通过 IPC/ZMQ 衔接 | `AsyncLLM` 确定 `Executor` 类型、装配 `InputProcessor`/`OutputProcessor` 并拉起后端；`EngineCore` 创建 `Executor`、编排全局 KV Cache 规格收集与规划并初始化 `Scheduler` | `AsyncLLM` 负责分词渲染、增量解码与异步流关联；`EngineCore` 驱动主循环 `schedule() → execute_model() / sample_tokens() → update_from_output()` |
| **Scheduler** | 由 `EngineCore` 创建并持有，内置 `KVCacheManager` | 接收规划完成的 `KVCacheConfig`，初始化各缓存组管理器与 `BlockPool` | 维护后端跨步 `Request` 状态、等待/运行队列、每步 Token 预算、分块 Prefill、块分配/前缀复用/抢占，产出本步 `SchedulerOutput` 并消费执行结果更新进度 |
| **Executor** | 由 `EngineCore` 创建并持有（如 `UniProcExecutor`、`MultiprocExecutor`、`RayDistributedExecutor`） | 按 `parallel_config` 启动并管理所有 Worker 进程/实例，下发 `VllmConfig` 与初始化 RPC | 屏蔽单进程单卡、多进程多卡与跨机集群的拓扑差异，将 `EngineCore` 的单次调用广播分发给各 Worker 并回收结果 |
| **Worker** | 由 `Executor` 创建，每个并行 Rank 对应一个实例（GPU 路径下类名为 `vllm/v1/worker/gpu_worker.py::Worker`） | 调用 `init_device()` 绑定 CUDA 设备、初始化 TP/PP/EP 等分布式通信组、记录初始显存快照、组织可用显存探测与模型编译预热 | 承接来自 `Executor` 的 RPC 调用，协调设备级资源并将其委派给内部的 `ModelRunner` |
| **ModelRunner** | 由 `Worker` 创建并持有（本文路径为 V2 `GPUModelRunner`） | 调用 `load_model()` 构造模块树并装填权重，汇报 `KVCacheSpec`，按 `KVCacheConfig` 分配并绑定显存张量，准备可复用缓冲与 CUDA Graph 候选 | 维护跨步持久请求槽位（`RequestState`）与输入缓冲（`InputBuffers`），将 `SchedulerOutput` 整理为 GPU 输入张量与注意力元数据，按执行模式调用模型 `forward()` 与采样，返回精简 `ModelRunnerOutput` |

五个组件按总览代码调用链中的“控制面 → 调度与拓扑面 → 设备与计算面”逐层委托，确立了三项架构边界，并将执行模型中的其他关键抽象挂接在对应层次上：

- **执行拓扑与引擎控制解耦**：`EngineCore` 面对 `Executor` 时始终按单一逻辑加速器交互。单卡模式下 `UniProcExecutor` 让 Worker 与 `EngineCore` 同进程运行；多卡模式下 `MultiprocExecutor` 为每个本地 Rank 启动独立子进程，跨机则交由 `RayDistributedExecutor` 调度。
- **逻辑调度与物理状态分离**：CPU 侧的 `Scheduler` 与 `KVCacheManager` 只追踪请求进度与逻辑块号；GPU 侧的 `Worker` 与 `ModelRunner` 持有模型权重、物理 KV Cache 张量及跨步请求状态。每一步仅通过增量的 `SchedulerOutput` 下发新请求、本步 Token 预算与新增块号，执行后只回传少量有效 Token 组成的 `ModelRunnerOutput`，历史缓存始终留在显存中。
- **核心骨架之上的执行抽象**：围绕这五个宿主组件，vLLM 借助多组专用抽象解耦异构模型与硬件——通过 `AttentionLayerBase`、`KVCacheSpec` 与 `KVCacheConfig` 打通状态申报与显存规划（第三章展开），通过 `AttentionBackend`、`AttentionMetadata` 与 `ForwardContext` 封装具体注意力内核与元数据透传，通过 `BatchDescriptor`、`CudaGraphManager`、`Sampler`、`ModelState` 与 `Speculator` 管理图捕获回放、采样、模型专属输入及投机解码，并由 `GroupCoordinator`（并行通信组）、`KVConnector`（外部/PD 分离 KV 传输）与 `Platform` 隔离分布式通信与硬件后端差异。

### 2. 设备映射、分布式通信组与初始显存快照

`MultiprocExecutor` 拉起每个本地 Rank 的 `WorkerProc` 后，在加载模型权重之前首先执行 `Worker.init_device()`，完成三项设备级初始化：

1. **绑定本地 CUDA 设备与精度校验**：依据 `local_rank` 与设备映射绑定目标 GPU（`cuda:{local_rank}`），并核验硬件是否支持 `ModelConfig` 解析出的运行 `dtype` 与量化特性。
2. **建立分布式通信环境**：调用 `init_worker_distributed_environment()` 初始化分布式后端，再按 `parallel_config` 创建张量并行（TP）、流水线并行（PP）、专家并行（EP）与上下文并行（DCP/PCP）通信组（`GroupCoordinator`），使各并行维度内的 Rank 能够在后续权重加载与前向计算中协同通信。
3. **记录初始显存快照**：NCCL 等通信库初始化本身会占用一部分设备显存，因此在分布式通信组就绪之后立即记录初始显存快照，作为第三章 `determine_available_memory()` 扣除权重、激活与通信开销、估算可用 KV 显存预算的基准线。

### 3. 核心契约：Runner 面向的模型协议体系

V2 `GPUModelRunner` 面对数百种异构架构，始终面向一组细粒度的结构协议（`vllm/model_executor/models/interfaces_base.py` 与 `interfaces.py`）编程，借此将通用运行逻辑与具体模型实现解耦：

| 模型协议 / 属性 | 核心方法或语义 | Runner / 引擎消费方式 |
| --- | --- | --- |
| `VllmModel` / `VllmModelForTextGeneration` | `__init__(vllm_config, prefix)`、`embed_input_ids()`、`forward()`、`compute_logits()` | Runner 统一执行嵌入、主干前向与词表投影 |
| `SupportsMultiModal` | `embed_multimodal()`、`requires_raw_input_tokens` | 多模态编码器运行期提取图像嵌入并与文本融合；当 `requires_raw_input_tokens=True` 时，Runner 在传入 `inputs_embeds` 的同时保留原始 `input_ids` |
| `SupportsPP` | `make_empty_intermediate_tensors()`、`forward(..., intermediate_tensors=...)` | 非首尾 PP rank 通过 `make_layers()` 将他卡层替换为 `PPMissingLayer`，并在 rank 间收发中间张量 |
| `SupportsEagle3` | 暴露指定主干层的辅助隐藏状态（aux hidden states） | 投机解码器在主干前向时自动采集目标层输出作为草稿输入 |
| `SupportsEncoderCudaGraph` | 视觉编码器 CUDA Graph 捕获与重放接口 | 模型状态管理器按协议决定是否启用多模态编码器图捕获 |

每个模型类按需混入对应协议，即可自动接入 Runner 的多模态调度、PP 流水线、编码器 CUDA Graph 与投机特征采集能力。

### 4. 模型加载流水线与扩展点触发时机

放大总览调用链中的 V2 `GPUModelRunner.load_model()`（`vllm/v1/worker/gpu/model_runner.py:388–410`），其委托 `get_model_loader(load_config).load_model()` 进入 `BaseModelLoader.load_model()`（`vllm/model_executor/model_loader/base_loader.py`），按五步完成主模型（及可选草稿模型）的实例化、装填与模型运行态准备：

```text
GPUModelRunner.load_model()                                 # vllm/v1/worker/gpu/model_runner.py
  ├─ get_model_loader(load_config).load_model(vllm_config, model_config)
  │    └─ BaseModelLoader.load_model()                      # vllm/model_executor/model_loader/base_loader.py
  │         │
  │         ├─ model = create_model(vllm_config, model_config)  # vllm/model_executor/model_loader/base_loader.py
  │         |  └─ initialize_model(vllm_config, model_config)  # vllm/model_executor/model_loader/utils.py
  │         │   [步骤 1] 类解析与空权重模块树构造              ◀── 扩展点 E：ModelRegistry.resolve_model_cls()（含平台路由）
  │         │     ├─ resolve_model_cls() → Worker 进程 importlib.import_module 解析目标类
  │         │     └─ 在 device / dtype / set_current_vllm_config 作用域内实例化 model_class(...)
  │         │         └─ 内部构造子模块树                     ◀── 扩展点 F：make_layers() + 层工厂 + quant_config.get_quant_method()
  │         │              └─ 有状态层在 __init__() 中自动向 static_forward_context 登记
  │         │
  │         │  [步骤 2] 权重流式读取与装填
  │         ├─ load_weights(model, model_config)            # DefaultModelLoader 按 safetensors 分片流式迭代
  │         │    └─ model.load_weights(weights_iterator)    ◀── 扩展点 G：WeightsMapper + AutoWeightsLoader + weight_loader
  │         │
  │         │  [步骤 3] 加载后处理与权重重排
  │         ├─ process_weights_after_loading(model, ...)    # 遍历模块树触发量化 repack / Attention 后端准备 / 模型收尾钩子
  │         │
  │         │  [步骤 4] 切换推理模式
  │         └─ model.eval()
  │
  ├─ init_model_state(...)                                  # 构造模型专属输入与注意力准备对象（如 DeepseekV41ModelState）
  └─ [步骤 5]（if hasattr(self, "drafter") 启用投机解码时）构造草稿模型   ◀── 扩展点 H：Speculator 调用通用 get_model()
       └─ 按 speculative_config 实例化独立草稿模块树，按需共享主模型 embedding / LM head
```

在步骤 2 的权重装填路径中，模型类通常组合三个通用基础设施（`vllm/model_executor/models/utils.py`）完成键名适配与并行切片：

- **`WeightsMapper`**（第 49–164 行）：声明式完成 checkpoint 键名的子串、正则、前缀或后缀重映射，映射目标为 `None` 时直接丢弃不需要的权重（如主模型跳过草稿头权重）。
- **`AutoWeightsLoader`**（第 216–453 行）：按权重名的首段前缀递归遍历子模块；遇到流水线并行的占位层（`PPMissingLayer` / `StageMissingLayer`）自动跳过，子模块定义了自定义 `load_weights()` 时优先委派，否则直达底层参数。
- **参数级 `weight_loader`**：每个并行线性层或量化参数在步骤 1 构造时于 `nn.Parameter` 上挂接自定义 `weight_loader`（例如 `ColumnParallelLinear` 按 TP rank 切片，融合投影如 QKV/GateUp 将多个独立权重装入同一合并参数的分片）；未自定义时回退到 `default_weight_loader`。

### 5. 实例追踪：DeepSeek-V4.1-Flash-1017 在加载流水线中的落位

严格沿着步骤 1–5 追踪 Flash 在 NVIDIA GPU Worker 上的加载过程：

#### 步骤 1（扩展点 E）：平台路由与多模态协议外壳

`ModelRegistry.resolve_model_cls()` 解析 `"DeepseekV41ForCausalLM"` 时，首先进入硬件隔离入口 `vllm/models/deepseek_v41/__init__.py`：

```python
# vllm/models/deepseek_v41/__init__.py（节选）
if current_platform.is_rocm():
    from .amd.dspark import DSparkDeepseekV4ForCausalLM
    from .amd.vl_model import DeepseekV41ForCausalLM
else:
    from .nvidia.dspark import DSparkDeepseekV4ForCausalLM
    from .nvidia.vl_model import DeepseekV41ForCausalLM
```

包入口层的平台路由将 NVIDIA 与 AMD 两套深度定制实现物理隔离，对外暴露同一注册名 `DeepseekV41ForCausalLM`。在 NVIDIA 分支中，`DeepseekV41ForCausalLM`（`vllm/models/deepseek_v41/nvidia/vl_model.py`）同时混入四个标准模型协议以及专用编码器图捕获 Mixin，并通过装饰器向 `MULTIMODAL_REGISTRY` 绑定多模态预处理流水线：

```python
@MULTIMODAL_REGISTRY.register_processor(
    DeepseekV4VLMultiModalProcessor,
    info=DeepseekV4VLProcessingInfo,
    dummy_inputs=DeepseekV4VLDummyInputsBuilder,
)
class DeepseekV41ForCausalLM(
    nn.Module,
    DeepseekV4VLEncoderCudaGraphMixin,
    SupportsMultiModal,
    SupportsEncoderCudaGraph,
    SupportsPP,
    SupportsEagle3,
):
    requires_raw_input_tokens = True
```

`requires_raw_input_tokens = True` 精准衔接了协议契约与模型需求：图像经 `vision`（`DeepseekV4ViT`）和 `aligner`（`DeepseekV4Aligner`）与文本嵌入合并为 `inputs_embeds` 后，Flash 的 MoE 路由器仍需依据原始 `input_ids` 识别图像占位 token（`image_token_id=129264`）并施加 `bias_vl` 偏置。

实例化后，整棵模块树的层级结构如下（`prefix` 默认为空，以全 40 层单 PP rank 展示）：

```text
DeepseekV41ForCausalLM
├─ vision: DeepseekV4ViT                                 # 32 层 ViT（纯文本部署图像上限为 0 时可置为缺失占位层）
├─ aligner: DeepseekV4Aligner                            # 视觉-语言对齐投影
├─ image_start / image_end / image_newline               # 三个可学习的 FP32 图像边界向量
└─ language_model: DeepseekV41LLMForCausalLM             # 语言入口（含 ParallelLMHead 与 LogitsProcessor）
     └─ model: DeepseekV4Model
          ├─ embed_tokens: VocabParallelEmbedding        # 词表 129280（仅首 PP rank）
          ├─ layers[0..39]: DeepseekV4DecoderLayer       # make_layers(40) 构造，非本 PP rank 为 PPMissingLayer
          │    ├─ attn_norm / ffn_norm: RMSNorm
          │    ├─ hc_*_fn / base / scale                 # mHC 4 路流残差参数（hc_mult=4）
          │    ├─ attn: DeepseekV4Attention（后端子类）   # 按层号构造 SWA / Compressor / Indexer
          │    ├─ engram: Engram                         # 仅 layers[1] 与 layers[14] 存在
          │    └─ ffn: DeepseekV4MoE                     # 384 路由专家（top-6）+ 1 共享专家
          └─ norm: RMSNorm                               # 尾 PP rank 输出归一化
```

#### 步骤 1（扩展点 F）：40 层非均质拓扑、混合量化分派与内聚组件

`DeepseekV4Model` 通过 `make_layers(40, ...)` 构建 40 层 `DeepseekV4DecoderLayer`。`make_layers()` 负责流水线并行分片（决定哪几层实例化在本 rank、其余层填充 `PPMissingLayer`），而每一层的具体计算拓扑由 `DeepseekV4Attention.__init__()`（`vllm/models/deepseek_v41/attention.py:313–491`）读取第一章留在 `hf_config` 中的专属字段决定：

```python
# vllm/models/deepseek_v41/attention.py（精简核心判定逻辑）
self.compress_ratio = compress_ratios[layer_id]
is_backbone = layer_id < config.num_hidden_layers
self.is_kv_source = is_backbone and layer_id in self.kv_source_layers
self.is_index_source = is_backbone and layer_id in self.index_source_layers

if self.compress_ratio > 0:
    self.kv_source_layer_id = max(s for s in self.kv_source_layers if s <= layer_id)
    self.index_source_layer_id = max(s for s in self.index_source_layers if s <= layer_id)
```

代入 `compress_ratios`、`kv_source_layer_ids = [2, 8, 14, 20]`、`index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]` 和 `candidate_source_layer_id = 20`，40 层主干呈现四类明确分工：

| 层号区间 | `compress_ratio` | 本层滑窗 SWA | 主压缩 KV 角色 | Indexer 与稀疏选址角色 | 压缩器状态环 |
| --- | --- | --- | --- | --- | --- |
| `0–1` | `0` | 独立拥有 | 无长历史压缩路径 | 无 | 无 |
| `2, 8, 14` | `2` | 独立拥有 | **KV 源层**：构造 `DeepseekCompressor` 并持有 ratio-2 主 KV | **Indexer 源层（`owns_k=True`）**：持有 `wk`/`k_norm` 与 `DeepseekV4IndexerCache`，生产 index K 并选出 Top-512 | 拥有 `CompressorStateCache` |
| `3–7, 9–13, 15–19` | `2` | 独立拥有 | **消费者**：读同段首层（2/8/14）的主 KV | 无 Indexer，直接复用同段首层选出的 Top-512 | 无 |
| `20` | `1` | 独立拥有 | **KV 源层**：持有 ratio-1 主 KV | **Indexer 源层（`owns_k=True`）+ Candidate 源层**：持有 `DeepseekV4IndexerCache`，发布粗粒度候选块并选出 Top-512 | 无（ratio-1 无需跨 token 凑组） |
| `21–23` | `1` | 独立拥有 | **消费者**：读第 20 层主 KV | 无 Indexer，直接复用第 20 层的 Top-512 | 无 |
| `24, 28, 32, 36` | `1` | 独立拥有 | **消费者**：读第 20 层主 KV | **Indexer 源层（`owns_k=False`）**：无 `wk`/`k_norm`，构造期从静态表取出第 20 层的 `DeepseekV4IndexerCache` 引用，用本层 Q 与第 20 层候选块重选 Top-512 | 无 |
| `25–27, 29–31, 33–35, 37–39` | `1` | 独立拥有 | **消费者**：读第 20 层主 KV | 无 Indexer，复用前一个 Indexer 源层（24/28/32/36）选出的 Top-512 | 无 |

对比第 20、21、24 层可以看到 Flash 内部三个正交角色的分离：**注意力计算发生层、长历史 KV 持有层、稀疏索引选址层**各自独立。第 24 层构造自己的 Indexer 重新打分选址，但因 `is_kv_source=False`，其在构造函数中直接从 `static_forward_context` 按前缀查找 `language_model.model.layers.20.attn.indexer.k_cache`，以 `owns_k=False` 复用第 20 层持有的 `DeepseekV4IndexerCache` 实例，既不建 `wk`/`k_norm` 权重，也不新增 index K 缓存。

同在步骤 1 的子模块构造期间，Flash 还完成了两类架构特化的就地封装：

- **混合量化分派（`DeepseekV4FP8Config`）**：第一章步骤 7/9 生成的 `DeepseekV4FP8Config`（`vllm/models/deepseek_v41/quant_config.py`）随 `quant_config` 传入各层构造。针对本 checkpoint（`32×32` 块、UE8M0 缩放、动态激活、`expert_dtype="fp4"`），`get_quant_method()` 按子模块基类自动分派：普通 `LinearBase` 走 `ModelOptLinearMethod`（静态 MXFP8 权重 + 动态 MXFP8 激活），MoE 的 `RoutedExperts` 走 `Mxfp4MoEMethod`（MXFP4 权重 + 动态 MXFP8 激活），位于忽略列表或显式传入 `quant_config=None` 的敏感小层（如压缩器与 Indexer `wk`）保持高精度。
- **内聚在模块树中的组件（mHC 与 Engram）**：mHC（`hc_mult=4`、`hc_dim=20480`）的多流残差混合参数直接作为 `DeepseekV4DecoderLayer` 内部子模块存在；Engram 仅在 `layer_id in (1, 14)` 时挂接为 `.layers.1.engram` 与 `.layers.14.engram`。二者均在模块树内部自洽，无需向引擎申报额外的 KV Cache 规格（V2 lookback 模式下 Engram 不申请 KV spec）。

#### 步骤 2（扩展点 G）与步骤 3：权重映射、过滤与后处理

在步骤 2 的权重流式装填阶段，`_make_deepseek_v4_vl_weights_mapper()` 负责桥接 checkpoint 命名与模块树结构：

- 将文本权重前缀 `layers.`、`embed.`、`norm.` 重挂至 `language_model.model.*`，并将 `head.weight` 映射到 `language_model.lm_head.weight`；
- 利用 `WeightsMapper` 优先执行子串规则的特性，配置 `orig_to_new_substr={..., "mtp.": None}` 直接过滤掉 checkpoint 中的 `mtp.0/1/2` 草稿头权重，保持主视觉语言模型权重纯净；
- 经 `AutoWeightsLoader` 递归路由与各层参数的 `weight_loader` 完成 TP/EP 分片与融合投影装填。

随后步骤 3 的 `process_weights_after_loading()` 遍历整棵模块树，完成 MXFP8/MXFP4 量化权重的内核布局重排与 Attention 后端预热，步骤 4 调用 `model.eval()` 锁定推理态。

#### 步骤 5（扩展点 H）：DSpark 投机草稿模型的独立构建

`config.json` 中 `compress_ratios` 末尾的第 40–42 项（全为 `0`）对应 3 个 DSpark 草稿解码阶段，权重以 `mtp.0/1/2` 保存在同一 checkpoint 中。开启 `speculative_config.method="dspark"` 时，`SpeculativeConfig`（`vllm/config/speculative.py:1564–1587`）复用目标模型目录并将草稿架构改写为 `"DSparkV41DraftModel"`（映射到 `DSparkDeepseekV4ForCausalLM`）。主模型加载完成后，V2 Runner 中的 `DSparkSpeculator` 调用通用 `get_model()` 单独实例化这棵草稿模块树，按需共享主模型的 embedding 与 LM head，并将第 40–42 项对应的草稿滑窗注意力注册进 `static_forward_context`，一并参与第三章的状态申报。

> **与标准模型的对照**：标准 Llama 的 `LlamaModel` 在步骤 1 中用 `make_layers()` 构造 $$L$$ 层结构完全一致的 `LlamaDecoderLayer`，每层独立持有 GQA 注意力与 SwiGLU MLP，无层号驱动的异构分支、跨层模块引用或双路径量化分派；步骤 2 仅需常规的 QKV/GateUp 融合映射即可完成装填。

---

## 三、状态层抽象与引擎就绪：从模块树到 `KVCacheConfig`、张量绑定与图捕获 {#startup-state-layer}

本章放大总览调用链中的第三个核心节点——EngineCore 与 Worker 双向协同的 **`EngineCore._initialize_kv_caches()`**，以及缓存绑定之后的编译预热、CUDA Graph 捕获与服务就绪收尾。模块树加载完毕后，GPU 上已持有全部权重，但用于保存请求历史状态的 KV Cache 显存尚未分配。在 vLLM V1 中，**缓存需求由已实例化的模块树自底向上申报，由 EngineCore 全局规划后再下发分配与绑定**。对 Flash 而言，静态配置仅记录 `num_hidden_layers=40`，只有当 40 层模块树真正实例化后，系统才确切掌握滑窗、主压缩 KV、Indexer K、压缩器环形缓冲的实际数量以及选定注意力后端的物理布局宽度。

### 1. 缓存粒度与核心数据结构：从模块申报规格到物理寻址配置 {#startup-state-structs}

<a id="startup-kv-granularity"></a>

理解启动期的状态规划，先确立 KV Cache 中五个静态基本粒度之间的结构关系：

- **原始 Token 与缓存记录（state）**：原始 Token 是序列压缩前的位置坐标；state 是缓存在显存中保存的一条状态记录。标准 Attention 为每个原始 Token 保存 K/V 向量，MLA 保存紧凑的潜在表示（latent）。当层缓存声明 `tokens_per_state=2` 时，每 2 个原始 Token 经压缩器合并为 1 条记录：

```text
原始 Token 位置：  0   1   2   3   ...   254  255
                   |___|   |___|          |____|
ratio-2 记录：       s0      s1    ...     s127
```

- **层缓存、逻辑块（logical block）与页（page）**：某一层中由单个 `AttentionLayerBase` 模块维护的一类缓存称为一份**层缓存**。每 `block_size` 个原始 Token 构成一个逻辑块；该逻辑块在某份具体层缓存中对应的连续存储段称为一**页**。同一逻辑块区间内，不同层缓存的压缩比与单条记录字节宽（`state_content_bytes`）可以不同，因此页面大小（`page_size_bytes`，含对齐填充）各自独立。
- **缓存组（group）与物理块（physical block）**：逻辑块跨度、分片方式与保留/回收规则兼容的多份层缓存归入同一**缓存组**，共用同一张请求块表。请求在该组的一个逻辑块，对应组内全部成员缓存各一页；这一整套页面共同放进底层块池预留的一个**物理块**（以整数 `block_id` 标识）。运行期如何由原始 Token 位置查块表得到 `block_id` 与页内记录号，见[KV Cache 管理与核心算法篇第一章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-block-table)。

上述静态粒度经由三组跨进程契约对象（`vllm/v1/kv_cache_interface.py`）在 Worker 与 EngineCore 之间传递：

1. **`AttentionLayerBase` 与 `KVCacheSpec` 子类（模块向引擎的声明）**：每个需要引擎分配状态的模块继承自 `AttentionLayerBase`，并在 `get_kv_cache_spec()` 中返回一个具体的 `KVCacheSpec` 子类（如 `FullAttentionSpec`、`SlidingWindowMLASpec`、`MLAAttentionSpec`、`CircularBufferSpec`），描述块大小、头维度、数据类型、页字节大小、是否支持前缀缓存以及压缩比 `tokens_per_state` 等语义。
2. **`KVCacheGroupSpec`（逻辑调度分组）**：`KVCacheGroupSpec(layer_names, kv_cache_spec)` 表示一组**共用同一张块表（block table）与相同块边界/保留规则**的层缓存集合，作为 `KVCacheManager` 与 `Scheduler` 分配、复用和回收逻辑块的基本单位。
3. **`KVCacheTensor` 与 `KVCacheConfig`（物理显存布局与跨 Rank 方案）**：

```python
# vllm/v1/kv_cache_interface.py（核心数据结构）
@dataclass
class KVCacheTensor:
    size: int             # 底层设备分配总字节数
    layers: list[str]     # 共享该段内存的 layer_name 列表（按 L 顺序）
    layer_stride: int     # 相邻层之间的字节步幅
    block_stride: int     # 相邻物理块之间的字节步幅
    offset: int = 0       # layers[0] 第 0 块的起始字节偏移
    host_resident: bool = False

@dataclass
class KVCacheConfig:
    num_blocks: int
    kv_cache_tensors: list[KVCacheTensor]
    kv_cache_groups: list[KVCacheGroupSpec]
    kv_cache_layout: str | None = None
    hash_block_size: int | None = None
```

`KVCacheTensor` 用统一物理寻址公式刻画每层每个物理块在设备缓冲中的位置：第 `layer_index` 个层成员的第 `block_id` 个物理块页首字节偏移为 `offset + layer_index * layer_stride + block_id * block_stride`。在支持跨组共享块池的 packed 布局下，由于任意 `block_id` 在同一时刻只归属一个缓存组，不同缓存组的 `KVCacheTensor` 可以指向同一底层设备内存分配中的重叠区间。

### 2. 跨进程规格收集、规划、张量绑定与引擎就绪流水线 {#startup-kv-planning}

放大 `EngineCore._initialize_kv_caches()`（`vllm/v1/engine/core.py:258–423`）以及随后的调度器构建与服务就绪收尾，状态层与执行图经由 Worker、EngineCore 和 Frontend 之间的六阶段协同完成闭环：

```mermaid
sequenceDiagram
    participant Mod as "模块树子模块<br/>(AttentionLayerBase)"
    participant SFC as "static_forward_context"
    participant WK as "Worker / V2 ModelRunner"
    participant EC as "EngineCore + kv_cache_planning"
    participant FE as "Frontend 进程<br/>(API Server)"

    Note over Mod,SFC: 步骤 1：模块构造期自动登记
    Mod->>SFC: 以全局 layer_name 为键注册自身引用

    Note over WK,EC: 步骤 2：规格收集与全局分组
    EC->>WK: RPC get_kv_cache_spec()
    WK->>SFC: 遍历 AttentionLayerBase，调用 get_kv_cache_spec()
    WK-->>EC: 返回 dict[layer_name, KVCacheSpec]
    EC->>EC: 合并多 Rank 规格 → 构建全局 KVCacheGroupSpec

    Note over WK,EC: 步骤 3：显存分析与物理规划
    EC->>WK: RPC determine_available_memory()
    WK-->>EC: Profile 峰值激活与图预算，返回可用 KV 字节数
    EC->>EC: 按预算计算跨 Rank 统一 num_blocks<br/>生成每 Rank 的 KVCacheConfig (含 KVCacheTensor)

    Note over WK,Mod: 步骤 4：张量分配、反向绑定与图候选构建
    EC->>WK: RPC initialize_from_config(kv_cache_config)
    WK->>WK: 初始化 Attention 后端与 BlockTables<br/>ModelCudaGraphManager._init_candidates() 生成图候选表
    WK->>WK: 按 KVCacheTensor 分配设备显存并切分层视图
    WK->>Mod: bind_kv_cache_to_layers() → layer.bind_kv_cache(kv_cache)

    Note over WK,EC: 步骤 5：编译预热与 CUDA Graph 正式捕获
    EC->>WK: RPC compile_or_warm_up_model()
    WK->>WK: torch.compile 尺寸预热与算子预热<br/>capture_model() → cudagraph_manager.capture()

    Note over EC,FE: 步骤 6：调度器构建、READY 握手与服务接流
    EC->>EC: 用最终 KVCacheConfig 初始化 Scheduler 与 BlockPool
    EC-->>FE: 发送 READY 握手信号并进入 run_busy_loop()
    FE->>FE: build_and_serve() 初始化路由并开始处理 HTTP 请求
```

各步骤对应的源码调用链与扩展点如下：

```text
[步骤 1] 模块构造期静态登记（发生于第二章步骤 1）
  └─ 各 AttentionLayerBase.__init__()
       └─ 写入 vllm_config.compilation_config.static_forward_context[layer_name] = self

EngineCore._initialize_kv_caches(vllm_config)               # vllm/v1/engine/core.py:258–423
  │
  │  [步骤 2] 规格收集与逻辑分组                             ◀── 扩展点 I：AttentionLayerBase.get_kv_cache_spec() 与 KVCacheConfigBuilder
  ├─ kv_cache_specs = model_executor.get_kv_cache_specs()
  │    └─ Worker: get_kv_cache_spec()
  │         └─ 遍历 static_forward_context 中的 AttentionLayerBase，跳过非持有者（返回 None 或 kv_sharing_target_layer_name）
  ├─ resolve_kv_cache_layout(...)                           # vllm/v1/attention/backends/utils.py
  ├─ get_global_kv_cache_groups(...)                        # vllm/v1/core/kv_cache_planning.py
  │    ├─ 合并跨 TP/PP rank 同名规格并断言一致，校验 KVCacheSpecRegistry
  │    ├─ get_kv_cache_groups_from_builder() → DefaultKVCacheConfigBuilder.get_kv_cache_groups()
  │    │    ├─ 兼容判定：UniformTypeKVCacheSpecs.is_uniform_type() 校对 block_size、dcp_sharded、管理族与窗口参数
  │    │    └─ 布局成组：按 uniform / packed / uniform-page 规则决定各组最终成员与拆分数量
  │    └─ 仅在显式设置 disable_hybrid_kv_cache_manager 时调用 unify_hybrid_kv_cache_specs() 强行统一
  │
  │  [步骤 3] 显存预算分析与统一块数规划
  ├─ available_gpu_memory = model_executor.determine_available_memory()
  │    └─ Worker：执行前向显存 profiling（含图显存试估），扣除权重、峰值激活与 CUDA Graph 预留开销，返回可用字节数
  ├─ kv_cache_configs = get_kv_cache_configs(vllm_config, kv_cache_specs, available_gpu_memory, global_kv_cache_groups)
  │    ├─ 将全局分组投影到各 rank；每 rank 按 (可用 KV 字节数 // 本地物理块字节数) 试算局部 KVCacheConfig
  │    ├─ 取跨相关 Worker 的最小 num_blocks 作为统一块数，并对容量更大的 rank 重建布局确保 offset 与 stride 准确匹配
  │    └─ 若开启自动上下文长度适配并缩短了 max_model_len，则通过 collective_rpc("update_max_model_len") 同步回各 Worker
  ├─ scheduler_kv_cache_config = generate_scheduler_kv_cache_config(kv_cache_configs) # vllm/v1/core/kv_cache_utils.py
  │    └─ 校验各 rank 块数一致，深拷贝 worker 0 配置并将 UniformTypeKVCacheSpecs 替换为代表层规格，供调度侧使用
  │
  │  [步骤 4] 物理显存分配、张量绑定与 CUDA Graph 候选构建
  ├─ model_executor.initialize_from_config(kv_cache_configs)
  │    └─ Worker.initialize_from_config(kv_cache_config) → GPUModelRunner.initialize_kv_cache(kv_cache_config)
  │         ├─ init_attn_backend(...)                       # 构建 attn_groups 并汇总后端图支持能力 attn_cg_support
  │         ├─ BlockTables(...)                             # 分配各缓存组的运行期块表容器
  │         ├─ resolve_cudagraph_mode_and_sizes(...)        # 结合后端能力与 cudagraph_capture_sizes 确定模式与捕获尺寸
  │         │    └─ ModelCudaGraphManager(...) → _init_candidates()  # 生成 FULL / PIECEWISE 候选描述符与运行期匹配表
  │         └─ init_kv_cache(...)                           # vllm/v1/worker/gpu/attn_utils.py
  │              ├─ allocate_kv_cache(...)：分配底层显存，按 KVCacheTensor 的 offset / layer_stride / block_stride 切分各层张量
  │              ├─ map_kv_caches_to_kernel_blocks(...)：按注意力后端内核块粒度整理访问视图
  │              └─ bind_kv_cache_to_layers(...)            # vllm/v1/worker/utils.py
  │                   └─ 按 layer_name 查找 static_forward_context，调用 layer.bind_kv_cache(kv_cache)
  │
  │  [步骤 5] 编译预热与 CUDA Graph 正式捕获
  └─ model_executor.compile_or_warm_up_model()              # vllm/v1/worker/gpu_worker.py
       └─ Worker.compile_or_warm_up_model() → _compile_or_warm_up_model()
            ├─ torch.compile 尺寸预热（_dummy_run()）与算子预热（kernel_warmup() / warmup_kernels()）
            └─ 非 enforce_eager 时：GPUModelRunner.capture_model() → cudagraph_manager.capture(...)
                 └─ 基于已绑定真实 KV Cache 与可复用输入缓冲区按候选表捕获，置 _graphs_captured = True

[步骤 6] 调度器构建、READY 握手与 HTTP 服务接流
  ├─ EngineCore.__init__()：用返回的 scheduler_kv_cache_config 初始化 Scheduler（KVCacheManager / HybridKVCacheCoordinator / BlockPool）并执行 freeze_gc_heap()
  ├─ EngineCoreProc：向 Frontend 发送 {"status": "READY", ...} 握手消息，随后进入 run_busy_loop()
  └─ Frontend：收到 READY 后执行 build_and_serve()，完成 FastAPI 路由与 OpenAI Serving 初始化并开始处理 HTTP 请求
```

步骤 2–3 的规划引擎包含三项直接影响显存利用率与跨卡一致性的核心权衡：

- **兼容性与布局拆分分离（步骤 2）**：`UniformTypeKVCacheSpecs.is_uniform_type()` 判断一组层缓存能否共用同一张块表与同一套增删规则（要求 `block_size`、`dcp_sharded`、管理族及滑窗参数一致，但允许成员拥有不同的 `tokens_per_state` 与页面字节大小）；随后 packed 规划器再根据每组总页宽与对齐约束决定是否拆分，例如把 40 层 SWA 拆成两组以平衡单块宽度。
- **共享块池 packed 布局下的统一物理块大小与空余权衡（步骤 3）**：在共享块池 packed 混合布局路径中，各缓存组共用同一个 `BlockPool`，Worker 为不同组建立指向同一底层设备缓冲区的重叠张量视图，单个物理块的字节容量取所有共享组页面总宽度（含对齐）的最大值。统一尺寸使各组可以按运行期实际工作负载动态借还空闲块，无需静态切死各组容量；代价是页面较窄的组借用物理块时会留下未使用的内部空余字节，该块归还前仅服务于当前持有组（单组均质模型不存在组间宽度差，也无此类内部空余；其他平台或非 packed 混合布局按各自 `KVCacheConfigBuilder` 规则决定页宽与张量切分）。
- **显存预算与多 Worker 最小块数对齐（步骤 3）**：默认路径以 `GPU 总显存 × gpu_memory_utilization` 扣除试运行测得的模型权重、峰值激活、算子工作区及启用的 CUDA Graph 预留开销，得到各卡可用 KV 字节数（显式配置 `kv_cache_memory_bytes` 时直接采用指定值）。在 TP/PP 等多 Worker 协同实例中，每个 Worker 先独立算得本地可容纳块数，规划器取全员最小值作为统一 `num_blocks` 并重建较大容量 Worker 的张量布局。这样运行期 Scheduler 只需广播同一整数 `block_id`，各 Worker 即在本地 GPU 显存中定位对应的分片或本 PP 阶段层页面。

步骤 4–6 衔接了“缓存就绪”与“服务就绪”，其中两项机制直接影响运行期延迟与排障观测：

- **CUDA Graph 两阶段准备与编译预热**：为消除运行期逐算子下发的 CPU 调度开销，V2 `GPUModelRunner` 将 CUDA Graph 准备拆为紧邻缓存绑定的两个阶段。第一阶段位于步骤 4 的 `initialize_kv_cache()` 中：建立注意力后端与块表后，`resolve_cudagraph_mode_and_sizes()` 结合 `cudagraph_capture_sizes` 与注意力后端能力确定最终模式和捕获尺寸，构造 `ModelCudaGraphManager` 并在 `_init_candidates()` 中生成待捕获的描述符与运行时匹配候选表（例如面向 Decode 的 `FULL` 整图候选，以及面向 Prefill 或混合批次的 `PIECEWISE` 分段图候选）。第二阶段位于步骤 5 的 `Worker.compile_or_warm_up_model()`：先完成 `torch.compile` 尺寸预热和内核预热，再调用 `GPUModelRunner.capture_model()` → `cudagraph_manager.capture()`，使用已加载模型、已绑定的真实 KV Cache 张量与可复用输入缓冲区，按候选描述符组织模拟批次完成预热与正式捕获（区别于步骤 3 profiling 阶段为估算显存进行的试捕获），最后置 `_graphs_captured = True`；运行期每个批次如何匹配候选并执行回放见[Worker 与 ModelRunner 篇第一章]({% link _drafts/vllm_v1_worker_model_runner.md %}#worker-state-dispatch)。
- **调度器构建、`READY` 握手与服务接流边界**：`_initialize_kv_caches()` 返回最终 `scheduler_kv_cache_config` 后，`EngineCore.__init__()` 据此构建 `Scheduler` 及其内部的 `KVCacheManager`、`HybridKVCacheCoordinator`、各组管理器与共享 `BlockPool`（详见[KV Cache 管理与核心算法篇第一章]({% link _drafts/vllm_v1_kv_cache_internals.md %}#kv-runtime-objects)），再由 `EngineCoreProc` 向 Frontend 发送 `READY` 信号并进入 `run_busy_loop()`。Frontend 收到 `READY` 后在 `build_and_serve()` 中完成 FastAPI 路由与 OpenAI Serving 状态初始化，正式在监听 socket 上处理请求。由于监听 socket 在 `run_server()` 早期即可完成绑定，排查启动卡顿或健康检查状态时应区分“端口绑定”“EngineCore `READY`”与“HTTP 请求处理开始”三个时间点。

### 3. 实例追踪：DeepSeek-V4.1-Flash-1017 的状态申报、绑定与服务就绪

沿着步骤 1–6 追踪 Flash 的 40 层主干（不计投机草稿层，记每层注意力前缀为 `P_i = language_model.model.layers.{i}.attn`）：

#### 步骤 1 与步骤 2（扩展点 I）：87 个注册模块与 51 份 `KVCacheSpec` 账本

第二章步骤 1 构造完 40 层模块树后，共有 **87 个** `AttentionLayerBase` 实例登记在 `static_forward_context` 中。进入第三章步骤 2，Worker 遍历这 87 个模块并调用 `get_kv_cache_spec()`，过滤掉 36 个非 KV 源层的 `DeepseekV4Attention`（返回 `None`），最终向 EngineCore 精确申报出 **51 份** `KVCacheSpec`：

| 申报模块类 | `static_forward_context` 键名 | 注册数 → 申报数 | 申报的 `KVCacheSpec` 子类 | 关键规格字段与职责 |
| --- | --- | --- | --- | --- |
| `DeepseekV4SWACache` | `P_0.swa_cache` … `P_39.swa_cache` | `40 → 40` | `SlidingWindowMLASpec` | 每层独立滑窗缓存；`sliding_window=128`、`block_size=32`、`head_size=512`、`num_kv_heads=1`、`tokens_per_state=1` |
| `DeepseekV4Attention` | `P_0` … `P_39`（仅 `P_2, P_8, P_14, P_20` 非空） | `40 → 4` | `MLAAttentionSpec` | 主压缩长历史缓存；`head_size=512`、`num_kv_heads=1`、`tokens_per_state` 依次为 `2, 2, 2, 1`、`block_size` 取运行 `CacheConfig` |
| `DeepseekV4IndexerCache` | `P_2.indexer.k_cache`、`P_8.…`、`P_14.…`、`P_20.…` | `4 → 4` | `MLAAttentionSpec` | 稀疏索引 K 缓存；`dtype=uint8`、`tokens_per_state` 依次为 `2, 2, 2, 1`；默认 FP8 物理 `head_size=132` B（128 B 数据 + 4 B scale），MXFP4 为 `68` B |
| `CompressorStateCache` | `P_2.compressor.state_cache`、`P_8.…`、`P_14.…` | `3 → 3` | `CircularBufferSpec` | ratio-2 压缩器工作环；`head_size=1024`（512 KV + 512 score）、`dtype=float32`、每请求一块（无投机或投机步数 $$\le 6$$ 时容量 8 行 = 32 KiB），不参与前缀缓存 |

这份账本集中体现了两项架构解耦：

- **8 个 Indexer 实例对应 4 份 Indexer K 缓存**：层 2、8、14、20、24、28、32、36 均构造了 Indexer，后四层（24/28/32/36）在构造期直接持有了第 20 层的 `DeepseekV4IndexerCache` 引用，因此全模型仅有 4 个 `DeepseekV4IndexerCache` 实例登记注册表并申报 4 份 Indexer K 规格。
- **语义维度与设备物理布局相互独立**：第一章 `ModelArchitectureConfig` 报告的 `head_size=512` 和 Indexer 的逻辑维度 128 属于模型语义层；每条缓存记录在设备显存中占据的字节宽、`dtype` 与页对齐方式由 Worker 选定的注意力后端（SM100 FlashMLA Mega / FlashMLA / FlashInfer）和 `kv_cache_dtype` 决定，与 checkpoint 权重精度解耦（NVIDIA 分支各后端的 packed / plain 记录宽度与页字节复算明细见下方步骤 3 折叠表）。

若开启 DSpark 投机解码，3 个草稿解码阶段会额外在 `static_forward_context` 中注册并申报 3 份草稿 `SlidingWindowMLASpec`，与上述 51 份主干规格一并进入全局规划。

#### 步骤 3（规划落位）：Flash 四组物理布局与统一物理块步幅 {#startup-flash-four-groups}

为了在全系列中复用同一组确定性数值，固定如下规划场景：仅使用 40 层主干、关闭投机解码、`PP=PCP=DCP=1`、开启混合缓存管理（hybrid）、前缀缓存与 SWA bounded replay；主缓存逻辑块跨度 `block_size=256`，SWA 逻辑块跨度 `32`、滑动窗口 `128`；采用 **SM100 上的 NVIDIA FlashMLA MXFP8 packed 路径**（主缓存格式 `fp8_ds_mla`，索引 K 为 FP8，布局 `BLHNC`，V2 `GPUModelRunner`；若切换硬件、后端、dtype 或开启投机，规划结果会随之重算）。

在此场景下，例如第 2 层主 latent 声明 `MLAAttentionSpec(block_size=256, num_kv_heads=1, head_size=512, dtype=torch.uint8, tokens_per_state=2, state_content_bytes=528, alignment=512)`。进入步骤 3，经 `UniformTypeKVCacheSpecs` 兼容性检验与 SM100 packed 规划器分组，51 份规格归入 4 个共享块表的缓存组（全系列简称 `G0`–`G3`）：

| 组简称 | 包含的层缓存成员 | 逻辑块跨度 | 单组页面总宽 | Scheduler 看到的代表规格 |
| --- | --- | --- | --- | --- |
| `G0` | 20 个偶数层的 SWA（`.swa_cache`） | 32 Token | 337,920 B | `SlidingWindowMLASpec` |
| `G1` | 20 个奇数层的 SWA（`.swa_cache`） | 32 Token | 337,920 B | `SlidingWindowMLASpec` |
| `G2` | 源层 `2/8/14/20` 的 4 份主 latent + 4 份索引 K | 256 Token | 422,400 B | `MLAAttentionSpec` |
| `G3` | 源层 `2/8/14` 的 3 份压缩器工作环 | 8 工作行/请求 | 98,304 B | `CircularBufferSpec` |

四组页面总宽的最大值为 `G2` 的 **422,400 B（412.5 KiB）**，满足 512 B 对齐后即成为本场景的统一物理块步幅 `block_stride`。当一个物理块借给 `G0`/`G1` 时内部空余 84,480 B，借给 `G3` 时内部空余 324,096 B。若结合 `determine_available_memory()` 的显存预算规划出 `num_blocks=1024`，底层显存共分配 412.5 MiB，其中 `block_id=0` 保留给 `null_block`，其余 1023 块进入运行期空闲队列。

<details markdown="1">
<summary>页面字节明细、不同后端记录宽度对照与物理块地址复算表</summary>

本场景下所有层缓存均为单 KV 头槽（`num_kv_heads=1`）。主 latent 的 528 B 包含 512 B E4M3 数据与 16 B scales；FP8 索引 K 的 132 B 包含 128 B 数据与 4 B scale；环形工作行宽 1024 个 FP32（`2 × head_dim`，分别存 KV 与 score），行数取 `max(8, next_power_of_two(num_speculative_tokens + 2))`，无投机时为 8。

| 层缓存 | 每逻辑块内容 | 单页大小 | 所属组与 `KVCacheTensor` 偏移（`block_stride=422,400`） |
| --- | --- | --- | --- |
| 每层 SWA（40 层） | 32 条 × 528 B | 16,896 B | `G0`/`G1` 各 1 个张量描述：`offset=0`、`layer_stride=16,896` |
| `2/8/14` 层主 latent | 128 条 × 528 B | 67,584 B | `G2` 描述 1：`offset=0`、`layer_stride=67,584` |
| `2/8/14` 层索引 K | 128 条 × 132 B | 16,896 B | `G2` 描述 2：`offset=202,752`、`layer_stride=16,896` |
| `20` 层主 latent | 256 条 × 528 B | 135,168 B | `G2` 描述 3：`offset=253,440`、`layer_stride=135,168` |
| `20` 层索引 K | 256 条 × 132 B | 33,792 B | `G2` 描述 4：`offset=388,608`、`layer_stride=33,792` |
| `2/8/14` 层压缩器工作环 | 8 行 × 1024 × 4 B | 32,768 B | `G3` 描述：`offset=0`、`layer_stride=32,768` |

某层第 `block_id` 个物理块的页首字节地址为 `offset + layer_index * layer_stride + block_id * block_stride`（`layer_index` 为该描述内成员序号）。例如第 8 层主 latent 为描述 1 的第 1 号成员，块号 `7` 的页首偏移为 `0 + 1 * 67584 + 7 * 422400 = 3,024,384` B。全部 7 个张量描述共享同一底层显存分配，不同组在同一块号上的字节区间重叠，借还互斥保证访问隔离。

**NVIDIA 分支下不同后端与缓存格式的物理记录宽度对照**：
- **SM100 packed `fp8_ds_mla`**（`uint8` 打包，本固定场景采用）：SWA 与主压缩 KV 均为 `528` B/状态（512 B E4M3 + 16 B scales），页对齐 `512` B；Indexer K 默认 FP8 为 `132` B/状态。
- **SM100 packed `nvfp4_ds_mla`**（`uint8` 打包，SM100 Mega 在 `auto` / 泛 `fp8` 下的偏好格式）：SWA 保持 `528` B/状态，主压缩 KV 缩至 `288` B/状态（256 B + 32 B scales），页对齐 `512` B。
- **非 SM100 packed FP8**（`uint8` 打包）：`584` B/状态（448 B FP8 + 64 B BF16 + 7 B scales + 1 B padding），页对齐 `576` B。
- **普通 FlashInfer plain rows**：`auto`/BF16 下为 `bfloat16`、`1024` B/状态；FP8 下为 `float8_e4m3fn`、`512` B/状态，页对齐 `512` B。
- **逻辑块大小与 kernel block 大小**：主压缩与 Indexer 的逻辑 `block_size` 由 `CacheConfig` 与平台规划决定（固定场景取 `256` 原始 Token，ratio-2 下每页容纳 128 条压缩状态）；底层 FlashMLA / Indexer kernel 支持的物理块粒度（SM90 为 64，其余为 128）在步骤 4 通过 `map_kv_caches_to_kernel_blocks()` 视图映射衔接。

</details>

#### 步骤 4：张量绑定与跨层零重复共享

步骤 4 按上述 7 个 `KVCacheTensor` 描述分配底层显存，将切分好的物理张量视图绑定回 51 个持有者模块（各模块在 `bind_kv_cache(kv_cache)` 中保存共享同一底层存储的视图，例如压缩器工作状态通过 `self.kv_cache = kv_cache.squeeze(1)` 将 `[B, 1, N, C]` 压缩为 `[B, N, C]`）。其余 36 个非源消费者层在运行期通过两条直接路径读取源层张量，无需规划器分配重复显存：

- **主压缩 KV 消费者（如第 21、24 层）**：构造期已根据 `kv_source_layer_id` 计算出源层前缀 `compressed_cache_prefix = P_20`；前向执行与元数据构造时，直接从 `static_forward_context[P_20]` 读取第 20 层的 `kv_cache` 张量与源层元数据，而滑窗计算继续访问本层独立绑定的 `.swa_cache`。
- **非持有型 Indexer（第 24、28、32、36 层）**：构造期已直接持有第 20 层的 `DeepseekV4IndexerCache` 模块引用；前向打分算子直接从该引用读取第 20 层已绑定的 index K 张量。

这一模型内显式共享机制有明确的并行边界：消费者与其 KV 源层、Indexer K 源层必须位于同一流水线并行（PP）rank 的 `static_forward_context` 中（若跨 PP 切分导致源层不在本 rank，构造期会直接抛出 `NotImplementedError`），区别于框架提供的通用 `kv_sharing_target_layer_name` 路径。

#### 步骤 5 与步骤 6：图捕获、调度器初始化与服务就绪

完成 51 个持有者模块的显存绑定与 `BlockTables`、`ModelCudaGraphManager` 候选表构建后，Flash 沿步骤 5–6 完成最终就绪：

- **步骤 5（编译预热与图捕获）**：`compile_or_warm_up_model()` 对 Flash 主干所选后端（如 SM100 FlashMLA Mega / FlashInfer）与启用时的 DSpark 草稿模型执行算子预热，并在 `capture_model()` → `cudagraph_manager.capture()` 中基于真实绑定的 4 组 KV Cache 张量，按步骤 4 依据配置与后端能力确定的模式与尺寸表完成对应候选图（`FULL` / `PIECEWISE`）捕获，置 `_graphs_captured = True`。
- **步骤 6（调度器构建与开放接流）**：`EngineCore` 以 4 组 `scheduler_kv_cache_config` 实例化 `Scheduler`、`HybridKVCacheCoordinator`、各组缓存管理器与共享 `BlockPool`，冻结启动堆后向 Frontend 发送 `READY` 并进入 `run_busy_loop()`；Frontend 随后在 `build_and_serve()` 中完成路由初始化并接受 HTTP 请求。

> **与标准模型的对照**：一个 32 层的标准 Llama 模型在步骤 1 只向 `static_forward_context` 注册 32 个 `Attention` 实例，步骤 2 收集出 32 份完全相同的 `FullAttentionSpec`，步骤 3 全部归入唯一的 1 个 `KVCacheGroupSpec`（无组间物理块宽度差异和内部空余），步骤 4–6 完成单组块池绑定、按配置捕获对应候选图以及单组调度器就绪。

至此，**模型的配置视图、计算模块树、KV Cache 显存池、执行图与调度器全部就绪**。

---

## 四、架构设计总结：vLLM 模型扩展的分层分发体系

回顾整个启动流程，vLLM 支撑高度异构模型的核心架构思想在于**按生命周期切分职责，在每一层只暴露最小必要契约**。新模型引入独特设计时，开发者按差异所在的层次接入对应扩展点，避免将特化逻辑堆入 `ModelRegistry` 或在引擎主循环中按模型名分支：

| 新模型引入的差异类型 | 对应的 vLLM 扩展点（对应文中编号） | 引擎通用层看到的抽象 | DeepSeek-V4.1-Flash-1017 实例 |
| --- | --- | --- | --- |
| Checkpoint JSON 嵌套结构或字段命名差异 | `HFConfigParser` + `_CONFIG_REGISTRY`（扩展点 A） | 标准 `PreTrainedConfig` 对象 | `DeepseekV41Config` 扁平化 `text_config`/`vision_config` 并提升 `expert_dtype` |
| 通用架构指标推导规则特化（如 MLA、异构层维度） | `MODEL_ARCH_CONFIG_CONVERTORS`（扩展点 B） | 统一的 `ModelArchitectureConfig` 与 `ModelConfig.get_*()` | 复用基类 MLA 识别逻辑，直接取显式 `head_dim=512` 与 YaRN 长度 `1048576` |
| 模型类选择、平台隔离与跨模型能力声明 | `ModelRegistry`（扩展点 C / E）与协议 Mixin | `VllmModelForTextGeneration`、`SupportsMultiModal`、`SupportsPP`、`SupportsEagle3` 等接口 | `DeepseekV41ForCausalLM` 与 `DSparkV41DraftModel`；包入口按 ROCm/CUDA 隔离实现 |
| 改写量化标识，或联合多子配置探测平台特性 | `MODELS_CONFIG_MAP` 两阶段钩子（扩展点 D1 / D2） | 校验完成的 `ModelConfig` 与 `VllmConfig` | 改写 `fp8` → `deepseek_v4_fp8`；在 SM100 上自动启用 `indexer_sparse_logits` |
| 分词、对话渲染、多模态预处理、混合量化 | `TokenizerRegistry`、`RENDERER_REGISTRY`、`MULTIMODAL_REGISTRY`、`QUANTIZATION_METHODS` | 统一的 Tokenizer/Renderer/Processor 与 `QuantMethod` 抽象 | `DeepseekV41Tokenizer`、`DeepseekV41Renderer`、`DeepseekV4VLMultiModalProcessor`、`DeepseekV4FP8Config` |
| 逐层计算图、非均质子模块、权重重映射、层间引用、草稿模型 | 模型类层工厂、`make_layers()`、`WeightsMapper`、`AutoWeightsLoader`、独立 `Speculator`（扩展点 F / G / H） | 透明的 `nn.Module` 与 `forward()` 调用 | 40 层非均质拓扑、跨层复用第 20 层 KV/Indexer K、mHC、Engram、过滤 `mtp.*`、独立 DSpark 草稿 |
| 新的推理状态粒度、压缩比、环形缓冲、分组策略或物理量化布局 | `AttentionLayerBase` + `KVCacheSpec` 子类 + `KVCacheConfigBuilder` + Attention 后端（扩展点 I） | `dict[str, KVCacheSpec]` → `KVCacheConfig` | 4 类 51 份规格经 SM100 packed 规划归入 `G0`–`G3` 四组，统一物理块步幅 `422,400 B` |
| 新的缓存回收策略、前缀复用约束或请求推进语义 | `KVCacheManager`、`SingleTypeKVCacheManager` 与 `Scheduler` | 块分配、前缀哈希与状态步进契约 | `tokens_per_state`、SWA bounded replay 与非前缀复用的 `CircularBufferSpec` 管理器 |

顺着这张分层表自上而下，vLLM 的架构边界清晰可见：

- **可留在模型模块树内部的差异完全内聚**：如 Flash 的 `kv_source_layer_ids`、`hc_mult=4` 与 Engram 查表，引擎配置与调度层保持零感知。
- **影响跨组件协作的差异通过窄接口向上声明**：多模态输入与原始 token 保留通过 `SupportsMultiModal` 与 `requires_raw_input_tokens` 声明，异构缓存需求通过 `KVCacheSpec` 子类向上申报。
- **改变存储分配与回收语义的差异才进入规划器与缓存管理器**：如压缩比 `tokens_per_state`、滑窗淘汰与每请求单块的环形缓冲。

### 系列后续阅读

本文覆盖了从 `vllm serve` 启动到模型配置、模块树与 KV Cache 绑定就绪的完整建立过程。运行期链路按产物交接顺序展开于以下几篇：

- [KV Cache 管理与核心算法]({% link _drafts/vllm_v1_kv_cache_internals.md %})：承接本文规划完成的 4 组 `scheduler_kv_cache_config` 与统一 `num_blocks`，深入运行期逻辑块表寻址、共享 `BlockPool`、自动前缀缓存与 CoW、异构多组协调及分布式块映射。
- [调度器与单步执行闭环]({% link _drafts/vllm_v1_scheduler_kv_cache.md %})：承接 `KVCacheManager` 窄接口，追踪 `Scheduler.schedule()` / `update_from_output()` 单步预算分配、Flash 运行切片、异步调度、抢占与外部 KV 接入。
- [Worker 与 ModelRunner]({% link _drafts/vllm_v1_worker_model_runner.md %})：承接本文加载好的模块树与已绑定张量以及调度器产出的 `SchedulerOutput`，追踪 V2 Runner 如何同步块表、执行块清零/CoW、跑完 Flash 40 层前向并异步回传采样结果。
- [外部 KV 传输、PD 分离与分层卸载]({% link _drafts/vllm_v1_kv_connector_pd_offload.md %})：横向展开 KV Cache 跨越单实例 GPU 显存边界后的 Connector 协议、NIXL PD 分离与多级分层卸载。
- [请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})：站在端到端视角，将 Frontend、EngineCore、Scheduler 与 Worker 串回一次完整的流式生成链路。

### 源码导航

| 主题 | 固定基线（`0c81a0371`）中的关键入口 |
| --- | --- |
| CLI 入口与配置生成 | `vllm/entrypoints/cli/serve.py::ServeSubcommand.cmd()`；`vllm/entrypoints/launchers/api_server/entry.py`；`vllm/engine/arg_utils.py::create_engine_config()` |
| 跨进程启动与配置传递 | `vllm/v1/engine/async_llm.py`；`vllm/v1/engine/utils.py::CoreEngineProcManager`；`vllm/v1/executor/multiproc_executor.py`；`vllm/transformers_utils/config.py`（`VllmConfig` reducer） |
| 配置抽象与钩子 | `vllm/config/model.py::ModelConfig`；`vllm/config/model_arch.py::ModelArchitectureConfig`；`vllm/config/vllm.py::VllmConfig`；`vllm/model_executor/models/config.py::DeepseekV4ForCausalLMConfig` |
| HF 配置与架构归一化 | `vllm/transformers_utils/config.py::HFConfigParser`；`vllm/transformers_utils/configs/deepseek_v41.py::DeepseekV41Config`；`vllm/transformers_utils/model_arch_config_convertor.py` |
| 模型注册、协议与加载 | `vllm/model_executor/models/registry.py::_ModelRegistry`；`vllm/model_executor/models/{interfaces_base,interfaces,utils}.py`；`vllm/model_executor/model_loader/{base_loader,utils}.py` |
| Flash 模型树、量化与草稿 | `vllm/models/deepseek_v41/__init__.py`；`vllm/models/deepseek_v41/nvidia/{vl_model,model,dspark}.py`；`vllm/models/deepseek_v41/{attention,compressor,quant_config}.py` |
| 规格收集、规划与张量绑定 | `vllm/v1/worker/gpu/attn_utils.py::{get_kv_cache_spec,init_kv_cache}()`；`vllm/v1/kv_cache_interface.py`（`UniformTypeKVCacheSpecs` 及各类 Spec）；`vllm/v1/engine/core.py::_initialize_kv_caches()`；`vllm/v1/attention/backends/utils.py::resolve_kv_cache_layout()`；`vllm/v1/core/kv_cache_planning.py`；`vllm/v1/core/kv_cache_config_builder.py`；`vllm/v1/core/kv_cache_utils.py::generate_scheduler_kv_cache_config()`；`vllm/v1/worker/utils.py::bind_kv_cache_to_layers()` |
| 设备初始化、编译与图捕获 | `vllm/v1/worker/gpu_worker.py::Worker.{init_device,compile_or_warm_up_model}()`；`vllm/v1/worker/gpu/model_runner.py::{initialize_kv_cache,capture_model}()`；`vllm/v1/worker/gpu/cudagraph_utils.py` |
