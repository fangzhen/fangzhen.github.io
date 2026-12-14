---
layout: post
title: 推理集群调度、KV 感知路由与 PD 编排
tags: llm vllm llm-d sglang architecture distributed-systems routing
date: 2026-12-11
featured: false
invisible: true
---

* TOC
{:toc}

前文围绕单个推理引擎及其紧耦合并行组，依次拆解了请求控制流、显存块池、连续批处理调度、ModelRunner 执行闭环、[外部 KV 传输]({% link _llm/vllm_v1_kv_connector_pd_offload.md %})以及[单引擎分布式并行]({% link _llm/vllm_v1_distributed_single_engine.md %})与[大规模 MoE 跨引擎 DP/Wide-EP]({% link _llm/vllm_v1_distributed_moe.md %})。当推理服务扩展至数十乃至数百副本的集群规模时，工程重心会从单引擎内核上移到网关与集群控制面，集中体现为三类问题：

- **显存前缀状态打破无状态负载均衡假设**：传统 L7 轮询与最小连接数策略忽略各副本显存中沉淀的 KV 前缀，把共享系统提示词或多轮对话历史的请求打散到不同节点，造成大量重复 Prefill 计算，显著拉长首 Token 延迟（TTFT）。
- **单机队列无法承接多租户与过载治理**：请求过早派发至后端引擎局部队列后，网关失去重排、公平隔离与优先级抢占的能力；长上下文请求与低优批任务会挤占高优在线交互的显存与队列预算，进而诱发抢占雪崩。
- **跨阶段解耦需要分布式编排与协议对齐**：将 Prefill 与 Decode 拆分为独立节点池后，集群须按单次请求的缓存命中实况动态决定是否触发分离，协调两阶段选路，并安全可靠地完成 `kv_transfer_params` 交接与长流式响应透传。

本章以通用推理集群调度原理为骨架，在实现层聚焦 Kubernetes Gateway API Inference Extension（GIE）与 **`llm-d-router`**（锁定 `8baa9fa2`，已整合 EPP 控制面、精确 KV 索引库 `pkg/{kvcache,kvevents}` 与边缘 PD 编排 Sidecar `cmd/pd-sidecar`）同 **vLLM**（锁定 `0c81a0371`）的跨语言双端协同，并在遥测采集、KV-Events 索引与 PD 编排处对照 **SGLang**（锁定 `1776e2dc`）的工程取舍。

从架构视角看，整套集群调度体系可以清晰拆解为**先立底座、再走主链路**两个层次：前两节先建立网关分层模型，并交代两条脱离单请求路径持续运转的**后台状态面**（实时负载遥测与全局前缀索引）如何收敛为在线特征视图；随后三节严格沿着一条请求穿越控制面与数据面的真实时间顺序，依次展开**集中流控准入 → KV 感知单池选路 → PD 分离跨池编排与边缘接力**；集群容量建模、延迟预测、弹性扩缩容与压测标定则留待下一章[推理集群容量建模与弹性压测标定]({% link _llm/llm_cluster_capacity_autoscaling_and_benchmarking.md %})专题讨论。

---

## 一、推理集群网关分层与请求流水线 {#cluster-gateway-datalayer}

在深入流控与路由算法之前，先建立整个网关体系的顶层认知：第 1 小节说明传统 L7 负载均衡为何在推理场景下失效，第 2 小节展示云原生推理网关如何切分数据面与控制面的职责边界，第 3 小节则勾勒单条请求在控制面内部依次经过的五个抽象阶段。

### 1. 传统 L7 负载均衡的失效机理

常规 Web 微服务的负载均衡建立在三项隐含假设之上：单次请求耗时相近、后端副本无状态可任意互换、活跃连接数与瞬时算力压力正相关。LLM 在线推理在每一项上都呈现出截然不同的物理特征：

| 维度 | 常规 Web 微服务 | LLM 在线推理集群 | 传统 L7 策略（RR / Least-Conn）的后果 |
| --- | --- | --- | --- |
| **单请求算力跨度** | 同接口耗时方差小 | 输入 100 Token 与 64K Token 的 Prefill 算力相差数百倍，输出长度呈长尾分布 | 两个副本同为 10 条连接，其中一台可能正在重算长上下文并濒临显存打满 |
| **后端状态亲和性** | 无状态，任意副本等价 | 副本显存驻留大量前缀 KV Cache，命中与未命中的 TTFT 相差一个数量级 | 轮询把多轮对话与热点提示词分散到 $$N$$ 台副本，前缀命中率按 $$1/N$$ 坍缩 |
| **资源约束维度** | 主要是 CPU 与线程池并发 | 受计算吞吐、HBM 带宽、KV 显存块容量与单步 Token 预算四重约束 | 仅看连接数无法感知 KV 水位逼近引发的抢占（Preemption）雪崩 |
| **连接生命周期** | 短连接，快进快出 | SSE 长流式连接持续数秒至数十分钟，取消与超时成本高 | 过载后请求在网关与引擎两层堆积，客户端超时后仍产生无效计算 |

在[大规模 MoE 分布式并行篇]({% link _llm/vllm_v1_distributed_moe.md %}#moe-dp-lockstep)中，vLLM 内置的 `DPLBAsyncMPClient` 利用 `(waiting, running, kv_cache_usage)` 组合指标实现单套 DP 集群内部选路。当服务扩展至跨独立副本、异构 PD 池、全局精确前缀索引与多租户优先级治理时，选路与流控需要上收至独立的**推理感知网关控制面**。

### 2. 数据面与控制面分层架构

大规模推理网关的核心设计原则是**“数据面轻量化、控制面状态化、跨池接力边缘化”**：
- **数据面代理专注长流式透传**：Envoy Gateway / Istio 负责 TLS 终止与 SSE 长连接转发，通过标准 `ext-proc` 双向 gRPC 流向控制面询问选路结果，自身保持无状态。
- **控制面 EPP 集中维护集群视图与决策**：`llm-d-router` 的 EPP（Endpoint Picker）在后台汇总各副本负载与前缀缓存分布，在单次请求接入时完成流控排队与目标选路，并将选中的 Pod 地址与路由头写回 Envoy。
- **边缘 Sidecar 接管跨池 PD 接力**：选路完成后 EPP 立即退出数据路径；若请求需要 PD 分离，由目标 Decode Pod 旁的轻量 `pd-sidecar` 代理向 Prefill Pod 发起首阶段请求并把最终结果透传给本机 Decode 实例，避免中心网关背负海量长连接状态。

这套体系横跨上游 Kubernetes 标准、外部代理与 `llm-d` 自研组件，各层职责边界如下：

| 层次与归属 | 核心组件 / API | 职责边界与集成关系 |
| --- | --- | --- |
| **外部数据面代理**（非 `llm-d` 代码） | Envoy Gateway / Istio / AgentGateway（亦支持 Standalone Envoy） | 承担客户端 TLS 终止、`HTTPRoute` 转发与 HTTP/SSE 长流式连接透传；通过 Envoy `ext-proc`（`FULL_DUPLEX_STREAMED`）回调控制面 EPP |
| **上游 K8s 推理标准**（GIE，`sigs.k8s.io/gateway-api-inference-extension`） | `InferencePool` CRD、Endpoint Picker Protocol | 扩展 Kubernetes Gateway API：将同模型、带 `llm-d.ai/role` 角色标签的 Pod 聚合为逻辑后端池，并定义代理与 EPP 间的通信契约 |
| **`llm-d` 控制面核心**（`llm-d-router`，锁定 `8baa9fa2`） | EPP（`cmd/epp`）+ `InferenceObjective` / `InferenceModelRewrite` CRD（`apix/`） | 消费 `InferencePool` 与请求管理 CRD，在 `ext-proc` 回调中完成流控、遥测、多 Profile 选路与响应观测，将目标地址写入 Envoy 动态元数据 `envoy.lb.x-gateway-destination-endpoint` 与对应请求头 |
| **`llm-d` 精确 KV 索引**（嵌入 EPP 进程内） | `kvcache` / `kvevents`（`llm-d-router/pkg/{kvcache,kvevents}`） | 嵌入 EPP 进程内，订阅后端引擎 ZMQ KV-Events 维护全局前缀块驻留索引，向调度器提供实时前缀命中特征 |
| **`llm-d` 边缘 PD 编排**（数据面 Sidecar） | Disaggregation Sidecar（`llm-d-router/cmd/pd-sidecar`、`pkg/sidecar/`） | 部署在 Decode Pod 内的轻量反向代理容器，截获带 Prefill 路由头的请求，在数据面边缘完成 P→D 两阶段接力与流式透传 |
| **推理执行层**（后端引擎） | vLLM / SGLang Pods（`role=prefill` / `decode` / `prefill-decode`） | 执行模型前向计算与跨池 RDMA KV 传输，向控制面暴露 Prometheus `/metrics` 与 ZMQ KV-Events |

下图展示整套系统的控制流、数据流与后台状态同步关系：在线请求沿 **`① → ② → ③ → ④ → ⑤`** 完成控制面选路与数据面转发，流式 Token 沿数据面原路返回；后端引擎的指标抓取与 KV 事件同步则在控制面后台异步持续运行。

```d2
grid-columns: 1
vertical-gap: 110

dataplane: 在线请求数据面（主路径 ① → ④ → ⑤，流式 SSE 原路返回） {
  class: group
  label.near: top-left
  grid-rows: 1
  horizontal-gap: 170

  client: 客户端\nOpenAI API / SSE {class: endpoint}
  proxy: L7 数据面代理（外部）\nEnvoy Gateway / Istio\nHTTPRoute → InferencePool {class: stage}
  decode: Decode Pod (role=decode)\nPD Sidecar + vLLM Consumer {class: stage}
  prefill: Prefill Pod (role=prefill)\nvLLM Producer {class: stage}

  client -> proxy: "① 发送请求" {class: edge-label}
  proxy -> decode: "④ 转发\n(附 Prefill 头)" {class: edge-label}
  decode -> prefill: "⑤ 触发 Prefill\n+ RDMA 拉取 KV" {class: edge-label}
}

controlplane: 控制面 · llm-d-router (EPP) 与 Kubernetes CRD {
  class: group
  label.near: bottom-left
  grid-rows: 1
  horizontal-gap: 170

  crd: K8s 推理资源 CRD\nInferencePool (GIE)\nInferenceObjective (llm-d-router) {class: endpoint}
  epp_pipe: EPP 在线主链路\n流控准入 → 特征注入\n→ 调度编排 {class: rank}
  epp_state: 后台状态底座\nDataLayer 负载遥测\n+ KV-Events 前缀索引 {class: stage}

  crd -> epp_pipe: "池配置与\n优先级策略" {
    class: edge-label
    style.stroke-dash: 3
  }
  epp_state -> epp_pipe: "实时负载与\n前缀命中视图" {class: edge-label}
}

dataplane.proxy <-> controlplane.epp_pipe: "② ext-proc 请求回调\n③ 返回目标 Pod + Prefill 头" {class: edge-label}
dataplane.decode -> controlplane.epp_state: "后台状态面 A：/metrics 遥测" {
  class: edge-label
  style.stroke-dash: 4
}
dataplane.prefill -> controlplane.epp_state: "后台状态面 B：ZMQ KV-Events" {
  class: edge-label
  style.stroke-dash: 4
}
```

### 3. 请求在网关中的流转阶段与工程契约

当 Envoy 通过 `ext-proc` 将一条推理请求回调给 EPP 后，控制面由 `handlers.StreamingServer`、`requestcontrol.Director` 与 `scheduling.Scheduler` 串联起一条清晰的**五阶段流水线**：

1. **接入清洗与身份解析**：校验请求体上限、剥离客户端伪造的内部路由头与 `kv_transfer_params` 字段，应用 `InferenceModelRewrite`，并从 `InferenceObjective` 与上游可信请求头解析出业务优先级和租户标识。
2. **集中流控准入**：依据后台负载视图判定集群饱和度；负载未超限时直接放行，进入过载区间则在网关队列内按优先级与租户公平策略排队，必要时触发限流或驱逐低优在途请求（详见第三节）。
3. **请求级状态特征注入**：对当前候选端点创建请求局部视图，运行两阶段 `DataProducer`（支持独立超时隔离），完成分词、全局前缀索引查询、在途负载补偿与准入校验（详见第二节第 3 小节）。
4. **调度选路与跨池编排**：`Scheduler` 驱动单池多目标选路（`Filter → Scorer → Picker`，详见第四节）；若集群启用 PD 分离，由外层 `ProfileHandler` 迭代调用单池选路，动态决定是否拆分 Prefill 与 Decode 节点并写入路由头（详见第五节）。
5. **边缘转发与终帧清理**：EPP 将选定端点回写给 Envoy 随即退出数据转发路径；响应流经 Envoy 返回时，EPP 异步观测非终帧并在流结束（或客户端中途断连）时同步释放本请求占用的在途负载、乐观前缀条目与流控租约。

为了在高并发下兼顾可扩展性与状态严格一致，这条流水线内置了三项贯穿全链路的基础工程契约：
- **插件依赖 DAG 与作用域隔离**：启动期 `Config.OrderPlugins()`（`pkg/epp/requestcontrol/request_control_config.go`）依据插件声明的 `Produces()` / `Consumes()` 键拓扑排序；运行时经 `datalayer.ScopeInvocation()` 限制插件仅读写自身声明的键。任一 `DataProducer` 超时或报错时，将其产出键记入 `missingKeys`，自动跳过下游依赖方而不中断主流程。
- **Copy-on-Write 端点快照**：每条请求进入特征注入前，将全局共享的 `ModelServer` 包装为 `NewEndpointFromSnapshot()`，请求级属性写入全部落在局部叠加层，既避免深拷贝全局状态，也杜绝并发请求间的写冲突。
- **断流清理兜底**：`StreamingServer.Process()` 在 `defer` 中检查若请求已选定目标 Pod 但尚未完成正常收尾，则构造带 `TerminationCause`（`evicted` / `client-disconnect` / `error`）的终帧强制执行收尾回调，保证在途计数与乐观索引严格归零。

<details markdown="1">
<summary>源码调用链：从 ext-proc 入口到 Scheduler 与终帧清理</summary>

```text
StreamingServer.Process(srv)                                         # pkg/epp/handlers/server.go
  ├─ [RequestHeaders] HandleRequestHeaders()                         # pkg/epp/handlers/request.go
  │    ├─ tryRespondLocally()                                        # GET /v1/models 等由 Responder 插件本地响应
  │    └─ 剥离内部路由头、解析 x-llm-d-inference-objective、校验 maxRequestBodySize 与共享 BodyBudget
  ├─ [RequestBody (EndOfStream)] parser.ParseRequest() → Director.HandleRequest()
  │    ├─ 1. sanitizeClientFields()                                  # 过滤未授信客户端伪造的 kv_transfer_params
  │    ├─ 2. modelRewriteIfNeeded() + 解析 InferenceObjective 优先级
  │    ├─ 3. RequestHeaderProcessor.RequestHeader()                  # 按 DAG 顺序执行，可改写 Priority / Tenant
  │    ├─ 4. admissionController.Admit(ctx, reqCtx, priority)        # 进入 FlowControl 队列（可能阻塞等待）
  │    ├─ 5. endpointCandidates.Locate() → NewEndpointFromSnapshot() # 包装为 Copy-on-Write 请求级快照视图
  │    ├─ 6. Phase-1 DataProducer.Produce()                          # 独立 goroutine + 默认 400ms 超时（如 tokenization）
  │    ├─ 7. Screener.Screen()                                       # 各 Screener 对候选集求交集，空集返 503
  │    ├─ 8. Phase-2 DataProducer.Produce()                          # 产出前缀命中、在途负载、预测延迟等特征
  │    ├─ 9. Admitter.Admit()                                        # 顺序校验准入，首个非空错误即拒绝
  │    ├─ 10. Scheduler.Schedule(ctx, req, candidates)               # pkg/epp/scheduling/scheduler.go
  │    │     └─ loop: ProfileHandler.Pick() → SchedulerProfile.Run() # 外层 Profile 迭代调用内层 Filter→Scorer→Picker
  │    │           └─ ProfileHandler.ProcessResults()                # 汇总 PrimaryProfile 与辅助 Profile 结果
  │    └─ 11. prepareRequest() → PreRequest.PreRequest()             # 写目标 Endpoint、DP rank、Prefill 头
  ├─ 回写 Envoy RequestHeaders：x-gateway-destination-endpoint + DynamicMetadata("envoy.lb")
  ├─ [ResponseHeaders] Director.HandleResponseHeader()               # 同步调用 ResponseHeaderProcessor
  └─ [ResponseBody] Director.HandleResponseBody(..., endOfStream)
       ├─ endOfStream == false：投递至每请求异步队列（容量 100），避免阻塞 SSE 转发关键路径
       └─ endOfStream == true ：排空异步队列，同步执行 ResponseBodyProcessor（记用量、回滚缓存、释放负载）
                                （Process() 的 defer 保证客户端中途断流时也强制触发清理）
```

</details>

---

## 二、集群状态底座：实时负载遥测与全局前缀索引 {#cluster-state-foundation}

推理网关要做出高质量的流控与选路决策，关键在于持续感知后端集群的两类实时状态：**哪台副本当前最忙或逼近显存上限（实时负载视图）**，以及**哪台副本的哪层存储中驻留着目标前缀（全局前缀索引）**。

由于这两类状态形态完全不同，系统在后台分别采用**定时拉取（Pull）**与**事件推送（Push）**两条异步链路维护；而异步同步必然存在毫秒级到事件级的观测空窗，因此在线请求进入选路前，还需要一层**在线特征收敛与滞后补偿机制**把两类后台状态对齐为可直接消费的请求级快照。本节三个小节严格对应这三层结构：

| 层次与对应小节 | 回答的核心问题 | 同步机制 | 固有观测空窗 | 向下游交付的信号 |
| --- | --- | --- | --- | --- |
| **实时负载遥测**（第 1 小节） | 哪台副本队列长、KV 显存满、或已失联？ | 后台定时 **Pull** 引擎 `/metrics`（默认 50ms） | 抓取周期内的并发突发不可见 | 每端点无锁 `Metrics` 快照与健康状态 |
| **全局前缀索引**（第 2 小节） | 哪台副本持有哪段前缀，落在 GPU 还是 CPU？ | 引擎增量 **Push** ZMQ KV-Events（或本地 LRU 估算） | 已派发请求尚未写入完成前的在途前缀不可见 | 集群级前缀块倒排索引 `kvblock.Index` |
| **在线特征与滞后补偿**（第 3 小节） | 当前这条请求在各副本上究竟能复用多少、还会新增多少算力？ | 在线同步查表 + 请求级短时计数叠加 | 用 `SpeculativeIndex` 与 `InFlightLoad` 填平上述两个空窗 | 统一的 `PrefixCacheMatchInfo` 与实时 `InFlightLoad` |

### 1. 实时负载遥测与 `DataLayer` 采集

从高层看，推理网关判断一台副本“忙不忙”只需要紧盯三类核心物理信号：**排队与并发**（请求有没有开始积压）、**KV 显存水位**（距离触发抢占雪崩还有多远），以及**异常与传输状态**（是否已经发生抢占、拒收或 PD 跨机拉取拥塞）。整条遥测链路按**“引擎暴露指标 → 网关后台高频拉取 → 清洗假空闲与异常节点”**运转：既要控制百副本高频抓取下的解析开销，又要防止刚启动的零值节点被误判为空闲，或是把 Decode 等待远端 KV 传输的请求误算成算力过载。

#### 引擎侧遥测暴露（`vllm` `0c81a0371`）

在 `vllm` 中，`PrometheusStatLogger`（`vllm/v1/metrics/loggers.py`）以 `vllm:` 前缀暴露上述三类信号（附带 `model_name` 与 DP rank 标签 `engine`）：

| 类别 | `vllm` 精确指标名（`0c81a0371`） | 类型 | 路由与流控中的工程语义 |
| --- | --- | --- | --- |
| **排队与并发** | `vllm:num_requests_running` / `vllm:num_requests_waiting` | Gauge | 正在步进计算的活跃请求数 / 引擎内总等待请求数 |
| **排队细分** | `vllm:num_requests_waiting_by_reason` | Gauge | 按 `reason` 区分 `"capacity"`（算力/显存不足）与 `"deferred"`（LoRA 槽位、异步 KV 拉取等瞬时阻塞） |
| **PD 传输拥塞** | `vllm:num_requests_kv_fetch_by_stage` | Gauge | 仅 `is_kv_consumer` 注册，按 `stage` 拆分 `waiting_to_start` / `in_progress` / `completed_waiting` |
| **显存与缓存** | `vllm:kv_cache_usage_perc` / `vllm:cache_config_info` | Gauge / Info | GPU KV 块池使用率 $$[0, 1]$$；`cache_config_info` 暴露 `block_size`、`num_gpu_blocks`、`prefix_match_unit` |
| **缓存命中与分层** | `vllm:prefix_cache_{queries,hits}` / `vllm:prompt_tokens_cached_by_source` | Counter | 前缀缓存命中率；后者按 `source`（`device`/`host`/`disk`/`p2p`）拆分各层级贡献 |
| **过载与准入** | `vllm:num_preemptions` / `vllm:admission_rejections` | Counter | 累计 KV 抢占次数；前端队列限流拒绝次数（按 `max_num_queued_reqs` / `max_num_queued_tokens` 拆分） |
| **阶段延迟** | `vllm:time_to_first_token_seconds` / `vllm:inter_token_latency_seconds` / `vllm:request_time_per_output_token_seconds` | Histogram | TTFT、首 Token 后的单步解码间隔（ITL）与单请求平均 TPOT |

#### 网关侧高频采集与防误判机制（EPP `DataLayer`）

在 `llm-d-router` 中，指标采集由 `datalayer.Runtime`（`pkg/epp/datalayer/runtime.go`）与每端点独立的 `Collector` goroutine（`pkg/epp/datalayer/collector.go`）驱动，针对高频拉取的性能开销与三类典型误判场景做了对应设计：

1. **高频轮询与文本预过滤**：`Runtime` 以 `defaultRefreshInterval = 50ms` 为基准节拍（各数据源按刷新周期量化为节拍倍数），单次抓取超时 `1s`。`metrics-data-source`（`pkg/epp/framework/plugins/datalayer/source/metrics/datasource.go`）将响应体限制在 `8 MiB`，先经 `familyFilter` 按绑定 Extractor 声明的 `MetricFamilies()` 过滤掉无关文本行，再交给 `expfmt.TextToMetricFamilies` 解析，大幅降低百副本高频抓取的 CPU 与 GC 压力。
2. **多引擎统一映射与无锁替换**：`core-metrics-extractor`（`pkg/epp/framework/plugins/datalayer/extractor/metrics/extractor.go`、`factories.go`）依据 Pod 标签 `llm-d.ai/engine-type`（默认 `"vllm"`）选择解析模板，克隆 `Metrics` 结构体并记录各标量独立时间戳 `ScrapeTime`，最后经 `atomic.Pointer[Metrics]` 无锁原子替换进 `ModelServer`。
3. **未抓取保护与容量排队隔离**：`Metrics.Updated()` 检查 `!UpdateTime.IsZero()`，主流打分器会忽略尚未完成首次抓取的端点，防止零值初始状态被误判为“完全空闲”。对于 PD 架构下 Decode 实例正在异步拉取远端 KV 的请求，系统将其计入 `DeferredQueueSize`，计算 `EffectiveWaitingQueueSize` 时从总等待队列中扣除，避免把传输等待误判为算力过载。
4. **健康摘除与兜底放行**：`endpoint-health-filter` 消费 `PollStatus` 属性，在连续 `3` 次抓取失败且持续 `10s`（或上游连续返回 `5` 次 502/503）后临时摘除异常端点；若全池均处于不健康状态，则 fail-open 返回全部候选，避免误杀全池流量。

<details markdown="1">
<summary>多引擎指标映射对照：vLLM 与 SGLang</summary>

| 逻辑字段 | `vllm`（默认，rank 标签 `engine`） | `sglang`（rank 标签 `dp_rank`） |
| --- | --- | --- |
| **等待队列** | `vllm:num_requests_waiting`（同时采集 `vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}` 作为 `DeferredQueueSize`） | `sglang:num_queue_reqs{priority=""}` |
| **运行中请求** | `vllm:num_requests_running` | `sglang:num_running_reqs{priority=""}` |
| **KV 使用率** | `vllm:kv_cache_usage_perc` | `sglang:token_usage` |
| **缓存容量配置** | `vllm:cache_config_info`（`block_size`、`num_gpu_blocks`）+ `vllm:kv_offload_config_info`（`cpu_kv_cache_size_tokens`） | `sglang:page_size`、`sglang:num_pages`、`sglang:hicache_host_total_tokens` |

</details>

### 2. 全局前缀索引与精确 KV-Events 同步

追踪全局前缀分布比采集负载指标难一个量级：负载视图只是每台副本的几个标量数字，每 50ms 全量拉取一次代价极低；而前缀缓存是每台副本上随时创建、淘汰和跨介质迁移的数万个 KV 块——既无法高频全量轮询，不同推理引擎内部的缓存结构（如 vLLM 固定块表与 SGLang 压缩基数树）、哈希算法和分块粒度也互不相同。

单引擎内部的链式前缀复用已在[KV Cache 管理与核心算法篇]({% link _llm/vllm_v1_kv_cache_internals.md %})拆解；扩展至多副本集群后，网关必须先在“部署侵入性”与“状态精确度”之间做出路线选择，再解决跨语言、跨引擎的增量同步难题。

#### 两条技术路线：近似估计 vs 精确事件同步

工程上维护全局前缀视图有两条定位鲜明的路线，分别对应“网关自己猜”与“引擎实时报”，在 `llm-d-router` 中均封装为可替换的 `DataProducer` 插件：

| 对比维度 | 近似前缀索引（`approx-prefix-cache-producer`） | 精确 KV-Events 索引（`precise-prefix-cache-producer` + `pkg/{kvcache,kvevents}`） |
| --- | --- | --- |
| **状态来源** | 网关本地每 Pod 分块哈希 LRU 乐观记账，失败或首包前中止时回滚，多活 EPP 经 `PrefixHashSet` 同步 | 后端引擎经 ZMQ 实时推送 `BlockStored` / `BlockRemoved` / `AllBlocksCleared`，网关同步维护真实块表 |
| **部署与分词要求** | 零引擎侵入；兼容精确或估算分词，块长 `max(configured, 64)`，按 `CacheNumBlocks` 估算 LRU 容量 | 需开放 ZMQ 通道并要求精确 Token ID（`AttrExactTokens == "true"`）；允许引擎与网关使用不同 `block_size` |
| **驱逐与分层感知** | 无法感知副本内部因显存压力或混合注意力触发的真实淘汰，高负载下易出现“假命中” | 精确感知真实写入、驱逐及多级介质（GPU / CPU / Storage / Object Store），兼容多模态 `extra_keys` 与混合注意力组（HMA） |
| **适用场景** | 中小规模同构集群、追求零侵入快速上线 | 高负载频繁淘汰、多模态输入、分层卸载（`OffloadingConnector`）或高频扩缩容场景 |

#### 精确 KV-Events 的跨语言解耦设计

选择精确事件路线后，网关面临两大工程挑战：**如何低延迟、不乱序地把 Python 引擎内高频发生的块变动同步给 Go 网关**，以及**如何屏蔽不同引擎的内部哈希算法与分块粒度差异**。`llm-d-router`（`8baa9fa2`）在 `pkg/{kvevents,kvcache}` 中确立了一项关键架构决策：**网关不在 Go 中复现引擎内部复杂的块哈希算法**，而是自算一套统一的**网关规范键 `RequestKey`**，并维护一张 **`engineKey → []requestKey` 动态翻译表**。写入时用父块翻译表续接前缀链，淘汰或介质迁移时通过 `engineKey` 反查关联规范键精准清理，上层查询只面向统一的规范键。

沿着一条块变更事件的生命周期，整条跨语言同步链路可以拆成**“引擎增量发布 → 网关保序同步 → 规范键翻译入库”**三段协作，如下图与随后三步所示：

```mermaid
sequenceDiagram
    participant BP as vLLM BlockPool /<br/>OffloadingConnector
    participant SC as KVCacheManager /<br/>Scheduler
    participant PUB as ZmqEventPublisher<br/>(PUB + RingBuffer)
    participant SUB as llm-d-router/pkg/kvevents<br/>zmqSubscriber + Pool
    participant IDX as pkg/kvcache<br/>kvblock.Index

    Note over BP,SC: 单步推理结束 (EngineCore.step)
    BP->>SC: BlockStored / BlockRemoved / AllBlocksCleared
    SC->>SC: 补齐 group_idx 与 spec_kind<br/>合并 Connector 卸载事件
    SC->>PUB: publish(KVEventBatch)

    Note over PUB,SUB: 异步 3 帧 ZMQ 发布 + 跳号/快照校验
    PUB-->>SUB: PUB (topic, seq_8be, msgpack)
    SUB->>SUB: 按 SourceEndpoint FNV-1a 分片 FIFO<br/>Adapter 统一解码 + eventDedupFilter

    Note over SUB,IDX: 引擎哈希 → 规范键翻译与入库
    SUB->>IDX: GetRequestKey(parentEngineKey)
    SUB->>SUB: 计算规范键 H_i = FNV64a(CBOR(...))
    SUB->>IDX: Add(engineKeys, requestKeys, PodEntry{tier, group})
    Note over SUB,IDX: BlockRemoved 经 engineKey 反查 requestKeys 精准淘汰
```

1. **引擎侧异步批量发布（`vllm` `0c81a0371`）**：
   - `BlockPool`（`vllm/v1/core/block_pool.py`）在缓存完整块、驱逐块或重置缓存时将 `BlockStored` / `BlockRemoved` / `AllBlocksCleared` 入队，并通过 `maybe_convert_block_hash()` 生成外部块哈希；
   - `KVCacheManager.take_events()`（`kv_cache_manager.py`）原子取出事件并按注意力组 `group_idx` 补齐缓存规格；
   - `Scheduler.update_from_output()`（`sched/scheduler.py`）合并 `OffloadingConnector` 的 CPU / STORAGE 介质事件，封装为 `KVEventBatch(ts, events, data_parallel_rank)` 交给 `ZmqEventPublisher`（`vllm/distributed/kv_events.py`）；
   - 发布线程按 `tcp://*:5557 + dp_rank` 偏移端口，以 `msgspec.msgpack` 编码，附带 8 字节大端单调序号经 ZMQ PUB 发送 3 帧 `(topic_bytes, seq_8be, payload)`，同时写入容量 `10,000` 的环形缓冲供重放端点响应补发（以 `END_SEQ = -1` 结尾）。

2. **网关侧订阅保序与一致性恢复（`pkg/kvevents/`）**：
   - `SubscriberManager`（`subscriber_manager.go`）默认开启 Pod 发现模式（`DiscoverPods: true`），随 `DataLayer` 端点变化自动按 DP rank 偏移端口直连 `tcp://<PodIP>:(5557 + rank)`。入站事件经 `Pool.AddTask`（`pool.go`）按 `SourceEndpoint` 做 FNV-1a 分片（默认 `Concurrency = 4`），保障单端点严格 FIFO 串行处理。
   - `zmqSubscriber`（`zmq_subscriber.go`）校验 3 帧协议与单调序号：检测到序号回退或 `publisher_id` 变更时重置该源状态；若配置了 `SnapshotSocketPort`，在正向跳号（带 30s 冷却与池级并发信号量默认 `8`）或新节点接入时经 `zmq4.NewReq` 拉取全量快照重建基线。
   - `VLLMAdapter` 与 `SGLangAdapter`（`engineadapter/`）复用 `vllm_msgpack.go` 统一解码器；`eventDedupFilter` 按 `(podIdentifier, deviceTier, groupIdx, dataParallelRank)` 做引用计数，避免 chunk 卸载重复广播导致误淘汰；当引擎块长小于网关规范块长（`many:1`）截断在规范块中间时，`partial_block_anchor.go` 保存残余 Token 锚点与依赖，确保后续事件按 `ParentHash` 正确续接与联动淘汰。

3. **规范键计算、翻译表与索引后端（`pkg/kvcache/kvblock/`）**：
   - `chunkedTokenDatabase`（`token_processor.go`）在网关侧计算 64 位规范键 `RequestKey`（默认 `cbor-fnv`，支持可选 `xxh64` 与重叠窗口 bigram 哈希）：

     $$
     H_{\mathrm{model}} = \mathrm{FNV64a}\!\big(\mathrm{CBOR}([H_{\mathrm{seed}},\; \mathrm{nil},\; \mathrm{model\_or\_lora}])\big)
     $$

     $$
     H_i = \mathrm{FNV64a}\!\big(\mathrm{CBOR}([H_{i-1},\; \mathrm{tokens}_i,\; \mathrm{MMHashes}_i])\big)
     $$

   - 收到 `BlockStored` 时，先对引擎哈希混入模型命名空间，经 `index.GetRequestKey(parentEngineKey)`（或残余锚点）续接父块规范键，按 `EngineGeometry` 写入 `engineKey → []requestKey` 映射（自然兼容 `1:1`、`1:N` 与 `N:1` 块长比）；收到不带 Token 的 `BlockRemoved` 或纯介质迁移事件时，直接按 `engineKey` 反查全部规范键完成精确淘汰或追加介质条目。
   - 索引条目由 `PodEntry{PodIdentifier, DeviceTier, Speculative, HasGroup, GroupIdx}` 标识，支持三类后端实现，默认使用零网络 RTT 的进程内 `InMemoryIndex`：

| 索引后端（`pkg/kvcache/kvblock/`） | 核心数据结构 | 并发与查询特性 | 适用场景 |
| --- | --- | --- | --- |
| **`InMemoryIndex`**（默认，`in_memory.go`、`lru_store.go`、`walk.go`） | 外层 `lruStore`（`sync.RWMutex` + `simplelru.LRU`，默认 $$10^8$$ 键）；内层有序切片 `entries`（默认 10 条，溢出优先淘汰 `Speculative`）+ `engineToRequestKeys` | 读路径批量共享读锁 + 末尾单次 `Promote`；实现零分配遍历接口 `KeyWalker`（`WalkKeys` 指数分批） | 绝大多数生产部署：纳秒级查询，多活 EPP 在 Pod 发现模式下各自收敛 |
| **`CostAwareMemoryIndex`**（`cost_aware_memory.go`） | `ristretto.Cache`（按字节预算，默认 `2GiB`）+ `requestKeys` LRU + `keyIndex` 辅助集合 | 独立 `keyIndexMu` 规避 Ristretto 回调死锁；`Clear` 按 1024 键分批清理 | 多模态或变长 LoRA 元数据导致单条内存波动较大、需硬字节上限的场景 |
| **`RedisIndex`**（`redis.go`，兼容 Valkey） | 请求键为 Redis `Hash`（字段为 JSON `PodEntry`）；引擎映射为 `ZSET` | `Add` 走 `TxPipeline()` 原子写入；`Lookup`/`Evict` 走 `Pipeline()`；Lua 脚本 `pruneEngineKeyScript` 清理空键 | 需要跨重启持久化或极长生命周期共享索引的特殊场景 |

<details markdown="1">
<summary>横向对照：vLLM + llm-d-router 与 SGLang + sgl-router 的索引设计分叉</summary>

对照本地 `sglang`（`1776e2dc`）源码，SGLang 引擎在 `python/sglang/srt/disaggregation/kv_events.py` 中采用了与 vLLM 几乎同构的 ZMQ 3 帧传输协议（`EventBatch` 位置数组、带 `"type"` 键的 msgpack map、`replay_endpoint` 与 `END_SEQ = -1`），并增加了相邻事件合并（`KVCacheEventRecorder`）与四级介质（`GPU` / `CPU_PINNED` / `DISK` / `EXTERNAL`）。两套路由索引层在哈希对齐与丢包恢复上走出了不同的工程路线：

| 对比维度 | vLLM + `llm-d-router`（Go，`8baa9fa2`） | SGLang + `sgl-router`（Rust，`1776e2dc`） |
| --- | --- | --- |
| **引擎本地前缀结构** | 固定块长 `BlockPool` 哈希表 + 引用计数空闲 LRU 队列 | 压缩基数树 `RadixCache`（边存变长 Token 切片，本地匹配无需哈希，事件发布时惰性算原生 SHA-256） |
| **路由侧哈希对齐方式** | **解耦翻译**：网关自算 `FNV-64a(CBOR)`（或 `xxh64`）规范键并维护 `engineKey → []requestKey` 映射与 `partial_block_anchor`，屏蔽不同引擎哈希与 `block_size` 差异 | **严格复现**：`sgl-router/src/state/kv_events/hash.rs` 逐字节复现 SGLang 的 SHA-256 32B 链式哈希 + `int64` 截断与 `CacheNamespace`，嵌入分片 `HashTree` 省去映射表 |
| **序号跳号与恢复机制** | `zmq_subscriber.go` 检测序号回退、`publisher_id` 变更与正向跳号，配置 `SnapshotSocketPort` 时通过 `zmq4.NewReq` 拉取快照全量重同步（带 30s 冷却与并发限流）；配合 per-endpoint 分片 FIFO 与 `eventDedupFilter` 去重 | `sgl-router/.../subscriber.rs` 维护每 rank `last_seq`，检测重启回退与正向跳号，通过 `/server_info` 发现 `replay_endpoint` 执行增量 `fill_gap()`，并支持同级路由间快照预热（Peer-Snapshot Bootstrap） |
| **多引擎协议适配** | `VLLMAdapter` 与 `SGLangAdapter` 复用统一解码器，均同时支持位置数组与 map 编码，原生支持多级介质权重与跨引擎部署 | 同仓库演进，引擎与 `sgl-router` 传输协议严格同步，多引擎通用性弱于 `llm-d-router` |

</details>

### 3. 在线特征契约与瞬时滞后补偿

前两小节在后台建起了实时负载快照与全局前缀索引，但在高并发突发场景下，直接把这两份异步快照交给调度器仍会踩进两类**时序空窗**：
- **前缀回传空窗**：前一条携带相同提示词的请求刚被派发，Prefill 尚未算完、ZMQ `BlockStored` 还未回传，紧随其后的同前缀请求如果只查主索引，就会误判“全集群零缓存”而打散到别的副本；
- **负载抓取空窗**：在 50ms 的 Prometheus 抓取间隔内，网关可能已连续派发数十条长上下文请求，若只看上次抓取的 `/metrics`，会误以为副本依然空闲而诱发瞬时扎堆。

本小节介绍的两套在线 `DataProducer` 插件恰好一一对应这两个空窗：先通过**前缀查表 + `SpeculativeIndex`** 补齐前缀空窗并输出统一契约 `PrefixCacheMatchInfo`，再由 **`inflight-load-producer`** 基于该契约换算实际未命中 Token 数并实时记账，补齐负载抓取空窗。

#### 入站前缀查询、乐观补窗与 `PrefixCacheMatchInfo` 契约

新请求完成分词后，`precise-prefix-cache-producer.Produce()` 沿三步产出各候选端点的前缀命中特征：

1. **按格式分组并顺序扫描（`Indexer.MatchBlockKeys()`，`pkg/kvcache/prefix_match.go`）**：按候选端点的块长与多模态策略分组（同构集群走单分组快速路径），复用写路径同一套 `chunkedTokenDatabase` 生成入站块键序列 $$[H_0, H_1, \ldots, H_{m-1}]$$，通过零分配 `WalkKeys`（或 `Lookup`）从第 `0` 块顺序向后扫描。每块取同一 Pod 各驻留介质的最高权重（默认覆盖 `"gpu": 1.0`、`"cpu"`/`"cpu_pinned": 0.8`、`"storage"`/`"disk": 0.6`、`"shared_storage"`/`"external": 0.4`、`"object_store": 0.2`，支持 `TailOnly` 慢速介质）；任意 Pod 在第 $$i$$ 块断裂即移出活跃集，活跃集清空立即早停。
2. **乐观补窗（`SpeculativeIndex`，`pkg/kvcache/speculative.go`）**：针对 ZMQ 写入事件回传前的短暂异步空窗，网关可选维护双代（`current`/`previous`）短 TTL 乐观索引（默认 `2s` 整代轮转过期）。请求选定目标 Pod 后在 `PreRequest` 登记前缀提示，后续同前缀请求可提前感知在途 Prefill；若请求失败或在首包前中止，经 `Release(requestID)` 立即撤回。
3. **输出统一契约 `PrefixCacheMatchInfo`**（`pkg/epp/framework/plugins/datalayer/attribute/prefix/data_types.go`）：无论上游采用近似索引还是精确 KV-Events 索引，最终都会向各候选端点的 CoW 快照写入同一份 `PrefixCacheMatchInfo`（标准介质 `gpu`/`cpu`/`speculative` 内联存储配合请求级栈对象复用，热路径读取零 map 分配）。该契约的核心设计是将“前缀命中”拆分为**三种语义独立的长度口径**，让不同下游组件按各自边界取用：

| 契约访问方法 | 语义定义 | 下游核心用途 |
| --- | --- | --- |
| `MatchBlocks()` / `TotalBlocks()` / `BlockSizeTokens()` | 介质加权后的连续命中分（如 GPU 块计 `1.0`、CPU 块计 `0.8`），以及总块数与单块长；近似索引下无介质区分 | 供打分器（`prefix-cache-scorer`）与热点门控（`prefix-cache-affinity-filter`）对候选副本做相对排序与亲和判定 |
| `CachedBlockCount()` | 不带介质权重的真实连续命中块数（含 `SpeculativeIndex` 乐观条目）；未单独设置时等于 `MatchBlocks()` | 用于换算真实已缓存 Token 数，供在途负载记账与 PD 分离决策估算未命中计算量，避免把 CPU 卸载命中的块打折算作未命中 |
| `ConfirmedCachedBlockCount()` | 仅统计引擎已通过 KV-Events 确认的连续命中块数，排除尚未落盘的乐观条目 | 为跨节点 P2P 拉取等强一致场景提供可拉取前缀的安全下界，避免基于乐观推测发起无效远端读取 |
| `CachedBlocksForTier()` / `MM()` | 按存储介质拆分的命中块数，以及多模态特征命中归因 `{MatchBlocks, MatchTokens}` | 区分本机 GPU 命中与 CPU 卸载层命中，支持链路追踪与精细分层调度 |

#### 在途负载记账（`inflight-load-producer`）

为弥补 50ms Prometheus 抓取滞后，`inflight-load-producer`（`pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/producer.go`）为每个端点维护实时原子计数器 `InFlightLoad{Requests, Tokens, PendingRequests, CompletionsPerSecond}`（默认开启多 EPP 副本间同步 `syncCrossReplicaState: true`）。

在 `Produce` 阶段，插件直接读取上述 `PrefixCacheMatchInfo` 的未加权缓存块数 $$B_{\mathrm{cached}} = \text{CachedBlockCount}()$$、总块数 $$B_{\mathrm{total}}$$ 与块大小 $$S_{\mathrm{block}}$$，计算单条输入长度为 $$T_{\mathrm{in}}$$ 的请求在各候选节点上的**实际未命中 Token 数**：

$$
T_{\mathrm{uncached}} = \min\!\Big(\max\!\big(0,\, (B_{\mathrm{total}} - B_{\mathrm{cached}}) S_{\mathrm{block}}\big) + \max\!\big(0,\, T_{\mathrm{in}} - B_{\mathrm{total}} S_{\mathrm{block}}\big),\; \max(0,\, T_{\mathrm{in}})\Big)
$$

其中第一项表示未命中完整块的 Token，第二项表示不足一整块的尾部 Token。计费策略按角色区分：`prefill` 角色仅计入 $$T_{\mathrm{uncached}}$$，`decode` 或混部角色按需叠加上下文估算的输出长度。在生命周期协同上，`PreRequest` 阶段递增在途计数；收到首包（`StartOfStream`）或 KV 事件确认后立即释放 Prefill 负载；在 `EndOfStream` 或 `OnEvicted` 回调中保证精确一次的 CAS 扣减。

至此，后台负载遥测、全局前缀索引以及在线特征补偿全部就位。接下来三节将严格顺着一条在线请求的执行时序，拆解控制面与数据面的核心决策链路。

---

## 三、网关集中流控与多租户过载保护 {#gateway-flow-control}

一条推理请求完成接入清洗后，首先面对的是在线同步主链路的第一道闸门——**网关集中流控（`FlowController`）**。

当瞬时到达率超过后端 GPU 池处理极限时，若任由请求直灌后端副本，会诱发四类典型退化：**Noisy Neighbor（多租户争抢）**——单个长上下文租户独占显存与队列饿死他人；**Scheduling Regret（调度后无法改派）**——请求一旦落入某台引擎本地队列，网关便失去在更空闲节点释放时重路由的机会；**Priority Inversion（优先级倒置）**——引擎按到达或步长合批，高优交互请求被卡在低优批任务之后；**抢占雪崩**——过量活跃请求耗尽 KV 显存触发连锁重算。

集中流控的解决思路是将排队**上移至内存开销极低的网关层**，让后端推理引擎稳定运行在接近满载且无抢占的工作区间，把超额突发留在网关队列中精细编排。整套体系按三层递进展开：**分级队列与单协程派发（机制骨架）→ 多租户策略与饱和度检测（放行判据）→ 极端过载纵深防御（硬底线保护）**。

### 1. 分级流控队列与单协程 Actor 派发

如果只用一个全局 FIFO 队列把超额请求拦在网关，依然无法解决多租户隔离与优先级倒置问题——高优交互请求还是会排在低优离线任务后面，单个突发租户也会把队列塞满。因此，网关队列必须在三个正交维度上分层解耦：**先按业务优先级分桶（Tier 1），再在同级内按租户公平轮转（Tier 2），最后在单个租户流内按到达或截止期定序（Tier 3）**；而在并发执行层，则将高并发入队、池饱和度判定与队列出队统一收口到单协程 Actor 循环中，从根源上消除多线程锁竞争与出队超发。

在 `llm-d-router`（`8baa9fa2`，`pkg/epp/flowcontrol/`，经 `flowControl` 特性开关启用）中，这套架构围绕二维身份键 **`FlowKey{ID, Priority}`** 展开：

- **`FlowKey` 身份标识**：`Priority` 来自 `InferenceObjective`（默认 `0`；负值标记为可丢弃/可驱逐流量 `IsSheddable`）；`ID`（`FairnessID`）取自可信上游网关注入的 `x-llm-d-inference-fairness-id`（边界网关须剥离客户端自报头并按 API Key 重写）。
- **三层派发结构**：
  1. **Tier 1 — Priority Band（优先级分组）**：`FlowRegistry` 按 `Priority` 降序维护 `orderedPriorityLevels`（CoW 原子切片），默认由 `strict-band-selection-policy` 严格优先服务最高优先级 Band；
  2. **Tier 2 — Fairness Policy（组内租户公平）**：同一 Band 内每个 `FlowKey` 拥有独立最小堆 `managedQueue`（空/非空状态同步至无锁 `activeQueues`），由公平策略决定本轮服务哪个租户流；
  3. **Tier 3 — Ordering Policy（流内请求排序）**：每个 `managedQueue` 内部以 `container/heap` 组织请求，支持 $$O(\log n)$$ 定向移除。

```mermaid
flowchart TB
    Req["入站请求<br/>FlowKey = (FairnessID, Priority)"] --> Enq{"Processor.enqueue()<br/>容量三重校验<br/>Global / Band / Per-Flow"}
    Enq -->|"超限或池空"| Rej["快速拒绝 429 / 503<br/>附 EWMA Retry-After"]
    Enq -->|"通过准入"| Registry

    subgraph Registry["FlowRegistry (带租约 GC 的分级队列)"]
        direction TB
        B100["Band 100 (高优交互)<br/>Flow A / Flow B (heap)"]
        B0["Band 0 (标准业务)<br/>Flow C / Flow D (heap)"]
        BM10["Band -10 (可丢弃批任务)<br/>Flow E (heap)"]
    end

    Registry --> Actor["Processor.dispatchCycle() (单 Goroutine Actor, 1ms tick)<br/>1. 分阶段算 Saturation = max(P_sat, D_sat)<br/>2. UsageLimitPolicy 算各 Band 上限 ceilings[i]<br/>3. Tier1 Band → Tier2 Fairness → Tier3 Ordering"]
    Actor -->|"saturation < ceiling"| Disp["ReserveDispatch + 唤醒请求<br/>进入 DataProducer → Scheduler"]
    Actor -->|"高优被饱和度阻塞 (HoL)"| Reclaim["ReclamationController<br/>驱逐低优在途请求 (ext-proc 429)"]
```

#### 单 Goroutine Actor 派发循环（`Processor.Run`）

为消除高并发入队、饱和度检测与出队之间的锁竞争，`FlowController` 采用**单 Goroutine Actor 模型**（`pkg/epp/flowcontrol/controller/internal/processor.go`）：

- 请求调用 `EnqueueAndWait(ctx, fcReq)` 先经 CAS 租约（`WithConnection`，空闲流默认 `5m` GC、空闲 Band 默认 `10m` GC）固定目标流，经 `enqueueChan`（默认缓冲 `100`）投递给 `Processor`，随后阻塞在 `awaitFinalization` 上监听完成事件与取消上下文。
- `Processor.Run` 在单协程内用 `select` 统一处理新入队事件（入队后立即尝试派发）与 `1ms` `dispatchTicker`。每轮 `dispatchCycle(ctx)` 依次完成三步：
  1. **评估池饱和度**：定位全池端点；若集群按 `llm-d.ai/role` 拆分为独立 Prefill 与 Decode 池，分别评估两阶段饱和度并取瓶颈最大值 $$\text{sat} = \max(\text{sat}_P, \text{sat}_D)$$（混部节点兼属两阶段）；
  2. **计算各 Band 放行上限**：调用 `usageLimitPolicy.ComputeLimit(ctx, sat, priorities, ceilings)` 生成各 Priority Band 的饱和度上限 `ceilings[i]`（单调非增）；
  3. **三级出队与预留防超发**：跳过所有 `sat >= ceilings[i]` 的 Band，对首个可放行 Band 运行 `FairnessPolicy.Pick` 与 `queue.Peek()`，出队后立即向饱和度检测器登记 `ReserveDispatch(reqID)` 防止下一毫秒过度超发，调用 `FinalizeWithError(nil)` 唤醒请求进入特征注入与选路，并更新 EWMA `drainEstimator`（$$\alpha = 0.3$$，供队列满时生成 RFC 9110 `Retry-After`）。

### 2. 多租户策略与双模式饱和度检测

三层队列与 Actor 循环搭起了骨架，要让这套闸门在复杂多租户场景下真正好使，还需要回答两个策略问题：**“排好队后谁先走”**（各优先级是否预留裕度、同级租户按请求数还是按 Token 消耗分时、单流内按到达还是按 SLO 截止期排序），以及**“池子什么时候算满”**（单一信号容易失真——引擎上报的排队与显存指标准确但存在抓取滞后，网关本地在途计数零延迟却看不见真实显存水位，因此需要两套互补的饱和度检测器取严）。

在 `llm-d-router` 中，这两类决策由四组可插拔策略接管（`pkg/epp/framework/plugins/flowcontrol/`），前三组控制出队顺序，第四组控制饱和度闸门：

| 扩展点 | 内置插件 | 核心算法与工程语义 |
| --- | --- | --- |
| **`FairnessPolicy`** | `global-strict`（默认） | Band 内所有活跃流队首直接按 `OrderingPolicy` 跨流比较，适合无需租户隔离的场景 |
| **`FairnessPolicy`** | `round-robin` | 每 Band 维护游标 `lastSelected FlowKey`，零分配循环扫描下一个流，实现请求级均等轮询 |
| **`FairnessPolicy`** | `weighted-fair-share` | 维护每流虚拟服务量 $$\text{cost} / w$$，其中 $$\text{cost} = c_0 + c_{\mathrm{in}} L_{\mathrm{in}} + c_{\mathrm{out}} L_{\mathrm{out}}$$（默认 `0, 1, 2`），借助 `minVirtualService` 追平防止空闲流囤积信用，落地 Token 维度加权公平 |
| **`FairnessPolicy`** | `program-aware` | 面向 Agent/多轮对话，支持指数衰减最小已得服务 `las`（半衰期 `60s`）或按轮次提权的 `turn-priority`（优先放行深轮次会话以保住 KV 前缀） |
| **`OrderingPolicy`** | `fcfs`（默认）/ `edf` / `slo-deadline` | 分别按入队时间、入队时间 + `EffectiveTTL`、接收时间 + 请求头 `TTFT_SLO` 升序排列 |
| **`UsageLimitPolicy`** | `static`（默认 `1.0`）/ `priority-holdback` / `soft-reflective-ceiling` / `peer-demand-holdback` | `priority-holdback` 按优先级阶梯收紧低优 Band 放行上限，为高优突发预留裕度；`peer-demand-holdback` 经跨 EPP 同步感知兄弟网关存在更高优排队时，暂停本机低优派发 |

#### 双模式饱和度检测（`SaturationDetector`）

饱和度 $$s \in [0, +\infty)$$（$$s \ge 1.0$$ 表示池已饱和）是整个流控闸门的触发开关。`llm-d-router` 内置两条互补路线（可用 `max-saturation-detector` 组合取最大值）：

1. **`utilization-detector`**（`saturationdetector/utilization/`，兼任 `Filter`）：
   锚定引擎真实排队与 KV 显存水位（默认阈值 $$Q_{\mathrm{th}} = 5$$、$$U_{\mathrm{th}} = 0.8$$、指标过期窗口 `200ms`）。为弥补抓取滞后，单端点有效队列叠加了本地在途差额补偿：

   $$
   q_e = \text{EffectiveWaiting}_e + \max\!\big(0,\; \text{InFlight}_e - \text{Waiting}_e - \text{Running}_e\big)
   $$

   单端点与全池饱和度定义为：

   $$
   \mathrm{PodScore}_e = \max\!\left(\frac{q_e}{Q_{\mathrm{th}}},\; \frac{u_e^{\mathrm{kv}}}{U_{\mathrm{th}}}\right), \qquad \mathrm{Saturation} = \frac{1}{\lvert E \rvert}\sum_{e \in E} \mathrm{PodScore}_e
   $$

   指标过期时默认按 `1.0` 保守处理；兼任调度 `Filter` 时额外允许 `(1 + Headroom)` 的突发裕度。

2. **`concurrency-detector`**（`saturationdetector/concurrency/`，兼任 `Filter` 与 `DispatchReservationTracker`）：
   直接统计网关本地在途请求数、在途 Token 数及刚出队尚未抵达后端的 `pendingDispatches`，完全摆脱 Prometheus 抓取滞后（默认单端点上限 `MaxConcurrency = 100`、`MaxTokenConcurrency = 1,000,000`）：
   - `requests` 模式：$$(\text{reqInflight} + \text{pendingDispatches}) / C_{\mathrm{req}}$$；
   - `tokens` 模式：$$\text{tokInflight} / C_{\mathrm{tok}}$$；
   - `hybrid` 模式：取单端点均值利用率、全池请求并发比与全池 Token 并发比三者最大值。

### 3. 极端过载下的纵深防御体系

当持续洪峰突破软排队的承载上限时，系统从“柔性排队编排”切换至“硬过载保护”。`llm-d-router` 与 `vllm` 沿请求路径从外到内构筑起**“门外容量限流 → 驱逐在途低优腾位 → 双超时与取消回收 → 引擎前端兜底”**四道递进防线：

1. **三层容量上限与明确拒绝语义**：`Processor.enqueue()` 原子校验全局（`MaxRequests` / `MaxBytes`）、Priority Band（默认 `5000` 请求 / `1 GB`）与单流上限（计入尚未清理的失效项以防内存超卖）。越界按精确原因返回：`ErrNoEndpoints` → `503`；单流超限 `ErrFlowAtCapacity` → `429 (rejected-flow-limit)`；Band 或全局超限 `ErrQueueAtCapacity` → `429 (rejected-saturated)` 并附带 EWMA 计算的 `retry-after` 响应头。未开启 `flowControl` 时，`LegacyAdmissionController` 在饱和度 $$\ge 1.0$$ 时直接丢弃负优先级（可丢弃）流量。
2. **需求驱动的在途驱逐（`ReclamationController`）**：当高优 Band 因池饱和陷入队头阻塞（HoL）且无请求可派发时，`Processor` 触发 `maybeReclaim()`（`pkg/epp/flowcontrol/controller/internal/reclamation.go`）。控制器按缺口公式 $$n = \max\!\big(1,\, \lceil (\text{sat} - \text{ceiling} - \text{pending}) / (\text{sat} / \text{inFlight}) \rceil\big)$$（单次上限 `2` 条，并实行 stop-and-wait 确认节流）筛选可驱逐的负优先级在途请求（`sheddable-eviction-filter` + `priority-then-time-eviction-order-policy`，优先驱逐优先级最低且**最新派发**的请求以最小化已浪费计算），经 `evictCh` 触发 `ext-proc` 立刻向 Envoy 返回 `ImmediateResponse (HTTP 429)`，切断上游流释放 GPU 槽位。
3. **双超时预算与异步取消清理**：流控区分常规饱和排队超时 `DefaultRequestTTL`（默认 `60s`，客户端可经 TTL 头进一步收紧）与无可用端点超时 `NoEndpointRequestTTL`（默认 `60s`，从零扩容拉起 Pod 时切换状态并刷新计时）。客户端断连时，`awaitFinalization` 经 `sync.Once` 立即终结 `FlowItem` 释放流租约；后台 `1s` 清理协程并发移除堆中失效项并归还 `requestBodyBudget`，出队瞬间 `dispatchItem` 再做一次终态核查，杜绝把已取消请求发往 GPU。
4. **vLLM 引擎前端兜底限流**：在 `vllm` 侧（`vllm/v1/engine/async_llm.py::AsyncLLM.check_admission`），请求进入 `EngineCore` 前核查 `max_num_queued_reqs` 与 `max_num_queued_tokens`，越界时递增 `vllm:admission_rejections{model_name,reason}` 并返回 `HTTP 503`，防止绕过网关的直连流量或误配置压垮单机内存。

---

## 四、KV 感知选路与热点治理 {#kv-aware-routing}

请求通过集中流控准入、并完成特征注入（拿到各候选端点的 `PrefixCacheMatchInfo` 与 `InFlightLoad`）之后，进入在线主链路的第二站——**单池多目标选路（`SchedulerProfile`）**。

这一步的核心矛盾在于**缓存局部性与负载均衡的张力**：如果一味追逐前缀命中，把所有共享热门系统提示词的请求都压向同一个热副本，该节点会迅速积压、耗尽 KV 显存并诱发抢占雪崩——即**热点聚集（Cache Gravity）**；反之，若盲目按排队均分流量，又会打散热点前缀，令 Prefill 计算成倍放大。

`llm-d-router` 将这一权衡拆解为 `SchedulerProfile` 内顺序协作的三层流水线：
- **`Filter`（硬边界与热点溢出门控）**：先框定安全候选集；常规下锁定热缓存亲和节点，一旦热点节点预估 TTFT 劣化越界，主动放开显存充裕的冷节点，让流量平滑溢出并自动长出新热副本。
- **`Scorer`（多目标软权衡）**：将前缀命中、队列深度、并发数、KV 显存水位、在途 Token 负载与冷请求分散度统一归一化至 $$[0, 1]$$ 后加权求和，在“复用缓存省算力”与“避开拥塞减等待”之间做连续平衡。
- **`Picker`（同分并发打散）**：面对多个同分或近分候选（如空闲集群或已扩散的热镜像），通过确定性轮转或概率采样打散瞬时并发，避免多个请求扎堆落向排序第 0 位的副本。

### 1. `Filter` 热点门控与 TTFT Load Gate

热点治理的核心直觉非常直接：**比较“继续留在热节点排队等”与“去冷节点从头重算前缀”哪边首字更快**。常规负载下，锁定持有热缓存的节点收益最大；一旦热点节点因为持续涌入而严重拥塞，留在原地排队的时间甚至超过去冷节点重算的时间，网关就应当主动打破缓存亲和，让部分流量溢出到显存充裕的冷节点，自然长出新的热副本。

在理论模型中，这一思想对应**有界负载一致性哈希（Consistent Hashing with Bounded Loads）**——以全局均值 $$\bar{L}$$ 设定弹性上限 $$L_{\mathrm{cap}} = \lceil (1 + \varepsilon)\bar{L} \rceil$$，主节点触顶后顺延至冷副本，使热点占用的副本数随并发自适应伸缩。在 `llm-d-router` 中，它落地为 **`prefix-cache-affinity-filter` 的 TTFT Load Gate**（`pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity/plugin.go`），执行三步门控：

1. **划分亲和与冷候选**：按命中比例 $$\frac{\text{MatchBlocks}()}{\text{TotalBlocks}()} \ge \text{affinityThreshold}$$（默认 `0.80`）将候选集拆分为亲和集 `sticky` 与非亲和集 `nonSticky`（支持按 `explorationProbability` 概率跳过亲和约束做探索），并从 `nonSticky` 中筛出显存尚有余量（`KVCacheUsagePercent < maxColdKVCacheUsage`，默认 `0.85`）的 `eligibleNonSticky`。
2. **估算预期 TTFT**：默认模式 `ttftEstimate = "full"`（亦支持接入延迟预测器 `latencyPredictor`）。先计算有效排队数 $$q$$（超过 `maxNumSeqs` 或显存达到 `queueWaitKVCacheThreshold = 0.95` 时的排队），将排队请求的份额从在途 Token 中折减得到活跃待算 Token $$T_{\mathrm{active}} = \text{load.Tokens} \cdot \frac{\max(P - q, 0)}{P}$$，再结合峰值 Prefill 吞吐 $$V_P$$（默认 `15928` tok/s）、未命中长度 $$T_{\mathrm{uncached}}(e)$$ 与完成速率下界 $$r = \max(\text{CompletionsPerSecond}, \frac{1}{30})$$ 估算：

   $$
   \widehat{\mathrm{TTFT}}(e) = \frac{T_{\mathrm{active}} + T_{\mathrm{uncached}}(e)}{V_P} \times 1000 + \mathbb{1}[q > 0] \cdot \frac{q}{r} \times 1000 \quad (\text{ms})
   $$

3. **门控放行决策**：若最佳 `sticky` 节点比最佳冷节点慢超过阈值：

   $$
   \min_{e \in \text{sticky}} \widehat{\mathrm{TTFT}}(e) - \min_{e \in \text{eligibleNonSticky}} \widehat{\mathrm{TTFT}}(e) > \text{maxTTFTPenaltyMs} \quad (\text{默认 } 18000\;\text{ms})
   $$

   则主动**打破缓存亲和（`load_override`）**，将 `eligibleNonSticky` 放回候选集参与后续打分，引导流量溢出至冷节点建立新热副本；否则仅保留 `sticky` 集合，锁定缓存局部性。

### 2. `Scorer` 多目标归一化打分

经过 `Filter` 筛出安全候选集后，调度器需要在“前缀命中多”与“排队少、显存裕度大”之间做定量权衡。由于命中块数、等待请求数、KV 使用率和在途 Token 量的量纲与物理含义各不相同，工程上先将各类信号统一映射到 $$[0, 1]$$ 区间再加权汇总，并按业务语义区分三种归一化方式：**比差值**（队列与并发看谁相对更短，用 Min-Max 相对归一化）、**守红线**（KV 水位与 Token 负载看离物理上限多远，用绝对归一化，避免全池都很忙时虚高打分），以及**散冷点**（全员零命中时把冷 Prefill 均匀铺开）。

在 `SchedulerProfile.runScorerPlugins()`（`pkg/epp/scheduling/scheduler_profile.go`）中，每个通过过滤的候选端点 $$e$$ 由一组 `WeightedScorer` 分别打出归一化至 $$[0, 1]$$ 的分数（越界值经 `enforceScoreRange` 截断），再按权重线性求和（未返回分数的端点该项贡献为 `0`）：

$$
S(e) = \sum_{s \in \mathcal{S}} w_s \cdot \operatorname{clamp}_{[0,1]}\!\big(\mathrm{score}_s(e)\big)
$$

四类核心打分插件分别刻画前缀复用、瞬时排队、物理资源红线与冷请求扩散：

1. **前缀命中打分 `prefix-cache-scorer`**（`scorer/prefix/plugin.go`）：
   设 $$m = \text{MatchBlocks}()$$，$$T = \text{TotalBlocks}()$$，$$B = \text{BlockSizeTokens}()$$，长度加权系数 $$w_L \in [0, 1]$$（默认 `0.0`），长度标度 $$S_L$$（默认 `8192` Token）：

   $$
   r = \frac{m}{T}, \qquad \ell = \left(\min\!\left(1.0,\; \frac{m \cdot B}{S_L}\right)\right)^2, \qquad \mathrm{score}_{\mathrm{prefix}}(e) = w_L \cdot \ell + (1 - w_L) \cdot r
   $$

   开启 $$w_L > 0$$ 时，二次项抬高绝对命中长度的区分度，避免“长 Prompt 命中 8K Token（占比 50%）”输给“短 Prompt 命中 200 Token（占比 80%）”。

2. **相对归一化队列与并发打分 `queue-scorer` / `running-requests-size-scorer`**（`scorer/queuedepth/queue.go`、`scorer/runningrequests/runningrequest.go`）：
   对已完成首次抓取（`Updated() == true`）的端点做 Min-Max 相对归一化（以等待队列 $$q_i = \text{WaitingQueueSize}_i$$ 为例，`RunningRequestsSize` 同理）：

   $$
   \mathrm{score}_{\mathrm{queue}}(e_i) = \begin{cases} 1.0 & q_{\max} = q_{\min} \\ \dfrac{q_{\max} - q_i}{q_{\max} - q_{\min}} & q_{\max} > q_{\min} \end{cases}
   $$

3. **绝对归一化显存与 Token 负载打分 `kv-cache-utilization-scorer` / `token-load-scorer`**（`scorer/kvcacheutilization/`、`scorer/tokenload/`）：
   绝对打分直接锚定物理容量红线，不因全池同高而虚高：

   $$
   \mathrm{score}_{\mathrm{kv}}(e_i) = 1.0 - u_i^{\mathrm{kv}}, \qquad \mathrm{score}_{\mathrm{tok}}(e_i) = 1.0 - \frac{\min(L_i, C)}{C}
   $$

   其中 $$u_i^{\mathrm{kv}} = \text{KVCacheUsagePercent}_i$$，$$L_i = \text{InFlightLoad.Tokens}_i + T_{\mathrm{uncached}}(e_i)$$，容量阈值 $$C = \text{queueThresholdTokens}$$（默认 `4,194,304` = $$128 \times 32\text{K}$$）。

4. **冷请求分散打分 `no-hit-lru-scorer`**（`scorer/nohitlru/no_hit_lru.go`）：
   当全部候选的前缀命中块数均为 `0` 时，按“从未承接过冷请求 → LRU 队尾最早使用”排位 $$r \in \{0, \ldots, N-1\}$$，赋予 $$\mathrm{score}(e) = 1 - \frac{r}{N-1}$$，把昂贵的冷 Prefill 均匀铺开；若任意候选存在命中，则返回全体中性分 `0.5` 不干扰亲和决策，并在 `PreRequest` 中将中选端点移至 LRU 队首。

### 3. `Picker` 并发同分打散

当多台空闲副本或热点镜像得分相同时，始终取排序第 0 位会导致瞬间并发扎堆命中同一台 Pod。`llm-d-router` 内置两种 `Picker` 化解同分聚集：

- **`max-score-picker`（默认，`picker/maxscore/picker.go`）**：按得分降序、再按 `(Namespace, Name)` 稳定排序后，基于候选节点名称集合计算顺序无关的 FNV-64a `PoolKey`，递增该池原子轮转计数器 `counters[poolKey]`，将每个同分梯队左旋 `counter % tierLen` 位，实现确定性的无冲突轮询打散。
- **`weighted-random-picker`（`picker/weightedrandom/picker.go`）**：面向高并发概率平滑，支持温度参数 $$T > 0$$（默认 `1.0`）与零分探索预算 `explorationBudget`。对所有正分候选（$$s_{\max} = \max_i s_i$$），在对数空间执行数值稳定的 **A-Res 无放回加权采样**（等价于以 $$w_i = (s_i / s_{\max})^{1/T}$$ 为权重取 $$U_i^{1/w_i}$$）：

  $$
  \mathrm{key}_i = \frac{\ln(s_i / s_{\max})}{T} - \ln\!\big(-\ln(U_i)\big), \qquad U_i \sim \mathcal{U}(0, 1)
  $$

  按 $$\mathrm{key}_i$$ 降序截取目标数量；若触发探索概率且存在零分节点，则随机抽取一个零分节点置首，防止冷节点长期饥饿。

<details markdown="1">
<summary>算例：组合打分与 TTFT Load Gate 在热点突发下的选路行为</summary>

设集群有 3 个同构副本 `P0`、`P1`、`P2`，一条 8192 Token 的共享系统提示词请求到达。`P0` 命中全部前缀（$$h_0 = 1.0$$，属于 `sticky`），但在途积压 `240,000` Token、KV 水位 `0.92`、有效排队 `q = 6`；`P1` 命中半数前缀（$$h_1 = 0.5$$，非 `sticky`），在途 `32,000` Token、KV 水位 `0.50`、排队 `q = 0`；`P2` 未命中（$$h_2 = 0.0$$），完全空闲、KV 水位 `0.25`、排队 `q = 0`。取 $$V_P = 16{,}000\;\text{tok/s}$$，`CompletionsPerSecond = 2.0`，`maxTTFTPenaltyMs = 10000` ms，打分权重 $$w_{\mathrm{prefix}} = 2.0,\; w_{\mathrm{queue}} = 1.0,\; w_{\mathrm{kv}} = 1.0$$：

1. **TTFT Load Gate 判定**：
   - `P0` 预估 TTFT 含活跃计算与 6 条排队等待（$$6/2.0 = 3000$$ ms），加上活跃 Token 的 Prefill 耗时总计超过 `15,000` ms；
   - `P1`（`eligibleNonSticky`，KV 水位 $$0.50 < 0.85$$）仅需重算 4096 Token 加在途 32K Token，预估 TTFT 约 $$\frac{32000 + 4096}{16000} \times 1000 \approx 2256$$ ms；
   - 差值 $$15000 - 2256 > 10000$$ ms，触发 `load_override` 打破 `P0` 的缓存亲和，三台节点同时进入 Scorer。
2. **多目标打分汇总**（`queue-scorer` 做 Min-Max 归一化，$$q_{\max}=6, q_{\min}=0$$）：

| 副本 | `prefix-cache`（$$w=2$$） | `queue-scorer`（$$w=1$$） | `kv-cache-util`（$$w=1$$） | 聚合总分 $$S(e)$$ |
| --- | --- | --- | --- | --- |
| **P0**（过载热点） | $$1.00 \times 2 = 2.00$$ | $$\frac{6-6}{6} = 0.00$$ | $$1 - 0.92 = 0.08$$ | $$2.08$$ |
| **P1**（半命中适中） | $$0.50 \times 2 = 1.00$$ | $$\frac{6-0}{6} = 1.00$$ | $$1 - 0.50 = 0.50$$ | **$$2.50$$（选中）** |
| **P2**（冷节点空闲） | $$0.00 \times 2 = 0.00$$ | $$\frac{6-0}{6} = 1.00$$ | $$1 - 0.25 = 0.75$$ | $$1.75$$ |

结果解读：TTFT Load Gate 在 `P0` 过载前及时放开冷候选，组合打分随后优先选中已有半数前缀且无排队的 `P1`，既避免把流量打向零缓存的 `P2`，也不再把 `P0` 推入抢占雪崩。

</details>

---

## 五、PD 分离集群编排与全局 KV 池演进 {#pd-disagg-orchestration}

在混部集群中，执行完第四节的一轮单池选路即可直接把请求发往目标 Pod。当集群将 Prefill 与 Decode 拆分为独立节点池以消除计算—访存相互干扰时（单对点 NIXL RDMA 搬运协议详见[外部 KV 传输篇]({% link _llm/vllm_v1_kv_connector_pd_offload.md %})），选路与执行自然延伸为在线主链路的第三站，包含三层递进协同：

1. **控制面多 Profile 动态编排**：在第四节单池 `SchedulerProfile` 之外套一层编排器，依据候选 Decode 节点的前缀命中情况动态决定是否需要远端 Prefill，按需串联 1 至 3 轮选路。
2. **边缘数据面安全接力**：EPP 返回目标 Decode 节点与 Prefill 路由头后退出数据路径，由目标 Decode Pod 内的 `pd-sidecar` 完成白名单校验、`Prefill → Decode` 两阶段改写与流式透传。
3. **向全局分布式 KV 池演进**：在点对点 HBM 搬运之上引入集群级内容寻址 KV 池，进一步突破单机显存容量边界并松弛网关路由的亲和刚性。

### 1. 控制面动态分离决策（`disagg-profile-handler`）

对所有请求一刀切执行跨池 PD 分离，会让短 Prompt 或 Decode 侧已命中绝大部分前缀的请求白白承担跨机 HTTP 往返、源块锁定与 RDMA 握手开销。因此，控制面的核心思路是**“先选 Decode，按需调 Prefill”**：先挑出最合适的 Decode 目标，算清它本地还剩多少未命中后缀需要计算——剩得少就直接在 Decode 节点原地算完，只有剩得多、确实值得跨池分摊时，再挑一台 Prefill 节点代算并搬运 KV；与此同时，还须守住“Prefill 池故障时拒绝静默回退以保护 Decode TPOT”和“防止客户端伪造内部路由头”两条安全底线。

在 `llm-d-router` 中，这一逻辑由 `disagg-profile-handler`（`pkg/epp/framework/plugins/scheduling/profilehandler/disagg/`）在 `Scheduler.Schedule()` 内包裹并迭代复用第四节的 `SchedulerProfile` 完成，具体拆解为三个环节：

1. **默认 `decode-first` 三阶段编排（`decode → encode → prefill`）**（亦支持无条件先选 Prefill 的 `prefill-first` 模式）：
   - **选定 Decode 目标**：首轮 `Pick()` 仅返回 `decode` Profile（经 `decode-filter` 保留 `decode`、`prefill-decode` 或无角色标签 Pod），运行一轮 `Filter → Scorer → Picker` 选出最优 Decode 端点 `decodeTarget`；若失败则立即中止调度。
   - **按需触发多模态 Encode Profile**：配置了 `encode` Profile 且 `encodeDecider`（如检测多模态输入的 `always-disagg-multimodal-decider`）返回 `true` 时，执行 `encode` Profile 选路。
   - **按需触发 Prefill Profile**：请求路径属于可分离端点（`routing.HasPDRoute` 匹配 OpenAI/Anthropic/Responses 及 vLLM/SGLang `/generate`、gRPC `Generate`）时，调用 `pdDecider.disaggregate(ctx, req, decodeTarget)`：
     - **`prefix-based-pd-decider`**（`prefix_based_pd_decider.go`）读取 `decodeTarget` 上**未加权**的 `CachedBlockCount()`（使 CPU 卸载命中的块同样计入本地已缓存，避免低估缓存而误触远端重算），计算仍需新算的后缀长度：

       $$
       T_{\mathrm{non\_cached}} = T_{\mathrm{in}} - \text{CachedBlockCount}(e_D) \times S_{\mathrm{block}}
       $$

       仅当总输入达到 `promptTokens` 门限且 $$T_{\mathrm{non\_cached}} \ge \text{config.NonCachedTokens}$$ 时才返回 `true`。
     - 决策分离时，将 `PeerEndpointAttributeKey = decodeTarget` 写入请求属性（供 Prefill Profile 内的 `kv-compat-filter` 校验拓扑与 KV 布局兼容性），再运行 `prefill` Profile 选出最优 Prefill Pod；决策不分离时，显式标记 `prefillDeclinedAttributeKey = true` 并将 `profileResults["prefill"] = nil`，交由 `decodeTarget` 本地直算。

2. **故障隔离与防止静默回退（`ProcessResults()`）**：
   严格区分“有意跳过 Prefill（`prefillDeclinedAttributeKey == true`）”与“需要分离但 Prefill 池无可用节点或调度失败”。遇到后者时直接返回错误，防止长上下文请求静默退回纯 Decode 节点强算 Prefill 而拖垮整池 TPOT。

3. **路由头清洗与双写兼容（`PreRequest()`）**：
   先清除任何入站伪造的 Prefill/Encoder 头，再经 `routing.SetRoutingHeader` 同时写入规范头 **`x-llm-d-prefiller-host-port`** 与兼容旧头 **`x-prefiller-host-port`**（以及跨 DP 部署时的 `x-llm-d-prefiller-data-parallel-rank`），保障新旧版本 EPP 与 Sidecar 灰度升级期间无缝互通。

### 2. 边缘数据面接力执行（`pd-sidecar`）

EPP 选出 `(Decode Pod, Prefill Pod)` 对并写回路由头后随即退出数据路径，Envoy 将请求发往目标 Decode Pod 内的轻量 Go 代理容器 **`pd-sidecar`**（`llm-d-router/cmd/pd-sidecar`，默认监听 `8000` 并开启 `--secure-serving=true` TLS，关闭 TLS 时自动支持 HTTP/1.1 + `h2c` gRPC；本地 vLLM Decode 默认端口 `8200`）。这种“中心无状态决策 + 边缘 Sidecar 接力”的分工既消除了中心控制面的长连接与内存瓶颈，又保证 EPP 滚动重启期间正在生成的海量流式连接不受影响。

```mermaid
sequenceDiagram
    participant C as Client
    participant GW as Envoy<br/>Gateway
    participant EPP as EPP<br/>(disagg-profile)
    participant SC as pd-sidecar<br/>(Decode Pod :8000)
    participant P as Prefill Pod<br/>(vLLM NIXL Producer)
    participant D as Decode Pod<br/>(vLLM Consumer :8200)

    C->>GW: POST /v1/chat/completions (stream=true)
    GW->>EPP: ext-proc 选路
    EPP->>EPP: 1. 选 Decode 2. Decider 判未命中后缀<br/>3. 选 Prefill 并写入 Prefill 路由头
    EPP-->>GW: Destination=Decode + Prefill Header

    GW->>SC: 转发原请求 (附 Prefill Header)
    SC->>SC: TakeRoutingHeaderValues + AllowlistValidator<br/>校验目标 host:port 属于 InferencePool
    SC->>P: Clone 请求 (stream=false, CapSingleToken=1,<br/>kv_transfer_params.do_remote_decode=true)
    P->>P: 计算 Prefill KV 并锁定源物理块
    P-->>SC: 单包 JSON (含 kv_transfer_params)

    SC->>D: 恢复原始参数 + 注入 kv_transfer_params
    D->>P: NIXL RDMA Pull KV + Notify 释放源块
    D-->>SC: SSE 流式输出 (按需重写 usage 缓存计数)
    SC-->>GW: 实时流式透传
    GW-->>C: 流式 Token 响应
```

在 `pkg/sidecar/proxy/` 中，把两阶段编排下沉到每个 Decode Pod 边缘后，`pd-sidecar` 需独立承接四类边缘工程职责：**长流式连接承载与跨 Pod 代理复用**、**路由头清洗与 SSRF 越权防护**、**P→D 两阶段请求改写与缓存用量修正**，以及**断流取消传播与多协议连接器适配**。下面按请求进入 Sidecar 后的执行顺序依次拆解这四个边界：

#### 长流式接入与代理复用（`proxy.go`、`dispatch.go`、`options.go`）
- **流式超时配置**：`http.Server` 省略 `ReadTimeout` 与 `WriteTimeout`（保留 `IdleTimeout: 300s`、`ReadHeaderTimeout: 30s`、`MaxHeaderBytes: 1 MiB`、优雅停机 `60s`），避免长思考链流式响应被中途截断；出站 `http.Transport` 默认 `MaxIdleConnsPerHost: 1024`、`IdleConnTimeout: 90s`。
- **路径分流与连接池**：`Server.createRoutes()` 将 6 个 HTTP 推理路径（OpenAI `/v1/{chat/completions,completions,responses}`、Anthropic `/v1/messages`、vLLM `/inference/v1/generate`、SGLang `/generate`）与 3 个 gRPC 方法（`/vllm.Inference/{Generate,GenerateStream}` 及 `sglang` 模式下 `/sglang.api.v1.SglangService/Generate`）统一交由 `disaggregatedPrefillHandler` 处理；`GET /health` 本地返回 `200 OK`，其余非推理路径（`/v1/models`、`/metrics`、`/tokenize`）直接透传本地 `decoderProxy`。指向远端 Prefill/Encode Pod 的反向代理实例由 `1024` 槽位 LRU 复用。

#### 路由头清洗与 SSRF 白名单校验（`dispatch.go`、`allowlist.go`）
- **防伪造剥离**：`TakeRoutingHeaderValues`（`pkg/common/routing/common.go`）读取 Prefill 目标（升级过渡期优先采信旧头 `x-prefiller-host-port`，为空回退规范头 `x-llm-d-prefiller-host-port`；开启 `--enable-prefiller-sampling` 时支持多值随机采样），读取后立即剥离全部新旧及退役内部路由头，防止透传至推理引擎。
- **动态白名单**：开启 `--enable-ssrf-protection` 后，`AllowlistValidator` 通过 Kubernetes Dynamic `SharedInformer`（30s resync）监听 GA 版 `InferencePool`（`inference.networking.k8s.io/v1`），按 `spec.selector.matchLabels` 与 `spec.targetPorts[].number` 拉起核心 `v1` `Pod` Informer，过滤终止态 Pod 并维护合法 `(podIP/podName, targetPort)` 集合。`IsAllowed(hostPort)` 严格校验完整 `host:port`，未命中直接返回 `403 Forbidden`（另提供 `IsAllowedHost` 校验非 pool 端口的 P2P 卸载源）。部署时须留意：`Start()` 仅阻塞等待 `poolInformer` 首次同步，底层 `podInformer` 由回调异步初始化。

#### 默认 `nixlv2` 两阶段改写与用量修正（`connector_nixlv2.go`、`pkg/common/request/tokens.go`）
- **无头安全回退**：请求未携带 Prefill/Encoder 头时，经 `decoderOnlyRequest()` / `deleteCallerPDFlags()` 清除客户端可能伪造的 `kv_transfer_params` 与 `bootstrap_*` 字段，再交本地 `decoderProxy` 执行（携带合法 P2P 源头时转入 `decodeWithP2PSource`）。
- **Prefill 阶段改写与重试**：仅解码必要控制字段（其余负载以 `json.RawMessage` 原字节保留），注入 `kv_transfer_params: {do_remote_decode: true, do_remote_prefill: false, remote_*: null}`，经 `reqcommon.CapSingleToken()` 按 API 类型截断单 Token（Chat 设 `max_tokens`/`max_completion_tokens=1`、Responses 设 `max_output_tokens=1` 且设 `store=false`、统一移除 `min_tokens`/`n`/`stream_options` 并置 `stream=false`）。支持 `--prefill-timeout` 与 `--prefill-max-retries` 对瞬态 `502`/`503`/`504` 重试，并经响应头 `x-llm-d-failed-stage` 向 EPP 回传阶段级故障归因。
- **Decode 恢复与缓存统计修正**：Prefill 返回非 2xx 时直接向客户端透出错误并终止，防止静默退回纯 Decode 节点重算。成功后将不透明的 `kv_transfer_params` 注入保留原始流式与长度参数的 Decode 请求发往本机 vLLM；当 Prefill 响应带回实测 `cached_tokens` / `created_cache_tokens` 时，挂载 `usage.NewResponseWriter` 重写缓存命中统计（修正 Decode 把搬运来的 KV 误计为缓存命中的偏差），其余流式帧零缓冲直出。

#### 取消传播与多协议连接器扩展（`connector_*.go`）
- `preq` 与 `dreq` 均继承原始 `r.Context()`，客户端任意时刻断连都会立即中断下游 HTTP/gRPC 连接并促使 Prefill 侧释放已锁定的源 KV 物理块。
- 除默认的 `nixlv2` 外，`pd-sidecar` 还内置 `shared-storage`、`sglang`、`mooncake`、`offloading` 共 5 种 PD 连接器，以及 `ec-example`、`ec-nixl`、`ec-mooncake` 3 种多模态 EC 连接器，覆盖串行接力与并行握手两类生态。

<details markdown="1">
<summary>横向对照：llm-d 串行 Sidecar 接力与 SGLang 并行 Bootstrap 编排</summary>

对比 `llm-d`（vLLM NIXL）与 `sglang`（`1776e2dc`，`python/sglang/srt/disaggregation/` + `sgl-router`），业界 PD 分离存在两种代表性的编排范式（`llm-d-router` 的 `pd-sidecar` 亦内置了 `sglang`/`mooncake` 并行连接器以兼容后者）：

| 对比维度 | vLLM + `llm-d`（默认串行 Sidecar 接力） | SGLang + `sgl-router`（并行 Bootstrap 编排） |
| --- | --- | --- |
| **驱动节点** | 分布式：每个 Decode Pod 内的 `pd-sidecar` 驱动 P → D 交接，EPP 选路后退出数据路径 | 集中式：`sgl-router` 生成唯一 `bootstrap_room`，将 `(bootstrap_host, bootstrap_port, bootstrap_room)` 同时注入 P 与 D 请求并**并行派发** |
| **握手与传输准备** | 串行：先完成 Prefill 计算并拿到 `kv_transfer_params`（含源块号与引擎地址），再发起 Decode 请求拉取 KV | 并行重叠：Decode 立即查询 Prefill 内嵌 HTTP `CommonKVBootstrapServer`（`/route`）发现对端 Rank 拓扑、提前分配目的显存槽，通过 ZMQ 控制通道协同 Mooncake/NIXL/Mori 搬运 |
| **对网关的侵入性** | 低：Envoy 标准 `ext-proc` 透传即可，数据面与控制面严格解耦，支持按前缀命中动态跳过 Prefill | 中：路由代理需深度理解 PD 协议并托管并发双流生命周期，但省去一次 P→Sidecar→D 的串行控制面往返 |

</details>

### 3. 向全局分布式 KV 池演进

前两小节落地的点对点 PD 传收（NIXL 在 Prefill 与 Decode 的 GPU HBM 之间直接搬运）消除了计算与访存阶段的相互干扰，但跨请求的前缀复用仍受限于单机 HBM 容量——高并发下稍冷的会话上下文很快被淘汰重算，也迫使第四节的路由器对特定热节点保持强亲和约束。为此，工业界进一步演进出**以 KV Cache 为中心的全局池化架构**，代表方案包括 **vLLM 分层卸载栈（`MultiConnector` 组合 NIXL + `OffloadingConnector`）** 与 **Mooncake（Mooncake Store + Transfer Engine + Conductor）**：

```d2
direction: right

p2p: 模式 A：点对点 PD 传收 (vLLM + NIXL) {
  class: group
  direction: down
  p1: Prefill Pods\n(HBM 暂存源块 + 租约锁定) {class: stage}
  d1: Decode Pods\n(NIXL RDMA Pull 后通知释放) {class: stage}
  p1 -> d1: 请求级一次性搬运\n跨请求复用受限于单机 HBM {class: edge-label}
}

global: 模式 B：全局分布式 KV 池 (Mooncake Store / 多级 Tiering) {
  class: group
  direction: down
  p2: Prefill 池\n(拉取历史前缀，仅算未命中后缀) {class: stage}
  pool: 全局分布式 KV 池\n汇聚集群闲置 CPU DRAM / NVMe SSD\n内容寻址块索引 + Multi-NIC RDMA {class: rank}
  d2: Decode 池\n(按需跨节点拉取完整 KV) {class: stage}
  p2 <-> pool: 读历史前缀 / 异步写回新块 {class: edge-label}
  pool -> d2: 高速 RDMA 拉取完整 KV {class: edge-label}
}
```

全局 KV 池带来两项系统级收益：其一，将集群中大量闲置宿主机 CPU DRAM 与本地 NVMe 聚合成统一内容寻址池，把热前缀保留周期从分钟级拉长至小时级；其二，**显著松弛网关路由的亲和刚性**——任意空闲 Prefill 或 Decode 副本都可跨机拉取已缓存前缀，使第四节的负载均衡与热点打散得以在更大候选空间内生效。关于全局 KV 池的定量**算力—带宽盈亏平衡条件**，将在下一章结合具体硬件带宽与模型 KV 字节数展开推导。

---

## 六、总结与源码导航 {#routing-summary}

大规模推理集群的调度与编排体系依托“双后台状态底座 + 单向在线请求主链路”协同运转，可以收束为三条核心工程原则：

1. **状态底座解耦同步并消除空窗**：`DataLayer` 高频预过滤抓取维护实时负载视图，跨语言 ZMQ KV-Events 经“规范键 + `engineKey → []requestKey` 翻译表”屏蔽引擎哈希差异；在线特征层再通过 `PrefixCacheMatchInfo`、`SpeculativeIndex` 与 `inflight-load-producer` 填平抓取与事件回传空窗。
2. **集中流控与多目标选路守住 SLO 并破除热点**：`FlowController` 单协程 Actor 将排队上收至网关，结合三层队列、双模式饱和度检测与在途驱逐守住多租户底线；`SchedulerProfile` 经 TTFT Load Gate、多目标归一化打分与确定性/A-Res 同分打散，在缓存局部性与负载均衡之间取得动态平衡。
3. **控制面动态编排与边缘接力解耦 PD 数据面**：`disagg-profile-handler` 外层按需复用单池选路内核，依据未加权 `CachedBlockCount()` 动态决定是否拆分远端 Prefill；`pd-sidecar` 配合 GA `InferencePool` SSRF 白名单与 `nixlv2` 两阶段改写在 Decode Pod 边缘完成安全接力，使控制面与长流式数据面彻底解耦。

### 源码导航

| 主题 | 锁定基线源码入口 |
| --- | --- |
| EPP `ext-proc` 流处理与 `Director` 请求流水线 | `llm-d-router`: `pkg/epp/handlers/{server.go,request.go,response.go}`、`pkg/epp/requestcontrol/{director.go,request_control_config.go,plugin_executor.go,admission.go}` |
| `DataLayer` 遥测采集与引擎指标映射 | `llm-d-router`: `pkg/epp/datalayer/{runtime.go,collector.go}`、`pkg/epp/framework/plugins/datalayer/{source/metrics/datasource.go,extractor/metrics/{extractor.go,factories.go}}` |
| 跨语言 KV-Events 订阅、规范键翻译与三类索引后端 | `llm-d-router`: `pkg/kvevents/{zmq_subscriber.go,subscriber_manager.go,pool.go,event_dedup_filter.go,partial_block_anchor.go,engineadapter/{vllm_adapter.go,sglang_adapter.go,vllm_msgpack.go}}`、`pkg/kvcache/{indexer.go,prefix_match.go,speculative.go,backend.go,kvblock/{token_processor.go,in_memory.go,lru_store.go,walk.go,cost_aware_memory.go,redis.go}}` |
| `PrefixCacheMatchInfo` 契约与在途负载记账 | `llm-d-router`: `pkg/epp/framework/plugins/datalayer/attribute/prefix/data_types.go`、`pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/producer.go` |
| Flow Control 三层队列、饱和度检测与在途驱逐 | `llm-d-router`: `pkg/epp/flowcontrol/{controller/controller.go,controller/internal/{processor.go,item.go,reclamation.go},registry/registry.go,queue/priorityqueue.go}`、`pkg/epp/framework/plugins/flowcontrol/{fairness/,ordering/,usagelimits/,saturationdetector/}` |
| 单池调度循环、TTFT Load Gate、多目标打分与 Picker | `llm-d-router`: `pkg/epp/scheduling/{scheduler.go,scheduler_profile.go}`、`pkg/epp/framework/plugins/scheduling/{filter/prefixcacheaffinity/plugin.go,scorer/prefix/plugin.go,scorer/queuedepth/queue.go,scorer/kvcacheutilization/kvcache_utilization.go,scorer/tokenload/token_load.go,scorer/nohitlru/no_hit_lru.go,picker/maxscore/picker.go,picker/weightedrandom/picker.go}` |
| PD 分离 Profile 与 Decider | `llm-d-router`: `pkg/epp/framework/plugins/scheduling/profilehandler/disagg/{disagg_profile_handler.go,prefix_based_pd_decider.go,kv_compat.go}` |
| Decode Sidecar 代理、GA 白名单与多协议连接器 | `llm-d-router`: `cmd/pd-sidecar/main.go`、`pkg/sidecar/proxy/{options.go,proxy.go,proxy_helpers.go,dispatch.go,allowlist.go,connector_nixlv2.go,connector_pd_common.go,vllm_grpc.go}`、`pkg/common/{routing/common.go,request/tokens.go}` |
| vLLM KV-Events 发布、指标与前端准入兜底 | `vllm`: `vllm/v1/core/{block_pool.py,kv_cache_manager.py,sched/scheduler.py}`、`vllm/distributed/kv_events.py`、`vllm/v1/metrics/loggers.py`、`vllm/v1/engine/async_llm.py` |
| SGLang KV-Events、RadixAttention 与 `sgl-router` 对照 | `sglang`: `python/sglang/srt/disaggregation/{kv_events.py,common/conn.py}`、`python/sglang/srt/mem_cache/{radix_cache.py,events.py}`、`sgl-router/src/state/kv_events/{tree.rs,hash.rs,subscriber.rs}` |

### 系列前后衔接

- **承上（推理引擎与跨实例数据面）**：本章建立在[外部 KV 传输、PD 分离与分层卸载]({% link _llm/vllm_v1_kv_connector_pd_offload.md %})的 NIXL / `OffloadingConnector` 协议与[大规模 MoE 分布式并行]({% link _llm/vllm_v1_distributed_moe.md %})的跨 DP 边界之上，将单套引擎能力升级为具备全局前缀视野与多租户隔离的云原生集群控制面。
- **启下（定量建模、扩缩容与压测标定）**：本章重点解决了在线请求路径上的状态感知、流控保护、多目标选路与跨池编排；紧接着在[推理集群容量建模与弹性压测标定]({% link _llm/llm_cluster_capacity_autoscaling_and_benchmarking.md %})中，将从排队论与定量建模视角切入，系统推导二维受限排队、P:D 资源配比、延迟预测模型、KEDA + EPP 扩缩容控制律以及基于 `vllm/benchmarks/` 的 Goodput 与 Pareto 容量标定方法。

---

## 参考资料与版本边界

- **`llm-d` 生态锁定基线**：
  - `llm-d-router`：`8baa9fa2e85452efaddea95e12e78ad7fe8d97cc`（2026-12-10，已整合 EPP、`pkg/{kvcache,kvevents}` 与 `cmd/pd-sidecar`）
- **推理引擎锁定基线**：
  - `vllm`：`0c81a0371f586cc50a0daad6d216fbac21cf1a2d`（2026-10-29）
  - `sglang`：`1776e2dcf8ec663054901e0e371eedd546cd00f3`（2026-10-28）
- **外部系统对照**：关于全局分布式 KV 池与 Conductor 架构的对比，参考 Moonshot AI 公开论文 *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*（FAST '25）。
