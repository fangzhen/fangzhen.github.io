---
layout: post
title: 推理集群容量建模与弹性压测标定
tags: llm vllm llm-d sglang autoscaling capacity benchmarking
date: 2026-12-11
featured: false
invisible: true
---

* TOC
{:toc}

上一章[推理集群调度、KV 感知路由与 PD 编排]({% link _llm/llm_cluster_routing_and_pd_orchestration.md %})围绕在线请求路径拆解了网关分层、增量 KV-Events 前缀索引、PD 分离边缘编排以及单协程 Actor 集中流控。具备精细选路与流控能力之后，大规模推理集群在规划、运行与验收阶段还面临四类紧耦合的定量工程问题：

- **容量边界与 P:D 配比缺乏静态锚点**：连续批处理引入了算力、HBM 带宽、KV 显存容量与跨池 RDMA 传输四重约束，一旦到达率越过饱和拐点，抢占重算与缓存失效会引发 Goodput 急剧坍塌；同时，PD 分离架构下的最优副本比例高度依赖有效输入输出比与前缀命中率。
- **传统启发式打分难以直接兑现延迟 SLO**：仅凭队列长度与 KV 利用率的线性加权，只能表达“相对轻重”，无法定量回答“把这条 8K 请求派往该副本后，其 P90 TTFT 与 TPOT 是否仍落在业务 SLO 之内”。
- **通用监控指标在弹性扩缩容中失真**：常规 `GPU-Util` 在低并发 Decode 与异步 KV 拉取阶段均会产生误导，而排队拐点上的延迟尖峰容易导致 HPA 剧烈过冲与前缀缓存抖动；冷启动长达数分钟的权重加载与图捕获进一步压缩了响应窗口。
- **孤立吞吐压测掩盖真实可交付容量**：忽视 Open-loop 到达过程、前缀复用拓扑、流式指标精确口径或客户端压测器饱和，容易高估集群上线后的稳态承压能力。

本章以定量建模与闭环控制为主线，代码实现锁定 **`llm-d`**（`733f17d8`）、**`llm-d-router`**（`8baa9fa2`）、**`llm-d-latency-predictor`**（`51e801ac`）及 **`vllm`**（`0c81a0371`），并在压测标定与缓存复位机制处对照 **`sglang`**（`1776e2dc`）。全文按**“二维受限排队与 P:D 配比模型（一）→ 在线延迟预测与 SLO 裕度路由（二）→ 推理信号扩缩容控制律与冷启动治理（三）→ 压测方法论与 Goodput / Pareto 容量标定（四）→ 总结与源码导航（五）”**展开，补齐集群侧“规划—预测—伸缩—标定”的工程闭环。

---

## 一、推理集群容量建模与 P:D 资源配比 {#capacity-and-pd-sizing}

在大规模推理集群上线前，需先从定量模型确立物理容量锚点。本节依次建立三层静态分析工具：首先拆解连续批处理的二维受限排队特征与 Goodput 坍塌机理，明确过载早拒边界；随后推导 PD 分离架构下 Prefill、Decode 与跨池传输的三重容量下界及初始 P:D 配比；最后给出全局分布式 KV 池相对原地重算的带宽盈亏平衡条件。

### 1. 二维受限排队模型与 Goodput 坍塌机理

经典 Web 服务常以固定服务时间的 M/M/1 或 M/M/c 排队模型估算等待时延，而 LLM 连续批处理推理在两处显著偏离这一假设：

- **批处理非线性服务曲线**：小批量 Decode 处于内存带宽受限区，单步延迟 $$t_{\mathrm{step}}(B)$$ 随并发批量 $$B$$ 缓慢爬升；一旦跨过算力拐点，或同一迭代步内混入长 Chunked Prefill，单步耗时会迅速抬升，拖慢同批次全部活跃请求的 ITL（Inter-Token Latency，相邻输出 Token 间隔）。
- **算力与 KV 显存二维硬约束**：设集群稳态请求到达率为 $$\lambda$$（req/s），单请求平均端到端耗时为 $$\overline{T}_{\mathrm{e2e}}$$，平均输入与输出长度分别为 $$L_{\mathrm{in}}$$、$$L_{\mathrm{out}}$$，单个 Token 跨全层占用的 KV Cache 字节数为 $$b_{\mathrm{token}}$$。由 Little's Law，集群平均活跃请求数为 $$N_{\mathrm{active}} = \lambda \cdot \overline{T}_{\mathrm{e2e}}$$，每条活跃请求在生命周期内平均占用约 $$L_{\mathrm{in}} + \frac{1}{2}L_{\mathrm{out}}$$ 个 Token 的显存块（假设生成速率近似均匀），因此全池平均驻留 KV 显存必须满足：

$$
\overline{M}_{\mathrm{kv}} \approx \lambda \, \overline{T}_{\mathrm{e2e}} \cdot \left(L_{\mathrm{in}} + \frac{L_{\mathrm{out}}}{2}\right) b_{\mathrm{token}} \le M_{\mathrm{pool}}^{\mathrm{kv}}
$$

当到达率 $$\lambda$$ 逼近算力或显存任一维度的饱和阈值 $$\lambda^*$$ 时，系统不仅呈现常规排队论中的双曲线延迟发散，还会触发三重连锁正反馈，令有效吞吐（Goodput）急剧坍塌：

1. **显存抢占放大有效算力负载**：活跃请求累积触顶 $$M_{\mathrm{pool}}^{\mathrm{kv}}$$ 后，vLLM 调度器频繁触发抢占（`vllm:num_preemptions` 飙升）；被驱逐请求的 KV 块遭到回收，恢复时必须重算全部历史上下文，额外放大集群的总 Prefill 计算需求，使有效服务速率进一步下降。
2. **前缀缓存存活期骤降**：高显存水位急剧压缩空闲块池与 LRU 驻留周期（`vllm:kv_block_lifetime_seconds` 坍缩），多轮对话和共享系统 Prompt 在下一轮到达前就被淘汰，原本由前缀缓存节省的算力重新回流为刚性计算负担。
3. **僵尸请求吞噬尾延迟**：请求在队列中等待数秒后才排上 GPU，但客户端早已超时断连；若网关与 Sidecar 未能及时向下游传播取消信号，GPU 仍在为无人消费的流式响应执行无效自回归生成。

在上一章[网关集中流控与过载保护]({% link _llm/llm_cluster_routing_and_pd_orchestration.md %}#gateway-flow-control)中，`llm-d-router` 通过 3 层队列、双模式饱和度检测与在途驱逐守住了过载底线。从排队定量视角看，面对携带硬 TTFT 上限的交互式流量，还可引入类似 Mooncake Conductor 的**预测式早拒**判断：依据候选副本待算 Token 积压 $$Q_{\mathrm{tok}}$$、未命中输入长度 $$L_{\mathrm{in}}^{\mathrm{eff}}$$、单副本有效 Prefill 速率 $$C_P$$ 与跨池搬运耗时 $$T_{\mathrm{xfer}}$$，预估首 Token 延迟：

$$
\hat{T}_{\mathrm{TTFT}} \approx \frac{Q_{\mathrm{tok}} + L_{\mathrm{in}}^{\mathrm{eff}}}{C_P} + T_{\mathrm{xfer}}
$$

当全池所有候选副本均满足 $$\hat{T}_{\mathrm{TTFT}} > \mathrm{SLO}_{\mathrm{TTFT}}$$ 时，提前拒绝边际请求或触发业务降级，能够阻止集群越过拐点跌入 Goodput 坍塌区。下文将在在线延迟预测一节进一步展开 `llm-d-latency-predictor` 的实现：借助特征交互与空队列/排队分段回归，将这类估算精确至分位数级别。

### 2. PD 分离集群的静态容量边界与配比模型

将 Prefill 与 Decode 拆分为独立节点池后，两阶段消除了同步算力干扰，但资源边界由“弹性共享”转为“硬隔离”：P 池偏小会使请求在 Prefill 阶段排队长尾并大幅推高 TTFT，导致 D 池 GPU 长期闲置；D 池偏小则会使 P 侧计算完的 KV 块迟迟无法被拉走，造成源块长期锁定甚至租约超时。合理估算初始 P:D 配比是上线前的首要工作。

沿用前文符号，记集群平均前缀缓存命中率为 $$\rho_{\mathrm{hit}} \in [0, 1)$$，则实际消耗 Prefill 算力的有效输入长度为：

$$
L_{\mathrm{in}}^{\mathrm{eff}} = (1 - \rho_{\mathrm{hit}}) \, L_{\mathrm{in}}
$$

在各自满足目标 SLO 的前提下，经单副本压测标定得到：单个 Prefill 副本的有效输入处理吞吐为 $$C_P$$（tok/s，受 Tensor Core 算力与 $$\mathrm{SLO}_{\mathrm{TTFT}}$$ 约束），单个 Decode 副本的有效输出生成吞吐为 $$C_D$$（tok/s，受 HBM 带宽与 $$\mathrm{SLO}_{\mathrm{TPOT}}$$ 约束），单个 Decode 副本可供 KV Cache 使用的净显存容量为 $$M_{\mathrm{gpu}}^{\mathrm{kv}}$$。稳态集群同时须满足三项容量下界：

1. **Prefill 算力下界**：

   $$
   N_P \ge \left\lceil \frac{\lambda \, L_{\mathrm{in}}^{\mathrm{eff}}}{C_P} \right\rceil
   $$

2. **Decode 带宽与显存双下界**：Decode 阶段平均驻留时长为 $$\overline{T}_{\mathrm{dec}} \approx L_{\mathrm{out}} \cdot \overline{\mathrm{TPOT}}$$，由 Little's Law 可得全池并发 Decode 请求数为 $$\lambda \, \overline{T}_{\mathrm{dec}}$$，因此：

   $$
   N_D \ge \left\lceil \max\!\left(\frac{\lambda \, L_{\mathrm{out}}}{C_D},\; \frac{\lambda \, \overline{T}_{\mathrm{dec}} \, \left(L_{\mathrm{in}} + \frac{1}{2}L_{\mathrm{out}}\right) b_{\mathrm{token}}}{M_{\mathrm{gpu}}^{\mathrm{kv}}}\right) \right\rceil
   $$

3. **跨池 KV 传输可行性下界**：每条触发远端 Prefill 的请求须将未在 Decode 侧命中的 KV 块跨节点移交，全集群跨池总传输字节率上限为 $$R_{\mathrm{kv}} \le \lambda \, L_{\mathrm{in}} \, b_{\mathrm{token}}$$。若单机 RDMA 有效吞吐为 $$B_{\mathrm{nic}}$$，则单请求 KV 搬运时延 $$T_{\mathrm{xfer}} = \frac{L_{\mathrm{in}} b_{\mathrm{token}}}{B_{\mathrm{nic}}}$$ 必须显著低于 $$\mathrm{SLO}_{\mathrm{TTFT}}$$，同时集群跨池聚合带宽须覆盖 $$R_{\mathrm{kv}}$$；否则网络链路先于算力饱和，须采用低 KV 体积架构（如 MLA、FP8 KV 量化）或回退混部。

在显存裕度充足、带宽与算力主导的典型工况下，最优副本比值近似收敛为：

$$
\frac{N_P}{N_D} \approx \frac{L_{\mathrm{in}}^{\mathrm{eff}}}{L_{\mathrm{out}}} \cdot \frac{C_D}{C_P}
$$

该表达式清晰指明了 P:D 配比随业务形态剧烈漂移的规律：**有效输入/输出长度比 $$L_{\mathrm{in}}^{\mathrm{eff}} / L_{\mathrm{out}}$$ 与前缀命中率 $$\rho_{\mathrm{hit}}$$ 直接决定集群偏向 P 重型还是 D 重型**。RAG 与文档摘要属于长输入短输出负载，P 池占比更高；长思考链推理（CoT / Reasoning）输出可达数千至上万 Token，或 Agent 场景下前缀命中率高达 $$75\%+$$ 时，计算重心明显倒向 D 池。

<details markdown="1">
<summary>算例：三类典型在线业务下的 P:D 配比估算与前缀缓存杠杆效应</summary>

假设某模型在同构 GPU 副本规格下（P 副本与 D 副本单卡数相同），满足 SLO 约束的压测有效吞吐分别为 $$C_P = 24{,}000\;\text{tok/s}$$、$$C_D = 3{,}000\;\text{tok/s}$$（即 $$C_D / C_P = 1/8$$），且 Decode 显存未触及上限。对比到达率同为 $$\lambda = 20\;\text{req/s}$$ 的三类业务：

| 业务形态 | $$L_{\mathrm{in}}$$ | 命中率 $$\rho_{\mathrm{hit}}$$ | 有效计算 $$L_{\mathrm{in}}^{\mathrm{eff}}$$ | $$L_{\mathrm{out}}$$ | 所需 $$N_P$$ | 所需 $$N_D$$ | 配比 $$N_P : N_D$$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **长文档 RAG / 摘要** | $$12{,}000$$ | $$0.20$$ | $$9{,}600$$ | $$300$$ | $$\lceil 20 \times 9600 / 24000 \rceil = 8$$ | $$\lceil 20 \times 300 / 3000 \rceil = 2$$ | **$$4 : 1$$（P 重型）** |
| **高复用多轮 Agent** | $$16{,}000$$ | $$0.75$$ | $$4{,}000$$ | $$400$$ | $$\lceil 20 \times 4000 / 24000 \rceil = 4$$ | $$\lceil 20 \times 400 / 3000 \rceil = 3$$ | **$$4 : 3$$（均衡型）** |
| **长思考链深度推理** | $$1{,}500$$ | $$0.20$$ | $$1{,}200$$ | $$3{,}000$$ | $$\lceil 20 \times 1200 / 24000 \rceil = 1$$ | $$\lceil 20 \times 3000 / 3000 \rceil = 20$$ | **$$1 : 20$$（D 重型）** |

结论判读：
- 相同 $$20\;\text{req/s}$$ 流量下，RAG 与深度推理所需总卡数与 P:D 比例出现大幅反转（$$4:1$$ 变至 $$1:20$$）；
- 对比 RAG 与高复用 Agent 可见，当 KV 感知路由把 $$\rho_{\mathrm{hit}}$$ 提升至 $$75\%$$ 时，即便输入增至 16K，P 池需求仍能压缩一半以上；线上流量形态一旦变化，静态配比必须交由独立弹性扩缩容或潮汐重平衡动态修正。

</details>

### 3. 全局 KV 池的算力—带宽盈亏平衡边界

当业务进一步采用[上一章讨论的全局分布式 KV 池]({% link _llm/llm_cluster_routing_and_pd_orchestration.md %}#pd-disagg-orchestration)（如 vLLM `OffloadingConnector` 多级卸载或 Mooncake Store）将前缀沉淀至集群 CPU DRAM / NVMe SSD 时，容量规划还需校核**拉取缓存与本地重算的盈亏平衡条件**。沿用单副本有效 Prefill 速率 $$C_P$$（tok/s，取对应上下文长度下的等效值），对长度为 $$L$$ 的远端前缀，读取总耗时低于直接 Prefill 重算的充要条件为：

$$
\frac{L \cdot b_{\mathrm{token}}}{B_{\mathrm{xfer}}} < \frac{L}{C_P} \iff B_{\mathrm{xfer}} > C_P \cdot b_{\mathrm{token}}
$$

其中 $$B_{\mathrm{xfer}}$$ 为单副本从远端 KV 池读取数据的有效网络或 PCIe 带宽。该不等式清晰刻画了不同模型架构部署分布式 KV 池时收益悬殊的原因：
- **大头数 GQA 模型**（单 Token KV 体积达数百 KB）：在 25–100 Gbps 以太网下，$$B_{\mathrm{xfer}} / b_{\mathrm{token}}$$ 可能低于 GPU Tensor Core 的重算速率，跨机拉取反而慢于原地重算；
- **MLA 低秩压缩或 FP8 KV 量化模型**（如 DeepSeek 系列）：$$b_{\mathrm{token}}$$ 缩小了一个数量级，在 200–400 Gbps RDMA 网络下远端读池速率可数倍快于重算，全局 KV 池才能真正把网络带宽转化为 Prefill 算力扩容。

静态配比公式给出了上线初期的资源锚点，但真实生产流量的输入分布、缓存命中率与突发波峰每分钟都在波动。要让集群在动态负载下持续逼近理论容量上限，需要在线闭环的两根支柱：**请求级延迟预测与 SLO 裕度路由**，以及**面向推理信号的弹性扩缩容**。

---

## 二、在线延迟预测与 SLO 裕度感知路由 {#latency-prediction-slo}

在上一章构建的[推理集群网关与 KV 感知选路体系]({% link _llm/llm_cluster_routing_and_pd_orchestration.md %}#kv-aware-routing)中，队列深度、KV 水位与前缀命中率经线性加权后能够判断候选副本的“相对轻重”，但在连续批处理的非线性延迟曲线下，这类启发式打分难以定量回答“把这条 8K 请求派往该副本后，其首字延迟与生成间隔是否仍落在业务承诺之内”。

在线服务通常用 **SLO（Service Level Objective，服务等级目标）** 约束可接受的量化延迟上限（如 P90 TTFT $$\le 1000\;\text{ms}$$、P90 TPOT $$\le 40\;\text{ms}$$），而 **SLO 裕度（SLO Headroom）** 度量目标上限减去预测延迟后剩余的安全空间（$$h = \mathrm{SLO} - \widehat{\mathrm{Latency}}$$）：正裕度表示预测达标且尚有余量，负裕度表示预测违约及超时幅度。`llm-d` 为此在上一章同一套 EPP 流水线中接入独立预测微服务 **`llm-d-latency-predictor`** 以及 `llm-d-router` 的 `predictedlatency`、`slo-headroom-tier-filter`、`latency-scorer` 插件，建立“在线预测 → 裕度选路 → 真实观测回流 → 增量重训”的自学习闭环。本节先说明这套机制如何嵌入上一章的 EPP 流水线并完整运转，再依次拆解双服务读写分离架构、预测模型与特征设计，以及 Router 侧批量合并客户端与 SLO 裕度打分规则。

### 1. 嵌入 EPP 流水线的预测与训练闭环

本节的延迟预测与 SLO 选路机制直接复用上一章[网关五阶段请求流水线]({% link _llm/llm_cluster_routing_and_pd_orchestration.md %}#cluster-gateway-datalayer)与[集群状态底座]({% link _llm/llm_cluster_routing_and_pd_orchestration.md %}#cluster-state-foundation)，以可插拔组件的形式扩展其三个关键阶段，并向下一节的弹性扩缩容输出预测信号（各扩展组件的内部机制将在随后第 2、3、4 小节依次展开）：

| EPP 流水线阶段 | 上一章基础能力（状态底座与启发式选路） | 本节扩展能力与各小节对应位置 |
| --- | --- | --- |
| **特征注入（Phase-2 `DataProducer`）** | 产出副本 `DataLayer` 遥测（队列/KV%）、`PrefixCacheMatchInfo` 前缀命中与 `InFlightLoad` 在途负载 | 接入 `PredictedLatency.Produce()`：经插件依赖 DAG 消费上述三类基础特征并锁定在途快照，由 **`latencypredictorclient`（含 `Coalescer` 1ms 跨请求合批，第 4 小节）** 调用 **`Prediction Server`（列式构表与 P90 / `QueueGatedModel` 推理，第 2、3 小节）** 算出各副本 `(predTTFT, predTPOT)` 与双维度 SLO 裕度，写入 `LatencyPredictionInfo` |
| **单池选路（`Filter → Scorer → Picker`）** | `prefix-cache-affinity-filter` 与 `prefix / queue / kv / token-load` 线性加权打分，交由 `Picker` 同分打散 | 在前置过滤之后顺序嵌入 **`slo-headroom-tier-filter`** 与 **`latency-scorer`**（第 4 小节）：前者将候选拆分为 `positive`（双达标）与 `negative` 层并保留 1% 探索通道，后者按五档优先级分桶执行 `least`（Bin-Packing）或 `most`（最大余量）打分后交由 `Picker` 落点；无预测结果时 Filter 透传全集、Scorer 自动回退至 `(kv, queue, prefix)` 启发式打分 |
| **派发前与响应观测（`PreRequest` / `ResponseBodyProcessor`）** | 记录在途负载与乐观前缀，流结束或断连时执行清理回收 | 复用同一生命周期钩子：在 `PreRequest` 留存派发快照与端点最小 TPOT SLO 约束，在流式首 Token 与流结束两个时刻分别采集实测 `TTFT` 与 `TPOT`，经客户端后台分层抽样批量回流 **`Training Server`（3D 分层桶 + P90 分位数周期重训与热发布，第 2、3 小节）**，同时向 Prometheus 上报预测与实测直方图（供第三节 KEDA 消费） |

整套系统围绕两条交织的时间线持续运转：一条是**单条请求的在线预测、选路与观测回流链路**（微秒至秒级），另一条是**预测模型的冷启动、周期重训与热同步链路**（分钟至小时级）。

```mermaid
sequenceDiagram
    participant EPP as EPP (PredictedLatency + Scheduler)
    participant Pred as Prediction Server (:8001)
    participant VLLM as 目标 vLLM Pod
    participant Train as Training Server (:8000)

    Note over EPP: 1. Produce(): 收集 DataLayer /<br/>Prefix / InFlightLoad 防偏移快照
    EPP->>Pred: 2a. latencypredictorclient + Coalescer<br/>POST /predict/bulk/strict (1ms 跨请求合批)
    Note over Pred: 列式 NumPy 构表 → 无锁推理<br/>全量模型或 QueueGatedModel 分流
    Pred-->>EPP: 返回各副本预测 P90 TTFT / TPOT
    Note over EPP: 2b. 算双维 SLO 裕度写入 LatencyPredictionInfo<br/>3a. Filter: 留 positive (1% 探索 negative)<br/>3b. Scorer: 五档分桶 + least/most → Picker 落点<br/>3c. PreRequest(): 留存派发快照与最小 TPOT 约束
    EPP->>VLLM: 转发推理请求 (经 Envoy 数据面)

    VLLM-->>EPP: 流式首 Token 响应帧
    Note over EPP: 4a. 记实测 TTFT → 写 TTFT 样本至缓冲<br/>刷新 lastSeenMetrics 供 Decode 阶段使用

    VLLM-->>EPP: 后续 Token 帧直至 EndOfStream
    Note over EPP: 4b. 算请求均值 TPOT → 写 TPOT 样本至缓冲<br/>上报 Prometheus 预测/实测延迟直方图

    EPP--)Train: 后台定时 Flush: 分层抽样批量回流<br/>POST /add_training_data_bulk (202)
    Note over Train: 5. 写入 3D 分层环形桶 (90/10 切分)<br/>满 10 条引导 / 每 1800s 满 1000 条重训与评估
    Train-->>Pred: 6. ModelSyncer 每 10s 轮询拉取新工件<br/>校验后原子切换内存模型引用
```

#### 在线主链路：单条请求的预测、选路与双点观测回流

结合 `predictedlatency/`（`dataproducer_hooks.go`、`prediction.go`、`requestcontrol_hooks.go`、`training.go`）、`latencypredictorclient/`、`filter/sloheadroomtier/` 与 `scorer/latency/` 的协同实现，一条请求沿四个连续步骤完成预测、选路与反馈采样：

1. **特征拼装与防偏移快照（`Produce()`）**：
   `PredictedLatency` 在 `Consumes()` 中显式声明 `TokenizedRequest`、`PrefixCacheMatchInfo` 与 `InFlightLoad`（开启多模态特征时含 `EncoderCacheMatchInfo`）为 `Required` 依赖，由启动期 DAG 保证它在分词器、前缀索引和在途负载生产者之后运行。进入 `Produce()` 后，插件解析请求头中的 TTFT/TPOT SLO，为每个候选副本读取前缀命中比例 `MatchBlocks / TotalBlocks`，并**在此刻一次性拍下各副本的 `InFlightLoad` 快照**存入请求上下文（`inFlightLoadForEndpoints`）。选择在 DAG 有序的 `Produce()` 而非 `PreRequest()` 采样在途负载，是为了避免多个无序 `PreRequest` 钩子提前把当前请求自身计入在途负载，确保**在线预测特征与后续回流的训练特征口径严格一致**。此外，尚未完成首次 Prometheus 抓取的新端点会由 `scrapedEndpointsOnly()` 过滤，跳过预测调用以免全零指标污染选路。
2. **跨请求合批预测与 SLO 裕度计算（`generatePredictions()` → `Prediction Server`）**：
   插件为全部已抓取候选副本组装特征向量，经 `latencypredictorclient` 的 `PredictBulkStrict()` 发出批量请求；高并发下客户端 `Coalescer` 在 `1ms` 窗口内进一步将多条并发请求的候选评估行合并为单次超级批量 RPC 发往 `Prediction Server`（详见第 4 小节）。`Prediction Server` 在锁外以列式 NumPy 构造特征表，按当前模型态（全量模型或 `QueueGatedModel` 队列门控分段模型，详见第 3 小节）返回各副本的 P90 `(predTTFT, predTPOT)`。EPP 收到响应后统一读取当前时钟，扣除请求入站至今的已流逝耗时 `elapsedMs`，结合本请求 SLO 与目标副本在途请求的最小 TPOT SLO 算出 `ttftHeadroom` 与 `tpotHeadroom`（非流式请求或 Prefill 角色节点将 TPOT 裕度置 0 并标记有效），写入各端点的 `LatencyPredictionInfo` 属性。
3. **两级 SLO 裕度选路与派发前留档（`Filter` → `Scorer` → `Picker` → `PreRequest()`）**：
   `Scheduler` 在上一章的前置过滤（如健康检查与 `prefix-cache-affinity-filter`）之后，依次运行两级 SLO 感知插件完成目标副本决策（详细公式与边界见第 4 小节）：
   - **`slo-headroom-tier-filter`（过滤参赛资格）**：读取各端点的 `LatencyPredictionInfo`，将候选划分为 `positive`（双维度裕度均为非负）与 `negative` 两层；常规路径（99%）仅放行达标的 `positive` 层，同时保留 `1%` 的探索概率放行 `negative` 层，防止曾短暂过载的副本恢复后因持续得不到新观测而陷入预测死锁。若全池尚无有效预测（冷启动或预测服务异常），过滤器透传全部候选。
   - **`latency-scorer` 与 `Picker`（分桶排序与落点）**：对通过过滤的候选实施五档优先级分桶（`positive` 优先，其次 `idle`，随后三类违约桶），仅对最高非空桶按 `TTFT`/`TPOT` 权重归一化融合，再依 `least`（默认，优先选裕度最小的达标副本以实现 Bin-Packing 省卡与缓存聚焦）或 `most`（优先选裕度最大的副本以追求极速响应）输出得分，交由上一章的 `Picker` 完成同分打散与最终落点；当上游无预测结果时，`latency-scorer` 自动降级回退至 `(kv, queue, prefix)` 组合启发式打分，确保控制面零中断。
   - **`PreRequest()`（派发前留档）**：目标副本敲定后，EPP 回调 `PredictedLatency.PreRequest()` 做三项登记：记录本次转发的计时起点 `requestReceivedTimestamp`；将目标 Decode 端点（及 PD 分离时的 Prefill 端点）当前 `Metrics` 克隆存入 `lastSeenMetrics`，并锁定中选端点在 `Produce()` 中拍下的 `InFlightLoad` 快照与 `predictedTTFT`；同时把本请求的 TPOT SLO 加入该端点的最小 TPOT SLO 追踪队列，供后续竞争同一副本的新请求计算 `tpotHeadroom` 时守住全副本最严生成速度约束。
4. **流式双点观测与异步分层回流（`ResponseBody()`）**：
   响应经 Envoy 流式返回时，EPP 经 `ResponseBody()` 钩子分两个时间点采集真实延迟，将“派发快照（特征 $$X$$）+ 实测延迟（标签 $$y$$）”配对为监督样本：
   - **首 Token 到达时刻（回流 TTFT 样本）**：流式模式下首个非终帧到达时（非流式则在 `EndOfStream`），触发 `processFirstTokenForLatencyPrediction()`，计算 `ttft = now - requestReceivedTimestamp`，立即组装 TTFT 训练条目（`ActualTTFT = ttft, ActualTPOT = 0`）写入客户端缓冲。在 PD 分离场景下，TTFT 发生在 Prefill 节点，插件自动把该条目绑定至 Prefill 端点的 `lastSeenMetrics`、前缀命中率与派发在途快照；混部场景则绑定主端点快照。随后立即刷新 `lastSeenMetrics`，为紧接着的 Decode 阶段更新端点状态基准。
   - **流式结束时刻（回流 TPOT 样本与指标上报）**：每收到一个后续有效 Token 帧即递增 `generatedTokenCount` 并推进 `lastTokenTimestamp`（客户端断连触发的合成终帧 `completionOnly` 跳过计数）。流结束（`EndOfStream`）时，若 `ttft > 0` 且 `generatedTokenCount > 1`，按 `avgTPOT = (e2eMs - ttft) / (generatedTokenCount - 1)` 计算整条请求的平均 TPOT，绑定派发时负载快照与刷新后的主端点 `Metrics`，构造 TPOT 训练条目（`ActualTTFT = 0, ActualTPOT = avgTPOT`）写入缓冲；同步上报 Prometheus 预测与实测延迟直方图（`recordRequest{Predicted,}{TTFT,TPOT}`），并从端点 TPOT SLO 队列摘除本请求、释放上下文。
   - **后台分层抽样批量回流**：客户端 `AddTrainingDataBulk()` 仅将条目追加至内存缓冲 `pending`，由后台定时 Flush 协程按保持 TTFT 与 TPOT 条目比例的方式执行分层抽样（`randomSample()`），批量 POST 至 `Training Server` 的 `POST /add_training_data_bulk`（返回 `202 Accepted`），全程脱离在线转发关键路径。

#### 后台闭环：从冷启动降级到稳态模型演进

预测模型随线上真实流量持续自举与迭代，后台训练（第 2、3 小节）与在线选路（第 4 小节）通过以下四个阶段平滑衔接：

1. **冷启动降级期（0 → 10 条样本）**：集群新上线或切换模型权重初期尚无持久化模型工件，`Prediction Server` 返回无模型状态，`slo-headroom-tier-filter` 透传全集、`latency-scorer` 自动回退至 `(kv, queue, prefix)` 启发式打分照常承接流量；与此同时，上述 `ResponseBody()` 观测链路持续采集每条真实请求的 `(特征快照, 实测 TTFT/TPOT)` 回流至 `Training Server`。
2. **首次引导训练与热上线（满 10 条样本）**：`Training Server` 将回流样本按 90/10 确定性切分后存入 3D 分层环形桶，冷启动阶段累计达到 `10` 条即执行训练主线（清洗、派生特征、P90 分位数拟合与留出集评估），产出初版 `ttft` 与 `tpot` 模型工件；无状态 `Prediction Server` 内的 `ModelSyncer` 在 `10s` 轮询周期内拉取、校验并原子切换内存指针，EPP 随后的请求获得有效预测，无感切入 SLO 裕度感知路由。
3. **稳态周期重训与高载防遗忘（每 1800s / 满 1000 条样本）**：进入稳态后，后台重训循环默认每 30 分钟检查累计新样本数（达到 `1000` 条触发重训），在 3D 分层环形桶保留的全负载网格样本上结合前缀反频率加权重新拟合，并在 10% 留出集上校核分位数覆盖率与违约率，防止长时间低负载流量冲刷掉高排队、高水位拐点处的珍贵样本，最后经同一热切换链路无停顿分发给全部 `Prediction Server` 副本。
4. **分段集成自动升级（四子集各满 200 条样本）**：当开启 `LATENCY_ENSEMBLE_MODE=true` 且 `ttft/tpot × noqueue/queued` 四个子集样本量均累积至 `200` 条以上时，训练服务自动将单一回归器升级封装为 `QueueGatedModel`，`Prediction Server` 同步加载后即可按队列深度向量化分流至对应专精子模型，进一步压低拐点拟合误差。

### 2. `llm-d-latency-predictor` 双服务架构与在线增量训练

为防止周期性模型训练阻塞高并发在线推理选路，`llm-d-latency-predictor` 将状态采集重训与在线推理服务拆分为两类独立部署的 FastAPI 进程：

```d2
direction: down

epp: llm-d-router (EPP) {
  class: group
  label.near: top-left
  grid-rows: 1
  horizontal-gap: 150
  client: latencypredictorclient\n严格批量 HTTP + Coalescer\n(单条线性模型支持本地点积) {class: rank}
  plugins: SLO 路由插件\nslo-headroom-tier-filter\n→ latency-scorer {class: stage}
  client -> plugins: "预测 P90\nTTFT / TPOT" {class: edge-label}
}

pred: Prediction Server (:8001, 水平扩展) {
  class: group
  label.near: bottom-left
  grid-columns: 1
  vertical-gap: 80
  api: POST /predict/bulk/strict\nNumPy 字典 + ORJSONResponse {class: stage}
  sync: ModelSyncer (10s 轮询)\n校验 Content-Length + joblib.load\nos.replace 原子切换 {class: stage}
  sync -> api: RLock 仅保护指针交换 {class: edge-label}
}

train: Training Server (:8000, replicas=1) {
  class: group
  label.near: bottom-left
  grid-columns: 1
  vertical-gap: 36
  ingest: POST /add_training_data_bulk\n202 Accepted · 确定性 90/10 划分 {class: stage}
  buf: 3D 分层环形桶缓冲\nqueue × cache × prefix\n每桶 deque(maxlen=500) {class: stage}
  loop: continuous_training_loop\n每 1800s 增量重训\n产出 ttft / tpot 模型工件 {class: rank}
  ingest -> buf -> loop
}

epp.client -> pred.api: HTTP/JSON\n合并批量预测 {class: edge-label}
epp.client -> train.ingest: 响应完成后\n异步回流实测观测 {
  class: edge-label
  style.stroke-dash: 4
}
train.loop -> pred.sync: "GET /model/\n{name}/\n{info,download}" {
  class: edge-label
  style.stroke-dash: 4
}
```

#### 训练侧：3D 分层环形桶与周期重训（`training/training_server.py`）

- **异步吞吐与确定性数据切分**：EPP 客户端后台将流式首 Token 采集的 TTFT 样本与流结束采集的 TPOT 样本分层抽样后批量推送至 `POST /add_training_data_bulk`（立即返回 `202 Accepted`）。服务端按样本键做确定性哈希划分（`TEST_TRAIN_RATIO=0.1`），10% 进入定长评估队列（`deque(maxlen=1000)`），90% 写入训练缓冲。
- **3D 分层环形桶（防止低载样本淹没高载拐点）**：线上集群绝大多数时间运行在低负载区间，若使用单一全局 FIFO 队列，训练集中 95% 以上都是空队列低水位样本，模型在高并发拐点上会严重欠拟合。训练服务将样本按三维负载网格分桶维护：
  - `queue_bucket`：5 档（`0`、`1–2`、`3–5`、`6–10`、`11+`）；
  - `cache_bucket`：20 档（每 5% KV 水位一档）；
  - `prefix_bucket`：4 档（每 25% 前缀命中率一档）。
  每个三维桶独立持有 `deque(maxlen=500)`，即使流量长期处于低谷，历史采集到的高排队、高水位样本仍稳固保留在对应桶内不被冲刷，显著提升模型在饱和边界处的泛化精度。
- **后台重训调度**：`continuous_training_loop()` 默认每 `RETRAINING_INTERVAL_SEC=1800` 秒检查一次累计样本量，达到 `MIN_SAMPLES_FOR_RETRAIN=1000`（冷启动阶段仅需 `10` 条即可完成首次引导训练）即触发后台全量拟合，并刷新版本元数据供预测节点拉取。

#### 预测侧：无锁反序列化与原子模型切换（`prediction/prediction_server.py`）

- **单机多进程安全同步**：无状态 Prediction Server 可随 EPP 流量水平扩展。每个工作进程内的 `ModelSyncer._sync_loop()` 每 `10s` 轮询训练服务的 `GET /model/{name}/info`；发现新版本后下载至带当前进程 PID 的临时文件，依次验证 `Content-Length` 完整性与 `joblib.load()` 可读性，最后经 `os.replace()` 原子替换本地模型文件，杜绝并发读写读到半截文件。
- **零停顿指针交换**：`LightweightPredictor.load_models()` 通过 MD5 校验检测变更，把耗时的磁盘读取与 `joblib.load()` 放在 `threading.RLock` 外部执行，仅在切换内存模型引用瞬间短暂加锁，确保在线预测 P99 延迟不受模型热更新干扰。

### 3. 延迟预测模型训练与推理机制

上一小节交代了样本如何落入 3D 分层环形桶以及模型工件如何原子热更新，本小节聚焦预测器内部的建模内核：**训练服务如何把环形桶中的原始观测记录加工、拟合、验证并落盘为可用模型，以及预测服务收到一批候选特征后如何快速产出 P90 延迟**。

#### 端到端训练与批量推理执行主线

在 `training/training_server.py::train()` 中，每次后台重训按五个固定步骤顺序执行：

1. **锁内快照、锁外拟合**：短暂加锁从 3D 分层桶复制全量 `ttft` 与 `tpot` 样本并立即释放锁，避免分钟级训练阻塞在线样本入队；总样本量低于 `MIN_SAMPLES_FOR_RETRAIN` 时跳过本轮。
2. **数据清洗与特征偏移修正**：丢弃时间戳列，过滤缺失值及 `actual_*_ms <= 0` 的异常记录；对 TPOT 样本，在默认开启 `LATENCY_TPOT_ZERO_TOKEN_COUNT=true` 时统一将 `num_tokens_generated` 置零，避免调度预测入口尚不知未来生成长度所引发的训练—推理特征偏移。
3. **非对称特征构造与前缀反频率加权**：经 `_prepare_features_with_interaction()` 生成 `is_queued`、`effective_input_tokens`、`prefill_score_bucket`、`pod_type_cat` 等派生特征；TTFT 侧在开启 `SAMPLE_WEIGHTING_FOR_PREFIX_CACHE` 时，按 4 档前缀命中率桶计算反频率样本权重 $$w_b \propto \frac{N}{K(n_b + \varepsilon)}$$（$$K$$ 为非空桶数，$$n_b$$ 为桶内样本数）并归一化，防止高频前缀区间淹没稀疏区间的分裂信号。
4. **主模型拟合与留出集评估**：调用 `_train_model_with_scaling()` 分别拟合全量 `ttft` 与 `tpot` 回归器（BayesianRidge 需先对 `pod_type_cat` 做 one-hot 编码并经 `StandardScaler` 标准化，树模型直接消费原生类别列）；随后在 10% 留出集（`ttft_test_data` / `tpot_test_data`）上计算分位数损失（Quantile Loss）、实际覆盖率（Coverage，目标对齐 90%）与违约率（Violation Rate，目标对齐 10%），均值模式下则记录 MAE 与 RMSE。
5. **条件触发分段集成与原子落盘**：若开启 `LATENCY_ENSEMBLE_MODE=true` 且 `ttft/tpot × noqueue/queued` 四个子集均达到 `200` 条以上，再分别训练四个专精回归器并封装为 `QueueGatedModel`；最后短暂加锁切换内存引用，经 `_save_models_unlocked()` 持久化 `.joblib` 工件并更新元数据供 `Prediction Server` 拉取。

对应地，`prediction/prediction_server.py::predict_batch_fast()` 在收到一批候选评估请求后沿三步完成低开销推理：

1. **列式 NumPy 快速构表**：单次遍历批量 `PredictionRequest`，经 `np.fromiter` 按列提取为定型 NumPy 数组字典构造 `DataFrame`，跳过 Pandas 逐行字典类型推断开销；
2. **无锁模型快照**：在 `RLock` 内仅读取当前模型引用与 `ensemble_active` 标志，随即释放锁并在锁外执行计算；
3. **单模型或向量化门控分流推理**：若 `QueueGatedModel` 已激活，按 `num_request_waiting == 0` 将整批行拆分为 `noqueue` 与 `queued` 两组索引，分别执行特征构造与对应子模型推理后再按原索引写回结果数组；否则直接送入全量模型，返回与候选副本一一对应的 `(predTTFT, predTPOT)` 数组。

上述执行主线中，有三项核心建模设计直接决定了线上预测精度与抗拐点能力：

#### 非对称特征工程

TTFT 与 TPOT 受不同的物理瓶颈主导：TTFT 取决于队列等待时长、未命中前缀的 Prefill 计算量及多模态编码开销，而 TPOT 主要反映活跃 Decode 批次规模与 KV 显存压力。因此，`_prepare_features_with_interaction()` 为两类目标分别构建非对称特征集，核心字段对齐如下：

| 特征名 | TTFT 模型 | TPOT 模型 | 工程语义与交互设计 |
| --- | :---: | :---: | --- |
| `is_queued` / `num_request_waiting` | ✓ | ✓ | 标识副本是否进入排队态及等待队列深度（noqueue 子模型中剔除） |
| `num_request_running` | ✓ | ✓ | 当前活跃步进请求数，刻画连续批处理批量大小 |
| `kv_cache_percentage` | ✓ | ✓ | 副本 KV 块池使用率，反映显存压力与抢占风险 |
| `input_token_length` | ✓ | ✓ | 请求总输入长度 |
| `prefill_tokens_in_flight` / `decode_tokens_in_flight` | ✓ | ✓ | 副本在途 Prefill 与 Decode Token 负载，弥补请求计数对长短不敏感的盲区 |
| `prefix_cache_score` | ✓ | — | 前缀缓存命中率（取值范围 $$[0, 1]$$） |
| `effective_input_tokens` | ✓ | — | **关键交互特征**：$$(1 - \text{prefix\_cache\_score}) \cdot \text{input\_token\_length}$$，直接表征实际需重算的 Prefill Token 数 |
| `prefill_score_bucket` | ✓ | — | 前缀命中率 4 档离散分箱，辅助树模型捕捉缓存收益拐点 |
| `encoder_matched_size` / `encoder_input_size` | ✓ | — | 多模态编码器输入与缓存命中规模 |
| `pod_type_cat` | ✓ | ✓ | 副本角色类别（`""` 混部 / `"prefill"` / `"decode"`） |
| `num_tokens_generated` | — | ✓ | 已生成输出长度；开启 `LATENCY_TPOT_ZERO_TOKEN_COUNT=true` 时在全模型训练内置零以对齐推理入口 |

#### 模型族与分位数回归目标

预测器支持三类轻量级表格模型，默认选用 **`xgboost`**（`XGBRegressor`，`n_estimators=200`、`max_depth=6`、`learning_rate=0.05`、`tree_method="hist"`），可选 `lightgbm` 与搭配 `StandardScaler` 的 `bayesian_ridge`。

针对在线 SLO 保障，回归目标默认采用 **Quantile（分位数）** 而非均值（`mean`），默认分位点 `LATENCY_QUANTILE_ALPHA=0.9`（即预测 P90 延迟）：
- **XGBoost / LightGBM**：直接最小化 Pinball 损失（`reg:quantileerror` / `quantile`），拟合条件 90 分位数；
- **BayesianRidge**：输出后验均值与标准差，按正态分位映射计算 $$\hat{y}_{0.9} = \mu + \Phi^{-1}(\alpha)\sigma$$。

选用 P90 分位数而非均值回归，是因为推理延迟呈明显右偏长尾分布：均值达标往往意味着 30%–40% 的高分位请求仍在违约；直接预测上分位延迟能为路由决策与 KEDA 扩缩容提供保守且稳定的 SLO 安全边际。

#### Queue-Gated 队列门控集成（`LATENCY_ENSEMBLE_MODE=true`）

真实推理节点在“无排队（`num_request_waiting == 0`）”与“排队中（`num_request_waiting > 0`）”两个区间的物理延迟规律存在显著结构断层：空队列下 TTFT 几乎由 `effective_input_tokens` 线性/二次决定；一旦队列非空，排队等待时间迅速取代计算本身成为主导项。

开启 `LATENCY_ENSEMBLE_MODE=true` 后，训练服务按 `num_request_waiting == 0` 将样本切分为 `noqueue`（剔除恒零特征 `is_queued` 与 `num_request_waiting`）与 `queued` 两个子集，分别训练专精回归器。当四个子集（`ttft/tpot × noqueue/queued`）样本均达到 `>= 200` 条时，服务端将其封装为 **`QueueGatedModel`**（持久化为 `ttft_gated.joblib` 与 `tpot_gated.joblib`），预测时按输入行的队列深度向量化分流至对应子模型，有效消除单一树模型跨物理区间妥协带来的拟合偏差。

### 4. Router 侧批量预测调用与 SLO 裕度选路

在 `llm-d-router` 侧，消费延迟预测结果并落地为最终副本选择需要同时解决两类工程问题：**性能边界**（高并发下每条请求都要评估全池 $$M$$ 个候选副本，跨进程 HTTP 与 Python 推理必须压在亚毫秒级）与**决策协同**（在已有前缀亲和过滤的基础上，把连续的延迟预测值转化为既兑现 SLO、又能防止过载节点探索死锁、还能按业务诉求在“省卡装箱”与“极致低延迟”间切换的选路策略，并在预测器异常时无缝兜底）。

为此，Router 侧沿着单条请求的调度路径串联起三级职责清晰的协作组件：

1. **批量合并客户端（`latencypredictorclient`，位于 `DataProducer` 阶段）**：负责“低开销拿回预测值”——把单请求多副本评估打包为批量请求，高并发下进一步跨请求合批，把结果和裕度写入各端点的 `LatencyPredictionInfo`。
2. **正负裕度分层过滤器（`slo-headroom-tier-filter`，位于 `Filter` 阶段）**：负责“划定参赛资格”——在上一章 `prefix-cache-affinity-filter` 等前置过滤之后，按双维度裕度把候选拆分为达标（`positive`）与违约（`negative`）两层，常规只放行达标层，但保留 1% 探索通道让恢复中的节点有机会重新获得观测样本。
3. **五档分桶打分器（`latency-scorer`，位于 `Scorer` 阶段）**：负责“在胜出层内排出先后”——先按五档优先级锁定最高非空桶，再按 `least`（紧贴 SLO 边界的 Bin-Packing 装箱）或 `most`（最大安全余量）映射为最终得分交给 `Picker` 落点；若预测服务超时或处于冷启动无模型状态，Filter 透传全部候选，由 Scorer 自动回退至 `(kv, queue, prefix)` 组合启发式打分，确保控制面始终高可用。

下面依次展开这三级组件的具体实现细节：

#### 批量合并客户端与本地推理边界（`latencypredictorclient/`）

网关通过批量合并与轻量缓存两层机制压缩在线预测开销：

1. **HTTP/JSON 严格批量与跨请求合并（`prediction.go`、`coalescer.go`）**：线上调度路径经 `PredictBulkStrict()` 统一调用 `POST /predict/bulk/strict`（预测服务以列式 NumPy 数组构造输入并返回 `ORJSONResponse`）。更高并发下，`coalescer.go` 在 `CoalesceWindow`（默认 `1ms`）或 `MaxCoalescedRows` 上限内，把多个并发请求生成的候选评估行打包为单次超级批量 RPC 发往预测服务，大幅摊薄 HTTP 往返与 Python GIL 开销。
2. **轻量本地路径与参数缓存边界（`prediction.go`、`training.go`）**：在单条 `Predict()` 调用且模型族为 `bayesian_ridge` 时，客户端直接利用 `GET /metrics` 缓存的去标准化线性系数在 Go 进程内完成点积；当 `UseNativeXGBoost`（默认 `true`）启用时，客户端会周期性从 `GET /model/{ttft,tpot}/xgb/json` 同步并缓存树结构 JSON，但在当前基线下，XGBoost/LightGBM 推理及线上 `PredictBulkStrict()` 批量路径均通过 HTTP 预测服务执行。

#### 正负裕度分层过滤（`slo-headroom-tier-filter`）

在 `filter/sloheadroomtier/plugin.go` 中，过滤器读取上游 `predictedlatency/prediction.go::validatePrediction()` 写入每个候选端点的双维度 SLO 裕度（其中 `ttftHeadroom` 扣除请求入站至今的已流逝时间 `elapsedMs`；`tpotHeadroom` 取请求 TPOT SLO 与该副本在途请求最小 TPOT SLO 的较小值乘以 `SLOBufferFactor` 为基准，非流式或 Prefill 角色置 0）：

$$
h_{\mathrm{ttft}} = \mathrm{SLO}_{\mathrm{TTFT}} - \widehat{\mathrm{TTFT}}, \qquad h_{\mathrm{tpot}} = \mathrm{SLO}_{\mathrm{TPOT}} - \widehat{\mathrm{TPOT}}
$$

过滤器据此将已抓取且存在预测结果的候选集划分为 **`positive` 集合**（$$h_{\mathrm{ttft}} \ge 0 \land h_{\mathrm{tpot}} \ge 0$$，双项均达标）与 **`negative` 集合**（其余未抓取或无预测端点记入 `noPrediction`；若所有候选均无预测，则原样透传全集交给下游降级打分）。当 `positive` 与 `negative` 均非空时，常规路径（99%）仅放行 `positive` 集合；为防止模型在某个曾短暂过载的端点上陷入“预测过高 → 永不派发 → 永无新观测纠正”的探索死锁，过滤器保留受控探索概率 **`epsilonExploreNeg = 0.01`**，以 1% 概率放行 `negative` 集合采集新鲜边界观测。

#### 五档分桶打分与降级策略（`latency-scorer`）

在 `scorer/latency/plugin.go` 中，`latency-scorer` 对通过过滤的候选端点实施**五档优先级分层分桶**，仅对最高优先级的非空桶执行归一化打分（其余低档桶得 0 分；其中 `Dispatched` 指该端点当前已派发的在途请求数 `DispatchedRequestCount()`）：

$$
\text{Tier 1: }\texttt{positive} \;\succ\; \text{Tier 2: }\texttt{idle}\;(\text{Dispatched}=0) \;\succ\; \text{Tier 3: }\texttt{negTPOTonly} \;\succ\; \text{Tier 4: }\texttt{negTTFTonly} \;\succ\; \text{Tier 5: }\texttt{bothNeg}
$$

在胜出桶内部，对各候选端点的裕度绝对值 $$\lvert h_{\mathrm{ttft}} \rvert$$ 与 $$\lvert h_{\mathrm{tpot}} \rvert$$ 分别做桶内线性归一化得到 $$n_{\mathrm{ttft}}, n_{\mathrm{tpot}} \in [0, 1]$$，按配置权重（默认 $$\alpha = 0.8,\; \beta = 0.2$$，优先保障交互首字响应；若某一维度在桶内极差为零则自动将全部权重重归一化给另一维度）融合为综合裕度分：

$$
c = \alpha \, n_{\mathrm{ttft}} + \beta \, n_{\mathrm{tpot}}
$$

随后根据 `headroomSelectionStrategy` 映射为最终得分（$$w / 101 \in [1/101,\, 1]$$，在保留清晰整数阶梯的同时确保胜出桶内端点得分严格大于 0，与未入桶端点清晰区分）：
- **`least` 策略（默认，面向 Bin-Packing 与弹性缩容）**：$$w = \lfloor 100(1 - c) \rfloor + 1$$，在满足 SLO 的端点中优先选择**裕度最小（最贴近 SLO 边界）**的副本。这种 **Bin-Packing** 策略把流量集中到最少数量的活跃 Pod 上，既提高前缀缓存局部性，又让其余空闲 Pod 迅速归零以便 KEDA 平滑缩容；对于 `idle` 与各类负裕度桶，算法强制采用 `least`（即最小化违约幅度）。
- **`most` 策略（面向绝对低延迟）**：$$w = \lfloor 100 \, c \rfloor + 1$$，优先选择裕度最充裕的副本，适用于低成本敏感度、追求极致响应速度的交互场景。

当预测服务暂不可用或处于冷启动无模型状态时，`latency-scorer` 自动降级回退至 `(kv, queue, prefix)` 组合启发式打分（默认三项权重均为 `1`），保证选路平面始终高可用。

---

## 三、面向推理信号的弹性扩缩容与冷启动治理 {#autoscaling-control-laws}

集群潮汐流量昼夜差异可达 5–10 倍。在 Kubernetes 环境中，沿用传统的 CPU 或 `GPU-Util` 指标驱动 HPA 容易导致扩缩容失真：正如[GPU 硬件架构与性能模型篇]({% link _llm/gpu_architecture_and_perf_model.md %})所指出，`nvidia-smi` 上报的 `GPU-Util` 仅反映时间采样窗内是否存在任意活跃 Kernel，低并发 Decode 阶段（内存带宽受限，算力空闲）即可打满 `95%+`，而异步 KV 拉取与调度排队间隙却呈现锯齿跌落。`llm-d` 摒弃了 `GPU-Util`，以 **KEDA + Prometheus Recording Rules + EPP 原生推理信号**构建可组合的弹性控制体系。本节依次梳理六类扩缩容信号族、推导 SLO-Aware KEDA 抗尖峰控制律、对比无预测器场景下的两类物理信号控制律，并总结冷启动加速与缩容摘流机制。

### 1. 弹性控制栈架构与推理扩缩容信号族

从整体推理栈的分层视角看，前两章与本章第二节构建的 `llm-d-router`（EPP）与 `llm-d-latency-predictor` 属于**请求级控制面（快环，毫秒级）**，负责在现存副本池内做集中流控与精细选路；本节的弹性扩缩容位于最外层的**集群资源编排控制面（慢环，15 秒至分钟级）**，直接消费快环与推理引擎暴露的原生指标，动态增删底层 `vLLM` Deployment 的副本规模。

在工程落地上，`llm-d`（`docs/architecture/autoscaling/` 与 `guides/workload-autoscaling/`）将整套弹性控制律声明式地编排在成熟云原生开源组件上，无需编写和维护独立的自定义扩缩容 Controller，也省去了额外部署 `prometheus-adapter` 的维护成本（对未安装 KEDA 的集群，官方同时保留了 `prometheus-adapter` + 原生 HPA 的备选指南）。整条闭环由以下开源项目协同落地：

| 组件 / 开源项目 | 项目定位与核心能力 | 在推理弹性闭环中的职责 |
| --- | --- | --- |
| **Prometheus + Prometheus Operator** | CNCF 开源时序监控系统及 Kubernetes Operator，通过 `PrometheusRule` CR 声明式管理告警与预计算规则 | 定时抓取 EPP 与 vLLM 的 `/metrics`，在 `PrometheusRule` 的 PromQL Recording Rules 中每 `15s` 完成 P90 分位数计算、预测优先/实测回退以及 Clamp-Before-Smooth 信号清洗 |
| **`kube-state-metrics`** | Kubernetes 官方开源状态采集器，监听 API Server 并将集群对象状态暴露为 Prometheus 指标 | 提供 Deployment 的已配置副本数 `kube_deployment_status_replicas`（$$n$$）与已就绪副本数 `kube_deployment_status_replicas_ready`（$$r$$），支撑冷启动期间的 in-flight credit 折算 |
| **KEDA**（Kubernetes Event-driven Autoscaling） | CNCF 毕业的事件驱动自动扩缩容组件，核心资源为 `ScaledObject` CR；支持直接对接 Prometheus 等数十种外部事件源并支持缩容至零 | 通过内置 Prometheus Scaler 拉取多条监控序列，在 `spec.advanced.scalingModifiers.formula`（基于 `expr-lang` 表达式引擎）中直接计算带迟滞死区与未就绪折算的目标副本数 $$d$$，并自动创建、托管底层 Kubernetes HPA |
| **Kubernetes HPA（`autoscaling/v2`）** | Kubernetes 原生水平 Pod 自动扩缩容控制器，与 Deployment Controller 配合调整 Pod 副本数 | 承接 KEDA 透传的 `horizontalPodAutoscalerConfig.behavior`（非对称快扩慢缩速率限制与稳定窗口），实际修改 `vLLM` Deployment 的 `replicas` |
| **Kueue**（可选多池配额编排） | Kubernetes SIG 开源的批处理与多租户资源配额队列调度器 | 用于 `llm-d` 的 `kueue-rebalancing` 场景，在多个推理池或在线/离线工作负载之间按优先级与配额动态重平衡 GPU 资源 |

不同集群在是否部署延迟预测器、是否启用 PD 分离以及承载 Open-loop 还是 Closed-loop 负载方面差异显著，扩缩容观测信号也由此沿着“请求/队列计数 → Token 积压与多维物理约束 → 预测延迟 SLO”逐步演进。`llm-d` 在上述 KEDA + Prometheus 流水线上沉淀了六类标准化信号路径（均配有可直接部署的 YAML 模板）：

| 信号路径 | 核心指标源（EPP / vLLM） | 适用架构与负载特征 | 工程取舍与边界 |
| --- | --- | --- | --- |
| **In-flight Load** | `llm_d_epp_inflight_requests` | 均质短请求、单池混部 | 实现最简、响应最快；对长短异构 Prompt 不敏感 |
| **Queue Depth** | `llm_d_epp_flow_control_queue_size` + `llm_d_epp_request_running` | 开启集中流控的混部池 | 直接度量网关排队积压；需配合准确并发基线 |
| **Pool Saturation** | `max(llm_d_epp_flow_control_pool_saturation)`（`Value`）+ `running`（`AverageValue`） | 通用混部池与多租户池 | 同时覆盖 KV 水位与排队饱和；双触发器防止单信号盲区 |
| **Token Backlog** | `sum(llm_d_epp_inflight_tokens)` / `vllm:kv_cache_usage_perc` | 长度跨度大的 Open-loop 混部池或 PD 分离池 | 精准刻画异构 Prompt 算力积压；**Closed-loop 固定并发压测下失效** |
| **Uncached Concurrency（实验）** | `llm_d_epp_prefix_prompt_tokens_sum` + `vllm:prompt_tokens_by_source_total{source="local_compute"}` + Decode 四约束 | 高前缀复用 PD 分离生产集群 | 精准扣除前缀命中贡献并分池独立维持稳态；需预先标定拐点吞吐 |
| **SLO-Aware Estimated Latency** | `llm_d_epp_request_predicted_{ttft,tpot}_seconds_bucket`（自动回退实测直方图） | 部署延迟预测器的硬 SLO 在线集群 | 直接以 TTFT/TPOT 达标率为闭环目标，无需手工折算并发阈值 |

整个弹性闭环的组件职责链路如下：

```mermaid
flowchart LR
    VLLM["vLLM Pods<br/>KV / Compute / ITL 指标"] --> PROM["Prometheus + PrometheusRule<br/>Recording Rules (15s)<br/>分位数 / Clamp / 平滑"]
    EPP["llm-d-router (EPP)<br/>预测延迟 / 队列 / 在途 Token"] --> PROM
    KSM["kube-state-metrics<br/>replicas n / ready r"] --> PROM
    PROM --> KEDA["KEDA ScaledObject<br/>scalingModifiers.formula<br/>计算目标副本数 d"]
    KEDA --> HPA["Kubernetes HPA<br/>非对称快扩慢缩窗"]
    HPA -->|"扩容"| COLD["新 Pod 启动<br/>权重缓存 / Sleep 唤醒"]
    HPA -->|"缩容"| DRAIN["EPP 摘流与优雅排空<br/>等待在途 SSE 结束"]
```

### 2. SLO-Aware KEDA 控制律的数学推导与抗尖峰设计

面向具备硬 TTFT/TPOT 承诺的线上业务，`llm-d` 的 **SLO-Aware KEDA 控制律**（`docs/architecture/autoscaling/slo-aware-keda.md` 与 `guides/workload-autoscaling/slo-aware/`）把排队论非线性与冷启动延迟显式编入两份声明式 Kubernetes 配置中：信号聚合与抗尖峰平滑写在 `PrometheusRule`（`prometheus-rule.yaml`）的 PromQL Recording Rules 中，迟滞死区、未就绪副本折算与 HPA 限速则直接写在 `KEDA ScaledObject`（`scaledobject.yaml`）的 `scalingModifiers.formula` 与 `horizontalPodAutoscalerConfig.behavior` 中，包含四项关键设计：

#### 预测优先、实测回退的 15s 聚合观测

Prometheus Recording Rules 每 `15s` 在 `1m` 滑动窗口上计算全池 P90 延迟，优先消费 `llm-d-latency-predictor` 经 EPP 上报的预测直方图 `llm_d_epp_request_predicted_{ttft,tpot}_seconds_bucket`，仅当预测器不可用或样本不足时自动回退至真实观测指标 `llm_d_epp_request_ttft_seconds_bucket` 与 `llm_d_epp_request_streaming_tpot_seconds_bucket`。预测信号的领先优势在于：**请求刚完成选路瞬间即可更新延迟分布**，无需等待长输出请求耗时数十秒结束后才暴露瓶颈。

#### 归一化瓶颈比与“先截断、后平滑（Clamp-Before-Smooth）”

沿用目标 SLO 上限 $$\mathrm{SLO}_{\mathrm{TTFT}}$$（默认 `3.0s`）与 $$\mathrm{SLO}_{\mathrm{TPOT}}$$（默认 `0.1s`），定义原始归一化压力比：

$$
s_{\mathrm{raw}} = \max\!\left(\frac{\mathrm{P90}_{\mathrm{TTFT}}}{\mathrm{SLO}_{\mathrm{TTFT}}},\; \frac{\mathrm{P90}_{\mathrm{TPOT}}}{\mathrm{SLO}_{\mathrm{TPOT}}}\right)
$$

在常规控制系统里，直接对 $$s_{\mathrm{raw}}$$ 做移动平均看似合理，但在推理排队拐点处存在显著放大过冲的风险：流量瞬间越过拐点时，排队时延可以在数秒内飙升至 SLO 的 **10–90 倍**。若先平滑再限制，单个 50 倍瞬时尖峰就会严重拉偏整个 `45s` 滑动平均窗口，驱动 HPA 一次性扩出远超需求的十倍副本。`llm-d` 采用 **Clamp-Before-Smooth** 消除过冲：先以截断上限 $$C = 2.0$$ 削平瞬时尖峰，再执行 `45s` 时间窗均值平滑：

$$
s_{\mathrm{clamped}} = \min(s_{\mathrm{raw}},\; C), \qquad s = \operatorname{avg\_over\_time}\!\left(s_{\mathrm{clamped}}[45\text{s}]\right)
$$

这样即便出现短时队列尖刺，单次最大推动力也被严格约束在 $$2\times$$ 安全包络内，平抑了剧烈震荡。

#### 迟滞死区与扩容支路的未就绪副本折算（in-flight credit）

设当前已配置副本数（`kube_deployment_status_replicas`）为 $$n$$、已就绪副本数为 $$r$$，迟滞死区（Hysteresis Band）为 $$[\theta_{\mathrm{dn}}, \theta_{\mathrm{up}}] = [0.40, 0.55]$$。大模型 Pod 冷启动期间存在 $$0 < r < n$$ 的过渡状态——新副本正在拉取权重尚未分流，现有 $$r$$ 个副本的延迟仍然偏高；若不计入启动中副本即将交付的算力，下一轮 15s 采样会误以为扩容无效而连续加码（Cascading Overshoot）。为此引入 **in-flight credit（未就绪副本折算系数）**：

$$
c = \begin{cases}
r / n, & 0 < r < n, \\
1.0, & \text{otherwise.}
\end{cases}
$$

最终分段控制律计算目标副本数 $$d$$：

$$
d = \begin{cases}
n + \left\lceil n \left(\dfrac{s \cdot c}{\theta_{\mathrm{up}}} - 1\right) \right\rceil, & s > \theta_{\mathrm{up}} \quad (\text{扩容，乘以 } c), \\[10pt]
n - \left\lfloor n \left(1 - \dfrac{s}{\theta_{\mathrm{dn}}}\right) \right\rfloor, & s < \theta_{\mathrm{dn}} \quad (\text{缩容，不折算}), \\[8pt]
n, & \theta_{\mathrm{dn}} \le s \le \theta_{\mathrm{up}} \quad (\text{死区保持}).
\end{cases}
$$

折算系数 $$c$$ 仅应用于扩容支路：当存在未就绪副本（$$r < n$$）时，$$s \cdot c$$ 等效于“假设启动中副本已就绪后的预期归一化压力”，若预期压力已回落至 $$\theta_{\mathrm{up}}$$ 以下则暂停追加扩容；缩容支路不乘以 $$c$$，避免压低读数引发误缩。

#### 非对称取整方向与 HPA 扩缩容速率限制

控制律与 Kubernetes HPA 在扩缩容两个方向上采用不对称约束：扩容使用向上取整 $$\lceil \cdot \rceil$$ 确保至少增加 1 个副本打破死锁，配合 HPA 快速扩容（每 `60s` 最多扩 `max(100%, 4 pods)`，稳定窗 `30s`）；缩容使用向下取整 $$\lfloor \cdot \rfloor$$ 并配保守 HPA 缩容策略（每 `120s` 最多缩 `1 pod`，稳定窗 `180s`），最大程度保护已预热的 KV 前缀缓存。

### 3. Token Backlog 与 PD Uncached-Concurrency 控制律对比

在未部署独立延迟预测服务的 PD 分离集群中，`llm-d` 提供了两类更直接的物理信号控制律，二者在适用场景与工程细节上形成互补：

#### Token Backlog 控制律（`guides/workload-autoscaling/keda-epp-token-aware/`）

沿用单副本标定有效 Prefill 速率 $$C_P$$（tok/s），将当前全池在途 Prompt Token 换算为等效排队处理时间（秒）：

$$
t_{\mathrm{backlog}} = \frac{\sum \texttt{llm\_d\_epp\_inflight\_tokens}}{C_P}, \qquad d_{\mathrm{prefill}} = \left\lceil \frac{t_{\mathrm{backlog}}}{\tau} \right\rceil
$$

其中阈值 $$\tau$$ 按目标首字预算扣除单条典型未命中输入的计算耗时设定：$$\tau \approx \mathrm{SLO}_{\mathrm{TTFT}} - L_{\mathrm{in}}^{\mathrm{eff}} / C_P$$（参考默认 `1.5s`）。Decode 池则直接按显存总水位线性控制容量：

$$
d_{\mathrm{decode}} = \left\lceil \frac{\sum \texttt{vllm:kv\_cache\_usage\_perc}}{0.8} \right\rceil
$$

**关键失效边界**：Token Backlog 仅适用于 **Open-loop（开环到达）**流量。在 **Closed-loop（固定并发，并发数 $$C$$）**压测下，全池 `inflight_tokens` 会恒定收敛于 $$C \cdot L_{\mathrm{in}}$$，与副本数无关——即便不断扩容，只要 $$C \cdot L_{\mathrm{in}} / C_P > \tau$$ 就会失控扩至上限，验证该控制律应使用 Open-loop 压测流量。

#### Uncached-Concurrency PD 控制律（实验，`guides/workload-autoscaling/keda-epp-uncached-concurrency/`）

针对高前缀复用与长上下文混部场景，单纯看总输入 Token 会把大量缓存命中的请求误算为 Prefill 算力需求。该控制律联合 EPP 与 vLLM 指标精确剥离未命中计算量：
- **Prefill 池目标副本数**：结合 EPP 侧总入站 Token 速率 `offered`（来自 `llm_d_epp_prefix_prompt_tokens_sum`）、vLLM 侧实际本地重算速率 `comp`（来自 `vllm:prompt_tokens_by_source_total{source="local_compute"}`，对应 `vllm` `PromptTokenStats.ALL_SOURCES` 中的 `"local_compute"` 标签）及已完成 Prompt 速率 `done`，以单副本拐点吞吐 $$C_{P,\mathrm{knee}}$$ 的 $$70\%$$ 为稳态上限：

  $$
  d_P = \left\lceil \frac{\max\!\big(\text{offered} \cdot \frac{\text{comp}}{\text{done}},\; \text{comp}\big)}{0.7 \, C_{P,\mathrm{knee}}} \right\rceil
  $$

  （空闲期 `done == 0` 时分子首项回退至 `offered` 避免除零），同时配置极长的 HPA 稳定窗口（扩容 `900s`、缩容 `3600s`），避免短时突发频繁变动 P 池拓扑而使高价值前缀缓存反复失效。
- **Decode 池目标副本数**：设当前上报指标的 Decode 副本数为 $$n_D$$，全池在途与排队请求总数为 $$\text{conc}$$（`vllm:num_requests_running + vllm:num_requests_waiting`），单 Decode 副本标定请求并发上限与输出吞吐上限分别为 $$C_{\mathrm{req}}$$（req）与 $$C_D$$（tok/s），全池平均 KV 使用率为 $$u^{\mathrm{kv}} \in [0, 1]$$，2 分钟窗口 P90 步间延迟为 $$\mathrm{ITL}_{\mathrm{p90}}$$（单位秒），同步约束并发槽位、生成吞吐、KV 水位（上限 `0.8`）与步间延迟（上限 `0.05` 秒，即 `50ms`）四个维度并取最大值：

  $$
  d_D = \left\lceil \max\!\left(\frac{\text{conc}}{C_{\mathrm{req}}},\; \frac{\lambda L_{\mathrm{out}}}{C_D},\; \frac{n_D \cdot u^{\mathrm{kv}}}{0.8},\; \frac{n_D \cdot \mathrm{ITL}_{\mathrm{p90}}}{0.05}\right) \right\rceil
  $$

  配合零延迟快速扩容窗（`stabilizationWindowSeconds: 0`，每 `15s` 允许扩 `max(4 pods, 100%)`），在 Decode 出现 KV 紧张或 ITL 抬头时可在单个采样周期内迅速触发扩容。

### 4. 冷启动加速与弹性切换机制

控制律算得再准，执行速度最终仍受限于大模型 Pod 的物理拉起耗时。一个百亿至千亿参数推理 Pod 的完整冷启动通常耗时 1–5 分钟，拆解为四段刚性开销：**多 GB CUDA 容器镜像拉取 → 百 GB 级权重从远端对象存储下载至 CPU/GPU → 分布式 NCCL 通信组初始化 → CUDA Graph 多档位捕获与 `torch.compile` 预热**（详见[启动与模型抽象篇]({% link _llm/vllm_v1_startup.md %})）。与前三小节聚焦 KEDA/HPA 副本数决策不同，冷启动加速与优雅缩容需要推理引擎、网关与底层 Kubernetes 存储/网络基础设施协同落地：

1. **权重就近缓存与高速分发**：利用宿主机本地 NVMe 持久化卷、高性能并行文件系统（如 Lustre、Weka、GPFS）、流式并发加载工具（如 `Run:ai Model Streamer`）或集群内 P2P 分发系统（如 Dragonfly）与 RDMA 权重广播，绕开对象存储出口与慢速网络瓶颈。
2. **编译产物缓存与图捕获裁剪**：为 `vLLM` 与 `PyTorch Inductor` 挂载持久化缓存目录（如 `VLLM_CACHE_ROOT`、`TORCHINDUCTOR_CACHE_DIR`）并按实际业务并发梯度精简 CUDA Graph 捕获批量档位，把原本分钟级的启动编译压缩至十秒级。
3. **基于 vLLM V1 Sleep Mode 的秒级热备与潮汐切换**：借助 `vLLM` V1 引擎原生的休眠机制（`EngineCore.sleep(level)` 与 `wake_up()`，经管理端点 `/sleep`、`/wake_up` 触发，并通过 Prometheus 指标 `vllm:engine_sleep_state` 观测状态），低谷期保留容器进程与通信组、仅释放 GPU KV 显存（Level 1 权重卸载至主机内存，Level 2 释放权重）。这项能力与 KEDA 增删 Pod 形成互补，由上层模型管理平台或潮汐调度器在高峰来临或“白天交互均衡 / 夜间离线批处理”切换时触发，在秒级唤醒接单或在固定总卡数内动态重划 P/D 角色配额。
4. **缩容前的 EPP 优雅摘流（Graceful Drain）**：KEDA 经 HPA 触发缩容时，由 Kubernetes Pod 生命周期（`ReadinessProbe` + `preStop` Hook + 足够长的 `terminationGracePeriodSeconds`）、`llm-d-router`（EPP 监听 EndpointSlice 与健康状态立即停止向目标副本派发新请求）与 `vLLM` 优雅停机（收到 SIGTERM 后等待在途 SSE 长流式 Decode 请求自然结束）三方协同，杜绝客户端连接中途被硬切断引发的重试风暴。

---

## 四、推理服务压测方法论与 Goodput 容量标定 {#benchmarking-goodput}

无论是前述的 P:D 配比参数 $$C_P, C_D$$、延迟预测器的基线校验，还是 KEDA 控制律中的拐点吞吐 $$C_{P,\mathrm{knee}}$$，最终都必须通过严谨可复现的服务压测标定出来。本节深入 `vllm/benchmarks/` 并对照 `sglang.benchmark`，依次阐明流式指标的精确统计口径、贴近生产的负载与前缀拓扑建模、自动化容量拐点扫描与 Pareto 前沿选型，以及压测失真排查清单。

### 1. 流式指标的源码级精确口径与 vLLM / SGLang 对照

常规 HTTP 压测只记录首包与尾包时间，应用到流式 LLM 推理时容易在三处产生口径失真：OpenAI 兼容流式接口常先返回不含文本的 `role` 握手帧，流结束前会附带仅包含 `usage` 的统计尾帧，而客户端并发信号量等待还会把客户端排队混入服务端延迟。为消除上述误差，`vllm/benchmarks/lib/endpoint_request_func.py` 对 SSE 帧解析与打点做了严格边界约束。

在 OpenAI Chat 接口客户端（`async_request_openai_chat_completions`）中，请求统一携带 `stream=True` 与 `stream_options={"include_usage": True}`。SSE 解析器 `StreamedResponseHandler.add_chunk()` 按 `\n\n` 切分事件帧、剥离 `data: ` 前缀并跳过以 `:` 开头的注释心跳帧；对于每条有效 JSON 帧，通过 `_choice_has_streamed_output(choices[0])` 判定其是否携带真实生成内容（要求 `content`、`reasoning`、`tool_calls` 或 `function_call` 非空，或 `content == ""` 且不含 `"role"` 字段——精确排除首个仅包含 `{"role": "assistant"}` 的握手空帧）。

时间戳记账遵循两项关键不变量：
- **首 Token 与后续间隔分离**：首个有效输出帧到达时写入 `output.ttft = timestamp - st` 并置 `most_recent_timestamp = timestamp`，**不向 `output.itl` 列表追加记录**；此后每个有效输出帧才记录 `output.itl.append(timestamp - most_recent_timestamp)`。
- **末尾 `usage` 帧不拉长延迟**：当流结束前收到仅包含 `usage` 统计的尾帧时，客户端仅用其修正 `output_tokens` 与 `prompt_len`，**不推进 `most_recent_timestamp`**，确保 `output.latency = most_recent_timestamp - st` 严格等于 $$\mathrm{TTFT} + \sum \mathrm{ITL}$$。

基于上述采集数据，`vllm/benchmarks/serve.py::calculate_metrics()` 与 `parse_goodput()` 产出全部核心性能口径：

| 指标 | 数学口径 | `vllm` 源码实现边界 | 判读与避坑要点 |
| --- | --- | --- | --- |
| **TTFT** | 首有效帧时刻减去发出时刻 | 含网络、路由、排队、Prefill、跨池 KV 搬运与首词采样 | 必须看 P95 / P99 分位；均值会掩盖排队拐点 |
| **ITL** | 相邻有效输出帧瞬时时间差 | 全局统计将所有成功请求的 `itl` 列表扁平拼接后求分位 | 对 Chunked Prefill 插入、显存抢占与通信卡顿最敏感 |
| **TPOT** | $$\frac{\text{E2EL} - \text{TTFT}}{L_{\mathrm{out}} - 1}$$（$$L_{\mathrm{out}} > 1$$） | `output_len` 优先取 `usage.completion_tokens`，缺失时回退本地分词；`output_len <= 1` 剔除出 `tpots` 分布统计 | 反映单用户平均流畅度，须与 P99 ITL 联合排查局部卡顿 |
| **E2EL** | `most_recent_timestamp - start_time` | 不含末尾 `usage` 帧，也不含客户端并发信号量等待 | 强依赖实际生成长度分布，对比实验前须核对均值输出长度 |
| **`client_queue_time`** | `output.start_time - request_arrival_time` | `limited_request_func` 在 `async with semaphore:` 前后分别打点；对应 `e2el_including_client_queue = latency + client_queue_time` | 联用 `--request-rate` 与 `--max-concurrency` 时用于揭露客户端侧排队掩盖 |
| **Peak Output / Concurrency** | 1 秒时间桶聚合峰值 | 由 `start_time + ttft` 起沿累计 `itl` 逐 Token 投入 1 秒桶 | 定位瞬时微尖峰吞吐与真实在途并发峰顶 |
| **Goodput** | $$\frac{N_{\mathrm{good}}}{T_{\mathrm{dur}}}$$（req/s） | `VALID_NAMES = ["ttft", "tpot", "e2el"]`（单位 ms 转 s，**不含 `itl`**）；仅全部 SLO 达标的成功请求计入 `good_completed`；`output_len <= 1` 在 `all_tpots` 中补 `0.0` 使其不因无间隔而误判 TPOT 违约 | 在线可交付容量的核心验收指标；须与无约束 Raw Throughput 严格区分 |

#### SGLang 压测体系对照

在 `sglang` 中，原 `sglang.bench_serving` 入口已迁移为 `sglang.benchmark.serving` 与 `sglang.benchmark.goodput`：
- **Goodput 统计口径高度同源但更细粒度**：`GOODPUT_SLO_METRICS = ("ttft", "tpot", "e2el")` 同样采用 1-token 输出 `tpot = 0.0` 规则，但 `GoodputMetrics` 除 `request_goodput` 外还直接输出总达标率 `slo_attainment`（`num_good / len(outputs)`）以及按指标拆分的 `slo_attainment_by_metric`，便于直接定位究竟是 TTFT 还是 TPOT 拖垮了 Goodput。
- **跨轮缓存重置端点差异**：SGLang 服务端原生开放 `/flush_cache`（压测器支持 `--flush-cache` 自动调用），无需开启额外开发模式开关；vLLM 则出于生产安全考虑，要求服务端显式设置环境变量 `VLLM_SERVER_DEV_MODE=1` 后才暴露 `/reset_prefix_cache`、`/reset_mm_cache` 与 `/reset_encoder_cache`。在跨引擎对比压测或自动化脚本中须对齐这一复位契约。

### 2. 生产级压测负载建模

构造贴近线上真实特征的压测流量，需同时控制**流量到达形态、到达间隔分布、长度分布与前缀共享拓扑**四个维度。

#### 请求到达形态与客户端并发边界

- **Closed-loop（固定并发）**：`--request-rate inf --max-concurrency C`。系统始终保持 $$C$$ 个在途请求，完成一条再发下一条。适合摸底单机算力与显存极限、绘制吞吐—批量曲线，但受 **Coordinated Omission**（客户端被动减速导致的延迟漏测）制约：服务端卡顿时客户端自动减速，无法复现真实独立用户持续涌入触发的队列雪崩。
- **Open-loop（开环到达）**：指定有限 `--request-rate` 且保持 `--max-concurrency` 为空。请求严格按时间表发出，无论服务端是否积压都持续施压。**标定在线最大稳态 QPS、SLO 拐点及准入/扩缩容效果，必须使用 Open-loop**。
- **有界 Open-loop**：同时指定 `--request-rate` 与 `--max-concurrency` 时，超出并发上限的请求会阻塞在 `limited_request_func` 的 `asyncio.Semaphore` 处。此时务必把 `client_queue_time` 与 `e2el_including_client_queue` 加入 `--percentile-metrics`，防止把服务端过载伪装成“平稳的后端延迟”。

#### 到达过程与突发度建模（`get_request()`）

`vllm/benchmarks/serve.py::get_request()` 以均值固定为 $$1/\lambda$$ 的 **Gamma 分布**生成相邻请求间隔：

$$
\Delta t \sim \mathrm{Gamma}\!\left(\text{shape} = b,\; \text{scale} = \frac{1}{\lambda b}\right)
$$

其中参数 `b` 对应 `--burstiness`（默认 `1.0`）：
- **`burstiness = 1.0`**：退化为指数分布，构成标准 **Poisson 到达过程**，是在线推理基准测试的通用默认设定；
- **`0 < burstiness < 1`**：间隔方差放大，流量呈微尖峰脉冲扎堆到达，适合压测网关突发缓冲、热点打散与 Clamp-Before-Smooth 抗冲能力；
- **`burstiness = inf`**：严格等距到达（$$\Delta t = 1/\lambda$$），消除到达随机方差，适用于底层算子或并行策略的纯净对照实验。

值得注意的是，当未开启 `--ramp-up-strategy`（`linear` 或 `exponential`，二者不允许同时传有限 `--request-rate`）时，`get_request()` 会把采样得到的累积到达时间序列 `delay_ts` 乘以缩放系数 `(total_requests / request_rate) / delay_ts[-1]`，消除随机种子造成的 1%–2% 实际压测总时长漂移。

#### 数据集与前缀拓扑构造（`vllm/benchmarks/datasets/datasets.py`）

要准确验证 KV 感知路由、多级缓存与真实 PD 配比，压测负载需要包含前缀共享与变长分布。`vllm/benchmarks/datasets/` 内置了四类层次化负载生成器：

- **`PrefixRepetitionRandomDataset`（`--dataset-name prefix_repetition`）**：生成 `--prefix-repetition-num-prefixes` 条共享随机前缀，每条配对 `num_requests // num_prefixes` 条互异随机后缀并默认打乱发射顺序。它是检验 **KV 感知路由命中率、热点扩副本与 P 池缓存收益**的首选合成负载。
- **`RandomDataset`（`--dataset-name random`）**：支持独立随机种子、全局共享 `--random-prefix-len`，以及支持标量或 JSON 分维配置的 `--random-range-ratio`（如 `'{"input": 0.5, "output": 0.8}'`），通过 `gen_prompt_decode_to_target_len()` 精确控制反解再编码后的实际 Token 长度。
- **`TimedTrace`（`--dataset-name timed_trace`）**：面向生产级高保真回放，直接读取记录了真实时间戳与前缀分块哈希列表 `hash_ids` 的 JSONL 轨迹。`_expand_prompt()` 对每个分块哈希 `h` 与目标长度 `expanded_size`（默认块大小 `chunk_size=16`）使用确定性伪随机生成器 `random.Random(hash(f"{h}:{expanded_size}") & 0xFFFFFFFF).choices(vocab_values_sorted, k=...)` 还原为一致的预分词 `list[int]`，默认开启 `--self-timed`（该参数为 `timed_trace` 专属，并强制 `ignore_eos=True`）按原时间戳重放，在零原文泄露前提下完整复现生产前缀树与潮汐突发。
- **`ShareGPTDataset` / `BurstGPTDataset`**：提供基于真实对话与公开推理分布的非均匀长度基线。

### 3. 自动化容量拐点扫描与 Pareto 前沿选型

架构选型需要在连续负载梯度上刻画吞吐与延迟的完整权衡——例如对比 `TP=4` 混部、`2P+4D` 分离与 FP8 量化时，把单卡吞吐推高 30% 会让渡多少单用户生成速度，这需要跨梯度扫描而非单点读数。`vllm/benchmarks/sweep/` 将多档位梯度扫描与前沿提取封装为完整自动化工具链（`serve_workload.py`、`server.py`、`plot_pareto.py`）：

```mermaid
flowchart LR
    S1["1. 自动锚定边界<br/>串行基线 (C=1) 与<br/>满批饱和端 (C=N)"] --> S2["2. 梯度线性插值<br/>Little's Law 换算并发<br/>np.linspace 取中间梯度"]
    S2 --> S3["3. 轮间自动复位<br/>VLLM_SERVER_DEV_MODE=1<br/>重置 prefix / mm / encoder 缓存"]
    S3 --> S4["4. 拐点与 Goodput 提取<br/>多轮重复取稳态均值<br/>汇总 summary.csv"]
    S4 --> S5["5. Pareto 前沿选型<br/>横轴：tok/s/user<br/>纵轴：tok/s/GPU"]
```

源码执行的关键机制包括：
1. **自动锚定与均匀插值（`serve_workload.py`）**：先运行串行端（`max_concurrency=1`）测得最低延迟与基础吞吐，再运行满批端（`max_concurrency=dataset_size`）测得饱和吞吐；依据 `--workload-var`（`request_rate` 或通过 Little's Law `request_throughput * mean_e2el_ms / 1000` 换算的 `max_concurrency`），用 `np.linspace(..., workload_iters)[1:-1]` 在两极之间均匀铺开中间梯度并逐点重复 `--num-runs` 次。
2. **严格轮间缓存隔离（`server.py`）**：`ServerProcess` 拉起待测服务时自动注入 `VLLM_SERVER_DEV_MODE=1`，在每轮压测结束后的 `after_bench()` 钩子内依次 POST `/reset_prefix_cache`、`/reset_mm_cache` 与 `/reset_encoder_cache`，避免相邻梯度复用前序残留缓存。
3. **Pareto 前沿提取（`plot_pareto.py`）**：以单用户交互速度 `tokens_per_user = output_throughput / user_count` 为横轴、单卡成本效率 `tokens_per_gpu = output_throughput / gpu_count` 为纵轴；`_pareto_frontier()` 按 `(x, y)` 降序排序后单次扫描提取严格占优的 Pareto 前沿。工程选型时，在目标 `tokens_per_user` 垂线右侧（满足 TPOT SLO）且同时满足 TTFT 约束的条件下，纵坐标 `tokens_per_gpu` 最高的前沿点即为该业务成本最优的部署方案。

下面是一个面向多副本网关 KV 感知路由与 Goodput 容量标定的典型 `vllm bench serve` 命令模板（Open-loop Poisson 到达 + 多前缀复用 + 独立探针监控）：

```bash
vllm bench serve \
  --backend openai-chat \
  --base-url http://<gateway-host>:<port> \
  --model <model-name> \
  --dataset-name prefix_repetition \
  --prefix-repetition-num-prefixes 16 \
  --prefix-repetition-prefix-len 4096 \
  --prefix-repetition-suffix-len 256 \
  --prefix-repetition-output-len 256 \
  --num-prompts 1600 \
  --request-rate 20 \
  --burstiness 1.0 \
  --probe-request-rate 1.0 \
  --ignore-eos \
  --goodput ttft:1000 tpot:40 \
  --percentile-metrics ttft,tpot,itl,e2el,client_queue_time \
  --metric-percentiles 50,95,99
```

### 4. 压测失真排查清单与独立探针校验

当集群压测出现反直觉现象（如增加副本后吞吐停滞、低并发下仍出现周期性 ITL 尖刺、或不同轮次指标大幅漂移）时，应优先逐项核验四类常见观测失真：

1. **压测客户端饱和（利用 `--probe-request-rate` 隔离归因）**：高 QPS 长流式压测中，单个 Python `asyncio` 事件循环在解析每秒数千条 SSE 帧或执行本地分词时容易打满单核 CPU，导致客户端自身把 TTFT 与 ITL 同时拉高。`vllm/benchmarks/serve.py` 为此内置了 **`--probe-request-rate`** 诊断机制：启动独立协程 `probe_loop()`，绑定专用 `make_session(1)` 连接池并**完全绕过主压测流的 `max_concurrency` 信号量**，以固定低频发送 `1-token` 轻量探针。若主压测流延迟飙升而探针延迟平稳，说明瓶颈在客户端并发槽位或压测机事件循环；若二者同步飙升，才确认为服务端或网关饱和。大规模集群压测时还应同步检查 `ulimit -n`、本地临时端口范围，并拆分多进程或多台压测节点聚合施压。
2. **提前 EOS 截断扭曲输出分布**：纯随机合成 Prompt 往往诱发模型仅生成十余个 Token 即输出 EOS 停止符，使实际 `output_len` 远小于设计值，进而严重高估 Decode 吞吐、算错 P:D 配比。吞吐与容量标定务必开启 `--ignore-eos`，并在报告中核对 `Mean/Median Output Tokens` 是否与目标长度吻合。
3. **中间代理缓冲扭曲流式时序**：若网关、Ingress 或云厂商负载均衡对 `text/event-stream` 开启了响应缓冲（如 Nginx `proxy_buffering on`）或开启了压缩聚合，连续多个 Token 会被合并缓冲后批量下发，表现为异常偏高的 TTFT 与锯齿状失真的 ITL。压测前必须确认端到端代理链路禁用流式缓冲与 Gzip。
4. **预热不足与跨轮缓存污染**：缺少充分预热会把首次内存页分配、网络建连与 CUDA 动态路径开销计入 P99 TTFT；而在同一服务实例上连续跑多组对照实验时若未复位前缀缓存（vLLM `/reset_prefix_cache` 或 SGLang `/flush_cache`），后跑配置会继承前序热缓存，得出虚假的路由或并行加速结论。

---

## 五、总结与源码导航 {#capacity-summary}

推理集群的容量规划、弹性扩缩容与压测标定可以收束为三条闭环工程原则：

1. **以二维受限模型定锚，用盈亏平衡检验边界**：静态容量规划须同时校核 Prefill 算力、Decode 带宽/显存与跨池 RDMA 传输三道下界，依据有效输入输出比与前缀命中率估算初始 P:D 配比，并以 $$B_{\mathrm{xfer}} > C_P \cdot b_{\mathrm{token}}$$ 判定全局 KV 池是否具备正向收益。
2. **用分位数延迟预测衔接 Bin-Packing 选路，用抗尖峰控制律驾驭弹性伸缩**：`llm-d-latency-predictor` 通过 3D 分层环形桶、P90 分位数回归与 `QueueGatedModel` 精确刻画非线性排队区间，向上喂给 `slo-headroom-tier-filter` 与 `latency-scorer` 实现近 SLO 的 Bin-Packing 选路，并喂给 SLO-Aware KEDA 控制律借助“先截断后平滑”与扩容支路的 in-flight credit 折算消除拐点过冲；结合 Sleep Mode 热备与优雅摘流，弥合大模型冷启动与业务突发之间的时间鸿沟。
3. **以 Open-loop Goodput、真实前缀拓扑与 Pareto 前沿作为核心验收标尺**：在 `vllm/benchmarks/` 体系下严守流式首帧与尾帧口径，以 `prefix_repetition` / `timed_trace` 复现缓存拓扑，以 `--probe-request-rate` 排除客户端假瓶颈，最终在 `tokens_per_user` vs `tokens_per_gpu` 的 Pareto 前沿上落地成本最优架构。

### 源码导航

| 主题 | 锁定基线源码入口 |
| --- | --- |
| 延迟预测训练服务、3D 分层环形桶与周期重训 | `llm-d-latency-predictor`: `training/training_server.py`、`common/types.py` |
| 延迟预测推理服务、原子热更新与 Queue-Gated 模型 | `llm-d-latency-predictor`: `prediction/prediction_server.py`、`common/types.py` |
| Router 延迟预测生命周期钩子、批量合并客户端与 SLO 插件 | `llm-d-router`: `pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/{dataproducer_hooks.go,prediction.go,requestcontrol_hooks.go,training.go}`、`.../latencypredictorclient/{prediction.go,coalescer.go,training.go}`、`pkg/epp/framework/plugins/scheduling/{filter/sloheadroomtier/plugin.go,scorer/latency/plugin.go}` |
| KEDA + EPP 六类扩缩容架构与控制律配置 | `llm-d`: `docs/architecture/autoscaling/{keda-epp.md,slo-aware-keda.md}`、`guides/workload-autoscaling/{keda-epp/,keda-epp-token-aware/,keda-epp-uncached-concurrency/,slo-aware/}` |
| vLLM 引擎睡眠指标与 Prompt 分源统计 | `vllm`: `vllm/v1/metrics/{loggers.py,stats.py}`、`vllm/v1/engine/core.py` |
| vLLM 流式压测、Gamma 到达、Goodput 与独立探针 | `vllm`: `vllm/benchmarks/serve.py`、`vllm/benchmarks/lib/endpoint_request_func.py` |
| vLLM 前缀复用与生产 Trace 数据集 | `vllm`: `vllm/benchmarks/datasets/datasets.py` |
| vLLM 自动化梯度扫描、缓存复位与 Pareto 前沿 | `vllm`: `vllm/benchmarks/sweep/{serve_workload.py,server.py,serve.py,plot_pareto.py}` |
| SGLang 服务压测、Goodput 达标率与 `/flush_cache` 对照 | `sglang`: `python/sglang/benchmark/{serving.py,goodput.py}` |

### 系列前后衔接

- **承上（第二部分完整收官）**：本章紧承[推理集群调度、KV 感知路由与 PD 编排]({% link _llm/llm_cluster_routing_and_pd_orchestration.md %})，将在线请求的选路、编排与流控推进至定量容量规划、机器学习延迟预测、弹性控制律与压测验收；至此，第二部分“推理引擎与集群调度”从单引擎控制流到大规模云原生集群体系实现完整闭环。
- **启下（第三部分硬件与性能工程）**：本章确立的 TTFT / TPOT / ITL / Goodput 指标口径与 Pareto 前沿标定框架，直接作为第三部分底层性能工程的统一验收标尺——沿[GPU 硬件架构、互联阶梯与性能模型]({% link _llm/gpu_architecture_and_perf_model.md %})一路深入至[NVIDIA GPU 推理性能剖析工具链与方法论]({% link _llm/nvidia_gpu_inference_profiling.md %})，并将在{% include book_ref.html id="tuning_cases" %}中用于端到端基线复现与调优收益量化验证。

---

## 参考资料与版本边界

- **`llm-d` 生态锁定基线**：
  - `llm-d` 主仓库：`733f17d8e3c8ebaa25ef7cc4fbda199afe420000`（2026-12-06）
  - `llm-d-router`：`8baa9fa2e85452efaddea95e12e78ad7fe8d97cc`（2026-12-10）
  - `llm-d-latency-predictor`：`51e801acb515d2cd49342ce63da04ffd5cea0f7c`（2026-11-17）
- **推理引擎锁定基线**：
  - `vllm`：`0c81a0371f586cc50a0daad6d216fbac21cf1a2d`（2026-10-29）
  - `sglang`：`1776e2dcf8ec663054901e0e371eedd546cd00f3`（2026-10-28）
- **外部系统对照**：文中关于预测式早拒与全局分布式 KV 池盈亏条件的对照讨论，参考 Moonshot AI 公开论文 *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*（FAST '25）。
