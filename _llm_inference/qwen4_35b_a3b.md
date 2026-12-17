---
layout: post
title: Qwen4-35B-A3B 的混合主干结构与条件记忆
tags: llm qwen attention moe
date: 2026-12-16
featured: false
invisible: true
---

* TOC
{:toc}

在[解码器基础]({% link _llm_inference/decoder_only_attention.md %})确立的 **token ID → Embedding → 多层 block → 末端收缩 → LM Head → 下一 token 分布** 计算链之上，本文以 **Qwen4-35B-A3B** 为对象，拆解一条围绕百万级原生上下文构建的现代混合主干路线：线性递推与微块稀疏注意力的层间交替、无路间混合的四路门控残差、稀疏 MoE，以及外置可预取的条件记忆表。

本文讨论范围限定为 `Qwen/Qwen4-35B-A3B` 的 40 层文本解码主干。模型同时包含 27 层视觉编码器与 1 层 Multi-Token Prediction（MTP）模块，二者在参数构成与总体骨架中标明边界，不展开前向细节。正文采用实数运算与行向量约定（单位置行向量 $$x \in \mathbb{R}^{1 \times d}$$、线性变换记为 $$xW$$），省略底层量化与并行切分细节；所有维度、公式与配置项均核对自发布仓库配置、`transformers` 参考实现及架构技术报告 [1]—[3]。

## 一、混合主干与模块分工

### 1. 宏观层排布与参数规模

标准 Decoder-only Transformer 由单路残差、全量 Softmax 注意力和逐位置稠密 FFN 逐层堆叠而成。Qwen4-35B-A3B 保留“注意力混合序列上下文、FFN 变换当前位置特征”的 block 基本分工，在残差连接、注意力、FFN 三处做了结构替换，并在第 1 层入口增加了一路外置查表分支 [1][2]：

| 标准 Transformer 环节 | Qwen4-35B-A3B 的结构安排 |
| --- | --- |
| 单路残差加独立 Pre-Norm | Gated Residual（GR）维护四路纯累加残差，以逐通道门控合并归一化与读入 |
| 每层全量 Softmax 注意力 | 每 4 层由 3 层 Gated DeltaNet（GDN）线性注意力搭配 1 层 Qwen Sparse Attention（QSA）微块稀疏注意力 |
| 单一逐位置稠密 FFN | 256 个路由专家选 8 个，配合 1 个带标量门控的共享专家 |
| 纯网络权重承载全部知识 | 第 1 层入口挂载 20.48B 参数的 Per-Layer N-gram Embedding（PLE）外置哈希查表 |

全网共 40 层（层号从 0 起始，即第 0—39 层），按固定周期重复 10 轮 **3 层 GDN + 1 层 QSA**。整体计算链如下：

```mermaid
flowchart TB
    IDS["输入 token IDs"] --> EMB["Token Embedding：每位置复制为四路"]
    EMB --> L0["第 0 层：GDN + MoE（同时异步预取 PLE 表项）"]
    IDS --> PLE["第 1 层入口前：PLE 2/3-gram 查表 + 门控 + 空洞短卷积"]
    L0 --> INJ["四路状态注入 PLE 条件记忆"]
    PLE --> INJ
    INJ --> LOOP["第 1—39 层：按 3 层 GDN + 1 层 QSA 循环 10 轮"]
    LOOP --> MIX["末端 Gated Residual：四路门控收缩为单路"]
    MIX --> HEAD["LM Head → 下一 token 分布"]
```

模型总检查点体积约 113.65 GB（BF16 精度约 56.82B 参数），按模块分为四部分 [1][2]：

- **文本主干核心（35.04B 总参数 / 约 3B 激活）**：包含词表 Embedding（0.51B）、LM Head（0.51B）、40 层注意力与 MoE（每层 MoE 含 256 路由专家与 1 共享专家，占 0.81B）、80 个子层 GR 模块、末端混合器以及 PLE 的投影与卷积权重（21M）。单 token 前向仅激活 8 个路由专家与 1 个共享专家，不含词表与输出头时激活约 2.82B 参数，计入词表与输出头后约 3.83B 参数。
- **外置条件记忆表（20.48B 参数）**：位于第 1 层 PLE 内部的 2-gram / 3-gram 哈希表，共约 1.60 亿行 × 128 维，硬盘分 128 个分片存放；单 token 仅确定性读取 16 行，计算开销几乎为零，部署时常驻主机内存并在执行第 0 层时异步预取。
- **MTP 模块（约 0.86B 参数）**：1 层采用 QSA 与 MoE 的 Multi-Token Prediction 模块，用于多步投机草拟。
- **视觉编码分支（约 0.44B 参数）**：27 层视觉编码器与 Patch Merger，负责图像与视频输入的特征对齐。

### 2. 符号约定与核心配置参数

全文主干层号 $$\ell$$ 与序列位置 $$t$$ 均从 0 开始计数。需留意 `config.json` 中的 `text_config.ple_layer_ids: [2]` 采用从 1 起始的层编号，在代码与权重键名中对应 0 起始的第 1 层（`layers.1.ple`）[1][2]。下表汇总正文涉及的核心记号与发布配置数值，供阅读过程中随时对照：

| 记号或参数 | 含义与发布取值 |
| --- | --- |
| $$T$$、$$t$$、$$\mathrm{id}_t$$ | 当前序列长度（原生上限 $$2^{20} = 1{,}048{,}576$$）、0 起始位置、该位置 token ID |
| $$n_{\mathrm{vocab}}$$ | 词表大小，$$248{,}320$$；`eos_token_id` 为 $$248{,}044$$ |
| $$L$$、$$\ell$$ | 文本主干共 $$L=40$$ 层；GDN 占 30 层（$$\ell \bmod 4 \ne 3$$），QSA 占 10 层（$$\ell \bmod 4 = 3$$） |
| $$d$$、$$m$$、$$X$$ | 模型宽度 $$d=2048$$；残差流路数 $$m=4$$；单位置四路状态 $$X \in \mathbb{R}^{4 \times 2048}$$ |
| $$r_{\mathrm{hc}}$$ | GR 读入门控的瓶颈中间宽度，`hc_lowrank` $$= 256 = d / 8$$ |
| $$h_k$$、$$h_v$$、$$d_k$$、$$d_v$$ | GDN 线性注意力：16 个 Q/K 头、32 个 V 头，每头宽 $$128$$；短卷积核宽 $$4$$ |
| $$h$$、$$h_{\mathrm{kv}}$$、$$d_h$$ | QSA 主注意力：16 个 Query 头、2 个 KV 头（8:1 GQA），每头宽 $$256$$；前 $$64$$ 维用 RoPE |
| $$h_I$$、$$d_I$$、$$r$$、$$K$$ | QSA 索引器：4 个 Query 头、1 个共享 Key 头，每头宽 $$128$$；压缩比 $$r=4$$，预算 $$K=2048$$ token（$$512$$ 块） |
| $$E$$、$$k_{\mathrm{moe}}$$、$$d_{\mathrm{ff}}$$ | 256 个路由专家选 8 个，加 1 个共享专家；单个专家中间宽度 $$512$$ |
| $$\epsilon$$、$$\odot$$、$$\sigma$$ | 归一化小量 $$\epsilon = 10^{-6}$$、逐元素乘、sigmoid 激活 |

## 二、单层 Block 的数据流转

令本层输入为四路残差状态 $$H \in \mathbb{R}^{T \times 4 \times 2048}$$。仅在第 1 层入口处，先由 PLE 检索短 token 组合并向四路状态注入条件记忆；全部 40 层随后沿用标准 Transformer block 的两子层拓扑，依次执行承担序列混合的注意力子层（论文按功能统称为 Token Mixing，按层选用 GDN 或 QSA）与取代标准 FFN 的 MoE 子层 [2，`Qwen4MoeTextDecoderLayer`]：

1. **注意力子层**：注意力侧 GR 对四路状态分组归一化，预测逐通道读入权重将四路压成单路 $$u \in \mathbb{R}^{T \times 2048}$$（直接取代独立 Pre-Norm），送入本层的 GDN（$$\ell \bmod 4 \ne 3$$）或 QSA（$$\ell \bmod 4 = 3$$）得到增量 $$y$$，再按 4 个数据相关的标量系数加回四条残差流。
2. **MoE 子层**：MoE 侧 GR 以相同方式将更新后的四路收缩为单路，交由 256 选 8 路由专家与门控共享专家加工，所得增量同样经 4 个标量系数写回四路，成为下一层输入。

```mermaid
flowchart TB
    H["本层输入：四路状态（T × 4 × 2048）"] --> PLE["第 1 层：叠加 PLE 条件记忆；其余层直通"]
    PLE --> GR1["注意力侧 GR：分组归一化 + 逐通道门控四合一"]
    GR1 --> MIX["注意力子层：GDN（30 层）或 QSA（10 层）"]
    MIX --> ADD1["标量写回：旧四路状态 + 各路写回系数 × 注意力增量"]
    PLE --> ADD1
    ADD1 --> GR2["MoE 侧 GR：分组归一化 + 逐通道门控四合一"]
    GR2 --> MOE["MoE 子层：门控共享专家 + Top-8 路由专家"]
    MOE --> ADD2["标量写回：旧四路状态 + 各路写回系数 × MoE 增量"]
    ADD1 --> ADD2
    ADD2 --> OUT["下一层输入：四路状态（T × 4 × 2048）"]
```

下文先拆解全网 40 层共用的主干组件：**Gated Residual 多路残差骨架 → 3:1 混合注意力（Gated DeltaNet 线性递推 + QSA 微块稀疏检索）→ 稀疏 MoE**；随后展开第 1 层入口外挂的 **PLE 条件记忆**；最后结合技术报告分析训练梯度边界与优化器协同。

## 三、Gated Residual 多路残差读写

单路 Pre-Norm 残差让所有浅层与深层输出挤在同一 2048 维空间内竞争，早期特征容易被深层更新覆盖。**Gated Residual（GR）** 将主干残差扩宽为**四条平行累加的残差流**（单位置状态 $$X \in \mathbb{R}^{4 \times 2048}$$，由词表 Embedding 在第 0 层入口复制 4 份得到）：进入每个子层前，GR 先把四路按通道筛选并合并成一路 $$u \in \mathbb{R}^{1 \times 2048}$$ 交给子层计算；子层产出更新向量 $$y$$ 后，再按 4 个标量系数直接累加回四路状态，各路之间不做混洗 [2，`Qwen4MoeTextGatedResidual`]。

下文多处用到**门控（gating）**，这里先统一界定：门控指根据当前输入或状态动态算出一组缩放系数（通常经 sigmoid 映射到 $$(0, 1)$$），再与目标向量相乘以控制信息放行比例——系数接近 1 表示放行，接近 0 表示抑制。按粒度分为两类：**逐通道门控**为向量的每个维度各算一个系数并逐元素相乘（$$\odot$$），用来按维度细粒度筛选特征；**标量门控**只算一个标量，按整体比例缩放整条向量。

相比引入 $$4 \times 4$$ 路间混合矩阵的多路超连接设计（如 [DeepSeek-V4.1-Flash]({% link _llm_inference/deepseek_v41_flash.md %}) 采用的 mHC），GR **彻底移除路间混合矩阵，把表达力转移到逐通道门控读入** [3，§2.2]。这一设计同时带来三重收益：消除每子层额外一次整条残差的混合访存；省去双随机归一化迭代及其潜在不稳定源；读入端内置的分组归一化与逐通道门控直接替代独立 Pre-Norm，不再外挂额外归一化层。

### 1. 零中心分组归一化与逐通道门控读入

围绕每个注意力或 MoE 子层 $$F$$，GR 执行“分组归一化 → 逐通道门控读入 → 子层计算 → 标量纯累加写回”四步闭环（分别对应 `attn_hyper_connection` 与 `mlp_hyper_connection`）：

```mermaid
flowchart TB
    X["输入：四路残差状态（4 × 2048）"] --> NORM["四路独立归一化"]
    NORM --> GATE["读入门控分支：生成逐路逐通道门控"]
    NORM --> READ["门控读入：将四路合成为单路输入（2048 维）"]
    GATE --> READ
    READ --> SUB["计算子层（GDN / QSA / MoE）→ 单路更新向量"]
    NORM --> INJ["写回系数分支：生成 4 个标量写回系数"]
    SUB --> WRITE["纯累加写回：更新向量按系数叠加回旧四路状态"]
    INJ --> WRITE
    X --> WRITE
    WRITE --> OUT["输出：更新后的四路残差状态（4 × 2048）"]
```

读入端首先对四路状态执行**零中心 RMSNorm**（`Qwen4MoeTextRMSNorm`）。该算子也是 Qwen4 主干中绝大多数归一化层（包括后续 QSA 与 PLE）的统一实现：其可学习缩放偏移 $$\gamma$$ 在训练初期置为全 0，前向按 $$(1 + \gamma)$$ 逐通道缩放 [2][3，§2.1.1]：

$$
\operatorname{RMSNorm}_\gamma(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \odot (1 + \gamma).
$$

相比传统初始化为 1、直接相乘的 RMSNorm，零中心写法在训练初期 $$\gamma = 0$$ 同样给出单位缩放 1，但优化器施加权重衰减时会把缩放倍数拉回 1 而非压向 0，从而抑制深层归一化权重持续膨胀，并在低精度格式下把尾数精度集中在相对 1 的微小偏移上 [3，§2.1.1]。在 GR 中，`hc_norm` 按组宽 $$d=2048$$ 对四路状态分别计算均方根，同时持有完整的 8192 维可学习参数（拆分为四份 2048 维向量 $$\gamma_1,\ldots,\gamma_4$$），让每条残差流拥有各自的通道增益 $$(1 + \gamma_i)$$。

令第 $$i$$ 路归一化结果为 $$\bar X_i = \operatorname{RMSNorm}_{\gamma_i}(X_i)$$，将四路按顺序首尾拼接为 $$\bar x = [\bar X_1, \bar X_2, \bar X_3, \bar X_4] \in \mathbb{R}^{1 \times 8192}$$。输入 $$\bar x$$ 为 8192 维，输出的逐路逐通道门控同样为 8192 维；如果直接用一层 $$8192 \times 8192$$ 的全连接投影生成门控，单个子层就要增加约 67M 参数（全网 80 个子层合计超过 5B）。GR 为此改为先降维到 $$r_{\mathrm{hc}} = 256$$（配置项 `hc_lowrank`）、经 SiLU 激活再升回 8192 维的两层瓶颈结构（每子层仅约 4.2M 参数），输出经 sigmoid 压缩并按每路 2048 维切回 $$4 \times 2048$$ 得到逐路、逐通道门控 $$G \in (0, 1)^{4 \times 2048}$$，最后沿 4 路取平均合成单路输入 $$u$$：

$$
G = \operatorname{reshape}_{4 \times 2048}\!\left(\sigma\!\left(\operatorname{SiLU}\!\left(\frac{\bar x W_{\mathrm{down}}}{4}\right) W_{\mathrm{up}}\right)\right) \in \mathbb{R}^{4 \times 2048},
$$

$$
u = \frac{1}{4}\sum_{i=1}^{4} G_i \odot \bar X_i \in \mathbb{R}^{1 \times 2048}.
$$

其中 $$W_{\mathrm{down}} \in \mathbb{R}^{8192 \times 256}$$、$$W_{\mathrm{up}} \in \mathbb{R}^{256 \times 8192}$$；输入除以路数 $$m=4$$ 用于稳定拼接后的方差尺度。因为 $$u$$ 已经完成归一化与有界门控，GDN、QSA 与 MoE 均直接消费 $$u$$，不再配置独立 Pre-RMSNorm。主干末端的 `hyper_connection_mixer` 复用同一个模块类（关闭写回分支 `use_combine=False`），直接将第 39 层输出的四路状态门控收缩为 $$2048$$ 维向量送入 LM Head [2]。

### 2. 纯累加写回与路径分工特性

子层计算完成后得到单路更新向量 $$y = F(u) \in \mathbb{R}^{1 \times 2048}$$，接下来要把这份更新分配回四条残差流。写回阶段直接复用读入前已算好的归一化状态 $$\bar x$$，经小型线性层 $$W_{\mathrm{inj}} \in \mathbb{R}^{8192 \times 4}$$ 与缩放 sigmoid 为四路各算一个标量写回系数 $$c_i \in (0, 2)$$，再按系数直接叠加到原始四路状态 $$X_i$$ 上：

$$
c = 2\,\sigma\!\left(\frac{\bar x W_{\mathrm{inj}}}{4}\right) \in \mathbb{R}^{1 \times 4}, \qquad
X'_i = X_i + c_i y, \qquad i = 1,\ldots,4.
$$

系数乘以 2 使零初始化时满足 $$2\sigma(0) = 1$$，天然退化为标准残差连接 $$X'_i = X_i + y$$；训练后网络可按当前状态调小 $$c_i$$（少写入，保护该路原有特征）或调大 $$c_i$$（最高 $$2\times$$，强化写入）。论文消融实验表明，将读入细化到逐通道门控有明显增益，而把写回细化到逐通道几乎无额外收益，因此保留轻量的 4 标量写回 [3，§2.2]。

> **说明：消融实验（Ablation Study）**指保持数据、训练配置与其余模块不变，仅单独去掉、替换或调整某一项设计选项，通过对比模型损失、评测得分与计算开销的变化来验证该改动是否有效。后文多处结构取舍（如 QSA 是否跨层共享索引、PLE 放单层还是多层）均基于同类控制变量对照实验得出。

把这一单步写回沿全网深度展开，就能看出移除路间混合矩阵后的结构特性。40 层主干共有 80 个子层（每层 1 个注意力子层 + 1 个 MoE 子层），按先后顺序记为 $$s = 0, 1, \ldots, 79$$，第 0 步初始状态记为 $$X_i^{(0)}$$（由词表 Embedding 复制的 4 份相同向量）。因为各路之间没有跨路矩阵相乘，进入第 $$k$$ 个子层时，第 $$i$$ 条残差流的状态精确等于初始状态加上此前所有子层输出的线性累加：

$$
X_i^{(k)} = X_i^{(0)} + \sum_{s=0}^{k-1} c_i^{(s)} y^{(s)}.
$$

这种纯累加结构使四条残差流自然分化出不同的时间尺度：

- 如果某一条残差流只在浅层以较大的写回系数 $$c_i^{(s)}$$ 写入特征、在后续多数层保持很小的 $$c_i^{(s)}$$（几乎不再覆写新内容），浅层特征就会原封不动地保留到深层，供深层子层通过读入门控 $$G_i$$ 直接取用；
- 如果某一条残差流每层都持续以较大的 $$c_i^{(s)}$$ 累加新输出，归一化后早期特征会被新写入的增量迅速稀释，主要服务相邻几层之间的局部加工。

由于各历史子层的贡献互不混叠，论文可以对训练后的检查点做精确路径贡献分解，统计“特征写入子层到下游读取子层之间的平均层数跨度”。结果发现，五个检查点全部自发演化出**一条长程主干路**（主要在浅层写入、平均跨度约 10.9 层，把第 0 层特征直接送达深层全局注意力）与**三条局部工作路**（平均跨度 3.4—3.9 层，服务相邻层特征加工）[3，§2.2]。这说明无需引入路间混合矩阵，单靠“写端控制覆盖速率 + 读端按通道挑拣”即可实现多尺度特征传递。

从推理带宽看，四路残差将状态体积扩为单路的 4 倍；但省去路间混合访存后，加上有界门控将残差数值约束在较窄区间内，论文指出推理期可将四路残差状态以 FP8 存储，并将读入、写回分别融合为单次遍历内核，在几乎无损精度的前提下将残差读写带宽减半 [3，§2.2]。

<details markdown="1">
<summary>路径贡献精确分解公式</summary>

因无路间混合，历史子层 $$s$$ 经由第 $$i$$ 条残差流对下游子层 $$k$$ 读入向量的实际贡献可精确写出为（引自论文 §2.2）：

$$
\Delta_{s \to k}^{(i)} = \frac{1}{4}\, G_i^{(k)} \odot (1 + \gamma_i^{(k)}) \odot \frac{c_i^{(s)} y^{(s)}}{\operatorname{rms}(X_i^{(k)})}, \qquad
\pi_{s \to k} = \frac{\lVert \sum_{i=1}^{4} \Delta_{s \to k}^{(i)} \rVert_2}{\sum_{s' < k} \lVert \sum_{i=1}^{4} \Delta_{s' \to k}^{(i)} \rVert_2}.
$$

该分解可直接追踪同一浅层输出在不同残差流上如何同时以不同衰减率服务近邻与深层读者。

</details>

## 四、Gated DeltaNet 线性状态更新

从 GR 拿到单路输入 $$u_t \in \mathbb{R}^{1 \times 2048}$$ 后，模型进入注意力子层。面对原生 100 万 token 上下文，Qwen4-35B-A3B 采用 **3:1 混合注意力分工**：每 4 层的前 3 层（全网共 30 层）使用 **Gated DeltaNet（GDN）** 线性注意力，将整段前缀持续压缩进固定大小的关联记忆矩阵，以常数显存与常数单步算力承担局部及中程语义追踪；第 4 层（全网共 10 层）再切换为 **QSA 稀疏注意力**，按需精确回溯百万历史中的任意原始 token，同时将全网保存 token 级 KV Cache 的层数缩减为四分之一 [1]—[3]。

与标准 Softmax 注意力逐 token 缓存全部历史键值对 $$(k_j, v_j)$$ 不同，GDN 为每个 Value 头维护一张**固定大小的二维关联记忆矩阵** $$S_t \in \mathbb{R}^{128 \times 128}$$，把它当成可反复更新的快速键值表。单步前向严格沿三段流水线推进：先从输入投影出查询/键值以及控制矩阵更新的遗忘因子 $$\alpha_t$$、写入步长 $$\beta_t$$ 和输出门 $$z_t$$；再按门控 Delta 规则更新状态矩阵 $$S_t$$ 并读出当前头输出 $$o_t$$；最后经门控归一化与输出投影还原为 2048 维交回 GR 写回四路 [2，`Qwen4MoeTextGatedDeltaNet`]：

```mermaid
flowchart TB
    U["输入：单路表示（2048 维）"] --> QKV["QKV 支路：生成 32 组查询、键与值"]
    U --> AB["控制支路：生成 32 组遗忘因子与写入步长"]
    U --> Z["输出门支路：生成 32 头输出门控"]
    QKV --> RULE["门控 Delta 状态更新：更新 32 张关联记忆矩阵并读出"]
    AB --> RULE
    RULE --> OUTG["门控输出：各头归一化并经输出门控调制"]
    Z --> OUTG
    OUTG --> PROJ["输出投影 → 单路更新向量（2048 维）"]
```

### 1. 输入投影与头配置

接收来自 GR 的单路输入 $$u_t \in \mathbb{R}^{1 \times 2048}$$ 后，GDN 通过四条并行支路准备好后续递推与输出调制所需的全部张量 [2]：

1. **QKV 融合投影、短卷积与头展开**：先用 `in_proj_qkv`（$$W_{\mathrm{qkv}} \in \mathbb{R}^{2048 \times 8192}$$）把输入映射到 8192 维，再沿时间维施加核宽为 4 的 8192 通道因果深度卷积（`conv1d`）与 SiLU 激活补充局部词序偏置：

   $$
   h_{\mathrm{qkv}, t} = \operatorname{SiLU}\!\Bigl(\operatorname{CausalConv1d}_{k=4}\bigl(u W_{\mathrm{qkv}}\bigr)_t\Bigr) \in \mathbb{R}^{1 \times 8192}.
   $$

   将 $$h_{\mathrm{qkv}, t}$$ 按通道切分为 $$2048 + 2048 + 4096$$ 三段，分别 reshape 成 $$h_k = 16$$ 个 Query 头、$$16$$ 个 Key 头与 $$h_v = 32$$ 个 Value 头（每头宽均为 $$d_k = d_v = 128$$）：

   $$
   h_{\mathrm{qkv}, t} \longrightarrow \bigl\{q_t^{\mathrm{raw},(1..16)},\ k_t^{\mathrm{raw},(1..16)},\ v_t^{(1..32)}\bigr\}, \qquad \text{每头}\in \mathbb{R}^{1 \times 128}.
   $$

   每个 Value 头独占一张 $$128 \times 128$$ 的关联记忆矩阵 $$S_t^{(r)}$$。为在不增加 Q/K 投影宽度的前提下把每层矩阵记忆容量直接翻倍（Grouped Value Attention），每个 Q/K 头复制 2 份（`repeat_interleave(2)`）服务相邻的两个 Value 头：

   $$
   q_t^{(r)} = q_t^{\mathrm{raw},(\lceil r/2 \rceil)}, \qquad
   k_t^{(r)} = k_t^{\mathrm{raw},(\lceil r/2 \rceil)}, \qquad r = 1,\ldots,32.
   $$

   由此每层常驻 $$32 \times 128 \times 128$$ 的 FP32 矩阵状态（**固定 2 MiB/层**，30 层合计 60 MiB）与 $$8192 \times 4$$ 的 BF16 卷积滑窗（64 KiB/层）。

2. **逐头动态遗忘因子与写入步长**：两条标量投影 `in_proj_a`（$$W_a \in \mathbb{R}^{2048 \times 32}$$）与 `in_proj_b`（$$W_b \in \mathbb{R}^{2048 \times 32}$$）各自为 32 个 Value 头输出一个标量，再在 FP32 下换算为控制旧记忆保留比例的衰减因子 $$\alpha_t$$ 与控制新值写入幅度的步长 $$\beta_t$$：

   $$
   a_t = u_t W_a \in \mathbb{R}^{1 \times 32}, \qquad
   b_t = u_t W_b \in \mathbb{R}^{1 \times 32},
   $$

   $$
   g_t = -\exp(A_{\log}) \odot \operatorname{softplus}(a_t + b_{\Delta t}) < 0, \qquad
   \alpha_t = \exp(g_t) \in (0, 1), \qquad
   \beta_t = \sigma(b_t) \in (0, 1).
   $$

   其中 $$A_{\log}, b_{\Delta t} \in \mathbb{R}^{1 \times 32}$$ 为每头各持有一个的可学习参数（分别控制基础衰减速率与偏置 `dt_bias`）；$$\operatorname{softplus}(x) = \ln(1 + e^x) > 0$$ 保证对数衰减 $$g_t$$ 恒为负数，从而 $$\alpha_t$$ 严格落在 $$(0, 1)$$ 区间内。第 $$r$$ 个头取对应标量分量 $$\alpha_t^{(r)}, \beta_t^{(r)}$$。

3. **输出门控预留支路**：`in_proj_z`（$$W_z \in \mathbb{R}^{2048 \times 4096}$$）不经过短卷积，直接生成 32 个头的逐通道输出门控信号，留待核心递推结束后使用：

   $$
   z_t = \operatorname{reshape}_{32 \times 128}(u_t W_z) \in \mathbb{R}^{32 \times 128}, \qquad \text{第 } r \text{ 行为 } z_t^{(r)} \in \mathbb{R}^{1 \times 128}.
   $$

<details markdown="1">
<summary>因果深度卷积的含义、计算形式与空洞拓展</summary>

**因果深度卷积（Causal Depthwise Conv1d）**可拆为三个限定：

1. **一维卷积（Conv1d）**：沿序列时间维滑动窗口，对相邻若干位置做加权求和，用来融合局部词序特征。
2. **因果（Causal）**：滑动窗口只向过去回看，不访问未来位置。以核宽 $$k = 4$$ 为例，位置 $$t$$ 只使用 $$t, t-1, t-2, t-3$$ 这 4 步（序列开头不足处左侧补 0），严格满足自回归因果约束。
3. **深度（Depthwise，逐通道独立）**：每个通道仅对自身历史上的同一通道做加权求和，通道间互不混合（即 `groups = 通道数`）。对 $$C$$ 通道序列 $$x$$ 的第 $$c$$ 个通道，输出为：

   $$
   y_{t,c} = \sum_{j=0}^{k-1} w_{c,j}\, x_{t - j, c}.
   $$

   在 $$C = 8192,\ k = 4$$ 下，普通全通道混合卷积需要 $$8192 \times 8192 \times 4 \approx 2.68\text{ 亿}$$ 参数，而深度卷积仅需 $$8192 \times 4 \approx 3.3\text{ 万}$$ 参数，跨通道混合交由前后的线性投影承担。

若进一步引入**空洞率（dilation）** $$d > 1$$，则采样步幅拉大为 $$d$$，公式变为 $$y_{t,c} = \sum_{j=0}^{k-1} w_{c,j}\, x_{t - j d, c}$$。后文第七节 PLE 中 `k = 4, dilation = 3` 即按 $$t, t-3, t-6, t-9$$ 跳步采样，在不增加参数的前提下把感受野扩展到 12 个 token。

</details>

### 2. 门控 Delta 递推与分块并行

拿到 32 组信号 $$(q_t^{(r)}, k_t^{(r)}, v_t^{(r)}, \alpha_t^{(r)}, \beta_t^{(r)})$$ 后，核心问题在于怎样用一张固定大小的 $$128 \times 128$$ 矩阵在百万 token 序列上持续写入新信息而不被旧记录塞满。线性注意力的状态更新规则经历了三步演进 [3，§2.1.1][4]：

- **纯加法线性注意力**（$$S_t = S_{t-1} + k_t^T v_t$$）：新旧键值对无差别累加，矩阵很快混叠饱和，无法修改已有键对应的旧值。
- **门控衰减线性注意力**（$$S_t = \alpha_t S_{t-1} + k_t^T v_t$$）：引入全局遗忘因子 $$\alpha_t \in (0, 1]$$ 统一清空旧记忆，但整体衰减会同时误伤其他仍有用的键值。
- **门控 Delta Rule（GDN 采用的更新规则）**：将全局衰减与**按键纠偏覆写**结合。写入新值 $$v_t$$ 前，先用当前键查出矩阵里已存的旧预测 $$\hat v_t$$，只把目标值与旧预测之间的差值按步长 $$\beta_t \in (0, 1)$$ 写回，在保留正交方向记忆的同时精确覆盖同一键的旧记录。

进入递推前，GDN 将张量转入 FP32（`mamba_ssm_dtype = "float32"`），并对每个头的查询与键做 L2 归一化（`eps = 1e-6`，下文省略头标 $$r$$）[2，`torch_recurrent_gated_delta_rule`]：

$$
\hat q_t = \frac{q_t}{\sqrt{\lVert q_t \rVert_2^2 + \epsilon}}, \qquad
\hat k_t = \frac{k_t}{\sqrt{\lVert k_t \rVert_2^2 + \epsilon}}.
$$

随后单头状态 $$S_t \in \mathbb{R}^{128 \times 128}$$（初始状态 $$S_{-1} = 0$$）在步 $$t$$ 按三步完成**先衰减、再纠偏、后读取**：

1. **全局衰减**：$$\widetilde S_t = \alpha_t S_{t-1}$$，按 $$\alpha_t \in (0, 1]$$ 决定旧记忆的整体保留比例。
2. **Delta 残差覆写**：用单位化键 $$\hat k_t$$ 读出当前预测 $$\hat v_t = \hat k_t \widetilde S_t \in \mathbb{R}^{1 \times 128}$$，再以写入步长 $$\beta_t \in (0, 1)$$ 补齐误差：

   $$
   S_t = \widetilde S_t + \beta_t \hat k_t^T (v_t - \hat v_t)
   = \alpha_t \bigl(I - \beta_t \hat k_t^T \hat k_t\bigr) S_{t-1} + \beta_t \hat k_t^T v_t.
   $$

   这里的 L2 归一化是数值稳定的关键：当 $$\lVert \hat k_t \rVert_2 = 1$$ 且 $$\beta_t \in (0, 1)$$ 时，Householder 样式算子 $$(I - \beta_t \hat k_t^T \hat k_t)$$ 的特征值严格落在 $$(0, 1]$$ 区间内，保证状态转移谱范数有界，长序列连乘不会发散。
3. **缩放查询读取**：用单位化查询向量读取最新状态并施加 $$1/\sqrt{128}$$ 尺度缩放，得到该头输出：

   $$
   o_t = \frac{1}{\sqrt{128}}\, \hat q_t S_t \in \mathbb{R}^{1 \times 128}.
   $$

单步 Decode 直接执行上述递推，显存与计算量均与序列长度无关。但在长达数十万 token 的 Prefill 与训练阶段，逐步串行循环会让 GPU Tensor Core 严重闲置；为此 GDN 采用**分块并行算法**（`torch_chunk_gated_delta_rule`，默认块长 $$C = 64$$）：将每 64 步的连续 Delta 覆写通过下三角线性系统（UT/WY 变换）等价折算为块内稠密矩阵乘，仅在块边界之间串行传递状态矩阵 $$S$$，在数学完全等价的前提下充分利用矩阵算力 [2][4]。论文配合基于 TileLang 的融合算子库 FlashQLA，相较 FLA Triton 实现获得 2—3 倍前向加速与约 2 倍反向加速 [3，§2.1.1]。

<details markdown="1">
<summary>门控 Delta 覆写小算例与 UT 分块并行推导</summary>

**单头覆写算例**：设 $$d_k = d_v = 2$$，当前记忆矩阵已存有键值对 $$\hat k_1 = (1, 0) \mapsto v_1 = (4, 0)$$，即 $$S_0 = \begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix}$$。若步 1 收到相同键 $$\hat k_1 = (1, 0)$$、新目标 $$v_{\mathrm{new}} = (10, 2)$$，取 $$\alpha_1 = 1$$、$$\beta_1 = 0.5$$：

- 旧预测 $$\hat v_1 = \hat k_1 S_0 = (4, 0)$$；
- 残差误差 $$v_{\mathrm{new}} - \hat v_1 = (6, 2)$$；
- 新状态 $$S_1 = S_0 + 0.5\, \hat k_1^T (6, 2) = \begin{bmatrix} 7 & 1 \\ 0 & 0 \end{bmatrix}$$。

当 $$\beta_1 = 1$$ 时，旧值 $$(4, 0)$$ 被完全替换为 $$(10, 2)$$，而正交键 $$(0, 1)$$ 所在的行保持零干扰；传统加法线性注意力则会将两者混叠为 $$(14, 2)$$。

**块内 UT 并行化核心**：将一段长 $$C=64$$ 的序列拼成 L2 归一化后的矩阵 $$\hat Q, \hat K \in \mathbb{R}^{C \times d}$$ 与 $$V \in \mathbb{R}^{C \times d}$$，记块内位置 $$i$$ 的累计对数衰减为 $$\Gamma_i = \sum_{j=1}^{i} g_j$$，成对因果衰减矩阵 $$L_{i,j} = \exp(\Gamma_i - \Gamma_j)\cdot \mathbf{1}[i \ge j]$$。令单位下三角系统矩阵 $$T = I + \operatorname{tril}_{-1}\!\bigl((\operatorname{diag}(\beta) \hat K \hat K^T) \odot L\bigr)$$，一次三角求解 `solve_triangular` 即可得到块内等效写入目标 $$U = T^{-1}(\operatorname{diag}(\beta) V)$$ 与读取旧状态的衰减键 $$W = T^{-1}(\operatorname{diag}(\beta \odot \exp(\Gamma)) \hat K)$$。跨块扫描时每块仅做三次小矩阵乘：

$$
V_{\mathrm{corr}} = U - W S_{\mathrm{prev}}, \qquad
O_{\mathrm{chunk}} = \frac{1}{\sqrt{d}}\Bigl((\hat Q \odot e^{\Gamma}) S_{\mathrm{prev}} + \bigl((\hat Q \hat K^T) \odot L\bigr) V_{\mathrm{corr}}\Bigr),
$$

$$
S_{\mathrm{next}} = e^{\Gamma_C} S_{\mathrm{prev}} + \bigl(\hat K \odot e^{\Gamma_C - \Gamma}\bigr)^T V_{\mathrm{corr}}.
$$

</details>

### 3. Sigmoid 门控输出与维度还原

递推产出的 32 个头输出 $$o_t^{(r)} \in \mathbb{R}^{1 \times 128}$$ 各自经过门控归一化（`Qwen4MoeTextRMSNormGated`——作为全网零中心 RMSNorm 的唯一例外，其缩放权重 $$w$$ 初始化为 1 并直接相乘 [2]），再与早先预留的输出门 $$z_t^{(r)}$$ 做有界 sigmoid 逐通道门控，最后拼接为 4096 维经 `out_proj`（$$W_O \in \mathbb{R}^{4096 \times 2048}$$）映射回 $$d = 2048$$ 交回 GR 写回四路：

$$
\tilde o_t^{(r)} = \operatorname{RMSNorm}_{w}\bigl(o_t^{(r)}\bigr) \odot \sigma\bigl(z_t^{(r)}\bigr), \qquad
y_t = \operatorname{Concat}_{r=1}^{32}\bigl(\tilde o_t^{(r)}\bigr) W_O \in \mathbb{R}^{1 \times 2048}.
$$

原始 Gated DeltaNet 在此处采用无上界的 SiLU 门控；Qwen4 显式配置 `output_gate_type: "sigmoid"`，使输出门控稳定落在 $$(0, 1)$$ 区间内。论文指出该改动在各项基准上带来稳定提升，并与 GR 及下一节 QSA 的输出门共同抑制残差离群值 [1][3，§2.1.1]。

## 五、Qwen Sparse Attention 稀疏检索机制

GDN 用 2 MiB 矩阵压缩全部历史虽然高效，但有限维度的有损状态难以在百万 token 中无损复现任意单点事实的精确回溯。因此，Qwen4-35B-A3B 每隔 3 层 GDN 布置 1 层 **Qwen Sparse Attention（QSA）**（共 10 层：第 3、7、11、…、39 层；在 `config.json` 中标记为 `full_attention`，加载时因存在索引器参数而映射为 `indexed_attention`）[1][2]。

QSA 的核心思想是**“先粗筛、后精读”**两步检索：第一步，每 4 个相邻历史 token 压缩成 1 个微块摘要，由极轻量的 4 头索引器快速扫描全历史，挑出得分最高的 512 个微块（共 2048 个 token）并附带当前未凑满 4 个的尾块；第二步，主注意力直接读取这至多 2051 个**原始未压缩 token** 的完整 KV 做精确 GQA 聚合。这样既把索引候选条目数缩减为原来的 $$1/4$$（且每条目仅 4 头 128 维），又将主注意力的单步读取量锁死在常数上限且不损失原始 KV 精度，在 1M 上下文下相对稠密 FlashInfer GQA 取得 7.6 倍 Prefill 与 4.9 倍 Decode 算子加速 [3，§2.1.2]：

```mermaid
flowchart TB
    U["输入：单路表示（2048 维）"] --> IDX["微块压缩索引器：每 4 token 压成 1 块，全史打分粗筛"]
    IDX --> SEL["选中位置集合：Top-512 微块（≤2048 token）+ 当前未满尾块"]
    U --> QG["主 Query 与输出门支路（16 头）"]
    U --> KV["原始 KV 支路（2 头，保留未压缩历史）"]
    QG --> ATTN["稀疏 GQA 聚合：仅读取选中位置的原始 KV"]
    KV --> ATTN
    SEL --> ATTN
    ATTN --> OUT["输出门控与投影 → 单路更新向量（2048 维）"]
    QG --> OUT
```

### 1. 压缩微块索引器与块因果选行

每层 QSA 的 `Qwen4MoeTextQSAIndexer` 采用 **4 个 Query 头 + 1 个共享 Key 头** 的轻量 MQA 结构，每头宽 $$d_I = 128$$，微块压缩比 $$r = 4$$。记对向量前 64 维施加位置 $$p$$ 的旋转位置编码（其余维度保持不变）的算子为 $$\operatorname{RoPE}_p(\cdot)$$，索引粗筛分三步执行 [1][2]：

1. **轻量投影与 Query 旋转**：`index_qk_proj`（$$W_I \in \mathbb{R}^{2048 \times 640}$$）将单路输入 $$u_t \in \mathbb{R}^{1 \times 2048}$$ 投影为 640 维，按每头 128 维切分为 4 个索引 Query 头与 1 个共享索引 Key 头；随后对每个索引 Query 头（$$i = 1,\ldots,4$$）做零中心 RMSNorm（`q_layernorm`）并按当前位置 $$t$$ 施加部分 RoPE：

   $$
   \bigl[q_t^{I,1},\ldots,q_t^{I,4},\ k_t^I\bigr] = u_t W_I \in \mathbb{R}^{1 \times 640}, \qquad
   \tilde q_t^{I,i} = \operatorname{RoPE}_t\!\bigl(\operatorname{RMSNorm}(q_t^{I,i})\bigr) \in \mathbb{R}^{1 \times 128}.
   $$

2. **先压缩、再旋转的微块 Key**：将有效历史 token 按每 $$r = 4$$ 个连续位置划分为互不重叠的微块 $$b$$（覆盖原始位置 $$\{4b, 4b+1, 4b+2, 4b+3\}$$）。索引器先在 FP32 下对块内 4 个原始 Key 做**均值池化**，再经 `k_layernorm` 零中心归一化，最后以**块首位置 $$4b$$** 施加部分 RoPE：

   $$
   \bar k_b^I = \operatorname{RMSNorm}\!\left(\frac{1}{4}\sum_{j=4b}^{4b+3} k_j^I\right), \qquad
   \tilde k_b^I = \operatorname{RoPE}_{4b}\bigl(\bar k_b^I\bigr) \in \mathbb{R}^{1 \times 128}.
   $$

   **压缩先于 RoPE** 是关键细节：若先旋转再求平均，不同位置的旋转相位会互相抵消；先聚合成内容向量再赋予统一的块首位置坐标，可完整保留相位结构 [3，§2.1.2]。Decode 阶段尚未凑满 4 个 token 的尾块暂存在 `tail` 缓存中，凑满后才生成压缩 Key 写入索引缓存。
3. **块因果打分与位置集合 $$\mathcal{S}_t$$ 构造**：记当前位置 $$t$$ 之前（含 $$t$$）已经完整闭合的微块编号集合为 $$\mathcal{V}_t = \bigl\{b \in \mathbb{N} \mid 4b + 3 \le t\bigr\}$$（共 $$B_t = \lfloor (t+1)/4 \rfloor$$ 块）。查询 $$t$$ 仅对 $$\mathcal{V}_t$$ 内的完整微块打分——4 个索引头各自做点积、经 ReLU 截断负值后求和缩放（截断负值可防止无关头的负点积抵消其他头命中的强匹配信号）：

   $$
   I_{t,b} = \frac{1}{\sqrt{128}}\sum_{i=1}^{4} \operatorname{ReLU}\!\left(\tilde q_t^{I,i} (\tilde k_b^I)^T\right), \qquad b \in \mathcal{V}_t.
   $$

   在总 token 预算 $$K = 2048$$ 下，对应微块预算 $$K_B = K / r = 512$$ 块。选出得分最高的至多 512 个微块 $$\mathcal{B}_t$$，把每块展开回 4 个原始 token 位置，再**无条件并入当前未满尾块内的已见位置** $$\mathcal{T}_t$$（当 $$t+1$$ 恰好是 4 的倍数时 $$\mathcal{T}_t = \varnothing$$，否则含 1—3 个位置，不占 2048 预算），构成最终传给主注意力的位置索引集合 $$\mathcal{S}_t$$ [2，`select_compression_indices`]：

   $$
   \mathcal{B}_t = \operatorname{TopK}_{b \in \mathcal{V}_t}\!\Bigl(I_{t,b},\ \min(512, B_t)\Bigr), \qquad
   \mathcal{T}_t = \bigl\{4B_t,\ 4B_t + 1,\ \ldots,\ t\bigr\},
   $$

   $$
   \mathcal{S}_t = \Bigl(\bigcup_{b \in \mathcal{B}_t} \{4b,\ 4b+1,\ 4b+2,\ 4b+3\}\Bigr) \cup \mathcal{T}_t, \qquad
   M_t = \lvert \mathcal{S}_t \rvert \le 2048 + 3 = 2051.
   $$

   索引器对位置 $$t$$ 的最终输出就是这一长度 $$M_t \le 2051$$ 的整数位置索引列表 $$\mathcal{S}_t$$（形状记作 $$(M_t,)$$），交给下一小节的主注意力按行读取原始 KV。

<details markdown="1">
<summary>块因果边界与未满尾块拼接算例</summary>

设压缩比 $$r = 4$$、序列当前处于第 $$t = 9$$ 个有效位置（0 起始，共 10 个有效 token，编号 0—9）：

- 完整微块共 $$B_9 = \lfloor (9+1)/4 \rfloor = 2$$ 个：块 0（位置 0—3，块首位置 0）与块 1（位置 4—7，块首位置 4），即 $$\mathcal{V}_9 = \{0, 1\}$$。
- 未满尾块为 $$\mathcal{T}_9 = \{8, 9\}$$（2 个 token），未形成完整压缩 Key，不参与 Top-$$K_B$$ 竞争，由 `include_tail=True` 直接并入结果；此时 $$\mathcal{S}_9 = \{0,1,2,3,4,5,6,7,8,9\}$$，$$M_9 = 10$$。
- 当序列长度达到 $$1{,}000{,}000$$ 时，完整微块为 $$250{,}000$$ 个；索引器仅在 25 万个 128 维压缩键上执行 4 头 MQA 打分并挑出 512 块（2048 个原始 token），连同至多 3 个尾块 token 构成 $$M_t \le 2051$$ 的索引列表 $$\mathcal{S}_t$$ 送入主注意力。

</details>

### 2. GQA 稀疏聚合与输出门控

拿到索引器为当前位置 $$t$$ 筛出的位置集合 $$\mathcal{S}_t$$（共 $$M_t \le 2051$$ 个原始位置）后，主注意力（`Qwen4MoeTextAttention`，**16 Query 头 / 2 KV 头，即 8:1 GQA**，每头宽 $$d_h = 256$$）按三步完成稀疏精读与输出 [1][2]：

1. **融合门控与 KV 投影**：`q_proj`（$$W_Q \in \mathbb{R}^{2048 \times 8192}$$）同时产出 16 个主 Query 头与 16 路输出门控，而 `k_proj`、`v_proj`（$$W_K, W_V \in \mathbb{R}^{2048 \times 512}$$）各产出 2 个 KV 头（每头均为 256 维）：

   $$
   \bigl[q_t^{(1)}, g_t^{(1)}, \ldots, q_t^{(16)}, g_t^{(16)}\bigr] = u_t W_Q \in \mathbb{R}^{1 \times 8192}, \qquad
   \bigl[k_t^{(1)}, k_t^{(2)}\bigr] = u_t W_K, \qquad
   \bigl[v_t^{(1)}, v_t^{(2)}\bigr] = u_t W_V.
   $$

2. **QK 归一化、部分 RoPE 与全历史 KV 缓存**：Query（$$i = 1,\ldots,16$$）与 Key（$$m \in \{1, 2\}$$）分别通过逐头零中心 RMSNorm（`q_norm`、`k_norm`），并仅对每头**前 64 维**施加位置 $$t$$ 的旋转位置编码（`partial_rotary_factor = 0.25`，$$\theta = 10^7$$），后 192 维保留纯内容表示（NoPE）：

   $$
   \tilde q_t^{(i)} = \operatorname{RoPE}_t\!\bigl(\operatorname{RMSNorm}(q_t^{(i)})\bigr) \in \mathbb{R}^{1 \times 256}, \qquad
   \tilde k_t^{(m)} = \operatorname{RoPE}_t\!\bigl(\operatorname{RMSNorm}(k_t^{(m)})\bigr) \in \mathbb{R}^{1 \times 256}.
   $$

   旋转维度与索引器的 64 维一致，并复用多模态交错 3D M-RoPE（`mrope_section = [11, 11, 10]`，共 32 对旋转频率、对应前 64 维）；在纯文本场景下三维坐标相同，退化为标准一维部分 RoPE [2]。将历史位置 $$0,\ldots,t$$ 的 $$\tilde k_j^{(m)}$$ 与 $$v_j^{(m)}$$ 按行堆叠，得到当前步的全历史原始 KV 缓存矩阵 $$\tilde K^{(m)}, V^{(m)} \in \mathbb{R}^{(t+1) \times 256}$$。
3. **按 $$\mathcal{S}_t$$ 稀疏读取与门控输出**：8:1 GQA 下，第 $$i \in \{1,\ldots,16\}$$ 个 Query 头对应第 $$m = \lceil i/8 \rceil$$ 个 KV 头。主注意力先从全历史缓存中按行抽出位置属于 $$\mathcal{S}_t$$ 的 $$M_t$$ 行，构成稀疏子矩阵 $$\tilde K_{\mathcal{S}_t}^{(m)}, V_{\mathcal{S}_t}^{(m)}$$：

   $$
   \tilde K_{\mathcal{S}_t}^{(m)} = \bigl[\tilde k_j^{(m)}\bigr]_{j \in \mathcal{S}_t} \in \mathbb{R}^{M_t \times 256}, \qquad
   V_{\mathcal{S}_t}^{(m)} = \bigl[v_j^{(m)}\bigr]_{j \in \mathcal{S}_t} \in \mathbb{R}^{M_t \times 256}.
   $$

   随后用 $$\tilde q_t^{(i)} \in \mathbb{R}^{1 \times 256}$$ 与转置后的稀疏 Key 做缩放点积 Softmax 聚合（权重向量形状 $$1 \times M_t$$，聚合结果回到 $$1 \times 256$$），乘以逐通道 sigmoid 输出门，最后拼接 16 头经 `o_proj`（$$W_O \in \mathbb{R}^{4096 \times 2048}$$）还原为 2048 维交回 GR 写回四路：

   $$
   \tilde o_t^{(i)} = \operatorname{softmax}\!\left(\frac{\tilde q_t^{(i)} \bigl(\tilde K_{\mathcal{S}_t}^{(m)}\bigr)^T}{\sqrt{256}}\right) V_{\mathcal{S}_t}^{(m)} \odot \sigma\!\bigl(g_t^{(i)}\bigr) \in \mathbb{R}^{1 \times 256}, \qquad
   y_t = \operatorname{Concat}_{i=1}^{16}\bigl(\tilde o_t^{(i)}\bigr) W_O \in \mathbb{R}^{1 \times 2048}.
   $$

### 3. 混合缓存开销与独立索引取舍

QSA 在稀疏检索架构上有两项核心取舍：

- **只压缩索引键、不压缩主 KV**：QSA 的主注意力直接读取原始 token 级 GQA KV，省去独立的滑动局部窗口分支（近期精细语义由前 3 层 GDN 与当前未满尾块共同覆盖）。
- **10 层各自独立索引**：在 3:1 混合架构中，相邻两层 QSA 之间隔着 3 层 GDN 变换，层间注意力分布相似度低于纯注意力模型。论文消融实验显示，跨相邻 QSA 层共享 Top-K 索引（IndexShare）在 RULER 长上下文评测上得分明显下降，而各层独立维持 $$r=4$$ 压缩索引即可在更低延迟下匹配全量注意力基线 [3，§2.1.2]。

由于 40 层中仅 10 层保存 token 级 KV Cache 且每层只有 2 个 KV 头，整网在原生 1M（$$2^{20} = 1{,}048{,}576$$ token）上下文下的缓存占用大幅降低（以 BF16 存储 KV 与索引键、FP32 存储 GDN 状态，统一按二进制 KiB/MiB/GiB 核算）：

| 缓存对象 | 覆盖层数 | 单 token / 固定增量 | 原生 1M（$$2^{20}$$）单序列估算 |
| --- | --- | --- | --- |
| QSA 主 KV Cache（K + V） | 10 层 | $$10 \times 2 \times (2 \times 256) \times 2\text{ B} = 20\text{ KiB/tok}$$ | 约 20.0 GiB |
| QSA 压缩索引 Key（每 4 tok 一行） | 10 层 | $$10 \times \frac{1}{4} \times 128 \times 2\text{ B} = 0.625\text{ KiB/tok}$$ | 约 0.625 GiB（640 MiB） |
| GDN 矩阵状态与 Conv1d 滑窗 | 30 层 | 固定 $$30 \times (2\text{ MiB} + 64\text{ KiB})$$ | 约 61.9 MiB（常数） |
| PLE 空洞卷积与 2-token 历史 | 1 层 | 固定 $$8192 \times 9 \times 2\text{ B} + 16\text{ B}$$ | 约 144 KiB（常数） |

全网每 token 增量仅约 20.63 KiB（精确值 20.625 KiB/tok，1M 单序列合计约 20.69 GiB），较同层数稠密 GQA 降低数倍，成为单节点承载原生 1M 上下文的基础。

## 六、稀疏 MoE 与门控共享专家

注意力子层的更新经 GR 写回四路后，`mlp_hyper_connection` 再次将四路门控收缩为单路表示，送入全 40 层一致的稀疏 MoE 子层（`Qwen4MoeTextSparseMoeBlock`）[1][2]。由于 MoE 对序列中的每个位置独立做特征变换、不涉及跨位置交互，本节省略时间下标 $$t$$，直接将 GR 读出的单位置向量记为 $$x \in \mathbb{R}^{1 \times 2048}$$。每层配置 **256 个路由专家**（每次激活 $$k_{\mathrm{moe}} = 8$$ 个）与 **1 个常驻共享专家**，单 token 共执行 9 个专家（占专家总数的 3.5%）。

```mermaid
flowchart TB
    X["输入：单路表示（2048 维）"] --> SH["门控共享支路：1 个常驻共享专家 × 标量门控"]
    X --> R["路由打分：从 256 个专家选出 Top-8 并重归一化权重"]
    X --> EXP["路由专家支路：并行执行选中的 8 个专家并加权求和"]
    R --> EXP
    SH --> ADD["两支路相加 → 输出单路更新向量（2048 维）"]
    EXP --> ADD
```

### 1. Softmax Top-8 路由与门控共享支路

输入 $$x \in \mathbb{R}^{1 \times 2048}$$ 同时走路由与共享两条并行支路：

1. **路由支路**：线性路由器 $$W_R \in \mathbb{R}^{2048 \times 256}$$ 产生 logits $$z = x W_R \in \mathbb{R}^{1 \times 256}$$，在 FP32 下对全部 256 个专家做 Softmax 得到概率分布 $$p = \operatorname{softmax}(z)$$，按概率选出前 8 个专家集合 $$\mathcal{E}(x) = \operatorname{TopK}(p, 8)$$，再按 `norm_topk_prob = True` 在选中集合内重归一化权重：

   $$
   g_e = \frac{p_e}{\sum_{v \in \mathcal{E}(x)} p_v}, \qquad e \in \mathcal{E}(x).
   $$

2. **门控共享支路**：共享专家始终接收 $$x$$，其输出先乘上由 `shared_expert_gate`（$$W_{\mathrm{sg}} \in \mathbb{R}^{2048 \times 1}$$）动态预测的标量门控 $$\sigma(x W_{\mathrm{sg}})$$，再与路由支路相加得到交回 GR 的单路更新向量 $$y$$：

   $$
   y = \operatorname{MoE}(x) = \sigma(x W_{\mathrm{sg}})\,\operatorname{Expert}_{\mathrm{shared}}(x) + \sum_{e \in \mathcal{E}(x)} g_e\,\operatorname{Expert}_e(x) \in \mathbb{R}^{1 \times 2048}.
   $$

   相比固定权重叠加共享专家，动态 sigmoid 门控允许模型在处理高度专业化 token 时调低共享专家比重、在通用语法或常识 token 上调高权重，并延续全网统一的有界门控风格。

### 2. 标准 SwiGLU 变换与负载均衡

路由专家与共享专家内部结构完全相同，均采用标准 SwiGLU（中间宽度 512）：

$$
\operatorname{Expert}(x) = \bigl(\operatorname{SiLU}(x W_{\mathrm{gate}}) \odot (x W_{\mathrm{up}})\bigr) W_{\mathrm{down}},
$$

其中 $$W_{\mathrm{gate}}, W_{\mathrm{up}} \in \mathbb{R}^{2048 \times 512}$$，$$W_{\mathrm{down}} \in \mathbb{R}^{512 \times 2048}$$。在权重存储与推理实现中，同一层的 256 个路由专家会将各自的 `gate_proj` 与 `up_proj` 打包合并为三维张量 `gate_up_proj`：因为单个专家矩阵较窄且每批 token 命中的专家各不相同，打包存储便于底层算子用**分组 GEMM（Grouped GEMM）**在单次内核启动内并行完成所有命中专家的矩阵乘，减少大量小矩阵零散启动的调度开销 [2，`Qwen4MoeTextExperts`]。

训练阶段采用 Switch 风格的辅助负载均衡损失（损失权重 `router_aux_loss_coef = 0.001`），避免所有 token 集中涌向少数热门专家 [1][2，`load_balancing_loss_func`]。

<details markdown="1">
<summary>负载均衡辅助损失的直觉与公式</summary>

如果不加约束，稀疏路由在训练初期极易触发“马太效应”：随机初始化中偶然分得更多样本的少数专家更新更快、误差更低，路由器因此进一步向它们倾斜，最终导致绝大多数 token 坍塌到少数专家、其余专家长期闲置（同时造成多卡专家并行的严重负载拖尾）。

令单个训练批次内共有 $$N$$ 个 token、每 token 选 $$k = 8$$ 个专家（总路由槽位数为 $$kN$$）。记专家 $$e \in \{1,\ldots,E\}$$（$$E = 256$$）实际分得的槽位占比为 $$f_e$$，全批次 token 路由到该专家的平均概率为 $$P_e$$：

$$
f_e = \frac{1}{k N}\sum_{n=1}^{N} \mathbf{1}\!\bigl[e \in \mathcal{E}(x_n)\bigr], \qquad
P_e = \frac{1}{N}\sum_{n=1}^{N} p_e(x_n), \qquad
\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e.
$$

其中 $$\sum_{e=1}^{E} f_e = \sum_{e=1}^{E} P_e = 1$$；$$f_e$$ 来自离散 Top-8 计数（不可微），$$P_e$$ 来自连续 Softmax 概率（可微）。反向传播时，辅助损失对 $$P_e$$ 的梯度正比于 $$E f_e$$：某个专家当前实际负载 $$f_e$$ 越高，受到的降权惩罚越强；由于 $$f_e$$ 与 $$P_e$$ 由同一路由器产生并保持正相关，最小化 $$\mathcal{L}_{\mathrm{aux}}$$ 会把路由流量推向 256 个专家的均匀分布（$$f_e = P_e = 1/E$$ 时取得基准值 $$1$$）。

</details>

## 七、Per-Layer N-gram Embedding 条件记忆

前面四个章节已经完整闭合了全网 40 层共用的 block（包括第 0 层）。除此之外，大模型还需要记住大量固定词组、专有名词与局部习惯搭配：如果全部依靠深层 MoE 或注意力权重隐式拟合，既消耗激活算力，又挤占长程推理容量。

**Per-Layer N-gram Embedding（PLE）** 为主干外挂了一座 20.48B 参数的静态查找表 [2][3]：与注意力 KV 或 GDN 矩阵根据本次上下文动态构建不同，PLE 存放的是训练学得、推理期保持固定的短模式向量——根据截至当前位置的连续 2 个、3 个 token ID 组合（即 2-gram 与 3-gram）按确定性哈希规则直接查表，再借助第 1 层入口的四路残差状态计算上下文门控，经空洞短卷积注入四路状态。

关于挂载数量与位置，Qwen4 做出了两项明确的工程决定：首先，架构报告的消融实验表明，将同等词表预算拆分到多个网络层并无稳定收益，仅挂载单层已足够 [3，§2.3.1]；其次，这一层挂在**第 1 层（1 起始第 2 层）**入口而非第 0 层入口——因为 20.48B 的哈希表体量庞大、部署时常驻主机内存而非加速器显存，若在第 0 层入口直接查表，GPU 只能原地空等 PCIe 跨总线搬运表行；改挂在第 1 层入口后，系统可在 GPU 执行第 0 层 GDN 与 MoE 计算的同时，依据已知的 `input_ids` 从主机内存异步预取第 1 层所需的表行，用第 0 层算力掩盖 PCIe 传输延迟且不占用加速器显存 [2][3]。

```mermaid
flowchart TB
    IDS["输入 1：截至当前位置的原始 token IDs"] --> HASH["多头素数哈希查表（2/3-gram × 8 头）→ 静态记忆向量"]
    X["输入 2：第 1 层入口四路残差状态（4 × 2048）"] --> GATE["四路上下文门控：按各路状态匹配度调制共享记忆"]
    HASH --> GATE
    GATE --> CONV["空洞短卷积聚合：拼接相邻 3-gram 局部片段"]
    GATE --> ADD["门控记忆与卷积输出相加 → 叠加回四路残差"]
    CONV --> ADD
    X --> ADD
    ADD --> OUT["输出：增强后的四路残差状态（4 × 2048）"]
```

### 1. 多头素数哈希寻址

PLE 直接基于原始 token ID 寻址（跳过大小写或空白折叠的词表归一化，架构报告指出该类压缩在其训练配方中未带来稳定收益 [3，§2.3.2]）。计算位置 $$t$$ 的 2-gram 与 3-gram 时，需要向前回看相邻的 token ID 组合 $$(\mathrm{id}_{t-1}, \mathrm{id}_t)$$ 与 $$(\mathrm{id}_{t-2}, \mathrm{id}_{t-1}, \mathrm{id}_t)$$。若 $$t$$ 处于序列开头（例如 $$t = 0$$ 不存在 $$t-1, t-2$$）或紧接在一条已结束文档之后，直接跨边界回看会把两段无关文档的尾首 token 拼成伪短语。因此，寻址前先沿序列检测 `eos_token_id`（248044）与多样本拼接序列（packed sequence）边界 `seq_idx`，凡越过当前分段起点或前一个 EOS 的回看槽位统一替换为 `eos_token_id`，记清洗后的第 $$j$$ 步回看 token ID 为 $$\widetilde{\mathrm{id}}_{t-j}$$（$$j \in \{0, 1, 2\}$$）[2，`Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos`]。

发布配置 `ngram_size = 3`、`heads_per_ngram = 8`，同时覆盖 **2-gram 与 3-gram** 两种阶数，每阶配备 8 个独立哈希头，共 $$2 \times 8 = 16$$ 个头。对同一阶数 $$n \in \{2, 3\}$$，先用固定奇数乘子 $$a_0, \ldots, a_{n-1}$$ 将最近 $$n$$ 个有效 token ID 做乘法与位异或混合得到整数哈希 $$H_n(t)$$，再对各头互不相同的素数桶容量 $$p_{n,r}$$ 取模并加上基址偏移 $$o_{n,r}$$ 得到物理表行号 $$h_{n,r}(t)$$：

$$
H_n(t) = \bigoplus_{j=0}^{n-1} \bigl(a_j \widetilde{\mathrm{id}}_{t-j}\bigr), \qquad
h_{n,r}(t) = o_{n,r} + \bigl(H_n(t) \bmod p_{n,r}\bigr), \qquad n \in \{2, 3\},\ r = 1,\ldots,8.
$$

若只用单张哈希表，有限桶空间下不同短语一旦取模碰撞就会读出完全相同的向量；配置 8 个桶容量互不相同的素数头后，两个短语即便在某个头发生碰撞，在其他头仍大概率落入不同物理行。将 16 个头查出的 128 维向量首尾拼接，即可分散碰撞影响并构成当前位置的 2048 维静态记忆向量 $$e_t$$：

$$
e_t = \operatorname{Concat}_{n \in \{2,3\},\ r = 1,\ldots,8} \operatorname{Table}\bigl[h_{n,r}(t)\bigr] \in \mathbb{R}^{1 \times 2048}.
$$

16 个头合计约 1.60 亿行 × 128 维（约 20.48B 参数），部署时常驻主机内存；地址映射规则固定不变，各行向量随主干端到端训练更新 [1][2]。

<details markdown="1">
<summary>哈希乘子构造、分片存储布局与多头避碰算例</summary>

1. **固定奇数乘子**：基于 `seed = 1234` 与 SplitMix64 伪随机混洗，为 $$j \in \{0, 1, 2\}$$ 生成三个在 `int64` 安全范围内的奇数乘子 $$a_0, a_1, a_2$$（保证 `a_j * vocab_size` 不溢出 64 位有符号整数）。
2. **Decode 历史槽位缓存**：由于 Decode 阶段每次仅输入 1 个新 token，推理缓存额外保留前 $$n_{\max}-1 = 2$$ 个历史 token ID，使单步 Decode 与整段 Prefill 产出完全一致的 $$\widetilde{\mathrm{id}}_{t-j}$$ 与哈希地址 $$h_{n,r}(t)$$。
3. **物理行对齐与分片**：16 个素数依次取自 $$10^7$$ 之上的连续素数（从 $$10{,}000{,}019$$ 至 $$10{,}000{,}339$$），总有效行数为 $$160{,}003{,}086$$，向上对齐到 512 的倍数后为 $$160{,}003{,}584$$ 行，合计 $$160{,}003{,}584 \times 128 = 20{,}480{,}458{,}752$$ 个参数。检查点按行切分为 128 个分片，加载时拼接为单张查表权重，并在设备映射中被标记为 `_no_placement_params` 以避免显存溢出 [1][2]。
4. **两头避碰示例**：设 $$p_{2,1} = 11$$、$$p_{2,2} = 13$$，偏移分别为 $$o_{2,1} = 0$$、$$o_{2,2} = 11$$。若短语 A 与 B 的混合整数分别为 $$25$$ 和 $$36$$，二者在头 1 同余 $$3$$（发生碰撞，共读第 3 行），但在头 2 余数分别为 $$12$$ 与 $$10$$（对应第 23 行与第 21 行）。16 头拼接后大幅降低不同短语完全重合的概率。

</details>

### 2. 上下文门控与空洞短卷积注入

同一短语在不同语境下的相关度差异很大，且单点查表至多只看到 3 个 token。PLE 先用上下文门控决定四条残差流各自吸收多少候选记忆，再用空洞短卷积把相邻短语记忆拼成更长的局部词法片段 [2，`Qwen4MoeTextPLELayer`]：

1. **共享内容与逐路门控匹配**：设第 1 层入口四路状态为 $$X_t \in \mathbb{R}^{4 \times 2048}$$（第 $$i$$ 路记作 $$X_{t,i}$$）。将查表向量 $$e_t \in \mathbb{R}^{1 \times 2048}$$ 经 $$W_V \in \mathbb{R}^{2048 \times 2048}$$ 投影为一路共享 Value $$v_t = e_t W_V \in \mathbb{R}^{1 \times 2048}$$（提供候选短语内容），经 $$W_K \in \mathbb{R}^{2048 \times 8192}$$ 投影并切分为四路 Key $$K_t = \operatorname{reshape}_{4 \times 2048}(e_t W_K) \in \mathbb{R}^{4 \times 2048}$$（第 $$i$$ 行记作 $$k_{t,i}$$，分别衡量与 $$X_{t,i}$$ 的匹配度）。对 $$X_{t,i}$$ 与 $$k_{t,i}$$ 复用与 GR 相同的逐路零中心 RMSNorm（`norm_query`、`norm_key`），再按路做缩放点积算出四路标量门值：

   $$
   \hat x_{t,i} = \operatorname{RMSNorm}_{\gamma_{q,i}}(X_{t,i}), \qquad
   \hat k_{t,i} = \operatorname{RMSNorm}_{\gamma_{k,i}}(k_{t,i}),
   $$

   $$
   \delta_{t,i} = \frac{\hat x_{t,i} \hat k_{t,i}^T}{\sqrt{2048}}, \qquad
   \eta_{t,i} = \sigma\!\left(\operatorname{sign}(\delta_{t,i})\sqrt{\max(\lvert \delta_{t,i} \rvert, 10^{-6})}\right), \qquad i = 1,\ldots,4.
   $$

   这里带符号平方根用于压缩极端点积的幅度、防止 sigmoid 进入梯度趋近于 0 的饱和区，而 $$\max(\lvert \delta_{t,i} \rvert, 10^{-6})$$ 避免平方根在 0 点处导数发散（当 $$\delta_{t,i} = 0$$ 时符号函数取 0，门值直接等于 $$\sigma(0) = 0.5$$）。四路门控记忆为 $$m_{t,i} = \eta_{t,i} v_t$$，四路首尾拼接记作 $$m_t = [m_{t,1}, m_{t,2}, m_{t,3}, m_{t,4}] \in \mathbb{R}^{1 \times 8192}$$。
2. **空洞因果深度卷积与残差加回**：单步 3-gram 记忆仅覆盖 3 个相邻 token；为拼出更完整的局部词法模式，将各位置的 $$m_t$$ 沿时间维堆叠成序列 $$m \in \mathbb{R}^{T \times 8192}$$，先做分组零中心 RMSNorm（`norm_conv`），再送入核宽 `ple_conv_kernel_size = 4`、空洞率 `dilation = ngram_size = 3` 的 8192 通道因果深度卷积——感受野恰好采样位置 $$t, t-3, t-6, t-9$$，将 4 段互不重叠的相邻 3-gram 记忆拼成跨度达 12 个 token 的局部片段——经 SiLU 激活后与 $$m_t$$ 相加，再按每路 2048 维切回 $$4 \times 2048$$ 叠加到四路残差：

   $$
   \Delta X_t = \operatorname{reshape}_{4 \times 2048}\!\left(m_t + \operatorname{SiLU}\!\left(\operatorname{CausalConv1d}_{k=4,\ \mathrm{dilation}=3}\bigl(\operatorname{RMSNorm}_{\mathrm{conv}}(m)\bigr)_t\right)\right) \in \mathbb{R}^{4 \times 2048},
   $$

   $$
   X'_t = X_t + \Delta X_t.
   $$

卷积权重初始化为 0，保证训练初期平滑起步。Decode 阶段计算位置 $$t$$ 的空洞卷积最远回看到 $$t - (4-1) \times 3 = t - 9$$，因此推理缓存只需保留紧邻当前步之前的 $$(4-1) \times 3 = 9$$ 个历史位置（$$t-9 \ldots t-1$$）的卷积输入滑窗即可完成单步更新 [2]。

## 八、训练梯度传播与优化器协同

前向计算将输入序列映射为下一 token 分布，训练则以语言建模交叉熵主损失叠加辅助负载均衡损失，沿计算图反向更新参数。Qwen4 架构报告将模型结构、长上下文稀疏切换与优化器配置作为同一设计问题联合求解 [3，§2.1.2、§3]。

### 1. 端到端梯度回传与各模块边界

- **Gated Residual 的恒等主干**：由于去掉了路间混合矩阵 $$B$$，单步写回 $$X'_i = X_i + c_i y$$ 对旧状态的直接梯度为恒等算子（$$\partial X'_i / \partial X_i = I$$），避免矩阵连乘带来的范数放大或衰减；同时，输出梯度既经 $$\sum_i c_i (\partial \mathcal{L}/\partial X'_i)$$ 汇入子层 $$F$$，也回传训练瓶颈读入门控 $$W_{\mathrm{down}}, W_{\mathrm{up}}$$、写回权重 $$W_{\mathrm{inj}}$$ 与分组零中心归一化增益。
- **Gated DeltaNet 的分块反向传播**：借助 64-token UT 分块并行表达，反向传播同样化为块内矩阵乘与跨块状态梯度递推，无需保存每个 token 的完整矩阵状态；FP32 状态精度与 Q/K L2 归一化共同保持长序列反向数值稳定。
- **MoE 的离散路由边界**：Top-8 索引本身不求导，梯度沿选中专家的连续权重 $$g_e$$ 传回全专家 Softmax 路由器与被选专家内部权重；共享专家与 `shared_expert_gate` 在每个位置均获得连续监督。
- **PLE 的稀疏表项更新**：整数哈希地址不可微，反向传播将命中同一物理行 $$a$$ 的所有位置梯度直接累加至 $$\operatorname{Table}[a]$$，并回传训练 `key_proj`、`value_proj`、三组归一化与空洞短卷积。

### 2. QSA 两阶段蒸馏与稀疏联合训练

QSA 的 Top-$$K_B$$ 微块选行属于不可微的离散索引操作：仅靠语言建模主损失，梯度可以训练被选中的原始 KV 与主 Query，却无法穿过离散索引回传给索引器打分参数。架构报告披露了在 256K 长度继续预训练（CPT）阶段将全量注意力切换为 QSA 的两阶段监督方案 [3，§2.1.2]：

1. **阶段一：稠密蒸馏（Dense Distillation）**：冻结主干，仅训练轻量索引器（1,000 步，约 2B token，学习率 $$10^{-3}$$）。将教师全量注意力跨所有头求和并做 $$L_1$$ 归一化得到 token 级概率分布 $$a_{i,j}$$，再按每 $$r=4$$ token 做**最大池化**对齐到微块维度 $$\hat a_{i,b} = \max_{4b \le j \le 4b+3} a_{i,j}$$（保留块内最显著的局部峰值信号），按可见微块归一化为概率分布后，在全部 $$N$$ 个有效位置上以块级 KL 散度监督索引分数 $$I_{i,b}$$：

   $$
   \mathcal{L}_{\mathrm{distill}} = \frac{1}{N}\sum_{i=1}^{N} D_{\mathrm{KL}}\!\left(\operatorname{Normalize}(\hat a_{i,:}) \,\Vert\, \operatorname{softmax}(I_{i,:})\right).
   $$

2. **阶段二：稀疏联合训练（Sparse Training）**：启用索引器选出的 Top-512 块与未满尾块构成稀疏掩码，同步微调主干与索引器（8,000 步，约 200B token，学习率 $$2.5 \times 10^{-5}$$）。此时索引器的 KL 损失仅在选中的 Top-$$K_B$$ 块内对重归一化后的教师分布计算，配合融合算子在不显式物化稠密注意力矩阵的前提下同步输出稀疏结果与蒸馏梯度。报告显示阶段二后的语言建模损失与全量注意力基线差距仅在 $$10^{-4}$$ 量级，且在 512K—1M 的 RULER 与 MRCR 长程检索任务上反超全量基线 [3，§2.1.2]。

### 3. Muon 与 AdamW 分层协同优化

主干二维线性权重采用 **Muon** 优化器：直观而言，Muon 对参数矩阵的动量施加近似正交化，使不同奇异方向的更新步幅保持均衡，避免少数主方向主导收敛 [3，§3.1][5]。

这种更新机制直接约束了融合权重的处理方式——**按算子语义拆分后再分别正交化**：推理与存储阶段为提高访存效率常把多个投影合并为单个张量，但在优化器侧必须把 QKV 投影、GDN 输入投影按头拆分，把 SwiGLU 的 `gate_up_proj` 拆回独立的 `gate` 与 `up` 子矩阵后再各自正交化，避免无关注意力头或不同功能的分支共享奇异空间。与此同时，缺乏二维线性映射结构、极度细长或极度稀疏更新的参数（如 Embedding、归一化、路由器、GR 瓶颈投影与 20.48B PLE 查表权重）则保留在 AdamW / Adam 中处理 [3，§3.1]。

<details markdown="1">
<summary>Muon 迭代配置、参数分组与优化器分工</summary>

**Muon 数值实现细节**（引自论文 §3.1）：对 Nesterov 动量（$$\mu = 0.95$$）施加 8 步 Polar Express 系数排布的 Newton–Schulz 正交化迭代（前置 Frobenius 归一化稳定常数 $$10^{-14}$$），按 $$\gamma(A,B) = 0.2\sqrt{\max(A,B)}$$ 对齐不同矩阵形状的更新 RMS，并配合 Canzona 调度器在分布式 DP/TP 下均衡正交化算力负载。

| 参数类别 | 优化器配置 | 分组原因 |
| --- | --- | --- |
| QSA Q/K/V 与 O 投影、GDN 输入/输出投影 | Muon（按头拆分正交化） | 真实线性映射，按头拆分保持独立奇异空间 |
| 路由与共享专家的 `gate`、`up`、`down` | Muon（`gate`/`up` 拆分） | 稠密二维线性变换，提升基准表现 |
| PLE 的 `key_proj`、`value_proj` | Muon | 常规二维线性投影 |
| 词表 Embedding、LM Head、RMSNorm、输出门、GDN 标量衰减/步长 | AdamW | 非线性映射、逐头标量或门控激活，不适用正交化 |
| MoE 路由器、GR 瓶颈投影（`W_down`/`W_up`） | AdamW | 路由器各输出维对应独立专家；GR 瓶颈投影（8192 与 256）过于细长 |
| PLE N-gram 查表权重（20.48B） | Adam（关闭权重衰减） | 极度稀疏查表更新，防止未命中行衰减退化 |

</details>

## 九、完整前向流程与架构对照

将全部模块接回主干，Qwen4-35B-A3B 的一次自回归文本前向流程如下：

1. **输入展开与第 0 层**：查词表 Embedding 得到 $$2048$$ 维向量并复制为四路残差状态；第 0 层执行 GR、GDN 与 MoE，同时主机内存按当前 token 序列异步预取第 1 层所需的 PLE 哈希行。
2. **第 1 层条件记忆注入**：入口处根据 2-gram 与 3-gram 查出 16 个 128 维向量，经四路上下文门控与空洞率 3 的因果短卷积拼出局部词法片段并加回四路残差。
3. **40 层混合主干推进**：按 $$10 \times (3\text{ GDN} + 1\text{ QSA})$$ 交替推进。每子层均经 GR 分组归一化与逐通道门控读入、单路计算、4 标量纯累加写回；GDN 维护固定 2 MiB/层的矩阵状态，QSA 每 4 层以微块压缩索引器从原生百万上下文中选出至多 2051 个原始 token 参与 GQA 聚合；每层均经门控共享专家与 Top-8 路由专家完成特征变换。贯穿全网的零中心 RMSNorm 与有界 Sigmoid 门控（覆盖 GR 读入/写回、GDN 输出门、QSA 输出门、MoE 共享专家门与 PLE 注入门）共同压低离群激活，维持超长上下文下的数值稳态。
4. **末端收缩与输出**：`hyper_connection_mixer` 将第 39 层输出的四路状态做一次最终门控收缩，直接送入 LM Head 与 Softmax 输出下一 token 分布；启用投机解码时，独立挂载的 1 层 QSA+MoE MTP 模块复用末层表示与 QSA 索引执行多步草拟 [1][3，§2.1.2]。

与前文剖析的 [DeepSeek-V4.1-Flash]({% link _llm_inference/deepseek_v41_flash.md %}) 放在同一坐标系下对照，两者面对相同的“大容量、低激活、长上下文”目标，在五个核心维度采用了不同设计：

| 架构维度 | DeepSeek-V4.1-Flash | Qwen4-35B-A3B |
| --- | --- | --- |
| 宏观序列组织 | 20 层编码器 + 20 层解码器（CED），编码器边界共享全局 KV | 40 层同构混合主干，$$10 \times (3\text{ GDN} + 1\text{ QSA})$$ 交替推进 |
| 长上下文检索 | CSA2：编码器压缩 KV、解码器两级 Top-K（512）+ 128 局部窗 + 跨层共享 | 30 层 GDN 常数状态 + 10 层独立 QSA（索引键 $$4\times$$ 压缩，Top-2048 原始 KV + 尾块） |
| 四路残差机制 | Single-Pass mHC：标量错移读入 + 20 轮 Sinkhorn 双随机路间混合 $$B$$ | Gated Residual：逐通道门控读入（兼作 Pre-Norm）+ 无路间混合纯累加 |
| 条件记忆模块 | Engram（第 1、14 两层，2/3/4-gram 共 24 头，词表规范化） | PLE（仅第 1 层 20.48B，2/3-gram 共 16 头，原始 ID + 空洞短卷积） |
| 稀疏专家设计 | 384 选 6 + 1 固定权重共享专家，带数值截断的 SwiGLU | 256 选 8 + 1 Sigmoid 门控共享专家，标准 SwiGLU |

## 参考资料与版本边界

查阅日期：2026-12-16。权重与配置核对自官方 Hugging Face 仓库 `Qwen/Qwen4-35B-A3B` 固定修订 `c93e56b88723044caa5fb44d752795e41f7a0cc8`（2026-12-08）；前向算子与配置校验核对自 `huggingface/transformers` 固定提交 `f9782f815cf4a249e87d844910a41b206690b3e3`（2026-12-16）。

- [1] Qwen Team，`Qwen/Qwen4-35B-A3B` 官方模型仓库（revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`），`config.json`、`README.md` 与 `model.safetensors.index.json`。文本主干尺寸、层排布、PLE 分片与参数总量核对依据。
- [2] Hugging Face `transformers`（commit `f9782f815cf4a249e87d844910a41b206690b3e3`），`src/transformers/models/qwen4_moe/configuration_qwen4_moe.py`、`modeling_qwen4_moe.py` 与 `src/transformers/masking_utils.py`。`Qwen4MoeTextRMSNorm`、`Qwen4MoeTextGatedResidual`、`Qwen4MoeTextPLELayer`、`Qwen4MoeTextNGramEmbedding`、`Qwen4MoeTextGatedDeltaNet`、`Qwen4MoeTextQSAIndexer`、`Qwen4MoeTextAttention` 与 `Qwen4MoeTextSparseMoeBlock` 的前向与缓存状态定义。
- [3] Zihan Qiu 等（Qwen Team），*On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*（2026），arXiv:2608.30320v1，§2.1—2.3、§3.1。GDN 混合消融、QSA 两阶段蒸馏与稀疏训练、GR 路径分解与 FP8 残差、PLE 单层放置与词表缩放、Muon/AdamW 分层优化与 Canzona 调度依据。
- [4] Songlin Yang、Jan Kautz 与 Ali Hatamizadeh，*Gated Delta Networks: Improving Mamba2 with Delta Rule*（2024），arXiv:2412.06464。门控 Delta 递推与 UT/WY 分块并行推导基础。
- [5] Keller Jordan 等，*Muon: An optimizer for hidden layers in neural networks*（2024）。Newton–Schulz 动量正交化优化器基础。
- [6] Cheng 等，*Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*（2026），arXiv:2601.07372。大规模哈希查表与上下文门控条件记忆设计对照。

本文基于发布配置、参考建模源码与架构报告做静态对照核算，未加载完整 113.6 GB 权重执行在线推理或吞吐基准测试；MTP 模块因 `transformers` 文本因果建模类默认忽略 `^mtp\.` 权重，仅依据检查点键名与报告结论标明结构位置，不展开未核对的前向细节。
