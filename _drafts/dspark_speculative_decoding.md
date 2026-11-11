---
layout: post
title: 神经网络原理与架构（五）：DSpark 半自回归草拟与推测解码
tags: deepseek dspark speculative-decoding llm 深度学习 推测解码
date: 2026-11-09
update: 2026-11-12
---

* TOC
{:toc}

## 系列导读

本系列沿着“输入形成表示，损失训练表示变换”的主线展开：

1. [前馈网络、梯度下降与反向传播]({% link _drafts/gradient_descent_and_backpropagation.md %})
2. [循环网络、序列学习与注意力]({% link _drafts/rnn_to_attention.md %})
3. [Decoder-only Transformer 的计算、训练与生成]({% link _drafts/decoder_only_attention.md %})
4. [DeepSeek-V4.1-Flash 的主干结构与条件记忆]({% link _drafts/deepseek_v41_flash.md %})
5. **本文：DSpark 半自回归草拟与推测解码**

上一篇确定了主干网络如何从前缀计算下一 token 的条件概率分布。增量生成在得到一个词后，必须将其加入上下文并再次调用主干模型；受限于自回归的因果依赖，模型每一步前向只能串行确认一个 token，在大模型场景下显著受制于访存带宽和串行延迟。

推测解码（Speculative Decoding）通过引入辅助机制突破这一串行瓶颈：先由轻量草拟模型快速提出一段连续候选，再交由大主干在一次前向中并行评分并无偏验证。本文聚焦 DeepSeek-V4.1 采用的 DSpark 体系，沿着“草拟候选、选择验证前缀、恢复目标分布”的一轮计算，分析半自回归网络、置信度调度与训练方法。[1]—[5]

本文区分三个层次：V4.1 技术报告说明模型配置与训练阶段；1017 参考源码展示草拟器前向；DSpark 原论文给出训练目标、校准与调度算法。参考源码中的 `forward_spec` 尚未接入 `generate.py` 的逐 token 生成循环，因而完整的调度、拒绝采样与缓存回滚应结合论文和推理引擎理解。[1][3][4]

<!-- huggingface repo for deepseek v4.1 flash: ~/develop/upstream/DeepSeek-V4.1-Flash-1017 -->

## 一、自回归的串行困境与推测解码

### 单步生成的访存带宽瓶颈

在小批量增量 Decode 中，每个请求每轮只增加一个 token，参与计算的权重难以在足够多的 token 间摊销读取成本，算术强度（运算量与访存量之比）较低。对 MoE 模型，专家部分主要涉及被激活的参数；随着批量、上下文长度和缓存开销变化，瓶颈也会在权重访存、KV 读取与计算之间转移。推测解码的机会在于：一次调用主干处理多个位置，让同一轮执行推进更多 token。

### 轻量草拟与批量因果验证

推测解码通过改变执行粒度解决这一问题：
1. **轻量草拟（Drafting）**：使用规模远小于主干的辅助网络，以极低的延迟连续生成 $\gamma$ 个候选 token：$[y_1, y_2, \ldots, y_\gamma]$；
2. **并行验证（Verification）**：将主干已确认前缀与这 $\gamma$ 个候选拼接，在一次主干前向中同时计算各位置的条件概率分布；
3. **无偏接受与修正（Rejection & Correction）**：按照统计规则从前向后依次判定候选是否接受。首次拒绝处从修正分布采样替代词并结束本轮，丢弃后续候选；若全部接受，还可利用末位置的计算分布多采样一个词。

单次主干前向由每个请求处理 1 个位置变为处理多个位置，用额外草拟与验证开销换取多步推进。能否加速，取决于接受长度和当前硬件负载。

```mermaid
flowchart LR
    subgraph DRAFT["轻量草拟"]
        D["草拟器连续提出候选 y₁ ~ y₅"]
    end
    subgraph VERIFY["主干并行验证"]
        M["主干单次前向因果评分"]
    end
    subgraph ACCEPT["判定与推进"]
        A["依次接受前 k 项，修正拒绝位置"]
    end
    DRAFT --> VERIFY --> ACCEPT
```

DSpark（DeepSeek Spark）是面向大模型推理定制的半自回归推测解码框架，由半自回归草拟器、置信度调度器与目标保持验证引擎组成。

## 二、DSpark 的半自回归草拟机制

### 并行表示与顺序修正

自回归草拟器每采样一个候选都要再运行一次小模型。DSpark 将这一过程拆成两部分：较重的 Transformer 一次计算所有位置的基础表示，较轻的输出模块再按顺序注入已采样词的信息。V4.1-Flash 的 1017 配置使用 3 个草拟 block、5 个预测位置，以及秩为 256 的 Markov head。[1][2][3]

```mermaid
flowchart TB
    MAIN["主干已确认历史特征"] --> MEM["各草拟 block 的历史 KV"]
    IN["前缀末词 y₀ + 4 个 noise 占位符"] --> BLOCK["3 个草拟 block<br/>并行计算五个位置"]
    MEM --> BLOCK
    BLOCK --> BASE["隐藏状态 H 与五份基础 logits"]
    BASE --> STEP["按顺序计算 Markov 修正与置信分数"]
    STEP --> SAMPLE["采样 y₁，再以 y₁ 修正下一位置"]
    SAMPLE --> OUT["候选前缀、修正后 logits、置信分数"]
```

### 历史条件与槽位输入

设已确认前缀为 $\mathcal P$，末词为 $y_0$，隐藏维度为 $d=5120$。草拟器先准备主干历史条件和本轮五个待预测槽位。[2][3]

**主干历史条件**：对主干已处理的位置 $j$，提取主干零基索引第 37、38、39 层（最后三层）入口处的四路状态，沿四路求平均后拼接、投影与归一化：

$$
f_j=\operatorname{Concat}_{\ell\in\{37,38,39\}}
\left(\frac14\sum_{i=1}^{4}X_{j,i,:}^{(\ell)}\right),\qquad
m_j=\operatorname{RMSNorm}(f_jW_{\mathrm{cond}}).
$$

其中 $X_{j,i,:}^{(\ell)}\in\mathbb R^{1\times d}$ 为主干第 $\ell$ 层第 $i$ 条流在位置 $j$ 的状态向量（$d=5120$）。拼接后的跨层特征 $f_j\in\mathbb R^{1\times 3d}$ 经投影矩阵 $W_{\mathrm{cond}}\in\mathbb R^{3d\times d}$ 压缩为单行条件向量 $m_j\in\mathbb R^{1\times d}$。

三个草拟 block 编号为 $s=0,1,2$。对已处理位置 $j$，第 $s$ 层使用独立的投影矩阵 $W_{kv}^{s}\in\mathbb R^{d\times 512}$ 处理主干条件向量 $m_j\in\mathbb R^{1\times d}$：

$$
c_j^{\mathrm{hist},s}=\operatorname{RMSNorm}(m_jW_{kv}^{s})
\in\mathbb R^{1\times512}.
$$

在最后 64 维施加对应位置的 RoPE 后，将最近 $n_{\mathrm{hist}}\le128$ 行保存在当前层的历史缓存矩阵 $K_s^{\mathrm{hist}}\in\mathbb R^{n_{\mathrm{hist}}\times512}$ 中。三个草拟 block 共享相同的主干条件输入 $m_j$，但各层的 KV 投影参数与缓存独立更新，历史特征随步追加复用。[3，`DSparkAttention`]

**草拟槽位**使用共享 embedding 编码 `[y₀, noise, noise, noise, noise]`，再将每个位置复制为四路状态：

$$
D_{0,i,r,:}=\operatorname{Embed}(z_i),\qquad
(z_1,\ldots,z_5)=(y_0,\mathrm{noise},\mathrm{noise},\mathrm{noise},\mathrm{noise}),\qquad
r=1,\ldots,4.
$$

由此得到 $D_0\in\mathbb R^{5\times4\times d}$。历史 KV 提供已确认上下文，$D_0$ 承载本轮待预测位置；实际候选词在输出分布计算后才采样产生。[3]

位置编码还需区分“输入内容”与“预测槽位”：源码将主干条件放在 `start_pos:start_pos+seqlen`，将五个草拟槽位放在紧随其后的五个位置。虽然第一个槽位输入的是 $y_0$ 的 embedding，它的槽位位置仍按这一草拟布局编码。Prefill 阶段只建立历史 KV，后续 decode 才执行草拟 block。[3]

### 草拟 block 的并行状态更新

三个草拟 block 按层依次执行，每层内部同时处理五个位置。下面沿“读入与投影、注意力聚合、写回与 MoE”的顺序计算。[2][3]

记第 $s$ 层的输入为四路张量 $D_s\in\mathbb R^{5\times4\times d}$。mHC 在五个位置独立收缩四路并归一化：

$$
U_s=\operatorname{RMSNorm}\!\left(\operatorname{mHCRead}(D_s)\right)
\in\mathbb R^{5\times d}.
$$

$\operatorname{mHCRead}$ 沿用上一篇的 Single-Pass 读入规则：首个子层使用 one-hot 初始系数，之后使用前一子层动态产生的读入系数；注意力之后的 FFN 也沿用这一错移关系。四路收缩在各位置独立进行。对五个位置的隐藏矩阵 $U_s$ 统一执行投影：

$$
Q_s^{\mathrm{lat}}=\operatorname{RMSNorm}(U_sW_{qa}^{s})
\in\mathbb R^{5\times1280},\qquad
Q_s=\operatorname{reshape}(Q_s^{\mathrm{lat}}W_{qb}^{s})
\in\mathbb R^{5\times64\times512},
$$

$$
C_s^{\mathrm{draft}}=\operatorname{RMSNorm}(U_sW_{kv}^{s})
\in\mathbb R^{5\times512}.
$$

其中 $W_{qa}^{s}\in\mathbb R^{d\times 1280}$ 与 $W_{qb}^{s}\in\mathbb R^{1280\times(64\times512)}$ 分别为 Query 的低秩压缩与恢复矩阵，每个草拟位置产生 64 个 Query 头；$W_{kv}^{s}\in\mathbb R^{d\times 512}$ 为本层草拟 KV 投影矩阵，产生一行草拟 KV 向量。Query 与草拟 KV 同样只旋转最后 64 维，其余 448 维保持不变。草拟 KV 旋转后记为 $K_s^{\mathrm{draft}}\in\mathbb R^{5\times512}$，并与历史缓存沿行拼接：

$$
K_s=\begin{bmatrix}K_s^{\mathrm{hist}}\\K_s^{\mathrm{draft}}\end{bmatrix}
\in\mathbb R^{(n_{\mathrm{hist}}+5)\times512}.
$$

对主注意力头 $r$（$r\in\{1,\ldots,64\}$），提取经 RoPE 旋转后的五行 Query 矩阵 $\widetilde Q_s^{(r)}\in\mathbb R^{5\times512}$，单次矩阵乘法完成所有草拟位置的分数匹配：

$$
S_s^{(r)}=\frac{\widetilde Q_s^{(r)}K_s^T}{\sqrt{512}}
\in\mathbb R^{5\times(n_{\mathrm{hist}}+5)}.
$$

对每行分数执行带 sink 的归一化，得到权重矩阵 $A_s^{(r)}$，再聚合 KV：

$$
A_s^{(r)}=\operatorname{Softmax}_{\mathrm{sink}}(S_s^{(r)}).
$$

$$
\widetilde O_s^{(r)}=A_s^{(r)}K_s\in\mathbb R^{5\times512}.
$$

五行 Query 分别读取历史窗口与全部五个槽位，一次完成匹配和聚合。当前槽位只有历史与占位信息，因此双向读取可以在本轮实际候选尚未采样时完成。[3]

<details markdown="1">
<summary>sink 归一化的逐元素形式</summary>

上式的 $\operatorname{Softmax}_{\mathrm{sink}}$ 将每个 Query 行的分数与一个额外 sink 分数共同归一化。设本头的可学习 sink 分数为 $b_s^{(r)}$。对 Query 行 $u$ 和 KV 列 $v$，实际 KV 权重为：

$$
A_{s,uv}^{(r)}=\frac{\exp(S_{s,uv}^{(r)})}{\exp(b_s^{(r)})+\sum_t\exp(S_{s,ut}^{(r)})}.
$$

sink 参与分母而没有对应的 value，因此实际 KV 权重的行和小于 1。

</details>

各注意力头的聚合结果先对 RoPE 部分逆旋转，再经输出投影合并为 $5\times d$ 的更新量。mHC 将更新量写回四路残差流；FFN 使用 128 选 3 的路由专家，另含 1 个共享专家，其输出再次通过 mHC 写回。四路状态的宽度与槽位数量在整个 block 中保持不变。[2][3]

每层结束后得到 $D_{s+1}\in\mathbb R^{5\times4\times d}$，作为下一层输入。三个 block 依次将初始槽位状态 $D_0$ 更新为 $D_3$；五个位置始终共同推进。

### 基础隐状态与并行词表输出

沿上述递推从 $D_0$ 得到 $D_3$ 后，末层四路状态经 mHC 收缩为隐藏矩阵 $H$，再由主干共享的词表 head 一次输出五份基础 logits：[3]

$$
\begin{aligned}
H&=\operatorname{mHCRead}(D_3)\in\mathbb R^{5\times d},\\
L^{\mathrm{base}}&=\operatorname{RMSNorm}(H)W_{\mathrm{vocab}}\in\mathbb R^{5\times V},\\
h_i&=H_{i,:},\qquad \ell_i^{\mathrm{base}}=L_{i,:}^{\mathrm{base}},\qquad i=1,\ldots,5.
\end{aligned}
$$

这里 $V$ 为词表大小，$W_{\mathrm{vocab}}\in\mathbb R^{d\times V}$ 为共享投影矩阵。每一行 $h_i$ 对应一个待预测位置：词表 head 使用 RMSNorm 后的状态计算基础得分 $\ell_i^{\mathrm{base}}$，置信头则复用归一化前的 $h_i$。二者的输入都来自同一轮并行草拟表示。

至此，五个位置已结合历史和槽位信息完成较重的表示计算，但仍未以本轮实际采出的前驱词为条件。例如，“of course”和“no problem”都是合理组合，分别按两个位置的边际分布采样，却可能拼出“of problem”。下一步用顺序修正让后一个位置跟随已经选中的模式，无需重跑 Transformer。[4，§3.1]

### Markov 修正与实际草拟分布

设 Markov 嵌入矩阵为 $E_M\in\mathbb R^{V\times d_M}$，输出投影为 $W_M\in\mathbb R^{d_M\times V}$，其中 $d_M=256$。第 $i$ 步以刚确定的前驱词查表，并修正本位置的基础 logits：[3][4]

$$
e_{i-1}=E_M[y_{i-1},:],\qquad
\ell_i=\ell_i^{\mathrm{base}}+e_{i-1}W_M.
$$

对温度 $\tau>0$，理想化的温度采样写为：

$$
q_i(v)=\frac{\exp(\ell_{i,v}/\tau)}{\sum_{u=0}^{V-1}\exp(\ell_{i,u}/\tau)},\qquad
y_i\sim q_i,\qquad v\in\{0,\ldots,V-1\}.
$$

先用 $y_0$ 修正并采样 $y_1$，再用 $y_1$ 修正并采样 $y_2$，直至 $y_5$。每步仍包含从 256 维到全词表的投影与采样，其成本随词表大小增长；省去的是重复执行草拟 Transformer 的开销。这个一阶修正近似建模相邻词的依赖，较远的本轮候选依赖则通过前驱词间接传递。[3][4]

$q_i$ 的条件包含已确认前缀、草拟位置和前驱词；因此，基础表示保持不变，Markov 修正沿实际采样路径递推。草拟器还将 $h_i$ 与 $e_{i-1}$ 交给置信头，用于估计该位置的接受率，具体训练与调度见第四、五章。[3][4]

验证时必须使用**真正产生候选的分布**：温度缩放、top-k、top-p 等若参与采样，也必须计入 $q_i$，主干目标分布 $p_i$ 同样包含它自己的采样变换。参考实现对正温度使用 `max(temperature, 1e-5)`，温度为零时走 argmax 分支。[3]

1017 的 `forward_head` 返回候选 ID、Markov 修正后的 logits 与原始置信分数，未显式返回完整概率向量。验证引擎可以保存实际 $q_i$，也可以在保留 logits 和采样配置后按相同规则恢复；仅保存候选 ID 不足以执行后文的概率修正。[3]

## 三、因果验证与目标分布无偏恢复

### 因果掩码下的并行评分

从最多 $\gamma=5$ 个草拟候选中选定长度 $\ell$ 的前缀后，将 $[y_1,\ldots,y_\ell]$ 交由主干批量验证。本章先讨论固定 $\ell\ge1$ 的情况，动态选择规则见下一章。设前缀为 $\mathcal P$（末词为 $y_0$），主干需要求得各候选位置的目标条件分布：

$$
p_i(v)=P_{\mathrm{main}}(v\mid\mathcal P,y_1,\ldots,y_{i-1}),\qquad i=1,\ldots,\ell.
$$

主干将候选拼接入序列执行前向。在通常包含对角线的因果掩码下，输入位置可以读取自身及其左侧上下文，并预测下一词。因此，验证 $y_i$ 的分布来自其前一个输入位置，各位置的 $p_i$ 能够在单次主干前向中并行求得：

| 主干输入位置 | 可见前缀上下文 | 输出分布 | 验证用途 |
| --- | --- | --- | --- |
| $y_0$ | $\mathcal P$ | $p_1$ | 检验候选 $y_1$ |
| $y_1$ | $\mathcal P,y_1$ | $p_2$ | 检验候选 $y_2$ |
| $y_2$ | $\mathcal P,y_1,y_2$ | $p_3$ | 检验候选 $y_3$ |
| $y_\ell$ | $\mathcal P,y_1,\ldots,y_\ell$ | $p_{\ell+1}$ | 全部通过时提供下一词分布 |

若前缀末位置 $y_0$ 的分布 $p_1$ 已在上一轮留存，则可直接复用，进一步降低计算量。

### 接受、拒绝与修正采样规则

推测解码的核心要求是**保持输出分布的无偏性**：即经推测解码生成的文本分布，必须严格等价于主干模型独立自回归采样的理论分布。[5]

以下先固定验证长度 $\ell$，并以同一已确认历史为条件。设 $p_i$ 为主干目标分布，$q_i$ 为实际草拟分布。对草拟器采出的候选词 $y_i$，接受概率定义为：

$$
\rho_i=\min\!\left(1,\frac{p_i(y_i)}{q_i(y_i)}\right).
$$

从左至右逐项检验：
1. 抽取独立均匀随机数 $r_i\sim U[0,1)$。若 $r_i < \rho_i$，则接受 $y_i$ 并继续检验下一位置；
2. 首次遇到 $r_i \ge \rho_i$ 时触发**拒绝截断**，丢弃 $y_i$ 及后续所有草拟候选；
3. 在被拒绝的位置，从以下**修正分布（Residual Distribution）**中重新采样正式输出：
   $$
   p_i^{\mathrm{fix}}(v)=\frac{\max(p_i(v)-q_i(v),0)}{Z_i},\qquad
   Z_i=\sum_u\max(p_i(u)-q_i(u),0).
   $$
4. 采样出替代 token 后结束本轮验证，正式将已接受的前缀及该替代 token 提交为生成结果。

若候选词全部通过验证（全部接受），主干在 $y_\ell$ 位置计算出的 logits 直接提供了条件概率 $P(v\mid\mathcal P,y_1,\ldots,y_\ell)$。系统直接从中采样第 $\ell+1$ 个正式 token。因此，一次长度为 $\ell$ 的验证最多可确认 $\ell+1$ 个 token。

### 目标分布无偏恢复的严格证明

固定任一已到达位置的历史，省略位置下标。接受分支保留两个分布的重叠质量，拒绝分支补足目标分布的缺口，两者之和恢复目标分布。[5]

对词表中任一词项 $v$：
- 该词项被草拟且被接受的联合概率为：
  $$
  P(\text{草拟出 } v \text{ 且被接受}) = q(v)\rho(v) = q(v)\min\!\left(1,\frac{p(v)}{q(v)}\right) = \min(p(v),q(v)).
  $$
- 对全词表求和，候选被接受的总概率为：
  $$
  P_{\mathrm{acc}}=\sum_u \min(p(u), q(u)).
  $$
- 发生拒绝的总概率为：
  $$
  P_{\mathrm{rej}}=1-P_{\mathrm{acc}}=1-\sum_u\min(p(u),q(u))=\sum_u p(u)-\sum_u\min(p(u),q(u))=\sum_u\max(p(u)-q(u),0)=Z.
  $$
- 当拒绝发生时，结合修正分布 $p^{\mathrm{fix}}(v)$，拒绝分支产生词项 $v$ 的联合概率为：
  $$
  P(\text{拒绝发生且修正为 } v) = P_{\mathrm{rej}} \cdot p^{\mathrm{fix}}(v) = Z \cdot \frac{\max(p(v)-q(v),0)}{Z} = \max(p(v)-q(v),0).
  $$

将接受分支与拒绝分支的概率质量直接合并：

$$
P_{\mathrm{total}}(v) = \min(p(v),q(v)) + \max(p(v)-q(v),0) = p(v).
$$

这使得当前输出在给定历史下恰好服从 $p$。逐个位置应用这一结论，再用条件概率的链式法则，就得到整段输出与主干自回归采样相同的序列分布。这里的“相同”指理论分布保持，不要求相同随机种子下逐词输出一致；浮点误差等实现因素还需单独测试。[5]

支持集边界也包含在证明中：由 $q$ 采出的候选几乎必然满足 $q(y)>0$；对 $q(v)=0$ 的词，接受分支质量为零，仍可由修正分支补足。当 $Z=0$ 时，$p=q$ 且拒绝事件概率为零，无需构造修正分布。

以二词表为例，令 $p=(0.7,0.3)$、$q=(0.5,0.5)$。接受分支分别贡献 $(0.5,0.3)$，拒绝概率为 $0.2$，修正分布为 $(1,0)$；相加后恰好得到 $(0.7,0.3)$。若拒绝后直接重抽 $p$，则输出变成 $(0.64,0.36)$，无法补准缺口。

### 分布重叠与独立采样比对

另一种直观方案是独立采样 $x\sim p$，只在 $x=y$ 时复用候选，最终输出 $x$。它也能保持目标分布，但复用率只有 $\sum_v p(v)q(v)$。即使 $p=q$，复用率仍为 $\sum_v p(v)^2$：若 20 个词等概率，匹配率仅为 $5\%$。

接受—修正机制直接利用分布重叠，平均接受率为 $\sum_v\min(p(v),q(v))$；当 $p=q$ 时可以全部接受。它将“两个独立抽样恰好相同”改成“在保持目标边际分布的前提下尽量复用草拟样本”。[5]

## 四、接受率估计、校准与验证预算

### 置信头与单步接受率

多生成一个候选与多验证一个候选有不同的成本：前者主要利用已算好的基础 logits，后者会占用主干批次容量。调度器需要估计候选带来的收益，再决定提交多长的前缀。[4，§3.2]

置信头复用隐藏状态与前驱词的 Markov 嵌入。以 $z_i$ 表示原始分数，概率预测写为：

$$
z_i=[h_i,e_{i-1}]W_{\mathrm{conf}},\qquad a_i=\sigma(z_i).
$$

这里使用 RMSNorm 之前的 $h_i$，投影矩阵维度为 $(5120+256)\times1$。1017 源码的 `DSparkConfidenceHead` 只返回线性投影后的原始分数；Sigmoid 是将其解释为概率的后续步骤，源码中也没有展示完整校准与调度流程。[3][4]

在固定草拟历史、尚未采样 $y_i$ 时，接受概率的期望由分布重叠给出：

$$
a_i^{\ast}=\mathbb E_{y_i\sim q_i}\left[\min\!\left(1,\frac{p_i(y_i)}{q_i(y_i)}\right)\right]
=\sum_v\min(p_i(v),q_i(v)).
$$

利用 $\min(a,b)=(a+b-\lvert a-b\rvert)/2$ 和概率归一性：

$$
a_i^{\ast}=1-\frac12\sum_v\lvert p_i(v)-q_i(v)\rvert
=1-\operatorname{TVD}(p_i,q_i).
$$

这给出了无需反复模拟接受事件的训练软标签。它是给定当前草拟历史的局部解析接受率；真实前缀存活概率还要对采样路径及前面的接受事件积分。置信头试图预测前面均通过时的条件接受概率，有限数据和模型容量会带来估计误差。[4，§3.2.1]

### 真实期望与前缀收益估计

记 $A_i$ 为第 $i$ 项通过验证的事件，先考虑固定提交长度 $\ell$。被接受的候选数可以写成指示变量之和，因此：

$$
N_{\mathrm{acc}}(\ell)=\sum_{j=1}^{\ell}\mathbf1\{A_1\cap\cdots\cap A_j\},\qquad
\mathbb E[N_{\mathrm{acc}}(\ell)]=\sum_{j=1}^{\ell}P(A_1\cap\cdots\cap A_j).
$$

真实联合概率可按条件概率链式法则分解，这一步无需独立性假设。实际调度使用预测值近似这些条件概率。若校准后的预测记为 $\widetilde a_i$，则定义：

$$
\widehat P_j=\prod_{i=1}^{j}\widetilde a_i,\qquad
\widehat N_{\mathrm{total}}(\ell)=1+\sum_{j=1}^{\ell}\widehat P_j.
$$

帽号强调这是收益估计。最后的 $1$ 来自首次拒绝处的修正 token，或全部接受后的额外 token；这里假定本轮尚未触发 EOS 或输出长度上限。实际终止时应相应截断产出。

例如，若校准后的单步估计为 $0.9,0.8,0.7,0.4,0.2$，前缀收益依次为 $0.9,0.72,0.504,0.2016,0.04032$。验证第五个候选只增加约 $0.04$ 个期望输出，却仍占用一个主干验证位置。

为使这些数值可用于成本比较，论文采用 **Sequential Temperature Scaling（STS）**：在独立验证集上从左到右校准，每次固定前面位置的校准结果，为当前位置搜索温度，使累计乘积的 Expected Calibration Error（ECE）尽量小。训练中的二元交叉熵提供概率学习目标，STS 再校正实际预测的累计偏差。[4，§3.2.1]

### 多请求的硬件感知预算分配

论文调度器优化的是一个批次内的总产出，而非每个请求各自选择吞吐最高的长度。设当前有 $R$ 个请求，每个请求最多草拟 $\gamma=5$ 个候选；为请求 $r$ 选择验证长度 $\ell_r\in\{0,\ldots,\gamma\}$，定义：[4，§3.2.2]

$$
B=\sum_{r=1}^{R}(1+\ell_r),\qquad
\widehat\tau=\sum_{r=1}^{R}\left(1+\sum_{j=1}^{\ell_r}\widehat P_{r,j}\right).
$$

这里 $B$ 是送入主干的 **token 批大小**，$R$ 才是请求数。每个请求保留一个基础位置，新增候选会继续占用批次容量。通过引擎初始化时测得的每秒步数曲线 $\operatorname{SPS}(B)$，估计系统吞吐：

$$
\widehat\Theta=\widehat\tau\,\operatorname{SPS}(B).
$$

这是以 token 批大小为主要成本变量的模型；实际时延还受上下文、缓存、并行布局与流水重叠影响。论文 §5.2 进一步讨论生产引擎的容量曲线与异步流水适配。

在固定 $B$ 时，延长请求 $r$ 到第 $j$ 项的边际收益为 $\widehat P_{r,j}$。由于同一请求的前缀收益单调不增，按收益从大到小分配候选天然遵守前缀依赖；并列时应优先前驱位置。请求之间可以获得不同长度，低收益请求也可以取 $\ell_r=0$。[4，Algorithm 1]

选择批次大小还必须满足采样因果约束。论文 Algorithm 1 的准入过程可以概括为：

1. 从所有请求长度为 0 开始，初始化 $B=R$、$\widehat\tau=R$。
2. 沿全局前缀收益递减的顺序，每次试增一个候选，令 $B$ 增加 1、$\widehat\tau$ 增加该项收益。
3. 若估计吞吐严格改善，则提交这次延长；否则立即停止，保留此前已提交的长度。

它在吞吐首次不再改善时早停，避免遍历所有长度后再回选全局峰值。在吞吐沿准入路径单峰的假设下，这一规则也取得该模型的全局最优；硬件曲线不平滑时，需要在因果约束内处理曲线，不能靠事后回选恢复“最优”。[4，§3.2.2、§5.2]

### 逐步准入的非预知约束

对请求 $r$ 的第 $i$ 项，令 $\mathcal F_{r,i-1}$ 包含调度器在采样该项之前可见的信息，包括草拟隐藏状态、该请求此前候选，以及其他不泄漏本项抽样的外部状态。无偏验证要求准入事件满足：

$$
\{\ell_r\ge i\}\in\mathcal F_{r,i-1}.
$$

直观上，是否提交第 $i$ 项，要以采样它之前的信息决定。它可以依赖前驱词与当前置信分数；一旦确定提交，就不能再用该项或其后继信号反向撤销。完整长度无需在整个草拟开始前一次决定，各位置可以逐步作出决策。[4，§3.2.2、附录 A]

关键风险来自 $a_{i+1}$ 对 $e_i=E_M[y_i,:]$ 的依赖。即使长度选择公式没有直接出现 $y_i$，若用全部未来置信分数做事后 argmax，仍可能间接按 $y_i$ 筛选当前候选。草拟器可以提前批量算出分数，但调度逻辑对未准入后继信息的使用仍须遵守上述边界。

<details markdown="1">
<summary>两位置反例：事后挑选长度造成的偏差</summary>

沿用论文附录 A 的例子：单请求最多验证两项，第一项接受率估计为 $0.8$，容量曲线为 $\operatorname{SPS}(1)=1$、$\operatorname{SPS}(2)=0.5$、$\operatorname{SPS}(3)=0.45$。长度为 0、1 时的估计吞吐分别为 $1$、$0.9$。

若采出的 $y_1$ 导致第二项置信度为 $0.9$，长度 2 的吞吐为 $(1+0.8+0.72)\times0.45=1.134$；若导致置信度为 0，则为 $0.81$。事后取最大值便会在前一种情况下提交 $y_1$，后一种情况下完全跳过草拟。

设第一项 $p=(0.7,0.3)$、$q=(0.5,0.5)$，两个词分别触发上述高、低置信后继。第一种词被提交且必然接受；第二种词被跳过，转为直接采样 $p$。于是第一种词的最终概率为：

$$
0.5\times1+0.5\times0.7=0.85,
$$

偏离目标值 $0.7$。逐步早停在第一项吞吐从 $1$ 降至 $0.9$ 时就结束，既不使用后继分数，也不按已采出的词反向决定是否提交它。[4，附录 A]

</details>

## 五、训练样本、损失与梯度边界

### 从目标序列构造草拟块

DSpark 原论文的独立训练阶段冻结目标模型，以及共享的 embedding 和词表 head；从每条目标序列随机选取多个 anchor，形成长度为 $\gamma$ 的训练块。主干提供历史特征与目标分布，草拟器从 anchor 和占位输入计算各位置表示，再训练顺序修正与置信预测。[4，§3.3]

理解一个训练块时，需要对齐三类对象：anchor 之前的历史条件、anchor 之后的监督 token，以及各位置对应的主干条件分布。下文以 $y_i^{\mathrm{target}}$ 表示目标序列的监督词；它的具体来源由训练数据决定，不将其泛称为“主干生成的真实词”。计算接受率标签时，$p_i$ 与 $q_i$ 必须对应同一位置和同一条件历史。

论文 §3.3 给出了随机 anchor 和损失定义，但没有在该节完整规定顺序模块的 teacher forcing 与 rollout 混合流程。1017 推理源码也不含训练循环，因此本文不据此推定训练时所有前驱词都来自模型采样，或都来自监督序列；这些样本构造细节需按具体训练实现核对。

### 三个互补的监督目标

使用训练块长度 $\gamma$ 定义位置权重，并组合三个损失：[4，§3.3]

$$
w_i=\exp\!\left(-\frac{i-1}{\gamma}\right),\qquad
\mathcal L=\alpha_{\mathrm{ce}}\mathcal L_{\mathrm{ce}}+\alpha_{\mathrm{match}}\mathcal L_{\mathrm{match}}+\alpha_{\mathrm{conf}}\mathcal L_{\mathrm{conf}}.
$$

论文的默认权重依次为 $0.1$、$0.9$、$1.0$；本文的 $\mathcal L_{\mathrm{match}}$ 对应论文记号 $\mathcal L_{\mathrm{tv}}$。

**监督 token 的交叉熵**建立基础预测能力：

$$
\mathcal L_{\mathrm{ce}}=-\sum_{i=1}^{\gamma}w_i\log q_i(y_i^{\mathrm{target}}).
$$

**分布匹配损失**利用全词表的主干监督：

$$
\mathcal L_{\mathrm{match}}=\sum_{i=1}^{\gamma}w_i\sum_v\lvert q_i(v)-p_i(v)\rvert.
$$

这里每个位置的 $L_1$ 距离等于两倍 TVD。对固定条件下的 $p_i$，减小该距离等价于增大解析接受率 $a_i^{\ast}$；它同时约束多个合理续词的概率，比仅监督一个目标词更直接地对齐接受—修正机制。

**置信软标签交叉熵**学习估计接受率：

$$
\mathcal L_{\mathrm{conf}}=-\sum_{i=1}^{\gamma}w_i\left[
 a_i^{\ast}\log a_i+(1-a_i^{\ast})\log(1-a_i)
\right],\qquad a_i^{\ast}=1-\operatorname{TVD}(p_i,q_i).
$$

这三个目标分别监督“目标词预测”“分布重叠”和“接受率估计”。位置衰减权重优先强调靠前的预测，因为只有前缀通过，后面的候选才有机会贡献产出。训练权重与第四章的置信校准承担不同作用：前者分配学习重点，后者改善推理时收益估计的数值可靠性。

### 独立训练与后训练适配

V4.1 报告将 DSpark 的训练分成两个阶段：[1，§2.4.3]

1. **预训练后的独立阶段**：冻结主干，只训练 DSpark。可训练部分包括条件投影与归一化、草拟 block、Markov head 和置信头等草拟专属参数；共享主干参数保持冻结。
2. **后训练阶段**：主干按自身后训练目标继续更新，DSpark 同时训练以适应演变中的策略。DSpark 目标产生的梯度不回传给主干。

可以用梯度约束概括这一边界。设主干参数为 $\theta$、草拟专属参数为 $\phi$：

$$
\left.\nabla_{\theta}\mathcal L_{\mathrm{DSpark}}\right|_{\text{实际回传路径}}=0,
\qquad \phi\ \text{由}\ \mathcal L_{\mathrm{DSpark}}\ \text{更新}.
$$

独立阶段还冻结 $\theta$；后训练阶段则允许 $\theta$ 接收主干自身目标的梯度。实现时应在主干特征、监督分布和共享参数等路径落实隔离；报告没有规定只能在 $W_{\mathrm{cond}}$ 输入处放置某一个 `stop_gradient`。这一设计既保留草拟训练的梯度边界，也使草拟器持续跟随当前主干。[1][4]

## 六、推理引擎的衔接边界

### 已确认前缀与缓存一致性

验证后，缓存的逻辑有效内容必须对应已确认前缀。在第 $k$ 项拒绝时，$y_k$ 本身及所有后继候选均失效；修正词虽已成为输出，它的主干状态仍须在后续前向中计算，才能作为新历史使用。

全注意力 KV、滑动窗口、压缩记忆和草拟器历史条件可能有不同的更新方式。引擎需要通过有效长度、临时分支、快照或重计算等机制维护一致性，不能假定所有缓存只要统一删除尾部即可回滚。尤其是环形覆盖和压缩更新，可能已经改写较早存储位置。1017 参考代码展示了缓存与草拟前向结构，完整拒绝回滚仍是引擎的职责。[3]

### 多位置分布与采样状态

验证需要取得各候选对应位置的主干分布，且准确处理“输入位置预测下一词”的偏移。草拟侧则要保留足以恢复实际提议分布的信息，包括 logits、温度及截断采样配置；主干和草拟器可以使用不同采样设置，接受比与修正分布必须分别使用各自变换后的真实分布。

工程上可将分布变换、接受判断与残差采样尽量放在设备侧，减少全词表数据在 CPU 与 GPU 之间搬运。张量并行的词表分片、随机数状态和 EOS 截断也需与验证规则一致。[3][4][5]

### 延迟模型与退化边界

对单请求、近似固定的轮次成本，设草拟耗时为 $t_d$、验证耗时为 $t_v$、平均确认数量为 $N$，则摊销延迟可估为：

$$
t_{\mathrm{token}}\approx\frac{t_d+t_v}{N}.
$$

在这一简化模型下，只有该值小于普通自回归单步延迟，推测才带来收益。多请求服务还需计入调度、排队、缓存管理与算子重叠，因此应以端到端测量检验收益。

低接受率或高负载时，调度器可以缩短验证前缀，甚至为某请求选择 $\ell_r=0$。若此时草拟已经执行，$t_d$ 仍然发生；要真正退化为普通自回归的成本路径，还需在适当粒度上跳过草拟，而不仅是取消候选验证。[4]

## 七、总结：并行草拟与因果确认

DSpark 把生成的一轮计算拆成三个相互衔接的部分：

1. **半自回归草拟**：Transformer 并行计算多位置基础表示，Markov head 按前驱词顺序修正分布，以较小串行模块缓解候选之间的组合冲突。
2. **置信驱动的预算分配**：用分布重叠监督接受率预测，经校准后估计前缀收益，再结合引擎容量曲线为不同请求分配验证长度。
3. **目标保持的验证**：主干因果评分提供各位置的目标分布，接受分支保留重叠质量，拒绝分支补足缺口；动态准入遵守非预知约束，使输出继续服从主干目标分布。

这套设计将“主干每次确认一个词”扩展为“轻量提出一段、主干批量确认前缀”。实际收益由草拟质量、验证成本和系统负载共同决定；网络结构、概率正确性与引擎调度需要一起设计和验证。[1][4][5]

## 参考资料与版本边界

查阅日期：2026-11-12。1017 revision 为 `1bae0e1088993b9b82de08f59de5be5a34e42170`；报告 revision 与校验和见[主干篇]({% link _drafts/deepseek_v41_flash.md %})文末。文中的源码尺寸以 1017 配置为准，调度与训练算法以 DSpark 论文 v1 为准。

- [1] DeepSeek-AI，*DeepSeek-V4.1 Technical Report*，官方 `DeepSeek-V4.1-Flash` 仓库中的 `DeepSeek_V41_Tech_Report.pdf`，§2.4.3。半自回归草拟器、阶段训练关系与部署说明。
- [2] 1017 官方仓库，`inference/config.json` 与根目录 `config.json`。草拟 block 数量、Markov head 维度与专家配置。
- [3] 1017 官方仓库，`inference/model.py`、`inference/kernel.py` 与 `inference/generate.py`。草拟前向、sink 注意力、Markov 修正、原始置信分数与生成循环的实现边界。
- [4] Cheng 等，*DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*（2026），arXiv:2607.05147v1，§3.1—§3.3、§5.2、附录 A。半自回归结构、置信校准、训练损失、硬件感知调度与非预知条件。
- [5] Leviathan、Kalman、Matias，*Fast Inference from Transformers via Speculative Decoding*（ICML 2023），PMLR 202。接受—修正采样与目标分布保持的概率原理。
