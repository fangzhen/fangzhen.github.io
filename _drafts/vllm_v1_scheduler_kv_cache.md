---
layout: post
title: "vLLM V1 架构与实现：调度与 KV Cache 管理（以 DeepSeek-V4.1 Flash 为例）"
tags: llm vllm architecture distributed-systems deepseek memory-management
date: 2026-10-30
update: 2026-11-17
featured: false
---

* TOC
{:toc}

<!-- vllm repo: ~/develop/upstream/vllm
huggingface repo for deepseek v4.1 flash: ~/develop/upstream/DeepSeek-V4.1-Flash-1017
-->

## 调度与缓存管理概览

本文承接[请求生命周期]({% link _drafts/vllm_v1_request_lifecycle.md %})中的调度与显存分配，并展开[启动流程]({% link _drafts/vllm_v1_startup.md %})中的缓存准备。我们只追问一个问题：**DeepSeek-V4.1-Flash-1017 的一个请求向前计算时，调度器怎样知道该给它哪些缓存空间？**

本篇沿用总览中的职责划分：Scheduler 管计算进度与资源使用，模型实现决定具体留下什么状态。下面的规格、分组、块表和引用管理属于框架机制；压缩比例、source/consumer 关系和四组成员则由 Flash 适配与本文运行条件确定。

先把一次生成想成“向前走一步，留下供后续使用的记录”。调度器决定本步处理多少个 Token；模型各层留下的记录却不一样：有的只保留最近窗口，有的将历史压缩后长期保留，有的只是压缩过程的工作状态。因此，**同一段 Token 进度，不对应同一种缓存增长方式**。

理解全文只需要沿着这条链走：

```mermaid
flowchart LR
    Model["模型需要保留什么"] --> Spec["KVCacheSpec<br/>记录格式与保留规则"]
    Spec --> Group["缓存组<br/>共同维护块表"]
    Group --> Pool["启动时准备存储与块池"]
    Pool --> Runtime["运行时按 Token 进度<br/>借块、复用与回收"]
```

### 阅读边界与贯穿示例

本文用模型实例解释框架机制，阅读时区分三个层次：

- **vLLM V1 的通用机制**：用 `KVCacheSpec` 声明缓存需求，规划缓存组与存储，通过请求块表和 `BlockPool` 分配、复用及回收物理块。具体采用哪些规格和 Manager，由模型需求与运行配置决定。
- **DeepSeek-V4.1-Flash 的适配实例**：下文的主 latent、索引 K、压缩器工作状态及 `.attn.xxx` 模块路径，来自该模型适配中的缓存结构与命名。其他模型按自己的结构声明缓存。SWA、MLA 等技术本身也可用于其他模型。
- **本文运行条件下的规划结果**：`G0`–`G3` 是本文为四个输出组使用的简称，`G2` 在本例中装入主 latent 与索引 K。组数、成员、组号及页面字节数随模型、后端和配置变化。

源码基线为本地 vLLM 提交 `0c81a0371f586cc50a0daad6d216fbac21cf1a2d`（2026-10-29），下文源码路径均相对于该仓库。模型配置取自本地 Hugging Face 仓库提交 `1bae0e1088993b9b82de08f59de5be5a34e42170` 的 `config.json`；`DeepseekV41Config` 会将其中的 `text_config` 字段展开到 `hf_config`。

模型配置确定状态需求，运行参数与后端共同确定显存布局和容量。为了让数字可以连起来，本文固定一个规划场景：仅使用 40 层主干、不启用投机，PP/PCP/DCP 均为 1，启用 hybrid 管理；主缓存逻辑块覆盖 256 个原始 Token，SWA 逻辑块覆盖 32 个 Token、窗口为 128。记录格式选用 **SM100 上的 NVIDIA FlashMLA MXFP8 packed 路径**，主缓存解析后的 dtype 为 `fp8_ds_mla`，索引 K 使用 FP8；布局为 `BLHNC`，使用 V2 ModelRunner，开启前缀缓存与 SWA bounded replay。

后面的规格、分组与布局数字，是构造规格后在 CPU 上调用该提交的规划函数复算的结果，**不是 GPU 启动实测**。其他后端、硬件、dtype 或投机配置必须重新规划。阅读主线时，先记住“主缓存逻辑块 256、SWA 逻辑块 32、窗口 128”即可；具体页面字节数和地址表放在折叠节中供按需复算。

## 一、Token、state、page 与 block

### 1. Token 进度与缓存记录

**Token** 是输入或生成序列中的一个位置。本文的“原始 Token”指压缩前的序列位置。Scheduler 用这个坐标描述请求计算到了哪里，例如 `[0, 64)` 表示处理位置 0–63。

**state（缓存状态条目）**则是缓存中与一个位置或一个压缩位置对应的那条记录。后续 Token 做注意力计算时仍要读取前面位置的信息；保存这些记录，就不必每生成一个 Token 都重新计算全部历史。具体保存的内容取决于模型：

- 普通 Attention 为一个 Token 保存各 KV 头的 K、V 向量。
- MLA（Multi-head Latent Attention，多头潜在注意力）用紧凑的潜在表示保存历史 K/V 信息；下文将这种历史表示向量称为 latent。本文的 DeepSeek-V4.1 示例缓存单份主 latent 记录，其具体格式由模型适配与后端确定。
- Flash 的 ratio-2 主缓存把两个原始 Token 压成一条 latent 记录；相应索引 K 也按压缩位置保存记录。

所以，`tokens_per_state=2` 的意思是：**每条缓存记录代表两个原始 Token**。对于本例中完整、对齐的一段历史：

```text
原始 Token 位置：  0   1   2   3   ...   254  255
                   |___|   |___|          |____|
ratio-2 记录：       s0      s1    ...     s127
```

这些记录由模型的 Compressor 计算。ratio-1 则是一条记录对应一个原始 Token。

### 2. 层缓存、逻辑块与页面

模型的一层在处理 Token 时，会产生需要留给后续计算使用的数据。**本文把某一层中、由一个缓存模块保存的一类数据称为“层缓存”**。以 DeepSeek-V4.1 的第 2 层为例，它包含几份用途不同的层缓存；下面的路径采用该模型适配中的命名：

- `.attn.swa_cache` 保存近期 Token 的局部注意力记录。
- `.attn` 保存压缩后的长历史 latent 记录。
- `.attn.indexer.k_cache` 保存用于历史位置筛选的索引 K 记录。
- `.attn.compressor.state_cache` 保存继续进行压缩计算所需的工作记录。

每份层缓存都有自己的记录格式和保留规则，由对应模块声明 `KVCacheSpec`。下面说“第 2 层主 latent 缓存”，指的就是上述 `.attn` 所持有的那类数据。

先只看请求 A 的第 2 层主 latent 缓存。它的 `block_size=256`，因此每 256 个原始 Token 划成一个**逻辑块（logical block）**：

```text
逻辑块 0：Token [0,256)
逻辑块 1：Token [256,512)
逻辑块 2：Token [512,768)
```

逻辑块是序列区间的编号。为保存其中的数据，这份层缓存需要一段实际存储，称为一**页（page）**。第 2 层使用 ratio-2，所以一个逻辑块的 256 个 Token 对应 128 条 latent 记录，一页就容纳这 128 条记录。

在本文的 packed 格式下，每条记录占 528 B，因此：

```text
第 2 层主 latent 的一个逻辑块：256 个原始 Token
该逻辑块对应的一页：128 条记录 × 528 B = 67,584 B
```

对于**指定的一份层缓存**，一个仍需保留数据的逻辑块对应一页。换到第 20 层 ratio-1 主缓存，同样的 256 Token 区间对应 256 条记录，一页为 135,168 B。逻辑块的 Token 跨度相同，页面大小可以不同。

这里的 `head_size=512` 是 latent 的向量维度，`state_content_bytes=528` 是包含量化 scales 的实际记录字节数。`page_size_bytes` 给出一页最终占用的字节数，并计入规格要求的对齐或填充。

### 3. 缓存组、物理块与块表

**哪些层缓存可以组成一个缓存组（group）？核心条件是：对请求的各个进度，它们能够按一致的逻辑块边界分配空间，并按兼容的规则保留或回收数据。** 这样，它们才可以使用同一张块表；具体规格检查与布局限制在第二章展开。

以本文的 Flash 规划结果为例，四份主 latent 和四份索引 K 都按 256 个原始 Token 划分逻辑块，并持续保留长历史。它们在 256、512 等相同边界增加块，也能共同保留这些块，因此本文将装入这八份层缓存的组称为 G2。组内各成员的记录宽度、压缩比例与页面大小可以分别保留。

分组后，请求 A 在 G2 中的逻辑块 0，在这八份层缓存中**各对应一页，共八页**。

这些页面一起放进一个**物理块（physical block）**。物理块是启动时预留的一段设备存储，以整数 `block_id` 编号；`BlockPool` 管理哪些物理块可用，以及哪些请求正在引用它们。下文统一称“物理块”。

每个请求在每组中有一张**块表（block table）**。表的下标是逻辑块号，表内的值是物理块号。例如：

```text
请求 A 的 G2 块表：[5, 9]

逻辑块 0：Token [0,256)   -> 物理块 5
逻辑块 1：Token [256,512) -> 物理块 9
```

展开第一个映射：

```text
请求 A、G2、逻辑块 0：Token [0,256)
                    │ 块表第 0 项 = 5
                    ▼
物理块 5：容纳 G2 的八页数据
    ├── 第 2 层主 latent 页：128 条记录
    ├── 第 8 层主 latent 页：128 条记录
    ├── 第 14 层主 latent 页：128 条记录
    ├── 第 20 层主 latent 页：256 条记录
    └── 四个 source 各自的索引 K 页：共四页
```

**逻辑块与物理块是否一对一？** 对一张请求块表中的有效条目，一个逻辑块映射到一个物理块。还需考虑两种情况：

- **前缀共享**：请求 A 和请求 B 的相同前缀可以引用同一个物理块，因此多个请求的逻辑块可以映射到同一物理块。
- **滑窗回收**：已离开保留范围的逻辑块，其块表条目改为 `null_block` 占位，原物理块归还池中。逻辑块号继续保留，用来维持 Token 位置索引。

本例各组共享一个物理块池。物理块 5 由 G2 使用期间，其中的空间按 G2 的八页布局解释；归还后可以交给其他组，再按新组的页面布局使用。

### 4. 缓存寻址

**组号由缓存模块的归属决定，Token 序号决定组内的位置。** 启动分组后，第 2 层主 latent 属于 G2，第 2 层 SWA 属于 G0。同一个 Token 在执行过程中会涉及多组缓存。

以请求 A 的原始 Token 位置 `t=300` 为例，读取它对应的第 2 层主 latent 历史记录时，寻址顺序为：

```text
① 缓存模块：第 2 层主 latent -> 启动时已确定属于 G2
② G2 的块大小 B=256         -> 逻辑块号 = 300 // 256 = 1
③ A 的 G2 块表为 [5,9]      -> 物理块号 = 块表[1] = 9
④ 逻辑块内 Token 偏移       -> 300 % 256 = 44
⑤ 第 2 层 tokens_per_state=2 -> 页内记录号 = 44 // 2 = 22
⑥ 在物理块 9 内，定位第 2 层主 latent 的页面，读取第 22 条记录
```

这里使用从 0 开始的编号。对于 ratio-2，Token 300 与 301 对应同一条压缩记录；该记录由 Compressor 在相应压缩组就绪后产生。上面的计算描述历史记录的位置关系。

若访问第 20 层主 latent，仍查 A 的 G2 块表，得到物理块 9，但选择第 20 层的页面，并使用 ratio-1 的页内记录号 44。

若访问第 2 层 SWA，则查 **G0 的块表**，其块大小为 32：逻辑块号为 `300 // 32 = 9`，页内记录号为 `300 % 32 = 12`。物理块号取决于 G0 块表第 9 项；滑窗保留范围决定这条历史记录当前是否仍然存在。

因此，完整寻址需要三个输入：**请求标识、缓存模块、Token 位置**。缓存模块确定组和层页面，请求标识确定该组的哪张块表，Token 位置确定表项和页内记录位置。

> 压缩器的环形工作状态按另一条规则访问：每请求在该组持有一个物理块，块内有 8 行可复用的工作记录，执行代码按位置循环使用这些行。这里的 `block_size=8` 表示工作行数。

## 二、缓存分组、共享块池与管理器构建

模型加载与模块注册完成后，Worker 向 EngineCore 汇报全部有状态层的 `KVCacheSpec`（完整跨进程收集、张量绑定与跨层零重复共享机制见[启动与模型抽象篇第三章]({% link _drafts/vllm_v1_startup.md %}#三状态层抽象与引擎就绪从模块树到-kvcacheconfig张量绑定与图捕获)）。本章承接这批规格，展开规划与初始化的核心决策：**如何分组共用块表、如何确定统一物理块大小与容量预算，以及如何在 Scheduler 侧实例化对应的管理器与共享块池。**

### 1. 从 51 份规格到管理规则

在本文固定场景下，Flash 40 层主干共向规划器申报 **51 份 `KVCacheSpec`**，对应三类用途（各层如何构造、36 个消费者层如何直接读取 4 个源层的长历史与 Indexer K 见[启动与模型抽象篇第二、三章]({% link _drafts/vllm_v1_startup.md %}#二执行层抽象从-vllmconfig-到-nnmodule-模块树与权重加载)）：

```text
40 份 SWA（每层独立，窗口 128）    -> SlidingWindowMLASpec
 4 份主 latent（源层 2/8/14/20）   -> MLAAttentionSpec
 4 份索引 K（源层 2/8/14/20）      -> MLAAttentionSpec
 3 份压缩器环形工作状态（2/8/14）  -> CircularBufferSpec
```

**`KVCacheSpec` 描述缓存的记录格式与保留规则**，从两个维度决定后续的分组与管理行为：

- **记录格式**：一个逻辑块覆盖多少原始 Token（`block_size`）、每条记录代表几个原始 Token（`tokens_per_state`）、记录字节宽（`state_content_bytes`）与页对齐要求（`alignment`）。
- **保留规则**：历史持续保留（全注意力）、随滑动窗口回收旧块（SWA），或每请求单块循环覆盖工作行（环形缓冲）。

以第 2 层主 latent 的代表性声明为例（省略量化枚举与版本字段）：

```python
source2_spec = MLAAttentionSpec(
    block_size=256,
    num_kv_heads=1,
    head_size=512,
    dtype=torch.uint8,
    tokens_per_state=2,
    state_content_bytes=528,
    alignment=512,
)
```

这段声明告诉规划器：每 256 个原始 Token 对应一页，页内容纳 128 条、每条 528 B 的单份 latent 记录，并满足 512 B 对齐。索引 K 同样采用 `MLAAttentionSpec`，表示单份记录、无需另存 V 的缓存形态；主 latent 与索引 K 各自保有独立的记录宽度，缓存头数均为 1。

<details markdown="1">
<summary>需要复算时再看：各类页面的具体大小</summary>

以下均为本例的单头槽存储。主 latent 的 528 B 包含 512 B 数据与 16 B scales；FP8 索引记录含 128 B 数据与 4 B scale。

| 层缓存 | 每块的内容 | 页面大小 |
| --- | --- | --- |
| 每层 SWA | 32 条 × 528 B | 16,896 B |
| 2/8/14 层主 latent | 128 条 × 528 B | 67,584 B |
| 20 层主 latent | 256 条 × 528 B | 135,168 B |
| 2/8/14 层索引 K | 128 条 × 132 B | 16,896 B |
| 20 层索引 K | 256 条 × 132 B | 33,792 B |
| 2/8/14 层环形工作状态 | 8 行 × 1024 个 FP32 元素 | 32,768 B |

环形行的 1024 来自 `2 × head_dim`，分别保存 KV 与 score。其行数为 `max(8, next_power_of_two(num_speculative_tokens + 2))`，本例为 8。

层名可简写为 `model.layers.{i}.attn`：SWA 后缀是 `.swa_cache`，索引 K 是 `.indexer.k_cache`，环形状态是 `.compressor.state_cache`。实际包装器可能增加前缀。

</details>

### 2. 缓存分组与兼容判定

现在已有 51 份规格。分组先判断哪些缓存的块管理规则兼容，再由布局规划决定每组装入多少成员。对于本文采用的 packed 路径，`UniformTypeKVCacheSpecs.is_uniform_type()` 的主要检查是：

1. **逻辑块大小一致。** `block_size` 相同，才能让块表的同一项表示相同的 Token 区间。本文长历史组均为 256，SWA 均为 32。
2. **分片方式一致。** `dcp_sharded` 相同，保证各 Worker 对组内缓存按一致的方式划分 Token 位置。
3. **缓存管理类型及其关键参数兼容。** 全历史缓存持续保留旧块，滑窗缓存随窗口回收旧块，环形缓存循环使用工作空间，各自按对应的规格规则分组。本文的 `SlidingWindowMLASpec` 还要求 `sliding_window` 和 `bounded_replay` 相同。

这些条件保证组内成员可以用同一套规则决定块表怎样增长、哪些条目仍需保留。之后，packed 规划器还会根据页面大小与布局约束，将兼容成员分配到具体组中。**兼容决定“能否一起管理”，布局决定“最终怎样成组”。**

以 G2 为例，三个 ratio-2 source 和一个 ratio-1 source 的主 latent、索引 K，都以 256 个原始 Token 为一个逻辑块，按完整历史长度保留，且采用相同的分片方式，因此通过兼容性检查。它们的记录数量与宽度分别由各自规格描述，`UniformTypeKVCacheSpecs` 将这些规格一并保存。本例的 packed 布局允许八份缓存留在同一组。

EngineCore 通过 `get_global_kv_cache_groups()` 汇合各 Worker 的规格，由平台选定的 `KVCacheConfigBuilder` 执行分组。在本文按层递增构造 Flash 规格的 packed 规划结果中，得到下列四组。**表中缓存成员是 Flash 实例，Manager 类是 vLLM 的可复用管理实现；G0–G3 是这些组在本文中的简称。**

| 组 | 一起管理什么 | 运行时管理器 | 请求增长时的主要行为 |
| --- | --- | --- | --- |
| G0 | 20 个偶数层的 SWA | `SlidingWindowManager` | 随窗口前移，回收安全范围外的整块 |
| G1 | 20 个奇数层的 SWA | `SlidingWindowManager` | 同上 |
| G2 | 4 份主 latent 与 4 份索引 K | `FullAttentionManager` | 按 256 Token 边界持续扩展 |
| G3 | 3 份压缩器工作状态 | `CircularBufferManager` | 每请求一块，块内循环覆盖 |

四个组分别维护块表与管理规则，共同向一个物理块池借块。G2 使用 `FullAttentionManager`，按完整历史长度维护容量；模型仍按自己的稀疏注意力算法选择读取的历史记录。

SWA 分成两组，是本次 packed 规划为了控制每组页面总宽度作出的布局选择。实际组号与成员划分以输出的 `layer_names` 为准。理解运行期只需记住：两个滑窗组、一个长历史组、一个工作状态组。

### 3. 统一物理块池、容量规划与管理器实例化

分组之后，规划器还要确定一个物理块占用多少显存。这里沿用接口中的“设备存储”概念；**在本文 GPU 执行路径中，设备存储就是 GPU 显存**。

#### 统一物理块大小的收益与代价

**在本文源码版本的默认设备缓存路径中，各组从同一个 `BlockPool` 借还空闲物理块；本文的 packed 布局决定这些块内的页面怎样排列。** 两者分别回答“块号怎样分配”和“页面怎样存放”。规格统一的全注意力模型通常只有一个组，各层的页面随该组一起分配；混合模型有多个组时，才体现出跨组借还同一池中空闲块的作用。默认规划路径还支持其他张量布局，布局由模型规格和 Attention 后端支持情况自动选定，共享块池并非 packed 独有。

本文 packed 示例中，启动时 Worker 为各组建立指向同一底层缓冲区的张量视图；同一个块号在不同组视图中对应的字节范围有重叠。运行时，Scheduler 将块号借给某组后，该组才能使用这部分空间；归还后，其他组可以再次借用。因此，同一物理块需要容纳任一组的一整套页面，其字节容量取各组页面总大小的最大值，再满足对齐要求。

G0/G1 各组页面合计 337,920 B，G2 合计 422,400 B，G3 合计 98,304 B。因此本例满足对齐后的物理块大小为 **422,400 B，即 412.5 KiB**。如果仅为演示设最终 `num_blocks=1024`，底层分配就是 412.5 MiB。实际部署容量由下述预算规划确定。

这个策略确实有内部空余：一个物理块借给 G0 时，84,480 B 未承载该组页面；借给 G3 时，空余为 324,096 B。这部分空间仍属于已借出的物理块，无法同时借给其他组。这里直接决定空余的是**各组每逻辑块对应页面的总字节数**，还包括布局对齐要求；Token 数表示的逻辑块大小只是影响因素之一。

统一大小换来的是：各组可从同一池中按需借还块，无需提前给 SWA、长历史和环形状态分别划死容量。规划器通过组合成员、拆分组来组织布局，但统一物理块的方案仍可能留下空余。本例 G3 的空间利用率就明显较低。

#### KV 显存预算

常规 GPU 部署中，一个 GPU Worker 绑定一张 GPU，负责这张卡上的模型计算与本地缓存。模型通过张量并行（TP）或流水线并行（PP）跨多卡执行时，多个 Worker 共同完成一次推理。本文示例使用单个 Worker；下面的预算流程也适用于同一执行实例内的多 Worker。

EngineCore 调用各 Worker 的 `determine_available_memory()` 获取本地 KV 预算。默认路径先按 `gpu_memory_utilization` 确定该实例在本卡上的总显存预算，再用启动时的试运行测量非 KV 开销，可概括为：

```text
本卡实例显存预算 ≈ GPU 总显存 × gpu_memory_utilization
可用 KV 字节数 ≈ 本卡实例显存预算 − 非 KV 开销 − 启用的 CUDA Graph 估算预留
```

非 KV 开销包括模型权重、峰值激活以及运行库、算子工作空间等开销；CUDA Graph 估算是否扣除取决于该源码版本的配置路径。因此，`gpu_memory_utilization=0.9` 表示给实例设定约 90% 的总显存预算，其中还要容纳模型和执行开销。若显式设置 `kv_cache_memory_bytes`，则以指定值控制 KV 预算，替代默认的比例推算路径；仍需确保本卡有足够空间。

#### 多 Worker 容量协调

每个 Worker 用自己的预算和本地布局计算容量，再统一可用的块号范围。以下概括普通设备缓存路径，省略手动块数覆盖等特殊配置：

```text
每个 Worker 的可容纳块数 = 可用 KV 字节数 // 本地每物理块字节数
共同 num_blocks = 各相关 Worker 可容纳块数的最小值
```

例如两个 Worker 分别能容纳 1200、1000 块，最终两边都按 1000 块重新规划缓冲区，Scheduler 的 `BlockPool` 也采用这一容量。这样，Scheduler 分配的块号都能在两边的本地缓存中找到对应空间。保留的 `null_block` 也计入这 1000 块。

运行时，Scheduler 为请求决定各组的块号，并通过调度输出把块表或新增块号送给参与执行的 Worker。例如给请求 A 的某组分配块号 9，各 Worker 就使用自己 GPU 上的第 9 块，写入本地负责的缓存数据。TP 下可能是对应的分片或副本，PP 下则是本阶段所负责模型层的缓存，具体内容由并行方式与模型适配决定。同一个块号是跨 Worker 的地址约定，各 GPU 的显存各自独立；TP 的集合通信、PP 的阶段间数据传递另行完成模型计算所需的协作。

因此，取最小值会让容量更大的 Worker 留下一部分可用于 KV 的预算，但保证了统一分配的块号在所有相关 Worker 上有效。这里的范围是同一 Scheduler 所协调的模型执行实例；数据并行副本通常各有自己的 Scheduler 和缓存池，分别规划容量。

`BlockPool` 管理的是已规划 KV 空间中的块号、引用和可用性。权重、激活、CUDA Graph 和算子 Workspace 影响预算，由各自的执行与内存分配机制管理。

最终 `KVCacheConfig` 把容量、组和张量布局送往两个方向：

```mermaid
flowchart TD
    C["KVCacheConfig"] --> W["Worker：分配底层缓冲区<br/>按偏移和步长绑定各层视图"]
    C --> S["Scheduler：创建 KVCacheManager"]
    S --> H["HybridKVCacheCoordinator"]
    H --> B["共享 BlockPool"]
    H --> M["G0/G1：SlidingWindowManager<br/>G2：FullAttentionManager<br/>G3：CircularBufferManager"]
    M -->|"借还物理块号"| B
    B -.->|"共同 block_id 约定"| W
```

Worker 保留各层真实规格，用 `KVCacheTensor` 中的偏移与步长把底层缓冲区解释为各层页面。Scheduler 视图则由 `generate_scheduler_kv_cache_config()` 生成，将 `UniformTypeKVCacheSpecs` 换为代表层规格，保留管理所需的信息。**Worker 需要知道“这一页长什么样”，Scheduler 需要知道“这一组何时要多一块”。**

普通启动路径完成设备缓存初始化与 warm-up 后建立 Scheduler。本文条件下，一个 `KVCacheManager` 下接一个 `HybridKVCacheCoordinator`、一个共享 `BlockPool` 和四个组管理器。刚启动时，各组 `req_to_blocks` 为空。示例容量 1024 含一个保留的 `null_block`，其余 1023 个物理块可借用。

**Manager 怎样选，每组是否有自己的实例？** 这是 vLLM 的框架机制，在启动时完成：

1. Coordinator 遍历 `kv_cache_groups`，为每组调用 `get_manager_for_kv_cache_spec()`，传入组规格、组号、`role` 和共享的 `BlockPool` 等参数。
2. 工厂通过 `KVCacheSpecRegistry.get_manager_class()` 选择类：优先使用该组 `role` 已注册的专用 Manager；其余按规格的 Python 类及其继承关系查找注册项。
3. 工厂为该组创建一个新的 Manager 实例，保存在 `coordinator.single_type_managers[group_id]`，供后续调度使用。

本文 Flash 示例没有触发 role 专用选择，注册映射与实例关系如下：

```text
组    Scheduler 看到的规格       注册的 Manager 类         创建的实例
G0    SlidingWindowMLASpec       SlidingWindowManager      manager_g0
G1    SlidingWindowMLASpec       SlidingWindowManager      manager_g1
G2    MLAAttentionSpec          FullAttentionManager      manager_g2
G3    CircularBufferSpec        CircularBufferManager     manager_g3
```

**每个组各有一个 Manager 实例，每个实例管理该组内所有请求的块表。** 例如请求 A 在 G0、G1 的块表，分别保存在 `manager_g0.req_to_blocks["A"]` 和 `manager_g1.req_to_blocks["A"]` 中。这两个实例采用同一套滑窗算法，各自保存管理状态，借还物理块时则访问同一个 `BlockPool`。

<details markdown="1">
<summary>需要追地址时再看：同一块号怎样定位不同层页面</summary>

本例 G2 形成四个 `KVCacheTensor` 描述，所有描述的 `block_stride` 都是 422,400 B：

| 页面集合 | `offset` | `layer_stride` |
| --- | --- | --- |
| 2/8/14 层主 latent | 0 | 67,584 |
| 2/8/14 层索引 K | 202,752 | 16,896 |
| 20 层主 latent | 253,440 | 135,168 |
| 20 层索引 K | 388,608 | 33,792 |

某层页首位置由 `offset + layer_index * layer_stride + block_id * block_stride` 给出，这里的 `layer_index` 是该描述内部的成员序号。例如第 8 层主 latent 是第一行的第二个成员，块号 7 的页首为 `7 * 422400 + 67584 = 3024384`。

G0/G1 各一个描述，`offset=0`、`layer_stride=16896`；G3 一个描述，`offset=0`、`layer_stride=32768`。总共七个描述共享同一底层分配，统计容量时按这一份底层分配计数。不同组的页面在同一物理块内存在字节重叠，这正是它们不能同时持有同一块号的原因。

</details>

到这里还没有任何请求，但设备空间已经准备好了。运行时的“分配块”是**借出预分配物理块的使用权并更新块表**。

## 三、调度预算与缓存分配

### 1. 请求选择与 Token 预算

一次 `Scheduler.schedule()` 生成一份执行计划，称为一个**调度步（step）**。计划中的请求及各自要计算的 Token 片段组成一个**批次（batch）**。Prefill 是处理 Prompt、建立缓存的阶段；Decode 是利用已有缓存继续生成输出的阶段。同一批次可以同时包含某些请求的 Prefill 片段和另一些请求的 Decode 工作。

调度器先尝试推进 **RUNNING（已进入执行中的请求）**，再在条件允许时用剩余资源准入 **WAITING（等待开始或恢复执行的请求）**。每个候选请求都经过同一个关口：**先算本步推进量，再确认对应缓存放得下，成功后才加入批次并扣减预算。**

```text
初始化本步预算
依次尝试 RUNNING，再按条件尝试 WAITING：
    检查请求本步是否可执行
    根据剩余工作与预算，确定本步计算多少 Token
    调用 allocate_slots() 检查并分配缓存
    成功：加入批次，扣减预算
    失败：按所在队列停止准入，或尝试抢占后重试
汇总请求、推进量和块映射，生成执行计划
```

#### 执行预算与缓存容量

每次调度都会重新建立两类执行预算：

| 预算 | 初始容量 | 限制什么 |
| --- | --- | --- |
| `token_budget` | `max_num_scheduled_tokens` | 本步实际调度的 Token 工作量；未单独配置时通常沿用 `max_num_batched_tokens` |
| `input_budget` | `max_num_batched_tokens` | ModelRunner（Worker 中组织模型执行的组件）输入缓冲区能够容纳的 Token 数，还要计入草稿生成额外需要的位置 |

投机解码会先提出草稿 Token，再由主模型验证。部分投机方法需要为每个入选请求额外预留输入位置，其数量记为 `draft_slots`；普通无投机执行时为 0。因此，给请求安排 `num_new_tokens` 个 Token，需要同时满足：

```text
num_new_tokens <= token_budget
num_new_tokens + draft_slots <= input_budget
```

**执行预算限制本步放入多少工作，KV 容量限制这些请求的状态能否继续驻留。** 前者每步重置，后者跨步持续：本步只算一个 Token，也可能恰好跨块而需要新块；本步算几十个 Token，也可能全落在已有页里。

#### RUNNING 请求的进度推进

扫描到一个 RUNNING 请求时，先检查它本步能否执行。例如，前一个流水线步骤尚未满足执行间隔、所需多模态特征尚未就绪，或本步限制 Prefill 时，可以暂时跳过。通过检查后，再计算还差多少 Token：

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

这三个字段分别表示：

- `num_tokens_with_spec`：请求已有的 Prompt、输出以及待验证草稿构成的目标长度。
- `num_output_placeholders`：已安排生成、但真实输出尚未结算的 Token 数。异步执行时，CPU 用这些占位提前估算后续长度。
- `num_computed_tokens`：已安排计算到的边界。调度后会提前增长，因此其中可能有 GPU 尚未完成的工作。

这条公式表达的是“目标长度减去已推进边界”。普通 Decode 通常差一个 Token；Prefill 的缺口是剩余 Prompt；投机验证还包含待验证的草稿。得到缺口后，再按本步剩余预算、模型长度上限，以及限制单请求长 Prefill 工作量的阈值截断。长 Prompt 可以分成多个 **Chunk（本步处理的一段 Prompt）**，逐步完成。

接着调用 `allocate_slots()`。缓存分配成功，才将请求加入本步批次并扣账：

```python
token_budget -= num_new_tokens
input_budget -= num_new_tokens + draft_slots
```

后面的请求使用扣减后的余额。分配失败时，RUNNING 路径会尝试暂停其他请求以回收缓存，再重试；这称为**抢占**，后文解释其恢复过程。

#### WAITING 请求的前缀复用与准入

RUNNING 扫描结束后，若本步没有发生抢占且允许继续准入，调度器用剩余预算尝试等待请求。通常先处理仍持有缓存的等待请求，再处理新请求或被抢占后恢复的请求；队列按先到先服务或配置的优先级排序。

对一个已就绪的候选请求，先查询**前缀缓存命中**：已有缓存若包含相同输入前缀，就可以复用相应状态，跳过这部分计算。本地查询通过 `get_computed_blocks()` 得到命中块与可复用长度，外部 KV 加载也可能贡献可复用状态。普通 RUNNING 请求继续沿用已有块表；新请求或被抢占后恢复的请求，则在这里查询可复用前缀。

本地查询依据请求的 Token 前缀计算块哈希，再结合缓存组查找物理块。块哈希包含前一块的哈希、当前块 Token IDs 及适用的额外键，因此相同片段还需要处于匹配的前序上下文中。

查询能找到先前请求留下的记录，是因为释放块引用时，不一定立即擦除内容。`BlockPool` 同时维护前缀哈希索引和空闲队列：前者查找仍有效的缓存记录，后者管理当前可重新分配的块。零引用的缓存块可以同时出现在两者中；若后来被重新分配用于存新内容，就移除旧索引。

从恢复所需数据的来源看，这里有三条路径：

| 状态来源 | 查询得到什么 | 后续处理 |
| --- | --- | --- |
| 本地前缀缓存 | 本 GPU 上仍有效的物理块与命中长度 | 重新建立引用并绑定块表，直接读取原页面 |
| Connector 提供的外部状态 | 外部可提供的历史长度及加载方式 | 先分配本地接收块，再加载数据 |
| 缺失的历史或私有状态 | 当前无法直接恢复的区间 | 根据已有 Token 序列重新计算，或重放近期窗口 |

配置 KV Connector 时，Scheduler 在本地查询后调用 `get_num_new_matched_tokens()`，询问本地命中之外还能提供多少已计算 Token，以及是否需要跨调度步异步加载。Connector 暂时无法确定时，请求继续等待。**查询外部命中只确认数据可提供；数据真正进入本地页面发生在分配空间之后。** PD 分离和外部存储都可以通过这个入口提供状态，具体传输流程在第四节展开。

前缀命中复用的是**已有的物理记录**，命中长度需要满足各组规则与对齐要求。对需要生成输出的请求，即使 Prompt 全部命中，通常仍要对末尾 Token 重新前向，以获得用于采样的输出分数（Logits）。此外，有些短期状态需要重建，因此还要由命中结果确定真正的计算起点。

**Flash 示例：先复用长历史，再重放近期状态。** 本文开启 SWA bounded replay（有界重放）后，G0/G1 的规格声明 `prefix_cacheable=False`、`prefix_replay_tokens=128`：滑窗状态在需要时通过重算最近 128 个原始 Token 来恢复。G3 的环形工作状态也由每个请求私有持有；参与普通前缀命中的主要是 G2 的长历史。

假设另一个更长请求命中长历史前缀 `H=8192`，且外部加载没有提供所需窗口：

```text
G2 命中：32 个 256 Token 逻辑块对应的物理块
          ratio-2 source 已有 4096 条历史记录
          ratio-1 source 已有 8192 条历史记录

计算起点：从 8192 回退到 8064
后续工作：先重放 [8064,8192)，重建 G0/G1 的近期窗口
          并恢复 G3 所需的私有工作状态，再继续处理未命中的后缀
```

这说明**命中长度和本次计算起点可以不同**：长期历史可以共享，短寿命或请求私有的状态则通过重放重建。V2 执行路径在重放时跳过对共享已缓存 KV 的写入，保护 G2 的历史。若外部加载已提供所需窗口并标记 `window_loaded=True`，就无需这段重放；本文源码基线的 ROCm 路径则关闭 bounded replay，按对应平台规则处理命中。

确定计算起点后，再将重放及未命中的剩余工作按本步预算切成合适大小，得到 `num_new_tokens`。此时查询结果仍是复用候选；对命中块的正式引用与块表绑定，在下一节的 `allocate_slots()` 容量检查通过后建立。

随后同样调用 `allocate_slots()`：容量不足则停止本轮等待请求准入。普通计算路径在分配成功后转入 RUNNING，加入批次并扣减预算；外部异步加载路径则先分配接收空间、提交传输计划，进入 `WAITING_FOR_REMOTE_KVS`，待数据就绪后再安排读取这些状态的计算。

贯穿本文的请求 A 有 512 Token Prompt。假设没有前缀命中，本步只安排首个 64 Token Chunk，那么 `num_new_tokens=64`。本文无投机，`draft_slots=0`，两本执行预算各扣 64。**原始 Token 是调度进度的单位**，这笔账不乘模型层数或缓存组数，也不因 ratio-2 压缩而除以二。四组各需要多少物理块，由下一节单独计算。

### 2. `allocate_slots()` 的容量检查与分配

Scheduler 已为候选请求确定计算起点和 `num_new_tokens`，现在要确认：**执行这段工作时，各组需要读写的缓存都有可用空间。** `KVCacheManager.allocate_slots()` 就是请求进入本步批次之前的这道资源检查。

先解释可能随调用传入的 **Lookahead（向前预留的缓存位置）**。投机解码中，Worker 在验证已有草稿之后，还可能继续生成下一批草稿；有缓存需求的草稿生成过程也要写入状态。因此，调度时可能需要在本步主模型计算终点之后，再预留 `num_lookahead_tokens` 个 Token 对应的缓存容量。预留后，后续操作就能沿已有块表写入。

Lookahead 描述的是**缓存容量要覆盖多远**，本步主模型推进量仍由 `num_new_tokens` 表示；前面 `draft_slots` 描述的则是**执行输入缓冲区的额外需求**。两种预留解决不同问题，数量由投机方法和执行路径决定。本文无投机示例中，两者均为 0。

沿着一次调用，可以把内部逻辑理解为下面五步。

#### ① 计算终点与缓存预留边界

先将请求已推进的进度与本次采用的前缀命中合成计算起点。简化表示为：

```text
本步主模型终点 = 计算起点 + num_new_tokens
缓存预留边界 = min(本步主模型终点 + Lookahead, max_model_len)
```

本步终点告诉管理器这次要推进到哪里，预留边界告诉需要相应缓存的组应准备多远。不同类型的状态仍按自己的规则解释这两个边界。对请求 A，起点为 0，推进 64，无 Lookahead，因此两者都是 64。

#### ② 旧块安全回收

`KVCacheManager` 通过 Coordinator 通知各组 Manager 检查旧状态。例如，滑窗组可以解除窗口之外完整块的引用，归还可复用容量，再考虑新增分配。

回收依据的是**安全的已处理进度**。异步执行时，已安排的边界可能领先于 GPU 实际完成位置。CPU 已提交、GPU 尚未完成的工作称为**在途工作（in-flight work）**。它可能继续读取旧页面，因此管理器还要用在途 Token 数保护这些页面，不能只看本步计划终点来回收。

#### ③ 分组需求计算与汇总

对已经持有缓存的长历史请求，最直观的增量关系是：

```text
目标块数 = ceil(缓存预留边界 / block_size)
新增块数 = max(目标块数 − 已持有块数, 0)
```

例如块大小为 16，已计算 17 个 Token 时持有两块；推进到 18 可以复用末页，推进到 33 才需要第三块。

滑窗组结合窗口范围计算需求，环形工作状态组则检查该请求是否已经有工作块。采用前缀命中时，还要计入两种容量需求：

- **零引用命中块重新被持有。** 它原本在空闲队列中，绑定给本请求后就会占用可分配容量。已有其他请求引用的完整命中块可以共享，通过增加引用保护记录。
- **共享的部分页面需要继续写入。** 为防止追加记录破坏其他请求的缓存，可能需要准备私有块，复制有效部分后继续写入。这称为 Copy-on-Write（写时复制，CoW），私有块也要计入需求。

Coordinator 将各组结果汇总为对**同一共享池**的容量需求。因此，前缀命中可以节省计算和新增存储，但仍需要检查绑定后剩余的可用容量。

#### ④ 容量检查

汇总需求必须能放进当前空闲容量，并满足适用的保留余量。这些余量用于给其他在途工作或后续准入留出空间。配置还可能要求在准入时提前检查完整当前输入是否可容纳；实际借出的增量块仍以本步需求为准。

容量不足时返回 `None`，由 Scheduler 按前述 RUNNING 或 WAITING 路径处理。容量检查通过后，才进入实际绑定与新增分配。

#### ⑤ 块引用绑定与块表更新

容量检查通过后，各组 Manager 先为采用的命中块建立引用，保护复用记录，再从 `BlockPool` 借出所需新块，并更新各自的 `req_to_blocks`。一个共享块要等最后一个引用释放，才能重新成为可借容量。`allocate_slots()` 返回本次块映射更新，Scheduler 将它与推进量一起放入执行计划。

对前述命中 8192 Token 的 Flash 请求，这里由 G2 绑定命中的 32 个物理块；G0/G1 为重放和后缀计算取得所需页面，G3 取得私有工作块。命中长度决定可复用哪些记录，重放后的计算起点与本步推进量决定还要准备哪些空间，各组共同完成这次分配。

外部加载路径还要把分配结果交给 Connector：普通路径通过 `update_state_after_alloc()` 传入请求、本地块表和外部历史长度，使其建立来源与目的块的对应关系；需要延迟提交的路径则先保存这些信息，待安全时机再交接。Scheduler 随后通过 `build_connector_meta()` 将传输元数据放入 `SchedulerOutput.kv_connector_metadata`。

异步加载时，`allocate_slots(..., delay_cache_blocks=True)` 暂缓普通前缀缓存登记。此时空间已经被请求持有，页面内容要等传输完成后才可用；接收完成后再登记有效历史。

**绑定本地命中块可以直接复用已有记录，新分配块则承接外部加载或后续计算的写入。** Worker 按计划完成必要的加载、CoW 拷贝等准备，再执行可推进的前向，写入新记录或重建私有状态。下面再用请求 A 的无命中 Chunk，具体换算四组块需求。

### 3. 首个 Chunk 的缓存分配：64 Token、六个物理块

请求 A 的 Prompt 长 512，本步计算 `[0,64)`，且无任何前缀命中。四组原本都没有 A 的块表：

| 组 | 本步需要 | 原因 |
| --- | --- | --- |
| G0 | 2 块 | 64 个位置占两个 32 Token SWA 块 |
| G1 | 2 块 | 另一半层也需要自己的 SWA 页面 |
| G2 | 1 块 | 64 个位置落在首个 256 Token 逻辑块内 |
| G3 | 1 块 | 为本请求建立一份环形工作区域 |

合计从**同一池**借六块。若从块号 1 开始依次分配，完整块表可以是：

```text
G0.req_to_blocks["A"] = [1, 2]
G1.req_to_blocks["A"] = [3, 4]
G2.req_to_blocks["A"] = [5]
G3.req_to_blocks["A"] = [6]
```

这里只写出 `block_id`；实际管理器持有块元数据对象。每张表对应启动时确定的一个缓存组。G2 一次借出块号 5，就已为八份成员缓存提供各自页面，不再按 source 分别借块。

执行时，ratio-2 的各 source 写入 32 条主 latent 与相应索引记录，ratio-1 source 写入 64 条；这些页面此时只有部分记录有效。G3 则在三份压缩器工作页中按位置循环更新行。

首个 Chunk 结束时，Prompt 还没处理完，因此本步没有有效生成输出。本文 V2 普通路径仍可统一计算候选并采样，再将该请求的有效采样数设为 0；这个执行细节见 [Worker 篇]({% link _drafts/vllm_v1_worker_model_runner.md %}#2-prefill-完成与生成结果接纳)。后续 Chunk 继续使用同一套规则：调度器推进原始 Token，Worker 根据各层规格形成不同数量的记录。

### 4. Decode 跨块时的三类缓存变化

继续跟踪 A。整个 Prefill 处理完并进入 Decode，假设当前计算边界为 512，下一步要计算到 513；为看清规则，先假设没有在途访问。

**G2 要增长。** `ceil(512/256)=2`，而 `ceil(513/256)=3`，所以长历史组新增一块。ratio-2 和 ratio-1 页内记录数不同，但跨越的是同一个原始 Token 管理边界。

**G0/G1 一边增长逻辑表，一边回收旧物理块。** 每张逻辑表由 16 项变成 17 项，但不必继续持有所有旧页。安全跳过量为 `512-128+1=385`，前 12 个完整块位置可用 `null_block` 占位。逻辑块 12–16 对应五个真实块：窗口可能横跨块边界，边缘页按整页保留。

**G3 不增长。** A 已有环形工作块，新一步只更新其中的行；历史从 64 增长到 513，不会让块数变成 `ceil(513/8)`。

这就是异构管理器存在的原因：**长历史随序列积累，滑窗随安全边界回收，工作状态循环复用。** 页宽和压缩率解释“每块放什么”，保留规则才解释“什么时候需要借块或还块”。

如果 GPU 还有在途工作，滑窗回收会更保守。安全进度要扣除 `num_in_flight_tokens`，防止 CPU 已经向前规划，GPU 却仍在读取被回收的旧窗口。长 Prefill Chunk 还要为其中较早 Query 保留各自所需的窗口记录。

## 四、计划执行与进度回填

### 1. `SchedulerOutput` 与执行侧交接

请求选择和缓存分配完成后，Scheduler 将本步推进量、新请求初始化数据与各组块映射更新打包为 `SchedulerOutput`。新请求用 `NewRequestData` 初始化，后续通过 `CachedRequestData` 传递增量；这里的 cached 表示 Worker 已保存请求状态。

请求 A 的第一步计划可以理解为：

```text
处理请求 A 的 64 个 Token
首次块映射：([1,2], [3,4], [5], [6])
附带 Prompt 等初始化信息
```

Worker 不需要接收 51 份缓存张量：启动时已经绑定各层视图，运行时只需根据块号与页内位置访问它们。看到 G2 的块号 5，各层就能通过自己的偏移定位页面，再按 `tokens_per_state` 换算记录位置。

```mermaid
sequenceDiagram
    participant E as EngineCore
    participant S as Scheduler
    participant K as KVCacheManager
    participant W as Worker
    E->>S: schedule()
    S->>K: allocate_slots(A, 64)
    K-->>S: 各组块映射更新
    S-->>E: SchedulerOutput
    E->>W: execute_model(计划)
    W->>W: 按块表访问页面并写入状态
    opt 本步需要采样
        W->>W: 采样输出 Token
    end
    W-->>E: 执行与采样结果
    E->>S: update_from_output()
    S->>S: 校正进度、判断结束、按安全时机释放资源
```

新采样出的 Token 通常在后续前向中形成对应的 KV 记录。

### 2. 外部 KV 加载、保存与就绪确认

前面的调度流程确定“有哪些历史可用、给它们哪些空间”，执行侧还要保证“这些数据已到达、读取时内容有效”。这条链跨越查询、分配、传输和结果回填，异步加载可以跨多个调度步完成。

#### PD 与外部存储共用 Connector 框架

**PD 分离与外部 KV 存储使用同一套 V1 KV Connector 框架，具体实现决定数据来源、传输方式和保留策略。** 基类是 `KVConnectorBase_V1`，Scheduler 侧负责可用历史查询、分配后的状态更新和计划生成，Worker 侧负责实际加载、发送或保存及完成反馈。

| 场景 | 状态来源与目的 | 主要用途 |
| --- | --- | --- |
| PD 分离 | Prefill 实例产生状态，Decode 实例接收后继续执行 | 在两个计算实例之间交接请求状态 |
| 外部缓存或卸载 | GPU 页面与 CPU 内存、外部缓存服务等后端之间传递状态 | 将历史移出 GPU，供后续加载复用 |

例如本基线中的 NIXL Connector 和 `OffloadingConnector` 都接入这一框架；前者可用于 PD 传输，后者用于缓存卸载。使用场景可以重叠：外部缓存也可以作为 P、D 之间的中转。同一组接口允许实现选择逐层传输、请求级交接或后台保存，并不要求每个实现都逐层复制数据。

本地前缀命中走 `KVCacheManager`、各组 Manager 与 `BlockPool`，直接重新引用已有页。外部 Connector 在此基础上补充本地之外的状态来源。

#### 分配接收空间与执行加载

以一次示意性的 PD 交接为例，P、D 分别维护自己的块池，块号只在各自实例内有意义：

```text
P 的请求块表：[5,9]          D 的接收块表：[21,37]
        源页面  ── Connector 传输 ──>  目的页面
```

D 根据外部可提供的历史分配本地块，再把目的块表交给 Connector。传输把实际缓存记录写入 D 的页面；D 的后续 Attention 使用自己的块表读取这些记录。块号可以变化，恢复后需要保持的是逻辑位置、层缓存与实际内容的对应关系。

V2 Worker 的 `KVConnector` 绑定本步传输元数据，通过 `start_load_kv()` 启动加载。需要在本次前向使用的数据按依赖先启动加载；独立的异步加载可以与已提交的前向重叠。支持逐层流水的路径可通过 `wait_for_layer_load()` 等待某层数据可读。Scheduler 的异步接收路径则让请求保持在 `WAITING_FOR_REMOTE_KVS`，直到接收完成反馈到达，才继续安排它的计算。

这里有三个不同状态：**已分配空间、已提交加载、数据已就绪**。调度侧可以提前记录目标进度，但依赖这些数据的计算必须遵守传输完成条件。

#### 新状态的发送与保存

模型前向先把新状态写入本地缓存页面，Connector 再按实现策略从这些页面发送或保存数据。通用 Worker 接口提供 `save_kv_layer()`，用于逐层导出；请求级交接或后台卸载也可以采用各自的提交时机。`wait_for_save()` 负责提交保存工作并执行必要同步。

异步发送或保存期间，源块必须保持有效。请求结束时，`request_finished()` 可让 Connector 接管延迟释放责任；相应源块要保留到完成反馈。同步保存则在返回前完成必要等待。源页面的生命周期因此可能长于模型前向或请求生成阶段。

这与本地前缀保留不同：本地前缀缓存保留的是原 GPU 页面和查找索引；外部保存还包含一项实际的数据传递操作，其保留期限、淘汰和加载方式由后端决定。普通抢占也不会自动为全部 KV 建立外部备份，需要相应 Connector 的保存策略参与。

#### 完成反馈与状态补齐

Worker 通过 `KVConnectorOutput` 回传接收完成、发送完成及加载失败等信息。Scheduler 更新 Connector 状态，并按这些结果处理请求：

- **接收成功**：确认可用历史，登记有效缓存块，再安排窗口重放、剩余 Prefill 或 Decode。
- **接收失败**：按 `kv_load_failure_policy` 处理，默认 `fail` 以错误结束请求；配置 `recompute` 时才回退到重算。支持块级失败定位的路径可保留有效前缀，无法保留时重新查询并建立状态。
- **发送完成**：解除 Connector 对源块的保留，允许按安全规则释放。

Flash 的“加载了多少历史”还需要与“恢复了哪些组”一起判断。`get_loaded_kv_cache_group_ids()` 声明加载覆盖的组，Scheduler 据此判断所需窗口是否已恢复；若只加载了 G2 长历史，仍要按 bounded replay 规则重建近期状态。本文四组布局的具体 PD 或卸载部署，需要另行确认 Connector 对 hybrid 管理、记录格式及各组传输的支持，不能仅凭共同基类推定可用。多组缓存还要求 Connector 通过 `failed_recving` 按请求报告加载失败；本基线拒绝多组使用扁平的 `invalid_block_ids` 报错。选择重算策略时，请求级失败先将进度清零，再进入重新查询与计算流程。

### 3. 异步调度与在途进度

CPU 可以在 GPU 执行批次 $t$ 时规划批次 $t+1$，减少两批之间的等待。`step_with_batch_queue()` 管理这些在途计划，每次 `schedule()` 仍只构建一份计划并初始化自己的预算。

提前规划带来两个不同问题：

**不知道真实输出 ID，如何算下一步长度？** `AsyncScheduler` 用 `num_output_placeholders` 表示尚未结算的输出槽位。普通无投机、会产生输出的一步通常增加一个占位；未完成的 Prefill Chunk 不按此增加输出占位。Worker 再按执行依赖衔接真实 Token。

**旧页面何时回收？** 要等仍在使用它的 GPU 工作完成。`num_in_flight_tokens` 标记尚未完成的计算，用于保护 GPU 仍可能读取的缓存。输出占位解决长度记账，在途计数解决访问安全。

`update_from_output()` 追加真实输出、清算占位、校正草稿接受情况，并判断 EOS、停止 Token 与长度上限；停止字符串则由前端结合解码文本检查，并在需要时通知后端中止。完成或中止请求也必须等到资源可安全释放。**计划提交、GPU 执行与结果回填共同维护进度和块所有权，单看一个计数无法判断全部状态。**

### 4. 抢占与恢复

如果 `allocate_slots()` 返回 `None`，WAITING 路径停止本轮准入；RUNNING 路径则可能抢占请求以腾出空间。抢占会撤销受害者在本步的计划并归还相应预算，只能将可安全回收的块用于重试。普通路径通过 `_preempt_request()` 释放请求的块引用，将状态改为 `PREEMPTED`，并把 `num_computed_tokens` 重置为 0。在途的 stale 输出需要单独结算。

这里重置的是恢复时的计算进度记账，请求仍保留 Prompt 和已接纳的输出 Token，作为重新查询与计算的依据。恢复时沿用 WAITING 准入流程：

```text
已有 Token 序列
    -> 查询本地前缀；配置 Connector 时再查询外部历史
    -> 绑定仍有效的本地块，分配加载与计算所需空间
    -> 等待外部数据就绪，重放必要的私有状态
    -> 重新计算缺失区间，继续生成
```

**最后一个引用释放后，块才重新具备被借用的资格；旧前缀是否仍可复用取决于它有没有被淘汰。** 零引用的缓存块尚未重新分配时，可以通过前缀哈希找回并重新绑定；若先被借作其他用途，旧索引便被移除。抢占因此可以回收容量，同时保留一次尽力而为的本地复用机会。

例如某请求已计算 4096 Token，恢复时只命中前 3072 Token，就复用 `[0,3072)`，重算 `[3072,4096)`；Flash 还要检查窗口与工作状态，必要时从命中边界之前开始重放。新取得的物理块号可以与抢占前不同。若本地没有命中，外部也没有有效记录，则根据已有 Token 序列重新建立所需状态。

PD 交接与抢占恢复分别保护不同阶段的历史。P 已提供 Prompt KV，并不自动覆盖 D 后来新增的记录。D 被抢占后，这部分历史仍依赖 D 的本地保留、外部保存或重算；是否有持续保存或反向传输能力，要看所用 Connector 的配置与实现。

### 5. 投机回滚

投机回滚处理的是同一次草稿验证中“计划边界”与“最终有效边界”的差异。验证草稿前，可能需要用 Lookahead 预留缓存，并用 `draft_slots` 预留额外输入容量；两者分别是持久状态容量和执行输入容量。

若验证 $K$ 个草稿只接受 $M$ 个，回填时要扣掉被拒绝的 $K-M$ 个进度，但全量历史组不一定立刻退还所有已分配容量。页内旧内容可以无效，已分配的页面空间仍可在下一步覆盖使用。

对 Flash，环形工作行数还会随投机规模增加，超过容量档位后页面与分组都要重算；启用预测层也可能增加规格。规格数与组数应按启用投机后的实际配置重新确认。

## 五、源码导航

下面把前文的进度、块表和资源归属对应到源码调用。路径均相对于本文固定的 vLLM 提交；前两条调用链保留普通本地缓存主线，第三条补充外部 KV 交接，省略编码器缓存等其他可选分支。

### 1. 调度主线与管理器初始化调用链

启动期规格收集、规划、张量绑定与引擎就绪的完整调用链见[启动与模型抽象篇第三章 §2]({% link _drafts/vllm_v1_startup.md %}#2-跨进程规格收集规划张量绑定与引擎就绪流水线)。规划产出 `scheduler_kv_cache_config` 后，调度侧初始化与运行期驱动主线如下：

```text
EngineCore._initialize_kv_caches() -> 生成 scheduler_kv_cache_config 并完成 Worker 张量绑定
随后构造 Scheduler
  -> KVCacheManager(...)：建立 HybridKVCacheCoordinator、各组 Manager 和共享 BlockPool

EngineCore.add_request()
  -> Scheduler.add_request()：登记 A，进入等待队列
EngineCore.step()：展示基础调度驱动
  -> Scheduler.schedule()
     -> 为 RUNNING 请求计算本步工作量
        -> KVCacheManager.allocate_slots()
     -> 为可接纳的 WAITING 请求查前缀、计算剩余工作量
        -> KVCacheManager.get_computed_blocks()
        -> KVCacheManager.allocate_slots()
     -> 生成 SchedulerOutput：请求、Token 数、块号等
  -> model_executor.execute_model(SchedulerOutput)
  -> 需要时另行调用 model_executor.sample_tokens()
  -> Scheduler.update_from_output()
     -> 接纳有效输出，处理停止条件与进度校正
     -> 已结束且可释放时：_free_request() -> _free_blocks()
        -> _free_request_blocks() -> KVCacheManager.free()
```

对 A 首步，`schedule()` 决定处理 64 个 Token，`allocate_slots()` 确保 G0–G3 的六个块可用，再将块号放入 `SchedulerOutput`。执行侧实际怎样填写输入、读写这些页面，可接着看 [Worker 与 ModelRunner 篇]({% link _drafts/vllm_v1_worker_model_runner.md %})。

上面用 `EngineCore.step()` 展示基础调用关系；启用批次队列时由 `step_with_batch_queue()` 组织重叠执行，同样衔接 `schedule()` 和 `update_from_output()`。块的归还也要遵守第四节的在途执行约束，必要时延迟释放。

### 2. 块分配与回收调用链

```text
KVCacheManager.get_computed_blocks(A)
  -> coordinator.find_longest_cache_hit()
     -> 各类 Manager 的前缀命中逻辑：确定可共同复用的历史边界

KVCacheManager.allocate_slots(A, ...)
  -> coordinator.remove_skipped_blocks()：按各组规则回收可安全跳过的旧块
  -> coordinator.get_num_blocks_to_allocate()
     -> 各组 Manager.get_num_blocks_to_allocate()：换算本组新增需求
  -> 检查共享 BlockPool 的可用容量
  -> coordinator.allocate_new_computed_blocks()：有前缀命中时绑定可复用块
  -> coordinator.allocate_new_blocks()
     -> 各组 Manager.allocate_new_blocks()
        -> BlockPool.get_new_blocks()：借出物理块，更新请求的组块表
  -> coordinator.cache_blocks()：按可缓存边界登记前缀块
  -> 返回本次新增块，供 Scheduler 整理执行计划

KVCacheManager.free(A)
  -> coordinator.free(A.request_id)
     -> 各组 Manager.free()
        -> BlockPool.free_blocks()：减少引用，无引用块回到可借用队列
```

这里 `coordinator` 是 `KVCacheManager` 持有的协调对象，各组 Manager 按自己的保留规则计算需求；`BlockPool` 统一维护物理块及引用。`cache_blocks()` 管理的是前缀哈希与块的登记，页面中的缓存记录由随后模型前向写入。块归还后仍可保留前缀缓存身份，直到它被重新借用或淘汰，具体规则见 `BlockPool`。

### 3. 外部 KV 交接调用链

下面展示 Connector 主线，具体保存时机、逐层等待和传输实现由所选 Connector 决定：

```text
Scheduler：处理 WAITING 或恢复请求
  -> KVCacheManager.get_computed_blocks()：查询本地前缀
  -> connector.get_num_new_matched_tokens()：查询额外的外部历史
  -> KVCacheManager.allocate_slots()：绑定本地命中、分配接收空间
  -> connector.update_state_after_alloc()：交接目的块表，必要时延迟提交
  -> 异步加载请求进入 WAITING_FOR_REMOTE_KVS
  -> connector.build_connector_meta()：写入 SchedulerOutput.kv_connector_metadata

Worker：执行传输计划
  -> start_load_kv()：启动加载
  -> 按路径等待数据就绪，执行可推进的前向
  -> 按策略发送或保存页面；wait_for_save() 提交并执行必要同步
  -> KVConnectorOutput：回传接收、发送完成和失败信息

Scheduler：处理反馈
  -> 更新 Connector 状态，记录接收完成
  -> 接收完成的请求：登记有效历史，判断窗口重放并恢复计算
  -> 发送完成的请求：按安全规则释放被 Connector 保留的源块
```

### 4. 关键文件索引

| 想确认的问题 | 主要入口 |
| --- | --- |
| 谁衔接启动规划、调度、执行与回填？ | `vllm/v1/engine/core.py` 的 `_initialize_kv_caches()`、`step()`、`step_with_batch_queue()` |
| 谁生产、谁消费哪些缓存？ | `vllm/models/deepseek_v41/attention.py` 的 source/consumer 配置 |
| 一条记录和一页是什么格式？ | 各模块 `get_kv_cache_spec()`；`vllm/v1/kv_cache_interface.py` |
| 哪些缓存共用块表、物理块占多少字节？ | `vllm/v1/core/kv_cache_planning.py`、`kv_cache_config_builder.py` |
| 本步计算多少 Token，何时接纳和释放请求？ | `vllm/v1/core/sched/scheduler.py` 的 `schedule()`、`update_from_output()` |
| 同一进度如何转成四组需求？ | `vllm/v1/core/kv_cache_manager.py` → `kv_cache_coordinator.py` → `single_type_kv_cache_manager.py` |
| 块何时可借还、前缀何时可复用？ | `vllm/v1/core/block_pool.py` 的 `get_new_blocks()`、`free_blocks()`、`cache_full_blocks()` |
| Worker 收到什么执行计划？ | `vllm/v1/core/sched/output.py` 的 `SchedulerOutput` |
| 本地前缀按什么内容查找？ | `vllm/v1/core/kv_cache_utils.py` 的 `hash_block_tokens()`；`block_pool.py` 的 `get_cached_block()` |
| PD 与外部存储共用哪些接口？ | `vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1` |
| V2 Worker 怎样提交加载、保存并返回完成信息？ | `vllm/v1/worker/gpu/kv_connector.py` 的 `KVConnector` |
| 抢占和异步接收后怎样恢复？ | `scheduler.py` 的 `_preempt_request()`、`_update_waiting_for_remote_kv()`、`_update_from_kv_xfer_finished()` |

<details markdown="1">
<summary>迁移到真实部署时需要重新确认的边界</summary>

- **记录格式随后端和硬件变化。** 本文 528 B 是选定的 SM100 MXFP8 路径；旧式 packed FlashMLA 记录可为 584 B，另一条 SM100 压缩缓存路径可用 288 B NVFP4，而其 SWA 仍为 528 B。页面与物理块步长对齐也可能改变，应重新计算完整布局。
- **KV dtype 由 cache 配置与后端确定。** 应查看解析后的缓存参数与实际记录格式。
- **Query 头与缓存头分别核对。** 本例有 64 个 Attention Query 头和 32 个索引 Query 头，主 latent 与索引 K 各存单份记录。
- **临时计算 Buffer 不都由块池管理。** candidate/top-k 工作区不因存在配置字段就各自生成 `KVCacheSpec` 或 Manager；视觉编码器缓存也由独立管理路径与预算处理。
- **并行布局有共享约束。** PP 若切在 source/consumer 共享区间内部，可能无法在本地 forward context 找到 source，应确认切分满足本地共享约束。
- **部署容量需要单独规划。** `max_position_embeddings=1048576` 只描述模型配置上限；部署的 `max_model_len`、实际预算、并发与规划检查共同决定可用范围。

真实排查时，保留“展开的 HF 配置 → 已解析运行参数 → Worker 返回的规格 → 分组与布局 → 各组 Manager → 请求块表”这条证据链，比只抄一个组数或显存数字更可靠。

</details>

第一次跟读调度代码，可以选择三项任务：

1. 在 `schedule()` 中找到 A 从 WAITING 准入 RUNNING 的位置，对照预算扣减与 `num_computed_tokens` 的提前增长。
2. 沿 `allocate_slots()` 跟到各组 Manager，复算 A 首步六块的需求，并找到它们各自的 `req_to_blocks`。
3. 在 `BlockPool` 中区分块引用释放、前缀索引保留和重新分配时的旧缓存淘汰。

## 总结

再次看请求 A：Scheduler 决定首步处理 64 个原始 Token；缓存系统把这段进度换算为两个滑窗组各两块、长历史组一块、工作状态组一块；Worker 按启动时绑定的页面布局，分别写入未压缩记录、压缩记录和环形工作行。到了后续 Decode，长历史继续增长，滑窗回收旧页，工作块循环复用。

这条链包含三个层次：

1. **计算进度**：原始 Token，以及本步安排了多少工作。
2. **状态内容**：每份缓存留下哪些记录、每页能放多少条。
3. **资源所有权**：哪张组块表引用哪些物理块、这些块何时能安全复用。

`KVCacheSpec` 把模型的状态需求翻译为可规划的规则，group 把相同管理需求合并成共同块表，Manager 在共享池上维护各自的生命周期。理解这三个层次后，前缀重放、异步占位、滑窗回收和草稿回滚就不再是散落的特殊处理，而是在维护同一个约定：**计划可以向前走，但需要的记录必须存在，仍被使用的空间不能提前交给别人。**
