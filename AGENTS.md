# 仓库说明

这是一个使用 Jekyll 构建的文档站点。`_notes`（学习笔记）、`_llm_overview`（大模型技术全景专题）、`_llm_inference`（推理与性能工程专著）、`_readings`（读书笔记）、`_cases`（排障与备忘）存放已发布内容（其中 `_llm_overview` 由 `_data/llm_overview_book.yml` 编排大模型技术全景综述目录，`_llm_inference` 由 `_data/llm_inference_book.yml` 编排推理与性能工程专著目录、章节导航、`status: planned` 规划章节以及专用写作规则与参考仓库基线；已发布章节跨章引用优先使用 `{% link ... %}`，规划中章节通过 `_includes/book_ref.html` 按章节 `id` 引用），`_drafts` 存放草稿；顶部导航栏由 `_data/navigation.yml` 统一编排（支持一级链接与二级分组下拉）；`org` 存放orgmode源文件，不会被自动构建；`_site` 是生成目录。

如需独立验证站点或文章构建（如语法/Liquid 检查），请使用临时目录作为输出目标（例如 `TMP_DEST=$(mktemp -d) && bundle exec jekyll build --drafts --destination "$TMP_DEST" && rm -rf "$TMP_DEST"`），切勿直接输出到默认的 `_site`，否则，会与`jekyll serve` 并发运行时造成竞态导致内容 404。

书籍数据文件（`_data/*_book.yml`）中 `parts` 和 `chapters` 的排列决定阅读顺序。分部用 `label` 指定展示名称；章号按目录顺序跨部分连续生成，规划章节也占号。设置 `chapter_prefix` 的分部独立从 1 编号（如 `A1`），不占正文序号。

## 写作风格

优先用肯定表达直接说明“是什么、怎样处理、得到什么”，减少“不是……”“不意味着……”“并非……”等多余的否定和纠偏式表述；仅在说明必要约束、边界或对比时使用否定句。

语气克制客观，减少“绝非”“绝不”等绝对化或夸张措辞；用词平实准确，减少刻意拔高、语义空泛的抽象包装语与汇报腔修辞，优先使用直白、贴合技术事实的表达与标准工程术语，具体措辞以语境贴切为准，无需为规避个别字眼而强行替换。拒绝生硬翻译腔与自造中文别名（如将 Sidecar 译作“侧车”、Pipeline 译作“管线”、Profile 译作“轮廓”、Picker 译作“终选器”、Priority Band 译作“优先级带”、Backpressure 译作“背压”、fan-out 译作“扇出”、wire protocol 译作“线协议”、Coordinated Omission 译作“协调遗漏”等），专有技术名词无通用中文译名或指代代码对象时直接保留英文原名并按需附简短说明；同一术语在全文保持中英文口径一致（如统一用 Prefill 而非混用“预填”）。

文章标题、各级小标题与表格列头优先使用简洁的陈述句或名词短语，凝练概括本节核心逻辑或功能目的；避免“A、B 与 C”式并列罗列内容或动作清单，避免“怎样”“如何”“为何”“为什么”等问答式表述，以及“先看”“再问”等刻意引导、口语化的表达。

不硬编码图表序号或绝对篇数（如“如图三”“其余三篇”），引用相邻图表直接按内容定位；不在正文或 HTML 注释中残留本机绝对或家目录路径；需指定自定义锚点时优先使用 kramdown `{#anchor-id}` 语法，避免手写 `<a id="..."></a>`。

## 文章格式示例

front matter 必须放在文件开头。正文从二级标题开始，文章标题由 `layout: post` 自动显示，不重复添加一级标题。

````markdown
---
layout: post
title: 计算平均值
tags: computer-science algorithms
date: 2026-10-01
update: 2026-10-13
featured: false
---

* TOC
{:toc}
<!--对于比较长的文章，可以加目录-->

## 基本概念

用简短段落介绍主题。数学变量使用 $$n$$，函数名和代码表达式使用 `sum`、`len(values)` 等代码格式。

### 公式与推导

行内公式示例：对于 $$n$$ 个数 $$x_1,\ldots,x_n$$，其中 $$n\ge 1$$，平均值为 $$\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i$$。

独立公式前后留空行，分隔符各占一行：

$$
\bar{x}=\frac{x_1+x_2+\cdots+x_n}{n}.
$$

- 先计算所有数的总和。
- 再用总和除以数据个数。

> 注意：公式涉及的变量、取值范围和前提应在正文中明确说明。

### 代码示例

代码块注明语言：

```python
values = [2, 4, 6]
average = sum(values) / len(values)
print(average)
```

输出单独使用 `text` 代码块：

```text
4.0
```

### 表格

| 项目 | 数值 |
| --- | --- |
| 数据个数 $$n$$ | $$3$$ |
| 总和 $$\sum_{i=1}^{n}x_i$$ | $$12$$ |
| 平均值 $$\bar{x}$$ | $$4$$ |
````

### 正文与表格布局

文章正文在屏幕上的宽度上限为 840px。窗口达到 1200px 时，正文优先按页面居中，320px 宽的右侧目录与正文相隔 40px；右侧空间不足时，正文向左为目录让位。收起目录后保留栏位，正文位置不变。无目录的文章单列居中，窄屏目录保留在正文内。宽表格在正文内独立横向滚动，也可聚焦后用方向键查看。正文中的行内代码可换行，表格内的代码仍随表格横向滚动。普通 Markdown 表格可拖动表头右缘调整该列宽度，也可聚焦手柄后按左右方向键（Shift 加大步幅）。其他列保持原宽，表格总宽度随之变化；刷新页面恢复自动列宽。

### 章节折叠

文章正文中的顶层 `h1`–`h6` 标题自动获得行尾折叠按钮，章节默认展开。收起时保留本级标题，隐藏正文及下级章节；再次展开会保留下级章节原有的折叠状态。点击目录或页内锚点会展开目标及所需的上级章节。导言、目录和脚注独立于章节；打印时显示全部章节。

### 折叠补充内容

使用 HTML 原生的 `<details>` 与 `<summary>`；`markdown="1"` 让 kramdown 继续解析内部的 Markdown。标题放在首个 `<summary>` 中，正文前后留空行：

```html
<details markdown="1">
<summary>补充说明</summary>

这里可以写 **Markdown**、列表、公式或代码块。

</details>
```

默认收起，需要默认展开时添加 `open` 属性。文章正文中的折叠块由 `assets/main.scss` 统一设置样式：收起时浅灰底细边框，展开后标题保持同一底色、正文使用更浅的灰底，并以细线分隔，保留原生展开标记和键盘交互。

### 元数据约定

- `layout`：普通文章使用 `post`。
- `title`：文章标题；包含 YAML 特殊字符时使用引号。
- `tags`：使用空格分隔的**全小写英文 kebab-case** 词条（如 `llm inference vllm kv-cache`），每篇控制 **2–4 个**，优先采用“领域大类 + 具体主题”组合，驱动全站 `/tags/` 索引页（含专题章节）与文章页标签展示：
  - 不使用 YAML 方括号数组、引号短语、逗号或中文同义重复标签（如不混用 `GPU`/`gpu`、`distributed-system`/`distributed-systems`、`speculative-decoding`/`推测解码`）；
  - 新增标签前优先复用既有词表：领域大类如 `llm`、`ai`、`deep-learning`、`inference`、`gpu`、`distributed-systems`、`architecture`、`os`、`linux`、`kernel`、`networking`、`storage`、`boot`、`programming-languages`、`functional-programming`、`computer-science`、`algorithms`、`performance`、`memory-management`、`troubleshooting`、`memo`；具体主题如 `vllm`、`deepseek`、`attention`、`transformer`、`diffusion`、`multimodal`、`kv-cache`、`moe`、`cuda`、`quantization`、`speculative-decoding`、`agent`、`rust`、`haskell`、`python`、`golang`、`shell`、`ssh`、`iptables`、`pxe`；
  - `_cases` 中的故障排查实录附带 `troubleshooting`，零散速记与配置备忘附带 `memo`。
- `date`：发布日期，使用 `YYYY-MM-DD`，列表按此字段倒序排列。
- `update`：可选，内容更新时填写实际修改日期；不替代原发布日期。
- `featured`：可选，仅精选文章设置为 `true`，普通文章省略或设为 `false`。
- `invisible`：可选，设置为 `true` 可从首页和栏目列表隐藏文章（如专题书章节），但不阻止文章页面生成，也不影响 `/tags/` 标签索引收录。

示例日期和精选状态仅用于展示格式，新文章应按实际情况填写。

### 数学公式

Markdown 源文件统一使用 kramdown 原生的 `$$...$$`。行内公式写在正文或表格单元格中，例如 `设 $$x_i$$ 为变量`；独立公式前后留空行，两个 `$$` 各占一行。公式单独成段时，即使只占一行，也会作为独立公式处理。kramdown 会生成 MathJax 使用的定界符；源文件中直接写双美元，不使用单美元、`\(...\)`、`\[...\]` 或代码格式包裹公式。

- **LaTeX 语法**。
- **行内公式中的竖线**：裸 `|` 可能触发表格解析；在表格单元格中还会拆列。用 `\lvert ... \rvert` 表示绝对值，`\lVert ... \rVert` 表示范数，`\mid` 表示条件关系。独立公式块可以保留裸竖线。
- **构建校验**：在临时目录构建，确认生成 HTML 的行内公式为 `\(...\)`、独立公式为 `\[...\]`；改动表格时再核对列数。

## 图表选型

图表以正文中的实际阅读效果和信息增量为准：总览与局部拥挤时拆图，过宽导致缩放字小时调方向或换工具（Mermaid / D2 / 静态 SVG）；若文字或列表更清楚，直接用文字或列表，不为画图而画图。

- **Mermaid**：适合时序图、常规流程图和状态图。重点是交互顺序或流程逻辑时，优先用 Mermaid，便于随正文更新。
- **D2**：适合系统架构图、组件关系图和分布式拓扑图。需要分组嵌套、网格排列或更细的布局与样式控制时，优先用 D2。
- **静态 SVG**：适合已有的矢量图、需要精确控制位置和外观的示意图，以及无需浏览器脚本渲染的场景。将文件放在 `assets/static/` 下，在正文中用 Markdown 图片语法引用并填写替代文本。

## 正文图像查看器

Mermaid、D2 和正文中的独立图片（如 SVG、PNG、JPEG）共用 `assets/media-viewer.js` 和 `assets/main.scss` 中的查看器。默认居中适配正文；点击“点击调整”后可拖动平移、双击或用按钮缩放，也可用 Ctrl/⌘ + 滚轮缩放，普通滚轮继续滚动正文。拖动右上角手柄可等比例调整显示区域，允许超出正文宽度但保持在窗口内；手柄也支持方向键（Shift 加大步幅）和 Home（恢复正文宽度）。工具栏支持完整显示、原始大小、恢复正文宽度和完成。完成或 Esc 隐藏工具栏并保留当前视图，再次点击图像或其调整入口继续操作。各图状态独立，不跨刷新保存。

D2 和正文图片保留 `<img>`，带链接的图片通过右上角按钮进入调整，正文行内和表格内的图片保持原样。可用 `data-no-media-viewer` 为单张图片或其父容器关闭控件。

## Mermaid 图表开发与校验指南

站点通过 `mermaid.js` 客户端渲染 ```` ```mermaid ```` 代码块。

### 语法避坑准则
1. **带括号或特殊字符的标签必须加引号**：
   在 `flowchart` 连线标签中，若包含括号、空格或特殊标点，必须用英文双引号包裹，例如：
   ```mermaid
   A -->|"RequestOutput (UTF-8 Delta)"| B
   ```
   未加引号的括号会被解析器识别为节点类型声明并报错 `Syntax error in text`。
2. **布局与字体大小建议**：
   - 站点在 `_includes/header.html` 统一设置 Mermaid 默认值：时序图使用 `actorMargin: 16`、`diagramMarginX: 2`，流程图使用 `padding: 2`、`nodeSpacing: 4`。单张图有特殊布局需求时再覆盖。
   - 时序图过宽时，优先缩短消息、用 `<br/>` 分行或按阶段拆图。图会缩放至正文宽度，调大源码字号未必能改善实际显示。时序图的参与者和消息标签通常无需外层引号，避免引号跟着显示。

### 本地校验基础设施 (`tools/validate_mermaid.py`)
编写或修改包含 Mermaid 图表的文章后，可使用项目内置校验脚本进行快速语法检查：

```bash
# 检查指定文章中的所有 mermaid 图表语法
tools/validate_mermaid.py _llm_inference/vllm_v1_request_lifecycle.md

# 批量扫描目录
tools/validate_mermaid.py _notes/ _llm_inference/ _drafts/
```
脚本利用 `agent-browser` 唤起无头浏览器环境并调用官方 `mermaid.parse()` 进行零误差语法检查。

## D2 图表

在文章中直接使用 `d2` 围栏代码块。`assets/d2-renderer.js` 仅在页面有 D2 图时加载 D2.js，在浏览器中编译并显示 SVG。脚本启动后以转圈占位替换源码；加载或渲染失败时用独立提示框说明，并显示源码。禁用脚本或渲染脚本未启动时直接显示源码。Jekyll 构建无需安装 D2。

````markdown
```d2
文档 -> 发布
```
````

网页和离线脚本共用 `assets/d2-defaults.d2` 中的主题、布局引擎、留白与预定义类（`group`、`stage`、`rank`、`endpoint`、`edge-label`），优先复用这些类名而非在单图内硬编码零散填充色；单张图按需覆盖默认设置，并在图内指定 `direction` 等布局属性。

独立 `.d2` 文件可用 `tools/render_d2.sh path/to/diagram.d2` 离线生成同名 SVG（需要 PATH 上有 D2 CLI）。
