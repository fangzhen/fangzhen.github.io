# 仓库说明

这是一个使用 Jekyll 构建的文档站点。`_notes`、`_readings`、`_cases`、`_scraps` 存放已发布内容，`_drafts` 存放草稿；`org` 存放orgmode源文件，不会被自动构建；`_site` 是生成目录。

如需独立验证站点或文章构建（如语法/Liquid 检查），请使用临时目录作为输出目标（例如 `TMP_DEST=$(mktemp -d) && bundle exec jekyll build --drafts --destination "$TMP_DEST" && rm -rf "$TMP_DEST"`），切勿直接输出到默认的 `_site`，否则，会与`jekyll serve` 并发运行时造成竞态导致内容 404。

## 写作风格

优先用肯定表达直接说明“是什么、怎样处理、得到什么”，减少“不是……”“不意味着……”等多余的否定和纠偏式表述；仅在说明必要约束、边界或对比时使用否定句。

文章标题和各级小标题优先使用简洁的陈述句或名词短语，具体、直接地概括内容；避免“怎样”“如何”等问答式标题，以及“先看”“再问”等刻意引导、口语化的表达。

## 文章格式示例

front matter 必须放在文件开头。正文从二级标题开始，文章标题由 `layout: post` 自动显示，不重复添加一级标题。

````markdown
---
layout: post
title: 计算平均值
tags: math 数学
date: 2026-10-01
update: 2026-10-13
featured: false
---

* TOC
{:toc}
<!--对于比较长的文章，可以加目录-->

## 基本概念

用简短段落介绍主题。数学变量使用 $n$，函数名和代码表达式使用 `sum`、`len(values)` 等代码格式。

### 公式与推导

行内公式示例：对于 $n$ 个数 $x_1,\ldots,x_n$，其中 $n\ge 1$，平均值为 $\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i$。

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
| 数据个数 $n$ | $3$ |
| 总和 $\sum_{i=1}^{n}x_i$ | $12$ |
| 平均值 $\bar{x}$ | $4$ |
````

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
- `tags`：沿用同目录文章的空格分隔格式，如 `math 数学`。
- `date`：发布日期，使用 `YYYY-MM-DD`，列表按此字段倒序排列。
- `update`：可选，内容更新时填写实际修改日期；不替代原发布日期。
- `featured`：可选，仅精选文章设置为 `true`，普通文章省略或设为 `false`。
- `invisible`：可选，设置为 `true` 可从列表隐藏文章，但不阻止文章页面生成。

示例日期和精选状态仅用于展示格式，新文章应按实际情况填写。公式中直接使用 LaTeX 命令（如 `\frac{a}{b}`、`\sum_{i=1}^{n}`、`\bar{x}`），不要放入反引号代码块；表格单元格中的公式使用行内形式。

Markdown 源文件统一使用 `$...$` 表示行内公式、`$$...$$` 表示独立公式；不要使用 `\(...\)` 或 `\[...\]`，因为 Markdown 转换会将这些分隔符的反斜杠作为转义符移除，导致 MathJax 无法识别。

### Markdown 解析器与行内公式冲突防范

Jekyll 的 Markdown 解析器（kramdown）先于客户端 MathJax 执行，行内公式 `$...$` 中的特殊符号易被误识别为 Markdown 标记：
- **强调与斜体语法（`*`、`_`、`**`）**：同一段落内若出现多次上标星号（如 `$y^*$`）或下标下划线（如 `$x_i \dots x_j$`），易被识别为斜体 `<em>` 或加粗 `<strong>`，切断公式定界符。预防方式：上标星号优先改用语义下标（如 `$y_{\mathrm{main}}$`）或 LaTeX 命令（如 `$y^\ast$`、`$y^\prime$`）；下标下划线密集时可加大花括号分组（如 `$x_{\{i\}}$`）或拆分段落，避免裸符号跨公式配对。
- **表格分隔符（`|`）**：行内公式中的绝对值、范数或条件记号（如 `|a-b|`）会被解析为 Markdown 表格，导致该行被切碎为 `<td>` 单元格。行内公式一律使用 `\vert`、`\lvert ... \rvert`、`\mid`、`\Vert` 代替裸竖线 `|`（独立公式块 `$$...$$` 不受影响）。
- **校验生成产物**：构建成功不代表公式已正确渲染。检查生成 HTML 中是否存在行内公式被切入 `<em>`、`<strong>` 或 `<td>` 标签，并验证 Mermaid 语法。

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
   - 正文中的 Mermaid 图表默认静态居中，小图保持自然尺寸、宽图等比缩小，长图完整展开；点击“调整图表”后原地拖拽、双击或通过按钮缩放，Ctrl/⌘ + 滚轮缩放，普通滚轮仍滚动文章。调整状态可拖动右上角手柄等比例改变显示区域及内部图形，允许超出正文宽度但不超过窗口，后文随高度自动下移；手柄支持方向键调整（Shift 加大步幅）及 Home 恢复正文宽度。工具栏支持完整显示、原始大小、恢复正文宽度与完成。完成或 Esc 停用交互但保留区域大小与当前视图，再次激活继续调整，各图状态独立，页面滚动不复位（不跨刷新保存）。渲染入口在 `_includes/header.html`，查看器逻辑在 `assets/mermaid-viewer.js`，样式在 `assets/main.scss`。
   - 编写大型时序图或流程图时，建议适当分行（`<br/>`）控制单行消息长度，配合缩放交互可获得最佳阅读体验。

### 本地校验基础设施 (`tools/validate_mermaid.py`)
编写或修改包含 Mermaid 图表的文章后，可使用项目内置校验脚本进行快速语法检查：

```bash
# 检查指定文章中的所有 mermaid 图表语法
tools/validate_mermaid.py _drafts/vllm_v1_request_lifecycle.md

# 批量扫描目录
tools/validate_mermaid.py _notes/ _drafts/
```
脚本利用 `agent-browser` 唤起无头浏览器环境并调用官方 `mermaid.parse()` 进行零误差语法检查。

