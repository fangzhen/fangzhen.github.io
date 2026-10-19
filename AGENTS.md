# 仓库说明

这是一个使用 Jekyll 构建的文档站点。`_notes`、`_readings`、`_cases`、`_scraps` 存放已发布内容，`_drafts` 存放草稿；`org` 存放orgmode源文件，不会被自动构建；`_site` 是生成目录。

完成后可运行 `bundle exec jekyll build` 检查站点构建。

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
