---
layout: post
title: emacs for myself
tags: ["emacs"]
date: 2023-12-08
---
## 启动
### Emacs server + emacs client
emaclient desktop
https://debbugs.gnu.org/cgi/bugreport.cgi?bug=41719
https://www.reddit.com/r/emacs/comments/ia2yv4/how_can_i_set_wm_class_for_emacs_27/
https://unix.stackexchange.com/questions/521019/specifying-the-wm-class-of-a-program
https://specifications.freedesktop.org/desktop-entry-spec/desktop-entry-spec-latest.html

## 非默认配置
### Clickable text 行为
当用鼠标选择链接的部分字符时，看不到选择区域，选中区域的颜色被链接的高亮显示覆盖。比如在markdown mode，Help mode下

![选中但鼠标不在链接上](../assets/static/emacs_link_region1.png)

下图选中了相同文本，但鼠标在链接上时，根本看不出来被选中的文本是什么。
![选中但鼠标在链接上](../assets/static/emacs_link_region2.png)

Emacs 显示文本时，实际的显示结果会[根据不同的配置合并后显示](https://www.gnu.org/software/emacs/manual/html_node/elisp/Displaying-Faces.html)。
例如markdown 模式下的链接，选中部分文本时，`describe-text-properties`结果为：
```
Text content at position 2286:


There are 2 overlays here:
 From 2241 to 2358
  face                 hl-line
  priority             -50
  window               #<window 5 on ...>
 From 2286 to 2290
  face                 region
  priority             (nil . 100)
  window               #<window 5 on ...>


There are text properties here:
  face                 (highlight-symbol-face markdown-url-face)
  font-lock-multiline  t
  fontified            t
  invisible            markdown-markup
  keymap               [Show]
  mouse-face           markdown-highlight-face
```
跟这个显示结果相关的是：
文本的face和mouse-faces属性分别是文本日常的显示以及鼠标在文本上是的显示。
overlay中定义的face和mouse-face比文本上直接定义的优先级高，多个overlay也根据优先级排序。
所以上面结果最终显示在当前文本上的face和mouse-face分别是`region`和`markdown-highlight-face`

当使用键盘选中区域时，按照`region` face显示，可以看出来选中区域。
但是当用鼠标选中区域时，因为鼠标目前在当前链接位置，会根据mouse-face按照`markdown-highlight-face`显示，这是就没法看出来选中区域了。

> face为`region`的overlay的优先级的值为特殊形式
> <https://www.gnu.org/software/emacs/manual/html_node/elisp/Overlay-Properties.html> 的说明。
> 达到的效果大概是希望选中区域比较大时，选中区域内部还可以显示不同的face。

解决方案：
1. 设置`mouse-highlight`变量为nil，设置后鼠标hover到链接上时，mouse-face不再生效。
2. 设置1后，鼠标hover到链接时没有反馈，可能容易误点。
   - 可以把`mouse-1-click-follows-link`设置为nil，这样只有鼠标中键(mouse-2)点击时才会访问链接。
   - 可以设置链接文本的pointer text-properties，设置为手型。这种方式基本上需要每个mode单独处理，而且mode很可能并没有变量或hook可以设置。比如markdown mode可以修改markdown.el，在相关的位置增加`'pointer 'hand`。
   ```
              ;; Link part (without face)
           (lp (list 'keymap markdown-mode-mouse-map
                     'pointer 'hand
                     'mouse-face 'markdown-highlight-face
                     'font-lock-multiline t
                     'help-echo (if title (concat title "\n" url) url)))
           ;; URL part
           (up (list 'keymap markdown-mode-mouse-map
                     'invisible 'markdown-markup
                     'pointer 'hand
                     'mouse-face 'markdown-highlight-face
                     'font-lock-multiline t))
   ```
[Defining Clickable Text](https://www.gnu.org/software/emacs/manual/html_node/elisp/Clickable-Text.html)
Emacs下很多链接的实现是基于[Button](https://www.gnu.org/software/emacs/manual/html_node/elisp/Buttons.html)的。


## 补全机制
Emacs 中存在三种并行的文本辅助机制，它们服务于不同的目的。

| 机制                      | 典型命令              | 适用场景                                  | 工作原理                                                  | 生态代表           |
|:--------------------------|:----------------------|:------------------------------------------|:----------------------------------------------------------|:-------------------|
| **In-Buffer Completion**  | `completion-at-point` | 编写代码时调用智能补全 (LSP/Tags)。       | **协议驱动** (CAPF)。并发收集所有后端数据，统一展示列表。 | Company, Corfu     |
| **Hippie Expand**         | `hippie-expand`       | 快速文本扩展，无需弹窗 (如补全长单词)。   | **命令序列**。依次尝试函数列表，原地替换文本，循环切换。  | 内置功能           |
| **Minibuffer Completion** | `completing-read`     | 打开文件、切换 Buffer、执行命令 (`M-x`)。 | **读取-补全循环**。在 Minibuffer 区域进行交互。           | Vertico, Ivy, Helm |

- CAPF 和 Hippie-Expand 是两个独立系统。但 `cape` 库可以将 Hippie-expand 的能力 (如 `dabbrev`) 封装成 CAPF 后端。
- CAPF 和 Minibuffer 共享`completion-styles`。

### CAPF
```mermaid
flowchart TD
    A[用户调用<br>completion-at-point] --> B[遍历 completion-at-point-functions 列表]
    B --> C[调用当前capf函数]
    C --> D{检查上下文并返回结果}
    D -- 返回nil<br>（无法补全） --> E[调用列表中的<br>下一个capf函数？]
    E -- 是 --> C
    E -- 否（列表耗尽） --> F[提示<br>“No completion found”]
    D -- 返回非nil<br>（有效补全数据） --> G[将数据传递给<br>补全前端 UI]
    
    subgraph 补全提供商示例
        H[eglot<br>（LSP客户端）] --> C
        I[内置<br>（如 elisp 符号）] --> C
        J[tempel<br>（代码模板）] --> C
    end
    
    subgraph 补全前端
        G --> K[Company Mode]
        G --> L[Corfu<br>（内置补全前端）]
        G --> M[其他...]
    end
```    
Emacs 的现代补全（Code Completion）一般基于 **CAPF (Completion-At-Point Functions)** 协议。这是一个“请求-响应-过滤-渲染”的流水线。
```text
[ 用户输入 ] -> [ Emacs Core (CAPF) ] -> [ 后端 (Eglot/LSP) ] -> [ 过滤层 (Completion Styles) ] -> [ 前端 UI (Corfu/Company) ]
```

### 1.2 各组件在流程中的角色

| 组件/阶段         | 负责者                 | 详细行为描述                                                                                                                                    |
|:------------------|:-----------------------|:------------------------------------------------------------------------------------------------------------------------------------------------|
| **1. 触发与定位** | Emacs Core             | 当触发补全时，Emacs 依据 **Syntax Table** 确定光标前属于同一个“符号”的起始位置（`START`）和结束位置（`END`）。                                  |
| **2. 数据请求**   | 后端 (Eglot)           | Eglot 向 LSP Server 发送请求。**注意：发送的是光标坐标 (URI, Line, Col)**，而不是前缀字符串。Server 依据坐标进行语义分析。                      |
| **3. 数据生成**   | LSP Server             | Pyright/LSP Server 返回语义相关的候选列表（含 Label, SortText, Documentation）。此时列表是**全量且包含语义排序**的。                            |
| **4. 数据标准化** | Eglot/Adapter          | 将 LSP JSON 转换为 Emacs 的 `(START END COLLECTION . PROPS)` 格式。LSP 元数据被封装为字符串的 **Text Properties**（文本属性），附着在字符串上。 |
| **5. 过滤与评分** | **Styles (Orderless)** | Emacs 拿到全量列表，根据 `completion-styles` (如 `orderless`) 对列表进行**过滤**。此阶段会用“匹配度分数”覆盖 LSP 的语义排序。                   |
| **6. 最终排序**   | Transformer/Sort       | 前端 UI (Company/Corfu) 执行最后的排序函数。可能依据字母表、长度或 LSP 权重（`sortText`）进行二次重排。                                         |


`completion-styles` 决定了补全的智能程度和搜索体验。

| 样式          | 描述                                                                             | 示例 (输入 "py pa") | 优点                 | 缺点                      |
|:--------------|:---------------------------------------------------------------------------------|:--------------------|:---------------------|:--------------------------|
| **Basic**     | 严格的前缀匹配或连续子字符串匹配。                                               | 不匹配              | 极快，无干扰。       | 效率低，需精确记忆。      |
| **Orderless** | **组件式乱序匹配**。将输入分解为多个模式，所有模式必须在候选词中出现，顺序不限。 | 匹配 `python_path`  | 灵活，大幅减少按键。 | 默认会打乱 LSP 语义排序。 |
| **Flex**      | 模糊字符匹配 (Fuzzy)。                                                           | 匹配 `pypa`         | 适合拼写记忆模糊时。 | 容易匹配出大量无关结果。  |

## 4\. 客户端与服务端排序的冲突与解决

当客户端启用 `orderless` 或 `company-transformers` 时，会与 LSP Server 的语义排序发生冲突。

  * **冲突的本质**: `orderless` 的评分逻辑（基于用户输入的匹配质量）优先级高于 LSP Server 的 `sortText`（基于语义重要性）。
  * **Company 解决**: 使用 `company-sort-by-backend-importance` Transformer。将其置于自定义排序 Transformer 之后，可以在匹配项内部保留 LSP 的原始顺序。
  * **Corfu 解决**: 通常通过自定义 `corfu-sort-function`，在 `orderless` 完成过滤后，对列表进行二次排序。

## 5\. 现代 Minibuffer 生态：Vertico 与 "Minad" 体系

与传统的 Ivy/Helm 框架不同，Vertico 生态遵循模块化原则，每个包专注于 Emacs 原生功能。

### 5.1 核心组件 (The Vertico Stack)

1.  **Vertico (UI)**: 仅负责 Minibuffer 的垂直列表显示界面。无侵入性，完全基于 Emacs 原生 API。
2.  **Consult (Commands)**: 提供基于 `completing-read` 的高级搜索命令 (例如 `consult-line`, `consult-buffer`)。
3.  **Marginalia (Annotations)**: 为 Minibuffer 的候选项添加丰富的注解信息 (例如显示命令文档、文件权限)。
4.  **Orderless (Filtering)**: 整个体系的“大脑”，为 Vertico 和 Corfu 提供乱序匹配逻辑。
5.  **Embark (Actions)**: 提供对选中的候选项执行动作的功能 ("Context Menu")。

### 5.2 配置迁移要点 (Company/Ivy $$\to$$ Corfu/Vertico)

迁移到现代体系的核心是：

  * **Minibuffer UI**: 将 Ivy/Helm 替换为 **Vertico**。
  * **命令集**: 将 Counsel 替换为 **Consult**。
  * **In-Buffer Backends**: 将 Company 内部后端替换为 **Cape** 提供的适配 CAPF 的函数。
  * **过滤逻辑**: 将 Ivy/Helm 的模糊匹配替换为 **Orderless**。
  
## Programming
### 自动补全
[company-mode](http://company-mode.github.io/)是一个补全框架，设计了模块化frontend和backend接口可以用来对接不同的补全方案。
frontend用来显示与交互，backend用来产生补全的候选词。company本身提供的backend已经基本可以满足需求。

company的后端就是一个函数，company框架通过传递不同的参数实现与后端的交互。
后端函数接收的第一个参数称为命令，根据命令的不同，还可能有更多可选参数。
必须实现的两个command是prefix和candidates。前者返回当前光标处该后端进行补全的prefix，后者返回候选词列表。
需要prefix命令的原因是company框架本身可能会对prefix进行一些预处理，比如prefix长度大于一定阈值才会进行补全。
company框架本身不直接提供prefix，因为不同后端的补全逻辑不同，它的prefix也会不同。


## 日常使用cheatsheet
| forward-list(C-M-n)                             | 向下移动到下一组成对出现的组，如下一个右括号，右引号 |
| backward-list(C-M-p)                            | 向上移动到下一组成对出现的组，如上一个左括号，左引号 |
| rectangle-number-lines(C-x r N)                 | 给选中行插入行号                                     |
| eval-region/eval-buffer/eval-last-sexp(C-x C-e) | 执行选中行/执行当前buffer/光标处的elisp代码          |

## Wish lists
- ivy-switch-buffer 添加projectile文件
  https://emacs.stackexchange.com/questions/62342/can-ivy-switch-buffer-add-the-current-projects-files-via-projectile
  目前不好实现

- 保存的自定义配置 会把所有配置改到custom.el，有些讨论
  https://emacs.stackexchange.com/questions/15069/how-to-not-save-duplicate-information-in-customize
  https://debbugs.gnu.org/cgi/bugreport.cgi?bug=21355 emacs 28 解决，可能可以解决这个而问题。
  https://www.reddit.com/r/emacs/comments/g46sg2/a_solution_to_the_agony_of_customsetvariables_and/
