# 仓库说明

这是一个使用 Jekyll 构建的文档站点。`_notes`、`_readings`、`_cases`、`_scraps` 存放已发布内容，`_drafts` 存放草稿；`org` 存放orgmode源文件，不会被自动构建；`_site` 是生成目录。

## 精选文章

首页（导航中的 `Featured`）仅展示 front matter 中设置了 `featured: true` 的文章；导航中的 `All`（`/all/`）展示全部可见文章，两个列表均按文章日期倒序排列。精选首页不显示额外标识，All 和分类列表中的精选文章在标题后显示「精选」徽标；`invisible: true` 的文档不会出现在列表中。未设置 `featured` 的文章不会被自动精选。顶栏普通页面由 `_config.yml` 中的 `header_pages` 显式指定，仓库说明不加入导航。

## 修改约定

- 新增文章时参考同目录现有文件，保留 YAML front matter 的格式。
- 只修改与任务相关的文件，不要手动修改 `_site`。
- 完成后可运行 `bundle exec jekyll build` 检查站点构建。
