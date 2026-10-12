# 仓库说明

这是一个使用 Jekyll 构建的文档站点。`_notes`、`_readings`、`_cases`、`_scraps` 存放已发布内容，`_drafts` 存放草稿；`org` 存放orgmode源文件，不会被自动构建；`_site` 是生成目录。

## 修改约定

- 新增文章时参考同目录现有文件，保留 YAML front matter 的格式。
- 只修改与任务相关的文件，不要手动修改 `_site`。
- 完成后可运行 `bundle exec jekyll build` 检查站点构建。
