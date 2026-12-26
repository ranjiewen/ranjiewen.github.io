# Ranjiewen 的技术笔记

**[访问网站 https://ranjiewen.github.io/](https://ranjiewen.github.io/)** · [文章归档](https://ranjiewen.github.io/archives/)

用 Astro 和 Starlight 搭建的个人技术博客，记录大模型推理、算子优化、昇腾 NPU 和工程实践。

## 本地预览

在仓库根目录运行以下命令，然后打开终端显示的本地地址。

```bash
npm ci
npm run dev
```

## 更新文章

在 [src/content/docs](src/content/docs/) 的对应分类下新增 Markdown 文件。已有分类的侧边栏会自动收录文章。如需在首页或归档展示，请同步更新 [index.md](src/content/docs/index.md) 和 [archives.md](src/content/docs/archives.md)。

## 构建与发布

运行 `npm run build` 生成 `dist/`，再用 `npm run preview` 检查构建结果。

`main` 保存源码，GitHub Pages 从 `gh-pages` 分支根目录发布。当前提交到 `main` 后还需将 `dist/` 中的内容发布到 `gh-pages`，并保留根目录的 `.nojekyll`。
