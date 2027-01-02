# 本机最简提示词首页：另一份 AI 评审的逐条核实 + 手工修复版

**日期**：2027-01-02
**对象**：`data/memore-d1/train/local_test/prompt_homepage_v1.html`（本机 8GB 显卡、v2clean 第二轮适配器、3,013 token 生成）
**对方结论**：7.5/10 Demo 级，列出 6 组问题
**核实方法**：Playwright 无头 Chromium 实测（点击 `a.logo`、点击导航、`getBoundingClientRect`、离线拦截请求、多宽度 viewport）

---

## 1. 对方 6 组问题逐条核实

| # | 对方说法 | 核实结果 | 实测证据 |
|---|---|---|---|
| 1 | `href="#"` 的 querySelector('#') 抛异常 | **属实** | 点 logo 得到 `pageerror: Failed to execute 'querySelector' on 'Document': '#' is not a valid selector.`；源码 294 行 logo、365–368 行社交图标都是 `href="#"` |
| 2 | 全局 `p` 样式污染卡片/页脚 | **属实** | `.tech-card p` 计算样式 `margin-bottom: 40px`、`max-width: 600px`（源码 100–107 行是裸 `p {}`） |
| 3 | 折线 `<path>` 没 `d`，靠 CSS `d: path()` | **属实** | 源码 212 行 `d: path(...)`、348 行 `<path class="chart-line" ...>` 无 `d`。现代 Chrome/Safari/FF 均支持 CSS `d`，仅老浏览器有风险（对方表述“老 Firefox”准确） |
| 4 | 锚点滚动被 fixed 导航遮挡 | **属实** | 点「技术栈」后 `#tech` 顶部 = 0，导航底 = 72px → 贴顶被盖 72px；源码无 `scroll-padding-top` |
| 5 | 响应式不完整（卡片挤压、导航变高、中文负字距） | **属实** | 900px 宽四张卡片被挤到 202px 一张（一行四张不换行）；`.tech-stack` 无 `flex-wrap`、无 `max-width`；`h1{letter-spacing:-2px}` 属实 |
| 6 | 可访问性/细节（缺 `<main>`、h1→h3 跳级、无 aria-hidden、无 reduced-motion、CTA 死按钮、中英标题不一致、导航变色 0.9→0.95） | **全部属实** | 逐项 grep/计算核对：无 `<main>`；h1 后直接 h3；`<i>` 裸用；无 `prefers-reduced-motion`；`<button class="cta-btn">` 无任何监听；`<title>未来科技城</title>` vs logo `FutureTech City`；CSS `rgba(...,0.9)` 与 JS 内联 `0.95` 差 5% |

**结论**：对方点出的 6 组问题全部属实，没有误报。

## 2. 对方漏掉 / 说错的问题

1. **“单文件自包含”不成立（对方判断错误）**：第 7 行 `<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/5.15.3/css/all.min.css">`。断网拦截实测：4 个技术图标尺寸变成 **0×0**，图标全部消失（社交图标同理）。这直接违反项目「离线自包含、无外链」要求。
2. **折线图 SVG 溢出卡片**：`.chart-container` 定高 400px + padding 30px，内部 `<svg height="400">`；实测 svg 底边比容器底边多出 **31px**，底部渐变条挂在卡片外面。
3. `body { overflow-x: hidden }` 把横向溢出藏起来了，掩盖了 900px 区间卡片被挤的问题——只看页面不测宽度发现不了。

## 3. 手工修复版（另存，不改动模型原始产物）

文件：`data/memore-d1/train/local_test/prompt_homepage_v1_fixed.html`

| 修复 | 做法 |
|---|---|
| 离线自包含 | 删掉 CDN 外链；8 个图标改成内联 SVG symbol（`<use href="#...">`，stroke/fill 用 currentColor，离线可用） |
| `href="#"` 报错 | 点击处理里 `if (!href || href === '#') return;` 提前返回 |
| `p` 污染 | 全局 `p{}` 收窄为 `.hero-content p`；加 `.tech-card p`、`footer p` 重置 |
| 折线图 | `d` 写回 `<path d="M 50,350 ...">` 属性，去掉 CSS `d:path()`；图表容器改自适应高度 + `svg{width:100%;height:auto}` |
| 锚点遮挡 | `html { scroll-padding-top: 96px }`（≤768px 时 128px） |
| 响应式 | `.tech-stack` 加 `flex-wrap: wrap; gap: 24px; justify-content: center`；`.tech-card{flex:1 1 200px; max-width:260px}`；h1 `letter-spacing: 1px` |
| 可访问性 | 加 `<main>`、区块 `h2`（“核心技术”“行业趋势”）、图标 `aria-hidden="true"`、社交链接 `aria-label`、`@media (prefers-reduced-motion: reduce)` 关闭粒子与过渡、JS 里同样判断 reduced-motion |
| 细节 | CTA 改成 `<a class="cta-btn" href="#tech">`；`<title>未来科技城 · FutureTech City</title>`；导航滚动改 `nav.scrolled` class（背景 0.98 + 阴影） |

### 修复版复测（同一套 Playwright 检查）

- 点 logo + 点导航：**0 条 console/pageerror**；
- 点「技术栈」后 `#tech` 顶部 = **96px** > 导航底 72px → 不被遮挡；
- 宽度 1280 / 1024 / 900 / 768 / 390 下 `scrollWidth == innerWidth`（无横向溢出）；900px 时卡片自动换 2 行，1024 一行 4 张等宽 228px；
- 断网拦截后图标照常显示（内联 SVG）；粒子动画仍 50 个运行，reduced-motion 下自动停。

## 4. 产物

- 修复版 HTML：`data/memore-d1/train/local_test/prompt_homepage_v1_fixed.html`
- 修复版整页截图：`data/memore-d1/train/local_test/fixed_full.png`
- 原始模型产物保持不变：`prompt_homepage_v1.html` / `prompt_homepage_v1.json`
