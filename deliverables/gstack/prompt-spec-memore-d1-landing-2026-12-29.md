# Memore-D1（绘思）宣传页 — 优化后生成 Prompt 规格

> 目标模型：GLM-4.6V-Flash（9B，QLoRA 迷你首训 epoch2）
> 验收条件：800×600 视口、本地离线渲染、无外网资源、max_new_tokens=1400、4-Gate 渲染验证器
> 用途：可直接复制以下整段 prompt 喂给模型，一次产出完整单文件 HTML

---

## 1. 优化后的完整 Prompt

```text
任务：生成一个 WebUI 前端页面（宣传页，单文件，内联样式与脚本）。
主题：Memore-D1（绘思）——面向 8GB 显存部署的纯代码视觉生成小模型，开源基座为 GLM-4.6V-Flash；直接输出可运行的纯代码视觉产物，并强化认知层能力。
风格定位：克制的技术产品发布页（不是消费级营销页）。大白底、细边框、单一强调色、清晰留白、等宽代码片段点缀；禁止浮夸渐变、霓虹光效、玻璃拟态、大阴影、装饰性粒子与 emoji。

页面内容（严格按此顺序，只写给定事实，不要编造基准分数、参数量、下载量、价格或外部链接）：
1. 顶部导航：左侧「Memore-D1 / 绘思」纯文字标识；右侧两个页内锚点「三类产出」「技术规格」。不放下拉菜单或站外按钮。
2. Hero 首屏（在 800×600 视口内必须完整看到标题、主张与主按钮）：小标签「8GB 显存 · 纯代码视觉生成」；主标题「Memore-D1（绘思）」；一句副标题「小模型直接输出可运行的视觉代码」；一句说明「面向 8GB 显存部署，基于开源基座 GLM-4.6V-Flash，产出 SVG、确定性动画与 WebUI 代码」；两个按钮「查看三类产出」「技术规格」；右侧或下方一个纯内联 SVG 示意图（viewBox 不超过 320×240，不超过 10 个图形元素，用 rect/path/circle/text 表达「代码 → 视觉」流程）。
3. 「三类纯代码产出」区块：3 张等高卡片，auto-fit 网格。① SVG / 矢量插画——可直接渲染的矢量图形；② 确定性时间轴代码动画——提供 window.renderAt(t)，画面完全由 t 驱动；③ WebUI 前端页面——单文件语义化 HTML + 现代 CSS。每张卡片含一个 24×24 线性内联 SVG 图标、标题、1–2 行说明、一行等宽代码片段（如 <svg>、renderAt(t)、<section>）。
4. 「强化认知层」区块：5 张紧凑小卡（auto-fit 网格），标题依次为「空间感知」「动态感知」「行为理解」「审美」「语言理解」，每张配一句不超过 18 字的说明与一个统一风格线性内联 SVG 图标。
5. 「技术规格」区块：用两列定义列表或简洁表格列出 4 项——开源基座：GLM-4.6V-Flash；部署门槛：8GB 显存；输出形态：纯代码（SVG / 动画 / WebUI）；确定性：renderAt(t) 时间轴驱动、无外部依赖。
6. 页脚：一行「Memore-D1（绘思）· 基于 GLM-4.6V-Flash 开源基座」，不加社交链接。

视觉与排版规格：
- 配色（受限色板，只用这 6 个色值）：背景 #F7F8FA，卡片 #FFFFFF，主文字 #111827，次要文字 #4B5563，细边框 #E5E7EB，强调色 #2563EB（仅用于主按钮、小标签与关键细线）。
- 字体：正文与标题用系统字体栈 -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif；代码片段用 ui-monospace, SFMono-Regular, Consolas, monospace。
- 字号层级：h1 36px / 1.2 / 700，h2 22px / 1.3 / 600，卡片标题 15px / 1.4 / 600，正文 14px / 1.6 / 400，标签与代码 12px / 1.5 / 500。
- 间距基数 8px（8/16/24/32/48/64）；圆角统一 8px；边框 1px solid #E5E7EB；阴影最多 0 1px 2px rgba(17,24,39,.04)，尽量用边框代替阴影。
- 语义化结构：header / main / section / article / h1-h3 / dl / footer；链接与按钮有清晰焦点态；图标统一 stroke="currentColor"、stroke-width="1.5"、fill="none" 的线性内联 SVG，尺寸 24×24；所有图标在 body 顶部用一组 <symbol> 定义一次，卡片内用 <svg><use href="#图标id"></use></svg> 引用，避免重复代码。
- 复用 CSS class，不逐元素堆内联样式；代码紧凑完整，约 180–260 行，标签全部闭合。

硬性技术要求（验收必须通过）：
- 单文件自包含、离线可渲染：不引用任何外部资源（无 CDN、无 @import、无网络字体、无外链图片/脚本/iframe，SVG 内不得用 <image href>）；所有图标与示意图用内联 SVG；不需要 JavaScript，若写 JS 则禁用 Math.random()、Date.now()、performance.now()、requestAnimationFrame，保证每次渲染完全一致。
- 适配 800×600 视口：严禁出现横向溢出或横向滚动（允许纵向滚动）；不要使用 100vw 或超过 760px 的固定宽度、不要用 calc(100% + ...) 或负边距、不要把绝对定位/transform 元素移到容器外、不要放装饰性背景光斑；文本块不得重叠。
- 防溢出 CSS 配方（直接照抄进 style）：
  *, *::before, *::after { box-sizing: border-box; }
  html, body { width: 100%; max-width: 100%; margin: 0; overflow-x: hidden; }
  .container { width: 100%; max-width: 760px; margin: 0 auto; padding: 16px; }
  网格一律用 repeat(auto-fit, minmax(160px, 1fr))，禁止写死多列固定像素宽度；
  长文本加 overflow-wrap: anywhere; 禁止 white-space: nowrap 的长行、禁止把元素用 position:absolute 或 transform 移到容器外。
- 只输出 ```html 代码块，代码块内为完整 <!DOCTYPE html> 文档（含 <html lang="zh-CN">、<meta charset="utf-8">、<meta name="viewport" content="width=device-width, initial-scale=1">、<style> 与 <body>）；代码块外不输出任何解释、标题或 Markdown 文字。
```

---

## 2. 设计说明（300 字以内）

关键优化：① 把模糊需求拆成固定区块、文案锚点与精确配色/字号/间距规格，压缩 9B 模型自由发挥空间，避免结构混乱与生成截断；② 逐字复用首训数据中的「防溢出 CSS 配方」与「只输出 ```html 代码块」格式，命中 LoRA 已学到的分布，直接对治基座 0/6 的 layout_violation；③ 针对 800×600 离线验收补上 100vw 陷阱、禁外链、禁 Math.random/系统时钟、SVG symbol 复用与首屏可见要求，规避白屏、横向越界与渲染不一致；④ 禁止编造指标，保证内容真实可交付。四道 Gate（渲染成功/确定性/无越界/无重叠）因此更易一次通过。
