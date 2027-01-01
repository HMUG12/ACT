# CP5 WebUI 模板 v2：a_webui_page 规格补齐说明

- 日期：2027-01-01
- 对应行动项：2026-12-31 复盘 #7；2026-12-31 宣传页视觉审查 11 条缺陷中「6 条属提示词规格缺口」。
- 修改文件：`scripts/distill/task_templates.py`（仅 `a_webui_page`，签名保持 `(description, style="现代简约", extra="")`）
- 新增文件：`scripts/distill/test_task_templates_webui.py`、`reports/cp5_webui_template_v2.md`
- 未 commit，未改动 `a_svg_animation` 等其它模板。

## 1. 6 条规格缺口 → 模板新增原文片段映射

| # | 2026-12-31 审查中的规格缺口 | a_webui_page 新增原文片段（摘要） | 对应数值断言 |
|---|---|---|---|
| 1 | 导航是裸链接：`.nav` 被 `.container` 包住导致 `space-between` 失效，logo 一行、锚点换到第二行且左对齐；链接全部用强调色 | `1. 顶部导航：nav 高度 64px 为上限（≤64px，推荐 56px）；内部只能有一个 flex 容器（display:flex; justify-content:space-between; align-items:center）... 所有链接单行不换行；导航链接用正文色 #111827，不要用强调色 #2563EB。` | nav 高度 ≤64px；导航链接在同一行；导航文字为 #111827 |
| 2 | 8 张卡片复用同一几何图标，且 svg 未声明 fill/stroke，继承 UA 默认值后被渲染成实心黑靶；use/symbol/defs=0 | `2. 卡片图标：同组每个图标必须形状不同（禁止多张卡片复用同一条 path/d，禁止只用同一个圆、同一个渐变或同一形状）；每个 <svg> 必须显式声明 fill="none" stroke="currentColor" stroke-width: 1.5（或显式 fill="currentColor" stroke="none"）... 尺寸 24x24...` | 卡片图标数 = 不同 path 数；每个图标 svg 有 `stroke` 或 `fill`，且 `stroke-width: 1.5` |
| 3 | `.specs` 使用 2 列 grid，h2 被当成 grid 单元挤占第一格；`dl`/`dd` 默认 margin 未清，dd 有 40px 左缩进，参数项错位换行、末项落单 | `3. 规格/参数表（若用 dl）：必须用 grid 布局，h2 跨全列（grid-column: 1 / -1）；dt 固定宽度且 ≤88px、flex:0 0 88px；清除 dl/dt/dd 默认 margin（dl margin:0；dd margin-left:0）... 4 项参数成对排布，不得让末项落单。` | h2 跨全列；dt ≤88px；dd margin-left:0；dl margin:0 |
| 4 | 认知层 5 张卡落入 `minmax(160px,1fr)` 的 4 列，出现 4+1，末卡右侧留 3 个空格（558px 空洞） | `4. 认知/特性卡片网格（5 张或奇数张）：必须同排一行，如 repeat(5, 1fr) 或 repeat(auto-fit, minmax(120px, 1fr))；不得出现 4+1 掉行或末卡右旁留 3 个空格；800px 视口内不得横向溢出。`（同时把旧配方“网格一律 auto-fit minmax(160px,1fr)”改为“优先…但 5 张必须 repeat(5,1fr)/minmax(120px,1fr)”） | 5 张卡网格只有 1 行；800px 视口无横向滚动 |
| 5 | 各 section 全无 `<h2>`（`hasH2=[F,F,F,T]`）；outputs/cognition/specs 三段零间距；h2 实际字重 700 与规范 600 不符；h1→h3 跳级 | `5. 区块标题与间距：每个 <section> 必须有一个 <h2> 标题，字重 600（不要 700）；相邻 section 之间 margin-top ≥32px，不得零间距把卡片糊成一堵墙；h1→h2→h3 层级不得跳级。` | 每个 section 有 h2；相邻 section margin-top ≥32px；h2 字重 600 |
| 6 | 两个按钮同为 323×43 实心 #2563EB，主次无层级；`button` 无 href/onclick 且页面 script=0，点击无反应 | `6. 按钮：主按钮实心强调色 #2563EB + 白字；次按钮 ghost 样式（透明/白底 + 1px 边框...）；两个按钮必须有主次层级，不得等重；按钮必须可点击：用 <a href="#锚点"> 或带 onclick 的 <button>，不得放没有行为的空 <button>。` | 主按钮 solid #2563EB、次按钮 ghost；所有按钮点击有行为 |

> 说明：旧模板的“网格一律 repeat(auto-fit, minmax(160px, 1fr))”本身在 728px 内容宽下只能排 4 列（160×5+64=864>728），是造成 4+1 的规格自带坑；本次在该配方后追加了奇数张卡的显式覆盖规则。

## 2. 另补 3 条设计细节

| 细节 | 模板新增原文片段（摘要） | 数值断言 |
|---|---|---|
| tag/badge 不再通栏、圆角统一 | `7. 标签/徽章：用 display:inline-block（不要通栏块），圆角 8px，内边距用 4px 8px，不得整行撑满。` | `display:inline-block` 且 `border-radius:8px` |
| 代码块不再靠 pre-wrap 无限撑高 | `8. 代码块：<pre>/<code> 示例必须 ≤3 行且每行 ≤24 字符，或使用 overflow-x:auto 提供内部横向滚动；禁止只靠 white-space: pre-wrap 无限撑高卡片；长属性串（长 xmlns、长 d）不得出现在示例里。` | 代码块 ≤3 行且每行 ≤24 字符，或有 `overflow-x:auto` |
| Hero 示意图限高、SVG text 显式上色 | `9. 首屏 Hero 示意图：内联 SVG 宽度 ≤200px、高度 ≤150px（或与标题文字左右并列），不得独占首屏、不得在文字与按钮之间留 >260px 空带；SVG 内如有 <text>，必须显式写 fill="#111827" stroke="none"，不得继承根节点 fill="none"；图形元素要对齐、连线不得悬空。` | Hero SVG ≤200×150px；`<text>` 有显式 fill 和 `stroke:none` |

## 3. 新增可机检断言清单（模板末尾「交付前自检」）

模板最后新增一段「交付前自检（必须逐条满足，否则视为不通过）」，把约束写成可测项：

1. 顶部导航容器高度 ≤64px（用 `getBoundingClientRect` 量），导航链接同一行、无换行；导航文字 #111827。
2. 同组卡片图标数 = 不同 path 数（无重复）；每个图标 `<svg>` 上有 `stroke="currentColor"` 或 `fill="currentColor"`，且 `stroke-width: 1.5`。
3. 5 张卡片所在网格只有 1 行（同排一行，无 4+1）；800px 视口无横向滚动（`document.scrollWidth ≤ 800`）。
4. 每个 section 都有 h2；相邻 section 的 `margin-top ≥32px`；h2 字重 600。
5. 规格 dl：dt ≤88px，`dd margin-left:0`，`dl margin:0`；h2 跨全列。
6. 主按钮 solid #2563EB、次按钮 ghost；所有按钮点击有行为（锚点跳转或 onclick）。
7. tag/badge `display:inline-block` 且 `border-radius:8px`。
8. 代码块 ≤3 行且每行 ≤24 字符（或 `overflow-x:auto`）；不依赖 pre-wrap 撑高卡片。
9. Hero SVG ≤200px × ≤150px；SVG 内 `<text>` 有显式 fill 和 `stroke:none`。

## 4. 回归测试

```bash
# 1) 语法编译（f-string 与双花括号转义）
python -m py_compile scripts/distill/task_templates.py

# 2) 独立断言脚本（签名、关键约束词、14 个其它模板可调用）
python scripts/distill/test_task_templates_webui.py
```

本次实测：两条命令均退出 0；`test_task_templates_webui.py` 全部 PASS，覆盖：
- `a_webui_page` 可调用、签名仍为 `(description, style="现代简约", extra="")`、无新增必填参数；
- 输出包含 `nav 高度 64`、`#111827`、`stroke-width: 1.5`（或 `stroke-width:1.5`）、`repeat(5`、`h2`、`32px`、`ghost`、`overflow-x`、`200px` 等关键约束词；
- f-string 无语法错误，输出无残留 `{{`/`}}` 或未展开占位符；
- 其余 14 个模板（A_svg_illustration、A_svg_animation、B_spatial、B_dynamics、B_aesthetic、B_self_eval、C_fix、D_plan、E_spec、F_code_impl、F_code_debug、F_code_explain、G_brief_done、G_brief_followup）全部仍可调用；
- `TEMPLATES` 与 `TASK_CLASSES` 注册关系未被破坏。

## 5. 遗留风险

- 模板约束只是提示词层面；9B/QLoRA 模型仍可能不遵守（例如仍省略 `<svg>` 上的 fill/stroke、仍复用同一 path、仍把 5 卡排成 4+1），因此不能只靠 prompt，必须保留验证器/评测兜底。
- 验证器建议补测：`body.scrollWidth` 与元素 `getBoundingClientRect().right`（不能只看 `document.scrollWidth`，`overflow-x:hidden` 会掩盖越界）；`pre.scrollWidth`；导航容器高度；图标不同 path 计数；section 的 h2 数与相邻 `margin-top`。
- `overflow-x:auto` 是允许的代码块内部滚动，验证器需区分「页面级横向溢出」与「代码块内部横向滚动」，避免误判或放过。
- 上一轮 final 与原始 epoch2 的唯一差异是人工追加 `white-space: pre-wrap;`，它把 `body.scrollWidth` 从 1014 压到 800，同时把 SVG 代码块从 98px 撑到 350px、卡片从 405px 撑到 527px；本轮模板用「≤3 行/每行 ≤24 字符 或 overflow-x:auto」替代该补丁，但最终仍需以 Playwright 实测数值验收。
