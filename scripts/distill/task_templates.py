"""Memore-D1 蒸馏管线：五类任务的提示词模板（CP2-T2.2）

五类任务（企划书 §3.1）：
  A 生成  : 需求 → SVG 生图 / 代码动画 / WebUI 代码
  B 感知  : 渲染截图 → 空间问题 / 动态节奏 / 审美评分与批评
  C 修正  : 截图 + 批评 + 旧代码 → 新代码（看帧自修正闭环）
  D 规划  : 需求 → 分镜/空间/时序思维链
  E 理解  : 模糊自然语言需求 → 结构化规格

约定：
- 模板 = 函数(输入参数) -> prompt 字符串
- 输出要求写死在 prompt 里（JSON/代码块标记），便于解析与验证
- 所有模板使用中文提问（目标模型面向中文用户）
"""

# ---------- 通用硬约束（写进每条 prompt 的系统段） ----------

SYSTEM_RULES = """你是 Memore-D1 的代码视觉生成专家。
硬约束（必须遵守）：
1. 只输出代码/JSON，不要输出解释性废话（除非任务明确要求解释）。
2. 动画必须使用**确定性时间轴**：动画时间由参数 t 驱动（如 renderAt(t)），不使用 wall-clock 计时。
3. 代码必须是可运行的完整代码（可直接保存为 .svg/.html 文件）。
4. 不使用外部资源（不引用 CDN、不加载网络图片）。"""


# ---------- A 生成 ----------

def a_svg_illustration(topic: str, style: str = "扁平插画", extra: str = "") -> str:
    """A-1 SVG 生图：文字描述 → SVG 代码"""
    return f"""{SYSTEM_RULES}

任务：生成一个 SVG 插画。
主题：{topic}
风格：{style}
{extra}
要求：画布 400x300（viewBox），只用标准 SVG 元素（rect/circle/path/text/g/defs），不要用外部资源。
输出：直接输出 <svg>...</svg> 完整代码，放在 ```svg 代码块里。"""


def a_svg_animation(description: str, duration: float = 3.0, extra: str = "") -> str:
    """A-2 SVG 代码动画：文字描述 → HTML+SVG+CSS/JS 动画"""
    return f"""{SYSTEM_RULES}

任务：生成一段 SVG 动画，输出**单个 HTML 文件**。
描述：{description}
动画时长：约 {duration} 秒

硬性技术要求（验收必须通过）：
- 提供全局函数 `window.renderAt(t)`：t 为 0..1 的归一化时间，调用后把画面渲染到时刻 t 的状态（可被逐帧截图）。
- 确定性四铁律（违反任何一条都会被逐帧对比判定失败）：
  1. 不读系统时钟：任何地方不得使用 Date.now() / performance.now()；
  2. 不留跨帧状态：每次 renderAt(t) 从空白背景完整重画，上一帧不影响当前帧；
  3. 随机必须种子化：用固定种子的 PRNG（如 mulberry32），严禁 Math.random()；
  4. 资源在首帧前准备好：字体/纹理/预渲染只初始化一次，渲染过程中不回读像素。
- 动画必须由 t 驱动（JS 根据 t 计算 transform/属性），不得使用 CSS animation 的自由播放或 requestAnimationFrame 的 wall-clock。
- 画布固定 400x300，所有元素（含阴影、模糊、描边）完整落在画布内。
- 所有元素内联在 HTML 里，无外部依赖（不引用任何 CDN/网络资源）。

输出：只输出 ```html 代码块。"""


def a_webui_page(description: str, style: str = "现代简约", extra: str = "") -> str:
    """A-3 WebUI 前端：描述 → 单文件 HTML 页面"""
    return f"""{SYSTEM_RULES}

任务：生成一个 WebUI 前端页面（单文件，内联样式与脚本）。
需求：{description}
风格：{style}
{extra}
要求：语义化 HTML + 现代 CSS（flex/grid），响应式；可用少量原生 JS 实现交互。
硬性技术要求（验收必须通过）：
- 单文件自包含：不引用任何外部资源（无 CDN、无网络字体、无外链图片/脚本），图标用内联 SVG 或 Unicode 字符。
- 页面宽度必须适配 800px 视口：严禁出现横向滚动或横向溢出；不要使用超过视口宽度的固定 width，不要把绝对定位元素放到视口外，装饰性溢出元素一律禁止；垂直方向可滚动（内容高于视口不算问题）。
- 防溢出 CSS 配方（直接照抄进 style）：
  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{ width: 100%; max-width: 100%; margin: 0; overflow-x: hidden; }}
  .container {{ width: 100%; max-width: 760px; margin: 0 auto; padding: 16px; }}
  网格优先 repeat(auto-fit, minmax(160px, 1fr))，禁止写死多列固定像素宽度；但 5 张（奇数张）卡片必须用 repeat(5, 1fr) 或 minmax(120px, 1fr) 保证同排一行，不得出现 4+1 掉行；
  长文本加 overflow-wrap: anywhere; 禁止 white-space: nowrap 的长行、禁止把元素用 position:absolute 或 transform 移到容器外。
- 不使用 Math.random() 产生每次刷新不同的内容（页面每次打开渲染结果必须一致）。

版式与组件硬性规格（逐条满足，否则判不通过）：
1. 顶部导航：nav 高度 64px 为上限（≤64px，推荐 56px）；内部只能有一个 flex 容器（display:flex; justify-content:space-between; align-items:center），品牌在左、锚点在右；所有链接单行不换行、无折行；导航链接用正文色 #111827，不要用强调色 #2563EB。
2. 卡片图标：同组每个图标必须形状不同（禁止多张卡片复用同一条 path/d，禁止只用同一个圆、同一个渐变或同一形状）；每个 <svg> 必须显式声明 fill="none" stroke="currentColor" stroke-width: 1.5（或显式 fill="currentColor" stroke="none"），不得依赖浏览器默认 fill/stroke；尺寸 24x24 内联 SVG 或 Unicode 字符均可。
3. 规格/参数表（若用 dl）：必须用 grid 布局，h2 跨全列（grid-column: 1 / -1）；dt 固定宽度且 ≤88px、flex:0 0 88px；清除 dl/dt/dd 默认 margin（dl margin:0；dd margin-left:0），禁止 dd 被默认 40px 缩进挤到换行；4 项参数成对排布，不得让末项落单。
4. 认知/特性卡片网格（5 张或奇数张）：必须同排一行，如 repeat(5, 1fr) 或 repeat(auto-fit, minmax(120px, 1fr))；不得出现 4+1 掉行或末卡右旁留 3 个空格；800px 视口内不得横向溢出。
5. 区块标题与间距：每个 <section> 必须有一个 <h2> 标题，字重 600（不要 700）；相邻 section 之间 margin-top ≥32px，不得零间距把卡片糊成一堵墙；h1→h2→h3 层级不得跳级。
6. 按钮：主按钮实心强调色 #2563EB + 白字；次按钮 ghost 样式（透明/白底 + 1px 边框，文字用 #111827 或 #2563EB）；两个按钮必须有主次层级，不得等重；按钮必须可点击：用 <a href="#锚点"> 或带 onclick 的 <button>，不得放没有行为的空 <button>。
7. 标签/徽章：用 display:inline-block（不要通栏块），圆角 8px，内边距用 4px 8px，不得整行撑满。
8. 代码块：<pre>/<code> 示例必须 ≤3 行且每行 ≤24 字符，或使用 overflow-x:auto 提供内部横向滚动；禁止只靠 white-space: pre-wrap 无限撑高卡片；长属性串（长 xmlns、长 d）不得出现在示例里。
9. 首屏 Hero 示意图：内联 SVG 宽度 ≤200px、高度 ≤150px（或与标题文字左右并列），不得独占首屏、不得在文字与按钮之间留 >260px 空带；SVG 内如有 <text>，必须显式写 fill="#111827" stroke="none"，不得继承根节点 fill="none"；图形元素要对齐、连线不得悬空。

交付前自检（必须逐条满足，否则视为不通过）：
- [ ] 顶部导航容器高度 ≤64px（用 getBoundingClientRect 量），导航链接在同一行、无换行；导航文字为 #111827。
- [ ] 同组卡片图标数 = 不同 path 数（无重复），每个图标 <svg> 上都有 stroke="currentColor" 或 fill="currentColor"，且 stroke-width: 1.5。
- [ ] 5 张卡片所在网格只有 1 行（同排一行，无 4+1）；800px 视口无横向滚动（document.scrollWidth ≤ 800）。
- [ ] 每个 section 都有 h2；相邻 section 的 margin-top ≥32px；h2 字重 600。
- [ ] 规格 dl：dt ≤88px，dd margin-left:0，dl margin:0；h2 跨全列。
- [ ] 主按钮 solid #2563EB、次按钮 ghost；所有按钮点击有行为（锚点跳转或 onclick）。
- [ ] tag/badge display:inline-block 且 border-radius:8px。
- [ ] 代码块 ≤3 行且每行 ≤24 字符（或 overflow-x:auto）；不依赖 pre-wrap 撑高卡片。
- [ ] Hero SVG ≤200px × ≤150px；SVG 内 <text> 有显式 fill 和 stroke:none。
输出：只输出 ```html 代码块。"""


# ---------- B 感知 ----------

def b_spatial(frames_desc: str, question: str = "") -> str:
    """B-1 空间感知：渲染截图 → 布局/空间批评"""
    q = question or "请逐帧描述画面中主要元素的位置（左/中/右、上/下），并指出是否存在重叠、越界或构图失衡。"
    return f"""{SYSTEM_RULES}

你正在看一组渲染截图（共 {frames_desc} 张）。
证据边界：只描述截图中实际可见的内容；不确定就写“无法从截帧确认”。禁止编造隐藏参数、精确角度/坐标/速度读数或图外文字；需要推断时明确写“推测”，不要把推测当观测。
任务：{q}

输出 JSON（严格遵守键名）：
{{"per_frame": [{{"frame": 1, "main_element_position": "...", "issues": ["..."]}}], "summary": "...", "score": 1-5}}
只输出 JSON，不要其他文字。"""


def b_dynamics(n_frames: int) -> str:
    """B-2 动态感知：帧序列 → 节奏/缓动/连贯性批评"""
    return f"""{SYSTEM_RULES}

你正在看一段动画的 {n_frames} 张连续截帧。
证据边界：只依据可见画面判断；截帧间隔和隐藏代码不可见时，不得声称看到精确角度、速度、缓动函数或参数。禁止编造读数；无法确认的写“无法从截帧确认”。不要把视觉上“变化平顺”直接等同于“匀速”。
任务：判断动作是否连贯、节奏是否合理、有无跳变或突兀。
输出 JSON：
{{"motion": "...", "rhythm": "...", "issues": ["..."], "score": 1-5, "pass": true/false}}
只输出 JSON。"""


def b_aesthetic() -> str:
    """B-3 审美评分：截图 → 分维度 rubric 打分"""
    return f"""{SYSTEM_RULES}

你正在看一张渲染图。
证据边界：只评价截图中实际可见的内容，理由和 evidence 必须能指向画面；禁止编造图外文字、交互状态或隐藏参数，不确定就明确说不确定。
任务：按四个维度打分（1-5 分，1 最差 5 最好），并给一句理由：
- 构图（COMP）：布局是否平衡、层次是否清晰
- 色彩（COLR）：配色是否协调、对比是否合理
- 动效节奏（MOTION）：动画节奏是否舒适（静态图则填 null）
- 信息层级（HIER）：文字/元素主次是否分明

输出 JSON：
{{"scores": {{"COMP": 1-5, "COLR": 1-5, "MOTION": 1-5|null, "HIER": 1-5}}, "reasons": {{"COMP": "...", "COLR": "...", "MOTION": "...", "HIER": "..."}}, "overall": 1-5, "evidence": ["..."]}}
只输出 JSON。"""


# ---------- C 修正 ----------

def c_fix(old_code: str, critique: str) -> str:
    """C 修正：旧代码 + 批评 → 新代码"""
    return f"""{SYSTEM_RULES}

你之前生成了一段代码，但渲染结果有问题。下面是旧代码和批评意见。
请根据批评修复它，输出**完整的新代码**（不是 diff）。

【旧代码】
{old_code}

【批评意见】
{critique}

要求：修复批评中指出的问题，同时不要破坏原本正确的部分。
输出：只输出 ```<语言> 代码块（与旧代码同语言：svg/html）。"""


# ---------- D 规划 ----------

def d_plan(requirement: str) -> str:
    """D 规划：需求 → 分镜/空间/时序思维链"""
    return f"""{SYSTEM_RULES}

任务：为下面的需求做一个完整的制作规划（先思考再产出）。
需求：{requirement}

请按以下顺序输出规划：
1. 分镜：共几个镜头/画面，每个画面的内容
2. 空间：每个镜头的构图与元素布局（坐标/层级）
3. 时序：动画的时间节点（0s/1s/2s… 各发生什么）
4. 实现要点：需要哪些 SVG 元素/技术手段

输出格式：先输出你的思考过程，最后输出 JSON：
{{"shots": [...], "layout": [...], "timeline": [...], "tricks": [...]}}"""


# ---------- E 理解 ----------

def e_spec(vague_request: str) -> str:
    """E 理解：模糊需求 → 结构化规格"""
    return f"""{SYSTEM_RULES}

用户的模糊需求：{vague_request}

请把它拆解成开发可用的结构化规格，输出 JSON：
{{
  "subject": "主题/题材",
  "style": "风格（扁平/国风/二次元/Q版/科普…）",
  "format": "svg | html | html+animation",
  "size": "画布尺寸",
  "constraints": ["硬约束"],
  "deliverable": "最终交付物描述",
  "questions_to_confirm": ["仍需向用户确认的点（没有则空数组）"]
}}
只输出 JSON。"""


# ---------- B 自评（RSI 闭环，CP5） ----------

def b_self_eval(code: str, prompt: str = "", observations: str = "") -> str:
    """B-4 自评（RSI）：看代码 + 渲染观测 → 预测 Gate 结果 + 评分 + 最该改的一处。

    与 b_spatial/b_dynamics/b_aesthetic 的区别：自评的目标是**校准**——
    输出与渲染验证器（machine truth）逐项对齐，供「老师评自评」时找偏差。

    2026-12-31 修正：原签名 ``b_self_eval()`` 没有任何入参，纯文本调用时模型
    根本看不到要评的东西（实测：回复「未包含任何可渲染的代码，无从验证」，
    输出不可用）。现要求把产物代码（以及可选的原始需求/渲染观测）拼进 prompt，
    保证纯文本老师（如 DeepSeek）也能产出可对齐的 JSON 自评。代码展示上限 60000 字符，
    超出时明确标注“展示截断”，避免把节选误判成原产物截断。
    """
    parts = [SYSTEM_RULES, "", "下面是你自己生成的产物，请对照验收标准做自评。"]
    if prompt:
        parts.append(f"\n【原始需求】\n{prompt.strip()[:600]}")
    code_shown = code.strip()[:60000]
    trunc_note = ("\n注意：下方代码仅为前 60000 字符的节选，末尾截断是展示截断，不代表原产物不完整；"
                  "请把因节选而无法确认的项填 null，不要据此判原产物失败。") if len(code.strip()) > 60000 else ""
    parts.append(f"\n【产物代码】\n```\n{code_shown}\n```{trunc_note}")
    if observations:
        parts.append(f"\n【渲染观测（验证器只给现象、不给结论）】\n{observations.strip()[:800]}")
    parts.append("""
请按验收标准逐项判断（每项 true=通过 / false=不通过），并给出理由：
1. render_success：能否正常渲染出画面（非空白、无报错）
2. frame_determinism：动效是否确定（同样的 t 每次得到同一画面；静态图填 null）
3. seek_consistency：seek 到同一时刻的画面是否一致（静态图填 null）
4. layout_violation：是否存在元素越界（横向溢出）或文本块重叠
5. code_complete：代码是否完整（闭合标签、结尾合法、无截断）

再给：整体 1-5 分（1 最差 5 最好）、一句最关键的批评、最该优先改的 1 处（位置 + 原因）。

输出 JSON（严格遵守键名）：
{"gates": {"render_success": true, "frame_determinism": true, "seek_consistency": null, "layout_violation": true, "code_complete": true},
  "score": 1-5, "critique": "...", "top_fix": {"where": "...", "why": "..."}}
只输出 JSON，不要其他文字。""")
    return "\n".join(parts)


# ---------- F 代码能力（CP5） ----------

def f_code_impl(spec: str, signature: str = "", tests: str = "") -> str:
    """F-1 代码实现：功能规格 → 可执行 JS 函数（可单测）"""
    tests_block = ("行为要求 / 边界用例：\n" + tests) if tests else ""
    return f"""{SYSTEM_RULES}

任务：用原生 JavaScript 实现下面这个小函数（浏览器与 Node 均可运行）。
规格：{spec}
{("函数签名（必须与之一致）：" + signature) if signature else ""}
{tests_block}
要求：
- 纯函数（除非规格要求操作 DOM），不依赖任何外部库；
- 不使用 Math.random() / Date.now()（除非规格允许）；
- 输入非法时按规格给默认行为，不抛未捕获异常。
输出：只输出 ```js 代码块。"""


def f_code_debug(code: str, symptom: str) -> str:
    """F-2 代码调试：带 bug 的代码 + 症状 → 修好的完整代码"""
    return f"""{SYSTEM_RULES}

下面的代码有一个 bug：
【代码】
{code}

【症状】
{symptom}

任务：定位并修复 bug，输出**完整**的修复后代码（不是 diff），并只附一行根因说明。
输出：先 ```js 代码块，然后一行 `根因：...`。"""


def f_code_explain(code: str, question: str = "这段代码做了什么？") -> str:
    """F-3 代码理解：代码 → 结构化解释"""
    return f"""{SYSTEM_RULES}

【代码】
{code}

问题：{question}
请输出 JSON，键名固定为 purpose / steps / outputs / gotchas，值必须是根据上面代码写出的**真实内容**（禁止照抄格式说明文字）：
{{"purpose": "<用一句话真实概括这段代码的作用>", "steps": ["<步骤1>", "<步骤2>"], "outputs": "<根据代码逻辑推出一个真实输入及对应输出>", "gotchas": ["<这段代码里真实存在的易错点>"]}}
只输出 JSON。"""


# ---------- G 回复风格（精简发言 / 按需展开，CP5） ----------

def g_brief_done(done_summary: str) -> str:
    """G-1 完成回执：任务完成后只回一句，不展开过程"""
    return f"""{SYSTEM_RULES}

系统状态：你刚为用户完成了下面这件事（内部摘要，用户看不到）：{done_summary}

请给用户一句简短回执（不超过 25 个字），不描述过程、不贴代码、不列改动清单，
并告知可追问细节（措辞如「已完成，需要细节可以问我」）。
输出：只输出这句回执，不要引号、不要 JSON。"""


def g_brief_followup(detail: str, question: str = "你改了什么？") -> str:
    """G-2 按需展开：用户追问时才给细节，一句话说清"""
    return f"""{SYSTEM_RULES}

用户追问：{question}
内部事实：{detail}

请用不超过 40 个字、一句话回答（不要列长清单、不要复述无关背景）。
输出：只输出这一句回答。"""


TEMPLATES = {
    "A_svg_illustration": a_svg_illustration,
    "A_svg_animation": a_svg_animation,
    "A_webui_page": a_webui_page,
    "B_spatial": b_spatial,
    "B_dynamics": b_dynamics,
    "B_aesthetic": b_aesthetic,
    "B_self_eval": b_self_eval,
    "C_fix": c_fix,
    "D_plan": d_plan,
    "E_spec": e_spec,
    "F_code_impl": f_code_impl,
    "F_code_debug": f_code_debug,
    "F_code_explain": f_code_explain,
    "G_brief_done": g_brief_done,
    "G_brief_followup": g_brief_followup,
}

# 任务类别 → 模板组
TASK_CLASSES = {
    "A": ["A_svg_illustration", "A_svg_animation", "A_webui_page"],
    "B": ["B_spatial", "B_dynamics", "B_aesthetic", "B_self_eval"],
    "C": ["C_fix"],
    "D": ["D_plan"],
    "E": ["E_spec"],
    "F": ["F_code_impl", "F_code_debug", "F_code_explain"],
    "G": ["G_brief_done", "G_brief_followup"],
}
