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
  网格一律用 repeat(auto-fit, minmax(160px, 1fr))，禁止写死多列固定像素宽度；
  长文本加 overflow-wrap: anywhere; 禁止 white-space: nowrap 的长行、禁止把元素用 position:absolute 或 transform 移到容器外。
- 不使用 Math.random() 产生每次刷新不同的内容（页面每次打开渲染结果必须一致）。
输出：只输出 ```html 代码块。"""


# ---------- B 感知 ----------

def b_spatial(frames_desc: str, question: str = "") -> str:
    """B-1 空间感知：渲染截图 → 布局/空间批评"""
    q = question or "请逐帧描述画面中主要元素的位置（左/中/右、上/下），并指出是否存在重叠、越界或构图失衡。"
    return f"""{SYSTEM_RULES}

你正在看一组渲染截图（共 {frames_desc} 张）。
任务：{q}

输出 JSON（严格遵守键名）：
{{"per_frame": [{{"frame": 1, "main_element_position": "...", "issues": ["..."]}}], "summary": "...", "score": 1-5}}
只输出 JSON，不要其他文字。"""


def b_dynamics(n_frames: int) -> str:
    """B-2 动态感知：帧序列 → 节奏/缓动/连贯性批评"""
    return f"""{SYSTEM_RULES}

你正在看一段动画的 {n_frames} 张连续截帧。
任务：判断动作是否连贯、节奏是否合理、有无跳变或突兀。
输出 JSON：
{{"motion": "...", "rhythm": "...", "issues": ["..."], "score": 1-5, "pass": true/false}}
只输出 JSON。"""


def b_aesthetic() -> str:
    """B-3 审美评分：截图 → 分维度 rubric 打分"""
    return f"""{SYSTEM_RULES}

你正在看一张渲染图。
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


TEMPLATES = {
    "A_svg_illustration": a_svg_illustration,
    "A_svg_animation": a_svg_animation,
    "A_webui_page": a_webui_page,
    "B_spatial": b_spatial,
    "B_dynamics": b_dynamics,
    "B_aesthetic": b_aesthetic,
    "C_fix": c_fix,
    "D_plan": d_plan,
    "E_spec": e_spec,
}

# 任务类别 → 模板组
TASK_CLASSES = {
    "A": ["A_svg_illustration", "A_svg_animation", "A_webui_page"],
    "B": ["B_spatial", "B_dynamics", "B_aesthetic"],
    "C": ["C_fix"],
    "D": ["D_plan"],
    "E": ["E_spec"],
}
