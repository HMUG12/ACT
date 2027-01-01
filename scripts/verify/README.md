# 渲染验证工具链（Memore-D1 / CP2 · T2.1）

把学生模型的三类代码产出（SVG 生图 / 代码动画 / WebUI）在 Chromium headless 里跑一遍，
按《代码产物验收口径 v1.0-draft》的 4 项 Gate 出**确定性判定**，输出 JSON 报告。

零 GPU：Chromium 走软件光栅（`--disable-gpu`），不做任何模型推理。

---

## 1. 安装

```bash
pip install -r scripts/verify/requirements.txt   # playwright / pillow / numpy
python -m playwright install chromium            # 浏览器二进制，约 150MB，一次性
```

云机（Ubuntu 22 / Python 3.12）如缺系统库：`python -m playwright install-deps chromium`。

自检（不渲染）：

```bash
python scripts/verify/run_verify.py --env-check
```

依赖缺失时不会抛栈，而是返回结构化 JSON 并给出上述修复命令，退出码 2。

---

## 2. 用法

```bash
# 单个产物：渲染 → 4 项 Gate → report.json
python scripts/verify/run_verify.py --input demo.svg  --out out/demo  --frames 12
python scripts/verify/run_verify.py --input page.html --out out/page  --frames 12

# 自测（5 个内置样例，含正例与三类缺陷）
python scripts/verify/run_verify.py --selftest --out out/selftest --frames 6

# 只看依赖 / 看明细 / 要整份 JSON
python scripts/verify/run_verify.py --env-check
python scripts/verify/run_verify.py --input demo.svg --out out/demo --verbose
python scripts/verify/run_verify.py --input demo.svg --out out/demo --json
```

`scripts/verify/verify_render.py` 是**同功能兼容入口**（口径 §2.1 里写的是
`scripts/verify_render.py`；若口径最终冻结为该名字，直接引用它即可）。

常用参数：`--frames`（时间轴采样帧数，默认 12）`--width/--height`（视口，默认 800×600）
`--timeout`（单页超时 ms，默认 15000）`--timeline auto|renderAt|waapi|smil|static`
`--no-seek` `--no-dom` `--settle-ms`。

输出目录结构：

```
out/demo/
  frameA_000.png …   # 第 1 次独立会话（全新 BrowserContext）
  frameB_000.png …   # 第 2 次独立会话，用于帧确定性
  seek_seq_000.png   # 直接到 b
  seek_alt_000.png   # 先 a 再 seek 到 b
  report.json        # 完整报告
```

退出码：`0` 可入训练集 · `1` 有 Gate 不通过或有 aux 告警 · `2` 环境/依赖问题（不是样本质量结论）。

---

## 3. 时间轴契约（产物侧要遵守的接口）

优先级：`renderAt` > CSS/WAAPI 动画 > SMIL > 静态。`--timeline auto` 自动选。

**推荐写法（口径 §2.2/§2.3 要求的确定性时间轴）：**

```js
window.DURATION = 3;            // 可选，总时长（秒）
window.renderAtUnit = 'seconds'; // 可选：'seconds' | 'milliseconds' | 'normalized'
window.renderAt = function (t) { // 纯函数：只依赖 t，不读 Date.now()/Math.random()
  ...
};
window.renderAt(0);
```

- 未声明 `DURATION` 时，`t` 按**归一化进度 0..1** 传入（默认）。
- 声明 `DURATION` 且未写 `renderAtUnit` 时按**秒**传入；`DURATION_MS` → 毫秒。
- 无 `renderAt` 时工具链会自己掌握时间轴：CSS/WAAPI 动画 `pause()` + 设 `currentTime`；
  SMIL 用 `pauseAnimations()` + `setCurrentTime()`（Chrome 的 `document.getAnimations()`
  不返回 SMIL，必须单独探测）。GSAP 场景会暂停 `gsap.ticker` / `gsap.globalTimeline`。
- 三者皆无 → 静态产物，只渲染 1 帧（口径 §2.2 的 S/W 退化形态）。

---

## 4. 判定语义（与口径 §2 一一对应）

| 判定 | 口径 | 判据 | 阈值 |
| ---- | ---- | ---- | ---- |
| `render_success` | §2.1 Gate | 无 pageerror / console.error / requestfailed / 超时，且采样帧非白像素占比 ≥0.5%；多帧仅允许末帧空白，单帧空白判失败 | 零容忍 |
| `frame_determinism` | §2.2 Gate | 两次**独立 BrowserContext** 渲染同一 t，逐像素严格相等 | `diff == 0`，无容差 |
| `seek_consistency` | §2.3 Gate | 直达到 b vs 先 a 再 seek 到 b，diff 比例 | ≤0.1%，通过率 ≥95% |
| `layout_violation` | §2.7 Gate | DOM 通道：bbox 越界（>1px）+ 文本块两两交叠（>较小方面积 10%）；另查隐藏横向溢出与页面级 overflow | 违例数 = 0 |
| `code_complete` | **辅助检查** | 原始输出围栏闭合、SVG/HTML 收尾完整、代码前无中文解说；失败会使 `usable_for_training=False` | 见 `metrics.check_code_complete` |
| `animation_activity` | **非口径**（见 §5） | 源码声明了动画 → 相邻采样帧至少 `ceil(0.8×(n−1))` 对像素不同 | 见 §5 |

阈值全部集中在 `metrics.DEFAULT_THRESHOLDS`，与口径建议值 1:1 映射，终裁后只改这一处。

条件指标（口径 §1）：`render_success` 不通过时，其余 2~7 项记 **N/A**（`passed: null`），
不进分母；失败样本单独统计。

额外细节：
- 透明背景截图按**白底合成**后再比对（否则 `透明` 与 `白色` 会被误判成不同像素）。
- 被内层 `overflow:hidden` / `clip-path` / 嵌套 `<svg>` 裁剪的越界元素记 **informational**
  （口径 §2.7「先求可视裁剪区再判越界」），不判违例；`include_clipped=True` 可提升为违例。
  例外（2027-01-01）：根 `<svg>`（`el.ownerSVGElement`）自身视口**不算**裁剪祖先——越出根
  viewBox/视口的 SVG 元素直接走 `off_canvas` 硬通道，避免 `clipped_off_canvas` 洗白放行。

---

## 5. 口径缺口：`animation_activity` 不是口径里的 Gate（需要终裁）

**发现**：口径现有 4 项 Gate **没有一条能抓到「动画死掉」**。恰恰因为死掉的动画
每帧完全一样 → 帧确定性 diff=0 全过、seek 一致全过、渲染成功全过、无越界。
2026-12-28 POC 记录的那类产物（代码里有 `@keyframes`，画面一动不动）会 4 项全绿。

因此本工具链加了实现级补充判定 `animation_activity`：
- 强信号（`renderAt` / `animation:` / SMIL `<animate>` / GSAP / rAF）→ 要求相邻采样帧有变化；
- 强信号存在但浏览器**没创建任何可驱动时间轴**（动画名拼错、`animation: 3` 缺单位）→ 直接判失败；
- 纯静态产物（无任何强信号）→ `N/A`。

它不是口径 Gate，报告里单列为 `aux_checks`，并且：
`verdict.passed`（口径 4 Gate）与 `verdict.usable_for_training`（额外要求 aux 不告警）**分开写**。
状态值：`pass` / `pass_with_aux_warning` / `fail`。

**建议**：走 CP1 变更单，把该判据登记为「指标 1 渲染成功率的子项」或「指标 4 流畅度 Gate 化」。

---

## 6. 在蒸馏管线里调用（进程内）

```python
import sys; sys.path.insert(0, "scripts/verify")
from run_verify import verify_artifact

rep = verify_artifact("cand.svg", out_dir="out/cand_001", frames=12)
if rep["verdict"]["usable_for_training"]:
    ...  # 成功轨迹入库
```

不抛异常、不打印 stdout；渲染或依赖问题落在 `rep["error_type"]`。

`report.json` 顶层：`gates`（4 项口径）、`aux_checks`、`verdict`、`render`（帧路径/时间轴/错误/耗时）、`config`（含阈值快照，保证可复现）。

---

## 7. 目录结构

```
scripts/verify/
  render.py          headless 渲染 + 确定性时间轴（renderAt/WAAPI/SMIL/static）+ 错误采集 + DOM 采集
  metrics.py         4 项 Gate + aux 的纯函数实现（只依赖 numpy/Pillow，不碰浏览器）
  run_verify.py      CLI 主入口；也导出 verify_artifact() 供管线进程内调用
  verify_render.py   兼容入口（口径 §2.1 引用的路径名）
  requirements.txt   playwright / pillow / numpy
  tests/
    test_metrics.py  29 个纯函数单测（离线可跑，不需要浏览器）
  test_render_svg_scope.py  2 个 SVG 根视口越界回归（需要 playwright+chromium，缺失自动 skip）
    samples/         5 个样例：正例 2、动画死掉 2、越界 1
```

---

## 8. 自测结果（本机实测，Chromium 1260 / Python 3.13）

`python scripts/verify/run_verify.py --selftest --out out/selftest --frames 6`：

| 样例 | 期望 | 实际 | 依据 |
| ---- | ---- | ---- | ---- |
| `good_svg_renderat.svg` | pass | **pass** | 6 帧两两 diff=0；seek 5/5 通过（worst 0.0）；动画活性 5/5 对有变化 |
| `bad_cx_keyframes.svg` | fail_aux | **pass_with_aux_warning** | 4 Gate 全过，`animation_activity` 失败：5 对采样帧 max diff=0px |
| `bad_offcanvas.html` | fail_layout | **fail** | `layout_violation`：越界 1 处（`div.float`，右边缘 982px > 800px，溢出 182px） |
| `good_smil_cx.svg` | pass | **pass** | 时间轴 `smil`（animations=0，smil=1，将 dur 3s）；5 对全部有变化 |
| `bad_invalid_keyframe.svg` | fail_aux | **pass_with_aux_warning** | `animation_activity` 失败：CSSAnimation 对象存在但无有效关键帧，max diff=0px |

`python -m unittest discover -s scripts/verify/tests -p "test_*.py"` → 31 tests OK（29 纯函数 + 2 浏览器回归；无 playwright 时后者 skip）。

---

## 9. 已知局限（不粉饰）

1. **确定性只在"同一环境同一浏览器版本"内成立**。跨机器/跨 Chromium 版本，字体光栅化与
   GPU/软件光栅差异会让 pixel diff 非 0。口径 §2.2 的 `diff=0` 只能在固定镜像内解释，
   换环境必须重跑基线（建议把 Chromium 版本号写进报告，`report.json` 已含 `timeline.probe`）。
2. **pass A / pass B 是两个独立 BrowserContext，不是两次进程重启**。能抓 Date.now/随机种子/
   未预加载资源造成的差异，抓不到「浏览器进程级」状态残留（如字体缓存首次加载差异）。
3. **越界只做 DOM 通道**，视觉通道（OCR 文本框交叠、边缘 2px 截断检测）未实现 —— 口径 §2.7
   的双通道里缺一路，CSS `transform` 后的最终像素态越界可能漏判（DOM 拿到的是含 transform 的
   `getBoundingClientRect`，多数情况够用，但 `clip-path` 复杂形变下不精确）。
4. **重叠检测只看文本节点**（口径如此），图片/图形相互遮挡不判违例。
5. **iframe / shadow DOM 内的元素未遍历**；DOM 采集上限 4000 元素，超限截断。
6. **SVG 经宿主 HTML 内联渲染**：外部资源（外链图片、外部 CSS、`@font-face`）的相对路径会失效，
   外部资源型 SVG 需要额外处理。同时 `<?xml?>`/`DO<!DOCTYPE>` 会被剥离。
7. **时间轴只认 `renderAt` / CSS+WAAPI / SMIL 三种**；纯 `setInterval` 自建时钟驱动的动画
   会被当静态处理（除非产物自己导出 `renderAt`）—— 这正是口径 §2.2 要禁的写法，
   但报告会表现为「静态」而不是「非确定性」，归因时要注意。
8. **视野尺寸固定**（默认 800×600），不随产物 `scrollHeight` 自适应；超长页面底部会被裁掉，
   可能造成"伪越界"。需要时用 `--height` 抬高。
9. **`frame_determinism` 对含 `Date.now()` 的输出只保证统计显著**：如果非确定值恰好落在同一
   像素区间（如仅影响时间文本的末位且被抗锯齿抹平），仍可能漏检少量情况。
10. **`animation_activity` 阈值是启发式**（≥1 对帧有变化即认为"动画在动"）：只判断"动没动"，
    不判断"动得对不对"，后者属于流畅度（§2.4）与审美 rubric 的职责，本工具链未实现。

---

## 10. 两条口径文档修订建议（提请 team-lead / PC 走变更单）

1. **§2.1 脚本路径名**：现文写 `scripts/verify_render.py`，实际实现是 `scripts/verify/` 包
   （`verify_render.py` 已做兼容入口）。建议口径改为引用 `scripts/verify/run_verify.py`。
2. **§2.2 背景事实需更正**：「`cx` 不是可动画 CSS 属性」在 Chromium 里**不成立**（实测
   `@keyframes{0%{cx:50}100%{cx:350}}` 作用在 `<circle>`：`getAnimations()=1`、关键帧 2 帧、
   t=0/0.5/1 的 bbox x 为 50/370/50，unitless 与 px 行为一致）。Qwen3-VL 缺陷的真因需重新定位，
   本次可复现的 4 类失效机制见 `tests/samples/bad_*`。
