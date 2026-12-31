"""metrics.py — 《代码产物验收口径 v1.0》Gate 指标的确定性纯函数实现（CP2 / T2.1）

设计约束：
  1. 全部为**纯函数**：输入为 PNG 路径 / 结构化 dict，输出统一为
     ``{"name": str, "passed": bool | None, "detail": {...}}``；不读写全局状态、不联网。
  2. 依赖仅 numpy + Pillow（CPU），不引入 GPU 库、不依赖浏览器。
  3. 阈值集中在 ``DEFAULT_THRESHOLDS``，与口径文档 §2 的建议值一一对应（1:1 映射，
     便于 CP1 终裁后单点修改；不要在调用点硬编码数字）。
  4. 口径语义：
       指标 1 渲染成功率      §2.1  → check_render_success()
       指标 2 帧确定性        §2.2  → check_frame_determinism()
       指标 3 可 seek 性      §2.3  → check_seek_consistency()
       指标 7 重叠/越界       §2.7  → check_layout_violation()
     另有实现级补充判定（非口径 Gate，见 README「口径缺口」）：
       check_animation_activity() —— 抓「代码里有动画语法但画面一动不动」这一类缺陷
       （Qwen3-VL 的 ``cx`` CSS 动画即此类：确定性指标全过，但动画根本没跑）。

指标 1（渲染成功率）为条件指标：未通过时口径 §1 规定 2~8 记 N/A 不参与分母。
本模块不代劳该"级联置空"决策，由调用方（run_verify.py / 蒸馏管线）按口径 §1 执行。
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # 依赖缺失时给出可执行的修复指引，而不是 ImportError 回溯
    import numpy as np
    from PIL import Image
except ImportError as exc:  # pragma: no cover - 仅在环境缺依赖时触发
    raise ImportError(
        "metrics.py 需要 numpy 与 Pillow：\n"
        "    pip install -r scripts/verify/requirements.txt\n"
        f"（原始错误：{exc}）"
    ) from exc

__all__ = [
    "DEFAULT_THRESHOLDS",
    "load_rgb",
    "blank_stats",
    "pixel_diff",
    "check_render_success",
    "check_frame_determinism",
    "check_seek_consistency",
    "check_layout_violation",
    "check_animation_activity",
    "check_code_complete",
    "value_to_score",
]

# --------------------------------------------------------------------------- #
# 阈值表（= 口径文档 §2 建议值；终裁后只改这里）
# --------------------------------------------------------------------------- #
DEFAULT_THRESHOLDS: Dict[str, Any] = {
    # §2.1 渲染成功率
    "white_level": 250,             # 三通道均 >= 250 记白像素
    "min_nonwhite_ratio": 0.005,    # 非白像素占比 >= 0.5% 才算"有可见画面"
    # §2.2 帧确定性：不设容差（口径明文"无容差"）
    "determinism_max_diff_pixels": 0,
    # §2.3 可 seek 性
    "seek_tolerance_ratio": 0.001,  # 0.1% 抗亚像素舍入抖动
    "seek_min_pass_rate": 0.95,     # 采样对通过率 >= 95%
    # §2.7 重叠/越界
    "overlap_area_ratio": 0.10,     # 交叠面积 > 较小方面积 10% 记违例
    "offcanvas_tolerance_px": 1.0,  # 允许 1px 采样舍入
    # §2.7 隐藏溢出通道：overflow:hidden/auto 容器里 scrollWidth 超过 clientWidth
    "hidden_overflow_tolerance_px": 1.0,
    # 实现级补充判定：动画活性
    # 2026-12-31 修正：原阈值 1 对太松（6 帧里只有 1 对变化也算"有动画"），
    # 改为相邻帧对中至少 80% 发生变化（n 帧 → n-1 对，末态滞留允许 1 对不动）。
    "animation_min_moving_ratio": 0.8,
}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def load_rgb(path: str) -> "np.ndarray":
    """读图并合成到白底 RGB，返回 (H, W, 3) uint8。

    透明区域按白底合成：SVG 产物常用透明背景，若不合成，同一张图
    "透明"与"白色"会被误判成不同像素（帧确定性误杀）或误判成空白。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"帧文件不存在: {path}")
    with Image.open(path) as im:
        im.load()
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.split()[-1])
            return np.asarray(canvas, dtype=np.uint8)
        if im.mode != "RGB":
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
        return np.asarray(im, dtype=np.uint8)


def blank_stats(path: str, white_level: int = DEFAULT_THRESHOLDS["white_level"]) -> Dict[str, Any]:
    """统计非白像素占比，判定画面是否"空白"。"""
    arr = load_rgb(path)
    nonwhite = np.any(arr < int(white_level), axis=2)
    total = int(nonwhite.size)
    count = int(nonwhite.sum())
    ratio = (count / total) if total else 0.0
    return {
        "file": os.path.basename(path),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "total_pixels": total,
        "nonwhite_pixels": count,
        "nonwhite_ratio": round(ratio, 6),
        "blank": ratio <= 0.0,
    }


def pixel_diff(path_a: str, path_b: str) -> Dict[str, Any]:
    """逐像素严格比对（等效 pixelmatch threshold=0 的严格相等）。

    返回 diff_pixels / diff_ratio / max_abs_diff；尺寸不一致直接判不同。
    """
    a = load_rgb(path_a)
    b = load_rgb(path_b)
    if a.shape != b.shape:
        return {
            "a": os.path.basename(path_a),
            "b": os.path.basename(path_b),
            "shape_mismatch": True,
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
            "diff_pixels": None,
            "diff_ratio": 1.0,
            "max_abs_diff": None,
            "identical": False,
        }
    neq = np.any(a != b, axis=2)
    diff_pixels = int(neq.sum())
    total = int(neq.size)
    max_abs = int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()) if total else 0
    return {
        "a": os.path.basename(path_a),
        "b": os.path.basename(path_b),
        "shape_mismatch": False,
        "diff_pixels": diff_pixels,
        "total_pixels": total,
        "diff_ratio": round(diff_pixels / total, 8) if total else 0.0,
        "max_abs_diff": max_abs,
        "identical": diff_pixels == 0,
    }


def _result(name: str, passed: Optional[bool], **detail: Any) -> Dict[str, Any]:
    return {"name": name, "passed": passed, "detail": detail}


# --------------------------------------------------------------------------- #
# 指标 1：渲染成功率（§2.1）【Gate】
# --------------------------------------------------------------------------- #
def check_render_success(
    errors: Mapping[str, Any],
    frame_paths: Sequence[str],
    thresholds: Mapping[str, Any] = DEFAULT_THRESHOLDS,
) -> Dict[str, Any]:
    """渲染无异常 + 在时限内产出可见画面（非空白）。

    ``errors`` 由 render.py 采集，键：page_errors / console_errors /
    request_failures / timeouts / aborted / fatal。
    """
    page_errors = list(errors.get("page_errors") or [])
    console_errors = list(errors.get("console_errors") or [])
    request_failures = list(errors.get("request_failures") or [])
    timeouts = list(errors.get("timeouts") or [])
    fatal = errors.get("fatal") or None
    aborted = bool(errors.get("aborted"))

    reasons: List[str] = []
    if fatal:
        reasons.append(f"fatal: {fatal}")
    if aborted:
        reasons.append("aborted")
    if page_errors:
        reasons.append(f"pageerror x{len(page_errors)}")
    if console_errors:
        reasons.append(f"console.error x{len(console_errors)}")
    if request_failures:
        reasons.append(f"requestfailed x{len(request_failures)}")
    if timeouts:
        reasons.append(f"timeout x{len(timeouts)}")
    if not frame_paths:
        reasons.append("no_frames_produced")

    blank_details: List[Dict[str, Any]] = []
    blank_indices: List[int] = []
    if frame_paths:
        min_ratio = float(thresholds["min_nonwhite_ratio"])
        for i, p in enumerate(frame_paths):
            st = blank_stats(p, thresholds["white_level"])
            st["index"] = i
            blank_details.append(st)
            if st["nonwhite_ratio"] < min_ratio:
                blank_indices.append(i)
        # 多帧产物允许末帧空白（淡出/末态为空是合法设计）；单帧空白页必须失败。
        last_idx = len(frame_paths) - 1
        allow_last_blank = len(frame_paths) > 1
        hard_blank = [i for i in blank_indices if not (allow_last_blank and i == last_idx)]
        for i in hard_blank:
            st = blank_details[i]
            reasons.append(
                f"blank_frame {st['file']} nonwhite_ratio={st['nonwhite_ratio']}"
            )
    last_blank_only = bool(frame_paths) and blank_indices == [len(frame_paths) - 1] and len(frame_paths) > 1

    passed = not reasons
    return _result(
        "render_success",
        passed,
        reasons=reasons,
        frame_count=len(frame_paths),
        page_errors=page_errors[:10],
        console_errors=console_errors[:10],
        request_failures=request_failures[:10],
        timeouts=timeouts[:5],
        fatal=fatal,
        blank_check=blank_details[:5],
        blank_frame_indices=blank_indices,
        last_frame_blank_info=last_blank_only,
        min_nonwhite_ratio=float(thresholds["min_nonwhite_ratio"]),
    )


# --------------------------------------------------------------------------- #
# 指标 2：帧确定性（§2.2）【Gate】
# --------------------------------------------------------------------------- #
def check_frame_determinism(
    frames_a: Sequence[str],
    frames_b: Sequence[str],
    thresholds: Mapping[str, Any] = DEFAULT_THRESHOLDS,
) -> Dict[str, Any]:
    """同一 t 渲染两次，逐像素严格相等（diff == 0，无容差）。

    frames_a / frames_b 为同一批采样点两次独立会话的产物，按索引一一对应。
    """
    max_diff = int(thresholds["determinism_max_diff_pixels"])
    if not frames_a or not frames_b:
        return _result("frame_determinism", False, reasons=["no_frames"], pairs=[])
    if len(frames_a) != len(frames_b):
        return _result(
            "frame_determinism",
            False,
            reasons=[f"pair_count_mismatch {len(frames_a)} vs {len(frames_b)}"],
            pairs=[],
        )

    pairs: List[Dict[str, Any]] = []
    bad = 0
    for i, (a, b) in enumerate(zip(frames_a, frames_b)):
        d = pixel_diff(a, b)
        d["index"] = i
        pairs.append(d)
        if (not d["identical"]) or (d["diff_pixels"] is None) or d["diff_pixels"] > max_diff:
            bad += 1
    passed = bad == 0
    return _result(
        "frame_determinism",
        passed,
        total_pairs=len(pairs),
        failed_pairs=bad,
        max_diff_pixels=max_diff,
        worst_diff_pixels=max((d["diff_pixels"] or 0) for d in pairs) if pairs else 0,
        pairs=pairs,
        reasons=[] if passed else [f"{bad}/{len(pairs)} 采样帧两次渲染不一致"],
    )


# --------------------------------------------------------------------------- #
# 指标 3：可 seek 性（§2.3）【Gate】
# --------------------------------------------------------------------------- #
def check_seek_consistency(
    seq_frames: Sequence[str],
    seek_frames: Sequence[str],
    thresholds: Mapping[str, Any] = DEFAULT_THRESHOLDS,
    points: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """顺播到 b 的画面 vs 先 a 再 seek 到 b 的画面，diff 比例 <= 0.1%。"""
    tol = float(thresholds["seek_tolerance_ratio"])
    min_rate = float(thresholds["seek_min_pass_rate"])
    if not seq_frames or not seek_frames:
        return _result("seek_consistency", None, reasons=["not_applicable_no_timeline"], pairs=[])
    if len(seq_frames) != len(seek_frames):
        return _result(
            "seek_consistency",
            False,
            reasons=[f"pair_count_mismatch {len(seq_frames)} vs {len(seek_frames)}"],
            pairs=[],
        )

    pairs: List[Dict[str, Any]] = []
    ok_pairs = 0
    for i, (a, b) in enumerate(zip(seq_frames, seek_frames)):
        d = pixel_diff(a, b)
        d["index"] = i
        if points and i < len(points):
            d["point"] = dict(points[i])
        ok = (not d["shape_mismatch"]) and d["diff_ratio"] <= tol
        d["within_tolerance"] = bool(ok)
        pairs.append(d)
        ok_pairs += 1 if ok else 0
    pass_rate = ok_pairs / len(pairs) if pairs else 0.0
    passed = pass_rate >= min_rate
    return _result(
        "seek_consistency",
        passed,
        tolerance_ratio=tol,
        min_pass_rate=min_rate,
        total_pairs=len(pairs),
        passed_pairs=ok_pairs,
        pass_rate=round(pass_rate, 4),
        worst_diff_ratio=max((d["diff_ratio"] for d in pairs), default=0.0),
        pairs=pairs,
        reasons=[] if passed else [f"seek 通过率 {pass_rate:.2%} < {min_rate:.0%}"],
    )


# --------------------------------------------------------------------------- #
# 指标 7：重叠/越界检测（§2.7）【Gate】—— DOM 通道
# --------------------------------------------------------------------------- #
def _rect_area(r: Mapping[str, float]) -> float:
    return max(0.0, r["x1"] - r["x0"]) * max(0.0, r["y1"] - r["y0"])


def _intersect(a: Mapping[str, float], b: Mapping[str, float]) -> Optional[Dict[str, float]]:
    x0, y0 = max(a["x0"], b["x0"]), max(a["y0"], b["y0"])
    x1, y1 = min(a["x1"], b["x1"]), min(a["y1"], b["y1"])
    if x1 <= x0 or y1 <= y0:
        return None
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def check_layout_violation(
    elements: Sequence[Mapping[str, Any]],
    canvas: Mapping[str, float],
    thresholds: Mapping[str, Any] = DEFAULT_THRESHOLDS,
    include_clipped: bool = False,
    horizontal_only: bool = False,
    hidden_overflow: Optional[Sequence[Mapping[str, Any]]] = None,
    page_overflow_x: float = 0.0,
) -> Dict[str, Any]:
    """DOM 通道：元素 bounding box 越界 + 文本块两两重叠 + 隐藏横向溢出。

    ``elements``: render.py 注入 JS 采集的元素列表，每项
        {"tag","text","is_text","rect":[x0,y0,x1,y1],"clipped":bool,
         "clip_rect":[x0,y0,x1,y1]|None,"selector":str}
    ``canvas``: {"x0","y0","x1","y1"}（视口/画布在页面坐标系中的矩形）

    ``include_clipped``：被 overflow/clip 裁剪的越界元素默认只记 informational
    （口径 §2.7 明确"先求可视裁剪区再判越界"——视觉上不可见即不算违例）。
    2026-12-31 修正：``clipped`` 只认"最近裁剪祖先实际裁到该元素"，
    html/body 不计入（见 render.py clipScopeOf），避免 overflow:hidden 把溢出洗白。

    ``horizontal_only``：只查水平越界（x 轴），忽略垂直方向。用于 WebUI 类产物：
    页面在浏览器里垂直方向天然可滚动，页面高度超过视口不是缺陷
    （CP3 实测：1000+px 高的完整页面被 800x600 视口误判越界，通过率仅 11%）。

    ``hidden_overflow``：render.py 采集的"容器 overflow-x 裁剪/滚动 + scrollWidth >
    clientWidth"节点列表；``page_overflow_x``：页面级横向溢出像素。
    两者是 2026-12-31 新增的硬通道——214px 的 ``<code>`` 横向溢出正是被
    overflow:hidden 洗成 0 违例的（见 rootcause-memore-d1-2026-12-29.md 第 4 条）。
    """
    tol = float(thresholds["offcanvas_tolerance_px"])
    ov_ratio_th = float(thresholds["overlap_area_ratio"])
    ho_tol = float(thresholds.get("hidden_overflow_tolerance_px", tol))

    norm: List[Dict[str, Any]] = []
    for el in elements:
        r = el.get("rect")
        if not r or len(r) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in r)
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            continue
        item = {
            "tag": el.get("tag", "?"),
            "selector": el.get("selector", ""),
            "text": (el.get("text") or "")[:40],
            "is_text": bool(el.get("is_text")),
            "clipped": bool(el.get("clipped")),
            "rect": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
        }
        item["area"] = _rect_area(item["rect"])
        norm.append(item)

    off_canvas: List[Dict[str, Any]] = []
    clipped_off_canvas: List[Dict[str, Any]] = []
    for it in norm:
        r = it["rect"]
        if horizontal_only:
            over = max(
                canvas["x0"] - r["x0"],
                r["x1"] - canvas["x1"],
            )
        else:
            over = max(
                canvas["x0"] - r["x0"],
                canvas["y0"] - r["y0"],
                r["x1"] - canvas["x1"],
                r["y1"] - canvas["y1"],
            )
        if over > tol:
            rec = {
                "selector": it["selector"],
                "tag": it["tag"],
                "text": it["text"],
                "rect": [round(r["x0"], 1), round(r["y0"], 1), round(r["x1"], 1), round(r["y1"], 1)],
                "overflow_px": round(float(over), 1),
                "clipped": it["clipped"],
            }
            if it["clipped"] and not include_clipped:
                clipped_off_canvas.append(rec)
            else:
                off_canvas.append(rec)

    texts = [it for it in norm if it["is_text"]]
    overlaps: List[Dict[str, Any]] = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i], texts[j]
            inter = _intersect(a["rect"], b["rect"])
            if not inter:
                continue
            area = _rect_area(inter)
            ref = min(a["area"], b["area"])
            if ref <= 0:
                continue
            ratio = area / ref
            if ratio > ov_ratio_th:
                overlaps.append(
                    {
                        "a": {"selector": a["selector"], "text": a["text"]},
                        "b": {"selector": b["selector"], "text": b["text"]},
                        "overlap_area": round(area, 1),
                        "overlap_ratio": round(ratio, 4),
                    }
                )
                if len(overlaps) >= 200:  # 防止病态页面撑爆报告
                    break
        if len(overlaps) >= 200:
            break

    # ---- 隐藏横向溢出通道（overflow:hidden/auto 把 scrollWidth 藏起来） ------ #
    hidden: List[Dict[str, Any]] = []
    for h in hidden_overflow or []:
        if h.get("ellipsis"):
            continue  # text-overflow:ellipsis + nowrap 是有意的省略号截断，不算缺陷
        d = float(h.get("overflow_x") or 0.0)
        if d > ho_tol:
            hidden.append(
                {
                    "selector": h.get("selector", ""),
                    "tag": h.get("tag", "?"),
                    "text": (h.get("text") or "")[:40],
                    "overflow_x": round(d, 1),
                    "overflow_style": h.get("overflow_style", ""),
                }
            )
    page_overflow = float(page_overflow_x or 0.0)
    page_overflow_bad = page_overflow > ho_tol
    if page_overflow_bad:
        hidden.append(
            {
                "selector": "html",
                "tag": "html",
                "text": "页面级横向溢出（doc.scrollWidth > 视口宽）",
                "overflow_x": round(page_overflow, 1),
                "overflow_style": "page",
            }
        )

    violation_count = len(off_canvas) + len(overlaps) + len(hidden)
    passed = violation_count == 0
    return _result(
        "layout_violation",
        passed,
        violation_count=violation_count,
        off_canvas_count=len(off_canvas),
        overlap_count=len(overlaps),
        clipped_off_canvas_count=len(clipped_off_canvas),
        hidden_overflow_count=len(hidden),
        page_overflow_x=round(page_overflow, 1),
        elements_examined=len(norm),
        text_elements=len(texts),
        canvas={
            "x0": canvas["x0"],
            "y0": canvas["y0"],
            "x1": canvas["x1"],
            "y1": canvas["y1"],
        },
        horizontal_only=bool(horizontal_only),
        off_canvas=off_canvas[:20],
        overlaps=overlaps[:20],
        clipped_off_canvas=clipped_off_canvas[:10],
        hidden_overflow=hidden[:20],
        reasons=[]
        if passed
        else [
            f"越界 {len(off_canvas)} 处，文本重叠 {len(overlaps)} 处，"
            f"被裁剪隐藏的横向溢出 {len(hidden)} 处"
        ],
    )


# --------------------------------------------------------------------------- #
# 实现级补充判定：动画活性（非口径 Gate，见 README「口径缺口」）
# --------------------------------------------------------------------------- #
def check_animation_activity(
    frame_paths: Sequence[str],
    claims_animation: bool,
    thresholds: Mapping[str, Any] = DEFAULT_THRESHOLDS,
) -> Dict[str, Any]:
    """代码里有动画语法，那么相邻采样帧必须真的发生变化。

    抓的是"锚点失效但渲染成功"的缺陷类（Qwen3-VL 的 ``cx`` CSS 动画）：
    这类产物帧确定性/可 seek 全过（因为每帧都一样），但动画根本没跑。
    ``claims_animation=False``（纯静态 SVG/HTML）时本项返回 passed=None（N/A）。
    """
    if not claims_animation:
        return _result("animation_activity", None, reasons=["not_applicable_static"], claim=False)
    if len(frame_paths) < 2:
        # 源码声明了动画，但浏览器里一个可驱动的时间轴都没创建出来
        # （如 animation 名拼错 / duration 缺单位 → 动画根本没跑）。
        return _result(
            "animation_activity",
            False,
            claim=True,
            pairs=0,
            moving_pairs=0,
            max_diff_pixels=0,
            frame_diffs=[],
            reasons=[
                "动画声明存在，但浏览器未创建任何可驱动的时间轴（无 renderAt / 无 CSS 动画 / 无 SMIL）"
                "——只有 1 帧可渲染，动画不会播放"
            ],
        )

    diffs: List[Dict[str, Any]] = []
    moving = 0
    for i in range(len(frame_paths) - 1):
        d = pixel_diff(frame_paths[i], frame_paths[i + 1])
        d["pair"] = [i, i + 1]
        diffs.append(d)
        if not d["identical"]:
            moving += 1
    ratio = float(thresholds.get("animation_min_moving_ratio", 0.8))
    need = max(1, int(math.ceil(ratio * len(diffs) - 1e-9)))
    passed = moving >= need
    return _result(
        "animation_activity",
        passed,
        claim=True,
        pairs=len(diffs),
        moving_pairs=moving,
        min_moving_pairs=need,
        min_moving_ratio=ratio,
        max_diff_pixels=max((d["diff_pixels"] or 0) for d in diffs),
        frame_diffs=diffs,
        reasons=[]
        if passed
        else [
            f"相邻帧只有 {moving}/{len(diffs)} 对有变化（要求 >= {need} 对）："
            "动画声明存在但画面几乎不动（疑似无效属性/无效关键帧/末帧滞留）"
        ],
    )


# --------------------------------------------------------------------------- #
# 实现级补充判定：代码完整性（aux，2026-12-31 新增）
# --------------------------------------------------------------------------- #
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_FENCE_RE = re.compile(r"```")


def _html_fragment_balanced(text: str) -> bool:
    """HTML 片段标签是否闭合；用于堵住“外层包壳把截断片段补完整”的绕过。"""
    from html.parser import HTMLParser

    void = {"area", "base", "br", "col", "embed", "hr", "img", "input",
            "link", "meta", "param", "source", "track", "wbr"}

    class P(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.stack = []
            self.bad = False

        def handle_starttag(self, tag, attrs):
            if tag not in void:
                self.stack.append(tag)

        def handle_startendtag(self, tag, attrs):
            return

        def handle_endtag(self, tag):
            if not self.stack or self.stack[-1] != tag:
                self.bad = True
            else:
                self.stack.pop()

    p = P()
    try:
        p.feed(text)
        p.close()
    except Exception:
        return False
    return not p.bad and not p.stack


def check_code_complete(
    source: str,
    raw_output: Optional[str] = None,
    kind: str = "svg",
) -> Dict[str, Any]:
    """产物代码是否"写完整了"——专门抓截断样本（max_tokens 用尽 / 中途停笔）。

    背景（rootcause 第 5 条）：评测 6 题里 6/6 代码围栏未闭合、4/6 中途截断，
    旧验证器全部判 pass 并标 usable_for_training=True；只有这一项能让"写了一半"
    的产物进不了训练集。

    判定（任一命中即 fail）：
      1. 围栏不闭合：``raw_output`` 里 ``` 出现奇数次；
      2. 收尾/结构缺失：SVG 不以 ``</svg>`` 结尾；HTML 原文若含 ``<html>`` 必须以
         ``</html>`` 结尾，若为片段则标签必须闭合（不能被外层包装器补完整）；
      3. 代码前有中文段落：模型先聊天再给代码（``raw_output`` 第一个围栏前有 CJK）。
    ``raw_output`` 为空时只检查已经抽出的 source。
    """
    src = (source or "").strip()
    raw = (raw_output or "").strip()
    reasons: List[str] = []
    info: Dict[str, Any] = {"kind": kind}

    raw_code = ""
    if raw:
        n_fence = len(_FENCE_RE.findall(raw))
        info["fence_count"] = n_fence
        if n_fence % 2 == 1:
            reasons.append(f"代码围栏未闭合（``` 出现 {n_fence} 次）")
        elif n_fence >= 2:
            head = raw.split("```", 1)[0]
            if _CJK_RE.search(head):
                reasons.append("代码块前有中文说明段落（要求只输出代码块）")
            raw_code = raw.split("```")[1].strip()
            first_line, sep, rest = raw_code.partition("\n")
            if sep and first_line.strip().lower() in ("svg", "html", "xml"):
                raw_code = rest.strip()
        else:
            raw_code = raw
    if len(src) < 40:
        reasons.append(f"代码过短（{len(src)} 字符），疑似被截断")

    low = src.lower()
    raw_low = raw_code.lower()
    if kind == "svg":
        if not low.rstrip().endswith("</svg>"):
            reasons.append("SVG 未以 </svg> 结尾（疑似截断）")
        if raw_code and not raw_low.rstrip().endswith("</svg>"):
            reasons.append("SVG 原始输出未以 </svg> 结尾（疑似截断）")
    else:
        has_close = low.rstrip().endswith("</html>")
        info["ends_with_html_close"] = has_close
        check_text = raw_code or src
        check_low = check_text.lower()
        if "<html" in check_low:
            if not check_low.rstrip().endswith("</html>"):
                reasons.append("HTML 原始输出未以 </html> 结尾（疑似截断）")
        elif raw_code:
            if not _html_fragment_balanced(check_text):
                reasons.append("HTML 原始片段标签未闭合（疑似截断）")
        elif not has_close:
            reasons.append("HTML 未以 </html> 结尾（疑似截断）")

    passed = not reasons
    return _result(
        "code_complete",
        passed,
        reasons=reasons,
        chars=len(src),
        raw_chars=len(raw),
        **info,
    )


# --------------------------------------------------------------------------- #
# Score 换算小工具（供 4 项 Gate 之外的 Score 指标落地时复用）
# --------------------------------------------------------------------------- #
def value_to_score(value: float, low: float, high: float) -> float:
    """线性映射到 0~100（低端 0 分、高端 100 分，越界截断）。"""
    if high == low:
        return 0.0
    pct = (float(value) - float(low)) / (float(high) - float(low))
    return round(max(0.0, min(1.0, pct)) * 100.0, 2)
