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

import os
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
    # 实现级补充判定：动画活性
    "animation_min_moving_pairs": 1,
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
    if frame_paths:
        for p in frame_paths:
            st = blank_stats(p, thresholds["white_level"])
            blank_details.append(st)
            if st["nonwhite_ratio"] < float(thresholds["min_nonwhite_ratio"]):
                reasons.append(
                    f"blank_frame {st['file']} nonwhite_ratio={st['nonwhite_ratio']}"
                )
                break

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
) -> Dict[str, Any]:
    """DOM 通道：元素 bounding box 越界 + 文本块两两重叠。

    ``elements``: render.py 注入 JS 采集的元素列表，每项
        {"tag","text","is_text","rect":[x0,y0,x1,y1],"clipped":bool,"selector":str}
    ``canvas``: {"x0","y0","x1","y1"}（视口/画布在页面坐标系中的矩形）

    ``include_clipped``：被 overflow/clip 裁剪的越界元素默认只记 informational
    （口径 §2.7 明确"先求可视裁剪区再判越界"——视觉上不可见即不算违例）。

    ``horizontal_only``：只查水平越界（x 轴），忽略垂直方向。用于 WebUI 类产物：
    页面在浏览器里垂直方向天然可滚动，页面高度超过视口不是缺陷
    （CP3 实测：1000+px 高的完整页面被 800x600 视口误判越界，通过率仅 11%）。
    """
    tol = float(thresholds["offcanvas_tolerance_px"])
    ov_ratio_th = float(thresholds["overlap_area_ratio"])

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

    violation_count = len(off_canvas) + len(overlaps)
    passed = violation_count == 0
    return _result(
        "layout_violation",
        passed,
        violation_count=violation_count,
        off_canvas_count=len(off_canvas),
        overlap_count=len(overlaps),
        clipped_off_canvas_count=len(clipped_off_canvas),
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
        reasons=[]
        if passed
        else [f"越界 {len(off_canvas)} 处，文本重叠 {len(overlaps)} 处"],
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
    passed = moving >= int(thresholds["animation_min_moving_pairs"])
    return _result(
        "animation_activity",
        passed,
        claim=True,
        pairs=len(diffs),
        moving_pairs=moving,
        max_diff_pixels=max((d["diff_pixels"] or 0) for d in diffs),
        frame_diffs=diffs,
        reasons=[]
        if passed
        else ["所有采样帧像素完全一致：动画声明存在但画面无变化（疑似无效属性/无效关键帧）"],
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
