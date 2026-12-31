"""run_verify.py — 渲染验证 CLI 入口（CP2 / T2.1）

一条命令跑完：渲染（render.py）→ 4 项口径 Gate 指标（metrics.py）→ JSON 报告。

用法：
    python scripts/verify/run_verify.py --input demo.svg --out out/demo --frames 12
    python scripts/verify/run_verify.py --input page.html --out out/page --frames 12
    python scripts/verify/run_verify.py --env-check          # 只查依赖，不渲染
    python scripts/verify/run_verify.py --selftest           # 跑 4 个内置样例

退出码：0 = 口径 4 项 Gate 全过且无 aux 告警（可入训练集）；
       1 = 有 Gate 不通过 / 有 aux 告警（不建议入训练集）；
       2 = 环境或依赖问题（渲染根本没跑起来，不能当作样本质量结论）。

被蒸馏管线调用时请用 ``verify_artifact()``（进程内函数，返回 dict，不写 stdout）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import metrics as M  # noqa: E402
import render as R  # noqa: E402

REPORT_VERSION = "1.0.0"

GATE_ORDER = [
    "render_success",
    "frame_determinism",
    "seek_consistency",
    "layout_violation",
]
AUX_ORDER = ["animation_activity", "code_complete"]


# --------------------------------------------------------------------------- #
# 依赖自检
# --------------------------------------------------------------------------- #
def _dependency_error_payload(env: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    env = env or R.check_environment()
    missing = []
    if not env.get("playwright"):
        missing.append("playwright")
    if not env.get("chromium"):
        missing.append("chromium(browser binary)")
    if not env.get("pillow"):
        missing.append("pillow")
    if not env.get("numpy"):
        missing.append("numpy")
    hint = []
    if "playwright" in missing or "pillow" in missing or "numpy" in missing:
        hint.append("pip install -r scripts/verify/requirements.txt")
    if "chromium(browser binary)" in missing:
        hint.append("python -m playwright install chromium")
    return {
        "ok": False,
        "error_type": "dependency_missing",
        "error": "缺少依赖: " + ", ".join(missing),
        "fix": hint,
        "environment": env,
    }


# --------------------------------------------------------------------------- #
# 核心：对单个产物跑完整验证
# --------------------------------------------------------------------------- #
def verify_artifact(
    input_path: str,
    out_dir: str,
    frames: int = 12,
    width: int = 800,
    height: int = 600,
    timeout_ms: int = R.DEFAULT_TIMEOUT_MS,
    timeline: str = "auto",
    settle_ms: int = 0,
    do_seek: bool = True,
    collect_dom: bool = True,
    layout_horizontal_only: bool = False,
    thresholds: Optional[Dict[str, Any]] = None,
    write_report: bool = True,
    raw_output: Optional[str] = None,
) -> Dict[str, Any]:
    """渲染 + 4 项 Gate 判定，返回报告 dict。不抛异常（渲染/依赖问题都进 error 字段）。

    ``layout_horizontal_only``：layout_violation 只查水平越界（WebUI 类产物专用——
    页面垂直方向可滚动，高于视口不是缺陷）。2026-12-31 修正：只对 kind=html 生效，
    SVG 产物即使传 True 也按四边判（SVG 画布是固定视口，没有"垂直可滚动"一说）。

    ``raw_output``：模型原始输出（含 ``` 围栏/前后说明文字）。给了它，aux
    ``code_complete`` 才能查「围栏闭合 / 代码前是否夹着中文段落」；不给则只查
    产物文件自身的收尾标签。
    """
    th = dict(M.DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    # 防御：相对路径一律转绝对（render.py 内部也做了一次，这里再兜一层，
    # 避免 file:// URI 转换处抛 ValueError 被吞成 "no_frames_produced"）
    input_path = os.path.abspath(input_path)
    out_dir = os.path.abspath(out_dir)

    report: Dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "input": os.path.abspath(input_path),
        "out_dir": os.path.abspath(out_dir),
        "config": {
            "frames": frames,
            "width": width,
            "height": height,
            "timeout_ms": timeout_ms,
            "timeline": timeline,
            "settle_ms": settle_ms,
            "seek": do_seek,
            "collect_dom": collect_dom,
            "layout_horizontal_only": layout_horizontal_only,
            "raw_output_given": bool(raw_output),
            "thresholds": th,
        },
        "gates": {},
        "aux_checks": {},
        "verdict": {},
        "render": {},
        "errors": [],
    }

    rr = R.render_artifact(
        input_path=input_path,
        out_dir=out_dir,
        frames=frames,
        width=width,
        height=height,
        timeout_ms=timeout_ms,
        timeline=timeline,
        settle_ms=settle_ms,
        do_seek=do_seek,
        collect_dom=collect_dom,
    )
    report["render"] = _trim_render(rr)

    if rr.get("error_type") == "dependency_missing":
        report["verdict"] = {"passed": None, "status": "environment_error", "failed_gates": []}
        report["error_type"] = "dependency_missing"
        report["error"] = rr.get("error")
        if write_report:
            _write_report(out_dir, report)
        return report

    if rr.get("error_type") == "input_not_found":
        report["verdict"] = {"passed": False, "status": "input_error", "failed_gates": []}
        report["error_type"] = "input_not_found"
        report["error"] = rr.get("error")
        return report

    frames_a: List[str] = [p for p in (rr.get("frames_a") or []) if p and os.path.isfile(p)]
    frames_b: List[str] = [p for p in (rr.get("frames_b") or []) if p and os.path.isfile(p)]

    # 2026-12-31：horizontal_only 只对 html 产物生效（SVG 画布固定，四边都算）
    kind = rr.get("kind") or "svg"
    eff_horizontal_only = bool(layout_horizontal_only and kind == "html")
    report["config"]["layout_horizontal_only_effective"] = eff_horizontal_only

    # ---- 文本级 aux：代码完整性（与渲染无关，独立于 gate1 判定） ---------- #
    try:
        _src_text = Path(input_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        _src_text = ""
    report["aux_checks"]["code_complete"] = M.check_code_complete(
        _src_text, raw_output=raw_output, kind=kind
    )

    # ---- Gate 1：渲染成功率 ---------------------------------------------- #
    g1 = M.check_render_success(rr.get("errors") or {}, frames_a, th)
    report["gates"]["render_success"] = g1
    gate1_passed = bool(g1["passed"])

    # 口径 §1：指标 1 未通过 → 指标 2~7 记 N/A，不参与分母（失败样本单独统计）
    if not gate1_passed:
        for name in GATE_ORDER[1:]:
            report["gates"][name] = {
                "name": name,
                "passed": None,
                "detail": {"skipped": True, "reason": "gate1_render_success_failed"},
            }
        report["aux_checks"]["animation_activity"] = {
            "name": "animation_activity",
            "passed": None,
            "detail": {"skipped": True, "reason": "gate1_render_success_failed"},
        }
        # code_complete 是源码级判定，不依赖渲染，前面已经算好，保留
    else:
        # ---- Gate 2：帧确定性 -------------------------------------------- #
        report["gates"]["frame_determinism"] = M.check_frame_determinism(frames_a, frames_b, th)

        # ---- Gate 3：可 seek 性 ------------------------------------------ #
        seek = rr.get("seek") or {}
        if seek.get("applicable"):
            seq = [p["seq_frame"] for p in seek["pairs"] if p.get("seq_frame")]
            alt = [p["seek_frame"] for p in seek["pairs"] if p.get("seek_frame")]
            pts = [{"a": p["a"], "b": p["b"]} for p in seek["pairs"]]
            report["gates"]["seek_consistency"] = M.check_seek_consistency(seq, alt, th, pts)
        else:
            report["gates"]["seek_consistency"] = {
                "name": "seek_consistency",
                "passed": None,
                "detail": {
                    "skipped": True,
                    "reason": "not_applicable_" + str(seek.get("reason", "static")),
                    "timeline_mode": (rr.get("timeline") or {}).get("mode"),
                },
            }

        # ---- Gate 4：重叠/越界（DOM 通道） -------------------------------- #
        dom = rr.get("dom") or {}
        canvas = dom.get("canvas") or rr.get("canvas") or {
            "x0": 0,
            "y0": 0,
            "x1": width,
            "y1": height,
        }
        if dom:
            report["gates"]["layout_violation"] = M.check_layout_violation(
                dom.get("elements") or [], canvas, th,
                horizontal_only=eff_horizontal_only,
                hidden_overflow=dom.get("hidden_overflow") or [],
                page_overflow_x=float(dom.get("page_overflow_x") or 0.0),
            )
        else:
            report["gates"]["layout_violation"] = {
                "name": "layout_violation",
                "passed": None,
                "detail": {"skipped": True, "reason": "dom_channel_unavailable"},
            }

        # ---- 实现级补充：动画活性（非口径 Gate） -------------------------- #
        claims = bool((rr.get("claims_animation") or {}).get("claims"))
        report["aux_checks"]["animation_activity"] = M.check_animation_activity(
            frames_a, claims, th
        )

    # ---- 汇总裁决 --------------------------------------------------------- #
    failed: List[str] = []
    na: List[str] = []
    for name in GATE_ORDER:
        g = report["gates"].get(name)
        if g is None:
            na.append(name)
        elif g.get("passed") is None:
            na.append(name)
        elif not g["passed"]:
            failed.append(name)
    aux_failed: List[str] = []
    for name in AUX_ORDER:
        g = report["aux_checks"].get(name)
        if g and g.get("passed") is False:
            aux_failed.append(name)

    # 口径 verdict（4 项 Gate）与"能不能进训练集"必须分开写：
    # 动画死掉的产物 4 项 Gate 全过（像素确定性最好），若只报 pass，
    # 蒸馏管线会把"能渲染但不动"的样本当正样本收进去。
    gates_passed = bool(gate1_passed and not failed)
    usable = gates_passed and not aux_failed
    if not gates_passed:
        status = "fail"
    elif aux_failed:
        status = "pass_with_aux_warning"
    else:
        status = "pass"
    report["verdict"] = {
        "passed": gates_passed,
        "status": status,
        "usable_for_training": usable,
        "failed_gates": failed,
        "not_applicable": na,
        "aux_failed": aux_failed,
        "gate1_render_success": gate1_passed,
        "note": (
            "passed 只反映口径 v1.0-draft 的 4 项 Gate；usable_for_training 额外要求 "
            "aux 检查（animation_activity 动画活性 / code_complete 代码完整性）不告警。"
            "2026-12-31 变更单：layout_violation 增补「隐藏横向溢出」硬通道；"
            "aux 增补 code_complete；animation_activity 阈值 1 对 → >=80% 相邻帧对；"
            "末帧空白允许；horizontal_only 只对 html 生效。"
        ),
    }

    if write_report:
        _write_report(out_dir, report)
    return report


def _trim_render(rr: Dict[str, Any]) -> Dict[str, Any]:
    """报告里只留可复现所需的最小渲染信息，避免把 4000 个 DOM 元素塞进 JSON。"""
    dom = rr.get("dom") or {}
    seek = rr.get("seek") or {}
    return {
        "ok": rr.get("ok"),
        "error": rr.get("error"),
        "error_type": rr.get("error_type"),
        "kind": rr.get("kind"),
        "canvas": rr.get("canvas"),
        "timeline": rr.get("timeline"),
        "claims_animation": rr.get("claims_animation"),
        "frames_a": rr.get("frames_a"),
        "frames_b": rr.get("frames_b"),
        "frames_a_count": len(rr.get("frames_a") or []),
        "frames_b_count": len(rr.get("frames_b") or []),
        "seek": {
            "applicable": seek.get("applicable"),
            "mode": seek.get("mode"),
            "reason": seek.get("reason"),
            "pairs": [
                {"a": p.get("a"), "b": p.get("b"), "seq_frame": p.get("seq_frame"), "seek_frame": p.get("seek_frame")}
                for p in (seek.get("pairs") or [])
            ],
        },
        "dom_summary": {
            "elements": len(dom.get("elements") or []),
            "scanned": dom.get("scanned"),
            "canvas": dom.get("canvas"),
            "viewport": dom.get("viewport"),
            "doc": dom.get("doc"),
            "animations": dom.get("animations"),
            "hidden_overflow": (dom.get("hidden_overflow") or [])[:10],
            "page_overflow_x": dom.get("page_overflow_x"),
        },
        "errors": rr.get("errors"),
        "timings": rr.get("timings"),
    }


def _write_report(out_dir: str, report: Dict[str, Any]) -> str:
    try:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "report.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        return path
    except OSError:
        return ""


# --------------------------------------------------------------------------- #
# 控制台渲染
# --------------------------------------------------------------------------- #
_MARK = {True: "PASS", False: "FAIL", None: "N/A "}


def format_report(report: Dict[str, Any], verbose: bool = False) -> str:
    lines: List[str] = []
    verdict = report.get("verdict") or {}
    lines.append("=== 渲染验证报告（Memore-D1 / 口径 v1.0-draft）===")
    lines.append(f"输入: {report.get('input')}")
    r = report.get("render") or {}
    tl = (r.get("timeline") or {})
    lines.append(
        f"类型: {r.get('kind')}  时间轴: {tl.get('mode')}  帧数: {r.get('frames_a_count')}/{r.get('frames_b_count')}"
        f"  画布: {report.get('config', {}).get('width')}x{report.get('config', {}).get('height')}"
    )
    lines.append("")
    lines.append(f"{'指标':<26}{'类型':<8}{'判定':<6}要点")
    lines.append("-" * 78)

    for name in GATE_ORDER:
        g = (report.get("gates") or {}).get(name) or {}
        passed = g.get("passed")
        d = g.get("detail") or {}
        lines.append(
            f"{name:<26}{'Gate':<8}{_MARK.get(passed, 'N/A '):<6}{_gate_brief(name, d)}"
        )
    for name in AUX_ORDER:
        g = (report.get("aux_checks") or {}).get(name) or {}
        passed = g.get("passed")
        d = g.get("detail") or {}
        lines.append(
            f"{name:<26}{'aux':<8}{_MARK.get(passed, 'N/A '):<6}{_gate_brief(name, d)}"
        )
    lines.append("-" * 78)
    lines.append(
        f"裁决: {str(verdict.get('status', '?')).upper()}  "
        f"口径 Gate 通过: {verdict.get('passed')}  "
        f"可入训练集: {verdict.get('usable_for_training')}"
    )
    lines.append(
        f"不通过 Gate: {verdict.get('failed_gates') or '无'}  "
        f"N/A: {verdict.get('not_applicable') or '无'}  "
        f"aux 告警: {verdict.get('aux_failed') or '无'}"
    )
    if verdict.get("status") == "pass_with_aux_warning":
        lines.append(
            "⚠ 动画声明存在但画面零变化：口径 4 项 Gate 全过属口径缺口（见 README「口径缺口」），"
            "本产物不建议入训练集。"
        )

    if verbose:
        lines.append("")
        lines.append("--- 明细 ---")
        for section in ("gates", "aux_checks"):
            for name, g in (report.get(section) or {}).items():
                lines.append(f"[{name}]")
                lines.append(json.dumps(g.get("detail"), ensure_ascii=False, indent=2)[:4000])
        if report.get("error"):
            lines.append(f"[error] {report.get('error')}")
    return "\n".join(lines)


def _gate_brief(name: str, d: Dict[str, Any]) -> str:
    if d.get("skipped"):
        return f"跳过（{d.get('reason')}）"
    if name == "render_success":
        if d.get("reasons"):
            return "; ".join(d["reasons"])[:120]
        return f"无异常，{d.get('frame_count')} 帧均为可见画面"
    if name == "frame_determinism":
        return (
            f"{d.get('failed_pairs')}/{d.get('total_pairs')} 对不一致，"
            f"worst diff={d.get('worst_diff_pixels')}px"
        )
    if name == "seek_consistency":
        return (
            f"{d.get('passed_pairs')}/{d.get('total_pairs')} 对达标，"
            f"worst diff_ratio={d.get('worst_diff_ratio')}（容差 {d.get('tolerance_ratio')}）"
        )
    if name == "layout_violation":
        return (
            f"越界 {d.get('off_canvas_count')}，重叠 {d.get('overlap_count')}，"
            f"隐藏横向溢出 {d.get('hidden_overflow_count', 0)}"
            f"（页级 {d.get('page_overflow_x', 0)}px），"
            f"检查元素 {d.get('elements_examined')}（裁剪内越界 {d.get('clipped_off_canvas_count')} 记 informational）"
        )
    if name == "animation_activity":
        if d.get("claim") is False:
            return "静态产物，不适用"
        if d.get("pairs") is None:
            return "采样帧不足，不适用"
        return (
            f"动画采样 {d.get('pairs')} 对，其中 {d.get('moving_pairs')} 对画面有变化"
            f"（要求 >= {d.get('min_moving_pairs', 1)} 对），"
            f"max diff={d.get('max_diff_pixels')}px"
        )
    if name == "code_complete":
        if d.get("skipped"):
            return f"跳过（{d.get('reason')}）"
        reasons_cc = d.get("reasons") or []
        if not reasons_cc:
            return f"代码完整（{d.get('chars')} 字符）"
        return "; ".join(reasons_cc)[:110]
    return ""


# --------------------------------------------------------------------------- #
# 自测
# --------------------------------------------------------------------------- #
SELFTEST_CASES: List[Dict[str, Any]] = [
    {
        "file": "good_svg_renderat.svg",
        "expect": "pass",
        "note": "正确 SVG 动画（renderAt 纯函数时间轴）",
    },
    {
        "file": "bad_cx_keyframes.svg",
        "expect": "fail_aux",
        "note": "Qwen3-VL 式 cx CSS 动画（动画对象存在但画面零变化）",
    },
    {
        "file": "bad_offcanvas.html",
        "expect": "fail_layout",
        "note": "元素越出视口（应判越界）",
    },
    {
        "file": "good_smil_cx.svg",
        "expect": "pass",
        "note": "对照：cx 用 SMIL 属性动画（同一缺陷的正确写法）",
    },
    {
        "file": "bad_invalid_keyframe.svg",
        "expect": "fail_aux",
        "note": "关键帧值非法（cx:\"left\"）→ 解析器丢帧，画面无变化",
    },
]


def run_selftest(base_out: str, frames: int = 8, verbose: bool = False) -> int:
    base_out = os.path.abspath(base_out)
    samples_dir = os.path.join(_HERE, "tests", "samples")
    env = R.check_environment()
    if not env["ok"]:
        print(json.dumps(_dependency_error_payload(env), ensure_ascii=False, indent=2))
        return 2

    results: List[Dict[str, Any]] = []
    all_ok = True
    for case in SELFTEST_CASES:
        src = os.path.join(samples_dir, case["file"])
        out_dir = os.path.join(base_out, os.path.splitext(case["file"])[0])
        if not os.path.isfile(src):
            results.append(
                {"file": case["file"], "matched": False, "note": "样例文件缺失", "err": src}
            )
            all_ok = False
            continue
        rep = verify_artifact(src, out_dir, frames=frames, width=800, height=600)
        v = rep.get("verdict") or {}
        consumed = _consumed_case(rep)
        matched = consumed == case["expect"]
        all_ok = all_ok and matched
        results.append(
            {
                "file": case["file"],
                "note": case["note"],
                "expect": case["expect"],
                "actual": consumed,
                "status": v.get("status"),
                "failed_gates": v.get("failed_gates"),
                "aux_failed": v.get("aux_failed"),
                "matched": matched,
                "report": os.path.join(out_dir, "report.json"),
            }
        )
        if verbose:
            print(format_report(rep, verbose=False))
            print()

    print("=== 自测结果 ===")
    print(f"{'样例':<32}{'期望':<12}{'实际':<12}{'一致':<6}失败项")
    print("-" * 90)
    for r in results:
        fails = (r.get("failed_gates") or []) + (r.get("aux_failed") or [])
        print(
            f"{r['file']:<32}{r.get('expect', '-'):<12}{r.get('actual', '-'):<12}"
            f"{('OK' if r.get('matched') else 'MISMATCH'):<6}{fails}"
        )
    print("-" * 90)
    for r in results:
        print(f"  · {r['file']}: {r.get('note')}")
    print(f"自测结论: {'全部通过' if all_ok else '存在不一致'}（{len(results)} 个样例）")
    print(f"报告落盘: {os.path.join(os.path.abspath(base_out), '<样例名>/report.json')}")
    return 0 if all_ok else 1


def _consumed_case(report: Dict[str, Any]) -> str:
    """把裁决归一成自测可比对的分类标签。"""
    v = report.get("verdict") or {}
    if v.get("passed") is None:
        return "env_error"
    failed = set(v.get("failed_gates") or [])
    aux = set(v.get("aux_failed") or [])
    if "layout_violation" in failed:
        return "fail_layout"
    if "frame_determinism" in failed:
        return "fail_determinism"
    if "seek_consistency" in failed:
        return "fail_seek"
    if "render_success" in failed:
        return "fail_render"
    if aux:
        return "fail_aux"
    return "pass"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Memore-D1 渲染验证工具链（CP2/T2.1）：渲染 → 4 项 Gate → JSON 报告",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", help="待验证的 .svg 或 .html 产物")
    p.add_argument("--out", default="verify_out", help="输出目录（帧与 report.json）")
    p.add_argument("--frames", type=int, default=12, help="时间轴采样帧数")
    p.add_argument("--width", type=int, default=800, help="视口宽度 px")
    p.add_argument("--height", type=int, default=600, help="视口高度 px")
    p.add_argument("--timeout", type=int, default=R.DEFAULT_TIMEOUT_MS, help="单页超时 ms")
    p.add_argument(
        "--timeline",
        choices=["auto", "renderAt", "waapi", "smil", "static"],
        default="auto",
        help="时间轴驱动方式",
    )
    p.add_argument("--settle-ms", type=int, default=0, help="每帧额外静置毫秒")
    p.add_argument("--no-seek", action="store_true", help="跳过可 seek 性验证")
    p.add_argument("--no-dom", action="store_true", help="跳过 DOM 通道（越界/重叠）")
    p.add_argument("--horizontal-only", action="store_true",
                   help="layout 只查水平越界（WebUI/HTML 页面专用；SVG 会自动忽略）")
    p.add_argument("--env-check", action="store_true", help="只做依赖自检")
    p.add_argument("--selftest", action="store_true", help="跑内置样例自测")
    p.add_argument("--verbose", action="store_true", help="打印指标明细")
    p.add_argument("--json", action="store_true", help="以 JSON 打印整个报告")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.env_check:
        env = R.check_environment()
        print(json.dumps(env, ensure_ascii=False, indent=2))
        return 0 if env["ok"] else 2

    if args.selftest:
        return run_selftest(args.out, frames=args.frames, verbose=args.verbose)

    if not args.input:
        print("错误: 需要 --input（或用 --selftest / --env-check）", file=sys.stderr)
        return 2

    env = R.check_environment()
    if not env["ok"]:
        print(json.dumps(_dependency_error_payload(env), ensure_ascii=False, indent=2))
        return 2

    report = verify_artifact(
        input_path=args.input,
        out_dir=args.out,
        frames=args.frames,
        width=args.width,
        height=args.height,
        timeout_ms=args.timeout,
        timeline=args.timeline,
        settle_ms=args.settle_ms,
        do_seek=not args.no_seek,
        collect_dom=not args.no_dom,
        layout_horizontal_only=args.horizontal_only,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(report, verbose=args.verbose))

    verdict = report.get("verdict") or {}
    if verdict.get("passed") is None:
        return 2
    return 0 if verdict.get("usable_for_training") else 1


if __name__ == "__main__":
    sys.exit(main())
