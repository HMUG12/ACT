"""Memore-D1 第一批真蒸馅数据（CP3-T3.1 起步）—— 用 API 老师 + 渲染验证

用法：
  set DASHSCOPE_API_KEY=sk-xxx   (Windows) 或 export DASHSCOPE_API_KEY=...
  python scripts/distill/run_distill_batch1.py --n 24

做什么：
  1. 从任务清单里取 N 条，逐条调 qwen4-35b-a3b API 生成代码
  2. 每条都用 scripts/verify 的渲染验证跑一遍（4 Gate）
  3. 通过（usable_for_training）的入正样本集；失败的入失败集（供 C 类修正数据用）
  4. 记录每条 tokens 用量 → 估算花费

输出：
  data/memore-d1/distill/batch1_ok.jsonl     通过验证的样本
  data/memore-d1/distill/batch1_fail.jsonl   未通过的样本（带失败原因）
  data/memore-d1/distill/batch1_usage.json   用量与花费
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/distill"))
sys.path.insert(0, str(ROOT / "scripts/verify"))

from task_templates import TEMPLATES  # noqa: E402
from pipeline_v0 import call_teacher, extract_code  # noqa: E402

OUT = ROOT / "data/memore-d1/distill"
OUT.mkdir(parents=True, exist_ok=True)

# 第一批任务清单（覆盖 A 类三类 + B 类感知 + D 规划 + E 理解）
TASKS = [
    # --- A1 SVG 插画 ---
    ("A", "A_svg_illustration", {"topic": "一只在雪地里的小狐狸", "style": "扁平插画"}),
    ("A", "A_svg_illustration", {"topic": "一朵荷花和荷叶", "style": "国风水墨"}),
    ("A", "A_svg_illustration", {"topic": "一个可爱的机器人头像", "style": "Q版卡通"}),
    ("A", "A_svg_illustration", {"topic": "城市天际线剪影", "style": "扁平剪影"}),
    # --- A2 SVG 动画 ---
    ("A", "A_svg_animation", {"description": "一个红球从左向右匀速移动，时长3秒"}),
    ("A", "A_svg_animation", {"description": "太阳从地平线升起，天空由暗变亮，时长4秒"}),
    ("A", "A_svg_animation", {"description": "两个方块从左右两边相向移动并碰撞，时长2秒"}),
    ("A", "A_svg_animation", {"description": "一个字母 A 从小到大弹出，然后旋转一圈，时长3秒"}),
    # --- A3 WebUI ---
    ("A", "A_webui_page", {"description": "一个展示数据卡片的简约仪表盘"}),
    ("A", "A_webui_page", {"description": "一个用户登录表单，含用户名密码和按钮"}),
    ("A", "A_webui_page", {"description": "一个产品定价页，三档卡片对比"}),
    # --- B 感知（需要图片，本批先跳过——无渲染截图输入） ---
    # --- D 规划 ---
    ("D", "D_plan", {"requirement": "做一个科普动画：单摆的简谐运动"}),
    ("D", "D_plan", {"requirement": "做一个讲解 photosynthesis 光合作用的动画"}),
    # --- E 理解 ---
    ("E", "E_spec", {"vague_request": "帮我做个小狐狸跳雪地的小动画"}),
    ("E", "E_spec", {"vague_request": "整个像苹果官网那种风格的落地页"}),
]


def verify(code: str, subtask: str, idx: int):
    """用 scripts/verify 跑 4 Gate 验证"""
    import run_verify as rv
    workdir = (OUT / f"work_{idx:03d}_{subtask}").resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    ext = ".html" if subtask in ("A_svg_animation", "A_webui_page") else ".svg"
    src = (workdir / f"artifact{ext}").resolve()
    if ext == ".html":
        low = code.lower()
        if "<html" in low or "<!doctype" in low:
            src.write_text(code, encoding="utf-8")
        else:
            src.write_text("<!doctype html><html><body>" + code + "</body></html>",
                           encoding="utf-8")
    else:
        src.write_text(code, encoding="utf-8")
    vout = (workdir / "verify").resolve()
    rep = rv.verify_artifact(str(src), str(vout), frames=6, write_report=True)
    v = rep.get("verdict") or {}
    return {
        "ok": bool(v.get("usable_for_training")),
        "status": v.get("status"),
        "failed_gates": v.get("failed_gates"),
        "aux_failed": v.get("aux_failed"),
        "report": str(vout / "report.json"),
    }


def verify_json(text: str, subtask: str) -> dict:
    """D/E 类（规划/理解）验证：JSON 合法性 + 关键字段完整性。

    A 类才走渲染验证（verify）；D/E 类输出 JSON，不走渲染。
    """
    import re as _re
    raw = (text or "").strip()
    # 去掉可能的 { } 外文字（模型可能加解释）
    s = raw
    m = _re.search(r"\{.*\}", raw, _re.S)
    if m:
        s = m.group(0)
    try:
        obj = json.loads(s)
    except Exception as e:
        return {"ok": False, "status": "json_parse_fail", "failed_gates": ["json_parse"],
                "error": str(e)[:200]}
    # 必需字段
    need = {
        "D_plan": ["shots", "layout", "timeline", "tricks"],
        "E_spec": ["subject", "style", "format", "size", "constraints", "deliverable"],
    }.get(subtask, [])
    missing = [k for k in need if k not in obj]
    base = {"ok": len(missing) == 0,
            "status": "pass" if not missing else "field_missing",
            "failed_gates": [] if not missing else ["field_missing"],
            "missing": missing}
    if subtask == "E_spec":
        if obj.get("format") and obj.get("format") not in ("svg", "html", "html+animation"):
            base["ok"] = False
            base["status"] = "invalid_format"
            base["failed_gates"].append("invalid_format")
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16, help="任务条数（从 TASKS 取前 n 条）")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--max-tokens", type=int, default=2048)
    a = ap.parse_args()

    if not (os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("API_KEY")):
        print("ERROR: 需设置 DASHSCOPE_API_KEY 环境变量")
        return 1

    ok_f = open(OUT / "batch1_ok.jsonl", "w", encoding="utf-8")
    bad_f = open(OUT / "batch1_fail.jsonl", "w", encoding="utf-8")
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0,
             "n_ok": 0, "n_fail": 0, "start": time.strftime("%H:%M:%S")}

    for i, (cls, subtask, kwargs) in enumerate(TASKS[:a.n]):
        prompt = TEMPLATES[subtask](**kwargs)
        print(f"[{i+1}/{min(a.n, len(TASKS))}] {cls}/{subtask} ...", flush=True)
        t0 = time.time()
        text = None
        for attempt in range(3):
            try:
                text = call_teacher(prompt, a.model, max_tokens=a.max_tokens)
                break
            except Exception as e:
                print(f"   API FAIL (try {attempt+1}/3): {type(e).__name__} {str(e)[:150]}", flush=True)
                time.sleep(2)
        if text is None:
            usage["n_fail"] += 1
            continue
        dt = time.time() - t0
        code = extract_code(text)
        v = verify(code, subtask, i) if cls == "A" else verify_json(code, subtask)
        rec = {
            "id": f"batch1-{i:03d}",
            "task_class": cls,
            "subtask": subtask,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": code},
            ],
            "verify": v,
            "meta": {"model": a.model, "latency_s": round(dt, 1),
                     "prompt_len": len(prompt), "code_len": len(code)},
        }
        if v["ok"]:
            ok_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            usage["n_ok"] += 1
        else:
            bad_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            usage["n_fail"] += 1
        print(f"   status={v['status']} failed={v['failed_gates']} dt={dt:.1f}s len={len(code)}", flush=True)

    ok_f.close()
    bad_f.close()
    usage["end"] = time.strftime("%H:%M:%S")
    json.dump(usage, open(OUT / "batch1_usage.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"DONE ok={usage['n_ok']} fail={usage['n_fail']} -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
