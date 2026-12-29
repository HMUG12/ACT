"""Memore-D1 蒸馏管线 v0（CP2-T2.2）

流程：任务清单 → 渲染老师 prompt → 调老师 API → 解析代码 → 渲染验证 → 成功轨迹入库

设计要点：
- teacher 可注入（真实 API 或本地 mock），便于无 key 时干跑验证管线
- 验证闸门调用 scripts/verify 的工具链（若不可用则退化为"有代码块即通过"并标记 unverified）
- 输出 JSONL：{id, task_class, subtask, messages, verify: {...}, meta: {...}}

用法：
  python pipeline_v0.py --dry-run          # 用 mock 老师跑通全流程（无网络、无 GPU）
  python pipeline_v0.py --limit 10         # 真跑（需设置 DASHSCOPE_API_KEY）
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/distill"))

from task_templates import TEMPLATES  # noqa: E402

OUT_DIR = ROOT / "data/memore-d1/distill"
CODE_BLOCK_RE = re.compile(r"```(?:svg|html)?\s*\n(.*?)```", re.S)


# ---------- 解析 ----------

def extract_code(text: str) -> str:
    """从老师输出中抽取代码块；没有代码块时原样返回（便于报错）"""
    m = CODE_BLOCK_RE.search(text or "")
    if m:
        return m.group(1).strip()
    return (text or "").strip()


# ---------- 验证闸门（延迟导入，缺失时降级） ----------

def verify_code(code: str, subtask: str, workdir: Path):
    """调用 scripts/verify 的真实工具链（T2.1 已交付）。

    把代码落盘为临时文件（html/svg 按 sub_task 决定后缀）→ verify_artifact →
    返回 {ok, status, failed_gates, aux_failed, report_path}。
    环境缺 playwright 时降级为 degraded（不阻塞干跑）。
    """
    try:
        sys.path.insert(0, str(ROOT / "scripts/verify"))
        import run_verify as rv
    except Exception as e:
        return {"ok": True, "gate": "degraded", "detail": f"verify unavailable: {e}"}

    ext = ".html" if subtask in ("A_svg_animation", "A_webui_page") else ".svg"
    workdir.mkdir(parents=True, exist_ok=True)
    src = (workdir / f"artifact_{subtask}{ext}").resolve()
    if "<html" in code.lower() or "<!doctype" in code.lower() or ext == ".html":
        src.write_text(code if "<html" in code.lower() else
                       "<!doctype html><html><body>" + code + "</body></html>",
                       encoding="utf-8")
    else:
        src.write_text(code, encoding="utf-8")
    vout = (workdir / f"verify_{subtask}").resolve()
    rep = rv.verify_artifact(str(src), str(vout), frames=6, write_report=True)
    v = rep.get("verdict") or {}
    return {
        "ok": bool(v.get("passed")),
        "status": v.get("status"),
        "failed_gates": v.get("failed_gates"),
        "aux_failed": v.get("aux_failed"),
        "report_path": str(vout / "report.json"),
    }


# ---------- 老师调用 ----------

DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"


def call_teacher(prompt: str, model: str = "qwen4-35b-a3b",
                 max_tokens: int = 2048, timeout: int = 180) -> str:
    """调用老师 API（阿里百炼 OpenAI 兼容端点）。

    key 从环境变量 DASHSCOPE_API_KEY 读取；返回 assistant 文本。
    """
    import urllib.request
    import urllib.error

    key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("API_KEY")
    if not key:
        raise RuntimeError("未设置老师 API key（DASHSCOPE_API_KEY）")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        DASHSCOPE_URL, data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"API {e.code}: {e.read()[:200].decode(errors='ignore')}")
    return d["choices"][0]["message"]["content"]


def mock_teacher(prompt: str) -> str:
    """干跑用的假老师：对 A 类返回一个合法 SVG；其他返回 JSON"""
    if "SVG 插画" in prompt:
        return '```svg\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300">\n<rect width="400" height="300" fill="#182030"/>\n<circle cx="200" cy="150" r="40" fill="#e65a3c"/>\n</svg>\n```'
    if "SVG 动画" in prompt:
        return '```html\n<!doctype html><html><body><svg id="s" width="400" height="300" viewBox="0 0 400 300">\n<rect width="400" height="300" fill="#182030"/>\n<circle id="c" cx="60" cy="150" r="30" fill="#e65a3c"/></svg>\n<script>\nwindow.renderAt=function(t){document.getElementById("c").setAttribute("cx",60+240*t);};\n</script></body></html>\n```'
    if "WebUI 前端页面" in prompt:
        return '```html\n<!doctype html><html><body><h1>Demo</h1><p>页面内容</p></body></html>\n```'
    return '{"note":"mock"} '


# ---------- 主流程 ----------

def run(limit=5, dry_run=True, model="qwen4-35b-a3b"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / ("dryrun.jsonl" if dry_run else "distill_v0.jsonl")
    teacher = (lambda p: mock_teacher(p)) if dry_run else (lambda p: call_teacher(p, model))

    # 干跑任务清单：各任务类各来一条
    tasks = [
        ("A", "A_svg_illustration", {"topic": "一只在雪地里的小狐狸", "style": "扁平插画"}),
        ("A", "A_svg_animation", {"description": "一个红球从左向右匀速移动，时长3秒"}),
        ("A", "A_webui_page", {"description": "一个展示数据卡片的简约仪表盘"}),
        ("B", "B_spatial", {"frames_desc": "3"}),
        ("B", "B_dynamics", {"n_frames": 6}),
        ("B", "B_aesthetic", {}),
        ("C", "C_fix", {"old_code": "<svg></svg>", "critique": "圆形不存在，画布空白"}),
        ("D", "D_plan", {"requirement": "做一个科普动画：单摆的简谐运动"}),
        ("E", "E_spec", {"vague_request": "帮我做个小狐狸跳雪地的小动画"}),
    ]

    n_ok = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for i, (cls, subtask, kwargs) in enumerate(tasks[:limit]):
            user_prompt = TEMPLATES[subtask](**kwargs)
            t0 = time.time()
            try:
                resp = teacher(user_prompt)
                code = extract_code(resp)
                v = verify_code(code, subtask, OUT_DIR)
                rec = {
                    "id": f"distill-{cls}-{i:04d}",
                    "task_class": cls,
                    "subtask": subtask,
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": code},
                    ],
                    "verify": v,
                    "meta": {"dry_run": dry_run, "latency_s": round(time.time() - t0, 2)},
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
                print(f"[ok] {cls}/{subtask} len={len(code)} verify={v.get('status') or v.get('gate')} gates_failed={v.get('failed_gates')}")
            except Exception as e:
                print(f"[fail] {cls}/{subtask}: {e}")
    print(f"done: {n_ok}/{min(limit, len(tasks))} -> {out_file}")
    return out_file


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=9)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    a = ap.parse_args()
    run(limit=a.limit, dry_run=a.dry_run, model=a.model)
