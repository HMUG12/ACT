"""开源数据集质量抽检：用自家 4-Gate 渲染验证器跑随机样本。

用法：
  python scripts/distill/verify_open_data.py --in data/memore-d1/viscode/viscode_html.jsonl --n 20
  python scripts/distill/verify_open_data.py --in data/memore-d1/viscode/viscode_svg.jsonl --n 20

输出：<输入文件名>.probe_report.json（逐条 verdict + 汇总通过率）
用途：入库决策——开源数据与自建蒸馏数据用同一把尺子量质量。
"""
import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/verify"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_verify as rv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frames", type=int, default=6)
    a = ap.parse_args()

    lines = open(a.inp, encoding="utf-8").readlines()
    rng = random.Random(a.seed)
    picks = rng.sample(range(len(lines)), min(a.n, len(lines)))

    results = []
    for i, idx in enumerate(picks):
        r = json.loads(lines[idx])
        code = r["messages"][1]["content"].strip()
        is_html = r.get("orig_language") == "html"
        low = code.lower()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ext = ".html" if is_html else ".svg"
            src = (tdp / f"probe{ext}").resolve()
            if is_html and "<html" not in low and "<!doctype" not in low:
                code = "<!doctype html><html><body>" + code + "</body></html>"
            src.write_text(code, encoding="utf-8")
            rep = rv.verify_artifact(str(src), str(tdp / "verify"), frames=a.frames,
                                     write_report=False,
                                     layout_horizontal_only=is_html)
        v = rep.get("verdict") or {}
        results.append({
            "uuid": r.get("uuid"),
            "status": v.get("status"),
            "usable": bool(v.get("usable_for_training")),
            "failed_gates": v.get("failed_gates"),
            "aux_failed": v.get("aux_failed"),
            "code_len": len(code),
        })
        print(f"[{i+1}/{len(picks)}] uuid={r.get('uuid','')[:8]} {v.get('status')} "
              f"gates={v.get('failed_gates')}", flush=True)

    n_ok = sum(1 for x in results if x["usable"])
    summary = {
        "input": a.inp, "sampled": len(picks), "usable": n_ok,
        "rate": round(n_ok / max(len(picks), 1), 3),
        "status_dist": {},
        "gate_fail_dist": {},
        "results": results,
    }
    for x in results:
        summary["status_dist"][x["status"]] = summary["status_dist"].get(x["status"], 0) + 1
        for g in (x["failed_gates"] or []):
            summary["gate_fail_dist"][g] = summary["gate_fail_dist"].get(g, 0) + 1
    outp = Path(a.inp).with_suffix(".probe_report.json")
    json.dump(summary, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"usable {n_ok}/{len(picks)} = {summary['rate']} -> {outp.name}", flush=True)


if __name__ == "__main__":
    main()
