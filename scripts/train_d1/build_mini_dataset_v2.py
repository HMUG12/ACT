"""把 CP5 新蒸馏数据（B/C/F/G，DeepSeek 系经 kourichat 中转）合并进本地训练集，产出 mini_sft_v2.jsonl。

规则：
  1. 只收 verify.ok == True 的行（C_fix 必须 4 项 Gate 重验通过，F 必须断言通过，JSON 必须能解析）
  2. 多模态行（B-1/2/3 带渲染帧）不进文本训练集，单独落 cp5_mm_v1.jsonl（训练器支持图片后再并入）
  3. 按 (user 文本, assistant 文本) 去重；v1 行保留原样，新增行打 meta
  4. 统计各 subtask 配比，写 reports/cp5_data_fill_report_v1.md 的数据来源
"""
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data/memore-d1/train/mini_sft_v1.jsonl"
CP5 = ROOT / "data/memore-d1/distill/cp5"
OUT = ROOT / "data/memore-d1/train/mini_sft_v2.jsonl"
MM_OUT = ROOT / "data/memore-d1/train/cp5_mm_v1.jsonl"
ALL_OUT = ROOT / "data/memore-d1/train/mini_sft_v2_all.jsonl"


def key(m):
    u = m[0]["content"]
    a = m[1]["content"]
    ut = u if isinstance(u, str) else json.dumps(u, ensure_ascii=False)
    return hashlib.sha1((ut + "\n" + a).encode("utf-8")).hexdigest()


def main():
    rows, seen, stats = [], set(), Counter()
    dropped = Counter()
    for line in V1.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = key(r["messages"])
        if k in seen:
            dropped["v1_dup"] += 1
            continue
        seen.add(k)
        r.setdefault("meta", r.get("meta") or {"source": "mini_sft_v1"})
        rows.append(r)
        stats[("v1", r.get("subtask") or r["meta"].get("subtask") or r["meta"].get("source", "?"))] += 1
    mm_rows = []
    for f in sorted(CP5.glob("cp5_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not (r.get("verify") or {}).get("ok"):
                dropped[f"{r['subtask']}:verify_fail"] += 1
                continue
            if r.get("subtask") == "B_self_eval":
                ag = (r.get("verify") or {}).get("gate_agreement") or {}
                pred = json.loads(r["messages"][1]["content"]).get("gates", {})
                truth = ((r.get("verify") or {}).get("truth") or {}).get("gates", {})
                critical_ok = all(pred.get(k) == truth.get(k)
                                  for k in ("render_success", "code_complete") if k in truth)
                if not critical_ok or float(ag.get("rate", 0)) < 0.6:
                    dropped["B_self_eval:truth_mismatch"] += 1
                    continue
            if r.get("subtask") in ("G_brief_done", "G_brief_followup"):
                limit = 25 if r["subtask"] == "G_brief_done" else 40
                text = r["messages"][1]["content"]
                if not (0 < len(text) <= limit and "\n" not in text):
                    dropped[f"{r['subtask']}:too_long"] += 1
                    continue
            if r.get("multimodal"):
                answer = r["messages"][1]["content"]
                if r.get("subtask") == "mm_dynamics" and re.search(
                        r"\bA\s*\d+(?:\.\d+)?\s*°\s*/\s*B\s*\d+(?:\.\d+)?\s*°", answer):
                    dropped["mm_dynamics:unsupported_precision"] += 1
                    continue
                mm_rows.append(r)
                stats[("cp5_mm", r["subtask"])] += 1
                continue
            k = key(r["messages"])
            if k in seen:
                dropped["cp5_dup"] += 1
                continue
            seen.add(k)
            rows.append({"messages": r["messages"], "subtask": r["subtask"],
                         "meta": {"source": "cp5", **(r.get("meta") or {})}})
            stats[("cp5", r["subtask"])] += 1
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    MM_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mm_rows) + "\n", encoding="utf-8")
    ALL_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows + mm_rows) + "\n", encoding="utf-8")
    print("v2 rows:", len(rows), "| mm rows:", len(mm_rows), "| all rows:", len(rows) + len(mm_rows))
    for (src, st), n in sorted(stats.items()):
        print(f"  {src:6s} {st:18s} {n}")
    print("dropped:", dict(dropped))
    return {"rows": len(rows), "mm": len(mm_rows), "stats": {f"{a}/{b}": n for (a, b), n in stats.items()}, "dropped": dict(dropped)}


if __name__ == "__main__":
    main()
