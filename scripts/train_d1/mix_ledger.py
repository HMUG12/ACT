"""数据配比台账（冻结口径 §1.5）：对任意 jsonl 训练集算各类条数/占比/缺口，对照 M3 硬约束与 CP5 目标。

口径（reports/cp1_freeze_and_deviation_v1.md）：
  - 核心分母 = A+B+C+D+E 的行数；F/G 不进该分母
  - A ≤ 40%（下限 3,000 条）；B ≥ 18%（1,500）；C ≥ 18%（1,500）；D ≥ 12%（1,000）；E ≥ 8%（700）
  - 严格认知类 = B+C+D+E ≥ 总数据 50%
  - F 合计 ≥ 600；G 合计 ≥ 240
用法：
  python scripts/train_d1/mix_ledger.py data/memore-d1/train/mini_sft_v2_all.jsonl
  python scripts/train_d1/mix_ledger.py --json reports/data/mix_ledger.json <files...>
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

FLOORS = {"A": 3000, "B": 1500, "C": 1500, "D": 1000, "E": 700}
# (方向, 阈值)
SHARES = {"A": ("<=", 0.40), "B": (">=", 0.18), "C": (">=", 0.18), "D": (">=", 0.12), "E": (">=", 0.08)}
FG_TARGET = {"F": 600, "G": 240}
CORE = ("A", "B", "C", "D", "E")


def classify(subtask: str) -> str:
    st = (subtask or "").strip()
    if st.startswith("A_"):
        return "A"
    if st.startswith("B_") or st.startswith("mm_"):
        return "B"
    if st.startswith("C_"):
        return "C"
    if st.startswith("D_"):
        return "D"
    if st.startswith("E_"):
        return "E"
    if st.startswith("F_"):
        return "F"
    if st.startswith("G_"):
        return "G"
    return "?"


def load(paths):
    rows = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
    return rows


def ledger(rows):
    """输入行列表，返回 dict：counts/share/flags/gaps。"""
    counts = Counter()
    sub = Counter()
    for r in rows:
        st = r.get("subtask") or (r.get("meta") or {}).get("subtask") or "?"
        sub[st] += 1
        counts[classify(st)] += 1
    total = len(rows)
    core = sum(counts[c] for c in CORE)
    out = {
        "total": total,
        "core": core,
        "counts": {k: counts.get(k, 0) for k in ("A", "B", "C", "D", "E", "F", "G", "?")},
        "subtasks": dict(sub.most_common()),
        "core_share": {},
        "cognition": {
            "count": sum(counts[c] for c in ("B", "C", "D", "E")),
            "share_of_total": round(sum(counts[c] for c in ("B", "C", "D", "E")) / total, 4) if total else 0.0,
            "share_of_core": round(sum(counts[c] for c in ("B", "C", "D", "E")) / core, 4) if core else 0.0,
        },
        "rows": [],
    }
    for c in CORE:
        n = counts.get(c, 0)
        share_core = round(n / core, 4) if core else 0.0
        op, thr = SHARES[c]
        share_ok = share_core <= thr if op == "<=" else share_core >= thr
        gap_floor = max(0, FLOORS[c] - n)
        out["core_share"][c] = share_core
        out["rows"].append({
            "class": c, "count": n, "share_core": share_core,
            "share_rule": f"{op}{int(thr*100)}%", "share_ok": share_ok,
            "floor": FLOORS[c], "gap_floor": gap_floor, "floor_ok": gap_floor == 0,
        })
    for c in ("F", "G"):
        n = counts.get(c, 0)
        out["rows"].append({
            "class": c, "count": n, "share_core": None, "share_rule": "不进核心分母",
            "share_ok": None, "floor": FG_TARGET[c], "gap_floor": max(0, FG_TARGET[c] - n),
            "floor_ok": n >= FG_TARGET[c],
        })
    out["core_floor_gap"] = max(0, sum(FLOORS.values()) - core)
    out["cognition_ok"] = out["cognition"]["share_of_total"] >= 0.5
    out["all_ok"] = (
        out["core_floor_gap"] == 0
        and all(r["floor_ok"] and (r["share_ok"] is not False) for r in out["rows"])
        and out["cognition_ok"]
    )
    return out


def render_md(L, title="数据配比台账"):
    lines = [f"### {title}（共 {L['total']} 条，核心 A-E {L['core']} 条）", "",
             "| 类 | 条数 | 占核心 | 占比规则 | 占比达标 | 下限 | 距下限缺口 | 下限达标 |",
             "|---|---:|---:|---|---|---:|---:|---|"]
    for r in L["rows"]:
        sc = f"{r['share_core']*100:.2f}%" if r["share_core"] is not None else "—"
        ok_share = "—" if r["share_ok"] is None else ("✅" if r["share_ok"] else "❌")
        ok_floor = "✅" if r["floor_ok"] else "❌"
        lines.append(f"| {r['class']} | {r['count']} | {sc} | {r['share_rule']} | {ok_share} | "
                     f"{r['floor']} | {r['gap_floor']} | {ok_floor} |")
    cog = L["cognition"]
    lines.append("")
    lines.append(f"- 严格认知类 B+C+D+E = **{cog['count']}** 条，占总盘 **{cog['share_of_total']*100:.2f}%**"
                 f"（核心盘 {cog['share_of_core']*100:.2f}%），要求 ≥50% → {'✅' if L['cognition_ok'] else '❌'}")
    lines.append(f"- 核心 A-E 距 7,700 下限合计缺 **{L['core_floor_gap']}** 条")
    lines.append(f"- 结论：{'✅ 达标' if L['all_ok'] else '❌ 未达标（No-Go）'}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=["data/memore-d1/train/mini_sft_v2_all.jsonl"])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = load(a.files or ["data/memore-d1/train/mini_sft_v2_all.jsonl"])
    L = ledger(rows)
    print(render_md(L))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(L, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
