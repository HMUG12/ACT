# -*- coding: utf-8 -*-
"""T5.5 S2 收尾：扩展 rejected 规则 → 176 对配对（PD REAL-130 A 方案 + 附条件）

流程（复用已生成 pb_empathy_dpov5_roleprompt_gen.json，免重跑 GPU）：
  1. rejected = S1 标记（碎片/模板 62 条） + 废话模板（未配对 132 条中不含 CARE
     词者，PD REAL-130 批准扩容）
  2. 抽验：废话模板打印 ≥15 条供三问核查（#REAL-124 标准），确认无真实关怀
  3. 质检：rejected 含消极 0 / 含 CARE 0 / 数量 ≥62 保底；chosen 含 CARE 100%
  4. 输出最终 empathy_dpo_pairs_v5.json（176 对或抽验后净额）

用法:
  python scripts/build_empathy_dpo_pairs_v5_final.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

_ACT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT, "scripts"))

from eval_empathy import (  # noqa: E402
    NEGATIVE_KEYWORDS, apply_reverse_judgment,
)
from build_empathy_gold_mix_v5 import CARE  # noqa: E402

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
CHOSEN = os.path.join(ROLE_DIR, "empathy_gold_mix_v5.json")
GEN_SAVE = os.path.join(ROLE_DIR, "pb_empathy_dpov5_roleprompt_gen.json")
OUT_PAIRS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v5.json")
OUT_PAIR_STATS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v5_stats.json")


def has_care(text: str) -> bool:
    rl = (text or "").lower()
    return any(k in rl for k in CARE)


def main():
    chosen = json.load(open(CHOSEN, encoding="utf-8"))
    gen = json.load(open(GEN_SAVE, encoding="utf-8"))
    by_id = {c["id"]: c for c in chosen}
    print(f"chosen: {len(chosen)} | v4 gen: {len(gen)}")

    # 1. S1 反向判定标记（碎片/模板）
    apply_reverse_judgment(gen)
    s1_marked = [g for g in gen if g["reason"] in ("fragmented", "template-repeat")]
    # 2. 废话模板：未标记 + 不含 CARE 词
    unmarked = [g for g in gen if g["reason"] not in ("fragmented", "template-repeat")]
    junk = [g for g in unmarked if not has_care(g["reply"])]
    print(f"S1 标记: {len(s1_marked)} | 未标记: {len(unmarked)} | 废话模板(不含CARE): {len(junk)}")

    # 附条件①：抽验废话模板（≥15 条，三问核查防误伤）
    print("\n===== 抽验：废话模板 15 条（三问核查：是否有理解处境/表达关怀/情绪同调）=====")
    for g in junk[:15]:
        print(f"  [{g['id']}] {g['reply'][:100]}")

    # 附条件②：rejected 剔含 CARE 者（双重保险）；按 prompt 对齐 chosen
    rejected_map = {}
    for g in s1_marked + junk:
        if has_care(g["reply"]):
            continue  # 宁可少配，不可污染
        if g["id"] in rejected_map:
            continue
        rejected_map[g["id"]] = g

    # 3. 配对
    pairs = []
    for rid, g in rejected_map.items():
        c = by_id.get(rid)
        if c is None:
            continue
        pairs.append({
            "id": f"v5_{len(pairs):06d}",
            "prompt": c["prompt"],
            "prompt_text": f"User: {c['prompt']}\nAssistant: ",
            "chosen": c["response"],
            "rejected": g["reply"],
            "persona": c.get("persona", ""),
            "role_name": c.get("role_name", ""),
            "reject_reason": g["reason"] if g["reason"] else "junk-template",
            "source": c.get("source", ""),
        })

    # 4. 质检
    n = len(pairs)
    rej_care = sum(1 for p in pairs if has_care(p["rejected"]))
    rej_neg = sum(1 for p in pairs if any(k in p["rejected"].lower() for k in NEGATIVE_KEYWORDS))
    cho_care = sum(1 for p in pairs if has_care(p["chosen"]))
    rej_dup = n - len(set(p["rejected"] for p in pairs))
    same = sum(1 for p in pairs if p["chosen"] == p["rejected"])
    rr = {}
    for p in pairs:
        rr[p["reject_reason"]] = rr.get(p["reject_reason"], 0) + 1
    print(f"\n[最终配对] {n} 对（目标 ≥62 保底，A 方案预期 176）")
    print(f"  rejected 含 CARE: {rej_care}（须 0）| 含消极: {rej_neg}（须 0）| 重复: {rej_dup} | 同文: {same}")
    print(f"  chosen 含 CARE: {cho_care}/{n} | rejected 构成: {rr}")
    print(f"  prompt 唯一: {len(set(p['prompt'] for p in pairs))}")

    json.dump(pairs, open(OUT_PAIRS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"n": n, "rejected_care": rej_care, "rejected_neg": rej_neg,
               "chosen_care": cho_care, "rejected_dup": rej_dup, "same": same,
               "reasons": rr, "prompt_unique": len(set(p["prompt"] for p in pairs))},
              open(OUT_PAIR_STATS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"已保存 {OUT_PAIRS}（{n} 对）+ 质检 {OUT_PAIR_STATS}")

    print("\n样例（前 5 对）:")
    for p in pairs[:5]:
        print(f"  [{p['reject_reason']}] chosen: {p['chosen'][:55]} || rejected: {p['rejected'][:55]}")


if __name__ == "__main__":
    main()
