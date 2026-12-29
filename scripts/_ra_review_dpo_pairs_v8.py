# -*- coding: utf-8 -*-
"""RA 复查 PC v8 DPO 配对预检合规性（#COD-005 ② / #REAL-159 并行 / #RA-017 观察点）

复查目标（独立，不复用 PC/RA build 脚本，内联复刻 CARE 纯化词表）：
  1. 规模 / 字段完整 / prompt 唯一 / 同文（chosen==rejected）；
  2. 双侧 CARE 密度差（PC 报 chosen 43.1% / rejected 33.2% / 差 9.8pp ≤10pp）；
  3. rejected 消极回应 0 / reject_reason 构成；
  4. 方向正确性：chosen 应为真实关怀、rejected 应为模板/碎片/废话（无颠倒污染）；
  5. 抽样 12 对定性对比。

用法:
  python -u scripts/_ra_review_dpo_pairs_v8.py > reports/_ra_dpo_pairs_v8_review_raw.txt 2>&1
"""
import json
import os
import sys
import random
from collections import Counter

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
PAIRS = os.path.join(MEMORA_DATA, "processed", "role", "empathy_dpo_pairs_v8.json")
STATS = os.path.join(MEMORA_DATA, "processed", "role", "empathy_dpo_pairs_v8_stats.json")

# 内联复刻 CARE 纯化 21 词（build_empathy_gold_mix_v8.py #REAL-154 解耦版，独立不 import）
CARE = [
    "sorry", "apologize", "support", "here for", "comfort", "take care",
    "hang in there", "sending", "not alone", "relate", "understand",
    "i'm sorry", "im sorry", "my dear", "i'll be here", "ill be here",
    "you can count on", "i'll help", "ill help", "let me help", "be okay",
]
NEGATIVE = [
    "i don't care", "i dont care", "whatever", "shut up", "not my problem",
    "so what", "who cares", "i don't give", "i dont give", "leave me alone",
]


def care_density(texts) -> float:
    n = len(texts)
    if n == 0:
        return 0.0
    hit = sum(1 for t in texts if any(k in t.lower() for k in CARE))
    return hit / n


def main():
    data = json.load(open(PAIRS, encoding="utf-8"))
    pairs = data["samples"] if isinstance(data, dict) and "samples" in data else data
    n = len(pairs)
    print("=" * 72)
    print("RA 复查：PC v8 DPO 配对预检合规性")
    print("=" * 72)

    # ---- 1. 规模 / 字段 ----
    print(f"\n[1] 规模: {n} 对（PC 报 397）")
    req = ["id", "prompt", "chosen", "rejected", "reject_reason", "emotion", "role_name"]
    missing = Counter()
    for p in pairs:
        for k in req:
            if k not in p or p[k] in (None, ""):
                missing[k] += 1
    print(f"字段缺失: {dict(missing) if missing else '0（无缺失）'}")

    # ---- 2. 唯一性 / 同文 ----
    print("\n[2] 唯一性 / 同文")
    prompts = [p["prompt"] for p in pairs]
    chosen = [p["chosen"] for p in pairs]
    rejected = [p["rejected"] for p in pairs]
    print(f"prompt 唯一: {len(set(prompts))}/{n} | chosen 唯一: {len(set(chosen))}/{n} | rejected 唯一: {len(set(rejected))}/{n}")
    same = sum(1 for c, r in zip(chosen, rejected) if c.strip() == r.strip())
    print(f"同文（chosen==rejected）: {same}（PC 报 0）")

    # ---- 3. 双侧 CARE 密度差 ----
    print("\n[3] 双侧 CARE 密度差（#REAL-146 预防 / #RA-017 观察点）")
    cd = care_density(chosen)
    rd = care_density(rejected)
    diff = (cd - rd) * 100
    print(f"chosen CARE 密度: {cd:.1%}（PC 报 43.1% = 171/397）")
    print(f"rejected CARE 密度: {rd:.1%}（PC 报 33.2% = 132/397）")
    print(f"双侧差: {diff:.1f}pp（PC 报 9.8pp；阈值 ≤10pp）→ {'PASS' if diff <= 10 else 'FAIL'}")

    # ---- 4. rejected 消极 / 构成 ----
    print("\n[4] rejected 消极回应 / reject_reason 构成")
    neg = sum(1 for r in rejected if any(k in r.lower() for k in NEGATIVE))
    print(f"rejected 含消极: {neg}（PC 报 0）")
    reasons = Counter(p["reject_reason"] for p in pairs)
    print(f"reject_reason: {dict(reasons)}（PC 报 template-repeat198/fragmented1/junk198）")

    # ---- 5. 方向正确性抽查 ----
    print("\n[5] 抽样 12 对定性（RA 独立 seed=20260823）")
    rng = random.Random(20260823)
    idxs = sorted(rng.sample(range(n), 12))
    for idx in idxs:
        p = pairs[idx]
        print(f"\n[{idx}] id={p['id']} emotion={p['emotion']} reason={p['reject_reason']}")
        print(f"  P: {p['prompt'][:90]}")
        print(f"  C(chosen): {p['chosen'][:110]}")
        print(f"  R(rejected): {p['rejected'][:110]}")

    # ---- 6. rejected 含 CARE 的形态核查（防「真实关怀误当 rejected」）----
    print("\n[6] rejected 含 CARE 的形态核查（抽样 5 条，确认确为模板化共情而非真实关怀）")
    care_rej = [i for i, r in enumerate(rejected) if any(k in r.lower() for k in CARE)]
    print(f"rejected 含 CARE: {len(care_rej)} 条（PC 报 132）")
    rng2 = random.Random(1)
    for idx in rng2.sample(care_rej, min(5, len(care_rej))):
        p = pairs[idx]
        print(f"\n[{idx}] id={p['id']} reason={p['reject_reason']}")
        print(f"  R: {p['rejected'][:140]}")


if __name__ == "__main__":
    main()
