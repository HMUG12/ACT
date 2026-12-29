# -*- coding: utf-8 -*-
"""RA 预置：v8.1 DPO 配对预检合规性复查（#REAL-164 裁定③ / #RA-017/#RA-018 职责延续）

说明：本脚本为预案，待 PC 交付 v8.1 版 DPO 配对（empathy_dpo_pairs_v8_1.json，
命名以 PC 交付为准）后运行。依据：
  - #REAL-163 裁定①：chosen CARE 基准 = 24.7%（v8.1 实测）；
  - #REAL-163 裁定②：rejected 侧 ≥14.7%（-10pp 下限）或构造后达标，双侧差 ≤10pp 不变；
  - #REAL-164 裁定①：sorry 家族门槛口径 = 仅 "sorry"（不含 apologize）；
  - #RA-020 口径记录：I am sorry 开头从严口径含 i'm/im 变体（RA 30 vs PC 10）。

复查目标（独立，内联复刻口径，不复用 PC/RA build 脚本）：
  1. 规模 / 字段完整 / prompt 唯一 / 同文（chosen==rejected）；
  2. 双侧 CARE 密度差（chosen ≥24.7% / rejected ≥14.7% / 差 ≤10pp）；
  3. sorry 家族量化（仅 sorry 口径）：rejected 侧占比 + "sorry to hear"/"i am sorry"
     开头句式计数（含 i'm/im 变体从严口径）；
  4. rejected 消极回应 0 / reject_reason 构成；
  5. 方向正确性：chosen 应为真实关怀、rejected 应为模板/碎片/废话（无颠倒污染）；
  6. 抽样 12 对定性对比。

用法（PC 交付后）:
  python -u scripts/_ra_review_dpo_pairs_v8_1.py > reports/_ra_dpo_pairs_v8_1_review_raw.txt 2>&1
"""
import json
import os
import re
import sys
import random
from collections import Counter

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
PAIRS = os.path.join(MEMORA_DATA, "processed", "role", "empathy_dpo_pairs_v8_1.json")

# ---- 基准（#REAL-163/#REAL-164 终裁口径）----
CARE_BASELINE = 0.247        # chosen 基准 24.7%
REJ_FLOOR = 0.147            # rejected 下限 14.7%（-10pp）
DIFF_CAP = 10.0              # 双侧差 ≤10pp

# CARE 纯化 21 词（build_empathy_gold_mix_v8_1.py 解耦版，独立内联复刻）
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
# sorry 家族（#REAL-164：仅 sorry，不含 apologize）
SORRY_RE = re.compile(r"\bsorry\b", re.IGNORECASE)
SORRY_TO_HEAR_RE = re.compile(r"\bsorry\s+to\s+hear\b", re.IGNORECASE)
I_AM_SORRY_RE = re.compile(r"\b(?:i\s+am|i'm|im)\s+sorry\b", re.IGNORECASE)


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
    print("RA 预检：PC v8.1 DPO 配对预检合规性（#REAL-164 裁定③）")
    print(f"基准：chosen ≥{CARE_BASELINE:.1%} / rejected ≥{REJ_FLOOR:.1%} / 双侧差 ≤{DIFF_CAP:.0f}pp")
    print("=" * 72)

    # ---- 1. 规模 / 字段 ----
    print(f"\n[1] 规模: {n} 对")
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
    print(f"prompt 唯一: {len(set(prompts))}/{n} | chosen 唯一: {len(set(chosen))}/{n} | "
          f"rejected 唯一: {len(set(rejected))}/{n}（rejected 重复 = 模板化收敛信号，参考）")
    same = sum(1 for c, r in zip(chosen, rejected) if c.strip() == r.strip())
    print(f"同文（chosen==rejected）: {same}（应 0）")

    # ---- 3. 双侧 CARE 密度差（新基准）----
    print("\n[3] 双侧 CARE 密度差（chosen ≥24.7% / rejected ≥14.7% / 差 ≤10pp）")
    cd = care_density(chosen)
    rd = care_density(rejected)
    diff = (cd - rd) * 100
    print(f"chosen CARE 密度: {cd:.1%}（≥24.7% → {'PASS' if cd >= CARE_BASELINE else 'FAIL'}）")
    print(f"rejected CARE 密度: {rd:.1%}（≥14.7% → {'PASS' if rd >= REJ_FLOOR else 'FAIL'}）")
    print(f"双侧差: {diff:.1f}pp（≤10pp → {'PASS' if diff <= DIFF_CAP else 'FAIL'}）")

    # ---- 4. sorry 家族量化（#REAL-164 仅 sorry 口径 + #RA-020 从严变体）----
    print("\n[4] sorry 家族量化（门槛口径 = 仅 sorry；I am sorry 开头从严含 i'm/im）")
    for side, texts in (("chosen", chosen), ("rejected", rejected)):
        hit = sum(1 for t in texts if SORRY_RE.search(t))
        s2h = sum(1 for t in texts if SORRY_TO_HEAR_RE.search(t))
        ias = sum(1 for t in texts if I_AM_SORRY_RE.search(t))
        print(f"  {side}: sorry 命中 {hit}/{n} = {hit/n:.1%} | 'sorry to hear' {s2h} | "
              f"'i am sorry'(含变体) {ias}")

    # ---- 5. rejected 消极 / 构成 ----
    print("\n[5] rejected 消极回应 / reject_reason 构成")
    neg = sum(1 for r in rejected if any(k in r.lower() for k in NEGATIVE))
    print(f"rejected 含消极: {neg}（应 0）")
    reasons = Counter(p.get("reject_reason", "缺失") for p in pairs)
    print(f"reject_reason: {dict(reasons)}")

    # ---- 6. 方向正确性抽查 ----
    print("\n[6] 抽样 12 对定性（RA 独立 seed=20260823）")
    rng = random.Random(20260823)
    idxs = sorted(rng.sample(range(n), 12))
    for idx in idxs:
        p = pairs[idx]
        print(f"\n[{idx}] id={p['id']} emotion={p['emotion']} reason={p['reject_reason']}")
        print(f"  P: {p['prompt'][:90]}")
        print(f"  C(chosen): {p['chosen'][:110]}")
        print(f"  R(rejected): {p['rejected'][:110]}")


if __name__ == "__main__":
    main()
