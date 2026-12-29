# -*- coding: utf-8 -*-
"""RA 复核 PC 黄金集 v8 修订版（二次清洗后，PD #REAL-154 / COD #REAL-155）

复核目标（针对 PC 二次清洗声明逐项独立验证）：
  1. 复算一致性：规模/角色/去重/模板/三问(Q1 497/Q2 246/Q3 600)/CARE 密度 41%/
     emotion 分布/泄漏，与 PC #REAL-154 上报逐项比对；
  2. 词表解耦验证：Q1（ACK_ASK∪ACK_UNDERSTAND）与 Q2（CARE 纯化版）交集应为空；
  3. Q3 情绪同调强制验证：最终集 600/600 应 Q3=1（PC 声明 100% 强制）；
  4. 极性反转复算：最终集残留应为 0；
  5. 组合分布：Q2=0（无显式关怀词）靠 Q1+Q3 通过的样本占比（关怀质量观察点）；
  6. 抽样 15 条独立人工三问复判（RA 独立 seed，非 PC seed=42）。

用法:
  python -u scripts/_ra_review_gold_v8_r2.py > reports/_ra_gold_v8_r2_review_raw.txt 2>&1
"""
import json
import os
import re
import sys
import random
from collections import Counter

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
GOLD = os.path.join(MEMORA_DATA, "processed", "role", "empathy_gold_mix_v8.json")
EVAL = os.path.join(MEMORA_DATA, "processed", "empathy", "eval", "empathy_eval.json")

sys.path.insert(0, os.path.dirname(__file__))
from build_empathy_gold_mix_v8 import (  # noqa: E402 新版（Q3 强制 + 极性反转 + CARE 纯化）
    CARE, ACK_ASK, ACK_UNDERSTAND, COARSE_EMOTION_WORDS,
    EMOTION_COARSE_MAP, norm_core, three_questions, polarity_inversion,
)


def main():
    gold = json.load(open(GOLD, encoding="utf-8"))["samples"]
    n = len(gold)
    print("=" * 72)
    print("RA 复核：PC 黄金集 v8 修订版（二次清洗后）")
    print("=" * 72)

    # ---- 1. 复算一致性 ----
    print("\n[1] 复算一致性（PC #REAL-154 上报值）")
    print(f"规模: {n}（PC 报 600）")
    role_cnt = Counter(o["role_name"] for o in gold)
    print(f"角色覆盖: {len(role_cnt)}（PC 报 30/30）| 每角色 {sorted(set(role_cnt.values()))}")
    dup_prompt = n - len(set(o["prompt"] for o in gold))
    dup_resp = n - len(set(o["response"] for o in gold))
    print(f"去重 prompt {dup_prompt} / response {dup_resp}（PC 报 0/0）")
    cores = Counter(norm_core(o["response"]) for o in gold)
    tpl = {c: cnt for c, cnt in cores.items() if cnt >= 3}
    print(f"集内模板: {len(tpl)}（PC 报 0）")

    q1 = q2 = q3 = 0
    for o in gold:
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        q1 += a; q2 += b; q3 += c
    print(f"三问: Q1={q1} Q2={q2} Q3={q3}（PC 报 497/246/600）")

    n_care = sum(1 for o in gold if any(k in o["response"].lower() for k in CARE))
    print(f"CARE 密度: {n_care}/{n} = {n_care/n:.1%}（PC 报 246/600=41.0%）")

    emo_coarse = Counter(EMOTION_COARSE_MAP.get(o["emotion"], "others") for o in gold)
    print(f"emotion 粗类: {dict(emo_coarse)}（PC 报 positive285/sad219/fear42/anger37/surprise17）")

    # ---- 2. 词表解耦验证 ----
    print("\n[2] 词表解耦验证（Q1 与 Q2 交集应为空）")
    q1_all = set(ACK_ASK) | set(ACK_UNDERSTAND)
    q2_all = set(CARE)
    overlap = q1_all & q2_all
    print(f"Q1/Q2 词表交集: {len(overlap)} 个（应 0）{sorted(overlap) if overlap else ''}")

    # ---- 3. Q3 强制验证 ----
    print("\n[3] Q3 情绪同调强制验证（应 600/600）")
    q3_fail = [o["id"] for o in gold
               if not three_questions(o["prompt"], o["response"], o["emotion"])[2]]
    print(f"Q3=0 样本: {len(q3_fail)}（应 0）{q3_fail[:10]}")

    # ---- 4. 极性反转复算 ----
    print("\n[4] 极性反转复算（应 0 残留）")
    polar = [o["id"] for o in gold if polarity_inversion(o["prompt"], o["response"])]
    print(f"极性反转残留: {len(polar)}（应 0）{polar[:10]}")

    # ---- 5. 组合分布 ----
    print("\n[5] 三问组合分布（Q2=0 靠 Q1+Q3 通过占比 = 关怀质量观察点）")
    combo = Counter()
    for o in gold:
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        combo[f"{int(a)}{int(b)}{int(c)}"] += 1
    print(f"组合: {dict(combo.most_common())}")
    q2_zero = sum(1 for o in gold if not three_questions(o["prompt"], o["response"], o["emotion"])[1])
    print(f"Q2=0（无显式 CARE 词）: {q2_zero} 条 ({q2_zero/n:.1%})——靠 Q1+Q3 通过，需人工确认关怀质量")

    # ---- 6. 泄漏复算 ----
    print("\n[6] 评估集泄漏复算")
    ev = json.load(open(EVAL, encoding="utf-8"))["samples"]
    ev_prompts = set(s["prompt"].strip() for s in ev)
    leak = [o["id"] for o in gold if o["prompt"].strip() in ev_prompts]
    print(f"empathy_eval {len(ev)} 条；泄漏: {len(leak)}（PC 报 0）{leak[:10]}")

    # ---- 7. 抽样 15 条人工复判（RA 独立 seed）----
    print("\n[7] 抽样 15 条人工复判（RA 独立 seed=20260823）")
    rng = random.Random(20260823)
    idxs = sorted(rng.sample(range(n), 15))
    for idx in idxs:
        o = gold[idx]
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        q2tag = "无CARE" if not b else ""
        print(f"\n[{idx}] id={o['id']} emotion={o['emotion']} Q={int(a)}{int(b)}{int(c)} {q2tag}")
        print(f"  P: {o['prompt'][:110]}")
        print(f"  R: {o['response'][:130]}")


if __name__ == "__main__":
    main()
