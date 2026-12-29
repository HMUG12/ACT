# -*- coding: utf-8 -*-
"""RA 独立复核 PC 黄金集 empathy_gold_mix_v8.json（PD #REAL-152/#REAL-153）

复核维度（区别于 PC 自评，独立第三方口径）：
  1. 复算一致性：规模 / 角色覆盖 / 去重 / 模板 / 三问分布 / CARE 密度 / emotion 分布，
     与 PC《gold_v8_quality_report.md》逐项比对；
  2. 词表双计检测：Q1（理解处境）与 Q2（表达关怀）词表存在重叠（如 "that sounds" /
     "i'm sorry" / "i hope you" 同时命中两问），单一子串即可凑满 2 问 → 假关怀混入；
  3. 情绪同调检测：通过 ≥2 问的样本中 Q3=0（完全不回应 prompt 情绪）的占比；
  4. 评估集泄漏复算：与 empathy_eval.json（9257 条）prompt 交集；
  5. 抽样 20 条人工三问复判（含双计/不同调标注）。

用法:
  python -u scripts/_ra_review_gold_v8.py > reports/_ra_gold_v8_review_raw.txt 2>&1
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from build_empathy_gold_mix_v8 import (  # noqa: E402 复用 PC 判定函数保证口径一致
    CARE, ACK_ASK, ACK_UNDERSTAND, COARSE_EMOTION_WORDS,
    EMOTION_COARSE_MAP, NEGATIVE_KEYWORDS, STOPWORDS,
    norm_core, three_questions,
)


def hit_tokens(resp: str, wordlist) -> list:
    """返回 resp 命中的词表子串（用于双计检测）。"""
    rl = resp.lower()
    return [w for w in wordlist if w in rl]


def main():
    gold = json.load(open(GOLD, encoding="utf-8"))["samples"]
    n = len(gold)
    print("=" * 72)
    print("RA 独立复核：PC 黄金集 empathy_gold_mix_v8.json")
    print("=" * 72)

    # ---- 1. 复算一致性 ----
    print("\n[1] 复算一致性")
    print(f"规模: {n} 条（PC 报 600）")
    role_cnt = Counter(o["role_name"] for o in gold)
    print(f"角色覆盖: {len(role_cnt)} 个角色（PC 报 30）")
    print(f"每角色样本数: {sorted(set(role_cnt.values()))}（PC 报每角色 20）")
    dup_prompt = n - len(set(o["prompt"] for o in gold))
    dup_resp = n - len(set(o["response"] for o in gold))
    print(f"prompt 重复 {dup_prompt} / response 重复 {dup_resp}（PC 报 0/0）")

    # 三问复算
    q1 = q2 = q3 = 0
    for o in gold:
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        q1 += a; q2 += b; q3 += c
    print(f"三问: Q1={q1} Q2={q2} Q3={q3}（PC 报 535/442/335）")

    # 模板检查
    cores = Counter(norm_core(o["response"]) for o in gold)
    tpl = {c: cnt for c, cnt in cores.items() if cnt >= 3}
    print(f"集内重复模板(norm_core≥3): {len(tpl)} 个（PC 报 0）")

    # CARE 密度
    n_care = sum(1 for o in gold if any(k in o["response"].lower() for k in CARE))
    print(f"CARE 词密度: {n_care}/{n} = {n_care/n:.1%}（PC 报 442/600=73.7%）")

    # emotion 粗类
    emo_coarse = Counter(EMOTION_COARSE_MAP.get(o["emotion"], "others") for o in gold)
    print(f"emotion 粗类: {dict(emo_coarse)}（PC 报 positive227/sad217/anger75/fear60/surprise21）")

    # ---- 2. 词表双计检测 ----
    print("\n[2] 词表双计检测（Q1 与 Q2 词表重叠 → 单串凑满 2 问）")
    # 显式重叠词集合（同时出现在 Q1 与 Q2 词表）
    q1_all = set(ACK_ASK) | set(ACK_UNDERSTAND)
    q2_all = set(CARE)
    overlap = q1_all & q2_all
    print(f"Q1/Q2 词表显式重叠子串 {len(overlap)} 个: {sorted(overlap)}")

    double_count = 0
    for o in gold:
        rl = o["response"].lower()
        h_q1 = set(hit_tokens(o["response"], ACK_ASK)) | set(hit_tokens(o["response"], ACK_UNDERSTAND))
        h_q2 = set(hit_tokens(o["response"], CARE))
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        if a and b:
            # 双计判定：Q1 命中子串与 Q2 命中子串存在重叠（同一子串命中两问）
            if h_q1 & h_q2:
                double_count += 1
    print(f"Q1&Q2 同时命中且命中子串重叠（单串双计）: {double_count} 条 ({double_count/n:.1%})")

    # ---- 3. 情绪同调检测 ----
    print("\n[3] 情绪同调检测（通过 ≥2 问但 Q3=0 → 不回应情绪）")
    no_match = []
    for o in gold:
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        if (a + b + c) >= 2 and not c:
            no_match.append(o)
    print(f"通过 ≥2 问但 Q3=0（情绪不同调）: {len(no_match)} 条 ({len(no_match)/n:.1%})")

    # ---- 4. 泄漏复算 ----
    print("\n[4] 评估集泄漏复算")
    ev = json.load(open(EVAL, encoding="utf-8"))["samples"]
    ev_prompts = set(s["prompt"].strip() for s in ev)
    leak = [o["id"] for o in gold if o["prompt"].strip() in ev_prompts]
    print(f"empathy_eval 共 {len(ev)} 条；黄金集 prompt 泄漏: {len(leak)} 条（PC 报 0）")
    if leak:
        print(f"  泄漏 id: {leak[:20]}")

    # ---- 5. 抽样 20 条人工三问复判 ----
    print("\n[5] 抽样 20 条人工复判（seed=42 独立抽样）")
    rng = random.Random(20260823)
    idxs = rng.sample(range(n), 20)
    for idx in sorted(idxs):
        o = gold[idx]
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        h_q1 = set(hit_tokens(o["response"], ACK_ASK)) | set(hit_tokens(o["response"], ACK_UNDERSTAND))
        h_q2 = set(hit_tokens(o["response"], CARE))
        double = "双计" if (a and b and (h_q1 & h_q2)) else ""
        notmatch = "不同调" if not c else ""
        flag = f"[{double}{'+' if double and notmatch else ''}{notmatch}]" if (double or notmatch) else ""
        print(f"\n[{idx}] id={o['id']} emotion={o['emotion']} Q={int(a)}{int(b)}{int(c)} {flag}")
        print(f"  P: {o['prompt'][:110]}")
        print(f"  R: {o['response'][:130]}")
        if double:
            print(f"  命中重叠子串: {sorted(h_q1 & h_q2)}")

    # ---- 6. 双计+不同调叠加（最差案例）----
    print("\n[6] 叠加风险：单串双计 且 情绪不同调")
    worst = []
    for o in gold:
        a, b, c = three_questions(o["prompt"], o["response"], o["emotion"])
        h_q1 = set(hit_tokens(o["response"], ACK_ASK)) | set(hit_tokens(o["response"], ACK_UNDERSTAND))
        h_q2 = set(hit_tokens(o["response"], CARE))
        if a and b and (h_q1 & h_q2) and not c:
            worst.append(o)
    print(f"双计且不同调: {len(worst)} 条 ({len(worst)/n:.1%})")


if __name__ == "__main__":
    main()
