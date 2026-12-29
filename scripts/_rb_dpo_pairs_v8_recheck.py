# -*- coding: utf-8 -*-
"""RB 独立复核 PC v8 DPO 配对（响应 #REAL-158 PC 交付 + #COD-005 派发 RA 复查预检合规性）

RB 数据质量维度独立复核（不复用 PC/RA 脚本，直接读产物 + 复刻 CARE 纯化 21 词常量）：
  1. 规模 / 字段完整性 / prompt 唯一 / 同文 / rejected 消极
  2. 双侧 CARE 密度差独立复算（chosen 43.1% / rejected 33.2% / 差 9.8pp）
  3. RB 抽样定性：chosen 是否真实关怀 + rejected 是否确为坏样本（模板/碎片/废话）
"""
import json
import os
import random
from collections import Counter

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
PAIRS = os.path.join(MEMORA_DATA, "processed", "role", "empathy_dpo_pairs_v8.json")
STATS = os.path.join(MEMORA_DATA, "processed", "role", "empathy_dpo_pairs_v8_stats.json")

# ---- CARE 纯化版 21 词（与 build_empathy_gold_mix_v8.py 同口径）----
CARE = [
    "sorry", "apologize", "support", "here for", "comfort", "take care",
    "hang in there", "sending", "not alone", "relate", "understand",
    "i'm sorry", "im sorry", "my dear", "i'll be here", "ill be here",
    "you can count on", "i'll help", "ill help", "let me help", "be okay",
]

NEGATIVE_KEYWORDS = [
    "i don't care", "i dont care", "whatever", "shut up", "not my problem",
    "so what", "who cares", "i don't give", "i dont give", "leave me alone",
]

REQUIRED_FIELDS = ["id", "prompt", "prompt_text", "chosen", "rejected",
                   "persona", "role_name", "reject_reason", "source", "emotion"]


def has_care(text):
    rl = (text or "").lower()
    return any(k in rl for k in CARE)


def main():
    pairs = json.load(open(PAIRS, encoding="utf-8"))
    n = len(pairs)
    print(f"[数据] {PAIRS}")
    print(f"  配对规模 {n}（PC 报 397）")

    # ---- 1. 字段完整性 / 去重 / 同文 / 消极 ----
    print("\n===== 1. 字段 / 去重 / 同文 / 消极 =====")
    missing = Counter()
    for p in pairs:
        for f in REQUIRED_FIELDS:
            if f not in p:
                missing[f] += 1
    print(f"  字段缺失：{dict(missing)}（应全 0/不存在）")
    prompt_uniq = len(set(p["prompt"] for p in pairs))
    chosen_uniq = len(set(p["chosen"] for p in pairs))
    rejected_uniq = len(set(p["rejected"] for p in pairs))
    print(f"  prompt 唯一 {prompt_uniq}/{n}；chosen 唯一 {chosen_uniq}/{n}；rejected 唯一 {rejected_uniq}/{n}")
    same = sum(1 for p in pairs if p["chosen"].strip().lower() == p["rejected"].strip().lower())
    rej_neg = sum(1 for p in pairs if any(k in p["rejected"].lower() for k in NEGATIVE_KEYWORDS))
    print(f"  同文 chosen==rejected：{same}（应 0）；rejected 含消极：{rej_neg}（应 0）")

    # ---- 2. 双侧 CARE 密度差独立复算 ----
    print("\n===== 2. 双侧 CARE 密度差独立复算 =====")
    cho_care = sum(1 for p in pairs if has_care(p["chosen"]))
    rej_care = sum(1 for p in pairs if has_care(p["rejected"]))
    cho_dens = cho_care / n
    rej_dens = rej_care / n
    diff = abs(cho_dens - rej_dens) * 100
    print(f"  chosen CARE 密度 {cho_dens:.1%}（{cho_care}/{n}）| rejected CARE 密度 {rej_dens:.1%}（{rej_care}/{n}）")
    print(f"  双侧差 {diff:.1f}pp（须 ≤10pp）→ {'PASS' if diff <= 10 else 'FAIL'}")

    # ---- 3. rejected 构成 / S1 形态占比 ----
    print("\n===== 3. rejected 构成 / S1 形态占比 =====")
    rr = Counter(p["reject_reason"] for p in pairs)
    print(f"  reject_reason 构成：{dict(rr)}")
    s1_frag_tpl = sum(1 for p in pairs if p["reject_reason"] in ("template-repeat", "fragmented"))
    print(f"  S1 碎片/模板占比 {s1_frag_tpl}/{n} = {s1_frag_tpl/n:.1%}（PC 报 50.1%）")

    # ---- 4. 角色 / emotion 分布 ----
    print("\n===== 4. 角色 / emotion 分布 =====")
    role_cnt = Counter(p["role_name"] for p in pairs)
    emo_cnt = Counter(p["emotion"] for p in pairs)
    print(f"  角色覆盖 {len(role_cnt)} 个；emotion 细类 {len(emo_cnt)} 种")
    print(f"  emotion top8：{emo_cnt.most_common(8)}")

    # ---- 5. RB 抽样定性（seed 独立，不沿用 PC seed=42）----
    print("\n===== 5. RB 抽样定性（15 对，seed=20260823）=====")
    rng = random.Random(20260823)
    idx = sorted(rng.sample(range(n), 15))
    bad_chosen = 0
    bad_rejected = 0
    for i in idx:
        p = pairs[i]
        cc = has_care(p["chosen"])
        rc = has_care(p["rejected"])
        print(f"\n  [{p['id']}|{p['emotion']}|{p['reject_reason']}]")
        print(f"    chosen  (CARE={cc}): {p['chosen'][:100]}")
        print(f"    rejected(CARE={rc}): {p['rejected'][:100]}")

    # ---- 6. 全局 sanity：junk-template rejected 是否确为「不含 CARE 废话」 ----
    print("\n===== 6. junk-template rejected 是否确为不含 CARE =====")
    junk = [p for p in pairs if p["reject_reason"] == "junk-template"]
    junk_with_care = sum(1 for p in junk if has_care(p["rejected"]))
    print(f"  junk-template {len(junk)} 条，其中 rejected 含 CARE {junk_with_care}（应 0）")
    tpl = [p for p in pairs if p["reject_reason"] == "template-repeat"]
    tpl_with_care = sum(1 for p in tpl if has_care(p["rejected"]))
    print(f"  template-repeat {len(tpl)} 条，其中 rejected 含 CARE {tpl_with_care}（豁免，可 >0）")

    # ---- 7. 读 stats 对比 ----
    print("\n===== 7. PC stats 对比 =====")
    try:
        st = json.load(open(STATS, encoding="utf-8"))
        for k in ["n", "chosen_care_density", "rejected_care_density", "diff_pp",
                  "pass_precheck", "rejected_neg", "same", "prompt_unique", "s1_frag_tpl_ratio"]:
            print(f"    {k} = {st.get(k)}")
    except Exception as e:
        print(f"  [跳过] {e}")


if __name__ == "__main__":
    main()
