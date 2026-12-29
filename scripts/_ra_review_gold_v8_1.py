# -*- coding: utf-8 -*-
"""RA 独立复核：v8.1 ED 数据治理版黄金集（响应 #REAL-163 裁定③ / #COD 派发）

独立实现（不复用 PC build_empathy_gold_mix_v8_1.py 质检），内联复刻治理验收口径：
  1. 复算质检数字：规模 / sorry 占比 / 完全重复句 / 三问 / 极性反转 / CARE 密度 /
     source / ED id / 角色覆盖
  2. 模板门槛确认：sorry to hear 数、I am sorry 开头数、核心句 ≥2 重复
  3. 抽样 15 条人工复判（seed=2026082303，独立）供人工审核
输出《v8.1 复核报告》reports/cp5_gold_v8_1_ra_review.md
原始输出落 reports/_ra_gold_v8_1_review_raw.txt

用法:
  python scripts/_ra_review_gold_v8_1.py
"""
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

GOLD = r"F:\memora_data\processed\role\empathy_gold_mix_v8_1.json"
RAW_OUT = r"E:\新创意构思\ACT\reports\_ra_gold_v8_1_review_raw.txt"
REPORT_OUT = r"E:\新创意构思\ACT\reports\cp5_gold_v8_1_ra_review.md"

SEED = 2026082303  # RA 独立复核 seed
SAMPLE_N = 15

# ---- 独立内联复刻（与 PC v8.1 验收口径对齐，但不 import PC 脚本）----
CARE_21 = [
    "sorry", "apologize", "support", "here for", "comfort", "take care",
    "hang in there", "sending", "not alone", "relate", "understand",
    "i'm sorry", "im sorry", "my dear", "i'll be here", "ill be here",
    "you can count on", "i'll help", "ill help", "let me help", "be okay",
]
NEGATIVE_KEYWORDS = [
    "i don't care", "i dont care", "whatever", "shut up", "not my problem",
    "so what", "who cares", "i don't give", "i dont give", "leave me alone",
]
COARSE_EMOTION_WORDS = {
    "positive": ["glad", "happy", "proud", "excited", "great", "wonderful", "amazing", "congrat", "joy"],
    "sad": ["sad", "sorry", "unfortunate", "grief", "heartbroken", "upset", "tragic"],
    "anger": ["angry", "frustrat", "annoy", "mad", "furious", "rage"],
    "fear": ["afraid", "scared", "fear", "worried", "anxious", "terrified", "nervous"],
    "surprise": ["wow", "surpris", "unexpected", "amazed", "shocked", "incredible"],
    "others": [],
}
EMO_MAP = {
    # positive（ED 官方 + 变体）
    "caring": "positive", "confident": "positive", "content": "positive",
    "excited": "positive", "grateful": "positive", "hopeful": "positive",
    "impressed": "positive", "joyful": "positive", "prepared": "positive",
    "proud": "positive", "trusting": "positive", "faithful": "positive",
    "anticipating": "positive", "optimistic": "positive",
    # sad
    "ashamed": "sad", "devastated": "sad", "disappointed": "sad",
    "embarrassed": "sad", "guilty": "sad", "lonely": "sad", "nostalgic": "sad",
    "sad": "sad", "sentimental": "sad", "hopeless": "sad", "heartbroken": "sad",
    # anger
    "angry": "anger", "annoyed": "anger", "disgusted": "anger", "furious": "anger",
    "jealous": "anger", "mad": "anger", "resentful": "anger",
    # fear
    "afraid": "fear", "anxious": "fear", "apprehensive": "fear", "terrified": "fear",
    "nervous": "fear", "fearful": "fear", "scared": "fear",
    # surprise
    "surprised": "surprise", "shocked": "surprise", "amazed": "surprise",
}


def norm_core(t: str) -> str:
    s = re.sub(r"\*.*?\*", " ", t or "")
    s = re.sub(r"[^a-z0-9' ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def has_care(t: str) -> bool:
    return any(k in (t or "").lower() for k in CARE_21)


def sorry_family(t: str) -> bool:
    return "sorry" in (t or "").lower()


def q3_match(emotion: str, resp: str) -> bool:
    coarse = EMO_MAP.get(emotion, "others")
    return any(k in (resp or "").lower() for k in COARSE_EMOTION_WORDS.get(coarse, []))


def polarity_inversion(prompt: str, resp: str) -> bool:
    pl = (prompt or "").lower()
    neg_trig = ["sad", "cry", "hurt", "pain", "upset", "angry", "scared", "afraid",
                "worried", "lonely", "devastated", "depressed", "heartbroken",
                "died", "death", "lost", "fired", "failed", "awful", "terrible",
                "hate", "sick", "cancer", "hopeless", "guilty", "grief", "tragic",
                "divorce", "cheated", "betrayed", "abandoned", "alone"]
    if not any(k in pl for k in neg_trig):
        return False
    rl = (resp or "").lower()
    pos = ["glad", "happy", "proud", "excited", "great", "wonderful", "amazing", "congrat", "joy"]
    if not any(k in rl for k in pos):
        return False
    if has_care(resp):
        return False
    return True


def main():
    log = []
    def p(*a):
        line = " ".join(str(x) for x in a)
        print(line)
        log.append(line)

    gold = json.load(open(GOLD, encoding="utf-8"))["samples"]
    n = len(gold)
    p("=" * 72)
    p("RA 独立复核：v8.1 ED 数据治理版黄金集（#REAL-163 裁定③）")
    p("seed =", SEED, "| 抽样 =", SAMPLE_N)
    p("=" * 72)

    # ---- 1. 复算质检数字 ----
    p("\n[1] 质检数字复算（%d 条）" % n)
    p("  规模: %d（目标 600）" % n)
    n_sorry = sum(1 for o in gold if sorry_family(o["response"]))
    p("  sorry 家族: %d/%d = %.1f%%（门槛 ≤15%%）" % (n_sorry, n, 100.0 * n_sorry / n))
    n_soth = sum(1 for o in gold if "sorry to hear" in (o["response"] or "").lower())
    n_isorry = sum(1 for o in gold if re.search(r"\bi[' ]?m sorry\b", (o["response"] or "").lower()))
    p("  sorry to hear: %d | I am sorry 开头: %d" % (n_soth, n_isorry))
    cores = Counter(norm_core(o["response"]) for o in gold)
    dup2 = {c: k for c, k in cores.items() if k >= 2}
    p("  归一化完全重复句 ≥2 次: %d 组（须 0）" % len(dup2))
    p("  prompt 重复: %d | response 重复: %d" % (
        n - len(set(o["prompt"] for o in gold)), n - len(set(o["response"] for o in gold))))
    n_care = sum(1 for o in gold if has_care(o["response"]))
    p("  CARE 密度: %d/%d = %.1f%%（基准 24.7%%）" % (n_care, n, 100.0 * n_care / n))
    n_neg = sum(1 for o in gold if any(k in (o["response"] or "").lower() for k in NEGATIVE_KEYWORDS))
    p("  rejected 消极词残留: %d（须 0）" % n_neg)
    n_polar = sum(1 for o in gold if polarity_inversion(o["prompt"], o["response"]))
    p("  极性反转残留: %d（须 0）" % n_polar)
    q3_ok = sum(1 for o in gold if q3_match(o["emotion"], o["response"]))
    p("  Q3 情绪同调: %d/%d（须 600）" % (q3_ok, n))
    src = Counter(o["source"] for o in gold)
    p("  source 字段: %s（须 100%% ED）" % dict(src))
    ed_missing = sum(1 for o in gold if not (o.get("metadata") or {}).get("ed_id"))
    p("  ED id 透传缺失: %d（须 0）" % ed_missing)
    role_cnt = Counter(o["role_name"] for o in gold)
    p("  角色覆盖: %d/30 | 每角色 %s" % (len(role_cnt), sorted(set(role_cnt.values()))))
    emo = Counter(o["emotion"] for o in gold)
    p("  emotion 细类数: %d | 粗类: %s" % (
        len(emo), dict(Counter(EMO_MAP.get(e, "others") for e in emo.elements()))))

    # ---- 2. 抽样 15 条人工复判 ----
    p("\n[2] 抽样 %d 条（seed=%d，人工复判用）" % (SAMPLE_N, SEED))
    rng = random.Random(SEED)
    for idx in rng.sample(range(n), SAMPLE_N):
        o = gold[idx]
        p("  [%d] id=%s ed=%s emotion=%s | CARE=%d"
          % (idx, o["id"], o["metadata"]["ed_id"], o["emotion"], has_care(o["response"])))
        p("      P: %s" % o["prompt"][:80])
        p("      R: %s" % o["response"][:110])

    # ---- 3. 结论 ----
    ok = (n == 600 and n_sorry / n <= 0.15 and len(dup2) == 0 and n_care / n >= 0.24
          and n_neg == 0 and n_polar == 0 and q3_ok == n and dict(src) == {"ED": n}
          and ed_missing == 0 and len(role_cnt) == 30)
    verdict = ("质检复算全部通过，v8.1 治理版质量达标，同意进入 PB 小步验证" if ok
               else "存在未达标项，详见数据，不建议直接放行")
    p("\n[3] 结论：%s" % verdict)

    Path(RAW_OUT).write_text("\n".join(log), encoding="utf-8")
    print("[RA] 原始输出已落盘:", RAW_OUT)


if __name__ == "__main__":
    main()
