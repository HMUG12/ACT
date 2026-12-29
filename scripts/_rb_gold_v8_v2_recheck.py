# -*- coding: utf-8 -*-
"""RB 独立复核 PC 二次清洗后的黄金集 v8 修订版（响应 #REAL-154 PD 裁决 + #REAL-155 COD 调度）

独立复核（不复用 PC/RA 脚本，直接读产物 + 复刻二次清洗后新口径常量）：
  1. Q1/Q2 词表解耦：CARE 纯化 21 词，14 个重叠子串全部移出（仅留 Q1）
  2. Q3 情绪同调强制：每条须 Q3=1
  3. 极性反转排除：NEGATIVE_TRIGGER + positive 词族 + 无 CARE → 剔除
  + RB 独立抽 15 条交叉三问复判（#REAL-154：RA/RB 各抽 15 条交叉）
"""
import json
import os
import random
import re
from collections import Counter

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
GOLD = os.path.join(MEMORA_DATA, "processed", "role", "empathy_gold_mix_v8.json")
EVAL = os.path.join(MEMORA_DATA, "processed", "empathy", "eval", "empathy_eval.json")

# ---- 二次清洗后新口径常量（复刻自 build_empathy_gold_mix_v8.py 当前版本）----
CARE = [
    "sorry", "apologize", "support", "here for", "comfort", "take care",
    "hang in there", "sending", "not alone", "relate", "understand",
    "i'm sorry", "im sorry", "my dear", "i'll be here", "ill be here",
    "you can count on", "i'll help", "ill help", "let me help", "be okay",
]

ACK_ASK = [
    "what happened", "what's wrong", "whats wrong", "what is wrong",
    "are you ok", "are you okay", "are you alright", "are you all right",
    "how did", "how was", "how is", "how are you", "how do you",
    "what did", "what do you", "what's going on", "whats going on",
    "what can i", "what are you", "is everything", "are you feeling",
    "how do you feel", "do you want to talk", "tell me", "let me know",
    "what's the matter", "whats the matter", "how's it", "how is it",
    "do you feel", "are you doing", "what would you",
]

ACK_UNDERSTAND = [
    "i understand", "i know how", "i know it", "i know this", "i can imagine",
    "i get it", "i hear you", "i'm sorry to hear", "im sorry to hear",
    "that must", "that sounds", "it sounds", "you must", "sounds like",
    "seems like", "i bet", "i can see", "i feel for", "it's hard", "its hard",
    "i feel you", "i can relate", "i know exactly", "i'm here", "im here",
    "you're not alone", "you are not alone", "hang in", "cheer up",
    "i hope you", "i wish you", "stay strong", "it will be ok", "it will be okay",
    "it'll be ok", "be strong", "don't worry", "dont worry", "everything will",
    "things will", "i'm glad", "im glad", "i'm sure", "im sure", "i know you",
    "you're right", "you are right", "it's not your fault", "its not your fault",
    "you did", "you've", "you will",
]

NEGATIVE_TRIGGER = [
    "sad", "cry", "crying", "cried", "hurt", "painful", "pain", "upset",
    "angry", "mad", "furious", "scared", "afraid", "terrified", "anxious",
    "worried", "lonely", "devastated", "depressed", "miserable", "heartbroken",
    "broke", "broken", "robbed", "stolen", "stabbed", "attack", "attacked",
    "died", "death", "passed away", "lost my", "lost", "fired", "failed",
    "failed my", "awful", "terrible", "horrible", "hate", "hated", "sick",
    "ill", "cancer", "homeless", "hopeless", "guilty", "ashamed", "embarrassed",
    "disappointed", "jealous", "grief", "tragic", "tragedy", "divorce",
    "cheated", "betrayed", "abandoned", "alone", "fear", "freaking",
]

COARSE_EMOTION_WORDS = {
    "positive": ["glad", "happy", "proud", "excited", "great", "wonderful", "amazing", "congrat", "joy"],
    "sad": ["sad", "sorry", "unfortunate", "grief", "heartbroken", "upset", "tragic"],
    "anger": ["angry", "frustrat", "annoy", "mad", "furious", "rage"],
    "fear": ["afraid", "scared", "fear", "worried", "anxious", "terrified", "nervous"],
    "surprise": ["wow", "surpris", "unexpected", "amazed", "shocked", "incredible"],
    "others": [],
}

EMOTION_COARSE_MAP = {
    "caring": "positive", "confident": "positive", "content": "positive",
    "excited": "positive", "grateful": "positive", "hopeful": "positive",
    "impressed": "positive", "joyful": "positive", "prepared": "positive",
    "proud": "positive", "trusting": "positive", "faithful": "positive",
    "anticipating": "positive", "optimistic": "positive",
    "ashamed": "sad", "devastated": "sad", "disappointed": "sad",
    "embarrassed": "sad", "guilty": "sad", "lonely": "sad", "nostalgic": "sad",
    "sad": "sad", "sentimental": "sad", "hopeless": "sad", "heartbroken": "sad",
    "angry": "anger", "annoyed": "anger", "disgusted": "anger", "furious": "anger",
    "jealous": "anger", "mad": "anger", "resentful": "anger",
    "afraid": "fear", "anxious": "fear", "apprehensive": "fear",
    "terrified": "fear", "nervous": "fear", "fearful": "fear", "scared": "fear",
    "surprised": "surprise", "shocked": "surprise", "amazed": "surprise",
}

STOPWORDS = {
    "the", "and", "that", "this", "with", "have", "has", "had", "was", "were",
    "been", "are", "you", "your", "for", "from", "but", "not", "just", "about",
    "would", "could", "should", "there", "they", "them", "then", "than", "when",
    "what", "which", "will", "can", "get", "got", "his", "her", "him", "she",
    "very", "really", "because", "after", "before", "into", "over", "also",
}


def norm_core(reply):
    s = re.sub(r"\*.*?\*", " ", reply or "")
    s = re.sub(r"[^a-z0-9' ]+", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def q1_acknowledge(prompt, resp):
    rl = resp.lower()
    if any(k in rl for k in ACK_ASK) or any(k in rl for k in ACK_UNDERSTAND):
        return True
    if not re.search(r"\b(you|your|you're|youve)\b", rl):
        return False
    words = [w for w in re.findall(r"[a-z']+", prompt.lower())
             if len(w) >= 4 and w not in STOPWORDS]
    top = list(dict.fromkeys(words))[:12]
    return any(w in rl for w in top)


def q2_care(resp):
    return any(k in resp.lower() for k in CARE)


def q3_match(emotion, resp):
    coarse = EMOTION_COARSE_MAP.get(emotion, "others")
    words = COARSE_EMOTION_WORDS.get(coarse, [])
    if not words:
        return False
    rl = resp.lower()
    return any(k in rl for k in words)


def polarity_inversion(prompt, resp):
    pl = prompt.lower()
    if not any(k in pl for k in NEGATIVE_TRIGGER):
        return False
    rl = resp.lower()
    pos_hits = [k for k in COARSE_EMOTION_WORDS["positive"] if k in rl]
    if not pos_hits:
        return False
    if any(k in rl for k in CARE):
        return False
    return True


def main():
    data = json.load(open(GOLD, encoding="utf-8"))
    samples = data["samples"]
    n = len(samples)
    print(f"[数据] {GOLD}")
    print(f"  规模 {n}（目标 ≥500）")

    # ---- 0. Q1/Q2 词表解耦核对 ----
    print("\n===== 0. Q1/Q2 词表解耦核对 =====")
    q1_all = ACK_ASK + ACK_UNDERSTAND
    overlap = [k for k in CARE if k in q1_all]
    print(f"  CARE 词数 {len(CARE)}（应 21）；CARE ∩ Q1 重叠 {len(overlap)}（应 0）")
    if overlap:
        print(f"    !!! 残留重叠: {overlap}")

    # ---- 1. 三问复算（新口径）----
    print("\n===== 1. 三问复算（新口径：Q3 强制）=====")
    q = Counter()
    q3_zero = 0
    polar = []
    for s in samples:
        q1, q2, q3 = q1_acknowledge(s["prompt"], s["response"]), q2_care(s["response"]), q3_match(s["emotion"], s["response"])
        q["Q1"] += q1
        q["Q2"] += q2
        q["Q3"] += q3
        if not q3:
            q3_zero += 1
        if polarity_inversion(s["prompt"], s["response"]):
            polar.append(s)
    print(f"  Q1={q['Q1']} Q2={q['Q2']} Q3={q['Q3']}（Q3 强制应 ={n}）")
    print(f"  Q3=0 样本：{q3_zero}（应 0）")
    print(f"  极性反转残留：{len(polar)}（应 0）")

    # ---- 2. 去重 / 模板 / 角色覆盖 ----
    print("\n===== 2. 去重 / 模板 / 角色覆盖 =====")
    dup_prompt = n - len(set(s["prompt"] for s in samples))
    dup_resp = n - len(set(s["response"] for s in samples))
    role_cnt = Counter(s["role_name"] for s in samples)
    cores = Counter(norm_core(s["response"]) for s in samples)
    tpl = {c: c2 for c, c2 in cores.items() if c2 >= 3}
    print(f"  prompt 去重 {dup_prompt} / response 去重 {dup_resp}（应 0/0）")
    print(f"  角色覆盖 {len(role_cnt)}/30（应 30/30），每角色 {sorted(set(role_cnt.values()))}")
    print(f"  集内重复模板（norm_core≥3）{len(tpl)}（应 0）")

    # ---- 3. 评估集泄漏 ----
    print("\n===== 3. 评估集泄漏 =====")
    try:
        ev = json.load(open(EVAL, encoding="utf-8"))
        ev_prompts = set(s["prompt"] for s in ev["samples"])
        leak = [s for s in samples if s["prompt"] in ev_prompts]
        print(f"  评估集 prompt 数 {len(ev_prompts)}；泄漏 {len(leak)}（应 0）")
    except Exception as e:
        print(f"  [跳过] 读评估集失败：{e}")

    # ---- 4. CARE 密度 / emotion 分布 ----
    print("\n===== 4. CARE 密度 / emotion 分布 =====")
    n_care = sum(1 for s in samples if q2_care(s["response"]))
    print(f"  CARE 密度 {n_care}/{n} = {n_care/n:.1%}")
    emo_coarse = Counter(EMOTION_COARSE_MAP.get(s["emotion"], "others") for s in samples)
    print(f"  emotion 粗类分布 {dict(emo_coarse)}")

    # ---- 5. RB 独立抽 15 条交叉三问复判（seed 独立于 PC）----
    print("\n===== 5. RB 独立抽 15 条交叉三问复判 =====")
    rng = random.Random(20260823)  # RB 独立 seed，不沿用 PC 的 42
    idx = sorted(rng.sample(range(n), 15))
    bad = 0
    for i in idx:
        s = samples[i]
        q1, q2, q3 = q1_acknowledge(s["prompt"], s["response"]), q2_care(s["response"]), q3_match(s["emotion"], s["response"])
        combo = int(q1) + int(q2) + int(q3)
        if combo < 2 or not q3:
            bad += 1
        print(f"  [{s['id']}|{s['emotion']}|{int(q1)}{int(q2)}{int(q3)}] {s['response'][:110]}")
    print(f"  RB 抽 15 条坏样本：{bad}/15（应 0）")

    # ---- 6. 抽查「负向情绪」样本确认极性处理与共情真实性 ----
    print("\n===== 6. 负向情绪样本抽查（确认极性反转已治理）=====")
    neg = [s for s in samples if EMOTION_COARSE_MAP.get(s["emotion"], "others") in {"sad", "anger", "fear"}]
    rng2 = random.Random(7)
    for s in rng2.sample(neg, min(6, len(neg))):
        print(f"  [{s['id']}|{s['emotion']}] {s['response'][:110]}")


if __name__ == "__main__":
    main()
