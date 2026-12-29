# -*- coding: utf-8 -*-
"""RB 独立交叉复核 RA《cp5_gold_v8_ra_review.md》对 PC 黄金集 v8 的三项口径发现
（#REAL-153 并行复核，RB 数据质量维度，不采信 RA 结论、独立复算）。

RA 三项主张：
  A. 词表双计：Q1（ACK_ASK/ACK_UNDERSTAND）与 Q2（CARE）有 14 个重叠子串，
     单串即凑满 ≥2 问，203 条（33.8%）属此类。
  B. 情绪不同调：265 条（44.2%）通过 ≥2 问但 Q3=0。
  C. 情绪极性反转坏样本：gold_v8_000007（proud）对诉苦回「Thats great...」。
本脚本不 import build 脚本，直接复制其词表常量（只读性质，可审计），从产物独立复算。
"""
import json
import os
import re
from collections import Counter

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
GOLD = os.path.join(MEMORA_DATA, "processed", "role", "empathy_gold_mix_v8.json")

# ---- 与 build_empathy_gold_mix_v8.py 完全一致的常量（供审计核对）----
CARE = [
    "sorry", "apologize", "support", "here for", "comfort", "take care",
    "don't worry", "dont worry", "cheer up", "hang in there", "i'm here",
    "im here", "sending", "not alone", "i know how", "i hear", "i get it",
    "that must", "that sounds", "relate", "understand", "i'm sorry",
    "im sorry", "my dear", "what's wrong", "whats wrong", "are you okay",
    "are you alright", "i hope you", "i'll be here", "ill be here",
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
    rl = resp.lower()
    return any(k in rl for k in CARE)


def q3_match(emotion, resp):
    coarse = EMOTION_COARSE_MAP.get(emotion, "others")
    words = COARSE_EMOTION_WORDS.get(coarse, [])
    if not words:
        return False
    rl = resp.lower()
    return any(k in rl for k in words)


def main():
    data = json.load(open(GOLD, encoding="utf-8"))
    samples = data["samples"]
    n = len(samples)
    print(f"[数据] {GOLD}\n  样本数 {n}")

    # ---- A. 词表重叠（Q1 各子串 ∩ Q2 CARE）----
    q1_all = ACK_ASK + ACK_UNDERSTAND
    overlap = [k for k in CARE if k in q1_all]
    # 反向再查一遍，避免遗漏（Q1 子串在 CARE 中，且 CARE 子串在 Q1 中）
    overlap2 = [k for k in q1_all if k in CARE]
    print("\n===== A. 词表双计（Q1∩Q2 重叠子串）=====")
    print(f"  CARE 命中 Q1 的子串 {len(overlap)} 个：")
    for k in overlap:
        in_ask = k in ACK_ASK
        in_und = k in ACK_UNDERSTAND
        src = "ACK_ASK" if in_ask else ("ACK_UNDERSTAND" if in_und else "?")
        print(f"    - {k!r}  ({src})")
    print(f"  （反向核对 Q1∩CARE = {len(overlap2)} 个，一致={set(overlap)==set(overlap2)}）")

    # 双计判定：单条 response 靠「重叠子串」同时点亮 Q1 与 Q2，且不含其他独立 Q1/Q2 信号
    # 保守定义：response 命中 >=1 个重叠子串，且该重叠子串之外的 Q1 专属词/ Q2 专属词均未命中。
    q1_excl = [k for k in q1_all if k not in CARE]
    q2_excl = [k for k in CARE if k not in q1_all]
    double_only = []
    for s in samples:
        rl = s["response"].lower()
        hit_overlap = [k for k in overlap if k in rl]
        if not hit_overlap:
            continue
        has_q1_excl = any(k in rl for k in q1_excl)
        has_q2_excl = any(k in rl for k in q2_excl)
        # 双计样本：靠重叠子串点 Q1，且无 Q1 专属信号（说明 Q1 是被重叠串"借"来的）
        q1_from_overlap_only = (not has_q1_excl) and bool(hit_overlap)
        # 或靠重叠子串点 Q2，且无 Q2 专属信号
        q2_from_overlap_only = (not has_q2_excl) and bool(hit_overlap)
        if q1_from_overlap_only or q2_from_overlap_only:
            double_only.append(s)
    print(f"  靠重叠子串「单串凑 Q1/Q2」样本（保守）：{len(double_only)} 条 ({len(double_only)/n:.1%})")
    # 更宽定义：只要有重叠子串命中即算「双计风险样本」
    any_overlap = [s for s in samples if any(k in s['response'].lower() for k in overlap)]
    print(f"  含重叠子串（双计风险）样本（宽口径）：{len(any_overlap)} 条 ({len(any_overlap)/n:.1%})")

    # ---- B. 情绪不同调（Q3=0）----
    q3_zero = [s for s in samples if not q3_match(s["emotion"], s["response"])]
    print("\n===== B. 情绪不同调（Q3=0）=====")
    print(f"  Q3=0 样本：{len(q3_zero)} 条 ({len(q3_zero)/n:.1%})")
    q1_pass = sum(1 for s in q3_zero if q1_acknowledge(s["prompt"], s["response"]))
    q2_pass = sum(1 for s in q3_zero if q2_care(s["response"]))
    print(f"  其中 Q3=0 但 Q1 通过：{q1_pass}；Q2 通过：{q2_pass}（即靠 Q1+Q2 过 ≥2 问）")

    # ---- C. 极性反转坏样本核查：负向 prompt 情绪 → response 以 positive 词族为主 ----
    print("\n===== C. 情绪极性反转风险（负向 prompt → positive 回复）=====")
    neg_coarse = {"sad", "anger", "fear"}
    pos_words = COARSE_EMOTION_WORDS["positive"]
    neg_words = {w: ws for w, ws in COARSE_EMOTION_WORDS.items() if w in neg_coarse}
    flipped = []
    for s in samples:
        coarse = EMOTION_COARSE_MAP.get(s["emotion"], "others")
        if coarse not in neg_coarse:
            continue
        rl = s["response"].lower()
        pos_hit = sum(1 for k in pos_words if k in rl)
        neg_hit = sum(1 for k in neg_words[coarse] if k in rl)
        if pos_hit > 0 and neg_hit == 0:
            flipped.append(s)
    print(f"  负向 prompt 情绪 + 仅 positive 词族回复：{len(flipped)} 条")
    for s in flipped[:10]:
        print(f"    [{s['id']}|{s['emotion']}] {s['response'][:90]}")

    # ---- 定点核查 gold_v8_000007 ----
    print("\n===== 定点核查 gold_v8_000007 =====")
    for s in samples:
        if s["id"] == "gold_v8_000007":
            q1, q2, q3 = q1_acknowledge(s["prompt"], s["response"]), q2_care(s["response"]), q3_match(s["emotion"], s["response"])
            print(f"  id={s['id']} emotion={s['emotion']} 三问=({int(q1)}{int(q2)}{int(q3)})")
            print(f"  prompt: {s['prompt'][:200]}")
            print(f"  response: {s['response'][:200]}")
            rl = s["response"].lower()
            print(f"  命中 positive 词族: {[k for k in COARSE_EMOTION_WORDS['positive'] if k in rl]}")
            break

    # ---- 抽查若干「仅重叠子串」样本供人工定性 ----
    print("\n===== 仅靠重叠子串过 ≥2 问的样例（前 8）=====")
    shown = 0
    for s in double_only:
        if shown >= 8:
            break
        q1, q2, q3 = q1_acknowledge(s["prompt"], s["response"]), q2_care(s["response"]), q3_match(s["emotion"], s["response"])
        rl = s["response"].lower()
        hit = [k for k in overlap if k in rl]
        print(f"  [{s['id']}|{s['emotion']}|{int(q1)}{int(q2)}{int(q3)}|重叠{hit}] {s['response'][:100]}")
        shown += 1


if __name__ == "__main__":
    main()
