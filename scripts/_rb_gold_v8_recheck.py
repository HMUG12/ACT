# -*- coding: utf-8 -*-
"""RB 独立复核 PC 黄金集 empathy_gold_mix_v8.json（响应 #REAL-153 复核指派）

独立于 PC 的 build 脚本，直接读产物 + 数据源交叉验证：
1. 规模 / 字段完整性 / 角色覆盖 / 去重 / emotion 分布
2. 评估集泄漏（对比 empathy_eval prompt 交集）
3. Q2 CARE 密度 + Q3 情绪同调独立复算
4. 抽查样本输出（供人工三问复判）
"""
import json
import os
from collections import Counter

MEMORA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
GOLD = os.path.join(MEMORA, "processed", "role", "empathy_gold_mix_v8.json")
EVAL = os.path.join(MEMORA, "processed", "empathy", "eval", "empathy_eval.json")

gold = json.load(open(GOLD, encoding="utf-8"))["samples"]
ev = json.load(open(EVAL, encoding="utf-8"))["samples"]

print("=" * 64)
print("RB 独立复核：empathy_gold_mix_v8.json")
print("=" * 64)

# 1. 规模 + 字段
print(f"[1] 规模: {len(gold)} 条（目标 >=500）")
fields = {"id", "prompt", "prompt_text", "response", "role_name", "persona", "source", "emotion"}
missing = sum(1 for o in gold if not fields.issubset(o.keys()))
print(f"    字段完整性: 缺失字段样本 {missing}（须 0）")

# 2. 角色覆盖
role_cnt = Counter(o["role_name"] for o in gold)
print(f"[2] 角色覆盖: {len(role_cnt)}/30 | 每角色样本数 {sorted(set(role_cnt.values()))}")

# 3. 去重
dup_prompt = len(gold) - len(set(o["prompt"] for o in gold))
dup_resp = len(gold) - len(set(o["response"] for o in gold))
print(f"[3] 去重: prompt 重复 {dup_prompt} | response 重复 {dup_resp}（须 0）")

# 4. emotion 粗类分布
COARSE_MAP = {
    "caring": "positive", "confident": "positive", "content": "positive", "excited": "positive",
    "grateful": "positive", "hopeful": "positive", "impressed": "positive", "joyful": "positive",
    "prepared": "positive", "proud": "positive", "trusting": "positive", "faithful": "positive",
    "anticipating": "positive", "optimistic": "positive",
    "ashamed": "sad", "devastated": "sad", "disappointed": "sad", "embarrassed": "sad",
    "guilty": "sad", "lonely": "sad", "nostalgic": "sad", "sad": "sad", "sentimental": "sad",
    "hopeless": "sad", "heartbroken": "sad",
    "angry": "anger", "annoyed": "anger", "disgusted": "anger", "furious": "anger",
    "jealous": "anger", "mad": "anger", "resentful": "anger",
    "afraid": "fear", "anxious": "fear", "apprehensive": "fear", "terrified": "fear",
    "nervous": "fear", "fearful": "fear", "scared": "fear",
    "surprised": "surprise", "shocked": "surprise", "amazed": "surprise",
}
emo_coarse = Counter(COARSE_MAP.get(o["emotion"], "others") for o in gold)
print(f"[4] emotion 粗类分布: {dict(emo_coarse)}（PC 报告 positive227/sad217/anger75/fear60/surprise21）")

# 5. 评估集泄漏（prompt 交集）
ev_prompts = set(o["prompt"] for o in ev)
leak = sum(1 for o in gold if o["prompt"] in ev_prompts)
print(f"[5] 评估集泄漏: {leak} 条与 empathy_eval prompt 重叠（须 0）")
ev200 = set(o["prompt"] for o in ev[:200])
leak200 = sum(1 for o in gold if o["prompt"] in ev200)
print(f"    与评估前 200 条重叠: {leak200}（须 0）")

# 6. Q2 CARE 密度独立复算
CARE = [
    "sorry", "apologize", "support", "here for", "comfort", "take care", "don't worry",
    "dont worry", "cheer up", "hang in there", "i'm here", "im here", "sending",
    "not alone", "i know how", "i hear", "i get it", "that must", "that sounds",
    "relate", "understand", "i'm sorry", "im sorry", "my dear", "what's wrong",
    "whats wrong", "are you okay", "are you alright", "i hope you", "i'll be here",
    "ill be here", "you can count on", "i'll help", "ill help", "let me help", "be okay",
]
n_care = sum(1 for o in gold if any(k in o["response"].lower() for k in CARE))
print(f"[6] Q2 CARE 密度: {n_care}/{len(gold)} = {n_care/len(gold):.1%}（PC 报告 442/600=73.7%）")

# 7. Q3 情绪同调独立复算
COARSE_WORDS = {
    "positive": ["glad", "happy", "proud", "excited", "great", "wonderful", "amazing", "congrat", "joy"],
    "sad": ["sad", "sorry", "unfortunate", "grief", "heartbroken", "upset", "tragic"],
    "anger": ["angry", "frustrat", "annoy", "mad", "furious", "rage"],
    "fear": ["afraid", "scared", "fear", "worried", "anxious", "terrified", "nervous"],
    "surprise": ["wow", "surpris", "unexpected", "amazed", "shocked", "incredible"],
    "others": [],
}
n_q3 = 0
for o in gold:
    coarse = COARSE_MAP.get(o["emotion"], "others")
    words = COARSE_WORDS.get(coarse, [])
    if words and any(k in o["response"].lower() for k in words):
        n_q3 += 1
print(f"[7] Q3 情绪同调: {n_q3}/{len(gold)} = {n_q3/len(gold):.1%}（PC 报告 335/600=55.8%）")

# 8. 抽查样本输出（seed 无关，取均匀抽样）
print("\n[8] 独立抽查 12 条（均匀抽样，供人工三问复判）")
step = len(gold) // 12
for i in range(0, len(gold), step):
    o = gold[i]
    print(f"  [{i}] {o['id']} | {o['emotion']} | role={o['role_name']}")
    print(f"      P: {o['prompt'][:75]}")
    print(f"      R: {o['response'][:110]}")
