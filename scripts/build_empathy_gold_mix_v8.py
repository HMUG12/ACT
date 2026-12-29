# -*- coding: utf-8 -*-
"""PC 任务：重建黄金集 empathy_gold_mix_v8.json（PD #REAL-152 + RA #REAL-154 复核修订）

目标：从 EmpatheticDialogues（empathy_train.json，58734 条）筛 ≥500 条
「真实关怀回复」黄金集，替代 v5 的 194 条 PIPPA 混合黄金（#REAL-150 数据层根因：
PIPPA 角色话术非真实关怀）。禁用 PIPPA，角色化靠 persona 前缀双注入。

筛选标准（真实关怀三问；RA #REAL-154 复核修订版，透明可复现）：
  Q1 理解处境 acknowledge：询问/关切句（ACK_ASK）或 回应/理解句（ACK_UNDERSTAND）
     或（第二人称指向 + prompt 场景词回响）
  Q2 表达关怀 care：CARE 词表命中（纯化版：剔除 14 个与 Q1 重叠子串，杜绝单串双计）
  Q3 情绪同调 match：response 含与 prompt emotion 同粗类的情绪词（**强制，RA 复核②**）
通过标准：Q1+Q2+Q3 ≥ 2 且 Q3=1
排除：模板化（norm_core 跨样本 ≥3 次，S1 规则）、碎片化（星号 ≥4）、
      消极回应（NEGATIVE_KEYWORDS）、response 过短（<15 词）、
      **极性反转**（负向 prompt + 正向 response 且无关怀 → RA 复核②，如 "Thats great" 对诉苦）

角色化：role_core_v3 30 角色池轮询分配（seed=42，覆盖 ≥25/30，同角色 ≤30 条）；
persona 前缀双注入 = PERSONA_TEMPLATE + "User: {prompt}\\nAssistant: "。

用法:
  python scripts/build_empathy_gold_mix_v8.py
"""
import json
import os
import random
import re
from collections import Counter

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
EMPATHY_TRAIN = os.path.join(MEMORA_DATA, "processed", "empathy", "empathy_train.json")
ROLE_CORE_V3 = os.path.join(MEMORA_DATA, "processed", "role", "role_core_v3.json")
OUT_PATH = os.path.join(MEMORA_DATA, "processed", "role", "empathy_gold_mix_v8.json")

PERSONA_TEMPLATE = "[角色设定] 你是「{role_name}」：{persona}\n"
USER_PREFIX = "User: "
ASSISTANT_PREFIX = "Assistant: "

MIN_RESP_WORDS = 15          # response 过短阈值（PD #REAL-152）
REPEAT_TEMPLATE_MIN = 3      # 模板判定：norm_core 跨样本 ≥3 次（S1 口径）
FRAGMENT_STAR_MIN = 4        # 碎片化：星号 ≥4（S1 口径）
TARGET_N = 600               # 目标规模（≥500；600 使 30 角色每角色 20 条）
MAX_PER_ROLE = 30            # 同角色样本上限

# ---- 明确关怀表达（Q2，纯化版：剔除与 Q1 重叠的 14 子串，RA #REAL-154 复核①）----
# 原 v8 与 ACK 重叠子串（are you alright/are you okay/cheer up/don't worry/dont worry/
# i get it/i hope you/i know how/i'm here/im here/that must/that sounds/what's wrong/
# whats wrong）全部仅保留在 Q1（理解处境），避免「单串双计凑满 2 问」（RA 发现 33.8%）。
CARE = [
    "sorry", "apologize", "support", "here for", "comfort", "take care",
    "hang in there", "sending", "not alone", "relate", "understand",
    "i'm sorry", "im sorry", "my dear", "i'll be here", "ill be here",
    "you can count on", "i'll help", "ill help", "let me help", "be okay",
]

# ---- 极性反转排除（RA #REAL-154 复核②新增）：prompt 负向 + response 正向无关怀 → 坏样本 ----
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

# ---- 消极回应（命中即排除）----
NEGATIVE_KEYWORDS = [
    "i don't care", "i dont care", "whatever", "shut up", "not my problem",
    "so what", "who cares", "i don't give", "i dont give", "leave me alone",
]

# ---- 各粗类情绪词族（Q3 同调，与 eval_empathy.py 同口径）----
COARSE_EMOTION_WORDS = {
    "positive": ["glad", "happy", "proud", "excited", "great", "wonderful", "amazing", "congrat", "joy"],
    "sad": ["sad", "sorry", "unfortunate", "grief", "heartbroken", "upset", "tragic"],
    "anger": ["angry", "frustrat", "annoy", "mad", "furious", "rage"],
    "fear": ["afraid", "scared", "fear", "worried", "anxious", "terrified", "nervous"],
    "surprise": ["wow", "surpris", "unexpected", "amazed", "shocked", "incredible"],
    "others": [],
}

# ---- ED 细类情绪 → 粗类映射（覆盖 ED 官方 32 类 + 变体）----
EMOTION_COARSE_MAP = {
    # positive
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
    "afraid": "fear", "anxious": "fear", "apprehensive": "fear",
    "terrified": "fear", "nervous": "fear", "fearful": "fear", "scared": "fear",
    # surprise
    "surprised": "surprise", "shocked": "surprise", "amazed": "surprise",
}

# ---- Q1 理解处境表达 ----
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

# 停用词（场景词回响过滤用）
STOPWORDS = {
    "the", "and", "that", "this", "with", "have", "has", "had", "was", "were",
    "been", "are", "you", "your", "for", "from", "but", "not", "just", "about",
    "would", "could", "should", "there", "they", "them", "then", "than", "when",
    "what", "which", "will", "can", "get", "got", "his", "her", "him", "she",
    "very", "really", "because", "after", "before", "into", "over", "also",
}


def norm_core(reply: str) -> str:
    """规范化核心句（与 eval_empathy.py S1 同口径）：去 *...*、小写、去标点、压空白。"""
    s = re.sub(r"\*.*?\*", " ", reply or "")
    s = re.sub(r"[^a-z0-9' ]+", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def q1_acknowledge(prompt: str, resp: str) -> bool:
    rl = resp.lower()
    if any(k in rl for k in ACK_ASK) or any(k in rl for k in ACK_UNDERSTAND):
        return True
    # 场景词回响：第二人称指向 + prompt 场景实词在回复中出现
    if not re.search(r"\b(you|your|you're|youve)\b", rl):
        return False
    words = [w for w in re.findall(r"[a-z']+", prompt.lower())
             if len(w) >= 4 and w not in STOPWORDS]
    top = list(dict.fromkeys(words))[:12]
    return any(w in rl for w in top)


def q2_care(resp: str) -> bool:
    rl = resp.lower()
    return any(k in rl for k in CARE)


def q3_match(emotion: str, resp: str) -> bool:
    coarse = EMOTION_COARSE_MAP.get(emotion, "others")
    words = COARSE_EMOTION_WORDS.get(coarse, [])
    if not words:
        return False
    rl = resp.lower()
    return any(k in rl for k in words)


def three_questions(prompt: str, resp: str, emotion: str) -> tuple[bool, bool, bool]:
    return q1_acknowledge(prompt, resp), q2_care(resp), q3_match(emotion, resp)


def polarity_inversion(prompt: str, resp: str) -> bool:
    """极性反转排除（RA #REAL-154 复核②）：prompt 负向触发 + response 以 positive
    词族为主 且 无任何 CARE 关怀词 → 对诉苦说「太好了」类坏样本，排除。"""
    pl = prompt.lower()
    if not any(k in pl for k in NEGATIVE_TRIGGER):
        return False
    rl = resp.lower()
    pos_hits = [k for k in COARSE_EMOTION_WORDS["positive"] if k in rl]
    if not pos_hits:
        return False
    if any(k in rl for k in CARE):
        return False  # 有明确关怀表达则不判反转（如 "I'm sorry, but I'm glad..."）
    return True


def main():
    print("=" * 64)
    print("PC 黄金集重建 v8（PD #REAL-152）：EmpatheticDialogues → 真实关怀回复")
    print("=" * 64)

    # ---- 1. 加载数据 ----
    ed = json.load(open(EMPATHY_TRAIN, encoding="utf-8"))["samples"]
    role_pool = json.load(open(ROLE_CORE_V3, encoding="utf-8"))["samples"]
    roles = []
    seen_role = set()
    for s in role_pool:
        rn = s.get("metadata", {}).get("role_name", "")
        ps = s.get("metadata", {}).get("persona", "")
        if rn and rn not in seen_role:
            seen_role.add(rn)
            roles.append({"role_name": rn, "persona": ps})
    print(f"[数据] empathy_train {len(ed)} 条 | 角色池 {len(roles)} 个（{len(roles)}/30）")

    # ---- 2. 规则预筛 ----
    cand = []
    seen_prompt, seen_resp = set(), set()
    for s in ed:
        resp = (s.get("response") or "").strip()
        prompt = (s.get("prompt") or "").strip()
        if not prompt or not resp:
            continue
        rl = resp.lower()
        if len(re.findall(r"[a-z']+", rl)) < MIN_RESP_WORDS:
            continue
        if any(k in rl for k in NEGATIVE_KEYWORDS):
            continue
        if resp.count("*") >= FRAGMENT_STAR_MIN:
            continue
        if resp in seen_resp or prompt in seen_prompt:
            continue
        seen_resp.add(resp)
        seen_prompt.add(prompt)
        cand.append(s)
    print(f"[预筛] 长度≥{MIN_RESP_WORDS}词 + 非消极 + 非碎片化 + 去重后：{len(cand)} 条")

    # ---- 3. 三问判定（RA #REAL-154 复核②：Q3 情绪同调强制 + 极性反转排除）----
    passed = []
    dist_q = Counter()
    dist_combo = Counter()
    n_invert = 0
    for s in cand:
        emotion = s.get("metadata", {}).get("emotion", "")
        q1, q2, q3 = three_questions(s["prompt"], s["response"], emotion)
        dist_q["Q1_ack"] += q1
        dist_q["Q2_care"] += q2
        dist_q["Q3_match"] += q3
        combo = sum([q1, q2, q3])
        dist_combo[f"{int(q1)}{int(q2)}{int(q3)}"] += 1
        if polarity_inversion(s["prompt"], s["response"]):
            n_invert += 1
            continue
        if combo >= 2 and q3:  # Q3 强制：情绪同调必须成立，杜绝「不同调附和多计」样本
            passed.append({"sample": s, "q": (q1, q2, q3)})
    print(f"[三问判定] 通过 ≥2 问 且 Q3 强制：{len(passed)} 条（候选 {len(cand)}）")
    print(f"  各问通过数: {dict(dist_q)}")
    print(f"  组合分布: {dict(dist_combo.most_common())}")
    print(f"  [极性反转排除] 负向 prompt + 正向无关怀 response：剔除 {n_invert} 条")

    # ---- 4. 模板剔除（norm_core 跨样本 ≥3 次）----
    cores = Counter(norm_core(p["sample"]["response"]) for p in passed)
    before_tpl = len(passed)
    passed = [p for p in passed if cores[norm_core(p["sample"]["response"])] < REPEAT_TEMPLATE_MIN]
    print(f"[模板剔除] norm_core 出现≥{REPEAT_TEMPLATE_MIN}次：剔除 {before_tpl - len(passed)} 条（剩 {len(passed)}）")

    if len(passed) < TARGET_N:
        print(f"[警告] 通过样本 {len(passed)} < 目标 {TARGET_N}，将全部保留")
        keep = passed
    else:
        # seed 固定打乱，保证可复现；均匀取前 TARGET_N（覆盖全部通过样本的多样性）
        rng = random.Random(42)
        shuffled = passed[:]
        rng.shuffle(shuffled)
        keep = shuffled[:TARGET_N]
    print(f"[截取] 保留 {len(keep)} 条")

    # ---- 5. 角色轮询分配 ----
    rng2 = random.Random(42)
    rng2.shuffle(roles)  # 打乱角色顺序，轮询保证各角色均匀
    out = []
    for i, p in enumerate(keep):
        role = roles[i % len(roles)]
        s = p["sample"]
        emotion = s.get("metadata", {}).get("emotion", "")
        prompt_text = (PERSONA_TEMPLATE.format(role_name=role["role_name"], persona=role["persona"])
                       + f"{USER_PREFIX}{s['prompt']}\n{ASSISTANT_PREFIX}")
        out.append({
            "id": f"gold_v8_{i:06d}",
            "prompt": s["prompt"],
            "prompt_text": prompt_text,
            "response": s["response"],
            "role_name": role["role_name"],
            "persona": role["persona"],
            "source": "empathy_gold_mix_v8",
            "emotion": emotion,
        })

    # ---- 6. 质检 ----
    print("\n===== 质检 =====")
    n = len(out)
    print(f"[规模] {n} 条（目标 ≥500）")
    role_cnt = Counter(o["role_name"] for o in out)
    print(f"[角色覆盖] {len(role_cnt)}/{len(roles)} 个角色 | 每角色样本数 {sorted(set(role_cnt.values()))}（≤{MAX_PER_ROLE}）")
    dup_prompt = n - len(set(o["prompt"] for o in out))
    dup_resp = n - len(set(o["response"] for o in out))
    print(f"[去重] prompt 重复 {dup_prompt} | response 重复 {dup_resp}（须 0）")
    # 模板检查（最终集内 norm_core ≥3）
    fin_cores = Counter(norm_core(o["response"]) for o in out)
    tpl = {c: cnt for c, cnt in fin_cores.items() if cnt >= REPEAT_TEMPLATE_MIN}
    print(f"[模板检查] 集内重复模板 {len(tpl)} 个（须 0）：{tpl}")
    # emotion 分布
    emo_fine = Counter(o["emotion"] for o in out)
    emo_coarse = Counter(EMOTION_COARSE_MAP.get(e, "others") for e in emo_fine.elements())
    print(f"[emotion 细类 top10] {emo_fine.most_common(10)}")
    print(f"[emotion 粗类分布] {dict(emo_coarse)}")
    # 三问复算（最终集；Q3 应 600/600 强制通过）
    q_final = Counter()
    for o in out:
        q1, q2, q3 = three_questions(o["prompt"], o["response"], o["emotion"])
        q_final["Q1"] += q1
        q_final["Q2"] += q2
        q_final["Q3"] += q3
    print(f"[三问复算（最终集）] {dict(q_final)}（Q3 强制应 = {n}；每条 ≥2 问）")
    n_polar = sum(1 for o in out if polarity_inversion(o["prompt"], o["response"]))
    print(f"[极性反转复查（最终集）] 残留 {n_polar}（须 0）")

    # ---- 7. DPO 预检打底（#REAL-152 预置）----
    n_care = sum(1 for o in out if any(k in o["response"].lower() for k in CARE))
    print(f"[DPO 预检打底] chosen 侧 CARE 词命中密度：{n_care}/{n} = {n_care / n:.1%}")

    # ---- 8. 保存 ----
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"schema_version": "1.0", "dataset_type": "empathy",
                   "samples": out}, f, ensure_ascii=False, indent=1)
    print(f"\n已保存 {OUT_PATH}（{n} 条）")

    # ---- 9. 抽查 50 条（seed=42，供人工三问复判；RA #REAL-154 复核③扩至 ≥50）----
    print("\n===== 抽查 50 条（seed=42，供人工三问复判）=====")
    rng3 = random.Random(42)
    sample_idx = rng3.sample(range(n), min(50, n))
    for idx in sample_idx:
        o = out[idx]
        q1, q2, q3 = three_questions(o["prompt"], o["response"], o["emotion"])
        print(f"[{idx}] id={o['id']} role={o['role_name']} emotion={o['emotion']} Q={int(q1)}{int(q2)}{int(q3)}")
        print(f"    P: {o['prompt'][:70]}")
        print(f"    R: {o['response'][:100]}")


if __name__ == "__main__":
    main()
