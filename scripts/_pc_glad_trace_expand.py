# -*- coding: utf-8 -*-
"""PC 取证：glad 模板源追查 + ED 扩量上限核算（响应 PD #REAL-170 裁定①-1 / #COD-016 ①）

三项：
  1. v8.1 黄金集 600 条 glad 家族占比（"glad"/"I'm glad"/"glad to hear" 等变体）
  2. ED 全量（58,734 条）glad 分布（绝对数 + 占比，判断是否系统性高频形态）
  3. 治理口径（sorry ≤15% + 三问 ≥2 且 Q3 + 极性排除 + 模板剔除 + 核心句去重）
     下 ED 可用总量上限核算——≥2000 条 = 扩量路线可行 / ≤800 = 受限
"""
import json
import os
import random
import re
from collections import Counter

from build_empathy_gold_mix_v8 import (
    EMPATHY_TRAIN, MIN_RESP_WORDS, REPEAT_TEMPLATE_MIN, CARE,
    NEGATIVE_KEYWORDS, three_questions, polarity_inversion, norm_core,
)

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE = os.path.join(MEMORA_DATA, "processed", "role")
GOLD81 = os.path.join(ROLE, "empathy_gold_mix_v8_1.json")

GLAD_FAMS = [
    "glad", "i'm glad", "im glad", "i am glad", "glad to hear",
    "so glad", "glad you", "glad to see",
]

def glad_hit(t):
    tl = " " + (t or "").lower() + " "
    return "glad" in tl

print("=" * 64)
print("PC 取证：glad 模板源追查 + ED 扩量上限核算（#REAL-170 ①-1）")
print("=" * 64)

# ---- 1. v8.1 黄金集 glad 占比 ----
gold = json.load(open(GOLD81, encoding="utf-8"))["samples"]
n_gold = len(gold)
gold_glad = [o for o in gold if glad_hit(o["response"])]
print(f"\n[1] v8.1 黄金集 {n_gold} 条：glad 命中 {len(gold_glad)} 条 = "
      f"{100.0 * len(gold_glad) / n_gold:.1f}%")
for fam in GLAD_FAMS:
    c = sum(1 for o in gold if fam in (" " + o["response"].lower() + " "))
    if c:
        print(f"    - '{fam}': {c} 条")
# glad 命中样本抽样（前 8 条）
print("    抽样 glad 响应:")
for o in gold_glad[:8]:
    print(f"      [{o['id']}] {o['response'][:100]}")
# glad 与 sorry 重叠
g_and_s = sum(1 for o in gold_glad if "sorry" in o["response"].lower())
print(f"    glad∩sorry: {g_and_s} | glad-only: {len(gold_glad) - g_and_s}")

# ---- 2. ED 全量 glad 分布 ----
ed = json.load(open(EMPATHY_TRAIN, encoding="utf-8"))["samples"]
n_ed = len(ed)
ed_glad = [s for s in ed if glad_hit(s.get("response", ""))]
print(f"\n[2] ED 全量 {n_ed} 条：response 含 glad {len(ed_glad)} 条 = "
      f"{100.0 * len(ed_glad) / n_ed:.1f}%")
ed_prompt_glad = [s for s in ed if glad_hit(s.get("prompt", ""))]
print(f"    prompt 含 glad {len(ed_prompt_glad)} 条（= 用户正向情绪信号，参考）")
# ED 中 "glad to hear" 绝对数
gth = sum(1 for s in ed if "glad to hear" in s.get("response", "").lower())
n_im_glad = sum(1 for s in ed if "i'm glad" in s.get("response", "").lower())
print(f"    ED 中 'glad to hear': {gth} 条 | 'I'm glad': {n_im_glad} 条")

# ---- 3. 治理口径扩量上限核算 ----
# 3a. 规则预筛（同 v8/v8.1）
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
    if resp.count("*") >= 4:
        continue
    if resp in seen_resp or prompt in seen_prompt:
        continue
    seen_resp.add(resp)
    seen_prompt.add(prompt)
    cand.append(s)
print(f"\n[3] 扩量核算（治理口径：sorry≤15% + 三问≥2 且 Q3 + 极性排除 + 模板剔除 + 核心句去重）")
print(f"    预筛候选: {len(cand)}")

# 3b. 三问 + 极性排除
passed, n_invert = [], 0
for s in cand:
    emotion = s.get("metadata", {}).get("emotion", "")
    q1, q2, q3 = three_questions(s["prompt"], s["response"], emotion)
    if polarity_inversion(s["prompt"], s["response"]):
        n_invert += 1
        continue
    if q1 + q2 + q3 >= 2 and q3:
        passed.append(s)
print(f"    三问≥2 且 Q3 通过: {len(passed)}（极性排除 {n_invert}）")

# 3c. 模板剔除（norm_core ≥3）
cores = Counter(norm_core(s["response"]) for s in passed)
passed = [s for s in passed if cores[norm_core(s["response"])] < REPEAT_TEMPLATE_MIN]
print(f"    模板剔除(≥{REPEAT_TEMPLATE_MIN}次)后: {len(passed)}")

# 3d. sorry/非 sorry 分池 + 核心句去重 + sorry≤15% 采样上限核算
def dedup_by_core(pool):
    seen, out = set(), []
    for s in pool:
        c = norm_core(s["response"])
        if c in seen:
            continue
        seen.add(c)
        out.append(s)
    return out

rng = random.Random(42)
sorry_pool = [s for s in passed if "sorry" in s["response"].lower()]
nonsorry_pool = [s for s in passed if "sorry" not in s["response"].lower()]
rng.shuffle(sorry_pool)
rng.shuffle(nonsorry_pool)
sorry_dedup = dedup_by_core(sorry_pool)
nonsorry_dedup = dedup_by_core(nonsorry_pool)
print(f"    sorry 池去重后: {len(sorry_dedup)} | 非 sorry 池去重后: {len(nonsorry_dedup)}")

# sorry 占比 ≤15% → total T 与 sorry 数 S 满足 S/(S+N) ≤ 0.15
# 用满 sorry 池时：S = min(len(sorry_dedup), ...)；总上限 = min(可用, S/0.15)
# 双路核算：
max_total_a = int(len(sorry_dedup) / 0.15) if len(sorry_dedup) else 0   # sorry 配额约束
max_total_b = len(sorry_dedup) + len(nonsorry_dedup)                     # 总量约束
upper = min(max_total_a, max_total_b)
print(f"    扩量上限核算：")
print(f"      sorry 池 {len(sorry_dedup)} → 15% 配额下总容量上限 = {max_total_a}")
print(f"      总去重池（sorry+非sorry）= {max_total_b}")
print(f"      **治理口径 ED 可用总量上限 = {upper} 条**")
verdict = "≥2000 → 扩量路线可行" if upper >= 2000 else ("≤800 → 扩量受限" if upper <= 800 else "800-2000 → 扩量部分可行")
print(f"      【判定】{verdict}")

# 补充：宽松口径（去模板化但放宽 sorry 至 25%/30%）敏感性
for pp in (15, 20, 25, 30):
    cap = int(len(sorry_dedup) / (pp / 100.0)) if len(sorry_dedup) else 0
    u = min(cap, max_total_b)
    print(f"      sorry≤{pp}%: 上限 ≈ {u}")
