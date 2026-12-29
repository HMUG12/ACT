# -*- coding: utf-8 -*-
import json
from pathlib import Path

EMPATHY_KEYWORDS = [
    "sorry", "apologize", "understand", "feel", "feeling", "must be", "must have",
    "hard", "difficult", "tough", "hope", "support", "here for", "okay", "ok,",
    "sad", "upset", "worried", "glad", "happy", "proud", "excited", "afraid",
    "scared", "angry", "frustrat", "that sounds", "i hear", "i get it",
    "you're not alone", "take care", "don't worry", "cheer up", "hang in there",
    "comfort", "relate", "i know how", "that must", "it's okay", "it is okay",
    "please don't", "i'm here", "im here", "sending",
]

def has_kw(t):
    rl = (t or "").lower()
    return any(k in rl for k in EMPATHY_KEYWORDS)

v3 = json.load(open(r"F:\memora_data\processed\role\empathy_dpo_pairs_v3.json", encoding="utf-8"))
used_ids = set()
for x in v3:
    # v3 是 v2 输出 rejected；需找到对应 gen 的 id（用 prompt 回查）
    used_ids.add(x["prompt"])
print("v3 已有对:", len(v3))

single = json.load(open(r"F:\memora_data\processed\role\pb_empathy_gen_results_580.json", encoding="utf-8"))
print("单域 580 文件总条数:", len(single))
ok = []
for r in single:
    if has_kw(r.get("reply") or ""):
        continue
    if r.get("prompt") in used_ids:
        continue  # prompt 已被 v3 占用
    ok.append(r)
print("单域文件中无词且 prompt 未被占用的可补样本:", len(ok))
ids_ok = sorted({r.get("id") for r in ok})
print("id 范围:", ids_ok[0] if ids_ok else None, "->", ids_ok[-1] if ids_ok else None)
