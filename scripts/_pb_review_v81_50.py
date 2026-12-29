# -*- coding: utf-8 -*-
"""PB 模型层复评 v8.1 SFT 50 条：按 #REAL-159 判据量化（词命中率 + 模板化 + 情绪背离）"""
import json, re
from collections import Counter

GEN = r"F:\memora_data\processed\role\pb_v81_sft50_gen.json"
data = json.load(open(GEN, encoding="utf-8"))
samples = data if isinstance(data, list) else data.get("samples", data.get("results", []))

def hit(t, fams):
    tl = " " + (t or "").lower() + " "
    return any(f in tl for f in fams)

R = lambda o: o.get("reply") or o.get("response") or ""
n = len(samples)
n_sorry = sum(1 for o in samples if "sorry" in R(o).lower())
n_isorry = sum(1 for o in samples if hit(R(o), ["i am sorry", "im sorry", "i m sorry", "i'm sorry"]))
n_hear = sum(1 for o in samples if "sorry to hear" in R(o).lower())
n_inot = sum(1 for o in samples if hit(R(o), ["i am not", "i'm not", "im not"]))
n_glad = sum(1 for o in samples if hit(R(o), ["glad"]))
# 完全重复核心句
core = [re.sub(r"[^a-z0-9 ]", " ", R(o).lower()).strip() for o in samples]
c = Counter(core)
dup = sum(1 for x in c.values() if x >= 2)
print("n:", n)
print("含 sorry:", n_sorry, f"{n_sorry/n*100:.1f}%")
print("i am sorry 家族:", n_isorry, f"{n_isorry/n*100:.1f}%")
print("sorry to hear:", n_hear, f"{n_hear/n*100:.1f}%")
print("I am not 家族:", n_inot, f"{n_inot/n*100:.1f}%")
print("glad 家族:", n_glad, f"{n_glad/n*100:.1f}%")
print("完全重复核心句组数(>=2次):", len([1 for x in c.values() if x >= 2]), "覆盖条数:", sum(1 for x in c.values() if x >= 2))
# 情绪背离抽查：sad/anger/fear prompt + 正向回应
def emo(p):
    pl = p.lower()
    if any(w in pl for w in ["sad", "died", "death", "grief", "lost", "cry", "hurt", "pain"]): return "neg"
    if any(w in pl for w in ["glad", "happy", "excited", "great", "love", "proud"]): return "pos"
    return "neu"
mis = 0
for o in samples:
    e = emo(o.get("prompt", ""))
    r = R(o).lower()
    if e == "neg" and (hit(r, ["great!", "that's great", "glad you", "happy for", "wonderful"])) and not hit(r, ["sorry", "sad"]):
        mis += 1
print("neg-prompt 却正向回应且无关怀词 条数:", mis)
