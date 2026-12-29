# -*- coding: utf-8 -*-
"""PC 自查：v8 黄金集数据源构成 + 模板形态量化（响应 #REAL-161/#COD-007 ②）"""
import json
import os
import re
from collections import Counter

ROLE = r"F:\memora_data\processed\role"
gold = json.load(open(os.path.join(ROLE, "empathy_gold_mix_v8.json"), encoding="utf-8"))["samples"]
print("v8 条数:", len(gold))
print("source 字段分布:", dict(Counter(o.get("source", "") for o in gold)))

ed = json.load(open(r"F:\memora_data\processed\empathy\empathy_train.json", encoding="utf-8"))["samples"]
ed_p = set(s["prompt"] for s in ed)
ed_r = set(s["response"] for s in ed)
gp = set(o["prompt"] for o in gold)
gr = set(o["response"] for o in gold)
print("prompt 与 ED 重叠:", len(gp & ed_p), "/", len(gp))
print("response 与 ED 重叠:", len(gr & ed_r), "/", len(gr))

# 模板形态量化（PD #REAL-161 裁定②-3 口径）
def hit(t, fams):
    tl = " " + (t or "").lower() + " "
    return any(f in tl for f in fams)

n_sorry = sum(1 for o in gold if "sorry" in (o["response"] or "").lower())
n_isorry = sum(1 for o in gold if hit(o["response"], ["i am sorry", "im sorry", "i m sorry"]))
n_sorry_hear = sum(1 for o in gold if "sorry to hear" in (o["response"] or "").lower())
n_inot = sum(1 for o in gold if hit(o["response"],
    ["i am not", "i'm not", "im not", "i am not a", "not a bad"]))
print("响应含 sorry 家族:", n_sorry, "/600 =", round(n_sorry / 6, 1), "%")
print("  其中 i am sorry 家族:", n_isorry)
print("  其中 sorry to hear:", n_sorry_hear)
print("I am not 家族:", n_inot, "/600 =", round(n_inot / 6, 1), "%")

core = [re.sub(r"[^a-z0-9 ]", " ", (o["response"] or "").lower()).strip() for o in gold]
dup = Counter(core)
grp3 = {c: n for c, n in dup.items() if n >= 3}
print("完全重复核心句(>=3次) 组数:", len(grp3), "| 覆盖条数:", sum(grp3.values()))
for c, n in sorted(grp3.items(), key=lambda x: -x[1])[:10]:
    print("   x%d: %s" % (n, c[:90]))
