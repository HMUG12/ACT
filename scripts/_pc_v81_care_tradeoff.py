# -*- coding: utf-8 -*-
"""PC 权衡核算：v8.1 治理强度（sorry 上限）与 CARE 密度/规模的关系
（供 PD #REAL-162 裁定②-1 与 ②-2 冲突时终裁参考）

在 v8 三问通过池（同 build_empathy_gold_mix_v8_1.py）上，遍历 sorry 家族占比上限
X ∈ {10,15,20,25,30,34}%，输出：sorry 条数 / 规模 / CARE 密度 / Q2 占比。
"""
import json
import math
import os
import random
from collections import Counter

from build_empathy_gold_mix_v8 import (
    EMPATHY_TRAIN, MIN_RESP_WORDS, REPEAT_TEMPLATE_MIN, FRAGMENT_STAR_MIN,
    NEGATIVE_KEYWORDS, CARE, norm_core, three_questions, polarity_inversion,
)

TARGET_N = 600
SEED = 42


def sorry_family(t: str) -> bool:
    return "sorry" in (t or "").lower()


def main():
    ed = json.load(open(EMPATHY_TRAIN, encoding="utf-8"))["samples"]
    cand, seen_p, seen_r = [], set(), set()
    for s in ed:
        resp = (s.get("response") or "").strip()
        prompt = (s.get("prompt") or "").strip()
        if not prompt or not resp:
            continue
        rl = resp.lower()
        if len(__import__("re").findall(r"[a-z']+", rl)) < MIN_RESP_WORDS:
            continue
        if any(k in rl for k in NEGATIVE_KEYWORDS):
            continue
        if resp.count("*") >= FRAGMENT_STAR_MIN:
            continue
        if resp in seen_r or prompt in seen_p:
            continue
        seen_r.add(resp)
        seen_p.add(prompt)
        cand.append(s)
    passed = []
    for s in cand:
        emotion = s.get("metadata", {}).get("emotion", "")
        q1, q2, q3 = three_questions(s["prompt"], s["response"], emotion)
        if polarity_inversion(s["prompt"], s["response"]):
            continue
        if q1 + q2 + q3 >= 2 and q3:
            passed.append({"sample": s, "q": (q1, q2, q3)})
    cores = Counter(norm_core(p["sample"]["response"]) for p in passed)
    passed = [p for p in passed if cores[norm_core(p["sample"]["response"])] < REPEAT_TEMPLATE_MIN]

    sorry_pool = [p for p in passed if sorry_family(p["sample"]["response"])]
    nonsorry_pool = [p for p in passed if not sorry_family(p["sample"]["response"])]
    rng = random.Random(SEED)
    rng.shuffle(sorry_pool)
    rng.shuffle(nonsorry_pool)
    seen, sd = set(), []
    for item in sorry_pool:
        c = norm_core(item["sample"]["response"])
        if c in seen:
            continue
        seen.add(c)
        sd.append(item)
    seen, nd = set(), []
    for item in nonsorry_pool:
        c = norm_core(item["sample"]["response"])
        if c in seen:
            continue
        seen.add(c)
        nd.append(item)
    print("通过池: %d | sorry 去重后 %d | 非 sorry 去重后 %d" % (len(passed), len(sd), len(nd)))
    print("%-6s | %8s | %6s | %10s | %10s" % ("sorry上限", "sorry数", "规模", "CARE密度", "Q2占比"))
    for pp in (10, 15, 20, 25, 30, 34):
        cap = math.ceil(TARGET_N * pp / 100.0)
        take_s = min(cap, len(sd))
        need_n = TARGET_N - take_s
        if len(nd) < need_n:
            take_s = min(len(sd), TARGET_N - len(nd))
            need_n = TARGET_N - take_s
        keep = nd[:need_n] + sd[:take_s]
        rng.shuffle(keep)
        keep = keep[:TARGET_N]
        n_care = sum(1 for p in keep if any(k in p["sample"]["response"].lower() for k in CARE))
        n_q2 = sum(1 for p in keep if p["q"][1])
        print("%-6s | %8d | %6d | %8d/%d=%.1f%% | %d/%d=%.1f%%"
              % (str(pp) + "%", take_s, len(keep), n_care, len(keep),
                 100.0 * n_care / len(keep), n_q2, len(keep), 100.0 * n_q2 / len(keep)))


if __name__ == "__main__":
    main()
