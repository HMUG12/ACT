# -*- coding: utf-8 -*-
"""临时统计：S2 数据源盘点——角色语料中含共情表达（关怀）的回复量"""
import json, os, sys

_ACT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT, "scripts"))
from eval_empathy import EMPATHY_KEYWORDS

def count_emp(fname, fields):
    data = json.load(open(fname, encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("samples", data.get("data", []))
    tot = len(data)
    n_emp = 0
    examples = []
    for d in data:
        r = ""
        for f in fields:
            if isinstance(d.get(f), str):
                r = d.get(f) or ""
                break
        rl = r.lower()
        hits = [k for k in EMPATHY_KEYWORDS if k in rl]
        if hits:
            n_emp += 1
            if len(examples) < 5:
                examples.append((r[:110], hits[:4]))
    print(f"\n== {fname} ==")
    print(f"  总数: {tot} | 含共情词回复: {n_emp}（{n_emp/tot:.1%}）")
    for r, h in examples:
        print(f"    [{h}] {r}")

count_emp(r"F:\memora_data\processed\role\role_core_v3.json", ["response", "reply", "text"])
count_emp(r"F:\memora_data\processed\role\role_train_v2.json", ["response", "reply", "text"])
