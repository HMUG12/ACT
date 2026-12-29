# -*- coding: utf-8 -*-
"""PB 判定口径复核（#COD-016 ②）：50 条中 64% 词命中里模板话术命中占比
30 条抽验（PB 独立 seed=20260824），输出逐条 id/prompt 情绪/回复/原判定/理由"""
import json, random

GEN = r"F:\memora_data\processed\role\pb_v81_sft50_gen.json"
data = json.load(open(GEN, encoding="utf-8"))
samples = data if isinstance(data, list) else data.get("samples", data.get("results", []))

rng = random.Random(20260824)
# 只抽「词命中（empathic=true）」的样本，判定其真实关怀 vs 模板话术
hit = [o for o in samples if o.get("empathic")]
print(f"总 50 条，词命中 {len(hit)} 条，抽 30 条：")
print("=" * 100)
for o in rng.sample(hit, min(30, len(hit))):
    print(f"[{o['id']}] emo={o.get('coarse')} reason={o.get('reason')}")
    print(f"  P: {o['prompt'][:80]}")
    print(f"  R: {o['reply'][:160]}")
    print()
