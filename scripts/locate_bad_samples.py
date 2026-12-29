"""REAL-085③ 坏样本定位：复现 sft_role.py 训练 shuffle 顺序，提取位置 437/1233 样本原文"""
import json
import random
import sys
from pathlib import Path

DATA = r"F:\memora_data\processed\role\role_train_v2.json"
BAD_STEPS = [438, 1234, 2030, 2826, 3622, 4418]  # bad_samples.jsonl 的 batch_step

data = json.loads(Path(DATA).read_text(encoding="utf-8"))
samples = data["samples"]
n = len(samples)
print(f"数据 {n} 条")

rng = random.Random(42)
rng.shuffle(samples)

# batch_step -> idx（训练循环 idx 每步 +1，batch=1）
idxs = [(bs, (bs - 1) % n) for bs in BAD_STEPS]
print("batch_step -> 样本位置(取模):", idxs)

seen = {}
for bs, i in idxs:
    s = samples[i]
    m = s["metadata"]
    key = (s["prompt"], s["response"])
    seen.setdefault(key, []).append((bs, i, s["id"], m["source"]))
    print(f"\n=== batch_step {bs} -> 位置 {i} -> id {s['id']} | {m['source']} | {m['role_name']}")
    print(f"  persona: {m['persona'][:100]}")
    print(f"  PROMPT : {s['prompt'][:150]}")
    print(f"  RESP   : {s['response'][:200]}")

print("\n===== 去重后唯一样本数 =====")
for k, v in seen.items():
    print(f"  出现 {len(v)} 次: {v[0][2]}")
