"""RB 共情判定口径人工核查数据提取（响应 #REAL-124 RA/RB 核查指派）

提取 v4 共情评估 200 条，分类输出：
1. no-signal 84 条（增量侧：核查是否含人工共情）
2. kw 命中 116 条（扣减侧：核查动作叙事+共情词堆砌误判）
"""
import json
from pathlib import Path

data = json.loads(Path("F:/memora_data/processed/role/pb_empathy_dpov4_gen_results.json").read_text(encoding="utf-8"))
ns = [s for s in data if s["reason"] == "no-signal"]
kw = [s for s in data if s["empathic"]]
print(f"total={len(data)} no_signal={len(ns)} kw={len(kw)}")

print("\n" + "=" * 70)
print("=== A. no-signal 增量侧（84 条）===")
print("=" * 70)
for i, s in enumerate(ns):
    print(f"[{i:02d}] {s['id']} | {s['coarse']}")
    print(f"    P: {s['prompt'][:110]}")
    print(f"    R: {s['reply']}")
    print()

print("\n" + "=" * 70)
print("=== B. kw 命中扣减侧（116 条）===")
print("=" * 70)
for i, s in enumerate(kw):
    print(f"[{i:02d}] {s['id']} | {s['coarse']} | {s['reason']}")
    print(f"    P: {s['prompt'][:110]}")
    print(f"    R: {s['reply']}")
    print()
