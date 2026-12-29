"""RB 角色数据 schema 合规 + DPO 偏好对质量独立复核（响应 #REAL-073 RB 分工）

独立验证：
1. role_template.json：schema 合规 / 规模 / lang / 角色数 / persona 多样性 / 去重
2. role_dpo_pairs.json：100 对 / chosen 与 role response 一致性 / 缺陷分类分布 / 抽查 20 对
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("F:/memora_data/processed/role")
role = json.loads((DATA / "role_template.json").read_text(encoding="utf-8"))["samples"]
dpo = json.loads((DATA / "role_dpo_pairs.json").read_text(encoding="utf-8"))["samples"]

print("=" * 60)
print("RB 角色数据 + DPO 偏好对独立复核")
print("=" * 60)

# 1. 角色数据 schema 合规
print("[1] 角色数据 schema 合规")
errs = 0
for s in role:
    if s.get("type") != "role":
        errs += 1
    if not s.get("id") or not s.get("text"):
        errs += 1
    if not s.get("prompt") or not s.get("response"):
        errs += 1
    meta = s.get("metadata") or {}
    if meta.get("role_name") is None or meta.get("persona") is None:
        errs += 1
print(f"    样本数: {len(role)}；schema 违规: {errs}")

langs = Counter((s.get("metadata") or {}).get("lang") for s in role)
print(f"    lang 分布: {dict(langs)}（应全为 zh，显式传入不受 Q-P1-020 影响）")

roles = Counter((s.get("metadata") or {}).get("role_name") for s in role)
print(f"    角色数: {len(roles)}；每角色样本数: {sorted(set(roles.values()))}")

personas = [(s.get("metadata") or {}).get("persona") for s in role]
print(f"    persona 唯一数: {len(set(personas))} / {len(personas)}（应 20/20 各不同）")

ids = [s["id"] for s in role]
texts = [s["text"] for s in role]
print(f"    id 重复: {len(ids) - len(set(ids))}；text 重复: {len(texts) - len(set(texts))}")

prompt_roles = defaultdict(list)
for s in role:
    prompt_roles[s["prompt"]].append((s.get("metadata") or {}).get("role_name"))
shared = {p: r for p, r in prompt_roles.items() if len(r) > 1}
print(f"    跨角色共享 prompt 组数: {len(shared)}")
for p, r in shared.items():
    print(f"      「{p}」 -> {len(r)} 角色: {r}")

# 2. DPO 偏好对质量
print("[2] DPO 偏好对质量")
print(f"    偏好对数: {len(dpo)}")

role_by_id = {s["id"]: s for s in role}
chosen_match = 0
for p in dpo:
    rid = p["id"].replace("dpo_", "")
    if rid in role_by_id and role_by_id[rid]["response"] == p["chosen"]:
        chosen_match += 1
print(f"    chosen 与 role response 一致: {chosen_match}/{len(dpo)}")

reason_counter = Counter(p["reject_reason"] for p in dpo)
print(f"    reject_reason 分布: {dict(reason_counter)}（PA 声明 35/28/19/18）")

# 3. 抽查 20 对
print("[3] 抽查前 20 对 chosen/rejected")
for i, p in enumerate(dpo[:20]):
    print(f"    [{i:2d}] {p['role_name']:<6} | {p['prompt'][:10]:<12} | chosen: {p['chosen'][:18]}... | rejected: {p['rejected'][:16]}... | {p['reject_reason']}")

print("=" * 60)
print("RB 独立复核完成")
print("=" * 60)
