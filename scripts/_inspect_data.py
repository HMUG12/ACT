"""临时抽查：empathy / role 数据质量抽样"""
import json
import os

base = os.environ.get("MEMORA_DATA", "F:\\memora_data")

# empathy train 抽样
emp = json.loads(open(os.path.join(base, "processed", "empathy", "empathy_train.json"), encoding="utf-8").read())["samples"]
print(f"empathy_train: {len(emp)} 条")
for s in emp[:3]:
    print(f"  [{s['metadata'].get('source')}|{s['metadata'].get('emotion')}] {s['prompt'][:50]} => {s['response'][:50]}")

# 中文样例抽样
zh = [s for s in emp if s["metadata"].get("source") == "chinese_hq"]
print(f" 中文样例: {len(zh)} 条")
for s in zh[:2]:
    print(f"  [{s['metadata'].get('emotion')}] {s['prompt'][:40]} => {s['response'][:40]}")

# role 抽样
role = json.loads(open(os.path.join(base, "processed", "role", "role_template.json"), encoding="utf-8").read())["samples"]
print(f"role: {len(role)} 条")
names = sorted({s["metadata"]["role_name"] for s in role})
print(f" 角色数: {len(names)}, 角色: {', '.join(names)}")
for s in role[:2]:
    print(f"  [{s['metadata']['role_name']}] {s['prompt'][:40]} => {s['response'][:40]}")
