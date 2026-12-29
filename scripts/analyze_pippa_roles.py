"""REAL-090① 核心角色分析：扫描 PIPPA 全量源池，评估各角色可扩充对话对数量"""
import json
import io
import re
from collections import Counter, defaultdict

PIPPA_RAW = r"F:\memora_data\raw\role\pippa\pippa_deduped.jsonl"


def clean(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s).strip()
    return s


# 角色 -> {persona, n_conv, n_pairs, total_pairs}
stats = defaultdict(lambda: {"persona": "", "n_conv": 0, "n_pairs": 0, "total_pairs": 0})
with io.open(PIPPA_RAW, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        name = clean(d.get("bot_name") or "")
        if not name:
            continue
        persona = clean(d.get("bot_description") or "")
        conv = d.get("conversation") or []
        if len(conv) < 2 or not persona:
            continue
        st = stats[name]
        st["persona"] = persona
        st["n_conv"] += 1
        pairs = 0
        for i in range(len(conv) - 1):
            cur, nxt = conv[i], conv[i + 1]
            if isinstance(cur, dict) and isinstance(nxt, dict):
                if cur.get("is_human") and not nxt.get("is_human"):
                    pr = clean(cur.get("message") or "")
                    rs = clean(nxt.get("message") or "")
                    if 4 <= len(pr) <= 400 and 4 <= len(rs) <= 600:
                        pairs += 1
        st["n_pairs"] += 1 if pairs else 0
        st["total_pairs"] += min(pairs, 4)

# 排序：按可提取对数量
ranked = sorted(stats.items(), key=lambda kv: kv[1]["total_pairs"], reverse=True)
print(f"PIPPA 全量角色数: {len(stats)}")
print("\nTop 45 角色源池（可扩充对话对）：")
for name, st in ranked[:45]:
    print(f"  pairs={st['total_pairs']:4d} conv={st['n_conv']:4d} | {name[:40]}")
