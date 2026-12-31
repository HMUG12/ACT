"""统计 mini_sft_v1.jsonl 的 token 长度分布（决定训练 max_len 该提到多少）。"""
import json, sys
from transformers import AutoTokenizer
M = "/root/rivermind-data/poc/glm-4.6v-flash"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
lens = []
for r in rows:
    m = r["messages"]
    full = tok.apply_chat_template(m, tokenize=False)
    lens.append(len(tok(full, add_special_tokens=False)["input_ids"]))
import collections
b = collections.Counter()
for n in lens:
    for cap in (3072, 4096, 5120, 6144, 8192, 16384):
        if n <= cap:
            b[cap] += 1
            break
    else:
        b[">16384"] += 1
print("rows", len(lens))
prev = 0
for cap in (3072, 4096, 5120, 6144, 8192, 16384, ">16384"):
    print(f"  <= {cap}: cum {sum(v for k, v in b.items() if k != '>16384' and (isinstance(k, str) or k <= (cap if isinstance(cap, int) else 10**9)))}")
print("buckets", dict(b))
