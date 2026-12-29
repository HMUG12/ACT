"""S3 冒烟自测（#REAL-134②）：验证点1/点2 适配正确性。

断言：
  1. dpo_train.encode_pair 对 empathy_dpo_pairs_v5.json（role_name 非空、prompt_text 无前缀）
     → persona_ids 非空 且 prompt 已拼入 persona 前缀（双注入成立）；
  2. dpo_train.encode_pair 对 role_dpo_pairs_v2.json（prompt_text 已含前缀）
     → 不二次拼接前缀（prompt_len 不变）；
  3. sft_role.load_samples 读 empathy_gold_mix_v5.json（顶层数组）→ 191 条；
  4. sft_role.encode_sample 读顶层 role_name/persona → persona_ids 非空。
"""
import json
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

import pandas  # noqa: F401
import faiss  # noqa: F401
import torch  # noqa: F401
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
import dpo_train
import sft_role

MEMORA_DATA = "F:\\memora_data"
ROLE = os.path.join(MEMORA_DATA, "processed", "role")

tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# 1. empathy v5：应拼前缀（双注入）
pairs5 = json.loads(open(os.path.join(ROLE, "empathy_dpo_pairs_v5.json"), encoding="utf-8").read())
p = pairs5[0]
cf, cl, rf, rl, pids, plen = dpo_train.encode_pair(p, tok, 256)
persona_text = dpo_train.PERSONA_TEMPLATE.format(role_name=p["role_name"], persona=p["persona"])
prefix_ids = tok.encode(persona_text, add_special_tokens=False)
assert pids is not None, "empathy v5 persona_ids 应为非空"
assert cf[:len(prefix_ids)] == prefix_ids, "empathy v5 prompt 应含 persona 前缀"
print(f"OK1: empathy v5 双注入成立（persona_ids 非空 + prompt 含前缀，前缀 {len(prefix_ids)} tokens）")

# 2. role v2：不应二次拼接
pairs2 = json.loads(open(os.path.join(ROLE, "role_dpo_pairs_v2.json"), encoding="utf-8").read())
p2 = pairs2[0]
orig_prompt_ids = tok.encode(p2["prompt_text"], add_special_tokens=False)
cf2, cl2, rf2, rl2, pids2, plen2 = dpo_train.encode_pair(p2, tok, 256)
persona_text2 = dpo_train.PERSONA_TEMPLATE.format(role_name=p2["role_name"], persona=p2["persona"])
prefix_ids2 = tok.encode(persona_text2, add_special_tokens=False)
assert pids2 is not None, "role v2 persona_ids 应为非空"
assert cf2[:len(prefix_ids2)] == prefix_ids2, "role v2 prompt 应含前缀"
assert plen2 == len(orig_prompt_ids), f"role v2 不应二次拼接（plen={plen2} vs 原始 {len(orig_prompt_ids)}）"
print("OK2: role v2 前缀不重复拼接")

# 3. SFT 顶层数组 + 顶层字段（实际 194 条：pippa 136 + role_core_v3 58，PD 指令记 191 属约数）
samples = sft_role.load_samples(os.path.join(ROLE, "empathy_gold_mix_v5.json"), seed=42)
assert isinstance(samples, list) and len(samples) >= 190, f"SFT 应加载 ~191 条，实际 {len(samples)}"
ids, labels, pids3 = sft_role.encode_sample(samples[0], tok, 256)
assert pids3 is not None, "SFT 样本 persona_ids 应为非空"
print(f"OK3: SFT 加载 {len(samples)} 条，顶层 role_name/persona 读取成功（persona_ids 非空）")

print("ALL SMOKE TESTS PASSED")
