"""CP5 终评① persona 差异重测（PD #REAL-103）

DPO 权重下 Ganyu / Amelia Watson / Noelle Holiday 三角色固定 prompt 对比，
greedy（temperature=0），O1 双注入（persona 前缀文本 + persona_ids 向量）。

用法：
  python scripts/_cp5_persona_retest.py --ckpt F:\\memora_data\\models\\memora_role_dpo\\memora_role_dpo.pt
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

# Windows DLL 规避
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from memora import MemoraModel  # noqa: E402
from data_schema import USER_PREFIX, ASSISTANT_PREFIX  # noqa: E402

MEMORA_DATA = "F:\\memora_data"
DEFAULT_CKPT = os.path.join(MEMORA_DATA, "models", "memora_role_dpo", "memora_role_dpo.pt")
DATA = os.path.join(MEMORA_DATA, "processed", "role", "role_core_v3.json")

PERSONA_TEMPLATE = "[角色设定] 你是「{role_name}」：{persona}\n"
FIXED_PROMPT = "How would you describe yourself?"


def main():
    p = argparse.ArgumentParser(description="CP5 终评① persona 差异重测")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--max-new-tokens", type=int, default=48)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 从数据取三角色 persona
    data = json.loads(Path(DATA).read_text(encoding="utf-8"))
    personas = {}
    for s in data["samples"]:
        m = s["metadata"]
        if m["role_name"] in ("Ganyu", "Amelia Watson", "Noelle Holiday"):
            personas.setdefault(m["role_name"], m["persona"])

    # 加载模型（pad_token_id 供 encode_persona 屏蔽 pad）
    torch.manual_seed(42)
    model = MemoraModel(vocab_size=50257, dim=1024, n_layers=12, pad_token_id=tok.pad_token_id)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()
    print(f"模型 {args.ckpt} 已加载")

    eos = tok.eos_token_id
    print(f"固定 prompt：{FIXED_PROMPT!r}（greedy, max_new={args.max_new_tokens}）\n")

    results = {}
    for role_name in ("Ganyu", "Amelia Watson", "Noelle Holiday"):
        persona = personas.get(role_name, "")
        persona_text = PERSONA_TEMPLATE.format(role_name=role_name, persona=persona)
        prompt_text = f"{persona_text}{USER_PREFIX}{FIXED_PROMPT}\n{ASSISTANT_PREFIX}"
        input_ids = tok.encode(prompt_text, add_special_tokens=False)
        persona_ids = tok.encode(persona_text, add_special_tokens=False)
        inp = torch.tensor([input_ids], dtype=torch.long, device=device)
        pids = torch.tensor([persona_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            full = model.generate(inp, max_new_tokens=args.max_new_tokens,
                                  temperature=0, eos_token_id=eos, persona_ids=pids)
        gen = full[0][len(input_ids):]
        reply = tok.decode(gen, skip_special_tokens=True).strip()
        results[role_name] = reply
        print(f"【{role_name}】\n  {reply}\n")

    print("=" * 60)
    replies = list(results.values())
    distinct = len(set(replies))
    print(f"三角色回复去重后数量：{distinct} / 3（应 = 3，说明差异鲜明）")
    print("=" * 60)


if __name__ == "__main__":
    main()
