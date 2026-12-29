"""REAL-093③ 角色模型生成：用 memora_role_v2（#REAL-092 561 步）对 v3 数据生成回复

用于 DPO 偏好对 v2 的 rejected 端（碎片化输出），prompt 格式与 sft_role.py 训练一致
（persona prefix 注入）。同长分组批量生成，避免 SSM pad 污染（REAL-068 定论方案）。

输出: F:\\memora_data\\processed\\role\\role_v2_gen_results.json
"""
import argparse
import json
import os
import sys
import time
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
DEFAULT_CKPT = os.path.join(MEMORA_DATA, "models", "memora_role_v2", "memora_role.pt")
DEFAULT_DATA = os.path.join(MEMORA_DATA, "processed", "role", "role_core_v3.json")
DEFAULT_OUT = os.path.join(MEMORA_DATA, "processed", "role", "role_v2_gen_results.json")

PERSONA_TEMPLATE = "[角色设定] 你是「{role_name}」：{persona}\n"


def load_model(ckpt_path: str, device: str, dim: int = 1024, layers: int = 12, pad_token_id: int | None = None):
    torch.manual_seed(42)
    model = MemoraModel(vocab_size=50257, dim=dim, n_layers=layers, pad_token_id=pad_token_id)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()
    return model


def make_prompt(sample: dict, tok) -> tuple[str, list[int] | None]:
    """返回 (prompt_text, persona_ids)；persona_ids 供 O1 双注入（#REAL-099）向量通道。"""
    meta = sample.get("metadata") or {}
    role_name = meta.get("role_name", "")
    persona = meta.get("persona", "")
    persona_text = PERSONA_TEMPLATE.format(role_name=role_name, persona=persona) if role_name else ""
    prompt_text = f"{persona_text}{USER_PREFIX}{sample['prompt']}\n{ASSISTANT_PREFIX}"
    persona_ids = tok.encode(persona_text, add_special_tokens=False) if persona_text else None
    return prompt_text, persona_ids


def main():
    p = argparse.ArgumentParser(description="角色模型生成（REAL-093③ rejected 备料）")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="自测时只取前 N 条")
    args = p.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/3] 加载 tokenizer + 模型 {args.ckpt} ...")
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(args.ckpt, device, pad_token_id=tok.pad_token_id)

    print(f"[2/3] 加载数据 {args.data} ...")
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    samples = data["samples"][:args.limit] if args.limit else data["samples"]
    prompts_persona = [make_prompt(s, tok) for s in samples]
    prompts = [pt for pt, _ in prompts_persona]
    persona_list = [pid for _, pid in prompts_persona]
    prefix_ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    print(f"  样本 {len(samples)} 条")

    print(f"[3/3] 同长分组生成（greedy, max_new={args.max_new_tokens}）...")
    eos = tok.eos_token_id
    # 按 prefix 长度分桶（同长组无 pad）
    buckets: dict[int, list[int]] = {}
    for i, ids in enumerate(prefix_ids):
        buckets.setdefault(len(ids), []).append(i)
    replies: list[str] = [""] * len(samples)
    done = 0
    for length, idxs in buckets.items():
        for lo in range(0, len(idxs), args.batch):
            chunk = idxs[lo:lo + args.batch]
            input_ids = torch.tensor([prefix_ids[i] for i in chunk], dtype=torch.long, device=device)
            pids_list = [persona_list[i] for i in chunk]
            persona = None
            if any(pid is not None for pid in pids_list):
                max_p = max(len(pid) for pid in pids_list if pid is not None)
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos
                persona = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
                for k, pid in enumerate(pids_list):
                    if pid is not None:
                        persona[k, :len(pid)] = torch.tensor(pid, dtype=torch.long, device=device)
            with torch.no_grad():
                full = model.generate(input_ids, max_new_tokens=args.max_new_tokens,
                                      temperature=0, eos_token_id=eos, persona_ids=persona)
            for k, i in enumerate(chunk):
                gen = full[k][length:]
                replies[i] = tok.decode(gen, skip_special_tokens=True).strip()
            done += len(chunk)
            if done % 100 == 0:
                print(f"    {done}/{len(samples)}")
    print(f"  生成完成，耗时 {round(time.time() - t0, 1)}s")

    out = []
    for s, r, pr in zip(samples, replies, prompts):
        out.append({
            "id": s["id"], "prompt": pr, "prompt_text": s["prompt"],
            "reply": r, "chosen": s["response"],
            "metadata": {"role_name": s["metadata"].get("role_name", ""),
                         "persona": s["metadata"].get("persona", ""),
                         "source": s["metadata"].get("source", "")},
        })
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已保存 {args.out}（{len(out)} 条）")


if __name__ == "__main__":
    main()
