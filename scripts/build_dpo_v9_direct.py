# -*- coding: utf-8 -*-
"""PA 任务：构造 v9 直接学习 DPO 配对（COD #COD-028 ① / PD #REAL-179 裁定②）

chosen  = v9 黄金 607 条（empathy_gold_mix_v9.json）
rejected = v9 早停权重（memora_role_empathy_sft_v9.pt）对同 prompt 的 greedy 模板输出

关键（#COD-028 ② RA 复核点 + PD #REAL-099 O1 双注入规范）：
  persona 双注入保留——生成 rejected 时 input_ids 直接用 prompt_text（已含 persona
  前缀文本），并同步传 persona_ids（向量注入），与 dpo_train.py encode_pair 及
  v9 SFT 训练分布一致。temperature=0（greedy）复现 PB 观测的模板化输出（形态劣质现成）。

流程：
  1. 加载 v9 黄金 + v9 早停权重；
  2. 同长分组（无 pad，SSM 无注意力掩码）+ persona_ids 右 pad（pad_token 掩蔽），
     批量 greedy 生成 rejected；
  3. 质检：规模 607 / prompt 唯一 607 / rejected 非空 / chosen-rejected 同 prompt 对齐；
  4. 输出 empathy_dpo_v9_direct.json + stats。

用法：python scripts/build_dpo_v9_direct.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT, "scripts"))
sys.path.insert(0, os.path.join(_ACT, "src"))

import torch  # noqa: E402
from eval_empathy import load_tokenizer, load_model, NEGATIVE_KEYWORDS  # noqa: E402

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
CHOSEN = os.path.join(ROLE_DIR, "empathy_gold_mix_v9.json")
V9_CKPT_DIR = os.path.join(MEMORA_DATA, "models", "memora_role_empathy_sft_v9")
GEN_SAVE = os.path.join(ROLE_DIR, "pa_v9_direct_gen.json")
OUT_PAIRS = os.path.join(ROLE_DIR, "empathy_dpo_v9_direct.json")
OUT_STATS = os.path.join(ROLE_DIR, "empathy_dpo_v9_direct_stats.json")

PERSONA_TEMPLATE = "[角色设定] 你是「{role_name}」：{persona}\n"
MAX_NEW = 48
BATCH = 16


@torch.no_grad()
def generate_rejected_batch(model, tokenizer, samples: list[dict], device: str,
                            max_new_tokens: int = MAX_NEW, batch_size: int = BATCH) -> list[str]:
    """批量 greedy 生成 rejected（persona 双注入 + 同长分组无 pad）。

    - input_ids = prompt_text（已含 persona 前缀文本），同长分组避免 pad 污染 SSM；
    - persona_ids = persona 前缀文本 ids，右 pad 至批内最大长（encode_persona 掩蔽 pad）。
    """
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos

    items: list[tuple[list[int], list[int]]] = []
    for s in samples:
        role_name = s.get("role_name", "")
        persona = s.get("persona", "")
        ptext = PERSONA_TEMPLATE.format(role_name=role_name, persona=persona) if role_name else ""
        pids = tokenizer.encode(ptext, add_special_tokens=False) if ptext else []
        prompt_ids = tokenizer.encode(s["prompt_text"], add_special_tokens=False)
        items.append((prompt_ids, pids))

    # 同长分组（按 prompt 长度，SSM 无 pad）
    buckets: dict[int, list[int]] = {}
    for i, (pids, _) in enumerate(items):
        buckets.setdefault(len(pids), []).append(i)

    replies: list[str] = [""] * len(items)
    for length, idxs in buckets.items():
        for lo in range(0, len(idxs), batch_size):
            chunk = idxs[lo:lo + batch_size]
            input_ids = torch.tensor([items[i][0] for i in chunk], dtype=torch.long, device=device)
            max_lp = max(len(items[i][1]) for i in chunk)
            if max_lp > 0:
                pmat = torch.full((len(chunk), max_lp), pad, dtype=torch.long, device=device)
                for k, i in enumerate(chunk):
                    pids = items[i][1]
                    if pids:
                        pmat[k, :len(pids)] = torch.tensor(pids, dtype=torch.long, device=device)
                persona_ids = pmat
            else:
                persona_ids = None
            full = model.generate(input_ids, max_new_tokens=max_new_tokens,
                                  temperature=0.0, eos_token_id=eos,
                                  persona_ids=persona_ids)
            for k, i in enumerate(chunk):
                replies[i] = tokenizer.decode(full[k][length:], skip_special_tokens=True).strip()
    return replies


def main():
    print("=" * 64)
    print("PA v9 直接学习 DPO 配对（COD #COD-028 ①）：chosen=黄金 v9 / rejected=v9 早停 greedy")
    print("=" * 64)

    data = json.loads(Path(CHOSEN).read_text(encoding="utf-8"))
    samples = data["samples"] if isinstance(data, dict) else data
    print(f"[数据] chosen 黄金 v9：{len(samples)} 条")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer()

    # ---- 1. 生成 rejected（若 gen 已存在则复用，免重跑 GPU）----
    if Path(GEN_SAVE).exists():
        gen = json.loads(Path(GEN_SAVE).read_text(encoding="utf-8"))
        print(f"[跳过生成] 复用 {GEN_SAVE}（{len(gen)} 条）")
    else:
        model = load_model(V9_CKPT_DIR, device, "memora_role_empathy_sft_v9.pt")
        replies = generate_rejected_batch(model, tokenizer, samples, device)
        gen = [{"id": s["id"], "rejected": replies[i]} for i, s in enumerate(samples)]
        Path(GEN_SAVE).write_text(json.dumps(gen, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[生成完成] 已落盘 {GEN_SAVE}（{len(gen)} 条）")

    # ---- 2. 配对（chosen-rejected 同 prompt 对齐）----
    rejected_by_id = {g["id"]: g["rejected"] for g in gen}
    pairs = []
    for s in samples:
        r = rejected_by_id.get(s["id"], "")
        pairs.append({
            "id": f"v9d_{len(pairs):06d}",
            "prompt": s["prompt"],
            "prompt_text": s["prompt_text"],  # 含 persona 前缀，与 v9 SFT / dpo_train 一致
            "chosen": s["response"],
            "rejected": r,
            "persona": s.get("persona", ""),
            "role_name": s.get("role_name", ""),
            "emotion": s.get("emotion", ""),
            "source": s.get("source", ""),
        })
    print(f"[配对] 构造 {len(pairs)} 对（chosen=黄金 v9 / rejected=v9 早停 greedy）")

    # ---- 3. 质检 ----
    n = len(pairs)
    empty_rej = sum(1 for p in pairs if not p["rejected"].strip())
    neg_rej = sum(1 for p in pairs if any(k in p["rejected"].lower() for k in NEGATIVE_KEYWORDS))
    same = sum(1 for p in pairs if p["chosen"].strip().lower() == p["rejected"].strip().lower())
    prompt_uniq = len(set(p["prompt"] for p in pairs))
    print(f"[质检] 规模 {n} | prompt 唯一 {prompt_uniq}/{len(samples)} | rejected 非空-缺失 {empty_rej}"
          f" | 含消极 {neg_rej}（信息性，不剔除）| 同文 {same}")

    # ---- 4. 落盘 ----
    Path(OUT_PAIRS).write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    stats = {
        "n": n, "prompt_unique": prompt_uniq, "empty_rejected": empty_rej,
        "rejected_negative": neg_rej, "same": same,
        "chosen_weight": "empathy_gold_mix_v9", "rejected_weight": "memora_role_empathy_sft_v9",
        "decode": "greedy(temperature=0)", "persona_injection": "dual(text_prefix+persona_ids)",
        "max_new_tokens": MAX_NEW,
    }
    Path(OUT_STATS).write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已保存 {OUT_PAIRS}（{n} 对）+ 质检 {OUT_STATS}")

    print("\n样例（前 5 对）:")
    for p in pairs[:5]:
        print(f"  [{p['emotion']}/{p['role_name']}] chosen: {p['chosen'][:55]}")
        print(f"       rejected: {p['rejected'][:55]}")


if __name__ == "__main__":
    main()
