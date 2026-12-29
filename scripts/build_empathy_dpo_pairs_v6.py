# -*- coding: utf-8 -*-
"""v6 模板治理配对（PD REAL-140 A 方案）

流程（复用 build_empathy_dpo_pairs_v5 流程，权重 v4→v5）：
  1. 用 v5 权重（memora_role_dpo_v5）对 empathy_gold_mix_v5.json 194 条 prompt 生成
     （greedy，max_new=48，同长分组无 pad）；若 gen 已存在则跳过生成；
  2. S1 反向判定（apply_reverse_judgment）标记 fragmented / template-repeat；
  3. 仅提取「复用模板句」（template-repeat）作 rejected；形态良好/废话模板不配对
     （防 v3 式污染，PD REAL-140②）；
  4. rejected 剔含 CARE 词者（双重保险，宁可少配不可污染，PD REAL-140③）；
  5. 同 prompt（id 对齐）配对 chosen=混合黄金 response；
  6. 合并原 empathy_dpo_pairs_v5.json（168 对）→ empathy_dpo_pairs_v6.json；
  7. 质检：rejected 含 CARE 0 / 含消极 0 / chosen 含 CARE 100% / rejected 重复 0。

用法:
  python scripts/build_empathy_dpo_pairs_v6.py
"""
import json
import os
import sys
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
from eval_empathy import (  # noqa: E402
    load_tokenizer, load_model, generate_batch_replies, apply_reverse_judgment,
    NEGATIVE_KEYWORDS,
)
from build_empathy_gold_mix_v5 import CARE  # noqa: E402

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
CHOSEN = os.path.join(ROLE_DIR, "empathy_gold_mix_v5.json")
V5_DIR = os.path.join(MEMORA_DATA, "models", "memora_role_dpo_v5")
GEN_SAVE = os.path.join(ROLE_DIR, "pb_empathy_dpov6_gen.json")
V5_PAIRS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v5.json")
OUT_PAIRS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v6.json")
OUT_STATS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v6_stats.json")

MAX_NEW = 48
BATCH = 16


def has_care(text: str) -> bool:
    rl = (text or "").lower()
    return any(k in rl for k in CARE)


def main():
    chosen = json.load(open(CHOSEN, encoding="utf-8"))
    print(f"混合黄金回复: {len(chosen)} 条")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer()

    # 1. 生成（若 gen 已存在则复用，免重跑 GPU）
    if Path(GEN_SAVE).exists():
        gen = json.load(open(GEN_SAVE, encoding="utf-8"))
        print(f"[跳过生成] 复用已有 gen {GEN_SAVE}（{len(gen)} 条）")
    else:
        model = load_model(V5_DIR, device, "memora_role_dpo.pt")
        prompts = [c["prompt"] for c in chosen]
        replies = generate_batch_replies(model, tokenizer, prompts, device,
                                         max_new_tokens=MAX_NEW, batch_size=BATCH)
        gen = [
            {"id": c["id"], "prompt": c["prompt"], "coarse": "others",
             "reply": replies[i], "empathic": False, "reason": ""}
            for i, c in enumerate(chosen)
        ]
        Path(GEN_SAVE).write_text(json.dumps(gen, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(f"gen 已落盘 {GEN_SAVE}（{len(gen)} 条）")

    # 2. S1 反向判定 + 仅取复用模板句
    apply_reverse_judgment(gen)
    rejected_pool = [g for g in gen if g["reason"] == "template-repeat"]
    frag_pool = [g for g in gen if g["reason"] == "fragmented"]
    print(f"S1 标记: template-repeat {len(rejected_pool)} | fragmented {len(frag_pool)}")
    print(f"  （v6 仅取 template-repeat，fragmented 丢弃）")

    # 3. 配对（id 对齐）
    #    #REAL-142①：template-repeat 类豁免 CARE 剔除（跨样本核心句完全一致 = 客观
    #    「非真实共情」信号，可靠性高于 CARE 词表单点命中）；fragmented/junk 类仍执行
    #    CARE 剔除——当前 v6 仅取 template-repeat，故此处无 fragmented/junk 需剔除。
    by_id = {c["id"]: c for c in chosen}
    new_pairs = []
    for g in rejected_pool:
        c = by_id.get(g["id"])
        if c is None:
            continue
        new_pairs.append({
            "id": f"v6_{len(new_pairs):06d}",
            "prompt": c["prompt"],
            "prompt_text": f"User: {c['prompt']}\nAssistant: ",
            "chosen": c["response"],
            "rejected": g["reply"],
            "persona": c.get("persona", ""),
            "role_name": c.get("role_name", ""),
            "reject_reason": "template-repeat",
            "source": c.get("source", ""),
        })
    print(f"新增模板治理对: {len(new_pairs)}（template-repeat 豁免 CARE 全量入池）")

    # 4. 合并原 168 对
    old_pairs = json.load(open(V5_PAIRS, encoding="utf-8"))
    all_pairs = old_pairs + new_pairs
    print(f"原 v5 配对: {len(old_pairs)} | 合并后 v6: {len(all_pairs)} 对")

    # 5. 质检
    n = len(all_pairs)
    tr_rej = [p for p in all_pairs if p["reject_reason"] == "template-repeat"]
    tr_care = sum(1 for p in tr_rej if has_care(p["rejected"]))
    other_rej_care = sum(1 for p in all_pairs if p["reject_reason"] != "template-repeat" and has_care(p["rejected"]))
    rej_neg = sum(1 for p in all_pairs if any(k in p["rejected"].lower() for k in NEGATIVE_KEYWORDS))
    cho_care = sum(1 for p in all_pairs if has_care(p["chosen"]))
    rej_dup = n - len(set(p["rejected"] for p in all_pairs))
    same = sum(1 for p in all_pairs if p["chosen"] == p["rejected"])
    rr = {}
    for p in all_pairs:
        rr[p["reject_reason"]] = rr.get(p["reject_reason"], 0) + 1
    print(f"\n[v6 配对质检] {n} 对（目标 ~222）")
    print(f"  template-repeat 含 CARE: {tr_care}（豁免，预期）| 非 template 含 CARE: {other_rej_care}（须 0）")
    print(f"  rejected 含消极: {rej_neg}（须 0）| rejected 重复: {rej_dup} | 同文: {same}")
    print(f"  chosen 含 CARE: {cho_care}/{n} | rejected 构成: {rr}")

    json.dump(all_pairs, open(OUT_PAIRS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"n": n, "template_care": tr_care, "other_rejected_care": other_rej_care,
               "rejected_neg": rej_neg, "chosen_care": cho_care, "rejected_dup": rej_dup,
               "same": same, "reasons": rr, "new_pairs": len(new_pairs)},
              open(OUT_STATS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"已保存 {OUT_PAIRS}（{n} 对）")

    print("\n新增治理对样例（前 5）:")
    for p in new_pairs[:5]:
        print(f"  chosen: {p['chosen'][:55]} || rejected: {p['rejected'][:55]}")


if __name__ == "__main__":
    main()
