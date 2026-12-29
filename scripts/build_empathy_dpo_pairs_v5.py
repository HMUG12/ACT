# -*- coding: utf-8 -*-
"""T5.5 S2 收尾：v4 生成 rejected → S1 过滤 → 同 prompt 配对（PD REAL-128 Q2/Q3）

流程（按 PD 裁定，可复现）：
  1. 加载 v4 权重，对 191 条混合黄金的**角色 prompt** 批量生成回复
     （同长分组无 pad，与 eval_empathy 数学等价）
  2. S1 反向判定过滤：仅取被标记为「重复模板 / 高碎片化（星号≥4 / 核心句
     重复）」的 v4 输出作 rejected；形态良好的剔除不配对（避免 v3 式污染）
  3. 同 prompt 配对：chosen=混合黄金（角色化外壳+真实共情）/
     rejected=v4 碎片模板 → 输出 empathy_dpo_pairs_v5.json（目标 ≥150 对）

用法:
  python scripts/build_empathy_dpo_pairs_v5.py
"""
import json
import os
import sys
import time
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
    load_tokenizer, load_model, generate_batch_replies,
    apply_reverse_judgment, EMPATHY_KEYWORDS, NEGATIVE_KEYWORDS,
)

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
CHOSEN = os.path.join(ROLE_DIR, "empathy_gold_mix_v5.json")
V4_DIR = os.path.join(MEMORA_DATA, "models", "memora_role_dpo_v4")
GEN_SAVE = os.path.join(ROLE_DIR, "pb_empathy_dpov5_roleprompt_gen.json")
OUT_PAIRS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v5.json")

MAX_NEW = 48
BATCH = 16


def main():
    chosen = json.load(open(CHOSEN, encoding="utf-8"))
    print(f"混合黄金回复: {len(chosen)} 条")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"加载 v4: {V4_DIR} (device={device})")
    tokenizer = load_tokenizer()
    model = load_model(V4_DIR, device, "memora_role_dpo.pt")

    prompts = [c["prompt"] for c in chosen]
    t0 = time.time()
    replies = generate_batch_replies(model, tokenizer, prompts, device,
                                     max_new_tokens=MAX_NEW, batch_size=BATCH)
    print(f"生成完成 {len(replies)} 条，耗时 {round(time.time() - t0, 1)}s")

    # 组装 gen_results（S1 反向判定输入格式）
    gen_results = [
        {"id": c["id"], "prompt": c["prompt"], "coarse": "others",
         "reply": replies[i], "empathic": False, "reason": ""}
        for i, c in enumerate(chosen)
    ]
    Path(GEN_SAVE).write_text(
        json.dumps(gen_results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"gen_results 已落盘 {GEN_SAVE}")

    # S1 反向判定过滤：仅保留被标记的碎片/模板作 rejected
    apply_reverse_judgment(gen_results)  # 原地标记 fragmented / template-repeat
    rejected_pool = [g for g in gen_results if g["reason"] in ("fragmented", "template-repeat")]
    print(f"S1 反向判定标记: {len(rejected_pool)}/{len(gen_results)} "
          f"(fragmented {sum(1 for g in rejected_pool if g['reason']=='fragmented')} / "
          f"template {sum(1 for g in rejected_pool if g['reason']=='template-repeat')})")

    # 同 prompt 配对（id 对齐）
    by_id = {c["id"]: c for c in chosen}
    pairs = []
    for g in rejected_pool:
        c = by_id.get(g["id"])
        if c is None:
            continue
        pairs.append({
            "id": f"v5_{len(pairs):06d}",
            "prompt": c["prompt"],
            "prompt_text": f"User: {c['prompt']}\nAssistant: ",
            "chosen": c["response"],
            "rejected": g["reply"],
            "persona": c.get("persona", ""),
            "role_name": c.get("role_name", ""),
            "reject_reason": g["reason"],
            "source": c.get("source", ""),
        })

    # 质检
    n_ok = len(pairs)
    n_chosen_care = sum(1 for p in pairs
                        if any(k in p["chosen"].lower() for k in EMPATHY_KEYWORDS))
    n_rej_neg = sum(1 for p in pairs if any(k in p["rejected"].lower() for k in NEGATIVE_KEYWORDS))
    n_rej_frag = sum(1 for p in pairs if p["reject_reason"] == "fragmented")
    n_dup_rej = len(pairs) - len(set(p["rejected"] for p in pairs))
    print(f"\n[配对结果] {n_ok} 对（目标 ≥150）")
    print(f"  chosen 含关怀词: {n_chosen_care} | rejected 碎片/模板: {n_rej_frag}/{n_ok} "
          f"| rejected 含消极词: {n_rej_neg} | rejected 重复: {n_dup_rej}")
    print(f"  未配对（v4 生成形态良好，剔除）: {len(chosen) - n_ok} 条")

    json.dump(pairs, open(OUT_PAIRS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"已保存 {OUT_PAIRS}（{n_ok} 对）")

    print("\n样例（前 5 对）:")
    for p in pairs[:5]:
        print(f"  [{p['reject_reason']}] chosen: {p['chosen'][:60]} || rejected: {p['rejected'][:60]}")


if __name__ == "__main__":
    main()
