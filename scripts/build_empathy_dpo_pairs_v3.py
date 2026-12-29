"""REAL-118① rejected 治理：构建 empathy_dpo_pairs_v3.json（剔除含共情词样本）

PD 裁定 B 方案：v3 失败根因为 rejected 污染（v2 模型输出 55% 含共情词，
DPO 反向回避共情词本身）。治理：
  a. 以 eval_empathy 完整 EMPATHY_KEYWORDS 词表从 v2 模型输出（1100 条）中
     剔除含共情词的样本，仅保留纯角色化坏样本（无共情词）；
  b. 若保留量 <500：用 memora_role_dpo（单域，共情率 0.306）重新生成补足
     （同样剔除含共情词者），目标 ≥700 对；
  c. 质检同前（id 对齐/去重/非空/不等长），上报规模与含词率。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MEMORA_DATA = "F:\\memora_data"
DEFAULT_VAL = Path(MEMORA_DATA) / "processed" / "empathy" / "empathy_val.json"
DEFAULT_GEN = Path(MEMORA_DATA) / "processed" / "role" / "pb_empathy_dpov2_gen_1100.json"
DEFAULT_OUT = Path(MEMORA_DATA) / "processed" / "role" / "empathy_dpo_pairs_v3.json"

# 与 eval_empathy.py EMPATHY_KEYWORDS 完全一致（治理口径：含任一即剔除）
EMPATHY_KEYWORDS = [
    "sorry", "apologize", "understand", "feel", "feeling", "must be", "must have",
    "hard", "difficult", "tough", "hope", "support", "here for", "okay", "ok,",
    "sad", "upset", "worried", "glad", "happy", "proud", "excited", "afraid",
    "scared", "angry", "frustrat", "that sounds", "i hear", "i get it",
    "you're not alone", "take care", "don't worry", "cheer up", "hang in there",
    "comfort", "relate", "i know how", "that must", "it's okay", "it is okay",
    "please don't", "i'm here", "im here", "sending",
]

MIN_REPLY = 4


def has_empathy_kw(text: str) -> bool:
    rl = text.lower()
    return any(k in rl for k in EMPATHY_KEYWORDS)


def load_samples(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["samples"] if isinstance(data, dict) and "samples" in data else data


def main():
    p = argparse.ArgumentParser(description="rejected 治理（REAL-118①）")
    p.add_argument("--val", default=str(DEFAULT_VAL))
    p.add_argument("--gen", default=str(DEFAULT_GEN))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args()

    val_samples = load_samples(Path(args.val))
    gen_results = load_samples(Path(args.gen))
    chosen_map = {s["id"]: s for s in val_samples}

    # a. 剔除含共情词样本
    kept = [r for r in gen_results if not has_empathy_kw(r.get("reply") or "")]
    removed = len(gen_results) - len(kept)
    ratio_kept = len(kept) / len(gen_results)
    print(f"gen 总数 {len(gen_results)}；剔除含共情词 {removed}（{removed/len(gen_results)*100:.1f}%）"
          f"；保留纯角色化 {len(kept)}（{ratio_kept*100:.1f}%）")

    # 配对（id 对齐 / 去重 / 非空 / 不等长）
    pairs: list[dict] = []
    skipped: Counter = Counter()
    seen_prompts: set[str] = set()
    for r in kept:
        sid = r.get("id")
        reply = (r.get("reply") or "").strip()
        prompt = (r.get("prompt") or "").strip()
        if sid not in chosen_map:
            skipped["val 中无此 id"] += 1
            continue
        chosen = (chosen_map[sid].get("response") or "").strip()
        if len(chosen) < MIN_REPLY:
            skipped["chosen 过短"] += 1
            continue
        if len(reply) < MIN_REPLY:
            skipped["rejected 过短"] += 1
            continue
        if prompt in seen_prompts:
            skipped["prompt 重复"] += 1
            continue
        seen_prompts.add(prompt)
        pairs.append({
            "id": f"dpo_empathy_{len(pairs):06d}",
            "prompt": prompt,
            "prompt_text": f"User: {prompt}\nAssistant: ",
            "role_name": "",
            "persona": "",
            "chosen": chosen,
            "rejected": reply,
            "reject_reason": "纯角色化跑偏输出（无共情词，rejected 治理后）",
        })

    n = len(pairs)
    dup_chosen = sum(1 for c in Counter(x["chosen"] for x in pairs).values() if c > 1)
    dup_rej = sum(1 for c in Counter(x["rejected"] for x in pairs).values() if c > 1)
    empty = sum(1 for x in pairs if not x["chosen"].strip() or not x["rejected"].strip())
    same = sum(1 for x in pairs if x["chosen"].strip().lower() == x["rejected"].strip().lower())
    kw_in_rejected = sum(1 for x in pairs if has_empathy_kw(x["rejected"]))
    kw_in_chosen = sum(1 for x in pairs if has_empathy_kw(x["chosen"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n===== empathy_dpo_pairs_v3 治理质检 =====")
    print(f"规模: {n} 对（目标 ≥700；与 role 900 对混合占比 {n/(n+900)*100:.1f}%）")
    print(f"跳过明细: {dict(skipped)}")
    print(f"chosen 重复: {dup_chosen} / rejected 重复: {dup_rej} / 空值: {empty} / 同文: {same}")
    print(f"rejected 含共情词率: {kw_in_rejected}/{n}（{kw_in_rejected/n*100:.1f}%，要求 0）")
    print(f"chosen 含共情词率: {kw_in_chosen}/{n}（{kw_in_chosen/n*100:.1f}%，黄金回复自然含词，预期高）")
    print(f"已保存 {out_path}")


if __name__ == "__main__":
    main()
