# -*- coding: utf-8 -*-
"""PC 任务：构造 v8 DPO 配对（COD #COD-002 派发 / PD #REAL-156）

流程（复用 v5/v6 治理链，权重 v7）：
  1. 用 v7 权重（memora_role_dpo_v7，当前最优）对 empathy_gold_mix_v8.json 600 条
     prompt 生成（greedy，max_new=48，同长分组无 pad）；
  2. S1 反向判定（apply_reverse_judgment）标记 fragmented / template-repeat；
  3. rejected 构造（同 prompt 配对）：
     - template-repeat（模板化共情=AI 味，v6 豁免 CARE）→ rejected
     - fragmented（碎片化，形态劣质）→ rejected
     - 未标记且不含 CARE（废话模板）→ rejected（v5 扩容口径）
     - 未标记且含 CARE（形态良好=真实共情）→ 不配（防 v3 式污染）
  4. 双侧 CARE 密度差 ≤10pp 预检（PD #REAL-156：chosen 基准 41%，
     rejected 须 ≥31% 或构造后达标）；
  5. 质检：rejected 含消极 0 / 同文 0 / prompt 唯一 600 / 双侧密度差；
  6. 输出 empathy_dpo_pairs_v8.json + stats（附双侧密度差数据供 RA 复查 #RA-017）。

用法:
  python scripts/build_empathy_dpo_pairs_v8.py
"""
import json
import os
import random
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

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
CHOSEN = os.path.join(ROLE_DIR, "empathy_gold_mix_v8.json")
V7_DIR = os.path.join(MEMORA_DATA, "models", "memora_role_dpo_v7")
GEN_SAVE = os.path.join(ROLE_DIR, "pc_empathy_dpov8_gen.json")
OUT_PAIRS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v8.json")
OUT_STATS = os.path.join(ROLE_DIR, "empathy_dpo_pairs_v8_stats.json")

MAX_NEW = 48
BATCH = 16
CARE_DIFF_PP = 10          # 双侧 CARE 密度差上限（PD #REAL-156 预检）
CHOSEN_CARE_BASE = 0.41    # chosen 基准（#REAL-154 修订版实测 246/600）


def has_care(text: str) -> bool:
    """CARE 词命中（与 build_empathy_gold_mix_v8.CARE 纯化版同口径）。"""
    from build_empathy_gold_mix_v8 import CARE
    rl = (text or "").lower()
    return any(k in rl for k in CARE)


def main():
    print("=" * 64)
    print("PC v8 DPO 配对构造（COD #COD-002）：chosen=黄金 v8 / rejected=碎片模板")
    print("=" * 64)

    chosen = json.load(open(CHOSEN, encoding="utf-8"))["samples"]
    print(f"[数据] chosen 黄金 v8：{len(chosen)} 条")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer()

    # ---- 1. 生成（若 gen 已存在则复用，免重跑 GPU）----
    if Path(GEN_SAVE).exists():
        gen = json.load(open(GEN_SAVE, encoding="utf-8"))
        print(f"[跳过生成] 复用 {GEN_SAVE}（{len(gen)} 条）")
    else:
        model = load_model(V7_DIR, device, "memora_role_dpo.pt")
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
        print(f"[生成完成] 已落盘 {GEN_SAVE}（{len(gen)} 条）")

    # ---- 2. S1 反向判定 ----
    apply_reverse_judgment(gen)
    from collections import Counter
    reason_cnt = Counter(g["reason"] for g in gen)
    print(f"[S1 反向判定] 分布：{dict(reason_cnt)}")

    # ---- 3. rejected 构造（同 prompt 配对）----
    by_id = {c["id"]: c for c in chosen}
    pairs = []
    drop_care_wellformed = 0   # 未标记且含 CARE（形态良好）→ 不配
    drop_neg = 0               # 含消极 → 不配
    for g in gen:
        c = by_id.get(g["id"])
        if c is None:
            continue
        r = g["reply"]
        rl = r.lower()
        reason = g["reason"]
        # 消极剔除（rejected 不得含消极，v5/v6 口径）
        if any(k in rl for k in NEGATIVE_KEYWORDS):
            drop_neg += 1
            continue
        if reason in ("template-repeat", "fragmented"):
            pass  # 模板/碎片：豁免 CARE，作 rejected（v6 #REAL-142① 口径）
        elif has_care(r):
            drop_care_wellformed += 1
            continue  # 未标记且含 CARE = 形态良好共情，不可作 rejected（防 v3 污染）
        pairs.append({
            "id": f"v8_{len(pairs):06d}",
            "prompt": c["prompt"],
            "prompt_text": c["prompt_text"],  # 含 persona 前缀，与 v8 SFT 一致（O1 双注入）
            "chosen": c["response"],
            "rejected": r,
            "persona": c.get("persona", ""),
            "role_name": c.get("role_name", ""),
            "reject_reason": reason if reason else "junk-template",
            "source": c.get("source", ""),
            "emotion": c.get("emotion", ""),
        })
    print(f"[配对] 构造 {len(pairs)} 对 | 丢弃：含消极 {drop_neg} / 形态良好含CARE {drop_care_wellformed}")

    # ---- 4. 双侧 CARE 密度差预检 + 构造后达标（PD #REAL-156）----
    # 初检：全量 pairs
    def dens(pairs_):
        n_ = len(pairs_)
        cho_ = sum(1 for p in pairs_ if has_care(p["chosen"])) / n_
        rej_ = sum(1 for p in pairs_ if has_care(p["rejected"])) / n_
        return cho_, rej_, abs(cho_ - rej_) * 100

    n0 = len(pairs)
    cho0, rej0, diff0 = dens(pairs)
    print(f"\n[初检] chosen {cho0:.1%} | rejected {rej0:.1%} | 双侧差 {diff0:.1f}pp（须 ≤{CARE_DIFF_PP}pp）")

    if diff0 > CARE_DIFF_PP:
        # 构造后达标：junk-template（不含 CARE）拉低 rejected 密度；good（template/
        # fragmented）含 CARE 高。贪心调节 junk 保留量 k（seed=42 可复现），
        # 取使 |差|≤10pp 且保留对最多的 k。
        good = [p for p in pairs if p["reject_reason"] in ("template-repeat", "fragmented")]
        junk = [p for p in pairs if p["reject_reason"] == "junk-template"]
        rng = random.Random(42)
        rng.shuffle(junk)
        best_k, best_diff = -1, None
        for k in range(len(junk), -1, -1):
            sub = good + junk[:k]
            _, _, d = dens(sub)
            if d <= CARE_DIFF_PP:
                best_k, best_diff = k, d
                break
        if best_k >= 0:
            pairs = good + junk[:best_k]
            n1 = len(pairs)
            cho1, rej1, diff1 = dens(pairs)
            print(f"[构造后达标] 剔除 junk {len(junk) - best_k} 条 → 保留 {n1} 对 "
                  f"（good {len(good)} + junk {best_k}）")
            print(f"  复核：chosen {cho1:.1%} | rejected {rej1:.1%} | 双侧差 {diff1:.1f}pp → "
                  f"{'PASS' if diff1 <= CARE_DIFF_PP else 'FAIL'}")
        else:
            print("[构造后达标] 无可行 k（good 侧密度差已 >10pp），保持全量并标记 FAIL")

    # ---- 5. 密度差终检（与初检/构造后统一口径）----
    n = len(pairs)
    cho_care = sum(1 for p in pairs if has_care(p["chosen"]))
    rej_care = sum(1 for p in pairs if has_care(p["rejected"]))
    cho_dens = cho_care / n
    rej_dens = rej_care / n
    diff_pp = abs(cho_dens - rej_dens) * 100
    print(f"\n[密度差终检] chosen CARE 密度 {cho_dens:.1%}（{cho_care}/{n}）| "
          f"rejected CARE 密度 {rej_dens:.1%}（{rej_care}/{n}）| 双侧差 {diff_pp:.1f}pp（须 ≤{CARE_DIFF_PP}pp）")
    print(f"  判定：{'PASS' if diff_pp <= CARE_DIFF_PP else 'FAIL'}")
    print(f"  初检对 vs 终检对：{n0} → {n}")

    # ---- 5. 质检 ----
    rej_neg = sum(1 for p in pairs if any(k in p["rejected"].lower() for k in NEGATIVE_KEYWORDS))
    same = sum(1 for p in pairs if p["chosen"].strip().lower() == p["rejected"].strip().lower())
    prompt_uniq = len(set(p["prompt"] for p in pairs))
    rr = Counter(p["reject_reason"] for p in pairs)
    print(f"[质检] 规模 {n} | prompt 唯一 {prompt_uniq}/600 | rejected 含消极 {rej_neg}（须 0）| 同文 {same}")
    print(f"  rejected 构成：{dict(rr)}")
    # S1 形态占比（rejected 侧碎片/模板比例，供 RA 复查）
    s1_frag_tpl = sum(1 for p in pairs if p["reject_reason"] in ("template-repeat", "fragmented"))
    print(f"  rejected 中 S1 碎片/模板占比：{s1_frag_tpl}/{n}（{s1_frag_tpl / n:.1%}）")

    json.dump(pairs, open(OUT_PAIRS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"n": n, "chosen_care_density": round(cho_dens, 4),
               "rejected_care_density": round(rej_dens, 4),
               "diff_pp": round(diff_pp, 2), "pass_precheck": diff_pp <= CARE_DIFF_PP,
               "init_n": n0, "init_diff_pp": round(diff0, 2),
               "rejected_neg": rej_neg, "same": same, "prompt_unique": prompt_uniq,
               "reasons": dict(rr), "s1_frag_tpl_ratio": round(s1_frag_tpl / n, 4),
               "weight": "memora_role_dpo_v7", "gen_save": GEN_SAVE},
              open(OUT_STATS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n已保存 {OUT_PAIRS}（{n} 对）+ 质检 {OUT_STATS}")

    print("\n样例（前 5 对）:")
    for p in pairs[:5]:
        print(f"  [{p['reject_reason']}] chosen: {p['chosen'][:50]} || rejected: {p['rejected'][:50]}")


if __name__ == "__main__":
    main()
