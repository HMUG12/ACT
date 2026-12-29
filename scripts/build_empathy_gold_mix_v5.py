# -*- coding: utf-8 -*-
"""T5.5 S2：构造「角色化+共情」混合黄金回复集（PD REAL-125 S2）

目标：从角色语料（PIPPA/OpenCharacter）中筛「带角色语气的关怀回复」——
chosen 形态 = 角色化外壳 + 真实共情（该形态从未出现在任一侧训练数据，是
v4 双域 DPO 无法合成的目标形态）。

筛选规则（与 S1 判定口径一致，透明可审计）：
  1. response 含 ≥1 个「明确关怀表达」词（CARE：sorry/support/comfort/here for/
     don't worry/i'm here/understand/i know how 等——排除仅弱情绪词 feel/hard/
     glad 等描述词的误筛）
  2. 不含 NEGATIVE_KEYWORDS（非消极回应）
  3. 动作星号 <4（非高碎片化，PD S1 口径）
  4. 规范化核心句非重复模板（跨全源出现 <3 次）
  5. response 全局去重

同时构建 rejected 池（去模板化治理）：
  - 从 v3/v4 模型 gen_results 提取「重复模板 + 高碎片化（星号≥4）」样本
  - 供 S3 DPO 配对（chosen=混合黄金，rejected=模板/碎片）

用法:
  python scripts/build_empathy_gold_mix_v5.py
"""
import json
import os
import sys
from collections import Counter

_ACT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT, "scripts"))
from eval_empathy import (  # noqa: E402
    EMPATHY_KEYWORDS, NEGATIVE_KEYWORDS, norm_core, flag_repetitive_templates,
)

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
TRAIN_V2 = os.path.join(ROLE_DIR, "role_train_v2.json")
CORE_V3 = os.path.join(ROLE_DIR, "role_core_v3.json")
GEN_V3 = os.path.join(ROLE_DIR, "pb_empathy_dpov3_gen_results.json")
GEN_V4 = os.path.join(ROLE_DIR, "pb_empathy_dpov4_gen_results.json")
OUT_CHOSEN = os.path.join(ROLE_DIR, "empathy_gold_mix_v5.json")
OUT_REJECTED = os.path.join(ROLE_DIR, "empathy_gold_rejected_v5.json")

# 明确关怀表达（主动理解/安慰/支持/陪伴/关切）——命中任一即计为「带角色语气的关怀回复」
CARE = [
    "sorry", "apologize", "support", "here for", "comfort", "take care",
    "don't worry", "dont worry", "cheer up", "hang in there", "i'm here",
    "im here", "sending", "not alone", "i know how", "i hear", "i get it",
    "that must", "that sounds", "relate", "understand", "i'm sorry",
    "im sorry", "my dear", "what's wrong", "whats wrong", "are you okay",
    "are you alright", "i hope you", "i'll be here", "ill be here",
    "you can count on", "i'll help", "ill help", "let me help", "be okay",
]


def load_samples(path: str) -> list[dict]:
    return json.load(open(path, encoding="utf-8"))["samples"]


def is_gold_candidate(resp: str) -> bool:
    """混合黄金候选判定：含明确关怀表达、非消极、非高碎片化。"""
    rl = resp.lower()
    if any(k in rl for k in NEGATIVE_KEYWORDS):
        return False
    if not any(k in rl for k in CARE):
        return False
    if resp.count("*") >= 4:
        return False
    return True


def build_chosen() -> list[dict]:
    out = []
    for path, tag in ((TRAIN_V2, "pippa_train_v2"), (CORE_V3, "role_core_v3")):
        for s in load_samples(path):
            resp = s["response"]
            if not is_gold_candidate(resp):
                continue
            meta = s.get("metadata") or {}
            out.append({
                "id": s["id"],
                "prompt": s.get("prompt", ""),
                "prompt_text": s.get("text", ""),
                "response": resp,
                "persona": meta.get("persona", ""),
                "role_name": meta.get("role_name", ""),
                "source": tag,
            })
    # 重复模板剔除（跨全源规范化核心句 ≥3 次）
    cc = Counter(norm_core(c["response"]) for c in out)
    out = [c for c in out if cc[norm_core(c["response"])] < 3]
    # response 全局去重（同源优先保留：先 train_v2 后 core_v3，天然优先）
    seen, dedup = set(), []
    for c in out:
        if c["response"] in seen:
            continue
        seen.add(c["response"])
        dedup.append(c)
    return dedup


def build_rejected() -> list[dict]:
    out = []
    for gen_path in (GEN_V4, GEN_V3):
        gen = json.load(open(gen_path, encoding="utf-8"))
        reps = flag_repetitive_templates(gen)
        for r in gen:
            reply = r["reply"]
            core = norm_core(reply)
            if reply.count("*") >= 4:
                out.append({"id": r["id"], "prompt": r["prompt"], "reply": reply,
                            "reason": "fragmented", "source": os.path.basename(gen_path)})
            elif core and core in reps:
                out.append({"id": r["id"], "prompt": r["prompt"], "reply": reply,
                            "reason": "template-repeat", "source": os.path.basename(gen_path)})
    # rejected 去重
    seen, dedup = set(), []
    for r in out:
        if r["reply"] in seen:
            continue
        seen.add(r["reply"])
        dedup.append(r)
    return dedup


def main():
    chosen = build_chosen()
    rejected = build_rejected()

    # 质检
    n_emp = sum(1 for c in chosen if any(k in c["response"].lower() for k in CARE))
    n_neg = sum(1 for c in chosen if any(k in c["response"].lower() for k in NEGATIVE_KEYWORDS))
    n_frag = sum(1 for c in chosen if c["response"].count("*") >= 4)
    n_dup = len(chosen) - len(set(c["response"] for c in chosen))
    src = Counter(c["source"] for c in chosen)
    print(f"[chosen] 混合黄金回复（明确关怀口径）: {len(chosen)} 条（目标 ≥300）")
    print(f"  含明确关怀词: {n_emp} / 含消极词: {n_neg} / 高碎片化: {n_frag} / 重复: {n_dup}")
    print(f"  来源分布: {dict(src)} | 角色覆盖: {len(set(c['role_name'] for c in chosen))} 个角色")
    print(f"[rejected] 模板/碎片池: {len(rejected)} 条 "
          f"（fragmented {sum(1 for r in rejected if r['reason']=='fragmented')} / "
          f"template {sum(1 for r in rejected if r['reason']=='template-repeat')}）")

    json.dump(chosen, open(OUT_CHOSEN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(rejected, open(OUT_REJECTED, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"已保存 {OUT_CHOSEN}（{len(chosen)} 条）")
    print(f"已保存 {OUT_REJECTED}（{len(rejected)} 条）")

    print("\n样例（chosen 前 5）:")
    for c in chosen[:5]:
        print(f"  [{c['role_name'][:30]}] {c['response'][:90]}")
    print("\n样例（rejected 前 5）:")
    for r in rejected[:5]:
        print(f"  [{r['reason']}] {r['reply'][:90]}")


if __name__ == "__main__":
    main()
