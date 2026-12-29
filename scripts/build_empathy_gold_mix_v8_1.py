# -*- coding: utf-8 -*-
"""PC 任务：v8.1 ED 数据治理版黄金集（响应 PD #REAL-162 裁定② / #COD-007 后续派发）

基于 v8（build_empathy_gold_mix_v8.py）复用三问/词表/角色轮询逻辑，新增 ED 数据治理：
  1. 去模板化（#REAL-162 裁定②-1）：
     - sorry 家族占比门槛 ≤15%（目标 600 → sorry 样本 ≤90）
     - sorry 家族内部按 norm_core 去重（"sorry to hear" / "I am sorry" 开头句式
       同核心句仅保留 1 条，杜绝重复模板）
     - 归一化完全重复句 0 维持（从严：最终集 ≥2 次重复 = 0）
  2. 多样性校验（裁定②-2）：复用 v8 三问 ≥2 + Q3 强制 + 极性反转排除口径；
     CARE 密度基准维持修订版 41% 口径（报告实际，不强制）
  3. source 字段规范化（裁定②-3 / #PC-001 承诺）：source="ED" + metadata 透传
     ED 原始 id 与语料出处，禁止自命名
输出：F:\\memora_data\\processed\\role\\empathy_gold_mix_v8_1.json
  （#REAL-162 裁定④：以 v8.1 命名，禁止覆盖 v8 原始产物）

用法:
  python scripts/build_empathy_gold_mix_v8_1.py
"""
import json
import math
import os
import random
import re
from collections import Counter

from build_empathy_gold_mix_v8 import (
    EMPATHY_TRAIN, ROLE_CORE_V3, PERSONA_TEMPLATE, USER_PREFIX, ASSISTANT_PREFIX,
    MIN_RESP_WORDS, REPEAT_TEMPLATE_MIN, FRAGMENT_STAR_MIN, TARGET_N, MAX_PER_ROLE,
    CARE, NEGATIVE_KEYWORDS, NEGATIVE_TRIGGER, COARSE_EMOTION_WORDS,
    EMOTION_COARSE_MAP, norm_core, three_questions, polarity_inversion,
    q1_acknowledge, q2_care, q3_match,
)

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
OUT_PATH = os.path.join(ROLE_DIR, "empathy_gold_mix_v8_1.json")

SORRY_CAP_PP = 15          # sorry 家族占比上限（PD #REAL-162 裁定②-1：≤15%）
SORRY_CAP = math.ceil(TARGET_N * SORRY_CAP_PP / 100.0)  # 600 → 90
SEED = 42                  # 沿用 v8 seed=42 可复现约定


def sorry_family(t: str) -> bool:
    return "sorry" in (t or "").lower()


def dedup_by_core(pool):
    """按 norm_core 去重（同核心句仅保留 1 条），返回去重后列表。"""
    seen, out = set(), []
    for item in pool:
        c = norm_core(item["sample"]["response"])
        if c in seen:
            continue
        seen.add(c)
        out.append(item)
    return out


def main():
    print("=" * 64)
    print("PC v8.1 ED 数据治理版黄金集（PD #REAL-162 裁定②）：去模板 + source 规范化")
    print("=" * 64)

    # ---- 1. 加载数据（同 v8）----
    ed = json.load(open(EMPATHY_TRAIN, encoding="utf-8"))["samples"]
    role_pool = json.load(open(ROLE_CORE_V3, encoding="utf-8"))["samples"]
    roles, seen_role = [], set()
    for s in role_pool:
        rn = s.get("metadata", {}).get("role_name", "")
        ps = s.get("metadata", {}).get("persona", "")
        if rn and rn not in seen_role:
            seen_role.add(rn)
            roles.append({"role_name": rn, "persona": ps})
    print(f"[数据] empathy_train {len(ed)} 条 | 角色池 {len(roles)} 个")

    # ---- 2. 规则预筛（同 v8）----
    cand = []
    seen_prompt, seen_resp = set(), set()
    for s in ed:
        resp = (s.get("response") or "").strip()
        prompt = (s.get("prompt") or "").strip()
        if not prompt or not resp:
            continue
        rl = resp.lower()
        if len(re.findall(r"[a-z']+", rl)) < MIN_RESP_WORDS:
            continue
        if any(k in rl for k in NEGATIVE_KEYWORDS):
            continue
        if resp.count("*") >= FRAGMENT_STAR_MIN:
            continue
        if resp in seen_resp or prompt in seen_prompt:
            continue
        seen_resp.add(resp)
        seen_prompt.add(prompt)
        cand.append(s)
    print(f"[预筛] 候选 {len(cand)} 条")

    # ---- 3. 三问判定（同 v8：≥2 问 且 Q3 强制）+ 极性反转排除 ----
    passed, n_invert = [], 0
    for s in cand:
        emotion = s.get("metadata", {}).get("emotion", "")
        q1, q2, q3 = three_questions(s["prompt"], s["response"], emotion)
        if polarity_inversion(s["prompt"], s["response"]):
            n_invert += 1
            continue
        if q1 + q2 + q3 >= 2 and q3:
            passed.append({"sample": s, "q": (q1, q2, q3)})
    print(f"[三问判定] 通过 ≥2 问 且 Q3 强制：{len(passed)} 条（极性反转排除 {n_invert}）")

    # ---- 4. 模板剔除（norm_core ≥3，同 v8）----
    cores = Counter(norm_core(p["sample"]["response"]) for p in passed)
    before_tpl = len(passed)
    passed = [p for p in passed if cores[norm_core(p["sample"]["response"])] < REPEAT_TEMPLATE_MIN]
    print(f"[模板剔除] ≥{REPEAT_TEMPLATE_MIN} 次重复剔除 {before_tpl - len(passed)} 条（剩 {len(passed)}）")

    # ---- 5. ED 数据治理抽样（#REAL-162 裁定②：sorry 占比 ≤15%）----
    sorry_pool = [p for p in passed if sorry_family(p["sample"]["response"])]
    nonsorry_pool = [p for p in passed if not sorry_family(p["sample"]["response"])]
    # 5a. 两池各自按核心句去重（"sorry to hear" / "I am sorry" 同句式仅保留 1 条）
    rng = random.Random(SEED)
    rng.shuffle(sorry_pool)
    rng.shuffle(nonsorry_pool)
    sorry_dedup = dedup_by_core(sorry_pool)
    nonsorry_dedup = dedup_by_core(nonsorry_pool)
    print(f"[治理去重] sorry 池 {len(sorry_pool)}→{len(sorry_dedup)} | "
          f"非 sorry 池 {len(nonsorry_pool)}→{len(nonsorry_dedup)}")
    # 5b. 容量核算：sorry 上限 90；不足则由非 sorry 补足至 TARGET_N
    take_sorry = min(SORRY_CAP, len(sorry_dedup))
    need_nonsorry = TARGET_N - take_sorry
    if len(nonsorry_dedup) < need_nonsorry:
        # 非 sorry 不足：回补 sorry 缺口（报告降级，理论不发生）
        print(f"[警告] 非 sorry 池不足 {need_nonsorry}，实际 {len(nonsorry_dedup)}，规模将 < {TARGET_N}")
        need_nonsorry = len(nonsorry_dedup)
        take_sorry = TARGET_N - need_nonsorry if TARGET_N - need_nonsorry <= len(sorry_dedup) else len(sorry_dedup)
    keep = nonsorry_dedup[:need_nonsorry] + sorry_dedup[:take_sorry]
    rng.shuffle(keep)  # 混合打乱后取前 TARGET_N
    keep = keep[:TARGET_N]
    print(f"[治理抽样] 非 sorry {need_nonsorry} + sorry {take_sorry} = {len(keep)} 条 "
          f"（sorry 占比 {take_sorry}/{len(keep)} = {100.0 * take_sorry / len(keep):.1f}% ≤ {SORRY_CAP_PP}%）")

    # ---- 6. 角色轮询分配（同 v8）+ source 规范化（#REAL-162 裁定②-3）----
    rng2 = random.Random(SEED)
    rng2.shuffle(roles)
    out = []
    for i, p in enumerate(keep):
        role = roles[i % len(roles)]
        s = p["sample"]
        emotion = s.get("metadata", {}).get("emotion", "")
        prompt_text = (PERSONA_TEMPLATE.format(role_name=role["role_name"], persona=role["persona"])
                       + f"{USER_PREFIX}{s['prompt']}\n{ASSISTANT_PREFIX}")
        out.append({
            "id": f"gold_v8_1_{i:06d}",
            "prompt": s["prompt"],
            "prompt_text": prompt_text,
            "response": s["response"],
            "role_name": role["role_name"],
            "persona": role["persona"],
            "source": "ED",   # #REAL-162 裁定②-3：按语料出处标注
            "emotion": emotion,
            "metadata": {     # #PC-001 承诺：透传 ED 原始 id 溯源链
                "source_corpus": "EmpatheticDialogues",
                "ed_id": s.get("id", ""),
                "governance": "v8.1",
            },
        })

    # ---- 7. 质检（治理版验收项）----
    print("\n===== 质检 =====")
    n = len(out)
    print(f"[规模] {n} 条（目标 {TARGET_N}）")
    role_cnt = Counter(o["role_name"] for o in out)
    print(f"[角色覆盖] {len(role_cnt)}/{len(roles)} 个角色 | 每角色 {sorted(set(role_cnt.values()))}（≤{MAX_PER_ROLE}）")
    print(f"[去重] prompt 重复 {n - len(set(o['prompt'] for o in out))} | response 重复 {n - len(set(o['response'] for o in out))}（须 0）")
    fin_cores = Counter(norm_core(o["response"]) for o in out)
    dup2 = {c: cnt for c, cnt in fin_cores.items() if cnt >= 2}
    print(f"[模板检查] 归一化完全重复句 ≥2 次：{len(dup2)} 个（须 0）")
    n_sorry = sum(1 for o in out if sorry_family(o["response"]))
    n_isorry = sum(1 for o in out if " i am sorry " in " " + o["response"].lower() + " ")
    n_soth = sum(1 for o in out if "sorry to hear" in o["response"].lower())
    print(f"[sorry 家族] {n_sorry}/{n} = {100.0 * n_sorry / n:.1f}%（门槛 ≤{SORRY_CAP_PP}%）| "
          f"I am sorry 开头 {n_isorry} | sorry to hear {n_soth}")
    q_final = Counter()
    for o in out:
        q1, q2, q3 = three_questions(o["prompt"], o["response"], o["emotion"])
        q_final["Q1"] += q1
        q_final["Q2"] += q2
        q_final["Q3"] += q3
    print(f"[三问复算] {dict(q_final)}（Q3 强制应 = {n}）")
    n_polar = sum(1 for o in out if polarity_inversion(o["prompt"], o["response"]))
    print(f"[极性反转复查] 残留 {n_polar}（须 0）")
    n_care = sum(1 for o in out if any(k in o["response"].lower() for k in CARE))
    print(f"[DPO 预检打底] chosen 侧 CARE 密度：{n_care}/{n} = {n_care / n:.1%}（修订版基准 41%）")
    src_cnt = Counter(o["source"] for o in out)
    print(f"[source 字段] {dict(src_cnt)}（须 100% ED）")
    ed_id_missing = sum(1 for o in out if not o["metadata"].get("ed_id"))
    print(f"[ED id 透传] 缺失 {ed_id_missing}（须 0）")
    emo_coarse = Counter(EMOTION_COARSE_MAP.get(o["emotion"], "others") for o in out)
    print(f"[emotion 粗类分布] {dict(emo_coarse)}")

    # ---- 8. 保存 ----
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"schema_version": "1.1", "dataset_type": "empathy",
                   "governance": "v8.1_ED_data_governance",
                   "samples": out}, f, ensure_ascii=False, indent=1)
    print(f"\n已保存 {OUT_PATH}（{n} 条）")

    # ---- 9. 抽查 20 条（seed=42，供人工三问复判）----
    print("\n===== 抽查 20 条（seed=42）=====")
    for idx in random.Random(SEED).sample(range(n), min(20, n)):
        o = out[idx]
        q1, q2, q3 = three_questions(o["prompt"], o["response"], o["emotion"])
        print(f"[{idx}] id={o['id']} ed={o['metadata']['ed_id']} emotion={o['emotion']} Q={int(q1)}{int(q2)}{int(q3)}")
        print(f"    P: {o['prompt'][:70]}")
        print(f"    R: {o['response'][:100]}")


if __name__ == "__main__":
    main()
