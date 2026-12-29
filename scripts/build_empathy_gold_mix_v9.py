# -*- coding: utf-8 -*-
"""PC 任务：v9 黄金集（Q3 词族治理 + ED 扩量，响应 PD #REAL-171 裁定② / #COD-018 Phase1③）

在 v8.1 治理版基础上新增：
  1. Q3 词族治理（RA #RA-022 规则化方案，PD #REAL-171 裁定②）：
     ① positive 词多词轮换分配（glad/happy/great/wonderful/amazing 均摊至不同
        样本，防单词抬升——v8.1 glad 12.3% 系 Q3 词族抬升的「打地鼠」根因）
     ② 限单条 response 含 positive 词数 ≤2
     ③ "glad to hear"/"I'm glad you" 句级开头模板计数去重
  2. ED 扩量：在治理口径（sorry≤15% + 三问≥2 且 Q3 + 极性排除 + 模板剔除 + 核心
     句去重）上限内扩量至 ~900-1000 条（#PC-004 核算上限 1058，实际以脚本为准）
source 规范化同 v8.1：source="ED" + metadata 透传 ED 原始 id（#PC-001 承诺）。

输出：F:\memora_data\processed\role\empathy_gold_mix_v9.json（新命名，v8.1 保留审计链）
用法:
  python scripts/build_empathy_gold_mix_v9.py
"""
import json
import math
import os
import random
import re
from collections import Counter

from build_empathy_gold_mix_v8 import (
    EMPATHY_TRAIN, ROLE_CORE_V3, PERSONA_TEMPLATE, USER_PREFIX, ASSISTANT_PREFIX,
    MIN_RESP_WORDS, REPEAT_TEMPLATE_MIN, FRAGMENT_STAR_MIN, MAX_PER_ROLE,
    CARE, NEGATIVE_KEYWORDS, COARSE_EMOTION_WORDS,
    EMOTION_COARSE_MAP, norm_core, three_questions, polarity_inversion,
)

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
ROLE_DIR = os.path.join(MEMORA_DATA, "processed", "role")
OUT_PATH = os.path.join(ROLE_DIR, "empathy_gold_mix_v9.json")

SORRY_CAP_PP = 15            # sorry 家族占比上限（延续 v8.1：≤15%）
TARGET_N = 1000              # 扩量目标（PD 裁定②：~900-1000）
SEED = 42                    # 沿用可复现约定

# ---- Q3 词族治理常量（RA #RA-022 规则化方案落地）----
POSITIVE_FAMS = ["glad", "happy", "great", "wonderful", "amazing"]  # 轮换均摊的 5 词
POSITIVE_CAP_PP = 10.0       # ① 每 positive 词族 ≤10%（防单词抬升；v8.1 glad 曾 12.3%）
POSITIVE_MAX_PER_RESP = 2    # ② 单条 response positive 词数 ≤2
PREFIX_TEMPLATES = ["glad to hear", "i'm glad you", "i am glad you"]  # ③ 句级开头模板
PREFIX_CAP_PP = 3.0          # ③ 句级开头模板样本占比 ≤3%


def positive_hit(t: str) -> list:
    """返回 response 命中的 positive 词族列表（去重）。"""
    tl = " " + (t or "").lower() + " "
    return [w for w in POSITIVE_FAMS if w in tl]


def prefix_template_hit(t: str) -> str:
    tl = " " + (t or "").lower() + " "
    for p in PREFIX_TEMPLATES:
        if p in tl:
            return p
    return ""


def main():
    print("=" * 64)
    print("PC v9 黄金集：Q3 词族治理 + ED 扩量（PD #REAL-171 裁定②）")
    print("=" * 64)

    # ---- 1. 加载数据 ----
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

    # ---- 2. 规则预筛（同 v8/v8.1）----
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

    # ---- 3. 三问判定 + 极性反转排除 ----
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

    # ---- 5. Q3 词族治理（#REAL-171 裁定②：①轮换 ②限词数 ③句级开头去重）----
    # 5a. ②限单条 response positive 词数 ≤2（先过滤，缩小候选池）
    before_pp = len(passed)
    passed = [p for p in passed
              if len(positive_hit(p["sample"]["response"])) <= POSITIVE_MAX_PER_RESP]
    print(f"[词族治理②] 限 positive 词数 ≤{POSITIVE_MAX_PER_RESP}："
          f"剔除 {before_pp - len(passed)} 条（剩 {len(passed)}）")

    # 5b. ③句级开头模板计数去重（"glad to hear"/"I'm glad you" 同核心句仅保留 1 条）
    pf_cores = Counter()
    for p in passed:
        if prefix_template_hit(p["sample"]["response"]):
            pf_cores[norm_core(p["sample"]["response"])] += 1
    before_pf = len(passed)
    seen_pf, passed2 = set(), []
    for p in passed:
        pt = prefix_template_hit(p["sample"]["response"])
        if pt:
            c = norm_core(p["sample"]["response"])
            if c in seen_pf:
                continue
            seen_pf.add(c)
        passed2.append(p)
    passed = passed2
    print(f"[词族治理③] 句级开头模板（{PREFIX_TEMPLATES}）核心句去重："
          f"剔除 {before_pf - len(passed)} 条（剩 {len(passed)}）")

    # ---- 6. sorry/非 sorry 分池 + 核心句去重 + 配额抽样（≤15% + 扩量）----
    def sorry_family(t: str) -> bool:
        return "sorry" in (t or "").lower()

    def dedup_by_core(pool):
        seen, out = set(), []
        for p in pool:
            c = norm_core(p["sample"]["response"])
            if c in seen:
                continue
            seen.add(c)
            out.append(p)
        return out

    sorry_pool = [p for p in passed if sorry_family(p["sample"]["response"])]
    nonsorry_pool = [p for p in passed if not sorry_family(p["sample"]["response"])]
    rng = random.Random(SEED)
    rng.shuffle(sorry_pool)
    rng.shuffle(nonsorry_pool)
    sorry_dedup = dedup_by_core(sorry_pool)
    nonsorry_dedup = dedup_by_core(nonsorry_pool)
    print(f"[治理去重] sorry 池 {len(sorry_pool)}→{len(sorry_dedup)} | "
          f"非 sorry 池 {len(nonsorry_pool)}→{len(nonsorry_dedup)}")

    # ---- 5c. 全约束采样（含词配额：以「含某词的样本数」计，防单词抬升；全池含 sorry）----
    def sorry_family(t: str) -> bool:
        return "sorry" in (t or "").lower()

    rng = random.Random(SEED)
    passed_rnd = list(passed)
    rng.shuffle(passed_rnd)

    def sample(T_est):
        """按估算 T 算配额，遍历采样，返回 (keep, 各族含词数)。"""
        per_fam_cap = max(1, math.ceil(T_est * POSITIVE_CAP_PP / 100.0))
        sorry_cap = int(T_est * SORRY_CAP_PP / 100.0)
        prefix_cap = math.ceil(T_est * PREFIX_CAP_PP / 100.0)
        keep, fam_cnt, sorry_cnt, prefix_cnt = [], Counter(), 0, 0
        for p in passed_rnd:
            if len(keep) >= T_est:
                break
            resp = p["sample"]["response"]
            fams = set(positive_hit(resp))
            # 含词配额检查（任一超限则跳过）
            if any(fam_cnt[w] >= per_fam_cap for w in fams):
                continue
            if sorry_family(resp) and sorry_cnt >= sorry_cap:
                continue
            if prefix_template_hit(resp) and prefix_cnt >= prefix_cap:
                continue
            keep.append(p)
            for w in fams:
                fam_cnt[w] += 1
            if sorry_family(resp):
                sorry_cnt += 1
            if prefix_template_hit(resp):
                prefix_cnt += 1
        return keep, fam_cnt, sorry_cnt, prefix_cnt

    # 迭代收敛：T_est 从 TARGET_N 起，采样后取实际规模重估，最终按收敛 T 再采一次
    T = TARGET_N
    for _ in range(40):
        keep, fam_cnt, sorry_cnt, prefix_cnt = sample(T)
        if len(keep) < T:
            T = len(keep)
        else:
            break
    # 按最终 T 重采，保证配额与规模自洽
    keep, fam_cnt, sorry_cnt, prefix_cnt = sample(T)
    per_fam_cap = max(1, math.ceil(T * POSITIVE_CAP_PP / 100.0))
    sorry_cap = int(T * SORRY_CAP_PP / 100.0)
    prefix_cap = math.ceil(T * PREFIX_CAP_PP / 100.0)
    rng.shuffle(keep)
    print(f"[容量核算] 词族 ≤{POSITIVE_CAP_PP}%（{per_fam_cap}/族·含词口径）| "
          f"sorry ≤{SORRY_CAP_PP}%（{sorry_cap}）| 句级模板 ≤{PREFIX_CAP_PP}%（{prefix_cap}）| "
          f"实际可达 T={len(keep)}（请求 {TARGET_N}）")
    print(f"[治理抽样] 合计 {len(keep)} 条（sorry {sorry_cnt} = "
          f"{100.0*sorry_cnt/max(1,len(keep)):.1f}% ≤{SORRY_CAP_PP}% | "
          f"句级模板 {prefix_cnt} = {100.0*prefix_cnt/max(1,len(keep)):.1f}% ≤{PREFIX_CAP_PP}%）")

    # ---- 7. 角色轮询分配 + source 规范化（同 v8.1）----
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
            "id": f"gold_v9_{i:06d}",
            "prompt": s["prompt"],
            "prompt_text": prompt_text,
            "response": s["response"],
            "role_name": role["role_name"],
            "persona": role["persona"],
            "source": "ED",
            "emotion": emotion,
            "metadata": {
                "source_corpus": "EmpatheticDialogues",
                "ed_id": s.get("id", ""),
                "governance": "v9_q3_gov_expand",
            },
        })

    # ---- 8. 质检 ----
    print("\n===== 质检 =====")
    n = len(out)
    print(f"[规模] {n} 条（目标 {TARGET_N}）")
    role_cnt = Counter(o["role_name"] for o in out)
    print(f"[角色覆盖] {len(role_cnt)}/{len(roles)} 个角色 | 每角色 {sorted(set(role_cnt.values()))}（≤{MAX_PER_ROLE}）")
    print(f"[去重] prompt 重复 {n - len(set(o['prompt'] for o in out))} | "
          f"response 重复 {n - len(set(o['response'] for o in out))}（须 0）")
    fin_cores = Counter(norm_core(o["response"]) for o in out)
    dup2 = {c: cnt for c, cnt in fin_cores.items() if cnt >= 2}
    print(f"[模板检查] 归一化完全重复句 ≥2 次：{len(dup2)} 个（须 0）")
    n_sorry = sum(1 for o in out if sorry_family(o["response"]))
    print(f"[sorry 家族] {n_sorry}/{n} = {100.0 * n_sorry / n:.1f}%（门槛 ≤{SORRY_CAP_PP}%）")
    # Q3 词族治理验收
    fam_cnt = Counter()
    n_pp_over = 0
    n_pf = 0
    for o in out:
        fams = positive_hit(o["response"])
        for w in set(fams):
            fam_cnt[w] += 1
        if len(fams) > POSITIVE_MAX_PER_RESP:
            n_pp_over += 1
        if prefix_template_hit(o["response"]):
            n_pf += 1
    print(f"[词族治理①验收] positive 词族计数（每族 ≤{POSITIVE_CAP_PP}%）："
          + " | ".join(f"{w}:{fam_cnt[w]}（{100.0*fam_cnt[w]/n:.1f}%）" for w in POSITIVE_FAMS))
    print(f"[词族治理②验收] positive 词数 >{POSITIVE_MAX_PER_RESP} 的样本：{n_pp_over}（须 0）")
    print(f"[词族治理③验收] 句级开头模板样本：{n_pf}（{100.0*n_pf/n:.1f}%，须 ≤{PREFIX_CAP_PP}%）")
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
    print(f"[CARE 密度打底] {n_care}/{n} = {n_care / n:.1%}（v8.1 基准 24.7%）")
    src_cnt = Counter(o["source"] for o in out)
    print(f"[source 字段] {dict(src_cnt)}（须 100% ED）")
    ed_id_missing = sum(1 for o in out if not o["metadata"].get("ed_id"))
    print(f"[ED id 透传] 缺失 {ed_id_missing}（须 0）")
    emo_coarse = Counter(EMOTION_COARSE_MAP.get(o["emotion"], "others") for o in out)
    print(f"[emotion 粗类分布] {dict(emo_coarse)}")

    # ---- 9. 保存 ----
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"schema_version": "1.1", "dataset_type": "empathy",
                   "governance": "v9_q3_gov_expand",
                   "samples": out}, f, ensure_ascii=False, indent=1)
    print(f"\n已保存 {OUT_PATH}（{n} 条）")

    # ---- 10. 抽查 20 条（seed=42，供人工三问复判）----
    print("\n===== 抽查 20 条（seed=42）=====")
    for idx in random.Random(SEED).sample(range(n), min(20, n)):
        o = out[idx]
        q1, q2, q3 = three_questions(o["prompt"], o["response"], o["emotion"])
        print(f"[{idx}] id={o['id']} ed={o['metadata']['ed_id']} emotion={o['emotion']} Q={int(q1)}{int(q2)}{int(q3)}")
        print(f"    P: {o['prompt'][:70]}")
        print(f"    R: {o['response'][:100]}")


if __name__ == "__main__":
    main()
