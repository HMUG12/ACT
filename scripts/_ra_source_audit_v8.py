# -*- coding: utf-8 -*-
"""RA 独立核查：v8 黄金集数据源构成（响应 #REAL-161 裁定② / #COD-007 ①）

独立实现（不复用 PC _pc_source_check.py / PB 脚本），仅直接读数据文件：
  1. source 字段分布（ED / PIPPA / 其他 / 未知）
  2. source 存疑 → 抽样 50 条（seed=20260823_RA，独立）比对 prompt/response
     与 ED 语料（empathy_train.json）和 PIPPA 语料库的文本重叠/相似度
  3. 模板形态量化：全量 600 条 sorry 家族 / "I am not" 家族 / 完全重复句占比
输出《v8 黄金集数据源核查报告》reports/cp5_gold_v8_source_audit_ra.md
原始输出落 reports/_ra_gold_v8_source_audit_raw.txt

用法:
  python scripts/_ra_source_audit_v8.py
"""
import json
import os
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROLE = r"F:\memora_data\processed\role"
GOLD = os.path.join(ROLE, "empathy_gold_mix_v8.json")
ED = r"F:\memora_data\processed\empathy\empathy_train.json"
PIPPA = r"F:\memora_data\raw\role\pippa\pippa_deduped.jsonl"

RAW_OUT = r"E:\新创意构思\ACT\reports\_ra_gold_v8_source_audit_raw.txt"
REPORT_OUT = r"E:\新创意构思\ACT\reports\cp5_gold_v8_source_audit_ra.md"

SEED = 2026082301  # RA 独立抽样 seed（COD-007 要求 RA/RB 各自独立）
SAMPLE_N = 50
SIM_POOL = 500      # 相似度比对池大小（ED/PIPPA 各 500，确定性可复现）
MAX_TURNS = 300_000  # PIPPA 全量 turn 收集上限（防内存溢出）


def norm(t: str) -> str:
    """归一化：小写 + 空白折叠 + 去标点。"""
    t = (t or "").lower()
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sorry_family(t: str) -> bool:
    tl = " " + (t or "").lower() + " "
    return "sorry" in tl


def i_am_sorry_family(t: str) -> bool:
    tl = " " + (t or "").lower() + " "
    return any(f in tl for f in ["i am sorry", "i'm sorry", "im sorry", "i m sorry"])


def sorry_to_hear(t: str) -> bool:
    return "sorry to hear" in (t or "").lower()


def i_am_not_family(t: str) -> bool:
    tl = " " + (t or "").lower() + " "
    return any(f in tl for f in ["i am not", "i'm not", "im not", "i m not", "not a bad"])


def main():
    log = []
    def p(*a):
        line = " ".join(str(x) for x in a)
        print(line)
        log.append(line)

    p("=" * 72)
    p("RA 独立核查：v8 黄金集数据源构成（#REAL-161 / #COD-007 ①）")
    p("seed =", SEED, "| 抽样 =", SAMPLE_N, "| 比对池 =", SIM_POOL)
    p("=" * 72)

    # ---- 1. source 字段分布 ----
    gold = json.load(open(GOLD, encoding="utf-8"))["samples"]
    p("\n[1] source 字段分布（全量 %d 条）" % len(gold))
    src_cnt = Counter((o.get("source") or "").strip() for o in gold)
    for k, v in src_cnt.most_common():
        p("   source = %-30r %d 条 (%.1f%%)" % (k, v, 100.0 * v / len(gold)))
    # 按 PD 口径归类（ED/PIPPA/其他/未知）
    def classify(s):
        s = (s or "").lower()
        if "empathetic" in s or s == "ed" or "empathy_train" in s:
            return "ED"
        if "pippa" in s:
            return "PIPPA"
        if s in ("", "未知", "unknown", "none", "null"):
            return "未知"
        return "其他"
    cls_cnt = Counter(classify(o.get("source") or "") for o in gold)
    p("   PD 口径归类：%s" % dict(cls_cnt))

    # ---- 2. ED / PIPPA 语料集合 ----
    ed = json.load(open(ED, encoding="utf-8"))["samples"]
    ed_prompt = {norm(s["prompt"]) for s in ed}
    ed_resp = {norm(s["response"]) for s in ed}
    p("\n[2] 语料规模：ED %d 条（prompt 唯一 %d / response 唯一 %d）"
      % (len(ed), len(ed_prompt), len(ed_resp)))

    pippa_turns = set()
    pippa_pool = []
    with open(PIPPA, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            conv = d.get("conversation") or []
            for turn in conv:
                msg = norm(turn.get("message") if isinstance(turn, dict) else str(turn))
                if len(msg) >= 3:
                    pippa_turns.add(msg)
                    if len(pippa_pool) < MAX_TURNS:
                        pippa_pool.append(msg)
    p("   PIPPA turn 数：%d（去重唯一 %d）" % (len(pippa_pool), len(pippa_turns)))
    # 相似度比对池（确定性抽样）
    rng = random.Random(SEED)
    ed_pool_p = rng.sample(sorted(ed_prompt), min(SIM_POOL, len(ed_prompt)))
    ed_pool_r = rng.sample(sorted(ed_resp), min(SIM_POOL, len(ed_resp)))
    pp_pool = rng.sample(sorted(pippa_turns), min(SIM_POOL, len(pippa_turns)))

    # ---- 3. 抽样 50 条比对（独立 seed）----
    rng2 = random.Random(SEED)
    idx = rng2.sample(range(len(gold)), SAMPLE_N)
    p("\n[3] 抽样 %d 条（seed=%d）与 ED / PIPPA 精确重叠："
      % (SAMPLE_N, SEED))
    hit_ed_p = hit_ed_r = hit_pp_p = hit_pp_r = 0
    sim_ed_p = sim_ed_r = sim_pp_p = sim_pr = 0.0
    for i in idx:
        o = gold[i]
        np_ = norm(o["prompt"])
        nr = norm(o["response"])
        e_p = np_ in ed_prompt
        e_r = nr in ed_resp
        p_p = np_ in pippa_turns
        p_r = nr in pippa_turns
        hit_ed_p += e_p
        hit_ed_r += e_r
        hit_pp_p += p_p
        hit_pp_r += p_r
        # 模糊相似度（SequenceMatcher，最大比值）
        s_ep = max(SequenceMatcher(None, np_, x).ratio() for x in ed_pool_p)
        s_er = max(SequenceMatcher(None, nr, x).ratio() for x in ed_pool_r)
        s_pp = max(SequenceMatcher(None, np_, x).ratio() for x in pp_pool)
        s_pr = max(SequenceMatcher(None, nr, x).ratio() for x in pp_pool)
        sim_ed_p += s_ep
        sim_ed_r += s_er
        sim_pp_p += s_pp
        sim_pr += s_pr
        p("   %s ED_p=%d ED_r=%d PP_p=%d PP_r=%d | sim ED_p=%.3f ED_r=%.3f PP_p=%.3f PP_r=%.3f"
          % (o["id"], e_p, e_r, p_p, p_r, s_ep, s_er, s_pp, s_pr))
    n = SAMPLE_N
    p("\n   【精确重叠汇总】prompt∈ED %d/%d | response∈ED %d/%d | "
      "prompt∈PIPPA %d/%d | response∈PIPPA %d/%d"
      % (hit_ed_p, n, hit_ed_r, n, hit_pp_p, n, hit_pp_r, n))
    p("   【平均相似度】prompt vs ED %.3f | response vs ED %.3f | "
      "prompt vs PIPPA %.3f | response vs PIPPA %.3f"
      % (sim_ed_p / n, sim_ed_r / n, sim_pp_p / n, sim_pr / n))

    # ---- 4. 模板形态量化（全量 600）----
    p("\n[4] 模板形态量化（全量 %d 条）" % len(gold))
    n_sorry = sum(1 for o in gold if sorry_family(o["response"]))
    n_isorry = sum(1 for o in gold if i_am_sorry_family(o["response"]))
    n_soth = sum(1 for o in gold if sorry_to_hear(o["response"]))
    n_inot = sum(1 for o in gold if i_am_not_family(o["response"]))
    p("   sorry 家族: %d/%d = %.1f%%" % (n_sorry, len(gold), 100.0 * n_sorry / len(gold)))
    p("   i am sorry 家族: %d (%.1f%%) | 其中 sorry to hear: %d" %
      (n_isorry, 100.0 * n_isorry / len(gold), n_soth))
    p("   I am not 家族: %d/%d = %.1f%%" % (n_inot, len(gold), 100.0 * n_inot / len(gold)))
    cores = Counter(norm(o["response"]) for o in gold)
    dup2 = {c: k for c, k in cores.items() if k >= 2}
    dup3 = {c: k for c, k in cores.items() if k >= 3}
    p("   完全重复核心句（归一化后）：重复>=2 组 %d 组覆盖 %d 条 | 重复>=3 组 %d 组覆盖 %d 条"
      % (len(dup2), sum(dup2.values()), len(dup3), sum(dup3.values())))
    for c, k in sorted(dup3.items(), key=lambda x: -x[1])[:8]:
        p("      x%d: %s" % (k, c[:80]))

    # ---- 5. 结论 ----
    p("\n[5] 判定（RA 视角）：")
    if hit_ed_p == n and hit_ed_r == n and hit_pp_p == 0 and hit_pp_r == 0:
        verdict = ("抽样 50 条 prompt/response 与 ED 语料 100% 精确重叠，与 PIPPA "
                   "0 重叠 → v8 黄金集数据源以 ED 为主（PB「PIPPA 为主」断言不成立）；"
                   "但 source 字段自标 'empathy_gold_mix_v8' 未按 ED/PIPPA/其他/未知 标注，"
                   "字段口径不达标（PC 书面说明义务）。")
    else:
        verdict = ("抽样精确重叠证据未呈一边倒，需结合相似度与全量比对进一步判定；"
                   "详见数据。")
    p("   结论：%s" % verdict)

    Path(RAW_OUT).write_text("\n".join(log), encoding="utf-8")
    print("\n[RA] 原始输出已落盘:", RAW_OUT)
    return dict(hit_ed_p=hit_ed_p, hit_ed_r=hit_ed_r, hit_pp_p=hit_pp_p,
                hit_pp_r=hit_pp_r, n=n, verdict=verdict)


if __name__ == "__main__":
    main()
