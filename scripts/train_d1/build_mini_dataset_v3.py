"""把 CP6 纯文本补齐（D/E/G/F_explain，Qwen 官方 API 生成）并入 v3 训练集，并输出配比台账。

规则（独立复检，不盲信 verify.ok）：
  1. 基座 = mini_sft_v2_all.jsonl（2483 条，原样保留）
  2. cp6 每个 subtask 按冻结口径重新校验：
       D_plan        : JSON 可解析，shots/layout/timeline/tricks 四键齐全且非空 list，shots≥2、timeline≥2
       E_spec        : JSON 可解析，七键齐全，constraints/questions_to_confirm 为 list，answer 不含禁词
       G_brief_done  : 0<len≤25 字、无换行、无引号包裹、无代码围栏；answer 文本去重
       G_brief_followup: 0<len≤40 字，同上
       F_code_explain: JSON 可解析，purpose/steps/outputs/gotchas 四键齐全，steps 非空，purpose≥6 字且非占位
  3. 全局按 (user, assistant) 去重；与 v2 碰撞的丢弃并计数
  4. 输出 mini_sft_v3.jsonl（文本）/ mini_sft_v3_all.jsonl（含多模态行），打印台账
用法：
  python scripts/train_d1/build_mini_dataset_v3.py
  python scripts/train_d1/build_mini_dataset_v3.py --cp6 data/memore-d1/distill/cp6 --out-dir data/memore-d1/train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mix_ledger  # noqa: E402

V2_ALL = ROOT / "data/memore-d1/train/mini_sft_v2_all.jsonl"
CP6 = ROOT / "data/memore-d1/distill/cp6"

E_KEYS = ("subject", "style", "format", "size", "constraints", "deliverable", "questions_to_confirm")
E_BAD = ("requestAnimationFrame", "setInterval", "setTimeout", "Date.now", "Math.random", "performance.now")
PLACE = re.compile(r"^(这段|以下|该)?代码(的)?(作用|功能)|^示例|^待补充")


def key(m):
    u, a = m[0]["content"], m[1]["content"]
    ut = u if isinstance(u, str) else json.dumps(u, ensure_ascii=False)
    return hashlib.sha1((ut + "\n" + a).encode("utf-8")).hexdigest()


def json_obj(text):
    try:
        o = json.loads(text)
        return o if isinstance(o, dict) else None
    except Exception:  # noqa: BLE001
        return None


def check_cp6(r):
    """返回 (ok, reason)。"""
    st = r.get("subtask")
    ans = (r.get("messages") or [{}] * 2)[1].get("content", "")
    if not isinstance(ans, str) or not ans.strip():
        return False, "empty"
    if "```" in ans:
        return False, "fenced"
    if st == "D_plan":
        o = json_obj(ans)
        if not o:
            return False, "json"
        for k in ("shots", "layout", "timeline", "tricks"):
            if not (isinstance(o.get(k), list) and len(o[k]) >= 1):
                return False, f"D_key_{k}"
        if len(o["shots"]) < 2 or len(o["timeline"]) < 2:
            return False, "D_too_few"
        return True, ""
    if st == "E_spec":
        o = json_obj(ans)
        if not o:
            return False, "json"
        if not all(k in o for k in E_KEYS):
            return False, "E_keys"
        if not isinstance(o.get("constraints"), list) or not isinstance(o.get("questions_to_confirm"), list):
            return False, "E_list"
        if any(b in ans for b in E_BAD):
            return False, "E_badword"
        return True, ""
    if st in ("G_brief_done", "G_brief_followup"):
        lim = 25 if st == "G_brief_done" else 40
        t = ans.strip()
        if "\n" in t or not (0 < len(t) <= lim):
            return False, "G_len"
        if t[0] in "\"'“”‘’" or t[-1] in "\"'“”‘’":
            return False, "G_quoted"
        return True, ""
    if st == "F_code_explain":
        o = json_obj(ans)
        if not o:
            return False, "json"
        if not all(k in o for k in ("purpose", "steps", "outputs", "gotchas")):
            return False, "F_keys"
        if not (isinstance(o.get("steps"), list) and o["steps"]):
            return False, "F_steps"
        if len(str(o.get("purpose", "")).strip()) < 6 or PLACE.search(str(o.get("purpose", "")).strip()):
            return False, "F_purpose"
        return True, ""
    return False, "subtask"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(V2_ALL))
    ap.add_argument("--cp6", default=str(CP6))
    ap.add_argument("--out-dir", default=str(ROOT / "data/memore-d1/train"))
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()

    base = [json.loads(l) for l in Path(a.base).read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, dropped = set(), Counter()
    for r in base:
        seen.add(key(r["messages"]))
    text_rows = [r for r in base if not r.get("multimodal")]
    mm_rows = [r for r in base if r.get("multimodal")]
    dropped["cap6:dedup_against_base"] = 0

    added = Counter()
    g_seen = set()
    for f in sorted(Path(a.cp6).glob("cp6_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            st = r.get("subtask")
            ok, why = check_cp6(r)
            if not ok:
                dropped[f"{st}:{why}"] += 1
                continue
            if st in ("G_brief_done", "G_brief_followup"):
                ans = r["messages"][1]["content"].strip()
                if ans in g_seen:
                    dropped[f"{st}:dup_answer"] += 1
                    continue
                g_seen.add(ans)
            k = key(r["messages"])
            if k in seen:
                dropped["cap6:dedup_against_base"] += 1
                continue
            seen.add(k)
            text_rows.append({
                "messages": r["messages"], "subtask": st,
                "meta": {"source": "cp6", **(r.get("meta") or {})},
            })
            added[st] += 1

    print("cp6 added:", dict(added), "| dropped:", dict(dropped))

    all_rows = text_rows + mm_rows
    L = mix_ledger.ledger(all_rows)
    print()
    print(mix_ledger.render_md(L, "v3 配比台账（并入 CP6 后）"))
    print()
    print("加法前(v2) → 加法后(v3) 对照：")
    L2 = mix_ledger.ledger(base)
    for r2, r3 in zip(L2["rows"], L["rows"]):
        print(f"  {r2['class']}: {r2['count']} → {r3['count']}  (核心占比 {r3['share_core']*100 if r3['share_core'] is not None else 0:.2f}%) 缺口 {r2['gap_floor']} → {r3['gap_floor']}")

    if not a.no_write:
        od = Path(a.out_dir)
        (od / "mini_sft_v3.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in text_rows) + "\n", encoding="utf-8")
        (od / "mini_sft_v3_all.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
        print(f"\nwritten: mini_sft_v3.jsonl ({len(text_rows)}) / mini_sft_v3_all.jsonl ({len(all_rows)})")
    return L


if __name__ == "__main__":
    main()
