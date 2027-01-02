"""把 eval_bank.py 的原始生成结果按题库断言 + 验证器评成逐题标注（usable）。

输入：
  --eval  云端 eval_bank.py 产出的 JSON（含 results: [{id, subtask, prompt, output, truncated?}]）
  --bank  scripts/train_d1/question_bank_v1.jsonl（48 题，含 assertions）
输出：
  --out   逐题标注 JSON，可直接喂给 eval_stats.py（含 id/subtask/usable 字段）

判定口径：
  A_svg_illustration / A_svg_animation / A_webui_page：
      usable = 未截断 ∧ 静态断言全过 ∧ verify_artifact().verdict.usable_for_training
  D_plan / E_spec：
      usable = 未截断 ∧ 静态断言全过（无渲染 Gate，仅静态 JSON/键名校验）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts" / "verify"))
sys.path.insert(0, str(_ROOT / "scripts"))

RENDER_SUBTASKS = {"A_svg_illustration", "A_svg_animation", "A_webui_page"}

# SMIL 墙钟动画（时间驱动、不可确定性复现）；命中即记 nondeterministic_smil
SMIL_RE = re.compile(r"<(?:animate|animateTransform|animateMotion|set)\b")


def load_bank(path):
    bank = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        bank[r["id"]] = r
    return bank


SPECIAL_TAIL = re.compile(r"(?:<\|[^|<>\s]{1,40}\|>)+\s*$")


def clean_output(text):
    """去掉结尾残留的特殊 token（如 adapter 生成的 <|end_of_box|>）。

    2027-01-01 实测：adapter 输出在闭合围栏后多打一个 <|end_of_box|>，decode(skip_special_tokens=True)
    没把它去掉，导致 eval_bank 的结尾启发式把完整 JSON 误判成截断（D/E 6/6 全是假截断）。
    这里在评分时统一清理，两个模型同一口径，不偏向任何一方。
    """
    s = (text or "").strip()
    return SPECIAL_TAIL.sub("", s).strip()


def extract_code(text):
    text = (text or "").strip()
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    if text.startswith("```"):
        return "\n".join(text.split("\n")[1:]).strip()
    return text


def json_body(text):
    """从带围栏/不带围栏的输出里取 JSON 主体。"""
    s = (text or "").strip()
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", s, re.S)
    if m:
        return m.group(1).strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def is_truncated(text, flag, subtask=None):
    """按（已清尾的）输出文本重算截断；flag 只作留档参考。

    - 渲染类（A_*）：未闭合（既不 </svg> 也不 </html>，且不是闭合围栏）即截断；
    - 非渲染类（D_plan/E_spec）：必须是可解析的 JSON 对象，否则按截断计。
    """
    s = (text or "").strip()
    if not s:
        return True
    if subtask in RENDER_SUBTASKS:
        if s.endswith("</svg>") or s.endswith("</html>"):
            return False
        if s.endswith("```"):
            return s.count("```") < 2
        return True
    try:
        obj = json.loads(json_body(s))
    except Exception:  # noqa: BLE001
        return True
    return not isinstance(obj, (dict, list))


def check_assertions(text, assertions):
    """返回 (ok, failed_labels)。assertions 来自题库：must_contain / must_match / must_not_contain。"""
    failed = []
    for a in assertions or []:
        t = a.get("type")
        if t == "must_contain":
            v = a.get("value", "")
            if v and v not in text:
                failed.append(f"must_contain:{v}")
        elif t == "must_not_contain":
            v = a.get("value", "")
            if v and v in text:
                failed.append(f"must_not_contain:{v}")
        elif t == "must_match":
            rx = a.get("regex", "")
            try:
                if not re.search(rx, text, re.S | re.M):
                    failed.append(f"must_match:{rx}")
            except re.error:
                failed.append(f"bad_regex:{rx}")
    return (not failed), failed


def verify_render(subtask, code, raw_output, frames=6):
    import run_verify as rv

    ext = ".html" if subtask in ("A_svg_animation", "A_webui_page") else ".svg"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = (td / ("a" + ext)).resolve()
        if ext == ".html":
            low = code.lower()
            src.write_text(
                code if ("<html" in low or "<!doctype" in low)
                else "<!doctype html><html><body>" + code + "</body></html>",
                encoding="utf-8",
            )
        else:
            src.write_text(code, encoding="utf-8")
        rep = rv.verify_artifact(
            str(src),
            str((td / "v").resolve()),
            frames=frames,
            write_report=False,
            layout_horizontal_only=(subtask == "A_webui_page"),
            raw_output=raw_output,
        )
    v = rep.get("verdict") or {}
    return {
        "usable": bool(v.get("usable_for_training")),
        "status": v.get("status"),
        "failed_gates": v.get("failed_gates") or [],
        "aux_failed": v.get("aux_failed") or [],
        "error_type": rep.get("error_type"),
    }


def score_one(row, spec, frames=6):
    raw = row.get("output") or ""
    sub = row.get("subtask")
    text = clean_output(raw)
    code = extract_code(text)
    trunc = is_truncated(text, row.get("truncated"), subtask=sub)
    a_ok, a_failed = check_assertions(text, spec.get("assertions"))
    out = {
        "id": row["id"],
        "subtask": sub,
        "truncated": trunc,
        "eval_truncated_flag": row.get("truncated"),
        "assertions_ok": a_ok,
        "assertions_failed": a_failed,
        "char_len": len(text),
    }
    if sub in RENDER_SUBTASKS:
        vr = verify_render(sub, code, text, frames=frames)
        # 2027-01-02 CP9-P0：SMIL 墙钟动画（<animate…>/<set>）是时间驱动的非确定性动画，
        # 违反项目「动画由 t 参数驱动、不用墙钟」硬约束；frame_determinism 只能概率性抓到
        # （q05 重跑 3 次 pass/fail/pass），这里改成确定性判据直接记不过。
        smil = bool(SMIL_RE.search(code))
        failed_gates = list(vr["failed_gates"] or [])
        if smil and "nondeterministic_smil" not in failed_gates:
            failed_gates.append("nondeterministic_smil")
        verify_usable = bool(vr["usable"] and not smil)
        out.update(
            verify_usable=verify_usable,
            verify_status=vr["status"] if not smil else "fail",
            verify_smil_wallclock=smil,
            failed_gates=failed_gates,
            aux_failed=vr["aux_failed"],
            verify_error=vr["error_type"],
        )
        out["usable"] = bool((not trunc) and a_ok and verify_usable)
    else:
        out["verify_usable"] = None
        out["usable"] = bool((not trunc) and a_ok)
    return out


def main():
    ap = argparse.ArgumentParser(description="按题库断言+验证器评逐题 usable")
    ap.add_argument("--eval", dest="eval_path", required=True)
    ap.add_argument("--bank", default=str(_ROOT / "scripts" / "train_d1" / "question_bank_v1.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=6)
    a = ap.parse_args()

    bank = load_bank(a.bank)
    data = json.loads(Path(a.eval_path).read_text(encoding="utf-8"))
    rows = data.get("results") if isinstance(data, dict) else data
    rated = []
    for i, row in enumerate(rows, 1):
        qid = row.get("id")
        if qid not in bank:
            print(f"SKIP unknown id {qid}", flush=True)
            continue
        r = score_one({**row, "subtask": row.get("subtask") or bank[qid]["subtask"]},
                      bank[qid], frames=a.frames)
        rated.append(r)
        print(
            f"[{i}/{len(rows)}] {'PASS' if r['usable'] else 'FAIL'} {r['id']} {r['subtask']:20s} "
            f"trunc={r['truncated']} assert_ok={r['assertions_ok']} "
            f"verify={r.get('verify_usable')} gates={r.get('failed_gates')} aux={r.get('aux_failed')}",
            flush=True,
        )

    n_ok = sum(r["usable"] for r in rated)
    per = {}
    for r in rated:
        s = per.setdefault(r["subtask"], [0, 0])
        s[0] += int(r["usable"])
        s[1] += 1
    payload = {
        "source_eval": a.eval_path,
        "n": len(rated),
        "usable": n_ok,
        "per_subtask": {k: {"usable": v[0], "n": v[1]} for k, v in sorted(per.items())},
        "results": rated,
    }
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TOTAL {n_ok}/{len(rated)} usable -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
