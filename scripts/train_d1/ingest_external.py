"""外部数据集接收入口：把用户找来的任何 JSONL 数据先「体检」再入库，不直接改训练集。

用途（P0 零成本工具，配合 reports/cp10_external_data_intake_spec_v1.md）：
  python scripts/train_d1/ingest_external.py \
      --in path/to/data.jsonl --name my-illus-ds --license Apache-2.0 \
      --subtask A_svg_illustration --out data/memore-d1/train/external/my-illus-ds

做的事：
  1. 解析每行的 user/assistant（支持 messages 或 prompt/response 等常见键；可用 --map 指定）
  2. 判定子任务（行内 subtask 字段 > --subtask 默认值）
  3. 体检：长度（本地 tokenizer 精确计 token，超 --max-tokens 记 too_long）、
     结构合法性（SVG 必须是合法 XML 且闭合 / HTML 必须闭合 / JSON 类任务输出必须可解析）、
     外链资源引用（src/href/url(http…)）、<title> 有无（插画）、SMIL 墙钟动画（<animate…>）、
     与 v2clean 基线及内部重复
  4. 输出：
     <out>.norm.jsonl        体检通过的行（含 meta.source/model/channel/license）
     <out>.quarantine.jsonl  有硬伤的行（带 reasons，便于人工看）
     <out>.audit.json        统计（按 subtask / 各种 flag / 重复 / 长度分位）
  不改输入文件；不直接并进训练集（合并脚本另行决定）。

硬伤（进 quarantine）：空内容 / 结构不合法（坏 XML、未闭合 html、JSON 不可解析）/ 重复 / 长度 > 2*max_tokens（离谱长）
软标记（保留在 norm，但记 flags）：too_long（>max_tokens，训练脚本会被跳过）、missing_title、
  has_smil（墙钟动画，违反确定性规则，插画类建议剔除）、external_ref（引外链，页面类要求离线）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/memore-d1/train/mini_sft_v2_title_clean.jsonl"
DEFAULT_TOK = "F:/Memore-D1-20261229/base_model/GLM-4.6V-Flash"

SVG_TASKS = {"A_svg_illustration", "A_svg_animation", "A_svg_chart"}
JSON_TASKS = {"D_plan", "E_spec", "F_code_impl", "F_code_debug", "F_code_explain"}
IP_ILLUS = {"A_svg_illustration"}

FENCE_RE = re.compile(r"```(?:\w+)?\s*\n(.*?)```", re.S)
EXT_RES_RE = re.compile(
    r"""(?:<link\b[^>]*\bhref=|<script\b[^>]*\bsrc=|<img\b[^>]*\bsrc=|<iframe\b[^>]*\bsrc=|<source\b[^>]*\bsrc=|url\(|@import\s)(?:url\()?\s*['"]?\s*(?:https?:)?//""",
    re.I,
)
SMIL_RE = re.compile(r"<(?:animate|animateTransform|animateMotion|set)\b")
TITLE_RE = re.compile(r"<title\b", re.I)


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def strip_fence(s: str) -> str:
    m = FENCE_RE.search(s or "")
    return (m.group(1) if m else s or "").strip()


def json_body(s: str) -> str:
    t = (s or "").strip()
    m = FENCE_RE.search(t)
    if m:
        return m.group(1).strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
    if t.endswith("```"):
        t = t[:-3]
    return t.strip()


def extract_pair(row: dict, pmap: dict) -> tuple[str | None, str | None]:
    """从外部行里取 (user, assistant)。pmap 可含 prompt/response 的键名。"""
    if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
        m = row["messages"]
        u = m[0].get("content") if isinstance(m[0], dict) else m[0]
        a = m[-1].get("content") if isinstance(m[-1], dict) else m[-1]
        return (u if isinstance(u, str) else None), (a if isinstance(a, str) else None)
    pk = pmap.get("prompt") or next((k for k in ("prompt", "instruction", "question", "input", "user") if k in row), None)
    rk = pmap.get("response") or next((k for k in ("response", "output", "answer", "assistant", "completion") if k in row), None)
    u = row.get(pk) if pk else None
    a = row.get(rk) if rk else None
    return (u if isinstance(u, str) else None), (a if isinstance(a, str) else None)


class Counter(dict):
    def __missing__(self, k):
        return 0

    def add(self, k):
        self[k] = self.get(k, 0) + 1


def check_row(u: str, a: str, subtask: str, ntok: int | None, max_tokens: int) -> tuple[list[str], list[str]]:
    """返回 (hard_reasons, soft_flags)。"""
    hard, soft = [], []
    if not u.strip() or not a.strip():
        hard.append("empty")
        return hard, soft
    if ntok is not None and ntok > max_tokens * 2:
        hard.append(f"absurd_long({ntok})")
    elif ntok is not None and ntok > max_tokens:
        soft.append("too_long")

    body = strip_fence(a)
    if subtask in SVG_TASKS or subtask in IP_ILLUS:
        low = body.lower()
        if "<svg" not in low:
            hard.append("no_svg")
        elif "</svg>" not in low:
            hard.append("svg_not_closed")
        else:
            try:
                ET.fromstring(body)
            except ET.ParseError as e:
                hard.append(f"svg_xml_bad({str(e)[:40]})")
        if TITLE_RE.search(body) is None:
            soft.append("missing_title")
        if SMIL_RE.search(body):
            soft.append("has_smil")
    if subtask == "A_webui_page":
        low = body.lower()
        if "<html" not in low and "<!doctype" not in low:
            hard.append("no_html_doc")
        if "</html>" not in low:
            hard.append("html_not_closed")
    if subtask in JSON_TASKS:
        try:
            obj = json.loads(json_body(a))
            if not isinstance(obj, (dict, list)):
                hard.append("json_not_obj")
        except Exception:  # noqa: BLE001
            hard.append("json_bad")
    if subtask in SVG_TASKS or subtask == "A_webui_page":
        if EXT_RES_RE.search(a):
            soft.append("external_ref")
    return hard, soft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--name", required=True, help="数据集名，写入 meta.dataset / source")
    ap.add_argument("--license", default="unknown")
    ap.add_argument("--model", default="unknown", help="数据由哪个模型生成（未知就写 unknown）")
    ap.add_argument("--channel", default="external-dataset")
    ap.add_argument("--subtask", default="", help="文件级默认子任务（行内 subtask 优先）")
    ap.add_argument("--map", default="", help='可选 JSON，如 {"prompt":"instruction","response":"output"}')
    ap.add_argument("--out", required=True, help="输出前缀（不带扩展名）")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--no-tokens", action="store_true", help="不加载 tokenizer，仅按字符粗估（快）")
    a = ap.parse_args()

    pmap = json.loads(a.map) if a.map else {}

    # 基线去重集合
    base_keys, base_prompts = set(), set()
    if BASE.exists():
        for line in open(BASE, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            m = r["messages"]
            base_keys.add(sha1(m[0]["content"] + "\n" + m[-1]["content"]))
            base_prompts.add(sha1(m[0]["content"]))

    tok = None
    if not a.no_tokens:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(DEFAULT_TOK, trust_remote_code=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] tokenizer 加载失败，改用字符粗估: {e}")

    rows = []
    for f in a.inputs:
        for ln, line in enumerate(open(f, encoding="utf-8"), 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                rows.append((f, ln, None))
                continue
            rows.append((f, ln, r))

    norm, quar = [], []
    cnt_sub, cnt_flags, cnt_hard, cnt_dup = Counter(), Counter(), Counter(), Counter()
    all_keys, all_prompts = set(), set()
    lens = []
    seen_in = 0

    for f, ln, r in rows:
        if r is None:
            quar.append({"source_file": str(f), "line": ln, "reasons": ["bad_json_line"]})
            cnt_hard.add("bad_json_line")
            continue
        u, asst = extract_pair(r, pmap)
        subtask = (r.get("subtask") if isinstance(r.get("subtask"), str) and r.get("subtask") else a.subtask) or "UNKNOWN"
        if not u or not asst:
            quar.append({"source_file": str(f), "line": ln, "subtask": subtask, "reasons": ["missing_prompt_or_response"]})
            cnt_hard.add("missing_prompt_or_response")
            continue
        if subtask == "UNKNOWN":
            quar.append({"source_file": str(f), "line": ln, "reasons": ["missing_subtask"]})
            cnt_hard.add("missing_subtask")
            continue
        ntok = None
        if tok is not None:
            ntok = len(tok(u, add_special_tokens=False)["input_ids"]) + len(tok(asst, add_special_tokens=False)["input_ids"]) + 20
        lens.append(ntok if ntok is not None else len(u) + len(asst))
        hard, soft = check_row(u, asst, subtask, ntok, a.max_tokens)
        k = sha1(u + "\n" + asst)
        pk = sha1(u)
        if k in base_keys:
            hard.append("dup_with_base"); cnt_dup.add("dup_with_base")
        if k in all_keys:
            hard.append("dup_internal"); cnt_dup.add("dup_internal")
        if pk in base_prompts:
            soft.append("same_prompt_as_base")
        all_keys.add(k)
        all_prompts.add(pk)

        if hard:
            quar.append({"source_file": str(f), "line": ln, "subtask": subtask, "reasons": hard, "flags": soft})
            for h in hard:
                cnt_hard.add(h.split("(")[0])
            continue

        meta = {"source": f"external:{a.name}", "dataset": a.name, "model": a.model,
                "channel": a.channel, "license": a.license}
        rec = {
            "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": asst}],
            "source": f"external:{a.name}",
            "license": a.license,
            "subtask": subtask,
            "meta": meta,
            "_flags": soft,
            "_n_tokens": ntok,
        }
        norm.append(rec)
        cnt_sub[subtask] += 1
        for s in soft:
            cnt_flags[s] += 1

    out_prefix = Path(a.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    (out_prefix.parent / (out_prefix.name + ".norm.jsonl")).write_text(
        "".join(json.dumps({k: v for k, v in r.items() if not k.startswith("_")} | {"meta": {**r["meta"], "flags": r["_flags"]}}, ensure_ascii=False) + "\n" for r in norm),
        encoding="utf-8")
    (out_prefix.parent / (out_prefix.name + ".quarantine.jsonl")).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in quar), encoding="utf-8")
    audit = {
        "dataset": a.name, "license": a.license, "files": [str(x) for x in a.inputs],
        "rows_total": len(rows), "accepted": len(norm), "quarantine": len(quar),
        "accepted_by_subtask": dict(cnt_sub), "flags": dict(cnt_flags),
        "hard_reasons": dict(cnt_hard), "duplicates": dict(cnt_dup),
        "token_len": ({"count": len(lens), "median": int(statistics.median(lens)), "max": max(lens),
                       "p90": sorted(lens)[int(len(lens) * 0.9)]} if lens else {}),
        "over_max_tokens": cnt_flags.get("too_long", 0), "max_tokens": a.max_tokens,
    }
    (out_prefix.parent / (out_prefix.name + ".audit.json")).write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
