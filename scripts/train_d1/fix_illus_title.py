"""给 mini_sft_v2 的 A_svg_illustration 训练样本补 <title>（数据侧缺口修复，零 API 成本）。

背景（见 reports/cp8d_repetition_penalty_paired_v1.md）
- 冻结题库 A_svg_illustration 的断言要求输出含 `<title>` 与题目主体中文词（题面也明写
  「在 <title> 中写入「…」」）。
- 训练集 167 条 A_svg_illustration（全部来自自蒸馏 qwen4-35b-a3b / qwen4-max，提示词为中文、
  带「主题：X」一行）里只有 1 条输出带 `<title>`，0 条提示词提过这个要求。
- CP8d 实测：adapter 在 repetition_penalty=1.1 下 5 题写完且 4 题过渲染验证，但 5/5 都因缺
  `<title>` 判失败。故补数据：让提示词显式要求 <title>，并让金标准输出真的带 <title>。

规则（确定性、可重建）
1. 只动 subtask == A_svg_illustration 的行；其余行逐字节不变。
2. subject = 提示词中「主题：X」的 X（要求整行匹配、非空）。
3. 提示词：在「输出：」行之前插入一行 `标题：在 <title> 中写入「{subject}」。`
4. 输出：若无 `<title`，在首个 `<svg ...>` 开标签后插入 `<title>{subject}</title>`。
5. 校验：每条输出（去 ```svg 围栏后）用 xml.etree 解析通过；<title> 文本 == subject；
   非插画行与 v2 逐行 sha1 相同；行数 2,275 不变。
6. 冻结 v2 不改写：结果另存 mini_sft_v2_title.jsonl（大文件不入 git）；
   随 git 入库的是紧凑补丁 illus_title_patch.jsonl（167 行：index + 原 key + 新 user + 新 assistant），
   任何环境用 v2 + 补丁重建：python scripts/train_d1/fix_illus_title.py --apply-patch

用法
    python scripts/train_d1/fix_illus_title.py               # 生成 + 校验 + 写补丁/审计/新文件
    python scripts/train_d1/fix_illus_title.py --dry-run     # 只校验不落盘
    python scripts/train_d1/fix_illus_title.py --apply-patch # 用 v2 + 补丁重建（不依赖规则重算）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/memore-d1/train"
V2 = TRAIN / "mini_sft_v2.jsonl"
OUT = TRAIN / "mini_sft_v2_title.jsonl"
PATCH = TRAIN / "illus_title_patch.jsonl"  # 167 行，随 git 入库
AUDIT = TRAIN / "illus_title_audit.json"

SUBTASK = "A_svg_illustration"
SUBJECT_RE = re.compile(r"^主题：(.+)$", re.M)
SVG_OPEN_RE = re.compile(r"<svg\b[^>]*>", re.S)
FENCE_RE = re.compile(r"```(?:\w+)?\s*\n(.*?)```", re.S)


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def row_key(row: dict) -> str:
    m = row["messages"]
    return sha1(m[0]["content"] + "\n" + m[1]["content"])


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def strip_fence(s: str) -> str:
    m = FENCE_RE.search(s)
    return m.group(1).strip() if m else s.strip()


def xml_title(svg_text: str) -> str | None:
    """解析 SVG 并返回 <title> 文本；解析失败抛 ET.ParseError。"""
    root = ET.fromstring(strip_fence(svg_text))
    for el in root.iter():
        if el.tag.split("}")[-1] == "title":
            return (el.text or "").strip()
    return None


def xml_problem(svg_text: str) -> str | None:
    """返回解析失败原因，通过返回 None。"""
    try:
        xml_title(svg_text)
        return None
    except ET.ParseError as e:
        return str(e)


def fix_row(row: dict) -> tuple[dict, dict]:
    """返回 (新行, 变更信息)。不符合前提直接抛 AssertionError。"""
    m = row["messages"]
    user, assistant = m[0]["content"], m[1]["content"]
    subj = SUBJECT_RE.findall(user)
    assert len(subj) == 1 and subj[0].strip(), f"subject 提取失败: {subj!r}"
    subject = subj[0].strip()
    assert "\n输出：" in user, "缺少「输出：」行"
    assert "在 <title> 中写入" not in user, "提示词已含 title 要求，重复执行？"

    new_user = user.replace("\n输出：", f"\n标题：在 <title> 中写入「{subject}」。\n输出：", 1)

    added_title = False
    replaced_title = False
    new_assistant = assistant
    if "<title" not in assistant:
        mt = SVG_OPEN_RE.search(assistant)
        assert mt, "找不到 <svg ...> 开标签"
        new_assistant = (
            assistant[: mt.end()] + f"\n  <title>{subject}</title>" + assistant[mt.end():]
        )
        added_title = True
    else:
        # 已有 <title>（仅 1 行，英文标题与主题不一致）→ 统一改写为主题原文，保证与评测断言同口径
        rx = re.compile(r"<title[^>]*>.*?</title>", re.S)
        if rx.search(assistant):
            cand = rx.sub(f"<title>{subject}</title>", assistant, count=1)
            if cand != assistant:
                new_assistant = cand
                replaced_title = True

    new_row = {**row, "messages": [{**m[0], "content": new_user}, {**m[1], "content": new_assistant}]}
    info = {
        "index": None,
        "key": row_key(row),
        "subject": subject,
        "added_title": added_title,
        "replaced_title": replaced_title,
    }
    return new_row, info


def verify(before: list[dict], after: list[dict], changed_idx: set[int]) -> dict:
    assert len(before) == len(after), (len(before), len(after))
    n_changed = 0
    n_xml_ok = 0
    for i, (b, a) in enumerate(zip(before, after)):
        if i in changed_idx:
            n_changed += 1
            assert a["subtask"] == SUBTASK
            t = xml_title(a["messages"][1]["content"])  # 解析失败直接抛
            n_xml_ok += 1
            subj = SUBJECT_RE.findall(a["messages"][0]["content"])[0].strip()
            assert t == subj, f"row {i} title={t!r} != subject={subj!r}"
            assert f"在 <title> 中写入「{subj}」" in a["messages"][0]["content"]
        else:
            assert b == a, f"row {i} 被意外改动"
    return {"rows": len(after), "changed": n_changed, "xml_parse_ok": n_xml_ok}


def build_patch(before: list[dict], after: list[dict], idxs: list[int]) -> list[dict]:
    out = []
    for i in idxs:
        out.append(
            {
                "index": i,
                "key": row_key(before[i]),
                "user": after[i]["messages"][0]["content"],
                "assistant": after[i]["messages"][1]["content"],
            }
        )
    return out


def apply_patch() -> None:
    rows = load(V2)
    patch = load(PATCH)
    for p in patch:
        i = p["index"]
        assert row_key(rows[i]) == p["key"], f"patch key 不匹配 idx={i}"
        rows[i]["messages"][0]["content"] = p["user"]
        rows[i]["messages"][1]["content"] = p["assistant"]
    txt = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    OUT.write_text(txt, encoding="utf-8")
    print(f"APPLIED {len(patch)} rows -> {OUT} ({len(txt)} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply-patch", action="store_true")
    ap.add_argument("--drop-malformed", action="store_true",
                    help="顺带剔除 XML 不可解析的插画行（输出 mini_sft_v2_title_clean.jsonl，不改上面产物）")
    a = ap.parse_args()

    if a.apply_patch:
        apply_patch()
        return

    before = load(V2)
    after = [dict(r) for r in before]
    changed_idx: list[int] = []
    malformed: list[dict] = []
    added = 0
    replaced = 0
    for i, r in enumerate(before):
        if r.get("subtask") != SUBTASK:
            continue
        prob = xml_problem(r["messages"][1]["content"])
        if prob is not None:
            malformed.append({"index": i, "error": prob[:60],
                              "has_close_svg": "</svg>" in r["messages"][1]["content"]})
            continue
        nr, info = fix_row(r)
        after[i] = nr
        changed_idx.append(i)
        added += int(info["added_title"])
        replaced += int(info["replaced_title"])

    stats = verify(before, after, set(changed_idx))
    stats.update(
        illustration_rows=len(changed_idx) + len(malformed),
        patched=len(changed_idx),
        title_inserted=added,
        title_replaced=replaced,
        malformed=len(malformed),
        malformed_detail=malformed,
    )

    print(json.dumps({k: v for k, v in stats.items() if k != "malformed_detail"}, ensure_ascii=False, indent=2))
    if a.dry_run:
        print("DRY-RUN, nothing written")
        return

    txt = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in after)
    OUT.write_text(txt, encoding="utf-8")
    patch = build_patch(before, after, changed_idx)
    PATCH.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in patch), encoding="utf-8")
    stats["md5_out"] = hashlib.md5(OUT.read_bytes()).hexdigest()
    stats["patch_rows"] = len(patch)
    stats["patch_bytes"] = PATCH.stat().st_size
    if a.drop_malformed:
        drop = {m["index"] for m in malformed}
        clean = [r for i, r in enumerate(after) if i not in drop]
        cpath = TRAIN / "mini_sft_v2_title_clean.jsonl"
        ctxt = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean)
        cpath.write_text(ctxt, encoding="utf-8")
        stats["clean_rows"] = len(clean)
        stats["md5_clean"] = hashlib.md5(cpath.read_bytes()).hexdigest()
    AUDIT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT} | patch {PATCH.stat().st_size} bytes | audit {AUDIT}")


if __name__ == "__main__":
    main()
