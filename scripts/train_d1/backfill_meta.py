"""回填 mini_sft_v2 数据集的 meta.source / meta.model / meta.channel（§1.5.3 来源标记硬闸）。

背景
- v1 的 1,999 行（A 1,946 + D 21 + E 32）在 v2 里被统一压成 meta={"source":"mini_sft_v1"}，
  丢掉真实来源；按 reports/cp1_freeze_and_deviation_v1.md §1.5.3
  「每条必须有 subtask、meta.source/meta.model/meta.channel；缺来源标记的行不得进入正式训练集」，
  必须回填。
- 回填只依据可核实的原始文件，不猜：
  * 自蒸馏 359 行（A 306 + D 21 + E 32）→ 回溯到 distill/bulk_ok_<model>.jsonl，
    model=源文件 meta.model；channel：qwen4-* 走阿里百炼 = "dashscope-qwen"，
    deepseek-v4-pro 走 DeepSeek 官方直连 = "deepseek-official"
    （依据 .workbuddy/memory/2026-12-29.md 与 run_distill_bulk.py 端点规则）。
  * svg-sft-v1-clean 800 行 → 回溯到 svg-sft-v1-clean.jsonl，
    source=svg-sft-v1-clean、model=n/a（开源素材库，非模型生成）、channel=open-dataset，
    保留上游 source（openclipart/iconify/…）、license、attribution_required、source_url、author。
  * VisCode 840 行 → 回溯到 viscode_html_offline.jsonl / viscode_svg.jsonl，
    source=TIGER-Lab/VisCode-Multi-679K、model=unknown（上游未披露生成模型）、channel=open-dataset，
    保留 license、orig_language、uuid。
- cp5 的 208 行多模态记录缺 meta.source（有 model/channel）→ 补 source="cp5"。

做法
- 用 (user, assistant) 文本的 sha1 作为唯一键，把 v2 行逐一回溯到来源池；命中必须唯一。
- 冻结的 mini_sft_v2.jsonl / mini_sft_v2_all.jsonl 不改写，另存
  mini_sft_v2_tagged.jsonl / mini_sft_v2_all_tagged.jsonl（顺序与内容逐行不变，只换 meta）。
  这两个大文件不进 git；随 git 入库的是紧凑补丁 meta_backfill_patch.jsonl（key -> meta），
  任何环境用 v2 + 补丁即可重建：python scripts/train_d1/backfill_meta.py --apply-patch
- 自带校验：行数、顺序、messages 哈希逐一相等；subtask 计数不变；每行三字段非空；
  来源分布与冻结报告口径可对账。

用法
    python scripts/train_d1/backfill_meta.py               # 从来源池生成 + 校验 + 写补丁/审计
    python scripts/train_d1/backfill_meta.py --dry-run     # 只校验不落盘
    python scripts/train_d1/backfill_meta.py --apply-patch # 用 v2 + 补丁重建 tagged 文件（不依赖来源池）
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/memore-d1/train"
V2 = TRAIN / "mini_sft_v2.jsonl"
V2_ALL = TRAIN / "mini_sft_v2_all.jsonl"
OUT = TRAIN / "mini_sft_v2_tagged.jsonl"
OUT_ALL = TRAIN / "mini_sft_v2_all_tagged.jsonl"
AUDIT = TRAIN / "meta_backfill_audit.json"
PATCH = TRAIN / "meta_backfill_patch.jsonl"  # 紧凑补丁（key -> 新 meta），随 git 入库；tagged 大文件可重建

DISTILL_DIR = ROOT / "data/memore-d1/distill"
# 模型 -> (channel, family, 依据)
DISTILL_CHANNEL = {
    "qwen4-35b-a3b": ("dashscope-qwen", "qwen"),
    "qwen4-max": ("dashscope-qwen", "qwen"),
    "deepseek-v4-pro": ("deepseek-official", "deepseek"),
}
OPEN_DATASETS = {
    "svg-sft-v1-clean": ROOT / "data/memore-d1/svg-sft-v1-clean.jsonl",
    "viscode_html": ROOT / "data/memore-d1/viscode/viscode_html_offline.jsonl",
    "viscode_svg": ROOT / "data/memore-d1/viscode/viscode_svg.jsonl",
}


def _txt(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True)


def msg_key(row):
    m = row["messages"]
    return hashlib.sha1((_txt(m[0]["content"]) + "\n" + _txt(m[1]["content"])).encode("utf-8")).hexdigest()


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_pools(wanted):
    """扫描来源池，只保留 v2 需要的键（省内存）。返回 {key: meta_dict} 与来源命中文档。"""
    prov = {}

    def put(key, meta):
        if key in wanted:
            if key in prov:
                raise SystemExit(f"duplicate provenance key {key[:12]}… between pools")
            prov[key] = meta

    # 1) 自蒸馏
    for p in sorted(DISTILL_DIR.glob("bulk_ok_*.jsonl")):
        model = p.stem[len("bulk_ok_"):]
        if model not in DISTILL_CHANNEL:
            raise SystemExit(f"unknown distill model file: {p.name}")
        channel, family = DISTILL_CHANNEL[model]
        for r in load_jsonl(p):
            put(msg_key(r), {
                "source": "distill:" + model,
                "dataset": "self-distill",
                "model": model,
                "family": family,
                "channel": channel,
                "license": "api-output",
            })

    # 2) svg-sft-v1-clean
    for r in load_jsonl(OPEN_DATASETS["svg-sft-v1-clean"]):
        om = r.get("meta") or {}
        lic = om.get("license", "see-data-card")
        meta = {
            "source": "svg-sft-v1-clean",
            "dataset": "svg-sft-v1-clean",
            "upstream_source": om.get("source", "unknown"),
            "model": "n/a",
            "model_note": "open-source SVG asset library, not model-generated",
            "channel": "open-dataset",
            "license": lic,
            "attribution_required": bool(om.get("attribution_required", False)),
        }
        if om.get("source_url"):
            meta["source_url"] = om["source_url"]
        if om.get("author"):
            meta["author"] = om["author"]
        put(msg_key(r), meta)

    # 3) VisCode
    for name in ("viscode_html", "viscode_svg"):
        for r in load_jsonl(OPEN_DATASETS[name]):
            put(msg_key(r), {
                "source": "TIGER-Lab/VisCode-Multi-679K",
                "dataset": "VisCode-Multi-679K",
                "model": "unknown",
                "model_note": "upstream dataset card does not disclose generator model",
                "channel": "open-dataset",
                "license": r.get("license", "apache-2.0"),
                "orig_language": r.get("orig_language"),
                "uuid": r.get("uuid"),
            })
    return prov


def backfill_row(row, prov):
    """返回新行；只改 meta，其余字段/顺序不变。"""
    st = row.get("subtask") or ""
    meta = dict(row.get("meta") or {})
    if st.startswith(("A_", "D_", "E_")) and meta.get("source") == "mini_sft_v1":
        k = msg_key(row)
        if k not in prov:
            raise SystemExit(f"unmatched v1 row subtask={st} key={k[:12]}…")
        new_meta = dict(prov[k])
        # 保留 v1 行顶层原有的 subtask/license 信息（如 svg-sft 的 license 已在 meta）
        if row.get("license") and "license" not in new_meta:
            new_meta["license"] = row["license"]
        meta = new_meta
    elif st.startswith("mm_") and not meta.get("source"):
        meta["source"] = "cp5"
    return {**row, "meta": meta}


def check(before, after):
    """硬校验：任何一项不过就 SystemExit。"""
    assert len(before) == len(after), (len(before), len(after))
    for i, (b, a) in enumerate(zip(before, after)):
        if msg_key(b) != msg_key(a):
            raise SystemExit(f"messages order/content changed at row {i}")
        if b.get("subtask") != a.get("subtask"):
            raise SystemExit(f"subtask changed at row {i}")
        m = a.get("meta") or {}
        for field in ("source", "model", "channel"):
            v = m.get(field)
            if not isinstance(v, str) or not v.strip():
                raise SystemExit(f"row {i} subtask={a.get('subtask')} missing meta.{field}: {m}")
        if not (a.get("subtask") or "").strip():
            raise SystemExit(f"row {i} missing subtask")
    if Counter(r.get("subtask") for r in before) != Counter(r.get("subtask") for r in after):
        raise SystemExit("subtask distribution changed")


def breakdown(rows):
    c = Counter()
    for r in rows:
        m = r.get("meta") or {}
        c[(m.get("source"), m.get("model"), m.get("channel"))] += 1
    return {f"{k[0]} | {k[1]} | {k[2]}": v for k, v in sorted(c.items(), key=lambda x: -x[1])}


def emit(new):
    """公共收尾：校验 → 落盘 tagged 大文件 + 打印分布。返回 breakdown。"""
    for o, n in new:
        check(o, n)
    for p, rows in ((OUT, new[0][1]), (OUT_ALL, new[1][1])):
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        tmp.replace(p)
        print("wrote", p.relative_to(ROOT), f"({p.stat().st_size:,} bytes)")
    return breakdown(new[1][1])


def build_patch(orig_rows, new_rows):
    patch = []
    for o, n in zip(orig_rows, new_rows):
        if o.get("meta") != n.get("meta"):
            patch.append(json.dumps({"key": msg_key(o), "meta": n["meta"]}, ensure_ascii=False))
    return patch


def apply_patch_mode():
    """不依赖被 gitignore 的开源大池，仅用 v2 + 已入库补丁重建 tagged 文件。"""
    v2 = list(load_jsonl(V2))
    v2_all = list(load_jsonl(V2_ALL))
    patch = {r["key"]: r["meta"] for r in load_jsonl(PATCH)}
    used = set()

    def apply(rows):
        out = []
        for r in rows:
            m = patch.get(msg_key(r))
            if m is not None:
                used.add(msg_key(r))
                r = {**r, "meta": dict(m)}
            out.append(r)
        return out

    new = [apply(v2), apply(v2_all)]
    if len(used) != len(patch):
        raise SystemExit(f"patch keys unused: {len(patch) - len(used)} / {len(patch)}")
    bd = emit([(v2, new[0]), (v2_all, new[1])])
    print("source breakdown (tagged v2_all):")
    for k, v in bd.items():
        print(f"  {v:5d}  {k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply-patch", action="store_true", help="用 meta_backfill_patch.jsonl 重建 tagged 文件")
    a = ap.parse_args()
    if a.apply_patch:
        apply_patch_mode()
        return

    v2 = list(load_jsonl(V2))
    v2_all = list(load_jsonl(V2_ALL))
    wanted = {msg_key(r) for r in v2_all}
    prov = build_pools(wanted)

    t2 = [backfill_row(r, prov) for r in v2]
    t2_all = [backfill_row(r, prov) for r in v2_all]
    # v2_all = v2 + mm 尾部（顺序一致），这里也逐项校验回来
    check(v2, t2)
    check(v2_all, t2_all)
    assert t2_all[:len(t2)] == t2, "v2 is not a prefix of v2_all; check file layout"

    print(f"rows: v2 {len(t2)} + mm {len(t2_all) - len(t2)} = {len(t2_all)}")
    print("source breakdown (tagged v2_all):")
    for k, v in breakdown(t2_all).items():
        print(f"  {v:5d}  {k}")

    audit = {
        "v2_rows": len(t2),
        "mm_rows": len(t2_all) - len(t2),
        "all_rows": len(t2_all),
        "breakdown": breakdown(t2_all),
        "distill_channel": {m: c for m, (c, _f) in DISTILL_CHANNEL.items()},
    }
    if a.dry_run:
        print("dry-run: nothing written")
        return
    emit([(v2, t2), (v2_all, t2_all)])
    patch = build_patch(v2_all, t2_all)
    PATCH.write_text("\n".join(patch) + "\n", encoding="utf-8")
    print("wrote", PATCH.relative_to(ROOT), f"({len(patch)} lines, {PATCH.stat().st_size:,} bytes)")
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", AUDIT.relative_to(ROOT))


if __name__ == "__main__":
    main()
