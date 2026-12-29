"""Memore-D1 CP2-T2.4: 清洗 aixonlab/svg-sft-v1 → 统一训练格式

输入: data/memore-d1/svg-sft-v1/train.jsonl (+ val.jsonl)
输出: data/memore-d1/svg-sft-v1-clean.jsonl

统一格式（与企划书 A 类任务对齐）:
  {
    "id": str,
    "task_class": "A",              # A=生成（本集仅含 A 类）
    "subtask": "svg_illustration" | "svg_icon" | "svg_animation",
    "messages": [{"role":"user","content":...},{"role":"assistant","content":...}],
    "meta": {"source","license","category","animated","n_tokens","author","source_url"}
  }

过滤规则（确定性、可审计）:
  1. 必须有 assistant 的 SVG 内容（含 <svg）
  2. 许可证在白名单内（宽松许可，全部可商用/可衍生）
  3. n_tokens <= 5700（保留 99% 分位内，防超长截断）
  4. 去重（按 assistant 内容哈希）
  5. CC-BY 条目保留但标记 attribution_required=True（attribution_cc_by.tsv 已记录署名）
"""
import json
import hashlib
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "data/memore-d1/svg-sft-v1"
OUT = ROOT / "data/memore-d1/svg-sft-v1-clean.jsonl"
REPORT = ROOT / "reports/cp2_t24_svgsft_clean_report.md"

LICENSE_WHITELIST = {
    "Apache-2.0", "CC0-1.0", "MIT", "CC-BY-4.0", "Public-Domain",
    "ISC", "Unlicense", "BSD-3-Clause",
}
MAX_TOKENS = 5700


def subtask_of(d):
    if d.get("animated"):
        return "svg_animation"
    if d.get("category") == "icon":
        return "svg_icon"
    return "svg_illustration"


def main():
    stats = collections.Counter()
    kept = []
    seen_hashes = set()
    src_stats = collections.Counter()
    lic_stats = collections.Counter()
    cat_stats = collections.Counter()
    tok_list = []

    for fn in ["train.jsonl", "val.jsonl"]:
        p = IN_DIR / fn
        if not p.exists():
            print("missing", p)
            continue
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            stats["read"] += 1
            msgs = d.get("messages") or []
            if len(msgs) != 2:
                stats["drop_msg_shape"] += 1
                continue
            u = msgs[0].get("content", "")
            a = msgs[1].get("content", "")
            if "<svg" not in a:
                stats["drop_no_svg"] += 1
                continue
            lic = d.get("license", "")
            if lic not in LICENSE_WHITELIST:
                stats["drop_license"] += 1
                continue
            ntok = d.get("n_tokens") or 0
            if ntok > MAX_TOKENS:
                stats["drop_tokens"] += 1
                continue
            h = hashlib.sha256(a.encode()).hexdigest()
            if h in seen_hashes:
                stats["drop_duplicate"] += 1
                continue
            seen_hashes.add(h)

            rec = {
                "id": d.get("id", ""),
                "task_class": "A",
                "subtask": subtask_of(d),
                "messages": [
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ],
                "meta": {
                    "source": d.get("source"),
                    "license": lic,
                    "category": d.get("category"),
                    "animated": bool(d.get("animated")),
                    "n_tokens": ntok,
                    "author": d.get("author"),
                    "source_url": d.get("source_url"),
                    "attribution_required": lic == "CC-BY-4.0",
                },
            }
            kept.append(rec)
            stats["kept"] += 1
            src_stats[d.get("source")] += 1
            lic_stats[lic] += 1
            cat_stats[d.get("category")] += 1
            tok_list.append(ntok)

    with open(OUT, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tok_list.sort()
    n = len(kept)
    q = lambda p: tok_list[min(int(n * p), n - 1)] if n else 0
    anim = sum(1 for r in kept if r["meta"]["animated"])
    ccby = sum(1 for r in kept if r["meta"]["attribution_required"])

    report = f"""# CP2-T2.4 svg-sft-v1 清洗报告

**日期**：2026-12-28
**输入**：data/memore-d1/svg-sft-v1/train.jsonl (77,865) + val.jsonl (755) = 78,620
**输出**：data/memore-d1/svg-sft-v1-clean.jsonl ({n} 条)

## 过滤漏斗

| 阶段 | 条数 |
|---|---|
| 读入 | {stats['read']} |
| 丢弃-消息结构不符 | {stats['drop_msg_shape']} |
| 丢弃-无 SVG 内容 | {stats['drop_no_svg']} |
| 丢弃-许可证不在白名单 | {stats['drop_license']} |
| 丢弃-超出 token 上限({MAX_TOKENS}） | {stats['drop_tokens']} |
| 丢弃-重复(内容哈希) | {stats['drop_duplicate']} |
| **保留** | **{stats['kept']}** |

## 保留集画像

| 维度 | 分布 |
|---|---|
| 任务子类 | 动画 {anim} / 图标 {cat_stats.get('icon', 0)} / 插画 {cat_stats.get('flat_illustration', 0) + cat_stats.get('line_art_bw', 0) + cat_stats.get('shaded_gradient', 0) + cat_stats.get('complex_scene', 0)} |
| 许可证 | {dict(lic_stats.most_common())} |
| 来源 | {dict(src_stats.most_common())} |
| token 分位 | p50={q(0.5)} / p90={q(0.9)} / p99={q(0.99)} / max={tok_list[-1] if tok_list else 0} |
| CC-BY 需署名 | {ccby} 条（attribution_cc_by.tsv 已留存） |

## 说明

- 全部许可证为宽松型（Apache/CC0/MIT/CC-BY/Public-Domain/ISC/Unlicense/BSD-3）→ 绿档，可商用可衍生
- 本集仅覆盖企划书五类任务中的 **A 类（生成）**，占目标配比 ≤40% 中的一部分
- B/C/D/E 四类认知任务无开源现成数据 → 必须老师 API 自建（CP3 执行）
- 清洗脚本：`scripts/cp2/clean_svgsft.py`（确定性、可复跑）
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(f"kept={n} anim={anim} ccby={ccby}")
    print(report)


if __name__ == "__main__":
    main()
