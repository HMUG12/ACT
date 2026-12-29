"""AI 味指标脚本（REAL-071 PD 立项 A1-A4，纳入 CP5/CP6 验收）

量化「去 AI 味」训练目标，可消费 eval_empathy 生成式评估的 gen_results 输出
（JSON 数组，每条含 reply 字段；亦支持纯回复列表）。

指标定义（PD REAL-071）：
  A1 回复重复率：生成回复的 n-gram（默认 3-gram）自重复率（重复数/总数），
     目标较 SFT 基线下降 ≥30%
  A2 模板命中率：高频模板句（top10）在回复中的出现率
  A3 开头趋同率：回复首词分布香农熵（低熵=趋同严重）
  A4 句式黑名单命中：破折号滥用密度 + "not A but B" 对仗句式计数 + 填充词密度

用法：
  python scripts/ai_flavor_metrics.py --gen-results F:\\path\\gen_results.json
  python scripts/ai_flavor_metrics.py --replies-file replies.jsonl  # 每行一条回复
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# A2 高频模板句（源自 SFT 实测 top 模板，REAL-069 抽测）
TEMPLATE_PHRASES = [
    "i am so sorry to hear that",
    "i am sorry to hear that",
    "i am sure you will",
    "i am sure he will",
    "i am sure it will",
    "that sounds",
    "oh no that's a good idea",
    "i hope you have a good",
    "i am so happy for you",
    "i am sure you will do well",
]
# A4 黑名单：AI 味填充词 / 破折号 / 对仗句式
FILLER_WORDS = ["i mean", "actually", "basically", "to be honest", "in my opinion", "honestly"]
DASH_PATTERNS = ["--", "—", "–"]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def ngram_repeat_rate(reply: str, n: int = 3) -> float:
    """A1：单条回复 n-gram 自重复率。"""
    toks = norm(reply).split()
    if len(toks) < n + 1:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    total = len(grams)
    uniq = len(set(grams))
    return (total - uniq) / total


def main():
    p = argparse.ArgumentParser(description="AI 味指标 A1-A4（REAL-071 立项）")
    p.add_argument("--gen-results", default=None, help="eval_empathy gen_results JSON（含 reply 字段）")
    p.add_argument("--replies-file", default=None, help="纯回复文件（jsonl，每行一条字符串）")
    p.add_argument("--n-gram", type=int, default=3, help="A1 n-gram 大小")
    p.add_argument("--out", default=os.path.join(_ACT_DIR, "reports", "ai_flavor_metrics.md"))
    args = p.parse_args()

    if args.gen_results:
        data = json.loads(Path(args.gen_results).read_text(encoding="utf-8"))
        replies = [r.get("reply") or "" for r in data]
    elif args.replies_file:
        replies = [ln.strip() for ln in Path(args.replies_file).read_text(encoding="utf-8").splitlines()
                   if ln.strip()]
    else:
        raise SystemExit("错误：需提供 --gen-results 或 --replies-file")
    n = len(replies)
    print(f"回复数 = {n}")

    # A1 回复重复率（n-gram 自重复率均值）
    a1 = sum(ngram_repeat_rate(r, args.n_gram) for r in replies) / n if n else 0.0

    # A2 模板命中率
    norm_replies = [norm(r) for r in replies]
    hit = sum(1 for r in norm_replies if any(t in r for t in TEMPLATE_PHRASES))
    a2 = hit / n if n else 0.0
    tmpl_count = Counter()
    for r in norm_replies:
        for t in TEMPLATE_PHRASES:
            if t in r:
                tmpl_count[t] += 1

    # A3 开头趋同率：首词分布香农熵
    first_words = [norm(r).split()[0] if norm(r).split() else "(空)" for r in replies]
    fw_counter = Counter(first_words)
    probs = [c / n for c in fw_counter.values()]
    a3 = -sum(p * math.log2(p) for p in probs)  # 香农熵（bit）
    top_first = fw_counter.most_common(5)

    # A4 句式黑名单命中
    dash_density = sum(sum(r.count(d) for d in DASH_PATTERNS) for r in replies) / n if n else 0.0
    pattern_count = sum(1 for r in norm_replies
                        if (" not " in r and " but " in r) or (" not " in r and " rather " in r))
    filler_density = sum(sum(r.count(f) for f in FILLER_WORDS) for r in replies) / n if n else 0.0

    print("=" * 60)
    print(f"A1 回复重复率（{args.n_gram}-gram）: {a1:.4f}")
    print(f"A2 模板命中率: {a2:.4f}（{hit}/{n}） top 模板: {tmpl_count.most_common(3)}")
    print(f"A3 首词熵: {a3:.4f} bit（首词种类 {len(fw_counter)}） top 首词: {top_first}")
    print(f"A4 破折号密度: {dash_density:.4f}  对仗句式: {pattern_count}  填充词密度: {filler_density:.4f}")
    print("=" * 60)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    content = [
        "# AI 味指标报告（A1-A4，REAL-071 立项）\n",
        f"> 日期：{time.strftime('%Y-%m-%d %H:%M:%S')} ｜ 回复数：{n}\n",
        f"> 数据源：{args.gen_results or args.replies_file}\n",
        "\n## 指标\n",
        f"- **A1 回复重复率**（{args.n_gram}-gram 自重复率均值）：{a1:.4f}（目标较 SFT 基线下降 ≥30%）\n",
        f"- **A2 模板命中率**：{a2:.4f}（{hit}/{n}）；Top 模板：{tmpl_count.most_common(3)}\n",
        f"- **A3 首词熵**：{a3:.4f} bit（首词种类 {len(fw_counter)}）；Top 首词：{top_first}\n",
        f"- **A4 破折号密度**：{dash_density:.4f}；对仗句式（not A but B）：{pattern_count}；填充词密度：{filler_density:.4f}\n",
    ]
    out.write_text("".join(content), encoding="utf-8")
    print(f"报告已写入 {out}")


if __name__ == "__main__":
    main()
