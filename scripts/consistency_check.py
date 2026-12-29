"""PB 一致性抽测（REAL-068 风险点-1 验证）：批量 vs 单条 生成式评估一致性

PD 要求：取 100 条样本做「批量 vs 单条」一致性抽测，报告共情判定一致率；
若 <95% 须改用左对齐+逐样本截断方案。

原理：Memora 为 SSM 架构（无注意力掩码），批量左填充的 pad token 会被 SSM 扫描
当作真实输入污染初始状态——本测试量化该系统性偏差是否影响共情判定。

用法：
  python scripts/consistency_check.py [--ckpt-dir F:\\memora_data\\models\\memora_sft] \\
      [--ckpt-name memora_sft.pt] [--n 100] [--seed 42]
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))
sys.path.insert(0, os.path.dirname(__file__))  # 使 eval_empathy 可导入

import torch  # noqa: E402

from eval_empathy import (  # noqa: E402
    load_tokenizer,
    load_model,
    generate_batch_replies,
    generate_response,
    judge_empathy,
)

DEFAULT_EVAL = "F:\\memora_data\\processed\\empathy\\eval\\empathy_eval.json"


def main():
    p = argparse.ArgumentParser(description="批量 vs 单条 生成式评估一致性抽测（REAL-068）")
    p.add_argument("--eval", default=DEFAULT_EVAL)
    p.add_argument("--ckpt-dir", default="F:\\memora_data\\models\\memora_sft")
    p.add_argument("--ckpt-name", default="memora_sft.pt")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    samples = json.loads(Path(args.eval).read_text(encoding="utf-8"))["samples"]
    rng = random.Random(args.seed)
    sel = rng.sample(samples, args.n)
    prompts = [s["prompt"] for s in sel]
    coarses = [s["coarse_emotion"] for s in sel]
    print(f"抽样 {len(sel)} 条（seed={args.seed}），模型 {args.ckpt_dir}/{args.ckpt_name}")

    tok = load_tokenizer()
    model = load_model(args.ckpt_dir, args.device, args.ckpt_name)

    t0 = time.time()
    batch_replies = generate_batch_replies(model, tok, prompts, args.device, batch_size=16)
    bt = time.time() - t0
    print(f"批量生成 {len(batch_replies)} 条耗时 {bt:.1f}s")

    t0 = time.time()
    single_replies = [generate_response(model, tok, p, args.device) for p in prompts]
    st = time.time() - t0
    print(f"单条生成 {len(single_replies)} 条耗时 {st:.1f}s")

    agree = reason_agree = 0
    diffs: list[tuple] = []
    for i in range(len(sel)):
        ok_b, rs_b = judge_empathy(batch_replies[i], coarses[i])
        ok_s, rs_s = judge_empathy(single_replies[i], coarses[i])
        agree += int(ok_b == ok_s)
        reason_agree += int(rs_b == rs_s)
        if ok_b != ok_s:
            diffs.append((i, sel[i]["id"], coarses[i], prompts[i][:48],
                          batch_replies[i][:60], rs_b, single_replies[i][:60], rs_s))

    rate = agree / len(sel)
    reason_rate = reason_agree / len(sel)
    verdict = "PASS（≥95%，无需改方案）" if rate >= 0.95 else "FAIL（<95%，须改左对齐+逐样本截断）"
    print("=" * 60)
    print(f"共情判定一致率 = {rate:.4f}（{agree}/{len(sel)}）  [{verdict}]")
    print(f"判定依据一致率 = {reason_rate:.4f}（{reason_agree}/{len(sel)}）")
    print(f"不一致样本数 = {len(diffs)}")
    if diffs:
        for d in diffs[:10]:
            print(f"  [{d[0]}] {d[1]} ({d[2]})\n    prompt: {d[3]}\n"
                  f"    batch : {d[4]}  → {d[5]}\n    single: {d[6]}  → {d[7]}")
    print("=" * 60)

    out = Path(_ACT_DIR) / "reports" / "consistency_check.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = ["".join([
        "# 批量 vs 单条 一致性抽测报告（REAL-068 风险点-1 验证）\n\n",
        f"> 日期：{time.strftime('%Y-%m-%d %H:%M:%S')} ｜ 模型：{args.ckpt_dir}/{args.ckpt_name}\n",
        f"> 样本：{len(sel)} 条（seed={args.seed}）｜ 批量 batch_size=16 / 单条逐条 greedy\n\n",
        "## 结论\n\n",
        f"- 共情判定一致率：**{rate:.4f}**（{agree}/{len(sel)}）\n",
        f"- 判定依据一致率：{reason_rate:.4f}（{reason_agree}/{len(sel)}）\n",
        f"- 不一致样本：{len(diffs)} 条\n",
        f"- **判定：{verdict}**\n",
    ])]
    if diffs:
        rows.append("\n## 不一致样本明细\n\n")
        rows.append("| # | id | 情绪 | prompt | 批量回复→判定 | 单条回复→判定 |\n")
        rows.append("|---|---|---|---|---|---|\n")
        for d in diffs:
            rows.append(f"| {d[0]} | {d[1]} | {d[2]} | {d[3]} | {d[4]}→{d[5]} | {d[6]}→{d[7]} |\n")
    out.write_text("".join(rows), encoding="utf-8")
    print(f"报告已写入 {out}")


if __name__ == "__main__":
    main()
