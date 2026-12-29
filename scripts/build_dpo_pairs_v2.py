"""DPO 偏好对 v2 构建（REAL-093③ PB 并行）：基于 role_core_v3 重构建

任务来源：REAL-093③（PD 裁决「架构诊断」三线并行）——
  chosen 端用 PIPPA 原始 reply（v3 的 response，个性化/贴合角色）；
  rejected 端直接用「真实模型碎片化输出 + AI 味模板句（A2 黑名单）」：
    - 真实碎片输出池：cp5_gen_results.json 500 条共情 SFT 模型实际输出
      （A2 模板命中率 90.8%，循环/碎片化严重，英文与 v3 语言一致）
    - A2 黑名单模板句：ai_flavor_metrics.TEMPLATE_PHRASES 10 条
    - REAL-092 角色 v2 真实碎片样例（对话表记录，3 角色）

设计：
  1. chosen 直接取 v3 response（PIPPA 原始 reply）。
  2. rejected 从「真实输出池 + A2 黑名单」按 seed=42 轮询抽取，均匀覆盖、
     不重复偏向；每条记录 reject_reason（真实输出循环 / A2 模板 / 角色碎片）。
  3. 输出 schema 对齐 data_schema：每对含 prompt / prompt_text（训练注入格式）/
     role_name / persona / chosen / rejected / reject_reason。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

MEMORA_DATA = "F:\\memora_data"
DEFAULT_V3 = Path(MEMORA_DATA) / "processed" / "role" / "role_core_v3.json"
DEFAULT_GEN = Path(MEMORA_DATA) / "processed" / "role" / "role_v2_gen_results.json"  # 备用（生成慢弃用）
DEFAULT_REAL = Path("e:\\新创意构思\\ACT\\reports") / "cp5_gen_results.json"
DEFAULT_OUT = Path(MEMORA_DATA) / "processed" / "role" / "role_dpo_pairs_v2.json"

# A2 黑名单模板句（源自 ai_flavor_metrics.py TEMPLATE_PHRASES，英文）
A2_BLACKLIST = [
    "I am so sorry to hear that.",
    "I am sorry to hear that.",
    "I am sure you will be fine.",
    "I am sure you will do well.",
    "That sounds really tough, I hope you feel better soon.",
    "Oh no, that's a good idea, I am sure it will work out.",
    "I hope you have a good day and feel better.",
    "I am so happy for you, that's wonderful news.",
    "I am sure it will be okay in the end.",
    "I understand how you feel, you are not alone.",
]

# REAL-092 角色 v2 真实碎片样例（PA 验收评估记录）
ROLE_V2_FRAGMENTS = [
    "I-I-I love you... hide my... you hide my... I love you...",
    "...Master... your presence... my Master... your presence...",
    "*He is surprised... uncle... my uncle is surprised...*",
]


def load_samples_json(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["samples"] if isinstance(data, dict) and "samples" in data else data


def build_rejected_pool(real_results: list[dict]) -> list[tuple[str, str]]:
    """构建 (text, reason) 池：真实模型输出 + A2 黑名单 + 角色碎片。"""
    pool: list[tuple[str, str]] = []
    seen: set[str] = set()
    for r in real_results:
        rep = (r.get("reply") or "").strip()
        if len(rep) < 8 or rep in seen:
            continue
        seen.add(rep)
        pool.append((rep, "模型碎片输出（循环/模板化）"))
    for t in A2_BLACKLIST:
        if t not in seen:
            seen.add(t)
            pool.append((t, "A2 模板命中"))
    for t in ROLE_V2_FRAGMENTS:
        if t not in seen:
            seen.add(t)
            pool.append((t, "角色 v2 碎片输出"))
    return pool


def main():
    p = argparse.ArgumentParser(description="DPO 偏好对 v2（REAL-093③）")
    p.add_argument("--v3", default=str(DEFAULT_V3))
    p.add_argument("--real-gen", default=str(DEFAULT_REAL))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args()

    rng = random.Random(args.seed)
    samples = load_samples_json(Path(args.v3))
    real = load_samples_json(Path(args.real_gen))

    # 构建 rejected 池并按 seed 打乱（均匀轮询）
    pool = build_rejected_pool(real)
    rng.shuffle(pool)
    print(f"v3 样本 {len(samples)} 条；rejected 池 {len(pool)} 条"
          f"（真实输出 {sum(1 for _, r in pool if '模型碎片' in r)} / A2 模板"
          f" {sum(1 for _, r in pool if 'A2' in r)} / 角色碎片 {sum(1 for _, r in pool if '角色' in r)}）")

    if len(pool) < len(samples):
        print(f"⚠ rejected 池 {len(pool)} < 样本 {len(samples)}，将循环复用（DPO 轮询常见做法）")

    # persona 注入格式（与 sft_role.py 训练一致）
    def prompt_text(s: dict) -> str:
        meta = s.get("metadata") or {}
        rn = meta.get("role_name", "")
        persona = meta.get("persona", "")
        pt = f"[角色设定] 你是「{rn}」：{persona}\n" if rn else ""
        return f"{pt}User: {s['prompt']}\nAssistant: "

    pairs = []
    reject_reasons: Counter = Counter()
    for i, s in enumerate(samples):
        rejected, reason = pool[i % len(pool)]
        pairs.append({
            "id": f"dpo_v2_{i:06d}",
            "prompt": s["prompt"],
            "prompt_text": prompt_text(s),
            "role_name": s["metadata"].get("role_name", ""),
            "persona": s["metadata"].get("persona", ""),
            "chosen": s["response"],
            "rejected": rejected,
            "reject_reason": reason,
        })
        reject_reasons[reason] += 1

    # 质检
    n = len(pairs)
    dup_chosen = sum(1 for c in Counter(x["chosen"] for x in pairs).values() if c > 1)
    dup_rej = sum(1 for c in Counter(x["rejected"] for x in pairs).values() if c > 1)
    empty = sum(1 for x in pairs if not x["chosen"].strip() or not x["rejected"].strip())
    same = sum(1 for x in pairs if x["chosen"].strip().lower() == x["rejected"].strip().lower())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n===== DPO 偏好对 v2 质检 =====")
    print(f"规模: {n} 对")
    print(f"chosen 重复: {dup_chosen} / rejected 重复: {dup_rej}（>1 条属池轮询复用，正常）")
    print(f"空值: {empty} / chosen==rejected: {same}")
    print(f"reject_reason 分布: {dict(reject_reasons)}")
    print(f"已保存 {out_path}")


if __name__ == "__main__":
    main()
