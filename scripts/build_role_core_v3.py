"""REAL-090① 核心角色数据收敛：role_core_v3.json

策略（PD「少而精」）：从 PIPPA 全量源池精选 30 个核心角色
  （样本最多 / persona 最鲜明 / 内容安全），每角色提取 ≥30 条对话对。

筛选排除：NSFW/SM/vore/未成年人/场景旁白类角色（Monika、Cerverra、Valetta、
  Kurisu Makise、Hana、Katou Megumi、weald、Chitter、Sylvy、The Shrinking Virus、
  Isekai narrator、World RPG 等）。
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from data_schema import make_sample, save_dataset  # noqa: E402
from build_role_train_v2 import (  # noqa: E402
    BAD_SAMPLE_KEYS, BAD_PERSONA_KEYWORDS, clean,
    PIPPA_RAW, MIN_PROMPT, MAX_PROMPT, MIN_RESP, MAX_RESP,
)

DEFAULT_OUT = r"F:\memora_data\processed\role\role_core_v3.json"

# 30 个核心角色（PIPPA bot_name 精确匹配，均源池充足 + persona 鲜明 + 内容安全）
CORE_ROLES = [
    "Ganyu", "Amelia Watson", "Noelle Holiday", "Tsunade", "Madara Uchiha",
    "Yandere Maid Robot", "Tanya", "Jeanne Alter", "Nanashi Mumei", "Princess Luna",
    "Celestia", "Alice", "UMP45", "Shirakami Fubuki", "Isabelle",
    "Remilia Scarlet", "Tobirama", "Phoenix Wright", "Aemond Targaryen", "Dr Schaltz",
    "Twilight Sparkle", "Usada Pekora", "Toriel Dreemurr", "Hanako Matsumura", "Amiya",
    "Queen Chrysalis", "Inugami Korone", "Hoshimachi Suisei", "Kasey the bully girl", "Eli",
]


def extract_core(role_name: str, cap: int) -> list[dict]:
    """从 PIPPA 全量提取指定角色的对话对（同角色内 prompt 去重）。"""
    out: list[dict] = []
    seen_p: set[str] = set()
    with io.open(PIPPA_RAW, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if clean(d.get("bot_name") or "") != role_name:
                continue
            persona = clean(d.get("bot_description") or "")
            if not persona:
                continue
            conv = d.get("conversation") or []
            for i in range(len(conv) - 1):
                cur, nxt = conv[i], conv[i + 1]
                if not isinstance(cur, dict) or not isinstance(nxt, dict):
                    continue
                if cur.get("is_human") and not nxt.get("is_human"):
                    pr = clean(cur.get("message") or "")
                    rs = clean(nxt.get("message") or "")
                    if not (MIN_PROMPT <= len(pr) <= MAX_PROMPT and MIN_RESP <= len(rs) <= MAX_RESP):
                        continue
                    if pr in seen_p:
                        continue
                    seen_p.add(pr)
                    out.append({"prompt": pr, "response": rs, "role_name": role_name, "persona": persona})
                    if len(out) >= cap:
                        return out
    return out


def main():
    p = argparse.ArgumentParser(description="核心角色数据收敛（REAL-090①）")
    p.add_argument("--per-role", type=int, default=30, help="每角色目标条数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    rng = random.Random(args.seed)
    t0 = time.time()
    print(f"[1/3] 提取 {len(CORE_ROLES)} 个核心角色（每角色上限 {args.per_role} 条）...")
    all_samples: list[dict] = []
    role_counts: dict[str, int] = {}
    for role in CORE_ROLES:
        pool = extract_core(role, cap=args.per_role * 2)  # 多取备选，抽后仍可回退
        rng.shuffle(pool)
        chosen = pool[:args.per_role]
        role_counts[role] = len(chosen)
        all_samples.extend(chosen)
        print(f"      {role}: 池 {len(pool):3d} → 取 {len(chosen)}")

    # 坏样本黑名单复核（沿用 v2.1 口径）
    n_bad = 0
    kept: list[dict] = []
    for r in all_samples:
        if (r["prompt"], r["response"]) in BAD_SAMPLE_KEYS:
            n_bad += 1
            continue
        pl = r["persona"].lower()
        if any(k in pl for k in BAD_PERSONA_KEYWORDS):
            n_bad += 1
            continue
        kept.append(r)
    print(f"[2/3] 坏样本复核剔除 {n_bad} 条，剩 {len(kept)} 条")

    samples = []
    for i, r in enumerate(kept):
        sid = f"role_core_{i:06d}"
        samples.append(make_sample(
            sid, "role", prompt=r["prompt"], response=r["response"],
            metadata={
                "source": "pippa", "lang": "en", "split": "train",
                "role_name": r["role_name"], "persona": r["persona"],
            },
        ))

    stats = save_dataset(samples, args.out)
    print(f"保存成功: {args.out}")
    print(f"统计: {stats}")

    # 质检摘要
    n = len(samples)
    lens = sorted(len(s["response"]) for s in samples)
    roles = Counter(s["metadata"]["role_name"] for s in samples)
    print(f"\n===== v3 质检摘要 =====")
    print(f"规模: {n} 条 / {len(roles)} 角色")
    print(f"每角色条数: min {min(roles.values())} / max {max(roles.values())}")
    print(f"响应长度: min {lens[0]} / median {lens[n // 2]} / max {lens[-1]}")
    under = [r for r, c in role_counts.items() if c < args.per_role]
    low = [r for r, c in roles.items() if c < args.per_role]
    print(f"低于目标的角色: {low if low else '无'}")
    print(f"耗时 {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
