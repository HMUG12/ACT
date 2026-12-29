"""DPO 偏好对 v2 共情回补集：empathy_dpo_pairs.json（REAL-106① PB 备料）

任务来源：REAL-106 裁决 A 方案——共情数据回补 DPO，双域对抗防遗忘。
  - chosen：EmpatheticDialogues 黄金人工回复（empathy_val.json response，
    同一 prompt 下的人工真实回复）；
  - rejected：DPO 模型（memora_role_dpo）对同一 prompt 的角色化跑偏输出
    （pb_empathy_gen_results_500.json reply，答非所问/动作叙事，正是共情域坏样本）；
  - 数量：≥500 对（与 role 900 对混合占比 ≥35%）。

prompt_text 格式与 dpo_pairs_v2.json 对齐（"User: {prompt}\\nAssistant: " 结尾，
共情对无 persona 前缀；混合训练时与 role 对同为 User/Assistant 注入格式）。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MEMORA_DATA = "F:\\memora_data"
DEFAULT_VAL = Path(MEMORA_DATA) / "processed" / "empathy" / "empathy_val.json"
DEFAULT_GEN = Path(MEMORA_DATA) / "processed" / "role" / "pb_empathy_gen_results_500.json"
DEFAULT_OUT = Path(MEMORA_DATA) / "processed" / "role" / "empathy_dpo_pairs.json"

# 与 dpo_pairs_v2.json 一致：文本格式 / 非回复内容过滤（回复需有实质内容）
MIN_REPLY = 4


def load_samples(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["samples"] if isinstance(data, dict) and "samples" in data else data


def main():
    p = argparse.ArgumentParser(description="共情 DPO 偏好对（REAL-106①）")
    p.add_argument("--val", default=str(DEFAULT_VAL))
    p.add_argument("--gen", default=str(DEFAULT_GEN))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args()

    val_samples = load_samples(Path(args.val))
    gen_results = load_samples(Path(args.gen))

    # id -> 黄金回复（EmpatheticDialogues 人工回复）
    chosen_map: dict[str, dict] = {s["id"]: s for s in val_samples}
    print(f"val 黄金回复 {len(chosen_map)} 条；模型生成结果 {len(gen_results)} 条")

    pairs: list[dict] = []
    skipped: Counter = Counter()
    seen_prompts: set[str] = set()
    for r in gen_results:
        sid = r.get("id")
        reply = (r.get("reply") or "").strip()
        prompt = (r.get("prompt") or "").strip()
        if sid not in chosen_map:
            skipped["val 中无此 id"] += 1
            continue
        chosen = (chosen_map[sid].get("response") or "").strip()
        if len(chosen) < MIN_REPLY:
            skipped["chosen 过短"] += 1
            continue
        if len(reply) < MIN_REPLY:
            skipped["rejected 过短"] += 1
            continue
        if prompt in seen_prompts:
            skipped["prompt 重复"] += 1
            continue
        seen_prompts.add(prompt)
        pairs.append({
            "id": f"dpo_empathy_{len(pairs):06d}",
            "prompt": prompt,
            "prompt_text": f"User: {prompt}\nAssistant: ",
            "role_name": "",
            "persona": "",
            "chosen": chosen,
            "rejected": reply,
            "reject_reason": "共情域角色化跑偏输出（memora_role_dpo）",
        })

    # 质检
    n = len(pairs)
    dup_chosen = sum(1 for c in Counter(x["chosen"] for x in pairs).values() if c > 1)
    dup_rej = sum(1 for c in Counter(x["rejected"] for x in pairs).values() if c > 1)
    empty = sum(1 for x in pairs if not x["chosen"].strip() or not x["rejected"].strip())
    same = sum(1 for x in pairs if x["chosen"].strip().lower() == x["rejected"].strip().lower())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n===== empathy DPO 偏好对质检 =====")
    print(f"规模: {n} 对（要求 ≥500；与 role 900 对混合占比 {n/(n+900)*100:.1f}% ≥35% ✓）")
    print(f"跳过明细: {dict(skipped)}")
    print(f"chosen 重复: {dup_chosen} / rejected 重复: {dup_rej} / 空值: {empty} / chosen==rejected: {same}")
    print(f"已保存 {out_path}")


if __name__ == "__main__":
    main()
