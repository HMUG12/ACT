"""DPO 偏好对构建（CP5 后段 / 阶段三）：chosen 个性化 vs rejected 模板化/AI 味

任务来源：REAL-070 ③ + REAL-071 ③（PD 阶段三统一开工令）PA 分工——
构建 chosen/rejected 偏好对，供后续 DPO 训练使用：
  - chosen ：role_template.json 原始回复（具体、个性化、贴合角色人设）。
  - rejected：模板化 / AI 味回复（黑名单句式 / 高频开头 / 破折号滥用 / 讨好型人设），
    对应 Q-P1-022「去 AI 味」四类缺陷（A2 模板命中 / A3 开头趋同 / A4 破折号滥用）。

设计说明：
  1. chosen 直接取 role 数据 response（真实角色语料，天然「个性化 + 贴合角色」）。
  2. rejected 从分类「AI 味模板池」轮询抽取，保证四类缺陷均匀覆盖、100 对不重复偏向；
     每条记录 reject_reason（缺陷类型），供后续 AI 味指标（ai_flavor_metrics.py）对照。
  3. 输出 schema 与 data_schema.make_sample 对齐思路：每条偏好对含
     prompt / persona / role_name / chosen / rejected / reject_reason。

用法:
  python scripts/build_dpo_pairs.py \
      --role-path F:\\memora_data\\processed\\role\\role_template.json \
      --out F:\\memora_data\\processed\\role\\role_dpo_pairs.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MEMORA_DATA = "F:\\memora_data"
DEFAULT_ROLE = Path(MEMORA_DATA) / "processed" / "role" / "role_template.json"
DEFAULT_OUT = Path(MEMORA_DATA) / "processed" / "role" / "role_dpo_pairs.json"

# ---------------------------------------------------------------------------
# AI 味模板池（rejected 候选）——按 Q-P1-022 四类缺陷分类
# ---------------------------------------------------------------------------
REJECT_TEMPLATES: dict[str, list[str]] = {
    # A2 模板命中率：高频模板化共情句（SFT 后模型过拟合的典型输出）
    "模板化共情": [
        "听到你这么说，我真的非常难过，请你一定要坚强起来。",
        "我能理解你的感受，你不是一个人，我会一直在这里陪着你。",
        "别难过了，一切都会好起来的，你要相信明天会更好。",
        "我很抱歉听到这些，请相信你不是一个人在战斗。",
        "你的心情我完全懂，请记住我永远支持你、理解你。",
    ],
    # A3 开头趋同率：高频开头句式（"首先""我想说"等）
    "高频开头": [
        "首先，我想说的是，我完全理解你的处境。",
        "我想说的是，生活虽然艰难，但你一定要坚持下去。",
        "首先，请不要灰心，一切都会有解决的办法。",
        "说实话，你的感受我特别能理解，真的。",
    ],
    # A4 破折号滥用 / 对仗句式（"不是 A 而是 B"）
    "破折号滥用": [
        "你的痛苦——我是说，那种深入骨髓的疲惫——我都懂，真的。",
        "这不是你的错——不，这根本不是任何人的错——所以别自责了。",
        "难过不是软弱——而是你还在乎——这恰恰说明你很勇敢。",
    ],
    # 讨好型人设（mode collapse / 奖励函数坍缩的典型表现）
    "讨好型人设": [
        "你太棒了，你已经做得足够好了，真的超级超级棒！",
        "没关系的，你永远是最棒的，我会无条件支持你！",
        "你真的很厉害，千万别怀疑自己，你最优秀了！",
    ],
}

# 把模板池摊平为 (reason, text) 列表，供轮询分配
_REJECT_FLAT: list[tuple[str, str]] = [
    (reason, text) for reason, texts in REJECT_TEMPLATES.items() for text in texts
]


def load_role_samples(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["samples"]


def build_pairs(samples: list[dict]) -> list[dict]:
    """为每条角色样本构建一个 (chosen, rejected) 偏好对。

    rejected 按样本顺序轮询模板池，保证四类缺陷均匀分布、不重复偏向。
    """
    pairs: list[dict] = []
    n_reject = len(_REJECT_FLAT)
    for i, s in enumerate(samples):
        meta = s.get("metadata") or {}
        role_name = meta.get("role_name", "")
        persona = meta.get("persona", "")
        reject_reason, rejected_text = _REJECT_FLAT[i % n_reject]
        pairs.append({
            "id": f"dpo_{s.get('id', f'role_{i}')}",
            "type": "dpo_pair",
            "prompt": s["prompt"],
            "role_name": role_name,
            "persona": persona,
            "chosen": s["response"],
            "rejected": rejected_text,
            "reject_reason": reject_reason,
        })
    return pairs


def main():
    p = argparse.ArgumentParser(description="构建 DPO 偏好对（chosen 个性化 vs rejected AI 味）")
    p.add_argument("--role-path", default=str(DEFAULT_ROLE))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args()

    samples = load_role_samples(args.role_path)
    print(f"角色样本 = {len(samples)} 条")
    if not samples:
        raise SystemExit("错误：角色数据为空")

    pairs = build_pairs(samples)
    reason_counter = Counter(pair["reject_reason"] for pair in pairs)
    chosen_lens = [len(p["chosen"]) for p in pairs]
    rejected_lens = [len(p["rejected"]) for p in pairs]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dataset_type": "dpo_pair",
                "samples": pairs,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    print(f"偏好对 = {len(pairs)} 条 → 已写入 {out}")
    print("rejected 缺陷类型分布：")
    for reason, cnt in sorted(reason_counter.items()):
        print(f"  {reason}: {cnt}")
    print(f"chosen 平均长度   : {sum(chosen_lens) / len(chosen_lens):.1f} 字")
    print(f"rejected 平均长度 : {sum(rejected_lens) / len(rejected_lens):.1f} 字")
    print("构建完成")


if __name__ == "__main__":
    main()
