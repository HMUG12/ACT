"""T4.3 共情评估集构建（基于 empathy_val 9,257 条）

目标：为 CP4 完成后的「情绪识别准确率 ≥60%」评估提供独立测试集。
评估集严格取自已隔离的 empathy_val（未参与 SFT 训练），每条含：
  - prompt：用户倾诉（评估输入）
  - emotion：gold 情绪标签（34 类英文 + 中文样例）
  - coarse_emotion：粗类情绪（6 类），供 coarse 评估口径

设计要点：
  1. 默认全量 9,257 条；--per-class N 可按类别均衡抽样（避免长尾类影响均值）
  2. 粗类映射表（显式、可审计）：基于基本情绪归纳——
     positive / sad / anger / fear / surprise / others
  3. 输出 eval json + summary.json（类别分布）

用法:
  python scripts/build_empathy_eval.py                  # 全量
  python scripts/build_empathy_eval.py --per-class 80   # 每类均衡抽样
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
VAL_PATH = os.path.join(MEMORA_DATA, "processed", "empathy", "empathy_val.json")
EVAL_DIR = os.path.join(MEMORA_DATA, "processed", "empathy", "eval")

# 粗类映射（可审计）：fine emotion -> coarse emotion
COARSE_MAP = {
    # positive（积极）
    "excited": "positive", "joyful": "positive", "proud": "positive",
    "confident": "positive", "grateful": "positive", "impressed": "positive",
    "hopeful": "positive", "anticipating": "positive", "trusting": "positive",
    "caring": "positive", "content": "positive", "prepared": "positive",
    # sad（悲伤）
    "sad": "sad", "devastated": "sad", "lonely": "sad", "sentimental": "sad",
    "nostalgic": "sad", "disappointed": "sad",
    # anger（愤怒）
    "angry": "anger", "furious": "anger", "annoyed": "anger", "disgusted": "anger",
    # fear（恐惧）
    "afraid": "fear", "terrified": "fear", "anxious": "fear", "apprehensive": "fear",
    # surprise（惊讶）
    "surprised": "surprise",
    # others（其他）
    "embarrassed": "others", "ashamed": "others", "guilty": "others",
    "jealous": "others", "faithful": "others",
}

# 中文样例粗类（直接保留原始标签，中文评估另行计数）
ZH_COARSE = {
    "悲伤": "sad", "沮丧": "sad", "愤怒": "anger", "焦虑": "fear", "孤独": "sad",
    "喜悦": "positive", "开心": "positive", "感动": "positive", "委屈": "sad",
    "迷茫": "others", "紧张": "fear", "羡慕": "others", "失望": "sad",
    "愧疚": "others", "困惑": "others", "压力": "fear", "疲惫": "others",
    "担心": "fear", "不舍": "sad", "疲惫": "others", "开心": "positive",
}


def coarse(emotion: str) -> str:
    if emotion in COARSE_MAP:
        return COARSE_MAP[emotion]
    if emotion in ZH_COARSE:
        return ZH_COARSE[emotion]
    return "others"  # 未知/未收录情绪归 others


def main():
    p = argparse.ArgumentParser(description="T4.3 共情评估集构建")
    p.add_argument("--val", default=VAL_PATH, help="empathy_val.json 路径")
    p.add_argument("--out", default=EVAL_DIR, help="评估集输出目录")
    p.add_argument("--per-class", type=int, default=0, help="每类均衡抽样 N 条（0=全量）")
    args = p.parse_args()

    t0 = time.time()
    samples = json.loads(Path(args.val).read_text(encoding="utf-8"))["samples"]
    print(f"读取 empathy_val: {len(samples)} 条")

    # 构造评估样本
    eval_samples = []
    for s in samples:
        meta = s.get("metadata") or {}
        emotion = meta.get("emotion") or "unknown"
        eval_samples.append(
            {
                "id": s["id"],
                "prompt": s["prompt"],
                "emotion": emotion,
                "coarse_emotion": coarse(emotion),
                "lang": meta.get("lang", "en"),
                "split": "val",
            }
        )

    # 均衡抽样
    if args.per_class and args.per_class > 0:
        by_emotion: dict[str, list[dict]] = {}
        for e in eval_samples:
            by_emotion.setdefault(e["emotion"], []).append(e)
        picked = []
        for emo, items in sorted(by_emotion.items()):
            picked.extend(items[: args.per_class])
        picked.sort(key=lambda x: x["id"])
        eval_samples = picked
        print(f"按类别均衡抽样: 每类 ≤{args.per_class} 条 → {len(eval_samples)} 条")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fine_dist = Counter(e["emotion"] for e in eval_samples)
    coarse_dist = Counter(e["coarse_emotion"] for e in eval_samples)

    eval_path = out_dir / "empathy_eval.json"
    (out_dir / "empathy_eval.json").write_text(
        json.dumps(
            {"schema_version": "1.0", "dataset_type": "empathy_eval", "samples": eval_samples},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "task": "T4.3 共情评估集构建",
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": args.val,
        "n_samples": len(eval_samples),
        "n_fine_classes": len(fine_dist),
        "n_coarse_classes": len(coarse_dist),
        "fine_dist": dict(fine_dist),
        "coarse_dist": dict(coarse_dist),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"评估集 {len(eval_samples)} 条 → {eval_path}")
    print(f"细类 {len(fine_dist)} 类，粗类分布: {dict(coarse_dist)}")
    print(f"完成，耗时 {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
