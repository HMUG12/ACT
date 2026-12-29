"""T3.1 附：预训练语料去重后处理

背景：TinyStories 原始语料含大量重复/变体故事，T3.4 质量检查要求去重。
对 `F:\\memora_data\\processed\\pretrain\\` 已落盘的 train/val 执行：
  1. train 内按 text 去重（保留首现，保持原始顺序）
  2. val 剔除与 train 重复的样本（防训练/验证泄漏）
  3. 样本 id 重新连续编号，更新 summary.json 统计

用法:
  python scripts/dedup_pretrain.py
"""
import json
import os
import time
from pathlib import Path

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
PRETRAIN = Path(MEMORA_DATA) / "processed" / "pretrain"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def dump_jsonl(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for s in rows:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main():
    t0 = time.time()
    train_path = PRETRAIN / "train.jsonl"
    val_path = PRETRAIN / "val.jsonl"

    train = load_jsonl(train_path)
    val = load_jsonl(val_path)
    print(f"加载完成: train {len(train)} / val {len(val)}")

    # 1. train 去重（保留首现）
    seen: set[str] = set()
    kept_train: list[dict] = []
    for s in train:
        t = s["text"]
        if t in seen:
            continue
        seen.add(t)
        kept_train.append(s)
    dup_train = len(train) - len(kept_train)

    # 2. val 剔除与 train 重复（防泄漏）
    kept_val = [s for s in val if s["text"] not in seen]
    dup_val = len(val) - len(kept_val)

    # 3. id 重新连续编号
    for i, s in enumerate(kept_train):
        s["id"] = f"pretrain_{i:06d}"
    for i, s in enumerate(kept_val):
        s["id"] = f"pretrain_val_{i:06d}"

    dump_jsonl(kept_train, train_path)
    dump_jsonl(kept_val, val_path)

    # 4. 更新 summary.json
    total_tokens = sum(s.get("token_ids_len", 0) for s in kept_train + kept_val)
    summary_path = PRETRAIN / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["dedup"] = {
        "train_before": len(train),
        "train_after": len(kept_train),
        "train_removed": dup_train,
        "val_before": len(val),
        "val_after": len(kept_val),
        "val_removed_dup_with_train": dup_val,
    }
    summary["n_train"] = len(kept_train)
    summary["n_val"] = len(kept_val)
    summary["total_tokens"] = total_tokens
    summary["processed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"train: {len(train)} -> {len(kept_train)}  (去重 {dup_train})")
    print(f"val  : {len(val)} -> {len(kept_val)}  (剔除与 train 重复 {dup_val})")
    print(f"总 token: {total_tokens:,}")
    print(f"summary.json 已更新，耗时 {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
