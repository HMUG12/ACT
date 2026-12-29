"""T3.1 TinyStories 清洗与 token 化

流程：
  1. 从 HuggingFace（hf-mirror 镜像）流式加载 TinyStories
  2. 清洗：去 HTML/控制符、去空白、长度过滤
  3. token 化：gpt-neo-125M tokenizer（vocab=50257，与 MemoraModel 对齐）
  4. 训练/验证划分（默认 99.5/0.5），落盘 F:\\memora_data\\processed\\pretrain\\
     train.jsonl / val.jsonl（JSON Lines，统一 data_schema 规范）

用法:
  # 小批量自测（流式，仅取前 N 条）
  python scripts/prepare_tinystories.py --limit 200
  # 全量处理（后台长任务）
  python scripts/prepare_tinystories.py
"""
import argparse
import html
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")  # PD 终裁：模型/数据缓存落 F 盘

# Windows DLL 规避：pandas 先于 torch
import pandas  # noqa: F401

sys.path.insert(0, os.path.dirname(__file__))
from data_schema import SCHEMA_VERSION  # noqa: E402

# ---------------------------------------------------------------------------
# 清洗规则
# ---------------------------------------------------------------------------
HTML_TAG = re.compile(r"<[^>]+>")
CTRL_CHAR = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE = re.compile(r"[ \t\r\f\v]+")
MULTI_NL = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """清洗单条文本：去 HTML/控制符、规范化空白。"""
    if not text:
        return ""
    text = html.unescape(text)
    text = HTML_TAG.sub(" ", text)
    text = CTRL_CHAR.sub("", text)
    text = WHITESPACE.sub(" ", text)
    text = text.strip()
    text = MULTI_NL.sub("\n\n", text)
    return text


def filter_sample(text: str, min_chars: int = 100, max_chars: int = 4000) -> bool:
    """长度过滤：太短（噪声）或超长（超序列上限）剔除。"""
    return min_chars <= len(text) <= max_chars


def tokenize(tokenizer, text: str, max_seq: int) -> list[int] | None:
    """token 化，超长截断；空序列返回 None。"""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return None
    if len(ids) > max_seq:
        ids = ids[:max_seq]
    return ids


def main():
    parser = argparse.ArgumentParser(description="T3.1 TinyStories 清洗与 token 化")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 条（0=全量）")
    parser.add_argument("--max-seq", type=int, default=512, help="token 序列上限")
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--max-chars", type=int, default=4000)
    parser.add_argument("--val-ratio", type=float, default=0.005, help="验证集比例")
    parser.add_argument("--out", default=os.path.join(os.environ.get("MEMORA_DATA", "F:\\memora_data"), "processed", "pretrain"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. 加载 tokenizer（C 盘小缓存）与数据集（流式，避免全量下载）
    from transformers import AutoTokenizer

    print("[1/4] 加载 tokenizer: EleutherAI/gpt-neo-125M")
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    assert tokenizer.vocab_size == 50257, f"vocab 意外: {tokenizer.vocab_size}"

    from datasets import load_dataset

    print("[2/4] 流式加载 TinyStories")
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    # 2. 清洗 + token 化（流式处理）
    cleaned, tok_ok, tok_fail, dropped_short, dropped_long = 0, 0, 0, 0, 0
    n = args.limit or float("inf")
    train_file = out_dir / "train.jsonl"
    val_file = out_dir / "val.jsonl"
    stats = {"token_counts": []}

    import random

    rng = random.Random(args.seed)
    tf = open(train_file, "w", encoding="utf-8")
    vf = open(val_file, "w", encoding="utf-8")
    try:
        for i, row in enumerate(ds):
            if i >= n:
                break
            raw = row.get("text", "")
            text = clean_text(raw)
            if not filter_sample(text, args.min_chars, args.max_chars):
                if len(text) < args.min_chars:
                    dropped_short += 1
                else:
                    dropped_long += 1
                continue
            cleaned += 1
            ids = tokenize(tokenizer, text, args.max_seq)
            if ids is None:
                tok_fail += 1
                continue
            tok_ok += 1
            stats["token_counts"].append(len(ids))
            split = "val" if rng.random() < args.val_ratio else "train"
            sample = {
                "schema_version": SCHEMA_VERSION,
                "id": f"pretrain_{i:06d}",
                "type": "pretrain",
                "text": text,
                "prompt": None,
                "response": None,
                "metadata": {"source": "TinyStories", "lang": "en", "split": split},
                "token_ids_len": len(ids),
            }
            line = json.dumps(sample, ensure_ascii=False)
            (vf if split == "val" else tf).write(line + "\n")
            if i % 5000 == 0:
                print(f"  进度 {i} 条, 有效 {tok_ok}, 清洗 {cleaned}, 丢弃 {dropped_short + dropped_long}", flush=True)
    finally:
        tf.close()
        vf.close()

    # 3. 统计
    tcs = stats["token_counts"]
    n_train = sum(1 for _ in open(train_file, encoding="utf-8"))
    n_val = sum(1 for _ in open(val_file, encoding="utf-8"))
    total_tokens = sum(tcs)
    print("[3/4] 统计")
    print(f"  原始读取    : {int(n) if args.limit else '全量(流式)'} 条")
    print(f"  清洗通过    : {cleaned} 条")
    print(f"  token 化成功: {tok_ok} 条, 失败 {tok_fail}")
    print(f"  长度过滤丢弃: 短 {dropped_short}, 长 {dropped_long}")
    print(f"  输出        : train {n_train} 条 / val {n_val} 条")
    if tcs:
        tcs.sort()
        print(f"  token 长度  : 中位 {tcs[len(tcs) // 2]}, 最长 {tcs[-1]}")
        print(f"  总 token 数 : {total_tokens:,}")

    # 4. 写统计文件
    summary = {
        "schema_version": SCHEMA_VERSION,
        "task": "T3.1 TinyStories",
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "limit": args.limit or "full",
        "source": "roneneldan/TinyStories",
        "tokenizer": "EleutherAI/gpt-neo-125M",
        "cleaned": cleaned,
        "tokenized_ok": tok_ok,
        "tokenized_fail": tok_fail,
        "dropped_short": dropped_short,
        "dropped_long": dropped_long,
        "n_train": n_train,
        "n_val": n_val,
        "total_tokens": total_tokens,
        "max_seq": args.max_seq,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] 完成，耗时 {summary['elapsed_sec']}s，输出目录 {out_dir}")


if __name__ == "__main__":
    main()
