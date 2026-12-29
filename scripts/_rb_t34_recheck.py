"""RB T3.4 独立复核脚本（不依赖 PB 的 check_data_quality.py）

直接读取 F:\\memora_data\\processed 原始产物，独立验证：
1. 样本量 + schema 字段完整性（全量，非抽样）
2. 去重：train 内部重复 / val 与 train 泄漏 / val 内部重复 / empathy 内部重复
3. 长度分布（字符级）
4. 中文样本 split 分布（核对 PB 报告 30/10 声明）
5. token_ids 字段是否落盘（核对 Q-P2-003）
6. 跨文件泄漏（empathy/role 是否与 pretrain 交叉）
"""
import json
import os
from collections import Counter
from pathlib import Path

DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
P = Path(DATA) / "processed"


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["samples"]


def main():
    pretrain_train = load_jsonl(P / "pretrain" / "train.jsonl")
    pretrain_val = load_jsonl(P / "pretrain" / "val.jsonl")
    emp_train = load_json(P / "empathy" / "empathy_train.json")
    emp_val = load_json(P / "empathy" / "empathy_val.json")
    emp_test = load_json(P / "empathy" / "empathy_test.json")
    role = load_json(P / "role" / "role_template.json")

    datasets = [
        ("pretrain_train", pretrain_train),
        ("pretrain_val", pretrain_val),
        ("emp_train", emp_train),
        ("emp_val", emp_val),
        ("emp_test", emp_test),
        ("role", role),
    ]

    print("=" * 60)
    print("RB T3.4 独立复核（不依赖 PB 自检脚本）")
    print("=" * 60)

    # 1. 样本量
    print("[1] 样本量独立统计")
    for name, rows in datasets:
        print(f"    {name}: {len(rows):,}")

    # 2. schema 全量校验（非抽样）
    print("[2] schema 字段完整性（全量）")
    for name, rows in datasets:
        errs = Counter()
        for s in rows:
            for f in ("id", "type", "text"):
                if not s.get(f):
                    errs[f] += 1
            if s.get("type") in ("empathy", "role"):
                if not s.get("prompt") or not s.get("response"):
                    errs["prompt/response"] += 1
        print(f"    {name}: 错误 {sum(errs.values())} {dict(errs) if errs else '(无)'}")

    # 3. 去重 + 泄漏（独立计算）
    print("[3] 去重与泄漏（独立计算）")
    train_texts = [s["text"] for s in pretrain_train]
    train_uniq = set(train_texts)
    print(f"    pretrain_train 内部重复: {len(train_texts) - len(train_uniq):,}")

    val_texts = [s["text"] for s in pretrain_val]
    print(f"    pretrain_val 内部重复: {len(val_texts) - len(set(val_texts)):,}")
    val_leak = [t for t in val_texts if t in train_uniq]
    print(f"    pretrain_val 与 train 泄漏: {len(val_leak):,}")

    for name, rows in datasets[2:]:
        texts = [s["text"] for s in rows]
        print(f"    {name} 内部重复: {len(texts) - len(set(texts)):,}")

    # 4. 长度分布
    print("[4] 长度分布（字符级，独立统计）")
    for name, rows in datasets:
        lens = sorted(len(s["text"]) for s in rows)
        print(f"    {name}: n={len(lens):,} min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]}")

    # 5. 中文 split 分布（核对 PB 报告 30/10）
    print("[5] 中文(chinese_hq) split 分布（核对报告 30/10）")
    for name, rows in datasets[2:5]:
        zh = [s for s in rows if (s.get("metadata") or {}).get("source") == "chinese_hq"]
        print(f"    {name}: chinese_hq = {len(zh)}")

    # 6. token_ids 字段（核对 Q-P2-003）
    print("[6] token_ids 字段落盘检查（前 5000 条）")
    n_ids = sum(1 for s in pretrain_train[:5000] if "token_ids" in s)
    n_len = sum(1 for s in pretrain_train[:5000] if "token_ids_len" in s)
    print(f"    pretrain_train 前5000: 含 token_ids={n_ids}, 含 token_ids_len={n_len}")

    # 7. 跨文件泄漏
    print("[7] 跨文件泄漏（empathy/role 是否与 pretrain 交叉）")
    pretrain_all = set(train_texts) | set(val_texts)
    emp_texts = [s["text"] for s in emp_train + emp_val + emp_test]
    print(f"    empathy 与 pretrain 文本交叉: {sum(1 for t in emp_texts if t in pretrain_all):,}")
    role_texts = [s["text"] for s in role]
    print(f"    role 与 pretrain 文本交叉: {sum(1 for t in role_texts if t in pretrain_all):,}")

    print("=" * 60)
    print("RB T3.4 独立复核完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
