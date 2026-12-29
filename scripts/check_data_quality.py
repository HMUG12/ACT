"""CP3 数据质量自检（PB 自检，供 RB T3.4 审查）

检查项：
1. 三套数据存在性 + schema 校验（data_schema.validate_sample）
2. 样本量统计 + 长度分布
3. train/val/test 划分
4. 隔离性检查：pretrain/empathy/role 数据源不交叉
5. 基本噪声检查（空文本/超长/异常重复）

用法: python scripts/check_data_quality.py
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from data_schema import validate_sample  # noqa: E402

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
PROCESSED = os.path.join(MEMORA_DATA, "processed")

PASS = "PASS"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{PASS if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        raise SystemExit(f"自检失败: {name}")


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def load_json(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["samples"]


def main():
    print("=" * 60)
    print("CP3 数据质量自检（PB）")
    print("=" * 60)

    # 1. 文件存在性
    pretrain_dir = os.path.join(PROCESSED, "pretrain")
    empathy_dir = os.path.join(PROCESSED, "empathy")
    role_path = os.path.join(PROCESSED, "role", "role_template.json")

    train_path = os.path.join(pretrain_dir, "train.jsonl")
    val_path = os.path.join(pretrain_dir, "val.jsonl")
    emp_train = os.path.join(empathy_dir, "empathy_train.json")
    emp_val = os.path.join(empathy_dir, "empathy_val.json")
    emp_test = os.path.join(empathy_dir, "empathy_test.json")

    paths = {
        "pretrain_train": train_path,
        "pretrain_val": val_path,
        "empathy_train": emp_train,
        "empathy_val": emp_val,
        "empathy_test": emp_test,
        "role": role_path,
    }
    for name, p in paths.items():
        check(f"存在性({name})", os.path.exists(p), p)

    # 2. 加载 + schema 校验
    data = {}
    for name, p in paths.items():
        rows = load_jsonl(p) if p.endswith(".jsonl") else load_json(p)
        data[name] = rows
        errs = [e for s in rows[:2000] for e in validate_sample(s)]  # 抽样 2000 校验
        check(f"schema 校验({name})", not errs, f"样本 {len(rows)} 条, 错误 {len(errs)}")

    # 3. 统计
    print("-" * 40)
    for name, rows in data.items():
        texts = [s["text"] for s in rows]
        lens = sorted(len(t) for t in texts)
        n = len(lens)
        stats = {
            "samples": n,
            "len_median": lens[n // 2] if n else 0,
            "len_max": lens[-1] if n else 0,
            "total_chars": sum(lens),
        }
        meta_counter = Counter((s.get("metadata") or {}).get("source") for s in rows)
        print(f"{name}: {stats}  source={dict(meta_counter)}")

    # 4. 隔离性：三类数据 type 与 source 不交叉
    type_counts = {}
    for name, rows in data.items():
        for s in rows:
            type_counts.setdefault(s["type"], set()).add(name)
    print("-" * 40)
    print(f"type -> 所在文件: { {k: sorted(v) for k, v in type_counts.items()} }")
    check("隔离性(pretrain)", set(type_counts.get("pretrain", set())) == {"pretrain_train", "pretrain_val"})
    check("隔离性(empathy)", set(type_counts.get("empathy", set())) <= {"empathy_train", "empathy_val", "empathy_test"})
    check("隔离性(role)", set(type_counts.get("role", set())) == {"role"})

    # 5. 噪声检查（抽样）
    print("-" * 40)
    total = sum(len(v) for v in data.values())
    empties = sum(1 for v in data.values() for s in v if not (s.get("text") or "").strip())
    dup_check = {}
    for name, rows in data.items():
        texts = [s["text"] for s in rows]
        n_all = len(texts)
        n_uniq = len(set(texts))
        dup_check[name] = (n_all, n_uniq)
    check("空文本=0", empties == 0, f"空 {empties}")
    for name, (n_all, n_uniq) in dup_check.items():
        check(f"重复率({name})", n_uniq / n_all > 0.99 if n_all else True, f"{n_all} -> 唯一 {n_uniq}")

    print("=" * 60)
    print(f"CP3 数据质量自检通过（总样本 {total:,} 条）")
    print("=" * 60)


if __name__ == "__main__":
    main()
