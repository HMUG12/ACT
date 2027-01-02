"""数据重复审计（只读，不改数据集）：重复 id 与同题多产。

产出：
  - data/memore-d1/train/dup_audit.json
口径：
  - 重复 id：bulk_ok_*.jsonl 里 id 相同的行（历史 timeout 重跑导致）；
    以及这些行在回填后的 v2 里还存活多少（按 (user,assistant) 文本哈希回溯）。
  - 同题多产：同一 user 文本对应 >1 条样本（assistant 内容各不相同，故不是文本重复，
    而是同一任务多次生成的样本）；对自蒸馏/开源/CP5 分别统计。
用法：
  python scripts/train_d1/audit_duplicates.py
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/memore-d1/train"
TAGGED = TRAIN / "mini_sft_v2_all_tagged.jsonl"
DISTILL = ROOT / "data/memore-d1/distill"
OUT = TRAIN / "dup_audit.json"


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def key_of(row):
    m = row["messages"]
    u, a = m[0]["content"], m[1]["content"]
    return hashlib.sha1((u + "\n" + a).encode("utf-8")).hexdigest()


def main():
    rows = list(load_jsonl(TAGGED))
    text = [r for r in rows if isinstance(r["messages"][0]["content"], str)]
    dist = [r for r in text if (r.get("meta") or {}).get("dataset") == "self-distill"]

    # 1) bulk 源文件重复 id
    id_of_key = {}
    bulk = {}
    for p in sorted(DISTILL.glob("bulk_ok_*.jsonl")):
        model = p.stem[len("bulk_ok_"):]
        ids = Counter()
        for r in load_jsonl(p):
            ids[r["id"]] += 1
            id_of_key[key_of(r)] = r["id"]
        bulk[model] = {
            "rows": sum(ids.values()),
            "distinct_ids": len(ids),
            "dup_ids": sum(1 for v in ids.values() if v > 1),
            "rows_in_dup_ids": sum(v for v in ids.values() if v > 1),
        }

    # 2) 重复 id 在数据集里的存活（自蒸馏行）
    by_id = defaultdict(list)
    for r in dist:
        i = id_of_key.get(key_of(r))
        by_id[i].append(r)
    dup_surv = {i: v for i, v in by_id.items() if len(v) > 1}
    dup_surv_sub = Counter(v[0]["subtask"] for v in dup_surv.values())

    # 3) 同题多产
    by_prompt = defaultdict(list)
    for r in text:
        by_prompt[r["messages"][0]["content"]].append(r)
    groups = {p: v for p, v in by_prompt.items() if len(v) > 1}
    same_prompt_rows_src = Counter()
    for v in groups.values():
        for r in v:
            same_prompt_rows_src[(r.get("meta") or {}).get("source")] += 1
    identical_output = sum(
        1 for v in groups.values() if len({r["messages"][1]["content"] for r in v}) < len(v)
    )

    per_sub_dist = {
        st: {
            "rows": sum(1 for r in dist if r["subtask"] == st),
            "distinct_prompts": len({r["messages"][0]["content"] for r in dist if r["subtask"] == st}),
        }
        for st in sorted({r["subtask"] for r in dist})
    }

    audit = {
        "dataset_rows_all": len(rows),
        "dataset_rows_text": len(text),
        "distinct_prompts_text": len(by_prompt),
        "same_prompt_groups": len(groups),
        "same_prompt_rows": sum(len(v) for v in groups.values()),
        "same_prompt_groups_identical_output": identical_output,
        "same_prompt_rows_by_source": dict(same_prompt_rows_src),
        "self_distill": {
            "rows": len(dist),
            "distinct_prompts": len({r["messages"][0]["content"] for r in dist}),
            "per_subtask": per_sub_dist,
        },
        "bulk_dup_ids": bulk,
        "dup_ids_surviving": len(dup_surv),
        "dup_rows_surviving": sum(len(v) for v in dup_surv.values()),
        "dup_ids_surviving_by_subtask": dict(dup_surv_sub),
    }
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
