"""构建 Memore-D1 迷你首训数据集（CP4 冒烟档，~2000 条）。

组成：
  - 自建蒸馏 360 条（全量，中文，A/D/E，全部过渲染验证）
  - svg-sft-v1-clean 800 条（插画 400 + 动画 400，Apache/CC0/MIT 等宽松许可）
  - VisCode HTML offline 450 条（Apache-2.0，已剔除外链 CDN）
  - VisCode SVG 390 条（Apache-2.0，图表风格）

统一输出 {"messages":[...], "source":..., "license":..., "subtask":...}
过滤：单条 user+assistant 字符数 > 24000（约 >6K token）剔除，避免长尾拖慢冒烟。
"""
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/memore-d1/train/mini_sft_v1.jsonl"
SEED = 42
MAX_CHARS = 24000
rng = random.Random(SEED)


def load(p):
    with open(ROOT / p, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except Exception:
                    pass


def norm(r, source, license_, subtask):
    m = r.get("messages") or []
    if len(m) < 2:
        return None
    u, a = m[0].get("content", "").strip(), m[1].get("content", "").strip()
    if not u or not a or len(u) + len(a) > MAX_CHARS:
        return None
    return {"messages": [{"role": "user", "content": u},
                         {"role": "assistant", "content": a}],
            "source": source, "license": license_, "subtask": subtask}


def sample_pool(rows, n, pick_fn=None):
    if pick_fn:
        rows = [r for r in rows if pick_fn(r)]
    rng.shuffle(rows)
    return rows[:n]


def main():
    out = []
    # 1) 自建蒸馏（三家全部 ok 文件）
    for model in ["qwen4-35b-a3b", "qwen4-max", "deepseek-v4-pro"]:
        p = f"data/memore-d1/distill/bulk_ok_{model}.jsonl"
        for r in load(p):
            x = norm(r, "distill:" + model, "api-output", r.get("subtask", "distill"))
            if x:
                out.append(x)

    # 2) svg-sft-v1-clean：按子类分层抽样
    svg = list(load("data/memore-d1/svg-sft-v1-clean.jsonl"))
    for st, n in [("illustration", 400), ("animation", 400)]:
        pool = [r for r in svg if st in ((r.get("meta") or {}).get("subtask") or r.get("subtask") or "")]
        if len(pool) < n:  # 子类字段缺失时退化为随机
            pool = svg
        for r in sample_pool(pool, n):
            x = norm(r, "svg-sft-v1-clean", (r.get("meta") or {}).get("license", "see-data-card"), "A_" + st)
            if x:
                out.append(x)

    # 3) VisCode 离线 HTML / SVG
    for p, sub, n in [("data/memore-d1/viscode/viscode_html_offline.jsonl", "A_webui_page", 450),
                      ("data/memore-d1/viscode/viscode_svg.jsonl", "A_svg_chart", 390)]:
        pool = list(load(p))
        for r in sample_pool(pool, n):
            x = norm(r, "TIGER-Lab/VisCode-Multi-679K", "apache-2.0", sub)
            if x:
                out.append(x)

    rng.shuffle(out)
    # 去重
    seen, dedup = set(), []
    for x in out:
        k = (x["messages"][0]["content"][:300], x["messages"][1]["content"][:300])
        if k not in seen:
            seen.add(k)
            dedup.append(x)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for x in dedup:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("total:", len(dedup), "| sources:", dict(Counter(x["source"] for x in dedup)))
    print("subtasks:", dict(Counter(x["subtask"] for x in dedup)))
    chars = [len(x["messages"][0]["content"]) + len(x["messages"][1]["content"]) for x in dedup]
    print("chars p50/p90/max:", sorted(chars)[len(chars)//2], sorted(chars)[int(len(chars)*0.9)], max(chars))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
