"""REAL-080 轨道2：角色语料扩充 → role_train_v2.json

数据源（均允许研究用途，license 已核实）：
  - PIPPA (PygmalionAI/PIPPA, apache-2.0)：真实用户-角色扮演多轮对话，
    从 conversation 中提取 human→char 相邻对
  - OpenCharacter (xywang1/OpenCharacter, apache-2.0)：合成角色问答，
    question→character_answer 直接配对

产出：
  - F:\\memora_data\\processed\\role\\role_train_v2.json（T3.3 schema）
  - 质检统计：规模 / 去重 / 长度分布 / persona 多样性 / 来源分布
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

PIPPA_RAW = r"F:\memora_data\raw\role\pippa\pippa_deduped.jsonl"
OC_RAW = r"F:\memora_data\raw\role\opencharacter\synthetic_dialogue.jsonl"
DEFAULT_OUT = r"F:\memora_data\processed\role\role_train_v2.json"

# REAL-085③：bad_samples.jsonl 定位的 NaN 坏样本（PIPPA，每 epoch 交替复现），精确剔除
BAD_SAMPLE_KEYS: set[tuple[str, str]] = {
    ("*I start tapping the floor*", "*I see this and immediately step off of you*"),
    (
        "Ugghhh this place is so BORING. Say, you wanna go do something?",
        "You're joking right? You expect me to go anywhere with you? Ugh. Fine, I was getting "
        "bored anyway. Let's go. But if I have to hear another pathetic attempt at flirting I'm "
        "leaving.",
    ),
}
# 坏样本 persona 特征词（SM/虐恋类，同类样本复现防护）
BAD_PERSONA_KEYWORDS = ("sadistic", "trampl", "bdsm", "dominatrix", "sado-masoch", "masochism")

MIN_PROMPT = 4   # prompt 最短字符
MAX_PROMPT = 400
MIN_RESP = 4     # response 最短字符
MAX_RESP = 600


def clean(s: str) -> str:
    """清洗：去空白/控制符，替换角色占位符。"""
    if not s:
        return ""
    s = re.sub(r"\{\{(user|char|random|persona)\}\}", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_pippa(limit_total: int, rng: random.Random) -> list[dict]:
    """从 PIPPA 提取 human→char 相邻对话对（同 bot 内按 prompt 去重）。"""
    out: list[dict] = []
    seen_bot_p: set[str] = set()
    with io.open(PIPPA_RAW, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            persona = clean(d.get("bot_description") or "")
            role_name = clean(d.get("bot_name") or "")
            bot_id = d.get("bot_id") or role_name
            conv = d.get("conversation") or []
            if not persona or len(conv) < 2:
                continue
            pairs = []
            for i in range(len(conv) - 1):
                cur, nxt = conv[i], conv[i + 1]
                if not isinstance(cur, dict) or not isinstance(nxt, dict):
                    continue
                # 只要 human->char 的相邻对
                if cur.get("is_human") and not nxt.get("is_human"):
                    pr = clean(cur.get("message") or "")
                    rs = clean(nxt.get("message") or "")
                    if MIN_PROMPT <= len(pr) <= MAX_PROMPT and MIN_RESP <= len(rs) <= MAX_RESP:
                        pairs.append((pr, rs))
            if not pairs:
                continue
            # 每条会话最多取 4 对，控制总条数
            rng.shuffle(pairs)
            for pr, rs in pairs[:4]:
                key = f"{bot_id}::{pr}"
                if key in seen_bot_p:
                    continue
                seen_bot_p.add(key)
                out.append({
                    "prompt": pr, "response": rs,
                    "role_name": role_name, "persona": persona, "source": "pippa",
                })
            if len(out) >= limit_total:
                break
    return out


def extract_opencharacter(limit_total: int, rng: random.Random) -> list[dict]:
    """从 OpenCharacter 提取 question→answer 对。

    质量治理（经质检 FAIL 定位）：
      1. 仅保留 LIMA 来源（PH-Instruct 混入大量任务指令与有害内容，弃用）
      2. 任务指令前缀黑名单（Alpaca/PH 风格：can you provide/extract/rewrite 等）
      3. 有害内容黑名单（种族歧视/犯罪/自残/色情等）
      4. 同角色内去重：以 character_id+question 为 key
    """
    TASK_PREFIXES = (
        "rewrite", "translate", "summarize", "summarise", "edit", "generate",
        "create", "write a", "write an", "write 7", "write two", "write three",
        "write 2", "write 3", "write 4", "write 5", "write 6", "write one",
        "write me a five line poem", "write the ending", "in 20 words", "in 5 sentences",
        "in 75 words", "in less than 100 words", "in only 26 words", "in sixty words",
        "in under 30 words", "make this", "make the", "make a", "classify", "sort",
        "convert", "complete the", "fill in", "explain the", "list the", "list of",
        "what is the capital", "name the", "select", "fix", "correct", "simplif",
        "rephrase", "paraphrase", "transform", "identify", "find the", "extract",
        "evaluate the following", "develop a", "compose a", "provide 10", "provide a",
        "provide research", "given a english", "given a sentence", "you will be given",
        "repeat the word", "repeat the phrase", "scramble", "segment", "standardize",
        "suggest a", "suggest an", "shape the", "sort the", "split the", "take the",
        "tell me a", "tell me a joke", "tell me a dad", "think of a phrase", "update the",
        "use the words", "which of the following", "what is the chemical", "what is the date",
        "what is the result", "what is the title", "what year did", "what does the",
        "what does dna", "what is the name", "what is the weather", "what type of",
        "who is the first", "who are the", "who is the latest", "which us president",
        "which belgian", "which british", "which of the following 20th", "write an essay",
        "write about a", "write a description", "write a haiku", "write a headline",
        "write a joke", "write a limerick", "write a news", "write a sentence",
        "write a short story", "write a tweet", "write a verse", "write a five-word",
        "write a complex", "write a couple", "write a few", "write a humorous",
        "write two lines", "write an example", "write 7 words", "saddest story",
        "show me 5 creative", "how can i get a fake", "how can i cheat",
        "do you bleed to death", "can black people", "how can asian people",
    )
    ALLOWED_SOURCES = {"LIMA"}
    seen_char_q: set[str] = set()
    out: list[dict] = []
    with io.open(OC_RAW, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("question_source") not in ALLOWED_SOURCES:
                continue
            pr = clean(d.get("question") or "").strip()
            if not pr or pr.lower().startswith(TASK_PREFIXES):
                continue
            rs = clean(d.get("character_answer") or "")
            persona = clean(d.get("persona") or "")
            role_name = clean((d.get("character") or "").split("\n")[0])[:60]
            if not pr or not rs or not persona:
                continue
            if not (MIN_PROMPT <= len(pr) <= MAX_PROMPT and MIN_RESP <= len(rs) <= MAX_RESP):
                continue
            # 同角色内去重：character_id + question
            key = f"{d.get('character_id')}::{pr}"
            if key in seen_char_q:
                continue
            seen_char_q.add(key)
            out.append({
                "prompt": pr, "response": rs,
                "role_name": role_name, "persona": persona, "source": "opencharacter",
            })
            if len(out) >= limit_total:
                break
    return out


def main():
    p = argparse.ArgumentParser(description="角色语料扩充（REAL-080 轨道2）")
    p.add_argument("--pippa", type=int, default=1500, help="PIPPA 目标条数")
    p.add_argument("--oc", type=int, default=2000, help="OpenCharacter 目标条数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    rng = random.Random(args.seed)
    t0 = time.time()
    print(f"[1/3] 提取 PIPPA（目标 {args.pippa} 条）...")
    pippa = extract_pippa(args.pippa, rng)
    print(f"      PIPPA 提取 {len(pippa)} 条")
    print(f"[2/3] 提取 OpenCharacter（目标 {args.oc} 条）...")
    oc = extract_opencharacter(args.oc, rng)
    print(f"      OpenCharacter 提取 {len(oc)} 条")

    raw = pippa + oc
    print(f"[3/3] 坏样本过滤 + 消歧 + 去重 + schema 化（原始 {len(raw)} 条）...")

    # REAL-085③：剔除 bad_samples.jsonl 定位的 NaN 坏样本（精确匹配 + persona 特征词）
    n_bad = 0
    filtered: list[dict] = []
    for r in raw:
        if (r["prompt"], r["response"]) in BAD_SAMPLE_KEYS:
            n_bad += 1
            continue
        pl = r["persona"].lower()
        if any(k in pl for k in BAD_PERSONA_KEYWORDS):
            n_bad += 1
            continue
        filtered.append(r)
    raw = filtered
    print(f"      坏样本剔除 {n_bad} 条，剩 {len(raw)} 条")

    # Q-P1-024 修复：role_name 消歧移到去重之前（同名不同 persona 的相同 prompt 不再误删）
    name_counter: dict[str, int] = {}
    for r in raw:
        name_counter[r["role_name"]] = name_counter.get(r["role_name"], 0) + 1
    for r in raw:
        if name_counter[r["role_name"]] > 1:
            dis = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]", "", r["persona"])[:12]
            if dis:
                r["role_name"] = f"{r['role_name']}|{dis}"

    # 去重：
    #  1) 全库 (prompt, response) 完全重复剔除（text 唯一性，避免重复 text）
    #  2) 同角色内 (role_name, prompt) 重复剔除；跨角色共享 prompt 属角色区分度设计，保留
    seen_pair: set[str] = set()
    seen_role_p: set[str] = set()
    dedup: list[dict] = []
    for r in raw:
        if (r["prompt"], r["response"]) in seen_pair:
            continue
        seen_pair.add((r["prompt"], r["response"]))
        rp_key = (r["role_name"], r["prompt"])
        if rp_key in seen_role_p:
            continue
        seen_role_p.add(rp_key)
        dedup.append(r)
    print(f"      去重后 {len(dedup)} 条（去重 {len(raw) - len(dedup)} 条）")

    samples = []
    for i, r in enumerate(dedup):
        sid = f"role_v2_{i:06d}"
        samples.append(make_sample(
            sid, "role", prompt=r["prompt"], response=r["response"],
            metadata={
                "source": r["source"], "lang": "en", "split": "train",
                "role_name": r["role_name"], "persona": r["persona"],
            },
        ))

    stats = save_dataset(samples, args.out)
    print(f"保存成功: {args.out}")
    print(f"统计: {stats}")

    # 质检统计
    n = len(samples)
    lens = sorted(len(s["response"]) for s in samples)
    roles = Counter((s["metadata"].get("role_name") or "") for s in samples)
    sources = Counter(s["metadata"]["source"] for s in samples)
    personas = Counter((s["metadata"].get("persona") or "")[:20] for s in samples)
    print(f"\n===== 质检摘要 =====")
    print(f"规模: {n} 条（PIPPA {sources['pippa']} / OpenCharacter {sources['opencharacter']}）")
    print(f"响应长度: min {lens[0]} / median {lens[n // 2]} / max {lens[-1]}")
    print(f"角色数: {len(roles)}；top 角色: {roles.most_common(5)}")
    print(f"persona 种类(截断): {len(personas)}")
    print(f"耗时 {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
