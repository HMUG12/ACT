"""T4.3 共情评估集自动测试

两种评估口径（PD REAL-065 裁决：CP5 以生成式评估为准，标签似然为辅助参考）：
  1. 生成式评估（主，验收口径）：
     模型生成回复（"User: {prompt}\\nAssistant: " greedy 解码）→ 关键词匹配/
     情感词族判定回复共情质量 → 报告「共情回复率」+ 人工抽测样例（透明可审计）。
  2. 标签似然评分（辅，仅观察趋势，不作验收标准）：
     对每条样本对候选情绪标签计算 log P(label | prefix)，取最高者与 gold 比对，
     细类（39）/粗类（6）两口径报告准确率（原 CP4 口径）。

用法:
  # 管道自测（不加载模型，随机预测验证数据/统计流程）
  python scripts/eval_empathy.py --dry-run --limit 200

  # 真实评估（默认 both：生成式为主 + 标签似然辅助；加载 PA SFT 权重）
  python scripts/eval_empathy.py --ckpt-dir F:\\memora_data\\models\\memora_sft \\
      --mode both --limit 200

  # 仅生成式（快速）
  python scripts/eval_empathy.py --ckpt-dir ... --mode generative --limit 100
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from memora import MemoraModel  # noqa: E402

MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
DEFAULT_EVAL = os.path.join(MEMORA_DATA, "processed", "empathy", "eval", "empathy_eval.json")
DEFAULT_CKPT_DIR = os.path.join(MEMORA_DATA, "models", "memora_base")
COARSE_LABELS = ["positive", "sad", "anger", "fear", "surprise", "others"]

# ---- 生成式评估词表（PD REAL-065 ②：关键词匹配口径，显式可审计）----
# 共情表达关键词：回复含任一命中即判定为共情
EMPATHY_KEYWORDS = [
    "sorry", "apologize", "understand", "feel", "feeling", "must be", "must have",
    "hard", "difficult", "tough", "hope", "support", "here for", "okay", "ok,",
    "sad", "upset", "worried", "glad", "happy", "proud", "excited", "afraid",
    "scared", "angry", "frustrat", "that sounds", "i hear", "i get it",
    "you're not alone", "take care", "don't worry", "cheer up", "hang in there",
    "comfort", "relate", "i know how", "that must", "it's okay", "it is okay",
    "please don't", "i'm here", "im here", "sending",
]
# 消极回应：命中任一直接判定为不共情（覆盖共情词）
NEGATIVE_KEYWORDS = [
    "i don't care", "i dont care", "whatever", "shut up", "not my problem",
    "so what", "who cares", "i don't give", "i dont give", "leave me alone",
]
# 各粗类情绪词族：回复含与用户情绪同族词也计为共情信号
COARSE_EMOTION_WORDS = {
    "positive": ["glad", "happy", "proud", "excited", "great", "wonderful", "amazing", "congrat", "joy"],
    "sad": ["sad", "sorry", "unfortunate", "grief", "heartbroken", "upset", "tragic"],
    "anger": ["angry", "frustrat", "annoy", "mad", "furious", "rage"],
    "fear": ["afraid", "scared", "fear", "worried", "anxious", "terrified", "nervous"],
    "surprise": ["wow", "surpris", "unexpected", "amazed", "shocked", "incredible"],
    "others": [],
}


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(ckpt_dir: str, device: str, ckpt_name: str = "memora_base.pt") -> MemoraModel:
    """加载 PA 权重（config.json + checkpoint state_dict）。"""
    config_path = os.path.join(ckpt_dir, "config.json")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    model = MemoraModel(
        vocab_size=config["vocab_size"],
        dim=config["dim"],
        n_layers=config["n_layers"],
    )
    state = torch.load(os.path.join(ckpt_dir, ckpt_name), map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)
    model.to(device).eval()
    return model


def predict(model, tokenizer, prompt: str, candidates: list[str], device: str) -> str:
    """标签似然评分（批处理）：全部候选标签合并为一次前向，返回分数最高者。

    同一 prompt 的所有候选标签共享前缀，拼成 batch 一次 forward，避免逐候选串行前向。
    """
    prefix = f"User: {prompt}\nAssistant: "
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    seqs = [prefix_ids + tokenizer.encode(lab, add_special_tokens=False) for lab in candidates]
    max_len = max(len(s) for s in seqs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids)  # [B, max_len, V]
    log_probs = F.log_softmax(logits, dim=-1)

    best, best_score = candidates[0], float("-inf")
    base = len(prefix_ids) - 1  # logits[pos] 预测位置 pos+1 的 token
    for i, lab in enumerate(candidates):
        label_len = len(seqs[i]) - len(prefix_ids)
        sc = 0.0
        for j in range(label_len):
            sc += log_probs[i, base + j, seqs[i][len(prefix_ids) + j]].item()
        if sc > best_score:
            best, best_score = lab, sc
    return best


@torch.no_grad()
def generate_response(model, tokenizer, prompt: str, device: str, max_new_tokens: int = 48,
                      temperature: float = 0.0, top_p: float | None = None) -> str:
    """生成式评估：采样/greedy 解码生成共情回复。

    前缀 "User: {prompt}\\nAssistant: "（与数据 schema 的 text 拼接一致），
    逐 token 采样，遇 eos 或达 max_new_tokens 停止；返回生成部分文本。
    temperature=0 为 greedy（确定性，便于复现/交叉验证）；
    temperature>0 为温度采样（PD REAL-179 裁定①：temp 0.9 + top-p 0.95 nucleus）。
    """
    prefix = f"User: {prompt}\nAssistant: "
    prefix_len = len(tokenizer.encode(prefix, add_special_tokens=False))
    ids = torch.tensor([tokenizer.encode(prefix, add_special_tokens=False)],
                       dtype=torch.long, device=device)
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        logits = model(ids)[0, -1, :]  # [V]
        if temperature > 0:
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            if top_p is not None and top_p < 1.0:
                sorted_p, sorted_i = probs.sort(descending=True)
                cum = torch.cumsum(sorted_p, dim=0)
                keep = cum - sorted_p > top_p  # 剔除累积超阈的尾部
                sorted_p = sorted_p.clone()
                sorted_p[keep] = 0.0
                probs = probs.clone()
                probs[sorted_i] = sorted_p
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1).item())
        else:
            nxt = int(logits.argmax())
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
        if nxt == eos:
            break
    return tokenizer.decode(ids[0][prefix_len:], skip_special_tokens=True).strip()


@torch.no_grad()
def generate_batch_replies(model, tokenizer, prompts: list[str], device: str,
                           max_new_tokens: int = 48, batch_size: int = 16,
                           max_prefix_len: int = 48,
                           temperature: float = 0.0, top_p: float | None = None) -> list[str]:
    """批量生成式评估：一次处理 batch_size 条 prompt，提升 GPU 利用率。

    与 model.generate() 对齐（RAG 注入循环外预计算、逐样本 eos 停止）。

    pad 污染规避（REAL-068 风险点-1，两轮抽测定论）：
      SSM 无注意力掩码，任何位置的 pad token 都会被扫描污染状态——
      右填充（左 pad）一致率 83%，左对齐（右 pad）66% 反而更差。
      故采用「同长分组」：同组样本 prefix 长度完全相同、无 pad，
      与单条逐样本输入在数学上等价（一致性应达 100%）。
    """
    eos = tokenizer.eos_token_id
    prefix_ids = [
        tokenizer.encode(f"User: {p}\nAssistant: ", add_special_tokens=False)[-max_prefix_len:]
        for p in prompts
    ]
    # 按 prefix 长度分桶（同长组无 pad）
    buckets: dict[int, list[int]] = {}
    for i, ids in enumerate(prefix_ids):
        buckets.setdefault(len(ids), []).append(i)

    replies: list[str] = [""] * len(prompts)
    for length, idxs in buckets.items():
        for lo in range(0, len(idxs), batch_size):
            chunk = idxs[lo:lo + batch_size]
            input_ids = torch.tensor(
                [prefix_ids[i] for i in chunk], dtype=torch.long, device=device
            )
            full = model.generate(input_ids, max_new_tokens=max_new_tokens,
                                  temperature=temperature, top_p=top_p,
                                  eos_token_id=eos)
            for k, i in enumerate(chunk):
                gen = full[k][length:]
                replies[i] = tokenizer.decode(gen, skip_special_tokens=True).strip()
    return replies


def judge_empathy(reply: str, coarse: str) -> tuple[bool, str]:
    """关键词匹配判定回复共情质量（PD REAL-065 ②，规则显式可审计）。

    优先级：消极回应 → 直接判不共情；共情关键词命中 → 判共情；
    与用户情绪同族词命中 → 判共情；否则判无信号。
    """
    rl = reply.lower()
    neg = [k for k in NEGATIVE_KEYWORDS if k in rl]
    if neg:
        return False, f"negative:{neg[0]}"
    hits = [k for k in EMPATHY_KEYWORDS if k in rl]
    if hits:
        return True, f"kw:{len(hits)}"
    for w in COARSE_EMOTION_WORDS.get(coarse, []):
        if w in rl:
            return True, f"emotion-word:{w}"
    return False, "no-signal"


# ---- 反向判定（PD REAL-125 S1：重复模板 / 高碎片化 → 判不共情）----
REPEAT_TEMPLATE_MIN = 3   # 规范化核心句出现 ≥3 次判重复模板（跨样本完全一致）
FRAGMENT_STAR_MIN = 4     # 回复中动作星号 ≥4 判高碎片化（*...* 成对，4 个即 ≥2 组动作叙事）


def norm_core(reply: str) -> str:
    """规范化核心句：去 *...* 动作注释、小写、去标点、压缩空白。

    用于跨样本识别「核心句完全一致」的重复模板（如 "*Tobirama is very
    happy to hear...help you*" 类——无论 prompt 情绪一律输出同句，属模板
    化而非共情）。"""
    s = re.sub(r"\*.*?\*", " ", reply or "")
    s = re.sub(r"[^a-z0-9' ]+", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_highly_fragmented(reply: str) -> bool:
    """高碎片化：动作星号注释 ≥4 个（成对出现，4 个即 ≥2 组动作叙事拼接）。"""
    return (reply or "").count("*") >= FRAGMENT_STAR_MIN


def flag_repetitive_templates(gen_results: list[dict]) -> set[str]:
    """语料级重复模板标记：规范化核心句出现 ≥ REPEAT_TEMPLATE_MIN 次。"""
    counter = Counter(norm_core(r["reply"]) for r in gen_results)
    return {core for core, cnt in counter.items() if cnt >= REPEAT_TEMPLATE_MIN}


def apply_reverse_judgment(gen_results: list[dict]) -> int:
    """反向判定（PD REAL-125 S1）：重复模板 / 高碎片化 → 强制不共情。

    在词表判定之后执行：把「词命中但无真实共情」的模板化/碎片化回复扣为
    不共情，返回被扣减（原本判共情）的条数。"""
    rep_cores = flag_repetitive_templates(gen_results)
    reverse_cut = 0
    for r in gen_results:
        core = norm_core(r["reply"])
        if is_highly_fragmented(r["reply"]):
            if r["empathic"]:
                reverse_cut += 1
            r["empathic"] = False
            r["reason"] = "fragmented"
        elif core and core in rep_cores:
            if r["empathic"]:
                reverse_cut += 1
            r["empathic"] = False
            r["reason"] = "template-repeat"
    return reverse_cut


# ---- RA 模板话术剔除（PD REAL-171 裁定①：四类规则 → 真实关怀率）----
# ① 家族句级重复：同一家族词单条命中 ≥2 次判模板（sorry/glad 堆叠循环）
TEMPLATE_FAMILY = ["sorry", "glad", "happy", "great", "wonderful", "amazing", "proud", "hope"]
FAMILY_REPEAT_MIN = 2
# ② 完全重复子句 ≥2：分句规范化后完全相同的子句 ≥2
DUP_CLAUSE_MIN = 2
# ③ 规范化前缀家族 ≥3（语料级）：统一前缀（前 PREFIX_WORDS 词）跨样本 ≥3 次
PREFIX_WORDS = 4
PREFIX_FAMILY_MIN = 3
# ④ 无事件回响（弱信号，辅助）：prompt 含事件实体而回复 0 回响
EVENT_ENTITIES = ["dog", "cat", "pet", "car", "job", "work", "school", "boss",
                  "family", "friend", "wife", "husband", "kid", "child", "baby",
                  "exam", "interview", "trip", "wedding", "death"]
# 情绪背离（验收线 <10%）：正向/负向错位短语（仅对 positive / negative 粗类判定）
POS_BACKWARD = ["that's great", "that is great", "had a good time", "awesome",
                "that's awesome", "that is awesome", "i'm so happy for you",
                "im so happy for you", "congratulations"]
NEG_BACKWARD = NEGATIVE_KEYWORDS + ["so sad", "sorry to hear", "that's so sad",
                                    "that is so sad", "i'm sorry", "im sorry"]

_CLAUSE_STOP = {"i", "i'm", "im", "you", "you're", "youre", "it's", "its",
                "that", "that's", "the", "a", "an", "and", "so", "oh", "ohh",
                "aw", "aww", "ah", "to", "my", "me", "is", "am", "are", "was",
                "were", "very", "really", "just", "not", "no", "but"}


def split_clauses(reply: str) -> list[str]:
    """按 .!? 分句，返回非空子句。"""
    return [p for p in re.split(r"[.!?]+", reply or "") if p.strip()]


def norm_clause(clause: str) -> str:
    """子句规范化：小写、去标点、去停用词、压缩空白（RA 规则②用）。"""
    s = re.sub(r"[^a-z' ]+", " ", clause.lower())
    return " ".join(w for w in s.split() if w not in _CLAUSE_STOP)


def norm_prefix(reply: str) -> str:
    """规范化前缀（前 PREFIX_WORDS 词），RA 规则③（语料级前缀家族）用。"""
    words = norm_core(reply).split()
    return " ".join(words[:PREFIX_WORDS]) if words else ""


def count_family_hits(reply: str) -> list[str]:
    """命中 ≥FAMILY_REPEAT_MIN 次的家族词（RA 规则①：家族句级重复）。"""
    rl = reply.lower()
    return [w for w in TEMPLATE_FAMILY
            if len(re.findall(rf"\b{w}\b", rl)) >= FAMILY_REPEAT_MIN]


def event_echo(prompt: str, reply: str) -> tuple[bool, bool]:
    """返回 (prompt 含事件实体?, reply 含事件实体?)（RA 规则④弱信号）。"""
    pl, rl = prompt.lower(), reply.lower()
    p_has = any(re.search(rf"\b{e}\b", pl) for e in EVENT_ENTITIES)
    r_has = any(re.search(rf"\b{e}\b", rl) for e in EVENT_ENTITIES)
    return p_has, r_has


def emotion_deviation(reply: str, coarse: str) -> bool:
    """情绪背离（验收线 <10%）：positive→回复含消极错位词 / negative→回复含积极炫耀词。"""
    rl = reply.lower()
    if coarse == "positive":
        return any(k in rl for k in NEG_BACKWARD)
    if coarse in ("sad", "anger", "fear"):
        return any(k in rl for k in POS_BACKWARD)
    return False


def apply_template_filter(gen_results: list[dict]) -> dict:
    """RA 四类模板话术剔除（PD REAL-171 裁定①）：仅对原本判共情的回复执行。

    命中①家族重复 / ②重复子句 / ③前缀家族 → 判模板话术 → 不共情（reason
    置 tmpl-*）；④无事件回响为弱信号，仅复合到已命中 ①-③ 的 reason 标记。
    同时统计情绪背离（验收线 <10%）。返回 {'cut', 'families', 'noecho', 'deviation'}。
    """
    prefix_counter = Counter(norm_prefix(r["reply"]) for r in gen_results)
    cut = 0
    fam_counter: Counter = Counter()
    noecho = 0
    deviation = 0
    for r in gen_results:
        if r["empathic"]:
            fams = count_family_hits(r["reply"])
            clauses = [norm_clause(c) for c in split_clauses(r["reply"]) if c]
            dup = max(Counter(clauses).values(), default=0)
            pref = norm_prefix(r["reply"])
            pref_fam = bool(pref) and prefix_counter[pref] >= PREFIX_FAMILY_MIN
            p_has, r_has = event_echo(r["prompt"], r["reply"])
            no_echo = p_has and not r_has
            if no_echo:
                noecho += 1
            if fams or dup >= DUP_CLAUSE_MIN or pref_fam:
                r["empathic"] = False
                if fams:
                    r["reason"] = f"tmpl-family:{','.join(fams)}"
                    fam_counter.update(fams)
                elif dup >= DUP_CLAUSE_MIN:
                    r["reason"] = "tmpl-dup-clause"
                else:
                    r["reason"] = "tmpl-prefix"
                if no_echo:
                    r["reason"] += "+noecho"
                cut += 1
        if emotion_deviation(r["reply"], r.get("coarse", "others")):
            deviation += 1
    return {"cut": cut, "families": fam_counter, "noecho": noecho, "deviation": deviation}


def main():
    p = argparse.ArgumentParser(description="T4.3 共情评估集自动测试（生成式为主 + 标签似然辅助）")
    p.add_argument("--eval", default=DEFAULT_EVAL, help="评估集路径")
    p.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR, help="模型权重目录（含 config.json + checkpoint）")
    p.add_argument("--ckpt-name", default="memora_base.pt", help="checkpoint 文件名（SFT 用 memora_sft.pt）")
    p.add_argument("--mode", choices=["both", "generative", "likelihood"], default="both",
                   help="评估口径：generative=生成式（CP5 验收）；likelihood=标签似然（辅助）；both=两者")
    p.add_argument("--limit", type=int, default=0, help="仅评估前 N 条（0=全量）")
    p.add_argument("--offset", type=int, default=0, help="从第 offset 条开始评估（配合 --limit 切片）")
    p.add_argument("--max-new-tokens", type=int, default=48, help="生成式评估解码最大新 token 数")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="采样温度（0=greedy 默认；PD REAL-179 裁定①：0.9 温度采样取证）")
    p.add_argument("--top-p", type=float, default=None,
                   help="nucleus top-p（配合 --temperature>0，如 0.95；None 关闭）")
    p.add_argument("--num-sample", type=int, default=20,
                   help="报告内人工抽测样例条数（生成式评估，0=不输出样例）")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dry-run", action="store_true", help="不加载模型，随机预测验证管道")
    p.add_argument("--out", default=os.path.join(_ACT_DIR, "reports", "cp5_empathy_eval.md"))
    p.add_argument("--save-gen", default=None,
                   help="将生成式结果（gen_results，含 reply 字段）落盘 JSON，供 ai_flavor_metrics 消费")
    p.add_argument("--rejudge", default=None,
                   help="零生成重判：读取已有 gen_results JSON（含 reply/coarse），"
                        "以当前判定逻辑（词表 + 反向判定）重算共情率并出报告")
    args = p.parse_args()

    t0 = time.time()
    samples = json.loads(Path(args.eval).read_text(encoding="utf-8"))["samples"]
    if args.offset:
        samples = samples[args.offset:]
    if args.limit:
        samples = samples[: args.limit]
    fine_labels = sorted({s["emotion"] for s in samples})
    n = len(samples)
    print(f"评估集 {n} 条，细类 {len(fine_labels)} 类，mode={args.mode}")

    # ---- 零生成重判（PD REAL-125 S1：复用已有 gen_results，不加载模型）----
    if args.rejudge:
        gen_results = json.loads(Path(args.rejudge).read_text(encoding="utf-8"))
        n = len(gen_results)
        print(f"[rejudge] 读取 {args.rejudge}（{n} 条）→ 词表判定 + 反向判定重算")
        reason_counter: Counter = Counter()
        for r in gen_results:
            ok, reason = judge_empathy(r["reply"], r.get("coarse", "others"))
            r["empathic"] = ok
            r["reason"] = reason
            reason_counter[reason] += 1
        kw_empathy = sum(1 for r in gen_results if r["empathic"])
        reverse_cut = apply_reverse_judgment(gen_results)
        tmpl = apply_template_filter(gen_results)
        true_empathy = sum(1 for r in gen_results if r["empathic"])
        true_rate = true_empathy / n
        print(f"  词表口径: {kw_empathy}/{n}（{kw_empathy / n:.4f}）"
              f"→ 反向判定扣减 {reverse_cut} → RA 模板话术剔除 {tmpl['cut']} "
              f"→ 真实关怀率: {true_empathy}/{n}（{true_rate:.4f}）")
        print(f"  判定分布: {dict(Counter(r['reason'] for r in gen_results).most_common())}")
        print(f"  [RA] 模板家族占比 {tmpl['cut']}/{n}（{tmpl['cut'] / n:.4f}）"
              f"| 家族词 {dict(tmpl['families'].most_common())} | 无回响 {tmpl['noecho']}"
              f" | 情绪背离 {tmpl['deviation']}/{n}（{tmpl['deviation'] / n:.4f}）")

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# CP5 共情评估（T4.3 · 真实关怀率口径）\n",
            f"> 日期：{time.strftime('%Y-%m-%d %H:%M:%S')} ｜ 数据源：{args.rejudge}（{n} 条）\n",
            "> 判定口径（PD REAL-125 S1 + REAL-171 裁定①）：词表判定 → 反向判定（重复模板/"
            "高碎片化）→ RA 四类模板话术剔除 → 真实关怀率\n",
            "\n## 生成式真实关怀率（新口径，验收线 ≥40%）\n",
            f"- **{true_rate:.4f}**（{true_empathy}/{n} 条判定为真实关怀）\n",
            f"- 词表口径（剔除前）：{kw_empathy}/{n}（{kw_empathy / n:.4f}）\n",
            f"- 反向判定扣减：{reverse_cut} 条（重复模板 / 动作星号≥4 高碎片化）\n",
            f"- RA 模板话术剔除：{tmpl['cut']} 条（模板家族占比 {tmpl['cut'] / n:.4f}，验收线 <15%）\n",
            f"- 情绪背离：{tmpl['deviation']}/{n}（{tmpl['deviation'] / n:.4f}，验收线 <10%）\n",
            f"- 无事件回响（弱信号标记）：{tmpl['noecho']} 条\n",
        ]
        if args.num_sample:
            lines.append("\n## 人工抽测样例（供人工复核，判定可审计）\n")
            lines.append("| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |\n")
            lines.append("|---|---|---|---|---|---|\n")
            for r in gen_results[: args.num_sample]:
                pr = r["prompt"] if len(r["prompt"]) <= 60 else r["prompt"][:57] + "..."
                rp = r["reply"] if len(r["reply"]) <= 60 else r["reply"][:57] + "..."
                lines.append(f"| {r['id']} | {r['coarse']} | {pr} | {rp} | "
                             f"{'共情' if r['empathic'] else '不共情'} | {r['reason']} |\n")
        out.write_text("".join(lines), encoding="utf-8")
        print(f"报告已写入 {out} | 耗时 {round(time.time() - t0, 1)}s")
        return

    tokenizer = load_tokenizer()
    model = None
    if args.dry_run:
        print("[dry-run] 不加载模型权重，随机预测验证管道")
        rng = random.Random(0)

        def generate_fn(prompt, coarse):
            return rng.choice(["I'm so sorry to hear that.", "That sounds really hard.",
                               "Whatever.", "Really? That's surprising."])

        def predict_fn(prompt, candidates):
            return rng.choice(candidates)

    else:
        print(f"加载模型: {args.ckpt_dir} / {args.ckpt_name}")
        model = load_model(args.ckpt_dir, args.device, args.ckpt_name)

        def generate_fn(prompt, coarse):
            return generate_response(model, tokenizer, prompt, args.device,
                                     max_new_tokens=args.max_new_tokens,
                                     temperature=args.temperature, top_p=args.top_p)

        def predict_fn(prompt, candidates):
            return predict(model, tokenizer, prompt, candidates, args.device)

    # ---- 生成式评估（CP5 验收口径）----
    gen_results: list[dict] = []
    if args.mode in ("both", "generative"):
        print(f"\n[生成式评估] max_new_tokens={args.max_new_tokens}, "
              f"temperature={args.temperature}, top_p={args.top_p}")
        gen_ok = 0
        reason_counter: Counter = Counter()
        if args.dry_run:
            replies = [generate_fn(s["prompt"], s["coarse_emotion"]) for s in samples]
        else:
            replies = generate_batch_replies(
                model, tokenizer, [s["prompt"] for s in samples],
                args.device, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_p=args.top_p,
            )
        for i, s in enumerate(samples):
            reply = replies[i]
            ok, reason = judge_empathy(reply, s["coarse_emotion"])
            gen_ok += int(ok)
            reason_counter[reason] += 1
            gen_results.append({
                "id": s["id"], "prompt": s["prompt"],
                "coarse": s["coarse_emotion"], "reply": reply,
                "empathic": ok, "reason": reason,
            })
            if (i + 1) % 500 == 0:
                print(f"  进度 {i + 1}/{n}（当前共情率 {gen_ok / (i + 1):.3f}）")
        # 反向判定（PD REAL-125 S1）：重复模板 / 高碎片化 → 强制不共情
        kw_empathy = gen_ok  # 词表口径（反向判定前）
        reverse_cut = apply_reverse_judgment(gen_results)
        # RA 四类模板话术剔除（PD REAL-171 裁定①）：词命中 → 真实关怀率
        tmpl = apply_template_filter(gen_results)
        true_empathy = sum(1 for r in gen_results if r["empathic"])
        true_rate = true_empathy / n
        print(f"  反向判定扣减 {reverse_cut} 条（重复模板/动作星号≥4 高碎片化）")
        print(f"  RA 模板话术剔除 {tmpl['cut']} 条（模板家族占比 {tmpl['cut'] / n:.4f}）")
        print(f"  真实关怀率（新口径）= {true_rate:.4f}（{true_empathy}/{n}）"
              f"｜情绪背离 {tmpl['deviation']}（{tmpl['deviation'] / n:.4f}）")
        print(f"  判定分布: {dict(Counter(r['reason'] for r in gen_results).most_common())}")

    # ---- 标签似然评估（辅助口径，不作验收标准）----
    fine_acc = coarse_acc = None
    if args.mode in ("both", "likelihood"):
        print("\n[标签似然评估]（辅助口径，观察趋势）")
        fine_ok = coarse_ok = 0
        for i, s in enumerate(samples):
            gold_fine, gold_coarse = s["emotion"], s["coarse_emotion"]
            pred_fine = predict_fn(s["prompt"], fine_labels)
            pred_coarse = predict_fn(s["prompt"], COARSE_LABELS)
            fine_ok += int(pred_fine == gold_fine)
            coarse_ok += int(pred_coarse == gold_coarse)
            if (i + 1) % 500 == 0:
                print(f"  进度 {i + 1}/{n}")
        fine_acc = fine_ok / n
        coarse_acc = coarse_ok / n
        print(f"  细类（{len(fine_labels)} 类）: {fine_acc:.4f}  粗类（{len(COARSE_LABELS)} 类）: {coarse_acc:.4f}")

    print("=" * 60)
    if gen_results:
        print(f"真实关怀率（生成式，CP5 新验收口径 ≥40%）: {true_rate:.4f}")
    if coarse_acc is not None:
        print(f"情绪识别准确率（标签似然，辅助）: 细类 {fine_acc:.4f} / 粗类 {coarse_acc:.4f}")
    print("=" * 60)

    if not args.dry_run:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# CP5 共情评估（T4.3 自动测试，真实关怀率口径）\n",
            f"> 日期：{time.strftime('%Y-%m-%d %H:%M:%S')} ｜ 评估集：{args.eval}（{n} 条）\n",
            f"> 模型：{args.ckpt_dir} ｜ mode={args.mode}\n",
        ]
        if gen_results:
            lines += [
                "\n## 生成式真实关怀率（CP5 新验收口径，≥40%）\n",
                f"- **{true_rate:.4f}**（{true_empathy}/{n} 条判定为真实关怀）\n",
                f"- 词表口径（剔除前）：{kw_empathy}/{n}（{kw_empathy / n:.4f}）\n",
                f"- 反向判定扣减：{reverse_cut} 条（重复模板 / 动作星号≥4 高碎片化）\n",
                f"- RA 模板话术剔除：{tmpl['cut']} 条（模板家族占比 {tmpl['cut'] / n:.4f}，验收线 <15%）\n",
                f"- 情绪背离：{tmpl['deviation']}/{n}（{tmpl['deviation'] / n:.4f}，验收线 <10%）\n",
                f"- 无事件回响（弱信号标记）：{tmpl['noecho']} 条\n",
                "- 判定规则：词表判定 → 反向判定（S1）→ RA 四类模板话术剔除（REAL-171 裁定①）。\n",
            ]
            if args.num_sample:
                lines.append("\n## 人工抽测样例（供人工复核，判定可审计）\n")
                lines.append("| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |\n")
                lines.append("|---|---|---|---|---|---|\n")
                sample = gen_results[: args.num_sample]
                for r in sample:
                    pr = r["prompt"] if len(r["prompt"]) <= 60 else r["prompt"][:57] + "..."
                    rp = r["reply"] if len(r["reply"]) <= 60 else r["reply"][:57] + "..."
                    lines.append(f"| {r['id']} | {r['coarse']} | {pr} | {rp} | "
                                 f"{'共情' if r['empathic'] else '不共情'} | {r['reason']} |\n")
        if coarse_acc is not None:
            lines += [
                "\n## 标签似然准确率（辅助口径，不作验收标准）\n",
                f"- 细类（{len(fine_labels)} 类）：**{fine_acc:.4f}**\n",
                f"- 粗类（{len(COARSE_LABELS)} 类）：**{coarse_acc:.4f}**\n",
                "- 注：PD REAL-065 裁决，该口径与 SFT 生成回复目标错配，仅观察趋势。\n",
            ]
        out.write_text("".join(lines), encoding="utf-8")
        print(f"报告已写入 {out}")
        if args.save_gen and gen_results:
            Path(args.save_gen).write_text(
                json.dumps(gen_results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"gen_results 已落盘 {args.save_gen}（{len(gen_results)} 条）")
    print(f"耗时 {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
