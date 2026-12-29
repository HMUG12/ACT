"""角色扮演 SFT（CP5 后段 / 阶段三）：消费 T3.3 role 数据

任务来源：REAL-070 / REAL-071（PD 阶段三统一开工令）PA 分工——
用共情 SFT 权重（memora_sft.pt）启动角色扮演 SFT，让模型学会「按 persona 用各角色
独特的共情方式说话」，从根源上打破共情 SFT 的模板化/讨好人设（Q-P1-022 + 去 AI 味）。

与共情 SFT（sft_empathy.py）的关键差异：
  1. 数据：role_template.json（100 条 / 20 角色 / 中文），每条含 metadata.role_name
     与 metadata.persona（各角色独特人设与共情方式）。
  2. persona 注入：prompt 前缀加「[角色设定] 你是「{role_name}」：{persona}」，
     使模型显式以 persona 为条件生成对应角色风格的回复（REAL-071 ② 要求）。
  3. 初始权重：从 memora_sft.pt（共情 SFT 后）加载，继续训练（不从头）。
  4. 学习率：1e-5（数据仅 100 条，进一步降低防过拟合/灾难性遗忘）。
  5. use_rag=False：与共情 SFT 一致，聚焦 persona 风格学习（RAG 非本阶段重点）。

用法（自测）:
  python scripts/sft_role.py --steps 8 --accum 4 --batch 2 --max-seq 256 \
      --limit 100 --save-every 0

用法（正式）:
  python scripts/sft_role.py --steps 300 --accum 8 --batch 2 --max-seq 256 \
      --use-bf16 --seed 42 --save-every 100 --max-minutes 180
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
sys.path.insert(0, os.path.dirname(__file__))  # data_schema.py 与脚本同目录

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from memora import MemoraModel  # noqa: E402
from data_schema import USER_PREFIX, ASSISTANT_PREFIX  # noqa: E402

# 复用 eval_empathy 的 RA 模板规则（PD #REAL-171 裁定①）→ 保证训练侧 unlikelihood
# 惩罚与评估侧模板话术剔除「同口径」，避免训练/评估规则漂移（RA 复核点）。
from eval_empathy import (  # noqa: E402
    TEMPLATE_FAMILY, FAMILY_REPEAT_MIN, DUP_CLAUSE_MIN,
    split_clauses, norm_clause, count_family_hits,
)

GB = 1024**3
MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
DEFAULT_TRAIN = os.path.join(MEMORA_DATA, "processed", "role", "role_template.json")
DEFAULT_INIT = os.path.join(MEMORA_DATA, "models", "memora_sft", "memora_sft.pt")
DEFAULT_OUT = os.path.join(MEMORA_DATA, "models", "memora_role")

# persona 注入模板（推理/评估时须复用同一格式，见 eval_empathy.py 后续扩展）
PERSONA_TEMPLATE = "[角色设定] 你是「{role_name}」：{persona}\n"
# 情绪标签注入模板（诊断实验 #REAL-093②：用简单条件替代复杂 persona）
EMOTION_TEMPLATE = "<emotion:{emotion}>"

# ---- unlikelihood 模板惩罚（PD #REAL-171 裁定①-2 / #COD-018 Phase1② / #REAL-176 扩展）----
# 训练侧对「模板话术句」加负信号（压低概率），与评估侧 RA 规则同口径。
# 仅纳入可在单样本内可靠计算的强信号，且全部「重复门控」：
#   ① 家族句级重复：同一家族词（sorry/glad/...）单条 response 命中 ≥2 次；
#   ② 规范化完全重复子句 ≥2；
#   ③ 前缀家族（训练侧近似）：高频模板句首在同一 response 内出现 ≥2 次；
#   ④ 废话家族（#REAL-176 裁定①）：PIPPA 自述式废话前缀（i am not / i am a
#      bit of / i am just）单条 response 命中 ≥3 次（阈值高于①②③，防误伤）。
# 注：RA 规则③（语料级前缀家族 ≥3）与④（无事件回响弱信号）属评估侧口径，
#     单样本训练无法复用，不纳入（见 #REAL-172 变更说明）。
TEMPLATE_PREFIXES = [
    "i'm sorry to hear", "im sorry to hear", "i'm so sorry", "im so sorry",
    "i'm sorry", "im sorry", "i apologize", "i'm glad", "im glad",
    "i'm happy", "im happy", "i'm here for you", "i'm here if you",
    "that sounds", "it sounds like", "you must feel", "i can't imagine",
    "that must be", "i understand", "i know how you feel",
]
# 废话家族前缀（#REAL-176 裁定① / #COD-025 ①）：PIPPA 自述式废话形态。
# 与 sorry/glad 家族不同，这些前缀（I am ... 自指）在日常表达中更常见，故
# 重复门控阈值提高到 GARBAGE_FAMILY_MIN=3，避免误伤「I am not sure I should
# be...」类单次真实语义句（#REAL-176 防误伤要求）。
GARBAGE_PREFIXES = ["i am not", "i am a bit of", "i am just"]
GARBAGE_FAMILY_MIN = 3


def detect_template_sentences(response: str) -> list[str]:
    """返回 response 中判定为「模板话术」的句子原文列表（供 unlikelihood 惩罚其 token）。

    口径复用 eval_empathy 的 RA 规则①② + ③训练侧近似 + ④废话家族（#REAL-176），
    且全部重复门控（①②③ ≥2 次、④废话家族 ≥3 次），避免误伤单次出现的真实
    sorry/glad 关怀表达与「I am not sure I should be...」类真实语义句。
    """
    clauses = split_clauses(response)
    if not clauses:
        return []
    fam_hits = set(count_family_hits(response))  # 家族词在整条 response 命中 ≥2 次
    normed = [norm_clause(c) for c in clauses]
    dup_norms = {n for n, cnt in Counter(normed).items() if n and cnt >= DUP_CLAUSE_MIN}
    # ③ 前缀重复门控：同一前缀在单条 response 内出现 ≥2 次才判模板
    pref_of = []
    for c in clauses:
        cl = c.strip().lower()
        for p in TEMPLATE_PREFIXES:
            if cl.startswith(p):
                pref_of.append(p)
                break
    rep_prefs = {p for p, cnt in Counter(pref_of).items() if cnt >= 2}
    # ④ 废话家族门控（#REAL-176 裁定①）：PIPPA 自述式废话前缀
    #    （i am not / i am a bit of / i am just）单条 response 内命中 ≥GARBAGE_FAMILY_MIN
    #    次才判模板；阈值高于 sorry/glad 家族，防误伤真实语义句。
    garbage_on = sum(
        1 for c in clauses if any(c.strip().lower().startswith(p) for p in GARBAGE_PREFIXES)
    ) >= GARBAGE_FAMILY_MIN
    tmpl = []
    for c in clauses:
        c_lower = c.strip().lower()
        words = c_lower.split()
        fam = any(w in words for w in fam_hits)
        dup = norm_clause(c) in dup_norms
        pref = any(c_lower.startswith(p) and p in rep_prefs for p in TEMPLATE_PREFIXES)
        garbage = garbage_on and any(c_lower.startswith(p) for p in GARBAGE_PREFIXES)
        if fam or dup or pref or garbage:
            tmpl.append(c.strip())
    return tmpl


def _find_subseqs(seq: list[int], sub: list[int]) -> list[tuple[int, int]]:
    """在 seq 中查找 sub 的所有非重叠连续子序列 span，返回 [(start, end), ...]。

    #RA-023 改进项①：原 _find_subseq 仅返回首处 span，导致重复同一模板句只惩罚
    首处 token（sorry×3 只标 1/3 处）；改为循环匹配覆盖所有出现处。
    """
    n, m = len(seq), len(sub)
    spans: list[tuple[int, int]] = []
    if m == 0 or m > n:
        return spans
    i = 0
    while i <= n - m:
        if seq[i:i + m] == sub:
            spans.append((i, i + m))
            i += m  # 跳过已匹配区间，避免重叠
        else:
            i += 1
    return spans


def _template_token_mask(response: str, tokenizer, resp_ids: list[int]) -> list[int]:
    """返回与 resp_ids 等长的 0/1 掩码：模板话术句 token = 1（unlikelihood 惩罚位）。"""
    mask = [0] * len(resp_ids)
    for sent in detect_template_sentences(response):
        sent_ids = tokenizer.encode(sent, add_special_tokens=False)
        for s, e in _find_subseqs(resp_ids, sent_ids):
            for i in range(s, e):
                mask[i] = 1
    return mask


def unlikelihood_loss(shift_logits: torch.Tensor, shift_labels: torch.Tensor,
                      shift_ul_mask: torch.Tensor) -> torch.Tensor:
    """模板 token 的 unlikelihood 惩罚：-log(1 - p(label))，仅对 ul_mask=1 且 label≠-100 的位置。

    数值稳定：clamp log_p ≤ -1e-7（即 p ≤ 1 - 1e-7），避免模型对模板 token 已高置信
    时 -log(1-p) → +inf 爆表；无有效位置时返回 0。
    """
    valid = (shift_ul_mask > 0) & (shift_labels != -100)
    if not valid.any():
        return torch.zeros((), device=shift_logits.device, dtype=torch.float32)
    # fp32 内部计算：避免 bf16 下 exp(log_p)→1 导致 -log(1-p)→+inf 的数值不稳
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    token_logp = log_probs.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp.clamp(max=-1e-7)
    ul = -torch.log1p(-torch.exp(token_logp))
    ul = ul * valid.float()
    return ul.sum() / valid.sum().clamp(min=1)


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_samples(path: str, limit: int = 0, seed: int = 42) -> list[dict]:
    """加载角色样本并固定 seed 打乱。limit>0 时只取前 N 条（自测）。

    #REAL-134 点1：兼容两种格式——顶层 JSON 数组（empathy_gold_mix_v5.json）
    或 {"samples": [...]}（role_template.json）。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = data if isinstance(data, list) else data["samples"]
    if limit:
        samples = samples[:limit]
    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples


def encode_sample(sample: dict, tokenizer, max_seq: int, persona_position: str = "prefix", emotion_mode: bool = False) -> tuple[list[int], list[int], list[int] | None, list[int]]:
    """编码为 (input_ids, labels, persona_ids)；labels 对 persona+prompt 部分填 -100（response-only loss）。

    persona 注入位置（--persona-position）：
      prefix：persona 置于 prompt 最前（默认）；
      suffix：persona 置于 prompt 末尾、Assistant: 之前（离生成点最近，验证 SSM 长程衰减）。

    persona_ids：persona 文本的独立 token ids（PD #REAL-095 显式条件注入用），
    供 model.forward_train(persona_ids=...) 编码条件向量 p；emotion_mode 或无 persona 时为 None。
    """
    meta = sample.get("metadata") or {}
    if emotion_mode:
        cond_text = EMOTION_TEMPLATE.format(emotion=meta.get("emotion", "")) if meta.get("emotion") else ""
        persona_ids = None
    else:
        # #REAL-134 点1：兼容顶层 role_name/persona（empathy_gold_mix_v5.json）与 metadata 嵌套
        role_name = meta.get("role_name", "") or sample.get("role_name", "")
        persona = meta.get("persona", "") or sample.get("persona", "")
        cond_text = PERSONA_TEMPLATE.format(role_name=role_name, persona=persona) if role_name else ""
        persona_ids = tokenizer.encode(cond_text, add_special_tokens=False) if cond_text else None

    if persona_position == "suffix":
        prompt_text = f"{USER_PREFIX}{sample['prompt']}\n{cond_text}{ASSISTANT_PREFIX}"
    else:
        prompt_text = f"{cond_text}{USER_PREFIX}{sample['prompt']}\n{ASSISTANT_PREFIX}"
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    resp_ids = tokenizer.encode(sample["response"], add_special_tokens=False)

    full = prompt_ids + resp_ids
    labels = [-100] * len(prompt_ids) + resp_ids
    # unlikelihood 模板惩罚掩码：与 full 对齐，prompt 部分恒 0，仅 response 模板句 token = 1
    ul_mask = [0] * len(prompt_ids) + _template_token_mask(sample["response"], tokenizer, resp_ids)
    if persona_ids is not None:
        persona_ids = persona_ids[:max_seq]
    # role 样本为短中文（persona+prompt+response 通常 < 200 token），max_seq=256 一般不会截断
    return full[:max_seq], labels[:max_seq], persona_ids, ul_mask[:max_seq]


def collate(batch: list[tuple[list[int], list[int], list[int] | None, list[int]]], tokenizer, max_seq: int):
    """把一批 (ids, labels, persona_ids, ul_mask) 右填充为
    (input_ids, labels, persona_ids, ul_mask, has_persona)。

    padding 部分 labels=-100；persona_ids 无有效值时整行填 pad_id 且 has_persona=False；
    ul_mask 为 unlikelihood 模板惩罚掩码（float32，默认 0）。
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    b = len(batch)
    input_ids = torch.full((b, max_seq), pad_id, dtype=torch.long)
    labels = torch.full((b, max_seq), -100, dtype=torch.long)
    persona_ids = torch.full((b, max_seq), pad_id, dtype=torch.long)
    ul_mask = torch.zeros((b, max_seq), dtype=torch.float32)
    has_persona = False
    for i, (ids, labs, pids, ul) in enumerate(batch):
        l = len(ids)
        input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
        labels[i, :l] = torch.tensor(labs, dtype=torch.long)
        if pids is not None:
            has_persona = True
            lp = len(pids)
            persona_ids[i, :lp] = torch.tensor(pids, dtype=torch.long)
        if ul:
            ul_mask[i, :len(ul)] = torch.tensor(ul, dtype=torch.float32)
    return input_ids, labels, persona_ids, ul_mask, has_persona


def build_model(vocab_size: int, dim: int, n_layers: int, pad_token_id: int | None = None) -> MemoraModel:
    return MemoraModel(vocab_size=vocab_size, dim=dim, n_layers=n_layers, pad_token_id=pad_token_id)


def main():
    p = argparse.ArgumentParser(description="角色扮演 SFT（CP5 后段 / 阶段三）")
    p.add_argument("--steps", type=int, default=300, help="micro-batch 步数（每 accum 步一次 optimizer 更新）")
    p.add_argument("--accum", type=int, default=8, help="梯度累积步数")
    p.add_argument("--batch", type=int, default=2, help="每步 batch size")
    p.add_argument("--max-seq", type=int, default=256, help="序列长度上限")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--use-8bit-adam", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-fp16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                   help="逐 block 梯度检查点（默认开启，控制 12 层激活显存）")
    p.add_argument("--data-path", default=DEFAULT_TRAIN)
    p.add_argument("--persona-position", choices=["prefix", "suffix"], default="prefix",
                   help="persona 注入位置：prefix=prompt 最前（默认），suffix=prompt 末尾/生成点最近")
    p.add_argument("--emotion-mode", action="store_true",
                   help="诊断实验：用 <emotion:标签> 替代 persona 前缀（数据需含 metadata.emotion）")
    p.add_argument("--resume-from", "--init-ckpt", dest="init_ckpt", default=DEFAULT_INIT,
                   help="共情 SFT 权重（角色 SFT 初始起点；--resume-from 为 PD 指令用名）")
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 条样本（自测，0=全量）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=100, help="每 N 个 optimizer step 保存（0=仅最终保存）")
    p.add_argument("--resume", action="store_true", help="从 out-dir/memora_role.pt 恢复权重续训")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--aux-weight", type=float, default=0.01)
    p.add_argument("--ul-weight", type=float, default=1.0,
                   help="unlikelihood 模板惩罚权重（#REAL-171 裁定①-2）；0=关闭")
    p.add_argument("--early-stop-patience", type=int, default=0,
                   help="loss 平台早停：连续 N 个 optimizer step 无改善则停（0=关闭）")
    p.add_argument("--early-stop-min-delta", type=float, default=0.01,
                   help="早停判定：loss 改善 < 该值视为平台")
    p.add_argument("--max-minutes", type=float, default=0.0, help="墙钟限时（分钟），>0 时到点保存并优雅退出")
    args = p.parse_args()

    print("=" * 60)
    print("角色扮演 SFT（CP5 后段 / 阶段三）")
    print("=" * 60)

    print("[1/5] 加载 tokenizer ...")
    tok = load_tokenizer()
    vocab = tok.vocab_size
    print(f"  vocab_size = {vocab}, pad = {tok.pad_token_id}, eos = {tok.eos_token_id}")

    print(f"[2/5] 加载角色数据 {args.data_path} ...")
    samples = load_samples(args.data_path, limit=args.limit, seed=args.seed)
    print(f"  训练样本 = {len(samples)} 条（shuffle seed={args.seed}）")
    if not samples:
        raise SystemExit("错误：角色训练数据为空")

    print(f"[3/5] 构建 MemoraModel（dim={args.dim}, layers={args.layers}）...")
    torch.manual_seed(args.seed)
    model = build_model(vocab, args.dim, args.layers, tok.pad_token_id)
    total = sum(p.numel() for p in model.parameters())
    print(f"  参数量 = {total:,} ({total / 1e6:.2f}M)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loss_log_path = out / "loss_log.jsonl"

    start_opt_step = 0
    ckpt_state = None
    if args.resume:
        ckpt = out / "memora_role.pt"
        if ckpt.exists():
            ckpt_state = torch.load(ckpt, map_location="cpu")
            _missing, _unexp = model.load_state_dict(ckpt_state["model"], strict=False)
            if _missing:
                print(f"  [resume] 注意：checkpoint 缺少 {len(_missing)} 个新参数（保留当前初始化）")
            start_opt_step = ckpt_state.get("opt_step", 0)
            print(f"  [resume] 已从 {ckpt} 恢复（opt_step={start_opt_step}）")
        else:
            raise SystemExit(f"错误：--resume 但 checkpoint 不存在 {ckpt}")
    else:
        # 首次训练：从共情 SFT 权重初始化（仅 model state_dict，optimizer 从零）
        init = torch.load(args.init_ckpt, map_location="cpu")
        if isinstance(init, dict) and "model" in init:
            _missing, _unexp = model.load_state_dict(init["model"], strict=False)
            init_step = init.get("opt_step", "N/A")
        else:
            _missing, _unexp = model.load_state_dict(init, strict=False)
            init_step = "N/A"
        if _missing:
            print(f"  [init] 注意：初始权重缺少 {len(_missing)} 个新参数（persona 注入层保留 zero-init）")
        print(f"  [init] 已从 {args.init_ckpt} 加载共情 SFT 权重（opt_step={init_step}）")
    model = model.to(device)

    print("[4/5] 设置优化器 ...")
    if args.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95)
        )
        opt_name = "AdamW8bit"
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95)
        )
        opt_name = "AdamW"
    if ckpt_state is not None and "optimizer" in ckpt_state:
        optimizer.load_state_dict(ckpt_state["optimizer"])
        print("  [resume] 已恢复优化器状态")
    print(f"  优化器 = {opt_name}, lr = {args.lr}")

    if args.use_bf16 and device == "cuda":
        amp_dtype = torch.bfloat16
        scaler = None
        amp_name = "bf16"
    elif args.use_fp16 and device == "cuda":
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")
        amp_name = "fp16"
    else:
        amp_dtype = None
        scaler = None
        amp_name = "fp32"
    print(f"  混合精度 = {amp_name}, grad_ckpt = {args.grad_ckpt}, batch = {args.batch}, accum = {args.accum}")

    def save_ckpt(path):
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "opt_step": opt_steps,
        }, path)

    print(f"[5/5] 训练 {args.steps} 步（accum={args.accum}）...")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    model.train()
    opt_steps = start_opt_step
    running_loss = 0.0
    t0 = time.perf_counter()
    bad_samples = []

    n_samples = len(samples)
    idx = 0
    best_loss = float("inf")  # loss 平台早停（--early-stop-patience > 0 时）
    no_improve = 0

    for step in range(args.steps):
        batch_ids_labels = []
        for _ in range(args.batch):
            s = samples[idx % n_samples]
            idx += 1
            batch_ids_labels.append(encode_sample(s, tok, args.max_seq, args.persona_position, args.emotion_mode))
        inp, labels, persona_ids, ul_mask, has_persona = collate(batch_ids_labels, tok, args.max_seq)
        inp = inp.to(device)
        labels = labels.to(device)
        persona_ids = persona_ids.to(device) if has_persona else None
        ul_mask = ul_mask.to(device)

        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, aux_loss = model.forward_train(
                    inp, use_checkpoint=args.grad_ckpt, use_rag=False, persona_ids=persona_ids
                )
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                lm_loss = F.cross_entropy(
                    shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
                )
                ul_loss = unlikelihood_loss(shift_logits, shift_labels, ul_mask[:, 1:]) if args.ul_weight > 0 else 0.0
                loss = (lm_loss + args.ul_weight * ul_loss + args.aux_weight * aux_loss) / args.accum
        else:
            logits, aux_loss = model.forward_train(
                inp, use_checkpoint=args.grad_ckpt, use_rag=False, persona_ids=persona_ids
            )
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
            )
            ul_loss = unlikelihood_loss(shift_logits, shift_labels, ul_mask[:, 1:]) if args.ul_weight > 0 else 0.0
            loss = (lm_loss + args.ul_weight * ul_loss + args.aux_weight * aux_loss) / args.accum

        loss_val_float = float(loss.item() * args.accum)
        if not math.isfinite(loss_val_float):
            bad_samples.append({"opt_step": opt_steps + 1, "batch_step": step + 1, "loss": "nan"})
            print(f"    [WARN][NaN 跳过] batch {step + 1}（opt_step {opt_steps + 1}）loss 非有限", flush=True)
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        running_loss += loss.item() * args.accum

        if (step + 1) % args.accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
            opt_steps += 1
            loss_val = running_loss / args.accum
            print(f"  batch {step + 1:6d}/{args.steps} | opt_step {opt_steps} | "
                  f"loss {loss_val:.4f}", flush=True)
            with open(loss_log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": opt_steps,
                    "loss": round(loss_val, 6),
                    "elapsed": round(time.perf_counter() - t0, 1),
                }) + "\n")
            if args.early_stop_patience > 0:
                if loss_val < best_loss - args.early_stop_min_delta:
                    best_loss = loss_val
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= args.early_stop_patience:
                        save_ckpt(out / "memora_role.pt")
                        print(f"    → [早停] loss 连续 {no_improve} 个 opt_step 无改善"
                              f"（best={best_loss:.4f}），checkpoint 已保存 memora_role.pt，优雅退出", flush=True)
                        break
            if args.save_every and opt_steps % args.save_every == 0:
                save_ckpt(out / f"memora_role_step{opt_steps}.pt")
                print(f"    → 已保存 {out / f'memora_role_step{opt_steps}.pt'}")
            running_loss = 0.0
            if args.max_minutes > 0 and (time.perf_counter() - t0) / 60 >= args.max_minutes:
                save_ckpt(out / "memora_role.pt")
                print(f"    → [限时停止] 已运行约 {args.max_minutes:.0f} 分钟，"
                      f"checkpoint 已保存 memora_role.pt，优雅退出", flush=True)
                break

    if bad_samples:
        bad_log_path = out / "bad_samples.jsonl"
        with open(bad_log_path, "a", encoding="utf-8") as bf:
            for bs in bad_samples:
                bf.write(json.dumps(bs) + "\n")
        print(f"  已记录 {len(bad_samples)} 个坏样本到 {bad_log_path}")

    dt = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / GB if device == "cuda" else 0.0
    peak_resv = torch.cuda.max_memory_reserved() / GB if device == "cuda" else 0.0

    print("=" * 60)
    print("角色扮演 SFT 结果")
    print(f"  参数量              : {total:,} (~{total / 1e6:.1f}M)")
    print(f"  优化器              : {opt_name} / {amp_name} / grad_ckpt={args.grad_ckpt}")
    print(f"  优化器步数          : {opt_steps}（起始 {start_opt_step}）")
    if device == "cuda":
        print(f"  训练峰值显存 alloc  : {peak_alloc:.2f} GB")
        print(f"  训练峰值显存 reserv : {peak_resv:.2f} GB")
    print(f"  耗时                : {dt:.1f}s")

    save_ckpt(out / "memora_role.pt")
    (out / "config.json").write_text(
        json.dumps(
            {
                "model": "MemoraModel",
                "task": "role_sft",
                "vocab_size": vocab,
                "dim": args.dim,
                "n_layers": args.layers,
                "max_seq": args.max_seq,
                "lr": args.lr,
                "wd": args.wd,
                "accum": args.accum,
                "batch": args.batch,
                "steps": args.steps,
                "use_fp16": args.use_fp16,
                "use_bf16": args.use_bf16,
                "use_8bit_adam": args.use_8bit_adam,
                "grad_ckpt": args.grad_ckpt,
                "init_ckpt": args.init_ckpt,
                "persona_template": PERSONA_TEMPLATE,
                "ul_weight": args.ul_weight,
                "early_stop_patience": args.early_stop_patience,
                "start_opt_step": start_opt_step,
                "optimizer_steps": opt_steps,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  权重已保存到 {out / 'memora_role.pt'}；loss 日志 {loss_log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
