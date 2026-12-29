"""DPO 训练（CP5 后段）：去 AI 味 + 提升角色回复质量（#REAL-101 PD 裁决 DPO 转正）

任务来源：#REAL-101（PD 裁决 DPO 正式转正）PA 分工——
起点 memora_role_step500.pt（persona 注入版），reference model 同起点冻结；
数据 role_dpo_pairs_v2.json（900 对/30 角色，chosen=PIPPA 原始 reply，
rejected=碎片/AI 味模板句）；β=0.1（保守起步），lr=1e-6（DPO 惯例远低于 SFT）。

DPO 目标：让模型在「去 AI 味 + 回复质量」上再进一步——提升 chosen（原始 reply）
相对 rejected（碎片/AI 味模板）的对数似然比，同时被 reference model 约束不过度偏离。

用法（冒烟，先确认显存不爆）:
  python scripts/dpo_train.py --steps 8 --accum 8 --batch 2 --limit 100 --save-every 0

用法（正式，限时挂机）:
  python scripts/dpo_train.py --steps 60000 --accum 8 --batch 2 \
      --beta 0.1 --lr 1e-6 --max-minutes 150 --save-every 100
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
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

GB = 1024**3
MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
DEFAULT_CKPT = os.path.join(MEMORA_DATA, "models", "memora_role_persona", "memora_role_step500.pt")
DEFAULT_DATA = os.path.join(MEMORA_DATA, "processed", "role", "role_dpo_pairs_v2.json")
DEFAULT_OUT = os.path.join(MEMORA_DATA, "models", "memora_role_dpo")

# 与 sft_role.py / build_dpo_pairs_v2.py 保持一致的 persona 前缀格式
PERSONA_TEMPLATE = "[角色设定] 你是「{role_name}」：{persona}\n"


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_pairs(path: str, limit: int = 0, seed: int = 42) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = data if isinstance(data, list) else data.get("samples", [])
    if limit:
        pairs = pairs[:limit]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs


def encode_pair(pair: dict, tokenizer, max_seq: int):
    """编码一对 (chosen, rejected)，返回六元组。

    persona 双注入（#REAL-099）：persona 前缀文本（拼入 prompt）+ persona_ids 向量。
    #REAL-134 A 方案：当 prompt_text 不含 persona 前缀且 role_name 非空时自动拼入
    PERSONA_TEMPLATE 前缀（避免 role 数据 prompt_text 已含前缀导致二次拼接）。
    labels 仅 completion（response）部分参与 logprob，prompt 部分填 -100。
    """
    role_name = pair.get("role_name", "")
    persona = pair.get("persona", "")
    persona_text = PERSONA_TEMPLATE.format(role_name=role_name, persona=persona) if role_name else ""
    persona_ids = tokenizer.encode(persona_text, add_special_tokens=False) if persona_text else None

    prompt_text = pair["prompt_text"]
    # A 方案检测：prompt_text 不以 persona 前缀开头且 role_name 非空 → 拼前缀
    if role_name and persona_text and not prompt_text.startswith("[角色设定] 你是「"):
        prompt_text = persona_text + prompt_text

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    chosen_ids = tokenizer.encode(pair["chosen"], add_special_tokens=False)
    rejected_ids = tokenizer.encode(pair["rejected"], add_special_tokens=False)
    prompt_len = len(prompt_ids)

    chosen_full = prompt_ids + chosen_ids
    rejected_full = prompt_ids + rejected_ids
    chosen_labels = [-100] * prompt_len + chosen_ids
    rejected_labels = [-100] * prompt_len + rejected_ids

    if persona_ids is not None:
        persona_ids = persona_ids[:max_seq]
    return (
        chosen_full[:max_seq], chosen_labels[:max_seq],
        rejected_full[:max_seq], rejected_labels[:max_seq],
        persona_ids, prompt_len,
    )


def collate(batch, tokenizer, max_seq: int):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    b = len(batch)
    chosen = torch.full((b, max_seq), pad_id, dtype=torch.long)
    chosen_lab = torch.full((b, max_seq), -100, dtype=torch.long)
    rejected = torch.full((b, max_seq), pad_id, dtype=torch.long)
    rejected_lab = torch.full((b, max_seq), -100, dtype=torch.long)
    persona = torch.full((b, max_seq), pad_id, dtype=torch.long)
    has_persona = False
    for i, (cf, cl, rf, rl, pids, _pl) in enumerate(batch):
        lc = len(cf)
        chosen[i, :lc] = torch.tensor(cf, dtype=torch.long)
        chosen_lab[i, :lc] = torch.tensor(cl, dtype=torch.long)
        lr = len(rf)
        rejected[i, :lr] = torch.tensor(rf, dtype=torch.long)
        rejected_lab[i, :lr] = torch.tensor(rl, dtype=torch.long)
        if pids is not None:
            has_persona = True
            lp = len(pids)
            persona[i, :lp] = torch.tensor(pids, dtype=torch.long)
    return chosen, chosen_lab, rejected, rejected_lab, persona, has_persona


def build_model(vocab_size: int, dim: int, n_layers: int, pad_token_id: int | None = None) -> MemoraModel:
    return MemoraModel(vocab_size=vocab_size, dim=dim, n_layers=n_layers, pad_token_id=pad_token_id)


def seq_log_probs(model: MemoraModel, input_ids, labels, persona_ids, use_checkpoint: bool) -> torch.Tensor:
    """返回每个样本 completion 部分的 log-prob 之和 [B]。

    用前一个 token 位置的 logits 预测当前 token（teacher-forcing），仅对 labels != -100
    的 completion token 累加；logits 先转 fp32 做 log_softmax 保证数值稳定。
    """
    logits = model.forward_train(
        input_ids, use_checkpoint=use_checkpoint, use_rag=False, persona_ids=persona_ids
    )[0]
    log_probs = F.log_softmax(logits.float(), dim=-1)          # [B, L, V]
    shift_log_probs = log_probs[:, :-1, :]                     # [B, L-1, V]
    shift_labels = labels[:, 1:]                               # [B, L-1]
    mask = (shift_labels != -100)                              # 有效 completion token 位置
    safe_labels = shift_labels.clamp(min=0)                    # -100 → 0，避免 gather 越界
    gathered = shift_log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (gathered * mask.to(gathered.dtype)).sum(dim=-1)    # [B]


def dpo_loss(policy, ref, chosen, chosen_lab, rejected, rejected_lab, persona, beta, use_checkpoint):
    """DPO 损失：-logσ(β · (logπ_θ(chosen)-logπ_ref(chosen) - (logπ_θ(rejected)-logπ_ref(rejected))))。"""
    logp_chosen = seq_log_probs(policy, chosen, chosen_lab, persona, use_checkpoint)
    logp_rejected = seq_log_probs(policy, rejected, rejected_lab, persona, use_checkpoint)
    with torch.no_grad():
        ref_chosen = seq_log_probs(ref, chosen, chosen_lab, persona, False)
        ref_rejected = seq_log_probs(ref, rejected, rejected_lab, persona, False)
    chosen_ratio = logp_chosen - ref_chosen
    rejected_ratio = logp_rejected - ref_rejected
    return -F.logsigmoid(beta * (chosen_ratio - rejected_ratio)).mean()


def main():
    p = argparse.ArgumentParser(description="DPO 训练（CP5 后段，去 AI 味 + 提升回复质量）")
    p.add_argument("--steps", type=int, default=60000, help="micro-batch 步数（每 accum 步一次 optimizer 更新）")
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--max-seq", type=int, default=256)
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--use-8bit-adam", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-fp16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ckpt", default=DEFAULT_CKPT, help="policy/reference 共同起点（persona 注入版）")
    p.add_argument("--data-path", default=DEFAULT_DATA)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 条（自测，0=全量）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--beta", type=float, default=0.1, help="DPO 温度参数")
    p.add_argument("--lr", type=float, default=1e-6, help="DPO 惯例远低于 SFT")
    p.add_argument("--wd", type=float, default=0.0, help="DPO 惯例 weight decay 为 0")
    p.add_argument("--save-every", type=int, default=100, help="每 N 个 optimizer step 保存（0=仅最终）")
    p.add_argument("--max-minutes", type=float, default=0.0, help="墙钟限时（分钟），>0 到点保存并优雅退出")
    p.add_argument("--resume", action="store_true", help="从 out-dir/memora_role_dpo.pt 恢复 policy/optimizer 续训")
    args = p.parse_args()

    print("=" * 60)
    print("角色 DPO（CP5 后段，去 AI 味 + 回复质量）")
    print("=" * 60)

    print("[1/5] 加载 tokenizer ...")
    tok = load_tokenizer()
    vocab = tok.vocab_size
    print(f"  vocab_size = {vocab}, pad = {tok.pad_token_id}, eos = {tok.eos_token_id}")

    print(f"[2/5] 加载 DPO 偏好对 {args.data_path} ...")
    pairs = load_pairs(args.data_path, limit=args.limit, seed=args.seed)
    print(f"  偏好对 = {len(pairs)} 条（shuffle seed={args.seed}）")
    if not pairs:
        raise SystemExit("错误：DPO 偏好对数据为空")

    print(f"[3/5] 构建 policy/reference 双模型（dim={args.dim}, layers={args.layers}）...")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loss_log_path = out / "loss_log.jsonl"

    policy = build_model(vocab, args.dim, args.layers, tok.pad_token_id)
    ref = build_model(vocab, args.dim, args.layers, tok.pad_token_id)
    state = torch.load(args.ckpt, map_location="cpu")
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    ref.load_state_dict(sd, strict=False)  # reference 始终同起点（args.ckpt）冻结

    start_opt_step = 0
    ckpt_state = None
    if args.resume:
        ckpt_path = out / "memora_role_dpo.pt"
        if ckpt_path.exists():
            ckpt_state = torch.load(ckpt_path, map_location="cpu")
            policy.load_state_dict(ckpt_state["model"], strict=False)
            start_opt_step = ckpt_state.get("opt_step", 0)
            print(f"  [resume] 已从 {ckpt_path} 恢复（opt_step={start_opt_step}）")
        else:
            raise SystemExit(f"错误：--resume 但 checkpoint 不存在 {ckpt_path}")
    else:
        policy.load_state_dict(sd, strict=False)
    ref.eval()
    ref.requires_grad_(False)
    total = sum(p.numel() for p in policy.parameters())
    print(f"  参数量 = {total:,} ({total / 1e6:.2f}M)；起点 = {args.ckpt}")

    policy = policy.to(device)
    ref = ref.to(device)

    print("[4/5] 设置优化器（仅 policy 参数）...")
    if args.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            policy.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95)
        )
        opt_name = "AdamW8bit"
    else:
        optimizer = torch.optim.AdamW(
            policy.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95)
        )
        opt_name = "AdamW"
    if ckpt_state is not None and "optimizer" in ckpt_state:
        optimizer.load_state_dict(ckpt_state["optimizer"])
        print("  [resume] 已恢复优化器状态")
    print(f"  优化器 = {opt_name}, lr = {args.lr}, beta = {args.beta}, wd = {args.wd}")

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
        torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(), "opt_step": opt_steps}, path)

    print(f"[5/5] 训练 {args.steps} 步（accum={args.accum}）...")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    policy.train()
    opt_steps = start_opt_step
    running_loss = 0.0
    t0 = time.perf_counter()

    n_pairs = len(pairs)
    idx = 0
    for step in range(args.steps):
        batch_items = []
        for _ in range(args.batch):
            pair = pairs[idx % n_pairs]
            idx += 1
            batch_items.append(encode_pair(pair, tok, args.max_seq))
        chosen, chosen_lab, rejected, rejected_lab, persona, has_persona = collate(batch_items, tok, args.max_seq)
        chosen = chosen.to(device)
        chosen_lab = chosen_lab.to(device)
        rejected = rejected.to(device)
        rejected_lab = rejected_lab.to(device)
        persona = persona.to(device) if has_persona else None

        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = dpo_loss(policy, ref, chosen, chosen_lab, rejected, rejected_lab,
                                persona, args.beta, args.grad_ckpt) / args.accum
        else:
            loss = dpo_loss(policy, ref, chosen, chosen_lab, rejected, rejected_lab,
                            persona, args.beta, args.grad_ckpt) / args.accum

        loss_val_float = float(loss.item() * args.accum)
        if not math.isfinite(loss_val_float):
            print(f"    ⚠ [NaN 跳过] batch {step + 1}（opt_step {opt_steps + 1}）loss 非有限", flush=True)
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        running_loss += loss.item() * args.accum

        if (step + 1) % args.accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
            opt_steps += 1
            loss_val = running_loss / args.accum
            print(f"  batch {step + 1:6d}/{args.steps} | opt_step {opt_steps} | "
                  f"dpo_loss {loss_val:.4f}", flush=True)
            with open(loss_log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": opt_steps,
                    "loss": round(loss_val, 6),
                    "elapsed": round(time.perf_counter() - t0, 1),
                }) + "\n")
            if args.save_every and opt_steps % args.save_every == 0:
                save_ckpt(out / f"memora_role_dpo_step{opt_steps}.pt")
                print(f"    → 已保存 {out / f'memora_role_dpo_step{opt_steps}.pt'}")
            running_loss = 0.0
            if args.max_minutes > 0 and (time.perf_counter() - t0) / 60 >= args.max_minutes:
                save_ckpt(out / "memora_role_dpo.pt")
                print(f"    → [限时停止] 已运行约 {args.max_minutes:.0f} 分钟，"
                      f"checkpoint 已保存 memora_role_dpo.pt，优雅退出", flush=True)
                break

    dt = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / GB if device == "cuda" else 0.0
    peak_resv = torch.cuda.max_memory_reserved() / GB if device == "cuda" else 0.0

    print("=" * 60)
    print("角色 DPO 结果")
    print(f"  参数量              : {total:,} (~{total / 1e6:.1f}M)")
    print(f"  优化器              : {opt_name} / {amp_name} / grad_ckpt={args.grad_ckpt}")
    print(f"  优化器步数          : {opt_steps}")
    print(f"  beta                : {args.beta}")
    if device == "cuda":
        print(f"  训练峰值显存 alloc  : {peak_alloc:.2f} GB")
        print(f"  训练峰值显存 reserv : {peak_resv:.2f} GB")
    print(f"  耗时                : {dt:.1f}s")

    save_ckpt(out / "memora_role_dpo.pt")
    (out / "config.json").write_text(
        json.dumps({
            "model": "MemoraModel",
            "task": "role_dpo",
            "vocab_size": vocab,
            "dim": args.dim,
            "n_layers": args.layers,
            "max_seq": args.max_seq,
            "beta": args.beta,
            "lr": args.lr,
            "wd": args.wd,
            "accum": args.accum,
            "batch": args.batch,
            "steps": args.steps,
            "use_fp16": args.use_fp16,
            "use_bf16": args.use_bf16,
            "use_8bit_adam": args.use_8bit_adam,
            "grad_ckpt": args.grad_ckpt,
            "init_ckpt": args.ckpt,
            "persona_template": PERSONA_TEMPLATE,
            "start_opt_step": start_opt_step,
            "optimizer_steps": opt_steps,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  权重已保存到 {out / 'memora_role_dpo.pt'}；loss 日志 {loss_log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
