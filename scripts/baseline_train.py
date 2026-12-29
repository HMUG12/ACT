"""Memora T1.2 基线复现 + 显存基准脚本

复用 nanosarvam 的 CustomMoEModel（--tiny 配置，~300M 参数），
使用 gpt-neo-125M tokenizer + TinyStories 真实样本，
完整跑通 前向 + 反向 + 优化器更新，并记录训练显存峰值。

用法:
    python scripts/baseline_train.py --steps 16 --accum 16
"""
import os
import sys
import argparse

# HuggingFace 官方站国内不可达，走镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 将 nanosarvam 源码加入 import 路径
_NANOSARVAM_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "nanosarvam")
sys.path.insert(0, os.path.abspath(_NANOSARVAM_DIR))

# 兼容性修复：必须先 import pandas 再 import torch（规避 Windows DLL 冲突）
import pandas  # noqa: F401
import torch
import torch.nn as nn

from model import CustomMoEModel, ModelArgs


def build_tiny_model(vocab_size: int, max_seq_len: int = 512, grad_checkpoint: bool = True):
    """按 nanosarvam README 的 tiny 配置构建模型。"""
    cfg = ModelArgs(
        dim=1024,
        n_layers=12,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        dense_ffn_hidden_dim=2048,
        n_experts=8,
        n_active_experts=2,
        moe_expert_hidden_dim=512,
        use_grad_checkpoint=grad_checkpoint,
    )
    return CustomMoEModel(cfg), cfg


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_samples(n: int, max_len: int, tokenizer):
    """流式读取 TinyStories 前 n 条非空文本并 tokenize。"""
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    examples = []
    for ex in ds:
        text = (ex.get("text") or "").strip()
        if not text:
            continue
        examples.append(text)
        if len(examples) >= n:
            break
    print(f"  已取 {len(examples)} 条 TinyStories 样本")
    enc = tokenizer(
        examples,
        truncation=True,
        max_length=max_len,
        padding="max_length",
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=16, help="训练 batch 步数")
    p.add_argument("--accum", type=int, default=16, help="梯度累积步数")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--use_8bit_adam", action=argparse.BooleanOptionalAction, default=True,
                   help="是否使用 8-bit AdamW（--no-use_8bit_adam 关闭）")
    p.add_argument("--use_fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="是否使用 fp16 混合精度（--no-use_fp16 关闭）")
    args = p.parse_args()

    print("=" * 60)
    print("Memora T1.2 基线复现 + 显存基准")
    print("=" * 60)

    print("[1/5] 加载 tokenizer ...")
    tok = load_tokenizer()
    print(f"  vocab_size = {tok.vocab_size}, pad = {tok.pad_token_id}, eos = {tok.eos_token_id}")

    print(f"[2/5] 加载 TinyStories 样本 x{args.steps} ...")
    input_ids, attention_mask = load_samples(args.steps, args.max_len, tok)
    labels = input_ids.clone()
    # 仅 mask 真实 padding 位置（attention_mask=0），避免误 mask eos（Q-P1-009）
    labels[attention_mask == 0] = -100

    print("[3/5] 构建 tiny 模型 ...")
    model, cfg = build_tiny_model(tok.vocab_size, args.max_len, grad_checkpoint=True)
    total = sum(p.numel() for p in model.parameters())
    print(f"  参数量 = {total:,} (~{total / 1e6:.1f}M)")

    device = "cuda"
    model = model.to(device)

    weight_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 3
    print(f"  权重显存(当前 dtype) = {weight_gb:.3f} GB")

    print("[4/5] 设置优化器 ...")
    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        print("  优化器 = AdamW8bit")
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        print("  优化器 = AdamW (fp32)")

    scaler = torch.amp.GradScaler("cuda") if args.use_fp16 else None
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    print(f"[5/5] 训练 {args.steps} 步 (accum={args.accum}) ...")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    model.train()
    opt_steps = 0
    running_loss = 0.0

    for step in range(args.steps):
        inp = input_ids[step:step + 1].to(device)
        lab = labels[step:step + 1].to(device)

        if args.use_fp16:
            with torch.amp.autocast("cuda"):
                logits = model(inp)
                sl = logits[..., :-1, :].contiguous()
                sl_lab = lab[..., 1:].contiguous()
                loss = criterion(sl.view(-1, cfg.vocab_size), sl_lab.view(-1)) / args.accum
            scaler.scale(loss).backward()
        else:
            logits = model(inp)
            sl = logits[..., :-1, :].contiguous()
            sl_lab = lab[..., 1:].contiguous()
            loss = criterion(sl.view(-1, cfg.vocab_size), sl_lab.view(-1)) / args.accum
            loss.backward()

        running_loss += loss.item() * args.accum

        if (step + 1) % args.accum == 0:
            if scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
            opt_steps += 1
            print(f"  batch {step + 1:3d}/{args.steps} | opt_step {opt_steps} | "
                  f"loss {running_loss / args.accum:.4f}")
            running_loss = 0.0

    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 3
    peak_resv = torch.cuda.max_memory_reserved() / 1024 ** 3
    cur_alloc = torch.cuda.memory_allocated() / 1024 ** 3

    print("=" * 60)
    print("基线训练结果")
    print(f"  参数量              : {total:,} (~{total / 1e6:.1f}M)")
    print(f"  优化器步数          : {opt_steps}")
    print(f"  训练峰值显存 alloc  : {peak_alloc:.2f} GB")
    print(f"  训练峰值显存 reserv : {peak_resv:.2f} GB")
    print(f"  当前常驻显存 alloc  : {cur_alloc:.2f} GB")
    print(f"  达标(峰值<=6GB)     : {'是' if peak_alloc <= 6.0 else '否'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
