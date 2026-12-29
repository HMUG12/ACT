"""显存构成分解：权重 vs 优化器 vs 梯度 vs 激活

分阶段记录 GPU 显存占用，输出逐项增量。
用法: python scripts/memory_breakdown.py
"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
_NANOSARVAM_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "nanosarvam")
sys.path.insert(0, os.path.abspath(_NANOSARVAM_DIR))

import pandas  # noqa: F401  # 先于 torch，规避 DLL 冲突
import torch
import torch.nn as nn

from model import CustomMoEModel, ModelArgs

GB = 1024 ** 3


def gb(x):
    return x / GB


def main():
    cfg = ModelArgs(
        dim=1024, n_layers=12, n_heads=16, n_kv_heads=4, head_dim=64,
        vocab_size=50257, max_seq_len=512, dense_ffn_hidden_dim=2048,
        n_experts=8, n_active_experts=2, moe_expert_hidden_dim=512,
        use_grad_checkpoint=True,
    )
    total = sum(p.numel() for p in CustomMoEModel(cfg).parameters())
    print(f"参数量 = {total:,} ({total / 1e6:.1f}M)")

    model = CustomMoEModel(cfg).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    print(f"[1] 权重显存        : {gb(base):.3f} GB")

    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95))
    after_opt = torch.cuda.memory_allocated()
    # AdamW8bit 状态为惰性分配：构造时几乎不占显存，step 后才实际分配（Q-P1-012）
    print(f"[2] 优化器增量      : {gb(after_opt - base):.3f} GB (AdamW8bit 惰性分配，step 前≈0)")

    x = torch.randint(0, 50257, (1, 512), device="cuda")
    labels = x.clone()
    scaler = torch.amp.GradScaler("cuda")
    with torch.amp.autocast("cuda"):
        logits = model(x)
        loss = nn.CrossEntropyLoss()(
            logits[..., :-1, :].contiguous().view(-1, 50257),
            labels[..., 1:].contiguous().view(-1),
        )
    scaler.scale(loss).backward()
    after_bwd = torch.cuda.memory_allocated()
    print(f"[3] 梯度增量        : {gb(after_bwd - after_opt):.3f} GB")

    peak_after_bwd = torch.cuda.max_memory_allocated()
    print(f"    backward 阶段峰值: {gb(peak_after_bwd):.3f} GB")

    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad()
    after_step = torch.cuda.memory_allocated()
    print(f"[4] 优化器 step 后  : {gb(after_step):.3f} GB (常驻)")
    print(f"    优化器状态实际占用: {gb(after_step - base):.3f} GB (step 后才分配)")

    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    act = peak - (after_opt + (after_bwd - after_opt))  # 峰值 - (权重+优化器+梯度)
    print("-" * 40)
    print(f"峰值 allocated     : {gb(peak):.3f} GB")
    print(f"峰值 reserved      : {gb(reserved):.3f} GB")
    print(f"激活+临时缓冲(估算) : {gb(max(act, 0)):.3f} GB")
    print(f"达标(<=6GB)        : {'是' if peak <= 6 * GB else '否'}")


if __name__ == "__main__":
    main()
