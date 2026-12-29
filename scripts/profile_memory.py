"""T1.3 显存构成分析脚本
测量训练过程中 权重/优化器/梯度/激活值 的显存增量，为 Memora 架构设计提供依据。

用法: python scripts/profile_memory.py [--layers 12] [--hidden 1024] [--vocab 32000]
"""
import argparse
import gc
import time

import pandas  # noqa: F401  兼容性修复：必须先于 torch 导入

import torch
import torch.nn as nn


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class MiniTransformer(nn.Module):
    """对齐 baseline_config.yaml 的 GPT 风格小模型，用于显存测量"""

    def __init__(self, vocab_size, hidden_dim, num_layers, num_heads, seq_len):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos = nn.Embedding(seq_len, hidden_dim)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=0.0,
                batch_first=True,
            ) for _ in range(num_layers)
        ])
        self.ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, x):
        b, s = x.shape
        pos_ids = torch.arange(s, device=x.device).unsqueeze(0)
        h = self.embed(x) + self.pos(pos_ids)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln(h))


def fmt_gb(mb):
    return f"{mb / 1024:.2f} GB"


def measure(model, opt, batch_size, seq_len, vocab_size, device):
    """增量测量法：权重/优化器用精确统计，激活值/梯度用显存增量"""
    # 1) 权重（精确统计）
    w_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2

    # 2) warmup 一步，触发优化器状态惰性初始化（fused AdamW 首次 step 才创建）
    torch.cuda.empty_cache()
    gc.collect()
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    model.train()
    loss = model(x).float().mean()
    loss.backward()
    opt.step()

    # 优化器状态（精确统计，不含梯度）
    opt_state_mb = 0.0
    for group in opt.state.values():
        for v in group.values():
            if torch.is_tensor(v):
                opt_state_mb += v.numel() * v.element_size()
    opt_state_mb /= 1024**2

    # 3) 正式测量：前向激活值增量
    opt.zero_grad(set_to_none=True)
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    base = torch.cuda.memory_allocated(device) / 1024**2
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    out = model(x)
    act_mb = torch.cuda.memory_allocated(device) / 1024**2 - base

    # 4) 反向：梯度增量
    loss = out.float().mean()
    loss.backward()
    grad_mb = torch.cuda.memory_allocated(device) / 1024**2 - base - act_mb

    opt.step()
    step_time = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2

    return {
        "weights_mb": w_mb,
        "opt_state_mb": max(opt_state_mb, 0),
        "act_mb": max(act_mb, 0),
        "grad_mb": max(grad_mb, 0),
        "peak_mb": peak_mb,
        "step_time_s": step_time,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--vocab", type=int, default=50257,
                        help="词表大小（默认 50257，与实际 tokenizer 一致）")
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--8bit", action="store_true", help="使用 8-bit Adam")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[设备] {torch.cuda.get_device_name(0)} | 显存总量 "
          f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    model = MiniTransformer(args.vocab, args.hidden, args.layers,
                            num_heads=16, seq_len=args.seq).to(device)
    n_params = count_params(model)
    print(f"[模型] layers={args.layers} hidden={args.hidden} vocab={args.vocab} "
          f"参数量={n_params / 1e6:.1f}M")

    if getattr(args, "8bit"):
        import bitsandbytes as bnb
        opt = bnb.optim.Adam8bit(model.parameters(), lr=3e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=(device == "cuda"))

    r = measure(model, opt, args.batch, args.seq, args.vocab, device)
    r["params_m"] = n_params / 1e6
    r["8bit"] = getattr(args, "8bit")

    total = r["weights_mb"] + r["opt_state_mb"] + r["act_mb"] + r["grad_mb"]
    print("\n[训练单步显存构成]")
    rows = [("权重", r["weights_mb"]), ("优化器状态", r["opt_state_mb"]),
            ("激活值", r["act_mb"]), ("梯度", r["grad_mb"])]
    for name, mb in rows:
        print(f"  {name}: {fmt_gb(mb)} ({mb / total * 100:.1f}%)")
    print(f"  合计(不含峰值): {fmt_gb(total)}")
    print(f"  训练峰值(实测): {fmt_gb(r['peak_mb'])}")
    print(f"  单步耗时: {r['step_time_s']:.2f}s")


if __name__ == "__main__":
    main()
