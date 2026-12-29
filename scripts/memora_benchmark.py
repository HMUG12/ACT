"""T2.5 三模块联合基准测试：显存峰值 / tokens/s

Memora 三层解耦架构（MoE 路由 + SSM 记忆 + RAG 增强）端到端前向+反向基准：
1. 参数量统计（三模块合计）
2. 显存峰值：全精度 vs fp16（autocast）+ 8bit Adam（增量测量：权重/优化器/梯度/激活）
3. 吞吐：前向+反向 tokens/s
4. 达标判断：CP2 完成标志「三模块端到端显存峰值 ≤7GB」

用法: python scripts/memora_benchmark.py [--seq 512] [--batch 1]
"""
import argparse
import os
import sys
import time

import pandas  # noqa: F401  # 先于 torch，规避 DLL 冲突
import faiss  # noqa: F401  # 先于 torch，规避 DLL 冲突（Windows DLL 加载顺序）

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from memora import RAGLayer, default_knowledge_base  # noqa: E402
from memora.moe import MemoraMoE  # noqa: E402
from memora.ssm import EmotionGatedSSM  # noqa: E402

GB = 1024**3


def gb(x: float) -> str:
    return f"{x / GB:.3f} GB"


class CheckpointedSequential(nn.Module):
    """逐 block 梯度检查点包装（Q-P1-017 修复：替代 checkpoint_sequential 错误用法）。

    与 PA T4.1（pretrain_memora.py / MemoraModel.forward_train）的逐 block
    checkpoint 模式一致：每个子模块前向在反向时重算，显存与激活峰值更低。
    """

    def __init__(self, blocks: nn.ModuleList):
        super().__init__()
        self.blocks = blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
        return x


def build_model(dim: int = 1024, use_grad_checkpoint: bool = False) -> nn.Module:
    """三模块拼装：MoE -> SSM -> RAG（dim=1024 对齐）。"""
    moe = MemoraMoE(dim=dim)
    ssm = EmotionGatedSSM(dim=dim)
    rag = RAGLayer(dim=dim, top_k=3, knowledge_base=default_knowledge_base(dim=dim))
    if use_grad_checkpoint:
        # 逐 block checkpoint（返回 nn.Module，可 .to(device)/.parameters()/forward）
        return CheckpointedSequential(nn.ModuleList([moe, ssm, rag]))
    return nn.Sequential(moe, ssm, rag)


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def run_benchmark(dim: int, seq: int, batch: int, use_fp16: bool, use_8bit: bool, use_grad_ckpt: bool, n_iters: int = 5):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[警告] 无 CUDA，仅验证前向/反向可用性（无显存数据）")

    model = build_model(dim=dim, use_grad_checkpoint=use_grad_ckpt)
    model = model.to(device)
    total, trainable = count_params(model)
    print(f"参数量        : {total:,} ({total / 1e6:.2f}M)  可训练 {trainable:,}")

    # 优化器（8bit 惰性分配，step 后实际占用）
    if use_8bit:
        import bitsandbytes as bnb

        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95))
        opt_name = "AdamW8bit"
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95))
        opt_name = "AdamW"

    dtype_tag = "fp16" if use_fp16 else "fp32"

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()  # 权重
        print(f"[1] 权重        : {gb(base)}")

    x = torch.randn(batch, seq, dim, device=device)
    scaler = torch.amp.GradScaler("cuda") if (device == "cuda" and use_fp16) else None

    # warmup 1 步：触发 8bit 优化器惰性分配 + CUDA kernel 预热
    def one_step():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16 and device == "cuda"):
            out = model(x)
            loss = (out**2).mean()
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad()

    one_step()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        after_warmup = torch.cuda.memory_allocated()
        print(f"[2] 优化器状态  : {gb(after_warmup - base)} (step 后实际占用, {opt_name})")

    # 正式测量：前向 + 反向
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        base2 = torch.cuda.memory_allocated()

    t0 = time.perf_counter()
    peak_bwd = 0.0
    for _ in range(n_iters):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16 and device == "cuda"):
            out = model(x)
            loss = (out**2).mean()
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if device == "cuda":
            peak_bwd = max(peak_bwd, torch.cuda.memory_allocated())
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad()
    dt = time.perf_counter() - t0

    tokens = batch * seq * n_iters
    tps = tokens / dt
    print(f"[3] 梯度+激活峰值: {gb(peak_bwd - base2) if device == 'cuda' else 'N/A'} (allocated 增量)")

    if device == "cuda":
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        print("-" * 50)
        print(f"配置: {dtype_tag} / {opt_name} / grad_ckpt={use_grad_ckpt} / batch={batch} / seq={seq}")
        print(f"峰值 allocated  : {gb(peak)}")
        print(f"峰值 reserved   : {gb(reserved)}")
        print(f"端到端吞吐      : {tps:,.0f} tokens/s（前向+反向+更新）")
        print(f"达标(<=7GB)     : {'是' if peak <= 7 * GB else '否'}")
    else:
        print("-" * 50)
        print(f"配置: {dtype_tag} / {opt_name} / batch={batch} / seq={seq}（CPU 验证）")
        print(f"端到端吞吐      : {tps:,.0f} tokens/s")
    return peak if device == "cuda" else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--fp16", action="store_true", help="启用 fp16 autocast")
    parser.add_argument("--no-8bit", action="store_true", help="禁用 8bit Adam")
    parser.add_argument("--grad-ckpt", action="store_true", help="启用梯度检查点")
    parser.add_argument("--iters", type=int, default=5, help="测量迭代次数")
    args = parser.parse_args()

    print("=" * 50)
    print("T2.5 三模块联合基准测试（MoE + SSM + RAG）")
    print("=" * 50)
    run_benchmark(
        dim=args.dim,
        seq=args.seq,
        batch=args.batch,
        use_fp16=args.fp16,
        use_8bit=not args.no_8bit,
        use_grad_ckpt=args.grad_ckpt,
        n_iters=args.iters,
    )


if __name__ == "__main__":
    main()
