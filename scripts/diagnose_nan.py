"""方案 A 逐层诊断：fp32 复现预训练 NaN，定位首个 NaN/inf 产生层。

背景（#REAL-036 总指挥令）：bf16（指数范围同 fp32）+ clip_grad_norm=1.0 + logit_scale
仍未消除 step37 起连续 NaN，说明根因非 fp16 溢出、非梯度爆炸，疑似 0/0、inf-inf 或
SSM/MoE 数值奇点。

本脚本复用 pretrain_memora.py 的训练配置（seed=42、AdamW8bit、accum=16、grad_ckpt=True），
但改用 fp32（无 autocast、无 GradScaler），并开启 MEMORA_DEBUG_SSM=1 逐层记录 SSM 中间量
max_abs，同时对 LayerNorm / MoE 门控输出注册 forward hook，定位首个 NaN/inf 层。

用法（诊断，batch 回退 1 恢复显存安全边际）:
  python scripts/diagnose_nan.py --steps 50 --accum 16 --batch 1 --max-seq 512 --seed 42
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")
os.environ["MEMORA_DEBUG_SSM"] = "1"  # 开启 SSM 逐层数值诊断

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))
sys.path.insert(0, _ACT_DIR)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pretrain_memora import TextStream, load_tokenizer, tokenize_batch, build_model, DEFAULT_DATA  # noqa: E402


SSM_FIELDS = ["dt", "A_log", "A", "A_bar", "A_bar_gated", "gate", "y", "out", "out_proj"]


def fmt(v: float) -> str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.4g}"


def collect_stats(model, hook_stats):
    """汇总所有 block 的 SSM 中间量 + hook 输出，返回 (fields, hooks, bad_list)。"""
    # SSM 中间量：field -> (max_over_layers, any_nonfinite)
    fields = {}
    for f in SSM_FIELDS:
        vals = [b.ssm._dbg.get(f) for b in model.blocks if b.ssm._dbg.get(f) is not None]
        if not vals:
            continue
        mx = max(vals)
        fields[f] = mx

    bad = []
    for f, v in fields.items():
        if not math.isfinite(v):
            bad.append((f, v))
    for name, v in hook_stats.items():
        if not math.isfinite(v):
            bad.append((name, v))
    return fields, bad


def main():
    p = argparse.ArgumentParser(description="方案 A 逐层诊断预训练 NaN")
    p.add_argument("--steps", type=int, default=50, help="optimizer step 数（总微步 = steps × accum）")
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--max-seq", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-path", default=None)
    p.add_argument("--shuffle-buffer", type=int, default=10000)
    p.add_argument("--resume", action="store_true", help="从 checkpoint 加载权重（模拟 resume，优化器状态清零）")
    p.add_argument("--ckpt", default=None, help="checkpoint 路径（缺省 F:\\memora_data\\models\\memora_base\\memora_base.pt）")
    p.add_argument("--start-step", type=int, default=None, help="起始 optimizer step（缺省从 loss_log 读）")
    p.add_argument("--dump-dir", default=None, help="触发样本 dump 目录（缺省 F:\\memora_data\\models\\memora_base\\nan_samples）")
    p.add_argument("--use-bf16", action="store_true", help="用 bf16 混合精度诊断（默认 fp32）")
    args = p.parse_args()

    print("=" * 70)
    print("方案 A 逐层诊断（fp32 复现，定位首个 NaN/inf 层）")
    print("=" * 70)

    tok = load_tokenizer()
    vocab = tok.vocab_size
    print(f"vocab = {vocab}")

    data_path = Path(args.data_path) if args.data_path else Path(DEFAULT_DATA)
    text_iter = TextStream(str(data_path), shuffle_buffer=args.shuffle_buffer, seed=args.seed).iter_texts()
    print(f"数据源: {data_path}（shuffle_buffer={args.shuffle_buffer}, seed={args.seed}）")

    torch.manual_seed(args.seed)
    model = build_model(vocab, 1024, 12)
    total = sum(p.numel() for p in model.parameters())
    print(f"参数量 = {total:,}（{total/1e6:.2f}M）")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.train()
    print(f"device = {device}，精度 = fp32（无 autocast），grad_ckpt = True")

    # resume：加载权重（优化器状态清零，模拟真实 pretrain_memora.py 的 --resume 简化行为）
    start_opt_step = 0
    if args.resume:
        ckpt = Path(args.ckpt) if args.ckpt else Path("F:\\memora_data\\models\\memora_base\\memora_base.pt")
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"  [resume] 已加载权重 {ckpt}")
        if args.start_step is not None:
            start_opt_step = args.start_step
        else:
            log_path = ckpt.parent / "loss_log.jsonl"
            if log_path.exists():
                with open(log_path, encoding="utf-8") as lf:
                    for line in lf:
                        line = line.strip()
                        if line:
                            start_opt_step = json.loads(line).get("step", start_opt_step)
        print(f"  [resume] 从 optimizer step {start_opt_step} 续训")

    import bitsandbytes as bnb

    optimizer = bnb.optim.AdamW8bit(
        model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95)
    )

    # 注册 forward hook：LayerNorm（零方差嫌疑）+ MoE 门控（softmax 嫌疑）
    hook_stats = {}

    def make_hook(name):
        def hook(module, inp, out):
            hook_stats[name] = float(out.detach().abs().max().item())
        return hook

    model.norm_final.register_forward_hook(make_hook("norm_final"))
    for i, block in enumerate(model.blocks):
        block.norm_moe.register_forward_hook(make_hook(f"b{i}.norm_moe"))
        block.norm_ssm.register_forward_hook(make_hook(f"b{i}.norm_ssm"))
        block.moe.gate.register_forward_hook(make_hook(f"b{i}.moe.gate"))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"训练 {args.steps} 个 optimizer step（accum={args.accum}, batch={args.batch}, max_seq={args.max_seq}）...")
    print("-" * 70)

    opt_steps = start_opt_step
    for step in range(args.steps * args.accum):
        batch_texts = [next(text_iter) for _ in range(args.batch)]
        inp, mask = tokenize_batch(batch_texts, tok, args.max_seq)
        inp = inp.to(device)
        mask = mask.to(device)
        labels = inp.clone()
        labels[mask == 0] = -100

        if args.use_bf16 and device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, aux_loss = model.forward_train(inp, use_checkpoint=True, use_rag=False)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                lm_loss = F.cross_entropy(
                    shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
                )
                total_loss = lm_loss + 0.01 * aux_loss   # 真实 CE（未除 accum，用于显示/检测）
                loss = total_loss / args.accum
        else:
            logits, aux_loss = model.forward_train(inp, use_checkpoint=True, use_rag=False)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
            )
            total_loss = lm_loss + 0.01 * aux_loss       # 真实 CE（未除 accum，用于显示/检测）
            loss = total_loss / args.accum
        loss_val = float(total_loss.item())

        fields, bad = collect_stats(model, hook_stats)
        if (not math.isfinite(loss_val)) or bad:
            # dump 触发样本（供 RA/PB 后续分析）
            dump_dir = Path(args.dump_dir) if args.dump_dir else Path("F:\\memora_data\\models\\memora_base\\nan_samples")
            dump_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "opt_step": opt_steps + 1,
                "loss": loss_val,
                "input_ids": inp.cpu(),
                "mask": mask.cpu(),
                "texts": batch_texts,
            }, dump_dir / f"nan_opt{opt_steps + 1}.pt")
            print(f"  → 已 dump 触发样本到 {dump_dir / f'nan_opt{opt_steps + 1}.pt'}")
            print("=" * 70)
            print(f"⚠ 检测到 NaN/inf，位于 batch step {step + 1}（opt_step {opt_steps + 1}）")
            print(f"  loss = {fmt(loss_val)}")
            print("  首现非有限量：")
            for name, v in bad:
                print(f"    - {name} = {fmt(v)}")
            print("  全层 SSM 中间量 max_abs（定位异常层）：")
            for f in SSM_FIELDS:
                vals = [(i, b.ssm._dbg.get(f)) for i, b in enumerate(model.blocks) if b.ssm._dbg.get(f) is not None]
                if vals:
                    worst = max(vals, key=lambda t: (0 if math.isfinite(t[1]) else 1, t[1]))
                    print(f"    {f:12s} 层{worst[0]:2d} = {fmt(worst[1])}")
            print("  MoE 门控 / LayerNorm 输出 max_abs（含 NaN 层）：")
            for name, v in sorted(hook_stats.items()):
                flag = "  ← 非有限" if not math.isfinite(v) else ""
                print(f"    {name:16s} = {fmt(v)}{flag}")
            print("=" * 70)
            return

        loss.backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            opt_steps += 1

            # 紧凑汇总：SSM 各字段在 12 层中的最大 max_abs + MoE gate 最大 + loss
            agg = {f: max((b.ssm._dbg.get(f) or 0.0) for b in model.blocks) for f in SSM_FIELDS}
            gate_mx = max((v for k, v in hook_stats.items() if k.endswith(".moe.gate")), default=0.0)
            print(
                f"opt {opt_steps:3d} loss={fmt(loss_val)} | "
                f"dt={fmt(agg['dt'])} A_log={fmt(agg['A_log'])} A={fmt(agg['A'])} "
                f"A_bar={fmt(agg['A_bar'])} gate={fmt(agg['gate'])} y={fmt(agg['y'])} "
                f"gate_logits={fmt(gate_mx)}",
                flush=True,
            )

    print("-" * 70)
    print(f"完成 {opt_steps} 个 optimizer step，未发现 NaN/inf（fp32 下未复现）。")
    if device == "cuda":
        print(f"峰值显存 alloc = {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")


if __name__ == "__main__":
    main()
