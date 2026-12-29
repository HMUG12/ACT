"""共情 SFT（CP5 前段）：EmpatheticDialogues + 中文高情商数据

任务来源：REAL-064（PD CP4 决议书）PA 分工——用 step1816 预训练权重启动共情 SFT，
目标情绪识别准确率（粗类）≥60%，消费 T4.3 评估集（eval_empathy.py）。

与预训练（pretrain_memora.py）的关键差异：
  1. 数据：JSON 数组（empathy_train.json 的 "samples"），非 JSONL 流式。
  2. loss：response-only 因果交叉熵——仅对 "Assistant: " 之后的目标回复 token
     计算 loss（prompt 部分 labels=-100），对齐 eval_empathy 的标签似然口径。
  3. 初始权重：从 memora_base.pt（step1816）加载 model state_dict 作为起点，
     optimizer 从零开始（SFT 新优化器），输出到独立目录 memora_sft 不污染预训练。
  4. 学习率：2e-5（远低于预训练 1e-4），防止灾难性遗忘。
  5. use_rag=False：RAG 层 gate 为零初始化（恒等），预训练未训练；共情 SFT 聚焦
     情感能力，RAG 留待角色扮演阶段训练。

用法（自测）:
  python scripts/sft_empathy.py --steps 8 --accum 4 --batch 2 --max-seq 256 \
      --limit 500 --save-every 0

用法（正式）:
  python scripts/sft_empathy.py --steps 12000 --accum 8 --batch 2 --max-seq 256 \
      --use-bf16 --seed 42 --save-every 500 --max-minutes 540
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
from data_schema import USER_PREFIX, ASSISTANT_PREFIX  # noqa: E402

GB = 1024**3
MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
DEFAULT_TRAIN = os.path.join(MEMORA_DATA, "processed", "empathy", "empathy_train.json")
DEFAULT_INIT = os.path.join(MEMORA_DATA, "models", "memora_base", "memora_base.pt")
DEFAULT_OUT = os.path.join(MEMORA_DATA, "models", "memora_sft")


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_samples(path: str, limit: int = 0, seed: int = 42) -> list[dict]:
    """加载 SFT 样本并固定 seed 打乱。limit>0 时只取前 N 条（自测）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = data["samples"]
    if limit:
        samples = samples[:limit]
    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples


def encode_sample(sample: dict, tokenizer, max_seq: int) -> tuple[list[int], list[int]]:
    """编码为 (input_ids, labels)；labels 对 prompt 部分填 -100（response-only loss）。"""
    prompt_text = f"{USER_PREFIX}{sample['prompt']}\n{ASSISTANT_PREFIX}"
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    resp_ids = tokenizer.encode(sample["response"], add_special_tokens=False)

    full = prompt_ids + resp_ids
    labels = [-100] * len(prompt_ids) + resp_ids
    # 截断：优先保留 prompt 开头 + response 开头（response 为训练目标，尽量完整）
    return full[:max_seq], labels[:max_seq]


def collate(batch: list[tuple[list[int], list[int]]], tokenizer, max_seq: int):
    """把一批 (ids, labels) 右填充为 (input_ids, labels) tensor，padding 部分 labels=-100。"""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    b = len(batch)
    input_ids = torch.full((b, max_seq), pad_id, dtype=torch.long)
    labels = torch.full((b, max_seq), -100, dtype=torch.long)
    for i, (ids, labs) in enumerate(batch):
        l = len(ids)
        input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
        labels[i, :l] = torch.tensor(labs, dtype=torch.long)
    return input_ids, labels


def build_model(vocab_size: int, dim: int, n_layers: int) -> MemoraModel:
    return MemoraModel(vocab_size=vocab_size, dim=dim, n_layers=n_layers)


def main():
    p = argparse.ArgumentParser(description="共情 SFT（CP5 前段）")
    p.add_argument("--steps", type=int, default=12000, help="micro-batch 步数（每 accum 步一次 optimizer 更新）")
    p.add_argument("--accum", type=int, default=8, help="梯度累积步数")
    p.add_argument("--batch", type=int, default=2, help="每步 batch size")
    p.add_argument("--max-seq", type=int, default=256, help="序列长度上限")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--use-8bit-adam", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-fp16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                   help="逐 block 梯度检查点（默认开启，控制 12 层激活显存；SFT 文本短仍建议开启）")
    p.add_argument("--data-path", default=DEFAULT_TRAIN)
    p.add_argument("--init-ckpt", default=DEFAULT_INIT, help="预训练权重（SFT 初始起点）")
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=0, help="仅用前 N 条样本（自测，0=全量）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=0, help="每 N 个 optimizer step 保存（0=仅最终保存）")
    p.add_argument("--resume", action="store_true", help="从 out-dir/memora_sft.pt 恢复权重续训")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--aux-weight", type=float, default=0.01)
    p.add_argument("--max-minutes", type=float, default=0.0, help="墙钟限时（分钟），>0 时到点保存并优雅退出")
    args = p.parse_args()

    print("=" * 60)
    print("共情 SFT（CP5 前段）")
    print("=" * 60)

    print("[1/5] 加载 tokenizer ...")
    tok = load_tokenizer()
    vocab = tok.vocab_size
    print(f"  vocab_size = {vocab}, pad = {tok.pad_token_id}, eos = {tok.eos_token_id}")

    print(f"[2/5] 加载 SFT 数据 {args.data_path} ...")
    samples = load_samples(args.data_path, limit=args.limit, seed=args.seed)
    print(f"  训练样本 = {len(samples)} 条（shuffle seed={args.seed}）")
    if not samples:
        raise SystemExit("错误：SFT 训练数据为空")

    print(f"[3/5] 构建 MemoraModel（dim={args.dim}, layers={args.layers}）...")
    torch.manual_seed(args.seed)
    model = build_model(vocab, args.dim, args.layers)
    total = sum(p.numel() for p in model.parameters())
    print(f"  参数量 = {total:,} ({total / 1e6:.2f}M)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loss_log_path = out / "loss_log.jsonl"

    start_opt_step = 0
    ckpt_state = None
    if args.resume:
        ckpt = out / "memora_sft.pt"
        if ckpt.exists():
            ckpt_state = torch.load(ckpt, map_location="cpu")
            model.load_state_dict(ckpt_state["model"])
            start_opt_step = ckpt_state.get("opt_step", 0)
            print(f"  [resume] 已从 {ckpt} 恢复（opt_step={start_opt_step}）")
        else:
            raise SystemExit(f"错误：--resume 但 checkpoint 不存在 {ckpt}")
    else:
        # 首次训练：从预训练权重初始化（仅 model state_dict，optimizer 从零）
        init = torch.load(args.init_ckpt, map_location="cpu")
        if isinstance(init, dict) and "model" in init:
            model.load_state_dict(init["model"])
            init_step = init.get("opt_step", "N/A")
        else:
            model.load_state_dict(init)
            init_step = "N/A"
        print(f"  [init] 已从 {args.init_ckpt} 加载预训练权重（opt_step={init_step}）")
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

    # 循环数据迭代器（自动多 epoch）
    n_samples = len(samples)
    idx = 0

    for step in range(args.steps):
        batch_ids_labels = []
        for _ in range(args.batch):
            s = samples[idx % n_samples]
            idx += 1
            batch_ids_labels.append(encode_sample(s, tok, args.max_seq))
        inp, labels = collate(batch_ids_labels, tok, args.max_seq)
        inp = inp.to(device)
        labels = labels.to(device)

        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, aux_loss = model.forward_train(
                    inp, use_checkpoint=args.grad_ckpt, use_rag=False
                )
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                lm_loss = F.cross_entropy(
                    shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
                )
                loss = (lm_loss + args.aux_weight * aux_loss) / args.accum
        else:
            logits, aux_loss = model.forward_train(
                inp, use_checkpoint=args.grad_ckpt, use_rag=False
            )
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
            )
            loss = (lm_loss + args.aux_weight * aux_loss) / args.accum

        loss_val_float = float(loss.item() * args.accum)
        if not math.isfinite(loss_val_float):
            bad_samples.append({"opt_step": opt_steps + 1, "batch_step": step + 1, "loss": "nan"})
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
            if args.save_every and opt_steps % args.save_every == 0:
                save_ckpt(out / f"memora_sft_step{opt_steps}.pt")
                print(f"    → 已保存 {out / f'memora_sft_step{opt_steps}.pt'}")
            running_loss = 0.0
            if args.max_minutes > 0 and (time.perf_counter() - t0) / 60 >= args.max_minutes:
                save_ckpt(out / "memora_sft.pt")
                print(f"    → [限时停止] 已运行约 {args.max_minutes:.0f} 分钟，"
                      f"checkpoint 已保存 memora_sft.pt，优雅退出", flush=True)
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
    print("共情 SFT 结果")
    print(f"  参数量              : {total:,} (~{total / 1e6:.1f}M)")
    print(f"  优化器              : {opt_name} / {amp_name} / grad_ckpt={args.grad_ckpt}")
    print(f"  优化器步数          : {opt_steps}（起始 {start_opt_step}）")
    if device == "cuda":
        print(f"  训练峰值显存 alloc  : {peak_alloc:.2f} GB")
        print(f"  训练峰值显存 reserv : {peak_resv:.2f} GB")
    print(f"  耗时                : {dt:.1f}s")

    save_ckpt(out / "memora_sft.pt")
    (out / "config.json").write_text(
        json.dumps(
            {
                "model": "MemoraModel",
                "task": "empathy_sft",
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
                "start_opt_step": start_opt_step,
                "optimizer_steps": opt_steps,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  权重已保存到 {out / 'memora_sft.pt'}；loss 日志 {loss_log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
