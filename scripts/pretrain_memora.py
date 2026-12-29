"""T4.1 TinyStories 基础预训练：MemoraModel 训练脚本

复用 baseline_train.py 的训练框架（fp16 autocast + GradScaler + 8bit AdamW +
梯度累积），并将模型由 nanosarvam CustomMoEModel 切换为自研 MemoraModel。

关键适配点：
  1. MemoraModel.forward_train 返回 (logits, aux_loss)，aux_loss 由各 block 前向
     返回的 router_probs/selected 计算（非实例缓存），gradient checkpointing 下
     梯度安全（RA-005 技术债）。
  2. 逐 block 梯度检查点（--grad-ckpt，默认开启），替代 checkpoint_sequential
     的错误用法（Q-P1-017）。
  3. 预训练阶段跳过 RAG 检索（--use-rag 默认关闭，RAG 层留待 SFT 阶段训练）。
  4. 数据流式循环加载（TextStream）：JSONL 读完后自动重开实现多 epoch，使
     --steps 可覆盖远超单遍语料的样本；--shuffle-buffer 局部打乱，兼顾随机性
     与内存（响应 RA-007 ⑤「steps 覆盖不足，需多 epoch 数据加载」）。

数据来源（二选一）：
  a. --data-path 指定 PB 的 T3.1 预处理产物（JSONL，每行含 "text" 字段），流式循环
  b. 未提供/文件不存在时，流式加载 roneneldan/TinyStories（hf-mirror，单次遍历）

用法（自测，少量步数）:
  python scripts/pretrain_memora.py --steps 8 --accum 4 --max-seq 128 --batch 1

用法（正式预训练，慢训练可容忍；steps 为 batch 步数，可大于语料量实现多 epoch）:
  python scripts/pretrain_memora.py --steps 5000 --accum 16 --max-seq 512 \
      --shuffle-buffer 10000 --save-every 500 \
      --data-path F:\\memora_data\\processed\\pretrain\\train.jsonl
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")  # PD 终裁：模型/数据缓存落 F 盘

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from memora import MemoraModel  # noqa: E402

GB = 1024**3
DEFAULT_DATA = os.path.join(
    os.environ.get("MEMORA_DATA", "F:\\memora_data"), "processed", "pretrain", "train.jsonl"
)


class TextStream:
    """可循环的流式文本迭代器（JSONL），支持多 epoch 与局部 shuffle。

    数据耗尽后自动重开文件实现多 epoch；shuffle_buffer>0 时按块读入内存打乱，
    兼顾随机性与内存占用。
    """

    def __init__(self, data_path: str, shuffle_buffer: int = 10000, seed: int = 42):
        self.data_path = Path(data_path)
        self.shuffle_buffer = int(shuffle_buffer)
        self.rng = random.Random(seed)

    def iter_texts(self):
        while True:
            buf: list[str] = []
            with open(self.data_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    text = json.loads(line).get("text", "")
                    if not text:
                        continue
                    if self.shuffle_buffer <= 0:
                        yield text
                    else:
                        buf.append(text)
                        if len(buf) >= self.shuffle_buffer:
                            self.rng.shuffle(buf)
                            yield from buf
                            buf.clear()
            if buf:
                self.rng.shuffle(buf)
                yield from buf


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_texts(n: int, data_path: str | None) -> list[str]:
    """流式加载 TinyStories 前 n 条非空文本（JSONL 缺失时的回退路径，单次遍历）。"""
    print(f"  数据来源: 流式 TinyStories（回退，单次 {n} 条）")
    from datasets import load_dataset

    texts: list[str] = []
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for ex in ds:
        text = (ex.get("text") or "").strip()
        if not text:
            continue
        texts.append(text)
        if len(texts) >= n:
            break
    print(f"  已取 {len(texts)} 条样本")
    return texts


def tokenize_batch(texts: list[str], tokenizer, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    """将一批文本 tokenize 并右填充到 max_seq，返回 (input_ids, attention_mask)。"""
    ids_list = [tokenizer.encode(t, add_special_tokens=False)[:max_seq] for t in texts]
    b = len(ids_list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((b, max_seq), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((b, max_seq), dtype=torch.long)
    for i, ids in enumerate(ids_list):
        l = len(ids)
        input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :l] = 1
    return input_ids, attention_mask


def build_model(vocab_size: int, dim: int, n_layers: int) -> MemoraModel:
    return MemoraModel(vocab_size=vocab_size, dim=dim, n_layers=n_layers)


def main():
    p = argparse.ArgumentParser(description="T4.1 TinyStories 预训练（MemoraModel）")
    p.add_argument("--steps", type=int, default=32, help="训练 batch 步数（每 accum 步一次 optimizer 更新）")
    p.add_argument("--accum", type=int, default=16, help="梯度累积步数")
    p.add_argument("--batch", type=int, default=1, help="每步 batch size")
    p.add_argument("--max-seq", type=int, default=512, help="序列长度上限")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--layers", type=int, default=12, help="MemoraBlock 层数（12≈274M）")
    p.add_argument("--use-8bit-adam", action=argparse.BooleanOptionalAction, default=True,
                   help="8-bit AdamW（--no-use-8bit-adam 关闭）")
    p.add_argument("--use-fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="fp16 混合精度（--no-use-fp16 关闭）")
    p.add_argument("--use-bf16", action=argparse.BooleanOptionalAction, default=False,
                   help="bf16 混合精度（指数范围同 fp32，自动禁用 GradScaler；--no-use-bf16 关闭）")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                   help="逐 block 梯度检查点（--no-grad-ckpt 关闭）")
    p.add_argument("--use-rag", action=argparse.BooleanOptionalAction, default=False,
                   help="预训练是否启用 RAG 检索（默认关闭，SFT 阶段再训练 RAG）")
    p.add_argument("--data-path", default=None, help="T3.1 预处理 JSONL 路径（缺省走 F 盘默认路径/流式回退）")
    p.add_argument("--shuffle-buffer", type=int, default=10000, help="局部 shuffle 块大小（0=不 shuffle）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=os.path.join(os.environ.get("MEMORA_DATA", "F:\\memora_data"), "models", "memora_base"))
    p.add_argument("--save-every", type=int, default=0, help="每 N 个 optimizer step 保存一次（0=仅最终保存）")
    p.add_argument("--resume", action="store_true", help="从 out-dir/memora_base.pt 恢复权重续训")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--aux-weight", type=float, default=0.01, help="load_balance_loss 权重")
    p.add_argument("--max-minutes", type=float, default=0.0,
                   help="墙钟限时（分钟）；>0 时在当前优化器步完成后保存 checkpoint 并优雅退出（0=不限时）")
    args = p.parse_args()

    print("=" * 60)
    print("T4.1 TinyStories 预训练（MemoraModel）")
    print("=" * 60)

    print("[1/5] 加载 tokenizer ...")
    tok = load_tokenizer()
    vocab = tok.vocab_size
    print(f"  vocab_size = {vocab}, pad = {tok.pad_token_id}, eos = {tok.eos_token_id}")

    data_path = Path(args.data_path) if args.data_path else Path(DEFAULT_DATA)
    use_jsonl = data_path.exists()
    if use_jsonl:
        print(f"[2/5] 数据源: 流式循环 JSONL {data_path}")
        print(f"      shuffle_buffer = {args.shuffle_buffer}，steps 可覆盖多 epoch")
        text_iter = TextStream(str(data_path), shuffle_buffer=args.shuffle_buffer, seed=args.seed).iter_texts()
    else:
        print(f"[2/5] 数据源: {data_path} 不存在，回退 TinyStories")
        texts = load_texts(args.steps * args.batch, args.data_path)

    print(f"[3/5] 构建 MemoraModel（dim={args.dim}, layers={args.layers}）...")
    torch.manual_seed(args.seed)
    model = build_model(vocab, args.dim, args.layers)
    total = sum(p.numel() for p in model.parameters())
    print(f"  参数量 = {total:,} ({total / 1e6:.2f}M)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    if device == "cuda":
        weight_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / GB
        print(f"  权重显存(当前 dtype) = {weight_gb:.3f} GB")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loss_log_path = out / "loss_log.jsonl"

    # 断点续训：恢复权重 + 优化器状态（resume 保真，#REAL-049 ③b）
    start_opt_step = 0
    ckpt_state = None
    if args.resume:
        ckpt = out / "memora_base.pt"
        if ckpt.exists():
            ckpt_state = torch.load(ckpt, map_location=device)
            if isinstance(ckpt_state, dict) and "model" in ckpt_state:
                model.load_state_dict(ckpt_state["model"])
                print(f"  [resume] 已加载权重 {ckpt}")
            else:
                model.load_state_dict(ckpt_state)  # 旧格式：纯权重，无优化器状态
                print(f"  [resume] 已加载权重 {ckpt}（旧格式，无优化器状态）")
        if loss_log_path.exists():
            with open(loss_log_path, encoding="utf-8") as lf:
                for line in lf:
                    line = line.strip()
                    if line:
                        start_opt_step = json.loads(line).get("step", start_opt_step)
            print(f"  [resume] 从 optimizer step {start_opt_step} 续训")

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
    print(f"  优化器 = {opt_name}")

    if ckpt_state is not None and isinstance(ckpt_state, dict) and "optimizer" in ckpt_state:
        optimizer.load_state_dict(ckpt_state["optimizer"])
        print("  [resume] 已恢复优化器状态")

    # 混合精度策略：bf16 优先（指数范围同 fp32，无需 GradScaler，规避 fp16 溢出），其次 fp16，再次 fp32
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
    print(f"  混合精度 = {amp_name}，grad_ckpt = {args.grad_ckpt}，use_rag = {args.use_rag}")

    # 统一 checkpoint 保存：权重 + 优化器状态 + 步数（resume 保真，#REAL-049 ③b）
    def save_ckpt(path):
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "opt_step": opt_steps,
        }, path)

    print(f"[5/5] 训练 {args.steps} 步 (accum={args.accum}) ...")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    model.train()
    opt_steps = start_opt_step
    running_loss = 0.0
    t0 = time.perf_counter()
    bad_samples = []  # 坏样本记录（#REAL-049 ③a）

    for step in range(args.steps):
        if use_jsonl:
            batch_texts = [next(text_iter) for _ in range(args.batch)]
        else:
            batch_texts = texts[step * args.batch:(step + 1) * args.batch]
        inp, mask = tokenize_batch(batch_texts, tok, args.max_seq)
        inp = inp.to(device)
        mask = mask.to(device)

        labels = inp.clone()
        labels[mask == 0] = -100  # 仅 mask padding（Q-P1-009）

        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, aux_loss = model.forward_train(
                    inp, use_checkpoint=args.grad_ckpt, use_rag=args.use_rag
                )
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                lm_loss = F.cross_entropy(
                    shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
                )
                loss = (lm_loss + args.aux_weight * aux_loss) / args.accum
        else:
            logits, aux_loss = model.forward_train(
                inp, use_checkpoint=args.grad_ckpt, use_rag=args.use_rag
            )
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100
            )
            loss = (lm_loss + args.aux_weight * aux_loss) / args.accum

        # NaN 自动跳过（#REAL-049 ③a）：非有限 loss 跳过该 micro-step 并记录坏样本
        loss_val_float = float(loss.item() * args.accum)
        if not math.isfinite(loss_val_float):
            bad_samples.append({
                "opt_step": opt_steps + 1,
                "batch_step": step + 1,
                "loss": "nan",
                "elapsed": round(time.perf_counter() - t0, 1),
            })
            print(f"    ⚠ [NaN 跳过] batch {step + 1}（opt_step {opt_steps + 1}）loss 非有限，"
                  f"跳过该 micro-step 并记录坏样本", flush=True)
            continue

        if scaler is not None:
            scaler.scale(loss).backward()   # fp16 专用
        else:
            loss.backward()                 # bf16 / fp32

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
            print(f"  batch {step + 1:5d}/{args.steps} | opt_step {opt_steps} | "
                  f"loss {loss_val:.4f}", flush=True)
            with open(loss_log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": opt_steps,
                    "loss": round(loss_val, 6),
                    "elapsed": round(time.perf_counter() - t0, 1),
                }) + "\n")
            if args.save_every and opt_steps % args.save_every == 0:
                save_ckpt(out / f"memora_base_step{opt_steps}.pt")
                print(f"    → 已保存 {out / f'memora_base_step{opt_steps}.pt'}")
            running_loss = 0.0
            if args.max_minutes > 0 and (time.perf_counter() - t0) / 60 >= args.max_minutes:
                save_ckpt(out / "memora_base.pt")
                print(f"    → [限时停止] 已运行约 {args.max_minutes:.0f} 分钟，"
                      f"checkpoint 已保存 memora_base.pt，优雅退出", flush=True)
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
    print("预训练结果")
    print(f"  参数量              : {total:,} (~{total / 1e6:.1f}M)")
    print(f"  优化器              : {opt_name} / {amp_name} / grad_ckpt={args.grad_ckpt}")
    print(f"  优化器步数          : {opt_steps}（起始 {start_opt_step}）")
    if device == "cuda":
        print(f"  训练峰值显存 alloc  : {peak_alloc:.2f} GB")
        print(f"  训练峰值显存 reserv : {peak_resv:.2f} GB")
        print(f"  达标(峰值<=7GB)     : {'是' if peak_alloc <= 7.0 else '否'}")
    else:
        print("  （CPU 模式，无显存数据）")
    print(f"  耗时                : {dt:.1f}s")

    save_ckpt(out / "memora_base.pt")
    (out / "config.json").write_text(
        json.dumps(
            {
                "model": "MemoraModel",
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
                "use_rag": args.use_rag,
                "shuffle_buffer": args.shuffle_buffer,
                "start_opt_step": start_opt_step,
                "optimizer_steps": opt_steps,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  权重已保存到 {out / 'memora_base.pt'}；loss 日志 {loss_log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
