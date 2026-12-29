"""Memore-D1 迷你首训：GLM-4.6V-Flash 4-bit QLoRA SFT（云端 4090D 24G）。

用法（云端）：
  USE_HUB_KERNELS=NO python train_mini_qlora.py --smoke-steps 10
  USE_HUB_KERNELS=NO python train_mini_qlora.py --epochs 2

Memora 教训固化：
  1. 初始 loss 打印并对照 ln(V)，异常立即暴露
  2. 逐层激活量级抽检（第 1 步）
  3. NaN/Inf 监控：非有限 loss 跳过并计数，连续 5 次终止
  4. 只训 assistant 回复部分（prompt labels = -100）
  5. 步时 / tok/s / VRAM 峰值落盘，供 CP4 成本核算
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_examples(processor, data_path, max_len, max_samples):
    tok = processor.tokenizer
    rows = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rng = random.Random(42)
    rng.shuffle(rows)
    if max_samples > 0:
        rows = rows[:max_samples]

    examples, skipped = [], 0
    for r in rows:
        m = r["messages"]
        u, a = m[0]["content"].strip(), m[1]["content"].strip()
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
        full = processor.apply_chat_template(
            [{"role": "user", "content": u}, {"role": "assistant", "content": a}], tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        # 找公共前缀长度，mask 掉 prompt 部分
        n_pre = 0
        for x, y in zip(p_ids, f_ids):
            if x != y:
                break
            n_pre += 1
        if len(f_ids) > max_len or n_pre >= len(f_ids) - 8:
            skipped += 1
            continue
        labels = [-100] * n_pre + f_ids[n_pre:]
        examples.append((f_ids, labels))
    print(f"[data] used={len(examples)} skipped(too_long)={skipped} "
          f"avg_len={sum(len(x[0]) for x in examples)/max(len(examples),1):.0f}", flush=True)
    return examples


def collate(batch, pad_id):
    mx = max(len(x[0]) for x in batch)
    ids, labels, attn = [], [], []
    for a, b in batch:
        p = mx - len(a)
        ids.append(a + [pad_id] * p)
        labels.append(b + [-100] * p)
        attn.append([1] * len(a) + [0] * p)
    return (torch.tensor(ids, dtype=torch.long, device="cuda"),
            torch.tensor(labels, dtype=torch.long, device="cuda"),
            torch.tensor(attn, dtype=torch.long, device="cuda"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/rivermind-data/poc/glm-4.6v-flash")
    ap.add_argument("--data", default="/root/rivermind-data/poc/mini_sft_v1.jsonl")
    ap.add_argument("--out", default="/root/rivermind-data/poc/d1_mini_qlora")
    ap.add_argument("--smoke-steps", type=int, default=0, help=">0 时只跑 N 步冒烟，不保存权重")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")

    def log(**kw):
        kw["ts"] = time.strftime("%H:%M:%S")
        s = json.dumps(kw, ensure_ascii=False)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(event="start", args=vars(a), torch=torch.__version__)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, quantization_config=bnb, device_map="cuda", trust_remote_code=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    tr, tot = model.get_nb_trainable_parameters()
    v = processor.tokenizer.vocab_size
    log(event="loaded", load_s=round(time.time() - t0, 1),
        trainable=tr, total=tot, lora_pct=round(tr / tot * 100, 2),
        vocab_size=v, ln_v=round(math.log(v), 3),
        vram_GB=round(torch.cuda.memory_allocated() / 1e9, 2))
    model.train()

    examples = build_examples(processor, a.data, a.max_len, a.max_samples)
    if not examples:
        raise RuntimeError("no valid examples")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    total_steps = (a.smoke_steps if a.smoke_steps > 0
                   else math.ceil(len(examples) / a.batch_size / a.grad_accum) * a.epochs)
    warmup = max(2, int(total_steps * 0.05))

    def lr_at(step):
        if step < warmup:
            return a.lr * (step + 1) / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return a.lr * 0.1 + 0.9 * a.lr * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id or 0
    step = 0
    nan_count = 0
    consec_nan = 0
    t_start = time.time()
    total_tokens = 0
    done = False

    for ep in range(a.epochs):
        rng = random.Random(42 + ep)
        order = list(range(len(examples)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for i in range(0, len(order), a.batch_size):
            batch = [examples[j] for j in order[i:i + a.batch_size]]
            ids, labels, attn = collate(batch, pad_id)
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
            loss = out.loss
            if not torch.isfinite(loss):
                nan_count += 1
                consec_nan += 1
                log(event="nan", epoch=ep, step=step, consec=consec_nan)
                opt.zero_grad(set_to_none=True)
                if consec_nan >= 5:
                    done = True
                    break
                continue
            consec_nan = 0
            (loss / a.grad_accum).backward()
            micro += 1
            total_tokens += int(attn.sum().item())
            # 第 1 步激活量级抽检
            if step == 0 and micro == 1:
                norms = [(n, round(float(p.norm()), 4)) for n, p in model.named_parameters()
                         if p.requires_grad and "lora_B" in n][:4]
                log(event="first_step_probe", init_loss=round(float(loss), 4), lora_B_norms=norms)
            if micro % a.grad_accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                lr_now = lr_at(step)
                for g in opt.param_groups:
                    g["lr"] = lr_now
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % a.log_every == 0 or step == total_steps:
                    el = time.time() - t_start
                    log(event="step", epoch=ep, step=step, total_steps=total_steps,
                        loss=round(float(loss), 4), grad_norm=round(float(gn), 4),
                        lr=round(lr_now, 8), sec_per_step=round(el / step, 2),
                        tok_per_s=round(total_tokens / max(el, 1e-6), 1),
                        vram_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2))
                if a.smoke_steps > 0 and step >= a.smoke_steps:
                    done = True
                    break
        if done:
            break
        if a.smoke_steps == 0:
            ckpt = out_dir / f"epoch{ep+1}"
            model.save_pretrained(str(ckpt))
            processor.save_pretrained(str(ckpt))
            log(event="saved", path=str(ckpt), step=step)

    el = time.time() - t_start
    log(event="done", steps=step, nan_count=nan_count, tokens=total_tokens,
        elapsed_s=round(el, 1), tok_per_s=round(total_tokens / max(el, 1e-6), 1),
        vram_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    logf.close()


if __name__ == "__main__":
    main()
