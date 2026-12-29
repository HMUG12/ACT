"""PB CP4 评审材料：held-out perplexity 独立复跑（与 PA 交叉验证口径）

任务来源：REAL-061（PD CP4 评审会召集令）PB 分工 b)——
  独立复跑 held-out perplexity：TinyStories val（7,443 条）抽样 500，
  对比 step1000 vs step1816 两代 checkpoint，验证无显著恶化（PD 容差 ≤+10%）。

口径（与 pretrain_memora.py 训练一致）：
  - shift 交叉熵（logits[:, :-1] vs labels[:, 1:]），ignore_index=-100（仅 mask padding）
  - 聚合：跨样本总 token 加权的 mean loss → ppl = exp(mean_loss)
  - 推理：fp32、model.eval()、no_grad（不含 aux_loss，纯净语言建模指标）

用法：
  python scripts/eval_ppl.py --ckpts F:\\memora_data\\models\\memora_base\\memora_base_step1000.pt \
      F:\\memora_data\\models\\memora_base\\memora_base.pt --n 500 --seed 42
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

VAL_DATA = os.path.join(
    os.environ.get("MEMORA_DATA", "F:\\memora_data"), "processed", "pretrain", "val.jsonl"
)
DIM = 1024
LAYERS = 12
MAX_SEQ = 512


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_val_texts(n: int, seed: int, data_path: str) -> list[str]:
    """从 val.jsonl 流式读取全部文本后按固定 seed 抽样 n 条（可复现，独立于 PA 抽样）。"""
    rng = random.Random(seed)
    texts: list[str] = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            texts.append(json.loads(line).get("text", ""))
    if len(texts) < n:
        print(f"  ⚠ val 仅 {len(texts)} 条 < 需求 {n}，全量使用")
        n = len(texts)
    sample = rng.sample(texts, n)
    print(f"  已从 val.jsonl 读取 {len(texts)} 条，抽样 {len(sample)} 条（seed={seed}）")
    return sample


def load_model(ckpt_path: str, vocab_size: int, device: str) -> MemoraModel:
    """加载 checkpoint（兼容新格式 dict 与旧格式纯权重）。"""
    model = MemoraModel(vocab_size=vocab_size, dim=DIM, n_layers=LAYERS)
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def eval_ppl(model, texts: list[str], tokenizer, device: str, batch: int = 8) -> tuple[float, int]:
    """计算 held-out 文本的 perplexity（跨样本总 token 聚合）。返回 (ppl, 总 token 数)。"""
    pad_id = tokenizer.pad_token_id
    total_ce = 0.0
    total_tokens = 0
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch):
        batch_texts = texts[i:i + batch]
        ids_list = [
            tokenizer.encode(t, add_special_tokens=False)[:MAX_SEQ] for t in batch_texts
        ]
        b = len(ids_list)
        inp = torch.full((b, MAX_SEQ), pad_id, dtype=torch.long)
        mask = torch.zeros((b, MAX_SEQ), dtype=torch.long)
        for j, ids in enumerate(ids_list):
            l = len(ids)
            if l == 0:
                continue
            inp[j, :l] = torch.tensor(ids, dtype=torch.long)
            mask[j, :l] = 1
        inp, mask = inp.to(device), mask.to(device)
        labels = inp.clone()
        labels[mask == 0] = -100

        logits, _ = model.forward_train(inp, use_checkpoint=False, use_rag=False)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        n_tok = (shift_labels != -100).sum().item()
        if n_tok == 0:
            continue
        ce = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        ).item()
        total_ce += ce
        total_tokens += n_tok
        if (i // batch + 1) % 25 == 0:
            print(f"    [{i + b}/{len(texts)}] 累计 ppl {math.exp(total_ce / total_tokens):.2f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    ppl = math.exp(total_ce / total_tokens) if total_tokens > 0 else float("inf")
    return ppl, total_tokens


def main():
    p = argparse.ArgumentParser(description="PB held-out perplexity 独立复跑（CP4 评审材料 b）")
    p.add_argument("--ckpts", nargs="+", required=True, help="待对比的 checkpoint 路径（按时间顺序）")
    p.add_argument("--labels", nargs="+", default=None, help="checkpoint 标签（缺省用文件名）")
    p.add_argument("--n", type=int, default=500, help="抽样条数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-path", default=VAL_DATA)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备 = {device}，样本 = {args.n}，seed = {args.seed}，max_seq = {MAX_SEQ}")

    tok = load_tokenizer()
    vocab = tok.vocab_size
    print(f"vocab_size = {vocab}, pad = {tok.pad_token_id}, eos = {tok.eos_token_id}")

    texts = load_val_texts(args.n, args.seed, args.data_path)
    if not texts:
        raise SystemExit("错误：val 文本为空，无法评估")

    labels = args.labels or [Path(c).stem for c in args.ckpts]
    results: list[tuple[str, float, int]] = []
    for ckpt, label in zip(args.ckpts, labels):
        print(f"\n== 评估 {label}（{ckpt}）==")
        model = load_model(ckpt, vocab, device)
        ppl, n_tok = eval_ppl(model, texts, tok, device, batch=args.batch)
        print(f"  {label}: ppl = {ppl:.4f}（总 token {n_tok:,}）")
        results.append((label, ppl, n_tok))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("两代对比（PB 独立口径）")
    base = results[0]
    for label, ppl, n_tok in results[1:]:
        change = (ppl - base[1]) / base[1] * 100
        status = "PASS（≤+10% 容差）" if change <= 10.0 else "FAIL（超容差）"
        print(f"  {base[0]}: {base[1]:.4f}  →  {label}: {ppl:.4f}  "
              f"变化 {change:+.2f}%  [{status}]")


if __name__ == "__main__":
    main()
