"""T2.4 三模块端到端拼装冒烟（真实对话生成推理链路）

验证完整推理链路：
    tokenizer → MemoraModel（embed + [MoE→SSM]×N + RAG + lm_head）→ logits → 生成回复

1. 参数量统计（全参数 ~274M，n_layers=12）
2. 真实对话 prompt 前向（logits 形状 / 无 NaN）
3. 反向梯度回传（LM loss + load_balance_loss）
4. 贪心生成真实 token 序列并解码
5. 显存峰值（≤7GB 达标判断）

用法: python scripts/t2_4_e2e_smoke.py [--layers 12] [--max_len 32] [--new_tokens 16]
"""
import argparse
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 兼容性修复：必须先 import pandas / faiss 再 import torch（规避 Windows DLL 冲突）
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))

import torch  # noqa: E402

from memora import MemoraModel  # noqa: E402

GB = 1024**3

PROMPT = "你好，我最近总是感到焦虑，能给我一些建议吗？"


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    return tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=12, help="MemoraBlock 层数（12 层≈274M 参数）")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--max_len", type=int, default=32, help="prompt 截断长度")
    p.add_argument("--new_tokens", type=int, default=16, help="生成 token 数")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("T2.4 三模块端到端拼装冒烟（真实对话生成推理链路）")
    print("=" * 60)

    print("[1/5] 加载 tokenizer ...")
    tok = load_tokenizer()
    vocab = tok.vocab_size
    print(f"  vocab_size = {vocab}, eos_id = {tok.eos_token_id}")

    print(f"[2/5] 构建 MemoraModel（dim={args.dim}, layers={args.layers}）...")
    torch.manual_seed(0)
    model = MemoraModel(vocab_size=vocab, dim=args.dim, n_layers=args.layers)
    total = sum(p.numel() for p in model.parameters())
    print(f"  参数量 = {total:,} ({total / 1e6:.2f}M)")

    enc = tok(PROMPT, truncation=True, max_length=args.max_len, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    print(f"  prompt: {PROMPT}")
    print(f"  input_ids 形状 = {tuple(input_ids.shape)}")

    model = model.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    print("[3/5] 前向 + 反向 ...")
    model.train()
    logits = model(input_ids)
    assert logits.shape == (1, input_ids.shape[1], vocab), f"logits 形状异常: {logits.shape}"

    # 下一个 token 预测（LM loss）+ 负载均衡损失
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    lm_loss = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, vocab), shift_labels.view(-1)
    )
    lb_loss = model.load_balance_loss()
    loss = lm_loss + 0.01 * lb_loss
    loss.backward()

    grad_ok = all(
        p.grad is not None and not torch.isnan(p.grad).any()
        for p in model.parameters() if p.requires_grad
    )
    print(f"  logits 形状      : {tuple(logits.shape)}")
    print(f"  logits 含 NaN    : {torch.isnan(logits).any().item()}")
    print(f"  lm_loss          : {lm_loss.item():.4f}")
    print(f"  load_balance_loss: {lb_loss.item():.4f}")
    print(f"  梯度正常         : {grad_ok}")

    print("[4/5] 贪心生成回复 ...")
    gen = model.generate(input_ids, max_new_tokens=args.new_tokens, temperature=0,
                         eos_token_id=tok.eos_token_id)
    new_tokens = gen.shape[1] - input_ids.shape[1]
    reply = tok.decode(gen[0, input_ids.shape[1]:].tolist(), skip_special_tokens=True)
    print(f"  生成 token 数    : {new_tokens}")
    print(f"  生成序列形状     : {tuple(gen.shape)}")
    print(f"  生成回复（未训练，随机）: {reply!r}")

    print("[5/5] 显存峰值 ...")
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated()
        print(f"  峰值 allocated   : {peak / GB:.2f} GB")
        print(f"  达标(<=7GB)      : {'是' if peak <= 7 * GB else '否'}")
    else:
        print("  （CPU 模式，无显存数据）")

    print("=" * 60)
    ok = (logits.shape == (1, input_ids.shape[1], vocab)) and grad_ok and new_tokens == args.new_tokens
    print("T2.4 冒烟通过" if ok else "T2.4 冒烟失败")


if __name__ == "__main__":
    main()
