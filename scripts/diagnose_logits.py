"""诊断脚本：定位 MemoraModel 前向激活/logits 量级，排查预训练 fp16 溢出 NaN 根因。

结论依据（交叉熵 loss 与 logits 标准差 σ 的关系）：
  随机模型 CE ≈ ln(vocab) + σ²/2
  ln(50257) ≈ 10.8；若实测初始 CE ≈ 864，则 logits σ ≈ sqrt(2*(864-10.8)) ≈ 41，
  说明 logits 从初始化起即被放大，训练中易触发 fp16 上限(≈65504)溢出产生 NaN。

本脚本逐层打印激活与 logits 的量级，定位放大发生在哪一层。
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from memora import MemoraModel  # noqa: E402


def _stat(name: str, t: torch.Tensor) -> None:
    print(f"  {name:<28} mean={t.mean(): .3f}  std={t.std(): .3f}  max_abs={t.abs().max(): .3f}")


def main():
    torch.manual_seed(42)
    vocab, dim, layers = 50257, 1024, 12
    model = MemoraModel(vocab_size=vocab, dim=dim, n_layers=layers)
    model.eval()

    b, l = 1, 16
    ids = torch.randint(0, vocab, (b, l))

    print("=" * 70)
    print(f"诊断：MemoraModel (vocab={vocab}, dim={dim}, layers={layers}) 前向量级")
    print("=" * 70)
    _stat("embed.weight", model.embed.weight)

    with torch.no_grad():
        x = model.embed(ids)
        _stat("embed 输出", x)

        for i, blk in enumerate(model.blocks):
            # 分别观察 MoE / SSM 子层输出与残差后的量级
            moe_out = blk.moe(blk.norm_moe(x))
            _stat(f"block[{i}] MoE 输出", moe_out)
            x_moe = x + moe_out
            ssm_out = blk.ssm(blk.norm_ssm(x_moe))
            _stat(f"block[{i}] SSM 输出", ssm_out)
            x = x_moe + ssm_out
            _stat(f"block[{i}] 残差后", x)

        x = model.norm_final(x)
        _stat("norm_final 后", x)

        logits = F.linear(x, model.embed.weight)
        _stat("logits", logits)
        print(f"  logits 绝对值最大值 = {logits.abs().max().item():.2f} "
              f"(fp16 上限约 65504, 已接近/超出 = {logits.abs().max().item() >= 65504})")

        ce = F.cross_entropy(logits.view(-1, vocab), ids.view(-1))
        ln_vocab = float(torch.log(torch.tensor(vocab, dtype=torch.float32)))
        sigma_est = (2 * (ce.item() - ln_vocab)) ** 0.5
        print(f"  CE loss = {ce.item():.2f}  (随机应约 ln(vocab)={ln_vocab:.1f})")
        print(f"  由 CE 反推 logits 标准差 σ ≈ {sigma_est:.1f} (正常应 O(1)~O(10))")

    print("=" * 70)


if __name__ == "__main__":
    main()
