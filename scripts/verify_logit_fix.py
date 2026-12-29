"""验证 logits 缩放修复是否能把初始 CE 拉回正常量级（ln(vocab)≈10.8）。"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import pandas  # noqa: F401
import faiss  # noqa: F401
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from memora import MemoraModel  # noqa: E402

torch.manual_seed(42)
vocab, dim, layers = 50257, 1024, 12
model = MemoraModel(vocab_size=vocab, dim=dim, n_layers=layers).eval()

b, l = 1, 16
ids = torch.randint(0, vocab, (b, l))

with torch.no_grad():
    x = model.embed(ids)
    for blk in model.blocks:
        x = blk(x)
    x = model.norm_final(x)
    x = model.rag(x)  # 与 forward 一致（RAG 门控 zero-init 应近似直通）
    logits = F.linear(x, model.embed.weight)

    def shift_ce(lg):
        return F.cross_entropy(
            lg[:, :-1].contiguous().view(-1, vocab),
            ids[:, 1:].contiguous().view(-1),
        )

    ln_v = float(torch.log(torch.tensor(vocab, dtype=torch.float32)))
    ce_raw = shift_ce(logits)
    ce_scaled = shift_ce(logits / (dim ** 0.5))
    print(f"logits std          = {logits.std().item():.2f} (应约 sqrt(dim)={dim**0.5:.1f})")
    print(f"CE 原始 (无缩放)     = {ce_raw.item():.2f}  (实测训练初始约 864)")
    print(f"CE 缩放 (除以 sqrtD) = {ce_scaled.item():.2f}  (目标 ≈ ln(vocab)={ln_v:.1f})")
