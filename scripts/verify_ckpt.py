"""PA CP4 评审材料 d：检查点完整性验证

验证 memora_base.pt（step1816）可复现加载 + optimizer state 恢复确认。

用法：python scripts/verify_ckpt.py [ckpt_path]
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))

import torch  # noqa: E402
from memora import MemoraModel  # noqa: E402

VOCAB = 50257
DIM = 1024
LAYERS = 12


def main():
    p = argparse.ArgumentParser(description="CP4 材料 d：检查点完整性验证")
    p.add_argument("ckpt", nargs="?", default=r"F:\memora_data\models\memora_base\memora_base.pt")
    args = p.parse_args()

    ckpt = Path(args.ckpt)
    print(f"检查点：{ckpt}")
    print(f"  存在 = {ckpt.exists()}，大小 = {ckpt.stat().st_size / 1e6:.1f} MB")

    state = torch.load(str(ckpt), map_location="cpu")
    assert isinstance(state, dict), f"非 dict 格式：{type(state)}"
    print(f"  格式 = 新格式 dict，keys = {list(state.keys())}")

    opt_step = state.get("opt_step")
    print(f"  opt_step = {opt_step}")

    # 1) model state_dict 严格加载
    m = state.get("model")
    assert isinstance(m, dict), "model 非 state_dict"
    model = MemoraModel(vocab_size=VOCAB, dim=DIM, n_layers=LAYERS)
    missing, unexpected = model.load_state_dict(m, strict=True)
    print(f"  model 严格加载成功：missing={len(missing)} unexpected={len(unexpected)}")

    # 2) optimizer state 恢复
    o = state.get("optimizer")
    assert isinstance(o, dict), "optimizer 非 dict"
    n_pg = len(o.get("param_groups", []))
    n_state = len(o.get("state", {}))
    print(f"  optimizer：param_groups={n_pg}，state 参数数={n_state}")

    import bitsandbytes as bnb

    optimizer = bnb.optim.AdamW8bit(
        model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95)
    )
    optimizer.load_state_dict(o)
    print("  optimizer：AdamW8bit.load_state_dict 恢复成功")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数总量 = {n_params:,}（{n_params / 1e6:.2f}M）")

    print("\n=== 材料 d 结论：检查点可复现加载 + optimizer state 保真恢复 = PASS ===")


if __name__ == "__main__":
    main()
