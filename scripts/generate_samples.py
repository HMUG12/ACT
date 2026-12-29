"""PA CP4 评审材料 b：生成样例 10 条（中英各 5）

用 step1816 权重自回归生成，prompt 含故事开头（英）/角色口吻（中）。

用法：python scripts/generate_samples.py
"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "F:\\hf_cache")

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))

import torch  # noqa: E402
from memora import MemoraModel  # noqa: E402

CKPT = r"F:\memora_data\models\memora_base\memora_base.pt"
VOCAB = 50257
DIM = 1024
LAYERS = 12

PROMPTS = [
    ("en", "Once upon a time, a little girl named Lily found a magic key in her garden."),
    ("en", "The little dog was very happy because he found his favorite ball."),
    ("en", "One day, a curious cat wanted to learn how to fly."),
    ("en", "Tim and his friends went to the forest to look for treasure."),
    ("en", "It was a sunny morning and the birds were singing in the tree."),
    ("zh", "你好呀，我是你的好朋友，今天想和你聊聊我的心情。"),
    ("zh", "今天天气真好，我们一起出去玩吧。"),
    ("zh", "我有点难过，因为我的好朋友搬家了。"),
    ("zh", "你喜欢听故事吗？我给你讲一个吧。"),
    ("zh", "别担心，我会一直陪着你的。"),
]


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备 = {device}")

    state = torch.load(CKPT, map_location="cpu")
    model = MemoraModel(vocab_size=VOCAB, dim=DIM, n_layers=LAYERS)
    model.load_state_dict(state["model"] if isinstance(state, dict) else state)
    model = model.to(device)
    model.eval()
    opt_step = state.get("opt_step") if isinstance(state, dict) else "N/A"
    print(f"已加载 {CKPT}（opt_step = {opt_step}）")

    eos = tok.eos_token_id
    print(f"共 {len(PROMPTS)} 条 prompt，逐条生成（max_new_tokens=40, temperature=0.8）...\n")
    for i, (lang, prompt) in enumerate(PROMPTS, 1):
        ids = tok.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(inp, max_new_tokens=40, temperature=0.8, eos_token_id=eos)
        gen_text = tok.decode(out[0].tolist(), skip_special_tokens=True)
        print(f"[{i:>2}/{len(PROMPTS)}] ({lang}) 生成：")
        print(f"      {gen_text}\n")


if __name__ == "__main__":
    main()
