"""REAL-080 轨道2 语料调研 v2：用 huggingface_hub API 查询候选数据集"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "F:\\hf_cache"

from huggingface_hub import HfApi  # noqa: E402

api = HfApi(endpoint="https://hf-mirror.com")
CANDIDATES = [
    "PygmalionAI/PIPPA",
    "xywang1/OpenCharacter",
    "zjunlp/CharacterLLM",
    "Neph0s/CoSER",
    "Dellino/ShareGPT-Roleplay",
]

for ds in CANDIDATES:
    try:
        info = api.dataset_info(ds, files_metadata=True)
        print(f"### {ds}")
        print("  license :", info.card_data.license if info.card_data else None)
        print("  private :", info.private)
        print("  downloads:", info.downloads)
        print("  files   :", [f.rfilename for f in info.siblings][:6])
        print()
    except Exception as e:
        print(f"### {ds} -> ERROR: {type(e).__name__}: {e}")
        print()
