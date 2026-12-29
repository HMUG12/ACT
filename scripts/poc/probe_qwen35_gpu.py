import torch, traceback, sys
from transformers import Qwen3_5ForConditionalGeneration

P = "/root/rivermind-data/poc/qwen3.5-9b"
try:
    model = Qwen3_5ForConditionalGeneration.from_pretrained(P, device_map="cuda", dtype=torch.bfloat16)
    print("MODEL_OK_CUDA", flush=True)
except Exception:
    traceback.print_exc()
    sys.exit(1)
