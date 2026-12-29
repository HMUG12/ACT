import os, sys
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor

P = "/root/rivermind-data/poc/qwen3.5-9b"
try:
    processor = AutoProcessor.from_pretrained(P)
    print("PROCESSOR_OK", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(P, device_map="cpu", dtype="auto", low_cpu_mem_usage=True)
    print("MODEL_OK_CPU", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
