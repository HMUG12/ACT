"""查清 GLM-4.6V-Flash 4-bit 下真实 KV 每 token 字节数（CP5 上下文报告的跟进）。"""
import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

M = "/root/rivermind-data/poc/glm-4.6v-flash"
proc = AutoProcessor.from_pretrained(M, trust_remote_code=True)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForImageTextToText.from_pretrained(
    M, quantization_config=bnb, device_map="cuda", trust_remote_code=True,
    attn_implementation="sdpa")
cfg = model.config.text_config
print("runtime kv heads:", getattr(cfg, "num_key_value_heads", None),
      "heads:", cfg.num_attention_heads, "hidden:", cfg.hidden_size,
      "layers:", cfg.num_hidden_layers, flush=True)

toks = proc.tokenizer("你好 " * 1200, return_tensors="pt")["input_ids"].cuda()
print("tokens:", toks.shape[1], flush=True)
torch.cuda.reset_peak_memory_stats()
base = torch.cuda.memory_allocated() / 2**30
with torch.inference_mode():
    out = model(input_ids=toks, use_cache=True)
torch.cuda.synchronize()
pk = torch.cuda.max_memory_allocated() / 2**30
past = out.past_key_values
def walk(o, depth=0):
    if isinstance(o, torch.Tensor):
        return [(tuple(o.shape), str(o.dtype))]
    if isinstance(o, (list, tuple)):
        r = []
        for x in o[:2]:
            r += walk(x, depth + 1)
        return r
    return [str(type(o))]
samples = walk(past)
print("past type:", type(past).__name__, "sample shapes:", samples[:4], flush=True)
nbytes = 0
def sum_bytes(o):
    if isinstance(o, torch.Tensor):
        return o.numel() * o.element_size()
    if isinstance(o, (list, tuple)):
        return sum(sum_bytes(x) for x in o)
    try:
        return sum(sum_bytes(x) for x in o)  # Cache objects iterable of layers
    except Exception:
        return 0
try:
    for layer in past:
        nbytes += sum_bytes(layer)
except Exception as e:
    print("iter err", e)
n = toks.shape[1]
print(f"base_vram={base:.2f}G peak={pk:.2f}G delta={pk-base:.2f}G", flush=True)
print(f"kv_bytes={nbytes/2**30:.2f}G per_token={nbytes/max(n,1):.0f}B ({nbytes/max(n,1)/1024:.1f}KB)", flush=True)
