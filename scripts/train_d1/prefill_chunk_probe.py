"""验证「分块 prefill」能否消掉 4-bit 下的线性临时显存（CP5 上下文报告的跟进）。"""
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
model.eval()
fill = "第{n}段记录：城市边缘的旧工厂区有一排红砖墙和生锈的钢架，工程师在这里调试设备并记录数据。" * 3

def build(n_tokens):
    toks = []
    i = 0
    while len(toks) < n_tokens:
        toks += proc.tokenizer(fill.format(n=i), add_special_tokens=False)["input_ids"]
        i += 1
    return torch.tensor([toks[:n_tokens]], device="cuda")

for n in [65536, 120000]:
    ids = build(n)
    for chunk in [0, 4096]:          # chunk=0 表示一次性 prefill
        gc_ok = True
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated() / 2**30
        try:
            with torch.inference_mode():
                if chunk == 0:
                    model(input_ids=ids, use_cache=True)
                else:
                    past = None
                    for s in range(0, n, chunk):
                        out = model(input_ids=ids[:, s:s+chunk], past_key_values=past, use_cache=True)
                        past = out.past_key_values
            torch.cuda.synchronize()
            pk = torch.cuda.max_memory_allocated() / 2**30
            print(f"n={n} chunk={chunk or 'full'} OK peak={pk:.2f}G (+{pk-base:.2f}G over weights) "
                  f"kv={n*40960/2**30:.2f}G", flush=True)
        except Exception as e:
            print(f"n={n} chunk={chunk or 'full'} FAIL {type(e).__name__}: {str(e)[:160]}", flush=True)
            torch.cuda.empty_cache()
