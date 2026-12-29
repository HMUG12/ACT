import torch, time
from transformers import Zaya1VLForConditionalGeneration, Zaya1VLProcessor

P = "/root/rivermind-data/poc/zaya1-vl-8b"
device = "cuda"
t0 = time.time()
processor = Zaya1VLProcessor.from_pretrained(P, temporal_patch_size=1)
model = Zaya1VLForConditionalGeneration.from_pretrained(P, device_map=device, torch_dtype=torch.bfloat16)
print("load_s", round(time.time() - t0, 1), "vram_GB", round(torch.cuda.memory_allocated() / 1e9, 2))

conv = [{"role": "user", "content": [{"type": "text", "text": "用一句话介绍你自己。"}]}]
prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
inputs = processor(text=prompt, add_special_tokens=True, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
t0 = time.time()
out = model.generate(**inputs, max_new_tokens=128)
n = out[0].shape[-1] - inputs["input_ids"].shape[-1]
dt = time.time() - t0
print("gen_s", round(dt, 1), "tokens", n, "tok/s", round(n / dt, 1))
print("OUTPUT:", processor.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
