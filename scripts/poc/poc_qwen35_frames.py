import os
os.environ["USE_HUB_KERNELS"] = "NO"
import torch, time
from PIL import Image
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor

P = "/root/rivermind-data/poc/qwen3.5-9b"
FRAMES = ["/root/rivermind-data/poc/frames/frame_1.png", "/root/rivermind-data/poc/frames/frame_2.png", "/root/rivermind-data/poc/frames/frame_3.png"]
device = "cuda"

t0 = time.time()
processor = AutoProcessor.from_pretrained(P)
model = Qwen3_5ForConditionalGeneration.from_pretrained(P, device_map=device, dtype=torch.bfloat16)
print("load_s", round(time.time() - t0, 1), "vram_GB", round(torch.cuda.memory_allocated() / 1e9, 2))

imgs = [Image.open(p).convert("RGB") for p in FRAMES]
content = [{"type": "image", "image": im, "max_pixels": 8000 * 28 * 28, "min_pixels": 10 * 28 * 28} for im in imgs]
content.append({"type": "text", "text": "这 3 张图是一段动画的连续截帧。请描述每张图里红色圆形的位置变化，并判断动作方向是否连贯。"})
conv = [{"role": "user", "content": content}]
prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
from qwen_vl_utils import process_vision_info
images, _ = process_vision_info(conv)
inputs = processor(text=prompt, images=images, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
print("input_tokens", inputs["input_ids"].shape[-1])
t0 = time.time()
out = model.generate(**inputs, max_new_tokens=256)
n = out[0].shape[-1] - inputs["input_ids"].shape[-1]
print("gen_s", round(time.time() - t0, 1), "tokens", n, "tok/s", round(n / (time.time() - t0), 1))
print("OUTPUT:", processor.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
print("vram_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
