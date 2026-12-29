import torch, time
from PIL import Image, ImageDraw
from transformers import Zaya1VLForConditionalGeneration, Zaya1VLProcessor
import os

P = "/root/rivermind-data/poc/zaya1-vl-8b"
device = "cuda"
OUT = "/root/rivermind-data/poc/frames"
os.makedirs(OUT, exist_ok=True)

# generate 3 synthetic frames (simple animated ball across a canvas, with a text label)
paths = []
for i, x in enumerate([60, 180, 300]):
    im = Image.new("RGB", (640, 480), (20, 24, 32))
    d = ImageDraw.Draw(im)
    d.rectangle([40, 40, 600, 440], outline=(80, 80, 80), width=2)
    d.ellipse([x, 200, x + 80, 280], fill=(230, 90, 60))
    d.text((60, 380), f"frame {i + 1}/3", fill=(200, 200, 200))
    p = f"{OUT}/frame_{i + 1}.png"
    im.save(p)
    paths.append(p)
print("frames", paths)

t0 = time.time()
processor = Zaya1VLProcessor.from_pretrained(P, temporal_patch_size=1)
model = Zaya1VLForConditionalGeneration.from_pretrained(P, device_map=device, torch_dtype=torch.bfloat16)
print("load_s", round(time.time() - t0, 1))

imgs = [Image.open(p).convert("RGB") for p in paths]
content = [{"type": "image", "image": im, "max_pixels": 8000 * 28 * 28, "min_pixels": 10 * 28 * 28} for im in imgs]
content.append({"type": "text", "text": "这 3 张图是一段动画的连续截帧。请描述每张图里红色圆形的位置变化，并判断动作方向是否连贯。"})
conv = [{"role": "user", "content": content}]
prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
from qwen_vl_utils import process_vision_info
images, _ = process_vision_info(conv)
inputs = processor(text=prompt, images=images, add_special_tokens=True, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
print("input_tokens", inputs["input_ids"].shape[-1], "pixel_values", tuple(inputs["pixel_values"].shape))
t0 = time.time()
out = model.generate(**inputs, max_new_tokens=200)
n = out[0].shape[-1] - inputs["input_ids"].shape[-1]
print("gen_s", round(time.time() - t0, 1), "tokens", n, "tok/s", round(n / (time.time() - t0), 1))
print("OUTPUT:", processor.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
print("vram_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
