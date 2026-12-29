import os
os.environ["USE_HUB_KERNELS"] = "NO"
import torch, time, traceback
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModel, BitsAndBytesConfig

P = "/root/rivermind-data/poc/kimi-vl-a3b-thinking"
FRAMES_DIR = "/root/rivermind-data/poc/frames"
device = "cuda"
# BF16 约 33GB 超过 24GB 显存，用 NF4 4-bit 量化加载（约 10GB）
BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)


def make_frames():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    paths = []
    for i, x in enumerate([60, 180, 300]):
        p = f"{FRAMES_DIR}/frame_{i + 1}.png"
        if not os.path.exists(p):
            im = Image.new("RGB", (640, 480), (20, 24, 32))
            d = ImageDraw.Draw(im)
            d.rectangle([40, 40, 600, 440], outline=(80, 80, 80), width=2)
            d.ellipse([x, 200, x + 80, 280], fill=(230, 90, 60))
            d.text((60, 380), f"frame {i + 1}/3", fill=(200, 200, 200))
            im.save(p)
        paths.append(p)
    return paths


def chat(model, processor, content, max_new_tokens=256):
    conv = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    images = [c["image"] for c in content if c.get("type") == "image"]
    if images:
        inputs = processor(text=prompt, images=images, return_tensors="pt")
    else:
        inputs = processor(text=prompt, return_tensors="pt")
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    n = out[0].shape[-1] - inputs["input_ids"].shape[-1]
    dt = time.time() - t0
    text = processor.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return text, n, dt, inputs["input_ids"].shape[-1]


paths = make_frames()
print("frames ready:", len(paths))

t0 = time.time()
processor = AutoProcessor.from_pretrained(P, trust_remote_code=True)
model = AutoModel.from_pretrained(P, device_map=device, quantization_config=BNB, trust_remote_code=True)
print("load_s", round(time.time() - t0, 1), "vram_GB", round(torch.cuda.memory_allocated() / 1e9, 2))

# --- TEXT ---
try:
    txt, n, dt, ni = chat(model, processor, [{"type": "text", "text": "用一句话介绍你自己。"}])
    print(f"[TEXT] gen_s {dt:.1f} tokens {n} tok/s {n / dt:.1f}")
    print("OUTPUT:", txt[:800])
except Exception:
    print("[TEXT] FAIL", traceback.format_exc()[-500:])

# --- SVG CODE ---
try:
    txt, n, dt, ni = chat(model, processor, [{"type": "text", "text":
        "请只输出一个完整的 SVG 代码：画布 400x300，一个红色圆形从左向右移动的 CSS 动画，顶部有标题文字\"移动演示\"。不要解释。"}],
        max_new_tokens=768)
    print(f"[SVG] gen_s {dt:.1f} tokens {n} tok/s {n / dt:.1f}")
    print("OUTPUT:", txt[:1200])
except Exception:
    print("[SVG] FAIL", traceback.format_exc()[-500:])

# --- FRAMES ---
try:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    content = [{"type": "image", "image": im} for im in imgs]
    content.append({"type": "text", "text": "这 3 张图是一段动画的连续截帧。请描述每张图里红色圆形的位置变化，并判断动作方向是否连贯。"})
    txt, n, dt, ni = chat(model, processor, content, max_new_tokens=400)
    print(f"[FRAMES] input_tokens {ni} gen_s {dt:.1f} tokens {n} tok/s {n / dt:.1f}")
    print("OUTPUT:", txt[:1200])
except Exception:
    print("[FRAMES] FAIL", traceback.format_exc()[-500:])

# --- PEFT（量化底座上挂 LoRA = QLoRA 路线验证） ---
try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model)
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
    pm = get_peft_model(model, lcfg)
    trainable, total = pm.get_nb_trainable_parameters()
    print(f"[PEFT] trainable {trainable} / {total} = {trainable / total * 100:.2f}%")
    pm.train()
    print("[PEFT] train mode OK")
except Exception:
    print("[PEFT] FAIL", traceback.format_exc()[-500:])

print("vram_peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
