"""Mini SFT 验收：加载 QLoRA adapter 生成样本，与基座对照，输出 JSON 供本地验证器判定。"""
import argparse, json, os, time
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

PROMPTS = [
    ("A_svg_illustration", "画一只在池塘边打盹的橘猫，扁平矢量插画风格。只输出 ```svg 代码块。"),
    ("A_svg_illustration", "画一座雪山脚下的小木屋，黄昏，简洁矢量插画。只输出 ```svg 代码块。"),
    ("A_svg_animation", "一个红球从左向右匀速移动，时长3秒。要求：提供 window.renderAt(t)，t 为 0..1，画面完全由 t 驱动，不读取系统时钟，不留跨帧状态，随机必须种子化，无外部依赖，画布 400x300。只输出 ```html 代码块。"),
    ("A_svg_animation", "月亮从地平线缓缓升起的夜空，时长4秒。要求：提供 window.renderAt(t)，t 为 0..1，画面完全由 t 驱动，不读取系统时钟，不留跨帧状态，随机必须种子化，无外部依赖，画布 400x300。只输出 ```html 代码块。"),
    ("A_webui_page", "做一个天气卡片页面，显示温度、湿度和未来三天预报。要求：语义化 HTML + 现代 CSS，无外部 CDN 依赖，适配 800px 视口，严禁横向溢出，内容居中，box-sizing:border-box。只输出 ```html 代码块。"),
    ("A_webui_page", "做一个个人作品集展示页，卡片网格布局。要求：语义化 HTML + 现代 CSS，无外部 CDN 依赖，适配 800px 视口，严禁横向溢出，box-sizing:border-box。只输出 ```html 代码块。"),
]


def gen(model, processor, prompt, max_new_tokens):
    text = processor.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id)
    return processor.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/rivermind-data/poc/glm-4.6v-flash")
    ap.add_argument("--adapter", default="/root/rivermind-data/poc/train/out/epoch2")
    ap.add_argument("--out", default="/root/rivermind-data/poc/train/eval_epoch2.json")
    ap.add_argument("--max-new-tokens", type=int, default=1400)
    a = ap.parse_args()

    print("loading base...", flush=True)
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    base = AutoModelForImageTextToText.from_pretrained(
        a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa")
    results = []
    if a.adapter and a.adapter != "none":
        print("loading adapter...", flush=True)
        model = PeftModel.from_pretrained(base, a.adapter)
    else:
        model = base
    model.eval()
    for i, (subtask, prompt) in enumerate(PROMPTS):
        t0 = time.time()
        txt = gen(model, proc, prompt, a.max_new_tokens)
        print(f"[{i+1}/{len(PROMPTS)}] {subtask} {len(txt)} chars {time.time()-t0:.1f}s", flush=True)
        results.append({"subtask": subtask, "prompt": prompt, "output": txt})
    json.dump({"adapter": a.adapter, "results": results},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
