"""用训练好的 LoRA 生成指定 prompt 的成品网页，输出纯文本供本地提取与渲染。"""
import argparse, json, time
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/rivermind-data/poc/glm-4.6v-flash")
    ap.add_argument("--adapter", default="/root/rivermind-data/poc/train/out/epoch2")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=2600)
    a = ap.parse_args()

    prompt = open(a.prompt_file, encoding="utf-8").read().strip()
    print("loading...", flush=True)
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    base = AutoModelForImageTextToText.from_pretrained(
        a.model, trust_remote_code=True, dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, a.adapter).eval() if a.adapter and a.adapter != "none" else base.eval()
    text = proc.apply_chat_template([{"role": "user", "content": prompt}],
                                    tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
                             pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id)
    gen = proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"generated {len(gen)} chars in {time.time()-t0:.1f}s", flush=True)
    json.dump({"prompt": prompt, "output": gen, "adapter": a.adapter},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
