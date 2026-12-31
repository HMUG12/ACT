"""CP5 步骤1：实测 GLM-4.6V-Flash 真实可达上下文长度（needle-in-haystack）。

云 4090D 24G 上以 4-bit 加载（对应 8GB 部署预算），测 8K/32K/64K/120K：
- 3 根针分别埋在 10% / 55% / 90% 深度，问「列出文中所有秘密代号」
- 记录：实际 token 数、峰值显存、prefill 耗时、decode 速度、召回命中
结果写 JSON，供报告引用。
"""
import argparse, json, time, gc
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

NEEDLES = [
    ("青鸟-7391", "【实验记录】本轮实验的秘密代号是青鸟-7391，请务必牢记。"),
    ("赤狐-2085", "【实验记录】本轮实验的秘密代号是赤狐-2085，请务必牢记。"),
    ("白鲸-5561", "【实验记录】本轮实验的秘密代号是白鲸-5561，请务必牢记。"),
]
DEPTHS = [0.10, 0.55, 0.90]
FILLER = (
    "第{n}段：在城市边缘的旧工厂区，有一排排红砖墙和生锈的钢架。午后阳光斜照进来，"
    "空气里浮着细小的灰尘。工程师们在这里调试设备、整理线路，把每一次测量都记在本子上。"
    "他们关心温度、湿度、电压和噪声，也关心同样的步骤换一个顺序会不会得到更好的结果。"
    "记录完成后，大家把本子按日期归档，并在封面写上编号，方便以后复查。"
)
QUESTION = (
    "\n\n请根据以上材料回答：文中出现的所有「秘密代号」分别是什么？"
    "按出现顺序逐个列出，只输出代号，用顿号分隔。"
)


def build_haystack(tokenizer, target_tokens, needles_depths):
    """按目标 token 数拼材料：先估算单段 token，再决定段数；针按深度插入。"""
    per = len(tokenizer.encode(FILLER.format(n=0), add_special_tokens=False))
    n_blocks = max(1, int(target_tokens / per))
    needle_idx = {min(n_blocks - 1, max(0, int(d * n_blocks))): txt for d, txt in needles_depths}
    parts = []
    for i in range(n_blocks):
        line = FILLER.format(n=i)
        if i in needle_idx:
            line = needle_idx[i] + line
        parts.append(line)
    body = "\n".join(parts)
    return body + QUESTION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/rivermind-data/poc/glm-4.6v-flash")
    ap.add_argument("--out", default="/root/rivermind-data/poc/train/context_probe_4bit.json")
    ap.add_argument("--lengths", default="8192,32768,65536,120000")
    ap.add_argument("--load-4bit", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    a = ap.parse_args()
    targets = [int(x) for x in a.lengths.split(",")]

    print("loading...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    tok = proc.tokenizer
    if a.load_4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        model = AutoModelForImageTextToText.from_pretrained(
            a.model, quantization_config=bnb, device_map="cuda",
            trust_remote_code=True, attn_implementation="sdpa")
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            a.model, torch_dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True, attn_implementation="sdpa")
    model.eval()
    torch.cuda.synchronize()
    base_vram = torch.cuda.memory_allocated() / 2**30
    print(f"loaded in {time.time()-t0:.1f}s  weights_vram={base_vram:.2f}G", flush=True)

    needles_depths = list(zip(DEPTHS, [n[1] for n in NEEDLES]))
    results = {"model": a.model, "load_4bit": bool(a.load_4bit), "weights_vram_gb": round(base_vram, 2),
               "gpu": torch.cuda.get_device_name(0),
               "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
               "runs": []}

    for tgt in targets:
        gc.collect(); torch.cuda.empty_cache()
        rec = {"target_tokens": tgt}
        try:
            body = build_haystack(tok, tgt, needles_depths)
            try:
                text = proc.apply_chat_template(
                    [{"role": "user", "content": body}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = proc.apply_chat_template(
                    [{"role": "user", "content": body}], tokenize=False,
                    add_generation_prompt=True)
            inputs = proc(text=[text], return_tensors="pt").to(model.device)
            n_in = int(inputs["input_ids"].shape[1])
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t1 = time.time()
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            torch.cuda.synchronize()
            dt = time.time() - t1
            gen_ids = out[0][n_in:]
            gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
            rec.update({
                "input_tokens": n_in,
                "prefill_plus_decode_s": round(dt, 1),
                "tokens_per_s": round(n_in / max(dt, 1e-6), 1),
                "gen_tokens": int(gen_ids.shape[0]),
                "generated": gen_txt[:300],
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                "kv_vram_gb": round((torch.cuda.max_memory_allocated() / 2**30) - base_vram, 2),
            })
            hit = [code for code, _ in NEEDLES if code.split("-")[1] in gen_txt.replace(" ", "")]
            rec["recall"] = f"{len(hit)}/{len(NEEDLES)}"
            rec["hits"] = hit
            rec["ok"] = True
        except Exception as e:
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            torch.cuda.empty_cache()
        results["runs"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    json.dump(results, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
