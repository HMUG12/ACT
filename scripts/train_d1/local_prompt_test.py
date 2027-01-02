"""本机（8GB 显存）跑一条自由提示词，看训练后的模型实际能产出什么。

与云端 eval_bank.py 同一套加载/生成口径：
  4-bit NF4 量化（double quant）+ LoRA adapter + chat template（enable_thinking=False）
  贪心解码 do_sample=False；可选 repetition_penalty（与 CP8d 相同，默认 1.1）
差别：显存只有 8GB 且桌面占了一部分，用 device_map="auto" + max_memory 把放不下的层
      自动卸载到 CPU，慢但能跑。

用法：
  python scripts/train_d1/local_prompt_test.py --adapter data/memore-d1/train/out_v2clean_e2/epoch2 \
      --prompt "..." --max-new-tokens 4096 --out data/memore-d1/train/local_test/prompt_homepage_v1.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "F:/Memore-D1-20261229/base_model/GLM-4.6V-Flash"


def build_text(processor, prompt: str) -> str:
    try:
        return processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=str(ROOT / "data/memore-d1/train/out_v2clean_e2/epoch2"),
                    help="LoRA adapter 目录；none 表示只测基座")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--gpu-gib", type=float, default=None,
                    help="给 GPU 的显存上限（默认读空闲显存再留 0.7GiB 余量）")
    ap.add_argument("--smoke", type=int, default=0, help=">0 时只生成这么多 token 测速，不写 out")
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    free_gb = torch.cuda.mem_get_info()[0] / 1024**3
    total_gb = torch.cuda.mem_get_info()[1] / 1024**3
    gpu_gib = a.gpu_gib or max(2.0, free_gb - 0.7)
    print(f"cuda free={free_gb:.2f}G total={total_gb:.2f}G -> gpu budget={gpu_gib:.2f}G", flush=True)

    print("loading processor...", flush=True)
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    from transformers import AutoConfig
    # 本地 transformers 4.57 从 rope_scaling/rope_theta 读 RoPE 配置；模型 config.json 用的是
    # transformers 5.x 的 rope_parameters 字段，直接加载会让 rope_scaling=None（generate 时 TypeError）。
    # 这里按 rope_parameters 的原始取值补成 4.57 认的字段。
    cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    tc = getattr(cfg, "text_config", cfg)
    rp = getattr(tc, "rope_parameters", None) or {
        "mrope_section": [8, 12, 12], "rope_theta": 500000,
        "rope_type": "default", "partial_rotary_factor": 0.5}
    if getattr(tc, "rope_scaling", None) is None:
        tc.rope_scaling = {
            "rope_type": rp.get("rope_type", "default"),
            "mrope_section": list(rp.get("mrope_section") or [8, 12, 12]),
        }
    if rp.get("rope_theta"):
        tc.rope_theta = float(rp["rope_theta"])  # 4.57 默认 10000，必须覆盖成模型真实的 500000
    print(f"rope patched: scaling={getattr(tc, 'rope_scaling', None)} rope_theta={getattr(tc, 'rope_theta', None)}", flush=True)

    print("loading model (4bit nf4, cpu offload allowed)...", flush=True)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, config=cfg, trust_remote_code=True, quantization_config=bnb,
        device_map="auto", max_memory={0: f"{gpu_gib:.1f}GiB", "cpu": "40GiB"},
        attn_implementation="sdpa", low_cpu_mem_usage=True)
    print(f"model loaded in {time.time() - t0:.1f}s", flush=True)
    if hasattr(model, "hf_device_map"):
        devs = list(model.hf_device_map.values())
        n_gpu = sum(1 for d in devs if str(d).startswith("cuda") or d == 0)
        print(f"layers on gpu={n_gpu}/{len(devs)}; max_memory:{model.get_memory_footprint() / 1024**3:.2f}G", flush=True)

    if a.adapter and a.adapter != "none":
        print("loading adapter...", flush=True)
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    # 本机 transformers 4.57 的 GLM-4V RoPE 不认 partial_rotary_factor=0.5（它把 head_dim=128 全做旋转，
    # 而模型真实配置只旋转前 64 维、后 64 维直通）。按原始 rope_parameters 重算 inv_freq 长度=32：
    #   rotary_dim = 128 * 0.5 = 64，inv_freq = theta^(-arange(0,64,2)/64)，theta=500000
    from transformers.models.glm4v import modeling_glm4v as gm
    rotary_dim = 64
    inv = 1.0 / (500000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    patched = 0
    for _name, _mod in model.named_modules():
        if isinstance(_mod, gm.Glm4vTextRotaryEmbedding):
            _mod.inv_freq = inv.to(_mod.inv_freq.device)
            _mod.original_inv_freq = _mod.inv_freq
            patched += 1
    print(f"partial-rotary patch: {patched} text rotary modules -> inv_freq dim {inv.numel()}", flush=True)

    tok = getattr(proc, "tokenizer", proc)  # 本机 transformers 把 AutoProcessor 解析成 tokenizer
    text = build_text(proc, a.prompt)
    inputs = proc(text=[text], return_tensors="pt")
    dev = getattr(model, "device", None) or torch.device("cuda")
    keep = ("input_ids", "attention_mask")  # 纯文本输入，丢掉 token_type_ids 等 generate 不认的键
    inputs = {k: v.to(dev) for k, v in inputs.items() if k in keep}
    input_len = int(inputs["input_ids"].shape[1])
    print(f"prompt tokens={input_len} input_device={dev}", flush=True)

    from transformers import StoppingCriteria, StoppingCriteriaList

    class ProgressLogger(StoppingCriteria):
        def __init__(self, every=128):
            self.every = every
            self.n = 0
            self.t0 = time.time()

        def __call__(self, input_ids, scores, **kwargs):
            self.n += 1
            if self.n % self.every == 0:
                dt = max(time.time() - self.t0, 1e-9)
                print(f"  .. {self.n} tokens, {self.n / dt:.2f} tok/s, {dt:.0f}s", flush=True)
            return False

    budget = a.smoke if a.smoke else a.max_new_tokens
    gkw = {}
    if a.repetition_penalty and a.repetition_penalty > 1.0:
        gkw["repetition_penalty"] = float(a.repetition_penalty)
    print("generating...", flush=True)
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=budget, do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            stopping_criteria=StoppingCriteriaList([ProgressLogger()]), **gkw)
    dt = time.time() - t1
    new_ids = out[0][input_len:]
    n_new = int(new_ids.shape[0])
    txt = tok.decode(new_ids, skip_special_tokens=True)
    print(f"generated {n_new} tokens in {dt:.1f}s ({n_new / max(dt, 1e-9):.2f} tok/s)", flush=True)

    if a.smoke:
        print("SMOKE OUTPUT HEAD:", txt[:200].replace("\n", " "), flush=True)
        return

    tail = re.compile(r"(?:<\|[^|<>\s]{1,40}\|>)+\s*$")
    clean = tail.sub("", txt.strip()).strip()
    truncated = n_new >= a.max_new_tokens or not (
        clean.endswith("</html>") or clean.endswith("</svg>") or clean.endswith("```"))

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": a.model, "adapter": a.adapter, "prompt": a.prompt,
        "max_new_tokens": a.max_new_tokens, "repetition_penalty": a.repetition_penalty,
        "do_sample": False, "n_new_tokens": n_new, "elapsed_s": round(dt, 1),
        "tok_per_s": round(n_new / max(dt, 1e-9), 2),
        "char_len": len(txt), "truncated": bool(truncated), "output": txt,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED {out_path} chars={len(txt)} truncated={truncated}", flush=True)


if __name__ == "__main__":
    main()
