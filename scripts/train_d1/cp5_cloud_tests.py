"""CP5 云端补测：8GB 档显存上限 + 120K 召回（分块 prefill + 手动解码）。

测三件事：
  T1 把 PyTorch 可用显存限到 8GB：分块 prefill + 解码，16K / 32K 能否跑（fp16 KV）
  T2 解除限制：120K 三针 needle 召回（分块 prefill + 贪心解码），之前只验了显存
  结果写 JSON。
"""
import os, sys, json, time, gc
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from context_probe import NEEDLES, DEPTHS, QUESTION, FILLER, build_haystack  # noqa: E402

M = "/root/rivermind-data/poc/glm-4.6v-flash"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/rivermind-data/poc/train/cp5_cloud_tests.json"
CHUNK = int(os.environ.get("CHUNK", "4096"))
TESTS = os.environ.get("TESTS", "t1,t2")
TOTAL = torch.cuda.get_device_properties(0).total_memory
GB = 2**30


def load():
    proc = AutoProcessor.from_pretrained(M, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        M, quantization_config=bnb, device_map="cuda", trust_remote_code=True,
        attn_implementation="sdpa")
    model.eval()
    return proc, model


def chunked_prefill(model, ids, past=None):
    """分块 prefill；每块只保留最后 1 个位置的 logits（否则每块都会为全部 4096 个位置
    算一遍 151552 词表 → 1.16 GiB/块 的临时缓冲，8GB 档直接被它挤爆）。"""
    n = ids.shape[1]
    out = None
    for s in range(0, n, CHUNK):
        try:
            out = model(input_ids=ids[:, s:s + CHUNK], past_key_values=past, use_cache=True,
                        logits_to_keep=1)
        except TypeError:
            out = model(input_ids=ids[:, s:s + CHUNK], past_key_values=past, use_cache=True)
        past = out.past_key_values
    return out, past


def greedy_decode(model, proc, first_logits, past, max_new=40):
    tok = proc.tokenizer
    nxt = int(first_logits[0, -1].argmax().item())
    out_ids = [nxt]
    for _ in range(max_new - 1):
        o = model(input_ids=torch.tensor([[nxt]], device="cuda"), past_key_values=past, use_cache=True)
        past = o.past_key_values
        nxt = int(o.logits[0, -1].argmax().item())
        if nxt in tok.eos_token_id if isinstance(tok.eos_token_id, list) else nxt == tok.eos_token_id:
            break
        out_ids.append(nxt)
    return tok.decode(out_ids, skip_special_tokens=True), out_ids


def run_case(model, proc, n_tokens, cap_gb, label, needles=True):
    gc.collect(); torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * GB / TOTAL)) if cap_gb else None
    rec = {"label": label, "target_tokens": n_tokens, "cap_gb": cap_gb}
    t0 = time.time()
    try:
        if needles:
            body = build_haystack(proc.tokenizer, n_tokens, list(zip(DEPTHS, [x[1] for x in NEEDLES])))
            text = proc.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        else:
            text = proc.tokenizer.decode(list(range(1000, 1000 + n_tokens)))
        ids = proc(text=[text], return_tensors="pt")["input_ids"].cuda()
        rec["input_tokens"] = int(ids.shape[1])
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            out, past = chunked_prefill(model, ids)
            ans, gen_ids = greedy_decode(model, proc, out.logits, past, max_new=40)
        torch.cuda.synchronize()
        rec.update({"ok": True, "seconds": round(time.time() - t0, 1),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
                    "gen_tokens": len(gen_ids), "answer": ans[:120]})
        if needles:
            hit = [c for c, _ in NEEDLES if c.split("-")[1] in ans.replace(" ", "")]
            rec["recall"] = f"{len(hit)}/{len(NEEDLES)}"
            rec["hits"] = hit
    except Exception as e:
        rec.update({"ok": False, "error": f"{type(e).__name__}: {str(e)[:220]}"})
        torch.cuda.empty_cache()
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def main():
    proc, model = load()
    results = {"model": M, "gpu_total_gb": round(TOTAL / GB, 2), "chunk": CHUNK, "runs": []}
    if "t1" in TESTS:
        # T1：8GB 档（fp16 KV，分块 prefill）
        results["runs"].append(run_case(model, proc, 16384, 8.0, f"8GB_cap_16K_fp16kv_chunk{CHUNK}"))
        results["runs"].append(run_case(model, proc, 32768, 8.0, f"8GB_cap_32K_fp16kv_chunk{CHUNK}"))
        results["runs"].append(run_case(model, proc, 8192, 8.0, f"8GB_cap_8K_fp16kv_chunk{CHUNK}"))
    if "t2" in TESTS:
        # T2：解除限制，120K 召回
        results["runs"].append(run_case(model, proc, 120000, None, "noCap_120K_recall"))
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("SAVED", OUT, flush=True)


if __name__ == "__main__":
    main()
