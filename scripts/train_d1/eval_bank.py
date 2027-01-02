"""云端 GPU 题库评测：逐题生成并记录截断状态。

本机没有 GPU 时只做 py_compile / 静态检查，不执行模型加载。
用法（云端）：
  python scripts/train_d1/eval_bank.py --adapter none --out eval_bank_base.json
  python scripts/train_d1/eval_bank.py --adapter /root/rivermind-data/poc/train/out/epoch2 \
      --out eval_bank_epoch2.json --max-new-tokens 3000
"""
import argparse
import json
import re
import time
from pathlib import Path


def load_bank(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "subtask", "prompt"):
                if key not in row:
                    raise ValueError(f"{path}:{lineno} 缺少字段 {key}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} 是空题库")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("题库存在重复 id")
    return rows


def gen(model, processor, prompt, max_new_tokens, repetition_penalty=None):
    """与 eval_mini_qlora.gen 相同的 greedy 生成，同时返回新生成 token 数。"""
    import torch

    # GLM-4.6V-Flash 是 thinking 模型：不关 thinking 会把 token 预算耗在推理段、
    # 导致代码写到一半被截断（旧 6 题 6/6 围栏未闭合的主因之一）。
    # 模板不一定接受 enable_thinking 形参，照 context_probe.py 的已验证写法做 TypeError 回退。
    try:
        text = processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    input_len = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        gkw = {}
        if repetition_penalty is not None and repetition_penalty > 1.0:
            gkw["repetition_penalty"] = float(repetition_penalty)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
            **gkw,
        )
    new_ids = out[0][input_len:]
    txt = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
    return txt, int(new_ids.shape[0])


_SPECIAL_TAIL = re.compile(r"(?:<\|[^|<>\s]{1,40}\|>)+\s*$")


def is_truncated(text: str, generated_tokens: int, max_new_tokens: int, subtask: str | None = None) -> bool:
    """命中 token 上限，或没有以闭合围栏/</svg>/</html> 收尾（D/E 按 JSON 可解析判定）。

    2027-01-01 实测修正：adapter 会在闭合围栏后多输出 <|end_of_box|>，且 decode(skip_special_tokens=True)
    没能去掉，导致完整 JSON 被误判截断。这里先清尾部特殊 token，再按 subtask 判断。
    """
    if generated_tokens >= max_new_tokens:
        return True
    s = _SPECIAL_TAIL.sub("", (text or "").strip()).strip()
    if not s:
        return True
    if subtask and not subtask.startswith("A_"):
        body = s
        m = re.search(r"```(?:\w+)?\s*\n(.*?)```", s, re.S)
        if m:
            body = m.group(1).strip()
        else:
            if body.startswith("```"):
                body = body.split("\n", 1)[-1]
            if body.endswith("```"):
                body = body[:-3]
            body = body.strip()
        try:
            obj = json.loads(body)
        except Exception:  # noqa: BLE001
            return True
        return not isinstance(obj, (dict, list))
    if s.endswith("</svg>") or s.endswith("</html>"):
        return False
    if s.endswith("```"):
        # 至少要有开、闭两个围栏；单个结尾围栏不算闭合代码块。
        return s.count("```") < 2
    return True


def main():
    ap = argparse.ArgumentParser(description="Memore-D1 48 题题库云端生成")
    ap.add_argument("--model", default="/root/rivermind-data/poc/glm-4.6v-flash")
    ap.add_argument("--adapter", default="none",
                    help="LoRA adapter 目录；none 表示只测基座")
    ap.add_argument("--bank", default="scripts/train_d1/question_bank_v1.jsonl")
    ap.add_argument("--out", default="/root/rivermind-data/poc/train/eval_bank_v1.json")
    ap.add_argument("--max-new-tokens", type=int, default=3000)
    ap.add_argument("--no-resume", action="store_true", help="忽略已有输出重新生成（默认断点续跑）")
    ap.add_argument("--repetition-penalty", type=float, default=None,
                    help="可选：greedy 下的重复惩罚（默认关闭，与冻结协议一致）；诊断实验如 1.1")
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = load_bank(a.bank)
    print(f"loading base... bank={len(rows)} adapter={a.adapter}", flush=True)
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    base = AutoModelForImageTextToText.from_pretrained(
        a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa")
    if a.adapter and a.adapter != "none":
        print("loading adapter...", flush=True)
        model = PeftModel.from_pretrained(base, a.adapter)
    else:
        model = base
    model.eval()

    results = []
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 断点续跑：输出文件已存在且属于同一 adapter 时，跳过已完成的题（云机按小时计费，防止中断重来）
    done = {}
    if out_path.exists() and not a.no_resume:
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            if old.get("adapter") == a.adapter:
                done = {r["id"]: r for r in old.get("results", [])}
                print(f"resume: {len(done)} 题已完成，跳过", flush=True)
        except Exception:  # noqa: BLE001
            done = {}
    results.extend(done.values())
    for i, row in enumerate(rows, 1):
        if row["id"] in done:
            continue
        t0 = time.time()
        txt, n_new = gen(model, proc, row["prompt"], a.max_new_tokens, repetition_penalty=a.repetition_penalty)
        elapsed = time.time() - t0
        trunc = is_truncated(txt, n_new, a.max_new_tokens, subtask=row["subtask"])
        results.append({
            "id": row["id"],
            "subtask": row["subtask"],
            "prompt": row["prompt"],
            "output": txt,
            "char_len": len(txt),
            "truncated": bool(trunc),
            "elapsed_s": round(elapsed, 2),
        })
        # 逐题落盘（题序与题库一致，便于中断后接着跑）
        order = {r["id"]: k for k, r in enumerate(rows)}
        results.sort(key=lambda r: order.get(r["id"], 9999))
        payload = {"adapter": a.adapter, "max_new_tokens": a.max_new_tokens,
                   "repetition_penalty": a.repetition_penalty, "results": results}
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out_path)
        print(
            f"[{i}/{len(rows)}] {row['id']} {row['subtask']} chars={len(txt)} "
            f"tokens={n_new} truncated={trunc} {elapsed:.1f}s",
            flush=True,
        )

    payload = {
        "adapter": a.adapter,
        "max_new_tokens": a.max_new_tokens,
        "repetition_penalty": a.repetition_penalty,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"SAVED {out_path} | n={len(results)} truncated={sum(r['truncated'] for r in results)}/{len(results)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
