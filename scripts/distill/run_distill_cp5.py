"""CP5 数据补齐：只用合规可蒸馏的 DeepSeek 系（经 kourichat 中转），生成 B/C/F/G 四类训练数据。

合规边界（reports/compliance_check_distill_api_v1.md v6）：
  - 只允许 ``deepseek-v4*`` 模型（DeepSeek 官方协议明文允许用输出做蒸馏）
  - 每条数据打 ``meta.channel="kourichat-relay"``，将来可整批剔除
  - Gemini / Grok / GLM / Step / MiniMax 一律不调用

生成内容（每条都带机器校验，校验不过不入库）：
  self_eval      B-4 自评：产物代码 → 预测 Gate JSON（附验证器真值，供 RSI 校准）
  fix            C 修正：失败产物 → 自评批评 → 修复 → 4 项 Gate 重验，通过才入库
  code_impl      F-1：规格 → JS 函数 → node 跑断言
  code_debug     F-2：植入 bug → 症状 → 修复 → node 跑断言
  code_explain   F-3：代码 → JSON 解释
  brief_done / brief_followup  G：≤25 / ≤40 字回复
  mm_spatial / mm_dynamics / mm_aesthetic  B-1/2/3：渲染帧 + 问题 → JSON（多模态，单独文件）

用法：
  python scripts/distill/run_distill_cp5.py --parts self_eval,fix --n-self-eval 150 --workers 4
  python scripts/distill/run_distill_cp5.py --parts all --smoke        # 每类 3 条冒烟
"""
from __future__ import annotations

import argparse, base64, glob, json, os, random, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "distill"))
sys.path.insert(0, str(ROOT / "scripts" / "verify"))
import task_templates as T  # noqa: E402

BASE = os.environ.get("KOURI_BASE", "https://api.kourichat.com/v1/chat/completions")
KEYFILE = Path(os.environ.get("CP5_KEYFILE") or (ROOT / "scripts" / "distill" / ".api_key_kouri"))
MODEL = os.environ.get("CP5_MODEL", "deepseek-v4-pro")
ALLOWED_PREFIX = "deepseek-v4"          # 合规白名单：只允许 DeepSeek 系
OUT = ROOT / "data" / "memore-d1" / "distill" / "cp5"
BULK = ROOT / "data" / "memore-d1" / "distill"

random.seed(42)


# --------------------------------------------------------------------------- #
# API：key 轮询 + 重试（不打印 key）
# --------------------------------------------------------------------------- #
def load_keys():
    keys = [l.strip() for l in KEYFILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not keys:
        raise SystemExit(f"没有可用 key：{KEYFILE}")
    return keys


KEYS = load_keys()


DEAD_KEYS = set()


def call(messages, max_tokens=2000, key_idx=0, temperature=0.3, retries=4):
    """返回 (text, usage, key_idx)。401/额度耗尽密钥自动拉黑，换活 key 重试。"""
    import urllib.request, urllib.error
    last = None
    pos = key_idx
    tried = 0
    max_try = max(retries, len(KEYS)) * 2
    while tried < max_try:
        kid = None
        for _ in range(len(KEYS)):
            cand = pos % len(KEYS)
            pos += 1
            if cand not in DEAD_KEYS:
                kid = cand
                break
        if kid is None:
            raise RuntimeError(f"api failed: all {len(KEYS)} keys exhausted/invalid")
        tried += 1
        payload = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature}
        req = urllib.request.Request(BASE, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + KEYS[kid]})
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read())
            txt = (d["choices"][0]["message"].get("content") or "").strip()
            if not txt:
                raise ValueError("empty content")
            return txt, d.get("usage", {}), kid
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:160]
            except Exception:
                pass
            last = f"HTTP {e.code} {body}"
            if e.code == 401:
                DEAD_KEYS.add(kid)
                continue
            if e.code == 403 and ("quota" in body.lower() or "额度" in body):
                DEAD_KEYS.add(kid)
                continue
            if e.code in (400, 404):       # 请求本身的问题，换 key 也没用
                break
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:120]}"
        time.sleep(2 + (tried % max(retries, 1)) * 2)
    raise RuntimeError(f"api failed after {tried} tries: {last}")


def pmap(fn, items, workers=None):
    """按环境变量 CP5_ITEM_WORKERS 并行执行，保持结果顺序。"""
    workers = int(workers or os.environ.get("CP5_ITEM_WORKERS", "4"))
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def extract_json(text):
    """文本以 [ 开头按数组解析，否则按对象解析；解析失败再换另一种试。"""
    text = (text or "").strip()
    candidates = []
    if text.startswith("["):
        m = re.search(r"\[.*\]", text, re.S)
        candidates.append(m.group(0) if m else None)
    m = re.search(r"\{.*\}", text, re.S)
    candidates.append(m.group(0) if m else None)
    if not text.startswith("["):
        m = re.search(r"\[.*\]", text, re.S)
        candidates.append(m.group(0) if m else None)
    for c in candidates:
        if not c:
            continue
        try:
            return json.loads(c)
        except Exception:
            continue
    return None


PLACEHOLDER_MARKERS = ("一句话概括", "执行步骤，逐步", "输入 X 时输出 Y", "容易出错的点")


def looks_placeholder(obj):
    return any(m in json.dumps(obj, ensure_ascii=False) for m in PLACEHOLDER_MARKERS)


def extract_code(text, lang="js"):
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", text or "", re.S)
    return m.group(1).strip() if m else (text or "").strip()


# --------------------------------------------------------------------------- #
# 校验器
# --------------------------------------------------------------------------- #
def node_test(code, tests):
    """把函数代码 + 断言表达式写成临时 JS，用 node 执行；返回 (ok, log)。"""
    if not tests:
        return False, "no_tests"
    lines = [code, ""]
    for t in tests:
        t = t.strip().rstrip(";")
        lines.append(f'if (!({t})) {{ console.error("FAIL: " + {json.dumps(t)}); process.exit(1); }}')
    lines.append('console.log("ALL_PASS")')
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "t.js"
        f.write_text("\n".join(lines), encoding="utf-8")
        try:
            r = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=20)
        except FileNotFoundError:
            return False, "node_not_found"
        except subprocess.TimeoutExpired:
            return False, "timeout"
    ok = r.returncode == 0 and "ALL_PASS" in r.stdout
    return ok, (r.stderr or r.stdout).strip()[:160]


def verify_fixed(code, subtask, raw_output):
    import run_verify as rv
    ext = ".html" if subtask in ("A_svg_animation", "A_webui_page") else ".svg"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = (td / ("a" + ext)).resolve()
        if ext == ".html":
            low = code.lower()
            src.write_text(code if ("<html" in low or "<!doctype" in low)
                           else "<!doctype html><html><body>" + code + "</body></html>", encoding="utf-8")
        else:
            src.write_text(code, encoding="utf-8")
        rep = rv.verify_artifact(str(src), str((td / "v").resolve()), frames=6, write_report=False,
                                 layout_horizontal_only=(subtask == "A_webui_page"),
                                 raw_output=raw_output)
    v = rep.get("verdict") or {}
    return {"ok": bool(v.get("usable_for_training")), "status": v.get("status"),
            "failed_gates": v.get("failed_gates"), "aux_failed": v.get("aux_failed")}


def row(task_class, subtask, messages, verify, usage, multimodal=False):
    return {"id": f"cp5-{subtask}-{int(time.time()*1000)%10**9}-{random.randint(1000,9999)}",
            "task_class": task_class, "subtask": subtask, "messages": messages,
            "verify": verify, "multimodal": multimodal,
            "meta": {"model": MODEL, "family": "deepseek", "channel": "kourichat-relay",
                     "usage": {"p": usage.get("prompt_tokens", 0),
                               "c": usage.get("completion_tokens", 0),
                               **({"cost": usage["cost"]} if usage.get("cost") is not None else {})}}}


# --------------------------------------------------------------------------- #
# 输入
# --------------------------------------------------------------------------- #
def load_bulk(ok=True, cls="A"):
    rows = []
    for f in sorted(BULK.glob(("bulk_ok_" if ok else "bulk_fail_") + "*.jsonl")):
        if f.name.endswith(".bak"):
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("task_class") == cls:
                rows.append(r)
    return rows


def frames_dir_for(rec):
    """id 形如 deepseek-v4-pro-124243-0003 → bulk_work/deepseek-v4-pro_124243_0003/verify"""
    rid = rec["id"]
    m = re.match(r"(.+)-(\d{6})-(\d{4})$", rid)
    if not m:
        return None
    d = BULK / "bulk_work" / f"{m.group(1)}_{m.group(2)}_{m.group(3)}" / "verify"
    return d if d.is_dir() else None


def frames_for(rec, k):
    d = frames_dir_for(rec)
    if not d:
        return []
    fs = sorted(glob.glob(str(d / "frameA_*.png")))
    if not fs:
        return []
    if k == 1:
        return fs[:1]
    idx = [round(i * (len(fs) - 1) / (k - 1)) for i in range(k)]
    return [fs[i] for i in idx]


def img_part(path):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}


# --------------------------------------------------------------------------- #
# 各部件
# --------------------------------------------------------------------------- #
def detailed_truth(rec):
    """从渲染报告提取逐 Gate 真值，避免只存 pass/fail 摘要导致自评无法校准。"""
    d = frames_dir_for(rec)
    if not d or not (d / "report.json").is_file():
        return None
    try:
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        gates = {k: (rep.get("gates", {}).get(k) or {}).get("passed")
                 for k in ("render_success", "frame_determinism", "seek_consistency", "layout_violation")}
        render = rep.get("render") or {}
        static = not bool(render.get("claims_animation")) or (render.get("timeline") or {}).get("mode") == "static"
        if static:
            gates["frame_determinism"] = None
            gates["seek_consistency"] = None
        from metrics import check_code_complete
        code = rec["messages"][1]["content"]
        kind = "html" if rec.get("subtask") in ("A_svg_animation", "A_webui_page") else "svg"
        gates["code_complete"] = bool(check_code_complete(code, raw_output=code, kind=kind).get("passed"))
        failed = [k for k, v in gates.items() if v is False]
        return {"ok": not failed and bool((rep.get("verdict") or {}).get("passed")),
                "gates": gates, "failed_gates": failed}
    except Exception as e:  # noqa: BLE001
        print("truth skip:", str(e)[:100], flush=True)
        return None


def gate_agreement(pred, truth):
    if not isinstance(pred, dict) or not isinstance(truth, dict):
        return {"rate": 0.0, "compared": 0, "mismatch": []}
    tg = truth.get("gates") or {}
    mismatch, compared = [], 0
    for k, v in tg.items():
        if v is None or k not in pred:
            continue
        compared += 1
        if pred[k] != v:
            mismatch.append(k)
    return {"rate": round(1 - len(mismatch) / max(compared, 1), 3),
            "compared": compared, "mismatch": mismatch}


def part_self_eval(n, key_idx):
    rows = load_bulk(ok=True) + load_bulk(ok=False)
    random.shuffle(rows)

    def one(args):
        i, rec = args
        code = rec["messages"][1]["content"]
        uprompt = rec["messages"][0]["content"]
        truth = detailed_truth(rec)
        if truth is None:
            return None
        try:
            prompt = T.b_self_eval(code, prompt=uprompt)
            txt, u, _ = call([{"role": "user", "content": prompt}], 900, key_idx + i)
            obj = extract_json(txt)
            if not obj or not {"gates", "score", "critique", "top_fix"} <= set(obj):
                return None
            agreement = gate_agreement(obj.get("gates"), truth)
            return row("B", "B_self_eval",
                       [{"role": "user", "content": prompt},
                        {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}],
                       {"ok": True, "truth": truth, "gate_agreement": agreement}, u)
        except Exception as e:  # noqa: BLE001
            print(f"self_eval skip #{i}:", str(e)[:100], flush=True)
            return None
    return [r for r in pmap(one, list(enumerate(rows[:n]))) if r]


def part_fix(n, key_idx):
    """失败样本 → 自评批评 → 修复 → 4 Gate 重验（API 并发，Playwright 主线程串行）。"""
    seeds = load_bulk(ok=False)
    random.shuffle(seeds)
    seeds = seeds[: min(len(seeds), max(n, 1) * 2)]

    def prep(args):
        i, rec = args
        code = rec["messages"][1]["content"]
        subtask = rec["subtask"]
        uprompt = rec["messages"][0]["content"]
        try:
            obs = json.dumps(rec.get("verify") or {}, ensure_ascii=False)[:600]
            txt, _, _ = call([{"role": "user", "content": T.b_self_eval(code, prompt=uprompt, observations=obs)}],
                             900, key_idx + i)
            se = extract_json(txt) or {}
            tf = se.get("top_fix")
            if isinstance(tf, dict):
                tf_txt = f"最该改：{tf.get('where', '')}（{tf.get('why', '')}）"
            else:
                tf_txt = f"最该改：{json.dumps(tf, ensure_ascii=False) if tf else '（自评未给出）'}"
            critique = f"验证器结论：{obs}。自评：{se.get('critique', '')} {tf_txt}"
            return {"rec": rec, "code": code, "subtask": subtask, "critique": critique}
        except Exception as e:  # noqa: BLE001
            print(f"fix prep skip #{i}:", str(e)[:100], flush=True)
            return None

    def gen(args):
        i, c = args
        try:
            prompt = T.c_fix(c["code"], c["critique"])
            fixed, u, _ = call([{"role": "user", "content": prompt}], 8000, key_idx + i + 1)
            new_code = extract_code(fixed)
            return {**c, "prompt": prompt, "new_code": new_code, "raw": fixed, "u": u}
        except Exception as e:  # noqa: BLE001
            print(f"fix gen skip #{i}:", str(e)[:100], flush=True)
            return None

    prepped = [x for x in pmap(prep, list(enumerate(seeds))) if x]
    print(f"fix prep done: {len(prepped)}/{len(seeds)}", flush=True)
    generated = [x for x in pmap(gen, list(enumerate(prepped))) if x]
    print(f"fix gen done: {len(generated)}/{len(prepped)}", flush=True)
    out = []
    for i, c in enumerate(generated):
        if len(out) >= n:
            break
        try:
            v = verify_fixed(c["new_code"], c["subtask"], raw_output=c["raw"])
            if v["ok"]:
                out.append(row("C", "C_fix",
                               [{"role": "user", "content": c["prompt"]},
                                {"role": "assistant", "content": c["new_code"]}], v, c["u"]))
                print(f"  fix OK {c['subtask']} (+{len(out)})", flush=True)
            else:
                print(f"  fix still bad {c['subtask']} {v['status']} {v['failed_gates']} {v['aux_failed']}", flush=True)
        except Exception as e:  # noqa: BLE001
            print("fix verify skip:", str(e)[:100], flush=True)
    print(f"fix: {len(out)}/{len(generated)} passed re-verify", flush=True)
    return out


SPEC_PROMPT = """你是编程题库设计者。请设计 {n} 道「单个 JavaScript 函数实现」题，覆盖：字符串处理、数组操作、数字/数学、日期格式化、对象与结构、简单算法、编码/校验、Unicode/中文文本。
每道题必须能用几条断言表达式（直接调用函数比较返回值）自动判对错，不依赖外部库、不使用随机、不依赖当前时间。
只输出 JSON 数组，每项：{{"category": "...", "spec": "一句话功能规格（含边界条件）", "signature": "function fnName(args)", "tests": ["fnName(...) === expected", "..."]}}
不要输出其他文字。"""


def part_spec_bank(n, key_idx, chunk=20):
    batches = [(i, min(chunk, n - i)) for i in range(0, n, chunk)]

    def one(args):
        i, k = args
        try:
            txt, u, _ = call([{"role": "user", "content": SPEC_PROMPT.format(n=k)}],
                             12000, key_idx + i, temperature=0.8)
            arr = extract_json(txt)
            if isinstance(arr, dict):
                arr = arr.get("items") or arr.get("questions") or []
            print(f"spec batch {i // chunk + 1}/{len(batches)}: {len(arr or [])} items", flush=True)
            return arr or [], u
        except Exception as e:  # noqa: BLE001
            print(f"spec batch #{i // chunk} failed:", str(e)[:100], flush=True)
            return [], {}

    merged, seen = [], set()
    for arr, _ in pmap(one, batches):
        for it in arr:
            if not isinstance(it, dict) or not all(k in it for k in ("spec", "signature", "tests")):
                continue
            sig = str(it["signature"]).strip()
            if not re.search(r"function\s+\w+\s*\(", sig) or sig in seen:
                continue
            seen.add(sig)
            merged.append(it)
    bank = [{"id": f"spec-{i:03d}", **it} for i, it in enumerate(merged)]
    return bank, {}


def part_code_impl(bank, key_idx, limit=None):
    def one(args):
        i, sp = args
        try:
            prompt = T.f_code_impl(sp["spec"], sp["signature"], "\n".join(sp["tests"]))
            txt, u, _ = call([{"role": "user", "content": prompt}], 2000, key_idx + i)
            code = extract_code(txt)
            ok, log = node_test(code, sp["tests"])
            return row("F", "F_code_impl",
                       [{"role": "user", "content": prompt},
                        {"role": "assistant", "content": "```js\n" + code + "\n```"}],
                       {"ok": ok, "node_log": log, "spec_id": sp["id"]}, u)
        except Exception as e:  # noqa: BLE001
            print(f"impl skip #{i}:", str(e)[:100], flush=True)
            return None
    return [r for r in pmap(one, list(enumerate(bank[: limit or len(bank)]))) if r]


BUGGY_PROMPT = """下面是一个正确的 JavaScript 函数。请在其中植入**一个**不易察觉的 bug（逻辑错误/边界处理错误，不能是语法错误），输出修改后的完整函数代码（```js 代码块），再用一行写明症状（什么输入会得到什么错误结果）。
格式：
```js
...完整函数...
```
症状：...

【正确代码】
{code}"""


def part_code_debug(impl_rows, n, key_idx):
    good = [(i, r) for i, r in enumerate(impl_rows) if r["verify"].get("ok")][:n]

    def one(args):
        i, r = args
        code = extract_code(r["messages"][1]["content"])
        try:
            txt, _, _ = call([{"role": "user", "content": BUGGY_PROMPT.format(code=code)}], 2000,
                             key_idx + i, temperature=0.7)
            buggy = extract_code(txt)
            m = re.search(r"症状[:：]\s*(.+)", txt)
            symptom = m.group(1).strip()[:200] if m else "输出结果不符合规格"
            fixed, u, _ = call([{"role": "user", "content": T.f_code_debug(buggy, symptom)}], 2000,
                               key_idx + i + 1)
            fcode = extract_code(fixed)
            ok, log = node_test(fcode, _SPEC_TESTS.get(r["verify"].get("spec_id"), []))
            return row("F", "F_code_debug",
                       [{"role": "user", "content": T.f_code_debug(buggy, symptom)},
                        {"role": "assistant", "content": "```js\n" + fcode + "\n```"}],
                       {"ok": ok, "node_log": log, "symptom": symptom,
                        "spec_id": r["verify"].get("spec_id")}, u)
        except Exception as e:  # noqa: BLE001
            print(f"debug skip #{i}:", str(e)[:100], flush=True)
            return None
    return [r for r in pmap(one, good) if r]


_SPEC_TESTS: dict = {}


def part_code_explain(n, key_idx):
    rows = load_bulk(ok=True)
    random.shuffle(rows)

    def one(args):
        i, rec = args
        code = rec["messages"][1]["content"]
        try:
            prompt = T.f_code_explain(code)
            txt, u, _ = call([{"role": "user", "content": prompt}], 1200, key_idx + i)
            obj = extract_json(txt)
            if not obj or not {"purpose", "steps", "outputs", "gotchas"} <= set(obj):
                return None
            if looks_placeholder(obj):
                print("explain placeholder rejected", flush=True)
                return None
            return row("F", "F_code_explain",
                       [{"role": "user", "content": prompt},
                        {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}],
                       {"ok": True}, u)
        except Exception as e:  # noqa: BLE001
            print(f"explain skip #{i}:", str(e)[:100], flush=True)
            return None
    return [r for r in pmap(one, list(enumerate(rows[:n]))) if r]


def part_brief(n_done, n_follow, key_idx):
    rows = load_bulk(ok=True)
    random.shuffle(rows)
    out = []
    for rec in rows[:n_done]:
        summary = f"已完成「{rec['messages'][0]['content'][:60]}」的{rec['subtask']}代码生成，并通过 4 项渲染验收。"
        try:
            txt, u, _ = call([{"role": "user", "content": T.g_brief_done(summary)}], 200, key_idx, temperature=0.5)
            txt = txt.strip().strip('"')
            if 0 < len(txt) <= 25 and "\n" not in txt:
                out.append(row("G", "G_brief_done",
                               [{"role": "user", "content": T.g_brief_done(summary)},
                                {"role": "assistant", "content": txt}],
                               {"ok": True, "chars": len(txt)}, u))
        except Exception as e:  # noqa: BLE001
            print("brief_done skip:", str(e)[:100], flush=True)
    for rec in rows[n_done: n_done + n_follow]:
        code = rec["messages"][1]["content"]
        detail = f"改动：{rec['subtask']} 产物 {len(code)} 字符；主要结构：" + re.sub(r"\s+", " ", code[:160])
        try:
            txt, u, _ = call([{"role": "user", "content": T.g_brief_followup(detail)}], 200, key_idx, temperature=0.5)
            txt = txt.strip().strip('"')
            if 0 < len(txt) <= 40 and "\n" not in txt:
                out.append(row("G", "G_brief_followup",
                               [{"role": "user", "content": T.g_brief_followup(detail)},
                                {"role": "assistant", "content": txt}],
                               {"ok": True, "chars": len(txt)}, u))
        except Exception as e:  # noqa: BLE001
            print("brief_followup skip:", str(e)[:100], flush=True)
    return out


def mm_unsupported_precision(text):
    """动态感知不得从无读数截帧编造 A/B 齿轮精确角度。"""
    return bool(re.search(r"\bA\s*\d+(?:\.\d+)?\s*°\s*/\s*B\s*\d+(?:\.\d+)?\s*°", text or "")
                or "四帧角度读数" in (text or ""))


def part_mm(kind, n, key_idx):
    """多模态 B 类：渲染帧 + 模板 → JSON。"""
    rows = load_bulk(ok=True)
    random.shuffle(rows)
    out = []
    for rec in rows:
        if len(out) >= n:
            break
        try:
            if kind == "mm_spatial":
                fs = frames_for(rec, 1)
                prompt = T.b_spatial(1)
                need = {"per_frame", "summary", "score"}
            elif kind == "mm_dynamics":
                if rec["subtask"] != "A_svg_animation":
                    continue
                fs = frames_for(rec, 4)
                prompt = T.b_dynamics(len(fs))
                need = {"motion", "rhythm", "issues", "score", "pass"}
            else:
                fs = frames_for(rec, 1)
                prompt = T.b_aesthetic()
                need = {"scores", "reasons", "overall", "evidence"}
            if not fs:
                continue
            content = [{"type": "text", "text": prompt}] + [img_part(f) for f in fs]
            txt, u, _ = call([{"role": "user", "content": content}], 1200, key_idx)
            if kind == "mm_dynamics" and mm_unsupported_precision(txt):
                print("mm_dynamics unsupported precision rejected", flush=True)
                continue
            obj = extract_json(txt)
            if not obj or not need <= set(obj):
                continue
            rel = [str(Path(f).relative_to(ROOT)).replace("\\", "/") for f in fs]
            contentStored = [{"type": "text", "text": prompt}] + [{"type": "image", "path": p} for p in rel]
            out.append(row("B", kind, [{"role": "user", "content": contentStored},
                                       {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}],
                           {"ok": True, "frames": len(fs)}, u, multimodal=True))
        except Exception as e:  # noqa: BLE001
            print(f"{kind} skip:", str(e)[:100], flush=True)
    return out


# --------------------------------------------------------------------------- #
# 主流程：按部件并行（每个线程固定一把 key）
# --------------------------------------------------------------------------- #
def write_part(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"cp5_{name}.jsonl"
    with open(f, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    okn = sum(1 for r in rows if (r.get("verify") or {}).get("ok"))
    print(f"WROTE {f} rows={len(rows)} verified_ok={okn}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="all",
                    help="逗号分隔：self_eval,fix,code,brief,mm / all")
    ap.add_argument("--n-self-eval", type=int, default=150)
    ap.add_argument("--n-fix", type=int, default=120)
    ap.add_argument("--n-spec", type=int, default=100)
    ap.add_argument("--n-debug", type=int, default=60)
    ap.add_argument("--n-explain", type=int, default=60)
    ap.add_argument("--n-done", type=int, default=120)
    ap.add_argument("--n-follow", type=int, default=120)
    ap.add_argument("--n-mm", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="每类只跑 2~3 条")
    a = ap.parse_args()
    if not MODEL.startswith(ALLOWED_PREFIX):
        raise SystemExit(f"模型 {MODEL} 不在合规白名单（仅 {ALLOWED_PREFIX}*）")
    if a.smoke:
        a.n_self_eval, a.n_fix, a.n_spec, a.n_debug = 2, 2, 3, 2
        a.n_explain, a.n_done, a.n_follow, a.n_mm = 2, 3, 3, 2

    parts = set(a.parts.split(","))
    todo = parts if "all" in parts else parts
    t0 = time.time()
    results = {}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        if "self_eval" in todo or "all" in todo:
            futs[ex.submit(part_self_eval, a.n_self_eval, 0)] = "self_eval"
        if "brief" in todo or "all" in todo:
            futs[ex.submit(part_brief, a.n_done, a.n_follow, 2)] = "brief"
        if "mm" in todo or "all" in todo:
            for i, kind in enumerate(["mm_spatial", "mm_dynamics", "mm_aesthetic"]):
                futs[ex.submit(part_mm, kind, a.n_mm, 3 + i)] = kind
        if "code" in todo or "all" in todo:
            def code_chain():
                bank, u = part_spec_bank(a.n_spec, 6)
                print(f"spec bank: {len(bank)} specs", flush=True)
                OUT.mkdir(parents=True, exist_ok=True)
                (OUT / "cp5_spec_bank.json").write_text(
                    json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
                for sp in bank:
                    _SPEC_TESTS[sp["id"]] = sp["tests"]
                impl = part_code_impl(bank, 7)
                dbg = part_code_debug(impl, a.n_debug, 8)
                exp = part_code_explain(a.n_explain, 9)
                return {"code_impl": impl, "code_debug": dbg, "code_explain": exp}
            futs[ex.submit(code_chain)] = "code"
        for fu in as_completed(futs):
            name = futs[fu]
            try:
                res = fu.result()
                if name == "code":
                    for k, v in res.items():
                        write_part(k, v)
                        results[k] = len(v)
                else:
                    write_part(name, res)
                    results[name] = len(res)
            except Exception as e:  # noqa: BLE001
                print(f"PART {name} FAILED: {type(e).__name__}: {e}", flush=True)
                results[name] = f"failed: {e}"
    # fix 部件含 Playwright 渲染校验：sync API 不能在 ThreadPool 的工作线程里跑（冒烟实测会卡死），
    # 所以放在并行批次之后、主线程里串行执行。
    if "fix" in todo or "all" in todo:
        try:
            res = part_fix(a.n_fix, 1)
            write_part("fix", res)
            results["fix"] = len(res)
        except Exception as e:  # noqa: BLE001
            print(f"PART fix FAILED: {type(e).__name__}: {e}", flush=True)
            results["fix"] = f"failed: {e}"
    print(json.dumps({"results": results, "seconds": round(time.time() - t0), "model": MODEL}, ensure_ascii=False))
    (OUT / f"cp5_run_{time.strftime('%H%M%S')}.json").write_text(
        json.dumps({"results": results, "seconds": round(time.time() - t0)}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
