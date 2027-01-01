"""CP6 纯文本补齐：用 Qwen 官方 API（DashScope compatible-mode）批量生成 D 规划 / E 规格 / G 简短回复 / F 代码解释。

合规口径（reports/compliance_check_distill_api_v1.md v5）：
  - Qwen 全系（官方 API）为 🟡 灰区可用（专用 SVG 代码模型不构成竞争，已记录抗辩口径）
  - 本次所有行打 meta.family="qwen"、meta.channel="dashscope-qwen"，将来可整批剔除
  - 不使用 GLM（明文禁止）；中转站 kourichat 密钥已全部 401 失效，不再依赖

用法：
  python scripts/distill/run_distill_cp6.py --parts d_plan,e_spec,brief,explain \
      --n-d 240 --n-e 200 --n-brief-done 110 --n-brief-follow 110 --n-explain 60
"""
from __future__ import annotations

import argparse, json, os, random, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "distill"))
import task_templates as T  # noqa: E402

BASE = os.environ.get("DASHSCOPE_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
MODEL = os.environ.get("CP6_MODEL", "qwen3.8-flash")
MAX_MODEL = os.environ.get("CP6_MAX_MODEL", "qwen3.8-max")
KEY = os.environ.get("DASHSCOPE_API_KEY") or Path(ROOT / "scripts/distill/.api_key").read_text(encoding="utf-8").splitlines()[0].strip()
OUT = ROOT / "data/memore-d1/distill/cp6"
TRAIN_V2 = ROOT / "data/memore-d1/train/mini_sft_v2_all.jsonl"

SUBJECTS = [
    # 科普 / 自然
    "水循环", "光合作用", "日食与月食", "潮汐成因", "彩虹形成", "声音传播", "热传导", "静电现象",
    "磁力线", "浮力原理", "杠杆原理", "滑轮组", "齿轮传动", "伯努利原理", "光的折射", "电池充放电",
    "电磁感应", "DNA 复制", "细胞分裂", "心脏泵血", "呼吸过程", "疫苗原理", "抗生素耐药", "碳循环",
    "温室效应", "板块运动", "火山喷发", "地震波", "海啸形成", "台风结构", "河流侵蚀", "沙丘移动",
    "冰川流动", "极光成因", "珊瑚礁生态", "候鸟迁徙", "蜜蜂授粉", "蜘蛛结网", "萤火虫发光", "蝙蝠回声定位",
    "咖啡萃取", "面团发酵", "铁生锈", "微波加热", "冰箱制冷", "空调热交换",
    # 非遗 / 文化
    "榫卯结构", "活字印刷", "古法造纸", "指南针", "皮影戏", "京剧脸谱", "川剧变脸", "苏绣",
    "景泰蓝", "龙泉青瓷", "剪纸", "木版年画", "潍坊风筝", "自贡花灯", "舞龙", "龙舟竞渡",
    "二十四节气", "宋代点茶", "古琴泛音", "曾侯乙编钟", "斗拱", "飞檐翘角", "藻井", "唐三彩",
    "青铜鼎铸造", "油纸伞", "东阳竹编", "惠山泥人", "糖画", "面塑", "蜡染", "扎染",
    # 工程 / 城市 / 科技
    "风力发电机", "光伏发电板", "电梯曳引", "自动扶梯", "地铁站台门", "磁悬浮列车", "盾构机掘进",
    "工业机械臂", "四旋翼无人机", "卫星轨道", "空间站对接", "自动驾驶感知", "新能源汽车充电桩",
    "模块化建筑", "海绵城市", "地下综合管廊", "垃圾焚烧发电", "海水淡化", "污水处理", "共享单车调度",
    "立体车库", "无人物流车", "扫地机器人", "净水器", "无线路由器", "无线充电", "扫码支付", "快递分拣",
]

# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
class FatalApiError(RuntimeError):
    """账号级故障（欠费/401/403）：重试无意义，立即中止整批，避免空转烧时间。"""


FATAL_MARKS = ("Arrearage", "overdue", "Access denied", "invalid_api_key", "Incorrect API key")


def call(prompt, max_tokens=1800, temperature=0.5, retries=3, model=None):
    last = ""
    use_model = model or MODEL
    for attempt in range(retries):
        payload = {"model": use_model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": temperature,
                   "enable_thinking": False}
        req = urllib.request.Request(
            BASE, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            msg = d["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            if not txt:
                raise ValueError("empty content")
            u = d.get("usage", {})
            return txt, {"p": u.get("prompt_tokens", 0), "c": u.get("completion_tokens", 0)}
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "ignore")[:300]
            except Exception:
                pass
            last = f"HTTP {e.code} {body}"
            if e.code in (401, 403) or any(mk in body for mk in FATAL_MARKS):
                raise FatalApiError(f"HTTP {e.code} {body}")
        except FatalApiError:
            raise
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:120]}"
        time.sleep(2 + attempt * 3)
    raise RuntimeError(f"api failed: {last}")


def extract_json_obj(text):
    """从可能带围栏/前言/思考段的输出里取第一个平衡的 JSON 对象。"""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)(?:```|$)", s, re.S)
    cand = m.group(1).strip() if m else s
    # 找第一个 { 并做括号配平（跳过字符串内的括号）
    start = cand.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(cand)):
        ch = cand[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = cand[start:i + 1]
                try:
                    return json.loads(blob), blob
                except Exception:  # noqa: BLE001
                    return None
    return None


def row(task_class, subtask, prompt, answer, verify, usage, temp, model=None):
    return {
        "id": f"cp6-{subtask}-{int(time.time()*1000)%10**9}-{random.randint(1000,9999)}",
        "task_class": task_class, "subtask": subtask,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "verify": verify, "multimodal": False,
        "meta": {"model": model or MODEL, "family": "qwen", "channel": "dashscope-qwen",
                 "usage": {"p": usage.get("p", 0), "c": usage.get("c", 0)},
                 "temperature": temp},
    }


# --------------------------------------------------------------------------- #
# 种子：本地主题 × 句式，避开训练集与题库主题
# --------------------------------------------------------------------------- #
def _existing_texts():
    texts = []
    if TRAIN_V2.exists():
        for line in TRAIN_V2.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            c = r["messages"][0]["content"]
            texts.append(c if isinstance(c, str) else " ".join(
                x.get("text", "") for x in c if isinstance(x, dict)))
    return texts


def _clean_subjects():
    """剔除在现有训练集 user prompt 中已作为主题出现过的主题词（避免近似重复）。"""
    existing = "\n".join(_existing_texts())
    bank = ROOT / "scripts/train_d1/question_bank_v1.jsonl"
    bank_text = ""
    if bank.exists():
        for l in bank.read_text(encoding="utf-8").splitlines():
            if l.strip():
                bank_text += json.loads(l).get("prompt", "") + "\n"
    existing_ns = existing.replace(" ", "")
    bank_ns = bank_text.replace(" ", "")
    out = []
    for s in SUBJECTS:
        key = s.replace(" ", "")
        if key in existing_ns or key in bank_ns:
            continue
        out.append(s)
    return out


D_TMPLS = [
    "为「{s}」制作一段 3～4 秒的确定性 SVG 科普动画（画布 400×300），需要把「{s}」的关键过程讲清楚，配 2～3 行短字幕。",
    "为「{s}」设计一段 4～6 秒的 SVG 动画（画布 400×300），用于中学校本课程导入，要求分镜清楚、节奏有起伏、画面内文字精简。",
    "为「{s}」制作一张可渐次呈现的 SVG 信息图动画（画布 800×600，约 5 秒），用 3 个镜头把「{s}」的要点讲明白。",
]
E_TMPLS = [
    "帮我做一个介绍「{s}」的科普网页，要好看一点，能在手机上打开，最好带点小动画。",
    "想要一张关于「{s}」的宣传页，风格清爽一点，给低年级学生看，别写太长。",
    "给「{s}」做一个可以在展厅屏幕上循环播放的展示页，能自己动起来，不用联网。",
    "把「{s}」做成一个信息图，能放在公众号文章里，尽量一目了然。",
]


def make_d_seeds(n):
    subs = _clean_subjects()
    combos = []
    for k in range(len(D_TMPLS)):
        for j, s in enumerate(subs):
            combos.append((s, D_TMPLS[(k + j) % len(D_TMPLS)], k))
    random.Random(20270101).shuffle(combos)
    seen = set()
    out = []
    for s, tpl, k in combos:
        req = tpl.format(s=s)
        if req in seen:
            continue
        seen.add(req)
        out.append({"subject": s, "requirement": req, "template_id": k})
        if len(out) >= n:
            break
    return out


def make_e_seeds(n):
    subs = _clean_subjects()
    combos = []
    for k, tpl in enumerate(E_TMPLS):
        for j, s in enumerate(subs):
            combos.append((s, E_TMPLS[(k + j) % len(E_TMPLS)]))
    random.Random(20270102).shuffle(combos)
    seen = set()
    out = []
    for s, tpl in combos:
        req = tpl.format(s=s)
        if req in seen:
            continue
        seen.add(req)
        out.append({"subject": s, "request": req})
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------- #
# Parts
# --------------------------------------------------------------------------- #
def part_d_plan(n, workers):
    seeds = make_d_seeds(n)

    def one(seed):
        prompt = T.d_plan(seed["requirement"])
        for temp in (0.4, 0.65):
            try:
                txt, u = call(prompt, 2400, temp, model=MAX_MODEL)
                got = extract_json_obj(txt)
                if not got:
                    continue
                obj, blob = got
                if not isinstance(obj, dict):
                    continue
                keys = ("shots", "layout", "timeline", "tricks")
                if not all(isinstance(obj.get(k), list) and len(obj[k]) >= 1 for k in keys):
                    continue
                if len(obj["shots"]) < 2 or len(obj["timeline"]) < 2:
                    continue
                answer = blob.strip()
                return row("D", "D_plan", prompt, answer,
                           {"ok": True, "json_ok": True, "n_shots": len(obj["shots"]),
                            "n_timeline": len(obj["timeline"]), "subject": seed["subject"]}, u, temp,
                           model=MAX_MODEL)
            except FatalApiError:
                raise
            except Exception as e:  # noqa: BLE001
                print("d_plan skip:", str(e)[:100], flush=True)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return [r for r in ex.map(one, seeds) if r]


def part_e_spec(n, workers):
    seeds = make_e_seeds(n)
    KEYS = ("subject", "style", "format", "size", "constraints", "deliverable", "questions_to_confirm")

    BAD = ("requestAnimationFrame", "setInterval", "setTimeout", "Date.now", "Math.random", "performance.now")

    def one(seed):
        prompt = T.e_spec(seed["request"])
        for temp in (0.6, 0.75):
            try:
                txt, u = call(prompt, 900, temp)
                got = extract_json_obj(txt)
                if not got:
                    continue
                obj, blob = got
                if not isinstance(obj, dict) or not all(k in obj for k in KEYS):
                    continue
                if not isinstance(obj.get("constraints"), list) or not isinstance(obj.get("questions_to_confirm"), list):
                    continue
                answer = blob.strip()
                if any(b in answer for b in BAD):
                    continue
                return row("E", "E_spec", prompt, answer,
                           {"ok": True, "json_ok": True, "subject": seed["subject"]}, u, temp)
            except FatalApiError:
                raise
            except Exception as e:  # noqa: BLE001
                print("e_spec skip:", str(e)[:100], flush=True)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return [r for r in ex.map(one, seeds) if r]


BRIEF_DONE_SUMMARIES = [
    "「{s}」的 SVG 科普动画已完成并通过 4 项渲染验收",
    "「{s}」的 WebUI 页面已按 800px 视口要求完成且无溢出",
    "「{s}」的矢量插画已生成并保存为 SVG 文件",
    "「{s}」的信息图页面已生成，含响应式网格与内联图标",
    "「{s}」的确定性动画已补齐 window.renderAt 并逐帧校验通过",
]


def part_brief(n_done, n_follow, workers):
    subs = _clean_subjects()
    done_seeds, follow_seeds = [], []
    rnd = random.Random(20270103)
    for i, s in enumerate(subs):
        for k, tpl in enumerate(BRIEF_DONE_SUMMARIES):
            if (i + k) % 3 == 0:
                done_seeds.append({"subject": s, "summary": tpl.format(s=s)})
    rnd.shuffle(done_seeds)
    done_seeds = done_seeds[:max(n_done * 2, n_done)]
    for i, s in enumerate(subs):
        for q, detail in [
            ("你改了哪些地方？", f"「{s}」动画：新增确定性 renderAt 时间轴，修复了末帧越界元素并重跑 4 项 Gate 通过"),
            ("怎么验证的？", f"「{s}」页面：Playwright 800×600 逐帧渲染，无横向溢出、无文本重叠，代码完整性检查通过"),
            ("文件放哪了？", f"「{s}」产物：单文件 HTML，内联 CSS/JS，无外部依赖，已通过验收"),
            ("用了什么技术？", f"「{s}」实现：内联 SVG + CSS grid 布局，动画由 t 参数驱动，未使用系统时钟"),
        ]:
            follow_seeds.append({"subject": s, "question": q, "detail": detail})
    rnd.shuffle(follow_seeds)
    follow_seeds = follow_seeds[:max(n_follow * 2, n_follow)]

    def one_done(args):
        i, seed = args
        try:
            prompt = T.g_brief_done(seed["summary"])
            txt, u = call(prompt, 120, 0.7)
            txt = txt.strip().strip('"“”').strip()
            if not (0 < len(txt) <= 25) or "\n" in txt:
                return None
            return row("G", "G_brief_done", prompt, txt, {"ok": True, "chars": len(txt)}, u, 0.7)
        except FatalApiError:
            raise
        except Exception as e:  # noqa: BLE001
            print("brief_done skip:", str(e)[:100], flush=True)
            return None

    def one_follow(args):
        i, seed = args
        try:
            prompt = T.g_brief_followup(seed["detail"], seed["question"])
            txt, u = call(prompt, 160, 0.7)
            txt = txt.strip().strip('"“”').strip()
            if not (0 < len(txt) <= 40) or "\n" in txt:
                return None
            return row("G", "G_brief_followup", prompt, txt, {"ok": True, "chars": len(txt)}, u, 0.7)
        except FatalApiError:
            raise
        except Exception as e:  # noqa: BLE001
            print("brief_follow skip:", str(e)[:100], flush=True)
            return None

    done = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one_done, list(enumerate(done_seeds))):
            if r and r["messages"][1]["content"] not in {x["messages"][1]["content"] for x in done}:
                done.append(r)
            if len(done) >= n_done:
                break
    follow = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one_follow, list(enumerate(follow_seeds))):
            if r and r["messages"][1]["content"] not in {x["messages"][1]["content"] for x in follow}:
                follow.append(r)
            if len(follow) >= n_follow:
                break
    return done + follow


def part_explain(n, workers):
    """从已有 CP5 code_impl / code_debug 产物里取真实 JS 代码生成解释。"""
    repo = []
    cp5 = ROOT / "data/memore-d1/distill/cp5"
    for name in ("cp5_code_impl.jsonl", "cp5_code_debug.jsonl"):
        f = cp5 / name
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not (r.get("verify") or {}).get("ok"):
                continue
            code = r["messages"][1]["content"]
            if isinstance(code, str) and 80 <= len(code) <= 4000:
                repo.append(code)
    random.Random(20270104).shuffle(repo)
    repo = repo[:n]
    PLACE = re.compile(r"^(这段|以下|该)?代码(的)?(作用|功能)|^示例|^待补充")

    def one(args):
        i, code = args
        try:
            prompt = T.f_code_explain(code)
            txt, u = call(prompt, 900, 0.4, model=MAX_MODEL)
            got = extract_json_obj(txt)
            if not got:
                return None
            obj, blob = got
            if not isinstance(obj, dict):
                return None
            if not all(k in obj for k in ("purpose", "steps", "outputs", "gotchas")):
                return None
            if not isinstance(obj.get("steps"), list) or not obj["steps"]:
                return None
            purpose = str(obj.get("purpose", "")).strip()
            if len(purpose) < 6 or PLACE.search(purpose):
                return None
            return row("F", "F_code_explain", prompt, blob.strip(),
                       {"ok": True, "json_ok": True, "code_len": len(code)}, u, 0.4, model=MAX_MODEL)
        except FatalApiError:
            raise
        except Exception as e:  # noqa: BLE001
            print("explain skip:", str(e)[:100], flush=True)
            return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return [r for r in ex.map(one, list(enumerate(repo))) if r]


def write_part(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"cp6_{name}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ptok = sum(r["meta"]["usage"]["p"] for r in rows)
    ctok = sum(r["meta"]["usage"]["c"] for r in rows)
    print(f"WROTE {p} rows={len(rows)} p={ptok} c={ctok}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="d_plan,e_spec,brief,explain")
    ap.add_argument("--n-d", type=int, default=240)
    ap.add_argument("--n-e", type=int, default=200)
    ap.add_argument("--n-brief-done", type=int, default=110)
    ap.add_argument("--n-brief-follow", type=int, default=110)
    ap.add_argument("--n-explain", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--preflight", action="store_true", help="只探测各模型是否可用，不生成")
    a = ap.parse_args()

    if a.preflight:
        for m in dict.fromkeys([MAX_MODEL, MODEL]):
            try:
                txt, u = call("只回复：ok", 8, 0.0, retries=1, model=m)
                print(f"PREFLIGHT {m}: OK ({txt[:20]!r}, p={u['p']})")
            except FatalApiError as e:
                print(f"PREFLIGHT {m}: FATAL {str(e)[:200]}")
            except Exception as e:  # noqa: BLE001
                print(f"PREFLIGHT {m}: FAIL {type(e).__name__}: {str(e)[:160]}")
        return

    todo = set(a.parts.split(","))
    t0 = time.time()
    try:
        if "d_plan" in todo:
            rows = part_d_plan(a.n_d, a.workers)
            write_part("d_plan", rows)
        if "e_spec" in todo:
            rows = part_e_spec(a.n_e, a.workers)
            write_part("e_spec", rows)
        if "brief" in todo:
            rows = part_brief(a.n_brief_done, a.n_brief_follow, a.workers)
            write_part("brief", rows)
        if "explain" in todo:
            rows = part_explain(a.n_explain, a.workers)
            write_part("explain", rows)
    except FatalApiError as e:
        print(f"FATAL_API_ABORT: {str(e)[:300]}", flush=True)
        print(json.dumps({"aborted": True, "seconds": round(time.time() - t0)}, ensure_ascii=False), flush=True)
        sys.exit(2)
    print(json.dumps({"seconds": round(time.time() - t0), "model": MODEL}, ensure_ascii=False))


if __name__ == "__main__":
    main()
