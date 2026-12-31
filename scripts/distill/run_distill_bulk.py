"""Memore-D1 大批量蒸馏：吃免费额度（qwen4-35b-a3b / qwen4-max）

特点：
  - 记录每次调用的真实 token 用量（usage 字段）
  - 自动累计，跑到 --token-budget 上限即停（防止超额）
  - 无限重试（含 429/500）
  - A 类走渲染验证；D/E 类走 JSON 验证
  - 输出：data/memore-d1/distill/bulk_ok.jsonl / bulk_fail.jsonl / bulk_usage.json

用法：
  set DASHSCOPE_API_KEY=sk-xxx        # 通用按量 key（免费额度只认它；订阅 sk-sp- key 禁止跑批量）
  python scripts/distill/run_distill_bulk.py --model qwen4-35b-a3b --token-budget 900000
  python scripts/distill/run_distill_bulk.py --models qwen4-max,qwen3.8-max,kimi-k2.5   # 多模型轮跑

合规口径（reports/compliance_check_distill_api_v1.md v4）：
  - 白名单：qwen 系（竞争限制口径，专用非竞争模型可辩护）+ kimi 系（国内开放平台协议无禁止）
  - 禁用：glm 系（智谱一刀切条款）；deepseek 走官方直连平台而非百炼渠道
  - 免费额度只认通用 sk- 密钥，仅限实时推理（本脚本正是此模式）
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/distill"))
sys.path.insert(0, str(ROOT / "scripts/verify"))

from task_templates import TEMPLATES  # noqa: E402

OUT = ROOT / "data/memore-d1/distill"
OUT.mkdir(parents=True, exist_ok=True)
# 端点：默认 Qwen 开放平台官方 API（cn-beijing.maas.qianwenaiapi.com）
# 可用 API_BASE 或 QWEN_API_BASE 覆盖（例如 DeepSeek 官方直连 https://api.deepseek.com/v1）
BASE = os.environ.get("API_BASE") or os.environ.get("QWEN_API_BASE") or \
       "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
BASE = BASE.rstrip("/")
URL = BASE + "/chat/completions"

# ---- 任务网格：主题 x 风格 x 场景，尽量多样 ----
SVG_TOPICS = [
    "一只在雪地里的小狐狸", "一朵荷花和荷叶", "一个可爱的机器人头像", "城市天际线剪影",
    "一只在树枝上的小鸟", "一杯热咖啡冒出的热气", "一个雨中的小房子", "一只伸展身体的小猫",
    "夜空中闪烁的星星和月亮", "一辆复古自行车", "一个正在飞行的热气球", "一棵秋天的枫树",
    "一只戴着眼镜的猫头鹰", "一个生日蛋糕", "一本书和一支笔", "一艘在海上航行的小帆船",
    "一个正在跳舞的小人", "一朵蒲公英飘向远方", "一座灯塔在夜晚发光", "一只吃竹子的小熊猫",
    "一个机器人正在挥手", "一片秋天的落叶", "一只在花丛中的蝴蝶", "一个正在读书的女孩子",
    # 2026-12-29 扩容：吃满 qwen4-max 剩余免费额度
    "一只在荷叶上躲雨的青蛙", "一位宇航员站在月球上", "一座雪山脚下的木屋", "一只抱着松果的小松鼠",
    "一杯柠檬水和一片柠檬", "一只风筝飞在田野上空", "一台老式收音机", "一只在水中游动的水母",
    "一列穿行山间的小火车", "一道跨过瀑布的彩虹", "窗台上的花盆和多肉", "一只举着火把的探险家",
    "一盏挂在屋檐下的灯笼", "一只在冰面上滑行的企鹅", "一个装满星星的玻璃罐", "一位在画架前作画的小女孩",
    "一匹驮着货物的骆驼在沙漠中", "一个旋转的彩色风车", "一条在池塘里的小金鱼", "一座飘着云的山峰",
    "一只戴围巾的小雪人", "一位街头拉小提琴的音乐家", "一只趴在窗台看雨的狗", "一辆飞驰的红色跑车",
    "一个放风筝的小男孩", "一碗热腾腾的拉面", "一只挂在树上的考拉", "一座海上的孤岛与棕榈树",
    "一个正在拼图的孩子", "一只蜻蜓停在芦苇上", "一台复古胶片相机", "一只潜水看珊瑚的海龟",
    "一个堆着雪的松树林", "一位骑自行车的邮差", "几个堆叠的南瓜和玉米", "一只握着魔杖的小巫师猫",
]
SVG_STYLES = ["扁平插画", "国风水墨", "Q版卡通", "极简线条", "复古像素", "水彩淡彩"]

ANIM_DESC = [
    "一个红球从左向右匀速移动，时长3秒",
    "太阳从地平线升起，天空由暗变亮，时长4秒",
    "两个方块从左右两边相向移动并碰撞，时长2秒",
    "一个字母 A 从小到大弹出，然后旋转一圈，时长3秒",
    "雨滴从天上落下，打在地上溅起水花，时长3秒",
    "一只小鸟从左边飞进来，停在树枝上，时长4秒",
    "一个圆形放大缩小（呼吸效果），时长2秒",
    "一颗星星在夜空中闪烁，时长3秒",
    "一艘小船在水面上上下漂浮，时长4秒",
    "一个粒子从中心向外扩散，时长3秒",
    "一个箭头从左向右延伸，指向右侧的目标，时长2秒",
    "文字从下往上滑入画面，时长2秒",
    "一个钟表的指针旋转一周，时长4秒",
    "气球缓缓升上天空，时长4秒",
    "书本翻开，书页由合到开，时长3秒",
    # 2026-12-29 扩容
    "一个方块沿正方形路径匀速移动一圈，时长4秒",
    "一支铅笔从画纸上被拿起并移开，时长2秒",
    "音符从左到右依次弹出并跳动，时长3秒",
    "一个月亮从新月渐变成满月，时长4秒",
    "三个色块依次从左到右滑入，时长3秒",
    "一个气泡上浮并破裂，时长2秒",
    "一个齿轮带动另一个齿轮反向旋转，时长4秒",
    "一颗流星划过夜空并留下轨迹，时长2秒",
    "一朵花的花瓣依次展开绽放，时长3秒",
    "一只海豚跃出水面再落入，时长3秒",
    "打字机逐字打出HELLO，时长3秒",
    "一个信号塔发出一圈圈扩散的波纹，时长3秒",
    "一只小鸡破壳而出，时长3秒",
    "云朵缓慢飘过山头，时长4秒",
    "一个进度圆环从0%转到100%，时长3秒",
]

UI_DESC = [
    "一个展示数据卡片的简约仪表盘",
    "一个用户登录表单，含用户名密码和按钮",
    "一个产品定价页，三档卡片对比",
    "一个个人资料卡片，含头像和简介",
    "一个待办事项列表，带勾选框",
    "一个天气卡片，显示温度和图标",
    "一个简单的聊天界面",
    "一个图片画廊网格布局",
    "一个进度条组件展示",
    "一个带搜索框的导航栏",
    "一个用户注册表单，含邮箱和密码",
    "一个作品集展示页，卡片网格",
    # 2026-12-29 扩容
    "一个移动端音乐播放器界面",
    "一个日历周视图组件",
    "一个商品详情页，含图片价格和购买按钮",
    "一个设置页面，含开关项列表",
    "一个股票行情卡片，含涨跌幅标识",
    "一个评分星级组件展示",
    "一个聊天机器人对话界面，含输入框",
    "一个仪表盘，含环形进度图",
    "一个照片墙瀑布流布局",
    "一个视频播放器控制条",
    "一个购物车页面，含商品列表和结算按钮",
    "一个分步表单（stepper）组件",
]

PLAN_REQ = [
    "做一个科普动画：单摆的简谐运动",
    "做一个讲解光合作用的动画",
    "做一个讲解细胞结构的动画",
    "做一个讲解太阳系运行的动画",
    "做一个讲解水循环的动画",
    "做一个讲解数据结构（栈和队列）的动画",
    "做一个讲解 DNA 双螺旋的动画",
    "做一个讲解潮汐现象的动画",
    # 2026-12-29 扩容
    "做一个讲解欧拉公式的动画",
    "做一个讲解月相变化的动画",
    "做一个讲解二分查找的动画",
    "做一个讲解彩虹形成原理的动画",
    "做一个讲解神经网络前向传播的动画",
    "做一个讲解浮力原理的动画",
    "做一个讲解TCP三次握手的动画",
    "做一个讲解电梯调度算法的动画",
]

SPEC_REQ = [
    "帮我做个小狐狸跳雪地的小动画",
    "整个像苹果官网那种风格的落地页",
    "做一个可爱的猫咪表情包动画",
    "做一个水墨风格的山水画",
    "做一个讲数学公式的动画",
    "做一个科技感的登录界面",
    "做一个儿童科普动画，讲种子发芽",
    "做一个Q版的城市地标插画",
    # 2026-12-29 扩容
    "做一个下雪天的夜晚动画",
    "做一个像无印良品风格的商品页",
    "做一个太空主题的加载动画",
    "做一个水墨风格的荷花动效",
    "做一个讲勾股定理的小动画",
    "做一个复古游戏机风格的启动界面",
    "做一个会眨眼的机器人动画",
    "做一个展示咖啡制作流程的动画",
]


def call_api(prompt, model, max_tokens=4096, timeout=300):
    """返回 (text, usage dict)"""
    key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("API_KEY")
    if not key:
        raise RuntimeError("DASHSCOPE_API_KEY 未设置")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    # 关闭思考，防止 reasoning 吃光 max_tokens 导致正文为空（按平台协议不同）
    if "deepseek.com" in BASE:
        payload["thinking"] = {"type": "disabled"}   # DeepSeek 官方：实测 reasoning_tokens=0
    else:
        payload["enable_thinking"] = False            # Qwen MaaS：实测 reasoning_content=None
    body = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    u = d.get("usage") or {}
    msg = d["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    # 思考型模型（qwen4-max 等）可能把 max_tokens 花光在 reasoning_content 上导致正文为空
    if not txt:
        raise ValueError("empty content (reasoning consumed token budget?)")
    return txt, {
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
    }


def verify_render(code, subtask, idx, workdir, raw_output=None):
    import run_verify as rv
    ext = ".html" if subtask in ("A_svg_animation", "A_webui_page") else ".svg"
    src = (workdir / f"a{ext}").resolve()
    if ext == ".html":
        low = code.lower()
        src.write_text(code if ("<html" in low or "<!doctype" in low)
                       else "<!doctype html><html><body>" + code + "</body></html>",
                       encoding="utf-8")
    else:
        src.write_text(code, encoding="utf-8")
    vout = (workdir / "verify").resolve()
    # WebUI 类只查横向越界（页面垂直可滚动，高于视口不是缺陷——合规报告 v4 后的口径修正）
    # 2026-12-31：raw_output 传入原始回复，让 aux code_complete 能查围栏闭合/截断
    rep = rv.verify_artifact(str(src), str(vout), frames=6, write_report=True,
                             layout_horizontal_only=(subtask == "A_webui_page"),
                             raw_output=raw_output)
    v = rep.get("verdict") or {}
    return {"ok": bool(v.get("usable_for_training")), "status": v.get("status"),
            "failed_gates": v.get("failed_gates"), "aux_failed": v.get("aux_failed")}


def verify_json(text, subtask):
    raw = (text or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    s = m.group(0) if m else raw
    try:
        obj = json.loads(s)
    except Exception as e:
        return {"ok": False, "status": "json_parse_fail", "failed_gates": ["json_parse"]}
    need = {"D_plan": ["shots", "layout", "timeline", "tricks"],
            "E_spec": ["subject", "style", "format", "size", "constraints", "deliverable"],
            }.get(subtask, [])
    missing = [k for k in need if k not in obj]
    return {"ok": not missing, "status": "pass" if not missing else "field_missing",
            "failed_gates": [] if not missing else ["field_missing"], "missing": missing}


def build_tasks():
    """拼出任务清单：(cls, subtask, kwargs)"""
    t = []
    for i, topic in enumerate(SVG_TOPICS):
        t.append(("A", "A_svg_illustration",
                  {"topic": topic, "style": SVG_STYLES[i % len(SVG_STYLES)]}))
    for d in ANIM_DESC:
        t.append(("A", "A_svg_animation", {"description": d}))
    for d in UI_DESC:
        t.append(("A", "A_webui_page", {"description": d}))
    for r in PLAN_REQ:
        t.append(("D", "D_plan", {"requirement": r}))
    for s in SPEC_REQ:
        t.append(("E", "E_spec", {"vague_request": s}))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--models", default="",
                    help="逗号分隔多模型轮跑：按各模型免费额度依次消耗，用完自动切换下一个。"
                         "合规白名单（reports/compliance_check_distill_api_v1.md v4）："
                         "qwen 系 + kimi 系可用；glm 禁用；deepseek 建议走官方直连平台")
    ap.add_argument("--token-budget", type=int, default=950000,
                    help="单模型 token 预算上限，达到即切换下一模型（默认 95 万，留余量）")
    ap.add_argument("--max-tokens", type=int, default=8192,
                    help="默认单次调用输出上限（D_plan 自动升到 16384，防 JSON 截断）")
    ap.add_argument("--repeat", type=int, default=1, help="任务清单重复轮次")
    ap.add_argument("--subtasks", default="",
                    help="逗号分隔，只跑指定子任务（如 A_webui_page,A_svg_animation）")
    ap.add_argument("--paid", action="store_true",
                    help="按量付费通道：额度按 --token-budget 计，不做 1M 免费额度记账")
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(",") if m.strip()] or [a.model]
    tasks = build_tasks()
    if a.subtasks.strip():
        keep = {s.strip() for s in a.subtasks.split(",") if s.strip()}
        tasks = [t for t in tasks if t[1] in keep]
    tasks = tasks * a.repeat
    run_tag = time.strftime("%H%M%S")
    print(f"models={models} tasks={len(tasks)} endpoint={BASE} paid={a.paid} run_tag={run_tag}",
          flush=True)

    ledger = _load_ledger()
    for model in models:
        quota = a.token_budget if a.paid else DEFAULT_FREE_QUOTA
        ent = ledger["models"].setdefault(
            model, {"free_quota": quota, "used_tokens": 0,
                    "billing": "pay_as_you_go" if a.paid else "free_quota",
                    "calls": 0, "n_ok": 0, "n_fail": 0, "runs": []})
        if a.paid:
            ent["free_quota"] = max(ent["used_tokens"] + a.token_budget, quota)
            ent["billing"] = "pay_as_you_go"
        remaining = ent["free_quota"] - ent["used_tokens"]
        budget = min(a.token_budget, remaining)
        if budget <= 0:
            print(f"[ledger] {model} 免费额度已用完（{ent['used_tokens']}/{ent['free_quota']}），跳过", flush=True)
            continue
        print(f"=== {model}：预算 {budget} tokens（已用 {ent['used_tokens']}/{ent['free_quota']}）===", flush=True)
        usage = run_model(model, tasks, budget, a.max_tokens, run_tag)
        ent["used_tokens"] += usage["prompt_tokens"] + usage["completion_tokens"]
        ent["calls"] += usage["calls"]
        ent["n_ok"] += usage["n_ok"]
        ent["n_fail"] += usage["n_fail"]
        ent["runs"].append({k: usage[k] for k in
                            ("prompt_tokens", "completion_tokens", "calls", "n_ok", "n_fail", "start", "end")})
        _save_ledger(ledger)


def run_model(model, tasks, token_budget, max_tokens, run_tag):
    """单模型跑一轮任务清单，返回 usage dict。跳过该模型已通过过的任务（按 prompt 去重）。"""
    mtag = model.replace(".", "_")
    # 按 prompt 去重：该模型已通过的任务不再重跑（CP3 问题 3 的修复：中断重跑不再产生同任务重复样本）
    done_ok = set()
    ok_path = OUT / f"bulk_ok_{mtag}.jsonl"
    if ok_path.exists():
        for line in open(ok_path, encoding="utf-8"):
            try:
                rec = json.loads(line)
                done_ok.add(hash(rec["messages"][0]["content"]))
            except Exception:
                pass
    ok_f = open(ok_path, "a", encoding="utf-8")
    bad_f = open(OUT / f"bulk_fail_{mtag}.jsonl", "a", encoding="utf-8")
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0,
             "n_ok": 0, "n_fail": 0, "n_retry": 0, "n_skip": 0,
             "start": time.strftime("%H:%M:%S")}

    for idx, (cls, subtask, kwargs) in enumerate(tasks):
        if usage["prompt_tokens"] + usage["completion_tokens"] >= token_budget:
            print(f"TOKEN BUDGET REACHED: {usage}", flush=True)
            break
        prompt = TEMPLATES[subtask](**kwargs)
        if hash(prompt) in done_ok:
            usage["n_skip"] += 1
            continue
        text = None
        # D_plan 要输出"思考过程 + JSON"，默认上限不够 → 单独升到 16384（CP3 实测 8192 仍截断）
        mt = 16384 if subtask == "D_plan" else max_tokens
        for attempt in range(4):
            try:
                text, u = call_api(prompt, model, max_tokens=mt)
                usage["prompt_tokens"] += u["prompt_tokens"]
                usage["completion_tokens"] += u["completion_tokens"]
                usage["calls"] += 1
                break
            except Exception as e:
                usage["n_retry"] += 1
                print(f"  retry {attempt+1}: {type(e).__name__} {str(e)[:120]}", flush=True)
                time.sleep(3)
        if text is None:
            usage["n_fail"] += 1
            continue

        code = text.strip()
        # 抽代码块：先试完整 fence，失败则手动剥掉开头的 ```lang 行
        # （输出被 max_tokens 截断时没有闭合 fence，正则匹配不到）
        m = re.search(r"```(?:\w+)?\s*\n(.*?)```", text, re.S)
        if m:
            code = m.group(1).strip()
        elif code.startswith("```"):
            lines = code.split("\n")
            code = "\n".join(lines[1:]).strip()
        if cls == "A":
            wd = (OUT / f"bulk_work/{mtag}_{run_tag}_{idx:04d}").resolve()
            wd.mkdir(parents=True, exist_ok=True)
            v = verify_render(code, subtask, idx, wd, raw_output=text)
        else:
            v = verify_json(code, subtask)

        rec = {
            "id": f"{model}-{run_tag}-{idx:04d}",
            "task_class": cls, "subtask": subtask,
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": code}],
            "verify": v,
            "meta": {"model": model},
        }
        (ok_f if v["ok"] else bad_f).write(json.dumps(rec, ensure_ascii=False) + "\n")
        usage["n_ok" if v["ok"] else "n_fail"] += 1
        print(f"[{idx+1}/{len(tasks)}] {cls}/{subtask} {v['status']} "
              f"tok={usage['prompt_tokens']+usage['completion_tokens']}", flush=True)

    ok_f.close(); bad_f.close()
    usage["end"] = time.strftime("%H:%M:%S")
    tot = usage["prompt_tokens"] + usage["completion_tokens"]
    print(f"DONE[{model}] calls={usage['calls']} ok={usage['n_ok']} fail={usage['n_fail']} "
          f"skip={usage['n_skip']} tokens={tot} "
          f"({usage['prompt_tokens']}p+{usage['completion_tokens']}c)", flush=True)
    json.dump(usage, open(OUT / f"bulk_usage_{mtag}.json", "w",
                          encoding="utf-8"), ensure_ascii=False, indent=2)
    return usage


LEDGER_PATH = OUT / "usage_ledger_v2.json"
DEFAULT_FREE_QUOTA = 1_000_000


def _load_ledger():
    """多模型额度总账（v2，不动 CP3 手工的 usage_ledger.json）。"""
    if LEDGER_PATH.exists():
        try:
            return json.load(open(LEDGER_PATH, encoding="utf-8"))
        except Exception:
            pass
    return {"note": "各模型免费额度总账；脚本每次跑完自动累加。白名单见合规报告 v4。",
            "models": {}}


def _save_ledger(ledger):
    ledger["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(ledger, open(LEDGER_PATH, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
