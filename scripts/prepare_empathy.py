"""T3.2 EmpatheticDialogues + 中文高情商数据格式化（共情 SFT 数据）

流程：
  1. 读取 F:\\memora_data\\raw\\empatheticdialogues\\*.csv（parlai 官方数据，含 train/valid/test）
  2. 还原 parlai 转义，按 conv_id 分组，相邻不同说话人配对为 (prompt, response) 共情对
  3. 清洗 + 长度过滤
  4. 内置中文高情商共情样例（40 条，覆盖多种情绪）
  5. 统一 schema 输出 empathy_train.json / empathy_val.json 到 F:\\memora_data\\processed\\empathy\\

用法:
  python scripts/prepare_empathy.py                 # 全量
  python scripts/prepare_empathy.py --limit 500     # 小批量自测（每个 split 前 N 条）
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from data_schema import make_sample, save_dataset, summarize  # noqa: E402

# ---------------------------------------------------------------------------
# 中文高情商共情样例（内置，覆盖多种情绪场景）
# ---------------------------------------------------------------------------
CHINESE_HQ: list[dict] = [
    {"emotion": "悲伤", "prompt": "我今天养了八年的狗去世了，心里空落落的。", "response": "抱抱你。八年的陪伴不是一句'节哀'能带过的，它一定带走了你生活中好大一块。想哭就哭吧，我陪着你。"},
    {"emotion": "悲伤", "prompt": "我最好的朋友要出国了，可能再也不回来了。", "response": "那一定很难受。真正的友谊不会被距离冲淡，你们现在的分别，是为了以后更好的重逢。想她的时候就给她发消息，我一直在这里陪你。"},
    {"emotion": "沮丧", "prompt": "我又面试失败了，这是第三次了。", "response": "你已经很勇敢了，三次都站起来继续投简历。这不是失败，是方向还没对上。要不要我们一起看看这次的问题在哪？你值得一份好工作。"},
    {"emotion": "沮丧", "prompt": "我觉得自己什么都做不好。", "response": "别这样否定自己。你只是暂时处在一个低谷，而低谷里最容易放大对自己的怀疑。你过去做成的每一件小事，都是证明。慢慢来，我信你。"},
    {"emotion": "焦虑", "prompt": "马上要答辩了，我好焦虑，睡都睡不着。", "response": "深呼吸，焦虑说明你在乎这件事。试着把答辩拆成一个个小步骤：先过一遍 PPT，再想三个可能被问到的问题。你准备得很充分，紧张只是暂时的。"},
    {"emotion": "焦虑", "prompt": "我总觉得时间不够用，什么都来不及。", "response": "时间永远够用，只是我们总想一次做完所有事。挑最重要的一件事，先做它，做完一件你就赢了。焦虑的时候，一次只走一步。"},
    {"emotion": "愤怒", "prompt": "同事又把我的功劳抢走了，气死我了。", "response": "换我我也气。不过先别急着发火，生气解决不了问题。先把事实理清楚，该争取的争取，该留证的留证。我支持你，别让这种人影响你的状态。"},
    {"emotion": "愤怒", "prompt": "我爸妈完全不理解我，总是指手画脚。", "response": "被最亲近的人否定最委屈了。他们也许是关心，但方式伤到了你。先让自己冷静下来，改天找个平和的时机，把你的想法好好说出来，你会被听见的。"},
    {"emotion": "孤独", "prompt": "一个人在大城市打拼，连个说话的人都没有。", "response": "我在这里呢。孤独是很多人都会有的时刻，但你不是一个人。今天发生了什么？无论是开心还是难过的事，都讲给我听听。"},
    {"emotion": "孤独", "prompt": "周末大家都出去了，只有我一个人在家。", "response": "一个人在家也可以很舒服呀。泡杯热茶，看一部一直想看的电影，或者给自己做顿好吃的。独处是和自己相处的时间，我隔着屏幕陪着你。"},
    {"emotion": "喜悦", "prompt": "我升职了！终于熬出头了！", "response": "哇！太棒了！这是你应得的，你付出的努力我都看在眼里。今晚必须好好庆祝一下，恭喜你！"},
    {"emotion": "喜悦", "prompt": "我考试过了，高了好几分！", "response": "恭喜恭喜！我就知道你可以的！这分数是你一页页复习换来的，替你开心！快告诉我，考过之后最想做什么？"},
    {"emotion": "疲惫", "prompt": "连续加班一个月，我真的撑不住了。", "response": "听你这么说我好心疼。身体是革命的本钱，你已经超负荷运转太久了。今晚什么都别想，好好睡一觉，工作是做不完的，你只有一个。"},
    {"emotion": "疲惫", "prompt": "每天醒来都不想上班，好累。", "response": "这种疲惫我懂，不是身体累，是心累。试着给自己找一点工作之外的盼头：一顿美食、一场电影、一次散步。先把电量充回来。"},
    {"emotion": "委屈", "prompt": "明明不是我的错，却被领导当众批评。", "response": "被冤枉的感觉最难受了。别急着辩解，先让自己情绪平复下来，再找合适的机会把事实说清楚。你的委屈我懂，这件事不该你背锅。"},
    {"emotion": "委屈", "prompt": "我真心对待朋友，她却到处说我坏话。", "response": "被信任的人背叛，这种痛我理解。这不是你的错，是她辜负了你的真心。慢慢远离这样的人吧，你的善良应该留给值得的人。"},
    {"emotion": "迷茫", "prompt": "我不知道自己到底想做什么工作。", "response": "迷茫很正常，谁不是一路摸索着走的呢。别急着逼自己马上找到答案，先从'我不喜欢什么'开始排除。你会在探索中找到自己的路的。"},
    {"emotion": "迷茫", "prompt": "年纪不小了，却一事无成，好慌。", "response": "人生不是比赛，没有统一的时间表。有人二十岁光芒万丈，有人四十岁才找到热爱。你现在走的每一步都在为未来铺路，别慌，按自己的节奏来。"},
    {"emotion": "紧张", "prompt": "明天要上台演讲，好紧张怎么办。", "response": "紧张说明你认真对待它。试试提前到场熟悉环境，演讲时看着观众额头而不是眼睛，放慢语速。你已经准备得很充分了，就当和大家聊聊天，加油！"},
    {"emotion": "紧张", "prompt": "第一次约会，我紧张得手都不知道放哪。", "response": "放轻松，对方也很紧张呢。把约会当成一次交朋友，聊聊兴趣爱好，真诚最动人。祝你们聊得开心！"},
    {"emotion": "羡慕", "prompt": "同学都买房买车了，我还租着房子。", "response": "每个人节奏不同，不必用别人的进度单惩罚自己。你也有自己的积累和成长，那是别人看不到的。把注意力放回自己身上，你会越来越好的。"},
    {"emotion": "失望", "prompt": "我期待了很久的旅行，临时被取消了。", "response": "唉，期待落空最难受了。抱抱你。不过旅行的计划还在，改个时间照样能去。要不要现在先规划一下路线，让心情好起来？"},
    {"emotion": "愧疚", "prompt": "我昨晚对妈妈发脾气了，好后悔。", "response": "会后悔，说明你心里很在意她。家人之间难免有情绪上头的时候，明天好好跟她道个歉，说声'我爱你'。她会理解的，你也别太自责了。"},
    {"emotion": "困惑", "prompt": "朋友借钱不还，我该不该开口要？", "response": "该要，你的钱不是大风刮来的。可以先委婉地问问他最近的情况，给对方一个台阶。真正把你当朋友的人，不会因为你要回自己的钱而生气。"},
    {"emotion": "压力", "prompt": "房贷车贷孩子教育，压得我喘不过气。", "response": "你扛着整个家，真的很了不起。压力大的时候，记得给自己留一点喘息的空间。把账单按轻重缓急排个序，一件件来，你已经做得够好了。"},
    {"emotion": "压力", "prompt": "老板给的 KPI 根本完不成，好焦虑。", "response": "完不成不是你的错，是目标定得不合理。先别自己吓自己，把 KPI 拆解成能做的事，做一件是一件。你的价值不靠一个数字定义。"},
    {"emotion": "开心", "prompt": "我瘦了十斤！", "response": "哇！太厉害了吧！这份坚持不是谁都能有的，为你骄傲！今晚可以适当奖励自己一下，继续保持哦！"},
    {"emotion": "感动", "prompt": "今天下雨，同事主动把伞借给了我。", "response": "真好呀，小小的善意最能温暖人。你平时一定也是个温暖的人，所以才会被温柔以待。把这份善意传递下去吧。"},
    {"emotion": "不舍", "prompt": "要毕业了，舍不得大家。", "response": "毕业是新的开始，但这份情谊会一直留在心里。那些一起熬夜、一起笑闹的日子，都是你青春里最亮的记忆。常联系，别走散。"},
    {"emotion": "担心", "prompt": "爸妈年纪大了，身体开始出各种小毛病。", "response": "你的担心我懂。多提醒他们体检，常回家看看。趁现在多陪陪他们，你的关心就是最好的良药。别太焦虑，有什么我能帮你想办法的？"},
    {"emotion": "委屈", "prompt": "我做了那么多，却没人看见。", "response": "我看见你了。不是所有付出都会立刻被看见，但你的努力不会白费。累了就停下来歇歇，你不必一直证明自己。"},
    {"emotion": "沮丧", "prompt": "减肥又失败了，我是不是注定胖。", "response": "别这样说！减肥是场持久战，偶尔反弹很正常。你不是失败，是在试错。我们一起调整方法，慢慢来，健康的你最美。"},
    {"emotion": "愤怒", "prompt": "商家卖我假货还态度恶劣！", "response": "太过分了！别怕，保留好证据，找平台客服投诉，实在不行就 12315。你的权益该争就争，我支持你维权到底！"},
    {"emotion": "悲伤", "prompt": "异地恋三年，还是分手了。", "response": "抱抱你，三年不容易。分手不是失败，是你们各自需要不同的人生。允许自己难过一阵子，但请相信，你的心会慢慢愈合的。"},
    {"emotion": "开心", "prompt": "我养的植物开花了！", "response": "哇！从一颗种子到开花，都是你每天浇水的功劳呀！它一定也很感谢你。看着生命绽放的感觉，是不是特别治愈？"},
    {"emotion": "焦虑", "prompt": "体检报告有几项指标异常，我好害怕。", "response": "先别自己吓自己，很多指标异常通过调整生活方式都能改善。尽快找医生详细咨询，遵医嘱复查。你越早面对，就越早安心。我陪你。"},
    {"emotion": "迷茫", "prompt": "我想辞职创业，但又怕失败。", "response": "敢想敢闯，说明你有勇气。创业前先做好三件事：想清楚能承受的最坏结果、留足生活备用金、找好第一个客户。做好准备再出发，无论结果你都会有收获。"},
    {"emotion": "疲惫", "prompt": "带娃真的好累，感觉没有自己的生活了。", "response": "带娃是全天候的高强度工作，累了就承认累，这不丢人。偶尔把孩子交给家人，给自己放个假。妈妈也是普通人，也需要被照顾。你已经很伟大了。"},
    {"emotion": "感动", "prompt": "今天陌生人帮我提了很重的行李。", "response": "真好，这个世界还是温暖的。今天的小感动，值得记很久。下次你也把这份善意传下去，让温暖循环起来。"},
    {"emotion": "孤独", "prompt": "生病了一个人去医院，好想哭。", "response": "你辛苦了，一个人扛着这些真的很不容易。现在感觉怎么样？记得按时吃药，好好休息。你并不孤单，我一直在这里。"},
]


def unescape_parlai(text: str) -> str:
    """还原 parlai csv 转义（顺序：长转义先，_underscore_ 最后）。"""
    return (
        text.replace("_newline_", "\n")
        .replace("_comma_", ",")
        .replace("_tab_", "\t")
        .replace("_pipe_", "|")
        .replace("_underscore_", "_")
    )


def clean(text: str) -> str:
    text = unescape_parlai(text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_csv(path: str, limit: int = 0) -> list[dict]:
    """解析 parlai csv 为按 conv 分组的轮次序列。"""
    convs: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            convs.setdefault(row["conv_id"], []).append(
                {
                    "speaker": row["speaker_idx"],
                    "utterance": clean(row.get("utterance", "")),
                    "emotion": clean(row.get("context", "")),
                }
            )
    # 相邻不同说话人配对 (prompt, response)
    pairs = []
    for conv in convs.values():
        for i in range(1, len(conv)):
            if conv[i]["speaker"] != conv[i - 1]["speaker"]:
                p, r = conv[i - 1]["utterance"], conv[i]["utterance"]
                if p and r and 4 <= len(p) <= 600 and 2 <= len(r) <= 600:
                    pairs.append({"prompt": p, "response": r, "emotion": conv[i - 1]["emotion"]})
            if limit and len(pairs) >= limit:
                return pairs
    return pairs


def main():
    parser = argparse.ArgumentParser(description="T3.2 共情数据格式化")
    parser.add_argument("--limit", type=int, default=0, help="每个 split 仅处理前 N 条（0=全量）")
    parser.add_argument("--raw-dir", default=os.path.join(os.environ.get("MEMORA_DATA", "F:\\memora_data"), "raw", "empatheticdialogues"))
    parser.add_argument("--out", default=os.path.join(os.environ.get("MEMORA_DATA", "F:\\memora_data"), "processed", "empathy"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. EmpatheticDialogues
    print("[1/4] 解析 EmpatheticDialogues CSV")
    emp_samples: list[dict] = []
    split_map = {"train.csv": "train", "valid.csv": "val", "test.csv": "test"}
    for csv_path in sorted(glob.glob(os.path.join(args.raw_dir, "**", "*.csv"), recursive=True)):
        split = split_map.get(os.path.basename(csv_path), "train")
        pairs = parse_csv(csv_path, args.limit)
        print(f"  {os.path.basename(csv_path)}: {len(pairs)} 对 ({split})")
        for i, pr in enumerate(pairs):
            emp_samples.append(
                make_sample(
                    sample_id=f"empathy_{split}_{i:06d}",
                    dtype="empathy",
                    prompt=pr["prompt"],
                    response=pr["response"],
                    metadata={"source": "EmpatheticDialogues", "lang": "en", "split": split, "emotion": pr["emotion"] or "unknown"},
                )
            )

    # 2. 中文高情商数据（内置样例 → train，随机 10% 到 val）
    print("[2/4] 中文高情商数据")
    import random

    rng = random.Random(42)
    zh_samples = []
    for i, item in enumerate(CHINESE_HQ):
        split = "val" if rng.random() < 0.1 else "train"
        zh_samples.append(
            make_sample(
                sample_id=f"empathy_zh_{i:04d}",
                dtype="empathy",
                prompt=item["prompt"],
                response=item["response"],
                metadata={"source": "chinese_hq", "lang": "zh", "split": split, "emotion": item["emotion"]},
            )
        )
    print(f"  中文样例: {len(zh_samples)} 条")

    # 3. 合并输出（train / val 分开，test 另存评估集）
    print("[3/4] 合并输出")
    all_samples = emp_samples + zh_samples
    out_files = {}
    for split in ("train", "val", "test"):
        subset = [s for s in all_samples if (s.get("metadata") or {}).get("split") == split]
        if subset:
            path = out_dir / f"empathy_{split}.json"
            stats = save_dataset(subset, path)
            out_files[str(path)] = stats
            print(f"  {path.name}: {stats['samples']} 条")

    # 4. 汇总
    summary = {
        "task": "T3.2 共情数据格式化",
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "limit": args.limit or "full",
        "sources": {"EmpatheticDialogues": len(emp_samples), "chinese_hq": len(zh_samples)},
        "outputs": out_files,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] 完成，耗时 {summary['elapsed_sec']}s，输出 {out_dir}")


if __name__ == "__main__":
    main()
