# CP5 评测题库 v1 与配对统计方案（2027-01-01）

## 一、交付物

| 文件 | 作用 |
|---|---|
| `scripts/train_d1/question_bank_v1.jsonl` | 48 题固定题库，含 subtask、prompt、topic_keywords、assertions |
| `scripts/train_d1/eval_bank.py` | 云端 GPU 逐题生成，记录 `truncated` 与耗时 |
| `scripts/train_d1/eval_stats.py` | 纯标准库：usable 率、Wilson 95%CI、配对精确 McNemar、按 subtask 分组 |
| `scripts/train_d1/score_eval_bank.py` | 把 `eval_bank.py` 原始结果按题库断言 + 验证器评成逐题标注（usable），产出可直接喂 `eval_stats.py` 的 JSON |
| `reports/cp5_eval_bank_v1.md` | 本报告 |

本机无 GPU，本轮未执行任何模型加载或推理；只做了静态校验与离线自检。

## 二、题库构成

| subtask | 题量 | id 范围 | 题型 |
|---|---:|---|---|
| A_svg_illustration | 12 | q01–q12 | 扁平 SVG 插画，要求 `viewBox`、`<title>` 与可见主题 |
| A_svg_animation | 12 | q13–q24 | 完整 HTML 动画，要求 `window.renderAt(t)` 确定性时间轴 |
| A_webui_page | 12 | q25–q36 | 800px 视口 WebUI 页面，要求语义化 HTML、无外部 CDN、无横向溢出 |
| D_plan | 6 | q37–q42 | 视觉动效制作规划，固定 4 个 JSON 数组键 |
| E_spec | 6 | q43–q48 | 模糊需求结构化规格，固定 7 个 JSON 键 |
| **合计** | **48** | q01–q48 | 全部单轮、自包含、明确输出格式 |

每题都包含输出格式约束；A 类明确要求只输出围栏代码块，D/E 类明确要求只输出一个 `json` 代码块及固定键。

## 三、断言类型统计

| subtask | 题量 | must_match | must_contain | must_not_contain | 断言合计 |
|---|---:|---:|---:|---:|---:|
| A_svg_illustration | 12 | 12 | 36 | 12 | 60 |
| A_svg_animation | 12 | 24 | 36 | 12 | 72 |
| A_webui_page | 12 | 12 | 36 | 12 | 60 |
| D_plan | 6 | 6 | 24 | 6 | 36 |
| E_spec | 6 | 6 | 42 | 6 | 54 |
| **合计** | **48** | **60** | **174** | **48** | **282** |

固定断言口径：
- SVG：`must_match` 检查 `<svg ... viewBox>`；`must_contain` 检查 `</svg>`、`<title>`、主题标题文本；`must_not_contain` 检查 `TODO`。
- 动画：`must_match` 检查 `<!doctype html>` 与 `window.renderAt =` 形式赋值；`must_contain` 检查 `window.renderAt`、主题标题、`</html>`；禁 `TODO`。
- WebUI：`must_match` 检查 `<!doctype` 或 `<html`；`must_contain` 检查 `</html>`、`box-sizing`、主标题；禁 `TODO`。
- D/E：`must_match` 检查 `json` 代码围栏；`must_contain` 检查固定 JSON 键名；禁 `TODO`。

## 四、训练集泄漏检查

检查对象：`data/memore-d1/train/mini_sft_v2_all.jsonl` 全部 **2483 条**记录的 user prompt（多模态记录拼接其 text 部分）。规则：任一 `topic_keywords` 作为子串出现在任一训练 prompt 中即判碰撞；`SVG/插画/扁平/动画/页面/响应式/无外部依赖` 等通用词不放进 `topic_keywords`。

- 候选词预检：96 个主题词，碰撞 **0**。
- 成稿复检：48 题共 **96 个** `topic_keywords`（96 个唯一），碰撞 **0**，残留 **0**。
- 草稿阶段未触发泄漏改写；仅做了一处非泄漏自检修正：q07 的 `topic_keywords` 含「侗族鼓楼」，原 prompt 只写「鼓楼」，已把 prompt 的表述补全为「侗族鼓楼」，确保关键词与题面一致。
- 已规避旧题主题；作为对照，旧主题词在训练 prompt 中确有命中，例如「红球」10 次、「天气卡片」5 次、「雪山」3 次、「木屋」2 次，因此新题全部避开这些题材。
- 所有 96 个主题词均出现在各自题面中；48 行 JSONL 均可 `json.loads`，48 个 id 唯一。

## 五、截断判定规则（eval_bank.py）

逐题记录 `truncated`，满足任一条件即为 `true`：
1. 本次新生成 token 数 `>= --max-new-tokens`（命中长度上限）；
2. 输出 `strip()` 后为空；
3. 输出不以 `</svg>` 或 `</html>` 结尾，且不构成闭合代码围栏（结尾为 ``` 且全文至少出现 2 个 ```）。

说明：`truncated` 只回答“是否在生成阶段被长度上限或中途收尾截断”；是否“代码写完整/能渲染”仍由 `run_verify.py` 的 `code_complete` 与 4 项 Gate 判定，二者不能互相替代。

## 六、云端运行命令

先在云端项目根（或把脚本与题库放到同一目录）执行；本机不执行。

```bash
# 基座
python scripts/train_d1/eval_bank.py \
  --model /root/rivermind-data/poc/glm-4.6v-flash \
  --adapter none \
  --bank scripts/train_d1/question_bank_v1.jsonl \
  --out /root/rivermind-data/poc/train/eval_bank_base.json \
  --max-new-tokens 3000

# LoRA（把 epoch2 换成待测 adapter 路径）
python scripts/train_d1/eval_bank.py \
  --model /root/rivermind-data/poc/glm-4.6v-flash \
  --adapter /root/rivermind-data/poc/train/out/epoch2 \
  --bank scripts/train_d1/question_bank_v1.jsonl \
  --out /root/rivermind-data/poc/train/eval_bank_epoch2.json \
  --max-new-tokens 3000
```

输出 JSON 结构：
```json
{
  "adapter": "none 或 adapter 路径",
  "max_new_tokens": 3000,
  "results": [
    {
      "id": "q01",
      "subtask": "A_svg_illustration",
      "prompt": "...",
      "output": "...",
      "char_len": 1234,
      "truncated": false,
      "elapsed_s": 12.34
    }
  ]
}
```

## 七、逐题标注与 eval_stats 用法

配对统计前，需要把两份生成结果转成逐题标注 JSON。支持两种输入：
1. 数组：`[{"id":"q01","subtask":"...","usable":true}, ...]`
2. 云端/其他脚本结果：`{"results":[{"id":"q01","subtask":"...","verdict":{"usable_for_training":true}}, ...]}`

已提供自动化入口 `scripts/train_d1/score_eval_bank.py`（2027-01-01 新增）：读 `eval_bank.py` 的 JSON + 题库，逐题做 ①截断判定 ②题库断言（must_contain / must_match / must_not_contain）③ A 类走 `verify_artifact(..., raw_output=output)`，WebUI 仅 `A_webui_page` 开 `layout_horizontal_only=True`，以 `verdict["usable_for_training"]` 为准；D/E 类无渲染 Gate，仅静态断言通过即记为 usable（报告中单独标注，不能当作渲染验收）。

```bash
# 云端生成后，在本地/云端评分（需 playwright）
python scripts/train_d1/score_eval_bank.py --eval eval_bank_base.json --out annot_base.json
python scripts/train_d1/score_eval_bank.py --eval eval_bank_epoch2.json --out annot_epoch2.json
```

本地已用 5 题合成样例做正例（5/5 usable，A 类 3 题真实过 4 Gate）与 4 题负例（全 FAIL：缺 title/截断/缺 JSON 键）验证；负例 `eval_stats.py` 能正确报 id 不一致。

```bash
python scripts/train_d1/eval_stats.py --self-test
python scripts/train_d1/eval_stats.py \
  --a /root/rivermind-data/poc/train/annotations_base.json \
  --b /root/rivermind-data/poc/train/annotations_epoch2.json \
  --out /root/rivermind-data/poc/train/stats_epoch2_vs_base.json
```

统计口径：
- 两模型各自 `usable` 率；Wilson 95% 置信区间（`z = 1.959963984540054`）。
- 配对不一致对：`b` = 仅 A usable、B 不 usable；`c` = 仅 A 不 usable、B usable。
- 精确 McNemar 双尾 p：`min(1, 2 * Σ_{i=0}^{min(b,c)} C(b+c, i) / 2^(b+c))`；无 scipy。
- 按 subtask 分组重复上述统计；子组样本量很小，仅作探索性参考，不做多重比较校正后宣称结论。
- 两份标注的 id 集合必须完全一致，重复/缺失会报错，避免错配。

## 八、基线与 LoRA 的 A/B 判据

1. 同一 48 题、同一 prompt、同一 greedy 解码、同一 `max_new_tokens=3000`、同一验证器版本。
2. 主判据是**配对 McNemar 双尾精确检验**：报告 `b`、`c`、`p`、两模型 usable 率与 Wilson 95%CI；显著性门槛 α=0.05。
3. 只有 `p < 0.05` 才能说 A/B 有统计显著差异；“p ≥ 0.05”只表示当前 48 题不足以证明差异，不表示等效。
4. 参考样本量直觉：若所有不一致对都偏向同一模型，需至少 `b+c=6` 才能达到双侧精确 `p=0.03125`；因此 48 题主要能识别较大的方向性差异。
5. `truncated=true` 的样本必须按失败计入 usable（不可人工挑掉），并在报告中单列截断率；否则会把“写不完”误当成能力差异。

## 九、当前局限

- 本机无 GPU，未实跑 `eval_bank.py`，无法提供真实基座/LoRA 生成结果与耗时。
- D/E 类没有可渲染产物，当前只有静态 JSON 键与围栏断言；断言可检查“格式像不像规格”，不能验证规划质量或规格语义正确性。
- 静态断言是子串/正则，存在可被模板化文本命中的风险；A 类需保留渲染 4-Gate + `code_complete` 作为最终 usable 依据。
- 48 题分布只覆盖 A_svg_illustration / A_svg_animation / A_webui_page / D_plan / E_spec，不覆盖 B 感知与 C 修正；B/C 能力仍需 CP5 多模态数据与独立评测。
- 题库为单轮中文任务，未覆盖多轮追问、图像输入和真机视觉感知；`max_new_tokens=3000` 的云端显存/耗时需实跑确认。
- 题库主题词仅保证与当前 `mini_sft_v2_all.jsonl` 的 2483 条 prompt 无子串碰撞；后续训练集更新后应重跑同一碰撞脚本。

## 十、本地自检结果

- `question_bank_v1.jsonl`：48 行、48 个唯一 id；分布 12 / 12 / 12 / 6 / 6，与要求一致；所有 60 条 `must_match` 正则均可编译。
- 泄漏检查：训练集 2483 条 prompt，96 个 `topic_keywords` 碰撞 0，96 个关键词全部出现在各自题面。
- `python -m py_compile scripts/train_d1/eval_bank.py scripts/train_d1/eval_stats.py scripts/train_d1/eval_mini_qlora.py` 通过；`verify_eval_outputs.py` 亦编译通过。
- `eval_stats.py --self-test`：`b=0,c=10 -> p=0.001953125`、`b=c=5 -> p=1.0`，均通过。
- `eval_bank.py`：本机无 torch 时 `--help` 可运行；`load_bank()` 读入 48 题；截断单测覆盖 token 命中、闭合围栏、原生 `</svg>`、原生 `</html>`、未闭合围栏、空输出，6/6 符合预期。

