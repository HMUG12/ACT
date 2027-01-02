# CP8d：重复惩罚 1.1 配对复测（基座 vs adapter，18 题同题面对照）

**日期**：2027-01-02
**状态**：已完成（云端 04:44 base / 05:07 adapter，UTC；北京时间 12:44 / 13:07）
**产物**：`data/memore-d1/train/eval_cp8d/{rp11_base.json, rp11_adapter.json, score_base.json, score_adapter.json}`
**云端目录**：`/root/rivermind-data/poc/train/eval_cp8d/`

---

## 1. 测什么

用 CP8 的 18 题原题面（`cp8_bank_18.jsonl`：A_svg_illustration q01–q12 + E_spec q43–q48），只改一个变量：
在 `eval_bank.py` 的 `generate` 里加 `repetition_penalty=1.1`（新增 `--repetition-penalty`，默认 None，不污染冻结口径），`max_new_tokens=4096`，`do_sample=False`，`--no-resume`。
基座（glm-4.6v-flash 原权重）与 adapter（`out_full4096/epoch1`）各跑 18 题，共 36 次生成，约 43 分钟。

评分沿用 `scripts/train_d1/score_eval_bank.py`（usable = 未截断 ∧ 题库断言全过 ∧ 渲染验证 useful）。

## 2. 结果

| 子类 | 基座 rp=1.1 | adapter rp=1.1 | 对照：rp 关（CP8 / CP8b）基座 | 对照：rp 关 adapter |
|---|---|---|---|---|
| A_svg_illustration | **3 / 12** | **0 / 12** | 0 / 12（12 题全截断） | 0 / 12（12 题全截断） |
| E_spec | 6 / 6 | 6 / 6 | 6 / 6 | 4 / 6（q45、q48 啰嗦截断） |
| 合计 usable | **9 / 18** | **6 / 18** | — | — |

### 逐题（usable 判定）

**基座**：q04 ✔、q06 ✔、q09 ✔；q07 ✘（未截断但没写 `</svg>` 与 `<title>`，渲染 pass_with_aux_warning 缺 code_complete）；其余 8 题 4096 token 截断。

**adapter**：插画 12 题全部 ✘。其中 5 题写完了（q04 1,667 字符 / q07 2,036 / q08 4,346 / q09 1,419 / q11 1,886），4 题渲染验证通过（q07 挂 frame_determinism），但 **5 题全部缺 `<title>` 而断言不过**（q04 还缺主体词"都江堰鱼嘴分水"）；其余 7 题仍在 4096 token 截断。E_spec 6/6 全部正常（744–990 字符，15.8–21.9 秒）。

生成耗时：基座截断题约 100 秒/题，adapter 截断题约 157–170 秒/题（rp 的额外开销）。

## 3. 两个结论

1. **重复惩罚单独就能治「重复循环不闭合」，但不能把 adapter 救成可用。**
   插画从 0/12 截断→基座 3 题合格、adapter 4 题可渲染通过；同时 adapter 的 E_spec 从 4/6 回到 6/6（rp 关时 q45/q48 是模型自己啰嗦到 15,872 / 13,297 字符，预算 8192 也不够，加了 rp 后回归 700–900 字符）。代价是速度约 1.6 倍。
2. **adapter 插画 0/12 的直接原因不是不会画，而是没写 `<title>`。**
   训练集 `A_svg_illustration` 167 条里只有 **1 条**带 `<title>`（v1 与 v2 相同口径统计），模型根本没学过这个元素；评测断言强制要求 `<title>` + 题目主体中文词。这是训练目标与评测口径不一致（数据侧缺口），不是解码参数能拧回来的。

## 4. 下一步（按性价比）

| # | 动作 | 成本 | 预期 |
|---|---|---|---|
| 1 | 插画训练样本补 `<title>`/主体词（数据侧修复，可先做规则化补标题的做法验证） | 0（纯本地脚本） | 解开 adapter 5 题里至少 4 题（4 题渲染已过） |
| 2 | 用 v2 全量 2,275 条（含 CP5 认知数据）重训 2–3 轮 | 云机约 ¥3–5 | 修认知类缺口 + 让 title 进训练 |
| 3 | 是否把 repetition_penalty 写进冻结解码口径 | 需改冻结文档 + 报告 | 只在 2 之后才有意义 |

## 5. 附注

- 本地评分需用带 numpy/Pillow/playwright 的解释器（`/d/pyhon/python`），workbuddy 自带 3.13 无 numpy。
- 云端数据只在 `eval_cp8d/` 下 4 个文件 + `out_full4096/epoch1` 权重；云端机器已无进程在跑。
