# CP9-P0 结果：质检脚本 + 3 道渲染失败题复核 + 4096 被丢弃数据明细

**日期**：2027-01-02
**对应计划**：`reports/cp9_retro_rsi_plan_v1.md` 的 P0（全部 0 成本、本机完成）

---

## P0-1 自动化质检脚本（已完成）

- 脚本：`scripts/verify/check_free_html.py`（新增）
- 一条命令给任意单文件 HTML 打 6 项分：`closed`（闭合）、`self_contained`（无外链资源）、`has_animation`、`no_runtime_errors`（加载+点所有锚点，看 console/pageerror/请求失败）、`no_horizontal_overflow`（1280/768/390 三宽度）、`a11y_basics`（lang/title/viewport/唯一 h1/main/标题不跳级/alt/可读名称）。
- 验证（与今天人工核实完全一致）：

| 文件 | 结果 | 明细 |
|---|---|---|
| `prompt_homepage_v1.html`（模型原版） | **3 / 6** | 挂：`self_contained`（1 条 CDN）、`no_runtime_errors`（点 logo 抛 `querySelector('#')` 错）、`a11y_basics`（缺 main、h1→h3、4 个图标链接无可读名） |
| `prompt_homepage_v1_fixed.html`（手工修复版） | **6 / 6** | 全过；活跃动画 50 个 |

JSON 结果：`data/memore-d1/train/local_test/check_v1.json`、`check_fixed.json`。

## P0-2 三道「断言过、渲染挂」题的复核（E5）

用同一验证器（`scripts/verify/run_verify.py::verify_artifact`，frames=6）逐题重跑 + 重复 3 次：

| 题 | 现象 | 复核 | 结论 |
|---|---|---|---|
| q04 | `layout_violation` | 重跑仍挂。违例元素 `svg > path:nth-of-type(1)`，其 `d` 末尾 `t240 0 240 0 240 0 160 0` 一路向右实到 x=960，viewBox 宽 800 → **越界 160px** | **模型真缺陷**（不是检查器误杀） |
| q05 | `frame_determinism` | 重跑 3 次：pass / fail / pass → **时好时坏**。源文件含 SMIL 动画（`<animate>`×5、`<animateTransform>`×3、`<animateMotion>`×3） | 模型在静态插画里塞了墙钟计时动画；违反项目「动画必须 t 驱动」的硬规则，检验器只能概率性抓到 |
| q09 | `frame_determinism` | 重跑 3 次：pass / fail / fail；源文件含 `<animate>`×8 | 同上 |

**处理建议**：评分器加一条确定性判据——SVG 里出现 `<animate`/`<set>`/`<animateTransform>` 等 SMIL 元素时直接标「非确定性动画」失败，不再依赖两次截图像素碰运气。这样 q05/q09 会稳定判失败（符合项目规则），也避免假阴性（现在有一次碰巧 pass）。该改动涉及冻结评分口径，按 RSI 规则先记版本再改。

## P0-3 4096 长度被丢弃的 409 条明细

用本机 tokenizer 对 `mini_sft_v2_title_clean.jsonl` 2,263 条逐条计数（user+assistant 全量）：

| 子类 | 总条数 | 超 4096 被丢 | 保留 | 保留率 |
|---|---|---|---|---|
| A_svg_chart | 390 | **243** | 147 | 38% |
| B_self_eval | 92 | **57** | 35 | 38% |
| C_fix | 35 | **26** | 9 | 26% |
| A_svg_illustration | 155 | 29 | 126 | 81% |
| A_webui_page | 477 | 17 | 460 | 96% |
| A_illustration | 400 | 15 | 385 | 96% |
| A_svg_animation | 112 | 8 | 104 | 93% |
| D_plan | 21 | 6 | 15 | 71% |
| F_code_explain | 20 | 6 | 14 | 70% |
| A_animation | 400 | 2 | 398 | 99.5% |
| E_spec | 32 | 0 | 32 | 100% |
| F_code_debug | 26 | 0 | 26 | 100% |
| F_code_impl | 66 | 0 | 66 | 100% |
| G_brief_done | 8 | 0 | 8 | 100% |
| G_brief_followup | 29 | 0 | 29 | 100% |
| **合计** | **2,263** | **409** | **1,854** | **82%** |

长度分布：中位 1,983 / P90 4,799 / 最长 13,313 token。
认知类保留：B 35 + C 9 + D 15 + E 32 + F 106 + G 37 = **234 条**（占保留集 12.6%），原本 329 条。

**建议处理**：
1. `A_svg_chart`（丢 243 条）：这类不是当前评测重点，**保持丢弃**（省钱），或后续用短图表规则重生成；
2. `B_self_eval`（57）、`C_fix`（26）：认知核心，**值得花钱重生成短版**（约 80 条，按之前 ¥24/50–100 条估约 ¥10–20），因为这两类被砍得最狠；
3. 其余小类：随缘，不专门处理。

## 产出文件

- `scripts/verify/check_free_html.py`（新）
- `data/memore-d1/train/local_test/check_v1.json`、`check_fixed.json`
- `data/memore-d1/train/eval_cp8e/svg_probe/{q04,q05,q09}.svg` 及验证目录

---

## P0-4 评分器加固（v2）：SMIL 确定性判据 + 重算三个模型

按 P0-2 的结论，在 `scripts/train_d1/score_eval_bank.py` 加了确定性规则：渲染类题的 SVG 源码里出现 `<animate`/`<animateTransform`/`<animateMotion`/`<set`（SMIL 墙钟动画）时，直接记 `verify_smil_wallclock=true`、`failed_gates += nondeterministic_smil`、usable 判不过——不再依赖两次截图像素碰运气。

重算三个模型（同一题库/口径，18 题）：

| 模型 | 旧评分（无 SMIL 判据） | 新评分 v2（含 SMIL 判据） | 变化 |
|---|---|---|---|
| 基座 | 9/18（插画 3：q04/q06/q09） | **9/18**（插画 3：q04/q06/q09） | 无变化（基座 0 条 SMIL） |
| 旧 adapter（v1，1 轮） | 6/18（插画 0） | **6/18**（插画 0） | 无变化（本来就挂） |
| 新 adapter（v2clean，2 轮） | 9/18（插画 3：q02/q07/q10） | **8/18**（插画 2：q02/q10） | **-1：q07 因含 13 处 SMIL 被稳定判失败** |

结论修正：**新 adapter 在加固口径下是 8/18，比基座 9/18 少 1 题**（0.5 个题的差异，n=12 插画题下不具统计显著性）。此前「9/18 打平」里 q07 那次通过是 `frame_determinism` 的概率性放过（SMIL 动画两次截图像素碰巧一致）造成的虚高。SMIL 在三个模型的插画输出里出现情况：基座 0 题；旧 adapter 5 题（q03/q04/q07/q11/q12）；新 adapter 5 题（q03/q05/q06/q07/q09）——说明「往静态插画里塞 SMIL 动画」是 adapter 的普遍习惯缺陷，不是个案。

两个模型的新评分文件：
`data/memore-d1/train/eval_cp8d/score_base_v2.json`、`score_adapter_old_v2.json`、`data/memore-d1/train/eval_cp8e/score_adapter_v2clean_v2.json`；日志 `eval_cp8e/rescore_v2.log`。
