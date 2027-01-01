# CP7 路线 C：48 题题库配对评测结果（基座 vs `out_full4096/epoch1`）

**日期**：2027-01-01
**状态**：🟡 评测已完成；总体差异**不显著**，动画子类显著改善、E_spec 有回退、插画子类因 token 上限全军覆没。
**数据**：`data/memore-d1/train/eval_cp7/`（`eval_bank_{base,adapter}.json`、`ann_{base,adapter}.json`、`stats_adapter_vs_base.json`、四份日志）

---

## 1. TL;DR

- 48 题、同题库、`max_new_tokens=3000`、greedy、thinking 关闭；云端 RTX 4090D 24G，基座生成 1,808s + adapter 3,403s（含 2 次模型加载合计约 1h25m，≈¥1.8）。
- **总体 usable：基座 23/48（47.92%，Wilson95 [34.5%, 61.7%]）→ adapter 27/48（56.25%，Wilson95 [42.3%, 69.3%]）；+4 题，配对 McNemar 精确 p = 0.388（不显著）。**
- 唯一显著改善：**A_svg_animation 0/12 → 7/12（p = 0.0156）**，来自确定性时间轴 / seek 一致性 / 动画活动性三项。
- **A_svg_illustration 12 题两模型都是 0**：全部撞 3000 token 上限（输出 Inkscape 风格超长 SVG），该子类本期没有区分度。**补充实验（6000 token）已做：仍是 0/12 vs 0/12、两模型 12/12 截断，结论不变（见 §9）。**
- **E_spec 6/6 → 4/6 回退**：adapter 的 E_spec 输出平均长度从 531 字符涨到 2,437 字符，2 题 JSON 被截断。
- A_webui_page 11/12 → 10/12（p=1.0）、D_plan 6/6 持平。

---

## 2. 主结果

| 子类 | n | 基座 usable | adapter usable | 仅基座过 (b) | 仅 adapter 过 (c) | 精确 McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| A_svg_animation | 12 | 0 | 7 | 0 | 7 | **0.0156** |
| A_svg_illustration | 12 | 0 | 0 | 0 | 0 | 1.0 |
| A_webui_page | 12 | 11 | 10 | 2 | 1 | 1.0 |
| D_plan | 6 | 6 | 6 | 0 | 0 | 1.0 |
| E_spec | 6 | 6 | 4 | 2 | 0 | 0.5 |
| **合计** | **48** | **23 (47.92%)** | **27 (56.25%)** | **4** | **8** | **0.3877** |

- 总体不一致对：b=4（基座过、adapter 挂）、c=8（adapter 过、基座挂）。
- 逐题翻转：
  - **adapter 翻盘（c=8）**：q14、q15、q19、q20、q22、q23、q24（7 个 animation）+ q32（webui）
  - **adapter 翻车（b=4）**：q26、q34（webui）、q45、q48（E_spec）
- `usable` 定义：未截断 ∧ 静态断言全过 ∧ 验证器 `usable_for_training`（A 类）；D/E 类：未截断（JSON 可解析）∧ 断言全过。

## 3. 失败原因分布（同一题可多项）

| 原因 | 基座 | adapter |
|---|---:|---:|
| truncated（重算后） | 13 | 15 |
| assertions 未全过 | 24 | 17 |
| aux: code_complete | 13 | 13 |
| frame_determinism / seek_consistency | 5 / 5 | 0 / 1 |
| render_success | 5 | 1 |
| layout_violation | 4 | 1 |
| aux: animation_activity | 4 | 2 |

解读：基座在动画题上大量死于 `frame_determinism` + `seek_consistency`（各 5 题）和 `animation_activity`（4 题）；adapter 把这三项基本清零，这是动画子类 +7 的直接来源。断言通过数也从 24/48 提到 31/48。

## 4. 关键发现与问题

1. **训练是有效的，但只在"确定性动画"这一子能力上显著**（p=0.0156）。这与训练集构成有关：v2 里 A_svg_animation 112 条（含中文字幕模板），adapter 学到了 `renderAt(t)` 确定性写法。
2. **A_svg_illustration 全军覆没是评测预算问题，不是模型不会写**：基座 12/12、adapter 12/12 都在 3000 token 处被截断（基座平均 6,232 字符、adapter 5,971 字符，均为 Inkscape 风格超长 SVG，末元素没写完 → `code_complete` aux 失败）。**6000 token 补跑（§9）后仍 12/12 截断**（base 均 12,032 字符、adapter 均 11,732），该子类在 6000 预算下仍无区分度。
3. **E_spec 回退 2 题是"变啰嗦"副作用**：adapter 的 E_spec 平均 2,437 字符（基座 531），q45/q48 直接超预算截断。训练目标是"精简回执"，但 adapter 在 E_spec 上反而变长——需要看训练集里 E_spec 样本是否太少（32 条）或输出风格被 D_plan 带偏。
4. **A_webui_page 基本持平**（11 vs 10）：基座本来就能写完整 HTML（12/12 未截断、12/12 断言过），差异只在 1~2 题的 `layout_violation` / `seek_consistency` 抖动，p=1.0 不说明退化。
5. **D_plan 6/6 持平**：JSON 结构都完整。

## 5. 评分侧修正（不影响任何一方，两模型同口径）

**问题**：adapter 输出在闭合围栏后会多带一个 `<|end_of_box|>` 特殊 token，`decode(skip_special_tokens=True)` 没去掉；`is_truncated` 的结尾启发式（必须 `</svg>`/`</html>`/闭合围栏收尾）因此把 adapter 的 12 条完整 D/E JSON 全判成截断（原 flag：adapter truncated=25，base=13）。

**修正**：
- `score_eval_bank.py`：新增 `clean_output()` 去掉尾部特殊 token；`is_truncated(text, flag, subtask)` 按子类重算——A 类看是否 `</svg>`/`</html>`/闭合围栏收尾，D/E 类看 JSON 能否解析；原 `eval_bank` 的 flag 保留为 `eval_truncated_flag` 字段备查。
- `eval_bank.py`：同步修 `is_truncated`（清尾部特殊 token + 按 subtask 判 D/E），下次重跑不再误判。
- 修正前后对**两个模型**同一规则；基座数据不受影响，adapter 只影响 D/E 的 12 题（其中 q45/q48 确实真截断，JSON 解析失败，仍为 unusable）。

## 6. G3 判定更新

| 判据 | 更新后状态 |
|---|---|
| G3 48 题题库配对协议可执行 | ✅ **已执行完毕**：题库 48 行、282 断言、泄漏 0；产出 `stats_adapter_vs_base.json`（含总体与 5 个子类 McNemar p） |
| G3 结果解读 | 总体 **+4 题不显著（p=0.388）**；子类：动画显著 +7（p=0.0156）、插画 0 区分度（截断）、webui /D 持平、E 回退 2 |

## 7. 建议的下一步（按性价比排序）

1. **补跑 A_svg_illustration 12 题（预算 6000）**：成本最低、信息量最大——能确认插画子类到底是"两模型都写不完"还是"adapter 更啰嗦"。命令：`MAXNEW=6000 bash run_eval_cloud.sh` 只跑该子类需要改题库过滤或直接用 `question_bank_v1.jsonl` 子集（需加 `--ids` 支持或在题库里切 12 行子文件）。
2. **在报告里如实写**：本轮结果 = "训练在确定性动画上显著有效，总体不显著，E_spec 有回退"，不要写成"全面超越基座"。
3. **不急着重训**：现有 adapter 已经在唯一有区分度的子类上给出显著正向信号；若要救 E_spec 回退，得先补 E_spec 数据（32 条太少），这属于路线 A 的活（需 API）。
4. 云机上 `out_full4096/epoch1` 仍可作后续对比基线；评测 JSON 已拉回本地归档。

## 8. 复现

```bash
# 云端（已跑完）
bash cp7_eval_bundle/run_eval_cloud.sh        # 基座 + adapter 各 48 题，输出 eval_cp7/eval_bank_*.json

# 本地（已跑完）
python scripts/train_d1/score_eval_bank.py --eval data/memore-d1/train/eval_cp7/eval_bank_base.json    --out data/memore-d1/train/eval_cp7/ann_base.json
python scripts/train_d1/score_eval_bank.py --eval data/memore-d1/train/eval_cp7/eval_bank_adapter.json --out data/memore-d1/train/eval_cp7/ann_adapter.json
python scripts/train_d1/eval_stats.py --a data/memore-d1/train/eval_cp7/ann_base.json --b data/memore-d1/train/eval_cp7/ann_adapter.json --out data/memore-d1/train/eval_cp7/stats_adapter_vs_base.json
```

---

## 9. 补充实验：A_svg_illustration × 6000 token（两模型各 12 题）

**设定**：与主评测同一题库切片（q01–q12，`cp7_illus12.jsonl`）、同 greedy、同 thinking 关闭；仅 `max_new_tokens` 3000 → 6000。2027-01-01 20:18–21:33 云端 4090D 跑完（1h13m，≈¥1.5）。

| 指标 | 基座 @6000 | adapter @6000 |
|---|---:|---:|
| usable | 0/12 | 0/12 |
| 截断（未以 `</svg>` 收尾） | 12/12 | 12/12 |
| 输出字符均值（range） | 12,032（7.1k–18.3k） | 11,732（6.4k–16.7k） |
| 断言全过 | 0/12 | 0/12 |
| 唯一/主要断言失败 | 仅缺 `</svg>`（12/12）；其余断言全过 | 缺 `</svg>` 12/12；另缺 `<title>` 12/12、主题关键词 4/12 |
| Gate 失败（verifier） | layout_violation 3、render_success 2；aux code_complete 12 | render_success 1；aux code_complete 12 |

**结论**：
1. 6000 token 仍不够写完（两模型均 12/12 截断），按冻结口径 usable 仍为 0/12，McNemar p=1.0（`stats_illus6000_adapter_vs_base.json`）。要写完整大约需要 10–12k token；再翻倍预算需要 ~2.5h+，性价比太低，**不再追加**。
2. 静态断言层面有个值得记的信号：**基座在 6000 时只差 `</svg>` 这一条**（其余含 `<title>`、主题关键词全部命中）；**adapter 少了 `<title>`（12/12）和 4 个主题关键词**。也就是 adapter 把插画写得更短（11,732 vs 12,032），但丢了结构要素——与 E_spec 变长形成对照，说明当前 adapter 对"结构要素完整性"的把控不稳定。
3. 该子类在本 bench 口径下**无区分度**，报告结论里不要用它做任何优劣判断。
