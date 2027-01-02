# CP1 验收口径冻结 + 三条落空约束偏离变更单（v1.0-frozen）

> 文档编号：P3-D1-CP1-FREEZE-001
> 版本：v1.0-frozen（字面冻结版，待总监签收后生效）
> 日期：2027-01-01
> 上位文档：`M3_D1_详细企划书.md` §2.1、§3.1、§4.1、CP1 决议记录
> 输入依据：`reports/cp1_acceptance_criteria_v1.md`（v1.0-draft）、`reports/cp5_context_probe_v1.md`、`reports/cp5_data_fill_report_v1.md`、`data/memore-d1/train/mini_sft_v2_all.jsonl`（2026-12-31 21:56 落盘，逐条统计）、`reports/cp4_mini_sft_report_v1.md`
> 变更纪律：冻结后任何指标定义、阈值、判定语义、评测题库或数据配比口径的变更，一律走变更单，并按 CP1 原文档 §4 承担「历史评估数据重解释」义务。

---

## 0. 冻结声明

1. 本文件取代 `reports/cp1_acceptance_criteria_v1.md`（v1.0-draft）成为 Memore-D1 当前执行口径；原草案保留为历史底稿，不再作为考核依据。
2. 冻结范围：8 项验收指标的 Gate/Score 归类、阈值、适用矩阵、N/A 规则、强制前置门、评测协议、数据配比验收口径、Go/No-Go 判据。
3. 三条落空约束（非 MoE、8GB 下 ≥32K 不可达、8GB 仅 8K 可部署）不再以「口头例外」存在，转入本文件 §2 的正式偏离变更单，审批前均为待批准状态。
4. 本文件不修改任何脚本；实际代码行为以仓库当前实现为准，文档与脚本不一致时按本文件发起变更单，不默认以脚本为准。

---

## 1. CP1 验收口径（冻结版）

### 1.1 任务类别与指标适用对象

| 代号 | 范围 | 产物形态 |
|---|---|---|
| S | `A_svg_illustration`、`A_svg_chart` | 静态 SVG / HTML |
| M | `A_svg_animation` | 带确定性时间轴的 SVG/HTML 动画 |
| W | `A_webui_page` | HTML/CSS/JS 页面 |
| D | `D_plan` | 分镜/空间/时序规划 JSON |
| E | `E_spec` | 自然语言需求 → 结构化规格 JSON |
| B | `B_*`、`mm_spatial`、`mm_dynamics`、`mm_aesthetic` | 看图/看帧感知与评分 |
| C | `C_fix` | 旧代码 + 批评 → 修正代码 |
| F | `F_code_impl`、`F_code_debug`、`F_code_explain` | 纯 JS 函数实现/调试/解释 |
| G | `G_brief_done`、`G_brief_followup` | 精简回执 |

8 项主指标只对 S/M/W 定义；D/E/F/G 采用各自的结构化验收（§1.5.3），B 采用校准与一致率验收（§1.5.3）。

### 1.2 八项指标：Gate/Score 归类与阈值终裁

**终裁结果：4 Gate + 4 Score；Gate 一票否决，Score 按加权计入评估，不作为入训二值闸。**

| # | 指标 | 归类 | S | M | W | 终裁阈值 | 判定要点 |
|---|---|---|:-:|:-:|:-:|---|---|
| 1 | Render-Success | Gate | ✓ | ✓ | ✓ | S/W ≥99%，M ≥98% | 无 headless 运行时报错、无资源失败、请求成功、非空白帧；超时 fail |
| 2 | Frame-Determinism | Gate | ✓* | ✓ | ✓* | 任意采样点 diff=0（100%） | M 取 t=0/25/50/75/100% 五点各两次；S/W 退化为「重开浏览器单次渲染 diff=0」 |
| 3 | Seek-Consistency | Gate | — | ✓ | — | ≥95% 采样对通过 | 每对 diff≤0.1%；未提供 `renderAt(t)`/不可 seek 直接 fail；S/W N/A |
| 4 | Smoothness | Score | — | ✓ | — | ≥80（CP4/CP5），CP6 ≥85 | pHash 相邻帧变化率；停滞段/跳变段按口径 §2.4 检测；M 专属 |
| 5 | Visual-Similarity | Score | ✓ | ✓ | ✓ | CLIP≥0.75 且 SSIM≥0.60，加权综合≥70 | CLIP:SSIM=0.6:0.4；任一通道低于下限即综合不合格 |
| 6 | OCR-Accuracy | Score | ✓ | ✓ | ✓ | 总≥98%，标题/代码类文字子项=100% | 从源规格提取 ground truth，PaddleOCR 字符级编辑距离；标题/代码错字一票扣分 |
| 7 | Layout-Violation | Gate | ✓ | ✓ | ✓ | 违例率=0（无容差） | 文本重叠、越界；含隐藏横向溢出通道（`scrollWidth>clientWidth`）；裁剪只认最近裁剪祖先，`html/body` 不计；W 允许纵向滚动，仅横向越界判违例 |
| 8 | Narrative-Score | Score | ✓ | ✓ | ✓ | ≥75/100 | 老师 LLM judge（rubric 冻结）；人工抽检≥5%，Spearman ρ≥0.7，不达标降级为纯人工 |

**N/A 与分母规则（终裁）：**

- 指标 1 失败 → 2~8 记 N/A、不进分母；失败率单独上报，不被平均分掩盖。
- S/W 的 3/4 记 N/A；S/W 的 2 按单次渲染确定性执行，无容差。
- 参考图自身含违例时，该样本指标 7 记 N/A 并回写「参考图质量问题清单」；参考图入库前须反向自检 Gate 1/2/7。
- 所有样本必须记录：subtask、source、license、channel、raw_output、truncated、gates、scores。

### 1.3 强制前置门（Gate-0，不新增第 9/10 项）

| 前置门 | 判定 | 终裁 |
|---|---|---|
| Gate-0a `code_complete` | 围栏闭合；SVG 以 `</svg>` 结尾；完整 HTML 以 `</html>` 结尾；HTML 片段标签闭合（不得被外层包装器补完整）；代码块前无中文段落；代码≥40 字符 | **任一命中即 fail**；不得以「渲染通过」抵销 |
| Gate-0b `animation_activity` | 仅当源码声明动画时生效：相邻采样帧有变化的对数 ≥ceil(0.8×(n-1))；声明动画但无时间轴亦 fail | 静态页 N/A；仅正文文案提到 `renderAt` 不构成声明 |

依据：CP4 严格复验 6 题中 4 条挂在 `code_complete`；旧 4 Gate 无法拦截「能渲染但代码写了一半」的样本；`animation_activity` 拦截「画面不动但像素确定性最好」的死动画。Gate-0 与 Gate 1/2/3/7 同为入训硬闸；Score 4/5/6/8 用于评估与分层，不作为入训二值闸。

### 1.4 评测协议（冻结）

#### 1.4.1 题库

- 冻结题库：**48 题**，分层如下：
  - `A_svg_illustration` 12 题
  - `A_svg_animation` 12 题
  - `A_webui_page` 12 题
  - `D_plan` 6 题
  - `E_spec` 6 题
- 题目文本、参考答案、评分 rubric 随本文件一起冻结；冻结后不得按模型表现抽题或换题。
- **主题防泄漏**：任一题目的主题关键词/3-gram 不得命中训练集同 subtask 条目的主题词；命中即替换并记录；评测题与训练集按稳定哈希隔离。
- CP6 前须扩至 **≥120 题**，48 题作为 CP1 最低集。

#### 1.4.2 生成与判定

- 同一模型同一题：greedy 解码，seed 固定；A 类 `max_new_tokens≥3000`，记录 `truncated`。
- **截断一律判失败**：`truncated=true` 或 Gate-0a fail，即使画面可渲染也判 fail。
- A 类按 §1.2 八指标 + Gate-0 判定；D/E 按 §1.5.3 结构化判定。
- 基座 vs 训后必须使用**同一题库、同一解码参数、同一验证器版本**。

#### 1.4.3 显著性

- 主判据：**配对 McNemar 精确检验**（同一 48 题、二元 usable 结果，双尾 p<0.05）。
- 必须同时报告：2×2 配对表、不一致对数量、效应量（风险差/OR）、95% CI；按 A/D/E 分层报告通过率。
- 配对不一致对 <10 时，只报效应量与 CI，不宣称统计显著；48 题为主集，不得用「6 题 5/6」作为能力结论。

#### 1.4.4 增补类验收（B/C/F/G）

| 类 | 冻结验收 |
|---|---|
| B 自评/感知 | `gate_agreement` ≥0.80；ECE ≤0.10；B 感知另抽 ≥100 条双人标注，Spearman ρ≥0.7；`layout_violation` 单列误判率 |
| C 修正 | 修正后 4 Gate + Gate-0 通过率净改善 ≥80%；不通过样本不得入库 |
| F 代码 | `F_code_impl`/`debug` 用 Node + spec bank 断言实跑；`F_code_explain` JSON 字段校验；`code_bank_v1` 60 题 pass@1（基座 vs 训后） |
| G 回执 | 长度 100% 合规：`G_done≤25` 字、`G_followup≤40` 字；不得含代码/长清单/换行；字数超限即 fail |

### 1.5 数据配比验收口径（冻结）

#### 1.5.1 核心配比（M3 上位硬约束，不变）

分母 = **A+B+C+D+E 的核心训练行数**（F/G 不稀释该分母）：

| 类 | 占比要求 | 下限规模 |
|---|---|---|
| A 生成 | ≤40% | 3,000 条 |
| B 感知 | ≥18% | 1,500 条 |
| C 修正 | ≥18% | 1,500 条 |
| D 规划 | ≥12% | 1,000 条 |
| E 理解 | ≥8% | 700 条 |
| **合计** | — | **7,700 条** |

- **认知类（原口径，严格）**：B+C+D+E ≥ 总数据的 **50%**。
- 计算「认知类占比」时不得把 F/G 或开源 A 类并入分母/分子；F/G 单独报告，不用于掩盖 B/C/D/E 缺口。

#### 1.5.2 CP5 增补类（F/G，不替代核心五类）

- F 代码：`F_code_impl` + `F_code_debug` + `F_code_explain` 目标合计 ≥600 条；F-1/F-2 必须 node 断言通过，F-3 必须有非占位 JSON。
- G 回执：`G_brief_done` + `G_brief_followup` 目标合计 ≥240 条；100% 满足字数契约（25/40）。
- F/G 为 CP5 能力补齐项，**不进入核心五类配比的分母**，不豁免 B/C/D/E 下限；未达 CP5 目标时，对外不得宣称已具备「代码能力/精简发言」能力。

#### 1.5.3 数据质量硬闸

- 入训行必须 Gate 1/2/3/7 + Gate-0a/0b 通过（B/C/F/G 按各自验收通过）；Score 指标不入二值闸。
- 每条必须有 `subtask`、`meta.source`/`meta.model`/`meta.channel`；缺来源标记的行不得进入正式训练集。
- 同一 id 或同一 (user, assistant) 文本只能保留一条；截断、围栏不闭合、包装绕过样本不得入库。
- 多模态 B 行（原图路径）必须随文件可解析，路径缺失即剔除；多模态行计入 B 类分母。

### 1.6 Go / No-Go 判据（冻结）

**正式首训 Go 必须同时满足以下条件；任一不满足即 No-Go：**

| # | 判据 | 当前状态（2027-01-01） |
|---|---|---|
| G1 | 本文件 v1.0-frozen 经总监签收 | 待签收 |
| G2 | 核心五类达到 §1.5.1 下限与占比，且严格认知类≥50% | 不满足（见 §1.7） |
| G3 | 48 题冻结题库落盘，主题防泄漏检查通过，配对 McNemar 协议可执行 | 题库已落盘：`scripts/train_d1/question_bank_v1.jsonl`（48 行，A12/A12/W12/D6/E6，96 个主题词对 2483 条训练集泄漏碰撞 0）；`eval_bank.py` 生成＋截断标记、`eval_stats.py` 配对 McNemar --self-test 通过；**2027-01-01 已云端跑分完成**：基座 23/48 (47.92%) → adapter(out_full4096/epoch1) 27/48 (56.25%)，总体 McNemar p=0.388 不显著；子类 A_svg_animation 0→7 p=0.0156 显著、A_svg_illustration 0→0（两模型 12/12 撞 3000 token 上限，无区分度）、A_webui_page 11→10、D_plan 6→6、E_spec 6→4（adapter 输出变长致 2 题截断）；补充实验 A_svg_illustration 12 题 @6000 token 仍 0/12 vs 0/12（两模型 12/12 截断），该子类无区分度；详见 `reports/cp7_eval_bank_result_v1.md` |
| G4 | 验证器 Gate-0 / 8 指标修复完成，相关单测通过；`code_complete` 不再被包装器绕过 | 代码层已修，需回归签收（见 §3） |
| G5 | 三条偏离变更单（D-CP1-001/002/003）批准，部署口径明确（8GB/8K、24G/≥120K） | 待批准 |
| G6 | 多模态训练链（`pixel_values`/`image_grid_thw`/`mm_token_type_ids`）至少一次单批 smoke 0 NaN；4096/8192 长度策略书面确认 | 满足：多模态单批 smoke loss=1.8427、grad_norm=5.4664、0 NaN、峰值 10.98G（`reports/data/smoke_mm.log`，已写入 `reports/cp5_context_probe_v1.md`）；4096 全量 1 epoch 完成（峰值 22.01G、0 NaN），8192 仍 OOM 以 4096 为上限 |
| G7 | 训练/API 总支出在 ¥30~100 预算内 | 当前估计在预算内，需财务行核对 |

**当前判定：No-Go。** G2 数据配比/规模不满足是硬阻塞；G1/G5 待审批；G3 题库已落盘、G6 已满足，仅余云端跑分与签收。

### 1.7 冻结口径下的 v2 数据账（`mini_sft_v2_all.jsonl`，2,483 条）

**总账：2,483 条 = v1 文本 1,999 + CP5 文本 276 + CP5 多模态 208。**

| 类 | 条数 | 占总 2,483 | 占核心 A-E（2,334） | M3 下限 | 缺口（下限-现状） |
|---|---:|---:|---:|---:|---:|
| A 生成 | 1,946 | 78.37% | 83.38%（>40% 上限） | 3,000 | 1,054 |
| B 感知 | 300 | 12.08% | 12.85% | 1,500 | 1,200 |
| C 修正 | 35 | 1.41% | 1.50% | 1,500 | 1,465 |
| D 规划 | 21 | 0.85% | 0.90% | 1,000 | 979 |
| E 理解 | 32 | 1.29% | 1.37% | 700 | 668 |
| F 代码 | 112 | 4.51% | — | CP5 目标 600 | 488 |
| G 回执 | 37 | 1.49% | — | CP5 目标 240 | 203 |

- **严格认知类（B+C+D+E）= 388 条，占总 15.63%（占核心 A-E 16.62%），距 ≥50% 差 34.37 个百分点（按总盘）/33.38 个百分点（按核心盘）。**
- 即使把 F/G 一并算作「非 A 能力类」，非 A 合计 537 条，占 21.63%，仍远低于 50%。
- 核心 A-E 合计 2,334 条，距 7,700 条下限缺 **5,366 条**；总盘 2,483 条距 7,700 条缺 5,217 条（差额 149 来自 F/G 未计入核心下限）。
- 结论：**A 类超标（78.37% vs ≤40%），B/C/D/E 全部低于下限与占比，认知类仅 15.63%。冻结口径下 v2 数据不达标。**

**逐 subtask 明细（同文件逐条统计）：**

| subtask | 条数 | 归属 |
|---|---:|---|
| A_webui_page | 477 | A |
| A_illustration | 400 | A |
| A_animation | 400 | A |
| A_svg_chart | 390 | A |
| A_svg_illustration | 167 | A |
| A_svg_animation | 112 | A |
| B_self_eval | 92 | B |
| mm_aesthetic | 80 | B |
| mm_spatial | 80 | B |
| F_code_impl | 66 | F |
| mm_dynamics | 48 | B |
| C_fix | 35 | C |
| E_spec | 32 | E |
| G_brief_followup | 29 | G |
| F_code_debug | 26 | F |
| D_plan | 21 | D |
| F_code_explain | 20 | F |
| G_brief_done | 8 | G |

**数据账附注（需修正的账实不符）：**

1. `reports/cp5_data_fill_report_v1.md` 写「v1 老数据 1916 + CP5 新增文本 359 = 2275」，与实际落盘不符：实际为 **v1 1,999 + CP5 文本 276 = 2,275**（CP5 文本 = B92 + C35 + F112 + G37 = 276；报告 359/1916 为统计口径错误）。本文件以 JSONL 逐条统计为准。
2. 208 条多模态行在 `mini_sft_v2_all.jsonl` 中 `meta.source` 为空（但有 `meta.channel="kourichat-relay"`、`meta.model="deepseek-v4-pro"`），来源标记不完整，正式训练前需补齐。
3. v1 的 1,999 条沿用旧数据；历史 `bulk_ok` 曾发现 29 条 id 重复且内容不同的蒸馏样本，v2 已丢失 id 字段，需按任务文本重新去重，不能视为已清洗。**→ 2027-01-02 已审计（`reports/cp6_duplicate_audit_v1.md`）：`bulk_ok_qwen4-35b-a3b` 29 个重复 id（58 行）在冻结集存活 28 组 / 56 行（均同题不同输出）；自蒸馏 359 行仅 161 道不同题（同题多产 198 行）；全文无完全相同文本的重复行。清洗方案待拍板。**
4. 全部 CP5 行带 `channel="kourichat-relay"`（共 484 条），可按合规预案整批剔除，但也意味着这批数据的渠道合规仍为灰色（上游 DeepSeek 允许，渠道待核）。

> **回填进展（2027-01-02）**：第 2 条已关闭、v1 的 1,999 行同类欠账一并补齐——`mini_sft_v2_tagged.jsonl` / `mini_sft_v2_all_tagged.jsonl` 共 2,483 行 `meta.source`/`meta.model`/`meta.channel` 全非空且逐行可溯源，内容/顺序/配比不变（台账逐项一致），详见 `reports/cp6_meta_backfill_v1.md`；补丁 `data/memore-d1/train/meta_backfill_patch.jsonl` 已入库。第 3 条（29 条 id 级重复）与第 4 条（kourichat 渠道合规）仍开放。

---

## 2. 三条落空约束的偏离变更单

> 以下三单均为正式 deviation record，**审批状态：待批准**。批准前不得对外宣称已满足对应原约束。

### D-CP1-001｜学生基座非 MoE

| 项 | 内容 |
|---|---|
| 原约束 | 学生模型必须为 MoE 架构（M3 §0 四硬约束①；CP1 决议 D1 首选 ZAYA1-VL-8B，POC 失败则降级 dense 并记录偏离） |
| 实际 | 锁定 **GLM-4.6V-Flash**：9B Dense、原生多模态、128K、MIT；4-bit NF4 权重 6.71G；QLoRA 可训参数 34,785,280（0.34%）。ZAYA1-VL-8B POC 中文不连贯、空间判断有幻觉；唯一近约束 MoE Kimi-VL-A3B 4-bit 11.17G>8GB，且 transformers 锁 4.51.3、速度约为 1/3、QLoRA 需手改 |
| 证据文件 | `reports/cp2_poc_results_round2_v1.md` §一/§三；`reports/cp2_poc_results_zaya1_v1.md`；`reports/cp1_base_selection_v1.md` §候选对比；`reports/cp4_mini_sft_report_v1.md` §二 |
| 影响评估 | 失去 MoE 稀疏激活的推理成本优势，9B Dense 全参激活，长上下文/部署显存压力更高；与「全栈 Qwen4 / MoE」叙事不一致。正面：PEFT 生态成熟、训练稳定（4096 冒烟 0 NaN）；多模态输入已实测可吃多帧（35.4 tok/s）。 |
| 补偿措施 | ① 将 GLM-4.6V-Flash 定位为**过渡基座 v1**，不宣称 MoE；② Qwen4 小 MoE 发布后按 CP2 清单重新评估迁移，迁移前重跑同一 48 题基准；③ 模型卡/对外文案强制披露非 MoE 偏离；④ 保留 Qwen3-VL-8B 作对照备份，不并入主训练。 |
| 审批状态 | **待批准**（申请批准：GLM-4.6V-Flash dense 作为 v1 基座，MoE 迁移列为 CP6 后评估项） |

### D-CP1-002｜≥32K 上下文在 8GB 档不可行

| 项 | 内容 |
|---|---|
| 原约束 | 上下文 ≥32K（目标 128K），且需在 8GB 显存可部署（M3 §0 四硬约束③④ / CP6 验收清单） |
| 实际（实测） | 24G RTX 4090D：4-bit NF4 + 分块 prefill，**121,029 tokens（约 120K）召回 3/3，峰值 15.74G，91–92s**；一次性 prefill 在 96K/120K OOM。8GB 硬限帧（`set_per_process_memory_fraction`）：**fp16 KV 只有 8K 通过（峰值 7.31G、召回 3/3），16K 与 32K 均 OOM**。KV 实测 40.0 KB/token（32K=1.28G、128K=5.12G）；4-bit 权重基线 6.71G；8G 卡剩余约 1.3G 需同时容纳 KV+注意力工作区+分块 logits，32K 差 ≥0.9G。报告实测为 121,029 tokens，未测 125K；本文件按实测 120K/121,029 记录，不采用未测数字。 |
| 证据文件 | `reports/cp5_context_probe_v1.md` §二/§三；`reports/data/cp5_cloud_tests.json`、`reports/data/cp5_cloud_tests2.json`、`reports/data/cp5_cloud_tests_chunk512.json`；`reports/data/context_probe_4bit_nothink.json` |
| 影响评估 | 32K 在 24G 档可达标；8GB 档实测不达标。若按原口径要求「8GB+32K」，验收无法通过；长 WebUI/长分镜产物在 8GB 本地无法完整承载，产品承诺与部署档位需重写。 |
| 补偿措施 | ① 部署口径改为双档：**8GB=8K 承诺（实测 7.31G）**、**24G≥120K 实测承诺（121,029 tokens，15.74G）**；② 代码侧固化分块 prefill（chunk 4096/512 实测路径）+ `logits_to_keep`；③ 后续量化验证计划：KV int8（−0.64G）+ 权重 3-bit/双量化收紧（目标 ≤5.2G），须重跑 8GB 限帧 16K/32K 与召回 3/3，未通过前不得写入产品承诺；④ 长文本任务采用分段生成+分段渲染，不依赖单次 32K 输入。 |
| 审批状态 | **待批准**（申请批准双档部署口径，并批准「8GB/32K 量化验证」为后续工程项） |

### D-CP1-003｜8GB 完整部署仅到 8K

| 项 | 内容 |
|---|---|
| 原约束 | 8GB 显存完整部署：权重+推理全部驻留本地 8GB 卡（M3 §0 硬约束④ / CP6 验收清单） |
| 实际 | 8GB 硬限帧实测：4-bit 权重 6.71G；**8K 通过，峰值 7.31G，无 OOM，召回 3/3**；16K/32K 均 OOM（申请 120–214MiB 失败亦复现）。32K 需 KV int8 + 权重再压**两项同时上**，尚未实现与验证。8GB 可部署的准确表述是「完整权重的 8K 上下文推理」，不是「8GB 全上下文」。 |
| 证据文件 | `reports/cp5_context_probe_v1.md` §三「8GB 硬限帧实测」；`reports/data/cp5_cloud_tests_chunk512.json`；`reports/cp4_mini_sft_report_v1.md` §二（训练 VRAM 19.73G 不代表 8GB 部署） |
| 影响评估 | 8GB 卡可承担短上下文本地演示与推理，但无法承担 32K 长上下文；产品若对外承诺「8GB 全功能」需限定 8K。若不在文档中固定档位，验收将出现「按 24G 测、按 8G 卖」的口径漂移。 |
| 补偿措施 | ① 在验收清单与部署包中写明：**8GB 档 = 8K 上下文（7.31G 实测）**；② 8GB 部署回归测试纳入发布门（权重加载/峰值/速度/召回）；③ 24G 档作为 ≥120K 长上下文验收档；④ 量化路线（KV int8 + 3-bit/双量化）作为 CP6 前可选优化，验证不过则维持双档承诺；⑤ 模型卡标注硬件档与上下文档。 |
| 审批状态 | **待批准**（申请批准 8GB/8K 与 24G/≥120K 双档口径） |

**变更单汇总：**

| 编号 | 约束 | 实际 | 审批状态 |
|---|---|---|---|
| D-CP1-001 | MoE | 9B Dense（GLM-4.6V-Flash） | 待批准 |
| D-CP1-002 | ≥32K（8GB 档） | 24G 121,029 tokens 3/3；8GB 仅 8K | 待批准 |
| D-CP1-003 | 8GB 完整部署 | 8K 实测 7.31G；32K 未验证 | 待批准 |

---

## 3. 结论：今天关闭什么、仍开放什么

### 3.1 今日可关闭（文档层，待签收后生效）

1. **CP1 口径未冻结**：本文件 v1.0-frozen 给出 4 Gate + 4 Score 终裁阈值、Gate-0、48 题评测协议、数据配比与 Go/No-Go 判据 → 提交总监签收后关闭。
2. **三条落空约束无变更单**：D-CP1-001/002/003 已逐条写原约束、实际实测、证据、影响、补偿与审批状态 → 提交审批后关闭。批准前仍计「开放」。
3. **验证器包装绕过**：`scripts/verify/metrics.py` 已加入原始片段标签闭合检查（`_html_fragment_balanced`，见 1.3）；CP5 数据报告记录 29 个单测通过。原「HTML 片段绕过 `code_complete`」缺口在代码层已修，待回归签收关闭。
4. **48 题评测题库**：`scripts/train_d1/question_bank_v1.jsonl`（48 题，分布 A_svg_illustration 12 / A_svg_animation 12 / A_webui_page 12 / D_plan 6 / E_spec 6，282 条断言；96 个主题词对 v2 全量 2483 条训练集碰撞 0）＋ `eval_bank.py`（生成并记录 truncated）＋ `eval_stats.py`（Wilson CI + 配对 McNemar，--self-test 通过），详情 `reports/cp5_eval_bank_v1.md`。
5. **WebUI 任务模板 v2**：`a_webui_page` 补 9 条规格（导航≤64px、图标逐卡不同且显式 stroke/fill、dl 栅格、5 卡同排、section h2+间距≥32px、主次按钮可点击、tag inline-block、代码块截断、Hero SVG≤200×150）并附 9 条交付前数值自检；`scripts/distill/test_task_templates_webui.py` 全过（`reports/cp5_webui_template_v2.md`）。

### 3.2 仍开放（No-Go 依据）

1. **数据配比与规模不达标**：核心 A-E 只有 2,334 条（7,700 下限缺 5,366）；A 83.38%（核心盘，超 40% 上限）、B 12.85%、C 1.50%、D 0.90%、E 1.37%；严格认知类 15.63%（<50%）；F 112/600、G 37/240。
2. **48 题题库已落盘、待跑分**：`scripts/train_d1/question_bank_v1.jsonl`（48 题，泄漏 0）、`scripts/train_d1/eval_bank.py`、`scripts/train_d1/eval_stats.py` 已就绪（见 `reports/cp5_eval_bank_v1.md`）；本机无 GPU，基座/epoch2 的 48 题生成与配对 McNemar 尚未执行。
3. **8GB/32K 量化验证未做**：KV int8 + 权重 3-bit/双量化仅为估算（6.7–7.0G），未实测；8GB 档仍只能承诺 8K。
4. **CP4 严格口径结果仅 2/6**：`reports/cp4_mini_sft_report_v1.md` 最新复验为基座 0/6、epoch2 2/6 usable（4 条挂 `code_complete`）；6 题无统计意义，不能作为能力结论。
5. **数据账实问题**：CP5 报告训练集构成笔误（1916/359）已修正为 v1 1999 + CP5 276（`reports/cp5_data_fill_report_v1.md`、日报同步）；208 条多模态缺顶层 `source` 字段；v1 29 条历史重复 id 未清洗；CP5 484 条带 `channel=kourichat-relay`（合规可剔除但需先确认渠道）。
6. **验证器回归签收**：`code_complete` 已修，但需把「HTML 片段/围栏/包装」用例纳入 29+ 单测并由评审 B 复跑；未签收前不得作为已关闭。

### 3.3 一句话结论

**CP1 口径与三条偏离单已补齐为正式文档；48 题题库与统计脚本已落盘、多模态 smoke 已完成；但数据配比/规模（G2）与审批（G1/G5）仍未闭环，且 48 题尚未在 GPU 上跑分——正式全量首训维持 No-Go。**
