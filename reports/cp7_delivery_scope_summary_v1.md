# 交付口径小结 v1（对外汇报统一口径）

**日期**：2027-01-02
**用途**：对外汇报/周报的统一说法。超出本页「能宣称」列表的表述，须另行取证与审批。
**状态**：有条件交付 —— 三件套已就绪（评测口径、实训 adapter、实测报告）；G2 数据配比 No-Go 已知并记录在案；G1/G5 待总监签收。

---

## 1. 一句话结论

Memore-D1（绘思）已完成首轮 QLoRA 实训与 48 题配对实测：基座 23/48 → adapter 27/48（总体不显著），**确定性 SVG 动画 0/12 → 7/12 显著提升**；数据规模与认知类配比未达 M3 下限（已按偏离/No-Go 记录，未藏）；8GB 档实测 8K 上下文可用，32K 与 MoE 两条硬约束以偏离单待批。

## 2. 能宣称什么（均有实测/文件支撑）

| # | 结论 | 证据 |
|---|---|---|
| 1 | 在 GLM-4.6V-Flash（9B Dense）上跑通 QLoRA：4096 长度 1 epoch，0 NaN，QLoRA 可训参数 34,785,280（0.34%） | `reports/cp4_mini_sft_report_v1.md` |
| 2 | 48 题配对评测（同题库、同解码、同验证器）：基座 23/48（47.92%）→ adapter 27/48（56.25%） | `reports/cp7_eval_bank_result_v1.md` |
| 3 | 子类 **A_svg_animation 0/12 → 7/12，McNemar p=0.0156 显著**（determinism / seek / 动画活性失败清零） | 同上 |
| 4 | 8GB 硬限帧实测：4-bit NF4 权重 6.71G + 8K 上下文通过（峰值 7.31G，召回 3/3）；24G RTX 4090D 下 121,029 tokens 召回 3/3（15.74G） | `reports/cp5_context_probe_v1.md` |
| 5 | 冻结数据台账 2,483 条（核心 A–E 2,334）；来源标记 2,483/2,483 齐全（`source`/`model`/`channel`） | `reports/cp6_meta_backfill_v1.md`、`scripts/train_d1/mix_ledger.py` |
| 6 | 成本：数据侧 API 消费 ¥0（2027-01-01 渠道欠费/401 中断后停止）；云 GPU 两轮评测 2h41m ≈ ¥3.4；总支出在 ¥30–100 预算内 | `reports/cp6_data_roadmap_v1.md`、`reports/cp7_eval_bank_result_v1.md` |

## 3. 不能宣称什么（不宣称清单）

| # | 禁止表述 | 原因 |
|---|---|---|
| 1 | 「训后总体能力显著提升」 | 27/48 vs 23/48，McNemar p=0.388，不显著（b=4 / c=8） |
| 2 | 「会画插画 / 插画能力提升」 | A_svg_illustration 0/12 → 0/12；补跑 @6000 token 仍 0/12 vs 0/12，两模型均 12/12 截断，无区分度 |
| 3 | 「WebUI / 规划 / 规格理解提升」 | A_webui_page 11→10（p=1.0）、D_plan 6→6、E_spec 6→4（回退，adapter 输出变长致 2 题截断） |
| 4 | 「数据达标 / 配比合规」 | 核心 2,334 / 7,700（缺 5,366）；A 83.38% vs ≤40% 上限；B 12.85%、C 1.50%、D 0.90%、E 1.37%；严格认知类 15.63% vs ≥50%；F 112/600、G 37/240 → **G2 No-Go** |
| 5 | 「MoE 架构」 | 实际为 9B Dense；偏离单 D-CP1-001 **待批** |
| 6 | 「8GB 可跑 32K」 | 8GB 硬限帧 16K/32K 均 OOM，实测只到 8K；偏离单 D-CP1-002/003 **待批**，批准后口径为「8GB=8K、24G≥120K」双档 |
| 7 | 「CP6 验收通过」 | 9 条验收清单目前仅「预算 ≤ 额度」满足；8GB 部署回归、三类端到端 demo、感知校准、认知占比、签收均未达 |
| 8 | 「数据渠道完全合规」 | CP5 484 条带 `channel=kourichat-relay`（上游 DeepSeek 允许、中转渠道待核），可整批剔除但未剔除 |

## 4. 关键数字一页

| 项 | 数值 |
|---|---|
| 基座 / adapter | GLM-4.6V-Flash 9B Dense / QLoRA 1 epoch（`out_full4096/epoch1`） |
| 48 题主评测（3000 token，greedy） | 23/48 → 27/48；Wilson95 [34.5%, 61.7%] → [42.3%, 69.3%]；p=0.388 |
| 子类 | 动画 0→7（p=0.0156）· 插画 0→0 · WebUI 11→10 · D_plan 6→6 · E_spec 6→4 |
| 插画补跑 @6000 token | 0/12 vs 0/12，两模型 12/12 截断 |
| 数据台账（冻结 v2） | 2,483 条；核心 A–E 2,334；认知 B+C+D+E 388（15.63%）；来源：开源 1,640 / 自蒸馏 359 / CP5 484 |
| 8GB / 24G 实测 | 8K（7.31G，3/3）/ 121,029 tokens（15.74G，3/3） |
| 云端与 API 花费 | 云 GPU ≈ ¥3.4；API ¥0；预算 ¥30–100 |

## 5. 审批与缺口

- **待总监签收（G1/G5）**：`reports/cp1_freeze_and_deviation_v1.md` §1.6 口径冻结 + D-CP1-001（MoE→Dense）/ 002（≥32K@8GB）/ 003（8GB=8K 双档）；或明确「接受 G2 No-Go，按路线 C 交付」。
- **待回归签收（G4）**：验证器 Gate-0/8 指标修复（31 passed）需评审复跑。
- **数据缺口（G2，已记录）**：路线 A「精简合规」需补 B/C/D/E 约 1,801 条核心（估算 ≈¥24、1 天，依赖 API 充值）；当前 API 双渠道不可用，维持冻结。
- **CP6 门槛项（未启动）**：8GB 部署回归、三类端到端 demo、感知校准、认知占比。

## 6. 引用文件

- 口径与偏离单：`reports/cp1_freeze_and_deviation_v1.md`
- 48 题实测：`reports/cp7_eval_bank_result_v1.md`
- 数据路线：`reports/cp6_data_roadmap_v1.md`
- 来源标记回填：`reports/cp6_meta_backfill_v1.md`
- 昨日复盘：`reports/daily_retro_2027-01-01.md`
