# CP5 黄金集 v8 数据源核查报告（评审A，#REAL-161 裁定② / #COD-007 ①）

> 任务来源：阶段对话表 #REAL-161（PD 终裁：PB「v8 黄金集源仍以 PIPPA 为主」与 PC「禁用 PIPPA、源 ED」事实矛盾，令 RA/RB 独立核查）
> 核查对象：`F:\memora_data\processed\role\empathy_gold_mix_v8.json`（600 条）
> 核查日期：2026-08-23
> 核查人：评审A（RA）
> 核查脚本：`scripts/_ra_source_audit_v8.py`（原始输出 `reports/_ra_gold_v8_source_audit_raw.txt`；独立实现，不复用 PC `_pc_source_check.py`，seed=2026082301）

## 一、核查结论

**v8 黄金集数据源以 ED（EmpatheticDialogues）为主，PB「PIPPA 为主」断言不成立 ✅；但 `source` 字段标注口径不达标（全部自标 `empathy_gold_mix_v8`，未按 ED/PIPPA/其他/未知 标注）——PC 须按 #REAL-161 出书面说明。**

| 核查项 | 结果 | 判定 |
|--------|------|------|
| source 字段分布（ED/PIPPA/其他/未知） | 600/600 = `empathy_gold_mix_v8`（PD 口径归类：其他 100%） | ❌ 口径不达标 |
| 抽样 50 条 prompt 精确重叠 | ED 50/50（100%）｜PIPPA 0/50（0%） | ✅ ED |
| 抽样 50 条 response 精确重叠 | ED 50/50（100%）｜PIPPA 0/50（0%） | ✅ ED |
| 抽样 50 条平均相似度 | prompt vs ED 0.465 > vs PIPPA 0.423；response vs ED 0.452 > vs PIPPA 0.430 | ✅ ED 偏向 |
| 模板形态量化（600 全量） | sorry 家族 34.0%｜i am sorry 17.0%｜sorry to hear 72 条｜I am not 1.0%｜完全重复句 0 组 | 见 §四 |

## 二、source 字段分布（全量 600）

全量 600 条 `source` 字段值均为字符串 `"empathy_gold_mix_v8"`（数据集自命名，非来源标注）。
按 PD 口径（ED/PIPPA/其他/未知）归类：**全部落「其他」**——即 `source` 字段未承载任何
ED/PIPPA 来源信息，属于「字段标注遗漏」（PC 声明与字段实际口径不一致的根源）。

## 三、抽样 50 条文本重叠/相似度（seed=2026082301 独立）

- **精确重叠（决定性证据）**：抽样 50 条中，prompt 与 ED 语料（`empathy_train.json`，58734 条）
  精确重叠 **50/50**，response 精确重叠 **50/50**；与 PIPPA 语料库（`pippa_deduped.jsonl`，
  全量去重 turn 744,329 条）精确重叠 **0/50**。
- **模糊相似度（辅助）**：逐条对 ED/PIPPA 各 500 条确定性比对池取最大 SequenceMatcher 比值，
  均值如下——prompt vs ED **0.465**（vs PIPPA 0.423）；response vs ED **0.452**（vs PIPPA 0.430）。
  ED 侧全面高于 PIPPA 侧，且精确重叠 100% vs 0%，证据一边倒。
- **判定**：v8 黄金集 600 条文本内容源自 ED 语料（抽样全量精确命中 ED，PIPPA 零命中）。

## 四、模板形态量化（全量 600 条，PD #REAL-161 裁定②-3 口径）

| 形态 | 条数 | 占比 | 备注 |
|------|------|------|------|
| sorry 家族（response 含 "sorry"） | 204 | 34.0% | 与 PC 自查（34.0%）一致 ✅ |
| i am sorry 家族 | 102 | 17.0% | RA 独立口径（子串匹配，含 i'm/im/i m）|
| 其中 "sorry to hear" | 72 | 35.3%（占 sorry 家族） | 与 PC 自查（72）一致 ✅ |
| "I am not" 家族 | 6 | 1.0% | 与 PC 自查（1.0%）一致 ✅ |
| 完全重复核心句（≥3 次） | 0 组 / 0 条 | 0% | 与 PC 自查一致 ✅ |
| 完全重复核心句（≥2 次） | 0 组 / 0 条 | 0% | RA 加测（更严口径仍为 0）|

注：i am sorry 家族 RA 统计 102 vs PC 自查 40，差异源于词边界处理（RA 为子串匹配口径、
PC 为空格包裹口径），两者与"完全重复句 0"一致指向：**ED 回复形态多样，非模板复制，但
sorry 前缀家族占比偏高（34%）**——这正是 PB 小步验证中 v8 SFT 后 "sorry to hear" 开头
暴增（0→13/50）的输入侧根源（#REAL-160）。

## 五、结论与建议

1. **数据源判定：ED 为主（PB 断言不成立）**——抽样 50 条与 ED 精确重叠 100%、与 PIPPA 0 重叠，
   相似度亦偏向 ED。v8 黄金集「声称禁用 PIPPA」在**文本内容层面成立**。
2. **source 字段口径缺陷（须 PC 书面说明）**：600 条 `source` 均为自命名 `empathy_gold_mix_v8`，
   未按 ED/PIPPA/其他/未知 标注——「禁用 PIPPA」的声明未在字段层留痕，属标注遗漏而非造假。
3. **模板形态并非零**：sorry 家族 34% 说明 ED 源内仍自带较高 sorry 前缀形态（#REAL-160 已证实
   SFT 会放大该形态）；#REAL-161 裁定③「冻结」继续有效，重建/治理方案须含 sorry 家族去重门槛。
4. **建议 PD 终裁方向**：数据源核查证据支持「ED 为主 → 走数据治理（去模板化）而非 v9 PIPPA 重建」；
   但治理门槛（sorry 家族上限）与 v9 重建成本需 PD 权衡；RB 独立核查（seed 不同）齐备后 COD 汇总终裁。

结论/待办：RA 项闭环（数据源 ED 为主 + source 字段口径不达标）；待 RB 独立核查 + PC 书面说明
  齐备 → COD 汇总 → PD 终裁重建方案（v9 重建 vs ED 数据治理，均附模板量化门槛）。
