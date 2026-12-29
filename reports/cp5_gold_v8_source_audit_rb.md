# CP5 黄金集 v8 数据源核查报告（评审B，#REAL-161 裁定② / #COD-007 ①）

> 任务来源：阶段对话表 #REAL-161（PD 终裁：PB「v8 黄金集源仍以 PIPPA 为主」与 PC「禁用 PIPPA、源 ED」事实矛盾，令 RA/RB 独立核查）
> 核查对象：`F:\memora_data\processed\role\empathy_gold_mix_v8.json`（600 条）
> 核查日期：2026-08-23
> 核查人：评审B（RB）
> 核查脚本：`scripts/_rb_source_audit_v8.py`（原始输出 `reports/_rb_gold_v8_source_audit_raw.txt`；独立实现，不复用 PC `_pc_source_check.py` / RA `_ra_source_audit_v8.py`，相似度口径为词级 Jaccard，seed=2026082302）

## 一、核查结论

**RB 独立核查与 RA 结论一致：v8 黄金集数据源以 ED（EmpatheticDialogues）为主，PB「PIPPA 为主」断言不成立 ✅；`source` 字段标注口径不达标（600 条全部自标 `empathy_gold_mix_v8`），PC 须按 #REAL-161 出书面说明。**

| 核查项 | 结果 | 判定 |
|--------|------|------|
| source 字段分布（ED/PIPPA/其他/未知） | 600/600 = `empathy_gold_mix_v8`（PD 口径归类：其他 100%） | ❌ 口径不达标 |
| 抽样 50 条 prompt 精确重叠 | ED 50/50（100%）｜PIPPA 0/50（0%） | ✅ ED |
| 抽样 50 条 response 精确重叠 | ED 50/50（100%）｜PIPPA 0/50（0%） | ✅ ED |
| 抽样 50 条平均词级 Jaccard | prompt vs ED 0.253 > vs PIPPA 0.186；response vs ED 0.271 > vs PIPPA 0.201 | ✅ ED 偏向 |
| 模板形态量化（600 全量） | sorry 34.0%｜i am sorry 17.0%｜sorry to hear 72 条｜I am not 1.0%｜完全重复句 0 组 | 见 §四 |

## 二、source 字段分布（全量 600）

全量 600 条 `source` 字段值均为 `"empathy_gold_mix_v8"`（数据集自命名，非来源标注），
PD 口径（ED/PIPPA/其他/未知）归类**全部落「其他」**——`source` 字段未承载任何 ED/PIPPA
来源信息，属字段标注遗漏。RA/RB 双人独立读同一文件，结果一致（600/600）。

## 三、抽样 50 条文本重叠/相似度（RB seed=2026082302 独立）

- **精确重叠（决定性证据）**：prompt 与 ED 精确重叠 **50/50**、response **50/50**；
  与 PIPPA（`pippa_deduped.jsonl` 全量去重 turn 744,205 条）精确重叠 **0/50**。
- **词级 Jaccard（口径与 RA 的 SequenceMatcher 不同，独立佐证）**：
  prompt vs ED **0.253**（vs PIPPA 0.186）；response vs ED **0.271**（vs PIPPA 0.201）。
  ED 侧全面高于 PIPPA 侧（+0.067/+0.070），与 RA 相似度结论同向。
- **抽样交叉一致性**：RA/RB 抽样 50 条中有 8 条相同（gold_v8_000006/000159/000190/000371/
  000396/000428/000467 等，各自 seed 独立），逐条判定均一致（ED 命中、PIPPA 未命中）。

## 四、模板形态量化（全量 600 条）

| 形态 | 条数 | 占比 | 备注 |
|------|------|------|------|
| sorry 家族 | 204 | 34.0% | 与 RA（34.0%）、PC 自查（34.0%）三方一致 ✅ |
| i am sorry 家族 | 102 | 17.0% | 与 RA 一致（102）；PC 自查 40 为空格包裹口径 |
| 其中 "sorry to hear" | 72 | 12.0% | 三方一致（72）✅ |
| "I am not" 家族 | 6 | 1.0% | 三方一致 ✅ |
| 完全重复核心句（≥2 / ≥3 次） | 0 组 / 0 条 | 0% | 三方一致 ✅ |

## 五、结论与建议

1. **数据源判定：ED 为主**——RA/RB 双独立口径（SequenceMatcher / 词级 Jaccard、不同 seed、
   不同比对池大小）结论收敛：精确重叠 ED 100% / PIPPA 0%，相似度 ED 侧更高。PB「PIPPA 为主」
   断言**不成立**（#REAL-160 中 sorry 模板暴增系 ED 源自身 sorry 前缀形态被 SFT 放大，非 PIPPA）。
2. **source 字段缺陷（PC 书面说明义务）**：600 条 `source` 均自标 `empathy_gold_mix_v8`，
   未按 ED/PIPPA/其他/未知 标注——「禁用 PIPPA」声明无字段层留痕，属标注遗漏而非造假。
3. **模板形态治理门槛（供 PD 终裁参考）**：sorry 家族 34% 是 ED 源内的真实形态，v9 重建或
   ED 治理均须设 sorry 家族占比上限（建议 ≤15%）+ "sorry to hear" 开头句式去重，否则 #REAL-160
   式「SFT 放大 sorry 模板」必再现。
4. **冻结继续有效**：#REAL-161 裁定③（v8 SFT 权重与 DPO 配对冻结）维持，直至 PD 终裁解除。

结论/待办：RB 项闭环（数据源 ED 为主 + source 字段口径不达标）；RA/RB 双核查齐备，
  待 PC 书面说明落表 → COD 汇总《状态简报》→ PD 终裁重建方案。
