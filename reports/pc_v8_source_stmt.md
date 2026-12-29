# PC 书面说明：v8 黄金集「声称禁用 PIPPA」与 source 字段标注一致性（#REAL-161 裁定③ / #COD-007 ②）

> 说明人：数据与评估专员（PC）
> 日期：2026-08-23
> 自查脚本：`scripts/_pc_source_check.py`（原始输出见下）

## 一、直接回答

**「声称禁用 PIPPA」在数据内容层面与事实一致（源确为 ED），但 `source` 字段标注与实际来源不一致——字段值 `empathy_gold_mix_v8` 是数据集自命名，而非 ED/PIPPA 来源标注。不一致原因为字段语义误用（标注遗漏），非数据造假、非 PIPPA 二次加工。**

## 二、PC 自查证据（_pc_source_check.py 实测输出）

```
v8 条数: 600
source 字段分布: {'empathy_gold_mix_v8': 600}          ← 字段未标 ED/PIPPA/其他/未知
prompt 与 ED 重叠: 600 / 600                            ← 全量 100% 命中 ED 语料
response 与 ED 重叠: 600 / 600                          ← 全量 100% 命中 ED 语料
响应含 sorry 家族: 204 /600 = 34.0%
  其中 i am sorry 家族: 40 | 其中 sorry to hear: 72
I am not 家族: 6 /600 = 1.0%
完全重复核心句(>=3次) 组数: 0 | 覆盖条数: 0
```

RA/RB 独立核查（`_ra_source_audit_v8.py` seed=2026082301 / `_rb_source_audit_v8.py`
seed=2026082302）进一步佐证：抽样 50 条 prompt/response 与 ED 精确重叠 50/50、与 PIPPA
精确重叠 0/50，相似度亦偏向 ED——**三方结论收敛：数据源为 ED，无 PIPPA**。

## 三、不一致原因说明

1. **字段语义误用（根因）**：`scripts/build_empathy_gold_mix_v8.py` 第 293 行写死
   `"source": "empathy_gold_mix_v8"`——PC 将 `source` 字段设计为「样本来源数据集标识」
   （与 `id` 前缀同义），而非 PD #REAL-161 要求的「语料出处（ED/PIPPA/其他/未知）」
   口径。构建脚本从 `empathy_train.json`（ED）读取，但**未透传 ED 样本的
   `metadata.source = "EmpatheticDialogues"`**，导致字段层无法区分 ED/PIPPA。
2. **排除「ED 经 PIPPA 二次加工」**：v8 构建输入为 `F:\memora_data\processed\empathy\
   empathy_train.json`（58734 条，ED 官方 32 类情绪语料，metadata.source=
   EmpatheticDialogues），未使用、未引用 `pippa_deduped.jsonl`；全量 600 条 prompt/
   response 与 ED 语料精确重叠 600/600，即为 ED 原样样本（仅做三问筛选 + 角色 persona
   前缀注入），不存在 PIPPA 角色语料二次加工。
3. **「声称禁用 PIPPA」的原始表述**：指数据源选取（ED 而非 PIPPA），已在 v8 构建 docstring
   （第 5-6 行「替代 v5 的 194 条 PIPPA 混合黄金…禁用 PIPPA」）与 #REAL-152 中声明；
   该声明在内容层面真实成立，但未在 `source` 字段留痕，属于**标注遗漏**，PC 致歉并承诺修正。

## 四、整改承诺（供 PD 终裁后执行）

1. v9 重建 / ED 数据治理版：`source` 字段按 PD 口径标注 `ED`（附 ED 原始样本 id 透传），
   并保留 `metadata` 溯源链（原始数据集 + 原始 id + 筛选规则版本）。
2. 数据规范（PC 职责）增补「source 字段=语料出处，禁止写数据集自命名」硬约束，写入
   PC 数据规范文档，杜绝同类遗漏再现。

## 五、结论

PC 书面说明闭环：内容层 ED 源属实（600/600 精确重叠 + RA/RB 独立佐证），字段层标注
口径缺陷属实（自命名误用），已给原因 + 整改承诺；请 PD 终裁重建方案时纳入 source
字段规范化要求。
