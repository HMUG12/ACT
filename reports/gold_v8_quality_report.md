# 黄金集质检报告（empathy_gold_mix_v8.json · 二次清洗版 v2）

> 提交人：PC（数据与评估专员）| 2026-08-23
> 修订依据：RA《cp5_gold_v8_ra_review.md》（#REAL-154）三项独立发现 → 方案 A 二次清洗
> 状态：**PASS（修订版）**，待 RA/RB 复核后交 PA v8 训练

---

## 1. 任务与结论

| 项 | 内容 |
|---|---|
| 任务 | 重建黄金集 `empathy_gold_mix_v8.json`（替代 v5 的 194 条 PIPPA 混合黄金，#REAL-150 数据层根因） |
| 数据源 | `F:\memora_data\processed\empathy\empathy_train.json`（EmpatheticDialogues 58,734 条，评估集同源） |
| 角色池 | `role_core_v3.json`（30 角色 persona）；**禁用 PIPPA** |
| **产出** | `F:\memora_data\processed\role\empathy_gold_mix_v8.json` — **600 条 / 30 角色** |
| 结论 | **PASS（修订版）**：RA 三项发现全部响应，二次清洗后抽查 50 条 0 坏样本 |

## 2. RA 复核发现 → PC 响应（#REAL-154 方案 A）

| RA 发现 | PC 二次清洗响应 | 结果 |
|---|---|---|
| ① 词表双计（203 条 33.8%，单串凑 2 问） | **Q1/Q2 词表解耦**：14 个重叠子串（are you alright/are you okay/cheer up/don't worry/i get it/i hope you/i know how/i'm here/that must/that sounds/what's wrong 等）全部仅归 Q1，CARE 纯化为 21 词 | 单串双计杜绝 |
| ② 情绪不同调（265 条 44.2%，Q3 可缺失） | **Q3 情绪同调改强制**：通过标准 = Q1+Q2+Q3 ≥ 2 **且 Q3=1** | Q3 强制 600/600 |
| ③ 极性反转坏样本（gold_v8_000007 对诉苦回 "Thats great"） | **新增极性反转排除**：prompt 负向触发词 + response 命中 positive 词族 + 无 CARE 关怀词 → 排除 | 剔除 388 条，复查残留 0 |

## 3. 规模与筛选漏斗（修订版）

| 阶段 | 数量 |
|---|---|
| ED train 全量 | 58,734 |
| 预筛（≥15 词 / 非消极 / 非碎片化 / 去重） | 17,729 |
| 三问判定（≥2 问 **且 Q3 强制**） | 1,058 |
| 极性反转排除 | 388 条剔除 |
| 模板剔除（norm_core ≥3） | 0 剔除 |
| seed=42 均匀截取 | **600**（30 角色 × 20 条） |

## 4. 三问判定分布（修订版）

判定规则见 `scripts/build_empathy_gold_mix_v8.py`（Q1 理解处境 / Q2 关怀[CARE 21 词] / Q3 情绪同调[强制]）。

候选池组合分布：`111`=242 / `101`=703 / `011`=203 / `110`=392 / `010`=468 / `001`=1492 / `100`=3487 / `000`=10742

| 项 | 计数 | 占比 |
|---|---|---|
| 最终集 Q1 通过 | 497 / 600 | 82.8% |
| 最终集 Q2 通过 | 246 / 600 | 41.0% |
| 最终集 Q3 通过 | **600 / 600** | **100%（强制）** |
| 最终集每条 ≥2 问 | 600 / 600 | 100% |
| 极性反转残留 | 0 / 600 | 0 |

## 5. 角色覆盖 / 去重 / 模板 / 泄漏

- 角色覆盖 **30/30**（≥25/30 ✓），每角色 20 条（≤30 ✓）
- response 重复 **0** / prompt 重复 **0**（须 0 ✓）
- 集内重复模板（norm_core ≥3）**0**
- 消极词 0 / 高碎片化（星号≥4）0
- **评估集泄漏 0**：与 empathy_eval 9,215 条 prompt 交集 0（含前 200 条评估口径 0 重叠）

## 6. emotion 分布（修订版）

**细类 top10**：sad 53 / devastated 45 / excited 35 / joyful 31 / content 31 / proud 28 / disappointed 27 / lonely 26 / anticipating 24 / confident 23

**粗类**：positive 285 / sad 219 / fear 42 / anger 37 / surprise 17（合计 600）

## 7. 样本抽查 50 条三问复判（seed=42，PC 人工复核）

复判标准（PD 三问）：① 理解处境 ② 表达关怀 ③ 情绪同调，≥2 问计真实关怀。

**结论：50/50 均满足真实关怀三问（≥2 问）；0 条模板化 / 碎片化 / 消极 / 极性反转 / 答非所问。**

质量特征（较 v8 初版显著改善）：
- 明确关怀密集：如 [6] 兄弟车祸「I am so sorry. I know right now your mind is spinning...You need to sit」、
  [46] 丧亲「I am so sorry for your loss, within time you will heal...cherish the memories」、
  [300] 丧父「I'm so sorry, it's hard when anyone close passes on」、[389] 耶鲁失利「I'm so sorry. I know it must be tough...Make your dreams」、[558] 升职失败「Sorry to hear that...there will be other opportunities」
- 共鸣+询问型：如 [32] 搬家恐惧「I don't blame you. It removes your sense of security」、[99] 首次面试「Are you nervous about it? I know I was」、[27] 童年恐惧「Me too, I used to be afraid of aliens. What were you scared of?」
- 祝贺/祝福型：如 [281]「Congratulation! It is really smart to be as prepared as possible」、[233]「Congratulations on your sobriety!」
- 边缘案例 1 条（[250] 对话澄清型，情绪同调成立、非坏样本，不影响放行）

## 8. DPO 预检打底（修订版，#REAL-152 预置）

| 项 | 值 |
|---|---|
| chosen 侧 CARE 词命中密度 | **246/600 = 41.0%**（CARE 纯化后密度自然下降——纯关怀表达词更严；供 v8 DPO 配对时双侧密度差 ≤10pp 预检使用，**必须以本修订版为 chosen 基准**） |
| emotion 粗类分布 | positive 285 / sad 219 / fear 42 / anger 37 / surprise 17 |

## 9. 产物与可复现

- 数据：`F:\memora_data\processed\role\empathy_gold_mix_v8.json`（600 条，字段 id/prompt/prompt_text/response/role_name/persona/source/emotion）
- 脚本：`scripts/build_empathy_gold_mix_v8.py`（seed=42 全程可复现；含 RA 复核三项修订）
- prompt_text：`[角色设定] 你是「{role_name}」：{persona}\n` + `User: {prompt}\nAssistant: `（O1 双注入，与 sft_role.py 对齐）

## 10. 待办

1. RA 复核本修订版（词表解耦 + Q3 强制 + 极性反转口径复算；RA #REAL-154 待办 2：RA 可配合复核）
2. RB 补充复核（可选）
3. 复核通过后交 PA v8 训练（共情 SFT + 轻 DPO，小步验证 50 条快速复评，PD #REAL-151）
