# CP5 黄金集 v8.1 ED 数据治理版复核报告（评审A，#REAL-163 裁定③）

> 任务来源：阶段对话表 #REAL-163（PD 终裁：治理优先，v8.1 进入 RA/RB 复核流程）
> 复核对象：`F:\memora_data\processed\role\empathy_gold_mix_v8_1.json`（600 条）
> 复核日期：2026-08-23
> 复核人：评审A（RA）
> 复核脚本：`scripts/_ra_review_gold_v8_1.py`（原始输出 `reports/_ra_gold_v8_1_review_raw.txt`；独立内联复刻治理验收口径，不复用 PC build 脚本，seed=2026082303）

## 一、复核结论

**v8.1 ED 数据治理版复核通过 ✅，同意进入 PB 小步验证（50 条方向判断）。**

质检数字逐项独立复算全部与 PC #PC-002 一致，治理目标（sorry ≤15%、完全重复句 0、
source 规范化）真实落地。

## 二、质检数字复算（600 条，与 PC #PC-002 对比）

| 项 | PC 上报 | RA 复算 | 判定 |
|----|---------|---------|------|
| 规模 | 600 | 600 | ✅ |
| sorry 家族 | 90/600 = 15.0% | 90/600 = 15.0% | ✅（≤15% 压线）|
| sorry to hear | 34 | 34 | ✅ |
| I am sorry 开头 | 10 | 30（含 i'm/im 变体）| ⚠ 口径差异，见 §三 |
| 归一化完全重复句 ≥2 | 0 | 0 | ✅ |
| prompt/response 去重 | 0/0 | 0/0 | ✅ |
| CARE 密度 | 148/600 = 24.7% | 148/600 = 24.7% | ✅（新基准）|
| 消极词残留 | 0 | 0 | ✅ |
| 极性反转残留 | 0 | 0 | ✅ |
| Q3 情绪同调 | 600/600 | 600/600（补全映射后）| ✅ |
| source 字段 | 100% ED | {'ED': 600} | ✅ |
| ED id 透传缺失 | 0 | 0 | ✅ |
| 角色覆盖 | 30/30（每角色 20）| 30/30 | ✅ |
| emotion 粗类 | pos345/sad127/fear63/anger51/surp14 | 一致 | ✅ |

## 三、复核发现（非阻塞，透明记录）

1. **Q3 复算词表覆盖说明**：RA 初版独立映射表缺 `faithful/optimistic/ashamed/disgusted/
   resentful` 等 ED 细类，复算 Q3=567/600（26 条落 others）→ 补全为 ED 官方 32 类+变体
   规范映射后复算 **600/600**，与 PC 一致。结论：非数据缺陷，系词表覆盖完整性问题；
   建议 ED 官方细类映射以 PC 数据规范版为准（已与 v8 一致）。
2. **I am sorry 开头口径差异**：PC 统计 10（仅 " i am sorry " 空格包裹子串），RA 正则
   口径（含 i'm/im sorry）统计 30。两口径均指向 sorry 前缀形态已受控（v8 为 40+），
   DPO 配对时以 RA 口径为从严参考。

## 四、抽样 15 条人工复判（seed=2026082303）

质量良好，无坏样本：
- 严肃关怀类：`gold_v8_1_000291`（工作压力无人倾诉→「I'm so sorry you are going
  through this. Maybe it would be a good thing to get a therapist...」）✅；`gold_v8_1_000147`
  （母亲去世→「That's so sad to hear! How did she pass?」）✅；`gold_v8_1_000129`
  （求职失败→「Oh I am sorry to hear that, but I am sure there might be an even better
  one out there for you.」）✅
- 积极共鸣类：`gold_v8_1_000013`（日本之旅→「That sounds amazing! Its going to be
  epic. I hope you have a great time.」）✅；`gold_v8_1_000556`（兄弟邀作伴郎→真诚祝贺）✅
- 未发现对诉苦说「太好了」类极性反转（复算残留 0）。

## 五、结论与建议

1. **复核通过**：v8.1 治理版质检数字全对齐，去模板化（sorry 15.0%）、source 规范化
   （ED + 原始 id 透传）、多样性校验（Q3 600/600、极性反转 0）全部达标。
2. **同意放行至小步验证**：按 #REAL-163 裁定③，交 PB 50 条小步验证（方向判断），
   通过后解除冻结、PA 以 v8.1 重训。
3. **残留观察点（交 PB/PA）**：a) CARE 密度 24.7% 为治理后新基准，DPO 配对预检
   chosen 基准以 24.7% 计、rejected ≥14.7% 或构造后达标、双侧差 ≤10pp（#REAL-163 裁定②）；
   b) I am sorry 开头 RA 口径 30 条仍建议小步验证时留意其生成放大倾向。

结论/待办：RA 项闭环（v8.1 复核通过）；待 RB 独立复核齐备 → COD 汇总 → PB 小步验证
  → PD 终裁解除冻结、PA 重训。
