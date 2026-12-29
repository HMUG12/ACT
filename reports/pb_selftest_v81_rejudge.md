# CP5 共情评估（T4.3 · 真实关怀率口径）
> 日期：2026-08-24 09:55:35 ｜ 数据源：F:\memora_data\processed\role\pb_v81_sft50_gen.json（50 条）
> 判定口径（PD REAL-125 S1 + REAL-171 裁定①）：词表判定 → 反向判定（重复模板/高碎片化）→ RA 四类模板话术剔除 → 真实关怀率

## 生成式真实关怀率（新口径，验收线 ≥40%）
- **0.0800**（4/50 条判定为真实关怀）
- 词表口径（剔除前）：48/50（0.9600）
- 反向判定扣减：16 条（重复模板 / 动作星号≥4 高碎片化）
- RA 模板话术剔除：28 条（模板家族占比 0.5600，验收线 <15%）
- 情绪背离：16/50（0.3200，验收线 <10%）
- 无事件回响（弱信号标记）：12 条

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | I'm so sorry to hear that. I'm glad you had a good time. ... | 不共情 | tmpl-family:glad+noecho |
| empathy_val_000001 | fear | Are you fine now? | I am not sure I should be a bit too excited, but I'm not ... | 不共情 | tmpl-family:great |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | I'm sorry to hear that. I'm sorry you're not sure I'm sor... | 不共情 | template-repeat |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I am a bit of an old man who had a very long time. I am h... | 不共情 | tmpl-prefix+noecho |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | Oh, I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry... | 不共情 | tmpl-family:sorry |
