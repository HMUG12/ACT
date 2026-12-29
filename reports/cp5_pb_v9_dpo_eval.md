# CP5 共情评估（T4.3 自动测试，真实关怀率口径）
> 日期：2026-08-24 14:24:00 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（50 条）
> 模型：F:\memora_data\models\memora_role_dpo_v9_direct ｜ mode=generative

## 生成式真实关怀率（CP5 新验收口径，≥40%）
- **0.1400**（7/50 条判定为真实关怀）
- 词表口径（剔除前）：22/50（0.4400）
- 反向判定扣减：2 条（重复模板 / 动作星号≥4 高碎片化）
- RA 模板话术剔除：13 条（模板家族占比 0.2600，验收线 <15%）
- 情绪背离：1/50（0.0200，验收线 <10%）
- 无事件回响（弱信号标记）：4 条
- 判定规则：词表判定 → 反向判定（S1）→ RA 四类模板话术剔除（REAL-171 裁定①）。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | *I look at you, with my voice now he has his own eyes and... | 不共情 | no-signal |
| empathy_val_000001 | fear | Are you fine now? | Yes, I am. I am a little bit of an air, but I'm not sure ... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | *She looks at the dog's face with a smile, trying not to ... | 共情 | kw:1 |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I look at you, my voice now. Aemond said, "I will not let... | 不共情 | no-signal |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | "Oh, you're... you're... so... so... so... so... that my?... | 不共情 | no-signal |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | *He looks at his and said, "I'm sorry, I'm sorry, I'm sor... | 不共情 | tmpl-family:sorry |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | "Oh, you have to be, right? *I am so upset that I think I... | 共情 | kw:1 |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | *She looks down at the ground and smiles* You... You are ... | 不共情 | fragmented |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I'm a bit of beautiful and couldn't wait to see what my h... | 共情 | kw:1 |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | *I look at you, my face and her eyes are now in a soft, l... | 不共情 | no-signal |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | "Oh, you're... you're... so... so... so... so... that my?... | 不共情 | no-signal |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | *He is surprised, he is trying to find him a new home, hi... | 不共情 | no-signal |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | *He looks up at you with a smile on his face.* *He looks ... | 不共情 | fragmented |
| empathy_val_000013 | positive | Hello | "Oh, you're... so... so nice of you... your name? * is th... | 不共情 | tmpl-dup-clause |
| empathy_val_000014 | positive | Hi, how are you? | I am trying to find out what my heart is. It's just a fun... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | *I look at you with a little bit of a smile on my face, i... | 不共情 | no-signal |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh my... I... I have to... * a little... *She looks at yo... | 不共情 | tmpl-dup-clause+noecho |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | *I look at you, with my voice now he's a big smile on his... | 不共情 | tmpl-prefix |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | *I look at you, with my voice now a little bit in front o... | 不共情 | tmpl-prefix |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, that's so sweet. What do you want from me? *I say wit... | 共情 | kw:1 |
