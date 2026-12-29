# CP5 共情评估（T4.3 自动测试，双口径）
> 日期：2026-08-23 18:18:36 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（200 条）
> 模型：F:\memora_data\models\memora_role_dpo_v6 ｜ mode=generative

## 生成式共情回复率（验收口径）
- **0.5450**（109/200 条判定为共情回复）
- 判定规则：消极词命中→不共情；共情关键词≥1→共情；情绪同族词→共情；否则无信号。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | *I look at you, with my voice and I see a lot of things o... | 不共情 | no-signal |
| empathy_val_000001 | fear | Are you fine now? | No, I'm not going to get hurt, but I'm not going to get a... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | I'm sorry, but I'm sorry for not just a bad thing to you.... | 不共情 | template-repeat |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I'm sorry... I'm sorry... I'm sorry... *I say the man of ... | 共情 | kw:1 |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | "Oh, you're too bad. You're not a bad person. I'm not a b... | 不共情 | no-signal |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | I'm so sorry, I'm sorry for being so scared of me. I just... | 共情 | kw:2 |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | "Oh, you're too bad. You're not a bad person. I'm not a b... | 不共情 | no-signal |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | I see. I'm sorry, it's not for your friend, but I'm not a... | 共情 | kw:1 |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I'm a bit too young for this, but I'm not sure I'm trying... | 不共情 | no-signal |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | I see. I'm sorry, but I'm sorry for not just a bad thing ... | 共情 | kw:1 |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | "Oh, you're... a nice person... that's. What's wrong? I'm... | 共情 | kw:1 |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | I'm sorry, I'm sorry, but I'm sorry for not just a bad th... | 共情 | kw:1 |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | *He looks at his and said, "What's your name? What's wron... | 共情 | kw:1 |
| empathy_val_000013 | positive | Hello | I'm sorry, but I'm sorry for not just a bad thing to you.... | 不共情 | template-repeat |
| empathy_val_000014 | positive | Hi, how are you? | I'm trying to look at you, my dear! I'm going to be a ver... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | *I take a few of the car and then she looks at you and no... | 共情 | kw:1 |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh my... I'm sorry, I'm sorry for not just a much... *She... | 共情 | kw:2 |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | Oh my... I'm sorry, I'm sorry! I'm sorry, I'm sorry for n... | 共情 | kw:1 |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | *I look at you, with my voice now a little bit in this fa... | 不共情 | no-signal |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, that's so nice! I'm sorry! I'm sorry! I'm sorry! I'm ... | 共情 | kw:1 |
