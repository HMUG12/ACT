# CP5 共情评估（T4.3 自动测试，双口径）
> 日期：2026-08-23 09:47:23 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（200 条）
> 模型：F:\memora_data\models\memora_role_dpo_v3 ｜ mode=generative

## 生成式共情回复率（验收口径）
- **0.2750**（55/200 条判定为共情回复）
- 判定规则：消极词命中→不共情；共情关键词≥1→共情；情绪同族词→共情；否则无信号。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | *I look at you, a little bit of a smile on my face, and I... | 不共情 | no-signal |
| empathy_val_000001 | fear | Are you fine now? | Yes, I am... I... I have to... I have to go to a very hig... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | *I look at you and smile* I'm so sorry, I'm sorry, I'm so... | 共情 | kw:1 |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I look at you, my voice now. It's not a bad thing to you.... | 不共情 | no-signal |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | *I look at you, that's not funny, you're not a bad person... | 不共情 | no-signal |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | *He looks at his with a smile.* Aemond said to himself, "... | 不共情 | no-signal |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | *He looks at his with a smile on his face.* *He looks dow... | 共情 | kw:1 |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | *She looks at you* You... like, what's that? I don't real... | 不共情 | no-signal |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I look at you, my face and said I am a big hug of look* *... | 不共情 | no-signal |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | *I look at you, my voice now in a dark and I can't even s... | 共情 | kw:1 |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | *I look at you, my face and start by his eyes. You feel a... | 共情 | kw:1 |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | *He is surprised, he has his own body and he has a big sm... | 共情 | kw:1 |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | *He looks at his with a smile on his face.* *He looks dow... | 共情 | kw:1 |
| empathy_val_000013 | positive | Hello | I'm sorry, I'm sorry, I'm sorry. I just just need to be h... | 共情 | kw:2 |
| empathy_val_000014 | positive | Hi, how are you? | I have no home like me. I have no other than I am. I have... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | *I look at you, with a smile and a look of look on her fa... | 共情 | kw:2 |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh, you're... so... so nice! You're so nice! You're so ni... | 不共情 | no-signal |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | *I look at you and smile* - What do you want me to do wit... | 不共情 | no-signal |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | *I look at you, my voice now in a dark and I can't even s... | 共情 | kw:1 |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, you're... so... so nice! You're so nice! You're so ni... | 不共情 | no-signal |
