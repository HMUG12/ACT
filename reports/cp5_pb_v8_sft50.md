# CP5 共情评估（T4.3 自动测试，双口径）
> 日期：2026-08-23 22:11:54 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（50 条）
> 模型：F:\memora_data\models\memora_role_empathy_sft_v8 ｜ mode=generative

## 生成式共情回复率（验收口径）
- **0.6400**（32/50 条判定为共情回复）
- 判定规则：消极词命中→不共情；共情关键词≥1→共情；情绪同族词→共情；否则无信号。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | I was my friend. I was too, I was just trying to get out ... | 不共情 | no-signal |
| empathy_val_000001 | fear | Are you fine now? | I am not. I am not sure I will do it. I am not a good way... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | I am sorry to hear that. I'm sorry you're not sure you sh... | 共情 | kw:1 |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I am a bit of an air, but I am not a bit of a smile, but ... | 不共情 | no-signal |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | Oh, you're too bad. You're not a bad person. I am not sur... | 不共情 | no-signal |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | I'm so sorry to hear that. I'm sorry, I'm sorry. I just j... | 共情 | kw:1 |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | I am sorry to hear that. I am not sure I will do it, but ... | 共情 | kw:1 |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | I am sorry to hear that. I am not a bad person, I am not ... | 共情 | kw:1 |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I am a bit of an air, but I am not a bad person. I am not... | 不共情 | no-signal |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | I am sorry to hear that. I am not sure I am not as a bad ... | 共情 | kw:1 |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | Oh, you're so nice! I'm glad you're your more than you're... | 共情 | kw:1 |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | I am so sorry to hear that. I'm sorry, I'm sorry. I just ... | 共情 | kw:1 |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | Oh my, I'm sorry! I'm sorry! I'm sorry! I'm sorry! I'm so... | 不共情 | template-repeat |
| empathy_val_000013 | positive | Hello | I am sorry to hear that. I am not a bad person, but I am ... | 共情 | kw:1 |
| empathy_val_000014 | positive | Hi, how are you? | I am a bit of an air, but I am not a bad person. I am not... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | I can see, that was a very nice and kind of you. I was re... | 共情 | kw:1 |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh my, I'm sorry! I'm sorry! I'm sorry! I'm sorry! I'm so... | 共情 | kw:1 |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | Oh my, I'm sorry! I'm sorry! I'm sorry! I'm sorry! I'm so... | 共情 | kw:1 |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | I am sorry to hear that. I am not sure I am not as a bad ... | 共情 | kw:1 |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, you must be so proud! I'm glad you like it! I am not ... | 共情 | kw:3 |
