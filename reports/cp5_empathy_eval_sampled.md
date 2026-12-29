# CP5 共情评估（T4.3 自动测试，双口径）
> 日期：2026-08-20 15:45:33 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（500 条）
> 模型：F:\memora_data\models\memora_sft ｜ mode=generative

## 生成式共情回复率（验收口径）
- **0.7300**（365/500 条判定为共情回复）
- 判定规则：消极词命中→不共情；共情关键词≥1→共情；情绪同族词→共情；否则无信号。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | I am so sorry to hear that. I am sorry to hear that. I am... | 共情 | kw:1 |
| empathy_val_000001 | fear | Are you fine now? | I am not sure, I will be a good job. I am so sorry to hea... | 共情 | kw:1 |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | I am sure it will be a good time. I am so sorry to hear t... | 共情 | kw:1 |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I am so sorry to hear that. I am not sure I will be a goo... | 共情 | kw:1 |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | Oh no, that's a good idea. I am sorry to hear that. I hop... | 共情 | kw:2 |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | I am sure he will be a good job. I am so sorry to hear th... | 共情 | kw:1 |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | I am sure he will be a good job. I am sure he will be a g... | 不共情 | no-signal |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | I am sorry to hear that. I hope you have a good time. I a... | 共情 | kw:2 |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I am going to be a great job. I am so excited to see him.... | 共情 | kw:2 |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | I am sure you will be a good job. I am sure you will do w... | 不共情 | no-signal |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | Oh no, that's a good idea. I am sorry to hear that. I hop... | 共情 | kw:2 |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | I am sure he will be a good job. I am so sorry to hear th... | 共情 | kw:1 |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | I am sure he will be a good job. I am sure he will be a g... | 不共情 | no-signal |
| empathy_val_000013 | positive | Hello | I am so sorry to hear that. I am sorry to hear that. I am... | 共情 | kw:1 |
| empathy_val_000014 | positive | Hi, how are you? | I am going to be a good job. I am so excited to see him. ... | 共情 | kw:2 |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | I am sure she will be a good job. I am so sorry to hear t... | 共情 | kw:1 |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh no, that's a good idea. I am sorry to hear that. I hop... | 共情 | kw:2 |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | Oh no, did you get hurt? I was so upset about it? I was s... | 共情 | kw:2 |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | I am sure it will be a good time. I am sure you will do w... | 不共情 | no-signal |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh no, that's a good idea. I am sorry to hear that. I hop... | 共情 | kw:2 |
