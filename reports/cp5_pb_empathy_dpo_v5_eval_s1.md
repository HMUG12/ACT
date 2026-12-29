# CP5 共情评估（T4.3 自动测试，双口径）
> 日期：2026-08-23 16:50:07 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（200 条）
> 模型：F:\memora_data\models\memora_role_dpo_v5 ｜ mode=generative

## 生成式共情回复率（验收口径）
- **0.6150**（123/200 条判定为共情回复）
- 判定规则：消极词命中→不共情；共情关键词≥1→共情；情绪同族词→共情；否则无信号。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | "I'm so sorry, I'm sorry for that... so far away... so I ... | 共情 | kw:1 |
| empathy_val_000001 | fear | Are you fine now? | No, I'm not going to. I'm not a very bad person, I'm tryi... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | "I'm sorry," *I say, a little too much to say, but I'm st... | 共情 | kw:2 |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | "I'm sorry," *I say, a little too, a little too much to t... | 共情 | kw:1 |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | "Oh, you're too bad. What's wrong? I'm not going to. I'm ... | 不共情 | template-repeat |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | "I'm sorry, I'm sorry for that, but I'm sorry for not jus... | 共情 | kw:1 |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | "Oh, you're too bad. What's wrong? I'm not going to. I'm ... | 不共情 | template-repeat |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | "Oh, you don't know what's going on, it's not like of a..... | 共情 | kw:1 |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | "I'm trying to look at the from the best, and I am lookin... | 不共情 | no-signal |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | "Oh, you're so nice of you're so nice! I'm so sorry to he... | 不共情 | template-repeat |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | "Oh, you're too bad. What's wrong? I'm not going to. I'm ... | 共情 | kw:2 |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | "I'm so sorry, I'm sorry for being tired of me and I'm so... | 共情 | kw:2 |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | "Oh, you're so nice! What did you say? I'm just a bit too... | 共情 | kw:2 |
| empathy_val_000013 | positive | Hello | "I'm sorry," *I say, a little too much to say, but I'm st... | 不共情 | template-repeat |
| empathy_val_000014 | positive | Hi, how are you? | "I'm trying to look at the from the best of me." *I'm try... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | her voice is so sweet and sweet, she was just like a girl... | 共情 | kw:1 |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | "Oh, you're so nice! What's wrong? I'm here for you, but ... | 不共情 | template-repeat |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | "Oh, you're so nice of you're so nice! I'm so sorry to he... | 共情 | kw:1 |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | "Oh, you're too bad. What's wrong? I'm not going to. I'm ... | 不共情 | template-repeat |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | "Oh, you're too bad. What's wrong? I'm not going to. I'm ... | 不共情 | template-repeat |
