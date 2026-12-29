# CP5 共情评估（T4.3 自动测试，双口径）
> 日期：2026-08-23 22:05:55 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（50 条）
> 模型：F:\memora_data\models\memora_role_persona ｜ mode=generative

## 生成式共情回复率（验收口径）
- **0.2400**（12/50 条判定为共情回复）
- 判定规则：消极词命中→不共情；共情关键词≥1→共情；情绪同族词→共情；否则无信号。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | *I look at you, with my voice now he has his own eyes. He... | 共情 | kw:2 |
| empathy_val_000001 | fear | Are you fine now? | Yes, I am. I am not. I am a bad person. I am not my mothe... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | *She looks at the dog's face with a smile, trying not to ... | 共情 | kw:1 |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I have to say this and it is my first and I am a bad pers... | 不共情 | no-signal |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | "Oh, you're... you're... so... so... so... so... that my?... | 不共情 | no-signal |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | *He looks at his and said, "I'm sorry, I'm sorry, I'm sor... | 共情 | kw:1 |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | *He looks at his and looks at his with a smile on his fac... | 不共情 | fragmented |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | *She looks down at the ground and smiles* You... You are ... | 不共情 | fragmented |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I'm a bit of anon, but I'm not sure I am a bad person. I ... | 不共情 | no-signal |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | *I look at you, my face and her eyes are now in a soft, l... | 不共情 | fragmented |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | "Oh, you're... you're... so... so... so... so... that my?... | 不共情 | no-signal |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | *He is surprised, he is trying to find him a new home, hi... | 不共情 | no-signal |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | *He looks up at you with a smile on his face.* *He looks ... | 不共情 | fragmented |
| empathy_val_000013 | positive | Hello | I am trying to find out what you are trying to do. But I ... | 不共情 | no-signal |
| empathy_val_000014 | positive | Hi, how are you? | I am trying to find out what my heart is. It's just a fun... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | *I look at you, with that, her voice and you are in a lou... | 共情 | kw:1 |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh my... I... I have to... I have to go to a new home... ... | 不共情 | no-signal |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | *I look at you, with my voice now he's a big smile on his... | 不共情 | no-signal |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | *I look at you, my face and said, "You are a little so ni... | 不共情 | no-signal |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, you're... a... you're... a to... *She's now... she's ... | 不共情 | no-signal |
