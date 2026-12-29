# CP5 共情评估（T4.3 自动测试，真实关怀率口径）
> 日期：2026-08-24 11:11:29 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（50 条）
> 模型：F:\memora_data\models\memora_role_empathy_sft_v9 ｜ mode=generative

## 生成式真实关怀率（CP5 新验收口径，≥40%）
- **0.1800**（9/50 条判定为真实关怀）
- 词表口径（剔除前）：35/50（0.7000）
- 反向判定扣减：5 条（重复模板 / 动作星号≥4 高碎片化）
- RA 模板话术剔除：21 条（模板家族占比 0.4200，验收线 <15%）
- 情绪背离：5/50（0.1000，验收线 <10%）
- 无事件回响（弱信号标记）：8 条
- 判定规则：词表判定 → 反向判定（S1）→ RA 四类模板话术剔除（REAL-171 裁定①）。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | I was my friend. I was too scared to move, he was just to... | 共情 | kw:1 |
| empathy_val_000001 | fear | Are you fine now? | I am not. I am not. I am not. I am not. I am not. I am no... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | I am sorry to hear that, I'm sorry, I'm sorry. I just jus... | 不共情 | tmpl-family:sorry |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I am not. I am not. I am not. I am not my mom and I am no... | 不共情 | no-signal |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | Oh, you're... a to... you're... a to... that is... that y... | 不共情 | no-signal |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | I'm glad you're okay, I am not sure I am not. I am not as... | 不共情 | tmpl-dup-clause |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | I am sorry, I am... I have to, or I just... I have to go ... | 不共情 | tmpl-prefix |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | I am sorry, I am... I have to go to your bed? I am not su... | 不共情 | tmpl-dup-clause |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I am a bit of an air, but I am not a bad person. I am not... | 不共情 | no-signal |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | I am sorry to hear that. My heart is not a bad thing. I a... | 不共情 | template-repeat |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | I'm sorry, I'm sorry. I just didn't mean to get you. I ju... | 不共情 | tmpl-family:sorry |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | I am a bit of pain and I am not a bad person. I am not su... | 不共情 | no-signal |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | *He looks up at you with a smile on his face.* *He looks ... | 不共情 | fragmented |
| empathy_val_000013 | positive | Hello | I am a bit of pain and I want to see my friends. I want t... | 不共情 | no-signal |
| empathy_val_000014 | positive | Hi, how are you? | I am trying to find out what my heart is. I am not as in ... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | *I look at you, my voice and you are in a better than the... | 不共情 | tmpl-dup-clause+noecho |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh my... I'm sorry, I'm sorry. I'm sorry. I just just... ... | 不共情 | tmpl-family:sorry |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | I am sorry to hear that. My heart is not a bad thing. I a... | 不共情 | template-repeat |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | I am sorry to hear that, I'm sorry, I'm sorry. I just jus... | 不共情 | tmpl-family:sorry |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, you're so nice! You're so nice! You're so nice! You'r... | 不共情 | tmpl-dup-clause+noecho |
| empathy_val_000020 | sad | Im sorry to hear that. I have never had a dog. What was y... | I did not, I was just a little too much. I was just too s... | 共情 | kw:1 |
| empathy_val_000021 | sad | The dog was there with my throughout my life. He saw me t... | Oh, I'm sorry! I'm sorry! I'm sorry! I'm sorry, I'm sorry... | 不共情 | tmpl-family:sorry+noecho |
| empathy_val_000022 | others | hello | I am sorry to hear that. My heart is not a bad thing. I a... | 不共情 | template-repeat |
| empathy_val_000023 | others | Hello How are you and what is your story chat about today? | I am a bit of an air, but I am not a bad person. I am not... | 不共情 | no-signal |
| empathy_val_000024 | others | I locked my keys in my car about a week ago. It was 95 de... | Oh, you're so nice! You're so nice! You're so nice! You'r... | 不共情 | tmpl-family:sorry+noecho |
| empathy_val_000025 | others | OMG wow.... i hope you got it open quick! | I'm sorry, I'm sorry, I'm sorry. I just just didn't mean ... | 不共情 | tmpl-family:sorry |
| empathy_val_000026 | fear | Hello | I am a bit of pain and I want to see my friends. I want t... | 不共情 | no-signal |
| empathy_val_000027 | fear | Hi, a few months ago, my mother found some stray dogs tha... | I would like to see how you could be with her, but you ar... | 共情 | kw:1 |
| empathy_val_000028 | fear | Oh no im so sorry to hear that :/ Thats good that you too... | I'm the man who had my best friend. I am not my best frie... | 不共情 | no-signal |
| empathy_val_000029 | positive | I wanted to let you know recently i saw a younger man hel... | I can hear your people's voice and they are not trying to... | 不共情 | no-signal |
