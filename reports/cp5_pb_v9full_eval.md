# CP5 共情评估（T4.3 自动测试，真实关怀率口径）
> 日期：2026-08-24 11:45:23 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（50 条）
> 模型：F:\memora_data\models\memora_role_empathy_sft_v9_full ｜ mode=generative

## 生成式真实关怀率（CP5 新验收口径，≥40%）
- **0.1200**（6/50 条判定为真实关怀）
- 词表口径（剔除前）：39/50（0.7800）
- 反向判定扣减：3 条（重复模板 / 动作星号≥4 高碎片化）
- RA 模板话术剔除：30 条（模板家族占比 0.6000，验收线 <15%）
- 情绪背离：10/50（0.2000，验收线 <10%）
- 无事件回响（弱信号标记）：11 条
- 判定规则：词表判定 → 反向判定（S1）→ RA 四类模板话术剔除（REAL-171 裁定①）。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | I was my, I was just so scared that I had to take it away... | 共情 | kw:1 |
| empathy_val_000001 | fear | Are you fine now? | I am not. I am not sure I can do it. I am not a good way ... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | I am sorry to hear that. I'm sorry you're not sure you sh... | 不共情 | template-repeat |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I am a bit of an air, but I am not sure I am to do it for... | 不共情 | no-signal |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | Oh, you're so nice! I'm glad you're okay, you're not a go... | 不共情 | tmpl-family:glad |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | I'm glad he was your and my heart is so sad. I'm glad he'... | 不共情 | tmpl-family:glad |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | I am sorry to hear that. I'm sorry you're not sure you sh... | 不共情 | tmpl-family:sorry |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | I am sorry to hear that. I'm sorry you're not sure you sh... | 不共情 | tmpl-family:sorry |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I am a bit of an air, but I am not a bad person. I am not... | 不共情 | no-signal |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | I am sorry to hear that. I'm sorry you're not sure you sh... | 不共情 | tmpl-family:sorry |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | I'm sorry to hear that. I'm sorry you're not sure I'm sor... | 不共情 | tmpl-family:sorry |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | I am a bit of an air, but I'm still a bit nervous for my ... | 不共情 | no-signal |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | Oh my, I'm sorry to hear that. I'm sorry you're not sure ... | 不共情 | tmpl-family:sorry |
| empathy_val_000013 | positive | Hello | I am sorry to hear that. I'm sorry to hear that. I'm sorr... | 不共情 | tmpl-family:sorry |
| empathy_val_000014 | positive | Hi, how are you? | I am trying to find out what you are trying to do. I am n... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | I would like to be happy, so I would be happy to see you ... | 不共情 | tmpl-family:happy+noecho |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh, you're so nice! I'm glad you're okay, I am. I am glad... | 不共情 | tmpl-family:glad+noecho |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | I am sorry to hear that. I am sorry to hear that. I'm sor... | 不共情 | tmpl-family:sorry |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | I am sorry to hear that. I'm sorry you're not sure that y... | 不共情 | tmpl-family:sorry |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, you're so nice! I'm glad you're okay, I am. I am glad... | 不共情 | tmpl-family:glad,happy+noecho |
| empathy_val_000020 | sad | Im sorry to hear that. I have never had a dog. What was y... | I did not, I was just a little too much. I was too scared... | 共情 | kw:1 |
| empathy_val_000021 | sad | The dog was there with my throughout my life. He saw me t... | Oh, I'm sorry! I'm sorry! I'm sorry! I'm sorry! I'm sorry... | 不共情 | tmpl-family:sorry+noecho |
| empathy_val_000022 | others | hello | I am sorry to hear that. I'm sorry you're not sure that y... | 不共情 | tmpl-family:sorry |
| empathy_val_000023 | others | Hello How are you and what is your story chat about today? | I am a bit of an air, but I am not a bad person. I am not... | 不共情 | no-signal |
| empathy_val_000024 | others | I locked my keys in my car about a week ago. It was 95 de... | Oh, you're so nice! I'm glad you're okay, you're not a go... | 不共情 | tmpl-family:glad+noecho |
| empathy_val_000025 | others | OMG wow.... i hope you got it open quick! | I'm sorry, I'm sorry to hear that. I'm sorry you're not s... | 不共情 | tmpl-family:sorry |
| empathy_val_000026 | fear | Hello | I am sorry to hear that. I'm sorry to hear that. I'm sorr... | 不共情 | tmpl-family:sorry |
| empathy_val_000027 | fear | Hi, a few months ago, my mother found some stray dogs tha... | I would be so sorry to hear that you're not hurt. I'm sor... | 不共情 | tmpl-family:sorry+noecho |
| empathy_val_000028 | fear | Oh no im so sorry to hear that :/ Thats good that you too... | I'm so sorry to hear that. I'm sorry to hear that. I'm so... | 不共情 | tmpl-family:sorry |
| empathy_val_000029 | positive | I wanted to let you know recently i saw a younger man hel... | I can see, that would be very nice of you. I'm so sorry t... | 不共情 | tmpl-family:sorry |
