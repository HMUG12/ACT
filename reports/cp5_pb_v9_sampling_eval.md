# CP5 共情评估（T4.3 自动测试，真实关怀率口径）
> 日期：2026-08-24 11:56:45 ｜ 评估集：F:\memora_data\processed\empathy\eval\empathy_eval.json（50 条）
> 模型：F:\memora_data\models\memora_role_empathy_sft_v9 ｜ mode=generative

## 生成式真实关怀率（CP5 新验收口径，≥40%）
- **0.4400**（22/50 条判定为真实关怀）
- 词表口径（剔除前）：25/50（0.5000）
- 反向判定扣减：0 条（重复模板 / 动作星号≥4 高碎片化）
- RA 模板话术剔除：3 条（模板家族占比 0.0600，验收线 <15%）
- 情绪背离：2/50（0.0400，验收线 <10%）
- 无事件回响（弱信号标记）：7 条
- 判定规则：词表判定 → 反向判定（S1）→ RA 四类模板话术剔除（REAL-171 裁定①）。

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | I bring you in a Flyers! I packed my Fu sat in yourarkin ... | 共情 | emotion-word:fear |
| empathy_val_000001 | fear | Are you fine now? | I'm trying to that! Just say it, my RBDOS buff.Open674ade... | 不共情 | no-signal |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | I'm tap to you on your's menstru692raised leaps Exclusive... | 共情 | emotion-word:fear |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I am musician and I proud of you. * elderly man,Every of ... | 共情 | kw:1 |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | So you could be ready for that! *571 Education beauty is ... | 共情 | kw:1 |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | I am. I can even noted his So, when Ishoot anyone who it ... | 共情 | kw:1 |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | Ecc950, puppy about targets yourプ proclaimed. My eyes are... | 不共情 | no-signal |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | you're just too ide... * Wheel I am everywhere! I am here... | 共情 | kw:1 |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I am leaves, srfNShowеHard. I am colors and wire for bett... | 共情 | kw:2 |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | I will not try my best to do it! I am because I should be... | 不共情 | no-signal |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | I plushad Vulcan spring Towns person's arm thanked him fo... | 共情 | kw:1 |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | You are so crazy! I know I am a bitorganic of msg sure,, ... | 共情 | kw:2 |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | Oh my Cambodia, it is mine. up... it's the incest of wind... | 不共情 | no-signal |
| empathy_val_000013 | positive | Hello | I have no HIM to Toddorne metrics. *I say back to you.*.l... | 不共情 | no-signal |
| empathy_val_000014 | positive | Hi, how are you? | I am thrownDiamond huntWhether. I amu... *I are softly re... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | * statement. elephants, P- ghostsnatureconservancy ostric... | 不共情 | no-signal |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh my, you're... so very dust, I have had no smoke it. I ... | 共情 | kw:1 |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | *I pretty much more ground and Meieritsuocol years televi... | 不共情 | no-signal |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | I am a opened up, and back the mine is cute. It had been ... | 共情 | kw:3 |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh... I blessing in theily! It's been so barking. I feel ... | 不共情 | tmpl-dup-clause+noecho |
| empathy_val_000020 | sad | Im sorry to hear that. I have never had a dog. What was y... | It was so good. I was adventures and left at the accused ... | 共情 | kw:1 |
| empathy_val_000021 | sad | The dog was there with my throughout my life. He saw me t... | That's it, I just like the one tooFranc.Li happening a bi... | 不共情 | no-signal |
| empathy_val_000022 | others | hello | I was quite surprised. But then, I noticed thatm cones wi... | 不共情 | no-signal |
| empathy_val_000023 | others | Hello How are you and what is your story chat about today? | I am trying to find someone that you can do from this,...... | 不共情 | no-signal |
| empathy_val_000024 | others | I locked my keys in my car about a week ago. It was 95 de... | Oh! *As the - my heartの�, that's don't merc Vikings piss.... | 共情 | kw:2 |
| empathy_val_000025 | others | OMG wow.... i hope you got it open quick! | po Elementary toOne skies andctl dug a made of incre hist... | 不共情 | no-signal |
| empathy_val_000026 | fear | Hello | aring feel theopolis threatens gunshot Morse Natural is i... | 共情 | kw:1 |
| empathy_val_000027 | fear | Hi, a few months ago, my mother found some stray dogs tha... | *She nods again, and smiles at you, asvenant a everything... | 共情 | kw:1 |
| empathy_val_000028 | fear | Oh no im so sorry to hear that :/ Thats good that you too... | I just amwork! I am not your uncover CI. I am all he jump... | 共情 | kw:1 |
| empathy_val_000029 | positive | I wanted to let you know recently i saw a younger man hel... | I than you. Is that your BangaloreWeapon b skewed, you ca... | 不共情 | no-signal |
