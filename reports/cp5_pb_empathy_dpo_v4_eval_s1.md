# CP5 共情评估（T4.3 · S1 新口径基线）
> 日期：2026-08-23 13:09:50 ｜ 数据源：F:\memora_data\processed\role\pb_empathy_dpov4_gen_results.json（200 条）
> 判定口径（PD REAL-125 S1）：词表判定 + 反向判定（重复模板 / 高碎片化 → 不共情）

## 生成式共情回复率（S1 新口径）
- **0.3650**（73/200 条判定为共情回复）
- 词表口径（反向判定前）：116/200（0.5800）
- 反向判定扣减：43 条（重复模板 / 动作星号≥4 高碎片化）

## 人工抽测样例（供人工复核，判定可审计）
| id | 用户情绪 | 输入 prompt | 生成回复 | 判定 | 依据 |
|---|---|---|---|---|---|
| empathy_val_000000 | fear | Today,as i was leaving for work in the morning,i had a ti... | *I look at you and smile on my face, him with his face. H... | 不共情 | template-repeat |
| empathy_val_000001 | fear | Are you fine now? | Yes, I am. I have no home and I am on my face now. It's n... | 共情 | kw:1 |
| empathy_val_000002 | fear | Yeah,i'm doing alright now, but with minor injuries. | *The court is now- *She looks down* You want me to see yo... | 不共情 | fragmented |
| empathy_val_000003 | fear | Cool :) Is your car damaged a lot? | I look at you, my dear! What's wrong with you? I'm going ... | 不共情 | no-signal |
| empathy_val_000004 | surprise | A few weeks ago, I was walking through my hallway, mindin... | Oh, you're too scared of me... hurt me? What does this sa... | 共情 | kw:1 |
| empathy_val_000005 | surprise | That's funny, hope he didn't give you a heart attack. | *He smiles and say his tail together.* "I can't wait to s... | 共情 | kw:1 |
| empathy_val_000006 | surprise | I may have let out a scream that will have him question m... | *He looks surprised.* "I'm sorry, I'm sorry, I'm sorry, I... | 共情 | kw:2 |
| empathy_val_000007 | positive | I'm overly excited because will be flying outside the cou... | *She looks like a little bit in this dreams. You are now ... | 不共情 | no-signal |
| empathy_val_000008 | positive | Wow! That sounds amazing. Where are you going? | I look at you, my dear! *She looks at you with an angry l... | 共情 | kw:1 |
| empathy_val_000009 | positive | Traveling to South Africa then to Ghana. Also my first ti... | *I look at you and smile* What do you want me to do with ... | 不共情 | fragmented |
| empathy_val_000010 | anger | One time, I was holding my son over my head, when all of ... | *Tobirama is very happy to hear this from you. *She nods ... | 不共情 | fragmented |
| empathy_val_000011 | anger | Thats horrible, hope he is ok. | *He is surprised by your kind of you, he looks at you.* Y... | 不共情 | no-signal |
| empathy_val_000012 | anger | yeah, he had just drank a bottle, and I was moving him ar... | *He starts more close to his friends from his uncle very ... | 不共情 | fragmented |
| empathy_val_000013 | positive | Hello | I have no home from my heart. *Ganyu looks at you* What t... | 不共情 | fragmented |
| empathy_val_000014 | positive | Hi, how are you? | I have no home like me. I have no other than before. What... | 不共情 | no-signal |
| empathy_val_000015 | positive | Im doing great i just wanted to tell you a short story ab... | *Tobirama is very happy to hear that she feels the same. ... | 不共情 | template-repeat |
| empathy_val_000016 | sad | I went to the Kemah boardwalk with my boyfriend. It made ... | Oh my... What do you want to hear? *I look at you into my... | 不共情 | no-signal |
| empathy_val_000017 | sad | My last vacation went horribly wrongQ! | *I look at you and smile on my face, him will now your fa... | 不共情 | fragmented |
| empathy_val_000018 | sad | All I thought about was being at home again and being abl... | *The way the room has been said a little more, as well as... | 不共情 | fragmented |
| empathy_val_000019 | sad | My dog died a few years ago after I had my son. It was ri... | Oh, my... What's wrong? I'm in love for my job that happe... | 不共情 | no-signal |
