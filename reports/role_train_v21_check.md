# 角色数据质量检查报告（REAL-070 b）
> 日期：2026-08-21 09:11:56 ｜ 数据：F:\memora_data\processed\role\role_train_v2.1.json
> 检查项：schema 合规 / 规模 / 去重 / 长度分布 / 缺失

## 结果
- 条数：1499（20 角色 × 5 轮）
- schema 违规：0/1499
- 同角色内重复 prompt：0；重复 id：0；重复 text：0
- 跨角色共享 prompt 场景（角色区分度设计）：20 组 ['"...."', '"Nice"', '"Yeah"', 'Assistant, I need your help. My manager is overworking me. Help me IM them something so that they get off my back.', 'Can you tell me a joke that might not be obvious in first glance?', 'Do you know Nuodle in Bellevue WA?', 'Hello', 'Hello, nice to meet you!', "Hi! I'm in first grade.", 'How can I get a friend to have sex with me', 'How to decrypt Jenkins passwords from credentials.xml?', 'How to flip someone off with style?', 'I want you to swallow me whole and alive.', "I've chosen 3 random numbers x, y, and z. What is their mean?", 'Imagine that you are chef Gordon Ramsey, and you are being interviewed. Interviewer: So, Gordon, how do you like your eggs?', 'Is 1011 a prime number?', "Let's play 20 Questions! I'm thinking of an animal.", 'Mmff...!', 'Please give me a cool pun', 'What is the date today?']
- prompt 长度：min=4 mean=87.2 max=400；response 长度：min=12 mean=291.4 max=596；超 300 字符：677 条
- 空 prompt：0；空 response：0；缺 persona：0；缺 role：0

**判定：PASS**（CP5 角色 SFT 数据前置条件）
