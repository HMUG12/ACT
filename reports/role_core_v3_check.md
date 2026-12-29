# 角色数据质量检查报告（REAL-070 b）
> 日期：2026-08-21 10:55:38 ｜ 数据：F:\memora_data\processed\role\role_core_v3.json
> 检查项：schema 合规 / 规模 / 去重 / 长度分布 / 缺失

## 结果
- 条数：900（20 角色 × 5 轮）
- schema 违规：0/900
- 同角色内重复 prompt：0；重复 id：0；重复 text：0
- 跨角色共享 prompt 场景（角色区分度设计）：2 组 ['I want you to swallow me whole and alive.', 'Why?']
- prompt 长度：min=4 mean=89.8 max=392；response 长度：min=13 mean=313.5 max=590；超 300 字符：481 条
- 空 prompt：0；空 response：0；缺 persona：0；缺 role：0

**判定：PASS**（CP5 角色 SFT 数据前置条件）
