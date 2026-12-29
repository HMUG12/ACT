# CP5 角色语料扩充技术审查报告（评审A）

> 任务来源：阶段对话表 #REAL-080/081（PD 双轨并行令 + PB 语料扩充交付）
> 审核对象：`scripts/build_role_train_v2.py` + `role_train_v2.json`（1,592 条 / 374 角色）
> 审核日期：2026-08-20
> 审核人：评审A（RA）
> 对应交流：#RA-010

## 一、审核结论摘要

| 对象 | 结论 |
|------|------|
| `build_role_train_v2.py`（语料构建脚本） | ⚠️ 有条件通过（Q-P1-024） |
| `role_train_v2.json`（1,592 条角色语料） | ✅ 数据质量 PASS（PB 质检） |
| `sft_role.py` 配置重估（数据量 100→1,592） | ⚠️ lr=1e-5 可接受，建议对比 2e-5 |
| persona 多样性可被 MoE 路由学到 | ✅ 374 角色更有利，需处理长尾 |

## 二、build_role_train_v2.py 审查

整体正确：license 合规（PIPPA/OpenCharacter 均 apache-2.0）、质量治理完善
（任务指令黑名单 / 有害内容过滤 / 三类去重）、可复现（seed=42）、复用 data_schema 统一 schema。

**Q-P1-024（低）**：role_name 消歧（同名角色追加 persona 前缀，第 194 行）在去重
（第 187 行）之后执行，同名不同 persona 角色的相同 prompt 样本会被误删；消歧应移到
去重之前。

## 三、sft_role.py 配置重估

- **lr=1e-5**：数据量 100→1,592 后仍可接受（从 memora_sft.pt 初始化，保守防灾难性遗忘），
  建议 PA 管道验证训练时对比 2e-5 收敛速度。
- **max_seq=256**：43.7% response 超 300 字符，需监控截断率。

## 四、persona 多样性重估

- 374 角色（vs 原 20）更利于 MoE 路由学到 persona 特异专家激活。
- 长尾风险：多数角色仅 1-2 条样本；部分 persona 过长（统计仅截断 20 字符）。
- 建议：训练后专家激活分布分析按「样本数≥5 的角色」分组，避免长尾噪声。

## 五、待办（提请 PD 裁决）

1. Q-P1-024 待 PB 修复（消歧移到去重前，重跑 role_train_v2）——是否阻塞正式训练请 PD 裁决。
2. PA 正式训练用 role_train_v2.json 并监控截断率与过拟合。
3. 训后专家激活分布分析待 PA 提交（验证 persona 可学习性）。
