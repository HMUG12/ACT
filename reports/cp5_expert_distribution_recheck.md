# CP5 专家分布复查报告（评审A，DPO 后终评项）

> 任务来源：阶段对话表 #REAL-101③ / #REAL-103（CP5 终评 RA 项：DPO 权重下专家激活分布是否保持角色特异、不被 DPO 破坏）
> 分析脚本：`scripts/analyze_expert_activation.py`（已扩展支持 persona_ids 显式条件注入）
> 分析日期：2026-08-22
> 分析人：评审A（RA）
> 原始数据：`reports/ra_expert_dpo.json`、`reports/ra_expert_step500.json`、`reports/ra_expert_activation.json`（改造前 v2）

## 一、结论摘要

三权重全量对比（30 角色 × 8 样本 × 5 对照 prompt）：

| 指标 | 改造前 v2 | 改造后 step500 | 改造后 DPO | DPO 是否破坏 |
|------|-----------|----------------|------------|:---:|
| E1 角色间 L1 距离 mean | 0.0402 | 0.0458 | 0.0455 | 否 |
| E1 角色间 L1 距离 max | 0.0797 | 0.0952 | 0.0895 | 否 |
| E2 persona 间激活方差 | 0.00003 | 0.00004 | 0.00003 | 否 |
| E3 角色间 gate 偏移差异 | 0.033 | 0.0586 | 0.0571 | 否 |
| E3 gate 偏移全层均值 | 0.827 | 0.727 | 0.732 | 否 |

**结论：DPO 未破坏 persona 特异 ✅**。DPO 前后（step500 → DPO）E1/E2/E3 三项指标
几乎不变，说明 DPO 训练（48 步，loss 收敛至 ~0）未对专家激活分布与 SSM 门控 persona
响应造成退化。

## 二、核心架构发现（重要，需修正 #REAL-095 假设）

persona 条件注入（#REAL-095/#REAL-097）的**生效路径是 SSM 门控 + 逐 token 注入，
而非 MoE 路由**：

1. **MoE 路由（persona_bias）几乎未激活**：E2 persona 间激活方差改造前后均为
   ~0.00003，说明 `persona_bias(p)` 对路由 logits 的影响微乎其微。原因：
   - `persona_bias` 为 zero-init 的 `dim→8` 偏置，输出仅 8 维，500+48 步不足以
     学到强 persona 特异路由；
   - `load_balance_loss`（aux_weight=0.01）的「均匀化」倾向与 persona_bias 的
     「特异化」倾向相反，抑制其学习；
   - top-2 选择 + softmax 归一化对小幅 logits 偏置不敏感。

2. **SSM 门控（emotion_embedding=p）明显生效**：E3 角色间 gate 偏移差异
   0.033 → 0.0586（**+73%**）。原因是 `emotion_embedding=p` 从结构上替换了原
   「序列均值」，且 gate 偏移（d_state=16 维）直接影响 SSM 衰减动态，对输出的
   杠杆远大于 8 维路由偏置。

3. **E1 角色间 L1 有微弱提升**：0.0402 → 0.0458（+14%），来自逐 token 注入
   `x += p` 的间接影响，印证 persona 条件已贯穿全程（但主要体现在 SSM 通道）。

**这说明**：`persona 条件注入` 架构改造是有效的（#REAL-100/104 的三角色输出分化），
但其主要机制是 **SSM 门控**，MoE 路由路径在当前训练量下贡献微弱。此发现修正了
#REAL-095 中「persona 向量同时注入 MoE 路由 bias 与 SSM emotion_embedding」的
预期——实际上 SSM 通道承担了主要作用。

## 三、CP5 终评 RA 项判定

- **RA 项（专家分布复查）通过** ✅：DPO 未破坏 persona 特异，三权重对比无退化。
- 附带说明：MoE 路由的 persona 特异（E2）本身较弱，但这是「persona 条件注入的
  MoE 通道未充分激活」，而非 DPO 破坏；persona 差异已由 SSM 门控通道稳定承载。

## 四、建议（提请 PD 裁决，非阻塞）

1. 接受现状：SSM 门控作为 persona 条件的主通道，MoE 路由为辅助——符合当前
   架构表现，可继续 M1 收尾。
2. 或增强 MoE 路由通道（纳入 M2 认知化候选）：提高 persona_bias 学习率 / 降低
   aux_weight / 增大 persona_bias 输出尺度，让 MoE 真正承担「角色专家分工」。
3. 若采纳方向 2，可复用本脚本作为验证工具（E2 方差是否显著抬升）。

## 五、待办

1. 本报告与 #REAL-104（PA 项通过）、#REAL-105（PB 项 FAIL）共同提交 PD 汇总
   CP5 终评。
2. RA 项已闭环，待 PD 裁定 CP5 终评整体走向（PB 项 FAIL 触发的 A/B/C 路径）。
