# CP5 后段（阶段三）技术审查报告（评审A）

> 任务来源：阶段对话表 #REAL-073（PD 指令）RA 分工
> 审核对象：`scripts/build_dpo_pairs.py` + `scripts/sft_role.py` + `scripts/prepare_role_data.py`
> 审核日期：2026-08-20
> 审核人：评审A（RA）
> 对应交流：#RA-009

## 一、审核结论摘要

| 对象 | 结论 |
|------|------|
| `sft_role.py`（角色 SFT 脚本） | ✅ 通过 |
| `build_dpo_pairs.py`（DPO 偏好对构建） | ⚠️ 有条件通过（Q-P1-023） |
| persona 多样性可被 MoE 路由学到 | ⚠️ 理论可行，需实证验证 |

## 二、sft_role.py 审查（通过）

- **lr=1e-5**：100 条数据防过拟合，合理。
- **response-only loss**：仅 response 部分计 loss（`labels` 对 persona+prompt 填 -100），正确。
- **use_rag=False**：聚焦 persona 风格学习，与共情 SFT 一致，合理。
- **从 memora_sft.pt 初始化**：继续训练不从头，符合「打破模板化」目标。
- **右填充**：pad 在序列末尾，SSM 左→右扫描不污染真实 token 状态，训练安全。

## 三、build_dpo_pairs.py 审查（有条件通过）

缺陷分类逻辑正确：四类缺陷（模板化共情 / 高频开头 / 破折号滥用 / 讨好型人设）共 15 句
模板轮询分配，100 对均匀覆盖。

**Q-P1-023（中）**：rejected 从固定模板池抽取、与 prompt 语义脱节，DPO 可能只学会规避
这 15 个固定句式而非泛化「去 AI 味」。建议后续用模型对同一 prompt 生成的模板化回复
作 rejected 增强。

**提示**：`persona`/`role_name` 为独立字段，后续 DPO 训练脚本须复用
`sft_role.PERSONA_TEMPLATE` 拼接，否则偏好信号失真。

## 四、persona 可学习性评估（MoE 路由层）

- **理论可行**：MoE 路由基于含 persona 信息的隐藏状态（persona 经 SSM 状态传递），
  可学到「不同 persona → 不同专家激活」。
- **数据支持**：20 角色 persona 差异显著（毒舌 / 温柔 / 书呆子 / 占卜师等 token 分布差异明显），
  利于路由分化。
- **风险**：
  1. persona 信息经 SSM 衰减，生成后期可能「忘记」persona；
  2. 部分 persona 相近（温柔 / 治愈 / 忠犬；高冷总裁 / 高冷女王 / 冷面剑客）
     可能形成聚类或路由混淆。
- **验证方案**：训练后按 persona 分组统计各专家激活频率，观察是否形成 persona 特异
  激活模式，并观察激活分布随时间步变化（验证 SSM 衰减影响）。

## 五、待办

1. Q-P1-023 待 PA 增强 DPO 偏好对（prompt 相关 rejected）。
2. PA 角色 SFT 训练后提交专家激活分布分析，验证 persona 可学习性。
3. 提醒 PD 补登 Q-P1-022 入问题单总表（#REAL-070 已登记但总表未见）。
