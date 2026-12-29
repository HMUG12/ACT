# CP5 终评 · PB 共情评估交叉验证报告（DPO 权重）

> 日期：2026-08-22 ｜ 执行：程序员B ｜ 命令：#REAL-103 CP5 终评（PB 项）
> 命令原文：`eval_empathy.py --ckpt-dir memora_role_dpo --mode both --limit 200`
> 权重：`F:\memora_data\models\memora_role_dpo\memora_role_dpo.pt`（opt_step=48，DPO 后）

## 1. 评估结果

| 口径 | DPO 权重（本次） | SFT 基线（CP5 复核，同长分组 500 条） | 变化 |
|---|---|---|---|
| **共情回复率（生成式，CP5 验收口径）** | **0.3050（61/200）** | 0.7300（365/500） | **↓ 42.5pp** |
| 标签似然-细类（26 类） | 0.0600 | — | 极低 |
| 标签似然-粗类（6 类） | 0.1300 | — | 极低 |

- 判定分布：`no-signal 139 / kw:1 42 / kw:2 15 / emotion-word:surpris 2 / kw:3 2`
- 大多数回复（139/200）无共情关键词也无可辨识情绪回应 → 答非所问。

## 2. 结论：未通过（30.5% < 60% 验收线）

CP5 终评 PB 项 **FAIL**。DPO 虽达成去 AI 味目标（PA 项 A1-A4 全过：A2 90.8%→0、A1 降 89%），
但共情任务域发生显著回退，触发 #REAL-103 判定标准的「回退」分支。

## 3. 根因分析（关键）

1. **任务域错配（灾难性遗忘）**：DPO 训练数据为 PIPPA 角色扮演（chosen=角色化回复，
   含大量 `*动作叙事*`），模型被推向「角色化动作叙事」风格；对共情评估集
   （EmpatheticDialogues 开放式情感对话，无 persona 注入）产生**答非所问**——
   典型输出如 `*I look at you, with a smile...*`、`*He looks at the dog's face...*`。
2. **旧高分的来源被 DPO 去除**：SFT 基线 73% 的共情命中部分依赖模板化共情句
   （"I am so sorry to hear that" 命中 `sorry` 关键词）；DPO 去模板（A2→0）后，
   这类命中消失，而新学的角色化风格又不含共情词 → 共情率崩塌。
3. **情绪识别退化**：标签似然粗类 0.13（随机 1/6≈0.167 之下），说明 DPO 后模型
   对情绪标签的条件概率分布已近平坦（与 #REAL-092 top-p 乱码同源：条件路径弱化）。
4. 与 PA 项不矛盾：#REAL-104 的 A1-A4 复测在 **v3 角色 prompt** 上测（模型发挥正常），
   本项在 **共情 prompt** 上测（模型回退）——两口径各自真实，指向同一结论：
   DPO 让模型更「角色化」，代价是「共情/通用对话」能力被覆盖。

## 4. 待 PD 裁定（选项建议）

- A. **共情数据回补**：DPO 偏好对中混入 EmpatheticDialogues 共情对（chosen=人工共情
  回复，rejected=角色化跑偏输出），双域对抗防遗忘——改动最小，PB 可快速备料。
- B. **评估口径调整**：接受「角色模型角色化」定位，共情评估改在角色 persona 注入下
  进行（但需 PD 确认与 CP5 验收标准的兼容性）。
- C. **回退 step500 + 共情定向 SFT**：放弃 DPO 角色化收益，重新平衡。

数据文件：`F:\memora_data\processed\role\pb_empathy_gen_results.json`（200 条，可审计）
评估脚本：`scripts/eval_empathy.py`（--mode both 双口径）
