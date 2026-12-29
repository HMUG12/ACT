# Memora CP2 联合冒烟测试报告（PA 部分）

> 执行人：程序员A（PA）
> 日期：2026-08-15
> 任务：T2.1 MoE 路由层 + T2.2 SSM 记忆层 实现与验证

---

## 1. 结论

| 验证项 | 目标 | 实测 | 结果 |
|---|---|---|---|
| MoE 专家分工 | 8 专家 / 激活 2 / 角色+知识+情感 | 3 角色 + 3 知识 + 2 情感，top-2 激活 | ✅ |
| MoE 负载均衡 | 防专家坍缩 | load balancing loss = 1.036 | ✅ |
| SSM 情感门控 | 情绪调制记忆 | zero-init 中性 + 通路连通（差异 0.0192） | ✅ |
| 拼接 | MoE → SSM 维度对齐 1024 | 端到端前向+反向通过 | ✅ |
| 参数量 | 轻量 | MoE 14.16M + SSM 4.28M = 18.44M | ✅ |

**结论：CP2 的 PA 模块（MoE + SSM）实现完成，联合冒烟测试通过。**

---

## 2. T2.1 MoE 路由层

- 文件：`src/memora/moe.py`
- 8 个专家，功能分工：3 角色 + 3 知识 + 2 情感
- 每 token 仅激活 top-2 专家（softmax → topk → 权重归一化）
- SwiGLU 专家 FFN（expert_hidden_dim=512）
- 共享专家（DeepSeek-V2 风格，始终激活）
- 负载均衡损失（Switch-Transformer 风格，防专家坍缩）
- 参数量：14.16M

## 3. T2.2 SSM 记忆层

- 文件：`src/memora/ssm.py`
- Mamba 风格选择性状态空间（S6），d_state=16 / dt_rank=8
- 情感门控：情绪特征 → 状态衰减调制因子（中性=1，zero-init 尾层）
- 循环实现（MVP 清晰优先；生产可替换 CUDA selective scan kernel）
- 参数量：4.28M

## 4. 联合冒烟测试

- 脚本：`scripts/cp2_smoke_test.py`
- 拼接：MoE 输出 → SSM 输入，维度对齐 1024
- 端到端 loss = 0.0101（含负载均衡损失项）
- MoE gate 梯度正常、SSM A_log 梯度正常（无 NaN）

---

## 5. 复现方式

```bash
# MoE 单模块冒烟
python src/memora/moe.py

# SSM 单模块冒烟
python src/memora/ssm.py

# MoE + SSM 联合冒烟
python scripts/cp2_smoke_test.py
```

---

## 6. 已知说明

1. 情感门控采用 zero-init：训练初始 gate=1（中性），不干扰标准 SSM 行为。
2. SSM 循环实现对短序列（冒烟）足够；长序列训练前需替换为 CUDA selective scan 或 `mamba-ssm` 内核。
3. 第三层 RAG 集成由 PB 负责，待其完成后进行三模块串联（T2.4）。
