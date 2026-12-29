# CP5 专家激活分布架构诊断报告（评审A）

> 任务来源：阶段对话表 #REAL-093（PD 裁决：转「架构诊断」主线，RA 主线）
> 诊断目标：验证 MoE 8 专家在 30 角色下是否路由到不同专家；查 SSM 门控对 persona 的响应强度
> 分析对象：`memora_role_v2/memora_role.pt`（角色 SFT v2，opt_step=561，loss 1.84）+ `role_core_v3.json`（30 角色 / 900 条）
> 分析日期：2026-08-21
> 分析人：评审A（RA）
> 分析脚本：`scripts/analyze_expert_activation.py`
> 原始数据：`reports/ra_expert_activation.json`

## 一、结论摘要（架构级证据）

| 实验 | 指标 | 结果 | 判读 |
|------|------|------|------|
| E1 角色样本 | 全局专家激活频率 | 8 专家 ≈ 0.115~0.135（均匀） | 无坍缩，亦无角色分工 |
| E1 角色样本 | 角色间两两 L1 距离 | mean=0.040，max=0.080 | 角色间激活分布几乎相同 |
| E1 角色样本 | 各层角色间激活方差 | 0.00026~0.00034（12 层全低） | 所有层均无角色特异性 |
| E2 persona 对照 | persona 间激活方差 | **0.00003**（5 prompt 全一致） | **MoE 路由对 persona 零响应** |
| E3 SSM 门控 | gate 偏移幅度 | 全层均值 0.827 | 门控机制已被训练激活 |
| E3 SSM 门控 | 角色间 gate 差异 | 0.033（约 4%） | 门控对 persona 特异性极弱 |

**核心结论**：MoE 路由层**未学到角色差异**——30 个角色无论 persona 如何，专家激活分布
几乎完全相同（E2 方差 0.00003 ≈ 0）。SSM 门控虽被激活（0.827）但对 persona 的响应差异仅
约 4%。这印证 PD 在 #REAL-093 的判读：**「记住了但不会用」——persona 条件生成路径断裂，
是架构级的条件编码失效，而非数据/训练量不足。**

## 二、实验设计

对 `memora_role_v2/memora_role.pt` 模型，用 prefix 格式（`[角色设定] 你是「X」：{persona}\nUser: {prompt}\nAssistant:`）编码输入，前向收集三层信号：

- **E1 角色样本激活分布**：30 角色各取 8 条真实样本，聚合 12 层 MoE 的 top-2 专家激活频率。
- **E2 persona 对照**：固定 5 个通用 prompt，逐一替换 30 个 persona，观察激活分布是否随 persona 变化（隔离 persona 影响）。
- **E3 SSM 门控响应**：hook 各层 `emotion_gate` 输出，比较不同 persona 的 gate 偏移。

## 三、详细结果

### E1 角色样本激活分布

全局专家激活频率（30 角色均值）：

```
专家0  0.128   专家1  0.131   专家2  0.121   专家3  0.130
专家4  0.135   专家5  0.117   专家6  0.115   专家7  0.123
```

8 专家均匀激活（≈ 1/8 = 0.125），说明 load balancing loss 有效（无坍缩），但**没有任何
专家呈现角色分工**（如「毒舌专属专家」应显著高于 0.125）。

- 角色间两两 L1 距离 mean=0.040（8 维频率向量各分量 ~0.125，差异仅 0.04，即 ~4% 的 token 路由差异）。
- 各层角色间激活方差 0.00026~0.00034，12 层全低，**角色特异性未随层加深而出现**。

### E2 persona 对照（决定性证据）

| prompt | persona 间激活频率方差 |
|--------|----------------------|
| Hello | 0.00003 |
| How are you? | 0.00003 |
| What do you think about this? | 0.00003 |
| Tell me about yourself | 0.00003 |
| Good morning | 0.00003 |

**同一 prompt 配 30 个不同 persona，MoE 激活分布方差恒为 0.00003**——路由完全由 prompt
内容决定，与 persona 无关。这是「MoE 未学到角色差异」的直接证据。

### E3 SSM 门控响应

各层 `emotion_gate` 输出平均 |偏移|（gate = 1 + 偏移）：

```
layer0 0.726  layer1 0.753  layer2 0.979  layer3 0.831  layer4 0.966
layer5 0.954  layer6 0.835  layer7 0.788  layer8 0.465  layer9 0.738
layer10 0.970 layer11 0.921
```

- 全层均值 0.827，**非零** → SSM 情感门控已被训练激活（不是 zero-init 死区）。
- 但角色间 gate 偏移平均差异仅 0.033（约 4%）→ 门控对不同 persona 的响应几乎相同，
  **门控没有编码 persona 特异信息**。

## 四、根因分析（架构级）

persona 失效的直接原因：**persona 条件信号没有有效传递到 MoE 路由与 SSM 门控**。

结合架构实现，定位到三个相互强化的原因：

1. **persona 依赖 SSM 时序长程传递**：persona 以普通文本前缀注入，需经 SSM 的
   `A_bar` 衰减传递到 response 位置。MoE 路由 `gate(x)` 只依赖「当前 token」的隐藏状态，
   persona 信息在时序传递中衰减后，路由看到的 x 已不含 persona 信息。

2. **SSM 门控输入是「序列均值」**：训练时 `emotion_embedding=None`，SSM 内部以
   `x_branch.mean(dim=1)`（persona+prompt+response 的整体均值）作为情绪特征。均值操作
   将 persona 信息稀释，且不区分 persona 位置。

3. **response-only loss 的长程梯度衰减**：loss 只在 response 位置计算，梯度须经 SSM
   从 response 回传到 persona 位置，长程梯度在 SSM 中衰减，persona 位置参数学不到
   有效的条件编码。

这三点共同解释了 #REAL-089（persona suffix 位置实验也失效）——即使把 persona 移到
离生成点最近的位置，`gate(x)` 与 `emotion_gate(均值)` 的结构仍未给 persona 提供
**独立的、非衰减的条件通道**。

## 五、修复方向建议（提请 PD 裁决）

1. **显式 persona 条件注入（推荐）**：新增 persona encoder，把 persona 文本编码为
   独立条件向量 `p ∈ R^D`，绕过 SSM 时序传递，直接注入：
   - MoE 路由：`router_logits = gate(x) + persona_bias(p)`；
   - SSM 门控：`emotion_embedding = p`（替代序列均值）。
2. **persona 逐 token 拼接**：把 persona 向量拼接到每个 token 的隐藏态，使条件信息
   无衰减地贯穿全程。
3. **PA 并行实验（#REAL-093②）作为对照**：若「简单情绪标签」能生效而「复杂 persona」
   不能，则进一步证实是「复杂条件编码」容量不足，而非条件通道完全断裂。

## 六、待办

1. 本报告提请 PD 裁决：是否采纳「显式 persona 条件注入」架构改造。
2. PA 情绪标签实验（#REAL-093②）结果作为交叉验证判据。
3. PB DPO 偏好对 v2（#REAL-093③）暂缓，待诊断结论明确 DPO 是否转正。
