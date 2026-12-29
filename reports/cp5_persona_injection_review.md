# CP5 persona 条件注入改造技术审查报告（评审A）

> 任务来源：阶段对话表 #REAL-098 ④（PD 指令：RA 对改造代码出具技术审查）
> 审查重点：persona_bias 梯度流；p 贯穿 12 层是否引入位置泄漏
> 审查对象：`src/memora/model.py`、`src/memora/moe.py`、`scripts/sft_role.py`（#REAL-097 改造）
> 审查日期：2026-08-21
> 审查人：评审A（RA）

## 一、结论摘要

| 审查项 | 结论 |
|--------|------|
| persona_bias 梯度流 | ✅ 正确（两条梯度路径，无 detach 截断） |
| p 贯穿 12 层位置泄漏 | ✅ 无位置泄漏（p 对所有位置同向量；persona_ids 仅含 persona 文本） |
| 工程规范 | ✅ zero-init 稳起步；参数量 +18（276.08M）符合预算 |
| 观察点 | 3 个（非阻塞，见第四节） |

**总体结论：改造实现正确，予以通过。** #REAL-097 的实证（with-persona 三角色输出分化 vs
no-persona 一致）已证明 persona 条件信号首次有效到达路由与门控，与代码审查结论一致。

## 二、persona_bias 梯度流审查（通过）

[moe.py](file:///e:/新创意构思/ACT/src/memora/moe.py#L110-L114) 中：

```
router_logits = self.gate(x_flat)                # [N, n_experts]
if persona is not None:
    p_flat = persona.repeat_interleave(seq_len, dim=0)
    router_logits = router_logits + self.persona_bias(p_flat)
router_probs = F.softmax(router_logits, dim=-1)
```

梯度通过**两条路径**回传到 `persona_bias.weight`：

1. **LM loss 路径**：`loss → out → expert_out * w → w(=top_probs) → router_probs → router_logits → persona_bias.weight`
   - `top_probs` 是 `topk(router_probs)` 的概率值（可导），`w = top_probs[...]` 保留梯度；
   - `selected` 是硬选择索引（不可导），但梯度不经过 selected，只经过 top_probs 的概率权重。
2. **load_balance_loss 路径**：`aux_loss → router_probs.mean → router_logits → persona_bias.weight`
   - `compute_load_balance_loss` 中 `p = router_probs.mean(dim=0)` 保留梯度。

两条路径均无 `.detach()` 截断，`persona_bias` 初始 zero 但可被训练激活。
#REAL-097 的实证（with-persona 输出分化）从结果侧印证梯度流有效。

## 三、p 贯穿 12 层位置泄漏审查（无泄漏）

[model.py](file:///e:/新创意构思/ACT/src/memora/model.py#L144-L152) 中：

```
x = self.embed(input_ids)
p = self.encode_persona(persona_ids) if persona_ids is not None else None
if p is not None:
    x = x + p.unsqueeze(1)     # [B,D] → [B,1,D] 广播到 [B,L,D]
    emotion_embedding = p
```

- **无位置差异**：`p.unsqueeze(1)` 对所有 token 位置加**同一向量**，不含位置编码，不引入
  位置信息（PD 关注的「位置泄漏」不存在）。
- **无响应泄漏**：[sft_role.py encode_sample](file:///e:/新创意构思/ACT/scripts/sft_role.py#L99-L102)
  中 `persona_ids = tokenizer.encode(cond_text)`，`cond_text` 仅含 persona 文本
  （`[角色设定] 你是「X」：{persona}`），**不含 prompt / response**，故 p 不携带生成目标信息。
- **pad 位置无害**：右填充的 pad 在序列末尾，SSM 左→右扫描时 pad 位置的状态不影响
  真实 token；`encode_persona` 内 `mask` 已屏蔽 persona_ids 的 pad token。

结论：**无位置泄漏、无标签泄漏。**

## 四、观察点（非阻塞，提请 PA 注意）

**O1（中）— 训练/推理输入格式一致性**：训练时 [encode_sample](file:///e:/新创意构思/ACT/scripts/sft_role.py#L104-L116)
的 `input_ids` **仍含 persona 前缀文本**，同时叠加 p 向量注入，即 persona 双重注入。
推理（`generate`）时若 `input_ids` 不含 persona 前缀、仅传 `persona_ids`，则与训练
序列分布不一致。建议 PA 明确推理输入规范并做一致性验证（训练/推理是否都带 prefix 文本）。

**O2（低）— load_balance_loss 与 persona_bias 目标张力**：load_balance_loss 倾向专家
均匀激活，persona_bias 倾向角色特异路由，二者方向相反。当前 `--aux-weight=0.01` 较小，
短跑未见坍缩；但正式训练需观察 8 专家分布是否在 aux loss 下拉回均匀（削弱 persona 特异）。

**O3（低）— persona 均值池化信息压缩**：`encode_persona` 对 persona 序列做均值池化，
丢失词序与细节；长英文 persona（50~150 token）信息被压缩。当前机制已验证有效，可接受；
未来可评估 attention pooling 或 CLS 池化以保留更多 persona 细节。

## 五、待办

1. O1 由 PA 明确推理输入规范（训练/推理是否统一带 prefix 文本）并验证。
2. O2 由 PA 在正式训练收敛后复查专家分布是否仍呈 persona 特异（可复用
   `scripts/analyze_expert_activation.py`）。
3. 正式训练收敛至 loss~2 后，按 #REAL-098 ②重测 persona 差异质量 + A1-A4 AI 味指标。
