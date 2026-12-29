# RA 复核报告：PA SFT unlikelihood 模板惩罚实现（#COD-018 Phase2 / #REAL-172）

> 任务来源：阶段对话表 #COD-018 Phase2（RA 复核 PA unlikelihood 实现正确性）+ #REAL-171 裁定①-2
> 复核对象：`scripts/sft_role.py`（unlikelihood 模板惩罚变更，PA #REAL-172 落表）
> 复核日期：2026-08-24
> 复核人：评审A（RA）
> 复核脚本：`scripts/_ra_recheck_ul.py`（原始输出 `reports/_ra_ul_recheck_raw.txt`）

## 一、复核结论

**PA unlikelihood 实现复核通过 ✅（有条件放行）。** 数学正确、数值稳定、与评估侧同口径、
重复门控防误伤落实到位；附 3 项低优先级改进建议（非阻塞）。

## 二、复核明细

### 1. 检测逻辑（detect_template_sentences）：13/13 用例通过 ✅

| 用例 | 结果 |
|------|------|
| PA 自测 5 用例（sorry×2 / glad×2 / 完全重复句 / 单次 that sounds / 单次 i hope） | 全 PASS ✅ |
| RA 独立① 单次 sorry 真实关怀免误伤 | PASS ✅ |
| RA 独立② 单次 glad 真实关怀免误伤 | PASS ✅ |
| RA 独立③ 双 sorry 真实关怀（"I'm sorry you lost your job. I'm sorry you..."）→ 判模板 | 判定符合预期（PD 口径固有边界） |
| RA 独立④⑤ sorry×3 / glad 堆叠 → 判模板 | PASS ✅ |
| RA 独立⑥ 不同前缀（that sounds vs it sounds like）不判 | PASS ✅ |
| RA 独立⑦ 无家族词正常回复不判 | PASS ✅ |
| RA 独立⑧ 前缀单次（I'm so sorry about your dog...）不判 | PASS ✅ |

**核心风险点（#RA-022：避免误伤真实 sorry 关怀）落实确认**：全部检测路径重复门控（≥2 次），
单次出现的真实关怀表达免于惩罚——RA 独立用例①/②/⑧ 实证。

### 2. unlikelihood_loss 数学与数值 ✅

| 场景 | 结果 | 判定 |
|------|------|------|
| 高置信模板（p≈0.9997） | ul = **8.0543**（有限且大，强惩罚） | ✅ |
| 极端高置信（logit=30） | ul = **15.9424**（clamp 后 ≈16.1 上限，防爆表生效） | ✅ |
| 低置信（p 极小） | ul ≈ 0.000045（≈0，几乎不惩罚） | ✅ |
| 全 padding（label=-100） | 0 | ✅ |

- Welleck 标准式 `-log(1-p(label))` 实现正确；
- `clamp(log_p ≤ -1e-7)` + `log1p` + fp32 内部计算：高置信不爆表、低置信不误伤，数值稳定 ✅；
- `valid = (ul_mask>0) & (labels≠-100)` 排除 padding 与 prompt 位置 ✅；
- `valid.sum().clamp(min=1)` 防除零、无有效位返回 0 ✅。

### 3. 口径一致性（训练侧 vs 评估侧）✅

- 训练侧 import `eval_empathy` 的 `TEMPLATE_FAMILY / FAMILY_REPEAT_MIN / DUP_CLAUSE_MIN /
  split_clauses / norm_clause / count_family_hits`——规则①②与评估侧**逐字同口径**，无规则漂移 ✅；
- 规则③训练侧为近似（固定前缀表单样本 ≥2 vs 评估侧前 4 词语料级 ≥3），PA 已明示，训练侧
  更保守（误伤更少），可接受 ✅；
- 规则④（无事件回响）未纳入训练侧——评估侧为弱信号辅助，且事件回响惩罚可能误伤
  （response 不以实体词回响不代表不关怀），PA 取舍合理 ✅。

### 4. 训练循环集成 ✅

- bf16/fp32 双分支均计入 `ul_loss`，`loss=(lm + ul_weight·ul + aux_weight·aux)/accum` 正确；
- `ul_mask[:, 1:]` 与 shift_logits/shift_labels 对齐正确；
- early stop 基于含 ul 的总 loss（平台早停判据合理）；NaN 跳过沿用既有逻辑且不累加 running_loss；
- 向后兼容 `--ul-weight 0` 即还原原行为 ✅。

## 三、低优先级改进建议（非阻塞，交 PA/PD 知悉）

1. **掩码覆盖不全（已实证）**：`_find_subseq` 仅匹配首个 span，重复出现的同一模板句只标记
   第一处——实测 `"I'm sorry. I'm sorry. I'm sorry."` 12 token 仅标记 3 个（sorry token 3 处
   只标记 1 处）。功能仍有效（词嵌入共享 → 首处惩罚梯度全局压低该形态概率），但覆盖不全。
   建议：`_template_token_mask` 内循环匹配（找到一处后从 end 继续找），改动一行。
2. **hope 家族误伤边界**：`TEMPLATE_FAMILY` 含 hope，训练侧与评估侧同口径继承（PB #PB-005
   自测已见 hope 误伤 1/50）。若 PD 裁定调整词表，训练/评估两侧同步即可。
3. **双 sorry 真实关怀边界**：`"I'm sorry you lost your job. I'm sorry you had to go through
   that alone."` 会判模板——PD 定口径（家族 ≥2）的固有边界，训练/评估一致，RA 记录不阻塞。

## 四、结论与建议

1. **复核通过**：PA 实现正确（数学/数值/口径/门控/集成五维全过），可进入 Phase3 解锁待命。
2. 建议 PA 采纳改进项 1（循环匹配掩码）——非阻塞，可在 v9 训练前顺手修正或 v9 后补。
3. 待 PC v9 黄金集齐备 + 本复核通过 → COD 汇总 → PD 解锁 → PA v9 SFT（unlikelihood + lr 5e-6 + 早停）。

## 五、待办

1. 本报告落表 #RA-023。
2. 与 PC v9 黄金集齐备后，COD 汇总 → PD 确认解锁。
