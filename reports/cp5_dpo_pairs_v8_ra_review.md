# CP5 v8 DPO 配对预检合规性复查报告（评审A，#COD-005 ② / #REAL-159）

> 任务来源：阶段对话表 #COD-005 第②项（RA 并行复查 PC 配对预检合规性）+ #RA-017 观察点
> 复查对象：`F:\memora_data\processed\role\empathy_dpo_pairs_v8.json`（397 对）
> 复查日期：2026-08-23
> 复查人：评审A（RA）
> 复查脚本：`scripts/_ra_review_dpo_pairs_v8.py`（原始输出 `reports/_ra_dpo_pairs_v8_review_raw.txt`）
> 说明：独立复查，内联复刻 CARE 纯化 21 词常量，不复用 PC/RA build 脚本。

## 一、复查结论

**PC v8 DPO 配对预检合规性 PASS ✅，同意作为 PA 轻 DPO 配对数据。**

核心预检（#RA-017 观察点）独立复算通过：

| 项 | PC 上报 | RA 独立复算 | 判定 |
|----|---------|-------------|------|
| chosen CARE 密度 | 43.1%（171/397） | 43.1% | ✅ |
| rejected CARE 密度 | 33.2%（132/397） | 33.2% | ✅ |
| 双侧密度差 | 9.8pp（≤10pp） | **9.8pp → PASS** | ✅ |
| 规模 / 字段 | 397 / 无缺失 | 397 / 0 缺失 | ✅ |
| 同文（chosen==rejected） | 0 | 0 | ✅ |
| rejected 消极回应 | 0 | 0 | ✅ |
| reject_reason 构成 | template-repeat198 / fragmented1 / junk198 | 一致 | ✅ |

## 二、方向正确性（抽样 12 对定性）

chosen 均为**真实关怀**、rejected 均为**模板化废话/碎片**，方向无颠倒污染：

- `v8_000244`（devastated，母亲挚友去世）chosen「I'm so sorry to hear that. It's hard losing someone that dear...」vs rejected「*She looks at the dog's face...I'm not trying to be a good person...*」
- `v8_000105`（disappointed，晋升落败）chosen「Oh no, I'm sorry man. Hopefully next time...」vs rejected「*I look at you, with my voice...dark cave...*」
- `v8_000338`（furious）chosen「That's horrible! Did you already have plans...」vs rejected「*I see, I see...*」

rejected 含 CARE 的 132 条抽样 5 条确认均为**模板化重复 sorry**（如「I'm sorry, but I'm sorry for not just a bad thing...」，一句内 sorry 重复 3-4 次），非真实关怀被误判；作为 rejected 正确。

## 三、独立附加发现（非阻塞，提请 PA 训练侧注意）

**rejected 唯一性 228/397**（169 条重复模板）。rejected 侧高度重复属「模板化生成收敛」的预期现象
（template-repeat 198 + junk-template 198 本就是模型劣质模板），也契合 v6→v7「压制模板化」的治理意图。
但 PA 轻 DPO 训练时建议：
1. 沿用 #REAL-156 限时（--max-minutes 40 / --steps ≤60）防过拟合；
2. 监控 loss 与验证，若出现「全局 sorry/CARE 词频塌缩」（而非仅模板塌缩），立即上报——这会是
   169 条重复 sorry 模板过度压制 CARE 词的信号（#REAL-146 教训的另一种形态）。

## 四、结论与建议

1. **预检合规性通过**：双侧密度差 9.8pp ≤10pp（#REAL-146 预防达标）、方向正确、无污染、字段完整。
2. **同意 PA 轻 DPO 使用本配对**（397 对，为共情 DPO 迄今最大规模）。
3. **附带的 rejected 重复观察点**已记录，非阻塞；PA 训练限时 + 监控即可兜底。

## 五、待办

1. 本报告落表后，与 PB 小步验证结论、RB #RB-015 齐备 → COD 汇总《状态简报》→ PD 终裁
   （续训 / 直进 DPO / 停止）。
2. PA 轻 DPO 若触发「CARE 词频塌缩」，RA 可复查 rejected 重复模板的梯度影响。
