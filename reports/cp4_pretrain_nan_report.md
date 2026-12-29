# Memora 预训练 NaN 异常根因分析与修复报告

> 报告人：程序员 A（PA）
> 日期：2026-08-16
> 关联：阶段对话表 #REAL-023（异常与中止）、#REAL-024（根因修复）
> 影响任务：CP4 T4.1 正式预训练

---

## 1. 异常现象

按 #REAL-020 CP4 开工命令启动 5k steps 小规模预训练：

```
python scripts/pretrain_memora.py --steps 5000 --accum 16 --max-seq 512 \
    --batch 1 --shuffle-buffer 10000 --save-every 100
```

训练至 `opt_step 29`（batch 464/5000）时检测到反复 NaN loss 并中止。loss 曲线：

```
step 1   864.76   ← 初始即异常偏高
step 18  275.73   ← 快速下降后进入平台期
step 19~20  NaN   （GradScaler 兜底跳过）
step 21  277.21   （恢复）
step 22~23  NaN
step 24~25  恢复
step 26~29  NaN   ← 连续 4 步未恢复，判定为恶化，中止
```

进程已被中止（`Exited`），权重未被 NaN 污染。GradScaler 全程兜底跳过 NaN 步。

---

## 2. 排查过程

编写诊断脚本 `scripts/diagnose_logits.py`，对 MemoraModel（vocab=50257, dim=1024, layers=12）逐层打印激活/logits 量级（fp32，no_grad）。关键结果：

| 层 | std | max_abs |
|---|---|---|
| embed.weight | 1.000 | 5.334 |
| embed 输出 | 0.998 | 4.092 |
| block[0~11] MoE 输出 | ~0.13 | ~0.5~0.7 |
| block[0~11] SSM 输出 | ~0.11 | ~0.5~0.7 |
| block[0~11] 残差后 | 1.01 → 1.17（缓慢累积） | ~4~5 |
| norm_final 后 | 1.000 | 3.877 |
| **logits** | **32.218** | **950.21** |

**关键线索**：模型内部所有激活都正常（std ≈ 1），唯独最终 logits 的 std ≈ 32.2，恰好等于 `√dim = √1024 = 32`。

进一步验证 `scripts/verify_logit_fix.py`：

```
logits std          = 32.22   (≈ √dim)
CE 原始（无缩放）    = 874.48  (与训练初始 ~864、T2.4 冒烟 874.79 吻合)
CE 缩放（除以 √dim） = 27.33   (接近正常量级)
```

---

## 3. 根因

**输出 logits 未按 `1/√dim` 缩放，导致 logits 量级被放大 √dim 倍。**

- `MemoraModel` 采用 weight tying：`logits = F.linear(x, embed.weight)`。
- `embed.weight` 由 `nn.Embedding` 默认初始化，`std = 1.0`。
- `x` 经 `norm_final`（LayerNorm）后 `std ≈ 1.0`。
- 点积沿 `dim = 1024` 维累加：`logit_j = Σ_i x_i · W_ij`，每项 std ≈ 1，累加后 std ≈ `√1024 = 32`。

后果：

1. **初始交叉熵异常高**：随机模型 CE ≈ `ln(V) + σ²/2 ≈ 10.8 + 32²/2 ≈ 522`（实测 874，因 weight tying 引入的「copy bias」进一步抬升）。
2. **fp16 训练溢出**：fp16 上限 ≈ 65504，训练中 logits 随模型变自信而放大，一旦某个 logit 超过上限，softmax 的 `exp()` 溢出为 inf，反向得到 NaN。

---

## 4. 修复方案

在 `MemoraModel` 中引入 `logit_scale = dim ** -0.5`，输出 logits 统一乘以该系数，将 std 从 `√dim` 拉回 O(1)。

修改位置（`src/memora/model.py`）：

1. `__init__`：新增 `self.logit_scale = dim ** -0.5`。
2. `forward`：`return F.linear(x, self.embed.weight) * self.logit_scale`。
3. `forward_train`：`logits = F.linear(x, self.embed.weight) * self.logit_scale`。

修复后诊断：logits std ≈ 1，初始 CE 从 874 降至 27。

---

## 5. 验证结果

修复后重新运行预训练冒烟（`--steps 8 --accum 4 --max-seq 128 --batch 1 --shuffle-buffer 100`）：

```
batch 4/8 | opt_step 1 | loss 27.1896   ← 原 869.75
batch 8/8 | opt_step 2 | loss 23.8305   ← 原 762.25
```

- 初始 loss：869.75 → **27.19**（下降 32 倍，恢复正常量级）
- loss 27.19 → 23.83 正常下降，无 NaN
- 参数量 273,884,353（273.88M）不变
- 峰值显存 3.13GB ≤ 7GB 达标
- 输出目录：`F:\memora_data\models\memora_smoke_fix\`

---

## 6. 后续建议

1. **重新启动预训练确认曲线**：以修复后权重 + 原 CP4 配置（5k steps 或直接全量）重跑，确认 loss 从 ~27 持续正常下降且不再出现 NaN。
2. **关注 weight tying 的 copy bias**：修复后初始 CE ≈ 27（仍高于理论 `ln(V)=10.8`），残余来自 weight tying + 残差流导致的「当前 token 预测偏置」。此为次生影响，不阻塞训练，但可列入后续优化（如解绑 lm_head 或加输出层缩放）。
3. **建议 RA 定性登记问题单**：初始 logits std≈√dim 属模型初始化缺陷，可登记为 Q-P1-021（待 RA 命名）。

---

## 附件

- 诊断脚本：`scripts/diagnose_logits.py`
- 修复验证脚本：`scripts/verify_logit_fix.py`
- 修复代码：`src/memora/model.py`
