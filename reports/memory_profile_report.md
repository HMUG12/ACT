# Memora 显存构成分析报告

> 任务：T1.3 显存基线采集
> 执行人：程序员B（PB）
> 日期：2026-08-15
> 设备：NVIDIA RTX A2000 Laptop GPU 8GB（驱动 581.15，CUDA 13.0）
> 软件：Python 3.13.7 / PyTorch 2.10.0+cu130

---

## 1. 测试方法

- 模型：GPT 风格 MiniTransformer（embedding + 12 层 TransformerEncoderLayer + LM head），与 `env/baseline_config.yaml` 对齐
  - 注：本报告实测使用 vocab=32000；Q-P1-006 修复后 `profile_memory.py` 默认值与 `baseline_config.yaml` 已统一为 **50257**（与实际 tokenizer 一致）。vocab 变化仅影响 embedding/LM head 权重，显存构成比例趋势不变。
- 参数量：166.9M
- 序列长度：512，batch_size：1（与基线配置一致）
- 测量方式：增量测量法
  - 权重/优化器状态：按参数量精确统计（`numel × element_size`）
  - 激活值/梯度：`torch.cuda.memory_allocated` 前向/反向增量
  - 峰值：`torch.cuda.max_memory_allocated`
- 对照组：全精度 AdamW vs 8-bit Adam（bitsandbytes）

## 2. 测试结果

### 2.1 全精度 AdamW（fp32）

| 显存构成 | 占用 | 占比 |
|---|---|---|
| 权重 | 0.62 GB | 24.4% |
| 优化器状态 | 1.24 GB | 48.8% |
| 激活值 | 0.30 GB | 11.8% |
| 梯度 | 0.38 GB | 15.1% |
| **合计** | **2.55 GB** | 100% |
| **训练峰值（实测）** | **2.57 GB** | - |

单步耗时：0.06s

### 2.2 8-bit Adam

| 显存构成 | 占用 | 占比 |
|---|---|---|
| 权重 | 0.62 GB | 38.3% |
| 优化器状态 | 0.32 GB | 19.5% |
| 激活值 | 0.30 GB | 18.5% |
| 梯度 | 0.38 GB | 23.7% |
| **合计** | **1.62 GB** | 100% |
| **训练峰值（实测）** | **1.65 GB** | - |

单步耗时：0.24s

## 3. 关键结论

1. **优化器状态是最大显存消耗源**：全精度下占近一半（48.8%），远高于权重本身
2. **8-bit Adam 优化器状态节省 74%**（1.24GB → 0.32GB），训练峰值下降 0.92GB（2.57→1.65GB）
3. **激活值占比小**（~12-18%）：seq=512 下激活值仅 0.30GB，为架构留出余量
4. **单步吞吐可接受**：166.9M 模型单步 0.06-0.24s，慢训练策略下可行

## 4. 对 Memora 架构设计的启示

| 设计要点 | 依据 |
|---|---|
| 全精度训练 300M 参数 → 预计峰值 ~4.6GB | 166.9M→2.57GB 线性外推 |
| **必须启用 fp16/bf16 混合精度 + 8-bit Adam** | 权重减半 + 优化器减 74%，峰值可压到 ~2GB 以下 |
| 梯度检查点可进一步压激活值 | 激活值占比已小，但长上下文时值得开 |
| MoE 专家分模块加载的显存余量充足 | 8GB 总量下，训练预算 ≤7GB，剩余 >4GB 缓冲 |

## 5. 复现

```bash
# 全精度 AdamW
python scripts/profile_memory.py --layers 12 --hidden 1024 --vocab 32000 --seq 512

# 8-bit Adam
python scripts/profile_memory.py --layers 12 --hidden 1024 --vocab 32000 --seq 512 --8bit
```
