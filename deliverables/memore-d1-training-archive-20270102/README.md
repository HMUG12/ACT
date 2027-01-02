# Memore-D1 三轮训练配置与产物归档

**归档日期**：2027-01-02
**基座模型**：GLM-4.6V-Flash（9B Dense，MIT）
- 云端训练路径：`/root/rivermind-data/poc/glm-4.6v-flash`
- 本地副本：`F:/Memore-D1-20261229/base_model/GLM-4.6V-Flash`（bf16，4 个 safetensors 分片，约 20GB；config 备份在 `configs/model_glm46v_config.json`）

---

## 1. 三轮训练配置总表（重点项）

| 项 | R1 迷你首训 | R2 v1 全量 | R3 v2clean 重训（当前在用） |
|---|---|---|---|
| 输出目录 | `train/out`（云端） | `train/out_full4096`（云端） | `train/out_v2clean_e2`（云端，已拉回本地） |
| 训练数据 | `mini_sft_v1.jsonl`（1,999 条） | `mini_sft_v1.jsonl`（1,999 条） | `mini_sft_v2_title_clean.jsonl`（2,263 条） |
| **模型路径** | `/root/rivermind-data/poc/glm-4.6v-flash` | 同左 | 同左 |
| **是否加载旧 Adapter** | **否**（从基座全新开练） | **否** | **否**（epoch1→epoch2 是同一次运行的第 1/2 轮保存点，不是续训） |
| **max_len** | 3072 | 4096 | 4096 |
| 有效样本 / 被跳过 | 1,524 / 475（超 3072 丢） | 1,681 / 318（超 4096 丢） | 1,855 / 408（超 4096 丢） |
| **Epoch** | **2** | **1** | **2** |
| 总步数 | **380** | **210** | **462**（计划 464，按累积步收尾） |
| **Batch Size** | 1 × grad_accum **8**（等效 8） | 1 × 8 | 1 × 8 |
| **学习率** | **2e-4** | **2e-4** | **2e-4** |
| log_every | 10 | 20 | 10 |
| 量化 | 4-bit NF4 + double quant，compute bf16 | 同左 | 同左 |
| loss_on_assistant | 未启用 | false | false |
| NaN | 0 | 0 | 0 |
| tokens / 耗时 | 4,524,790 / 5,057s（84 分钟） | 2,812,783 / 3,340.8s（56 分钟） | 6,101,750 / 7,236.2s（2 小时） |
| 吞吐 | 894.7 tok/s | 841.9 tok/s | 843.2 tok/s |
| 显存峰值 | 19.73 GB | 22.01 GB | 21.99 GB |
| 训练卡 | RTX 4090 D（24G，云机） | 同左 | 同左 |
| 特殊处理 | 先 10 步冒烟（`smoke_steps=10`）后继续正式训练 | — | 首启在 step 10–20 OOM，加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后重跑成功 |
| 验收结果 | 6 题验收：基座 0/6 → epoch2 5/6 | 48 题：基座 23/48 → adapter 27/48；18 题子集（rp=1.1）：6/18 | 18 题子集（rp=1.1，加固口径）：**8/18**（插画 2/12、规格 6/6）；基座同口径 9/18 |

**三轮完全相同的 LoRA 参数**（来自各 `adapter_config.json`，逐项核对一致）：

```json
{
  "r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
  "bias": "none",
  "task_type": "CAUSAL_LM",
  "use_rslora": false,
  "use_dora": false,
  "modules_to_save": null
}
```

可训练参数：34,785,280（占总参数 0.34%）。
训练脚本（唯一入口，三轮共用）：`configs/train_mini_qlora.py`；QLoRA 加载方式见其中 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=bfloat16, bnb_4bit_use_double_quant=True)`。

---

## 2. Loss 曲线

- 汇总图：`loss_curves/loss_curves_all.png`（三条曲线同图对比）
- 单轮图：`loss_curves/round{1,2,3}_*_loss.png`
- 数据：`loss_curves/round{1,2,3}_*_loss.csv`（列：step / epoch / loss / grad_norm / lr / sec_per_step / tok_per_s / vram_peak_GB / note；step=0 是 `first_step_probe` 的初始 loss）
- 采样密度：R1 每 10 步 1 点（42 点）、R2 每 20 步 1 点（12 点）、R3 每 10 步 1 点（50 点）

形态要点：三条曲线都在前 10–20% 步内快速下降后进入 0.1–0.6 的低位震荡区，无发散、无 NaN；R2 只训 1 轮、点数最少。

---

## 3. 数据集样本

- `dataset_samples/samples.csv`：54 行样本摘要（两个数据集 × 按子任务各取前 3 条），列含 subtask/source/license/字符数/头部预览
- `dataset_samples/mini_sft_v2_title_clean_sample.jsonl`：R3 训练集原样行 23 条（每个子任务前 3 条），可直接当格式模板
- **全量数据**（保留原目录结构）：`datasets_full/data/memore-d1/train/`
  - `mini_sft_v1.jsonl`（1,999 条，R1/R2 用）
  - `mini_sft_v2_title_clean.jsonl`（2,263 条，R3 用；= v2 全量 − 12 条坏 SVG + 155 条插画补 `<title>`）
- 行结构：`{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}], "source":…, "license":…, "subtask":…, "meta":{source/model/channel/license}}`

---

## 4. 目录结构

```
memore-d1-training-archive-20270102/
├── README.md                     ← 本文件
├── configs/
│   ├── train_mini_qlora.py               # 三轮共用的训练脚本（Python 配置）
│   ├── model_glm46v_config.json          # 基座模型 config
│   ├── round1_mini3072/                  # R1：train_log.jsonl + epoch1/2 adapter_config.json
│   ├── round2_v1full4096/                # R2：同上
│   └── round3_v2clean4096_e2/            # R3：同上
├── loss_curves/
│   ├── loss_curves_all.png               # 三轮同图
│   ├── round*_loss.png / *_loss.csv      # 单轮曲线与数据
├── dataset_samples/
│   ├── samples.csv                       # 样本摘要 CSV
│   └── mini_sft_v2_title_clean_sample.jsonl
└── datasets_full/data/memore-d1/train/   # 全量训练数据（保留原目录结构）
    ├── mini_sft_v1.jsonl
    └── mini_sft_v2_title_clean.jsonl
```

权重文件（adapter_model.safetensors，各 139MB）未放进本归档，位置：
- R2 权重：`data/memore-d1/train/out_full4096/epoch1/`（本地）
- R3 权重：`data/memore-d1/train/out_v2clean_e2/epoch1|epoch2/`（本地，md5 已与云端核对）

---

> 训练配置原始记录均为 `train_log.jsonl` 的 `start` 事件 args 与各 `adapter_config.json`，未做任何改写；本文件只是汇总转述。
