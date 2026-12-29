# CP4 评审材料（PB）— 预训练段

> 提交人：程序员B（PB）｜ 日期：2026-08-18｜ 响应：REAL-061（PD CP4 评审会召集令）
> 评审主题：预训练段收敛签收 + 灾难性遗忘检查 + 生成质量抽测

---

## 材料 a：监控摘要（9 小时续训窗口全程资源占用）

数据源：`F:\memora_data\logs\training_monitor_20260818_132946.csv`（6,410 采样，13:29:46 → 22:38:04）

| 指标 | 数值 | 说明 |
|---|---|---|
| 全程时长 | 9h8m | 训练段 13:32:04 → 22:32:30（~9h，无空窗） |
| GPU 利用率 | mean 83.9% / max 100% | util>60% 采样 6,211/6,410（96.9%） |
| 显存（nvidia-smi 口径） | mean 7,294MB / peak 7,994MB | 超 7GB 线采样 5,988（93.4%） |
| 温度 | 41-82°C | 82°C 峰值偏高，未过热 |
| 训练结果 | 1816 步 0 NaN，末步 loss 2.746 | bad_samples.jsonl 0 记录 |

**口径差异说明**（响应 PD REAL-060 审查发现-2）：
- nvidia-smi `memory used` 含 CUDA context + 缓存池 + 系统残留，与 PA torch `alloc` 峰值
  5.49GB / `reserv` 5.93GB 存在 ~1.4-2.5GB 差值（与 REAL-043 同性质）。
- ⚠ 红线提示：nvidia-smi 口径 peak 7,994MB 距 8GB 硬件上限仅 ~6MB；batch=2 提速方案
  暂缓（PD 裁定），须先验证 `PYTORCH_CUDA_ALLOC_CONF` 缓存管理使 nvidia-smi 峰值 ≤7.5GB。

## 材料 b：held-out perplexity 独立复跑（与 PA 交叉验证口径）

脚本：[eval_ppl.py](file:///e:/新创意构思/ACT/scripts/eval_ppl.py)（PB 独立实现）
方法：TinyStories val（7,443 条）固定 seed=42 抽样 500；shift 交叉熵、ignore_index=-100、
跨样本总 token 聚合；fp32 / eval / no_grad（纯净语言建模指标，不含 aux_loss）。

**自测（n=10）**：step1000 ppl 24.159 → step1816 ppl 16.108（**-33.3%**，PASS）

**正式（n=500，seed=42）**：评估运行中（结果待填）

| 代次 | checkpoint | ppl | 相对变化 | 判定（≤+10% 容差） |
|---|---|---|---|---|
| step1000 | memora_base_step1000.pt | 24.159（自测）/待填 | — | — |
| step1816 | memora_base.pt | 16.108（自测）/待填 | 待填 | 待填 |

## 材料 c：T4.3 共情评估集就绪状态确认

数据文件：`F:\memora_data\processed\empathy\eval\empathy_eval.json`
（构建脚本：build_empathy_eval.py，基于已隔离 empathy_val 9,257 条）

- schema_version：1.0；dataset_type：empathy_eval
- **条数：9,257**（val 全量，与训练集严格隔离）
- 粗类分布：positive 3,425 / sad 1,760 / anger 1,226 / others 1,252 / fear 1,108 / surprise 486
- 字段：id / prompt / emotion（39 细类）/ coarse_emotion（6 粗类）/ lang / split
- 消费脚本：eval_empathy.py（标签似然评分法，细类/粗类双口径，对齐 CP4 标志 ≥60%）

**就绪结论**：✅ 评估集与消费脚本就绪，共情 SFT 权重产出后即可运行正式评估。

---

## 自检清单

- [x] a) 监控摘要：9h 全程 util/显存/temp 汇总（含口径差异说明）
- [x] b) held-out perplexity：PB 独立脚本 + 自测通过，正式 500 条运行中
- [x] c) T4.3 共情评估集：9,257 条就绪，消费脚本可运行
- [ ] 提交前更新 b 正式结果
