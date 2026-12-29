# 磁盘清理与存储布局方案（终版）

> 责任人：程序员B（PB）
> 日期：2026-08-16（v1.0 提交）→ 2026-08-16（v2.0 按 PD 终裁更新）
> 对应问题单：Q-P1-010（高）、Q-P1-016（笔误）、偏离预警 D-P1-001、REAL-004 Q-REAL-001
> 终裁依据：交流 #REAL-009（PD 终裁）

---

## 1. 现状（实测）

| 盘 | 总容量 | 已用 | 空闲 | 说明 |
|---|---|---|---|---|
| C: | 558.3 GB | 500.5 GB | **57.8 GB** | 系统盘，接近红线不再加重 |
| E: | 238.5 GB | 196.1 GB | **42.3 GB** | 项目盘（ACT 项目代码+报告） |
| F: | 1116.1 GB | 898.8 GB | **217.4 GB** | 数据盘（≥100GB 达标） |

企划书要求：存储 ≥100GB。E 盘单盘空闲 42.3GB 不达标，**F 盘空闲 217.4GB 达标**。

## 2. PD 终裁方案（#REAL-009，采用「方案 A-F 变体」）

| 盘 | 承载内容 | 说明 |
|---|---|---|
| **F 盘** | 数据集 + 模型权重/检查点 | `HF_HOME=F:\hf_cache`，`F:\memora_data\` |
| **E 盘** | 项目代码 + 报告 | 保持现状 |
| **C 盘** | 仅 tokenizer 小缓存 | 不再加重（已接近 60GB 红线） |

**终裁理由**：F 盘余量最大（217.4GB），避免挤压 C/E 盘。

## 3. 实施步骤（PB 执行）

```bash
# 1) 搭建 F 盘目录
mkdir F:\hf_cache
mkdir F:\memora_data

# 2) 配置环境变量（用户级，持久化）
setx HF_HOME "F:\hf_cache"
setx MEMORA_DATA "F:\memora_data"

# 3) 项目内 data 目录软链接到 F 盘（数据不占 E 盘）
mklink /J e:\新创意构思\ACT\data\raw F:\memora_data\raw
```

## 4. 验证

- [ ] F 盘目录创建成功
- [ ] `HF_HOME` 环境变量生效（Python 侧 `os.environ` 确认）
- [ ] 数据/模型读写路径指向 F 盘
- [ ] Q-REAL-001 关闭，提交验证报告

## 5. 修复记录

- **Q-P1-016（RA 提出）**：v1.0 方案中笔误 `HF_HOME=D:\hf_cache`（机器无 D 盘）→ 已按 PD 终裁修正为 `F:\hf_cache`

## 6. 附：Q-P1-006/007/011 修复说明（同批提交）

- Q-P1-006：`baseline_config.yaml` 与 `profile_memory.py` 的 vocab_size 统一为 50257（与实际 tokenizer 一致）
- Q-P1-007：环境版本记录已更新为实测值（CUDA 13.0 / PyTorch 2.10.0+cu130 / Python 3.13.7）
- Q-P1-011：`baseline_config.yaml` 的 lr=1e-4、wd=0.1 与实际脚本 `baseline_train.py` 对齐
