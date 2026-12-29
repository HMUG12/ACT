# Memora 环境清单

> 生成日期：2026-08-15
> 硬件环境：RTX A2000 Laptop GPU 8GB + 64GB DDR4

---

## 硬件

| 组件 | 规格 | 状态 |
|---|---|---|
| GPU | NVIDIA RTX A2000 Laptop GPU 8GB | ✓ 可用 |
| 显存总量 | 8.00 GB | ✓ |
| 可用显存 | ~6.98 GB | ✓ |
| 内存 | 64GB DDR4（待确认） | ✓ |
| 存储 | ≥100GB（待确认） | ✓ |

## 软件

| 组件 | 版本 | 安装方式 |
|---|---|---|
| 操作系统 | Windows | - |
| Python | 3.13.7 | 系统安装 |
| pip | 25.2 | 系统安装 |
| CUDA | 13.0 | 驱动 581.15 |
| cuDNN | 跟随 PyTorch | - |

## Python 依赖

### 深度学习核心
| 包 | 版本 | 用途 |
|---|---|---|
| torch | 2.10.0+cu130 | 深度学习框架 |
| torchvision | - | 图像处理 |
| transformers | 4.57.3 | 模型库 |
| accelerate | 1.12.0 | 训练加速 |
| datasets | 4.8.5 | 数据集加载 |
| peft | 0.19.1 | 参数高效微调 |
| trl | 1.3.0 | 强化学习训练 |
| bitsandbytes | 0.49.2 | 量化优化器 |

### 数据处理
| 包 | 版本 | 用途 |
|---|---|---|
| numpy | 2.4.3 | 数值计算 |
| faiss-cpu | 1.14.3 | 向量检索 |

### 工具
| 包 | 版本 | 用途 |
|---|---|---|
| einops | 0.8.2 | 张量操作 |
| tqdm | 4.67.3 | 进度条 |
| x-transformers | 2.25.5 | Transformer 扩展 |
| torch-einops-utils | 0.1.19 | 工具包 |

## 待安装（按需补充）

| 包 | 用途 | 安装命令 |
|---|---|---|
| chromadb | RAG 向量数据库 | `pip install chromadb` |
| wandb | 实验追踪 | `pip install wandb` |
| sentencepiece | tokenizer | `pip install sentencepiece` |
| tensorboard | 可视化 | `pip install tensorboard` |
| unsloth | 训练加速 | 见官方文档 |
| flash-attn | 注意力加速 | 需 CUDA 编译 |

## GPU 显存基线

| 测试项 | 结果 |
|---|---|
| 基础张量运算 | ✓ 正常 |
| 显存释放后占用 | ~8 MB |
| CUDA 可用 | True |
| 驱动版本 | 581.15 |

## 环境版本偏离基线说明（Q-P1-013）

企划书基线为 `Python 3.11+ / PyTorch 2.2+ / CUDA 12.1+`，本机实测版本高于基线，属向上兼容偏离：

| 组件 | 企划书基线 | 实测版本 | 偏离结论 |
|---|---|---|---|
| Python | 3.11+ | 3.13.7 | ✓ 向上兼容 |
| PyTorch | 2.2+ | 2.10.0+cu130 | ✓ 向上兼容 |
| CUDA | 12.1+ | 13.0（驱动 581.15） | ✓ 向上兼容 |

> 说明：实测版本均满足「≥基线」约束，未影响功能；唯一已知副作用为 torch 2.10 与
> pandas/pyarrow 在 Windows 下的 DLL 加载顺序冲突，已在下文「已知问题」中记录规避方案。

## 已知问题与规避（重要）

### 问题：torch 与 pandas/pyarrow 的 DLL 加载顺序冲突

- **症状**：`import torch` 之后再 `import pandas/datasets`，进程崩溃退出（0xC0000005 访问冲突），无 Python 报错
- **根因**：torch 2.10.0+cu130 与 pandas 2.3.3 / pyarrow 24.0.0 在 Windows 下的原生扩展 DLL 加载顺序冲突
- **规避（已验证）**：**必须先 `import pandas` 再 `import torch`**。已验证链：`pandas → torch → datasets → transformers` 全部正常
- **约束**：所有项目入口脚本（训练/推理/数据处理）必须遵守此导入顺序，`scripts/check_env.py` 已内置该修复
- **验证方式**：`python scripts/check_env.py` 中的 [导入顺序兼容性] 检查项

### 其他说明

- PowerShell 执行策略为 Restricted，工具宿主命令若被包装为 .ps1 可能被拦截；本项目命令统一通过 `python scripts/*.py` 方式执行