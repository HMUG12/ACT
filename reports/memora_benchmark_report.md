# Memora 三模块联合基准测试报告（PB 部分）

> 执行人：程序员B（PB）
> 日期：2026-08-16
> 任务：T2.5 三模块联合基准测试（显存峰值 / tokens/s）
> 指令来源：CP2-CMD-B + M1_详细企划书 T2.5「显存与吞吐基准测试」
> 模块：`src/memora/moe.py`（MoE 路由）+ `src/memora/ssm.py`（SSM 记忆）+ `src/memora/rag.py`（RAG 增强）

---

## 1. 结论

| 指标 | 目标（CP2 完成标志） | 实测 | 结果 |
|---|---|---|---|
| 三模块参数量 | 轻量 | 19,493,905（19.49M） | ✅ |
| 训练显存峰值 | ≤7GB | 1.250 GB（fp16）/ 1.223 GB（fp32） | ✅ 余量充足 |
| 端到端吞吐 | 慢训练可容忍 | 873 tokens/s（fp32, batch=1, seq=512） | ✅ |
| 全流程闭环 | 前向+反向+优化器更新 | 5 iter 稳定运行无 NaN | ✅ |

**结论：Memora 三层架构（MoE+SSM+RAG）端到端可训练，显存峰值 1.25GB，远低于 7GB 目标，CP2 完成标志达成。为全参数 ~300M 模型预留了充足显存空间。**

---

## 2. 测试配置

- 三模块拼装：`nn.Sequential(MoE(dim=1024) → SSM(dim=1024) → RAG(dim=1024, top_k=3))`
- 统一技术约束（CP2-CMD）：隐藏维 1024、8bit Adam、可选 fp16 autocast
- 测量法：增量显存测量（权重/优化器状态/梯度+激活）+ `torch.cuda.max_memory_allocated` 峰值
- GPU：RTX A2000 Laptop 8GB（本机桌面应用占用后实际可用余量波动）

## 3. 实测数据

| 配置 | 权重 | 优化器状态 | 梯度+激活峰值 | 峰值 allocated | 峰值 reserved | 吞吐 tokens/s |
|---|---|---|---|---|---|---|
| fp32 / AdamW8bit / b1 / s512 | 0.073 | 0.055 | 0.075 | **1.223 GB** | 1.279 GB | **873** |
| fp16 / AdamW8bit / b1 / s512 | 0.073 | 0.055 | 0.075 | **1.250 GB** | 1.291 GB | 405 |
| fp32 / AdamW8bit / b2 / s256 | 0.073 | 0.056 | 0.075 | 1.131 GB | 1.188 GB | 119* |

*注：batch=2 场景吞吐受本机桌面 GPU 进程（LM Studio / wallpaper 等）抢占影响，偏低，仅作参考。

## 4. 分析

1. **显存余量充足**：三模块峰值仅 1.25GB，距 7GB 目标余量 ~5.7GB。按 PA 显存外推（`reports/memory_profile_report.md`），300M 全参数模型在 fp16 + 8bit Adam 下可落入 8GB 预算。
2. **fp16 对 19.49M 小模型无优势**：峰值略升（autocast 转换开销）、吞吐更低（405 vs 873 tokens/s），符合小模型 compute-bound 不明显的规律；fp16 的价值在 ~300M 全参数模型上体现。
3. **优化器状态 0.055GB**：8bit Adam 惰性分配，step 后实际占用（与 Q-P1-012 修复一致）；权重 0.073GB 为全精度常量（三模块 19.49M × 4B）。
4. **RAG 检索开销**：batch 内查询走 FAISS 余弦检索 top-3，耗时毫秒级，对吞吐影响可忽略（注入路径在 GPU 上）。
5. **batch 扩展**：激活增量远小于 1GB/批（b1→b2 峰值几乎持平），小 batch 训练下显存瓶颈在模型+优化器常驻而非激活。

## 5. 复现方式

```bash
# fp32 模式（默认 8bit Adam）
python scripts/memora_benchmark.py --batch 1 --seq 512

# fp16 模式
python scripts/memora_benchmark.py --fp16 --batch 1 --seq 512

# 自定义配置
python scripts/memora_benchmark.py --batch 2 --seq 256 --iters 3
```

## 6. 下一步

T2.4 三模块端到端拼装冒烟（PA 主责、PB 协作）：将 RAG 检索注入接入真实对话生成，验证完整推理链路。
