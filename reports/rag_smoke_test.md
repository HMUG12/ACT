# Memora RAG 增强层冒烟测试报告（PB 部分）

> 执行人：程序员B（PB）
> 日期：2026-08-16
> 任务：T2.3 RAG 检索层集成（FAISS/Chroma + 每轮检索 3-5 条）
> 指令来源：#REAL-010 结论「PB 转入 T2.3 RAG 检索层开发」+ CP2-CMD-B + 企划书「模块三：RAG 知识增强层」

---

## 1. 结论

| 验证项 | 目标 | 实测 | 结果 |
|---|---|---|---|
| 向量知识库 | FAISS 轻量知识库 | IndexFlatIP（余弦），34 条内置知识片段 | ✅ |
| 检索召回 | 语境相关 top-1 | role / emotion / knowledge 三类查询全部命中 | ✅ |
| 检索条数 | 每轮 3-5 条 | top_k=3 / 5 均生效，分数降序 | ✅ |
| 维度对齐 | [B,L,1024] 输入 → 输出 | MoE → SSM → RAG 三模块输出形状一致 | ✅ |
| 门控 zero-init | 初始不干扰上游 | 初始输出与输入恒等（max 差 0.00e+00） | ✅ |
| 可训练性 | 前向 + 反向 | gate 梯度非零、gate 非零后 proj 恢复梯度、MoE/SSM 梯度回传正常 | ✅ |
| 参数量 | 轻量 | RAGLayer = 1,050,625（1.051M） | ✅ |
| 持久化 | save/load | 34 → 34 一致，load 后检索一致 | ✅ |
| 空知识库 | 安全降级 | 恒等直通 | ✅ |

**结论：T2.3 RAG 检索层实现完成，21 项自测全部通过。三模块（MoE+SSM+RAG）端到端串联已验证接口兼容，为 T2.4 拼装提供基础。**

---

## 2. 实现说明

- 文件：`src/memora/rag.py`（已在 `src/memora/__init__.py` 导出 `KnowledgeBase` / `RAGLayer` / `default_knowledge_base`）
- **KnowledgeBase**：FAISS 主后端（IndexFlatIP + L2 归一化 = 余弦相似度），Chroma 为可选后端（未安装时友好提示，免手动装依赖，符合"即插即用"原则）
  - embedding：确定性词袋哈希编码（feature hashing，md5 稳定哈希），无外部 encoder 依赖，dim 默认 1024 与模型对齐
  - 内置 34 条默认知识片段（8 角色 + 8 情感 + 18 通用知识），即插即用
  - 支持 add / search（批量）/ search_embeddings / save / load
- **RAGLayer(nn.Module)**：可训练融合层
  - 输入 [B,L,1024]（SSM 记忆层输出）→ 均值池化查询 → 检索 top-k（3-5 条）→ 知识向量经可训练投影（proj: 1024→1024）+ LayerNorm → 门控残差注入 → 输出 [B,L,1024]
  - 门控 zero-init（`gate=0`）：初始注入强度为 0（恒等映射），不干扰 MoE+SSM 既有行为，风格与 SSM 情感门控 zero-init 一致；训练中由梯度学习注入强度
  - 检索路径不可微（FAISS 硬 top-k）是 RAG 检索-融合范式的标准做法；梯度经残差注入路径正常回传上游

## 3. 自测结果（21 项全 PASS）

```text
[PASS] 默认知识库构建  -- 片段数=34
[PASS] 知识分类齐全  -- 分类=['emotion', 'knowledge', 'role']
[PASS] 检索召回(role)  -- top1=毒舌角色：说话刻薄但一针见血…
[PASS] 检索召回(emotion)  -- top1=安慰悲伤者：先承认对方的难过是合理的…
[PASS] 检索召回(knowledge)  -- top1=天文：太阳系有八大行星…
[PASS] top_k=3 生效 / [PASS] top_k=5 生效 / [PASS] 分数降序
[PASS] 批量查询形状  -- shape=(2, 3, 1024)
[PASS] 维度对齐  -- out=(2, 32, 1024)
[PASS] 门控 zero-init 恒等  -- max|y-x|=0.00e+00 / [PASS] gate 初始值=0
[PASS] RAG gate 梯度正常 / [PASS] RAG proj 梯度正常(第二轮)
[PASS] MoE 上游梯度回传 / [PASS] SSM 上游梯度回传 / [PASS] 三模块输出形状
[PASS] 参数量统计  -- RAGLayer=1,050,625 (1.051M)
[PASS] save/load 片段数一致  -- 34 -> 34 / [PASS] load 后检索一致
[PASS] 空知识库恒等直通
```

## 4. 复现方式

```bash
# 单模块冒烟
python src/memora/rag.py

# RAG 完整自测（21 项）
python scripts/rag_smoke_test.py
```

## 5. 已知说明

1. **检索不可微**：FAISS 硬 top-k 检索路径无梯度（detach 阻断），可训练部分为融合投影 proj / 注入门控 gate；梯度经残差注入路径回传至 SSM/MoE。
2. **gate zero-init**：首轮 proj 无梯度属设计预期（gate=0 切断注入路径），gate 由梯度更新非零后 proj 恢复训练；若需首轮即有梯度可初始化 gate=1e-4（未启用，保持"初始不干扰"原则）。
3. **Chroma 后端**：本机未安装 chromadb，未实际验证；按"免手动装依赖"原则默认走 FAISS，Chroma 为可选扩展。
4. **持久化中文路径**：faiss C 层 write_index/read_index 不支持中文路径（本项目位于 `E:\新创意构思\ACT`），已改用 `serialize_index`/`deserialize_index` 经 Python 层读写，任意路径兼容。
5. **待 T2.4**：三模块端到端拼装（MoE→SSM→RAG）接口已验证兼容，正式拼装与联合冒烟由 PA 主责、PB 协作。

## 6. 下一步（T2.5）

三模块联合基准测试（显存峰值 / tokens/s），对齐 CP2-CMD-B。
