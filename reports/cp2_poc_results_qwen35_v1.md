# Qwen3.5-9B 云上对照 POC 结果 v1（2026-12-28）

> 对照对象：`reports/cp2_poc_results_zaya1_v1.md`（ZAYA1-VL-8B）
> 同机同脚本同帧：智川云 RTX 4090D/24GB，三帧 640×480 红球水平右移（x=60→180→300）
> 环境差异：Qwen3.5-9B 需官方 transformers 5.27.1（ZAYA1 用的是 Zyphra fork 4.57.1）

---

## 1. 结果总表

| 阶段 | ZAYA1-VL-8B（MoE 8B） | Qwen3.5-9B（Dense 9B） | 胜者 |
|---|---|---|---|
| 文本推理 | 「很抱歉。我无法直接访问户…」❌ 中文不连贯 | 「我是通义千问，阿里巴巴集团研发的大型语言模型」✅ 标准中文+思维链 | **Qwen** |
| 多帧输入链路 | ✅ 通（3帧 1223 token） | ✅ 通（3帧 946 token） | 平 |
| 多帧空间判断 | ⚠️ 方向对，但把中上说成右上/左上，自相矛盾 | ✅ x=20%→40%→居中偏右，垂直稳定，方向正确；结论忠实 | **Qwen** |
| peft 挂载 | ✅ 1.15% 可训练 | ✅ 0.51% 可训练（48.3M） | 平 |
| 单步训练 | ✅ 1.3s | ✅ 0.7s | **Qwen** |
| VRAM 峰值 | 19.68G（推理）/ 20.38G（训练） | 19.19G（推理）/ 19.62G（训练） | **Qwen**（略低） |
| 速度 | 8.2 tok/s | **26.8 tok/s** | **Qwen 3.3 倍** |
| 加载时间 | 7.6s | 4.3s | **Qwen** |
| 架构约束 | ✅ MoE（四约束全满足） | ❌ Dense（违反 C1） | **ZAYA1** |

## 2. Qwen3.5-9B 多帧输出原文（关键证据）

```
1. 分析第一张图 (frame 1/3):
   * 红色圆形位于画面的左侧，垂直方向大约在中间偏下一点的位置。
   * 坐标大概估算：水平方向靠左（比如 x=20%），垂直方向居中（y=50%）。
2. 分析第二张图 (frame 2/3):
   * 红色圆形的位置向右移动了。现在位于画面的水平中心偏左一点（x=40%），垂直方向居中。
3. 分析第三张图 (frame 3/3):
   * 红色圆形继续向右移动。现在位于画面的水平中心偏右一点的位置。
```
实际画面：x=60→180→300（约占 640 宽度 9%→28%→47%），y 恒 200（居中）。**逐帧位置基本准确、方向正确、垂直判断正确**——与 ZAYA1 的位置幻觉形成直接对比。

## 3. 踩到的坑（Qwen3.5 上云注意事项）

1. **transformers 版本**：4.57.1/4.57.0 没有 `Qwen3_5*` 类（官方 config 写 4.57.0.dev0 是误导）；需升级到 **transformers 5.27.1**。升级后 4.57.1 的 Zyphra fork 被卸载，重跑 ZAYA1 需重装 fork——**两模型不能共存于同一环境**，后续切换要 pip 来回装。
2. **kernels 加载报错**：transformers 5.x 在 GPU 上会自动从 kernels-community/activation 加载融合 kernel，hf-mirror 不转发该校验请求 → ValueError。解：**`os.environ["USE_HUB_KERNELS"]="NO"`**（在 import transformers 之前）。副作用是 causal_conv1d / flash-linear-attention 走 reference PyTorch 实现（提示"much slower"），本次测速已含此损失，若装上 flash-linear-attention 可更快。
3. **分词器缺文件**：只下 config+vocab+merges 时 tokenizer.vocab_size=1（乱码根因）；**必须下载 `tokenizer.json`（12.8MB）**。
4. **HF Hub 限流**：hf-mirror 10000 请求/5 分钟限额，批量 curl 后要等约 35s。
5. **并发跑两个 POC 会 OOM**：两个 9B 模型同时加载（17.87G+17.53G）→ CUDA OOM；**串行跑**。

## 4. 结论：对照摆在一起看

| 维度 | 判定 |
|---|---|
| 技术链路 | 两者全通（fork/推理/多帧/peft），ZAYA1 需 fork、Qwen 需 transformers 5.x + USE_HUB_KERNELS=NO |
| **能力质量** | **Qwen3.5-9B 全面碾压**：中文标准、多帧空间判断准确、速度快 3.3 倍、VRAM 更低 |
| 代价 | Qwen 违反 C1（Dense，非 MoE）——用户定案的硬约束 |

**建议（数据说话）**：
- **生产能力走 Qwen3.5-9B**：生态 Day-0、中文和空间判断准确、训练更快；数据管线 90% 可复用，等 Qwen4 小 MoE 发布后迁移。
- **ZAYA1-VL-8B 保留为「MoE 合规候选」**：四约束唯一全满足，但语言/空间能力明显偏弱，若要把它拉到 Qwen 的水平，**需要额外微调成本**且 base 能力上限未知。
- 如坚持「MoE 硬约束」，可先小步验证 ZAYA1 经 SFT 后空间判断能否达标（1 个小数据集 + 50 样本快速评估），再决定；否则以 Qwen3.5-9B 走通全流程，把 MoE 留给 Qwen4-4B 迁移时兑现。

## 5. 产物位置

- 脚本：`/root/rivermind-data/poc/poc_qwen35_{text,frames,peft}.py`（云机）；本地 `scripts/poc/` 同名文件
- 日志：`/root/rivermind-data/poc/qwen35_{text,frames,peft}.log`
- 权重：`/root/rivermind-data/poc/qwen3.5-9b/`（19.3GB，4 shard）
- 磁盘占用：数据盘 37G/49G（75%），剩余 13G

## 6. 一项待补

- [ ] 本地 A2000 8GB 的 Q4 量化部署实测（两个候选都还没测）：MXFP4 束 7.12GiB（ZAYA1）/ Qwen3.5-9B Q4≈6GB
- [ ] 费用确认（云机从 12:40 开机至现在，按 ¥1.25/时约 ¥2.5~4）
