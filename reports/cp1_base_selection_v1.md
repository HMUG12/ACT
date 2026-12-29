# CP1-T1.3 学生基座选型调研报告 v1

项目：Memore-D1（绘思）— 通过 Qwen4-35B-A3B API 蒸馏训练学生模型
调研日期：2026-12-28
撰写：gstack-investigator（全部结论经 WebSearch 网络查证，来源附于文内）

---

## 0. 学生基座四条硬约束（用户定案，不可妥协）

| # | 约束 | 判定口径 |
|---|------|---------|
| C1 | MoE 架构 | 总-激活结构必须是 Mixture-of-Experts |
| C2 | 原生多模态 | 支持图像输入（训练含「看渲染截图打分/批评/修正」，本地需看帧自修正） |
| C3 | 上下文 ≥32K（目标 128K） | 原生可达；RoPE 扩展可接受但需标注 |
| C4 | 8GB 显存（RTX A2000）完整部署 | Q4 级量化后全部权重驻留显存：总参数 Q4 后 ≤ ~6-7GB（≈总参数 ≤8-10B，MoE 也要全权重驻留） |

老师模型：Qwen4-35B-A3B（MoE、原生多模态、1M 上下文、Apache-2.0）。

---

## 1. 关键查证事实（2026-12-28 截止）

1. **Qwen4 系列当前仅开源一个模型**：Qwen4-35B-A3B（2026-12-04 开源，Apache-2.0）。检查点总计约 **56.8B**（35B 主干 + ~20B N-gram Embedding + ~2B MTP），每 token 激活约 3-3.8B。Unsloth 4-bit GGUF 约 **24GB**、3-bit 约 18GB —— **远超 8GB 显存**。
   来源：modelbrief.app 发布总览（核对 HF 模型卡）、百度百科/界面新闻、ModelScope 官方帖。
2. **Qwen4-4B 与 Qwen4-27B 的型号名只出现在 SGLang/OpenVINO/ROCm 的 PR 里**，截至 2026-12-28 **无官方发布、无权重**，不可作为选型依据，但作为迁移目标值得盯守。
   来源：modelbrief.app 发布总览（明确警示「不要写成已发布」）、github.com/QwenLM/Qwen4 News 区（仅有 12-04 与 08-26 两条）。
3. **Qwen3.5 系列（2026-02-16 ~ 03-02）8 个开源权重模型全部原生多模态**（文本+图像+视频早期融合，无独立 VL 后缀），Apache-2.0，原生上下文 256K（可扩 1M）：
   - Dense：0.8B / 2B / 4B / 9B（Q4 显存约 1 / 2 / 3 / 6 GB）
   - MoE：35B-A3B（Q4 ≈22GB）/ 122B-A10B（≈70GB）/ 397B-A17B（≈220GB）
   来源：qwen.ai 官方博客、qwen-ai.com 家族指南、developer.aliyun.com 开源公告。
4. **Qwen3.6（2026-04）**：27.8B–36B、激活 3B，最小变体 Q4 约 19GB —— 超 8GB。
   来源：ai-opensource.com 模型对比页。
5. **Qwen3-VL 家族（2025-09~10，Apache-2.0）**：dense 2B/4B/8B/32B + MoE 30B-A3B（Q4 ≈21GB）/235B-A22B，原生 256K。现被官方定位为 legacy（Qwen3.5 起主模型原生视觉），但 8B/4B 下载量仍大、生态最成熟。
   来源：arXiv 2511.21631 技术报告、github.com/QwenLM/Qwen2.5-VL、ai-opensource.com。
6. **ZAYA1-VL-8B（Zyphra，2026-05-08）**：紧凑 MoE VLM，**9.2B 总参 / 0.7B 激活（论文口径含视觉塔 1.4B）**，top-1 路由、16 专家/层，视觉塔为 Qwen2.5-VL ViT，**上下文 32,768**，Apache-2.0，**MXFP4 束 7.12 GiB**（≈Q4 级），仅用开放数据训练（约 140B token）。官方社区版（OsaurusAI MXFP4）标注「生成连贯性未经独立验证」。
   来源：zyphra.com 官方博客、HF Zyphra/ZAYA1-VL-8B 模型卡、arXiv 2605.08560、HF OsaurusAI/ZAYA1-VL-8B-MXFP4。
7. **MolmoE-1B-0924（AI2）**：MoE（1.5B 激活 / 7.2B 总参，基于 OLMoE-1B-7B），Apache-2.0，多模态；但 OLMoE 底座上下文 **4096**，2024-09 老模型。
   来源：HF allenai/MolmoE-1B-0924 模型卡、allenai.org OLMoE 博客、ollama GGUF 元数据（context_length 4096）。
8. **DeepSeek-VL2-Tiny**：MoE（激活 ~1.0B，总参口径在 3.4B~4.9B 间各源不一），MIT 代码 + DeepSeek Model License（支持商用），动态 tiling 高分辨率；**原生上下文 4096**；2024-12 模型。
   来源：HF/Internet Archive 镜像模型卡、alphasignal 解析、anotherwrapper 对比页。
9. **OLMoE-1B-7B**：纯文本 MoE，上下文 4096 —— 双违反（C2、C3）。
   来源：allenai.org 博客、archiveofai.com。
10. **MiniCPM-V-4.7（2026-10）**：1B（实际 ~1.3B，dense）+ 35B-A3B（MoE）双版本，Apache-2.0。1B 版违反 C1；MoE 版超 C4。
    来源：ModelScope FlagRelease 模型卡。
11. **Lance（字节跳动，2026-05-22）**：原生统一多模态（理解+生成），激活 3B，Apache-2.0，但**需 ≥40GB 显存** —— 超 C4。
    来源：百度百科词条（Apache-2.0、40GB 显存要求）。
12. **MoE-LLaVA（1.8B/3.2B/3.8B，2024）**：小尺寸多模态 MoE 的先驱，但 2024 年代模型、上下文 4K、生态已停更；ZAYA1-VL 技术报告亦将其列为被超越对象。
    来源：arXiv 2605.08560 相关工作节。

---

## 2. 候选对照表

「Q4 显存」为权重-only 估算（Q4 ≈ 0.5-0.6B/参数 + 量化残差），不含 KV cache 与激活显存。

| 候选 | 总参/激活 | 架构 | 模态 | 原生上下文 | 许可证 | Q4 显存 | 生态（transformers/peft/Unsloth/llama.cpp） | 违反约束 |
|---|---|---|---|---|---|---|---|---|
| **ZAYA1-VL-8B** | 9.2B / 0.7B（含 ViT 1.4B） | MoE（top-1，16专家） | 图+文 | **32,768** ✓ | Apache-2.0 | ~6-7GB ✓（MXFP4 束 7.12GiB） | transformers ✓（**需 Zyphra fork**）；llama.cpp ✗；Unsloth ✗；peft 可用 | **无**（四约束全满足） |
| Qwen3.5-9B | 9B / 9B | **Dense** | 原生多模态（图/视频） | 256K（可扩 1M）✓ | Apache-2.0 | ~6GB ✓ | 全支持（transformers/vLLM/llama.cpp/Unsloth/GGUF 官方） | **C1（dense）** |
| Qwen3.5-4B | 4B / 4B | Dense | 原生多模态 | 256K ✓ | Apache-2.0 | ~3GB ✓ | 全支持 | C1 |
| Qwen3-VL-8B | 8.8B / 8.8B | Dense | 图+视频+文 | 256K ✓ | Apache-2.0 | ~6GB ✓ | 全支持（官方 GGUF/FP8） | C1（legacy 但最成熟） |
| Qwen3.5-0.8B/2B | 0.8-2B | Dense | 原生多模态 | 256K | Apache-2.0 | 1-2GB | 全支持 | C1（且能力可能不足以承接蒸馏目标） |
| Qwen4-35B-A3B | 56.8B 检查点 / 3B | MoE | 原生多模态 | 1M | Apache-2.0 | ~24GB ✗ | Day-0 全支持 | **C4**（同老师架构，理想能力但装不下） |
| Qwen3-VL-30B-A3B | 31.1B / 3B | MoE | 图+视频+文 | 256K | Apache-2.0 | ~21GB ✗ | 全支持 | C4 |
| Qwen3.5-35B-A3B | 35B / 3B | MoE | 原生多模态 | 256K | Apache-2.0 | ~22GB ✗ | 全支持 | C4 |
| Qwen3.6（最小 27.8B） | ~28B / 3B | MoE | 原生多模态 | 256K | Apache-2.0 | ~19GB ✗ | 待确认 | C4 |
| Qwen3-Next-80B-A3B | 80B / 3B | MoE | **纯文本** | 256K | Apache-2.0 | ~44GB ✗ | 主流支持 | C2 + C4 |
| OLMoE-1B-7B | 7B / 1.3B | MoE | **纯文本** | 4K ✗ | Apache-2.0 | ~4GB ✓ | llama.cpp ✓ | **C2 + C3** |
| MolmoE-1B-0924 | 7.2B / 1.5B | MoE | 图+文 | **4K** ✗ | Apache-2.0 | ~4-5GB ✓ | transformers ✓，llama.cpp 社区版 | **C3**（2024 老模型） |
| DeepSeek-VL2-Tiny | ~3.4-4.9B / 1.0B | MoE | 图+文 | **4K** ✗ | MIT(代码)+DeepSeek Model License（可商用） | ~3GB ✓ | transformers（trust_remote_code），llama.cpp ✗ | **C3** |
| MiniCPM-V-4.7-1B | 1.3B / 1.3B | **Dense** | 图+视频+文 | 未公开核验 | Apache-2.0 | ~1GB | FlagOS/llama.cpp 系 | C1 |
| Lance | 总参未公开 / 3B | MoE（双流专家） | 图/视频理解+生成 | 大 | Apache-2.0 | **40GB ✗** | 自有栈 | **C4** |
| **Qwen4-4B / Qwen4-27B** | 未发布 | 未发布 | （预期原生多模态） | — | — | — | 仅在 PR 中出现型号名 | **未发布，不可选** |

---

## 3. 推荐排序（三档）

### 首选（唯一四约束全满足，附条件）
**ZAYA1-VL-8B**（Zyphra，Apache-2.0）
- 满足：C1 MoE ✓、C2 原生 VLM（Qwen2.5-VL ViT）✓、C3 32,768 ✓（恰好达标，无 128K，**标注：上下文恰好 32K，目标 128K 不满足，RoPE 扩展未见官方方案**）、C4 Q4 ≈6-7GB ✓。
- 风险（必须写入验收偏离项）：
  1. **research preview**：官方自称 research preview；社区量化束标注「生成连贯性未经独立验证」。
  2. **框架生态薄弱**：需 `transformers @ Zyphra fork (zaya1-vl branch)`；llama.cpp / Unsloth / vLLM 主线未收录 model_type `zaya1_vl`；训练（peft/LoRA）需自验。
  3. top-1 路由 + 仅 140B token 训练，语言底座弱于同级 Qwen；SVG/代码能力基线未知。
  4. 上下文恰为 32K（踩线），看帧自修正长会话需控上下文预算。
- 判定：**技术上唯一全满足；工程上有条件接受**。建议先做 3 天 POC（渲染截图评分任务 few-shot + 单卡 Q4 部署实测）再锁定。

### 过渡（违反 C1，其余最优；Qwen4 小 MoE 发布前的务实基座）
**Qwen3.5-9B**（dense，Apache-2.0）
- 违反：**仅 C1（dense 非 MoE）**。多模态原生（早期融合）、256K 上下文、Q4 ≈6GB、框架生态 Day-0 级（transformers/vLLM/llama.cpp/Unsloth/GGUF）。
- 同代 Qwen3.5-9B 在知识基准上据官方可比 GPT-OSS-120B 级（自报，需实测复核）；与老师同为 Qwen 系，蒸馏 token 模板/分词器对齐成本最低。
**Qwen3.5-4B**（备选）
- 违反：仅 C1。Q4 ≈3GB，显存余量最大（给看帧自修正的 KV cache 留空间），svg-sft-v1 数据卡本身就以 Qwen3.5-4B tokenizer 计长。
- 观察项：Qwen3-VL-8B 作为更保守的 dense 备胎（legacy、生态最成熟），同样违反 C1。

### 观望（不可选但需盯守）
- **Qwen4-4B**：型号名已出现在框架 PR 中（2026-12-04 同日），按 Qwen4-Max→35B-A3B 间隔 18 天的节奏与 Qwen 家族「全家族构建于 Qwen4 架构」路线，**2026 上半年发布概率高**。发布且原生多模态 → 即为最终基座（满足全部四约束的最优解）。
- Qwen3-VL-30B-A3B / Qwen3.5-35B-A3B / Qwen4-35B-A3B：MoE+多模态全对但 C4 硬超。
- DeepSeek-VL2-Tiny / MolmoE-1B：MoE+多模态+显存达标，但 C3（4K 上下文）硬伤，且为 2024 代际。
- MiniCPM-V-4.7-35B-A3B：MoE+多模态但 C4 超（21GB 级）。

---

## 4. 迁移策略（过渡基座 → Qwen4 小 MoE）

前提假设：过渡期用 Qwen3.5-9B（dense）或 4B 训练，Qwen4-4B（或同级小 MoE）发布后迁移。

1. **数据可复用（≈90% 复用率）**：
   - SFT 数据为「prompt + 渲染截图 + 评分/批评/修正文本」的结构化样本，与基座解耦的 JSONL 存储。
   - 需重做的部分：**chat template 重映射 + 重新分词**。Qwen4 使用新 tokenizer（官方随模型发布 Qwen4 Tokenizer 参考实现，依赖 tiktoken、trust_remote_code），与 Qwen3.5 词表不同 → token 长度统计、max_len 截断、packing 全部重算。svg-sft-v1 卡内基于 Qwen3.5-4B tokenizer 的 6000-token 上限字段需按 Qwen4 tokenizer 重算。
   - 视觉侧：Qwen3.5/Qwen4 均为早期融合原生视觉，截图 PNG 输入格式不变，无需重渲染。
2. **训练必须重跑（不可增量迁移）**：
   - dense → MoE 底座完全不同，LoRA/全参 SFT 产物不可转移；RL/DPO 偏好对（prompt 级）可复用，模型回复需重新采样。
   - 迁移成本 ≈ 重跑 CP2/CP3 阶段训练 + 重新验收；数据管线与评测集全量保留。
3. **架构适配项**：Qwen4 采用 GDN+QSA 混合注意力与 MTP 模块——训练框架需支持该架构（昇腾/云厂商已宣 0-Day 适配；本地 8GB 端侧仅推理，llama.cpp 已在 Day-0 支持列表）。
4. **双轨建议**：若团队接受 6-8 周等待窗口，可「ZAYA1-VL-8B POC + Qwen3.5-9B 过渡训练」并行，Qwen4-4B 发布后按验收指标决定是否切换；切换判据 = 过渡基座在自建 SVG/Manim 评测集上的指标差距是否值得重训。

---

## 5. 结论速览

- **没有完美候选**：全满足四约束的只有 ZAYA1-VL-8B，但它有 research preview + 框架 fork 两个工程风险，需 POC 验证后锁定。
- **Top3**：
  1. ZAYA1-VL-8B（无违反约束；条件：POC 通过、接受 32K 踩线与 fork 生态）
  2. Qwen3.5-9B（违反 C1 MoE；过渡首选，生态最强）
  3. Qwen3.5-4B（违反 C1 MoE；显存余量最大备选）
- **迁移目标**：盯守 Qwen4-4B 发布（型号名已在框架 PR 中出现）；发布后按第 4 节路径迁移，数据高复用、训练重跑。
- 所有 Q4 显存为估算值，锁定基座前必须用目标渲染分辨率截图做端到端显存实测（RTX A2000 8GB 含系统占用）。
