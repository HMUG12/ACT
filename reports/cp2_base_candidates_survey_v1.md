# CP2 学生基座候选扩大调研 v1（全市场扫描）

日期：2026-12-28 ｜ 方式：WebSearch 查证（HF/GitHub/官方发布页/多家媒体交叉）
约束回顾：C1 MoE ｜ C2 原生多模态（多帧截图）｜ C3 ≥32K（目标128K）｜ C4 8GB 显存全驻留（总参数 Q4 后 ≤~6-7GB，即总参 ≤~8-10B）

## 一、候选总表

| # | 模型 | 发布方/时间 | 总参/激活 | 架构 | 模态 | 上下文 | 许可证 | Q4 显存估算 | 违反约束 |
|---|------|------------|-----------|------|------|--------|--------|-------------|----------|
| 1 | ZAYA1-VL-8B | Zyphra 2026-05 | 9.2B/0.7B | MoE | 图文 | 32K | Apache-2.0 | ~7GB | 无（但质量弱） |
| 2 | GLM-4.6V-Flash | 智谱 2025-12-08 | 9B | Dense | 图/文/视频/文件 | 128K | MIT | ~6GB | C1 |
| 3 | Qwen3-VL-8B-Instruct | 阿里 2025-10-15 | 8.77B | Dense | 图/文/视频 | 256K | Apache-2.0 | ~6.1GB | C1 |
| 4 | Kimi-VL-A3B-Thinking-2506 | Moonshot 2025-06 | 16.5B/3B | MoE | 图/文/视频 | 128K | MIT | ~10GB | C4（略超） |
| 5 | MiniCPM-V 4.7-35B-A3B | 面壁 2026-10-13 | 35B/A3B | MoE | 图/文/视频 | 未明确 | Apache-2.0 | ~18-20GB | C4 |
| 6 | Gemma 4 E4B-it | Google 2026-04 | 8B | Dense | 图文/音频 | 256K | Apache-2.0 | ~6.1GB（官方QAT GGUF） | C1 |
| 7 | MiniCPM-V 4.6 | 面壁 2026-05-11 | 1.3B | Dense | 图/文/视频 | — | Apache-2.0 | ~1.6GB | C1、能力天花板低 |
| 8 | Ling-3.0-tiny | 蚂蚁 2026-08-11 | 7.9B/1.3B | MoE | 纯文本 | 128K | MIT | ~4.5GB | C2（纯文本） |
| 9 | LFM2.5-VL-3B | LiquidAI 2026-08-12 | 3.1B | Dense | 图文 | 32K | LFM v1.0（营收>1000万美元需授权） | ~2GB | C1、C3、许可证风险 |
| 10 | InternVL3.5-4B/8B | 上海AI Lab 2025-08 | 4.4B/8.8B | Dense | 图/文/视频 | 32-40K | Apache-2.0 | 3-6GB | C1、C3 |
| 11 | ZoomGain-4B/9B | 蚂蚁 2026-11-11 | 4B/9B（基于Qwen3.5） | Dense | 图文 | 继承Qwen3.5 | Apache-2.0 | 3-6GB | C1（细粒度感知特化） |
| 12 | Qwen3-Coder-Next | 阿里 2026-02-03 | 80B/3B | MoE(混合线性) | 纯文本 | 256K | Apache-2.0 | ~45GB | C2、C4 |
| 13 | Devstral Small 2 | Mistral 2025-12 | 24B | Dense | 纯文本 | 256K | Apache-2.0 | ~14GB | C2、C4 |
| 14 | Qwen2.5-Coder-7B | 阿里 2024 | 7B | Dense | 纯文本 | 128K | Apache-2.0 | ~5GB | C2（老，仍常被列为8GB卡最佳代码模型） |

来源：IT之家/新智元/量子位报道+HF模型卡+GitHub GLM-V/ZayAI 仓库（详见正文内嵌日期，关键链接：huggingface.co/Qwen、github.com/zai-org/GLM-V、github.com/QwenLM/Qwen3-Coder、huggingface.co/LiquidAI、huggingface.co/inclusionAI）。

## 二、按「约束符合度 × 预期能力」排序（降序）

1. **GLM-4.6V-Flash (9B)** — 仅违 C1。官方明确主打「前端还原与视觉编辑：从 UI 截图重建像素级 HTML/CSS，支持自然语言可视化修改」+ 原生多模态工具调用，与本项目 SVG/WebUI/看帧修正目标几乎重合；128K 上下文；官方自报 9B 版整体超 Qwen3-VL-8B；GGUF 官方提供；Q4 约 6GB 可全驻留。
2. **Qwen3-VL-8B-Instruct** — 仅违 C1。256K 上下文；空间理解同尺寸最强（VSI-Bench 59.4、RefSpatial 54.2、ScreenSpot 94.4、EmbSpatial 78.5），正对「多帧截图空间判断」痛点；GGUF/FP8 生态最成熟；与教师 Qwen4 同血统，蒸馏对齐成本低；月下载量数百万级、社区微调案例多。
3. **Kimi-VL-A3B-Thinking-2506** — 满足 C1/C2/C3（MoE 16.5B/3B 激活 + 原生多模态 + 128K，MIT），仅 C4 略超（Q4 约 10GB，Q3 或专家分层卸载可压进 8GB）；官方强化推理与高分辨率感知，适合看帧自修正。
4. **ZAYA1-VL-8B** — 约束唯一全满足，作为现有 POC 基线保留。
5. MiniCPM-V 4.7-35B-A3B — MoE VLM 且微调方案（SRFT）开源，但 C4 大幅违反（Q4 约 18GB+），仅作架构参考。
6. Gemma 4 E4B / Qwen3-VL-4B / InternVL3.5-4B — 小一档备选，C3 或中文能力打折。
7. 其余（LFM2.5-VL、ZoomGain、Ling-3.0-tiny、Qwen3-Coder-Next 等）— 违约过多或纯文本，仅记档。

## 三、方向性结论

- **A. ≤10B 多模态 MoE**：2025-2026 期间**未检索到** ZAYA1-VL-8B 之外的全新 ≤10B 原生多模态 MoE 开源模型。MoE-LLaVA 无新版本；MiniCPM-V 首个 MoE 版（4.7-35B-A3B）为 35B 总参；Ling 小尺寸 MoE（3.0-tiny 7.9B、mini-2.0 16B）与 LFM2.5-8B-A1B 均**纯文本**；Hunyuan（A13B 80B）、ERNIE-4.5-VL（424B）、Step3（321B）小 MoE VL **未检索到** ≤10B 版本。
- **B. 代码小模型**：无 ≤10B 且多模态的新品；Qwen3-Coder-Next（80B MoE，SWE-bench Verified 70.6）代码最强但 C2/C4 双违。8GB 卡代码首选仍是 Qwen2.5-Coder-7B（旧、纯文本）。
- **C. Dense 多模态小模型**：本方向竞争最充分，GLM-4.6V-Flash 与 Qwen3-VL-8B 为质量天花板，且两者均满足 C2/C3/C4。
- **Qwen4 小型号结论（明确）**：截至 2026-12-28 **未发布**。Qwen 官方 HF 仅 Qwen4-35B-A3B（2026-12-04 开源，即本项目教师模型）；Qwen4-27B（Dense 多模态）已于 12-03 合入 Transformers PR #51678 但**无权重无日期**；Qwen4-4B/8B 仅出现在 SGLang/OpenVINO/ROCm PR 的型号名中，无权重。且即使 27B 发布，Q4 约 17GB 也违反 C4；只有未来若发布 ≤10B Qwen4 才可能成为 C1 补救项，当前无法选型依赖。
- **四约束全满足者数量：1 个**（ZAYA1-VL-8B，即已实测者；本次扫描未发现第二个）。

## 四、推荐进入下一轮 POC 的 Top3

1. **GLM-4.6V-Flash**（首选）：唯一官方主打「截图→HTML/CSS 前端还原 + 视觉编辑」的 9B 级开源 VLM，能力画像与项目三大核心任务（SVG/代码动画/WebUI）直接对口；MIT 许可无商用障碍；预期显著优于 ZAYA1-VL 的中文与代码质量。风险：Dense 违 C1（需重新评估 C1 约束的实际收益），官方自报基准未经独立验证。
2. **Qwen3-VL-8B-Instruct**：空间理解基准同尺寸最强 + 生态最成熟 + 与教师同源（蒸馏 token 分布/分词器兼容性最好），预期多帧位置判断能力好于 ZAYA1-VL；可作 POC 中与 GLM 对照的「安全牌」。
3. **Kimi-VL-A3B-Thinking-2506**：三约束满足、仅 C4 略超的 MoE 方案；若团队坚持 C1 约束，这是唯一近约束候选，可用 Q3 量化或 CPU 卸载专家层验证 8GB 可行性；推理型输出对「看帧自修正」链路有利。
- 维持 ZAYA1-VL-8B 为基线对照组。建议 POC 重点测：多帧截图空间一致性、SVG/SVG 代码正确率、UI 截图还原 HTML/CSS 的像素贴近度、中文指令稳定性四项。
