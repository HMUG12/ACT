# Memore-D1 竞品能力与训练数据集调研报告

**日期**：2026-12-28
**场景**：竞品对标调研 + 数据集选型调研（支撑 Memore-D1 训练目标与数据策略决策）
**参与成员**：产品官（gstack-product-reviewer）+ 排障手（gstack-investigator）

---

## 📌 TL;DR（执行摘要）

- 整体结论：🟢 调研完成。**「直接拿 GitHub 上的 Claude 产出当 SFT 训练主力」不可行**——Anthropic ToS 明文禁止用其输出训练 AI 模型（硬性合规风险），且存在同质化与质量问题
- 正确路线：**自建蒸馏数据为主干（45~55%）+ 开源数据集为辅（35~45%）+ 许可证干净的 Claude 样本 ≤10% 做风格锚点**
- 型号纠偏：对标目标应为「Claude Opus 5.6 的代码动画能力 + GPT-Image-2.6 的绘图参考基准」（用户所提 5.5 / 2.5 均已被新版本替代）
- Memore-D1 的胜负手定位：**代码动画的确定性渲染质量 + 科普叙事结构**，而非位图渲染分辨率与风格广度

---

## 🎯 核心结论卡片

| 项目 | 内容 |
|------|------|
| Go / No-Go | 🟢 Go——数据策略与验收口径已可定稿 |
| 关键风险 | 1 项硬性（Anthropic ToS 禁止训练用途）+ 3 项数据质量风险 |
| 数据配比 | 自建蒸馏 50% / 开源数据集 40% / Claude 干净样本 10% |
| 关键行动项 | 4 条（见行动清单） |
| 建议负责人 | PB 承接数据管线；PD 终裁口径 |

---

## 1. 各成员核心结论（转述）

### 📋 产品官（竞品能力对标）

- 核心判断：「代码生动画」这条路目前是 Claude 生态在赢——GPT-Image 2.6 虽已支持 GIF 动画与 SVG 导出，但它是位图模型；Claude 的 HTML/CSS/SVG/GSAP + 可跳转时间轴（`renderAt(t)`）范式已成为社区事实标准（Fable 5.2 发布两天内社区收录 180 支作品，其中 87 支只需浏览器+FFmpeg 即可渲染成片），Anthropic 官方也推出了 Claude Motion 导出 MP4。
- 关键建议：Memore-D1 应追的是**结构化代码生成能力**（SVG/HTML 语法正确率、确定性可 seek 时间轴、GSAP/CSS 时序控制、分镜→场景代码映射、看帧自修正），不该追的是照片级位图渲染与大规模世界知识。

### 🔧 排障手（训练数据集选型）

- 核心判断：自建蒸馏数据在合规与分布匹配上全面优于收集 Claude 产出。老师本来就是 Qwen4-35B API，「老师生成 → 执行验证 → 只留成功轨迹」是社区已验证的范式（Claude-Code 轨迹数据集即此做法：1,207 次尝试仅保留 1,003 条成功轨迹）。
- 关键建议：目标③（ComfyUI 工作流分镜）开源语料近乎空白（仅 702 条种子），自建占比须最高（70%+）。

## 2. 综合调研发现（去重合并，按决策重要性排序）

| # | 类别 | 发现 | 关键依据 |
|---|------|------|---------|
| 1 | ⚠️ 合规 | Anthropic 支持文档明确禁止「使用输出训练/开发 AI 模型」，且 2026-12 刚宣布进一步限制 Claude 用于外部 LLM 研发 | support.claude.com 文章 12326764；2026-12-23 报道 |
| 2 | 数据 | svg-sft-v1（78,620 条 text→SVG，含 11k 动画条目，许可证逐行可审计，Qwen tokenizer 兼容）是目标①最直接可用的主料 | HF: aixonlab/svg-sft-v1 |
| 3 | 数据 | Manim 四件套合计仅 3~5K 条，只够科普动画冷启动；WebSight 200 万对 HTML 需改写格式且本身有单一老师同质化问题 | HF 各数据集页 |
| 4 | 能力 | 确定性时间轴（动画绑定时间值而非 wall clock）是代码动画可验收的前提，必须写进训练数据硬约束 | Orkas 社区分析 + Claude Motion |
| 5 | 能力 | 看帧自修正（回传渲染截图让模型改 bug）是小模型提升成品质量的最高杠杆 | 社区工作流范式 |
| 6 | 评估 | 可自动化验收口径：渲染成功率 / 帧确定性（pixel diff=0）/ 可 seek 性 / 流畅度 / CLIP 相似度 / OCR 文字准确度 / 重叠越界检测 / 科普叙事评分 | 产品官综合 |
| 7 | 风险 | 单一老师（无论 Claude 语料还是 Qwen 蒸馏）都会 mode collapse——Memora 实证教训：词表指标被高估 2~7 倍，评测必须用渲染通过率等非词表指标 | Memora 复盘 rb_empathy_audit |

## 3. 数据源清单（精选，完整评估见成员产出）

| 数据源 | 规模 | 许可证 | 用途 |
|---|---|---|---|
| aixonlab/svg-sft-v1 | 78.6K 条 | 逐行 mixed-permissive | 目标①主料 |
| Manim 四件套（bespoke-manim 等） | 3~5K 条 | 多为合成/低风险 | 目标②冷启动 |
| HuggingFaceM4/WebSight + argilla 5K 标注子集 | 200 万对 | CC-BY-4.0 | 目标②HTML 载体 |
| lokegud/comfyui-workflows-dataset | 702 条 | MIT | 目标③种子 |
| Omni-Frontier-Distillation-SFT 的 Vibe-Coding 子集 | 815 万条 | Apache-2.0 | 多样性稀释剂 |
| yoavf/svg-animal-illustrations | 1,416 条 | CC0（生成者本人再授权） | Claude 风格锚点 |
| yousefkhaled2005/claude-directory | 数百项目 | MIT | Claude 风格锚点 |
| yupp-svg 偏好集 | 2.8K 聊天 | 待确认 | 评测/偏好数据 |

## ✅ 行动清单

| # | 行动 | 负责方 | 紧急度 |
|---|------|--------|--------|
| 1 | 将「代码动画验收口径 8 项指标」写成独立文档定稿（先于任何数据生产） | PD 终裁 | P0 |
| 2 | 搭建老师蒸馏管线：Qwen4-35B API 生成 → headless 渲染验证 → 只留成功轨迹，覆盖三类任务 | PB | P0 |
| 3 | 下载并清洗 svg-sft-v1 / Manim 四件套 / comfyui 种子集，统一为指令→代码对格式 | PB | P1 |
| 4 | Claude 仓库仅收录 CC0/MIT 干净子集做风格锚点与评测参考，训练占比 ≤10% | PB | P1 |

## ⚠️ 待完善 / 已知局限

- Manim 数据集许可证未逐一确认，使用前需复查
- Qwen4-35B 训练栈支持尚未实测（智川云验证计划不变）
- 8GB 学生模型的最终基座（小尺寸蒸馏目标）待 Qwen4 小型号发布或另选

## 🔧 修订记录（2026-12-28 PM，用户决策）

1. **架构收敛：全栈 Qwen4，移除 Illustrious**。生图/动画/WebUI 全部由 Qwen4 系（老师 API + 学生本地）的代码产物承载；comfyui-workflows-dataset 弃用，三类训练目标改为：SVG/代码生图、代码动画、WebUI/前端页面；WebSight 与 Vibe-Coding 子集权重上升；IP 角色一致性唯一机制 = SVG 组件库 + 人设参数表。
2. **MFlashKV 评估（用户提议的 MiniMax 新技术）**：2026-12-07 开源（MIT），NVMe SSD 直连 KV Cache 引擎，MSA2 稀疏注意力提前两层预取；99.4% 降本指 SSD vs HBM 每 GB 介质成本。**结论：不引入当前方案**——它搬 KV Cache 不搬权重（我们的瓶颈是 35B 权重进不了 8GB）、我们上下文短 KV 非成本中心、属数据中心级方案。方向性启示（SSD 分层）记入技术储备，对应本地 35B 卸载场景可用 llama.cpp mmap 轻量替代。

## 📚 成员产出索引

- gstack-product-reviewer（产品官）原始产出：《Memore-D1 竞品能力对标报告》（会话内回传）
- gstack-investigator（排障手）原始产出：《Memore-D1 训练数据集调研报告》（会话内回传）

---

> 本报告由软件工坊 AI 协作生成，关键决策请由工程负责人复核。
