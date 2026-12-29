# CP1-T1.4 训练数据源许可证审计报告 v1

项目：Memore-D1（绘思）— 蒸馏训练学生模型的数据源准入审计
审计日期：2026-12-28
撰写：gstack-investigator（全部结论经 WebSearch/WebFetch 对 HF 页面与官方条款逐一查证）

---

## 0. 审计总纲

**Anthropic ToS 关键查证结论（2026-03-06 官方政策页，support.claude.com）：**
- Anthropic **禁止客户未经书面许可**用其服务输出「训练或开发 AI 模型」；明文禁止项包括「**使用输出作为模型的训练目标**」与「为开放式文本生成设计的模型」。
- 允许项：训练**不与 Anthropic 自有模型竞争**的专用分类器/工具（情感分析、分类、摘要等）。
- Commercial ToS（Exhibit A，Use Restrictions (d)）：「不得构建竞争产品或服务，**包括训练竞争 AI 模型，除非 Anthropic 明确书面批准**」，且「支持第三方尝试同类行为同样违规」。

**「生成者本人再授权」链路核查原则**：生成者（用 Claude 产出数据的人）通过 CC0/MIT 只能处分**著作权**；而 Anthropic ToS 是生成者与 Anthropic 之间的**合同限制**，限制的是使用行为本身，不随著作权转移。**生成者无法转授其不拥有的权利 → 再授权链路在 ToS 层面不成立**。唯一的解法是 Anthropic 书面许可，或使用行为落入「不竞争的专用工具」灰区（本项目的学生模型是专用 text-to-SVG/Manim 代码生成器，不构成通用聊天机器人/开放式文本生成模型，属于灰区内偏可辩护的一侧，但「输出作为训练目标」的字面禁止仍在——本审计按保守口径处理，全部 Claude 衍生数据默认红档，专用工具抗辩仅在黄档数据中作为降险理由记录）。

风险分级：🟢 绿 = 直接可用；🟡 黄 = 附条件可用；🔴 红 = 排除。

---

## 1. 逐项审计

### 1.1 aixonlab/svg-sft-v1 — 🟢 绿（可用，保留 CC-BY 署名义务）
- **HF 元数据**：`license: other / license_name: mixed-permissive`（整体非单一 SPDX 许可，合法性由逐行 `license` 字段支撑）。
- **逐行 license 字段构成**（78,620 行）：Apache-2.0 30,833 / CC0-1.0 21,464 / MIT 17,023 / CC-BY-4.0 4,428 / Public-Domain 4,372 / ISC 323 / Unlicense 110 / BSD-3-Clause 67。**全部为宽松许可，无 NC/ND/SA**。
- **来源与许可处理（卡片自述，审计方法照此复核）**：
  - iconify：仅取集合 `info.license` 为 MIT/Apache-2.0/CC0/ISC/Unlicense/BSD-3 的集合，排除 Logos/Flags/品牌图标；
  - svgrepo：仅取行内 license 为 MIT/PD/CC0/Apache/CC-BY 的行，Logo/CC-NC/GPL/MPL 分片剔除；
  - clker：按数据集卡 CC0；openclipart：行内 license 须 CC0；
  - sagoge / svg-sophia（InternSVG，Apache-2.0）。
- **审计方法建议**：抽样校验「行 license 字段 ↔ 上游集合/分片真实许可」一致性（Iconify `info.license`、svgrepo pack 元数据各抽 30 条）；核查 `attribution_cc_by.tsv`（324KB）覆盖全部 4,428 条 CC-BY 行。
- **CC-BY-4.0 署名义务**（4,428 行，5.6%）：署名 `author` 字段所列作者、链接 `source_url` 指向原页、声明许可与修改；仓库已提供逐行署名表 `attribution_cc_by.tsv`。**注意**：署名义务在「再分发 SVG 或其衍生品」时触发；模型权重训练本身普遍认为不触发逐作品署名，但项目对外发布模型卡时应附数据来源与署名表（保守做法）。
- **结论**：可用。保留 attribution_cc_by.tsv 与来源清单；商用无障碍。

### 1.2 lxyuan/svg-motion-lab — 🟢 绿（可用）
- **许可证**：Apache-2.0。**合成数据**：程序化生成 + 原生 SVG 动画目标，卡片明示「无付费 API 生成数据、无外部素材」——无第三方权利污染。
- 规模仅 1,200 行（train 1000 / val 100 / test 100），任务极窄（固定语法的平移/旋转/缩放/透明度动画）。作动画子任务的种子/评测数据可用，量级不足以做主力 SFT。
- **结论**：可用（绿），但注意其自述「不能度量泛化动画能力」，定位为窄域校准集。

### 1.3 takara-ai/fudeno-instruct-4M — 🟡 黄（需条件）
- **许可证**：MIT（数据集整体），官方卡片**自行警告**：「75% 数据来自第三方开源 SVG 仓库，若单独提取 SVG 另作用途请核实其原始许可」——样本中已发现 Font Awesome 等 CC-BY-4.0 / SIL OFL 内容。
- **构成**：25% 程序化随机生成 + 75% 自「MIT 许可的开源仓库」收集并用 SmolVLM-Instruct 自动打标；4M 行，含 prompt/svg/PNG 三字段。
- **风险**：上游许可混杂是发布者自认的；MIT 声明洗不掉个别 SVG 的上游许可。
- **准入**：**附条件可用**——仅用于训练（模型权重为衍生学习的抽象产物，风险低）；禁止把数据集中的 SVG 原文再分发进产品/数据集。若对外发布模型卡需披露来源。建脏数据抽检（图标品牌类）。规模 4M 远超本项目需求，建议子采样。

### 1.4 HuggingFaceM4/WebSight — 🟡 黄（需条件：署名 + 发布披露）
- **许可证**：CC-BY-4.0；**合成数据**（Mistral-7B 生成网站创意 + LLM 生成 HTML/CSS + Playwright 截图），v0.2 为 HTML+Tailwind 并含真实图片。
- **CC-BY-4.0 署名义务具体内容**（官方 legalcode + 数据集卡 Terms of Use）：
  1. 署名创作者（HuggingFaceM4）、附许可链接、**注明是否修改**；
  2. 不得暗示许可人背书；
  3. 不得施加额外限制（No additional restrictions）；
  4. **数据集特有义务**：「若使用本数据集训练机器学习模型，发布模型或使用该模型的应用时，**同意披露对本数据集的使用**」——这是超出标准 CC-BY 的披露义务，必须写进模型卡。
- **结论**：附条件可用。商用允许；条件 = 模型卡署名 + 披露使用声明。

### 1.5 argilla/websight-5K-multimodal — 🟡 黄（需条件）
- WebSight 的 5,000 行子集 + Argilla 人工标注（accuracy 1-7 评分、quality 多选、correction 修正建议——正是本项目「看渲染截图打分/批评/修正」的同构数据形态）。
- **许可证**：仓库卡片**未标注 license 字段**；作为 WebSight 衍生集至少继承 CC-BY-4.0 全部义务（含披露义务）；标注数据权利归 Argilla/标注者，页面未作明确授权声明。
- **结论**：附条件可用（继承 CC-BY 义务 + 向 Argilla 仓库确认许可）；标注列的价值高于原始列，用于评分/批评/修正任务的样式参考。

### 1.6 Smail/bespoke-manim-preprocessed — 🔴 红（排除）
- 上游 bespokelabs/bespoke-manim：1,000 条全合成数学动画脚本 + Manim 代码，**Manim 代码由 Claude-Sonnet-3.7 (thinking) 生成**（官方卡片明示），经 Curator CodeExecutor 渲染。
- **许可证**：上游与预处理仓库页面均**未声明任何 license**（HF 无 license 标签）→ 默认保留所有权利，任何使用与再分发均无授权基础。
- **Claude 链路**：Claude 生成 + 无 Anthropic 书面许可 → 按 0 节原则不成立。
- **结论**：排除（双重硬伤：无许可 + Claude 衍生）。

### 1.7 SuienR/ManimBench-v1 — 🔴 红（商用场景）/ 🟡 黄（非商用）
- **许可证**：**CC-BY-NC-SA-4.0**。NC = 仅限非商业；SA = 衍生数据集须同许可开放。
- 内容：832 行 Manim 代码（源自 Manim Community 文档/示例，MIT）+ LLM 生成描述 + 人工复核描述。
- **结论**：项目若含商用目标 → **排除**；若确认纯研究/非商用 → 黄档可用（署名 + 以同许可开放衍生 + 注明修改）。**本审计默认按商用口径 → 红档。**

### 1.8 Edoh/manim_python — 🔴 红（排除）
- 650 行（instruction/output）模板化合成 Manim 代码对。**许可证未声明**（HF 页面无 license 标签，无数据卡来源说明）→ 权利状态不明。
- 第三方聚合仓（dalle2/3blue1brown-manim）虽标 Apache-2.0 但自认「个别组件保留原始许可」，不构成对未声明组件的授权。
- **结论**：排除（无许可声明，不可准入）。

### 1.9 BechusRantus/manim-code-dataset — 🔴 红（排除）
- 3,150 行 NCERT（印度教材）主题 Manim prompt + 代码，含 `attempts` 字段（迭代生成痕迹），疑似 LLM 批量生成（生成器型号未声明）。
- **许可证未声明**（HF 页面无 license 标签）。
- **结论**：排除（无许可声明 + 生成链路不明）。

### 1.10 Manusagents/Omni-Frontier-Distillation-SFT — 🔴 红（Claude 衍生子集）/ 🟡 黄（人类专家子集，逐源核验后）
- **许可证**：集合整体标 **Apache-2.0**，但官方明示「**每个上游数据集保留其原始许可**」，SHSLab 镜像元数据即标 `mixed-per-source`；每行 `source_dataset` 字段需逐源核验。
- **构成**：Subset A（6.86M）蒸馏自 **73+ 前沿模型，明确包含 Claude Opus 4.8**（仓库内存在 `claude_fable_opus/`、`Vibe-Coding-Claude-Fable-5`（1.1M 行）等目录，Claude 衍生证据确凿）；Subset B（9.14M）为人类专家内容（多为 MIT/CC-BY/Apache）。
- **Vibe-Coding-Instruct-V2 上游可追溯性**：未能定位到独立上游仓库；同名家族的 Vibe-Coding-Claude-Fable-5 明确为 Claude 衍生 → **不可追溯 + Claude 嫌疑 → 排除**。
- **结论**：**Claude 衍生子集（含 Vibe-Coding-Instruct-V2）红档排除**；Subset B 中确认为 MIT/CC-BY/Apache-2.0 的人类专家行可黄档使用，但需逐源核验（该仓 16M 行、80+ 源，核验成本高；且 HF 扫描已标 9 个 unsafe 文件）。建议：整体不作为主力源，仅必要时按 `source_dataset` 白名单抽行。

### 1.11 yoavf/svg-animal-illustrations — 🟡 黄（需条件：Claude ToS 灰区评估）
- **许可证**：CC0-1.0（生成者 Yoav Farhi 以公共领域献出）。
- **数据生成**：**Claude Sonnet 4.5** 两阶段生成（Claude Code 出底稿 + 系统化变体扩充），1,416 行 prompt-SVG 对。
- **再授权链路核查**：CC0 成立于著作权层面；但 Anthropic 2026-03 政策禁止「输出作为训练目标」且需书面许可。抗辩空间：学生模型为专用 text-to-SVG 生成器，属官方「允许训练不竞争的专用模型」叙述范围；但字面禁止条款仍在。**生成者 CC0 无法免除其自身（及数据使用者作为受益方）的 ToS 风险，链路不完整。**
- **结论**：黄档附条件——数据量小（1.4k 行，权重可忽略），建议：(a) 向 Anthropic 申请书面许可后再用；或 (b) 弃用，损失极小。**保守口径下不入主力训练集。**

### 1.12 yousefkhaled2005/claude-directory — 🔴 红（本次无法核验）
- **核验结果**：HF 页面返回 404，本次审计**无法核实**仓库存在性、许可证声明与数据构成。任务给定信息为 MIT。
- 即使存在且确为 MIT：目录内容若为 Claude 生成代码，MIT 同样不解决 Anthropic ToS 链路（同 1.11 分析）。
- **结论**：红档（核验失败 + Claude 衍生嫌疑）。如后续页面恢复且逐文件确认人类原创/MIT 授权链，可重审。

### 1.13 yupp-ai/yupp-svg-20251204 — 🟡 黄（仅限偏好/评估用途；输出作 SFT 目标 → 红）
- **许可证**：数据集整体 cc-by-4.0，但**许可条款分层**：「用户 prompt：CC-BY-4.0；**模型输出：受各模型提供商使用条款管辖**」——发布者已明确放弃为输出背书。
- 内容：22 个前沿模型（含 Claude Opus/Sonnet 4.5、GPT-5 系、Gemini、Qwen3 Max 等）SVG 侧对比的用户偏好数据（2,816 行，含 liked/disliked + notes）。
- **结论**：
  - 用户 prompt、偏好对比结构 → 黄档可用（署名 CC-BY），适合做 RM/DPO 偏好信号与评测基准；
  - **任何模型的输出文本作为 SFT 目标**：Claude 输出红档（ToS）；OpenAI 输出同类风险（OpenAI ToS 竞品训练限制）；开源模型（Qwen/gpt-oss 等）输出按各自许可评估。
  - 实操：**仅提取 prompt 与偏好标签，剥离全部闭源模型输出**后使用。

---

## 2. 准入清单汇总

| # | 数据集 | 许可证 | 商用 | 前提条件 | 风险 | 准入 |
|---|--------|--------|------|---------|------|------|
| 1 | aixonlab/svg-sft-v1 | mixed-permissive（逐行全宽松） | ✅ | 保留 CC-BY 行署名表 | 🟢 | **可用** |
| 2 | lxyuan/svg-motion-lab | Apache-2.0（纯合成） | ✅ | 无 | 🟢 | **可用** |
| 3 | HuggingFaceM4/WebSight | CC-BY-4.0 + 披露条款 | ✅ | 署名 + 模型发布披露 | 🟡 | 需条件 |
| 4 | argilla/websight-5K-multimodal | 未标（继承 CC-BY-4.0） | ✅ | 同上 + 确认 Argilla 授权 | 🟡 | 需条件 |
| 5 | takara-ai/fudeno-instruct-4M | MIT（上游混杂自认） | ✅* | 仅训练用，不得再分发原 SVG | 🟡 | 需条件 |
| 6 | yupp-ai/yupp-svg-20251204 | CC-BY-4.0（输出分属各厂条款） | ✅* | 仅用 prompt/偏好结构，剥离闭源输出 | 🟡 | 需条件 |
| 7 | Manusagents/Omni-Frontier-SFT（人类专家子集） | 逐源（MIT/CC-BY/Apache 可确认者） | ✅ | 逐源白名单核验 | 🟡 | 需条件 |
| 8 | yoavf/svg-animal-illustrations | CC0-1.0（Claude 生成） | ⚠️ | Anthropic 书面许可或弃用 | 🟡 | 需条件 |
| 9 | Manusagents/Omni-Frontier-SFT（Claude 衍生 + Vibe-Coding-Instruct-V2） | Apache-2.0 伞不覆盖 | — | 无解 | 🔴 | **排除** |
| 10 | Smail/bespoke-manim-preprocessed（+上游 bespoke-manim） | **未声明** | — | 无解（+Claude 生成） | 🔴 | **排除** |
| 11 | SuienR/ManimBench-v1 | CC-BY-NC-SA-4.0 | ❌ NC | 商用排除；非商用需 SA 同源开放 | 🔴 | **排除** |
| 12 | Edoh/manim_python | **未声明** | — | 无解 | 🔴 | **排除** |
| 13 | BechusRantus/manim-code-dataset | **未声明** | — | 无解 | 🔴 | **排除** |
| 14 | yousefkhaled2005/claude-directory | 未核验（404） | — | 核验失败 + Claude 嫌疑 | 🔴 | **排除** |

\* 「✅*」= 商用允许但数据内容不得以原样形式再分发。

---

## 3. 红档排除项清单（最终交付）

1. **Smail/bespoke-manim-preprocessed**（及上游 bespokelabs/bespoke-manim）— 无许可声明 + Claude-Sonnet-3.7 生成，双硬伤。
2. **Edoh/manim_python** — 许可证未声明。
3. **BechusRantus/manim-code-dataset** — 许可证未声明，生成链路不明。
4. **SuienR/ManimBench-v1** — CC-BY-NC-SA-4.0，非商用限制（商用口径排除；项目若明确非商用可降级为黄）。
5. **Manusagents/Omni-Frontier-Distillation-SFT 的 Claude 衍生子集**（含 Vibe-Coding-Instruct-V2，上游不可追溯）— Apache-2.0 伞许可不覆盖 Anthropic ToS 限制。
6. **yupp-ai/yupp-svg-20251204 中闭源模型输出**（Claude/GPT 系）作为训练目标 — 各厂商 ToS 禁止。
7. **yousefkhaled2005/claude-directory** — HF 404 无法核验；即使 MIT，Claude 衍生链路同样不成立。

**Manim 四件套核验小结**：四个中三个红档（两个无许可声明、一个 NC）——**Manim 训练数据缺口真实存在**。替代建议：以 Manim Community 官方文档/示例（MIT 代码）自行构建合成对，生成器使用非 Claude API（Qwen4-35B-A3B 老师 API 即可），彻底规避第三方 ToS 与许可风险。

## 4. 遗留事项（移交 team-lead 决策）

- 黄档 8/6/7 的「逐源核验/披露义务」落实需要写入模型卡模板与数据管线（T1.5 之后的工作项）。
- svg-animal-illustrations（CC0+Claude）是否申请 Anthropic 书面许可，属商业决策，成本-收益上建议直接弃用（1.4k 行）。
- 若项目定位确认为非商用研究，ManimBench-v1 可解锁为黄档，需 team-lead 确认项目商用口径。

---

## 5. GitHub Manim 源补充调研（CP1-T1.4 后续）

调研日期：2026-12-28。撰写：gstack-investigator。全部许可证状态经 WebSearch 对 GitHub 仓库页面/官方文档逐一查证（查证日期 2026-12-28），不接受旧印象。口径与第 0 节一致：绿 = 可直接商用；黄 = 附条件；红 = 排除（无 LICENSE、NC、copyleft 白名单外、闭源厂商 ToS 链路不通）。

### 5.1 重大新事实：3Blue1Brown 源码许可证状态（终局确认）

- **3b1b/videos**：GitHub 徽章与 README 明示 **CC-BY-NC-SA-4.0**（LICENSE.txt 于 2024-10-15 加入，README 同步声明「the contents of this repository are available under CC BY-NC-SA 4.0」）。规模约 53,000 行、143 个 scene 类（ManiBench 论文实测口径，2015–2026 年度目录齐全，更新活跃至 2026-12）。
- **结论**：🔴 **商用口径排除**。历史印象「无许可证/仅非标声明」已过时——现在是明确的 NC+SA，比无许可证更硬的排除理由。规模虽是全 GitHub 最大 Manim 场景库，但一步不能碰。
- 连带排除：**calesthio/OpenMontage** 内 manimgl-best-practices skill（自认改编自 3b1b/videos，CC-BY-NC-SA）→ 🔴。
- 连带排除：**nabin2004/ManiBench**（GitHub + HF 数据集，2026 新出，arXiv 2603.13251）：基准题目与参考代码直接源自 3b1b ManimGL 源码分析 → 上游 NC 传染 → 🔴。
- 连带排除：**SuienS/manim-fine-tune-v1**（ManimTrainer/ManimAgent，NeurIPS 2026 workshop）：README 明示 **License: CC-BY-NC-SA-4.0**，且基于 ManimBench → 🔴。
- **3b1b/3Blue1Brown.com**：LICENSE 为「Copyright © 2021–2026 3Blue1Brown LLC. All rights reserved.」全保留声明 → 🔴。
- **3b1b/manim（ManimGL 引擎本体）**：MIT，但属引擎库而非场景语料，且 README 警告「from_3b1b 目录文件版权归 3Blue1Brown」——引擎本身不是训练对来源，仅作运行环境。
- **nipunramk/Reducible**（91 fork 的知名频道源码仓）：仓库页面**无 LICENSE 资源声明** → 🔴（无许可一律排除）。

### 5.2 Manim Community 官方组织（17 仓库逐个核验）🟢 主力绿档区

| 仓库 | 许可证 | 对本项目的价值 |
|---|---|---|
| ManimCommunity/manim | MIT（双重 MIT：LICENSE=3b1b LLC + LICENSE.community=社区） | **核心**。docs/source/examples.rst「Example Gallery」847 行、约 50+ 最佳实践场景；官方 landing page 明文「**All content of the docs is licensed under the MIT license**. Feel free to use this code in your own projects!」；reference manual 各模块文档内嵌数百个小示例，同受 MIT 覆盖 |
| ManimCommunity/jupyter_examples | MIT | binder 示例 notebook，约 10–20 个可运行教学场景 |
| ManimCommunity/manim-tweets | MIT | 官方推特的 manimation 源码，独立小场景集（规模小） |
| ManimCommunity/manim_editor | MIT | 编辑器应用，非场景语料 |
| ManimCommunity/manim-voiceover | MIT | 旁白插件，非场景语料 |
| ManimCommunity/DiscordManimator | MIT | 渲染 bot，非场景语料 |
| ManimCommunity/manim-plugintemplate | MIT | 插件模板，非场景语料 |
| ManimCommunity/manim-website | BSD-3-Clause | 网站前端，非场景语料 |
| ManimCommunity/plugins-site | MPL-2.0 | 白名单外（弱 copyleft），非场景语料，排除 |
| ManimCommunity/awesome-manim | 清单本身无代码 | 仅作索引（见 5.4） |

**指令来源设计**：Example Gallery 每个场景自带 `.. manim::` 指令名 + 分类标题（Basic Concepts / Animations / Plotting / Special Camera Settings / Advanced Projects）+ 文档字符串——「分类标题 + 场景名」可直接作 instruction，代码为 output，质量最高、零许可风险。

### 5.3 绿档第三方仓库（逐仓核验）

1. **Scorpio69t/teach-math-with-manim** — 🟢 **MIT**。图书《Manim，让数学看得见》官方配套仓（2026，国内首部 ManimCE 实战书）：**65 个完整教学动画案例**（38 个免 LaTeX），含模板与工具脚本，ManimCE 0.21。instruction 来源：案例名 + examples/README 分类 + 书目章节结构。**目前查到的最大单仓绿档教学场景集**。
2. **helblazer811/ManimML** — 🟢 **MIT**（LICENSE.md，2022 起）。ML 概念可视化原语库（NN/CNN/VAE/GAN/扩散/决策树），examples 目录 + README 内嵌完整场景代码；有 arXiv 论文背书，科普动画方向高度对口。规模：约 20–30 个示例场景 + 组件用法片段。
3. **awesome-skills/manim-skill** — 🟢 **MIT**。2026 年新出，约 18 个 examples 场景（排序/流程图/波形叠加/Bézier/3D 分解等），每个带 README 中文说明——天然的「说明→代码」对结构。
4. **manim-kindergarten/manim_document_zh** — 🟢/🟡 **CC-BY-4.0**。中文 Manim 教程文档（五讲：坐标变换/几何类/颜色/SVG 文字/坐标系），含大量代码片段。商用允许，条件 = 署名（同 1.1 的 CC-BY 义务处理）。中文科普语料稀缺，建议保留。
5. **sgalkina/animations** — 🟢 **MIT**。Jupyter notebook 形式的教学动画（23 commits，规模小，数十场景）。Deep Learning That Works 频道。
6. **Ziyi-star/Manim** — 🟢 MIT，微型（数列/积分/导数几个场景）。可忽略量级。
7. **marcelo-earth/generative-manim** — 🟢 代码 **Apache-2.0** / 🔴 其内置数据集。仓库含 `training/` 完整 SFT→DPO→GRPO 管线与 `benchmarks/tasks/core_v1.jsonl` 任务集；**但其 5K+ 训练对由 GPT-4o 扩张生成**（teacher completions = GPT-4o）→ 数据部分落 OpenAI ToS 竞品训练限制，按 0 节同构逻辑🔴；**管线代码本身绿档**，其「渲染器即确定性验证器」的校验框架可直接复用于本项目自建合成对（价值在工程脚手架，不在数据）。

### 5.4 awesome-manim 清单创作者仓库抽查结论

清单为单一 Creators 列表（无分类），共 70+ 创作者。逐个抽查高 star 项后结论：
- 🔴 **manim-kindergarten/manim_sandbox**（513 star）：GitHub 徽章为 MIT，但 README「代码使用声明」明文「**禁止未经允许将本项目的代码用作其他商业行为**」「代码主要用作大家交流学习使用」——**MIT 文件与 README 附加限制冲突**。按本项目规则（「仅供学习」类按非商用排除 + 许可冲突保守处理）→ **红档排除**。教训：徽章≠可商用，必须读 README 声明。
- 🔴 **xiaoxiae/videos**（93 star，341 commits，20+ 图论/算法视频工程）：GPL-3.0 → copyleft 白名单外，排除。
- 🔴 **chilaochen/manim_projects**：GPL-3.0 → 排除。
- 清单内其余多数创作者个人仓（MathinkYT/manim_videos、vcubingx 等）未逐一核验或未见明确许可徽章 → 在人工逐仓确认前默认红档，不作为预估依据。

### 5.5 2026 年新出现的 Manim 数据/训练仓库

- **nabin2004/ManiBench**（2026，arXiv 2603.13251）：🔴（上游 NC，见 5.1）。
- **SuienS/manim-fine-tune-v1**（2025–2026，NeurIPS 2026 workshop 论文配套）：🔴（CC-BY-NC-SA）。
- **Ezhovnik/Prompt2Scene**（2026-05）：Qwen2.5-Coder-3B 微调 + DPO，数据混合自 HF/Kaggle 开源集 + 手工补充；**仓库无 LICENSE** → 🔴（权利不明 + 上游混杂）。
- **marcelo-earth/generative-manim**：见 5.3 第 7 条（代码绿、数据红）。
- **结论**：2026 年社区明显在补 Manim 文生码这个缺口，但**新出的数据集无一绿档**——全是 NC、无许可或闭源厂商蒸馏。缺口确认，自建是唯一干净路线。

### 5.6 准入汇总与样本量预估

**绿档可用源 Top3：**

| # | 源 | 许可证 | 代码规模估计 | 可构造样本 |
|---|---|---|---|---|
| 1 | ManimCommunity/manim 官方文档体系（Example Gallery 847 行 + reference manual 内嵌示例 + jupyter_examples + manim-tweets） | MIT | ~300–500 个独立场景/片段 | 去重、可渲染过滤后 ~250–400 对，instruction 从分类标题+场景名+docstring 直接提取，质量最高 |
| 2 | Scorpio69t/teach-math-with-manim | MIT | 65 完整案例（38 免 LaTeX） | ~65 对（可参数化变体 ×2–3 → 130–200），中文教学指令现成 |
| 3 | helblazer811/ManimML + awesome-skills/manim-skill（合并计） | MIT | ~40–50 示例场景 + 组件片段 | ~40–60 对，ML/算法科普方向补充 |

辅助绿档：manim_document_zh（CC-BY-4.0，~50 片段，需署名）、sgalkina/animations（MIT，~20）、Ziyi-star/Manim（MIT，微量）。

**预估可构造样本总量（纯人工源）**：去重后 **~400–700 对**（含参数化变体上限）。**不够 CP3 的 1K 条下限**（缺口约 300–600，且纯人工源主题分布偏窄：基础几何/图论/ML，缺科普叙事类长场景）。

**兜底配比建议（老师 API 自建合成对，达到并超过 1K）：**
- 老师 API：**Qwen（非 Claude、非 GPT 系闭源）**，规避 0 节 ToS 链路问题；
- 配比：**人工绿档种子 ~30%**（250–300 条：官方 Gallery + teach-math-with-manim 改写/泛化）**+ 老师 API 合成 ~70%**（700–900 条：以绿档场景为 few-shot 种子，按科普主题清单×难度×画面要素网格采样生成）；
- 质量闸门：全部样本过渲染验证（可直接复用 generative-manim 的 Apache-2.0 验证器脚手架：隔离临时目录 + `manim -ql` 超时渲染 + pass/fail），失败即弃，预计通过率 60–70% → **最终交付 ~1.2–1.5K 条**；
- 该配比同时规避：无许可上游（全部种子绿档）、Claude/GPT ToS（老师为 Qwen）、NC 传染（已排除 videos/ManiBench/manim_sandbox）。

### 5.7 本节结论一句话

GitHub 上许可证干净的 Manim 场景源集中在 **Manim Community 官方组织（MIT）** 与 **少量 2026 年新兴 MIT 教学/可视化仓**，合计可支撑约 400–700 条干净种子；3b1b/videos 已明确 NC 排除，2026 新数据集全部红档；1K 下限需以「绿档种子 30% + Qwen 老师 API 合成 70% + 渲染验证闸门」兜底达成。
