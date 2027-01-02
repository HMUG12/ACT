# CP10：外部数据接收标准（给用户找数据集用）

**日期**：2027-01-02
**现状基线**：`mini_sft_v2_title_clean.jsonl` 2,263 行，其中 1,854 行 ≤4096 token 能进训练（409 条超长被跳过，18%）。

---

## 1. 我们缺什么（按优先级）

| 优先级 | 要什么 | 建议数量 | 关键要求 |
|---|---|---|---|
| **P0** | 中文 SVG 插画（`A_svg_illustration`） | 50–100 条 | 提示词里**写明**「在 `<title>` 中写入「主题」」；输出是纯静态 SVG：合法 XML、带 `<title>`、`</svg>` 闭合、≤6000 字符 / ≤2500 token；**不要** `<animate>` 类 SMIL、不要外链、不要 Inkscape 命名空间/滤镜 |
| **P1** | 中文单文件网页/首页（`A_webui_page`） | 30–50 条 | 单文件 `<!DOCTYPE html>…</html>` 完整闭合；**离线自包含**（不引任何外部 CSS/JS/字体/图片，图标用内联 SVG）；有 CSS/JS 动画；有 `<main>` 和 h1/h2 层级；提示词要写明「单文件、离线、不引外部资源」 |
| **P1** | 认知类短样本：`B_self_eval`（看代码/画面做自评）、`C_fix`（旧代码+批评→改好代码） | 各 20–40 条 | 必须**压到 4096 token 内**（现在这两类 62%–74% 因为太长被丢弃，是最大认知缺口）；输出是 JSON 或纯文本均可 |
| **P2** | SVG 图表（`A_svg_chart`）短版 | ~50 条 | 同上，控制在 4096 内；不急 |
| **P2** | 带确定性时间轴的 SVG 动画（`A_svg_animation`） | 20–40 条 | 必须是 `renderAt(t)` / 时间参数驱动，**不能**用 SMIL 或真实时钟；其余要求同 SVG 规范 |

**不要的**（会直接进隔离区或降级）：
- 许可证不明 / 禁止训练的抓取数据（每个数据集请带 `名称 + 链接 + 许可证`）；
- 只有成品文件、没有「用户要求」文字的（不给 prompt 的纯文件集要另外配提示词，成本高，先别找这种）；
- 只有截图/视频没有可运行代码文本的；
- 含外链 CDN 的页面、含 SMIL 的 SVG、未闭合的坏样本；
- 单条超过 4096 token 的超长代码（除非少量，愿意我们压缩）。

> 语言：英文的 **A 类（SVG/网页）** 也能收（现有开源 1,640 条英文），但中文优先——产品与评测都是中文。
> 不限于网页/插画：**任何**带「用户要求 + 合格代码/JSON 输出」成对的数据都有用，但请标子任务（见下）。

---

## 2. 怎么给（格式）

**推荐：一行一条 JSONL**
```json
{"messages":[{"role":"user","content":"画一幅扁平矢量插画：一棵秋天的枫树，在 <title> 中写入「一棵秋天的枫树」。只输出 ```svg 代码块。"},{"role":"assistant","content":"```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 400 300\"><title>一棵秋天的枫树</title>…</svg>\n```"}],"subtask":"A_svg_illustration","license":"Apache-2.0"}
```

**也接受**（不用改）：
```json
{"instruction": "…用户要求…", "output": "…答案…"}
```
脚本会自动认 `prompt/instruction/question/input` 和 `response/output/answer/completion` 这些键名；子任务可以在行里用 `subtask` 字段，**或者整个文件同一种子任务**，告诉我文件名和类型即可。

每个数据集请告诉我三样：**①叫啥、②从哪来的链接、③许可证**。每行来源不同的话在行里加 `source` 字段。

---

## 3. 收到后我会做什么（0 成本第一步）

新增了入口脚本 `scripts/train_d1/ingest_external.py`，一条命令体检任何外部文件：

```bash
python scripts/train_d1/ingest_external.py --in you.jsonl --name your-ds --license MIT \
  --subtask A_svg_illustration --out data/memore-d1/train/external/your-ds
```

它会输出三份东西：
- `.norm.jsonl`：通过的行（已补 `meta.source/model/channel/license`，可直接进合并）
- `.quarantine.jsonl`：硬伤行（坏 XML、未闭合 html、JSON 不可解析、缺子任务、与现有训练集/内部重复）
- `.audit.json`：总计接收多少、按子任务分布、软标记统计（`too_long` 超长、`missing_title` 缺 `<title>`、`has_smil` 墙钟动画、`external_ref` 外链）、长度分布

自测（合成 5 条：好插画 / 带外链+SMIL+缺 title 插画 / 坏 SVG / 好 E_spec JSON / 重复行）结果：接收 3，隔离 2（`svg_not_closed`、`dup_internal`），软标记 3 个 → 符合预期。

然后：**看 flags 决定修补**（缺 title 的按规则补、超长的压短）→ 并入 v3 → 重训 2 轮 → 跑 48 题 + 18 题 + 自由提示词回归，沿用 Go/No-Go 门（插画 usable ≥6/12、规格 6/6 不退、自由提示词 6 项检查 ≥4 项）。

---

## 4. 现在缺口的底数（对照用）

| 子任务 | v2clean 总 | 4096 内有效 | 备注 |
|---|---|---|---|
| A_svg_illustration | 155 | 126 | 插画评测 12 题当前合格 2 题 |
| A_webui_page | 477 | 460 | 自由提示词 6 项检查原版 3/6 |
| A_svg_chart | 390 | 147 | 被长度砍最多（-62%） |
| A_svg_animation | 112 | 104 | |
| A_animation | 400 | 398 | |
| A_illustration | 400 | 385 | |
| B_self_eval | 92 | **35** | -62% |
| C_fix | 35 | **9** | -74% |
| D_plan | 21 | 15 | |
| E_spec | 32 | 32 | |
| F_code_debug / explain / impl | 26 / 20 / 66 | 26 / 14 / 66 | |
| G_brief_done / followup | 8 / 29 | 8 / 29 | |
| **合计** | **2,263** | **1,854** | 18% 被长度上限跳过 |
