# CP8e：插画训练样本补 `<title>` 的数据修复（零 API 成本）

**日期**：2027-01-02
**触发**：CP8d（`reports/cp8d_repetition_penalty_paired_v1.md`）实测 adapter 插画 5 题写完、4 题过渲染验证，5/5 却因缺 `<title>` 被判失败；根因是训练集 167 条 `A_svg_illustration` 只有 1 条带 `<title>`，且 0 条提示词提过这个要求。

## 1. 改了什么

脚本：`scripts/train_d1/fix_illus_title.py`（纯标准库、确定性、可重建）。

| 改动 | 范围 | 内容 |
|---|---|---|
| 提示词 | 155 条 `A_svg_illustration` | 在「输出：」行前插入 `标题：在 <title> 中写入「{主题}」。`（主题取自提示词里已有的 `主题：X` 行） |
| 输出 | 154 条新增 + 1 条改写 | 首个 `<svg ...>` 开标签后插入 `<title>{主题}</title>`；原本带英文标题的 1 条把标题文本改写成中文主题 |
| 不动 | 其余 2,108 条 | 逐行逐字段相等（脚本内 assert） |

## 2. 校验（脚本内置 assert + 文件 md5）

- 行数 2,275 不变；subtask 分布不变（A_svg_illustration 仍 167）。
- 155 条修后输出全部通过 `xml.etree` 解析；`<title>` 文本 == 提示词里的主题原文；提示词含 `在 <title> 中写入「…」`。
- 155 条补丁重建还原 md5 一致：`mini_sft_v2_title.jsonl` = `3db4a0bdab1f16f5d82e27dd23070bcf`。

## 3. 另发现：12 条 XML 不可解析的插画样本（未修复，已标记）

167 条里 12 条（原始索引 219 / 334 / 633 / 636 / 664 / 842 / 906 / 1041 / 1075 / 1114 / 1500 / 1930）输出的 SVG 本身就不是合法 XML，且全部缺 `</svg>`（截断）。它们既学不到 `<title>`，还会教模型「写到一半就停」。

脚本 `--drop-malformed` 额外产出 `mini_sft_v2_title_clean.jsonl`（2,263 行，删掉这 12 条，md5 `f7f2cdb6e48816ee440eb12ba7877268`）。**是否采用 clean 版需拍板**：采用后 A 类 1,946→1,934、认知占比 15.63%→14.54%，冻结台账数字要同步改。

## 4. 产物

| 文件 | 是否入库 | 说明 |
|---|---|---|
| `scripts/train_d1/fix_illus_title.py` | 入 git | 规则 + 校验 + `--apply-patch` 重建 |
| `data/memore-d1/train/illus_title_patch.jsonl` | 入 git（1.2MB，155 行） | 紧凑补丁（index + 原 key + 新 user + 新 assistant） |
| `data/memore-d1/train/illus_title_audit.json` | 入 git | 校验结果 + 12 条坏样本明细 + md5 |
| `data/memore-d1/train/mini_sft_v2_title.jsonl` | 不入 git（15.6MB） | `python scripts/train_d1/fix_illus_title.py --apply-patch` 重建 |
| `data/memore-d1/train/mini_sft_v2_title_clean.jsonl` | 不入 git | `--drop-malformed` 产出 |

## 5. 下一步

用哪一版训练（`title` / `title_clean`）定下来后，与 CP8d 的结论一起进重训：v2 全量 2,275 条（或 2,263）× 2–3 轮，云机约 ¥3–5；重训后再跑同一 18 题配对复测（rp 是否保留到时再定，当前冻结口径仍是 rp 关）。
