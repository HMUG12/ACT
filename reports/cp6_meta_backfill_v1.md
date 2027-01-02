# 数据 meta 回填报告（v1 · §1.5.3 来源标记硬闸）

**日期**：2027-01-02
**范围**：`mini_sft_v2.jsonl`(2,275) / `mini_sft_v2_all.jsonl`(2,483) 的 `meta.source` / `meta.model` / `meta.channel`
**结论**：✅ 2,483 / 2,483 行三字段齐全且逐行可溯源；训练内容、顺序、配比一律未动；冻结文件未改写，另出 tagged 文件 + 可重建补丁

---

## 1. 问题与做法

冻结口径 §1.5.3 硬闸：「每条必须有 `subtask`、`meta.source`/`meta.model`/`meta.channel`；缺来源标记的行不得进入正式训练集」。回填前：

- v1 的 1,999 行（A 1,946 + D 21 + E 32）在 v2 里被统一压成 `meta={"source":"mini_sft_v1"}`，缺 `model`/`channel`，原来源丢失；
- 208 条多模态行缺 `meta.source`（已有 `model=deepseek-v4-pro`、`channel=kourichat-relay`）。

做法（`scripts/train_d1/backfill_meta.py`，纯 stdlib、确定性）：

- 以 `sha1(user + "\n" + assistant)` 为键，把 v2 行逐一回溯到原始来源文件；**1,999 / 1,999 全部唯一命中**，0 条靠猜。
- 自蒸馏 359 行：`model` 取源文件 `meta.model`；`channel` 按 2026-12-29 日志与 `run_distill_bulk.py` 端点规则——qwen4-* 走阿里百炼记 `dashscope-qwen`，deepseek-v4-pro 走官方直连记 `deepseek-official`。
- svg-sft-v1-clean 800 行：`source=svg-sft-v1-clean`、`model=n/a`（开源素材库，非模型生成）、`channel=open-dataset`；保留上游来源（openclipart/iconify/…）、license、attribution_required、source_url、author。
- VisCode 840 行：`source=TIGER-Lab/VisCode-Multi-679K`、`model=unknown`（上游未披露生成模型，不编造）、`channel=open-dataset`；保留 license、orig_language、uuid。
- cp5 的 208 条多模态行：补 `source=cp5`（model/channel 原样保留）。

## 2. 回填后来源分布（v2_all，2,483 条）

| 条数 | meta.source | meta.model | meta.channel |
|---:|---|---|---|
| 840 | TIGER-Lab/VisCode-Multi-679K | unknown | open-dataset |
| 800 | svg-sft-v1-clean | n/a | open-dataset |
| 484 | cp5 | deepseek-v4-pro | kourichat-relay |
| 199 | distill:qwen4-35b-a3b | qwen4-35b-a3b | dashscope-qwen |
| 119 | distill:qwen4-max | qwen4-max | dashscope-qwen |
| 41 | distill:deepseek-v4-pro | deepseek-v4-pro | deepseek-official |
| **2,483** | | | |

与 2027-01-01 对账口径一致：开源 1,640（VisCode 840 + svg-sft 800）+ 自蒸馏 359（A 306 / D 21 / E 32）+ CP5 484（文本 276 + 多模态 208）。

## 3. 校验（脚本内置，任一不过即中止）

- 行数 2,275 + 208 = 2,483，与冻结 v2 完全一致；`v2_all` 头部 2,275 行与 `v2` 逐行相等。
- 每行 `messages` 哈希、`subtask` 与回填前逐一相等；`subtask` 分布不变。
- 每行 `subtask`、`meta.source`、`meta.model`、`meta.channel` 均为非空字符串（2,483/2,483）。
- `mix_ledger.py` 跑 tagged 文件输出与冻结台账逐项一致（A 1946 / B 300 / C 35 / D 21 / E 32 / F 112 / G 37；认知 388 = 15.63%；缺口 5,366；未达标）。
- 补丁重建一致性：`--apply-patch`（仅用 v2 + 补丁）与来源池直算产出的两个 tagged 文件 **md5 完全相同**（`mini_sft_v2_tagged.jsonl` b930ab59…、`mini_sft_v2_all_tagged.jsonl` 6fcd0fda…）。

## 4. 产物

| 路径 | 说明 | 入库 |
|---|---|---|
| `scripts/train_d1/backfill_meta.py` | 回填脚本（`--dry-run` / `--apply-patch`） | ✅ |
| `data/memore-d1/train/meta_backfill_patch.jsonl` | 2,207 行补丁（key → 新 meta，738 KB） | ✅ |
| `data/memore-d1/train/meta_backfill_audit.json` | 行数/来源分布/渠道映射审计 | ✅ |
| `data/memore-d1/train/mini_sft_v2_tagged.jsonl` | 2,275 行回填后文本训练集（16.8 MB） | ❌ gitignore，可重建 |
| `data/memore-d1/train/mini_sft_v2_all_tagged.jsonl` | 2,483 行回填后全量（含 208 多模态，17.4 MB） | ❌ gitignore，可重建 |
| 冻结 `mini_sft_v2.jsonl` / `mini_sft_v2_all.jsonl` | 原样未改 | — |

复现：

```bash
python scripts/train_d1/backfill_meta.py --apply-patch      # 用 v2 + 补丁重建 tagged（3 秒）
python scripts/train_d1/backfill_meta.py                    # 从来源池重算 + 重写补丁/审计（约 20 秒，需本地开源池）
```

## 5. 未消项（本次未动）

- **G2 配比/规模仍 No-Go**：回填只补标记，不改条数与构成。
- **v1 29 条历史重复 id**：v2 已按 (user, assistant) 全内容去重，但旧 id 级重复文本未单独复查。
- **CP5 484 条 `channel=kourichat-relay`**：合规灰色，可整批剔除，仍待渠道核实。
