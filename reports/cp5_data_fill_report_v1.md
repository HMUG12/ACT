# CP5 数据补齐报告（v1，2026-12-31）

## 目标

用中转站里**法律允许蒸馏**的模型，把本地 D1 小模型训练集缺的认知层与代码类数据补齐：
B 自评 / C 修正 / F 代码 / G 简短回复 / 多模态视觉认知，并全部经过本地机器校验才入库。

合规边界（沿用 `reports/compliance_check_distill_api_v1.md`）：
- 仅调用 `deepseek-v4*`（经 kourichat 中转），所有行 `meta.channel="kourichat-relay"`、`meta.family="deepseek"`，可整批剔除
- Gemini / Grok / GLM / Step / MiniMax 一律未调用
- 每类生成物带机器校验（验不过不入库）

## 产出统计

| 类别 | 生成/落盘 | 校验通过 | 入 v2 | 说明 |
|---|---|---|---|---|
| B-4 自评 `self_eval` | 112 | 112 | 92 | 正负混合（61 真值通过 / 51 失败），平均 Gate 一致率 0.739、34 条全对、17 条 <0.6；合并器丢弃 20 条 `truth_mismatch` |
| C 修正 `fix` | 166 生成 / 35 通过 | 35 | 35 | 失败产物 → 自评批评 → 修复 → 4 Gate 重验，21% 通过率；主因 render/layout 仍不过 |
| F-1 实现 `code_impl` | 70 | 66 | 66 | node 断言实跑 |
| F-2 调试 `code_debug` | 60 | 26 | 26 | 植入 bug → 症状 → 修复，node 实跑 |
| F-3 解释 `code_explain` | 20 | 20 | 20 | JSON 解释校验 |
| G 简短 `brief_done` | 165（旧文件含两类）| 165 | 8 | 长度 ≤25 字 |
| G 追问 `brief_followup` | 同上 | 同上 | 29 | ≤40 字；旧 16 条超长被过滤 |
| B-1 空间 `mm_spatial` | 80 | 80 | 80 | 多模态，单独文件 |
| B-2 动态 `mm_dynamics` | 49 | 48 | 48 | 1 条精确角度幻觉被过滤 |
| B-3 审美 `mm_aesthetic` | 80 | 80 | 80 | 多模态，单独文件 |

合并去重丢弃：`cp5_dup` 112（与旧自评重复）、`G_followup` 超长 16、`F_code_debug` 26、`F_code_impl` 4、`mm_dynamics` 1、`B_self_eval` 20。

## 训练集构成（重建后）

- `data/memore-d1/train/mini_sft_v2.jsonl`：**2275** 条纯文本
  - v1 老数据 1916 条（A 动画/插画/SVG/图表/WebUI、D 规划、E 规格）
  - CP5 新增文本 359 条（B 92 / C 35 / F 112 / G 37）
- `data/memore-d1/train/cp5_mm_v1.jsonl`：**208** 条多模态（mm_spatial 80 / mm_dynamics 48 / mm_aesthetic 80）
- `data/memore-d1/train/mini_sft_v2_all.jsonl`：**2483** 条（文本 + 多模态合并）

## 费用

落库行可统计到的中转调用：输入 1,093,350 tokens，输出 353,989 tokens，账面约 **$0.318（≈¥2.3）**；
含被筛掉的生成、自评/修复中间调用，总花费仍远低于预算（个位数美元级）。

## 验证器与训练侧同步改动

- `scripts/verify/metrics.py`：单帧空白页必须失败（仅多帧允许末帧空白）；`check_code_complete` 堵住“包装器补完整截断片段”的绕过；29 个单测通过
- `scripts/train_d1/train_mini_qlora.py`：支持多模态样本（`pixel_values`/`image_grid_thw`/`mm_token_type_ids`）、`logits_to_keep` 尾部裁剪、`--loss-on-assistant`
- 自评真值校准：`detailed_truth` 改取 `passed` 字段，`gate_agreement` 真实写入

## 已知限制

- `fix` 通过率 21%：C 修正样本量少（35），后续可换更强 teacher 或对 render/layout 失败做专门模板
- 自评一致率均值 0.739：`layout_violation` 误判最多（59 次），是后续校准时最该盯的门
- 4096 全量 QLoRA 已完成（1681 条、210 步、0 NaN、adapter 已双份归档），8192 仍 OOM

## 复现

```bash
CP5_KEYFILE=scripts/distill/.api_key_kouri_active CP5_ITEM_WORKERS=8 \
  python -u scripts/distill/run_distill_cp5.py --parts fix --n-fix 120
python scripts/train_d1/build_mini_dataset_v2.py
```
