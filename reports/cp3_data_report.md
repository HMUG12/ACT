# CP3 数据集构建报告（PB 提交）

> 日期：2026-08-16 ｜ 执行人：程序员B（PB） ｜ 审查人：评审B（RB，T3.4）
> 对应指令：#REAL-016 CP3 开工命令（T3.1 / T3.2 / T3.3）

---

## 1. 交付总览

| 任务 | 内容 | 输出（F:\memora_data\processed\） | 状态 |
|---|---|---|---|
| T3.1 | TinyStories 清洗与 token 化 | `pretrain/train.jsonl`、`pretrain/val.jsonl` | 全量处理完成 |
| T3.2 | EmpatheticDialogues + 中文高情商格式化 | `empathy/empathy_{train,val,test}.json` | 完成 |
| T3.3 | 自定义角色数据 schema 脚本 | `role/role_template.json` | 完成 |

统一 schema：`scripts/data_schema.py`（`schema_version: 1.0`），三条规范：
- `pretrain`：必须提供 `text`（纯文本，无 prompt/response）
- `empathy` / `role`：必须提供 `prompt` + `response`，`text` 由 `User: {prompt}\nAssistant: {response}` 自动拼接
- 每条样本含 `id / type / text / prompt / response / metadata`；`metadata.split` 标记 train/val/test

---

## 2. T3.1 TinyStories 预训练语料

**脚本**：`scripts/prepare_tinystories.py`

**流程**：
1. hf-mirror 镜像流式加载 `roneneldan/TinyStories`（train split，2.1M+ 条）
2. 清洗：HTML 标签去除 → 控制符去除 → 空白规范化 → 连续换行压缩
3. 长度过滤：100 ≤ 字符数 ≤ 4000
4. token 化：`EleutherAI/gpt-neo-125M`（vocab=50257，与 MemoraModel 对齐），超长截断 max_seq=512
5. 划分：val_ratio=0.005（seed=42 可复现），落盘 JSON Lines

**全量统计**（summary.json，含去重后）：

| 指标 | 数值 |
|---|---|
| 原始读取 | 全量（流式，~2.12M 条） |
| 清洗通过 | 2,118,958 |
| token 化成功 / 失败 | 2,118,958 / 0 |
| 长度过滤丢弃（短/长） | 243 / 518 |
| 去重（train，保留首现） | 2,108,393 → 1,791,382（剔除 317,011） |
| val 泄漏剔除（与 train 重复） | 10,565 → 7,443（剔除 3,122） |
| train 条数（去重后） | 1,791,382 |
| val 条数（去重后） | 7,443 |
| 总 token 数 | 391,098,083 |
| token 长度（中位/最大） | 191 / 512 |
| 全量耗时 | 2885.9s（约 48 分钟） |

> 说明：TinyStories 原始语料含约 15% 重复/变体故事，按 T3.4「去重」要求执行后处理
> （`scripts/dedup_pretrain.py`），并跨 train/val 剔除泄漏样本。

**小批量自测**（`--limit 200`，已通过）：清洗 200 / token 化成功 200 / 失败 0；train 199 / val 1；总 token 39,187；耗时 69.8s。

---

## 3. T3.2 共情 SFT 数据

**脚本**：`scripts/prepare_empathy.py`

**流程**：
1. 解析 parlai 官方 `empatheticdialogues` CSV（train/valid/test 三文件）
2. **转义还原**：`_newline_→\n`、`_comma_→,`、`_tab_`、`_pipe_`、`_underscore_`（长转义先还原，避免二次误替换）
3. 按 `conv_id` 分组，相邻不同说话人配对为 `(prompt, response)` 共情对
4. 长度过滤：prompt 4-600 字符、response 2-600 字符
5. 内置中文高情商共情样例 40 条（覆盖悲伤/沮丧/焦虑/愤怒/孤独/喜悦/疲惫/委屈/迷茫等 20+ 情绪）
6. 统一 schema 输出，split 严格隔离

**统计**（summary.json）：

| 来源 | 样本数 |
|---|---|
| EmpatheticDialogues | 76,328 |
| 中文高情商（chinese_hq） | 40 |
| 合计 | 76,368 |

| split | 条数 | 长度中位（字符） | 长度最大 |
|---|---|---|---|
| train | 58,734 | 136 | 991 |
| val | 9,257 | 150 | 790 |
| test | 8,377 | 159 | 666 |

**质量验证**：转义符残留 0（全文件 grep `_comma_|_newline_|_underscore_|...` 无匹配）；`emotion` 标签保留（如 sentimental、悲伤、焦虑）；中文样例 30 条在 train、10 条在 val（seed=42）。

---

## 4. T3.3 自定义角色数据

**脚本**：`scripts/prepare_role_data.py`

**统计**：**20 角色 × 5 轮 = 100 条**（满足 CP5「≥20 角色」要求）

角色清单：毒舌 / 温柔 / 傲娇 / 书呆子 / 元气 / 高冷总裁 / 慈祥长辈 / 神秘占卜师 / 猫娘 / 腹黑 / 忠犬男友 / 精灵古怪 / 沉稳大叔 / 羞涩学妹 / 老顽童 / 冷面剑客 / 治愈系小姐姐 / 话痨 / 高冷女王 / 科技宅

每条样本含 `metadata.role_name` + `metadata.persona`（角色人设描述），供 CP5 角色一致性训练与评估使用。

---

## 5. 数据隔离性

- 三类数据物理隔离于三个目录，`type` 字段互不交叉（pretrain / empathy / role）
- 共情数据 train/val/test 按源文件天然分割（EmpatheticDialogues 官方 split），无随机洗牌泄漏
- 预训练 val 0.5%（~1 万条）仅用于预训练验证，**不参与任何 SFT/角色微调**
- 角色数据全部标记 train（模板数据，不参与泄漏评估）

---

## 6. 质量自检

`scripts/check_data_quality.py` 检查项：存在性 / schema 校验（抽样 2000/集）/ 长度分布 / 隔离性 / 空文本 / 重复率。

自检结果（2026-08-16，30 项全部 PASS）：

| 检查项 | 结果 |
|---|---|
| 6 个文件存在性 | PASS |
| schema 校验（6 文件，抽样 2000/集） | PASS（错误 0） |
| 空文本 | PASS（0） |
| 隔离性（pretrain/empathy/role type 不交叉） | PASS |
| 重复率（去重后） | PASS（pretrain_train 1,791,382→唯一 1,791,382） |
| **总样本** | **1,875,293 条** |

---

## 7. 待 RB 审查要点（T3.4）

1. TinyStories 全量统计真实性（summary.json 可复核）
2. 共情数据转义还原正确性、情绪标签分布
3. 三类数据隔离性
4. 中文数据占比说明：共情中文 40 条、角色 100 条，其余为英文——CP5 前建议评估中文语料补充需求（见 #RB-005 前瞻提示：中文 tokenizer 效率）

---

## 8. 环境与可复现性

- 数据根目录：`F:\memora_data`（PD 终裁 #REAL-009）
- 脚本全部可复现：`python scripts/prepare_tinystories.py` / `prepare_empathy.py` / `prepare_role_data.py`
- Windows DLL 规避：所有数据脚本先 import pandas 再 import torch
