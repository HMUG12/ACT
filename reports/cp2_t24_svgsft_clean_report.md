# CP2-T2.4 svg-sft-v1 清洗报告

**日期**：2026-12-28
**输入**：data/memore-d1/svg-sft-v1/train.jsonl (77,865) + val.jsonl (755) = 78,620
**输出**：data/memore-d1/svg-sft-v1-clean.jsonl (77740 条)

## 过滤漏斗

| 阶段 | 条数 |
|---|---|
| 读入 | 78620 |
| 丢弃-消息结构不符 | 0 |
| 丢弃-无 SVG 内容 | 0 |
| 丢弃-许可证不在白名单 | 0 |
| 丢弃-超出 token 上限(5700） | 880 |
| 丢弃-重复(内容哈希) | 0 |
| **保留** | **77740** |

## 保留集画像

| 维度 | 分布 |
|---|---|
| 任务子类 | 动画 10994 / 图标 29886 / 插画 30924 |
| 许可证 | {'Apache-2.0': 30467, 'CC0-1.0': 21024, 'MIT': 16994, 'CC-BY-4.0': 4409, 'Public-Domain': 4346, 'ISC': 323, 'Unlicense': 110, 'BSD-3-Clause': 67} |
| 来源 | {'iconify': 20269, 'sagoge': 18545, 'svgrepo': 16332, 'clker': 10534, 'openclipart': 6337, 'svg-sophia': 5723} |
| token 分位 | p50=995 / p90=3881 / p99=5455 / max=5700 |
| CC-BY 需署名 | 4409 条（attribution_cc_by.tsv 已留存） |

## 说明

- 全部许可证为宽松型（Apache/CC0/MIT/CC-BY/Public-Domain/ISC/Unlicense/BSD-3）→ 绿档，可商用可衍生
- 本集仅覆盖企划书五类任务中的 **A 类（生成）**，占目标配比 ≤40% 中的一部分
- B/C/D/E 四类认知任务无开源现成数据 → 必须老师 API 自建（CP3 执行）
- 清洗脚本：`scripts/cp2/clean_svgsft.py`（确定性、可复跑）
