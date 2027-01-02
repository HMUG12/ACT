# CP8e：2,263 行干净版 2 轮重训 + 18 题配对复测结果

**日期**：2027-01-02
**状态**：已完成；云端无进程，产物已拉回本地
**输入**：`data/memore-d1/train/mini_sft_v2_title_clean.jsonl`（2,263 行，md5 `f7f2cdb6e48816ee440eb12ba7877268`，含 CP8e 的 155 条插画 `<title>` 修复、剔除 12 条 XML 不合法样本）

---

## 1. 训练（2 轮）

| 项 | 值 |
|---|---|
| 命令 | `train_mini_qlora.py --data mini_sft_v2_title_clean.jsonl --out out_v2clean_e2 --epochs 2 --max-len 4096 --batch-size 1 --grad-accum 8 --lr 2e-4` |
| 数据 | 2,263 行中 `used=1855`、`skipped(too_long)=408`（>4096 token 被跳，与上一轮同规则）、`avg_len=1645` |
| 步数 | 462 / 464（按累积步收尾）；epoch1 存于 step 231，epoch2 存于 step 462 |
| 异常 | `nan_count=0`；中途 OOM 一次（见 §1.1） |
| 耗时 | 7,236 秒（含重启后重跑）≈ 2 小时；6,101,750 tokens；843 token/s；显存峰值 21.99 GB |

### 1.1 中途 OOM 与处理

- 第一次启动在 step 10～20 之间失败：`torch.OutOfMemoryError: Tried to allocate 2.00 GiB`，allocated 18.50 GB + reserved 3.84 GB（已占未用）→ 属显存分配器碎片，非长度超限。
- 原日志留存 `train_v2clean_e2.oom01.log`；加环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 重启，其余参数不变，顺利跑完。
- 权重本地校验：`epoch1 bbbca8d0…`、`epoch2 3bd1ddb4…`，与云端 md5 一致；清单 `out_v2clean_e2/MANIFEST.md5`。

## 2. 复测结果（18 题，重复惩罚 1.1，预算 4096，与 CP8d 同题面同参数）

| 模型 | 插画合格 | 规格题合格 | 合计 |
|---|---|---|---|
| 基座（原模型） | 3 / 12 | 6 / 6 | **9 / 18** |
| 旧 adapter（v1 数据、1 轮） | 0 / 12 | 6 / 6 | **6 / 18** |
| 新 adapter（v2clean、2 轮） | 3 / 12 | 6 / 6 | **9 / 18** |

### 2.1 新 adapter 插画逐题

| 结论 | 题号 | 说明 |
|---|---|---|
| ✅ 合格 | q02、q07、q10 | 写完闭合、断言全过、渲染通过；1,548 / 2,726 / 2,798 字符，27.5 / 37.0 / 50.6 秒 |
| ✘ 写完但渲染不合格 | q04 | 断言全过；`layout_violation`（元素越界/重叠） |
| ✘ 写完但渲染不合格 | q05、q09 | 断言全过；`frame_determinism`（两次渲染结果不一致） |
| ✘ 仍截断 | q01、q03、q06、q08、q11、q12 | 写到 4096 token 上限（重复循环未止） |

**关键变化**：写完整的 6 题 **6/6 全部通过断言**（`<title>` 与主体中文词都写对）。上一版 adapter 写完整的 5 题 0/5 过断言（全缺 `<title>`）。说明 CP8e 的数据修复目标达成。

### 2.2 规格题（E_spec q43–q48）

6/6 合格，744～1,559 字符，14～32 秒；与上一版持平。

## 3. 结论

1. 数据修复 + 2 轮重训使 adapter 从 6/18 提到 **9/18，与基座打平**（三者对比：旧 adapter 6 / 基座 9 / 新 adapter 9）。
2. 剩下的差距集中在两处，都在插画的画面质量/稳定性，不再是格式：
   - 一半题（6/12）仍然重复循环写到 4096 被截断；
   - 写完的 6 题里有 3 题渲染不过（越界/重叠 1 题，两次渲染不一致 2 题）。
3. 评测口径未改动（rp 仍为诊断参数，冻结协议默认 rp 关）；本轮所有对比都统一在 rp=1.1 下进行。

## 4. 产物

- 结果：`data/memore-d1/train/eval_cp8e/{rp11_adapter_v2clean.json, score_adapter_v2clean.json, run.log, state.txt}`
- 权重：`data/memore-d1/train/out_v2clean_e2/{epoch1,epoch2}`（本地，不入 git；md5 见 `MANIFEST.md5`）
- 日志：`data/memore-d1/train/train_v2clean_e2.log`、`.oom01.log`
- 复测脚本：`scripts/train_d1/run_eval_cp8e_watch.sh`

---

**补注（2027-01-02 CP9-P0 重评）**：评分器加了 SMIL 确定性判定后（见 `reports/cp9_p0_results_v1.md` §P0-4），新 adapter 的 18 题成绩由 9/18 修正为 **8/18**（q07 含 13 处 SMIL 墙钟动画被稳定判失败），插画合格 2/12（q02、q10）；基座仍 9/18、旧 adapter 仍 6/18。本文其余数据（插画写完 6 题 / 断言 6/6 过 / 训练数据）不受影响。
