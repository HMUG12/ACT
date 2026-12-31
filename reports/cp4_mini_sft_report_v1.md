# CP4 迷你首训验收报告 v1（2026-12-29）

## 一、结论

✅ **训练链路打通，旧口径下微调有效**：同为 6 条固定验收题，旧验证器判定 **基座 0/6 → epoch2 LoRA 5/6**。0 NaN，标签对齐正确，成本约 ¥1.8。

> **2026-12-31 复验更正**：验证器新增 `code_complete` 并收紧后，用同一批已保存输出重跑，结果为 **基座 0/6、epoch2 2/6 usable**。epoch2 剩余 4 条均卡在 `code_complete`（围栏/截断），不是渲染门退化。历史 5/6 不再作为当前验收结论；详见 `reports/data/eval_base_reverify.log`、`eval_epoch2_reverify.log`。

## 二、配置与实测

| 项 | 值 |
|---|---|
| 基座 | GLM-4.6V-Flash（9B Dense，MIT，128K，偏离 C1 已登记） |
| 算力 | 云端 RTX 4090D 24G（hb01-ssh.gpuhome.cc:31523） |
| 方式 | 4-bit NF4 QLoRA，显式 `target_modules` 七层，`USE_HUB_KERNELS=NO` |
| 可训参数 | 34,785,280（0.34%） |
| 数据 | `mini_sft_v1.jsonl` 1,999 条 → 有效 1,524 条（475 条超 3072 token 滤除），avg_len 1485 |
| 训练 | 2 epoch，380 步（grad_accum 8，lr 2e-4 cosine），4,524,790 tokens |
| 实测性能 | 13.28 s/step · 894.7 tok/s · VRAM 峰值 19.73G · 0 NaN · 5057.2 s（84.3 min） |
| 产出 | `/root/rivermind-data/poc/train/out/epoch1`、`epoch2`（各 133MB LoRA adapter） |

初始 loss 0.1324（ln(V)=11.927），grad_norm 全程 0.15~0.38，无发散。日志：`train_mini_qlora.py` 逐 10 步 JSON 事件。

## 三、验收对照（2026-12-29 旧口径；同一组 6 题，greedy，max_new_tokens=1400，本地 4-Gate 渲染验证器判定）

| # | 任务 | 基座（无 adapter） | epoch2 LoRA |
|---|---|---|---|
| 1 | SVG 插画：橘猫 | FAIL `layout_violation` | **PASS** |
| 2 | SVG 插画：雪山木屋 | FAIL `layout_violation` | **PASS** |
| 3 | SVG 动画：红球移动 | FAIL `render_success` | **PASS** |
| 4 | SVG 动画：月亮升起 | FAIL `animation_activity`（死动画） | FAIL `animation_activity`（死动画） |
| 5 | WebUI：天气卡片 | FAIL `layout_violation` | **PASS** |
| 6 | WebUI：作品集页 | FAIL `layout_violation` | **PASS** |
| **合计** | | **0/6** | **5/6** |

产物：`data/memore-d1/train/eval/eval_base.json`、`eval_epoch2.json`；验收脚本 `scripts/train_d1/eval_mini_qlora.py` + `verify_eval_outputs.py`。

## 四、解读与下一步

- 基座主要死在 `layout_violation`（越界）——迷你集里的「防溢出 CSS 配方」和确定性四铁律被模型学到，直接带来旧口径 0→5 的跃升；但新口径下 4 条代码完整性失败，说明“能渲染”不等于“写完整”。
- 画布/视口越界类约束是短周期 LoRA 最容易吸收的能力；**认知层（B 感知 / C 修正）本次没有数据、零覆盖**，不能据此推断认知能力。
- 5/6 只是 6 题冒烟验收的旧口径结果，当前严格口径为 2/6，样本量也小；进入 CP4 正式训练前仍需按企划书补齐 B/C 数据与扩大评测题集（CP1 8 指标）。
- 云机仍开机计费（¥1.25/h），如暂不继续实验，可在控制台关机；数据盘 `/root/rivermind-data` 跨实例保留，adapter 与权重不会丢。
