# CP7 路线 C 执行计划：不再补数据，先把 48 题评测结果做出来

**日期**：2027-01-01
**决策**：用户拍板 —— **路线 C**（不再补数据、先出结果）；**API 通道暂不补**（DashScope 欠费、kourichat 全 401）。
**前置状态**：数据维持 v2（2,483 条），G2 如实记 **No-Go**；本轮不新增训练数据。

---

## 1. 冻结的现状

| 项 | 值 |
|---|---|
| 训练集（记录口径） | `data/memore-d1/train/mini_sft_v2_all.jsonl` **2,483 条**（文本 2,275 + 多模态 208） |
| 配比（`mix_ledger.py`） | A 1,946 / B 300 / C 35 / D 21 / E 32 / F 112 / G 37；核心 2,334；认知类 388 = **15.63%** |
| 判定 | **G2 不满足（No-Go）**；A 83.38%（>40% 上限）、缺 5,366 条 |
| CP6 冒烟 12 行（D3/E2/F2/G5） | **不并入正式集**，只留在 `data/memore-d1/distill/cp6/` 备查（渠道欠费，未做批量） |
| 已有 adapter | `out_full4096/epoch1`（v2 文本 1,681 条 @4096、1 epoch；本地 F 盘双份；云端预期在 `/root/rivermind-data/poc/train/out_full4096/epoch1`，**需现场确认**） |
| 48 题题库 | `scripts/train_d1/question_bank_v1.jsonl`（48 行，A_svg_illustration 12 / A_svg_animation 12 / A_webui_page 12 / D_plan 6 / E_spec 6；282 条断言；主题词对 2,483 训练集碰撞 0） |

---

## 2. 路线 C 的交付目标

1. **48 题配对评测**：基座（无 adapter）vs 训后（`out_full4096/epoch1`），同题库、同 `max_new_tokens=3000`；产出 usable 率 + Wilson 95% CI + 精确 McNemar 双尾 p（总体 + 5 个子类）。
2. **不默认重训**：`out_full4096/epoch1` 即"训后"即可完成对比；若想再要"含多模态 v2_all 重训一版"，另加约 1 小时云时（4096、含 208 多模态行，峰值显存 22G 级别）——默认不做。
3. **报告如实写**：G2 No-Go、配比缺口、偏离单 D-CP1-001/002/003 未签、G1/G5 待签；**不宣称**配比/认知类达标、不宣称 MoE、不宣称 8GB 能跑 32K。

---

## 3. 云端执行（一次跑完，约 1.5 小时，≈¥2）

**上传包已备好**：`data/memore-d1/_upload/cp7_eval_bundle.tgz`（9.4KB，含 `eval_bank.py` 更新版、`run_eval_cloud.sh`、`question_bank_v1.jsonl`）。

```bash
# 1) 上传 + 解压（云机 /root/rivermind-data/poc/train/）
pscp data/memore-d1/_upload/cp7_eval_bundle.tgz root@<云机>:/root/rivermind-data/poc/train/
ssh root@<云机> "cd /root/rivermind-data/poc/train && tar xzf cp7_eval_bundle.tgz && ls cp7_eval_bundle"

# 2) 确认 adapter 在不在（不在就从本地传 139MB，约 1 小时；或重训约 56 分钟，二选一）
ssh root@<云机> "ls -la /root/rivermind-data/poc/train/out_full4096/epoch1 | head"

# 3) 一把跑完：基座 + adapter
ssh root@<云机> "cd /root/rivermind-data/poc/train && bash cp7_eval_bundle/run_eval_cloud.sh"

# 4) 拉回产物（各 ~100-200KB，单次 pscp 即可）
pscp root@<云机>:/root/rivermind-data/poc/train/eval_cp7/eval_bank_base.json     data/memore-d1/train/eval_cp7/
pscp root@<云机>:/root/rivermind-data/poc/train/eval_cp7/eval_bank_adapter.json  data/memore-d1/train/eval_cp7/
```

脚本特性（本轮加固）：
- `USE_HUB_KERNELS=NO` + 关闭 thinking（带 `TypeError` 回退，与已验证的 `context_probe.py` 同写法）；
- **逐题落盘 + 断点续跑**（同 adapter 再跑会自动跳过已完成题；`--no-resume` 强制重跑），云机按小时计费，中断不白跑；
- 产物落 `eval_cp7/eval_bank_{base,adapter}.json` 与同名 `.log`，末尾打印 `n=/truncated=`；
- 缺模型目录 / 缺题库 / 缺 adapter 会先报错退出，不会跑到一半才发现。

耗时：48 题 × 2 模型，单题上限 3000 新 token，粗估 1.5 小时 ≈ **¥2**。

---

## 4. 本地评分（已干跑验证，约 3-5 分钟，不花钱）

```bash
python scripts/train_d1/score_eval_bank.py --eval data/memore-d1/train/eval_cp7/eval_bank_base.json    --out data/memore-d1/train/eval_cp7/ann_base.json
python scripts/train_d1/score_eval_bank.py --eval data/memore-d1/train/eval_cp7/eval_bank_adapter.json --out data/memore-d1/train/eval_cp7/ann_adapter.json
python scripts/train_d1/eval_stats.py --a data/memore-d1/train/eval_cp7/ann_base.json \
                                      --b data/memore-d1/train/eval_cp7/ann_adapter.json \
                                      --out data/memore-d1/train/eval_cp7/stats_adapter_vs_base.json
```

干跑证据（2027-01-01，本机）：
- 用空壳输出合成 48 题 `eval_bank` 形状 JSON → `score_eval_bank.py`（frames=2）2 分钟跑完 36 个渲染题，0/48 usable（断言 + 验证器都拒绝，合成坏样本正确判 FAIL）；
- `eval_stats.py` 对两份 0/48 标注输出：n=48、0/48、Wilson [0.0%,7.4%]、p=1.0、5 个子类均正确；
- `eval_stats.py --self-test` 两例通过（b=0,c=10 → p=0.001953125；b=c=5 → p=1.0）；
- 字段链已对齐：`eval_bank` 输出 `{results:[{id,subtask,prompt,output,truncated}]}` → `score_eval_bank` 输出 `{results:[{id,subtask,usable,...}]}` → `eval_stats` 读 `usable`。

---

## 5. 出结果后要更新的文档

- 新建 `reports/cp7_eval_bank_result_v1.md`：两模型 usable 率、差值、p 值、分项表、截断率、结论（是否显著）。
- 更新 `reports/cp1_freeze_and_deviation_v1.md` §1.6：G3 从"待云端跑分"改为实测结论；G2 保持 No-Go 不变。
- 结论口径：路线 C 只交付"评测结果 + 一版 QLoRA 的对比数字"，**不改变 G2 的 No-Go 判定**。

---

## 6. 风险与对策

| 风险 | 对策 |
|---|---|
| 云机忙/被释放，adapter 或脚本不在 | 先 `ssh ls` 确认；不在则从本地传 `cp7_eval_bundle.tgz`（9.4KB）+ `out_full4096/epoch1`（139MB，约 1 小时）或重训（约 56 分钟） |
| 云机环境/peft 版本差异导致加载失败 | 每个模型步骤日志 tee 到 `eval_cp7/*.log`，按日志定位；脚本已 `set -uo pipefail` 并在产物为空时退出 |
| 单题 3000 token 上限截断 `A_webui_page` | 截断率写入 JSON 并单列报告，不作为 bug；如截断率过高再决定是否加预算重跑 |
| 基座与训后分布不一致 | 同一题库、同一 `max_new_tokens`、同一脚本顺序执行，逐题一一对应（McNemar 配对前提） |
