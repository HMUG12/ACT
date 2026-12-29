# CP2 进度与成本核算（v1）

**日期**：2026-12-28
**阶段**：CP2「蒸馏管线跑通 + 训练栈验证」

---

## 一、任务完成盘点

| 任务 | 内容 | 状态 | 产物 |
|---|---|---|---|
| T2.1 | 渲染验证服务（headless 渲染 + 抽帧 + pixel diff + DOM 越界） | 🟢 完成，自测 5/5 通过 | `scripts/verify/`（metrics/render/run_verify/verify_render + README + requirements） |
| T2.2 | 蒸馏管线 v0（五类模板 → 老师 API → 渲染验证 → 入库） | 🟢 干跑通过，已接入真实验证闸门 | `scripts/distill/task_templates.py` + `pipeline_v0.py` |
| T2.3 | 智川云训练栈验证 | 🔴 未做（原计划 Qwen4-35B；基座已换 GLM/Qwen3-VL，需重定义） | — |
| T2.4 | 开源数据集清洗 | 🟢 完成（svg-sft-v1） | `data/memore-d1/svg-sft-v1-clean.jsonl` 77,740 条 |

### T2.4 产出明细

| 项 | 值 |
|---|---|
| 原始 | 78,620 条（train 77,865 + val 755） |
| 保留 | **77,740 条** |
| 丢弃 | 880 条（超 5700 token 上限） |
| 子类 | 图标 29,886 / 插画 30,924 / **动画 10,994** |
| 许可证 | Apache-2.0 30,467 / CC0 21,024 / MIT 16,994 / CC-BY 4,409（需署名）/ PD 4,346 / 其他 500 |
| token | p50=995 / p90=3,881 / p99=5,455 / max=5,700 |

### T2.1 产出明细（渲染验证工具链）

| 文件 | 职责 |
|---|---|
| `scripts/verify/render.py` | headless 渲染入口：Playwright Chromium（`--disable-gpu` 软件光栅，零 GPU）；三条时间轴路径 renderAt / WAAPI / static；渲染期异常结构化不抛栈 |
| `scripts/verify/metrics.py` | 4 项 Gate 纯函数实现（渲染成功率/帧确定性/可 seek/越界重叠）+ 阈值集中在 `DEFAULT_THRESHOLDS`（与口径 §2 1:1 对应） |
| `scripts/verify/run_verify.py` | CLI 主入口：`--input --out --frames --selftest --env-check`，输出 JSON 报告 |
| `scripts/verify/verify_render.py` | 口径文档 §2.1 引用的兼容入口（转发到 run_verify） |
| `scripts/verify/README.md` | 安装、用法、口径缺口说明 |
| `scripts/verify/tests/samples/` | 5 个自测样例 |

**自测结果 5/5 全部一致**：

| 样例 | 期望 | 实际 | 判定 |
|---|---|---|---|
| good_svg_renderat.svg | pass | pass | ✅ |
| bad_cx_keyframes.svg | fail_aux | fail_aux（animation_activity） | ✅ |
| bad_offcanvas.html | fail_layout | fail_layout（layout_violation） | ✅ |
| good_smil_cx.svg | pass | pass | ✅ |
| bad_invalid_keyframe.svg | fail_aux | fail_aux（animation_activity） | ✅ |

**排障手实测纠正了一个我们此前写进报告的事实**：「cx 不是可动画 CSS 属性」在 Chromium 里**不成立**——实测 `@keyframes {0%{cx:50} 100%{cx:350}}` 作用在 `<circle>` 上确实在动（t=0/0.5/1 → bbox x=50/370/50）。Qwen3-VL 那条样本的真实失效点另有原因（可能是动画名/关键帧值/挂载元素之一）。**口径文档需要更正这条描述**。

**新增判定（重要）**：现有 4 项 Gate 一条都抓不到「动画死掉」——死动画恰恰是像素确定性最好、seek 最一致的产物（每帧一样、diff=0、全过）。排障手加了实现级补充判定 `animation_activity`（源码声明了动画 → 相邻采样帧至少 1 对像素不同；声明了却没创建时间轴也判失败）。**建议登记为「指标 1 的子项」或「指标 4 流畅度 Gate 化」**，否则数据过滤器会放行一批「能渲染但不动」的样本。

**报告里把两个语义分开**（防止训练数据过滤器误收）：

| 字段 | 含义 |
|---|---|
| `verdict.passed` | 口径 4 项 Gate 结论 |
| `verdict.usable_for_training` | 额外要求 aux 不告警（更严） |
| `verdict.status` | 三态：`pass` / `pass_with_aux_warning` / `fail` |

自测行的 `fail_aux` 即 `pass_with_aux_warning`（4 Gate 全过但 aux 告警）；CLI 退出码按 usable 给 0/1，环境问题给 2。

**其他已实测验证的失败路径**：JS 报错 → render_success FAIL 且 2~7 记 N/A（口径 §1 的级联置空正确实现）；空白页 → `blank_frame nonwhite_ratio=0.0`；playwright 缺失 → 结构化 JSON + 修复命令 + 退出码 2。

**单元测试**：`python -m unittest discover -s scripts/verify/tests -p "test_*.py"` → **24 tests OK**（离线可跑，不需浏览器）。

**口径文档待修订三处**（需走变更单）：
1. §2.1 脚本路径引用改为 `scripts/verify/run_verify.py`（`verify_render.py` 为兼容入口）
2. 「cx 不是可动画 CSS 属性」的描述被实测否证，需删除/更正
3. 把 `animation_activity` 登记进口径（指标 1 子项 或 指标 4 流畅度 Gate 化）

**已知局限**（详 README §9）：`diff==0` 只在同镜像同 Chromium 版本成立；两次渲染是独立 BrowserContext 非进程重启；越界只做 DOM 通道（OCR 视觉通道未实现）；重叠只看文本节点、iframe/shadow DOM 未遍历；`setInterval` 自建时钟会被判静态；`animation_activity` 只判「动没动」不判「动得对不对」；视口固定 800×600。

### T2.2 产出明细

- **9 个提示词模板**覆盖五类任务：A 类 3 个（SVG 插画 / SVG 动画 / WebUI 页面）、B 类 3 个（空间感知 / 动态感知 / 审美评分）、C 修正、D 规划、E 理解
- **关键硬约束写进模板**：动画必须提供 `window.renderAt(t)`、由 t 驱动、禁用 wall-clock、画布 400×300、无外部资源
- **pipeline_v0.py**：teacher 可注入（当前 mock），`--dry-run` 9/9 跑通；**已接入真实渲染验证闸门**（verify_code → run_verify.verify_artifact）——干跑结果：A/SVG 插画 pass、A/SVG 动画 pass，其余 7 条 mock 返回非可渲染内容被正确判 fail，说明闸门在每条路径都真实执行
- 输出：`data/memore-d1/distill/dryrun.jsonl`
- 真实老师 API 未接（需 `DASHSCOPE_API_KEY`，且需先定 endpoint：阿里百炼 / 本地 llama.cpp）

---

## 二、已发生的成本

| 项 | 说明 | 金额 |
|---|---|---|
| 云 GPU 第一轮 POC（ZAYA1 + Qwen3.5） | 约 5 小时 × ¥1.25 | ≈ ¥6 |
| 云 GPU 第二轮 POC（GLM + Qwen3-VL + Kimi-VL） | 约 1.5 小时 × ¥1.25 | ≈ ¥2 |
| 老师 API | 未消费 | ¥0 |
| **合计** | | **≈ ¥8** |

预算 ¥30~100，目前花费约 8%，还剩 ¥22~92。

---

## 三、待决策 / 待定义

1. **T2.3 训练栈验证需重新定义**：原计划是验证 Qwen4-35B-A3B 的 QLoRA 支持（因它是学生基座）；现在学生基座已定为 **GLM-4.6V-Flash**（或 Qwen3-VL-8B），两者都是 transformers 内置支持，训练栈验证的**必要性大幅降低**——需要验证的是「**GLM-4.6V-Flash 的 QLoRA 完整训练步**（不只是 peft 挂载）跑不跑得通、显存/步时多少」。
2. **老师 API 选型**：Qwen4-35B-A3B 走阿里百炼，还是先用本地 64GB 内存跑（用户已确认可跑）？涉及成本核算（每千样本成本）。
3. **B 类感知任务的输入获取**：需要渲染截图 → 需要渲染验证服务（T2.1 未完成）→ 有依赖关系，T2.1 完成后才能干跑 B 类真实数据。

---

## 四、CP2 评审要点对照

| 评审要点 | 状态 |
|---|---|
| 评审 A：LoRA 目标层方案（DeltaNet 层是否挂载的依据） | 需改写：基座已换 GLM/Qwen3-VL，无 DeltaNet 层；目标层用 PEFT 默认 `['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']`（已实测挂载成功） |
| 评审 B：API 成本核算 vs 预算（每千样本成本） | 待老师 API 选型后计算 |
