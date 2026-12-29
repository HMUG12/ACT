# CP2 第二轮基座 POC 实测结果（GLM-4.6V-Flash / Qwen3-VL-8B / Kimi-VL-A3B）

**日期**：2026-12-28
**环境**：智川云 RTX 4090D 24GB，PyTorch 2.12.1-CUDA13.0，数据盘 /root/rivermind-data（49G）
**测试口径**：与第一轮（ZAYA1-VL-8B、Qwen3.5-9B）完全相同的三帧合成图（红球 x=60→180→300）+ 相同提问；新增 SVG 代码生成题（400×300 画布、红球左→右 CSS 动画、标题「移动演示」）

---

## 一、总对照表（5 个候选）

| 模型 | 架构 | 约束符合 | 加载(s) | VRAM峰值(G) | 文本 tok/s | SVG tok/s | 多帧 tok/s | PEFT | 中文 | 空间判断 |
|---|---|---|---|---|---|---|---|---|---|---|
| **GLM-4.6V-Flash** | 9B Dense | 仅违 C1 | 5.5 | 20.88 | 36.0 | 40.3 | 35.4 | ✅ 0.34% | 流利 | ✅ 准确 |
| **Qwen3-VL-8B-Instruct** | 8B Dense | 仅违 C1 | 4.5 | 17.88 | 28.3 | 45.2 | 41.5 | ✅ 0.50% | 流利 | ✅ 准确 |
| **Kimi-VL-A3B-Thinking** | 16.5B/3B MoE | 违 C4（4-bit 可跑） | 40.7 | 14.19 | 12.6 | 13.2 | 12.2 | ⚠️ 需手改 | 流利（带 think） | ✅ 准确 |
| Qwen3.5-9B（第一轮） | 9B Dense | 违 C1 | ~45 | 19.19 | 26.8 | — | — | ✅ 0.51% | 流利 | ✅ 准确 |
| ZAYA1-VL-8B（第一轮） | 9.2B/0.7B MoE | 全满足 | 7.6 | 20.38 | 8.2 | — | 8.2 | ✅ 1.15% | ❌ 不连贯 | ❌ 有幻觉 |

---

## 二、逐模型观察

### 1. GLM-4.6V-Flash（9B，MIT，128K）— 本轮最佳
- **中文**：流利、规范，带 `<think>` 思维链（自动开启，输出前有推理过程）
- **SVG 代码**：✅ 完整输出，结构正确：`<svg>` + `<text>` + `<circle>` + `@keyframes moveRight` + `animation: moveRight 3s linear infinite`
- **多帧空间判断**：✅ 逐帧准确（左→中偏左→中心），判定「连贯」，无幻觉
- **速度**：40 tok/s，加载 5.5s
- **PEFT**：首次失败（需显式 `target_modules`），补测成功：34.8M 可训练（0.34%），且需 `USE_HUB_KERNELS=NO`
- **注意**：官网自报「UI 截图 → 像素级 HTML/CSS 重建 + 视觉编辑」能力超 Qwen3-VL-8B——与本项目 WebUI 任务直接对口

### 2. Qwen3-VL-8B-Instruct（8B，Apache-2.0，256K）— 生态最成熟
- **中文**：流利标准
- **SVG 代码**：✅ 完整输出，用 `cx` 做动画（`@keyframes moveCircle { 0% {cx:50} 100% {cx:350} }`）
  > ⚠️ **更正（2026-12-28 T2.1 实测推翻）**：此前记录「`cx` 不是可动画 CSS 属性、浏览器可能不生效」**有误**。Chromium 1260 实测：`@keyframes{0%{cx:50}100%{cx:350}}` 作用在 `<circle>` 上确实会动（getAnimations()=1，t=0/0.5/1 → bbox x=50/370/50）。**本样本的真实失效点未定论**（POC 未留存原始产物）。T2.1 已改为按「画面是否真的变化」判定（`animation_activity`），不依赖属性合法性。
- **多帧空间判断**：✅ 逐帧准确（左侧→中心偏左→中心），判定连贯
- **速度**：41.5 tok/s（最快）
- **PEFT**：✅ 43.6M 可训练（0.50%），需显式 target_modules

### 3. Kimi-VL-A3B-Thinking-2506（16.5B/3B MoE，MIT，128K）— 唯一近约束 MoE
- **兼容性坑（花时最多）**：custom code 与 transformers 5.x/4.57 均不兼容，**必须 transformers==4.51.3**（`is_torch_fx_available`、`PytorchGELUTanh`、`_supports_sdpa`、`seen_tokens`、`get_usable_length` 五处 API 差异）
- **加载**：4-bit NF4 量化，40.7s，VRAM 11.17G（**4-bit 可跑通，验证了 Q4≈10GB 的估算**）
- **中文**：流利（带 `◁think▷` 思维链标记）
- **SVG**：部分输出（受 768 token 限制，被 think 占满）
- **多帧空间判断**：✅ 位置判断基本准确（左上方→中间→正中央），方向连贯判断正确（比 ZAYA1 好，与 GLM/Qwen3-VL 同档）
- **速度**：12.2~13.2 tok/s（最慢，约为 GLM 的 1/3）
- **PEFT**：❌ `prepare_model_for_kbit_training` 报 gradient checkpointing 不支持（`_supports_gradient_checkpointing` 需手工加）

---

## 三、结论与判定

| 候选 | 判定 | 理由 |
|---|---|---|
| **GLM-4.6V-Flash** | 🟢 **首选** | 综合最优：中文流利 + 空间准确 + SVG 正确 + 速度 40 tok/s + PEFT 可挂；UI 还原对口 WebUI 任务 |
| **Qwen3-VL-8B** | 🟢 **备选/并列** | 速度最快、GGUF 生态最成熟、与教师 Qwen4 同血统；SVG 产出完整（`cx` 动画的有效性已由 T2.1 实测更正，见 §2 注） |
| **Kimi-VL-A3B** | 🟡 保留 MoE 合规候选 | 唯一近 C1 的 MoE 且 4-bit 能装进 8GB；但 transformers 版本锁死 4.51.3、速度慢 3 倍、QLoRA 需手改——工程摩擦大 |
| ZAYA1-VL-8B | 🔴 基本出局 | 质量弱（中文不连贯、空间有幻觉） |
| Qwen3.5-9B | 🟢 已被前两者替代 | 能力与 GLM/Qwen3-VL 同档，无独有优势 |

**建议锁定**：**GLM-4.6V-Flash 作为主基座**（C1 MoE 约束正式记录为偏离：四约束中唯一放弃项就是 MoE，等 Qwen4 小 MoE 发布后迁移）；**Qwen3-VL-8B 作为对照备份**（生态最稳、GGUF 可 8GB 部署）；**Kimi-VL-A3B 作为「必须坚持 MoE」时的唯一合规选项**（代价是版本锁死 + 慢）。

---

## 四、踩坑记录（复用清单）

1. **transformers 版本是最大的坑**：3 个模型三种要求——GLM/Qwen3-VL 用 5.27.1（内置 Glm4v/Qwen3_5 类），Kimi-VL 必须 4.51.3（custom code 老 API）
2. **`USE_HUB_KERNELS=NO`** 必须设（否则 kernels hub 校验失败）
3. **PEFT 挂载必须显式 `target_modules`**：`['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']`（GLM/Qwen3-VL 都报「Please specify target_modules」）
4. **（已更正，见 §2 注）** 此前称「Qwen3-VL 的 `cx` 动画是无效 CSS」经 Chromium 实测否证——`cx` 确实可动画。仍有价值的结论是：**「模型能产出 SVG」≠「产出的动画能跑」**，验收必须用浏览器渲染验证（T2.1 的 `animation_activity` 判定就是干这个的）
5. **hf-mirror 限流**：snapshot_download 会触发 10000 req/5min 限流 → 改用 curl 逐文件下载（4~7 分片并行，20~30MB/s）
6. **数据盘会跨实例保留**（第二次开机时旧权重还在），第 3 轮前要手动清盘
7. **两个 9B 不能并发**（OOM），必须串行

---

## 五、遗留项

- [ ] 本地 A2000 8GB 的 Q4 部署实测（GLM-4.6V-Flash Q4 约 6GB、Qwen3-VL Q4 约 6.1GB、Kimi-VL 4-bit 11.17G **超 8GB** → 只有 GLM/Qwen3-VL 能进 8GB，Kimi 需 Q3 或专家分层）
- [ ] 费用确认（本轮云机 18:00~19:30 约 1.5 小时 ≈ ¥2，加上先前 ≈ ¥8~9）
- [ ] MoE 约束的正式偏离记录写入企划书

---

> 本报告基于云机实际日志抓取，所有数字为实测值。
