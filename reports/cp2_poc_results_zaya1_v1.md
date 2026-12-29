# ZAYA1-VL-8B 云上 POC 实测结果 v1（2026-12-28）

> 执行：AI 通过 SSH 接管智川云 RTX 4090D/24GB 实例（hb01-ssh.gpuhome.cc:30301）
> 清单依据：`reports/cp2_poc_validation_checklist_v1.md`
> 时间：约 12:40 开机 → 12:55~13:10 完成全部 7 项（墙钟约 30~40 分钟，主要耗在权重下载）

---

## 0. 环境（实测）

| 项 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 D，24564 MiB ✅ |
| 驱动 / CUDA | 595.112.13 / torch 2.12.1+cu130 |
| Python | 3.12.13（/opt/conda） |
| 内存 | 1003 GB（容器可见），192 核 |
| 系统盘 | 30G（overlay，空闲 30G） |
| **数据盘** | **49G 挂载在 `/root/rivermind-data`**（不是 /data）；`/data` 是系统盘上的普通目录 |
| 网络 | HF 直连不通（000）；hf-mirror.com 通；PyPI 通；GitHub 直连 http 200 但 clone 不稳（GnuTLS 中断），经 `gh-proxy.com` 代理 clone 成功 |

## 1. 各阶段结果总表

| 阶段 | 结果 | 关键数据 |
|---|---|---|
| ① 环境检查 | ✅ | 4090D 24G / torch cuda 可用 |
| ② 拉 fork | ✅ 经代理 | `gh-proxy.com` clone `Zyphra/transformers@zaya1-vl`，commit `5d10c38`（2026-05-09），`pip install` 后 transformers 4.57.1，`Zaya1VLForConditionalGeneration` 可导入 |
| ③ 下权重 | ✅ | 4 shard 并行（hf_hub_download×4）约 **5 分钟 20GB**；total 19G |
| ④ 基础推理 | ✅ | 加载 7.6s，VRAM **19.44 GB**，生成 **8.2 tok/s**（max_new_tokens=128，实出 41 tok，5.0s） |
| ⑤ 多帧输入 | ⚠️ 链路通、质量偏弱 | 3 帧 640×480 → input_tokens **1223**，pixel_values (4692,588)；**能接收并给出与画面相关的描述**，但位置描述有错（把左上/中上判成左下/右上，说"向右移动"后又"左上"自相矛盾）；VRAM peak **19.68 GB** |
| ⑥ peft 挂载 | ✅ | target=[linear_q,linear_k,val_proj1,val_proj2,o_proj,linear_fc1,linear_fc2]；可训练 **113.05M / 9.835B = 1.15%**；单步 forward+backward **1.3s** 成功；VRAM peak **20.38 GB** |
| ⑦ 费用 | — | 估 ¥1~2（按 ¥1.25/时，约 30~60 分钟） |

## 2. 文本推理输出原文（阶段④）

```
用一句话介绍你自己。
→ 很抱歉。我无法直接访问户，但可以提供一些一般性的信息。如果您有任何具体的问题或需要帮助，请提供更多细节，我将尽力帮助您。
```
**判读**：中文退化/不太连贯（"访问户"疑为"访问网络"缺字），典型 ZAYA1 小模型+140B token 训练底子的天花板；不是乱码死循环，格式正常。

## 3. 多帧输入输出原文（阶段⑤）

```
问：这 3 张图是一段动画的连续截帧。请描述每张图里红色圆形的位置变化，并判断动作方向是否连贯。
→ 在每张图中，红色圆形的位置变化如下。在 frame 1/3，圆形位于左下角，在 frame 2/3，圆形位于右上角，在 frame 3/3，圆形位于左上角。动作方向似乎是向右移动，因为圆形从左下角移动到右上角，再到左上角。
```
实际画面：圆形在 (60,200)→(180,200)→(300,200)，即**水平向右**移动。模型方向判断对了，但逐帧位置（下/上）有幻觉。**结论：多帧链路可用（这是硬门槛，通过）；空间精度不足以直接做「空间感知批评」任务，需要专项微调或更大图分辨率。**

## 4. 重要发现（影响后续决定）

1. **数据盘路径是 `/root/rivermind-data`（49G）**，不是 /data；所有大文件必须放这里。`/data` 在系统盘 overlay 上，是 30G 的。
2. **网络必须走镜像/代理**：hf-mirror.com 下模型，gh-proxy.com 拉 fork；直连 HF 不通、GitHub clone 会断。
3. **POC脚本注意**：`transformers` 的警告提示 `torch_dtype` 已弃用（用 `dtype`）； `Qwen2VLImageProcessor` 默认加载 fast processor（行为有细微差异）。
4. **多帧输入 token 消耗约 1223（3 帧 640×480）**，对 32K 上下文来说充足；但注意默认图像 max_pixels 12845056 很大，按官方建议设 `max_pixels=8000*28*28` 可控制。
5. **VRAM（BF16 权重）峰值 20.38GB**：24G 卡勉强够；Q4 量化后（~7GB）在 8GB 卡上能否完整驻留**尚未实测（本地补）**。

## 5. 结论

| 判定项 | 结果 |
|---|---|
| fork 可跑通 | ✅ |
| 推理可跑 | ✅（质量弱：中文不很连贯） |
| 多帧图像链路 | ✅ 通（质量 ⚠️ 位置幻觉明显） |
| peft 可挂载 | ✅（1.15% 可训练，单步 OK） |
| 模型值得进入下一阶段？ | ⚠️ **有条件通过**——技术链路全通，但语言底座明显弱（x），B 类感知任务的「空间批评」质量需要看微调后能否拉升 |

**建议**：不立刻否定，也不全押。按企划书双轨建议：**ZAYA1-VL-8B 保留为候选，同时启动 Qwen3.5-9B 的对比 POC（同一套脚本）**，再做决定。

## 6. 待补事项

- [ ] 本地 A2000 8GB 的 Q4 部署测试（MXFP4 束 7.12GiB 能否完整进 8G）
- [ ] Qwen3.5-9B 对照实验（同脚本同帧，比较多帧位置判断和文本连贯性）
- [ ] 数据盘 49G 是否足够 CP2 全流程（BF16 19G + 数据 + 缓存去重后）
- [ ] 费用确认（实际账单）

## 7. 复现命令速查（云机）

```bash
# 数据盘
cd /root/rivermind-data/poc
# ① fork（经代理）
git clone --depth 1 --branch zaya1-vl https://gh-proxy.com/https://github.com/Zyphra/transformers.git
pip install "transformers @ file:///root/rivermind-data/poc/transformers"
pip install qwen-vl-utils==0.0.2 peft accelerate
# ② 权重（hf-mirror，4 shard 并行）
# 见 poc_text.py 前的下载命令；配置/分词器文件可 curl 直取
# ③ 运行
python poc_text.py && python poc_frames.py && python poc_peft.py
```
