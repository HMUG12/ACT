# ZAYA1-VL-8B 云上 POC 验证清单 v1.0

> 用途：Memore-D1 CP1 遗留项——ZAYA1-VL-8B 三天 POC 的云上部分（4090D/24GB，约 1~2 小时，约 ¥1~4）
> 日期：2026-12-28　执行人：总监（或授权 AI 接管终端后由 AI 执行）
> 前置依据：`reports/cp1_base_selection_v1.md`（基座选型）、`M3_D1_详细企划书.md`（CP1 决议 D1）

---

## 0. 目标（一句话）

确认 ZAYA1-VL-8B 这个「唯一满足四约束的候选基座」**能不能用**：
fork 环境可跑通、推理连贯性达标、多帧截图输入链路可用、能被 peft 挂载微调——通过则锁定，失败则按企划书降级 Qwen3.5-9B 并记录偏离。

## 0.1 环境规格（智川云已确认）

| 项 | 值 |
|---|---|
| GPU | RTX 4090D / 24GB（1 张） |
| vCPU / 内存 | 22 核 / 100GB |
| 磁盘 | 系统盘 30GB（⚠️ 不要放大文件）+ 数据盘 50GB（放大文件） |
| 镜像 | PyTorch 基础镜像 `2.12.1-CUDA13.0-Devel-Py3.12-Ubuntu22` |
| 计费 | ¥1.25/小时；建议按包日 ¥29 开，避免按小时跑超预算 |

---

## 1. 阶段一：环境检查（开机后 2 分钟）

```bash
df -h                                              # 确认数据盘挂载点（通常 /data 或 /mnt）
export HF_HOME=/data/hf                            # 以实际挂载点为准，把 HF 缓存定向到数据盘
export HF_HUB_ENABLE_HF_TRANSFER=1                 # 没装 hf_transfer 会自动忽略
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
nvidia-smi                                          # 确认显卡型号 + 显存 24GB
```

**通过标准**：`cuda.is_available()` 为 `True`、设备名含 `4090 D`、显存 24576MiB、数据盘路径明确。
**若失败**：先检查镜像与驱动，不要盲目装依赖。

## 2. 阶段二：拉取 Zyphra fork + 依赖（约 10~15 分钟）

```bash
cd /data
git clone https://github.com/Zyphra/zaya1-vl.git          # 以 cp1_base_selection_v1.md 记录的实际 fork 地址为准
cd zaya1-vl
pip install -e ".[all]" 2>/dev/null || pip install -e .
```

**记录**：fork 的 commit hash、`pip list` 关键版本（torch/transformers/peft）。

## 3. 阶段三：下载 BF16 权重（约 18GB，10~30 分钟，视网速）

```bash
cd /data
huggingface-cli download Zyphra/ZAYA1-VL-8B --local-dir /data/weights/zaya1-vl-8b-bf16
du -sh /data/weights/zaya1-vl-8b-bf16                  # 记录实际大小
```

**通过标准**：下载完整、目录含 config.json + safetensors 分片。
**注意**：不要下进系统盘；如果网速极慢（<2MB/s），先记录实测带宽再决定是否继续。

## 4. 阶段四：基础推理跑通（关键闸门，约 10 分钟）

用最小脚本验证纯文本推理能否正常输出：

```python
# /data/zaya1-vl/poc_text.py
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
m = AutoModelForImageTextToText.from_pretrained("/data/weights/zaya1-vl-8b-bf16",
        torch_dtype=torch.bfloat16, device_map="auto")
p = AutoProcessor.from_pretrained("/data/weights/zaya1-vl-8b-bf16")
msgs = [{"role": "user", "content": "用一句话介绍你自己。"}]
inputs = p.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
out = m.generate(**inputs, max_new_tokens=128)
print(p.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

**通过标准**：输出连贯、无乱码/死循环；显存占用记录在案（24GB 卡跑 8B-BF16 约需 16~19GB，应有余量）。

## 5. 阶段五：多帧截图输入链路验证（核心闸门，决定 B 类感知任务能否做）

```python
# /data/zaya1-vl/poc_frames.py  —— 传 3 张渲染截图序列，问空间/动态问题
import torch, glob
from transformers import AutoProcessor, AutoModelForImageTextToText
m = AutoModelForImageTextToText.from_pretrained("/data/weights/zaya1-vl-8b-bf16",
        torch_dtype=torch.bfloat16, device_map="auto")
p = AutoProcessor.from_pretrained("/data/weights/zaya1-vl-8b-bf16")
imgs = sorted(glob.glob("/data/frames/*.png"))[:3]     # 3 张连续帧
content = [{"type": "image", "image": im} for im in imgs]
content.append({"type": "text", "text": "这三帧是一段动画的连续截帧。指出画面里元素重叠或越界的问题，并判断动作节奏是否连贯。"})
msgs = [{"role": "user", "content": content}]
inputs = p.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
out = m.generate(**inputs, max_new_tokens=256)
print(p.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

**通过标准**：模型能同时接收多张图并给出与画面相关的中文回答（不是忽略图片的泛泛而谈）。
**若失败**：记录报错形态（processor 不支持多图 / 图像 token 超长 / 回答与图无关），这直接决定「感知校准度」指标可不可测。

## 6. 阶段六：peft 挂载验证（训练栈闸门，约 10 分钟）

```python
# /data/zaya1-vl/poc_peft.py
from peft import LoraConfig, get_peft_model
# ... 加载模型同上 ...
cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                 task_type="CAUSAL_LM", bias="none")
model = get_peft_model(base, cfg)
model.print_trainable_parameters()      # 期望可训练参数 > 0 且比例合理（0.1%~2%）
# 跑 1 个 optimizer step 验证反向传播不报错
```

**通过标准**：`get_peft_model` 不抛异常、可训练参数 > 0、单步 forward+backward 成功。
**若失败**：记录失败的模块名（可能是 DeltaNet/注意力层命名不匹配）——这是 CP2 训练栈适配的第一道活。

## 7. 阶段七：费用控制

| 时长 | 费用（按 ¥1.25/时） | 建议动作 |
|---|---|---|
| ≤1.5 小时 | ≈ ¥2 | 正常走完 1~6 步后关机 |
| 1.5~4 小时 | ¥2~5 | 若下载/调试拖慢，继续 |
| 超过 4 小时 | > ¥5 | 停下来评估：换镜像、换时段，或改包日 |
| 当日晚 | 包日 ¥29 | 若判断总时长 > 4 小时，直接转包日更划算 |

**省钱要点**：权重下载和 pip 安装都在「先量测后决定」——开跑前先用 `curl -o /dev/null -w '%{speed_download}'` 测一次实际带宽，<2MB/s 就换时段或换地域。

## 8. 判定与后续分叉

| 结果 | 判定 | 后续 |
|---|---|---|
| 4/5/6 全部通过 | ✅ 锁定 ZAYA1-VL-8B | 本地补 Q4 8GB 部署验证 → 进 CP2 蒸馏管线 |
| 多帧链路失败（5） | ⚠️ 部分通过 | 记录缺陷，评估是否用「单帧+文字描述」替代 B 类任务；仍可继续 |
| fork 跑不通 / 推理质量差（4） | ❌ POC 失败 | 按企划书降级 Qwen3.5-9B（记录偏离 D5），数据管线 90% 可复用 |
| peft 挂载失败（6） | ⚠️ 训练栈待解 | 记录失败模块，CP2 第一天补适配；不阻塞数据侧 |

## 9. 需要带回的结果物（POC 产出）

- [ ] fork commit hash + pip 关键版本表
- [ ] 基础推理输出样例（原样贴回）
- [ ] 多帧截图验证输出样例 + 报错（若有）
- [ ] peft 可训练参数量 + 单步训练是否成功
- [ ] 实际显存占用（nvidia-smi 截图或数字）
- [ ] 实际费用（订单截图或平台账单）
- [ ] 任何异常的完整报错

---

## 附：如果由 AI 接管云机执行——交接方式（见对话版说明，此处仅存要点）

| 方式 | 怎么给控制 | 适合度 |
|---|---|---|
| A. 用户直接在云机终端粘贴我给的命令块 | 无需交接 | 零风险，但用户要守着终端 |
| B. 云机装 SSH + AI 侧有本机终端访问能力 | 提供 IP+端口+一次性密码，我用本机终端执行 | 取决于本机是否具备终端执行能力 |
| C. 用户把云机 Bash 输出贴回对话，我逐步诊断 | 最省心，但来回轮数多 | 推荐先走 A，卡壳时切 C |
