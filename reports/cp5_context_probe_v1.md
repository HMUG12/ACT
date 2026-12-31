# CP5 步骤 1：上下文长度实测报告（GLM-4.6V-Flash，2026-12-31）

> 目的：把"标称 128K"换成"实测可用到多少、要多少显存、多快"。
> 被测：`/root/rivermind-data/poc/glm-4.6v-flash`（9B Dense，40 层，32 头，2 个 KV 头，`max_position_embeddings=131072`）
> 环境：RTX 4090 D 24G（可用 23.52G），torch 2.12.1+cu130，transformers 5.27.1，bitsandbytes 0.51.0
> 脚本：`scripts/train_d1/context_probe.py`（已入 git）；原始数据：`reports/data/context_probe_4bit_nothink.json`、`context_probe_4bit_think_on.json`

## 一、方法

- 4-bit NF4 加载（与 mini-SFT 训练同一套 `BitsAndBytesConfig`，也最接近 8GB 部署预算），`attn_implementation=sdpa`，`device_map=cuda`。
- 三根针（`青鸟-7391` / `赤狐-2085` / `白鲸-5561`）分别埋在材料深度 10% / 55% / 90%，提问"按出现顺序列出所有秘密代号"。
- 目标长度 8K / 32K / 64K / 96K / 120K（token 数为实际 tokenizer 计数，含模板）。
- 记录：实际输入 token、prefill+解码总耗时、峰值显存（`max_memory_allocated`）、KV 增量（峰值 − 权重基线）、召回命中数。

## 二、结果（think 关闭：`enable_thinking=False`）

| 目标长度 | 实际 input tokens | 召回 | 峰值显存 | KV 增量 | 耗时 | 速度 |
|---|---|---|---|---|---|---|
| 32K | 32,859 | **3/3** | 12.34 G | 5.63 G | 8.3 s | 3,975 tok/s |
| 64K | 65,939 | **3/3** | 18.00 G | 11.29 G | 20.1 s | 3,281 tok/s |
| 96K | ~98K | — | — | — | — | **OOM**（已分配 17.54G + 保留 3.99G，申请 2.53G 失败） |
| 120K | ~120K | — | — | — | — | **OOM**（申请 3.09G 失败） |

基线：4-bit 权重常驻显存 **6.71 G**。

**对照（think 打开，同一脚本第一轮，`max_new_tokens=48`）**：8K 0/3、32K 1/3、64K 0/3 —— 不是长文召回坏，而是模型把 48 个输出 token 全花在思考上，答案根本没写出来（生成文本以 `用户现在需要找出文中出现的所有秘密代号…` 开头即被截断）。**结论：GLM-4.6V-Flash 是思考型模型，评测/自评/蒸馏取答案时必须关思考（或给足输出预算），否则拿到的是"没答完"而不是"答错"。** 这也解释了 CP4 评测中可能出现的"沉默/答非所问"，以及 G 类（简短回复）训练的必要性。

## 三、三个硬数字

1. **24G 卡上 4-bit 的实测上限 ≈ 64K**（64K 峰值 18.0G / 预留 22.05G；96K 起 OOM）。标称 128K 在 24G + 4-bit 这一路达不到。
2. **每 32K token 上下文要吃 5.65 G 显存（≈ 173 KB/token）**。按 config 手算（K、V 各 2 头 × 40 层 × 128 头维 × 2 字节 = 40 KB/token）应只有 1.28 G；实测是 4.4 倍 —— 说明这条 bnb 4-bit 路径上 KV 被放大了（GQA 未展开共享 / KV 未随权重一起量化 / head_dim 实际更大均可能）。**这是"128K"和"8GB"两个目标同时失败的主因，必须先查清来源。**
3. **8GB 预算下 32K 不可能**：6.71 G 权重 + 5.63 G KV = **12.34 G**，是 8GB 的 1.5 倍。按实测斜率倒推，8GB 里放下权重后只剩 ~1.3 G，只够 **约 4K–6K** 上下文（还没算激活峰值）。

## 四、对 CP1 约束的影响（需立偏差单）

CP1 冻结的学生侧硬约束是「MoE + ≥32K 上下文 + 原生多模态 + 8GB 显存可部署」：

| 约束 | 实况 | 判定 |
|---|---|---|
| ≥32K 上下文 | 4-bit 24G 实测 64K 可用、召回 3/3；但 8GB 下只到 4K–6K | ❌ 8GB 下不达标 |
| 8GB 可部署 | 权重 6.71 G；32K 要 12.3 G | ❌ 不达标 |
| MoE | 9B Dense | ❌（已记录偏差） |

**三选一（待 CP1 变更单定）：**

- **A. 降 KV 成本**：KV cache int8/int4 量化（5.6 G → 1.4 G @32K）+ 压激活峰值；8GB 下 32K 约需 6.7 + 1.4 ≈ 8.1 G，仍贴边，需再压权重（3-bit 或裁层）。风险：要改加载/推理栈，8GB 的 32K 仍只是"勉强"。
- **B. 让步 8GB 档**：学生定位拆两档 —— 24G 卡可用 64K，消费级 8G 卡可用 4K–8K（轻量档）；把 ≥32K 的验收改成"在指定显存档位上实测的召回@长度"，不用标称值交差。
- **C. 换学生**：选 KV 更省（≤2 个 KV 头 + 更小 hidden）或原生支持 32K+ 的小模型（含 MoE）；云 4090D 上重训约 1.5h / ¥2，成本可接受。

**建议**：先花 0.5 天做 A 的第 1 步（查清 173 KB/token 的来源并验证 KV 量化能否把 32K 压进 8GB），同时把验收口径按 B 改成"实测召回@长度"。

## 五、复现

云端脚本 `/root/rivermind-data/poc/train/context_probe.py`：

```bash
USE_HUB_KERNELS=NO python -u context_probe.py --lengths 32768,65536,98304 \
  --out /root/rivermind-data/poc/train/context_probe_nothink.json
```

注意：`USE_HUB_KERNELS=NO` 必须带（否则 `kernels-community/liger-kernels` 的 trust_remote_code 校验会直接抛错，模型加载前就死）。

## 六、下一步

1. 查清 173 KB/token 的来源：在云上打印运行时 `config.num_key_value_heads`、`past_key_values` 实际形状与字节数、KV dtype（0.5 天）。
2. 试 KV int8/int4 量化，测 32K/64K 的峰值与召回（0.5 天）。
3. 结论回写 CP1 约束表 + 立偏差单（0.2 天）。
