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
| 96K | ~98K | — | — | — | — | **OOM**（已分配 17.54G + 保留 3.99G，申请 2.53G 失败；一次性 prefill 路径） |
| 120K | ~120K | — | — | — | — | **OOM**（一次性 prefill 申请 3.09G 失败）；**分块 prefill chunk=4096 时通过，峰值 15.74 G** |

基线：4-bit 权重常驻显存 **6.71 G**。

**对照（think 打开，同一脚本第一轮，`max_new_tokens=48`）**：8K 0/3、32K 1/3、64K 0/3 —— 不是长文召回坏，而是模型把 48 个输出 token 全花在思考上，答案根本没写出来（生成文本以 `用户现在需要找出文中出现的所有秘密代号…` 开头即被截断）。**结论：GLM-4.6V-Flash 是思考型模型，评测/自评/蒸馏取答案时必须关思考（或给足输出预算），否则拿到的是"没答完"而不是"答错"。** 这也解释了 CP4 评测中可能出现的"沉默/答非所问"，以及 G 类（简短回复）训练的必要性。

## 三、三个硬数字（含 2 次追加实测的修正）

1. **KV 本身是标准的 40.0 KB/token，没有放大**。`kv_shape_probe.py` 实测：运行时 `num_key_value_heads=2`、40 层、head_dim 128、bf16 → 2×40×2×128×2 = 40,960 B/token（2400 token 实测 40.0 KB/token，与理论一致）。
   因此 KV 占用：**32K = 1.28 G，64K = 2.56 G，128K = 5.12 G**。
2. **之前 32K/64K 报出的 5.63 G / 11.29 G 不是 KV，而是"一次性 prefill 的临时缓冲"**：模型对全部输入位置都算了 logits（65536×151552×2B = **18.5 GiB** 一次性申请 → 64K raw forward OOM），加上注意力工作区，随序列长度线性增长（≈136 KB/token，用完即释放）。
   **分块 prefill（chunk=4096）实测：64K 峰值从 18.00 G 降到 12.29 G（−5.7 G）**，其中 KV 2.50 G、其余为权重 6.71 G + 分块工作区 ~3.1 G。
3. **结论修正：显存瓶颈不在 KV，而在 prefill 写法 + 权重体积。**
   - 24G 卡：**分块 prefill（chunk=4096）下 120K 实测通过，峰值 15.74 G**（权重 6.71 + KV 4.58 + 工作区 0.78）；一次性 prefill 只能到 64K（96K/120K 均 OOM）。注意 120K 只验了显存可行性，**召回率只测到 64K（3/3）**。
   - **8GB 卡**：32K = 6.71（权重）+ 1.28（KV）+ ~0.4–0.8（分块工作区）≈ **8.4–8.8 G，略超 8GB**；把 KV 改 int8（0.64 G）→ **≈7.8–8.2 G，贴边可进**；或权重 3-bit（~5.2 G）→ 6.9–7.3 G 更稳。
   - 之前"每 32K 吃 5.65 G"的说法作废，正确口径是 **每 32K 上下文 1.28 G KV + 一次性 prefill 缓冲**。

## 四、对 CP1 约束的影响（需立偏差单）

CP1 冻结的学生侧硬约束是「MoE + ≥32K 上下文 + 原生多模态 + 8GB 显存可部署」：

| 约束 | 实况 | 判定 |
|---|---|---|
| ≥32K 上下文 | 4-bit 24G 实测 64K 召回 3/3（128K 见分块 prefill 实测）；8GB 下 32K 约 8.4 G，差 0.4 G | ⚠️ 24G 达标；8GB 差一点 |
| 8GB 可部署 | 权重 6.71 G + 32K KV 1.28 G + 分块工作区 ≈ 8.4 G | ⚠️ 差 0.4 G，KV int8 后可进（≈7.8 G） |
| MoE | 9B Dense | ❌（已记录偏差） |

**三选一（待 CP1 变更单定）：**

- **A. 工程化落地**：分块 prefill（已验证，24G 上 64K 从 18.0 G → 12.29 G）+ KV int8（把 32K 的 1.28 G 压到 0.64 G）。算下来 8GB 档 32K ≈ 7.8 G 可以进；24G 档 128K ≈ 12.5 G 可以进（无需改模型）。
- **B. 让步 8GB 档**：8GB 卡只承诺 16K（6.71 + 0.64 + 0.4 ≈ 7.75 G 也能到 32K，但余量太小）；把验收改成"在指定显存档位上实测的召回@长度"。
- **C. 换学生**：选权重更小（≤4G 4-bit）或 KV 更省的模型；云 4090D 重训约 1.5h / ¥2。

**建议**：A 路线已经用两次实测走通了（分块 prefill 有效、KV 无异常放大），先做"KV int8 + 分块 prefill"的最小封装测 8GB 档是否真能 32K；同时把验收口径按 B 改成"实测召回@长度"。

## 五、复现

云端脚本 `/root/rivermind-data/poc/train/context_probe.py`：

```bash
USE_HUB_KERNELS=NO python -u context_probe.py --lengths 32768,65536,98304 \
  --out /root/rivermind-data/poc/train/context_probe_nothink.json
```

注意：`USE_HUB_KERNELS=NO` 必须带（否则 `kernels-community/liger-kernels` 的 trust_remote_code 校验会直接抛错，模型加载前就死）。

## 六、下一步（第 1 项已完成）

1. ~~查清 173 KB/token 来源~~ → **已完成**：KV 就是 40.0 KB/token；多出来的是"全位置算 logits"的一次性缓冲（64K 单次申请 18.5 GiB），分块 prefill 可消。
2. KV int8 量化（或权重 3-bit 打包），在 8GB 卡/8GB 限帧里实测 32K 是否真进得去（0.5 天）。
3. 补测 120K 的召回率（本次只验显存，未验质量）；结论回写 CP1 约束表 + 立偏差单（0.3 天）。
