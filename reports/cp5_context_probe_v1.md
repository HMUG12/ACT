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
| 120K | 121,029 | **3/3** | 15.74 G（chunk=4096，`logits_to_keep=1` 时 14.58 G） | 4.58 G | 92 s | 1,315 tok/s |

基线：4-bit 权重常驻显存 **6.71 G**。

**8GB 硬限帧实测（`torch.cuda.set_per_process_memory_fraction` 把 24G 卡限成 8.0 G 可用，同一卡同一模型）**：

| 分块大小 | 8K | 16K | 32K |
|---|---|---|---|
| chunk=4096 | — | OOM（申请 1.16 G 失败：每块末尾仍对 4096 个位置算全词表 logits） | OOM |
| chunk=4096 + `logits_to_keep=1` | — | OOM（申请 214 M 失败：已到 8.0 G 上限） | OOM |
| chunk=512 | **通过：峰值 7.31 G，召回 3/3** | OOM（申请 128 M 失败） | OOM |

**结论：fp16 KV 下 8GB 档的实测天花板是 8K，不是 32K。** 原因不是 KV（32K 只要 1.28 G），而是 4-bit 权重 6.71 G 已经吃掉 8 G 的 84%，剩下 1.3 G 要装 KV + 注意力工作区 + 分块 logits，32K 时差 0.5–0.9 G。要进 32K 必须同时做两件事：**KV int8（−0.64 G）+ 权重 3-bit 或双量化收紧（−1.0 G 以上）**，只做其中一个都不够。

**对照（think 打开，同一脚本第一轮，`max_new_tokens=48`）**：8K 0/3、32K 1/3、64K 0/3 —— 不是长文召回坏，而是模型把 48 个输出 token 全花在思考上，答案根本没写出来（生成文本以 `用户现在需要找出文中出现的所有秘密代号…` 开头即被截断）。**结论：GLM-4.6V-Flash 是思考型模型，评测/自评/蒸馏取答案时必须关思考（或给足输出预算），否则拿到的是"没答完"而不是"答错"。** 这也解释了 CP4 评测中可能出现的"沉默/答非所问"，以及 G 类（简短回复）训练的必要性。

## 三、三个硬数字（含 2 次追加实测的修正）

1. **KV 本身是标准的 40.0 KB/token，没有放大**。`kv_shape_probe.py` 实测：运行时 `num_key_value_heads=2`、40 层、head_dim 128、bf16 → 2×40×2×128×2 = 40,960 B/token（2400 token 实测 40.0 KB/token，与理论一致）。
   因此 KV 占用：**32K = 1.28 G，64K = 2.56 G，128K = 5.12 G**。
2. **之前 32K/64K 报出的 5.63 G / 11.29 G 不是 KV，而是"一次性 prefill 的临时缓冲"**：模型对全部输入位置都算了 logits（65536×151552×2B = **18.5 GiB** 一次性申请 → 64K raw forward OOM），加上注意力工作区，随序列长度线性增长（≈136 KB/token，用完即释放）。
   **分块 prefill（chunk=4096）实测：64K 峰值从 18.00 G 降到 12.29 G（−5.7 G）**，其中 KV 2.50 G、其余为权重 6.71 G + 分块工作区 ~3.1 G。
3. **结论修正：显存瓶颈不在 KV，而在 prefill 写法 + 权重体积。**
   - 24G 卡：**分块 prefill（chunk=4096）下 120K 实测通过，峰值 15.74 G，召回 3/3**（权重 6.71 + KV 4.58 + 工作区 0.78）；一次性 prefill 只能到 64K（96K/120K 均 OOM）。
   - **8GB 卡（硬限帧实测，不是估算）**：fp16 KV 下 **8K 通过（7.31 G）、16K 和 32K 均 OOM**。之前"8.4–8.8 G 略超、KV int8 后 ≈7.8 G 可进"的推算**偏乐观**：实测 32K 在 8 G 里差的不止 0.4 G，而是 KV 1.28 G + 工作区 ≥0.9 G 都要挤进剩下的 1.3 G。**32K 要进 8GB 必须 KV int8 + 权重再压（3-bit 或双量化收紧）同时上**；单靠其一进不去。
   - 之前"每 32K 吃 5.65 G"的说法作废，正确口径是 **每 32K 上下文 1.28 G KV + 一次性 prefill 缓冲**。

## 四、对 CP1 约束的影响（需立偏差单）

CP1 冻结的学生侧硬约束是「MoE + ≥32K 上下文 + 原生多模态 + 8GB 显存可部署」：

| 约束 | 实况 | 判定 |
|---|---|---|
| ≥32K 上下文 | 4-bit 24G 实测 120K 召回 3/3（15.74 G）；8GB 硬限帧实测只到 8K（7.31 G），16K/32K OOM | ⚠️ 24G 达标；8GB 实测不达标 |
| 8GB 可部署 | fp16 KV + 4-bit 权重：8K 7.31 G ✅ / 32K ❌（差 ≥0.9 G） | ❌ 实测 32K 进不去；需 KV int8 + 权重再压 |
| MoE | 9B Dense | ❌（已记录偏差） |

**三选一（待 CP1 变更单定）：**

- **A. 工程化落地**：分块 prefill（已验证）+ **KV int8 + 权重 3-bit/双量化收紧（两项都要）**。估算 8GB 档 32K ≈ 6.71→5.2（3-bit）+ 0.64（int8 KV）+ 0.9（工作区）≈ **6.7–7.0 G**，有余量；24G 档 128K 已实测可进。代价：3-bit 掉点要补测召回（预计 0.5 天）。
- **B. 让步 8GB 档**：8GB 卡只承诺 **8K**（实测 7.31 G 稳过）；≥32K 改到 12–16G 档承诺（24G 实测 120K 可用）。验收口径改成"在指定显存档位上实测的召回@长度"。
- **C. 换学生**：选 4-bit 权重 ≤4G 的模型；云 4090D 重训约 1.5h / ¥2。

**建议**：A 路线里"分块 prefill"已验证有效，但 KV int8 + 3-bit 两项要一起做才有机会把 32K 塞进 8 G，且 3-bit 召回要补测；B 路线零成本、立刻可承诺。**推荐 B 作为当前承诺、A 作为后续优化项**，由 CP1 变更单定。

## 五、复现

云端脚本 `/root/rivermind-data/poc/train/context_probe.py`：

```bash
USE_HUB_KERNELS=NO python -u context_probe.py --lengths 32768,65536,98304 \
  --out /root/rivermind-data/poc/train/context_probe_nothink.json
```

注意：`USE_HUB_KERNELS=NO` 必须带（否则 `kernels-community/liger-kernels` 的 trust_remote_code 校验会直接抛错，模型加载前就死）。

## 六、下一步

1. ~~查清 173 KB/token 来源~~ → **已完成**：KV 就是 40.0 KB/token；多出来的是"全位置算 logits"的一次性缓冲（64K 单次申请 18.5 GiB），分块 prefill 可消。
2. ~~8GB 硬限帧实测~~ → **已完成**：fp16 KV 下 8K 通过（7.31 G）、16K/32K OOM；32K 要进 8GB 需 KV int8 + 权重再压同时上（未实施）。
3. ~~补测 120K 召回率~~ → **已完成**：121,029 tokens，召回 3/3，92 s，峰值 15.74 G。
4. 训练侧长度：token 长度分布（1999 条）≤3072 占 76.2%、≤4096 占 84.1%、≤5120 占 96.9%、≤8192 占 100%。原训练脚本 8192/5120 均 OOM；新增 `logits_to_keep` 尾部裁剪 + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后，**4096 冒烟 30 步通过（0 NaN，842.9 tok/s，峰值 21.69 G）**，8192 仍在反向 OOM。**4096 全量 1 epoch 已完成：1681 条、210 步、2,812,783 tokens、3340.8 s、841.9 tok/s、峰值 22.01 G、0 NaN，adapter 已保存 `out_full4096/epoch1`**。多模态训练链路已实测 1 步：单张渲染帧样本 loss=1.8427、grad_norm=5.4664、0 NaN、峰值 10.98 G。
5. 若 CP1 选 A 路线：实现 KV int8 + 3-bit 权重，重跑本脚本 8GB 限帧 16K/32K + 召回。
