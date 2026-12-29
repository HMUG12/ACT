# CP3 批量蒸馏总报告（v2 · 含 4 轮）

**日期**：2026-12-28
**老师**：`qwen4-35b-a3b`（阿里百炼 API，免费额度 1M）

---

## 一、额度使用（已用完 1M）

| 轮次 | 样本 | tokens | 状态 |
|---|---|---|---|
| 1 | 52 | 171,319 | timeout 中断 |
| 2 | 55 | 212,714 | timeout 中断 |
| 3 | 67 | 256,543 | 完整跑完 |
| 4 | 进行中 | — | 用完剩余 |
| **合计** | **174+** | **640,576** | 剩余约 36 万 → 第 4 轮消耗中 |

---

## 二、数据产出（截至第 3 轮，174 条）

| 子类 | 通过 | 失败 | 通过率 |
|---|---|---|---|
| **A_svg_illustration** | 62 | 10 | **86%** |
| **A_svg_animation** | 40 | 5 | **89%** |
| A_webui_page | 4 | 31 | **11%** ⚠️ |
| **D_plan** | 3 | 8 | 27% |
| **E_spec** | 8 | 0 | **100%** |
| **总计** | **117** | **54** | **68%** |

---

## 三、关键发现

### 1. WebUI 通过率低（11%），是验证口径问题

**根因**：模型写的 WebUI 页面高度 1000+px，而验证工具用 800×600 视口做「越界」判定 → 全判越界。
**浏览器里页面本来就垂直滚动**，这不算缺陷。
**建议**：WebUI 类的 layout_violation 改为只查水平越界，或按页面总高度判断。

### 2. D_plan 通过率低（27%），是 max_tokens 截断

D_plan 要输出「思考过程 + JSON」，4096 tokens 不够 → JSON 被截断 → `json_parse_fail`。
第 3 轮改 `--max-tokens 8192` 后有 3 条通过（之前 0 条）——**方向正确，还需再调大**。

### 3. E_spec 100% 通过

8/8 全过——E 类任务简单、输出短，没有截断问题。

### 4. 4 类「确定性」Gate 抓到了真实问题

- `render_success` 失败 7 条（有代码但渲染不出画面）
- `frame_determinism` / `seek_consistency` 失败 7 条（同一帧两次渲染不一致）
- `layout_violation` 失败 27 条（多为 WebUI 的视口问题）

---

## 四、数据文件

| 文件 | 内容 |
|---|---|
| `data/memore-d1/distill/bulk_ok_qwen4-35b-a3b.jsonl` | 117 条通过 |
| `data/memore-d1/distill/bulk_fail_qwen4-35b-a3b.jsonl` | 54 条失败（含失败原因，可作 C 类修正源） |
| `data/memore-d1/distill/bulk_work/` | 每条样本的渲染验证报告 |
| `data/memore-d1/distill/usage_ledger.json` | 用量台账 |
| `data/memore-d1/distill/bulk_usage_qwen4-35b-a3b.json` | 第 3 轮 usage |

---

## 五、下一步建议

1. **修 WebUI 判定**（不花钱）——能释放 31 条失败样本里的 WebUI 数据
2. **D_plan 再加 max_tokens**（用 qwen4-max 的 1M 额度）
3. **qwen4-max 的 1M 免费额度还没用** —— 用它跑 D/E 类思维链（更强）
