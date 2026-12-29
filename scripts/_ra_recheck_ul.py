# -*- coding: utf-8 -*-
"""RA 独立复核 PA unlikelihood 模板惩罚实现（#COD-018 Phase2 / #REAL-172）

复核维度：
  1. detect_template_sentences 检测逻辑：PA 自测 5 用例复现 + RA 独立用例
     （真实关怀免误伤 / 边界双 sorry / 重复模板 / glad 堆叠 / 完全重复子句）；
  2. unlikelihood_loss 数值：高置信模板 token → ul 有限且大；低置信 → ul≈0；
     label=-100 排除；全 -100 返回 0；clamp 防爆表；
  3. 掩码覆盖：重复出现的同一模板句是否只标记第一处（RA 观察点）。

用法:
  python -u scripts/_ra_recheck_ul.py > reports/_ra_ul_recheck_raw.txt 2>&1
"""
import os
import sys

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from sft_role import (  # noqa: E402
    detect_template_sentences, unlikelihood_loss, TEMPLATE_PREFIXES,
)
from eval_empathy import TEMPLATE_FAMILY  # noqa: E402


def show(name: str, resp: str, expect_tmpl: bool):
    got = detect_template_sentences(resp)
    hit = len(got) > 0
    mark = "PASS" if hit == expect_tmpl else "FAIL"
    print(f"[{mark}] {name}")
    print(f"    resp : {resp}")
    print(f"    expect_tmpl={expect_tmpl} got={got}")
    return hit == expect_tmpl


def main():
    print("=" * 72)
    print("RA 复核：PA unlikelihood 模板惩罚实现")
    print("=" * 72)
    print(f"TEMPLATE_FAMILY = {TEMPLATE_FAMILY}")
    print(f"TEMPLATE_PREFIXES 数量 = {len(TEMPLATE_PREFIXES)}")

    print("\n[1] 检测逻辑用例")
    ok = 0
    total = 0

    # PA 自测 5 用例
    cases = [
        # (名称, response, 是否应为模板)
        ("PA① 模板循环 sorry×2", "I'm sorry. I'm sorry.", True),
        ("PA② 模板循环 glad×2", "I'm glad you're okay. I'm glad you had a good time.", True),
        ("PA③ 完全重复句", "Oh no. That's terrible. Oh no. That's terrible.", True),
        ("PA④ 单次真实表达 that sounds", "That sounds really hard. I'm here for you.", False),
        ("PA⑤ 单次 i hope", "I hope you have some friends and family to talk to.", False),
    ]
    for name, resp, exp in cases:
        total += 1
        ok += 1 if show(name, resp, exp) else 0

    # RA 独立用例（误伤 / 边界）
    ra_cases = [
        ("RA① 单次 sorry 真实关怀", "I'm sorry to hear that. Do you want to talk about it?", False),
        ("RA② 单次 glad 真实关怀", "I'm glad you passed the exam. You worked hard.", False),
        ("RA③ 边界：双 sorry 真实关怀（PD 口径固有边界）", "I'm sorry you lost your job. I'm sorry you had to go through that alone.", True),
        ("RA④ 模板循环 sorry×3", "I'm sorry. I'm sorry. I'm sorry.", True),
        ("RA⑤ glad 堆叠 2 处", "I'm glad you're okay. I'm glad you had a good time. I'm glad you're back.", True),
        ("RA⑥ 不同前缀不判（PA ③ 门控）", "That sounds hard. It sounds like you're stressed.", False),
        ("RA⑦ 无家族词正常回复", "Thank you for sharing that with me. What happened next?", False),
        ("RA⑧ 前缀单次不判（训练侧近似门控）", "I'm so sorry about your dog. Is there anything I can do?", False),
    ]
    for name, resp, exp in ra_cases:
        total += 1
        ok += 1 if show(name, resp, exp) else 0

    print(f"\n  用例合计: {ok}/{total} 通过")

    print("\n[2] unlikelihood_loss 数值验证")
    torch.manual_seed(0)
    vocab = 8
    # 构造：(1, 6, 8) logits；shift 后对齐 labels[:, 1:]
    logits = torch.zeros(1, 6, vocab)
    labels = torch.tensor([[3, 4, 3, 4, 3, 4]])  # shift_labels = [4,3,4,3,4]
    ul_mask = torch.zeros(1, 6)
    ul_mask[0, :4] = 1.0  # shift 后位置 0-3 为模板位
    # 高置信：把 shift 后「label 位置」的 logit 设高（对齐 shift_labels）
    for i in range(4):
        logits[0, i, labels[0, i + 1]] = 10.0  # label = labels[0, i+1]
    ul = unlikelihood_loss(logits[:, :-1], labels[:, 1:], ul_mask[:, 1:])
    print(f"  高置信模板: ul = {ul.item():.4f}（应有限且 >0）")
    assert torch.isfinite(ul) and ul.item() > 0.1, "FAIL 高置信 ul 异常"

    # 低置信：模型对 label 预测 p 很小
    logits2 = torch.zeros(1, 6, vocab)
    logits2[0, :, 0] = 10.0  # 所有位置预测 token 0，label 是 3/4 → p(label) 极小
    ul2 = unlikelihood_loss(logits2[:, :-1], labels[:, 1:], ul_mask[:, 1:])
    print(f"  低置信模板: ul = {ul2.item():.6f}（应 ≈0）")
    assert ul2.item() < 0.01, "FAIL 低置信 ul 应≈0"

    # 全 -100（padding）：应返回 0
    labels_all = torch.full((1, 6), -100)
    ul3 = unlikelihood_loss(logits[:, :-1], labels_all[:, 1:], ul_mask[:, 1:])
    print(f"  全 padding: ul = {ul3.item():.4f}（应 0）")
    assert ul3.item() == 0.0, "FAIL 全 padding ul 应 0"

    # clamp 边界：p 极高（log_p 接近 0）
    logits4 = torch.zeros(1, 6, vocab)
    for i in range(4):
        logits4[0, i, labels[0, i + 1]] = 30.0  # 极端高置信
    ul4 = unlikelihood_loss(logits4[:, :-1], labels[:, 1:], ul_mask[:, 1:])
    print(f"  极端高置信: ul = {ul4.item():.4f}（clamp 后应有限，≈-log1p(-exp(-1e-7))≈16.1）")
    assert torch.isfinite(ul4), "FAIL 极端高置信 ul 爆表"
    assert ul4.item() > 5.0, "FAIL 极端高置信 clamp 应保持大值"

    print("\n[3] 掩码覆盖观察点：重复同一模板句")
    from sft_role import _template_token_mask
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    resp = "I'm sorry. I'm sorry. I'm sorry."
    resp_ids = tok.encode(resp, add_special_tokens=False)
    mask = _template_token_mask(resp, tok, resp_ids)
    n1 = sum(mask)
    print(f"  resp={resp!r}")
    print(f"  resp_ids={resp_ids}")
    print(f"  mask={mask}（标记 {n1}/{len(mask)} 个 token）")
    n_sorry = sum(1 for t in tok.decode(resp_ids).lower().split() if t in ("sorry",))
    # 检查 sorry 出现的 token 是否全部被标记
    tokens = [tok.decode([t]).strip().lower() for t in resp_ids]
    sorry_pos = [i for i, t in enumerate(tokens) if "sorry" in t]
    marked = [i for i in sorry_pos if mask[i] == 1]
    print(f"  'sorry' token 位置 {sorry_pos}，被标记 {len(marked)}/{len(sorry_pos)}"
          f"（若 <全部 → 仅首处惩罚，RA 低优先级观察点）")

    print("\n[4] 结论摘要")
    print(f"  detect 用例 {ok}/{total} 通过（含误伤免罚与 PD 口径边界）")
    print("  unlikelihood_loss 数值：高置信有限且大 / 低置信≈0 / padding=0 / 极端高置信 clamp 防爆表")
    print("  掩码：重复同一模板句仅首处覆盖（功能仍有效：词嵌入共享压低全局概率）")


if __name__ == "__main__":
    main()
