"""RAG 增强层自测（T2.3）

验证项：
1. 默认知识库构建（内置片段即插即用）
2. 检索召回正确性（query 语义匹配 top-1）
3. 检索条数 3-5 可配（top_k=3 / 5）
4. RAGLayer 维度对齐（[B,L,1024] -> [B,L,1024]）
5. 门控 zero-init（初始恒等，不干扰上游行为）
6. 端到端反向梯度（gate 梯度非零 + 三模块串联梯度回传）
7. 参数量统计
8. 知识库持久化 save/load

用法: python scripts/rag_smoke_test.py
"""
import os
import sys

import numpy as np
import faiss  # noqa: F401  先于 torch import（Windows DLL 加载顺序规避）

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))

import torch  # noqa: E402

from memora import KnowledgeBase, RAGLayer, default_knowledge_base  # noqa: E402
from memora.moe import MemoraMoE  # noqa: E402
from memora.ssm import EmotionGatedSSM  # noqa: E402

DIM = 1024
PASS = "PASS"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{PASS if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        raise SystemExit(f"自测失败: {name}")


def main():
    torch.manual_seed(0)
    print("=" * 60)
    print("T2.3 RAG 增强层自测")
    print("=" * 60)

    # 1. 默认知识库构建
    kb = default_knowledge_base(dim=DIM)
    check("默认知识库构建", len(kb) > 30, f"片段数={len(kb)}")
    cats = {m.get("category") for m in kb.metadatas}
    check("知识分类齐全", {"role", "emotion", "knowledge"} <= cats, f"分类={sorted(cats)}")

    # 2. 检索召回正确性（role / emotion / knowledge 各一例）
    role_q = "毒舌 嘲讽 刻薄 嘴硬"
    role_top1 = kb.search(role_q, top_k=1)[0][0]
    check("检索召回(role)", "毒舌" in role_top1, f"top1={role_top1[:20]}...")

    emo_q = "朋友难过 怎么安慰 悲伤"
    emo_top1 = kb.search(emo_q, top_k=1)[0][0]
    check("检索召回(emotion)", "安慰" in emo_top1, f"top1={emo_top1[:20]}...")

    kn_q = "太阳系 有几颗行星 天文"
    kn_top1 = kb.search(kn_q, top_k=1)[0][0]
    check("检索召回(knowledge)", "行星" in kn_top1, f"top1={kn_top1[:20]}...")

    # 3. 检索条数 3-5 可配
    texts3, embs3, scores3, _ = kb.search(role_q, top_k=3)
    texts5, embs5, scores5, _ = kb.search(role_q, top_k=5)
    check("top_k=3 生效", len(texts3) == 3 and embs3.shape == (3, DIM))
    check("top_k=5 生效", len(texts5) == 5 and embs5.shape == (5, DIM))
    check("分数降序", bool((np.diff(scores3) <= 0).all()), f"scores={scores3.round(3)}")

    # 批量查询（B 组）
    batch_q = np.stack([kb.search(role_q, 1)[1][0], kb.search(emo_q, 1)[1][0]])
    batch_embs = kb.search_embeddings(batch_q, top_k=3)
    check("批量查询形状", batch_embs.shape == (2, 3, DIM), f"shape={batch_embs.shape}")

    # 4. RAGLayer 维度对齐
    rag = RAGLayer(dim=DIM, top_k=3, knowledge_base=kb)
    x = torch.randn(2, 32, DIM)
    y = rag(x)
    check("维度对齐", tuple(y.shape) == (2, 32, DIM), f"out={tuple(y.shape)}")

    # 5. 门控 zero-init：初始恒等（不干扰 MoE+SSM）
    with torch.no_grad():
        y0 = rag(x)
    check("门控 zero-init 恒等", bool(torch.allclose(y0, x)), f"max|y-x|={ (y0 - x).abs().max().item():.2e}")
    check("gate 初始值=0", bool(rag.gate.item() == 0.0), f"gate={rag.gate.item()}")

    # 6. 端到端反向 + 三模块串联梯度回传（预热 T2.4）
    moe = MemoraMoE(dim=DIM)
    ssm = EmotionGatedSSM(dim=DIM)
    full = torch.nn.Sequential(moe, ssm, rag)
    out = full(x)
    loss = (out**2).mean() + 0.01 * moe.load_balance_loss()
    loss.backward()

    gate_grad_ok = rag.gate.grad is not None and not torch.isnan(rag.gate.grad).any()
    check("RAG gate 梯度正常", gate_grad_ok, f"gate.grad={rag.gate.grad.item() if rag.gate.grad is not None else None:.3e}")
    # proj 梯度：首轮 gate=0 时梯度为 0（设计预期），调大 gate 后须恢复梯度
    if rag.proj.weight.grad is not None and (rag.proj.weight.grad.abs().sum() > 0):
        check("RAG proj 梯度正常", True, "gate 非 0 时直通")
    else:
        with torch.no_grad():
            rag.gate.add_(torch.tensor(0.5))
        loss2 = (full(x) ** 2).mean()
        full.zero_grad()
        loss2.backward()
        proj_grad_ok = rag.proj.weight.grad is not None and (rag.proj.weight.grad.abs().sum() > 0)
        check("RAG proj 梯度正常(第二轮)", proj_grad_ok, "gate 非零后 proj 恢复梯度")
    moe_grad_ok = moe.gate.weight.grad is not None and not torch.isnan(moe.gate.weight.grad).any()
    ssm_grad_ok = ssm.A_log.grad is not None and not torch.isnan(ssm.A_log.grad).any()
    check("MoE 上游梯度回传", moe_grad_ok)
    check("SSM 上游梯度回传", ssm_grad_ok)
    check("三模块输出形状", tuple(out.shape) == (2, 32, DIM))

    # 7. 参数量统计
    rag_params = sum(p.numel() for p in rag.parameters())
    check("参数量统计", rag_params > 0, f"RAGLayer={rag_params:,} ({rag_params / 1e6:.3f}M)")

    # 8. 持久化 save/load
    kb_path = os.path.join(_ACT_DIR, "data", "knowledge_base_test")
    kb.save(kb_path)
    kb2 = KnowledgeBase.load(kb_path)
    check("save/load 片段数一致", len(kb2) == len(kb), f"{len(kb)} -> {len(kb2)}")
    kb2_top1 = kb2.search(role_q, top_k=1)[0][0]
    check("load 后检索一致", kb2_top1 == role_top1, f"top1={kb2_top1[:20]}...")

    # 9. 空知识库直通
    empty = KnowledgeBase(dim=DIM)
    rag_empty = RAGLayer(dim=DIM, knowledge_base=empty)
    with torch.no_grad():
        y_empty = rag_empty(x)
    check("空知识库恒等直通", bool(torch.equal(y_empty, x)))

    print("=" * 60)
    print("T2.3 RAG 自测全部通过")
    print(f"知识库: {len(kb)} 片段 / RAGLayer 参数量: {rag_params:,} ({rag_params / 1e6:.3f}M)")
    print("=" * 60)


if __name__ == "__main__":
    main()
