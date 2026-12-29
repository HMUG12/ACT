"""RA 专家激活分布深挖（#REAL-093 RA 主线）

诊断目标：persona 失效的架构定位——
  1. MoE 8 专家在 30 角色下激活分布是否呈现角色特异（角色是否路由到不同专家）；
  2. SSM 情感门控是否对 persona 条件产生响应。

三个实验：
  E1 角色样本激活分布：按角色聚合 12 层 MoE 的 top-2 专家激活频率，量化角色间差异；
  E2 persona 对照：固定 prompt、换 30 个 persona，观察激活分布是否随 persona 变化；
  E3 SSM 门控响应：hook emotion_gate，比较不同 persona 的 gate 偏移幅度与差异。

用法：
  python scripts/analyze_expert_activation.py --max-per-role 15 --n-prompt 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["HF_HOME"] = "F:\\hf_cache"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "1"  # 强制本地缓存，避免连接 huggingface.co 超时
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Windows DLL 规避：pandas / faiss 必须先于 torch import
import pandas  # noqa: F401
import faiss  # noqa: F401

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ACT_DIR, "src"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from memora import MemoraModel  # noqa: E402
from data_schema import USER_PREFIX, ASSISTANT_PREFIX  # noqa: E402

PERSONA_TEMPLATE = "[角色设定] 你是「{role_name}」：{persona}\n"
MEMORA_DATA = os.environ.get("MEMORA_DATA", "F:\\memora_data")
CKPT = os.path.join(MEMORA_DATA, "models", "memora_role_v2", "memora_role.pt")
DATA = os.path.join(MEMORA_DATA, "processed", "role", "role_core_v3.json")


def encode_prompt(role_name: str, persona: str, prompt: str, tok):
    """prefix 格式编码，返回 (input_ids, persona_ids)。

    persona_ids 为 persona 前缀文本的独立编码（PD #REAL-095 显式条件注入），
    供 model.forward(persona_ids=...) 编码条件向量 p。
    """
    persona_text = PERSONA_TEMPLATE.format(role_name=role_name, persona=persona) if role_name else ""
    text = f"{persona_text}{USER_PREFIX}{prompt}\n{ASSISTANT_PREFIX}"
    ids = tok.encode(text, add_special_tokens=False)
    pids = tok.encode(persona_text, add_special_tokens=False) if persona_text else None
    inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    pid = torch.tensor(pids, dtype=torch.long).unsqueeze(0) if pids else None
    return inp, pid


@torch.no_grad()
def forward_collect(model: MemoraModel, input_ids: torch.Tensor, device: str, persona_ids=None):
    """前向并收集每层 MoE 的 selected / router_probs 与 SSM emotion_gate 输出。"""
    gate_outputs: list[torch.Tensor] = []
    hooks = []

    def make_hook(container):
        def hook(module, inp, out):
            container.append(out.detach())
        return hook

    for block in model.blocks:
        h = block.ssm.emotion_gate.register_forward_hook(make_hook(gate_outputs))
        hooks.append(h)

    pid = persona_ids.to(device) if persona_ids is not None else None
    model.forward(input_ids.to(device), persona_ids=pid)

    # 收集 MoE 激活（每层 [B*L, n_active]）
    selected_per_layer = []
    probs_per_layer = []
    for block in model.blocks:
        selected_per_layer.append(block.moe._selected_experts)   # [B*L, 2]
        probs_per_layer.append(block.moe._router_probs)          # [B*L, 8]

    for h in hooks:
        h.remove()

    return selected_per_layer, probs_per_layer, gate_outputs


def activation_freq(selected_per_layer, n_experts: int) -> torch.Tensor:
    """聚合所有层的专家激活频率 [n_experts]。"""
    counts = torch.zeros(n_experts)
    for sel in selected_per_layer:
        for eid in range(n_experts):
            counts[eid] += (sel == eid).sum().item()
    total = counts.sum()
    return counts / total if total > 0 else counts


def l1(a, b) -> float:
    return float((a - b).abs().sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-role", type=int, default=15)
    ap.add_argument("--n-prompt", type=int, default=5)
    ap.add_argument("--max-role", type=int, default=30)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[RA] device={device}")

    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    samples = json.loads(Path(args.data).read_text(encoding="utf-8"))["samples"]
    by_role: dict[str, list] = defaultdict(list)
    for s in samples:
        by_role[s["metadata"]["role_name"]].append(s)
    roles = list(by_role.keys())[: args.max_role]
    print(f"[RA] 角色数={len(roles)}，样本总数={len(samples)}")

    model = MemoraModel(vocab_size=tok.vocab_size, dim=1024, n_layers=12, pad_token_id=tok.pad_token_id)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    n_experts = model.blocks[0].moe.n_experts
    print(f"[RA] 模型加载完成，opt_step={ckpt.get('opt_step', '?')}，n_experts={n_experts}")

    # ---------- E1 角色样本激活分布 ----------
    print("\n[E1] 角色样本激活分布（每角色 %d 条）" % args.max_per_role)
    role_freq = {}
    role_layer_freq = {}
    for role in roles:
        ss = by_role[role][: args.max_per_role]
        freqs = []
        layer_freqs = [[] for _ in range(model.n_layers)]
        for s in ss:
            inp, pid = encode_prompt(role, s["metadata"]["persona"], s["prompt"], tok)
            sel, probs, _ = forward_collect(model, inp, device, pid)
            freqs.append(activation_freq(sel, n_experts))
            for li in range(model.n_layers):
                layer_freqs[li].append(activation_freq([sel[li]], n_experts))
        role_freq[role] = torch.stack(freqs).mean(dim=0)
        role_layer_freq[role] = [torch.stack(layer_freqs[li]).mean(dim=0) for li in range(model.n_layers)]

    global_freq = torch.stack(list(role_freq.values())).mean(dim=0)
    print("  全局专家激活频率（按角色均值）:", [f"{x:.3f}" for x in global_freq.tolist()])

    # 角色间差异：两两 L1 距离的均值/最大
    dists = []
    rk = list(role_freq.keys())
    for i in range(len(rk)):
        for j in range(i + 1, len(rk)):
            dists.append(l1(role_freq[rk[i]], role_freq[rk[j]]))
    mean_pair = sum(dists) / len(dists) if dists else 0.0
    max_pair = max(dists) if dists else 0.0
    # 角色分布 vs 全局分布的 L1（角色偏离全局的程度）
    dev = [l1(role_freq[r], global_freq) for r in rk]
    print(f"  角色间两两 L1 距离：mean={mean_pair:.4f}  max={max_pair:.4f}")
    print(f"  角色 vs 全局 L1 偏差：mean={sum(dev)/len(dev):.4f}  max={max(dev):.4f}")

    # 每层角色间差异（定位差异集中在哪些层）
    print("  各层角色间激活频率方差（衡量角色特异性是否随层加深）:")
    layer_var = []
    for li in range(model.n_layers):
        v = torch.stack([role_layer_freq[r][li] for r in rk]).var(dim=0).mean().item()
        layer_var.append(v)
        print(f"    layer {li:2d}: 角色间激活方差={v:.5f}")

    # ---------- E2 persona 对照 ----------
    print("\n[E2] persona 对照（固定 prompt × %d persona）" % len(roles))
    prompts = [
        "Hello",
        "How are you?",
        "What do you think about this?",
        "Tell me about yourself",
        "Good morning",
    ][: args.n_prompt]
    persona_effect = []
    for p in prompts:
        freqs = []
        for role in roles:
            s = by_role[role][0]
            inp, pid = encode_prompt(role, s["metadata"]["persona"], p, tok)
            sel, probs, _ = forward_collect(model, inp, device, pid)
            freqs.append(activation_freq(sel, n_experts))
        st = torch.stack(freqs)
        spread = st.var(dim=0).mean().item()
        persona_effect.append(spread)
        print(f"  prompt='{p}': persona 间激活频率方差={spread:.5f}")

    # ---------- E3 SSM 门控响应 ----------
    print("\n[E3] SSM 情感门控响应")
    gate_mag_by_layer = defaultdict(list)
    gate_off_by_role = {}
    for role in roles:
        s = by_role[role][0]
        inp, pid = encode_prompt(role, s["metadata"]["persona"], s["prompt"], tok)
        _, _, gates = forward_collect(model, inp, device, pid)
        for li, g in enumerate(gates):
            # g: emotion_gate 输出 [1, d_state]，gate 偏移量（gate = 1 + g）
            gate_mag_by_layer[li].append(float(g.abs().mean().item()))
        gate_off_by_role[role] = torch.stack([g.abs().mean(dim=-1).squeeze(0) for g in gates])

    print("  各层 emotion_gate 输出平均 |偏移|（0=zero-init 未激活）:")
    for li in range(model.n_layers):
        m = sum(gate_mag_by_layer[li]) / len(gate_mag_by_layer[li])
        print(f"    layer {li:2d}: |gate 偏移| = {m:.6f}")

    # 角色间 gate 偏移差异
    gk = list(gate_off_by_role.keys())
    gdists = []
    for i in range(len(gk)):
        for j in range(i + 1, len(gk)):
            gdists.append(float((gate_off_by_role[gk[i]] - gate_off_by_role[gk[j]]).abs().mean().item()))
    print(f"  角色间 gate 偏移平均差异 = {sum(gdists)/len(gdists):.6f}" if gdists else "  (无数据)")

    # ---------- 汇总结论 ----------
    print("\n[汇总]")
    print(f"  global_freq = {[f'{x:.3f}' for x in global_freq.tolist()]}")
    print(f"  E1 角色间两两 L1 mean = {mean_pair:.4f}")
    print(f"  E2 persona 间方差 mean = {sum(persona_effect)/len(persona_effect):.5f}")
    if gate_mag_by_layer:
        all_gate = [v for vals in gate_mag_by_layer.values() for v in vals]
        print(f"  E3 gate |偏移| 全层平均 = {sum(all_gate)/len(all_gate):.6f}")

    if args.out:
        out = {
            "global_freq": [round(float(x), 4) for x in global_freq.tolist()],
            "E1_pairwise_l1_mean": round(mean_pair, 4),
            "E1_pairwise_l1_max": round(max_pair, 4),
            "E1_layer_var": [round(x, 5) for x in layer_var],
            "E2_persona_var": [round(x, 5) for x in persona_effect],
            "E3_gate_mag_mean": {str(k): round(sum(v) / len(v), 6) for k, v in gate_mag_by_layer.items()},
        }
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[RA] 结果已写 {args.out}")


if __name__ == "__main__":
    main()
