"""CP2 联合冒烟测试：MoE 路由层 + SSM 记忆层拼接验证

验证：
1. MoE 输出 -> SSM 输入 维度对齐（1024）
2. 端到端前向 + 反向（含 load balancing loss）
3. 参数量统计

用法: python scripts/cp2_smoke_test.py
"""
import os
import sys
from collections import Counter

_MEMORA_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "memora")
sys.path.insert(0, os.path.abspath(_MEMORA_DIR))

import torch

from moe import MemoraMoE
from ssm import EmotionGatedSSM


def main():
    torch.manual_seed(0)
    dim = 1024
    b, l = 2, 32

    moe = MemoraMoE(dim=dim)
    ssm = EmotionGatedSSM(dim=dim)

    x = torch.randn(b, l, dim, requires_grad=True)

    # 拼接：MoE 输出 -> SSM 输入（维度对齐 1024）
    m_out = moe(x)
    assert m_out.shape == (b, l, dim), f"MoE 输出形状异常: {m_out.shape}"
    s_out = ssm(m_out)
    assert s_out.shape == (b, l, dim), f"SSM 输出形状异常: {s_out.shape}"

    # 端到端反向（含负载均衡损失）
    loss = (s_out ** 2).mean() + 0.01 * moe.load_balance_loss()
    loss.backward()

    moe_grad_ok = moe.gate.weight.grad is not None and not torch.isnan(moe.gate.weight.grad).any()
    ssm_grad_ok = ssm.A_log.grad is not None and not torch.isnan(ssm.A_log.grad).any()

    moe_params = sum(p.numel() for p in moe.parameters())
    ssm_params = sum(p.numel() for p in ssm.parameters())

    print("=" * 50)
    print("CP2 联合冒烟测试（MoE + SSM）")
    print(f"拼接输出形状 : {tuple(s_out.shape)}")
    print(f"loss          : {loss.item():.4f}")
    print(f"MoE 梯度正常  : {moe_grad_ok}")
    print(f"SSM 梯度正常  : {ssm_grad_ok}")
    print(f"MoE 参数量    : {moe_params:,} ({moe_params / 1e6:.2f}M)")
    print(f"SSM 参数量    : {ssm_params:,} ({ssm_params / 1e6:.2f}M)")
    print(f"合计          : {moe_params + ssm_params:,} ({(moe_params + ssm_params) / 1e6:.2f}M)")
    print(f"专家类型分布  : {dict(Counter(moe.expert_types))}")
    print("=" * 50)
    print("通过" if (moe_grad_ok and ssm_grad_ok) else "失败")


if __name__ == "__main__":
    main()
