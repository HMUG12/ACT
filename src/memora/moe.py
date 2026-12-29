"""Memora MoE 路由层

三层解耦架构的第一层：个性与知识路由。
8 个专家按功能分为三类：
  - 角色专家 (role)       x3：存储角色说话风格 / 口头禅 / 背景设定
  - 知识专家 (knowledge)  x3：存储通用世界知识
  - 情感专家 (emotion)    x2：存储情绪回应模式

每次仅激活最相关的 top-2 个专家，极大节省显存与计算。

参考 nanosarvam 的 MoELayer（SwiGLU 专家 + top-k 稀疏路由 + shared expert），
新增「专家类型分工」元数据与 load balancing loss，为后续 PSL 训练提供基础。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """专家 FFN：SiLU 门控的 GLU。"""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # 进入 SiLU
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # 旁路
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # 输出

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# 专家类型常量
ROLE = "role"
KNOWLEDGE = "knowledge"
EMOTION = "emotion"

# 默认 8 专家类型分配：3 角色 + 3 知识 + 2 情感
DEFAULT_EXPERT_TYPES = [ROLE] * 3 + [KNOWLEDGE] * 3 + [EMOTION] * 2


class MemoraMoE(nn.Module):
    """Memora 混合专家路由层（角色 / 知识 / 情感分工）。"""

    def __init__(
        self,
        dim: int,
        n_experts: int = 8,
        n_active: int = 2,
        expert_hidden_dim: int = 512,
        expert_types: list[str] | None = None,
        use_shared_expert: bool = True,
    ):
        super().__init__()
        assert n_active <= n_experts
        self.dim = dim
        self.n_experts = n_experts
        self.n_active = n_active
        self.expert_types = list(expert_types or DEFAULT_EXPERT_TYPES)
        assert len(self.expert_types) == n_experts, "expert_types 数量必须等于 n_experts"

        # 路由器：输出每个专家的 logits
        self.gate = nn.Linear(dim, n_experts, bias=False)

        # 显式 persona 条件注入（PD #REAL-095）：persona 向量 p 对路由 logits 的逐 token 偏置。
        # router_logits = gate(x) + persona_bias(p)。zero-init 使初始 persona 不改变路由，
        # 从已有权重续训时稳起步。
        self.persona_bias = nn.Linear(dim, n_experts, bias=False)
        nn.init.zeros_(self.persona_bias.weight)

        # 专家
        self.experts = nn.ModuleList(
            [SwiGLU(dim, expert_hidden_dim) for _ in range(n_experts)]
        )

        # 共享专家（始终激活，参考 DeepSeek-V2）
        self.use_shared_expert = use_shared_expert
        self.shared_expert = SwiGLU(dim, expert_hidden_dim) if use_shared_expert else None

        # 路由统计缓存（供 load balancing loss 使用）
        self._router_probs: torch.Tensor | None = None
        self._selected_experts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, persona: torch.Tensor | None = None) -> torch.Tensor:
        out, router_probs, selected = self._forward(x, persona)
        # 缓存供 load balancing loss 使用
        # 注意：router_probs 必须保留梯度（不能 detach），否则 load_balance_loss
        # 对 gate 无梯度，防专家坍缩机制失效（Q-P1-015）。
        self._router_probs = router_probs
        self._selected_experts = selected.detach()
        return out

    def _forward(
        self, x: torch.Tensor, persona: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行路由前向，返回 (out, router_probs, selected)。

        persona: 显式 persona 条件向量 p [B, D]（PD #REAL-095）；非 None 时对路由
        logits 加逐 token 偏置 persona_bias(p)，使角色条件显式影响专家路由。

        将 router_probs / selected 作为返回值暴露（而非仅实例缓存），
        以便在 gradient checkpointing 下作为 checkpoint 函数的输出保留梯度，
        避免「实例缓存 + checkpoint + aux loss」组合下 aux loss 梯度被截断
        （RA-005 技术债）。
        """
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)

        router_logits = self.gate(x_flat)                # [N, n_experts]
        if persona is not None:
            p_flat = persona.repeat_interleave(seq_len, dim=0)  # [N, D]
            router_logits = router_logits + self.persona_bias(p_flat)  # PD #REAL-095
        router_probs = F.softmax(router_logits, dim=-1)

        # top-k 选择并归一化
        top_probs, selected = torch.topk(router_probs, self.n_active, dim=-1)
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(x_flat)
        # 逐专家 gather / scatter-add，避免 per-token 循环
        for eid in range(self.n_experts):
            mask = selected == eid                        # [N, n_active]
            if not mask.any():
                continue
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            w = top_probs[token_idx, slot_idx].unsqueeze(-1)
            expert_out = self.experts[eid](x_flat[token_idx])
            out.scatter_add_(
                0,
                token_idx.unsqueeze(-1).expand_as(expert_out),
                expert_out * w,
            )

        if self.use_shared_expert:
            out = out + self.shared_expert(x_flat)

        return out.view(bsz, seq_len, dim), router_probs, selected

    @staticmethod
    def compute_load_balance_loss(
        router_probs: torch.Tensor,
        selected: torch.Tensor,
        n_experts: int,
        n_active: int,
    ) -> torch.Tensor:
        """Switch-Transformer 风格负载均衡损失，防止专家坍缩（纯函数，梯度安全）。

        loss = n_experts * sum_i(f_i * P_i)
          f_i = 分派到专家 i 的 token 比例
          P_i = 专家 i 的平均路由概率
        """
        n = router_probs.size(0)
        one_hot = F.one_hot(selected, num_classes=n_experts).float()  # [N, k, E]
        f = one_hot.sum(dim=(0, 1)) / (n * n_active)                  # [E]
        p = router_probs.mean(dim=0)                                  # [E]
        return n_experts * (f * p).sum()

    def load_balance_loss(self) -> torch.Tensor:
        """从实例缓存读取上次 forward 的 router_probs/selected 计算负载均衡损失。"""
        if self._router_probs is None or self._selected_experts is None:
            return torch.zeros((), device=self.gate.weight.device)
        return self.compute_load_balance_loss(
            self._router_probs, self._selected_experts, self.n_experts, self.n_active
        )


if __name__ == "__main__":
    # 冒烟测试：验证 top-2 激活行为 + 前向/反向
    torch.manual_seed(0)
    moe = MemoraMoE(dim=1024)
    x = torch.randn(2, 8, 1024, requires_grad=True)

    y = moe(x)
    print(f"输入: {x.shape} -> 输出: {y.shape}")

    # 激活专家数验证
    sel = moe._selected_experts
    print(f"激活专家数/ token = {sel.shape[-1]} (期望 2)")
    print(f"专家类型分布 = {moe.expert_types}")

    # 负载均衡损失
    lb_loss = moe.load_balance_loss()
    print(f"load balancing loss = {lb_loss.item():.4f}")

    # 反向
    y.sum().backward()
    print(f"gate 梯度形状 = {moe.gate.weight.grad.shape}, 是否含 NaN = {torch.isnan(moe.gate.weight.grad).any().item()}")

    total = sum(p.numel() for p in moe.parameters())
    print(f"MoE 参数量 = {total:,} ({total / 1e6:.2f}M)")
    print("MoE 冒烟测试通过")
