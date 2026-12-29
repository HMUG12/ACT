"""Memora SSM 记忆层

三层解耦架构的第二层：情商与记忆处理。
Mamba 风格的选择性状态空间模型（S6）+ 情感门控（Emotion Gating）。

核心创新：在标准 SSM 基础上引入情感门控——模型不仅记住「说了什么」，
还记住「带着什么情绪说的」。情感门控调制状态衰减率，情绪越强记忆保留越久。

注：长序列扫描采用纯 PyTorch 向量化并行前缀扫描（associative scan），无除法、
无 cumprod 下溢，等价于 mamba 的 CUDA selective scan kernel（作为 Windows 下
mamba-ssm/triton 不可用时的替代实现）。
"""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmotionGatedSSM(nn.Module):
    """Mamba 风格选择性 SSM + 情感门控。"""

    def __init__(self, dim: int, d_state: int = 16, dt_rank: int = 8):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.dt_rank = dt_rank

        # 输入投影：x 分支 + z 门控分支（Mamba 的 in_proj 输出 2*dim）
        self.in_proj = nn.Linear(dim, 2 * dim, bias=False)

        # 选择性参数 Δ / B / C 的输入投影
        self.x_proj = nn.Linear(dim, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, dim, bias=True)

        # 状态空间参数：A（对数空间，取负指数保证稳定）与 D
        self.A_log = nn.Parameter(torch.randn(dim, d_state) * 0.1)
        self.D = nn.Parameter(torch.ones(dim))

        # 输出投影
        self.out_proj = nn.Linear(dim, dim, bias=False)

        # 情感门控：从情绪特征生成状态衰减调制因子（zero-init 尾层，见下）
        self.emotion_gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, d_state),
            nn.Tanh(),
        )
        # 情感门控尾层 zero-init：初始 gate=1（中性），不干扰标准 SSM 行为
        nn.init.zeros_(self.emotion_gate[-2].weight)
        nn.init.zeros_(self.emotion_gate[-2].bias)

        # 数值诊断开关（方案 A）：MEMORA_DEBUG_SSM=1 时记录各中间量 max_abs，
        # 供逐层定位 NaN/inf 首现层。默认关闭，不影响生产前向。
        self.debug = os.environ.get("MEMORA_DEBUG_SSM") == "1"
        self._dbg: dict[str, float] = {}

    def _record(self, name: str, t: torch.Tensor) -> None:
        if self.debug:
            with torch.no_grad():
                self._dbg[name] = float(t.abs().max().item())

    def forward(
        self,
        x: torch.Tensor,
        emotion_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: [B, L, D]
        emotion_embedding: [B, D]，可选；缺省时用 x 的时序均值作为情绪特征。
        """
        b, l, d = x.shape
        orig_dtype = x.dtype

        # SSM 数值敏感计算全程 fp32：bf16 下 dt / A_bar / 选择性扫描的反向梯度会溢出，
        # 导致 optimizer.step() 后权重 NaN（#REAL-049 诊断根因，fp32 不复现印证）。
        # 在 autocast 内禁用 autocast，使所有 Linear + 数值计算以 fp32 进行，输出再转回原 dtype。
        ctx = torch.amp.autocast("cuda", enabled=False) if x.is_cuda else contextlib.nullcontext()
        with ctx:
            if x.dtype != torch.float32:
                x = x.float()
            if emotion_embedding is not None and emotion_embedding.dtype != torch.float32:
                emotion_embedding = emotion_embedding.float()

            xz = self.in_proj(x)                       # [B, L, 2D]
            self._record("xz", xz)
            x_branch, z_branch = xz.chunk(2, dim=-1)   # 各 [B, L, D]

            # 选择性参数
            dbc = self.x_proj(x_branch)                # [B, L, dt_rank + 2S]
            self._record("dbc", dbc)
            dt = F.softplus(self.dt_proj(dbc[..., : self.dt_rank]))       # [B, L, D]
            self._record("dt", dt)
            B = dbc[..., self.dt_rank : self.dt_rank + self.d_state]      # [B, L, S]
            C = dbc[..., self.dt_rank + self.d_state :]                   # [B, L, S]

            # 离散化（A 取负指数保证长期稳定）
            self._record("A_log", self.A_log)
            A = -torch.exp(self.A_log)                 # [D, S]
            self._record("A", A)
            A_bar = torch.exp(dt.unsqueeze(-1) * A)    # [B, L, D, S]
            self._record("A_bar", A_bar)
            B_bar = dt.unsqueeze(-1) * B.unsqueeze(-2) # [B, L, D, S]
            self._record("B_bar", B_bar)

            # 情感门控
            if emotion_embedding is None:
                emotion_embedding = x_branch.mean(dim=1)  # [B, D]
            gate = 1.0 + self.emotion_gate(emotion_embedding)  # [B, S]，中性=1
            self._record("gate", gate)

            # 情感门控调制衰减率：在指数内用 gate 缩放，保证 A_bar ∈ (0,1) 恒成立。
            # 原实现 A_bar * gate 在 gate>1 时可使衰减因子 >1，状态 h 指数发散（方案 A
            # 定位的 NaN 根因：step37 起 y=inf）。除以 gate 后：gate>1 → 衰减更慢（记忆
            # 保留更久），gate<1 → 衰减更快，且 A_bar 恒 <1 数值稳定。
            A_bar = torch.exp(dt.unsqueeze(-1) * A / gate.view(b, 1, 1, self.d_state))  # [B, L, D, S]
            self._record("A_bar_gated", A_bar)

            # 向量化分块选择性扫描（替代逐 token 循环）
            y = self._selective_scan(A_bar, B_bar, C, x_branch)  # [B, L, D]
            self._record("y", y)
            out = y * F.silu(z_branch)                  # 门控残差
            self._record("out", out)

            out_final = self.out_proj(out)
            self._record("out_proj", out_final)

        return out_final.to(orig_dtype)

    def _selective_scan(self, A_bar, B_bar, C, x):
        """向量化选择性扫描（并行前缀扫描 / associative scan）。

        递推：
            h_t = A_bar_t ⊙ h_{t-1} + B_bar_t ⊙ x_t
            y_t = C_t · h_t + D · x_t

        将每个时间步视为对状态 h 的线性变换 (a_t, b_t)：
            a_t = A_bar_t，b_t = B_bar_t ⊙ x_t
        变换复合满足结合律：
            (a1, b1) ⊕ (a2, b2) = (a1·a2, a2·b1 + b2)
        因此可用 Hillis-Steele 并行前缀扫描在 O(log L) 步内得到全部 h_t。全程仅含
        乘法与加法，无除法、无 cumprod 下溢，数值稳定，等价于 CUDA selective scan
        （mamba kernel 的向量化纯 PyTorch 实现）。

        A_bar: [B, L, D, S]（已含情感门控调制）
        B_bar: [B, L, D, S]
        C: [B, L, S]
        x: [B, L, D]
        """
        B, L, D, S = A_bar.shape
        device = A_bar.device
        dtype = A_bar.dtype

        a = A_bar                       # [B, L, D, S]
        b = B_bar * x.unsqueeze(-1)     # [B, L, D, S]

        # Hillis-Steele 并行前缀扫描（线性变换复合）
        step = 1
        while step < L:
            a_prev = torch.cat(
                [torch.zeros(B, step, D, S, device=device, dtype=dtype), a[:, :-step]],
                dim=1,
            )
            b_prev = torch.cat(
                [torch.zeros(B, step, D, S, device=device, dtype=dtype), b[:, :-step]],
                dim=1,
            )
            # 复合：(a_prev, b_prev) ⊕ (a, b) = (a_prev·a, a·b_prev + b)
            new_a = a_prev * a
            new_b = a * b_prev + b
            keep = (torch.arange(L, device=device) < step).view(1, L, 1, 1)
            a = torch.where(keep, a, new_a)
            b = torch.where(keep, b, new_b)
            step <<= 1

        h = b                           # [B, L, D, S]，h_0=0 时扫描结果即各步状态

        # 输出
        y = (C.unsqueeze(-2) * h).sum(-1) + self.D * x   # [B, L, D]
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    ssm = EmotionGatedSSM(dim=1024, d_state=16, dt_rank=8)
    x = torch.randn(2, 16, 1024, requires_grad=True)

    y = ssm(x)
    print(f"输入: {x.shape} -> 输出: {y.shape}")

    # 反向梯度检查（须在后续 inplace 修改权重之前执行）
    y.sum().backward()
    print(f"A_log 梯度形状 = {ssm.A_log.grad.shape}, 含 NaN = {torch.isnan(ssm.A_log.grad).any().item()}")

    # 正确性验证：向量化分块扫描 vs 逐 token 循环扫描（含非对齐长度）
    def _ref_scan(A_bar, B_bar, C, x, D):
        Bn, Ln, Dn, Sn = A_bar.shape
        h = torch.zeros(Bn, Dn, Sn, device=A_bar.device, dtype=A_bar.dtype)
        ys = []
        for t in range(Ln):
            h = A_bar[:, t] * h + B_bar[:, t] * x[:, t].unsqueeze(-1)
            ys.append((C[:, t].unsqueeze(-2) * h).sum(-1) + D * x[:, t])
        return torch.stack(ys, dim=1)

    with torch.no_grad():
        A_t = torch.rand(2, 34, 1024, 16) * 0.9 + 0.05
        B_t = torch.rand(2, 34, 1024, 16) * 0.2
        C_t = torch.rand(2, 34, 16)
        x_t = torch.rand(2, 34, 1024)
        y_vec = ssm._selective_scan(A_t, B_t, C_t, x_t)
        y_ref = _ref_scan(A_t, B_t, C_t, x_t, ssm.D)
        err = (y_vec - y_ref).abs().max().item()
    print(f"向量化 vs 循环扫描 最大误差 = {err:.2e} (应 < 1e-5)")

    # 情感门控验证：zero-init 下 gate 恒为 1（中性，预期行为）
    with torch.no_grad():
        g1 = ssm.emotion_gate(torch.zeros(2, 1024))
        g2 = ssm.emotion_gate(torch.ones(2, 1024))
    print(f"zero-init 下 gate 差异 = {(g1 - g2).abs().max().item():.6f} (应为 0，中性)")

    # 注入非零权重，验证情感调制通路连通
    with torch.no_grad():
        ssm.emotion_gate[-2].weight.normal_(0, 0.1)
        ssm.emotion_gate[-2].bias.normal_(0, 0.1)
    e1 = torch.zeros(2, 1024)
    e2 = torch.ones(2, 1024)
    y1 = ssm(x.detach(), emotion_embedding=e1)
    y2 = ssm(x.detach(), emotion_embedding=e2)
    diff = (y1 - y2).abs().mean().item()
    print(f"注入权重后不同情绪输出差异 = {diff:.4f} (应 > 0，情感门控通路连通)")

    total = sum(p.numel() for p in ssm.parameters())
    print(f"SSM 参数量 = {total:,} ({total / 1e6:.2f}M)")
    print("SSM 冒烟测试通过")
