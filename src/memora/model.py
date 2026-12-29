"""Memora 全参数模型拼装（T2.4 三模块端到端）

将三层解耦架构拼装为完整语言模型，形成「真实对话生成推理链路」：

    input_ids → token embedding → [MoE → SSM] × N 层 → RAG 增强 → lm_head → logits

- 第一层 MoE 路由层（个性与知识路由）+ 第二层 SSM 记忆层（情商与记忆）按
  pre-norm + 残差堆叠 N 层，保证深层可训练（风格对齐 nanosarvam TransformerBlock）。
- 第三层 RAG 增强层置于顶层（解码前注入知识，符合企划书「检索结果与对话历史
  拼接后输入解码器」）。
- lm_head 通过 weight tying 复用 token embedding 权重，省 vocab*dim 参数量。

这是 P1-M1 的 T2.4 交付物：自研 Memora 模型 MVP（~274M 参数，n_layers=12）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # 作为包导入（from memora import MemoraModel）
    from .moe import MemoraMoE
    from .ssm import EmotionGatedSSM
    from .rag import RAGLayer, default_knowledge_base
except ImportError:  # 直接运行（python src/memora/model.py）
    from moe import MemoraMoE
    from ssm import EmotionGatedSSM
    from rag import RAGLayer, default_knowledge_base


class MemoraBlock(nn.Module):
    """单层：MoE 路由 + SSM 记忆（pre-norm + 残差）。"""

    def __init__(self, dim: int, d_state: int = 16, dt_rank: int = 8):
        super().__init__()
        self.norm_moe = nn.LayerNorm(dim)
        self.moe = MemoraMoE(dim)
        self.norm_ssm = nn.LayerNorm(dim)
        self.ssm = EmotionGatedSSM(dim, d_state=d_state, dt_rank=dt_rank)

    def forward(
        self,
        x: torch.Tensor,
        emotion_embedding: torch.Tensor | None = None,
        persona: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.moe(self.norm_moe(x), persona)
        x = x + self.ssm(self.norm_ssm(x), emotion_embedding)
        return x

    def forward_aux(
        self,
        x: torch.Tensor,
        emotion_embedding: torch.Tensor | None = None,
        persona: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练用前向：返回 (x_out, router_probs, selected)。

        router_probs / selected 作为返回值（而非实例缓存）暴露，确保在
        gradient checkpointing 下作为 checkpoint 函数输出保留梯度，供上层
        安全计算 load_balance_loss（RA-005 技术债）。
        """
        moe_out, router_probs, selected = self.moe._forward(self.norm_moe(x), persona)
        x = x + moe_out
        x = x + self.ssm(self.norm_ssm(x), emotion_embedding)
        return x, router_probs, selected


class MemoraModel(nn.Module):
    """Memora 三层解耦架构的完整模型。

    输入 token ids [B, L]，输出 logits [B, L, vocab_size]。
    支持前向（训练）与自回归生成（推理）。
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 1024,
        n_layers: int = 12,
        d_state: int = 16,
        dt_rank: int = 8,
        top_k: int = 3,
        pad_token_id: int | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.pad_token_id = pad_token_id
        # 输出 logits 缩放（预训练 NaN 根因修复）：weight tying 下 embed.weight(std=1)
        # 与 norm 后 x(std≈1) 沿 dim 点积，logits std≈√dim≈32，初始 CE 高达 ~874，
        # fp16 训练中 logits 易达上限(≈65504)溢出产生 NaN。除以 √dim 把 std 拉回 O(1)。
        self.logit_scale = dim ** -0.5

        self.embed = nn.Embedding(vocab_size, dim)
        # 显式 persona 条件注入（PD #REAL-095）：独立 persona encoder，把 persona 文本
        # 编码为条件向量 p [B, D]。复用 token embedding（无新增 embedding 参数），
        # 对 persona token 序列取均值后经 MLP 投影。尾层 zero-init 使初始 p≈0，
        # 从已有权重续训时不改变现有路由/门控行为（稳起步）。
        self.persona_encoder = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.persona_encoder[-1].weight)
        nn.init.zeros_(self.persona_encoder[-1].bias)
        self.blocks = nn.ModuleList(
            [MemoraBlock(dim, d_state=d_state, dt_rank=dt_rank) for _ in range(n_layers)]
        )
        self.norm_final = nn.LayerNorm(dim)
        self.rag = RAGLayer(dim, top_k=top_k, knowledge_base=default_knowledge_base(dim=dim))
        # lm_head 通过 weight tying 复用 embed.weight（无独立参数，见 forward）

    def encode_persona(self, persona_ids: torch.Tensor) -> torch.Tensor:
        """把 persona 文本 token ids 编码为独立条件向量 p [B, D]（PD #REAL-095）。

        persona_ids: [B, Lp]；复用 token embedding 后对序列取均值，再经 persona_encoder
        投影。pad_token_id 存在时屏蔽 padding token，避免右填充引入噪声。
        """
        if self.pad_token_id is not None:
            mask = (persona_ids != self.pad_token_id).to(self.embed.weight.dtype)  # [B, Lp]
        else:
            mask = torch.ones_like(persona_ids, dtype=self.embed.weight.dtype)
        mask_sum = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, 1] 防全 pad 除零
        emb = self.embed(persona_ids)                              # [B, Lp, D]
        pooled = (emb * mask.unsqueeze(-1)).sum(dim=1) / mask_sum  # [B, D]
        return self.persona_encoder(pooled)                        # [B, D]

    def forward(
        self,
        input_ids: torch.Tensor,
        emotion_embedding: torch.Tensor | None = None,
        rag_inject: torch.Tensor | None = None,
        persona_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids: [B, L] → logits: [B, L, vocab_size]。

        rag_inject: 可选，预计算的 RAG 注入向量 [B, D]（generate 中复用，跳过逐 token 检索）。
        persona_ids: 可选，persona 文本 token ids [B, Lp]（PD #REAL-095）；非 None 时编码
        出条件向量 p，逐 token 贯穿全程（MoE 路由 bias + SSM 门控 emotion_embedding=p）。
        """
        x = self.embed(input_ids)
        p = self.encode_persona(persona_ids) if persona_ids is not None else None
        if p is not None:
            x = x + p.unsqueeze(1)                 # 逐 token 注入 persona 条件（贯穿全程）
            emotion_embedding = p                  # SSM 门控显式使用 p（替代序列均值）
        for block in self.blocks:
            x = block(x, emotion_embedding, p)
        x = self.norm_final(x)
        x = self.rag(x, inject=rag_inject)
        return F.linear(x, self.embed.weight) * self.logit_scale  # weight tying

    def load_balance_loss(self) -> torch.Tensor:
        """汇总所有 block 的 MoE 负载均衡损失（防专家坍缩）。"""
        losses = [block.moe.load_balance_loss() for block in self.blocks]
        return torch.stack(losses).mean()

    def compute_rag_inject(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """基于 prompt 一次性计算 RAG 检索注入向量 [B, D]，供 generate 复用（Q-P1-018）。"""
        if len(self.rag.kb) == 0:
            return None
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm_final(x)
        return self.rag.retrieve_inject(x)

    def forward_train(
        self,
        input_ids: torch.Tensor,
        emotion_embedding: torch.Tensor | None = None,
        use_checkpoint: bool = False,
        use_rag: bool = True,
        persona_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """训练前向：返回 (logits, aux_loss)。

        - aux_loss 由各 block 前向返回的 router_probs/selected 计算（而非实例缓存），
          确保 gradient checkpointing 下 aux loss 对 gate 的梯度不被截断（RA-005 技术债）。
        - use_checkpoint：是否对每个 MemoraBlock 启用梯度检查点（逐 block 重计算）。
        - use_rag：预训练阶段建议 False（跳过 RAG 检索，RAG 层留待 SFT 阶段训练）。
        - persona_ids：可选，persona 文本 token ids [B, Lp]（PD #REAL-095），编码出 p
          后逐 token 注入并作为 SSM 门控 emotion_embedding。
        """
        x = self.embed(input_ids)
        p = self.encode_persona(persona_ids) if persona_ids is not None else None
        if p is not None:
            x = x + p.unsqueeze(1)                 # 逐 token 注入 persona 条件
            emotion_embedding = p                  # SSM 门控显式使用 p
        aux: list[torch.Tensor] = []
        for block in self.blocks:
            if use_checkpoint:
                x, router_probs, selected = torch.utils.checkpoint.checkpoint(
                    block.forward_aux, x, emotion_embedding, p, use_reentrant=False
                )
            else:
                x, router_probs, selected = block.forward_aux(x, emotion_embedding, p)
            aux.append(
                MemoraMoE.compute_load_balance_loss(
                    router_probs, selected, block.moe.n_experts, block.moe.n_active
                )
            )
        x = self.norm_final(x)
        if use_rag:
            x = self.rag(x)
        logits = F.linear(x, self.embed.weight) * self.logit_scale  # weight tying
        aux_loss = torch.stack(aux).mean()
        return logits, aux_loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        persona_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """自回归生成（贪心 / temperature 采样 / top-p nucleus 采样）。

        input_ids: [B, L]；返回完整序列 [B, L + 实际生成数]。
        SSM 为时序模型，每次基于完整历史做选择性扫描后取末位 logits。
        RAG 检索在循环外一次性完成（Q-P1-018）；eos 逐样本判断（Q-P1-019）。
        top_p: 非 None 且 <1 时启用 nucleus 采样（抗模板化循环，Q-P1-022）。
        persona_ids: 可选，persona 文本 token ids [B, Lp]（PD #REAL-095），注入生成全程。
        O1 双注入规范（PD #REAL-099）：训练时 input_ids 含 persona 前缀文本 + p 向量双重注入，
        推理时 input_ids 也必须带与训练相同的 persona 前缀文本（[角色设定] 你是「X」：{persona}），
        并同步传入 persona_ids，保证训练/推理输入分布一致。
        """
        self.eval()
        b = input_ids.shape[0]
        # 语境在生成中基本不变，检索注入向量循环外预计算一次，避免逐 token 重复 FAISS 检索
        rag_inject = self.compute_rag_inject(input_ids)

        finished = torch.zeros(b, dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            logits = self.forward(input_ids, rag_inject=rag_inject, persona_ids=persona_ids)[:, -1, :]  # [B, V]
            if temperature <= 0:
                next_tok = logits.argmax(dim=-1, keepdim=True)  # 贪心
            elif top_p is not None and top_p < 1.0:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
                cumsum = sorted_probs.cumsum(dim=-1)
                keep = cumsum - sorted_probs <= top_p
                keep[..., 0] = True  # 至少保留概率最大的 token
                filtered = sorted_probs * keep
                filtered = filtered / filtered.sum(dim=-1, keepdim=True)
                next_tok = torch.multinomial(filtered, num_samples=1)
                next_tok = sorted_idx.gather(dim=-1, index=next_tok)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            if eos_token_id is not None:
                # 逐样本停止：已生成 eos 的样本不再更新（Q-P1-019）
                next_tok = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_tok, eos_token_id),
                    next_tok,
                )
            input_ids = torch.cat([input_ids, next_tok], dim=-1)
            if eos_token_id is not None:
                finished = finished | (next_tok.squeeze(1) == eos_token_id)
                if finished.all():
                    break
        return input_ids


if __name__ == "__main__":
    # 单模块冒烟（python src/memora/model.py）——小 vocab + 少层快速验证
    torch.manual_seed(0)
    model = MemoraModel(vocab_size=128, dim=64, n_layers=2, d_state=16, dt_rank=8, top_k=3)
    ids = torch.randint(0, 128, (1, 8))
    logits = model(ids)
    loss = (logits**2).mean() + 0.01 * model.load_balance_loss()
    loss.backward()

    total = sum(p.numel() for p in model.parameters())
    gen = model.generate(ids, max_new_tokens=4, temperature=0)
    print(f"输出 logits 形状 : {tuple(logits.shape)}")
    print(f"生成序列形状     : {tuple(gen.shape)}（期望 [1, 12]）")
    print(f"参数总量         : {total:,}")
    print(f"load_balance_loss: {model.load_balance_loss().item():.4f}")
    print("MemoraModel 冒烟通过")
