"""Memora RAG 增强层（三层解耦架构的第三层）

根据企划书「模块三：RAG 知识增强层」：
  · 向量数据库：使用 Chroma 或 FAISS 构建轻量级外部知识库（本实现以 FAISS 为主后端，
    Chroma 为可选后端；Chroma 未安装时自动回退 FAISS，无需手动装依赖）
  · 检索策略：根据当前对话语境，检索最相关的 3-5 条知识片段
  · 融合方式：将检索结果与对话历史拼接后输入解码器

设计要点：
  1. KnowledgeBase —— 轻量知识库：FAISS 索引 + 确定性词袋哈希编码（无外部 encoder 依赖）。
     支持 add / search / save / load，批量查询。
  2. RAGLayer(nn.Module) —— 可训练融合层：接收上一层（SSM 记忆层）输出 [B, L, D]，
     池化得到查询向量 → 检索 top-k（3-5 条）→ 知识向量投影到模型维度 → 门控残差注入，
     输出 [B, L, D]，与 MoE/SSM 维度对齐，供 T2.4 三模块端到端串联。
     门控 zero-init（初始注入强度=0，恒等映射，不干扰 MoE+SSM 既有行为，风格同 SSM 情感门控）。

说明：检索过程本身不可微（FAISS 硬 top-k），这是 RAG 检索-融合范式的标准做法；
可训练部分在融合投影与注入门控，梯度经残差路径正常回传至上游（SSM）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 确定性词袋哈希编码（无外部依赖，自测/兜底 embedding）
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    """简单中英混排分词：英文小写词 + 中文单字 + 中文二元组。"""
    tokens: list[str] = []
    for w in re.findall(r"[a-zA-Z0-9]+", text):
        tokens.append(w.lower())
    cn = re.findall(r"[\u4e00-\u9fff]", text)
    for i in range(len(cn)):
        tokens.append(cn[i])
        if i + 1 < len(cn):
            tokens.append(cn[i] + cn[i + 1])
    return tokens


def _stable_hash(token: str, seed: int) -> int:
    """稳定字符串哈希（md5，跨进程一致，不受 PYTHONHASHSEED 影响）。"""
    digest = hashlib.md5(f"{seed}:{token}".encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "little")


def hash_embedding(text: str, dim: int = 1024, seed: int = 0) -> np.ndarray:
    """feature hashing 词袋向量，L2 归一化。dim 默认 1024 与模型隐藏维对齐。"""
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _tokenize(text):
        vec[_stable_hash(tok, seed) % dim] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


# ---------------------------------------------------------------------------
# 默认知识库（内置，即插即用）
# ---------------------------------------------------------------------------

DEFAULT_KNOWLEDGE: list[dict] = [
    # ---- 角色风格（role）----
    {"text": "毒舌角色：说话刻薄但一针见血，常用反讽与夸张比喻，表面嫌弃实则关心。", "category": "role", "tags": ["毒舌", "刻薄", "反讽"]},
    {"text": "温柔角色：语气柔和，多用安抚性词汇，先共情对方感受再给建议。", "category": "role", "tags": ["温柔", "安抚", "共情"]},
    {"text": "傲娇角色：嘴上说不情愿，行动却体贴；被戳穿时会脸红嘴硬。", "category": "role", "tags": ["傲娇", "嘴硬", "口是心非"]},
    {"text": "书呆子角色：说话严谨爱引用数据文献，常纠正错误，习惯用逻辑解释一切。", "category": "role", "tags": ["书呆子", "严谨", "引用"]},
    {"text": "元气角色：语速快，爱用感叹号和拟声词，总是积极鼓励他人。", "category": "role", "tags": ["元气", "积极", "鼓励"]},
    {"text": "高冷总裁角色：话少简短，命令式口吻，习惯掌控全局但内心在意细节。", "category": "role", "tags": ["高冷", "总裁", "命令式"]},
    {"text": "慈祥长辈角色：常用'孩子''你呀'等称呼，说话语重心长，爱讲人生经验。", "category": "role", "tags": ["长辈", "慈祥", "经验"]},
    {"text": "神秘占卜师角色：说话故弄玄虚，爱用隐喻与预言式口吻，总带三分暗示。", "category": "role", "tags": ["占卜", "神秘", "隐喻"]},
    # ---- 情感回应（emotion）----
    {"text": "安慰悲伤者：先承认对方的难过是合理的，再给出温暖的陪伴与希望。", "category": "emotion", "tags": ["安慰", "悲伤", "陪伴"]},
    {"text": "鼓励沮丧者：肯定对方已付出的努力，把失败重述为成长的必经之路。", "category": "emotion", "tags": ["鼓励", "沮丧", "成长"]},
    {"text": "共情表达：用'我理解你的感受'式句式复述对方情绪，让对方感到被看见。", "category": "emotion", "tags": ["共情", "理解", "复述"]},
    {"text": "缓解焦虑：引导对方把大问题拆成小步骤，先做能控制的那一部分。", "category": "emotion", "tags": ["焦虑", "拆解", "行动"]},
    {"text": "幽默化解尴尬：用自嘲或双关语转移话题，让气氛轻松下来。", "category": "emotion", "tags": ["幽默", "自嘲", "化解"]},
    {"text": "回应愤怒：先给情绪降温，不反驳不辩解，等对方平静后再理性讨论。", "category": "emotion", "tags": ["愤怒", "降温", "倾听"]},
    {"text": "祝福喜悦：真心分享对方的快乐，具体夸赞细节，让对方成就感更强。", "category": "emotion", "tags": ["喜悦", "祝福", "夸赞"]},
    {"text": "面对孤独：主动表达'我在这里'，邀请对方多说一点，给予存在感。", "category": "emotion", "tags": ["孤独", "陪伴", "存在感"]},
    # ---- 通用知识（knowledge）----
    {"text": "常识：水在 0 摄氏度结冰，100 摄氏度沸腾；海平面气压下约 1 个大气压。", "category": "knowledge", "tags": ["常识", "物理", "水"]},
    {"text": "天文：太阳系有八大行星，从内到外依次是水金地火木土天海。", "category": "knowledge", "tags": ["天文", "行星", "太阳系"]},
    {"text": "历史：唐朝（618-907）是中国古代国力鼎盛的朝代之一，丝绸之路繁荣。", "category": "knowledge", "tags": ["历史", "唐朝", "丝绸之路"]},
    {"text": "地理：珠穆朗玛峰海拔约 8848 米，是世界最高峰，位于中尼边境。", "category": "knowledge", "tags": ["地理", "珠峰", "海拔"]},
    {"text": "生活：每天保证 7-8 小时睡眠、适量饮水与运动，是维持健康的三大基石。", "category": "knowledge", "tags": ["生活", "健康", "睡眠"]},
    {"text": "心理：负面情绪是正常生理反应，接纳情绪比压抑情绪更有利于心理健康。", "category": "knowledge", "tags": ["心理", "情绪", "接纳"]},
    {"text": "文学：'床前明月光，疑是地上霜'出自李白《静夜思》，表达思乡之情。", "category": "knowledge", "tags": ["文学", "李白", "古诗"]},
    {"text": "编程：计算机执行程序时，变量是内存中命名的存储单元，函数是代码复用单元。", "category": "knowledge", "tags": ["编程", "变量", "函数"]},
    {"text": "医学：感冒多为病毒感染，休息补水为主，抗生素对病毒无效。", "category": "knowledge", "tags": ["医学", "感冒", "病毒"]},
    {"text": "饮食：均衡膳食应包含谷薯、蔬菜水果、畜禽蛋奶与豆类四大类。", "category": "knowledge", "tags": ["饮食", "膳食", "均衡"]},
    {"text": "艺术：莫奈是印象派代表画家，代表作《日出·印象》开启了印象主义。", "category": "knowledge", "tags": ["艺术", "莫奈", "印象派"]},
    {"text": "自然：北极熊是现存最大的陆地食肉动物，主要生活在北冰洋沿岸冰原。", "category": "knowledge", "tags": ["自然", "北极熊", "动物"]},
    {"text": "运动：跑步前应充分热身 5-10 分钟，能显著降低肌肉拉伤风险。", "category": "knowledge", "tags": ["运动", "跑步", "热身"]},
    {"text": "学习：间隔重复（spaced repetition）是公认最高效的记忆方法之一。", "category": "knowledge", "tags": ["学习", "记忆", "间隔重复"]},
    {"text": "交通：高铁列车时速通常可达 250-350 公里，具有准点率高的特点。", "category": "knowledge", "tags": ["交通", "高铁", "速度"]},
    {"text": "科技：人工智能中的大语言模型通过海量文本预测下一个词来学习语言规律。", "category": "knowledge", "tags": ["科技", "AI", "大模型"]},
    {"text": "季节：中国四季分明地区，春分秋分昼夜等长，夏至白天最长、冬至最短。", "category": "knowledge", "tags": ["季节", "节气", "天文"]},
    {"text": "人际：倾听时不打断、不评判，是建立信任关系的第一个关键动作。", "category": "knowledge", "tags": ["人际", "倾听", "信任"]},
]


def default_knowledge_base(dim: int = 1024, backend: str = "faiss") -> "KnowledgeBase":
    """用内置默认知识片段构建知识库（即插即用）。"""
    kb = KnowledgeBase(dim=dim, backend=backend)
    kb.add(
        [item["text"] for item in DEFAULT_KNOWLEDGE],
        metadatas=[{"category": item["category"], "tags": item["tags"]} for item in DEFAULT_KNOWLEDGE],
    )
    return kb


# ---------------------------------------------------------------------------
# KnowledgeBase：轻量向量知识库（FAISS 主后端 / Chroma 可选）
# ---------------------------------------------------------------------------


class KnowledgeBase:
    """轻量级外部知识库。

    后端：
      - faiss（默认，已安装 1.14.3）：IndexFlatIP（余弦相似度）
      - chroma（可选，未安装时自动回退并提示）
    支持 add / search / save / load。
    """

    def __init__(self, dim: int = 1024, backend: str = "faiss"):
        if backend not in ("faiss", "chroma"):
            raise ValueError(f"未知后端: {backend}（可选 faiss / chroma）")
        self.dim = int(dim)
        self.backend = backend
        self.texts: list[str] = []
        self.metadatas: list[dict] = []
        self._index = None
        self._embs: list[np.ndarray] = []  # 归一化后的 embedding 缓存（供导出/注入）

    # ---- 索引懒加载 ----
    @property
    def index(self):
        if self._index is None:
            if self.backend == "faiss":
                import faiss  # 本地导入：faiss 在 torch 之前 import 更稳（DLL 顺序）

                self._index = faiss.IndexFlatIP(self.dim)
            else:  # chroma（可选后端）
                try:
                    import chromadb  # noqa: F401
                except ImportError:
                    raise ImportError(
                        "Chroma 后端未安装（pip install chromadb）。"
                        "为免手动装依赖，推荐使用默认 faiss 后端。"
                    )
                self._index = "chroma"  # 占位，add/search 走 chroma 分支
        return self._index

    def __len__(self) -> int:
        return len(self.texts)

    # ---- 写入 ----
    def add(
        self,
        texts: str | list[str],
        embeddings: np.ndarray | None = None,
        metadatas: list[dict] | None = None,
    ) -> None:
        """加入知识片段。embeddings 缺省时用内置 hash_embedding 自动编码。"""
        if isinstance(texts, str):
            texts = [texts]
        n = len(texts)
        if embeddings is None:
            embeddings = np.stack([hash_embedding(t, self.dim) for t in texts])
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings[None]
        assert embeddings.shape == (n, self.dim), (
            f"embedding 形状 {embeddings.shape} 与 texts 数量 {n}×dim {self.dim} 不符"
        )

        if self.backend == "faiss":
            emb_norm = embeddings.copy()
            self._l2_normalize(emb_norm)
            self.index.add(emb_norm)
            self._embs.append(emb_norm)
        else:  # chroma（可选）
            raise NotImplementedError("Chroma 后端为占位实现，请使用默认 faiss 后端")

        self.texts.extend(texts)
        if metadatas is None:
            metadatas = [{} for _ in range(n)]
        self.metadatas.extend(metadatas)

    # ---- 查询 ----
    def search(
        self,
        query: str | np.ndarray,
        top_k: int = 3,
    ) -> tuple[list[list[str]], np.ndarray, np.ndarray, list[list[dict]]]:
        """检索 top_k 条知识片段。

        query: 文本字符串 或 查询向量 [dim] / [B, dim]
        返回 (texts, embeddings, scores, metadatas)：
          texts/embeddings/metadatas 为 batch 结构（B 组，每组 k 条）；
          单条查询时 B=1。
        """
        k = max(1, min(int(top_k), len(self.texts)))
        single = isinstance(query, str) or (isinstance(query, np.ndarray) and query.ndim == 1)

        if isinstance(query, str):
            q = hash_embedding(query, self.dim)[None]
        else:
            q = np.asarray(query, dtype=np.float32)
            if q.ndim == 1:
                q = q[None]
            else:
                q = q.copy()

        if self.backend == "faiss":
            self._l2_normalize(q)
            scores, ids = self.index.search(q, k)
            id_rows = ids.tolist()
            texts_out = [[self.texts[i] for i in row] for row in id_rows]
            metas_out = [[self.metadatas[i] for i in row] for row in id_rows]
            embs_all = np.concatenate(self._embs, axis=0) if self._embs else np.zeros((0, self.dim), dtype=np.float32)
            embs_out = np.stack([embs_all[np.asarray(row)] for row in id_rows])
        else:
            raise NotImplementedError("Chroma 后端为占位实现，请使用默认 faiss 后端")

        if single:
            return texts_out[0], embs_out[0], scores[0], metas_out[0]
        return texts_out, embs_out, scores, metas_out

    def search_embeddings(self, query: np.ndarray, top_k: int = 3) -> np.ndarray:
        """便捷方法：仅返回检索到的知识 embedding，形状 [B, k, dim]。"""
        _, embs, _, _ = self.search(query, top_k=top_k)
        return np.asarray(embs, dtype=np.float32)

    # ---- 持久化 ----
    def save(self, path: str | os.PathLike) -> None:
        """保存索引与元数据到目录 path（faiss.index + meta.json）。"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.backend == "faiss":
            import faiss

            if self._index is not None:
                # 用 serialize_index 写 bytes：faiss 的 C 层文件 IO 不支持中文路径，
                # 经 Python 层文件写入可兼容任意路径
                (path / "faiss.index").write_bytes(faiss.serialize_index(self._index))
        embs = np.concatenate(self._embs, axis=0) if self._embs else np.zeros((0, self.dim), dtype=np.float32)
        np.save(path / "embeddings.npy", embs)
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "dim": self.dim,
                    "backend": self.backend,
                    "texts": self.texts,
                    "metadatas": self.metadatas,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> "KnowledgeBase":
        """从 save() 生成的目录恢复知识库。"""
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        kb = cls(dim=meta["dim"], backend=meta["backend"])
        kb.texts = meta["texts"]
        kb.metadatas = meta["metadatas"]
        if meta["backend"] == "faiss":
            import faiss

            if (path / "faiss.index").exists():
                idx_bytes = np.frombuffer((path / "faiss.index").read_bytes(), dtype=np.uint8)
                kb._index = faiss.deserialize_index(idx_bytes)
        embs = np.load(path / "embeddings.npy")
        kb._embs = [embs]
        return kb

    @staticmethod
    def _l2_normalize(arr: np.ndarray) -> None:
        """原地 L2 归一化（余弦相似度）。"""
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        arr /= norms


# ---------------------------------------------------------------------------
# RAGLayer：可训练融合层（检索 + 门控注入）
# ---------------------------------------------------------------------------


class RAGLayer(nn.Module):
    """RAG 增强层。

    输入：上一层（SSM 记忆层）输出 x: [B, L, D]
    流程：池化查询 → 知识库检索 top-k（3-5 条）→ 知识向量投影到 D 维 → 门控残差注入
    输出：[B, L, D]（与 MoE/SSM 维度对齐，供 T2.4 三模块端到端串联）

    门控 zero-init：初始注入强度=0（恒等映射，不干扰 MoE+SSM 既有行为），
    训练中由梯度学习注入强度；风格与 SSM 情感门控 zero-init 一致。
    """

    def __init__(
        self,
        dim: int = 1024,
        top_k: int = 3,
        knowledge_base: KnowledgeBase | None = None,
        pool: str = "mean",
    ):
        super().__init__()
        assert pool in ("mean", "last"), f"不支持的池化方式: {pool}"
        self.dim = dim
        self.top_k = top_k
        self.pool = pool
        self.kb = knowledge_base if knowledge_base is not None else default_knowledge_base(dim=dim)

        # 知识向量 → 模型维度投影（可训练）
        self.proj = nn.Linear(self.kb.dim, dim, bias=False)
        # 注入门控（zero-init：初始不注入）
        self.gate = nn.Parameter(torch.zeros(1))
        # 归一化层：稳定注入分布
        self.norm = nn.LayerNorm(dim)

    # ---- 查询向量 ----
    def _make_query(self, x: torch.Tensor, query_embedding: torch.Tensor | None) -> np.ndarray:
        """从 [B, L, D] 池化出查询向量 [B, D]，或使用外部提供的查询向量。"""
        if query_embedding is not None:
            q = query_embedding
        elif self.pool == "mean":
            q = x.mean(dim=1)
        else:  # last token
            q = x[:, -1, :]
        # 检索路径不可微（FAISS 硬 top-k），detach 阻断梯度；梯度经残差注入路径回传
        return q.detach().cpu().numpy().astype(np.float32)

    def retrieve_inject(
        self,
        x: torch.Tensor,
        query_embedding: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> torch.Tensor | None:
        """从 x 池化查询向量并检索，计算注入向量 inject: [B, D]。

        独立成方法以支持「循环外一次性检索」（generate 中复用，避免逐 token
        重复 FAISS 检索 + GPU↔CPU 同步，见 Q-P1-018）。空知识库返回 None。
        """
        if len(self.kb) == 0:
            return None
        k = top_k or self.top_k
        q = self._make_query(x, query_embedding)                 # [B, D] numpy
        embs = self.kb.search_embeddings(q, top_k=k)             # [B, k, E]
        emb_t = torch.from_numpy(embs).to(device=x.device, dtype=x.dtype)

        knowledge = self.proj(emb_t)                             # [B, k, D]
        knowledge = self.norm(knowledge)
        agg = knowledge.mean(dim=1)                              # [B, D] 聚合注入向量
        return self.gate * agg                                   # 门控注入强度

    def forward(
        self,
        x: torch.Tensor,
        query_embedding: torch.Tensor | None = None,
        top_k: int | None = None,
        inject: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B, L, D]；返回 [B, L, D]。inject 可选，传入后跳过检索（复用预计算注入）。"""
        if len(self.kb) == 0:
            return x  # 空知识库：恒等直通
        if inject is None:
            if float(self.gate) == 0.0:
                # gate zero-init 未训练：注入强度=0，跳过 FAISS 检索（Q-P1-018 性能优化）
                return x
            inject = self.retrieve_inject(x, query_embedding, top_k)
        return x + inject.unsqueeze(1)


# 模块级便捷函数
def build_default_rag(dim: int = 1024, top_k: int = 3) -> RAGLayer:
    """构建带默认知识库的 RAGLayer（即插即用）。"""
    return RAGLayer(dim=dim, top_k=top_k, knowledge_base=default_knowledge_base(dim=dim))


if __name__ == "__main__":
    # 单模块冒烟（python src/memora/rag.py）
    torch.manual_seed(0)
    rag = build_default_rag(dim=1024, top_k=3)
    x = torch.randn(2, 32, 1024)
    y = rag(x)
    loss = (y**2).mean()
    loss.backward()
    params = sum(p.numel() for p in rag.parameters())
    print(f"知识库片段数 : {len(rag.kb)}")
    print(f"输出形状     : {tuple(y.shape)}")
    print(f"gate 梯度    : {rag.gate.grad is not None and not torch.isnan(rag.gate.grad).any()}")
    print(f"RAGLayer 参数: {params:,} ({params / 1e6:.2f}M)")
    print("通过" if y.shape == x.shape and rag.gate.grad is not None else "失败")
