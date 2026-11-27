"""混合检索：语义 + BM25，分数融合。

为什么融合用分数而不是 RRF：
RRF 只看名次不看分差。语料里同一个概念出现在多个 chunk 时，两路各投不同副本，
票被分散，正确答案反而被挤出前 k。RAG-learning 里实测 k=5 从 11/11 掉到 10/11。

为什么判空阈值只看语义原始分：
BM25 分数没有绝对意义（取决于查询词在语料里的稀有度），min-max 归一化之后
最高分恒为 1.0，拿它做阈值等于没有阈值。余弦相似度是绝对量，跨查询可比，
所以「有没有依据」由它判断，融合分只负责**排序**。

这两件事分开，是这套检索能讲清楚的前提。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import EmptyRetrievalError
from ..obs import get_logger, timed
from .chunking import Chunk
from .embedder import Embedder
from .store import VectorStore

logger = get_logger("retrieval")

# 中文标点不该进入 BM25 词表：它们高频但零信息，会拉低所有文档的相关性
_PUNCT = set("，。！？；：、（）《》【】…—～·“”‘’,.!?;:()[]{}<>/\\|@#$%^&*~`+=_- \n\t")


@dataclass(slots=True)
class Retrieved:
    chunk: Chunk
    score: float
    vec_score: float
    bm25_score: float

    @property
    #  Obsidian 可跳转引用
    def ref(self) -> str:
        return self.chunk.ref


def _tokenize(text: str) -> list[str]:
    import jieba
    #text.lower() 先把英文统一成小写
    return [w for w in jieba.lcut(text.lower()) if w and w not in _PUNCT]


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    if hi - lo < 1e-9:
        # 全部同分：归一化没有信息量，一律给 1.0 让另一路决定排序
        return {k: 1.0 for k in scores}
    # 归一化到 [0, 1]，方便两路分数融合
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        min_similarity: float = 0.55,
        # 语义分数权重，0.0=纯 BM25，1.0=纯语义
        semantic_weight: float = 0.6,
        recall_k: int = 20,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.semantic_weight = semantic_weight
        self.recall_k = recall_k
        self._bm25 = None
        self._bm25_size = -1

    @property
    def semantic_weight(self) -> float:
        return self._semantic_weight

    #semantic_weight 被写成了一个「属性」+「setter」，是为了在赋值时立刻检查范围，非法值马上报错，而不是等算出一个奇怪的总分
    @semantic_weight.setter
    def semantic_weight(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("semantic_weight 必须在 [0, 1] 之间")
        self._semantic_weight = value

    def _ensure_bm25(self) -> None:
        """BM25 索引按需构建。存储大小变了就重建 —— 比追踪每次增删简单且不会漏。"""
        #判断的依据是段落的数量，而不是内容，如果一增一减那么BM25就是旧的
        if self._bm25 is not None and self._bm25_size == self.store.size:
            return
        from rank_bm25 import BM25Okapi

        with timed(logger, "bm25.build", n=self.store.size):
            corpus = [_tokenize(c.text) for c in self.store.all_chunks]
            self._bm25 = BM25Okapi(corpus) if corpus else None
        self._bm25_size = self.store.size

    def search(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        """返回融合排序后的结果。无依据时抛 EmptyRetrievalError。

        `top_k` 只控制**返回条数**，召回深度固定为 recall_k。
        两者混用会导致「要 3 条」变成「只召回 3 个再挑 3 个」，融合失去意义。
        """
        query = query.strip()
        if not query:
            raise EmptyRetrievalError(query="(空查询)")
        if self.store.size == 0:
            raise EmptyRetrievalError(query)

        # 召回深度固定为 recall_k，top_k 只控制返回条数
        k = self.recall_k

        # 语义路 
        qvec = self.embedder.encode([query])[0]
        vec_hits = self.store.search(qvec, k)
        if not vec_hits:
            raise EmptyRetrievalError(query)
        vec_scores = {c.id: s for c, s in vec_hits}

        best_vec = max(vec_scores.values())
        if best_vec < self.min_similarity:
            # 语义最高分都不过线，说明笔记里没有依据。
            # 这里直接返回空，而不是把弱相关内容丢给 LLM 让它自由发挥。
            raise EmptyRetrievalError(query, best_score=best_vec)

        # 关键词路，BM25粗选
        self._ensure_bm25()
        bm25_scores: dict[str, float] = {}
        if self._bm25 is not None:
            tokens = _tokenize(query)
            if tokens:
                raw = self._bm25.get_scores(tokens)
                #argsort全量排序
                order = np.argsort(-raw)[:k]
                bm25_scores = {
                    self.store.all_chunks[int(i)].id: float(raw[int(i)])
                    for i in order
                    # 只保留分数大于 0 的 chunk，避免无关内容干扰融合排序
                    if raw[int(i)] > 0
                }

        # 融合
        # cand_ids先把两路的候选 ID 合并，保证不漏掉任何一个（取并集）
        cand_ids = set(vec_scores) | set(bm25_scores)
        by_id = {c.id: c for c, _ in vec_hits}
        for cid in bm25_scores:
            if cid not in by_id:
                for chunk in self.store.all_chunks:
                    if chunk.id == cid:
                        by_id[cid] = chunk
                        break

        norm_vec = _minmax({cid: vec_scores.get(cid, 0.0) for cid in cand_ids})
        norm_bm25 = _minmax({cid: bm25_scores.get(cid, 0.0) for cid in cand_ids})
        w = self._semantic_weight

        merged = [
            Retrieved(
                chunk=by_id[cid],
                score=w * norm_vec[cid] + (1 - w) * norm_bm25[cid],
                vec_score=vec_scores.get(cid, 0.0),
                bm25_score=bm25_scores.get(cid, 0.0),
            )
            for cid in cand_ids
            if cid in by_id
        ]
        merged.sort(key=lambda r: r.score, reverse=True)
        limit = top_k or self.recall_k
        merged = merged[:limit]
        logger.info(
            "retrieval.search",
            extra={"fields": {
                "q": query[:40], "cands": len(merged),
                # 语义分数最高的那个 chunk 的原始分数，没归一化
                "best_vec": round(best_vec, 4),
                # 融合分最高的那个 chunk 的融合分数，归一化到 [0, 1]
                "best_fused": round(merged[0].score, 4) if merged else 0.0,
            }},
        )
        return merged
    
    # 把配置文件里的阈值和召回深度传给检索器。
    @staticmethod
    def build(settings, store: VectorStore, embedder: Embedder) -> HybridRetriever:
        return HybridRetriever(
            store=store,
            embedder=embedder,
            min_similarity=settings.min_similarity,
            recall_k=settings.top_k_recall,
        )
