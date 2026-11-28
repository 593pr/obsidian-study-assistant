from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import EmptyRetrievalError
from ..obs import get_logger, timed
from .chunking import Chunk
from .embedder import Embedder
from .store import VectorStore

logger = get_logger("retrieval")

_PUNCT = set("，。！？；：、（）《》【】…—～·“”‘’,.!?;:()[]{}<>/\\|@#$%^&*~`+=_- \n\t")


@dataclass(slots=True)
class Retrieved:
    chunk: Chunk
    score: float
    vec_score: float
    bm25_score: float

    @property
    def ref(self) -> str:
        return self.chunk.ref


def _tokenize(text: str) -> list[str]:
    import jieba
    return [w for w in jieba.lcut(text.lower()) if w and w not in _PUNCT]


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        min_similarity: float = 0.55,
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

    @semantic_weight.setter
    def semantic_weight(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("semantic_weight 必须在 [0, 1] 之间")
        self._semantic_weight = value

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None and self._bm25_size == self.store.size:
            return
        from rank_bm25 import BM25Okapi

        with timed(logger, "bm25.build", n=self.store.size):
            corpus = [_tokenize(c.text) for c in self.store.all_chunks]
            self._bm25 = BM25Okapi(corpus) if corpus else None
        self._bm25_size = self.store.size

    def search(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        query = query.strip()
        if not query:
            raise EmptyRetrievalError(query="(空查询)")
        if self.store.size == 0:
            raise EmptyRetrievalError(query)

        k = self.recall_k

        qvec = self.embedder.encode([query])[0]
        vec_hits = self.store.search(qvec, k)
        if not vec_hits:
            raise EmptyRetrievalError(query)
        vec_scores = {c.id: s for c, s in vec_hits}

        best_vec = max(vec_scores.values())
        if best_vec < self.min_similarity:
            raise EmptyRetrievalError(query, best_score=best_vec)

        self._ensure_bm25()
        bm25_scores: dict[str, float] = {}
        if self._bm25 is not None:
            tokens = _tokenize(query)
            if tokens:
                raw = self._bm25.get_scores(tokens)
                order = np.argsort(-raw)[:k]
                bm25_scores = {
                    self.store.all_chunks[int(i)].id: float(raw[int(i)])
                    for i in order
                    if raw[int(i)] > 0
                }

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
                "best_vec": round(best_vec, 4),
                "best_fused": round(merged[0].score, 4) if merged else 0.0,
            }},
        )
        return merged

    @staticmethod
    def build(settings, store: VectorStore, embedder: Embedder) -> HybridRetriever:
        return HybridRetriever(
            store=store,
            embedder=embedder,
            min_similarity=settings.min_similarity,
            recall_k=settings.top_k_recall,
        )
