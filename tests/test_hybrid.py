from __future__ import annotations

import pytest

from study_agent.errors import EmptyRetrievalError
from study_agent.retrieval.chunking import Chunk
from study_agent.retrieval.hybrid import HybridRetriever
from study_agent.retrieval.store import VectorStore


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(id=cid, path=f"{cid}.md", heading="T", text=text, ordinal=0, line_start=1)


def _build(tmp_path, embedder, docs: list[tuple[str, str]], **kwargs) -> HybridRetriever:
    store = VectorStore(tmp_path / "idx")
    for cid, text in docs:
        chunk = _chunk(cid, text)
        store.upsert([chunk], embedder.encode([chunk.text]))
    return HybridRetriever(store, embedder, **kwargs)


def test_relevant_ranks_first(tmp_path, embedder) -> None:
    r = _build(tmp_path, embedder, [("a", "rerank 精排"), ("b", "bm25 关键词")])
    hits = r.search("rerank", top_k=2)
    assert hits[0].chunk.id == "a"


def test_top_k_limits_return_not_recall(tmp_path, embedder) -> None:
    r = _build(
        tmp_path,
        embedder,
        [("a", "rerank 精排"), ("b", "bm25 关键词"), ("c", "memory 记忆")],
        min_similarity=0.5,
        recall_k=10,
    )
    assert len(r.search("rerank bm25 memory", top_k=1)) == 1
    assert len(r.search("rerank bm25 memory", top_k=3)) == 3


def test_reject_when_best_score_below_threshold(tmp_path, embedder) -> None:
    r = _build(tmp_path, embedder, [("a", "rerank 精排")], min_similarity=0.9)
    with pytest.raises(EmptyRetrievalError, match="检索不到"):
        r.search("今天成都天气")


def test_empty_query_rejected(tmp_path, embedder) -> None:
    r = _build(tmp_path, embedder, [("a", "rerank")])
    with pytest.raises(EmptyRetrievalError):
        r.search("   ")


def test_empty_store_rejected(tmp_path, embedder) -> None:
    r = HybridRetriever(VectorStore(tmp_path / "idx"), embedder)
    with pytest.raises(EmptyRetrievalError):
        r.search("rerank")


def test_semantic_weight_validated(tmp_path, embedder) -> None:
    with pytest.raises(ValueError):
        HybridRetriever(VectorStore(tmp_path / "idx"), embedder, semantic_weight=1.5)


def test_bm25_scores_are_computed(tmp_path, embedder) -> None:
    r = _build(
        tmp_path,
        embedder,
        [("a", "rerank 精排"), ("b", "bm25 关键词"), ("c", "memory 记忆")],
        min_similarity=0.1,
        recall_k=10,
    )
    hits = r.search("bm25", top_k=3)
    hit = next(h for h in hits if h.chunk.id == "b")
    assert hit.bm25_score > 0
    assert hit.chunk.path == "b.md"
