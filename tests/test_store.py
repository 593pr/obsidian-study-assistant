"""向量库测试。

重点覆盖「错位」：chunks.jsonl 和 vectors.npy 行数不一致时必须报错，
因为错位不会抛异常，只会让检索返回完全无关的内容 —— 这种错误最难发现。
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from study_agent.errors import IndexBuildError
from study_agent.retrieval.chunking import Chunk
from study_agent.retrieval.store import CHUNKS_FILE, VECTORS_FILE, VectorStore


def _chunk(cid: str, path: str, text: str, ordinal: int = 0) -> Chunk:
    return Chunk(id=cid, path=path, heading="T", text=text, ordinal=ordinal, line_start=1)


def test_upsert_then_search(tmp_path, embedder) -> None:
    store = VectorStore(tmp_path)
    chunks = [_chunk("a", "x.md", "rerank 精排", 0), _chunk("b", "x.md", "bm25 关键词", 1)]
    store.upsert(chunks, embedder.encode([c.text for c in chunks]))

    assert store.size == 2
    hits = store.search(embedder.encode(["rerank"])[0], top_k=2)
    assert hits[0][0].id == "a"


def test_upsert_replaces_whole_file(tmp_path, embedder) -> None:
    store = VectorStore(tmp_path)
    old = [_chunk("a", "x.md", "rerank 旧", 0), _chunk("b", "x.md", "bm25 旧", 1)]
    store.upsert(old, embedder.encode([c.text for c in old]))

    new = [_chunk("c", "x.md", "memory 新", 0)]
    store.upsert(new, embedder.encode([c.text for c in new]))

    assert store.size == 1
    assert {c.id for c in store.chunks_of("x.md")} == {"c"}


def test_delete_path(tmp_path, embedder) -> None:
    store = VectorStore(tmp_path)
    for cid, path, text in [("a", "x.md", "rerank"), ("b", "y.md", "bm25")]:
        chunk = _chunk(cid, path, text)
        store.upsert([chunk], embedder.encode([chunk.text]))

    assert store.delete_path("x.md") == 1
    assert store.paths == {"y.md"}
    # 再删一次应该返回 0，不报错
    assert store.delete_path("x.md") == 0


def test_persistence_roundtrip(tmp_path, embedder) -> None:
    store = VectorStore(tmp_path)
    chunks = [_chunk("a", "x.md", "rerank", 0)]
    store.upsert(chunks, embedder.encode([c.text for c in chunks]))
    store.save()

    reloaded = VectorStore(tmp_path)
    assert reloaded.size == 1
    assert reloaded.all_chunks[0].text == "rerank"


def test_row_count_mismatch_raises(tmp_path, embedder) -> None:
    store = VectorStore(tmp_path)
    chunks = [_chunk("a", "x.md", "rerank", 0)]
    store.upsert(chunks, embedder.encode([c.text for c in chunks]))
    store.save()

    # 手工制造错位：删掉一行 chunk 但保留两个向量
    vecs = np.load(tmp_path / VECTORS_FILE)
    np.save(tmp_path / VECTORS_FILE, np.vstack([vecs, vecs]))

    with pytest.raises(IndexBuildError, match="索引损坏"):
        VectorStore(tmp_path)


def test_empty_store_search_returns_empty(tmp_path) -> None:
    store = VectorStore(tmp_path)
    assert store.search(np.zeros(4, dtype=np.float32), top_k=5) == []


def test_jsonl_is_human_readable(tmp_path, embedder) -> None:
    store = VectorStore(tmp_path)
    chunks = [_chunk("a", "x.md", "rerank 精排", 0)]
    store.upsert(chunks, embedder.encode([c.text for c in chunks]))
    store.save()

    line = (tmp_path / CHUNKS_FILE).read_text(encoding="utf-8").strip()
    data = json.loads(line)
    assert data["id"] == "a"
    assert data["path"] == "x.md"
