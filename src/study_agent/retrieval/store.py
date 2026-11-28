from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..errors import IndexBuildError
from ..obs import get_logger
from .chunking import Chunk

logger = get_logger("store")

CHUNKS_FILE = "chunks.jsonl"
VECTORS_FILE = "vectors.npy"


class VectorStore:
    def __init__(self, index_dir: Path, *, load_existing: bool = True) -> None:
        self.dir = Path(index_dir)
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._pos: dict[str, int] = {}
        if load_existing:
            self.load()

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def paths(self) -> set[str]:
        return {c.path for c in self._chunks}

    @property
    def all_chunks(self) -> list[Chunk]:
        return self._chunks

    def chunks_of(self, path: str) -> list[Chunk]:
        return [c for c in self._chunks if c.path == path]

    def load(self) -> None:
        chunk_file = self.dir / CHUNKS_FILE
        vec_file = self.dir / VECTORS_FILE
        if not chunk_file.exists() or not vec_file.exists():
            return

        rows = [
            json.loads(line)
            for line in chunk_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vectors = np.load(vec_file)
        if len(rows) != vectors.shape[0]:
            raise IndexBuildError(
                f"索引损坏：{len(rows)} 个 chunk 但 {vectors.shape[0]} 个向量。"
                "请运行 study-agent index --force 重建。"
            )
        self._chunks = [Chunk(**row) for row in rows]
        self._vectors = np.asarray(vectors, dtype=np.float32)
        self._reindex()

    def _reindex(self) -> None:
        self._pos = {c.id: i for i, c in enumerate(self._chunks)}

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for chunk in self._chunks:
                fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        np.save(self.dir / VECTORS_FILE, self._vectors)

    def delete_path(self, path: str) -> int:
        keep = [i for i, c in enumerate(self._chunks) if c.path != path]
        if len(keep) == len(self._chunks):
            return 0

        removed = len(self._chunks) - len(keep)
        self._chunks = [self._chunks[i] for i in keep]
        self._vectors = self._vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        self._reindex()
        return removed

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        if len(chunks) != vectors.shape[0]:
            raise IndexBuildError(f"chunk 数 {len(chunks)} 与向量数 {vectors.shape[0]} 不一致")
        path = chunks[0].path
        if any(c.path != path for c in chunks):
            raise IndexBuildError("upsert 一次只能处理同一个文件")
        self.delete_path(path)
        self._chunks.extend(chunks)
        self._vectors = (
            vectors if self._vectors.size == 0 else np.vstack([self._vectors, vectors])
        )
        self._reindex()

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if not self._chunks or self._vectors.size == 0:
            return []
        scores = self._vectors @ query_vec.astype(np.float32)
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self._chunks[int(i)], float(scores[int(i)])) for i in idx]
