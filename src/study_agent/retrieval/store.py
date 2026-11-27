"""极简向量库：内存 + 磁盘，暴力检索。

为什么不用 ChromaDB：当前语料 691 chunks × 512 维 float32 ≈ 1.4MB，
一次全量矩阵乘不到 10ms。引入向量库换来的是额外的部署步骤、版本兼容问题
和一个看不见的黑盒。**规模没到就不上，这是判断，不是偷懒。**

什么时候该换：chunk 到 10 万级，或需要按元数据做复杂过滤。
届时换实现，接口不变（search 的签名就是边界）。

文件格式：
- `chunks.jsonl`  一行一个 chunk，人可读，方便排查
- `vectors.npy`   与 jsonl 顺序严格一致的归一化向量
两者行数不一致直接报错 —— 错位比缺数据更危险，会返回完全无关的内容。
"""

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
    #load_existing: 默认启动时从磁盘加载已有索引。设 False 用于"全新构建/清空重建"场景。
    def __init__(self, index_dir: Path, *, load_existing: bool = True) -> None:
        self.dir = Path(index_dir)
        self._chunks: list[Chunk] = []
        #用 (0, 0) 而不是 (0,) 或空 list，是为了保持"二维矩阵"的语义一致性
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        #_pos是性能的关键，有了 chunk_id -> 行号 的字典，按 id 定位是 O(1)
        self._pos: dict[str, int] = {}
        if load_existing:
            self.load()

    # 读 
    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def paths(self) -> set[str]:
        return {c.path for c in self._chunks}

    @property
    def all_chunks(self) -> list[Chunk]:
        """只读视图，给 BM25 这类需要全量语料的组件用。"""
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

    # 全量写入，覆盖旧数据
    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for chunk in self._chunks:
                fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        np.save(self.dir / VECTORS_FILE, self._vectors)

    #
    def delete_path(self, path: str) -> int:
        """删除某个文件的全部 chunk。返回删除数量。"""
        keep = [i for i, c in enumerate(self._chunks) if c.path != path]
        #如果没有删除就提前返回
        if len(keep) == len(self._chunks):
            return 0
        
        removed = len(self._chunks) - len(keep)
        self._chunks = [self._chunks[i] for i in keep]
        self._vectors = self._vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        #重建索引，保证 _pos 与 _chunks 同步
        self._reindex()
        return removed

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """整文件替换：先清掉该 path 的旧数据，再追加新块。

        不做逐 id 对齐。一个 md 改一个字也可能让后面所有 chunk 的序号平移，
        逐条 diff 的复杂度换不来收益 —— 691 个 chunk 全量重算也就零点几秒。
        """
        if not chunks:
            return
        if len(chunks) != vectors.shape[0]:
            raise IndexBuildError(f"chunk 数 {len(chunks)} 与向量数 {vectors.shape[0]} 不一致")
        path = chunks[0].path
        # 只要有一个 chunk 的 path 不同，就报错。避免误删其他文件的 chunk
        if any(c.path != path for c in chunks):
            raise IndexBuildError("upsert 一次只能处理同一个文件")
        self.delete_path(path)
        self._chunks.extend(chunks)
        self._vectors = (
            vectors if self._vectors.size == 0 else np.vstack([self._vectors, vectors])
        )
        self._reindex()

    # 查 
    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if not self._chunks or self._vectors.size == 0:
            return []
        scores = self._vectors @ query_vec.astype(np.float32)
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        # argpartition 只要 top-k 不排序全量，比 argsort 快
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self._chunks[int(i)], float(scores[int(i)])) for i in idx]
