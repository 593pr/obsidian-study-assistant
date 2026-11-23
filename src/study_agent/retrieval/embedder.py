"""Embedding 封装。

懒加载：模型 100MB，import 时就加载会让启动和单元测试都变慢。
测试里依赖注入一个假的 embedder 即可，不需要真实模型。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..obs import get_logger, timed

logger = get_logger("embedder")


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            with timed(logger, "embedder.load", model=self.model_name):
                self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        """返回 L2 归一化后的 float32 矩阵。

        归一化之后余弦相似度等于点积 —— 检索时少算一步，也避免每次都要除模长。
        """
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        with timed(logger, "embedder.encode", n=len(texts)):
            vecs = self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return np.asarray(vecs, dtype=np.float32)
