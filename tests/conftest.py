from __future__ import annotations

import numpy as np
import pytest


class KeywordEmbedder:

    KEYWORDS = ["rerank", "bm25", "memory", "重试", "索引"]
    OTHER = "其他"

    @property
    def dim(self) -> int:
        return len(self.KEYWORDS) + 1

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = []
        for text in texts:
            low = text.lower()
            vec = np.zeros(self.dim, dtype=np.float32)
            hit = False
            for i, kw in enumerate(self.KEYWORDS):
                if kw in low:
                    vec[i] = 1.0
                    hit = True
            if not hit:
                vec[-1] = 1.0
            vec /= np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows).astype(np.float32)


@pytest.fixture
def embedder() -> KeywordEmbedder:
    return KeywordEmbedder()
