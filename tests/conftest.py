"""测试夹具。

关键点：单元测试不加载真实 embedding 模型。
用关键词 → 固定向量的假 embedder，让「相关文本更相似」这件事变得确定，
从而能断言排序结果。真实模型只在人工验收时用。
"""

from __future__ import annotations

import numpy as np
import pytest


class KeywordEmbedder:
    """把预定义关键词映射到固定维度。命中越多越相似，且完全确定。"""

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
