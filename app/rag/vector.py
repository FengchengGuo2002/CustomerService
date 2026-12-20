"""向量索引：内存余弦相似度检索。"""

import math
from collections.abc import Sequence

from app.rag.models import KnowledgeChunk, KnowledgeHit


class VectorIndex:
    """保存切片向量，按余弦相似度返回 top-k。"""

    def __init__(
        self,
        chunks: Sequence[KnowledgeChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"切片与向量数量不匹配: {len(chunks)} != {len(embeddings)}"
            )
        self._chunks = list(chunks)
        self._dimension = 0
        if embeddings:
            self._dimension = len(embeddings[0])
            if self._dimension == 0:
                raise ValueError("向量维度不能为 0")
            if any(len(vector) != self._dimension for vector in embeddings):
                raise ValueError("向量维度不一致")
        self._vectors = [
            self._normalize(vector) for vector in embeddings
        ]

    @staticmethod
    def _normalize(vector: Sequence[float]) -> tuple[float, ...]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return tuple(0.0 for _ in vector)
        return tuple(value / norm for value in vector)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> list[KnowledgeHit]:
        if top_k <= 0 or not self._chunks:
            return []
        if len(query_vector) != self._dimension:
            raise ValueError(
                f"向量维度不匹配: 期望 {self._dimension}，实际 {len(query_vector)}"
            )
        normalized_query = self._normalize(query_vector)
        if not any(normalized_query):
            return []
        scored: list[tuple[float, KnowledgeChunk]] = []
        for chunk, vector in zip(self._chunks, self._vectors):
            score = sum(a * b for a, b in zip(normalized_query, vector))
            if score > min_score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            KnowledgeHit(chunk=chunk, score=score)
            for score, chunk in scored[:top_k]
        ]
