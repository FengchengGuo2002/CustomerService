"""多路检索结果融合：预留 reranker 接口，默认使用 RRF。"""

from collections.abc import Sequence
from typing import Protocol

from app.rag.models import KnowledgeChunk, KnowledgeHit

DEFAULT_RRF_K = 60


class Reranker(Protocol):
    """融合/重排契约：接收多路排序结果，返回融合后的命中。"""

    def rerank(
        self,
        query: str,
        rankings: Sequence[Sequence[KnowledgeChunk]],
        *,
        top_k: int,
    ) -> list[KnowledgeHit]:
        """返回按相关性排序的前 top_k 个命中。"""


class ReciprocalRankFusion:
    """倒数排名融合（Reciprocal Rank Fusion）。"""

    def __init__(self, k: int = DEFAULT_RRF_K) -> None:
        if k <= 0:
            raise ValueError("RRF k 必须大于 0")
        self._k = k

    def rerank(
        self,
        query: str,
        rankings: Sequence[Sequence[KnowledgeChunk]],
        *,
        top_k: int,
    ) -> list[KnowledgeHit]:
        del query  # RRF 只依赖各路排名，不需要查询文本
        if top_k <= 0:
            return []
        scores: dict[tuple[str, str], float] = {}
        chunks: dict[tuple[str, str], KnowledgeChunk] = {}
        for ranking in rankings:
            for rank, chunk in enumerate(ranking, start=1):
                # 不同来源可能产生相同的 chunk_id（例如同名文档），
                # 用 (来源, 切片标识) 作为唯一键，避免融合时互相覆盖。
                key = (chunk.source, chunk.chunk_id)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self._k + rank)
                chunks[key] = chunk
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            KnowledgeHit(chunk=chunks[key], score=score)
            for key, score in ordered[:top_k]
        ]
