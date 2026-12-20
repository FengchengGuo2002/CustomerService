"""混合知识检索：BM25 + 向量双路召回，RRF 融合，embedding 失败自动回退 BM25。"""

import asyncio
import logging
from pathlib import Path

from app.rag.embedding import EmbeddingClient, EmbeddingError
from app.rag.fusion import DEFAULT_RRF_K, Reranker, ReciprocalRankFusion
from app.rag.models import KnowledgeChunk, KnowledgeHit
from app.rag.retriever import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    KnowledgeRetriever,
    load_knowledge_chunks,
)
from app.rag.vector import VectorIndex

logger = logging.getLogger("app.rag")

DEFAULT_CANDIDATE_TOP_K = 10
DEFAULT_VECTOR_MIN_SCORE = 0.35


class HybridKnowledgeRetriever:
    """关键词与向量双路召回，合并后用 reranker（默认 RRF）排序。"""

    def __init__(
        self,
        chunks: list[KnowledgeChunk],
        *,
        embedding_client: EmbeddingClient | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        candidate_top_k: int = DEFAULT_CANDIDATE_TOP_K,
        min_vector_score: float = DEFAULT_VECTOR_MIN_SCORE,
        rrf_k: int = DEFAULT_RRF_K,
        reranker: Reranker | None = None,
    ) -> None:
        if candidate_top_k <= 0:
            raise ValueError("candidate_top_k 必须大于 0")
        self.chunks = list(chunks)
        self._bm25 = KnowledgeRetriever(self.chunks, k1=k1, b=b)
        self._embedding_client = embedding_client
        self._candidate_top_k = candidate_top_k
        self._min_vector_score = min_vector_score
        self._reranker = reranker or ReciprocalRankFusion(k=rrf_k)
        self._vector_index: VectorIndex | None = None
        self._index_lock = asyncio.Lock()

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        embedding_client: EmbeddingClient | None = None,
        candidate_top_k: int = DEFAULT_CANDIDATE_TOP_K,
        min_vector_score: float = DEFAULT_VECTOR_MIN_SCORE,
        rrf_k: int = DEFAULT_RRF_K,
        reranker: Reranker | None = None,
    ) -> "HybridKnowledgeRetriever":
        return cls(
            load_knowledge_chunks(directory),
            embedding_client=embedding_client,
            candidate_top_k=candidate_top_k,
            min_vector_score=min_vector_score,
            rrf_k=rrf_k,
            reranker=reranker,
        )

    @staticmethod
    def _chunk_text(chunk: KnowledgeChunk) -> str:
        return f"{chunk.title}\n{chunk.section}\n{chunk.content}"

    async def _query_vector(self, query: str) -> list[float]:
        client = self._embedding_client
        if client is None:
            raise EmbeddingError("未配置 embedding 客户端")
        if self._vector_index is None:
            async with self._index_lock:
                if self._vector_index is None:
                    # 首次检索把查询和全部切片放在一个批次里，只发一次网络请求。
                    texts = [query] + [self._chunk_text(chunk) for chunk in self.chunks]
                    vectors = await client.embed(texts)
                    if len(vectors) != len(texts):
                        raise EmbeddingError(
                            f"embedding 返回数量不匹配: 期望 {len(texts)}，实际 {len(vectors)}"
                        )
                    if any(not vector for vector in vectors):
                        raise EmbeddingError("embedding 返回了空向量")
                    self._vector_index = VectorIndex(self.chunks, vectors[1:])
                    return vectors[0]
        vectors = await client.embed([query])
        if len(vectors) != 1 or not vectors[0]:
            raise EmbeddingError("查询 embedding 返回异常")
        return vectors[0]

    async def search(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[KnowledgeHit]:
        if top_k <= 0 or not self.chunks or not query.strip():
            return []
        if self._embedding_client is None:
            return self._bm25.search(query, top_k=top_k, min_score=min_score)
        try:
            query_vector = await self._query_vector(query)
            if self._vector_index is None:
                raise EmbeddingError("向量索引未建立")
            vector_hits = self._vector_index.search(
                query_vector,
                top_k=self._candidate_top_k,
                min_score=self._min_vector_score,
            )
        except Exception as exc:  # embedding 任何失败都回退 BM25，并保留可观测事件
            logger.warning(
                "embedding_fallback",
                extra={"reason": type(exc).__name__},
            )
            return self._bm25.search(query, top_k=top_k, min_score=min_score)
        bm25_hits = self._bm25.search(
            query,
            top_k=self._candidate_top_k,
            min_score=0.0,
        )
        rankings = [
            [hit.chunk for hit in bm25_hits],
            [hit.chunk for hit in vector_hits],
        ]
        fused = self._reranker.rerank(query, rankings, top_k=top_k)
        return [hit for hit in fused if hit.score > min_score]
