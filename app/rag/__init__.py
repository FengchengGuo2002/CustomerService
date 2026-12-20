"""知识层：Markdown 知识切分、BM25 与向量混合检索。"""

from app.rag.chunking import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS, chunk_markdown
from app.rag.embedding import EmbeddingClient, EmbeddingError, OpenAICompatibleEmbedding
from app.rag.fusion import DEFAULT_RRF_K, ReciprocalRankFusion, Reranker
from app.rag.hybrid import (
    DEFAULT_CANDIDATE_TOP_K,
    DEFAULT_VECTOR_MIN_SCORE,
    HybridKnowledgeRetriever,
)
from app.rag.models import KnowledgeChunk, KnowledgeHit
from app.rag.retriever import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    KnowledgeRetriever,
    load_knowledge_chunks,
    tokenize,
)
from app.rag.vector import VectorIndex

__all__ = [
    "CHUNK_MAX_CHARS",
    "CHUNK_OVERLAP_CHARS",
    "DEFAULT_CANDIDATE_TOP_K",
    "DEFAULT_MIN_SCORE",
    "DEFAULT_RRF_K",
    "DEFAULT_TOP_K",
    "DEFAULT_VECTOR_MIN_SCORE",
    "EmbeddingClient",
    "EmbeddingError",
    "HybridKnowledgeRetriever",
    "KnowledgeChunk",
    "KnowledgeHit",
    "KnowledgeRetriever",
    "OpenAICompatibleEmbedding",
    "ReciprocalRankFusion",
    "Reranker",
    "VectorIndex",
    "chunk_markdown",
    "load_knowledge_chunks",
    "tokenize",
]
