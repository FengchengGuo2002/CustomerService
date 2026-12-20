"""混合检索组件测试：向量索引、RRF、embedding 客户端、降级与批量嵌入。"""

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.rag.embedding import EmbeddingError, OpenAICompatibleEmbedding
from app.rag.fusion import ReciprocalRankFusion
from app.rag.hybrid import HybridKnowledgeRetriever
from app.rag.models import KnowledgeChunk
from app.rag.vector import VectorIndex

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"


def make_chunk(
    chunk_id: str,
    content: str,
    *,
    title: str = "标题",
    section: str = "小节",
) -> KnowledgeChunk:
    return KnowledgeChunk(
        chunk_id=chunk_id,
        source="test.md",
        title=title,
        section=section,
        content=content,
    )


def test_vector_index_ranks_by_cosine_and_applies_threshold() -> None:
    """向量检索按余弦相似度降序，并过滤低于阈值的命中。"""
    chunks = [make_chunk("a", "甲"), make_chunk("b", "乙")]
    index = VectorIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])

    hits = index.search([0.9, 0.1], top_k=2)
    assert [hit.chunk.chunk_id for hit in hits] == ["a", "b"]
    assert hits[0].score > hits[1].score
    assert [hit.chunk.chunk_id for hit in index.search([0.9, 0.1], min_score=0.5)] == ["a"]
    with pytest.raises(ValueError, match="维度"):
        index.search([1.0])


def test_rrf_fusion_combines_both_rankings() -> None:
    """RRF 把两路排名融合，同时靠前的切片得分最高。"""
    chunks = [make_chunk("a", "甲"), make_chunk("b", "乙"), make_chunk("c", "丙")]
    hits = ReciprocalRankFusion(k=60).rerank(
        "查询",
        [[chunks[0], chunks[1]], [chunks[1], chunks[2]]],
        top_k=3,
    )

    assert [hit.chunk.chunk_id for hit in hits] == ["b", "a", "c"]
    assert hits[0].score > hits[1].score > hits[2].score


class MappingEmbedding:
    """按完整文本返回预定向量的测试客户端。"""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.mapping[text] for text in texts]


async def test_hybrid_uses_vector_recall_when_bm25_misses() -> None:
    """BM25 没有共同词时，向量召回仍能找到语义相关切片。"""
    return_chunk = make_chunk(
        "return",
        "非质量问题退货运费由买家承担。",
        title="退换货政策",
        section="退货运费承担",
    )
    invoice_chunk = make_chunk(
        "invoice",
        "支持电子普通发票。",
        title="发票与售后",
        section="发票类型",
    )
    query = "寄回的快递谁付款"
    mapping = {
        query: [1.0, 0.0],
        "退换货政策\n退货运费承担\n非质量问题退货运费由买家承担。": [1.0, 0.0],
        "发票与售后\n发票类型\n支持电子普通发票。": [0.0, 1.0],
    }
    retriever = HybridKnowledgeRetriever(
        [return_chunk, invoice_chunk],
        embedding_client=MappingEmbedding(mapping),
    )

    hits = await retriever.search(query)

    assert [hit.chunk.chunk_id for hit in hits] == ["return"]


async def test_hybrid_falls_back_to_bm25_when_embedding_fails(caplog: pytest.LogCaptureFixture) -> None:
    """embedding 异常时自动回退 BM25，并记录不含查询原文的日志事件。"""

    class FailingEmbedding:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("服务不可用")

    retriever = HybridKnowledgeRetriever.from_directory(
        KNOWLEDGE_DIR,
        embedding_client=FailingEmbedding(),
    )
    with caplog.at_level(logging.WARNING, logger="app.rag"):
        hits = await retriever.search("退货运费谁承担")

    assert hits
    assert hits[0].chunk.source == "退换货政策.md"
    assert "embedding_fallback" in caplog.text
    assert "退货运费谁承担" not in caplog.text
    assert any(record.__dict__.get("reason") == "EmbeddingError" for record in caplog.records)


async def test_hybrid_without_embedding_client_uses_bm25_only() -> None:
    """未配置 embedding 时行为与 BM25 一致，不尝试外部调用。"""
    retriever = HybridKnowledgeRetriever.from_directory(KNOWLEDGE_DIR)

    hits = await retriever.search("退货运费谁承担")
    assert hits and hits[0].chunk.source == "退换货政策.md"
    assert await retriever.search("火星基地保修多久") == []
    assert await retriever.search("   ") == []


async def test_hybrid_batches_query_and_chunks_on_first_call() -> None:
    """首次检索把查询和切片合并成一次 embedding 请求，后续只嵌入查询。"""

    class RecordingEmbedding:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        async def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(list(texts))
            return [[1.0, 0.0] for _ in texts]

    chunk = make_chunk("a", "甲", title="标题", section="小节")
    client = RecordingEmbedding()
    retriever = HybridKnowledgeRetriever([chunk], embedding_client=client)

    await retriever.search("第一次")
    await retriever.search("第二次")

    assert len(client.calls) == 2
    assert client.calls[0][0] == "第一次"
    assert len(client.calls[0]) == 2
    assert client.calls[1] == ["第二次"]


async def test_openai_compatible_embedding_reorders_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAI 兼容客户端按 index 排序返回向量。"""

    class FakeEmbeddings:
        async def create(self, *, model: str, input: list[str]) -> SimpleNamespace:
            assert model == "test-model"
            assert input == ["甲", "乙"]
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.0, 1.0]),
                    SimpleNamespace(index=0, embedding=[1.0, 0.0]),
                ]
            )

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.embeddings = FakeEmbeddings()

    monkeypatch.setattr(
        "app.rag.embedding.AsyncOpenAI",
        lambda **kwargs: FakeClient(**kwargs),
    )
    client = OpenAICompatibleEmbedding(model="test-model", api_key="test-key")

    assert await client.embed(["甲", "乙"]) == [[1.0, 0.0], [0.0, 1.0]]


async def test_openai_compatible_embedding_wraps_errors_and_requires_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺少 Key 直接报错，接口异常转为 EmbeddingError 供上层降级。"""

    class FailingEmbeddings:
        async def create(self, *, model: str, input: list[str]) -> SimpleNamespace:
            raise RuntimeError("网络断开")

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.embeddings = FailingEmbeddings()

    monkeypatch.setattr(
        "app.rag.embedding.AsyncOpenAI",
        lambda **kwargs: FakeClient(**kwargs),
    )
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        OpenAICompatibleEmbedding(model="test-model", api_key="")

    client = OpenAICompatibleEmbedding(model="test-model", api_key="test-key")
    with pytest.raises(EmbeddingError, match="embedding 请求失败"):
        await client.embed(["甲"])
