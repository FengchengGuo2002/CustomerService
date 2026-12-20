"""知识层测试：Markdown 切分、分词、BM25 检索与种子知识库命中。"""

from pathlib import Path

import pytest

from app.rag.chunking import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS, chunk_markdown
from app.rag.retriever import KnowledgeRetriever, tokenize

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"


def test_chunk_markdown_splits_by_heading_and_preserves_metadata() -> None:
    """按二级标题分节，保留来源、标题、小节与切片编号。"""
    text = "# 测试文档\n\n## 第一节\n\n内容甲。\n\n## 第二节\n\n内容乙。\n"
    chunks = chunk_markdown(text, "test.md")

    assert [chunk.section for chunk in chunks] == ["第一节", "第二节"]
    assert all(chunk.title == "测试文档" for chunk in chunks)
    assert all(chunk.source == "test.md" for chunk in chunks)
    assert chunks[0].chunk_id == "test#1"
    assert chunks[0].content == "内容甲。"


def test_chunk_markdown_limits_length_and_overlaps_long_paragraph() -> None:
    """超长段落按窗口切分，每片不超过上限，相邻窗口保留固定重叠。"""
    text = "# 长文\n\n## 长节\n\n" + "字" * 1700
    chunks = chunk_markdown(text, "long.md")

    assert all(len(chunk.content) <= CHUNK_MAX_CHARS for chunk in chunks)
    assert len(chunks) == 3
    assert chunks[0].content[-CHUNK_OVERLAP_CHARS:] == chunks[1].content[:CHUNK_OVERLAP_CHARS]


def test_tokenize_uses_chinese_bigrams_and_lowercase_english() -> None:
    """中文连续段输出二元组，英文/数字输出小写整词。"""
    tokens = tokenize("退货 订单A1001")

    assert "退货" in tokens
    assert "订单" in tokens
    assert "a1001" in tokens


def test_seed_knowledge_base_answers_return_policy_question() -> None:
    """种子知识库对退货运费问题应首条命中《退换货政策》。"""
    retriever = KnowledgeRetriever.from_directory(KNOWLEDGE_DIR)
    hits = retriever.search("退货运费谁承担")

    assert hits
    assert hits[0].chunk.source == "退换货政策.md"
    assert "运费" in hits[0].chunk.content
    assert hits[0].score > 0


def test_seed_knowledge_base_returns_empty_for_unrelated_question() -> None:
    """种子知识库没有相关内容时返回空列表，不硬凑结果。"""
    retriever = KnowledgeRetriever.from_directory(KNOWLEDGE_DIR)

    assert retriever.search("火星基地保修多久") == []


def test_missing_knowledge_directory_raises() -> None:
    """知识库目录不存在时抛出 FileNotFoundError，由工具层兜底。"""
    with pytest.raises(FileNotFoundError):
        KnowledgeRetriever.from_directory(KNOWLEDGE_DIR / "not-exist")
