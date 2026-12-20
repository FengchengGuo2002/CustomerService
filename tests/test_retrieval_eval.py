"""检索评测集、指标计算与 CLI 测试。"""

from pathlib import Path

import pytest

from app.eval.retrieval import (
    ConceptEmbedding,
    DEFAULT_CASES_PATH,
    DEFAULT_KNOWLEDGE_DIR,
    RetrievalCase,
    evaluate_retrieval,
    load_retrieval_cases,
    main as retrieval_eval_main,
)
from app.rag.hybrid import HybridKnowledgeRetriever
from app.rag.models import KnowledgeChunk, KnowledgeHit
from app.rag.retriever import KnowledgeRetriever, load_knowledge_chunks


def test_retrieval_cases_cover_literal_paraphrase_and_out_of_domain() -> None:
    """检索评测集共 60 条：20 条字面、25 条同义、15 条知识库外。"""
    cases = load_retrieval_cases(DEFAULT_CASES_PATH)

    assert len(cases) == 60
    assert len({case.id for case in cases}) == len(cases)
    assert {case.category for case in cases} == {"literal", "paraphrase", "out_of_domain"}
    assert sum(case.category == "literal" for case in cases) == 20
    assert sum(case.category == "paraphrase" for case in cases) == 25
    assert sum(case.category == "out_of_domain" for case in cases) == 15


async def test_hybrid_does_not_lower_hit_at_k_baseline() -> None:
    """确定性 fake embedding 的混合检索 hit@3 不低于 BM25 基线。"""
    cases = load_retrieval_cases(DEFAULT_CASES_PATH)
    chunks = load_knowledge_chunks(DEFAULT_KNOWLEDGE_DIR)
    bm25 = KnowledgeRetriever(chunks)
    hybrid = HybridKnowledgeRetriever(
        chunks,
        embedding_client=ConceptEmbedding(),
    )

    bm25_report = await evaluate_retrieval(cases, bm25, label="BM25")
    hybrid_report = await evaluate_retrieval(cases, hybrid, label="Hybrid(fake)")

    assert hybrid_report.hit_at_k >= bm25_report.hit_at_k
    assert hybrid_report.out_of_domain_accuracy == 1.0


async def test_evaluate_retrieval_metrics_are_correct() -> None:
    """验证 hit@k、MRR、分类命中率与知识库外空结果统计。"""
    chunks = {
        "c1": KnowledgeChunk("c1", "doc.md", "标题", "甲", "内容"),
        "c2": KnowledgeChunk("c2", "doc.md", "标题", "乙", "内容"),
        "c3": KnowledgeChunk("c3", "doc.md", "标题", "丙", "内容"),
    }
    cases = [
        RetrievalCase(id="1", query="q1", expected_chunk_ids=["c2"], category="literal"),
        RetrievalCase(id="2", query="q2", expected_chunk_ids=["c3"], category="paraphrase"),
        RetrievalCase(id="3", query="q3", expected_chunk_ids=[], category="out_of_domain"),
    ]

    class StubRetriever:
        def search(self, query: str, *, top_k: int = 3) -> list[KnowledgeHit]:
            return {
                "q1": [KnowledgeHit(chunks["c1"], 1.0), KnowledgeHit(chunks["c2"], 0.5)],
                "q2": [KnowledgeHit(chunks["c1"], 1.0)],
                "q3": [],
            }[query][:top_k]

    report = await evaluate_retrieval(cases, StubRetriever(), label="stub")

    assert report.total == 3
    assert report.answerable == 2
    assert report.out_of_domain == 1
    assert report.hit_at_k == 0.5
    assert report.mrr == pytest.approx(0.25)
    assert report.out_of_domain_accuracy == 1.0
    assert report.literal_hit_at_k == 1.0
    assert report.paraphrase_hit_at_k == 0.0
    assert len(report.failures) == 1


def test_loader_rejects_duplicate_id_and_invalid_expectation(tmp_path: Path) -> None:
    """重复 id、可回答用例缺期望、知识库外用例写期望或空文件都会加载失败。"""
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text(
        '{"id": "a", "query": "问题", "expected_chunk_ids": [], "category": "literal"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="必须填写"):
        load_retrieval_cases(invalid)

    invalid.write_text(
        '{"id": "a", "query": "问题", "expected_chunk_ids": ["x"], "category": "out_of_domain"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="不能填写"):
        load_retrieval_cases(invalid)

    duplicate = tmp_path / "duplicate.jsonl"
    line = '{"id": "a", "query": "问题", "expected_chunk_ids": ["x"], "category": "literal"}\n'
    duplicate.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="id 重复"):
        load_retrieval_cases(duplicate)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="为空"):
        load_retrieval_cases(empty)


def test_cli_prints_bm25_and_hybrid_comparison(capsys: pytest.CaptureFixture[str]) -> None:
    """默认 CLI 使用 fake embedding，输出两条检索器结果并返回 0。"""
    assert retrieval_eval_main([]) == 0
    output = capsys.readouterr().out

    assert "BM25" in output
    assert "Hybrid(fake)" in output
    assert "hit@3=" in output
    assert "MRR=" in output
