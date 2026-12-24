"""检索评测集、指标计算与 CLI 测试。"""

from pathlib import Path

import pytest

from app.eval.retrieval import (
    ConceptEmbedding,
    DEFAULT_CASES_PATH,
    DEFAULT_KNOWLEDGE_DIR,
    RetrievalCase,
    RetrievalReport,
    evaluate_retrieval,
    evaluate_thresholds,
    load_retrieval_cases,
    main as retrieval_eval_main,
    parse_thresholds,
    regression_failures,
)
from app.rag.hybrid import HybridKnowledgeRetriever
from app.rag.models import KnowledgeChunk, KnowledgeHit
from app.rag.retriever import KnowledgeRetriever, load_knowledge_chunks


def test_retrieval_cases_cover_literal_paraphrase_and_out_of_domain() -> None:
    """检索评测集共 80 条：25 条字面、35 条同义、20 条知识库外。"""
    cases = load_retrieval_cases(DEFAULT_CASES_PATH)

    assert len(cases) == 80
    assert len({case.id for case in cases}) == len(cases)
    assert {case.category for case in cases} == {"literal", "paraphrase", "out_of_domain"}
    assert sum(case.category == "literal" for case in cases) == 25
    assert sum(case.category == "paraphrase" for case in cases) == 35
    assert sum(case.category == "out_of_domain" for case in cases) == 20


async def test_hybrid_does_not_lower_hit_at_k_baseline() -> None:
    """确定性 fake embedding 的混合检索核心指标不低于 BM25 基线。"""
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
    assert hybrid_report.all_expected_hit_at_k >= bm25_report.all_expected_hit_at_k
    assert hybrid_report.mrr >= bm25_report.mrr
    assert hybrid_report.paraphrase_hit_at_k >= bm25_report.paraphrase_hit_at_k
    assert hybrid_report.out_of_domain_accuracy >= bm25_report.out_of_domain_accuracy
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
    assert report.all_expected_hit_at_k == 0.5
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
    assert "all_expected_hit@3=" in output
    assert "MRR=" in output


async def test_all_expected_hit_requires_every_expected_chunk() -> None:
    """all_expected_hit@k 只在该用例全部期望切片都进入前 k 时计为命中。"""
    chunks = {
        "c1": KnowledgeChunk("c1", "doc.md", "标题", "甲", "内容"),
        "c2": KnowledgeChunk("c2", "doc.md", "标题", "乙", "内容"),
    }
    cases = [
        RetrievalCase(
            id="single",
            query="q1",
            expected_chunk_ids=["c1"],
            category="literal",
        ),
        RetrievalCase(
            id="partial",
            query="q2",
            expected_chunk_ids=["c1", "c2"],
            category="literal",
        ),
        RetrievalCase(
            id="all",
            query="q3",
            expected_chunk_ids=["c1", "c2"],
            category="literal",
        ),
    ]

    class StubRetriever:
        def search(self, query: str, *, top_k: int = 3) -> list[KnowledgeHit]:
            hits = {
                "q1": [KnowledgeHit(chunks["c1"], 1.0)],
                "q2": [KnowledgeHit(chunks["c1"], 1.0)],
                "q3": [
                    KnowledgeHit(chunks["c1"], 1.0),
                    KnowledgeHit(chunks["c2"], 0.5),
                ],
            }
            return hits[query][:top_k]

    report = await evaluate_retrieval(cases, StubRetriever(), label="stub")
    assert report.hit_at_k == 1.0
    assert report.all_expected_hit_at_k == pytest.approx(2 / 3)


def test_regression_failures_reports_each_degraded_metric() -> None:
    """检索门禁同时检查 hit、MRR、paraphrase_hit 与域外空结果。"""
    def report(**overrides: float) -> RetrievalReport:
        values = {
            "label": "lab",
            "top_k": 3,
            "total": 1,
            "answerable": 1,
            "out_of_domain": 0,
            "hit_at_k": 1.0,
            "all_expected_hit_at_k": 1.0,
            "mrr": 1.0,
            "out_of_domain_accuracy": 1.0,
            "literal_hit_at_k": 1.0,
            "paraphrase_hit_at_k": 1.0,
            "failures": (),
        }
        values.update(overrides)
        return RetrievalReport(**values)

    baseline = report()
    assert regression_failures(baseline, report()) == []
    degraded = report(
        hit_at_k=0.9,
        mrr=0.8,
        paraphrase_hit_at_k=0.7,
        out_of_domain_accuracy=0.6,
    )
    failures = regression_failures(baseline, degraded)
    assert len(failures) == 4
    assert any("hit@3" in failure for failure in failures)
    assert any("MRR" in failure for failure in failures)
    assert any("paraphrase_hit@3" in failure for failure in failures)
    assert any("out_of_domain_empty" in failure for failure in failures)


def test_parse_thresholds_sorts_deduplicates_and_rejects_invalid() -> None:
    """阈值参数要求是 -1 到 1 的有限数，去重后升序返回。"""
    assert parse_thresholds("0.60, 0.5,0.60") == (0.5, 0.6)
    for raw in ("", "0.5,", "abc", "nan", "1.5", "-1.1"):
        with pytest.raises(ValueError):
            parse_thresholds(raw)


async def test_threshold_sweep_reuses_embeddings_and_matches_individual_runs() -> None:
    """扫描多个阈值只嵌入一次，且每个阈值的结果与单独构造检索器一致。"""
    chunks = [
        KnowledgeChunk("c1", "doc.md", "退换货", "标题", "七天无理由退货条件 签收 定制 生鲜"),
        KnowledgeChunk("c2", "logistics.md", "物流", "标题", "物流 包裹 运单 查询"),
    ]
    cases = [
        RetrievalCase(id="a", query="七天无理由能退吗", expected_chunk_ids=["c1"], category="literal"),
        RetrievalCase(id="b", query="包裹到哪了怎么查", expected_chunk_ids=["c2"], category="paraphrase"),
        RetrievalCase(id="c", query="火星基地", expected_chunk_ids=[], category="out_of_domain"),
    ]

    class CountingEmbedding:
        def __init__(self) -> None:
            self.calls = 0
            self.inner = ConceptEmbedding()

        async def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            return await self.inner.embed(texts)

    counter = CountingEmbedding()
    thresholds = (0.0, 0.9)
    reports = await evaluate_thresholds(
        cases,
        chunks,
        counter,
        thresholds,
        top_k=2,
    )

    assert counter.calls == len(cases)
    assert [report.label for report in reports] == ["0", "0.9"]
    for threshold, report in zip(thresholds, reports, strict=True):
        individual = await evaluate_retrieval(
            cases,
            HybridKnowledgeRetriever(
                chunks,
                embedding_client=ConceptEmbedding(),
                min_vector_score=threshold,
            ),
            label=f"{threshold:g}",
            top_k=2,
        )
        assert report == individual


def test_cli_threshold_sweep_prints_table_and_short_circuits_gate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """阈值扫描模式输出对比表并通过退出码 0 返回，不执行默认门禁。"""
    assert retrieval_eval_main(["--thresholds", "0.0,0.9"]) == 0
    output = capsys.readouterr().out
    assert "向量阈值扫描" in output
    assert "阈值 | hit@3 | all_expected_hit@3 | MRR" in output
    assert "0 | " in output
    assert "0.9 | " in output


def test_cli_invalid_thresholds_return_2(capsys: pytest.CaptureFixture[str]) -> None:
    """无效阈值参数以退出码 2 报错，不进入检索。"""
    assert retrieval_eval_main(["--thresholds", "abc"]) == 2
    assert "阈值参数无效" in capsys.readouterr().err
