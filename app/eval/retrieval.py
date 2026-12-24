"""检索评测：比较 BM25 基线、混合检索与可选的 live embedding。

运行：
    python -m app.eval.retrieval               # fake embedding，不访问网络
    python -m app.eval.retrieval --live        # 使用 .env 中的 embedding API
    python -m app.eval.retrieval --live --thresholds 0.45,0.50,0.55  # 阈值扫描
"""

import argparse
import asyncio
import inspect
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config.settings import get_settings
from app.rag.embedding import EmbeddingClient, OpenAICompatibleEmbedding
from app.rag.hybrid import HybridKnowledgeRetriever
from app.rag.models import KnowledgeChunk
from app.rag.retriever import (
    DEFAULT_TOP_K,
    KnowledgeRetriever,
    load_knowledge_chunks,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES_PATH = PROJECT_ROOT / "evals" / "retrieval_cases.jsonl"
DEFAULT_KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"


class RetrievalCase(BaseModel):
    """一条检索评测用例。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    category: Literal["literal", "paraphrase", "out_of_domain"]


def load_retrieval_cases(path: str | Path) -> list[RetrievalCase]:
    """从 JSONL 读取检索评测集，并检查空文件、重复 id 与期望字段。"""
    cases: list[RetrievalCase] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                case = RetrievalCase.model_validate(json.loads(raw))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"第 {line_number} 行检索用例无效: {exc}") from exc
            if case.id in seen:
                raise ValueError(f"第 {line_number} 行 id 重复: {case.id}")
            if case.category == "out_of_domain" and case.expected_chunk_ids:
                raise ValueError(f"第 {line_number} 行: 知识库外用例不能填写 expected_chunk_ids")
            if case.category != "out_of_domain" and not case.expected_chunk_ids:
                raise ValueError(f"第 {line_number} 行: 可回答用例必须填写 expected_chunk_ids")
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise ValueError("检索评测集为空")
    return cases


def parse_thresholds(raw: str) -> tuple[float, ...]:
    """解析并校验逗号分隔的向量最低分阈值，去重后升序返回。"""
    values: set[float] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError("阈值列表中存在空值")
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"无效阈值: {token}") from exc
        if not math.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError(f"阈值必须在 -1 到 1 之间: {token}")
        values.add(value)
    if not values:
        raise ValueError("至少需要一个阈值")
    return tuple(sorted(values))


@dataclass(frozen=True)
class RetrievalReport:
    """一次检索评测的汇总结果。"""

    label: str
    top_k: int
    total: int
    answerable: int
    out_of_domain: int
    hit_at_k: float
    all_expected_hit_at_k: float
    mrr: float
    out_of_domain_accuracy: float
    literal_hit_at_k: float
    paraphrase_hit_at_k: float
    failures: tuple[str, ...]


async def evaluate_retrieval(
    cases: Sequence[RetrievalCase],
    retriever: Any,
    *,
    label: str,
    top_k: int = DEFAULT_TOP_K,
) -> RetrievalReport:
    """逐条检索并计算 hit@k、MRR 与知识库外空结果正确率。"""
    answerable = [case for case in cases if case.category != "out_of_domain"]
    out_of_domain = [case for case in cases if case.category == "out_of_domain"]
    category_totals: dict[str, int] = {"literal": 0, "paraphrase": 0}
    category_hits: dict[str, int] = {"literal": 0, "paraphrase": 0}
    hit_count = 0
    all_expected_hit_count = 0
    reciprocal_rank_sum = 0.0
    empty_correct = 0
    failures: list[str] = []

    for case in cases:
        result = retriever.search(case.query, top_k=top_k)
        if inspect.isawaitable(result):
            result = await result
        hits = list(result)
        returned_ids = [hit.chunk.chunk_id for hit in hits[:top_k]]

        if case.category == "out_of_domain":
            if returned_ids:
                failures.append(f"{case.id}: 知识库外查询返回了 {returned_ids}")
            else:
                empty_correct += 1
            continue

        category_totals[case.category] += 1
        if all(
            chunk_id in returned_ids for chunk_id in case.expected_chunk_ids
        ):
            all_expected_hit_count += 1
        rank = next(
            (
                index
                for index, chunk_id in enumerate(returned_ids, start=1)
                if chunk_id in case.expected_chunk_ids
            ),
            None,
        )
        if rank is not None:
            hit_count += 1
            category_hits[case.category] += 1
            reciprocal_rank_sum += 1.0 / rank
        else:
            failures.append(
                f"{case.id}: 期望 {case.expected_chunk_ids}，实际 {returned_ids}"
            )

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    return RetrievalReport(
        label=label,
        top_k=top_k,
        total=len(cases),
        answerable=len(answerable),
        out_of_domain=len(out_of_domain),
        hit_at_k=ratio(hit_count, len(answerable)),
        all_expected_hit_at_k=ratio(all_expected_hit_count, len(answerable)),
        mrr=ratio(reciprocal_rank_sum, len(answerable)) if answerable else 0.0,
        out_of_domain_accuracy=ratio(empty_correct, len(out_of_domain)),
        literal_hit_at_k=ratio(
            category_hits["literal"], category_totals["literal"]
        ),
        paraphrase_hit_at_k=ratio(
            category_hits["paraphrase"], category_totals["paraphrase"]
        ),
        failures=tuple(failures),
    )


def format_comparison(reports: Sequence[RetrievalReport], title: str) -> str:
    """把评测报告格式化为便于终端阅读的文本。"""
    lines = [f"检索评测：{title}"]
    for report in reports:
        lines.append(
            f"- {report.label} (top_k={report.top_k}): "
            f"hit@{report.top_k}={report.hit_at_k:.2%}, "
            f"all_expected_hit@{report.top_k}={report.all_expected_hit_at_k:.2%}, "
            f"MRR={report.mrr:.4f}, "
            f"out_of_domain_empty={report.out_of_domain_accuracy:.2%}, "
            f"literal_hit@{report.top_k}={report.literal_hit_at_k:.2%}, "
            f"paraphrase_hit@{report.top_k}={report.paraphrase_hit_at_k:.2%}"
        )
        for failure in report.failures:
            lines.append(f"  未命中/异常: {failure}")
    return "\n".join(lines)


def format_threshold_table(
    reports: Sequence[RetrievalReport], *, title: str
) -> str:
    """把不同向量阈值的评测结果格式化为对比表。"""
    lines = [f"向量阈值扫描：{title}"]
    if not reports:
        lines.append("（无结果）")
        return "\n".join(lines)
    top_k = reports[0].top_k
    lines.append(
        f"阈值 | hit@{top_k} | all_expected_hit@{top_k} | MRR | "
        f"out_of_domain_empty | literal_hit@{top_k} | paraphrase_hit@{top_k} | 失败数"
    )
    for report in reports:
        lines.append(
            f"{report.label} | {report.hit_at_k:.2%} | "
            f"{report.all_expected_hit_at_k:.2%} | {report.mrr:.4f} | "
            f"{report.out_of_domain_accuracy:.2%} | "
            f"{report.literal_hit_at_k:.2%} | "
            f"{report.paraphrase_hit_at_k:.2%} | {len(report.failures)}"
        )
    return "\n".join(lines)


def regression_failures(
    bm25: RetrievalReport, hybrid: RetrievalReport
) -> list[str]:
    """返回 Hybrid 低于 BM25 基线的退化指标描述；空列表表示通过门禁。"""
    checks = (
        (f"hit@{hybrid.top_k}", hybrid.hit_at_k, bm25.hit_at_k, "{:.2%}"),
        ("MRR", hybrid.mrr, bm25.mrr, "{:.4f}"),
        (
            f"paraphrase_hit@{hybrid.top_k}",
            hybrid.paraphrase_hit_at_k,
            bm25.paraphrase_hit_at_k,
            "{:.2%}",
        ),
        (
            "out_of_domain_empty",
            hybrid.out_of_domain_accuracy,
            bm25.out_of_domain_accuracy,
            "{:.2%}",
        ),
    )
    failures: list[str] = []
    for name, candidate, baseline, template in checks:
        if candidate < baseline:
            failures.append(
                f"{name} {template.format(candidate)} < BM25 {template.format(baseline)}"
            )
    return failures


# fake 模式使用的确定性概念词表：只用于离线对比检索链路，不代表真实 embedding 质量。
_CONCEPT_WORDS: tuple[tuple[str, ...], ...] = (
    ("退货", "退换", "无理由", "七天", "不想要", "能退", "退吗", "签收", "定制", "生鲜"),
    ("运费", "邮费", "快递费", "寄回", "运费险", "买家承担", "商家承担"),
    ("退款", "退钱", "退回来", "到账", "退回", "原路", "银行卡"),
    ("发货", "发出", "多久", "下单", "付款后", "现货", "预售", "48 小时"),
    ("配送", "包邮", "免运费", "偏远", "地区", "海外", "基础运费", "满 99"),
    ("物流", "包裹", "运单", "承运商", "走到哪", "到哪", "查询", "揽收"),
    ("发票", "开票", "抬头", "税号", "红冲", "重开", "电子发票", "报销", "有误", "填错"),
    ("发票", "开票", "抬头", "税号", "名称", "纳税人", "识别号", "企业", "资料"),
    ("安装", "使用", "不会用", "操作", "说明书", "常见问题", "找谁", "联系", "人工客服"),
)


class ConceptEmbedding:
    """按概念词命中次数生成向量，仅作离线评测的确定性假 embedding。"""

    dimension = len(_CONCEPT_WORDS)

    def _embed(self, text: str) -> list[float]:
        return [
            float(sum(text.count(word) for word in words))
            for words in _CONCEPT_WORDS
        ]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]


class CachedEmbedding:
    """按文本缓存 embedding，避免阈值扫描时重复请求模型。"""

    def __init__(self, inner: EmbeddingClient) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}
        self.inner_calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        if missing:
            vectors = await self._inner.embed(missing)
            if len(vectors) != len(missing):
                raise RuntimeError("embedding 返回数量与输入数量不一致")
            self.inner_calls += 1
            for text, vector in zip(missing, vectors, strict=True):
                self._cache[text] = list(vector)
        return [list(self._cache[text]) for text in texts]


async def evaluate_thresholds(
    cases: Sequence[RetrievalCase],
    chunks: Sequence[KnowledgeChunk],
    embedding_client: EmbeddingClient,
    thresholds: Sequence[float],
    *,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievalReport]:
    """复用一次 embedding 缓存，评估多个向量最低分阈值。"""
    cached = CachedEmbedding(embedding_client)
    reports: list[RetrievalReport] = []
    for threshold in thresholds:
        hybrid = HybridKnowledgeRetriever(
            chunks,
            embedding_client=cached,
            min_vector_score=threshold,
        )
        reports.append(
            await evaluate_retrieval(
                cases,
                hybrid,
                label=f"{threshold:g}",
                top_k=top_k,
            )
        )
    return reports


async def _run_comparison(
    cases: Sequence[RetrievalCase],
    bm25: KnowledgeRetriever,
    hybrid: HybridKnowledgeRetriever,
    *,
    bm25_label: str,
    hybrid_label: str,
    top_k: int,
) -> list[RetrievalReport]:
    return [
        await evaluate_retrieval(cases, bm25, label=bm25_label, top_k=top_k),
        await evaluate_retrieval(cases, hybrid, label=hybrid_label, top_k=top_k),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """运行检索评测；任一核心指标低于 BM25 基线时返回 1。"""
    parser = argparse.ArgumentParser(description="比较 BM25 与混合知识检索")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--knowledge-dir", type=Path, default=DEFAULT_KNOWLEDGE_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--live",
        action="store_true",
        help="使用真实的 OpenAI 兼容 embedding（会访问网络并消耗额度）",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        help="逗号分隔的向量最低分阈值（诊断扫描模式，不执行门禁）",
    )
    args = parser.parse_args(argv)
    if args.top_k <= 0:
        print("top_k 必须大于 0", file=sys.stderr)
        return 2
    thresholds: tuple[float, ...] | None = None
    if args.thresholds is not None:
        try:
            thresholds = parse_thresholds(args.thresholds)
        except ValueError as exc:
            print(f"阈值参数无效: {exc}", file=sys.stderr)
            return 2

    try:
        cases = load_retrieval_cases(args.cases)
        chunks = load_knowledge_chunks(args.knowledge_dir)
    except (OSError, ValueError) as exc:
        print(f"检索评测加载失败: {exc}", file=sys.stderr)
        return 2
    if not chunks:
        print(f"知识库目录为空: {args.knowledge_dir}", file=sys.stderr)
        return 2

    settings = get_settings()
    embedding_client: EmbeddingClient
    comparison_title: str
    hybrid_label: str
    if args.live:
        if not settings.embedding_api_key or not settings.embedding_model:
            print(
                "live 模式需要配置 EMBEDDING_API_KEY 与 EMBEDDING_MODEL",
                file=sys.stderr,
            )
            return 2
        embedding_client = OpenAICompatibleEmbedding(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url or None,
            timeout=settings.embedding_timeout_seconds,
        )
        comparison_title = f"Live Embedding（{settings.embedding_model}）"
        hybrid_label = f"Hybrid(live:{settings.embedding_model})"
    else:
        embedding_client = ConceptEmbedding()
        comparison_title = "Fake Embedding（确定性概念词向量，不访问网络）"
        hybrid_label = "Hybrid(fake)"

    bm25: KnowledgeRetriever = KnowledgeRetriever(chunks)
    if thresholds is not None:
        async def run_sweep() -> tuple[RetrievalReport, list[RetrievalReport]]:
            bm25_report = await evaluate_retrieval(
                cases,
                bm25,
                label="BM25",
                top_k=args.top_k,
            )
            threshold_reports = await evaluate_thresholds(
                cases,
                chunks,
                embedding_client,
                thresholds,
                top_k=args.top_k,
            )
            return bm25_report, threshold_reports

        bm25_report, threshold_reports = asyncio.run(run_sweep())
        print(format_comparison([bm25_report], comparison_title))
        print(format_threshold_table(threshold_reports, title=comparison_title))
        return 0
    hybrid = HybridKnowledgeRetriever(
        chunks,
        embedding_client=embedding_client,
        min_vector_score=settings.embedding_min_score,
    )
    reports = asyncio.run(
        _run_comparison(
            cases,
            bm25,
            hybrid,
            bm25_label="BM25",
            hybrid_label=hybrid_label,
            top_k=args.top_k,
        )
    )
    print(format_comparison(reports, comparison_title))
    bm25_report, hybrid_report = reports
    failures = regression_failures(bm25_report, hybrid_report)
    if failures:
        for failure in failures:
            print(f"未通过：{failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
