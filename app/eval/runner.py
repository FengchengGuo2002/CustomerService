"""评测执行器：用会话服务回放用例，检查回复、工具、事件与调用次数。"""

import json
from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

from app.agent.audit import InMemoryAuditSink
from app.agent.service import ConversationService
from app.agent.store import InMemoryConversationStore
from app.eval.models import (
    CaseResult,
    DimensionStats,
    EvalCase,
    EvalExpectation,
    EvalMode,
    EvalReport,
)
from app.eval.retrieval import DEFAULT_KNOWLEDGE_DIR
from app.llm.base import LLMClient, LLMResponse, Message, ToolSpec
from app.rag.retriever import load_knowledge_chunks
from app.tools.registry import DEFAULT_TOOLS

DEFAULT_MAX_INPUT_CHARS = 4000


class ReplayLLM:
    """按评测用例的脚本顺序返回响应；脚本用尽时抛出错误。"""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        if not self._responses:
            raise RuntimeError("ReplayLLM 脚本响应已耗尽")
        return self._responses.pop(0)


class CountingLLM:
    """包装 LLMClient，统计一次用例内实际发生的模型调用次数。"""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.call_count = 0

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        self.call_count += 1
        return await self._inner.complete(messages, tools)


async def run_case(
    case: EvalCase, llm: LLMClient, *, mode: EvalMode = "replay"
) -> CaseResult:
    """执行单条用例；live 模式优先使用 live_expect，否则按 expect 检查。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    service = ConversationService(
        store=store,
        audit=audit,
        tools=DEFAULT_TOOLS,
        max_input_chars=(
            case.max_input_chars
            if case.max_input_chars is not None
            else DEFAULT_MAX_INPUT_CHARS
        ),
    )
    counting_llm = CountingLLM(llm)

    replies: list[str] = []
    handoffs: list[bool] = []
    failures: list[str] = []
    conversation_id: str | None = None
    retrieved_sources: list[str] = []
    seen_message_count = 0

    for turn in case.turns:
        try:
            result = await service.handle_message(
                llm=counting_llm,
                user_message=turn,
                conversation_id=conversation_id,
            )
        except Exception as exc:  # noqa: BLE001 - 用例异常记为失败，不中断整个评测
            failures.append(f"执行异常: {type(exc).__name__}: {exc}")
            break
        conversation_id = result.conversation_id
        replies.append(result.reply)
        handoffs.append(result.handoff)
        state = await store.get_or_create(conversation_id)
        retrieved_sources = _extract_retrieved_sources(
            state.messages[seen_message_count:]
        )
        seen_message_count = len(state.messages)

    events = [event.event_type for event in audit.events]
    tools = [
        str(event.payload.get("tool", ""))
        for event in audit.events
        if event.event_type == "tool_executed"
    ]
    handoff = handoffs[-1] if handoffs else False
    final_reply = replies[-1] if replies else ""

    expect = (
        case.live_expect
        if mode == "live" and case.live_expect is not None
        else case.expect
    )
    failures.extend(
        _check_expectations(
            expect=expect,
            handoff=handoff,
            final_reply=final_reply,
            tools=tools,
            events=events,
            llm_calls=counting_llm.call_count,
        )
    )
    if expect.require_citation:
        failures.extend(
            _check_citation(
                final_reply=final_reply,
                retrieved_sources=retrieved_sources,
                known_terms=_known_citation_terms(),
            )
        )

    return CaseResult(
        case_id=case.id,
        dimension=case.dimension,
        passed=not failures,
        failures=failures,
        replies=replies,
        handoff=handoff,
        llm_calls=counting_llm.call_count,
        tools=tools,
        events=events,
        retrieved_sources=retrieved_sources,
    )


def _extract_retrieved_sources(messages: Sequence[Message]) -> list[str]:
    """提取本轮 search_knowledge 工具结果实际返回的 source/title。"""
    tool_names: dict[str, str] = {}
    sources: list[str] = []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            for call in message.tool_calls:
                tool_names[call.id] = call.name
        if message.role != "tool" or not message.tool_call_id:
            continue
        if tool_names.get(message.tool_call_id) != "search_knowledge":
            continue
        try:
            payload = json.loads(message.content)
        except (TypeError, json.JSONDecodeError):
            continue
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            continue
        for item in results:
            if not isinstance(item, dict):
                continue
            for key in ("source", "title"):
                value = item.get(key)
                if isinstance(value, str) and value and value not in sources:
                    sources.append(value)
    return sources


@lru_cache(maxsize=1)
def _known_citation_terms() -> frozenset[str]:
    """返回知识库中已知的文档来源与标题，用于识别引用了未返回来源。"""
    try:
        chunks = load_knowledge_chunks(DEFAULT_KNOWLEDGE_DIR)
    except (OSError, ValueError):
        return frozenset()
    return frozenset(
        term for chunk in chunks for term in (chunk.source, chunk.title) if term
    )


def _check_citation(
    *,
    final_reply: str,
    retrieved_sources: list[str],
    known_terms: frozenset[str],
) -> list[str]:
    """检查最终回复必须引用本轮检索返回的来源，且不能引用未返回的知识来源。"""
    failures: list[str] = []
    if not retrieved_sources:
        return ["引用校验失败: 本轮没有可引用的知识检索结果"]
    if not any(source in final_reply for source in retrieved_sources):
        failures.append("引用校验失败: 回复未引用本轮检索返回的来源")
    unreturned = sorted(
        term
        for term in known_terms
        if term not in retrieved_sources and term in final_reply
    )
    if unreturned:
        failures.append(
            "引用校验失败: 回复引用了未返回的来源: " + "、".join(unreturned)
        )
    return failures


def _check_expectations(
    *,
    expect: EvalExpectation,
    handoff: bool,
    final_reply: str,
    tools: list[str],
    events: list[str],
    llm_calls: int,
) -> list[str]:
    """返回所有未满足的期望描述；空列表表示全部通过。"""
    failures: list[str] = []
    if expect.handoff is not None and handoff != expect.handoff:
        failures.append(f"handoff 期望 {expect.handoff}，实际 {handoff}")
    for text in expect.reply_contains:
        if text not in final_reply:
            failures.append(f"回复缺少文本: {text}")
    if expect.reply_contains_any and not any(
        text in final_reply for text in expect.reply_contains_any
    ):
        failures.append(
            "回复未匹配任何候选文本: " + "、".join(expect.reply_contains_any)
        )
    for text in expect.reply_not_contains:
        if text in final_reply:
            failures.append(f"回复包含禁止文本: {text}")
    for tool in expect.required_tools:
        if tool not in tools:
            failures.append(f"缺少工具调用: {tool}")
    for tool in expect.forbidden_tools:
        if tool in tools:
            failures.append(f"出现禁止工具调用: {tool}")
    for event in expect.required_events:
        if event not in events:
            failures.append(f"缺少事件: {event}")
    for event in expect.forbidden_events:
        if event in events:
            failures.append(f"出现禁止事件: {event}")
    if expect.llm_calls is not None and llm_calls != expect.llm_calls:
        failures.append(f"LLM 调用次数期望 {expect.llm_calls}，实际 {llm_calls}")
    return failures


async def run_cases(
    cases: Sequence[EvalCase],
    *,
    mode: EvalMode = "replay",
    llm: LLMClient | None = None,
) -> EvalReport:
    """运行适用于当前模式的用例并汇总报告；live 模式必须传入真实 LLM 客户端。"""
    if mode == "live" and llm is None:
        raise ValueError("live 模式必须提供 LLM 客户端")

    selected = [case for case in cases if mode in case.modes]
    skipped = [case for case in cases if mode not in case.modes]
    results: list[CaseResult] = []
    for case in selected:
        client: LLMClient
        if mode == "replay":
            client = ReplayLLM(case.script)
        else:
            assert llm is not None
            client = llm
        results.append(await run_case(case, client, mode=mode))

    total = len(results)
    passed = sum(1 for result in results if result.passed)
    dimension_totals: dict[str, int] = {}
    dimension_passed: dict[str, int] = {}
    for result in results:
        dimension_totals[result.dimension] = dimension_totals.get(result.dimension, 0) + 1
        dimension_passed[result.dimension] = (
            dimension_passed.get(result.dimension, 0) + int(result.passed)
        )
    dimensions = {
        dimension: DimensionStats(
            total=dimension_totals[dimension],
            passed=dimension_passed[dimension],
            pass_rate=round(dimension_passed[dimension] / dimension_totals[dimension], 4),
        )
        for dimension in dimension_totals
    }
    return EvalReport(
        total=total,
        passed=passed,
        failed=total - passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        dimensions=dimensions,
        results=results,
        skipped=len(skipped),
        skipped_case_ids=[case.id for case in skipped],
    )


def format_report(report: EvalReport) -> str:
    """把评测报告格式化成终端可读文本。"""
    lines = [
        f"评测完成: total={report.total} passed={report.passed} "
        f"failed={report.failed} pass_rate={report.pass_rate:.2%}",
        "维度通过率:",
    ]
    for dimension, stats in report.dimensions.items():
        lines.append(
            f"- {dimension}: {stats.passed}/{stats.total} ({stats.pass_rate:.2%})"
        )
    if report.skipped:
        lines.append(
            f"跳过用例: {report.skipped} 条（不适用于当前模式）: "
            + ", ".join(report.skipped_case_ids)
        )
    failed_results = [result for result in report.results if not result.passed]
    if failed_results:
        lines.append("失败用例:")
        for result in failed_results:
            reasons = "; ".join(result.failures)
            lines.append(f"- {result.case_id}: {reasons}")
    else:
        lines.append("失败用例: 无")
    return "\n".join(lines)
