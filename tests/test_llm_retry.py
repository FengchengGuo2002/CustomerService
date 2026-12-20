"""模型重试与失败降级测试。"""

import pytest

from app.agent.audit import InMemoryAuditSink
from app.agent.loop import HANDOFF_FALLBACK
from app.agent.service import ConversationService
from app.agent.store import InMemoryConversationStore
from app.llm.base import (
    LLMError,
    LLMResponse,
    LLMTransientError,
    LLMUnavailableError,
    Message,
    ToolSpec,
)
from app.llm.retry import RetryingLLM
from tests.fakes import FakeLLM


class ScriptedLLM:
    """按预设结果依次返回响应或抛出异常的假模型。"""

    def __init__(self, outcomes: list[LLMResponse | BaseException]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


async def test_retrying_llm_retries_transient_error() -> None:
    """临时错误会按指数退避重试，重试成功后返回结果。"""
    inner = ScriptedLLM([LLMTransientError("temporary"), LLMResponse(content="ok")])
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    llm = RetryingLLM(
        inner, max_retries=1, backoff_seconds=0.5, sleep=fake_sleep
    )
    result = await llm.complete([], [])

    assert result.content == "ok"
    assert inner.calls == 2
    assert delays == [0.5]


async def test_retrying_llm_raises_unavailable_after_exhausting_retries() -> None:
    """临时错误超过重试次数后统一抛出 LLMUnavailableError。"""
    inner = ScriptedLLM(
        [LLMTransientError("first"), LLMTransientError("second")]
    )
    llm = RetryingLLM(inner, max_retries=1, backoff_seconds=0)

    with pytest.raises(LLMUnavailableError):
        await llm.complete([], [])
    assert inner.calls == 2


async def test_retrying_llm_does_not_retry_non_retryable_error() -> None:
    """不可重试的模型错误只调用一次，并转换为 LLMUnavailableError。"""
    inner = ScriptedLLM([LLMError("bad request")])
    llm = RetryingLLM(inner, max_retries=2, backoff_seconds=0)

    with pytest.raises(LLMUnavailableError):
        await llm.complete([], [])
    assert inner.calls == 1


async def test_retrying_llm_does_not_swallow_unexpected_exception() -> None:
    """非模型链路异常（代码 bug）不能被伪装成模型不可用。"""
    inner = ScriptedLLM([RuntimeError("bug")])
    llm = RetryingLLM(inner, max_retries=2, backoff_seconds=0)

    with pytest.raises(RuntimeError, match="bug"):
        await llm.complete([], [])
    assert inner.calls == 1


async def test_service_converts_llm_error_to_waiting_human() -> None:
    """服务层把模型失败降级为转人工，保存状态并记录明确审计原因。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = ScriptedLLM([LLMUnavailableError("provider down")])
    service = ConversationService(store=store, audit=audit, tools={})

    result = await service.handle_message(
        llm=llm, user_message="你好", conversation_id="c-llm-down"
    )

    assert result.handoff is True
    assert result.reply == HANDOFF_FALLBACK
    state = await store.get_or_create("c-llm-down")
    assert state.status == "waiting_human"
    assert state.handoff_reason == "模型服务暂时不可用"
    assert state.messages[-1].content == HANDOFF_FALLBACK
    handoff_events = [
        event for event in audit.events if event.event_type == "handoff_triggered"
    ]
    assert len(handoff_events) == 1
    assert handoff_events[0].payload["reason"] == "llm_unavailable"
    assert not any(event.event_type == "turn_failed" for event in audit.events)

    # 后续请求直接等待人工短路，不再调用模型
    later_llm = FakeLLM([])
    later = await service.handle_message(
        llm=later_llm, user_message="再问一次", conversation_id="c-llm-down"
    )
    assert later.handoff is True
    assert later_llm.calls == []
    assert any(event.event_type == "handoff_short_circuit" for event in audit.events)
