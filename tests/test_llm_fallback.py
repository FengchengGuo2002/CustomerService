"""主备模型降级测试。"""

import logging
from types import SimpleNamespace

import pytest

from app.agent.audit import InMemoryAuditSink
from app.agent.loop import HANDOFF_FALLBACK
from app.agent.service import ConversationService
from app.agent.store import InMemoryConversationStore
from app.api import deps
from app.config.settings import Settings
from app.llm import factory
from app.llm.base import (
    LLMResponse,
    LLMUnavailableError,
    Message,
    ToolSpec,
)
from app.llm.fallback import FallbackLLM
from app.llm.retry import RetryingLLM
from app.observability.instrumentation import InstrumentedLLM
from app.observability.metrics import Metrics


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


async def test_fallback_llm_uses_fallback_when_primary_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """主模型报模型错误时切换备用模型，并记录降级日志和成功计数。"""
    primary = ScriptedLLM([LLMUnavailableError("primary down")])
    fallback = ScriptedLLM([LLMResponse(content="fallback ok")])
    outcomes: list[str] = []

    llm = FallbackLLM(
        primary,
        fallback,
        primary_model="primary-model",
        fallback_model="fallback-model",
        on_fallback=outcomes.append,
    )
    with caplog.at_level(logging.WARNING, logger="app.llm.fallback"):
        result = await llm.complete([], [])

    assert result.content == "fallback ok"
    assert primary.calls == 1
    assert fallback.calls == 1
    assert outcomes == ["success"]
    records = [r for r in caplog.records if r.getMessage() == "llm_fallback_used"]
    assert len(records) == 1
    assert records[0].primary_model == "primary-model"
    assert records[0].fallback_model == "fallback-model"
    assert records[0].error_type == "LLMUnavailableError"
    assert "primary down" not in caplog.text


async def test_fallback_llm_does_not_call_fallback_when_primary_succeeds() -> None:
    """主模型成功时不会调用备用模型。"""
    primary = ScriptedLLM([LLMResponse(content="primary ok")])
    fallback = ScriptedLLM([])
    outcomes: list[str] = []

    llm = FallbackLLM(primary, fallback, on_fallback=outcomes.append)
    result = await llm.complete([], [])

    assert result.content == "primary ok"
    assert primary.calls == 1
    assert fallback.calls == 0
    assert outcomes == []


async def test_fallback_llm_raises_unavailable_when_both_fail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """主备都报模型错误时统一抛出 LLMUnavailableError。"""
    primary = ScriptedLLM([LLMUnavailableError("primary down")])
    fallback_error = LLMUnavailableError("fallback down")
    fallback = ScriptedLLM([fallback_error])
    outcomes: list[str] = []

    llm = FallbackLLM(
        primary, fallback, on_fallback=outcomes.append
    )
    with caplog.at_level(logging.ERROR, logger="app.llm.fallback"):
        with pytest.raises(LLMUnavailableError, match="主模型与备用模型均不可用") as exc_info:
            await llm.complete([], [])

    assert exc_info.value.__cause__ is fallback_error
    assert primary.calls == 1
    assert fallback.calls == 1
    assert outcomes == ["failure"]
    assert any(r.getMessage() == "llm_fallback_failed" for r in caplog.records)


async def test_fallback_llm_does_not_swallow_unexpected_exception() -> None:
    """主模型的非模型异常是代码 bug，不能被当成模型不可用切换备用。"""
    primary = ScriptedLLM([RuntimeError("bug")])
    fallback = ScriptedLLM([LLMResponse(content="should not be used")])
    outcomes: list[str] = []

    llm = FallbackLLM(primary, fallback, on_fallback=outcomes.append)
    with pytest.raises(RuntimeError, match="bug"):
        await llm.complete([], [])

    assert fallback.calls == 0
    assert outcomes == []


async def test_service_completes_with_fallback_response() -> None:
    """主模型失败但备用模型成功时，正常完成对话，不触发转人工。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = FallbackLLM(
        ScriptedLLM([LLMUnavailableError("primary down")]),
        ScriptedLLM([LLMResponse(content="备用模型回答")]),
    )
    service = ConversationService(store=store, audit=audit, tools={})

    result = await service.handle_message(
        llm=llm, user_message="你好", conversation_id="c-fallback-ok"
    )

    assert result.handoff is False
    assert result.reply == "备用模型回答"
    state = await store.get_or_create("c-fallback-ok")
    assert state.status == "active"
    assert not any(event.event_type == "handoff_triggered" for event in audit.events)


async def test_service_hands_off_when_primary_and_fallback_fail() -> None:
    """主备都失败时，service 仍按原逻辑转人工并记录 llm_unavailable。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = FallbackLLM(
        ScriptedLLM([LLMUnavailableError("primary down")]),
        ScriptedLLM([LLMUnavailableError("fallback down")]),
    )
    service = ConversationService(store=store, audit=audit, tools={})

    result = await service.handle_message(
        llm=llm, user_message="你好", conversation_id="c-fallback-down"
    )

    assert result.handoff is True
    assert result.reply == HANDOFF_FALLBACK
    state = await store.get_or_create("c-fallback-down")
    assert state.status == "waiting_human"
    assert state.handoff_reason == "模型服务暂时不可用"
    handoff_events = [
        event for event in audit.events if event.event_type == "handoff_triggered"
    ]
    assert len(handoff_events) == 1
    assert handoff_events[0].payload["reason"] == "llm_unavailable"
    assert not any(event.event_type == "turn_failed" for event in audit.events)


def test_factory_disables_fallback_when_model_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未配置 LLM_FALLBACK_MODEL 时返回原主模型客户端。"""
    settings = Settings(
        llm_api_key="test-key",
        llm_model="primary-model",
        llm_fallback_model="",
    )
    monkeypatch.setattr(factory, "get_settings", lambda: settings)

    client = factory.create_llm_client()

    assert isinstance(client, RetryingLLM)
    assert not isinstance(client, FallbackLLM)


def test_factory_builds_fallback_and_reuses_primary_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """配置备用模型时构建 FallbackLLM，空地址和 Key 复用主配置。"""
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeOpenAICompatibleLLM:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            calls.append(("openai", kwargs))

        async def complete(
            self, messages: list[Message], tools: list[ToolSpec]
        ) -> LLMResponse:
            raise AssertionError("not called")

    class FakeRetryingLLM:
        def __init__(
            self,
            inner: object,
            *,
            max_retries: int,
            backoff_seconds: float,
        ) -> None:
            self.inner = inner
            self.max_retries = max_retries
            self.backoff_seconds = backoff_seconds
            calls.append(
                (
                    "retry",
                    {
                        "max_retries": max_retries,
                        "backoff_seconds": backoff_seconds,
                    },
                )
            )

        async def complete(
            self, messages: list[Message], tools: list[ToolSpec]
        ) -> LLMResponse:
            raise AssertionError("not called")

    monkeypatch.setattr(factory, "OpenAICompatibleLLM", FakeOpenAICompatibleLLM)
    monkeypatch.setattr(factory, "RetryingLLM", FakeRetryingLLM)
    settings = Settings(
        llm_api_key="primary-key",
        llm_base_url="https://primary.example/v1",
        llm_model="primary-model",
        llm_timeout_seconds=12.0,
        llm_max_retries=2,
        llm_retry_backoff_seconds=0.25,
        llm_fallback_model="fallback-model",
        llm_fallback_base_url="",
        llm_fallback_api_key="",
    )
    monkeypatch.setattr(factory, "get_settings", lambda: settings)

    client = factory.create_llm_client()

    assert isinstance(client, FallbackLLM)
    openai_calls = [payload for kind, payload in calls if kind == "openai"]
    assert [call["model"] for call in openai_calls] == [
        "primary-model",
        "fallback-model",
    ]
    assert openai_calls[1]["api_key"] == "primary-key"
    assert openai_calls[1]["base_url"] == "https://primary.example/v1"
    assert openai_calls[1]["timeout"] == 12.0
    retry_calls = [payload for kind, payload in calls if kind == "retry"]
    assert retry_calls == [
        {"max_retries": 2, "backoff_seconds": 0.25},
        {"max_retries": 2, "backoff_seconds": 0.25},
    ]


def test_factory_uses_fallback_endpoint_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """备用模型可单独配置 base_url 和 api_key。"""
    calls: list[dict[str, object]] = []

    class FakeOpenAICompatibleLLM:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)

        async def complete(
            self, messages: list[Message], tools: list[ToolSpec]
        ) -> LLMResponse:
            raise AssertionError("not called")

    class FakeRetryingLLM:
        def __init__(self, inner: object, **kwargs: object) -> None:
            self.inner = inner

        async def complete(
            self, messages: list[Message], tools: list[ToolSpec]
        ) -> LLMResponse:
            raise AssertionError("not called")

    monkeypatch.setattr(factory, "OpenAICompatibleLLM", FakeOpenAICompatibleLLM)
    monkeypatch.setattr(factory, "RetryingLLM", FakeRetryingLLM)
    settings = Settings(
        llm_api_key="primary-key",
        llm_base_url="https://primary.example/v1",
        llm_model="primary-model",
        llm_fallback_model="fallback-model",
        llm_fallback_base_url="https://fallback.example/v1",
        llm_fallback_api_key="fallback-key",
    )
    monkeypatch.setattr(factory, "get_settings", lambda: settings)

    factory.create_llm_client()

    assert calls[1]["base_url"] == "https://fallback.example/v1"
    assert calls[1]["api_key"] == "fallback-key"


def test_get_llm_client_wires_fallback_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """deps 把主备降级结果回调接到 Prometheus 指标。"""
    captured: dict[str, object] = {}

    class DummyClient:
        async def complete(
            self, messages: list[Message], tools: list[ToolSpec]
        ) -> LLMResponse:
            raise AssertionError("not called")

    def fake_create_llm_client(*, on_fallback=None) -> DummyClient:
        captured["on_fallback"] = on_fallback
        return DummyClient()

    monkeypatch.setattr(deps, "create_llm_client", fake_create_llm_client)
    metrics = Metrics()
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(metrics=metrics))
    )

    llm = deps.get_llm_client(request)  # type: ignore[arg-type]

    assert isinstance(llm, InstrumentedLLM)
    callback = captured["on_fallback"]
    assert callable(callback)
    callback("success")
    callback("failure")
    callback("success")
    body, _ = metrics.render()
    text = body.decode()
    assert 'agent_llm_fallback_total{outcome="success"} 2.0' in text
    assert 'agent_llm_fallback_total{outcome="failure"} 1.0' in text
