"""观测能力测试：请求 ID、JSON 日志、Prometheus 指标与 token 用量。"""

import io
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.agent.audit import InMemoryAuditSink
from app.agent.store import InMemoryConversationStore
from app.api.deps import get_llm_client
from app.llm.base import LLMResponse, LLMUsage, Message, ToolCall
from app.llm.openai_compat import OpenAICompatibleLLM
from app.main import create_app
from app.observability.instrumentation import (
    InstrumentedAuditSink,
    InstrumentedLLM,
)
from app.observability.logging import JsonFormatter
from app.observability.metrics import Metrics
from app.observability.request_context import (
    reset_request_id,
    set_request_id,
    validate_request_id,
)
from tests.fakes import FakeLLM


def test_json_formatter_includes_request_id_and_metadata() -> None:
    """结构化日志包含请求 ID、事件名与业务元数据。"""
    formatter = JsonFormatter()
    record = logging.LogRecord(
        "app", logging.INFO, __file__, 1, "http_request_completed", (), None
    )
    record.method = "GET"
    record.status_code = 200
    record.duration_ms = 1.2
    token = set_request_id("req-1")
    try:
        payload = json.loads(formatter.format(record))
    finally:
        reset_request_id(token)
    assert payload["event"] == "http_request_completed"
    assert payload["request_id"] == "req-1"
    assert payload["method"] == "GET"
    assert payload["status_code"] == 200


def test_request_id_middleware_generates_and_propagates() -> None:
    """中间件生成合法请求 ID，透传客户端 ID，并拒绝非法 ID。"""
    app = create_app()
    client = TestClient(app)

    generated = client.get("/health")
    assert generated.status_code == 200
    request_id = generated.headers["x-request-id"]
    assert len(request_id) == 32
    assert validate_request_id(request_id) == request_id

    propagated = client.get("/health", headers={"X-Request-ID": "client-req_1"})
    assert propagated.headers["x-request-id"] == "client-req_1"

    replaced = client.get("/health", headers={"X-Request-ID": "bad id"})
    assert replaced.headers["x-request-id"] != "bad id"
    assert validate_request_id(replaced.headers["x-request-id"]) is not None


def test_metrics_endpoint_exposes_http_metrics() -> None:
    """/metrics 返回 Prometheus 文本，记录 HTTP 请求数与耗时。"""
    app = create_app()
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert 'agent_http_requests_total{method="GET",status="200"}' in body
    assert "agent_http_request_duration_seconds" in body
    assert "# TYPE agent_llm_requests_total counter" in body


def test_chat_records_audit_llm_token_and_tool_metrics() -> None:
    """对话链路会记录审计、模型调用/耗时/token、工具调用与轮次结果指标。"""
    app = create_app()
    metrics = app.state.metrics
    llm = InstrumentedLLM(
        FakeLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="get_order",
                            arguments={"order_id": "1001"},
                        )
                    ]
                ),
                LLMResponse(
                    content="好的",
                    usage=LLMUsage(input_tokens=12, output_tokens=3, total_tokens=15),
                ),
            ]
        ),
        metrics,
    )
    app.state.conversation_store = InMemoryConversationStore()
    app.state.audit_sink = InstrumentedAuditSink(InMemoryAuditSink(), metrics)
    app.dependency_overrides[get_llm_client] = lambda: llm
    try:
        client = TestClient(app)
        response = client.post("/api/chat", json={"message": "帮我查订单 1001"})
        assert response.status_code == 200
        body = client.get("/metrics").text
    finally:
        app.dependency_overrides.clear()

    assert 'agent_llm_requests_total{status="ok"} 2.0' in body
    assert 'agent_llm_tokens_total{kind="input"} 12.0' in body
    assert 'agent_llm_tokens_total{kind="output"} 3.0' in body
    assert 'agent_audit_events_total{event_type="request_received"} 1.0' in body
    assert 'agent_audit_events_total{event_type="turn_completed"} 1.0' in body
    assert 'agent_turns_total{outcome="completed"} 1.0' in body
    tool_lines = [line for line in body.splitlines() if line.startswith("agent_tool_calls_total{")]
    assert any('tool="get_order"' in line and 'result="success"' in line for line in tool_lines)


def test_chat_logs_do_not_include_user_message() -> None:
    """结构化请求日志与审计日志只含元数据，不记录用户原文和手机号。"""
    app = create_app()
    metrics = app.state.metrics
    app.state.conversation_store = InMemoryConversationStore()
    app.state.audit_sink = InstrumentedAuditSink(InMemoryAuditSink(), metrics)
    app.dependency_overrides[get_llm_client] = lambda: InstrumentedLLM(
        FakeLLM([LLMResponse(content="已记录")]), metrics
    )

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("app")
    logger.addHandler(handler)
    try:
        client = TestClient(app)
        response = client.post(
            "/api/chat", json={"message": "我的手机号是 13812345678"}
        )
        assert response.status_code == 200
    finally:
        logger.removeHandler(handler)
        app.dependency_overrides.clear()

    logs = stream.getvalue()
    assert "13812345678" not in logs
    assert '"event": "http_request_completed"' in logs
    assert '"event": "audit_event"' in logs
    assert '"request_id"' in logs


async def test_instrumented_llm_records_error() -> None:
    """模型异常时记录 error 指标并继续向上抛出。"""
    metrics = Metrics()
    llm = InstrumentedLLM(FakeLLM([]), metrics)
    with pytest.raises(AssertionError):
        await llm.complete([], [])
    body = metrics.render()[0].decode("utf-8")
    assert 'agent_llm_requests_total{status="error"} 1.0' in body


async def test_instrumented_audit_maps_unknown_tool_to_unknown() -> None:
    """审计中的未知工具名统一归入 unknown，避免指标标签无限增长。"""
    metrics = Metrics()
    sink = InstrumentedAuditSink(InMemoryAuditSink(), metrics)
    await sink.record(
        "conv-1", "tool_executed", {"tool": "not_allowed", "success": True}
    )
    body = metrics.render()[0].decode("utf-8")
    assert 'tool="unknown"' in body
    assert 'tool="not_allowed"' not in body


async def test_openai_compatible_parses_usage() -> None:
    """OpenAI 兼容客户端会解析响应中的 usage。"""
    llm = OpenAICompatibleLLM(
        model="test-model", api_key="test-key", base_url="http://test.local"
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="你好", tool_calls=None)
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=12, completion_tokens=3, total_tokens=15
        ),
    )
    llm._client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=response))
        )
    )
    result = await llm.complete([Message(role="user", content="你好")], [])
    assert result.content == "你好"
    assert result.usage == LLMUsage(input_tokens=12, output_tokens=3, total_tokens=15)
    assert OpenAICompatibleLLM._to_usage(None) is None
