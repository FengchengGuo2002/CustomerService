"""观测包装器：给模型客户端与审计写入添加日志和指标，不改变业务语义。"""

import time
from typing import Any

from app.agent.audit import AuditSink
from app.llm.base import LLMClient, LLMResponse, Message, ToolSpec
from app.observability.logging import log_event
from app.observability.metrics import Metrics, normalize_tool_name


class InstrumentedLLM:
    """包装 LLMClient：记录调用次数、耗时、token 用量，并原样返回响应。"""

    def __init__(self, inner: LLMClient, metrics: Metrics) -> None:
        self._inner = inner
        self._metrics = metrics

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        started = time.perf_counter()
        try:
            response = await self._inner.complete(messages, tools)
        except Exception:
            duration = time.perf_counter() - started
            self._metrics.llm_requests.labels(status="error").inc()
            self._metrics.llm_request_duration.labels(status="error").observe(duration)
            log_event(
                "llm_call_failed",
                status="error",
                duration_ms=round(duration * 1000, 2),
            )
            raise

        duration = time.perf_counter() - started
        self._metrics.llm_requests.labels(status="ok").inc()
        self._metrics.llm_request_duration.labels(status="ok").observe(duration)
        usage = response.usage
        fields: dict[str, Any] = {
            "status": "ok",
            "duration_ms": round(duration * 1000, 2),
        }
        if usage is not None:
            self._metrics.llm_tokens.labels(kind="input").inc(usage.input_tokens)
            self._metrics.llm_tokens.labels(kind="output").inc(usage.output_tokens)
            fields["input_tokens"] = usage.input_tokens
            fields["output_tokens"] = usage.output_tokens
        log_event("llm_call_completed", **fields)
        return response


class InstrumentedAuditSink:
    """包装 AuditSink：成功写入后输出结构化日志并更新指标。"""

    def __init__(self, inner: AuditSink, metrics: Metrics) -> None:
        self._inner = inner
        self._metrics = metrics

    async def record(
        self,
        conversation_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        await self._inner.record(conversation_id, event_type, payload)
        data = payload or {}
        log_event(
            "audit_event",
            event_type=event_type,
            conversation_id=conversation_id,
            payload_keys=sorted(data),
        )
        self._metrics.audit_events.labels(event_type=event_type).inc()
        if event_type == "tool_executed":
            self._metrics.tool_calls.labels(
                tool=normalize_tool_name(str(data.get("tool", "unknown"))),
                result="success" if data.get("success") else "failure",
            ).inc()
        elif event_type == "turn_completed":
            self._metrics.turns.labels(outcome="completed").inc()
        elif event_type in ("handoff_triggered", "handoff_short_circuit"):
            self._metrics.turns.labels(outcome="handoff").inc()
        elif event_type == "turn_failed":
            self._metrics.turns.labels(outcome="failed").inc()
        elif event_type == "input_blocked":
            self._metrics.turns.labels(outcome="blocked").inc()
