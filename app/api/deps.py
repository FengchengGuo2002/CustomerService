"""FastAPI 依赖项：集中提供会话存储、长期记忆、审计写入和模型客户端，方便测试时替换。

会话存储、长期记忆与审计写入由应用启动时的 lifespan 按 DATABASE_URL 选择 PostgreSQL 或内存。
"""

from fastapi import HTTPException, Request

from app.agent.audit import AuditSink, InMemoryAuditSink
from app.agent.memory import InMemoryMemoryStore, MemoryStore
from app.agent.store import ConversationStore, InMemoryConversationStore
from app.llm.base import LLMClient
from app.llm.factory import create_llm_client
from app.observability.instrumentation import InstrumentedLLM
from app.observability.metrics import Metrics
from app.tools.base import Tool
from app.tools.registry import DEFAULT_TOOLS

# 未经过 lifespan 启动（或测试直接构造应用）时的内存兜底实现
_fallback_store = InMemoryConversationStore()
_fallback_audit = InMemoryAuditSink()
_fallback_memory = InMemoryMemoryStore()


def get_conversation_store(request: Request) -> ConversationStore:
    """返回应用启动时装配的会话存储。"""
    return getattr(request.app.state, "conversation_store", _fallback_store)


def get_audit_sink(request: Request) -> AuditSink:
    """返回应用启动时装配的审计写入。"""
    return getattr(request.app.state, "audit_sink", _fallback_audit)


def get_memory_store(request: Request) -> MemoryStore:
    """返回应用启动时装配的长期记忆存储；未经过 lifespan 时用内存兜底。"""
    return getattr(request.app.state, "memory_store", _fallback_memory)


def get_tools(request: Request) -> dict[str, Tool]:
    """返回应用启动时装配的业务工具集；未经过 lifespan 时用默认工具。"""
    return getattr(request.app.state, "tools", DEFAULT_TOOLS)


def get_llm_client(request: Request) -> LLMClient:
    """按配置创建模型客户端并包上观测层；缺少 API Key 时返回 503。"""
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is None:
        metrics = Metrics()
        request.app.state.metrics = metrics

    def on_fallback(outcome: str) -> None:
        metrics.llm_fallbacks.labels(outcome=outcome).inc()

    try:
        client = create_llm_client(on_fallback=on_fallback)
    except ValueError as exc:
        # 把配置错误转换成明确的 HTTP 状态码，而不是 500 崩溃
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return InstrumentedLLM(client, metrics)
