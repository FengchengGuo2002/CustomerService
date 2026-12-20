"""访问控制测试：API 鉴权、限流与模型失败降级接口行为。"""

from fastapi.testclient import TestClient

from app.agent.audit import InMemoryAuditSink
from app.agent.loop import HANDOFF_FALLBACK
from app.agent.store import InMemoryConversationStore
from app.api.deps import (
    get_audit_sink,
    get_conversation_store,
    get_llm_client,
)
from app.api.rate_limit import RateLimiter
from app.config.settings import Settings
from app.llm.base import LLMResponse, LLMUnavailableError, Message, ToolSpec
from app.main import create_app
from tests.fakes import FakeLLM


class FailingLLM:
    """始终抛出模型不可用错误的假模型。"""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        self.calls += 1
        raise LLMUnavailableError("provider down")


def _make_app(
    *,
    api_auth_token: str = "",
    rate_limit_per_minute: int = 0,
    llm=None,
):
    """创建隔离的测试应用，并返回应用、假模型、存储与审计。"""
    settings = Settings(
        database_url="",
        llm_api_key="",
        api_auth_token=api_auth_token,
        rate_limit_per_minute=rate_limit_per_minute,
    )
    app = create_app(settings=settings)
    llm = llm or FakeLLM([LLMResponse(content="ok")])
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_audit_sink] = lambda: audit
    return app, llm, store, audit


def test_api_auth_protects_chat_and_metrics() -> None:
    """设置 API_AUTH_TOKEN 后，对话和指标接口需要有效 Bearer Token。"""
    app, llm, store, audit = _make_app(api_auth_token="secret-token")
    client = TestClient(app)

    missing = client.post("/api/chat", json={"message": "你好"})
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"
    assert llm.calls == []

    wrong = client.post(
        "/api/chat",
        json={"message": "你好"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert wrong.status_code == 401

    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 401
    assert (
        client.get("/metrics", headers={"Authorization": "Bearer secret-token"}).status_code
        == 200
    )

    ok = client.post(
        "/api/chat",
        json={"message": "你好"},
        headers={"Authorization": "Bearer secret-token"},
    )
    assert ok.status_code == 200
    assert ok.json()["reply"] == "ok"
    assert len(llm.calls) == 1

    # 未授权请求没有创建会话或写审计；只有成功请求产生 request_received
    assert [event.event_type for event in audit.events].count("request_received") == 1


def test_api_auth_is_open_when_token_is_empty() -> None:
    """API_AUTH_TOKEN 留空时保持本地开发默认行为：不鉴权。"""
    app, llm, _store, _audit = _make_app()
    client = TestClient(app)

    response = client.post("/api/chat", json={"message": "你好"})

    assert response.status_code == 200
    assert len(llm.calls) == 1


def test_chat_rate_limit_returns_429_with_retry_after() -> None:
    """同一客户端超过每分钟上限后返回 429，健康检查不受影响。"""
    app, llm, _store, _audit = _make_app(rate_limit_per_minute=2, llm=FakeLLM([
        LLMResponse(content="回复1"),
        LLMResponse(content="回复2"),
        LLMResponse(content="回复3"),
    ]))
    client = TestClient(app)

    assert client.post("/api/chat", json={"message": "1"}).status_code == 200
    assert client.post("/api/chat", json={"message": "2"}).status_code == 200
    limited = client.post("/api/chat", json={"message": "3"})

    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert len(llm.calls) == 2
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200


def test_rate_limiter_window_expires() -> None:
    """滑动窗口过期后重新允许请求。"""
    now = [0.0]
    limiter = RateLimiter(2, window_seconds=60, clock=lambda: now[0])

    assert limiter.allow("client")[0] is True
    assert limiter.allow("client")[0] is True
    assert limiter.allow("client")[0] is False
    now[0] = 60.1
    assert limiter.allow("client")[0] is True
    assert limiter.allow("other-client")[0] is True


def test_chat_api_degrades_llm_failure_to_handoff() -> None:
    """模型不可用时接口返回 200 转人工响应，并持久化 waiting_human 状态。"""
    failing_llm = FailingLLM()
    app, _llm, store, audit = _make_app(llm=failing_llm)
    client = TestClient(app)

    response = client.post("/api/chat", json={"message": "你好"})

    assert response.status_code == 200
    body = response.json()
    assert body["handoff"] is True
    assert body["reply"] == HANDOFF_FALLBACK
    assert failing_llm.calls == 1
    state = store._states[body["conversation_id"]]
    assert state.status == "waiting_human"
    assert state.handoff_reason == "模型服务暂时不可用"
    handoff = [e for e in audit.events if e.event_type == "handoff_triggered"]
    assert handoff[-1].payload["reason"] == "llm_unavailable"
