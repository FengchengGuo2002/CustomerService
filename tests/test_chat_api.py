"""对话接口测试：验证接口返回、会话历史、护栏与审计接线。"""

import asyncio
import json

from fastapi.testclient import TestClient

from app.agent.audit import InMemoryAuditSink
from app.agent.loop import HANDOFF_FALLBACK
from app.agent.store import ConversationConflictError, InMemoryConversationStore
from app.api.deps import (
    get_audit_sink,
    get_conversation_store,
    get_llm_client,
)
from app.llm.base import LLMResponse, ToolCall
from app.main import app
from tests.fakes import FakeLLM


def _state(store: InMemoryConversationStore, conversation_id: str):
    """测试里同步取一次异步存储的会话状态。"""
    return asyncio.run(store.get_or_create(conversation_id))


def test_chat_api_keeps_conversation_state() -> None:
    """用 FakeLLM + 内存存储替换真实依赖，验证跨请求的会话历史累积。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = FakeLLM([LLMResponse(content="回复1"), LLMResponse(content="回复2")])
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_audit_sink] = lambda: audit
    try:
        client = TestClient(app)
        r1 = client.post("/api/chat", json={"message": "你好"})
        assert r1.status_code == 200
        data1 = r1.json()
        assert data1["reply"] == "回复1"
        assert data1["conversation_id"]
        assert data1["handoff"] is False

        r2 = client.post(
            "/api/chat",
            json={"message": "再见", "conversation_id": data1["conversation_id"]},
        )
        assert r2.status_code == 200
        assert r2.json()["reply"] == "回复2"
        assert r2.json()["conversation_id"] == data1["conversation_id"]
        assert r2.json()["handoff"] is False

        state = _state(store, data1["conversation_id"])
        assert [m.role for m in state.messages] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        event_types = [event.event_type for event in audit.events]
        assert event_types.count("request_received") == 2
        assert event_types.count("turn_completed") == 2
    finally:
        app.dependency_overrides.clear()


def test_chat_api_returns_handoff_flag() -> None:
    """模型调用 handoff_to_human 后，接口返回 handoff=true 且不再调用模型。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_h",
                        name="handoff_to_human",
                        arguments={"reason": "用户明确要求转人工"},
                    )
                ]
            )
        ]
    )
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_audit_sink] = lambda: audit
    try:
        client = TestClient(app)
        # 这句不含确定性转人工关键词，走模型 → handoff_to_human 路径
        response = client.post("/api/chat", json={"message": "请安排一个专门的人来处理我的问题"})

        assert response.status_code == 200
        body = response.json()
        assert body["reply"] == HANDOFF_FALLBACK
        assert body["handoff"] is True
        assert len(llm.calls) == 1
        assert {spec.name for spec in llm.calls[0][1]} == {
            "get_order",
            "get_logistics",
            "search_knowledge",
            "handoff_to_human",
        }
        state = _state(store, body["conversation_id"])
        assert state.status == "waiting_human"
        assert state.handoff_reason == "用户明确要求转人工"
    finally:
        app.dependency_overrides.clear()


def test_chat_api_can_query_order_with_tools() -> None:
    """接口确实把业务工具交给 Agent，模型可调用 get_order 后回复。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_o",
                        name="get_order",
                        arguments={"order_id": "1001"},
                    )
                ]
            ),
            LLMResponse(content="您的订单 1001 已发货。"),
        ]
    )
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_audit_sink] = lambda: audit
    try:
        client = TestClient(app)
        response = client.post("/api/chat", json={"message": "帮我查订单 1001"})

        assert response.status_code == 200
        body = response.json()
        assert body["reply"] == "您的订单 1001 已发货。"
        assert body["handoff"] is False

        state = _state(store, body["conversation_id"])
        tool_messages = [m for m in state.messages if m.role == "tool"]
        assert len(tool_messages) == 1
        tool_result = json.loads(tool_messages[0].content)
        assert tool_result["status"] == "已发货"
        assert any(
            event.event_type == "tool_executed"
            and event.payload == {
                "tool": "get_order",
                "success": True,
                "reason": None,
            }
            for event in audit.events
        )
    finally:
        app.dependency_overrides.clear()


def test_chat_api_runs_knowledge_search() -> None:
    """接口把 search_knowledge 交给 Agent，检索结果带来源进入历史。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_k",
                        name="search_knowledge",
                        arguments={"query": "退货运费谁承担"},
                    )
                ]
            ),
            LLMResponse(content="根据《退换货政策》，非质量问题退货运费由买家承担。"),
        ]
    )
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_audit_sink] = lambda: audit
    try:
        client = TestClient(app)
        response = client.post("/api/chat", json={"message": "退货运费谁承担？"})

        assert response.status_code == 200
        body = response.json()
        assert body["reply"] == "根据《退换货政策》，非质量问题退货运费由买家承担。"
        assert body["handoff"] is False

        state = _state(store, body["conversation_id"])
        tool_messages = [m for m in state.messages if m.role == "tool"]
        assert len(tool_messages) == 1
        tool_result = json.loads(tool_messages[0].content)
        assert tool_result["results"][0]["source"] == "退换货政策.md"
    finally:
        app.dependency_overrides.clear()


def test_chat_api_keyword_handoff_short_circuits() -> None:
    """转人工关键词命中后直接转人工，后续消息不再调用模型。"""
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    llm = FakeLLM([])  # 一旦被调用就会抛 AssertionError，接口会失败
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_audit_sink] = lambda: audit
    try:
        client = TestClient(app)
        first = client.post("/api/chat", json={"message": "我要投诉"})
        assert first.status_code == 200
        body = first.json()
        assert body["handoff"] is True
        assert body["reply"] == HANDOFF_FALLBACK
        conversation_id = body["conversation_id"]

        second = client.post(
            "/api/chat",
            json={"message": "订单 1001 到哪了", "conversation_id": conversation_id},
        )
        assert second.status_code == 200
        assert second.json()["handoff"] is True
        assert second.json()["reply"] == HANDOFF_FALLBACK
        assert second.json()["conversation_id"] == conversation_id
        assert llm.calls == []

        state = _state(store, conversation_id)
        assert state.status == "waiting_human"
        assert state.handoff_reason == "命中转人工关键词: 投诉"
        assert [m.role for m in state.messages] == [
            "system",
            "user",
            "assistant",
        ]
        assert [event.event_type for event in audit.events] == [
            "request_received",
            "handoff_triggered",
            "request_received",
            "handoff_short_circuit",
        ]
    finally:
        app.dependency_overrides.clear()


class _ConflictingStore(InMemoryConversationStore):
    """模拟读取后会话已被其他请求更新，保存时抛出并发冲突。"""

    async def save(self, state) -> None:  # type: ignore[override]
        raise ConversationConflictError(state.conversation_id)


def test_chat_api_returns_409_on_conversation_conflict() -> None:
    store = _ConflictingStore()
    audit = InMemoryAuditSink()
    llm = FakeLLM([LLMResponse(content="不应被保存")])
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_audit_sink] = lambda: audit
    try:
        client = TestClient(app)
        response = client.post("/api/chat", json={"message": "你好"})
        assert response.status_code == 409
        assert response.json() == {"detail": "会话已被其他请求更新，请重试"}
    finally:
        app.dependency_overrides.clear()
