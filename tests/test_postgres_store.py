"""PostgreSQL 集成测试：需要 Docker Compose 启动测试库，不可用时跳过。"""

import json
import os
from datetime import datetime, timedelta, timezone

import pytest
from httpx import ASGITransport, AsyncClient

from app.agent.memory import ConversationMemory, MemoryFact
from app.agent.state import ConversationState
from app.agent.store import ConversationConflictError
from app.config.settings import Settings, get_settings
from app.db.audit import PostgresAuditSink
from app.db.audit_stats import count_handoff_conversations
from app.db.conversation_store import PostgresConversationStore
from app.db.database import Database
from app.db.memory_store import PostgresMemoryStore
from app.llm.base import Message, ToolCall
from app.stats.__main__ import run_cli
from tests.fakes import FakeLLM

TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://agent:agent@localhost:5432/customer_service_test?connect_timeout=2",
)


@pytest.fixture
async def database():
    """连接测试库；不可用时跳过整个依赖它的测试。"""
    db = Database(TEST_DATABASE_URL)
    try:
        await db.open()
    except Exception as exc:  # noqa: BLE001 - 环境不可用就跳过集成测试
        await db.close()
        pytest.skip(f"PostgreSQL 测试库不可用: {exc}")
    async with db.connection() as conn:
        # TRUNCATE：清空表里的数据但保留表结构，让每个测试从干净状态开始
        await conn.execute(
            "TRUNCATE audit_events, messages, conversation_memories, conversations"
        )
    yield db
    await db.close()


async def test_postgres_store_roundtrip_and_reload(database: Database) -> None:
    """消息（含 tool_calls/工具结果）与等待人工状态能完整保存，换连接池也能读出。"""
    store = PostgresConversationStore(database)
    state = await store.get_or_create("conv-roundtrip")
    assert [m.role for m in state.messages] == ["system"]

    state.messages.extend(
        [
            Message(role="user", content="订单 1001 到哪了？"),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="get_order",
                        arguments={"order_id": "1001"},
                    )
                ],
            ),
            Message(
                role="tool",
                content='{"status": "已发货"}',
                tool_call_id="call_1",
                name="get_order",
            ),
            Message(role="assistant", content="您的订单 1001 已发货。"),
        ]
    )
    state.status = "waiting_human"
    state.handoff_reason = "用户要求转人工"
    await store.save(state)

    other_database = Database(TEST_DATABASE_URL)
    await other_database.open()
    try:
        loaded = await PostgresConversationStore(other_database).get_or_create(
            "conv-roundtrip"
        )
    finally:
        await other_database.close()

    assert loaded.status == "waiting_human"
    assert loaded.handoff_reason == "用户要求转人工"
    assert [m.role for m in loaded.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert loaded.messages[2].tool_calls[0].name == "get_order"
    assert loaded.messages[2].tool_calls[0].arguments == {"order_id": "1001"}
    assert loaded.messages[3].tool_call_id == "call_1"
    assert loaded.messages[4].content == "您的订单 1001 已发货。"
    assert loaded.version == 1


async def test_postgres_rejects_stale_conversation_save(database: Database) -> None:
    """两个请求基于同一旧版本保存时，后到者冲突且不覆盖先到者的数据。"""
    store = PostgresConversationStore(database)
    first = await store.get_or_create("conv-optimistic")
    stale = await store.get_or_create("conv-optimistic")
    assert first.version == 0
    assert stale.version == 0

    first.messages.append(Message(role="user", content="第一次修改"))
    await store.save(first)
    assert first.version == 1

    stale.messages.append(Message(role="user", content="第二次修改"))
    with pytest.raises(ConversationConflictError):
        await store.save(stale)

    loaded = await store.get_or_create("conv-optimistic")
    assert loaded.version == 1
    contents = [message.content for message in loaded.messages]
    assert len(contents) == 2
    assert contents[-1] == "第一次修改"


async def test_postgres_memory_store_roundtrip_and_upsert(database: Database) -> None:
    """长期记忆能跨连接池读取，并覆盖更新为同一会话的最新摘要与事实。"""
    await PostgresConversationStore(database).get_or_create("conv-memory")
    store = PostgresMemoryStore(database)
    assert await store.get("conv-memory") is None

    await store.save(
        ConversationMemory(
            conversation_id="conv-memory",
            summary="用户要退订单 1001",
            facts=[MemoryFact(key="订单", value="1001")],
            covered_messages=2,
        )
    )

    other_database = Database(TEST_DATABASE_URL)
    await other_database.open()
    try:
        loaded = await PostgresMemoryStore(other_database).get("conv-memory")
    finally:
        await other_database.close()

    assert loaded is not None
    assert loaded.summary == "用户要退订单 1001"
    assert loaded.facts == [MemoryFact(key="订单", value="1001")]
    assert loaded.covered_messages == 2

    await store.save(
        ConversationMemory(
            conversation_id="conv-memory",
            summary="用户要退订单 1001，并关注物流 1002",
            facts=[
                MemoryFact(key="订单", value="1001"),
                MemoryFact(key="物流", value="1002"),
            ],
            covered_messages=4,
        )
    )
    updated = await store.get("conv-memory")
    assert updated is not None
    assert updated.summary == "用户要退订单 1001，并关注物流 1002"
    assert [fact.value for fact in updated.facts] == ["1001", "1002"]
    assert updated.covered_messages == 4

    async with database.connection() as conn:
        cursor = await conn.execute(
            "SELECT COUNT(*) AS count FROM conversation_memories WHERE conversation_id = %s",
            ("conv-memory",),
        )
        row = await cursor.fetchone()
    assert row is not None
    assert row["count"] == 1


async def test_postgres_audit_sink_persists_payload(database: Database) -> None:
    sink = PostgresAuditSink(database)
    await sink.record("conv-audit", "request_received", {"message_length": 3})
    await sink.record(
        "conv-audit", "handoff_triggered", {"reason": "input_keyword"}
    )

    async with database.connection() as conn:
        # 直接查询数据库核对审计记录；%s 由参数替换，ORDER BY id 保证按写入顺序返回
        cursor = await conn.execute(
            """
            SELECT event_type, payload FROM audit_events
            WHERE conversation_id = %s ORDER BY id
            """,
            ("conv-audit",),
        )
        rows = await cursor.fetchall()

    assert [row["event_type"] for row in rows] == [
        "request_received",
        "handoff_triggered",
    ]
    assert rows[0]["payload"] == {"message_length": 3}


async def test_handoff_rate_query_windows_and_dedupes(
    database: Database, capsys: pytest.CaptureFixture[str]
) -> None:
    """转人工率按会话去重，且分子分母都只统计窗口内的对应事件。"""
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    since = base + timedelta(hours=1)
    until = base + timedelta(hours=3)
    events = [
        ("conv-a", "request_received", base + timedelta(hours=2)),
        ("conv-a", "request_received", base + timedelta(hours=2, minutes=1)),
        ("conv-a", "handoff_triggered", base + timedelta(hours=2, minutes=2)),
        ("conv-b", "request_received", base + timedelta(hours=2)),
        ("conv-c", "handoff_triggered", base + timedelta(hours=2)),
        ("conv-d", "request_received", base),
        ("conv-d", "handoff_triggered", base + timedelta(hours=2)),
        ("conv-e", "request_received", base + timedelta(hours=2)),
        ("conv-e", "handoff_triggered", base),
        ("conv-f", "request_received", base + timedelta(hours=2)),
        ("conv-f", "handoff_triggered", until),
    ]
    async with database.connection() as conn:
        for conversation_id, event_type, created_at in events:
            await conn.execute(
                """
                INSERT INTO audit_events (conversation_id, event_type, created_at)
                VALUES (%s, %s, %s)
                """,
                (conversation_id, event_type, created_at),
            )

    counts = await count_handoff_conversations(database, since=since, until=until)
    assert counts.eligible_conversations == 4  # conv-a/b/e/f
    assert counts.handoff_conversations == 1  # 仅 conv-a 在窗口内同时满足条件

    all_counts = await count_handoff_conversations(database)
    assert all_counts.eligible_conversations == 5  # 不含只有 handoff 的 conv-c
    assert all_counts.handoff_conversations == 4  # conv-a/d/e/f

    code = await run_cli(
        [
            "handoff",
            "--since",
            since.isoformat(),
            "--until",
            until.isoformat(),
        ],
        settings=Settings(database_url=TEST_DATABASE_URL),
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["eligible_conversations"] == 4
    assert payload["handoff_conversations"] == 1
    assert payload["handoff_rate"] == 0.25
    assert payload["since"] is not None
    assert payload["until"] is not None


async def test_chat_api_uses_postgres_store_and_audit(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """配置 DATABASE_URL 后，/api/chat 通过 lifespan 使用 PostgreSQL 存储与审计。"""
    from app.api.deps import get_llm_client
    from app.main import create_app

    monkeypatch.setenv("DATABASE_URL", TEST_DATABASE_URL)
    get_settings.cache_clear()
    app = create_app()
    llm = FakeLLM([])  # 只走关键词转人工路径，模型不应被调用
    app.dependency_overrides[get_llm_client] = lambda: llm
    try:
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                first = await client.post("/api/chat", json={"message": "我要投诉"})
                assert first.status_code == 200
                first_body = first.json()
                assert first_body["handoff"] is True

                second = await client.post(
                    "/api/chat",
                    json={
                        "message": "订单 1001 到哪了",
                        "conversation_id": first_body["conversation_id"],
                    },
                )
                assert second.status_code == 200
                assert second.json()["handoff"] is True
                assert second.json()["conversation_id"] == first_body["conversation_id"]
                assert llm.calls == []
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()

    state = await PostgresConversationStore(database).get_or_create(
        first_body["conversation_id"]
    )
    assert state.status == "waiting_human"
    assert state.handoff_reason == "命中转人工关键词: 投诉"
    async with database.connection() as conn:
        # 直接查 audit_events 表，核对 API 请求是否真的把事件写进了数据库
        cursor = await conn.execute(
            """
            SELECT event_type FROM audit_events
            WHERE conversation_id = %s ORDER BY id
            """,
            (first_body["conversation_id"],),
        )
        events = [row["event_type"] for row in await cursor.fetchall()]
    assert events == [
        "request_received",
        "handoff_triggered",
        "request_received",
        "handoff_short_circuit",
    ]
