"""上下文窗口测试：预算裁剪、工具消息完整性、当前轮保留与接入验证。"""

import logging

import pytest

from app.agent.audit import InMemoryAuditSink
from app.agent.context import (
    CONTEXT_MAX_CHARS_DEFAULT,
    CONTEXT_MAX_MESSAGES_DEFAULT,
    build_context_window,
    count_message_chars,
)
from app.agent.loop import run_agent
from app.agent.service import ConversationService
from app.agent.state import ConversationState
from app.agent.store import ConversationConflictError, InMemoryConversationStore
from app.llm.base import LLMResponse, Message, ToolCall
from tests.fakes import FakeLLM

SYSTEM = Message(role="system", content="系统提示")


def _user(content: str) -> Message:
    return Message(role="user", content=content)


def _assistant(content: str) -> Message:
    return Message(role="assistant", content=content)


def _turn(index: int) -> list[Message]:
    return [_user(f"问题{index}"), _assistant(f"回答{index}")]


def test_no_trim_within_budget() -> None:
    messages = [SYSTEM, *_turn(1), *_turn(2)]
    window = build_context_window(
        messages,
        max_messages=CONTEXT_MAX_MESSAGES_DEFAULT,
        max_chars=CONTEXT_MAX_CHARS_DEFAULT,
    )

    assert window.messages == messages
    assert window.original_messages == window.retained_messages == 5
    assert window.dropped_messages == 0
    assert window.dropped_turns == 0
    assert window.over_budget is False
    assert window.trimmed is False


def test_drops_oldest_turns_by_message_budget() -> None:
    messages = [SYSTEM, *_turn(1), *_turn(2), *_turn(3)]
    window = build_context_window(messages, max_messages=5, max_chars=100000)

    assert [m.content for m in window.messages] == [
        "系统提示",
        "问题2",
        "回答2",
        "问题3",
        "回答3",
    ]
    assert window.dropped_turns == 1
    assert window.dropped_messages == 2
    assert window.over_budget is False
    assert window.trimmed is True
    assert window.retained_chars == sum(
        count_message_chars(m) for m in window.messages
    )


def test_drops_oldest_turns_by_char_budget() -> None:
    old_turn = [_user("旧" * 1000), _assistant("旧答" * 1000)]
    recent_turn = _turn(2)
    current_turn = [_user("当前问题")]
    messages = [SYSTEM, *old_turn, *recent_turn, *current_turn]
    budget = (
        sum(count_message_chars(m) for m in [SYSTEM, *recent_turn, *current_turn]) + 2
    )

    window = build_context_window(messages, max_messages=100, max_chars=budget)

    assert [m.content for m in window.messages] == [
        "系统提示",
        "问题2",
        "回答2",
        "当前问题",
    ]
    assert window.dropped_turns == 1
    assert window.retained_chars <= budget


def test_tool_call_turn_is_dropped_as_a_whole() -> None:
    messages = [
        SYSTEM,
        _user("旧问题"),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="call_old", name="get_order", arguments={"order_id": "1001"})
            ],
        ),
        Message(
            role="tool",
            content="旧工具结果",
            tool_call_id="call_old",
            name="get_order",
        ),
        _assistant("旧回答"),
        _user("新问题"),
    ]

    window = build_context_window(messages, max_messages=4, max_chars=100000)

    assert [m.content for m in window.messages] == ["系统提示", "新问题"]
    assert all(m.role != "tool" for m in window.messages)
    assert all(m.role != "assistant" for m in window.messages)
    assert window.dropped_turns == 1


def test_tool_call_turn_is_kept_with_its_tool_results() -> None:
    messages = [
        SYSTEM,
        _user("旧问题"),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="call_old", name="get_order", arguments={"order_id": "1001"})
            ],
        ),
        Message(
            role="tool",
            content="旧工具结果",
            tool_call_id="call_old",
            name="get_order",
        ),
        _assistant("旧回答"),
        _user("新问题"),
    ]

    window = build_context_window(messages, max_messages=6, max_chars=100000)

    assert [m.role for m in window.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assistant = window.messages[2]
    assert assistant.tool_calls[0].id == "call_old"
    assert window.messages[3].tool_call_id == "call_old"


def test_current_turn_kept_when_over_message_budget() -> None:
    messages = [SYSTEM, *_turn(1), _user("当前问题"), _assistant("当前回答")]
    window = build_context_window(messages, max_messages=2, max_chars=100000)

    assert [m.content for m in window.messages] == [
        "系统提示",
        "当前问题",
        "当前回答",
    ]
    assert window.retained_messages == 3
    assert window.over_budget is True
    assert window.dropped_turns == 1


def test_current_turn_kept_when_over_char_budget() -> None:
    messages = [SYSTEM, *_turn(1), _user("很长的当前问题" * 100)]
    window = build_context_window(messages, max_messages=20, max_chars=50)

    assert [m.content for m in window.messages] == [
        "系统提示",
        "很长的当前问题" * 100,
    ]
    assert window.over_budget is True
    assert window.dropped_turns == 1
    assert window.retained_chars > 50


def test_source_messages_are_not_mutated() -> None:
    messages = [SYSTEM, *_turn(1), *_turn(2), *_turn(3)]
    snapshot = list(messages)
    window = build_context_window(messages, max_messages=4, max_chars=100000)

    assert messages == snapshot
    assert window.messages is not messages
    assert len(window.messages) < len(messages)


async def test_run_agent_uses_trimmed_context_and_keeps_full_state(
    caplog,
) -> None:
    state = ConversationState(
        conversation_id="c-context",
        messages=[Message(role="system", content="系统提示"), *_turn(1), *_turn(2)],
    )
    llm = FakeLLM([LLMResponse(content="新回答")])
    caplog.set_level(logging.INFO, logger="app")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="新问题",
        context_max_messages=4,
        context_max_chars=100000,
    )

    assert result.content == "新回答"
    assert [m.role for m in llm.calls[0][0]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert [m.content for m in llm.calls[0][0]] == [
        "系统提示",
        "问题2",
        "回答2",
        "新问题",
    ]
    assert len(state.messages) == 7
    assert state.messages[-1].content == "新回答"
    trimmed_logs = [
        record for record in caplog.records if record.getMessage() == "context_trimmed"
    ]
    assert len(trimmed_logs) == 1
    assert getattr(trimmed_logs[0], "dropped_turns") == 1


async def test_service_passes_context_budget_and_saves_full_history() -> None:
    store = InMemoryConversationStore()
    audit = InMemoryAuditSink()
    state = await store.get_or_create("c-service")
    state.messages = [Message(role="system", content="系统提示"), *_turn(1), *_turn(2)]
    await store.save(state)
    llm = FakeLLM([LLMResponse(content="收到")])
    service = ConversationService(
        store=store,
        audit=audit,
        tools={},
        context_max_messages=4,
        context_max_chars=100000,
    )

    result = await service.handle_message(
        llm=llm,
        user_message="新问题",
        conversation_id="c-service",
    )

    assert [m.content for m in llm.calls[0][0]] == [
        "系统提示",
        "问题2",
        "回答2",
        "新问题",
    ]
    saved = await store.get_or_create("c-service")
    assert len(saved.messages) == 7
    assert saved.messages[-1].content == result.reply == "收到"


async def test_in_memory_store_optimistic_version_and_stale_conflict() -> None:
    store = InMemoryConversationStore()
    first = await store.get_or_create("c-optimistic")
    stale = await store.get_or_create("c-optimistic")
    assert first.version == 0
    assert stale.version == 0

    first.messages.append(_user("第一次修改"))
    await store.save(first)
    assert first.version == 1

    # 基于旧版本的后到保存必须失败，不能覆盖先到者的消息
    stale.messages.append(_user("第二次修改"))
    with pytest.raises(ConversationConflictError):
        await store.save(stale)

    current = await store.get_or_create("c-optimistic")
    assert current.version == 1
    assert len(current.messages) == 2
    assert current.messages[0].role == "system"
    assert current.messages[1].content == "第一次修改"


async def test_in_memory_store_returns_independent_copies() -> None:
    store = InMemoryConversationStore()
    state = await store.get_or_create("c-copy")
    state.messages.append(_user("本地未保存修改"))
    loaded = await store.get_or_create("c-copy")
    assert len(loaded.messages) == 1
    assert loaded.messages[0].role == "system"
