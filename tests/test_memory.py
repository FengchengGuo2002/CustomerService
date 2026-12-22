"""会话级长期记忆测试：摘要清洗、窗口注入、持久化、跨实例复用与失败降级。"""

import json

import pytest

from app.agent.audit import InMemoryAuditSink
from app.agent.context import build_context_window
from app.agent.memory import (
    ConversationMemory,
    InMemoryMemoryStore,
    MemoryFact,
    MemorySummaryError,
    summarize_memory,
)
from app.agent.service import ConversationService
from app.agent.store import ConversationConflictError, InMemoryConversationStore
from app.llm.base import LLMResponse, Message, ToolSpec
from tests.fakes import FakeLLM


def _json_response(payload: dict) -> LLMResponse:
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


def _turn(index: int, *, length: int = 2) -> list[Message]:
    return [
        Message(role="user", content=f"问题{index}".ljust(length, "x")),
        Message(role="assistant", content=f"回答{index}".ljust(length, "x")),
    ]


async def test_summarize_memory_masks_truncates_and_deduplicates() -> None:
    llm = FakeLLM(
        [
            _json_response(
                {
                    "summary": "用户要退订单 1001，手机号 13812345678",
                    "facts": [
                        {
                            "key": "订单",
                            "value": "订单 1001 已申请退款，手机号 13812345678",
                        },
                        {"key": "订单", "value": "重复"},
                        {"key": "", "value": "空键"},
                        {"key": "偏好", "value": "x" * 300},
                        {"key": "第三条", "value": "超过上限"},
                    ],
                }
            )
        ]
    )

    memory = await summarize_memory(
        llm=llm,
        conversation_id="conv-1",
        messages=[
            Message(role="user", content="我的手机号是 13812345678"),
            Message(role="assistant", content="收到，我来处理。"),
        ],
        existing=None,
        covered_messages=2,
        summary_max_chars=50,
        max_facts=2,
        fact_value_max_chars=20,
    )

    assert memory.conversation_id == "conv-1"
    assert memory.covered_messages == 2
    assert memory.summary.startswith("用户要退订单 1001")
    assert len(memory.summary) <= 50
    assert "13812345678" not in memory.summary
    assert "138****5678" in memory.summary
    assert [fact.key for fact in memory.facts] == ["订单", "偏好"]
    assert len(memory.facts[0].value) <= 20
    assert "13812345678" not in memory.facts[0].value
    assert len(memory.facts[1].value) <= 20

    prompt_messages, prompt_tools = llm.calls[0]
    assert prompt_tools == []
    assert [message.role for message in prompt_messages] == ["system", "user"]
    user_prompt = prompt_messages[1].content
    assert "138****5678" in user_prompt
    assert "13812345678" not in user_prompt


async def test_summarize_memory_rejects_invalid_model_output() -> None:
    llm = FakeLLM([LLMResponse(content="这不是 JSON")])
    with pytest.raises(MemorySummaryError):
        await summarize_memory(
            llm=llm,
            conversation_id="conv-1",
            messages=[Message(role="user", content="你好")],
            existing=None,
            covered_messages=1,
        )

    empty_llm = FakeLLM([_json_response({"summary": "  "})])
    with pytest.raises(MemorySummaryError):
        await summarize_memory(
            llm=empty_llm,
            conversation_id="conv-1",
            messages=[Message(role="user", content="你好")],
            existing=None,
            covered_messages=1,
        )

    with pytest.raises(ValueError):
        await summarize_memory(
            llm=FakeLLM([]),
            conversation_id="conv-1",
            messages=[],
            existing=None,
            covered_messages=0,
        )


def test_context_window_injects_memory_and_skips_covered_prefix() -> None:
    messages = [Message(role="system", content="系统提示")]
    for index in range(1, 6):
        messages.extend(_turn(index))
    memory = ConversationMemory(
        conversation_id="conv-1",
        summary="用户之前问过退款",
        facts=[MemoryFact(key="订单", value="1001")],
        covered_messages=2,
    )

    window = build_context_window(
        messages,
        max_messages=6,
        max_chars=100000,
        memory=memory,
    )

    assert window.memory_injected is True
    assert window.covered_messages == 2
    assert window.dropped_messages == 6
    assert window.messages[0].content == "系统提示"
    assert window.messages[1].role == "system"
    assert "用户之前问过退款" in window.messages[1].content
    assert "订单：1001" in window.messages[1].content
    assert "可能已过期" in window.messages[1].content
    contents = [message.content for message in window.messages]
    assert "问题1" not in contents
    assert "问题2" not in contents
    assert "问题3" not in contents
    assert "问题4" in contents
    assert "问题5" in contents


async def test_service_persists_memory_and_reuses_it_across_instances() -> None:
    store = InMemoryConversationStore()
    memory_store = InMemoryMemoryStore()
    llm = FakeLLM(
        [
            LLMResponse(content="记下了"),
            LLMResponse(content="收到"),
            _json_response(
                {
                    "summary": "用户提到订单 1001",
                    "facts": [{"key": "订单", "value": "1001"}],
                }
            ),
            LLMResponse(content="好的"),
            _json_response(
                {
                    "summary": "用户提到订单 1001 和 1002",
                    "facts": [{"key": "订单", "value": "1002"}],
                }
            ),
        ]
    )
    service = ConversationService(
        store=store,
        audit=InMemoryAuditSink(),
        tools={},
        context_max_messages=2,
        context_max_chars=10000,
        memory_store=memory_store,
    )

    first = await service.handle_message(
        llm=llm, user_message="我叫小明，订单 1001", conversation_id="conv-memory"
    )
    second = await service.handle_message(
        llm=llm, user_message="订单 1002", conversation_id="conv-memory"
    )
    assert first.reply == "记下了"
    assert second.reply == "收到"

    saved = await memory_store.get("conv-memory")
    assert saved is not None
    assert saved.covered_messages == 2
    assert saved.summary == "用户提到订单 1001"
    assert [fact.key for fact in saved.facts] == ["订单"]

    other_service = ConversationService(
        store=store,
        audit=InMemoryAuditSink(),
        tools={},
        context_max_messages=2,
        context_max_chars=10000,
        memory_store=memory_store,
    )
    third = await other_service.handle_message(
        llm=llm, user_message="继续查订单", conversation_id="conv-memory"
    )
    assert third.reply == "好的"

    third_call_messages, third_call_tools = llm.calls[3]
    assert third_call_tools == []
    assert [message.role for message in third_call_messages] == [
        "system",
        "system",
        "user",
    ]
    injected = third_call_messages[1].content
    assert "用户提到订单 1001" in injected
    assert "订单：1001" in injected
    assert "我叫小明" not in injected
    assert "订单 1002" not in injected

    updated = await memory_store.get("conv-memory")
    assert updated is not None
    assert updated.covered_messages == 4
    assert updated.summary == "用户提到订单 1001 和 1002"
    assert [fact.value for fact in updated.facts] == ["1002"]

    state = await store.get_or_create("conv-memory")
    assert [message.role for message in state.messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]


async def test_summary_failure_does_not_break_reply_or_save_memory() -> None:
    memory_store = InMemoryMemoryStore()
    service = ConversationService(
        store=InMemoryConversationStore(),
        audit=InMemoryAuditSink(),
        tools={},
        context_max_messages=2,
        context_max_chars=10000,
        memory_store=memory_store,
    )
    llm = FakeLLM(
        [
            LLMResponse(content="记下了"),
            LLMResponse(content="收到"),
            LLMResponse(content="模型返回了非 JSON"),
        ]
    )

    first = await service.handle_message(
        llm=llm, user_message="第一轮问题", conversation_id="conv-fail"
    )
    second = await service.handle_message(
        llm=llm, user_message="第二轮问题", conversation_id="conv-fail"
    )

    assert first.reply == "记下了"
    assert second.reply == "收到"
    assert second.handoff is False
    assert await memory_store.get("conv-fail") is None


async def test_keyword_handoff_does_not_summarize_memory() -> None:
    memory_store = InMemoryMemoryStore()
    service = ConversationService(
        store=InMemoryConversationStore(),
        audit=InMemoryAuditSink(),
        tools={},
        memory_store=memory_store,
    )
    llm = FakeLLM([])

    result = await service.handle_message(
        llm=llm, user_message="我要投诉", conversation_id="conv-handoff"
    )

    assert result.handoff is True
    assert llm.calls == []
    assert await memory_store.get("conv-handoff") is None


async def test_in_memory_memory_store_returns_deep_copy() -> None:
    store = InMemoryMemoryStore()
    memory = ConversationMemory(
        conversation_id="conv-copy",
        summary="摘要",
        facts=[MemoryFact(key="订单", value="1001")],
    )
    await store.save(memory)
    memory.facts.append(MemoryFact(key="新增", value="值"))

    loaded = await store.get("conv-copy")
    assert loaded is not None
    assert [fact.key for fact in loaded.facts] == ["订单"]

    loaded.facts.append(MemoryFact(key="外部修改", value="值"))
    loaded_again = await store.get("conv-copy")
    assert loaded_again is not None
    assert [fact.key for fact in loaded_again.facts] == ["订单"]


class _ConflictTriggeringLLM(FakeLLM):
    """在模型调用期间模拟另一个请求先保存，使本轮保存命中旧版本号。"""

    def __init__(self, store: InMemoryConversationStore, conversation_id: str) -> None:
        super().__init__([LLMResponse(content="回复")])
        self._store = store
        self._conversation_id = conversation_id

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        rival = await self._store.get_or_create(self._conversation_id)
        rival.messages.append(Message(role="user", content="并发请求"))
        await self._store.save(rival)
        return await super().complete(messages, tools)


async def test_conversation_conflict_does_not_update_memory() -> None:
    store = InMemoryConversationStore()
    conversation_id = "conv-conflict"
    state = await store.get_or_create(conversation_id)
    state.messages = [
        Message(role="system", content="系统提示"),
        *_turn(1),
        *_turn(2),
        *_turn(3),
    ]
    await store.save(state)

    memory_store = InMemoryMemoryStore()
    original = ConversationMemory(
        conversation_id=conversation_id,
        summary="旧记忆",
        facts=[MemoryFact(key="订单", value="1001")],
    )
    await memory_store.save(original)

    service = ConversationService(
        store=store,
        audit=InMemoryAuditSink(),
        tools={},
        memory_store=memory_store,
        context_max_messages=3,
        context_max_chars=100000,
    )
    llm = _ConflictTriggeringLLM(store, conversation_id)

    with pytest.raises(ConversationConflictError):
        await service.handle_message(
            llm=llm, user_message="新问题", conversation_id=conversation_id
        )

    # 冲突请求在保存消息阶段就失败，不会进入摘要更新，也不会覆盖他人消息
    memory = await memory_store.get(conversation_id)
    assert memory == original
    saved = await store.get_or_create(conversation_id)
    assert saved.version == 2
    assert saved.messages[-1].content == "并发请求"
