"""Agent 循环的单元测试：用 FakeLLM 覆盖文本回复、工具调用、兜底等场景。"""

import asyncio
import json

from app.agent.loop import (
    EMPTY_KNOWLEDGE_REASON,
    HANDOFF_FALLBACK,
    run_agent,
)
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import ConversationState
from app.llm.base import LLMResponse, ToolCall, ToolSpec
from app.tools.base import Tool
from app.tools.registry import DEFAULT_TOOLS
from tests.fakes import FakeLLM


async def test_agent_returns_text_reply() -> None:
    """模型直接返回文本时应正常结束，且历史只包含 user + assistant 两条。"""
    llm = FakeLLM([LLMResponse(content="您好，请问有什么可以帮您？")])
    state = ConversationState(conversation_id="c1")

    result = await run_agent(llm=llm, state=state, user_message="你好")

    assert result.stop_reason == "completed"
    assert result.content == "您好，请问有什么可以帮您？"
    assert [m.role for m in state.messages] == ["user", "assistant"]


async def test_agent_executes_tool_and_replies() -> None:
    """模型先要求调用工具、拿到结果后再回复文本时，应完整执行并正确记录历史。"""
    received: list[dict] = []

    async def handler(args: dict) -> str:
        received.append(args)
        return json.dumps({"status": "已发货"}, ensure_ascii=False)

    tool = Tool(
        spec=ToolSpec(
            name="get_order",
            description="查询订单",
            parameters={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        ),
        handler=handler,
    )
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="call_1", name="get_order", arguments={"order_id": "123"})
                ]
            ),
            LLMResponse(content="您的订单已发货。"),
        ]
    )
    state = ConversationState(conversation_id="c2")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="帮我查订单123",
        tools={"get_order": tool},
    )

    assert result.stop_reason == "completed"
    assert result.content == "您的订单已发货。"
    assert received == [{"order_id": "123"}]
    assert [m.role for m in state.messages] == ["user", "assistant", "tool", "assistant"]
    assert state.messages[2].tool_call_id == "call_1"
    assert state.messages[2].content == json.dumps({"status": "已发货"}, ensure_ascii=False)


async def test_agent_max_steps_handoff() -> None:
    """模型一直要求调用工具时，步数耗尽应转人工，避免死循环。"""
    calls: list[dict] = []

    async def handler(args: dict) -> str:
        calls.append(args)
        return "{}"

    tool = Tool(
        spec=ToolSpec(name="get_order", description="查询订单"),
        handler=handler,
    )
    llm = FakeLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id=f"call_{i}", name="get_order")])
            for i in range(2)
        ]
    )
    state = ConversationState(conversation_id="c3")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="一直查订单",
        tools={"get_order": tool},
        max_steps=2,
    )

    assert result.stop_reason == "max_steps"
    assert result.content == HANDOFF_FALLBACK
    assert result.handoff_reason == "达到最大步数限制"
    assert len(calls) == 2


async def test_unknown_tool_returns_error_to_model() -> None:
    """模型调用了未注册的工具时，应把错误信息作为工具结果回传，而不是抛异常。"""
    llm = FakeLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="call_x", name="not_exist")]),
            LLMResponse(content="抱歉，我无法处理这个请求。"),
        ]
    )
    state = ConversationState(conversation_id="c4")

    result = await run_agent(llm=llm, state=state, user_message="测试未知工具")

    assert result.content == "抱歉，我无法处理这个请求。"
    assert result.stop_reason == "completed"
    assert result.tool_events == [
        {"tool": "not_exist", "success": False, "reason": "unknown_tool"}
    ]
    assert "未知工具" in state.messages[2].content


async def test_two_consecutive_tool_failures_force_handoff() -> None:
    """连续两个工具调用失败后应直接转人工，不再请求模型。"""
    async def failing(args: dict) -> str:
        raise RuntimeError("下游超时")

    tool = Tool(
        spec=ToolSpec(name="get_order", description="查询订单"),
        handler=failing,
    )
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="call_1", name="get_order"),
                    ToolCall(id="call_2", name="get_order"),
                ]
            )
        ]
    )
    state = ConversationState(conversation_id="c4b")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="查订单",
        tools={"get_order": tool},
    )

    assert result.stop_reason == "handoff"
    assert result.handoff_reason == "工具连续执行失败"
    assert [event["reason"] for event in result.tool_events] == [
        "exception",
        "exception",
    ]
    assert len(llm.calls) == 1
    assert state.messages[-1].content == HANDOFF_FALLBACK


async def test_tool_timeout_counts_as_failure() -> None:
    """工具超时按失败处理，超时文本回传给模型。"""
    async def slow(args: dict) -> str:
        await asyncio.sleep(1)
        return "{}"

    tool = Tool(
        spec=ToolSpec(name="slow_tool", description="慢工具"),
        handler=slow,
    )
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="call_s", name="slow_tool")]
            ),
            LLMResponse(content="换个方式回答"),
        ]
    )
    state = ConversationState(conversation_id="c4c")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="测试超时",
        tools={"slow_tool": tool},
        tool_timeout_seconds=0.01,
    )

    assert result.stop_reason == "completed"
    assert result.tool_events == [
        {"tool": "slow_tool", "success": False, "reason": "timeout"}
    ]
    assert "工具执行超时" in state.messages[2].content


async def test_handoff_tool_ends_turn_immediately() -> None:
    """调用转人工工具后应立即返回转人工提示，不再进行下一次模型调用。"""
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
            ),
        ]
    )
    state = ConversationState(conversation_id="c5")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="请安排人工处理",
        tools=DEFAULT_TOOLS,
    )

    assert result.stop_reason == "handoff"
    assert result.handoff_reason == "用户明确要求转人工"
    assert result.content == HANDOFF_FALLBACK
    assert len(llm.calls) == 1
    assert [m.role for m in state.messages] == ["user", "assistant", "tool", "assistant"]
    assert state.messages[-1].content == HANDOFF_FALLBACK


async def test_empty_knowledge_search_forces_handoff() -> None:
    """知识检索无结果时强制转人工，不让模型无依据作答。"""
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_k",
                        name="search_knowledge",
                        arguments={"query": "zzzzqqqq"},
                    )
                ]
            )
        ]
    )
    state = ConversationState(conversation_id="c5b")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="zzzzqqqq 怎么办？",
        tools=DEFAULT_TOOLS,
    )

    assert result.stop_reason == "handoff"
    assert result.handoff_reason == EMPTY_KNOWLEDGE_REASON
    assert result.content == HANDOFF_FALLBACK
    assert len(llm.calls) == 1
    payload = json.loads(state.messages[2].content)
    assert payload["results"] == []


async def test_agent_uses_search_knowledge_tool() -> None:
    """模型调用 search_knowledge 后，带来源的结果进入历史，再继续文本回复。"""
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
    state = ConversationState(conversation_id="c6")

    result = await run_agent(
        llm=llm,
        state=state,
        user_message="退货运费谁承担？",
        tools=DEFAULT_TOOLS,
    )

    assert result.stop_reason == "completed"
    assert "退换货政策" in result.content
    assert [m.role for m in state.messages] == ["user", "assistant", "tool", "assistant"]
    payload = json.loads(state.messages[2].content)
    assert payload["results"][0]["source"] == "退换货政策.md"


def test_system_prompt_requires_knowledge_search_and_citation() -> None:
    """系统提示词要求政策问题先检索、注明来源，并规定无结果时如实告知。"""
    assert "search_knowledge" in SYSTEM_PROMPT
    assert "注明来源" in SYSTEM_PROMPT
    assert "没有找到" in SYSTEM_PROMPT
