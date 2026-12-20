"""Agent 主循环：调用模型 → 执行工具 → 再调用模型 → 直到得到最终回复。"""

import asyncio
import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent.context import (
    CONTEXT_MAX_CHARS_DEFAULT,
    CONTEXT_MAX_MESSAGES_DEFAULT,
    build_context_window,
)
from app.agent.memory import ConversationMemory
from app.agent.state import ConversationState
from app.llm.base import LLMClient, Message, ToolCall
from app.tools.base import Tool, error_json

# 单轮用户消息最多允许的模型调用次数，防止工具调用死循环
MAX_STEPS_DEFAULT = 6
# 单次工具调用默认超时时间（秒）
TOOL_TIMEOUT_SECONDS = 5.0
# 连续失败达到该次数后强制转人工
CONSECUTIVE_TOOL_FAILURES_LIMIT = 2
# 触发转人工后返回给用户的固定提示
HANDOFF_FALLBACK = "已为您转接人工客服，请稍候。"
# 知识检索空结果时的转人工原因
EMPTY_KNOWLEDGE_REASON = "知识检索无结果"
# 使用标准库 logging（logger 名称与观测日志一致），不反向依赖 observability 模块
logger = logging.getLogger("app")


class AgentResult(BaseModel):
    """Agent 处理一次用户消息后的结果。"""

    content: str
    stop_reason: Literal["completed", "max_steps", "handoff"]
    handoff_reason: str | None = None
    tool_events: list[dict[str, Any]] = Field(default_factory=list)


async def run_agent(
    *,
    llm: LLMClient,
    state: ConversationState,
    user_message: str,
    tools: dict[str, Tool] | None = None,
    max_steps: int = MAX_STEPS_DEFAULT,
    tool_timeout_seconds: float = TOOL_TIMEOUT_SECONDS,
    context_max_messages: int = CONTEXT_MAX_MESSAGES_DEFAULT,
    context_max_chars: int = CONTEXT_MAX_CHARS_DEFAULT,
    memory: ConversationMemory | None = None,
) -> AgentResult:
    """执行 Agent 循环，处理一条用户消息。"""
    tools = tools or {}
    state.messages.append(Message(role="user", content=user_message))
    tool_events: list[dict[str, Any]] = []
    consecutive_failures = 0

    for _ in range(max_steps):
        window = build_context_window(
            state.messages,
            max_messages=context_max_messages,
            max_chars=context_max_chars,
            memory=memory,
        )
        if window.trimmed:
            logger.info(
                "context_trimmed",
                extra={
                    "conversation_id": state.conversation_id,
                    "original_messages": window.original_messages,
                    "retained_messages": window.retained_messages,
                    "dropped_messages": window.dropped_messages,
                    "dropped_turns": window.dropped_turns,
                    "original_chars": window.original_chars,
                    "retained_chars": window.retained_chars,
                    "context_max_messages": context_max_messages,
                    "context_max_chars": context_max_chars,
                    "over_budget": window.over_budget,
                    "covered_messages": window.covered_messages,
                    "memory_injected": window.memory_injected,
                },
            )
        response = await llm.complete(
            window.messages, [tool.spec for tool in tools.values()]
        )
        state.messages.append(
            Message(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
        )
        if not response.tool_calls:
            return AgentResult(
                content=response.content,
                stop_reason="completed",
                tool_events=tool_events,
            )

        for call in response.tool_calls:
            tool = tools.get(call.name)
            result_text, success, reason = await _execute_tool(
                tool, call, tool_timeout_seconds
            )
            state.messages.append(
                Message(
                    role="tool",
                    content=result_text,
                    tool_call_id=call.id,
                    name=call.name,
                )
            )
            tool_events.append(
                {"tool": call.name, "success": success, "reason": reason}
            )

            # 1. 显式转人工工具成功 → 立即转人工
            if success and tool is not None and tool.terminal:
                return _handoff(state, _handoff_reason(call), "handoff", tool_events)

            # 2. 知识检索为空 → 强制转人工（不让模型无依据作答）
            if success and _is_empty_search_result(call.name, result_text):
                return _handoff(
                    state, EMPTY_KNOWLEDGE_REASON, "handoff", tool_events
                )

            # 3. 连续工具失败达到上限 → 强制转人工
            if success:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= CONSECUTIVE_TOOL_FAILURES_LIMIT:
                    return _handoff(
                        state,
                        "工具连续执行失败",
                        "handoff",
                        tool_events,
                    )

    # 步数耗尽也不能直接说“无法回答”，统一转人工兜底
    return _handoff(state, "达到最大步数限制", "max_steps", tool_events)


def _handoff(
    state: ConversationState,
    reason: str,
    stop_reason: Literal["max_steps", "handoff"],
    tool_events: list[dict[str, Any]],
) -> AgentResult:
    """写入转人工兜底回复并构造结果。"""
    state.messages.append(Message(role="assistant", content=HANDOFF_FALLBACK))
    return AgentResult(
        content=HANDOFF_FALLBACK,
        stop_reason=stop_reason,
        handoff_reason=reason,
        tool_events=tool_events,
    )


def _handoff_reason(call: ToolCall) -> str:
    """从转人工工具参数中取出原因，缺失时使用默认描述。"""
    arguments = call.arguments if isinstance(call.arguments, dict) else {}
    reason = arguments.get("reason")
    if isinstance(reason, str) and reason.strip():
        return reason.strip()
    return "用户要求转人工"


def _is_empty_search_result(tool_name: str, result_text: str) -> bool:
    """判断 search_knowledge 是否返回了空的 results 数组。"""
    if tool_name != "search_knowledge":
        return False
    try:
        data = json.loads(result_text)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(data, dict) and data.get("results") == []


async def _execute_tool(
    tool: Tool | None,
    call: ToolCall,
    timeout_seconds: float,
) -> tuple[str, bool, str | None]:
    """执行单个工具，返回 (结果文本, 是否成功, 失败原因)。"""
    if tool is None:
        return error_json(f"未知工具: {call.name}"), False, "unknown_tool"
    try:
        result = await asyncio.wait_for(
            tool.handler(call.arguments), timeout=timeout_seconds
        )
    except TimeoutError:
        return error_json(f"工具执行超时: {call.name}"), False, "timeout"
    except Exception as exc:  # noqa: BLE001 - 工具失败回传给模型，避免中断整个会话
        return error_json(f"工具执行失败: {exc}"), False, "exception"

    success, reason = _check_tool_error(result)
    return result, success, reason


def _check_tool_error(result: str) -> tuple[bool, str | None]:
    """handlers 约定失败时返回带 error 字段的 JSON。"""
    try:
        data = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return True, None
    if isinstance(data, dict) and "error" in data:
        return False, "tool_error"
    return True, None
