"""业务编排层：把会话、护栏、Agent 循环、持久化与审计串成一个用例。"""

import logging

from pydantic import BaseModel

from app.agent.audit import AuditSink
from app.agent.context import (
    CONTEXT_MAX_CHARS_DEFAULT,
    CONTEXT_MAX_MESSAGES_DEFAULT,
    build_context_window,
    non_system_messages,
)
from app.agent.guardrails import (
    INPUT_BLOCKED_REFUSAL,
    INPUT_TOO_LONG_REFUSAL,
    contains_prompt_injection,
    mask_pii,
    matched_handoff_keyword,
)
from app.agent.loop import (
    HANDOFF_FALLBACK,
    MAX_STEPS_DEFAULT,
    TOOL_TIMEOUT_SECONDS,
    run_agent,
)
from app.agent.memory import (
    CONTEXT_MEMORY_MAX_FACTS_DEFAULT,
    CONTEXT_MEMORY_MAX_VALUE_CHARS_DEFAULT,
    CONTEXT_SUMMARY_MAX_CHARS_DEFAULT,
    ConversationMemory,
    MemoryStore,
    summarize_memory,
)
from app.agent.store import ConversationStore
from app.agent.state import ConversationState
from app.llm.base import LLMClient, LLMError, Message
from app.tools.base import Tool

# 模型调用失败（重试耗尽或不可重试）时的状态原因与审计原因
LLM_UNAVAILABLE_REASON = "模型服务暂时不可用"
LLM_UNAVAILABLE_AUDIT_REASON = "llm_unavailable"
# 使用标准库 logging（logger 名称与观测日志一致），不反向依赖 observability 模块
logger = logging.getLogger("app")


class ServiceResult(BaseModel):
    """一次对话请求的编排结果。"""

    conversation_id: str
    reply: str
    handoff: bool


class ConversationService:
    """单条用户消息的完整处理流程。"""

    def __init__(
        self,
        *,
        store: ConversationStore,
        audit: AuditSink,
        tools: dict[str, Tool],
        max_input_chars: int = 4000,
        tool_timeout_seconds: float = TOOL_TIMEOUT_SECONDS,
        max_steps: int = MAX_STEPS_DEFAULT,
        context_max_messages: int = CONTEXT_MAX_MESSAGES_DEFAULT,
        context_max_chars: int = CONTEXT_MAX_CHARS_DEFAULT,
        memory_store: MemoryStore | None = None,
        context_summary_max_chars: int = CONTEXT_SUMMARY_MAX_CHARS_DEFAULT,
        context_memory_max_facts: int = CONTEXT_MEMORY_MAX_FACTS_DEFAULT,
        context_memory_max_value_chars: int = CONTEXT_MEMORY_MAX_VALUE_CHARS_DEFAULT,
    ) -> None:
        self._store = store
        self._audit = audit
        self._tools = tools
        self._max_input_chars = max_input_chars
        self._tool_timeout_seconds = tool_timeout_seconds
        self._max_steps = max_steps
        self._context_max_messages = context_max_messages
        self._context_max_chars = context_max_chars
        self._memory_store = memory_store
        self._context_summary_max_chars = context_summary_max_chars
        self._context_memory_max_facts = context_memory_max_facts
        self._context_memory_max_value_chars = context_memory_max_value_chars

    async def handle_message(
        self,
        *,
        llm: LLMClient,
        user_message: str,
        conversation_id: str | None = None,
    ) -> ServiceResult:
        state = await self._store.get_or_create(conversation_id)
        cid = state.conversation_id
        await self._audit.record(
            cid, "request_received", {"message_length": len(user_message)}
        )

        # 1. 已在等待人工的会话：直接兜底，不调用模型、不落用户消息
        if state.status == "waiting_human":
            await self._audit.record(
                cid,
                "handoff_short_circuit",
                {"reason": state.handoff_reason},
            )
            return ServiceResult(
                conversation_id=cid,
                reply=HANDOFF_FALLBACK,
                handoff=True,
            )

        # 2. 输入长度护栏：拦截，不调用模型
        if len(user_message) > self._max_input_chars:
            await self._audit.record(
                cid,
                "input_blocked",
                {"rule": "message_too_long", "message_length": len(user_message)},
            )
            return ServiceResult(
                conversation_id=cid,
                reply=INPUT_TOO_LONG_REFUSAL,
                handoff=False,
            )

        # 3. 提示词注入护栏：拦截，不调用模型
        if contains_prompt_injection(user_message):
            await self._audit.record(
                cid, "input_blocked", {"rule": "prompt_injection"}
            )
            return ServiceResult(
                conversation_id=cid,
                reply=INPUT_BLOCKED_REFUSAL,
                handoff=False,
            )

        # 4. 确定性转人工关键词：不调用模型，直接进入等待人工
        keyword = matched_handoff_keyword(user_message)
        if keyword is not None:
            state.messages.append(
                Message(role="user", content=user_message)
            )
            state.messages.append(
                Message(role="assistant", content=HANDOFF_FALLBACK)
            )
            state.status = "waiting_human"
            state.handoff_reason = f"命中转人工关键词: {keyword}"
            await self._store.save(state)
            await self._audit.record(
                cid,
                "handoff_triggered",
                {"reason": "input_keyword", "keyword": keyword},
            )
            return ServiceResult(
                conversation_id=cid,
                reply=HANDOFF_FALLBACK,
                handoff=True,
            )

        # 5. 读取长期记忆并运行 Agent 循环；读取失败时本轮降级为无记忆
        memory: ConversationMemory | None = None
        memory_available = self._memory_store is not None
        if self._memory_store is not None:
            try:
                memory = await self._memory_store.get(cid)
            except Exception as exc:  # noqa: BLE001 - 记忆读取失败不能阻断对话
                memory_available = False
                logger.warning(
                    "memory_load_failed",
                    extra={
                        "conversation_id": cid,
                        "error_type": type(exc).__name__,
                    },
                )
        try:
            result = await run_agent(
                llm=llm,
                state=state,
                user_message=user_message,
                tools=self._tools,
                max_steps=self._max_steps,
                tool_timeout_seconds=self._tool_timeout_seconds,
                context_max_messages=self._context_max_messages,
                context_max_chars=self._context_max_chars,
                memory=memory,
            )
        except LLMError as exc:
            # 模型调用失败（重试耗尽 / 不可重试 / 配置失效）统一降级为转人工
            state.status = "waiting_human"
            state.handoff_reason = LLM_UNAVAILABLE_REASON
            state.messages.append(
                Message(role="assistant", content=HANDOFF_FALLBACK)
            )
            await self._store.save(state)
            await self._audit.record(
                cid,
                "handoff_triggered",
                {
                    "reason": LLM_UNAVAILABLE_AUDIT_REASON,
                    "stop_reason": "llm_error",
                    "error_type": type(exc).__name__,
                },
            )
            return ServiceResult(
                conversation_id=cid,
                reply=HANDOFF_FALLBACK,
                handoff=True,
            )
        except Exception as exc:  # noqa: BLE001 - 记录审计后继续向上抛出
            await self._audit.record(
                cid,
                "turn_failed",
                {"error_type": type(exc).__name__},
            )
            await self._store.save(state)
            raise

        for event in result.tool_events:
            await self._audit.record(cid, "tool_executed", event)

        # 6. 输出护栏：对最终回复与保存的助手消息同时做 PII 脱敏
        reply = mask_pii(result.content)
        if reply != result.content:
            state.messages[-1].content = reply

        handoff = result.stop_reason != "completed"
        if handoff:
            state.status = "waiting_human"
            state.handoff_reason = result.handoff_reason or "已触发转人工"
        await self._store.save(state)

        if handoff:
            await self._audit.record(
                cid,
                "handoff_triggered",
                {
                    "reason": state.handoff_reason,
                    "stop_reason": result.stop_reason,
                },
            )
        else:
            await self._audit.record(
                cid,
                "turn_completed",
                {"stop_reason": result.stop_reason},
            )

        # 7. 正常完成的一轮结束后，若旧轮次会被窗口裁剪，则同步压缩为长期记忆
        if not handoff and memory_available:
            await self._update_memory(llm=llm, state=state, memory=memory)

        return ServiceResult(
            conversation_id=state.conversation_id,
            reply=reply,
            handoff=handoff,
        )

    async def _update_memory(
        self,
        *,
        llm: LLMClient,
        state: ConversationState,
        memory: ConversationMemory | None,
    ) -> None:
        """总结本轮被窗口裁掉且尚未压缩的旧消息；任何失败只记日志。"""
        if self._memory_store is None:
            return
        try:
            window = build_context_window(
                state.messages,
                max_messages=self._context_max_messages,
                max_chars=self._context_max_chars,
                memory=memory,
            )
            target = window.dropped_messages
            if target <= window.covered_messages:
                return
            raw_messages = non_system_messages(state.messages)
            pending = raw_messages[window.covered_messages:target]
            if not pending:
                return
            updated = await summarize_memory(
                llm=llm,
                conversation_id=state.conversation_id,
                messages=pending,
                existing=memory,
                covered_messages=target,
                summary_max_chars=self._context_summary_max_chars,
                max_facts=self._context_memory_max_facts,
                fact_value_max_chars=self._context_memory_max_value_chars,
            )
            await self._memory_store.save(updated)
            logger.info(
                "memory_updated",
                extra={
                    "conversation_id": state.conversation_id,
                    "covered_messages": updated.covered_messages,
                    "facts_count": len(updated.facts),
                    "summary_chars": len(updated.summary),
                },
            )
        except Exception as exc:  # noqa: BLE001 - 摘要失败不能影响已生成的回复
            logger.warning(
                "memory_summarization_failed",
                extra={
                    "conversation_id": state.conversation_id,
                    "error_type": type(exc).__name__,
                },
            )
