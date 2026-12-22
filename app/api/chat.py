"""对话接口：只负责 HTTP 协议与依赖装配，业务规则在 app.agent.service。"""

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.agent.audit import AuditSink
from app.agent.memory import MemoryStore
from app.agent.service import ConversationService
from app.agent.store import ConversationConflictError, ConversationStore
from app.api.auth import get_app_settings, protect_chat
from app.api.deps import (
    get_audit_sink,
    get_conversation_store,
    get_llm_client,
    get_memory_store,
    get_tools,
)
from app.llm.base import LLMClient
from app.tools.base import Tool

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    """对话请求体。"""

    message: str = Field(min_length=1)  # 用户本轮输入的消息，不能为空
    conversation_id: str | None = None  # 不传则新建会话；传入则继续该会话


class ChatResponse(BaseModel):
    """对话响应体。"""

    conversation_id: str  # 当前会话 ID，客户端后续请求要带上它
    reply: str  # Agent 的最终回复文本
    handoff: bool  # 是否已触发转人工


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(protect_chat)],
)
async def chat(
    request: ChatRequest,
    http_request: Request,
    store: ConversationStore = Depends(get_conversation_store),
    audit: AuditSink = Depends(get_audit_sink),
    memory_store: MemoryStore = Depends(get_memory_store),
    llm: LLMClient = Depends(get_llm_client),
    tools: dict[str, Tool] = Depends(get_tools),
) -> ChatResponse:
    """处理一次对话请求：交给编排层完成，再转成 HTTP 响应。"""
    settings = get_app_settings(http_request)
    service = ConversationService(
        store=store,
        audit=audit,
        tools=tools,
        max_input_chars=settings.max_input_chars,
        tool_timeout_seconds=settings.tool_timeout_seconds,
        context_max_messages=settings.context_max_messages,
        context_max_chars=settings.context_max_chars,
        memory_store=memory_store,
        context_summary_max_chars=settings.context_summary_max_chars,
        context_memory_max_facts=settings.context_memory_max_facts,
        context_memory_max_value_chars=settings.context_memory_max_value_chars,
    )
    try:
        result = await service.handle_message(
            llm=llm,
            user_message=request.message,
            conversation_id=request.conversation_id,
        )
    except ConversationConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail="会话已被其他请求更新，请重试",
        ) from exc
    return ChatResponse(
        conversation_id=result.conversation_id,
        reply=result.reply,
        handoff=result.handoff,
    )
