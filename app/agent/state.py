"""会话状态：保存一个会话的全部消息历史与转人工状态。"""

from typing import Literal

from pydantic import BaseModel, Field

from app.llm.base import Message


class ConversationState(BaseModel):
    """一个会话的状态。

    Attributes:
        conversation_id: 会话唯一标识。
        messages: 按时间顺序排列的完整消息历史（含 system 提示词）。
        status: 会话状态；active=正常服务，waiting_human=等待人工，后续请求不再调用模型。
        handoff_reason: 最近一次触发转人工的原因。
        version: 乐观锁版本号；每次成功保存后递增，用于拒绝基于旧状态的覆盖写入。
    """

    conversation_id: str
    messages: list[Message] = Field(default_factory=list)
    status: Literal["active", "waiting_human"] = "active"
    handoff_reason: str | None = None
    version: int = Field(default=0, ge=0)
