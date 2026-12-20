"""会话存储契约与内存实现：数据库实现在 app.db 中。"""

from typing import Protocol
from uuid import uuid4

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import ConversationState
from app.llm.base import Message


class ConversationStore(Protocol):
    """会话存储接口；编排层只依赖这个协议，不关心底层是内存还是数据库。"""

    async def get_or_create(self, conversation_id: str | None = None) -> ConversationState:
        """取出已有会话；不存在（或未传 ID）时创建并返回带系统提示词的新会话。"""
        ...

    async def save(self, state: ConversationState) -> None:
        """保存会话的消息历史与状态。"""
        ...


class InMemoryConversationStore:
    """内存会话存储（进程内字典，重启后数据会丢失）。"""

    def __init__(self) -> None:
        # 会话 ID -> 会话状态
        self._states: dict[str, ConversationState] = {}

    async def get_or_create(self, conversation_id: str | None = None) -> ConversationState:
        """取出已有会话；不存在（或未传 ID）时新建一个带系统提示词的会话。"""
        if conversation_id and conversation_id in self._states:
            return self._states[conversation_id]
        new_id = conversation_id or uuid4().hex
        state = ConversationState(
            conversation_id=new_id,
            messages=[Message(role="system", content=SYSTEM_PROMPT)],
        )
        self._states[new_id] = state
        return state

    async def save(self, state: ConversationState) -> None:
        """把会话状态写回存储（覆盖同 ID 的旧状态）。"""
        self._states[state.conversation_id] = state
