"""会话存储契约与内存实现：数据库实现在 app.db 中。"""

from typing import Protocol
from uuid import uuid4

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import ConversationState
from app.llm.base import Message


class ConversationConflictError(RuntimeError):
    """会话在读取后被其他请求修改，当前状态已过期，不能覆盖保存。"""

    def __init__(self, conversation_id: str) -> None:
        self.conversation_id = conversation_id
        super().__init__(f"会话已被其他请求更新: {conversation_id}")


class ConversationStore(Protocol):
    """会话存储接口；编排层只依赖这个协议，不关心底层是内存还是数据库。"""

    async def get_or_create(self, conversation_id: str | None = None) -> ConversationState:
        """取出已有会话；不存在（或未传 ID）时创建并返回带系统提示词的新会话。"""
        ...

    async def save(self, state: ConversationState) -> None:
        """按版本号保存会话；版本过期时抛出 ConversationConflictError。"""
        ...


class InMemoryConversationStore:
    """内存会话存储（进程内字典，重启后数据会丢失）。"""

    def __init__(self) -> None:
        # 会话 ID -> 会话状态
        self._states: dict[str, ConversationState] = {}

    async def get_or_create(self, conversation_id: str | None = None) -> ConversationState:
        """取出已有会话；不存在（或未传 ID）时新建一个带系统提示词的会话。"""
        if conversation_id and conversation_id in self._states:
            # 返回副本，模拟不同请求各自读取到独立状态，避免共享对象掩盖并发修改
            return self._states[conversation_id].model_copy(deep=True)
        new_id = conversation_id or uuid4().hex
        state = ConversationState(
            conversation_id=new_id,
            messages=[Message(role="system", content=SYSTEM_PROMPT)],
        )
        self._states[new_id] = state.model_copy(deep=True)
        return state

    async def save(self, state: ConversationState) -> None:
        """按版本号保存会话；版本不匹配时抛出冲突，不覆盖已有状态。"""
        current = self._states.get(state.conversation_id)
        if current is None:
            raise ValueError(f"会话不存在: {state.conversation_id}")
        if current.version != state.version:
            raise ConversationConflictError(state.conversation_id)
        saved = state.model_copy(deep=True)
        saved.version = state.version + 1
        self._states[state.conversation_id] = saved
        state.version = saved.version
