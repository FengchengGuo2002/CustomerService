"""PostgreSQL 会话存储实现：会话主表 + 按顺序保存消息行。"""

# 数据分布：conversations 表一行对应一个会话；messages 表一行对应一条消息。
# 下面的 SQL 通过 %s 占位符接收参数（由 psycopg 安全传值），不要自己把值拼进 SQL 字符串。

import json
from uuid import uuid4

from psycopg.types.json import Jsonb

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import ConversationState
from app.agent.store import ConversationConflictError
from app.db.database import Database
from app.llm.base import Message, ToolCall


class PostgresConversationStore:
    """会话存储的 PostgreSQL 实现。"""

    def __init__(self, database: Database) -> None:
        self._database = database

    async def get_or_create(
        self, conversation_id: str | None = None
    ) -> ConversationState:
        """取出已有会话；不存在时创建会话并写入 system 提示词。"""
        new_id = conversation_id or uuid4().hex
        async with self._database.connection() as conn:
            # 事务：下面多条 SQL 要么全部成功，要么全部回滚
            async with conn.transaction():
                # 确保会话行存在；ON CONFLICT DO NOTHING 表示主键已存在时忽略，不报错也不改旧数据
                await conn.execute(
                    """
                    INSERT INTO conversations (conversation_id)
                    VALUES (%s)
                    ON CONFLICT (conversation_id) DO NOTHING
                    """,
                    (new_id,),
                )
                # 查询该会话是否已经有 system 提示词；SELECT 1 只判断“存在与否”，LIMIT 1 最多取一行
                cursor = await conn.execute(
                    """
                    SELECT 1 FROM messages
                    WHERE conversation_id = %s AND role = 'system'
                    LIMIT 1
                    """,
                    (new_id,),
                )
                # fetchone() 返回第一行；返回 None 表示还没写过 system 提示词
                if await cursor.fetchone() is None:
                    # INSERT：给 messages 表插入一行；列名与 VALUES 里的值按顺序对应
                    await conn.execute(
                        """
                        INSERT INTO messages (conversation_id, role, content)
                        VALUES (%s, 'system', %s)
                        """,
                        (new_id, SYSTEM_PROMPT),
                    )
                # 读取会话主表里的状态、转人工原因与版本号，用于恢复 ConversationState
                state_cursor = await conn.execute(
                    """
                    SELECT status, handoff_reason, version FROM conversations
                    WHERE conversation_id = %s
                    """,
                    (new_id,),
                )
                state_row = await state_cursor.fetchone()
                # 读取该会话的全部消息；ORDER BY id 按自增 id 排序，保证对话先后顺序
                message_cursor = await conn.execute(
                    """
                    SELECT role, content, tool_calls, tool_call_id, name
                    FROM messages
                    WHERE conversation_id = %s
                    ORDER BY id
                    """,
                    (new_id,),
                )
                rows = await message_cursor.fetchall()
        messages = [
            Message(
                role=row["role"],
                content=row["content"],
                tool_calls=_decode_tool_calls(row["tool_calls"]),
                tool_call_id=row["tool_call_id"],
                name=row["name"],
            )
            for row in rows
        ]
        return ConversationState(
            conversation_id=new_id,
            messages=messages,
            status=state_row["status"] if state_row else "active",
            handoff_reason=state_row["handoff_reason"] if state_row else None,
            version=state_row["version"] if state_row else 0,
        )

    async def save(self, state: ConversationState) -> None:
        """按版本号保存会话状态与消息历史；版本不匹配时抛出 ConversationConflictError。"""
        async with self._database.connection() as conn:
            # 事务：版本检查与递增、删除旧消息、插入新消息作为一个整体提交或回滚
            async with conn.transaction():
                # 乐观锁：只有读取时的版本号仍与数据库一致，才允许更新并递增版本；
                # 并发请求基于同一旧版本保存时，后到者匹配不到行，不会覆盖先到者。
                cursor = await conn.execute(
                    """
                    UPDATE conversations
                    SET status = %s, handoff_reason = %s,
                        version = version + 1, updated_at = now()
                    WHERE conversation_id = %s AND version = %s
                    RETURNING version
                    """,
                    (
                        state.status,
                        state.handoff_reason,
                        state.conversation_id,
                        state.version,
                    ),
                )
                row = await cursor.fetchone()
                if row is None:
                    exists_cursor = await conn.execute(
                        "SELECT 1 FROM conversations WHERE conversation_id = %s",
                        (state.conversation_id,),
                    )
                    if await exists_cursor.fetchone() is None:
                        raise ValueError(f"会话不存在: {state.conversation_id}")
                    raise ConversationConflictError(state.conversation_id)
                new_version = row["version"]
                # DELETE：按会话删除旧消息；随后再插入当前全部消息，相当于整体替换
                await conn.execute(
                    "DELETE FROM messages WHERE conversation_id = %s",
                    (state.conversation_id,),
                )
                # 逐条插入消息；Jsonb 把 Python 列表转成 PostgreSQL 的 JSONB 类型
                for message in state.messages:
                    await conn.execute(
                        """
                        INSERT INTO messages
                            (conversation_id, role, content, tool_calls, tool_call_id, name)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            state.conversation_id,
                            message.role,
                            message.content,
                            Jsonb(
                                [call.model_dump() for call in message.tool_calls]
                            ),
                            message.tool_call_id,
                            message.name,
                        ),
                    )
        state.version = new_version


def _decode_tool_calls(value: object) -> list[ToolCall]:
    """兼容 JSONB 已解码为 list 或仍为字符串两种情况。"""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        return []
    return [ToolCall.model_validate(item) for item in value]
