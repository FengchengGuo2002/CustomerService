"""PostgreSQL 长期记忆存储实现：conversation_memories 表按会话读写摘要与事实。"""

import json

from psycopg.types.json import Jsonb

from app.agent.memory import ConversationMemory, MemoryFact
from app.db.database import Database


class PostgresMemoryStore:
    """长期记忆的 PostgreSQL 实现。"""

    def __init__(self, database: Database) -> None:
        self._database = database

    async def get(self, conversation_id: str) -> ConversationMemory | None:
        """读取会话记忆；不存在时返回 None。"""
        async with self._database.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT summary, covered_messages, facts
                FROM conversation_memories
                WHERE conversation_id = %s
                """,
                (conversation_id,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return ConversationMemory(
            conversation_id=conversation_id,
            summary=row["summary"],
            covered_messages=row["covered_messages"],
            facts=_decode_facts(row["facts"]),
        )

    async def save(self, memory: ConversationMemory) -> None:
        """写入或覆盖会话记忆（同一会话只有一行）。"""
        async with self._database.connection() as conn:
            await conn.execute(
                """
                INSERT INTO conversation_memories
                    (conversation_id, summary, covered_messages, facts)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (conversation_id) DO UPDATE SET
                    summary = EXCLUDED.summary,
                    covered_messages = EXCLUDED.covered_messages,
                    facts = EXCLUDED.facts,
                    updated_at = now()
                """,
                (
                    memory.conversation_id,
                    memory.summary,
                    memory.covered_messages,
                    Jsonb([fact.model_dump() for fact in memory.facts]),
                ),
            )


def _decode_facts(value: object) -> list[MemoryFact]:
    """兼容 JSONB 已解码为 list 或仍为字符串两种情况。"""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        return []
    return [MemoryFact.model_validate(item) for item in value]
