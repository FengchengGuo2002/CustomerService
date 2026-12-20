"""PostgreSQL 审计事件写入实现。"""

from typing import Any

from psycopg.types.json import Jsonb

from app.db.database import Database


class PostgresAuditSink:
    """把审计事件写入 audit_events 表。"""

    def __init__(self, database: Database) -> None:
        self._database = database

    async def record(
        self,
        conversation_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        async with self._database.connection() as conn:
            # INSERT INTO ... VALUES：往 audit_events 表插入一行审计记录
            # Jsonb(...) 把字典转成 PostgreSQL 的 JSONB；payload 为 None 时写入空对象 {}
            await conn.execute(
                """
                INSERT INTO audit_events (conversation_id, event_type, payload)
                VALUES (%s, %s, %s)
                """,
                (conversation_id, event_type, Jsonb(payload or {})),
            )
