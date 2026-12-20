"""PostgreSQL 审计事件只读统计查询。"""

from dataclasses import dataclass
from datetime import datetime

from app.db.database import Database


@dataclass(frozen=True)
class AuditSessionCounts:
    """窗口内收到请求的会话数与其中触发转人工的会话数。"""

    eligible_conversations: int
    handoff_conversations: int


def _time_filter(prefix: str, since: datetime | None, until: datetime | None) -> tuple[str, list[datetime]]:
    """生成时间窗口条件；since 包含，until 不包含。"""
    clauses: list[str] = []
    params: list[datetime] = []
    if since is not None:
        clauses.append(f"{prefix}created_at >= %s")
        params.append(since)
    if until is not None:
        clauses.append(f"{prefix}created_at < %s")
        params.append(until)
    if not clauses:
        return "", params
    return " AND " + " AND ".join(clauses), params


async def count_handoff_conversations(
    database: Database,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> AuditSessionCounts:
    """统计窗口内至少收到一次请求的会话，以及其中触发过转人工的会话。"""
    request_filter, request_params = _time_filter("", since, until)
    handoff_filter, handoff_params = _time_filter("h.", since, until)
    query = f"""
        WITH eligible AS (
            SELECT DISTINCT conversation_id
            FROM audit_events
            WHERE event_type = 'request_received'
              {request_filter}
        )
        SELECT
            COUNT(*) AS eligible_conversations,
            COUNT(*) FILTER (
                WHERE EXISTS (
                    SELECT 1
                    FROM audit_events h
                    WHERE h.conversation_id = eligible.conversation_id
                      AND h.event_type = 'handoff_triggered'
                      {handoff_filter}
                )
            ) AS handoff_conversations
        FROM eligible
    """
    async with database.connection() as conn:
        cursor = await conn.execute(query, (*request_params, *handoff_params))
        row = await cursor.fetchone()
    if row is None:
        return AuditSessionCounts(0, 0)
    return AuditSessionCounts(
        eligible_conversations=int(row["eligible_conversations"]),
        handoff_conversations=int(row["handoff_conversations"]),
    )
