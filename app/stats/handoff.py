"""转人工率：把审计事件计数换算为唯一的业务指标。"""

from datetime import datetime

from pydantic import BaseModel, Field


class HandoffRate(BaseModel):
    """转人工率统计结果及其口径字段。"""

    since: datetime | None = None
    until: datetime | None = None
    eligible_conversations: int = Field(ge=0)
    handoff_conversations: int = Field(ge=0)
    handoff_rate: float | None = Field(default=None, ge=0, le=1)


def parse_iso_datetime(value: str) -> datetime:
    """解析带时区的 ISO 8601 时间，避免统计窗口依赖服务器本地时区。"""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"不是合法的 ISO 8601 时间: {value}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"时间必须带时区偏移（例如 +08:00 或 Z）: {value}")
    return parsed


def parse_window(
    since: str | None, until: str | None
) -> tuple[datetime | None, datetime | None]:
    """解析闭开区间 [since, until)；两端都可省略。"""
    start = parse_iso_datetime(since) if since else None
    end = parse_iso_datetime(until) if until else None
    if start is not None and end is not None and start >= end:
        raise ValueError("--since 必须早于 --until")
    return start, end


def calculate_handoff_rate(
    eligible_conversations: int,
    handoff_conversations: int,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> HandoffRate:
    """分子为转人工会话数，分母为收到请求的会话数；分母为 0 时返回 null。"""
    if eligible_conversations < 0 or handoff_conversations < 0:
        raise ValueError("会话计数不能为负数")
    if handoff_conversations > eligible_conversations:
        raise ValueError("转人工会话数不能大于收到请求的会话数")
    rate = (
        round(handoff_conversations / eligible_conversations, 4)
        if eligible_conversations
        else None
    )
    return HandoffRate(
        since=since,
        until=until,
        eligible_conversations=eligible_conversations,
        handoff_conversations=handoff_conversations,
        handoff_rate=rate,
    )
