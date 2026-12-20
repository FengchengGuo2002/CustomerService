"""审计事件契约与内存实现：数据库实现位于 app.db.audit。"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol


class AuditSink(Protocol):
    """审计事件写入接口；编排层与接口层只依赖该协议。"""

    async def record(
        self,
        conversation_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """记录一条审计事件；payload 只放元数据，不放原始消息或完整回复。"""
        ...


@dataclass(frozen=True)
class AuditEvent:
    """一条审计事件（内存实现和测试使用）。"""

    conversation_id: str
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class InMemoryAuditSink:
    """进程内审计事件列表，便于单元测试直接断言。"""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    async def record(
        self,
        conversation_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.events.append(
            AuditEvent(
                conversation_id=conversation_id,
                event_type=event_type,
                payload=dict(payload or {}),
            )
        )
