"""请求级上下文：让同一请求链路里的日志共享 request_id。"""

from contextvars import ContextVar, Token
from uuid import uuid4

# 每个请求在 ASGI 中间件里写入，请求结束时恢复到之前的值
_request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def get_request_id() -> str | None:
    """返回当前请求链路里的 request_id；不在请求中时为 None。"""
    return _request_id_var.get()


def set_request_id(request_id: str) -> Token[str | None]:
    """写入当前请求的 request_id，返回用于恢复上下文的 Token。"""
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """恢复请求前的上下文，避免 request_id 泄漏到其他请求。"""
    _request_id_var.reset(token)


def new_request_id() -> str:
    """生成新的请求 ID。"""
    return uuid4().hex


def validate_request_id(value: str | None) -> str | None:
    """校验客户端传入的 X-Request-ID；不合法返回 None。"""
    if not value:
        return None
    candidate = value.strip()
    if not (1 <= len(candidate) <= 128):
        return None
    if not candidate.isascii() or any(
        not (ch.isalnum() or ch in "-_.") for ch in candidate
    ):
        return None
    return candidate
