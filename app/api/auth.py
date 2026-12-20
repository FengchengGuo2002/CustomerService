"""API 访问控制依赖：Bearer Token 鉴权与对话接口限流。"""

import secrets

from fastapi import Depends, HTTPException, Request

from app.api.rate_limit import RateLimiter
from app.config.settings import Settings, get_settings


def get_app_settings(request: Request) -> Settings:
    """返回当前应用实例的配置（create_app 时注入），缺失时回退全局配置。"""
    settings = getattr(request.app.state, "settings", None)
    if isinstance(settings, Settings):
        return settings
    return get_settings()


def require_auth(request: Request) -> None:
    """校验 Authorization: Bearer <token>；未配置 API_AUTH_TOKEN 时开放。"""
    expected = get_app_settings(request).api_auth_token
    if not expected:
        return
    authorization = request.headers.get("authorization", "")
    scheme, separator, token = authorization.partition(" ")
    valid = (
        bool(separator)
        and scheme.lower() == "bearer"
        and secrets.compare_digest(
            token.strip().encode("utf-8"), expected.encode("utf-8")
        )
    )
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="未授权：缺少或无效的 API 访问令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )


def enforce_rate_limit(request: Request) -> None:
    """按客户端 IP 限制对话频率；超限返回 429 与 Retry-After。"""
    limiter = getattr(request.app.state, "rate_limiter", None)
    if not isinstance(limiter, RateLimiter):
        return
    client_host = request.client.host if request.client else "unknown"
    allowed, retry_after = limiter.allow(client_host)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="请求过于频繁，请稍后再试",
            headers={"Retry-After": str(retry_after)},
        )


def protect_chat(request: Request, _: None = Depends(require_auth)) -> None:
    """对话接口保护：先鉴权，再限流。"""
    enforce_rate_limit(request)
