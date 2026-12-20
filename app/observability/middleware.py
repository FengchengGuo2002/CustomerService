"""ASGI 中间件：请求 ID 透传、请求日志与 HTTP 指标。"""

import time

from starlette.datastructures import Headers

from app.observability.logging import log_event
from app.observability.metrics import Metrics
from app.observability.request_context import (
    new_request_id,
    reset_request_id,
    set_request_id,
    validate_request_id,
)


class RequestContextMiddleware:
    """为每个 HTTP 请求生成/透传 X-Request-ID，并记录请求耗时和指标。"""

    def __init__(self, app, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = validate_request_id(headers.get("x-request-id")) or new_request_id()
        token = set_request_id(request_id)
        method = scope.get("method", "")
        path = scope.get("path", "")
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                raw_headers = list(message.get("headers") or [])
                raw_headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            duration = time.perf_counter() - started
            self._record(method, status_code, duration)
            log_event(
                "http_request_failed",
                method=method,
                path=path,
                status_code=status_code,
                duration_ms=round(duration * 1000, 2),
            )
            raise
        else:
            duration = time.perf_counter() - started
            self._record(method, status_code, duration)
            log_event(
                "http_request_completed",
                method=method,
                path=path,
                status_code=status_code,
                duration_ms=round(duration * 1000, 2),
            )
        finally:
            reset_request_id(token)

    def _record(self, method: str, status_code: int, duration: float) -> None:
        self.metrics.http_requests.labels(
            method=method, status=str(status_code)
        ).inc()
        self.metrics.http_request_duration.labels(method=method).observe(duration)
