"""API 限流：按客户端 IP 的进程内滑动窗口限流。"""

import math
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """单进程、单实例内存限流器；多 worker 各自独立计数。"""

    def __init__(
        self,
        limit_per_minute: int,
        *,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit_per_minute < 0:
            raise ValueError("limit_per_minute 不能为负数")
        self._limit = limit_per_minute
        self._window_seconds = window_seconds
        self._clock = clock
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str) -> tuple[bool, int]:
        """检查并消耗一次额度，返回 (是否允许, 建议重试等待秒数)。"""
        if self._limit <= 0:
            return True, 0
        now = self._clock()
        bucket = self._buckets.setdefault(key, deque())
        cutoff = now - self._window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._limit:
            retry_after = max(1, math.ceil(self._window_seconds - (now - bucket[0])))
            return False, retry_after
        bucket.append(now)
        return True, 0
