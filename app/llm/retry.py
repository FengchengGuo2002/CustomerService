"""模型调用重试包装器：对临时错误做有限退避重试，并统一转换为 LLMError。"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAIError,
    RateLimitError,
)

from app.llm.base import (
    LLMClient,
    LLMError,
    LLMResponse,
    LLMTransientError,
    LLMUnavailableError,
    Message,
    ToolSpec,
)

_LOGGER = logging.getLogger(__name__)

_RETRYABLE_EXCEPTIONS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})


def is_retryable_error(exc: BaseException) -> bool:
    """判断模型异常是否属于可重试的临时错误。"""
    if isinstance(exc, LLMTransientError):
        return True
    if isinstance(exc, _RETRYABLE_EXCEPTIONS):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS_CODES or exc.status_code >= 500
    return False


def is_model_error(exc: BaseException) -> bool:
    """判断异常是否来自模型调用链路（含厂商 SDK 异常）。"""
    return isinstance(exc, (LLMError, OpenAIError))


class RetryingLLM:
    """包装 LLMClient：临时错误重试，最终失败转换为 LLMUnavailableError。"""

    def __init__(
        self,
        inner: LLMClient,
        *,
        max_retries: int = 1,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries 不能为负数")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds 不能为负数")
        self._inner = inner
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        """调用模型；临时错误最多重试 max_retries 次，失败后统一上抛 LLMError。"""
        for attempt in range(self._max_retries + 1):
            try:
                return await self._inner.complete(messages, tools)
            except Exception as exc:  # noqa: BLE001 - 统一分类后转换为 LLMError
                retryable = is_retryable_error(exc)
                if retryable and attempt < self._max_retries:
                    delay = self._backoff_seconds * (2**attempt)
                    _LOGGER.info(
                        "llm_call_retry",
                        extra={
                            "attempt": attempt + 1,
                            "max_retries": self._max_retries,
                            "delay_seconds": round(delay, 3),
                            "error_type": type(exc).__name__,
                        },
                    )
                    if delay > 0:
                        await self._sleep(delay)
                    continue
                if is_model_error(exc):
                    raise LLMUnavailableError("模型服务暂时不可用") from exc
                raise
        raise AssertionError("重试循环不应到达这里")
