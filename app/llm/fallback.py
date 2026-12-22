"""主备模型降级包装器：主模型失败后切换到备用模型。"""

import logging
from collections.abc import Callable

from app.llm.base import (
    LLMClient,
    LLMError,
    LLMResponse,
    LLMUnavailableError,
    Message,
    ToolSpec,
)

_LOGGER = logging.getLogger(__name__)


class FallbackLLM:
    """包装两个 LLMClient：主模型报 LLMError 后调用备用模型。"""

    def __init__(
        self,
        primary: LLMClient,
        fallback: LLMClient,
        *,
        primary_model: str = "",
        fallback_model: str = "",
        on_fallback: Callable[[str], None] | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._primary_model = primary_model
        self._fallback_model = fallback_model
        self._on_fallback = on_fallback

    async def complete(
        self, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        try:
            return await self._primary.complete(messages, tools)
        except LLMError as primary_exc:
            _LOGGER.warning(
                "llm_fallback_used",
                extra={
                    "primary_model": self._primary_model,
                    "fallback_model": self._fallback_model,
                    "error_type": type(primary_exc).__name__,
                },
            )
            try:
                response = await self._fallback.complete(messages, tools)
            except LLMError as fallback_exc:
                self._notify("failure")
                _LOGGER.error(
                    "llm_fallback_failed",
                    extra={
                        "primary_model": self._primary_model,
                        "fallback_model": self._fallback_model,
                        "error_type": type(fallback_exc).__name__,
                    },
                )
                raise LLMUnavailableError(
                    "主模型与备用模型均不可用"
                ) from fallback_exc
            except Exception:
                self._notify("failure")
                raise
            self._notify("success")
            return response

    def _notify(self, outcome: str) -> None:
        if self._on_fallback is not None:
            self._on_fallback(outcome)
