"""模型客户端工厂：根据配置创建具体的 LLMClient 实现。"""

from collections.abc import Callable

from app.config.settings import get_settings
from app.llm.base import LLMClient
from app.llm.fallback import FallbackLLM
from app.llm.openai_compat import OpenAICompatibleLLM
from app.llm.retry import RetryingLLM


def _build_retrying_client(
    *,
    model: str,
    api_key: str,
    base_url: str | None,
    timeout: float,
    max_retries: int,
    backoff_seconds: float,
) -> LLMClient:
    """创建一个 OpenAI 兼容客户端并包上统一重试。"""
    client = OpenAICompatibleLLM(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=0,  # 关闭 SDK 内置重试，避免与 RetryingLLM 双重重试
    )
    return RetryingLLM(
        client,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )


def create_llm_client(
    *, on_fallback: Callable[[str], None] | None = None
) -> LLMClient:
    """读取配置并创建模型客户端；配置了备用模型时返回主备降级客户端。"""
    settings = get_settings()
    primary = _build_retrying_client(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url or None,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        backoff_seconds=settings.llm_retry_backoff_seconds,
    )
    fallback_model = settings.llm_fallback_model.strip()
    if not fallback_model:
        return primary
    fallback = _build_retrying_client(
        model=fallback_model,
        api_key=settings.llm_fallback_api_key or settings.llm_api_key,
        base_url=settings.llm_fallback_base_url.strip()
        or settings.llm_base_url
        or None,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        backoff_seconds=settings.llm_retry_backoff_seconds,
    )
    return FallbackLLM(
        primary,
        fallback,
        primary_model=settings.llm_model,
        fallback_model=fallback_model,
        on_fallback=on_fallback,
    )
