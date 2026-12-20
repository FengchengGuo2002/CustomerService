"""模型客户端工厂：根据配置创建具体的 LLMClient 实现。"""

from app.config.settings import get_settings
from app.llm.base import LLMClient
from app.llm.openai_compat import OpenAICompatibleLLM
from app.llm.retry import RetryingLLM


def create_llm_client() -> LLMClient:
    """读取配置并创建 OpenAI 兼容的模型客户端；重试由 RetryingLLM 统一控制。"""
    settings = get_settings()
    client = OpenAICompatibleLLM(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url or None,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,  # 关闭 SDK 内置重试，避免与 RetryingLLM 双重重试
    )
    return RetryingLLM(
        client,
        max_retries=settings.llm_max_retries,
        backoff_seconds=settings.llm_retry_backoff_seconds,
    )
