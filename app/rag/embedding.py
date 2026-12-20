"""知识层的 embedding 契约与 OpenAI 兼容客户端。"""

from collections.abc import Sequence
from typing import Protocol

from openai import AsyncOpenAI


class EmbeddingError(RuntimeError):
    """embedding 调用失败；上层可降级到 BM25。"""


class EmbeddingClient(Protocol):
    """embedding 契约：输入文本，返回同顺序的向量。"""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """返回与输入文本一一对应的向量列表。"""


class OpenAICompatibleEmbedding:
    """通过 OpenAI 兼容的 embeddings 接口获取向量。"""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 4.0,
        max_retries: int = 0,
    ) -> None:
        if not api_key:
            raise ValueError("缺少 EMBEDDING_API_KEY，请在 .env 中配置")
        if not model:
            raise ValueError("缺少 EMBEDDING_MODEL，请在 .env 中配置")
        self._model = model
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = await self._client.embeddings.create(
                model=self._model,
                input=list(texts),
            )
        except Exception as exc:  # OpenAI SDK 的异常类型较多，统一转为 embedding 失败
            raise EmbeddingError(f"embedding 请求失败: {type(exc).__name__}") from exc
        ordered = sorted(response.data, key=lambda item: item.index)
        if len(ordered) != len(texts):
            raise EmbeddingError(
                f"embedding 返回数量不匹配: 期望 {len(texts)}，实际 {len(ordered)}"
            )
        vectors = [[float(value) for value in item.embedding] for item in ordered]
        if any(not vector for vector in vectors):
            raise EmbeddingError("embedding 返回了空向量")
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise EmbeddingError("embedding 返回的向量维度不一致")
        return vectors
