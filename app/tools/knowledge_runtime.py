"""在线知识检索运行时：优先数据库 active 版本，缺失或异常时回退本地文件。"""

import asyncio
import logging
from pathlib import Path
from typing import Protocol

from app.config.settings import Settings, get_settings
from app.rag.embedding import EmbeddingClient, OpenAICompatibleEmbedding
from app.rag.hybrid import HybridKnowledgeRetriever
from app.rag.models import ActiveKnowledgeSnapshot
from app.rag.retriever import load_knowledge_chunks

logger = logging.getLogger("app.rag")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ActiveKnowledgeSource(Protocol):
    """提供当前 active 知识切片的只读来源（通常由 PostgresKnowledgeStore 实现）。"""

    async def load_active_snapshot(self) -> ActiveKnowledgeSnapshot:
        """返回当前全部 active 发布版本及其切片快照。"""
        ...


def create_embedding_client(settings: Settings) -> EmbeddingClient | None:
    """按配置创建 embedding 客户端；未配置 Key 或模型时返回 None，只走 BM25。"""
    if not settings.embedding_api_key or not settings.embedding_model:
        return None
    return OpenAICompatibleEmbedding(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url or None,
        timeout=settings.embedding_timeout_seconds,
    )


class KnowledgeRetrieverProvider:
    """按一次查询解析当前可用的知识检索器，并按 active release 缓存索引。

    - 有数据库 active 版本时，使用其切片构建 HybridKnowledgeRetriever；
    - 没有 active 版本、数据库异常或未配置数据库时，回退到 knowledge_dir 文件索引；
    - release_ids 变化（publish/rollback）时丢弃旧索引，下次检索使用新切片；
    - embedding 索引本身在 HybridKnowledgeRetriever 内按需懒加载。
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        active_source: ActiveKnowledgeSource | None = None,
        project_root: Path | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._active_source = active_source
        self._project_root = project_root or PROJECT_ROOT
        self._embedding_client = create_embedding_client(self._settings)
        self._lock = asyncio.Lock()
        self._active_retriever: HybridKnowledgeRetriever | None = None
        self._active_release_ids: tuple[int, ...] | None = None
        self._file_retriever: HybridKnowledgeRetriever | None = None

    async def get_retriever(self) -> HybridKnowledgeRetriever:
        """返回当前应使用的检索器；数据库优先，失败/无 active 时回退文件。"""
        if self._active_source is not None:
            try:
                snapshot = await self._active_source.load_active_snapshot()
            except Exception as exc:  # noqa: BLE001 - 数据库不可用时保持服务可用
                logger.warning(
                    "active_knowledge_fallback",
                    extra={"reason": type(exc).__name__},
                )
            else:
                if snapshot.release_ids and snapshot.chunks:
                    async with self._lock:
                        if (
                            self._active_retriever is None
                            or self._active_release_ids != snapshot.release_ids
                        ):
                            self._active_retriever = HybridKnowledgeRetriever(
                                list(snapshot.chunks),
                                embedding_client=self._embedding_client,
                                min_vector_score=self._settings.embedding_min_score,
                            )
                            self._active_release_ids = snapshot.release_ids
                        return self._active_retriever
        return self._file_retriever_or_load()

    def _file_retriever_or_load(self) -> HybridKnowledgeRetriever:
        """文件知识库索引懒加载并在进程内复用。"""
        if self._file_retriever is None:
            directory = Path(self._settings.knowledge_dir)
            if not directory.is_absolute():
                directory = self._project_root / directory
            self._file_retriever = HybridKnowledgeRetriever(
                load_knowledge_chunks(directory),
                embedding_client=self._embedding_client,
                min_vector_score=self._settings.embedding_min_score,
            )
        return self._file_retriever
