"""在线知识检索运行时的单元测试：active 版本优先、缓存刷新与文件回退。"""

import json
import logging

from app.config.settings import Settings
from app.rag.models import ActiveKnowledgeSnapshot, KnowledgeChunk
from app.tools.knowledge_runtime import KnowledgeRetrieverProvider
from app.tools.registry import build_tools


def _chunk(chunk_id: str, content: str, source: str = "active.md") -> KnowledgeChunk:
    """构造一个仅用于运行时测试的知识切片。"""
    return KnowledgeChunk(
        chunk_id=chunk_id,
        source=source,
        title="测试政策",
        section="退款",
        content=content,
    )


def _settings() -> Settings:
    """禁用真实 embedding 调用，只验证检索器选择逻辑。"""
    return Settings(
        embedding_api_key="",
        embedding_model="BAAI/bge-m3",
        knowledge_dir="knowledge",
    )


class FakeActiveSource:
    """可控制返回快照或抛异常的数据库来源替身。"""

    def __init__(self, snapshot: ActiveKnowledgeSnapshot) -> None:
        self.snapshot = snapshot
        self.error: Exception | None = None
        self.calls = 0

    async def load_active_snapshot(self) -> ActiveKnowledgeSnapshot:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.snapshot


async def test_provider_uses_active_snapshot_and_rebuilds_on_release_change(
    tmp_path,
) -> None:
    """有 active 版本时优先使用数据库切片，release_ids 变化后重建索引。"""
    first_chunk = _chunk("policy#1", "退款需要 7 个工作日。")
    source = FakeActiveSource(
        ActiveKnowledgeSnapshot(release_ids=(1,), chunks=(first_chunk,))
    )
    provider = KnowledgeRetrieverProvider(
        settings=_settings(),
        active_source=source,
        project_root=tmp_path,
    )

    retriever = await provider.get_retriever()
    hits = await retriever.search("退款多久到账", top_k=3)
    assert hits
    assert hits[0].chunk.chunk_id == "policy#1"

    # 同一个 active 版本复用同一个检索器实例
    assert await provider.get_retriever() is retriever
    assert source.calls == 2

    # publish/rollback 后 release_ids 变化，下一次查询必须重建索引
    new_chunk = _chunk("policy#2", "换货需要 3 个工作日。")
    source.snapshot = ActiveKnowledgeSnapshot(
        release_ids=(2,), chunks=(new_chunk,)
    )
    new_retriever = await provider.get_retriever()
    assert new_retriever is not retriever
    new_hits = await new_retriever.search("换货多久", top_k=3)
    assert new_hits
    assert new_hits[0].chunk.chunk_id == "policy#2"
    assert "换货" in new_hits[0].chunk.content


async def test_provider_falls_back_to_files_without_active_release(tmp_path) -> None:
    """没有 active 版本时回退到 knowledge 目录的文件检索。"""
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "policy.md").write_text(
        "# 测试政策\n\n## 退款\n\n退款需要 7 个工作日。\n",
        encoding="utf-8",
    )
    source = FakeActiveSource(ActiveKnowledgeSnapshot(release_ids=(), chunks=()))
    provider = KnowledgeRetrieverProvider(
        settings=_settings(),
        active_source=source,
        project_root=tmp_path,
    )

    retriever = await provider.get_retriever()
    hits = await retriever.search("退款多久", top_k=3)
    assert hits
    assert hits[0].chunk.source == "policy.md"
    assert source.calls == 1


async def test_provider_falls_back_to_files_when_source_fails(
    tmp_path,
    caplog,
) -> None:
    """数据库读取异常时不抛出，记录降级日志并使用文件知识库。"""
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "policy.md").write_text(
        "# 测试政策\n\n## 退款\n\n退款需要 7 个工作日。\n",
        encoding="utf-8",
    )
    source = FakeActiveSource(ActiveKnowledgeSnapshot(release_ids=(), chunks=()))
    source.error = RuntimeError("database unavailable")
    provider = KnowledgeRetrieverProvider(
        settings=_settings(),
        active_source=source,
        project_root=tmp_path,
    )

    with caplog.at_level(logging.WARNING, logger="app.rag"):
        retriever = await provider.get_retriever()
    hits = await retriever.search("退款", top_k=3)
    assert hits
    assert hits[0].chunk.source == "policy.md"
    assert any(
        record.message == "active_knowledge_fallback"
        and getattr(record, "reason", None) == "RuntimeError"
        for record in caplog.records
    )


async def test_build_tools_binds_active_provider_to_search_tool(tmp_path) -> None:
    """装配到应用的 search_knowledge 工具应使用传入的 active 检索提供者。"""
    source = FakeActiveSource(
        ActiveKnowledgeSnapshot(
            release_ids=(7,),
            chunks=(_chunk("policy#7", "邮箱客服：换货请联系 support@example.com。"),),
        )
    )
    provider = KnowledgeRetrieverProvider(
        settings=_settings(),
        active_source=source,
        project_root=tmp_path,
    )

    tools = build_tools(knowledge_provider=provider)
    result = json.loads(
        await tools["search_knowledge"].handler({"query": "邮箱客服"})
    )
    assert result["query"] == "邮箱客服"
    assert result["results"]
    assert result["results"][0]["source"] == "active.md"
    assert "support@example.com" in result["results"][0]["content"]
