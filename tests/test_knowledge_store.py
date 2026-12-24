"""PostgreSQL 知识库导入、发布、回滚和 CLI 集成测试。"""

import json
import os
import shutil
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.db.database import Database
from app.db.knowledge_store import PostgresKnowledgeStore
from app.eval.retrieval import (
    DEFAULT_CASES_PATH,
    DEFAULT_KNOWLEDGE_DIR,
    evaluate_retrieval,
    load_retrieval_cases,
)
from app.knowledge.__main__ import run_cli
from app.knowledge.errors import KnowledgeImportError
from app.knowledge.importer import KnowledgeImporter
from app.rag.retriever import KnowledgeRetriever, load_knowledge_chunks
from app.tools.knowledge import create_search_knowledge_tool
from app.tools.knowledge_runtime import KnowledgeRetrieverProvider

TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://agent:agent@localhost:5432/customer_service_test?connect_timeout=2",
)


@pytest.fixture
async def database():
    """连接测试库并清空知识库相关表；数据库不可用时跳过。"""
    db = Database(TEST_DATABASE_URL)
    try:
        await db.open()
    except Exception as exc:  # noqa: BLE001 - 环境不可用就跳过集成测试
        await db.close()
        pytest.skip(f"PostgreSQL 测试库不可用: {exc}")
    async with db.connection() as conn:
        await conn.execute(
            """
            TRUNCATE knowledge_jobs, knowledge_release_documents,
                knowledge_releases, knowledge_chunks, knowledge_documents,
                knowledge_sources
            RESTART IDENTITY CASCADE
            """
        )
    yield db
    await db.close()


def _copy_knowledge(tmp_path: Path) -> Path:
    """把仓库现有知识文档与清单复制到临时目录，避免修改真实文档。"""
    source_dir = Path("knowledge")
    target_dir = tmp_path / "knowledge"
    target_dir.mkdir()
    for name in ("退换货政策.md", "物流与配送.md", "发票与售后.md"):
        shutil.copyfile(source_dir / name, target_dir / name)
    manifest = json.loads(
        (source_dir / "manifest.json").read_text(encoding="utf-8")
    )
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_path


async def _fetch_all(
    database: Database,
    sql: str,
    params: tuple[object, ...] = (),
) -> list[dict]:
    """执行查询并返回全部结果行。"""
    async with database.connection() as conn:
        cursor = await conn.execute(sql, params)
        return list(await cursor.fetchall())


async def _release_statuses(database: Database) -> dict[int, str]:
    """读取所有发布版本的状态。"""
    rows = await _fetch_all(
        database,
        "SELECT id, status FROM knowledge_releases ORDER BY id",
    )
    return {int(row["id"]): row["status"] for row in rows}


async def _active_refund_contents(database: Database) -> list[str]:
    """读取当前激活发布版本中退换货政策文档的切片正文。"""
    rows = await _fetch_all(
        database,
        """
        SELECT c.content
        FROM knowledge_release_documents rd
        JOIN knowledge_releases r ON r.id = rd.release_id
        JOIN knowledge_documents d ON d.id = rd.document_id
        JOIN knowledge_chunks c ON c.document_id = d.id
        WHERE r.status = 'active' AND r.source_id = d.source_id
          AND d.doc_id = 'refund-policy'
        ORDER BY c.chunk_index
        """,
    )
    return [row["content"] for row in rows]


async def test_import_creates_draft_and_repeat_is_unchanged(
    database: Database,
    tmp_path: Path,
) -> None:
    """首次导入生成草稿与文档切片；重复导入记录 unchanged 且不增加数据。"""
    manifest_path = _copy_knowledge(tmp_path)
    store = PostgresKnowledgeStore(database)
    importer = KnowledgeImporter(store)

    first = await importer.import_manifest(manifest_path)
    assert first.status == "success"
    assert first.document_count == 3
    assert first.chunk_count == 9
    assert first.new_documents == 3
    assert first.reused_documents == 0

    assert len(
        await _fetch_all(database, "SELECT id FROM knowledge_documents")
    ) == 3
    assert len(
        await _fetch_all(database, "SELECT id FROM knowledge_chunks")
    ) == 9
    assert await _release_statuses(database) == {first.release_id: "draft"}
    jobs = await _fetch_all(
        database,
        "SELECT status, release_id FROM knowledge_jobs ORDER BY id",
    )
    assert [(row["status"], int(row["release_id"])) for row in jobs] == [
        ("success", first.release_id)
    ]

    second = await importer.import_manifest(manifest_path)
    assert second.status == "unchanged"
    assert second.release_id == first.release_id
    assert second.new_documents == 0
    assert second.reused_documents == 3
    assert len(
        await _fetch_all(database, "SELECT id FROM knowledge_documents")
    ) == 3
    assert len(
        await _fetch_all(database, "SELECT id FROM knowledge_chunks")
    ) == 9
    assert len(
        await _fetch_all(database, "SELECT id FROM knowledge_releases")
    ) == 1
    jobs = await _fetch_all(
        database,
        "SELECT status FROM knowledge_jobs ORDER BY id",
    )
    assert [row["status"] for row in jobs] == ["success", "unchanged"]


async def test_publish_new_version_and_rollback_restore_old_chunks(
    database: Database,
    tmp_path: Path,
) -> None:
    """修改文档后生成新旧版本；发布切换唯一 active，回滚恢复旧切片。"""
    manifest_path = _copy_knowledge(tmp_path)
    store = PostgresKnowledgeStore(database)
    importer = KnowledgeImporter(store)

    first = await importer.import_manifest(manifest_path)
    await store.publish_release(first.release_id)
    assert await _release_statuses(database) == {first.release_id: "active"}

    refund_path = manifest_path.parent / "退换货政策.md"
    refund_path.write_text(
        refund_path.read_text(encoding="utf-8")
        + "\n\n## 新增条款\n\n测试新增内容，用于验证版本切换。\n",
        encoding="utf-8",
    )
    second = await importer.import_manifest(manifest_path)
    assert second.status == "success"
    assert second.release_id != first.release_id
    assert second.new_documents == 1
    assert second.reused_documents == 2
    assert second.chunk_count == 10
    assert await _release_statuses(database) == {
        first.release_id: "active",
        second.release_id: "draft",
    }

    await store.publish_release(second.release_id)
    assert await _release_statuses(database) == {
        first.release_id: "archived",
        second.release_id: "active",
    }
    active_contents = await _active_refund_contents(database)
    assert any("测试新增内容" in content for content in active_contents)

    await store.rollback_release(first.release_id)
    assert await _release_statuses(database) == {
        first.release_id: "active",
        second.release_id: "archived",
    }
    restored_contents = await _active_refund_contents(database)
    assert not any("测试新增内容" in content for content in restored_contents)
    assert any("买家承担" in content for content in restored_contents)


async def test_invalid_import_records_failed_job_and_keeps_active_release(
    database: Database,
    tmp_path: Path,
) -> None:
    """清单非法时记录失败任务，当前激活版本和文档切片保持不变。"""
    manifest_path = _copy_knowledge(tmp_path)
    store = PostgresKnowledgeStore(database)
    importer = KnowledgeImporter(store)

    first = await importer.import_manifest(manifest_path)
    await store.publish_release(first.release_id)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["documents"][0].pop("owner")
    broken_path = manifest_path.parent / "broken-manifest.json"
    broken_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(KnowledgeImportError, match="manifest 校验失败"):
        await importer.import_manifest(broken_path)

    assert await _release_statuses(database) == {first.release_id: "active"}
    assert len(
        await _fetch_all(database, "SELECT id FROM knowledge_documents")
    ) == 3
    assert len(
        await _fetch_all(database, "SELECT id FROM knowledge_chunks")
    ) == 9
    jobs = await _fetch_all(
        database,
        "SELECT status, release_id, error FROM knowledge_jobs ORDER BY id",
    )
    assert [row["status"] for row in jobs] == ["success", "failed"]
    assert jobs[1]["release_id"] is None
    assert jobs[1]["error"]


async def test_cli_import_publish_rollback_and_error_codes(
    database: Database,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI 输出 JSON，成功返回 0，未知发布版本返回非零。"""
    manifest_path = _copy_knowledge(tmp_path)
    settings = Settings(database_url=TEST_DATABASE_URL)

    code = await run_cli(
        ["import", "--manifest", str(manifest_path)],
        settings=settings,
    )
    assert code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "success"
    assert output["documents"] == 3
    assert output["chunks"] == 9
    first_release = int(output["release_id"])

    code = await run_cli(["publish", str(first_release)], settings=settings)
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "published",
        "release_id": first_release,
    }

    refund_path = manifest_path.parent / "退换货政策.md"
    refund_path.write_text(
        refund_path.read_text(encoding="utf-8")
        + "\n\n## 新章节\n\nCLI 测试新增内容。\n",
        encoding="utf-8",
    )
    code = await run_cli(
        ["import", "--manifest", str(manifest_path)],
        settings=settings,
    )
    assert code == 0
    output = json.loads(capsys.readouterr().out)
    second_release = int(output["release_id"])

    code = await run_cli(["publish", str(second_release)], settings=settings)
    assert code == 0
    capsys.readouterr()
    code = await run_cli(["rollback", str(first_release)], settings=settings)
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "rolled_back",
        "release_id": first_release,
    }
    assert await _release_statuses(database) == {
        first_release: "active",
        second_release: "archived",
    }

    code = await run_cli(["publish", "999999"], settings=settings)
    assert code == 1
    assert "错误" in capsys.readouterr().err


async def test_cli_invalid_manifest_returns_nonzero_and_records_failure(
    database: Database,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI 导入非法清单时返回非零，并留下失败任务而不写入文档。"""
    manifest_path = _copy_knowledge(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["documents"][0].pop("owner")
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    settings = Settings(database_url=TEST_DATABASE_URL)

    code = await run_cli(
        ["import", "--manifest", str(manifest_path)],
        settings=settings,
    )
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "错误" in captured.err
    jobs = await _fetch_all(
        database,
        "SELECT status, error FROM knowledge_jobs ORDER BY id",
    )
    assert [row["status"] for row in jobs] == ["failed"]
    assert jobs[0]["error"]
    assert await _fetch_all(database, "SELECT id FROM knowledge_documents") == []
    assert await _fetch_all(database, "SELECT id FROM knowledge_releases") == []


async def test_cli_without_database_url_returns_config_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """未配置 DATABASE_URL 时命令明确报错并返回 2。"""
    code = await run_cli(["import"], settings=Settings(database_url=""))
    assert code == 2
    assert "DATABASE_URL" in capsys.readouterr().err


async def test_active_snapshot_and_online_search_follow_publish_and_rollback(
    database: Database,
    tmp_path: Path,
) -> None:
    """active 快照和在线检索随 publish/rollback 切换，无 active 时为空。"""
    manifest_path = _copy_knowledge(tmp_path)
    store = PostgresKnowledgeStore(database)
    importer = KnowledgeImporter(store)

    first = await importer.import_manifest(manifest_path)
    empty = await store.load_active_snapshot()
    assert empty.release_ids == ()
    assert empty.chunks == ()

    await store.publish_release(first.release_id)
    first_snapshot = await store.load_active_snapshot()
    assert first_snapshot.release_ids == (first.release_id,)
    assert len(first_snapshot.chunks) == 9
    assert any(
        chunk.source == "退换货政策.md" and "买家承担" in chunk.content
        for chunk in first_snapshot.chunks
    )

    refund_path = manifest_path.parent / "退换货政策.md"
    refund_path.write_text(
        refund_path.read_text(encoding="utf-8")
        + "\n\n## 新增条款\n\n测试新增内容，用于验证在线检索切换。\n",
        encoding="utf-8",
    )
    second = await importer.import_manifest(manifest_path)
    await store.publish_release(second.release_id)
    second_snapshot = await store.load_active_snapshot()
    assert second_snapshot.release_ids == (second.release_id,)
    assert any(
        "测试新增内容" in chunk.content for chunk in second_snapshot.chunks
    )

    # 在线工具通过 provider 读取 active 版本，不依赖本地 knowledge 目录
    settings = Settings(
        database_url=TEST_DATABASE_URL,
        embedding_api_key="",
        embedding_model="BAAI/bge-m3",
        knowledge_dir="knowledge",
    )
    provider = KnowledgeRetrieverProvider(
        settings=settings,
        active_source=store,
        project_root=tmp_path / "no-local-knowledge",
    )
    tool = create_search_knowledge_tool(provider)
    result = json.loads(await tool.handler({"query": "测试新增内容"}))
    assert any(
        "测试新增内容" in item["content"] for item in result["results"]
    )
    assert all(
        item["source"] == "退换货政策.md" for item in result["results"]
    )

    await store.rollback_release(first.release_id)
    rollback_snapshot = await store.load_active_snapshot()
    assert rollback_snapshot.release_ids == (first.release_id,)
    assert not any(
        "测试新增内容" in chunk.content for chunk in rollback_snapshot.chunks
    )


async def test_retrieval_eval_uses_active_provider_and_matches_file_bm25_baseline(
    database: Database,
    tmp_path: Path,
) -> None:
    """完整 80 条检索集可在 active provider 上运行，且无 active 时回退文件基线。"""
    manifest_path = _copy_knowledge(tmp_path)
    store = PostgresKnowledgeStore(database)
    importer = KnowledgeImporter(store)
    cases = load_retrieval_cases(DEFAULT_CASES_PATH)
    assert len(cases) == 80

    file_report = await evaluate_retrieval(
        cases,
        KnowledgeRetriever(load_knowledge_chunks(DEFAULT_KNOWLEDGE_DIR)),
        label="file-bm25",
    )
    settings = Settings(
        database_url=TEST_DATABASE_URL,
        embedding_api_key="",
        embedding_model="BAAI/bge-m3",
        knowledge_dir="knowledge",
    )

    fallback_provider = KnowledgeRetrieverProvider(
        settings=settings,
        active_source=store,
        project_root=tmp_path,
    )
    fallback_report = await evaluate_retrieval(
        cases,
        await fallback_provider.get_retriever(),
        label="fallback-bm25",
    )
    assert fallback_report.total == 80
    assert fallback_report.answerable == 60
    assert fallback_report.out_of_domain == 20
    assert fallback_report.hit_at_k == file_report.hit_at_k
    assert fallback_report.all_expected_hit_at_k == file_report.all_expected_hit_at_k
    assert fallback_report.mrr == file_report.mrr
    assert (
        fallback_report.out_of_domain_accuracy
        == file_report.out_of_domain_accuracy
    )

    first = await importer.import_manifest(manifest_path)
    await store.publish_release(first.release_id)
    active_provider = KnowledgeRetrieverProvider(
        settings=settings,
        active_source=store,
        project_root=tmp_path / "no-local-knowledge",
    )
    active_report = await evaluate_retrieval(
        cases,
        await active_provider.get_retriever(),
        label="active-bm25",
    )
    assert active_report.total == 80
    assert active_report.answerable == 60
    assert active_report.out_of_domain == 20
    assert active_report.hit_at_k == file_report.hit_at_k
    assert active_report.all_expected_hit_at_k == file_report.all_expected_hit_at_k
    assert active_report.mrr == file_report.mrr
    assert active_report.out_of_domain_accuracy == file_report.out_of_domain_accuracy

