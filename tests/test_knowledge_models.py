"""知识清单、切片准备和内容指纹的单元测试。"""

import json
from pathlib import Path

import pytest

from app.knowledge.errors import KnowledgeImportError
from app.knowledge.models import load_manifest, prepare_import


def _write_manifest(path: Path, documents: list[dict], schema_version: int = 1) -> Path:
    """写入测试用知识清单。"""
    path.write_text(
        json.dumps(
            {"schema_version": schema_version, "documents": documents},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _document(path: str = "guide.md", **overrides: object) -> dict:
    """生成一条合法的知识清单文档元数据。"""
    document = {
        "doc_id": "guide",
        "path": path,
        "doc_type": "policy",
        "version": "1.0",
        "owner": "customer-service",
    }
    document.update(overrides)
    return document


def test_prepare_real_manifest_produces_three_documents_and_nine_chunks() -> None:
    """仓库中的知识清单可切分为 3 个文档、9 个切片，且重复准备指纹一致。"""
    manifest_path = Path("knowledge/manifest.json")
    manifest = load_manifest(manifest_path)
    prepared = prepare_import(manifest, manifest_path.resolve().parent)

    assert len(prepared.documents) == 3
    assert prepared.chunk_count == 9
    assert {document.doc_id for document in prepared.documents} == {
        "invoice-after-sales",
        "refund-policy",
        "shipping-delivery",
    }
    assert all(document.chunks for document in prepared.documents)
    assert all(document.title for document in prepared.documents)

    again = prepare_import(manifest, manifest_path.resolve().parent)
    assert again.fingerprint == prepared.fingerprint


def test_load_manifest_rejects_missing_required_field(tmp_path: Path) -> None:
    """缺少必填字段时返回可读的清单校验错误。"""
    documents = [_document()]
    documents[0].pop("owner")
    manifest_path = _write_manifest(tmp_path / "manifest.json", documents)

    with pytest.raises(KnowledgeImportError, match="manifest 校验失败"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_duplicate_doc_id(tmp_path: Path) -> None:
    """同一个清单中不能出现重复 doc_id。"""
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        [_document("a.md"), _document("b.md", doc_id="guide")],
    )

    with pytest.raises(KnowledgeImportError, match="重复 doc_id"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_invalid_date_range(tmp_path: Path) -> None:
    """生效开始日期不能晚于结束日期。"""
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        [
            _document(
                "guide.md",
                effective_from="2026-02-01",
                effective_to="2026-01-01",
            )
        ],
    )

    with pytest.raises(KnowledgeImportError, match="effective_from"):
        load_manifest(manifest_path)


def test_prepare_import_rejects_missing_file_and_path_traversal(
    tmp_path: Path,
) -> None:
    """不存在文件和越过知识库目录的路径都会被拒绝。"""
    base_dir = tmp_path / "knowledge"
    base_dir.mkdir()
    (tmp_path / "outside.md").write_text("# 外部文档\n\n内容。", encoding="utf-8")

    for path_value, expected in (
        ("missing.md", "知识文档不存在"),
        ("../outside.md", "超出知识库目录"),
    ):
        manifest = load_manifest(
            _write_manifest(
                base_dir / "manifest.json",
                [_document(path_value)],
            )
        )
        with pytest.raises(KnowledgeImportError, match=expected):
            prepare_import(manifest, base_dir)


def test_fingerprint_changes_when_content_or_metadata_changes(
    tmp_path: Path,
) -> None:
    """正文或元数据变化都会改变文档快照和整体指纹，正文不变时内容哈希不变。"""
    base_dir = tmp_path / "knowledge"
    base_dir.mkdir()
    doc_path = base_dir / "guide.md"
    doc_path.write_text("# 指南\n\n## 规则\n\n原始内容。", encoding="utf-8")
    manifest_path = _write_manifest(base_dir / "manifest.json", [_document()])

    original = prepare_import(load_manifest(manifest_path), base_dir)
    original_doc = original.documents[0]

    metadata_changed = _write_manifest(
        base_dir / "manifest.json",
        [_document(priority=99)],
    )
    metadata_result = prepare_import(load_manifest(metadata_changed), base_dir)
    assert metadata_result.fingerprint != original.fingerprint
    assert metadata_result.documents[0].content_hash == original_doc.content_hash
    assert metadata_result.documents[0].metadata_hash != original_doc.metadata_hash

    doc_path.write_text("# 指南\n\n## 规则\n\n修改后的内容。", encoding="utf-8")
    content_result = prepare_import(load_manifest(metadata_changed), base_dir)
    assert content_result.fingerprint != metadata_result.fingerprint
    assert content_result.documents[0].content_hash != original_doc.content_hash
