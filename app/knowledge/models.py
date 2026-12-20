"""离线知识管理的清单模型、切片准备与内容指纹计算。"""

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.knowledge.errors import KnowledgeImportError
from app.rag.chunking import chunk_markdown


class KnowledgeManifestDocument(BaseModel):
    """清单中的一份知识文档元数据。

    `extra="forbid"` 会拒绝清单里未定义的多余字段，避免字段名拼错被静默忽略；
    `str_strip_whitespace=True` 先去掉字符串首尾空白，再做非空校验。
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doc_id: str = Field(min_length=1)  # 文档的业务标识；内容变化后会生成新的文档版本
    path: str = Field(min_length=1)  # 相对于 manifest 所在目录的 Markdown 文件路径
    doc_type: str = Field(min_length=1)  # 文档类型，例如政策、FAQ、产品说明
    version: str = Field(min_length=1)  # 人工维护的文档版本号
    owner: str = Field(min_length=1)  # 文档负责人，便于追责和维护
    effective_from: date | None = None  # 生效开始日期，可选
    effective_to: date | None = None  # 生效结束日期，可选
    priority: int = 0  # 业务优先级标记，默认 0

    @model_validator(mode="after")
    def validate_dates(self) -> "KnowledgeManifestDocument":
        """生效开始日期不能晚于结束日期。"""
        if (
            self.effective_from is not None
            and self.effective_to is not None
            and self.effective_from > self.effective_to
        ):
            raise ValueError(f"effective_from 不能晚于 effective_to: {self.doc_id}")
        return self


class KnowledgeManifest(BaseModel):
    """知识库导入清单。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    schema_version: int = Field(default=1)  # 清单格式版本，目前只支持 1
    documents: list[KnowledgeManifestDocument] = Field(min_length=1)  # 至少一份文档

    @model_validator(mode="after")
    def validate_schema_and_unique(self) -> "KnowledgeManifest":
        """校验清单版本、doc_id 和 path 不重复。"""
        if self.schema_version != 1:
            raise ValueError("只支持 schema_version=1 的知识清单")
        doc_ids = [document.doc_id for document in self.documents]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("manifest 中存在重复 doc_id")
        paths = [document.path for document in self.documents]
        if len(paths) != len(set(paths)):
            raise ValueError("manifest 中存在重复 path")
        return self


@dataclass(frozen=True)
class PreparedChunk:
    """准备写入数据库的单个切片。"""

    chunk_id: str  # 切片在文档内的业务标识，例如“退换货政策#2”
    title: str  # 文档标题（来自 Markdown 标题）
    section: str  # 切片所属章节标题
    content: str  # 切片正文
    content_hash: str  # content 的 SHA-256，用于比较内容是否变化
    char_count: int  # content 的字符数


@dataclass(frozen=True)
class PreparedDocument:
    """已读取并切片的文档版本，等待写入数据库。"""

    doc_id: str  # 文档业务标识
    path: str  # 相对 manifest 目录的文档路径
    title: str  # 从 Markdown 第一个一级标题解析出的文档标题
    doc_type: str  # 文档类型
    version: str  # 文档版本号
    owner: str  # 文档负责人
    effective_from: date | None  # 生效开始日期
    effective_to: date | None  # 生效结束日期
    priority: int  # 业务优先级标记
    content_hash: str  # 整篇原文的 SHA-256
    metadata_hash: str  # 清单元数据的 SHA-256
    snapshot_hash: str  # 内容哈希与元数据哈希组合后的 SHA-256，代表一个文档快照
    chunks: tuple[PreparedChunk, ...]  # 该文档快照对应的全部切片


@dataclass(frozen=True)
class PreparedImport:
    """一次导入的完整内存结果与内容指纹。"""

    documents: tuple[PreparedDocument, ...]  # 按 doc_id 排序后的全部文档快照
    fingerprint: str  # 所有文档 doc_id + snapshot_hash 的总内容指纹
    chunk_count: int  # 全部文档的切片总数


def _sha256_text(text: str) -> str:
    """计算 UTF-8 文本的 SHA-256 十六进制摘要。

    文档内容、元数据、快照和整批指纹都复用这个方法；只要文本相同，
    得到的摘要就相同，因此摘要可以用于幂等判断和变更追踪。
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_validation_error(exc: ValidationError) -> str:
    """把 Pydantic 校验错误整理成便于 CLI 阅读的错误文本。

    例如把 `documents.0.path` 字段的错误拼成“字段路径: 错误原因”，
    去掉文档 URL，避免 CLI 输出过长。
    """
    details = []
    for error in exc.errors(include_url=False):
        location = ".".join(str(part) for part in error["loc"])
        details.append(f"{location}: {error['msg']}")
    return "；".join(details)


def load_manifest(path: Path) -> KnowledgeManifest:
    """读取并校验 JSON 知识清单。

    依次完成文件读取、JSON 解析和 Pydantic 校验；任何一步失败都会抛出
    KnowledgeImportError，调用方（导入器/CLI）可以把错误展示给操作人。
    返回的是已校验的清单对象，此时文档内容还没有读取。
    """
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise KnowledgeImportError(f"manifest 文件不存在: {path}") from exc
    except OSError as exc:
        raise KnowledgeImportError(f"无法读取 manifest: {exc}") from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise KnowledgeImportError(f"manifest 不是合法 JSON: {exc}") from exc

    try:
        return KnowledgeManifest.model_validate(payload)
    except ValidationError as exc:
        raise KnowledgeImportError(f"manifest 校验失败: {_format_validation_error(exc)}") from exc


def _metadata_hash(document: KnowledgeManifestDocument) -> str:
    """按固定字段顺序计算文档元数据摘要，日期按 ISO 文本参与计算。

    `model_dump(mode="json")` 会把 date 转成 ISO 字符串；`sort_keys=True`
    和紧凑分隔符让同一份元数据总是生成相同的 JSON 文本，再对它求 SHA-256。
    因此路径、类型、版本、负责人、生效日期或优先级变化都会改变元数据哈希。
    """
    metadata = document.model_dump(mode="json")
    canonical = json.dumps(
        metadata,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256_text(canonical)


def prepare_import(manifest: KnowledgeManifest, base_dir: Path) -> PreparedImport:
    """读取清单中的文档文件，校验路径、切片并计算指纹。

    流程：
    1. 把 manifest 里的每个相对路径解析到知识库目录，并确认没有跳出该目录；
    2. 读取 UTF-8 原文，调用 `chunk_markdown` 切成标题/章节级别的切片；
    3. 计算内容哈希、元数据哈希、文档快照哈希；
    4. 按 doc_id 排序后计算整批指纹，供导入器判断内容是否与已有版本一致。

    返回的 PreparedImport 只包含内存数据，不写数据库。
    """
    root = Path(base_dir).resolve()
    prepared_documents: list[PreparedDocument] = []

    for document in manifest.documents:
        # 先做路径归一化，再检查它仍位于知识库根目录内，防止 ../ 越界读取
        file_path = (root / document.path).resolve()
        try:
            file_path.relative_to(root)
        except ValueError:
            raise KnowledgeImportError(
                f"文档路径超出知识库目录: {document.path}"
            ) from None
        if not file_path.is_file():
            raise KnowledgeImportError(f"知识文档不存在: {document.path}")

        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise KnowledgeImportError(
                f"无法读取知识文档 {document.path}: {exc}"
            ) from exc

        raw_chunks = chunk_markdown(text, document.path)
        if not raw_chunks:
            raise KnowledgeImportError(f"知识文档没有可用切片: {document.path}")

        # 每片内容单独算哈希，便于后续增量比较；同时保留标题和章节信息
        chunks = tuple(
            PreparedChunk(
                chunk_id=chunk.chunk_id,
                title=chunk.title,
                section=chunk.section,
                content=chunk.content,
                content_hash=_sha256_text(chunk.content),
                char_count=len(chunk.content),
            )
            for chunk in raw_chunks
        )
        # 三层哈希：原文哈希管内容，元数据哈希管清单字段，快照哈希管两者组合
        content_hash = _sha256_text(text)
        metadata_hash = _metadata_hash(document)
        prepared_documents.append(
            PreparedDocument(
                doc_id=document.doc_id,
                path=document.path,
                title=raw_chunks[0].title,
                doc_type=document.doc_type,
                version=document.version,
                owner=document.owner,
                effective_from=document.effective_from,
                effective_to=document.effective_to,
                priority=document.priority,
                content_hash=content_hash,
                metadata_hash=metadata_hash,
                snapshot_hash=_sha256_text(f"{content_hash}:{metadata_hash}"),
                chunks=chunks,
            )
        )

    # doc_id 排序保证拼接顺序稳定：只要整批文档快照没变化，指纹就不会变化
    prepared_documents.sort(key=lambda item: item.doc_id)
    fingerprint = _sha256_text(
        "\n".join(
            f"{document.doc_id}:{document.snapshot_hash}"
            for document in prepared_documents
        )
    )
    return PreparedImport(
        documents=tuple(prepared_documents),
        fingerprint=fingerprint,
        chunk_count=sum(len(document.chunks) for document in prepared_documents),
    )
