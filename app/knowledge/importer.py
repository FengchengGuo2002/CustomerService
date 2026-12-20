"""离线知识导入编排：校验清单、切片、幂等判断并写入草稿版本。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.knowledge.errors import KnowledgeImportError
from app.knowledge.models import load_manifest, prepare_import
from app.knowledge.store import KnowledgeStore

DEFAULT_SOURCE_NAME = "local-knowledge"  # 默认把本地文件登记为一个同名知识来源
SOURCE_KIND = "markdown_manifest"  # 当前支持的来源类型：带 manifest 的 Markdown 目录


@dataclass(frozen=True)
class ImportResult:
    """一次导入命令的结果摘要。"""

    status: Literal["success", "unchanged"]  # 新建草稿或命中相同指纹的已有版本
    source_id: int  # 知识来源 id
    release_id: int  # 新建或复用的发布版本 id
    job_id: int  # 本次写入的任务记录 id
    document_count: int  # 清单中的文档总数
    chunk_count: int  # 本次准备/写入的切片总数
    new_documents: int  # 本次新插入的文档快照数
    reused_documents: int  # 本次复用的已存在文档快照数
    fingerprint: str  # 整批文档的内容指纹


class KnowledgeImporter:
    """把本地知识清单导入为知识库草稿发布版本。"""

    def __init__(
        self,
        store: KnowledgeStore,
        source_name: str = DEFAULT_SOURCE_NAME,
    ) -> None:
        """注入持久化实现和来源名称。

        初始化和 `import_manifest` 都不直接读取数据库连接，数据库访问全部
        通过 `store` 接口完成，因此测试中可以替换成内存实现。
        """
        self._store = store
        self._source_name = source_name

    async def import_manifest(self, manifest_path: Path) -> ImportResult:
        """导入清单；相同指纹已有草稿或激活版本时记录 unchanged。

        具体流程：
        1. 登记/更新知识来源，记录 manifest 所在目录作为 location；
        2. 读取清单、读取文档并切片，算出整批指纹（失败会写失败任务）；
        3. 如果来源下已有相同指纹的 draft/active 版本，只记录一条
           unchanged 任务并返回已有 release_id，不重复创建文档和切片；
        4. 否则在一个数据库事务中创建 draft 版本、写入文档快照/切片并记录
           success 任务；写入异常也会尽量记录 failed 任务。
        """
        manifest_path = Path(manifest_path)
        base_dir = manifest_path.resolve().parent
        source_id = await self._store.ensure_source(
            self._source_name,
            SOURCE_KIND,
            str(base_dir),
        )

        # 清单校验或文档读取/切片失败时，先写一条 failed 任务再向上抛出原异常
        try:
            manifest = load_manifest(manifest_path)
            prepared = prepare_import(manifest, base_dir)
        except KnowledgeImportError as exc:
            await self._record_failure(source_id, str(exc))
            raise

        # 相同指纹视为同一批内容，复用已有草稿/激活版本，避免重复导入
        existing = await self._store.get_reusable_release(
            source_id,
            prepared.fingerprint,
        )
        if existing is not None:
            stats = {
                "documents": len(prepared.documents),
                "chunks": prepared.chunk_count,
                "new_documents": 0,
                "reused_documents": len(prepared.documents),
            }
            job_id = await self._store.record_job(
                source_id,
                "unchanged",
                existing.id,
                stats,
                None,
            )
            return ImportResult(
                status="unchanged",
                source_id=source_id,
                release_id=existing.id,
                job_id=job_id,
                document_count=len(prepared.documents),
                chunk_count=prepared.chunk_count,
                new_documents=0,
                reused_documents=len(prepared.documents),
                fingerprint=prepared.fingerprint,
            )

        # 新内容会写成 draft 版本；此时还不会影响在线检索使用的 active 版本
        try:
            result = await self._store.create_draft_release(
                source_id,
                prepared.fingerprint,
                prepared.documents,
            )
        except Exception as exc:  # noqa: BLE001 - 数据库写入失败也要记录任务并转成业务错误
            # 写入事务已经回滚；这里额外尽力记录一条失败任务，方便排查
            await self._record_failure(source_id, f"知识库写入失败: {exc}")
            raise KnowledgeImportError(f"知识库写入失败: {exc}") from exc

        return ImportResult(
            status="success",
            source_id=source_id,
            release_id=result.release_id,
            job_id=result.job_id,
            document_count=len(prepared.documents),
            chunk_count=result.chunk_count,
            new_documents=result.new_documents,
            reused_documents=result.reused_documents,
            fingerprint=prepared.fingerprint,
        )

    async def _record_failure(self, source_id: int, error: str) -> None:
        """记录失败任务；记录本身失败时不覆盖原始导入错误。

        release_id 传 None，因为失败导入没有产生可关联的发布版本；
        如果数据库此时已经不可用，record_job 可能再次失败，直接忽略，
        让调用方看到更早发生的原始错误。
        """
        try:
            await self._store.record_job(source_id, "failed", None, {}, error)
        except Exception:  # noqa: BLE001 - 数据库不可用时无法再记录，上抛原错误
            pass
