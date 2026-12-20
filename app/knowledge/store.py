"""离线知识管理的存储协议与记录模型。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol

from app.knowledge.models import PreparedDocument

ReleaseStatus = Literal["draft", "active", "archived"]  # 草稿 / 当前生效 / 历史归档
JobStatus = Literal["success", "unchanged", "failed"]  # 导入成功 / 内容未变化 / 失败


@dataclass(frozen=True)
class KnowledgeRelease:
    """一条知识发布版本的只读记录。"""

    id: int  # release 的数据库自增 id
    source_id: int  # 所属知识来源
    status: ReleaseStatus  # draft / active / archived
    fingerprint: str  # 这组文档快照的整批指纹
    created_at: datetime | None = None  # 创建时间
    activated_at: datetime | None = None  # 最近一次被发布/回滚为 active 的时间


@dataclass(frozen=True)
class DraftReleaseResult:
    """创建草稿发布版本后的事务结果。"""

    release_id: int  # 新建的草稿版本 id
    job_id: int  # 成功任务记录 id
    new_documents: int  # 本次新写入的文档快照数
    reused_documents: int  # 复用的已有文档快照数
    chunk_count: int  # 本次涉及的切片总数


class KnowledgeStore(Protocol):
    """离线知识管理所需的持久化接口。"""

    async def ensure_source(
        self, name: str, kind: str, location: str
    ) -> int:
        """按名称 upsert 来源，返回来源 id。

        name 是知识来源的自然唯一键；已存在时更新 kind 和 location。
        """
        ...

    async def get_reusable_release(
        self, source_id: int, fingerprint: str
    ) -> KnowledgeRelease | None:
        """查找内容指纹相同的草稿或激活版本，用于幂等导入。

        找到时返回已有 release（优先 active），没有返回 None；
        归档版本不会被当作可复用版本。
        """
        ...

    async def create_draft_release(
        self,
        source_id: int,
        fingerprint: str,
        documents: Sequence[PreparedDocument],
    ) -> DraftReleaseResult:
        """在单个事务中写入文档、切片、草稿发布版本与成功任务。

        文档按 snapshot_hash 去重：已有快照只复用文档 id，不重复写切片；
        新快照写入全部切片。最后把本次 release 关联到每份文档并记录
        success 任务，返回各项计数，失败时整个事务回滚。
        """
        ...

    async def record_job(
        self,
        source_id: int,
        status: JobStatus,
        release_id: int | None,
        stats: Mapping[str, Any],
        error: str | None,
    ) -> int:
        """记录一次导入任务，返回任务 id。

        release_id 可为空（失败任务没有发布版本）；stats 以 JSONB 保存；
        error 保存失败原因，成功/未变化任务通常为 None。
        """
        ...

    async def publish_release(self, release_id: int) -> None:
        """把草稿版本切换为唯一 active 版本。

        目标已 active 时幂等返回；目标 archived 时抛 KnowledgeReleaseError
        （应使用 rollback）；已有 active 版本会被改成 archived。
        """
        ...

    async def rollback_release(self, release_id: int) -> None:
        """把已归档版本重新切换为唯一 active 版本。

        目标已 active 时幂等返回；目标 draft 时抛 KnowledgeReleaseError
        （草稿应使用 publish）；当前 active 版本会被改成 archived。
        """
        ...
