"""PostgreSQL 知识库存储实现：来源、文档版本、切片、发布版本与导入任务。"""

from collections.abc import Mapping, Sequence
from typing import Any

from psycopg.types.json import Jsonb

from app.db.database import Database
from app.knowledge.errors import KnowledgeReleaseError
from app.knowledge.models import PreparedDocument
from app.knowledge.store import (
    DraftReleaseResult,
    JobStatus,
    KnowledgeRelease,
)
from app.rag.models import ActiveKnowledgeSnapshot, KnowledgeChunk


def _release_from_row(row: Mapping[str, Any]) -> KnowledgeRelease:
    """把数据库行转换成知识发布版本记录。

    psycopg 的行对象可以按列名取值；这里只转换发布版本相关的列，
    时间列允许为空（例如 draft 版本还没有 activated_at）。
    """
    return KnowledgeRelease(
        id=int(row["id"]),
        source_id=int(row["source_id"]),
        status=row["status"],
        fingerprint=row["fingerprint"],
        created_at=row.get("created_at"),
        activated_at=row.get("activated_at"),
    )


class PostgresKnowledgeStore:
    """离线知识管理的 PostgreSQL 持久化实现。"""

    def __init__(self, database: Database) -> None:
        """保存数据库访问对象。

        这个类不长期持有连接；每个方法通过 `database.connection()`
        开启一个新的 async with 连接上下文，方法结束时连接会归还连接池。
        """
        self._database = database

    async def ensure_source(
        self, name: str, kind: str, location: str
    ) -> int:
        """按名称新增或更新来源，返回来源 id。

        `ON CONFLICT (name)` 表示 name 是知识来源的自然唯一键：
        第一次导入会插入新行；之后同一 name 再导入只更新 kind/location，
        不会改变已有来源 id，document/job 等历史记录仍能关联到它。
        """
        async with self._database.connection() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO knowledge_sources (name, kind, location)
                VALUES (%s, %s, %s)
                ON CONFLICT (name) DO UPDATE
                SET kind = EXCLUDED.kind, location = EXCLUDED.location
                RETURNING id
                """,
                (name, kind, location),
            )
            row = await cursor.fetchone()
            if row is None:
                raise RuntimeError("知识来源写入后没有返回 id")
            return int(row["id"])

    async def get_reusable_release(
        self, source_id: int, fingerprint: str
    ) -> KnowledgeRelease | None:
        """查找相同来源、相同指纹的草稿或激活版本。

        只接受 draft 和 active：前者表示之前导入过但还没发布，后者表示
        内容已经在线生效；archived 是历史版本，不作为幂等复用的目标。
        排序保证 active 优先于 draft，同一状态取最新 id，返回 None 表示
        需要创建新的草稿版本。
        """
        async with self._database.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT id, source_id, status, fingerprint, created_at, activated_at
                FROM knowledge_releases
                WHERE source_id = %s
                  AND fingerprint = %s
                  AND status IN ('draft', 'active')
                ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, id DESC
                LIMIT 1
                """,
                (source_id, fingerprint),
            )
            row = await cursor.fetchone()
        return _release_from_row(row) if row is not None else None

    async def create_draft_release(
        self,
        source_id: int,
        fingerprint: str,
        documents: Sequence[PreparedDocument],
    ) -> DraftReleaseResult:
        """在单个事务中写入文档版本、切片、草稿发布版本与成功任务。

        整个方法包在一个数据库事务中，任何一步抛错都会回滚全部写入，
        不会留下“有 release 没文档”或“有文档没 release”的半成品。

        处理逻辑：
        1. 先插入一条 status='draft' 的 release；
        2. 逐份文档插入 knowledge_documents（snapshot_hash 相同视为已存在）；
        3. 只有新插入的文档才继续插入 knowledge_chunks；
        4. 每份文档都写入 knowledge_release_documents，建立 release 与
           文档版本（含复用版本）的关联；
        5. 最后写入一条 status='success' 的导入任务并返回各计数。
        """
        async with self._database.connection() as conn:
            async with conn.transaction():
                # 第一步：创建草稿版本，此时还不会成为在线检索的 active 版本
                cursor = await conn.execute(
                    """
                    INSERT INTO knowledge_releases (source_id, status, fingerprint)
                    VALUES (%s, 'draft', %s)
                    RETURNING id
                    """,
                    (source_id, fingerprint),
                )
                release_row = await cursor.fetchone()
                if release_row is None:
                    raise RuntimeError("知识发布版本写入后没有返回 id")
                release_id = int(release_row["id"])

                new_documents = 0
                reused_documents = 0
                total_chunks = sum(len(document.chunks) for document in documents)
                chunk_count = total_chunks
                for document in documents:
                    # 第二步：同 (source, doc_id, snapshot_hash) 已存在时 DO NOTHING，
                    # 由 RETURNING 是否为空判断本次是新快照还是复用旧快照
                    cursor = await conn.execute(
                        """
                        INSERT INTO knowledge_documents (
                            source_id, doc_id, path, title, doc_type, version,
                            owner, content_hash, metadata_hash, snapshot_hash,
                            effective_from, effective_to, priority
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (source_id, doc_id, snapshot_hash) DO NOTHING
                        RETURNING id
                        """,
                        (
                            source_id,
                            document.doc_id,
                            document.path,
                            document.title,
                            document.doc_type,
                            document.version,
                            document.owner,
                            document.content_hash,
                            document.metadata_hash,
                            document.snapshot_hash,
                            document.effective_from,
                            document.effective_to,
                            document.priority,
                        ),
                    )
                    row = await cursor.fetchone()
                    if row is None:
                        # DO NOTHING 表示这个文档快照之前已经写过了，查出它的 id 复用；
                        # 相同快照的切片已经在库里，不需要再次执行 INSERT chunks
                        cursor = await conn.execute(
                            """
                            SELECT id FROM knowledge_documents
                            WHERE source_id = %s AND doc_id = %s
                              AND snapshot_hash = %s
                            """,
                            (
                                source_id,
                                document.doc_id,
                                document.snapshot_hash,
                            ),
                        )
                        existing = await cursor.fetchone()
                        if existing is None:
                            raise RuntimeError("知识文档版本已存在但无法读取")
                        document_id = int(existing["id"])
                        reused_documents += 1
                    else:
                        document_id = int(row["id"])
                        new_documents += 1
                        # 新文档快照才写入切片；chunk_index 从 0 开始，保持原文顺序
                        for index, chunk in enumerate(document.chunks):
                            await conn.execute(
                                """
                                INSERT INTO knowledge_chunks (
                                    document_id, chunk_index, chunk_id, title,
                                    section, content, content_hash, char_count
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                                """,
                                (
                                    document_id,
                                    index,
                                    chunk.chunk_id,
                                    chunk.title,
                                    chunk.section,
                                    chunk.content,
                                    chunk.content_hash,
                                    chunk.char_count,
                                ),
                            )

                    # 无论文档是新建还是复用，都要把它的版本关联到本次 release。
                    # 同一 release 可以引用多个文档快照，发布后它们共同构成知识集合。
                    await conn.execute(
                        """
                        INSERT INTO knowledge_release_documents (
                            release_id, document_id
                        )
                        VALUES (%s, %s)
                        """,
                        (release_id, document_id),
                    )

                # 任务统计：documents/chunks 是本次清单总量，new/reused 说明写入方式
                stats = {
                    "documents": len(documents),
                    "chunks": chunk_count,
                    "new_documents": new_documents,
                    "reused_documents": reused_documents,
                }
                cursor = await conn.execute(
                    """
                    INSERT INTO knowledge_jobs (
                        source_id, status, release_id, stats
                    )
                    VALUES (%s, 'success', %s, %s)
                    RETURNING id
                    """,
                    (source_id, release_id, Jsonb(stats)),
                )
                job_row = await cursor.fetchone()
                if job_row is None:
                    raise RuntimeError("知识导入任务写入后没有返回 id")
                job_id = int(job_row["id"])

        return DraftReleaseResult(
            release_id=release_id,
            job_id=job_id,
            new_documents=new_documents,
            reused_documents=reused_documents,
            chunk_count=chunk_count,
        )

    async def record_job(
        self,
        source_id: int,
        status: JobStatus,
        release_id: int | None,
        stats: Mapping[str, Any],
        error: str | None,
    ) -> int:
        """记录一次导入任务，返回任务 id。

        这个方法只插入一条 knowledge_jobs 记录，不创建/修改 release；
        `status='failed'` 时 release_id 可以为 None。`stats` 会转成 JSONB
        保存（例如 unchanged 时记录复用了多少文档和切片）。
        """
        async with self._database.connection() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO knowledge_jobs (
                    source_id, status, release_id, stats, error
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (source_id, status, release_id, Jsonb(dict(stats)), error),
            )
            row = await cursor.fetchone()
            if row is None:
                raise RuntimeError("知识导入任务写入后没有返回 id")
            return int(row["id"])

    async def publish_release(self, release_id: int) -> None:
        """把草稿发布版本切换为唯一 active 版本。

        在一个事务内完成：
        1. 用 FOR UPDATE 锁住目标 release，读取当前状态；
        2. 已经是 active 时直接返回（幂等）；
        3. 只有 draft 可以发布，archived 版本要走 rollback；
        4. 锁住该来源当前的 active 版本并改成 archived；
        5. 将目标改成 active 并写入 activated_at。

        锁的作用是防止两个并发 publish/rollback 把同一来源变成多个 active。
        """
        async with self._database.connection() as conn:
            async with conn.transaction():
                cursor = await conn.execute(
                    """
                    SELECT id, source_id, status
                    FROM knowledge_releases
                    WHERE id = %s
                    FOR UPDATE
                    """,
                    (release_id,),
                )
                target = await cursor.fetchone()
                if target is None:
                    raise KnowledgeReleaseError(f"发布版本不存在: {release_id}")
                if target["status"] == "active":
                    return
                if target["status"] != "draft":
                    raise KnowledgeReleaseError(
                        "只能发布 draft 版本；已归档版本请使用 rollback"
                    )

                source_id = int(target["source_id"])
                cursor = await conn.execute(
                    """
                    SELECT id
                    FROM knowledge_releases
                    WHERE source_id = %s AND status = 'active'
                    FOR UPDATE
                    """,
                    (source_id,),
                )
                active = await cursor.fetchone()
                if active is not None:
                    await conn.execute(
                        """
                        UPDATE knowledge_releases
                        SET status = 'archived'
                        WHERE id = %s
                        """,
                        (int(active["id"]),),
                    )
                await conn.execute(
                    """
                    UPDATE knowledge_releases
                    SET status = 'active', activated_at = now()
                    WHERE id = %s
                    """,
                    (release_id,),
                )

    async def rollback_release(self, release_id: int) -> None:
        """把已归档版本重新切换为唯一 active 版本。

        与 publish_release 类似，在事务中用 FOR UPDATE 锁住目标版本和来源
        当前 active 版本：目标必须是 archived，当前 active 会被归档，目标
        重新变为 active。目标已经是 active 时直接返回，draft 版本不能回滚。
        """
        async with self._database.connection() as conn:
            async with conn.transaction():
                cursor = await conn.execute(
                    """
                    SELECT id, source_id, status
                    FROM knowledge_releases
                    WHERE id = %s
                    FOR UPDATE
                    """,
                    (release_id,),
                )
                target = await cursor.fetchone()
                if target is None:
                    raise KnowledgeReleaseError(f"发布版本不存在: {release_id}")
                if target["status"] == "active":
                    return
                if target["status"] != "archived":
                    raise KnowledgeReleaseError("只能回滚到 archived 版本")

                source_id = int(target["source_id"])
                cursor = await conn.execute(
                    """
                    SELECT id
                    FROM knowledge_releases
                    WHERE source_id = %s AND status = 'active'
                    FOR UPDATE
                    """,
                    (source_id,),
                )
                active = await cursor.fetchone()
                if active is not None:
                    await conn.execute(
                        """
                        UPDATE knowledge_releases
                        SET status = 'archived'
                        WHERE id = %s
                        """,
                        (int(active["id"]),),
                    )
                await conn.execute(
                    """
                    UPDATE knowledge_releases
                    SET status = 'active', activated_at = now()
                    WHERE id = %s
                    """,
                    (release_id,),
                )

    async def load_active_snapshot(self) -> ActiveKnowledgeSnapshot:
        """读取当前全部 active 发布版本及其切片，供在线检索使用。

        两个查询放在同一事务里，并对 active release 行加 FOR SHARE 锁，
        避免读取过程中另一个 publish/rollback 改变结果；没有 active 版本
        时返回空快照（调用方会回退到本地文件检索）。
        """
        async with self._database.connection() as conn:
            async with conn.transaction():
                cursor = await conn.execute(
                    """
                    SELECT id, source_id, status, fingerprint,
                           created_at, activated_at
                    FROM knowledge_releases
                    WHERE status = 'active'
                    ORDER BY source_id, id
                    FOR SHARE
                    """
                )
                releases = [
                    _release_from_row(row) for row in await cursor.fetchall()
                ]
                release_ids = tuple(release.id for release in releases)
                if not release_ids:
                    return ActiveKnowledgeSnapshot(release_ids=(), chunks=())

                cursor = await conn.execute(
                    """
                    SELECT d.path AS source, c.chunk_id, c.title,
                           c.section, c.content
                    FROM knowledge_release_documents rd
                    JOIN knowledge_documents d ON d.id = rd.document_id
                    JOIN knowledge_chunks c ON c.document_id = d.id
                    WHERE rd.release_id = ANY(%s)
                    ORDER BY d.path, d.doc_id, c.chunk_index
                    """,
                    (list(release_ids),),
                )
                chunks = tuple(
                    KnowledgeChunk(
                        chunk_id=str(row["chunk_id"]),
                        source=str(row["source"]),
                        title=str(row["title"]),
                        section=str(row["section"]),
                        content=str(row["content"]),
                    )
                    for row in await cursor.fetchall()
                )
                return ActiveKnowledgeSnapshot(
                    release_ids=release_ids,
                    chunks=chunks,
                )
