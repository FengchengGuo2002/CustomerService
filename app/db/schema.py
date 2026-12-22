"""数据库表结构：普通幂等 SQL，不引入 ORM 或迁移框架。"""

from app.db.database import Database

# 下面的 SQL 只在数据库连接池打开时执行，用来创建缺失的表和索引。
# 常用 SQL 关键字：CREATE TABLE 建表；IF NOT EXISTS 已存在则跳过；CREATE INDEX 建索引；
# PRIMARY KEY 主键；NOT NULL 不允许为空；DEFAULT 默认值；REFERENCES 外键关联。
SCHEMA_STATEMENTS = (
    # 会话主表：一行代表一次会话，保存状态和转人工原因
    """
    CREATE TABLE IF NOT EXISTS conversations (
        -- 会话唯一标识；主键保证不重复
        conversation_id TEXT PRIMARY KEY,
        -- 会话状态：active=正常对话，waiting_human=等待人工
        status TEXT NOT NULL DEFAULT 'active',
        -- 转人工原因；没有转人工时为空
        handoff_reason TEXT,
        -- 时间字段使用带时区的时间；now() 取数据库当前时间
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        -- 乐观锁版本号；成功保存时递增，防止基于旧状态的并发覆盖
        version BIGINT NOT NULL DEFAULT 0
    )
    """,
    # 已有数据库可能没有 version 列，启动时幂等补齐
    """
    ALTER TABLE conversations
        ADD COLUMN IF NOT EXISTS version BIGINT NOT NULL DEFAULT 0
    """,
    # 消息表：一行代表一条消息（system/user/assistant/tool），按 id 自动编号排序
    """
    CREATE TABLE IF NOT EXISTS messages (
        -- BIGSERIAL 是自增整数，每插入一行自动生成下一个 id
        id BIGSERIAL PRIMARY KEY,
        -- 外键：conversation_id 必须指向存在的会话；删除会话时其消息自动级联删除
        conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
        -- 消息角色：system=系统提示词，user=用户，assistant=模型，tool=工具结果
        role TEXT NOT NULL,
        -- 消息正文；allow 空字符串（例如只有工具调用的 assistant 消息）
        content TEXT NOT NULL DEFAULT '',
        -- JSONB 以 JSON 语法保存工具调用列表，默认空数组 []
        tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
        -- 工具结果所对应的那次工具调用 id
        tool_call_id TEXT,
        -- 工具名（工具消息使用）
        name TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # 作为数据库手册，这里补上了给消息查询用的索引
    # 索引: 让“按会话查询消息、按 id 排序”不用扫描整张表；括号里是索引列，先按会话再按 id
    """
    CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
        ON messages (conversation_id, id)
    """,
    # 审计事件表：一行记录一次关键事件，只追加不覆盖
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        -- 自增主键
        id BIGSERIAL PRIMARY KEY,
        -- 事件所属会话
        conversation_id TEXT NOT NULL,
        -- 事件类型，例如 request_received、handoff_triggered
        event_type TEXT NOT NULL,
        -- 事件附加信息，以 JSON 保存，默认空对象 {}
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # 审计查询索引：按会话筛选后按 id 顺序读取事件
    """
    CREATE INDEX IF NOT EXISTS idx_audit_events_conversation_id
        ON audit_events (conversation_id, id)
    """,
    # 转人工率统计索引：按事件类型和创建时间筛选审计事件
    """
    CREATE INDEX IF NOT EXISTS idx_audit_events_event_type_created_at
        ON audit_events (event_type, created_at)
    """,
    # 会话长期记忆表：一行对应一个会话的摘要与已提取事实；原始消息仍保存在 messages
    """
    CREATE TABLE IF NOT EXISTS conversation_memories (
        -- 会话唯一标识；同时作为主键并级联跟随会话删除
        conversation_id TEXT PRIMARY KEY REFERENCES conversations(conversation_id) ON DELETE CASCADE,
        -- 旧对话的压缩摘要；没有摘要时为空字符串
        summary TEXT NOT NULL DEFAULT '',
        -- 已被摘要覆盖的原始非 system 消息前缀条数；保存的是计数而不是消息 ID
        covered_messages INTEGER NOT NULL DEFAULT 0 CHECK (covered_messages >= 0),
        -- 长期事实列表，JSONB 数组，每项为 {"key": "...", "value": "..."}
        facts JSONB NOT NULL DEFAULT '[]'::jsonb,
        -- 最近一次更新记忆的时间
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # 知识来源表：一行代表一个离线导入来源（例如本地 Markdown 目录）
    """
    CREATE TABLE IF NOT EXISTS knowledge_sources (
        id BIGSERIAL PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL,
        location TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # 知识文档版本表：同一份文档内容或元数据变化时新增一行，不覆盖历史版本
    """
    CREATE TABLE IF NOT EXISTS knowledge_documents (
        id BIGSERIAL PRIMARY KEY,
        source_id BIGINT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
        doc_id TEXT NOT NULL,
        path TEXT NOT NULL,
        title TEXT NOT NULL,
        doc_type TEXT NOT NULL,
        version TEXT NOT NULL,
        owner TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        metadata_hash TEXT NOT NULL,
        snapshot_hash TEXT NOT NULL,
        effective_from DATE,
        effective_to DATE,
        priority INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (source_id, doc_id, snapshot_hash)
    )
    """,
    # 知识切片表：一行代表某个文档版本的一个切片，随文档版本保留
    """
    CREATE TABLE IF NOT EXISTS knowledge_chunks (
        id BIGSERIAL PRIMARY KEY,
        document_id BIGINT NOT NULL REFERENCES knowledge_documents(id) ON DELETE CASCADE,
        chunk_index INTEGER NOT NULL,
        chunk_id TEXT NOT NULL,
        title TEXT NOT NULL,
        section TEXT NOT NULL,
        content TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        char_count INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (document_id, chunk_index)
    )
    """,
    # 知识发布版本表：draft=草稿，active=当前生效，archived=历史已归档
    """
    CREATE TABLE IF NOT EXISTS knowledge_releases (
        id BIGSERIAL PRIMARY KEY,
        source_id BIGINT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
        status TEXT NOT NULL DEFAULT 'draft'
            CHECK (status IN ('draft', 'active', 'archived')),
        fingerprint TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        activated_at TIMESTAMPTZ
    )
    """,
    # 同一个来源只能有一个 active 发布版本
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_knowledge_releases_active_per_source
        ON knowledge_releases (source_id)
        WHERE status = 'active'
    """,
    # 发布版本包含哪些文档版本
    """
    CREATE TABLE IF NOT EXISTS knowledge_release_documents (
        release_id BIGINT NOT NULL REFERENCES knowledge_releases(id) ON DELETE CASCADE,
        document_id BIGINT NOT NULL REFERENCES knowledge_documents(id) ON DELETE RESTRICT,
        PRIMARY KEY (release_id, document_id)
    )
    """,
    # 知识导入任务表：记录成功、未变化和失败的任务统计与错误原因
    """
    CREATE TABLE IF NOT EXISTS knowledge_jobs (
        id BIGSERIAL PRIMARY KEY,
        source_id BIGINT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
        status TEXT NOT NULL
            CHECK (status IN ('success', 'unchanged', 'failed')),
        release_id BIGINT REFERENCES knowledge_releases(id) ON DELETE SET NULL,
        stats JSONB NOT NULL DEFAULT '{}'::jsonb,
        error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # 按来源查询导入任务时使用
    """
    CREATE INDEX IF NOT EXISTS idx_knowledge_jobs_source_id
        ON knowledge_jobs (source_id, id)
    """,
)


async def ensure_schema(database: Database) -> None:
    """执行全部幂等建表语句。"""
    async with database.connection() as conn:
        # 逐条执行 DDL（建表/建索引语句）；IF NOT EXISTS 让重复启动也安全
        for statement in SCHEMA_STATEMENTS:
            await conn.execute(statement)
