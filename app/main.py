"""FastAPI 应用入口：创建应用、注册路由，并按配置装配持久化依赖。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent.audit import InMemoryAuditSink
from app.agent.memory import InMemoryMemoryStore
from app.agent.store import InMemoryConversationStore
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.metrics import router as metrics_router
from app.api.rate_limit import RateLimiter
from app.config.settings import Settings, get_settings
from app.db.audit import PostgresAuditSink
from app.db.conversation_store import PostgresConversationStore
from app.db.database import Database
from app.db.knowledge_store import PostgresKnowledgeStore
from app.db.memory_store import PostgresMemoryStore
from app.observability.instrumentation import InstrumentedAuditSink
from app.observability.logging import configure_logging, log_event
from app.observability.metrics import Metrics
from app.observability.middleware import RequestContextMiddleware
from app.tools.knowledge_runtime import KnowledgeRetrieverProvider
from app.tools.registry import build_tools


def create_app(settings: Settings | None = None) -> FastAPI:
    """创建并配置 FastAPI 应用实例；可注入 Settings 便于测试。"""
    settings = settings or get_settings()
    configure_logging()
    metrics = Metrics()
    rate_limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not settings.api_auth_token:
            log_event("auth_disabled", environment=settings.environment)
        database: Database | None = None
        knowledge_source = None
        if settings.database_url:
            # 配置了数据库地址：必须成功连接并建表，失败则应用启动失败（不静默降级）
            database = Database(settings.database_url)
            await database.open()
            app.state.conversation_store = PostgresConversationStore(database)
            app.state.memory_store = PostgresMemoryStore(database)
            audit_sink = PostgresAuditSink(database)
            knowledge_source = PostgresKnowledgeStore(database)
        else:
            app.state.conversation_store = InMemoryConversationStore()
            app.state.memory_store = InMemoryMemoryStore()
            audit_sink = InMemoryAuditSink()
        app.state.audit_sink = InstrumentedAuditSink(audit_sink, metrics)
        app.state.database = database
        # 在线知识检索：数据库 active 版本优先；无 active/异常时回退 knowledge 目录
        knowledge_provider = KnowledgeRetrieverProvider(
            settings=settings,
            active_source=knowledge_source,
        )
        app.state.knowledge_provider = knowledge_provider
        app.state.tools = build_tools(knowledge_provider=knowledge_provider)
        try:
            yield
        finally:
            if database is not None:
                await database.close()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.metrics = metrics
    app.state.settings = settings
    app.state.rate_limiter = rate_limiter
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    # 健康检查路由：GET /health，用于探活
    app.include_router(health_router)
    # 对话路由：POST /api/chat
    app.include_router(chat_router)
    # 指标路由：GET /metrics，供 Prometheus 抓取
    app.include_router(metrics_router)
    return app


# 模块级应用对象，uvicorn 通过 "app.main:app" 加载它
app = create_app()
