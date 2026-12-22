"""应用配置：从环境变量 / .env 文件加载，集中管理可调参数。"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """所有配置项。

    环境变量名与字段名对应（不区分大小写），例如 LLM_API_KEY 会填到 llm_api_key。
    """

    # 配置来源：优先读环境变量，其次读项目根目录的 .env 文件
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # 忽略 .env 中未在这里声明的变量
    )

    # ---- 基础信息 ----
    app_name: str = "客服 Agent"
    environment: str = "development"
    debug: bool = False

    # ---- LLM 配置 ----
    llm_api_key: str = ""  # 模型 API Key，从 .env 注入，不要写进代码
    llm_base_url: str = "https://api.deepseek.com"  # OpenAI 兼容接口地址，可换其他厂商
    llm_model: str = "deepseek-chat"  # 模型名
    llm_timeout_seconds: float = 30.0  # 调用模型的超时时间（秒）
    llm_max_retries: int = Field(default=1, ge=0, le=5)  # 模型临时错误最多重试次数
    llm_retry_backoff_seconds: float = Field(default=0.5, ge=0)  # 首次重试等待秒数，之后指数退避
    llm_fallback_model: str = ""  # 备用模型名；为空表示不启用备用模型
    llm_fallback_base_url: str = ""  # 备用接口地址；为空时复用 llm_base_url
    llm_fallback_api_key: str = ""  # 备用 API Key；为空时复用 llm_api_key

    # ---- API 访问控制 ----
    api_auth_token: str = ""  # 为空时不鉴权（仅本地开发）；设置后 /api/chat 与 /metrics 需 Bearer Token
    rate_limit_per_minute: int = Field(default=60, ge=0)  # 单客户端 IP 每分钟对话请求上限；0 表示关闭

    # ---- 知识库配置 ----
    knowledge_dir: str = "knowledge"  # 本地知识库目录；相对路径按项目根目录解析
    embedding_base_url: str = "https://api.siliconflow.cn/v1"  # embedding 的 OpenAI 兼容接口地址
    embedding_api_key: str = ""  # embedding API Key；为空时只使用 BM25，不调用外部服务
    embedding_model: str = "BAAI/bge-m3"  # embedding 模型名
    embedding_timeout_seconds: float = Field(default=4.0, gt=0)  # 需小于工具超时，保证失败时来得及回退 BM25
    embedding_min_score: float = Field(default=0.55, ge=-1.0, le=1.0)  # 向量召回余弦相似度阈值

    # ---- 持久化配置 ----
    database_url: str = ""  # 为空时使用内存会话存储；PostgreSQL DSN，例如 postgresql://...

    # ---- 护栏配置 ----
    max_input_chars: int = 4000  # 单条用户消息最大字符数
    tool_timeout_seconds: float = 5.0  # 单次工具执行超时时间（秒）

    # ---- 上下文配置 ----
    context_max_messages: int = Field(default=20, ge=1)  # 单次模型调用最多保留的消息数（含 system 与当前轮）
    context_max_chars: int = Field(default=12000, ge=1)  # 单次模型调用最多保留的字符数（含 system 与当前轮）
    # ---- 长期记忆配置 ----
    context_summary_max_chars: int = Field(default=2000, ge=1)  # 会话摘要最大字符数
    context_memory_max_facts: int = Field(default=10, ge=0)  # 会话长期事实最大条数；0 表示不保留事实
    context_memory_max_value_chars: int = Field(default=200, ge=1)  # 单条长期事实值的最大字符数


@lru_cache
def get_settings() -> Settings:
    """返回全局唯一的 Settings 实例（lru_cache 保证只创建一次）。"""
    return Settings()
