"""Prometheus 指标定义：使用独立的 CollectorRegistry，便于测试隔离。"""

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

# 工具名是有限集合；未知工具名归到 unknown，避免标签基数失控
ALLOWED_TOOLS = frozenset(
    {"get_order", "get_logistics", "search_knowledge", "handoff_to_human"}
)


def normalize_tool_name(tool_name: str) -> str:
    """把任意工具名限制在已知集合内，防止指标标签无限增长。"""
    return tool_name if tool_name in ALLOWED_TOOLS else "unknown"


class Metrics:
    """一个应用实例持有的进程内指标集合。"""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests = Counter(
            "agent_http_requests_total",
            "HTTP 请求总数",
            ["method", "status"],
            registry=self.registry,
        )
        self.http_request_duration = Histogram(
            "agent_http_request_duration_seconds",
            "HTTP 请求耗时（秒）",
            ["method"],
            registry=self.registry,
        )
        self.llm_requests = Counter(
            "agent_llm_requests_total",
            "模型调用总数",
            ["status"],
            registry=self.registry,
        )
        self.llm_request_duration = Histogram(
            "agent_llm_request_duration_seconds",
            "模型调用耗时（秒）",
            ["status"],
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "agent_llm_tokens_total",
            "模型 token 用量",
            ["kind"],
            registry=self.registry,
        )
        self.llm_fallbacks = Counter(
            "agent_llm_fallback_total",
            "主模型失败后切换到备用模型的次数",
            ["outcome"],
            registry=self.registry,
        )
        self.audit_events = Counter(
            "agent_audit_events_total",
            "审计事件总数",
            ["event_type"],
            registry=self.registry,
        )
        self.turns = Counter(
            "agent_turns_total",
            "对话轮次结果数",
            ["outcome"],
            registry=self.registry,
        )
        self.tool_calls = Counter(
            "agent_tool_calls_total",
            "工具调用总数",
            ["tool", "result"],
            registry=self.registry,
        )

    def render(self) -> tuple[bytes, str]:
        """返回 Prometheus 文本格式的指标内容与 Content-Type。"""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
