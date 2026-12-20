"""工具注册表：集中决定本轮对话向模型开放哪些工具。"""

from app.tools.base import Tool
from app.tools.knowledge_runtime import KnowledgeRetrieverProvider
from app.tools.handoff import handoff_tool
from app.tools.knowledge import create_search_knowledge_tool, search_knowledge_tool
from app.tools.logistics import get_logistics_tool
from app.tools.order import get_order_tool


def build_tools(
    knowledge_provider: KnowledgeRetrieverProvider | None = None,
) -> dict[str, Tool]:
    """构造工具名到 Tool 的映射。

    传入 knowledge_provider 时，search_knowledge 绑定该检索提供者（应用运行期
    使用数据库 active 版本优先的 provider）；不传时复用默认文件知识库工具。
    """
    knowledge_tool = (
        search_knowledge_tool
        if knowledge_provider is None
        else create_search_knowledge_tool(knowledge_provider)
    )
    tools = (get_order_tool, get_logistics_tool, knowledge_tool, handoff_tool)
    return {tool.spec.name: tool for tool in tools}


DEFAULT_TOOLS: dict[str, Tool] = build_tools()
