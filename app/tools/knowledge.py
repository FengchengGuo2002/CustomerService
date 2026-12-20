"""知识检索工具：把知识层的检索结果以 JSON 返回给模型。"""

import json
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config.settings import get_settings
from app.llm.base import ToolSpec
from app.rag.retriever import DEFAULT_TOP_K
from app.tools.base import Tool, error_json
from app.tools.knowledge_runtime import KnowledgeRetrieverProvider


class SearchKnowledgeArgs(BaseModel):
    """search_knowledge 的入参。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=200, description="要检索的知识问题或关键词")


@lru_cache
def get_default_provider() -> KnowledgeRetrieverProvider:
    """没有应用级数据库装配时（测试/评测）使用的文件知识库检索器。"""
    return KnowledgeRetrieverProvider(settings=get_settings())


async def _search_with_provider(
    arguments: dict[str, Any], provider: KnowledgeRetrieverProvider
) -> str:
    """校验参数并调用指定提供者完成一次知识检索。"""
    try:
        args = SearchKnowledgeArgs.model_validate(arguments)
    except ValidationError as exc:
        return error_json("参数校验失败", details=exc.errors(include_url=False))

    try:
        retriever = await provider.get_retriever()
    except OSError as exc:
        return error_json("知识库不可用", details=str(exc))

    hits = await retriever.search(args.query, top_k=DEFAULT_TOP_K)
    return json.dumps(
        {"query": args.query, "results": [hit.to_dict() for hit in hits]},
        ensure_ascii=False,
    )


def _tool_spec() -> ToolSpec:
    """构造工具说明书；参数 JSON Schema 直接来自入参模型。"""
    return ToolSpec(
        name="search_knowledge",
        description=(
            "检索客服知识库（退换货、物流配送、发票售后等政策/FAQ），"
            "使用关键词与语义混合检索，返回相关片段、来源与相关性分数。"
            "回答政策类问题前使用；没有结果时如实告知用户。"
        ),
        parameters=SearchKnowledgeArgs.model_json_schema(),
    )


async def search_knowledge(arguments: dict[str, Any]) -> str:
    """默认 handler：使用配置驱动的默认检索器（文件知识库）。"""
    return await _search_with_provider(arguments, get_default_provider())


def create_search_knowledge_tool(
    provider: KnowledgeRetrieverProvider | None = None,
) -> Tool:
    """构造绑定指定检索提供者的 search_knowledge 工具。

    应用启动时传入带数据库 active 来源的 provider，使在线检索优先读取
    数据库发布版本；测试和评测不传 provider 时仍使用本地文件知识库。
    """
    selected_provider = provider

    async def handler(arguments: dict[str, Any]) -> str:
        provider = selected_provider or get_default_provider()
        return await _search_with_provider(arguments, provider)

    return Tool(spec=_tool_spec(), handler=handler)


search_knowledge_tool = create_search_knowledge_tool()
