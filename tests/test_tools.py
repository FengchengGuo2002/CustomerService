"""业务工具的单元测试：验证 Mock 查询、参数校验与转人工终端标记。"""

import json

from app.tools.handoff import handoff_tool
from app.tools.knowledge import search_knowledge_tool
from app.tools.logistics import get_logistics_tool
from app.tools.order import get_order_tool
from app.tools.registry import DEFAULT_TOOLS


async def test_registry_exposes_all_tools() -> None:
    """注册表应包含订单、物流、知识检索、转人工四个工具，并带完整的 JSON Schema。"""
    assert set(DEFAULT_TOOLS) == {
        "get_order",
        "get_logistics",
        "search_knowledge",
        "handoff_to_human",
    }
    for name, tool in DEFAULT_TOOLS.items():
        assert tool.spec.name == name
        assert tool.spec.parameters["type"] == "object"
        assert tool.spec.parameters["properties"]
    assert handoff_tool.terminal is True
    assert get_order_tool.terminal is False
    assert get_logistics_tool.terminal is False
    assert search_knowledge_tool.terminal is False


async def test_get_order_returns_mock_order() -> None:
    """订单号存在时返回 Mock 订单信息。"""
    result = json.loads(await get_order_tool.handler({"order_id": "1001"}))
    assert result["order_id"] == "1001"
    assert result["status"] == "已发货"
    assert result["items"] == [{"name": "机械键盘", "quantity": 1}]


async def test_get_order_not_found() -> None:
    """订单号不存在时返回错误 JSON，而不是抛异常。"""
    result = json.loads(await get_order_tool.handler({"order_id": "9999"}))
    assert result["error"] == "订单不存在"
    assert result["order_id"] == "9999"


async def test_get_order_rejects_invalid_arguments() -> None:
    """缺少订单号、空订单号或多余字段都返回参数校验错误。"""
    for arguments in ({}, {"order_id": ""}, {"order_id": "1001", "extra": "x"}):
        result = json.loads(await get_order_tool.handler(arguments))
        assert result["error"] == "参数校验失败"


async def test_get_logistics_returns_events() -> None:
    """订单有物流时返回承运商、运单号和轨迹。"""
    result = json.loads(await get_logistics_tool.handler({"order_id": "1001"}))
    assert result["order_id"] == "1001"
    assert result["tracking_no"] == "SF1001001001"
    assert [event["description"] for event in result["events"]] == [
        "已揽收",
        "运输中",
        "派送中",
    ]


async def test_get_logistics_without_shipment_returns_empty_events() -> None:
    """订单存在但暂无物流时返回空轨迹和说明，便于模型如实回复。"""
    result = json.loads(await get_logistics_tool.handler({"order_id": "1003"}))
    assert result["events"] == []
    assert "暂无物流信息" in result["message"]
    assert result["tracking_no"] is None


async def test_get_logistics_unknown_order() -> None:
    """查询不存在的订单物流时返回订单不存在。"""
    result = json.loads(await get_logistics_tool.handler({"order_id": "9999"}))
    assert result["error"] == "订单不存在"


async def test_handoff_tool_returns_requested_status() -> None:
    """转人工工具返回结构化登记结果，并校验必填原因。"""
    result = json.loads(await handoff_tool.handler({"reason": "用户要求人工客服"}))
    assert result == {"status": "handoff_requested", "reason": "用户要求人工客服"}

    invalid = json.loads(await handoff_tool.handler({}))
    assert invalid["error"] == "参数校验失败"


async def test_search_knowledge_returns_cited_chunks() -> None:
    """知识检索返回来源、标题、正文和分数，供模型标注引用。"""
    result = json.loads(await search_knowledge_tool.handler({"query": "退货运费谁承担"}))

    assert result["query"] == "退货运费谁承担"
    assert result["results"]
    first = result["results"][0]
    assert first["source"] == "退换货政策.md"
    assert first["title"] == "退换货政策"
    assert "运费" in first["content"]
    assert first["score"] > 0


async def test_search_knowledge_returns_empty_results() -> None:
    """知识库没有相关内容时返回空列表，由模型如实告知用户。"""
    result = json.loads(await search_knowledge_tool.handler({"query": "火星基地保修多久"}))

    assert result["results"] == []


async def test_search_knowledge_rejects_invalid_arguments() -> None:
    """缺少 query、空 query、超长 query 或多余字段都返回参数校验错误。"""
    for arguments in (
        {},
        {"query": ""},
        {"query": "x" * 201},
        {"query": "运费", "extra": "x"},
    ):
        result = json.loads(await search_knowledge_tool.handler(arguments))
        assert result["error"] == "参数校验失败"
