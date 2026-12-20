"""订单查询工具：根据订单号读取 Mock 订单信息（只读）。"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm.base import ToolSpec
from app.tools.base import Tool, error_json
from app.tools.mock_data import MOCK_ORDERS


class GetOrderArgs(BaseModel):
    """get_order 的入参。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_id: str = Field(min_length=1, description="订单号，例如 1001")


async def get_order(arguments: dict[str, Any]) -> str:
    """查询订单；参数非法或订单不存在时返回错误 JSON。"""
    try:
        args = GetOrderArgs.model_validate(arguments)
    except ValidationError as exc:
        return error_json("参数校验失败", details=exc.errors(include_url=False))

    order = MOCK_ORDERS.get(args.order_id)
    if order is None:
        return error_json("订单不存在", order_id=args.order_id)
    return json.dumps(order, ensure_ascii=False)


get_order_tool = Tool(
    spec=ToolSpec(
        name="get_order",
        description="根据订单号查询订单状态、商品和金额（只读）。",
        parameters=GetOrderArgs.model_json_schema(),
    ),
    handler=get_order,
)
