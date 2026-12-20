"""物流查询工具：根据订单号读取 Mock 物流轨迹（只读）。"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm.base import ToolSpec
from app.tools.base import Tool, error_json
from app.tools.mock_data import MOCK_LOGISTICS, MOCK_ORDERS


class GetLogisticsArgs(BaseModel):
    """get_logistics 的入参。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_id: str = Field(min_length=1, description="订单号，例如 1001")


async def get_logistics(arguments: dict[str, Any]) -> str:
    """查询物流；参数非法、订单不存在或暂无物流时返回结构化结果。"""
    try:
        args = GetLogisticsArgs.model_validate(arguments)
    except ValidationError as exc:
        return error_json("参数校验失败", details=exc.errors(include_url=False))

    order = MOCK_ORDERS.get(args.order_id)
    if order is None:
        return error_json("订单不存在", order_id=args.order_id)

    logistics = MOCK_LOGISTICS.get(args.order_id)
    if logistics is None:
        return json.dumps(
            {
                "order_id": args.order_id,
                "status": order["status"],
                "carrier": None,
                "tracking_no": None,
                "events": [],
                "message": "暂无物流信息，订单可能尚未发货",
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "order_id": args.order_id,
            "status": order["status"],
            **logistics,
        },
        ensure_ascii=False,
    )


get_logistics_tool = Tool(
    spec=ToolSpec(
        name="get_logistics",
        description="根据订单号查询承运商、运单号和物流轨迹（只读）。",
        parameters=GetLogisticsArgs.model_json_schema(),
    ),
    handler=get_logistics,
)
