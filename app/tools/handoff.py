"""转人工工具：terminal=True，执行成功后 Agent 循环立即结束本轮。"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm.base import ToolSpec
from app.tools.base import Tool, error_json


class HandoffToHumanArgs(BaseModel):
    """handoff_to_human 的入参。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reason: str = Field(min_length=1, description="转人工原因，简明扼要")


async def handoff_to_human(arguments: dict[str, Any]) -> str:
    """登记转人工请求。

    当前只返回结构化占位结果，真实工单/客服队列接入留到后续步骤。
    """
    try:
        args = HandoffToHumanArgs.model_validate(arguments)
    except ValidationError as exc:
        return error_json("参数校验失败", details=exc.errors(include_url=False))

    return json.dumps(
        {"status": "handoff_requested", "reason": args.reason},
        ensure_ascii=False,
    )


handoff_tool = Tool(
    spec=ToolSpec(
        name="handoff_to_human",
        description=(
            "用户明确要求转人工，或问题超出客服助手处理能力时调用，并填写原因。"
            "调用成功后本轮立即结束。"
        ),
        parameters=HandoffToHumanArgs.model_json_schema(),
    ),
    handler=handoff_to_human,
    terminal=True,
)
