"""工具抽象：把“工具说明书”和“执行函数”绑定在一起。"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from app.llm.base import ToolSpec


@dataclass(frozen=True)
class Tool:
    """一个可被模型调用的工具。

    Attributes:
        spec: 工具说明书，会作为工具清单发给模型。
        handler: 异步执行函数，接收模型给出的参数 dict，返回文本结果（通常是 JSON 字符串）。
        terminal: 执行成功后是否立即结束本轮 Agent 循环（例如转人工）。
    """

    spec: ToolSpec
    handler: Callable[[dict[str, Any]], Awaitable[str]]
    terminal: bool = False


def error_json(message: str, **details: Any) -> str:
    """构造统一的工具错误 JSON，把失败作为工具结果回传给模型。"""
    return json.dumps({"error": message, **details}, ensure_ascii=False)
