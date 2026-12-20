"""LLM 契约层：定义 Agent 与模型客户端之间交换的统一数据结构。

这里只定义“数据结构长什么样”和“客户端必须实现什么方法”，
不关心具体调用哪家模型。所有模型实现（如 OpenAICompatibleLLM、测试用 FakeLLM）
都遵循这里的定义，因此上层 Agent 循环无需改动就能切换模型。
"""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    """工具说明书：告诉模型有哪些工具可用、怎么传参。

    Attributes:
        name: 工具名，模型调用时用它来指认工具。
        description: 工具用途说明，帮助模型判断什么时候该用。
        parameters: 参数的 JSON Schema（type / properties / required 等）。
    """

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        # 默认是“无参数”的对象 Schema
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ToolCall(BaseModel):
    """模型发出的“我要调用某个工具”的意图。

    Attributes:
        id: 本次调用的唯一标识，工具结果消息要靠它对应回这次调用。
        name: 要调用的工具名。
        arguments: 模型生成的参数（已从 JSON 解析成 dict）。
    """

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """对话中的一条消息。

    Attributes:
        role: 消息角色。
            - system：系统提示词（设定 Agent 行为）
            - user：用户输入
            - assistant：模型回复，可能带工具调用
            - tool：工具执行结果
        content: 文本内容；tool 消息里是工具返回的文本（通常是 JSON）。
        tool_calls: assistant 消息携带的工具调用列表。
        tool_call_id: tool 消息专用，对应哪一次工具调用。
        name: tool 消息专用，记录是哪个工具的结果。
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMUsage(BaseModel):
    """一次模型调用的 token 用量；无法从模型返回中读取时为 None。"""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class LLMResponse(BaseModel):
    """一次模型调用的返回结果。

    要么是文本回复（content），要么是要调用的工具（tool_calls），可能同时存在。
    usage 是可选的 token 用量元数据，用于观测统计，不参与业务判断。
    """

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: LLMUsage | None = None


class LLMError(RuntimeError):
    """模型调用失败的基类；上层可据此做转人工降级。"""


class LLMTransientError(LLMError):
    """可重试的临时模型错误（连接、超时、限流、服务端 5xx）。"""


class LLMUnavailableError(LLMError):
    """重试耗尽或不可重试后，向上层表示模型不可用。"""


class LLMClient(Protocol):
    """模型客户端接口（协议）。

    Protocol 表示“结构化接口”：任何类只要实现了下面的 complete 方法，
    就能被当作 LLMClient 使用，不需要显式继承。
    """

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        """根据消息历史和可用工具，让模型给出下一步回复。

        Args:
            messages: 本次调用使用的对话消息（含 system / user / assistant / tool）。
            tools: 本次提供给模型的工具清单。

        Returns:
            模型的回复：文本内容，和/或它想执行的工具调用。
        """
        ...
