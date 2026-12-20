"""测试用假实现：不调用真实模型，按预设顺序返回响应。"""

from app.llm.base import LLMResponse, Message, ToolSpec


class FakeLLM:
    """按预设脚本返回响应的假模型，用于验证 Agent 循环逻辑。"""

    def __init__(self, responses: list[LLMResponse]) -> None:
        # 预设的响应队列，每次 complete 取出一个
        self._responses = list(responses)
        # 记录每次调用收到的消息和工具，便于测试断言
        self.calls: list[tuple[list[Message], list[ToolSpec]]] = []

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        """记录本次入参，并返回队列里的下一个响应。"""
        self.calls.append((list(messages), list(tools)))
        if not self._responses:
            raise AssertionError("FakeLLM 没有更多响应")
        return self._responses.pop(0)
