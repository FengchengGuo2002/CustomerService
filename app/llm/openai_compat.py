"""OpenAI 兼容协议客户端：把本项目的数据结构转换成 chat/completions 格式。"""

import json
from typing import Any

from openai import AsyncOpenAI

from app.llm.base import LLMClient, LLMResponse, LLMUsage, Message, ToolCall, ToolSpec


class OpenAICompatibleLLM:
    """基于 OpenAI 兼容协议（chat/completions）的模型客户端。

    DeepSeek、通义千问（DashScope 兼容模式）等都提供 OpenAI 兼容接口，
    因此同一份实现通过 base_url / model 配置即可切换厂商。
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 0,
    ) -> None:
        """初始化模型客户端。

        Args:
            model: 模型名（如 deepseek-chat）。
            api_key: 模型 API Key。
            base_url: 兼容接口地址；None 时使用 OpenAI 官方地址。
            timeout: 单次请求超时秒数。
            max_retries: 传给 OpenAI SDK 的重试次数；默认 0，由上层 RetryingLLM 统一重试。
        """
        if not api_key:
            raise ValueError("缺少 LLM_API_KEY，请在 .env 中配置")
        self._model = model
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        """调用模型，并把返回结果转换成本项目的 LLMResponse。

        Args:
            messages: 完整对话历史。
            tools: 可用工具清单。

        Returns:
            包含文本内容和/或工具调用列表的 LLMResponse。
        """
        # 1. 组装请求体
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [self._to_openai_message(m) for m in messages],
            "temperature": 0.2,  # 客服场景用较低温度，保证回答稳定
        }
        if tools:
            # 工具清单需要包成 OpenAI 的 {"type": "function", "function": ...} 格式
            kwargs["tools"] = [
                {"type": "function", "function": spec.model_dump()} for spec in tools
            ]
        # 2. 发请求并取第一条候选回复
        response = await self._client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        # 3. 把 OpenAI 的 tool_calls 转成我们的 ToolCall（参数是 JSON 字符串，需解析）
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=self._parse_arguments(tc.function.arguments),
            )
            for tc in (message.tool_calls or [])
        ]
        return LLMResponse(
            content=message.content or "",
            tool_calls=tool_calls,
            usage=self._to_usage(getattr(response, "usage", None)),
        )

    @staticmethod
    def _to_usage(raw_usage: Any | None) -> LLMUsage | None:
        """把 OpenAI 兼容响应里的 usage 转成本项目的 LLMUsage。"""
        if raw_usage is None:
            return None
        input_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(raw_usage, "total_tokens", input_tokens + output_tokens) or 0
        )
        return LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _parse_arguments(raw: str | None) -> dict[str, Any]:
        """把模型返回的 JSON 字符串参数解析成 dict；解析失败则返回空字典。"""
        try:
            parsed = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _to_openai_message(message: Message) -> dict[str, Any]:
        """把本项目的 Message 转成 OpenAI 消息格式。"""
        if message.role == "tool":
            # 工具结果消息：必须带上 tool_call_id，模型靠它对应到那次调用
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }
        if message.role == "assistant":
            # assistant 消息可能同时有文本和工具调用
            payload: dict[str, Any] = {
                "role": "assistant",
                "content": message.content or None,
            }
            if message.tool_calls:
                payload["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            # 协议要求 arguments 是 JSON 字符串
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in message.tool_calls
                ]
            return payload
        # system / user 消息：直接透传角色和文本
        return {"role": message.role, "content": message.content}
