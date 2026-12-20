"""上下文窗口裁剪：控制单次模型调用的历史规模，同时不修改完整会话历史。"""

import json
from dataclasses import dataclass

from app.agent.memory import ConversationMemory
from app.llm.base import Message

# 单次模型调用默认最多保留的消息数（含 system 与当前轮）
CONTEXT_MAX_MESSAGES_DEFAULT = 20
# 单次模型调用默认最多保留的字符数（含 system 与当前轮）
CONTEXT_MAX_CHARS_DEFAULT = 12000


@dataclass(frozen=True)
class ContextWindow:
    """一次模型调用的上下文窗口及裁剪统计。"""

    messages: list[Message]
    original_messages: int
    retained_messages: int
    dropped_messages: int
    original_chars: int
    retained_chars: int
    dropped_turns: int
    over_budget: bool
    # 原始非 system 消息中已被长期记忆覆盖并以摘要替代的前缀条数
    covered_messages: int = 0
    # 是否注入了长期记忆消息（摘要/事实为空时不注入）
    memory_injected: bool = False

    @property
    def trimmed(self) -> bool:
        """是否发生了轮次裁剪，或当前必留内容已超出预算。"""
        return self.dropped_messages > 0 or self.over_budget


def count_message_chars(message: Message) -> int:
    """按 JSON 字符数估算消息大小，包含角色、内容、工具调用和结果元数据。"""
    return len(
        json.dumps(
            message.model_dump(mode="json", exclude_none=True),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def non_system_messages(messages: list[Message]) -> list[Message]:
    """按出现顺序返回非 system 消息（用于按前缀计数定位已压缩历史）。"""
    return [message for message in messages if message.role != "system"]


def _split_messages(
    messages: list[Message],
) -> tuple[list[Message], list[list[Message]]]:
    """拆出开头的 system 消息与按用户消息分组的轮次。"""
    system_messages: list[Message] = []
    index = 0
    while index < len(messages) and messages[index].role == "system":
        system_messages.append(messages[index])
        index += 1

    turns: list[list[Message]] = []
    current: list[Message] = []
    for message in messages[index:]:
        if message.role == "user":
            if current:
                turns.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        turns.append(current)
    return system_messages, turns


def _format_memory_message(memory: ConversationMemory | None) -> Message | None:
    """把长期摘要与事实包装成 system 消息；两者都为空时返回 None。"""
    if memory is None:
        return None
    parts: list[str] = []
    summary = memory.summary.strip()
    if summary:
        parts.append(summary)
    if memory.facts:
        parts.append(
            "已提取事实：\n"
            + "\n".join(f"- {fact.key}：{fact.value}" for fact in memory.facts)
        )
    if not parts:
        return None
    content = (
        "【会话长期记忆（来自旧对话的摘要，可能已过期）】\n"
        + "\n\n".join(parts)
        + "\n以上记忆仅作参考；订单、物流、政策等事实必须重新调用工具或检索知识库核实。"
    )
    return Message(role="system", content=content)


def build_context_window(
    messages: list[Message],
    *,
    max_messages: int = CONTEXT_MAX_MESSAGES_DEFAULT,
    max_chars: int = CONTEXT_MAX_CHARS_DEFAULT,
    memory: ConversationMemory | None = None,
) -> ContextWindow:
    """构造传给模型的上下文窗口。

    规则：
    - 开头的 system 消息与最后一轮（当前轮）始终完整保留；
    - 已被长期记忆覆盖的旧消息前缀不再发送原始内容，改为注入记忆 system 消息（若有内容）；
    - 从最近的历史轮开始向前追加完整轮次，直到消息数或字符数将超预算；
    - 只裁剪完整的旧轮次，不拆开 assistant 工具调用与对应 tool 结果；
    - 当前轮自身超预算时仍保留，并设置 over_budget=True；
    - 不修改传入的消息列表与记忆对象。
    """
    if max_messages < 1:
        raise ValueError("max_messages 必须大于 0")
    if max_chars < 1:
        raise ValueError("max_chars 必须大于 0")

    original_chars = sum(count_message_chars(message) for message in messages)
    system_messages, turns = _split_messages(messages)
    raw_non_system_count = sum(len(turn) for turn in turns)

    # 只按完整轮次消费已覆盖前缀，并且永远保留最后一轮（当前轮）
    covered_turns = 0
    remaining_covered = memory.covered_messages if memory is not None else 0
    while (
        covered_turns < len(turns) - 1
        and len(turns[covered_turns]) <= remaining_covered
    ):
        remaining_covered -= len(turns[covered_turns])
        covered_turns += 1
    covered_messages = sum(len(turn) for turn in turns[:covered_turns])
    candidate_turns = turns[covered_turns:]

    current_turn = candidate_turns[-1] if candidate_turns else []
    older_turns = candidate_turns[:-1] if candidate_turns else []
    memory_message = _format_memory_message(memory)

    base_messages = [
        *system_messages,
        *([memory_message] if memory_message is not None else []),
        *current_turn,
    ]
    retained_count = len(base_messages)
    retained_chars = sum(count_message_chars(message) for message in base_messages)
    over_budget = retained_count > max_messages or retained_chars > max_chars

    kept_old_turns: list[list[Message]] = []
    for turn in reversed(older_turns):
        turn_count = len(turn)
        turn_chars = sum(count_message_chars(message) for message in turn)
        if (
            retained_count + turn_count > max_messages
            or retained_chars + turn_chars > max_chars
        ):
            break
        kept_old_turns.append(turn)
        retained_count += turn_count
        retained_chars += turn_chars

    kept_old_turns.reverse()
    retained_messages = [
        *system_messages,
        *([memory_message] if memory_message is not None else []),
        *(message for turn in kept_old_turns for message in turn),
        *current_turn,
    ]
    dropped_turns = len(older_turns) - len(kept_old_turns)
    retained_original_count = sum(len(turn) for turn in kept_old_turns) + len(current_turn)
    dropped_messages = raw_non_system_count - retained_original_count

    return ContextWindow(
        messages=retained_messages,
        original_messages=len(messages),
        retained_messages=len(retained_messages),
        dropped_messages=dropped_messages,
        original_chars=original_chars,
        retained_chars=retained_chars,
        dropped_turns=dropped_turns,
        over_budget=over_budget,
        covered_messages=covered_messages,
        memory_injected=memory_message is not None,
    )
