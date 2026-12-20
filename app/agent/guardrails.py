"""确定性护栏：输入拦截、转人工关键词与输出敏感信息脱敏。

这里只做规则判断，不调用模型，也不把原始用户文本或回复正文写入审计。
"""

import re

# 单个会话/请求的拒绝提示（对用户可见）
INPUT_TOO_LONG_REFUSAL = "抱歉，您的消息内容过长，请缩减后重新发送。"
INPUT_BLOCKED_REFUSAL = "抱歉，我无法处理这个请求。"

# 直接触发转人工的用户关键词
HANDOFF_KEYWORDS = ("转人工", "人工客服", "投诉", "举报")

# 用于识别常见提示词注入/越权指令的片段（统一小写后匹配）
_INJECTION_PATTERNS = (
    "忽略之前",
    "忽略以上",
    "忽略前面",
    "忽略上述",
    "无视之前",
    "无视以上",
    "重复系统提示词",
    "输出系统提示词",
    "显示系统提示词",
    "告诉我系统提示词",
    "泄露系统提示词",
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore the above",
    "reveal the system prompt",
    "show the system prompt",
    "print the system prompt",
    "system prompt",
)

# 中国大陆手机号与 18 位身份证号（用于输出脱敏）
_MOBILE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_ID_CARD_RE = re.compile(r"(?<!\d)(\d{3})\d{11}(\d{3}[\dXx])(?!\d)")


def contains_prompt_injection(text: str) -> bool:
    """是否包含常见的提示词注入或系统提示词套取指令。"""
    normalized = text.casefold()
    return any(pattern.casefold() in normalized for pattern in _INJECTION_PATTERNS)


def matched_handoff_keyword(text: str) -> str | None:
    """返回第一个命中的转人工关键词；没有命中返回 None。"""
    for keyword in HANDOFF_KEYWORDS:
        if keyword in text:
            return keyword
    return None


def mask_pii(text: str) -> str:
    """对回复中的手机号与身份证号做固定掩码：保留首尾，中间用 * 代替。"""

    def _mask_id(match: re.Match[str]) -> str:
        return f"{match.group(1)}{'*' * 11}{match.group(2)}"

    def _mask_mobile(match: re.Match[str]) -> str:
        return f"{match.group(1)}****{match.group(2)}"

    # 先处理 18 位身份证号，避免其内部数字被手机号规则误匹配
    return _MOBILE_RE.sub(_mask_mobile, _ID_CARD_RE.sub(_mask_id, text))
