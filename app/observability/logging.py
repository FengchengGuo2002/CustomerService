"""结构化 JSON 日志：只输出元数据，不输出完整消息、提示词或密钥。"""

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from app.observability.request_context import get_request_id

_LOGGER_NAME = "app"
_JSON_HANDLER_MARK = "_app_json_handler"


class JsonFormatter(logging.Formatter):
    """把日志记录格式化为单行 JSON。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None) or get_request_id()
        if request_id:
            payload["request_id"] = request_id
        for key, value in record.__dict__.items():
            if key in _RESERVED_ATTRS or key in payload:
                continue
            payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


_RESERVED_ATTRS = frozenset(logging.makeLogRecord({}).__dict__) | {
    "message",
    "asctime",
    _JSON_HANDLER_MARK,
}


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """为 app logger 配置 JSON 输出；重复调用不会重复添加 handler。"""
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    if not any(getattr(handler, _JSON_HANDLER_MARK, False) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        setattr(handler, _JSON_HANDLER_MARK, True)
        logger.addHandler(handler)
    return logger


def log_event(event: str, **fields: Any) -> None:
    """输出一条结构化事件日志；fields 会被合并进 JSON 顶层。"""
    logging.getLogger(_LOGGER_NAME).info(event, extra=fields)
