"""Emit small JSON log events without recording prompts or tool arguments."""

import json
import logging
from contextvars import ContextVar, Token
from typing import Any

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def set_request_id(value: str) -> Token[str | None]:
    """Bind the request ID so downstream tool events can share the same trace key."""

    return _request_id.set(value)


def reset_request_id(token: Token[str | None]) -> None:
    _request_id.reset(token)


def log_event(
    logger: logging.Logger,
    level: int,
    event_name: str,
    **attributes: Any,
) -> None:
    """Write a structured event suitable for local logs and Cloud Logging."""

    request_id = _request_id.get()
    payload = {"event": event_name, **attributes}
    if request_id and "request_id" not in payload:
        payload["request_id"] = request_id
    logger.log(
        level,
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        ),
    )
