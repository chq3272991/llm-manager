"""
proxy_request_log.py – Append-only log of final outbound request bodies after proxy merge.
"""

from __future__ import annotations

import json
import os
import threading
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, List

from chat_policy import summarize_proxy_injections
from file_tail import log_size, rotate_log, tail_lines

_UI_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(_UI_DIR, "proxy-requests.log")
_LOG_LOCK = threading.Lock()

_MAX_MESSAGE_CHARS = 30
# Roll over once the request log passes ~8 MB.
MAX_LOG_BYTES = 8 * 1024 * 1024
_ROTATE_KEEP = 2


def _timestamp() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def _truncate_content(value: Any) -> Any:
    if isinstance(value, str):
        if len(value) <= _MAX_MESSAGE_CHARS:
            return value
        return value[:_MAX_MESSAGE_CHARS] + "..."
    if isinstance(value, list):
        return [_truncate_content(item) for item in value]
    if isinstance(value, dict):
        return {k: _truncate_content(v) for k, v in value.items()}
    return value


def _sanitize_body(body: Dict[str, Any]) -> Dict[str, Any]:
    """Copy body for logging; shorten message text for readability."""
    out = deepcopy(body)
    messages = out.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if "content" in msg:
                msg["content"] = _truncate_content(msg.get("content"))
    return out


def _format_summary_lines(original: Dict[str, Any], final_body: Dict[str, Any]) -> List[str]:
    injected = summarize_proxy_injections(original, final_body)
    return [
        "--- 代理变化总结（以下由面板策略补全，客户端未传） ---",
        *injected,
    ]


def append_request(route: str, original_body: Dict[str, Any], final_body: Dict[str, Any]) -> None:
    """Write timestamp, truncated final JSON, and proxy injection summary."""
    safe = _sanitize_body(final_body)
    summary = _format_summary_lines(original_body, final_body)
    block = (
        f"[{_timestamp()}] POST {route}\n"
        f"--- 代理处理后最终请求参数（message 内容最多 {_MAX_MESSAGE_CHARS} 字） ---\n"
        + json.dumps(safe, ensure_ascii=False, indent=2)
        + "\n"
        + "\n".join(summary)
        + "\n\n"
    )
    with _LOG_LOCK:
        # Rotate before appending so the file never grows without bound.
        if log_size(LOG_PATH) >= MAX_LOG_BYTES:
            rotate_log(LOG_PATH, keep=_ROTATE_KEEP)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(block)


def read_tail(n_lines: int = 200) -> list[str]:
    with _LOG_LOCK:
        return tail_lines(LOG_PATH, n_lines)


def mark_session_start() -> None:
    with _LOG_LOCK:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"\n======== proxy started {_timestamp()} ========\n\n")
