"""Lightweight, privacy-safe observability helpers (stdlib only).

Tracks per-call IDs via ContextVar so every log line inside a call carries
`call_id=<id>`, emits structured key=value events without phone numbers or
addresses, and maintains in-process counters exposed by `/ready`.
"""

from __future__ import annotations

import contextvars
import json
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

_CURRENT_CALL_ID: contextvars.ContextVar[str] = contextvars.ContextVar("call_id", default="-")

# Fields that must NEVER be emitted in logs for caller privacy and security.
_REDACTED_KEYS: frozenset[str] = frozenset(
    {
        "phone",
        "caller_number",
        "from",
        "from_",
        "to",
        "address",
        "customer_address",
        "token",
        "api_key",
        "secret",
        "authorization",
        "credential",
        "password",
    }
)


def new_call_id() -> str:
    """Generate a short correlation ID for a single voice call."""
    return f"call-{secrets.token_hex(4)}"


def set_call_id(call_id: str) -> contextvars.Token[str]:
    """Bind a call ID to the current async context."""
    return _CURRENT_CALL_ID.set(call_id)


def reset_call_id(token: contextvars.Token[str]) -> None:
    """Restore the previous call ID context."""
    _CURRENT_CALL_ID.reset(token)


def get_call_id() -> str:
    """Return the active call ID for the current async context."""
    return _CURRENT_CALL_ID.get()


class CallContextFilter(logging.Filter):
    """Attach `record.call_id` to every log record automatically."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.call_id = get_call_id()
        return True


def sanitize_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Drop or redact sensitive keys before logging structured event fields."""
    clean: dict[str, Any] = {}
    for key, value in fields.items():
        low = key.lower()
        if low in _REDACTED_KEYS or any(bad in low for bad in ("secret", "token", "api_key", "password", "address")):
            clean[key] = "[REDACTED]"
        else:
            clean[key] = value
    return clean


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> dict[str, Any]:
    """Emit a single-line structured JSON event with the current call_id."""
    payload = {
        "event": event,
        "call_id": get_call_id(),
        "ts": round(time.time(), 3),
        **sanitize_fields(fields),
    }
    logger.log(level, "EVENT %s", json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return payload


@dataclass
class ObservabilityMetrics:
    """Thread-safe in-process counters for calls, retries, and tool/LLM errors."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    calls_started: int = 0
    calls_completed: int = 0
    calls_rejected: int = 0
    duplicate_webhooks: int = 0
    tool_calls: int = 0
    tool_failures: int = 0
    llm_failures: int = 0
    storage_failures: int = 0

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + amount)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls_started": self.calls_started,
                "calls_completed": self.calls_completed,
                "calls_rejected": self.calls_rejected,
                "duplicate_webhooks": self.duplicate_webhooks,
                "tool_calls": self.tool_calls,
                "tool_failures": self.tool_failures,
                "llm_failures": self.llm_failures,
                "storage_failures": self.storage_failures,
            }

    def reset(self) -> None:
        with self._lock:
            self.calls_started = 0
            self.calls_completed = 0
            self.calls_rejected = 0
            self.duplicate_webhooks = 0
            self.tool_calls = 0
            self.tool_failures = 0
            self.llm_failures = 0
            self.storage_failures = 0


metrics = ObservabilityMetrics()
