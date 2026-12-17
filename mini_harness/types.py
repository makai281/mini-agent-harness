"""Core data structures shared across all 12 Agent Harness components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
import time


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    raw_json: str | None = None


@dataclass
class ToolSpec:
    """Tool metadata for Component ② (Tools) & Component ① (RW-Barrier)."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Awaitable[str] | str]
    read_only: bool = True
    sensitive: bool = False
    deferred: bool = False  # True => kept in tool cabinet until searched (Lazy Loading)


@dataclass
class Event:
    """Immutable append-only event (inspired by OpenHands V1 EventLog)."""

    step: int
    kind: str  # "user" | "assistant" | "tool_result" | "condensation" | "system"
    payload: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
