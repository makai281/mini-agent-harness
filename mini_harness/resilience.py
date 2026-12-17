"""Component ⑧: Error Classification & Tiered Recovery (Transient vs LLM-Recoverable)."""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


class TransientError(Exception):
    """Transient infra error (429/503/timeout): retry silently inside Harness, never pollute context."""


class UserActionRequiredError(Exception):
    """Missing info or approval: pause checkpoint and ask human."""


async def execute_with_retry(
    fn: Callable[[], Awaitable[T]],
    max_retries: int = 3,
    base_delay_sec: float = 0.05,
) -> T:
    """Exponential backoff strictly for TransientError."""
    for attempt in range(max_retries):
        try:
            return await fn()
        except TransientError:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(base_delay_sec * (2**attempt))
    raise RuntimeError("unreachable")
