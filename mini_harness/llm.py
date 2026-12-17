"""Unified LLM adapters: zero-key MockLLM for tutorials + stdlib OpenAI-compatible HTTP client."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
import json
import os
import urllib.request
from typing import Any

from .resilience import TransientError
from .types import LLMResponse, Message, ToolCall, Usage


class BaseLLM(ABC):
    @abstractmethod
    async def generate(self, prompt: dict[str, Any]) -> LLMResponse:
        raise NotImplementedError


class MockLLM(BaseLLM):
    """Deterministic scripted LLM so anyone can run tutorials & tests offline with zero API keys."""

    def __init__(self, script: list[LLMResponse | Exception]):
        self._iter = iter(script)
        self.seen_prompts: list[dict[str, Any]] = []

    async def generate(self, prompt: dict[str, Any]) -> LLMResponse:
        self.seen_prompts.append(prompt)
        item = next(self._iter)
        if isinstance(item, Exception):
            raise item
        return item


class OpenAICompatibleLLM(BaseLLM):
    """Zero-dependency HTTP adapter using Python stdlib urllib (works with OpenAI / DeepSeek / vLLM)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: int = 60,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_sec = timeout_sec

    def _call_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 500, 502, 503, 504}:
                raise TransientError(f"HTTP {exc.code}") from exc
            raise

    async def generate(self, prompt: dict[str, Any]) -> LLMResponse:
        messages = []
        for m in prompt["messages"]:
            assert isinstance(m, Message)
            item: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.tool_call_id:
                item["tool_call_id"] = m.tool_call_id
            if m.tool_calls:
                item["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                    for c in m.tool_calls
                ]
            messages.append(item)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in prompt.get("tools", [])
        ]
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools

        data = await asyncio.to_thread(self._call_sync, payload)
        choice = data["choices"][0]
        msg = choice["message"]
        calls = [
            ToolCall(
                id=tc["id"],
                name=tc["function"]["name"],
                args=json.loads(tc["function"]["arguments"] or "{}"),
            )
            for tc in msg.get("tool_calls", [])
        ]
        u = data.get("usage", {})
        cached = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        return LLMResponse(
            text=msg.get("content") or "",
            tool_calls=calls,
            usage=Usage(
                input_tokens=u.get("prompt_tokens", 0),
                output_tokens=u.get("completion_tokens", 0),
                cache_read_tokens=cached,
            ),
            finish_reason=choice.get("finish_reason", "stop"),
        )
