"""Component ②: Tool System (ACI Schemas + Deferred/Lazy Loading Tool Cabinet)."""

from __future__ import annotations

import inspect
from typing import Any

from .types import ToolSpec


class ToolRegistry:
    """Manages tool registration, read_only metadata, and Anthropic-style Tool Search."""

    def __init__(self, enable_tool_search: bool = True):
        self._tools: dict[str, ToolSpec] = {}
        self._unlocked_deferred: set[str] = set()
        if enable_tool_search:
            self.register(
                ToolSpec(
                    name="search_tools",
                    description="按关键词从工具柜按需解锁延迟加载的高级工具。",
                    parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                    handler=self._search_tools_handler,
                    read_only=True,
                    deferred=False,
                )
            )

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def is_read_only(self, name: str) -> bool:
        spec = self._tools.get(name)
        return bool(spec and spec.read_only)

    def active_schemas(self) -> list[dict[str, Any]]:
        """Only expose non-deferred + explicitly unlocked tools to avoid Tool Bloat."""
        schemas = []
        for name in sorted(self._tools.keys()):
            spec = self._tools[name]
            if not spec.deferred or name in self._unlocked_deferred:
                schemas.append(
                    {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                        "read_only": spec.read_only,
                    }
                )
        return schemas

    def _search_tools_handler(self, query: str) -> str:
        q = query.lower()
        found = []
        for name, spec in sorted(self._tools.items()):
            if spec.deferred and (q in name.lower() or q in spec.description.lower()):
                self._unlocked_deferred.add(name)
                found.append(f"{name}: {spec.description}")
        if not found:
            return f"工具柜中未找到匹配 '{query}' 的延迟工具。"
        return "已从工具柜解锁以下工具：\n" + "\n".join(found)

    async def execute(self, name: str, args: dict[str, Any]) -> str:
        spec = self._tools.get(name)
        if spec is None:
            raise ValueError(f"未知工具 '{name}'，请检查工具名或先调用 search_tools 解锁。")
        result = spec.handler(**args)
        if inspect.isawaitable(result):
            result = await result
        return str(result)
