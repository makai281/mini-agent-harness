"""Component ⑥: Output Parsing & Strict Schema Validation (Constrained Decoding Boundary)."""

from __future__ import annotations

import json
from typing import Any

from .types import ToolCall


class SchemaValidationError(ValueError):
    """Raised when a tool call violates required parameters or types."""


class OutputParser:
    """Validates structured tool calls and JSON outputs after model decoding."""

    @staticmethod
    def parse_json_object(raw_text: str) -> dict[str, Any]:
        try:
            obj = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(f"JSON 语法非法: {exc}") from exc
        if not isinstance(obj, dict):
            raise SchemaValidationError("顶层输出必须是 JSON Object。")
        return obj

    @staticmethod
    def validate_tool_call(call: ToolCall, schema: dict[str, Any] | None) -> None:
        if schema is None:
            raise SchemaValidationError(f"工具 '{call.name}' 不在当前可用工具列表中。")
        required = schema.get("parameters", {}).get("required", [])
        missing = [k for k in required if k not in call.args]
        if missing:
            raise SchemaValidationError(f"工具 '{call.name}' 缺少必填参数: {missing}")
