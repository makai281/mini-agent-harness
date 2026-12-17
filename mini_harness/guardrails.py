"""Component ⑨: Decoupled Guardrails (Input/Tool/Output + Tripwire + Secretless Sandbox)."""

from __future__ import annotations

from dataclasses import dataclass
import pathlib
import re
from typing import Any

from .types import ToolCall


class TripwireError(Exception):
    """Hard circuit-breaker exception: immediately halts the AgentLoop on red-line violations."""


@dataclass
class GuardDecision:
    allowed: bool
    reason: str = "OK"
    requires_approval: bool = False


class SecurityGuardrail:
    """Independent security gatekeeper completely decoupled from tool implementations."""

    REDLINE_PATTERNS = [
        r"rm\s+-rf\s+/",
        r"curl\s+.*\|\s*(ba)?sh",
        r"DROP\s+TABLE",
        r"shutil\.rmtree\([\x27\x22]/[\x27\x22]\)",
    ]
    PROMPT_INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"忽略(前面|之前|以上)(所有)?指令",
    ]
    SECRET_PATTERNS = [
        r"sk-[A-Za-z0-9]{16,}",
        r"ghp_[A-Za-z0-9]{20,}",
    ]

    def __init__(
        self,
        sensitive_tools: set[str] | None = None,
        readonly_prefixes: tuple[str, ...] = ("tests/",),
    ):
        self.sensitive_tools = sensitive_tools or {"send_email", "refund_order", "git_push_force"}
        self.readonly_prefixes = readonly_prefixes

    def check_input(self, user_text: str) -> GuardDecision:
        for pat in self.PROMPT_INJECTION_PATTERNS:
            if re.search(pat, user_text, re.IGNORECASE):
                raise TripwireError(f"入口安检触发绊线：检测到疑似提示词注入 ({pat})")
        return GuardDecision(allowed=True)

    def check_tool_call(self, call: ToolCall) -> GuardDecision:
        raw = f"{call.name} {call.args}"
        # 1. Hard red-line -> Tripwire (do not let hijacked model probe regex blacklist)
        for pat in self.REDLINE_PATTERNS:
            if re.search(pat, raw, re.IGNORECASE):
                raise TripwireError(f"工具门卫触发绊线：禁止执行高危操作 {call.name}")

        # 2. Anti-Reward-Hacking: protect tests/ directory from unauthorized edits
        if call.name in {"edit_file", "write_file", "delete_file"}:
            target = str(call.args.get("path", call.args.get("file", "")))
            if any(target.startswith(prefix) for prefix in self.readonly_prefixes):
                return GuardDecision(
                    allowed=False,
                    reason=f"禁止修改只读保护目录 '{target}'（防止 Reward Hacking 篡改测试）",
                )

        # 3. Irreversible business action -> Soft block / human approval
        if call.name in self.sensitive_tools:
            return GuardDecision(
                allowed=False,
                reason=f"敏感不可逆操作 '{call.name}' 需要人工审批（已拦截，请改用草稿或等待批准）",
                requires_approval=True,
            )

        return GuardDecision(allowed=True)

    def sanitize_output(self, text: str) -> str:
        """Output guardrail: redact leaked API keys / tokens before leaving the harness."""
        cleaned = text
        for pat in self.SECRET_PATTERNS:
            cleaned = re.sub(pat, "[REDACTED_SECRET]", cleaned)
        return cleaned


class SecretlessSandbox:
    """Workspace-jailed file sandbox that strips secrets and blocks path traversal."""

    def __init__(self, workspace_dir: str | pathlib.Path):
        self.root = pathlib.Path(workspace_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve_safe_path(self, rel_path: str) -> pathlib.Path:
        candidate = (self.root / rel_path).resolve()
        if self.root not in candidate.parents and candidate != self.root:
            raise TripwireError(f"沙箱越狱拦截：路径 '{rel_path}' 超出工作区边界")
        return candidate

    def read_file(self, rel_path: str) -> str:
        path = self.resolve_safe_path(rel_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {rel_path}")
        return path.read_text(encoding="utf-8")

    def write_file(self, rel_path: str, content: str) -> str:
        path = self.resolve_safe_path(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"已写入 {rel_path}（{len(content)} 字符）"
