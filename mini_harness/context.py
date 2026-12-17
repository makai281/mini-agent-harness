"""Components ④ & ⑤: Context Management + KV-Cache-Friendly Prompt Construction."""

from __future__ import annotations

import pathlib
from typing import Any

from .memory import LongTermMemory
from .state import AgentState
from .types import Event, Message


class ContextAndPromptManager:
    """Balances Context Rot defense against KV/Prompt Cache prefix stability.

    Key rules (from Manus & JetBrains Research):
    1. Keep Tools + System Prompt + Sorted Memory strictly static at the prefix.
    2. Append-only during normal turns; NEVER pop(0) every turn.
    3. Trigger batch Observation Masking only at the high-water mark (e.g. 75% budget).
    4. Put dynamic per-turn status (turns_left, timestamps) at the very tail.
    """

    def __init__(
        self,
        static_system_prompt: str,
        memory: LongTermMemory | None = None,
        token_budget: int = 8000,
        high_water_ratio: float = 0.75,
        keep_recent_messages: int = 6,
        offload_dir: str | pathlib.Path | None = None,
    ):
        self.static_system_prompt = static_system_prompt.strip()
        self.memory = memory
        self.token_budget = token_budget
        self.high_water_mark = int(token_budget * high_water_ratio)
        self.keep_recent_messages = keep_recent_messages
        self.offload_dir = pathlib.Path(offload_dir) if offload_dir else None
        self.compaction_count = 0
        self._cached_prefix: str | None = None

    def _stable_system_block(self) -> str:
        if self._cached_prefix is None:
            mem_block = self.memory.render_stable_block() if self.memory else ""
            self._cached_prefix = (
                f"{self.static_system_prompt}\n\n{mem_block}".strip()
                if mem_block
                else self.static_system_prompt
            )
        return self._cached_prefix

    def offload_large_observation(self, tool_name: str, step: int, content: str, max_chars: int = 1200) -> str:
        """Offload huge tool outputs to disk so Context Window only keeps a preview + path."""
        if len(content) <= max_chars:
            return content
        preview = content[:400]
        if self.offload_dir is not None:
            self.offload_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.offload_dir / f"step_{step:03d}_{tool_name}.log"
            log_file.write_text(content, encoding="utf-8")
            return (
                f"{preview}\n... [输出过长共 {len(content)} 字符，完整日志已落盘: {log_file}，"
                f"需要细节请按需检索]"
            )
        return f"{preview}\n... [已截断，原始共 {len(content)} 字符]"

    def batch_observation_masking(self, state: AgentState) -> int:
        """JetBrains Research (arXiv:2508.21433): mask old large tool outputs in one batch."""
        cutoff = max(0, len(state.messages) - self.keep_recent_messages)
        masked = 0
        for idx in range(cutoff):
            msg = state.messages[idx]
            if msg.role == "tool" and len(msg.content) > 200 and not msg.content.startswith("[MASKED]"):
                orig_len = len(msg.content)
                msg.content = f"[MASKED] 已省略第 {idx} 条历史工具输出（原长 {orig_len} 字符）"
                masked += 1
        if masked > 0:
            self.compaction_count += 1
            state.events.append(
                Event(step=state.step, kind="condensation", payload={"masked_tool_outputs": masked})
            )
        return masked

    def build_prompt(self, state: AgentState, active_tool_schemas: list[dict[str, Any]], turns_left: int) -> dict[str, Any]:
        # Only compact in a batch when crossing the high-water mark to preserve KV Cache
        if state.estimate_tokens() >= self.high_water_mark:
            self.batch_observation_masking(state)

        messages: list[Message] = [
            Message(role="system", content=self._stable_system_block()),  # 1. Static Prefix
            *state.messages,                                              # 2. Append-only History
            Message(role="system", content=f"[Dynamic Tail] remaining_turns={turns_left}"),  # 3. Dynamic Tail
        ]
        # Tools sorted deterministically by name to keep prefix byte-identical
        sorted_tools = sorted(active_tool_schemas, key=lambda t: t["name"])
        return {"tools": sorted_tools, "messages": messages}
