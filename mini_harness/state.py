"""Component ⑦: State Management ("Desk Progress Sheet" + Checkpoints + EventLog)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import pathlib
from typing import Any

from .types import Event, Message, ToolCall, Usage


@dataclass
class TaskCheckpoint:
    task_id: str
    step: int
    status: str  # "running" | "waiting_approval" | "done" | "aborted"
    git_commit: str  # Paired filesystem snapshot to prevent split-brain on time-travel
    cost_usd: float
    events: list[dict[str, Any]]


@dataclass
class AgentState:
    task_id: str
    goal: str
    step: int = 0
    status: str = "running"
    cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_cache_read_tokens: int = 0
    messages: list[Message] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_user(self, content: str) -> None:
        self.messages.append(Message(role="user", content=content))
        self.events.append(Event(step=self.step, kind="user", payload={"content": content}))

    def add_system(self, content: str) -> None:
        self.messages.append(Message(role="system", content=content))
        self.events.append(Event(step=self.step, kind="system", payload={"content": content}))

    def add_assistant(self, text: str, tool_calls: list[ToolCall] | None = None) -> None:
        calls = tool_calls or []
        self.messages.append(Message(role="assistant", content=text, tool_calls=calls))
        self.events.append(
            Event(
                step=self.step,
                kind="assistant",
                payload={"text": text, "tool_calls": [asdict(c) for c in calls]},
            )
        )

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        self.messages.append(Message(role="tool", content=content, tool_call_id=tool_call_id))
        self.events.append(
            Event(step=self.step, kind="tool_result", payload={"tool_call_id": tool_call_id, "content": content})
        )

    def record_usage(self, usage: Usage) -> None:
        self.cost_usd = round(self.cost_usd + usage.cost_usd, 6)
        self.total_input_tokens += usage.input_tokens
        self.total_cache_read_tokens += usage.cache_read_tokens

    def estimate_tokens(self) -> int:
        """Rough token estimator (~1 token per 3 chars for mixed EN/ZH)."""
        return sum(max(1, len(m.content) // 3) for m in self.messages)


class DualPersistenceStore:
    """Manages per-task Checkpoints (Time-Travel) and Anthropic-style feature_list.json handoff."""

    def __init__(self, workspace: str | pathlib.Path):
        self.root = pathlib.Path(workspace)
        self.ckpt_dir = self.root / ".checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.features_path = self.root / "feature_list.json"
        self.progress_path = self.root / "progress.txt"

    def save_checkpoint(self, state: AgentState, git_commit: str = "HEAD") -> pathlib.Path:
        ckpt = TaskCheckpoint(
            task_id=state.task_id,
            step=state.step,
            status=state.status,
            git_commit=git_commit,
            cost_usd=state.cost_usd,
            events=[asdict(e) for e in state.events],
        )
        path = self.ckpt_dir / f"{state.task_id}_step_{state.step:04d}.json"
        path.write_text(json.dumps(asdict(ckpt), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def load_checkpoint(self, task_id: str, step: int | None = None) -> TaskCheckpoint | None:
        files = sorted(self.ckpt_dir.glob(f"{task_id}_step_*.json"))
        if not files:
            return None
        target = (self.ckpt_dir / f"{task_id}_step_{step:04d}.json") if step is not None else files[-1]
        if not target.exists():
            return None
        return TaskCheckpoint(**json.loads(target.read_text(encoding="utf-8")))

    def init_feature_list(self, features: list[dict[str, Any]]) -> None:
        """Anthropic pattern: JSON (not Markdown) prevents the model from casually deleting items."""
        self.features_path.write_text(json.dumps(features, ensure_ascii=False, indent=2), encoding="utf-8")

    def pick_next_feature(self) -> dict[str, Any] | None:
        if not self.features_path.exists():
            return None
        features = json.loads(self.features_path.read_text(encoding="utf-8"))
        return next((f for f in features if not f.get("passes", False)), None)

    def mark_feature_passed(self, feature_id: str) -> bool:
        if not self.features_path.exists():
            return False
        features = json.loads(self.features_path.read_text(encoding="utf-8"))
        updated = False
        for item in features:
            if item.get("id") == feature_id:
                item["passes"] = True
                updated = True
        if updated:
            self.features_path.write_text(json.dumps(features, ensure_ascii=False, indent=2), encoding="utf-8")
        return updated

    def append_progress(self, note: str) -> None:
        with self.progress_path.open("a", encoding="utf-8") as f:
            f.write(note.rstrip() + "\n")
