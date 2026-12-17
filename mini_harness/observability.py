"""Component ⑫: Observability (OpenTelemetry GenAI-style Span Tree + Tail Sampling)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import pathlib
import time
import uuid
from typing import Any


@dataclass
class Span:
    span_id: str
    parent_id: str | None
    name: str  # OTel GenAI ops: "invoke_agent" | "chat" | "execute_tool" | "verify_sensors"
    attrs: dict[str, Any] = field(default_factory=dict)
    start_ms: float = 0.0
    duration_ms: float = 0.0
    status: str = "OK"  # "OK" | "ERROR" | "BLOCKED"
    depth: int = 0


class MiniTracer:
    """Decoupled flight recorder ("black box") that records nested GenAI spans."""

    def __init__(self, trace_id: str | None = None):
        self.trace_id = trace_id or uuid.uuid4().hex[:12]
        self.spans: list[Span] = []
        self._stack: list[Span] = []

    @contextmanager
    def span(self, name: str, **attrs: Any):
        parent_id = self._stack[-1].span_id if self._stack else None
        sp = Span(
            span_id=uuid.uuid4().hex[:8],
            parent_id=parent_id,
            name=name,
            attrs=dict(attrs),
            start_ms=time.perf_counter() * 1000,
            depth=len(self._stack),
        )
        self.spans.append(sp)
        self._stack.append(sp)
        try:
            yield sp
        except Exception as exc:
            sp.status = "ERROR"
            sp.attrs["error.type"] = type(exc).__name__
            sp.attrs["error.message"] = str(exc)
            raise
        finally:
            sp.duration_ms = round(time.perf_counter() * 1000 - sp.start_ms, 2)
            self._stack.pop()

    def should_keep_trace(self, cost_threshold: float = 0.5, sample_rate: float = 0.05) -> bool:
        """Tail Sampling: keep 100% of erroneous/blocked/expensive traces, sample healthy ones."""
        has_issue = any(sp.status in {"ERROR", "BLOCKED"} for sp in self.spans)
        total_cost = sum(float(sp.attrs.get("gen_ai.usage.cost_usd", 0.0)) for sp in self.spans)
        if has_issue or total_cost >= cost_threshold:
            return True
        return (int(self.trace_id, 16) % 100) < int(sample_rate * 100)

    def export_jsonl(self, path: str | pathlib.Path) -> None:
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as f:
            record = {
                "trace_id": self.trace_id,
                "spans": [asdict(s) for s in self.spans],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def format_tree(self) -> str:
        lines = [f"Trace {self.trace_id}"]
        for sp in self.spans:
            indent = "  " * sp.depth
            attr_str = ", ".join(f"{k}={v}" for k, v in sp.attrs.items())
            dur = sp.duration_ms if sp.duration_ms > 0 else round(time.perf_counter() * 1000 - sp.start_ms, 2)
            lines.append(f"{indent}├─ [{sp.status}] {sp.name} ({dur}ms) {{{attr_str}}}")
        return "\n".join(lines)
