"""Component ③: Long-Term Memory ("Wall Sticky Notes" across sessions/projects)."""

from __future__ import annotations

import json
import pathlib
from typing import Any


class LongTermMemory:
    """Cross-session memory split into Semantic (Upsert), Episodic (Lessons), and Procedural (AGENTS.md)."""

    def __init__(self, workspace: str | pathlib.Path):
        self.root = pathlib.Path(workspace)
        self.root.mkdir(parents=True, exist_ok=True)
        self.semantic_path = self.root / "semantic_memory.json"
        self.episodic_path = self.root / "episodic_memory.json"
        self.agents_md_path = self.root / "AGENTS.md"

    def upsert_semantic(self, key: str, value: str, verified: bool = False) -> bool:
        """Overwrite stale preferences by key (e.g. pip -> uv), blocking unverified writes."""
        if not verified:
            return False  # Guard against hallucinated/poisoned memory
        data = self.load_semantic()
        data[key] = value
        self.semantic_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return True

    def load_semantic(self) -> dict[str, str]:
        if not self.semantic_path.exists():
            return {}
        return json.loads(self.semantic_path.read_text(encoding="utf-8"))

    def add_episode(self, task_summary: str, lesson: str, verified: bool = False) -> bool:
        if not verified:
            return False
        episodes = self.load_episodes()
        episodes.append({"task": task_summary, "lesson": lesson})
        self.episodic_path.write_text(json.dumps(episodes, ensure_ascii=False, indent=2), encoding="utf-8")
        return True

    def load_episodes(self) -> list[dict[str, Any]]:
        if not self.episodic_path.exists():
            return []
        return json.loads(self.episodic_path.read_text(encoding="utf-8"))

    def load_procedural(self) -> str:
        if not self.agents_md_path.exists():
            return ""
        return self.agents_md_path.read_text(encoding="utf-8").strip()

    def render_stable_block(self) -> str:
        """Render deterministic sorted memory text so KV-Cache prefix stays byte-stable."""
        parts: list[str] = []
        procedural = self.load_procedural()
        if procedural:
            parts.append(f"[Procedural Rules / AGENTS.md]\n{procedural}")
        semantic = self.load_semantic()
        if semantic:
            lines = [f"- {k}: {semantic[k]}" for k in sorted(semantic.keys())]
            parts.append("[Semantic Preferences]\n" + "\n".join(lines))
        return "\n\n".join(parts)
