"""Component ⑪: Subagent Orchestration ("Context Firewall" isolating noisy exploration)."""

from __future__ import annotations

from .context import ContextAndPromptManager
from .guardrails import SecurityGuardrail
from .llm import BaseLLM
from .loop import AgentLoop, HookSet
from .observability import MiniTracer
from .state import AgentState
from .tools import ToolRegistry
from .verifier import VerificationPipeline


class SubagentRunner:
    """Spawns an ephemeral subagent with a fresh context window; returns only its distilled summary."""

    def __init__(self, llm: BaseLLM, readonly_tools: ToolRegistry, parent_tracer: MiniTracer | None = None):
        self.llm = llm
        self.readonly_tools = readonly_tools
        self.parent_tracer = parent_tracer

    async def explore(self, sub_task: str, max_turns: int = 5) -> str:
        fresh_state = AgentState(task_id="sub_explore", goal=sub_task)
        hooks = HookSet(
            context_mgr=ContextAndPromptManager(
                static_system_prompt="你是只读探索子 Agent，请定位关键信息后返回不超过 200 字的精炼结论。"
            ),
            guardrail=SecurityGuardrail(),
            verifier=VerificationPipeline(),
            tracer=self.parent_tracer,  # Nested cleanly under parent invoke_agent span!
        )
        loop = AgentLoop(self.llm, self.readonly_tools, hooks, max_turns=max_turns)
        result = await loop.run(fresh_state)
        # All intermediate file reads inside fresh_state are garbage-collected here!
        return f"[Subagent 摘要] {result.output}"
