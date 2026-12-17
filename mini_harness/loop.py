"""Component ①: Orchestration Loop (Single Master Loop + RW-Barrier + Doom-Loop + Hooks)."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from collections import deque
import hashlib
import json
from typing import Any

from .context import ContextAndPromptManager
from .guardrails import GuardDecision, SecurityGuardrail, TripwireError
from .llm import BaseLLM
from .observability import MiniTracer
from .parser import OutputParser, SchemaValidationError
from .resilience import TransientError, execute_with_retry
from .state import AgentState, DualPersistenceStore
from .tools import ToolRegistry
from .types import ToolCall
from .verifier import VerificationPipeline


@dataclass
class LoopResult:
    status: str  # "completed" | "aborted" | "tripwire" | "waiting_approval"
    output: str
    steps: int
    cost_usd: float
    trace_tree: str


@dataclass
class HookSet:
    """The 4 lifecycle slots where Components ②–⑫ plug into the master loop."""

    context_mgr: ContextAndPromptManager
    guardrail: SecurityGuardrail
    verifier: VerificationPipeline
    persistence: DualPersistenceStore | None = None
    tracer: MiniTracer | None = None


class AgentLoop:
    """Production-style single-threaded master loop inspired by Claude Code & Codex."""

    def __init__(
        self,
        llm: BaseLLM,
        tools: ToolRegistry,
        hooks: HookSet,
        max_turns: int = 15,
        max_cost_usd: float = 2.0,
        max_concurrency: int = 4,
        doom_loop_window: int = 3,
    ):
        self.llm = llm
        self.tools = tools
        self.hooks = hooks
        self.max_turns = max_turns
        self.max_cost_usd = max_cost_usd
        self.sem = asyncio.Semaphore(max_concurrency)
        self.recent_signatures: deque[str] = deque(maxlen=doom_loop_window)
        self.doom_loop_window = doom_loop_window

    def _is_doom_loop(self, tool_calls: list[ToolCall]) -> bool:
        sig = hashlib.md5(
            json.dumps([asdict(c) for c in tool_calls], sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        self.recent_signatures.append(sig)
        return len(self.recent_signatures) == self.doom_loop_window and len(set(self.recent_signatures)) == 1

    async def _run_one_tool(self, call: ToolCall, state: AgentState) -> tuple[str, str]:
        tracer = self.hooks.tracer or MiniTracer()
        async with self.sem:
            with tracer.span("execute_tool", tool=call.name, call_id=call.id) as sp:
                # 1. Output Parsing / Schema Validation (Component ⑥)
                schema_map = {s["name"]: s for s in self.tools.active_schemas()}
                try:
                    OutputParser.validate_tool_call(call, schema_map.get(call.name))
                except SchemaValidationError as exc:
                    sp.status = "ERROR"
                    return call.id, f"SCHEMA_ERROR（请修正参数）: {exc}"

                # 2. Independent Tool Guardrail (Component ⑨)
                decision: GuardDecision = self.hooks.guardrail.check_tool_call(call)
                if not decision.allowed:
                    sp.status = "BLOCKED"
                    sp.attrs["reason"] = decision.reason
                    return call.id, f"BLOCKED: {decision.reason}"

                # 3. Execute with Transient Retry (Components ② & ⑧)
                try:
                    raw_obs = await execute_with_retry(lambda: self.tools.execute(call.name, call.args))
                except (FileNotFoundError, ValueError) as exc:
                    sp.status = "ERROR"
                    return call.id, f"TOOL_ERROR（请检查参数后重试）: {exc}"

                # 4. Offload huge observation & sanitize secrets (Components ④ & ⑨)
                safe_obs = self.hooks.guardrail.sanitize_output(raw_obs)
                compact_obs = self.hooks.context_mgr.offload_large_observation(call.name, state.step, safe_obs)
                return call.id, compact_obs

    async def execute_tool_batch(self, tool_calls: list[ToolCall], state: AgentState) -> list[tuple[str, str]]:
        """RW-Barrier scheduler: run consecutive read-only tools concurrently, mutating tools serially."""
        results: list[tuple[str, str]] = []
        read_buf: list[ToolCall] = []

        async def flush_reads() -> None:
            if read_buf:
                batch = await asyncio.gather(*(self._run_one_tool(c, state) for c in read_buf))
                results.extend(batch)
                read_buf.clear()

        for call in tool_calls:
            if self.tools.is_read_only(call.name):
                read_buf.append(call)
            else:
                await flush_reads()  # Execution barrier prevents race conditions
                results.append(await self._run_one_tool(call, state))
        await flush_reads()
        return results

    async def run(self, state: AgentState) -> LoopResult:
        tracer = self.hooks.tracer or MiniTracer()
        with tracer.span("invoke_agent", task_id=state.task_id, goal=state.goal[:60]) as root_sp:
            try:
                # Input Guardrail (Component ⑨)
                self.hooks.guardrail.check_input(state.goal)
                if not state.messages:
                    state.add_user(state.goal)

                for turn in range(1, self.max_turns + 1):
                    state.step = turn
                    if state.cost_usd >= self.max_cost_usd:
                        state.status = "aborted"
                        root_sp.status = "ERROR"
                        return LoopResult("aborted", "BUDGET_EXCEEDED", state.step, state.cost_usd, tracer.format_tree())

                    # [Hook 1: before_model] Context compression + KV-Cache prefix ordering
                    prompt = self.hooks.context_mgr.build_prompt(
                        state=state,
                        active_tool_schemas=self.tools.active_schemas(),
                        turns_left=self.max_turns - turn,
                    )

                    # Model inference with silent transient retry
                    with tracer.span("chat", step=turn) as chat_sp:
                        resp = await execute_with_retry(lambda: self.llm.generate(prompt))
                        state.record_usage(resp.usage)
                        chat_sp.attrs["gen_ai.usage.input_tokens"] = resp.usage.input_tokens
                        chat_sp.attrs["gen_ai.usage.cache_read_tokens"] = resp.usage.cache_read_tokens
                        chat_sp.attrs["gen_ai.usage.cost_usd"] = resp.usage.cost_usd
                        chat_sp.attrs["finish_reason"] = resp.finish_reason

                    # Branch A: Model proposes to finish -> must pass independent Sensors (Component ⑩)
                    if not resp.tool_calls:
                        clean_text = self.hooks.guardrail.sanitize_output(resp.text)
                        with tracer.span("verify_sensors", step=turn) as vsp:
                            ver = await self.hooks.verifier.verify(clean_text, state)
                            vsp.attrs["sensor"] = ver.sensor_name
                            vsp.attrs["passed"] = ver.passed
                            if ver.passed:
                                state.add_assistant(clean_text)
                                state.status = "done"
                                if self.hooks.persistence:
                                    self.hooks.persistence.save_checkpoint(state)
                                return LoopResult("completed", clean_text, state.step, state.cost_usd, tracer.format_tree())
                            vsp.status = "BLOCKED"
                        state.add_assistant(clean_text)
                        state.add_system(f"验收未通过（{ver.sensor_name}），请修复：{ver.feedback}")
                        continue

                    # Branch B: Doom-Loop Detection (Component ①)
                    if self._is_doom_loop(resp.tool_calls):
                        state.add_assistant(resp.text, resp.tool_calls)
                        state.add_system("检测到连续多次完全相同的工具调用（Doom Loop），请立刻更换排查思路或终止。")
                        continue

                    # Branch C: Execute tool batch with RW-Barrier + Checkpoint (Components ②⑦⑧⑨)
                    state.add_assistant(resp.text, resp.tool_calls)
                    observations = await self.execute_tool_batch(resp.tool_calls, state)
                    for call_id, obs_text in observations:
                        state.add_tool_result(call_id, obs_text)

                    if self.hooks.persistence:
                        self.hooks.persistence.save_checkpoint(state)

                state.status = "aborted"
                root_sp.status = "ERROR"
                return LoopResult("aborted", "MAX_TURNS_EXCEEDED", state.step, state.cost_usd, tracer.format_tree())

            except TripwireError as exc:
                state.status = "aborted"
                root_sp.status = "BLOCKED"
                return LoopResult("tripwire", str(exc), state.step, state.cost_usd, tracer.format_tree())
