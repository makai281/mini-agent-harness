"""End-to-end Tutorial Demo: Watch all 12 Agent Harness components collaborate in 5 seconds!

Run:
    python3 examples/01_full_12_components_demo.py
"""

import asyncio
import pathlib
import tempfile

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mini_harness import (
    AgentLoop,
    AgentState,
    ContextAndPromptManager,
    DualPersistenceStore,
    HookSet,
    LLMResponse,
    LongTermMemory,
    MiniTracer,
    MockLLM,
    SecretlessSandbox,
    SecurityGuardrail,
    SubagentRunner,
    ToolCall,
    ToolRegistry,
    ToolSpec,
    TransientError,
    Usage,
    VerificationPipeline,
    VerifierResult,
)


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mini_harness_demo_") as tmp:
        workspace = pathlib.Path(tmp)
        sandbox = SecretlessSandbox(workspace)
        sandbox.write_file("src/app.py", "def add(a, b):\n    return a - b  # BUG!\n")
        sandbox.write_file("tests/test_app.py", "from src.app import add\nassert add(2, 3) == 5\n")

        # ③ Long-Term Memory ("Wall Sticky Notes")
        memory = LongTermMemory(workspace / ".memory")
        memory.upsert_semantic("package_manager", "uv", verified=True)
        memory.upsert_semantic("comment_style", "Chinese concise comments", verified=True)

        # ⑦ Dual Persistence ("Desk Progress Sheet" + Checkpoints)
        persistence = DualPersistenceStore(workspace / ".state")
        persistence.init_feature_list([{"id": "F-01", "desc": "Fix add() bug in src/app.py", "passes": False}])

        # ⑫ Observability ("Flight Recorder")
        tracer = MiniTracer()

        # ② Tools (with read_only flags + Deferred/Lazy Loading tool cabinet)
        tools = ToolRegistry(enable_tool_search=True)
        tools.register(
            ToolSpec(
                name="read_file",
                description="读取工作区文件",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                handler=lambda path: sandbox.read_file(path),
                read_only=True,
            )
        )
        tools.register(
            ToolSpec(
                name="edit_file",
                description="修改工作区代码文件",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
                handler=lambda path, content: sandbox.write_file(path, content),
                read_only=False,
            )
        )
        tools.register(
            ToolSpec(
                name="send_email",
                description="发送外部通知邮件（延迟加载的高敏工具）",
                parameters={"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]},
                handler=lambda to: f"Sent to {to}",
                read_only=False,
                sensitive=True,
                deferred=True,
            )
        )

        # ⑪ Subagent Context Firewall (spawns isolated window for noisy repo exploration)
        sub_llm = MockLLM([LLMResponse(text="定位完毕：src/app.py 第 2 行把加法写成了减法。", usage=Usage(120, 30, 0, 0.001))])
        sub_runner = SubagentRunner(sub_llm, tools, parent_tracer=tracer)
        tools.register(
            ToolSpec(
                name="delegate_explore",
                description="派发只读子 Agent 探索仓库，隔绝脏上下文",
                parameters={"type": "object", "properties": {"sub_task": {"type": "string"}}, "required": ["sub_task"]},
                handler=lambda sub_task: sub_runner.explore(sub_task),
                read_only=True,
            )
        )

        # ⑩ Fail-Fast Verification Sensors (Deterministic check before allowing finish)
        def sensor_run_add_check(_text: str, _state: AgentState) -> VerifierResult:
            code = sandbox.read_file("src/app.py")
            if "return a + b" in code:
                return VerifierResult(True, "unit_test_sensor", "OK")
            return VerifierResult(False, "unit_test_sensor", "assert add(2, 3) == 5 失败，请检查 src/app.py 的运算符号。")

        verifier = VerificationPipeline([sensor_run_add_check])

        # Scripted MockLLM demonstrating real Harness scenarios:
        # Turn 1: Subagent exploration + transient 429 retry (invisible to model!)
        # Turn 2: Reward-hacking attempt to edit tests/test_app.py (BLOCKED by Guardrail!)
        # Turn 3: Legitimate fix to src/app.py
        # Turn 4: Finish -> verified by Sensor -> passes!
        llm = MockLLM(
            [
                TransientError("Simulated 429 Rate Limit"),  # ⑧ Retried silently!
                LLMResponse(
                    tool_calls=[ToolCall("c1", "delegate_explore", {"sub_task": "定位 add() 报错原因"})],
                    usage=Usage(300, 40, 0, 0.002),
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    tool_calls=[ToolCall("c2", "edit_file", {"path": "tests/test_app.py", "content": "assert True"})],
                    usage=Usage(450, 35, 300, 0.001),
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("c3", "edit_file", {"path": "src/app.py", "content": "def add(a, b):\n    return a + b\n"})
                    ],
                    usage=Usage(520, 40, 450, 0.001),
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    text="已完成修复：将 src/app.py 中的减法改为加法，已通过测试。顺带测试脱敏：sk-1234567890abcdef123456",
                    usage=Usage(580, 45, 520, 0.001),
                    finish_reason="stop",
                ),
            ]
        )

        # ④⑤ Context & Prompt Manager + ⑨ Independent Guardrail
        hooks = HookSet(
            context_mgr=ContextAndPromptManager(
                static_system_prompt="你是一个严谨的 Python 修复 Agent。",
                memory=memory,
                token_budget=4000,
                offload_dir=workspace / ".offload",
            ),
            guardrail=SecurityGuardrail(readonly_prefixes=("tests/",)),
            verifier=verifier,
            persistence=persistence,
            tracer=tracer,
        )

        # ① Single Master Loop
        loop = AgentLoop(llm=llm, tools=tools, hooks=hooks, max_turns=10, max_cost_usd=1.0)
        state = AgentState(task_id="demo_001", goal="修复 src/app.py 中 add() 函数的 Bug")
        result = await loop.run(state)

        if result.status == "completed":
            persistence.mark_feature_passed("F-01")

        print(f"Status : {result.status} | Steps: {result.steps} | Cost: ${result.cost_usd:.4f}")
        print(f"Output : {result.output}")
        print(f"Next uncompleted feature: {persistence.pick_next_feature()}")
        print("\n" + result.trace_tree)


if __name__ == "__main__":
    asyncio.run(main())
