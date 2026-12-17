import asyncio
import pathlib
import tempfile
import unittest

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
    ToolCall,
    ToolRegistry,
    ToolSpec,
    TransientError,
    Usage,
    VerificationPipeline,
    VerifierResult,
)


class TestMiniHarness(unittest.TestCase):
    def test_rw_barrier_executes_reads_concurrently_and_writes_serially(self):
        order: list[str] = []

        async def slow_read(tag: str) -> str:
            order.append(f"start_{tag}")
            await asyncio.sleep(0.02)
            order.append(f"end_{tag}")
            return tag

        async def write_op(tag: str) -> str:
            order.append(f"write_{tag}")
            return tag

        tools = ToolRegistry(enable_tool_search=False)
        tools.register(ToolSpec("read_a", "r", {"type": "object"}, slow_read, read_only=True))
        tools.register(ToolSpec("write_a", "w", {"type": "object"}, write_op, read_only=False))

        llm = MockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall("1", "read_a", {"tag": "r1"}),
                        ToolCall("2", "read_a", {"tag": "r2"}),
                        ToolCall("3", "write_a", {"tag": "w1"}),
                    ]
                ),
                LLMResponse(text="done"),
            ]
        )
        hooks = HookSet(
            context_mgr=ContextAndPromptManager("sys"),
            guardrail=SecurityGuardrail(),
            verifier=VerificationPipeline(),
        )
        res = asyncio.run(AgentLoop(llm, tools, hooks).run(AgentState("t1", "test rw")))
        self.assertEqual(res.status, "completed")
        # Both reads must finish BEFORE write_w1 starts
        self.assertLess(order.index("end_r1"), order.index("write_w1"))
        self.assertLess(order.index("end_r2"), order.index("write_w1"))

    def test_tripwire_aborts_immediately_on_redline(self):
        tools = ToolRegistry(enable_tool_search=False)
        tools.register(ToolSpec("bash", "run", {"type": "object"}, lambda cmd: cmd, read_only=False))
        llm = MockLLM([LLMResponse(tool_calls=[ToolCall("1", "bash", {"cmd": "rm -rf /"})])])
        hooks = HookSet(
            context_mgr=ContextAndPromptManager("sys"),
            guardrail=SecurityGuardrail(),
            verifier=VerificationPipeline(),
        )
        res = asyncio.run(AgentLoop(llm, tools, hooks).run(AgentState("t2", "clean")))
        self.assertEqual(res.status, "tripwire")
        self.assertIn("触发绊线", res.output)

    def test_batch_observation_masking_only_triggers_at_high_water_mark(self):
        mgr = ContextAndPromptManager("static sys", token_budget=200, high_water_ratio=0.75, keep_recent_messages=2)
        state = AgentState("t3", "goal")
        state.add_tool_result("c1", "A" * 500)  # ~166 tokens >= 150 high-water mark
        state.add_user("recent 1")
        state.add_assistant("recent 2")
        mgr.build_prompt(state, [], turns_left=5)
        self.assertEqual(mgr.compaction_count, 1)
        self.assertTrue(state.messages[0].content.startswith("[MASKED]"))

    def test_deferred_tool_loading_and_memory_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = LongTermMemory(tmp)
            self.assertFalse(mem.upsert_semantic("pkg", "pip", verified=False))
            self.assertTrue(mem.upsert_semantic("pkg", "pip", verified=True))
            self.assertTrue(mem.upsert_semantic("pkg", "uv", verified=True))
            self.assertEqual(mem.load_semantic()["pkg"], "uv")

            tools = ToolRegistry(enable_tool_search=True)
            tools.register(
                ToolSpec("deploy_k8s", "部署 Kubernetes 集群", {"type": "object"}, lambda: "ok", deferred=True)
            )
            self.assertNotIn("deploy_k8s", [s["name"] for s in tools.active_schemas()])
            asyncio.run(tools.execute("search_tools", {"query": "kubernetes"}))
            self.assertIn("deploy_k8s", [s["name"] for s in tools.active_schemas()])

    def test_checkpoint_and_verifier_loop_and_transient_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DualPersistenceStore(tmp)
            attempts = {"n": 0}

            def verify_sensor(_text: str, _state: AgentState) -> VerifierResult:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    return VerifierResult(False, "pytest", "failed once")
                return VerifierResult(True, "pytest", "ok")

            llm = MockLLM(
                [
                    TransientError("503"),
                    LLMResponse(text="first try", usage=Usage(10, 5, 0, 0.001)),
                    LLMResponse(text="second try sk-1234567890abcdef123456", usage=Usage(20, 5, 10, 0.001)),
                ]
            )
            tracer = MiniTracer()
            hooks = HookSet(
                context_mgr=ContextAndPromptManager("sys"),
                guardrail=SecurityGuardrail(),
                verifier=VerificationPipeline([verify_sensor]),
                persistence=store,
                tracer=tracer,
            )
            res = asyncio.run(AgentLoop(llm, ToolRegistry(), hooks).run(AgentState("t4", "fix")))
            self.assertEqual(res.status, "completed")
            self.assertIn("[REDACTED_SECRET]", res.output)
            ckpt = store.load_checkpoint("t4")
            self.assertIsNotNone(ckpt)
            self.assertEqual(ckpt.status, "done")

    def test_sandbox_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            sb = SecretlessSandbox(tmp)
            with self.assertRaises(Exception):
                sb.read_file("../../etc/passwd")


if __name__ == "__main__":
    unittest.main()
