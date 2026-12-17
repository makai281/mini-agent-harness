# mini-agent-harness

> **一个零外部依赖、面向教学（Tutorial-Grade）的 12 组件 Agent Harness 完整参考实现。**
>
> 从第一性原理出发，融合 **Claude Code**、**OpenAI Codex CLI**、**OpenHands V1**、**Anthropic Context Engineering**、**Manus KV-Cache 实践** 与 **OpenTelemetry GenAI 语义规范** 的核心工程思想。

```
Agent = Model + Harness
```

大模型本身是无状态、概率采样、注意力随长度退化的纯函数；**Agent Harness** 是包在模型外围的「操作系统运行时」，用确定性工程对冲长周期任务的 **5 个必然问题**：上下文腐化、错误累积、跨会话失忆、权限越界、无法自验。

## 5 秒快速运行（零依赖、无需 API Key）

本项目 **100% 基于 Python 3.10+ 标准库**，克隆后可直接运行完整的 12 组件联动演示与全部单元测试：

```bash
git clone https://github.com/makai281/mini-agent-harness.git
cd mini-agent-harness

# 1. 运行端到端 12 组件联动 Demo（含子 Agent、瞬时重试、防篡改测试门卫、验收回路与黑匣子 Trace 树）
python3 examples/01_full_12_components_demo.py

# 2. 运行第 10 章 RHO（Retrospective Harness Optimization）自进化演示
python3 examples/02_rho_meta_loop_demo.py

# 3. 运行全部单元测试
python3 -m unittest discover -s tests -v
```

如需接入真实大模型（OpenAI / DeepSeek / vLLM 等 OpenAI 兼容接口），直接使用内置的 `OpenAICompatibleLLM`（纯 `urllib` 实现，零依赖）：

```python
from mini_harness import OpenAICompatibleLLM

llm = OpenAICompatibleLLM(model="gpt-4o-mini")  # 读取 OPENAI_API_KEY / OPENAI_BASE_URL
```

## 架构全景：5 个必然问题 → 12 个组件源码对照

每个模块对应一个独立文件，方便逐章对照阅读源码：

| 层次 / 对冲问题 | 组件编号与名称 | 源码文件 | 借鉴的工业界最佳实践 |
| :--- | :--- | :--- | :--- |
| **驱动骨架** | ① 编排循环（Orchestration Loop） | `mini_harness/loop.py` | **Claude Code / Codex**：单主循环 + 4 个 Hook 插槽 + 读写分离屏障（读并发/写串行）+ Doom-Loop 检测 |
| **上下文腐化** | ④ 上下文管理 & ⑤ Prompt 构造 | `mini_harness/context.py` | **Manus & JetBrains Research**：静态前缀保 KV-Cache + 水位线批量 Observation Masking + 大输出落盘 |
| **上下文腐化** | ⑪ 子 Agent 编排 | `mini_harness/subagent.py` | **Claude Code Subagents**：上下文防火墙，独立干净窗口探索，只回传高纯度摘要 |
| **跨会话失忆** | ③ 长期记忆（Memory） | `mini_harness/memory.py` | **CoALA / AGENTS.md**：语义记忆 Upsert（防新旧冲突）+ Verified 防毒写入 + 程序记忆 |
| **跨会话失忆** | ⑦ 状态管理（State / Checkpoint） | `mini_harness/state.py` | **OpenHands V1 & Anthropic**：Append-only EventLog + 双快照 Checkpoint + `feature_list.json` 轮班交接 |
| **权限越界** | ② 工具系统（Tools） | `mini_harness/tools.py` | **Anthropic Advanced Tool Use**：`read_only` 元数据 + Deferred/Lazy Loading 工具柜（`search_tools`） |
| **权限越界** | ⑨ 护栏与安全（Guardrails） | `mini_harness/guardrails.py` | **OpenAI Agents SDK**：入口/工具/出口三道独立门卫 + Tripwire 硬熔断 + Secretless 路径沙箱 |
| **错误累积** | ⑥ 输出解析 & ⑧ 错误处理 | `mini_harness/parser.py`, `resilience.py` | **Constrained Decoding & LangGraph**：严格 Schema 校验 + 瞬时错内部指数退避（绝不污染上下文） |
| **无法自验** | ⑩ 验证回路（Verification） | `mini_harness/verifier.py` | **Martin Fowler Guides & Sensors**：Fail-Fast 漏斗验证 + 正向修复提示 + 防修改 `tests/` 守卫 |
| **横切监控** | ⑫ 可观测性（Observability） | `mini_harness/observability.py` | **OpenTelemetry GenAI (2026)**：`invoke_agent → chat → execute_tool` 嵌套 Span 树 + Tail Sampling |

## 推荐学习路径（10 章教程对应）

1. **第 1–3 章（心智模型）**：理解 `Agent = Model + Harness`、冯·诺依曼同构、以及 5 个必然问题与 $p^N$ 串并联数学模型。
2. **第 4 章（骨架）**：通读 `mini_harness/loop.py`，重点看 `execute_tool_batch` 的读写屏障与 `_is_doom_loop`。
3. **第 5 章（防腐化）**：通读 `context.py` 与 `subagent.py`，体会 KV-Cache 前缀稳定性与批量遮蔽的博弈。
4. **第 6 章（防失忆）**：对比 `memory.py`（墙上便签）与 `state.py`（桌上进度表 + Checkpoint）。
5. **第 7 章（防越界）**：通读 `tools.py`（延迟加载）与 `guardrails.py`（软拦截 vs Tripwire 硬熔断）。
6. **第 8 章（防错与自验）**：通读 `parser.py`、`resilience.py` 与 `verifier.py`（Fail-Fast 漏斗）。
7. **第 9 章（全链路串联）**：运行并单步调试 `examples/01_full_12_components_demo.py`，对照终端输出的 Trace 树排查每一步。
8. **第 10 章（前沿演进）**：运行 `examples/02_rho_meta_loop_demo.py`，探索从手工 Harness 到自进化 Harness（RHO / Meta-Harness）。

## License

MIT
