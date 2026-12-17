"""Chapter 10 Demo: Retrospective Harness Optimization (RHO) Conceptual Loop.

Demonstrates how a Meta-Optimizer evolves Harness h -> h' from past execution traces
without needing a manually labeled validation set.
"""

from dataclasses import dataclass


@dataclass
class HarnessConfig:
    version: str
    system_guide: str
    max_tool_retries: int


def rho_single_round(h: HarnessConfig, failed_traces: list[dict]) -> HarnessConfig:
    # 1. Coreset Selection: pick high-difficulty diverse failures
    hard_cases = [t for t in failed_traces if t["difficulty"] >= 0.7]
    print(f"[RHO] Coreset selected {len(hard_cases)} hard traces from {len(failed_traces)} total.")

    # 2. Contrastive Diagnosis (Self-Validation / Self-Consistency)
    root_causes = {t["root_cause"] for t in hard_cases}
    print(f"[RHO] Diagnosed recurring failure modes: {sorted(root_causes)}")

    # 3. Propose evolved Harness h'
    patch = "；遇到工具返回空数据时严禁编造结论，必须显式报错" if "empty_tool_fabrication" in root_causes else ""
    return HarnessConfig(
        version="v2",
        system_guide=h.system_guide + patch,
        max_tool_retries=h.max_tool_retries + 1,
    )


if __name__ == "__main__":
    h0 = HarnessConfig(version="v1", system_guide="你是严谨的工程助手", max_tool_retries=1)
    traces = [
        {"id": "t1", "difficulty": 0.2, "root_cause": "typo"},
        {"id": "t2", "difficulty": 0.9, "root_cause": "empty_tool_fabrication"},
        {"id": "t3", "difficulty": 0.85, "root_cause": "empty_tool_fabrication"},
    ]
    h1 = rho_single_round(h0, traces)
    print(f"[RHO] Upgraded Harness {h0.version} -> {h1.version}: {h1}")
