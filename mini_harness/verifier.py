"""Component ⑩: Verification Loop (Fail-Fast Funnel of Deterministic & Reasoning Sensors)."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Awaitable, Callable

from .state import AgentState


@dataclass
class VerifierResult:
    passed: bool
    sensor_name: str
    feedback: str = ""


SensorFn = Callable[[str, AgentState], Awaitable[VerifierResult] | VerifierResult]


class VerificationPipeline:
    """Runs sensors in Fail-Fast order: cheap/fast/deterministic first, expensive LLM judges last."""

    def __init__(self, sensors: list[SensorFn] | None = None):
        self.sensors: list[SensorFn] = list(sensors or [])

    def add_sensor(self, sensor: SensorFn) -> None:
        self.sensors.append(sensor)

    async def verify(self, final_text: str, state: AgentState) -> VerifierResult:
        for sensor in self.sensors:
            res = sensor(final_text, state)
            if inspect.isawaitable(res):
                res = await res
            if not res.passed:
                return res  # Fail-Fast: stop immediately and return actionable fix guidance
        return VerifierResult(passed=True, sensor_name="all_sensors", feedback="ALL_SENSORS_PASSED")
