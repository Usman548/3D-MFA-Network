from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PlanStep:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class Plan:
    goal: str
    steps: list[PlanStep]
    planner: str = "rule"
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "planner": self.planner,
            "reasoning": self.reasoning,
            "steps": [
                {"tool": step.tool, "args": step.args, "description": step.description}
                for step in self.steps
            ],
        }
