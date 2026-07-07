from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from coordinator.plan import Plan
from coordinator.tools.base import ToolResult
from coordinator.tools.registry import ToolRegistry


@dataclass
class StepResult:
    tool: str
    description: str
    args: dict[str, Any]
    result: ToolResult


@dataclass
class ExecutionReport:
    plan: Plan
    step_results: list[StepResult] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return all(step.result.success for step in self.step_results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "plan": self.plan.to_dict(),
            "context": self.context,
            "steps": [
                {
                    "tool": step.tool,
                    "description": step.description,
                    "args": step.args,
                    "success": step.result.success,
                    "message": step.result.message,
                    "output": step.result.output,
                    "error": step.result.error,
                }
                for step in self.step_results
            ],
        }


class PlanExecutor:
    CONTEXT_KEYS = {
        "prepare_dataset": ("output_dir", "train_dir", "val_dir", "test_dir"),
        "preprocess_ct": ("output",),
        "segment_spine": ("output",),
        "evaluate_model": ("metrics",),
        "train_model": ("checkpoint",),
        "prune_model": ("output",),
    }

    def __init__(self, registry: ToolRegistry, config: dict[str, Any]) -> None:
        self.registry = registry
        self.config = config

    def execute(self, plan: Plan, context: dict[str, Any] | None = None) -> ExecutionReport:
        runtime_context = dict(context or {})
        report = ExecutionReport(plan=plan, context=runtime_context)

        for index, step in enumerate(plan.steps, start=1):
            resolved_args = self._resolve_args(step.args, runtime_context)
            tool = self.registry.get(step.tool)
            result = tool.run(self.config, **resolved_args)
            report.step_results.append(
                StepResult(
                    tool=step.tool,
                    description=step.description,
                    args=resolved_args,
                    result=result,
                )
            )

            if not result.success:
                break

            self._update_context(step.tool, result, runtime_context)
            report.context = dict(runtime_context)

        return report

    def _resolve_args(self, args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for key, value in args.items():
            if isinstance(value, str) and value.startswith("$"):
                context_key = value[1:]
                resolved[key] = context.get(context_key, value)
            else:
                resolved[key] = value

        data_cfg = self.config.get("data", {})
        defaults = {
            "train_dir": context.get("train_dir", data_cfg.get("train_dir", "data/train")),
            "val_dir": context.get("val_dir", data_cfg.get("val_dir", "data/val")),
            "test_dir": context.get("test_dir", data_cfg.get("test_dir", "data/test")),
            "checkpoint": context.get("checkpoint", "checkpoints/best_model.pth"),
            "output_dir": context.get("output_dir", "data"),
        }

        for key, default in defaults.items():
            if key not in resolved or resolved[key] in ("", None):
                if default not in ("", None):
                    resolved[key] = default
        return resolved

    def _update_context(self, tool_name: str, result: ToolResult, context: dict[str, Any]) -> None:
        for key in self.CONTEXT_KEYS.get(tool_name, ()):
            if key in result.output:
                context[key] = result.output[key]

        if tool_name == "prepare_dataset":
            context.setdefault("train_dir", result.output.get("train_dir"))
            context.setdefault("val_dir", result.output.get("val_dir"))
            context.setdefault("test_dir", result.output.get("test_dir"))

        if tool_name == "segment_spine":
            context["last_prediction"] = result.output.get("output")

        if tool_name == "evaluate_model" and "metrics" in result.output:
            context["last_metrics"] = result.output["metrics"]
