from __future__ import annotations

from typing import Any

import yaml

from coordinator.executor import ExecutionReport, PlanExecutor
from coordinator.llm_planner import LLMPlanner
from coordinator.plan import Plan
from coordinator.rule_planner import RuleBasedPlanner
from coordinator.tools.registry import ToolRegistry, build_default_registry


class ImagingCoordinator:
    """Plans and executes imaging workflows using an LLM or rule-based fallback."""

    def __init__(
        self,
        config: dict[str, Any] | str = "config.yaml",
        registry: ToolRegistry | None = None,
        prefer_llm: bool = True,
    ) -> None:
        self.config = self._load_config(config)
        self.registry = registry or build_default_registry()
        coordinator_cfg = self.config.get("coordinator", {})

        self.rule_planner = RuleBasedPlanner(defaults=self._default_context(coordinator_cfg))
        self.llm_planner = LLMPlanner(
            registry=self.registry,
            model=coordinator_cfg.get("llm_model", "gpt-4o-mini"),
            api_key=coordinator_cfg.get("openai_api_key"),
            base_url=coordinator_cfg.get("openai_base_url"),
        )
        self.executor = PlanExecutor(self.registry, self.config)
        self.prefer_llm = prefer_llm and coordinator_cfg.get("use_llm", True)

    def plan(self, request: str, context: dict[str, Any] | None = None) -> Plan:
        runtime_context = {**self._default_context(), **(context or {})}
        if self.prefer_llm and self.llm_planner.available:
            try:
                return self.llm_planner.plan(request, runtime_context)
            except Exception:
                pass
        return self.rule_planner.plan(request, runtime_context)

    def execute(
        self,
        request: str,
        context: dict[str, Any] | None = None,
        plan: Plan | None = None,
    ) -> ExecutionReport:
        runtime_context = {**self._default_context(), **(context or {})}
        resolved_plan = plan or self.plan(request, runtime_context)
        return self.executor.execute(resolved_plan, runtime_context)

    def run(self, request: str, context: dict[str, Any] | None = None) -> ExecutionReport:
        return self.execute(request, context=context)

    def list_tools(self) -> list[dict[str, Any]]:
        return self.registry.schemas()

    def _default_context(self, coordinator_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        coordinator_cfg = coordinator_cfg or self.config.get("coordinator", {})
        data_cfg = self.config.get("data", {})
        return {
            "raw_dir": coordinator_cfg.get("raw_dir", "raw"),
            "output_dir": coordinator_cfg.get("output_dir", "data"),
            "train_dir": data_cfg.get("train_dir", "data/train"),
            "val_dir": data_cfg.get("val_dir", "data/val"),
            "test_dir": data_cfg.get("test_dir", "data/test"),
            "checkpoint": coordinator_cfg.get(
                "default_checkpoint",
                "checkpoints/best_model.pth",
            ),
        }

    @staticmethod
    def _load_config(config: dict[str, Any] | str) -> dict[str, Any]:
        if isinstance(config, str):
            with open(config, "r", encoding="utf-8") as handle:
                return yaml.safe_load(handle)
        return config
