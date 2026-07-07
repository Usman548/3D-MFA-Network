from __future__ import annotations

from typing import Any

from .base import ImagingTool
from .imaging import (
    EvaluateModelTool,
    PrepareDatasetTool,
    PreprocessCTTool,
    PruneModelTool,
    SegmentSpineTool,
    TrainModelTool,
)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ImagingTool] = {}

    def register(self, tool: ImagingTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ImagingTool:
        if name not in self._tools:
            available = ", ".join(sorted(self._tools))
            raise KeyError(f"Unknown tool '{name}'. Available: {available}")
        return self._tools[name]

    def list_tools(self) -> list[ImagingTool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self.list_tools()]


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (
        PrepareDatasetTool(),
        PreprocessCTTool(),
        SegmentSpineTool(),
        EvaluateModelTool(),
        TrainModelTool(),
        PruneModelTool(),
    ):
        registry.register(tool)
    return registry
