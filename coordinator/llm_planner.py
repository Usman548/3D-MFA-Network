from __future__ import annotations

import json
import os
import re
from typing import Any

from coordinator.plan import Plan, PlanStep
from coordinator.tools.registry import ToolRegistry


SYSTEM_PROMPT = """You are an imaging workflow coordinator for 3D CT spine segmentation.

You plan multi-step workflows using ONLY the tools listed below. Each step must use a valid tool name and arguments that match the tool schema.

Rules:
- Prefer the smallest plan that satisfies the user request.
- Use paths exactly as provided by the user when available.
- For segmentation, always include checkpoint unless the user says otherwise; use the default checkpoint from context when provided.
- For evaluation, default test_dir to data/test when not specified.
- Output ONLY valid JSON with this schema:
{
  "goal": "short summary",
  "reasoning": "why these steps were chosen",
  "steps": [
    {
      "tool": "tool_name",
      "description": "what this step does",
      "args": { }
    }
  ]
}
"""


class LLMPlanner:
    def __init__(
        self,
        registry: ToolRegistry,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.registry = registry
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def plan(self, request: str, context: dict[str, Any] | None = None) -> Plan:
        if not self.available:
            raise RuntimeError("LLM planner unavailable: set OPENAI_API_KEY")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai package to use the LLM planner") from exc

        client_kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        client = OpenAI(**client_kwargs)

        tool_schemas = json.dumps(self.registry.schemas(), indent=2)
        context_block = json.dumps(context or {}, indent=2)

        response = client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Available tools:\n{tool_schemas}\n\n"
                        f"Default context:\n{context_block}\n\n"
                        f"User request:\n{request}"
                    ),
                },
            ],
        )

        content = response.choices[0].message.content or "{}"
        payload = json.loads(content)
        steps = [
            PlanStep(
                tool=step["tool"],
                args=step.get("args", {}),
                description=step.get("description", ""),
            )
            for step in payload.get("steps", [])
        ]
        return Plan(
            goal=payload.get("goal", request),
            steps=steps,
            planner="llm",
            reasoning=payload.get("reasoning", ""),
        )
