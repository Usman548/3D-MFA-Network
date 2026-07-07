from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from coordinator.plan import Plan, PlanStep


PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:\\(?:[\w\-. ]+(?:[/\\]))*|[\w\-.]+(?:[/\\]))*"
    r"[\w\-.]+\.(?:nii(?:\.gz)?|pth|yaml|yml)",
    re.IGNORECASE,
)


class RuleBasedPlanner:
    """Keyword and pattern-based fallback planner when no LLM is available."""

    def __init__(self, defaults: dict[str, Any] | None = None) -> None:
        self.defaults = defaults or {}

    def plan(self, request: str, context: dict[str, Any] | None = None) -> Plan:
        context = {**self.defaults, **(context or {})}
        text = request.lower()
        paths = self._extract_paths(request)
        steps: list[PlanStep] = []
        reasoning_parts: list[str] = []

        wants_prepare = any(word in text for word in ("prepare", "split", "dataset"))
        wants_preprocess = "preprocess" in text and "segment" not in text
        wants_segment = any(word in text for word in ("segment", "infer", "predict", "inference"))
        wants_evaluate = any(word in text for word in ("evaluate", "evaluation", "metrics", "test set"))
        wants_train = "train" in text or "training" in text
        wants_prune = any(word in text for word in ("prune", "compress", "distill"))

        raw_dir = self._pick_path(paths, keywords=("raw",), fallback=context.get("raw_dir", "raw"))
        output_dir = context.get("output_dir", "data")
        checkpoint = self._pick_path(
            paths,
            extensions=(".pth",),
            fallback=context.get("checkpoint", "checkpoints/best_model.pth"),
        )
        ct_input = self._pick_path(
            paths,
            extensions=(".nii", ".nii.gz"),
            exclude=("seg", "mask", "pred"),
            fallback=context.get("input"),
        )

        if wants_prepare or ("dataset" in text and raw_dir):
            steps.append(
                PlanStep(
                    tool="prepare_dataset",
                    description="Split raw VerSe data into train/val/test folders",
                    args={"raw_dir": raw_dir, "output_dir": output_dir},
                )
            )
            reasoning_parts.append("Detected dataset preparation request")

        if wants_preprocess and ct_input:
            output = self._derive_output(ct_input, suffix="_preprocessed.nii.gz")
            steps.append(
                PlanStep(
                    tool="preprocess_ct",
                    description="Preprocess CT volume for model input",
                    args={"input": ct_input, "output": output},
                )
            )
            reasoning_parts.append("Detected CT preprocessing request")

        if wants_segment:
            if not ct_input:
                ct_input = context.get("input", "path/to/ct.nii.gz")
            output = self._pick_path(
                paths,
                keywords=("pred", "mask", "seg"),
                fallback=self._derive_output(ct_input, suffix="_pred.nii.gz"),
            )
            steps.append(
                PlanStep(
                    tool="segment_spine",
                    description="Run 3D MFA spine segmentation",
                    args={
                        "input": ct_input,
                        "output": output,
                        "checkpoint": checkpoint,
                    },
                )
            )
            reasoning_parts.append("Detected segmentation request")

        if wants_train:
            steps.append(
                PlanStep(
                    tool="train_model",
                    description="Train 3D MFA model",
                    args={
                        "train_dir": context.get("train_dir", f"{output_dir}/train"),
                        "val_dir": context.get("val_dir", f"{output_dir}/val"),
                    },
                )
            )
            reasoning_parts.append("Detected training request")

        if wants_evaluate:
            steps.append(
                PlanStep(
                    tool="evaluate_model",
                    description="Evaluate model on held-out test cases",
                    args={
                        "checkpoint": checkpoint,
                        "test_dir": context.get("test_dir", f"{output_dir}/test"),
                    },
                )
            )
            reasoning_parts.append("Detected evaluation request")

        if wants_prune:
            steps.append(
                PlanStep(
                    tool="prune_model",
                    description="Compress trained model with multi-stage pruning",
                    args={
                        "checkpoint": checkpoint,
                        "train_dir": context.get("train_dir", f"{output_dir}/train"),
                        "output": context.get("pruned_output", "checkpoints/pruned_model.pth"),
                    },
                )
            )
            reasoning_parts.append("Detected pruning request")

        if not steps:
            if ct_input and checkpoint:
                steps.append(
                    PlanStep(
                        tool="segment_spine",
                        description="Default to spine segmentation when a CT path is present",
                        args={
                            "input": ct_input,
                            "output": self._derive_output(ct_input, suffix="_pred.nii.gz"),
                            "checkpoint": checkpoint,
                        },
                    )
                )
                reasoning_parts.append("No explicit intent matched; defaulted to segmentation")
            else:
                steps.append(
                    PlanStep(
                        tool="prepare_dataset",
                        description="Default to dataset preparation workflow",
                        args={"raw_dir": raw_dir, "output_dir": output_dir},
                    )
                )
                reasoning_parts.append("No explicit intent matched; defaulted to dataset preparation")

        return Plan(
            goal=request.strip(),
            steps=steps,
            planner="rule",
            reasoning="; ".join(reasoning_parts),
        )

    def _extract_paths(self, request: str) -> list[str]:
        matches = PATH_PATTERN.findall(request)
        cleaned: list[str] = []
        for match in matches:
            normalized = match.strip().strip("\"'")
            if normalized and normalized not in cleaned:
                cleaned.append(normalized)
        return cleaned

    def _pick_path(
        self,
        paths: list[str],
        keywords: tuple[str, ...] = (),
        extensions: tuple[str, ...] = (),
        exclude: tuple[str, ...] = (),
        fallback: str | None = None,
    ) -> str:
        for path in paths:
            lower = path.lower()
            if exclude and any(token in lower for token in exclude):
                continue
            if keywords and any(token in lower for token in keywords):
                return path
            if extensions and lower.endswith(extensions):
                return path
        if fallback:
            return fallback
        return paths[0] if paths else ""

    def _derive_output(self, input_path: str, suffix: str) -> str:
        path = Path(input_path)
        stem = path.name
        if stem.endswith(".nii.gz"):
            stem = stem[:-7]
        elif stem.endswith(".nii"):
            stem = stem[:-4]
        return str(path.with_name(f"{stem}{suffix}"))
