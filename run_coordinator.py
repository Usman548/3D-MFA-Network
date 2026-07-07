"""
LLM-based imaging coordinator with rule-based fallback.

Examples:
  python run_coordinator.py "Segment spine from ct.nii.gz using checkpoints/best_model.pth"
  python run_coordinator.py --plan-only "Prepare dataset from raw and evaluate on test set"
  python run_coordinator.py --force-rule "Preprocess ct.nii.gz"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from coordinator import ImagingCoordinator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan and execute 3D MFA imaging workflows with an LLM or rule-based coordinator",
    )
    parser.add_argument("request", nargs="?", help="Natural-language imaging task")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--plan-only", action="store_true", help="Print the plan without executing")
    parser.add_argument("--force-rule", action="store_true", help="Use rule-based planner only")
    parser.add_argument("--force-llm", action="store_true", help="Require LLM planner")
    parser.add_argument("--list-tools", action="store_true", help="List available imaging tools")
    parser.add_argument("--context", default=None, help="JSON context for planning/execution")
    parser.add_argument("--output", default=None, help="Optional JSON report output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coordinator = ImagingCoordinator(
        config=args.config,
        prefer_llm=not args.force_rule,
    )

    if args.list_tools:
        print(json.dumps(coordinator.list_tools(), indent=2))
        return

    if not args.request:
        raise SystemExit("Provide a request string or use --list-tools")

    context = json.loads(args.context) if args.context else None

    if args.force_llm and not coordinator.llm_planner.available:
        raise SystemExit("LLM planner requested but OPENAI_API_KEY is not configured")

    plan = coordinator.plan(args.request, context=context)
    print("Plan")
    print("-" * 40)
    print(json.dumps(plan.to_dict(), indent=2))

    if args.plan_only:
        return

    report = coordinator.execute(args.request, context=context, plan=plan)
    print("\nExecution")
    print("-" * 40)
    print(json.dumps(report.to_dict(), indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nSaved report to {output_path}")

    if not report.success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
