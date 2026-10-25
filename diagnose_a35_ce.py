"""Run the registered A35 train-known-median collision-energy sensitivity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from SpecEmbedding.utils.a35_ce_sensitivity import run_ce_sensitivity


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion-audit", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Audited A35 runtime YAML")
    parser.add_argument("--data-path", type=Path, required=True, help="MassSpecGym dataset directory")
    parser.add_argument("--index", type=Path, required=True, help="Audited full validation index")
    parser.add_argument("--selection", type=Path, required=True, help="Selected alignment_selection.json")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Selected best_model_stage2.pth")
    parser.add_argument("--spectrum-condition-cache", type=Path, required=True,
                        help="Audited A35 train/validation CE metadata cache")
    parser.add_argument("--graph-cache", type=Path, required=True, help="Audited validation molecule graph cache")
    parser.add_argument("--device", required=True, help="Explicit cuda:N selected by the GPU admission path")
    parser.add_argument("--output", type=Path, required=True, help="New external /data1 diagnostic directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = run_ce_sensitivity(args)
        print(json.dumps({
            "state": result["state"],
            "output": str(args.output.resolve()),
            "queries": result["queries"],
            "selected_epoch": result["checkpoint"]["selected_epoch"],
            "paired_metrics": result["evaluation"]["paired_metrics"],
        }, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        print(f"A35 CE sensitivity diagnostic failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
