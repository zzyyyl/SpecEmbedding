#!/usr/bin/env python3
"""One-shot, nonformal A33 Graphormer resource measurement.

Invoke only through the registered run_with_memory_budget.py wrapper after a
separate phase-resource budget has been reviewed.  This entry does not train
an epoch and exposes no synthetic-data override.
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure an A33 Graphormer resource phase. Default: 3 registered train steps, "
            "complete validation/retrieval and strict scratch checkpoint reload. "
            "--checkpoint-ab runs training-only checkpoint ON/OFF; resource-only, never a model result."
        ),
    )
    parser.add_argument("--config", required=True, help="Generated RAM-adapted params.yaml")
    parser.add_argument("--legacy-manifest", required=True, help="Bound inert A33 source manifest")
    parser.add_argument("--data", required=True, help="MassSpecGym v1.5 source data root")
    parser.add_argument("--candidate-training-input", required=True,
                        help="Verified full-train natural-candidate input receipt")
    parser.add_argument("--validation-index", required=True,
                        help="Bound 19,423-query / 827,600-molecule validation index")
    parser.add_argument("--validation-graph-cache", required=True,
                        help="Complete audited validation graph cache")
    parser.add_argument("--train-graph-cache", required=True,
                        help="Complete audited 5,711,753-molecule train graph cache")
    parser.add_argument("--use-candidate-graph-cache", action="store_true",
                        help="Use --train-graph-cache for negative candidate graph-cache misses (opt-in)")
    parser.add_argument("--checkpoint-ab", action="store_true",
                        help="Run training-only checkpoint ON/OFF comparison; not full RAM acceptance")
    parser.add_argument("--cache-bounds-receipt", required=True,
                        help="Separately reviewed stdlib-only full train-cache bounds receipt")
    parser.add_argument("--output-root", required=True,
                        help="New exclusive nonformal scratch output under /data1/zyl/SpecEmbedding")
    parser.add_argument("--phase-source-root", required=True,
                        help="Clean fixed checkout that contains this phase module and CLI")
    parser.add_argument("--phase-source-commit", required=True,
                        help="Expected full commit SHA of the clean phase checkout")
    parser.add_argument("--device", required=True, help="Must be explicit cuda:0")
    parser.add_argument("--physical-gpu", type=int, required=True, help="Must be physical nvidia-smi GPU 0")
    parser.add_argument("--gpu-uuid", required=True, help="Pinned physical GPU UUID")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from SpecEmbedding.utils.graphormer_phase_probe import run_phase_cli

    try:
        result = run_phase_cli(args)
    except Exception as error:
        print(f"A33 phase resource probe failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

