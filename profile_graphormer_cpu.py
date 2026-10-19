#!/usr/bin/env python
"""Profile only A33's existing eight-batch Graphormer CPU loader window."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from SpecEmbedding.utils.graphormer_cpu_profile import (
    GraphormerCPUProfileError,
    run_graphormer_cpu_profile,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="A33 generated recovery profile config bound to its source receipt")
    parser.add_argument("--source-manifest", required=True, type=Path,
                        help="Small A33 manifest; the inherited prepared_inputs payload is not opened")
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--candidate-training-input", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path,
                        help="New exclusive output directory below /data1")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        receipt = run_graphormer_cpu_profile(
            config_path=args.config,
            source_manifest_path=args.source_manifest,
            data_path=args.data_path,
            candidate_training_input_path=args.candidate_training_input,
            output_root=args.output_root,
        )
    except (GraphormerCPUProfileError, OSError, ValueError, RuntimeError) as error:
        print(f"Graphormer CPU profile failed: {error}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({
        "state": receipt["state"],
        "formal_result": receipt["formal_result"],
        "case": receipt["case"],
        "window_batches": receipt["window_batches"],
        "fulltrain_queries": receipt["fulltrain_queries"],
        "fullvalidation_queries": receipt["fullvalidation_queries"],
        "profile_file": receipt["profile_file"]["path"],
        "profile_receipt": str(args.output_root.resolve() / "cpu_profile_receipt.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
