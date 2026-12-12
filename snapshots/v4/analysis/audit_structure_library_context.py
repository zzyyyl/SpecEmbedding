"""Audit the ordered candidate composition for the fixed L02 validation run."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from SpecEmbedding.utils.structure_library_candidate_context import run_candidate_context_audit


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-run", required=True)
    parser.add_argument("--expected-summary-sha256", required=True)
    parser.add_argument("--raw-validation-tsv", required=True)
    parser.add_argument("--expected-raw-validation-sha256", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = run_candidate_context_audit(
            coverage_run=args.coverage_run,
            expected_summary_sha256=args.expected_summary_sha256,
            raw_validation_tsv=args.raw_validation_tsv,
            expected_raw_validation_sha256=args.expected_raw_validation_sha256,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError) as error:
        print(f"candidate-context audit failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
