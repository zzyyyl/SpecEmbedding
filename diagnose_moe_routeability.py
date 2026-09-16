#!/usr/bin/env python3
"""Run the fixed CPU-only A12 z routeability diagnostic."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from SpecEmbedding.utils.moe_routeability import DiagnosticInputError, preflight_formal, run_formal


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g6-root", type=Path, required=True)
    parser.add_argument("--candidate-metadata", type=Path, required=True)
    parser.add_argument("--candidate-receipt", type=Path, required=True)
    parser.add_argument("--candidate-verification", type=Path, required=True)
    parser.add_argument("--measurement-dir", type=Path, required=True)
    parser.add_argument("--validation-metadata", type=Path, required=True)
    parser.add_argument("--validation-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true",
                        help="bind and recheck all inputs without fitting KMeans or writing output")
    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    args = build_parser().parse_args(argv)
    try:
        if args.preflight:
            print(json.dumps(preflight_formal(args), indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.output is None:
            build_parser().error("--output is required unless --preflight is used")
        output = run_formal(args)
    except DiagnosticInputError as error:
        print(f"diagnostic input error: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
