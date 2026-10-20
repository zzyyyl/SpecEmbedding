"""Run the isolated A33 completion audit against an immutable producer run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from SpecEmbedding.utils.a33_completion_leaf import (
    ROOT,
    CompletionLeafError,
    run_completion_audit,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--producer-source-root", type=Path, required=True)
    parser.add_argument("--producer-source-commit", required=True)
    parser.add_argument("--auditor-source-root", type=Path, default=ROOT)
    parser.add_argument("--auditor-source-commit", required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--terminal-sha256", required=True)
    parser.add_argument("--expected-hostname", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(arguments)
    try:
        result = run_completion_audit(args, script_argv=arguments, script_path=Path(sys.argv[0]))
    except CompletionLeafError as error:
        print(f"A33 completion audit leaf failed closed: {error}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
