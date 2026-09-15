"""Run the paired validation rank diagnostic for one completed optimization run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from SpecEmbedding.utils.paired_validation_diagnostic import (
    DEFAULT_VALIDATION_QUERIES,
    audit_paired_rank_migration,
    load_completed_run,
    write_paired_validation_diagnostic,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="Completed optimization run root")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory; an existing directory is refused")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        loaded = load_completed_run(args.run_root)
        result = audit_paired_rank_migration(
            loaded["validation_index"],
            loaded["fresh_snapshot"],
            loaded["selected_snapshot"],
            binding=loaded["binding"],
            expected_queries=DEFAULT_VALIDATION_QUERIES,
        )
        summary = write_paired_validation_diagnostic(result, args.output_dir)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"paired validation diagnostic failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps({key: summary[key] for key in (
        "state", "queries", "selected_epoch", "descriptive_not_causal", "formal_report_eligible",
    )}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
