"""Run the fresh A12 parent validation on the A24 9,728-query view."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from SpecEmbedding.utils.simulation_alignment_validation import (
    run_simulation_validation,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--runtime-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="New baseline_validation directory; writes metrics.json and baseline_epoch000.pt here")
    parser.add_argument("--device", required=True,
                        help="Explicit cuda:N device; production validation rejects CPU")
    parser.add_argument("--validation-index", type=Path,
                        help="Optional profile validation index; defaults to validation/simulation_val.pt")
    parser.add_argument("--graph-cache", type=Path,
                        help="Optional read-only cache built from the complete original validation index")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    report = run_simulation_validation(
        args.checkpoint, args.profile_manifest, args.runtime_config, args.output,
        device=args.device, validation_index=args.validation_index, graph_cache=args.graph_cache,
    )
    print(json.dumps({"state": report["state"], "metrics": report["metrics"],
                      "output": str(args.output.resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
