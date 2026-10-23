"""Run one identity-bound, deadline-limited A35 resource-only phase."""

from __future__ import annotations

import argparse
import json
import sys

from SpecEmbedding.utils.a35_phase_control import (
    PhaseControlError,
    controller_request_from_json,
    run_a35_resource_phase,
    run_adapter_request,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--control-request", help="Bounded JSON with explicit resource CLI and phase paths")
    modes.add_argument("--adapter-request", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.adapter_request:
            run_adapter_request(args.adapter_request)
            raise PhaseControlError("Adapter returned without execing the resource CLI")
        request = controller_request_from_json(args.control_request)
        receipt = run_a35_resource_phase(**request)
        print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
        return 0
    except (PhaseControlError, OSError, ValueError, TypeError) as error:
        print(f"A35 resource phase failed: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
