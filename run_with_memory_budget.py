"""Thin production CLI for the unprivileged task memory supervisor."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from SpecEmbedding.utils.task_memory_budget import MIB, MemoryBudget, MemoryBudgetError, run_supervised


def _positive_mib(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer MiB value") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer MiB value")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one fixed argv with explicit per-process AS/DATA limits and a task RSS/headroom watchdog. "
            "This is not a task-wide RAM hard limit."
        )
    )
    parser.add_argument("--main-as-mib", type=_positive_mib, required=True)
    parser.add_argument("--main-data-mib", type=_positive_mib, required=True)
    parser.add_argument("--task-rss-stop-mib", type=_positive_mib, required=True)
    parser.add_argument("--min-host-memavailable-mib", type=_positive_mib, required=True)
    parser.add_argument("--max-owned-children", type=_nonnegative_int, required=True)
    parser.add_argument("--worker-data-mib", type=_positive_mib)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _split_args(argv: Sequence[str]) -> Tuple[argparse.Namespace, List[str]]:
    try:
        separator = list(argv).index("--")
    except ValueError as error:
        raise MemoryBudgetError("production CLI requires `--` before the fixed command argv") from error
    parser = _parser()
    args = parser.parse_args(list(argv[:separator]))
    command = list(argv[separator + 1 :])
    if not command or any("\x00" in arg for arg in command):
        raise MemoryBudgetError("command argv must be non-empty and contain no NUL bytes")
    return args, command


def _production_output_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    try:
        common = os.path.commonpath(("/data1", str(resolved)))
    except ValueError as error:
        raise MemoryBudgetError("output directory must be below /data1") from error
    if common != "/data1" or resolved == Path("/data1"):
        raise MemoryBudgetError("output directory must be a new child path below /data1")
    return resolved


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        args, command = _split_args(arguments)
        if args.max_owned_children > 0 and args.worker_data_mib is None:
            raise MemoryBudgetError("--worker-data-mib is required when --max-owned-children is positive")
        if args.max_owned_children == 0 and args.worker_data_mib is not None:
            raise MemoryBudgetError("--worker-data-mib must be omitted when no children are allowed")
        output_dir = _production_output_path(args.output_dir)
        budget = MemoryBudget(
            main_as_bytes=args.main_as_mib * MIB,
            main_data_bytes=args.main_data_mib * MIB,
            task_rss_stop_bytes=args.task_rss_stop_mib * MIB,
            min_host_available_bytes=args.min_host_memavailable_mib * MIB,
            max_owned_children=args.max_owned_children,
            worker_data_bytes=args.worker_data_mib * MIB if args.worker_data_mib is not None else None,
        )
        receipt = run_supervised(command, budget, output_dir)
        return 0 if receipt["terminal_state"] == "completed" else 1
    except (MemoryBudgetError, OSError, ValueError) as error:
        print("memory budget launch failed: %s" % error, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
