#!/usr/bin/env python3
"""Validate a pre-created task cgroup, then exec a worker in the same PID."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Sequence

from SpecEmbedding.utils.task_memory_guard import (
    FAILURE_EXIT_CODE,
    GuardError,
    _write_json_receipt,
    exec_in_place,
    json_line,
    verify_memory_guard,
)


def _bytes(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a decimal integer number of bytes") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify an administrator/systemd-created memory cgroup and exec a worker in place. "
            "This command never creates or changes a cgroup."
        )
    )
    parser.add_argument(
        "--ram-bytes",
        dest="ram_bytes",
        type=_bytes,
        required=True,
        help="explicit finite RAM hard-limit budget in bytes",
    )
    parser.add_argument(
        "--swap-bytes",
        dest="swap_bytes",
        type=_bytes,
        required=True,
        help="explicit finite swap budget in bytes (v1 uses RAM+swap memsw total)",
    )
    parser.add_argument(
        "--expected-cgroup",
        required=True,
        help="controller-relative cgroup path that must exactly match /proc/self/cgroup",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        help="optional non-overwriting JSON receipt path below /data1",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate and print the JSON receipt without execing a command",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command to exec after --")
    return parser


def _error_receipt(error: str, *, command: Sequence[str] = (), status: str = "verification_failed") -> dict[str, Any]:
    return {
        "ok": False,
        "status": status,
        "error": error,
        "command": {"argv": list(command), "cwd": os.getcwd()},
        "verification": {
            "preconfigured_cgroup_only": True,
            "cgroup_mutated": False,
            "child_started": False,
            "rlimit_as_used": False,
            "rss_polling_used": False,
        },
        "execution": {
            "status": status,
            "command_not_started": True,
            "argv": list(command),
            "cwd": os.getcwd(),
        },
    }


def _success_receipt(receipt: dict[str, Any], command: Sequence[str]) -> dict[str, Any]:
    receipt["status"] = "boundary_verified"
    receipt["command"] = {"argv": list(command), "cwd": os.getcwd()}
    receipt["execution"] = {
        "status": "boundary_verified",
        "command_not_yet_executed": True,
        "argv": list(command),
        "cwd": os.getcwd(),
    }
    return receipt


def main(
    argv: Sequence[str] | None = None,
    *,
    exec_fn: Any | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not args.check_only and not command:
        parser.error("a command is required unless --check-only is given")
    if args.check_only and command:
        parser.error("--check-only cannot be combined with a command")
    if args.check_only and args.receipt is not None:
        parser.error("--check-only is read-only and cannot write --receipt")

    try:
        receipt = verify_memory_guard(
            args.ram_bytes,
            args.swap_bytes,
            args.expected_cgroup,
        )
        receipt = _success_receipt(receipt, command)
        if args.receipt is not None:
            _write_json_receipt(args.receipt, receipt)
    except (GuardError, OSError, ValueError) as exc:
        failure = _error_receipt(str(exc), command=command)
        print(json_line(failure), flush=True)
        return FAILURE_EXIT_CODE

    print(json_line(receipt), flush=True)
    if args.check_only:
        return 0
    try:
        exec_in_place(command, environ=os.environ, exec_fn=exec_fn)
    except (GuardError, OSError, ValueError) as exc:
        # execvpe either replaces this PID or fails before starting a child.
        print(json_line(_error_receipt(str(exc), command=command, status="exec_failed")), flush=True)
        return 127
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
