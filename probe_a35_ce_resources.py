#!/usr/bin/env python3
"""Thin CLI for guarded, resource-only A35 CE validation phases."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _add_config_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", required=True,
        help="Exact params.yaml/runtime config used by the separately generated formal preflight.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)

    prepare = subparsers.add_parser("prepare", help="Verify complete A35 inputs and prepare CE metadata.")
    _add_config_option(prepare)
    prepare.add_argument("--run-root", required=True)
    prepare.add_argument("--data-path", required=True)
    prepare.add_argument("--source-dir", required=True)
    prepare.add_argument("--legacy-tsv", required=True)
    prepare.add_argument("--candidate-training-input", required=True)
    prepare.add_argument("--validation-index", required=True)
    prepare.add_argument("--validation-graph-cache", required=True)
    prepare.add_argument("--baseline-checkpoint", required=True)
    prepare.add_argument("--baseline-decision", required=True)
    prepare.add_argument("--baseline-audit", required=True)
    prepare.add_argument("--baseline-verification", required=True)
    prepare.add_argument(
        "--maxshape-training-graph-cache", required=True,
        help="Complete audited train-candidate graph cache used only for shape bounds, never as formal input.",
    )
    prepare.add_argument("--deadline-seconds", type=int, required=True)
    prepare.add_argument("--guard-output-dir", required=True)

    for name, help_text in (
        ("measure", "Scan full training input, perform two full steps, and measure full-shape pressure."),
        ("full-validation", "Freshly encode all eligible validation queries without emitting scores/ranks."),
    ):
        phase = subparsers.add_parser(name, help=help_text)
        _add_config_option(phase)
        phase.add_argument("--run-root", required=True)
        phase.add_argument("--preflight-manifest", required=True)
        phase.add_argument("--device", choices=("cuda:0", "cuda:1"), required=True)
        phase.add_argument("--deadline-seconds", type=int, required=True)
        phase.add_argument("--guard-output-dir", required=True)

    seal = subparsers.add_parser("seal", help="Bind a completed phase to its terminal outer-guard receipt.")
    _add_config_option(seal)
    seal.add_argument("--run-root", required=True)
    seal.add_argument(
        "--phase", dest="target_phase", choices=("prepare", "measure", "full-validation"), required=True,
    )
    seal.add_argument("--guard-output-dir", required=True)
    seal.add_argument(
        "--deadline-receipt",
        help="Independent identity-bound external phase-deadline receipt; required for resource-only acceptance.",
    )

    audit = subparsers.add_parser("audit", help="Write a resource-only pass/pending audit from sealed phases.")
    _add_config_option(audit)
    audit.add_argument("--run-root", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = Path(args.config).expanduser().resolve(strict=True)
    os.environ["SPECEMBEDDING_CONFIG"] = str(config)
    if Path(os.environ["SPECEMBEDDING_CONFIG"]).resolve(strict=True) != config:
        raise RuntimeError("SPECEMBEDDING_CONFIG did not bind the explicitly selected A35 config")

    # Import only after the active config is fixed. The shared utility itself is
    # stdlib-only at import time; each guarded heavy phase imports ML/data code
    # only after verifying its live process limits and identity.
    from SpecEmbedding.utils import a35_ce_resource_probe as probe

    if args.operation == "prepare":
        result = probe.prepare_phase(args)
    elif args.operation == "measure":
        result = probe.measure_phase(args)
    elif args.operation == "full-validation":
        result = probe.full_validation_phase(args)
    elif args.operation == "seal":
        # The public --phase option identifies the phase being sealed. Keep
        # that target separate from the subcommand used to dispatch this CLI.
        args.phase = args.target_phase
        result = probe.seal_phase(args)
    elif args.operation == "audit":
        result = probe.audit_resource_only(args)
    else:
        raise RuntimeError(f"Unknown A35 resource-probe operation: {args.operation}")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"A35 resource probe failed closed: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2) from error
