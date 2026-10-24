#!/usr/bin/env python3
"""Dispatch exactly one root-authorized A35 GPU stage from a v1.5 manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from SpecEmbedding.utils.a35_gpu_stage import StageDispatchError, StageRequest, run_stage


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline_validation", "alignment42"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--admission-receipt", type=Path, required=True)
    parser.add_argument("--admission-sha256", required=True)
    parser.add_argument("--baseline-receipt", type=Path)
    parser.add_argument("--baseline-receipt-sha256")
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--guard-output-dir", type=Path, required=True)
    parser.add_argument("--gpu-claim-root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    expected_claim_root = Path("/data1/zyl/SpecEmbedding/audits/gpu_claims")
    claim_root = args.gpu_claim_root.expanduser().resolve()
    if claim_root != expected_claim_root:
        raise SystemExit(f"--gpu-claim-root must use the shared project claim directory: {expected_claim_root}")
    if (args.baseline_receipt is None) != (args.baseline_receipt_sha256 is None):
        raise SystemExit("--baseline-receipt and --baseline-receipt-sha256 must be supplied together")
    request = StageRequest(
        stage=args.stage,
        manifest_path=args.manifest.expanduser().resolve(),
        admission_path=args.admission_receipt.expanduser().resolve(),
        admission_sha256=args.admission_sha256,
        storage_root=args.storage_root.expanduser().resolve(),
        runtime_root=args.runtime_root.expanduser().resolve(),
        guard_output_dir=args.guard_output_dir.expanduser(),
        baseline_receipt_path=(args.baseline_receipt.expanduser().resolve() if args.baseline_receipt else None),
        baseline_receipt_sha256=args.baseline_receipt_sha256,
    )
    dispatcher_root = Path(__file__).resolve().parent
    try:
        result = run_stage(request, dispatcher_root=dispatcher_root)
    except (StageDispatchError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"A35 GPU stage dispatch failed: {error}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({"state": result["state"], "stage": result["stage"],
                      "receipt": str(request.manifest_path.parent / "stage_dispatch" / f"{request.stage}.json")},
                     ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
