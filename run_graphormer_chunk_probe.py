#!/usr/bin/env python3
"""Validate or dispatch one prepared A33 Graphormer chunk measurement."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from SpecEmbedding.utils.graphormer_chunk_dispatch import (
    ChunkDispatchError,
    dispatch,
    preflight_request,
    validate_request,
)


def _validated_payload(binding) -> dict:
    return {
        "state": "validated",
        "schema_version": binding.manifest.get("schema_version"),
        "request": str(binding.request_path),
        "request_sha256": binding.request_sha256,
        "source": {"path": str(binding.source_root), "commit": binding.source_commit},
        "manifest": {"path": str(binding.manifest_path), "sha256": binding.manifest_sha256},
        "storage_root": str(binding.storage_root),
        "runtime_root": str(binding.runtime_root),
        "output_root": str(binding.output_root),
        "log_root": str(binding.log_root),
        "controller_root": str(binding.controller_root),
        "gpu_claim_root": str(binding.gpu_claim_root),
        "gpu_pool": list(binding.gpu_pool),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    dispatch_parser = subparsers.add_parser("dispatch", help="admit one GPU and run the child")
    dispatch_parser.add_argument("--request", type=Path, required=True)
    dispatch_parser.add_argument("--validate-only", action="store_true",
                                 help="run source/manifest preflight without creating a controller or waiting")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        path = args.request.expanduser().resolve()
        binding = validate_request(path)
        if args.validate_only:
            preflight_request(binding)
            print(json.dumps(_validated_payload(binding), sort_keys=True), flush=True)
            return 0
        return dispatch(path)
    except (ChunkDispatchError, OSError, RuntimeError, ValueError, TypeError) as error:
        print(f"A33 Graphormer chunk dispatch failed: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
