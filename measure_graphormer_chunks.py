#!/usr/bin/env python3
"""Run one admitted A33 Graphormer chunk measurement child.

The controller owns GPU admission and the inherited claim descriptor.  This
entry point only revalidates the immutable request immediately before model
forward, then delegates the actual measurement to the public chunk-measure
module.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from SpecEmbedding.utils.graphormer_chunk_dispatch import (
    ChunkDispatchError,
    _report_check,
    _validate_measure_environment,
    preflight_request,
    validate_request,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Explicit logical cuda:N selected by the controller")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        request_path = args.request.expanduser().resolve()
        binding = validate_request(request_path, allow_existing_outputs=True)
        if args.output_root.expanduser().resolve() != binding.output_root:
            raise ChunkDispatchError("measurement --output-root differs from the request")
        if os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") != "1":
            raise ChunkDispatchError("SPECEMBEDDING_REQUIRE_CUDA=1 is required for the measure child")
        if os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_DEVICE") != args.device:
            raise ChunkDispatchError("measure device differs from SPECEMBEDDING_EXPECTED_CUDA_DEVICE")
        environment_binding = _validate_measure_environment(binding, args.device)
        preflight_request(binding)
        try:
            from SpecEmbedding.utils.graphormer_chunk_measure import measure_chunk_probe
        except (ImportError, ModuleNotFoundError) as error:
            raise ChunkDispatchError("graphormer chunk measure module is unavailable") from error
        report = measure_chunk_probe(
            manifest_path=binding.manifest_path,
            device=args.device,
            output_root=binding.output_root,
            source_entry_path=binding.source_root / Path(__file__).name,
            require_original_worktree=True,
        )
        if not isinstance(report, dict) or report.get("state") != "complete":
            raise ChunkDispatchError("public chunk measure did not return a complete report")
        checked = _report_check(binding, device=args.device)
        checked = {**checked, "gpu_environment_binding": environment_binding}
        print(json.dumps(_jsonable(checked), sort_keys=True), flush=True)
        return 0
    except (ChunkDispatchError, OSError, RuntimeError, ValueError, TypeError) as error:
        print(f"A33 Graphormer chunk measure failed: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
