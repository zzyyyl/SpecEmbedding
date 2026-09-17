#!/usr/bin/env python
"""Prepare the CPU inputs for the A33 chunked Graphormer resource probe.

Only ``--mode prepare`` is available in this stage.  The command requires all
input and output paths explicitly, writes a new independent output root, and
never constructs a model or dispatches CUDA.  A later measurement controller
will consume the manifest and the two tail payloads after its own synthetic
CUDA checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from SpecEmbedding.utils.graphormer_chunk_probe import (
    CHUNK_PROBE_SCHEMA_VERSION,
    RESOURCE_REPLAY_SEED,
    prepare_chunk_probe,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare",), required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--old-manifest", required=True, type=Path)
    parser.add_argument("--old-prepared-inputs", "--prepared-inputs", required=True, dest="old_prepared_inputs", type=Path)
    parser.add_argument("--tail-receipt", required=True, type=Path)
    parser.add_argument("--tail-verification", required=True, type=Path)
    parser.add_argument("--candidate-metadata", required=True, type=Path)
    parser.add_argument("--node-ptr", required=True, type=Path)
    parser.add_argument("--training-graph-cache", "--graph-cache", required=True, dest="training_graph_cache", type=Path)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--candidate-training-input", required=True, type=Path)
    parser.add_argument("--old-probe-config", "--config", required=True, dest="old_probe_config", type=Path)
    parser.add_argument("--graphormer-config", required=True, type=Path)
    parser.add_argument("--execution-config", required=True, type=Path)
    parser.add_argument("--legacy-request", type=Path)
    parser.add_argument("--replay-seed", type=int, default=RESOURCE_REPLAY_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.mode != "prepare":  # Defensive; argparse currently has one mode.
        raise ValueError(f"Unsupported chunk probe mode: {args.mode}")
    manifest = prepare_chunk_probe(
        output_root=args.output_root,
        old_manifest_path=args.old_manifest,
        old_prepared_inputs_path=args.old_prepared_inputs,
        tail_receipt_path=args.tail_receipt,
        tail_verification_path=args.tail_verification,
        candidate_metadata_path=args.candidate_metadata,
        node_ptr_path=args.node_ptr,
        training_graph_cache_path=args.training_graph_cache,
        data_path=args.data_path,
        candidate_training_input_path=args.candidate_training_input,
        old_probe_config_path=args.old_probe_config,
        graphormer_config_path=args.graphormer_config,
        execution_config_path=args.execution_config,
        legacy_request_path=args.legacy_request,
        replay_seed=args.replay_seed,
    )
    print(json.dumps({
        "schema_version": CHUNK_PROBE_SCHEMA_VERSION,
        "state": manifest["state"],
        "runtime_root": manifest["runtime_root"],
        "manifest": str(Path(manifest["runtime_root"]) / "probe_manifest.json"),
        "cases": {
            name: {
                "payload": report["payload"]["path"],
                "batch_sha256": report["batch_sha256"],
                "chunk_spans": {
                    "positive": len(report["chunk_plan"]["positive"]["spans"]),
                    "negative": len(report["chunk_plan"]["negative"]["spans"]),
                },
            }
            for name, report in manifest["cases"].items()
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
