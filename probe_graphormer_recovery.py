#!/usr/bin/env python
"""Generate an isolated A33 RAM-adapted config or run one bounded CPU RAM probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from SpecEmbedding.utils.graphormer_recovery_probe import run_ram_profile, write_recovery_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    config = commands.add_parser("generate-config", help="copy an A33 config with RAM-only runtime changes")
    config.add_argument("--source-config", required=True, type=Path)
    config.add_argument("--configuration-receipt", required=True, type=Path,
                        help="explicit A33 receipt binding params.yaml, its GINE parent config and graphormer.json")
    config.add_argument("--storage-root", required=True, type=Path)
    config.add_argument("--run-name", required=True)
    config.add_argument("--activation-checkpoint", choices=("on", "off"), default="on",
                        help="Graphormer activation checkpointing (default: on)")

    profile = commands.add_parser("profile", help="run one workerless full-train CPU RAM diagnostic")
    profile.add_argument("--config", required=True, type=Path)
    profile.add_argument("--source-manifest", required=True, type=Path,
                         help="small A33 probe manifest; its prepared_inputs payload is never opened")
    profile.add_argument("--data-path", required=True, type=Path)
    profile.add_argument("--candidate-training-input", required=True, type=Path)
    profile.add_argument("--candidate-graph-cache", type=Path,
                         help="Optional fully audited train graph cache for negative graph-cache misses")
    profile.add_argument("--output-root", required=True, type=Path)
    profile.add_argument("--case", required=True, choices=("canonical", "tail350", "tail391"))
    profile.add_argument("--window-batches", type=int, default=8,
                         help="bounded prefix of full 128x16 production batches, from 0 through 16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "generate-config":
        report = write_recovery_config(
            args.source_config,
            configuration_receipt_path=args.configuration_receipt,
            storage_root=args.storage_root,
            run_name=args.run_name,
            activation_checkpoint=args.activation_checkpoint == "on",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    report = run_ram_profile(
        output_root=args.output_root,
        config_path=args.config,
        source_manifest_path=args.source_manifest,
        data_path=args.data_path,
        candidate_training_input_path=args.candidate_training_input,
        case=args.case,
        window_batches=args.window_batches,
        candidate_graph_cache_path=args.candidate_graph_cache,
    )
    print(json.dumps({
        "state": report["state"],
        "case": report["case"],
        "runtime_root": report["runtime_root"],
        "manifest": str(Path(report["runtime_root"]) / "recovery_ram_manifest.json"),
        "selected_batch_sha256": report["selected_case"]["actual_batch_sha256"],
        "selected_batch_relation_bytes": report["selected_case"]["actual_batch_tensor_inventory"]
        ["graphormer_relation_tensor_bytes"],
        "fulltrain_queries": report["fulltrain_audit"]["expected_epoch_counts"]["train"],
        "fullvalidation_queries": report["fulltrain_audit"]["expected_epoch_counts"]["val"],
        "window_batches": report["bounded_full_train_loader_window"]["bounded_batches"],
        "formal_result": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
