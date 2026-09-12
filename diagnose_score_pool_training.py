#!/usr/bin/env python
"""Run the A22 CPU score-pool mechanism and rank-migration diagnostics.

This entry point only reads verified artifacts and performs CPU sampling/rank
replay.  It does not load a model, run a forward pass, read test inputs, or
fall back to an unbound score pool.  All formal paths and source files are
explicit command-line arguments; no private workstation path is assumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from SpecEmbedding.utils.candidate_training import read_candidate_training_input
from SpecEmbedding.utils.retrieval_validation import load_validation_index
from SpecEmbedding.utils.score_pool_diagnostics import (
    DEFAULT_TRAIN_QUERIES,
    DEFAULT_VAL_EXCLUSIONS,
    DEFAULT_VALIDATION_QUERIES,
    audit_rank_migration,
    diagnose_score_pool,
    sha256_file,
    validate_completed_audit,
    validate_forward_receipt,
    validate_pool_artifact,
    validate_selection_binding,
    write_migration_diagnostic,
    write_partition_diagnostic,
)


def _json(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {resolved}")
    return payload


def _exclusions(raw: str) -> list[int]:
    if not raw:
        return []
    values = [int(item) for item in raw.split(",") if item.strip()]
    if len(values) != len(set(values)) or any(value < 0 for value in values):
        raise ValueError("--val-exclusions must contain unique non-negative integers")
    return values


def _counts(args: argparse.Namespace) -> dict[str, int]:
    return {"train": args.expected_train_queries, "val": args.expected_val_queries,
            "test": args.expected_test_queries}


def _load_train(args: argparse.Namespace):
    settings = _json(args.candidate_settings)
    index, receipt, fingerprint = read_candidate_training_input(
        args.candidate_input,
        args.data_path,
        settings,
        _counts(args),
        _exclusions(args.val_exclusions),
    )
    if len(index) != args.expected_train_queries:
        raise ValueError("Loaded candidate input does not cover the expected train query count")
    return index, receipt, fingerprint


def _load_score_pool_input(path: str | Path, args: argparse.Namespace, *, candidate_receipt=None):
    """Read the fixed A22 input receipt and derive, rather than override, policy."""

    resolved = Path(path).expanduser().resolve()
    before = {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}
    payload = _json(resolved)
    after = {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}
    if before != after:
        raise ValueError(f"Score-pool input receipt changed while it was read: {resolved}")
    if payload.get("state") != "verified_score_pool_alignment_inputs":
        raise ValueError("Score-pool diagnostic requires the completed score-pool input preflight receipt")
    if payload.get("queries") != args.expected_train_queries or payload.get("forcing") is not False:
        raise ValueError("Score-pool input receipt does not cover the complete natural train split")
    settings = payload.get("settings")
    if not isinstance(settings, dict) or settings.get("enabled") is not True:
        raise ValueError("Score-pool input receipt lacks enabled fixed settings")
    required = ("warmup_end", "refresh_period", "negative_count", "top_pool_size", "hard_count",
                "score_scale", "require_forward_receipt")
    if any(name not in settings for name in required):
        raise ValueError("Score-pool input receipt lacks a fixed sampling binding")
    if settings["require_forward_receipt"] is not True or settings["score_scale"] != "model_logit_scale":
        raise ValueError("Score-pool input receipt is not the formal model-score protocol")
    for name in ("warmup_end", "refresh_period", "negative_count", "top_pool_size", "hard_count"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Score-pool input setting {name} must be an integer")
        if name == "warmup_end":
            invalid_range = value < 0
        else:
            invalid_range = value <= 0
        if invalid_range:
            raise ValueError(f"Score-pool input setting {name} is out of range")
    candidate_metadata = payload.get("candidate_training")
    if candidate_receipt is not None and (
        not isinstance(candidate_metadata, dict)
        or candidate_metadata.get("settings") != candidate_receipt.get("settings")
    ):
        raise ValueError("Score-pool input candidate settings differ from the verified candidate receipt")
    for name in ("warmup_end", "negative_count", "top_pool_size", "hard_count"):
        override = getattr(args, name)
        if override is not None and int(override) != int(settings[name]):
            raise ValueError(f"CLI {name} differs from the pinned score-pool input")
    return payload, before, settings


def _load_snapshot(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    before = {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}
    snapshot = torch.load(resolved, map_location="cpu", weights_only=False)
    after = {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}
    if before != after:
        raise ValueError(f"Validation snapshot changed while it was read: {resolved}")
    if not isinstance(snapshot, dict):
        raise ValueError(f"Validation snapshot must contain a mapping: {resolved}")
    return snapshot, after


def _run_root(path: Path) -> Path:
    for ancestor in (path.parent, *path.parents):
        if (ancestor / "status.json").is_file() and (ancestor / "data").is_dir():
            return ancestor
    raise ValueError(f"Cannot identify the owning optimization run for snapshot: {path}")


def _formal_bindings(args: argparse.Namespace, index):
    # The explicit CPU device is reserved for the synthetic writer/audit
    # integration test.  A formal run must consume the outer optimization
    # completion receipt, whose artifact map binds the selected checkpoint,
    # validation snapshots, source files, and score-pool replay report.
    if args.expected_device_prefix != "cpu":
        if not isinstance(args.expected_device_prefix, str) or not args.expected_device_prefix.startswith("cuda:"):
            raise ValueError("Formal diagnostics require an explicit cuda: device prefix")
        if (args.expected_train_queries != DEFAULT_TRAIN_QUERIES
                or args.expected_validation_queries != DEFAULT_VALIDATION_QUERIES
                or args.expected_val_queries != 19429
                or args.expected_test_queries != 17556
                or _exclusions(args.val_exclusions) != list(DEFAULT_VAL_EXCLUSIONS)):
            raise ValueError("Formal diagnostics require the fixed full v1.5 split counts and exclusions")
    selected = validate_selection_binding(
        args.selection,
        args.selected_checkpoint,
        selected_epoch=args.selected_epoch,
        expected_checkpoint_sha256=args.selected_checkpoint_sha256,
    )
    audit = validate_completed_audit(
        args.audit_receipt,
        expected_queries=args.expected_train_queries,
        expected_sha256=args.audit_sha256,
        expected_selected_epoch=args.selected_epoch,
    )
    if selected["selected_epoch"] != args.selected_epoch:
        raise ValueError("Selection epoch differs from the requested diagnostic epoch")
    if args.seed is not None and args.seed != selected["seed"]:
        raise ValueError("CLI seed differs from the frozen selection seed")
    if audit.get("seed") is not None and audit["seed"] != selected["seed"]:
        raise ValueError("Completed audit seed differs from the frozen selection seed")
    # Bind the decision and checkpoint before either partition or migration
    # consumes artifacts.  In particular, migration must not be able to pair
    # a valid same-epoch snapshot with a different selection file.
    _require_audit_artifact(audit, selected["path"], selected["sha256"])
    _require_audit_artifact(audit, selected["checkpoint"]["path"], selected["checkpoint"]["sha256"])
    if args.expected_device_prefix != "cpu" and audit.get("optimization_wrapper") is not True:
        raise ValueError("Formal diagnostics require the complete optimization audit wrapper, not a detached score-pool report")
    return selected, audit


def _require_audit_artifact(audit: dict[str, Any], path: str | Path, digest: str) -> None:
    artifacts = audit.get("artifact_sha256", {})
    if artifacts:
        resolved = str(Path(path).expanduser().resolve())
        if artifacts.get(resolved) != digest:
            raise ValueError(f"Completion audit does not bind diagnostic artifact: {resolved}")


def _require_score_input_audit_binding(audit: dict[str, Any], score_input: dict[str, Any]) -> None:
    if audit.get("input_provenance") != score_input:
        raise ValueError("Completion audit score-pool input provenance differs from the supplied JSON receipt")


def _run_partition(args: argparse.Namespace, output_dir: Path, loaded=None, bindings=None) -> dict[str, Any]:
    index, candidate_receipt, candidate_fingerprint = loaded or _load_train(args)
    selected, audit = bindings or _formal_bindings(args, index)
    score_input, score_input_record, score_settings = _load_score_pool_input(
        args.score_pool_input, args, candidate_receipt=candidate_receipt
    )
    _require_score_input_audit_binding(audit, score_input)
    _require_audit_artifact(audit, args.candidate_input, candidate_fingerprint["sha256"])
    _require_audit_artifact(audit, args.score_pool_input, score_input_record["sha256"])
    del score_input
    warmup_end = int(score_settings["warmup_end"])
    refresh_period = int(score_settings["refresh_period"])
    negative_count = int(score_settings["negative_count"])
    top_pool_size = int(score_settings["top_pool_size"])
    hard_count = int(score_settings["hard_count"])
    pool = None
    forward = None
    pool_record = None
    if args.selected_epoch <= warmup_end:
        if any(value is not None for value in (args.pool_file, args.forward_receipt)):
            raise ValueError("Warmup selected checkpoints must not receive a later score pool or forward receipt")
    else:
        if not args.pool_file or not args.forward_receipt:
            raise ValueError("Post-warmup diagnostics require --pool-file and --forward-receipt")
        forward_payload = _json(args.forward_receipt)
        pool_record = forward_payload.get("pool_file")
        if not isinstance(pool_record, dict):
            raise ValueError("Forward receipt lacks pool_file binding")
        pool = _read_pool_for_receipt(
            args.pool_file, pool_record, index,
            negative_count=negative_count,
            top_pool_size=top_pool_size,
            hard_count=hard_count,
            expected_checkpoint_sha256=forward_payload["model_state_tensor_sha256"],
            expected_source_epoch=forward_payload["source_epoch"],
            expected_applicable_epoch_start=forward_payload["applicable_epoch_start"],
            expected_applicable_epoch_end=forward_payload["applicable_epoch_end"],
            expected_score_scale=forward_payload["score_scale"],
        )
        forward = validate_forward_receipt(
            args.forward_receipt,
            pool,
            args.pool_file,
            expected_device_prefix=args.expected_device_prefix,
            expected_query_count=args.expected_train_queries,
        )
        if pool.pool_version != forward_payload["pool_version"]:
            raise ValueError("Forward receipt pool version differs from the loaded pool")
        _require_audit_artifact(audit, forward["path"], forward["sha256"])
        _require_audit_artifact(audit, args.pool_file, pool_record["sha256"])
    binding = {
        "candidate_input": candidate_fingerprint,
        "candidate_settings_sha256": sha256_file(args.candidate_settings),
        "score_pool_input": score_input_record,
        "score_pool_settings": score_settings,
        "selection": selected,
        "completed_audit": audit,
        "forward_receipt": forward,
        "pool_file": pool_record,
        "formal_source": (
            "verified_train_candidates_and_complete_score_pool_replay"
            if args.expected_device_prefix != "cpu" else None
        ),
        "execution_mode": "formal_cuda" if args.expected_device_prefix != "cpu" else "synthetic_cpu",
    }
    result = diagnose_score_pool(
        index,
        pool,
        selected_epoch=args.selected_epoch,
        seed=selected["seed"],
        warmup_end=warmup_end,
        refresh_period=refresh_period,
        expected_train_queries=args.expected_train_queries,
        expected_negative_count=negative_count,
        expected_top_pool_size=top_pool_size,
        expected_hard_count=hard_count,
        binding=binding,
    )
    return write_partition_diagnostic(result, output_dir)


def _read_pool_for_receipt(
    path: str | Path,
    record: dict[str, Any],
    index,
    *,
    negative_count: int,
    top_pool_size: int,
    hard_count: int,
    expected_checkpoint_sha256: str | None = None,
    expected_source_epoch: int | None = None,
    expected_applicable_epoch_start: int | None = None,
    expected_applicable_epoch_end: int | None = None,
    expected_score_scale: float | None = None,
):
    """Read enough of a pool to let strict forward-receipt validation run."""

    return validate_pool_artifact(
        path,
        index,
        expected_file_sha256=record["sha256"],
        expected_file_bytes=record["bytes"],
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_source_epoch=expected_source_epoch,
        expected_applicable_epoch_start=expected_applicable_epoch_start,
        expected_applicable_epoch_end=expected_applicable_epoch_end,
        expected_negative_count=negative_count,
        expected_top_pool_size=top_pool_size,
        expected_hard_count=hard_count,
        expected_score_scale=expected_score_scale,
    )


def _run_migration(args: argparse.Namespace, output_dir: Path, bindings=None) -> dict[str, Any]:
    selected, audit = bindings or _formal_bindings(args, None)
    score_input, score_input_record, score_settings = _load_score_pool_input(args.score_pool_input, args)
    _require_score_input_audit_binding(audit, score_input)
    del score_input
    tokenizer_config = _json(args.validation_tokenizer_config)
    exclusions = _exclusions(args.val_exclusions)
    index_path = Path(args.validation_index).expanduser().resolve()
    index = load_validation_index(
        index_path,
        args.validation_data_path,
        _counts(args),
        exclusions,
        tokenizer_config,
    )
    _require_audit_artifact(audit, args.candidate_input, sha256_file(args.candidate_input))
    _require_audit_artifact(audit, args.score_pool_input, score_input_record["sha256"])
    baseline_path = Path(args.fresh_snapshot).expanduser().resolve()
    selected_path = Path(args.selected_snapshot).expanduser().resolve()
    if baseline_path.name != "baseline_epoch000.pt":
        raise ValueError("Fresh migration snapshot must be the same-run baseline_epoch000.pt artifact")
    if selected_path.name != f"stage2_epoch{args.selected_epoch:03d}.pt":
        raise ValueError("Selected migration snapshot filename does not match the frozen selected epoch")
    if _run_root(baseline_path) != _run_root(selected_path):
        raise ValueError("Fresh baseline and selected snapshot must come from the same optimization run")
    baseline, baseline_record = _load_snapshot(args.fresh_snapshot)
    chosen, chosen_record = _load_snapshot(args.selected_snapshot)
    _require_audit_artifact(audit, baseline_record["path"], baseline_record["sha256"])
    _require_audit_artifact(audit, chosen_record["path"], chosen_record["sha256"])
    _require_audit_artifact(audit, index_path, sha256_file(index_path))
    _require_audit_artifact(audit, index_path.with_suffix(".json"), sha256_file(index_path.with_suffix(".json")))
    binding = {
        "validation_index": {
            "path": str(index_path), "sha256": sha256_file(index_path),
            "receipt_sha256": sha256_file(index_path.with_suffix(".json")),
        },
        "validation_source_manifest_sha256": hashlib.sha256(
            (Path(args.validation_data_path).expanduser().resolve() / "dataset_manifest.json").read_bytes()
        ).hexdigest(),
        "fresh_snapshot": baseline_record,
        "selected_snapshot": chosen_record,
        "selection": selected,
        "completed_audit": audit,
        "score_pool_input": score_input_record,
        "score_pool_settings": score_settings,
        "formal_source": (
            "verified_validation_artifacts_and_complete_score_pool_replay"
            if args.expected_device_prefix != "cpu" else None
        ),
        "execution_mode": "formal_cuda" if args.expected_device_prefix != "cpu" else "synthetic_cpu",
    }
    result = audit_rank_migration(
        index,
        baseline,
        chosen,
        expected_queries=args.expected_validation_queries,
        binding=binding,
    )
    return write_migration_diagnostic(result, output_dir)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("partition", "migration", "both"), default="both")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidate-input", required=False)
    parser.add_argument("--candidate-settings", required=False)
    parser.add_argument("--data-path", required=False)
    parser.add_argument("--score-pool-input", required=False)
    parser.add_argument("--pool-file", required=False)
    parser.add_argument("--forward-receipt", required=False)
    parser.add_argument("--expected-device-prefix", default="cuda:",
                        help="Formal default is cuda:; synthetic CPU tests may pass cpu explicitly")
    parser.add_argument("--audit-receipt", required=False)
    parser.add_argument("--audit-sha256", required=False)
    parser.add_argument("--selection", required=False)
    parser.add_argument("--selected-checkpoint", required=False)
    parser.add_argument("--selected-checkpoint-sha256", required=False)
    parser.add_argument("--selected-epoch", type=int, required=False)
    parser.add_argument("--fresh-snapshot", required=False)
    parser.add_argument("--selected-snapshot", required=False)
    parser.add_argument("--validation-index", required=False)
    parser.add_argument("--validation-data-path", required=False)
    parser.add_argument("--validation-tokenizer-config", required=False)
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional assertion; the formal seed is read from selection.json")
    parser.add_argument("--warmup-end", type=int, default=None,
                        help="Optional assertion; the formal boundary is read from score_pool_training_input.json")
    parser.add_argument("--negative-count", type=int, default=None,
                        help="Optional assertion; the formal budget is read from score_pool_training_input.json")
    parser.add_argument("--top-pool-size", type=int, default=None,
                        help="Optional assertion; the formal top pool is read from score_pool_training_input.json")
    parser.add_argument("--hard-count", type=int, default=None,
                        help="Optional assertion; the formal hard budget is read from score_pool_training_input.json")
    parser.add_argument("--expected-train-queries", type=int, default=DEFAULT_TRAIN_QUERIES)
    parser.add_argument("--expected-validation-queries", type=int, default=DEFAULT_VALIDATION_QUERIES)
    parser.add_argument("--expected-val-queries", type=int, default=19429)
    parser.add_argument("--expected-test-queries", type=int, default=17556)
    parser.add_argument("--val-exclusions", default=",".join(map(str, DEFAULT_VAL_EXCLUSIONS)))
    return parser


def _require_args(args: argparse.Namespace, names: Sequence[str]) -> None:
    missing = [name for name in names if not getattr(args, name)]
    if missing:
        raise ValueError("Missing required arguments for this mode: " + ", ".join("--" + name.replace("_", "-") for name in missing))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        common = ("audit_receipt", "selection", "selected_checkpoint", "selected_epoch")
        if args.mode in ("partition", "both"):
            _require_args(args, common + ("candidate_input", "candidate_settings", "data_path", "score_pool_input"))
        if args.mode in ("migration", "both"):
            _require_args(args, common + ("candidate_input", "fresh_snapshot", "selected_snapshot", "validation_index",
                                          "validation_data_path", "validation_tokenizer_config", "score_pool_input"))
        loaded = _load_train(args) if args.mode == "both" else None
        bindings = _formal_bindings(args, None) if args.mode == "both" else None
        root = Path(args.output_dir).expanduser().resolve()
        if args.mode == "partition":
            _run_partition(args, root)
        elif args.mode == "migration":
            _run_migration(args, root)
        else:
            root.mkdir(parents=True, exist_ok=False)
            _run_partition(args, root / "partition", loaded=loaded, bindings=bindings)
            _run_migration(args, root / "migration", bindings=bindings)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"score-pool diagnostic failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
