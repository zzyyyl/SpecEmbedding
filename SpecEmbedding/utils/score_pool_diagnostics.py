"""CPU-only diagnostics for the A22 model-score negative pool.

The functions in this module consume verified candidate and score artifacts.  They
never run a model, alter a sampler, or read test scores.  The train diagnostic
compares two deterministic samplers on the same persisted score pool; the
validation diagnostic independently reconstructs ranks with the project's
``torch.argsort(descending=True, stable=False)`` rule.

The formal entry point supplies the completed score-pool audit, selection file,
forward receipt, and source file fingerprints.  Synthetic callers may use the
array-level functions directly, but the output is labelled synthetic by the
caller and does not acquire formal provenance implicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from SpecEmbedding.utils.model_score_sampling import ModelScorePool
from SpecEmbedding.utils.retrieval_validation import PROTOCOL as VALIDATION_PROTOCOL
from SpecEmbedding.utils.score_pool_training import (
    read_score_pool,
    validate_score_pool_binding,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

DIAGNOSTIC_SCHEMA_VERSION = 1
DEFAULT_TRAIN_QUERIES = 194119
DEFAULT_VALIDATION_QUERIES = 19423
DEFAULT_WARMUP_END = 5
DEFAULT_NEGATIVE_COUNT = 16
DEFAULT_TOP_POOL_SIZE = 32
DEFAULT_HARD_COUNT = 8
DEFAULT_VAL_EXCLUSIONS = (7686, 7687, 7688, 8464, 8465, 8466)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    path = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _sha(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _SHA256.fullmatch(value) is not None,
             f"{name} must be a lowercase SHA-256 hexadecimal string")
    return value


def _read_json_stable(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read JSON and ensure its bytes did not change during parsing."""

    resolved = Path(path).expanduser().resolve()
    before = _file_record(resolved)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read diagnostic JSON: {resolved}") from error
    after = _file_record(resolved)
    _require(before == after, f"Diagnostic JSON changed while it was read: {resolved}")
    _require(isinstance(payload, dict), f"Diagnostic JSON must contain an object: {resolved}")
    return payload, after


def _finite_nonnegative_mapping(value: Any, name: str, *, integer: bool = False) -> None:
    _require(isinstance(value, Mapping) and value, f"{name} must be a non-empty mapping")
    for key, item in value.items():
        _require(isinstance(key, str), f"{name} has a non-string key")
        if integer:
            _require(isinstance(item, int) and not isinstance(item, bool) and item >= 0,
                     f"{name}[{key!r}] must be a non-negative integer")
        else:
            _require(isinstance(item, (int, float)) and not isinstance(item, bool)
                     and math.isfinite(float(item)) and float(item) >= 0,
                     f"{name}[{key!r}] must be a finite non-negative number")


def _validate_sha_map(value: Any, name: str) -> dict[str, str]:
    _require(isinstance(value, Mapping) and value, f"{name} must be a non-empty path-to-SHA mapping")
    result: dict[str, str] = {}
    for raw_path, digest in value.items():
        _require(isinstance(raw_path, str), f"{name} contains a non-string path")
        resolved = Path(raw_path).expanduser().resolve()
        _require(resolved.is_file(), f"{name} source is missing: {resolved}")
        _require(_sha(digest, f"{name}[{raw_path}]"), "unreachable")
        _require(_sha256_file(resolved) == digest, f"{name} source changed: {resolved}")
        result[str(resolved)] = digest
    return result


def validate_completed_audit(
    path: str | Path,
    *,
    expected_queries: int = DEFAULT_TRAIN_QUERIES,
    expected_sha256: str | None = None,
    expected_selected_epoch: int | None = None,
) -> dict[str, Any]:
    """Require the independent full score-pool replay audit to be complete.

    The audit is a prerequisite for formal reporting.  A status file from a
    partial run, a forward-only measurement, or a report with a changed file
    fingerprint is rejected before any diagnostic arrays are read.
    """

    payload, record = _read_json_stable(path)
    if expected_sha256 is not None:
        _require(record["sha256"] == _sha(expected_sha256, "expected audit SHA"),
                 "Completed score-pool audit SHA differs from the supplied binding")
    report = payload
    optimization_wrapper = payload.get("state") == "complete_validation_audit"
    if optimization_wrapper:
        _require(payload.get("test_evaluated_by_this_audit") is False,
                 "Formal score-pool diagnostic cannot consume an audit that evaluated test data")
        report = payload.get("score_pool_training")
        _require(isinstance(report, Mapping),
                 "Complete optimization audit lacks its score-pool replay report")
        artifact_sha = payload.get("artifact_sha256")
        _require(isinstance(artifact_sha, Mapping) and artifact_sha,
                 "Complete optimization audit lacks rehashed artifact bindings")
        for raw_path, digest in artifact_sha.items():
            artifact = Path(raw_path).expanduser().resolve()
            _require(artifact.is_file() and _sha256_file(artifact) == _sha(digest, f"artifact SHA {raw_path}"),
                     f"Completed optimization audit artifact changed or is missing: {artifact}")
        source_sha = payload.get("audit_source_sha256")
        if source_sha is not None:
            _validate_sha_map(source_sha, "audit_source_sha256")
    _require(isinstance(report, Mapping)
             and report.get("state") == "verified_full_score_pool_replay",
             "Formal score-pool diagnostic requires a completed full replay audit")
    _require(report.get("queries_per_epoch") == int(expected_queries),
             "Completed score-pool audit query count differs from the formal train split")
    _require(report.get("full_score_artifacts_replayed") is True
             and report.get("full_score_forward_replayed") is False
             and report.get("model_forward_replayed") is False,
             "Completed audit is not the no-forward score-artifact replay protocol")
    _require(report.get("historical_pools_preserved") is True,
             "Completed audit did not preserve each historical refresh pool")
    _require(isinstance(report.get("refresh_count"), int)
             and report["refresh_count"] >= 0,
             "Completed audit has no valid refresh count")
    _require(isinstance(report.get("input_provenance"), Mapping),
             "Completed audit lacks bound score-pool input provenance")
    if expected_selected_epoch is not None and optimization_wrapper:
        _require(payload.get("selected_epoch") == int(expected_selected_epoch),
                 "Completed optimization audit selected epoch differs from the frozen selection")
    candidate_report = report.get("candidate_training")
    audit_seed = None
    if isinstance(candidate_report, Mapping):
        provenance = candidate_report.get("input_provenance")
        if isinstance(provenance, Mapping) and isinstance(provenance.get("seed"), int):
            audit_seed = int(provenance["seed"])
    return {
        "path": record["path"],
        "bytes": record["bytes"],
        "sha256": record["sha256"],
        "state": payload["state"],
        "optimization_wrapper": optimization_wrapper,
        "report_state": report["state"],
        "queries_per_epoch": report["queries_per_epoch"],
        "epochs": report.get("epochs"),
        "refresh_count": report["refresh_count"],
        "selected_epoch": payload.get("selected_epoch"),
        "seed": audit_seed,
        "artifact_count": len(payload.get("artifact_sha256", {})) if optimization_wrapper else None,
        "artifact_sha256": dict(payload.get("artifact_sha256", {})) if optimization_wrapper else {},
        "input_provenance": dict(report["input_provenance"]),
    }


def validate_selection_binding(
    selection_path: str | Path,
    checkpoint_path: str | Path,
    *,
    selected_epoch: int,
    expected_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind a selected checkpoint to its immutable selection decision file."""

    selection, selection_record = _read_json_stable(selection_path)
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    checkpoint_record = _file_record(checkpoint)
    if expected_checkpoint_sha256 is not None:
        _require(checkpoint_record["sha256"] == _sha(expected_checkpoint_sha256, "checkpoint SHA"),
                 "Selected checkpoint file SHA differs from the supplied binding")
    _require(selection.get("checkpoint_sha256") == checkpoint_record["sha256"],
             "Selection checkpoint SHA differs from the current checkpoint file")
    declared_path = selection.get("checkpoint")
    _require(isinstance(declared_path, str)
             and Path(declared_path).expanduser().resolve() == checkpoint,
             "Selection checkpoint path differs from the selected checkpoint")
    stages = selection.get("stages")
    stage2 = stages.get("stage2") if isinstance(stages, Mapping) else None
    stage_epoch = stage2.get("best_epoch") if isinstance(stage2, Mapping) else None
    top_epoch = selection.get("selected_epoch")
    candidates = [value for value in (top_epoch, stage_epoch) if value is not None]
    _require(candidates and all(isinstance(value, int) and not isinstance(value, bool) for value in candidates),
             "Selection file lacks an integer selected epoch")
    _require(len(set(candidates)) == 1 and candidates[0] == int(selected_epoch),
             "Selected epoch differs from the frozen selection decision")
    _require(isinstance(selection.get("seed"), int) and not isinstance(selection["seed"], bool),
             "Selection file lacks the frozen training seed")
    return {
        "path": selection_record["path"],
        "bytes": selection_record["bytes"],
        "sha256": selection_record["sha256"],
        "checkpoint": checkpoint_record,
        "selected_epoch": int(selected_epoch),
        "seed": int(selection["seed"]),
        "checkpoint_binding_kind": "checkpoint_file_sha256",
    }


def validate_forward_receipt(
    receipt_path: str | Path,
    pool: ModelScorePool,
    pool_path: str | Path,
    *,
    expected_device_prefix: str | None = "cuda:",
    expected_query_count: int | None = None,
) -> dict[str, Any]:
    """Validate the strict source receipt emitted by a formal refresh callback."""

    payload, record = _read_json_stable(receipt_path)
    required = {
        "state", "source_epoch", "applicable_epoch_start", "applicable_epoch_end",
        "model_state_tensor_sha256", "metadata_sha256", "pool_version", "score_scale",
        "binding_kind", "negative_count", "top_pool_size", "hard_count",
        "source_files_sha256", "input_files_sha256", "config_path", "config_sha256",
        "timing", "peak_memory", "device", "pool_file",
    }
    missing = sorted(required - payload.keys())
    _require(not missing, "Formal forward receipt lacks fields: " + ", ".join(missing))
    _require(payload["state"] == "complete", "Formal forward receipt is not complete")
    _require(payload["binding_kind"] == "canonical_model_state_tensor_sha256",
             "Formal forward receipt has an invalid model-state binding kind")
    _validate_sha_map(payload["source_files_sha256"], "source_files_sha256")
    _validate_sha_map(payload["input_files_sha256"], "input_files_sha256")
    config_path = Path(payload["config_path"]).expanduser().resolve() if isinstance(payload["config_path"], str) else None
    _require(config_path is not None and config_path.is_absolute() and config_path.is_file(),
             "Formal forward receipt config_path must be an existing absolute path")
    _require(_sha256_file(config_path) == _sha(payload["config_sha256"], "config_sha256"),
             "Formal forward receipt config source changed")
    expected = {
        "source_epoch": pool.source_epoch,
        "applicable_epoch_start": pool.applicable_epoch_start,
        "applicable_epoch_end": pool.applicable_epoch_end,
        "model_state_tensor_sha256": pool.checkpoint_sha256,
        "metadata_sha256": pool.metadata_sha256,
        "pool_version": pool.pool_version,
        "negative_count": pool.negative_count,
        "top_pool_size": pool.top_pool_size,
        "hard_count": pool.hard_count,
    }
    for name, value in expected.items():
        _require(payload[name] == value, f"Formal forward receipt {name} differs from the pool")
    try:
        receipt_scale = float(payload["score_scale"])
    except (TypeError, ValueError):
        raise ValueError("Formal forward receipt score_scale is invalid") from None
    _require(np.isfinite(receipt_scale) and receipt_scale == float(pool.score_scale),
             "Formal forward receipt score_scale differs from the pool")
    device = payload["device"]
    if expected_device_prefix == "cpu":
        _require(device == "cpu", "Synthetic forward receipt device is not explicitly cpu")
    elif expected_device_prefix is None:
        _require(device == "cpu" or (
            isinstance(device, str) and device.startswith("cuda:") and device[5:].isdigit()
        ), "Forward receipt device is neither explicit cpu nor cuda:N")
    elif isinstance(expected_device_prefix, str) and re.fullmatch(r"cuda:\d+", expected_device_prefix):
        _require(device == expected_device_prefix,
                 "Formal forward receipt device differs from the selected cuda:N device")
    else:
        _require(isinstance(device, str) and device.startswith(expected_device_prefix)
                 and device[len(expected_device_prefix):].isdigit(),
                 "Formal forward receipt device is not an explicit cuda:N device")
    _finite_nonnegative_mapping(payload["timing"], "timing")
    _finite_nonnegative_mapping(payload["peak_memory"], "peak_memory", integer=True)
    pool_record = payload["pool_file"]
    _require(isinstance(pool_record, Mapping), "Formal forward receipt pool_file is not a mapping")
    pool_resolved = Path(pool_path).expanduser().resolve()
    _require(pool_record.get("path") and Path(pool_record["path"]).expanduser().resolve() == pool_resolved,
             "Forward receipt pool_file path differs from the selected pool")
    _require(isinstance(pool_record.get("bytes"), int) and pool_record["bytes"] >= 1,
             "Forward receipt pool_file bytes are invalid")
    _require(_sha(pool_record.get("sha256"), "pool_file.sha256"), "unreachable")
    actual_pool = _file_record(pool_resolved)
    _require(actual_pool["bytes"] == pool_record["bytes"] and actual_pool["sha256"] == pool_record["sha256"],
             "Forward receipt pool_file changed")
    if expected_query_count is not None:
        counts = payload.get("counts")
        _require(isinstance(counts, Mapping) and counts.get("queries") == int(expected_query_count),
                 "Forward receipt query count differs from the diagnostic split")
    return {
        "path": record["path"],
        "bytes": record["bytes"],
        "sha256": record["sha256"],
        "state": payload["state"],
        "device": payload["device"],
        "pool_file": actual_pool,
        "source_files_sha256": dict(payload["source_files_sha256"]),
        "input_files_sha256": dict(payload["input_files_sha256"]),
        "config_path": str(config_path),
        "config_sha256": payload["config_sha256"],
    }


def validate_pool_artifact(
    pool_path: str | Path,
    index: TrainingCandidateIndex,
    *,
    expected_file_sha256: str,
    expected_file_bytes: int,
    expected_checkpoint_sha256: str | None = None,
    expected_source_epoch: int | None = None,
    expected_applicable_epoch_start: int | None = None,
    expected_applicable_epoch_end: int | None = None,
    expected_negative_count: int | None = None,
    expected_top_pool_size: int | None = None,
    expected_hard_count: int | None = None,
    expected_score_scale: float | None = None,
) -> ModelScorePool:
    """Read one pool only after its external write receipt and input binding match."""

    pool = read_score_pool(
        pool_path,
        expected_file_sha256=_sha(expected_file_sha256, "pool file SHA"),
        expected_file_bytes=expected_file_bytes,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_source_epoch=expected_source_epoch,
        expected_applicable_epoch_start=expected_applicable_epoch_start,
        expected_applicable_epoch_end=expected_applicable_epoch_end,
    )
    validate_score_pool_binding(
        pool, index,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_negative_count=expected_negative_count,
        expected_top_pool_size=expected_top_pool_size,
        expected_hard_count=expected_hard_count,
        expected_score_scale=expected_score_scale,
    )
    return pool


def _target_identity(index: TrainingCandidateIndex, query: int) -> str:
    metadata = index.metadata
    row = int(metadata["query_target_rows"][query])
    return str(metadata["target_identity_2d"][row])


def _row_weights(row: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray([group.aggregate_log_mean_exp for group in row.groups], dtype=np.float64)
    _require(values.size == len(row.groups), "Score-pool row identity aggregates are incomplete")
    _require(np.isfinite(values).all(), "Score-pool row contains a non-finite identity aggregate")
    if values.size == 0:
        return values, values, np.zeros(0, dtype=np.float64)
    shifted = values - float(values.max())
    weights = np.exp(shifted)
    total = float(weights.sum())
    _require(np.isfinite(total) and total > 0, "Score-pool row identity weights are invalid")
    return values, weights / total, weights


def _partition_expectations(
    *,
    identity_count: int,
    top_pool_size: int,
    hard_count: int,
    negative_count: int,
    normalized_weights: np.ndarray,
) -> dict[str, float | int | bool]:
    """Return constructive expectations for the exact hard-then-fill sampler."""

    n = int(identity_count)
    budget = min(int(negative_count), n)
    top = min(int(top_pool_size), n)
    hard = min(int(hard_count), budget, top)
    if n == 0 or budget == 0:
        return {
            "defined": False,
            "identity_count": n,
            "sample_count": budget,
            "top_count": top,
            "hard_count": hard,
            "top_fraction": math.nan,
            "partition_mass": math.nan,
        }
    top_mass = float(np.asarray(normalized_weights[:top], dtype=np.float64).sum())
    top_expected_count_uniform = budget * top / n
    uniform_mass = budget / n
    remaining = n - hard
    fill = budget - hard
    if fill == 0:
        mixed_count = float(hard)
        mixed_mass = float((hard / top) * top_mass) if hard else 0.0
    else:
        mixed_count = hard + fill * ((top - hard) / remaining)
        hard_mass = (hard / top) * top_mass if hard else 0.0
        remaining_mass = 1.0 - hard_mass
        mixed_mass = hard_mass + (fill / remaining) * remaining_mass
    return {
        "defined": True,
        "identity_count": n,
        "sample_count": budget,
        "top_count": top,
        "hard_count": hard,
        "top_fraction": float(mixed_count / budget),
        "partition_mass": float(mixed_mass),
        "uniform_top_fraction": float(top_expected_count_uniform / budget),
        "uniform_partition_mass": float(uniform_mass),
        "mixed_top_count": float(mixed_count),
        "uniform_top_count": float(top_expected_count_uniform),
    }


def _safe_mean(values: np.ndarray) -> float | None:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return None if finite.size == 0 else float(finite.mean())


def _query_stats(values: np.ndarray, target_ids: np.ndarray, defined: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    defined = np.asarray(defined, dtype=np.bool_)
    query_mean = _safe_mean(values[defined])
    groups: dict[str, list[float]] = {}
    for identity, value, valid in zip(target_ids.tolist(), values.tolist(), defined.tolist(), strict=True):
        if valid and str(identity):
            groups.setdefault(str(identity), []).append(float(value))
    per_target = np.asarray([np.mean(items) for items in groups.values()], dtype=np.float64)
    return {
        "query_equal_mean": query_mean,
        "identity_balanced_mean": _safe_mean(per_target),
        "target_identities_with_defined_queries": int(len(groups)),
        "defined_queries": int(defined.sum()),
        "no_negative_queries": int((~defined).sum()),
    }


def diagnose_score_pool(
    index: TrainingCandidateIndex,
    pool: ModelScorePool | None,
    *,
    selected_epoch: int,
    seed: int = 42,
    warmup_end: int = DEFAULT_WARMUP_END,
    refresh_period: int | None = None,
    expected_train_queries: int | None = None,
    expected_negative_count: int | None = None,
    expected_top_pool_size: int | None = None,
    expected_hard_count: int | None = None,
    binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare model-score 8+8 sampling with same-seed uniform sampling.

    ``pool`` must be the pool whose validity interval contains
    ``selected_epoch``.  During warmup, a supplied later pool is rejected rather
    than silently borrowed.  The result includes a dense NumPy payload under
    ``per_query`` and a JSON-safe summary under ``summary``.
    """

    _require(isinstance(index, TrainingCandidateIndex), "Score-pool diagnosis requires a verified candidate index")
    query_count = len(index)
    if expected_train_queries is not None:
        _require(query_count == int(expected_train_queries),
                 "Candidate index does not cover the expected complete train split")
    selected_epoch = int(selected_epoch)
    warmup_end = int(warmup_end)
    _require(selected_epoch >= 1 and warmup_end >= 0, "selected_epoch/warmup_end are invalid")
    if refresh_period is not None:
        _require(isinstance(refresh_period, (int, np.integer)) and int(refresh_period) > 0,
                 "refresh_period must be a positive integer")
        refresh_period = int(refresh_period)
    _require(isinstance(seed, (int, np.integer)) and int(seed) >= 0, "seed must be a non-negative integer")
    if selected_epoch <= warmup_end:
        _require(pool is None, "A later score pool cannot be borrowed for a selected warmup checkpoint")
        return {
            "summary": {
                "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
                "state": "not_applicable_selected_epoch_warmup",
                "formal_report_eligible": False,
                "selected_epoch": selected_epoch,
                "warmup_end": warmup_end,
                "queries": query_count,
                "seed": int(seed),
                "mechanism": "N/A: selected checkpoint was trained during uniform warmup; no pool borrowed",
                "binding": dict(binding or {}),
            },
            "per_query": None,
        }
    _require(pool is not None, "A post-warmup selected checkpoint requires its uniquely applicable score pool")
    _require(pool.applicable_epoch_start <= selected_epoch <= pool.applicable_epoch_end,
             "Selected epoch is outside the supplied score-pool validity interval")
    if refresh_period is not None:
        expected_source = warmup_end + ((selected_epoch - warmup_end - 1) // refresh_period) * refresh_period
        _require(
            (pool.source_epoch, pool.applicable_epoch_start, pool.applicable_epoch_end)
            == (expected_source, expected_source + 1, expected_source + refresh_period),
            "Selected epoch is bound to the wrong score-pool refresh interval",
        )
    validate_score_pool_binding(
        pool,
        index,
        expected_negative_count=expected_negative_count,
        expected_top_pool_size=expected_top_pool_size,
        expected_hard_count=expected_hard_count,
    )
    negative_count = pool.negative_count
    top_pool_size = pool.top_pool_size
    hard_count = pool.hard_count
    raw_queries = np.asarray(index.metadata["raw_query_indices"], dtype=np.int64)
    target_rows = np.asarray(index.metadata["query_target_rows"], dtype=np.int64)
    target_ids = np.asarray([_target_identity(index, query) for query in range(query_count)], dtype="<U14")
    candidate_counts = np.asarray(pool.candidate_counts, dtype=np.int16)
    predicted_counts = np.asarray(pool.predicted_counts, dtype=np.int16)
    negative_identity_counts = np.zeros(query_count, dtype=np.int16)
    uniform_top_count = np.zeros(query_count, dtype=np.int16)
    mixed_top_count = np.zeros(query_count, dtype=np.int16)
    uniform_top_fraction = np.full(query_count, np.nan, dtype=np.float64)
    mixed_top_fraction = np.full(query_count, np.nan, dtype=np.float64)
    uniform_partition_mass = np.full(query_count, np.nan, dtype=np.float64)
    mixed_partition_mass = np.full(query_count, np.nan, dtype=np.float64)
    uniform_expected_top_fraction = np.full(query_count, np.nan, dtype=np.float64)
    mixed_expected_top_fraction = np.full(query_count, np.nan, dtype=np.float64)
    uniform_expected_partition_mass = np.full(query_count, np.nan, dtype=np.float64)
    mixed_expected_partition_mass = np.full(query_count, np.nan, dtype=np.float64)
    defined = np.zeros(query_count, dtype=np.bool_)

    for query in range(query_count):
        row = pool.row(query)
        _require(row.raw_query_index == int(raw_queries[query]) == query,
                 "Score-pool raw query order differs from the candidate index")
        _require(row.target_row == int(target_rows[query]), "Score-pool query target binding differs")
        _require(row.predicted_count == row.candidate_count,
                 "Score-pool diagnosis requires every natural candidate to have a finite score")
        negative_identity_counts[query] = row.negative_identity_count
        _, group_weights, _ = _row_weights(row)
        ranked_indices = np.asarray(row.ranked_group_indices, dtype=np.int64)
        _require(ranked_indices.shape == (row.negative_identity_count,),
                 "Score-pool ranked identity layout is incomplete")
        normalized_weights = group_weights[ranked_indices]
        expectation = _partition_expectations(
            identity_count=row.negative_identity_count,
            top_pool_size=top_pool_size,
            hard_count=hard_count,
            negative_count=negative_count,
            normalized_weights=normalized_weights,
        )
        uniform = index.sample(query, negative_count=negative_count, seed=int(seed), epoch=selected_epoch)
        model_score = pool.sample(
            query,
            negative_count=negative_count,
            seed=int(seed),
            epoch=selected_epoch,
            pool_version=pool.pool_version,
        )
        ranked_identities = set(row.ranked_identities[:min(top_pool_size, row.negative_identity_count)])
        uniform_ids = tuple(uniform.identity_2d)
        mixed_ids = tuple(model_score.identity_2d)
        _require(len(uniform_ids) == len(set(uniform_ids)) and len(mixed_ids) == len(set(mixed_ids)),
                 "Sampler returned duplicate negative identities")
        if row.negative_identity_count == 0:
            _require(not uniform_ids and not mixed_ids, "Empty negative pool returned a sampled identity")
            continue
        defined[query] = True
        uniform_selected = [row.ranked_identities.index(identity) for identity in uniform_ids]
        mixed_selected = [row.ranked_identities.index(identity) for identity in mixed_ids]
        uniform_top_count[query] = int(sum(identity in ranked_identities for identity in uniform_ids))
        mixed_top_count[query] = int(sum(identity in ranked_identities for identity in mixed_ids))
        uniform_top_fraction[query] = uniform_top_count[query] / len(uniform_ids) if uniform_ids else np.nan
        mixed_top_fraction[query] = mixed_top_count[query] / len(mixed_ids) if mixed_ids else np.nan
        weights_by_identity = {
            identity: float(weight) for identity, weight in zip(row.ranked_identities, normalized_weights, strict=True)
        }
        uniform_partition_mass[query] = sum(weights_by_identity[identity] for identity in uniform_ids)
        mixed_partition_mass[query] = sum(weights_by_identity[identity] for identity in mixed_ids)
        uniform_expected_top_fraction[query] = expectation["uniform_top_fraction"]
        mixed_expected_top_fraction[query] = expectation["top_fraction"]
        uniform_expected_partition_mass[query] = expectation["uniform_partition_mass"]
        mixed_expected_partition_mass[query] = expectation["partition_mass"]
        # These two lists are intentionally materialized only as validation of
        # the sampler's distinct identity output; the indices are not persisted.
        _require(all(0 <= value < row.negative_identity_count for value in uniform_selected + mixed_selected),
                 "Sampler returned an identity outside the ranked pool")

    arrays = {
        "raw_query_indices": raw_queries.astype(np.int64, copy=False),
        "query_target_rows": target_rows.astype(np.int64, copy=False),
        "target_identity_2d": target_ids,
        "candidate_counts": candidate_counts,
        "predicted_counts": predicted_counts,
        "negative_identity_counts": negative_identity_counts,
        "uniform_actual_top_count": uniform_top_count,
        "score_actual_top_count": mixed_top_count,
        "uniform_realized_top_fraction": uniform_top_fraction,
        "score_realized_top_fraction": mixed_top_fraction,
        "uniform_realized_partition_mass": uniform_partition_mass,
        "score_realized_partition_mass": mixed_partition_mass,
        "uniform_expected_top_fraction": uniform_expected_top_fraction,
        "score_expected_top_fraction": mixed_expected_top_fraction,
        "uniform_expected_partition_mass": uniform_expected_partition_mass,
        "score_expected_partition_mass": mixed_expected_partition_mass,
        "defined_mask": defined,
        "no_negative_mask": ~defined,
    }
    top_query = _query_stats(mixed_top_fraction, target_ids, defined)
    mass_query = _query_stats(mixed_partition_mass, target_ids, defined)
    top_uniform = _query_stats(uniform_top_fraction, target_ids, defined)
    mass_uniform = _query_stats(uniform_partition_mass, target_ids, defined)
    top_uniform_expected = _query_stats(uniform_expected_top_fraction, target_ids, defined)
    mass_uniform_expected = _query_stats(uniform_expected_partition_mass, target_ids, defined)
    top_expected = _query_stats(mixed_expected_top_fraction, target_ids, defined)
    mass_expected = _query_stats(mixed_expected_partition_mass, target_ids, defined)
    formal_eligible = bool(binding and binding.get("formal_source"))
    summary = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "state": "complete_score_pool_mechanism_diagnostic",
        "formal_report_eligible": formal_eligible,
        "queries": query_count,
        "selected_epoch": selected_epoch,
        "warmup_end": warmup_end,
        "refresh_period": refresh_period,
        "seed": int(seed),
        "pool_version": pool.pool_version,
        "source_epoch": pool.source_epoch,
        "applicable_epoch_start": pool.applicable_epoch_start,
        "applicable_epoch_end": pool.applicable_epoch_end,
        "checkpoint_sha256": pool.checkpoint_sha256,
        "metadata_sha256": pool.metadata_sha256,
        "score_scale": float(pool.score_scale),
        "negative_count": negative_count,
        "top_pool_size": top_pool_size,
        "hard_count": hard_count,
        "policy": (
            f"Same SeedSequence(seed={int(seed)}, epoch={selected_epoch}, raw_query_index); "
            f"model-score hard {hard_count} from top {top_pool_size} plus uniform fill to "
            f"{negative_count}; uniform source-order sampler uses the same budget; "
            "all positive 2D identities are excluded and no-negative queries remain in the denominator"
        ),
        "expected_values_note": "Analytic expectations are constructive sampler quantities, not learning evidence",
        "query_equal": {
            "model_score_top_partition": top_query,
            "uniform_top_partition": top_uniform,
            "model_score_partition_mass": mass_query,
            "uniform_partition_mass": mass_uniform,
            "uniform_expected_top_partition": top_uniform_expected,
            "uniform_expected_partition_mass": mass_uniform_expected,
            "model_score_expected_top_partition": top_expected,
            "model_score_expected_partition_mass": mass_expected,
        },
        "target_identity_balanced": {
            "model_score_top_partition": {
                "mean": top_query["identity_balanced_mean"],
                "defined_queries": top_query["defined_queries"],
                "target_identities": top_query["target_identities_with_defined_queries"],
            },
            "uniform_top_partition": {
                "mean": top_uniform["identity_balanced_mean"],
                "defined_queries": top_uniform["defined_queries"],
                "target_identities": top_uniform["target_identities_with_defined_queries"],
            },
            "model_score_partition_mass": {
                "mean": mass_query["identity_balanced_mean"],
                "defined_queries": mass_query["defined_queries"],
                "target_identities": mass_query["target_identities_with_defined_queries"],
            },
            "uniform_partition_mass": {
                "mean": mass_uniform["identity_balanced_mean"],
                "defined_queries": mass_uniform["defined_queries"],
                "target_identities": mass_uniform["target_identities_with_defined_queries"],
            },
            "uniform_expected_top_partition": {
                "mean": top_uniform_expected["identity_balanced_mean"],
                "defined_queries": top_uniform_expected["defined_queries"],
                "target_identities": top_uniform_expected["target_identities_with_defined_queries"],
            },
            "uniform_expected_partition_mass": {
                "mean": mass_uniform_expected["identity_balanced_mean"],
                "defined_queries": mass_uniform_expected["defined_queries"],
                "target_identities": mass_uniform_expected["target_identities_with_defined_queries"],
            },
        },
        "no_negative_queries": int((~defined).sum()),
        "defined_queries": int(defined.sum()),
        "binding": dict(binding or {}),
    }
    return {"summary": summary, "per_query": arrays}


def _to_numpy(value: Any, *, dtype: np.dtype[Any] | None = None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu").numpy()
    array = np.asarray(value)
    return np.asarray(array, dtype=dtype) if dtype is not None else array


def _integer_array(value: Any, *, name: str, ndim: int | None = None) -> np.ndarray:
    """Validate integer provenance before converting to the common int64 view."""

    array = _to_numpy(value)
    _require(array.dtype.kind in "iu" and array.dtype.kind != "b",
             f"{name} must be an integer array; refusing lossy numeric coercion")
    if ndim is not None:
        _require(array.ndim == ndim, f"{name} must have {ndim} dimensions")
    return np.asarray(array, dtype=np.int64)


def _snapshot_arrays(snapshot: Mapping[str, Any], *, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, Any]:
    _require(isinstance(snapshot, Mapping), f"{name} snapshot must be a mapping")
    _require("scores" in snapshot and "raw_query_indices" in snapshot,
             f"{name} snapshot lacks scores/raw_query_indices")
    scores = _to_numpy(snapshot["scores"])
    raw = _integer_array(snapshot["raw_query_indices"], name=f"{name} raw_query_indices", ndim=1)
    _require(scores.ndim == 2 and scores.dtype == np.dtype(np.float32),
             f"{name} snapshot scores must be a two-dimensional float32 array")
    _require(raw.ndim == 1 and len(raw) == len(scores), f"{name} snapshot query binding is invalid")
    stored = None
    if "ranks" in snapshot:
        stored = _integer_array(snapshot["ranks"], name=f"{name} ranks", ndim=1)
        _require(stored.shape == (len(scores),), f"{name} snapshot ranks have the wrong shape")
    return scores, raw, stored, snapshot.get("protocol")


def _replay_ranks(scores: np.ndarray, candidate_indices: np.ndarray, positive_mask: np.ndarray) -> np.ndarray:
    _require(scores.shape == candidate_indices.shape == positive_mask.shape,
             "Validation scores, candidate indices and positive mask have different shapes")
    _require(candidate_indices.ndim == 2 and candidate_indices.dtype.kind in "iu"
             and positive_mask.dtype == np.bool_, "Validation candidate/positive arrays have invalid dtypes")
    _require(not np.logical_and(positive_mask, candidate_indices < 0).any(),
             "Validation positive mask marks padding")
    ranks = np.zeros(len(scores), dtype=np.int64)
    score_tensor = torch.from_numpy(np.ascontiguousarray(scores))
    labels_tensor = torch.from_numpy(np.ascontiguousarray(positive_mask))
    valid_tensor = torch.from_numpy(np.ascontiguousarray(candidate_indices >= 0))
    for row in range(len(scores)):
        valid = valid_tensor[row]
        values = score_tensor[row, valid]
        labels = labels_tensor[row, valid]
        _require(bool(torch.isfinite(values).all()), f"Validation row {row} has a non-finite valid score")
        if bool(labels.any()):
            order = torch.argsort(values, descending=True, stable=False)
            positions = torch.nonzero(labels[order]).flatten()
            ranks[row] = int(positions[0].item()) + 1
    return ranks


def _rank_bucket(ranks: np.ndarray) -> np.ndarray:
    result = np.zeros(len(ranks), dtype=np.int8)
    result[ranks == 1] = 1
    result[(ranks >= 2) & (ranks <= 20)] = 2
    result[ranks > 20] = 3
    return result


def _rank_population_stats(
    ranks: np.ndarray,
    target_ids: np.ndarray,
    *,
    gained: np.ndarray,
    lost: np.ndarray,
) -> dict[str, Any]:
    """Summarize rank outcomes query-equally and with equal target identities."""

    ranks = np.asarray(ranks, dtype=np.int64)
    target_ids = np.asarray(target_ids)
    indicators = {
        "invalid": ranks == 0,
        "rank1": ranks == 1,
        "rank2_20": (ranks >= 2) & (ranks <= 20),
        "rank_gt20": ranks > 20,
        "top1_gained": np.asarray(gained, dtype=np.bool_),
        "top1_lost": np.asarray(lost, dtype=np.bool_),
    }
    query_equal = {name: float(values.mean()) for name, values in indicators.items()}
    by_target: dict[str, list[int]] = {}
    for position, identity in enumerate(target_ids.tolist()):
        by_target.setdefault(str(identity), []).append(position)
    identity_balanced = {}
    for name, values in indicators.items():
        per_target = [float(values[positions].mean()) for positions in by_target.values()]
        identity_balanced[name] = float(np.mean(per_target)) if per_target else None
    return {
        "query_equal": query_equal,
        "target_identity_balanced": identity_balanced,
        "target_identities": len(by_target),
    }


def audit_rank_migration(
    validation_index: Mapping[str, Any],
    fresh_snapshot: Mapping[str, Any],
    selected_snapshot: Mapping[str, Any],
    *,
    expected_queries: int | None = DEFAULT_VALIDATION_QUERIES,
    expected_protocol: str = VALIDATION_PROTOCOL,
    binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay baseline/selected validation ranks and return every query result."""

    _require(isinstance(validation_index, Mapping), "Validation index must be a mapping")
    required = {"candidate_indices", "positive_mask", "raw_query_indices"}
    _require(required <= set(validation_index), "Validation index lacks candidate/positive/query arrays")
    candidate_indices = _integer_array(validation_index["candidate_indices"], name="candidate_indices", ndim=2)
    positive_mask = _to_numpy(validation_index["positive_mask"])
    raw_index = _integer_array(validation_index["raw_query_indices"], name="validation raw_query_indices", ndim=1)
    _require(candidate_indices.ndim == 2 and positive_mask.shape == candidate_indices.shape,
             "Validation index candidate/positive arrays have incompatible shapes")
    _require(raw_index.shape == (len(candidate_indices),), "Validation index query order is invalid")
    if expected_queries is not None:
        _require(len(candidate_indices) == int(expected_queries),
                 "Validation index does not cover the expected complete validation split")
    _require(np.unique(raw_index).size == len(raw_index), "Validation raw query indices contain duplicates")
    target_rows_value = validation_index.get("query_target_rows")
    target_inventory = validation_index.get("target_identity_2d")
    if target_rows_value is not None and isinstance(target_inventory, (list, tuple)):
        target_rows = _integer_array(target_rows_value, name="validation query_target_rows", ndim=1)
        _require(target_rows.shape == raw_index.shape
                 and target_rows.min(initial=0) >= 0
                 and target_rows.max(initial=-1) < len(target_inventory),
                 "Validation target identity binding is incomplete")
        target_ids = np.asarray([str(target_inventory[int(row)]) for row in target_rows], dtype="<U14")
        target_identity_source = "bound_query_target_rows"
        target_rows_available = True
    else:
        # The official validation index stores molecule identities and positive
        # masks, but not a separate target-row table.  Recover the target 2D
        # identity from the first audited natural positive in each row.
        molecule_inventory = validation_index.get("mol_identity_2d")
        _require(isinstance(molecule_inventory, (list, tuple)),
                 "Validation target identity binding is incomplete")
        target_ids_list: list[str] = []
        for row in range(len(raw_index)):
            valid_positive = np.flatnonzero(positive_mask[row] & (candidate_indices[row] >= 0))
            if len(valid_positive) == 0:
                # Preserve an uncovered row in the replay denominator.  It
                # cannot contribute to identity-balanced sensitivity and must
                # make a formal report ineligible, but rejecting it here would
                # hide the invalid-rank population being audited.
                target_ids_list.append("")
                continue
            molecule = int(candidate_indices[row, int(valid_positive[0])])
            if not 0 <= molecule < len(molecule_inventory):
                target_ids_list.append("")
                continue
            target_ids_list.append(str(molecule_inventory[molecule]))
        # The official validation index has no target-row table.  Keep the
        # identity derived from its audited positive molecule, while marking
        # the unavailable row mapping explicitly instead of fabricating row
        # numbers that could be mistaken for target inventory indices.
        target_rows = np.full(len(raw_index), -1, dtype=np.int64)
        target_ids = np.asarray(target_ids_list, dtype="<U14")
        target_identity_source = "derived_from_first_positive_identity"
        target_rows_available = False
    _require(isinstance(expected_protocol, str), "Expected validation protocol is invalid")
    index_protocol = validation_index.get("protocol")
    if index_protocol is not None:
        _require(index_protocol == expected_protocol, "Validation index protocol differs from the fixed ranking protocol")
    baseline_scores, baseline_raw, baseline_saved, baseline_protocol = _snapshot_arrays(
        fresh_snapshot, name="fresh baseline"
    )
    selected_scores, selected_raw, selected_saved, selected_protocol = _snapshot_arrays(
        selected_snapshot, name="selected"
    )
    _require(np.array_equal(baseline_raw, raw_index) and np.array_equal(selected_raw, raw_index),
             "Validation snapshot query order/coverage differs from the fixed index")
    _require(baseline_scores.shape == selected_scores.shape == candidate_indices.shape,
             "Validation snapshot score shape differs from the fixed candidate index")
    for name, protocol in (("fresh baseline", baseline_protocol), ("selected", selected_protocol)):
        if protocol is not None:
            _require(protocol == expected_protocol, f"{name} snapshot protocol differs from the fixed ranking protocol")
    baseline_ranks = _replay_ranks(baseline_scores, candidate_indices, positive_mask)
    selected_ranks = _replay_ranks(selected_scores, candidate_indices, positive_mask)
    if baseline_saved is not None:
        _require(np.array_equal(baseline_saved, baseline_ranks),
                 "Fresh baseline stored ranks disagree with stable=False CPU replay")
    if selected_saved is not None:
        _require(np.array_equal(selected_saved, selected_ranks),
                 "Selected stored ranks disagree with stable=False CPU replay")
    baseline_bucket = _rank_bucket(baseline_ranks)
    selected_bucket = _rank_bucket(selected_ranks)
    invalid_rank_queries = int(((baseline_ranks == 0) | (selected_ranks == 0)).sum())
    missing_target_identity_queries = int((target_ids == "").sum())
    transition = np.zeros((4, 4), dtype=np.int64)
    np.add.at(transition, (baseline_bucket, selected_bucket), 1)
    baseline_top1 = baseline_ranks == 1
    selected_top1 = selected_ranks == 1
    baseline_top20 = (baseline_ranks > 0) & (baseline_ranks <= 20)
    selected_top20 = (selected_ranks > 0) & (selected_ranks <= 20)
    arrays = {
        "raw_query_indices": raw_index,
        "query_target_rows": target_rows,
        "target_identity_2d": target_ids,
        "baseline_rank": baseline_ranks,
        "selected_rank": selected_ranks,
        "baseline_bucket": baseline_bucket,
        "selected_bucket": selected_bucket,
        "top1_gained": selected_top1 & ~baseline_top1,
        "top1_lost": baseline_top1 & ~selected_top1,
        "top20_gained": selected_top20 & ~baseline_top20,
        "top20_lost": baseline_top20 & ~selected_top20,
    }
    formal_eligible = bool(binding and binding.get("formal_source")) and invalid_rank_queries == 0 \
        and missing_target_identity_queries == 0
    rank_population = _rank_population_stats(
        selected_ranks,
        target_ids,
        gained=selected_top1 & ~baseline_top1,
        lost=baseline_top1 & ~selected_top1,
    )
    summary = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "state": ("complete_rank_migration_replay"
                  if invalid_rank_queries == 0 and missing_target_identity_queries == 0
                  else "rank_migration_replayed_with_invalid_rows"),
        "formal_report_eligible": formal_eligible,
        "queries": len(raw_index),
        "protocol": expected_protocol,
        "target_identity_source": target_identity_source,
        "query_target_rows_available": target_rows_available,
        "target_identity_missing_queries": missing_target_identity_queries,
        "rank_buckets": {"invalid": 0, "rank1": 1, "rank2_20": 2, "rank_gt20": 3},
        "baseline_counts": {
            "invalid": int((baseline_bucket == 0).sum()),
            "rank1": int((baseline_bucket == 1).sum()),
            "rank2_20": int((baseline_bucket == 2).sum()),
            "rank_gt20": int((baseline_bucket == 3).sum()),
        },
        "selected_counts": {
            "invalid": int((selected_bucket == 0).sum()),
            "rank1": int((selected_bucket == 1).sum()),
            "rank2_20": int((selected_bucket == 2).sum()),
            "rank_gt20": int((selected_bucket == 3).sum()),
        },
        "transition_matrix_rows_baseline_cols_selected": transition.tolist(),
        "top1_gained": int((selected_top1 & ~baseline_top1).sum()),
        "top1_lost": int((baseline_top1 & ~selected_top1).sum()),
        "top20_gained": int((selected_top20 & ~baseline_top20).sum()),
        "top20_lost": int((baseline_top20 & ~selected_top20).sum()),
        "invalid_rank_queries": invalid_rank_queries,
        "rank_population": rank_population,
        "conservation": int(transition.sum()) == len(raw_index),
        "binding": dict(binding or {}),
    }
    _require(summary["conservation"], "Rank migration bucket counts do not conserve all validation queries")
    return {"summary": summary, "per_query": arrays}


def _exclusive_output_dir(path: str | Path) -> Path:
    output = Path(path).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return _file_record(path)


def write_partition_diagnostic(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Write a new partition diagnostic directory without overwriting output."""

    output = _exclusive_output_dir(output_dir)
    summary = dict(result["summary"] if "summary" in result else result)
    per_query = result.get("per_query")
    if per_query is not None:
        npz_path = output / "partition_per_query.npz"
        np.savez_compressed(npz_path, **dict(per_query))
        npz_record = _file_record(npz_path)
        summary["per_query_file"] = npz_record
    summary_record = _write_json_exclusive(output / "summary.json", summary)
    summary["summary_file"] = summary_record
    return summary


def write_migration_diagnostic(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Write a new rank-migration directory without overwriting output."""

    output = _exclusive_output_dir(output_dir)
    summary = dict(result["summary"] if "summary" in result else result)
    npz_path = output / "rank_migration_per_query.npz"
    np.savez_compressed(npz_path, **dict(result["per_query"]))
    summary["per_query_file"] = _file_record(npz_path)
    summary_record = _write_json_exclusive(output / "summary.json", summary)
    summary["summary_file"] = summary_record
    return summary


__all__ = [
    "DEFAULT_HARD_COUNT",
    "DEFAULT_NEGATIVE_COUNT",
    "DEFAULT_TOP_POOL_SIZE",
    "DEFAULT_TRAIN_QUERIES",
    "DEFAULT_VALIDATION_QUERIES",
    "DEFAULT_VAL_EXCLUSIONS",
    "DEFAULT_WARMUP_END",
    "DIAGNOSTIC_SCHEMA_VERSION",
    "audit_rank_migration",
    "diagnose_score_pool",
    "sha256_file",
    "validate_completed_audit",
    "validate_forward_receipt",
    "validate_pool_artifact",
    "validate_selection_binding",
    "write_migration_diagnostic",
    "write_partition_diagnostic",
]


# Keep a public, conventional spelling while the internal implementation uses
# a single streaming SHA helper.
sha256_file = _sha256_file
