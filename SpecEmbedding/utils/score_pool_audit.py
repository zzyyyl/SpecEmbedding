"""Independent completion audit for the opt-in A22 score-pool run.

The training callback checks its inputs at refresh time.  This module performs
the separate, CPU-only completion check after training: it reopens every
receipt and source file, validates the complete score matrix, reconstructs each
immutable pool from that matrix, and replays the observed candidate batches
for every epoch.  The legacy candidate audit remains the default path; callers
must pass an explicitly enabled score-pool preset to use this module.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.model_score_sampling import ModelScorePool, build_model_score_pool
from SpecEmbedding.utils.score_pool_alignment_inputs import (
    read_score_pool_alignment_input,
    score_pool_source_inputs,
    validate_score_pool_settings,
)
from SpecEmbedding.utils.score_pool_training import (
    ScorePoolTrainingIndex,
    read_score_pool,
    validate_score_pool_binding,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(value: Any, name: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value),
        f"{name} must be a lowercase SHA-256 digest",
    )
    return value


def _absolute(value: Any, name: str) -> Path:
    _require(isinstance(value, str) and value, f"{name} must be a non-empty path")
    path = Path(value).expanduser()
    _require(path.is_absolute(), f"{name} must be absolute")
    return path.resolve()


def _file_record(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _record_path(record: Any, name: str, *, parent: Path | None = None) -> tuple[Path, dict[str, Any]]:
    _require(isinstance(record, Mapping), f"{name} file record is missing")
    path = _absolute(record.get("path"), f"{name} path")
    if parent is not None:
        parent = parent.resolve()
        _require(path.parent == parent, f"{name} must be stored in its refresh directory")
    expected_bytes = record.get("bytes")
    _require(isinstance(expected_bytes, int) and not isinstance(expected_bytes, bool) and expected_bytes >= 1,
             f"{name} byte count is invalid")
    expected_sha = _sha(record.get("sha256"), f"{name} SHA")
    observed = _file_record(path)
    _require(observed["bytes"] == expected_bytes and observed["sha256"] == expected_sha,
             f"{name} changed or is missing")
    return path, observed


def _read_json(path: Path, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    record = _file_record(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{name} is not readable JSON") from error
    _require(isinstance(payload, dict), f"{name} must contain a JSON object")
    return payload, record


def _add_hash(hashes: dict[str, str], record: Mapping[str, Any]) -> None:
    path = _absolute(record.get("path"), "artifact path")
    hashes[str(path)] = _sha(record.get("sha256"), f"artifact {path} SHA")


def _check_sha_map(
    value: Any,
    name: str,
    hashes: dict[str, str],
    *,
    expected: Mapping[str, str] | None = None,
) -> dict[str, str]:
    _require(isinstance(value, Mapping) and value, f"{name} must be a non-empty path-to-SHA map")
    observed: dict[str, str] = {}
    for raw_path, digest in value.items():
        path = _absolute(raw_path, f"{name} path")
        digest = _sha(digest, f"{name} SHA")
        _require(path.is_file() and sha256_file(path) == digest, f"{name} source changed: {path}")
        observed[str(path)] = digest
        hashes[str(path)] = digest
    if expected is not None:
        expected_normalized = {str(_absolute(path, f"expected {name} path")): _sha(digest, f"expected {name} SHA")
                               for path, digest in expected.items()}
        _require(observed == expected_normalized, f"{name} differs from the pinned score-pool input sources")
    return observed


def _finite_cost_map(value: Any, name: str) -> None:
    _require(isinstance(value, Mapping) and value, f"{name} must be a non-empty numeric mapping")
    for key, raw in value.items():
        if isinstance(raw, Mapping):
            _finite_cost_map(raw, f"{name}.{key}")
            continue
        _require(isinstance(raw, (int, float)) and not isinstance(raw, bool)
                 and math.isfinite(float(raw)) and float(raw) >= 0,
                 f"{name}.{key} must be finite and non-negative")


def _canonical_state_sha(state_dict: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
        if isinstance(value, torch.Tensor):
            tensor = value.detach().to(device="cpu").contiguous()
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(b"\0")
            digest.update(repr(tuple(tensor.shape)).encode("ascii"))
            digest.update(b"\0")
            digest.update(tensor.numpy().tobytes(order="C"))
        else:
            digest.update(repr(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _state_logit_scale(state_dict: Mapping[str, Any]) -> float:
    """Recompute the model getter's scale from the saved parameter."""

    names = [name for name in state_dict if str(name).split(".")[-1] == "logit_scale"]
    _require(len(names) == 1, "Source model-state snapshot must contain one logit_scale parameter")
    raw = state_dict[names[0]]
    _require(isinstance(raw, torch.Tensor) and raw.numel() == 1,
             "Source model-state logit_scale parameter is invalid")
    value = raw.detach().to(device="cpu", dtype=torch.float32).reshape(())
    _require(bool(torch.isfinite(value)), "Source model-state logit_scale is non-finite")
    scale = torch.exp(value).clamp(max=100.0)
    _require(bool(torch.isfinite(scale)) and float(scale) > 0, "Source model-state score scale is invalid")
    return float(scale.item())


def _scale_matches_state(state_scale: float, recorded_scale: Any) -> bool:
    """Accept one float32 ULP of CPU/GPU exp variation, and reject other drift.

    Refresh receipts record the device-side float32 ``exp(logit_scale)`` while
    the independent audit recomputes it with the CPU torch kernel.  The A22
    epoch-20 receipt differs by exactly one positive float32 ULP.  Requiring a
    canonical float32 JSON value and a distance of at most one ULP preserves
    the source-state binding without turning the check into a broad tolerance.
    """

    if isinstance(recorded_scale, bool) or not isinstance(recorded_scale, (int, float, np.integer, np.floating)):
        return False
    try:
        recorded = float(recorded_scale)
    except (TypeError, ValueError):
        return False
    if (not math.isfinite(recorded) or recorded <= 0 or recorded > 100
            or not math.isfinite(float(state_scale)) or state_scale <= 0 or state_scale > 100):
        return False
    recorded32 = np.float32(recorded)
    state32 = np.float32(state_scale)
    # A legitimate receipt is serialized from a float32 scalar.  Reject a
    # decimal perturbation that merely happens to fall inside the ULP window.
    if float(recorded32) != recorded:
        return False
    if not np.isfinite(recorded32) or not np.isfinite(state32):
        return False
    recorded_bits = int(np.asarray(recorded32).view(np.uint32).item())
    state_bits = int(np.asarray(state32).view(np.uint32).item())
    return abs(recorded_bits - state_bits) <= 1


def _read_array_record(
    record: Any,
    name: str,
    parent: Path,
    hashes: dict[str, str],
    *,
    expected_shape: tuple[int, ...],
    expected_dtype: str,
    npy: bool = False,
) -> tuple[Path, np.ndarray]:
    path, observed = _record_path(record, name, parent=parent)
    _add_hash(hashes, observed)
    shape = record.get("shape")
    dtype = record.get("dtype")
    _require(isinstance(shape, list) and tuple(shape) == expected_shape,
             f"{name} shape is missing or differs from the complete input")
    _require(dtype == expected_dtype, f"{name} dtype differs from the complete input")
    if npy:
        try:
            array = np.load(path, allow_pickle=False, mmap_mode="r")
        except (OSError, ValueError) as error:
            raise ValueError(f"{name} is not a valid NumPy file") from error
        _require(isinstance(array, np.ndarray) and array.shape == expected_shape
                 and array.dtype.str == expected_dtype, f"{name} payload shape/dtype differs from its receipt")
        return path, array
    expected_bytes = int(np.prod(expected_shape, dtype=np.int64)) * np.dtype(expected_dtype).itemsize
    _require(observed["bytes"] == expected_bytes, f"{name} byte count does not match shape/dtype")
    try:
        array = np.memmap(path, mode="r", dtype=np.dtype(expected_dtype), shape=expected_shape, order="C")
    except (OSError, ValueError) as error:
        raise ValueError(f"{name} cannot be mapped with its declared shape/dtype") from error
    return path, array


def _expected_input_files(score_receipt: Mapping[str, Any], score_input_path: Path) -> dict[str, str]:
    result = {item["path"]: item["sha256"] for item in score_pool_source_inputs(score_receipt).values()}
    score_input_path = score_input_path.resolve()
    result[str(score_input_path)] = sha256_file(score_input_path)
    return result


def _expected_source_files() -> dict[str, str]:
    """Return the exact implementation inventory used by the refresh builder."""

    import importlib

    module_names = (
        "SpecEmbedding.utils.score_pool_alignment_inputs",
        "SpecEmbedding.utils.score_pool_refresh",
        "SpecEmbedding.utils.model_score_sampling",
        "SpecEmbedding.utils.score_pool_training",
        "SpecEmbedding.trainer.trainer_score_pool",
        "SpecEmbedding.data.graph_utils",
        "SpecEmbedding.utils.molecule_graph_cache",
        "SpecEmbedding.models_align",
        "SpecEmbedding.models",
    )
    result: dict[str, str] = {}
    for module_name in module_names:
        module = importlib.import_module(module_name)
        module_path = getattr(module, "__file__", None)
        _require(isinstance(module_path, str) and module_path, f"{module_name} has no source file")
        path = Path(module_path).resolve()
        _require(path.is_file(), f"Score-pool source file is missing: {path}")
        result[str(path)] = sha256_file(path)
    return result


def _compare_pools(observed: ModelScorePool, rebuilt: ModelScorePool) -> None:
    for name in ModelScorePool._array_fields:
        left, right = getattr(observed, name), getattr(rebuilt, name)
        _require(np.array_equal(left, right), f"Reconstructed score pool field {name} differs from the persisted pool")
    for name in (
        "identity_table", "pool_version", "source_epoch", "applicable_epoch_start",
        "applicable_epoch_end", "checkpoint_sha256", "metadata_sha256", "negative_count",
        "top_pool_size", "hard_count",
    ):
        _require(getattr(observed, name) == getattr(rebuilt, name),
                 f"Reconstructed score pool binding {name} differs from the persisted pool")
    _require(dict(observed.receipt) == dict(rebuilt.receipt),
             "Reconstructed score-pool receipt differs from the persisted pool")


def _validate_score_arrays(
    scores: np.ndarray,
    prediction_mask: np.ndarray,
    query_binding: np.ndarray,
    index: Any,
) -> tuple[np.ndarray, np.ndarray]:
    metadata = index.metadata
    raw_queries = np.asarray(metadata["raw_query_indices"], dtype=np.int64)
    query_rows = np.asarray(metadata["query_target_rows"], dtype=np.int64)
    candidate_ids = np.asarray(metadata["candidate_indices"])
    _require(np.array_equal(query_binding[:, 0], raw_queries), "Score query binding does not cover raw query order")
    _require(np.array_equal(query_binding[:, 1], query_rows), "Score query binding does not cover target-row order")
    for start in range(0, len(raw_queries), 2048):
        end = min(start + 2048, len(raw_queries))
        rows = query_rows[start:end]
        valid = candidate_ids[rows] >= 0
        block_scores = np.asarray(scores[start:end])
        block_mask = np.asarray(prediction_mask[start:end])
        _require(np.array_equal(block_mask[valid], np.ones(int(valid.sum()), dtype=np.bool_)),
                 f"Score prediction mask omits a valid candidate in rows [{start}, {end})")
        _require(np.isfinite(block_scores[valid]).all(),
                 f"Score matrix contains a non-finite valid value in rows [{start}, {end})")
        _require(not block_mask[~valid].any() and np.isnan(block_scores[~valid]).all(),
                 f"Score padding is not NaN/unpredicted in rows [{start}, {end})")
    return raw_queries, query_rows


def _audit_forward_files(
    directory: Path,
    receipt: Mapping[str, Any],
    index: Any,
    score_settings: Mapping[str, Any],
    hashes: dict[str, str],
) -> ModelScorePool:
    metadata = index.metadata
    query_count = len(index)
    candidate_width = int(np.asarray(metadata["candidate_indices"]).shape[1])
    molecule_count = len(metadata["mol_smiles"])
    counts = receipt.get("counts")
    _require(isinstance(counts, Mapping), "Score forward receipt lacks complete counts")
    _require(counts.get("queries") == query_count and counts.get("candidate_width") == candidate_width
             and counts.get("molecules") == molecule_count,
             "Score forward counts differ from the complete candidate input")
    natural_entries = int((np.asarray(metadata["candidate_indices"])[
        np.asarray(metadata["query_target_rows"], dtype=np.int64)] >= 0).sum())
    _require(counts.get("candidate_entries") == natural_entries
             and counts.get("predicted_entries") == natural_entries,
             "Score forward prediction count differs from natural candidates")
    _require(isinstance(counts.get("embedding_dimension"), int) and counts["embedding_dimension"] > 0,
             "Score forward embedding dimension is invalid")

    _, bank = _read_array_record(
        receipt.get("bank_file"), "molecule embedding bank", directory, hashes,
        expected_shape=(molecule_count, int(counts["embedding_dimension"])), expected_dtype="<f4",
    )
    for start in range(0, molecule_count, 8192):
        block = np.asarray(bank[start:start + 8192], dtype=np.float32)
        _require(np.isfinite(block).all(), "Molecule embedding bank contains a non-finite value")
        _require(np.allclose(np.linalg.norm(block, axis=1), 1.0, rtol=2e-3, atol=2e-3),
                 "Molecule embedding bank is not normalized")
    _, scores = _read_array_record(
        receipt.get("scores_file"), "full score matrix", directory, hashes,
        expected_shape=(query_count, candidate_width), expected_dtype="<f4",
    )
    _, prediction_mask = _read_array_record(
        receipt.get("prediction_mask_file"), "prediction mask", directory, hashes,
        expected_shape=(query_count, candidate_width), expected_dtype="|b1",
    )
    _, query_binding = _read_array_record(
        receipt.get("query_binding_file"), "score query binding", directory, hashes,
        expected_shape=(query_count, 2), expected_dtype="<i8", npy=True,
    )
    raw_queries, query_rows = _validate_score_arrays(scores, prediction_mask, query_binding, index)
    checkpoint_sha = _sha(receipt.get("model_state_tensor_sha256"), "model_state_tensor_sha256")
    metadata_sha = _sha(receipt.get("metadata_sha256"), "metadata_sha256")
    scale = float(receipt.get("score_scale"))
    _require(np.isfinite(scale) and scale > 0, "Score forward scale is invalid")
    pool_path, pool_record = _record_path(receipt.get("pool_file"), "score pool", parent=directory)
    _add_hash(hashes, pool_record)
    pool = read_score_pool(
        pool_path,
        expected_file_sha256=pool_record["sha256"],
        expected_file_bytes=pool_record["bytes"],
        expected_metadata_sha256=metadata_sha,
        expected_checkpoint_sha256=checkpoint_sha,
        expected_source_epoch=receipt.get("source_epoch"),
        expected_applicable_epoch_start=receipt.get("applicable_epoch_start"),
        expected_applicable_epoch_end=receipt.get("applicable_epoch_end"),
    )
    validate_score_pool_binding(
        pool, index,
        expected_source_epoch=receipt.get("source_epoch"),
        expected_applicable_epoch_start=receipt.get("applicable_epoch_start"),
        expected_applicable_epoch_end=receipt.get("applicable_epoch_end"),
        expected_checkpoint_sha256=checkpoint_sha,
        expected_metadata_sha256=metadata_sha,
        expected_negative_count=score_settings["negative_count"],
        expected_top_pool_size=score_settings["top_pool_size"],
        expected_hard_count=score_settings["hard_count"],
        expected_score_scale=scale,
    )
    rebuilt = build_model_score_pool(
        index,
        scores,
        prediction_mask,
        raw_queries.astype(np.int32, copy=False),
        query_rows.astype(np.int32, copy=False),
        score_scale=scale,
        source_epoch=int(receipt["source_epoch"]),
        applicable_epoch_start=int(receipt["applicable_epoch_start"]),
        applicable_epoch_end=int(receipt["applicable_epoch_end"]),
        checkpoint_sha256=checkpoint_sha,
        metadata_sha256=metadata_sha,
        negative_count=int(receipt["negative_count"]),
        top_pool_size=int(receipt["top_pool_size"]),
        hard_count=int(receipt["hard_count"]),
    )
    _compare_pools(pool, rebuilt)
    return pool


def _audit_refreshes(
    run: Path,
    stage: Mapping[str, Any],
    index: Any,
    score_receipt: Mapping[str, Any],
    score_input_path: Path,
    score_settings: Mapping[str, Any],
    *,
    hashes: dict[str, str],
    runtime_config_path: Path | None,
    runtime_config_sha256: str | None,
) -> dict[int, dict[str, Any]]:
    summary = stage.get("score_pool_training")
    _require(isinstance(summary, Mapping), "Missing score-pool stage completion summary")
    for key in ("warmup_end", "refresh_period", "negative_count", "top_pool_size", "hard_count"):
        _require(summary.get(key) == score_settings[key], f"Score-pool stage {key} differs from configuration")
    _require(summary.get("metadata_sha256") == index.provenance.get("sha256"),
             "Score-pool stage metadata SHA differs from candidate input")
    refreshes = summary.get("refreshes")
    attempts = summary.get("attempts")
    _require(isinstance(refreshes, list) and isinstance(attempts, list),
             "Score-pool stage refresh receipts are incomplete")
    _require(attempts == refreshes, "Score-pool attempts and completed refreshes differ")
    stop_epoch = stage.get("stop_epoch")
    _require(isinstance(stop_epoch, int) and stop_epoch >= 0, "Score-pool stage stop epoch is invalid")
    starts = list(range(score_settings["warmup_end"] + 1, stop_epoch + 1, score_settings["refresh_period"]))
    _require(len(refreshes) == len(starts), "Score-pool refresh count does not cover every post-warmup interval")
    root = run / "score_pool_refresh"
    if starts:
        _require(root.is_dir(), "Score-pool refresh root is missing")
    elif root.exists():
        _require(root.is_dir() and not any(root.iterdir()), "Unexpected score-pool refresh artifacts before the first boundary")
    expected_inputs = _expected_input_files(score_receipt, score_input_path)
    source_map: dict[str, str] | None = None
    pool_bindings: dict[int, dict[str, Any]] = {}
    directories: set[Path] = set()
    for expected_start, attempt in zip(starts, refreshes, strict=True):
        _require(isinstance(attempt, Mapping) and attempt.get("state") == "complete",
                 "A score-pool refresh is not complete")
        expected_source = expected_start - 1
        expected_end = expected_start + score_settings["refresh_period"] - 1
        _require(attempt.get("source_epoch") == expected_source
                 and attempt.get("applicable_epoch_start") == expected_start
                 and attempt.get("applicable_epoch_end") == expected_end,
                 "Score-pool refresh interval/source epoch is not contiguous")
        directory = _absolute(attempt.get("directory"), "score-pool refresh directory")
        _require(directory.parent == root.resolve() and directory.is_dir(),
                 "Score-pool refresh directory is outside its run root")
        _require(directory.name == f"source_epoch{expected_source:03d}_epochs{expected_start:03d}-{expected_end:03d}",
                 "Score-pool refresh directory name is not bound to its interval")
        _require(directory not in directories, "Score-pool refresh directory is duplicated")
        directories.add(directory)
        request, request_record = _read_json(directory / "refresh_request.json", "refresh request")
        state_path, state_record = _record_path(attempt.get("source_model_state"), "source model state", parent=directory)
        state_payload = torch.load(state_path, map_location="cpu", weights_only=False)
        _require(isinstance(state_payload, Mapping) and isinstance(state_payload.get("state_dict"), Mapping),
                 "Source model state snapshot is incomplete")
        _require(state_payload.get("schema_version") == 1
                 and state_payload.get("binding_kind") == "canonical_model_state_tensor_sha256",
                 "Source model-state snapshot schema/binding is invalid")
        source_sha = _sha(attempt.get("model_state_tensor_sha256"), "refresh model state SHA")
        _require(state_payload.get("model_state_tensor_sha256") == source_sha
                 and _canonical_state_sha(state_payload["state_dict"]) == source_sha,
                 "Source model-state snapshot does not match its canonical tensor SHA")
        state_scale = _state_logit_scale(state_payload["state_dict"])
        _require(_scale_matches_state(state_scale, attempt.get("score_scale")),
                 "Source model-state logit_scale differs from the recorded score scale")
        for name, expected in {
            "source_epoch": expected_source,
            "applicable_epoch_start": expected_start,
            "applicable_epoch_end": expected_end,
            "model_state_tensor_sha256": source_sha,
            "score_scale": attempt.get("score_scale"),
        }.items():
            _require(state_payload.get(name) == expected, f"Source model-state binding {name} differs")
        _require(attempt.get("source_model_state_file_path") == state_record["path"]
                 and attempt.get("source_model_state_file_sha256") == state_record["sha256"],
                 "Refresh summary source checkpoint file binding differs")
        request_record_observed = _file_record(directory / "refresh_request.json")
        _require(request_record == request_record_observed, "Refresh request file record changed")
        _require(request.get("source_epoch") == expected_source
                 and request.get("applicable_epoch_start") == expected_start
                 and request.get("applicable_epoch_end") == expected_end
                 and request.get("model_state_tensor_sha256") == source_sha
                 and request.get("metadata_sha256") == index.provenance.get("sha256"),
                 "Refresh request source binding differs")
        _add_hash(hashes, request_record)
        _add_hash(hashes, state_record)
        forward_payload, forward_file_record = _read_json(directory / "forward_receipt.json", "forward receipt")
        _add_hash(hashes, forward_file_record)
        receipt_file = forward_payload.get("receipt_file")
        if receipt_file is not None:
            _require(receipt_file == forward_file_record, "Forward receipt self-file binding differs")
        normalized_forward = dict(forward_payload)
        normalized_forward["receipt_file"] = forward_file_record
        _require(normalized_forward.get("schema_version") == 1
                 and normalized_forward.get("artifact_kind") == "full_train_model_score_pool_refresh",
                 "Forward receipt schema/artifact kind is not the frozen refresh contract")
        _require(normalized_forward.get("state") == "complete", "Forward receipt is not complete")
        _require(normalized_forward.get("source_epoch") == expected_source
                 and normalized_forward.get("applicable_epoch_start") == expected_start
                 and normalized_forward.get("applicable_epoch_end") == expected_end
                 and normalized_forward.get("model_state_tensor_sha256") == source_sha
                 and normalized_forward.get("metadata_sha256") == index.provenance.get("sha256"),
                 "Forward receipt source/current-tensor binding differs")
        _require(normalized_forward.get("negative_count") == score_settings["negative_count"]
                 and normalized_forward.get("top_pool_size") == score_settings["top_pool_size"]
                 and normalized_forward.get("hard_count") == score_settings["hard_count"],
                 "Forward receipt sampling budget differs from the A22 preset")
        _finite_cost_map(normalized_forward.get("timing"), "forward timing")
        _finite_cost_map(normalized_forward.get("peak_memory"), "forward peak_memory")
        gpu_event_seconds = normalized_forward.get("gpu_event_seconds")
        _require(isinstance(gpu_event_seconds, Mapping), "Forward receipt gpu_event_seconds is missing")
        if gpu_event_seconds:
            _finite_cost_map(gpu_event_seconds, "forward gpu_event_seconds")
        source_now = _check_sha_map(normalized_forward.get("source_files_sha256"), "forward source_files_sha256", hashes)
        input_now = _check_sha_map(normalized_forward.get("input_files_sha256"), "forward input_files_sha256", hashes,
                                   expected=expected_inputs)
        overlap = set(source_now) & set(input_now)
        _require(all(source_now[path] == input_now[path] for path in overlap),
                 "Forward source/input overlap has inconsistent file content")
        if source_map is None:
            source_map = source_now
            expected_source = _expected_source_files()
            _require(set(expected_source) <= set(source_now),
                     "Forward source map omits a canonical refresh implementation file")
            _require(all(source_now[path] == digest for path, digest in expected_source.items()),
                     "Forward source map changed a canonical refresh implementation file")
            extras = set(source_now) - set(expected_source)
            _require(all(path in input_now and Path(path).suffix == ".py" for path in extras),
                     "Forward source map contains an unbound non-code input")
        else:
            _require(source_now == source_map, "Forward source implementation bindings differ between refreshes")
        if runtime_config_path is not None:
            config_path = _absolute(normalized_forward.get("config_path"), "forward config")
            _require(config_path == runtime_config_path.resolve(), "Refresh config is not this run's runtime config")
            _require(normalized_forward.get("config_sha256") == runtime_config_sha256,
                     "Refresh config SHA differs from the run runtime config")
        _require(normalized_forward.get("binding_kind") == "canonical_model_state_tensor_sha256",
                 "Forward receipt binding kind is not canonical")
        pool = _audit_forward_files(directory, normalized_forward, index, score_settings, hashes)
        _require(normalized_forward.get("pool_version") == pool.pool_version
                 and normalized_forward.get("score_scale") == pool.score_scale,
                 "Forward receipt pool/scale binding differs")
        _require(attempt.get("pool_version") == pool.pool_version,
                 "Completed refresh summary differs from persisted pool")
        pool_file = normalized_forward.get("pool_file")
        _require(isinstance(pool_file, Mapping) and _absolute(pool_file.get("path"), "pool_file path").parent == directory,
                 "Forward pool_file is outside its refresh directory")
        _, pool_file_record = _record_path(pool_file, "score pool", parent=directory)
        pending, pending_record = _read_json(directory / "pool_binding.validated.json", "validated pool binding")
        installed, installed_record = _read_json(directory / "pool_binding.installed.json", "installed pool binding")
        _add_hash(hashes, pending_record)
        _add_hash(hashes, installed_record)
        _require(pending.get("state") == "validated_pending_install" and installed.get("state") == "complete",
                 "Pool binding receipts are incomplete")
        _require(installed.get("validated") == pending_record and pending.get("forward_receipt") == normalized_forward,
                 "Pool binding receipts do not preserve the validated forward receipt")
        _require(installed.get("forward_receipt") == normalized_forward,
                 "Installed pool binding differs from the forward receipt")
        installed_state = installed.get("source_model_state")
        _require(installed_state == state_record, "Installed pool binding source state differs")
        _require(installed.get("model_state_tensor_sha256") == source_sha
                 and installed.get("model_state_after_refresh_sha256") == source_sha
                 and installed.get("source_model_state_file_sha256") == state_record["sha256"],
                 "Installed pool binding current tensor/source file differs")
        _require(attempt.get("request") == request_record
                 and attempt.get("source_model_state") == state_record
                 and attempt.get("installed_receipt") == installed_record,
                 "Stage refresh summary differs from persisted refresh receipts")
        pool_bindings[expected_start] = {
            "directory": str(directory),
            "file": pool_file_record,
            "pool_version": pool.pool_version,
            "source_epoch": pool.source_epoch,
            "applicable_epoch_start": pool.applicable_epoch_start,
            "applicable_epoch_end": pool.applicable_epoch_end,
            "checkpoint_sha256": pool.checkpoint_sha256,
            "metadata_sha256": pool.metadata_sha256,
            "score_scale": pool.score_scale,
            "negative_count": pool.negative_count,
            "top_pool_size": pool.top_pool_size,
            "hard_count": pool.hard_count,
        }
    actual_directories = {path.resolve() for path in root.iterdir()} if root.is_dir() else set()
    _require(actual_directories == directories, "Refresh root contains missing or unregistered historical pools")
    return pool_bindings


def _sample_equal(left: Any, right: Any) -> bool:
    return (np.array_equal(left.molecule_indices, right.molecule_indices)
            and np.array_equal(left.source_positions, right.source_positions)
            and tuple(left.identity_2d) == tuple(right.identity_2d))


def _load_audited_pool(
    binding: Mapping[str, Any],
    index: Any,
    score_settings: Mapping[str, Any],
) -> ModelScorePool:
    """Load only the pool needed for the current replay interval."""

    file_record = binding.get("file")
    path, observed = _record_path(file_record, "audited score pool")
    _require(observed == file_record, "Audited score-pool file binding changed")
    pool = read_score_pool(
        path,
        expected_file_sha256=observed["sha256"],
        expected_file_bytes=observed["bytes"],
        expected_metadata_sha256=binding.get("metadata_sha256"),
        expected_checkpoint_sha256=binding.get("checkpoint_sha256"),
        expected_source_epoch=binding.get("source_epoch"),
        expected_applicable_epoch_start=binding.get("applicable_epoch_start"),
        expected_applicable_epoch_end=binding.get("applicable_epoch_end"),
    )
    validate_score_pool_binding(
        pool, index,
        expected_source_epoch=binding.get("source_epoch"),
        expected_applicable_epoch_start=binding.get("applicable_epoch_start"),
        expected_applicable_epoch_end=binding.get("applicable_epoch_end"),
        expected_checkpoint_sha256=binding.get("checkpoint_sha256"),
        expected_metadata_sha256=binding.get("metadata_sha256"),
        expected_negative_count=score_settings["negative_count"],
        expected_top_pool_size=score_settings["top_pool_size"],
        expected_hard_count=score_settings["hard_count"],
        expected_score_scale=binding.get("score_scale"),
    )
    for name in (
        "pool_version", "source_epoch", "applicable_epoch_start", "applicable_epoch_end",
        "checkpoint_sha256", "metadata_sha256", "score_scale", "negative_count",
        "top_pool_size", "hard_count",
    ):
        _require(getattr(pool, name) == binding.get(name),
                 f"Reloaded score-pool binding {name} differs from the audited receipt")
    return pool


def _replay_candidate_epochs(
    directory: Path,
    stage: Mapping[str, Any],
    index: ScorePoolTrainingIndex,
    base_index: Any,
    candidate_settings: Mapping[str, Any],
    score_settings: Mapping[str, Any],
    seed: int,
    batch_size: int,
    hashes: dict[str, str],
    pools: Mapping[int, Mapping[str, Any]],
    *,
    fingerprint_cache: Mapping[str, Any] | None,
    graph_fingerprint: bool,
    spectrum_metadata: Any | None,
) -> dict[str, Any]:
    from SpecEmbedding.utils.candidate_training import (
        GRAPH_AUGMENTATION,
        LOSS_NAME,
        validate_candidate_sampling_binding,
        validate_candidate_settings,
    )

    record = stage.get("candidate_training")
    validate_candidate_settings(dict(candidate_settings))
    _require(isinstance(record, Mapping), "Missing score-pool candidate training completion evidence")
    _require(record.get("loss") == LOSS_NAME
             and record.get("candidate_loss_weight") == score_settings["candidate_loss_weight"],
             "Score-pool candidate loss binding differs from A22")
    _require(len(record.get("epochs", [])) == stage.get("stop_epoch"),
             "Score-pool candidate epoch count differs from the completed stage")
    validate_candidate_sampling_binding(base_index, dict(candidate_settings), {
        "settings": dict(candidate_settings),
        "provenance": base_index.provenance,
    })
    expected_provenance = {
        # In the opt-in trainer the CandidateAlignDataset is constructed with
        # the verified ScorePoolTrainingIndex, so its data provenance carries
        # the explicit score-pool adapter binding.  The input receipt remains
        # separate from this legacy candidate record.
        **index.provenance,
        "negative_count": candidate_settings["negative_count"],
        "seed": seed,
        "graph_cache_size": candidate_settings["graph_cache_size"],
        "dataset_to_raw_query_sha256": record["data"]["dataset_to_raw_query_sha256"],
        "negative_graph_augmentation": GRAPH_AUGMENTATION,
    }
    if fingerprint_cache is not None:
        from SpecEmbedding.utils.fingerprint_alignment_inputs import fingerprint_training_provenance
        from SpecEmbedding.utils.fingerprint_cache import fingerprint_provenance, load_fingerprint_cache
        source = fingerprint_cache["provenance"]
        expected_source = fingerprint_provenance(
            index.metadata["mol_smiles"], index_sha256=index.provenance["sha256"],
            dataset_manifest_sha256=index.provenance["dataset_manifest_sha256"],
            radius=source["options"]["radius"], bits=source["options"]["bits"],
        )
        _, verified = load_fingerprint_cache(index.metadata["mol_smiles"], fingerprint_cache["directory"], expected_source)
        _require(verified == fingerprint_cache, "Score-pool fingerprint source differs from model inputs")
        expected_provenance = fingerprint_training_provenance(expected_provenance, verified,
                                                              graph_fingerprint=graph_fingerprint)
    if spectrum_metadata is not None:
        from SpecEmbedding.utils.adduct_metadata import SpectrumMetadata
        _require(isinstance(spectrum_metadata, SpectrumMetadata)
                 and spectrum_metadata.payload["split"] == "train"
                 and spectrum_metadata.provenance["source"]["dataset_manifest_sha256"] == index.provenance["dataset_manifest_sha256"]
                 and np.array_equal(spectrum_metadata.raw_query_indices, np.arange(len(index))),
                 "Score-pool audit requires complete bound training adduct input")
        expected_provenance["spectrum_metadata"] = spectrum_metadata.provenance
    _require(record.get("data") == expected_provenance, "Score-pool candidate source provenance differs")
    _require("partition_correction" not in record
             and all("observed_partition_population_sha256" not in row for row in record["epochs"]),
             "Score-pool training cannot carry a partition-correction receipt")
    epochs = record["epochs"]
    replay_index = ScorePoolTrainingIndex(
        base_index,
        warmup_end=score_settings["warmup_end"],
        refresh_period=score_settings["refresh_period"],
        negative_count=score_settings["negative_count"],
        top_pool_size=score_settings["top_pool_size"],
        hard_count=score_settings["hard_count"],
    )
    active_pool: ModelScorePool | None = None
    active_start: int | None = None
    for epoch, saved in enumerate(epochs, 1):
        _require(isinstance(saved, Mapping), f"Score-pool epoch {epoch} record is malformed")
        path = directory / "candidate_training" / f"stage2_epoch{epoch:03d}.json"
        observed_json, json_record = _read_json(path, f"candidate epoch {epoch}")
        _require(observed_json == dict(saved), f"Candidate epoch {epoch} receipt differs from selection metadata")
        _add_hash(hashes, json_record)
        order_path = directory / "candidate_training" / f"stage2_epoch{epoch:03d}.npy"
        order_record = _file_record(order_path)
        _add_hash(hashes, order_record)
        order = np.load(order_path, allow_pickle=False)
        _require(saved.get("query_order_file") == order_path.name
                 and saved.get("query_order_sha256") == order_record["sha256"]
                 and order.dtype == np.dtype("<i8") and order.shape == (len(replay_index),)
                 and np.array_equal(np.sort(order), np.arange(len(replay_index), dtype=np.int64)),
                 f"Candidate epoch {epoch} order is incomplete or duplicated")
        if spectrum_metadata is None:
            _require("observed_adduct_order_sha256" not in saved,
                     "Score-pool training has an unbound adduct order receipt")
        else:
            pairs = np.column_stack((order, spectrum_metadata.adduct_ids[order])).astype("<i8")
            _require(saved.get("observed_adduct_order_sha256") == hashlib.sha256(pairs.tobytes()).hexdigest(),
                     f"Candidate epoch {epoch} adduct order differs from the bound source")
        batch_sizes = saved.get("batch_sizes")
        _require(isinstance(batch_sizes, list) and all(isinstance(value, int) and 0 < value <= batch_size for value in batch_sizes)
                 and sum(batch_sizes) == len(order), f"Candidate epoch {epoch} batch sizes are invalid")
        if epoch == score_settings["warmup_end"] + 1:
            _require(epoch in pools, "Missing first score-pool refresh at the warmup boundary")
        if epoch > score_settings["warmup_end"] and epoch in pools:
            # Drop the previous object before loading the next historical
            # artifact.  The on-disk refresh history remains complete, while
            # the replay adapter holds only the current interval.
            active_pool = _load_audited_pool(pools[epoch], base_index, score_settings)
            active_start = epoch
            replay_index.install_pool(active_pool)
        if epoch <= score_settings["warmup_end"]:
            _require(replay_index.pool_for_epoch(epoch, required=False) is None,
                     "Warmup epoch unexpectedly has a score pool installed")
        else:
            current = replay_index.pool_for_epoch(epoch, required=True)
            _require(active_pool is not None and active_start == max(start for start in pools if start <= epoch)
                     and current is active_pool,
                     f"Candidate epoch {epoch} used a stale score-pool interval")
        observed_hash = hashlib.sha256()
        negative_counts = np.zeros(len(replay_index), dtype=np.int64)
        cursor = 0
        for count in batch_sizes:
            queries = order[cursor:cursor + count]
            cursor += count
            molecules: list[int] = []
            positions: list[int] = []
            ptr = [0]
            for query in queries.tolist():
                sample = replay_index.sample(int(query), negative_count=score_settings["negative_count"],
                                             seed=seed, epoch=epoch)
                if epoch <= score_settings["warmup_end"]:
                    _require(_sample_equal(sample, base_index.sample(
                        int(query), negative_count=score_settings["negative_count"], seed=seed, epoch=epoch)),
                             f"Warmup epoch {epoch} is not the original uniform sampler")
                negative_counts[int(query)] = len(sample.molecule_indices)
                molecules.extend(int(value) for value in sample.molecule_indices)
                positions.extend(int(value) for value in sample.source_positions)
                ptr.append(len(molecules))
            for values in (queries, ptr, molecules, positions):
                observed_hash.update(len(values).to_bytes(8, "little"))
                observed_hash.update(np.asarray(values, dtype="<i8").tobytes())
        expected = {
            "stage": "stage2", "epoch": epoch, "seed": seed, "queries": len(replay_index),
            "unique_queries": len(replay_index), "negative_samples": int(negative_counts.sum()),
            "minimum_negatives": int(negative_counts.min()), "maximum_negatives": int(negative_counts.max()),
            "queries_without_negatives": int((negative_counts == 0).sum()), "batch_sizes": batch_sizes,
            "observed_query_sample_order_sha256": observed_hash.hexdigest(),
        }
        _require(all(saved.get(key) == value for key, value in expected.items())
                 and isinstance(saved.get("candidate_loss_query_mean"), (int, float))
                 and math.isfinite(float(saved["candidate_loss_query_mean"]))
                 and saved["candidate_loss_query_mean"] >= 0,
                 f"Candidate epoch {epoch} sampling/count/hash replay failed")
    return {
        "state": "verified_full_candidate_replay",
        "epochs": len(epochs),
        "queries_per_epoch": len(replay_index),
        "negative_sampling_replayed": True,
        "warmup_uniform_replayed": True,
        "score_pool_sampling_replayed": True,
        "input_provenance": expected_provenance,
    }


def audit_score_pool_training(
    directory: str | Path,
    stage: Mapping[str, Any],
    candidate_input_path: str | Path,
    candidate_settings: Mapping[str, Any],
    seed: int,
    batch_size: int,
    data_path: str | Path,
    counts: Mapping[str, int],
    exclusions: list[int] | tuple[int, ...],
    *,
    score_pool_input_path: str | Path,
    score_pool_settings: Mapping[str, Any],
    selection: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    status: Mapping[str, Any] | None = None,
    runtime_config_path: str | Path | None = None,
    runtime_config_sha256: str | None = None,
    tokenizer_config: Mapping[str, Any] | None = None,
    fingerprint_cache: Mapping[str, Any] | None = None,
    graph_fingerprint: bool = False,
    spectrum_metadata: Any | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Audit one complete A22 stage and return ``(report, artifact_hashes)``.

    ``score_pool_settings`` is intentionally separate from the legacy
    candidate-supervision mapping.  Passing a disabled or absent mapping is an
    error here; callers retain the old audit by omitting this function call.
    The audit independently replays persisted score artifacts and pool
    reconstruction; it does not rerun the model encoder.
    """

    settings = validate_score_pool_settings(score_pool_settings)
    _require(settings["enabled"], "A22 score-pool completion audit requires explicit opt-in")
    directory = Path(directory).expanduser().resolve()
    candidate_input_path = Path(candidate_input_path).expanduser().resolve()
    score_pool_input_path = Path(score_pool_input_path).expanduser().resolve()
    _require(candidate_input_path.is_file() and score_pool_input_path.is_file(),
             "A22 completion audit requires candidate and score-pool input receipts")
    from SpecEmbedding.utils.candidate_training import read_candidate_training_input

    base_index, candidate_receipt, candidate_fingerprint = read_candidate_training_input(
        candidate_input_path, data_path, dict(candidate_settings), counts, exclusions,
    )
    try:
        score_receipt = json.loads(score_pool_input_path.read_text(encoding="utf-8"))
        receipt_tokenizer = score_receipt["data"]["tokenizer"]["config"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("A22 score-pool input lacks the pinned tokenizer configuration") from error
    candidate_record = stage.get("candidate_training")
    _require(isinstance(candidate_record, Mapping)
             and candidate_record.get("data", {}).get("dataset_to_raw_query_sha256")
             == candidate_receipt.get("dataset_to_raw_query_sha256"),
             "Candidate epoch provenance is not bound to the score-pool raw-query mapping")
    if tokenizer_config is None:
        tokenizer_config = receipt_tokenizer
    _require(dict(tokenizer_config) == receipt_tokenizer,
             "A22 audit tokenizer configuration differs from the pinned score-pool input")
    score_inputs, score_fingerprint = read_score_pool_alignment_input(
        score_pool_input_path,
        base_index,
        candidate_receipt,
        data_path=data_path,
        candidate_settings=dict(candidate_settings),
        settings=settings,
        tokenizer_config=tokenizer_config,
    )
    del score_inputs
    hashes = {candidate_fingerprint["path"]: candidate_fingerprint["sha256"],
              score_fingerprint["path"]: score_fingerprint["sha256"]}
    for item in score_pool_source_inputs(json.loads(score_pool_input_path.read_text(encoding="utf-8"))).values():
        path = _absolute(item["path"], "score-pool input source")
        digest = _sha(item["sha256"], "score-pool input source SHA")
        _require(path.is_file() and sha256_file(path) == digest, f"Score-pool input source changed: {path}")
        hashes[str(path)] = digest
    if selection is not None:
        score_meta = selection.get("score_pool_training")
        _require(isinstance(score_meta, Mapping) and score_meta.get("settings") == settings
                 and score_meta.get("input") == score_receipt
                 and score_meta.get("input_fingerprint") == score_fingerprint,
                 "Selection score-pool provenance differs from the completion input")
        top_meta = selection.get("score_pool_input_provenance")
        _require(isinstance(top_meta, Mapping) and top_meta.get("settings") == settings
                 and top_meta.get("receipt") == score_receipt
                 and top_meta.get("fingerprint") == score_fingerprint,
                 "Selection score-pool input provenance is incomplete")
    if manifest is not None:
        _require(manifest.get("score_pool_training_input") == score_receipt,
                 "Preflight score-pool receipt differs from the run input")
        expected_fp = manifest.get("inputs", {}).get("score_pool_training_input")
        if expected_fp is not None:
            _require(isinstance(expected_fp, Mapping)
                     and expected_fp.get("sha256") == score_fingerprint["sha256"],
                     "Preflight score-pool input fingerprint differs")
            expected_path = _absolute(expected_fp.get("path"), "preflight score-pool input path")
            _require(expected_path.is_file() and sha256_file(expected_path) == expected_fp["sha256"],
                     "Preflight score-pool input source changed")
    if status is not None:
        _require(status.get("score_pool_training_input_sha256") == score_fingerprint["sha256"],
                 "Run status score-pool input fingerprint differs")
    runtime_path = None if runtime_config_path is None else Path(runtime_config_path).expanduser().resolve()
    if runtime_path is not None:
        _require(runtime_path.is_file(), "Run runtime configuration is missing")
        runtime_config_sha256 = runtime_config_sha256 or sha256_file(runtime_path)
        _require(sha256_file(runtime_path) == runtime_config_sha256, "Run runtime configuration changed")
    pools = _audit_refreshes(
        directory.parent,
        stage,
        base_index,
        score_receipt,
        score_pool_input_path,
        settings,
        hashes=hashes,
        runtime_config_path=runtime_path,
        runtime_config_sha256=runtime_config_sha256,
    )
    # Re-read the adapter after refresh validation so the epoch replay starts
    # with no preloaded pool; each historical pool is installed exactly at its
    # own boundary and only the current interval is active in memory.
    score_inputs, _ = read_score_pool_alignment_input(
        score_pool_input_path, base_index, candidate_receipt, data_path=data_path,
        candidate_settings=dict(candidate_settings), settings=settings,
        tokenizer_config=tokenizer_config,
    )
    candidate_report = _replay_candidate_epochs(
        directory, stage, score_inputs.training_candidates, base_index, candidate_settings,
        settings, seed, batch_size, hashes, pools,
        fingerprint_cache=fingerprint_cache, graph_fingerprint=graph_fingerprint,
        spectrum_metadata=spectrum_metadata,
    )
    for path, digest in list(hashes.items()):
        _require(sha256_file(Path(path)) == digest, f"A22 completion artifact changed during audit: {path}")
    return {
        "state": "verified_full_score_pool_replay",
        "epochs": int(stage["stop_epoch"]),
        "queries_per_epoch": len(base_index),
        "warmup_end": settings["warmup_end"],
        "refresh_period": settings["refresh_period"],
        "refresh_count": len(pools),
        "historical_pools_preserved": True,
        "full_score_artifacts_replayed": True,
        "full_score_forward_replayed": False,
        "model_forward_replayed": False,
        "candidate_training": candidate_report,
        "input_provenance": score_receipt,
    }, hashes


__all__ = ["audit_score_pool_training"]
