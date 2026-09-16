"""CPU-only routeability audit for the frozen A12 spectrum representation.

The audit asks whether a fixed four-way partition of the A12 ``z`` rows has
stable, condition-controlled retrieval margins.  It is a descriptive input
diagnostic for a possible MoE continuation; it does not load a model, run a
forward pass, read the test split, or claim an MoE improvement.
"""

from __future__ import annotations

import csv
import json
import math
import resource
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .negative_sampling_diagnostic import (
    DiagnosticInputError,
    _require,
    load_audited_candidates,
    load_d33_measurement,
    sha256_file,
)

TRAIN_QUERY_COUNT = 194119
VAL_QUERY_COUNT = 19423
VAL_RAW_QUERY_COUNT = 19429
MEASUREMENT_WIDTH = 256
ROUTE_COUNT = 4
KMEANS_SEED = 42
KMEANS_MAX_ITER = 50
KMEANS_THREADS = 4
MIN_ROUTE_FRACTION = 0.01
MIN_SPREAD_RATIO = 0.1
VAL_EXCLUSIONS = (7686, 7687, 7688, 8464, 8465, 8466)
SCHEMA_VERSION = 1
EXPECTED_VAL_METADATA_SHA256 = "674de7fd04dc4ef384a9780ccbe1a538d7548a771bee7ad249ad4f4df51cf404"
EXPECTED_VAL_SCORE_SHA256 = "61243df0b8d1b708ce342f257619495231fa4beb32639cbfb496cf5a6be1c277"
EXPECTED_VAL_GRAPH_MANIFEST_SHA256 = "75f6f4e2c4fdc5fab30f4d423a6fc02d868941c15fd76b5488e8f9ec1c69cde4"
EXPECTED_VAL_GRAPH_AUDIT_SHA256 = "4630182c4f48b800cd3d3cbf84489b60efe5b06c6547d42762ca85f301e9c813"
EXPECTED_DATASET_MANIFEST_SHA256 = "967bed53ade38b1a8581138c43f382eb9f907996d927a95057d7f9d68f7c5678"
EXPECTED_VAL_METADATA_PATH = "/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/validation/mass_val_topk256.pt"
EXPECTED_VAL_SCORE_PATH = "/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/alignment42_topk256/validation_retrieval/stage2_epoch022.pt"
EXPECTED_A12_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
EXPECTED_CONDITIONS = frozenset({
    "ce_known|adduct_[M+H]+",
    "ce_missing|adduct_[M+H]+",
    "ce_known|adduct_[M+Na]+",
    "ce_missing|adduct_[M+Na]+",
})


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(_json_safe(value), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    _require(resolved.is_file(), f"Missing bound input: {resolved}")
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}


def _observed_record(value: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the real file record from either loader record shape."""

    candidate = value.get("observed") if isinstance(value.get("observed"), Mapping) else value
    _require(isinstance(candidate, Mapping), "Input file record is not a mapping")
    _require({"path", "bytes", "sha256"} <= set(candidate), "Input file record is incomplete")
    return {
        "path": str(candidate["path"]),
        "bytes": int(candidate["bytes"]),
        "sha256": str(candidate["sha256"]),
    }


@dataclass(frozen=True)
class SplitRows:
    raw_query_indices: np.ndarray
    identities: np.ndarray
    conditions: np.ndarray
    records: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class G6Bundle:
    root: Path
    manifest: Mapping[str, Any]
    summary: Mapping[str, Any]
    manifest_record: Mapping[str, Any]
    summary_record: Mapping[str, Any]
    train_z: np.ndarray
    val_z: np.ndarray
    train_rows: SplitRows
    val_rows: SplitRows
    input_records: Mapping[str, Mapping[str, Any]]
    checkpoint_sha256: str
    source_records: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class ValidationBundle:
    raw_query_indices: np.ndarray
    query_target_rows: np.ndarray
    candidate_indices: np.ndarray
    source_positions: np.ndarray
    positive_mask: np.ndarray
    target_identities: np.ndarray
    molecule_identities: tuple[str, ...]
    scores: np.ndarray
    metadata_record: Mapping[str, Any]
    score_record: Mapping[str, Any]


@dataclass(frozen=True)
class FormalInputs:
    g6: G6Bundle
    train_scores: np.ndarray
    train_positive: np.ndarray
    train_valid: np.ndarray
    val: ValidationBundle
    input_records: Mapping[str, Mapping[str, Any]]
    source_records: Mapping[str, Mapping[str, Any]]


def _load_rows(path: Path, *, expected_count: int, expected_raw: np.ndarray) -> SplitRows:
    raw: list[int] = []
    identities: list[str] = []
    conditions: list[str] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as error:
                    raise DiagnosticInputError(f"Invalid G6 row JSON at {path}:{line_number}") from error
                _require(isinstance(item, Mapping), f"G6 row is not an object at {path}:{line_number}")
                raw_value = item.get("raw_query_index")
                identity = item.get("identity_2d")
                adduct = item.get("adduct_raw")
                known = item.get("collision_energy_known")
                _require(isinstance(raw_value, int) and not isinstance(raw_value, bool),
                         f"G6 row raw_query_index is invalid at {path}:{line_number}")
                _require(isinstance(identity, str) and identity, f"G6 row identity is invalid at {path}:{line_number}")
                _require(isinstance(adduct, str) and adduct, f"G6 row adduct is invalid at {path}:{line_number}")
                _require(isinstance(known, bool), f"G6 row CE flag is invalid at {path}:{line_number}")
                raw.append(raw_value)
                identities.append(identity)
                conditions.append(f"ce_{'known' if known else 'missing'}|adduct_{adduct}")
    except OSError as error:
        raise DiagnosticInputError(f"Cannot read G6 rows: {path}") from error
    raw_array = np.asarray(raw, dtype=np.int64)
    _require(len(raw_array) == expected_count, f"G6 row count differs from {expected_count}: {path}")
    _require(np.array_equal(raw_array, expected_raw), f"G6 raw query order differs from the fixed split: {path}")
    _require(len(set(identities)) > 0, f"G6 rows contain no identities: {path}")
    observed_conditions = set(conditions)
    _require(observed_conditions == EXPECTED_CONDITIONS,
             f"G6 rows must contain exactly the four fixed CE/adduct groups: {sorted(observed_conditions)}")
    return SplitRows(
        raw_query_indices=raw_array,
        identities=np.asarray(identities, dtype="U64"),
        conditions=np.asarray(conditions, dtype="U96"),
        records=(),
    )


def _load_z(path: Path, spec: Mapping[str, Any], expected_count: int) -> tuple[np.ndarray, dict[str, Any]]:
    _require(spec.get("shape") == [expected_count, 512], f"G6 z shape is not ({expected_count},512): {path}")
    _require(spec.get("dtype") == "float32", f"G6 z dtype is not float32: {path}")
    record = _record(path)
    _require(record["sha256"] == spec.get("sha256"), f"G6 z SHA differs from its manifest: {path}")
    array = np.load(path, mmap_mode="r")
    _require(array.shape == (expected_count, 512) and array.dtype == np.dtype("float32"),
             f"G6 z array schema is invalid: {path}")
    _require(array.nbytes == expected_count * 512 * np.dtype("float32").itemsize,
             f"G6 z data byte count is invalid: {path}")
    for start in range(0, expected_count, 65536):
        block = np.asarray(array[start:min(start + 65536, expected_count)])
        _require(np.isfinite(block).all(), f"G6 z contains non-finite values: {path}")
        _require(np.linalg.norm(block, axis=1).min() > 0, f"G6 z contains a zero-norm row: {path}")
    return array, record


def load_g6_bundle(g6_root: str | Path) -> G6Bundle:
    root = Path(g6_root).expanduser().resolve()
    encoded = root / "encoded" / "a12_selected22"
    inputs = root / "inputs"
    manifest_path = encoded / "encode_manifest.json"
    summary_path = root / "summary" / "a12_selected22" / "summary.json"
    manifest_record = _record(manifest_path)
    summary_record = _record(summary_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DiagnosticInputError("Cannot read the G6 A12 manifest or summary") from error
    _require(manifest.get("state") == "complete" and summary.get("state") == "complete",
             "G6 A12 artifacts are not complete")
    _require(manifest.get("test_used") is False and summary.get("test_used") is False,
             "G6 A12 artifacts are not train/validation only")
    checkpoint = manifest.get("checkpoint_sha256") or manifest.get("model", {}).get("checkpoint_sha256")
    _require(isinstance(checkpoint, str) and len(checkpoint) == 64, "G6 manifest lacks checkpoint SHA")
    _require(checkpoint == EXPECTED_A12_CHECKPOINT_SHA256,
             "G6 checkpoint is not the frozen A12 checkpoint")
    _require(summary.get("encode_manifest_sha256") == manifest_record["sha256"],
             "G6 summary is not bound to its encode manifest")
    prepared_path = Path(str(manifest.get("prepared_dir", inputs))) / "prepare_manifest.json"
    prepared_record = _record(prepared_path)
    _require(prepared_record["sha256"] == manifest.get("prepared_manifest_sha256"),
             "G6 encode manifest is not bound to its preparation manifest")
    try:
        prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DiagnosticInputError("Cannot read the G6 preparation manifest") from error
    _require(prepared.get("state") == "prepared" and prepared.get("test_used") is False,
             "G6 preparation manifest is not the fixed train/validation schema")
    _require(tuple(prepared.get("exclude_val_query_indices", ())) == VAL_EXCLUSIONS,
             "G6 preparation manifest has unexpected validation exclusions")
    split_specs = manifest.get("splits")
    _require(isinstance(split_specs, Mapping), "G6 manifest lacks split specs")
    train_raw = np.arange(TRAIN_QUERY_COUNT, dtype=np.int64)
    val_raw = np.asarray([i for i in range(VAL_RAW_QUERY_COUNT) if i not in VAL_EXCLUSIONS], dtype=np.int64)
    _require(len(val_raw) == VAL_QUERY_COUNT, "Fixed validation raw-query exclusions are inconsistent")
    train_rows = _load_rows(inputs / "train" / "rows.jsonl", expected_count=TRAIN_QUERY_COUNT, expected_raw=train_raw)
    val_rows = _load_rows(inputs / "val" / "rows.jsonl", expected_count=VAL_QUERY_COUNT, expected_raw=val_raw)
    for split, rows_path in (("train", inputs / "train" / "rows.jsonl"), ("val", inputs / "val" / "rows.jsonl")):
        rows_spec = prepared["splits"][split]["files"]["rows"]
        rows_record = _record(rows_path)
        _require(rows_record["sha256"] == rows_spec.get("sha256"), f"G6 {split} rows SHA differs from preparation")
    train_z_path = encoded / "train" / "z.npy"
    val_z_path = encoded / "val" / "z.npy"
    train_z, train_z_record = _load_z(train_z_path, split_specs["train"]["files"]["z"], TRAIN_QUERY_COUNT)
    val_z, val_z_record = _load_z(val_z_path, split_specs["val"]["files"]["z"], VAL_QUERY_COUNT)
    source_records: dict[str, Mapping[str, Any]] = {}
    source_map = manifest.get("source_code_sha256")
    _require(isinstance(source_map, Mapping) and source_map, "G6 manifest lacks source-code provenance")
    for source_path, expected_sha in source_map.items():
        source_record = _record(source_path)
        _require(source_record["sha256"] == expected_sha, f"G6 source SHA changed: {source_path}")
        source_records[str(source_path)] = source_record
    records: dict[str, Mapping[str, Any]] = {
        "g6_manifest": manifest_record,
        "g6_summary": summary_record,
        "g6_prepare_manifest": prepared_record,
        "g6_train_rows": _record(inputs / "train" / "rows.jsonl"),
        "g6_val_rows": _record(inputs / "val" / "rows.jsonl"),
        "g6_train_z": train_z_record,
        "g6_val_z": val_z_record,
    }
    return G6Bundle(
        root=root,
        manifest=manifest,
        summary=summary,
        manifest_record=manifest_record,
        summary_record=summary_record,
        train_z=train_z,
        val_z=val_z,
        train_rows=train_rows,
        val_rows=val_rows,
        input_records=records,
        checkpoint_sha256=checkpoint,
        source_records=source_records,
    )


def _torch_to_numpy(value: Any, name: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as error:
        raise DiagnosticInputError(f"Validation field cannot be converted to NumPy: {name}") from error


def _load_validation_metadata(
    path: Path,
    expected_raw: np.ndarray,
    expected_identities: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        import torch
    except ImportError as error:
        raise DiagnosticInputError("The formal validation metadata loader requires the specembedding environment") from error
    before = _record(path)
    _require(str(path.resolve()) == EXPECTED_VAL_METADATA_PATH,
             "Validation candidate metadata path is not the frozen A12 artifact")
    _require(before["sha256"] == EXPECTED_VAL_METADATA_SHA256,
             "Validation candidate metadata is not the audited A12 artifact")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:  # torch has several version-specific pickle exceptions
        raise DiagnosticInputError(f"Cannot load validation candidate metadata: {path}") from error
    after = _record(path)
    _require(before == after, f"Validation candidate metadata changed while reading: {path}")
    _require(isinstance(payload, Mapping), "Validation candidate metadata must be a mapping")
    _require(payload.get("schema_version") == 1
             and payload.get("dataset_manifest_sha256") == EXPECTED_DATASET_MANIFEST_SHA256,
             "Validation candidate metadata is not the audited MassSpecGym v1.5 artifact")
    required = {"raw_query_indices", "candidate_indices", "source_positions", "positive_mask", "mol_identity_2d"}
    _require(required <= set(payload), "Validation candidate metadata lacks identity/source fields")
    raw = _torch_to_numpy(payload["raw_query_indices"], "raw_query_indices").astype(np.int64, copy=False)
    candidate_indices = _torch_to_numpy(payload["candidate_indices"], "candidate_indices")
    source_positions = _torch_to_numpy(payload["source_positions"], "source_positions")
    positive_mask = _torch_to_numpy(payload["positive_mask"], "positive_mask")
    _require(np.array_equal(raw, expected_raw), "Validation metadata raw-query order differs from G6")
    _require(candidate_indices.shape == (VAL_QUERY_COUNT, MEASUREMENT_WIDTH),
             "Validation metadata must cover the complete 19423-query evaluation split")
    _require(source_positions.shape == candidate_indices.shape and positive_mask.shape == candidate_indices.shape,
             "Validation candidate arrays have inconsistent shapes")
    _require(candidate_indices.dtype.kind in "iu" and source_positions.dtype.kind in "iu"
             and positive_mask.dtype == np.bool_, "Validation candidate arrays have invalid dtypes")
    target_identities = np.asarray(expected_identities, dtype="U64")
    molecule_identities = tuple(str(x) for x in payload["mol_identity_2d"])
    _require(len(target_identities) == VAL_QUERY_COUNT and len(molecule_identities) > 0,
             "Validation identity inventories are incomplete")
    _require(payload.get("source_query_count") == VAL_RAW_QUERY_COUNT
             and tuple(payload.get("excluded_query_indices", ())) == VAL_EXCLUSIONS,
             "Validation metadata source-query exclusions are not the fixed G6 protocol")
    query_target_rows = np.arange(VAL_QUERY_COUNT, dtype=np.int64)
    for row in range(VAL_QUERY_COUNT):
        valid = candidate_indices[row] >= 0
        _require(valid.any(), f"Validation target row {row} has no candidate")
        padding = np.flatnonzero(~valid)
        if len(padding):
            start = int(padding[0])
            _require(not valid[start:].any() and np.all(source_positions[row, start:] == -1)
                     and not positive_mask[row, start:].any(),
                     f"Validation padding is invalid at target row {row}")
        ids = candidate_indices[row, valid]
        _require(int(ids.max()) < len(molecule_identities), f"Validation row {row} references an unknown molecule")
        positions = source_positions[row, valid]
        _require(np.all(positions >= 0) and np.all(np.diff(positions) > 0),
                 f"Validation source positions are not ordered at target row {row}")
        expected_positive = np.asarray([molecule_identities[int(item)] == target_identities[row] for item in ids], dtype=np.bool_)
        _require(np.array_equal(positive_mask[row, valid], expected_positive),
                 f"Validation positive mask differs from 2D identity at target row {row}")
    return {
        "raw_query_indices": raw,
        "query_target_rows": query_target_rows,
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "target_identities": target_identities,
        "molecule_identities": molecule_identities,
    }, before


def _load_validation_scores(
    path: Path,
    expected_raw: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import torch
    except ImportError as error:
        raise DiagnosticInputError("The formal validation score loader requires the specembedding environment") from error
    before = _record(path)
    _require(str(path.resolve()) == EXPECTED_VAL_SCORE_PATH,
             "Validation score path is not the frozen A12 epoch-22 artifact")
    _require(before["sha256"] == EXPECTED_VAL_SCORE_SHA256,
             "Validation score artifact is not the audited A12 epoch-22 artifact")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise DiagnosticInputError(f"Cannot load validation score artifact: {path}") from error
    after = _record(path)
    _require(before == after, f"Validation score artifact changed while reading: {path}")
    _require(isinstance(payload, Mapping) and "scores" in payload and "raw_query_indices" in payload,
             "Validation score artifact lacks scores/raw_query_indices")
    _require(payload.get("schema_version", 1) == 1, "Validation score schema version is not the fixed artifact")
    raw = _torch_to_numpy(payload["raw_query_indices"], "score raw_query_indices").astype(np.int64, copy=False)
    scores = _torch_to_numpy(payload["scores"], "scores")
    _require(np.array_equal(raw, expected_raw), "Validation score raw-query order differs from G6")
    _require(scores.shape == (VAL_QUERY_COUNT, MEASUREMENT_WIDTH) and scores.dtype == np.dtype("float32"),
             "Validation scores must be float32 with shape (19423,256)")
    _require(valid_mask.shape == scores.shape, "Validation candidate validity has the wrong shape")
    _require(np.isfinite(scores).all(), "Validation scores contain a non-finite value")
    protocol = str(payload.get("protocol", "")).lower()
    _require("test" not in protocol, "Validation score artifact is marked as test data")
    cache = payload.get("validation_graph_cache")
    _require(isinstance(cache, Mapping)
             and cache.get("manifest_sha256") == EXPECTED_VAL_GRAPH_MANIFEST_SHA256
             and cache.get("audit_sha256") == EXPECTED_VAL_GRAPH_AUDIT_SHA256,
             "Validation score artifact is not bound to the audited A12 graph cache")
    normalized = np.asarray(scores, dtype=np.float32).copy()
    normalized[~valid_mask] = np.nan
    return normalized, before


def load_validation_bundle(
    metadata_path: str | Path,
    score_path: str | Path,
    val_raw: np.ndarray,
    expected_identities: np.ndarray,
) -> ValidationBundle:
    metadata, metadata_record = _load_validation_metadata(
        Path(metadata_path).expanduser().resolve(), val_raw, expected_identities
    )
    valid_mask = metadata["candidate_indices"] >= 0
    scores, score_record = _load_validation_scores(
        Path(score_path).expanduser().resolve(), val_raw, valid_mask
    )
    return ValidationBundle(scores=scores, metadata_record=metadata_record, score_record=score_record, **metadata)


def normalize_rows(z: np.ndarray) -> np.ndarray:
    values = np.asarray(z, dtype=np.float32)
    _require(values.ndim == 2 and values.shape[1] > 0, "z must be a non-empty two-dimensional array")
    _require(np.isfinite(values).all(), "z contains a non-finite value")
    norms = np.linalg.norm(values.astype(np.float64), axis=1)
    _require(np.isfinite(norms).all() and np.all(norms > 0), "z contains a zero-norm row")
    return (values.astype(np.float64) / norms[:, None]).astype(np.float32)


def identity_margins(
    scores: np.ndarray,
    positive_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(scores, dtype=np.float32)
    positives = np.asarray(positive_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    _require(values.ndim == 2 and positives.shape == values.shape and valid.shape == values.shape,
             "Score and mask shapes differ")
    _require(np.isfinite(values[valid]).all(), "Valid candidate scores contain a non-finite value")
    _require(np.isnan(values[~valid]).all(), "Padding candidate scores must be NaN")
    pos_values = np.where(valid & positives, values, -np.inf)
    neg_values = np.where(valid & ~positives, values, -np.inf)
    pos_max = np.max(pos_values, axis=1)
    neg_max = np.max(neg_values, axis=1)
    target_missing = ~np.isfinite(pos_max)
    negative_missing = ~np.isfinite(neg_max)
    margins = pos_max.astype(np.float64) - neg_max.astype(np.float64)
    margins[target_missing | negative_missing] = np.nan
    return margins, target_missing, negative_missing


def _rebuild_candidate_identity_mask(candidates: Any, *, chunk_rows: int = 4096) -> np.ndarray:
    """Rebuild the 2D identity mask in bounded numeric chunks for an audit cross-check."""

    identities = np.asarray(candidates.mol_identity_2d, dtype="U64")
    target_identities = np.asarray(candidates.target_identity_2d, dtype="U64")
    identity_codes = {value: index for index, value in enumerate(np.unique(identities).tolist())}
    molecule_codes = np.asarray([identity_codes[value] for value in identities], dtype=np.int32)
    target_codes = np.asarray([identity_codes.get(value, -1) for value in target_identities], dtype=np.int32)
    rows = np.asarray(candidates.query_target_rows, dtype=np.int64)
    result = np.zeros_like(candidates.positive_mask[rows], dtype=bool)
    for start in range(0, len(rows), chunk_rows):
        end = min(start + chunk_rows, len(rows))
        block = np.asarray(candidates.candidate_indices[rows[start:end]], dtype=np.int64)
        valid = block >= 0
        clipped = np.clip(block, 0, len(molecule_codes) - 1)
        result[start:end] = valid & (molecule_codes[clipped] == target_codes[rows[start:end], None])
    return result


def _validate_split_inputs(
    z: np.ndarray,
    rows: SplitRows,
    scores: np.ndarray,
    positive_mask: np.ndarray,
    valid_mask: np.ndarray,
    expected_count: int,
) -> None:
    _require(np.asarray(z).shape[0] == expected_count, "Representation row count differs from query rows")
    _require(rows.raw_query_indices.shape == (expected_count,), "Raw query indices have the wrong shape")
    _require(np.array_equal(rows.raw_query_indices, np.arange(expected_count, dtype=np.int64))
             or expected_count == VAL_QUERY_COUNT, "Training raw query order is not contiguous")
    _require(scores.ndim == 2 and scores.shape[0] == expected_count and scores.shape[1] > 0,
             "Retrieval scores have the wrong shape")
    _require(positive_mask.shape == scores.shape and valid_mask.shape == scores.shape,
             "Candidate masks have inconsistent shapes")


def _condition_center(
    margins: np.ndarray,
    conditions: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float | None]]:
    centered = np.full(len(margins), np.nan, dtype=np.float64)
    means: dict[str, float | None] = {}
    if weights is None:
        weights = np.ones(len(margins), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    _require(weights.shape == margins.shape and np.isfinite(weights).all() and np.all(weights >= 0),
             "Condition-centering weights are invalid")
    for condition in sorted(set(str(item) for item in conditions)):
        selector = (conditions == condition) & np.isfinite(margins)
        if selector.any():
            denominator = float(np.sum(weights[selector], dtype=np.float64))
            _require(denominator > 0, f"Condition has no positive centering weight: {condition}")
            mean = float(np.sum(weights[selector] * margins[selector], dtype=np.float64) / denominator)
            means[condition] = mean
            centered[selector] = margins[selector] - mean
        else:
            means[condition] = None
    return centered, means


def _profile(values: np.ndarray, routes: np.ndarray, weights: np.ndarray | None = None) -> dict[str, Any]:
    finite = np.isfinite(values)
    if weights is None:
        weights = np.ones(len(values), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    _require(weights.shape == values.shape and np.isfinite(weights).all() and np.all(weights >= 0),
             "Profile weights are invalid")
    if not finite.any():
        return {
            "profile": [None] * ROUTE_COUNT,
            "route_weight": [0.0] * ROUTE_COUNT,
            "overall_mean": None,
            "overall_std": None,
            "spread": None,
            "spread_ratio": None,
            "finite_count": 0,
        }
    profile: list[float | None] = []
    route_weight: list[float] = []
    for route in range(ROUTE_COUNT):
        selector = finite & (routes == route)
        weight = float(np.sum(weights[selector], dtype=np.float64))
        route_weight.append(weight)
        profile.append(float(np.sum(weights[selector] * values[selector], dtype=np.float64) / weight)
                       if weight > 0 else None)
    total = float(np.sum(weights[finite], dtype=np.float64))
    mean = float(np.sum(weights[finite] * values[finite], dtype=np.float64) / total)
    variance = float(np.sum(weights[finite] * (values[finite] - mean) ** 2, dtype=np.float64) / total)
    std = math.sqrt(max(variance, 0.0))
    finite_profile = np.asarray([item for item in profile if item is not None], dtype=np.float64)
    spread = float(np.max(finite_profile) - np.min(finite_profile)) if len(finite_profile) else None
    return {
        "profile": profile,
        "route_weight": route_weight,
        "overall_mean": mean,
        "overall_std": std,
        "spread": spread,
        "spread_ratio": (spread / std) if spread is not None and std > 0 else None,
        "finite_count": int(finite.sum()),
    }


def _identity_weights(identities: np.ndarray) -> np.ndarray:
    values, counts = np.unique(np.asarray(identities, dtype="U64"), return_counts=True)
    lookup = dict(zip(values.tolist(), counts.tolist(), strict=True))
    return np.asarray([1.0 / lookup[str(value)] for value in identities], dtype=np.float64)


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[order[end]] == values[order[index]]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1) + 1.0
        index = end
    return ranks


def spearman(left: Sequence[float | None], right: Sequence[float | None]) -> float | None:
    x = np.asarray([a for a, b in zip(left, right, strict=True) if a is not None and b is not None], dtype=np.float64)
    y = np.asarray([b for a, b in zip(left, right, strict=True) if a is not None and b is not None], dtype=np.float64)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    xr, yr = _rankdata(x), _rankdata(y)
    return float(np.corrcoef(xr, yr)[0, 1])


def _route_consistency(identities: np.ndarray, routes: np.ndarray) -> dict[str, Any]:
    _, inverse, counts = np.unique(identities, return_inverse=True, return_counts=True)
    repeated = int(np.count_nonzero(counts >= 2))
    repeated_counts = counts[counts >= 2]
    total_pairs = int(np.sum(repeated_counts * (repeated_counts - 1) // 2, dtype=np.int64))
    pair_keys = inverse * ROUTE_COUNT + routes.astype(np.int64)
    same_route_counts = np.bincount(pair_keys, minlength=len(counts) * ROUTE_COUNT).reshape(-1, ROUTE_COUNT)
    matching_pairs = int(np.sum(same_route_counts * (same_route_counts - 1) // 2, dtype=np.int64))
    return {
        "identities_with_repeated_queries": repeated,
        "same_identity_pair_count": total_pairs,
        "same_route_pair_count": matching_pairs,
        "same_route_pair_fraction": (matching_pairs / total_pairs) if total_pairs else None,
        "descriptive_only": True,
    }


def _split_result(
    margins: np.ndarray,
    centered_query: np.ndarray,
    centered_identity: np.ndarray,
    routes: np.ndarray,
    identities: np.ndarray,
    conditions: np.ndarray,
    target_missing: np.ndarray,
    negative_missing: np.ndarray,
) -> dict[str, Any]:
    identity_weights = _identity_weights(identities)
    query_profile = _profile(centered_query, routes)
    identity_profile = _profile(centered_identity, routes, identity_weights)
    condition_profiles: dict[str, Any] = {}
    for condition in sorted(set(conditions.tolist())):
        selector = conditions == condition
        condition_profiles[str(condition)] = {
            "query_weighted": _profile(centered_query[selector], routes[selector]),
            "identity_weighted": _profile(
                centered_identity[selector], routes[selector], identity_weights[selector]
            ),
        }
    return {
        "queries": int(len(margins)),
        "finite_margin_queries": int(np.isfinite(margins).sum()),
        "target_missing": int(target_missing.sum()),
        "negative_missing": int(negative_missing.sum()),
        "route_query_counts": np.bincount(routes, minlength=ROUTE_COUNT).astype(int).tolist(),
        "route_query_fractions": (np.bincount(routes, minlength=ROUTE_COUNT) / len(routes)).tolist(),
        "query_weighted": query_profile,
        "identity_weighted": identity_profile,
        "condition_profiles": condition_profiles,
        "same_identity_route_consistency": _route_consistency(identities, routes),
    }


def run_routeability_core(
    train_z: np.ndarray,
    val_z: np.ndarray,
    train_rows: SplitRows,
    val_rows: SplitRows,
    train_scores: np.ndarray,
    train_positive_mask: np.ndarray,
    train_valid_mask: np.ndarray,
    val_scores: np.ndarray,
    val_positive_mask: np.ndarray,
    val_valid_mask: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    train_count = len(train_rows.raw_query_indices)
    val_count = len(val_rows.raw_query_indices)
    _validate_split_inputs(train_z, train_rows, train_scores, train_positive_mask, train_valid_mask, train_count)
    _validate_split_inputs(val_z, val_rows, val_scores, val_positive_mask, val_valid_mask, val_count)
    _require(train_scores.shape[1] == val_scores.shape[1], "Train and validation candidate widths differ")
    train_z_norm, val_z_norm = normalize_rows(train_z), normalize_rows(val_z)
    with threadpool_limits(limits=KMEANS_THREADS):
        estimator = KMeans(
            n_clusters=ROUTE_COUNT,
            init="k-means++",
            n_init=1,
            max_iter=KMEANS_MAX_ITER,
            random_state=KMEANS_SEED,
            algorithm="lloyd",
        )
        train_routes = estimator.fit_predict(train_z_norm).astype(np.int8)
        val_routes = estimator.predict(val_z_norm).astype(np.int8)
    train_margins, train_target_missing, train_negative_missing = identity_margins(
        train_scores, train_positive_mask, train_valid_mask
    )
    val_margins, val_target_missing, val_negative_missing = identity_margins(
        val_scores, val_positive_mask, val_valid_mask
    )
    train_identity_weights = _identity_weights(train_rows.identities)
    val_identity_weights = _identity_weights(val_rows.identities)
    train_centered_query, train_condition_means_query = _condition_center(train_margins, train_rows.conditions)
    train_centered_identity, train_condition_means_identity = _condition_center(
        train_margins, train_rows.conditions, train_identity_weights
    )
    val_centered_query, val_condition_means_query = _condition_center(val_margins, val_rows.conditions)
    val_centered_identity, val_condition_means_identity = _condition_center(
        val_margins, val_rows.conditions, val_identity_weights
    )
    train_result = _split_result(
        train_margins, train_centered_query, train_centered_identity, train_routes,
        train_rows.identities, train_rows.conditions,
        train_target_missing, train_negative_missing,
    )
    val_result = _split_result(
        val_margins, val_centered_query, val_centered_identity, val_routes,
        val_rows.identities, val_rows.conditions,
        val_target_missing, val_negative_missing,
    )
    profile_pairs = {
        "query_weighted": spearman(train_result["query_weighted"]["profile"], val_result["query_weighted"]["profile"]),
        "identity_weighted": spearman(train_result["identity_weighted"]["profile"], val_result["identity_weighted"]["profile"]),
    }
    failures: list[str] = []
    for split_name, result in (("train", train_result), ("val", val_result)):
        if any(float(fraction) < MIN_ROUTE_FRACTION for fraction in result["route_query_fractions"]):
            failures.append(f"{split_name}:route_fraction_below_1_percent")
        for view in ("query_weighted", "identity_weighted"):
            if (result[view]["spread_ratio"] is None
                    or result[view]["overall_std"] is None
                    or result[view]["overall_std"] <= 0):
                failures.append(f"{split_name}:{view}:undefined_or_zero_spread")
            elif result[view]["spread_ratio"] < MIN_SPREAD_RATIO:
                failures.append(f"{split_name}:{view}:spread_below_0.1_std")
    for view, value in profile_pairs.items():
        if value is None or value < 0.8:
            failures.append(f"profile_spearman:{view}:below_0.8_or_undefined")
    if train_target_missing.any() or train_negative_missing.any():
        failures.append("train:undefined_identity_margin_rows")
    if val_target_missing.any() or val_negative_missing.any():
        failures.append("val:undefined_identity_margin_rows")
    report = {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_moe_routeability_diagnostic",
        "diagnostic_scope": "A12 G6 z only; descriptive routeability, not an MoE gain test",
        "test_used": False,
        "model_loaded": False,
        "forward": False,
        "optimizer": False,
        "algorithm": {
            "representation": "G6 A12 z",
            "row_l2_normalized": True,
            "k": ROUTE_COUNT,
            "seed": KMEANS_SEED,
            "n_init": 1,
            "max_iter": KMEANS_MAX_ITER,
            "algorithm": "lloyd",
            "thread_limit": KMEANS_THREADS,
            "train_n_iter": int(estimator.n_iter_),
            "train_converged_before_max_iter": bool(estimator.n_iter_ < KMEANS_MAX_ITER),
            "margin": "target-identity maximum raw candidate score minus maximum valid non-target-identity score",
            "score_semantics": "float32 raw cosine; no logit-scale multiplication",
            "condition_centering": "split-local CE-known x adduct means; descriptive control, not causal adjustment",
            "conditions": sorted(EXPECTED_CONDITIONS),
            "identity_weight": "1 / split frequency of the query's 2D identity",
        },
        "train": train_result,
        "val": val_result,
        "train_condition_center_means": {
            "query_weighted": train_condition_means_query,
            "identity_weighted": train_condition_means_identity,
        },
        "val_condition_center_means": {
            "query_weighted": val_condition_means_query,
            "identity_weighted": val_condition_means_identity,
        },
        "train_to_val_profile_spearman": profile_pairs,
        "priority_gate": {
            "fixed_rule": {
                "minimum_route_query_fraction": MIN_ROUTE_FRACTION,
                "minimum_profile_spearman": 0.8,
                "minimum_spread_over_overall_std": MIN_SPREAD_RATIO,
                "views": ["query_weighted", "identity_weighted"],
            },
            "passed": not failures,
            "failures": failures,
            "interpretation": "A pass only supports a routeability follow-up; it does not establish MoE benefit or causality.",
        },
        "route_consistency_is_descriptive": True,
    }
    raw = np.concatenate([train_rows.raw_query_indices, val_rows.raw_query_indices])
    arrays = {
        "split": np.asarray(["train"] * len(train_routes) + ["val"] * len(val_routes), dtype="U5"),
        "raw_query_indices": raw.astype(np.int64),
        "route": np.concatenate([train_routes, val_routes]).astype(np.int8),
        "identity_margin": np.concatenate([train_margins, val_margins]).astype(np.float64),
        "centered_margin": np.concatenate([train_centered_query, val_centered_query]).astype(np.float64),
        "identity_centered_margin": np.concatenate([train_centered_identity, val_centered_identity]).astype(np.float64),
        "target_missing": np.concatenate([train_target_missing, val_target_missing]).astype(bool),
        "negative_missing": np.concatenate([train_negative_missing, val_negative_missing]).astype(bool),
        "identity_2d": np.concatenate([train_rows.identities, val_rows.identities]).astype("U64"),
        "condition": np.concatenate([train_rows.conditions, val_rows.conditions]).astype("U96"),
    }
    return report, {"centers": np.asarray(estimator.cluster_centers_, dtype=np.float32), **arrays}


def _prepare_output(path: Path) -> None:
    _require(not path.exists(), f"Output directory already exists: {path}")
    path.mkdir(parents=True)


def _save_outputs(
    output: Path,
    report: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    input_records: Mapping[str, Mapping[str, Any]],
    source_records: Mapping[str, Mapping[str, Any]],
    started: float,
) -> None:
    before = {key: dict(value) for key, value in input_records.items()}
    for key, value in before.items():
        _require(_record(value["path"]) == value, f"Input changed before output write: {key}")
    np.save(output / "centers.npy", arrays["centers"], allow_pickle=False)
    np.savez(output / "per_query.npz", **{key: value for key, value in arrays.items() if key != "centers"})
    with (output / "per_query.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        columns = [
            "split", "raw_query_indices", "route", "identity_margin", "centered_margin",
            "identity_centered_margin", "target_missing", "negative_missing", "identity_2d", "condition",
        ]
        writer.writerow(columns)
        values = [arrays[column] for column in columns]
        for row in zip(*values, strict=True):
            writer.writerow(row)
    _write_json(output / "report.json", report)
    output_names = ("centers.npy", "per_query.npz", "per_query.csv", "report.json")
    output_records = {name: _record(output / name) for name in output_names}
    after: dict[str, dict[str, Any]] = {}
    for key, value in before.items():
        after[key] = _record(value["path"])
        _require(after[key] == value, f"Input changed during routeability diagnostic: {key}")
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "state": "complete",
        "test_used": False,
        "model_loaded": False,
        "forward": False,
        "optimizer": False,
        "input_records_before": before,
        "input_records_after": after,
        "output_records": output_records,
        "source_records_before": {key: dict(value) for key, value in source_records.items()},
        "source_records_after": {key: _record(value["path"]) for key, value in source_records.items()},
        "wall_seconds": time.monotonic() - started,
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }
    for key, value in receipt["source_records_before"].items():
        _require(receipt["source_records_after"][key] == value, f"G6 source changed during diagnostic: {key}")
    _write_json(output / "receipt.json", receipt)


def _load_formal_inputs(args: Any) -> FormalInputs:
    g6 = load_g6_bundle(args.g6_root)
    candidates = load_audited_candidates(
        args.candidate_metadata, args.candidate_receipt, args.candidate_verification,
        expected_queries=TRAIN_QUERY_COUNT, expected_width=MEASUREMENT_WIDTH,
    )
    _require(candidates.raw_query_indices.shape == g6.train_rows.raw_query_indices.shape,
             "D33 candidate query count differs from G6 train")
    _require(np.array_equal(candidates.raw_query_indices, g6.train_rows.raw_query_indices),
             "D33 candidate raw-query order differs from G6 train")
    for query, row in enumerate(candidates.query_target_rows):
        _require(candidates.target_identity_2d[int(row)] == str(g6.train_rows.identities[query]),
                 f"D33 target identity differs from G6 train at raw query {query}")
    measurement = load_d33_measurement(
        args.measurement_dir, candidates, expected_queries=TRAIN_QUERY_COUNT,
        expected_width=MEASUREMENT_WIDTH, require_molecule_bank=False,
        expected_checkpoint_sha256=g6.checkpoint_sha256,
    )
    train_positive = _rebuild_candidate_identity_mask(candidates)
    _require(np.array_equal(train_positive, candidates.positive_mask[candidates.query_target_rows]),
             "D33 positive identity mask is not the audited 2D mask")
    train_valid = np.asarray(measurement.prediction_mask, dtype=bool)
    train_scores = np.asarray(measurement.scores)
    val = load_validation_bundle(
        args.validation_metadata, args.validation_scores, g6.val_rows.raw_query_indices, g6.val_rows.identities
    )
    input_records: dict[str, Mapping[str, Any]] = dict(g6.input_records)
    input_records.update({
        "candidate_metadata": candidates.metadata_record,
        "candidate_receipt": candidates.receipt_record,
        "candidate_verification": candidates.verification_record,
        "measurement": _observed_record(measurement.measurement_record),
        "measurement_scores": _observed_record(measurement.artifact_records["candidate_scores"]),
        "measurement_prediction_mask": _observed_record(measurement.artifact_records["candidate_predicted"]),
        "measurement_query_binding": _observed_record(measurement.artifact_records["query_binding"]),
        "measurement_query_encoded": _observed_record(measurement.artifact_records["query_encoded"]),
        "validation_metadata": val.metadata_record,
        "validation_scores": val.score_record,
    })
    source_records = dict(g6.source_records)
    local_sources = {
        "routeability_module": Path(__file__).resolve(),
        "routeability_cli": Path(__file__).resolve().parents[2] / "diagnose_moe_routeability.py",
        "candidate_measurement_loader": Path(__file__).resolve().parent / "negative_sampling_diagnostic.py",
    }
    for name, source_path in local_sources.items():
        source_records[name] = _record(source_path)
    return FormalInputs(
        g6=g6,
        train_scores=train_scores,
        train_positive=train_positive,
        train_valid=train_valid,
        val=val,
        input_records=input_records,
        source_records=source_records,
    )


def _assert_records_unchanged(records: Mapping[str, Mapping[str, Any]], *, label: str) -> None:
    for key, value in records.items():
        _require(_record(value["path"]) == dict(value), f"{label} changed while being read: {key}")


def preflight_formal(args: Any) -> dict[str, Any]:
    """Bind every formal input without fitting KMeans or writing an output."""

    inputs = _load_formal_inputs(args)
    _assert_records_unchanged(inputs.input_records, label="Formal input")
    _assert_records_unchanged(inputs.source_records, label="Diagnostic/source input")
    return {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_moe_routeability_input_preflight",
        "test_used": False,
        "model_loaded": False,
        "forward": False,
        "optimizer": False,
        "train_queries": int(len(inputs.g6.train_rows.raw_query_indices)),
        "val_queries": int(len(inputs.g6.val_rows.raw_query_indices)),
        "checkpoint_sha256": inputs.g6.checkpoint_sha256,
        "score_semantics": "float32 raw cosine; validation padding normalized to NaN after finite-source check",
        "input_records": {key: dict(value) for key, value in inputs.input_records.items()},
        "source_records": {key: dict(value) for key, value in inputs.source_records.items()},
        "diagnostic_fit_executed": False,
    }


def run_formal(args: Any) -> Path:
    output = Path(args.output).expanduser().resolve()
    _require(not output.exists(), f"Output directory already exists: {output}")
    started = time.monotonic()
    inputs = _load_formal_inputs(args)
    report, arrays = run_routeability_core(
        inputs.g6.train_z, inputs.g6.val_z, inputs.g6.train_rows, inputs.g6.val_rows,
        inputs.train_scores, inputs.train_positive, inputs.train_valid,
        inputs.val.scores, inputs.val.positive_mask, inputs.val.candidate_indices >= 0,
    )
    report = dict(report)
    report["checkpoint_sha256"] = inputs.g6.checkpoint_sha256
    report["input_records"] = {key: dict(value) for key, value in inputs.input_records.items()}
    _prepare_output(output)
    _save_outputs(output, report, arrays, inputs.input_records, inputs.source_records, started)
    return output
