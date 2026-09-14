"""CPU-only, provenance-bound diagnostics for the A27/A28 negative samplers.

This module reads an already completed D33 score measurement and the audited
training-candidate metadata.  It never runs a model forward, reads validation
or test data, or changes a training sampler.  N1 uses the whole natural
Mass/2D-identity pool with the fixed SimANS Gaussian log-weight.  N2 is only a
support diagnostic for the positive-negative ReLU relation; it deliberately
does not invent a transitional-pool size or a zero-support fallback.

The formal CLI requires the complete 194119-query source.  Array-level entry
points remain useful for small synthetic tests and do not acquire formal
provenance by themselves.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import resource
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TRAIN_QUERY_COUNT = 194119
MEASUREMENT_WIDTH = 256
NEGATIVE_BUDGET = 16
SEED = 42
EPOCH = 22
N1_LOG_WEIGHT_COEFFICIENT = -0.5
N1_SCHEMA_VERSION = 2
N2_SCHEMA_VERSION = 1
_SHA256_LENGTH = 64


class DiagnosticInputError(ValueError):
    """Raised before analysis when a provenance or shape binding is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DiagnosticInputError(message)


def sha256_file(path: str | Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Hash a file without loading it into memory."""

    resolved = Path(path).expanduser().resolve()
    _require(resolved.is_file(), f"Missing input file: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: str | Path, *, hash_file: bool = True) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    _require(resolved.is_file(), f"Missing input file: {resolved}")
    record: dict[str, Any] = {"path": str(resolved), "bytes": resolved.stat().st_size}
    if hash_file:
        record["sha256"] = sha256_file(resolved)
    return record


def _stable_json(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    before = _file_record(resolved)
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DiagnosticInputError(f"Cannot read JSON input: {resolved}") from error
    after = _file_record(resolved)
    _require(before == after, f"JSON input changed while being read: {resolved}")
    _require(isinstance(value, dict), f"JSON input must be an object: {resolved}")
    return value, after


def _sha(value: Any, name: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == _SHA256_LENGTH
        and all(char in "0123456789abcdef" for char in value),
        f"{name} must be a lowercase SHA-256 digest",
    )
    return value


def _dtype(value: Any, name: str) -> np.dtype[Any]:
    try:
        result = np.dtype(value)
    except (TypeError, ValueError) as error:
        raise DiagnosticInputError(f"{name} has an invalid NumPy dtype: {value!r}") from error
    return result


def _shape(value: Any, name: str) -> tuple[int, ...]:
    _require(
        isinstance(value, (list, tuple))
        and all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in value),
        f"{name} must be a non-negative integer shape",
    )
    return tuple(int(item) for item in value)


def _json_finite(value: Any) -> Any:
    """Convert NumPy values and NaN/inf into strict-JSON-safe values."""

    if isinstance(value, Mapping):
        return {str(key): _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_finite(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _logsumexp(values: np.ndarray) -> np.longdouble:
    values = np.asarray(values, dtype=np.longdouble)
    _require(values.ndim == 1 and values.size > 0, "logsumexp requires a non-empty vector")
    maximum = np.max(values)
    _require(np.isfinite(maximum), "logsumexp received non-finite values")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        shifted = np.exp(values - maximum)
        total = np.sum(shifted, dtype=np.longdouble)
    _require(np.isfinite(total) and total > 0, "logsumexp normalization is invalid")
    return np.longdouble(maximum) + np.log(total)


def _log_mean_exp(values: np.ndarray) -> np.longdouble:
    values = np.asarray(values, dtype=np.longdouble)
    _require(values.ndim == 1 and values.size > 0, "logmeanexp requires a non-empty vector")
    if values.size == 1:
        return np.longdouble(values[0])
    return _logsumexp(values) - np.log(np.longdouble(values.size))


def _log_mean_exp_float64(values: np.ndarray) -> np.float64:
    """Stable identity aggregation with the production score dtype contract.

    D33 candidate scores are NumPy ``float32``.  The production score-pool
    builder widens each score to ``float64`` before multiplying by its scalar
    scale and reducing an identity group.  N1 keeps that distinction explicit
    instead of silently using platform ``longdouble`` arithmetic.
    """

    values64 = np.asarray(values, dtype=np.float64)
    _require(values64.ndim == 1 and values64.size > 0, "float64 logmeanexp requires a non-empty vector")
    maximum = np.max(values64)
    _require(np.isfinite(maximum), "float64 logmeanexp received non-finite values")
    if values64.size == 1:
        return np.float64(maximum)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        shifted = np.exp(values64 - maximum)
        total = np.sum(shifted, dtype=np.float64)
    _require(np.isfinite(total) and total > 0, "float64 logmeanexp normalization is invalid")
    return np.float64(maximum + np.log(total / np.float64(values64.size)))


def _stable_digest(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class CandidateBundle:
    """Audited natural candidate metadata, loaded without dataset/test reads."""

    metadata_path: str
    receipt_path: str
    verification_path: str
    metadata_record: Mapping[str, Any]
    receipt_record: Mapping[str, Any]
    verification_record: Mapping[str, Any]
    metadata: Mapping[str, Any]
    query_target_rows: np.ndarray
    raw_query_indices: np.ndarray
    candidate_indices: np.ndarray
    source_positions: np.ndarray
    positive_mask: np.ndarray
    target_identity_2d: tuple[str, ...]
    target_smiles: tuple[str, ...]
    mol_identity_2d: tuple[str, ...]
    mol_smiles: tuple[str, ...]
    _pair_identity_cache: OrderedDict[int, dict[tuple[int, int], str]] = field(
        default_factory=OrderedDict,
        init=False,
        repr=False,
        compare=False,
    )

    def __len__(self) -> int:
        return int(len(self.raw_query_indices))

    @property
    def target_row_count(self) -> int:
        return int(self.candidate_indices.shape[0])

    @property
    def width(self) -> int:
        return int(self.candidate_indices.shape[1])

    def row_groups(self, target_row: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """Return source-column groups in original candidate order."""

        row = int(target_row)
        _require(0 <= row < self.target_row_count, f"Target row is outside metadata: {row}")
        groups: dict[str, list[int]] = {}
        for column, molecule in enumerate(self.candidate_indices[row].tolist()):
            if int(molecule) < 0:
                continue
            identity = self.mol_identity_2d[int(molecule)]
            groups.setdefault(identity, []).append(column)
        return tuple((identity, tuple(columns)) for identity, columns in groups.items())

    def legal_positive_columns(self, target_row: int) -> tuple[int, ...]:
        row = int(target_row)
        target_smiles = self.target_smiles[row]
        columns = [
            column
            for column, (molecule, positive) in enumerate(
                zip(self.candidate_indices[row], self.positive_mask[row], strict=True)
            )
            if int(molecule) >= 0
            and bool(positive)
            and self.mol_smiles[int(molecule)] == target_smiles
        ]
        return tuple(
            sorted(columns, key=lambda column: (int(self.source_positions[row, column]), column))
        )

    def pair_identity(self, target_row: int, molecule: int, source_position: int) -> str | None:
        row = int(target_row)
        lookup = self._pair_identity_cache.get(row)
        if lookup is None:
            lookup = {
                (int(candidate), int(position)): self.mol_identity_2d[int(candidate)]
                for candidate, position in zip(
                    self.candidate_indices[row], self.source_positions[row], strict=True
                )
                if int(candidate) >= 0 and int(position) >= 0
            }
            if len(self._pair_identity_cache) >= 512:
                self._pair_identity_cache.popitem(last=False)
            self._pair_identity_cache[row] = lookup
        else:
            self._pair_identity_cache.move_to_end(row)
        return lookup.get((int(molecule), int(source_position)))


def _load_pickle(path: Path) -> tuple[Any, dict[str, Any]]:
    record = _file_record(path)
    try:
        with path.open("rb") as handle:
            value = pickle.load(handle)
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError) as error:
        raise DiagnosticInputError(f"Cannot load candidate metadata: {path}") from error
    after = _file_record(path)
    _require(record == after, f"Candidate metadata changed while being read: {path}")
    return value, record


def _validate_candidate_arrays(
    metadata: Mapping[str, Any],
    *,
    expected_queries: int,
    expected_width: int,
) -> dict[str, Any]:
    required = {
        "candidate_indices",
        "source_positions",
        "positive_mask",
        "query_target_rows",
        "raw_query_indices",
        "target_identity_2d",
        "target_smiles",
        "mol_identity_2d",
        "mol_smiles",
    }
    _require(required <= set(metadata), "Candidate metadata lacks required identity/source fields")
    candidate_indices = np.asarray(metadata["candidate_indices"])
    source_positions = np.asarray(metadata["source_positions"])
    positive_mask = np.asarray(metadata["positive_mask"])
    query_target_rows = np.asarray(metadata["query_target_rows"])
    raw_query_indices = np.asarray(metadata["raw_query_indices"])
    _require(
        candidate_indices.ndim == 2
        and candidate_indices.shape[1] == expected_width
        and source_positions.shape == candidate_indices.shape
        and positive_mask.shape == candidate_indices.shape,
        "Candidate arrays do not have the fixed target-row/256-column shape",
    )
    _require(
        candidate_indices.dtype.kind in "iu"
        and source_positions.dtype.kind in "iu"
        and positive_mask.dtype == np.bool_,
        "Candidate arrays have invalid dtypes",
    )
    _require(
        query_target_rows.ndim == 1
        and raw_query_indices.ndim == 1
        and len(query_target_rows) == expected_queries
        and len(raw_query_indices) == expected_queries
        and raw_query_indices.dtype.kind in "iu"
        and query_target_rows.dtype.kind in "iu"
        and np.array_equal(raw_query_indices, np.arange(expected_queries, dtype=raw_query_indices.dtype)),
        "raw_query_indices must cover every training query exactly once in order",
    )
    target_rows = int(candidate_indices.shape[0])
    _require(target_rows > 0, "Candidate metadata contains no target rows")
    _require(
        query_target_rows.min() >= 0 and query_target_rows.max() < target_rows,
        "query_target_rows contains an out-of-range target row",
    )
    target_identity = tuple(str(value) for value in metadata["target_identity_2d"])
    target_smiles = tuple(str(value) for value in metadata["target_smiles"])
    mol_identity = tuple(str(value) for value in metadata["mol_identity_2d"])
    mol_smiles = tuple(str(value) for value in metadata["mol_smiles"])
    _require(len(target_identity) == target_rows and len(target_smiles) == target_rows,
             "Target identity/SMILES inventories do not match target rows")
    _require(len(mol_identity) == len(mol_smiles) and len(mol_identity) > 0,
             "Molecule identity/SMILES inventories are incomplete")
    _require(np.all(candidate_indices >= -1), "candidate_indices contains an invalid negative value")
    for row in range(target_rows):
        valid = candidate_indices[row] >= 0
        _require(valid.any(), f"Target row {row} has no natural candidate")
        padding = np.flatnonzero(~valid)
        if len(padding):
            start = int(padding[0])
            _require(not valid[start:].any(), f"Candidate padding is not trailing at target row {row}")
            _require(np.all(source_positions[row, start:] == -1)
                     and not positive_mask[row, start:].any(),
                     f"Candidate padding binding is invalid at target row {row}")
        valid_positions = np.asarray(source_positions[row, valid], dtype=np.int64)
        _require(
            np.all(valid_positions >= 0)
            and np.all(np.diff(valid_positions) > 0),
            f"Source positions are not strictly ordered at target row {row}",
        )
        valid_ids = candidate_indices[row, valid]
        _require(int(valid_ids.max()) < len(mol_identity),
                 f"Target row {row} references an unknown molecule")
        expected_positive = np.asarray(
            [mol_identity[int(molecule)] == target_identity[row] for molecule in valid_ids],
            dtype=np.bool_,
        )
        _require(
            np.array_equal(positive_mask[row, valid], expected_positive),
            f"Positive mask does not match the audited 2D identity at target row {row}",
        )
    return {
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "query_target_rows": query_target_rows,
        "raw_query_indices": raw_query_indices,
        "target_identity_2d": target_identity,
        "target_smiles": target_smiles,
        "mol_identity_2d": mol_identity,
        "mol_smiles": mol_smiles,
    }


def load_audited_candidates(
    metadata_path: str | Path,
    receipt_path: str | Path,
    verification_path: str | Path,
    *,
    expected_queries: int = TRAIN_QUERY_COUNT,
    expected_width: int = MEASUREMENT_WIDTH,
) -> CandidateBundle:
    """Load only train candidate artifacts; this function never opens test data."""

    metadata_resolved = Path(metadata_path).expanduser().resolve()
    receipt_resolved = Path(receipt_path).expanduser().resolve()
    verification_resolved = Path(verification_path).expanduser().resolve()
    receipt, receipt_record = _stable_json(receipt_resolved)
    verification, verification_record = _stable_json(verification_resolved)
    _require(receipt.get("state") == "complete", "Candidate receipt is not complete")
    _require(receipt.get("forcing") is False, "Candidate receipt permits forcing")
    _require(receipt.get("training_started") is False and receipt.get("model_inference") is False,
             "Candidate receipt is not a pre-training natural-pool audit")
    _require(verification.get("state") == "verified", "Candidate verification is not complete")
    _require(verification.get("metadata_sha256") == receipt.get("metadata_sha256"),
             "Candidate receipt and verification metadata SHA differ")
    _require(verification.get("positive_mask_matches_identity_and_exact_source_target") is True,
             "Candidate verification lacks exact-source positive-mask evidence")
    _require(verification.get("candidate_source_order_and_graph_exclusions_match") is True,
             "Candidate verification lacks source-order/graph-exclusion evidence")
    _require(verification.get("heldout_labels_in_training_metadata") is False,
             "Candidate verification includes heldout labels")
    metadata, metadata_record = _load_pickle(metadata_resolved)
    _require(isinstance(metadata, Mapping), "Candidate metadata pickle must contain a mapping")
    _require(metadata_record["sha256"] == _sha(receipt.get("metadata_sha256"), "metadata_sha256"),
             "Candidate metadata SHA differs from the audited receipt")
    _require(metadata_record["bytes"] == int(receipt.get("metadata_bytes", -1)),
             "Candidate metadata byte count differs from the audited receipt")
    arrays = _validate_candidate_arrays(
        metadata, expected_queries=expected_queries, expected_width=expected_width
    )
    statistics = receipt.get("statistics")
    if isinstance(statistics, Mapping):
        _require(statistics.get("queries") == expected_queries,
                 "Candidate receipt query count differs from the complete train split")
        _require(statistics.get("target_smiles") == arrays["candidate_indices"].shape[0],
                 "Candidate receipt target-row count differs from metadata")
    return CandidateBundle(
        metadata_path=str(metadata_resolved),
        receipt_path=str(receipt_resolved),
        verification_path=str(verification_resolved),
        metadata_record=metadata_record,
        receipt_record=receipt_record,
        verification_record=verification_record,
        metadata=metadata,
        **arrays,
    )


@dataclass(frozen=True)
class MeasurementBundle:
    """Read-only memmaps and bindings from the D33 measurement directory."""

    measurement_dir: str
    measurement_record: Mapping[str, Any]
    artifact_records: Mapping[str, Mapping[str, Any]]
    scores: np.memmap
    prediction_mask: np.memmap
    query_binding: np.memmap
    score_shape: tuple[int, int]
    score_dtype: str
    molecule_artifact: Mapping[str, Any]


def _artifact_path(root: Path, spec: Mapping[str, Any], name: str) -> Path:
    raw_path = spec.get("path")
    _require(isinstance(raw_path, str) and raw_path, f"Measurement artifact {name} has no path")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _validate_artifact_spec(root: Path, name: str, spec: Mapping[str, Any], *, verify_sha: bool) -> tuple[Path, dict[str, Any]]:
    _require(isinstance(spec, Mapping), f"Measurement artifact {name} is not a mapping")
    path = _artifact_path(root, spec, name)
    record = _file_record(path, hash_file=verify_sha)
    _require(record["bytes"] == int(spec.get("bytes", -1)),
             f"Measurement artifact {name} byte count differs from receipt")
    if verify_sha:
        _require(record["sha256"] == _sha(spec.get("sha256"), f"{name}.sha256"),
                 f"Measurement artifact {name} SHA differs from receipt")
    return path, {"expected": dict(spec), "observed": record}


def _open_memmap(path: Path, spec: Mapping[str, Any], name: str) -> np.memmap:
    dtype = _dtype(spec.get("dtype"), f"{name}.dtype")
    shape = _shape(spec.get("shape"), f"{name}.shape")
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    _require(path.stat().st_size == expected_bytes,
             f"{name} byte count does not match dtype and shape")
    try:
        return np.memmap(path, mode="r", dtype=dtype, shape=shape, order="C")
    except (OSError, ValueError) as error:
        raise DiagnosticInputError(f"Cannot map measurement artifact {name}: {path}") from error


def _validate_measurement_rows(
    scores: np.memmap,
    prediction_mask: np.memmap,
    valid_mask: np.ndarray,
    *,
    chunk_rows: int = 4096,
) -> None:
    for start in range(0, scores.shape[0], chunk_rows):
        end = min(start + chunk_rows, scores.shape[0])
        score_block = np.asarray(scores[start:end])
        predicted_block = np.asarray(prediction_mask[start:end])
        valid_block = valid_mask[start:end]
        _require(np.array_equal(predicted_block, valid_block),
                 f"Prediction mask differs from natural candidate validity at rows {start}:{end}")
        _require(np.isfinite(score_block[valid_block]).all(),
                 f"Candidate scores contain a non-finite valid value at rows {start}:{end}")
        _require(np.isnan(score_block[~valid_block]).all(),
                 f"Candidate padding scores are not NaN at rows {start}:{end}")


def load_d33_measurement(
    measurement_dir: str | Path,
    candidates: CandidateBundle,
    *,
    expected_queries: int = TRAIN_QUERY_COUNT,
    expected_width: int = MEASUREMENT_WIDTH,
    require_molecule_bank: bool = False,
    expected_checkpoint_sha256: str | None = None,
) -> MeasurementBundle:
    """Load and bind D33 scores without re-encoding or loading a model."""

    root = Path(measurement_dir).expanduser().resolve()
    measurement, measurement_record = _stable_json(root / "measurement.json")
    _require(measurement.get("state") == "complete_train_candidate_refresh_measurement",
             "D33 measurement is not the complete train candidate-refresh schema")
    _require(measurement.get("measurement_complete") is True,
             "D33 measurement is not marked complete")
    artifacts = measurement.get("artifacts")
    _require(isinstance(artifacts, Mapping), "D33 measurement lacks artifact records")
    _require(measurement.get("counts", {}).get("queries_seen") == expected_queries,
             "D33 measurement does not cover the complete train split")
    model = measurement.get("model")
    _require(isinstance(model, Mapping), "D33 measurement lacks frozen model provenance")
    measurement_checkpoint_sha = _sha(model.get("checkpoint_sha256"), "measurement.model.checkpoint_sha256")
    if expected_checkpoint_sha256 is not None:
        _require(measurement_checkpoint_sha == _sha(expected_checkpoint_sha256, "expected_checkpoint_sha256"),
                 "D33 measurement checkpoint SHA differs from the supplied checkpoint")
    input_binding = measurement.get("input_binding")
    _require(isinstance(input_binding, Mapping), "D33 measurement lacks input SHA binding")
    binding_before = input_binding.get("before")
    binding_after = input_binding.get("after")
    _require(isinstance(binding_before, Mapping) and isinstance(binding_after, Mapping)
             and input_binding.get("stable") is True,
             "D33 measurement input SHA binding is incomplete")
    for binding_name, record in (
        ("candidate_metadata", candidates.metadata_record),
        ("candidate_receipt", candidates.receipt_record),
        ("candidate_verification", candidates.verification_record),
    ):
        actual_sha = _sha(record.get("sha256"), f"{binding_name}.sha256")
        _require(binding_before.get(binding_name) == actual_sha
                 and binding_after.get(binding_name) == actual_sha,
                 f"D33 measurement {binding_name} SHA differs from audited candidate input")
    _require(binding_before.get("checkpoint") == measurement_checkpoint_sha
             and binding_after.get("checkpoint") == measurement_checkpoint_sha,
             "D33 measurement checkpoint input binding differs from model provenance")
    score_spec = artifacts.get("candidate_scores")
    mask_spec = artifacts.get("candidate_predicted")
    binding_spec = artifacts.get("query_binding")
    _require(isinstance(binding_spec, Mapping) and isinstance(binding_spec.get("binary"), Mapping),
             "D33 measurement lacks binary query binding")
    score_path, score_record = _validate_artifact_spec(root, "candidate_scores", score_spec, verify_sha=True)
    mask_path, mask_record = _validate_artifact_spec(root, "candidate_predicted", mask_spec, verify_sha=True)
    binding_path, binding_record = _validate_artifact_spec(
        root, "query_binding", binding_spec["binary"], verify_sha=True
    )
    score_dtype = _dtype(score_spec.get("dtype"), "candidate_scores.dtype")
    mask_dtype = _dtype(mask_spec.get("dtype"), "candidate_predicted.dtype")
    binding_dtype = _dtype(binding_spec["binary"].get("dtype"), "query_binding.dtype")
    _require(score_dtype == np.dtype("<f4") and mask_dtype == np.dtype("|b1")
             and binding_dtype == np.dtype("<i8"), "D33 artifact dtypes differ from the fixed schema")
    score_shape = _shape(score_spec.get("shape"), "candidate_scores.shape")
    _require(score_shape == (expected_queries, expected_width),
             "D33 score shape differs from (194119,256)")
    _require(_shape(mask_spec.get("shape"), "candidate_predicted.shape") == score_shape,
             "D33 score and prediction-mask shapes differ")
    _require(_shape(binding_spec["binary"].get("shape"), "query_binding.shape") == (expected_queries, 2),
             "D33 query binding shape differs from (194119,2)")
    scores = _open_memmap(score_path, score_spec, "candidate_scores")
    prediction_mask = _open_memmap(mask_path, mask_spec, "candidate_predicted")
    query_binding = _open_memmap(binding_path, binding_spec["binary"], "query_binding")
    binding_json_path = Path(binding_spec.get("receipt", root / "query_binding.json"))
    if not binding_json_path.is_absolute():
        binding_json_path = root / binding_json_path
    binding_json, binding_json_record = _stable_json(binding_json_path)
    _require(binding_json.get("schema_version") == 1 and binding_json.get("count") == expected_queries,
             "D33 query binding receipt is not the fixed schema")
    _require(binding_json.get("artifact", {}).get("sha256") == binding_record["observed"]["sha256"],
             "D33 query binding receipt differs from its binary")
    raw = np.asarray(query_binding[:, 0], dtype=np.int64)
    rows = np.asarray(query_binding[:, 1], dtype=np.int64)
    _require(np.array_equal(raw, candidates.raw_query_indices.astype(np.int64)),
             "D33 query binding raw_query_indices differ from candidate metadata")
    _require(np.array_equal(rows, candidates.query_target_rows.astype(np.int64)),
             "D33 query binding target rows differ from candidate metadata")
    valid_mask = candidates.candidate_indices[candidates.query_target_rows] >= 0
    _validate_measurement_rows(scores, prediction_mask, valid_mask)
    encoded_spec = artifacts.get("query_encoded")
    encoded_path, encoded_record = _validate_artifact_spec(
        root, "query_encoded", encoded_spec, verify_sha=True
    )
    encoded_dtype = _dtype(encoded_spec.get("dtype"), "query_encoded.dtype")
    encoded_shape = _shape(encoded_spec.get("shape"), "query_encoded.shape")
    _require(encoded_dtype == np.dtype("|b1") and encoded_shape == (expected_queries,),
             "D33 query_encoded schema differs from the fixed train schema")
    encoded = _open_memmap(encoded_path, encoded_spec, "query_encoded")
    for start in range(0, expected_queries, 65536):
        _require(np.asarray(encoded[start:min(start + 65536, expected_queries)]).all(),
                 "D33 measurement includes a query without an encoded score")
    molecule_spec = artifacts.get("molecule_bank")
    _require(isinstance(molecule_spec, Mapping), "D33 measurement lacks molecule bank metadata")
    molecule_path, molecule_record = _validate_artifact_spec(
        root, "molecule_bank", molecule_spec, verify_sha=require_molecule_bank
    )
    _require(molecule_path.stat().st_size == int(molecule_spec.get("bytes", -1)),
             "D33 molecule bank byte count changed")
    records = {
        "measurement": measurement_record,
        "candidate_scores": score_record,
        "candidate_predicted": mask_record,
        "query_binding": binding_record,
        "query_binding_receipt": binding_json_record,
        "query_encoded": encoded_record,
        "molecule_bank": molecule_record,
    }
    return MeasurementBundle(
        measurement_dir=str(root),
        measurement_record=measurement_record,
        artifact_records=records,
        scores=scores,
        prediction_mask=prediction_mask,
        query_binding=query_binding,
        score_shape=score_shape,
        score_dtype=score_dtype.str,
        molecule_artifact={"path": str(molecule_path), "spec": dict(molecule_spec)},
    )


def load_checkpoint_logit_scale(checkpoint_path: str | Path) -> dict[str, Any]:
    """Read only ``logit_scale`` from a CPU checkpoint; no model is constructed."""

    path = Path(checkpoint_path).expanduser().resolve()
    before = _file_record(path)
    try:
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise DiagnosticInputError(f"Cannot load CPU checkpoint for logit_scale: {path}") from error
    after = _file_record(path)
    _require(before == after, f"Checkpoint changed while being read: {path}")
    mapping = checkpoint if isinstance(checkpoint, Mapping) else {}
    state = mapping.get("state_dict", mapping) if isinstance(mapping, Mapping) else {}
    candidates: list[tuple[str, Any]] = []
    if isinstance(state, Mapping):
        for key, value in state.items():
            normalized = str(key).removeprefix("module.")
            if normalized == "logit_scale" or normalized.endswith(".logit_scale"):
                candidates.append((str(key), value))
    _require(len(candidates) == 1, "Checkpoint must expose exactly one logit_scale tensor")
    key, value = candidates[0]
    if hasattr(value, "detach"):
        raw_tensor = value.detach().to(device="cpu")
    else:
        try:
            raw_tensor = torch.as_tensor(value, device="cpu")
        except (TypeError, ValueError, RuntimeError) as error:
            raise DiagnosticInputError("Checkpoint logit_scale is not tensor-like") from error
    _require(raw_tensor.numel() == 1, "Checkpoint logit_scale must be scalar")
    _require(raw_tensor.is_floating_point(), "Checkpoint logit_scale must use a floating dtype")
    raw_scalar = raw_tensor.reshape(())
    # The model getter and the independent score-pool audit both evaluate the
    # parameter as a CPU float32 tensor before exp().clamp(max=100).  Keeping
    # this as a tensor operation avoids Python-double rounding/overflow and
    # records the original checkpoint dtype separately for provenance.
    scale_input = raw_scalar.to(dtype=torch.float32)
    _require(bool(torch.isfinite(scale_input)), "Checkpoint logit_scale is non-finite")
    scale_tensor = torch.exp(scale_input).clamp(max=100.0)
    _require(bool(torch.isfinite(scale_tensor)) and float(scale_tensor) > 0,
             "Checkpoint logit scale is invalid")
    raw = float(raw_scalar.item())
    scale = float(scale_tensor.item())
    return {
        "checkpoint": before,
        "key": key,
        "raw_logit_scale": raw,
        "raw_logit_scale_dtype": str(raw_scalar.dtype),
        "scale_input_dtype": str(scale_input.dtype),
        "score_scale": scale,
    }


@dataclass(frozen=True)
class SampleReference:
    """A sampled identity set bound to every raw query."""

    label: str
    artifact_record: Mapping[str, Any]
    receipt_record: Mapping[str, Any] | None
    identities: tuple[frozenset[str], ...]
    molecule_indices: np.ndarray | None = None
    source_positions: np.ndarray | None = None
    source_policy: str | None = None
    replay_binding: Mapping[str, Any] | None = None
    receipt_payload: Mapping[str, Any] | None = None

    @property
    def reconstructed(self) -> bool:
        """Whether this is a derived comparison rather than an audited artifact."""

        return self.label.endswith("_reconstruction") or self.artifact_record.get("path") == "<reconstructed>"

    @property
    def audited(self) -> bool:
        """Whether a receipt or a production replay binds this sample."""

        return not self.reconstructed and (
            self.receipt_record is not None or self.source_policy is not None
        )


def _sample_array(npz: Mapping[str, Any], names: Sequence[str], label: str) -> np.ndarray:
    for name in names:
        if name in npz:
            return np.asarray(npz[name])
    raise DiagnosticInputError(f"{label} sample is missing one of: {', '.join(names)}")


def _validate_sample_receipt_schedule(
    receipt: Mapping[str, Any] | None,
    *,
    label: str,
    expected_seed: int | None,
    expected_epoch: int | None,
) -> None:
    """Require an explicit sampler seed/epoch when a CLI sample is compared."""

    _require(
        (expected_seed is None) == (expected_epoch is None),
        "expected_seed and expected_epoch must be supplied together",
    )
    if expected_seed is None:
        return
    _require(receipt is not None, f"{label} sample schedule requires a receipt")
    _require(
        isinstance(expected_seed, int) and not isinstance(expected_seed, bool)
        and isinstance(expected_epoch, int) and not isinstance(expected_epoch, bool),
        "expected sample seed/epoch must be integers",
    )
    mappings: list[Mapping[str, Any]] = [receipt]
    nested = receipt.get("pool_receipt")
    if isinstance(nested, Mapping):
        mappings.append(nested)
    schedule_bindings: list[tuple[int, int]] = []
    for binding in mappings:
        has_seed = "seed" in binding
        has_epoch = "epoch" in binding
        if has_seed or has_epoch:
            _require(
                has_seed and has_epoch,
                f"{label} sample receipt must record both seed and epoch",
            )
            seed = binding["seed"]
            epoch = binding["epoch"]
            _require(
                isinstance(seed, (int, np.integer)) and not isinstance(seed, (bool, np.bool_))
                and isinstance(epoch, (int, np.integer)) and not isinstance(epoch, (bool, np.bool_)),
                f"{label} sample receipt seed/epoch must be integers",
            )
            schedule_bindings.append((int(seed), int(epoch)))
        has_start = "applicable_epoch_start" in binding
        has_end = "applicable_epoch_end" in binding
        if has_start or has_end:
            _require(
                has_start and has_end,
                f"{label} sample receipt must record both applicable epoch bounds",
            )
            start = binding["applicable_epoch_start"]
            end = binding["applicable_epoch_end"]
            _require(
                isinstance(start, (int, np.integer)) and not isinstance(start, (bool, np.bool_))
                and isinstance(end, (int, np.integer)) and not isinstance(end, (bool, np.bool_)),
                f"{label} sample receipt applicable epoch bounds must be integers",
            )
            _require(
                int(start) <= expected_epoch <= int(end),
                f"{label} sample epoch is outside its receipt applicable interval",
            )
    _require(
        schedule_bindings,
        f"{label} sample receipt lacks explicit seed/epoch binding",
    )
    _require(
        all(seed == expected_seed and epoch == expected_epoch for seed, epoch in schedule_bindings),
        f"{label} sample receipt seed/epoch differs from the requested diagnostic replay",
    )


def load_sample_reference(
    path: str | Path,
    candidates: CandidateBundle,
    *,
    label: str,
    receipt_path: str | Path | None = None,
    expected_budget: int = NEGATIVE_BUDGET,
    expected_measurement_sha256: str | None = None,
    expected_seed: int | None = None,
    expected_epoch: int | None = None,
) -> SampleReference:
    """Load a sample NPZ and bind every molecule/source pair to the pool.

    Besides the explicit ``molecule_indices``/``source_positions`` schema,
    this accepts the existing engineering audit's ``records[...,2]`` schema.
    When a measurement SHA is supplied, the receipt must bind the sample to
    that exact D33 measurement; this is required for an A22 comparison.  When
    ``expected_seed``/``expected_epoch`` are supplied, the receipt must also
    record that exact sampler schedule and any declared applicable interval
    must contain the requested epoch.
    """

    resolved = Path(path).expanduser().resolve()
    artifact_record = _file_record(resolved)
    try:
        with np.load(resolved, allow_pickle=False) as npz:
            raw = _sample_array(npz, ("raw_query_indices", "raw_queries"), label)
            if "records" in npz:
                records = np.asarray(npz["records"])
                _require(
                    records.ndim == 3 and records.shape[2] == 2,
                    f"{label} records must have shape (queries,budget,2)",
                )
                molecules = records[:, :, 0]
                positions = records[:, :, 1]
            else:
                molecules = _sample_array(npz, ("molecule_indices", "sampled_molecule_indices"), label)
                positions = _sample_array(npz, ("source_positions", "sampled_source_positions"), label)
            counts = np.asarray(npz["counts"]) if "counts" in npz else None
            target_rows = np.asarray(npz["query_target_rows"]) if "query_target_rows" in npz else None
            identities_array = np.asarray(npz["identity_2d"]) if "identity_2d" in npz else None
    except (OSError, ValueError, KeyError) as error:
        raise DiagnosticInputError(f"Cannot read {label} sample NPZ: {resolved}") from error
    after = _file_record(resolved)
    _require(artifact_record == after, f"{label} sample changed while being read")
    receipt = None
    receipt_record = None
    if receipt_path is not None:
        receipt, receipt_record = _stable_json(receipt_path)
    _validate_sample_receipt_schedule(
        receipt,
        label=label,
        expected_seed=expected_seed,
        expected_epoch=expected_epoch,
    )
    _require(raw.ndim == 1 and raw.dtype.kind in "iu" and len(raw) == len(candidates),
             f"{label} sample raw query coverage is invalid")
    _require(np.array_equal(raw, candidates.raw_query_indices),
             f"{label} sample raw query order/coverage differs from the complete train split")
    _require(molecules.ndim == 2 and positions.shape == molecules.shape
             and molecules.shape == (len(candidates), expected_budget),
             f"{label} sample must have shape (194119,16)")
    _require(molecules.dtype.kind in "iu" and positions.dtype.kind in "iu",
             f"{label} sample molecule/source arrays must be integer")
    if counts is not None:
        _require(
            counts.ndim == 1 and counts.shape == (len(candidates),)
            and counts.dtype.kind in "iu"
            and np.all((counts >= 0) & (counts <= expected_budget)),
            f"{label} sample counts are invalid",
        )
    if target_rows is not None:
        _require(target_rows.shape == (len(candidates),)
                 and np.array_equal(target_rows.astype(np.int64), candidates.query_target_rows.astype(np.int64)),
                 f"{label} sample target-row binding differs from candidate metadata")
    if identities_array is not None:
        _require(identities_array.shape == molecules.shape,
                 f"{label} sample identity array shape differs from molecule/source arrays")
    identity_sets: list[frozenset[str]] = []
    for query in range(len(candidates)):
        row = int(candidates.query_target_rows[query])
        target_identity = candidates.target_identity_2d[row]
        seen: set[str] = set()
        for slot, (molecule_value, position_value) in enumerate(
            zip(molecules[query], positions[query], strict=True)
        ):
            molecule = int(molecule_value)
            position = int(position_value)
            if molecule == -1 and position == -1:
                continue
            _require(molecule >= 0 and position >= 0,
                     f"{label} sample has a one-sided padding pair at query {query}, slot {slot}")
            identity = candidates.pair_identity(row, molecule, position)
            _require(identity is not None,
                     f"{label} sample source pair is absent from the audited pool at query {query}, slot {slot}")
            _require(identity != target_identity,
                     f"{label} sample includes a target identity at query {query}, slot {slot}")
            _require(identity not in seen,
                     f"{label} sample repeats a 2D identity at query {query}")
            if identities_array is not None:
                _require(str(identities_array[query, slot]) == identity,
                         f"{label} sample identity text disagrees with source pair")
            seen.add(identity)
        if counts is not None:
            _require(
                int(counts[query]) == len(seen),
                f"{label} sample count disagrees with its records at query {query}",
            )
        identity_sets.append(frozenset(seen))
    if receipt_path is not None:
        _require(receipt is not None and receipt_record is not None,
                 f"{label} sample receipt could not be loaded")
        allowed_states = {
            "complete",
            "verified",
            "complete_sample_artifact",
            "complete_full_train_pool_cost_and_legality_audit",
        }
        _require(receipt.get("state") in allowed_states,
                 f"{label} sample receipt is not complete")
        if receipt.get("state") == "complete_full_train_pool_cost_and_legality_audit":
            _require(receipt.get("engineering_only") is True,
                     f"{label} engineering sample receipt lacks engineering_only binding")
        artifact = receipt.get("artifact", receipt.get("sample_artifact"))
        if artifact is None and isinstance(receipt.get("artifacts"), Mapping):
            artifact_sha = receipt["artifacts"].get(str(resolved))
            artifact = {"sha256": artifact_sha, "bytes": artifact_record["bytes"]}
        _require(isinstance(artifact, Mapping), f"{label} sample receipt lacks artifact binding")
        _require(artifact.get("sha256") == artifact_record["sha256"]
                 and int(artifact.get("bytes", -1)) == artifact_record["bytes"],
                 f"{label} sample receipt artifact differs from the sample file")
        if receipt.get("queries") is not None:
            _require(int(receipt["queries"]) == len(candidates), f"{label} sample receipt query count differs")
        if receipt.get("budget") is not None:
            _require(int(receipt["budget"]) == expected_budget, f"{label} sample receipt budget differs")
        metadata_bindings = [receipt.get("metadata_sha256")]
        nested_pool_receipt = receipt.get("pool_receipt")
        if isinstance(nested_pool_receipt, Mapping):
            metadata_bindings.append(nested_pool_receipt.get("metadata_sha256"))
        for metadata_binding in metadata_bindings:
            if metadata_binding is not None:
                _require(metadata_binding == candidates.metadata_record["sha256"],
                         f"{label} sample receipt metadata SHA differs")
        if expected_measurement_sha256 is not None:
            measurement_candidates = [
                receipt.get("measurement_sha256"),
                receipt.get("source_measurement_sha256"),
            ]
            if isinstance(nested_pool_receipt, Mapping):
                measurement_candidates.extend([
                    nested_pool_receipt.get("measurement_sha256"),
                    nested_pool_receipt.get("source_measurement_sha256"),
                ])
            _require(
                expected_measurement_sha256 in measurement_candidates,
                f"{label} sample receipt is not bound to the exact D33 measurement",
            )
    molecules_bound = np.asarray(molecules, dtype=np.int32).copy()
    positions_bound = np.asarray(positions, dtype=np.int16).copy()
    molecules_bound.setflags(write=False)
    positions_bound.setflags(write=False)
    return SampleReference(
        label,
        artifact_record,
        receipt_record,
        tuple(identity_sets),
        molecules_bound,
        positions_bound,
        None,
        None,
        receipt,
    )


def _production_candidate_index(
    candidates: CandidateBundle,
    *,
    pool_cache_size: int = 128,
) -> Any:
    """Construct the production index from already audited train metadata.

    ``load_training_candidates`` is intentionally not used here: that public
    loader performs the wider dataset/test audit.  The candidate bundle has
    already performed the train-only receipt and verification checks above.
    ``TrainingCandidateIndex.sample`` is then the sole source of A12 replay
    randomness.
    """

    from .training_candidates import TrainingCandidateIndex

    provenance = {
        "sha256": candidates.metadata_record["sha256"],
        "metadata_sha256": candidates.metadata_record["sha256"],
        "candidate_receipt_sha256": candidates.receipt_record["sha256"],
        "candidate_verification_sha256": candidates.verification_record["sha256"],
        "source": "negative_sampling_diagnostic.train_only_audited_bundle",
    }
    try:
        return TrainingCandidateIndex(
            candidates.metadata,
            provenance,
            pool_cache_size=pool_cache_size,
        )
    except (TypeError, ValueError, KeyError) as error:
        raise DiagnosticInputError(
            "Audited candidate metadata cannot construct the production TrainingCandidateIndex"
        ) from error


def _reference_from_production_sampler(
    candidates: CandidateBundle,
    *,
    label: str,
    sampler: Any,
    source_policy: str,
    binding: Mapping[str, Any],
    expected_budget: int = NEGATIVE_BUDGET,
    artifact_record: Mapping[str, Any] | None = None,
    receipt_record: Mapping[str, Any] | None = None,
) -> SampleReference:
    """Materialize a production sampler's identity/source replay for audit."""

    query_count = len(candidates)
    molecules = np.full((query_count, expected_budget), -1, dtype=np.int32)
    positions = np.full((query_count, expected_budget), -1, dtype=np.int16)
    identities: list[frozenset[str]] = []
    for query, raw_query in enumerate(candidates.raw_query_indices.tolist()):
        try:
            sampled = sampler(int(raw_query))
        except (TypeError, ValueError, RuntimeError, IndexError) as error:
            raise DiagnosticInputError(
                f"{label} production sampler failed at raw query {raw_query}"
            ) from error
        sampled_molecules = np.asarray(sampled.molecule_indices)
        sampled_positions = np.asarray(sampled.source_positions)
        sampled_identities = tuple(str(value) for value in sampled.identity_2d)
        _require(
            sampled_molecules.ndim == sampled_positions.ndim == 1
            and len(sampled_molecules) == len(sampled_positions) == len(sampled_identities)
            and len(sampled_molecules) <= expected_budget,
            f"{label} production sampler returned an invalid budget or shape at query {query}",
        )
        row = int(candidates.query_target_rows[query])
        target_identity = candidates.target_identity_2d[row]
        seen: set[str] = set()
        for slot, (molecule_value, position_value, identity) in enumerate(
            zip(sampled_molecules, sampled_positions, sampled_identities, strict=True)
        ):
            molecule = int(molecule_value)
            position = int(position_value)
            _require(
                molecule >= 0 and position >= 0,
                f"{label} production sampler returned padding in its valid prefix at query {query}",
            )
            actual_identity = candidates.pair_identity(row, molecule, position)
            _require(
                actual_identity == identity,
                f"{label} production sampler identity/source binding differs at query {query}, slot {slot}",
            )
            _require(
                identity != target_identity and identity not in seen,
                f"{label} production sampler returned a target or duplicate identity at query {query}",
            )
            seen.add(identity)
            molecules[query, slot] = molecule
            positions[query, slot] = position
        identities.append(frozenset(seen))
    molecules.setflags(write=False)
    positions.setflags(write=False)
    if artifact_record is None:
        artifact_record = {
            "path": f"<{label.lower()}-production-replay>",
            "bytes": 0,
            "algorithm": source_policy,
        }
    if receipt_record is None:
        receipt_record = {
            "state": "complete_production_replay",
            "sampler": source_policy,
            "metadata_sha256": candidates.metadata_record["sha256"],
            "queries": query_count,
            "budget": expected_budget,
            **dict(binding),
        }
    return SampleReference(
        label,
        artifact_record,
        receipt_record,
        tuple(identities),
        molecules,
        positions,
        source_policy,
        dict(binding),
    )


def replay_a12_production_reference(
    candidates: CandidateBundle,
    *,
    seed: int = SEED,
    epoch: int = EPOCH,
    negative_count: int = NEGATIVE_BUDGET,
    pool_cache_size: int = 128,
) -> SampleReference:
    """Replay A12 with the production source-order identity sampler."""

    _require(negative_count == NEGATIVE_BUDGET, "A12 replay budget must remain 16")
    index = _production_candidate_index(candidates, pool_cache_size=pool_cache_size)
    return _reference_from_production_sampler(
        candidates,
        label="A12_production",
        sampler=lambda raw: index.sample(
            raw,
            negative_count=negative_count,
            seed=seed,
            epoch=epoch,
        ),
        source_policy="production TrainingCandidateIndex.sample",
        binding={
            "seed": int(seed),
            "epoch": int(epoch),
            "negative_count": int(negative_count),
            "pool_cache_size": int(pool_cache_size),
            "replay_kind": "production_a12_sampler_replay",
        },
        expected_budget=negative_count,
    )


def _a22_epoch_interval(
    epoch: int,
    *,
    warmup_end: int = 5,
    refresh_period: int = 5,
) -> tuple[int, int, int]:
    """Return the A22 source epoch and its contiguous validity interval."""

    _require(epoch > warmup_end, "A22 fixed score replay requires a post-warmup epoch")
    refresh_index = (epoch - (warmup_end + 1)) // refresh_period
    start = warmup_end + 1 + refresh_index * refresh_period
    end = start + refresh_period - 1
    return start - 1, start, end


def replay_a22_fixed_d33_reference(
    candidates: CandidateBundle,
    measurement: MeasurementBundle,
    *,
    score_scale: float,
    checkpoint_sha256: str,
    seed: int = SEED,
    epoch: int = EPOCH,
    negative_count: int = NEGATIVE_BUDGET,
    warmup_end: int = 5,
    refresh_period: int = 5,
    top_pool_size: int = 32,
    hard_count: int = 8,
) -> SampleReference:
    """Run the production A22 pool algorithm on one fixed D33 score snapshot.

    This is deliberately labelled a fixed-score replay.  It does not claim to
    reproduce the sequence of model refreshes used during A22 training.  The
    pool construction and per-query sampling are the repository's production
    ``build_model_score_pool`` and ``ModelScorePool.sample`` implementations;
    no local RNG or ranking proxy is introduced here.
    """

    _require(negative_count == NEGATIVE_BUDGET, "A22 replay budget must remain 16")
    _require(top_pool_size == 32 and hard_count == 8, "A22 replay budgets are fixed at 32/8")
    source_epoch, interval_start, interval_end = _a22_epoch_interval(
        epoch, warmup_end=warmup_end, refresh_period=refresh_period
    )
    index = _production_candidate_index(candidates)
    from .model_score_sampling import build_model_score_pool

    try:
        pool = build_model_score_pool(
            index,
            np.asarray(measurement.scores),
            np.asarray(measurement.prediction_mask),
            np.asarray(candidates.raw_query_indices),
            np.asarray(candidates.query_target_rows),
            score_scale=float(score_scale),
            source_epoch=source_epoch,
            checkpoint_sha256=str(checkpoint_sha256),
            metadata_sha256=str(candidates.metadata_record["sha256"]),
            applicable_epoch_start=interval_start,
            applicable_epoch_end=interval_end,
            negative_count=negative_count,
            top_pool_size=top_pool_size,
            hard_count=hard_count,
        )
    except (TypeError, ValueError, RuntimeError, FloatingPointError) as error:
        raise DiagnosticInputError(
            "D33 scores cannot build the production A22 fixed-score pool"
        ) from error
    # The production wrapper validates interval/source-epoch consistency at
    # installation time.  For this one fixed epoch we install only the pool
    # that covers epoch 22, using its completed source epoch as the wrapper's
    # warmup boundary.  This is a replay adapter, not a proposed training
    # warmup change; the selected ModelScorePool branch is identical.
    from .score_pool_training import ScorePoolTrainingIndex

    try:
        score_pool_index = ScorePoolTrainingIndex(
            index,
            warmup_end=source_epoch,
            refresh_period=refresh_period,
            negative_count=negative_count,
            top_pool_size=top_pool_size,
            hard_count=hard_count,
            pools=(pool,),
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise DiagnosticInputError(
            "Fixed D33 score pool cannot be installed in the production A22 sampler"
        ) from error
    return _reference_from_production_sampler(
        candidates,
        label="A22_fixed_D33_score_replay",
        sampler=lambda raw: score_pool_index.sample(
            raw,
            negative_count=negative_count,
            seed=seed,
            epoch=epoch,
        ),
        source_policy=(
            "production ScorePoolTrainingIndex.sample -> ModelScorePool.sample "
            "via A22 score-pool branch"
        ),
        binding={
            "seed": int(seed),
            "epoch": int(epoch),
            "negative_count": int(negative_count),
            "top_pool_size": int(top_pool_size),
            "hard_count": int(hard_count),
            "warmup_end": int(warmup_end),
            "refresh_period": int(refresh_period),
            "source_epoch": int(pool.source_epoch),
            "applicable_epoch_start": int(pool.applicable_epoch_start),
            "applicable_epoch_end": int(pool.applicable_epoch_end),
            "pool_version": pool.pool_version,
            "score_scale": float(pool.score_scale),
            "checkpoint_sha256": pool.checkpoint_sha256,
            "metadata_sha256": pool.metadata_sha256,
            "score_source": "D33 fixed score snapshot",
            "replay_adapter_warmup_end": int(source_epoch),
            "training_warmup_end": int(warmup_end),
            "replay_kind": "production_a22_algorithm_fixed_d33_scores",
        },
        expected_budget=negative_count,
    )


def load_a22_pool_reference(
    path: str | Path,
    candidates: CandidateBundle,
    measurement: MeasurementBundle,
    *,
    epoch: int = EPOCH,
    seed: int = SEED,
    expected_budget: int = NEGATIVE_BUDGET,
    score_scale: float | None = None,
) -> SampleReference:
    """Replay a validated pool artifact bound to the exact D33 snapshot.

    A pool from an ordinary A22 training refresh is rejected here: its score
    and prediction-mask digests must match the D33 measurement passed to this
    diagnostic.  This prevents an apparently convenient A22 pool from
    silently becoming a comparison against a different model.
    """

    resolved = Path(path).expanduser().resolve()
    before = _file_record(resolved)
    try:
        from .model_score_sampling import ModelScorePool
        from .score_pool_training import validate_score_pool_binding

        with resolved.open("rb") as handle:
            pool = pickle.load(handle)
    except (
        OSError,
        EOFError,
        pickle.PickleError,
        AttributeError,
        ModuleNotFoundError,
        TypeError,
        ValueError,
    ) as error:
        raise DiagnosticInputError(f"Cannot load A22 score-pool artifact: {resolved}") from error
    after = _file_record(resolved)
    _require(before == after, f"A22 score-pool artifact changed while being read: {resolved}")
    _require(isinstance(pool, ModelScorePool), "A22 score-pool artifact is not a ModelScorePool")
    index = _production_candidate_index(candidates)
    try:
        binding = validate_score_pool_binding(
            pool,
            index,
            expected_metadata_sha256=candidates.metadata_record["sha256"],
            expected_negative_count=expected_budget,
            expected_top_pool_size=32,
            expected_hard_count=8,
            expected_score_scale=score_scale,
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise DiagnosticInputError(
            "A22 score-pool artifact does not bind to the audited train candidate index"
        ) from error
    _require(
        pool.applicable_epoch_start <= epoch <= pool.applicable_epoch_end,
        f"A22 score-pool artifact does not cover epoch {epoch}",
    )
    receipt = dict(pool.receipt)
    _require(receipt.get("state") == "complete", "A22 score-pool receipt is not complete")
    _require(
        receipt.get("scores_sha256") == _stable_digest(np.asarray(measurement.scores)),
        "A22 score-pool scores are not the exact D33 candidate-score snapshot",
    )
    _require(
        receipt.get("prediction_mask_sha256") == _stable_digest(np.asarray(measurement.prediction_mask)),
        "A22 score-pool prediction mask is not the exact D33 snapshot",
    )
    binding.update({
        "seed": int(seed),
        "epoch": int(epoch),
        "negative_count": int(expected_budget),
        "score_source": "audited A22 score-pool artifact",
        "replay_kind": "production_a22_score_pool_artifact_replay",
    })
    from .score_pool_training import ScorePoolTrainingIndex

    try:
        score_pool_index = ScorePoolTrainingIndex(
            index,
            warmup_end=pool.source_epoch,
            refresh_period=pool.applicable_epoch_end - pool.applicable_epoch_start + 1,
            negative_count=pool.negative_count,
            top_pool_size=pool.top_pool_size,
            hard_count=pool.hard_count,
            pools=(pool,),
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise DiagnosticInputError(
            "A22 score-pool artifact cannot be installed in the production sampler"
        ) from error
    return _reference_from_production_sampler(
        candidates,
        label="A22_production_pool",
        sampler=lambda raw: score_pool_index.sample(
            raw,
            negative_count=expected_budget,
            seed=seed,
            epoch=epoch,
        ),
        source_policy=(
            "production ScorePoolTrainingIndex.sample -> ModelScorePool.sample "
            "from audited A22 pool artifact"
        ),
        binding=binding,
        expected_budget=expected_budget,
        artifact_record={
            **before,
            "artifact_kind": "ModelScorePool",
            "pool_version": pool.pool_version,
        },
        receipt_record=receipt,
    )


def _gumbel_topk(log_weights: np.ndarray, count: int, *, seed: int, epoch: int, query: int) -> np.ndarray:
    """Weighted sampling without replacement using raw-query keyed RNG state."""

    if count <= 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), int(query)]))
    uniform = rng.random(len(log_weights))
    uniform = np.clip(uniform, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    gumbel = -np.log(-np.log(uniform)).astype(np.longdouble)
    keys = np.asarray(log_weights, dtype=np.longdouble) + gumbel
    order = np.argsort(-keys, kind="stable")
    return np.asarray(order[: min(count, len(order))], dtype=np.int64)


def _sample_overlap(left: frozenset[str], right: frozenset[str]) -> tuple[int, float | None]:
    if not left and not right:
        return 0, None
    union = left | right
    return len(left & right), (len(left & right) / len(union) if union else None)


def _reference_audit_summary(reference: SampleReference | None) -> dict[str, Any]:
    if reference is None:
        return {"present": False, "audited": False}
    receipt = reference.receipt_payload or reference.receipt_record
    nested_pool_receipt = receipt.get("pool_receipt") if isinstance(receipt, Mapping) else None
    return {
        "present": True,
        "audited": bool(reference.audited),
        "label": reference.label,
        "source_policy": reference.source_policy,
        "receipt_state": None if receipt is None else receipt.get("state"),
        "sampler_declared": None if receipt is None else (
            receipt.get("sampler") or receipt.get("sampling_policy") or receipt.get("algorithm")
            or (nested_pool_receipt.get("policy") if isinstance(nested_pool_receipt, Mapping) else None)
        ),
        "measurement_declared": None if receipt is None else (
            receipt.get("measurement_sha256") or receipt.get("source_measurement_sha256")
            or (nested_pool_receipt.get("measurement_sha256")
                if isinstance(nested_pool_receipt, Mapping) else None)
        ),
        "replay_binding": None if reference.replay_binding is None else dict(reference.replay_binding),
    }


def _reference_arrays(
    reference: SampleReference | None,
    query_count: int,
    *,
    label: str,
) -> dict[str, np.ndarray]:
    """Expose an audited reference's original source pairs in the per-query NPZ.

    Production replays and audited NPZs retain the exact molecule/source pair
    returned by the sampler.  Synthetic identity-only references intentionally
    produce an unavailable sentinel so that a report cannot imply source-level
    provenance that was not supplied.
    """

    molecules = np.full((query_count, NEGATIVE_BUDGET), -1, dtype=np.int32)
    positions = np.full((query_count, NEGATIVE_BUDGET), -1, dtype=np.int16)
    counts = np.full(query_count, -1, dtype=np.int16)
    if reference is None:
        return {
            f"{label}_reference_molecule_indices": molecules,
            f"{label}_reference_source_positions": positions,
            f"{label}_reference_counts": counts,
        }
    _require(
        (reference.molecule_indices is None) == (reference.source_positions is None),
        f"{label} reference must provide both molecule and source arrays or neither",
    )
    if reference.molecule_indices is None:
        _require(
            len(reference.identities) == query_count,
            f"{label} identity reference query count differs from the diagnostic",
        )
        return {
            f"{label}_reference_molecule_indices": molecules,
            f"{label}_reference_source_positions": positions,
            f"{label}_reference_counts": counts,
        }
    source_molecules = np.asarray(reference.molecule_indices)
    source_positions = np.asarray(reference.source_positions)
    _require(
        source_molecules.shape == source_positions.shape == (query_count, NEGATIVE_BUDGET),
        f"{label} reference source arrays must have shape (queries,16)",
    )
    _require(
        source_molecules.dtype.kind in "iu" and source_positions.dtype.kind in "iu",
        f"{label} reference source arrays must be integer",
    )
    for query in range(query_count):
        molecule_row = np.asarray(source_molecules[query], dtype=np.int64)
        position_row = np.asarray(source_positions[query], dtype=np.int64)
        paired = (molecule_row >= 0) & (position_row >= 0)
        _require(
            np.array_equal((molecule_row == -1), (position_row == -1))
            and np.all((molecule_row[~paired] == -1) & (position_row[~paired] == -1)),
            f"{label} reference source arrays have invalid padding at query {query}",
        )
        valid_count = int(np.count_nonzero(paired))
        _require(
            valid_count == len(reference.identities[query]),
            f"{label} reference count disagrees with its identity set at query {query}",
        )
        counts[query] = valid_count
    molecules[...] = np.asarray(source_molecules, dtype=np.int32)
    positions[...] = np.asarray(source_positions, dtype=np.int16)
    return {
        f"{label}_reference_molecule_indices": molecules,
        f"{label}_reference_source_positions": positions,
        f"{label}_reference_counts": counts,
    }


def _row_layout(candidates: CandidateBundle, row: int) -> tuple[str, tuple[tuple[str, tuple[int, ...]], ...]]:
    return candidates.target_identity_2d[row], candidates.row_groups(row)


def _summary_values(values: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    selected = np.asarray(values)[np.asarray(mask, dtype=np.bool_)]
    selected = selected[np.isfinite(selected)]
    if selected.size == 0:
        return {"queries": 0, "mean": None, "median": None, "p05": None, "p95": None}
    return {
        "queries": int(selected.size),
        "mean": float(np.mean(selected)),
        "median": float(np.quantile(selected, 0.5)),
        "p05": float(np.quantile(selected, 0.05)),
        "p95": float(np.quantile(selected, 0.95)),
    }


def _stratum_mask(ranks: np.ndarray, name: str) -> np.ndarray:
    if name == "rank1":
        return ranks == 1
    if name == "rank2_20":
        return (ranks >= 2) & (ranks <= 20)
    if name == "rank_gt20":
        return ranks > 20
    if name == "missing":
        return ranks < 0
    raise ValueError(f"Unknown positive-rank stratum: {name}")


def _group_metrics(per_query: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    return {
        name: _summary_values(per_query[name], mask)
        for name in (
            "legal_negative_counts",
            "positive_identity_rank",
            "neg_gt_pos_counts",
            "logw_entropy",
            "logw_ess",
            "top16_probability_mass",
            "top16_above_positive_probability_mass",
            "sampled_above_positive_counts",
            "n1_uniform_overlap_count",
            "n1_a22_overlap_count",
            "n1_sampled_gap_q50",
        )
    }


def _n2_group_metrics(per_query: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    """Summaries for N2's deliberately smaller ReLU-support schema."""

    return {
        name: _summary_values(per_query[name], mask)
        for name in (
            "relu_support_entry_counts",
            "relu_support_identity_counts",
            "relu_positive_mass",
        )
    }


def _target_identity_balanced(per_query: Mapping[str, np.ndarray], identities: Sequence[str]) -> dict[str, Any]:
    by_identity: dict[str, list[int]] = defaultdict(list)
    for query, identity in enumerate(identities):
        by_identity[str(identity)].append(query)
    result: dict[str, Any] = {"identities": len(by_identity), "metrics": {}}
    for name in (
        "legal_negative_counts",
        "neg_gt_pos_counts",
        "logw_entropy",
        "logw_ess",
        "top16_probability_mass",
        "top16_above_positive_probability_mass",
        "sampled_above_positive_counts",
    ):
        identity_means = []
        for indices in by_identity.values():
            values = np.asarray(per_query[name])[indices]
            values = values[np.isfinite(values)]
            if values.size:
                identity_means.append(float(np.mean(values)))
        result["metrics"][name] = (
            None if not identity_means else float(np.mean(identity_means))
        )
    return result


def _alias_summary(candidates: CandidateBundle) -> dict[str, Any]:
    alias_entries = []
    target_alias_entries = []
    for row in range(candidates.target_row_count):
        groups = candidates.row_groups(row)
        valid_count = sum(len(columns) for _, columns in groups)
        alias_entries.append(valid_count - len(groups))
        target = candidates.target_identity_2d[row]
        target_alias_entries.append(sum(len(columns) for identity, columns in groups if identity == target))
    return {
        "target_rows": candidates.target_row_count,
        "target_2d_identity_count": len(set(candidates.target_identity_2d)),
        "candidate_2d_alias_entries_total": int(sum(alias_entries)),
        "candidate_2d_alias_entries_mean": float(np.mean(alias_entries)),
        "candidate_2d_alias_rows_with_alias": int(np.count_nonzero(np.asarray(alias_entries) > 0)),
        "target_identity_alias_entries_total": int(sum(target_alias_entries)),
        "target_identity_alias_entries_mean": float(np.mean(target_alias_entries)),
        "target_identity_rows_with_multiple_entries": int(np.count_nonzero(np.asarray(target_alias_entries) > 1)),
    }


def diagnose_n1(
    candidates: CandidateBundle,
    measurement: MeasurementBundle,
    *,
    score_scale: float,
    uniform_reference: SampleReference | None = None,
    a22_reference: SampleReference | None = None,
    seed: int = SEED,
    epoch: int = EPOCH,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute the fixed N1 diagnostic over every raw training query."""

    _require(len(candidates) == measurement.score_shape[0], "Candidate and measurement query counts differ")
    _require(float(score_scale) > 0 and math.isfinite(float(score_scale)), "score_scale must be positive and finite")
    query_count = len(candidates)
    per: dict[str, np.ndarray] = {
        "raw_query_indices": np.asarray(candidates.raw_query_indices, dtype=np.int64).copy(),
        "query_target_rows": np.asarray(candidates.query_target_rows, dtype=np.int32).copy(),
        "legal_negative_counts": np.zeros(query_count, dtype=np.int32),
        "target_identity_alias_counts": np.zeros(query_count, dtype=np.int16),
        "legal_positive_counts": np.zeros(query_count, dtype=np.int16),
        "positive_identity_rank": np.full(query_count, -1, dtype=np.int32),
        "z_positive": np.full(query_count, np.nan, dtype=np.float64),
        "positive_identity_score": np.full(query_count, np.nan, dtype=np.float64),
        "neg_gt_pos_counts": np.zeros(query_count, dtype=np.int32),
        "logw_entropy": np.full(query_count, np.nan, dtype=np.float64),
        "logw_ess": np.full(query_count, np.nan, dtype=np.float64),
        "top16_probability_mass": np.full(query_count, np.nan, dtype=np.float64),
        "top16_above_positive_probability_mass": np.full(query_count, np.nan, dtype=np.float64),
        "top16_above_positive_counts": np.zeros(query_count, dtype=np.int16),
        "sampled_above_positive_counts": np.zeros(query_count, dtype=np.int16),
        "n1_sampled_counts": np.zeros(query_count, dtype=np.int16),
        "n1_sampled_unique_counts": np.zeros(query_count, dtype=np.int16),
        "n1_sampled_duplicate_counts": np.zeros(query_count, dtype=np.int16),
        "n1_sampled_identity_group_indices": np.full(
            (query_count, NEGATIVE_BUDGET), -1, dtype=np.int16
        ),
        "n1_sampled_identity_representative_molecule_indices": np.full(
            (query_count, NEGATIVE_BUDGET), -1, dtype=np.int32
        ),
        "n1_sampled_source_positions": np.full(
            (query_count, NEGATIVE_BUDGET), -1, dtype=np.int16
        ),
        "highest_negative_selected": np.zeros(query_count, dtype=np.bool_),
        "n1_sampled_gap_q05": np.full(query_count, np.nan, dtype=np.float64),
        "n1_sampled_gap_q25": np.full(query_count, np.nan, dtype=np.float64),
        "n1_sampled_gap_q50": np.full(query_count, np.nan, dtype=np.float64),
        "n1_sampled_gap_q75": np.full(query_count, np.nan, dtype=np.float64),
        "n1_sampled_gap_q95": np.full(query_count, np.nan, dtype=np.float64),
        "n1_uniform_overlap_count": np.full(query_count, np.nan, dtype=np.float64),
        "n1_uniform_jaccard": np.full(query_count, np.nan, dtype=np.float64),
        "n1_a22_overlap_count": np.full(query_count, np.nan, dtype=np.float64),
        "n1_a22_jaccard": np.full(query_count, np.nan, dtype=np.float64),
        "missing_positive": np.zeros(query_count, dtype=np.bool_),
        "positive_molecule_index": np.full(query_count, -1, dtype=np.int32),
        "positive_source_position": np.full(query_count, -1, dtype=np.int16),
    }
    per.update(_reference_arrays(uniform_reference, query_count, label="a12"))
    per.update(_reference_arrays(a22_reference, query_count, label="a22"))
    target_identities = [candidates.target_identity_2d[int(row)] for row in candidates.query_target_rows]
    row_cache: dict[int, tuple[
        str,
        tuple[tuple[str, tuple[int, ...]], ...],
        tuple[int, ...],
        int,
        tuple[int, ...],
        tuple[int, ...],
    ]] = {}
    for query in range(query_count):
        row = int(candidates.query_target_rows[query])
        cached = row_cache.get(row)
        if cached is None:
            target_identity, groups = _row_layout(candidates, row)
            legal_positive = candidates.legal_positive_columns(row)
            target_alias_count = sum(
                len(columns) for identity, columns in groups if identity == target_identity
            )
            negative_group_indices = tuple(
                index for index, (identity, _) in enumerate(groups) if identity != target_identity
            )
            negative_representatives = tuple(
                groups[index][1][0] for index in negative_group_indices
            )
            cached = (
                target_identity,
                groups,
                legal_positive,
                target_alias_count,
                negative_group_indices,
                negative_representatives,
            )
            row_cache[row] = cached
        (
            target_identity,
            groups,
            legal_positive,
            target_alias_count,
            negative_group_indices,
            negative_representatives,
        ) = cached
        per["target_identity_alias_counts"][query] = target_alias_count
        per["legal_positive_counts"][query] = len(legal_positive)
        valid_scores = np.asarray(measurement.scores[query], dtype=np.float32)
        group_scores: list[tuple[str, np.float64]] = []
        for identity, columns in groups:
            # The source scores are float32; widen first, then multiply and
            # reduce in float64, matching build_model_score_pool's score
            # arithmetic.  This diagnostic does not claim bitwise identity
            # with that separate production implementation.
            scaled_values = np.asarray(valid_scores[list(columns)], dtype=np.float64) * np.float64(score_scale)
            _require(np.isfinite(scaled_values).all(), f"Query {query} has a non-finite grouped score")
            group_scores.append((identity, _log_mean_exp_float64(scaled_values)))
        negative = [(identity, value) for identity, value in group_scores if identity != target_identity]
        per["legal_negative_counts"][query] = len(negative)
        target_values = next((value for identity, value in group_scores if identity == target_identity), None)
        if target_values is not None:
            per["positive_identity_score"][query] = float(target_values)
        if not legal_positive:
            per["missing_positive"][query] = True
            continue
        positive_column = legal_positive[0]
        positive_molecule = int(candidates.candidate_indices[row, positive_column])
        per["z_positive"][query] = float(
            np.float64(valid_scores[positive_column]) * np.float64(score_scale)
        )
        per["positive_molecule_index"][query] = positive_molecule
        per["positive_source_position"][query] = int(candidates.source_positions[row, positive_column])
        ordered = sorted(group_scores, key=lambda pair: -pair[1])
        target_rank = next((index + 1 for index, (identity, _) in enumerate(ordered)
                            if identity == target_identity), -1)
        per["positive_identity_rank"][query] = target_rank
        negative_scores = np.asarray([value for _, value in negative], dtype=np.float64)
        if negative_scores.size == 0:
            continue
        z_positive = np.float64(per["z_positive"][query])
        gaps = negative_scores - z_positive
        per["neg_gt_pos_counts"][query] = int(np.count_nonzero(gaps > 0))
        log_weights = np.asarray(
            N1_LOG_WEIGHT_COEFFICIENT * np.square(gaps, dtype=np.float64),
            dtype=np.float64,
        )
        log_normalizer = _logsumexp(log_weights)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            probabilities = np.exp(log_weights - log_normalizer).astype(np.longdouble)
        _require(np.isfinite(probabilities).all() and float(probabilities.sum()) > 0,
                 f"Query {query} N1 probabilities are invalid")
        probabilities /= probabilities.sum(dtype=np.longdouble)
        entropy = -np.sum(probabilities * np.log(probabilities, where=probabilities > 0,
                                                 out=np.zeros_like(probabilities)), dtype=np.longdouble)
        ess = np.longdouble(1.0) / np.sum(np.square(probabilities), dtype=np.longdouble)
        per["logw_entropy"][query] = float(entropy)
        per["logw_ess"][query] = float(ess)
        top_order = np.argsort(-log_weights, kind="stable")
        top_take = top_order[: min(NEGATIVE_BUDGET, len(top_order))]
        per["top16_probability_mass"][query] = float(np.sum(probabilities[top_take], dtype=np.longdouble))
        top_above_positive = gaps[top_take] > 0
        per["top16_above_positive_counts"][query] = int(np.count_nonzero(top_above_positive))
        per["top16_above_positive_probability_mass"][query] = float(
            np.sum(probabilities[top_take][top_above_positive], dtype=np.longdouble)
        )
        raw_query = int(candidates.raw_query_indices[query])
        chosen = _gumbel_topk(
            log_weights, min(NEGATIVE_BUDGET, len(negative)),
            seed=seed, epoch=epoch, query=raw_query,
        )
        chosen_set = frozenset(negative[int(index)][0] for index in chosen.tolist())
        per["n1_sampled_counts"][query] = int(len(chosen))
        per["n1_sampled_unique_counts"][query] = int(len(chosen_set))
        per["n1_sampled_duplicate_counts"][query] = int(len(chosen) - len(chosen_set))
        chosen_gaps = gaps[chosen]
        per["sampled_above_positive_counts"][query] = int(np.count_nonzero(chosen_gaps > 0))
        for slot, negative_index in enumerate(chosen.tolist()):
            representative_column = negative_representatives[int(negative_index)]
            per["n1_sampled_identity_group_indices"][query, slot] = int(
                negative_group_indices[int(negative_index)]
            )
            per["n1_sampled_identity_representative_molecule_indices"][query, slot] = int(
                candidates.candidate_indices[row, representative_column]
            )
            per["n1_sampled_source_positions"][query, slot] = int(
                candidates.source_positions[row, representative_column]
            )
        if chosen_gaps.size:
            quantiles = np.quantile(np.asarray(chosen_gaps, dtype=np.float64), [0.05, 0.25, 0.5, 0.75, 0.95])
            for name, value in zip(("q05", "q25", "q50", "q75", "q95"), quantiles, strict=True):
                per[f"n1_sampled_gap_{name}"][query] = float(value)
        highest_negative = negative[int(np.argmax(negative_scores))][0]
        per["highest_negative_selected"][query] = highest_negative in chosen_set
        if uniform_reference is not None:
            overlap, jaccard = _sample_overlap(chosen_set, uniform_reference.identities[query])
            per["n1_uniform_overlap_count"][query] = overlap
            per["n1_uniform_jaccard"][query] = np.nan if jaccard is None else jaccard
        if a22_reference is not None:
            overlap, jaccard = _sample_overlap(chosen_set, a22_reference.identities[query])
            per["n1_a22_overlap_count"][query] = overlap
            per["n1_a22_jaccard"][query] = np.nan if jaccard is None else jaccard
    ranks = per["positive_identity_rank"]
    summary: dict[str, Any] = {
        "state": "complete_negative_sampling_n1_diagnostic",
        "schema_version": N1_SCHEMA_VERSION,
        "formal_report_eligible": bool(not np.any(per["missing_positive"])),
        "formal_blockers": ([] if not np.any(per["missing_positive"])
                            else ["missing_exact_target_smiles_positive_source"]),
        "queries": query_count,
        "missing_positive_queries": int(np.count_nonzero(per["missing_positive"])),
        "score_scale": float(score_scale),
        "seed": int(seed),
        "epoch": int(epoch),
        "negative_budget": NEGATIVE_BUDGET,
        "kernel": "logw=-0.5*(z_negative_identity-z_positive_exact_source)^2",
        "score_dtype_definition": {
            "raw_candidate_scores": "D33 NumPy float32",
            "scaled_identity_inputs": "float64(float32 score) * float64(checkpoint score_scale)",
            "identity_logmeanexp": "stable float64",
            "z_positive": "float64(float32 exact-source score) * float64(checkpoint score_scale)",
            "production_equivalence": (
                "Explicit diagnostic arithmetic; no bitwise-equivalence claim to build_model_score_pool"
            ),
        },
        "sampling": "Gumbel-top-k weighted without replacement over every supported natural 2D negative identity",
        "sample_source_policy": (
            "Identity sampling is the measured mechanism; NPZ emits the first audited source pair "
            "for each selected identity as a binding representative, without claiming source-level training replay."
        ),
        "uses_top_pool": False,
        "retrieval_metrics_computed": False,
        "alias_summary": _alias_summary(candidates),
        "reference_sources": {
            "uniform": None if uniform_reference is None else uniform_reference.label,
            "a22": None if a22_reference is None else a22_reference.label,
        },
        "reference_audit": {
            "a12": _reference_audit_summary(uniform_reference),
            "a22": _reference_audit_summary(a22_reference),
        },
        "reference_npz_fields": {
            "a12_reference_molecule_indices": "original A12 sampler molecule indices, int32, -1 padding",
            "a12_reference_source_positions": "original A12 sampler source positions, int16, -1 padding",
            "a12_reference_counts": "original retained A12 identity count per query; -1 when source arrays unavailable",
            "a22_reference_molecule_indices": "original A22 reference molecule indices, int32, -1 padding",
            "a22_reference_source_positions": "original A22 reference source positions, int16, -1 padding",
            "a22_reference_counts": "original retained A22 identity count per query; -1 when source arrays unavailable",
            "binding": "Source pairs were validated against raw query, target-row, candidate metadata, and identity records before writing.",
        },
        "positive_rank_strata": {
            name: _group_metrics(per, _stratum_mask(ranks, name))
            for name in ("rank1", "rank2_20", "rank_gt20", "missing")
        },
        "target_identity_balanced": _target_identity_balanced(per, target_identities),
    }
    if uniform_reference is None or not uniform_reference.audited:
        summary["formal_report_eligible"] = False
        summary["formal_blockers"].append("missing_a12_uniform_reference")
        if uniform_reference is not None and not uniform_reference.reconstructed:
            summary["formal_blockers"].append("a12_reference_receipt_missing")
    if a22_reference is None or not a22_reference.audited:
        summary["formal_report_eligible"] = False
        summary["formal_blockers"].append("missing_a22_reference")
        if a22_reference is not None and not a22_reference.reconstructed:
            summary["formal_blockers"].append("a22_reference_receipt_missing")
    return per, summary


def load_molecule_bank(measurement: MeasurementBundle) -> tuple[np.memmap, dict[str, Any]]:
    """Strictly bind and map the D33 molecule bank for optional N2."""

    spec = measurement.molecule_artifact["spec"]
    path = Path(str(measurement.molecule_artifact["path"])).resolve()
    expected_sha = _sha(spec.get("sha256"), "molecule_bank.sha256")
    before = _file_record(path)
    _require(before["sha256"] == expected_sha, "D33 molecule bank SHA differs from measurement receipt")
    dtype = _dtype(spec.get("dtype"), "molecule_bank.dtype")
    shape = _shape(spec.get("shape"), "molecule_bank.shape")
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    _require(dtype == np.dtype("<f4") and len(shape) == 2 and shape[1] > 0,
             "D33 molecule bank schema is invalid")
    _require(before["bytes"] == expected_bytes, "D33 molecule bank size differs from its shape")
    try:
        bank = np.memmap(path, mode="r", dtype=dtype, shape=shape, order="C")
    except (OSError, ValueError) as error:
        raise DiagnosticInputError(f"Cannot map molecule bank: {path}") from error
    _require(np.isfinite(np.asarray(bank[: min(1024, shape[0])])).all(),
             "D33 molecule bank begins with non-finite values")
    after = _file_record(path)
    _require(after == before, "D33 molecule bank changed while being mapped")
    return bank, {"before": before, "after": after, "shape": shape, "dtype": dtype.str}


def diagnose_n2_support(
    candidates: CandidateBundle,
    measurement: MeasurementBundle,
    n1_per_query: Mapping[str, np.ndarray],
    *,
    score_scale: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute only TriSampler-style ReLU support; no candidate sampling/fallback."""

    bank, bank_record = load_molecule_bank(measurement)
    _require(bank.shape[0] == len(candidates.mol_identity_2d),
             "D33 molecule bank row count differs from the audited molecule inventory")
    query_count = len(candidates)
    per = {
        "relu_support_entry_counts": np.zeros(query_count, dtype=np.int32),
        "relu_support_identity_counts": np.zeros(query_count, dtype=np.int32),
        "relu_positive_mass": np.zeros(query_count, dtype=np.float64),
        "relu_all_zero": np.zeros(query_count, dtype=np.bool_),
        "relu_missing_positive": np.asarray(n1_per_query["missing_positive"], dtype=np.bool_).copy(),
    }
    cache: dict[tuple[int, int], np.ndarray] = {}
    for query in range(query_count):
        if bool(per["relu_missing_positive"][query]):
            continue
        row = int(candidates.query_target_rows[query])
        positive_molecule = int(n1_per_query["positive_molecule_index"][query])
        _require(0 <= positive_molecule < bank.shape[0],
                 f"Query {query} positive molecule is outside the D33 molecule bank")
        key = (row, positive_molecule)
        if key not in cache:
            ids = np.asarray(candidates.candidate_indices[row], dtype=np.int64)
            valid = ids >= 0
            _require(np.all(ids[valid] < bank.shape[0]),
                     f"Target row {row} references a molecule outside the D33 molecule bank")
            vectors = np.asarray(bank[ids[valid]], dtype=np.float32)
            positive_vector = np.asarray(bank[positive_molecule], dtype=np.float32)
            cache[key] = np.full(candidates.width, np.nan, dtype=np.float64)
            cache[key][valid] = np.asarray(vectors @ positive_vector, dtype=np.float64) * float(score_scale)
        pn_scores = cache[key]
        target_identity = candidates.target_identity_2d[row]
        identity_support: set[str] = set()
        valid_columns = np.flatnonzero(candidates.candidate_indices[row] >= 0)
        qn_scores = np.asarray(measurement.scores[query, valid_columns], dtype=np.float64) * float(score_scale)
        pn_values = pn_scores[valid_columns]
        identities = [candidates.mol_identity_2d[int(value)]
                      for value in candidates.candidate_indices[row, valid_columns]]
        differences = pn_values - qn_scores
        supported = differences > 0
        negative_supported = supported & np.asarray([identity != target_identity for identity in identities])
        per["relu_support_entry_counts"][query] = int(np.count_nonzero(negative_supported))
        per["relu_positive_mass"][query] = float(np.maximum(differences[negative_supported], 0).sum())
        for identity, is_supported in zip(identities, negative_supported, strict=True):
            if bool(is_supported):
                identity_support.add(identity)
        per["relu_support_identity_counts"][query] = len(identity_support)
        per["relu_all_zero"][query] = len(identity_support) == 0
    ranks = np.asarray(n1_per_query["positive_identity_rank"])
    summary = {
        "state": "complete_negative_sampling_n2_relu_support_diagnostic",
        "schema_version": N2_SCHEMA_VERSION,
        "formal_report_eligible": bool(not np.any(per["relu_missing_positive"])),
        "formal_blockers": ([] if not np.any(per["relu_missing_positive"])
                            else ["missing_exact_target_smiles_positive_source"]),
        "fallback_used": False,
        "sampling_performed": False,
        "tri_sampler_claim": False,
        "query_spec_and_positive_negative_scale": float(score_scale),
        "queries": query_count,
        "missing_positive_queries": int(np.count_nonzero(per["relu_missing_positive"])),
        "all_zero_queries": int(np.count_nonzero(per["relu_all_zero"] & ~per["relu_missing_positive"])),
        "all_zero_fraction_among_positive_queries": (
            None if np.count_nonzero(~per["relu_missing_positive"]) == 0 else float(
                np.count_nonzero(per["relu_all_zero"] & ~per["relu_missing_positive"])
                / np.count_nonzero(~per["relu_missing_positive"])
            )
        ),
        "molecule_bank": bank_record,
        "positive_rank_strata": {
            name: _n2_group_metrics(per, _stratum_mask(ranks, name))
            for name in ("rank1", "rank2_20", "rank_gt20", "missing")
        },
        "notes": [
            "Only ReLU support is measured; no transitional-pool size or zero-support fallback is assumed.",
            "Both query-negative and positive-negative dot products are multiplied by the same checkpoint scale.",
            "This is not a TriSampler run and computes no retrieval metric.",
        ],
    }
    return per, summary


def input_records_after(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Rehash all small/declared inputs after analysis and fail on mutation."""

    result: dict[str, Any] = {}
    for name, item in records.items():
        observed = item.get("observed") if isinstance(item, Mapping) else None
        if not isinstance(observed, Mapping):
            observed = item
        if not isinstance(observed, Mapping) or not isinstance(observed.get("path"), str):
            continue
        result[name] = _file_record(observed["path"], hash_file="sha256" in observed)
        _require(result[name] == dict(observed), f"Input changed during negative-sampling diagnostic: {name}")
    return result


def runtime_record(start_wall: float, start_cpu: tuple[float, float], start_rss: int) -> dict[str, Any]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "wall_seconds": float(time.perf_counter() - start_wall),
        "cpu_user_seconds": float(usage.ru_utime - start_cpu[0]),
        "cpu_system_seconds": float(usage.ru_stime - start_cpu[1]),
        "max_rss_bytes": int(max(start_rss, int(usage.ru_maxrss)) * 1024),
    }


def write_report(
    output_dir: str | Path,
    *,
    per_query: Mapping[str, np.ndarray],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Write a new NPZ/JSON pair, refusing to reuse an output directory."""

    path = Path(output_dir).expanduser().resolve()
    _require(not path.exists(), f"Refusing to reuse diagnostic output directory: {path}")
    path.mkdir(parents=True)
    npz_path = path / "per_query.npz"
    np.savez_compressed(npz_path, **{key: np.asarray(value) for key, value in per_query.items()})
    npz_record = _file_record(npz_path)
    report = dict(summary)
    report["per_query_npz"] = npz_record
    json_path = path / "summary.json"
    json_path.write_text(json.dumps(_json_finite(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "directory": str(path),
        "per_query": npz_record,
        "summary": _file_record(json_path),
    }


__all__ = [
    "CandidateBundle",
    "DiagnosticInputError",
    "MeasurementBundle",
    "SampleReference",
    "diagnose_n1",
    "diagnose_n2_support",
    "input_records_after",
    "load_audited_candidates",
    "load_a22_pool_reference",
    "load_checkpoint_logit_scale",
    "load_d33_measurement",
    "load_molecule_bank",
    "load_sample_reference",
    "replay_a12_production_reference",
    "replay_a22_fixed_d33_reference",
    "runtime_record",
    "sha256_file",
    "write_report",
]
