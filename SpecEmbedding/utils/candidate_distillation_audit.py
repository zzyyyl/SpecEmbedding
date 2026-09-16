"""CPU-only completion checks for the A31/A32 candidate-distillation contract.

This module audits receipts and the saved first training batch.  It never loads
a model, encodes a spectrum or molecule, and never reads validation/test
scores.  The producer's candidate replay remains the source of the natural
sampling audit; this module only checks the additional continuation/KD
evidence and independently recomputes the first-batch scalar in NumPy.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from SpecEmbedding.utils.alignment_initialization import _canonical_model_config
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.weight_averaging import parameter_names_sha256

DISTILLATION_TAU = 0.07
DISTILLATION_TEMPERATURE = 2.0
DISTILLATION_LAMBDA = 0.5
MAX_NEGATIVE_COUNT = 16
DEFAULT_TRAIN_QUERIES = 194119
DEFAULT_BATCH_SIZE = 128
_SHA256 = set("0123456789abcdef")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: Any, name: str) -> str:
    require(isinstance(value, str) and len(value) == 64 and not set(value) - _SHA256,
            f"{name} must be a lowercase SHA-256 digest")
    return value


def _finite_float(value: Any, name: str, *, minimum: float | None = None) -> float:
    require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)), f"{name} must be finite")
    result = float(value)
    if minimum is not None:
        require(result >= minimum, f"{name} is below {minimum}")
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON receipt: {path}") from error
    require(isinstance(payload, dict), f"JSON receipt must be an object: {path}")
    return payload


def _selection_source_commits(selection: Mapping[str, Any]) -> list[str]:
    """Collect explicit source-commit fields when a selection receipt exposes them."""

    names = {"source_commit", "source_git_commit", "git_commit", "git_commit_sha256"}
    values = _find_values(selection, lambda name: name in names)
    return [value for value in values if isinstance(value, str) and value.strip()]


def _file_binding(value: Any, name: str, *, require_existing: bool = True) -> tuple[Path, str]:
    require(isinstance(value, Mapping), f"{name} must be a file binding")
    path_value, digest = value.get("path"), value.get("sha256")
    require(isinstance(path_value, str) and Path(path_value).is_absolute(),
            f"{name}.path must be absolute")
    digest = _digest(digest, f"{name}.sha256")
    path = Path(path_value).resolve()
    if require_existing:
        require(path.is_file(), f"{name} is missing: {path}")
        require(sha256_file(path) == digest, f"{name} changed: {path}")
    return path, digest


def _sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(repr(tuple(value.shape)).encode("ascii"))
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def validate_teacher_binding(
    binding: Mapping[str, Any],
    *,
    expected_candidate_metadata_sha256: str | None = None,
    expected_queries: int = DEFAULT_TRAIN_QUERIES,
    expected_width: int = 256,
    expected_checkpoint_sha256: str | None = None,
    expected_source_commit: str | None = None,
    require_matrix_file: bool = True,
) -> dict[str, Any]:
    """Validate one persisted teacher binding without loading its score matrix."""

    require(isinstance(binding, Mapping), "Teacher binding must be an object")
    required = {
        "matrix_sha256", "shape", "dtype", "raw_query_indices_sha256",
        "candidate_indices_sha256", "source_positions_sha256",
        "candidate_metadata_sha256", "checkpoint_sha256", "source_commit",
    }
    require(required.issubset(binding), "Teacher binding is missing required fields")
    for key in required - {"shape", "dtype", "source_commit"}:
        _digest(binding[key], f"teacher.{key}")
    shape = binding["shape"]
    require(isinstance(shape, (list, tuple)) and len(shape) == 2
            and all(type(item) is int and item > 0 for item in shape),
            "Teacher shape must be two positive integers")
    require(tuple(shape) == (expected_queries, expected_width),
            "Teacher shape differs from the complete natural candidate matrix")
    require(isinstance(binding["dtype"], str) and binding["dtype"] in {"torch.float32", "float32"},
            "Teacher scores must be float32")
    require(isinstance(binding["source_commit"], str) and binding["source_commit"].strip(),
            "Teacher source commit is missing")
    if expected_candidate_metadata_sha256 is not None:
        require(binding["candidate_metadata_sha256"] == expected_candidate_metadata_sha256,
                "Teacher candidate metadata differs from the training candidate input")
    if expected_checkpoint_sha256 is not None:
        require(binding["checkpoint_sha256"] == expected_checkpoint_sha256,
                "Teacher checkpoint differs from the expected selected checkpoint")
    if expected_source_commit is not None:
        require(binding["source_commit"] == expected_source_commit,
                "Teacher source commit differs from the fixed source")
    require("query_target_rows_sha256" in binding and "query_binding_sha256" in binding,
            "Teacher binding lacks raw-query to target-row provenance")
    _digest(binding["query_target_rows_sha256"], "teacher.query_target_rows_sha256")
    _digest(binding["query_binding_sha256"], "teacher.query_binding_sha256")
    if require_matrix_file:
        require("matrix_path" in binding and "matrix_file_sha256" in binding,
                "Formal teacher binding lacks its score matrix file")
        path, digest = _file_binding(
            {"path": binding["matrix_path"], "sha256": binding["matrix_file_sha256"]},
            "teacher.matrix_file",
        )
    else:
        path = Path(binding["matrix_path"]).resolve() if isinstance(binding.get("matrix_path"), str) else None
        digest = binding.get("matrix_file_sha256")
        if digest is not None:
            _digest(digest, "teacher.matrix_file_sha256")
    return {
        "shape": list(shape),
        "dtype": binding["dtype"],
        "checkpoint_sha256": binding["checkpoint_sha256"],
        "candidate_metadata_sha256": binding["candidate_metadata_sha256"],
        "source_commit": binding["source_commit"],
        **({"matrix_path": str(path), "matrix_file_sha256": digest} if path is not None else {}),
    }


def _find_values(value: Any, predicate) -> list[Any]:
    found = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if predicate(str(key)):
                found.append(child)
            found.extend(_find_values(child, predicate))
    elif isinstance(value, list):
        for child in value:
            found.extend(_find_values(child, predicate))
    return found


def _validate_fresh_optimizer_receipt(payload: Mapping[str, Any]) -> None:
    """Check the fixed fresh AdamW/Cosine stage2 construction."""

    require(payload.get("optimizer") == "AdamW", "Continuation optimizer must be fresh AdamW")
    require(payload.get("scheduler") == "CosineAnnealingLR"
            and payload.get("scheduler_tmax") == 100,
            "Continuation scheduler must be CosineAnnealingLR(T_max=100)")
    names = payload.get("parameter_names")
    require(isinstance(names, list) and names and all(isinstance(name, str) for name in names)
            and len(set(names)) == len(names),
            "Continuation optimizer parameter names are incomplete or duplicated")
    require(payload.get("parameter_names_sha256") == parameter_names_sha256(names),
            "Continuation optimizer parameter-name SHA-256 mismatch")
    groups = payload.get("parameter_groups")
    require(isinstance(groups, list) and groups, "Continuation optimizer parameter groups are missing")
    observed_names = []
    for index, group in enumerate(groups):
        require(isinstance(group, Mapping) and group.get("index") == index,
                "Continuation optimizer parameter-group indices are not canonical")
        group_names = group.get("parameter_names")
        require(isinstance(group_names, list) and all(isinstance(name, str) for name in group_names),
                "Continuation optimizer parameter-group names are malformed")
        require(_finite_float(group.get("lr"), "continuation optimizer group lr") == 1e-4
                and _finite_float(group.get("weight_decay"),
                                  "continuation optimizer group weight_decay") == 1e-4,
                "Continuation optimizer groups must use lr=weight_decay=1e-4")
        observed_names.extend(group_names)
    require(len(observed_names) == len(set(observed_names))
            and set(observed_names) == set(names),
            "Continuation optimizer groups do not cover exactly all model parameters")


def _validate_provenance(
    provenance: Any,
    expected_candidate_metadata_sha256: str,
    expected_teacher_selection_shas: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Require the source fingerprints that make a teacher reproducible."""

    require(isinstance(provenance, Mapping), "Formal candidate distillation lacks provenance")
    required = ("candidate_metadata_sha256", "dataset_manifest_sha256",
                "graph_manifest_sha256", "query_binding_sha256", "source_positions_sha256")
    for key in required:
        values = _find_values(provenance, lambda name, key=key: name == key)
        require(len(values) == 1, f"candidate_distillation.provenance lacks unique {key}")
        _digest(values[0], f"candidate_distillation.provenance.{key}")
    metadata_values = _find_values(provenance, lambda name: name == "candidate_metadata_sha256")
    require(metadata_values[0] == expected_candidate_metadata_sha256,
            "Candidate-distillation provenance has the wrong candidate metadata")
    if expected_teacher_selection_shas is not None:
        selection_values = _find_values(
            provenance, lambda name: name.endswith("selection_sha256")
        )
        for value in _find_values(provenance, lambda name: name == "selection"):
            if isinstance(value, Mapping):
                selection_values.append(value.get("sha256"))
        selection_values = [value for value in selection_values if isinstance(value, str)]
        for expected in expected_teacher_selection_shas:
            require(expected in selection_values,
                    "Candidate-distillation provenance lacks a bound teacher selection SHA")
    return dict(provenance)


def _validate_teacher_source_chain(
    provenance: Mapping[str, Any],
    binding: Mapping[str, Any],
    *,
    name: str,
    expected_selection_sha256: str,
) -> dict[str, Any]:
    """Recheck the persisted checkpoint/selection/measurement chain."""

    chain = provenance.get(name)
    require(isinstance(chain, Mapping), f"Formal {name} source chain is missing")
    checkpoint_path, checkpoint_sha = _file_binding(chain.get("checkpoint"), f"{name}.checkpoint")
    selection_path, selection_sha = _file_binding(chain.get("selection"), f"{name}.selection")
    measurement_path, measurement_sha = _file_binding(chain.get("measurement"), f"{name}.measurement")
    require(checkpoint_sha == binding["checkpoint_sha256"],
            f"{name} source chain checkpoint differs from teacher binding")
    require(selection_sha == expected_selection_sha256,
            f"{name} source chain selection differs from the expected selected run")
    require(chain.get("expected_checkpoint_sha256") == checkpoint_sha
            and chain.get("source_commit") == binding["source_commit"],
            f"{name} source chain metadata differs from teacher binding")
    selection = _read_json(selection_path)
    selection_commits = _selection_source_commits(selection)
    require(not selection_commits or all(value == binding["source_commit"] for value in selection_commits),
            f"{name} selection source commit differs from teacher binding")
    selected = selection.get("checkpoint")
    require(isinstance(selected, str) and selected.strip(),
            f"{name} selection source lacks a checkpoint")
    selected_path = Path(selected).expanduser()
    if not selected_path.is_absolute():
        selected_path = selection_path.parent / selected_path
    require(selected_path.resolve() == checkpoint_path
            and selection.get("checkpoint_sha256") == checkpoint_sha,
            f"{name} selection source does not bind its checkpoint")
    measurement = _read_json(measurement_path)
    state = measurement.get("state")
    require(state == "complete_train_candidate_refresh_measurement",
            f"{name} measurement source is not a complete D33 train measurement")
    _validate_d33_measurement_source(
        measurement, binding=binding, provenance=provenance, name=name,
        checkpoint_path=checkpoint_path, selection_path=selection_path,
        expected_selection_sha256=expected_selection_sha256,
    )
    return {
        "checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_sha},
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "measurement": {"path": str(measurement_path), "sha256": measurement_sha},
        "source_commit": binding["source_commit"],
    }


def _validate_d33_measurement_source(
    measurement: Mapping[str, Any], *, binding: Mapping[str, Any], provenance: Mapping[str, Any],
    name: str, checkpoint_path: Path, selection_path: Path, expected_selection_sha256: str,
) -> None:
    """Bind a real D33 measurement's score/cache/source records, without loading arrays."""

    require(measurement.get("measurement_complete") is True,
            f"{name} D33 measurement is not marked complete")
    artifacts = measurement.get("artifacts")
    model = measurement.get("model")
    input_binding = measurement.get("input_binding")
    cache_binding = measurement.get("cache_binding")
    execution = measurement.get("execution_binding")
    require(isinstance(artifacts, Mapping) and isinstance(model, Mapping)
            and isinstance(input_binding, Mapping) and isinstance(cache_binding, Mapping)
            and isinstance(execution, Mapping),
            f"{name} D33 measurement provenance is incomplete")
    require(model.get("checkpoint_sha256") == binding["checkpoint_sha256"]
            and model.get("selection_sha256") == expected_selection_sha256,
            f"{name} D33 model source differs from teacher selection")
    recorded_checkpoint = model.get("checkpoint")
    recorded_selection = model.get("selection")
    require(isinstance(recorded_checkpoint, str) and Path(recorded_checkpoint).resolve() == checkpoint_path
            and isinstance(recorded_selection, str) and Path(recorded_selection).resolve() == selection_path,
            f"{name} D33 model paths differ from teacher source chain")
    before, after = input_binding.get("before"), input_binding.get("after")
    require(input_binding.get("stable") is True and isinstance(before, Mapping)
            and before == after, f"{name} D33 input binding is not stable")
    for key, expected in (
            ("checkpoint", binding["checkpoint_sha256"]),
            ("alignment_selection", expected_selection_sha256),
            ("candidate_metadata", provenance.get("candidate_metadata_sha256")),
            ("graph_manifest", provenance.get("graph_manifest_sha256")),
            ("dataset_manifest", provenance.get("dataset_manifest_sha256"))):
        if expected is not None:
            require(before.get(key) == expected, f"{name} D33 input binding differs in {key}")
    score = artifacts.get("candidate_scores")
    require(isinstance(score, Mapping), f"{name} D33 candidate score artifact is missing")
    score_path, score_sha = _file_binding(score, f"{name}.candidate_scores")
    expected_score_shape = tuple(binding["shape"])
    expected_score_bytes = int(np.prod(expected_score_shape, dtype=np.int64)) * np.dtype("<f4").itemsize
    require(binding.get("matrix_path") is not None
            and score_path == Path(binding["matrix_path"]).resolve()
            and score_sha == binding.get("matrix_file_sha256")
            and tuple(score.get("shape", ())) == expected_score_shape
            and score.get("dtype") in {"<f4", "float32", "torch.float32"}
            and score.get("bytes") == expected_score_bytes
            and score_path.stat().st_size == expected_score_bytes,
            f"{name} D33 score artifact differs from teacher matrix binding")
    predicted = artifacts.get("candidate_predicted")
    require(isinstance(predicted, Mapping), f"{name} D33 candidate prediction mask is missing")
    predicted_path, _ = _file_binding(predicted, f"{name}.candidate_predicted")
    expected_predicted_bytes = int(np.prod(expected_score_shape, dtype=np.int64))
    require(tuple(predicted.get("shape", ())) == expected_score_shape
            and predicted.get("dtype") in {"|b1", "bool", "torch.bool"}
            and predicted.get("bytes") == expected_predicted_bytes
            and predicted_path.stat().st_size == expected_predicted_bytes,
            f"{name} D33 candidate prediction mask is malformed")
    predicted_values = np.fromfile(predicted_path, dtype=np.bool_)
    require(predicted_values.size == expected_predicted_bytes,
            f"{name} D33 candidate prediction mask size differs from its shape")
    valid_candidate_count = int(predicted_values.sum(dtype=np.int64))
    query_encoded = artifacts.get("query_encoded")
    require(isinstance(query_encoded, Mapping), f"{name} D33 query encoding artifact is missing")
    encoded_path, _ = _file_binding(query_encoded, f"{name}.query_encoded")
    expected_encoded_bytes = expected_score_shape[0]
    require(tuple(query_encoded.get("shape", ())) == (expected_score_shape[0],)
            and query_encoded.get("dtype") in {"|b1", "bool", "torch.bool"}
            and query_encoded.get("bytes") == expected_encoded_bytes
            and encoded_path.stat().st_size == expected_encoded_bytes,
            f"{name} D33 query encoding artifact is malformed")
    encoded_values = np.fromfile(encoded_path, dtype=np.bool_)
    require(encoded_values.size == expected_encoded_bytes and bool(encoded_values.all()),
            f"{name} D33 query encoding is incomplete")
    counts = measurement.get("counts")
    require(isinstance(counts, Mapping)
            and counts.get("queries_seen") == expected_score_shape[0]
            and counts.get("expanded_candidate_entries") == valid_candidate_count
            and counts.get("finite_score_entries") == valid_candidate_count
            and counts.get("forward_started") is True,
            f"{name} D33 counts do not bind complete query/candidate coverage")
    query_binding = artifacts.get("query_binding")
    require(isinstance(query_binding, Mapping) and isinstance(query_binding.get("binary"), Mapping),
            f"{name} D33 query binding artifact is missing")
    query_path, query_sha = _file_binding(query_binding["binary"], f"{name}.query_binding")
    query_shape = tuple(query_binding["binary"].get("shape", ()))
    require(query_shape == (binding["shape"][0], 2)
            and query_sha == query_binding["binary"].get("sha256"),
            f"{name} D33 query binding artifact is malformed")
    query_values = np.fromfile(query_path, dtype="<i8")
    require(query_values.size == binding["shape"][0] * 2,
            f"{name} D33 query binding byte count differs from its shape")
    query_values = query_values.reshape(query_shape)
    query_digest = hashlib.sha256()
    query_digest.update(b"torch.int64")
    query_digest.update(repr(query_shape).encode("ascii"))
    query_digest.update(np.ascontiguousarray(query_values).tobytes(order="C"))
    require(query_digest.hexdigest() == provenance.get("query_binding_sha256"),
            f"{name} D33 query binding differs from teacher provenance")
    cache_provenance = cache_binding.get("provenance")
    require(isinstance(cache_provenance, Mapping), f"{name} D33 cache provenance is missing")
    expected_cache = {
        "dataset_manifest_sha256": provenance.get("dataset_manifest_sha256"),
        "graph_manifest_sha256": provenance.get("graph_manifest_sha256"),
        "index_sha256": binding.get("candidate_metadata_sha256"),
    }
    for key, expected in expected_cache.items():
        if key in cache_provenance and expected is not None:
            require(cache_provenance[key] == expected,
                    f"{name} D33 cache provenance differs in {key}")
    if cache_binding.get("manifest_sha256") is not None and provenance.get("graph_manifest_sha256") is not None:
        require(cache_binding["manifest_sha256"] == provenance["graph_manifest_sha256"],
                f"{name} D33 graph manifest differs from teacher provenance")
    require(execution.get("stable") is True and isinstance(execution.get("sources"), Mapping),
            f"{name} D33 execution source binding is incomplete")
    for source in execution["sources"].values():
        if isinstance(source, Mapping) and "sha256_before" in source and "sha256_after" in source:
            require(source["sha256_before"] == source["sha256_after"],
                    f"{name} D33 source changed during measurement")


def validate_distillation_receipt(
    receipt: Mapping[str, Any],
    *,
    expected_candidate_metadata_sha256: str | None = None,
    expected_queries: int = DEFAULT_TRAIN_QUERIES,
    expected_width: int = 256,
    expected_teacher_checkpoints: tuple[str, str] | None = None,
    expected_teacher_selection_shas: tuple[str, str] | None = None,
    expected_source_commit: str | None = None,
    require_matrix_files: bool = True,
    require_provenance: bool = True,
) -> dict[str, Any]:
    """Validate the producer's two-teacher receipt and its immutable bindings."""

    require(isinstance(receipt, Mapping), "Candidate-distillation receipt must be an object")
    for key, expected in (("tau", DISTILLATION_TAU), ("temperature", DISTILLATION_TEMPERATURE),
                          ("coefficient", DISTILLATION_LAMBDA)):
        require(_finite_float(receipt.get(key), f"candidate_distillation.{key}") == expected,
                f"candidate_distillation fixes {key} at {expected}")
    first = validate_teacher_binding(
        receipt.get("teacher_a12", {}), expected_candidate_metadata_sha256=expected_candidate_metadata_sha256,
        expected_queries=expected_queries, expected_width=expected_width,
        expected_checkpoint_sha256=None if expected_teacher_checkpoints is None else expected_teacher_checkpoints[0],
        expected_source_commit=expected_source_commit, require_matrix_file=require_matrix_files,
    )
    second = validate_teacher_binding(
        receipt.get("teacher_a22", {}), expected_candidate_metadata_sha256=expected_candidate_metadata_sha256,
        expected_queries=expected_queries, expected_width=expected_width,
        expected_checkpoint_sha256=None if expected_teacher_checkpoints is None else expected_teacher_checkpoints[1],
        expected_source_commit=expected_source_commit, require_matrix_file=require_matrix_files,
    )
    require(first["checkpoint_sha256"] != second["checkpoint_sha256"],
            "The two candidate-distillation teachers must be distinct checkpoints")
    for key in ("shape", "dtype", "candidate_metadata_sha256"):
        require(first[key] == second[key], f"Teacher bindings disagree on {key}")
    provenance = _validate_provenance(receipt.get("provenance"), expected_candidate_metadata_sha256,
                                      expected_teacher_selection_shas) \
        if require_provenance else receipt.get("provenance")
    source_chain = None
    if expected_teacher_selection_shas is not None:
        source_chain = {
            "teacher_a12": _validate_teacher_source_chain(
                provenance, first, name="teacher_a12",
                expected_selection_sha256=expected_teacher_selection_shas[0]),
            "teacher_a22": _validate_teacher_source_chain(
                provenance, second, name="teacher_a22",
                expected_selection_sha256=expected_teacher_selection_shas[1]),
        }
    return {"tau": DISTILLATION_TAU, "temperature": DISTILLATION_TEMPERATURE,
            "coefficient": DISTILLATION_LAMBDA, "teacher_a12": first, "teacher_a22": second,
            **({"provenance": provenance} if provenance is not None else {}),
            **({"source_chain": source_chain} if source_chain is not None else {})}


def _log_softmax(values: np.ndarray) -> np.ndarray:
    maximum = np.max(values, axis=1, keepdims=True)
    return values - maximum - np.log(np.exp(values - maximum).sum(axis=1, keepdims=True))


def _validate_first_batch_candidate_binding(
    arrays: Mapping[str, Any],
    raw_expected: np.ndarray,
    *,
    candidate_metadata: Mapping[str, Any],
) -> dict[str, int]:
    """Bind the saved first batch to the verified train candidate identities."""

    required = {
        "raw_query_indices", "candidate_indices", "source_positions", "positive_mask",
        "query_target_rows", "target_identity_2d", "mol_identity_2d",
    }
    require(required.issubset(candidate_metadata),
            "Candidate metadata lacks the exact positive/identity source binding")
    metadata_raw = np.asarray(candidate_metadata["raw_query_indices"])
    target_rows = np.asarray(candidate_metadata["query_target_rows"])
    metadata_candidates = np.asarray(candidate_metadata["candidate_indices"])
    metadata_sources = np.asarray(candidate_metadata["source_positions"])
    positive_mask = np.asarray(candidate_metadata["positive_mask"])
    target_identity = np.asarray(candidate_metadata["target_identity_2d"], dtype=object)
    molecule_identity = np.asarray(candidate_metadata["mol_identity_2d"], dtype=object)
    require(metadata_raw.ndim == target_rows.ndim == 1
            and metadata_raw.dtype.kind in "iu"
            and len(metadata_raw) == len(target_rows)
            and len(np.unique(metadata_raw)) == len(metadata_raw),
            "Candidate metadata raw-query/target-row mapping is invalid")
    require(metadata_candidates.ndim == metadata_sources.ndim == positive_mask.ndim == 2
            and metadata_candidates.shape == metadata_sources.shape == positive_mask.shape
            and target_rows.max(initial=-1) < len(metadata_candidates),
            "Candidate metadata source arrays are invalid")
    require(target_rows.dtype.kind in "iu" and (target_rows >= 0).all(),
            "Candidate metadata target rows are invalid")
    require(target_identity.ndim == 1 and len(target_identity) == len(metadata_candidates),
            "Candidate metadata target identities are invalid")
    require(molecule_identity.ndim == 1 and molecule_identity.size > 0,
            "Candidate metadata molecule identities are invalid")
    raw_to_position = {int(value): position for position, value in enumerate(metadata_raw.tolist())}
    batch_raw = np.asarray(arrays["raw_query_indices"])
    candidates = np.asarray(arrays["candidate_indices"])
    sources = np.asarray(arrays["source_positions"])
    mask = np.asarray(arrays["candidate_mask"])
    checked_negatives = 0
    for batch_row, raw in enumerate(batch_raw.tolist()):
        position = raw_to_position.get(int(raw))
        require(position is not None, f"First batch raw query is absent from candidate metadata: {raw}")
        target_row = int(target_rows[position])
        valid_meta = ((metadata_candidates[target_row] >= 0)
                      & (metadata_sources[target_row] >= 0))
        positive_columns = np.flatnonzero(positive_mask[target_row] & valid_meta)
        require(len(positive_columns) == 1,
                f"Candidate metadata positive source is not unique for raw query {raw}")
        positive_column = int(positive_columns[0])
        requested_positive = (int(candidates[batch_row, 0]), int(sources[batch_row, 0]))
        expected_positive = (int(metadata_candidates[target_row, positive_column]),
                             int(metadata_sources[target_row, positive_column]))
        require(requested_positive == expected_positive,
                f"First batch positive source is not the exact target source for raw query {raw}")
        pairs: dict[tuple[int, int], int] = {}
        for column in np.flatnonzero(valid_meta).tolist():
            pair = (int(metadata_candidates[target_row, column]), int(metadata_sources[target_row, column]))
            require(pair not in pairs, "Candidate metadata repeats a candidate/source pair")
            pairs[pair] = int(column)
        identities = []
        for column in np.flatnonzero(mask[batch_row]).tolist():
            pair = (int(candidates[batch_row, column]), int(sources[batch_row, column]))
            require(pair in pairs, f"First batch source is absent from candidate metadata for raw query {raw}")
            molecule = pair[0]
            require(0 <= molecule < len(molecule_identity),
                    "First batch molecule index is outside candidate metadata")
            identities.append(molecule_identity[molecule])
        target_key = target_identity[target_row]
        require(identities and identities[0] == target_key,
                f"First batch positive identity is not the target identity for raw query {raw}")
        negative_identities = identities[1:]
        require(all(identity != target_key for identity in negative_identities),
                f"First batch negative identity includes the target identity for raw query {raw}")
        require(len(set(negative_identities)) == len(negative_identities),
                f"First batch negatives repeat a 2D identity for raw query {raw}")
        checked_negatives += len(negative_identities)
    return {"queries": int(len(batch_raw)), "negative_samples": checked_negatives}


def audit_first_batch(
    json_path: str | Path,
    *,
    expected_raw_query_indices: np.ndarray,
    expected_distillation_receipt: Mapping[str, Any],
    expected_candidate_metadata_sha256: str | None = None,
    candidate_metadata: Mapping[str, Any] | None = None,
    expected_batch_size: int = DEFAULT_BATCH_SIZE,
    expected_queries: int = DEFAULT_TRAIN_QUERIES,
    expected_width: int = 256,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Verify and independently recompute the saved first KD batch."""

    json_path = Path(json_path).resolve()
    payload = _read_json(json_path)
    hashes = {str(json_path): sha256_file(json_path)}
    require(payload.get("state") == "complete_first_candidate_distillation_batch",
            "First candidate-distillation receipt is incomplete")
    require(payload.get("stage") == "stage2" and payload.get("epoch") == 1,
            "Candidate-distillation calibration must be the first stage2 epoch")
    raw_expected = np.asarray(expected_raw_query_indices, dtype=np.int64)
    require(raw_expected.ndim == 1 and len(raw_expected) == expected_batch_size,
            "Expected first batch must contain exactly the registered batch size")
    raw_declared = np.asarray(payload.get("raw_query_indices"), dtype=np.int64)
    require(raw_declared.shape == raw_expected.shape and np.array_equal(raw_declared, raw_expected),
            "First candidate-distillation batch does not bind stage2 query order")
    require(payload.get("queries") == expected_batch_size,
            "First candidate-distillation batch size differs from the fixed 128-query batch")
    require(payload.get("candidate_distillation") == dict(expected_distillation_receipt),
            "First batch teacher receipt differs from the selected run receipt")
    npz_record = payload.get("npz")
    npz_path, npz_sha = _file_binding(npz_record, "first_batch.npz")
    hashes[str(npz_path)] = npz_sha
    try:
        arrays = dict(np.load(npz_path, allow_pickle=False))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read first candidate-distillation arrays: {npz_path}") from error
    required = {
        "raw_query_indices", "candidate_indices", "source_positions", "candidate_mask", "negative_ptr",
        "student_positive_cosines", "student_negative_cosines", "teacher_positive_cosines",
        "teacher_negative_cosines",
    }
    require(required.issubset(arrays), "First candidate-distillation arrays are incomplete")
    raw = np.asarray(arrays["raw_query_indices"])
    candidates = np.asarray(arrays["candidate_indices"])
    sources = np.asarray(arrays["source_positions"])
    mask = np.asarray(arrays["candidate_mask"])
    pointer = np.asarray(arrays["negative_ptr"])
    require(raw.dtype == np.int64 and np.array_equal(raw, raw_expected), "First batch raw query array changed")
    require(candidates.ndim == sources.ndim == mask.ndim == 2
            and candidates.shape == sources.shape == mask.shape
            and candidates.shape[0] == expected_batch_size,
            "First batch candidate arrays have inconsistent shape")
    width = candidates.shape[1]
    require(1 <= width <= expected_width and mask.dtype == np.bool_,
            "First batch candidate width or mask dtype is invalid")
    require(mask[:, 0].all() and np.all(mask[:, 1:].sum(axis=1) <= MAX_NEGATIVE_COUNT),
            "First batch candidate mask violates the positive-plus-sixteen rule")
    require(np.all(candidates[~mask] == -1) and np.all(sources[~mask] == -1),
            "First batch padding must use -1 source sentinels")
    require(np.all(candidates[mask] >= 0) and np.all(sources[mask] >= 0),
            "First batch valid source entries must be nonnegative")
    metadata_report = None
    if candidate_metadata is not None:
        metadata_report = _validate_first_batch_candidate_binding(
            arrays, raw_expected, candidate_metadata=candidate_metadata)
    require(pointer.dtype == np.int64 and pointer.shape == (expected_batch_size + 1,)
            and pointer[0] == 0 and np.all(pointer[1:] >= pointer[:-1]),
            "First batch negative_ptr is malformed")
    counts = pointer[1:] - pointer[:-1]
    require(np.all(counts == mask[:, 1:].sum(axis=1)) and pointer[-1] == int(counts.sum()),
            "First batch pointer does not match its source mask")
    numeric = []
    for name in ("student_positive_cosines", "student_negative_cosines",
                 "teacher_positive_cosines", "teacher_negative_cosines"):
        value = np.asarray(arrays[name])
        require(value.dtype.kind == "f" and np.isfinite(value).all(), f"First batch {name} is non-finite")
        numeric.append(value)
    student_positive, student_negative, teacher_positive, teacher_negative = numeric
    require(student_positive.shape == (expected_batch_size,)
            and teacher_positive.shape == (expected_batch_size,)
            and student_negative.shape == (int(pointer[-1]),)
            and teacher_negative.shape == (int(pointer[-1]),),
            "First batch cosine arrays do not match negative_ptr")
    student = np.zeros((expected_batch_size, width), dtype=np.float64)
    teacher = np.zeros_like(student)
    student[:, 0], teacher[:, 0] = student_positive, teacher_positive
    for row, count in enumerate(counts.tolist()):
        if count:
            start, stop = int(pointer[row]), int(pointer[row + 1])
            student[row, 1:count + 1] = student_negative[start:stop]
            teacher[row, 1:count + 1] = teacher_negative[start:stop]
    scale = DISTILLATION_TAU * DISTILLATION_TEMPERATURE
    student_log_prob = _log_softmax(np.where(mask, student / scale, -np.inf))
    teacher_log_prob = _log_softmax(np.where(mask, teacher / scale, -np.inf))
    teacher_probability = np.exp(teacher_log_prob)
    log_ratio = np.zeros_like(teacher_log_prob)
    np.subtract(teacher_log_prob, student_log_prob, out=log_ratio, where=mask)
    expected_kl = float((teacher_probability * log_ratio * mask).sum(axis=1).mean()
                        * DISTILLATION_LAMBDA * DISTILLATION_TEMPERATURE ** 2)
    observed_kl = _finite_float(payload.get("weighted_kl"), "first_batch.weighted_kl", minimum=-1e-7)
    if "weighted_kl" in arrays:
        npz_kl = np.asarray(arrays["weighted_kl"])
        require(npz_kl.size == 1, "First batch NPZ weighted_kl must be a scalar")
        npz_observed_kl = _finite_float(npz_kl.reshape(-1)[0], "first_batch.npz.weighted_kl", minimum=-1e-7)
        require(math.isclose(npz_observed_kl, observed_kl, rel_tol=0.0, abs_tol=2e-6),
                "First batch weighted KL differs from the JSON receipt or NumPy recomputation")
    require(math.isclose(expected_kl, observed_kl, rel_tol=0, abs_tol=2e-6),
            "First batch weighted KL differs from an independent NumPy recomputation")
    for key in ("candidate_loss_weight",):
        require(_finite_float(payload.get(key), f"first_batch.{key}") == 2.0,
                "First batch hard candidate loss weight must remain 2")
    return {
        "state": payload["state"], "queries": expected_batch_size,
        "negative_samples": int(pointer[-1]), "width": width,
        "weighted_kl": observed_kl, "independent_weighted_kl": expected_kl,
        "raw_query_indices_sha256": hashlib.sha256(raw.astype("<i8").tobytes()).hexdigest(),
        **({"candidate_binding": metadata_report} if metadata_report is not None else {}),
    }, hashes


def audit_continuation_run(
    directory: str | Path,
    selection: Mapping[str, Any],
    settings: Mapping[str, Any],
    *,
    expected_model_config: Mapping[str, Any] | None = None,
    expected_parent_checkpoint_sha256: str | None = None,
    expected_parent_selection_sha256: str | None = None,
    expected_candidate_metadata_sha256: str | None = None,
    expected_candidate_metadata: Mapping[str, Any] | None = None,
    expected_teacher_checkpoints: tuple[str, str] | None = None,
    expected_teacher_selection_shas: tuple[str, str] | None = None,
    expected_train_queries: int = DEFAULT_TRAIN_QUERIES,
    expected_candidate_width: int = 256,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Audit A31 parent continuation and, when enabled, A32 KD evidence."""

    directory = Path(directory).resolve()
    require(isinstance(settings, Mapping), "Continuation settings are missing")
    parent_settings = settings.get("parent_initialization")
    require(isinstance(parent_settings, Mapping) and parent_settings.get("enabled") is True,
            "A31/A32 completion requires enabled parent_initialization")
    require(parent_settings.get("optimizer_reset") is True,
            "A31/A32 requires a fresh optimizer")
    init_binding = selection.get("initialization")
    parent_binding = selection.get("parent_initialization")
    require(isinstance(init_binding, Mapping) and parent_binding == init_binding,
            "Selection does not bind one parent initialization receipt")
    init_path, init_sha = _file_binding(init_binding, "selection.initialization")
    init_payload = _read_json(init_path)
    require(init_payload.get("state") == "complete_parent_alignment_initialization"
            and init_payload.get("inherited_weights") is True
            and init_payload.get("optimizer_reset") is True
            and init_payload.get("scheduler_restored") is False,
            "Parent initialization receipt is not a complete strict continuation")
    require(init_payload.get("parent_checkpoint_sha256") == parent_settings.get("parent_checkpoint_sha256")
            and init_payload.get("parent_selection_sha256") == parent_settings.get("parent_selection_sha256"),
            "Parent initialization receipt differs from its configured parent")
    parent_checkpoint_path, parent_checkpoint_sha = _file_binding(
        {"path": init_payload.get("parent_checkpoint"),
         "sha256": init_payload.get("parent_checkpoint_sha256")},
        "initialization.parent_checkpoint",
    )
    parent_selection_path, parent_selection_sha = _file_binding(
        {"path": init_payload.get("parent_selection"),
         "sha256": init_payload.get("parent_selection_sha256")},
        "initialization.parent_selection",
    )
    parent_selection_payload = _read_json(parent_selection_path)
    selected_checkpoint = parent_selection_payload.get("checkpoint")
    require(isinstance(selected_checkpoint, str), "Parent selection lacks its checkpoint path")
    selected_checkpoint_path = Path(selected_checkpoint).expanduser()
    if not selected_checkpoint_path.is_absolute():
        selected_checkpoint_path = parent_selection_path.parent / selected_checkpoint_path
    require(selected_checkpoint_path.resolve() == parent_checkpoint_path
            and parent_selection_payload.get("checkpoint_sha256") == parent_checkpoint_sha,
            "Parent selection does not bind the complete parent checkpoint")
    if expected_parent_checkpoint_sha256 is not None:
        require(init_payload.get("parent_checkpoint_sha256") == expected_parent_checkpoint_sha256,
                "A31/A32 does not use the selected A12 parent checkpoint")
    if expected_parent_selection_sha256 is not None:
        require(init_payload.get("parent_selection_sha256") == expected_parent_selection_sha256,
                "A31/A32 does not use the selected A12 parent selection")
    if expected_model_config is not None:
        expected_model = _canonical_model_config(expected_model_config, "expected continuation model_config")
        require(_canonical_model_config(init_payload.get("model_config"),
                                        "parent initialization model_config") == expected_model,
                "Parent initialization model configuration differs from the runtime")
        require(_canonical_model_config(parent_selection_payload.get("model_config"),
                                        "parent selection model_config") == expected_model,
                "Parent selection model configuration differs from the runtime")
    optimizer_binding = selection.get("optimizer_initialization")
    optimizer_path, optimizer_sha = _file_binding(optimizer_binding, "selection.optimizer_initialization")
    optimizer_payload = _read_json(optimizer_path)
    require(optimizer_payload.get("state") == "complete_fresh_stage2_optimizer_initialization"
            and optimizer_payload.get("optimizer_state_entries") == 0
            and optimizer_payload.get("all_trainable") is True
            and optimizer_payload.get("scheduler_last_epoch") == 0,
            "Stage2 optimizer was not freshly initialized")
    _validate_fresh_optimizer_receipt(optimizer_payload)
    hashes = {
        str(init_path): init_sha, str(optimizer_path): optimizer_sha,
        str(parent_checkpoint_path): parent_checkpoint_sha,
        str(parent_selection_path): parent_selection_sha,
    }

    stage = selection.get("stages", {}).get("stage2")
    candidate_training = stage.get("candidate_training") if isinstance(stage, Mapping) else None
    require(isinstance(candidate_training, Mapping), "Continuation selection lacks candidate training summary")
    epochs = candidate_training.get("epochs")
    require(isinstance(epochs, list) and epochs, "Continuation candidate trajectory is empty")
    distillation = settings.get("candidate_distillation")
    distill_enabled = isinstance(distillation, Mapping) and distillation.get("enabled") is True
    for record in epochs:
        require(record.get("queries") == expected_train_queries
                and record.get("unique_queries") == expected_train_queries,
                "Continuation candidate epoch does not cover every training query")
        if not distill_enabled:
            require("distillation_loss_query_mean" not in record,
                    "A31 hard-only continuation unexpectedly contains a KD epoch field")
    if not distill_enabled:
        require(distillation in (None, {"enabled": False, "tau": DISTILLATION_TAU,
                                        "temperature": DISTILLATION_TEMPERATURE,
                                        "coefficient": DISTILLATION_LAMBDA}),
                "Disabled A31 contains an unexpected candidate-distillation configuration")
        require("distillation" not in candidate_training and "first_batch" not in candidate_training,
                "A31 hard-only continuation contains unexpected KD artifacts")
        return {"state": "complete_a31_continuation_audit", "distillation_enabled": False,
                "initialization": init_binding, "optimizer_initialization": optimizer_binding}, hashes

    require(isinstance(distillation, Mapping)
            and set(distillation) == {"enabled", "tau", "temperature", "coefficient"},
            "A32 candidate-distillation configuration has unknown fields")
    expected_receipt = candidate_training.get("distillation")
    require(isinstance(expected_receipt, Mapping), "A32 candidate trajectory lacks teacher receipt")
    require(selection.get("candidate_distillation") == expected_receipt,
            "A32 selection and stage teacher receipts differ")
    teacher_report = validate_distillation_receipt(
        expected_receipt, expected_candidate_metadata_sha256=expected_candidate_metadata_sha256,
        expected_queries=expected_train_queries, expected_width=expected_candidate_width,
        expected_teacher_checkpoints=expected_teacher_checkpoints,
        expected_teacher_selection_shas=expected_teacher_selection_shas,
        require_matrix_files=True, require_provenance=True,
    )
    first_batch = candidate_training.get("first_batch")
    require(isinstance(first_batch, Mapping) and isinstance(first_batch.get("path"), str),
            "A32 candidate trajectory lacks its first-batch receipt")
    require(expected_candidate_metadata is not None,
            "A32 audit requires the verified candidate metadata for first-batch source binding")
    first_path, first_sha = _file_binding(first_batch, "candidate_training.first_batch")
    hashes[str(first_path)] = first_sha
    order_path = directory / "candidate_training" / "stage2_epoch001.npy"
    require(order_path.is_file(), "A32 first candidate epoch query order is missing")
    order = np.load(order_path, allow_pickle=False)
    require(order.dtype == np.int64 and order.shape == (expected_train_queries,)
            and len(np.unique(order)) == expected_train_queries,
            "A32 first candidate epoch query order is incomplete")
    hashes[str(order_path)] = sha256_file(order_path)
    first_report, first_hashes = audit_first_batch(
        first_path, expected_raw_query_indices=order[:DEFAULT_BATCH_SIZE],
        expected_distillation_receipt=expected_receipt,
        expected_candidate_metadata_sha256=expected_candidate_metadata_sha256,
        candidate_metadata=expected_candidate_metadata,
        expected_batch_size=DEFAULT_BATCH_SIZE, expected_queries=expected_train_queries,
        expected_width=expected_candidate_width,
    )
    hashes.update(first_hashes)
    for record in epochs:
        value = _finite_float(record.get("distillation_loss_query_mean"),
                              "candidate epoch distillation_loss_query_mean", minimum=-1e-7)
        require(value >= -1e-7, "Candidate KD epoch loss is materially negative")
    return {
        "state": "complete_a32_candidate_distillation_audit", "distillation_enabled": True,
        "initialization": init_binding, "optimizer_initialization": optimizer_binding,
        "teachers": teacher_report, "first_batch": first_report,
        "epochs": [{"epoch": record.get("epoch"),
                     "distillation_loss_query_mean": record["distillation_loss_query_mean"]}
                    for record in epochs],
    }, hashes


__all__ = [
    "audit_continuation_run",
    "audit_first_batch",
    "require",
    "validate_distillation_receipt",
    "validate_teacher_binding",
]
