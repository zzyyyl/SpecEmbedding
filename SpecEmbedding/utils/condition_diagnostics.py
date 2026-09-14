"""CPU-only validation-condition diagnostics from persisted retrieval scores.

This module deliberately consumes saved validation score artifacts.  It never
loads a model, encodes a spectrum or molecule, reads test predictions, or
changes a candidate pool.  The command-line wrapper supplies immutable file
fingerprints; the array-level functions are also useful for synthetic tests.

The condition comparisons are descriptive.  In particular, a condition
association in the A13 rows cannot establish that an unobserved CE or
instrument feature would improve the A13 model, which only used adduct FiLM.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from SpecEmbedding.utils.retrieval_validation import PROTOCOL, retrieval_metrics, tensor_sha256

SCHEMA_VERSION = 1
TOP_K = (1, 5, 10, 20)
DEFAULT_EXCLUSIONS = (7686, 7687, 7688, 8464, 8465, 8466)
DEFAULT_SOURCE_QUERY_COUNT = 19429
DEFAULT_VALIDATION_QUERIES = 19423
CE_GROUPS = ("known", "missing")
ADDUCT_GROUPS = ("H", "Na", "other")
REQUIRED_INPUT_SHA_KEYS = frozenset({
    "a13_score", "a13_index", "fresh_a04_score", "fresh_a04_index",
    "a12_score", "a12_index", "metadata_tsv",
})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MISSING = {"", "na", "n/a", "nan", "none", "null", "unknown", "<unknown>"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of one immutable input file."""

    resolved = Path(path).expanduser().resolve()
    _require(resolved.is_file(), f"Input file is missing: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: str | Path, expected_sha256: str | None = None) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    observed = sha256_file(resolved)
    if expected_sha256 is not None:
        _require(isinstance(expected_sha256, str) and _SHA256.fullmatch(expected_sha256) is not None,
                 "Expected SHA-256 must be a lowercase hexadecimal digest")
        _require(observed == expected_sha256, f"Input SHA-256 mismatch: {resolved}")
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": observed}


def _reject_test_artifact(path: Path, payload: Mapping[str, Any] | None = None) -> None:
    """Reject explicit test artifacts while permitting a source TSV containing test rows.

    A source TSV may legitimately contain a ``test`` split; the TSV reader
    skips those rows.  This guard is for score/index artifacts, where accepting
    a test snapshot would silently violate the validation-only scope.
    """

    if payload is not None:
        for key in ("split", "dataset_split", "evaluation_split"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip().lower() == "test":
                raise ValueError(f"Test artifact is not accepted: {path}")
        if payload.get("test_evaluated") is True or payload.get("test_used_for_selection") is True:
            raise ValueError(f"Test artifact is not accepted: {path}")
    for part in path.parts:
        if part.lower() in {"test", "test_predictions", "test_prediction", "test_scores"}:
            raise ValueError(f"Test artifact is not accepted: {path}")
    if re.search(r"(?:^|[_-])test(?:[_-]|\.|$)", path.name.lower()):
        raise ValueError(f"Test artifact is not accepted: {path}")


def _to_numpy(value: Any, *, dtype: np.dtype | None = None, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    try:
        result = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is not an array") from error
    return result


def _as_int_indices(value: Any, name: str) -> np.ndarray:
    raw = _to_numpy(value, name=name)
    _require(raw.ndim == 1, f"{name} must be one-dimensional")
    _require(np.issubdtype(raw.dtype, np.integer), f"{name} must contain integer indices")
    result = raw.astype(np.int64, copy=False)
    _require(np.unique(result).size == result.size, f"{name} contains duplicate query indices")
    return result


def _tensor_hash(value: Any) -> str:
    return tensor_sha256(torch.as_tensor(value).detach().cpu())


def _canonical_identity(value: Any, *, name: str) -> str:
    _require(isinstance(value, str), f"{name} must be a string")
    result = value.strip()
    _require(result not in _MISSING, f"{name} is missing")
    return result.split("-", maxsplit=1)[0].upper()


def _identity_from_smiles(smiles: Any, *, name: str) -> str:
    _require(isinstance(smiles, str) and smiles.strip(), f"{name} has no identity or SMILES")
    from SpecEmbedding.utils.massspecgym_v15 import identity

    return _canonical_identity(identity(smiles.strip()), name=name)


def _index_identities(index: Mapping[str, Any], queries: int, *, label: str) -> tuple[str, ...]:
    for key in ("target_identity_2d", "query_identity_2d", "identity_2d"):
        values = index.get(key)
        if values is not None:
            values = list(values)
            _require(len(values) == queries, f"{label} index {key} length differs from query count")
            return tuple(_canonical_identity(value, name=f"{label} index {key}[{i}]")
                         for i, value in enumerate(values))

    sequences = index.get("sequences")
    if isinstance(sequences, Sequence) and not isinstance(sequences, (str, bytes)):
        _require(len(sequences) == queries, f"{label} index sequences differ from query count")
        result = []
        for i, sequence in enumerate(sequences):
            _require(isinstance(sequence, Mapping), f"{label} index sequence {i} is not a mapping")
            value = sequence.get("identity_2d") or sequence.get("inchikey_2d") or sequence.get("inchikey")
            result.append(_canonical_identity(value, name=f"{label} index sequence {i} identity")
                          if value not in (None, "")
                          else _identity_from_smiles(sequence.get("smiles"), name=f"{label} index sequence {i}"))
        return tuple(result)

    target_rows = index.get("query_target_rows")
    molecule_identities = index.get("mol_identity_2d")
    if target_rows is not None and molecule_identities is not None:
        rows = _to_numpy(target_rows, dtype=np.int64, name=f"{label} query_target_rows")
        ids = list(molecule_identities)
        _require(rows.shape == (queries,), f"{label} query_target_rows shape differs from query count")
        _require((rows >= 0).all() and (rows < len(ids)).all(), f"{label} query_target_rows is out of range")
        return tuple(_canonical_identity(ids[int(row)], name=f"{label} molecule identity") for row in rows)
    raise ValueError(f"{label} index has no auditable 2D query identity field")


def _expected_query_indices(
    expected_source_query_count: int | None,
    expected_validation_queries: int,
    exclusions: Sequence[int],
) -> np.ndarray:
    exclusion_set = set(int(value) for value in exclusions)
    _require(len(exclusion_set) == len(tuple(exclusions)), "Validation exclusions contain duplicates")
    _require(all(value >= 0 for value in exclusion_set), "Validation exclusions must be non-negative")
    if expected_source_query_count is None:
        result = np.arange(expected_validation_queries, dtype=np.int64)
    else:
        _require(expected_source_query_count >= expected_validation_queries, "Source query count is too small")
        result = np.asarray([i for i in range(expected_source_query_count) if i not in exclusion_set], dtype=np.int64)
        _require(result.size == expected_validation_queries,
                 "Source query count, exclusions and validation count disagree")
    return result


def _load_index(
    path: str | Path,
    *,
    label: str,
    expected_sha256: str | None,
    expected_indices: np.ndarray,
    expected_source_query_count: int | None,
    exclusions: Sequence[int],
) -> dict[str, Any]:
    record = _file_record(path, expected_sha256)
    resolved = Path(record["path"])
    _reject_test_artifact(resolved)
    try:
        payload = torch.load(resolved, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"Cannot load {label} validation index: {resolved}") from error
    _require(isinstance(payload, Mapping), f"{label} validation index is not a mapping")
    _reject_test_artifact(resolved, payload)
    _require(payload.get("protocol") == PROTOCOL, f"{label} index does not use the fixed v1.5 protocol")
    split = payload.get("split")
    if split is not None:
        _require(str(split).lower() in {"val", "validation"}, f"{label} index is not a validation artifact")
    raw_indices = _as_int_indices(payload.get("raw_query_indices"), f"{label} index raw_query_indices")
    _require(np.array_equal(raw_indices, expected_indices),
             f"{label} index raw_query_indices do not cover the effective validation split")
    if expected_source_query_count is not None and payload.get("source_query_count") is not None:
        _require(int(payload["source_query_count"]) == expected_source_query_count,
                 f"{label} index source query count differs from the fixed source")
    if payload.get("excluded_query_indices") is not None:
        declared_exclusions = tuple(sorted(int(value) for value in payload["excluded_query_indices"]))
        _require(declared_exclusions == tuple(sorted(int(value) for value in exclusions)),
                 f"{label} index exclusions differ from the fixed six-query exclusion")

    candidates = _to_numpy(payload.get("candidate_indices"), name=f"{label} index candidate_indices")
    positives = _to_numpy(payload.get("positive_mask"), name=f"{label} index positive_mask")
    _require(candidates.ndim == 2 and positives.shape == candidates.shape,
             f"{label} index candidate/positive shapes differ")
    _require(np.issubdtype(candidates.dtype, np.integer), f"{label} candidate_indices must be integers")
    _require(positives.dtype == np.bool_, f"{label} positive_mask must be boolean")
    _require(candidates.size > 0 and int(candidates.min()) >= -1,
             f"{label} candidate_indices contains an invalid negative value")
    valid = candidates >= 0
    _require(not np.any(positives & ~valid), f"{label} positive mask marks padding")
    identities = _index_identities(payload, len(raw_indices), label=label)
    return {
        "label": label,
        "path": record["path"],
        "record": record,
        "payload": payload,
        "raw_query_indices": raw_indices,
        "candidate_indices": candidates,
        "positive_mask": positives,
        "valid_mask": valid,
        "identities": identities,
        "candidate_indices_sha256": _tensor_hash(candidates),
        "positive_mask_sha256": _tensor_hash(positives),
        "raw_query_indices_sha256": _tensor_hash(raw_indices),
        "identity_sha256": _canonical_list_sha(identities),
    }


def _canonical_list_sha(values: Sequence[Any]) -> str:
    encoded = json.dumps(list(values), ensure_ascii=False, separators=(",", ":"), sort_keys=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _load_score(
    path: str | Path,
    *,
    label: str,
    expected_sha256: str | None,
    index: Mapping[str, Any],
) -> dict[str, Any]:
    record = _file_record(path, expected_sha256)
    resolved = Path(record["path"])
    _reject_test_artifact(resolved)
    try:
        payload = torch.load(resolved, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"Cannot load {label} score artifact: {resolved}") from error
    _require(isinstance(payload, Mapping), f"{label} score artifact is not a mapping")
    _reject_test_artifact(resolved, payload)
    _require(payload.get("protocol") == PROTOCOL, f"{label} scores do not use the fixed v1.5 protocol")

    raw_indices = _as_int_indices(payload.get("raw_query_indices"), f"{label} score raw_query_indices")
    _require(np.array_equal(raw_indices, index["raw_query_indices"]),
             f"{label} score raw_query_indices differ from its validation index")
    scores = _to_numpy(payload.get("scores"), name=f"{label} scores")
    _require(scores.ndim == 2 and scores.shape == index["candidate_indices"].shape,
             f"{label} scores shape differs from its validation index")
    _require(scores.dtype == np.float32, f"{label} scores must be float32")
    valid = index["valid_mask"]
    positives = index["positive_mask"]
    _require(np.isfinite(scores[valid]).all(), f"{label} has non-finite scores on valid candidates")

    metric_values, recomputed_ranks = retrieval_metrics(
        torch.as_tensor(scores), torch.as_tensor(positives), torch.as_tensor(valid), TOP_K
    )
    recomputed_ranks = recomputed_ranks.numpy().astype(np.int64, copy=False)
    saved_ranks_value = payload.get("ranks")
    if saved_ranks_value is not None:
        saved_ranks = _to_numpy(saved_ranks_value, name=f"{label} ranks")
        _require(saved_ranks.shape == (len(raw_indices),), f"{label} ranks shape differs from query count")
        _require(np.issubdtype(saved_ranks.dtype, np.integer), f"{label} ranks must be integers")
        _require(np.array_equal(saved_ranks.astype(np.int64, copy=False), recomputed_ranks),
                 f"{label} saved ranks do not reproduce from scores/index/masks")
    else:
        saved_ranks = recomputed_ranks

    binding = payload.get("retrieval_binding")
    if binding is not None:
        _require(isinstance(binding, Mapping), f"{label} retrieval_binding is not a mapping")
        expected_binding = {
            "queries": len(raw_indices),
            "raw_query_indices_sha256": index["raw_query_indices_sha256"],
            "candidate_indices_sha256": index["candidate_indices_sha256"],
            "positive_mask_sha256": index["positive_mask_sha256"],
            "scores_sha256": _tensor_hash(scores),
            "ranks_sha256": _tensor_hash(saved_ranks),
        }
        for key, value in expected_binding.items():
            if key in binding:
                _require(binding[key] == value, f"{label} retrieval binding differs for {key}")
    return {
        "label": label,
        "path": record["path"],
        "record": record,
        "payload": payload,
        "scores": scores,
        "ranks": saved_ranks,
        "raw_query_indices": raw_indices,
        "metrics": metric_values,
        "model_state_binding": payload.get("model_state_binding"),
    }


def _field(row: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        if name in row:
            return row[name]
    return None


def _is_missing(value: Any) -> bool:
    return value is None or str(value).strip().lower() in _MISSING


def _parse_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "known"}:
        return True
    if text in {"false", "0", "no", "n", "missing"}:
        return False
    raise ValueError(f"{name} is not a boolean condition: {value!r}")


def _condition_row(row: Mapping[str, str], raw_query_index: int) -> dict[str, Any]:
    identifier = _field(row, "identifier", "query_id", "id")
    _require(identifier is not None and identifier.strip(), "Validation metadata has a missing identifier")
    adduct = _field(row, "adduct", "observed_adduct")
    adduct_text = "<unknown>" if _is_missing(adduct) else str(adduct).strip()
    if adduct_text == "[M+Na]+":
        adduct_group = "Na"
    elif adduct_text == "[M+H]+":
        adduct_group = "H"
    else:
        adduct_group = "other"

    instrument = _field(row, "instrument", "instrument_type", "instrument_raw")
    instrument_text = "<unknown>" if instrument is None or not instrument.strip() else instrument.strip()
    instrument_key = instrument_text.lower()
    if instrument_key in _MISSING:
        instrument_text = "<unknown>"
    ce_names = ("collision_energy", "collision_energy_raw", "ce")
    ce_field_present = any(name in row for name in ce_names)
    ce_value = _field(row, *ce_names)
    parsed_ce = None
    if ce_field_present and not _is_missing(ce_value):
        try:
            parsed_ce = float(str(ce_value).strip())
        except (TypeError, ValueError) as error:
            raise ValueError(f"collision_energy is not a numeric finite value: {ce_value!r}") from error
        _require(np.isfinite(parsed_ce), f"collision_energy is not finite: {ce_value!r}")
    ce_flag_names = ("collision_energy_available", "ce_available", "collision_energy_known")
    ce_flag_present = any(name in row for name in ce_flag_names)
    ce_flag = _field(row, *ce_flag_names)
    if ce_flag_present:
        ce_known = _parse_bool(ce_flag, name="collision_energy_available")
        if ce_field_present:
            _require(ce_known == (parsed_ce is not None),
                     "collision_energy_available disagrees with collision_energy presence")
    elif ce_field_present:
        ce_known = parsed_ce is not None
    else:
        raise ValueError("Metadata row has neither collision_energy nor collision_energy_available")
    identity_names = ("identity_2d", "inchikey_2d", "inchikey")
    identity_field = next((name for name in identity_names if name in row), None)
    annotated_identity = None
    if identity_field is not None and not _is_missing(row.get(identity_field)):
        annotated_identity = _canonical_identity(
            row[identity_field], name=f"metadata row {raw_query_index} annotated identity"
        )
    smiles_names = ("smiles", "canonical_smiles", "structure")
    smiles_field = next((name for name in smiles_names if name in row), None)
    smiles = _field(row, *smiles_names)
    if not _is_missing(smiles):
        # The audited v1.5 identity protocol is the graph-derived 2D
        # InChIKey.  Keep a source annotation only as an audit comparison:
        # an inconsistent annotation must not replace the graph identity used
        # to bind the processed index.
        identity_value = _identity_from_smiles(smiles, name=f"metadata row {raw_query_index}")
        identity_source = f"{smiles_field}_graph" if smiles_field is not None else "smiles_graph"
        annotation_matches = (None if annotated_identity is None else annotated_identity == identity_value)
    else:
        _require(annotated_identity is not None,
                 f"metadata row {raw_query_index} lacks a 2D identity and reliable SMILES")
        identity_value = annotated_identity
        identity_source = f"{identity_field}_annotation" if identity_field is not None else "annotated_identity"
        annotation_matches = None
    return {
        "raw_query_index": int(raw_query_index),
        "identifier": identifier.strip(),
        "metadata_identity_2d": identity_value,
        "annotated_identity_2d": annotated_identity,
        "identity_source": identity_source,
        "identity_annotation_match": annotation_matches,
        "adduct": adduct_text,
        "adduct_group": adduct_group,
        "instrument": instrument_text,
        "instrument_group": instrument_text,
        "collision_energy_available": bool(ce_known),
        "ce_group": "known" if ce_known else "missing",
    }


def load_validation_metadata(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_indices: np.ndarray | None = None,
    expected_source_query_count: int | None = DEFAULT_SOURCE_QUERY_COUNT,
    expected_validation_queries: int = DEFAULT_VALIDATION_QUERIES,
    exclusions: Sequence[int] = DEFAULT_EXCLUSIONS,
) -> dict[str, Any]:
    """Load only train/validation rows from the official TSV metadata source."""

    record = _file_record(path, expected_sha256)
    resolved = Path(record["path"])
    _reject_test_artifact(resolved)
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        _require(reader.fieldnames is not None, f"Metadata TSV has no header: {resolved}")
        fields = set(reader.fieldnames)
        split_field = "split" if "split" in fields else "fold" if "fold" in fields else None
        _require(split_field is not None, "Metadata TSV must identify train/val/test split")
        raw_field = next((name for name in ("raw_query_index", "query_index", "spectrum_index") if name in fields), None)
        rows: dict[int, dict[str, Any]] = {}
        train_count = 0
        test_count = 0
        validation_position = 0
        excluded_rows_observed = 0
        exclusion_set = {int(value) for value in exclusions}
        for csv_row in reader:
            split = str(csv_row.get(split_field, "")).strip().lower()
            if split in {"valid", "validation"}:
                split = "val"
            if split == "test":
                test_count += 1
                continue
            _require(split in {"train", "val"}, f"Metadata TSV contains unsupported split: {split!r}")
            if split == "train":
                train_count += 1
                continue
            if raw_field is None:
                # The official v1.5 TSV has no raw_query_index column.  Its
                # validation order is the source val.pkl order, so derive the
                # index before applying the six fixed exclusions.
                raw_index = validation_position
            else:
                try:
                    raw_index = int(str(csv_row.get(raw_field, "")).strip())
                except ValueError as error:
                    raise ValueError("Validation metadata raw_query_index is not an integer") from error
            validation_position += 1
            if raw_index in exclusion_set:
                excluded_rows_observed += 1
                continue
            _require(raw_index not in rows, f"Metadata TSV repeats validation raw_query_index {raw_index}")
            rows[raw_index] = _condition_row(csv_row, raw_index)

    if raw_field is None and expected_source_query_count is not None:
        _require(validation_position == expected_source_query_count,
                 "Official TSV validation row count differs from the pinned 19429 source")
    if raw_field is not None and expected_source_query_count is not None:
        _require(validation_position in {expected_source_query_count, expected_validation_queries},
                 "Metadata raw-index TSV has neither the full val source nor the effective val row count")

    if expected_indices is None:
        expected_indices = _expected_query_indices(
            expected_source_query_count, expected_validation_queries, exclusions
        )
    expected_indices = np.asarray(expected_indices, dtype=np.int64)
    _require(np.array_equal(np.asarray(sorted(rows), dtype=np.int64), expected_indices),
             "Metadata TSV does not cover the complete effective validation split")
    ordered = [rows[int(index)] for index in expected_indices]
    identifiers = [row["identifier"] for row in ordered]
    _require(len(set(identifiers)) == len(identifiers), "Validation metadata identifiers are not unique")
    compared = [row for row in ordered if row["identity_annotation_match"] is not None]
    mismatches = [row for row in compared if not row["identity_annotation_match"]]
    identity_audit = {
        "protocol": "massspecgym_v15.identity_from_smiles_preferred",
        "effective_validation_rows": len(ordered),
        "rows_with_smiles_graph_identity": sum(row["identity_source"].endswith("_graph") for row in ordered),
        "rows_with_annotation": sum(row["annotated_identity_2d"] is not None for row in ordered),
        "annotation_compared_rows": len(compared),
        "annotation_matches": sum(row["identity_annotation_match"] for row in compared),
        "annotation_mismatches": len(mismatches),
        "annotation_missing": sum(row["annotated_identity_2d"] is None for row in ordered),
        "mismatch_records": [
            {
                "raw_query_index": int(row["raw_query_index"]),
                "identifier": row["identifier"],
                "annotated_identity_2d": row["annotated_identity_2d"],
                "computed_identity_2d": row["metadata_identity_2d"],
            }
            for row in mismatches
        ],
    }
    return {
        "record": record,
        "rows": ordered,
        "by_raw_query_index": rows,
        "train_rows_read": train_count,
        "test_rows_skipped": test_count,
        "validation_queries": len(ordered),
        "raw_query_indices_sha256": _canonical_list_sha(expected_indices.tolist()),
        "raw_query_index_source": "official_val_order" if raw_field is None else "provided_raw_query_index",
        "source_validation_rows": validation_position,
        "excluded_rows_observed": excluded_rows_observed,
        "identity_audit": identity_audit,
        "source_already_excluded": bool(
            raw_field is not None and validation_position == expected_validation_queries
            and excluded_rows_observed == 0
            and expected_source_query_count is not None
            and expected_source_query_count != expected_validation_queries
        ),
    }


def _validate_index_metadata_binding(index: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
    _require(np.array_equal(index["raw_query_indices"],
                            np.asarray([row["raw_query_index"] for row in metadata["rows"]], dtype=np.int64)),
             f"{index['label']} raw query order differs from metadata")
    for identity_value, row in zip(index["identities"], metadata["rows"], strict=True):
        _require(row["metadata_identity_2d"] is not None,
                 f"metadata lacks a bound 2D identity at raw query {row['raw_query_index']}")
        _require(identity_value == row["metadata_identity_2d"],
                 f"{index['label']} 2D identity differs from metadata at raw query {row['raw_query_index']}")


def _validate_same_a13_parent(a13: Mapping[str, Any], fresh: Mapping[str, Any]) -> None:
    for key in ("raw_query_indices", "candidate_indices", "valid_mask", "positive_mask", "identities"):
        left, right = a13[key], fresh[key]
        equal = np.array_equal(left, right) if isinstance(left, np.ndarray) else left == right
        _require(equal, f"A13 and fresh A04 differ in bound {key}")


def _rank_metrics(ranks: np.ndarray) -> dict[str, float]:
    ranks = np.asarray(ranks, dtype=np.int64)
    if not ranks.size:
        return {f"top{k}": None for k in TOP_K} | {"mrr": None}
    return {
        **{f"top{k}": float(((ranks > 0) & (ranks <= k)).mean()) for k in TOP_K},
        "mrr": float(np.where(ranks > 0, 1.0 / ranks.clip(min=1), 0.0).mean()),
    }


def _identity_equal_metrics(indices: Sequence[int], identities: Sequence[str], ranks: np.ndarray) -> dict[str, float]:
    by_identity: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        by_identity[identities[index]].append(index)
    if not by_identity:
        return {f"top{k}": None for k in TOP_K} | {"mrr": None}
    values = []
    for rows in by_identity.values():
        values.append(_rank_metrics(ranks[np.asarray(rows, dtype=np.int64)]))
    return {key: float(np.mean([row[key] for row in values])) for key in values[0]}


def _effect_metrics(indices: Sequence[int], a13_ranks: np.ndarray, fresh_ranks: np.ndarray) -> dict[str, float]:
    if not indices:
        return {f"top{k}": None for k in TOP_K} | {"mrr": None}
    idx = np.asarray(indices, dtype=np.int64)
    return {
        **{
            f"top{k}": float(
                (((a13_ranks[idx] > 0) & (a13_ranks[idx] <= k)).astype(float)
                 - ((fresh_ranks[idx] > 0) & (fresh_ranks[idx] <= k)).astype(float)).mean()
            )
            for k in TOP_K
        },
        "mrr": float(
            (np.where(a13_ranks[idx] > 0, 1.0 / a13_ranks[idx].clip(min=1), 0.0)
             - np.where(fresh_ranks[idx] > 0, 1.0 / fresh_ranks[idx].clip(min=1), 0.0)).mean()
        ),
    }


def _aggregate_group(
    indices: Sequence[int],
    *,
    total_queries: int,
    identities: Sequence[str],
    ranks: np.ndarray,
    a13_ranks: np.ndarray | None,
    fresh_ranks: np.ndarray | None,
) -> dict[str, Any]:
    rows = list(indices)
    return {
        "queries": len(rows),
        "identities": len({identities[i] for i in rows}),
        "denominator_coverage": float(len(rows) / total_queries),
        "metrics": _rank_metrics(ranks[np.asarray(rows, dtype=np.int64)]) if rows else _rank_metrics(np.asarray([], dtype=np.int64)),
        "identity_equal_metrics": _identity_equal_metrics(rows, identities, ranks),
        "a13_minus_fresh_a04_effect": (None if a13_ranks is None or fresh_ranks is None
                                       else _effect_metrics(rows, a13_ranks, fresh_ranks)),
    }


def _condition_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    ranks: np.ndarray,
    a13_ranks: np.ndarray | None,
    fresh_ranks: np.ndarray | None,
    identities: Sequence[str],
) -> dict[str, Any]:
    # These six cells are the pre-registered mutually exclusive main groups.
    # Emit all cells, including zero-query cells, so a missing category cannot
    # be mistaken for an omitted analysis.
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[(row["ce_group"], row["adduct_group"])].append(index)
    result: dict[str, Any] = {"ce_adduct": []}
    for ce_group in CE_GROUPS:
        for adduct_group in ADDUCT_GROUPS:
            key = (ce_group, adduct_group)
            group = _aggregate_group(
                buckets[key], total_queries=len(rows), identities=identities, ranks=ranks,
                a13_ranks=a13_ranks, fresh_ranks=fresh_ranks,
            )
            group["conditions"] = {"ce_group": ce_group, "adduct_group": adduct_group}
            result["ce_adduct"].append(group)

    # Instrument is reported as its original metadata category, independently
    # of the six main cells.  No instrument×CE×adduct scan is emitted.
    instrument_buckets: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        instrument_buckets[row["instrument_group"]].append(index)
    result["instrument"] = []
    for instrument_group in sorted(instrument_buckets):
        group = _aggregate_group(
            instrument_buckets[instrument_group], total_queries=len(rows), identities=identities,
            ranks=ranks, a13_ranks=a13_ranks, fresh_ranks=fresh_ranks,
        )
        group["conditions"] = {"instrument_group": instrument_group}
        result["instrument"].append(group)
    return result


def _row_signature(index: Mapping[str, Any], row: int) -> str:
    digest = hashlib.sha256()
    for key in ("candidate_indices", "valid_mask", "positive_mask"):
        value = np.ascontiguousarray(index[key][row])
        digest.update(key.encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _match_clusters(index: Mapping[str, Any]) -> dict[tuple[str, str], list[int]]:
    clusters: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row, identity_value in enumerate(index["identities"]):
        clusters[(identity_value, _row_signature(index, row))].append(row)
    return clusters


def _match_summary(index: Mapping[str, Any]) -> dict[str, Any]:
    clusters = _match_clusters(index)
    repeated = {key: value for key, value in clusters.items() if len(value) > 1}
    return {
        "queries": len(index["raw_query_indices"]),
        "identities": len(set(index["identities"])),
        "candidate_identity_clusters": len(clusters),
        "repeated_candidate_identity_clusters": len(repeated),
        "repeated_queries": sum(len(value) for value in repeated.values()),
        "repeated_identities": len({key[0] for key in repeated}),
        "repeated_query_coverage": float(sum(len(value) for value in repeated.values())
                                           / len(index["raw_query_indices"])),
        "repeated_identity_coverage": float(len({key[0] for key in repeated})
                                             / len(set(index["identities"]))),
    }


def _pair_contrast(
    index: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    ranks: np.ndarray,
    *,
    name: str,
    a_label: str,
    b_label: str,
    fixed_fields: Sequence[str],
    varying_field: str,
    effect_a13: np.ndarray | None,
) -> dict[str, Any]:
    clusters = _match_clusters(index)
    by_identity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    a_rows_all: set[int] = set()
    b_rows_all: set[int] = set()
    contributions = 0
    for (identity_value, _signature), cluster_rows in clusters.items():
        buckets: dict[tuple[Any, ...], dict[str, list[int]]] = defaultdict(lambda: {a_label: [], b_label: []})
        for row_index in cluster_rows:
            row = rows[row_index]
            fixed_key = tuple(row[field] for field in fixed_fields)
            varying = row[varying_field]
            if varying in {a_label, b_label}:
                buckets[fixed_key][varying].append(row_index)
        for fixed_key, sides in buckets.items():
            if not sides[a_label] or not sides[b_label]:
                continue
            contributions += 1
            a_indices, b_indices = sides[a_label], sides[b_label]
            a_rows_all.update(a_indices)
            b_rows_all.update(b_indices)
            by_identity[identity_value].append({
                "a": a_indices,
                "b": b_indices,
                "a_metrics": _rank_metrics(ranks[np.asarray(a_indices, dtype=np.int64)]),
                "b_metrics": _rank_metrics(ranks[np.asarray(b_indices, dtype=np.int64)]),
                "a_effect": None if effect_a13 is None else _rank_metrics_from_effect(
                    effect_a13[np.asarray(a_indices, dtype=np.int64)]
                ),
                "b_effect": None if effect_a13 is None else _rank_metrics_from_effect(
                    effect_a13[np.asarray(b_indices, dtype=np.int64)]
                ),
            })

    identity_results = []
    for identity_value, entries in by_identity.items():
        # Each candidate-set/condition cluster contributes once; repeated
        # spectra inside a cluster are averaged before identities are averaged.
        entry = {
            "identity": identity_value,
            "clusters": len(entries),
            "a_queries": len({row for item in entries for row in item["a"]}),
            "b_queries": len({row for item in entries for row in item["b"]}),
        }
        for side in ("a", "b"):
            for metric in (*[f"top{k}" for k in TOP_K], "mrr"):
                entry[f"{side}_{metric}"] = float(np.mean([item[f"{side}_metrics"][metric] for item in entries]))
                if effect_a13 is not None:
                    entry[f"{side}_effect_{metric}"] = float(
                        np.mean([item[f"{side}_effect"][metric] for item in entries])
                    )
        identity_results.append(entry)

    result: dict[str, Any] = {
        "name": name,
        "condition_a": a_label,
        "condition_b": b_label,
        "fixed_fields": list(fixed_fields),
        "varying_field": varying_field,
        "status": "matched" if identity_results else "no_overlap",
        "matched_clusters": contributions,
        "matched_identities": len(identity_results),
        "a_queries": len(a_rows_all),
        "b_queries": len(b_rows_all),
        "a_identity_count": len({value for value in by_identity if any(item["a"] for item in by_identity[value])}),
        "b_identity_count": len({value for value in by_identity if any(item["b"] for item in by_identity[value])}),
        "a_denominator_coverage": float(len(a_rows_all) / len(rows)),
        "b_denominator_coverage": float(len(b_rows_all) / len(rows)),
        "matched_union_denominator_coverage": float(len(a_rows_all | b_rows_all) / len(rows)),
        "descriptive_insufficient": (len(identity_results) < 20
                                      or len(a_rows_all | b_rows_all) < 100),
        "descriptive_limit": "fewer than 20 identities or 100 queries in the matched union" if (
            len(identity_results) < 20 or len(a_rows_all | b_rows_all) < 100
        ) else None,
    }
    metrics = (*[f"top{k}" for k in TOP_K], "mrr")
    result["condition_difference_a_minus_b"] = {
        metric: (None if not identity_results else float(
            np.mean([item[f"a_{metric}"] - item[f"b_{metric}"] for item in identity_results])
        )) for metric in metrics
    }
    if effect_a13 is not None:
        result["a13_minus_fresh_a04_effect_difference_a_minus_b"] = {
            metric: (None if not identity_results else float(
                np.mean([item[f"a_effect_{metric}"] - item[f"b_effect_{metric}"] for item in identity_results])
            )) for metric in metrics
        }
        result["a13_minus_fresh_a04_effect_by_condition"] = {
            side: {
                metric: (None if not identity_results else float(np.mean([item[f"{side}_effect_{metric}"]
                                                                             for item in identity_results])))
                for metric in metrics
            }
            for side in ("a", "b")
        }
    return result


def _rank_metrics_from_effect(effect: np.ndarray) -> dict[str, float]:
    effect = np.asarray(effect, dtype=np.float64)
    return {
        **{f"top{k}": float(effect[:, column].mean()) for column, k in enumerate(TOP_K)},
        "mrr": float(effect[:, len(TOP_K)].mean()),
    }


def _matched_diagnostics(
    index: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    ranks: np.ndarray,
    *,
    effect_a13: np.ndarray | None,
) -> dict[str, Any]:
    # The varying field is compared only after the other condition fields are
    # fixed.  Numeric CE is intentionally absent: known/missing is the audited
    # condition distinction, not a claim that CE values are comparable.
    contrasts = [
        _pair_contrast(index, rows, ranks, name="ce_known_vs_missing", a_label="known", b_label="missing",
                       fixed_fields=("adduct_group", "instrument_group"), varying_field="ce_group",
                       effect_a13=effect_a13),
        _pair_contrast(index, rows, ranks, name="orbitrap_vs_qtof", a_label="Orbitrap", b_label="QTOF",
                       fixed_fields=("adduct_group", "ce_group"), varying_field="instrument_group",
                       effect_a13=effect_a13),
        _pair_contrast(index, rows, ranks, name="adduct_h_vs_na", a_label="H", b_label="Na",
                       fixed_fields=("instrument_group", "ce_group"), varying_field="adduct_group",
                       effect_a13=effect_a13),
    ]
    return {"coverage": _match_summary(index), "contrasts": contrasts}


def _make_rows(
    metadata_rows: Sequence[Mapping[str, Any]],
    a13: Mapping[str, Any],
    fresh: Mapping[str, Any],
    a12: Mapping[str, Any],
    a13_scores: Mapping[str, Any],
    fresh_scores: Mapping[str, Any],
    a12_scores: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for i, metadata in enumerate(metadata_rows):
        row = dict(metadata)
        row["identity_2d"] = a13["identities"][i]
        row["rank_a13"] = int(a13_scores["ranks"][i])
        row["rank_fresh_a04"] = int(fresh_scores["ranks"][i])
        row["rank_a12_epoch022"] = int(a12_scores["ranks"][i])
        for label, ranks in (("a13", a13_scores["ranks"]), ("fresh_a04", fresh_scores["ranks"]),
                             ("a12_epoch022", a12_scores["ranks"])):
            rank = int(ranks[i])
            for k in TOP_K:
                row[f"{label}_top{k}"] = int(0 < rank <= k)
            row[f"{label}_mrr"] = float(1.0 / rank if rank > 0 else 0.0)
        for k in TOP_K:
            a13_hit, fresh_hit = row[f"a13_top{k}"], row[f"fresh_a04_top{k}"]
            row[f"a13_gain_top{k}"] = int(a13_hit and not fresh_hit)
            row[f"a13_loss_top{k}"] = int(fresh_hit and not a13_hit)
            row[f"a13_minus_fresh_top{k}"] = int(a13_hit - fresh_hit)
        row["a13_minus_fresh_mrr"] = row["a13_mrr"] - row["fresh_a04_mrr"]
        rows.append(row)
    return rows


def analyze_condition_artifacts(
    *,
    a13_score: str | Path,
    a13_index: str | Path,
    fresh_a04_score: str | Path,
    fresh_a04_index: str | Path,
    a12_score: str | Path,
    a12_index: str | Path,
    metadata_tsv: str | Path,
    expected_shas: Mapping[str, str] | None = None,
    fixture: bool = False,
    exclusions: Sequence[int] = DEFAULT_EXCLUSIONS,
    expected_source_query_count: int | None = DEFAULT_SOURCE_QUERY_COUNT,
    expected_validation_queries: int = DEFAULT_VALIDATION_QUERIES,
) -> dict[str, Any]:
    """Verify and analyze three saved validation score/index pairs."""

    expected_shas = {} if expected_shas is None else dict(expected_shas)
    missing_shas = sorted(key for key in REQUIRED_INPUT_SHA_KEYS
                          if not isinstance(expected_shas.get(key), str)
                          or _SHA256.fullmatch(expected_shas[key]) is None)
    _require(not missing_shas or fixture,
             "Seven expected input SHA-256 bindings are required; missing or invalid: "
             + ", ".join(missing_shas) + ". Use fixture=True only for synthetic tests.")
    expected_indices = _expected_query_indices(
        expected_source_query_count, expected_validation_queries, exclusions
    )
    metadata = load_validation_metadata(
        metadata_tsv,
        expected_sha256=expected_shas.get("metadata_tsv"),
        expected_indices=expected_indices,
        expected_source_query_count=expected_source_query_count,
        expected_validation_queries=expected_validation_queries,
        exclusions=exclusions,
    )
    index_specs = {
        "a13": (a13_index, expected_shas.get("a13_index")),
        "fresh_a04": (fresh_a04_index, expected_shas.get("fresh_a04_index")),
        "a12_epoch022": (a12_index, expected_shas.get("a12_index")),
    }
    indexes = {
        label: _load_index(path, label=label, expected_sha256=sha, expected_indices=expected_indices,
                           expected_source_query_count=expected_source_query_count, exclusions=exclusions)
        for label, (path, sha) in index_specs.items()
    }
    for index in indexes.values():
        _validate_index_metadata_binding(index, metadata)
    _validate_same_a13_parent(indexes["a13"], indexes["fresh_a04"])

    score_specs = {
        "a13": (a13_score, expected_shas.get("a13_score"), indexes["a13"]),
        "fresh_a04": (fresh_a04_score, expected_shas.get("fresh_a04_score"), indexes["fresh_a04"]),
        "a12_epoch022": (a12_score, expected_shas.get("a12_score"), indexes["a12_epoch022"]),
    }
    scores = {
        label: _load_score(path, label=label, expected_sha256=sha, index=index)
        for label, (path, sha, index) in score_specs.items()
    }
    _require(np.array_equal(scores["a13"]["raw_query_indices"], scores["fresh_a04"]["raw_query_indices"]),
             "A13 and fresh A04 score query orders differ")
    _require(np.array_equal(scores["a13"]["raw_query_indices"], indexes["a13"]["raw_query_indices"]),
             "A13 score/index query binding changed")
    rows = _make_rows(
        metadata["rows"], indexes["a13"], indexes["fresh_a04"], indexes["a12_epoch022"],
        scores["a13"], scores["fresh_a04"], scores["a12_epoch022"],
    )

    model_reports = {}
    for label in ("a13", "fresh_a04", "a12_epoch022"):
        # ``effect_rows`` below is the hit/MRR effect, rather than a rank
        # subtraction; it is constructed once after all three arrays bind.
        model_reports[label] = {
            "metrics": _rank_metrics(scores[label]["ranks"]),
            "queries": len(rows),
            "positive_queries": int(np.count_nonzero(indexes[label]["positive_mask"].any(axis=1))),
            "groups": None,
        }
    effect_array = np.column_stack([
        ((scores["a13"]["ranks"] > 0) & (scores["a13"]["ranks"] <= k)).astype(float)
        - ((scores["fresh_a04"]["ranks"] > 0) & (scores["fresh_a04"]["ranks"] <= k)).astype(float)
        for k in TOP_K
    ] + [
        np.where(scores["a13"]["ranks"] > 0, 1.0 / scores["a13"]["ranks"].clip(min=1), 0.0)
        - np.where(scores["fresh_a04"]["ranks"] > 0, 1.0 / scores["fresh_a04"]["ranks"].clip(min=1), 0.0)
    ])
    for label in model_reports:
        model_reports[label]["groups"] = _condition_groups(
            rows, ranks=scores[label]["ranks"],
            a13_ranks=scores["a13"]["ranks"] if label in {"a13", "fresh_a04"} else None,
            fresh_ranks=scores["fresh_a04"]["ranks"] if label in {"a13", "fresh_a04"} else None,
            identities=indexes[label]["identities"],
        )
        model_reports[label]["matched"] = _matched_diagnostics(
            indexes[label], rows, scores[label]["ranks"],
            effect_a13=effect_array if label in {"a13", "fresh_a04"} else None,
        )

    input_records = {
        "metadata_tsv": metadata["record"],
        **{f"{label}_index": indexes[label]["record"] for label in indexes},
        **{f"{label}_score": scores[label]["record"] for label in scores},
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "validation_only_saved_scores_cpu",
        "protocol": PROTOCOL,
        "test_evaluated": False,
        "forward_executed": False,
        "gpu_used": False,
        "selection_or_promotion": False,
        "source_split_policy": {
            "train_rows_read": metadata["train_rows_read"],
            "test_rows_skipped": metadata["test_rows_skipped"],
            "raw_query_index_source": metadata["raw_query_index_source"],
            "source_validation_rows": metadata["source_validation_rows"],
            "excluded_rows_observed": metadata["excluded_rows_observed"],
            "source_already_excluded": metadata["source_already_excluded"],
        },
        "identity_audit": metadata["identity_audit"],
        "validation": {
            "queries": len(rows),
            "source_query_count": expected_source_query_count,
            "excluded_query_indices": list(map(int, exclusions)),
            "raw_query_indices_sha256": metadata["raw_query_indices_sha256"],
        },
        "bindings": {
            "a13_fresh_a04_same_query_candidate_order_labels_masks": True,
            "a12_independent_index_binding": True,
            "a13_identity_sha256": indexes["a13"]["identity_sha256"],
            "fresh_a04_identity_sha256": indexes["fresh_a04"]["identity_sha256"],
            "a12_identity_sha256": indexes["a12_epoch022"]["identity_sha256"],
        },
        "inputs": input_records,
        "models": model_reports,
        "per_query_rows": rows,
        "interpretation_limits": [
            "Associations are descriptive and do not establish that CE or instrument inputs would improve A13.",
            "A13 only used observed adduct FiLM; CE comparisons are known versus missing, not numeric CE matching.",
            "Matched diagnostics require identical candidate indices, valid masks and positive masks within identity.",
            "Fewer than 20 identities or 100 queries in the matched union are descriptive-insufficient; no p-values are computed.",
            "No training, forward pass, test score, final decision or promotion is performed.",
        ],
    }


def _write_json_exclusive(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def write_condition_diagnostic(
    report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write summary/CSV/manifest to a fresh, non-overwriting directory."""

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing diagnostic output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    rows = list(report.get("per_query_rows", []))
    summary = {key: value for key, value in report.items() if key != "per_query_rows"}
    summary_path = output / "summary.json"
    _write_json_exclusive(summary_path, summary)

    field_names = [
        "raw_query_index", "identifier", "identity_2d", "annotated_identity_2d", "identity_source",
        "identity_annotation_match", "adduct", "adduct_group", "instrument",
        "instrument_group", "collision_energy_available", "ce_group", "rank_a13", "rank_fresh_a04",
        "rank_a12_epoch022",
    ]
    field_names.extend(f"{label}_top{k}" for label in ("a13", "fresh_a04", "a12_epoch022") for k in TOP_K)
    field_names.extend(f"{label}_mrr" for label in ("a13", "fresh_a04", "a12_epoch022"))
    field_names.extend(
        name for k in TOP_K for name in (f"a13_gain_top{k}", f"a13_loss_top{k}", f"a13_minus_fresh_top{k}")
    )
    field_names.append("a13_minus_fresh_mrr")
    csv_path = output / "per_query.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    outputs = {
        "summary.json": {"path": str(summary_path), "sha256": sha256_file(summary_path)},
        "per_query.csv": {"path": str(csv_path), "sha256": sha256_file(csv_path)},
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_cpu_saved_score_condition_diagnostic",
        "scope": report.get("scope"),
        "test_evaluated": False,
        "forward_executed": False,
        "selection_or_promotion": False,
        "argv": None if command is None else list(command),
        "identity_audit": report.get("identity_audit"),
        "inputs": report.get("inputs", {}),
        "outputs": outputs,
        "summary_sha256": outputs["summary.json"]["sha256"],
    }
    manifest_path = output / "manifest.json"
    _write_json_exclusive(manifest_path, manifest)
    return {
        "output_dir": str(output),
        "summary": str(summary_path),
        "per_query": str(csv_path),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
    }


def _expected_sha_args(args: Any) -> dict[str, str]:
    return {
        "a13_score": args.a13_score_sha256,
        "a13_index": args.a13_index_sha256,
        "fresh_a04_score": args.fresh_a04_score_sha256,
        "fresh_a04_index": args.fresh_a04_index_sha256,
        "a12_score": args.a12_score_sha256,
        "a12_index": args.a12_index_sha256,
        "metadata_tsv": args.metadata_tsv_sha256,
    }


def build_argument_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("a13", "fresh_a04", "a12"):
        parser.add_argument(f"--{label}-score", required=True, type=Path)
        parser.add_argument(f"--{label}-index", required=True, type=Path)
        parser.add_argument(f"--{label}-score-sha256", required=True)
        parser.add_argument(f"--{label}-index-sha256", required=True)
    parser.add_argument("--metadata-tsv", required=True, type=Path)
    parser.add_argument("--metadata-tsv-sha256", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-query-count", type=int, default=DEFAULT_SOURCE_QUERY_COUNT)
    parser.add_argument("--validation-queries", type=int, default=DEFAULT_VALIDATION_QUERIES)
    parser.add_argument("--exclusion", action="append", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    import sys

    parser = build_argument_parser()
    args = parser.parse_args(argv)
    exclusions = DEFAULT_EXCLUSIONS if args.exclusion is None else tuple(args.exclusion)
    report = analyze_condition_artifacts(
        a13_score=args.a13_score, a13_index=args.a13_index,
        fresh_a04_score=args.fresh_a04_score, fresh_a04_index=args.fresh_a04_index,
        a12_score=args.a12_score, a12_index=args.a12_index,
        metadata_tsv=args.metadata_tsv, expected_shas=_expected_sha_args(args),
        exclusions=exclusions, expected_source_query_count=args.source_query_count,
        expected_validation_queries=args.validation_queries,
    )
    result = write_condition_diagnostic(report, args.output_dir,
                                        command=list(sys.argv if argv is None else [sys.argv[0], *argv]))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


__all__ = [
    "DEFAULT_EXCLUSIONS", "DEFAULT_SOURCE_QUERY_COUNT", "DEFAULT_VALIDATION_QUERIES", "PROTOCOL",
    "analyze_condition_artifacts", "build_argument_parser", "load_validation_metadata", "main",
    "sha256_file", "write_condition_diagnostic",
]
