"""Static, score-aware sampling of natural negative 2D identities.

The builder consumes a complete, query-ordered ``float32`` score snapshot for
a verified :class:`TrainingCandidateIndex`. Candidate identities and source
entries are stored once per target row in compact NumPy arrays; only the
query-specific aggregate scores and ranking are stored per query. ``row``
creates a short-lived compatibility view, so a large pool does not retain one
Python object graph per query.

This module is CPU-only and deliberately independent of torch and GPU
runtimes. A pool is bound to the completed source epoch, an explicit future
epoch interval, checkpoint and metadata fingerprints, and a deterministic
pool version. Sampling has no source-order fallback.
"""

from __future__ import annotations

import hashlib
import json
import operator
import re
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any, ClassVar, Mapping

import numpy as np

from SpecEmbedding.utils.training_candidates import NegativeCandidates, TrainingCandidateIndex

POLICY = (
    "D31 model-score pool: exclude every positive 2D identity; aggregate each negative identity "
    "by mean(exp(scale * float32 score)); rank with float64 log-mean-exp and canonical identity "
    "tie-break; sample the configured ranked hard pool and uniformly fill from all unselected "
    "identities; shuffle identities; choose one source entry uniformly; "
    "SeedSequence(seed, epoch, raw_query_index)"
)
_IDENTITY_PATTERN = re.compile(r"^[A-Z]{14}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_MAX_CANDIDATES = 256
_MAX_NEGATIVE_IDENTITIES = 255
_QUERY_CHUNK = 1024
_MAPPING_PROXY_TYPE = type(MappingProxyType({}))

_POOL_ARRAY_FIELDS = (
    "raw_query_indices",
    "query_target_rows",
    "candidate_counts",
    "predicted_counts",
    "target_group_offsets",
    "group_identity_ids",
    "group_member_offsets",
    "member_columns",
    "member_molecule_indices",
    "member_source_positions",
    "query_group_offsets",
    "query_aggregates",
    "query_ranked_group_indices",
)
_POOL_STATE_FIELDS = (
    *_POOL_ARRAY_FIELDS,
    "identity_table",
    "pool_version",
    "source_epoch",
    "applicable_epoch_start",
    "applicable_epoch_end",
    "checkpoint_sha256",
    "metadata_sha256",
    "score_scale",
    "negative_count",
    "top_pool_size",
    "hard_count",
    "receipt",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    _require(result >= minimum, f"{name} must be at least {minimum}")
    return result


def _sha256(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _SHA256_PATTERN.fullmatch(value) is not None,
             f"{name} must be a lowercase SHA-256 hexadecimal string")
    return value


def _array(value: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    _require(isinstance(value, np.ndarray), f"{name} must be a NumPy array")
    if ndim is not None:
        _require(value.ndim == ndim, f"{name} must have {ndim} dimensions")
    return value


def _identity(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _IDENTITY_PATTERN.fullmatch(value) is not None,
             f"{name} must be a canonical 2D InChIKey block")
    return value


def _hash_array(value: np.ndarray, dtype: np.dtype[Any]) -> str:
    canonical = np.ascontiguousarray(value, dtype=dtype)
    digest = hashlib.sha256()
    digest.update(canonical.dtype.str.encode("ascii"))
    digest.update(json.dumps(canonical.shape, separators=(",", ":")).encode("ascii"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _readonly_copy(value: Any, dtype: np.dtype[Any]) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ScoreIdentityGroup:
    """One negative 2D identity in a short-lived query row view."""

    identity_2d: str
    aggregate_log_mean_exp: float
    molecule_indices: tuple[int, ...]
    source_positions: tuple[int, ...]

    @property
    def entry_count(self) -> int:
        return len(self.molecule_indices)


@dataclass(frozen=True)
class ModelScorePoolRow:
    """Short-lived immutable view of one query's score-ranked groups."""

    raw_query_index: int
    target_row: int
    candidate_count: int
    predicted_count: int
    groups: tuple[ScoreIdentityGroup, ...]
    ranked_group_indices: tuple[int, ...]

    @property
    def negative_identity_count(self) -> int:
        return len(self.groups)

    @property
    def negative_entry_count(self) -> int:
        return sum(group.entry_count for group in self.groups)

    @property
    def ranked_identities(self) -> tuple[str, ...]:
        return tuple(self.groups[index].identity_2d for index in self.ranked_group_indices)


@dataclass(frozen=True)
class ModelScorePool:
    """Compact immutable score pool and its provenance binding.

    ``target_group_offsets`` and the member arrays describe each target row's
    canonical identity layout once. ``query_group_offsets``,
    ``query_aggregates`` and ``query_ranked_group_indices`` carry only the
    query-specific score result. All arrays are made read-only in
    ``__post_init__`` and again after pickle reconstruction.
    """

    raw_query_indices: np.ndarray
    query_target_rows: np.ndarray
    candidate_counts: np.ndarray
    predicted_counts: np.ndarray
    target_group_offsets: np.ndarray
    group_identity_ids: np.ndarray
    group_member_offsets: np.ndarray
    member_columns: np.ndarray
    member_molecule_indices: np.ndarray
    member_source_positions: np.ndarray
    query_group_offsets: np.ndarray
    query_aggregates: np.ndarray
    query_ranked_group_indices: np.ndarray
    identity_table: tuple[str, ...]
    pool_version: str
    source_epoch: int
    applicable_epoch_start: int
    applicable_epoch_end: int
    checkpoint_sha256: str
    metadata_sha256: str
    score_scale: float
    negative_count: int
    top_pool_size: int
    hard_count: int
    receipt: Mapping[str, Any]

    _array_fields: ClassVar[tuple[str, ...]] = _POOL_ARRAY_FIELDS

    def __post_init__(self) -> None:
        self._freeze_arrays()
        if not isinstance(self.receipt, _MAPPING_PROXY_TYPE):
            object.__setattr__(self, "receipt", MappingProxyType(dict(self.receipt)))

    def _freeze_arrays(self) -> None:
        for name in _POOL_ARRAY_FIELDS:
            array = getattr(self, name)
            _require(isinstance(array, np.ndarray), f"Pool field {name} must be a NumPy array")
            array.setflags(write=False)

    def __getstate__(self) -> dict[str, Any]:
        """Make the mapping-proxy receipt pickleable without weakening read-only arrays."""
        state = {name: getattr(self, name) for name in _POOL_STATE_FIELDS}
        state["receipt"] = dict(self.receipt)
        return state

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        for name in _POOL_STATE_FIELDS:
            value = state[name]
            if name == "receipt":
                value = MappingProxyType(dict(value))
            object.__setattr__(self, name, value)
        self._freeze_arrays()

    def __len__(self) -> int:
        return len(self.raw_query_indices)

    def row(self, raw_query_index: int) -> ModelScorePoolRow:
        query = _integer(raw_query_index, "raw_query_index")
        _require(query < len(self), "Raw query index is outside the score pool")
        target = int(self.query_target_rows[query])
        target_start = int(self.target_group_offsets[target])
        target_end = int(self.target_group_offsets[target + 1])
        aggregate_start = int(self.query_group_offsets[query])
        aggregate_end = int(self.query_group_offsets[query + 1])
        groups: list[ScoreIdentityGroup] = []
        for local_group, group_index in enumerate(range(target_start, target_end)):
            member_start = int(self.group_member_offsets[group_index])
            member_end = int(self.group_member_offsets[group_index + 1])
            identity_code = int(self.group_identity_ids[group_index])
            groups.append(ScoreIdentityGroup(
                self.identity_table[identity_code],
                float(self.query_aggregates[aggregate_start + local_group]),
                tuple(int(value) for value in self.member_molecule_indices[member_start:member_end]),
                tuple(int(value) for value in self.member_source_positions[member_start:member_end]),
            ))
        ranked = tuple(int(value) for value in self.query_ranked_group_indices[aggregate_start:aggregate_end])
        result = ModelScorePoolRow(
            raw_query_index=query,
            target_row=target,
            candidate_count=int(self.candidate_counts[query]),
            predicted_count=int(self.predicted_counts[query]),
            groups=tuple(groups),
            ranked_group_indices=ranked,
        )
        _require(result.raw_query_index == query, "Score pool query order is corrupted")
        return result

    def sample(
        self,
        raw_query_index: int,
        *,
        negative_count: int,
        seed: int,
        epoch: int,
        pool_version: str,
    ) -> NegativeCandidates:
        """Sample one query after checking the immutable pool binding."""
        query = _integer(raw_query_index, "raw_query_index")
        _require(query < len(self), "Raw query index is outside the score pool")
        budget = _integer(negative_count, "negative_count", 1)
        seed = _integer(seed, "seed")
        epoch = _integer(epoch, "epoch", 1)
        _require(isinstance(pool_version, str) and pool_version == self.pool_version,
                 "Missing or stale model-score pool version")
        _require(self.applicable_epoch_start <= epoch <= self.applicable_epoch_end,
                 "Sampling epoch is outside the model-score pool validity interval")
        _require(budget == self.negative_count,
                 "Sampling budget does not match the model-score pool binding")

        target = int(self.query_target_rows[query])
        target_start = int(self.target_group_offsets[target])
        target_end = int(self.target_group_offsets[target + 1])
        available = target_end - target_start
        target_count = min(budget, available)
        if target_count == 0:
            molecules = _readonly_copy([], np.dtype(np.int32))
            positions = _readonly_copy([], np.dtype(np.int16))
            return NegativeCandidates(molecules, positions, ())

        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, query]))
        aggregate_start = int(self.query_group_offsets[query])
        ranked = self.query_ranked_group_indices[aggregate_start:aggregate_start + available]
        ranked_top = np.asarray(ranked[:min(self.top_pool_size, available)], dtype=np.int64)
        hard_take = min(self.hard_count, target_count, len(ranked_top))
        selected_top = rng.choice(ranked_top, size=hard_take, replace=False)
        selected = np.asarray(selected_top, dtype=np.int64)
        selected_mask = np.zeros(available, dtype=np.bool_)
        selected_mask[selected] = True
        remaining = np.flatnonzero(~selected_mask)
        fill_count = target_count - len(selected)
        if fill_count:
            selected = np.concatenate((selected, rng.choice(remaining, size=fill_count, replace=False)))
        selected = np.asarray(rng.permutation(selected), dtype=np.int64)

        molecules_list: list[int] = []
        positions_list: list[int] = []
        identities: list[str] = []
        for local_group in selected.tolist():
            group_index = target_start + int(local_group)
            member_start = int(self.group_member_offsets[group_index])
            member_end = int(self.group_member_offsets[group_index + 1])
            entry = int(rng.integers(member_end - member_start))
            molecules_list.append(int(self.member_molecule_indices[member_start + entry]))
            positions_list.append(int(self.member_source_positions[member_start + entry]))
            identity_code = int(self.group_identity_ids[group_index])
            identities.append(self.identity_table[identity_code])

        molecules = _readonly_copy(molecules_list, np.dtype(np.int32))
        positions = _readonly_copy(positions_list, np.dtype(np.int16))
        return NegativeCandidates(molecules, positions, tuple(identities))


def _validate_index(index: Any) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    _require(isinstance(index, TrainingCandidateIndex),
             "model-score pools require a verified TrainingCandidateIndex")
    metadata = index.metadata
    required = {
        "candidate_indices", "source_positions", "positive_mask", "query_target_rows", "raw_query_indices",
        "target_identity_2d", "mol_identity_2d",
    }
    _require(required <= set(metadata), "Training candidate metadata is incomplete for score sampling")
    ids = _array(metadata["candidate_indices"], "candidate_indices", ndim=2)
    positions = _array(metadata["source_positions"], "source_positions", ndim=2)
    positives = _array(metadata["positive_mask"], "positive_mask", ndim=2)
    query_rows = _array(metadata["query_target_rows"], "query_target_rows", ndim=1)
    metadata_queries = _array(metadata["raw_query_indices"], "metadata raw_query_indices", ndim=1)
    _require(ids.shape == positions.shape == positives.shape and ids.shape[1] > 0
             and ids.shape[1] <= _MAX_CANDIDATES, "Invalid candidate matrix shape")
    _require(ids.dtype.kind in "iu" and positions.dtype.kind in "iu" and positives.dtype == np.bool_,
             "Candidate arrays have invalid dtypes")
    _require(query_rows.dtype.kind in "iu" and metadata_queries.dtype.kind in "iu",
             "Query mapping arrays have invalid dtypes")
    query_count = len(index)
    _require(query_count > 0 and ids.shape[0] > 0 and len(query_rows) == query_count
             and len(metadata_queries) == query_count,
             "Training candidate query count is incomplete")
    expected_queries = np.arange(query_count, dtype=metadata_queries.dtype)
    _require(np.array_equal(metadata_queries, expected_queries),
             "Metadata raw_query_indices must cover the complete split in order")
    _require(query_rows.min() >= 0 and query_rows.max() < ids.shape[0],
             "query_target_rows contains an invalid target row")
    if np.any(ids < -1):
        raise ValueError("candidate_indices contains an invalid negative index")
    mol_identity = metadata["mol_identity_2d"]
    target_identity = metadata["target_identity_2d"]
    _require(isinstance(mol_identity, (list, tuple)) and isinstance(target_identity, (list, tuple)),
             "Identity inventories must be ordered lists or tuples")
    _require(len(mol_identity) > 0 and len(target_identity) == ids.shape[0],
             "Identity inventories do not match candidate metadata")
    for ordinal, identity in enumerate(mol_identity):
        _identity(identity, f"mol_identity_2d[{ordinal}]")
    for ordinal, identity in enumerate(target_identity):
        _identity(identity, f"target_identity_2d[{ordinal}]")
    for row in range(ids.shape[0]):
        valid = ids[row] >= 0
        _require(valid.any(), f"Candidate target row {row} has no natural source entry")
        first_padding = np.flatnonzero(~valid)
        if len(first_padding):
            padding_start = int(first_padding[0])
            _require(not valid[padding_start:].any(), "Candidate padding must be trailing")
            _require(np.all(positions[row, padding_start:] == -1)
                     and not positives[row, padding_start:].any(),
                     "Candidate padding must use position -1 and positive=false")
        # Cast before the subtraction: unsigned source-position arrays must not
        # wrap around and turn a descending source order into a false pass.
        valid_positions = np.asarray(positions[row, valid], dtype=np.int64)
        _require(np.all(valid_positions >= 0)
                 and valid_positions.max() < _MAX_CANDIDATES
                 and (len(valid_positions) == 1 or np.all(np.diff(valid_positions) > 0)),
                 "Candidate source positions must preserve strict source order")
        valid_ids = ids[row, valid]
        _require(valid_ids.max() < len(mol_identity), "candidate_indices references an unknown molecule")
        expected_positive = np.asarray(
            [mol_identity[int(molecule)] == target_identity[row] for molecule in valid_ids], dtype=np.bool_
        )
        _require(np.array_equal(positives[row, valid], expected_positive),
                 f"Positive mask/target identity mismatch at target row {row}")
        _require(expected_positive.any(), f"Target row {row} has no natural positive identity")
    provenance = getattr(index, "provenance", None)
    _require(isinstance(provenance, Mapping) and isinstance(provenance.get("sha256"), str),
             "TrainingCandidateIndex is missing its verified metadata SHA")
    return metadata, ids, positions, query_rows


def _canonical_groups(
    metadata: Mapping[str, Any],
    candidate_ids: np.ndarray,
    target_row: int,
    identity_to_code: dict[str, int],
    identity_table: list[str],
    *,
    register: bool,
) -> list[tuple[int, list[int]]]:
    """Return one target row's canonical group layout as a temporary list."""
    mol_identity = metadata["mol_identity_2d"]
    target_key = metadata["target_identity_2d"][target_row]
    by_identity: dict[str, list[int]] = {}
    for column in np.flatnonzero(candidate_ids[target_row] >= 0).tolist():
        key = mol_identity[int(candidate_ids[target_row, column])]
        if key != target_key:
            by_identity.setdefault(key, []).append(int(column))
    groups: list[tuple[int, list[int]]] = []
    for key in sorted(by_identity):
        if register:
            code = identity_to_code.get(key)
            if code is None:
                code = len(identity_table)
                identity_to_code[key] = code
                identity_table.append(key)
        else:
            _require(key in identity_to_code, "Internal identity layout registration mismatch")
            code = identity_to_code[key]
        groups.append((int(code), by_identity[key]))
    return groups


def _build_shared_layout(
    metadata: Mapping[str, Any],
    candidate_ids: np.ndarray,
    source_positions: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], np.ndarray
]:
    """Build compact target-row identity/member arrays with no persistent row objects."""
    target_count = candidate_ids.shape[0]
    identity_to_code: dict[str, int] = {}
    identity_table: list[str] = []
    target_group_counts = np.zeros(target_count, dtype=np.int32)
    target_member_counts = np.zeros(target_count, dtype=np.int32)
    for target_row in range(target_count):
        groups = _canonical_groups(
            metadata, candidate_ids, target_row, identity_to_code, identity_table, register=True
        )
        target_group_counts[target_row] = len(groups)
        target_member_counts[target_row] = sum(len(columns) for _, columns in groups)

    target_group_offsets = np.empty(target_count + 1, dtype=np.int64)
    target_group_offsets[0] = 0
    np.cumsum(target_group_counts, dtype=np.int64, out=target_group_offsets[1:])
    group_total = int(target_group_offsets[-1])
    target_member_offsets = np.empty(group_total + 1, dtype=np.int64)
    target_member_offsets[0] = 0
    group_identity_ids = np.empty(group_total, dtype=np.int32)
    member_total = int(target_member_counts.sum(dtype=np.int64))
    member_columns = np.empty(member_total, dtype=np.int16)
    member_molecules = np.empty(member_total, dtype=np.int32)
    member_positions = np.empty(member_total, dtype=np.int16)

    group_cursor = 0
    member_cursor = 0
    for target_row in range(target_count):
        groups = _canonical_groups(
            metadata, candidate_ids, target_row, identity_to_code, identity_table, register=False
        )
        for identity_code, columns in groups:
            group_identity_ids[group_cursor] = identity_code
            target_member_offsets[group_cursor] = member_cursor
            end = member_cursor + len(columns)
            columns_array = np.asarray(columns, dtype=np.int16)
            member_columns[member_cursor:end] = columns_array
            member_molecules[member_cursor:end] = candidate_ids[target_row, columns_array]
            member_positions[member_cursor:end] = np.asarray(
                source_positions[target_row, columns_array], dtype=np.int16
            )
            member_cursor = end
            group_cursor += 1
        target_member_offsets[group_cursor] = member_cursor
    _require(group_cursor == group_total and member_cursor == member_total,
             "Internal compact identity layout count mismatch")
    for array in (
        target_group_offsets, group_identity_ids, target_member_offsets,
        member_columns, member_molecules, member_positions,
    ):
        array.setflags(write=False)
    return (
        target_group_offsets,
        group_identity_ids,
        target_member_offsets,
        member_columns,
        member_molecules,
        member_positions,
        tuple(identity_table),
        target_group_counts,
    )


def _aggregate_query_scores(
    scores: np.ndarray,
    score_scale: float,
    query_target_rows: np.ndarray,
    target_group_offsets: np.ndarray,
    group_member_offsets: np.ndarray,
    member_columns: np.ndarray,
    target_group_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorize group log-mean-exp by target row and bounded query chunks."""
    query_count = len(query_target_rows)
    query_group_counts = target_group_counts[query_target_rows]
    query_group_offsets = np.empty(query_count + 1, dtype=np.int64)
    query_group_offsets[0] = 0
    np.cumsum(query_group_counts, dtype=np.int64, out=query_group_offsets[1:])
    aggregate_total = int(query_group_offsets[-1])
    query_aggregates = np.empty(aggregate_total, dtype=np.float64)
    query_ranked = np.empty(aggregate_total, dtype=np.int32)

    # Sorting once avoids scanning all queries for every target row while
    # retaining the original raw-query order in the output arrays.
    query_order = np.argsort(query_target_rows, kind="stable")
    sorted_targets = query_target_rows[query_order]
    boundary = np.flatnonzero(np.diff(sorted_targets)) + 1 if query_count > 1 else np.empty(0, dtype=np.int64)
    segment_starts = np.concatenate((np.asarray([0], dtype=np.int64), boundary))
    segment_ends = np.concatenate((boundary, np.asarray([query_count], dtype=np.int64)))
    for segment_start, segment_end in zip(segment_starts, segment_ends, strict=True):
        target_row = int(sorted_targets[int(segment_start)])
        group_start = int(target_group_offsets[target_row])
        group_end = int(target_group_offsets[target_row + 1])
        group_count = group_end - group_start
        if group_count == 0:
            continue
        member_start = int(group_member_offsets[group_start])
        member_end = int(group_member_offsets[group_end])
        columns = np.asarray(member_columns[member_start:member_end], dtype=np.intp)
        local_starts = np.asarray(
            group_member_offsets[group_start:group_end + 1] - member_start, dtype=np.intp
        )
        counts = np.diff(local_starts).astype(np.float64)
        for chunk_start in range(int(segment_start), int(segment_end), _QUERY_CHUNK):
            chunk_end = min(chunk_start + _QUERY_CHUNK, int(segment_end))
            queries = query_order[chunk_start:chunk_end]
            block = scores[queries][:, columns]
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                    scaled = block.astype(np.float64, copy=False) * score_scale
                    maxima = np.maximum.reduceat(scaled, local_starts[:-1], axis=1)
                    centered = scaled - np.repeat(maxima, np.diff(local_starts), axis=1)
                    sums = np.add.reduceat(np.exp(centered), local_starts[:-1], axis=1)
                    aggregates = maxima + np.log(sums / counts[None, :])
            except FloatingPointError as error:
                raise ValueError("Scaled scores cannot be represented as finite log-mean-exp values") from error
            _require(np.isfinite(aggregates).all(), "Aggregated score values must remain finite")
            rankings = np.argsort(-aggregates, axis=1, kind="stable").astype(np.int32, copy=False)
            for offset, query_value in enumerate(queries.tolist()):
                aggregate_start = int(query_group_offsets[query_value])
                aggregate_end = int(query_group_offsets[query_value + 1])
                query_aggregates[aggregate_start:aggregate_end] = aggregates[offset]
                query_ranked[aggregate_start:aggregate_end] = rankings[offset]
    query_group_offsets.setflags(write=False)
    query_aggregates.setflags(write=False)
    query_ranked.setflags(write=False)
    return query_group_offsets, query_aggregates, query_ranked


def build_model_score_pool(
    index: TrainingCandidateIndex,
    scores: np.ndarray,
    prediction_mask: np.ndarray,
    raw_query_indices: np.ndarray,
    query_target_rows: np.ndarray,
    *,
    score_scale: float,
    source_epoch: int,
    checkpoint_sha256: str,
    metadata_sha256: str,
    applicable_epoch_start: int | None = None,
    applicable_epoch_end: int | None = None,
    negative_count: int = 16,
    top_pool_size: int = 32,
    hard_count: int = 8,
) -> ModelScorePool:
    """Build an immutable D31 score pool from a complete score snapshot."""
    metadata, candidate_ids, source_positions, metadata_rows = _validate_index(index)
    raw_queries = _array(raw_query_indices, "raw_query_indices", ndim=1)
    explicit_rows = _array(query_target_rows, "query_target_rows", ndim=1)
    _require(raw_queries.dtype.kind in "iu" and explicit_rows.dtype.kind in "iu",
             "Score snapshot query bindings must be integer arrays")
    _require(np.array_equal(raw_queries, metadata["raw_query_indices"]),
             "Score snapshot raw_query_indices are missing, duplicated, or out of order")
    _require(np.array_equal(explicit_rows, metadata_rows),
             "Score snapshot target-row mapping differs from the verified candidate index")
    score_array = _array(scores, "scores", ndim=2)
    mask_array = _array(prediction_mask, "prediction_mask", ndim=2)
    _require(score_array.shape == mask_array.shape == (len(index), candidate_ids.shape[1]),
             "Scores and prediction mask must cover every raw query and candidate column")
    _require(score_array.dtype == np.dtype(np.float32) and mask_array.dtype == np.bool_,
             "Scores must be exactly NumPy float32 and prediction_mask must be boolean")
    if isinstance(score_scale, (bool, np.bool_)) or not isinstance(score_scale, Real):
        raise ValueError("score_scale must be a positive finite real number")
    scale = float(score_scale)
    _require(np.isfinite(scale) and scale > 0.0, "score_scale must be a positive finite real number")
    source_epoch = _integer(source_epoch, "source_epoch", 0)
    _require(applicable_epoch_start is not None and applicable_epoch_end is not None,
             "applicable_epoch_start and applicable_epoch_end must be explicit")
    start = _integer(applicable_epoch_start, "applicable_epoch_start", 1)
    end = _integer(applicable_epoch_end, "applicable_epoch_end", 1)
    _require(source_epoch < start <= end,
             "source_epoch must be completed before the applicable epoch interval")
    checkpoint_sha256 = _sha256(checkpoint_sha256, "checkpoint_sha256")
    metadata_sha256 = _sha256(metadata_sha256, "metadata_sha256")
    _require(index.provenance.get("sha256") == metadata_sha256,
             "metadata_sha256 does not match the verified TrainingCandidateIndex")
    negative_count = _integer(negative_count, "negative_count", 1)
    top_pool_size = _integer(top_pool_size, "top_pool_size", 1)
    hard_count = _integer(hard_count, "hard_count", 1)
    _require(negative_count <= _MAX_NEGATIVE_IDENTITIES and top_pool_size <= _MAX_NEGATIVE_IDENTITIES
             and hard_count <= top_pool_size and hard_count <= negative_count,
             "Score sampling budget exceeds the 255-identity model-score protocol")

    # Do not coerce an input score dtype: float16/float64 snapshots would be a
    # different score source and must fail before any pool material is built.
    scores32 = np.ascontiguousarray(score_array)
    mask = np.ascontiguousarray(mask_array)
    valid_by_target = candidate_ids >= 0
    for query, row_value in enumerate(explicit_rows.tolist()):
        row = int(row_value)
        valid = valid_by_target[row]
        padding = ~valid
        _require(np.all(mask[query, valid]), f"Query {query} has an unpredicted valid candidate")
        _require(np.isfinite(scores32[query, valid]).all(), f"Query {query} has a non-finite valid score")
        _require(not mask[query, padding].any() and np.isnan(scores32[query, padding]).all(),
                 f"Query {query} padding must be NaN and unpredicted")

    (
        target_group_offsets,
        group_identity_ids,
        group_member_offsets,
        member_columns,
        member_molecules,
        member_positions,
        identity_table,
        target_group_counts,
    ) = _build_shared_layout(metadata, candidate_ids, source_positions)
    query_targets = _readonly_copy(explicit_rows, np.dtype(np.int32))
    query_offsets, query_aggregates, query_ranked = _aggregate_query_scores(
        scores32, scale, query_targets, target_group_offsets, group_member_offsets,
        member_columns, target_group_counts,
    )
    candidate_counts = _readonly_copy(valid_by_target[query_targets].sum(axis=1), np.dtype(np.int16))
    predicted_counts = _readonly_copy(
        np.logical_and(mask, valid_by_target[query_targets]).sum(axis=1), np.dtype(np.int16)
    )
    raw_query_array = _readonly_copy(raw_queries, np.dtype(np.int32))

    score_sha256 = _hash_array(scores32, np.dtype("<f4"))
    mask_sha256 = _hash_array(mask, np.dtype("|b1"))
    header = {
        "schema_version": 2,
        "policy": POLICY,
        "source_epoch": source_epoch,
        "applicable_epoch_start": start,
        "applicable_epoch_end": end,
        "checkpoint_sha256": checkpoint_sha256,
        "metadata_sha256": metadata_sha256,
        "raw_query_count": len(index),
        "candidate_width": candidate_ids.shape[1],
        "score_scale": repr(scale),
        "score_dtype": "float32",
        "prediction_mask_dtype": "bool",
        "scores_sha256": score_sha256,
        "prediction_mask_sha256": mask_sha256,
        "negative_count": negative_count,
        "top_pool_size": top_pool_size,
        "hard_count": hard_count,
    }
    pool_version = hashlib.sha256(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    shared_arrays = (
        target_group_offsets, group_identity_ids, group_member_offsets,
        member_columns, member_molecules, member_positions,
    )
    query_arrays = (
        raw_query_array, query_targets, candidate_counts, predicted_counts,
        query_offsets, query_aggregates, query_ranked,
    )
    shared_numpy_bytes = int(sum(array.nbytes for array in shared_arrays))
    query_numpy_bytes = int(sum(array.nbytes for array in query_arrays))
    identity_utf8_bytes = int(sum(len(identity.encode("ascii")) for identity in identity_table))
    storage_bytes = shared_numpy_bytes + query_numpy_bytes + identity_utf8_bytes
    query_count = len(index)
    max_groups = int(target_group_counts.max(initial=0))
    receipt = MappingProxyType({
        **header,
        "state": "complete",
        "artifact_kind": "static_score_pool_construction",
        "forward_source_verified": False,
        "checkpoint_sha256_binding_only": True,
        "score_source_note": "Caller-provided snapshot binding; checkpoint forward provenance is audited independently",
        "pool_version": pool_version,
        "valid_candidates_finite": True,
        "valid_candidates_predicted": True,
        "padding_requires_nan_unpredicted": True,
        "candidate_index_metadata_sha256": metadata_sha256,
        "query_target_rows_sha256": _hash_array(query_targets, np.dtype("<i8")),
        "raw_query_indices_sha256": _hash_array(raw_query_array, np.dtype("<i8")),
        "shared_target_row_count": int(candidate_ids.shape[0]),
        "shared_target_group_count": int(len(group_identity_ids)),
        "shared_source_entry_count": int(len(member_columns)),
        "query_group_count_total": int(len(query_aggregates)),
        "query_group_count_max": max_groups,
        "shared_numpy_bytes": shared_numpy_bytes,
        "query_numpy_bytes": query_numpy_bytes,
        "identity_table_utf8_bytes": identity_utf8_bytes,
        "compact_storage_bytes": storage_bytes,
        "query_arrays_average_bytes_per_query": query_numpy_bytes / query_count,
        "query_rank_aggregate_upper_bound_bytes": max_groups * (
            query_aggregates.dtype.itemsize + query_ranked.dtype.itemsize
        ),
        "storage_measurement": "compact NumPy payload accounting; no full-scale build benchmark",
    })
    return ModelScorePool(
        raw_query_indices=raw_query_array,
        query_target_rows=query_targets,
        candidate_counts=candidate_counts,
        predicted_counts=predicted_counts,
        target_group_offsets=target_group_offsets,
        group_identity_ids=group_identity_ids,
        group_member_offsets=group_member_offsets,
        member_columns=member_columns,
        member_molecule_indices=member_molecules,
        member_source_positions=member_positions,
        query_group_offsets=query_offsets,
        query_aggregates=query_aggregates,
        query_ranked_group_indices=query_ranked,
        identity_table=identity_table,
        pool_version=pool_version,
        source_epoch=source_epoch,
        applicable_epoch_start=start,
        applicable_epoch_end=end,
        checkpoint_sha256=checkpoint_sha256,
        metadata_sha256=metadata_sha256,
        score_scale=scale,
        negative_count=negative_count,
        top_pool_size=top_pool_size,
        hard_count=hard_count,
        receipt=receipt,
    )


__all__ = [
    "POLICY",
    "ModelScorePool",
    "ModelScorePoolRow",
    "ScoreIdentityGroup",
    "build_model_score_pool",
]
