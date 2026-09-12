"""A22 score-pool bindings for natural candidate training.

The model-score builder lives in :mod:`model_score_sampling` and remains a
CPU-only, immutable artifact builder.  This module adds the training-time
binding around that artifact: the first warmup epochs delegate byte-for-byte
to the verified source-order sampler, and later epochs require an explicitly
installed pool whose source epoch and validity interval are contiguous.  A
missing or stale pool is an error; there is no silent uniform fallback after
warmup.

The file helpers use exclusive creation.  A truncated or otherwise partial
pickle is rejected on load and an existing path is never overwritten.
"""

from __future__ import annotations

import hashlib
import operator
import os
import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from SpecEmbedding.utils.model_score_sampling import ModelScorePool
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


@dataclass(frozen=True)
class ScorePoolRefreshResult:
    """A complete pool together with the scorer's auditable forward receipt."""

    pool: ModelScorePool
    receipt: Mapping[str, Any]

SCORE_POOL_POLICY = (
    "A22 model-score pool: epochs through warmup use verified source-order uniform sampling; "
    "later epochs exclude every positive 2D identity, use the bound immutable model-score "
    "pool, and fail closed when its source epoch, interval, metadata, or pool version differs"
)
_SHA256_LENGTH = 64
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
    _require(
        isinstance(value, str)
        and len(value) == _SHA256_LENGTH
        and all(character in "0123456789abcdef" for character in value),
        f"{name} must be a lowercase SHA-256 hexadecimal string",
    )
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_pool_payload(pool: Any) -> ModelScorePool:
    """Reject malformed or partial pool objects before they reach workers."""

    if not isinstance(pool, ModelScorePool):
        raise ValueError("Score-pool artifact does not contain a ModelScorePool")
    receipt = pool.receipt
    _require(receipt.get("state") == "complete", "Score-pool artifact is not complete")
    _require(receipt.get("artifact_kind") == "static_score_pool_construction",
             "Score-pool artifact kind is not the static construction protocol")
    _require(receipt.get("pool_version") == pool.pool_version,
             "Score-pool receipt version differs from the payload")
    _require(receipt.get("source_epoch") == pool.source_epoch,
             "Score-pool receipt source epoch differs from the payload")
    _require(receipt.get("applicable_epoch_start") == pool.applicable_epoch_start
             and receipt.get("applicable_epoch_end") == pool.applicable_epoch_end,
             "Score-pool receipt interval differs from the payload")
    for name in ("checkpoint_sha256", "metadata_sha256"):
        _require(receipt.get(name) == getattr(pool, name),
                 f"Score-pool receipt {name} differs from the payload")
    for name in ("negative_count", "top_pool_size", "hard_count"):
        _require(receipt.get(name) == getattr(pool, name),
                 f"Score-pool receipt {name} differs from the payload")
    try:
        receipt_scale = float(receipt.get("score_scale"))
    except (TypeError, ValueError):
        raise ValueError("Score-pool receipt score_scale is invalid") from None
    _require(np.isfinite(receipt_scale) and receipt_scale == float(pool.score_scale),
             "Score-pool receipt score_scale differs from the payload")
    _require(pool.source_epoch < pool.applicable_epoch_start <= pool.applicable_epoch_end,
             "Score-pool source epoch must precede its validity interval")
    _require(pool.source_epoch + 1 == pool.applicable_epoch_start,
             "Score-pool interval must begin immediately after its source epoch")
    _sha256(pool.checkpoint_sha256, "checkpoint_sha256")
    _sha256(pool.metadata_sha256, "metadata_sha256")
    _require(np.isfinite(pool.score_scale) and pool.score_scale > 0,
             "Score-pool score scale must be positive and finite")
    _require(pool.negative_count >= 1 and pool.negative_count <= 255,
             "Score-pool negative budget is outside the 255 identity limit")
    _require(1 <= pool.hard_count <= pool.top_pool_size <= 255,
             "Score-pool hard/top budgets are outside the 255 identity limit")

    query_count = len(pool.raw_query_indices)
    _require(query_count > 0, "Score-pool artifact has no queries")
    for name in _POOL_ARRAY_FIELDS:
        array = getattr(pool, name, None)
        _require(isinstance(array, np.ndarray), f"Score-pool field {name} is not a NumPy array")
        _require(not array.flags.writeable, f"Score-pool field {name} is mutable")
    _require(pool.query_target_rows.shape == (query_count,)
             and pool.candidate_counts.shape == (query_count,)
             and pool.predicted_counts.shape == (query_count,)
             and pool.query_group_offsets.shape == (query_count + 1,),
             "Score-pool query arrays have inconsistent lengths")
    _require(pool.target_group_offsets.ndim == 1 and len(pool.target_group_offsets) >= 2,
             "Score-pool target group layout is incomplete")
    group_count = len(pool.group_identity_ids)
    _require(pool.group_member_offsets.shape == (group_count + 1,)
             and pool.member_columns.shape == pool.member_molecule_indices.shape
             and pool.member_columns.shape == pool.member_source_positions.shape,
             "Score-pool shared member layout is inconsistent")
    _require(pool.query_group_offsets[0] == 0
             and np.all(np.diff(pool.query_group_offsets.astype(np.int64)) >= 0)
             and int(pool.query_group_offsets[-1]) == len(pool.query_aggregates)
             and len(pool.query_aggregates) == len(pool.query_ranked_group_indices),
             "Score-pool query aggregate layout is incomplete")
    return pool


def validate_score_pool_binding(
    pool: ModelScorePool,
    index: TrainingCandidateIndex,
    *,
    expected_source_epoch: int | None = None,
    expected_applicable_epoch_start: int | None = None,
    expected_applicable_epoch_end: int | None = None,
    expected_checkpoint_sha256: str | None = None,
    expected_metadata_sha256: str | None = None,
    expected_negative_count: int | None = None,
    expected_top_pool_size: int | None = None,
    expected_hard_count: int | None = None,
    expected_score_scale: float | None = None,
) -> dict[str, Any]:
    """Validate a pool against one verified candidate index and interval."""

    _validate_pool_payload(pool)
    if not isinstance(index, TrainingCandidateIndex):
        raise ValueError("Score-pool binding requires a verified TrainingCandidateIndex")
    metadata_sha = index.provenance.get("sha256")
    _sha256(metadata_sha, "verified candidate index metadata SHA")
    if expected_metadata_sha256 is not None:
        _sha256(expected_metadata_sha256, "expected_metadata_sha256")
        _require(expected_metadata_sha256 == metadata_sha,
                 "Expected metadata SHA differs from the verified candidate index")
    _require(pool.metadata_sha256 == metadata_sha,
             "Score-pool metadata SHA differs from the verified candidate index")
    _require(pool.receipt.get("metadata_sha256") == metadata_sha,
             "Score-pool receipt metadata SHA differs from the verified candidate index")
    if expected_checkpoint_sha256 is not None:
        _sha256(expected_checkpoint_sha256, "expected_checkpoint_sha256")
        _require(pool.checkpoint_sha256 == expected_checkpoint_sha256,
                 "Score-pool checkpoint/state SHA binding differs from the current model")
    if expected_source_epoch is not None:
        _require(pool.source_epoch == _integer(expected_source_epoch, "expected_source_epoch"),
                 "Score-pool source epoch differs from the requested refresh")
    if expected_applicable_epoch_start is not None:
        _require(pool.applicable_epoch_start == _integer(
            expected_applicable_epoch_start, "expected_applicable_epoch_start", 1),
                 "Score-pool validity start differs from the requested refresh")
    if expected_applicable_epoch_end is not None:
        _require(pool.applicable_epoch_end == _integer(
            expected_applicable_epoch_end, "expected_applicable_epoch_end", 1),
                 "Score-pool validity end differs from the requested refresh")
    if expected_negative_count is not None:
        _require(pool.negative_count == _integer(expected_negative_count, "expected_negative_count", 1),
                 "Score-pool negative budget differs from the training binding")
    if expected_top_pool_size is not None:
        _require(pool.top_pool_size == _integer(expected_top_pool_size, "expected_top_pool_size", 1),
                 "Score-pool top-pool budget differs from the training binding")
    if expected_hard_count is not None:
        _require(pool.hard_count == _integer(expected_hard_count, "expected_hard_count", 1),
                 "Score-pool hard budget differs from the training binding")
    if expected_score_scale is not None:
        try:
            score_scale = float(expected_score_scale)
        except (TypeError, ValueError):
            raise ValueError("expected_score_scale must be finite and positive") from None
        _require(np.isfinite(score_scale) and score_scale > 0
                 and pool.score_scale == score_scale,
                 "Score-pool score scale differs from the training binding")

    metadata = index.metadata
    query_rows = np.asarray(metadata["query_target_rows"], dtype=np.int64)
    raw_queries = np.asarray(metadata["raw_query_indices"], dtype=np.int64)
    candidate_indices = np.asarray(metadata["candidate_indices"])
    _require(np.array_equal(pool.raw_query_indices, raw_queries),
             "Score-pool raw query order differs from the verified candidate index")
    _require(np.array_equal(pool.query_target_rows, query_rows),
             "Score-pool target-row binding differs from the verified candidate index")
    _require(len(pool) == len(index), "Score-pool query count differs from the verified candidate index")
    valid_counts = (candidate_indices >= 0).sum(axis=1).astype(pool.candidate_counts.dtype, copy=False)
    _require(np.array_equal(pool.candidate_counts, valid_counts[query_rows]),
             "Score-pool candidate counts differ from the natural candidate matrix")
    _require(np.array_equal(pool.predicted_counts, pool.candidate_counts),
             "Score-pool predicted counts must equal every natural candidate count")
    return {
        "pool_version": pool.pool_version,
        "source_epoch": pool.source_epoch,
        "applicable_epoch_start": pool.applicable_epoch_start,
        "applicable_epoch_end": pool.applicable_epoch_end,
        "checkpoint_sha256": pool.checkpoint_sha256,
        "metadata_sha256": pool.metadata_sha256,
        "negative_count": pool.negative_count,
        "top_pool_size": pool.top_pool_size,
        "hard_count": pool.hard_count,
        "queries": len(pool),
        "state": "complete",
    }


class ScorePoolTrainingIndex(TrainingCandidateIndex):
    """Verified source candidates with explicit warmup and score-pool epochs."""

    def __init__(
        self,
        source_index: TrainingCandidateIndex,
        *,
        warmup_end: int = 5,
        refresh_period: int = 5,
        negative_count: int = 16,
        top_pool_size: int = 32,
        hard_count: int = 8,
        pools: Iterable[ModelScorePool] = (),
    ) -> None:
        if not isinstance(source_index, TrainingCandidateIndex):
            raise ValueError("Score-pool training requires a verified TrainingCandidateIndex")
        self.warmup_end = _integer(warmup_end, "warmup_end")
        self.refresh_period = _integer(refresh_period, "refresh_period", 1)
        self.negative_count = _integer(negative_count, "negative_count", 1)
        self.top_pool_size = _integer(top_pool_size, "top_pool_size", 1)
        self.hard_count = _integer(hard_count, "hard_count", 1)
        if (self.negative_count > 255 or self.top_pool_size > 255
                or self.hard_count > self.top_pool_size
                or self.hard_count > self.negative_count):
            raise ValueError("Score-pool budgets exceed the 255-identity protocol")
        source_provenance = dict(source_index.provenance)
        super().__init__(source_index.metadata, source_provenance,
                         pool_cache_size=source_index.pool_cache_size)
        self.provenance = {
            **source_provenance,
            "sampling_policy": SCORE_POOL_POLICY,
            "base_sampling_policy": source_provenance.get("sampling_policy"),
            "score_pool_warmup_end": self.warmup_end,
            "score_pool_refresh_period": self.refresh_period,
            "score_pool_negative_count": self.negative_count,
            "score_pool_top_pool_size": self.top_pool_size,
            "score_pool_hard_count": self.hard_count,
        }
        self._active_pool: ModelScorePool | None = None
        self._pool_history: list[dict[str, Any]] = []
        self._next_pool_start = self.warmup_end + 1
        initial = sorted(tuple(pools), key=lambda pool: pool.applicable_epoch_start)
        for pool in initial:
            self.install_pool(pool)

    def _validate_and_prepare(self, pool: ModelScorePool) -> ModelScorePool:
        expected_start = self._next_pool_start
        expected_end = expected_start + self.refresh_period - 1
        validate_score_pool_binding(
            pool,
            self,
            expected_applicable_epoch_start=expected_start,
            expected_negative_count=self.negative_count,
            expected_top_pool_size=self.top_pool_size,
            expected_hard_count=self.hard_count,
        )
        _require(pool.source_epoch == expected_start - 1,
                 "Score-pool source epoch is not the completed epoch before its interval")
        _require(pool.applicable_epoch_end == expected_end,
                 "Score-pool validity interval does not match the fixed refresh period")
        return pool

    def install_pool(self, pool: ModelScorePool, *, artifact: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Install exactly the next contiguous pool; mutate only after validation."""

        pool = self._validate_and_prepare(pool)
        start = pool.applicable_epoch_start
        if self._active_pool is not None and start <= self._active_pool.applicable_epoch_end:
            raise ValueError(f"Score-pool interval {start} is already installed")
        self._active_pool = pool
        history = {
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
            "state": "complete",
        }
        if artifact is not None:
            history["artifact"] = dict(artifact)
        self._pool_history.append(history)
        self._next_pool_start = pool.applicable_epoch_end + 1
        return dict(pool.receipt)

    def pool_for_epoch(self, epoch: int, *, required: bool = True) -> ModelScorePool | None:
        epoch = _integer(epoch, "epoch", 1)
        if epoch <= self.warmup_end:
            return None
        pool = self._active_pool
        if pool is not None and pool.applicable_epoch_start <= epoch <= pool.applicable_epoch_end:
            return pool
        if pool is not None and epoch < pool.applicable_epoch_start:
            raise RuntimeError(
                f"Score pool for training epoch {epoch} is expired; reload its bound artifact for audit"
            )
        if required:
            raise RuntimeError(
                f"No complete score pool covers training epoch {epoch}; refusing uniform fallback"
            )
        return None

    def sampling_binding(self, epoch: int) -> dict[str, Any]:
        epoch = _integer(epoch, "epoch", 1)
        pool = self.pool_for_epoch(epoch, required=False)
        if pool is None:
            if epoch > self.warmup_end:
                self.pool_for_epoch(epoch, required=True)
            return {
                "mode": "source_order_uniform",
                "epoch": epoch,
                "warmup_end": self.warmup_end,
                "negative_count": self.negative_count,
                "top_pool_size": self.top_pool_size,
                "hard_count": self.hard_count,
            }
        return {
            "mode": "model_score_pool",
            "epoch": epoch,
            "pool_version": pool.pool_version,
            "source_epoch": pool.source_epoch,
            "applicable_epoch_start": pool.applicable_epoch_start,
            "applicable_epoch_end": pool.applicable_epoch_end,
            "checkpoint_sha256": pool.checkpoint_sha256,
            "metadata_sha256": pool.metadata_sha256,
            "negative_count": pool.negative_count,
            "top_pool_size": pool.top_pool_size,
            "hard_count": pool.hard_count,
        }

    def sample(self, raw_query_index, *, negative_count, seed, epoch):
        epoch = _integer(epoch, "epoch", 1)
        negative_count = _integer(negative_count, "negative_count", 1)
        _require(negative_count == self.negative_count,
                 "Sampling budget differs from the score-pool training binding")
        if epoch <= self.warmup_end:
            # This is deliberately the inherited implementation, including its
            # private SeedSequence and source-order identity grouping.
            return super().sample(raw_query_index, negative_count=negative_count, seed=seed, epoch=epoch)
        pool = self.pool_for_epoch(epoch, required=True)
        return pool.sample(
            raw_query_index,
            negative_count=negative_count,
            seed=seed,
            epoch=epoch,
            pool_version=pool.pool_version,
        )


def write_score_pool(pool: ModelScorePool, path: str | Path) -> dict[str, Any]:
    """Write one complete pool with exclusive creation and return its file binding."""

    _validate_pool_payload(pool)
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        pickle.dump(pool, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _file_sha256(path)}


def read_score_pool(
    path: str | Path,
    *,
    expected_file_sha256: str | None = None,
    expected_file_bytes: int | None = None,
    expected_metadata_sha256: str | None = None,
    expected_checkpoint_sha256: str | None = None,
    expected_source_epoch: int | None = None,
    expected_applicable_epoch_start: int | None = None,
    expected_applicable_epoch_end: int | None = None,
) -> ModelScorePool:
    """Read and validate a complete pool without accepting a partial artifact."""

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Score-pool artifact is missing: {path}")
    before_bytes = path.stat().st_size
    before_sha = _file_sha256(path)
    if expected_file_bytes is not None:
        _require(before_bytes == _integer(expected_file_bytes, "expected_file_bytes"),
                 "Score-pool artifact byte count differs from the expected write receipt")
    if expected_file_sha256 is not None:
        _sha256(expected_file_sha256, "expected_file_sha256")
        _require(before_sha == expected_file_sha256,
                 "Score-pool artifact SHA differs from the expected write receipt")
    try:
        with path.open("rb") as handle:
            pool = pickle.load(handle)
            if handle.read(1):
                raise ValueError("Score-pool artifact has trailing bytes")
    except (EOFError, pickle.UnpicklingError, AttributeError, KeyError, TypeError, ValueError) as error:
        if isinstance(error, ValueError) and str(error) == "Score-pool artifact has trailing bytes":
            raise
        raise ValueError(f"Score-pool artifact is partial or malformed: {path}") from error
    _validate_pool_payload(pool)
    if expected_metadata_sha256 is not None:
        _sha256(expected_metadata_sha256, "expected_metadata_sha256")
        _require(pool.metadata_sha256 == expected_metadata_sha256,
                 "Loaded score-pool metadata SHA differs from the expected source")
    if expected_checkpoint_sha256 is not None:
        _sha256(expected_checkpoint_sha256, "expected_checkpoint_sha256")
        _require(pool.checkpoint_sha256 == expected_checkpoint_sha256,
                 "Loaded score-pool checkpoint/state SHA differs from the expected source")
    if expected_source_epoch is not None:
        _require(pool.source_epoch == _integer(expected_source_epoch, "expected_source_epoch"),
                 "Loaded score-pool source epoch differs from the expected source")
    if expected_applicable_epoch_start is not None:
        _require(pool.applicable_epoch_start == _integer(
            expected_applicable_epoch_start, "expected_applicable_epoch_start", 1),
                 "Loaded score-pool start differs from the expected interval")
    if expected_applicable_epoch_end is not None:
        _require(pool.applicable_epoch_end == _integer(
            expected_applicable_epoch_end, "expected_applicable_epoch_end", 1),
                 "Loaded score-pool end differs from the expected interval")
    after_bytes = path.stat().st_size
    after_sha = _file_sha256(path)
    _require(after_bytes == before_bytes and after_sha == before_sha,
             "Score-pool artifact changed while it was being read")
    return pool


__all__ = [
    "SCORE_POOL_POLICY",
    "ScorePoolRefreshResult",
    "ScorePoolTrainingIndex",
    "read_score_pool",
    "validate_score_pool_binding",
    "write_score_pool",
]
