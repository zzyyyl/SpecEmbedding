"""Bounded paired base scoring and shortlist reranking for coverage replay.

The scorer consumes each ReplayQueryInput arm once in bounded candidate
chunks. It writes fixed-width source-position, I14, and float64 score records
to one temporary spool at a time, then replays that spool once through the
existing full-pool ranking helper. Only the helper's fixed top-K evidence is
retained in each result.

The resolver receives the full query binding and only the selected base
shortlist as ordered (I14, source_position) keys. It uses the binding to locate
those rows, not to decide which rows to resolve. Model preparation and
reranking receive a label-free ScoringQueryContext, the shortlist scores, and
the corresponding O(K) SMILES map. No target is inserted or forced into either
pool.
"""

from __future__ import annotations

import itertools
import math
import os
import re
import stat
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Iterable, Iterator, Literal, Mapping

from SpecEmbedding.utils.structure_library_rank_analysis import (
    ArmQueryObservation,
    ArmRankingObservation,
    CandidateCoverageRecord,
    PairedQueryObservation,
)
from SpecEmbedding.utils.structure_library_replay_inputs import (
    ReplayCandidate,
    ReplayCandidateKey,
    ReplayQueryInput,
)
from SpecEmbedding.utils.structure_library_shortlist import (
    BaseScoredCandidate,
    PositionAwareScorerRecord,
    ShortlistResult,
    rank_and_rerank_query,
)

_SPOOL_RECORD = struct.Struct("<q14sd")
_MAX_SOURCE_POSITION = (1 << 63) - 1
_I14_PATTERN = re.compile(r"[A-Z]{14}\Z")
_ARM_NAMES = ("official", "library")
_END_OF_STREAM = object()


@dataclass(frozen=True)
class ScoringQueryContext:
    """Label-free query metadata for model preparation and reranking."""

    query_id: str
    validation_index: int
    source_data_row: int
    neutral_mass: float | None


ReplayCandidateInput = ReplayCandidate | ReplayCandidateKey
BaseChunkScorer = Callable[[str, tuple[ReplayCandidateInput, ...]], Iterable[object]]
PrepareQuery = Callable[[ScoringQueryContext], BaseChunkScorer]
ShortlistSourceKeys = tuple[tuple[str, int], ...]
ShortlistSmilesResolver = Callable[
    [ReplayQueryInput, str, ShortlistSourceKeys],
    Mapping[str, str],
]
PositionAwareReranker = Callable[
    [
        ScoringQueryContext,
        str,
        tuple[PositionAwareScorerRecord, ...],
        Mapping[str, str],
    ],
    Iterable[object],
]


class PairedScoringError(RuntimeError):
    """A base-score stream failed for one query and candidate arm."""

    def __init__(self, query_id: str, arm: str, message: str) -> None:
        self.query_id = query_id
        self.arm = arm
        super().__init__(f"query {query_id!r}, arm {arm!r}: {message}")


class SpoolCapacityError(PairedScoringError):
    """The declared per-arm spool limit is below the inferred requirement."""


@dataclass(frozen=True)
class ArmInputStatus:
    """Published pool status retained beside an arm's rank receipt."""

    status: str
    failed_stage: str
    target_in_pool: bool | None


@dataclass(frozen=True)
class PairedScoringResult:
    """One paired rank receipt and its bounded shortlist evidence."""

    query_id: str
    observation: PairedQueryObservation
    shortlists: Mapping[str, ShortlistResult | None]
    arm_status: Mapping[str, ArmInputStatus]


def _validate_positive_int(value: object, *, name: str, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_spool_directory(value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("spool_directory must be an explicit absolute path")
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"spool_directory must already exist: {path}") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"spool_directory must be an existing real directory: {path}")
    resolved = path.resolve(strict=True)
    repository_root = Path(__file__).resolve().parents[2]
    try:
        resolved.relative_to(repository_root)
    except ValueError:
        return resolved
    raise ValueError("spool_directory must be outside the repository")


def _query_arm_metadata(query: ReplayQueryInput, arm: str) -> tuple[int | None, bool | None, ArmInputStatus]:
    if arm == "official":
        status = query.official_pool_status
        failed_stage = query.official_failed_stage
        target_in_pool: bool | None = query.official_target_in_pool
        expected_count = query.official_expected_distinct_count
        if (status == "target_covered") != target_in_pool:
            raise PairedScoringError(query.query_id, arm, "official status/target coverage disagree")
        if status == "missing_source_key":
            if expected_count != 0 or target_in_pool:
                raise PairedScoringError(
                    query.query_id, arm, "missing-source status disagrees with its empty candidate stream"
                )
            count: int | None = None
        else:
            count = expected_count
    elif arm == "library":
        status = query.library_status
        failed_stage = query.library_failed_stage
        target_in_pool = query.library_target_in_window
        count = query.library_expected_distinct_count
        if count is None and target_in_pool is not None:
            raise PairedScoringError(
                query.query_id, arm, "missing mass window must have unknown target coverage"
            )
        if (status == "target_in_window") != (target_in_pool is True):
            raise PairedScoringError(query.query_id, arm, "library status/target coverage disagree")
    else:
        raise ValueError(f"unknown arm: {arm!r}")

    if count is not None:
        _validate_positive_int(count, name=f"{arm} expected candidate count", allow_zero=True)
        if type(target_in_pool) is not bool:
            raise PairedScoringError(query.query_id, arm, "known candidate pool lacks boolean target coverage")
        if count == 0 and target_in_pool:
            raise PairedScoringError(query.query_id, arm, "empty pool cannot contain the target")
    elif target_in_pool is True:
        raise PairedScoringError(query.query_id, arm, "unknown candidate pool cannot contain the target")

    return count, target_in_pool, ArmInputStatus(str(status), str(failed_stage), target_in_pool)


def _finite_score(value: object, *, query_id: str, arm: str, chunk_index: int) -> float:
    if isinstance(value, bool):
        raise PairedScoringError(query_id, arm, f"score {chunk_index} is boolean")
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise PairedScoringError(query_id, arm, f"score {chunk_index} is not numeric") from error
    if not math.isfinite(score):
        raise PairedScoringError(query_id, arm, f"score {chunk_index} is not finite")
    return score


def _score_chunk(
    scorer: BaseChunkScorer,
    query: ReplayQueryInput,
    arm: str,
    candidates: tuple[ReplayCandidateInput, ...],
) -> tuple[float, ...]:
    try:
        raw_scores = scorer(arm, candidates)
        if isinstance(raw_scores, (str, bytes, bytearray)):
            raise TypeError("scorer returned text instead of a score iterable")
        score_iterator = iter(raw_scores)
    except Exception as error:
        raise PairedScoringError(query.query_id, arm, f"base scorer could not start: {error}") from error

    scores: list[float] = []
    for index in range(len(candidates)):
        try:
            raw_score = next(score_iterator)
        except StopIteration as error:
            raise PairedScoringError(
                query.query_id,
                arm,
                f"base scorer returned {len(scores)} scores for a {len(candidates)}-candidate chunk",
            ) from error
        except Exception as error:
            raise PairedScoringError(
                query.query_id,
                arm,
                f"base scorer failed after {len(scores)} chunk scores: {error}",
            ) from error
        scores.append(_finite_score(raw_score, query_id=query.query_id, arm=arm, chunk_index=index))
    try:
        next(score_iterator)
    except StopIteration:
        return tuple(scores)
    except Exception as error:
        raise PairedScoringError(query.query_id, arm, f"base scorer failed after a full chunk: {error}") from error
    raise PairedScoringError(
        query.query_id,
        arm,
        f"base scorer returned more than {len(candidates)} scores for one chunk",
    )


def _validate_candidate(
    candidate: object,
    *,
    query: ReplayQueryInput,
    arm: str,
    expected_pool_position: int,
    last_source_position: int | None,
    key_only: bool,
) -> tuple[ReplayCandidateInput, bytes]:
    expected_type = ReplayCandidateKey if key_only else ReplayCandidate
    expected_name = "ReplayCandidateKey" if key_only else "ReplayCandidate"
    if not isinstance(candidate, expected_type):
        raise PairedScoringError(
            query.query_id, arm, f"candidate stream yielded a non-{expected_name} record"
        )
    if type(candidate.source_position) is not int or not 0 <= candidate.source_position <= _MAX_SOURCE_POSITION:
        raise PairedScoringError(query.query_id, arm, "source_position is outside the signed 64-bit range")
    if type(candidate.pool_position) is not int or candidate.pool_position != expected_pool_position:
        raise PairedScoringError(query.query_id, arm, "candidate pool positions are not contiguous")
    if last_source_position is not None and candidate.source_position <= last_source_position:
        raise PairedScoringError(query.query_id, arm, "source_position must be strictly increasing")
    if not isinstance(candidate.identity_2d, str) or not _I14_PATTERN.fullmatch(candidate.identity_2d):
        raise PairedScoringError(query.query_id, arm, "candidate identity must be a 14-letter ASCII I14 block")
    if not key_only and (not isinstance(candidate.smiles, str) or not candidate.smiles):
        raise PairedScoringError(query.query_id, arm, "candidate SMILES must be a nonempty string")
    return candidate, candidate.identity_2d.encode("ascii")


def _unavailable_ranking(query_id: str) -> ArmRankingObservation:
    return ArmRankingObservation(
        query_id=query_id,
        candidate_count=None,
        target_in_pool=False,
        base_target_rank=None,
        reranked_target_rank=None,
        base_shortlist_ids=(),
        reranked_shortlist_ids=(),
    )


def _resolve_and_rerank_callback(
    query: ReplayQueryInput,
    context: ScoringQueryContext,
    arm: str,
    resolver: ShortlistSmilesResolver,
    reranker: PositionAwareReranker,
) -> Callable[
    [tuple[PositionAwareScorerRecord, ...]],
    Iterable[object],
]:
    def score_shortlist(records: tuple[PositionAwareScorerRecord, ...]) -> Iterable[object]:
        source_keys = tuple((candidate_id, source_position) for candidate_id, source_position, _ in records)
        expected_ids = tuple(candidate_id for candidate_id, _ in source_keys)
        resolved = resolver(query, arm, source_keys)
        if not isinstance(resolved, Mapping):
            raise PairedScoringError(
                query.query_id,
                arm,
                "shortlist source resolver must return an ID-to-SMILES mapping",
            )
        if set(resolved) != set(expected_ids):
            raise PairedScoringError(
                query.query_id,
                arm,
                "shortlist source resolver keys differ from the selected candidate IDs",
            )
        smiles_by_id: dict[str, str] = {}
        for candidate_id in expected_ids:
            smiles = resolved[candidate_id]
            if not isinstance(smiles, str) or not smiles:
                raise PairedScoringError(
                    query.query_id,
                    arm,
                    f"shortlist source resolver returned invalid SMILES for {candidate_id}",
                )
            smiles_by_id[candidate_id] = smiles
        return reranker(context, arm, records, MappingProxyType(smiles_by_id))

    return score_shortlist


def _iter_spool_records(
    path: Path,
    *,
    query: ReplayQueryInput,
    arm: str,
    expected_count: int,
    expected_size_bytes: int,
) -> Iterator[BaseScoredCandidate]:
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise PairedScoringError(query.query_id, arm, "score spool disappeared before replay") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise PairedScoringError(query.query_id, arm, "score spool is not a regular file")
    if info.st_size != expected_size_bytes:
        raise PairedScoringError(query.query_id, arm, "score spool size differs from its verified count")

    with path.open("rb") as handle:
        last_source_position: int | None = None
        for index in range(expected_count):
            raw = handle.read(_SPOOL_RECORD.size)
            if len(raw) != _SPOOL_RECORD.size:
                raise PairedScoringError(
                    query.query_id, arm, f"score spool ended before record {index}"
                )
            source_position, raw_identity, base_score = _SPOOL_RECORD.unpack(raw)
            try:
                identity = raw_identity.decode("ascii")
            except UnicodeDecodeError as error:
                raise PairedScoringError(query.query_id, arm, f"score spool identity {index} is not ASCII") from error
            if not _I14_PATTERN.fullmatch(identity):
                raise PairedScoringError(query.query_id, arm, f"score spool identity {index} is not I14")
            if last_source_position is not None and source_position <= last_source_position:
                raise PairedScoringError(query.query_id, arm, "score spool source positions are not increasing")
            last_source_position = source_position
            if not math.isfinite(base_score):
                raise PairedScoringError(query.query_id, arm, f"score spool value {index} is not finite")
            yield BaseScoredCandidate(identity, source_position, base_score)
        if handle.read(1):
            raise PairedScoringError(query.query_id, arm, "score spool contains records beyond its expected count")


def _score_arm(
    query: ReplayQueryInput,
    *,
    arm: str,
    context: ScoringQueryContext,
    candidates: Iterable[ReplayCandidateInput],
    expected_count: int,
    target_in_pool: bool,
    chunk_scorer: BaseChunkScorer,
    resolve_shortlist_smiles: ShortlistSmilesResolver,
    rerank_shortlist: PositionAwareReranker,
    spool_directory: Path,
    max_spool_bytes: int,
    chunk_size: int,
    shortlist_k: int,
    key_only: bool,
) -> ShortlistResult:
    required_size_bytes = expected_count * _SPOOL_RECORD.size
    if required_size_bytes > max_spool_bytes:
        raise SpoolCapacityError(
            query.query_id,
            arm,
            f"inferred spool size {required_size_bytes} exceeds max_spool_bytes={max_spool_bytes}",
        )

    source_iterator = iter(candidates)
    if expected_count == 0:
        try:
            extra = next(source_iterator)
        except StopIteration:
            extra = _END_OF_STREAM
        except Exception as error:
            raise PairedScoringError(query.query_id, arm, f"empty candidate stream failed: {error}") from error
        if extra is not _END_OF_STREAM:
            raise PairedScoringError(query.query_id, arm, "candidate stream exceeds its expected empty pool")
        if target_in_pool:
            raise PairedScoringError(query.query_id, arm, "empty candidate pool cannot contain the target")
        return rank_and_rerank_query(
            query.query_id,
            (),
            expected_candidate_count=0,
            target_id=query.target_identity_2d,
            target_base_score=None,
            shortlist_k=shortlist_k,
            position_aware_rerank_scorer=_resolve_and_rerank_callback(
                query, context, arm, resolve_shortlist_smiles, rerank_shortlist
            ),
        )

    try:
        descriptor, raw_path = tempfile.mkstemp(
            prefix="paired-score-",
            suffix=".bin",
            dir=spool_directory,
        )
    except OSError as error:
        raise PairedScoringError(query.query_id, arm, f"could not create score spool: {error}") from error
    spool_path = Path(raw_path)
    descriptor_open = True
    try:
        target_score: float | None = None
        target_seen = False
        observed_count = 0
        written_bytes = 0
        last_source_position: int | None = None
        try:
            with os.fdopen(descriptor, "wb") as spool:
                descriptor_open = False
                while True:
                    raw_chunk = tuple(itertools.islice(source_iterator, chunk_size))
                    if not raw_chunk:
                        break
                    if observed_count + len(raw_chunk) > expected_count:
                        raise PairedScoringError(
                            query.query_id,
                            arm,
                            f"candidate stream exceeded expected count {expected_count}",
                        )
                    validated: list[ReplayCandidate] = []
                    identity_bytes: list[bytes] = []
                    for offset, candidate in enumerate(raw_chunk):
                        verified, raw_identity = _validate_candidate(
                            candidate,
                            query=query,
                            arm=arm,
                            expected_pool_position=observed_count + offset,
                            last_source_position=last_source_position,
                            key_only=key_only,
                        )
                        validated.append(verified)
                        identity_bytes.append(raw_identity)
                        last_source_position = verified.source_position
                    chunk = tuple(validated)
                    scores = _score_chunk(chunk_scorer, query, arm, chunk)
                    for candidate, raw_identity, score in zip(chunk, identity_bytes, scores, strict=True):
                        try:
                            record = _SPOOL_RECORD.pack(candidate.source_position, raw_identity, score)
                        except (struct.error, OverflowError) as error:
                            raise PairedScoringError(
                                query.query_id,
                                arm,
                                f"could not encode score spool row: {error}",
                            ) from error
                        written_bytes += len(record)
                        if written_bytes > max_spool_bytes:
                            raise SpoolCapacityError(
                                query.query_id,
                                arm,
                                f"actual spool bytes exceed max_spool_bytes={max_spool_bytes}",
                            )
                        spool.write(record)
                        if candidate.identity_2d == query.target_identity_2d:
                            if target_seen:
                                raise PairedScoringError(query.query_id, arm, "target identity appears more than once")
                            target_seen = True
                            target_score = score
                    observed_count += len(chunk)
                spool.flush()
        except PairedScoringError:
            raise
        except Exception as error:
            raise PairedScoringError(query.query_id, arm, f"score spool write failed: {error}") from error

        if observed_count != expected_count:
            raise PairedScoringError(
                query.query_id,
                arm,
                f"candidate count mismatch: expected {expected_count}, observed {observed_count}",
            )
        if written_bytes != required_size_bytes:
            raise PairedScoringError(
                query.query_id,
                arm,
                f"spool byte count mismatch: expected {required_size_bytes}, observed {written_bytes}",
            )
        if target_seen != target_in_pool:
            raise PairedScoringError(query.query_id, arm, "scored target coverage disagrees with the replay input")
        if target_in_pool and target_score is None:
            raise PairedScoringError(query.query_id, arm, "target score was not captured from its scoring chunk")

        spool_candidates = _iter_spool_records(
            spool_path,
            query=query,
            arm=arm,
            expected_count=expected_count,
            expected_size_bytes=required_size_bytes,
        )
        try:
            result = rank_and_rerank_query(
                query.query_id,
                spool_candidates,
                expected_candidate_count=expected_count,
                target_id=query.target_identity_2d,
                target_base_score=target_score,
                shortlist_k=shortlist_k,
                position_aware_rerank_scorer=_resolve_and_rerank_callback(
                    query,
                    context,
                    arm,
                    resolve_shortlist_smiles,
                    rerank_shortlist,
                ),
            )
        finally:
            spool_candidates.close()
        return result
    finally:
        try:
            if descriptor_open:
                os.close(descriptor)
        finally:
            try:
                spool_path.unlink()
            except FileNotFoundError:
                pass


def _consume_unavailable_arm(
    query: ReplayQueryInput,
    *,
    arm: str,
    candidates: Iterable[ReplayCandidateInput],
) -> None:
    iterator = iter(candidates)
    try:
        extra = next(iterator)
    except StopIteration:
        return
    except Exception as error:
        raise PairedScoringError(
            query.query_id, arm, f"unavailable candidate stream failed: {error}"
        ) from error
    if isinstance(extra, (ReplayCandidate, ReplayCandidateKey)):
        raise PairedScoringError(
            query.query_id,
            arm,
            "unavailable candidate pool yielded a candidate row",
        )
    raise PairedScoringError(
        query.query_id,
        arm,
        "unavailable candidate pool yielded a non-candidate row",
    )


def iter_paired_scoring_results(
    query_inputs: Iterable[ReplayQueryInput],
    *,
    prepare_query: PrepareQuery,
    resolve_shortlist_smiles: ShortlistSmilesResolver,
    rerank_shortlist: PositionAwareReranker,
    spool_directory: str | os.PathLike[str],
    max_spool_bytes: int,
    chunk_size: int,
    shortlist_k: int = 256,
    library_candidate_mode: Literal["full", "keys_only"] = "full",
) -> Iterator[PairedScoringResult]:
    """Yield full-pool paired ranks while bounding model and host-memory inputs.

    max_spool_bytes bounds the one active per-arm spool file. Required bytes
    for both arms are checked before query preparation or base scoring. A
    library arm with no valid mass window, or an official arm with no source
    key, has candidate_count=None and is still fully consumed. A known empty
    pool has candidate_count=0 and receives a normal empty-pool rank receipt.
    ``library_candidate_mode='keys_only'`` avoids reading library SMILES for
    the full pool; selected shortlist SMILES still come from the injected
    source resolver. Official candidates always retain their full payload.
    """
    chunk_size = _validate_positive_int(chunk_size, name="chunk_size")
    shortlist_k = _validate_positive_int(shortlist_k, name="shortlist_k")
    if library_candidate_mode not in ("full", "keys_only"):
        raise ValueError("library_candidate_mode must be 'full' or 'keys_only'")
    max_spool_bytes = _validate_positive_int(
        max_spool_bytes, name="max_spool_bytes", allow_zero=True
    )
    if not callable(prepare_query):
        raise ValueError("prepare_query must be callable")
    if not callable(resolve_shortlist_smiles):
        raise ValueError("resolve_shortlist_smiles must be callable")
    if not callable(rerank_shortlist):
        raise ValueError("rerank_shortlist must be callable")
    spool_root = _validate_spool_directory(spool_directory)

    for query in query_inputs:
        if not isinstance(query, ReplayQueryInput):
            raise TypeError("query_inputs must yield ReplayQueryInput records")
        arm_metadata = {
            arm: _query_arm_metadata(query, arm)
            for arm in _ARM_NAMES
        }
        for arm, (expected_count, _target_in_pool, _status) in arm_metadata.items():
            required = 0 if expected_count is None else expected_count * _SPOOL_RECORD.size
            if required > max_spool_bytes:
                raise SpoolCapacityError(
                    query.query_id,
                    arm,
                    f"inferred spool size {required} exceeds max_spool_bytes={max_spool_bytes}",
                )

        scoring_context = ScoringQueryContext(
            query_id=query.query_id,
            validation_index=query.validation_index,
            source_data_row=query.source_data_row,
            neutral_mass=query.neutral_mass,
        )
        try:
            chunk_scorer = prepare_query(scoring_context)
        except Exception as error:
            raise PairedScoringError(query.query_id, "both", f"query preparation failed: {error}") from error
        if not callable(chunk_scorer):
            raise PairedScoringError(query.query_id, "both", "prepare_query must return a callable chunk scorer")

        arm_observations: dict[str, ArmQueryObservation] = {}
        shortlists: dict[str, ShortlistResult | None] = {}
        statuses: dict[str, ArmInputStatus] = {}
        for arm in _ARM_NAMES:
            expected_count, target_in_pool, status = arm_metadata[arm]
            statuses[arm] = status
            candidate_stream = (
                query.iter_official_candidates()
                if arm == "official"
                else (
                    query.iter_library_candidate_keys()
                    if library_candidate_mode == "keys_only"
                    else query.iter_library_candidates()
                )
            )
            if expected_count is None:
                _consume_unavailable_arm(query, arm=arm, candidates=candidate_stream)
                observed_target = False
                rank = _unavailable_ranking(query.query_id)
                result = None
            else:
                assert target_in_pool is not None
                result = _score_arm(
                    query,
                    arm=arm,
                    context=scoring_context,
                    candidates=candidate_stream,
                    expected_count=expected_count,
                    target_in_pool=target_in_pool,
                    chunk_scorer=chunk_scorer,
                    resolve_shortlist_smiles=resolve_shortlist_smiles,
                    rerank_shortlist=rerank_shortlist,
                    spool_directory=spool_root,
                    max_spool_bytes=max_spool_bytes,
                    chunk_size=chunk_size,
                    shortlist_k=shortlist_k,
                    key_only=arm == "library" and library_candidate_mode == "keys_only",
                )
                observed_target = result.target_in_pool
                rank = ArmRankingObservation(
                    query_id=query.query_id,
                    candidate_count=result.candidate_count,
                    target_in_pool=result.target_in_pool,
                    base_target_rank=result.base_target_rank,
                    reranked_target_rank=result.reranked_target_rank,
                    base_shortlist_ids=result.base_shortlist_ids,
                    reranked_shortlist_ids=result.reranked_shortlist_ids,
                )

            coverage = CandidateCoverageRecord(
                query_id=query.query_id,
                target_id=query.target_identity_2d,
                candidate_count=expected_count,
                target_in_pool=observed_target,
            )
            arm_observations[arm] = ArmQueryObservation(coverage=coverage, ranking=rank)
            shortlists[arm] = result

        observation = PairedQueryObservation(query_id=query.query_id, arms=arm_observations)
        yield PairedScoringResult(
            query_id=query.query_id,
            observation=observation,
            shortlists=MappingProxyType(shortlists),
            arm_status=MappingProxyType(statuses),
        )


__all__ = [
    "ArmInputStatus",
    "PairedScoringError",
    "PairedScoringResult",
    "ScoringQueryContext",
    "SpoolCapacityError",
    "iter_paired_scoring_results",
]
