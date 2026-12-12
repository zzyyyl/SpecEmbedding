"""Stream deterministic base ranks and rerank a fixed, label-independent shortlist.

The caller supplies one source-order stream of finite full-pool base scores and
the target's base score when the target is in the pool. The target score is
checked against its candidate record. A size-K heap chooses the shortlist
without using target identity or score; the supplied target score is used only
to compute the exact full-pool base rank in the same pass.

Candidate IDs must already be canonical 2D identities and deduplicated in
source order. The first retained source occurrence defines the candidate's
position. This helper does not retain a full-library seen-ID set, so global
deduplication is an explicit caller responsibility. Source positions may have
gaps but must be strictly increasing.

The original callback receives only the fixed base shortlist as
(candidate_id, base_score) pairs. An opt-in position-aware callback receives
(candidate_id, source_position, base_score) triples in the same base order.
Both forms replace sort keys only within that shortlist; an in-pool target
outside the shortlist keeps its exact base rank. Missing targets are never
inserted. Scorer or record-count errors raise a query-scoped exception and
do not produce a success result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from heapq import heappush, heapreplace
from typing import Callable, Iterable, Literal, TypeVar

ScorerRecord = tuple[str, float]
ShortlistScorer = Callable[[tuple[ScorerRecord, ...]], Iterable[float]]
PositionAwareScorerRecord = tuple[str, int, float]
PositionAwareShortlistScorer = Callable[[tuple[PositionAwareScorerRecord, ...]], Iterable[float]]
ScorerRecordT = TypeVar("ScorerRecordT")


class ShortlistError(ValueError):
    """Base error carrying the query whose shortlist evaluation failed."""

    def __init__(self, query_id: str, message: str) -> None:
        self.query_id = query_id
        super().__init__(f"Query {query_id!r}: {message}")


class CandidateCountMismatchError(ShortlistError):
    """The stream length differed from the caller's verified full-pool count."""

    def __init__(self, query_id: str, expected_count: int, observed_count: int) -> None:
        self.expected_count = expected_count
        self.observed_count = observed_count
        super().__init__(
            query_id,
            f"candidate record count mismatch: expected {expected_count}, observed {observed_count}",
        )


class CandidateStreamError(ShortlistError):
    """A source stream failed or violated its source-order record contract."""


class TargetBaseScoreError(ShortlistError):
    """The supplied target score was missing or disagreed with its stream row."""


class ShortlistRerankError(ShortlistError):
    """The fixed-shortlist scorer failed or returned an invalid record set."""

    def __init__(
        self,
        query_id: str,
        message: str,
        *,
        expected_score_count: int,
        observed_score_count: int | None = None,
    ) -> None:
        self.expected_score_count = expected_score_count
        self.observed_score_count = observed_score_count
        super().__init__(query_id, message)


def _finite_float(value: object, *, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field} must be a finite number") from error
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


@dataclass(frozen=True)
class BaseScoredCandidate:
    """One deduplicated 2D identity and its full-pool base score."""

    candidate_id: str
    source_position: int
    base_score: float

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a nonempty 2D identity string")
        if isinstance(self.source_position, bool):
            raise ValueError("source_position must be a nonnegative integer")
        try:
            position = int(self.source_position)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("source_position must be a nonnegative integer") from error
        if position < 0 or position != self.source_position:
            raise ValueError("source_position must be a nonnegative integer")
        object.__setattr__(self, "source_position", position)
        object.__setattr__(self, "base_score", _finite_float(self.base_score, field="base_score"))


@dataclass(frozen=True)
class ShortlistCandidateEvidence:
    """A fixed shortlist member with both sort keys and its original position."""

    candidate_id: str
    source_position: int
    base_score: float
    replacement_score: float


@dataclass(frozen=True)
class ShortlistResult:
    """Verified rank and score evidence for one fixed-shortlist query."""

    query_id: str
    target_id: str
    expected_candidate_count: int
    candidate_count: int
    shortlist_k: int
    target_in_pool: bool
    base_target_rank: int | None
    reranked_target_rank: int | None
    base_shortlist_ids: tuple[str, ...]
    reranked_shortlist_ids: tuple[str, ...]
    rerank_score_count: int
    shortlist: tuple[ShortlistCandidateEvidence, ...]

    @property
    def target_in_shortlist(self) -> bool:
        return self.base_target_rank is not None and self.base_target_rank <= self.shortlist_k

    @property
    def target_status(self) -> Literal["absent", "in_shortlist", "outside_shortlist"]:
        if not self.target_in_pool:
            return "absent"
        if self.target_in_shortlist:
            return "in_shortlist"
        return "outside_shortlist"

    @property
    def reranked_shortlist(self) -> tuple[ShortlistCandidateEvidence, ...]:
        """Evidence in replacement-score order, with original position breaking ties."""
        return tuple(sorted(self.shortlist, key=lambda candidate: (
            -candidate.replacement_score, candidate.source_position
        )))

def rank_and_rerank_query(
    query_id: str,
    candidates: Iterable[BaseScoredCandidate],
    *,
    expected_candidate_count: int,
    target_id: str,
    target_base_score: float | None,
    shortlist_k: int,
    rerank_scorer: ShortlistScorer | None = None,
    position_aware_rerank_scorer: PositionAwareShortlistScorer | None = None,
) -> ShortlistResult:
    """Compute exact base rank and rerank a fixed top-K shortlist in one pass.

    ``target_base_score`` must come from the same base-scoring protocol as the
    stream. If the target is present, the matching row is checked for exact
    score equality. A missing target has ``target_in_pool=False`` and both rank
    fields ``None``; it is never forced into the shortlist. If a present target
    has no supplied score, or the supplied score disagrees, a
    :class:`TargetBaseScoreError` is raised.

    The expected full-pool record count is mandatory and checked against the
    consumed stream. Exactly one callback must be supplied. The original
    rerank_scorer receives (candidate_id, base_score) pairs. The opt-in
    position_aware_rerank_scorer receives
    (candidate_id, source_position, base_score) triples in base shortlist
    order. Either callback returns one finite replacement key per shortlist
    record. A scorer failure raises ShortlistRerankError, so a caller can
    distinguish a failed query from an absent target without treating either
    as a successful ranked row.
    """
    if not isinstance(query_id, str) or not query_id.strip():
        raise ValueError("query_id must be a nonempty string")
    if not isinstance(target_id, str) or not target_id.strip():
        raise ValueError("target_id must be a nonempty 2D identity string")
    if isinstance(expected_candidate_count, bool) or not isinstance(expected_candidate_count, int):
        raise ValueError("expected_candidate_count must be a nonnegative integer")
    if expected_candidate_count < 0:
        raise ValueError("expected_candidate_count must be a nonnegative integer")
    if isinstance(shortlist_k, bool) or not isinstance(shortlist_k, int) or shortlist_k < 1:
        raise ValueError("shortlist_k must be a positive integer")
    if (rerank_scorer is None) == (position_aware_rerank_scorer is None):
        raise ValueError("supply exactly one rerank_scorer callback")
    if rerank_scorer is not None and not callable(rerank_scorer):
        raise ValueError("rerank_scorer must be callable")
    if position_aware_rerank_scorer is not None and not callable(position_aware_rerank_scorer):
        raise ValueError("position_aware_rerank_scorer must be callable")
    normalized_target_score = (
        None if target_base_score is None
        else _finite_float(target_base_score, field="target_base_score")
    )

    # Each heap key is (score, -position): the smallest retained key is the
    # worst base candidate, while earlier source positions win exact ties.
    heap: list[tuple[float, int, int, str]] = []
    candidate_count = 0
    last_source_position: int | None = None
    target_found = False
    target_score_matches = True
    candidates_outranking_target = 0

    try:
        iterator = iter(candidates)
    except Exception as error:
        raise CandidateStreamError(query_id, f"candidate input is not iterable: {error}") from error
    while True:
        try:
            candidate = next(iterator)
        except StopIteration:
            break
        except Exception as error:
            raise CandidateStreamError(
                query_id,
                f"candidate stream failed after {candidate_count} records: {error}",
            ) from error

        observed_count = candidate_count + 1
        if observed_count > expected_candidate_count:
            raise CandidateCountMismatchError(query_id, expected_candidate_count, observed_count)
        if not isinstance(candidate, BaseScoredCandidate):
            raise CandidateStreamError(
                query_id,
                f"candidate record {candidate_count} is not a BaseScoredCandidate",
            )
        if last_source_position is not None and candidate.source_position <= last_source_position:
            raise CandidateStreamError(
                query_id,
                "source_position must be strictly increasing; "
                f"record {candidate_count} has {candidate.source_position} after {last_source_position}",
            )
        last_source_position = candidate.source_position
        candidate_count = observed_count

        entry = (
            candidate.base_score,
            -candidate.source_position,
            candidate.source_position,
            candidate.candidate_id,
        )
        if len(heap) < shortlist_k:
            heappush(heap, entry)
        elif entry[:2] > heap[0][:2]:
            heapreplace(heap, entry)

        if candidate.candidate_id == target_id:
            if target_found:
                raise CandidateStreamError(
                    query_id,
                    f"target identity {target_id!r} appears more than once; deduplicate 2D identities upstream",
                )
            target_found = True
            if normalized_target_score is None or candidate.base_score != normalized_target_score:
                target_score_matches = False
        elif normalized_target_score is not None and (
            candidate.base_score > normalized_target_score
            or (candidate.base_score == normalized_target_score and not target_found)
        ):
            # The source-order stream guarantees that a tie seen before the
            # target has a lower position and therefore ranks ahead of it.
            candidates_outranking_target += 1

    if candidate_count != expected_candidate_count:
        raise CandidateCountMismatchError(query_id, expected_candidate_count, candidate_count)
    if target_found and normalized_target_score is None:
        raise TargetBaseScoreError(
            query_id,
            f"target {target_id!r} is in the pool but target_base_score was not supplied",
        )
    if target_found and not target_score_matches:
        raise TargetBaseScoreError(
            query_id,
            f"target_base_score does not match the finite base score for {target_id!r}",
        )

    base_target_rank = candidates_outranking_target + 1 if target_found else None
    base_order = sorted(heap, key=lambda entry: (-entry[0], entry[2]))
    if position_aware_rerank_scorer is not None:
        scorer_records = tuple(
            (entry[3], entry[2], entry[0]) for entry in base_order
        )
        replacement_scores = (
            _score_fixed_shortlist(query_id, scorer_records, position_aware_rerank_scorer)
            if scorer_records
            else ()
        )
    else:
        scorer_records = tuple((entry[3], entry[0]) for entry in base_order)
        assert rerank_scorer is not None
        replacement_scores = (
            _score_fixed_shortlist(query_id, scorer_records, rerank_scorer)
            if scorer_records
            else ()
        )
    shortlist = tuple(
        ShortlistCandidateEvidence(
            candidate_id=entry[3],
            source_position=entry[2],
            base_score=entry[0],
            replacement_score=replacement_score,
        )
        for entry, replacement_score in zip(base_order, replacement_scores, strict=True)
    )
    reranked_order = sorted(shortlist, key=lambda candidate: (
        -candidate.replacement_score, candidate.source_position
    ))

    if not target_found:
        reranked_target_rank = None
    elif base_target_rank is not None and base_target_rank > shortlist_k:
        # The target is outside the fixed reranking pool, so its exact full-pool
        # base rank cannot move.
        reranked_target_rank = base_target_rank
    else:
        target_positions = [
            index for index, candidate in enumerate(reranked_order, start=1)
            if candidate.candidate_id == target_id
        ]
        if len(target_positions) != 1:
            raise ShortlistError(
                query_id,
                "target rank is within K but the target is not present exactly once in the fixed shortlist",
            )
        reranked_target_rank = target_positions[0]

    return ShortlistResult(
        query_id=query_id,
        target_id=target_id,
        expected_candidate_count=expected_candidate_count,
        candidate_count=candidate_count,
        shortlist_k=shortlist_k,
        target_in_pool=target_found,
        base_target_rank=base_target_rank,
        reranked_target_rank=reranked_target_rank,
        base_shortlist_ids=tuple(candidate.candidate_id for candidate in shortlist),
        reranked_shortlist_ids=tuple(candidate.candidate_id for candidate in reranked_order),
        rerank_score_count=len(replacement_scores),
        shortlist=shortlist,
    )


def _score_fixed_shortlist(
    query_id: str,
    scorer_records: tuple[ScorerRecordT, ...],
    scorer: Callable[[tuple[ScorerRecordT, ...]], Iterable[float]],
) -> tuple[float, ...]:
    expected_count = len(scorer_records)
    try:
        raw_scores = scorer(scorer_records)
        if isinstance(raw_scores, (str, bytes, bytearray)):
            raise TypeError("scorer returned text instead of a score iterable")
        score_iterator = iter(raw_scores)
    except Exception as error:
        raise ShortlistRerankError(
            query_id,
            f"fixed-shortlist scorer could not start: {error}",
            expected_score_count=expected_count,
            observed_score_count=0,
        ) from error

    scores: list[float] = []
    while len(scores) < expected_count:
        try:
            raw_score = next(score_iterator)
        except StopIteration as error:
            raise ShortlistRerankError(
                query_id,
                "fixed-shortlist scorer returned too few replacement scores",
                expected_score_count=expected_count,
                observed_score_count=len(scores),
            ) from error
        except Exception as error:
            raise ShortlistRerankError(
                query_id,
                f"fixed-shortlist scorer failed after {len(scores)} scores: {error}",
                expected_score_count=expected_count,
                observed_score_count=len(scores),
            ) from error
        try:
            scores.append(_finite_float(raw_score, field="replacement score"))
        except ValueError as error:
            raise ShortlistRerankError(
                query_id,
                f"fixed-shortlist scorer returned an invalid score at index {len(scores)}: {error}",
                expected_score_count=expected_count,
                observed_score_count=len(scores),
            ) from error

    try:
        next(score_iterator)
    except StopIteration:
        return tuple(scores)
    except Exception as error:
        raise ShortlistRerankError(
            query_id,
            f"fixed-shortlist scorer failed after {expected_count} scores: {error}",
            expected_score_count=expected_count,
            observed_score_count=expected_count,
        ) from error
    raise ShortlistRerankError(
        query_id,
        "fixed-shortlist scorer returned too many replacement scores",
        expected_score_count=expected_count,
        observed_score_count=expected_count + 1,
    )


__all__ = [
    "BaseScoredCandidate",
    "CandidateCountMismatchError",
    "CandidateStreamError",
    "PositionAwareScorerRecord",
    "PositionAwareShortlistScorer",
    "ShortlistCandidateEvidence",
    "ShortlistError",
    "ShortlistRerankError",
    "ShortlistResult",
    "TargetBaseScoreError",
    "rank_and_rerank_query",
]
