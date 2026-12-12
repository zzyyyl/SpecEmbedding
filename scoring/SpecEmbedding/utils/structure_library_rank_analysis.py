"""Pure paired rank metrics and error attribution for fixed candidate pools.

The evaluator consumes one ordered validation-query row at a time.  Coverage
records bind each arm's ranking receipt to the corresponding candidate pool;
the evaluator never scores candidates or infers ranks from model outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Mapping, Optional, Sequence

DEFAULT_ARM_NAMES = ("official", "library")
DEFAULT_CUTOFFS = (1, 5, 10, 20)
_DECOMPOSITION_BUCKETS = (
    "candidate_pool_unavailable",
    "truth_not_in_candidate_pool",
    "in_pool_outside_top_k",
    "in_top_k_wrong_at_selected_cutoff",
    "hit_at_selected_cutoff",
)


@dataclass(frozen=True)
class CandidateCoverageRecord:
    """Coverage evidence for one target in one arm's candidate pool.

    ``candidate_count`` may be ``None`` only when that arm's pool could not be
    constructed. Such a row is unreachable and must not carry a target rank or
    shortlist candidates. ``target_id`` should use the paired identity policy
    (the roadmap uses the target's I14 identity) consistently across arms.
    """

    query_id: Hashable
    target_id: Hashable
    candidate_count: Optional[int]
    target_in_pool: bool


@dataclass(frozen=True)
class ArmRankingObservation:
    """Model-independent rank receipt for one arm and validation query.

    Ranks are one-based, and ``None`` means the target is absent. The two ID
    sequences are the complete ordered fixed base shortlist and its reranked
    permutation, not score vectors.
    """

    query_id: Hashable
    candidate_count: Optional[int]
    target_in_pool: bool
    base_target_rank: Optional[int]
    reranked_target_rank: Optional[int]
    base_shortlist_ids: Sequence[Hashable]
    reranked_shortlist_ids: Sequence[Hashable]


@dataclass(frozen=True)
class ArmQueryObservation:
    """Coverage and rank receipts bound together for one arm."""

    coverage: CandidateCoverageRecord
    ranking: ArmRankingObservation


@dataclass(frozen=True)
class PairedQueryObservation:
    """The two candidate-environment observations for one query."""

    query_id: Hashable
    arms: Mapping[str, ArmQueryObservation]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _valid_id(value: object, label: str) -> Hashable:
    try:
        hash(value)
    except TypeError as error:
        raise ValueError(f"{label} must be hashable: {value!r}") from error
    return value  # type: ignore[return-value]


def _rank_value(rank: Optional[int], label: str, *, query_id: Hashable, arm: str) -> Optional[int]:
    if rank is None:
        return None
    _require(type(rank) is int and rank >= 1,
             f"{label} for query {query_id!r}, arm {arm!r} must be a positive one-based rank or None")
    return rank


def _candidate_ids(
    values: Sequence[Hashable], label: str, *, query_id: Hashable, arm: str,
) -> tuple[Hashable, ...]:
    _require(isinstance(values, Sequence) and not isinstance(values, (str, bytes)),
             f"{label} for query {query_id!r}, arm {arm!r} must be an ordered sequence of candidate IDs")
    candidates = tuple(_valid_id(value, f"{label} candidate ID") for value in values)
    _require(len(set(candidates)) == len(candidates),
             f"{label} for query {query_id!r}, arm {arm!r} contains duplicate candidate IDs")
    return candidates


def _coverage_count(record: CandidateCoverageRecord, *, query_id: Hashable, arm: str) -> Optional[int]:
    count = record.candidate_count
    _require(count is None or (type(count) is int and count >= 0),
             f"coverage candidate_count for query {query_id!r}, arm {arm!r} must be a nonnegative integer or None")
    _require(type(record.target_in_pool) is bool,
             f"coverage target_in_pool for query {query_id!r}, arm {arm!r} must be bool")
    if count is None:
        _require(not record.target_in_pool,
                 f"query {query_id!r}, arm {arm!r} cannot cover the target when candidate_count is unknown")
    elif count == 0:
        _require(not record.target_in_pool,
                 f"query {query_id!r}, arm {arm!r} cannot cover the target in an empty pool")
    return count


def _validate_arm(
    query_id: Hashable,
    arm: str,
    observation: ArmQueryObservation,
    *,
    shortlist_k: int,
) -> dict[str, object]:
    coverage = observation.coverage
    ranking = observation.ranking
    _require(coverage.query_id == query_id,
             f"coverage query_id mismatch for query {query_id!r}, arm {arm!r}: {coverage.query_id!r}")
    _require(ranking.query_id == query_id,
             f"ranking query_id mismatch for query {query_id!r}, arm {arm!r}: {ranking.query_id!r}")

    coverage_count = _coverage_count(coverage, query_id=query_id, arm=arm)
    _valid_id(coverage.target_id, f"target ID for query {query_id!r}, arm {arm!r}")
    _require(type(ranking.target_in_pool) is bool,
             f"ranking target_in_pool for query {query_id!r}, arm {arm!r} must be bool")
    _require(ranking.target_in_pool == coverage.target_in_pool,
             f"coverage/ranking target_in_pool mismatch for query {query_id!r}, arm {arm!r}")
    _require(
        ranking.candidate_count is None
        or (type(ranking.candidate_count) is int and ranking.candidate_count >= 0),
        f"ranking candidate_count for query {query_id!r}, arm {arm!r} must be a nonnegative integer or None",
    )
    _require(ranking.candidate_count == coverage_count,
             f"coverage/ranking candidate_count mismatch for query {query_id!r}, arm {arm!r}")

    base_rank = _rank_value(
        ranking.base_target_rank, "base_target_rank", query_id=query_id, arm=arm,
    )
    reranked_rank = _rank_value(
        ranking.reranked_target_rank, "reranked_target_rank", query_id=query_id, arm=arm,
    )
    base_shortlist = _candidate_ids(
        ranking.base_shortlist_ids, "base_shortlist_ids", query_id=query_id, arm=arm,
    )
    reranked_shortlist = _candidate_ids(
        ranking.reranked_shortlist_ids, "reranked_shortlist_ids", query_id=query_id, arm=arm,
    )

    expected_shortlist_size = min(shortlist_k, coverage_count or 0)
    _require(len(base_shortlist) == expected_shortlist_size,
             f"base shortlist length for query {query_id!r}, arm {arm!r} is {len(base_shortlist)}, "
             f"expected {expected_shortlist_size}")
    _require(len(reranked_shortlist) == expected_shortlist_size,
             f"reranked shortlist length for query {query_id!r}, arm {arm!r} is {len(reranked_shortlist)}, "
             f"expected {expected_shortlist_size}")
    _require(set(reranked_shortlist) == set(base_shortlist),
             f"reranking changed fixed shortlist membership for query {query_id!r}, arm {arm!r}")

    if coverage.target_in_pool:
        _require(base_rank is not None and reranked_rank is not None,
                 f"in-pool target requires both ranks for query {query_id!r}, arm {arm!r}")
        _require(coverage_count is not None and base_rank <= coverage_count,
                 f"base rank {base_rank} exceeds candidate pool for query {query_id!r}, arm {arm!r}")
        _require(reranked_rank <= coverage_count,
                 f"reranked rank {reranked_rank} exceeds candidate pool for query {query_id!r}, arm {arm!r}")
        if base_rank <= shortlist_k:
            _require(base_shortlist[base_rank - 1] == coverage.target_id,
                     f"base target rank disagrees with fixed shortlist for query {query_id!r}, arm {arm!r}")
            _require(reranked_rank <= shortlist_k,
                     f"reranked target escaped fixed shortlist for query {query_id!r}, arm {arm!r}")
            _require(reranked_shortlist[reranked_rank - 1] == coverage.target_id,
                     f"reranked target rank disagrees with fixed shortlist for query {query_id!r}, arm {arm!r}")
        else:
            _require(coverage.target_id not in base_shortlist,
                     f"base rank outside shortlist conflicts with target membership for query {query_id!r}, "
                     f"arm {arm!r}")
            _require(coverage.target_id not in reranked_shortlist,
                     f"reranking inserted an outside-shortlist target for query {query_id!r}, arm {arm!r}")
            _require(reranked_rank == base_rank,
                     f"target outside fixed shortlist changed rank for query {query_id!r}, arm {arm!r}: "
                     f"{base_rank} -> {reranked_rank}")
    else:
        _require(base_rank is None and reranked_rank is None,
                 f"out-of-pool target must have no rank for query {query_id!r}, arm {arm!r}")
        _require(coverage.target_id not in base_shortlist and coverage.target_id not in reranked_shortlist,
                 f"out-of-pool target appears in ranked shortlist for query {query_id!r}, arm {arm!r}")

    return {
        "candidate_count": coverage_count,
        "target_id": coverage.target_id,
        "target_in_pool": coverage.target_in_pool,
        "base_rank": base_rank or 0,
        "reranked_rank": reranked_rank or 0,
        "base_shortlist_ids": base_shortlist,
        "reranked_shortlist_ids": reranked_shortlist,
        "reachable": coverage.target_in_pool,
    }


def _metric_values(ranks: Sequence[int], cutoffs: Sequence[int]) -> dict[str, float | int]:
    count = len(ranks)
    result: dict[str, float | int] = {"n": count}
    for cutoff in cutoffs:
        result[f"recall_at_{cutoff}"] = (
            sum(rank > 0 and rank <= cutoff for rank in ranks) / count if count else 0.0
        )
    result["mrr"] = sum((1.0 / rank) if rank > 0 else 0.0 for rank in ranks) / count if count else 0.0
    return result


def _metric_delta(left: Mapping[str, float | int], right: Mapping[str, float | int]) -> dict[str, float]:
    return {
        key: float(right[key] - left[key])
        for key in right
        if key != "n"
    }


def _error_bucket(
    *, candidate_count: Optional[int], target_in_pool: bool, base_rank: int, rank: int,
    shortlist_k: int, selected_cutoff: int,
) -> str:
    if candidate_count is None:
        return "candidate_pool_unavailable"
    if not target_in_pool:
        return "truth_not_in_candidate_pool"
    if base_rank > shortlist_k:
        return "in_pool_outside_top_k"
    if rank <= selected_cutoff:
        return "hit_at_selected_cutoff"
    return "in_top_k_wrong_at_selected_cutoff"


def _decomposition(
    audits: Sequence[Mapping[str, object]], arm: str, stage: str, *,
    total: int, shortlist_k: int, selected_cutoff: int,
) -> dict[str, int | float]:
    counts = {bucket: 0 for bucket in _DECOMPOSITION_BUCKETS}
    rank_key = "base_target_rank" if stage == "base" else "reranked_target_rank"
    for audit in audits:
        record = audit["arms"][arm]  # type: ignore[index]
        bucket = _error_bucket(
            candidate_count=record["candidate_count"],  # type: ignore[index]
            target_in_pool=bool(record["target_in_pool"]),  # type: ignore[index]
            base_rank=int(record["base_target_rank"]),  # type: ignore[index]
            rank=int(record[rank_key]),  # type: ignore[index]
            shortlist_k=shortlist_k,
            selected_cutoff=selected_cutoff,
        )
        counts[bucket] += 1
    return {
        "queries": total,
        "counts": counts,
        "fractions_of_full_denominator": {
            bucket: counts[bucket] / total if total else 0.0 for bucket in _DECOMPOSITION_BUCKETS
        },
    }


def _arm_metrics(
    audits: Sequence[Mapping[str, object]], arm: str, eligible: Sequence[bool], cutoffs: Sequence[int],
) -> dict[str, dict[str, float | int]]:
    arm_rows = [audit["arms"][arm] for audit in audits]  # type: ignore[index]
    base_all = [int(row["base_target_rank"]) for row in arm_rows]  # type: ignore[index]
    reranked_all = [int(row["reranked_target_rank"]) for row in arm_rows]  # type: ignore[index]
    base_reachable = [rank for rank, keep in zip(base_all, eligible, strict=True) if keep]
    reranked_reachable = [rank for rank, keep in zip(reranked_all, eligible, strict=True) if keep]
    base_full_metrics = _metric_values(base_all, cutoffs)
    reranked_full_metrics = _metric_values(reranked_all, cutoffs)
    base_reachable_metrics = _metric_values(base_reachable, cutoffs)
    reranked_reachable_metrics = _metric_values(reranked_reachable, cutoffs)
    return {
        "base_full_denominator": base_full_metrics,
        "reranked_full_denominator": reranked_full_metrics,
        "rerank_increment_full_denominator": _metric_delta(base_full_metrics, reranked_full_metrics),
        "base_reachable_only": base_reachable_metrics,
        "reranked_reachable_only": reranked_reachable_metrics,
        "rerank_increment_reachable_only": _metric_delta(base_reachable_metrics, reranked_reachable_metrics),
    }


def _selected_cutoff_transitions(
    audits: Sequence[Mapping[str, object]], arm: str, eligible: Sequence[bool], selected_cutoff: int,
) -> dict[str, object]:
    arm_rows = [audit["arms"][arm] for audit in audits]  # type: ignore[index]

    def summarize(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
        base_hits = [0 < int(row["base_target_rank"]) <= selected_cutoff for row in rows]
        reranked_hits = [0 < int(row["reranked_target_rank"]) <= selected_cutoff for row in rows]
        counts = {
            "corrected_to_hit": sum(
                not base and reranked for base, reranked in zip(base_hits, reranked_hits, strict=True)
            ),
            "changed_to_wrong": sum(
                base and not reranked for base, reranked in zip(base_hits, reranked_hits, strict=True)
            ),
            "unchanged_hit": sum(
                base and reranked for base, reranked in zip(base_hits, reranked_hits, strict=True)
            ),
            "unchanged_miss": sum(
                not base and not reranked for base, reranked in zip(base_hits, reranked_hits, strict=True)
            ),
        }
        denominator = len(rows)
        return {
            "queries": denominator,
            "counts": counts,
            "fractions_of_denominator": {
                key: count / denominator if denominator else 0.0 for key, count in counts.items()
            },
        }

    reachable_rows = [row for row, keep in zip(arm_rows, eligible, strict=True) if keep]
    return {
        "selected_cutoff": selected_cutoff,
        "full_denominator": summarize(arm_rows),
        "reachable_only": summarize(reachable_rows),
    }


def evaluate_paired_rankings(
    expected_query_ids: Iterable[Hashable],
    observations: Iterable[PairedQueryObservation],
    *,
    shortlist_k: int = 40,
    selected_cutoff: int = 1,
    expected_query_count: Optional[int] = None,
    arm_names: Sequence[str] = DEFAULT_ARM_NAMES,
    cutoffs: Sequence[int] = DEFAULT_CUTOFFS,
) -> dict[str, object]:
    """Aggregate two paired ranking arms and retain a compact per-query audit.

    Inputs must follow ``expected_query_ids`` order. Missing, duplicate, extra,
    and out-of-order rows fail explicitly. All reported metrics use zero for a
    numerical miss; conditional sections include their effective denominator.
    The paired contrast is ``arm_names[1] - arm_names[0]`` on queries where
    both coverage records say the target is in-pool.
    """

    _require(type(shortlist_k) is int and shortlist_k > 0, "shortlist_k must be a positive integer")
    _require(type(selected_cutoff) is int and selected_cutoff > 0,
             "selected_cutoff must be a positive integer")
    _require(selected_cutoff <= shortlist_k,
             "selected_cutoff must not exceed shortlist_k for the fixed-shortlist decomposition")
    normalized_cutoffs = tuple(cutoffs)
    _require(all(type(cutoff) is int and cutoff > 0 for cutoff in normalized_cutoffs),
             "cutoffs must contain positive integers")
    _require(len(set(normalized_cutoffs)) == len(normalized_cutoffs), "cutoffs must be unique")
    _require(set(DEFAULT_CUTOFFS).issubset(normalized_cutoffs),
             f"cutoffs must include Recall@{', @'.join(str(k) for k in DEFAULT_CUTOFFS)}")
    _require(selected_cutoff in normalized_cutoffs,
             "selected_cutoff must be included in cutoffs")
    normalized_cutoffs = tuple(sorted(normalized_cutoffs))
    names = tuple(arm_names)
    _require(len(names) == 2 and all(isinstance(name, str) and name for name in names),
             "arm_names must contain exactly two nonempty names")
    _require(len(set(names)) == 2, "arm_names must be distinct")

    expected = tuple(_valid_id(query_id, "expected query ID") for query_id in expected_query_ids)
    _require(len(set(expected)) == len(expected), "expected_query_ids contains duplicates")
    if expected_query_count is not None:
        _require(type(expected_query_count) is int and expected_query_count >= 0,
                 "expected_query_count must be a nonnegative integer")
        _require(expected_query_count == len(expected),
                 f"expected_query_count={expected_query_count} differs from expected_query_ids length={len(expected)}")

    iterator = iter(observations)
    audits: list[dict[str, object]] = []
    seen: set[Hashable] = set()
    for index, expected_id in enumerate(expected):
        try:
            row = next(iterator)
        except StopIteration as error:
            missing = expected[index:]
            raise ValueError(
                f"missing {len(missing)} paired ranking row(s); first missing query_id={missing[0]!r}"
            ) from error
        _require(isinstance(row, PairedQueryObservation),
                 f"observation at row {index} must be a PairedQueryObservation")
        actual_id = _valid_id(row.query_id, "observation query ID")
        if actual_id in seen:
            raise ValueError(f"duplicate paired ranking row for query_id={actual_id!r}")
        seen.add(actual_id)
        _require(actual_id == expected_id,
                 f"ordered query mismatch at row {index}: expected query_id={expected_id!r}, "
                 f"found query_id={actual_id!r}; expected rows may be missing or extra")
        _require(isinstance(row.arms, Mapping), f"arms for query {actual_id!r} must be a mapping")
        _require(set(row.arms) == set(names),
                 f"query {actual_id!r} arms must be exactly {names!r}; found {tuple(row.arms)!r}")

        normalized_arms: dict[str, dict[str, object]] = {}
        target_ids: set[Hashable] = set()
        for arm in names:
            arm_observation = row.arms[arm]
            _require(isinstance(arm_observation, ArmQueryObservation),
                     f"query {actual_id!r}, arm {arm!r} must be an ArmQueryObservation")
            normalized_arms[arm] = _validate_arm(
                actual_id, arm, arm_observation, shortlist_k=shortlist_k,
            )
            target_ids.add(normalized_arms[arm]["target_id"])  # type: ignore[arg-type]
        _require(len(target_ids) == 1, f"paired target identity differs between arms for query {actual_id!r}")
        reachable_both = all(bool(normalized_arms[arm]["reachable"]) for arm in names)
        per_arm_audit: dict[str, dict[str, object]] = {}
        for arm in names:
            record = normalized_arms[arm]
            base_rank = int(record["base_rank"])
            reranked_rank = int(record["reranked_rank"])
            base_bucket = _error_bucket(
                candidate_count=record["candidate_count"],
                target_in_pool=bool(record["target_in_pool"]), base_rank=base_rank,
                rank=base_rank, shortlist_k=shortlist_k, selected_cutoff=selected_cutoff,
            )
            reranked_bucket = _error_bucket(
                candidate_count=record["candidate_count"],
                target_in_pool=bool(record["target_in_pool"]), base_rank=base_rank,
                rank=reranked_rank, shortlist_k=shortlist_k, selected_cutoff=selected_cutoff,
            )
            per_arm_audit[arm] = {
                "candidate_count": record["candidate_count"],
                "target_id": record["target_id"],
                "target_in_pool": record["target_in_pool"],
                "base_target_rank": base_rank,
                "reranked_target_rank": reranked_rank,
                "base_target_in_fixed_shortlist": base_rank > 0 and base_rank <= shortlist_k,
                "base_error_bucket": base_bucket,
                "reranked_error_bucket": reranked_bucket,
                "base_hit_at": {f"recall_at_{k}": 0 < base_rank <= k for k in normalized_cutoffs},
                "reranked_hit_at": {f"recall_at_{k}": 0 < reranked_rank <= k for k in normalized_cutoffs},
            }
        audits.append({"query_id": actual_id, "both_arms_reachable": reachable_both, "arms": per_arm_audit})

    sentinel = object()
    extra = next(iterator, sentinel)
    if extra is not sentinel:
        _require(isinstance(extra, PairedQueryObservation),
                 "extra row beyond expected denominator is not a PairedQueryObservation")
        extra_id = _valid_id(extra.query_id, "extra observation query ID")
        if extra_id in seen:
            raise ValueError(f"duplicate paired ranking row for query_id={extra_id!r}")
        raise ValueError(f"extra paired ranking row beyond expected denominator: query_id={extra_id!r}")

    total = len(expected)
    eligible_by_arm = {
        arm: [bool(audit["arms"][arm]["target_in_pool"]) for audit in audits]  # type: ignore[index]
        for arm in names
    }
    both_eligible = [bool(audit["both_arms_reachable"]) for audit in audits]
    common_indices = [index for index, keep in enumerate(both_eligible) if keep]
    arm_summaries: dict[str, dict[str, object]] = {}
    for arm in names:
        reachable_count = sum(eligible_by_arm[arm])
        metrics = _arm_metrics(audits, arm, eligible_by_arm[arm], normalized_cutoffs)
        arm_summaries[arm] = {
            "queries": total,
            "reachable_queries": reachable_count,
            "eligible_fraction": reachable_count / total if total else 0.0,
            **metrics,
            "error_decomposition": {
                "selected_cutoff": selected_cutoff,
                "base": _decomposition(
                    audits, arm, "base", total=total, shortlist_k=shortlist_k,
                    selected_cutoff=selected_cutoff,
                ),
                "reranked": _decomposition(
                    audits, arm, "reranked", total=total, shortlist_k=shortlist_k,
                    selected_cutoff=selected_cutoff,
                ),
            },
            "selected_cutoff_transitions": _selected_cutoff_transitions(
                audits, arm, eligible_by_arm[arm], selected_cutoff,
            ),
        }

    paired_arm_metrics: dict[str, dict[str, dict[str, float | int]]] = {}
    for arm in names:
        arm_rows = [audit["arms"][arm] for audit in audits]  # type: ignore[index]
        base = [int(arm_rows[index]["base_target_rank"]) for index in common_indices]  # type: ignore[index]
        reranked = [int(arm_rows[index]["reranked_target_rank"]) for index in common_indices]  # type: ignore[index]
        base_metrics = _metric_values(base, normalized_cutoffs)
        reranked_metrics = _metric_values(reranked, normalized_cutoffs)
        paired_arm_metrics[arm] = {
            "base": base_metrics,
            "reranked": reranked_metrics,
            "rerank_increment": _metric_delta(base_metrics, reranked_metrics),
        }
    first_arm, second_arm = names
    paired_difference = {
        key: _metric_delta(paired_arm_metrics[first_arm][key], paired_arm_metrics[second_arm][key])
        for key in ("base", "reranked", "rerank_increment")
    }
    paired_full_arm_metrics = {
        arm: {
            "base": arm_summaries[arm]["base_full_denominator"],
            "reranked": arm_summaries[arm]["reranked_full_denominator"],
            "rerank_increment": arm_summaries[arm]["rerank_increment_full_denominator"],
        }
        for arm in names
    }
    paired_full_difference = {
        key: _metric_delta(paired_full_arm_metrics[first_arm][key], paired_full_arm_metrics[second_arm][key])
        for key in ("base", "reranked", "rerank_increment")
    }
    return {
        "schema_version": 1,
        "query_count": total,
        "expected_query_count": total,
        "shortlist_k": shortlist_k,
        "selected_cutoff": selected_cutoff,
        "cutoffs": list(normalized_cutoffs),
        "arm_order": list(names),
        "paired_difference_direction": f"{second_arm} - {first_arm}",
        "paired_target_identity": (
            "the same target I14 identity in the target_id field is required and verified across both arms per query"
        ),
        "arms": arm_summaries,
        "paired_full_denominator": {
            "queries": total,
            "per_arm_metrics": paired_full_arm_metrics,
            "paired_difference": paired_full_difference,
        },
        "both_arms_reachable": {
            "queries": len(common_indices),
            "eligible_fraction": len(common_indices) / total if total else 0.0,
            "per_arm_metrics": paired_arm_metrics,
            "paired_difference": paired_difference,
        },
        "query_audit": audits,
    }


__all__ = [
    "ArmQueryObservation",
    "ArmRankingObservation",
    "CandidateCoverageRecord",
    "DEFAULT_ARM_NAMES",
    "DEFAULT_CUTOFFS",
    "PairedQueryObservation",
    "evaluate_paired_rankings",
]
