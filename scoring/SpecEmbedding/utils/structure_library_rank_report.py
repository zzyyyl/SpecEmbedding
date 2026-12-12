"""Paired structure-library rank summaries and provenance-aware error reports.

The ranking evaluator supplies ordered per-query ranks. A separately verified
candidate-context row binds each query to its two candidate pools and to the
library-presence evidence used to explain lookup misses. This module performs
no scoring and does not infer missing library structures from an absent rank.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Hashable, Iterable, Mapping, Sequence

ARMS = ("official", "library")
CUTOFFS = (1, 5, 10, 20)
METRICS = tuple(f"recall_at_{cutoff}" for cutoff in CUTOFFS) + ("mrr",)


@dataclass(frozen=True)
class StratumBin:
    """One explicit numeric interval; endpoints follow the inclusion flags."""

    label: str
    lower: int | float
    upper: int | float | None
    include_lower: bool = True
    include_upper: bool = False


def _count_bins() -> tuple[StratumBin, ...]:
    return (
        StratumBin("0", 0, 0, True, True),
        StratumBin("1–16", 1, 16, True, True),
        StratumBin("17–64", 17, 64, True, True),
        StratumBin("65–256", 65, 256, True, True),
        StratumBin("257–1024", 257, 1024, True, True),
        StratumBin("1025–4096", 1025, 4096, True, True),
        StratumBin("4097–16384", 4097, 16384, True, True),
        StratumBin("16385+", 16385, None, True, False),
    )


DEFAULT_STRATUM_BOUNDS: dict[str, tuple[StratumBin, ...]] = {
    "official_candidate_count": _count_bins(),
    "library_candidate_count": _count_bins(),
    "shared_fraction_of_official_pool": (
        StratumBin("0", 0.0, 0.0, True, True),
        StratumBin("(0, 0.25]", 0.0, 0.25, False, True),
        StratumBin("(0.25, 0.50]", 0.25, 0.50, False, True),
        StratumBin("(0.50, 0.75]", 0.50, 0.75, False, True),
        StratumBin("(0.75, 1.00]", 0.75, 1.00, False, True),
    ),
    "official_same_formula_competitor_count": (
        StratumBin("0", 0, 0, True, True),
        StratumBin("1–4", 1, 4, True, True),
        StratumBin("5–19", 5, 19, True, True),
        StratumBin("20–79", 20, 79, True, True),
        StratumBin("80–319", 80, 319, True, True),
        StratumBin("320+", 320, None, True, False),
    ),
    "library_same_formula_competitor_count": (
        StratumBin("0", 0, 0, True, True),
        StratumBin("1–4", 1, 4, True, True),
        StratumBin("5–19", 5, 19, True, True),
        StratumBin("20–79", 20, 79, True, True),
        StratumBin("80–319", 80, 319, True, True),
        StratumBin("320+", 320, None, True, False),
    ),
}

_STAGE_BUCKETS = (
    "candidate_pool_unavailable",
    "truth_not_in_candidate_pool",
    "in_pool_outside_top_k",
    "entered_top_k_not_top1",
    "top1_hit",
)
_LIBRARY_MISS_EVIDENCE = (
    "library_target_missing",
    "library_presence_unknown",
    "library_target_ineligible",
    "library_target_eligibility_unknown",
    "library_target_outside_window",
    "library_window_status_unknown",
)
_TOP1_TRANSITIONS = (
    "corrected_to_top1",
    "lost_top1",
    "retained_top1",
    "missed_both",
)


@dataclass(frozen=True)
class _PairedRow:
    query_id: Hashable
    target_id: str
    arms: Mapping[str, Mapping[str, Any]]
    context: Mapping[str, Any]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: object) -> bool:
    return type(value) is int


def _nonnegative_int(value: object, label: str, *, allow_none: bool = False) -> int | None:
    if allow_none and value is None:
        return None
    _require(_is_int(value) and value >= 0, f"{label} must be a nonnegative integer")
    return int(value)


def _tri_state(value: object, label: str) -> bool | None:
    _require(value is None or type(value) is bool, f"{label} must be true, false, or null")
    return value  # type: ignore[return-value]


def _as_mapping(value: object, label: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{label} must be a mapping")
    return value  # type: ignore[return-value]


def _check_metric_mapping(actual: object, expected: Mapping[str, float], label: str) -> None:
    mapping = _as_mapping(actual, label)
    for metric, value in expected.items():
        observed = mapping.get(metric)
        expected_value = 0.0 if value is None else value
        _require(
            isinstance(observed, (float, int)) and not isinstance(observed, bool)
            and math.isclose(float(observed), expected_value, rel_tol=0.0, abs_tol=1e-12),
            f"{label}.{metric} differs from query_audit-derived value",
        )


def _validate_evaluator(evaluator: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], int, int]:
    """Check the evaluator summary's denominator fields against its query audit."""
    wrapped = evaluator.get("aggregate")
    if isinstance(wrapped, Mapping) and "query_audit" not in evaluator:
        evaluator = wrapped

    audit_value = evaluator.get("query_audit")
    _require(isinstance(audit_value, Sequence) and not isinstance(audit_value, (str, bytes)),
             "evaluator.query_audit must be an ordered sequence")
    audits = list(audit_value)
    query_count = _nonnegative_int(evaluator.get("query_count"), "evaluator.query_count")
    expected_count = _nonnegative_int(
        evaluator.get("expected_query_count"), "evaluator.expected_query_count",
    )
    _require(query_count == len(audits), "evaluator query_count differs from query_audit length")
    _require(expected_count == len(audits), "evaluator expected_query_count differs from query_audit length")
    if "arm_order" in evaluator:
        _require(tuple(evaluator["arm_order"]) == ARMS, "evaluator arm_order must be official, library")

    common_count = 0
    seen_ids: set[Hashable] = set()
    actual_reachable = Counter({arm: 0 for arm in ARMS})
    normalized_audits: list[Mapping[str, Any]] = []
    shortlist_k = _nonnegative_int(evaluator.get("shortlist_k"), "evaluator.shortlist_k")
    _require(shortlist_k is not None and shortlist_k > 0, "evaluator.shortlist_k must be positive")

    for index, audit_value in enumerate(audits):
        audit = _as_mapping(audit_value, f"query_audit[{index}]")
        query_id = audit.get("query_id")
        try:
            hash(query_id)
        except TypeError as error:
            raise ValueError(f"query_audit[{index}].query_id must be hashable") from error
        _require(query_id not in seen_ids, f"duplicate query_audit query_id at row {index}: {query_id!r}")
        seen_ids.add(query_id)
        arms = _as_mapping(audit.get("arms"), f"query_audit[{index}].arms")
        _require(set(arms) == set(ARMS), f"query_audit[{index}] must contain exactly {ARMS!r}")
        target_ids: set[str] = set()
        per_row_reachable: dict[str, bool] = {}
        for arm in ARMS:
            record = _as_mapping(arms[arm], f"query_audit[{index}].arms[{arm!r}]")
            target_id = record.get("target_id")
            _require(isinstance(target_id, str) and target_id,
                     f"query_audit[{index}].arms[{arm!r}].target_id must be a nonempty string")
            target_ids.add(target_id)
            count = _nonnegative_int(
                record.get("candidate_count"),
                f"query_audit[{index}].arms[{arm!r}].candidate_count",
                allow_none=True,
            )
            in_pool = record.get("target_in_pool")
            _require(type(in_pool) is bool, f"query_audit[{index}].arms[{arm!r}].target_in_pool must be bool")
            base_rank = _nonnegative_int(
                record.get("base_target_rank"), f"query_audit[{index}].arms[{arm!r}].base_target_rank",
            )
            reranked_rank = _nonnegative_int(
                record.get("reranked_target_rank"),
                f"query_audit[{index}].arms[{arm!r}].reranked_target_rank",
            )
            _require(base_rank is not None and reranked_rank is not None,
                     f"query_audit[{index}] rank values cannot be null")
            if in_pool:
                _require(count is not None and count > 0, f"in-pool target has no candidates at row {index}")
                _require(base_rank > 0 and reranked_rank > 0,
                         f"in-pool target has missing rank at row {index}, arm {arm!r}")
                _require(base_rank <= count and reranked_rank <= count,
                         f"rank exceeds candidate_count at row {index}, arm {arm!r}")
                actual_reachable[arm] += 1
                if base_rank > shortlist_k:
                    _require(reranked_rank == base_rank,
                             f"out-of-shortlist target changed rank at row {index}, arm {arm!r}")
                else:
                    _require(reranked_rank <= shortlist_k,
                             f"reranked target escaped shortlist at row {index}, arm {arm!r}")
            else:
                _require(base_rank == 0 and reranked_rank == 0,
                         f"out-of-pool target must have zero ranks at row {index}, arm {arm!r}")
                _require(count is None or count >= 0, f"invalid candidate count at row {index}, arm {arm!r}")
            if "base_target_in_fixed_shortlist" in record:
                expected_shortlist = bool(in_pool and base_rank <= shortlist_k)
                _require(record["base_target_in_fixed_shortlist"] is expected_shortlist,
                         f"shortlist flag mismatch at row {index}, arm {arm!r}")
            per_row_reachable[arm] = in_pool
        _require(len(target_ids) == 1, f"target I14 identity differs between arms at row {index}")
        both = all(per_row_reachable.values())
        _require(audit.get("both_arms_reachable") is both,
                 f"both_arms_reachable flag mismatch at row {index}")
        common_count += both
        normalized_audits.append(audit)

    common_summary = _as_mapping(evaluator.get("both_arms_reachable"), "evaluator.both_arms_reachable")
    _require(_nonnegative_int(common_summary.get("queries"),
                              "evaluator.both_arms_reachable.queries") == common_count,
             "evaluator common-in-pool denominator differs from query_audit")
    arm_summaries = _as_mapping(evaluator.get("arms"), "evaluator.arms")
    _require(set(arm_summaries) == set(ARMS), "evaluator.arms must contain exactly official and library")
    for arm in ARMS:
        summary = _as_mapping(arm_summaries[arm], f"evaluator.arms[{arm!r}]")
        _require(summary.get("queries") == query_count,
                 f"evaluator.arms[{arm!r}].queries differs from full denominator")
        _require(summary.get("reachable_queries") == actual_reachable[arm],
                 f"evaluator.arms[{arm!r}].reachable_queries differs from query_audit")
        for key in ("base_full_denominator", "reranked_full_denominator"):
            metrics = _as_mapping(summary.get(key), f"evaluator.arms[{arm!r}].{key}")
            _require(metrics.get("n") == query_count,
                     f"evaluator.arms[{arm!r}].{key}.n differs from full denominator")
        reachable_metrics = _as_mapping(summary.get("base_reachable_only"),
                                        f"evaluator.arms[{arm!r}].base_reachable_only")
        _require(reachable_metrics.get("n") == actual_reachable[arm],
                 f"evaluator.arms[{arm!r}] reachable denominator differs from query_audit")

    common = common_summary
    per_arm = _as_mapping(common.get("per_arm_metrics"), "evaluator.both_arms_reachable.per_arm_metrics")
    for arm in ARMS:
        metric_set = _as_mapping(per_arm.get(arm), f"evaluator common metrics for {arm!r}")
        _require(_as_mapping(metric_set.get("base"), f"common {arm} base").get("n") == common_count,
                 f"evaluator common base denominator differs for {arm!r}")
        _require(_as_mapping(metric_set.get("reranked"), f"common {arm} reranked").get("n") == common_count,
                 f"evaluator common reranked denominator differs for {arm!r}")
    return normalized_audits, query_count, common_count


def _validate_contexts(
    audits: Sequence[Mapping[str, Any]],
    candidate_contexts: Iterable[Mapping[str, Any]],
) -> list[_PairedRow]:
    rows: list[_PairedRow] = []
    iterator = iter(candidate_contexts)
    seen: set[Hashable] = set()
    required = {
        "query_id",
        "target_id",
        "official_candidate_count",
        "library_candidate_count",
        "shared_candidate_identity_count",
        "library_target_present",
        "library_target_eligible",
        "library_target_in_window",
        "official_same_formula_competitor_count",
        "library_same_formula_competitor_count",
    }
    for index, audit in enumerate(audits):
        try:
            raw_context = next(iterator)
        except StopIteration as error:
            raise ValueError(f"candidate context is missing row {index}") from error
        context = _as_mapping(raw_context, f"candidate_context[{index}]")
        missing = required - set(context)
        _require(not missing, f"candidate_context[{index}] is missing fields {sorted(missing)!r}")
        query_id = context["query_id"]
        try:
            hash(query_id)
        except TypeError as error:
            raise ValueError(f"candidate_context[{index}].query_id must be hashable") from error
        _require(query_id not in seen, f"duplicate candidate context query_id {query_id!r}")
        seen.add(query_id)
        expected_id = audit["query_id"]
        _require(query_id == expected_id,
                 f"candidate context order/query mismatch at row {index}: "
                 f"expected {expected_id!r}, found {query_id!r}")
        target_id = context["target_id"]
        _require(isinstance(target_id, str) and target_id,
                 f"candidate_context[{index}].target_id must be a nonempty I14 string")
        audit_arms = audit["arms"]
        _require(all(audit_arms[arm]["target_id"] == target_id for arm in ARMS),
                 f"candidate context target_id differs from paired rank audit at row {index}")

        counts: dict[str, int | None] = {}
        for arm in ARMS:
            field = f"{arm}_candidate_count"
            count = _nonnegative_int(context[field], f"candidate_context[{index}].{field}", allow_none=True)
            _require(count == audit_arms[arm]["candidate_count"],
                     f"candidate context {field} differs from rank audit at row {index}")
            counts[arm] = count
        shared = _nonnegative_int(
            context["shared_candidate_identity_count"],
            f"candidate_context[{index}].shared_candidate_identity_count",
            allow_none=True,
        )
        if counts["official"] is None or counts["library"] is None:
            _require(shared is None,
                     f"shared candidate count must be unknown if either pool is unavailable at row {index}")
        else:
            _require(shared is not None and shared <= min(counts["official"], counts["library"]),
                     f"shared candidate count exceeds a pool at row {index}")
        for arm in ARMS:
            field = f"{arm}_same_formula_competitor_count"
            value = _nonnegative_int(context[field], f"candidate_context[{index}].{field}", allow_none=True)
            count = counts[arm]
            in_pool = bool(audit_arms[arm]["target_in_pool"])
            if count is None:
                _require(value is None, f"{field} must be unknown if its pool is unavailable at row {index}")
            else:
                _require(value is not None, f"{field} must be counted when its pool is available at row {index}")
                _require(value <= count - int(in_pool),
                         f"{field} exceeds available non-target candidates at row {index}")
        present = _tri_state(context["library_target_present"],
                             f"candidate_context[{index}].library_target_present")
        eligible = _tri_state(context["library_target_eligible"],
                              f"candidate_context[{index}].library_target_eligible")
        in_window = _tri_state(context["library_target_in_window"],
                               f"candidate_context[{index}].library_target_in_window")
        library_in_pool = bool(audit_arms["library"]["target_in_pool"])
        if in_window is True:
            _require(library_in_pool and present is True and eligible is True,
                     f"in-window target evidence conflicts with library rank audit at row {index}")
        if library_in_pool:
            _require(in_window is True and present is True and eligible is True,
                     f"in-pool library target lacks positive presence/window/eligibility at row {index}")
        if present is False:
            _require(in_window is not True,
                     f"library target is marked absent but also in-window at row {index}")
        if present is None:
            _require(in_window is not True,
                     f"unknown library presence cannot have a positive in-window target at row {index}")

        rows.append(_PairedRow(query_id, target_id, audit_arms, context))
    sentinel = object()
    extra = next(iterator, sentinel)
    _require(extra is sentinel, "candidate context has rows beyond the evaluator denominator")
    return rows


def _metric_vector(rank: int, cutoff: int) -> float:
    if cutoff == 0:
        return 0.0 if rank == 0 else 1.0 / rank
    return float(0 < rank <= cutoff)


def _metric_values(
    rows: Sequence[_PairedRow], arm: str, stage: str, *, target_weighted: bool,
) -> dict[str, float | None]:
    if not rows:
        return {metric: None for metric in METRICS}
    by_target: dict[str, list[_PairedRow]] = defaultdict(list)
    if target_weighted:
        for row in rows:
            by_target[row.target_id].append(row)
    result: dict[str, float | None] = {}
    for metric, cutoff in zip(METRICS, (*CUTOFFS, 0), strict=True):
        if target_weighted:
            target_means = []
            for target_rows in by_target.values():
                target_means.append(
                    sum(
                        _metric_vector(int(row.arms[arm][f"{stage}_target_rank"]), cutoff)
                        for row in target_rows
                    ) / len(target_rows)
                )
            result[metric] = sum(target_means) / len(target_means)
        else:
            result[metric] = sum(
                _metric_vector(int(row.arms[arm][f"{stage}_target_rank"]), cutoff)
                for row in rows
            ) / len(rows)
    return result


def _difference(left: Mapping[str, float | None], right: Mapping[str, float | None]) -> dict[str, float | None]:
    return {
        metric: (None if left[metric] is None or right[metric] is None else right[metric] - left[metric])
        for metric in METRICS
    }


def _paired_metrics(rows: Sequence[_PairedRow], *, target_weighted: bool) -> dict[str, Any]:
    arm_values: dict[str, dict[str, dict[str, float | None]]] = {}
    for arm in ARMS:
        base = _metric_values(rows, arm, "base", target_weighted=target_weighted)
        reranked = _metric_values(rows, arm, "reranked", target_weighted=target_weighted)
        arm_values[arm] = {"base": base, "reranked": reranked, "gain": _difference(base, reranked)}
    return {
        "weighting": "equal_weight_per_target_i14" if target_weighted else "equal_weight_per_query",
        "arms": arm_values,
        "library_minus_official": {
            stage: _difference(arm_values["official"][stage], arm_values["library"][stage])
            for stage in ("base", "reranked", "gain")
        },
    }


def _target_query_counts(rows: Sequence[_PairedRow]) -> dict[str, int]:
    counts = Counter(row.target_id for row in rows)
    return dict(sorted(counts.items()))


def _rank_stage(row: _PairedRow, arm: str, stage: str, shortlist_k: int) -> str:
    record = row.arms[arm]
    count = record["candidate_count"]
    if count is None:
        return "candidate_pool_unavailable"
    if not record["target_in_pool"]:
        return "truth_not_in_candidate_pool"
    rank = int(record[f"{stage}_target_rank"])
    if rank > shortlist_k:
        return "in_pool_outside_top_k"
    if rank == 1:
        return "top1_hit"
    return "entered_top_k_not_top1"


def _library_miss_evidence(row: _PairedRow) -> str:
    context = row.context
    present = context["library_target_present"]
    eligible = context["library_target_eligible"]
    in_window = context["library_target_in_window"]
    if present is False:
        return "library_target_missing"
    if present is None:
        return "library_presence_unknown"
    if eligible is False:
        return "library_target_ineligible"
    if eligible is None:
        return "library_target_eligibility_unknown"
    if in_window is False:
        return "library_target_outside_window"
    if in_window is None:
        return "library_window_status_unknown"
    raise ValueError(f"query {row.query_id!r}: positive in-window evidence conflicts with library miss")


def _count_summary(counts: Mapping[str, int], denominator: int) -> dict[str, Any]:
    return {
        "denominator": denominator,
        "counts": dict(counts),
        "fractions": {
            key: (count / denominator if denominator else None)
            for key, count in counts.items()
        },
    }


def _error_summary(rows: Sequence[_PairedRow], shortlist_k: int) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    denominator = len(rows)
    for arm in ARMS:
        pool_states = Counter({"unavailable": 0, "empty": 0, "nonempty": 0})
        for row in rows:
            count = row.arms[arm]["candidate_count"]
            pool_states["unavailable" if count is None else "empty" if count == 0 else "nonempty"] += 1
        rank_stages: dict[str, Any] = {}
        for stage in ("base", "reranked"):
            counts = Counter({key: 0 for key in _STAGE_BUCKETS})
            for row in rows:
                counts[_rank_stage(row, arm, stage, shortlist_k)] += 1
            rank_stages[stage] = _count_summary(counts, denominator)
        transitions = Counter({key: 0 for key in _TOP1_TRANSITIONS})
        for row in rows:
            base_hit = int(row.arms[arm]["base_target_rank"]) == 1
            reranked_hit = int(row.arms[arm]["reranked_target_rank"]) == 1
            if base_hit and reranked_hit:
                transitions["retained_top1"] += 1
            elif base_hit:
                transitions["lost_top1"] += 1
            elif reranked_hit:
                transitions["corrected_to_top1"] += 1
            else:
                transitions["missed_both"] += 1
        entry: dict[str, Any] = {
            "candidate_pool_state": _count_summary(pool_states, denominator),
            "rank_stage": rank_stages,
            "top1_transitions": _count_summary(transitions, denominator),
        }
        if arm == "library":
            misses = [row for row in rows if not row.arms["library"]["target_in_pool"]]
            evidence = Counter({key: 0 for key in _LIBRARY_MISS_EVIDENCE})
            for row in misses:
                evidence[_library_miss_evidence(row)] += 1
            entry["miss_evidence"] = _count_summary(evidence, len(misses))
        arms[arm] = entry
    return {"denominator": denominator, "shortlist_k": shortlist_k, "arms": arms}


def _scope_summary(rows: Sequence[_PairedRow], shortlist_k: int) -> dict[str, Any]:
    return {
        "denominator": len(rows),
        "target_i14_count": len({row.target_id for row in rows}),
        "target_query_counts": _target_query_counts(rows),
        "query_weighted": _paired_metrics(rows, target_weighted=False),
        "target_i14_equal_weighted": _paired_metrics(rows, target_weighted=True),
        "error_decomposition": _error_summary(rows, shortlist_k),
    }


def _bounds_json(bound: StratumBin) -> dict[str, Any]:
    return {
        "label": bound.label,
        "lower": bound.lower,
        "upper": bound.upper,
        "include_lower": bound.include_lower,
        "include_upper": bound.include_upper,
    }


def _validate_bounds(
    supplied: Mapping[str, Sequence[StratumBin]] | None,
) -> dict[str, tuple[StratumBin, ...]]:
    result = dict(DEFAULT_STRATUM_BOUNDS)
    if supplied is not None:
        _require(isinstance(supplied, Mapping), "group_boundaries must be a mapping")
        unknown = set(supplied) - set(result)
        _require(not unknown, f"unknown group boundary dimensions: {sorted(unknown)!r}")
        result.update({key: tuple(value) for key, value in supplied.items()})
    for dimension, bins in result.items():
        _require(bool(bins), f"group boundaries for {dimension} cannot be empty")
        _require(all(isinstance(bound, StratumBin) for bound in bins),
                 f"{dimension} boundaries must be StratumBin values")
        labels = [bound.label for bound in bins]
        _require(all(isinstance(label, str) and label and label != "unknown" for label in labels),
                 f"invalid or reserved group label in {dimension}")
        _require(len(set(labels)) == len(labels), f"duplicate group label in {dimension}")
        for bound in bins:
            _require(type(bound.include_lower) is bool and type(bound.include_upper) is bool,
                     f"{dimension} boundary endpoint flags must be booleans")
            _require(type(bound.lower) in (int, float) and math.isfinite(float(bound.lower)),
                     f"{dimension} lower bound must be finite numeric")
            if bound.upper is not None:
                _require(type(bound.upper) in (int, float) and math.isfinite(float(bound.upper)),
                         f"{dimension} upper bound must be finite numeric or None")
                _require(bound.lower < bound.upper or (
                    bound.lower == bound.upper and bound.include_lower and bound.include_upper
                ), f"invalid bounds for {dimension} bin {bound.label!r}")
            _require(bound.lower >= 0, f"{dimension} lower bounds cannot be negative")
        for index, left in enumerate(bins):
            for right in bins[index + 1:]:
                lower = max(left.lower, right.lower)
                upper_candidates = [value for value in (left.upper, right.upper) if value is not None]
                upper = min(upper_candidates) if upper_candidates else None
                if upper is None or lower < upper:
                    overlap = upper is None or lower < upper
                elif lower == upper:
                    overlap = _in_bound(lower, left) and _in_bound(lower, right)
                else:
                    overlap = False
                _require(not overlap,
                         f"overlapping bounds in {dimension}: {left.label!r} and {right.label!r}")
    return result


def _in_bound(value: int | float, bound: StratumBin) -> bool:
    above_lower = value > bound.lower or (bound.include_lower and value == bound.lower)
    below_upper = bound.upper is None or value < bound.upper or (bound.include_upper and value == bound.upper)
    return above_lower and below_upper


def _stratum_value(row: _PairedRow, dimension: str) -> int | float | None:
    context = row.context
    if dimension == "shared_fraction_of_official_pool":
        official_count = context["official_candidate_count"]
        shared_count = context["shared_candidate_identity_count"]
        if official_count in (None, 0) or shared_count is None:
            return None
        return shared_count / official_count
    field = dimension
    return context[field]


def _group_label(value: int | float | None, bins: Sequence[StratumBin], *, label: str) -> str:
    if value is None:
        return "unknown"
    matches = [bound.label for bound in bins if _in_bound(value, bound)]
    _require(len(matches) == 1, f"value {value!r} maps to {len(matches)} bins for {label}")
    return matches[0]


def _stratification(
    rows: Sequence[_PairedRow],
    shortlist_k: int,
    bounds: Mapping[str, Sequence[StratumBin]],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "selection_policy": "Fixed numeric bounds; bins are not selected using outcome values.",
        "definitions": {dimension: [_bounds_json(bound) for bound in bins]
                        for dimension, bins in bounds.items()},
        "boundary_rationale": (
            "Candidate-count bands use explicit small-pool ranges and 4x tail bands; "
            "shared-pool overlap uses quarter intervals; formula-competitor bands widen with count."
        ),
        "dimensions": {},
    }
    dimensions: dict[str, Any] = result["dimensions"]
    for dimension, bins in bounds.items():
        labels = [bound.label for bound in bins] + ["unknown"]
        grouped: dict[str, list[_PairedRow]] = {label: [] for label in labels}
        for row in rows:
            value = _stratum_value(row, dimension)
            grouped[_group_label(value, bins, label=dimension)].append(row)
        entries = []
        for group_label in labels:
            selected = grouped[group_label]
            common = [row for row in selected if all(row.arms[arm]["target_in_pool"] for arm in ARMS)]
            entries.append({
                "label": group_label,
                "bounds": next(
                    (_bounds_json(bound) for bound in bins if bound.label == group_label),
                    None,
                ),
                "scopes": {
                    "full": {
                        "denominator": len(selected),
                        "target_i14_count": len({row.target_id for row in selected}),
                        "query_weighted": _paired_metrics(selected, target_weighted=False),
                        "target_i14_equal_weighted": _paired_metrics(selected, target_weighted=True),
                    },
                    "both_arms_reachable": {
                        "denominator": len(common),
                        "target_i14_count": len({row.target_id for row in common}),
                        "query_weighted": _paired_metrics(common, target_weighted=False),
                        "target_i14_equal_weighted": _paired_metrics(common, target_weighted=True),
                    },
                },
            })
        dimensions[dimension] = entries
    return result


def _format_metric(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric.startswith("recall_at_"):
        return f"{value * 100:.2f}%"
    return f"{value:.4f}"


def _markdown_value(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _comparison_markdown(scopes: Mapping[str, Any], sources: Mapping[str, str]) -> str:
    lines = [
        "| 范围 | 加权方式 | 指标 | 官方 base | 官方 reranked | 官方增益 | 查库 base | 查库 reranked | 查库增益 | 查库−官方增益差 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope_name, title in (("full", "全量"), ("both_arms_reachable", "两臂真值共同入池")):
        scope = scopes[scope_name]
        for weighting_key, weighting_name in (
            ("query_weighted", "等谱"),
            ("target_i14_equal_weighted", "I14 等权"),
        ):
            metrics = scope[weighting_key]
            for metric in METRICS:
                official = metrics["arms"]["official"]
                library = metrics["arms"]["library"]
                gain_difference = metrics["library_minus_official"]["gain"][metric]
                lines.append(
                    f"| {title} (n={scope['denominator']}, I14={scope['target_i14_count']}) "
                    f"| {weighting_name} | {metric} "
                    f"| {_format_metric(metric, official['base'][metric])} "
                    f"| {_format_metric(metric, official['reranked'][metric])} "
                    f"| {_format_metric(metric, official['gain'][metric])} "
                    f"| {_format_metric(metric, library['base'][metric])} "
                    f"| {_format_metric(metric, library['reranked'][metric])} "
                    f"| {_format_metric(metric, library['gain'][metric])} "
                    f"| {_format_metric(metric, gain_difference)} |"
                )
    lines.extend([
        "",
        "Recall 以百分比显示；MRR 为无量纲数值。空分母显示为 `—`。",
        f"来源：evaluator={_markdown_value(sources['evaluator'])}；"
        f"candidate_context={_markdown_value(sources['candidate_context'])}。",
    ])
    return "\n".join(lines)


def _error_markdown(scopes: Mapping[str, Any], sources: Mapping[str, str]) -> str:
    lines = [
        "| 范围 | 臂 | 阶段/证据 | 状态 | 查询数 | 分母 | 比例 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for scope_name, title in (("full", "全量"), ("both_arms_reachable", "两臂真值共同入池")):
        errors = scopes[scope_name]["error_decomposition"]
        for arm in ARMS:
            pool_state = errors["arms"][arm]["candidate_pool_state"]
            for state, count in pool_state["counts"].items():
                fraction = pool_state["fractions"][state]
                rendered = "—" if fraction is None else f"{fraction * 100:.2f}%"
                lines.append(
                    f"| {title} | {arm} | candidate-pool state | {state} | {count} "
                    f"| {pool_state['denominator']} | {rendered} |"
                )
            for stage in ("base", "reranked"):
                summary = errors["arms"][arm]["rank_stage"][stage]
                for bucket, count in summary["counts"].items():
                    fraction = summary["fractions"][bucket]
                    rendered = "—" if fraction is None else f"{fraction * 100:.2f}%"
                    lines.append(
                        f"| {title} | {arm} | {stage} rank | {bucket} | {count} "
                        f"| {summary['denominator']} | {rendered} |"
                    )
            transitions = errors["arms"][arm]["top1_transitions"]
            for outcome, count in transitions["counts"].items():
                fraction = transitions["fractions"][outcome]
                rendered = "—" if fraction is None else f"{fraction * 100:.2f}%"
                lines.append(
                    f"| {title} | {arm} | base→reranked Top-1 | {outcome} | {count} "
                    f"| {transitions['denominator']} | {rendered} |"
                )
        evidence = errors["arms"]["library"]["miss_evidence"]
        for category, count in evidence["counts"].items():
            fraction = evidence["fractions"][category]
            rendered = "—" if fraction is None else f"{fraction * 100:.2f}%"
            lines.append(
                f"| {title} | library | 真值未入查库池证据 | {category} | {count} "
                f"| {evidence['denominator']} | {rendered} |"
            )
    lines.extend([
        "",
        "查库 miss 证据比例的分母是该范围内的查库真值 miss 数；其余行按对应范围全分母计算。",
        "`library_target_missing` 仅由明确 `false` 证据计入；`null` 保留为 presence unknown。",
        f"来源：evaluator={_markdown_value(sources['evaluator'])}；"
        f"candidate_context={_markdown_value(sources['candidate_context'])}。",
    ])
    return "\n".join(lines)


def _verify_query_weighted_metrics(
    evaluator: Mapping[str, Any],
    scopes: Mapping[str, Any],
    query_count: int,
    common_count: int,
) -> None:
    full = scopes["full"]["query_weighted"]
    common = scopes["both_arms_reachable"]["query_weighted"]
    arm_summaries = evaluator["arms"]
    for arm in ARMS:
        summary = arm_summaries[arm]
        for stage in ("base", "reranked"):
            key = "base_full_denominator" if stage == "base" else "reranked_full_denominator"
            _check_metric_mapping(summary[key], full["arms"][arm][stage], f"evaluator.{arm}.{key}")
            common_metrics = evaluator["both_arms_reachable"]["per_arm_metrics"][arm][stage]
            _check_metric_mapping(common_metrics, common["arms"][arm][stage],
                                  f"evaluator common {arm}.{stage}")
        _check_metric_mapping(summary["rerank_increment_full_denominator"],
                              full["arms"][arm]["gain"], f"evaluator.{arm}.full gain")
        common_gain = evaluator["both_arms_reachable"]["per_arm_metrics"][arm]["rerank_increment"]
        _check_metric_mapping(common_gain, common["arms"][arm]["gain"],
                              f"evaluator common {arm}.gain")
    for scope_key, observed in (
        ("paired_full_denominator", full),
        ("both_arms_reachable", common),
    ):
        expected_diff = observed["library_minus_official"]
        actual_scope = _as_mapping(evaluator[scope_key], f"evaluator.{scope_key}")
        expected_count = query_count if scope_key == "paired_full_denominator" else common_count
        _require(actual_scope.get("queries") == expected_count,
                 f"evaluator.{scope_key}.queries differs from recomputed denominator")
        _check_metric_mapping(actual_scope["paired_difference"]["base"], expected_diff["base"],
                              f"evaluator.{scope_key}.paired_difference.base")
        _check_metric_mapping(actual_scope["paired_difference"]["reranked"], expected_diff["reranked"],
                              f"evaluator.{scope_key}.paired_difference.reranked")
        _check_metric_mapping(actual_scope["paired_difference"]["rerank_increment"], expected_diff["gain"],
                              f"evaluator.{scope_key}.paired_difference.gain")


def build_structure_library_rank_report(
    evaluator: Mapping[str, Any],
    candidate_contexts: Iterable[Mapping[str, Any]],
    *,
    candidate_context_source: str,
    evaluator_source: str,
    group_boundaries: Mapping[str, Sequence[StratumBin]] | None = None,
) -> dict[str, Any]:
    """Build independently checkable paired metrics and candidate-miss report.

    ``evaluator`` is the aggregate returned by the paired rank evaluator, or a
    verified receipt readback containing that aggregate. ``candidate_contexts``
    must follow query order and provide one row per query. Ranks use zero for a
    miss; formulas and identity-based pooling are counted by the caller.
    """
    _require(isinstance(evaluator, Mapping), "evaluator must be a mapping")
    wrapped = evaluator.get("aggregate")
    normalized_evaluator = wrapped if isinstance(wrapped, Mapping) and "query_audit" not in evaluator else evaluator
    _require(isinstance(candidate_context_source, str) and candidate_context_source.strip(),
             "candidate_context_source must identify its input")
    _require(isinstance(evaluator_source, str) and evaluator_source.strip(),
             "evaluator_source must identify its input")
    audits, query_count, common_count = _validate_evaluator(evaluator)
    rows = _validate_contexts(audits, candidate_contexts)
    _require(len(rows) == query_count, "candidate context denominator differs from evaluator")
    shortlist_k = int(normalized_evaluator["shortlist_k"])
    full_rows = rows
    common_rows = [row for row in rows if all(row.arms[arm]["target_in_pool"] for arm in ARMS)]
    _require(len(common_rows) == common_count, "recomputed common-in-pool denominator differs")
    scopes = {
        "full": _scope_summary(full_rows, shortlist_k),
        "both_arms_reachable": _scope_summary(common_rows, shortlist_k),
    }
    _verify_query_weighted_metrics(normalized_evaluator, scopes, query_count, common_count)
    bounds = _validate_bounds(group_boundaries)
    sources = {
        "evaluator": evaluator_source,
        "candidate_context": candidate_context_source,
    }
    report = {
        "schema_version": 1,
        "sources": sources,
        "identity_policy": "Same target I14 identity is required across evaluator arms and candidate context.",
        "arm_order": list(ARMS),
        "paired_difference_direction": "library - official",
        "query_count": query_count,
        "denominators": {
            "full": query_count,
            "both_arms_reachable": common_count,
        },
        "shortlist_k": shortlist_k,
        "metric_definitions": {
            "recall_at_k": "Fraction of the scope denominator with target rank in [1, k].",
            "mrr": "Mean reciprocal target rank; rank zero contributes zero.",
            "gain": "reranked - base, computed within each arm.",
            "library_minus_official": (
                "library arm metric minus official arm metric; gain difference is the paired environment contrast."
            ),
            "target_i14_equal_weighted": "Mean per-target metric, then equal mean across target I14 identities.",
        },
        "scopes": scopes,
        "stratification": _stratification(rows, shortlist_k, bounds),
    }
    report["markdown_tables"] = {
        "candidate_environment_comparison": _comparison_markdown(scopes, sources),
        "error_decomposition": _error_markdown(scopes, sources),
    }
    return report


__all__ = [
    "DEFAULT_STRATUM_BOUNDS",
    "StratumBin",
    "build_structure_library_rank_report",
]
