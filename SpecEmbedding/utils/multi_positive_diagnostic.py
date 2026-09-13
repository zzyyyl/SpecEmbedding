"""CPU diagnostics for multi-positive softmax logits.

The input convention matches the alignment loss: rows are spectrum queries,
columns are molecule queries, and ``positive_mask`` marks every valid positive
pair.  The returned summary is JSON-ready; per-query arrays stay separate so
callers can persist them in an NPZ alongside a raw-forward receipt.
"""

from __future__ import annotations

from typing import Any

import numpy as np

GAP_TOLERANCE = 1e-12
_ARRAY_KEYS = (
    "L_avg",
    "L_marg",
    "log_m",
    "gap",
    "total_positive_probability",
    "within_positive_entropy",
    "effective_positive_count",
    "max_within_positive_probability",
    "positive_count",
)


def _validate_inputs(logits: np.ndarray, positive_mask: np.ndarray) -> int:
    if not isinstance(logits, np.ndarray) or logits.dtype != np.dtype(np.float32):
        raise ValueError("logits must be a numpy float32 array")
    if not isinstance(positive_mask, np.ndarray) or positive_mask.dtype != np.dtype(np.bool_):
        raise ValueError("positive_mask must be a numpy bool array")
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[0] != logits.shape[1]:
        raise ValueError("logits must be a nonempty square matrix")
    if positive_mask.shape != logits.shape:
        raise ValueError("positive_mask must have the same square shape as logits")
    if not np.isfinite(logits).all():
        raise ValueError("logits must contain only finite values")
    if not positive_mask.any(axis=1).all() or not positive_mask.any(axis=0).all():
        raise ValueError("positive_mask must contain a positive in every row and column")
    return int(logits.shape[0])


def _direction_arrays(logits: np.ndarray, positive_mask: np.ndarray, gap_tolerance: float) -> dict[str, np.ndarray]:
    scores = np.asarray(logits, dtype=np.float64)
    mask = np.asarray(positive_mask, dtype=np.bool_)
    counts = mask.sum(axis=1, dtype=np.int64)

    row_max = scores.max(axis=1)
    log_z = row_max + np.log(np.exp(scores - row_max[:, None]).sum(axis=1))
    positive_scores = np.where(mask, scores, -np.inf)
    positive_max = positive_scores.max(axis=1)
    log_positive_z = positive_max + np.log(
        np.exp(positive_scores - positive_max[:, None]).sum(axis=1)
    )

    log_probs = scores - log_z[:, None]
    positive_log_probability = log_positive_z - log_z
    l_avg = -np.where(mask, log_probs, 0.0).sum(axis=1) / counts
    l_marg = -positive_log_probability
    log_m = np.log(counts.astype(np.float64))
    gap = l_avg - l_marg - log_m

    if np.any(gap < -gap_tolerance):
        minimum = float(gap.min())
        raise ValueError(
            f"multi-positive gap is below tolerance: min={minimum:.17g}, tolerance={gap_tolerance:.17g}"
        )

    within_log_probability = log_probs - positive_log_probability[:, None]
    within_probability = np.exp(np.where(mask, within_log_probability, -np.inf))
    safe_within_log_probability = np.where(mask, within_log_probability, 0.0)
    entropy = -(within_probability * safe_within_log_probability).sum(axis=1)

    return {
        "L_avg": l_avg,
        "L_marg": l_marg,
        "log_m": log_m,
        "gap": gap,
        "total_positive_probability": np.exp(positive_log_probability),
        "within_positive_entropy": entropy,
        "effective_positive_count": np.exp(entropy),
        "max_within_positive_probability": within_probability.max(axis=1),
        "positive_count": counts,
    }


def _json_number(value: float | np.floating[Any]) -> float:
    return float(value)


def _summary(arrays: dict[str, np.ndarray], selector: np.ndarray, gap_tolerance: float) -> dict[str, Any]:
    selected_count = int(selector.sum())
    result: dict[str, Any] = {"query_count": selected_count}
    for key in _ARRAY_KEYS:
        values = arrays[key][selector]
        result[f"mean_{key}"] = None if not selected_count else _json_number(values.mean())
    gaps = arrays["gap"][selector]
    result["min_gap"] = None if not selected_count else _json_number(gaps.min())
    result["max_gap"] = None if not selected_count else _json_number(gaps.max())
    result["negative_gap_count"] = int(np.count_nonzero(gaps < 0.0))
    result["tiny_negative_gap_count"] = int(np.count_nonzero((gaps < 0.0) & (gaps >= -gap_tolerance)))
    return result


def diagnose_multi_positive_logits(
    logits: np.ndarray,
    positive_mask: np.ndarray,
    *,
    gap_tolerance: float = GAP_TOLERANCE,
) -> dict[str, Any]:
    """Measure averaged versus marginalized positive log-probability.

    ``logits`` and ``positive_mask`` must be nonempty square NumPy arrays with
    dtypes ``float32`` and ``bool`` respectively.  Both the row (S2M) and
    transposed (M2S) directions require at least one positive per query.  The
    input arrays are never modified.  ``summary`` contains only Python values;
    ``arrays`` contains float64 per-query metrics and int64 positive counts.
    """

    if not isinstance(gap_tolerance, (float, int)) or not np.isfinite(gap_tolerance) or gap_tolerance < 0:
        raise ValueError("gap_tolerance must be a finite nonnegative number")
    gap_tolerance = float(gap_tolerance)
    size = _validate_inputs(logits, positive_mask)

    directions = {
        "S2M": _direction_arrays(logits, positive_mask, gap_tolerance),
        "M2S": _direction_arrays(logits.T, positive_mask.T, gap_tolerance),
    }
    summary = {
        "schema_version": 1,
        "shape": [size, size],
        "gap_tolerance": gap_tolerance,
        "directions": {
            name: {
                "all": _summary(values, np.ones(size, dtype=np.bool_), gap_tolerance),
                "multi_positive": _summary(values, values["positive_count"] > 1, gap_tolerance),
            }
            for name, values in directions.items()
        },
    }
    return {"summary": summary, "arrays": directions}
