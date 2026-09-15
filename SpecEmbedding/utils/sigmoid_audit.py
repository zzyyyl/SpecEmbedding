"""Independent CPU checks for the registered A29 first-train-batch receipt."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

A29_RECEIPT_STATE = "complete_first_train_batch_bias_calibration"
A29_LOSS = "positive_mean_sigmoid"
A29_REDUCTION = "positive_mean_negative_sum"
BIAS_ITERATIONS = 80
BIAS_BRACKET_MARGIN = 80.0
NUMERIC_SCORE_LIMIT = 1_000_000.0


def _as_finite_scores(scores: np.ndarray) -> np.ndarray:
    array = np.asarray(scores)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("scores must be a nonempty two-dimensional array")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("scores must have a floating dtype")
    if not np.isfinite(array).all():
        raise ValueError("scores must contain only finite values")
    if float(np.max(np.abs(array))) > NUMERIC_SCORE_LIMIT:
        raise ValueError("scores exceed the numeric safety limit")
    return array.astype(np.float64, copy=False)


def _validate(scores: np.ndarray, positive_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    score_array = _as_finite_scores(scores)
    mask = np.asarray(positive_mask)
    if mask.dtype != np.dtype(np.bool_):
        raise ValueError("positive_mask must have dtype bool")
    if mask.shape != score_array.shape:
        raise ValueError("positive_mask and scores must have equal shapes")
    if score_array.shape[0] != score_array.shape[1]:
        raise ValueError("A29 scores and positive_mask must be square")
    if not np.array_equal(mask, mask.T):
        raise ValueError("A29 positive_mask must be symmetric")
    row_counts = mask.sum(axis=1, dtype=np.int64)
    column_counts = mask.sum(axis=0, dtype=np.int64)
    if np.any(row_counts == 0) or np.any(column_counts == 0):
        raise ValueError("every row and column needs at least one positive")
    return score_array, mask


def _softplus(values: np.ndarray) -> np.ndarray:
    return np.logaddexp(np.float64(0.0), values)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float64)
    positive = values >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def _weights(positive_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = positive_mask.sum(axis=1, dtype=np.int64)
    positive_weights = positive_mask.astype(np.float64) / counts[:, None]
    negative_weights = (~positive_mask).astype(np.float64)
    return counts, positive_weights, negative_weights


def evaluate(scores: np.ndarray, positive_mask: np.ndarray, bias: float) -> dict[str, Any]:
    """Evaluate the A29 pairwise BCE and its unreduced/averaged derivatives."""

    score_array, mask = _validate(scores, positive_mask)
    if not np.isfinite(bias):
        raise ValueError("bias must be finite")
    counts, positive_weights, negative_weights = _weights(mask)
    logits = score_array + np.float64(bias)
    positive_loss = positive_weights * _softplus(-logits)
    negative_loss = negative_weights * _softplus(logits)
    probabilities = _sigmoid(logits)
    gradient_unreduced = positive_weights * (probabilities - 1.0)
    gradient_unreduced += negative_weights * probabilities
    batch_size = score_array.shape[0]
    gradient = gradient_unreduced / batch_size
    row_positive_loss = positive_loss.sum(axis=1)
    row_negative_loss = negative_loss.sum(axis=1)
    row_gradient_unreduced = gradient_unreduced.sum(axis=1)
    return {
        "bias": float(bias),
        "loss": float((row_positive_loss + row_negative_loss).mean()),
        "positive_loss": float(row_positive_loss.mean()),
        "negative_loss": float(row_negative_loss.mean()),
        "positive_weight_total": float(positive_weights.sum()),
        "negative_weight_total": float(negative_weights.sum()),
        "positive_count_per_row": counts.astype(np.int64),
        "positive_weight_per_row": positive_weights.sum(axis=1),
        "negative_weight_per_row": negative_weights.sum(axis=1),
        "row_positive_loss": row_positive_loss,
        "row_negative_loss": row_negative_loss,
        "row_gradient_sum": row_gradient_unreduced / batch_size,
        "row_gradient_sum_unreduced": row_gradient_unreduced,
        "gradient": gradient,
        "gradient_unreduced": gradient_unreduced,
        "positive_gradient": gradient[mask],
        "negative_gradient": gradient[~mask],
        "positive_gradient_unreduced": gradient_unreduced[mask],
        "negative_gradient_unreduced": gradient_unreduced[~mask],
    }


def _bias_derivative_unreduced(
    scores: np.ndarray,
    positive_weights: np.ndarray,
    negative_weights: np.ndarray,
    bias: float,
) -> float:
    probabilities = _sigmoid(scores + np.float64(bias))
    return float(
        (positive_weights * probabilities).sum()
        + (negative_weights * probabilities).sum()
        - positive_weights.sum()
    )


def calibrate_bias(
    scores: np.ndarray,
    positive_mask: np.ndarray,
    *,
    iterations: int = BIAS_ITERATIONS,
) -> tuple[float, float]:
    """Solve the detached float64 bias root using the producer's 80-step bracket."""

    if isinstance(iterations, bool) or type(iterations) is not int or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    score_array, mask = _validate(scores, positive_mask)
    _, positive_weights, negative_weights = _weights(mask)
    if not np.any(negative_weights):
        raise ValueError("Bias calibration requires at least one negative pair")
    span = float(np.max(np.abs(score_array))) + BIAS_BRACKET_MARGIN
    low, high = -span, span
    low_derivative = _bias_derivative_unreduced(
        score_array, positive_weights, negative_weights, low
    )
    high_derivative = _bias_derivative_unreduced(
        score_array, positive_weights, negative_weights, high
    )
    if low_derivative > 0.0 or high_derivative < 0.0:
        raise ValueError("failed to bracket the monotone bias derivative")
    for _ in range(iterations):
        middle = (low + high) / 2.0
        derivative = _bias_derivative_unreduced(
            score_array, positive_weights, negative_weights, middle
        )
        if derivative > 0.0:
            high = middle
        else:
            low = middle
    root = (low + high) / 2.0
    return root, _bias_derivative_unreduced(
        score_array, positive_weights, negative_weights, root
    )


def _finite_json_number(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite value cannot be written to JSON")
    return result


def _array_stats(values: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(values.size),
        "min": _finite_json_number(values.min()),
        "max": _finite_json_number(values.max()),
        "mean": _finite_json_number(values.mean()),
    }


def build_report(
    scores: np.ndarray,
    positive_mask: np.ndarray,
    *,
    recorded_bias: float | None = None,
    bias_tolerance: float = 1e-6,
) -> dict[str, Any]:
    score_array, mask = _validate(scores, positive_mask)
    root_bias, root_derivative_unreduced = calibrate_bias(score_array, mask)
    at_root = evaluate(score_array, mask, root_bias)
    at_zero = evaluate(score_array, mask, 0.0)
    _, positive_weights, _ = _weights(mask)
    positive_grad = at_root["positive_gradient_unreduced"]
    negative_grad = at_root["negative_gradient_unreduced"]
    report: dict[str, Any] = {
        "shape": [int(value) for value in score_array.shape],
        "input_dtype": str(np.asarray(scores).dtype),
        "calibration": {
            "iterations": BIAS_ITERATIONS,
            "bracket_margin": BIAS_BRACKET_MARGIN,
            "root_bias": _finite_json_number(root_bias),
            "root_derivative_unreduced": _finite_json_number(root_derivative_unreduced),
            "root_derivative": _finite_json_number(root_derivative_unreduced / score_array.shape[0]),
            "loss_at_zero_bias": _finite_json_number(at_zero["loss"]),
            "loss_at_root_bias": _finite_json_number(at_root["loss"]),
        },
        "weights": {
            "positive_total": _finite_json_number(positive_weights.sum()),
            "negative_total": _finite_json_number((~mask).sum()),
            "positive_row_sum_min": _finite_json_number(at_root["positive_weight_per_row"].min()),
            "positive_row_sum_max": _finite_json_number(at_root["positive_weight_per_row"].max()),
            "negative_row_sum_min": _finite_json_number(at_root["negative_weight_per_row"].min()),
            "negative_row_sum_max": _finite_json_number(at_root["negative_weight_per_row"].max()),
            "positive_count": _array_stats(at_root["positive_count_per_row"].astype(np.float64)),
        },
        "gradient_signs_at_root": {
            "semantics": "unreduced_pair_derivative",
            "positive_min": _finite_json_number(positive_grad.min()),
            "positive_max": _finite_json_number(positive_grad.max()),
            "negative_min": _finite_json_number(negative_grad.min()),
            "negative_max": _finite_json_number(negative_grad.max()),
            "positive_positive_count": int(np.count_nonzero(positive_grad > 1e-15)),
            "negative_negative_count": int(np.count_nonzero(negative_grad < -1e-15)),
        },
        "rows": {
            "positive_loss": [_finite_json_number(value) for value in at_root["row_positive_loss"]],
            "negative_loss": [_finite_json_number(value) for value in at_root["row_negative_loss"]],
            "gradient_sum": [_finite_json_number(value) for value in at_root["row_gradient_sum"]],
            "gradient_sum_unreduced": [
                _finite_json_number(value) for value in at_root["row_gradient_sum_unreduced"]
            ],
            "positive_count": [int(value) for value in at_root["positive_count_per_row"]],
        },
        "checks": {
            "positive_weight_one_per_row": bool(
                np.allclose(at_root["positive_weight_per_row"], 1.0, atol=1e-12, rtol=0.0)
            ),
            "positive_gradient_nonpositive": bool(np.all(positive_grad <= 1e-15)),
            "negative_gradient_nonnegative": bool(np.all(negative_grad >= -1e-15)),
            "root_derivative_small": bool(abs(root_derivative_unreduced / score_array.shape[0]) <= 1e-10),
            "mask_symmetric": True,
        },
    }
    if recorded_bias is not None:
        if not math.isfinite(float(recorded_bias)):
            raise ValueError("recorded_bias must be finite")
        recorded = evaluate(score_array, mask, float(recorded_bias))
        recorded_derivative_unreduced = _bias_derivative_unreduced(
            score_array, *_weights(mask)[1:], float(recorded_bias)
        )
        report["calibration"].update(
            recorded_bias=_finite_json_number(recorded_bias),
            recorded_minus_root=_finite_json_number(float(recorded_bias) - root_bias),
            recorded_derivative_unreduced=_finite_json_number(recorded_derivative_unreduced),
            recorded_derivative=_finite_json_number(recorded_derivative_unreduced / score_array.shape[0]),
            recorded_loss=_finite_json_number(recorded["loss"]),
        )
        report["checks"]["recorded_bias_matches_root"] = bool(
            abs(float(recorded_bias) - root_bias) <= bias_tolerance
        )
    transpose = evaluate(score_array.T, mask.T, root_bias)
    report["transpose"] = {
        "loss": _finite_json_number(transpose["loss"]),
        "loss_difference": _finite_json_number(transpose["loss"] - at_root["loss"]),
        "total_loss_symmetric": bool(
            np.isclose(transpose["loss"], at_root["loss"], atol=1e-12, rtol=1e-12)
        ),
    }
    return report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_receipt(
    receipt: dict[str, Any],
    *,
    npz_path: Path,
    raw_query_indices: np.ndarray,
    scores: np.ndarray,
    input_dtype: str,
    positive_mask: np.ndarray,
    expected_raw_query_indices: np.ndarray,
    expected_positive_mask: np.ndarray,
    expected_scale: float | None,
) -> dict[str, Any]:
    if receipt.get("state") != A29_RECEIPT_STATE:
        raise ValueError("receipt is not a complete A29 first-batch calibration")
    if receipt.get("loss") != A29_LOSS or receipt.get("reduction") != A29_REDUCTION:
        raise ValueError("receipt objective does not identify A29")
    if receipt.get("model_variant") != "plain_gine":
        raise ValueError("receipt model variant does not match A29")
    if receipt.get("bias_initialization") != "first_train_batch_root":
        raise ValueError("receipt bias initialization does not match A29")
    if receipt.get("score_semantics") != (
        "normalized_f_spec_matmul_normalized_f_mol_transpose_times_model_get_logit_scale"
    ):
        raise ValueError("receipt score semantics do not match the producer")
    if receipt.get("batch_size") != scores.shape[0] or scores.shape[0] != scores.shape[1]:
        raise ValueError("receipt batch size or score matrix shape is invalid")
    npz_record = receipt.get("npz")
    if not isinstance(npz_record, dict) or npz_record.get("sha256") != _sha256(npz_path):
        raise ValueError("receipt NPZ SHA-256 does not match the frozen NPZ")
    if (not isinstance(npz_record.get("path"), str)
            or Path(npz_record["path"]).resolve() != npz_path.resolve()):
        raise ValueError("receipt NPZ path does not match the input")
    receipt_indices = receipt.get("raw_query_indices")
    if (not isinstance(receipt_indices, list)
            or any(type(value) is not int for value in receipt_indices)
            or not np.array_equal(
        np.asarray(receipt_indices, dtype=np.int64), raw_query_indices
    )):
        raise ValueError("receipt raw-query order differs from the NPZ")
    if not np.array_equal(expected_raw_query_indices, raw_query_indices):
        raise ValueError("first-batch raw-query order is not bound to the audited epoch order")
    if not np.array_equal(expected_positive_mask, positive_mask):
        raise ValueError("first-batch positive mask differs from the audited identity mask")
    if receipt.get("weight_definition") != "positive=M/m_i, negative=1, aggregate=pair_sum/B":
        raise ValueError("receipt weight definition does not match A29")
    if receipt.get("positive_pairs") != int(positive_mask.sum()):
        raise ValueError("receipt positive-pair count differs from the NPZ")
    if receipt.get("negative_pairs") != int((~positive_mask).sum()):
        raise ValueError("receipt negative-pair count differs from the NPZ")
    counts = positive_mask.sum(axis=1, dtype=np.int64)
    if (receipt.get("positive_count_min") != int(counts.min())
            or receipt.get("positive_count_max") != int(counts.max())):
        raise ValueError("receipt positive-count range differs from the NPZ")
    if not math.isclose(float(receipt.get("positive_count_mean", float("nan"))),
                        float(counts.mean()), abs_tol=1e-12, rel_tol=0.0):
        raise ValueError("receipt positive-count mean differs from the NPZ")
    scale = receipt.get("scale")
    if not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) <= 0:
        raise ValueError("receipt scale must be a finite positive value")
    if expected_scale is not None and not math.isclose(
        float(scale), float(expected_scale), rel_tol=1e-6, abs_tol=1e-6
    ):
        raise ValueError("receipt scale differs from the expected model scale")
    if receipt.get("calibration_steps") != BIAS_ITERATIONS:
        raise ValueError("receipt must bind the fixed 80 calibration steps")
    if not math.isclose(float(receipt.get("bracket_margin", float("nan"))),
                        BIAS_BRACKET_MARGIN, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("receipt must bind the fixed calibration bracket margin")
    scale_provenance = receipt.get("scale_provenance")
    if (not isinstance(scale_provenance, dict)
            or scale_provenance.get("parameter") != "logit_scale"
            or scale_provenance.get("parameter_dtype") not in ("float32", "torch.float32")
            or scale_provenance.get("operation") != "torch.exp"
            or scale_provenance.get("clamp_max") != 100):
        raise ValueError("receipt must bind float32 torch.exp scale provenance")
    if receipt.get("logits_dtype") != input_dtype:
        raise ValueError("receipt logits dtype differs from the frozen NPZ")
    return {
        "state": receipt["state"],
        "scale": float(scale),
        "raw_query_indices": raw_query_indices.tolist(),
        "score_key": "logits",
        "mask_key": "positive_mask",
    }


def audit_first_batch(
    npz_path: str | Path,
    receipt_path: str | Path,
    *,
    expected_raw_query_indices: np.ndarray | None = None,
    expected_positive_mask: np.ndarray | None = None,
    expected_scale: float | None = None,
    bias_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Audit producer output against independently reconstructed first-batch inputs."""

    if expected_raw_query_indices is None or expected_positive_mask is None:
        raise ValueError("independent epoch query order and identity mask are required")
    expected_raw_query_indices = np.asarray(expected_raw_query_indices)
    if (expected_raw_query_indices.dtype != np.dtype(np.int64)
            or expected_raw_query_indices.ndim != 1):
        raise ValueError("expected raw query order must be one-dimensional int64")
    expected_positive_mask = np.asarray(expected_positive_mask)
    npz_path = Path(npz_path).resolve()
    receipt_path = Path(receipt_path).resolve()
    with receipt_path.open(encoding="utf-8") as handle:
        receipt = json.load(handle)
    if not isinstance(receipt, dict):
        raise ValueError("A29 receipt must be a JSON object")
    with np.load(npz_path, allow_pickle=False) as arrays:
        if {"logits", "positive_mask", "raw_query_indices"} - set(arrays.files):
            raise ValueError("A29 NPZ must contain logits, positive_mask and raw_query_indices")
        raw_scores = arrays["logits"]
        raw_mask = arrays["positive_mask"]
        raw_query_indices = np.asarray(arrays["raw_query_indices"])
        if raw_query_indices.dtype != np.dtype(np.int64) or raw_query_indices.ndim != 1:
            raise ValueError("raw_query_indices must be a one-dimensional int64 array")
        score_array, mask = _validate(raw_scores, raw_mask)
        if (raw_query_indices.size != score_array.shape[0]
                or np.unique(raw_query_indices).size != raw_query_indices.size):
            raise ValueError("raw_query_indices must cover each first-batch query exactly once")
        binding = _validate_receipt(
            receipt,
            npz_path=npz_path,
            raw_query_indices=raw_query_indices,
            scores=score_array,
            input_dtype=str(np.asarray(raw_scores).dtype),
            positive_mask=mask,
            expected_raw_query_indices=expected_raw_query_indices,
            expected_positive_mask=expected_positive_mask,
            expected_scale=expected_scale,
        )
    root_bias = receipt.get("bias_root_float64")
    root_residual = receipt.get("root_residual_float64")
    applied_bias = receipt.get("bias_applied_float32")
    applied_residual = receipt.get("applied_residual_float64")
    for name, value in (("bias_root_float64", root_bias), ("root_residual_float64", root_residual),
                        ("bias_applied_float32", applied_bias), ("applied_residual_float64", applied_residual)):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"receipt is missing a finite {name}")
    report = build_report(score_array, mask, recorded_bias=float(root_bias), bias_tolerance=bias_tolerance)
    _, positive_weights, negative_weights = _weights(mask)
    independent_applied_residual = _bias_derivative_unreduced(
        score_array, positive_weights, negative_weights, float(applied_bias)
    )
    report["calibration"].update(
        root_residual_reported=float(root_residual),
        applied_bias_float32=float(applied_bias),
        applied_minus_root=float(applied_bias) - report["calibration"]["root_bias"],
        applied_residual_unreduced=_finite_json_number(independent_applied_residual),
        applied_residual_reported=float(applied_residual),
    )
    report["checks"]["root_residual_matches"] = bool(
        math.isclose(report["calibration"]["root_derivative_unreduced"], float(root_residual),
                     rel_tol=0.0, abs_tol=1e-10)
    )
    report["checks"]["applied_bias_is_float32_root"] = bool(
        float(np.float32(report["calibration"]["root_bias"])) == float(np.float32(applied_bias))
    )
    report["checks"]["applied_residual_matches"] = bool(
        math.isclose(independent_applied_residual, float(applied_residual),
                     rel_tol=0.0, abs_tol=1e-10)
    )
    report["input"] = {
        "npz": str(npz_path),
        "receipt": str(receipt_path),
        "npz_sha256": _sha256(npz_path),
        "receipt_sha256": _sha256(receipt_path),
        "binding": binding,
    }
    report["formal_ready"] = bool(
        report["checks"]["positive_weight_one_per_row"]
        and report["checks"]["positive_gradient_nonpositive"]
        and report["checks"]["negative_gradient_nonnegative"]
        and report["checks"]["root_derivative_small"]
        and report["checks"]["mask_symmetric"]
        and report["transpose"]["total_loss_symmetric"]
        and report["checks"].get("recorded_bias_matches_root", False)
        and report["checks"]["root_residual_matches"]
        and report["checks"]["applied_bias_is_float32_root"]
        and report["checks"]["applied_residual_matches"]
    )
    return report
