"""Synthetic CPU tests for the multi-positive logit diagnostic."""

from __future__ import annotations

import json

import numpy as np
import pytest

from SpecEmbedding.utils.multi_positive_diagnostic import diagnose_multi_positive_logits


def test_single_positive_has_equal_losses_and_zero_gap():
    logits = np.asarray([[2.0, -1.0, 0.5], [0.2, 1.5, -2.0], [3.0, 0.1, -0.5]], dtype=np.float32)
    mask = np.eye(3, dtype=np.bool_)
    result = diagnose_multi_positive_logits(logits, mask)

    for direction in ("S2M", "M2S"):
        arrays = result["arrays"][direction]
        np.testing.assert_allclose(arrays["L_avg"], arrays["L_marg"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(arrays["gap"], 0.0, rtol=0, atol=1e-12)
        assert arrays["positive_count"].tolist() == [1, 1, 1]
        assert result["summary"]["directions"][direction]["multi_positive"]["query_count"] == 0


def test_equal_multiple_positives_have_zero_gap_and_effective_count_m():
    logits = np.zeros((4, 4), dtype=np.float32)
    mask = np.asarray(
        [[True, True, False, False], [True, True, False, False],
         [False, False, True, True], [False, False, True, True]],
        dtype=np.bool_,
    )
    result = diagnose_multi_positive_logits(logits, mask)

    for arrays in result["arrays"].values():
        np.testing.assert_allclose(arrays["gap"], 0.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(arrays["effective_positive_count"], 2.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(arrays["max_within_positive_probability"], 0.5, rtol=0, atol=1e-12)
        assert arrays["positive_count"].tolist() == [2, 2, 2, 2]


def test_imbalanced_positives_have_positive_gap_and_lower_effective_count():
    logits = np.asarray([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    mask = np.ones((3, 3), dtype=np.bool_)
    result = diagnose_multi_positive_logits(logits, mask)
    arrays = result["arrays"]["S2M"]

    assert arrays["gap"][0] > 0.0
    assert arrays["effective_positive_count"][0] < 3.0
    assert arrays["max_within_positive_probability"][0] > 1.0 / 3.0
    assert result["summary"]["directions"]["S2M"]["multi_positive"]["query_count"] == 3


def test_transpose_direction_uses_transposed_mask_and_logits():
    logits = np.asarray([[3.0, 1.0], [2.0, 4.0]], dtype=np.float32)
    mask = np.asarray([[True, False], [True, True]], dtype=np.bool_)
    result = diagnose_multi_positive_logits(logits, mask)

    assert result["arrays"]["S2M"]["positive_count"].tolist() == [1, 2]
    assert result["arrays"]["M2S"]["positive_count"].tolist() == [2, 1]
    expected_lse = np.logaddexp(3.0, 2.0)
    expected_l_avg = expected_lse - (3.0 + 2.0) / 2.0
    assert result["arrays"]["M2S"]["L_avg"][0] == pytest.approx(expected_l_avg, abs=1e-12)


def test_large_logits_are_stable_and_summary_is_json_ready():
    logits = np.asarray([[1e4, 9999.0, -1e4], [-1e4, 1e4, 9999.0], [9999.0, -1e4, 1e4]], dtype=np.float32)
    mask = np.eye(3, dtype=np.bool_)
    result = diagnose_multi_positive_logits(logits, mask)

    for arrays in result["arrays"].values():
        assert all(np.isfinite(values).all() for values in arrays.values())
    json.dumps(result["summary"])


def test_inputs_are_not_modified():
    logits = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    mask = np.asarray([[True, False], [False, True]], dtype=np.bool_)
    logits_before, mask_before = logits.copy(), mask.copy()
    diagnose_multi_positive_logits(logits, mask)
    np.testing.assert_array_equal(logits, logits_before)
    np.testing.assert_array_equal(mask, mask_before)


@pytest.mark.parametrize(
    "logits, mask, message",
    [
        (np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.bool_), "square"),
        (np.zeros((2, 3), dtype=np.float32), np.zeros((2, 3), dtype=np.bool_), "square"),
        (np.zeros((2, 2), dtype=np.float64), np.eye(2, dtype=np.bool_), "float32"),
        (np.zeros((2, 2), dtype=np.float32), np.eye(2, dtype=np.uint8), "bool"),
        (np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=np.bool_), "positive"),
        (np.asarray([[np.inf, 0.0], [0.0, 1.0]], dtype=np.float32), np.eye(2, dtype=np.bool_), "finite"),
    ],
)
def test_invalid_inputs_are_rejected(logits, mask, message):
    with pytest.raises(ValueError, match=message):
        diagnose_multi_positive_logits(logits, mask)
