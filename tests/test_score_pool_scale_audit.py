"""CPU regression checks for source-state score-scale binding."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from SpecEmbedding.utils.score_pool_audit import _scale_matches_state, _state_logit_scale


def test_a22_epoch20_device_receipt_differs_from_cpu_exp_by_one_float32_ulp():
    state = {"logit_scale": torch.tensor(2.9520320892333984, dtype=torch.float32)}
    cpu_scale = _state_logit_scale(state)
    recorded_device_scale = 19.144819259643555

    assert cpu_scale == 19.144817352294922
    assert recorded_device_scale - cpu_scale == pytest.approx(1.9073486328125e-6)
    assert np.nextafter(np.float32(cpu_scale), np.float32(np.inf)).item() == recorded_device_scale
    assert _scale_matches_state(cpu_scale, recorded_device_scale)


def test_scale_binding_rejects_more_than_one_ulp_or_noncanonical_decimal():
    state = {"logit_scale": torch.tensor(2.9520320892333984, dtype=torch.float32)}
    cpu_scale = _state_logit_scale(state)
    recorded_device_scale = 19.144819259643555
    two_ulp_scale = np.nextafter(np.float32(recorded_device_scale), np.float32(np.inf)).item()

    assert not _scale_matches_state(cpu_scale, two_ulp_scale)
    assert not _scale_matches_state(cpu_scale, recorded_device_scale + 0.01)
    assert not _scale_matches_state(cpu_scale, recorded_device_scale + 1e-7)
    assert not _scale_matches_state(cpu_scale, "19.144819259643555")
    assert not _scale_matches_state(cpu_scale, float("nan"))


def test_scale_binding_uses_strict_bits_across_power_of_two_boundary_and_range():
    below_one = np.nextafter(np.float32(1.0), np.float32(-np.inf)).item()
    exactly_one = np.float32(1.0).item()
    two_steps_after = np.nextafter(np.float32(exactly_one), np.float32(np.inf)).item()
    assert _scale_matches_state(below_one, exactly_one)
    assert not _scale_matches_state(below_one, two_steps_after)

    assert _scale_matches_state(100.0, np.float32(100.0).item())
    for invalid in (0.0, -1.0, float("inf"), float("nan"), 100.0001):
        assert not _scale_matches_state(1.0, invalid)
        assert not _scale_matches_state(invalid, 1.0)
