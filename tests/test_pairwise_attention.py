"""Tiny synthetic checks for the isolated A34 pairwise spectrum component."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from SpecEmbedding.models import SiameseModel
from SpecEmbedding.models_pairwise import (
    build_pairwise_spectrum_encoder,
    validate_pair_config,
)


def parent_config() -> dict:
    return {
        "embedding_dim": 8,
        "n_head": 2,
        "n_layer": 2,
        "dim_feedward": 16,
        "dim_target": 8,
        "feedward_activation": "selu",
    }


def pair_config() -> dict:
    return {
        "fourier_dim": 8,
        "hidden_dim": 4,
        "min_wavelength": 0.001,
        "max_wavelength": 10000.0,
        "init_seed": 34042,
        "initialization": "zero_head_projection",
        "max_tokens": 6,
        "max_batch_size": 3,
    }


def spectra() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mz = torch.tensor(
        [[200.0, 70.0, 210.0, 200.0, 0.0, 0.0], [300.0, 350.0, 150.0, 0.0, 0.0, 0.0]]
    )
    intensity = torch.tensor(
        [[2.0, 1.0, 0.3, 0.5, 0.0, 0.0], [2.0, 0.5, 1.0, 0.0, 0.0, 0.0]]
    )
    mask = torch.tensor(
        [[False, False, False, False, True, True], [False, False, False, True, True, True]]
    )
    return mz, intensity, mask


def official_fourier_features(delta: torch.Tensor, config: dict) -> torch.Tensor:
    """Literal tiny reference for the official model_parts.py FourierFeatures source."""

    dimension = config["fourier_dim"]
    x = torch.arange(dimension // 2).type(torch.float32).to(delta.device)
    x /= dimension // 2 - 1
    min_wavelength = float(config["min_wavelength"])
    max_wavelength = float(config["max_wavelength"])
    denominator = (min_wavelength / (2 * math.pi)) * (max_wavelength / min_wavelength) ** x
    embedding = delta[..., None] / denominator
    return torch.cat([embedding.sin(), embedding.cos()], dim=-1)


def test_pair_configuration_is_complete_and_strict():
    validate_pair_config(pair_config())
    for field in ("fourier_dim", "hidden_dim", "min_wavelength", "max_wavelength", "init_seed", "initialization", "max_tokens", "max_batch_size"):
        damaged = pair_config()
        del damaged[field]
        with pytest.raises(ValueError):
            validate_pair_config(damaged)
    damaged = pair_config()
    damaged["unknown"] = 1
    with pytest.raises(ValueError):
        validate_pair_config(damaged)
    for value in (True, 0, -1):
        damaged = pair_config()
        damaged["max_tokens"] = value
        with pytest.raises(ValueError):
            validate_pair_config(damaged)
    damaged = pair_config()
    damaged["initialization"] = "normal"
    with pytest.raises(ValueError):
        validate_pair_config(damaged)
    damaged = pair_config()
    damaged["fourier_dim"] = 2
    with pytest.raises(ValueError, match="at least 4"):
        validate_pair_config(damaged)


@pytest.mark.parametrize("field", ["qk_norm", "precursor_delta", "attention_pool", "adduct_conditioning"])
def test_unsupported_parent_overrides_are_rejected(field):
    config = parent_config()
    config[field] = {}
    with pytest.raises(ValueError):
        build_pairwise_spectrum_encoder(config, pair_config())


def test_fresh_parent_reuses_stock_weights_without_external_rng_changes():
    torch.manual_seed(73)
    original = SiameseModel(**parent_config()).eval()
    reference_rng = torch.get_rng_state()
    torch.manual_seed(73)
    candidate = build_pairwise_spectrum_encoder(parent_config(), pair_config()).eval()
    assert torch.equal(torch.get_rng_state(), reference_rng)
    for key, value in original.state_dict().items():
        assert torch.equal(value, candidate.state_dict()[f"base.{key}"])
    assert all(torch.count_nonzero(value) == 0 for key, value in candidate.state_dict().items() if "head_projections" in key)

    mz, intensity, mask = spectra()
    torch.testing.assert_close(candidate(mz, intensity, mask), original(mz, intensity, mask), rtol=1e-5, atol=1e-6)
    candidate.set_pairwise_enabled(False)
    torch.testing.assert_close(candidate(mz, intensity, mask), original(mz, intensity, mask), rtol=0, atol=0)


def test_signed_fourier_features_use_all_tokens_and_mask_padding():
    model = build_pairwise_spectrum_encoder(parent_config(), pair_config()).eval()
    mz, _, mask = spectra()
    features = model.pair_fourier_features(mz, mask)
    safe_mz = mz.masked_fill(mask, 0)
    delta = safe_mz.unsqueeze(2) - safe_mz.unsqueeze(1)
    expected = official_fourier_features(delta, pair_config())
    pair_padding = mask.unsqueeze(2) | mask.unsqueeze(1)
    expected = expected.masked_fill(pair_padding.unsqueeze(-1), 0)
    # This is an exact CPU comparison against the archived official source
    # formula, including its operation order and sin-then-cos concatenation.
    assert torch.equal(features, expected)
    assert torch.count_nonzero(features[0, 4:]) == 0
    assert torch.count_nonzero(features[0, :, 4:]) == 0
    # Token zero is a real mother-ion token; a padded zero-m/z slot is masked
    # out rather than being treated as another peak.
    assert torch.count_nonzero(features[0, 0, 0]) > 0
    assert torch.count_nonzero(features[0, 0, 4]) == 0


def test_public_pair_features_validate_limits_device_and_unmasked_values():
    model = build_pairwise_spectrum_encoder(parent_config(), pair_config()).eval()

    oversized_batch = torch.zeros(4, 6)
    with pytest.raises(ValueError, match="max_batch_size"):
        model.pair_fourier_features(oversized_batch, torch.zeros_like(oversized_batch, dtype=torch.bool))

    oversized_tokens = torch.zeros(3, 7)
    with pytest.raises(ValueError, match="max_tokens"):
        model.pair_fourier_features(oversized_tokens, torch.zeros_like(oversized_tokens, dtype=torch.bool))

    mz, _, mask = spectra()
    other_device_mask = torch.empty(mask.shape, dtype=torch.bool, device="meta")
    with pytest.raises(ValueError, match="share a device"):
        model.pair_fourier_features(mz, other_device_mask)

    invalid_mz = mz.clone()
    invalid_mz[0, 1] = float("nan")
    with pytest.raises(ValueError, match="finite at unmasked"):
        model.pair_fourier_features(invalid_mz, mask)

    reference = model.pair_fourier_features(mz, mask)
    padded_nan_mz = mz.masked_fill(mask, float("nan"))
    torch.testing.assert_close(model.pair_fourier_features(padded_nan_mz, mask), reference, rtol=0, atol=0)


def test_permutation_equivariance_and_padded_nan_safety():
    model = build_pairwise_spectrum_encoder(parent_config(), pair_config()).eval()
    with torch.no_grad():
        for projection in model.head_projections:
            projection.weight.fill_(0.04)
            projection.bias.fill_(0.01)
    mz, intensity, mask = spectra()
    reference = model(mz, intensity, mask)
    order = torch.tensor([2, 0, 3, 1, 5, 4])
    torch.testing.assert_close(reference, model(mz[:, order], intensity[:, order], mask[:, order]), rtol=1e-6, atol=1e-6)
    poisoned_mz = mz.masked_fill(mask, float("nan"))
    poisoned_intensity = intensity.masked_fill(mask, float("inf"))
    torch.testing.assert_close(reference, model(poisoned_mz, poisoned_intensity, mask), rtol=0, atol=0)


def test_shape_guard_runs_before_embedding_or_pair_allocation(monkeypatch):
    model = build_pairwise_spectrum_encoder(parent_config(), pair_config()).eval()
    called = False

    def fail(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("embedding must not run for an over-budget shape")

    monkeypatch.setattr(model.base.embedding, "forward", fail)
    mz = torch.zeros(4, 6)
    intensity = torch.zeros_like(mz)
    mask = torch.zeros_like(mz, dtype=torch.bool)
    with pytest.raises(ValueError, match="max_batch_size"):
        model(mz, intensity, mask)
    assert not called

    mz = torch.zeros(3, 7)
    intensity = torch.zeros_like(mz)
    mask = torch.zeros_like(mz, dtype=torch.bool)
    with pytest.raises(ValueError, match="max_tokens"):
        model(mz, intensity, mask)
    assert not called


def test_zero_head_bias_has_baseline_gradients_and_nonzero_head_gradient():
    torch.manual_seed(31)
    original = SiameseModel(**parent_config()).eval()
    torch.manual_seed(31)
    candidate = build_pairwise_spectrum_encoder(parent_config(), pair_config()).eval()
    mz, intensity, mask = spectra()
    baseline_loss = original(mz, intensity, mask).square().sum()
    pair_loss = candidate(mz, intensity, mask).square().sum()
    baseline_loss.backward()
    pair_loss.backward()
    for key, value in original.named_parameters():
        pair_value = candidate.get_parameter(f"base.{key}")
        torch.testing.assert_close(pair_value.grad, value.grad, rtol=1e-5, atol=1e-6)
    for projection in candidate.head_projections:
        assert projection.weight.grad is not None and torch.isfinite(projection.weight.grad).all()
        assert projection.weight.grad.abs().sum() > 0

    # A real first optimizer step moves the zero heads; the shared MLP then
    # receives gradients on the next pass without manually changing weights.
    old_heads = [projection.weight.detach().clone() for projection in candidate.head_projections]
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=1e-3)
    optimizer.step()
    assert all(
        not torch.equal(projection.weight.detach(), previous)
        for projection, previous in zip(candidate.head_projections, old_heads, strict=True)
    )
    optimizer.zero_grad(set_to_none=True)
    candidate(mz, intensity, mask).square().sum().backward()
    mlp_gradients = [parameter.grad for parameter in candidate.pair_mlp.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in mlp_gradients)
    assert all(gradient.abs().sum() > 0 for gradient in mlp_gradients)


def test_strict_state_and_configuration_reload(tmp_path):
    torch.manual_seed(19)
    model = build_pairwise_spectrum_encoder(parent_config(), pair_config()).eval()
    with torch.no_grad():
        model.head_projections[0].weight.fill_(0.07)
    mz, intensity, mask = spectra()
    expected = model(mz, intensity, mask)
    payload = {"construction_config": model.construction_config(), "state_dict": model.state_dict()}
    path = tmp_path / "pairwise.pt"
    torch.save(payload, path)
    restored_config = payload["construction_config"]
    restored = build_pairwise_spectrum_encoder(
        restored_config["parent_config"], restored_config["pair_config"]
    ).eval()
    restored.load_state_dict(torch.load(path, weights_only=True)["state_dict"], strict=True)
    torch.testing.assert_close(restored(mz, intensity, mask), expected, rtol=0, atol=0)

    damaged = copy.deepcopy(payload["state_dict"])
    del damaged["pair_denominators"]
    with pytest.raises(RuntimeError, match="Missing key"):
        restored.load_state_dict(damaged, strict=True)
