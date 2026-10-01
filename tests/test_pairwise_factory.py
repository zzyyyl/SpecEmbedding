import copy

import pytest
import torch

from SpecEmbedding.models import SiameseModel
from SpecEmbedding.models_precursor_delta import build_spectrum_encoder, validate_spectrum_config
from SpecEmbedding.utils.formal_alignment import build_formal_alignment, formal_model_type


def parent_settings():
    return {
        'embedding_dim': 16,
        'n_head': 4,
        'n_layer': 2,
        'dim_feedward': 24,
        'dim_target': 8,
        'feedward_activation': 'gelu',
    }


def pair_settings():
    return {
        'fourier_dim': 8,
        'hidden_dim': 4,
        'min_wavelength': 0.1,
        'max_wavelength': 1000.0,
        'init_seed': 34042,
        'initialization': 'zero_head_projection',
        'max_tokens': 6,
        'max_batch_size': 3,
    }


def spectrum_settings(*, pairwise=True):
    config = parent_settings()
    if pairwise:
        config['pairwise_attention'] = pair_settings()
    return config


def formal_settings():
    return {
        'type': 'gine',
        'spec_encoder': spectrum_settings(),
        'mol_encoder': {
            'emb_dim': 8,
            'n_layers': 1,
            'dropout_rate': 0.0,
            'size_feature_dim': 4,
            'norm_type': 'layernorm',
            'norm_eps': 1e-5,
            'graph_policy': 'rdkit_sanitized',
        },
        'align': {'final_dim': 8, 'dropout_rate': 0.0, 'tau': 0.2},
    }


def test_pairwise_spectrum_factory_builds_tiny_explicit_encoder():
    config = spectrum_settings()
    validate_spectrum_config(config)
    encoder = build_spectrum_encoder(config).eval()

    assert encoder.construction_config() == {
        'parent_config': parent_settings(),
        'pair_config': pair_settings(),
    }
    mz = torch.tensor([
        [200.0, 70.0, 100.0, 0.0, 0.0, 0.0],
        [310.0, 155.0, 65.0, 0.0, 0.0, 0.0],
        [120.0, 90.0, 60.0, 30.0, 0.0, 0.0],
    ])
    mask = mz.eq(0)
    intensity = torch.where(mask, 0.0, 1.0)

    with torch.no_grad():
        output = encoder(mz, intensity, mask)
    assert output.shape == (3, 8)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize('field', ['qk_norm', 'precursor_delta', 'attention_pool', 'adduct_conditioning'])
def test_pairwise_spectrum_factory_rejects_other_spectrum_branches(field):
    config = spectrum_settings()
    config[field] = {}

    with pytest.raises(ValueError, match='Pairwise attention cannot be combined'):
        validate_spectrum_config(config)


def test_formal_pairwise_plain_gine_state_dict_round_trip_is_strict():
    config = formal_settings()
    assert formal_model_type(config) == 'gine'

    original = build_formal_alignment(config).eval()
    checkpoint_state = {key: value.detach().clone() for key, value in original.state_dict().items()}
    restored = build_formal_alignment(config).eval()
    result = restored.load_state_dict(checkpoint_state, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert restored.spec_encoder.pair_config == pair_settings()
    assert checkpoint_state.keys() == restored.state_dict().keys()
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in checkpoint_state.items())


@pytest.mark.parametrize('kind', ['fingerprint', 'gine_fingerprint', 'graphormer'])
def test_pairwise_formal_factory_rejects_non_gine_model_types(kind):
    config = formal_settings()
    config['type'] = kind

    with pytest.raises(ValueError, match='Pairwise attention formal alignment requires the plain GINE'):
        formal_model_type(config)


@pytest.mark.parametrize('field', ['spectrum_auxiliary', 'graph_global_context', 'spectrum_conditioning', 'inbatch_sigmoid'])
def test_pairwise_formal_factory_rejects_optional_alignment_branches(field):
    config = formal_settings()
    config[field] = {}

    with pytest.raises(ValueError, match='Pairwise attention formal alignment requires the plain GINE'):
        formal_model_type(config)


def test_legacy_plain_spectrum_factory_keeps_model_weights_and_outputs():
    config = spectrum_settings(pairwise=False)
    torch.manual_seed(42)
    expected = SiameseModel(**config).eval()
    torch.manual_seed(42)
    actual = build_spectrum_encoder(config).eval()

    assert type(actual) is SiameseModel
    assert actual.state_dict().keys() == expected.state_dict().keys()
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())

    mz = torch.tensor([[200.0, 70.0, 100.0, 0.0, 0.0, 0.0], [310.0, 155.0, 65.0, 0.0, 0.0, 0.0]])
    mask = mz.eq(0)
    intensity = torch.where(mask, 0.0, 1.0)
    with torch.no_grad():
        expected_output = expected(mz, intensity, mask)
        actual_output = actual(mz, intensity, mask)
    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)


def test_legacy_gine_metadata_without_type_remains_supported():
    config = formal_settings()
    config['spec_encoder'] = spectrum_settings(pairwise=False)
    del config['type']

    assert formal_model_type(config) == 'gine'
    original = build_formal_alignment(config)
    restored = build_formal_alignment(config)
    assert restored.load_state_dict(copy.deepcopy(original.state_dict()), strict=True).missing_keys == []
