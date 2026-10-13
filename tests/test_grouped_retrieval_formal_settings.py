import hashlib

import pytest
import yaml

from SpecEmbedding.utils.grouped_retrieval_formal import load_retrieval_settings


def write_params(path, settings):
    path.write_text(yaml.safe_dump({'retrieval_validation': settings}), encoding='utf-8')
    return path


def test_pinned_retrieval_settings_accept_explicit_zero_workers(tmp_path):
    settings = {
        'mol_batch_size': 2,
        'spec_batch_size': 3,
        'num_workers': 0,
        'top_k': [1, 5, 10, 20],
    }
    params_path = write_params(tmp_path / 'params.yaml', settings)

    loaded, receipt = load_retrieval_settings(params_path)

    assert loaded == settings
    assert loaded is not settings
    assert receipt['retrieval_validation'] == settings
    assert receipt['sha256'] == hashlib.sha256(params_path.read_bytes()).hexdigest()


@pytest.mark.parametrize('field,value', [
    ('mol_batch_size', 0),
    ('mol_batch_size', True),
    ('spec_batch_size', -1),
    ('spec_batch_size', 1.5),
])
def test_pinned_retrieval_settings_keep_batch_sizes_positive_integers(tmp_path, field, value):
    settings = {
        'mol_batch_size': 2,
        'spec_batch_size': 3,
        'num_workers': 0,
        'top_k': [1, 5, 10, 20],
    }
    settings[field] = value
    params_path = write_params(tmp_path / 'params.yaml', settings)

    with pytest.raises(ValueError, match='batch sizes must be positive integers'):
        load_retrieval_settings(params_path)


@pytest.mark.parametrize('workers', [-1, True, 1.5, '0'])
def test_pinned_retrieval_settings_reject_invalid_worker_counts(tmp_path, workers):
    settings = {
        'mol_batch_size': 2,
        'spec_batch_size': 3,
        'num_workers': workers,
        'top_k': [1, 5, 10, 20],
    }
    params_path = write_params(tmp_path / 'params.yaml', settings)

    with pytest.raises(ValueError, match='num_workers must be a non-negative integer'):
        load_retrieval_settings(params_path)
