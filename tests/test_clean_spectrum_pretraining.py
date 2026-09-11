import copy
import json
import sys

import numpy as np
import pytest
import torch

from SpecEmbedding.config import config
from SpecEmbedding.data.datasets_pretrain_full import FullSpectrumPairDataset
from SpecEmbedding.models import SiameseModel
from SpecEmbedding.trainer import trainer_spectrum_full as trainer
from SpecEmbedding.utils import spectrum_pretraining as pretrain
from SpecEmbedding.utils.fulltrain import sha256_file
from tests.test_full_spectrum_pretraining import inputs as pair_inputs


def model_settings():
    return {'embedding_dim': 8, 'n_head': 2, 'n_layer': 1, 'dim_feedward': 8,
            'dim_target': 8, 'feedward_activation': 'selu'}


def training_settings():
    settings = copy.deepcopy(config.clean_spectrum_pretraining.to_dict())
    settings.update(batch_size=2, num_workers=0, epochs=2, lr=1e-3, warmup_fraction=.5)
    return settings


def synthetic_inputs(dataset):
    return {'dataset_version': '1.5', 'dataset_manifest_sha256': 'a' * 64,
            'input_outputs': {'synthetic': 'CPU only'}, 'split_counts': {'train': len(dataset), 'val': 3, 'test': 2},
            'exclude_val_query_indices': [], 'tokenizer_config': {'max_len': 4, 'show_progress_bar': False},
            'augmentation': dict(dataset.augment_config), 'seed': 42, 'pairing': pretrain.PAIRING,
            'tokenized_splits': ['train'], 'heldout_identity_overlap': 0, 'train_queries': len(dataset)}


@pytest.fixture
def trained(tmp_path):
    dataset = FullSpectrumPairDataset(**pair_inputs())
    settings, inputs, output = training_settings(), synthetic_inputs(dataset), tmp_path / 'pretrain'
    trainer.train_spectrum_pretraining(dataset, settings=settings, spectrum_config=model_settings(),
        inputs=inputs, output=output, device='cpu')
    return dataset, settings, inputs, output


def audit_bundle(values):
    dataset, settings, inputs, output = values
    return pretrain.audit_spectrum_pretraining(output, dataset, inputs, settings=settings,
                                               spectrum_config=model_settings(), require_formal=False)


def protocol(values):
    _, settings, inputs, _ = values
    return {'spectrum_config': model_settings(), 'tokenizer_config': inputs['tokenizer_config'],
            'dataset_manifest_sha256': inputs['dataset_manifest_sha256'], 'dataset_outputs': inputs['input_outputs'],
            'expected_counts': {'train': inputs['train_queries'], 'val': 3}, 'exclusions': [],
            'expected_settings': settings, 'require_formal': False}


def test_actual_training_fixed_last_epoch_audit_and_rng_preserving_strict_initialization(trained):
    dataset, settings, _, output = trained
    audit = audit_bundle(trained)
    assert audit['selected_epoch'] == 2 and not audit['formal_training']
    for epoch in (1, 2):
        row = json.loads((output / 'resources' / f'epoch{epoch:03d}.json').read_text())
        assert row['train_queries'] == row['unique_queries'] == len(dataset)
        assert row['batch_sizes'] == [2, 2, 1] and row['views'] == 10
        assert row['cuda_peak_allocated_bytes'] is None
    model = SiameseModel(**model_settings())
    rng = torch.get_rng_state().clone()
    receipt = pretrain.initialize_spectrum(model, output, **protocol(trained))
    assert torch.equal(rng, torch.get_rng_state())
    saved = torch.load(output / 'model.pth', weights_only=True)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in saved.items())
    assert receipt['selected_epoch'] == settings['epochs']
    assert receipt['spectrum_config']['dropout'] == .1 and receipt['spectrum_config']['norm_first'] is True
    with pytest.raises(ValueError, match='Synthetic'):
        pretrain.read_pretraining_bundle(output, **{**protocol(trained), 'require_formal': True})
    with pytest.raises(ValueError, match='new output'):
        trainer.train_spectrum_pretraining(dataset, settings=settings, spectrum_config=model_settings(),
            inputs=trained[2], output=output, device='cpu')


@pytest.mark.parametrize('damage', ['duplicate', 'partner', 'learning_rate', 'count', 'nonfinite', 'missing_weight', 'source', 'gpu_uuid'])
def test_complete_audit_rejects_inconsistent_or_incomplete_training(trained, damage):
    _, _, _, output = trained
    complete_path, row_path = output / 'training_complete.json', output / 'resources/epoch001.json'
    complete, row = json.loads(complete_path.read_text()), json.loads(row_path.read_text())
    if damage in ('duplicate', 'partner'):
        path = output / 'pairing' / row['pairing_file']
        pairs = np.load(path, allow_pickle=False)
        if damage == 'duplicate':
            pairs[1, 0] = pairs[0, 0]
        else:
            pairs[0, 1] = (pairs[0, 1] + 1) % len(pairs)
        np.save(path, pairs, allow_pickle=False)
        row['pairing_sha256'] = sha256_file(path)
    elif damage == 'learning_rate':
        row['learning_rates'][0] = .01
    elif damage == 'count':
        row['train_queries'] -= 1
    elif damage == 'gpu_uuid':
        row['cuda_visible_devices'] = 'different-device'
    elif damage in ('nonfinite', 'missing_weight'):
        path = output / 'model.pth'
        state = torch.load(path, weights_only=True)
        key = next(iter(state))
        if damage == 'nonfinite':
            state[key].fill_(float('nan'))
        else:
            del state[key]
        torch.save(state, path)
        complete['checkpoint_sha256'] = sha256_file(path)
    else:
        complete['source_sha256'][next(iter(complete['source_sha256']))] = '0' * 64
    complete_path.write_text(json.dumps(complete))
    row_path.write_text(json.dumps(row))
    with pytest.raises((ValueError, RuntimeError)):
        audit_bundle(trained)
    assert not (output / 'audit.json').exists()


@pytest.mark.parametrize('damage', ['head_count', 'dropout', 'tokenizer', 'dataset', 'budget', 'augmentation'])
def test_initializer_binds_settings_that_cannot_be_inferred_from_tensor_shapes(trained, damage):
    audit_bundle(trained)
    expected = copy.deepcopy(protocol(trained))
    if damage == 'head_count':
        expected['spectrum_config']['n_head'] = 4
    elif damage == 'dropout':
        expected['spectrum_config']['dropout'] = .2
    elif damage == 'tokenizer':
        expected['tokenizer_config']['max_len'] = 5
    elif damage == 'dataset':
        expected['dataset_manifest_sha256'] = 'b' * 64
    elif damage == 'budget':
        expected['expected_settings']['epochs'] = 3
    else:
        expected['expected_augmentation'] = {**trained[2]['augmentation'], 'prob': 0}
    with pytest.raises(ValueError):
        pretrain.read_pretraining_bundle(trained[3], **expected)


def test_unverified_training_or_changed_audited_artifact_is_not_an_initializer(trained):
    output = trained[3]
    with pytest.raises(FileNotFoundError):
        pretrain.read_pretraining_bundle(output, **protocol(trained))
    audit_bundle(trained)
    with (output / 'train.log').open('a') as handle:
        handle.write('unexpected change\n')
    with pytest.raises(ValueError, match='artifact changed'):
        pretrain.read_pretraining_bundle(output, **protocol(trained))


@pytest.mark.parametrize('kind', ['duplicate', 'missing', 'nonfinite_loss'])
def test_actual_training_fails_closed_and_preserves_failure_artifacts(tmp_path, monkeypatch, kind):
    dataset = FullSpectrumPairDataset(**pair_inputs())
    settings, inputs = training_settings(), synthetic_inputs(dataset)
    if kind == 'nonfinite_loss':
        monkeypatch.setattr(trainer, 'SupConLoss', lambda *a, **k: lambda features, labels: features.sum() * float('nan'))
    else:
        original = trainer.DataLoader
        def malformed(data, **kwargs):
            kwargs.pop('shuffle')
            kwargs['sampler'] = [0, 0, 2, 3, 4] if kind == 'duplicate' else [0, 1, 2, 3]
            return original(data, **kwargs)
        monkeypatch.setattr(trainer, 'DataLoader', malformed)
    output = tmp_path / 'failed'
    with pytest.raises(ValueError, match='(repeated|Incomplete|Non-finite)'):
        trainer.train_spectrum_pretraining(dataset, settings=settings, spectrum_config=model_settings(),
            inputs=inputs, output=output, device='cpu')
    assert (output / 'failure.json').exists()
    assert not (output / 'training_complete.json').exists() and not (output / 'audit.json').exists()


def test_formal_cli_never_falls_back_to_cpu_or_starts_without_strict_runner(tmp_path, monkeypatch):
    import train_spectrum_full as entry
    monkeypatch.setenv('SPECEMBEDDING_STORAGE_ROOT', str(tmp_path))
    monkeypatch.delenv('SPECEMBEDDING_REQUIRE_CUDA', raising=False)
    monkeypatch.setattr(sys, 'argv', ['train_spectrum_full.py', '--mode', 'train', '--data-path', str(tmp_path),
                                    '--output', str(tmp_path / 'new'), '--device', 'cpu',
                                    '--expected-inputs', str(tmp_path / 'inputs.json')])
    with pytest.raises(ValueError, match='strict GPU runner'):
        entry.main()
    assert not (tmp_path / 'new').exists()


def test_unknown_or_incomplete_initialization_selection_is_rejected():
    assert pretrain.validate_initialization_selection({'config_snapshot': {'model': {}, 'data': {}}}) is None
    with pytest.raises(ValueError, match='Unconfigured'):
        pretrain.validate_initialization_selection({'config_snapshot': {}, 'spectrum_initialization': {}})
    with pytest.raises(ValueError, match='Missing clean'):
        pretrain.validate_initialization_selection({'config_snapshot': {'train': {'align': {
            'spectrum_initialization': 'clean_pretraining_v1'}}}})
