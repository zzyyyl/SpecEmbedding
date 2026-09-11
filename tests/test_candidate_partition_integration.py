import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from SpecEmbedding.config import ConfigObject, config
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils import candidate_training as candidate_io
from SpecEmbedding.utils.candidate_partition import (
    PARTITION_CORRECTION,
    PARTITION_LOSS_NAME,
    uniform_negative_population,
)
from tests.test_candidate_alignment import candidate_dataset, pinned_synthetic_candidate_input
from tests.test_candidate_weight_successor import model_config


def test_population_counts_exclude_all_positive_aliases_and_do_not_change_sampling(monkeypatch):
    dataset = candidate_dataset(monkeypatch)
    index = dataset.candidates
    before = index.sample(0, negative_count=1, seed=42, epoch=1)
    cache_order = list(index._pool_cache)
    numpy_rng, torch_rng = np.random.get_state(), torch.random.get_rng_state()
    populations = uniform_negative_population(index)
    assert populations.tolist() == [2, 0, 2] and not populations.flags.writeable
    assert list(index._pool_cache) == cache_order
    assert np.array_equal(np.random.get_state()[1], numpy_rng[1])
    assert torch.equal(torch.random.get_rng_state(), torch_rng)
    after = index.sample(0, negative_count=1, seed=42, epoch=1)
    assert np.array_equal(before.molecule_indices, after.molecule_indices)
    assert before.identity_2d == after.identity_2d
    # Three non-positive source entries represent only two identities.
    assert int((~index.metadata['positive_mask'][0]).sum()) == 3


@pytest.mark.parametrize('mode', ['bad_name', 'disabled', 'structural'])
def test_partition_settings_cannot_silently_enable_or_correct_another_sampler(monkeypatch, tmp_path, mode):
    _, settings, _, _ = pinned_synthetic_candidate_input(monkeypatch, tmp_path)
    settings['partition_correction'] = PARTITION_CORRECTION
    if mode == 'bad_name':
        settings['partition_correction'] = 'guess'
    elif mode == 'disabled':
        settings['enabled'] = False
    else:
        settings['sampling'] = {'type': 'tanimoto_mixed'}
    with pytest.raises(ValueError):
        candidate_io.validate_candidate_settings(settings)


def test_structural_index_is_rejected_even_if_settings_are_mislabelled(monkeypatch, tmp_path):
    dataset, _, _, _ = pinned_synthetic_candidate_input(monkeypatch, tmp_path, structural=True)
    with pytest.raises(ValueError, match='uniform identity sampler'):
        uniform_negative_population(dataset.candidates)


@pytest.mark.parametrize('missing', ['optimize_alignment', 'checkpoint_model_config', 'prepared_data',
                                    'prepared_validation_index', 'alignment_training_candidates'])
def test_partition_runner_rejects_incomplete_scope_before_gpu_query(monkeypatch, tmp_path, missing):
    import run_massspecgym_v15 as runner

    args = SimpleNamespace(output_root=tmp_path, candidate_partition_correction=True, optimize_alignment=True,
        checkpoint_model_config=True, prepared_data=tmp_path, prepared_validation_index=tmp_path / 'index',
        alignment_training_candidates=tmp_path / 'candidates')
    setattr(args, missing, None)
    monkeypatch.setattr(runner, 'storage_receipt', lambda path: None)
    monkeypatch.setattr(runner, 'gpu_inventory', lambda: pytest.fail('GPU queried before scope check'))
    with pytest.raises(ValueError, match='complete prepared inputs'):
        runner.preflight(args)


def test_real_full_query_training_records_population_and_rejects_tampering(monkeypatch, tmp_path):
    import train_align as entry
    from SpecEmbedding.utils.formal_alignment import load_formal_alignment
    from SpecEmbedding.utils.optimization_audit import audit_snapshot
    from SpecEmbedding.utils.retrieval_validation import AlignmentRetrievalValidator
    from tests.test_retrieval_validation import build_index

    dataset, settings, _, path = pinned_synthetic_candidate_input(monkeypatch, tmp_path, loss_weight=2.)
    settings.update(negative_count=1, partition_correction=PARTITION_CORRECTION)  # Small synthetic pool: exercise N>K.
    _, receipt = candidate_io.build_candidate_training_input(dataset.candidates.provenance['path'], tmp_path,
                                                              settings, {'train': 3}, [])
    assert receipt['schema_version'] == 3
    path.write_text(json.dumps(receipt))
    definition = model_config('gine')
    monkeypatch.setattr(config, 'model', ConfigObject(definition))
    for key, value in {'candidate_supervision': ConfigObject(settings), 'epochs_stage2': 2,
                       'num_workers': 1, 'batching': 'mass_blocks', 'mass_block_size': 1}.items():
        monkeypatch.setattr(config.train.align, key, value)
    monkeypatch.setattr(config.augmentation, 'prob', 0.)
    actual_populations = []
    initial_states = []
    def cpu_trainer(*args, **kwargs):
        kwargs['record_resources'] = False  # Explicit synthetic CPU integration only.
        assert kwargs['partition_correction'] == PARTITION_CORRECTION
        initial_states.append({k: v.detach().clone() for k, v in args[0].state_dict().items()})
        trainer = CandidateTrainerAlign(*args, **kwargs)
        actual_populations.append(trainer.partition_population.clone())
        return trainer
    monkeypatch.setattr(entry, 'CandidateTrainerAlign', cpu_trainer)
    index = build_index()  # Includes no-positive and empty validation queries; no filtering.
    index.update(dataset_manifest_sha256='a' * 64, dataset_outputs={'synthetic': 'complete three-query CPU fixture'})
    monkeypatch.setattr(config.data, 'tokenizer', ConfigObject(index['tokenizer_config']))
    metadata = {'seed': 42, 'exclude_val_query_indices': [], 'fulltrain_audit': {
        'formal_fulltrain': True, 'dataset_version': '1.5', 'expected_epoch_counts': {'train': 3, 'val': 3},
        'dataset_manifest_sha256': 'a' * 64, 'input_outputs': index['dataset_outputs']}}
    output = tmp_path / 'run'
    validator = AlignmentRetrievalValidator(index, SimpleNamespace(mol_batch_size=2, spec_batch_size=2,
        num_workers=0, top_k=(1, 5, 10, 20)), output / 'validation_retrieval')
    entry.train_align(dataset.base._data, sorted(dataset.base._keys), dataset.base._data, sorted(dataset.base._keys), None,
        batch_size=2, lr=.001, save_dir=str(output), device='cpu', seed=42, formal_fulltrain=True,
        retrieval_validator=validator, training_candidates=dataset.candidates, candidate_input_receipt=receipt,
        selection_metadata=metadata)
    selection = json.loads((output / 'alignment_selection.json').read_text())
    stage = selection['stages']['stage2']
    record = stage['candidate_training']
    assert record['loss'] == PARTITION_LOSS_NAME and record['partition_correction'] == receipt['partition_correction']
    assert actual_populations[0].tolist() == [2, 0, 2]
    assert selection['training_config']['candidate_supervision'] == settings
    assert selection['config_snapshot']['train']['align']['candidate_supervision'] == settings
    for epoch, observed in enumerate(record['epochs'], 1):
        order = np.load(output / 'candidate_training' / observed['query_order_file'], allow_pickle=False)
        assert observed['batch_sizes'] == [2, 1] and observed['queries'] == observed['unique_queries'] == 3
        expected = np.column_stack((order, np.array([2, 0, 2])[order])).astype('<i8')
        assert observed['observed_partition_population_sha256'] == hashlib.sha256(expected.tobytes()).hexdigest()
        score_report = audit_snapshot(output / 'validation_retrieval' / f'stage2_epoch{epoch:03d}.pt', index)
        assert score_report['queries'] == 3 and score_report['positive_queries'] == 1
    report, _ = candidate_io.audit_candidate_training(output, stage, path, settings, 42, 2, tmp_path, {'train': 3}, [])
    assert report['state'] == 'verified_full_candidate_replay'
    restored, _, _ = load_formal_alignment(output / 'best_model_stage2.pth', torch.device('cpu'),
        dataset_outputs=index['dataset_outputs'], dataset_manifest_sha256='a' * 64,
        tokenizer_config=index['tokenizer_config'], expected_counts={'train': 3, 'val': 3}, exclusions=[])
    saved = torch.load(output / 'best_model_stage2.pth', map_location='cpu', weights_only=True)
    assert all(torch.equal(value, restored.state_dict()[name]) for name, value in saved.items())
    assert any(not torch.equal(value, initial_states[0][name]) for name, value in saved.items())
    for damage in ('mode', 'population', 'observed_population', 'missing_observed_population'):
        altered = copy.deepcopy(stage)
        row = altered['candidate_training']['epochs'][0]
        epoch_path = output / 'candidate_training/stage2_epoch001.json'
        original = epoch_path.read_text()
        if damage == 'mode':
            altered['candidate_training']['loss'] = candidate_io.LOSS_NAME
        elif damage == 'population':
            altered['candidate_training']['partition_correction']['raw_query_population_sha256'] = '0' * 64
        else:
            if damage == 'observed_population':
                row['observed_partition_population_sha256'] = '0' * 64
            else:
                row.pop('observed_partition_population_sha256')
            epoch_path.write_text(json.dumps(row))
        with pytest.raises(ValueError):
            candidate_io.audit_candidate_training(output, altered, path, settings, 42, 2, tmp_path, {'train': 3}, [])
        epoch_path.write_text(original)
    broken = copy.deepcopy(receipt)
    broken['partition_correction']['sum_negative_identities'] += 1
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match='provenance'):
        candidate_io.read_candidate_training_input(path, tmp_path, settings, {'train': 3}, [])
