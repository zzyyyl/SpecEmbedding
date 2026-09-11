"""Actual 32-negative CPU training and completion replay, including small/empty pools.

The molecules and spectra are synthetic fixtures, never experimental results or
GPU resource measurements. Source-file loading is stubbed after full metadata
validation; the Dataset, model, optimizer, retrieval and trajectory audit are real.
"""

import copy
import json
import pickle
import shutil
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from SpecEmbedding.config import ConfigObject, config
from SpecEmbedding.data.tokenizer import Tokenizer
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils import candidate_training as candidate_io
from SpecEmbedding.utils.formal_alignment import load_formal_alignment, read_formal_alignment_checkpoint
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.retrieval_validation import AlignmentRetrievalValidator, build_validation_index
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex, validate_training_candidate_metadata
from tests.test_candidate_alignment import key
from tests.test_formal_alignment import model_config
from tests.test_retrieval_validation import spectrum


def budget_inputs(directory, monkeypatch):
    source = {'CCO': ['CCO', 'OCC', 'CC', 'C(C)', *['C' * n for n in range(3, 37)]],
              'CC': ['CC', 'C(C)'], 'CCN': ['CCN', 'CC', 'CCC']}
    targets = list(source)
    smiles = list(dict.fromkeys(s for pool in source.values() for s in pool))
    lookup = {s: i for i, s in enumerate(smiles)}
    raw = [spectrum(s) for s in ('CCO', 'CC', 'CCN', 'CCO')]
    width = max(map(len, source.values()))
    candidates = np.full((3, width), -1, dtype=np.int32)
    positions = np.full((3, width), -1, dtype=np.int16)
    positive = np.zeros((3, width), dtype=bool)
    for row, target in enumerate(targets):
        for pos, s in enumerate(source[target]):
            candidates[row, pos], positions[row, pos] = lookup[s], pos
            positive[row, pos] = key(s) == key(target)
    metadata = {'schema_version': 1, 'kind': 'diagnostic_candidate_metadata', 'split': 'train',
        'candidate_type': 'mass', 'forcing': False, 'graph_policy': 'rdkit_sanitized',
        'target_smiles': targets, 'target_identity_2d': [key(s) for s in targets],
        'mol_smiles': smiles, 'mol_identity_2d': [key(s) for s in smiles],
        'candidate_indices': candidates, 'source_positions': positions, 'positive_mask': positive,
        'query_target_rows': np.array([0, 1, 2, 0], dtype=np.int32),
        'raw_query_indices': np.arange(4, dtype=np.int32), 'graph_rejections': []}
    observed = validate_training_candidate_metadata(metadata, raw, source, {}, 4)
    data = directory / 'data'
    data.mkdir()
    (data / 'dataset_manifest.json').write_text('{}')
    for split in ('train', 'val'):
        (data / f'{split}.pkl').write_bytes(pickle.dumps(raw))
    metadata_path = directory / 'metadata.pkl'
    metadata_path.write_bytes(pickle.dumps(metadata))
    for name in ('receipt.json', 'verification.json'):
        (directory / name).write_text('{}')
    provenance = {'dataset_manifest_sha256': sha256_file(data / 'dataset_manifest.json'), 'observed': observed,
        'path': str(metadata_path), 'sha256': sha256_file(metadata_path),
        'receipt_sha256': sha256_file(directory / 'receipt.json'),
        'verification_sha256': sha256_file(directory / 'verification.json')}
    candidates = TrainingCandidateIndex(metadata, provenance, pool_cache_size=2)
    monkeypatch.setattr(candidate_io, 'load_training_candidates', lambda *args, **kwargs: candidates)
    settings = {'enabled': True, 'negative_count': 32, 'loss_weight': 1., 'pool_cache_size': 2, 'graph_cache_size': 4}
    _, receipt = candidate_io.build_candidate_training_input(metadata_path, data, settings, {'train': 4}, [])
    tokenizer = {'max_len': 4, 'show_progress_bar': False}
    tokenized = {}
    for row in raw:
        tokenized.setdefault(row.get('identity_2d'), []).append(Tokenizer(**tokenizer).tokenize(row))
    # Validation additionally contains a missing positive and an empty pool.
    val_source = {**source, 'CCN': ['CC', 'CCC'], 'CC': []}
    index = build_validation_index(raw, val_source, [], {}, tokenizer)
    index.update(dataset_manifest_sha256=provenance['dataset_manifest_sha256'],
        dataset_outputs={f'{s}.pkl': sha256_file(data / f'{s}.pkl') for s in ('train', 'val')})
    return data, candidates, settings, receipt, tokenized, index


def test_actual_32_negative_training_and_complete_audit_reject_16_budget_claim(tmp_path, monkeypatch):
    import run_massspecgym_v15 as runner
    import train_align as entry
    from SpecEmbedding.utils import optimization_audit as audit

    data, candidates, settings, input_receipt, tokenized, index = budget_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(config, 'model', ConfigObject(model_config()))
    monkeypatch.setattr(config.data, 'tokenizer', ConfigObject(index['tokenizer_config']))
    for name, value in {'candidate_supervision': ConfigObject(settings), 'epochs_stage2': 2, 'num_workers': 0,
        'batching': 'mass_blocks', 'mass_block_size': 1, 'batch_size': 3, 'lr': .001}.items():
        monkeypatch.setattr(config.train.align, name, value)
    monkeypatch.setattr(config.augmentation, 'prob', 0.)
    counts = {'train': 4, 'val': 4, 'test': 2}
    monkeypatch.setattr(config.fulltrain, 'expected_counts', ConfigObject(counts))
    monkeypatch.setattr(config.fulltrain, 'exclude_val_query_indices', [])
    captured = []

    def cpu_trainer(*args, **kwargs):
        kwargs['record_resources'] = False  # Formal CUDA guard/telemetry are not exercised by this synthetic test.
        trainer = CandidateTrainerAlign(*args, **kwargs)
        initial = copy.deepcopy(trainer.model.state_dict())
        captured.append((trainer, initial))
        return trainer

    monkeypatch.setattr(entry, 'CandidateTrainerAlign', cpu_trainer)
    run = tmp_path / 'run'
    output = run / 'alignment42_topk256'
    validation_settings = SimpleNamespace(mol_batch_size=8, spec_batch_size=3, num_workers=0, top_k=(1, 5, 10, 20))
    validator = AlignmentRetrievalValidator(index, validation_settings, output / 'validation_retrieval')
    metadata = {'seed': 42, 'exclude_val_query_indices': [], 'fulltrain_audit': {
        'formal_fulltrain': True, 'dataset_version': '1.5', 'dataset_manifest_sha256': index['dataset_manifest_sha256'],
        'input_outputs': index['dataset_outputs'], 'expected_epoch_counts': {'train': 4, 'val': 4}}}
    entry.train_align(tokenized, sorted(tokenized), tokenized, sorted(tokenized), None, batch_size=3, lr=.001,
        save_dir=str(output), device='cpu', seed=42, formal_fulltrain=True, retrieval_validator=validator,
        training_candidates=candidates, candidate_input_receipt=input_receipt, selection_metadata=metadata)
    trainer, initial = captured[0]
    for prefix in ('spec_encoder.', 'mol_encoder.', 'spec_proj.', 'mol_proj.'):
        assert any(not torch.equal(value, initial[name]) for name, value in trainer.model.state_dict().items()
                   if name.startswith(prefix))
    selection = json.loads((output / 'alignment_selection.json').read_text())
    stage = selection['stages']['stage2']
    for record in stage['candidate_training']['epochs']:
        assert record['queries'] == record['unique_queries'] == 4
        assert record['negative_samples'] == 66 and record['maximum_negatives'] == 32
        assert record['minimum_negatives'] == 0 and record['queries_without_negatives'] == 1
        assert record['batch_sizes'] == [3, 1]
    for record in selection['fulltrain_audit']['epochs']:
        assert record['train'] == record['val'] == record['batching']['unique_queries'] == 4
    for epoch in (1, 2):
        snapshot = audit.audit_snapshot(output / 'validation_retrieval' / f'stage2_epoch{epoch:03d}.pt', index)
        assert snapshot['queries'] == 4 and snapshot['positive_queries'] == 2
    restored, _, _ = load_formal_alignment(output / 'best_model_stage2.pth', torch.device('cpu'),
        dataset_outputs=index['dataset_outputs'], dataset_manifest_sha256=index['dataset_manifest_sha256'],
        tokenizer_config=index['tokenizer_config'], expected_counts={'train': 4, 'val': 4}, exclusions=[])
    weights = torch.load(output / 'best_model_stage2.pth', weights_only=True)
    assert all(torch.equal(value, restored.state_dict()[name]) for name, value in weights.items())

    # Keep baseline provenance immutable while the candidate selection is edited
    # below; sharing its selection file would correctly trigger a hash mismatch.
    parent_dir = run / 'synthetic_parent'
    parent_dir.mkdir()
    checkpoint = parent_dir / 'best_model_stage2.pth'
    shutil.copyfile(output / 'best_model_stage2.pth', checkpoint)
    parent_selection = {**selection, 'checkpoint': str(checkpoint)}
    (parent_dir / 'alignment_selection.json').write_text(json.dumps(parent_selection))
    _, checkpoint_receipt = read_formal_alignment_checkpoint(checkpoint, dataset_outputs=index['dataset_outputs'],
        dataset_manifest_sha256=index['dataset_manifest_sha256'], tokenizer_config=index['tokenizer_config'],
        expected_counts={'train': 4, 'val': 4}, exclusions=[])

    # Assemble synthetic runner artifacts for the real full completion auditor.
    # The baseline uses this fixture's saved model, so no performance claim is made.
    shutil.copytree(data, run / 'data/MassSpecGym')
    index_path = run / 'validation/mass_val_topk256.pt'
    index_path.parent.mkdir()
    torch.save(index, index_path)
    monkeypatch.setattr(audit, 'load_validation_index', lambda *args: index)
    runtime = copy.deepcopy(selection['config_snapshot'])
    source = run / 'source.yaml'
    source.write_text(yaml.safe_dump(runtime))
    (run / 'runtime_params.yaml').write_text(source.read_text())
    input_path = run / 'candidate_training_input.json'
    input_path.write_text(json.dumps(input_receipt))
    selection.update(validation_index={'path': str(index_path), 'sha256': sha256_file(index_path)},
        candidate_training_input={'path': str(input_path), 'sha256': sha256_file(input_path)},
        device='cuda:0')  # Synthetic audit declaration only; actual computations all used CPU.
    baseline = AlignmentRetrievalValidator(index, validation_settings, run / 'baseline_validation')
    metrics = baseline(restored, torch.device('cpu'), 0, 'baseline')
    (run / 'baseline_validation/metrics.json').write_text(json.dumps({'metrics': metrics,
        'checkpoint_sha256': checkpoint_receipt['checkpoint_sha256'], 'index_sha256': sha256_file(index_path),
        'protocol': index['protocol'], 'checkpoint_model': checkpoint_receipt}))
    manifest = {'runtime_config': runtime, 'source_config': str(source), 'source_config_sha256': sha256_file(source),
        'git_commit': 'synthetic-32-negative-integration', 'runtime_versions': {'torch': version('torch')},
        'device': 'cuda:0', 'candidate_training_input': input_receipt, 'checkpoint_model': checkpoint_receipt,
        'inputs': {**candidate_io.candidate_source_inputs(input_receipt),
            'baseline_checkpoint': {'path': checkpoint_receipt['checkpoint'], 'sha256': checkpoint_receipt['checkpoint_sha256']}}}
    status = {'state': 'complete', 'runtime_config_sha256': sha256_file(run / 'runtime_params.yaml'),
        'candidate_training_input_sha256': sha256_file(input_path), 'stages': [
            {'name': name, 'state': 'complete', 'audit': {'sha256': sha256_file(index_path)}}
            for name in ('import_v15', 'prepare_validation', 'baseline_validation', 'alignment42')]}
    selection_path = output / 'alignment_selection.json'
    for path, value in ((run / 'inputs_and_commands.json', manifest), (run / 'status.json', status), (selection_path, selection)):
        path.write_text(json.dumps(value))
    result = audit.audit_optimization_run(run)
    assert result['state'] == 'complete_validation_audit' and not result['test_evaluated_by_this_audit']
    assert result['candidate_training']['negative_sampling_replayed']
    assert result['candidate_training']['input_provenance']['negative_count'] == 32
    monkeypatch.setattr(runner, 'verify_dataset', lambda *args: {})
    runner.audit_alignment(SimpleNamespace(output_root=run, device='cuda:0'), runtime['train']['align'], runtime['augmentation'])

    # Even when JSON pins and declared settings agree, observed 32-negative
    # batches must not pass as a 16-negative trajectory.
    runtime['train']['align']['candidate_supervision']['negative_count'] = 16
    input_receipt['settings']['negative_count'] = 16
    selection['training_config']['candidate_supervision']['negative_count'] = 16
    selection['stages']['stage2']['candidate_training']['data']['negative_count'] = 16
    selection['config_snapshot'] = runtime
    source.write_text(yaml.safe_dump(runtime))
    (run / 'runtime_params.yaml').write_text(source.read_text())
    manifest['source_config_sha256'] = sha256_file(source)
    input_path.write_text(json.dumps(input_receipt))
    selection['candidate_training_input']['sha256'] = sha256_file(input_path)
    status.update(runtime_config_sha256=sha256_file(source), candidate_training_input_sha256=sha256_file(input_path))
    for path, value in ((run / 'inputs_and_commands.json', manifest), (run / 'status.json', status), (selection_path, selection)):
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='source sampling, coverage or statistics'):
        audit.audit_optimization_run(run)
