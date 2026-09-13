import copy
import hashlib
import json

import pytest
import torch
from rdkit import rdBase

import SpecEmbedding.utils.grouped_retrieval_formal as formal_module
from SpecEmbedding.utils.formal_alignment import (
    build_formal_alignment,
    load_formal_alignment,
    read_formal_alignment_checkpoint,
)
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import IDENTITY_POLICY
from SpecEmbedding.utils.simulation_subset import A24_PROTOCOL, PROFILE, VAL_EXCLUSIONS


def _model_config():
    return {
        'type': 'gine',
        'spec_encoder': {'embedding_dim': 8, 'n_head': 2, 'n_layer': 1, 'dim_feedward': 8,
                         'dim_target': 8, 'feedward_activation': 'selu'},
        'mol_encoder': {'emb_dim': 8, 'n_layers': 1, 'dropout_rate': 0., 'size_feature_dim': 4,
                        'norm_type': 'layernorm', 'norm_eps': 1e-5,
                        'graph_policy': 'rdkit_sanitized'},
        'align': {'final_dim': 8, 'dropout_rate': 0., 'tau': .2},
    }


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def _profile_fixture(tmp_path):
    source_root = tmp_path / 'profile_sources'
    source_root.mkdir()
    source_tsv = source_root / 'MassSpecGym1.5.tsv'
    dataset_manifest = source_root / 'dataset_manifest.json'
    candidate_metadata = source_root / 'candidate_metadata.pkl'
    processed = {split: source_root / f'{split}.pkl' for split in ('train', 'val', 'test')}
    full_validation_index = source_root / 'full_validation_index.pt'
    construction_code = {name: source_root / f'{name}.py' for name in (
        'simulation_subset', 'training_candidates', 'retrieval_validation', 'fulltrain',
        'massspecgym_v15', 'datasets_candidates', 'datasets_align', 'mass_batching',
        'trainer_candidates', 'train_align', 'simulation_runner', 'simulation_entry',
        'formal_alignment', 'grouped_retrieval_formal')}
    for path, content in (
        (source_tsv, b'source'), (dataset_manifest, b'{}'),
        (candidate_metadata, b'candidates'), (full_validation_index, b'index'),
        *[(path, split.encode()) for split, path in processed.items()],
        *[(path, name.encode()) for name, path in construction_code.items()],
    ):
        path.write_bytes(content)

    source_manifest_sha = sha256_file(dataset_manifest)
    raw_indices = {
        'train': list(range(99341)),
        'val': [index for index in range(9734) if index not in VAL_EXCLUSIONS],
        'test': list(range(9954)),
    }
    raw_identifiers = {
        split: [f'{split}-{index}' for index in values]
        for split, values in raw_indices.items()
    }
    inventory = {
        'source_tsv': {'path': str(source_tsv), 'sha256': sha256_file(source_tsv)},
        'dataset_manifest': {'path': str(dataset_manifest), 'sha256': source_manifest_sha},
        'candidate_metadata': {'path': str(candidate_metadata), 'sha256': sha256_file(candidate_metadata)},
        'processed': {
            split: {'path': str(path), 'sha256': sha256_file(path),
                    'records': {'train': 194119, 'val': 19429, 'test': 17556}[split]}
            for split, path in processed.items()
        },
        'construction_code': {
            name: {'path': str(path), 'sha256': sha256_file(path)}
            for name, path in construction_code.items()
        },
    }
    index_digests = {
        split: hashlib.sha256(torch.tensor(values, dtype=torch.int64).numpy().astype('<i8').tobytes()).hexdigest()
        for split, values in raw_indices.items()
    }
    manifest = {
        'schema_version': 2,
        'state': 'complete_simulation_subset_binding',
        'profile': PROFILE,
        'dataset_version': '1.5',
        'graph_policy': 'rdkit_sanitized',
        'identity_policy': IDENTITY_POLICY,
        'identity_binding': {
            split: {'official_field': 'inchikey', 'derived_field': 'identity_2d'}
            for split in ('train', 'val', 'test')
        },
        'source_inventory': inventory,
        'full_validation_index': {'path': str(full_validation_index), 'sha256': sha256_file(full_validation_index)},
        'original_validation_exclusions': list(VAL_EXCLUSIONS),
        'split_counts': {'train': 194119, 'val': 19429, 'test': 17556},
        'simulation_counts': {'train': 99341, 'val': 9734, 'test': 9954},
        'eligible_counts': {'train': 99341, 'val': 9728, 'test_simulation': 9954},
        'raw_query_indices': raw_indices,
        'raw_query_indices_sha256': index_digests,
        'raw_query_identifiers': raw_identifiers,
        'raw_query_identifier_sha256': {
            split: _digest(values) for split, values in raw_identifiers.items()
        },
        'test_scope': {
            'primary_simulation_true_raw_query_count': 9954,
            'full_official_test_raw_query_count': 17556,
            'full_test_evaluator_required': True,
            'missing_ce_is_not_simulation_model_failure': True,
        },
        'output_root': str(tmp_path),
        'protocol': A24_PROTOCOL,
    }
    manifest['binding_sha256'] = _digest(manifest)
    profile_path = tmp_path / 'simulation_subset.json'
    profile_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    binding = {
        'manifest_path': str(profile_path),
        'manifest_sha256': sha256_file(profile_path),
        'original_validation_exclusions': list(VAL_EXCLUSIONS),
        'raw_query_indices': raw_indices,
        'test_scope': manifest['test_scope'],
    }
    return manifest, {'path': str(profile_path), 'sha256': sha256_file(profile_path),
                      'profile': PROFILE, 'manifest': manifest}, binding, source_manifest_sha


def _checkpoint_fixture(tmp_path):
    manifest, profile, binding, dataset_sha = _profile_fixture(tmp_path)
    checkpoint = tmp_path / 'best_model_stage2.pth'
    model_definition = _model_config()
    torch.save(build_formal_alignment(model_definition).state_dict(), checkpoint)
    tokenizer = {'max_len': 4, 'show_progress_bar': False}
    outputs = {'synthetic': 'full-v15-output'}
    selection = {
        'checkpoint_sha256': sha256_file(checkpoint), 'seed': 42,
        'graph_policy': 'rdkit_sanitized', 'rdkit_version': rdBase.rdkitVersion,
        'model_config': model_definition,
        'config_snapshot': {'model': model_definition, 'data': {'tokenizer': tokenizer}},
        'exclude_val_query_indices': [], 'simulation_subset': binding,
        'fulltrain_audit': {
            'formal_fulltrain': False, 'formal_profile': True, 'dataset_version': '1.5',
            'input_outputs': outputs, 'dataset_manifest_sha256': dataset_sha,
            'expected_epoch_counts': {'train': 99341, 'val': 9728},
        },
    }
    selection_path = tmp_path / 'alignment_selection.json'
    selection_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    protocol = {
        'dataset_outputs': outputs, 'dataset_manifest_sha256': dataset_sha,
        'tokenizer_config': tokenizer, 'expected_counts': {'train': 99341, 'val': 9728},
        'exclusions': [], 'simulation_profile': profile,
    }
    return checkpoint, selection_path, selection, protocol, manifest, profile


def test_a24_profile_checkpoint_reconstructs_with_explicit_subset_receipt(tmp_path):
    checkpoint, _selection_path, _selection, protocol, _manifest, profile = _checkpoint_fixture(tmp_path)
    restored, _, receipt = load_formal_alignment(checkpoint, torch.device('cpu'), **protocol)
    assert receipt['model_type'] == 'gine'
    assert receipt['expected_epoch_counts'] == {'train': 99341, 'val': 9728}
    assert receipt['simulation_profile']['path'] == profile['path']
    assert receipt['simulation_profile']['sha256'] == profile['sha256']
    assert restored.training is False


def test_a24_profile_rejects_forged_in_memory_manifest(tmp_path):
    checkpoint, _selection_path, _selection, protocol, _manifest, _profile = _checkpoint_fixture(tmp_path)
    forged = copy.deepcopy(protocol['simulation_profile'])
    forged['manifest']['eligible_counts']['val'] = 9727
    protocol['simulation_profile'] = forged
    with pytest.raises(ValueError, match='on-disk JSON'):
        read_formal_alignment_checkpoint(checkpoint, **protocol)


@pytest.mark.parametrize('damage', [
    'count', 'source', 'epoch', 'raw_val_id', 'missing_profile', 'legacy_scope',
    'missing_profile_flag',
])
def test_a24_profile_checkpoint_rejects_subset_binding_damage(tmp_path, damage):
    checkpoint, selection_path, selection, protocol, _manifest, _profile = _checkpoint_fixture(tmp_path)
    if damage == 'count':
        protocol['expected_counts'] = {'train': 99341, 'val': 9727}
    elif damage == 'source':
        protocol['dataset_manifest_sha256'] = 'b' * 64
    elif damage == 'epoch':
        selection['fulltrain_audit']['expected_epoch_counts']['val'] = 9727
        selection_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    elif damage == 'raw_val_id':
        selection['simulation_subset']['raw_query_indices']['val'][0] += 1
        selection_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    elif damage == 'legacy_scope':
        selection['fulltrain_audit']['formal_fulltrain'] = True
        selection_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    elif damage == 'missing_profile_flag':
        selection['fulltrain_audit'].pop('formal_profile')
        selection_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    else:
        protocol.pop('simulation_profile')
    with pytest.raises(ValueError):
        read_formal_alignment_checkpoint(checkpoint, **protocol)


def test_selection_protocol_accepts_a24_training_counts_but_requires_full_test(tmp_path):
    checkpoint, _selection_path, selection, _protocol, manifest, profile = _checkpoint_fixture(tmp_path)
    del checkpoint
    index = {
        'sequences': [None] * 17556,
        'dataset_outputs': selection['fulltrain_audit']['input_outputs'],
        'dataset_manifest_sha256': profile['manifest']['source_inventory']['dataset_manifest']['sha256'],
        'tokenizer_config': selection['config_snapshot']['data']['tokenizer'],
    }
    official = {'split_counts': manifest['split_counts']}
    result = formal_module._selection_protocol(index, official, selection)
    assert result['expected_counts'] == {'train': 99341, 'val': 9728}
    assert result['simulation_profile']['profile'] == PROFILE
    index['sequences'] = [None] * 9954
    with pytest.raises(ValueError, match='official test/index'):
        formal_module._selection_protocol(index, official, selection)


def test_selection_protocol_rejects_profile_source_mismatch(tmp_path):
    _checkpoint, _selection_path, selection, _protocol, manifest, profile = _checkpoint_fixture(tmp_path)
    index = {
        'sequences': [None] * 17556,
        'dataset_outputs': selection['fulltrain_audit']['input_outputs'],
        'dataset_manifest_sha256': 'b' * 64,
        'tokenizer_config': selection['config_snapshot']['data']['tokenizer'],
    }
    with pytest.raises(ValueError, match='complete official test'):
        formal_module._selection_protocol(index, {'split_counts': manifest['split_counts']}, selection)


def _freeze_for_profile(tmp_path, checkpoint, selection_path, profile, *, schema_version=2):
    decision = tmp_path / 'decision.json'
    decision.write_text('{"decision":"a24"}\n', encoding='utf-8')
    freeze = {
        'schema_version': schema_version,
        'state': 'model_choices_frozen_before_test', 'test_used_for_selection': False,
        'allowed_checkpoint_sha256': [sha256_file(checkpoint)],
        'models': [{'checkpoint_sha256': sha256_file(checkpoint),
                    'selection_file': {'path': str(selection_path), 'sha256': sha256_file(selection_path)},
                    'model_type': 'gine'}],
        'decision_file': {'path': str(decision), 'sha256': sha256_file(decision)},
        'training_profile': {'path': profile['path'], 'sha256': profile['sha256'], 'profile': profile['profile']},
    }
    path = tmp_path / 'a24_selection_freeze.json'
    path.write_text(json.dumps(freeze, indent=2) + '\n', encoding='utf-8')
    return path, freeze


def test_profile_freeze_is_separate_from_legacy_schema(tmp_path):
    checkpoint, selection_path, _selection, _protocol, _manifest, profile = _checkpoint_fixture(tmp_path)
    freeze_path, _freeze = _freeze_for_profile(tmp_path, checkpoint, selection_path, profile)
    receipt, _ = formal_module.validate_selection_freeze(
        freeze_path, checkpoint_sha256=sha256_file(checkpoint), selection_path=selection_path,
        model_config=_model_config())
    assert receipt['schema_version'] == 2
    assert receipt['training_profile']['sha256'] == profile['sha256']

    legacy = json.loads(freeze_path.read_text(encoding='utf-8'))
    legacy.pop('schema_version')
    legacy.pop('training_profile')
    freeze_path.write_text(json.dumps(legacy, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='profile-bound'):
        formal_module.validate_selection_freeze(
            freeze_path, checkpoint_sha256=sha256_file(checkpoint), selection_path=selection_path,
            model_config=_model_config())


def test_legacy_freeze_cannot_bind_a24_selection(tmp_path):
    checkpoint, selection_path, _selection, _protocol, _manifest, profile = _checkpoint_fixture(tmp_path)
    freeze_path, freeze = _freeze_for_profile(tmp_path, checkpoint, selection_path, profile)
    legacy = {key: value for key, value in freeze.items() if key not in {'schema_version', 'training_profile'}}
    freeze_path.write_text(json.dumps(legacy, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='profile-bound'):
        formal_module.validate_selection_freeze(
            freeze_path, checkpoint_sha256=sha256_file(checkpoint), selection_path=selection_path,
            model_config=_model_config())


def test_invalid_profile_preflight_stops_before_model_load(tmp_path, monkeypatch):
    checkpoint, selection_path, selection, protocol, manifest, profile = _checkpoint_fixture(tmp_path)
    selection['simulation_subset']['manifest_sha256'] = 'c' * 64
    selection_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    freeze_path, _ = _freeze_for_profile(tmp_path, checkpoint, selection_path, profile)
    model_loads = []
    molecule_calls = []
    monkeypatch.setattr(formal_module, 'load_formal_alignment',
                        lambda *args, **kwargs: model_loads.append(True))
    monkeypatch.setattr(formal_module, 'encode_test_scores',
                        lambda *args, **kwargs: molecule_calls.append(True))
    monkeypatch.setattr(formal_module, 'load_test_inputs', lambda *args: (
        {'sequences': [None] * 17556, 'dataset_outputs': protocol['dataset_outputs'],
         'dataset_manifest_sha256': protocol['dataset_manifest_sha256'],
         'tokenizer_config': protocol['tokenizer_config']},
        {'split_counts': {'train': 194119, 'val': 19429, 'test': 17556}, 'queries': []}, {}))
    monkeypatch.setattr(formal_module, 'validate_test_query_binding', lambda *args: None)
    monkeypatch.setattr(formal_module, '_resolve_retrieval_settings', lambda *args: (
        {'mol_batch_size': 1, 'spec_batch_size': 1, 'num_workers': 0, 'top_k': [1, 5, 10, 20]}, {}))
    monkeypatch.setattr(formal_module, 'formal_source_provenance', lambda: {})
    monkeypatch.setattr(formal_module, 'evaluator_provenance', lambda: {})
    with pytest.raises(ValueError, match='profile'):
        formal_module._load_runtime(
            checkpoint, tmp_path, tmp_path / 'manifest.json', freeze_path,
            device=torch.device('cpu'), params_path=tmp_path / 'params.yaml')
    assert model_loads == []
    assert molecule_calls == []
