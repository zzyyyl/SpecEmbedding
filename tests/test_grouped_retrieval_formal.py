import json

import pytest
import torch

import SpecEmbedding.utils.grouped_retrieval_formal as formal_module
from SpecEmbedding.utils.formal_alignment import formal_model_type
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.grouped_retrieval_formal import (
    _ensure_strict_cuda,
    _load_fixed_caches,
    run_formal_prediction,
    validate_selection_freeze,
)
from SpecEmbedding.utils.grouped_retrieval_prediction import evaluator_provenance


def model_config(kind='gine'):
    molecule = ({'emb_dim': 8, 'n_layers': 1, 'dropout_rate': 0., 'size_feature_dim': 4,
                 'norm_type': 'layernorm', 'norm_eps': 1e-5} if kind != 'fingerprint'
                else {'input_bits': 2048, 'hidden_dim': 16, 'emb_dim': 8, 'dropout_rate': 0., 'norm_eps': 1e-5})
    result = {'type': kind,
              'spec_encoder': {'embedding_dim': 8, 'n_head': 2, 'n_layer': 1, 'dim_feedward': 8,
                               'dim_target': 8, 'feedward_activation': 'selu'},
              'mol_encoder': {**molecule, 'graph_policy': 'rdkit_sanitized'},
              'align': {'final_dim': 8, 'dropout_rate': 0., 'tau': .2}}
    return result


def freeze_fixture(tmp_path):
    checkpoint = tmp_path / 'best_model_stage2.pth'
    checkpoint.write_bytes(b'weights')
    selection = checkpoint.parent / 'alignment_selection.json'
    selection.write_text(json.dumps({'model_config': model_config()}))
    decision = tmp_path / 'fixed_decision.json'
    decision.write_text(json.dumps({'decision': 'synthetic'}))
    payload = {
        'state': 'model_choices_frozen_before_test', 'test_used_for_selection': False,
        'allowed_checkpoint_sha256': [sha256_file(checkpoint)],
        'models': [{'checkpoint_sha256': sha256_file(checkpoint),
                    'selection_file': {'path': str(selection), 'sha256': sha256_file(selection)},
                    'model_type': 'gine'}],
        'decision_file': {'path': str(decision), 'sha256': sha256_file(decision)},
    }
    freeze = tmp_path / 'selection_freeze.json'
    freeze.write_text(json.dumps(payload))
    return checkpoint, selection, freeze


def test_selection_freeze_binds_checkpoint_selection_and_decision_file(tmp_path):
    checkpoint, selection, freeze = freeze_fixture(tmp_path)
    receipt, loaded = validate_selection_freeze(
        freeze, checkpoint_sha256=sha256_file(checkpoint), selection_path=selection,
        model_config=model_config())
    assert receipt['test_used_for_selection'] is False
    assert loaded['state'] == 'model_choices_frozen_before_test'
    freeze_payload = json.loads(freeze.read_text())
    freeze_payload['test_used_for_selection'] = True
    freeze.write_text(json.dumps(freeze_payload))
    with pytest.raises(ValueError, match='test_used_for_selection'):
        validate_selection_freeze(freeze, checkpoint_sha256=sha256_file(checkpoint), selection_path=selection)


def test_formal_input_cache_kind_requires_matching_audited_cache(tmp_path):
    index = {'mol_smiles': ['CCO'], 'dataset_manifest_sha256': 'a' * 64}
    index_path = tmp_path / 'index.pt'
    torch.save(index, index_path)
    for kind, message in [('gine', 'audited graph'), ('fingerprint', 'audited fingerprint')]:
        with pytest.raises(ValueError, match=message):
            _load_fixed_caches(index, index_path, model_config(kind), {})


def test_formal_cpu_device_is_rejected_and_failure_receipt_is_explicit(tmp_path, monkeypatch):
    monkeypatch.delenv('SPECEMBEDDING_REQUIRE_CUDA', raising=False)
    with pytest.raises(RuntimeError, match='SPECEMBEDDING_REQUIRE_CUDA'):
        _ensure_strict_cuda('cpu')
    output = tmp_path / 'failed'
    result = run_formal_prediction(
        tmp_path / 'missing.pth', tmp_path / 'input', tmp_path / 'manifest.json',
        tmp_path / 'freeze.json', output, device='cpu',
        params_path=tmp_path / 'params.yaml',
        settings={'mol_batch_size': 1, 'spec_batch_size': 1, 'num_workers': 1})
    assert result['state'] == 'failed_before_model_forward'
    assert result['model_forward_started'] is False
    with pytest.raises(FileExistsError):
        run_formal_prediction(
            tmp_path / 'missing.pth', tmp_path / 'input', tmp_path / 'manifest.json',
            tmp_path / 'freeze.json', output, device='cpu',
            params_path=tmp_path / 'params.yaml',
            settings={'mol_batch_size': 1, 'spec_batch_size': 1, 'num_workers': 1})


def test_evaluator_sha_includes_encoding_source():
    provenance = evaluator_provenance()
    assert 'grouped_retrieval_encoding.py' in provenance['source_sha256']
    assert formal_model_type(model_config()) == 'gine'


def test_formal_preflight_rejects_invalid_query_binding_before_model_load(tmp_path, monkeypatch):
    index = {
        'sequences': [{'smiles': 'CCO'}],
        'query_metadata': [{'query_id': 'q0', 'target_smiles': 'CCO'}],
    }
    manifest = {'queries': [{'query_id': 'q0'}]}
    monkeypatch.setattr(formal_module, 'load_test_inputs', lambda *args: (index, manifest, {}))
    model_loads = []
    monkeypatch.setattr(formal_module, 'load_formal_alignment',
                        lambda *args, **kwargs: model_loads.append(True))

    result = formal_module.preflight_formal_prediction(
        tmp_path / 'checkpoint.pth', tmp_path / 'input', tmp_path / 'manifest.json',
        tmp_path / 'freeze.json', tmp_path / 'preflight', params_path=tmp_path / 'params.yaml',
    )
    assert result['state'] == 'failed_before_model_forward'
    assert result['model_forward_started'] is False
    assert model_loads == []


def test_post_forward_exception_keeps_failed_snapshot_state(tmp_path, monkeypatch):
    index = {'candidate_indices': torch.tensor([[0]], dtype=torch.long)}
    manifest = {'queries': [{'query_id': 'q0'}]}
    runtime = {
        'settings': {'mol_batch_size': 1, 'spec_batch_size': 1, 'num_workers': 0, 'top_k': [1, 5, 10, 20]},
        'model': object(), 'model_kind': 'fingerprint', 'final_dim': 1, 'index': index, 'manifest': manifest,
        'caches': {'graph': None, 'fingerprint': None}, 'adduct_settings': None,
        'checkpoint_sha256': 'a' * 64, 'freeze_receipt': {},
        'formal_receipt': {}, 'model_config': {}, 'source': {}, 'evaluator': {'protocol': 'synthetic'},
        'input_receipt': {}, 'index_path': tmp_path / 'index.pt', 'manifest_path': tmp_path / 'manifest.json',
        'binding': {'index': {'sha256': 'b' * 64}, 'manifest': {'sha256': 'c' * 64},
                    'input_receipt': {'sha256': 'd' * 64}},
        'settings_receipt': {},
    }
    result = {
        'scores': torch.tensor([[1.]], dtype=torch.float32),
        'candidate_predicted': torch.tensor([[True]]), 'query_encoded': torch.tensor([True]),
        'failure_reasons': [None], 'seconds': .01,
    }
    captured = {}
    monkeypatch.setattr(formal_module, '_ensure_strict_cuda', lambda device: torch.device('cpu'))
    monkeypatch.setattr(formal_module.torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(formal_module, '_load_runtime', lambda *args, **kwargs: runtime)
    monkeypatch.setattr(formal_module, 'test_molecules', lambda *args, **kwargs: object())
    monkeypatch.setattr(formal_module, 'encode_test_scores', lambda *args, **kwargs: result)
    monkeypatch.setattr(formal_module, '_binding_fingerprints',
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('source changed')))
    monkeypatch.setattr(formal_module, 'prediction_conditions', lambda *args, **kwargs: [{}])
    monkeypatch.setattr(formal_module, 'records_from_scores', lambda *args, **kwargs: [{}])

    def capture_writer(*args, **kwargs):
        captured.update(kwargs)
        return {'state': kwargs['state_override']}

    monkeypatch.setattr(formal_module, 'write_prediction_artifacts', capture_writer)
    output = tmp_path / 'snapshot'
    receipt = formal_module.run_formal_prediction(
        tmp_path / 'checkpoint.pth', tmp_path / 'input', tmp_path / 'manifest.json',
        tmp_path / 'freeze.json', output, device='cuda:0', params_path=tmp_path / 'params.yaml')
    assert receipt['state'] == 'failed_after_model_forward_snapshot'
    assert captured['state_override'] == 'failed_after_model_forward_snapshot'


def test_cuda_event_timing_uses_current_stream_and_event_elapsed_api(tmp_path, monkeypatch):
    index = {'candidate_indices': torch.tensor([[0]], dtype=torch.long)}
    manifest = {'queries': [{'query_id': 'q0'}]}
    binding = {'index': {'sha256': 'b' * 64}, 'manifest': {'sha256': 'c' * 64},
               'input_receipt': {'sha256': 'd' * 64}}
    runtime = {
        'settings': {'mol_batch_size': 1, 'spec_batch_size': 1, 'num_workers': 0, 'top_k': [1, 5, 10, 20]},
        'model': object(), 'model_kind': 'fingerprint', 'final_dim': 1, 'index': index, 'manifest': manifest,
        'caches': {'graph': None, 'fingerprint': None}, 'adduct_settings': None,
        'checkpoint_sha256': 'a' * 64, 'freeze_receipt': {}, 'formal_receipt': {}, 'model_config': {},
        'source': {}, 'evaluator': {'protocol': 'synthetic'}, 'input_receipt': {},
        'index_path': tmp_path / 'index.pt', 'manifest_path': tmp_path / 'manifest.json', 'binding': binding,
        'settings_receipt': {},
    }
    result = {
        'scores': torch.tensor([[1.]], dtype=torch.float32),
        'candidate_predicted': torch.tensor([[True]]), 'query_encoded': torch.tensor([True]),
        'failure_reasons': [None], 'seconds': .01,
    }
    expected_stream = object()

    class StrictEvent:
        def __init__(self, *, enable_timing=False):
            assert enable_timing is True
            self.recorded_stream = None

        def record(self, stream=None):
            assert stream is expected_stream
            self.recorded_stream = stream

        def elapsed_time(self, end_event):
            assert isinstance(end_event, StrictEvent)
            assert end_event.recorded_stream is expected_stream
            return 12.5

    captured = {}
    monkeypatch.setattr(formal_module, '_ensure_strict_cuda', lambda device: torch.device('cuda:0'))
    monkeypatch.setattr(formal_module.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(formal_module.torch.cuda, 'reset_peak_memory_stats', lambda device: None)
    monkeypatch.setattr(formal_module.torch.cuda, 'current_stream', lambda device: expected_stream)
    monkeypatch.setattr(formal_module.torch.cuda, 'Event', StrictEvent)
    monkeypatch.setattr(formal_module.torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(formal_module.torch.cuda, 'max_memory_allocated', lambda device: 11)
    monkeypatch.setattr(formal_module.torch.cuda, 'max_memory_reserved', lambda device: 22)
    monkeypatch.setattr(formal_module, '_load_runtime', lambda *args, **kwargs: runtime)
    monkeypatch.setattr(formal_module, 'test_molecules', lambda *args, **kwargs: object())
    monkeypatch.setattr(formal_module, 'encode_test_scores', lambda *args, **kwargs: result)
    monkeypatch.setattr(formal_module, '_binding_fingerprints', lambda *args, **kwargs: binding)
    monkeypatch.setattr(formal_module, 'prediction_conditions', lambda *args, **kwargs: [{}])
    monkeypatch.setattr(formal_module, 'records_from_scores', lambda *args, **kwargs: [{}])

    def capture_writer(*args, **kwargs):
        captured.update(kwargs)
        return {'state': 'complete_prediction_snapshot', 'runtime': kwargs['runtime']}

    monkeypatch.setattr(formal_module, 'write_prediction_artifacts', capture_writer)
    receipt = formal_module.run_formal_prediction(
        tmp_path / 'checkpoint.pth', tmp_path / 'input', tmp_path / 'manifest.json',
        tmp_path / 'freeze.json', tmp_path / 'snapshot', device='cuda:0', params_path=tmp_path / 'params.yaml')
    assert receipt['state'] == 'complete_prediction_snapshot'
    assert captured['runtime']['forward_cuda_seconds'] == pytest.approx(.0125)
    assert captured['runtime']['cuda_peak_memory_allocated'] == 11
    assert captured['runtime']['cuda_peak_memory_reserved'] == 22
