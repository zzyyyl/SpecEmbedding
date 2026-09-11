import copy
import json

import numpy as np
import pytest
import torch

import train_align as entry
from SpecEmbedding.config import ConfigObject, config
from SpecEmbedding.data.datasets_pretrain_full import FullSpectrumPairDataset
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.trainer.trainer_spectrum_full import train_spectrum_pretraining
from SpecEmbedding.utils import spectrum_pretraining as pretrain
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.spectrum_pretraining import audit_spectrum_pretraining, validate_initialization_selection
from tests.test_candidate_alignment import key, pinned_synthetic_candidate_input
from tests.test_clean_spectrum_pretraining import model_settings, synthetic_inputs, training_settings


def test_real_pretrain_to_candidate_training_preserves_non_spectral_initialization_and_joint_schedule(tmp_path, monkeypatch):
    candidate, candidate_settings, candidate_receipt, _ = pinned_synthetic_candidate_input(monkeypatch, tmp_path)
    dataset = FullSpectrumPairDataset(data=candidate.base._data, keys=sorted(candidate.base._keys),
        raw_identities=[key(s) for s in ('CCO', 'CC', 'CCO')], raw_smiles=['CCO', 'CC', 'CCO'],
        expected_queries=3, forbidden_identities=['held-out'], seed=42, augment_config=candidate.base.augment_config)
    pretraining, inputs, bundle = training_settings(), synthetic_inputs(dataset), tmp_path / 'spectrum_pretraining'
    train_spectrum_pretraining(dataset, settings=pretraining, spectrum_config=model_settings(),
                              inputs=inputs, output=bundle, device='cpu')
    audit_spectrum_pretraining(bundle, dataset, inputs, settings=pretraining,
                               spectrum_config=model_settings(), require_formal=False)
    pretrained = torch.load(bundle / 'model.pth', weights_only=True)
    base_config = copy.deepcopy(config.to_dict())
    base_config['clean_spectrum_pretraining'] = pretraining
    base_config['data']['tokenizer'] = inputs['tokenizer_config']
    base_config['model'] = {'spec_encoder': model_settings(),
        'mol_encoder': {'emb_dim': 8, 'n_layers': 2, 'dropout_rate': 0., 'size_feature_dim': 4,
                        'norm_type': 'layernorm', 'norm_eps': 1e-5, 'graph_policy': 'rdkit_sanitized'},
        'align': {'final_dim': 8, 'dropout_rate': .2, 'tau': .07}}
    base_config['augmentation'] = dict(candidate.base.augment_config)
    base_config['train']['align'].update(batching='mass_blocks', mass_block_size=1, batch_size=2,
        lr=1e-4, epochs_stage2=2, num_workers=0, patience=5, metric_for_best='validation_top1_then_mrr',
        candidate_supervision=candidate_settings)
    snapshots = []
    class RecordingTrainer(CandidateTrainerAlign):
        def fit(self, epochs, optimizer, scheduler=None, stage_name='Stage', patience=5):
            snapshots.append({'stage': stage_name, 'epochs': epochs, 'tmax': scheduler.T_max,
                'lrs': [group['lr'] for group in optimizer.param_groups],
                'weights': {key: value.detach().clone() for key, value in self.model.state_dict().items()},
                'torch_rng': torch.get_rng_state().clone(), 'numpy_rng': np.random.get_state(),
                'trainable': all(p.requires_grad for p in self.model.parameters())})
            return super().fit(epochs, optimizer, scheduler=scheduler, stage_name=stage_name, patience=patience)
    monkeypatch.setattr(entry, 'CandidateTrainerAlign', RecordingTrainer)
    def validator(*args):
        return {'top1': .5, 'top5': 1., 'top10': 1., 'top20': 1., 'mrr': .75}
    selections = []
    for initialize in (False, True):
        settings = copy.deepcopy(base_config)
        if initialize:
            settings['train']['align']['spectrum_initialization'] = 'clean_pretraining_v1'
        monkeypatch.setattr(entry, 'config', ConfigObject(settings))
        metadata = {'seed': 42, 'exclude_val_query_indices': [],
            'fulltrain_audit': {'dataset_manifest_sha256': inputs['dataset_manifest_sha256'],
                'input_outputs': inputs['input_outputs'], 'expected_epoch_counts': {'train': 3, 'val': 3}}}
        output = tmp_path / ('initialized' if initialize else 'random')
        entry.set_seed(42)
        entry.train_align(candidate.base._data, sorted(candidate.base._keys), candidate.base._data,
            sorted(candidate.base._keys), None, batch_size=2, lr=1e-4, save_dir=output, device='cpu', seed=42,
            formal_fulltrain=True, retrieval_validator=validator, training_candidates=candidate.candidates,
            candidate_input_receipt=candidate_receipt, selection_metadata=metadata,
            spectrum_initialization=bundle if initialize else None)
        selections.append(json.loads((output / 'alignment_selection.json').read_text()))
    assert len(snapshots) == 2 and all(s['stage'] == 'stage2' and s['epochs'] == s['tmax'] == 2 for s in snapshots)
    assert all(s['lrs'] == [1e-4] * 5 and s['trainable'] for s in snapshots)
    assert torch.equal(snapshots[0]['torch_rng'], snapshots[1]['torch_rng'])
    assert np.array_equal(snapshots[0]['numpy_rng'][1], snapshots[1]['numpy_rng'][1])
    for name, value in snapshots[0]['weights'].items():
        if not name.startswith('spec_encoder.'):
            assert torch.equal(value, snapshots[1]['weights'][name])
    for name, value in pretrained.items():
        assert torch.equal(value, snapshots[1]['weights']['spec_encoder.' + name])
    assert selections[0].get('spectrum_initialization') is None
    observed = validate_initialization_selection(selections[1], require_formal=False)
    assert observed == selections[1]['spectrum_initialization'] and not observed['formal_training']
    assert len(selections[1]['fulltrain_audit']['epochs']) == 2
    assert all(row['train'] == row['val'] == 3 for row in selections[1]['fulltrain_audit']['epochs'])
    final = torch.load(tmp_path / 'initialized' / 'best_model_stage2.pth', weights_only=True)
    assert any(not torch.equal(value, final['spec_encoder.' + name]) for name, value in pretrained.items())

    # Exercise the completion provenance with real CPU-trained tensors and audit
    # files. The production boundary must reject this synthetic scope first.
    complete = json.loads((bundle / 'training_complete.json').read_text())
    path = tmp_path / 'input_check.json'
    path.write_text(json.dumps(inputs))
    plan = {'directory': str(bundle), 'inputs': inputs, 'settings': pretraining,
        'spectrum_config': complete['spectrum_config'], 'input_file': {'path': str(path), 'sha256': sha256_file(path)}}
    manifest = {'spectrum_pretraining': plan, 'runtime_config': settings, 'device': 'cpu',
        'inputs': {'spectrum_pretraining_inputs': plan['input_file']}}
    status = {'stages': [{'name': name, 'state': 'complete'} for name in ('import_v15', 'import_validation',
        'spectrum_pretraining', 'audit_spectrum_pretraining', 'baseline_validation', 'alignment42')]}
    status['stages'][2]['audit'] = {key: complete[key] for key in ('state', 'checkpoint_sha256', 'selected_epoch')}
    status['stages'][3]['audit'] = observed
    with pytest.raises(ValueError, match='Synthetic'):
        pretrain.audit_optimization_pretraining(tmp_path, manifest, selections[1], status)
    original_reader = pretrain.read_pretraining_bundle
    def synthetic_reader(*args, **kwargs):
        return original_reader(*args, **{**kwargs, 'require_formal': False})
    monkeypatch.setattr(pretrain, 'read_pretraining_bundle', synthetic_reader)
    receipt, artifacts = pretrain.audit_optimization_pretraining(tmp_path, manifest, selections[1], status)
    assert receipt == observed and all(sha256_file(path) == digest for path, digest in artifacts.items())
    bad_status = copy.deepcopy(status)
    bad_status['stages'][3]['audit'] = {}
    with pytest.raises(ValueError, match='preceding audited stage'):
        pretrain.audit_optimization_pretraining(tmp_path, manifest, selections[1], bad_status)
    with pytest.raises(ValueError, match='GPU completion'):
        pretrain.audit_optimization_pretraining(tmp_path, {**manifest, 'device': 'cuda:0'}, selections[1], status)
