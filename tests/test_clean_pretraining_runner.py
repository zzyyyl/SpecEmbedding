import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_massspecgym_v15 as runner
from SpecEmbedding.config import config
from SpecEmbedding.utils import spectrum_pretraining as pretrain
from SpecEmbedding.utils.fulltrain import sha256_file
from tests.test_clean_spectrum_pretraining import model_settings, synthetic_inputs, training_settings
from tests.test_full_spectrum_pretraining import inputs as pair_inputs


def arguments(path):
    return SimpleNamespace(output_root=path, source_dir=path / 'sources', legacy_tsv=path / 'old.tsv',
        gpu=0, device='cuda:0', optimize_alignment=True, checkpoint_model_config=True,
        prepared_data=path / 'prepared', prepared_validation_index=path / 'index.pt',
        alignment_training_candidates=path / 'candidates.pkl', baseline_checkpoint=path / 'parent.pth',
        spectrum_pretraining_input=path / 'inputs.json')


def test_commands_pin_pretraining_and_audit_before_candidate_alignment(tmp_path):
    args = arguments(tmp_path)
    stages = runner.commands(args)
    assert [s['name'] for s in stages] == ['import_v15', 'import_validation', 'spectrum_pretraining',
        'audit_spectrum_pretraining', 'baseline_validation', 'alignment42']
    assert [s['gpu'] for s in stages] == [False, False, True, False, True, True]
    assert stages[2]['gpu_policy'] == config.clean_spectrum_pretraining.gpu.to_dict()
    assert all('gpu_policy' not in s for s in stages[3:])
    for s in stages[2:4]:
        command = s['command']
        assert command[command.index('--expected-inputs') + 1] == str(args.spectrum_pretraining_input)
    assert '--device' not in stages[3]['command']
    assert stages[5]['command'][-2:] == ['--spectrum-initialization', str(tmp_path / 'spectrum_pretraining')]
    assert '--candidate-training-input' in stages[5]['command']


@pytest.mark.parametrize('field,value', [('optimize_alignment', False), ('checkpoint_model_config', False),
    ('prepared_data', None), ('prepared_validation_index', None), ('alignment_training_candidates', None),
    ('molecule_input', 'fingerprint')])
def test_runner_rejects_incomplete_clean_pretraining_scope_before_any_gpu(tmp_path, monkeypatch, field, value):
    args = arguments(tmp_path)
    setattr(args, field, value)
    monkeypatch.setattr(runner, 'storage_receipt', lambda path: None)
    monkeypatch.setattr(runner, 'gpu_inventory', lambda: pytest.fail('GPU queried before scope check'))
    with pytest.raises(ValueError, match='complete prepared inputs'):
        runner.preflight(args)


def test_cpu_input_plan_and_loaded_bundle_must_bind_all_input_fields(tmp_path, monkeypatch):
    dataset = pretrain.FullSpectrumPairDataset(**pair_inputs())
    inputs = synthetic_inputs(dataset)
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'dataset_manifest.json').write_text(json.dumps({'outputs': inputs['input_outputs']}))
    inputs['dataset_manifest_sha256'] = sha256_file(data / 'dataset_manifest.json')
    path = tmp_path / 'inputs.json'
    path.write_text(json.dumps(inputs))
    settings = {'clean_spectrum_pretraining': training_settings(), 'model': {'spec_encoder': model_settings()},
        'data': {'tokenizer': inputs['tokenizer_config']}, 'augmentation': inputs['augmentation'],
        'fulltrain': {'expected_counts': inputs['split_counts'], 'exclude_val_query_indices': []}}
    plan = pretrain.pretraining_plan(path, data, tmp_path / 'run', settings)
    receipt = {'inputs': copy.deepcopy(inputs)}
    monkeypatch.setattr(pretrain, 'read_pretraining_bundle', lambda *a, **k: ({}, receipt))
    assert pretrain.read_planned_pretraining(plan, settings)[1] == receipt
    receipt['inputs']['raw_order_tokens_sha256'] = 'different tokens under the same raw data'
    with pytest.raises(ValueError, match='differ from the pinned CPU input'):
        pretrain.read_planned_pretraining(plan, settings)
    changed = copy.deepcopy(plan)
    changed['inputs']['augmentation']['prob'] = 0
    with pytest.raises(ValueError, match='input plan changed'):
        pretrain.read_planned_pretraining(changed, settings)
    path.write_text('{}')
    with pytest.raises(ValueError, match='plan changed'):
        pretrain.read_planned_pretraining(plan, settings)


@pytest.mark.parametrize('failure', ['gpu', 'wrong_device', 'audit', 'changed_after_audit'])
def test_pretraining_failure_prevents_later_gpu_stages_and_preserves_evidence(tmp_path, monkeypatch, failure):
    args = arguments(tmp_path)
    stages = runner.commands(args)[2:]
    manifest = {'runtime_config': config.to_dict(), 'stages': stages, 'spectrum_pretraining': {
        'inputs': {'pinned': True}, 'settings': {'epochs': 2}, 'spectrum_config': model_settings()}}
    monkeypatch.setattr(runner, 'preflight', lambda args: manifest)
    monkeypatch.setattr(runner, 'gpu_inventory', lambda: {0: 'GPU-a', 1: 'GPU-b'})
    calls, waits = [], []
    changed = False
    def wait(gpu, settings):
        nonlocal changed
        waits.append(settings.min_free_mib)
        if len(waits) == 2:
            changed = True
    monkeypatch.setattr(runner, 'wait_for_gpu', wait)
    def read_bundle(*args):
        if changed:
            raise ValueError('synthetic changed bundle')
        return {}, {'verified': True}
    monkeypatch.setattr(runner, 'read_planned_pretraining', read_bundle)
    def run(command, **kwargs):
        calls.append(command)
        if 'train_spectrum_full.py' not in str(command):
            pytest.fail('Later GPU command ran after pretraining failure')
        mode = command[command.index('--mode') + 1]
        env = kwargs['env']
        if mode == 'train':
            assert env['SPECEMBEDDING_REQUIRE_CUDA'] == '1' and env['CUDA_VISIBLE_DEVICES'] == 'GPU-a,GPU-b'
            if failure == 'gpu':
                raise RuntimeError('synthetic GPU failure')
            directory = tmp_path / 'spectrum_pretraining'
            directory.mkdir()
            (directory / 'model.pth').write_bytes(b'synthetic orchestration placeholder; not model weights')
            complete = {'state': 'training_complete_pending_audit', 'formal_training': True,
                'device': 'cuda:1' if failure == 'wrong_device' else args.device,
                'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES'],
                **manifest['spectrum_pretraining'], 'selected_epoch': 2,
                'checkpoint_sha256': sha256_file(directory / 'model.pth')}
            (directory / 'training_complete.json').write_text(json.dumps(complete))
        else:
            assert mode == 'audit' and env['CUDA_VISIBLE_DEVICES'] == ''
            assert env['SPECEMBEDDING_REQUIRE_CUDA'] == '0' and 'SPECEMBEDDING_EXPECTED_CUDA_DEVICE' not in env
            if failure == 'audit':
                raise RuntimeError('synthetic audit failure')
    monkeypatch.setattr(runner.subprocess, 'run', run)
    with pytest.raises((RuntimeError, ValueError), match='(synthetic|differs from preflight)'):
        runner.execute(args, manifest)
    status = json.loads((tmp_path / 'status.json').read_text())
    assert status['state'] == status['stages'][-1]['state'] == 'failed_or_interrupted'
    assert len(calls) == (1 if failure in ('gpu', 'wrong_device') else 2)
    assert waits == [config.clean_spectrum_pretraining.gpu.min_free_mib] + (
        [config.fulltrain.min_free_mib] if failure == 'changed_after_audit' else [])
    assert all(Path(p).exists() for p in [tmp_path / 'status.json', tmp_path / 'logs/spectrum_pretraining.log'])
    with pytest.raises(FileExistsError):
        runner.execute(args, manifest)


def test_completion_audit_does_not_admit_unconfigured_pretraining():
    manifest = {'runtime_config': {'train': {'align': {}}}}
    selection = {'config_snapshot': {}}
    assert pretrain.audit_optimization_pretraining('.', manifest, selection, {}) == (None, {})
    manifest['runtime_config']['train']['align']['spectrum_initialization'] = 'clean_pretraining_v1'
    with pytest.raises(ValueError, match='Missing pretraining plan'):
        pretrain.audit_optimization_pretraining('.', manifest, selection, {})


def test_prepared_bundle_commands_only_import_then_fresh_parent_and_alignment(tmp_path):
    args = arguments(tmp_path / 'new_run')
    args.prepared_spectrum_pretraining = tmp_path / 'old_run/spectrum_pretraining'
    stages = runner.commands(args)
    assert [s['name'] for s in stages] == ['import_v15', 'import_validation', 'import_spectrum_pretraining',
                                         'baseline_validation', 'alignment42']
    assert [s['gpu'] for s in stages] == [False, False, False, True, True]
    assert stages[2] == {'name': 'import_spectrum_pretraining', 'gpu': False,
                         'source': str(args.prepared_spectrum_pretraining)}
    assert stages[-1]['command'][-2:] == ['--spectrum-initialization', str(args.prepared_spectrum_pretraining)]
    assert not any('train_spectrum_full.py' in str(s) for s in stages)
    assert str(args.output_root / 'alignment42_topk256') in stages[-1]['command']


def test_prepared_bundle_requires_original_cpu_check_before_preflight(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    args.prepared_spectrum_pretraining = tmp_path / 'old_bundle'
    args.spectrum_pretraining_input = None
    monkeypatch.setattr(runner, 'storage_receipt', lambda path: None)
    monkeypatch.setattr(runner, 'gpu_inventory', lambda: pytest.fail('GPU should not be queried'))
    with pytest.raises(ValueError, match='original complete CPU input check'):
        runner.preflight(args)


def test_prepared_plan_is_read_only_and_keeps_original_input_binding(tmp_path, monkeypatch):
    plan = {'directory': str(tmp_path / 'new_run/spectrum_pretraining'), 'inputs': {'train': 'fixed'}}
    before = copy.deepcopy(plan)
    receipt = {'sha256': {'model.pth': 'fixed'}, 'directory': str(tmp_path / 'old_bundle')}
    calls = []
    def read(p, runtime):
        calls.append(copy.deepcopy(p))
        return {}, receipt
    monkeypatch.setattr(pretrain, 'read_planned_pretraining', read)
    prepared = pretrain.prepared_pretraining_plan(plan, tmp_path / 'old_bundle', {})
    assert plan == before and calls == [plan | {'directory': str(tmp_path / 'old_bundle')}]
    assert prepared['prepared_bundle'] == receipt
    assert not list(tmp_path.iterdir())


def test_import_binding_failure_stops_before_any_gpu_and_retains_status(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    args.prepared_spectrum_pretraining = tmp_path / 'old_bundle'
    stages = runner.commands(args)[2:]
    manifest = {'runtime_config': config.to_dict(), 'stages': stages,
                'spectrum_pretraining': {'prepared_bundle': {'sha256': {'model.pth': 'before'}}}}
    monkeypatch.setattr(runner, 'preflight', lambda args: manifest)
    monkeypatch.setattr(runner, 'gpu_inventory', lambda: {0: 'GPU-a', 1: 'GPU-b'})
    monkeypatch.setattr(runner, 'read_planned_pretraining', lambda *args: ({}, {'sha256': {'model.pth': 'changed'}}))
    monkeypatch.setattr(runner, 'wait_for_gpu', lambda *a: pytest.fail('GPU stage started with changed initialization'))
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **k: pytest.fail('Import must not launch training'))
    with pytest.raises(ValueError, match='changed before import'):
        runner.execute(args, manifest)
    status = json.loads((tmp_path / 'status.json').read_text())
    assert status['state'] == 'failed_or_interrupted'
    assert len(status['stages']) == 1 and status['stages'][0]['name'] == 'import_spectrum_pretraining'
    assert not (tmp_path / 'spectrum_pretraining').exists()


@pytest.mark.parametrize('damage', [None, 'path', 'hash', 'gpu', 'command', 'dispatch', 'selection', 'incomplete'])
def test_imported_pretraining_completion_audit_binds_source_not_fake_gpu_completion(tmp_path, monkeypatch, damage):
    directory = tmp_path / 'original_pretraining'
    directory.mkdir()
    (directory / 'training_complete.json').write_text(json.dumps({'source_sha256': {}}))
    (directory / 'audit.json').write_text(json.dumps({'artifact_sha256': {}}))
    observed = {'directory': str(directory), 'sha256': {'model.pth': 'original'}}
    plan = {'directory': str(directory), 'prepared_bundle': copy.deepcopy(observed),
            'input_file': {'path': 'original_input', 'sha256': 'original_input_sha'}}
    manifest = {'runtime_config': {'train': {'align': {'spectrum_initialization': 'clean_pretraining_v1'}}},
                'spectrum_pretraining': plan,
                'inputs': {'spectrum_pretraining_inputs': plan['input_file'],
                           'prepared_pretraining_model.pth': {'path': str(directory / 'model.pth'), 'sha256': 'original'}}}
    names = ['import_v15', 'import_validation', 'import_spectrum_pretraining', 'baseline_validation', 'alignment42']
    status = {'stages': [{'name': name, 'state': 'complete'} for name in names]}
    stage = status['stages'][2]
    stage.update(source=str(directory), gpu=False, audit=copy.deepcopy(observed))
    selected = copy.deepcopy(observed)
    if damage == 'path':
        stage['source'] = '/another_bundle'
    elif damage == 'hash':
        manifest['inputs']['prepared_pretraining_model.pth']['sha256'] = 'changed'
    elif damage == 'gpu':
        stage['gpu'] = True
    elif damage == 'command':
        stage['command'] = ['unexpected_training']
    elif damage == 'dispatch':
        stage['gpu_selection'] = {'uuid': 'invented'}
    elif damage == 'selection':
        selected['sha256']['model.pth'] = 'another_weight'
    elif damage == 'incomplete':
        stage['state'] = 'failed_or_interrupted'
    monkeypatch.setattr(pretrain, 'validate_initialization_selection', lambda selection: selected)
    monkeypatch.setattr(pretrain, 'read_planned_pretraining', lambda *args: ({}, observed))
    if damage is None:
        result, files = pretrain.audit_optimization_pretraining(tmp_path / 'new_run', manifest, {}, status)
        assert result == observed and files == {str(directory / 'model.pth'): 'original'}
    else:
        with pytest.raises(ValueError):
            pretrain.audit_optimization_pretraining(tmp_path / 'new_run', manifest, {}, status)
