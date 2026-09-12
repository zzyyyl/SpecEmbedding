"""Provenance and strict loading for full-query, same-architecture pretraining."""

import copy
import hashlib
import inspect
import json
import math
import pickle
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from SpecEmbedding.data.datasets_pretrain_full import FullSpectrumPairDataset
from SpecEmbedding.data.tokenizer import Tokenizer
from SpecEmbedding.models import SiameseModel
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import verify_dataset

PAIRING = 'full_raw_anchor_augmentation_or_distinct_2d_replicate_v1'


def pretraining_versions():
    return {name: version(name) for name in ('torch', 'numpy', 'rdkit', 'matchms')}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def expanded_spectrum_config(settings):
    """Record original constructor defaults explicitly; reject added variants."""
    parameters = inspect.signature(SiameseModel).parameters
    require(isinstance(settings, dict) and set(settings) <= set(parameters),
            'Clean pretraining supports only the unchanged SiameseModel')
    result = copy.deepcopy(settings)
    for name, parameter in parameters.items():
        if name not in result:
            require(parameter.default is not inspect.Parameter.empty, f'Missing spectrum setting: {name}')
            result[name] = parameter.default
    # Canonical JSON round-trip makes tuple defaults comparable with saved metadata.
    return json.loads(json.dumps(result, allow_nan=False))


def validate_pretraining_settings(settings):
    fields = {'seed', 'source_split', 'batch_size', 'n_views', 'epochs', 'lr', 'weight_decay',
              'gradient_clip_norm', 'loss', 'scheduler', 'warmup_fraction', 'checkpoint_selection',
              'shuffle', 'drop_last', 'num_workers', 'persistent_workers', 'gpu'}
    require(isinstance(settings, dict) and set(settings) == fields, 'Incomplete clean pretraining settings')
    for key, minimum in [('seed', 0), ('batch_size', 1), ('n_views', 2), ('epochs', 1), ('num_workers', 0)]:
        require(type(settings[key]) is int and settings[key] >= minimum, f'Invalid pretraining {key}')
    for key in ('lr', 'weight_decay', 'gradient_clip_norm', 'warmup_fraction'):
        value = settings[key]
        require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                f'Invalid pretraining {key}')
    require(settings['source_split'] == 'train' and settings['n_views'] == 2
            and settings['scheduler'] == 'cosine_with_warmup' and 0 < settings['warmup_fraction'] < 1
            and settings['checkpoint_selection'] == 'fixed_last_epoch'
            and settings['shuffle'] is True and settings['drop_last'] is False
            and settings['persistent_workers'] is False, 'Unsupported pretraining protocol')
    loss = settings['loss']
    require(isinstance(loss, dict) and set(loss) == {'temperature', 'base_temperature'}
            and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in loss.values()),
            'Invalid original SupCon loss settings')
    gpu = settings['gpu']
    require(isinstance(gpu, dict) and set(gpu) == {'min_free_mib', 'max_utilization', 'poll_seconds', 'hold_seconds'},
            'Incomplete pretraining GPU policy')
    require(type(gpu['min_free_mib']) is int and gpu['min_free_mib'] > 0
            and type(gpu['max_utilization']) is int and gpu['max_utilization'] == 100
            and all(type(gpu[k]) in (int, float) and math.isfinite(gpu[k]) and gpu[k] > 0
                    for k in ('poll_seconds', 'hold_seconds')), 'Invalid pretraining GPU policy')


def pretraining_inputs(directory, counts, exclusions, tokenizer_config, augmentation, seed):
    """Tokenize train only; held-out inputs are read solely for identity exclusion."""
    directory = Path(directory)
    report = verify_dataset(directory, counts, exclusions)
    manifest_sha = sha256_file(directory / 'dataset_manifest.json')
    splits = {}
    for split in ('train', 'val', 'test'):
        with (directory / f'{split}.pkl').open('rb') as handle:
            splits[split] = pickle.load(handle)
        require(len(splits[split]) == counts[split], 'Pretraining raw split count mismatch')
    forbidden = {s.get('identity_2d') for split in ('val', 'test') for s in splits[split]}
    require(all(isinstance(key, str) and len(key) == 14 for key in forbidden), 'Invalid held-out identity')
    raw = splits['train']
    identities, smiles = [s.get('identity_2d') for s in raw], [s.get('smiles') for s in raw]
    require(all(isinstance(key, str) and len(key) == 14 for key in identities), 'Invalid training identity')
    sequences = Tokenizer(**tokenizer_config).tokenize_sequence(raw)
    require(len(sequences) == counts['train'], 'Pretraining tokenization lost queries')
    data, tokens_digest, binding_digest = defaultdict(list), hashlib.sha256(), hashlib.sha256()
    for identity, smile, sequence in zip(identities, smiles, sequences, strict=True):
        require(sequence['smiles'] == smile, 'Pretraining token SMILES/order mismatch')
        binding_digest.update(json.dumps([identity, smile], ensure_ascii=False).encode() + b'\n')
        for name in ('mz', 'intensity', 'mask'):
            value = sequence[name]
            require(value.shape == (tokenizer_config['max_len'],) and np.isfinite(value).all(),
                    'Malformed or non-finite pretraining token')
            tokens_digest.update(value.tobytes())
        data[identity].append(sequence)
    dataset = FullSpectrumPairDataset(data=dict(data), keys=sorted(data), raw_identities=identities,
        raw_smiles=smiles, expected_queries=counts['train'], forbidden_identities=forbidden,
        seed=seed, augment_config=augmentation)
    require(sha256_file(directory / 'dataset_manifest.json') == manifest_sha
            and all(sha256_file(directory / name) == value['sha256'] for name, value in report['outputs'].items()),
            'Pretraining inputs changed while loading')
    provenance = {'dataset_version': '1.5', 'dataset_manifest_sha256': manifest_sha,
        'input_outputs': report['outputs'], 'split_counts': dict(counts), 'exclude_val_query_indices': list(exclusions),
        'tokenizer_config': copy.deepcopy(tokenizer_config), 'augmentation': copy.deepcopy(augmentation),
        'seed': seed, 'pairing': PAIRING, 'label_identity': '2D InChIKey connectivity', 'tokenized_splits': ['train'],
        'train_queries': len(dataset), 'train_identities': len(data), 'heldout_identity_overlap': 0,
        'singleton_queries': sum(len(values) == 1 for values in data.values()),
        'raw_order_binding_sha256': binding_digest.hexdigest(), 'raw_order_tokens_sha256': tokens_digest.hexdigest()}
    return dataset, provenance


def pretraining_source_files():
    root = Path(__file__).resolve().parents[2]
    names = ['SpecEmbedding/models.py', 'SpecEmbedding/loss.py',
             'SpecEmbedding/data/datasets.py', 'SpecEmbedding/data/datasets_pretrain_full.py',
             'SpecEmbedding/data/tokenizer.py', 'SpecEmbedding/utils/massspecgym_v15.py',
             'SpecEmbedding/utils/spectrum_pretraining.py', 'SpecEmbedding/trainer/trainer_spectrum_full.py',
             'train_spectrum_full.py']
    # Additional imported original model helpers are included by module path.
    import sys
    paths = {root / name for name in names if (root / name).is_file()}
    paths.update(Path(module.__file__).resolve() for name, module in list(sys.modules.items())
                 if (name == 'SpecEmbedding' or name.startswith('SpecEmbedding.')) and getattr(module, '__file__', None))
    require(all(p.is_relative_to(root) for p in paths), 'Pretraining imports escaped its fixed source root')
    return {str(p): sha256_file(p) for p in sorted(paths)}


def learning_rate_multiplier(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(0., .5 * (1. + math.cos(math.pi * progress)))


def tensor_state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode() + b'\n')
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def read_pretraining_bundle(directory, *, spectrum_config, tokenizer_config, dataset_manifest_sha256,
                            dataset_outputs, expected_counts, exclusions, expected_settings=None,
                            expected_augmentation=None, require_formal=True):
    """Require an independently audited bundle; CPU synthetic fixtures opt out explicitly."""
    directory = Path(directory).resolve()
    files = {name: directory / name for name in ('training_complete.json', 'audit.json', 'model.pth')}
    before = {name: sha256_file(path) for name, path in files.items()}
    complete = json.loads(files['training_complete.json'].read_text())
    audit = json.loads(files['audit.json'].read_text())
    settings, inputs = complete['settings'], complete['inputs']
    validate_pretraining_settings(settings)
    require(complete['state'] == 'training_complete_pending_audit' and audit['state'] == 'verified_spectrum_pretraining',
            'Spectrum pretraining has no completed independent audit')
    require(complete['runtime_versions'] == audit['runtime_versions'] == pretraining_versions(),
            'Pretraining runtime versions changed')
    require((not require_formal or complete['formal_training'] is True)
            and audit['formal_training'] == complete['formal_training'], 'Synthetic pretraining is not a formal initializer')
    if require_formal:
        require(complete['device'].startswith('cuda:') and inputs['split_counts'] == {'train': 194119, 'val': 19429, 'test': 17556},
                'Formal pretraining device or full dataset differs')
    require(complete['spectrum_config'] == expanded_spectrum_config(spectrum_config)
            and inputs['tokenizer_config'] == tokenizer_config
            and inputs['dataset_manifest_sha256'] == dataset_manifest_sha256
            and inputs['input_outputs'] == dataset_outputs
            and inputs['split_counts']['train'] == expected_counts['train']
            and inputs['split_counts']['val'] - len(exclusions) == expected_counts['val']
            and inputs['exclude_val_query_indices'] == exclusions
            and inputs['tokenized_splits'] == ['train'] and inputs['heldout_identity_overlap'] == 0
            and inputs['pairing'] == PAIRING and inputs['seed'] == settings['seed'] == 42,
            'Pretraining construction or input protocol differs from alignment')
    require(expected_settings is None or settings == expected_settings, 'Pretraining settings differ from the pinned plan')
    require(expected_augmentation is None or inputs['augmentation'] == expected_augmentation,
            'Pretraining augmentation differs from the pinned plan')
    require(complete['checkpoint_sha256'] == audit['checkpoint_sha256'] == before['model.pth']
            and audit['training_complete_sha256'] == before['training_complete.json']
            and audit['selected_epoch'] == complete['selected_epoch'] == settings['epochs']
            and audit['inputs'] == inputs and audit['settings'] == settings
            and audit['spectrum_config'] == complete['spectrum_config'], 'Pretraining checkpoint/audit binding mismatch')
    for path, digest in {**complete['source_sha256'], **audit['artifact_sha256']}.items():
        require(sha256_file(path) == digest, 'Pretraining source or audited artifact changed')
    state = torch.load(files['model.pth'], map_location='cpu', weights_only=True)
    require(isinstance(state, dict) and state and all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()),
            'Non-finite or malformed pretraining weights')
    require({name: sha256_file(path) for name, path in files.items()} == before, 'Pretraining bundle changed while reading')
    receipt = {'directory': str(directory), 'sha256': before, 'selected_epoch': complete['selected_epoch'],
               'settings': settings, 'spectrum_config': complete['spectrum_config'], 'inputs': inputs,
               'formal_training': complete['formal_training'], 'tensor_state_sha256': tensor_state_digest(state)}
    return state, receipt


def initialize_spectrum(model, directory, **protocol):
    """Copy only spectral tensors, without constructing another random model."""
    require(type(model) is SiameseModel, 'Clean pretraining only initializes the original spectrum tower')
    state, receipt = read_pretraining_bundle(directory, **protocol)
    model.load_state_dict(state, strict=True)
    require(tensor_state_digest(model.state_dict()) == receipt['tensor_state_sha256'], 'Loaded spectrum tensors differ')
    return receipt


def initialization_protocol(selection_metadata, model_config, tokenizer_config, settings, *, augmentation, require_formal=True):
    audit = selection_metadata['fulltrain_audit']
    return {'spectrum_config': model_config['spec_encoder'], 'tokenizer_config': tokenizer_config,
            'dataset_manifest_sha256': audit['dataset_manifest_sha256'], 'dataset_outputs': audit['input_outputs'],
            'expected_counts': audit['expected_epoch_counts'], 'exclusions': selection_metadata['exclude_val_query_indices'],
            'expected_settings': settings, 'expected_augmentation': augmentation, 'require_formal': require_formal}


def pretraining_plan(input_path, data_path, output_root, runtime_config):
    """Pin a completed CPU input check before any GPU stage is scheduled."""
    input_path = Path(input_path).resolve()
    before = sha256_file(input_path)
    inputs = json.loads(input_path.read_text())
    settings = runtime_config['clean_spectrum_pretraining']
    validate_pretraining_settings(settings)
    report_path = Path(data_path) / 'dataset_manifest.json'
    report = json.loads(report_path.read_text())
    require(inputs['dataset_manifest_sha256'] == sha256_file(report_path)
            and inputs['input_outputs'] == report['outputs']
            and inputs['split_counts'] == runtime_config['fulltrain']['expected_counts']
            and inputs['exclude_val_query_indices'] == runtime_config['fulltrain']['exclude_val_query_indices']
            and inputs['tokenizer_config'] == runtime_config['data']['tokenizer']
            and inputs['augmentation'] == runtime_config['augmentation']
            and inputs['seed'] == settings['seed'] == 42 and inputs['train_queries'] == inputs['split_counts']['train']
            and inputs['tokenized_splits'] == ['train'] and inputs['heldout_identity_overlap'] == 0
            and inputs['pairing'] == PAIRING, 'Pretraining CPU input check differs from the pinned run')
    require(sha256_file(input_path) == before, 'Pretraining CPU input check changed while reading')
    return {'directory': str(Path(output_root).resolve() / 'spectrum_pretraining'),
            'input_file': {'path': str(input_path), 'sha256': before}, 'inputs': inputs,
            'settings': settings, 'spectrum_config': expanded_spectrum_config(runtime_config['model']['spec_encoder'])}


def read_planned_pretraining(plan, runtime_config):
    inputs = plan['inputs']
    require(plan['settings'] == runtime_config['clean_spectrum_pretraining']
            and plan['spectrum_config'] == expanded_spectrum_config(runtime_config['model']['spec_encoder'])
            and sha256_file(plan['input_file']['path']) == plan['input_file']['sha256'], 'Pretraining plan changed')
    require(json.loads(Path(plan['input_file']['path']).read_text()) == inputs, 'Pretraining input plan changed')
    state, receipt = read_pretraining_bundle(plan['directory'], spectrum_config=runtime_config['model']['spec_encoder'],
        tokenizer_config=runtime_config['data']['tokenizer'], dataset_manifest_sha256=inputs['dataset_manifest_sha256'],
        dataset_outputs=inputs['input_outputs'], expected_counts={'train': inputs['split_counts']['train'],
            'val': inputs['split_counts']['val'] - len(inputs['exclude_val_query_indices'])},
        exclusions=inputs['exclude_val_query_indices'], expected_settings=plan['settings'],
        expected_augmentation=runtime_config['augmentation'])
    require(receipt['inputs'] == inputs, 'Audited pretraining inputs differ from the pinned CPU input check')
    return state, receipt


def prepared_pretraining_plan(plan, directory, runtime_config):
    """Explicit audited-weight reuse; never treat a failed downstream run as complete."""
    plan = {**plan, 'directory': str(Path(directory).resolve())}
    _, receipt = read_planned_pretraining(plan, runtime_config)
    return {**plan, 'prepared_bundle': receipt}


def audit_optimization_pretraining(run, manifest, selection, status):
    plan = manifest.get('spectrum_pretraining')
    configured = manifest['runtime_config']['train']['align'].get('spectrum_initialization')
    receipt = validate_initialization_selection(selection)
    if plan is None:
        require(configured is None and receipt is None, 'Missing pretraining plan in optimization manifest')
        return None, {}
    run = Path(run).resolve()
    prepared = plan.get('prepared_bundle')
    require(configured == 'clean_pretraining_v1'
            and manifest['inputs'].get('spectrum_pretraining_inputs') == plan['input_file'],
            'Optimization pretraining plan/path was not pinned')
    names = [stage['name'] for stage in status['stages']]
    expected_names = (['import_v15', 'import_validation', 'import_spectrum_pretraining', 'baseline_validation', 'alignment42']
                      if prepared is not None else ['import_v15', 'import_validation', 'spectrum_pretraining',
                                                    'audit_spectrum_pretraining', 'baseline_validation', 'alignment42'])
    require(names == expected_names and all(s['state'] == 'complete' for s in status['stages']),
            'Unexpected clean pretraining optimization stages')
    _, observed = read_planned_pretraining(plan, manifest['runtime_config'])
    require(receipt == observed and status['stages'][2 if prepared is not None else 3]['audit'] == observed,
            'Alignment initialization differs from its preceding audited stage')
    directory = Path(plan['directory'])
    complete = json.loads((directory / 'training_complete.json').read_text())
    audit = json.loads((directory / 'audit.json').read_text())
    if prepared is not None:
        require(prepared == observed and status['stages'][2]['source'] == str(directory)
                and status['stages'][2]['gpu'] is False and 'command' not in status['stages'][2]
                and 'gpu_selection' not in status['stages'][2], 'Prepared pretraining was not a read-only import')
        require(all(manifest['inputs'].get(f'prepared_pretraining_{name}') == {
            'path': str(directory / name), 'sha256': digest} for name, digest in observed['sha256'].items()),
            'Prepared pretraining files were not pinned before dispatch')
    else:
        require(directory == run / 'spectrum_pretraining' and complete['device'] == manifest['device']
            and status['stages'][2]['audit'] == {'state': complete['state'], 'checkpoint_sha256': complete['checkpoint_sha256'],
            'selected_epoch': complete['selected_epoch']}, 'Pretraining GPU completion differs from the audit')
        if complete['formal_training']:
            visible = (status['stages'][2]['gpu_selection']['uuid'] if 'gpu_pool' in manifest
                       else ','.join(status['gpu_uuid_order']))
            require(complete['cuda_visible_devices'] == visible, 'Pretraining GPU UUID binding differs from dispatch')
    files = {**complete['source_sha256'], **audit['artifact_sha256']}
    files.update({str(directory / name): digest for name, digest in observed['sha256'].items()})
    return observed, files


def validate_initialization_selection(selection, *, require_formal=True):
    snapshot = selection['config_snapshot']
    mode = snapshot.get('train', {}).get('align', {}).get('spectrum_initialization')
    receipt = selection.get('spectrum_initialization')
    require(mode in (None, 'clean_pretraining_v1'), 'Unknown spectrum initialization protocol')
    if mode is None:
        require(receipt is None, 'Unconfigured spectrum initialization receipt')
        return None
    require(isinstance(receipt, dict), 'Missing clean spectrum initialization provenance')
    _, observed = read_pretraining_bundle(receipt['directory'], **initialization_protocol(
        selection, selection['model_config'], snapshot['data']['tokenizer'], snapshot['clean_spectrum_pretraining'],
        augmentation=snapshot['augmentation'], require_formal=require_formal))
    require(receipt == observed, 'Spectrum initialization differs from its completed pretraining audit')
    return observed


def audit_spectrum_pretraining(directory, dataset, inputs, *, settings, spectrum_config, require_formal=True):
    """Replay every saved anchor/positive and learning rate before admitting weights."""
    directory = Path(directory).resolve()
    require(not (directory / 'failure.json').exists(), 'Failed pretraining cannot be audited as complete')
    complete_path = directory / 'training_complete.json'
    before = sha256_file(complete_path)
    complete = json.loads(complete_path.read_text())
    validate_pretraining_settings(settings)
    specification = expanded_spectrum_config(spectrum_config)
    require(complete['state'] == 'training_complete_pending_audit' and complete['settings'] == settings
            and complete['spectrum_config'] == specification and complete['inputs'] == inputs,
            'Pretraining completion differs from fresh inputs or pinned configuration')
    require(complete['runtime_versions'] == pretraining_versions(), 'Pretraining audit runtime versions differ')
    require(not require_formal or (complete['formal_training'] is True and complete['device'].startswith('cuda:')
            and inputs['split_counts'] == {'train': 194119, 'val': 19429, 'test': 17556}),
            'Synthetic pretraining is not a formal experiment')
    require(json.loads((directory / 'inputs.json').read_text()) == inputs
            and len(dataset) == inputs['train_queries'] == inputs['split_counts']['train']
            and dataset.seed == settings['seed'] == inputs['seed']
            and dataset.augment_config == inputs['augmentation'], 'Pretraining input snapshot mismatch')
    batch_size, epochs = settings['batch_size'], settings['epochs']
    steps_per_epoch = math.ceil(len(dataset) / batch_size)
    total_steps, warmup = steps_per_epoch * epochs, int(steps_per_epoch * epochs * settings['warmup_fraction'])
    require(complete['selected_epoch'] == epochs and complete['total_steps'] == total_steps
            and complete['warmup_steps'] == warmup, 'Pretraining ended before its fixed selection rule')
    expected_files = [f'resources/epoch{e:03d}.json' for e in range(1, epochs + 1)]
    require(complete['resources'] == expected_files, 'Incomplete pretraining resource/coverage trajectory')
    artifacts = {str(complete_path): before, str(directory / 'inputs.json'): sha256_file(directory / 'inputs.json'),
                 str(directory / 'train.log'): sha256_file(directory / 'train.log')}
    require(sorted(p.name for p in (directory / 'resources').glob('*.json')) == [Path(p).name for p in expected_files],
            'Unexpected pretraining epoch records')
    for epoch, name in enumerate(expected_files, 1):
        path = directory / name
        artifacts[str(path)] = sha256_file(path)
        row = json.loads(path.read_text())
        expected_sizes = [min(batch_size, len(dataset) - offset) for offset in range(0, len(dataset), batch_size)]
        require(row['epoch'] == epoch and row['train_queries'] == row['unique_queries'] == len(dataset)
                and row['views'] == 2 * len(dataset) and row['batch_sizes'] == expected_sizes
                and row['steps_completed'] == epoch * steps_per_epoch
                and row['device'] == complete['device'] and row['formal_training'] == complete['formal_training']
                and row['cuda_visible_devices'] == complete['cuda_visible_devices'],
                'Incomplete pretraining epoch or device/count mismatch')
        require(math.isfinite(row['train_loss_query_mean']) and math.isfinite(row['train_seconds'])
                and row['train_seconds'] > 0 and math.isclose(row['queries_per_second'], len(dataset) / row['train_seconds'])
                and row['cpu_main_process_lifetime_peak_rss_bytes'] > 0, 'Invalid pretraining resource/loss record')
        if complete['device'].startswith('cuda:'):
            require(0 < row['cuda_peak_allocated_bytes'] <= row['cuda_peak_reserved_bytes'], 'Invalid pretraining GPU memory')
        else:
            require(complete['device'] == 'cpu' and not complete['formal_training']
                    and row['cuda_peak_allocated_bytes'] is None and row['cuda_peak_reserved_bytes'] is None,
                    'Invalid synthetic pretraining scope')
        lrs = [settings['lr'] * learning_rate_multiplier(step, total_steps, warmup)
               for step in range((epoch - 1) * steps_per_epoch, epoch * steps_per_epoch)]
        require(len(row['learning_rates']) == len(lrs)
                and all(math.isclose(a, b, rel_tol=0, abs_tol=1e-15) for a, b in zip(row['learning_rates'], lrs, strict=True)),
                'Pretraining learning-rate trajectory differs from the plan')
        require(row['pairing_file'] == f'epoch{epoch:03d}.npy', 'Unexpected pretraining pairing path')
        path = directory / 'pairing' / row['pairing_file']
        artifacts[str(path)] = sha256_file(path)
        require(artifacts[str(path)] == row['pairing_sha256'], 'Pretraining pairing file changed')
        pairs = np.load(path, allow_pickle=False)
        require(pairs.dtype == np.int64 and pairs.shape == (len(dataset), 3), 'Malformed pretraining pairing trajectory')
        pairs = pairs[np.argsort(pairs[:, 0])]
        require(np.array_equal(pairs[:, 0], np.arange(len(dataset))), 'Pretraining did not visit each anchor exactly once')
        dataset.set_epoch(epoch)
        expected = np.asarray([dataset.pair_indices(i) for i in range(len(dataset))], dtype=np.int64)
        require(np.array_equal(pairs, expected), 'Pretraining pairing trajectory differs from full-query replay')
    checkpoint = directory / 'model.pth'
    artifacts[str(checkpoint)] = sha256_file(checkpoint)
    require(artifacts[str(checkpoint)] == complete['checkpoint_sha256'], 'Pretraining checkpoint changed')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    require(all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()), 'Non-finite pretraining checkpoint')
    with torch.random.fork_rng(devices=[]):
        restored = SiameseModel(**specification)
        restored.load_state_dict(state, strict=True)
    require(all(json.loads((directory / name).read_text())['parameter_count'] == sum(p.numel() for p in restored.parameters())
                for name in expected_files), 'Pretraining parameter-count mismatch')
    require(tensor_state_digest(state) != complete['initial_tensor_state_sha256'], 'Pretraining remained at initialization')
    require(all(sha256_file(path) == digest for path, digest in {**complete['source_sha256'], **artifacts}.items()),
            'Pretraining source or artifact changed during audit')
    audit = {'state': 'verified_spectrum_pretraining', 'formal_training': complete['formal_training'],
             'training_complete_sha256': before, 'checkpoint_sha256': artifacts[str(checkpoint)],
             'selected_epoch': epochs, 'settings': settings, 'spectrum_config': specification,
             'inputs': inputs, 'artifact_sha256': artifacts, 'runtime_versions': pretraining_versions()}
    write_json(directory / 'audit.json', audit)
    return audit
