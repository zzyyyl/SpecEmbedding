"""Formal, selection-frozen MassSpecGym test prediction and replay bindings.

This module owns the boundary between an already selected alignment checkpoint,
the complete grouped-test input caches, and the prediction snapshot.  It does
not select epochs, create candidates, or provide a CPU fallback for a formal
forward pass.
"""

import copy
import json
import os
import time
from importlib import import_module
from pathlib import Path

import torch
import yaml

from SpecEmbedding.utils.fingerprint_cache import fingerprint_provenance, load_fingerprint_cache
from SpecEmbedding.utils.formal_alignment import (
    fingerprint_input_bits,
    formal_model_type,
    load_formal_alignment,
)
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.graphormer_relations import GraphormerRelationCache, GraphormerRelationSettings
from SpecEmbedding.utils.grouped_retrieval_encoding import encode_test_scores, test_molecules
from SpecEmbedding.utils.grouped_retrieval_inputs import load_test_inputs
from SpecEmbedding.utils.grouped_retrieval_prediction import (
    _prepare_output_directory,
    audit_prediction_artifacts,
    evaluator_provenance,
    prediction_conditions,
    records_from_scores,
    write_prediction_artifacts,
)
from SpecEmbedding.utils.grouped_retrieval_query_binding import validate_test_query_binding
from SpecEmbedding.utils.molecule_graph_cache import graph_cache_provenance, load_graph_cache
from SpecEmbedding.utils.runtime import resolve_device

FREEZE_STATE = 'model_choices_frozen_before_test'
FORMAL_SCHEMA_VERSION = 1
_FORMAL_SOURCE_MODULES = (
    'SpecEmbedding.utils.formal_alignment',
    'SpecEmbedding.utils.simulation_subset',
    'SpecEmbedding.models',
    'SpecEmbedding.models_align',
    'SpecEmbedding.models_fingerprint',
    'SpecEmbedding.models_graph_fingerprint',
    'SpecEmbedding.models_precursor_delta',
    'SpecEmbedding.models_adduct',
    'SpecEmbedding.models_attention_pool',
    'SpecEmbedding.models_graph_context',
    'SpecEmbedding.models_graphormer',
    'SpecEmbedding.models_spectrum_aux',
    'SpecEmbedding.models_qk_norm',
    'SpecEmbedding.models_spectrum_conditioning',
    'SpecEmbedding.utils.spectrum_condition_metadata',
    'SpecEmbedding.utils.grouped_retrieval_query_binding',
    'SpecEmbedding.utils.graphormer_relations',
)

_GRAPHORMER_RELATION_FIELDS = {
    'backend', 'source_fingerprint', 'schema_version', 'cache_max_bytes',
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and not (set(value) - set('0123456789abcdef'))


def _required_sha(value, message):
    if not _valid_sha(value):
        raise ValueError(message)
    return value


def _path_from_record(value, parent):
    if isinstance(value, dict):
        path = value.get('path')
    else:
        path = value
    if not isinstance(path, str) or not path:
        raise ValueError('Selection-freeze decision file requires an explicit path')
    path = Path(path)
    return (path if path.is_absolute() else (Path(parent) / path)).resolve()


def _freeze_models(freeze):
    rows = freeze.get('models')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Selection freeze must list at least one allowed model')
    return rows


_LEGACY_FREEZE_FIELDS = {'state', 'test_used_for_selection', 'allowed_checkpoint_sha256',
                         'models', 'decision_file'}
_PROFILE_FREEZE_FIELDS = _LEGACY_FREEZE_FIELDS | {'schema_version', 'training_profile'}


def _load_simulation_profile(selection):
    """Load and source-verify the profile explicitly embedded in an A24 selection."""
    binding = selection.get('simulation_subset')
    if binding is None:
        return None
    required = {'manifest_path', 'manifest_sha256', 'original_validation_exclusions',
                'raw_query_indices', 'test_scope'}
    if not isinstance(binding, dict) or set(binding) != required:
        raise ValueError('Simulation profile selection binding is incomplete')
    if (not isinstance(binding['manifest_path'], str)
            or not isinstance(binding['manifest_sha256'], str)
            or len(binding['manifest_sha256']) != 64
            or set(binding['manifest_sha256']) - set('0123456789abcdef')):
        raise ValueError('Simulation profile selection path or SHA-256 is malformed')
    path = Path(binding['manifest_path']).resolve()
    if not path.is_file():
        raise ValueError(f'Simulation profile manifest does not exist: {path}')
    observed_sha = sha256_file(path)
    if binding['manifest_sha256'] != observed_sha:
        raise ValueError('Simulation profile manifest SHA-256 changed')
    from SpecEmbedding.utils.simulation_subset import validate_profile_manifest
    manifest = validate_profile_manifest(_read_json(path), require_sources=True)
    if (binding['original_validation_exclusions'] != manifest['original_validation_exclusions']
            or binding['raw_query_indices'] != manifest['raw_query_indices']
            or binding['test_scope'] != manifest['test_scope']):
        raise ValueError('Simulation profile selection binding differs from its manifest')
    return {'path': str(path), 'sha256': observed_sha, 'profile': manifest['profile'], 'manifest': manifest}


def validate_selection_freeze(path, *, checkpoint_sha256, selection_path, model_config=None):
    """Validate the explicit before-test checkpoint/model decision receipt."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f'Selection-freeze JSON does not exist: {path}')
    freeze_sha = sha256_file(path)
    freeze = _read_json(path)
    selection_path = Path(selection_path).resolve()
    if not selection_path.is_file():
        raise ValueError('Checkpoint alignment_selection.json is missing')
    selection_payload = _read_json(selection_path)
    if not isinstance(selection_payload, dict):
        raise ValueError('Checkpoint alignment_selection.json must contain an object')
    has_profile = selection_payload.get('simulation_subset') is not None
    profile_freeze = set(freeze) == _PROFILE_FREEZE_FIELDS and freeze.get('schema_version') == 2
    if set(freeze) == _LEGACY_FREEZE_FIELDS:
        if has_profile:
            raise ValueError('A24 checkpoint requires a profile-bound selection freeze')
    elif not profile_freeze:
        raise ValueError('Selection freeze schema is unknown or has unbound profile fields')
    elif not has_profile:
        raise ValueError('Profile-bound selection freeze requires an A24 checkpoint selection')
    if (freeze.get('state') != FREEZE_STATE or freeze.get('test_used_for_selection') is not False):
        raise ValueError('Selection freeze must state model_choices_frozen_before_test and test_used_for_selection=false')
    _required_sha(checkpoint_sha256, 'Checkpoint SHA-256 is required for selection freeze validation')
    allowed = freeze.get('allowed_checkpoint_sha256')
    if (not isinstance(allowed, list) or not allowed or any(not _valid_sha(item) for item in allowed)
            or len(allowed) != len(set(allowed)) or checkpoint_sha256 not in allowed):
        raise ValueError('Checkpoint SHA-256 is not in the selection-freeze allowlist')
    selection_sha = sha256_file(selection_path)
    profile_receipt = None
    if profile_freeze:
        profile_entry = freeze.get('training_profile')
        if not isinstance(profile_entry, dict) or set(profile_entry) != {'path', 'sha256', 'profile'}:
            raise ValueError('Profile-bound selection freeze requires a training_profile path and SHA-256')
        profile_path = _path_from_record(profile_entry, path.parent)
        if not profile_path.is_file():
            raise ValueError('Selection-freeze training profile is missing')
        profile = _load_simulation_profile(selection_payload)
        if (profile_path != Path(profile['path']) or profile_entry['sha256'] != profile['sha256']
                or profile_entry['profile'] != profile['profile']):
            raise ValueError('Selection-freeze profile binding differs from checkpoint selection')
        profile_receipt = {'path': profile['path'], 'sha256': profile['sha256'], 'profile': profile['profile']}
    model_rows = _freeze_models(freeze)
    allowed_set = set(allowed)
    row_set = set()
    matched = None
    for row in model_rows:
        if (not isinstance(row, dict)
                or set(row) - {'checkpoint_sha256', 'selection_file', 'model_type', 'model_id'}
                or 'selection_file' not in row):
            raise ValueError('Selection freeze contains an invalid model entry')
        row_sha = row.get('checkpoint_sha256')
        if not _valid_sha(row_sha) or row_sha not in allowed_set or row_sha in row_set:
            raise ValueError('Selection freeze model entry lacks the bound checkpoint/selection SHA-256')
        row_set.add(row_sha)
        selection_entry = row['selection_file']
        if not isinstance(selection_entry, dict) or set(selection_entry) != {'path', 'sha256'}:
            raise ValueError('Selection freeze model entry requires a selection_file path and SHA-256')
        row_selection_path = _path_from_record(selection_entry, path.parent)
        if not _valid_sha(selection_entry['sha256']) or not row_selection_path.is_file():
            raise ValueError('Selection freeze model selection file is missing or malformed')
        if sha256_file(row_selection_path) != selection_entry['sha256']:
            raise ValueError('Selection freeze model selection file SHA-256 changed')
        if row_sha == checkpoint_sha256:
            if row_selection_path != selection_path or selection_entry['sha256'] != selection_sha:
                raise ValueError('Selection freeze alignment_selection.json path or SHA-256 changed')
            matched = row
    if row_set != allowed_set:
        raise ValueError('Selection freeze allowlist and model entries differ')
    if matched is None:
        raise ValueError('Checkpoint is absent from the selection-freeze model list')
    if model_config is not None:
        kind = formal_model_type(model_config)
        declared = matched.get('model_type')
        if declared is not None and declared != kind:
            raise ValueError('Selection freeze model type differs from checkpoint construction')
    decision = freeze.get('decision_file')
    if not isinstance(decision, dict) or set(decision) != {'path', 'sha256'}:
        raise ValueError('Selection freeze requires an external decision_file path and SHA-256')
    decision_path = _path_from_record(decision, path.parent)
    if decision_path == path or not decision_path.is_file():
        raise ValueError('Selection decision file must be an existing external file')
    decision_sha = sha256_file(decision_path)
    if not _valid_sha(decision['sha256']) or decision_sha != decision['sha256']:
        raise ValueError('Selection decision file SHA-256 is missing or changed')
    decision_receipt = {'path': str(decision_path), 'sha256': decision_sha}
    receipt = {
        'path': str(path), 'sha256': freeze_sha, 'state': freeze['state'],
        'test_used_for_selection': False, 'checkpoint_sha256': checkpoint_sha256,
        'selection': {'path': str(selection_path), 'sha256': selection_sha},
        'decision': decision_receipt, 'model_count': len(model_rows),
    }
    if profile_receipt is not None:
        receipt.update(schema_version=2, training_profile=profile_receipt)
    return receipt, freeze


def formal_source_provenance():
    files = {}
    for name in _FORMAL_SOURCE_MODULES:
        module = import_module(name)
        path = Path(module.__file__).resolve()
        files[str(path)] = sha256_file(path)
    return {'source_sha256': files}


def load_retrieval_settings(params_path):
    """Load and fingerprint the pinned retrieval_validation settings."""
    params_path = Path(params_path).resolve()
    if not params_path.is_file():
        raise ValueError(f'Pinned params.yaml does not exist: {params_path}')
    source_sha = sha256_file(params_path)
    payload = yaml.safe_load(params_path.read_text(encoding='utf-8'))
    settings = payload.get('retrieval_validation') if isinstance(payload, dict) else None
    required = {'mol_batch_size', 'spec_batch_size', 'num_workers', 'top_k'}
    if not isinstance(settings, dict) or not required <= set(settings):
        raise ValueError('Pinned params.yaml lacks complete retrieval_validation settings')
    if any(type(settings[key]) is not int or settings[key] <= 0
           for key in ('mol_batch_size', 'spec_batch_size')):
        raise ValueError('Pinned retrieval_validation batch sizes must be positive integers')
    if type(settings['num_workers']) is not int or settings['num_workers'] < 0:
        raise ValueError('Pinned retrieval_validation num_workers must be a non-negative integer')
    if settings['top_k'] != [1, 5, 10, 20]:
        raise ValueError('Pinned retrieval_validation top_k differs from the grouped evaluator')
    return copy.deepcopy(settings), {'path': str(params_path), 'sha256': source_sha,
                                     'retrieval_validation': copy.deepcopy(settings)}


def _resolve_retrieval_settings(params_path, settings):
    pinned, receipt = load_retrieval_settings(params_path)
    if settings is not None and settings != pinned:
        raise ValueError('Formal prediction settings differ from the fingerprinted params.yaml')
    return pinned, receipt


def _graphormer_relation_runtime(model_config, retrieval_settings):
    """Build the relation cache only from an explicit, pinned evaluator block.

    The molecular model records the architectural bucket limits.  Backend,
    implementation fingerprint, schema and cache capacity belong to the
    evaluator/runtime contract and therefore must be present in the pinned
    ``retrieval_validation.graphormer_relations`` mapping.  This keeps an old
    GINE params file unchanged while preventing a Graphormer run from silently
    receiving the relation module's defaults.
    """
    if formal_model_type(model_config) != 'graphormer':
        return None, None, None
    raw = retrieval_settings.get('graphormer_relations')
    if not isinstance(raw, dict) or set(raw) != _GRAPHORMER_RELATION_FIELDS:
        raise ValueError(
            'Graphormer evaluator requires retrieval_validation.graphormer_relations '
            'with backend, source_fingerprint, schema_version and cache_max_bytes')
    if (not isinstance(raw['source_fingerprint'], str) or len(raw['source_fingerprint']) != 64
            or set(raw['source_fingerprint']) - set('0123456789abcdef')):
        raise ValueError('Graphormer relation source_fingerprint must be a lowercase SHA-256 digest')
    if (type(raw['cache_max_bytes']) is not int or raw['cache_max_bytes'] <= 0):
        raise ValueError('Graphormer relation cache_max_bytes must be a positive integer')
    graph_config = model_config['graphormer']
    relation_settings = GraphormerRelationSettings(
        max_distance=graph_config['max_distance'], max_degree=graph_config['max_degree'],
        max_hops=graph_config['max_hops'], backend=raw['backend'],
        source_fingerprint=raw['source_fingerprint'], schema_version=raw['schema_version'])
    relation_cache = GraphormerRelationCache(relation_settings, max_bytes=raw['cache_max_bytes'])
    if relation_cache.implementation_fingerprint != raw['source_fingerprint']:
        raise ValueError('Graphormer relation source_fingerprint differs from the loaded implementation')
    return relation_settings, relation_cache, {
        'settings': relation_settings.as_dict(),
        'cache_max_bytes': relation_cache.max_bytes,
        'implementation_fingerprint': relation_cache.implementation_fingerprint,
    }


def _selection_protocol(index, manifest, selection):
    audit = selection.get('fulltrain_audit')
    if not isinstance(audit, dict):
        raise ValueError('Formal checkpoint lacks its full-training audit')
    expected_epoch = audit.get('expected_epoch_counts')
    exclusions = selection.get('exclude_val_query_indices')
    official = manifest.get('split_counts')
    if (not isinstance(expected_epoch, dict) or set(expected_epoch) != {'train', 'val'}
            or any(type(value) is not int or value < 0 for value in expected_epoch.values())
            or not isinstance(exclusions, list) or any(type(value) is not int or value < 0 for value in exclusions)):
        raise ValueError('Formal checkpoint has incomplete training count/exclusion protocol')
    if (not isinstance(official, dict) or set(official) != {'train', 'val', 'test'}
            or any(type(value) is not int or value < 0 for value in official.values())
            or official['test'] != len(index['sequences'])):
        raise ValueError('Formal checkpoint counts differ from the official test/index protocol')

    simulation_profile = _load_simulation_profile(selection)
    if simulation_profile is None:
        fixed_exclusions = [7686, 7687, 7688, 8464, 8465, 8466]
        if exclusions != fixed_exclusions:
            raise ValueError('Formal checkpoint has incomplete full-training count/exclusion protocol')
        expected_counts = {'train': official['train'], 'val': official['val'] - len(fixed_exclusions)}
    else:
        profile = simulation_profile['manifest']
        source_manifest = profile.get('source_inventory', {}).get('dataset_manifest', {})
        test_scope = profile.get('test_scope', {})
        expected_counts = {
            'train': profile['eligible_counts']['train'], 'val': profile['eligible_counts']['val']}
        if (source_manifest.get('sha256') != index['dataset_manifest_sha256']
                or profile['split_counts'] != official
                or test_scope.get('full_test_evaluator_required') is not True
                or test_scope.get('full_official_test_raw_query_count') != len(index['sequences'])
                or profile['eligible_counts'].get('test_simulation') != 9954
                or selection.get('exclude_val_query_indices') != []):
            raise ValueError('Simulation profile is not bound to the complete official test protocol')
    if expected_epoch != expected_counts:
        raise ValueError('Formal checkpoint counts differ from the official training protocol')
    return {'dataset_outputs': index['dataset_outputs'],
            'dataset_manifest_sha256': index['dataset_manifest_sha256'],
            'tokenizer_config': index['tokenizer_config'],
            'expected_counts': expected_counts, 'exclusions': exclusions,
            'simulation_profile': simulation_profile}


def _cache_receipt_on_disk(receipt, *, dataset_manifest_sha256):
    if not isinstance(receipt, dict) or not all(key in receipt for key in ('directory', 'manifest_sha256', 'audit_sha256', 'provenance')):
        raise ValueError('Formal checkpoint cache receipt is incomplete')
    root = Path(receipt['directory']).resolve()
    if (sha256_file(root / 'manifest.json') != receipt['manifest_sha256']
            or sha256_file(root / 'audit.json') != receipt['audit_sha256']):
        raise ValueError('Formal checkpoint cache receipt changed on disk')
    manifest = _read_json(root / 'manifest.json')
    audit = _read_json(root / 'audit.json')
    if (manifest.get('provenance') != receipt['provenance'] or audit.get('provenance') != receipt['provenance']
            or receipt['provenance'].get('dataset_manifest_sha256') != dataset_manifest_sha256):
        raise ValueError('Formal checkpoint cache provenance differs from the shared dataset')
    return receipt['provenance']


def _selected_fingerprint_options(selection, model_config, *, dataset_manifest_sha256):
    training = selection.get('training_fingerprint_cache')
    validation = selection.get('validation_fingerprint_cache')
    train_provenance = _cache_receipt_on_disk(training, dataset_manifest_sha256=dataset_manifest_sha256)
    val_provenance = _cache_receipt_on_disk(validation, dataset_manifest_sha256=dataset_manifest_sha256)
    if train_provenance['options'] != val_provenance['options']:
        raise ValueError('Formal checkpoint training/validation fingerprint options differ')
    bits = fingerprint_input_bits(model_config)
    options = train_provenance['options']
    if options.get('bits') != bits or options.get('graph_policy') != 'rdkit_sanitized':
        raise ValueError('Formal checkpoint fingerprint options differ from model construction')
    return copy.deepcopy(options)


def _load_fixed_caches(index, index_path, model_config, selection, *, graph_cache=None, fingerprint_cache=None):
    kind = formal_model_type(model_config)
    index_sha = sha256_file(index_path)
    dataset_sha = index['dataset_manifest_sha256']
    graph, graph_receipt = None, None
    bits, fp, fp_receipt = None, None, None
    if kind in ('gine', 'graphormer') and fingerprint_cache is not None:
        raise ValueError(f'{kind} formal prediction cannot receive a fingerprint cache')
    if kind == 'fingerprint' and graph_cache is not None:
        raise ValueError('Fingerprint formal prediction cannot receive a graph cache')
    if kind in ('gine', 'gine_fingerprint', 'graphormer'):
        if graph_cache is None:
            raise ValueError(f'Formal {kind} prediction requires an audited graph cache')
        provenance = graph_cache_provenance(index['mol_smiles'], index_sha256=index_sha,
                                            dataset_manifest_sha256=dataset_sha)
        graph, graph_receipt = load_graph_cache(index['mol_smiles'], graph_cache, provenance)
    if kind in ('fingerprint', 'gine_fingerprint'):
        if fingerprint_cache is None:
            raise ValueError('Formal fingerprint prediction requires an audited fingerprint cache')
        root = Path(fingerprint_cache).resolve()
        manifest = _read_json(root / 'manifest.json')
        source = manifest.get('provenance')
        if not isinstance(source, dict) or 'options' not in source:
            raise ValueError('Fingerprint cache lacks an auditable options/provenance binding')
        expected_options = _selected_fingerprint_options(
            selection, model_config, dataset_manifest_sha256=dataset_sha)
        bits = expected_options['bits']
        if source['options'] != expected_options:
            raise ValueError('Test fingerprint cache options differ from the selected checkpoint inputs')
        expected = fingerprint_provenance(
            index['mol_smiles'], index_sha256=index_sha, dataset_manifest_sha256=dataset_sha,
            radius=source['options']['radius'], bits=bits)
        if source != expected:
            raise ValueError('Fingerprint cache provenance differs from the fixed index/checkpoint')
        fp, fp_receipt = load_fingerprint_cache(index['mol_smiles'], root, expected)
    return {'graph': graph, 'graph_receipt': graph_receipt, 'fingerprint': fp,
            'fingerprint_receipt': fp_receipt}


def _cache_bindings(caches):
    result = {}
    for key in ('graph_receipt', 'fingerprint_receipt'):
        receipt = caches.get(key)
        if receipt is None:
            continue
        root = Path(receipt['directory']).resolve()
        observed = {
            'directory': str(root), 'manifest_sha256': sha256_file(root / 'manifest.json'),
            'audit_sha256': sha256_file(root / 'audit.json'),
        }
        files = receipt.get('files')
        if files is None and receipt.get('file') is not None:
            files = {'file': receipt['file']}
        if files is not None:
            observed['files'] = {}
            entries = files.items() if isinstance(files, dict) else [('file', files)]
            for name, entry in entries:
                path = root / entry['filename']
                observed['files'][name] = {'path': str(path), 'sha256': sha256_file(path)}
                if observed['files'][name]['sha256'] != entry['sha256']:
                    raise ValueError(f'Formal fixed cache changed during binding: {path}')
        result[key] = observed
    return result


def _binding_fingerprints(index_path, manifest_path, input_receipt, checkpoint, selection_path,
                          freeze_path, *, settings_receipt, caches, source, evaluator,
                          simulation_profile=None):
    index_path, manifest_path = Path(index_path), Path(manifest_path)
    receipt_path = index_path.parent / 'receipt.json'
    params_path = Path(settings_receipt['path']).resolve()
    params_sha = sha256_file(params_path)
    if params_sha != settings_receipt['sha256']:
        raise ValueError(f'Pinned params.yaml changed during formal prediction: {params_path}')
    freeze_path = Path(freeze_path).resolve()
    freeze_payload = _read_json(freeze_path)
    decision = freeze_payload.get('decision_file')
    if not isinstance(decision, dict) or set(decision) != {'path', 'sha256'}:
        raise ValueError('Selection freeze decision_file changed or is malformed')
    decision_path = _path_from_record(decision, freeze_path.parent)
    decision_sha = sha256_file(decision_path)
    if not _valid_sha(decision['sha256']) or decision_sha != decision['sha256']:
        raise ValueError('Selection decision file changed during formal prediction')
    source_hashes = {}
    for input_source, expected in input_receipt['input_sha256'].items():
        observed = sha256_file(input_source)
        if observed != expected:
            raise ValueError(f'Grouped test source changed during formal prediction: {input_source}')
        source_hashes[input_source] = observed
    result = {
        'index': {'path': str(index_path.resolve()), 'sha256': sha256_file(index_path)},
        'manifest': {'path': str(manifest_path.resolve()), 'sha256': sha256_file(manifest_path)},
        'input_receipt': {'path': str(receipt_path.resolve()), 'sha256': sha256_file(receipt_path)},
        'checkpoint': {'path': str(Path(checkpoint).resolve()), 'sha256': sha256_file(checkpoint)},
        'selection': {'path': str(Path(selection_path).resolve()), 'sha256': sha256_file(selection_path)},
        'freeze': {'path': str(Path(freeze_path).resolve()), 'sha256': sha256_file(freeze_path)},
        'decision': {'path': str(decision_path), 'sha256': decision_sha},
        'params': {**dict(settings_receipt), 'path': str(params_path), 'sha256': params_sha},
        'input_sources': source_hashes,
        'cache_sources': _cache_bindings(caches),
        'model_source': copy.deepcopy(source), 'evaluator': copy.deepcopy(evaluator),
    }
    if simulation_profile is not None:
        profile_path = Path(simulation_profile['path']).resolve()
        if (not profile_path.is_file()
                or sha256_file(profile_path) != simulation_profile['sha256']):
            raise ValueError('Simulation profile changed during formal prediction')
        from SpecEmbedding.utils.simulation_subset import validate_profile_manifest
        manifest = validate_profile_manifest(_read_json(profile_path), require_sources=True)
        if manifest['profile'] != simulation_profile['profile']:
            raise ValueError('Simulation profile identifier changed during formal prediction')
        result['simulation_profile'] = {
            'path': str(profile_path), 'sha256': simulation_profile['sha256'],
            'profile': simulation_profile['profile'],
        }
    return result


def _load_runtime(checkpoint, input_dir, manifest_path, freeze_path, *, device, index_path=None,
                  graph_cache=None, fingerprint_cache=None, params_path=None, settings=None):
    input_dir, manifest_path = Path(input_dir).resolve(), Path(manifest_path).resolve()
    if index_path is None:
        index_path = input_dir / 'index.pt'
    index_path = Path(index_path).resolve()
    if index_path != (input_dir / 'index.pt').resolve():
        raise ValueError('Formal input index must be the verified index.pt in its input directory')
    index, manifest, input_receipt = load_test_inputs(input_dir, manifest_path)
    validate_test_query_binding(index, manifest)
    settings, settings_receipt = _resolve_retrieval_settings(params_path, settings)
    source_before = formal_source_provenance()
    evaluator_before = evaluator_provenance()
    checkpoint = Path(checkpoint).resolve()
    selection_path = checkpoint.parent / 'alignment_selection.json'
    checkpoint_sha = sha256_file(checkpoint)
    selection = _read_json(selection_path)
    freeze_receipt, _ = validate_selection_freeze(
        freeze_path, checkpoint_sha256=checkpoint_sha, selection_path=selection_path,
        model_config=selection['model_config'])
    protocol = _selection_protocol(index, manifest, selection)
    model, selected, formal_receipt = load_formal_alignment(checkpoint, device, **protocol)
    if selected != selection:
        raise ValueError('Formal checkpoint selection changed during loading')
    caches = _load_fixed_caches(index, index_path, formal_receipt['model_config'], selection,
                                graph_cache=graph_cache, fingerprint_cache=fingerprint_cache)
    graphormer_settings, graphormer_cache, graphormer_binding = _graphormer_relation_runtime(
        formal_receipt['model_config'], settings)
    if graphormer_binding is not None and selection.get('graphormer_relations') != graphormer_binding:
        raise ValueError('Graphormer relation binding differs from the selected checkpoint')
    freeze_after, _ = validate_selection_freeze(
        freeze_path, checkpoint_sha256=checkpoint_sha, selection_path=selection_path,
        model_config=formal_receipt['model_config'])
    if freeze_after != freeze_receipt:
        raise ValueError('Selection freeze changed during formal model/input loading')
    source = formal_source_provenance()
    evaluator = evaluator_provenance()
    if source != source_before or evaluator != evaluator_before:
        raise ValueError('Formal model/evaluator source changed during model/input loading')
    binding = _binding_fingerprints(
        index_path, manifest_path, input_receipt, checkpoint, selection_path, freeze_path,
        settings_receipt=settings_receipt, caches=caches, source=source, evaluator=evaluator,
        simulation_profile=protocol.get('simulation_profile'))
    return {
        'model': model, 'model_config': copy.deepcopy(formal_receipt['model_config']),
        'model_kind': formal_receipt['model_type'], 'final_dim': formal_receipt['model_config']['align']['final_dim'],
        'checkpoint_sha256': checkpoint_sha, 'selection': selected, 'formal_receipt': formal_receipt,
        'freeze_receipt': freeze_receipt, 'index': index, 'manifest': manifest,
        'input_receipt': input_receipt, 'index_path': index_path, 'manifest_path': manifest_path,
        'caches': caches, 'binding': binding,
        'graphormer_settings': graphormer_settings, 'graphormer_cache': graphormer_cache,
        'graphormer_binding': graphormer_binding,
        'adduct_settings': formal_receipt['model_config']['spec_encoder'].get('adduct_conditioning'),
        'spectrum_conditioning': formal_receipt['model_config'].get('spectrum_conditioning'),
        'source': source, 'evaluator': evaluator,
        'simulation_profile': protocol.get('simulation_profile'),
        'settings': settings, 'settings_receipt': settings_receipt,
    }


def _ensure_strict_cuda(device):
    if os.environ.get('SPECEMBEDDING_REQUIRE_CUDA') != '1':
        raise RuntimeError('Formal prediction requires SPECEMBEDDING_REQUIRE_CUDA=1')
    if not isinstance(device, (str, torch.device)):
        raise RuntimeError('Formal prediction requires an explicit cuda:N device')
    requested = torch.device(device)
    if requested.type != 'cuda' or requested.index is None:
        raise RuntimeError('Formal prediction requires an explicit cuda:N device')
    resolved = resolve_device(requested)
    if resolved.type != 'cuda' or resolved.index is None:
        raise RuntimeError('Formal prediction cannot fall back to CPU')
    return resolved


def _write_failure(output, *, error, stage, model_forward_started, checkpoint=None,
                   input_dir=None, manifest_path=None, freeze_path=None, runtime=None,
                   output_claimed=False):
    output = Path(output)
    if not output_claimed:
        output = _prepare_output_directory(output)
    elif not output.is_dir():
        raise ValueError(f'Claimed prediction output is not a directory: {output}')
    payload = {
        'state': 'failed_before_model_forward' if not model_forward_started else 'failed_after_model_forward',
        'schema_version': FORMAL_SCHEMA_VERSION,
        'test_used_for_selection': False,
        'execution_error': {'stage': stage, 'type': type(error).__name__, 'message': str(error)},
        'model_forward_started': model_forward_started, 'runtime': runtime,
    }
    for name, value in (('checkpoint', checkpoint), ('input_dir', input_dir),
                        ('manifest', manifest_path), ('selection_freeze', freeze_path)):
        if value is not None:
            payload[name] = str(Path(value).resolve())
    receipt_name = 'receipt.json' if not (output / 'receipt.json').exists() else 'failure.json'
    with (output / receipt_name).open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    return payload


def preflight_formal_prediction(checkpoint, input_dir, manifest_path, selection_freeze, output, *,
                                params_path, settings=None, graph_cache=None, fingerprint_cache=None,
                                index_path=None):
    """CPU preflight: verify model construction and all fixed input bindings."""
    output = _prepare_output_directory(output)
    try:
        runtime = _load_runtime(
            checkpoint, input_dir, manifest_path, selection_freeze, device=torch.device('cpu'),
            index_path=index_path, graph_cache=graph_cache, fingerprint_cache=fingerprint_cache,
            params_path=params_path, settings=settings)
        after = _binding_fingerprints(
            runtime['index_path'], runtime['manifest_path'], runtime['input_receipt'], checkpoint,
            Path(checkpoint).resolve().parent / 'alignment_selection.json', selection_freeze,
            settings_receipt=runtime['settings_receipt'], caches=runtime['caches'],
            source=formal_source_provenance(), evaluator=evaluator_provenance(),
            simulation_profile=runtime.get('simulation_profile'))
        if after != runtime['binding']:
            raise ValueError('Formal preflight sources changed during verification')
    except Exception as exc:
        return _write_failure(output, error=exc, stage='preflight', model_forward_started=False,
                              checkpoint=checkpoint, input_dir=input_dir, manifest_path=manifest_path,
                              freeze_path=selection_freeze, output_claimed=True)
    payload = {
        'state': 'complete_formal_preflight', 'schema_version': FORMAL_SCHEMA_VERSION, 'split': 'test',
        'device': 'cpu',
        'candidate_type': runtime['index']['candidate_type'], 'queries': len(runtime['manifest']['queries']),
        'checkpoint_sha256': runtime['checkpoint_sha256'], 'model_type': runtime['model_kind'],
        'model_config': runtime['model_config'], 'formal_receipt': runtime['formal_receipt'],
        'simulation_profile': runtime.get('simulation_profile'),
        'graphormer_relations': runtime.get('graphormer_binding'),
        'selection_freeze': runtime['freeze_receipt'], 'input_receipt': runtime['input_receipt'],
        'binding': runtime['binding'], 'source': runtime['source'], 'evaluator': runtime['evaluator'],
        'cache_receipts': {key: value for key, value in runtime['caches'].items() if key.endswith('receipt')},
        'settings': runtime['settings'], 'settings_receipt': runtime['settings_receipt'],
        'test_used_for_selection': False,
    }
    try:
        with (output / 'receipt.json').open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    except Exception as exc:
        return _write_failure(output, error=exc, stage='preflight_receipt_write', model_forward_started=False,
                              checkpoint=checkpoint, input_dir=input_dir, manifest_path=manifest_path,
                              freeze_path=selection_freeze, output_claimed=True)
    return payload


def run_formal_prediction(checkpoint, input_dir, manifest_path, selection_freeze, output, *, device,
                          params_path, settings=None, graph_cache=None, fingerprint_cache=None, index_path=None):
    """Run exactly one explicitly authorized GPU prediction pass."""
    output = _prepare_output_directory(output)
    runtime = None
    result = None
    runtime_info = None
    try:
        device = _ensure_strict_cuda(device)
        runtime_info = {'device': str(device), 'settings': None, 'settings_receipt': None,
                        'model_load_seconds': None, 'forward_seconds': None,
                        'forward_cuda_seconds': None, 'cuda_peak_memory_allocated': None,
                        'cuda_peak_memory_reserved': None}
        model_load_started = time.monotonic()
        runtime = _load_runtime(
            checkpoint, input_dir, manifest_path, selection_freeze, device=device,
            index_path=index_path, graph_cache=graph_cache, fingerprint_cache=fingerprint_cache,
            params_path=params_path, settings=settings)
        runtime_info['model_load_seconds'] = time.monotonic() - model_load_started
        settings = runtime['settings']
        runtime_info['settings'] = copy.deepcopy(settings)
        runtime_info['settings_receipt'] = runtime['settings_receipt']
    except Exception as exc:
        return _write_failure(output, error=exc, stage='before_model_forward', model_forward_started=False,
                              checkpoint=checkpoint, input_dir=input_dir, manifest_path=manifest_path,
                              freeze_path=selection_freeze, runtime=runtime_info, output_claimed=True)
    try:
        model_forward_started = False
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        molecules = test_molecules(runtime['index'], runtime['model_kind'],
                                   graph_cache=runtime['caches']['graph'],
                                   fingerprint_cache=runtime['caches']['fingerprint'],
                                   graphormer_settings=runtime.get('graphormer_settings'),
                                   graphormer_cache=runtime.get('graphormer_cache'))
        cuda_event_started = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
        cuda_event_ended = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
        cuda_stream = torch.cuda.current_stream(device) if device.type == 'cuda' else None
        if cuda_event_started is not None:
            cuda_event_started.record(cuda_stream)
        model_forward_started = True
        result = encode_test_scores(
            runtime['model'], device, runtime['index'], settings, molecules=molecules,
            model_kind=runtime['model_kind'], final_dim=runtime['final_dim'], manifest=runtime['manifest'],
            adduct_settings=runtime['adduct_settings'],
            spectrum_conditioning=runtime.get('spectrum_conditioning'))
        if cuda_event_ended is not None:
            cuda_event_ended.record(cuda_stream)
            torch.cuda.synchronize(device)
            runtime_info['forward_cuda_seconds'] = float(cuda_event_started.elapsed_time(cuda_event_ended) / 1000.)
        runtime_info['forward_seconds'] = result.get('seconds')
        if device.type == 'cuda':
            runtime_info['cuda_peak_memory_allocated'] = int(torch.cuda.max_memory_allocated(device))
            runtime_info['cuda_peak_memory_reserved'] = int(torch.cuda.max_memory_reserved(device))
        current_binding = _binding_fingerprints(
            runtime['index_path'], runtime['manifest_path'], runtime['input_receipt'], checkpoint,
            Path(checkpoint).resolve().parent / 'alignment_selection.json', selection_freeze,
            settings_receipt=runtime['settings_receipt'], caches=runtime['caches'],
            source=formal_source_provenance(), evaluator=evaluator_provenance(),
            simulation_profile=runtime.get('simulation_profile'))
        if current_binding != runtime['binding']:
            binding_error = RuntimeError('Formal source, evaluator, or fixed cache binding changed during model prediction')
            result['execution_error'] = {'stage': 'post_forward_binding', 'type': type(binding_error).__name__,
                                         'message': str(binding_error)}
            conditions = prediction_conditions(
                runtime['manifest'], adduct_settings=runtime['adduct_settings'],
                spectrum_conditioning=runtime.get('spectrum_conditioning'))
            records = records_from_scores(
                result['scores'], result['candidate_predicted'], result['query_encoded'], result['failure_reasons'],
                runtime['index'], runtime['manifest'], checkpoint_sha256=runtime['checkpoint_sha256'],
                evaluator=runtime['evaluator'], conditions=conditions)
            model_receipt = {
                'model_type': runtime['model_kind'], 'model_config': runtime['model_config'],
                'formal_receipt': runtime['formal_receipt'], 'source': runtime['source'],
                'binding': copy.deepcopy(runtime['binding']),
                'graphormer_relations': runtime.get('graphormer_binding'),
                'cache_receipts': {key: value for key, value in runtime['caches'].items() if key.endswith('receipt')},
            }
            return write_prediction_artifacts(
                output, index=runtime['index'], manifest=runtime['manifest'], result=result, records=records,
                checkpoint_sha256=runtime['checkpoint_sha256'], input_receipt=runtime['input_receipt'],
                input_index_sha256=runtime['binding']['index']['sha256'],
                input_manifest_sha256=runtime['binding']['manifest']['sha256'],
                input_receipt_sha256=runtime['binding']['input_receipt']['sha256'],
                selection_receipt=runtime['freeze_receipt'], model_receipt=model_receipt,
                conditions=conditions, runtime=runtime_info,
                state_override='quarantined_post_forward_binding_change', output_claimed=True)
        conditions = prediction_conditions(
            runtime['manifest'], adduct_settings=runtime['adduct_settings'],
            spectrum_conditioning=runtime.get('spectrum_conditioning'))
        records = records_from_scores(
            result['scores'], result['candidate_predicted'], result['query_encoded'], result['failure_reasons'],
            runtime['index'], runtime['manifest'], checkpoint_sha256=runtime['checkpoint_sha256'],
            evaluator=runtime['evaluator'], conditions=conditions)
        model_receipt = {
            'model_type': runtime['model_kind'], 'model_config': runtime['model_config'],
            'formal_receipt': runtime['formal_receipt'], 'source': runtime['source'],
            'binding': copy.deepcopy(runtime['binding']),
            'graphormer_relations': runtime.get('graphormer_binding'),
            'cache_receipts': {key: value for key, value in runtime['caches'].items() if key.endswith('receipt')},
        }
        return write_prediction_artifacts(
            output, index=runtime['index'], manifest=runtime['manifest'], result=result, records=records,
            checkpoint_sha256=runtime['checkpoint_sha256'], input_receipt=runtime['input_receipt'],
            input_index_sha256=runtime['binding']['index']['sha256'],
            input_manifest_sha256=runtime['binding']['manifest']['sha256'],
            input_receipt_sha256=runtime['binding']['input_receipt']['sha256'],
            selection_receipt=runtime['freeze_receipt'], model_receipt=model_receipt, conditions=conditions,
            runtime=runtime_info, output_claimed=True)
    except Exception as exc:
        # A loader/forward/write error after the first forward must retain any
        # usable tensor rows already produced.  If the output is still empty,
        # write a failed snapshot; if writing itself left partial files, retain
        # those files and add a separate failure receipt without masking the
        # original exception.
        if result is not None and runtime is not None:
            try:
                if result.get('execution_error') is None:
                    result['execution_error'] = {
                        'stage': 'after_model_forward', 'type': type(exc).__name__, 'message': str(exc)}
                conditions = prediction_conditions(
                    runtime['manifest'], adduct_settings=runtime['adduct_settings'],
                    spectrum_conditioning=runtime.get('spectrum_conditioning'))
                records = records_from_scores(
                    result['scores'], result['candidate_predicted'], result['query_encoded'],
                    result['failure_reasons'], runtime['index'], runtime['manifest'],
                    checkpoint_sha256=runtime['checkpoint_sha256'], evaluator=runtime['evaluator'],
                    conditions=conditions)
                model_receipt = {
                    'model_type': runtime['model_kind'], 'model_config': runtime['model_config'],
                    'formal_receipt': runtime['formal_receipt'], 'source': runtime['source'],
                    'binding': copy.deepcopy(runtime['binding']),
                    'graphormer_relations': runtime.get('graphormer_binding'),
                    'cache_receipts': {key: value for key, value in runtime['caches'].items()
                                      if key.endswith('receipt')},
                }
                return write_prediction_artifacts(
                    output, index=runtime['index'], manifest=runtime['manifest'], result=result,
                    records=records, checkpoint_sha256=runtime['checkpoint_sha256'],
                    input_receipt=runtime['input_receipt'],
                    input_index_sha256=runtime['binding']['index']['sha256'],
                    input_manifest_sha256=runtime['binding']['manifest']['sha256'],
                    input_receipt_sha256=runtime['binding']['input_receipt']['sha256'],
                    selection_receipt=runtime['freeze_receipt'], model_receipt=model_receipt,
                    conditions=conditions, runtime=runtime_info,
                    state_override='failed_after_model_forward_snapshot', output_claimed=True)
            except Exception as snapshot_error:
                exc = RuntimeError(f'{type(exc).__name__}: {exc}; snapshot write failed: '
                                   f'{type(snapshot_error).__name__}: {snapshot_error}')
        return _write_failure(
            output, error=exc,
            stage='after_model_forward' if model_forward_started else 'after_model_load_before_model_forward',
            model_forward_started=model_forward_started,
            checkpoint=checkpoint, input_dir=input_dir, manifest_path=manifest_path,
            freeze_path=selection_freeze, runtime=runtime_info, output_claimed=True)


def audit_formal_prediction(prediction_dir, input_dir, manifest_path, output, *, index_path=None):
    """Convenience wrapper for the independent CPU snapshot replay."""
    return audit_prediction_artifacts(prediction_dir, input_dir, manifest_path, output, index_path=index_path)
