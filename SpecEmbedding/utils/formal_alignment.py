"""Construct formal models from their own immutable checkpoint metadata."""

import copy
import json
from pathlib import Path

import torch
from rdkit import rdBase

from SpecEmbedding.loss_align import (
    resolve_inbatch_loss_binding,
    validate_inbatch_sigmoid_settings,
)
from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
from SpecEmbedding.models_fingerprint import FingerprintAlignmentModel
from SpecEmbedding.models_graph_fingerprint import GraphFingerprintAlignmentModel, validate_fingerprint_residual
from SpecEmbedding.models_graphormer import GraphormerAlignmentModel, normalize_graphormer_config
from SpecEmbedding.models_precursor_delta import SPEC_FIELDS, build_spectrum_encoder, validate_spectrum_config
from SpecEmbedding.models_spectrum_conditioning import validate_spectrum_conditioning
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.graphormer_execution import normalize_graphormer_execution
from SpecEmbedding.utils.spectrum_condition_metadata import (
    validate_selection_spectrum_conditions,
)

ALIGN_FIELDS = {'final_dim', 'dropout_rate', 'tau'}
GINE_FIELDS = {'emb_dim', 'n_layers', 'dropout_rate', 'size_feature_dim', 'norm_type', 'norm_eps', 'graph_policy'}
FINGERPRINT_FIELDS = {'input_bits', 'hidden_dim', 'emb_dim', 'dropout_rate', 'norm_eps', 'graph_policy'}
GRAPHORMER_PARENT_FIELDS = GINE_FIELDS


def formal_model_type(model_config):
    """A missing tag identifies the existing GINE metadata format, never a new tower."""
    if not isinstance(model_config, dict):
        raise ValueError('Incomplete formal model configuration')
    kind = model_config.get('type', 'gine')
    pairwise_spectrum = (
        isinstance(model_config.get('spec_encoder'), dict)
        and 'pairwise_attention' in model_config['spec_encoder']
    )
    if pairwise_spectrum:
        plain_fields = {'spec_encoder', 'mol_encoder', 'align'}
        if 'type' in model_config:
            plain_fields.add('type')
        if kind != 'gine' or set(model_config) != plain_fields:
            raise ValueError('Pairwise attention formal alignment requires the plain GINE model configuration')
    if kind not in ('gine', 'fingerprint', 'gine_fingerprint', 'graphormer'):
        raise ValueError('Unknown formal alignment model type')
    fields = {'spec_encoder', 'mol_encoder', 'align'}
    if 'type' in model_config:
        fields.add('type')
    if kind == 'gine_fingerprint':
        fields.add('fingerprint_residual')
    if kind == 'graphormer':
        fields.add('graphormer')
        if 'graphormer_execution' in model_config:
            if model_config['graphormer_execution'] is None:
                raise ValueError('Graphormer execution settings cannot be null when explicitly present')
            normalized_execution = normalize_graphormer_execution(model_config['graphormer_execution'])
            if normalized_execution != model_config['graphormer_execution']:
                raise ValueError('Graphormer execution settings are not canonical')
            if (not normalized_execution['enabled']
                    or normalized_execution['max_graphs'] != 128
                    or normalized_execution['max_padded_pairs'] != 1048576
                    or type(normalized_execution['activation_checkpoint']) is not bool
                    or normalized_execution['preserve_rng_state'] is not True):
                raise ValueError(
                    'Formal A33 Graphormer execution requires enabled chunking with '
                    'max_graphs=128, max_padded_pairs=1048576, a boolean '
                    'activation_checkpoint setting and preserve_rng_state=True'
                )
            fields.add('graphormer_execution')
        if set(model_config) != fields:
            raise ValueError('A33 Graphormer cannot combine optional alignment branches')
    if 'spectrum_auxiliary' in model_config:
        from SpecEmbedding.models_spectrum_aux import auxiliary_model_settings

        auxiliary_model_settings(model_config)
        fields.add('spectrum_auxiliary')
    if 'graph_global_context' in model_config:
        from SpecEmbedding.models_graph_context import validate_graph_context

        if kind not in ('gine', 'gine_fingerprint'):
            raise ValueError('Graph context formal alignment requires a GINE parent branch')
        validate_graph_context(model_config['graph_global_context'])
        fields.add('graph_global_context')
    if 'spectrum_conditioning' in model_config:
        validate_spectrum_conditioning(model_config['spectrum_conditioning'])
        fields.add('spectrum_conditioning')
    if 'inbatch_sigmoid' in model_config:
        if (kind != 'gine' or 'spectrum_auxiliary' in model_config
                or 'graph_global_context' in model_config
                or 'spectrum_conditioning' in model_config
                or 'adduct_conditioning' in model_config.get('spec_encoder', {})):
            raise ValueError('inbatch sigmoid is restricted to the plain GINE alignment path')
        validate_inbatch_sigmoid_settings(model_config['inbatch_sigmoid'])
        fields.add('inbatch_sigmoid')
    if set(model_config) != fields:
        raise ValueError('Incomplete formal model configuration')
    if kind == 'graphormer':
        if set(model_config['mol_encoder']) != GRAPHORMER_PARENT_FIELDS:
            raise ValueError('Graphormer must retain the complete A12 parent molecular configuration')
        if model_config['mol_encoder']['graph_policy'] != 'rdkit_sanitized':
            raise ValueError('Graphormer requires the rdkit_sanitized graph policy')
        normalized = normalize_graphormer_config(
            model_config['graphormer'], parent_mol_config=model_config['mol_encoder'])
        if normalized != model_config['graphormer']:
            raise ValueError('Graphormer configuration is not canonical or is incomplete')
        if normalized['hidden_dim'] != model_config['mol_encoder']['emb_dim']:
            raise ValueError('Graphormer width must match the A12 molecular embedding width')
        validate_spectrum_config(model_config['spec_encoder'])
        if set(model_config['spec_encoder']) != SPEC_FIELDS:
            raise ValueError('Graphormer A33 must retain the plain A12 spectrum encoder configuration')
        if set(model_config['align']) != ALIGN_FIELDS:
            raise ValueError('Incomplete Graphormer alignment fields')
        return kind
    if kind == 'gine_fingerprint':
        validate_fingerprint_residual(model_config['fingerprint_residual'])
    validate_spectrum_config(model_config['spec_encoder'])
    if 'adduct_conditioning' in model_config['spec_encoder'] and kind == 'fingerprint':
        raise ValueError('Adduct formal alignment supports the registered GINE parent branches')
    if 'spectrum_conditioning' in model_config:
        if (kind != 'gine' or 'adduct_conditioning' in model_config['spec_encoder']
                or 'graph_global_context' in model_config or 'spectrum_auxiliary' in model_config):
            raise ValueError('Global spectrum conditioning is restricted to the plain GINE alignment path')
    if (set(model_config['align']) != ALIGN_FIELDS
            or set(model_config['mol_encoder']) != (FINGERPRINT_FIELDS if kind == 'fingerprint' else GINE_FIELDS)
            or model_config['mol_encoder']['graph_policy'] != 'rdkit_sanitized'):
        raise ValueError('Incomplete formal model construction fields or graph policy')
    if 'graph_global_context' in model_config:
        molecule = model_config['mol_encoder']
        if type(molecule['n_layers']) is not int or molecule['n_layers'] < 2:
            raise ValueError('Graph context requires at least two local GINE layers')
    return kind


def fingerprint_input_bits(model_config):
    kind = formal_model_type(model_config)
    if kind in ('gine', 'graphormer'):
        return None
    return model_config['fingerprint_residual' if kind == 'gine_fingerprint' else 'mol_encoder']['input_bits']


def _require_selection_sha(value, name):
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in '0123456789abcdef' for char in value)):
        raise ValueError(f'Formal selection {name} must be a lowercase SHA-256 digest')


def _validate_parent_initialization_receipt(selection, training_config):
    settings = training_config.get('parent_initialization')
    enabled = isinstance(settings, dict) and settings.get('enabled') is True
    initialization = selection.get('initialization')
    parent_artifact = selection.get('parent_initialization')
    if not enabled:
        # Ordinary fresh/A23/A26/A29 selections also carry an ``initialization``
        # receipt.  Only the explicit parent-named receipt is continuation
        # metadata; legacy initialization is intentionally left to its own
        # validator below.
        if parent_artifact is not None:
            raise ValueError('Formal selection contains parent initialization metadata while it is disabled')
        return None
    if not isinstance(parent_artifact, dict) or not isinstance(initialization, dict) \
            or parent_artifact != initialization:
        raise ValueError('Formal selection lacks matching parent initialization receipts')
    artifact = parent_artifact
    required = {
        'path', 'sha256', 'state_dict_sha256', 'state_tensor_sha256', 'parameter_names',
        'parameter_names_sha256', 'parent_checkpoint_sha256', 'parent_selection_sha256',
        'optimizer_reset', 'scheduler_restored',
    }
    if not required.issubset(artifact):
        raise ValueError('Formal parent initialization receipt is incomplete')
    if (not isinstance(artifact['path'], str) or not Path(artifact['path']).is_absolute()
            or not isinstance(artifact['parameter_names'], list) or not artifact['parameter_names']
            or any(not isinstance(name, str) or not name for name in artifact['parameter_names'])
            or artifact['optimizer_reset'] is not True or artifact['scheduler_restored'] is not False):
        raise ValueError('Formal parent initialization receipt has invalid construction metadata')
    for name in ('sha256', 'state_dict_sha256', 'state_tensor_sha256', 'parameter_names_sha256',
                 'parent_checkpoint_sha256', 'parent_selection_sha256'):
        _require_selection_sha(artifact[name], f'parent_initialization.{name}')
    if settings.get('parent_checkpoint_sha256') != artifact['parent_checkpoint_sha256']:
        raise ValueError('Formal parent receipt differs from its configured checkpoint binding')
    if settings.get('parent_selection_sha256') != artifact['parent_selection_sha256']:
        raise ValueError('Formal parent receipt differs from its configured selection binding')
    return copy.deepcopy(artifact)


def _validate_teacher_binding_receipt(value, name):
    if not isinstance(value, dict):
        raise ValueError(f'Formal {name} teacher binding is missing')
    required = {
        'matrix_sha256', 'shape', 'dtype', 'raw_query_indices_sha256', 'candidate_indices_sha256',
        'source_positions_sha256', 'candidate_metadata_sha256', 'checkpoint_sha256', 'source_commit',
        'query_target_rows_sha256', 'query_binding_sha256',
    }
    if not required.issubset(value):
        raise ValueError(f'Formal {name} teacher binding is incomplete')
    shape = value['shape']
    if (not isinstance(shape, list) or len(shape) != 2 or any(type(item) is not int for item in shape)
            or shape[0] <= 0 or not 1 <= shape[1] <= 256 or value['dtype'] != 'torch.float32'
            or not isinstance(value['source_commit'], str) or not value['source_commit']):
        raise ValueError(f'Formal {name} teacher binding has invalid shape/dtype/source metadata')
    for field in (
            'matrix_sha256', 'raw_query_indices_sha256', 'candidate_indices_sha256',
            'source_positions_sha256', 'candidate_metadata_sha256', 'checkpoint_sha256',
            'query_target_rows_sha256', 'query_binding_sha256'):
        _require_selection_sha(value[field], f'{name}.{field}')
    if 'matrix_path' in value and (not isinstance(value['matrix_path'], str)
                                   or not Path(value['matrix_path']).is_absolute()):
        raise ValueError(f'Formal {name} teacher matrix path is invalid')
    if 'matrix_file_sha256' in value:
        _require_selection_sha(value['matrix_file_sha256'], f'{name}.matrix_file_sha256')
    return copy.deepcopy(value)


def _validate_teacher_source_chain(provenance, name, binding):
    if not isinstance(provenance, dict):
        raise ValueError(f'Formal {name} teacher source chain is missing')
    for artifact_name in ('checkpoint', 'selection', 'measurement'):
        item = provenance.get(artifact_name)
        if (not isinstance(item, dict) or not isinstance(item.get('path'), str)
                or not Path(item['path']).is_absolute()):
            raise ValueError(f'Formal {name} {artifact_name} source binding is incomplete')
        _require_selection_sha(item.get('sha256'), f'{name}.{artifact_name}.sha256')
    if provenance['checkpoint']['sha256'] != binding['checkpoint_sha256']:
        raise ValueError(f'Formal {name} checkpoint/source binding differs')
    if provenance.get('expected_checkpoint_sha256') != binding['checkpoint_sha256']:
        raise ValueError(f'Formal {name} expected checkpoint binding differs')
    if not isinstance(provenance.get('source_commit'), str) or not provenance['source_commit']:
        raise ValueError(f'Formal {name} source commit binding is missing')


def _validate_candidate_distillation_receipt(selection, training_config):
    settings = training_config.get('candidate_distillation')
    enabled = isinstance(settings, dict) and settings.get('enabled') is True
    artifact = selection.get('candidate_distillation')
    if not enabled:
        if artifact is not None:
            raise ValueError('Formal selection contains candidate distillation metadata while it is disabled')
        return None
    if not isinstance(artifact, dict) or artifact.get('tau') != 0.07 or artifact.get('temperature') != 2.0 \
            or artifact.get('coefficient') != 0.5:
        raise ValueError('Formal candidate distillation receipt has invalid fixed settings')
    if settings != {'enabled': True, 'tau': 0.07, 'temperature': 2.0, 'coefficient': 0.5}:
        raise ValueError('Formal candidate distillation configuration is not the fixed A32 recipe')
    a12 = _validate_teacher_binding_receipt(artifact.get('teacher_a12'), 'teacher_a12')
    a22 = _validate_teacher_binding_receipt(artifact.get('teacher_a22'), 'teacher_a22')
    for field in ('shape', 'raw_query_indices_sha256', 'candidate_indices_sha256', 'source_positions_sha256',
                  'candidate_metadata_sha256', 'query_target_rows_sha256', 'query_binding_sha256'):
        if a12[field] != a22[field]:
            raise ValueError(f'Formal teacher bindings disagree in {field}')
    if a12['checkpoint_sha256'] == a22['checkpoint_sha256']:
        raise ValueError('Formal candidate distillation teachers must be distinct checkpoints')
    provenance = artifact.get('provenance')
    if not isinstance(provenance, dict):
        raise ValueError('Formal candidate distillation source provenance is missing')
    for field in ('candidate_metadata_sha256', 'dataset_manifest_sha256', 'graph_manifest_sha256',
                  'query_binding_sha256', 'source_positions_sha256', 'manifest_sha256'):
        _require_selection_sha(provenance.get(field), f'candidate_distillation.provenance.{field}')
    if not isinstance(provenance.get('manifest_path'), str) or not Path(provenance['manifest_path']).is_absolute():
        raise ValueError('Formal candidate distillation manifest path is invalid')
    _validate_teacher_source_chain(provenance.get('teacher_a12'), 'teacher_a12', a12)
    _validate_teacher_source_chain(provenance.get('teacher_a22'), 'teacher_a22', a22)
    return copy.deepcopy(artifact)


def _validate_continuation_selection(selection):
    training_config = selection.get('training_config', {})
    if not isinstance(training_config, dict):
        raise ValueError('Formal selection training_config is incomplete')
    parent = _validate_parent_initialization_receipt(selection, training_config)
    distillation = _validate_candidate_distillation_receipt(selection, training_config)
    if parent is None and distillation is None:
        return None
    return {'parent_initialization': parent, 'candidate_distillation': distillation}


def build_formal_alignment(model_config):
    kind = formal_model_type(model_config)
    if kind == 'graphormer':
        parent = {key: copy.deepcopy(value) for key, value in model_config.items()
                  if key not in {'type', 'graphormer', 'graphormer_execution'}}
        return GraphormerAlignmentModel(
            parent_model_config=parent,
            graphormer_config=copy.deepcopy(model_config['graphormer']),
            graphormer_execution=copy.deepcopy(model_config.get('graphormer_execution')),
        )
    if 'spectrum_auxiliary' in model_config:
        from SpecEmbedding.models_spectrum_aux import attach_spectrum_auxiliary

        parent = {key: copy.deepcopy(value) for key, value in model_config.items() if key != 'spectrum_auxiliary'}
        return attach_spectrum_auxiliary(build_formal_alignment(parent), model_config['spectrum_auxiliary'])
    if 'graph_global_context' in model_config:
        from SpecEmbedding.models_graph_context import GraphGlobalContextAlignmentModel

        parent = {key: copy.deepcopy(value) for key, value in model_config.items() if key != 'graph_global_context'}
        return GraphGlobalContextAlignmentModel(parent_model_config=parent,
                                               context_config=model_config['graph_global_context'])
    molecule = {key: value for key, value in model_config['mol_encoder'].items() if key != 'graph_policy'}
    spec, align = model_config['spec_encoder'], model_config['align']
    if kind == 'fingerprint':
        return FingerprintAlignmentModel(spec_config=spec, molecule_config=molecule, alignment_config=align)
    if kind == 'gine_fingerprint':
        parent = {key: copy.deepcopy(value) for key, value in model_config.items() if key != 'fingerprint_residual'}
        parent['type'] = 'gine'
        return GraphFingerprintAlignmentModel(parent_model_config=parent,
                                               fingerprint_config=model_config['fingerprint_residual'])
    return SpecMolAlignModel(spec_encoder=build_spectrum_encoder(spec), mol_encoder=GINEEncoder(**molecule),
                             spec_dim=spec['dim_target'], hidden_dim=align['final_dim'], final_dim=align['final_dim'],
                             dropout_rate=align['dropout_rate'], tau=align['tau'],
                             spectrum_conditioning=model_config.get('spectrum_conditioning'),
                             inbatch_sigmoid=model_config.get('inbatch_sigmoid'))


def _validate_simulation_profile(simulation_profile, selection, *, dataset_manifest_sha256,
                                 expected_counts, exclusions):
    """Validate the explicit A24 subset binding carried into model loading.

    The grouped evaluator validates the profile's source files before calling
    this function; the direct loader repeats that validation so it cannot
    silently treat a subset checkpoint as a legacy full-training checkpoint.
    """
    subset = selection.get('simulation_subset')
    audit = selection.get('fulltrain_audit')
    if not isinstance(audit, dict):
        raise ValueError('Formal checkpoint lacks its training-scope audit')
    if simulation_profile is None:
        if (subset is not None or expected_counts == {'train': 99341, 'val': 9728}
                or audit.get('expected_epoch_counts') == {
                    'train': 99341, 'val': 9728}):
            raise ValueError('A24 checkpoint requires its simulation profile manifest')
        if audit.get('formal_fulltrain') is not True or audit.get('formal_profile') is True:
            raise ValueError('Legacy formal checkpoint must declare formal_fulltrain=true')
        return None
    if not isinstance(simulation_profile, dict) or set(simulation_profile) != {
            'path', 'sha256', 'profile', 'manifest'}:
        raise ValueError('Simulation profile binding is incomplete')
    if (not isinstance(simulation_profile['path'], str)
            or not isinstance(simulation_profile['sha256'], str)
            or len(simulation_profile['sha256']) != 64
            or set(simulation_profile['sha256']) - set('0123456789abcdef')):
        raise ValueError('Simulation profile path or SHA-256 is malformed')
    if not isinstance(subset, dict):
        raise ValueError('Simulation profile binding is missing from checkpoint selection')
    required_subset = {'manifest_path', 'manifest_sha256', 'original_validation_exclusions',
                       'raw_query_indices', 'test_scope'}
    if set(subset) != required_subset:
        raise ValueError('Simulation profile selection binding is incomplete')
    if (not isinstance(subset['manifest_path'], str)
            or not isinstance(subset['manifest_sha256'], str)
            or len(subset['manifest_sha256']) != 64
            or set(subset['manifest_sha256']) - set('0123456789abcdef')):
        raise ValueError('Simulation profile selection path or SHA-256 is malformed')
    profile_path = Path(simulation_profile['path']).resolve()
    if (not profile_path.is_file() or sha256_file(profile_path) != simulation_profile['sha256']
            or Path(subset['manifest_path']).resolve() != profile_path
            or subset['manifest_sha256'] != simulation_profile['sha256']):
        raise ValueError('Simulation profile manifest changed or differs from checkpoint selection')
    if not isinstance(simulation_profile['manifest'], dict):
        raise ValueError('Simulation profile manifest is incomplete')
    from SpecEmbedding.utils.simulation_subset import validate_profile_manifest
    manifest_on_disk = json.loads(profile_path.read_text(encoding='utf-8'))
    if simulation_profile['manifest'] != manifest_on_disk:
        raise ValueError('Simulation profile manifest payload differs from its on-disk JSON')
    manifest = validate_profile_manifest(manifest_on_disk, require_sources=True)
    if audit.get('formal_fulltrain') is not False or audit.get('formal_profile') is not True:
        raise ValueError('A24 checkpoint must declare formal_fulltrain=false and formal_profile=true')
    if simulation_profile['profile'] != manifest.get('profile'):
        raise ValueError('Simulation profile identifier differs from its manifest')
    source_manifest = manifest.get('source_inventory', {}).get('dataset_manifest', {})
    if source_manifest.get('sha256') != dataset_manifest_sha256:
        raise ValueError('Simulation profile dataset manifest differs from the formal test inputs')
    if expected_counts != {'train': manifest['eligible_counts']['train'],
                           'val': manifest['eligible_counts']['val']}:
        raise ValueError('Simulation profile effective training counts differ from checkpoint audit')
    if exclusions != [] or selection.get('exclude_val_query_indices') != []:
        raise ValueError('A24 selection must use the filtered validation index with no local exclusions')
    if (subset['original_validation_exclusions'] != manifest['original_validation_exclusions']
            or subset['raw_query_indices'] != manifest['raw_query_indices']
            or subset['test_scope'] != manifest['test_scope']):
        raise ValueError('Simulation profile selection binding differs from its manifest')
    return {
        'path': str(profile_path), 'sha256': simulation_profile['sha256'],
        'profile': manifest['profile'], 'eligible_counts': copy.deepcopy(manifest['eligible_counts']),
        'test_scope': copy.deepcopy(manifest['test_scope']),
        'raw_query_indices_sha256': copy.deepcopy(manifest['raw_query_indices_sha256']),
    }


def read_formal_alignment_checkpoint(checkpoint, *, dataset_outputs, dataset_manifest_sha256,
                                    tokenizer_config, expected_counts, exclusions,
                                    simulation_profile=None):
    """Bind model-specific construction to a shared data/identity protocol, not to another model."""
    checkpoint = Path(checkpoint).resolve()
    selection_path = checkpoint.parent / 'alignment_selection.json'
    before = {'checkpoint': sha256_file(checkpoint), 'selection': sha256_file(selection_path)}
    selection = json.loads(selection_path.read_text())
    model = selection['model_config']
    kind = formal_model_type(model)
    resolve_inbatch_loss_binding(model, selection.get('training_config', {}))
    continuation_receipt = _validate_continuation_selection(selection)
    audit, snapshot = selection['fulltrain_audit'], selection['config_snapshot']
    profile_receipt = _validate_simulation_profile(
        simulation_profile, selection, dataset_manifest_sha256=dataset_manifest_sha256,
        expected_counts=expected_counts, exclusions=exclusions)
    audit_scope_ok = (
        (profile_receipt is None and audit.get('formal_fulltrain') is True
         and audit.get('formal_profile') is not True)
        or (profile_receipt is not None and audit.get('formal_fulltrain') is False
            and audit.get('formal_profile') is True)
    )
    if (selection['checkpoint_sha256'] != before['checkpoint'] or selection['seed'] != 42
            or selection['graph_policy'] != 'rdkit_sanitized' or selection['rdkit_version'] != rdBase.rdkitVersion
            or not audit_scope_ok or audit['dataset_version'] != '1.5'
            or audit['dataset_manifest_sha256'] != dataset_manifest_sha256 or audit['input_outputs'] != dataset_outputs
            or audit['expected_epoch_counts'] != expected_counts or selection['exclude_val_query_indices'] != exclusions
            or snapshot['model'] != model or snapshot['data']['tokenizer'] != tokenizer_config):
        raise ValueError('Formal checkpoint construction or shared data/tokenizer/exclusion provenance mismatch')
    if kind in ('fingerprint', 'gine_fingerprint') and (not selection.get('training_fingerprint_cache')
                                  or not selection.get('validation_fingerprint_cache')):
        raise ValueError('Fingerprint checkpoint is missing its fixed input provenance')
    from SpecEmbedding.utils.adduct_alignment_inputs import validate_selection_spectrum_metadata
    spectrum_metadata = validate_selection_spectrum_metadata(
        selection, dataset_manifest_sha256=dataset_manifest_sha256, tokenizer_config=tokenizer_config,
        expected_counts=expected_counts, exclusions=exclusions)
    spectrum_conditions = validate_selection_spectrum_conditions(
        selection, dataset_manifest_sha256=dataset_manifest_sha256, tokenizer_config=tokenizer_config,
        expected_counts=expected_counts, exclusions=exclusions)
    from SpecEmbedding.utils.spectrum_auxiliary_inputs import validate_selection_spectrum_targets
    spectrum_targets = validate_selection_spectrum_targets(
        selection, dataset_manifest_sha256=dataset_manifest_sha256, tokenizer_config=tokenizer_config,
        expected_counts=expected_counts, exclusions=exclusions)
    from SpecEmbedding.utils.spectrum_pretraining import validate_initialization_selection
    spectrum_initialization = validate_initialization_selection(selection)
    if sha256_file(checkpoint) != before['checkpoint'] or sha256_file(selection_path) != before['selection']:
        raise ValueError('Formal checkpoint or selection changed during verification')
    receipt = {'checkpoint': str(checkpoint), 'checkpoint_sha256': before['checkpoint'],
               'selection': str(selection_path), 'selection_sha256': before['selection'],
               'model_type': kind, 'model_config': copy.deepcopy(model),
               'dataset_manifest_sha256': dataset_manifest_sha256,
               'tokenizer_config': copy.deepcopy(tokenizer_config), 'expected_epoch_counts': dict(expected_counts),
               'exclude_val_query_indices': list(exclusions)}
    if profile_receipt is not None:
        receipt['simulation_profile'] = profile_receipt
    if spectrum_metadata is not None:
        receipt['spectrum_metadata'] = spectrum_metadata
    if spectrum_conditions is not None:
        receipt['spectrum_condition_metadata'] = spectrum_conditions
    if spectrum_targets is not None:
        receipt['spectrum_targets'] = spectrum_targets
    if spectrum_initialization is not None:
        receipt['spectrum_initialization'] = spectrum_initialization
    if continuation_receipt is not None:
        receipt['continuation'] = continuation_receipt
    return selection, receipt


def load_formal_alignment(checkpoint, device, **protocol):
    selection, receipt = read_formal_alignment_checkpoint(checkpoint, **protocol)
    # No shape adaptation, missing-key fallback, or candidate-model configuration is allowed here.
    model = build_formal_alignment(receipt['model_config'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if getattr(model, 'inbatch_sigmoid', None) is not None:
        bias = state.get('inbatch_bias') if isinstance(state, dict) else None
        calibrated = state.get('inbatch_bias_calibrated') if isinstance(state, dict) else None
        if (not isinstance(bias, torch.Tensor) or bias.dtype != torch.float32 or bias.shape != torch.Size([])
                or not bool(torch.isfinite(bias).item())):
            raise ValueError('A29 checkpoint has an invalid inbatch_bias state item')
        if (not isinstance(calibrated, torch.Tensor) or calibrated.dtype != torch.bool
                or calibrated.shape != torch.Size([]) or not bool(calibrated.item())):
            raise ValueError('A29 checkpoint was saved before first-train-batch bias calibration')
    model.load_state_dict(state, strict=True)
    _, after = read_formal_alignment_checkpoint(checkpoint, **protocol)
    if receipt != after:
        raise ValueError('Formal checkpoint changed during model loading')
    return model.to(device).eval(), selection, receipt
