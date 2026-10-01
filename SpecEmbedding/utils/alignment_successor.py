"""Pure checks for preparing one successor after completed validation evidence."""

import copy
import math

from SpecEmbedding.utils.optimization_audit import METRICS, TOLERANCE, compare_metrics


def completed_dependencies(run_status, audit_status, pinned, observed):
    """A live original process is a wait, even when its status already says complete."""
    if run_status['state'] not in {'running', 'complete'}:
        raise ValueError('Predecessor failed or was interrupted')
    if audit_status['state'] not in {'waiting_parent', 'auditing', 'complete'}:
        raise ValueError('Predecessor completion audit failed or has an unknown state')
    if set(pinned) != set(observed) or not pinned:
        raise ValueError('Incomplete predecessor process observations')
    live = False
    for name, identity in pinned.items():
        item = observed[name]
        if item is None or item['starttime'] != identity['starttime']:
            continue
        if item['state'] in {'Z', 'X'}:
            if item['exit_code'] != 0:
                raise ValueError(f'Predecessor process {name} exited unsuccessfully')
        else:
            live = True
    complete = run_status['state'] == audit_status['state'] == 'complete'
    if not complete and not live:
        raise ValueError('Original processes ended with incomplete dependencies')
    if not complete or live:
        return False
    if not run_status['stages'] or any(s['state'] != 'complete' for s in run_status['stages']):
        raise ValueError('Predecessor has incomplete stages')
    return True


def _metrics(values):
    if any(isinstance(values[k], bool) or not isinstance(values[k], (int, float))
           or not math.isfinite(values[k]) or not 0 <= values[k] <= 1 for k in METRICS):
        raise ValueError('Invalid validation metrics')
    return {key: values[key] for key in METRICS}


def choose_completed_parent(current, incumbent):
    """Apply existing tolerances to all audited candidates; ambiguous promotion needs review.

    Callers must first bind complete run/audit states, hashes, and finished processes.
    This helper neither reads checkpoints nor turns a partial report into accepted evidence.
    """
    for report in (current, incumbent):
        if (report['state'] != 'complete_validation_audit' or report['test_evaluated_by_this_audit'] is not False
                or report['full_epoch_counts'] != {'train': 194119, 'val': 19423}
                or report['tolerance_raw'] != TOLERANCE
                or not report['candidate_training']['negative_sampling_replayed']):
            raise ValueError('Parent requires complete validation-only evidence with the fixed protocol')
    if current['protocol'] != incumbent['protocol']:
        raise ValueError('Parent protocols differ')
    baseline = _metrics(current['baseline_metrics'])
    retained = _metrics(incumbent['selected_metrics'])
    if any(abs(baseline[k] - retained[k]) > TOLERANCE[k] for k in METRICS):
        raise ValueError('Fresh predecessor baseline differs materially from the incumbent')
    selected = _metrics(current['selected_metrics'])
    selected_comparison = compare_metrics(selected, baseline)
    if selected_comparison != current['selected_vs_baseline']:
        raise ValueError('Selected comparison disagrees with recomputed metrics')
    rows, epochs = [], set()
    for candidate in current['pareto_candidates']:
        epoch = candidate['epoch']
        if type(epoch) is not int or epoch < 1 or epoch in epochs:
            raise ValueError('Invalid or duplicate Pareto epoch')
        epochs.add(epoch)
        metrics = _metrics(candidate['metrics'])
        comparison = compare_metrics(metrics, baseline)
        if comparison != candidate['vs_baseline']:
            raise ValueError('Pareto comparison disagrees with recomputed metrics')
        rows.append({'epoch': epoch, 'metrics': metrics, 'comparison': comparison})
    chosen = [row for row in rows if row['epoch'] == current['selected_epoch']]
    if len(chosen) != 1 or chosen[0]['metrics'] != selected:
        raise ValueError('Selected epoch is absent from the audited Pareto candidates')
    if any((row['metrics']['top1'], row['metrics']['mrr']) > (selected['top1'], selected['mrr']) for row in rows):
        raise ValueError('Selected epoch violates the fixed selection ordering')
    eligible = [row['epoch'] for row in rows if row['comparison']['outcome'] == 'eligible_for_incumbent_review']
    if current['selected_epoch'] in eligible:
        parent, reason = 'current', 'Selected checkpoint improves Top-k within every existing regression tolerance'
    elif eligible:
        raise ValueError('A non-selected Pareto checkpoint is eligible; resolve candidate provenance before dispatch')
    else:
        parent, reason = 'incumbent', 'No audited Pareto checkpoint passes the existing improvement rule'
    return {'parent': parent, 'reason': reason, 'reviewed_pareto_epochs': sorted(epochs),
            'eligible_pareto_epochs': eligible, 'selected_comparison': selected_comparison,
            'test_used_for_decision': False}


def delta_successor_configuration(parent_runtime, selection, delta_settings, gpu_settings, *, storage_template):
    return _spectral_successor_configuration(parent_runtime, selection, 'precursor_delta', delta_settings,
                                            gpu_settings, storage_template=storage_template)


def qk_successor_configuration(parent_runtime, selection, qk_settings, gpu_settings, *, storage_template):
    return _spectral_successor_configuration(parent_runtime, selection, 'qk_norm', qk_settings,
                                            gpu_settings, storage_template=storage_template)


_A34_PAIRWISE_SETTINGS = {
    'fourier_dim': 128,
    'hidden_dim': 64,
    'min_wavelength': 0.001,
    'max_wavelength': 10000.0,
    'init_seed': 34042,
    'initialization': 'zero_head_projection',
    'max_tokens': 100,
    'max_batch_size': 128,
}

_A34_PARENT_SPEC_SETTINGS = {
    'embedding_dim': 512,
    'n_head': 16,
    'n_layer': 4,
    'dim_feedward': 512,
    'dim_target': 512,
    'feedward_activation': 'selu',
}

_A34_PARENT_MOL_SETTINGS = {
    'emb_dim': 128,
    'n_layers': 4,
    'dropout_rate': 0.2,
    'size_feature_dim': 32,
    'norm_type': 'layernorm',
    'norm_eps': 1e-5,
    'graph_policy': 'rdkit_sanitized',
}

_A34_PARENT_ALIGN_MODEL_SETTINGS = {'final_dim': 512, 'dropout_rate': 0.2, 'tau': 0.07}

_A34_PARENT_TRAIN_SETTINGS = {
    'metric_for_best': 'validation_top1_then_mrr',
    'batching': 'mass_blocks',
    'mass_block_size': 32,
    'batch_size': 128,
    'epochs_stage1': 50,
    'epochs_stage2': 100,
    'graph_cache_size': 10000,
    'lr': 1e-4,
    'weight_decay': 1e-4,
    'patience': 5,
    'num_workers': 4,
    'candidate_supervision': {
        'enabled': True,
        'negative_count': 16,
        'loss_weight': 2.0,
        'pool_cache_size': 128,
        'graph_cache_size': 10000,
    },
}

_A34_PARENT_AUGMENTATION = {
    'prob': 0.5,
    'removal_max': 0.2,
    'removal_intensity': 0.3,
    'rate_intensity': 0.15,
    'node_drop_rate': 0.1,
    'edge_mask_rate': 0.1,
}


def pairwise_attention_successor_configuration(
    parent_runtime, selection, pairwise_settings, gpu_settings, *, storage_template
):
    """Add the registered A34 feature to a fresh plain-GINE A12 configuration."""
    from SpecEmbedding.models_precursor_delta import validate_spectrum_config
    from SpecEmbedding.utils.formal_alignment import formal_model_type
    from SpecEmbedding.utils.graph_augmentation import DEFAULT_EDGE_MASK_MODE

    model = parent_runtime['model']
    if formal_model_type(model) != 'gine' or set(model) not in (
        {'spec_encoder', 'mol_encoder', 'align'},
        {'type', 'spec_encoder', 'mol_encoder', 'align'},
    ) or model.get('type', 'gine') != 'gine':
        raise ValueError('Pairwise attention successor requires a plain GINE parent')
    if (model['spec_encoder'] != _A34_PARENT_SPEC_SETTINGS
            or model['mol_encoder'] != _A34_PARENT_MOL_SETTINGS
            or model['align'] != _A34_PARENT_ALIGN_MODEL_SETTINGS):
        raise ValueError('Pairwise attention successor requires the audited A12 model configuration')
    if not isinstance(pairwise_settings, dict) or pairwise_settings != _A34_PAIRWISE_SETTINGS:
        raise ValueError('Pairwise attention successor requires the complete registered A34 settings')

    align_settings = parent_runtime['train']['align']
    if align_settings != _A34_PARENT_TRAIN_SETTINGS:
        raise ValueError('Pairwise attention successor requires the unmodified A12 training recipe')
    from SpecEmbedding.utils.candidate_training import validate_candidate_settings

    validate_candidate_settings(align_settings['candidate_supervision'])
    augmentation = parent_runtime['augmentation']
    if augmentation not in (
        _A34_PARENT_AUGMENTATION,
        {**_A34_PARENT_AUGMENTATION, 'edge_mask_mode': DEFAULT_EDGE_MASK_MODE},
    ):
        raise ValueError('Pairwise attention successor requires the A12 graph-augmentation behavior')
    if (parent_runtime['general']['seed'] != 42
            or parent_runtime['data']['dataset_type'] != 'massspecgym'
            or parent_runtime['data']['tokenizer']['max_len'] != 100
            or parent_runtime['retrieval_validation']['spec_batch_size'] != 128
            or parent_runtime['fulltrain']['v15']['alignment_seed'] != 42):
        raise ValueError('Pairwise attention successor requires the A12 data and seed configuration')
    if (not isinstance(gpu_settings, dict)
            or set(gpu_settings) != {'min_free_mib', 'max_utilization', 'poll_seconds', 'hold_seconds'}
            or type(gpu_settings['min_free_mib']) is not int or gpu_settings['min_free_mib'] < 10000
            or type(gpu_settings['max_utilization']) is not int or gpu_settings['max_utilization'] != 100
            or type(gpu_settings['poll_seconds']) is not int or gpu_settings['poll_seconds'] != 30
            or type(gpu_settings['hold_seconds']) is not int or gpu_settings['hold_seconds'] != 120):
        raise ValueError('Pairwise attention successor requires the A12 GPU policy and at least 10000 MiB per GPU')

    result = _spectral_successor_configuration(
        parent_runtime, selection, 'pairwise_attention', pairwise_settings, gpu_settings,
        storage_template=storage_template,
    )
    result['augmentation']['edge_mask_mode'] = DEFAULT_EDGE_MASK_MODE
    formal_model_type(result['model'])
    validate_spectrum_config(result['model']['spec_encoder'])
    return result


def attention_pool_successor_configuration(parent_runtime, selection, pool_settings, gpu_settings, *, storage_template):
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    if formal_model_type(parent_runtime['model']) not in ('gine', 'gine_fingerprint'):
        raise ValueError('Attention pooling successor requires a retained GINE or GINE+fingerprint parent')
    return _spectral_successor_configuration(parent_runtime, selection, 'attention_pool', pool_settings,
                                            gpu_settings, storage_template=storage_template)


def adduct_successor_configuration(parent_runtime, selection, adduct_settings, gpu_settings, *, storage_template):
    """Keep the audited parent's towers and candidate objective, adding one observed-input conditioner."""
    from SpecEmbedding.utils.candidate_training import validate_candidate_settings
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    if formal_model_type(parent_runtime['model']) not in ('gine', 'gine_fingerprint'):
        raise ValueError('Adduct successor requires a retained GINE parent branch')
    candidates = parent_runtime['train']['align']['candidate_supervision']
    validate_candidate_settings(candidates)
    if not candidates['enabled']:
        raise ValueError('Adduct successor requires the registered candidate supervision')
    return _spectral_successor_configuration(parent_runtime, selection, 'adduct_conditioning', adduct_settings,
                                            gpu_settings, storage_template=storage_template)


def graph_context_successor_configuration(parent_runtime, selection, context_settings, gpu_settings, *, storage_template):
    """Add only the preregistered global-context branch to the audited four-layer GINE parent."""
    from SpecEmbedding.utils.candidate_training import validate_candidate_settings
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    parent = parent_runtime['model']
    if 'graph_global_context' in parent:
        raise ValueError('Parent already has graph global context')
    if (formal_model_type(parent) not in ('gine', 'gine_fingerprint')
            or parent['mol_encoder']['emb_dim'] != 128 or parent['mol_encoder']['n_layers'] != 4):
        raise ValueError('Graph context successor requires the registered width128 four-layer GINE parent')
    candidates = parent_runtime['train']['align']['candidate_supervision']
    validate_candidate_settings(candidates)
    if not candidates['enabled']:
        raise ValueError('Graph context successor requires the registered candidate supervision')
    result = _inherited_successor_configuration(parent_runtime, selection, gpu_settings, storage_template=storage_template)
    result['model']['graph_global_context'] = copy.deepcopy(context_settings)
    formal_model_type(result['model'])
    if context_settings['hidden_dim'] != 64:
        raise ValueError('Graph context successor requires the registered hidden width64')
    return result


def candidate_weight_successor_configuration(parent_runtime, selection, weight_settings, gpu_settings, *, storage_template):
    """Change only the candidate loss coefficient after checking the declared parent coefficient."""
    from SpecEmbedding.utils.candidate_training import validate_candidate_settings
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    if formal_model_type(parent_runtime['model']) not in ('gine', 'gine_fingerprint'):
        raise ValueError('Candidate weight successor requires a retained GINE or GINE+fingerprint parent')
    if not isinstance(weight_settings, dict) or set(weight_settings) != {'expected_parent_weight', 'loss_weight'}:
        raise ValueError('Incomplete explicit candidate weight change')
    settings = parent_runtime['train']['align']['candidate_supervision']
    validate_candidate_settings(settings)
    for weight in weight_settings.values():
        validate_candidate_settings({**settings, 'loss_weight': weight})
    if not settings['enabled'] or settings['loss_weight'] != weight_settings['expected_parent_weight']:
        raise ValueError('Parent candidate supervision or loss weight differs from the declared baseline')
    if settings['loss_weight'] == weight_settings['loss_weight']:
        raise ValueError('Candidate weight change must differ from the parent')
    result = _inherited_successor_configuration(parent_runtime, selection, gpu_settings,
                                                storage_template=storage_template)
    result['train']['align']['candidate_supervision']['loss_weight'] = float(weight_settings['loss_weight'])
    return result


def candidate_budget_successor_configuration(parent_runtime, selection, budget_settings, gpu_settings, *, storage_template):
    """Increase a declared uniform candidate budget without inheriting a changed sampling policy."""
    from SpecEmbedding.utils.candidate_training import validate_candidate_settings
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    if formal_model_type(parent_runtime['model']) not in ('gine', 'gine_fingerprint'):
        raise ValueError('Candidate budget successor requires a retained GINE parent')
    if not isinstance(budget_settings, dict) or set(budget_settings) != {'expected_parent_negative_count', 'negative_count'}:
        raise ValueError('Incomplete explicit candidate budget change')
    settings = parent_runtime['train']['align']['candidate_supervision']
    validate_candidate_settings(settings)
    if 'sampling' in settings:
        raise ValueError('Uniform candidate budget successor cannot inherit structural sampling')
    for count in budget_settings.values():
        validate_candidate_settings({**settings, 'negative_count': count})
    if not settings['enabled'] or settings['negative_count'] != budget_settings['expected_parent_negative_count']:
        raise ValueError('Parent candidate budget differs from the declared baseline')
    if budget_settings['negative_count'] <= settings['negative_count']:
        raise ValueError('Candidate budget successor requires a larger negative budget')
    result = _inherited_successor_configuration(parent_runtime, selection, gpu_settings, storage_template=storage_template)
    result['train']['align']['candidate_supervision']['negative_count'] = budget_settings['negative_count']
    return result


def spectrum_auxiliary_successor_configuration(parent_runtime, selection, auxiliary_settings, gpu_settings, *, storage_template):
    """Keep the completed parent's scientific settings and add only the registered auxiliary objective."""
    from SpecEmbedding.utils.candidate_training import validate_candidate_settings
    from SpecEmbedding.utils.formal_alignment import formal_model_type
    from SpecEmbedding.utils.spectrum_auxiliary_inputs import auxiliary_training_weight

    formal_model_type(parent_runtime['model'])
    if ('spectrum_auxiliary' in parent_runtime['model']
            or 'spectrum_auxiliary' in parent_runtime['train']['align']):
        raise ValueError('Parent already has spectrum auxiliary training')
    candidates = parent_runtime['train']['align']['candidate_supervision']
    validate_candidate_settings(candidates)
    if not candidates['enabled']:
        raise ValueError('Spectrum auxiliary successor requires the registered candidate supervision')
    if not isinstance(auxiliary_settings, dict) or set(auxiliary_settings) != {'weight', 'model', 'target'}:
        raise ValueError('Incomplete registered auxiliary objective')
    result = _inherited_successor_configuration(parent_runtime, selection, gpu_settings, storage_template=storage_template)
    result['model']['spectrum_auxiliary'] = {key: copy.deepcopy(auxiliary_settings[key]) for key in ('model', 'target')}
    result['train']['align']['spectrum_auxiliary'] = {'loss_weight': auxiliary_settings['weight']}
    formal_model_type(result['model'])
    auxiliary_training_weight(result['model'], result['train']['align'])
    return result


def _spectral_successor_configuration(parent_runtime, selection, feature, settings, gpu_settings, *, storage_template):
    """Inherit scientific settings, adding the feature and rebinding explicit external storage."""
    from SpecEmbedding.models_precursor_delta import validate_spectrum_config

    if feature in parent_runtime['model']['spec_encoder']:
        raise ValueError(f'Parent already has the proposed {feature} feature')
    result = _inherited_successor_configuration(parent_runtime, selection, gpu_settings,
                                                storage_template=storage_template)
    result['model']['spec_encoder'][feature] = copy.deepcopy(settings)
    validate_spectrum_config(result['model']['spec_encoder'])
    return result


def _inherited_successor_configuration(parent_runtime, selection, gpu_settings, *, storage_template):
    if (selection['model_config'] != parent_runtime['model']
            or selection['training_config'] != parent_runtime['train']['align']
            or selection['config_snapshot']['augmentation'] != parent_runtime['augmentation']):
        raise ValueError('Parent model/training/augmentation provenance differs')
    if set(gpu_settings) != {'min_free_mib', 'max_utilization', 'poll_seconds', 'hold_seconds'}:
        raise ValueError('Incomplete explicitly authorized GPU policy')
    result = copy.deepcopy(parent_runtime)
    result['fulltrain'].update(gpu_settings)
    from SpecEmbedding.config import PATH_FIELDS
    from SpecEmbedding.utils.storage import external_storage_root, storage_path

    root = external_storage_root(storage_template['storage']['root'])
    result['storage'] = copy.deepcopy(storage_template['storage'])
    for keys in PATH_FIELDS:
        target, template = result, storage_template
        for key in keys[:-1]:
            target = target.get(key, {})
            template = template.get(key, {})
        if keys[-1] in target:
            value = template[keys[-1]]
            storage_path(value, root)
            target[keys[-1]] = value
    return result
