"""One isolated v1.5 baseline: CPU audit, GPU alignment-42, Mass/relative/seed42."""

import argparse
import fcntl
import json
import logging
import os
import shlex
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import yaml

from SpecEmbedding.config import DEFAULT_CONFIG_PATH, ConfigObject, config
from SpecEmbedding.loss_align import POSITIVE_MEAN_SIGMOID_LOSS, resolve_inbatch_loss_binding
from SpecEmbedding.models_spectrum_aux import auxiliary_model_settings
from SpecEmbedding.utils.adduct_alignment_inputs import (
    adduct_model_settings,
    audit_model_spectrum_metadata,
    load_spectrum_metadata,
    spectrum_metadata_files,
)
from SpecEmbedding.utils.candidate_training import (
    audit_candidate_training,
    build_candidate_training_input,
    candidate_source_inputs,
    validate_candidate_settings,
)
from SpecEmbedding.utils.fingerprint_alignment_inputs import fingerprint_input_files, load_alignment_fingerprints
from SpecEmbedding.utils.formal_alignment import (
    fingerprint_input_bits,
    formal_model_type,
    read_formal_alignment_checkpoint,
)
from SpecEmbedding.utils.fulltrain import (
    sha256_file,
    validate_baseline_completion,
    validate_baseline_scope,
    wait_for_gpu,
)
from SpecEmbedding.utils.gpu import gpu_inventory, parse_cuda_device
from SpecEmbedding.utils.gpu_pool import (
    add_gpu_arguments,
    pin_pool,
    pool_environment,
    validate_gpu_arguments,
    wait_for_any_gpu,
)
from SpecEmbedding.utils.massspecgym_v15 import import_prepared_dataset, prepared_source, verify_dataset, write_json
from SpecEmbedding.utils.optimization_audit import audit_condition_initialization
from SpecEmbedding.utils.retrieval_validation import (
    import_validation_index,
    load_validation_graph_cache,
    load_validation_index,
    prepared_validation_input,
)
from SpecEmbedding.utils.score_pool_alignment_inputs import (
    DEFAULT_SCORE_POOL_SETTINGS,
    build_score_pool_alignment_input,
    read_score_pool_alignment_input,
    score_pool_source_inputs,
    validate_score_pool_settings,
)
from SpecEmbedding.utils.spectrum_auxiliary_audit import audit_model_spectrum_targets, audit_spectrum_auxiliary_training
from SpecEmbedding.utils.spectrum_auxiliary_inputs import auxiliary_training_weight, verify_spectrum_target_files
from SpecEmbedding.utils.spectrum_condition_metadata import (
    audit_model_spectrum_conditions,
    condition_metadata_files,
    condition_model_settings,
    load_spectrum_condition_cache,
)
from SpecEmbedding.utils.spectrum_pretraining import (
    prepared_pretraining_plan,
    pretraining_plan,
    read_planned_pretraining,
    validate_initialization_selection,
)
from SpecEmbedding.utils.spectrum_targets import load_spectrum_target_cache
from SpecEmbedding.utils.storage import storage_receipt

ROOT = Path(__file__).resolve().parent


_A29_MODEL_FIELDS = frozenset({"spec_encoder", "mol_encoder", "align", "inbatch_sigmoid", "type"})
_A29_SPEC_ENCODER_FIELDS = frozenset({
    "embedding_dim", "n_head", "n_layer", "dim_feedward", "dim_target", "feedward_activation",
})
_A29_MOL_ENCODER_FIELDS = frozenset({
    "emb_dim", "n_layers", "dropout_rate", "size_feature_dim", "norm_type", "norm_eps", "graph_policy",
})
_A29_ALIGN_FIELDS = frozenset({"final_dim", "dropout_rate", "tau"})
_A29_EXCLUDE_VAL_QUERY_INDICES = (7686, 7687, 7688, 8464, 8465, 8466)


def _validate_a29_scope(args, runtime_config):
    """Validate the paired A29 binding and its fixed formal-run envelope.

    The legacy objective remains the default when both new fields are absent.
    A29 is intentionally fail-closed: a valid binding cannot silently turn into
    a model or data feature trial, and missing historical optional fields remain
    inactive for configs copied from the A12 selection receipt.
    """

    model_config = runtime_config.get("model", {})
    align_config = runtime_config.get("train", {}).get("align", {})
    inbatch_loss, sigmoid_settings = resolve_inbatch_loss_binding(model_config, align_config)
    if inbatch_loss != POSITIVE_MEAN_SIGMOID_LOSS:
        return inbatch_loss, sigmoid_settings

    def reject(message):
        raise ValueError(f"A29 positive_mean_sigmoid scope violation: {message}")

    if (getattr(args, "molecule_input", "gine") != "gine"
            or model_config.get("type", "gine") != "gine"):
        reject("only the plain GINE model is allowed")
    if not getattr(args, "optimize_alignment", False):
        reject("requires fresh formal alignment optimization")
    if not getattr(args, "checkpoint_model_config", False):
        reject("requires --checkpoint-model-config for the frozen A12 baseline")
    for name in ("prepared_data", "prepared_validation_index", "alignment_training_candidates"):
        if getattr(args, name, None) is None:
            reject(f"requires complete prepared input: {name}")

    # The only model construction addition permitted by A29 is the registered
    # inbatch_sigmoid record itself.  This also catches adduct, auxiliary,
    # conditioning, graph-context, and downstream spectrum feature variants.
    if set(model_config) - _A29_MODEL_FIELDS:
        reject("no additional model features are permitted")
    if set(model_config.get("spec_encoder", {})) != _A29_SPEC_ENCODER_FIELDS:
        reject("the spectrum encoder must use the A12 plain-GINE fields")
    if set(model_config.get("mol_encoder", {})) != _A29_MOL_ENCODER_FIELDS:
        reject("the molecular encoder must use the A12 plain-GINE fields")
    if set(model_config.get("align", {})) != _A29_ALIGN_FIELDS:
        reject("the alignment projection must use the A12 plain-GINE fields")

    # A29 keeps the complete A12 natural-candidate recipe and the formal
    # training schedule.  Values are checked before any expensive input load.
    expected_align = {
        "batching": "mass_blocks",
        "mass_block_size": 32,
        "batch_size": 128,
        "epochs_stage1": 50,
        "epochs_stage2": 100,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "patience": 5,
    }
    for name, expected in expected_align.items():
        if align_config.get(name) != expected:
            reject(f"train.align.{name} must remain {expected!r}")
    candidate = align_config.get("candidate_supervision")
    expected_candidate = {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    }
    if candidate != expected_candidate:
        reject("candidate supervision must remain the A12 mass natural-candidate recipe")
    if align_config.get("batching") == "mass_blocks" and getattr(args, "alignment_batching", None) not in (None, "mass_blocks"):
        reject("alignment batching override changes the A12 recipe")
    if getattr(args, "alignment_mol_augmentation", None) is not None:
        reject("molecular augmentation overrides are not allowed")

    weight_averaging = align_config.get("weight_averaging")
    if isinstance(weight_averaging, dict) and weight_averaging.get("enabled", False):
        reject("weight averaging/SWA is not allowed")
    score_pool = align_config.get("score_pool_training")
    if isinstance(score_pool, dict) and score_pool.get("enabled", False):
        reject("score-pool training is not allowed")
    if align_config.get("spectrum_initialization") is not None:
        reject("spectrum pretraining is not allowed")

    forbidden_args = (
        "spectrum_metadata_cache", "baseline_spectrum_metadata_cache",
        "spectrum_condition_cache", "baseline_spectrum_condition_cache",
        "spectrum_target_cache", "spectrum_pretraining_input", "prepared_spectrum_pretraining",
    )
    for name in forbidden_args:
        if getattr(args, name, None) is not None:
            reject(f"{name} is not allowed")
    simulation = runtime_config.get("simulation_subset")
    if isinstance(simulation, dict) and simulation.get("enabled", False):
        reject("simulation subsets are not allowed")

    fulltrain = runtime_config.get("fulltrain", {})
    v15 = fulltrain.get("v15", {})
    counts = fulltrain.get("expected_counts", {})
    if (runtime_config.get("general", {}).get("seed") != 42
            or v15.get("alignment_seed") != 42
            or v15.get("graph_policy") != "rdkit_sanitized"
            or fulltrain.get("candidate_types") != ["mass"]
            or counts != {"train": 194119, "val": 19429, "test": 17556}
            or tuple(fulltrain.get("exclude_val_query_indices", ())) != _A29_EXCLUDE_VAL_QUERY_INDICES):
        reject("fulltrain must remain the A12 MassSpecGym mass/2D seed42 protocol")
    return inbatch_loss, sigmoid_settings


def _load_condition_receipts(data_path, root, counts, exclusions, tokenizer_config, settings, index=None):
    metadata = {
        split: load_spectrum_condition_cache(
            data_path, root, split, counts, exclusions, tokenizer_config, settings,
            index=index if split == 'val' else None)
        for split in ('train', 'val')
    }
    receipts = {split: item.provenance for split, item in metadata.items()}
    return metadata, receipts


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def commands(args, *, baseline_model_type='gine'):
    data = args.output_root / "data" / "MassSpecGym"
    alignment = args.output_root / "alignment42_topk256"
    pool = getattr(args, "gpus", None)
    gpu_args = ["--gpus", *map(str, pool)] if pool is not None else ["--gpu", str(args.gpu)]
    result = [
        {"name": "prepare_v15", "gpu": False, "command": [sys.executable, str(ROOT / "prepare_massspecgym_v15.py"),
         "--source-dir", str(args.source_dir), "--legacy-tsv", str(args.legacy_tsv), "--output-dir", str(data)]},
        {"name": "alignment42", "gpu": True, "command": [sys.executable, str(ROOT / "train_align.py"),
         "--dataset_type", "massspecgym", "--data_path", str(data), "--save_dir", str(alignment),
         "--device", args.device, "--seed", str(config.fulltrain.v15.alignment_seed), "--formal-fulltrain",
         "--exclude-val-query-indices", *map(str, config.fulltrain.exclude_val_query_indices)]},
        {"name": "rerank_baseline", "gpu": False, "command": [sys.executable, str(ROOT / "run_fulltrain_rerank.py"),
         *gpu_args, "--device", args.device, "--data-path", str(data),
         "--checkpoint", str(alignment / "best_model_stage2.pth"), "--output-root", str(args.output_root / "rerank_topk256")]},
    ]
    if getattr(args, "prepared_data", None) is not None:
        result[0] = {"name": "import_v15", "gpu": False, "source": str(args.prepared_data), "output": str(data)}
    if getattr(args, "optimize_alignment", False):
        fingerprint_model = getattr(args, 'molecule_input', 'gine') == 'fingerprint'
        uses_fingerprints = getattr(args, 'molecule_input', 'gine') in ('fingerprint', 'gine_fingerprint')
        index = args.output_root / "validation" / "mass_val_topk256.pt"
        result[1]["command"] += ["--validation-index", str(index)]
        if getattr(args, "alignment_training_candidates", None) is not None:
            result[1]["command"] += ["--candidate-training-input", str(args.output_root / "candidate_training_input.json")]
        if (getattr(args, "score_pool_training", False)
                or getattr(args, "score_pool_training_input", None) is not None):
            result[1]["command"] += [
                "--score-pool-training-input", str(args.output_root / "score_pool_training_input.json"),
                "--score-pool-refresh-root", str(args.output_root / "score_pool_refresh"),
            ]
        result = [result[0],
                  {"name": "prepare_validation", "gpu": False, "command": [sys.executable, str(ROOT / "alignment_validation.py"),
                   "--data-path", str(data), "--index", str(index), "--prepare-only"]},
                  {"name": "baseline_validation", "gpu": True, "command": [sys.executable, str(ROOT / "alignment_validation.py"),
                   "--data-path", str(data), "--index", str(index), "--checkpoint", str(args.baseline_checkpoint),
                   "--output", str(args.output_root / "baseline_validation"), "--device", args.device]},
                  result[1]]
        if getattr(args, "prepared_validation_index", None) is not None:
            result[1] = {"name": "import_validation", "gpu": False,
                         "source": str(args.prepared_validation_index), "output": str(index)}
        if getattr(args, "validation_graph_cache", None) is not None:
            if baseline_model_type != 'fingerprint':
                result[2]["command"] += ["--graph-cache", str(args.validation_graph_cache)]
            if not fingerprint_model:
                result[3]["command"] += ["--validation-graph-cache", str(args.validation_graph_cache)]
        if getattr(args, "checkpoint_model_config", False) or uses_fingerprints:
            result[2]["command"] += ["--checkpoint-model-config"]
        if getattr(args, 'baseline_fingerprint_cache', None) is not None:
            result[2]['command'] += ['--fingerprint-cache', str(args.baseline_fingerprint_cache)]
        if getattr(args, 'baseline_spectrum_metadata_cache', None) is not None:
            result[2]['command'] += ['--spectrum-metadata-cache', str(args.baseline_spectrum_metadata_cache)]
        if getattr(args, 'spectrum_metadata_cache', None) is not None:
            result[3]['command'] += ['--spectrum-metadata-cache', str(args.spectrum_metadata_cache)]
        if getattr(args, 'baseline_spectrum_condition_cache', None) is not None:
            result[2]['command'] += ['--spectrum-condition-cache', str(args.baseline_spectrum_condition_cache)]
        if getattr(args, 'spectrum_condition_cache', None) is not None:
            result[3]['command'] += ['--spectrum-condition-cache', str(args.spectrum_condition_cache)]
        if getattr(args, 'spectrum_target_cache', None) is not None:
            result[3]['command'] += ['--spectrum-target-cache', str(args.spectrum_target_cache)]
        if uses_fingerprints:
            for flag in ('fingerprint_training_index', 'training_fingerprint_cache', 'validation_fingerprint_cache'):
                result[3]['command'] += ['--' + flag.replace('_', '-'), str(getattr(args, flag))]
        if getattr(args, 'spectrum_pretraining_input', None) is not None:
            prepared_pretraining = getattr(args, 'prepared_spectrum_pretraining', None)
            directory = prepared_pretraining or args.output_root / 'spectrum_pretraining'
            shared = [sys.executable, str(ROOT / 'train_spectrum_full.py'), '--data-path', str(data),
                      '--output', str(directory), '--expected-inputs', str(args.spectrum_pretraining_input)]
            result[3]['command'] += ['--spectrum-initialization', str(directory)]
            result[2:2] = ([{'name': 'import_spectrum_pretraining', 'gpu': False, 'source': str(directory)}]
                           if prepared_pretraining is not None else [
                {'name': 'spectrum_pretraining', 'gpu': True,
                 'gpu_policy': config.clean_spectrum_pretraining.gpu.to_dict(),
                 'command': [*shared, '--mode', 'train', '--device', args.device]},
                {'name': 'audit_spectrum_pretraining', 'gpu': False, 'command': [*shared, '--mode', 'audit']}])
    return result


def preflight(args):
    storage = storage_receipt(args.output_root)
    configured_score_pool = validate_score_pool_settings(
        getattr(config.train.align, "score_pool_training", None).to_dict()
        if getattr(config.train.align, "score_pool_training", None) is not None
        else DEFAULT_SCORE_POOL_SETTINGS
    )
    score_pool_requested = bool(getattr(args, "score_pool_training", False)
                                or getattr(args, "score_pool_training_input", None) is not None)
    if getattr(args, "score_pool_training_input", None) is not None and not getattr(args, "score_pool_training", False):
        raise ValueError("--score-pool-training-input requires the explicit --score-pool-training opt-in")
    if configured_score_pool["enabled"] and not score_pool_requested:
        raise ValueError("Score-pool configuration is enabled but the runner lacks explicit --score-pool-training opt-in")
    if score_pool_requested and not getattr(args, "optimize_alignment", False):
        raise ValueError("Score-pool training requires the optimization alignment branch")
    if (getattr(args, 'candidate_partition_correction', False)
            or hasattr(config.train.align.candidate_supervision, 'partition_correction')):
        if (not getattr(args, 'optimize_alignment', False) or not getattr(args, 'checkpoint_model_config', False)
                or getattr(args, 'prepared_data', None) is None or getattr(args, 'prepared_validation_index', None) is None
                or getattr(args, 'alignment_training_candidates', None) is None):
            raise ValueError('Candidate partition correction requires complete prepared inputs and an independent baseline')
    pretraining_input = getattr(args, 'spectrum_pretraining_input', None)
    prepared_pretraining = getattr(args, 'prepared_spectrum_pretraining', None)
    if prepared_pretraining is not None and pretraining_input is None:
        raise ValueError('Prepared pretraining requires its original complete CPU input check')
    if getattr(config.train.align, 'spectrum_initialization', None) is not None:
        raise ValueError('The runner sets initialization only from an explicit prepared pretraining input')
    if pretraining_input is not None:
        if (not getattr(args, 'optimize_alignment', False) or not getattr(args, 'checkpoint_model_config', False)
                or getattr(args, 'prepared_data', None) is None or getattr(args, 'prepared_validation_index', None) is None
                or getattr(args, 'alignment_training_candidates', None) is None
                or getattr(args, 'molecule_input', 'gine') != 'gine'
                or set(config.model.to_dict()) - {'type'} != {'spec_encoder', 'mol_encoder', 'align'}
                or set(config.model.spec_encoder.to_dict()) != {'embedding_dim', 'n_head', 'n_layer',
                                                               'dim_feedward', 'dim_target', 'feedward_activation'}):
            raise ValueError('Clean pretraining requires the original GINE optimization with complete prepared inputs')
    fingerprint_model = getattr(args, 'molecule_input', 'gine') == 'fingerprint'
    uses_fingerprints = getattr(args, 'molecule_input', 'gine') in ('fingerprint', 'gine_fingerprint')
    independent_baseline = getattr(args, 'checkpoint_model_config', False) or uses_fingerprints
    auxiliary_settings = auxiliary_model_settings(config.model.to_dict())
    auxiliary_training_weight(config.model.to_dict(), config.train.align.to_dict())
    target_path = getattr(args, 'spectrum_target_cache', None)
    if (auxiliary_settings is not None) != (target_path is not None):
        raise ValueError('Spectrum auxiliary configuration and explicit target cache must be provided together')
    if target_path is not None and (not independent_baseline or not getattr(args, 'optimize_alignment', False)
            or getattr(args, 'prepared_data', None) is None or getattr(args, 'alignment_training_candidates', None) is None):
        raise ValueError('Spectrum auxiliary requires complete prepared candidate inputs and an independent baseline')
    if hasattr(config.model, 'graph_global_context'):
        if not independent_baseline:
            raise ValueError('Graph context requires independent baseline checkpoint construction')
        if (not getattr(args, 'optimize_alignment', False) or getattr(args, 'prepared_data', None) is None
                or getattr(args, 'alignment_training_candidates', None) is None):
            raise ValueError('Graph context requires complete prepared inputs and formal candidate optimization')
    if any(hasattr(config.model.spec_encoder, key) for key in (
        'precursor_delta', 'qk_norm', 'attention_pool', 'adduct_conditioning'
    )) and not independent_baseline:
        raise ValueError('Downstream spectral variants require independent baseline checkpoint construction')
    adduct_settings = adduct_model_settings(config.model.to_dict())
    metadata_path = getattr(args, 'spectrum_metadata_cache', None)
    if (adduct_settings is not None) != (metadata_path is not None):
        raise ValueError('Adduct model configuration and explicit metadata cache must be provided together')
    if metadata_path is not None and (not getattr(args, 'optimize_alignment', False)
        or getattr(args, 'prepared_data', None) is None or getattr(args, 'alignment_training_candidates', None) is None):
        raise ValueError('Adduct conditioning requires complete prepared inputs and formal candidate optimization')
    if getattr(args, 'baseline_spectrum_metadata_cache', None) is not None and not independent_baseline:
        raise ValueError('Baseline adduct metadata requires independent checkpoint construction')
    condition_settings = condition_model_settings(config.model.to_dict())
    condition_path = getattr(args, 'spectrum_condition_cache', None)
    if (condition_settings is not None) != (condition_path is not None):
        raise ValueError('Global spectrum condition configuration and cache must be supplied together')
    if condition_settings is not None and (
            getattr(args, 'molecule_input', 'gine') != 'gine' or not getattr(args, 'optimize_alignment', False)
            or getattr(args, 'prepared_data', None) is None
            or getattr(args, 'alignment_training_candidates', None) is None
            or adduct_settings is not None or score_pool_requested):
        raise ValueError('Global spectrum conditioning requires fresh GINE candidate optimization inputs')
    if getattr(args, 'baseline_spectrum_condition_cache', None) is not None and not independent_baseline:
        raise ValueError('Baseline global condition metadata requires independent checkpoint construction')
    if independent_baseline and (not getattr(args, 'optimize_alignment', False)
                                  or getattr(args, 'prepared_validation_index', None) is None):
        raise ValueError('Independent baseline construction requires optimization and a prepared full validation index')
    if config.fulltrain.v15.graph_policy != "rdkit_sanitized" or config.fulltrain.v15.alignment_seed != 42:
        raise ValueError("Approved v1.5 protocol requires sanitized graphs and alignment seed 42")
    if config.fulltrain.v15.audit_workers < 1:
        raise ValueError("Candidate audit requires at least one CPU worker")
    validate_baseline_scope(config.fulltrain)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise ValueError("v1.5 queue requires a clean, fixed source worktree")
    inputs = {}
    for name, digest in config.fulltrain.v15.sources.to_dict().items():
        path = args.source_dir / name
        actual = sha256_file(path)
        if actual != digest:
            raise ValueError(f"Pinned v1.5 input changed: {name}")
        inputs[name] = {"path": str(path), "sha256": actual}
    inputs["legacy_tsv"] = {"path": str(args.legacy_tsv), "sha256": sha256_file(args.legacy_tsv)}
    runtime_config = config.to_dict()
    runtime_config["model"]["mol_encoder"]["graph_policy"] = config.fulltrain.v15.graph_policy
    runtime_config["general"]["device"] = args.device
    if fingerprint_model:
        runtime_config['model']['type'] = 'fingerprint'
        runtime_config['model']['mol_encoder'] = {**config.fingerprint_encoder.to_dict(), 'graph_policy': 'rdkit_sanitized'}
    elif getattr(args, 'molecule_input', 'gine') == 'gine_fingerprint':
        runtime_config['model']['type'] = 'gine_fingerprint'
        runtime_config['model']['fingerprint_residual'] = config.graph_fingerprint_residual.to_dict()
    if formal_model_type(runtime_config['model']) != getattr(args, 'molecule_input', 'gine'):
        raise ValueError('Molecule input argument differs from the model configuration')
    _validate_a29_scope(args, runtime_config)
    mol_augmentation = getattr(args, "alignment_mol_augmentation", None)
    if mol_augmentation is not None:
        if not getattr(args, "optimize_alignment", False) or not isinstance(mol_augmentation, bool):
            raise ValueError("Molecular augmentation override requires the optimization branch and a boolean")
        if not mol_augmentation:
            # Keep spectrum augmentation and its probability unchanged; disable only graph perturbations.
            runtime_config["augmentation"]["node_drop_rate"] = 0.0
            runtime_config["augmentation"]["edge_mask_rate"] = 0.0
    if uses_fingerprints and (fingerprint_input_bits(runtime_config['model']) != config.molecule_fingerprints.bits
                              or (fingerprint_model and (runtime_config['augmentation']['node_drop_rate'] != 0
                                                         or runtime_config['augmentation']['edge_mask_rate'] != 0))):
        raise ValueError('Fingerprint training requires explicitly disabled graph augmentation and matching input width')
    batching = getattr(args, "alignment_batching", None)
    if batching is not None:
        if not getattr(args, "optimize_alignment", False) or batching not in {"random", "mass_blocks"}:
            raise ValueError("Alignment batching override requires the optimization branch")
        runtime_config["train"]["align"]["batching"] = batching
    align_settings = runtime_config["train"]["align"]
    score_pool_settings = validate_score_pool_settings(align_settings.get("score_pool_training", DEFAULT_SCORE_POOL_SETTINGS))
    if score_pool_requested:
        score_pool_settings["enabled"] = True
        # A22 inherits the registered natural candidate budget but pins the
        # already-audited A12 CE weight in its own explicit preset.  Legacy
        # candidate supervision remains at its configured default when this
        # opt-in is absent.
        align_settings["candidate_supervision"]["loss_weight"] = score_pool_settings["candidate_loss_weight"]
    elif score_pool_settings["enabled"]:
        raise ValueError("Score-pool configuration is enabled but explicit runner opt-in is missing")
    align_settings["score_pool_training"] = score_pool_settings
    if pretraining_input is not None:
        align_settings['spectrum_initialization'] = 'clean_pretraining_v1'
    if align_settings["batching"] not in {"random", "mass_blocks"}:
        raise ValueError("Unknown alignment batching in configuration")
    if align_settings["batching"] == "mass_blocks" and (
        align_settings["mass_block_size"] < 1 or align_settings["batch_size"] % align_settings["mass_block_size"]
    ):
        raise ValueError("Mass block size must divide the alignment batch size")
    if getattr(args, "optimize_alignment", False):
        if args.baseline_checkpoint is None:
            raise ValueError("Alignment optimization requires the frozen baseline checkpoint")
        runtime_config["train"]["align"]["metric_for_best"] = "validation_top1_then_mrr"
        for name, path in (("baseline_checkpoint", args.baseline_checkpoint),
                           ("baseline_selection", args.baseline_checkpoint.parent / "alignment_selection.json")):
            inputs[name] = {"path": str(path), "sha256": sha256_file(path)}
        selection = json.loads((args.baseline_checkpoint.parent / "alignment_selection.json").read_text())
        if (selection["checkpoint_sha256"] != inputs["baseline_checkpoint"]["sha256"]
                or selection["seed"] != 42
                or (not independent_baseline and selection["model_config"] != runtime_config["model"])
                or selection["graph_policy"] != "rdkit_sanitized"
                or not selection["fulltrain_audit"]["formal_fulltrain"]
                or selection["fulltrain_audit"]["dataset_version"] != "1.5"):
            raise ValueError("Optimization baseline checkpoint/configuration provenance mismatch")
    source_config = Path(os.environ.get("SPECEMBEDDING_CONFIG", DEFAULT_CONFIG_PATH)).resolve()
    extra = {"storage": storage} if storage is not None else {}
    validation_path = getattr(args, "prepared_validation_index", None)
    if validation_path is not None:
        if not getattr(args, "optimize_alignment", False) or getattr(args, "prepared_data", None) is None:
            raise ValueError("Prepared validation index requires optimization and a fully prepared dataset")
        prepared = prepared_validation_input(validation_path, args.prepared_data,
                                             config.fulltrain.expected_counts.to_dict(),
                                             config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict())
        extra["prepared_validation"] = prepared
        inputs["prepared_validation_index"] = {"path": str(validation_path), "sha256": prepared["sha256"]}
        inputs["prepared_validation_receipt"] = {"path": str(validation_path.with_suffix('.json')),
                                                 "sha256": prepared["receipt_sha256"]}
    graph_path = getattr(args, "validation_graph_cache", None)
    binding_index = None
    if independent_baseline:
        baseline_index = load_validation_index(validation_path, args.prepared_data,
                                               config.fulltrain.expected_counts.to_dict(),
                                               config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict())
        parent_selection, model_receipt = read_formal_alignment_checkpoint(
            args.baseline_checkpoint, dataset_outputs=baseline_index['dataset_outputs'],
            dataset_manifest_sha256=baseline_index['dataset_manifest_sha256'],
            tokenizer_config=config.data.tokenizer.to_dict(),
            expected_counts={'train': config.fulltrain.expected_counts.train,
                             'val': config.fulltrain.expected_counts.val - len(config.fulltrain.exclude_val_query_indices)},
            exclusions=config.fulltrain.exclude_val_query_indices,
        )
        baseline_fingerprints = getattr(args, 'baseline_fingerprint_cache', None)
        if (model_receipt['model_type'] in ('fingerprint', 'gine_fingerprint')) != bool(baseline_fingerprints):
            raise ValueError('Baseline model type requires matching explicit molecular inputs')
        if baseline_fingerprints:
            expected_cache = parent_selection['validation_fingerprint_cache']
            _, baseline_input = load_alignment_fingerprints(
                args.prepared_data, validation_path, 'validation', baseline_fingerprints,
                counts=config.fulltrain.expected_counts.to_dict(), exclusions=config.fulltrain.exclude_val_query_indices,
                tokenizer_config=config.data.tokenizer.to_dict(), settings=expected_cache['provenance']['options'],
                pool_cache_size=config.train.align.candidate_supervision.pool_cache_size)
            if (baseline_input['cache'] != expected_cache
                    or fingerprint_input_bits(model_receipt['model_config']) != expected_cache['provenance']['options']['bits']):
                raise ValueError('Baseline fingerprints differ from its own selected model inputs')
            extra['baseline_fingerprint_input'] = baseline_input
            inputs.update(fingerprint_input_files(baseline_input, 'baseline_fingerprint'))
        extra['checkpoint_model'] = model_receipt
        baseline_settings = adduct_model_settings(model_receipt['model_config'])
        baseline_metadata_path = getattr(args, 'baseline_spectrum_metadata_cache', None)
        if (baseline_settings is not None) != (baseline_metadata_path is not None):
            raise ValueError('Baseline adduct model requires its own explicit metadata inputs')
        if baseline_metadata_path is not None:
            _, receipts = load_spectrum_metadata(args.prepared_data, baseline_metadata_path,
                counts=config.fulltrain.expected_counts.to_dict(), exclusions=config.fulltrain.exclude_val_query_indices,
                tokenizer_config=config.data.tokenizer.to_dict(), settings=baseline_settings, index=baseline_index)
            if receipts != parent_selection.get('spectrum_metadata'):
                raise ValueError('Baseline adduct inputs differ from its own selected model')
            extra['baseline_spectrum_metadata'] = receipts
            inputs.update(spectrum_metadata_files(receipts, 'baseline_spectrum_metadata'))
        baseline_condition_settings = condition_model_settings(model_receipt['model_config'])
        baseline_condition_path = getattr(args, 'baseline_spectrum_condition_cache', None)
        if (baseline_condition_settings is not None) != (baseline_condition_path is not None):
            raise ValueError('Baseline global spectrum condition model requires its own explicit cache')
        if baseline_condition_path is not None:
            _, receipts = _load_condition_receipts(
                args.prepared_data, baseline_condition_path, config.fulltrain.expected_counts.to_dict(),
                config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict(),
                baseline_condition_settings, baseline_index)
            if receipts != parent_selection.get('spectrum_condition_metadata'):
                raise ValueError('Baseline global spectrum condition inputs differ from its own selected model')
            extra['baseline_spectrum_condition_metadata'] = receipts
            inputs.update(condition_metadata_files(receipts, 'baseline_spectrum_condition_metadata'))
        binding_index = baseline_index
    if (metadata_path is not None or condition_path is not None) and binding_index is None:
        if validation_path is None:
            raise ValueError('Conditioned alignment inputs require a prepared full validation index')
        binding_index = load_validation_index(
            validation_path, args.prepared_data, config.fulltrain.expected_counts.to_dict(),
            config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict())
    if graph_path is not None:
        if validation_path is None:
            raise ValueError("Validation graph cache requires a verified prepared validation index")
        index = load_validation_index(validation_path, args.prepared_data, config.fulltrain.expected_counts.to_dict(),
                                      config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict())
        _, graph_receipt = load_validation_graph_cache(validation_path, index, graph_path)
        extra["validation_graph_cache"] = graph_receipt
        graph_files = {entry['filename']: entry['sha256'] for entry in graph_receipt['files'].values()}
        graph_files.update({'manifest.json': graph_receipt['manifest_sha256'], 'audit.json': graph_receipt['audit_sha256']})
        inputs.update({f"validation_graph_{name}": {"path": str(graph_path / name), "sha256": digest}
                       for name, digest in graph_files.items()})
    candidate_settings = align_settings["candidate_supervision"]
    candidate_path = getattr(args, "alignment_training_candidates", None)
    candidate_index = None
    candidate_receipt = None
    if getattr(args, 'candidate_partition_correction', False):
        if not getattr(args, 'optimize_alignment', False) or candidate_path is None:
            raise ValueError('Candidate partition correction requires explicit optimization candidate inputs')
        candidate_settings['enabled'] = True
        candidate_settings['partition_correction'] = config.training_candidate_partition.type
    validate_candidate_settings(candidate_settings)
    if score_pool_requested:
        if candidate_path is None:
            raise ValueError("Score-pool training requires --alignment-training-candidates")
        if "sampling" in candidate_settings or "partition_correction" in candidate_settings:
            raise ValueError("Score-pool training cannot combine structural or partition candidate sampling")
        if (candidate_settings["negative_count"] != score_pool_settings["negative_count"]
                or candidate_settings["loss_weight"] != score_pool_settings["candidate_loss_weight"]):
            raise ValueError("A22 candidate budget/loss weight differs from the pinned score-pool preset")
        if pretraining_input is not None or getattr(args, "molecule_input", "gine") != "gine":
            raise ValueError("A22 score-pool training is pinned to fresh random-init original GINE alignment")
    if candidate_path is None and candidate_settings["enabled"]:
        raise ValueError("Enabled candidate supervision requires --alignment-training-candidates")
    if candidate_path is not None:
        if not getattr(args, "optimize_alignment", False) or getattr(args, "prepared_data", None) is None:
            raise ValueError("Candidate supervision requires optimization and a fully prepared dataset")
        candidate_settings["enabled"] = True
        candidate_index, candidate_receipt = build_candidate_training_input(
            candidate_path, args.prepared_data, candidate_settings,
            config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices)
        extra["candidate_training_input"] = candidate_receipt
        inputs.update(candidate_source_inputs(candidate_receipt))
    if score_pool_requested:
        score_input_path = getattr(args, "score_pool_training_input", None)
        score_graph_path = getattr(args, "score_pool_graph_cache", None)
        if score_input_path is None and score_graph_path is None:
            raise ValueError("Score-pool training requires --score-pool-graph-cache or a complete --score-pool-training-input")
        if score_input_path is not None:
            score_input_path = Path(score_input_path).expanduser().resolve()
            score_inputs, score_fingerprint = read_score_pool_alignment_input(
                score_input_path, candidate_index, candidate_receipt, data_path=args.prepared_data,
                candidate_settings=candidate_settings, settings=score_pool_settings,
                tokenizer_config=config.data.tokenizer.to_dict())
            score_receipt = dict(score_inputs.receipt)
            inputs["score_pool_training_input"] = score_fingerprint
        else:
            score_graph_path = Path(score_graph_path).expanduser().resolve()
            score_receipt = build_score_pool_alignment_input(
                candidate_index, candidate_receipt, data_path=args.prepared_data,
                graph_cache_path=score_graph_path, settings=score_pool_settings,
                tokenizer_config=config.data.tokenizer.to_dict())
        extra["score_pool_training_input"] = score_receipt
        extra["score_pool_training"] = {
            "settings": score_pool_settings,
            "input_provenance": score_receipt,
            "input_fingerprint": inputs.get("score_pool_training_input"),
        }
        inputs.update(score_pool_source_inputs(score_receipt))
    if metadata_path is not None:
        _, receipts = load_spectrum_metadata(args.prepared_data, metadata_path,
            counts=config.fulltrain.expected_counts.to_dict(), exclusions=config.fulltrain.exclude_val_query_indices,
            tokenizer_config=config.data.tokenizer.to_dict(), settings=adduct_settings, index=binding_index)
        extra['spectrum_metadata'] = receipts
        inputs.update(spectrum_metadata_files(receipts))
    if condition_path is not None:
        _, receipts = _load_condition_receipts(
            args.prepared_data, condition_path, config.fulltrain.expected_counts.to_dict(),
            config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict(), condition_settings,
            binding_index)
        extra['spectrum_condition_metadata'] = receipts
        inputs.update(condition_metadata_files(receipts))
    if target_path is not None:
        targets = load_spectrum_target_cache(args.prepared_data, target_path, config.fulltrain.expected_counts.to_dict(),
            config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict(), auxiliary_settings['target'])
        extra['spectrum_targets'] = targets.provenance
        inputs.update(verify_spectrum_target_files(targets.provenance))
    if uses_fingerprints:
        extra['fingerprint_inputs'] = {}
        for split, index_path, cache_path in (('train', args.fingerprint_training_index, args.training_fingerprint_cache),
                                              ('validation', validation_path, args.validation_fingerprint_cache)):
            _, receipt = load_alignment_fingerprints(
                args.prepared_data, index_path, split, cache_path, counts=config.fulltrain.expected_counts.to_dict(),
                exclusions=config.fulltrain.exclude_val_query_indices, tokenizer_config=config.data.tokenizer.to_dict(),
                settings=config.molecule_fingerprints.to_dict(), pool_cache_size=candidate_settings['pool_cache_size'])
            extra['fingerprint_inputs'][split] = receipt
            inputs.update(fingerprint_input_files(receipt, f'fingerprint_{split}'))
        if candidate_path is not None and (extra['fingerprint_inputs']['train']['source']['sha256']
                                           != extra['candidate_training_input']['provenance']['sha256']):
            raise ValueError('Fingerprint and negative-sampling training inventories differ')
    if getattr(args, "gpus", None) is not None:
        extra["gpu_pool"] = pin_pool(args.gpus)
    if getattr(args, "prepared_data", None) is not None:
        extra["prepared_input"] = prepared_source(args.prepared_data, args.source_dir, args.legacy_tsv,
                                                 config.fulltrain.v15, config.fulltrain.expected_counts.to_dict(),
                                                 config.fulltrain.exclude_val_query_indices)
    if pretraining_input is not None:
        extra['spectrum_pretraining'] = pretraining_plan(pretraining_input, args.prepared_data, args.output_root, runtime_config)
        inputs['spectrum_pretraining_inputs'] = extra['spectrum_pretraining']['input_file']
        if prepared_pretraining is not None:
            plan = prepared_pretraining_plan(extra['spectrum_pretraining'], prepared_pretraining, runtime_config)
            extra['spectrum_pretraining'] = plan
            inputs.update({f'prepared_pretraining_{name}': {'path': str(Path(plan['directory']) / name), 'sha256': digest}
                           for name, digest in plan['prepared_bundle']['sha256'].items()})
    return {**extra, "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "runtime_versions": {"python": sys.version, **{name: version(name) for name in (
                "torch", "torchmetrics", "torch-geometric", "rdkit", "matchms")}},
            "source_config": str(source_config), "source_config_sha256": sha256_file(source_config),
            "runtime_config": runtime_config, "inputs": inputs, "device": args.device, "gpu": args.gpu,
            "stages": commands(args, baseline_model_type=extra.get('checkpoint_model', {}).get('model_type', 'gine')),
            "protocol": "v1.5 source order, sanitized graphs; cache-local exact-target-SMILES sensitivity; independent 2D result audit pending"}


def audit_alignment(args, alignment_settings, augmentation_settings):
    data = args.output_root / "data" / "MassSpecGym"
    verify_dataset(data, config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices)
    directory = args.output_root / "alignment42_topk256"
    selection = json.loads((directory / "alignment_selection.json").read_text())
    expected = {"train": config.fulltrain.expected_counts.train,
                "val": config.fulltrain.expected_counts.val - len(config.fulltrain.exclude_val_query_indices)}
    audit = selection["fulltrain_audit"]
    stage = selection["stages"]["stage2"]
    if (selection["graph_policy"] != "rdkit_sanitized" or selection["seed"] != 42
            or selection["device"] != args.device or not audit["formal_fulltrain"]
            or audit["dataset_version"] != "1.5" or audit["expected_epoch_counts"] != expected
            or audit["dataset_manifest_sha256"] != sha256_file(data / "dataset_manifest.json")
            or selection["checkpoint_sha256"] != sha256_file(directory / "best_model_stage2.pth")
            or selection["exclude_val_query_indices"] != config.fulltrain.exclude_val_query_indices
            or selection["training_config"] != alignment_settings
            or selection.get("config_snapshot", {}).get("augmentation") != augmentation_settings
            or audit["training_batching"] != alignment_settings["batching"]
            or len(audit["epochs"]) != stage["stop_epoch"] or stage["best_epoch"] is None
            or stage["stop_epoch"] <= 0):
        raise ValueError("Formal v1.5 alignment completion audit failed")
    for index, epoch in enumerate(audit["epochs"], 1):
        counts = {key: value for key, value in epoch.items() if key != "batching"}
        if counts != {"stage": "stage2", "epoch": index, **expected}:
            raise ValueError("Alignment did not visit all train/validation spectra every epoch")
        batch_audit = epoch.get("batching")
        if alignment_settings["batching"] == "mass_blocks":
            if (not isinstance(batch_audit, dict) or batch_audit.get("scheme") != "mass_blocks"
                    or batch_audit.get("epoch") != index or batch_audit.get("seed") != selection["seed"]
                    or batch_audit.get("queries") != expected["train"] or batch_audit.get("unique_queries") != expected["train"]
                    or batch_audit.get("batch_size") != alignment_settings["batch_size"]
                    or batch_audit.get("block_size") != alignment_settings["mass_block_size"]
                    or any(len(batch_audit.get(key, "")) != 64 for key in ("mass_sha256", "order_sha256"))):
                raise ValueError("Mass batching coverage/configuration audit failed")
        elif batch_audit is not None:
            raise ValueError("Unexpected mass batching in a random-batching trial")
    candidate_path = args.output_root / "candidate_training_input.json"
    candidate_input = candidate_path if candidate_path.exists() else None
    expected_input = ({"path": str(candidate_path.resolve()), "sha256": sha256_file(candidate_path)}
                      if candidate_input is not None else None)
    if selection.get("candidate_training_input") != expected_input:
        raise ValueError("Alignment used a different candidate training input")
    score_pool_settings = alignment_settings.get("score_pool_training")
    score_pool_enabled = isinstance(score_pool_settings, dict) and score_pool_settings.get("enabled")
    manifest = status = None
    if score_pool_enabled:
        manifest = json.loads((args.output_root / "inputs_and_commands.json").read_text())
        status = json.loads((args.output_root / "status.json").read_text())
    score_pool_report = None
    score_pool_input = args.output_root / "score_pool_training_input.json"
    if score_pool_enabled and not score_pool_input.is_file():
        raise ValueError("Score-pool training completion evidence is missing")
    metadata = metadata_receipts = None
    metadata_hashes = {}
    condition_metadata = condition_receipts = None
    condition_hashes = {}
    condition_initialization = condition_initialization_hashes = None
    if (adduct_model_settings(selection['model_config']) is not None
            or selection.get('spectrum_metadata') is not None
            or condition_model_settings(selection['model_config']) is not None
            or selection.get('spectrum_condition_metadata') is not None):
        if manifest is None:
            manifest = json.loads((args.output_root / 'inputs_and_commands.json').read_text())
        validation_index = load_validation_index(args.output_root / 'validation/mass_val_topk256.pt', data,
            config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices,
            config.data.tokenizer.to_dict())
        if (adduct_model_settings(selection['model_config']) is not None
                or selection.get('spectrum_metadata') is not None):
            metadata, metadata_receipts, metadata_hashes = audit_model_spectrum_metadata(
                manifest, selection, data, validation_index)
        if (condition_model_settings(selection['model_config']) is not None
                or selection.get('spectrum_condition_metadata') is not None):
            condition_metadata, condition_receipts, condition_hashes = audit_model_spectrum_conditions(
                manifest, selection, data, validation_index)
        condition_initialization, condition_initialization_hashes = audit_condition_initialization(
            args.output_root, selection)
    candidate_report, candidate_hashes = audit_candidate_training(
        directory, stage, candidate_input, alignment_settings.get("candidate_supervision"), selection["seed"],
        alignment_settings["batch_size"], data, config.fulltrain.expected_counts.to_dict(),
        config.fulltrain.exclude_val_query_indices,
        fingerprint_cache=selection.get('training_fingerprint_cache'),
        graph_fingerprint=selection['model_config'].get('type', 'gine') == 'gine_fingerprint',
        **({} if metadata is None else {'spectrum_metadata': metadata['train']}),
        **({} if condition_metadata is None else {'spectrum_condition_metadata': condition_metadata['train']}),
        **({
            "score_pool_settings": score_pool_settings,
            "score_pool_input_path": score_pool_input,
            "selection": selection,
            "manifest": manifest,
            "status": status,
            "runtime_config_path": args.output_root / "runtime_params.yaml",
            "runtime_config_sha256": None if status is None else status.get("runtime_config_sha256"),
            "tokenizer_config": config.data.tokenizer.to_dict(),
        } if score_pool_enabled else {}),
    )
    if score_pool_enabled:
        score_pool_report = candidate_report
        candidate_report = score_pool_report["candidate_training"]
    candidate_hashes.update(metadata_hashes)
    candidate_hashes.update(condition_hashes)
    if condition_initialization_hashes is not None:
        candidate_hashes.update(condition_initialization_hashes)
    target_cache = auxiliary_weight = None
    if (auxiliary_model_settings(selection['model_config']) is not None or selection.get('spectrum_targets') is not None
            or hasattr(config.model, 'spectrum_auxiliary')):
        manifest = json.loads((args.output_root / 'inputs_and_commands.json').read_text())
        target_cache, auxiliary_weight, target_hashes = audit_model_spectrum_targets(manifest, selection, data)
        candidate_hashes.update(target_hashes)
    auxiliary_report, auxiliary_hashes = audit_spectrum_auxiliary_training(directory, stage, target_cache, auxiliary_weight)
    candidate_hashes.update(auxiliary_hashes)
    initialization = validate_initialization_selection(selection)
    if (initialization is not None) != (alignment_settings.get('spectrum_initialization') == 'clean_pretraining_v1'):
        raise ValueError('Alignment initialization configuration/provenance mismatch')
    return {"checkpoint_sha256": selection["checkpoint_sha256"], "epochs": len(audit["epochs"]),
            "expected_epoch_counts": expected, "graph_policy": selection["graph_policy"],
            "candidate_training": candidate_report, "candidate_artifact_sha256": candidate_hashes,
            **({"score_pool_training": score_pool_report} if score_pool_report is not None else {}),
            **({} if metadata_receipts is None else {'spectrum_metadata': metadata_receipts}),
            **({} if condition_receipts is None else {'spectrum_condition_metadata': condition_receipts}),
            **({} if condition_initialization is None else {
                'spectrum_condition_initialization': condition_initialization}),
            **({} if initialization is None else {'spectrum_initialization': initialization}),
            **({} if auxiliary_report is None else {'spectrum_auxiliary': auxiliary_report})}


def execute(args, manifest):
    for name in ("status.json", "data", "alignment42_topk256", "rerank_topk256", "logs", "validation", "baseline_validation",
                 "candidate_training_input.json", "score_pool_training_input.json", "score_pool_refresh",
                 "spectrum_pretraining"):
        if (args.output_root / name).exists():
            raise FileExistsError(f"Refusing existing v1.5 run artifact: {name}")
    runtime_path = args.output_root / "runtime_params.yaml"
    runtime_path.write_text(yaml.safe_dump(manifest["runtime_config"], sort_keys=False))
    environment = os.environ.copy()
    environment["SPECEMBEDDING_CONFIG"] = str(runtime_path)
    inventory = gpu_inventory()
    pool = getattr(args, "gpus", None)
    if pool is None and (args.gpu not in inventory or parse_cuda_device(args.device) != args.gpu):
        raise ValueError("v1.5 all-GPU UUID mapping requires cuda:N to match physical GPU N")
    ordered = [inventory[index] for index in sorted(inventory)]
    if sorted(inventory) != list(range(len(inventory))):
        raise ValueError("Unexpected noncontiguous physical GPU inventory")
    environment.update(CUDA_VISIBLE_DEVICES="" if pool is not None else ",".join(ordered), SPECEMBEDDING_REQUIRE_CUDA="1",
                       SPECEMBEDDING_EXPECTED_CUDA_DEVICE=args.device,
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    environment.setdefault('NUMBA_CACHE_DIR', '/tmp/specembedding-v15-numba')
    environment.setdefault('MPLCONFIGDIR', '/tmp/specembedding-v15-mpl')
    logs = args.output_root / "logs"
    logs.mkdir()
    status = {"state": "running", "started_at": now(), "stages": [], "gpu_uuid_order": ordered,
              "runtime_config_sha256": sha256_file(runtime_path)}
    if "candidate_training_input" in manifest:
        candidate_path = args.output_root / "candidate_training_input.json"
        write_json(candidate_path, manifest["candidate_training_input"])
        status["candidate_training_input_sha256"] = sha256_file(candidate_path)
    if "score_pool_training_input" in manifest:
        score_pool_path = args.output_root / "score_pool_training_input.json"
        write_json(score_pool_path, manifest["score_pool_training_input"])
        status["score_pool_training_input_sha256"] = sha256_file(score_pool_path)
    if pool is not None:
        status["gpu_pool"] = manifest["gpu_pool"]

    def check_preflight():
        if sha256_file(runtime_path) != status["runtime_config_sha256"] or preflight(args) != manifest:
            raise ValueError("Inputs/source/configuration changed during queue wait")
        if "candidate_training_input_sha256" in status:
            if sha256_file(args.output_root / "candidate_training_input.json") != status["candidate_training_input_sha256"]:
                raise ValueError("Pinned candidate training input changed during queue wait")
        if "score_pool_training_input_sha256" in status:
            if sha256_file(args.output_root / "score_pool_training_input.json") != status["score_pool_training_input_sha256"]:
                raise ValueError("Pinned score-pool training input changed during queue wait")
        for item in status["stages"]:
            if item["name"] in ("prepare_validation", "import_validation") and item["state"] == "complete":
                if sha256_file(args.output_root / "validation" / "mass_val_topk256.pt") != item["audit"]["sha256"]:
                    raise ValueError("Prepared validation index changed during queue wait")
            if item['name'] in ('audit_spectrum_pretraining', 'import_spectrum_pretraining') and item['state'] == 'complete':
                _, receipt = read_planned_pretraining(manifest['spectrum_pretraining'], manifest['runtime_config'])
                if receipt != item['audit']:
                    raise ValueError('Audited pretraining changed during a later GPU wait')

    try:
        for stage in manifest["stages"]:
            progress = {**stage, "state": "waiting_gpu" if stage["gpu"] else "running", "queued_at": now()}
            status["stages"].append(progress)
            write_json(args.output_root / "status.json", status)
            child_environment = environment.copy()
            if stage['name'] == 'audit_spectrum_pretraining':
                child_environment.update(CUDA_VISIBLE_DEVICES='', SPECEMBEDDING_REQUIRE_CUDA='0')
                child_environment.pop('SPECEMBEDDING_EXPECTED_CUDA_DEVICE', None)
            if stage["gpu"]:
                gpu_policy = (ConfigObject({**config.fulltrain.to_dict(), **stage['gpu_policy']})
                              if 'gpu_policy' in stage else config.fulltrain)
                if pool is None:
                    wait_for_gpu(args.gpu, gpu_policy)
                else:
                    selected = wait_for_any_gpu(pool, gpu_policy, manifest["gpu_pool"], before_select=check_preflight)
                    child_environment = pool_environment(selected, environment)
                    progress["gpu_selection"] = {**selected, "device": args.device}
                if pool is None and gpu_inventory() != inventory:
                    raise ValueError("GPU UUID mapping changed")
            if pool is None or not stage["gpu"]:
                check_preflight()
            progress.update(state="running", started_at=now())
            write_json(args.output_root / "status.json", status)
            logging.info("START %s: %s", stage["name"], shlex.join(stage.get("command", [])))
            if stage["name"] == "import_v15":
                import_prepared_dataset(args.prepared_data, args.output_root / "data" / "MassSpecGym",
                                        manifest["prepared_input"], config.fulltrain.expected_counts.to_dict(),
                                        config.fulltrain.exclude_val_query_indices)
                progress["prepared_input"] = manifest["prepared_input"]
            elif stage["name"] == "import_validation":
                progress["imported_validation"] = import_validation_index(
                    args.prepared_validation_index, args.output_root / "validation" / "mass_val_topk256.pt",
                    manifest["prepared_validation"], args.output_root / "data" / "MassSpecGym",
                    config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices,
                    config.data.tokenizer.to_dict(),
                )
            elif stage['name'] == 'import_spectrum_pretraining':
                # Read-only reuse: no copied completion status, retraining, or writes to the old bundle.
                _, observed = read_planned_pretraining(manifest['spectrum_pretraining'], manifest['runtime_config'])
                if observed != manifest['spectrum_pretraining']['prepared_bundle']:
                    raise ValueError('Prepared spectrum bundle changed before import')
            else:
                with (logs / f"{stage['name']}.log").open("x") as handle:
                    subprocess.run(stage["command"], cwd=ROOT, env=child_environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
            if stage["name"] in ("prepare_v15", "import_v15"):
                data_report = verify_dataset(args.output_root / "data" / "MassSpecGym", config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices)
                progress["audit"] = data_report["target_audit"]
            elif stage['name'] == 'spectrum_pretraining':
                complete = json.loads((args.output_root / 'spectrum_pretraining/training_complete.json').read_text())
                plan = manifest['spectrum_pretraining']
                if (complete['state'] != 'training_complete_pending_audit' or not complete['formal_training']
                        or complete['device'] != args.device
                        or complete['cuda_visible_devices'] != child_environment['CUDA_VISIBLE_DEVICES']
                        or complete['inputs'] != plan['inputs'] or complete['settings'] != plan['settings']
                        or complete['spectrum_config'] != plan['spectrum_config']
                        or complete['selected_epoch'] != plan['settings']['epochs']
                        or complete['checkpoint_sha256'] != sha256_file(args.output_root / 'spectrum_pretraining/model.pth')):
                    raise ValueError('Pretraining GPU completion differs from preflight')
                progress['audit'] = {key: complete[key] for key in ('state', 'checkpoint_sha256', 'selected_epoch')}
            elif stage['name'] in ('audit_spectrum_pretraining', 'import_spectrum_pretraining'):
                _, progress['audit'] = read_planned_pretraining(manifest['spectrum_pretraining'], manifest['runtime_config'])
            elif stage["name"] == "alignment42":
                progress["audit"] = audit_alignment(args, manifest["runtime_config"]["train"]["align"],
                                                    manifest["runtime_config"]["augmentation"])
                if getattr(args, "optimize_alignment", False):
                    selection = json.loads((args.output_root / "alignment42_topk256" / "alignment_selection.json").read_text())
                    from SpecEmbedding.utils.fingerprint_alignment_inputs import audit_model_fingerprint_inputs
                    if selection['model_config'] != manifest['runtime_config']['model']:
                        raise ValueError('Trained model construction differs from preflight')
                    fp_report, fp_hashes = audit_model_fingerprint_inputs(
                        manifest, selection, args.output_root / 'data/MassSpecGym',
                        args.output_root / 'validation/mass_val_topk256.pt')
                    if fp_report is not None:
                        progress['audit']['fingerprint_inputs'] = fp_report
                        progress['audit']['fingerprint_artifact_sha256'] = fp_hashes
                    summary = selection["stages"]["stage2"]
                    if (summary["metric_for_best"] != "validation_top1_then_mrr"
                            or summary["best_retrieval"]["queries"] != config.fulltrain.expected_counts.val - len(config.fulltrain.exclude_val_query_indices)):
                        raise ValueError("Alignment retrieval checkpoint-selection audit failed")
                    progress["retrieval_selection"] = summary
                    training_graph_cache = (None if selection['model_config'].get('type', 'gine') == 'fingerprint'
                                            else manifest.get('validation_graph_cache'))
                    if selection.get("validation_graph_cache") != training_graph_cache:
                        raise ValueError("Training used a different validation graph cache")
            elif stage["name"] in ("prepare_validation", "import_validation"):
                receipt = json.loads((args.output_root / "validation" / "mass_val_topk256.json").read_text())
                if (receipt["sha256"] != sha256_file(args.output_root / "validation" / "mass_val_topk256.pt")
                        or receipt["queries"] != config.fulltrain.expected_counts.val - len(config.fulltrain.exclude_val_query_indices)):
                    raise ValueError("Validation index preparation audit failed")
                progress["audit"] = receipt
            elif stage["name"] == "baseline_validation":
                progress["audit"] = json.loads((args.output_root / "baseline_validation" / "metrics.json").read_text())
                if progress["audit"]["checkpoint_sha256"] != manifest["inputs"]["baseline_checkpoint"]["sha256"]:
                    raise ValueError("Baseline checkpoint changed")
                baseline_graph_cache = (None if manifest.get('checkpoint_model', {}).get('model_type') == 'fingerprint'
                                        else manifest.get('validation_graph_cache'))
                if progress["audit"].get("validation_graph_cache") != baseline_graph_cache:
                    raise ValueError("Baseline used a different validation graph cache")
                if progress['audit'].get('checkpoint_model') != manifest.get('checkpoint_model'):
                    raise ValueError('Baseline model construction changed after preflight')
                if progress['audit'].get('spectrum_metadata') != manifest.get('baseline_spectrum_metadata'):
                    raise ValueError('Baseline adduct inputs changed after preflight')
                if progress['audit'].get('spectrum_condition_metadata') != manifest.get('baseline_spectrum_condition_metadata'):
                    raise ValueError('Baseline global spectrum condition inputs changed after preflight')
                baseline_fingerprint = manifest.get('baseline_fingerprint_input')
                if progress['audit'].get('validation_fingerprint_cache') != (
                    baseline_fingerprint['cache'] if baseline_fingerprint else None
                ):
                    raise ValueError('Baseline fingerprint inputs changed after preflight')
            else:
                rerank = json.loads((args.output_root / "rerank_topk256" / "status.json").read_text())
                validate_baseline_completion(rerank)
            progress.update(state="complete", completed_at=now())
            write_json(args.output_root / "status.json", status)
        status.update(state="complete", completed_at=now(), result_identity_audit="pending", paper_update="pending",
                      scope="alignment_validation_only" if getattr(args, "optimize_alignment", False) else "rerank_baseline",
                      sota_goal="not_achieved")
    except BaseException as error:
        status.update(state="failed_or_interrupted", error=repr(error), stopped_at=now())
        if status["stages"]:
            status["stages"][-1]["state"] = "failed_or_interrupted"
        raise
    finally:
        write_json(args.output_root / "status.json", status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "legacy-tsv", "output-root"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    add_gpu_arguments(parser)
    parser.add_argument("--device", required=True)
    parser.add_argument("--prepared-data", type=Path, help="Import a complete, fingerprint-verified CPU dataset into a new run")
    parser.add_argument("--prepared-validation-index", type=Path,
                        help="Reuse verified CPU validation index bytes; all model embeddings are still freshly encoded")
    parser.add_argument("--validation-graph-cache", type=Path, help="Reuse fully audited fixed validation molecule graphs")
    parser.add_argument("--optimize-alignment", action="store_true", help="Full validation baseline then one alignment seed42 selected by retrieval; no test/rerank matrix")
    parser.add_argument("--baseline-checkpoint", type=Path, help="Frozen v1.5 seed42 baseline for the alignment optimization branch")
    parser.add_argument("--checkpoint-model-config", action="store_true",
                        help="Build the baseline from its own verified model configuration, sharing the full data protocol")
    parser.add_argument('--molecule-input', choices=('gine', 'fingerprint', 'gine_fingerprint'), default='gine')
    parser.add_argument('--fingerprint-training-index', type=Path)
    parser.add_argument('--training-fingerprint-cache', type=Path)
    parser.add_argument('--validation-fingerprint-cache', type=Path)
    parser.add_argument('--baseline-fingerprint-cache', type=Path)
    parser.add_argument('--spectrum-metadata-cache', type=Path)
    parser.add_argument('--spectrum-condition-cache', type=Path)
    parser.add_argument('--spectrum-target-cache', type=Path)
    parser.add_argument('--spectrum-pretraining-input', type=Path,
                        help='Pinned train-only CPU input check; run original-spectrum pretraining and audit before alignment')
    parser.add_argument('--prepared-spectrum-pretraining', type=Path,
                        help='Explicitly reuse a completed audited bundle in a NEW run; requires its original CPU input check')
    parser.add_argument('--baseline-spectrum-metadata-cache', type=Path)
    parser.add_argument('--baseline-spectrum-condition-cache', type=Path)
    parser.add_argument("--alignment-batching", choices=["random", "mass_blocks"],
                        help="Optimization trial: override only the training batch assembly; block size comes from params.yaml")
    parser.add_argument("--alignment-mol-augmentation", action=argparse.BooleanOptionalAction, default=None,
                        help="Optimization trial: --no-alignment-mol-augmentation disables graph perturbations only")
    parser.add_argument("--alignment-training-candidates", type=Path,
                        help="Opt in to natural candidate supervision using fully audited training metadata")
    parser.add_argument('--candidate-partition-correction', action='store_true',
                        help='Opt in to the registered uniform-identity candidate partition correction')
    parser.add_argument('--score-pool-training', action='store_true',
                        help='Explicitly opt in to A22 model-score-pool natural candidate training')
    parser.add_argument('--score-pool-training-input', type=Path,
                        help='Reuse a complete A22 score-pool input receipt after independent CPU preparation')
    parser.add_argument('--score-pool-graph-cache', type=Path,
                        help='Audited complete train graph cache used by the A22 refresh scorer')
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-preflight", action="store_true")
    args = parser.parse_args(argv)
    fp_paths = (args.fingerprint_training_index, args.training_fingerprint_cache, args.validation_fingerprint_cache)
    uses_fingerprints = args.molecule_input in ('fingerprint', 'gine_fingerprint')
    if (uses_fingerprints != any(fp_paths) or (uses_fingerprints and not all(fp_paths))):
        parser.error('Fingerprint model requires all three explicit fixed-input paths')
    if uses_fingerprints and (not args.optimize_alignment or args.prepared_data is None
                                                or args.prepared_validation_index is None):
        parser.error('Fingerprint optimization requires complete prepared data and validation index')
    if args.baseline_fingerprint_cache and not (args.checkpoint_model_config or uses_fingerprints):
        parser.error('Baseline fingerprints require independent model loading')
    for key in ('fingerprint_training_index', 'training_fingerprint_cache', 'validation_fingerprint_cache',
                'baseline_fingerprint_cache', 'spectrum_metadata_cache', 'spectrum_condition_cache',
                'baseline_spectrum_metadata_cache', 'baseline_spectrum_condition_cache', 'spectrum_target_cache',
                'spectrum_pretraining_input', 'prepared_spectrum_pretraining', 'score_pool_training_input',
                'score_pool_graph_cache'):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).expanduser().resolve())
    try:
        validate_gpu_arguments(args, matching_single=True)
    except ValueError as error:
        parser.error(str(error))
    for name in ("source_dir", "legacy_tsv", "output_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.prepared_data is not None:
        args.prepared_data = args.prepared_data.expanduser().resolve()
    if args.prepared_validation_index is not None:
        args.prepared_validation_index = args.prepared_validation_index.expanduser().resolve()
        if not args.optimize_alignment or args.prepared_data is None:
            parser.error("--prepared-validation-index requires --optimize-alignment and --prepared-data")
    if args.baseline_checkpoint is not None:
        args.baseline_checkpoint = args.baseline_checkpoint.expanduser().resolve()
    if args.validation_graph_cache is not None:
        args.validation_graph_cache = args.validation_graph_cache.expanduser().resolve()
        if args.prepared_validation_index is None:
            parser.error("--validation-graph-cache requires --prepared-validation-index")
    if args.alignment_training_candidates is not None:
        args.alignment_training_candidates = args.alignment_training_candidates.expanduser().resolve()
        if not args.optimize_alignment or args.prepared_data is None:
            parser.error("--alignment-training-candidates requires --optimize-alignment and --prepared-data")
    if args.score_pool_training_input is not None and not args.optimize_alignment:
        parser.error("--score-pool-training-input requires --optimize-alignment")
    if args.score_pool_training_input is not None and not args.score_pool_training:
        parser.error("--score-pool-training-input requires explicit --score-pool-training")
    if args.score_pool_graph_cache is not None and not args.optimize_alignment:
        parser.error("--score-pool-graph-cache requires --optimize-alignment")
    if args.score_pool_graph_cache is not None and not (args.score_pool_training or args.score_pool_training_input):
        parser.error("--score-pool-graph-cache requires explicit score-pool opt-in")
    if args.score_pool_training and args.score_pool_training_input is None and args.score_pool_graph_cache is None:
        parser.error("--score-pool-training requires --score-pool-graph-cache or --score-pool-training-input")
    if args.optimize_alignment != (args.baseline_checkpoint is not None):
        parser.error("--optimize-alignment and --baseline-checkpoint must be provided together")
    if args.alignment_batching is not None and not args.optimize_alignment:
        parser.error("--alignment-batching requires --optimize-alignment")
    if args.alignment_mol_augmentation is not None and not args.optimize_alignment:
        parser.error("--alignment-mol-augmentation requires --optimize-alignment")
    manifest = preflight(args)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output_root / "inputs_and_commands.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("v1.5 preflight fingerprint changed")
        if not path.exists():
            write_json(path, manifest)
        if args.write_preflight:
            print(f"Saved v1.5 preflight: {path}; no CPU preparation or GPU work started")
            return
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.FileHandler(args.output_root / "runner.log"), logging.StreamHandler()])
        execute(args, manifest)


if __name__ == "__main__":
    main()
