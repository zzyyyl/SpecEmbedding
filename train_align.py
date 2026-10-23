import argparse
import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from rdkit import rdBase
from torch.utils.data import DataLoader

from SpecEmbedding.config import config
from SpecEmbedding.data.datasets_adduct import (
    AdductAlignmentDataset,
    SpectrumConditionAlignmentDataset,
    adduct_align_collate_fn,
    bind_candidate_adducts,
    bind_candidate_spectrum_conditions,
    spectrum_condition_align_collate_fn,
)
from SpecEmbedding.data.datasets_align import AlignGraphDataset, align_collate_fn
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, candidate_align_collate_fn
from SpecEmbedding.data.datasets_fingerprint import (
    CandidateFingerprintDataset,
    FingerprintAlignmentDataset,
    candidate_fingerprint_collate_fn,
    fingerprint_align_collate_fn,
)
from SpecEmbedding.data.datasets_graph_fingerprint import (
    CandidateGraphFingerprintDataset,
    GraphFingerprintAlignmentDataset,
)
from SpecEmbedding.data.overlap import filter_classified_validation
from SpecEmbedding.loss_align import (
    LEGACY_INBATCH_LOSS,
    POSITIVE_MEAN_SIGMOID_LOSS,
    resolve_inbatch_loss_binding,
)
from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
from SpecEmbedding.models_precursor_delta import build_spectrum_encoder
from SpecEmbedding.models_spectrum_aux import attach_spectrum_auxiliary, auxiliary_model_settings
from SpecEmbedding.models_spectrum_conditioning import condition_initialization_descriptor
from SpecEmbedding.trainer.trainer import set_seed
from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.trainer.trainer_candidates import (
    CandidateDistillation,
    CandidateTrainerAlign,
    validate_candidate_distillation_settings,
)
from SpecEmbedding.trainer.trainer_score_pool import ScorePoolCandidateTrainerAlign
from SpecEmbedding.trainer.trainer_spectrum_aux import SpectrumAuxiliaryTrainer
from SpecEmbedding.utils.adduct_alignment_inputs import (
    adduct_model_settings,
    load_spectrum_metadata,
    spectrum_metadata_files,
)
from SpecEmbedding.utils.adduct_metadata import SpectrumMetadata
from SpecEmbedding.utils.alignment_initialization import (
    load_alignment_parent,
    validate_alignment_initialization,
    write_alignment_initialization_receipt,
)
from SpecEmbedding.utils.alignment_initialization import (
    write_optimizer_initialization_receipt as _write_optimizer_initialization_receipt,
)
from SpecEmbedding.utils.candidate_distillation_inputs import read_candidate_distillation_manifest
from SpecEmbedding.utils.candidate_training import (
    read_candidate_training_input,
    validate_candidate_sampling_binding,
    validate_candidate_settings,
)
from SpecEmbedding.utils.fingerprint_alignment_inputs import load_alignment_fingerprints
from SpecEmbedding.utils.fingerprint_validation import FingerprintRetrievalValidator
from SpecEmbedding.utils.formal_alignment import build_formal_alignment, fingerprint_input_bits, formal_model_type
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.graph_fingerprint_validation import GraphFingerprintRetrievalValidator
from SpecEmbedding.utils.graphormer_runtime import (
    graphormer_relation_runtime_from_configured as _graphormer_relation_runtime_from_configured,
)
from SpecEmbedding.utils.graphormer_runtime import (
    validate_graphormer_recipe as _validate_graphormer_recipe,
)
from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler, molecular_exact_masses
from SpecEmbedding.utils.massspecgym_v15 import classified_full_spectra
from SpecEmbedding.utils.model import SiameseModel
from SpecEmbedding.utils.providers import get_provider
from SpecEmbedding.utils.retrieval_validation import (
    AlignmentRetrievalValidator,
    load_validation_graph_cache,
    load_validation_index,
)
from SpecEmbedding.utils.runtime import resolve_device, setup_logging, startup_logging
from SpecEmbedding.utils.score_pool_alignment_inputs import (
    ScorePoolAlignmentInputs,
    build_score_pool_spectrum_dataset,
    read_score_pool_alignment_input,
    validate_score_pool_settings,
)
from SpecEmbedding.utils.spectrum_auxiliary_inputs import auxiliary_training_weight
from SpecEmbedding.utils.spectrum_condition_metadata import (
    SpectrumConditionMetadata,
    condition_metadata_files,
    condition_model_settings,
    load_spectrum_condition_cache,
)
from SpecEmbedding.utils.spectrum_pretraining import (
    initialization_protocol,
    initialize_spectrum,
    read_pretraining_bundle,
)
from SpecEmbedding.utils.spectrum_targets import SpectrumTargetCache, load_spectrum_target_cache
from SpecEmbedding.utils.weight_averaging import (
    canonical_state_dict_sha256,
    parameter_names_sha256,
    state_tensor_sha256,
    validate_weight_averaging_settings,
)
from train import add_base_argument, get_classified_data


def seed_worker(worker_id):
    from SpecEmbedding.utils.task_memory_budget import protect_current_worker

    protect_current_worker()
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


_A34_EXCLUDE_VAL_QUERY_INDICES = (7686, 7687, 7688, 8464, 8465, 8466)


def _graphormer_relation_runtime():
    """Require the explicit A33 training relation/cache contract from params."""
    return _graphormer_relation_runtime_from_configured(
        getattr(config.train.align, "graphormer_relations", None),
        config.model.graphormer.to_dict(),
        "train.align.graphormer_relations",
    )


def _graphormer_validation_relation_runtime():
    """Require a separately recorded, explicit A33 validation cache contract."""
    return _graphormer_relation_runtime_from_configured(
        getattr(config.retrieval_validation, "graphormer_relations", None),
        config.model.graphormer.to_dict(),
        "retrieval_validation.graphormer_relations",
    )


def _graphormer_runtime_pair():
    """Bind train and validation relation semantics before any dataset is built."""
    train_runtime = _graphormer_relation_runtime()
    validation_runtime = _graphormer_validation_relation_runtime()
    if train_runtime[0].as_config_dict() != validation_runtime[0].as_config_dict():
        raise ValueError("Graphormer train and validation relation settings differ")
    return {"train": train_runtime, "validation": validation_runtime}


def _graphormer_runtime_receipt(runtime):
    settings, cache = runtime
    return {
        "settings": settings.as_dict(),
        "cache_max_bytes": cache.max_bytes,
        "implementation_fingerprint": cache.implementation_fingerprint,
    }


def _has_pairwise_attention(model_settings):
    spectrum_settings = model_settings.get("spec_encoder") if isinstance(model_settings, dict) else None
    return isinstance(spectrum_settings, dict) and "pairwise_attention" in spectrum_settings


def _section_enabled(settings):
    return isinstance(settings, dict) and settings.get("enabled") is True


def _setting_value(settings, name):
    if isinstance(settings, dict):
        return settings.get(name)
    return getattr(settings, name, None)


def _validate_pairwise_attention_recipe(
    *,
    model_settings,
    align_settings,
    batch_size,
    lr,
    seed,
    expected_seed,
    retrieval_spec_batch_size,
    tokenizer_max_len,
    augmentation_settings,
    formal_fulltrain,
    retrieval_bound,
    fresh_spectrum,
    fresh_alignment,
    candidate_input_bound,
    additional_mechanism=False,
    selection_metadata=None,
    require_selection_metadata=True,
):
    """Pin A34 to the fresh, full A12 natural-candidate training protocol."""

    if not _has_pairwise_attention(model_settings):
        return False

    model_kind = formal_model_type(model_settings)
    spectrum_settings = model_settings["spec_encoder"]
    pair_settings = spectrum_settings["pairwise_attention"]
    expected_spectrum_settings = {
        "embedding_dim": 512,
        "n_head": 16,
        "n_layer": 4,
        "dim_feedward": 512,
        "dim_target": 512,
        "feedward_activation": "selu",
    }
    expected_molecule_settings = {
        "emb_dim": 128,
        "n_layers": 4,
        "dropout_rate": 0.2,
        "size_feature_dim": 32,
        "norm_type": "layernorm",
        "norm_eps": 1e-5,
        "graph_policy": "rdkit_sanitized",
    }
    expected_alignment_model_settings = {"final_dim": 512, "dropout_rate": 0.2, "tau": 0.07}
    expected_augmentation = {
        "prob": 0.5,
        "removal_max": 0.2,
        "removal_intensity": 0.3,
        "rate_intensity": 0.15,
        "node_drop_rate": 0.1,
        "edge_mask_rate": 0.1,
        "edge_mask_mode": "independent_rows",
    }
    candidate_settings = align_settings.get("candidate_supervision", {})
    selection_audit = (
        selection_metadata.get("fulltrain_audit", {})
        if isinstance(selection_metadata, dict)
        else {}
    )
    if not isinstance(selection_audit, dict):
        selection_audit = {}
    audit_exclusion_report = selection_audit.get("validation_exclusion_report", {})
    if not isinstance(audit_exclusion_report, dict):
        audit_exclusion_report = {}
    manifest_sha256 = selection_audit.get("dataset_manifest_sha256")
    selection_is_full = (
        isinstance(selection_metadata, dict)
        and selection_metadata.get("dataset_type") == "massspecgym"
        and selection_metadata.get("exclude_val_query_indices") == list(_A34_EXCLUDE_VAL_QUERY_INDICES)
        and selection_audit.get("formal_fulltrain") is True
        and selection_audit.get("formal_profile") is not True
        and selection_audit.get("simulation_subset") is None
        and selection_audit.get("dataset_version") == "1.5"
        and selection_audit.get("expected_epoch_counts") == {"train": 194119, "val": 19423}
        and selection_audit.get("label_identity") == "2D InChIKey connectivity"
        and isinstance(manifest_sha256, str)
        and len(manifest_sha256) == 64
        and all(char in "0123456789abcdef" for char in manifest_sha256)
        and audit_exclusion_report.get("query_indices") == list(_A34_EXCLUDE_VAL_QUERY_INDICES)
    )
    direct_selection_is_full = selection_is_full or (
        not require_selection_metadata and selection_metadata is None
    )
    inbatch_loss, _ = resolve_inbatch_loss_binding(model_settings, align_settings)
    forbidden_config = any(
        _section_enabled(align_settings.get(section))
        for section in (
            "weight_averaging",
            "candidate_distillation",
            "score_pool_training",
            "parent_initialization",
        )
    ) or bool(align_settings.get("spectrum_initialization"))

    if (
        model_kind != "gine"
        or not formal_fulltrain
        or not retrieval_bound
        or not direct_selection_is_full
        or not fresh_spectrum
        or not fresh_alignment
        or not candidate_input_bound
        or additional_mechanism
        or forbidden_config
        or inbatch_loss != LEGACY_INBATCH_LOSS
        or seed != 42
        or expected_seed != 42
        or type(retrieval_spec_batch_size) is not int
        or not 0 < retrieval_spec_batch_size <= pair_settings["max_batch_size"]
        or tokenizer_max_len != 100
        or {key: spectrum_settings.get(key) for key in expected_spectrum_settings}
        != expected_spectrum_settings
        or model_settings.get("mol_encoder") != expected_molecule_settings
        or model_settings.get("align") != expected_alignment_model_settings
        or augmentation_settings != expected_augmentation
        or pair_settings.get("init_seed") != 34042
        or pair_settings.get("initialization") != "zero_head_projection"
        or batch_size != 128
        or batch_size > pair_settings["max_batch_size"]
        or pair_settings["max_batch_size"] != 128
        or pair_settings["max_tokens"] != 100
        or lr != 1e-4
        or align_settings.get("lr") != 1e-4
        or align_settings.get("weight_decay") != 1e-4
        or align_settings.get("batch_size") != 128
        or align_settings.get("batching") != "mass_blocks"
        or align_settings.get("mass_block_size") != 32
        or align_settings.get("epochs_stage1") != 50
        or align_settings.get("epochs_stage2") != 100
        or align_settings.get("patience") != 5
        or align_settings.get("metric_for_best") != "validation_top1_then_mrr"
        or not isinstance(candidate_settings, dict)
        or candidate_settings.get("enabled") is not True
        or candidate_settings.get("negative_count") != 16
        or candidate_settings.get("loss_weight") != 2
        or "sampling" in candidate_settings
        or "partition_correction" in candidate_settings
    ):
        raise ValueError(
            "pairwise_attention requires fresh formal plain-GINE training with full retrieval selection, "
            "batch128 mass_blocks/32, natural 16-candidate supervision at weight 2, "
            "the A12 tower, augmentation, tau=0.07, weight_decay=1e-4, retrieval spec_batch_size<=128, "
            "lr=1e-4, seed=42, cosine T_max=100, patience=5, and no continuation or stacked mechanisms"
        )
    return True


def _score_pool_settings():
    configured = getattr(config.train.align, "score_pool_training", None)
    if configured is None:
        return None
    return validate_score_pool_settings(configured.to_dict())


def _build_score_pool_refresher(score_pool_inputs, *, spectrum_dataset, device, formal_fulltrain):
    """Construct the A22 scorer lazily so legacy imports stay unchanged."""

    try:
        from SpecEmbedding.utils.score_pool_alignment_inputs import build_score_pool_refresher

        return build_score_pool_refresher(
            score_pool_inputs,
            spectrum_dataset=spectrum_dataset,
            config_path=os.environ.get("SPECEMBEDDING_CONFIG"),
            strict_cuda=bool(formal_fulltrain and torch.device(device).type == "cuda"),
        )
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "A22 score-pool training requires the verified score_pool_refresh implementation"
        ) from error


def _state_dict_sha256(state_dict):
    """Hash a complete tensor state without changing device, dtype, or RNG."""

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Model state entry is not a tensor: {name}")
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        # Scalar parameters (for example logit_scale) have no dimension and
        # cannot be viewed directly as uint8.  Flattening preserves the exact
        # bytes for scalars, vectors, and tensors while keeping this digest
        # independent of the caller's device and RNG state.
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def train_align(
    train_data: dict,
    train_keys: list,
    val_data: dict,
    val_keys: list,
    spec_encoder: SiameseModel,
    batch_size: int = config.train.align.batch_size,
    lr: float = config.train.align.lr,
    save_dir: str = config.general.save_dir,
    graph_cache_size: int = config.train.align.graph_cache_size,
    mol_norm_type: str = getattr(config.model.mol_encoder, "norm_type", "layernorm"),
    mol_norm_eps: float = getattr(config.model.mol_encoder, "norm_eps", 1e-5),
    device: str | torch.device | None = None,
    selection_metadata: dict | None = None,
    seed: int = config.general.seed,
    formal_fulltrain: bool = False,
    retrieval_validator=None,
    training_candidates=None,
    candidate_input_receipt=None,
    score_pool_inputs: ScorePoolAlignmentInputs | None = None,
    score_pool_input_fingerprint: dict | None = None,
    score_pool_refresher=None,
    score_pool_refresh_root=None,
    fingerprint_inputs=None,
    fingerprint_smiles=None,
    spectrum_metadata=None,
    spectrum_condition_metadata=None,
    spectrum_targets=None,
    spectrum_initialization=None,
    alignment_initialization=None,
    candidate_distillation: CandidateDistillation | None = None,
    graphormer_runtime=None,
    negative_graph_cache=None,
):
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    model_settings = config.model.to_dict()
    align_settings = config.train.align.to_dict()
    if _has_pairwise_attention(model_settings):
        simulation_settings = getattr(config, "simulation_subset", None)
        simulation_subset_enabled = bool(
            simulation_settings and simulation_settings.to_dict().get("enabled", False)
        )
        additional_mechanism = simulation_subset_enabled or any(
            value is not None
            for value in (
                score_pool_inputs,
                score_pool_input_fingerprint,
                score_pool_refresher,
                score_pool_refresh_root,
                fingerprint_inputs,
                fingerprint_smiles,
                spectrum_metadata,
                spectrum_condition_metadata,
                spectrum_targets,
                candidate_distillation,
                graphormer_runtime,
            )
        )
        parent_configured = _section_enabled(align_settings.get("parent_initialization"))
        validator_settings = getattr(retrieval_validator, "settings", None)
        _validate_pairwise_attention_recipe(
            model_settings=model_settings,
            align_settings=align_settings,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            expected_seed=config.fulltrain.v15.alignment_seed,
            retrieval_spec_batch_size=_setting_value(validator_settings, "spec_batch_size"),
            tokenizer_max_len=config.data.tokenizer.max_len,
            augmentation_settings=config.augmentation.to_dict(),
            formal_fulltrain=formal_fulltrain,
            retrieval_bound=isinstance(retrieval_validator, AlignmentRetrievalValidator),
            fresh_spectrum=spec_encoder is None and spectrum_initialization is None,
            fresh_alignment=not parent_configured and alignment_initialization is None,
            candidate_input_bound=(training_candidates is not None and candidate_input_receipt is not None),
            additional_mechanism=additional_mechanism,
            selection_metadata=selection_metadata,
        )

    configured_weight_averaging = getattr(config.train.align, "weight_averaging", None)
    weight_averaging = validate_weight_averaging_settings(
        configured_weight_averaging.to_dict() if configured_weight_averaging is not None else None
    )
    if weight_averaging["enabled"]:
        audit = (selection_metadata or {}).get("fulltrain_audit", {})
        simulation_settings = getattr(config, "simulation_subset", None)
        simulation_enabled = bool(simulation_settings and simulation_settings.to_dict().get("enabled", False))
        if (not formal_fulltrain or retrieval_validator is None or spec_encoder is not None
                or getattr(config.model, "type", "gine") != "gine"
                or audit.get("formal_fulltrain") is not True or audit.get("formal_profile") is True
                or audit.get("simulation_subset") is not None
                or simulation_enabled):
            raise ValueError("A23 weight averaging requires the original fresh full GINE protocol")
    candidate_settings = config.train.align.candidate_supervision.to_dict()
    validate_candidate_settings(candidate_settings)
    configured_parent_initialization = getattr(config.train.align, "parent_initialization", None)
    if alignment_initialization is None:
        parent_settings = (configured_parent_initialization.to_dict()
                           if configured_parent_initialization is not None else {
                               "enabled": False,
                               "parent_checkpoint": None,
                               "parent_checkpoint_sha256": None,
                               "parent_selection": None,
                               "parent_selection_sha256": None,
                               "optimizer_reset": True,
                           })
    else:
        parent_settings = alignment_initialization
    parent_binding = validate_alignment_initialization(parent_settings, model_config=config.model.to_dict())
    parent_initialization_enabled = parent_binding["enabled"]
    configured_distillation = getattr(config.train.align, "candidate_distillation", None)
    distillation_settings = validate_candidate_distillation_settings(
        configured_distillation.to_dict() if configured_distillation is not None else None
    )
    if distillation_settings["enabled"] != (candidate_distillation is not None):
        raise ValueError("Candidate distillation requires matching configuration and verified teacher binding")
    if distillation_settings["enabled"] and not candidate_settings["enabled"]:
        raise ValueError("Candidate distillation requires natural candidate supervision")
    if candidate_distillation is not None and not isinstance(candidate_distillation, CandidateDistillation):
        raise ValueError("candidate_distillation must be a verified CandidateDistillation binding")
    if parent_initialization_enabled and (
            batch_size != 128 or float(lr) != 1e-4
            or config.train.align.epochs_stage2 != 100
            or config.train.align.patience != 5
            or not candidate_settings["enabled"]
            or candidate_settings["negative_count"] != 16
            or candidate_settings["loss_weight"] != 2
            or "sampling" in candidate_settings
            or "partition_correction" in candidate_settings):
        raise ValueError("A31/A32 parent continuation requires the fixed natural 16, lr=1e-4, 100/Tmax100, patience=5 recipe")
    score_pool_settings = _score_pool_settings()
    score_pool_enabled = bool(score_pool_settings and score_pool_settings["enabled"])
    if weight_averaging["enabled"] and (
        not candidate_settings["enabled"] or candidate_settings["negative_count"] != 16
        or candidate_settings["loss_weight"] != 2 or score_pool_enabled
        or config.train.align.batch_size != 128 or config.train.align.batching != "mass_blocks"
        or config.train.align.mass_block_size != 32
    ):
        raise ValueError("A23 weight averaging requires the audited natural candidate recipe")
    if score_pool_enabled and score_pool_inputs is None:
        raise ValueError("Enabled score-pool training requires a verified score-pool input receipt")
    if not score_pool_enabled and score_pool_inputs is not None:
        raise ValueError("Unexpected score-pool input in an inactive run")
    if score_pool_enabled:
        if not isinstance(score_pool_inputs, ScorePoolAlignmentInputs):
            raise ValueError("Score-pool training requires ScorePoolAlignmentInputs")
        if not candidate_settings["enabled"]:
            raise ValueError("Score-pool training requires natural candidate supervision")
        if "sampling" in candidate_settings or "partition_correction" in candidate_settings:
            raise ValueError("Score-pool training cannot combine structural or partition candidate sampling")
        if dict(score_pool_inputs.settings) != score_pool_settings:
            raise ValueError("Score-pool input settings differ from the runtime configuration")
        if (score_pool_inputs.training_candidates.negative_count != candidate_settings["negative_count"]
                or candidate_settings["negative_count"] != score_pool_settings["negative_count"]
                or candidate_settings["loss_weight"] != score_pool_settings["candidate_loss_weight"]):
            raise ValueError("Score-pool candidate budget/loss weight differs from the pinned A22 preset")
        if score_pool_refresh_root is None and score_pool_refresher is not None:
            raise ValueError("A score-pool refresher requires an explicit refresh root")
    if candidate_settings["enabled"] != (training_candidates is not None):
        raise ValueError("Candidate supervision requires both enabled configuration and verified input")
    if candidate_settings["enabled"] and (
        not formal_fulltrain or retrieval_validator is None or spec_encoder is not None or candidate_input_receipt is None
    ):
        raise ValueError("Candidate supervision requires formal fresh training and full retrieval selection")
    if not candidate_settings["enabled"] and candidate_input_receipt is not None:
        raise ValueError("Unexpected candidate input in an inactive run")
    if score_pool_enabled and (not formal_fulltrain or retrieval_validator is None or spec_encoder is not None):
        raise ValueError("Score-pool training requires fresh formal training and full retrieval selection")
    initialization_mode = getattr(config.train.align, 'spectrum_initialization', None)
    if initialization_mode not in (None, 'clean_pretraining_v1') or bool(initialization_mode) != (spectrum_initialization is not None):
        raise ValueError('Clean spectrum initialization requires both its explicit mode and audited bundle')
    if spectrum_initialization is not None:
        model_fields = set(config.model.to_dict()) - {'type'}
        if (not formal_fulltrain or retrieval_validator is None or spec_encoder is not None
                or not candidate_settings['enabled'] or getattr(config.model, 'type', 'gine') != 'gine'
                or model_fields != {'spec_encoder', 'mol_encoder', 'align'}
                or set(config.model.spec_encoder.to_dict()) != {'embedding_dim', 'n_head', 'n_layer',
                                                               'dim_feedward', 'dim_target', 'feedward_activation'}):
            raise ValueError('Clean spectrum initialization requires the registered original GINE candidate model')
    auxiliary_settings = auxiliary_model_settings(config.model.to_dict())
    auxiliary_weight = auxiliary_training_weight(config.model.to_dict(), config.train.align.to_dict())
    if score_pool_enabled and auxiliary_settings is not None:
        raise ValueError("A22 score-pool training cannot combine spectrum auxiliary supervision")
    if (auxiliary_settings is not None) != (spectrum_targets is not None):
        raise ValueError('Auxiliary training requires explicit model, weight and full target cache together')
    if auxiliary_settings is not None:
        if (not formal_fulltrain or retrieval_validator is None or spec_encoder is not None
                or not candidate_settings['enabled'] or not isinstance(spectrum_targets, SpectrumTargetCache)):
            raise ValueError('Spectrum auxiliary requires fresh full candidate training and retrieval selection')
        source = spectrum_targets.provenance['source']
        if (source['settings'] != auxiliary_settings['target']
                or source['dataset_manifest_sha256'] != selection_metadata['fulltrain_audit']['dataset_manifest_sha256']
                or source['tokenizer_config'] != config.data.tokenizer.to_dict()
                or source['exclude_val_query_indices'] != selection_metadata['exclude_val_query_indices']
                or source['queries'] != selection_metadata['fulltrain_audit']['expected_epoch_counts']['train']):
            raise ValueError('Spectrum auxiliary targets disagree with the actual full training protocol')
        formal_model_type(config.model.to_dict())
    graph_context = hasattr(config.model, 'graph_global_context')
    if graph_context:
        if (not formal_fulltrain or retrieval_validator is None or spec_encoder is not None
                or not candidate_settings['enabled']):
            raise ValueError('Graph context requires fresh full candidate training and bound validation')
        formal_model_type(config.model.to_dict())
        if mol_norm_type != config.model.mol_encoder.norm_type or mol_norm_eps != config.model.mol_encoder.norm_eps:
            raise ValueError('Graph context normalization must match the pinned molecular configuration')
    if score_pool_enabled:
        if training_candidates is None or training_candidates.metadata is not score_pool_inputs.base_candidates.metadata:
            raise ValueError('Score-pool adapter is not bound to the verified candidate input')
        training_candidates = score_pool_inputs.training_candidates
    if candidate_settings['enabled']:
        validate_candidate_sampling_binding(training_candidates, candidate_settings, candidate_input_receipt)
    adduct_settings = adduct_model_settings(config.model.to_dict())
    if (adduct_settings is not None) != (spectrum_metadata is not None):
        raise ValueError('Adduct conditioning requires both explicit configuration and complete metadata inputs')
    metadata_receipts = None
    if adduct_settings is not None:
        if (not formal_fulltrain or retrieval_validator is None or spec_encoder is not None
                or not candidate_settings['enabled'] or set(spectrum_metadata) != {'train', 'val'}
                or any(not isinstance(item, SpectrumMetadata) for item in spectrum_metadata.values())):
            raise ValueError('Adduct conditioning requires fresh full candidate training and bound validation')
        formal_model_type(config.model.to_dict())
        metadata_receipts = {split: item.provenance for split, item in spectrum_metadata.items()}
        spectrum_metadata_files(metadata_receipts)
        if (metadata_receipts['train']['source']['settings'] != adduct_settings
                or getattr(retrieval_validator, 'spectrum_metadata_fingerprint', None) != metadata_receipts['val']
                or selection_metadata.get('spectrum_metadata', metadata_receipts) != metadata_receipts):
            raise ValueError('Adduct model, selection and validation metadata bindings disagree')
    kind = getattr(config.model, 'type', 'gine')
    fingerprint_model = kind == 'fingerprint'
    uses_fingerprints = kind in ('fingerprint', 'gine_fingerprint')
    graphormer_model = kind == 'graphormer'
    if kind not in ('gine', 'fingerprint', 'gine_fingerprint', 'graphormer'):
        raise ValueError('Unknown alignment model type')
    if graphormer_model:
        _validate_graphormer_recipe(
            batch_size=batch_size,
            align_settings=config.train.align.to_dict(),
            candidate_settings=candidate_settings,
            augmentation_settings=config.augmentation.to_dict(),
            score_pool_enabled=score_pool_enabled,
        )
        formal_model_type(config.model.to_dict())
        if spec_encoder is not None or fingerprint_inputs is not None or fingerprint_smiles is not None:
            raise ValueError('Graphormer alignment requires fresh spectrum construction and graph inputs')
    if parent_initialization_enabled:
        if (kind != 'gine' or spec_encoder is not None or uses_fingerprints
                or score_pool_enabled or spectrum_initialization is not None
                or hasattr(config.model, 'graph_global_context')
                or hasattr(config.model, 'spectrum_auxiliary')
                or hasattr(config.model, 'spectrum_conditioning')
                or hasattr(config.model, 'inbatch_sigmoid')):
            raise ValueError("Alignment parent initialization is supported only for fresh plain GINE construction")
        if not formal_fulltrain or retrieval_validator is None:
            raise ValueError("Alignment parent initialization requires formal full training and validation binding")
    if parent_initialization_enabled and selection_metadata is None:
        raise ValueError("Alignment parent initialization requires selection metadata for its receipt")
    inbatch_loss, inbatch_sigmoid_settings = resolve_inbatch_loss_binding(
        config.model.to_dict(), config.train.align.to_dict())
    condition_settings = condition_model_settings(config.model.to_dict())
    if (condition_settings is not None) != (spectrum_condition_metadata is not None):
        raise ValueError('Global spectrum conditioning requires both explicit configuration and complete metadata inputs')
    condition_receipts = None
    if condition_settings is not None:
        if (kind != 'gine' or not formal_fulltrain or retrieval_validator is None or spec_encoder is not None
                or not candidate_settings['enabled'] or set(spectrum_condition_metadata) != {'train', 'val'}
                or any(not isinstance(item, SpectrumConditionMetadata)
                       for item in spectrum_condition_metadata.values())):
            raise ValueError('Global spectrum conditioning requires fresh full GINE candidate training and validation')
        if adduct_settings is not None:
            raise ValueError('Global spectrum conditioning cannot combine with peak-level adduct conditioning')
        formal_model_type(config.model.to_dict())
        condition_receipts = {split: item.provenance for split, item in spectrum_condition_metadata.items()}
        condition_metadata_files(condition_receipts)
        if (condition_receipts['train']['source']['settings'] != condition_settings
                or getattr(retrieval_validator, 'spectrum_condition_metadata_fingerprint', None)
                != condition_receipts['val']
                or selection_metadata.get('spectrum_condition_metadata', condition_receipts) != condition_receipts):
            raise ValueError('Global spectrum condition model, selection and validation metadata bindings disagree')
    if inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS:
        if (kind != 'gine' or not formal_fulltrain or retrieval_validator is None
                or spec_encoder is not None or not candidate_settings['enabled']
                or score_pool_enabled or weight_averaging['enabled']
                or auxiliary_settings is not None or adduct_settings is not None
                or condition_settings is not None or hasattr(config.model, 'graph_global_context')
                or uses_fingerprints):
            raise ValueError('A29 positive-mean sigmoid requires the fresh plain GINE candidate protocol')
        formal_model_type(config.model.to_dict())
    if distillation_settings["enabled"] and (
            kind != "gine" or score_pool_enabled or auxiliary_settings is not None
            or adduct_settings is not None or condition_settings is not None
            or inbatch_loss != LEGACY_INBATCH_LOSS or weight_averaging["enabled"]
            or spectrum_initialization is not None or hasattr(config.model, "graph_global_context")
            or spec_encoder is not None):
        raise ValueError("Candidate distillation is supported only by the plain natural candidate trainer")
    if score_pool_enabled and kind != 'gine':
        raise ValueError('A22 score-pool training is pinned to the original GINE alignment model')
    if score_pool_enabled and getattr(config.train.align, 'spectrum_initialization', None) is not None:
        raise ValueError('A22 score-pool training cannot combine spectrum pretraining')
    if ((uses_fingerprints and (fingerprint_inputs is None or fingerprint_smiles is None))
            or (not uses_fingerprints and (fingerprint_inputs is not None or fingerprint_smiles is not None))):
        raise ValueError('Fingerprint model requires both complete train and validation inputs')
    if uses_fingerprints and (not formal_fulltrain or retrieval_validator is None or spec_encoder is not None):
        raise ValueError('Fingerprint alignment currently requires fresh formal training and full retrieval selection')
    if uses_fingerprints:
        if set(fingerprint_inputs) != {'train', 'validation'} or set(fingerprint_smiles) != {'train', 'validation'}:
            raise ValueError('Fingerprint model requires both complete train and validation inputs')
        if any(item['cache']['provenance']['options']['bits'] != fingerprint_input_bits(config.model.to_dict())
               for item in fingerprint_inputs.values()):
            raise ValueError('Fingerprint model width differs from its fixed inputs')
    if hasattr(config.model.spec_encoder, 'precursor_delta') and (
        not formal_fulltrain or retrieval_validator is None or spec_encoder is not None
    ):
        raise ValueError('Precursor delta training requires fresh formal training and full retrieval selection')
    if hasattr(config.model.spec_encoder, 'attention_pool'):
        if not formal_fulltrain or retrieval_validator is None or spec_encoder is not None:
            raise ValueError('Attention pooling requires fresh formal training and full retrieval selection')
        formal_model_type(config.model.to_dict())
    device = resolve_device(device)
    batching = config.train.align.batching
    if batching not in {"random", "mass_blocks"}:
        raise ValueError(f"Unknown alignment batching: {batching}")
    if batching == "mass_blocks" and not formal_fulltrain:
        raise ValueError("Mass-block batching requires full-spectrum alignment")
    epochs_stage1 = config.train.align.epochs_stage1
    epochs_stage2 = config.train.align.epochs_stage2

    logging.info("1. 初始化数据集与 DataLoader...")
    # 使用自定义的 AlignGraphDataset (继承自 TrainDataset)
    dataset_class = {'gine': AlignGraphDataset, 'graphormer': AlignGraphDataset,
                     'fingerprint': FingerprintAlignmentDataset,
                     'gine_fingerprint': GraphFingerprintAlignmentDataset}[kind]
    graphormer_settings = None
    train_graphormer_cache = val_graphormer_cache = None
    val_graphormer_settings = None
    if graphormer_model:
        relation_runtime = graphormer_runtime or _graphormer_runtime_pair()
        if set(relation_runtime) != {"train", "validation"}:
            raise ValueError("Graphormer relation runtime must contain separate train and validation bindings")
        train_graphormer_settings, train_graphormer_cache = relation_runtime["train"]
        val_graphormer_settings, val_graphormer_cache = relation_runtime["validation"]
        graphormer_settings = train_graphormer_settings
    def dataset_extra(split):
        if not uses_fingerprints:
            return {}
        receipt = fingerprint_inputs[split]['cache']
        return {'fingerprint_root': receipt['directory'], 'fingerprint_smiles': fingerprint_smiles[split],
                'fingerprint_provenance': receipt['provenance'],
                'dataset_manifest_sha256': selection_metadata['fulltrain_audit']['dataset_manifest_sha256']}
    train_dataset = dataset_class(
        data=train_data,
        keys=train_keys,
        n_views=1,
        is_augment=True,
        graph_cache_size=0 if fingerprint_model else graph_cache_size,
        full_spectra=formal_fulltrain,
        graph_policy=config.model.mol_encoder.graph_policy,
        **({'graphormer_settings': graphormer_settings, 'graphormer_cache': train_graphormer_cache}
           if graphormer_model else {}),
        **({"augment_config": config.augmentation.to_dict()} if formal_fulltrain else {}),
        **dataset_extra('train'),
    )
    val_dataset = dataset_class(
        data=val_data,
        keys=val_keys,
        n_views=1,
        is_augment=False,
        graph_cache_size=0 if fingerprint_model else graph_cache_size,
        full_spectra=formal_fulltrain,
        graph_policy=config.model.mol_encoder.graph_policy,
        **({'graphormer_settings': val_graphormer_settings, 'graphormer_cache': val_graphormer_cache}
           if graphormer_model else {}),
        **({"augment_config": config.augmentation.to_dict()} if formal_fulltrain else {}),
        **dataset_extra('validation'),
    )
    if formal_fulltrain:
        expected = selection_metadata["fulltrain_audit"]["expected_epoch_counts"]
        if len(train_dataset) != expected["train"] or len(val_dataset) != expected["val"]:
            raise ValueError("Formal alignment Dataset does not cover every eligible spectrum")
        # Fixed validation ordering mixes identities without resampling spectra each epoch.
        random.Random(seed).shuffle(val_dataset._spectrum_indices)
        logging.info("Formal alignment spectra: train=%s val=%s; validation permutation seed=%s", len(train_dataset), len(val_dataset), seed)
    score_pool_spectrum_dataset = None
    if score_pool_enabled:
        score_pool_spectrum_dataset, _ = build_score_pool_spectrum_dataset(train_dataset, score_pool_inputs)

    # Preserve the original single explicit generator: validation iteration is
    # part of the established stream and must advance it normally.
    g = torch.Generator()
    g.manual_seed(seed)

    # 必须使用 align_collate_fn 来组装 PyG 的 Graph Batch
    train_batching = {"batch_size": batch_size, "shuffle": True}
    if batching == "mass_blocks":
        smiles = [train_data[key][offset]["smiles"] for key, offset in train_dataset._spectrum_indices]
        sampler = MassBlockBatchSampler(molecular_exact_masses(smiles), batch_size=batch_size,
                                       block_size=config.train.align.mass_block_size, seed=seed)
        train_batching = {"batch_sampler": sampler}
        logging.info("Alignment mass blocks: queries=%s batch=%s block=%s mass_sha256=%s",
                     len(smiles), batch_size, config.train.align.mass_block_size, sampler.mass_sha256)
    if candidate_settings["enabled"]:
        candidate_dataset_class = {'gine': CandidateAlignDataset, 'graphormer': CandidateAlignDataset,
                                   'fingerprint': CandidateFingerprintDataset,
                                   'gine_fingerprint': CandidateGraphFingerprintDataset}[kind]
        train_dataset = candidate_dataset_class(
            train_dataset, training_candidates,
            dataset_manifest_sha256=selection_metadata["fulltrain_audit"]["dataset_manifest_sha256"],
            negative_count=candidate_settings["negative_count"], seed=seed,
            **({} if fingerprint_model else {'graph_cache_size': candidate_settings['graph_cache_size']}),
            **({'negative_graph_cache': negative_graph_cache}
               if kind == 'graphormer' and negative_graph_cache is not None else {}),
        )
        if (train_dataset.provenance["dataset_to_raw_query_sha256"]
                != candidate_input_receipt["dataset_to_raw_query_sha256"]):
            raise ValueError("Actual training query order differs from candidate input preflight")
        logging.info("Formal natural candidate supervision: %s", train_dataset.provenance)
    if spectrum_metadata is not None:
        bind_candidate_adducts(train_dataset, spectrum_metadata['train'])
        val_dataset = AdductAlignmentDataset(val_dataset, spectrum_metadata['val'])
    if spectrum_condition_metadata is not None:
        bind_candidate_spectrum_conditions(train_dataset, spectrum_condition_metadata['train'])
        val_dataset = SpectrumConditionAlignmentDataset(val_dataset, spectrum_condition_metadata['val'])
    paired_collate = fingerprint_align_collate_fn if fingerprint_model else align_collate_fn
    if spectrum_condition_metadata is not None:
        validation_collate = spectrum_condition_align_collate_fn
    else:
        validation_collate = adduct_align_collate_fn if spectrum_metadata is not None else paired_collate
    candidate_collate = candidate_fingerprint_collate_fn if fingerprint_model else candidate_align_collate_fn
    train_loader = DataLoader(
        train_dataset,
        **train_batching,
        collate_fn=candidate_collate if candidate_settings["enabled"] else paired_collate,
        num_workers=config.train.align.num_workers,
        worker_init_fn=seed_worker,
        generator=g
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=validation_collate,
        num_workers=config.train.align.num_workers,
        worker_init_fn=seed_worker,
        generator=g
    )

    logging.info("2. 初始化模型...")

    has_pretrained_spec = spec_encoder is not None
    if uses_fingerprints or graph_context or graphormer_model:
        model = build_formal_alignment({key: value for key, value in config.model.to_dict().items()
                                        if key != 'spectrum_auxiliary'})
    else:
        # Preserve the original GINE initialization order and legacy pretrained path.
        mol_encoder = GINEEncoder(
            emb_dim=config.model.mol_encoder.emb_dim,
            n_layers=config.model.mol_encoder.n_layers,
            dropout_rate=config.model.mol_encoder.dropout_rate,
            size_feature_dim=config.model.mol_encoder.size_feature_dim,
            norm_type=mol_norm_type,
            norm_eps=mol_norm_eps,
        )
        if not spec_encoder:
            spec_encoder = build_spectrum_encoder(config.model.spec_encoder.to_dict())
        model = SpecMolAlignModel(
            spec_encoder=spec_encoder,
            mol_encoder=mol_encoder,
            spec_dim=config.model.spec_encoder.dim_target,
            hidden_dim=config.model.align.final_dim,
            final_dim=config.model.align.final_dim,
            dropout_rate=config.model.align.dropout_rate,
            tau=config.model.align.tau,
            spectrum_conditioning=condition_settings,
            inbatch_sigmoid=inbatch_sigmoid_settings,
        )
    parent_initialization_receipt = None
    if parent_initialization_enabled:
        # Keep ``has_pretrained_spec`` false: an alignment parent is loaded
        # after the ordinary fresh construction and therefore cannot trigger
        # the legacy frozen-spectrum stage or its divided learning rate.
        parent_initialization_receipt = load_alignment_parent(
            model, parent_settings, model_config=config.model.to_dict()
        )
        initialization_artifact = write_alignment_initialization_receipt(
            parent_initialization_receipt, save_dir
        )
        if "initialization" in selection_metadata:
            raise ValueError("Selection metadata already contains an initialization receipt")
        selection_metadata["initialization"] = initialization_artifact
        selection_metadata["parent_initialization"] = initialization_artifact
    if auxiliary_settings is not None:
        attach_spectrum_auxiliary(model, auxiliary_settings)
    profile_initialization = bool(
        selection_metadata and selection_metadata.get("fulltrain_audit", {}).get("formal_profile") is True
    )
    condition_initialization = condition_settings is not None
    inbatch_initialization = inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS
    random_initialization_audit = profile_initialization or (
        (weight_averaging["enabled"] and formal_fulltrain and not has_pretrained_spec)
        or condition_initialization or inbatch_initialization
    )
    if parent_initialization_enabled and random_initialization_audit:
        raise ValueError("Alignment parent initialization cannot combine with a random initialization audit")
    if random_initialization_audit:
        model_parameter_names = [name for name, _ in model.named_parameters()]
        profile = selection_metadata.get("fulltrain_audit", {}).get("profile") if selection_metadata else None
        condition_initialization_receipt = None
        if condition_initialization:
            condition_initialization_receipt = condition_initialization_descriptor(
                model, condition_settings, alignment_seed=seed)
        if profile_initialization:
            # Keep the A24 receipt schema and digest byte-for-byte compatible;
            # the new A23 receipt is opt-in on the original full protocol.
            initial_state_sha256 = _state_dict_sha256(model.state_dict())
            initial_payload = {
                "state": "complete_random_initialization_audit",
                "profile": profile,
                "seed": seed,
                "parent_checkpoint": None,
                "inherited_weights": False,
                "state_dict_sha256": initial_state_sha256,
                "model_type": getattr(config.model, "type", "gine"),
                "construction": (["GraphormerAlignmentModel"] if graphormer_model else
                                  ["GINEEncoder", "build_spectrum_encoder", "SpecMolAlignModel"]),
                "construction_order_note": (
                    "This records the train_align construction order (molecular encoder, then spectrum encoder); "
                    "formal checkpoint-loader construction order is not a training-order claim."
                ),
                "model_config": config.model.to_dict(),
            }
        else:
            initial_state_sha256 = canonical_state_dict_sha256(model.state_dict())
            initial_tensor_sha256 = state_tensor_sha256(model.state_dict())
            initial_payload = {
                "state": "complete_random_initialization_audit",
                "protocol": "full_v15",
                "profile": None,
                "formal_fulltrain": True,
                "formal_profile": False,
                "simulation_profile": None,
                "seed": seed,
                "parent_checkpoint": None,
                "parent_selection": None,
                "inherited_weights": False,
                "pretrained_spec": None,
                "loaded_checkpoint_paths": [],
                "initialization_sources": [],
                "state_dict_sha256": initial_state_sha256,
                "state_tensor_sha256": initial_tensor_sha256,
                "parameter_names": model_parameter_names,
                "parameter_names_sha256": parameter_names_sha256(model_parameter_names),
                "model_type": getattr(config.model, "type", "gine"),
                "construction": (["GraphormerAlignmentModel"] if graphormer_model else
                                  ["GINEEncoder", "build_spectrum_encoder", "SpecMolAlignModel"]),
                "construction_order_note": (
                    "This records the train_align construction order (molecular encoder, then spectrum encoder); "
                    "formal checkpoint-loader construction order is not a training-order claim."
                ),
                "model_config": config.model.to_dict(),
            }
            if condition_initialization_receipt is not None:
                condition_constructor = (
                    "SpecMolAlignModel(ce_only_spectrum_conditioning)"
                    if condition_initialization_receipt["schema"] == "msalign_v2_ce_only_v1"
                    else "SpecMolAlignModel(global_spectrum_conditioning)"
                )
                initial_payload.update(
                    protocol="full_v15_conditioned",
                    condition_initialization=condition_initialization_receipt,
                    construction=[
                        "GINEEncoder", "build_spectrum_encoder",
                        condition_constructor,
                    ],
                    construction_order_note=(
                        "This records the actual train_align construction order: molecular encoder, "
                        "fresh spectrum encoder, then global condition module and widened projection; "
                        "the formal checkpoint-loader order is not a training-order claim."
                    ),
                )
            if inbatch_initialization:
                initial_payload["inbatch_sigmoid_initialization"] = {
                    "loss": inbatch_loss,
                    "settings": dict(inbatch_sigmoid_settings),
                    "bias_parameter": "inbatch_bias",
                    "bias_initial_value_float32": float(model.inbatch_bias.detach().cpu().item()),
                    "calibrated_initial_value": bool(model.inbatch_bias_calibrated.item()),
                }
        initialization_path = Path(save_dir) / "initialization_receipt.json"
        if initialization_path.exists():
            raise FileExistsError(f"Initialization receipt already exists: {initialization_path}")
        initialization_path.write_text(
            json.dumps(initial_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        selection_metadata["initialization"] = {
            "path": str(initialization_path.resolve()),
            "sha256": sha256_file(initialization_path),
            "state_dict_sha256": initial_state_sha256,
            "seed": seed,
        }
        if not profile_initialization:
            selection_metadata["initialization"]["state_tensor_sha256"] = initial_tensor_sha256
            selection_metadata["initialization"]["parameter_names"] = model_parameter_names
            selection_metadata["initialization"]["parameter_names_sha256"] = parameter_names_sha256(model_parameter_names)
        if condition_initialization_receipt is not None:
            selection_metadata["initialization"]["condition_initialization"] = condition_initialization_receipt
    initialization_receipt = initialization_arguments = None
    if spectrum_initialization is not None:
        # Copy after the original GINE-first construction. Leave has_pretrained_spec
        # false: no legacy frozen stage1 or divided spectrum learning rate.
        initialization_arguments = initialization_protocol(selection_metadata, config.model.to_dict(),
            config.data.tokenizer.to_dict(), config.clean_spectrum_pretraining.to_dict(),
            augmentation=config.augmentation.to_dict(),
            require_formal=device.type != 'cpu')  # Direct CPU calls are synthetic implementation tests.
        initialization_receipt = initialize_spectrum(model.spec_encoder, spectrum_initialization, **initialization_arguments)
        logging.info('Loaded audited spectrum initialization: %s', initialization_receipt)
    trainer_class = CandidateTrainerAlign if candidate_settings["enabled"] else TrainerAlign
    if score_pool_enabled:
        trainer_class = ScorePoolCandidateTrainerAlign
    if auxiliary_settings is not None:
        trainer_class = SpectrumAuxiliaryTrainer
    if score_pool_enabled and score_pool_refresher is None:
        score_pool_refresher = _build_score_pool_refresher(
            score_pool_inputs, spectrum_dataset=score_pool_spectrum_dataset,
            device=device, formal_fulltrain=formal_fulltrain)
    trainer_options = {
        "save_dir": save_dir,
        "retrieval_validator": retrieval_validator,
        "record_resources": formal_fulltrain,
    }
    if inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS:
        trainer_options["inbatch_loss"] = inbatch_loss
    if weight_averaging["enabled"]:
        trainer_options["weight_averaging"] = weight_averaging
    trainer = trainer_class(
        model,
        train_loader,
        val_loader,
        device,
        **trainer_options,
        **({"candidate_loss_weight": candidate_settings["loss_weight"]} if candidate_settings["enabled"] else {}),
        **({'partition_correction': candidate_settings['partition_correction']}
           if 'partition_correction' in candidate_settings else {}),
        **({'candidate_distillation': candidate_distillation}
           if candidate_distillation is not None else {}),
        **({'spectrum_targets': spectrum_targets, 'auxiliary_loss_weight': auxiliary_weight}
           if auxiliary_settings is not None else {}),
        **({'score_pool_refresher': score_pool_refresher,
            'score_pool_refresh_root': score_pool_refresh_root,
            'require_forward_receipt': score_pool_settings['require_forward_receipt']}
           if score_pool_enabled else {}),
    )
    if formal_fulltrain:
        trainer.expected_epoch_counts = expected

    # ==========================================
    # 阶段一：冻结质谱特征，仅训练分子编码器与投影头
    # ==========================================
    logging.info("\n" + "="*50)
    logging.info("Stage 1: Frozen MS Encoder, Train Mol Encoder & Projection Heads")
    logging.info("="*50)

    if not has_pretrained_spec:
        logging.info("Skipping frozen stage1; proceeding to joint stage2 training.")
    else:
        for param in model.spec_encoder.parameters():
            param.requires_grad = False

        stage1_params = [
            {'params': model.mol_encoder.parameters(), 'lr': lr * 10}, # 1e-3
            {'params': model.spec_proj.parameters(), 'lr': lr * 10},
            {'params': model.mol_proj.parameters(), 'lr': lr * 10},
            {'params': [model.logit_scale], 'lr': lr * 10},
        ]

        optimizer1 = optim.AdamW(stage1_params, weight_decay=config.train.align.weight_decay)
        trainer.fit(epochs=epochs_stage1, optimizer=optimizer1, stage_name="stage1", patience=config.train.align.patience)

    # ==========================================
    # 阶段二：解冻所有参数，端到端微调
    # ==========================================
    logging.info("\n" + "="*50)
    logging.info("Stage 2: Unfreeze All, End-to-End Fine-tuning")
    logging.info("="*50)

    for param in model.spec_encoder.parameters():
        param.requires_grad = True

    spec_encoder_lr = lr / 10 if has_pretrained_spec else lr
    logging.info(f"Using spec_encoder lr={spec_encoder_lr:.2e} in stage2.")

    stage2_params = [
        {'params': model.spec_encoder.parameters(), 'lr': spec_encoder_lr},
        {'params': model.mol_encoder.parameters(), 'lr': lr},
        {'params': model.spec_proj.parameters(), 'lr': lr},
        {'params': model.mol_proj.parameters(), 'lr': lr},
        {'params': [model.logit_scale], 'lr': lr},
    ]
    if hasattr(model, 'inbatch_bias'):
        stage2_params.append({'params': [model.inbatch_bias], 'lr': lr})
    if getattr(model, 'spectrum_conditioning', None) is not None:
        stage2_params.append({'params': model.spectrum_conditioning.parameters(), 'lr': lr})
    if auxiliary_settings is not None:
        stage2_params.append({'params': model.spectrum_auxiliary.parameters(), 'lr': lr})

    optimizer2 = optim.AdamW(stage2_params, weight_decay=config.train.align.weight_decay)
    scheduler2 = optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=epochs_stage2)
    optimizer_initialization_receipt = None
    if parent_initialization_enabled:
        optimizer_initialization_receipt = _write_optimizer_initialization_receipt(
            model, optimizer2, scheduler2, save_dir
        )
        selection_metadata["optimizer_initialization"] = {
            "path": optimizer_initialization_receipt["path"],
            "sha256": optimizer_initialization_receipt["sha256"],
            "optimizer_state_entries": optimizer_initialization_receipt["optimizer_state_entries"],
            "scheduler_tmax": optimizer_initialization_receipt["scheduler_tmax"],
            "parameter_names_sha256": optimizer_initialization_receipt["parameter_names_sha256"],
            "all_trainable": optimizer_initialization_receipt["all_trainable"],
        }

    trainer.fit(epochs=epochs_stage2, optimizer=optimizer2, scheduler=scheduler2, stage_name="stage2", patience=config.train.align.patience)

    if initialization_receipt is not None:
        _, observed = read_pretraining_bundle(spectrum_initialization, **initialization_arguments)
        if observed != initialization_receipt:
            raise ValueError('Pretraining initialization bundle changed during alignment')

    best_checkpoint = Path(save_dir) / "best_model_stage2.pth"
    checkpoint_digest = hashlib.sha256()
    with best_checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)
    if profile_initialization:
        for summary in trainer.stage_summaries.values():
            summary.update(
                formal_profile=True,
                formal_fulltrain=False,
                training_scope="simulation_true_eligible_subset",
            )
    selection_summary = {
        **(selection_metadata or {}),
        "checkpoint": str(best_checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_digest.hexdigest(),
        "stages": trainer.stage_summaries,
        "model_config": config.model.to_dict(),
        "training_config": config.train.align.to_dict(),
        "config_snapshot": config.to_dict(),
        "graph_policy": config.model.mol_encoder.graph_policy,
        "rdkit_version": rdBase.rdkitVersion,
        "device": str(device),
    }
    if parent_initialization_receipt is not None:
        selection_summary["parent_initialization"] = selection_metadata["initialization"]
    if optimizer_initialization_receipt is not None:
        selection_summary["optimizer_initialization"] = selection_metadata["optimizer_initialization"]
    if candidate_distillation is not None:
        selection_summary["candidate_distillation"] = candidate_distillation.receipt()
    if inbatch_sigmoid_settings is not None:
        selection_summary["inbatch_loss"] = inbatch_loss
        selection_summary["inbatch_sigmoid"] = {
            "loss": inbatch_loss,
            "settings": dict(inbatch_sigmoid_settings),
            "calibration": trainer.inbatch_calibration_receipt,
        }
    if weight_averaging["enabled"]:
        selection_summary["data_loader_rng"] = {
            "train_seed": seed,
            "validation_seed": seed,
            "shared_generator": True,
            "validation_advances_shared_stream": True,
        }
    if metadata_receipts is not None:
        selection_summary['spectrum_metadata'] = metadata_receipts
    if condition_receipts is not None:
        selection_summary['spectrum_condition_metadata'] = condition_receipts
    if spectrum_targets is not None:
        selection_summary['spectrum_targets'] = spectrum_targets.provenance
    if score_pool_enabled:
        selection_summary['score_pool_training'] = {
            'settings': score_pool_settings,
            'input': dict(score_pool_inputs.receipt),
            'input_fingerprint': score_pool_input_fingerprint,
        }
        selection_summary['score_pool_input_provenance'] = {
            'settings': score_pool_settings,
            'receipt': dict(score_pool_inputs.receipt),
            'fingerprint': score_pool_input_fingerprint,
        }
    if initialization_receipt is not None:
        selection_summary['spectrum_initialization'] = initialization_receipt
    if formal_fulltrain:
        selection_summary["fulltrain_audit"]["epochs"] = trainer.epoch_counts
        selection_summary["fulltrain_audit"]["validation_permutation_seed"] = seed
        selection_summary["fulltrain_audit"]["training_batching"] = batching
    (Path(save_dir) / "alignment_selection.json").write_text(
        json.dumps(selection_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    logging.info("\nTwo-stage training completed successfully.")
    return model


def _run_simulation_profile(args, parser):
    """Run the explicit A24 profile after its immutable CPU bindings pass.

    ``formal_fulltrain=True`` below selects the existing complete-spectrum
    training mechanics (fresh graphs, mass blocks, and candidate checks).  The
    selection metadata keeps ``formal_fulltrain=False`` because this profile is
    an explicitly registered simulation=True eligible subset.  The profile
    manifest is mandatory, so the legacy fulltrain loader cannot consume this
    runtime configuration accidentally.
    """

    from SpecEmbedding.data.tokenizer import Tokenizer
    from SpecEmbedding.utils.simulation_subset import (
        PROFILE,
        classify_simulation_records,
        load_profile_records,
        load_simulation_training_candidates,
        load_simulation_validation_index,
        validate_a12_recipe,
        validate_profile_manifest,
    )

    if args.formal_fulltrain:
        parser.error("A24 uses --simulation-profile as its explicit profile selector; omit --formal-fulltrain")
    averaging = validate_weight_averaging_settings(
        getattr(config.train.align, "weight_averaging", None).to_dict()
        if getattr(config.train.align, "weight_averaging", None) is not None else None
    )
    if averaging["enabled"]:
        parser.error("A23 weight averaging is reserved for the complete full-training protocol")
    if args.dataset_type != "massspecgym" or args.pretrained_spec or args.tokenset_cache:
        parser.error("A24 requires MassSpecGym random initialization and forbids legacy weights/caches")
    if args.spectrum_initialization or args.spectrum_metadata_cache or args.spectrum_condition_cache or args.spectrum_target_cache:
        parser.error("A24 cannot combine clean initialization, adduct, or auxiliary inputs")
    if args.score_pool_training_input or args.score_pool_refresh_root:
        parser.error("A24 cannot combine score-pool training")
    if args.validation_index is None or args.candidate_training_input is None:
        parser.error("A24 requires its profile validation index and candidate receipt")
    if args.exclude_val_query_indices:
        parser.error("A24 stores the six original exclusions in its profile; local exclusions must be empty")
    if not args.device.startswith("cuda:") or os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") != "1":
        parser.error("A24 requires the strict GPU runner with explicit cuda:N")

    manifest_path = args.simulation_profile.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_profile_manifest(manifest, require_sources=True)
    if manifest["profile"] != PROFILE or Path(manifest["output_root"]).resolve() != manifest_path.parent:
        parser.error("A24 profile manifest is not bound to its output root")
    profile_config = config.to_dict()
    validate_a12_recipe(profile_config, profile_runtime=True)
    profile_settings = profile_config.get("simulation_subset", {})
    if (profile_settings.get("enabled") is not True or profile_settings.get("profile") != PROFILE
            or profile_settings.get("formal_profile") is not True
            or profile_settings.get("formal_fulltrain") is not False
            or profile_settings.get("training_scope") != "simulation_true_eligible_subset"):
        parser.error("Runtime configuration is not explicitly bound to the A24 subset profile")
    expected_counts = {"train": 99341, "val": 9728, "test": 17556}
    if profile_config.get("fulltrain", {}).get("expected_counts") != expected_counts:
        parser.error("A24 runtime counts differ from the subset profile")
    if profile_config.get("fulltrain", {}).get("exclude_val_query_indices") != []:
        parser.error("A24 runtime must use the already filtered validation view")
    if args.seed != 42 or profile_config.get("general", {}).get("seed") != 42:
        parser.error("A24 is pinned to the audited A12 seed 42")
    if args.device != profile_config.get("general", {}).get("device"):
        parser.error("A24 launch device differs from the bound runtime configuration")
    if args.batch_size != config.train.align.batch_size or args.lr != config.train.align.lr:
        parser.error("A24 command hyperparameters differ from the bound runtime configuration")

    candidate_receipt = json.loads(args.candidate_training_input.read_text(encoding="utf-8"))
    candidate_settings = config.train.align.candidate_supervision.to_dict()
    training_candidates, expected_receipt = load_simulation_training_candidates(
        manifest, candidate_settings, pool_cache_size=int(candidate_settings["pool_cache_size"])
    )
    if candidate_receipt != expected_receipt:
        parser.error("A24 candidate training receipt differs from its immutable CPU reconstruction")
    records = load_profile_records(manifest, verify_binding=True)
    validation_index = load_simulation_validation_index(args.validation_index, manifest)
    if validation_index["raw_query_indices"] != manifest["raw_query_indices"]["val"]:
        parser.error("A24 validation index lost original raw query indices")
    if validation_index["excluded_query_indices"] != manifest["original_validation_exclusions"]:
        parser.error("A24 validation index lost the original exclusion audit")

    if Path(args.save_dir).exists():
        parser.error("A24 alignment output must be a new directory")
    save_path = Path(args.save_dir).resolve()
    save_path.mkdir(parents=True, exist_ok=False)
    setup_logging(save_path / "align_train.log")
    startup_logging(args)
    set_seed(args.seed)
    tokenizer = Tokenizer(**config.data.tokenizer.to_dict())
    train_classified = classify_simulation_records(
        records["train"], records["raw_query_indices"]["train"], tokenizer
    )
    val_classified = classify_simulation_records(
        records["val"], records["raw_query_indices"]["val"], tokenizer
    )
    if train_classified["count"] != 99341 or val_classified["count"] != 9728:
        raise ValueError("A24 tokenized query coverage differs from its immutable profile")

    graph_cache = None
    graph_receipt = None
    graph_source_index_path = None
    if args.validation_graph_cache:
        # The cache was audited against the complete A12 validation index.
        # The A24 index retains that molecule inventory but projects only the
        # 9,728 query rows, so the cache provenance must keep the full-index
        # SHA rather than silently rebinding it to the subset file.
        graph_source_index_path = Path(manifest["full_validation_index"]["path"]).resolve()
        full_index = torch.load(graph_source_index_path, map_location="cpu", weights_only=False)
        if (full_index.get("mol_smiles") != validation_index.get("mol_smiles")
                or full_index.get("mol_identity_2d") != validation_index.get("mol_identity_2d")):
            raise ValueError("A24 validation projection changed the complete molecule inventory")
        graph_cache, graph_receipt = load_validation_graph_cache(
            graph_source_index_path, validation_index, args.validation_graph_cache
        )

    validator = AlignmentRetrievalValidator(
        validation_index,
        config.retrieval_validation,
        save_path / "validation_retrieval",
        graph_cache=graph_cache,
    )
    full_dataset_manifest = json.loads(
        Path(manifest["source_inventory"]["dataset_manifest"]["path"]).read_text(encoding="utf-8")
    )
    fulltrain_audit = {
        "formal_fulltrain": False,
        "formal_profile": True,
        "profile": PROFILE,
        "training_scope": "simulation_true_eligible_subset",
        "dataset_version": manifest["dataset_version"],
        "dataset_manifest_sha256": manifest["source_inventory"]["dataset_manifest"]["sha256"],
        "input_outputs": full_dataset_manifest["outputs"],
        "expected_epoch_counts": {"train": 99341, "val": 9728},
        "validation_exclusion_report": {
            "query_indices": list(manifest["original_validation_exclusions"]),
            "eligible_source_query_indices": manifest["raw_query_indices"]["val"],
            "policy": "original raw validation indices excluded before simulation=True filtering; no local remapping",
        },
        "label_identity": "2D InChIKey connectivity",
        "simulation_subset": {
            "profile": PROFILE,
            "manifest_binding_sha256": manifest["binding_sha256"],
            "train_raw_query_indices_sha256": manifest["raw_query_indices_sha256"]["train"],
            "val_raw_query_indices_sha256": manifest["raw_query_indices_sha256"]["val"],
            "test_raw_query_indices_sha256": manifest["raw_query_indices_sha256"]["test"],
            "full_test_query_count": 17556,
            "primary_test_simulation_true_query_count": 9954,
        },
    }
    selection_metadata = {
        "dataset_type": "massspecgym",
        "candidate_training_input": {
            "path": str(args.candidate_training_input.resolve()),
            "sha256": sha256_file(args.candidate_training_input),
        },
        "validation_index": {
            "path": str(args.validation_index.resolve()),
            "sha256": sha256_file(args.validation_index),
        },
        "validation_graph_cache": graph_receipt,
        "data_path": str(Path(args.data_path).resolve()),
        "seed": args.seed,
        "exclude_val_query_indices": [],
        "validation_exclusion_report": fulltrain_audit["validation_exclusion_report"],
        "fulltrain_audit": fulltrain_audit,
        "simulation_subset": {
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "original_validation_exclusions": manifest["original_validation_exclusions"],
            "raw_query_indices": manifest["raw_query_indices"],
            "test_scope": manifest["test_scope"],
        },
    }
    final_model = train_align(
        train_data=train_classified["data"],
        train_keys=train_classified["keys"],
        val_data=val_classified["data"],
        val_keys=val_classified["keys"],
        spec_encoder=None,
        batch_size=config.train.align.batch_size,
        lr=config.train.align.lr,
        save_dir=save_path,
        graph_cache_size=config.train.align.graph_cache_size,
        mol_norm_type=config.model.mol_encoder.norm_type,
        mol_norm_eps=config.model.mol_encoder.norm_eps,
        device=args.device,
        selection_metadata=selection_metadata,
        seed=args.seed,
        formal_fulltrain=True,
        retrieval_validator=validator,
        training_candidates=training_candidates,
        candidate_input_receipt=candidate_receipt,
    )
    if args.validation_graph_cache:
        _, final_graph_receipt = load_validation_graph_cache(
            graph_source_index_path, validation_index, args.validation_graph_cache
        )
        if final_graph_receipt != graph_receipt:
            raise ValueError("A24 validation graph cache changed during training")
    torch.save(final_model.state_dict(), save_path / "final_aligned_model.pth")
    selection_path = save_path / "alignment_selection.json"
    checkpoint_path = save_path / "best_model_stage2.pth"
    if not selection_path.is_file() or not checkpoint_path.is_file():
        raise RuntimeError("A24 alignment completed without its selected checkpoint/audit")
    initialization_path = save_path / "initialization_receipt.json"
    if not initialization_path.is_file():
        raise RuntimeError("A24 alignment completed without its random-initialization audit")
    receipt = {
        "state": "complete_a24_alignment_pending_test",
        "formal_profile": True,
        "formal_fulltrain": False,
        "training_scope": "simulation_true_eligible_subset",
        "profile": PROFILE,
        "profile_manifest_sha256": sha256_file(manifest_path),
        "selection_sha256": sha256_file(selection_path),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "initialization": {
            "path": str(initialization_path.resolve()),
            "sha256": sha256_file(initialization_path),
            "state_dict_sha256": json.loads(initialization_path.read_text(encoding="utf-8"))["state_dict_sha256"],
        },
        "test_started": False,
        "formal_audit_pending": True,
        "decision_pending": True,
        "full_test_evaluator_required": True,
        "primary_test_simulation_true_queries": 9954,
    }
    with (save_path / "simulation_profile_receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

def main():
    parser = argparse.ArgumentParser(description="Two-Stage Cross-Modal Alignment Training for SpecEmbedding")
    add_base_argument(parser)
    parser.add_argument("--batch_size", type=int, default=config.train.align.batch_size, help="Batch size for alignment training")
    parser.add_argument("--lr", type=float, default=config.train.align.lr, help="Base learning rate")
    parser.add_argument("--graph_cache_size", type=int, default=config.train.align.graph_cache_size, help="Lazy LRU molecule graph cache size per DataLoader worker. Use 0 to disable and -1 for unlimited.")
    parser.add_argument("--mol_norm_type", type=str, choices=["layernorm", "rmsnorm"], default=getattr(config.model.mol_encoder, "norm_type", "layernorm"), help="Normalization used in the molecule GINE encoder.")
    parser.add_argument("--mol_norm_eps", type=float, default=getattr(config.model.mol_encoder, "norm_eps", 1e-5), help="Epsilon used by molecule encoder normalization.")
    parser.add_argument("--seed", type=int, default=config.general.seed, help="Random seed for alignment training")
    parser.add_argument("--pretrained_spec", type=str, help="Path to your pre-trained SpecEmbedding model weights")
    parser.add_argument('--spectrum-initialization', type=Path,
                        help='Independently audited clean pretraining directory; retains joint stage2 settings')
    parser.add_argument("--formal-fulltrain", action="store_true", help="Audited v1.5, fresh all-spectrum tokenization, strict CUDA, no old weights or caches")
    parser.add_argument("--simulation-profile", type=Path,
                        help="Explicit immutable profile manifest for a registered non-fulltrain subset")
    parser.add_argument("--validation-index", type=Path, help="Audited full Mass validation candidate/identity index for retrieval checkpoint selection")
    parser.add_argument("--validation-graph-cache", type=Path, help="Fully audited fixed input graphs; embeddings remain fresh")
    parser.add_argument("--candidate-training-input", type=Path,
                        help="Pinned full natural training-candidate receipt from the optimization runner")
    parser.add_argument("--candidate-graph-cache", type=Path,
                        help="Optional audited train graph cache for negative graph-cache misses")
    parser.add_argument("--alignment-parent-checkpoint", type=Path,
                        help="Explicit complete A12 alignment parent checkpoint binding")
    parser.add_argument("--alignment-parent-checkpoint-sha256", type=str,
                        help="SHA-256 of --alignment-parent-checkpoint")
    parser.add_argument("--alignment-parent-selection", type=Path,
                        help="Explicit A12 alignment selection receipt binding")
    parser.add_argument("--alignment-parent-selection-sha256", type=str,
                        help="SHA-256 of --alignment-parent-selection")
    parser.add_argument("--candidate-distillation-manifest", type=Path,
                        help="Verified A12/A22 teacher-score manifest for candidate KD")
    parser.add_argument("--candidate-distillation-manifest-sha256", type=str,
                        help="Expected SHA-256 of --candidate-distillation-manifest")
    parser.add_argument("--score-pool-training-input", type=Path,
                        help="Explicit A22 score-pool input receipt bound to the natural candidate input and graph cache")
    parser.add_argument("--score-pool-refresh-root", type=Path,
                        help="Exclusive per-run root for epoch-boundary score-pool refresh artifacts")
    parser.add_argument('--fingerprint-training-index', type=Path)
    parser.add_argument('--training-fingerprint-cache', type=Path)
    parser.add_argument('--validation-fingerprint-cache', type=Path)
    parser.add_argument('--spectrum-metadata-cache', type=Path,
                        help='Complete audited observed-adduct cache required by the conditioned spectrum tower')
    parser.add_argument('--spectrum-condition-cache', type=Path,
                        help='Complete audited adduct/CE cache required by global spectrum conditioning')
    parser.add_argument('--spectrum-target-cache', type=Path,
                        help='Audited complete train-only peak targets required by the auxiliary prediction head')
    parser.add_argument(
        "--tokenset_cache",
        "--tokenset-cache",
        dest="tokenset_cache",
        type=str,
        help="Exact classified TokenSet cache file used for alignment training.",
    )
    parser.add_argument(
        "--exclude_val_query_indices",
        "--exclude-val-query-indices",
        dest="exclude_val_query_indices",
        nargs="*",
        type=int,
        default=[],
        help="Zero-based raw validation query indices excluded before alignment model selection.",
    )

    args = parser.parse_args()
    model_settings = config.model.to_dict()
    align_settings = config.train.align.to_dict()
    if _has_pairwise_attention(model_settings):
        parent_cli_values = (
            args.alignment_parent_checkpoint,
            args.alignment_parent_checkpoint_sha256,
            args.alignment_parent_selection,
            args.alignment_parent_selection_sha256,
        )
        simulation_settings = config.to_dict().get("simulation_subset", {})
        retrieval_settings = config.to_dict().get("retrieval_validation", {})
        additional_mechanism = bool(simulation_settings.get("enabled")) or any(
            value is not None
            for value in (
                args.simulation_profile,
                args.candidate_distillation_manifest,
                args.score_pool_training_input,
                args.score_pool_refresh_root,
                args.fingerprint_training_index,
                args.training_fingerprint_cache,
                args.validation_fingerprint_cache,
                args.spectrum_metadata_cache,
                args.spectrum_condition_cache,
                args.spectrum_target_cache,
            )
        )
        try:
            _validate_pairwise_attention_recipe(
                model_settings=model_settings,
                align_settings=align_settings,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                expected_seed=config.fulltrain.v15.alignment_seed,
                retrieval_spec_batch_size=_setting_value(retrieval_settings, "spec_batch_size"),
                tokenizer_max_len=config.data.tokenizer.max_len,
                augmentation_settings=config.augmentation.to_dict(),
                formal_fulltrain=(
                    args.formal_fulltrain
                    and args.dataset_type == "massspecgym"
                    and sorted(set(args.exclude_val_query_indices)) == list(_A34_EXCLUDE_VAL_QUERY_INDICES)
                    and len(args.exclude_val_query_indices) == len(set(args.exclude_val_query_indices))
                ),
                retrieval_bound=(
                    args.validation_index is not None
                    and align_settings.get("metric_for_best") == "validation_top1_then_mrr"
                ),
                fresh_spectrum=(
                    not args.pretrained_spec
                    and not args.tokenset_cache
                    and args.spectrum_initialization is None
                    and not align_settings.get("spectrum_initialization")
                ),
                fresh_alignment=(
                    not any(value is not None for value in parent_cli_values)
                    and not _section_enabled(align_settings.get("parent_initialization"))
                ),
                candidate_input_bound=args.candidate_training_input is not None,
                additional_mechanism=additional_mechanism,
                require_selection_metadata=False,
            )
        except ValueError as error:
            parser.error(str(error))

    parent_cli_values = (
        args.alignment_parent_checkpoint,
        args.alignment_parent_checkpoint_sha256,
        args.alignment_parent_selection,
        args.alignment_parent_selection_sha256,
    )
    parent_cli_settings = None
    if any(value is not None for value in parent_cli_values):
        if not all(value is not None for value in parent_cli_values):
            parser.error("All four alignment-parent checkpoint/selection arguments are required together")
        configured_parent = getattr(config.train.align, "parent_initialization", None)
        if configured_parent is None or not configured_parent.enabled:
            parser.error("Explicit alignment-parent arguments require enabled train.align.parent_initialization")
        parent_cli_settings = {
            "enabled": True,
            "parent_checkpoint": str(args.alignment_parent_checkpoint.expanduser().resolve()),
            "parent_checkpoint_sha256": args.alignment_parent_checkpoint_sha256,
            "parent_selection": str(args.alignment_parent_selection.expanduser().resolve()),
            "parent_selection_sha256": args.alignment_parent_selection_sha256,
            "optimizer_reset": True,
        }
        if configured_parent.to_dict() != parent_cli_settings:
            parser.error("Explicit alignment-parent binding differs from train.align.parent_initialization")
    configured_distillation = getattr(config.train.align, "candidate_distillation", None)
    try:
        distillation_settings = validate_candidate_distillation_settings(
            configured_distillation.to_dict() if configured_distillation is not None else None
        )
    except ValueError as error:
        parser.error(str(error))
    if distillation_settings["enabled"] != (args.candidate_distillation_manifest is not None):
        parser.error("Candidate distillation requires matching --candidate-distillation-manifest and configuration")
    if args.candidate_distillation_manifest is None and args.candidate_distillation_manifest_sha256 is not None:
        parser.error("--candidate-distillation-manifest-sha256 requires --candidate-distillation-manifest")
    if args.candidate_distillation_manifest is not None:
        expected_manifest_sha = args.candidate_distillation_manifest_sha256
        if (not isinstance(expected_manifest_sha, str) or len(expected_manifest_sha) != 64
                or any(char not in "0123456789abcdef" for char in expected_manifest_sha)):
            parser.error("Candidate-distillation manifest SHA-256 must be a lowercase 64-character digest")
        args.candidate_distillation_manifest = args.candidate_distillation_manifest.expanduser().resolve()
        if not args.formal_fulltrain or args.candidate_training_input is None:
            parser.error("Candidate distillation requires formal full training and --candidate-training-input")
    if args.simulation_profile:
        try:
            simulation_inbatch_loss, _ = resolve_inbatch_loss_binding(
                config.model.to_dict(), config.train.align.to_dict())
        except ValueError as error:
            parser.error(str(error))
        if simulation_inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS:
            parser.error('positive_mean_sigmoid cannot run with the simulation profile')
        _run_simulation_profile(args, parser)
        return
    weight_averaging = validate_weight_averaging_settings(
        getattr(config.train.align, "weight_averaging", None).to_dict()
        if getattr(config.train.align, "weight_averaging", None) is not None else None
    )
    try:
        configured_inbatch_loss, _configured_inbatch_sigmoid = resolve_inbatch_loss_binding(
            config.model.to_dict(), config.train.align.to_dict())
    except ValueError as error:
        parser.error(str(error))
    if configured_inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS and (
            not args.formal_fulltrain or args.validation_index is None or args.pretrained_spec
            or not args.candidate_training_input or args.score_pool_training_input
            or args.score_pool_refresh_root or args.spectrum_initialization
            or args.spectrum_metadata_cache or args.spectrum_condition_cache
            or args.spectrum_target_cache or getattr(config.model, "type", "gine") != "gine"
            or auxiliary_model_settings(config.model.to_dict()) is not None
            or adduct_model_settings(config.model.to_dict()) is not None
            or condition_model_settings(config.model.to_dict()) is not None
            or hasattr(config.model, "graph_global_context")
            or not config.train.align.candidate_supervision.enabled
            or config.train.align.candidate_supervision.negative_count != 16
            or config.train.align.candidate_supervision.loss_weight != 2
            or config.train.align.batch_size != 128
            or config.train.align.batching != "mass_blocks"
            or config.train.align.mass_block_size != 32
            or weight_averaging["enabled"]):
        parser.error("positive_mean_sigmoid requires the fresh A29 plain-GINE candidate protocol")
    if weight_averaging["enabled"] and (
        not args.formal_fulltrain or args.validation_index is None or args.pretrained_spec
        or not args.candidate_training_input
        or args.tokenset_cache or args.score_pool_training_input or args.score_pool_refresh_root
        or args.spectrum_initialization or args.spectrum_metadata_cache or args.spectrum_condition_cache
        or args.spectrum_target_cache
        or getattr(config.model, "type", "gine") != "gine"
        or set(config.model.to_dict()) - {"type", "spec_encoder", "mol_encoder", "align"}
        or auxiliary_model_settings(config.model.to_dict()) is not None
        or adduct_model_settings(config.model.to_dict()) is not None
        or not config.train.align.candidate_supervision.enabled
        or config.train.align.candidate_supervision.negative_count != 16
        or config.train.align.candidate_supervision.loss_weight != 2
        or config.train.align.batch_size != 128
        or config.train.align.batching != "mass_blocks"
        or config.train.align.mass_block_size != 32
    ):
        parser.error("A23 weight averaging requires the original fresh formal GINE full protocol")
    if config.to_dict().get("simulation_subset", {}).get("enabled"):
        parser.error("A simulation subset runtime requires the explicit --simulation-profile entry point")
    if args.score_pool_training_input is not None:
        args.score_pool_training_input = args.score_pool_training_input.expanduser().resolve()
    if args.score_pool_refresh_root is not None:
        args.score_pool_refresh_root = args.score_pool_refresh_root.expanduser().resolve()
    initialization_mode = getattr(config.train.align, 'spectrum_initialization', None)
    if initialization_mode not in (None, 'clean_pretraining_v1') or bool(initialization_mode) != bool(args.spectrum_initialization):
        parser.error('Clean initialization requires both its pinned configuration and --spectrum-initialization')
    if args.spectrum_initialization and (not args.formal_fulltrain or not args.validation_index
                                         or not args.candidate_training_input or args.pretrained_spec or args.tokenset_cache):
        parser.error('Clean initialization requires formal candidate training and forbids legacy weight/cache paths')
    auxiliary_settings = auxiliary_model_settings(config.model.to_dict())
    auxiliary_training_weight(config.model.to_dict(), config.train.align.to_dict())
    if (auxiliary_settings is not None) != bool(args.spectrum_target_cache):
        parser.error('Auxiliary configuration and --spectrum-target-cache must be supplied together')
    if auxiliary_settings is not None and (
        not args.formal_fulltrain or not args.validation_index or args.pretrained_spec or not args.candidate_training_input
    ):
        parser.error('Spectrum auxiliary requires fresh formal candidate training and full retrieval selection')
    if hasattr(config.model, 'graph_global_context'):
        if (not args.formal_fulltrain or not args.validation_index or args.pretrained_spec
                or not args.candidate_training_input or not config.train.align.candidate_supervision.enabled):
            parser.error('Graph context requires fresh formal candidate training and full retrieval selection')
        formal_model_type(config.model.to_dict())
    adduct_settings = adduct_model_settings(config.model.to_dict())
    if (adduct_settings is not None) != bool(args.spectrum_metadata_cache):
        parser.error('Adduct configuration and --spectrum-metadata-cache must be supplied together')
    if adduct_settings is not None and (
        not args.formal_fulltrain or not args.validation_index or args.pretrained_spec or not args.candidate_training_input
    ):
        parser.error('Adduct conditioning requires fresh formal candidate training and full retrieval selection')
    condition_settings = condition_model_settings(config.model.to_dict())
    if (condition_settings is not None) != bool(args.spectrum_condition_cache):
        parser.error('Global spectrum conditioning and --spectrum-condition-cache must be supplied together')
    if condition_settings is not None and (
        getattr(config.model, 'type', 'gine') != 'gine' or not args.formal_fulltrain
        or not args.validation_index or args.pretrained_spec or not args.candidate_training_input
        or adduct_settings is not None):
        parser.error('Global spectrum conditioning requires fresh full GINE candidate training without peak-level adduct conditioning')
    if hasattr(config.model.spec_encoder, 'attention_pool'):
        if not args.formal_fulltrain or not args.validation_index or args.pretrained_spec:
            parser.error('Attention pooling requires fresh formal training and full retrieval selection')
        formal_model_type(config.model.to_dict())
    if hasattr(config.model.spec_encoder, 'precursor_delta'):
        if not args.formal_fulltrain or not args.validation_index or args.pretrained_spec:
            parser.error('Precursor delta training requires fresh formal training and full retrieval selection')
        formal_model_type(config.model.to_dict())
    if config.train.align.metric_for_best not in ("validation_contrastive_loss", "validation_top1_then_mrr"):
        parser.error("Unknown alignment checkpoint-selection metric")
    if (config.train.align.metric_for_best == "validation_top1_then_mrr") != bool(args.validation_index):
        parser.error("Retrieval selection requires --validation-index and the matching pinned metric configuration")
    if args.validation_index and not args.formal_fulltrain:
        parser.error("Retrieval selection requires audited formal full-training data")
    if args.validation_graph_cache and not args.validation_index:
        parser.error("--validation-graph-cache requires --validation-index")
    kind = getattr(config.model, 'type', 'gine')
    fingerprint_model = kind == 'fingerprint'
    uses_fingerprints = kind in ('fingerprint', 'gine_fingerprint')
    graphormer_model = kind == 'graphormer'
    if args.candidate_graph_cache is not None:
        args.candidate_graph_cache = args.candidate_graph_cache.expanduser().resolve()
        if (not graphormer_model or not args.formal_fulltrain or not args.candidate_training_input
                or not config.train.align.candidate_supervision.enabled
                or config.train.align.num_workers != 0):
            parser.error("--candidate-graph-cache requires formal Graphormer candidate training with num_workers=0")
        if not args.candidate_graph_cache.is_dir() or args.candidate_graph_cache.is_relative_to(Path("/home")):
            parser.error("--candidate-graph-cache must be an existing external audited graph-cache directory")
    if graphormer_model:
        try:
            formal_model_type(config.model.to_dict())
        except ValueError as error:
            parser.error(str(error))
        if (not args.formal_fulltrain or args.pretrained_spec or not args.validation_index
                or not args.validation_graph_cache or not args.candidate_training_input
                or any((args.fingerprint_training_index, args.training_fingerprint_cache,
                        args.validation_fingerprint_cache))):
            parser.error('Graphormer requires fresh formal full training, natural candidates, and an audited graph cache')
    fingerprint_paths = (args.fingerprint_training_index, args.training_fingerprint_cache, args.validation_fingerprint_cache)
    if any(fingerprint_paths) != uses_fingerprints or (uses_fingerprints and not all(fingerprint_paths)):
        parser.error('Fingerprint model and all three fixed input paths must be provided together')
    if uses_fingerprints and (not args.formal_fulltrain or not args.validation_index
                              or (fingerprint_model and args.validation_graph_cache)):
        parser.error('Fingerprint training requires formal retrieval selection and fingerprint validation inputs')
    if uses_fingerprints:
        formal_model_type(config.model.to_dict())
        if (fingerprint_input_bits(config.model.to_dict()) != config.molecule_fingerprints.bits
                or (fingerprint_model and (config.augmentation.node_drop_rate != 0 or config.augmentation.edge_mask_rate != 0))):
            parser.error('Fingerprint width must match fixed inputs and graph augmentation must be explicitly disabled')
    candidate_settings = config.train.align.candidate_supervision.to_dict()
    validate_candidate_settings(candidate_settings)
    if candidate_settings["enabled"] != bool(args.candidate_training_input):
        parser.error("Candidate supervision requires matching enabled configuration and --candidate-training-input")
    if args.candidate_training_input and (not args.formal_fulltrain or not args.validation_index):
        parser.error("Candidate supervision requires formal training and full retrieval selection")
    score_pool_settings = _score_pool_settings()
    score_pool_enabled = bool(score_pool_settings and score_pool_settings["enabled"])
    if score_pool_enabled != bool(args.score_pool_training_input):
        parser.error("Score-pool training requires matching enabled configuration and --score-pool-training-input")
    if args.score_pool_training_input and (not args.candidate_training_input or not args.formal_fulltrain
                                           or not args.validation_index):
        parser.error("Score-pool training requires formal natural candidate training and retrieval selection")
    if args.score_pool_training_input and args.score_pool_refresh_root is None:
        parser.error("Score-pool training requires --score-pool-refresh-root")
    if not args.score_pool_training_input and args.score_pool_refresh_root is not None:
        parser.error("--score-pool-refresh-root requires --score-pool-training-input")
    graphormer_runtime = None
    graphormer_runtime_receipt = None
    graphormer_training_runtime_receipt = None
    if graphormer_model:
        try:
            _validate_graphormer_recipe(
                batch_size=args.batch_size,
                align_settings=config.train.align.to_dict(),
                candidate_settings=candidate_settings,
                augmentation_settings=config.augmentation.to_dict(),
                score_pool_enabled=score_pool_enabled,
            )
            graphormer_runtime = _graphormer_runtime_pair()
        except ValueError as error:
            parser.error(str(error))
        graphormer_runtime_receipt = _graphormer_runtime_receipt(graphormer_runtime["validation"])
        graphormer_training_runtime_receipt = _graphormer_runtime_receipt(graphormer_runtime["train"])
    args.exclude_val_query_indices = sorted(set(args.exclude_val_query_indices))
    if any(index < 0 for index in args.exclude_val_query_indices):
        parser.error("--exclude-val-query-indices must contain non-negative integers")
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    if args.formal_fulltrain:
        if args.pretrained_spec or args.tokenset_cache or args.dataset_type != "massspecgym":
            parser.error("Formal v1.5 alignment forbids inherited weights/TokenSet caches and requires MassSpecGym")
        if config.model.mol_encoder.graph_policy != "rdkit_sanitized":
            parser.error("Formal v1.5 alignment requires rdkit_sanitized graphs")
        if (args.batch_size != config.train.align.batch_size or args.lr != config.train.align.lr
                or args.graph_cache_size != config.train.align.graph_cache_size
                or (not fingerprint_model and args.mol_norm_type != config.model.mol_encoder.norm_type)
                or args.mol_norm_eps != config.model.mol_encoder.norm_eps
                or args.seed != config.fulltrain.v15.alignment_seed):
            parser.error("Formal alignment hyperparameters must match the pinned configuration")
        if args.exclude_val_query_indices != config.fulltrain.exclude_val_query_indices:
            parser.error("Formal alignment validation exclusions differ from the audited protocol")
        if not args.device.startswith("cuda:") or os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") != "1":
            parser.error("Formal alignment requires the strict GPU runner with explicit cuda:N")
        if Path(args.save_dir).exists():
            parser.error("Formal alignment requires a new output directory")

    save_path = Path(args.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    setup_logging(save_path / "align_train.log")
    startup_logging(args)
    set_seed(args.seed)
    device = resolve_device(args.device)
    training_candidates = candidate_input_receipt = candidate_input_fingerprint = None
    score_pool_inputs = score_pool_input_fingerprint = None
    if args.candidate_training_input:
        training_candidates, candidate_input_receipt, candidate_input_fingerprint = read_candidate_training_input(
            args.candidate_training_input, args.data_path, candidate_settings,
            config.fulltrain.expected_counts.to_dict(), args.exclude_val_query_indices,
        )
    negative_graph_cache = negative_graph_cache_binding = None
    negative_graph_cache_load_seconds = 0.0
    if args.candidate_graph_cache is not None:
        from SpecEmbedding.utils.candidate_graph_cache import load_candidate_graph_cache

        try:
            graph_cache_load_started = time.perf_counter()
            negative_graph_cache, negative_graph_cache_binding = load_candidate_graph_cache(
                training_candidates, args.candidate_graph_cache,
            )
            negative_graph_cache_load_seconds = time.perf_counter() - graph_cache_load_started
            logging.info(
                "Candidate negative graph cache loaded: directory=%s load_seconds=%.6f",
                negative_graph_cache_binding["directory"], negative_graph_cache_load_seconds,
            )
        except (OSError, TypeError, ValueError) as error:
            parser.error(str(error))
    candidate_distillation = None
    candidate_distillation_manifest_fingerprint = None
    if args.candidate_distillation_manifest is not None:
        expected_manifest_sha = args.candidate_distillation_manifest_sha256
        candidate_distillation_manifest_fingerprint = {
            "path": str(args.candidate_distillation_manifest),
            "sha256": expected_manifest_sha,
        }
        candidate_distillation = read_candidate_distillation_manifest(
            args.candidate_distillation_manifest,
            training_candidates,
            expected_manifest_sha256=expected_manifest_sha,
        )
    if args.score_pool_training_input:
        score_pool_inputs, score_pool_input_fingerprint = read_score_pool_alignment_input(
            args.score_pool_training_input,
            training_candidates,
            candidate_input_receipt,
            data_path=args.data_path,
            candidate_settings=candidate_settings,
            settings=score_pool_settings,
            tokenizer_config=config.data.tokenizer.to_dict(),
        )
    retrieval_validator = None
    graph_receipt = None
    spectrum_metadata = metadata_receipts = None
    spectrum_condition_metadata = condition_metadata_receipts = None
    spectrum_targets = None
    if args.spectrum_target_cache:
        spectrum_targets = load_spectrum_target_cache(args.data_path, args.spectrum_target_cache,
            config.fulltrain.expected_counts.to_dict(), args.exclude_val_query_indices,
            config.data.tokenizer.to_dict(), auxiliary_settings['target'])
    if args.spectrum_metadata_cache:
        spectrum_metadata, metadata_receipts = load_spectrum_metadata(
            args.data_path, args.spectrum_metadata_cache, counts=config.fulltrain.expected_counts.to_dict(),
            exclusions=args.exclude_val_query_indices, tokenizer_config=config.data.tokenizer.to_dict(), settings=adduct_settings)
    if args.spectrum_condition_cache:
        spectrum_condition_metadata = {
            split: load_spectrum_condition_cache(
                args.data_path, args.spectrum_condition_cache, 'val' if split == 'val' else 'train',
                expected_counts=config.fulltrain.expected_counts.to_dict(), exclusions=args.exclude_val_query_indices,
                tokenizer_config=config.data.tokenizer.to_dict(), settings=condition_settings)
            for split in ('train', 'val')
        }
        condition_metadata_receipts = {
            split: item.provenance for split, item in spectrum_condition_metadata.items()
        }
    metadata_extra = {}
    if spectrum_metadata is not None:
        metadata_extra['spectrum_metadata'] = spectrum_metadata['val']
    if spectrum_condition_metadata is not None:
        metadata_extra['spectrum_condition_metadata'] = spectrum_condition_metadata['val']
    fingerprint_inputs = fingerprint_smiles = None
    if uses_fingerprints:
        fingerprint_inputs, fingerprint_smiles = {}, {}
        for split, index_path, cache_path in (('train', args.fingerprint_training_index, args.training_fingerprint_cache),
                                               ('validation', args.validation_index, args.validation_fingerprint_cache)):
            fingerprint_smiles[split], fingerprint_inputs[split] = load_alignment_fingerprints(
                args.data_path, index_path, split, cache_path, counts=config.fulltrain.expected_counts.to_dict(),
                exclusions=args.exclude_val_query_indices, tokenizer_config=config.data.tokenizer.to_dict(),
                settings=config.molecule_fingerprints.to_dict(), pool_cache_size=candidate_settings['pool_cache_size'])
    if args.validation_index:
        index = load_validation_index(args.validation_index, args.data_path, config.fulltrain.expected_counts.to_dict(),
                                      args.exclude_val_query_indices, config.data.tokenizer.to_dict())
        graph_cache = None
        if args.validation_graph_cache:
            graph_cache, graph_receipt = load_validation_graph_cache(args.validation_index, index, args.validation_graph_cache)
        graphormer_validation_settings = None
        graphormer_validation_cache = None
        if kind == 'graphormer':
            if graphormer_runtime is None:
                raise ValueError('Graphormer validation relation runtime was not prepared before loading data')
            graphormer_validation_settings, graphormer_validation_cache = graphormer_runtime['validation']
            if graph_cache is None:
                raise ValueError('Graphormer retrieval validation requires the audited graph cache')
        if uses_fingerprints:
            receipt = fingerprint_inputs['validation']['cache']
            validator_class = FingerprintRetrievalValidator if fingerprint_model else GraphFingerprintRetrievalValidator
            retrieval_validator = validator_class(
                index, config.retrieval_validation, save_path / 'validation_retrieval',
                fingerprint_root=receipt['directory'], fingerprint_provenance=receipt['provenance'],
                index_sha256=sha256_file(args.validation_index),
                **metadata_extra,
                **({} if fingerprint_model else {'graph_cache': graph_cache}))
        else:
            validator_kwargs = {"graph_cache": graph_cache, **metadata_extra}
            if graphormer_validation_settings is not None:
                validator_kwargs['graphormer_settings'] = graphormer_validation_settings
                validator_kwargs['graphormer_cache'] = graphormer_validation_cache
            if weight_averaging["enabled"]:
                validator_kwargs["index_binding"] = {
                    "path": str(args.validation_index.resolve()), "sha256": sha256_file(args.validation_index),
                }
            retrieval_validator = AlignmentRetrievalValidator(index, config.retrieval_validation,
                                                            save_path / "validation_retrieval", **validator_kwargs)

    fulltrain_audit = None
    if args.formal_fulltrain:
        from SpecEmbedding.data.tokenizer import Tokenizer
        classified_data, fulltrain_audit = classified_full_spectra(
            args.data_path, config.fulltrain.expected_counts.to_dict(), args.exclude_val_query_indices,
            Tokenizer(**config.data.tokenizer.to_dict()),
        )
    else:
        classified_data = get_classified_data(
            dataset_type=args.dataset_type,
            data_path=args.data_path,
            cache_path=args.cache_path,
            cache_file=args.tokenset_cache,
        )
    exclusion_report = {
        "query_indices": [],
        "smiles": [],
        "keys": [],
    }
    if args.formal_fulltrain:
        exclusion_report = fulltrain_audit["validation_exclusion_report"]
    if args.exclude_val_query_indices and not args.formal_fulltrain:
        provider = get_provider(args.dataset_type, args.data_path)
        val_raw = provider.load_data(mode="val")
        classified_data, exclusion_report = filter_classified_validation(
            classified_data,
            val_raw,
            args.exclude_val_query_indices,
        )
        logging.info("Validation exclusion report: %s", exclusion_report)
    train_data = classified_data['train_data']
    train_keys = classified_data['train_keys']
    val_data = classified_data['val_data']
    val_keys = classified_data['val_keys']

    # 检查预训练权重
    pretrained_spec_path = args.pretrained_spec
    if pretrained_spec_path and not os.path.exists(pretrained_spec_path):
        logging.warning(f"Pretrained SpecEmbedding not found at {pretrained_spec_path}.")
        logging.warning("Training will start from scratch (random initialization) for the MS Encoder.")
        pretrained_spec_path = None
    elif not pretrained_spec_path and not args.spectrum_initialization:
        logging.warning("No --pretrained_spec provided. MS Encoder will train from scratch.")

    if pretrained_spec_path:
        logging.info(f"Loading pretrained SpecEmbedding from {pretrained_spec_path}")
        spec_encoder = SiameseModel(
            embedding_dim=config.model.spec_encoder.embedding_dim,
            n_head=config.model.spec_encoder.n_head,
            n_layer=config.model.spec_encoder.n_layer,
            dim_feedward=config.model.spec_encoder.dim_feedward,
            dim_target=config.model.spec_encoder.dim_target,
            feedward_activation=config.model.spec_encoder.feedward_activation
        )
        spec_encoder.load_state_dict(torch.load(pretrained_spec_path, map_location=device))
    else:
        spec_encoder = None

    # 启动两阶段对齐训练流水线
    logging.info("\nStarting the two-stage cross-modal alignment training pipeline...")

    final_model = train_align(
        train_data=train_data,
        train_keys=train_keys,
        val_data=val_data,
        val_keys=val_keys,
        spec_encoder=spec_encoder,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        graph_cache_size=args.graph_cache_size,
        mol_norm_type=args.mol_norm_type,
        mol_norm_eps=args.mol_norm_eps,
        device=device,
        seed=args.seed,
        formal_fulltrain=args.formal_fulltrain,
        retrieval_validator=retrieval_validator,
        training_candidates=training_candidates,
        candidate_input_receipt=candidate_input_receipt,
        score_pool_inputs=score_pool_inputs,
        score_pool_input_fingerprint=score_pool_input_fingerprint,
        score_pool_refresh_root=args.score_pool_refresh_root,
        fingerprint_inputs=fingerprint_inputs,
        fingerprint_smiles=fingerprint_smiles,
        spectrum_metadata=spectrum_metadata,
        spectrum_condition_metadata=spectrum_condition_metadata,
        spectrum_targets=spectrum_targets,
        spectrum_initialization=args.spectrum_initialization,
        graphormer_runtime=graphormer_runtime,
        negative_graph_cache=negative_graph_cache,
        selection_metadata={
            "dataset_type": args.dataset_type,
            "candidate_training_input": candidate_input_fingerprint,
            **({'candidate_negative_graph_cache': negative_graph_cache_binding}
               if negative_graph_cache_binding is not None else {}),
            "score_pool_training_input": score_pool_input_fingerprint,
            **({'score_pool_input_provenance': dict(score_pool_inputs.receipt)}
               if score_pool_inputs is not None else {}),
            "validation_graph_cache": graph_receipt,
            "validation_index": ({"path": str(args.validation_index.resolve()),
                                  "sha256": sha256_file(args.validation_index)}
                                 if args.validation_index else None),
            "data_path": str(Path(args.data_path).resolve()),
            "tokenset_cache": (
                str(Path(args.tokenset_cache).resolve())
                if args.tokenset_cache
                else None
            ),
            "seed": args.seed,
            "exclude_val_query_indices": args.exclude_val_query_indices,
            "validation_exclusion_report": exclusion_report,
            "fulltrain_audit": fulltrain_audit,
            **({'training_fingerprint_cache': fingerprint_inputs['train']['cache'],
                'validation_fingerprint_cache': fingerprint_inputs['validation']['cache']} if uses_fingerprints else {}),
            **({'spectrum_condition_metadata': condition_metadata_receipts}
               if condition_metadata_receipts is not None else {}),
            **({'candidate_distillation_manifest': candidate_distillation_manifest_fingerprint}
               if candidate_distillation_manifest_fingerprint is not None else {}),
            **({'graphormer_relations': graphormer_runtime_receipt}
               if graphormer_runtime_receipt is not None else {}),
            **({'graphormer_training_relations': graphormer_training_runtime_receipt}
               if graphormer_training_runtime_receipt is not None else {}),
        },
        alignment_initialization=parent_cli_settings,
        candidate_distillation=candidate_distillation,
    )

    if negative_graph_cache_binding is not None:
        from SpecEmbedding.utils.candidate_graph_cache import verify_candidate_graph_cache_stable

        cache_after = verify_candidate_graph_cache_stable(negative_graph_cache_binding)
        cache_receipt_path = save_path / "candidate_negative_graph_cache_receipt.json"
        with cache_receipt_path.open("x", encoding="utf-8") as handle:
            json.dump({
                "state": "candidate_negative_graph_cache_stable_after_training",
                "binding": negative_graph_cache_binding,
                "after": cache_after,
            }, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    if candidate_distillation_manifest_fingerprint is not None:
        if sha256_file(args.candidate_distillation_manifest) != candidate_distillation_manifest_fingerprint["sha256"]:
            raise ValueError("Candidate-distillation manifest changed during training")

    if args.validation_graph_cache:
        _, final_graph_receipt = load_validation_graph_cache(args.validation_index, index, args.validation_graph_cache)
        if final_graph_receipt != graph_receipt:
            raise ValueError("Validation graph cache changed during training")
    if uses_fingerprints:
        for split, index_path, cache_path in (('train', args.fingerprint_training_index, args.training_fingerprint_cache),
                                               ('validation', args.validation_index, args.validation_fingerprint_cache)):
            _, verified = load_alignment_fingerprints(
                args.data_path, index_path, split, cache_path, counts=config.fulltrain.expected_counts.to_dict(),
                exclusions=args.exclude_val_query_indices, tokenizer_config=config.data.tokenizer.to_dict(),
                settings=config.molecule_fingerprints.to_dict(), pool_cache_size=candidate_settings['pool_cache_size'])
            if verified != fingerprint_inputs[split]:
                raise ValueError('Fingerprint inputs changed during training')
    if spectrum_metadata is not None:
        _, observed = load_spectrum_metadata(args.data_path, args.spectrum_metadata_cache,
            counts=config.fulltrain.expected_counts.to_dict(), exclusions=args.exclude_val_query_indices,
            tokenizer_config=config.data.tokenizer.to_dict(), settings=adduct_settings, index=index)
        if observed != metadata_receipts:
            raise ValueError('Adduct inputs changed during training')
    if spectrum_condition_metadata is not None:
        observed_conditions = {
            split: load_spectrum_condition_cache(
                args.data_path, args.spectrum_condition_cache, split,
                expected_counts=config.fulltrain.expected_counts.to_dict(), exclusions=args.exclude_val_query_indices,
                tokenizer_config=config.data.tokenizer.to_dict(), settings=condition_settings,
                index=index if split == 'val' else None).provenance
            for split in ('train', 'val')
        }
        if observed_conditions != condition_metadata_receipts:
            raise ValueError('Global spectrum condition inputs changed during training')
    if spectrum_targets is not None:
        observed = load_spectrum_target_cache(args.data_path, args.spectrum_target_cache,
            config.fulltrain.expected_counts.to_dict(), args.exclude_val_query_indices,
            config.data.tokenizer.to_dict(), auxiliary_settings['target'])
        if observed.provenance != spectrum_targets.provenance:
            raise ValueError('Spectrum auxiliary targets changed during training')
    if score_pool_inputs is not None:
        observed_inputs, observed_fingerprint = read_score_pool_alignment_input(
            args.score_pool_training_input,
            training_candidates,
            candidate_input_receipt,
            data_path=args.data_path,
            candidate_settings=candidate_settings,
            settings=score_pool_settings,
            tokenizer_config=config.data.tokenizer.to_dict(),
        )
        if observed_inputs.receipt != score_pool_inputs.receipt or observed_fingerprint != score_pool_input_fingerprint:
            raise ValueError('Score-pool input changed during training')

    logging.info("\nTraining complete! The final aligned model is returned and ready for evaluation/inference.")

    # 最终保存
    final_model_path = os.path.join(args.save_dir, "final_aligned_model.pth")
    torch.save(final_model.state_dict(), final_model_path)
    logging.info(f"Saved final end-to-end aligned model to {final_model_path}")

if __name__ == "__main__":
    main()
