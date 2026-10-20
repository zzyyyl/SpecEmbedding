"""One isolated v1.5 baseline: CPU audit, GPU alignment-42, Mass/relative/seed42."""

import argparse
import fcntl
import hashlib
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
from SpecEmbedding.utils.alignment_initialization import validate_alignment_initialization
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
from SpecEmbedding.utils.gpu import gpu_inventory, gpu_snapshot, parse_cuda_device
from SpecEmbedding.utils.gpu_pool import (
    add_gpu_arguments,
    pin_pool,
    pool_environment,
    validate_gpu_arguments,
    wait_for_any_gpu,
)
from SpecEmbedding.utils.gpu_stage_claim import (
    popen_with_claim,
    process_identity,
    settle_controller_failure,
    wait_for_stage_gpu_claim,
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

_CPU_LEAF_PHASES = (
    "preflight", "import_v15", "import_validation", "check_before_baseline", "audit_baseline",
    "check_before_alignment", "audit_alignment",
)
_CPU_LEAF_MAIN_AS_BYTES = 64 * 1024**4
_CPU_LEAF_MAIN_DATA_BYTES = 32 * 1024**3
_CPU_LEAF_A33_MAIN_AS_BYTES = 32 * 1024**3
_CPU_LEAF_A33_MAIN_DATA_BYTES = 16 * 1024**3
_CPU_LEAF_SOURCE_FILES = (
    "run_massspecgym_v15.py",
    "SpecEmbedding/utils/massspecgym_v15.py",
    "SpecEmbedding/utils/retrieval_validation.py",
    "SpecEmbedding/utils/candidate_training.py",
    "SpecEmbedding/utils/candidate_graph_cache.py",
    "SpecEmbedding/utils/molecule_graph_cache.py",
    "SpecEmbedding/utils/graphormer_execution.py",
    "SpecEmbedding/utils/graphormer_runtime.py",
    "SpecEmbedding/utils/graphormer_relations.py",
    "SpecEmbedding/models_graphormer.py",
    "SpecEmbedding/data/datasets_align.py",
    "SpecEmbedding/data/datasets_candidates.py",
    "SpecEmbedding/data/graph_utils.py",
    "SpecEmbedding/utils/optimization_audit.py",
    "SpecEmbedding/utils/formal_alignment.py",
    "train_align.py",
    "alignment_validation.py",
)


_A29_MODEL_FIELDS = frozenset({"spec_encoder", "mol_encoder", "align", "inbatch_sigmoid", "type"})
_A29_SPEC_ENCODER_FIELDS = frozenset({
    "embedding_dim", "n_head", "n_layer", "dim_feedward", "dim_target", "feedward_activation",
})
_A29_MOL_ENCODER_FIELDS = frozenset({
    "emb_dim", "n_layers", "dropout_rate", "size_feature_dim", "norm_type", "norm_eps", "graph_policy",
})
_A29_ALIGN_FIELDS = frozenset({"final_dim", "dropout_rate", "tau"})
_A29_EXCLUDE_VAL_QUERY_INDICES = (7686, 7687, 7688, 8464, 8465, 8466)
_A12_PARENT_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
_A12_PARENT_SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"


def _continuation_cli_values(args):
    """Return the explicit parent/KD bindings supplied to this runner."""

    return (
        getattr(args, "alignment_parent_checkpoint", None),
        getattr(args, "alignment_parent_checkpoint_sha256", None),
        getattr(args, "alignment_parent_selection", None),
        getattr(args, "alignment_parent_selection_sha256", None),
        getattr(args, "candidate_distillation_manifest", None),
        getattr(args, "candidate_distillation_manifest_sha256", None),
    )


def _continuation_command_args(args):
    """Build the exact train_align continuation flags, preserving legacy commands."""

    parent_values = _continuation_cli_values(args)
    parent = parent_values[:4]
    manifest, manifest_sha = parent_values[4:]
    if any(value is not None for value in parent) and not all(value is not None for value in parent):
        raise ValueError("All four alignment-parent arguments are required together")
    if (manifest is None) != (manifest_sha is None):
        raise ValueError("Candidate-distillation manifest path and SHA-256 are required together")
    command = []
    if all(value is not None for value in parent):
        command.extend([
            "--alignment-parent-checkpoint", str(parent[0]),
            "--alignment-parent-checkpoint-sha256", str(parent[1]),
            "--alignment-parent-selection", str(parent[2]),
            "--alignment-parent-selection-sha256", str(parent[3]),
        ])
    if manifest is not None:
        command.extend([
            "--candidate-distillation-manifest", str(manifest),
            "--candidate-distillation-manifest-sha256", str(manifest_sha),
        ])
    return command


def _candidate_distillation_source_inputs(manifest_path, manifest_sha256, distillation_receipt):
    """Flatten the verified teacher receipt into auditable path/SHA input records."""

    manifest_path = Path(manifest_path).resolve()
    if not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64:
        raise ValueError("Candidate-distillation manifest SHA-256 is incomplete")
    observed_manifest_sha256 = sha256_file(manifest_path)
    if observed_manifest_sha256 != manifest_sha256:
        raise ValueError("Candidate-distillation manifest changed after its explicit SHA binding")
    result = {"candidate_distillation_manifest": {
        "path": str(manifest_path), "sha256": manifest_sha256}}
    provenance = distillation_receipt.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Candidate-distillation receipt lacks source provenance")
    for teacher_name in ("teacher_a12", "teacher_a22"):
        binding = distillation_receipt.get(teacher_name)
        chain = provenance.get(teacher_name)
        if not isinstance(binding, dict) or not isinstance(chain, dict):
            raise ValueError(f"Candidate-distillation {teacher_name} source chain is incomplete")
        matrix_path = binding.get("matrix_path")
        matrix_sha = binding.get("matrix_file_sha256")
        if not isinstance(matrix_path, str) or not isinstance(matrix_sha, str):
            raise ValueError(f"Candidate-distillation {teacher_name} matrix binding is incomplete")
        matrix = Path(matrix_path).resolve()
        if not matrix.is_file() or sha256_file(matrix) != matrix_sha:
            raise ValueError(f"Candidate-distillation {teacher_name} matrix changed")
        result[f"candidate_distillation_{teacher_name}_matrix"] = {
            "path": str(matrix), "sha256": matrix_sha}
        for artifact_name in ("checkpoint", "selection", "measurement"):
            artifact = chain.get(artifact_name)
            if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
                raise ValueError(f"Candidate-distillation {teacher_name} {artifact_name} binding is incomplete")
            path = Path(artifact["path"]).resolve()
            digest = artifact.get("sha256")
            if not path.is_file() or not isinstance(digest, str) or sha256_file(path) != digest:
                raise ValueError(f"Candidate-distillation {teacher_name} {artifact_name} changed")
            result[f"candidate_distillation_{teacher_name}_{artifact_name}"] = {
                "path": str(path), "sha256": digest}
    return result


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


def _validate_continuation_scope(args, runtime_config):
    """Fail closed for the explicit A31/A32 parent/KD continuation opt-in.

    The ordinary runner has no parent or teacher behavior.  This gate only
    becomes active when the runtime config explicitly enables the new fields;
    the teacher score files themselves are bound by the completion audit and
    by the bounded A32 runner before ``train_align`` receives lookup objects.
    """

    align_config = runtime_config.get("train", {}).get("align", {})
    parent = align_config.get("parent_initialization")
    distillation = align_config.get("candidate_distillation")
    parent_enabled = isinstance(parent, dict) and parent.get("enabled") is True
    distill_enabled = isinstance(distillation, dict) and distillation.get("enabled") is True
    continuation_cli = _continuation_cli_values(args)
    parent_cli = continuation_cli[:4]
    manifest_cli, manifest_sha_cli = continuation_cli[4:]
    if not parent_enabled and not distill_enabled:
        if (any(value is not None for value in parent_cli) or manifest_cli is not None
                or manifest_sha_cli is not None
                or getattr(args, "alignment_continuation", None) is not None):
            raise ValueError("A31/A32 continuation flags require enabled parent initialization")
        return None

    def reject(message):
        raise ValueError(f"A31/A32 continuation scope violation: {message}")

    if any(value is not None for value in parent_cli) and not all(value is not None for value in parent_cli):
        reject("all four parent checkpoint/selection arguments are required together")
    if not all(value is not None for value in parent_cli):
        reject("explicit parent checkpoint/selection arguments are required")
    expected_parent = {
        "parent_checkpoint": str(Path(parent_cli[0]).expanduser().resolve()),
        "parent_checkpoint_sha256": parent_cli[1],
        "parent_selection": str(Path(parent_cli[2]).expanduser().resolve()),
        "parent_selection_sha256": parent_cli[3],
    }
    for key in ("parent_checkpoint_sha256", "parent_selection_sha256"):
        value = expected_parent[key]
        if (not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)):
            reject(f"{key} must be a lowercase SHA-256 digest")
    if (expected_parent["parent_checkpoint"] != str(parent.get("parent_checkpoint"))
            or expected_parent["parent_selection"] != str(parent.get("parent_selection"))
            or expected_parent["parent_checkpoint_sha256"] != parent.get("parent_checkpoint_sha256")
            or expected_parent["parent_selection_sha256"] != parent.get("parent_selection_sha256")):
        reject("explicit parent binding differs from train.align.parent_initialization")
    for key in ("parent_checkpoint", "parent_selection"):
        path = Path(expected_parent[key])
        if not path.is_file() or sha256_file(path) != expected_parent[f"{key}_sha256"]:
            reject(f"{key} is missing or changed")
    if distill_enabled and manifest_cli is None:
        reject("enabled candidate distillation requires --candidate-distillation-manifest")
    if distill_enabled and manifest_sha_cli is None:
        reject("enabled candidate distillation requires --candidate-distillation-manifest-sha256")
    if (manifest_cli is None) != (manifest_sha_cli is None):
        reject("candidate-distillation manifest path and SHA-256 are required together")
    if not distill_enabled and (manifest_cli is not None or manifest_sha_cli is not None):
        reject("A31 cannot receive a candidate-distillation manifest")
    if manifest_cli is not None:
        manifest_path = Path(manifest_cli).expanduser().resolve()
        if not manifest_path.is_file():
            reject("candidate-distillation manifest does not exist")
        if (not isinstance(manifest_sha_cli, str) or len(manifest_sha_cli) != 64
                or any(char not in "0123456789abcdef" for char in manifest_sha_cli)):
            reject("candidate-distillation manifest SHA-256 must be a lowercase 64-character digest")
        if sha256_file(manifest_path) != manifest_sha_cli:
            reject("candidate-distillation manifest differs from its explicit SHA-256 binding")

    if not parent_enabled:
        reject("candidate distillation cannot run without explicit parent initialization")
    if not getattr(args, "optimize_alignment", False):
        reject("requires formal alignment optimization")
    if not getattr(args, "checkpoint_model_config", False):
        reject("requires the frozen parent model configuration")
    for name in ("prepared_data", "prepared_validation_index", "alignment_training_candidates"):
        if getattr(args, name, None) is None:
            reject(f"requires complete prepared input: {name}")
    if getattr(args, "molecule_input", "gine") != "gine" or runtime_config.get("model", {}).get("type", "gine") != "gine":
        reject("only the plain GINE model is allowed")
    model_config = runtime_config.get("model", {})
    if set(model_config) not in ({"spec_encoder", "mol_encoder", "align"},
                                 {"type", "spec_encoder", "mol_encoder", "align"}):
        reject("no auxiliary, conditioning, sigmoid, graph-context, or fingerprint feature is allowed")
    if model_config.get("type", "gine") != "gine":
        reject("only the plain GINE model is allowed")
    if set(model_config.get("spec_encoder", {})) != _A29_SPEC_ENCODER_FIELDS:
        reject("the spectrum encoder must use the complete A12 plain-GINE fields")
    if set(model_config.get("mol_encoder", {})) != _A29_MOL_ENCODER_FIELDS:
        reject("the molecular encoder must use the complete A12 plain-GINE fields")
    if set(model_config.get("align", {})) != _A29_ALIGN_FIELDS:
        reject("the alignment projection must use the complete A12 plain-GINE fields")
    try:
        parent_binding = validate_alignment_initialization(parent, model_config=model_config)
    except ValueError as error:
        reject(str(error))
    if (parent_binding.get("parent_checkpoint_sha256") != _A12_PARENT_CHECKPOINT_SHA256
            or parent_binding.get("parent_selection_sha256") != _A12_PARENT_SELECTION_SHA256):
        reject("parent must be the audited A12 epoch-22 checkpoint and selection")
    selection_state = parent_binding.get("selection_state", {})
    snapshot = selection_state.get("config_snapshot", {}) if isinstance(selection_state, dict) else {}
    if isinstance(snapshot, dict) and snapshot.get("augmentation") is not None:
        if snapshot["augmentation"] != runtime_config.get("augmentation"):
            reject("augmentation differs from the bound A12 parent snapshot")
    if isinstance(snapshot, dict) and snapshot.get("retrieval_validation") is not None:
        if snapshot["retrieval_validation"] != runtime_config.get("retrieval_validation"):
            reject("validation evaluator settings differ from the bound A12 parent snapshot")
    if isinstance(snapshot, dict) and isinstance(snapshot.get("data"), dict):
        if snapshot["data"].get("tokenizer") != runtime_config.get("data", {}).get("tokenizer"):
            reject("tokenizer settings differ from the bound A12 parent snapshot")

    expected_align = {
        "batching": "mass_blocks", "mass_block_size": 32, "batch_size": 128,
        "epochs_stage1": 50, "epochs_stage2": 100, "lr": 1e-4,
        "weight_decay": 1e-4, "patience": 5,
    }
    for name, expected in expected_align.items():
        if align_config.get(name) != expected:
            reject(f"train.align.{name} must remain {expected!r}")
    if align_config.get("candidate_supervision") != {
        "enabled": True, "negative_count": 16, "loss_weight": 2.0,
        "pool_cache_size": 128, "graph_cache_size": 10000,
    }:
        reject("candidate supervision must remain the A12 natural 16-source recipe")
    for key in ("score_pool_training", "weight_averaging"):
        value = align_config.get(key)
        if isinstance(value, dict) and value.get("enabled"):
            reject(f"{key} is not allowed")
    if align_config.get("spectrum_initialization") is not None:
        reject("spectrum pretraining is not allowed")
    if getattr(args, "alignment_mol_augmentation", None) is not None:
        reject("molecular augmentation overrides are not allowed")
    for name in (
            "spectrum_pretraining_input", "prepared_spectrum_pretraining", "spectrum_metadata_cache",
            "spectrum_condition_cache", "spectrum_target_cache", "score_pool_training_input",
            "score_pool_graph_cache", "fingerprint_training_index", "training_fingerprint_cache",
            "validation_fingerprint_cache", "baseline_fingerprint_cache", "baseline_spectrum_metadata_cache",
            "baseline_spectrum_condition_cache"):
        if getattr(args, name, None) is not None:
            reject(f"{name} is not allowed")
    if getattr(args, "score_pool_training", False) or getattr(args, "candidate_partition_correction", False):
        reject("score-pool, partition-correction, and other candidate variants are not allowed")
    if isinstance(runtime_config.get("simulation_subset"), dict) and runtime_config["simulation_subset"].get("enabled"):
        reject("simulation subsets are not allowed")
    fulltrain = runtime_config.get("fulltrain", {})
    if (runtime_config.get("general", {}).get("seed") != 42
            or fulltrain.get("v15", {}).get("alignment_seed") != 42
            or fulltrain.get("v15", {}).get("graph_policy") != "rdkit_sanitized"
            or fulltrain.get("expected_counts") != {"train": 194119, "val": 19429, "test": 17556}
            or tuple(fulltrain.get("exclude_val_query_indices", ())) != _A29_EXCLUDE_VAL_QUERY_INDICES
            or fulltrain.get("candidate_types") != ["mass"]):
        reject("full train/validation counts, exclusions, seed, or Mass candidate protocol changed")
    retrieval = runtime_config.get("retrieval_validation", {})
    if retrieval.get("mol_batch_size") != 1024 or retrieval.get("spec_batch_size") != 128:
        reject("validation evaluator must retain the A12 mol_batch_size=1024/spec_batch_size=128")
    baseline_checkpoint = getattr(args, "baseline_checkpoint", None)
    if baseline_checkpoint is None or Path(baseline_checkpoint).resolve() != Path(parent_binding["parent_checkpoint"]).resolve():
        reject("baseline_checkpoint must be the same path as parent_initialization.parent_checkpoint")
    if getattr(args, "alignment_continuation", None) is None:
        reject("requires explicit --alignment-continuation a31 or a32 opt-in")

    if distill_enabled:
        if not isinstance(distillation, dict) or set(distillation) != {"enabled", "tau", "temperature", "coefficient"}:
            reject("candidate_distillation has incomplete or unknown fields")
        if distillation != {"enabled": True, "tau": 0.07, "temperature": 2.0, "coefficient": 0.5}:
            reject("candidate_distillation is fixed at tau=.07, T=2, lambda=.5")
        if args.alignment_continuation != "a32":
            reject("--alignment-continuation does not match the enabled candidate-distillation variant")
        return "A32"
    if distillation not in (None, {"enabled": False, "tau": 0.07, "temperature": 2.0, "coefficient": 0.5}):
        reject("A31 must explicitly disable candidate distillation")
    if args.alignment_continuation != "a31":
        reject("--alignment-continuation does not match the disabled-teacher variant")
    return "A31"


def _validate_graphormer_scope(runtime_config, *, molecule_input, candidate_settings,
                               score_pool_settings):
    """Validate the final A33 recipe after all runner overrides are applied."""
    if molecule_input != "graphormer":
        return
    align = runtime_config.get("train", {}).get("align", {})
    augmentation = runtime_config.get("augmentation", {})
    expected_align = {
        "batching": "mass_blocks",
        "mass_block_size": 32,
        "batch_size": 128,
    }
    if any(align.get(name) != expected for name, expected in expected_align.items()):
        raise ValueError("Graphormer requires the registered A33 batch128 mass-block/32 recipe")
    if candidate_settings != {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    }:
        raise ValueError("Graphormer requires the registered A33 natural 16-candidate loss-weight-2 recipe")
    if score_pool_settings.get("enabled") is not False:
        raise ValueError("Graphormer cannot combine score-pool candidate training")
    if align.get("weight_averaging", {}).get("enabled", False):
        raise ValueError("Graphormer cannot combine weight averaging")
    if align.get("parent_initialization", {}).get("enabled", False):
        raise ValueError("Graphormer requires fresh initialization")
    if align.get("candidate_distillation", {}).get("enabled", False):
        raise ValueError("Graphormer cannot combine candidate distillation")
    if align.get("spectrum_initialization") is not None:
        raise ValueError("Graphormer cannot combine spectrum pretraining")
    if (augmentation.get("edge_mask_mode") != "independent_rows"
            or float(augmentation.get("node_drop_rate", float("nan"))) != 0.1
            or float(augmentation.get("edge_mask_rate", float("nan"))) != 0.1):
        raise ValueError("Graphormer requires independent_rows graph augmentation at node/edge rate 0.1")
    train_relations = align.get("graphormer_relations")
    validation_relations = runtime_config.get("retrieval_validation", {}).get("graphormer_relations")
    fields = {"backend", "source_fingerprint", "schema_version", "cache_max_bytes"}
    if (not isinstance(train_relations, dict) or not isinstance(validation_relations, dict)
            or set(train_relations) != fields or set(validation_relations) != fields):
        raise ValueError("Graphormer requires explicit train and validation relation runtime settings")
    semantic_fields = fields - {"cache_max_bytes"}
    if any(train_relations.get(name) != validation_relations.get(name) for name in semantic_fields):
        raise ValueError("Graphormer train and validation relation settings differ")
    for relation in (train_relations, validation_relations):
        fingerprint = relation["source_fingerprint"]
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(char not in "0123456789abcdef" for char in fingerprint)
                or type(relation["cache_max_bytes"]) is not int or relation["cache_max_bytes"] <= 0):
            raise ValueError("Graphormer relation runtime has an invalid source fingerprint or cache capacity")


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


def _claim_event(progress, state, **details):
    """Append one auditable lease transition to a GPU stage status record."""

    event = {"state": state, "at": now(), **details}
    progress.setdefault("gpu_claim_lifecycle", []).append(event)
    summary = progress.setdefault("gpu_claim", {})
    summary.update({key: value for key, value in event.items() if key != "at"})


def _claim_owner(args, manifest, status, stage):
    identity = process_identity(os.getpid())
    source_commit = manifest.get("git_commit")
    if not isinstance(source_commit, str) or not source_commit:
        raise ValueError("GPU claim owner requires the pinned source commit")
    return {
        "schema_version": 1,
        "runner": "run_massspecgym_v15",
        "stage": stage["name"],
        "controller_pid": identity["pid"],
        "controller_starttime": identity["starttime"],
        "source_commit": source_commit,
        "runtime_config_sha256": status["runtime_config_sha256"],
        "output_root": str(args.output_root),
        "status_path": str(args.output_root / "status.json"),
    }


def _run_claimed_gpu_child(stage, claim, child_environment, log_path, owner, progress, status_path, status):
    """Run one claimed direct child and close the lease on a known outcome.

    A controller exception with an unknown child state detaches its descriptor;
    the child then remains the only owner of the flock until it exits.  There
    is no restart path after ``Popen`` succeeds.
    """

    process = None
    child_confirmed_exited = False
    claim_closed = False
    child_identity = None
    try:
        with log_path.open("x") as handle:
            process = popen_with_claim(
                stage["command"], claim, cwd=ROOT, env=child_environment,
                stdout=handle, stderr=subprocess.STDOUT, text=True,
            )
            child_identity = process_identity(process.pid)
            progress["gpu_child"] = child_identity
            _claim_event(
                progress, "child_started", gpu_pid=child_identity["pid"],
                gpu_starttime=child_identity["starttime"],
            )
            claim.write({
                **owner, "state": "running", "gpu_index": progress["gpu_selection"]["index"],
                "gpu_uuid": progress["gpu_selection"]["uuid"],
                "child_pid": child_identity["pid"], "child_starttime": child_identity["starttime"],
            })
            write_json(status_path, status)
            try:
                child_exit = int(process.wait())
            except BaseException:
                outcome = settle_controller_failure(claim, process, owner)
                claim_closed = True
                _claim_event(progress, outcome["claim_state"], **outcome)
                write_json(status_path, status)
                raise
            child_confirmed_exited = True
            claim.release({
                **owner, "state": "released", "gpu_index": progress["gpu_selection"]["index"],
                "gpu_uuid": progress["gpu_selection"]["uuid"],
                "child_pid": child_identity["pid"], "child_starttime": child_identity["starttime"],
                "child_exit_code": child_exit,
            })
            claim_closed = True
            _claim_event(progress, "released", child_exit_code=child_exit, claim_released=True)
            write_json(status_path, status)
            if child_exit != 0:
                raise subprocess.CalledProcessError(child_exit, stage["command"])
            return child_exit
    except BaseException:
        if not claim_closed and process is None:
            # No child inherited the descriptor (log creation or Popen failed),
            # so releasing the admission claim is safe and terminal.
            claim.release({**owner, "state": "released_before_child"})
            claim_closed = True
            _claim_event(progress, "released_before_child", claim_released=True)
            write_json(status_path, status)
        elif not claim_closed and process is not None and not child_confirmed_exited:
            outcome = settle_controller_failure(claim, process, owner)
            claim_closed = True
            _claim_event(progress, outcome["claim_state"], **outcome)
            write_json(status_path, status)
        raise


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
        if getattr(args, "candidate_graph_cache", None) is not None:
            result[1]["command"] += ["--candidate-graph-cache", str(args.candidate_graph_cache)]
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
    alignment_stage = next((stage for stage in result if stage["name"] == "alignment42"), None)
    continuation_args = _continuation_command_args(args)
    if continuation_args:
        if alignment_stage is None:
            raise ValueError("Continuation bindings require an alignment42 command")
        alignment_stage["command"].extend(continuation_args)
    return result


def _bind_candidate_graph_cache(candidate_index, candidate_receipt, cache_root):
    """Fully audit and fingerprint a read-only cache against the existing candidate index."""

    from SpecEmbedding.utils.candidate_graph_cache import load_candidate_graph_cache

    store, binding = load_candidate_graph_cache(candidate_index, cache_root)
    del store
    index_provenance = getattr(candidate_index, "provenance", None)
    receipt_provenance = candidate_receipt.get("provenance") if isinstance(candidate_receipt, dict) else None
    graph_provenance = binding.get("provenance") if isinstance(binding, dict) else None
    if (not isinstance(index_provenance, dict) or not isinstance(receipt_provenance, dict)
            or not isinstance(graph_provenance, dict)
            or graph_provenance.get("index_sha256") != index_provenance.get("sha256")
            or graph_provenance.get("dataset_manifest_sha256") != index_provenance.get("dataset_manifest_sha256")
            or receipt_provenance.get("sha256") != index_provenance.get("sha256")
            or receipt_provenance.get("dataset_manifest_sha256") != index_provenance.get("dataset_manifest_sha256")):
        raise ValueError("Candidate graph cache is not bound to the verified natural candidate input")
    if (binding.get("enabled") is not True
            or not isinstance(binding.get("manifest"), dict)
            or not isinstance(binding.get("audit"), dict)
            or not isinstance(binding.get("files"), dict)
            or not isinstance(binding.get("payload_stats"), dict)
            or set(binding.get("files", {})) != set(binding.get("payload_stats", {}))
            or binding.get("directory") != str(Path(cache_root).expanduser().resolve())):
        raise ValueError("Candidate graph cache helper returned an incomplete full-audit binding")

    root = Path(binding["directory"])
    inputs = {
        "candidate_graph_cache_manifest": binding["manifest"],
        "candidate_graph_cache_audit": binding["audit"],
    }
    for name, entry in binding["files"].items():
        inputs[f"candidate_graph_cache_payload_{name}"] = {
            "path": str(root / str(entry["filename"])),
            "bytes": entry["bytes"],
            "sha256": entry["sha256"],
        }
    return binding, inputs


def preflight(args):
    gpu_claim_root = getattr(args, "gpu_claim_root", None)
    if gpu_claim_root is not None:
        if not getattr(args, "optimize_alignment", False):
            raise ValueError("--gpu-claim-root requires --optimize-alignment; nested rerank GPU children are unsupported")
        requested_gpus = list(getattr(args, "gpus", None) or [getattr(args, "gpu", None)])
        if any(index not in (0, 1) for index in requested_gpus):
            raise ValueError("--gpu-claim-root supports physical GPU 0 and GPU 1 only")
        gpu_claim_root = Path(gpu_claim_root).expanduser()
        if not gpu_claim_root.is_absolute():
            raise ValueError("--gpu-claim-root must be an absolute path")
        gpu_claim_root = gpu_claim_root.resolve()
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
    graphormer_model = getattr(args, 'molecule_input', 'gine') == 'graphormer'
    fingerprint_model = getattr(args, 'molecule_input', 'gine') == 'fingerprint'
    uses_fingerprints = getattr(args, 'molecule_input', 'gine') in ('fingerprint', 'gine_fingerprint')
    independent_baseline = getattr(args, 'checkpoint_model_config', False) or uses_fingerprints or graphormer_model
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
    if graphormer_model:
        if (not getattr(args, 'optimize_alignment', False)
                or getattr(args, 'prepared_data', None) is None
                or getattr(args, 'prepared_validation_index', None) is None
                or getattr(args, 'validation_graph_cache', None) is None
                or getattr(args, 'alignment_training_candidates', None) is None
                or not getattr(args, 'checkpoint_model_config', False)
                or uses_fingerprints):
            raise ValueError('Graphormer requires fresh formal training, natural candidates and an audited graph cache')
        formal_model_type(config.model.to_dict())
    candidate_graph_cache_path = getattr(args, "candidate_graph_cache", None)
    if candidate_graph_cache_path is not None:
        candidate_graph_cache_path = Path(candidate_graph_cache_path).expanduser().resolve()
        args.candidate_graph_cache = candidate_graph_cache_path
        if (not candidate_graph_cache_path.is_dir()
                or candidate_graph_cache_path.is_relative_to(Path("/home"))):
            raise ValueError("Candidate graph cache must be an existing directory outside /home")
    if candidate_graph_cache_path is not None and (
            not graphormer_model or not getattr(args, "optimize_alignment", False)
            or getattr(args, "prepared_data", None) is None
            or getattr(args, "prepared_validation_index", None) is None
            or getattr(args, "alignment_training_candidates", None) is None
            or not getattr(args, "checkpoint_model_config", False)
            or getattr(config.train.align, "num_workers", None) != 0
            or getattr(args, "baseline_checkpoint", None) is None):
        raise ValueError(
            "--candidate-graph-cache requires the strict fresh A33 Graphormer candidate worker0 scope"
        )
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
    elif getattr(args, 'molecule_input', 'gine') == 'graphormer':
        runtime_config['model']['type'] = 'graphormer'
    if formal_model_type(runtime_config['model']) != getattr(args, 'molecule_input', 'gine'):
        raise ValueError('Molecule input argument differs from the model configuration')
    _validate_continuation_scope(args, runtime_config)
    _validate_a29_scope(args, runtime_config)
    parent_cli = _continuation_cli_values(args)[:4]
    if all(value is not None for value in parent_cli):
        for name, path, digest in (
                ("alignment_parent_checkpoint", parent_cli[0], parent_cli[1]),
                ("alignment_parent_selection", parent_cli[2], parent_cli[3])):
            inputs[name] = {"path": str(Path(path).resolve()), "sha256": digest}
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
    distillation_manifest = getattr(args, "candidate_distillation_manifest", None)
    if distillation_manifest is not None:
        if candidate_index is None:
            raise ValueError("Candidate distillation requires the verified training candidate input")
        from SpecEmbedding.utils.candidate_distillation_audit import validate_distillation_receipt
        from SpecEmbedding.utils.candidate_distillation_inputs import read_candidate_distillation_manifest

        distillation_manifest_sha = getattr(args, "candidate_distillation_manifest_sha256", None)
        candidate_distillation = read_candidate_distillation_manifest(
            distillation_manifest, candidate_index,
            expected_manifest_sha256=distillation_manifest_sha,
        )
        distillation_receipt = candidate_distillation.receipt()
        teacher_names = ("teacher_a12", "teacher_a22")
        teacher_selection_shas = tuple(
            distillation_receipt["provenance"][name]["selection"]["sha256"] for name in teacher_names
        )
        distillation_validation = validate_distillation_receipt(
            distillation_receipt,
            expected_candidate_metadata_sha256=candidate_receipt["provenance"]["sha256"],
            expected_queries=config.fulltrain.expected_counts.train,
            expected_width=256,
            expected_teacher_checkpoints=tuple(distillation_receipt[name]["checkpoint_sha256"] for name in teacher_names),
            expected_teacher_selection_shas=teacher_selection_shas,
        )
        extra["candidate_distillation"] = distillation_receipt
        extra["candidate_distillation_validation"] = distillation_validation
        inputs.update(_candidate_distillation_source_inputs(
            distillation_manifest, distillation_manifest_sha, distillation_receipt))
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
    # Re-run after all CLI overrides and candidate/score-pool preparation have
    # been applied to runtime_config.  This closes the mutation window between
    # the early cheap gate and the manifest that will be handed to train_align.
    _validate_continuation_scope(args, runtime_config)
    _validate_graphormer_scope(
        runtime_config,
        molecule_input=getattr(args, "molecule_input", "gine"),
        candidate_settings=candidate_settings,
        score_pool_settings=score_pool_settings,
    )
    if candidate_graph_cache_path is not None:
        if candidate_index is None or candidate_receipt is None:
            raise ValueError("--candidate-graph-cache requires the audited natural candidate input")
        graph_binding, graph_inputs = _bind_candidate_graph_cache(
            candidate_index, candidate_receipt, candidate_graph_cache_path,
        )
        extra["candidate_graph_cache"] = graph_binding
        inputs.update(graph_inputs)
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
    if gpu_claim_root is not None:
        extra["gpu_claim_root"] = str(gpu_claim_root)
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
    manifest_path = args.output_root / "inputs_and_commands.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    if score_pool_enabled:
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
        selection=selection,
        manifest=manifest,
        **({
            "score_pool_settings": score_pool_settings,
            "score_pool_input_path": score_pool_input,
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


def _audit_baseline_completion(args, manifest):
    metrics = json.loads((args.output_root / "baseline_validation" / "metrics.json").read_text())
    if metrics["checkpoint_sha256"] != manifest["inputs"]["baseline_checkpoint"]["sha256"]:
        raise ValueError("Baseline checkpoint changed")
    baseline_graph_cache = (None if manifest.get('checkpoint_model', {}).get('model_type') == 'fingerprint'
                            else manifest.get('validation_graph_cache'))
    if metrics.get("validation_graph_cache") != baseline_graph_cache:
        raise ValueError("Baseline used a different validation graph cache")
    if metrics.get('checkpoint_model') != manifest.get('checkpoint_model'):
        raise ValueError('Baseline model construction changed after preflight')
    if metrics.get('spectrum_metadata') != manifest.get('baseline_spectrum_metadata'):
        raise ValueError('Baseline adduct inputs changed after preflight')
    if metrics.get('spectrum_condition_metadata') != manifest.get('baseline_spectrum_condition_metadata'):
        raise ValueError('Baseline global spectrum condition inputs changed after preflight')
    baseline_fingerprint = manifest.get('baseline_fingerprint_input')
    if metrics.get('validation_fingerprint_cache') != (
        baseline_fingerprint['cache'] if baseline_fingerprint else None
    ):
        raise ValueError('Baseline fingerprint inputs changed after preflight')
    return metrics


def _audit_alignment_selection(args, manifest, audit):
    selection_path = args.output_root / "alignment42_topk256" / "alignment_selection.json"
    selection = json.loads(selection_path.read_text())
    if selection['model_config'] != manifest['runtime_config']['model']:
        raise ValueError('Trained model construction differs from preflight')
    from SpecEmbedding.utils.fingerprint_alignment_inputs import audit_model_fingerprint_inputs

    fp_report, fp_hashes = audit_model_fingerprint_inputs(
        manifest, selection, args.output_root / 'data/MassSpecGym',
        args.output_root / 'validation/mass_val_topk256.pt')
    if fp_report is not None:
        audit['fingerprint_inputs'] = fp_report
        audit['fingerprint_artifact_sha256'] = fp_hashes
    summary = selection["stages"]["stage2"]
    if (summary["metric_for_best"] != "validation_top1_then_mrr"
            or summary["best_retrieval"]["queries"] != config.fulltrain.expected_counts.val
            - len(config.fulltrain.exclude_val_query_indices)):
        raise ValueError("Alignment retrieval checkpoint-selection audit failed")
    training_graph_cache = (None if selection['model_config'].get('type', 'gine') == 'fingerprint'
                            else manifest.get('validation_graph_cache'))
    if selection.get("validation_graph_cache") != training_graph_cache:
        raise ValueError("Training used a different validation graph cache")
    return summary


def _audit_validation_index_output(args):
    receipt_path = args.output_root / "validation" / "mass_val_topk256.json"
    index_path = args.output_root / "validation" / "mass_val_topk256.pt"
    receipt = json.loads(receipt_path.read_text())
    if (receipt["sha256"] != sha256_file(index_path)
            or receipt["queries"] != config.fulltrain.expected_counts.val
            - len(config.fulltrain.exclude_val_query_indices)):
        raise ValueError("Validation index preparation audit failed")
    return receipt


def _audit_alignment_completion(args, manifest):
    audit = audit_alignment(args, manifest["runtime_config"]["train"]["align"],
                            manifest["runtime_config"]["augmentation"])
    selection_summary = (_audit_alignment_selection(args, manifest, audit)
                         if getattr(args, "optimize_alignment", False) else None)
    return audit, selection_summary


def _json_digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _json_normalized(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _cpu_leaf_memory_profile(args=None):
    """Choose the exact protection profile from parsed model/cache selectors."""

    graphormer_requested = getattr(args, "molecule_input", "gine") == "graphormer"
    cache_requested = getattr(args, "candidate_graph_cache", None) is not None
    if graphormer_requested or cache_requested:
        return {
            "name": "A33_graphormer_candidate_worker0",
            "rlimit_as_bytes": _CPU_LEAF_A33_MAIN_AS_BYTES,
            "rlimit_data_bytes": _CPU_LEAF_A33_MAIN_DATA_BYTES,
        }
    return {
        "name": "A34_gine_candidate_supervision",
        "rlimit_as_bytes": _CPU_LEAF_MAIN_AS_BYTES,
        "rlimit_data_bytes": _CPU_LEAF_MAIN_DATA_BYTES,
    }


def _cpu_leaf_guard_report(args=None):
    from SpecEmbedding.utils.pairwise_resource_probe import _require_protected_launch
    from SpecEmbedding.utils.task_memory_budget import MAIN_STARTTIME_ENV

    profile = _cpu_leaf_memory_profile(args)
    report = _require_protected_launch()
    starttime = os.environ.get(MAIN_STARTTIME_ENV, "")
    identity = process_identity(os.getpid())
    if (report.get("limits_verified") is not True
            or report.get("rlimit_as_bytes", {}).get("registered") != profile["rlimit_as_bytes"]
            or report.get("rlimit_data_bytes", {}).get("registered") != profile["rlimit_data_bytes"]
            or not starttime.isdigit() or int(starttime) <= 0
            or identity.get("starttime") != starttime or identity.get("state") in (None, "Z")):
        as_bytes = profile["rlimit_as_bytes"]
        if as_bytes >= 1024**4 and as_bytes % 1024**4 == 0:
            as_limit = f"{as_bytes // 1024**4} TiB"
        else:
            as_limit = f"{as_bytes // 1024**3} GiB"
        raise RuntimeError(
            "CPU leaf phase requires the registered %s AS / %s GiB DATA main-process budget"
            % (as_limit, profile["rlimit_data_bytes"] // 1024**3)
        )
    return {**report, "verified_cpu_leaf_profile": profile["name"]}


def _validate_cpu_leaf_cli_scope(args):
    molecule_input = getattr(args, "molecule_input", "gine")
    graphormer_scope = molecule_input == "graphormer"
    if (not getattr(args, "optimize_alignment", False)
            or getattr(args, "prepared_data", None) is None
            or getattr(args, "prepared_validation_index", None) is None
            or getattr(args, "alignment_training_candidates", None) is None
            or molecule_input not in ("gine", "graphormer")):
        raise ValueError(
            "CPU leaf phases require prepared data, prepared validation, and fresh GINE/A33 candidate optimization"
        )
    if (getattr(args, "gpus", None) is not None or getattr(args, "gpu", None) not in (0, 1)
            or getattr(args, "device", None) != f"cuda:{getattr(args, 'gpu', None)}"
            or getattr(args, "gpu_claim_root", None) is not None):
        raise ValueError("CPU leaf phases require one explicit physical GPU binding and do not acquire GPU claims")
    if (getattr(args, "alignment_continuation", None) is not None
            or any(value is not None for value in _continuation_cli_values(args))
            or getattr(args, "candidate_distillation_manifest", None) is not None
            or getattr(args, "candidate_partition_correction", False)
            or getattr(args, "score_pool_training", False)
            or getattr(args, "score_pool_training_input", None) is not None
            or getattr(args, "score_pool_graph_cache", None) is not None
            or getattr(args, "alignment_batching", None) is not None
            or getattr(args, "alignment_mol_augmentation", None) is not None):
        raise ValueError("CPU leaf phases reject continuation, distillation, score-pool, partition, and training overrides")
    unsupported_inputs = (
        "fingerprint_training_index", "training_fingerprint_cache", "validation_fingerprint_cache",
        "baseline_fingerprint_cache", "spectrum_metadata_cache", "spectrum_condition_cache",
        "spectrum_target_cache", "spectrum_pretraining_input", "prepared_spectrum_pretraining",
        "baseline_spectrum_metadata_cache", "baseline_spectrum_condition_cache",
    )
    if any(getattr(args, name, None) is not None for name in unsupported_inputs):
        raise ValueError("CPU leaf phases reject fingerprint, conditioned-spectrum, and pretraining inputs")
    runtime_config = config.to_dict()
    runtime_config.setdefault("model", {})["type"] = molecule_input
    align_settings = runtime_config.setdefault("train", {}).setdefault("align", {})
    candidate_settings = align_settings.get("candidate_supervision", {})
    if isinstance(candidate_settings, dict):
        candidate_settings = dict(candidate_settings)
        candidate_settings["enabled"] = True
    score_pool_settings = align_settings.get("score_pool_training", DEFAULT_SCORE_POOL_SETTINGS)
    _validate_graphormer_scope(
        runtime_config,
        molecule_input=molecule_input,
        candidate_settings=candidate_settings,
        score_pool_settings=score_pool_settings,
    )
    cache_path = getattr(args, "candidate_graph_cache", None)
    if graphormer_scope:
        if (cache_path is None or not getattr(args, "checkpoint_model_config", False)
                or getattr(args, "baseline_checkpoint", None) is None
                or getattr(args, "validation_graph_cache", None) is None
                or getattr(config.train.align, "num_workers", None) != 0):
            raise ValueError(
                "A33 CPU leaf requires candidate graph cache, worker0, checkpoint-model-config, and a bound baseline"
            )
    elif cache_path is not None:
        raise ValueError("--candidate-graph-cache is restricted to the A33 Graphormer worker0 profile")


def _validate_cpu_leaf_manifest_scope(manifest):
    runtime = manifest.get("runtime_config", {})
    model = runtime.get("model", {})
    align = runtime.get("train", {}).get("align", {})
    candidate = align.get("candidate_supervision", {})
    score_pool = align.get("score_pool_training", {})
    stages = manifest.get("stages", [])
    stage_names = [stage.get("name") for stage in stages if isinstance(stage, dict)]
    model_type = model.get("type", "gine")
    if (model_type not in ("gine", "graphormer") or candidate.get("enabled") is not True
            or score_pool.get("enabled", False)
            or not isinstance(manifest.get("candidate_training_input"), dict)
            or align.get("metric_for_best") != "validation_top1_then_mrr"
            or stage_names != ["import_v15", "import_validation", "baseline_validation", "alignment42"]
            or "spectrum_pretraining" in manifest):
        raise ValueError(
            "Preflight manifest is outside the prepared GINE candidate-supervision/A34 scope or strict A33 scope"
        )
    _validate_graphormer_scope(
        runtime,
        molecule_input=model_type,
        candidate_settings=candidate,
        score_pool_settings=score_pool,
    )
    graph_binding = manifest.get("candidate_graph_cache")
    alignment_stage = next((stage for stage in stages if stage.get("name") == "alignment42"), {})
    alignment_command = alignment_stage.get("command", [])
    if not isinstance(alignment_command, list):
        alignment_command = []
    cache_flag_positions = [index for index, value in enumerate(alignment_command)
                            if value == "--candidate-graph-cache"]
    other_cache_flags = [stage for stage in stages if stage.get("name") != "alignment42"
                         and isinstance(stage.get("command"), list)
                         and any(value == "--candidate-graph-cache" for value in stage["command"])]
    if model_type == "graphormer":
        provenance = graph_binding.get("provenance", {}) if isinstance(graph_binding, dict) else {}
        if not isinstance(provenance, dict):
            provenance = {}
        raw_inputs = manifest.get("inputs")
        inputs = raw_inputs if isinstance(raw_inputs, dict) else {}
        candidate_input = manifest.get("candidate_training_input", {})
        candidate_provenance = candidate_input.get("provenance", {}) if isinstance(candidate_input, dict) else {}
        if not isinstance(candidate_provenance, dict):
            candidate_provenance = {}
        baseline_stage = next((stage for stage in stages if stage.get("name") == "baseline_validation"), {})
        baseline_command = baseline_stage.get("command", [])
        if not isinstance(baseline_command, list):
            baseline_command = []
        baseline_checkpoint = inputs.get("baseline_checkpoint", {})
        baseline_selection = inputs.get("baseline_selection", {})
        checkpoint_position = baseline_command.index("--checkpoint") if "--checkpoint" in baseline_command else -1
        forbidden_init_args = {
            "--initweights", "--alignment-continuation", "--alignment-parent-checkpoint",
            "--alignment-parent-selection", "--spectrum-initialization",
        }
        if (align.get("num_workers") != 0 or not isinstance(graph_binding, dict)
                or graph_binding.get("enabled") is not True
                or not graph_binding.get("directory")
                or graph_binding.get("startup_validation")
                != "existing load_graph_cache full payload and pointer SHA validation"
                or raw_inputs is not inputs
                or inputs.get("candidate_graph_cache_manifest") != graph_binding.get("manifest")
                or inputs.get("candidate_graph_cache_audit") != graph_binding.get("audit")
                or provenance.get("index_sha256") != candidate_provenance.get("sha256")
                or provenance.get("dataset_manifest_sha256") != candidate_provenance.get("dataset_manifest_sha256")
                or set(graph_binding.get("files", {})) != set(graph_binding.get("payload_stats", {}))
                or len(cache_flag_positions) != 1
                or cache_flag_positions[0] + 1 >= len(alignment_command)
                or alignment_command[cache_flag_positions[0] + 1] != graph_binding.get("directory")
                or other_cache_flags
                or not isinstance(baseline_checkpoint, dict)
                or not baseline_checkpoint.get("path") or not baseline_checkpoint.get("sha256")
                or not isinstance(baseline_selection, dict)
                or not baseline_selection.get("path") or not baseline_selection.get("sha256")
                or "--checkpoint-model-config" not in baseline_command
                or checkpoint_position < 0 or checkpoint_position + 1 >= len(baseline_command)
                or baseline_command[checkpoint_position + 1] != baseline_checkpoint["path"]
                or any(value in forbidden_init_args for value in alignment_command)):
            raise ValueError("A33 manifest is missing its worker0 candidate graph-cache and input bindings")
        cache_root = Path(graph_binding["directory"])
        for name, entry in graph_binding.get("files", {}).items():
            receipt = inputs.get(f"candidate_graph_cache_payload_{name}")
            if (not isinstance(entry, dict) or not isinstance(receipt, dict)
                    or receipt.get("path") != str(cache_root / str(entry.get("filename", "")))
                    or receipt.get("bytes") != entry.get("bytes")
                    or receipt.get("sha256") != entry.get("sha256")):
                raise ValueError("A33 manifest candidate graph-cache payload fingerprint is incomplete")
    elif graph_binding is not None or cache_flag_positions or other_cache_flags:
        raise ValueError("A34 manifest cannot bind an A33 candidate graph cache")


def _cpu_leaf_source_binding(manifest=None):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True).strip()
    if status:
        raise ValueError("CPU leaf phases require a clean fixed source worktree")
    if manifest is not None and commit != manifest.get("git_commit"):
        raise ValueError("Current source commit differs from the bound preflight manifest")
    files = {}
    for relative in _CPU_LEAF_SOURCE_FILES:
        path = ROOT / relative
        files[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    config_path = Path(os.environ.get("SPECEMBEDDING_CONFIG", DEFAULT_CONFIG_PATH)).resolve(strict=True)
    config_sha256 = sha256_file(config_path)
    if manifest is not None and (manifest.get("source_config") != str(config_path)
                                 or manifest.get("source_config_sha256") != config_sha256):
        raise ValueError("Active source configuration differs from the bound preflight manifest")
    return {"git_commit": commit, "worktree_clean": True, "files": files,
            "source_config": {"path": str(config_path), "bytes": config_path.stat().st_size,
                              "sha256": config_sha256}}


def _cpu_leaf_manifest_binding(path, manifest, digest):
    return {
        "path": str(path.resolve()),
        "sha256": digest,
        "git_commit": manifest["git_commit"],
        "source_config_sha256": manifest["source_config_sha256"],
        "runtime_config_sha256": _json_digest(manifest["runtime_config"]),
        "inputs_sha256": _json_digest(manifest["inputs"]),
        "stages_sha256": _json_digest(manifest["stages"]),
    }


def _write_json_exclusive(path, value, *, sort_keys=True):
    path = Path(path)
    if path.parent.is_symlink() or (path.parent.exists() and not path.parent.is_dir()):
        raise ValueError("Exclusive JSON output parent must be a regular directory: %s" % path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".%s.%s.tmp" % (path.name, os.getpid()))
    encoded = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n").encode("utf-8")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _cpu_leaf_generated_payloads(manifest):
    """Return the exact bytes written by execute() for its pinned runtime inputs."""
    if not isinstance(manifest.get("runtime_config"), dict):
        raise ValueError("Preflight runtime configuration must be a JSON object")
    candidate = manifest.get("candidate_training_input")
    if not isinstance(candidate, dict):
        raise ValueError("A34 preflight is missing its candidate training input")
    return {
        "runtime_params.yaml": yaml.safe_dump(manifest["runtime_config"], sort_keys=False).encode("utf-8"),
        "candidate_training_input.json": (
            json.dumps(candidate, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
    }


def _write_bytes_exclusive(path, payload):
    path = Path(path)
    if path.parent.is_symlink() or (path.parent.exists() and not path.parent.is_dir()):
        raise ValueError("Exclusive artifact output parent must be a regular directory: %s" % path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _write_cpu_leaf_generated_artifacts(args, manifest):
    result = {}
    for name, payload in _cpu_leaf_generated_payloads(manifest).items():
        path = args.output_root / name
        _write_bytes_exclusive(path, payload)
        result[name] = {"path": str(path), "bytes": len(payload), "sha256": sha256_file(path)}
    return result


def _verify_cpu_leaf_generated_artifacts(args, manifest):
    result = {}
    for name, expected in _cpu_leaf_generated_payloads(manifest).items():
        path = args.output_root / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError("Pinned CPU leaf artifact is missing or is not a regular file: %s" % path)
        observed = path.read_bytes()
        if observed != expected:
            raise ValueError("Pinned CPU leaf artifact bytes differ from preflight: %s" % name)
        result[name] = {"path": str(path), "bytes": len(observed), "sha256": sha256_file(path)}
    return result


def _read_complete_cpu_leaf_receipt(args, phase, manifest_digest):
    path = args.output_root / "cpu_leaf_receipts" / (phase + ".json")
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Required completed CPU leaf receipt is missing: %s" % phase)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if (receipt.get("state") != "complete" or receipt.get("phase") != phase
            or receipt.get("preflight", {}).get("sha256") != manifest_digest):
        raise ValueError("Required CPU leaf phase receipt is incomplete or bound to another preflight: %s" % phase)
    return receipt


def _verify_cpu_leaf_imported_outputs(args, manifest, manifest_digest, generated_artifacts):
    data_receipt = _read_complete_cpu_leaf_receipt(args, "import_v15", manifest_digest)
    data_path = args.output_root / "data" / "MassSpecGym"
    data_manifest = data_path / "dataset_manifest.json"
    prepared_input = manifest.get("prepared_input") or {}
    if data_manifest.is_symlink() or not data_manifest.is_file():
        raise FileNotFoundError("Imported v1.5 dataset manifest is missing or is not a regular file")
    if sha256_file(data_manifest) != prepared_input.get("manifest_sha256"):
        raise ValueError("Imported v1.5 dataset manifest differs from the pinned prepared input")
    data_report = verify_dataset(
        data_path, config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices)
    if data_receipt.get("result", {}).get("target_audit") != data_report["target_audit"]:
        raise ValueError("Imported v1.5 dataset differs from its completed CPU import receipt")

    validation_receipt = _read_complete_cpu_leaf_receipt(args, "import_validation", manifest_digest)
    validation_path = args.output_root / "validation" / "mass_val_topk256.pt"
    validation_binding = prepared_validation_input(
        validation_path, data_path, config.fulltrain.expected_counts.to_dict(),
        config.fulltrain.exclude_val_query_indices, config.data.tokenizer.to_dict())
    prepared_validation = manifest.get("prepared_validation") or {}
    for key in ("sha256", "receipt_sha256"):
        if validation_binding.get(key) != prepared_validation.get(key):
            raise ValueError("Imported validation index differs from the pinned prepared index: %s" % key)
    validation_audit = _audit_validation_index_output(args)
    if (validation_audit.get("sha256") != validation_binding.get("sha256")
            or validation_receipt.get("result", {}).get("audit") != validation_audit):
        raise ValueError("Imported validation index differs from its completed CPU import receipt")
    return {
        "runtime_artifacts": generated_artifacts,
        "prepared_input": {"manifest_sha256": sha256_file(data_manifest),
                           "target_audit": data_report["target_audit"]},
        "prepared_validation": validation_binding,
    }


def _cpu_leaf_output_checks(args, phase, receipt_path):
    if receipt_path.exists() or receipt_path.is_symlink():
        raise FileExistsError("Refusing existing CPU leaf phase receipt: %s" % receipt_path)
    imported_data = args.output_root / "data" / "MassSpecGym"
    if phase == "import_v15" and (imported_data.exists() or imported_data.is_symlink()):
        raise FileExistsError("Refusing to overwrite imported v1.5 dataset")
    if phase == "import_validation":
        destination = args.output_root / "validation" / "mass_val_topk256.pt"
        if destination.exists() or destination.with_suffix(".json").exists():
            raise FileExistsError("Refusing to overwrite imported validation index")
    if phase == "preflight":
        for name in ("runtime_params.yaml", "candidate_training_input.json"):
            path = args.output_root / name
            if path.exists() or path.is_symlink():
                raise FileExistsError("Refusing to overwrite CPU leaf preflight artifact: %s" % name)


def _run_cpu_leaf_action(args, manifest, phase):
    if phase == "preflight":
        return {"preflight_written": True,
                "generated_artifacts": _write_cpu_leaf_generated_artifacts(args, manifest)}
    if phase == "import_v15":
        import_prepared_dataset(
            args.prepared_data, args.output_root / "data" / "MassSpecGym", manifest["prepared_input"],
            config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices)
        data_report = verify_dataset(args.output_root / "data" / "MassSpecGym",
                                     config.fulltrain.expected_counts.to_dict(),
                                     config.fulltrain.exclude_val_query_indices)
        return {"target_audit": data_report["target_audit"]}
    if phase == "import_validation":
        imported = import_validation_index(
            args.prepared_validation_index, args.output_root / "validation" / "mass_val_topk256.pt",
            manifest["prepared_validation"], args.output_root / "data" / "MassSpecGym",
            config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices,
            config.data.tokenizer.to_dict())
        return {"imported_validation": imported, "audit": _audit_validation_index_output(args)}
    if phase == "audit_baseline":
        return _audit_baseline_completion(args, manifest)
    if phase in ("check_before_baseline", "check_before_alignment"):
        raise RuntimeError("Pre-dispatch checks require the bound manifest digest")
    if phase == "audit_alignment":
        audit, selection_summary = _audit_alignment_completion(args, manifest)
        return {"audit": audit, "retrieval_selection": selection_summary}
    raise ValueError("Unknown CPU leaf phase: %s" % phase)


def _run_cpu_leaf_phase(args):
    phase = getattr(args, "cpu_leaf_phase", None)
    if phase not in _CPU_LEAF_PHASES:
        raise ValueError("A valid --cpu-leaf-phase is required")
    if getattr(args, "dry_run", False):
        raise ValueError("CPU leaf phases cannot be combined with --dry-run")
    if getattr(args, "write_preflight", False) and phase != "preflight":
        raise ValueError("--write-preflight can only accompany --cpu-leaf-phase preflight")

    # This is deliberately the first phase operation: no preflight, import, or audit runs
    # unless the direct payload has the accepted finite main-process limits and identity.
    guard_before = _cpu_leaf_guard_report(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_root / ".runner.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            receipt_dir = args.output_root / "cpu_leaf_receipts"
            receipt_path = receipt_dir / (phase + ".json")
            if receipt_dir.is_symlink() or (receipt_dir.exists() and not receipt_dir.is_dir()):
                raise ValueError("CPU leaf receipt path must be a regular directory")
            manifest_path = args.output_root / "inputs_and_commands.json"
            expected_digest = getattr(args, "cpu_leaf_manifest_sha256", None)
            _cpu_leaf_output_checks(args, phase, receipt_path)
            _validate_cpu_leaf_cli_scope(args)
            if expected_digest is not None and (len(expected_digest) != 64
                    or any(char not in "0123456789abcdef" for char in expected_digest)):
                raise ValueError("--cpu-leaf-manifest-sha256 must be a lowercase SHA-256 digest")

            source_before = _cpu_leaf_source_binding()
            if phase == "preflight" and not manifest_path.exists():
                if expected_digest is not None:
                    raise FileNotFoundError("Cannot bind a missing preflight manifest to the supplied SHA-256")
                manifest = preflight(args)
                _validate_cpu_leaf_manifest_scope(manifest)
                if source_before["git_commit"] != manifest.get("git_commit"):
                    raise ValueError("Preflight source commit differs from the protected leaf source")
                _write_json_exclusive(manifest_path, manifest, sort_keys=False)
            else:
                if manifest_path.is_symlink() or not manifest_path.is_file():
                    raise FileNotFoundError("Bound preflight manifest is missing or is not a regular file")
                if expected_digest is None:
                    raise ValueError("Existing preflight manifest requires explicit --cpu-leaf-manifest-sha256")
                observed_digest = sha256_file(manifest_path)
                if observed_digest != expected_digest:
                    raise ValueError("Preflight manifest SHA-256 differs from the explicit phase binding")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    raise ValueError("Bound preflight manifest must be a JSON object")
                _validate_cpu_leaf_manifest_scope(manifest)
                if _json_normalized(preflight(args)) != manifest:
                    raise ValueError("Current preflight inputs/source/config differ from the bound manifest")

            manifest_digest = sha256_file(manifest_path)
            if expected_digest is not None and manifest_digest != expected_digest:
                raise ValueError("Preflight manifest changed before the CPU leaf phase")
            manifest_binding = _cpu_leaf_manifest_binding(manifest_path, manifest, manifest_digest)
            generated_before = None
            if phase != "preflight":
                generated_before = _verify_cpu_leaf_generated_artifacts(args, manifest)
                preflight_receipt = _read_complete_cpu_leaf_receipt(args, "preflight", manifest_digest)
                if preflight_receipt.get("generated_artifacts") != generated_before:
                    raise ValueError("Generated runtime/candidate artifacts differ from the completed preflight receipt")
            started_at = now()
            if phase in ("check_before_baseline", "check_before_alignment"):
                result = _verify_cpu_leaf_imported_outputs(
                    args, manifest, manifest_digest, generated_before)
                if phase == "check_before_alignment":
                    baseline_receipt = _read_complete_cpu_leaf_receipt(args, "audit_baseline", manifest_digest)
                    baseline_audit = _audit_baseline_completion(args, manifest)
                    if baseline_receipt.get("result") != baseline_audit:
                        raise ValueError("Baseline validation outputs differ from their completed CPU audit receipt")
                    result["baseline_validation"] = baseline_audit
            else:
                result = _run_cpu_leaf_action(args, manifest, phase)
            generated_after = _verify_cpu_leaf_generated_artifacts(args, manifest)
            if generated_before is not None and generated_after != generated_before:
                raise ValueError("Pinned runtime/candidate artifacts changed during the CPU leaf phase")
            if _json_normalized(preflight(args)) != manifest:
                raise ValueError("Preflight inputs/source/config changed during the CPU leaf phase")
            if sha256_file(manifest_path) != manifest_digest:
                raise ValueError("Preflight manifest bytes changed during the CPU leaf phase")
            source_after = _cpu_leaf_source_binding(manifest)
            if source_after != source_before:
                raise ValueError("Source/config fingerprints changed during the CPU leaf phase")
            guard_after = _cpu_leaf_guard_report(args)
            receipt = {
                "schema_version": 1,
                "state": "complete",
                "phase": phase,
                "started_at": started_at,
                "completed_at": now(),
                "main_identity": {"pid": os.getpid(), "starttime": os.environ.get("SPECEMBED_MEMORY_BUDGET_MAIN_STARTTIME"),
                                  "sid": os.getsid(0), "session_id": os.getsid(0)},
                "memory_guard_before": guard_before,
                "memory_guard_after": guard_after,
                "preflight": manifest_binding,
                "generated_artifacts": generated_after,
                "source_binding": source_after,
                "result": result,
            }
            _write_json_exclusive(receipt_path, receipt)
            return receipt
        except BaseException as error:
            failure = {
                "schema_version": 1,
                "state": "failed",
                "phase": phase,
                "failed_at": now(),
                "main_identity": {"pid": os.getpid(), "starttime": os.environ.get("SPECEMBED_MEMORY_BUDGET_MAIN_STARTTIME"),
                                  "sid": os.getsid(0), "session_id": os.getsid(0)},
                "memory_guard_before": guard_before,
                "preflight_binding": {"path": str(args.output_root / "inputs_and_commands.json"),
                                      "requested_sha256": getattr(args, "cpu_leaf_manifest_sha256", None)},
                "error": {"type": type(error).__name__, "message": str(error)},
            }
            try:
                _write_json_exclusive(receipt_path, failure)
            except (FileExistsError, OSError):
                pass
            raise
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def execute(args, manifest):
    gpu_claim_root = getattr(args, "gpu_claim_root", None)
    if gpu_claim_root is not None:
        if not getattr(args, "optimize_alignment", False):
            raise ValueError("--gpu-claim-root requires --optimize-alignment; nested rerank children are unsupported")
        requested_gpus = list(getattr(args, "gpus", None) or [getattr(args, "gpu", None)])
        if any(index not in (0, 1) for index in requested_gpus):
            raise ValueError("--gpu-claim-root supports physical GPU 0 and GPU 1 only")
        gpu_claim_root = Path(gpu_claim_root).expanduser()
        if not gpu_claim_root.is_absolute():
            raise ValueError("--gpu-claim-root must be an absolute path")
        gpu_claim_root = gpu_claim_root.resolve()
        if manifest.get("gpu_claim_root") != str(gpu_claim_root):
            raise ValueError("GPU claim root differs from the pinned preflight")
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
    if gpu_claim_root is not None:
        status["gpu_claim_root"] = str(gpu_claim_root)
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

    active_claim = None
    active_progress = None
    active_owner = None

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

    def check_claim_preflight():
        """Recheck immutable inputs and the complete physical UUID mapping."""

        check_preflight()
        if gpu_inventory() != inventory:
            raise ValueError("GPU UUID mapping changed before claimed dispatch")

    try:
        for stage in manifest["stages"]:
            progress = {**stage, "state": "waiting_gpu" if stage["gpu"] else "running", "queued_at": now()}
            status["stages"].append(progress)
            active_progress = progress
            active_claim = None
            active_owner = None
            write_json(args.output_root / "status.json", status)
            child_environment = environment.copy()
            if stage['name'] == 'audit_spectrum_pretraining':
                child_environment.update(CUDA_VISIBLE_DEVICES='', SPECEMBEDDING_REQUIRE_CUDA='0')
                child_environment.pop('SPECEMBEDDING_EXPECTED_CUDA_DEVICE', None)
            if stage["gpu"]:
                gpu_policy = (ConfigObject({**config.fulltrain.to_dict(), **stage['gpu_policy']})
                              if 'gpu_policy' in stage else config.fulltrain)
                if gpu_claim_root is not None:
                    requested_gpus = list(pool) if pool is not None else [args.gpu]
                    pinned_claims = (manifest.get("gpu_pool") if pool is not None
                                     else {str(args.gpu): inventory[args.gpu]})
                    if not isinstance(pinned_claims, dict):
                        raise ValueError("Claimed GPU stages require a pinned GPU pool")
                    owner = _claim_owner(args, manifest, status, stage)
                    active_owner = owner
                    _claim_event(progress, "waiting_for_claim", claim_root=str(gpu_claim_root),
                                 gpu_pool=requested_gpus, controller_pid=owner["controller_pid"],
                                 controller_starttime=owner["controller_starttime"])
                    write_json(args.output_root / "status.json", status)
                    active_claim, selected = wait_for_stage_gpu_claim(
                        requested_gpus, gpu_policy, pinned_claims, gpu_claim_root, owner,
                        wait_for_any_gpu_fn=wait_for_any_gpu, snapshot_fn=gpu_snapshot,
                        before_dispatch=check_claim_preflight,
                    )
                    progress["gpu_selection"] = {**selected, "device": args.device}
                    progress["gpu_claim"]["gpu_index"] = selected["index"]
                    progress["gpu_claim"]["gpu_uuid"] = selected["uuid"]
                    _claim_event(progress, "claimed", gpu_index=selected["index"],
                                 gpu_uuid=selected["uuid"], claim_root=str(gpu_claim_root))
                    if pool is not None:
                        child_environment = pool_environment(selected, environment)
                else:
                    if pool is None:
                        wait_for_gpu(args.gpu, gpu_policy)
                    else:
                        selected = wait_for_any_gpu(pool, gpu_policy, manifest["gpu_pool"], before_select=check_preflight)
                        child_environment = pool_environment(selected, environment)
                        progress["gpu_selection"] = {**selected, "device": args.device}
                    if pool is None and gpu_inventory() != inventory:
                        raise ValueError("GPU UUID mapping changed")
            if not stage["gpu"] or (gpu_claim_root is None and pool is None):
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
                if stage["gpu"] and gpu_claim_root is not None:
                    try:
                        _run_claimed_gpu_child(
                            stage, active_claim, child_environment,
                            logs / f"{stage['name']}.log", owner, progress,
                            args.output_root / "status.json", status,
                        )
                    finally:
                        # The helper either released or detached the claim on
                        # every child path.  Do not let a later stage reuse it.
                        active_claim = None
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
                progress["audit"], selection_summary = _audit_alignment_completion(args, manifest)
                if selection_summary is not None:
                    progress["retrieval_selection"] = selection_summary
            elif stage["name"] in ("prepare_validation", "import_validation"):
                progress["audit"] = _audit_validation_index_output(args)
            elif stage["name"] == "baseline_validation":
                progress["audit"] = _audit_baseline_completion(args, manifest)
            else:
                rerank = json.loads((args.output_root / "rerank_topk256" / "status.json").read_text())
                validate_baseline_completion(rerank)
            progress.update(state="complete", completed_at=now())
            write_json(args.output_root / "status.json", status)
        status.update(state="complete", completed_at=now(), result_identity_audit="pending", paper_update="pending",
                      scope="alignment_validation_only" if getattr(args, "optimize_alignment", False) else "rerank_baseline",
                      sota_goal="not_achieved")
    except BaseException as error:
        if active_claim is not None and not active_claim.closed:
            try:
                active_claim.release({**(active_owner or {}), "state": "released_before_child"})
                if active_progress is not None:
                    _claim_event(active_progress, "released_before_child", claim_released=True)
                    write_json(args.output_root / "status.json", status)
            except BaseException:
                logging.exception("Unable to release an unstarted GPU stage claim")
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
    parser.add_argument("--gpu-claim-root", type=Path,
                        help="Opt in to shared leases for direct GPU stages on physical GPU 0/1; requires --optimize-alignment (nested rerank children unsupported)")
    parser.add_argument("--prepared-data", type=Path, help="Import a complete, fingerprint-verified CPU dataset into a new run")
    parser.add_argument("--prepared-validation-index", type=Path,
                        help="Reuse verified CPU validation index bytes; all model embeddings are still freshly encoded")
    parser.add_argument("--validation-graph-cache", type=Path, help="Reuse fully audited fixed validation molecule graphs")
    parser.add_argument("--candidate-graph-cache", type=Path,
                        help="Reuse a fully audited read-only training graph cache bound to A33 natural candidates")
    parser.add_argument("--optimize-alignment", action="store_true", help="Full validation baseline then one alignment seed42 selected by retrieval; no test/rerank matrix")
    parser.add_argument("--alignment-continuation", choices=("a31", "a32"),
                        help="Explicit parent-continuation opt-in; required when the runtime enables A31/A32")
    parser.add_argument("--alignment-parent-checkpoint", type=Path,
                        help="Audited A12 alignment parent checkpoint for an explicit A31/A32 continuation")
    parser.add_argument("--alignment-parent-checkpoint-sha256", type=str,
                        help="SHA-256 of --alignment-parent-checkpoint")
    parser.add_argument("--alignment-parent-selection", type=Path,
                        help="Audited A12 alignment selection receipt for an explicit A31/A32 continuation")
    parser.add_argument("--alignment-parent-selection-sha256", type=str,
                        help="SHA-256 of --alignment-parent-selection")
    parser.add_argument("--candidate-distillation-manifest", type=Path,
                        help="Verified A12/A22 teacher-score manifest for A32 candidate KD")
    parser.add_argument("--candidate-distillation-manifest-sha256", type=str,
                        help="Expected SHA-256 of --candidate-distillation-manifest")
    parser.add_argument("--baseline-checkpoint", type=Path, help="Frozen v1.5 seed42 baseline for the alignment optimization branch")
    parser.add_argument("--checkpoint-model-config", action="store_true",
                        help="Build the baseline from its own verified model configuration, sharing the full data protocol")
    parser.add_argument('--molecule-input', choices=('gine', 'fingerprint', 'gine_fingerprint', 'graphormer'),
                        default=None,
                        help='Molecular tower; omitted means the explicit model.type in the pinned config')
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
    parser.add_argument("--cpu-leaf-phase", choices=_CPU_LEAF_PHASES,
                        help="Run one protected CPU preflight/import/audit phase; never dispatches a GPU stage")
    parser.add_argument("--cpu-leaf-manifest-sha256",
                        help="Explicit SHA-256 binding for an existing inputs_and_commands.json")
    args = parser.parse_args(argv)
    if args.gpu_claim_root is not None:
        if not args.optimize_alignment:
            parser.error("--gpu-claim-root requires --optimize-alignment; nested rerank children are unsupported")
        requested_gpus = list(args.gpus or [args.gpu])
        if any(index not in (0, 1) for index in requested_gpus):
            parser.error("--gpu-claim-root supports physical GPU 0 and GPU 1 only")
    if args.molecule_input is None:
        args.molecule_input = getattr(config.model, 'type', 'gine')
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
                'score_pool_graph_cache', 'candidate_graph_cache', 'alignment_parent_checkpoint', 'alignment_parent_selection',
                'candidate_distillation_manifest'):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).expanduser().resolve())
    try:
        validate_gpu_arguments(args, matching_single=True)
    except ValueError as error:
        parser.error(str(error))
    for name in ("source_dir", "legacy_tsv", "output_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.gpu_claim_root is not None:
        if not args.gpu_claim_root.expanduser().is_absolute():
            parser.error("--gpu-claim-root must be an absolute path")
        args.gpu_claim_root = args.gpu_claim_root.expanduser().resolve()
    if args.prepared_data is not None:
        args.prepared_data = args.prepared_data.expanduser().resolve()
    if args.prepared_validation_index is not None:
        args.prepared_validation_index = args.prepared_validation_index.expanduser().resolve()
        if not args.optimize_alignment or args.prepared_data is None:
            parser.error("--prepared-validation-index requires --optimize-alignment and --prepared-data")
    if args.baseline_checkpoint is not None:
        args.baseline_checkpoint = args.baseline_checkpoint.expanduser().resolve()
    if args.alignment_parent_checkpoint is not None:
        args.alignment_parent_checkpoint = args.alignment_parent_checkpoint.expanduser().resolve()
    if args.alignment_parent_selection is not None:
        args.alignment_parent_selection = args.alignment_parent_selection.expanduser().resolve()
    if args.candidate_distillation_manifest is not None:
        args.candidate_distillation_manifest = args.candidate_distillation_manifest.expanduser().resolve()
    if ((args.candidate_distillation_manifest is None)
            != (args.candidate_distillation_manifest_sha256 is None)):
        parser.error("--candidate-distillation-manifest and --candidate-distillation-manifest-sha256 are required together")
    if args.validation_graph_cache is not None:
        args.validation_graph_cache = args.validation_graph_cache.expanduser().resolve()
        if args.prepared_validation_index is None:
            parser.error("--validation-graph-cache requires --prepared-validation-index")
    if args.candidate_graph_cache is not None:
        args.candidate_graph_cache = args.candidate_graph_cache.expanduser().resolve()
        if (not args.candidate_graph_cache.is_dir()
                or args.candidate_graph_cache.is_relative_to(Path("/home"))):
            parser.error("--candidate-graph-cache must be an existing read-only cache directory outside /home")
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
    if args.cpu_leaf_phase is not None:
        receipt = _run_cpu_leaf_phase(args)
        print(json.dumps({"state": receipt["state"], "phase": receipt["phase"],
                          "receipt": str(args.output_root / "cpu_leaf_receipts" / (receipt["phase"] + ".json")),
                          "preflight_sha256": receipt["preflight"]["sha256"]}, sort_keys=True))
        return 0
    if args.cpu_leaf_manifest_sha256 is not None:
        parser.error("--cpu-leaf-manifest-sha256 requires --cpu-leaf-phase")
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
