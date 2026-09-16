"""Strict parent-checkpoint initialization for alignment continuation runs.

The ordinary alignment path constructs a fresh model.  A continuation run is
an explicit opt-in: it binds the complete plain-GINE model state to both the
checkpoint and the immutable selection record, then starts a new AdamW
optimizer.  This module intentionally does not know how to restore an
optimizer or a scheduler, and it never touches RNG state while disabled.
"""

from __future__ import annotations

import copy
import json
import pickle
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.weight_averaging import (
    canonical_state_dict_sha256,
    parameter_names_sha256,
    state_tensor_sha256,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SETTINGS_KEYS = {
    "enabled",
    "parent_checkpoint",
    "parent_checkpoint_sha256",
    "parent_selection",
    "parent_selection_sha256",
    "optimizer_reset",
}
_MODEL_KEYS = {"type", "spec_encoder", "mol_encoder", "align"}
_SPEC_KEYS = {
    "embedding_dim",
    "n_head",
    "n_layer",
    "dim_feedward",
    "dim_target",
    "feedward_activation",
}
_MOL_KEYS = {
    "emb_dim",
    "n_layers",
    "dropout_rate",
    "size_feature_dim",
    "norm_type",
    "norm_eps",
    "graph_policy",
}
_ALIGN_KEYS = {"final_dim", "dropout_rate", "tau"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _SHA256.fullmatch(value) is not None,
             f"{name} must be a lowercase SHA-256 digest")
    return value


def _absolute_file(value: Any, name: str) -> Path:
    _require(isinstance(value, str) and value.strip(), f"{name} must be an absolute file path")
    path = Path(value).expanduser()
    _require(path.is_absolute(), f"{name} must be an absolute file path")
    _require(path.is_file(), f"{name} does not exist: {path}")
    return path.resolve()


def _canonical_model_config(value: Any, name: str) -> dict[str, Any]:
    """Validate the exact construction schema for a plain GINE model."""

    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    result = copy.deepcopy(dict(value))
    if "type" not in result:
        result["type"] = "gine"
    _require(set(result) == _MODEL_KEYS and result["type"] == "gine",
             f"{name} must be the complete plain GINE model configuration")
    for section, allowed in (
        ("spec_encoder", _SPEC_KEYS),
        ("mol_encoder", _MOL_KEYS),
        ("align", _ALIGN_KEYS),
    ):
        item = result[section]
        _require(isinstance(item, Mapping) and set(item) == allowed,
                 f"{name}.{section} has incomplete or unsupported fields")
        result[section] = copy.deepcopy(dict(item))
    _require(result["mol_encoder"]["graph_policy"] == "rdkit_sanitized",
             f"{name} must use rdkit_sanitized graph construction")
    _require(float(result["align"]["tau"]) == 0.07,
             f"{name}.align.tau must be the fixed 0.07 alignment temperature")
    return result


def _read_selection(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read parent selection record: {path}") from error
    _require(isinstance(value, dict), "Parent selection record must be a JSON object")
    return value


def validate_alignment_initialization(
    settings: Mapping[str, Any] | None,
    *,
    model_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a continuation binding without loading model weights.

    The disabled form is still schema-checked, but deliberately does not
    inspect any configured path or model metadata.  This makes the default
    path inert and preserves its caller's RNG streams.
    """

    _require(isinstance(settings, Mapping), "Alignment parent initialization requires an explicit mapping")
    _require(set(settings) == _SETTINGS_KEYS,
             "Alignment parent initialization has incomplete or unknown fields")
    enabled = settings["enabled"]
    _require(type(enabled) is bool, "Alignment parent initialization.enabled must be boolean")
    _require(type(settings["optimizer_reset"]) is bool and settings["optimizer_reset"],
             "Alignment parent initialization requires optimizer_reset=true")
    if not enabled:
        _require(settings["parent_checkpoint"] is None
                 and settings["parent_checkpoint_sha256"] is None
                 and settings["parent_selection"] is None
                 and settings["parent_selection_sha256"] is None,
                 "Disabled parent initialization cannot contain parent artifacts")
        return {"enabled": False, "optimizer_reset": True}

    checkpoint = _absolute_file(settings["parent_checkpoint"], "parent_checkpoint")
    selection = _absolute_file(settings["parent_selection"], "parent_selection")
    checkpoint_sha = _sha256(settings["parent_checkpoint_sha256"], "parent_checkpoint_sha256")
    selection_sha = _sha256(settings["parent_selection_sha256"], "parent_selection_sha256")
    actual_checkpoint_sha = sha256_file(checkpoint)
    actual_selection_sha = sha256_file(selection)
    _require(actual_checkpoint_sha == checkpoint_sha,
             f"Parent checkpoint SHA-256 mismatch: {checkpoint}")
    _require(actual_selection_sha == selection_sha,
             f"Parent selection SHA-256 mismatch: {selection}")

    record = _read_selection(selection)
    recorded_checkpoint = record.get("checkpoint")
    _require(isinstance(recorded_checkpoint, str) and recorded_checkpoint.strip(),
             "Parent selection has no checkpoint path")
    recorded_path = Path(recorded_checkpoint).expanduser()
    if not recorded_path.is_absolute():
        recorded_path = selection.parent / recorded_path
    _require(recorded_path.resolve() == checkpoint,
             "Parent selection checkpoint path does not match the bound checkpoint")
    _require(record.get("checkpoint_sha256") == checkpoint_sha,
             "Parent selection checkpoint SHA-256 does not match the bound checkpoint")
    runtime_model = _canonical_model_config(model_config, "runtime model_config")
    selected_model = _canonical_model_config(record.get("model_config"), "parent selection model_config")
    _require(selected_model == runtime_model,
             "Parent selection model_config differs from the runtime model_config")

    return {
        "enabled": True,
        "optimizer_reset": True,
        "parent_checkpoint": str(checkpoint),
        "parent_checkpoint_sha256": checkpoint_sha,
        "parent_selection": str(selection),
        "parent_selection_sha256": selection_sha,
        "model_config": runtime_model,
        "selection_state": record,
    }


def load_alignment_parent(
    model: torch.nn.Module,
    settings: Mapping[str, Any] | None,
    *,
    model_config: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load a complete plain-GINE state and return a replayable receipt.

    Checkpoints are direct ``state_dict`` objects produced by the alignment
    trainer.  Nested optimizer/scheduler payloads are rejected so a caller
    cannot accidentally resume the parent's optimizer or scheduler.
    """

    binding = validate_alignment_initialization(settings, model_config=model_config)
    if not binding["enabled"]:
        return None
    for attribute in ("spec_encoder", "mol_encoder", "spec_proj", "mol_proj", "logit_scale"):
        _require(hasattr(model, attribute), f"Parent model is missing plain-GINE component: {attribute}")
    for attribute in ("spectrum_conditioning", "spectrum_auxiliary", "inbatch_sigmoid"):
        _require(getattr(model, attribute, None) is None,
                 f"Parent initialization cannot load a model with {attribute}")

    path = Path(binding["parent_checkpoint"])
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError, pickle.UnpicklingError) as error:
        raise ValueError(f"Cannot load plain alignment parent checkpoint: {path}") from error
    _require(isinstance(state, Mapping) and state and all(isinstance(key, str) for key in state),
             "Parent checkpoint must be a nonempty direct state_dict mapping")
    _require(all(isinstance(value, torch.Tensor) for value in state.values()),
             "Parent checkpoint must contain tensors only; optimizer/scheduler payload found")
    expected_keys = set(model.state_dict())
    _require(set(state) == expected_keys,
             "Parent checkpoint is not a complete state for the constructed plain-GINE model")
    try:
        model.load_state_dict(dict(state), strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError("Parent checkpoint state does not match the constructed plain-GINE model") from error

    names = [name for name, _ in model.named_parameters()]
    loaded_canonical_sha = canonical_state_dict_sha256(state)
    model_canonical_sha = canonical_state_dict_sha256(model.state_dict())
    _require(loaded_canonical_sha == model_canonical_sha,
             "Loaded parent state changed during strict model binding")
    record_state_sha = binding["selection_state"].get("state_dict_sha256")
    if record_state_sha is None:
        record_state_sha = binding["selection_state"].get("state_tensor_sha256")
    if record_state_sha is not None:
        _require(record_state_sha in {loaded_canonical_sha, state_tensor_sha256(state)},
                 "Parent selection state hash does not match the loaded parent state")
    _require(sha256_file(path) == binding["parent_checkpoint_sha256"],
             "Parent checkpoint changed while loading")
    _require(sha256_file(Path(binding["parent_selection"])) == binding["parent_selection_sha256"],
             "Parent selection changed while loading")
    _require(all(parameter.requires_grad for parameter in model.parameters()),
             "Parent model must remain trainable for stage2 continuation")
    receipt = {
        "state": "complete_parent_alignment_initialization",
        "model_type": "gine",
        "inherited_weights": True,
        "optimizer_reset": True,
        "scheduler_restored": False,
        "parent_checkpoint": binding["parent_checkpoint"],
        "parent_checkpoint_sha256": binding["parent_checkpoint_sha256"],
        "parent_selection": binding["parent_selection"],
        "parent_selection_sha256": binding["parent_selection_sha256"],
        "state_dict_sha256": model_canonical_sha,
        "state_tensor_sha256": state_tensor_sha256(model.state_dict()),
        "parameter_names": names,
        "parameter_names_sha256": parameter_names_sha256(names),
        "model_config": copy.deepcopy(binding["model_config"]),
        "construction": "fresh plain-GINE construction followed by strict complete-state load",
        "stage1": "skipped; parent checkpoint is alignment state, not spectrum pretraining",
    }
    return receipt


def write_alignment_initialization_receipt(receipt: Mapping[str, Any], save_dir: str | Path) -> dict[str, Any]:
    """Write the parent receipt exclusively and return its artifact binding."""

    _require(isinstance(receipt, Mapping)
             and receipt.get("state") == "complete_parent_alignment_initialization",
             "Only a complete parent initialization receipt can be written")
    path = Path(save_dir) / "initialization_receipt.json"
    if path.exists():
        raise FileExistsError(f"Initialization receipt already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(receipt), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "state_dict_sha256": receipt["state_dict_sha256"],
        "state_tensor_sha256": receipt["state_tensor_sha256"],
        "parameter_names": list(receipt["parameter_names"]),
        "parameter_names_sha256": receipt["parameter_names_sha256"],
        "parent_checkpoint_sha256": receipt["parent_checkpoint_sha256"],
        "parent_selection_sha256": receipt["parent_selection_sha256"],
        "optimizer_reset": True,
        "scheduler_restored": False,
    }


def write_optimizer_initialization_receipt(model, optimizer, scheduler, save_dir: str | Path) -> dict[str, Any]:
    """Record a fresh stage-2 optimizer before its first update.

    This belongs beside the parent loader so continuation audits can verify
    optimizer reset independently of the training entrypoint.  The function
    deliberately inspects only the newly constructed optimizer/scheduler and
    never restores or mutates their state.
    """

    parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
    if len(parameter_names) != sum(1 for _ in model.parameters()):
        raise ValueError("Model parameter names are not unique")
    covered = []
    groups = []
    for group_index, group in enumerate(optimizer.param_groups):
        names = []
        for parameter in group["params"]:
            name = parameter_names.get(id(parameter))
            if name is None:
                raise ValueError("Optimizer contains a parameter outside the alignment model")
            if name in covered:
                raise ValueError(f"Optimizer contains duplicate parameter: {name}")
            covered.append(name)
            names.append(name)
        groups.append({
            "index": group_index,
            "parameter_names": names,
            "lr": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
        })
    all_names = [name for name, _ in model.named_parameters()]
    if set(covered) != set(all_names):
        raise ValueError("Fresh stage2 optimizer does not cover every model parameter")
    if any(not parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Fresh stage2 optimizer requires every alignment parameter to be trainable")
    if optimizer.state:
        raise ValueError("Fresh stage2 optimizer unexpectedly contains restored state")
    payload = {
        "state": "complete_fresh_stage2_optimizer_initialization",
        "optimizer": optimizer.__class__.__name__,
        "optimizer_state_entries": len(optimizer.state),
        "scheduler": scheduler.__class__.__name__,
        "scheduler_tmax": int(scheduler.T_max),
        "scheduler_last_epoch": int(scheduler.last_epoch),
        "all_trainable": True,
        "parameter_names": all_names,
        "parameter_names_sha256": parameter_names_sha256(all_names),
        "parameter_groups": groups,
    }
    path = Path(save_dir) / "optimizer_initialization_receipt.json"
    if path.exists():
        raise FileExistsError(f"Optimizer initialization receipt already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return {"path": str(path.resolve()), "sha256": sha256_file(path), **payload}


__all__ = [
    "load_alignment_parent",
    "validate_alignment_initialization",
    "write_alignment_initialization_receipt",
    "write_optimizer_initialization_receipt",
]
