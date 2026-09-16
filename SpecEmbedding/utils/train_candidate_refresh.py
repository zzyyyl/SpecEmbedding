"""Strict D33 train-only candidate-refresh engineering measurement.

This module owns the CPU input audit and the CUDA-only measurement core used by
``measure_train_candidate_refresh.py``.  It deliberately does not calculate
retrieval metrics or import an executable entry point.  The CPU core exposed for
tests is synthetic-only; the production wrapper rejects CPU before model load.
"""

from __future__ import annotations

import copy
import gc
import importlib
import importlib.metadata
import json
import os
import pickle
import platform
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from SpecEmbedding.data.datasets_eval import SpecSequenceDataset, mol_collate_fn
from SpecEmbedding.data.tokenizer import Tokenizer
from SpecEmbedding.utils.formal_alignment import formal_model_type, load_formal_alignment
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.molecule_graph_cache import graph_cache_provenance, load_graph_cache
from SpecEmbedding.utils.retrieval_validation import StrictValidationMolecules
from SpecEmbedding.utils.training_candidates import load_training_candidates

EXPECTED_COUNTS = {"train": 194_119, "val": 19_429, "test": 17_556}
FORMAL_COUNTS = {"train": 194_119, "val": 19_423}
VAL_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]
TRAIN_QUERY_COUNT = 194_119
TARGET_POOL_ROWS = 25_046
MOLECULE_COUNT = 5_711_753
TARGET_POOL_ENTRIES = 6_350_650
MOLECULE_BATCH_SIZE = 1024
SPECTRUM_BATCH_SIZE = 128
NUM_WORKERS = 4
MIN_FREE_MIB = 10_000
METADATA_SHA256 = "da003b6b022310a1875ba770046436c5efb497415f1a79fb106a5ed93f429163"
DATASET_MANIFEST_SHA256 = "967bed53ade38b1a8581138c43f382eb9f907996d927a95057d7f9d68f7c5678"
CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"
TEACHER_BINDING_SCHEMA_VERSION = 1
TEACHER_BINDING_STATE = "complete_a22_teacher_binding"
TEACHER_ATTEMPT = "A22"
TEACHER_SELECTED_EPOCH = 28
TEACHER_CHECKPOINT_SHA256 = "7141e5f95ff2f184f33d582d0f44d8168c9f76045c1c4a06acf932251ef2aecf"
TEACHER_SELECTION_SHA256 = "d1a3033fd0a0aa6157acea677b045c82974d7b8315ec99a7df95d724406403c2"
TEACHER_DECISION_SHA256 = "c603651cdf6be224cd55d0168da3797515739f52c9139ab3010dfd0f5fed2eff"
TEACHER_AUDIT_SHA256 = "9b714a72dbe88462cbe2c66c4f9e1ad5b4918a1779efe8f0e23dee75822ad482"
TEACHER_GRAPH_MANIFEST_SHA256 = "96dd05b98102af05848a9ad3d511a3918d7f519a1e4c39cb922c3fa2837d3ec0"
TEACHER_GRAPH_PREPARATION_SHA256 = "fdb3d4eb89f04d7cf0fa43b457e0d6ecd61a179a3f455a4dbbbc53236edf16a3"
TEACHER_GRAPH_AUDIT_SHA256 = "55cd08f3e7208dda5e41e123e76b34d7d4445b445383719f8ae6f8fc2a9f9ff5"

_SOURCE_MODULES = (
    "SpecEmbedding.utils.train_candidate_refresh",
    "SpecEmbedding.utils.formal_alignment",
    "SpecEmbedding.models",
    "SpecEmbedding.models_align",
    "SpecEmbedding.models_precursor_delta",
    "SpecEmbedding.models_fingerprint",
    "SpecEmbedding.models_graph_fingerprint",
    "SpecEmbedding.models_adduct",
    "SpecEmbedding.data.datasets_eval",
    "SpecEmbedding.data.graph_utils",
    "SpecEmbedding.data.tokenizer",
    "SpecEmbedding.data.const",
    "SpecEmbedding.type",
    "SpecEmbedding.utils.molecule_graph_cache",
    "SpecEmbedding.utils.training_candidates",
    "SpecEmbedding.utils.retrieval_validation",
    "SpecEmbedding.utils.massspecgym_v15",
    "SpecEmbedding.utils.fulltrain",
    "SpecEmbedding.config",
)


class MeasurementFailure(RuntimeError):
    """A forward/data failure carrying the partial measurement state."""

    def __init__(self, message, *, stage, forward_started, progress, timing, artifacts):
        super().__init__(message)
        self.stage = stage
        self.forward_started = forward_started
        self.progress = copy.deepcopy(progress)
        self.timing = copy.deepcopy(timing)
        self.artifacts = copy.deepcopy(artifacts)


class _BoundSpecSequenceDataset(SpecSequenceDataset):
    """Attach the audited raw query binding to every spectrum batch item.

    ``smiles`` alone cannot detect a reorder when two measurements share a
    molecule.  The raw query and candidate-pool row therefore travel through
    the same DataLoader path as the tensors and are checked before encoding.
    """

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        sequence = self.sequences[idx]
        if "raw_query_index" not in sequence or "query_target_row" not in sequence:
            raise ValueError("D33 spectrum sequence lacks its raw query binding")
        item["raw_query_index"] = int(sequence["raw_query_index"])
        item["query_target_row"] = int(sequence["query_target_row"])
        return item


@dataclass
class PreparedTrainInputs:
    index: Any
    metadata: dict[str, Any]
    sequences: list[Any]
    molecules: Any
    graph_receipt: dict[str, Any]
    graph_root: Path
    model_protocol: dict[str, Any]
    selection: dict[str, Any]
    decision: dict[str, Any]
    input_paths: dict[str, Path]
    dependency_paths: dict[str, Path]
    input_before: dict[str, str]
    dependency_before: dict[str, str]
    dependency_versions_before: dict[str, str]
    preparation_timing: dict[str, Any] = field(default_factory=dict)


def _sha256(path: Path) -> str:
    return sha256_file(Path(path))


def _require_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _resolve(path: str | Path, parent: Path | None = None) -> Path:
    value = Path(path).expanduser()
    if not value.is_absolute() and parent is not None:
        value = parent / value
    return value.resolve()


def _source_paths(metadata_path: Path, data_path: Path) -> dict[str, Path]:
    return {
        "candidate_metadata": metadata_path,
        "candidate_receipt": metadata_path.parent / "receipt.json",
        "candidate_verification": metadata_path.parent / "verification.json",
        "dataset_manifest": data_path / "dataset_manifest.json",
        "train": data_path / "train.pkl",
        "val": data_path / "val.pkl",
        "test": data_path / "test.pkl",
        "candidates_mass": data_path / "candidates_mass.pkl",
        "candidates_formula": data_path / "candidates_formula.pkl",
        "invalid_graph_mass": data_path / "invalid_graph_mass.jsonl",
        "invalid_graph_formula": data_path / "invalid_graph_formula.jsonl",
        "identity_retry_mass": data_path / "identity_retry_mass.jsonl",
        "identity_retry_formula": data_path / "identity_retry_formula.jsonl",
    }


def _hash_paths(paths: dict[str, Path]) -> dict[str, str]:
    result = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing D33 measurement input {name}: {path}")
        result[name] = _sha256(path)
    return result


def _dependency_paths(entry_path: Path | None = None) -> dict[str, Path]:
    paths = {"entry": _resolve(entry_path or Path.cwd() / "measure_train_candidate_refresh.py")}
    for name in _SOURCE_MODULES:
        module = importlib.import_module(name)
        paths[name] = _resolve(module.__file__)
    return paths


def _dependency_versions() -> dict[str, str]:
    names = ("numpy", "pandas", "rdkit", "torch", "torch-geometric", "PyYAML", "matchms")
    result = {name: importlib.metadata.version(name) for name in names}
    result.update({"python": platform.python_version(), "python_implementation": platform.python_implementation()})
    return result


def _load_params(params_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    params_path = _resolve(params_path)
    if not params_path.is_file():
        raise ValueError(f"Pinned params.yaml does not exist: {params_path}")
    payload = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    settings = payload.get("retrieval_validation") if isinstance(payload, dict) else None
    required = {"mol_batch_size", "spec_batch_size", "num_workers", "top_k"}
    if not isinstance(settings, dict) or not required <= set(settings):
        raise ValueError("Pinned params.yaml lacks complete retrieval_validation settings")
    expected = {
        "mol_batch_size": MOLECULE_BATCH_SIZE,
        "spec_batch_size": SPECTRUM_BATCH_SIZE,
        "num_workers": NUM_WORKERS,
    }
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"D33 requires retrieval_validation.{key}={value}, got {settings.get(key)!r}")
    if settings.get("top_k") != [1, 5, 10, 20]:
        raise ValueError("Pinned retrieval_validation top_k differs from the fixed protocol")
    return copy.deepcopy(settings), {"path": str(params_path), "sha256": _sha256(params_path), "retrieval_validation": copy.deepcopy(settings)}


def _validate_decision(
    decision_path: Path,
    checkpoint_path: Path,
    selection_path: Path,
) -> dict[str, Any]:
    decision_path = _resolve(decision_path)
    checkpoint_path = _resolve(checkpoint_path)
    selection_path = _resolve(selection_path)
    if not decision_path.is_file():
        raise ValueError(f"A12/A13 decision file does not exist: {decision_path}")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if decision.get("state") != "complete_finalization" or decision.get("incumbent") != "A12":
        raise ValueError("A12/A13 decision is not the completed A12 finalization")
    row = decision.get("decisions", {}).get("a12")
    if not isinstance(row, dict) or row.get("state") != "final_decision" or row.get("promoted") is not True:
        raise ValueError("A12 is not marked promoted in the completed decision")
    if row.get("test_used") is not False or row.get("split") != "validation":
        raise ValueError("A12 decision was not validation-only")
    if _resolve(row.get("selected_checkpoint")) != checkpoint_path or row.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("A12 selected checkpoint path or SHA-256 differs")
    if row.get("selection_sha256") != SELECTION_SHA256 or not selection_path.is_file():
        raise ValueError("A12 alignment selection path or SHA-256 differs")
    if _sha256(selection_path) != SELECTION_SHA256:
        raise ValueError("A12 alignment_selection.json SHA-256 changed")
    audit_path = _resolve(row.get("audit"))
    if not audit_path.is_file() or row.get("audit_sha256") != _sha256(audit_path):
        raise ValueError("A12 completed audit receipt is missing or changed")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("state") != "complete_validation_audit" or audit.get("test_evaluated_by_this_audit") is not False:
        raise ValueError("A12 reference audit is not a complete validation-only audit")
    fixed = decision.get("fixed_files_sha256")
    if not isinstance(fixed, dict):
        raise ValueError("A12 decision lacks its fixed-file SHA map")
    for path, digest in fixed.items():
        path = _resolve(path)
        if path.exists() and _require_sha(digest, f"fixed file {path}") != _sha256(path):
            raise ValueError(f"A12 decision fixed-file SHA changed: {path}")
    return {
        "path": str(decision_path),
        "sha256": _sha256(decision_path),
        "state": decision["state"],
        "a12": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "selection": str(selection_path),
            "selection_sha256": SELECTION_SHA256,
            "audit": str(audit_path),
            "audit_sha256": row["audit_sha256"],
            "selected_epoch": row.get("selected_epoch"),
            "test_used": row.get("test_used"),
        },
    }


def _teacher_file_record(value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"teacher binding {label} must contain exactly path and sha256")
    path = _resolve(value.get("path"))
    expected = _require_sha(value.get("sha256"), f"teacher binding {label}.sha256")
    if not path.is_file():
        raise FileNotFoundError(f"teacher binding {label} does not exist: {path}")
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"teacher binding {label} SHA-256 changed: {path}")
    return path, expected


def _teacher_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read teacher binding {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"teacher binding {label} must be a JSON object: {path}")
    return value


def _teacher_path_value(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"teacher binding {label} must be a concrete path")
    return _resolve(value)


def _teacher_expected_counts(value: Any, label: str) -> None:
    if value != EXPECTED_COUNTS:
        raise ValueError(f"teacher binding {label} differs from the fixed MassSpecGym counts")


def _teacher_formal_counts(value: Any, label: str) -> None:
    if value != FORMAL_COUNTS:
        raise ValueError(f"teacher binding {label} differs from the formal train/validation counts")


def _validate_teacher_binding(
    binding_path: Path,
    binding_sha256: str,
    *,
    checkpoint_path: Path,
    selection_path: Path,
    decision_path: Path,
    metadata_path: Path,
    data_path: Path,
    graph_cache: Path,
) -> dict[str, Any]:
    """Validate the explicit A22 epoch-28 input binding without touching model code."""

    binding_path = _resolve(binding_path)
    expected_binding_sha = _require_sha(binding_sha256, "teacher binding manifest SHA-256")
    if not binding_path.is_file():
        raise FileNotFoundError(f"teacher binding manifest does not exist: {binding_path}")
    actual_binding_sha = _sha256(binding_path)
    if actual_binding_sha != expected_binding_sha:
        raise ValueError(f"teacher binding manifest SHA-256 changed: {binding_path}")
    binding = _teacher_json(binding_path, "manifest")
    if binding.get("schema_version") != TEACHER_BINDING_SCHEMA_VERSION:
        raise ValueError("teacher binding manifest schema version is unsupported")
    if binding.get("state") != TEACHER_BINDING_STATE or binding.get("attempt") != TEACHER_ATTEMPT:
        raise ValueError("teacher binding is not the completed A22 binding")
    if binding.get("selected_epoch") != TEACHER_SELECTED_EPOCH:
        raise ValueError("teacher binding selected epoch is not A22 epoch 28")
    if binding.get("split") != "validation" or binding.get("test_used") is not False:
        raise ValueError("teacher binding must be validation-only")

    selected = binding.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("teacher binding selected records are missing")
    checkpoint_record = _teacher_file_record(selected.get("checkpoint"), "selected.checkpoint")
    selection_record = _teacher_file_record(selected.get("selection"), "selected.selection")
    decision_record = _teacher_file_record(selected.get("decision"), "selected.decision")
    audit_record = _teacher_file_record(selected.get("audit"), "selected.audit")
    if checkpoint_record[0] != checkpoint_path or checkpoint_record[1] != TEACHER_CHECKPOINT_SHA256:
        raise ValueError("teacher binding checkpoint path or SHA-256 differs from A22 epoch 28")
    if selection_record[0] != selection_path or selection_record[1] != TEACHER_SELECTION_SHA256:
        raise ValueError("teacher binding selection path or SHA-256 differs from A22 epoch 28")
    if decision_record[0] != decision_path or decision_record[1] != TEACHER_DECISION_SHA256:
        raise ValueError("teacher binding decision path or SHA-256 differs from the audited A22 decision")
    if audit_record[1] != TEACHER_AUDIT_SHA256:
        raise ValueError("teacher binding audit SHA-256 differs from the audited A22 recovery audit")

    selection = _teacher_json(selection_record[0], "alignment selection")
    if (_teacher_path_value(selection.get("checkpoint"), "selection.checkpoint") != checkpoint_path
            or selection.get("checkpoint_sha256") != TEACHER_CHECKPOINT_SHA256):
        raise ValueError("teacher alignment selection is not bound to the A22 checkpoint")
    config_snapshot = selection.get("config_snapshot")
    fulltrain = config_snapshot.get("fulltrain") if isinstance(config_snapshot, dict) else None
    if not isinstance(fulltrain, dict):
        raise ValueError("teacher alignment selection lacks the fulltrain snapshot")
    _teacher_expected_counts(fulltrain.get("expected_counts"), "alignment selection counts")
    fulltrain_v15 = fulltrain.get("v15")
    if (fulltrain.get("candidate_types") != ["mass"]
            or fulltrain.get("exclude_val_query_indices") != VAL_EXCLUSIONS
            or not isinstance(fulltrain_v15, dict)
            or fulltrain_v15.get("graph_policy") != "rdkit_sanitized"):
        raise ValueError("teacher alignment selection protocol differs from the audited A22 protocol")

    decision = _teacher_json(decision_record[0], "A22 decision")
    if (decision.get("state") != "complete_decision" or decision.get("attempt") != TEACHER_ATTEMPT
            or decision.get("selected_epoch") != TEACHER_SELECTED_EPOCH
            or decision.get("selected_checkpoint_sha256") != TEACHER_CHECKPOINT_SHA256
            or decision.get("split") != "validation" or decision.get("test_used") is not False):
        raise ValueError("teacher binding A22 decision is not the validation-only epoch-28 decision")
    _teacher_formal_counts(decision.get("full_epoch_counts"), "A22 decision counts")

    audit = _teacher_json(audit_record[0], "A22 recovery audit")
    if (audit.get("state") != "complete_validation_audit"
            or audit.get("selected_epoch") != TEACHER_SELECTED_EPOCH
            or audit.get("test_evaluated_by_this_audit") is not False):
        raise ValueError("teacher binding audit is not a complete validation-only epoch-28 audit")
    _teacher_formal_counts(audit.get("full_epoch_counts"), "A22 audit counts")

    candidate = binding.get("candidate")
    if not isinstance(candidate, dict):
        raise ValueError("teacher binding candidate contract is missing")
    metadata_record = _teacher_file_record(candidate.get("metadata"), "candidate.metadata")
    dataset_record = _teacher_file_record(candidate.get("dataset_manifest"), "candidate.dataset_manifest")
    graph_manifest_record = _teacher_file_record(candidate.get("graph_manifest"), "candidate.graph_manifest")
    graph_preparation_record = _teacher_file_record(candidate.get("graph_preparation"), "candidate.graph_preparation")
    graph_audit_record = _teacher_file_record(candidate.get("graph_audit"), "candidate.graph_audit")
    if metadata_record[0] != metadata_path or metadata_record[1] != METADATA_SHA256:
        raise ValueError("teacher binding candidate metadata path or SHA-256 differs")
    if (dataset_record[0] != data_path / "dataset_manifest.json"
            or dataset_record[1] != DATASET_MANIFEST_SHA256):
        raise ValueError("teacher binding dataset manifest path or SHA-256 differs")
    if (graph_manifest_record[0] != graph_cache / "manifest.json"
            or graph_manifest_record[1] != TEACHER_GRAPH_MANIFEST_SHA256):
        raise ValueError("teacher binding graph manifest path or SHA-256 differs")
    if (graph_preparation_record[0] != graph_cache / "preparation.json"
            or graph_preparation_record[1] != TEACHER_GRAPH_PREPARATION_SHA256):
        raise ValueError("teacher binding graph preparation path or SHA-256 differs")
    if (graph_audit_record[0] != graph_cache / "audit.json"
            or graph_audit_record[1] != TEACHER_GRAPH_AUDIT_SHA256):
        raise ValueError("teacher binding graph audit path or SHA-256 differs")
    if (_teacher_path_value(candidate.get("data_path"), "candidate.data_path") != data_path
            or _teacher_path_value(candidate.get("graph_cache"), "candidate.graph_cache") != graph_cache):
        raise ValueError("teacher binding candidate data or graph-cache root differs")
    if (candidate.get("split") != "train" or candidate.get("candidate_type") != "mass"
            or candidate.get("forcing") is not False
            or candidate.get("query_count") != TRAIN_QUERY_COUNT
            or candidate.get("candidate_width") != 256
            or candidate.get("target_pool_rows") != TARGET_POOL_ROWS
            or candidate.get("target_pool_entries") != TARGET_POOL_ENTRIES
            or candidate.get("source_positions") != ["raw_query_index", "query_target_row"]
            or candidate.get("val_exclusions") != VAL_EXCLUSIONS):
        raise ValueError("teacher binding candidate/query contract differs from D33")
    _teacher_expected_counts(candidate.get("expected_counts"), "candidate counts")

    return {
        "path": str(binding_path),
        "sha256": expected_binding_sha,
        "state": binding["state"],
        "teacher": {
            "attempt": TEACHER_ATTEMPT,
            "selected_epoch": TEACHER_SELECTED_EPOCH,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_record[1],
            "selection": str(selection_path),
            "selection_sha256": selection_record[1],
            "decision": str(decision_path),
            "decision_sha256": decision_record[1],
            "audit": str(audit_record[0]),
            "audit_sha256": audit_record[1],
            "test_used": False,
        },
        "candidate": {
            "metadata": str(metadata_path),
            "metadata_sha256": metadata_record[1],
            "data_path": str(data_path),
            "dataset_manifest": str(dataset_record[0]),
            "dataset_manifest_sha256": dataset_record[1],
            "graph_cache": str(graph_cache),
            "graph_manifest": str(graph_manifest_record[0]),
            "graph_manifest_sha256": graph_manifest_record[1],
            "query_count": TRAIN_QUERY_COUNT,
            "candidate_width": 256,
            "candidate_type": "mass",
            "forcing": False,
            "source_positions": ["raw_query_index", "query_target_row"],
        },
    }


def _validate_dataset_manifest(data_path: Path) -> tuple[dict[str, Any], str]:
    manifest_path = data_path / "dataset_manifest.json"
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != DATASET_MANIFEST_SHA256:
        raise ValueError(f"MassSpecGym train manifest SHA mismatch: {manifest_sha}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("state") != "complete" or manifest.get("dataset_version") != "1.5":
        raise ValueError("MassSpecGym source manifest is incomplete")
    if manifest.get("split_counts") != EXPECTED_COUNTS:
        target = manifest.get("target_audit", {}).get("split_counts")
        if target != EXPECTED_COUNTS:
            raise ValueError("MassSpecGym source split counts differ from D33")
    if manifest.get("target_audit", {}).get("excluded_val_query_indices") != VAL_EXCLUSIONS:
        raise ValueError("MassSpecGym validation exclusions differ from D33")
    if set(manifest.get("outputs", {})) != {"train.pkl", "val.pkl", "test.pkl", "candidates_mass.pkl", "candidates_formula.pkl"}:
        raise ValueError("MassSpecGym manifest output inventory is incomplete")
    return manifest, manifest_sha


def _validate_candidate_index(index: Any, metadata_sha: str, manifest_sha: str) -> dict[str, Any]:
    metadata = index.metadata
    provenance = index.provenance
    observed = provenance.get("observed", {})
    if metadata.get("split") != "train" or metadata.get("candidate_type") != "mass" or metadata.get("forcing") is not False:
        raise ValueError("D33 requires natural mass/train candidate metadata")
    if provenance.get("sha256") != metadata_sha or provenance.get("dataset_manifest_sha256") != manifest_sha:
        raise ValueError("Training candidate provenance is not bound to the fixed inputs")
    candidate_indices = np.asarray(metadata.get("candidate_indices"))
    query_rows = np.asarray(metadata.get("query_target_rows"))
    raw_indices = np.asarray(metadata.get("raw_query_indices"))
    if candidate_indices.shape != (TARGET_POOL_ROWS, 256):
        raise ValueError(f"D33 target candidate matrix must be {(TARGET_POOL_ROWS, 256)}, got {candidate_indices.shape}")
    if raw_indices.shape != (TRAIN_QUERY_COUNT,) or not np.array_equal(raw_indices, np.arange(TRAIN_QUERY_COUNT)):
        raise ValueError("D33 raw query indices do not cover train spectra in order")
    if query_rows.shape != (TRAIN_QUERY_COUNT,) or query_rows.min() < 0 or query_rows.max() >= TARGET_POOL_ROWS:
        raise ValueError("D33 query_target_rows are incomplete or out of range")
    if len(metadata.get("mol_smiles", ())) != MOLECULE_COUNT:
        raise ValueError("D33 molecule registry count differs from 5,711,753")
    valid = candidate_indices >= 0
    if valid.any() and candidate_indices[valid].max() >= MOLECULE_COUNT:
        raise ValueError("D33 candidate index points outside the molecule registry")
    target_entries = int(valid.sum())
    expanded_entries = int(valid[query_rows].sum())
    expected_observed = {"queries": TRAIN_QUERY_COUNT, "candidate_strings": MOLECULE_COUNT, "candidate_entries": TARGET_POOL_ENTRIES}
    for key, expected in expected_observed.items():
        if observed.get(key) != expected:
            raise ValueError(f"D33 candidate observed {key} mismatch: {observed.get(key)!r}")
    if target_entries != TARGET_POOL_ENTRIES:
        raise ValueError(f"D33 target candidate entries mismatch: {target_entries}")
    return {
        "raw_queries": TRAIN_QUERY_COUNT,
        "target_pool_rows": TARGET_POOL_ROWS,
        "molecules": MOLECULE_COUNT,
        "target_pool_entries": target_entries,
        "expanded_candidate_entries": expanded_entries,
        "padding_entries_target_pool": int((~valid).sum()),
        "padding_entries_expanded": int((~valid[query_rows]).sum()),
        "candidate_width": 256,
        "forcing": False,
        "split": "train",
        "candidate_type": "mass",
    }


def _validate_train_order(index: Any, sequences: list[Any], raw: list[Any]) -> None:
    metadata = index.metadata
    if len(raw) != TRAIN_QUERY_COUNT or len(sequences) != TRAIN_QUERY_COUNT:
        raise ValueError("D33 train raw/tokenized query count mismatch")
    targets = metadata["target_smiles"]
    query_rows = np.asarray(metadata["query_target_rows"])
    for raw_index, (spectrum, sequence) in enumerate(zip(raw, sequences, strict=True)):
        smiles = spectrum.get("smiles")
        row = int(query_rows[raw_index])
        if targets[row] != smiles or sequence["smiles"] != smiles:
            raise ValueError(f"D33 train query order/target mapping differs at raw query {raw_index}")


def _load_train_sequences(data_path: Path, index: Any) -> list[Any]:
    with (data_path / "train.pkl").open("rb") as handle:
        raw = pickle.load(handle)
    tokenizer = Tokenizer(max_len=100, show_progress_bar=False)
    sequences = tokenizer.tokenize_sequence(raw)
    _validate_train_order(index, sequences, raw)
    raw_indices = np.asarray(index.metadata["raw_query_indices"], dtype=np.int64)
    query_rows = np.asarray(index.metadata["query_target_rows"], dtype=np.int64)
    if len(sequences) != len(raw_indices) or len(sequences) != len(query_rows):
        raise ValueError("D33 tokenized train sequence count differs from audited query binding")
    for sequence, raw_index, target_row in zip(sequences, raw_indices, query_rows, strict=True):
        sequence["raw_query_index"] = int(raw_index)
        sequence["query_target_row"] = int(target_row)
    del raw
    return sequences


def _validate_graph_cache(graph_root: Path, metadata: dict[str, Any], metadata_sha: str, manifest_sha: str):
    preparation_path = graph_root / "preparation.json"
    if not preparation_path.is_file():
        raise ValueError("D33 graph cache lacks complete CPU preparation.json")
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    if preparation.get("state") != "complete_train_graph_cache_preparation":
        raise ValueError("D33 graph cache preparation is not complete")
    provenance = graph_cache_provenance(metadata["mol_smiles"], index_sha256=metadata_sha,
                                        dataset_manifest_sha256=manifest_sha)
    manifest = json.loads((graph_root / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((graph_root / "audit.json").read_text(encoding="utf-8"))
    if manifest.get("provenance") != provenance or audit.get("provenance") != provenance:
        raise ValueError("D33 graph cache provenance differs from train candidates")
    if audit.get("state") != "complete_full_graph_tensor_audit":
        raise ValueError("D33 graph cache lacks the complete full-tensor audit")
    candidate_binding = preparation.get("candidate_binding", {})
    if (candidate_binding.get("metadata_sha256") != metadata_sha
            or candidate_binding.get("dataset_manifest_sha256") != manifest_sha
            or candidate_binding.get("forcing") is not False
            or candidate_binding.get("candidate_type") != "mass"
            or candidate_binding.get("split") != "train"):
        raise ValueError("D33 graph-cache preparation is not bound to the fixed train candidate input")
    store, receipt = load_graph_cache(metadata["mol_smiles"], graph_root, provenance)
    if preparation.get("manifest_sha256") != receipt["manifest_sha256"]:
        raise ValueError("D33 preparation receipt and graph manifest differ")
    return store, receipt, preparation


def _source_provenance(entry_path: Path, params_path: Path) -> tuple[dict[str, Path], dict[str, str], dict[str, str]]:
    paths = _dependency_paths(entry_path)
    paths["params"] = _resolve(params_path)
    hashes = _hash_paths(paths)
    return paths, hashes, _dependency_versions()


def prepare_train_inputs(
    *,
    checkpoint: Path,
    metadata_path: Path,
    data_path: Path,
    graph_cache: Path,
    decision_path: Path,
    params_path: Path,
    entry_path: Path | None = None,
    teacher_binding: Path | None = None,
    teacher_binding_sha256: str | None = None,
) -> PreparedTrainInputs:
    """Load and bind complete train inputs without constructing or running a model."""

    preparation_started = time.perf_counter()
    preparation_timing: dict[str, Any] = {}
    checkpoint = _resolve(checkpoint)
    metadata_path = _resolve(metadata_path)
    data_path = _resolve(data_path)
    graph_cache = _resolve(graph_cache)
    params_path = _resolve(params_path)
    selection_path = checkpoint.parent / "alignment_selection.json"
    if teacher_binding is None:
        if teacher_binding_sha256 is not None:
            raise ValueError("teacher binding SHA-256 requires --teacher-binding")
        if _sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("A12 checkpoint SHA-256 differs from the fixed selected checkpoint")
    else:
        if teacher_binding_sha256 is None:
            raise ValueError("A22 teacher binding requires its manifest SHA-256")
        teacher_binding = _resolve(teacher_binding)
        if _sha256(checkpoint) != TEACHER_CHECKPOINT_SHA256:
            raise ValueError("A22 teacher checkpoint SHA-256 differs from the fixed selected checkpoint")
    if _sha256(metadata_path) != METADATA_SHA256:
        raise ValueError("D33 training metadata SHA-256 differs from the audited input")
    manifest, manifest_sha = _validate_dataset_manifest(data_path)
    settings, params_receipt = _load_params(params_path)
    if teacher_binding is None:
        decision = _validate_decision(decision_path, checkpoint, selection_path)
    else:
        decision = _validate_teacher_binding(
            teacher_binding, teacher_binding_sha256, checkpoint_path=checkpoint,
            selection_path=selection_path, decision_path=_resolve(decision_path),
            metadata_path=metadata_path, data_path=data_path, graph_cache=graph_cache,
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model_config = selection.get("model_config")
    if formal_model_type(model_config) != "gine":
        label = "A22 teacher" if teacher_binding is not None else "A12"
        raise ValueError(f"D33 {label} measurement currently requires the selected GINE model")
    tokenizer_protocol = copy.deepcopy(selection["config_snapshot"]["data"]["tokenizer"])
    if tokenizer_protocol.get("max_len") != 100:
        label = "A22 teacher" if teacher_binding is not None else "A12"
        raise ValueError(f"{label} checkpoint tokenizer max_len differs from the fixed 100-token protocol")
    stage_started = time.perf_counter()
    index = load_training_candidates(metadata_path, data_path, EXPECTED_COUNTS, VAL_EXCLUSIONS, pool_cache_size=1)
    _stage(preparation_timing, "candidate_input_load", wall=time.perf_counter() - stage_started, batches=1)
    candidate_binding = _validate_candidate_index(index, METADATA_SHA256, manifest_sha)
    stage_started = time.perf_counter()
    store, graph_receipt, graph_preparation = _validate_graph_cache(graph_cache, index.metadata, METADATA_SHA256, manifest_sha)
    _stage(preparation_timing, "graph_cache_load", wall=time.perf_counter() - stage_started, batches=1)
    stage_started = time.perf_counter()
    sequences = _load_train_sequences(data_path, index)
    _stage(preparation_timing, "train_sequence_tokenize", wall=time.perf_counter() - stage_started, batches=1)
    stage_started = time.perf_counter()
    molecules = StrictValidationMolecules(index.metadata["mol_smiles"], store)
    _stage(preparation_timing, "molecule_dataset_bind", wall=time.perf_counter() - stage_started, batches=1)
    input_paths = _source_paths(metadata_path, data_path)
    reference_audit = decision["teacher"]["audit"] if teacher_binding is not None else decision["a12"]["audit"]
    input_paths.update({
        "checkpoint": checkpoint,
        "alignment_selection": selection_path,
        "decision": _resolve(decision_path),
        "reference_validation_audit": _resolve(reference_audit),
        "params": params_path,
        "graph_preparation": graph_cache / "preparation.json",
        "graph_manifest": graph_cache / "manifest.json",
        "graph_audit": graph_cache / "audit.json",
    })
    if teacher_binding is not None:
        input_paths["teacher_binding"] = teacher_binding
    reference_verification = input_paths["reference_validation_audit"].with_name("verification.json")
    if reference_verification.is_file():
        input_paths["reference_validation_verification"] = reference_verification
    graph_manifest = json.loads((graph_cache / "manifest.json").read_text(encoding="utf-8"))
    for name, item in graph_manifest.get("files", {}).items():
        input_paths[f"graph_file:{name}"] = graph_cache / item["filename"]
    input_before = _hash_paths(input_paths)
    dependency_paths, dependency_before, versions_before = _source_provenance(entry_path or Path.cwd() / "measure_train_candidate_refresh.py", params_path)
    model_protocol = {
        "dataset_outputs": copy.deepcopy(manifest["outputs"]),
        "dataset_manifest_sha256": manifest_sha,
        "tokenizer_config": tokenizer_protocol,
        "measurement_tokenizer_config": {"max_len": 100, "show_progress_bar": False},
        "expected_counts": copy.deepcopy(FORMAL_COUNTS),
        "exclusions": list(VAL_EXCLUSIONS),
        "candidate_binding": candidate_binding,
        "params": params_receipt,
        "graph_preparation_state": graph_preparation["state"],
    }
    if teacher_binding is not None:
        model_protocol["binding_mode"] = "a22_teacher"
        model_protocol["teacher_binding"] = copy.deepcopy(decision)
    preparation_timing["preparation_total_wall_seconds"] = time.perf_counter() - preparation_started
    return PreparedTrainInputs(index=index, metadata=index.metadata, sequences=sequences, molecules=molecules,
                               graph_receipt=graph_receipt, graph_root=graph_cache, model_protocol=model_protocol,
                               selection=selection, decision=decision, input_paths=input_paths,
                               dependency_paths=dependency_paths, input_before=input_before,
                               dependency_before=dependency_before, dependency_versions_before=versions_before,
                               preparation_timing=preparation_timing)


def _claim_output(output: Path) -> dict[str, Any]:
    output = _resolve(output)
    if output.exists():
        raise FileExistsError(f"D33 measurement refuses an existing or partial output: {output}")
    claim_path = output.with_name(output.name + ".d33.measure.claim.json")
    if claim_path.exists():
        raise FileExistsError(f"D33 measurement refuses an existing output claim: {claim_path}")
    claim = {"schema_version": 1, "output": str(output), "token": uuid.uuid4().hex, "pid": os.getpid()}
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    with claim_path.open("x", encoding="utf-8") as handle:
        json.dump(claim, handle, sort_keys=True)
        handle.write("\n")
    if output.exists():
        raise FileExistsError(f"D33 measurement output appeared while claiming: {output}")
    return {"output": output, "path": claim_path, "token": claim["token"], "pid": claim["pid"]}


def _claim_matches(claim: dict[str, Any]) -> bool:
    try:
        payload = json.loads(Path(claim["path"]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, KeyError):
        return False
    return payload.get("output") == str(claim["output"]) and payload.get("token") == claim["token"]


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _artifact_inventory(output: Path) -> list[dict[str, Any]]:
    result = []
    if not output.is_dir():
        return result
    for path in sorted(output.iterdir()):
        if path.name.endswith(".json") or path.name.endswith(".bin"):
            result.append({"path": str(path), "bytes": path.stat().st_size, "complete_hash": False})
    return result


def _create_memmap(path: Path, shape: tuple[int, ...], dtype: np.dtype) -> np.memmap:
    if path.exists():
        raise FileExistsError(f"D33 measurement refuses an existing artifact: {path}")
    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    with path.open("xb") as handle:
        handle.truncate(size)
    return np.memmap(path, dtype=dtype, mode="r+", shape=shape)


def _artifact_record(path: Path, shape: tuple[int, ...], dtype: np.dtype) -> dict[str, Any]:
    return {"path": str(path), "shape": list(shape), "dtype": np.dtype(dtype).str,
            "bytes": path.stat().st_size, "sha256": _sha256(path)}


def _flush_memmaps(arrays: tuple[np.memmap | None, ...], timing: dict[str, Any], name: str) -> None:
    """Flush a group of output maps once and account for that disk barrier."""

    started = time.perf_counter()
    for array in arrays:
        if array is not None:
            array.flush()
    _stage(timing, name, wall=time.perf_counter() - started, batches=1)


def _strict_cuda(device: str | torch.device) -> tuple[torch.device, dict[str, Any]]:
    resolved = torch.device(device)
    if resolved.type != "cuda" or resolved.index is None:
        raise RuntimeError("D33 production measurement requires an explicit cuda:N device")
    if not torch.cuda.is_available():
        raise RuntimeError("D33 production measurement forbids CPU fallback when CUDA is unavailable")
    if resolved.index >= torch.cuda.device_count():
        raise RuntimeError(f"Requested {resolved} but only {torch.cuda.device_count()} CUDA devices are available")
    free, total = torch.cuda.mem_get_info(resolved)
    free_mib = int(free // (1024 * 1024))
    if free_mib < MIN_FREE_MIB:
        raise RuntimeError(f"{resolved} has only {free_mib} MiB free; D33 requires {MIN_FREE_MIB} MiB")
    return resolved, {"device": str(resolved), "name": torch.cuda.get_device_name(resolved),
                      "free_mib_before": free_mib, "total_mib": int(total // (1024 * 1024))}


def _timed_call(function, device: torch.device) -> tuple[Any, float, float | None]:
    if device.type != "cuda":
        started = time.perf_counter()
        result = function()
        return result, time.perf_counter() - started, None
    torch.cuda.synchronize(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    wall_started = time.perf_counter()
    start_event.record(torch.cuda.current_stream(device))
    result = function()
    end_event.record(torch.cuda.current_stream(device))
    torch.cuda.synchronize(device)
    return result, time.perf_counter() - wall_started, start_event.elapsed_time(end_event) / 1000.0


def _stage(timing: dict[str, Any], name: str, *, wall: float, gpu: float | None = None, batches: int = 0) -> None:
    row = timing.setdefault(name, {"wall_seconds": 0.0, "gpu_seconds": 0.0, "batches": 0})
    row["wall_seconds"] += wall
    if gpu is not None:
        row["gpu_seconds"] += gpu
    row["batches"] += batches


def _peak(device: torch.device) -> dict[str, int | None]:
    if device.type != "cuda":
        return {"allocated_bytes": None, "reserved_bytes": None}
    return {"allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.max_memory_reserved(device))}


@torch.inference_mode()
def _run_core_owned(
    *,
    model: Any,
    device: torch.device,
    index: Any,
    sequences: list[Any],
    molecules: Any,
    settings: dict[str, Any],
    output: Path,
    strict_cuda: bool,
) -> dict[str, Any]:
    core_started = time.perf_counter()
    timing: dict[str, Any] = {}
    if strict_cuda and (device.type != "cuda" or device.index is None):
        raise RuntimeError("The formal D33 measurement core requires explicit CUDA")
    metadata = index.metadata
    molecule_count = len(metadata["mol_smiles"])
    if len(molecules) != molecule_count:
        raise ValueError("D33 molecule dataset length differs from the complete molecule registry")
    target_rows, width = np.asarray(metadata["candidate_indices"]).shape
    query_rows = np.asarray(metadata["query_target_rows"], dtype=np.int64)
    raw_query_indices = np.asarray(metadata["raw_query_indices"], dtype=np.int64)
    candidate_indices = np.asarray(metadata["candidate_indices"], dtype=np.int64)
    if len(sequences) != len(query_rows):
        raise ValueError("D33 core sequence/query count mismatch")
    if raw_query_indices.shape != query_rows.shape or len(np.unique(raw_query_indices)) != len(raw_query_indices):
        raise ValueError("D33 core raw query binding is incomplete or duplicated")
    sequence_raw_indices = np.asarray(
        [sequence.get("raw_query_index", -1) for sequence in sequences], dtype=np.int64
    )
    sequence_target_rows = np.asarray(
        [sequence.get("query_target_row", -1) for sequence in sequences], dtype=np.int64
    )
    if (not np.array_equal(sequence_raw_indices, raw_query_indices)
            or not np.array_equal(sequence_target_rows, query_rows)):
        raise ValueError("D33 core sequence/query binding differs from the audited raw order")
    expected_width = int(settings.get("candidate_width", 256))
    if candidate_indices.shape != (target_rows, expected_width) or width != expected_width:
        raise ValueError("D33 core candidate matrix shape mismatch")
    valid_target = candidate_indices >= 0
    if valid_target.any() and candidate_indices[valid_target].max() >= molecule_count:
        raise ValueError("D33 core candidate index exceeds molecule bank")
    progress = {"molecules_seen": 0, "molecule_batches": 0, "queries_seen": 0, "spectrum_batches": 0,
                "target_pool_entries": int(valid_target.sum()), "expanded_candidate_entries": int(valid_target[query_rows].sum()),
                "finite_score_entries": 0, "forward_started": False}
    artifacts: dict[str, Any] = {}
    bank_path = output / "molecule_embeddings.float32.bin"
    score_path = output / "candidate_scores.float32.bin"
    predicted_path = output / "candidate_predicted.bool.bin"
    query_path = output / "query_encoded.bool.bin"
    binding_path = output / "query_binding.raw_query_target_row.int64.bin"
    bank_init_started = time.perf_counter()
    bank = _create_memmap(bank_path, (molecule_count, int(settings["final_dim"])), np.dtype("<f4"))
    bank[:] = np.nan
    _stage(timing, "molecule_bank_initialize", wall=time.perf_counter() - bank_init_started, batches=1)
    seen = np.zeros(molecule_count, dtype=np.bool_)
    scores = predicted = query_encoded = None
    bank_flush_done = False
    output_flush_done = False
    stage = "molecule_data_collate"
    try:
        binding_started = time.perf_counter()
        binding = np.column_stack((raw_query_indices, query_rows)).astype("<i8", copy=False)
        with binding_path.open("xb") as handle:
            binding.tofile(handle)
        binding_record = _artifact_record(binding_path, binding.shape, binding.dtype)
        _write_json_exclusive(
            output / "query_binding.json",
            {"schema_version": 1, "raw_query_column": 0, "query_target_row_column": 1,
             "count": int(len(binding)), "artifact": binding_record},
        )
        artifacts["query_binding"] = {"binary": binding_record,
                                       "receipt": str(output / "query_binding.json")}
        _stage(timing, "query_binding_write", wall=time.perf_counter() - binding_started, batches=1)
        model.eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        generator = torch.Generator().manual_seed(0)
        loader_started = time.perf_counter()
        loader = DataLoader(molecules, batch_size=settings["mol_batch_size"], shuffle=False,
                            collate_fn=mol_collate_fn, num_workers=settings["num_workers"], generator=generator,
                            **({"multiprocessing_context": "spawn"} if settings["num_workers"] else {}))
        offset = 0
        iterator = iter(loader)
        _stage(timing, "molecule_loader_start", wall=time.perf_counter() - loader_started, batches=1)
        while True:
            collate_started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                break
            _stage(timing, "molecule_data_collate", wall=time.perf_counter() - collate_started, batches=1)
            if batch is None:
                raise ValueError("D33 molecule loader yielded an empty graph batch")
            ids = torch.as_tensor(batch["indices"], dtype=torch.long, device="cpu")
            expected = torch.arange(offset, offset + len(ids), dtype=torch.long)
            if (ids.numel() == 0 or ids.min() < 0 or ids.max() >= molecule_count or ids.unique().numel() != ids.numel()
                    or not torch.equal(ids, expected) or seen[ids.numpy()].any()):
                raise ValueError("D33 molecule loader lost unique complete source order")
            graph, h2d_wall, h2d_gpu = _timed_call(lambda: batch["mol_graph"].to(device), device)
            _stage(timing, "molecule_graph_h2d", wall=h2d_wall, gpu=h2d_gpu, batches=1)
            stage = "molecule_encoding"
            progress["forward_started"] = True
            values, encode_wall, encode_gpu = _timed_call(lambda: model.encode_mol(graph, normalize=True), device)
            _stage(timing, "molecule_encode", wall=encode_wall, gpu=encode_gpu, batches=1)
            cpu_values, d2h_wall, d2h_gpu = _timed_call(lambda: values.float().to("cpu"), device)
            _stage(timing, "molecule_d2h", wall=d2h_wall, gpu=d2h_gpu, batches=1)
            if cpu_values.shape != (len(ids), int(settings["final_dim"])) or not torch.isfinite(cpu_values).all():
                raise ValueError("D33 molecule embedding batch is non-finite or has the wrong shape")
            write_started = time.perf_counter()
            id_array = ids.numpy()
            bank[id_array] = cpu_values.numpy()
            seen[id_array] = True
            _stage(timing, "molecule_bank_write", wall=time.perf_counter() - write_started, batches=1)
            offset += len(ids)
            progress["molecules_seen"] = offset
            progress["molecule_batches"] += 1
        if not seen.all() or offset != molecule_count:
            raise ValueError("D33 molecule loader did not complete every molecule exactly once")
        _flush_memmaps((bank,), timing, "molecule_bank_flush")
        bank_flush_done = True
        checksum_started = time.perf_counter()
        artifacts["molecule_bank"] = _artifact_record(bank_path, bank.shape, bank.dtype)
        _stage(timing, "molecule_bank_checksum", wall=time.perf_counter() - checksum_started, batches=1)
        if device.type == "cuda":
            timing["molecule_peak"] = _peak(device)
            torch.cuda.reset_peak_memory_stats(device)
        stage = "spectrum_data_collate"
        output_init_started = time.perf_counter()
        scores = _create_memmap(score_path, (len(sequences), width), np.dtype("<f4"))
        predicted = _create_memmap(predicted_path, (len(sequences), width), np.dtype(np.bool_))
        query_encoded = _create_memmap(query_path, (len(sequences),), np.dtype(np.bool_))
        scores[:] = np.nan
        predicted[:] = False
        query_encoded[:] = False
        _stage(timing, "spectrum_output_initialize", wall=time.perf_counter() - output_init_started, batches=1)
        spec_loader = _BoundSpecSequenceDataset(sequences)
        loader_started = time.perf_counter()
        spec_loader = DataLoader(spec_loader, batch_size=settings["spec_batch_size"], shuffle=False,
                                 num_workers=settings["num_workers"], generator=generator,
                                 **({"multiprocessing_context": "spawn"} if settings["num_workers"] else {}))
        query_offset = 0
        iterator = iter(spec_loader)
        _stage(timing, "spectrum_loader_start", wall=time.perf_counter() - loader_started, batches=1)
        while True:
            collate_started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                break
            _stage(timing, "spectrum_data_collate", wall=time.perf_counter() - collate_started, batches=1)
            n = len(batch["spec_mz"])
            if n == 0 or query_offset + n > len(sequences):
                raise ValueError("D33 spectrum loader yielded an invalid batch size")
            expected_smiles = [sequences[query_offset + i]["smiles"] for i in range(n)]
            expected_raw = raw_query_indices[query_offset:query_offset + n]
            expected_target_rows = query_rows[query_offset:query_offset + n]
            actual_raw = np.asarray(batch.get("raw_query_index"), dtype=np.int64)
            actual_target_rows = np.asarray(batch.get("query_target_row"), dtype=np.int64)
            if (batch.get("smiles") != expected_smiles
                    or not np.array_equal(actual_raw, expected_raw)
                    or not np.array_equal(actual_target_rows, expected_target_rows)):
                raise ValueError("D33 spectrum loader changed the raw query order")
            h2d_inputs, h2d_wall, h2d_gpu = _timed_call(
                lambda: (batch["spec_mz"].to(device), batch["spec_intensity"].to(device), batch["spec_mask"].to(device)),
                device,
            )
            _stage(timing, "spectrum_h2d", wall=h2d_wall, gpu=h2d_gpu, batches=1)
            spec_mz, spec_intensity, spec_mask = h2d_inputs
            stage = "spectrum_encoding"
            progress["forward_started"] = True
            spec, encode_wall, encode_gpu = _timed_call(
                lambda: model.encode_spec(spec_mz, spec_intensity, spec_mask, normalize=True), device
            )
            _stage(timing, "spectrum_encode", wall=encode_wall, gpu=encode_gpu, batches=1)
            if spec.shape != (n, int(settings["final_dim"])) or not torch.isfinite(spec).all():
                raise ValueError("D33 spectrum embedding batch is non-finite or has the wrong shape")
            rows = query_rows[query_offset:query_offset + n]
            ids = candidate_indices[rows]
            gather_started = time.perf_counter()
            cpu_candidates = torch.from_numpy(bank[ids.clip(min=0)])
            _stage(timing, "candidate_bank_gather_cpu", wall=time.perf_counter() - gather_started, batches=1)
            candidates, cand_h2d_wall, cand_h2d_gpu = _timed_call(lambda: cpu_candidates.to(device), device)
            _stage(timing, "candidate_bank_h2d", wall=cand_h2d_wall, gpu=cand_h2d_gpu, batches=1)
            stage = "candidate_scoring"
            values, score_wall, score_gpu = _timed_call(lambda: torch.einsum("bd,bkd->bk", spec, candidates), device)
            _stage(timing, "candidate_scoring", wall=score_wall, gpu=score_gpu, batches=1)
            cpu_values, score_d2h_wall, score_d2h_gpu = _timed_call(lambda: values.float().to("cpu"), device)
            _stage(timing, "score_d2h", wall=score_d2h_wall, gpu=score_d2h_gpu, batches=1)
            valid = torch.from_numpy(ids >= 0)
            finite = torch.isfinite(cpu_values)
            if not finite[valid].all():
                raise ValueError("D33 candidate score batch contains a non-finite valid entry")
            write_started = time.perf_counter()
            score_array = cpu_values.numpy()
            score_array[~valid.numpy()] = np.nan
            scores[query_offset:query_offset + n] = score_array
            predicted[query_offset:query_offset + n] = (valid.numpy() & np.isfinite(score_array))
            query_encoded[query_offset:query_offset + n] = True
            _stage(timing, "score_write", wall=time.perf_counter() - write_started, batches=1)
            progress["finite_score_entries"] += int(np.isfinite(score_array).sum())
            query_offset += n
            progress["queries_seen"] = query_offset
            progress["spectrum_batches"] += 1
        if query_offset != len(sequences):
            raise ValueError("D33 spectrum loader did not cover every raw train query")
        if device.type == "cuda":
            timing["spectrum_peak"] = _peak(device)
        _flush_memmaps((scores, predicted, query_encoded), timing, "spectrum_output_flush")
        output_flush_done = True
        checksum_started = time.perf_counter()
        artifacts.update({
            "candidate_scores": _artifact_record(score_path, scores.shape, scores.dtype),
            "candidate_predicted": _artifact_record(predicted_path, predicted.shape, predicted.dtype),
            "query_encoded": _artifact_record(query_path, query_encoded.shape, query_encoded.dtype),
        })
        _stage(timing, "spectrum_output_checksum", wall=time.perf_counter() - checksum_started, batches=1)
        timing["core_total_wall_seconds"] = time.perf_counter() - core_started
        return {"progress": progress, "timing": timing, "artifacts": artifacts}
    except BaseException as error:
        if not bank_flush_done:
            try:
                _flush_memmaps((bank,), timing, "molecule_bank_flush")
                bank_flush_done = True
            except BaseException as flush_error:
                timing["bank_flush_error"] = {"type": type(flush_error).__name__, "message": str(flush_error)}
        if not output_flush_done:
            try:
                _flush_memmaps((scores, predicted, query_encoded), timing, "spectrum_output_flush")
                output_flush_done = True
            except BaseException as flush_error:
                timing["output_flush_error"] = {"type": type(flush_error).__name__, "message": str(flush_error)}
        timing["core_total_wall_seconds"] = time.perf_counter() - core_started
        raise MeasurementFailure(str(error), stage=stage, forward_started=progress["forward_started"],
                                 progress=progress, timing=timing, artifacts=artifacts) from error
    finally:
        arrays = []
        if not bank_flush_done:
            arrays.append(bank)
        if not output_flush_done:
            arrays.extend((scores, predicted, query_encoded))
        for array in arrays:
            if array is not None:
                try:
                    array.flush()
                except BaseException:
                    # Preserve the primary forward/data exception; the failure
                    # receipt already records the stage and partial artifacts.
                    pass
        del bank, scores, predicted, query_encoded
        gc.collect()


def _write_failure(output: Path, claim: dict[str, Any], error: BaseException, *, stage: str,
                   forward_started: bool, progress: dict[str, Any], timing: dict[str, Any], context: dict[str, Any]) -> None:
    if not output.is_dir() or not _claim_matches(claim):
        return
    artifacts = context.get("artifacts", {})
    if not isinstance(artifacts, dict):
        artifacts = {}
    artifacts = {**artifacts, "partial_files": _artifact_inventory(output)}
    payload = {
        "schema_version": 1,
        "state": "failed_after_model_forward" if forward_started else "failed_before_model_forward",
        "measurement_complete": False,
        "model_forward_started": forward_started,
        "execution_error": {"stage": stage, "type": type(error).__name__, "message": str(error)},
        "progress": progress,
        "timing": timing,
        "artifacts": artifacts,
        "input_binding_before": context.get("input_binding_before"),
        "execution_binding_before": context.get("execution_binding_before"),
        "output_claim": {"path": str(claim["path"]), "token": claim["token"], "pid": claim["pid"]},
        "source_limits": [
            "No optimizer, validation/test forward, retrieval metrics, or automatic CPU fallback",
            "Validation/test files may be read only for source, split, and provenance checks; they are never encoded, scored, or trained on",
        ],
    }
    path = output / "failure.json"
    if not path.exists():
        _write_json_exclusive(path, payload)


def _run_owned(
    *,
    model: Any,
    model_receipt: dict[str, Any],
    device: torch.device,
    prepared: PreparedTrainInputs,
    settings: dict[str, Any],
    output: Path,
    claim: dict[str, Any],
    strict_cuda: bool,
    run_started: float | None = None,
) -> dict[str, Any]:
    owned_started = time.perf_counter()
    try:
        result = _run_core_owned(model=model, device=device, index=prepared.index, sequences=prepared.sequences,
                                 molecules=prepared.molecules, settings={**settings, "final_dim": model_receipt["model_config"]["align"]["final_dim"]},
                                 output=output, strict_cuda=strict_cuda)
    except MeasurementFailure:
        raise
    except BaseException as error:
        raise MeasurementFailure(
            str(error), stage="before_model_forward", forward_started=False, progress={},
            timing={"measurement_total_wall_seconds": time.perf_counter() - owned_started},
            artifacts={"partial_files": _artifact_inventory(output)},
        ) from error
    timing = copy.deepcopy(result["timing"])
    timing["measurement_total_wall_seconds"] = time.perf_counter() - owned_started
    if prepared.preparation_timing:
        timing["preparation"] = copy.deepcopy(prepared.preparation_timing)
    if "model_load_seconds" in settings:
        timing["model_load"] = {"wall_seconds": float(settings["model_load_seconds"]), "gpu_seconds": 0.0, "batches": 1}
    try:
        after_input = _hash_paths(prepared.input_paths)
        after_dependency = _hash_paths(prepared.dependency_paths)
        after_versions = _dependency_versions()
    except BaseException as error:
        raise MeasurementFailure(
            str(error), stage="post_measurement_binding", forward_started=result["progress"]["forward_started"],
            progress=result["progress"], timing=timing, artifacts=result["artifacts"],
        ) from error
    if (after_input != prepared.input_before or after_dependency != prepared.dependency_before
            or after_versions != prepared.dependency_versions_before):
        raise MeasurementFailure("D33 input, source, or dependency changed during measurement",
                                 stage="post_measurement_binding", forward_started=result["progress"]["forward_started"],
                                 progress=result["progress"], timing=timing,
                                 artifacts=result["artifacts"])
    if run_started is not None:
        timing["run_total_wall_seconds"] = time.perf_counter() - run_started
    report = {
        "schema_version": 1,
        "state": "complete_train_candidate_refresh_measurement",
        "measurement_complete": True,
        "engineering_measurement_only": True,
        "model_forward_started": True,
        "device": str(device),
        "settings": settings,
        "model": model_receipt,
        "counts": result["progress"],
        "timing": timing,
        "artifacts": result["artifacts"],
        "input_binding": {"before": prepared.input_before, "after": after_input, "stable": True},
        "execution_binding": {
            "sources": {name: {"path": str(path), "sha256_before": prepared.dependency_before[name],
                                "sha256_after": after_dependency[name]} for name, path in prepared.dependency_paths.items()},
            "versions_before": prepared.dependency_versions_before,
            "versions_after": after_versions,
            "stable": True,
        },
        "cache_binding": prepared.graph_receipt,
        "selection_decision": prepared.decision,
        "source_limits": [
            "No optimizer, validation/test forward, retrieval metrics, or epoch/model selection",
            "CPU float32 molecule bank and complete train candidate scores only",
            "Padding candidates remain non-predicted NaN entries",
            "Validation/test files may be read only for source, split, and provenance checks; they are never encoded, scored, or trained on",
        ],
        "output_claim": {"path": str(claim["path"]), "token": claim["token"], "pid": claim["pid"]},
    }
    try:
        _write_json_exclusive(output / "measurement.json", report)
    except BaseException as error:
        raise MeasurementFailure(
            str(error), stage="post_measurement_finalize", forward_started=result["progress"]["forward_started"],
            progress=result["progress"], timing=timing, artifacts=result["artifacts"],
        ) from error
    return report


def run_measurement_core(
    *,
    model: Any,
    device: str | torch.device,
    index: Any,
    sequences: list[Any],
    molecules: Any,
    settings: dict[str, Any],
    output: Path,
    strict_cuda: bool = True,
) -> dict[str, Any]:
    """Run the core; ``strict_cuda=False`` is reserved for synthetic CPU tests."""

    if strict_cuda:
        resolved, device_receipt = _strict_cuda(device)
    else:
        resolved, device_receipt = torch.device(device), {"device": str(device), "synthetic_cpu": True}
    claim = _claim_output(output)
    output = claim["output"]
    output.mkdir(exist_ok=False)
    context = {"device": device_receipt}
    core_started = time.perf_counter()
    try:
        return _run_core_owned(model=model, device=resolved, index=index, sequences=sequences, molecules=molecules,
                               settings=settings, output=output, strict_cuda=strict_cuda)
    except MeasurementFailure as error:
        context["artifacts"] = error.artifacts
        _write_failure(output, claim, error, stage=error.stage, forward_started=error.forward_started,
                       progress=error.progress, timing=error.timing, context=context)
        raise
    except BaseException as error:
        _write_failure(output, claim, error, stage="before_model_forward", forward_started=False,
                       progress={"forward_started": False},
                       timing={"core_total_wall_seconds": time.perf_counter() - core_started},
                       context=context)
        raise


def run_train_candidate_refresh(
    *,
    checkpoint: Path,
    metadata_path: Path,
    data_path: Path,
    graph_cache: Path,
    decision_path: Path,
    params_path: Path,
    device: str,
    output: Path,
    entry_path: Path | None = None,
    teacher_binding: Path | None = None,
    teacher_binding_sha256: str | None = None,
) -> dict[str, Any]:
    """Strict production wrapper: preflight, strict CUDA model load, then full train measurement."""

    run_started = time.perf_counter()
    resolved_device, initial_device_receipt = _strict_cuda(device)
    prepared = prepare_train_inputs(checkpoint=checkpoint, metadata_path=metadata_path, data_path=data_path,
                                    graph_cache=graph_cache, decision_path=decision_path, params_path=params_path,
                                    entry_path=entry_path, teacher_binding=teacher_binding,
                                    teacher_binding_sha256=teacher_binding_sha256)
    # CPU preparation can take minutes and the resource state may have changed
    # meanwhile.  Recheck the explicit device immediately before model load;
    # any failure propagates without retrying or falling back to CPU.
    resolved_device, device_receipt = _strict_cuda(device)
    settings, _ = _load_params(_resolve(params_path))
    claim = _claim_output(output)
    output = claim["output"]
    output.mkdir(exist_ok=False)
    forward_started = False
    stage = "model_load"
    context = {
        "input_binding_before": prepared.input_before,
        "execution_binding_before": {"sources": {name: {"path": str(path), "sha256": prepared.dependency_before[name]}
                                                     for name, path in prepared.dependency_paths.items()},
                                      "versions": prepared.dependency_versions_before},
        "preparation_timing": prepared.preparation_timing,
        "device_preflight_before_preparation": initial_device_receipt,
        "device_preflight_before_model_load": device_receipt,
        "artifacts": _artifact_inventory(output),
    }
    try:
        stage_started = time.perf_counter()
        model, selection, receipt = load_formal_alignment(
            checkpoint, resolved_device, dataset_outputs=prepared.model_protocol["dataset_outputs"],
            dataset_manifest_sha256=prepared.model_protocol["dataset_manifest_sha256"],
            tokenizer_config=prepared.model_protocol["tokenizer_config"],
            expected_counts=prepared.model_protocol["expected_counts"],
            exclusions=prepared.model_protocol["exclusions"],
        )
        model_load_seconds = time.perf_counter() - stage_started
        if formal_model_type(receipt["model_config"]) != "gine":
            label = "A22 teacher" if teacher_binding is not None else "A12"
            raise ValueError(f"D33 {label} model receipt changed away from GINE")
        model_receipt = {"checkpoint": receipt["checkpoint"], "checkpoint_sha256": receipt["checkpoint_sha256"],
                         "selection": receipt["selection"], "selection_sha256": receipt["selection_sha256"],
                         "model_type": receipt["model_type"], "model_config": receipt["model_config"],
                         "load_seconds": model_load_seconds}
        stage = "model_forward"
        context["model_receipt"] = model_receipt
        report = _run_owned(model=model, model_receipt=model_receipt, device=resolved_device, prepared=prepared,
                            settings={**settings, "model_load_seconds": model_load_seconds,
                                      "device_preflight": device_receipt}, output=output, claim=claim, strict_cuda=True,
                            run_started=run_started)
        return report
    except MeasurementFailure as error:
        context["artifacts"] = error.artifacts
        forward_started = error.forward_started
        failure_timing = copy.deepcopy(error.timing)
        failure_timing.setdefault("preparation", copy.deepcopy(prepared.preparation_timing))
        failure_timing["run_total_wall_seconds"] = time.perf_counter() - run_started
        _write_failure(output, claim, error, stage=error.stage, forward_started=forward_started,
                       progress=error.progress, timing=failure_timing, context=context)
        raise
    except BaseException as error:
        context["preparation_timing"] = prepared.preparation_timing
        _write_failure(output, claim, error, stage=stage, forward_started=forward_started,
                       progress={}, timing={"preparation": prepared.preparation_timing,
                                            "run_total_wall_seconds": time.perf_counter() - run_started}, context=context)
        raise
