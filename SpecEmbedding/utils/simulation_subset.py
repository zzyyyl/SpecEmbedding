"""Explicit MassSpecGym simulation=True subset binding for A24.

This module is deliberately separate from the v1.5 full-training preparation
path.  It binds the subset to the already audited full v1.5 inputs, keeps the
original split-local query indices, and never infers a new order from the
filtered rows.  The full source candidate and molecule inventories remain
read-only inputs; only the query rows are projected into the A24 profile.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import IDENTITY_POLICY
from SpecEmbedding.utils.retrieval_validation import load_validation_index
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex, load_training_candidates

PROFILE = "massspecgym_v15_simulation_true_a24"
PROFILE_SCHEMA_VERSION = 2
DATASET_VERSION = "1.5"
GRAPH_POLICY = "rdkit_sanitized"
FULL_COUNTS = {"train": 194119, "val": 19429, "test": 17556}
SIMULATION_COUNTS = {"train": 99341, "val": 9734, "test": 9954}
VAL_EXCLUSIONS = (7686, 7687, 7688, 8464, 8465, 8466)
REQUIRED_TSV_COLUMNS = (
    "identifier",
    "smiles",
    "inchikey",
    "fold",
    "simulation_challenge",
)

# This is the complete fixed A12 alignment recipe that the A24 profile is
# allowed to inherit.  Keeping it in the immutable profile makes a manifest
# self-describing and prevents a later runner from silently changing one leaf
# of the protocol while retaining the same profile name.
A24_PROTOCOL = {
    "candidate_type": "mass",
    "candidate_limit": 256,
    "candidate_forcing": False,
    "negative_count": 16,
    "candidate_loss_weight": 2.0,
    "loss": "cross_entropy",
    "batch_size": 128,
    "sampler": {"name": "mass_blocks", "mass_block_size": 32, "drop_last": False},
    "optimizer": {"name": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4},
    "stage1_epochs": 50,
    "stage2_epochs": 100,
    "cosine_t_max": 100,
    "patience": 5,
    "metric_for_best": "validation_top1_then_mrr",
    "selection": "validation_top1_then_mrr_with_A12_Pareto_thresholds",
    "validation_top_k": [1, 5, 10, 20],
    "seed": 42,
    "model_type": "gine",
    "graph_policy": GRAPH_POLICY,
    "initialization": "random_complete_double_tower",
    "augmentation": {
        "prob": 0.5,
        "removal_max": 0.2,
        "removal_intensity": 0.3,
        "rate_intensity": 0.15,
        "node_drop_rate": 0.1,
        "edge_mask_rate": 0.1,
    },
}


def _nested(mapping: dict[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        value = value[key]
    return value


def validate_a12_recipe(config: dict[str, Any], *, profile_runtime: bool = False) -> None:
    """Validate every A12 recipe field that A24 is allowed to inherit.

    ``profile_runtime`` permits only the deliberate A24 substitutions of the
    effective split counts and local validation exclusions.  Model,
    augmentation, sampler, optimizer, candidate, tokenizer, and parent
    binding fields remain byte-for-byte equivalent in their parsed YAML form.
    """

    expected_augmentation = {
        "prob": 0.5, "removal_max": 0.2, "removal_intensity": 0.3,
        "rate_intensity": 0.15, "node_drop_rate": 0.1, "edge_mask_rate": 0.1,
    }
    expected_model = {
        "spec_encoder": {
            "embedding_dim": 512, "n_head": 16, "n_layer": 4,
            "dim_feedward": 512, "dim_target": 512, "feedward_activation": "selu",
        },
        "mol_encoder": {
            "emb_dim": 128, "n_layers": 4, "dropout_rate": 0.2,
            "size_feature_dim": 32, "norm_type": "layernorm", "norm_eps": 1e-5,
            "graph_policy": GRAPH_POLICY,
        },
        "align": {"final_dim": 512, "dropout_rate": 0.2, "tau": 0.07},
    }
    expected_align = {
        "metric_for_best": "validation_top1_then_mrr", "batching": "mass_blocks",
        "mass_block_size": 32, "batch_size": 128, "epochs_stage1": 50,
        "epochs_stage2": 100, "graph_cache_size": 10000, "lr": 1e-4,
        "weight_decay": 1e-4, "patience": 5, "num_workers": 4,
        "candidate_supervision": {
            "enabled": True, "negative_count": 16, "loss_weight": 2.0,
            "pool_cache_size": 128, "graph_cache_size": 10000,
        },
    }
    checks = (
        ("augmentation", config.get("augmentation"), expected_augmentation),
        ("model", config.get("model"), expected_model),
        ("train.align", _nested(config, "train", "align"), expected_align),
        ("data.tokenizer", _nested(config, "data", "tokenizer"),
         {"max_len": 100, "show_progress_bar": True}),
    )
    for name, actual, expected in checks:
        if actual != expected:
            raise ValueError(f"A24 parent recipe changed in {name}: {actual!r}")
    if config.get("general", {}).get("seed") != A24_PROTOCOL["seed"]:
        raise ValueError("A24 requires the audited A12 random seed 42")
    expected_v15 = {"graph_policy": GRAPH_POLICY, "alignment_seed": 42}
    v15 = _nested(config, "fulltrain", "v15")
    if {key: v15.get(key) for key in expected_v15} != expected_v15:
        raise ValueError("A24 fulltrain parent binding fields changed")
    expected_fulltrain = {"candidate_types": ["mass"], "model_types": ["relative"], "seeds": [42]}
    if {key: config.get("fulltrain", {}).get(key) for key in expected_fulltrain} != expected_fulltrain:
        raise ValueError("A24 fulltrain candidate/model/seed binding fields changed")
    if config.get("data", {}).get("dataset_type") != "massspecgym":
        raise ValueError("A24 is pinned to MassSpecGym")
    expected_retrieval = {
        "spectrum_controls": {
            "permutation_seed": 42,
            "constant_mz": [100.0, 50.0],
            "constant_intensity": [2.0, 1.0],
        },
        "mol_batch_size": 1024,
        "spec_batch_size": 128,
        "num_workers": 4,
        "top_k": [1, 5, 10, 20],
    }
    if config.get("retrieval_validation") != expected_retrieval:
        raise ValueError("A24 retrieval selection/evaluator recipe changed")
    if profile_runtime:
        if (_nested(config, "fulltrain", "expected_counts") != {"train": 99341, "val": 9728, "test": 17556}
                or _nested(config, "fulltrain", "exclude_val_query_indices") != []):
            raise ValueError("A24 runtime split binding changed")
    else:
        if (_nested(config, "fulltrain", "expected_counts") != FULL_COUNTS
                or _nested(config, "fulltrain", "exclude_val_query_indices") != list(VAL_EXCLUSIONS)):
            raise ValueError("A12 fulltrain parent split binding changed")


def _construction_code_inventory() -> dict[str, dict[str, str]]:
    """Fingerprint code that determines source/query projection semantics."""

    module_root = Path(__file__).resolve().parent
    repo_root = module_root.parent.parent
    relative_paths = {
        "simulation_subset": module_root / "simulation_subset.py",
        "training_candidates": module_root / "training_candidates.py",
        "retrieval_validation": module_root / "retrieval_validation.py",
        "fulltrain": module_root / "fulltrain.py",
        "massspecgym_v15": module_root / "massspecgym_v15.py",
        "datasets_candidates": repo_root / "SpecEmbedding" / "data" / "datasets_candidates.py",
        "datasets_align": repo_root / "SpecEmbedding" / "data" / "datasets_align.py",
        "mass_batching": module_root / "mass_batching.py",
        "trainer_candidates": repo_root / "SpecEmbedding" / "trainer" / "trainer_candidates.py",
        "train_align": repo_root / "train_align.py",
        "simulation_runner": repo_root / "run_simulation_subset.py",
        "simulation_entry": repo_root / "train_align_simulation.py",
        "formal_alignment": module_root / "formal_alignment.py",
        "grouped_retrieval_formal": module_root / "grouped_retrieval_formal.py",
    }
    result = {}
    for name, path in relative_paths.items():
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"A24 construction dependency is missing: {path}")
        result[name] = {"path": str(path), "sha256": sha256_file(path)}
    return result


def _json_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _integer_array(values: Iterable[int], *, name: str) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.int64)
    if array.ndim != 1 or len(array) != len(set(array.tolist())) or (array < 0).any():
        raise ValueError(f"{name} must contain unique non-negative integers")
    if len(array) and not np.all(array[:-1] < array[1:]):
        raise ValueError(f"{name} must be sorted in strictly increasing order")
    array.setflags(write=False)
    return array


def _bool_flag(value: Any, *, field: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"{field} must be an explicit True/False value")


def _record_value(record: Any, field: str) -> Any:
    if hasattr(record, "get"):
        return record.get(field)
    raise TypeError(f"Processed record does not provide metadata field {field!r}")


def read_authoritative_tsv(path: str | Path) -> list[dict[str, str]]:
    """Read the pinned TSV without changing its row order or field spelling."""

    path = Path(path).resolve()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in REQUIRED_TSV_COLUMNS):
            raise ValueError("Authoritative MassSpecGym TSV is missing required binding columns")
        rows = [dict(row) for row in reader]
    if len(rows) != sum(FULL_COUNTS.values()):
        raise ValueError(f"Authoritative TSV row count differs from {sum(FULL_COUNTS.values())}")
    identifiers = [row["identifier"] for row in rows]
    if any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("Authoritative TSV identifiers must be non-empty and unique")
    return rows


def _tsv_by_split(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    result = {split: [] for split in FULL_COUNTS}
    for row in rows:
        fold = row.get("fold")
        if fold not in result:
            raise ValueError(f"Unexpected MassSpecGym fold: {fold!r}")
        result[fold].append(row)
    if {split: len(value) for split, value in result.items()} != FULL_COUNTS:
        raise ValueError("Authoritative TSV fold counts differ from the audited v1.5 counts")
    return result


def _bind_split_records(records: list[Any], rows: list[dict[str, str]], *, split: str) -> tuple[list[int], dict[str, Any]]:
    if len(records) != len(rows) or len(records) != FULL_COUNTS[split]:
        raise ValueError(f"Processed {split} count differs from the authoritative TSV")
    simulation = []
    seen = set()
    identity_pairs = hashlib.sha256()
    identity_mismatches = 0
    for raw_index, (record, row) in enumerate(zip(records, rows, strict=True)):
        observed = {field: _record_value(record, field) for field in ("identifier", "smiles", "inchikey", "fold")}
        expected = {field: row[field] for field in observed}
        if observed != expected:
            raise ValueError(f"Processed {split} row {raw_index} differs from authoritative query {row['identifier']}")
        if row["identifier"] in seen:
            raise ValueError(f"Duplicate processed identifier in {split}: {row['identifier']}")
        seen.add(row["identifier"])
        flag = _bool_flag(_record_value(record, "simulation_challenge"), field="simulation_challenge")
        if flag != _bool_flag(row["simulation_challenge"], field="simulation_challenge"):
            raise ValueError(f"Processed {split} simulation flag differs at raw index {raw_index}")
        derived_identity = _record_value(record, "identity_2d")
        if not isinstance(derived_identity, str) or not derived_identity:
            raise ValueError(f"Processed {split} row {raw_index} is missing its derived 2D identity")
        official_identity = row["inchikey"]
        identity_pairs.update((official_identity + "\t" + derived_identity + "\n").encode())
        identity_mismatches += int(official_identity != derived_identity)
        if flag:
            simulation.append(raw_index)
    if len(simulation) != SIMULATION_COUNTS[split]:
        raise ValueError(f"Processed {split} simulation=True count differs from the pinned profile")
    return simulation, {
        "official_field": "inchikey",
        "derived_field": "identity_2d",
        "records": len(records),
        "official_vs_derived_mismatches": identity_mismatches,
        "official_derived_pairs_sha256": identity_pairs.hexdigest(),
    }


def bind_processed_dataset(data_path: str | Path, source_tsv: str | Path) -> dict[str, Any]:
    """Bind every processed split to the authoritative TSV in CPU-only code."""

    data_path, source_tsv = Path(data_path).resolve(), Path(source_tsv).resolve()
    _read_audited_dataset_manifest(data_path)
    rows = _tsv_by_split(read_authoritative_tsv(source_tsv))
    processed: dict[str, list[Any]] = {}
    simulation_indices: dict[str, list[int]] = {}
    identity_binding: dict[str, dict[str, Any]] = {}
    for split in FULL_COUNTS:
        path = data_path / f"{split}.pkl"
        with path.open("rb") as handle:
            records = pickle.load(handle)
        if not isinstance(records, list):
            raise TypeError(f"Processed {split}.pkl must contain a list")
        processed[split] = records
        simulation_indices[split], identity_binding[split] = _bind_split_records(records, rows[split], split=split)
    if any(len(records) != FULL_COUNTS[split] for split, records in processed.items()):
        raise ValueError("Processed split count changed during source binding")
    return {
        "data_path": str(data_path),
        "source_tsv": str(source_tsv),
        "source_tsv_sha256": sha256_file(source_tsv),
        "processed": processed,
        "simulation_indices": simulation_indices,
        "identity_binding": identity_binding,
        "full_counts": dict(FULL_COUNTS),
        "simulation_counts": dict(SIMULATION_COUNTS),
    }


def profile_indices(binding: dict[str, Any], exclusions: Iterable[int] = VAL_EXCLUSIONS) -> dict[str, list[int]]:
    """Return sorted original split-local positions for the explicit A24 view."""

    exclusions_array = _integer_array(exclusions, name="validation exclusions")
    if exclusions_array.tolist() != list(VAL_EXCLUSIONS):
        raise ValueError("A24 inherits exactly the six audited validation exclusions")
    validation = set(binding["simulation_indices"]["val"])
    if not set(exclusions_array.tolist()).issubset(validation):
        raise ValueError("An inherited validation exclusion is outside simulation=True")
    result = {}
    for split in FULL_COUNTS:
        values = binding["simulation_indices"][split]
        if split == "val":
            values = [index for index in values if index not in set(exclusions_array.tolist())]
        result[split] = _integer_array(values, name=f"{split} raw query indices").tolist()
        expected = SIMULATION_COUNTS[split] - (len(exclusions_array) if split == "val" else 0)
        if len(result[split]) != expected:
            raise ValueError(f"A24 {split} count differs from the pinned profile")
    return result


def _read_audited_dataset_manifest(data_path: str | Path) -> dict[str, Any]:
    path = Path(data_path).resolve() / "dataset_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Audited v1.5 dataset manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("state") != "complete" or manifest.get("dataset_version") != DATASET_VERSION
            or manifest.get("graph_policy") != GRAPH_POLICY or manifest.get("identity_policy") != IDENTITY_POLICY):
        raise ValueError("Processed input is not the complete audited MassSpecGym v1.5 dataset")
    outputs = manifest.get("outputs")
    required = {f"{split}.pkl" for split in FULL_COUNTS} | {"candidates_mass.pkl"}
    if not isinstance(outputs, dict) or not required.issubset(outputs):
        raise ValueError("Audited dataset manifest lacks complete split/candidate outputs")
    for name in required:
        output = outputs[name]
        output_path = Path(data_path).resolve() / name
        if (not isinstance(output, dict) or output.get("sha256") != sha256_file(output_path)
                or output.get("path") not in (None, str(output_path))):
            raise ValueError(f"Audited dataset output changed: {output_path}")
    return manifest


def source_inventory(data_path: str | Path, source_tsv: str | Path, candidate_metadata: str | Path) -> dict[str, Any]:
    data_path, source_tsv, candidate_metadata = map(Path, (data_path, source_tsv, candidate_metadata))
    manifest_path = data_path / "dataset_manifest.json"
    _read_audited_dataset_manifest(data_path)
    inventory = {
        "source_tsv": {"path": str(source_tsv.resolve()), "sha256": sha256_file(source_tsv)},
        "dataset_manifest": {"path": str(manifest_path.resolve()), "sha256": sha256_file(manifest_path)},
        "candidate_metadata": {"path": str(candidate_metadata.resolve()), "sha256": sha256_file(candidate_metadata)},
        "processed": {
            split: {"path": str((data_path / f"{split}.pkl").resolve()),
                    "sha256": sha256_file(data_path / f"{split}.pkl"),
                    "records": FULL_COUNTS[split]}
            for split in FULL_COUNTS
        },
        "construction_code": _construction_code_inventory(),
    }
    return inventory


def _profile_identifiers(binding: dict[str, Any], indices: dict[str, list[int]]) -> dict[str, list[str]]:
    return {
        split: [str(_record_value(binding["processed"][split][index], "identifier"))
                for index in indices[split]]
        for split in FULL_COUNTS
    }


def _profile_identifier_hashes(identifiers: dict[str, list[str]]) -> dict[str, str]:
    return {split: _json_digest(values) for split, values in identifiers.items()}


def _assert_manifest_matches_binding(manifest: dict[str, Any], binding: dict[str, Any]) -> None:
    """Require the manifest to name the true simulation intersection and IDs."""

    expected_indices = profile_indices(binding)
    if manifest.get("raw_query_indices") != expected_indices:
        raise ValueError("A24 manifest raw query indices do not equal the true simulation intersection")
    identifiers = _profile_identifiers(binding, expected_indices)
    if manifest.get("raw_query_identifiers") != identifiers:
        raise ValueError("A24 manifest raw query identifiers do not match the authoritative source")
    if manifest.get("raw_query_identifier_sha256") != _profile_identifier_hashes(identifiers):
        raise ValueError("A24 manifest raw query identifier fingerprint is stale")


def make_profile_manifest(binding: dict[str, Any], *, source_tsv: str | Path,
                          data_path: str | Path, candidate_metadata: str | Path,
                          validation_index: str | Path, output_root: str | Path) -> dict[str, Any]:
    """Create a small immutable binding manifest; no model or candidate payload is copied."""

    source_tsv, data_path, candidate_metadata, validation_index = map(
        Path, (source_tsv, data_path, candidate_metadata, validation_index)
    )
    exclusions = list(VAL_EXCLUSIONS)
    indices = profile_indices(binding, exclusions)
    identifiers = _profile_identifiers(binding, indices)
    inventory = source_inventory(data_path, source_tsv, candidate_metadata)
    validation_index = validation_index.resolve()
    if not validation_index.is_file():
        raise FileNotFoundError(f"Full audited validation index not found: {validation_index}")
    manifest = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "state": "complete_simulation_subset_binding",
        "profile": PROFILE,
        "dataset_version": DATASET_VERSION,
        "graph_policy": GRAPH_POLICY,
        "identity_policy": IDENTITY_POLICY,
        "identity_binding": binding["identity_binding"],
        "source_inventory": inventory,
        "full_validation_index": {"path": str(validation_index), "sha256": sha256_file(validation_index)},
        "original_validation_exclusions": exclusions,
        "split_counts": dict(FULL_COUNTS),
        "simulation_counts": dict(SIMULATION_COUNTS),
        "eligible_counts": {"train": len(indices["train"]), "val": len(indices["val"]),
                            "test_simulation": len(indices["test"])},
        "raw_query_indices": indices,
        "raw_query_indices_sha256": {
            split: hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()
            for split, values in indices.items()
        },
        "raw_query_identifiers": identifiers,
        "raw_query_identifier_sha256": _profile_identifier_hashes(identifiers),
        "test_scope": {
            "primary_simulation_true_raw_query_count": len(indices["test"]),
            "full_official_test_raw_query_count": FULL_COUNTS["test"],
            "full_test_evaluator_required": True,
            "missing_ce_is_not_simulation_model_failure": True,
        },
        "output_root": str(Path(output_root).resolve()),
        "protocol": json.loads(json.dumps(A24_PROTOCOL)),
    }
    manifest["binding_sha256"] = _json_digest({
        key: value for key, value in manifest.items() if key != "binding_sha256"
    })
    return manifest


def validate_profile_manifest(manifest: dict[str, Any], *, require_sources: bool = True) -> dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != PROFILE_SCHEMA_VERSION:
        raise ValueError("Unsupported simulation subset manifest schema")
    if manifest.get("state") != "complete_simulation_subset_binding" or manifest.get("profile") != PROFILE:
        raise ValueError("Manifest is not the explicit A24 simulation profile")
    if manifest.get("dataset_version") != DATASET_VERSION or manifest.get("graph_policy") != GRAPH_POLICY:
        raise ValueError("Simulation profile dataset/graph policy changed")
    if manifest.get("identity_policy") != IDENTITY_POLICY:
        raise ValueError("Simulation profile identity policy changed")
    identity_binding = manifest.get("identity_binding")
    if (not isinstance(identity_binding, dict) or set(identity_binding) != set(FULL_COUNTS)
            or any(item.get("official_field") != "inchikey" or item.get("derived_field") != "identity_2d"
                   for item in identity_binding.values())):
        raise ValueError("Simulation profile must record official and derived identity bindings separately")
    if manifest.get("original_validation_exclusions") != list(VAL_EXCLUSIONS):
        raise ValueError("Simulation profile validation exclusions changed")
    if manifest.get("split_counts") != FULL_COUNTS or manifest.get("simulation_counts") != SIMULATION_COUNTS:
        raise ValueError("Simulation profile source counts changed")
    expected = {"train": 99341, "val": 9728, "test": 9954}
    if manifest.get("eligible_counts") != {"train": expected["train"], "val": expected["val"],
                                            "test_simulation": expected["test"]}:
        raise ValueError("Simulation profile eligible counts changed")
    indices = manifest.get("raw_query_indices")
    if set(indices or {}) != {"train", "val", "test"}:
        raise ValueError("Simulation profile raw query index inventory is incomplete")
    identifiers = manifest.get("raw_query_identifiers")
    if set(identifiers or {}) != {"train", "val", "test"}:
        raise ValueError("Simulation profile raw query identifier inventory is incomplete")
    identifier_hashes = manifest.get("raw_query_identifier_sha256")
    if set(identifier_hashes or {}) != {"train", "val", "test"}:
        raise ValueError("Simulation profile raw query identifier fingerprints are incomplete")
    for split, values in indices.items():
        _integer_array(values, name=f"{split} raw query indices")
        expected_length = expected[split]
        if len(values) != expected_length:
            raise ValueError(f"Simulation profile {split} raw query count changed")
        if values[-1] >= FULL_COUNTS[split]:
            raise ValueError(f"Simulation profile {split} raw query index is out of bounds")
        digest = hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()
        if manifest["raw_query_indices_sha256"].get(split) != digest:
            raise ValueError(f"Simulation profile {split} raw query index fingerprint changed")
        names = identifiers.get(split)
        if (not isinstance(names, list) or len(names) != expected_length
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"Simulation profile {split} raw query identifiers are invalid")
        if identifier_hashes.get(split) != _json_digest(names):
            raise ValueError(f"Simulation profile {split} raw query identifier fingerprint changed")
    expected_test_scope = {
        "primary_simulation_true_raw_query_count": 9954,
        "full_official_test_raw_query_count": 17556,
        "full_test_evaluator_required": True,
        "missing_ce_is_not_simulation_model_failure": True,
    }
    if manifest.get("test_scope") != expected_test_scope:
        raise ValueError("Simulation profile test scope changed")
    if manifest.get("protocol") != A24_PROTOCOL:
        raise ValueError("Simulation profile fixed training protocol changed")
    inventory = manifest.get("source_inventory")
    required_inventory = {"source_tsv", "dataset_manifest", "candidate_metadata", "processed", "construction_code"}
    if not isinstance(inventory, dict) or set(inventory) != required_inventory:
        raise ValueError("Simulation profile source inventory schema changed")

    def _source_entry(entry: Any, name: str) -> None:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError(f"Simulation profile source entry is incomplete: {name}")
        if (not isinstance(entry["path"], str) or not Path(entry["path"]).is_absolute()
                or not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64
                or set(entry["sha256"]) - set("0123456789abcdef")):
            raise ValueError(f"Simulation profile source entry is malformed: {name}")

    for name in ("source_tsv", "dataset_manifest", "candidate_metadata"):
        _source_entry(inventory[name], name)
    processed = inventory["processed"]
    if set(processed) != set(FULL_COUNTS):
        raise ValueError("Simulation profile processed source inventory is incomplete")
    for split, entry in processed.items():
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "records"}:
            raise ValueError(f"Simulation profile processed source entry is incomplete: {split}")
        _source_entry({key: entry[key] for key in ("path", "sha256")}, f"processed.{split}")
        if entry["records"] != FULL_COUNTS[split]:
            raise ValueError(f"Simulation profile processed source count changed: {split}")
    construction_code = inventory["construction_code"]
    expected_code_names = {
        "simulation_subset", "training_candidates", "retrieval_validation", "fulltrain",
        "massspecgym_v15", "datasets_candidates", "datasets_align", "mass_batching",
        "trainer_candidates", "train_align", "simulation_runner", "simulation_entry",
        "formal_alignment", "grouped_retrieval_formal",
    }
    if set(construction_code) != expected_code_names:
        raise ValueError("Simulation profile construction source inventory is incomplete")
    for name, entry in construction_code.items():
        _source_entry(entry, f"construction_code.{name}")
    full_validation = manifest.get("full_validation_index")
    if not isinstance(full_validation, dict) or set(full_validation) != {"path", "sha256"}:
        raise ValueError("Simulation profile full validation source entry is incomplete")
    _source_entry(full_validation, "full_validation_index")
    expected_binding = _json_digest({key: value for key, value in manifest.items() if key != "binding_sha256"})
    if manifest.get("binding_sha256") != expected_binding:
        raise ValueError("Simulation profile binding fingerprint is stale")
    if require_sources:
        for item in inventory.values():
            if isinstance(item, dict) and "path" in item:
                path = Path(item["path"])
                if not path.is_file() or sha256_file(path) != item["sha256"]:
                    raise ValueError(f"Simulation profile source changed: {path}")
        for item in inventory.get("processed", {}).values():
            path = Path(item["path"])
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise ValueError(f"Simulation profile processed source changed: {path}")
        index_path = Path(manifest["full_validation_index"]["path"])
        if not index_path.is_file() or sha256_file(index_path) != manifest["full_validation_index"]["sha256"]:
            raise ValueError("Simulation profile full validation index changed")
        for item in inventory["construction_code"].values():
            path = Path(item["path"])
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise ValueError(f"Simulation profile construction code changed: {path}")
    return manifest


def write_profile_manifest(path: str | Path, manifest: dict[str, Any]) -> str:
    path = Path(path)
    validate_profile_manifest(manifest, require_sources=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise FileExistsError(f"Refusing to reuse a changed profile manifest: {path}")
        return sha256_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return sha256_file(path)


def load_profile_records(manifest: dict[str, Any], *, verify_binding: bool = True) -> dict[str, Any]:
    validate_profile_manifest(manifest, require_sources=verify_binding)
    source_tsv = Path(manifest["source_inventory"]["source_tsv"]["path"])
    data_path = Path(manifest["source_inventory"]["processed"]["train"]["path"]).parent
    binding = bind_processed_dataset(data_path, source_tsv)
    _assert_manifest_matches_binding(manifest, binding)
    indices = manifest["raw_query_indices"]
    result = {split: [binding["processed"][split][index] for index in indices[split]] for split in ("train", "val", "test")}
    result["raw_query_indices"] = {split: list(indices[split]) for split in indices}
    result["binding"] = binding
    return result


def classify_simulation_records(records: list[Any], raw_query_indices: list[int], tokenizer) -> dict[str, Any]:
    if len(records) != len(raw_query_indices):
        raise ValueError("Simulation records and original raw query indices differ")
    sequences = tokenizer.tokenize_sequence(records)
    if len(sequences) != len(records):
        raise ValueError("Simulation tokenization dropped a query")
    data: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record, sequence, raw_index in zip(records, sequences, raw_query_indices, strict=True):
        identity = _record_value(record, "identity_2d")
        if not identity:
            raise ValueError("Simulation record is missing the audited 2D identity")
        token = dict(sequence)
        token["raw_query_index"] = int(raw_index)
        token["identifier"] = _record_value(record, "identifier")
        data[identity].append(token)
    return {"data": dict(data), "keys": sorted(data), "count": len(records),
            "raw_query_indices": list(raw_query_indices)}


def _subset_metadata(metadata: dict[str, Any], raw_indices: np.ndarray) -> dict[str, Any]:
    result = dict(metadata)
    # ``query_target_rows`` is query-axis data.  Candidate matrices are keyed
    # by the complete target-row inventory and must remain intact; slicing them
    # with raw query IDs silently corrupts the source pool when the target and
    # query populations have different sizes.
    result["query_target_rows"] = np.asarray(metadata["query_target_rows"])[raw_indices].copy()
    result["raw_query_indices"] = raw_indices.copy()
    return result


def load_simulation_training_candidates(manifest: dict[str, Any], settings: dict[str, Any], *, pool_cache_size: int):
    """Verify the full candidate source, then project only simulation=True train rows."""

    validate_profile_manifest(manifest, require_sources=True)
    data_path = Path(manifest["source_inventory"]["processed"]["train"]["path"]).parent
    metadata_path = Path(manifest["source_inventory"]["candidate_metadata"]["path"])
    binding = bind_processed_dataset(data_path, manifest["source_inventory"]["source_tsv"]["path"])
    _assert_manifest_matches_binding(manifest, binding)
    full_manifest = json.loads((data_path / "dataset_manifest.json").read_text(encoding="utf-8"))
    expected_full = dict(FULL_COUNTS)
    full_index = load_training_candidates(metadata_path, data_path, expected_full, list(VAL_EXCLUSIONS),
                                          pool_cache_size=pool_cache_size)
    selected = _integer_array(manifest["raw_query_indices"]["train"], name="train raw query indices")
    if not np.array_equal(full_index.metadata["raw_query_indices"], np.arange(FULL_COUNTS["train"], dtype=np.int64)):
        raise ValueError("Full candidate input raw query order is not the audited complete order")
    metadata = _subset_metadata(full_index.metadata, selected)
    provenance = {
        **full_index.provenance,
        "simulation_subset_profile": PROFILE,
        "simulation_subset_manifest_sha256": manifest["binding_sha256"],
        "full_dataset_manifest_sha256": full_index.provenance["dataset_manifest_sha256"],
        "source_raw_query_indices_sha256": manifest["raw_query_indices_sha256"]["train"],
        "source_query_count": FULL_COUNTS["train"],
        "subset_query_count": len(selected),
    }
    index = TrainingCandidateIndex(metadata, provenance, pool_cache_size=pool_cache_size)
    grouped_order = np.argsort(
        np.asarray([metadata["target_identity_2d"][row] for row in metadata["query_target_rows"]]),
        kind="stable",
    )
    grouped_raw = selected[grouped_order]
    receipt = {
        "schema_version": 1,
        "state": "verified_simulation_training_candidates",
        "profile": PROFILE,
        "settings": json.loads(json.dumps(settings)),
        "provenance": index.provenance,
        "dataset_to_raw_query_sha256": hashlib.sha256(grouped_raw.astype("<i8").tobytes()).hexdigest(),
        "source_raw_query_indices": selected.tolist(),
        "full_source_candidate_input": {
            "path": str(metadata_path.resolve()),
            "sha256": sha256_file(metadata_path),
            "dataset_manifest_sha256": full_manifest.get("outputs") and sha256_file(data_path / "dataset_manifest.json"),
        },
    }
    if receipt["provenance"] != index.provenance:
        raise ValueError("Simulation candidate receipt lost its source provenance")
    return index, receipt


def make_simulation_validation_index(manifest: dict[str, Any], data_path: str | Path,
                                     tokenizer_config: dict[str, Any]) -> dict[str, Any]:
    """Project the audited full validation index while retaining its molecule order."""

    validate_profile_manifest(manifest, require_sources=True)
    binding = bind_processed_dataset(data_path, manifest["source_inventory"]["source_tsv"]["path"])
    _assert_manifest_matches_binding(manifest, binding)
    full_path = Path(manifest["full_validation_index"]["path"])
    full_data = Path(data_path)
    full_index = load_validation_index(full_path, full_data, dict(FULL_COUNTS), list(VAL_EXCLUSIONS), tokenizer_config)
    selected = _integer_array(manifest["raw_query_indices"]["val"], name="val raw query indices")
    row_for_raw = {int(raw): position for position, raw in enumerate(full_index["raw_query_indices"])}
    if any(int(raw) not in row_for_raw for raw in selected):
        raise ValueError("Simulation validation index contains an excluded or out-of-range raw query")
    positions = np.asarray([row_for_raw[int(raw)] for raw in selected], dtype=np.int64)
    result = dict(full_index)
    result["sequences"] = [full_index["sequences"][int(position)] for position in positions]
    for name in ("candidate_indices", "source_positions", "positive_mask"):
        result[name] = full_index[name][torch.from_numpy(positions)]
    if "query_metadata" in full_index:
        result["query_metadata"] = [full_index["query_metadata"][int(position)] for position in positions]
    result["raw_query_indices"] = selected.tolist()
    result["source_query_count"] = FULL_COUNTS["val"]
    result["excluded_query_indices"] = list(VAL_EXCLUSIONS)
    result["simulation_subset"] = {
        "profile": PROFILE,
        "manifest_binding_sha256": manifest["binding_sha256"],
        "source_full_validation_index_sha256": sha256_file(full_path),
        "raw_query_indices_sha256": manifest["raw_query_indices_sha256"]["val"],
        "original_exclusions": list(VAL_EXCLUSIONS),
    }
    return result


def write_simulation_validation_index(path: str | Path, index: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    path = Path(path)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing existing simulation validation index: {path}")
    validate_profile_manifest(manifest, require_sources=True)
    if index.get("simulation_subset", {}).get("manifest_binding_sha256") != manifest["binding_sha256"]:
        raise ValueError("Simulation validation index is bound to a different profile manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        torch.save(index, handle)
    receipt = {
        "state": "complete_simulation_validation_index",
        "profile": PROFILE,
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "queries": len(index["sequences"]),
        "raw_query_indices_sha256": manifest["raw_query_indices_sha256"]["val"],
        "manifest_binding_sha256": manifest["binding_sha256"],
        "source_full_validation_index_sha256": manifest["full_validation_index"]["sha256"],
        "original_validation_exclusions": list(VAL_EXCLUSIONS),
        "test_used_for_selection": False,
    }
    with path.with_suffix(".json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return receipt


def load_simulation_validation_index(path: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    path = Path(path)
    validate_profile_manifest(manifest, require_sources=True)
    receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if receipt.get("state") != "complete_simulation_validation_index" or receipt.get("sha256") != sha256_file(path):
        raise ValueError("Simulation validation index receipt is stale")
    if receipt.get("manifest_binding_sha256") != manifest["binding_sha256"]:
        raise ValueError("Simulation validation index manifest binding changed")
    index = torch.load(path, map_location="cpu", weights_only=False)
    if (index.get("simulation_subset", {}).get("manifest_binding_sha256") != manifest["binding_sha256"]
            or index.get("raw_query_indices") != manifest["raw_query_indices"]["val"]
            or len(index.get("sequences", [])) != 9728
            or index.get("excluded_query_indices") != list(VAL_EXCLUSIONS)):
        raise ValueError("Simulation validation index does not preserve the original query scope")
    return index


__all__ = [
    "A24_PROTOCOL",
    "DATASET_VERSION",
    "FULL_COUNTS",
    "GRAPH_POLICY",
    "IDENTITY_POLICY",
    "PROFILE",
    "PROFILE_SCHEMA_VERSION",
    "SIMULATION_COUNTS",
    "VAL_EXCLUSIONS",
    "bind_processed_dataset",
    "classify_simulation_records",
    "load_profile_records",
    "load_simulation_training_candidates",
    "load_simulation_validation_index",
    "make_profile_manifest",
    "make_simulation_validation_index",
    "profile_indices",
    "read_authoritative_tsv",
    "validate_profile_manifest",
    "validate_a12_recipe",
    "write_profile_manifest",
    "write_simulation_validation_index",
]
