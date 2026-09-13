"""Fresh validation of the original A12 alignment on the A24 query view.

The A24 training profile changes the training/validation scope, but its
validation checkpoint is evaluated against the original A12 model contract.
This module projects the audited 9,728-query profile index, loads the selected
parent checkpoint through the formal loader with the original 194,119/19,423
counts and six exclusions, and then uses the existing retrieval validator to
encode molecules and spectra afresh.

The public runner is deliberately strict about CUDA.  Tests may inject a
small index, model loader, and validator and opt into CPU execution without
weakening the production CLI guards.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import torch
import yaml

from SpecEmbedding.utils.formal_alignment import formal_model_type, load_formal_alignment
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import IDENTITY_POLICY
from SpecEmbedding.utils.optimization_audit import audit_snapshot
from SpecEmbedding.utils.retrieval_validation import (
    PROTOCOL,
    AlignmentRetrievalValidator,
    load_validation_graph_cache,
)
from SpecEmbedding.utils.simulation_subset import (
    FULL_COUNTS,
    PROFILE,
    VAL_EXCLUSIONS,
    load_simulation_validation_index,
    validate_a12_recipe,
    validate_profile_manifest,
)

PARENT_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
PARENT_EXPECTED_COUNTS = {"train": 194119, "val": 19423}
PARENT_EXCLUSIONS = list(VAL_EXCLUSIONS)
SUBSET_VALIDATION_COUNT = 9728
FULL_TEST_COUNT = 17556


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    _require(path.is_file(), f"Missing JSON input: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"JSON input must be an object: {path}")
    return value


def _sha(path: str | Path) -> str:
    path = Path(path).resolve()
    _require(path.is_file(), f"Missing input: {path}")
    return sha256_file(path)


def _json_sha(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _raw_index_sha(values: list[int]) -> str:
    tensor = torch.tensor(values, dtype=torch.int64).numpy().astype("<i8", copy=False)
    return hashlib.sha256(tensor.tobytes()).hexdigest()


def _validate_settings(settings: dict[str, Any]) -> dict[str, Any]:
    required = {"mol_batch_size", "spec_batch_size", "num_workers", "top_k"}
    _require(isinstance(settings, dict) and required <= set(settings),
             "retrieval_validation settings are incomplete")
    for key in ("mol_batch_size", "spec_batch_size", "num_workers"):
        _require(type(settings[key]) is int and settings[key] > 0,
                 f"retrieval_validation.{key} must be a positive integer")
    _require(settings["top_k"] == [1, 5, 10, 20],
             "retrieval_validation.top_k differs from the fixed A12 evaluator")
    return copy.deepcopy(settings)


def load_runtime_settings(path: str | Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Load and fingerprint the runtime's retrieval settings without globals."""

    path = Path(path).resolve()
    _require(path.is_file(), f"Missing runtime config: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, dict), f"Runtime config must be a mapping: {path}")
    simulation = payload.get("simulation_subset")
    if simulation is None:
        validate_a12_recipe(payload)
    else:
        _require(simulation.get("enabled") is True
                 and simulation.get("profile") == PROFILE
                 and simulation.get("formal_profile") is True
                 and simulation.get("formal_fulltrain") is False
                 and simulation.get("training_scope") == "simulation_true_eligible_subset"
                 and simulation.get("full_test_count") == FULL_TEST_COUNT
                 and simulation.get("primary_test_simulation_true_count") == 9954,
                 "Runtime config is not explicitly bound to the A24 simulation profile")
        _require(isinstance(simulation.get("manifest"), str),
                 "Runtime config is missing its A24 profile manifest path")
        validate_a12_recipe(payload, profile_runtime=True)
    settings = _validate_settings(payload.get("retrieval_validation"))
    receipt = {"path": str(path), "sha256": _sha(path)}
    if simulation is not None:
        receipt["profile_manifest"] = str(Path(simulation["manifest"]).resolve())
    return settings, receipt


def _validate_subset_index(index: dict[str, Any], manifest: dict[str, Any], *,
                           expected_query_count: int = SUBSET_VALIDATION_COUNT,
                           expected_source_count: int = FULL_COUNTS["val"],
                           expected_exclusions: list[int] | None = None) -> None:
    """Validate the profile projection while retaining the source query identity.

    The defaults are the production A24 contract.  The explicit arguments are
    used only by injected CPU fixtures, so those fixtures exercise this same
    binding code without manufacturing a 9,728-row tensor.
    """
    if expected_exclusions is None:
        expected_exclusions = PARENT_EXCLUSIONS
    _require(index.get("schema_version") == 1
             and index.get("protocol") == PROTOCOL
             and index.get("identity_policy") == IDENTITY_POLICY
             and index.get("graph_policy") == "rdkit_sanitized",
             "A24 validation index protocol or identity policy changed")
    _require(index.get("dataset_manifest_sha256") == manifest["source_inventory"]["dataset_manifest"]["sha256"],
             "A24 validation index uses a different dataset manifest")
    expected_ids = list(manifest["raw_query_indices"]["val"])
    _require(index.get("raw_query_indices") == expected_ids,
             "A24 validation index changed the original validation query IDs")
    _require(len(index.get("sequences", [])) == expected_query_count
             and len(expected_ids) == expected_query_count,
             f"A24 validation index must contain exactly {expected_query_count} queries")
    _require(index.get("source_query_count") == expected_source_count,
             "A24 validation index lost the original 19,429-row validation source")
    _require(index.get("excluded_query_indices") == expected_exclusions,
             "A24 validation index lost the six original validation exclusions")
    subset = index.get("simulation_subset")
    _require(isinstance(subset, dict)
             and subset.get("profile") == PROFILE
             and subset.get("manifest_binding_sha256") == manifest["binding_sha256"]
             and subset.get("original_exclusions") == expected_exclusions,
             "A24 validation index profile binding changed")
    _require(index.get("tokenizer_config") is not None,
             "A24 validation index has no tokenizer protocol")
    _require(isinstance(index.get("mol_smiles"), list)
             and isinstance(index.get("mol_identity_2d"), list)
             and len(index["mol_smiles"]) == len(index["mol_identity_2d"]),
             "A24 validation molecule inventory is incomplete")
    candidates = index.get("candidate_indices")
    labels = index.get("positive_mask")
    _require(isinstance(candidates, torch.Tensor) and isinstance(labels, torch.Tensor)
             and candidates.dtype == torch.int64 and labels.dtype == torch.bool
             and candidates.shape == labels.shape and candidates.shape[0] == expected_query_count
             and candidates.shape[1] <= 256,
             "A24 validation candidate/positive arrays are malformed")
    if candidates.numel():
        _require(candidates.min().item() >= -1
                 and candidates.max().item() < len(index.get("mol_smiles", []))
                 and not bool((labels & (candidates < 0)).any()),
                 "A24 validation candidate/positive arrays contain invalid entries")
    else:
        _require(not bool(labels.any()),
                 "A24 validation candidate/positive arrays contain invalid entries")


def _load_full_validation_index(inputs: dict[str, Any]) -> dict[str, Any]:
    """Load the original full eligible index used by the profile projection."""

    path = Path(inputs["full_validation_index_path"])
    before = _sha(path)
    index = torch.load(path, map_location="cpu", weights_only=False)
    _require(isinstance(index, dict), "Full validation index must be a mapping")
    _require(_sha(path) == before == inputs["full_validation_index_sha256"],
             "Full validation index changed during loading")
    expected_ids = [value for value in range(FULL_COUNTS["val"]) if value not in PARENT_EXCLUSIONS]
    _require(index.get("schema_version") == 1
             and index.get("protocol") == PROTOCOL
             and index.get("identity_policy") == IDENTITY_POLICY
             and index.get("graph_policy") == "rdkit_sanitized"
             and index.get("raw_query_indices") == expected_ids
             and len(index.get("sequences", [])) == PARENT_EXPECTED_COUNTS["val"],
             "Full validation index is not the original A12 eligible view")
    _require(index.get("dataset_manifest_sha256") == inputs["index"]["dataset_manifest_sha256"],
             "Full validation index uses a different dataset manifest")
    _require(index.get("dataset_outputs") == inputs["index"].get("dataset_outputs"),
             "Full validation index uses different dataset outputs")
    _require(index.get("tokenizer_config") == inputs["index"]["tokenizer_config"],
             "Full validation index tokenizer differs from the A24 projection")
    _require(index.get("mol_smiles") == inputs["index"].get("mol_smiles")
             and index.get("mol_identity_2d") == inputs["index"].get("mol_identity_2d"),
             "A24 projection changed the complete validation molecule inventory")
    return index


def load_simulation_validation_inputs(profile_manifest: str | Path,
                                      validation_index: str | Path | None = None) -> dict[str, Any]:
    """Load the profile and its immutable 9,728-query validation projection."""

    profile_path = Path(profile_manifest).resolve()
    profile_sha = _sha(profile_path)
    manifest = _read_json(profile_path)
    validate_profile_manifest(manifest, require_sources=True)
    index_path = (Path(validation_index).resolve() if validation_index is not None
                  else Path(manifest["output_root"]).resolve() / "validation" / "simulation_val.pt")
    _require(index_path.is_file(), f"Missing A24 validation index: {index_path}")
    index_sha = _sha(index_path)
    index = load_simulation_validation_index(index_path, manifest)
    _validate_subset_index(index, manifest)
    _require(_sha(index_path) == index_sha and _sha(profile_path) == profile_sha,
             "A24 profile or validation index changed during loading")
    full_entry = manifest["full_validation_index"]
    full_path = Path(full_entry["path"]).resolve()
    _require(_sha(full_path) == full_entry["sha256"], "Full validation index source fingerprint changed")
    return {
        "manifest": manifest,
        "profile_path": str(profile_path),
        "profile_sha256": profile_sha,
        "index": index,
        "index_path": str(index_path),
        "index_sha256": index_sha,
        "index_receipt_path": str(index_path.with_suffix(".json")),
        "index_receipt_sha256": _sha(index_path.with_suffix(".json")),
        "full_validation_index_path": str(full_path),
        "full_validation_index_sha256": full_entry["sha256"],
    }


def _validate_unconditioned_gine(model_config: dict[str, Any]) -> None:
    _require(isinstance(model_config, dict) and model_config.get("type", "gine") == "gine",
             "Fresh A12 validation only supports the original GINE parent")
    _require(set(model_config) <= {"type", "spec_encoder", "mol_encoder", "align"},
             "Fresh A12 validation rejects conditioned or auxiliary parent models")
    _require("adduct_conditioning" not in model_config.get("spec_encoder", {}),
             "Fresh A12 validation rejects adduct-conditioned parent models")
    _require(formal_model_type(model_config) == "gine",
             "Fresh A12 validation only supports the original GINE parent")


def validate_parent_selection(checkpoint: str | Path, inputs: dict[str, Any], settings: dict[str, Any],
                              *, expected_checkpoint_sha256: str = PARENT_CHECKPOINT_SHA256) -> dict[str, Any]:
    """Validate the unmodified A12 selection against the profile's source protocol."""

    checkpoint = Path(checkpoint).resolve()
    selection_path = checkpoint.parent / "alignment_selection.json"
    checkpoint_sha = _sha(checkpoint)
    _require(checkpoint_sha == expected_checkpoint_sha256,
             "A12 checkpoint SHA-256 differs from the registered parent")
    selection = _read_json(selection_path)
    audit = selection.get("fulltrain_audit")
    _require(selection.get("checkpoint_sha256") == checkpoint_sha,
             "A12 selection checkpoint fingerprint is stale")
    _require(selection.get("seed") == 42 and selection.get("graph_policy") == "rdkit_sanitized",
             "A12 selection seed or graph policy changed")
    _require(isinstance(audit, dict)
             and audit.get("formal_fulltrain") is True
             and audit.get("formal_profile") is not True,
             "A12 selection is not the legacy full-training parent")
    _require(audit.get("dataset_version") == "1.5"
             and audit.get("expected_epoch_counts") == PARENT_EXPECTED_COUNTS
             and selection.get("exclude_val_query_indices") == PARENT_EXCLUSIONS,
             "A12 selection counts or exclusions changed")
    source_manifest = inputs["manifest"]["source_inventory"]["dataset_manifest"]
    _require(audit.get("dataset_manifest_sha256") == source_manifest["sha256"]
             == inputs["index"]["dataset_manifest_sha256"],
             "A12 selection and A24 profile use different dataset manifests")
    _require(audit.get("input_outputs") == inputs["index"].get("dataset_outputs"),
             "A12 selection uses different dataset outputs")
    snapshot = selection.get("config_snapshot")
    _require(isinstance(snapshot, dict)
             and snapshot.get("model") == selection.get("model_config")
             and snapshot.get("data", {}).get("tokenizer") == inputs["index"].get("tokenizer_config"),
             "A12 selection tokenizer/model snapshot differs from the profile inputs")
    _validate_unconditioned_gine(selection.get("model_config"))
    snapshot_settings = snapshot.get("retrieval_validation")
    if snapshot_settings is not None:
        _require(_validate_settings(snapshot_settings) == settings,
                 "A12 selection retrieval settings differ from the supplied runtime config")
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "selection": str(selection_path),
        "selection_sha256": _sha(selection_path),
        "selection_payload": selection,
        "dataset_manifest_sha256": source_manifest["sha256"],
        "dataset_outputs": copy.deepcopy(inputs["index"]["dataset_outputs"]),
        "tokenizer_config": copy.deepcopy(inputs["index"]["tokenizer_config"]),
        "expected_counts": dict(PARENT_EXPECTED_COUNTS),
        "exclude_val_query_indices": list(PARENT_EXCLUSIONS),
        "retrieval_validation": copy.deepcopy(settings),
        "model_type": "gine",
    }


def _validate_device(device: str | torch.device, *, allow_cpu: bool) -> torch.device:
    requested = torch.device(device)
    if allow_cpu:
        _require(requested.type == "cpu", "Synthetic validation injection only permits CPU")
        return requested
    _require(os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") == "1",
             "Fresh A12 validation requires SPECEMBEDDING_REQUIRE_CUDA=1")
    _require(requested.type == "cuda" and requested.index is not None,
             "Fresh A12 validation requires an explicit cuda:N device")
    expected = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_DEVICE")
    _require(expected is not None,
             "Fresh A12 validation requires SPECEMBEDDING_EXPECTED_CUDA_DEVICE")
    _require(str(requested) == expected,
             f"Fresh A12 validation device differs from the runner binding: expected {expected}")
    _require(torch.cuda.is_available(), "Fresh A12 validation requires an available CUDA device")
    return requested


def _source_provenance() -> dict[str, Any]:
    from SpecEmbedding.utils.grouped_retrieval_formal import formal_source_provenance

    result = formal_source_provenance()
    own = {}
    repo_root = Path(__file__).resolve().parents[2]
    for path in (Path(__file__), repo_root / "simulation_validation.py"):
        _require(path.is_file(), f"Simulation validation source is missing: {path}")
        own[str(path.resolve())] = _sha(path)
    result["simulation_validation_source_sha256"] = own
    return result


def _graph_cache_source(graph_cache: Any, full_index: dict[str, Any], full_index_sha256: str) -> dict[str, Any] | None:
    if graph_cache is None:
        return None
    return {
        "read_only": True,
        "directory": str(graph_cache.root),
        "manifest_sha256": _sha(graph_cache.root / "manifest.json"),
        "audit_sha256": _sha(graph_cache.root / "audit.json"),
        "full_validation_index_sha256": full_index_sha256,
        "molecule_inventory_sha256": _json_sha(full_index["mol_smiles"]),
        "molecule_identity_2d_sha256": _json_sha(full_index["mol_identity_2d"]),
        "molecule_count": len(full_index["mol_smiles"]),
    }


def _binding_signature(inputs: dict[str, Any], runtime_receipt: dict[str, str], parent: dict[str, Any],
                       source: dict[str, Any], graph_source: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "profile": {"path": inputs["profile_path"], "sha256": _sha(inputs["profile_path"])},
        "validation_index": {"path": inputs["index_path"], "sha256": _sha(inputs["index_path"])},
        "validation_index_receipt": {"path": inputs["index_receipt_path"], "sha256": _sha(inputs["index_receipt_path"])},
        "full_validation_index": {"path": inputs["full_validation_index_path"],
                                  "sha256": _sha(inputs["full_validation_index_path"])},
        "checkpoint": {"path": parent["checkpoint"], "sha256": _sha(parent["checkpoint"])},
        "selection": {"path": parent["selection"], "sha256": _sha(parent["selection"])},
        "runtime_config": dict(runtime_receipt),
        "source": copy.deepcopy(source),
        "graph_cache": copy.deepcopy(graph_source),
    }


def _write_json_exclusive(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def run_simulation_validation(checkpoint: str | Path, profile_manifest: str | Path,
                              runtime_config: str | Path, output: str | Path, *,
                              device: str | torch.device,
                              validation_index: str | Path | None = None,
                              graph_cache: str | Path | None = None,
                              expected_checkpoint_sha256: str = PARENT_CHECKPOINT_SHA256,
                              allow_cpu: bool = False,
                              input_loader: Callable[..., dict[str, Any]] | None = None,
                              settings_loader: Callable[..., tuple[dict[str, Any], dict[str, str]]] | None = None,
                              model_loader: Callable[..., Any] | None = None,
                              validator_factory: Callable[..., Any] | None = None,
                              source_provenance: Callable[[], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run one fresh validation pass and write the immutable baseline artifacts."""

    input_loader = load_simulation_validation_inputs if input_loader is None else input_loader
    settings_loader = load_runtime_settings if settings_loader is None else settings_loader
    model_loader = load_formal_alignment if model_loader is None else model_loader
    validator_factory = AlignmentRetrievalValidator if validator_factory is None else validator_factory
    source_provenance = _source_provenance if source_provenance is None else source_provenance
    checkpoint = Path(checkpoint).resolve()
    profile_manifest = Path(profile_manifest).resolve()
    runtime_config = Path(runtime_config).resolve()
    output = Path(output).resolve()
    _require(not output.exists(), f"Refusing existing validation output: {output}")
    inputs = input_loader(profile_manifest, validation_index)
    settings, runtime_receipt = settings_loader(runtime_config)
    _require(isinstance(inputs, dict), "Simulation validation inputs must be a mapping")
    synthetic_inputs = bool(inputs.get("_synthetic_test")) or input_loader is not load_simulation_validation_inputs
    _validate_subset_index(
        inputs["index"], inputs["manifest"],
        expected_query_count=(len(inputs["index"]["raw_query_indices"])
                              if synthetic_inputs else SUBSET_VALIDATION_COUNT),
        expected_source_count=(inputs.get("_expected_source_query_count", FULL_COUNTS["val"])),
        expected_exclusions=(inputs.get("_expected_exclusions", PARENT_EXCLUSIONS)),
    )
    settings = _validate_settings(settings)
    if "profile_manifest" in runtime_receipt:
        _require(runtime_receipt["profile_manifest"] == str(profile_manifest),
                 "Runtime config is bound to a different A24 profile manifest")
    parent = validate_parent_selection(checkpoint, inputs, settings,
                                       expected_checkpoint_sha256=expected_checkpoint_sha256)
    selected_payload = parent["selection_payload"]
    requested_device = _validate_device(device, allow_cpu=allow_cpu)
    source_before = source_provenance()

    full_index = None
    graph_object = None
    graph_receipt = None
    graph_source = None
    if not synthetic_inputs:
        # Even a fresh-graph run must prove that the projected profile kept the
        # complete original molecule inventory and tokenizer protocol.
        full_index = _load_full_validation_index(inputs)
    if graph_cache is not None:
        if full_index is None:
            full_index = _load_full_validation_index(inputs)
        graph_object, graph_receipt = load_validation_graph_cache(
            inputs["full_validation_index_path"], full_index, Path(graph_cache).resolve())
        declared_graph = selected_payload.get("validation_graph_cache")
        _require(isinstance(declared_graph, dict) and graph_receipt == declared_graph,
                 "Validation graph cache differs from the selected A12 inputs")
        graph_source = _graph_cache_source(graph_object, full_index, inputs["full_validation_index_sha256"])
    else:
        _require(selected_payload.get("validation_graph_cache") is None,
                 "Selected A12 inputs require the registered read-only graph cache")

    model, selected, model_receipt = model_loader(
        checkpoint, requested_device,
        dataset_outputs=parent["dataset_outputs"],
        dataset_manifest_sha256=parent["dataset_manifest_sha256"],
        tokenizer_config=parent["tokenizer_config"],
        expected_counts=parent["expected_counts"],
        exclusions=parent["exclude_val_query_indices"],
    )
    _require(selected == selected_payload, "A12 selection changed while loading the checkpoint")
    _require(model_receipt["model_type"] == "gine"
             and model_receipt["expected_epoch_counts"] == PARENT_EXPECTED_COUNTS
             and model_receipt["exclude_val_query_indices"] == PARENT_EXCLUSIONS,
             "Formal loader returned a non-A12 parent receipt")

    output.mkdir(parents=True, exist_ok=False)
    validator_settings = SimpleNamespace(**settings)
    validator = validator_factory(inputs["index"], validator_settings, output, graph_cache=graph_object)
    metrics = validator(model, requested_device, 0, "baseline")
    snapshot_path = output / "baseline_epoch000.pt"
    _require(snapshot_path.is_file(), "Validation did not write baseline_epoch000.pt")
    snapshot_metrics = audit_snapshot(
        snapshot_path, inputs["index"],
        expected_graph_cache=validator.graph_cache_fingerprint,
    )
    for key, value in snapshot_metrics.items():
        _require(key in metrics and abs(float(metrics[key]) - float(value)) <= 1e-12,
                 f"Baseline metrics disagree with the saved score snapshot: {key}")

    inputs_after = input_loader(profile_manifest, validation_index)
    settings_after, runtime_after = settings_loader(runtime_config)
    _require(isinstance(inputs_after, dict), "Simulation validation inputs must be a mapping")
    _validate_subset_index(
        inputs_after["index"], inputs_after["manifest"],
        expected_query_count=(len(inputs_after["index"]["raw_query_indices"])
                              if synthetic_inputs or inputs_after.get("_synthetic_test")
                              else SUBSET_VALIDATION_COUNT),
        expected_source_count=(inputs_after.get("_expected_source_query_count", FULL_COUNTS["val"])),
        expected_exclusions=(inputs_after.get("_expected_exclusions", PARENT_EXCLUSIONS)),
    )
    settings_after = _validate_settings(settings_after)
    parent_after = validate_parent_selection(checkpoint, inputs_after, settings_after,
                                              expected_checkpoint_sha256=expected_checkpoint_sha256)
    source_after = source_provenance()
    _require(settings_after == settings and runtime_after == runtime_receipt,
             "Runtime retrieval configuration changed during validation")
    _require(parent_after["selection_sha256"] == parent["selection_sha256"]
             and _sha(checkpoint) == parent["checkpoint_sha256"],
             "A12 checkpoint or selection changed during validation")
    _require(inputs_after["profile_sha256"] == inputs["profile_sha256"]
             and inputs_after["index_sha256"] == inputs["index_sha256"]
             and inputs_after["index_receipt_sha256"] == inputs["index_receipt_sha256"]
             and inputs_after["full_validation_index_sha256"] == inputs["full_validation_index_sha256"]
             and inputs_after["manifest"] == inputs["manifest"]
             and inputs_after["index"]["raw_query_indices"] == inputs["index"]["raw_query_indices"],
             "A24 profile/index changed during validation")
    _require(source_after == source_before, "Validation source code changed during forward")
    if full_index is not None:
        full_after = _load_full_validation_index(inputs_after)
        _require(full_after["mol_smiles"] == full_index["mol_smiles"]
                 and full_after["mol_identity_2d"] == full_index["mol_identity_2d"],
                 "Complete validation molecule inventory changed during forward")
    if graph_cache is not None:
        _require(full_index is not None, "Graph cache validation requires the complete original index")
        full_after = _load_full_validation_index(inputs_after)
        graph_after, graph_receipt_after = load_validation_graph_cache(
            inputs_after["full_validation_index_path"], full_after, Path(graph_cache).resolve())
        graph_source_after = _graph_cache_source(graph_after, full_after, inputs_after["full_validation_index_sha256"])
        _require(graph_source_after == graph_source and graph_receipt_after == graph_receipt,
                 "Validation graph cache changed during forward")

    evaluated_scope = {
        "profile": PROFILE,
        "split": "val",
        "queries": SUBSET_VALIDATION_COUNT,
        "raw_query_indices": list(inputs["index"]["raw_query_indices"]),
        "raw_query_indices_sha256": _raw_index_sha(inputs["index"]["raw_query_indices"]),
        "original_validation_exclusions": list(PARENT_EXCLUSIONS),
        "source_query_count": FULL_COUNTS["val"],
        "full_test_count": FULL_TEST_COUNT,
        "test_evaluated": False,
    }
    binding = _binding_signature(inputs, runtime_receipt, parent, source_before, graph_source)
    report = {
        "state": "complete_a24_parent_validation",
        "split": "val",
        "metrics": copy.deepcopy(metrics),
        "checkpoint_model": copy.deepcopy(model_receipt),
        "checkpoint_sha256": parent["checkpoint_sha256"],
        "profile": PROFILE,
        "seed": 42,
        "index_sha256": inputs["index_sha256"],
        "profile_sha256": inputs["profile_sha256"],
        "profile_manifest_sha256": inputs["profile_sha256"],
        "validation_index_sha256": inputs["index_sha256"],
        "full_validation_index_sha256": inputs["full_validation_index_sha256"],
        "original_parent_protocol": {
            "model_type": "gine",
            "dataset_manifest_sha256": parent["dataset_manifest_sha256"],
            "dataset_outputs": copy.deepcopy(parent["dataset_outputs"]),
            "tokenizer_config": copy.deepcopy(parent["tokenizer_config"]),
            "expected_counts": dict(PARENT_EXPECTED_COUNTS),
            "exclude_val_query_indices": list(PARENT_EXCLUSIONS),
            "retrieval_validation": copy.deepcopy(settings),
            "protocol": PROTOCOL,
        },
        "evaluated_query_scope": evaluated_scope,
        "val_evaluated": True,
        "test_evaluated": False,
        "used_for_checkpoint_selection": False,
        "validation_graph_cache": copy.deepcopy(graph_receipt),
        "validation_graph_cache_source": graph_source,
        "snapshot": {"path": str(snapshot_path), "sha256": _sha(snapshot_path)},
        "runtime_config": runtime_receipt,
        "input_binding": binding,
        "source_provenance": source_before,
    }
    _write_json_exclusive(output / "metrics.json", report)
    return report


__all__ = [
    "FULL_TEST_COUNT",
    "PARENT_CHECKPOINT_SHA256",
    "PARENT_EXPECTED_COUNTS",
    "PARENT_EXCLUSIONS",
    "PROFILE",
    "SUBSET_VALIDATION_COUNT",
    "load_runtime_settings",
    "load_simulation_validation_inputs",
    "run_simulation_validation",
    "validate_parent_selection",
]
