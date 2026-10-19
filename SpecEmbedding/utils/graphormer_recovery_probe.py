"""RAM-focused, CPU-only A33 recovery configuration and bounded probe.

The probe uses the production full-train candidate dataset, MassBlockBatchSampler,
DataLoader and collator.  It never constructs a model, reads the inherited batch
payload, initializes CUDA, or trains.  Every invocation profiles one selected
case and a bounded prefix of full logical batches; these samples are not a
training subset and do not change the registered denominator.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import os
import random
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "a33-graphormer-ram-recovery-v1"
RELATION_CACHE_BYTES = 64 * 1024 * 1024
FULL_TRAIN_QUERIES = 194_119
FULL_VALIDATION_QUERIES = 19_423
EXPECTED_SOURCE_COUNTS = {"train": 194_119, "val": 19_429, "test": 17_556}
EXPECTED_EXCLUSIONS = [7_686, 7_687, 7_688, 8_464, 8_465, 8_466]
TAIL_CASES = {
    "tail350": {"raw_query_index": 113_311, "dataset_epoch": 1, "registered_original_nodes": 350},
    "tail391": {"raw_query_index": 87_688, "dataset_epoch": 9, "registered_original_nodes": 391},
}
EXECUTION_SETTINGS = {
    "schema_version": "graphormer-execution-v1",
    "enabled": True,
    "chunking": "greedy_contiguous",
    "max_graphs": 128,
    "max_padded_pairs": 1_048_576,
    "activation_checkpoint": True,
    "use_reentrant": False,
    "preserve_rng_state": True,
    "device_anchor": "chunk_x",
    "graph_order": "input",
    "relation_slice": "packed_contiguous_v1",
    "over_budget": "fail",
}
_CONFIG_RESOURCE_PATHS = (
    ("general", "save_dir"),
    ("data", "cache_path"),
    ("data", "pubchem_cache_path"),
    ("rerank", "prepare", "save_path"),
    ("rerank", "train", "save_dir"),
    ("rerank", "eval", "save_dir"),
)
_OPTIONAL_OUTPUT_PATHS = {
    ("rerank", "prepare", "save_path"): "output/rerank_prepare",
    ("rerank", "train", "save_dir"): "output/rerank_train",
    ("rerank", "eval", "save_dir"): "output/rerank_eval",
}
_READ_ONLY_DATA_PATHS = (
    ("data", "data_path"),
    ("data", "raw_path"),
    ("data", "candidates_path"),
    ("data", "cid_smiles_path"),
)
_SOURCE_PATHS = (
    "run_with_storage.py",
    "SpecEmbedding/config.py",
    "SpecEmbedding/utils/storage.py",
    "SpecEmbedding/utils/graphormer_recovery_probe.py",
    "SpecEmbedding/utils/graphormer_runtime.py",
    "SpecEmbedding/utils/graphormer_chunk_probe.py",
    "SpecEmbedding/utils/candidate_graph_cache.py",
    "SpecEmbedding/utils/graphormer_probe.py",
    "SpecEmbedding/utils/graphormer_execution.py",
    "SpecEmbedding/utils/graphormer_relations.py",
    "SpecEmbedding/data/datasets_align.py",
    "SpecEmbedding/data/datasets_candidates.py",
    "SpecEmbedding/data/tokenizer.py",
    "SpecEmbedding/utils/candidate_training.py",
    "SpecEmbedding/utils/training_candidates.py",
    "SpecEmbedding/utils/mass_batching.py",
    "SpecEmbedding/utils/massspecgym_v15.py",
    "SpecEmbedding/models_graphormer.py",
    "train_align.py",
    "probe_graphormer_recovery.py",
)
_CONFIGURATION_ARTIFACTS = ("params.yaml", "probe_params.yaml", "graphormer.json")


class RecoveryProbeError(ValueError):
    """Raised when the A33 RAM probe's configuration or input binding is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecoveryProbeError(message)


def _registered_execution_settings(activation_checkpoint: bool) -> dict[str, Any]:
    _require(type(activation_checkpoint) is bool, "activation_checkpoint must be a boolean")
    settings = copy.deepcopy(EXECUTION_SETTINGS)
    settings["activation_checkpoint"] = activation_checkpoint
    return settings


def _get(mapping: Mapping[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            raise RecoveryProbeError(f"Configuration is missing {'.'.join(keys)}")
        value = value[key]
    return value


def _has_path(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return False
        value = value[key]
    return True


def _set(mapping: dict[str, Any], keys: tuple[str, ...], value: Any) -> None:
    parent: Any = mapping
    for key in keys[:-1]:
        _require(isinstance(parent, dict) and key in parent, f"Configuration is missing {'.'.join(keys)}")
        parent = parent[key]
    _require(isinstance(parent, dict), f"Configuration parent is not a mapping: {'.'.join(keys[:-1])}")
    parent[keys[-1]] = value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_receipt(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise RecoveryProbeError(f"Required file is missing: {resolved}")
    stat = resolved.stat()
    return {"path": str(resolved), "bytes": stat.st_size, "sha256": sha256_file(resolved)}


def _receipt_matches_actual(recorded: Any, actual: Mapping[str, Any], *, name: str) -> None:
    _require(isinstance(recorded, Mapping), f"{name} receipt is missing")
    recorded_path = recorded.get("path")
    recorded_sha = recorded.get("sha256")
    _require(isinstance(recorded_path, str) and recorded_path,
             f"{name} receipt path is missing")
    _require(isinstance(recorded_sha, str) and len(recorded_sha) == 64
             and not (set(recorded_sha) - set("0123456789abcdef")),
             f"{name} receipt SHA-256 is invalid")
    try:
        same_path = Path(recorded_path).expanduser().resolve() == Path(str(actual["path"])).resolve()
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RecoveryProbeError(f"{name} receipt path is invalid") from error
    _require(same_path and recorded_sha == actual.get("sha256"),
             f"{name} path or SHA-256 differs from the current input")
    if "bytes" in recorded:
        recorded_bytes = recorded["bytes"]
        _require(type(recorded_bytes) is int and recorded_bytes >= 0
                 and recorded_bytes == actual.get("bytes"),
                 f"{name} byte count differs from the current input")


def _read_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - project runtime dependency
        raise RecoveryProbeError("PyYAML is required for A33 recovery configuration") from error
    try:
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise RecoveryProbeError(f"Cannot read YAML configuration: {path}") from error
    _require(isinstance(value, dict), f"Expected a YAML mapping: {path}")
    return value


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RecoveryProbeError(f"Cannot read JSON mapping: {path}") from error
    _require(isinstance(value, dict), f"Expected a JSON mapping: {path}")
    return value


def _safe_external_root(path: str | Path) -> Path:
    root = Path(path).expanduser()
    _require(root.is_absolute(), "Storage root must be absolute")
    root = root.resolve()
    _require(root != Path("/") and not root.is_relative_to(Path("/home")),
             "Storage root must be a dedicated path outside /home")
    return root


def _run_name(value: str) -> str:
    _require(bool(value) and value not in {".", ".."} and all(ch.isalnum() or ch in "-_" for ch in value),
             "Run name may contain only letters, numbers, hyphens and underscores")
    return value


def _validate_a33_recipe(
    config: Mapping[str, Any],
    *,
    expected_execution_settings: Mapping[str, Any] | None = None,
) -> None:
    model = _get(config, "model")
    _require(model.get("type") == "graphormer", "Source config must select model.type=graphormer")
    graph = _get(config, "model", "graphormer")
    expected_model = {"hidden_dim": 128, "n_layers": 4, "n_heads": 8, "ffn_dim": 512, "max_hops": 10}
    _require(all(graph.get(key) == value for key, value in expected_model.items()),
             "Source config does not contain the registered A33 Graphormer shape")
    configured_execution = model.get("graphormer_execution")
    if expected_execution_settings is None:
        _require(configured_execution in (None, EXECUTION_SETTINGS),
                 "Source config execution differs from the registered chunk128/pairs1048576/checkpointed A33 settings")
    else:
        _require(isinstance(expected_execution_settings, Mapping),
                 "Expected Graphormer execution settings must be a mapping")
        expected_execution = _registered_execution_settings(
            expected_execution_settings.get("activation_checkpoint"),
        )
        _require(dict(expected_execution_settings) == expected_execution,
                 "Expected execution settings differ from the registered checkpoint variant")
        _require(isinstance(configured_execution, Mapping)
                 and type(configured_execution.get("activation_checkpoint")) is bool
                 and dict(configured_execution) == expected_execution,
                 "Generated config execution differs from its strictly bound checkpoint variant")
    align = _get(config, "train", "align")
    candidates = _get(config, "train", "align", "candidate_supervision")
    _require(align.get("batch_size") == 128 and align.get("batching") == "mass_blocks"
             and align.get("mass_block_size") == 32,
             "Source config must preserve A33 batch128 mass_blocks/32")
    _require(candidates.get("enabled") is True and candidates.get("negative_count") == 16
             and float(candidates.get("loss_weight", float("nan"))) == 2.0,
             "Source config must preserve natural 16-negative supervision at weight 2")
    augmentation = _get(config, "augmentation")
    _require(augmentation.get("edge_mask_mode") == "independent_rows"
             and float(augmentation.get("node_drop_rate", float("nan"))) == 0.1
             and float(augmentation.get("edge_mask_rate", float("nan"))) == 0.1,
             "Source config does not preserve the registered A33 graph augmentation")
    counts = _get(config, "fulltrain", "expected_counts")
    _require(counts == EXPECTED_SOURCE_COUNTS, "Source config does not preserve the full v1.5 split counts")
    _require(_get(config, "fulltrain", "exclude_val_query_indices") == EXPECTED_EXCLUSIONS,
             "Source config does not preserve the six audited validation exclusions")
    _require(_get(config, "general", "seed") == 42,
             "Source config must preserve A33 seed 42")
    for section in (align, _get(config, "retrieval_validation")):
        _require(type(section.get("num_workers")) is int and section["num_workers"] >= 0,
                 "A33 train and validation loader worker counts must be explicit integers")
    for path in (("train", "align", "graphormer_relations"),
                 ("retrieval_validation", "graphormer_relations")):
        runtime = _get(config, *path)
        _require(set(runtime) == {"backend", "source_fingerprint", "schema_version", "cache_max_bytes"},
                 f"{'.'.join(path)} must have the exact registered relation-runtime fields")
        _require(runtime.get("backend") in {"numba", "python"}
                 and runtime.get("schema_version") == "graphormer-relations-v1",
                 f"{'.'.join(path)} has unsupported relation settings")


def _science_projection(config: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(config))
    for path in _CONFIG_RESOURCE_PATHS:
        parent = result
        for key in path[:-1]:
            parent = parent.get(key, {})
        if isinstance(parent, dict):
            parent.pop(path[-1], None)
    result.pop("storage", None)
    model = result.get("model")
    if isinstance(model, dict):
        model.pop("graphormer_execution", None)
    for path in _READ_ONLY_DATA_PATHS:
        parent = result
        for key in path[:-1]:
            parent = parent.get(key, {})
        if isinstance(parent, dict):
            parent.pop(path[-1], None)
    for path in (("train", "align", "num_workers"), ("retrieval_validation", "num_workers")):
        parent = result
        for key in path[:-1]:
            parent = parent.get(key, {})
        if isinstance(parent, dict):
            parent.pop(path[-1], None)
    for path in (("train", "align", "graphormer_relations"),
                 ("retrieval_validation", "graphormer_relations")):
        parent = result
        for key in path[:-1]:
            parent = parent.get(key, {})
        if isinstance(parent, dict) and isinstance(parent.get(path[-1]), dict):
            parent[path[-1]].pop("source_fingerprint", None)
            parent[path[-1]].pop("cache_max_bytes", None)
    return result


def _science_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(_science_projection(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _relation_implementation_fingerprint(graph: Mapping[str, Any], backend: str) -> str:
    from SpecEmbedding.utils.graphormer_relations import GraphormerRelationCache, GraphormerRelationSettings

    settings = GraphormerRelationSettings(
        max_distance=int(graph["max_distance"]),
        max_degree=int(graph["max_degree"]),
        max_hops=int(graph["max_hops"]),
        backend=backend,
    )
    return GraphormerRelationCache(settings, max_bytes=RELATION_CACHE_BYTES).implementation_fingerprint


def _resolved_original_path(value: str, *, original_root: Path) -> Path:
    path = Path(os.path.expandvars(value)).expanduser()
    if not path.is_absolute():
        path = original_root / path
    return path.resolve()


def _load_configuration_sources(
    source_config_path: str | Path,
    configuration_receipt_path: str | Path,
) -> dict[str, Any]:
    """Load the registered Graphormer config and its separately bound GINE parent."""

    source_path = Path(source_config_path).expanduser().resolve()
    receipt_path = Path(configuration_receipt_path).expanduser().resolve()
    receipt_file = file_receipt(receipt_path)
    receipt = _read_json(receipt_path)
    _require(receipt.get("state") == "prepared_configuration_only"
             and receipt.get("formal_dispatched") is False
             and receipt.get("model_results") is None,
             "Configuration receipt is not an undispatched prepared A33 record")
    artifact_bindings = receipt.get("artifacts")
    _require(isinstance(artifact_bindings, Mapping)
             and set(artifact_bindings) == set(_CONFIGURATION_ARTIFACTS),
             "Configuration receipt must bind params.yaml, probe_params.yaml and graphormer.json")

    artifacts: dict[str, dict[str, Any]] = {}
    for name in _CONFIGURATION_ARTIFACTS:
        binding = artifact_bindings[name]
        _require(isinstance(binding, Mapping), f"Configuration artifact receipt is invalid: {name}")
        artifact_path = binding.get("path")
        _require(isinstance(artifact_path, str) and artifact_path,
                 f"Configuration artifact path is missing: {name}")
        actual = file_receipt(artifact_path)
        _receipt_matches_actual(binding, actual, name=f"Configuration artifact {name}")
        artifacts[name] = actual

    _receipt_matches_actual(file_receipt(source_path), artifacts["params.yaml"], name="Graphormer source config")
    params = _read_yaml(source_path)
    parent_path = Path(artifacts["probe_params.yaml"]["path"])
    parent = _read_yaml(parent_path)
    graph_path = Path(artifacts["graphormer.json"]["path"])
    graph_json = _read_json(graph_path)

    from SpecEmbedding.models_graphormer import normalize_graphormer_config

    _require(_get(parent, "model", "type") == "gine"
             and _get(params, "model", "type") == "graphormer",
             "Registered config pair must bind the GINE parent and Graphormer child")
    parent_mol_config = _get(parent, "model", "mol_encoder")
    normalized_graph = normalize_graphormer_config(graph_json, parent_mol_config=parent_mol_config)
    params_graph = normalize_graphormer_config(
        _get(params, "model", "graphormer"), parent_mol_config=parent_mol_config
    )
    _require(params_graph == normalized_graph,
             "Graphormer source YAML and graphormer.json describe different molecular towers")

    relation_fingerprint = receipt.get("relation_implementation_fingerprint")
    _require(isinstance(relation_fingerprint, str) and len(relation_fingerprint) == 64
             and not (set(relation_fingerprint) - set("0123456789abcdef")),
             "Configuration receipt has no valid relation implementation fingerprint")
    train_relations = _get(params, "train", "align", "graphormer_relations")
    validation_relations = _get(params, "retrieval_validation", "graphormer_relations")
    _require(train_relations == validation_relations,
             "Registered Graphormer train and validation relation runtimes differ")
    _require(train_relations.get("source_fingerprint") == relation_fingerprint,
             "Graphormer relation runtime does not match the configuration receipt fingerprint")

    expected = copy.deepcopy(parent)
    expected["model"]["type"] = "graphormer"
    expected["model"]["graphormer"] = copy.deepcopy(_get(params, "model", "graphormer"))
    expected["train"]["align"]["graphormer_relations"] = copy.deepcopy(train_relations)
    expected["retrieval_validation"]["graphormer_relations"] = copy.deepcopy(validation_relations)
    _require(expected == params,
             "Graphormer and GINE YAMLs differ outside the registered tower/runtime projection")

    return {
        "receipt": receipt,
        "receipt_file": receipt_file,
        "artifacts": artifacts,
        "source_config": params,
        "parent_config": parent,
        "graphormer_config": normalized_graph,
        "relation_implementation_fingerprint": relation_fingerprint,
    }


def _assert_configuration_sources_match_legacy(
    sources: Mapping[str, Any], legacy: Mapping[str, Any],
) -> None:
    inputs = legacy.get("inputs")
    _require(isinstance(inputs, Mapping), "Legacy A33 manifest has no input bindings")
    artifacts = sources["artifacts"]
    _receipt_matches_actual(inputs.get("config"), artifacts["probe_params.yaml"],
                            name="Legacy GINE parent config")
    _receipt_matches_actual(inputs.get("graphormer_config"), artifacts["graphormer.json"],
                            name="Legacy Graphormer config")
    _require(sources["graphormer_config"] == legacy.get("graphormer_config"),
             "Registered graphormer.json differs from the legacy Graphormer model config")

    relation_binding = legacy.get("relation_binding")
    relation_settings = legacy.get("relation_settings")
    relation_bytes = legacy.get("relation_cache_bytes")
    _require(isinstance(relation_binding, Mapping) and isinstance(relation_settings, Mapping),
             "Legacy A33 manifest has no Graphormer relation binding")
    fingerprint = sources["relation_implementation_fingerprint"]
    _require(relation_binding.get("implementation_fingerprint") == fingerprint
             and sources["receipt"].get("relation_implementation_fingerprint") == fingerprint,
             "Configuration receipt and legacy relation implementation fingerprints differ")
    graph = sources["graphormer_config"]
    _require(all(relation_settings.get(key) == graph[key]
                 for key in ("max_distance", "max_degree", "max_hops")),
             "Legacy relation settings differ from the registered Graphormer tower")
    runtime = {
        "backend": relation_settings.get("backend"),
        "source_fingerprint": fingerprint,
        "schema_version": relation_settings.get("schema_version"),
        "cache_max_bytes": relation_bytes,
    }
    params = sources["source_config"]
    _require(type(relation_bytes) is int and relation_bytes > 0
             and _get(params, "train", "align", "graphormer_relations") == runtime
             and _get(params, "retrieval_validation", "graphormer_relations") == runtime,
             "Registered relation runtimes differ from the legacy backend/cache binding")


def make_recovery_config(
    source_config: Mapping[str, Any],
    *,
    source_config_path: str | Path,
    configuration_receipt_path: str | Path,
    storage_root: str | Path,
    run_name: str,
    activation_checkpoint: bool = True,
    allow_test_source: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy A33 with RAM changes and an optional registered checkpoint-off variant."""

    _validate_a33_recipe(source_config)
    execution_settings = _registered_execution_settings(activation_checkpoint)
    _require(type(allow_test_source) is bool, "allow_test_source must be boolean")
    source_path = Path(source_config_path).expanduser().resolve()
    configuration_sources = _load_configuration_sources(source_path, configuration_receipt_path)
    _require(dict(source_config) == configuration_sources["source_config"],
             "In-memory source config differs from the receipt-bound params.yaml")
    root = _safe_external_root(storage_root)
    run_name = _run_name(run_name)
    run_root = root / "graphormer_recovery" / run_name
    _require(not run_root.exists(), f"Refusing an existing recovery run root: {run_root}")

    source_storage = source_config.get("storage", {})
    source_root_value = source_storage.get("root") if isinstance(source_storage, Mapping) else None
    original_root = (Path(str(source_root_value)).expanduser().resolve()
                     if source_root_value else source_path.parent.resolve())
    preserved_inputs: dict[str, str] = {}
    for path in _READ_ONLY_DATA_PATHS:
        try:
            value = _get(source_config, *path)
        except RecoveryProbeError:
            continue
        if isinstance(value, str) and value:
            resolved = _resolved_original_path(value, original_root=original_root)
            _require(resolved.is_relative_to(root),
                     f"Read-only input must remain below configured storage root {root}: {resolved}")
            preserved_inputs[".".join(path)] = str(resolved)

    result = copy.deepcopy(dict(source_config))
    source_execution_present = "graphormer_execution" in result["model"]
    result["model"]["graphormer_execution"] = copy.deepcopy(execution_settings)
    result["storage"] = {**dict(source_storage), "root": str(root)}
    for path, resolved in ((path, preserved_inputs[".".join(path)])
                           for path in _READ_ONLY_DATA_PATHS
                           if ".".join(path) in preserved_inputs):
        _set(result, path, resolved)

    _set(result, ("general", "save_dir"), str(run_root / "output"))
    _set(result, ("data", "cache_path"), str(run_root / "cache" / "tokens"))
    _set(result, ("data", "pubchem_cache_path"), str(run_root / "cache" / "pubchem"))
    for path, suffix in _OPTIONAL_OUTPUT_PATHS.items():
        if _has_path(result, path):
            _set(result, path, str(run_root / suffix))
    _set(result, ("train", "align", "num_workers"), 0)
    _set(result, ("retrieval_validation", "num_workers"), 0)

    graph = _get(result, "model", "graphormer")
    train_runtime = dict(_get(result, "train", "align", "graphormer_relations"))
    validation_runtime = dict(_get(result, "retrieval_validation", "graphormer_relations"))
    _require(train_runtime["backend"] == validation_runtime["backend"],
             "A33 train and validation relation backends differ")
    fingerprint = _relation_implementation_fingerprint(graph, train_runtime["backend"])
    for runtime, path in (
        (train_runtime, ("train", "align", "graphormer_relations")),
        (validation_runtime, ("retrieval_validation", "graphormer_relations")),
    ):
        runtime["source_fingerprint"] = fingerprint
        runtime["cache_max_bytes"] = RELATION_CACHE_BYTES
        _set(result, path, runtime)

    _validate_a33_recipe(result, expected_execution_settings=execution_settings)
    _require(_science_sha256(source_config) == _science_sha256(result),
             "Recovery config changed a scientific or full-data setting")
    _validate_formal_train_guard(result)
    report = {
        "schema_version": SCHEMA_VERSION,
        "source_config": configuration_sources["artifacts"]["params.yaml"],
        "configuration_receipt": configuration_sources["receipt_file"],
        "source_artifacts": configuration_sources["artifacts"],
        "configuration_receipt_state": configuration_sources["receipt"]["state"],
        "configuration_projection": (
            "probe GINE parent plus only model.type, model.graphormer, and the two registered "
            "Graphormer relation-runtime blocks"
        ),
        "source_config_science_sha256": _science_sha256(source_config),
        "recovery_config_science_sha256": _science_sha256(result),
        "storage_root": str(root),
        "run_root": str(run_root),
        "runtime_root": str(run_root / "runtime"),
        "ram_probe_output_root": str(run_root / "runtime" / "recovery_ram_profile"),
        "output_root": str(run_root / "output"),
        "profile_source_binding": _current_source_bindings(allow_test_source=allow_test_source),
        "read_only_input_paths_preserved": preserved_inputs,
        "changes": {
            "model.graphormer_execution": copy.deepcopy(execution_settings),
            "execution_contract": (
                "explicit checkpoint-off resource-only variant; all other registered execution settings retained"
                if not activation_checkpoint
                else "preserved from source config"
                if source_execution_present
                else "bound from the previously registered A33 chunk128/pairs1048576/checkpoint=true contract"
            ),
            "train.align.num_workers": 0,
            "retrieval_validation.num_workers": 0,
            "train.align.graphormer_relations.cache_max_bytes": RELATION_CACHE_BYTES,
            "retrieval_validation.graphormer_relations.cache_max_bytes": RELATION_CACHE_BYTES,
            "relation_source_fingerprint": fingerprint,
            "save_dir": str(run_root / "output"),
            "cache_paths": {
                "tokens": str(run_root / "cache" / "tokens"),
                "pubchem": str(run_root / "cache" / "pubchem"),
            },
            "other_output_paths": {
                ".".join(path): str(run_root / suffix)
                for path, suffix in _OPTIONAL_OUTPUT_PATHS.items()
                if _has_path(result, path)
            },
        },
        "train_align_recipe_guard": "accepted unchanged A33 model, batch, negatives, loss and augmentation",
        "worker_rng_note": (
            "num_workers=0 can change worker/RNG scheduling versus four workers; this does not claim "
            "bitwise equality to the previous worker topology"
        ),
    }
    return result, report


def _validate_formal_train_guard(config: Mapping[str, Any]) -> None:
    """Call the production recipe/runtime validators with the copied settings."""

    from SpecEmbedding.utils.graphormer_runtime import (
        graphormer_relation_runtime_from_configured,
        validate_graphormer_recipe,
    )

    align = _get(config, "train", "align")
    candidate = _get(config, "train", "align", "candidate_supervision")
    validate_graphormer_recipe(
        batch_size=align["batch_size"],
        align_settings=align,
        candidate_settings=candidate,
        augmentation_settings=_get(config, "augmentation"),
        score_pool_enabled=bool(_get(config, "train", "align", "score_pool_training").get("enabled")),
    )
    train = graphormer_relation_runtime_from_configured(
        align["graphormer_relations"], _get(config, "model", "graphormer"), "train.align.graphormer_relations"
    )
    validation = graphormer_relation_runtime_from_configured(
        _get(config, "retrieval_validation", "graphormer_relations"),
        _get(config, "model", "graphormer"),
        "retrieval_validation.graphormer_relations",
    )
    _require(train[0].as_config_dict() == validation[0].as_config_dict(),
             "Production train/validation relation settings differ")
    _require(train[1].max_bytes == validation[1].max_bytes == RELATION_CACHE_BYTES,
             "Production relation caches do not have the configured 64 MiB cap")


def write_recovery_config(
    source_config_path: str | Path,
    *,
    configuration_receipt_path: str | Path,
    storage_root: str | Path,
    run_name: str,
    activation_checkpoint: bool = True,
    allow_test_source: bool = False,
) -> dict[str, Any]:
    """Write a new config and sidecar under a new run root, refusing overwrite."""

    try:
        import yaml
    except ImportError as error:  # pragma: no cover - project runtime dependency
        raise RecoveryProbeError("PyYAML is required for A33 recovery configuration") from error
    source_path = Path(source_config_path).expanduser().resolve()
    source = _read_yaml(source_path)
    value, report = make_recovery_config(
        source,
        source_config_path=source_path,
        configuration_receipt_path=configuration_receipt_path,
        storage_root=storage_root,
        run_name=run_name,
        activation_checkpoint=activation_checkpoint,
        allow_test_source=allow_test_source,
    )
    run_root = Path(report["run_root"])
    config_path = run_root / "config" / "params.yaml"
    sidecar_path = run_root / "config" / "recovery_config_manifest.json"
    _require(not config_path.exists() and not sidecar_path.exists(),
             f"Refusing existing recovery config: {config_path}")
    config_path.parent.mkdir(parents=True, exist_ok=False)
    serialized = yaml.safe_dump(value, sort_keys=False, allow_unicode=True)
    with config_path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    reloaded = _read_yaml(config_path)
    execution_settings = report["changes"]["model.graphormer_execution"]
    _validate_a33_recipe(reloaded, expected_execution_settings=execution_settings)
    _require(_science_sha256(value) == _science_sha256(reloaded),
             "Strict YAML reload changed the scientific config")
    _validate_formal_train_guard(reloaded)
    from SpecEmbedding.config import load_config

    production_loaded = load_config(config_path).to_dict()
    _validate_a33_recipe(production_loaded, expected_execution_settings=execution_settings)
    _validate_formal_train_guard(production_loaded)
    _require(Path(str(_get(production_loaded, "storage", "root"))).resolve() == Path(report["storage_root"])
             and Path(str(_get(production_loaded, "general", "save_dir"))).resolve()
             == Path(report["output_root"]),
             "Production config loader did not preserve the isolated recovery storage/output paths")
    report["recovery_config"] = file_receipt(config_path)
    report["config_path"] = str(config_path)
    report["generated_config_science_sha256"] = _science_sha256(reloaded)
    report["production_config_loader"] = "SpecEmbedding.config.load_config:passed"
    with sidecar_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return report


def _mask_hash(digest, name: str, value: Any) -> None:
    """Hash tensors through memoryviews so large relation batches are not copied."""

    import torch

    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        if tensor.numel():
            array = tensor.numpy()
            digest.update(memoryview(array).cast("B"))
        return
    if dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            _mask_hash(digest, f"{name}.{field.name}", getattr(value, field.name))
        return
    if isinstance(value, Mapping):
        for key in sorted(value, key=str):
            _mask_hash(digest, f"{name}.{key}", value[key])
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _mask_hash(digest, f"{name}[{index}]", child)
        return
    if hasattr(value, "keys") and callable(value.keys):
        for key in sorted(value.keys(), key=str):
            _mask_hash(digest, f"{name}.{key}", value[key])
        return
    digest.update(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8"))


def batch_sha256(batch: Any) -> str:
    import hashlib

    digest = hashlib.sha256()
    _mask_hash(digest, "batch", batch)
    return digest.hexdigest()


def _tensor_inventory(batch: Any) -> dict[str, Any]:
    import torch

    inventory: dict[str, int] = {}
    relation_bytes = 0

    def visit(prefix: str, value: Any) -> None:
        nonlocal relation_bytes
        if isinstance(value, torch.Tensor):
            size = int(value.numel()) * int(value.element_size())
            inventory[prefix] = size
            if prefix.rsplit(".", 1)[-1].startswith("gr_"):
                relation_bytes += size
        elif dataclasses.is_dataclass(value):
            for field in dataclasses.fields(value):
                visit(f"{prefix}.{field.name}", getattr(value, field.name))
        elif isinstance(value, (tuple, list)):
            for index, child in enumerate(value):
                visit(f"{prefix}[{index}]", child)
        elif hasattr(value, "keys") and callable(value.keys):
            for key in sorted(value.keys(), key=str):
                visit(f"{prefix}.{key}", value[key])

    visit("batch", batch)
    return {
        "tensor_fields": inventory,
        "tensor_bytes_total": int(sum(inventory.values())),
        "graphormer_relation_tensor_bytes": int(relation_bytes),
    }


def _batch_counts(batch: Any) -> dict[str, Any]:
    anchor_graphs = batch.anchor[3]
    negative_graphs = batch.negative_graphs
    anchor_nodes = anchor_graphs.ptr[1:] - anchor_graphs.ptr[:-1]
    negative_nodes = negative_graphs.ptr[1:] - negative_graphs.ptr[:-1]
    return {
        "logical_queries": int(batch.raw_query_indices.numel()),
        "negative_graphs": int(negative_graphs.num_graphs),
        "negative_count_min": int((batch.negative_ptr[1:] - batch.negative_ptr[:-1]).min()),
        "negative_count_max": int((batch.negative_ptr[1:] - batch.negative_ptr[:-1]).max()),
        "anchor_nodes_min": int(anchor_nodes.min()),
        "anchor_nodes_max": int(anchor_nodes.max()),
        "negative_nodes_min": int(negative_nodes.min()),
        "negative_nodes_max": int(negative_nodes.max()),
        "raw_query_indices_sha256": hashlib.sha256(
            batch.raw_query_indices.detach().cpu().contiguous().numpy().astype("<i8").tobytes()
        ).hexdigest(),
    }


def _capture_cpu_rng() -> dict[str, Any]:
    import numpy as np
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def _cpu_rng_states_equal(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, bool]:
    import numpy as np
    import torch

    expected_numpy = expected["numpy"]
    actual_numpy = actual["numpy"]
    numpy_equal = (
        expected_numpy[0] == actual_numpy[0]
        and np.array_equal(expected_numpy[1], actual_numpy[1])
        and expected_numpy[2:] == actual_numpy[2:]
    )
    comparison = {
        "python_equal": expected["python"] == actual["python"],
        "numpy_equal": bool(numpy_equal),
        "torch_cpu_equal": bool(torch.equal(expected["torch"], actual["torch"])),
    }
    comparison["all_equal"] = all(comparison.values())
    return comparison


def _cpu_rng_state_digests(state: Mapping[str, Any]) -> dict[str, str]:
    import numpy as np

    python_digest = hashlib.sha256(repr(state["python"]).encode("utf-8")).hexdigest()
    numpy_state = state["numpy"]
    numpy_digest = hashlib.sha256()
    numpy_digest.update(str(numpy_state[0]).encode("ascii"))
    numpy_digest.update(np.asarray(numpy_state[1]).tobytes())
    numpy_digest.update(json.dumps(numpy_state[2:], separators=(",", ":")).encode("ascii"))
    torch_digest = hashlib.sha256(state["torch"].numpy().tobytes()).hexdigest()
    return {
        "python": python_digest,
        "numpy": numpy_digest.hexdigest(),
        "torch_cpu": torch_digest,
    }


def _seed_cpu_rng(seed: int = 42) -> dict[str, Any]:
    import numpy as np
    import torch

    _require(type(seed) is int and seed >= 0, "CPU RNG seed must be a non-negative integer")
    cuda_initialized_before = bool(torch.cuda.is_initialized())
    _require(not cuda_initialized_before, "CPU RAM probe cannot start after CUDA initialization")
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    cuda_initialized_after = bool(torch.cuda.is_initialized())
    _require(not cuda_initialized_after, "CPU RNG initialization unexpectedly initialized CUDA")
    state = _capture_cpu_rng()
    return {
        "seed": seed,
        "python_seed": seed,
        "numpy_seed": seed,
        "torch_cpu_seed": seed,
        "torch_cuda_initialized_before": cuda_initialized_before,
        "torch_cuda_initialized_after": cuda_initialized_after,
        "initial_state_sha256": _cpu_rng_state_digests(state),
    }


def _assert_replay_matches(
    first_batch_sha256: str,
    replay_batch_sha256: str,
    first_post_rng: Mapping[str, Any],
    replay_post_rng: Mapping[str, Any],
) -> dict[str, bool]:
    _require(replay_batch_sha256 == first_batch_sha256,
             "Cold/warm same-worker-count replay changed the selected batch contents")
    comparison = _cpu_rng_states_equal(first_post_rng, replay_post_rng)
    _require(comparison["all_equal"],
             "Replay batch hash matches, but Python/NumPy/Torch CPU RNG advanced differently")
    return comparison


def _restore_cpu_rng(state: Mapping[str, Any]) -> None:
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def _proc_status(pid: int) -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    except OSError:
        return result
    for line in text.splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmData:", "VmSize:")):
            fields = line.split()
            if len(fields) >= 2:
                result[fields[0].rstrip(":")] = int(fields[1]) * 1024
    return result


def _process_tree(pid: int) -> list[dict[str, int]]:
    records: dict[int, dict[str, int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / "status").read_text(encoding="ascii")
            ppid = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("PPid:"))
            rss_line = next((line for line in status.splitlines() if line.startswith("VmRSS:")), None)
            rss = int(rss_line.split()[1]) * 1024 if rss_line else 0
            records[int(entry.name)] = {"ppid": ppid, "rss_bytes": rss}
        except (OSError, StopIteration, ValueError, IndexError):
            continue
    included = {pid}
    changed = True
    while changed:
        changed = False
        for child, info in records.items():
            if info["ppid"] in included and child not in included:
                included.add(child)
                changed = True
    return [{"pid": item, **records[item]} for item in sorted(included) if item in records]


def memory_snapshot(stage: str) -> dict[str, Any]:
    status = _proc_status(os.getpid())
    processes = _process_tree(os.getpid())
    host_available = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                host_available = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    try:
        hwm = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except (AttributeError, OSError):
        hwm = None
    return {
        "stage": stage,
        "pid": os.getpid(),
        "self_status_bytes": status,
        "process_tree_rss_bytes_sum": int(sum(item["rss_bytes"] for item in processes)),
        "process_tree": processes,
        "process_tree_rss_shared_pages_may_be_counted_more_than_once": True,
        "host_memavailable_bytes": host_available,
        "self_peak_rss_bytes": hwm,
    }


def _input_stat(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "device": stat.st_dev,
            "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns}


def _current_source_bindings(*, allow_test_source: bool = False) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    files = {}
    for relative in _SOURCE_PATHS:
        path = root / relative
        _require(path.is_file(), f"Profile source binding is missing a required file: {relative}")
        files[relative] = file_receipt(path)
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RecoveryProbeError("Cannot resolve current repository commit") from error
    _require(len(commit) == 40 and not (set(commit) - set("0123456789abcdef")),
             "Profile source must resolve to a full lowercase Git commit SHA")
    working_tree_clean = not status.strip()
    production_source = root.is_relative_to(Path("/data1")) and working_tree_clean
    _require(production_source or allow_test_source,
             "Formal RAM probes require a clean source worktree under /data1 pinned to this config")
    return {
        "repository": str(root),
        "git_commit": commit,
        "working_tree_clean": working_tree_clean,
        "status_porcelain": status,
        "test_only_untrusted_source": not production_source,
        "files": files,
    }


def _assert_generated_config_binding(
    config_path: Path,
    legacy: Mapping[str, Any],
    *,
    allow_test_source: bool = False,
) -> dict[str, Any]:
    sidecar_path = config_path.parent / "recovery_config_manifest.json"
    sidecar = _read_json(sidecar_path)
    _require(sidecar.get("schema_version") == SCHEMA_VERSION,
             "Config sidecar is not an A33 RAM recovery config")
    receipt = file_receipt(config_path)
    _require(receipt == sidecar.get("recovery_config"), "Generated config differs from its sidecar receipt")
    storage_root = Path(str(sidecar.get("storage_root", ""))).expanduser().resolve()
    run_root = Path(str(sidecar.get("run_root", ""))).expanduser().resolve()
    _require(run_root.is_relative_to(storage_root / "graphormer_recovery"),
             "Recovery run root is outside the dedicated A33 recovery namespace")
    _require(config_path == run_root / "config" / "params.yaml",
             "Generated config is not stored in its dedicated recovery run root")
    _require(Path(str(sidecar.get("runtime_root", ""))).resolve() == run_root / "runtime"
             and Path(str(sidecar.get("ram_probe_output_root", ""))).resolve()
             == run_root / "runtime" / "recovery_ram_profile"
             and Path(str(sidecar.get("output_root", ""))).resolve() == run_root / "output",
             "Recovery sidecar runtime/output paths do not match its run root")
    source_binding = sidecar.get("profile_source_binding")
    _require(isinstance(source_binding, Mapping), "Config sidecar has no pinned profile-source binding")
    _require(not source_binding.get("test_only_untrusted_source") or allow_test_source,
             "A test-only config cannot be used for a real-data RAM profile")
    _require(_current_source_bindings(allow_test_source=allow_test_source) == source_binding,
             "Profile worktree, expected commit, clean state or source hashes differ from the generated config")
    sidecar_source = sidecar.get("source_config")
    _require(isinstance(sidecar_source, Mapping), "Generated config sidecar has no source config receipt")
    source_config_path = sidecar_source.get("path")
    _require(isinstance(source_config_path, str) and source_config_path,
             "Generated config source receipt has no path")
    sidecar_receipt = sidecar.get("configuration_receipt")
    _require(isinstance(sidecar_receipt, Mapping), "Generated config sidecar has no configuration receipt binding")
    configuration_receipt_path = sidecar_receipt.get("path")
    _require(isinstance(configuration_receipt_path, str) and configuration_receipt_path,
             "Generated configuration receipt binding has no path")
    sources = _load_configuration_sources(source_config_path, configuration_receipt_path)
    _receipt_matches_actual(sidecar_source, sources["artifacts"]["params.yaml"],
                            name="Generated Graphormer source config")
    _receipt_matches_actual(sidecar_receipt, sources["receipt_file"],
                            name="Generated configuration receipt")
    sidecar_artifacts = sidecar.get("source_artifacts")
    _require(isinstance(sidecar_artifacts, Mapping)
             and set(sidecar_artifacts) == set(_CONFIGURATION_ARTIFACTS),
             "Generated config sidecar has incomplete source-artifact bindings")
    for name in _CONFIGURATION_ARTIFACTS:
        _receipt_matches_actual(sidecar_artifacts[name], sources["artifacts"][name],
                                name=f"Generated source artifact {name}")
    _assert_configuration_sources_match_legacy(sources, legacy)
    changes = sidecar.get("changes")
    _require(isinstance(changes, Mapping), "Generated config sidecar has no execution change binding")
    recorded_execution = changes.get("model.graphormer_execution")
    _require(isinstance(recorded_execution, Mapping),
             "Generated config sidecar has no Graphormer execution settings")
    execution_settings = _registered_execution_settings(recorded_execution.get("activation_checkpoint"))
    _require(dict(recorded_execution) == execution_settings,
             "Generated config sidecar has an unregistered Graphormer execution variant")
    value = _read_yaml(config_path)
    _validate_a33_recipe(value, expected_execution_settings=execution_settings)
    _validate_formal_train_guard(value)
    _require(Path(str(_get(value, "storage", "root"))).expanduser().resolve() == storage_root,
             "Generated config storage root differs from its sidecar")
    _require(Path(str(_get(value, "general", "save_dir"))).expanduser().resolve() == run_root / "output"
             and Path(str(_get(value, "data", "cache_path"))).expanduser().resolve()
             == run_root / "cache" / "tokens"
             and Path(str(_get(value, "data", "pubchem_cache_path"))).expanduser().resolve()
             == run_root / "cache" / "pubchem",
             "Generated output/cache paths are not isolated under the recovery run root")
    for path, suffix in _OPTIONAL_OUTPUT_PATHS.items():
        if _has_path(value, path):
            _require(Path(str(_get(value, *path))).expanduser().resolve() == run_root / suffix,
                     f"Generated {'.'.join(path)} is not isolated under the recovery run root")
    _require(_get(value, "train", "align", "num_workers") == 0
             and _get(value, "retrieval_validation", "num_workers") == 0,
             "Recovery profile requires train and validation DataLoader num_workers=0")
    for path in (("train", "align", "graphormer_relations"),
                 ("retrieval_validation", "graphormer_relations")):
        _require(_get(value, *path, "cache_max_bytes") == RELATION_CACHE_BYTES,
                 f"Recovery profile requires a 64 MiB relation cache at {'.'.join(path)}")
    return {"config": value, "sidecar": sidecar, "receipt": receipt,
            "execution_settings": execution_settings}


def _verify_legacy_bindings(
    legacy: Mapping[str, Any],
    *,
    data_path: Path,
    candidate_input: Path,
    config_sidecar: Mapping[str, Any],
    allow_test_source: bool = False,
) -> dict[str, Any]:
    from SpecEmbedding.utils.graphormer_chunk_probe import verify_legacy_source_bindings

    _require(legacy.get("schema_version") == 2 and legacy.get("state") == "prepared"
             and legacy.get("formal_result") is False
             and legacy.get("test_evaluated") is False
             and legacy.get("formal_checkpoint_reusable") is False,
             "Legacy A33 manifest is not an inert, nonformal prepared record")
    inputs = legacy.get("inputs")
    _require(isinstance(inputs, Mapping), "Legacy A33 manifest has no inputs binding")
    _require(Path(str(inputs.get("data_path", ""))).expanduser().resolve() == data_path,
             "Data path differs from the A33 source manifest")
    bound_candidate = inputs.get("candidate_training_input", {})
    _require(isinstance(bound_candidate, Mapping)
             and Path(str(bound_candidate.get("path", ""))).expanduser().resolve() == candidate_input,
             "Candidate input differs from the A33 source manifest")
    source_artifacts = config_sidecar.get("source_artifacts")
    _require(isinstance(source_artifacts, Mapping)
             and set(source_artifacts) == set(_CONFIGURATION_ARTIFACTS),
             "Generated config sidecar has incomplete source-artifact bindings")
    for name in _CONFIGURATION_ARTIFACTS:
        binding = source_artifacts[name]
        _require(isinstance(binding, Mapping), f"Generated source artifact receipt is invalid: {name}")
        actual = file_receipt(str(binding.get("path", "")))
        _receipt_matches_actual(binding, actual, name=f"Generated source artifact {name}")
    _receipt_matches_actual(inputs.get("config"), source_artifacts["probe_params.yaml"],
                            name="A33 GINE parent config")
    _receipt_matches_actual(inputs.get("graphormer_config"), source_artifacts["graphormer.json"],
                            name="A33 Graphormer config")
    source = verify_legacy_source_bindings(
        legacy, require_original_worktree=not allow_test_source,
    )
    return {"inputs": dict(inputs), "legacy_source_bindings": source}


def _validate_config_against_legacy(
    config: Mapping[str, Any],
    legacy: Mapping[str, Any],
    *,
    expected_execution_settings: Mapping[str, Any] = EXECUTION_SETTINGS,
) -> None:
    from SpecEmbedding.models_graphormer import normalize_graphormer_config

    parent = copy.deepcopy(dict(_get(config, "model")))
    parent["type"] = "gine"
    parent.pop("graphormer", None)
    parent.pop("graphormer_execution", None)
    graph = normalize_graphormer_config(dict(_get(config, "model", "graphormer")),
                                        parent_mol_config=parent["mol_encoder"])
    _require(graph == legacy.get("graphormer_config"),
             "Generated A33 Graphormer model config differs from the source manifest")
    _require(parent == legacy.get("parent_model_config"),
             "Generated A33 shared model config differs from the source manifest")
    _require(_get(config, "augmentation") == legacy.get("augmentation_config"),
             "Generated A33 augmentation config differs from the source manifest")
    _require(_get(config, "data", "tokenizer") == legacy.get("tokenizer_config"),
             "Generated A33 tokenizer config differs from the source manifest")
    _require(_get(config, "fulltrain", "expected_counts") == legacy.get("expected_counts")
             and _get(config, "fulltrain", "exclude_val_query_indices") == legacy.get("exclude_val_query_indices"),
             "Generated A33 config changed full-split counts or validation exclusions")
    _require(_get(config, "train", "align", "candidate_supervision") == legacy.get("candidate_settings"),
             "Generated A33 config changed the candidate supervision protocol")
    expected_execution = _registered_execution_settings(
        expected_execution_settings.get("activation_checkpoint"),
    )
    _require(dict(expected_execution_settings) == expected_execution,
             "Expected A33 execution binding is not a registered checkpoint variant")
    actual_execution = _get(config, "model", "graphormer_execution")
    _require(isinstance(actual_execution, Mapping)
             and type(actual_execution.get("activation_checkpoint")) is bool
             and dict(actual_execution) == expected_execution,
             "Generated A33 execution config differs from its sidecar-bound checkpoint variant")


def load_verified_recovery_bindings(
    config_path: str | Path,
    legacy_manifest_path: str | Path,
    data_path: str | Path,
    candidate_training_input_path: str | Path,
    *,
    allow_test_source: bool = False,
) -> dict[str, Any]:
    """Load only the small bound config/manifest documents for a recovery run.

    The legacy manifest's prepared tensor payload is intentionally never opened.
    Formal use keeps the original fixed-worktree/source checks fail closed;
    synthetic tests must opt into their test-only source binding explicitly.
    """

    config_file = Path(config_path).expanduser().resolve()
    manifest_file = Path(legacy_manifest_path).expanduser().resolve()
    data = Path(data_path).expanduser().resolve()
    candidate_input = Path(candidate_training_input_path).expanduser().resolve()
    legacy = _read_json(manifest_file)
    config_binding = _assert_generated_config_binding(
        config_file, legacy, allow_test_source=allow_test_source,
    )
    legacy_binding = _verify_legacy_bindings(
        legacy,
        data_path=data,
        candidate_input=candidate_input,
        config_sidecar=config_binding["sidecar"],
        allow_test_source=allow_test_source,
    )
    _validate_config_against_legacy(
        config_binding["config"], legacy,
        expected_execution_settings=config_binding["execution_settings"],
    )
    return {
        "config": config_binding["config"],
        "legacy": legacy,
        "config_binding": config_binding,
        "legacy_binding": legacy_binding,
        "config_path": str(config_file),
        "legacy_manifest_path": str(manifest_file),
        "data_path": str(data),
        "candidate_training_input_path": str(candidate_input),
    }


def _relation_settings_for_profile(legacy: Mapping[str, Any], fingerprint: str) -> dict[str, Any]:
    source = legacy.get("relation_settings")
    _require(isinstance(source, Mapping), "A33 source manifest has no relation settings")
    return {
        "max_distance": int(source["max_distance"]),
        "max_degree": int(source["max_degree"]),
        "max_hops": int(source["max_hops"]),
        "backend": str(source["backend"]),
        "source_fingerprint": fingerprint,
        "schema_version": str(source["schema_version"]),
    }


def _case_selection(context: Mapping[str, Any], case: str) -> tuple[dict[str, Any], int]:
    import numpy as np

    from SpecEmbedding.utils.graphormer_chunk_probe import _sampler_batch
    from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler

    dataset = context["candidate_dataset"]
    if case == "canonical":
        sampler = MassBlockBatchSampler(
            context["masses"], batch_size=128, block_size=32, seed=42
        )
        indices = next(iter(sampler))
        raw = dataset.raw_query_indices[np.asarray(indices, dtype=np.int64)]
        audit = dict(sampler.last_audit)
        audit["batch_position"] = 0
        audit["dataset_indices"] = [int(value) for value in indices]
        audit["raw_query_indices"] = [int(value) for value in raw]
        audit["raw_query_indices_sha256"] = hashlib.sha256(
            np.asarray(raw, dtype="<i8").tobytes()
        ).hexdigest()
        audit["registered_case"] = "canonical first batch of sampler epoch 1"
        return audit, 1
    _require(case in TAIL_CASES, f"Unsupported selected case: {case}")
    settings = TAIL_CASES[case]
    audit = _sampler_batch(
        context["masses"],
        dataset.raw_query_indices,
        raw_query_index=settings["raw_query_index"],
        dataset_epoch=settings["dataset_epoch"],
    )
    audit["registered_case"] = case
    audit["registered_original_nodes_from_prior_manifest"] = settings["registered_original_nodes"]
    return audit, settings["dataset_epoch"]


def _production_loader_batch(dataset: Any, indices: list[int], *, epoch: int) -> Any:
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn

    dataset.set_epoch(epoch)
    loader = DataLoader(
        dataset,
        batch_sampler=[list(indices)],
        num_workers=0,
        collate_fn=candidate_align_collate_fn,
    )
    _require(loader.num_workers == 0, "RAM probe unexpectedly created DataLoader workers")
    iterator = iter(loader)
    batch = next(iterator)
    try:
        next(iterator)
    except StopIteration:
        pass
    else:  # pragma: no cover - a one-entry batch sampler should end here
        raise RecoveryProbeError("Selected-case DataLoader yielded more than one logical batch")
    del iterator, loader
    _require(all(tensor.device.type == "cpu" for tensor in _all_tensors(batch)),
             "CPU RAM probe produced a non-CPU tensor")
    return batch


def _all_tensors(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from _all_tensors(getattr(value, field.name))
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from _all_tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _all_tensors(child)
    elif hasattr(value, "keys") and callable(value.keys):
        for key in value.keys():
            yield from _all_tensors(value[key])


def _cache_stats(context: Mapping[str, Any]) -> dict[str, Any]:
    dataset = context["candidate_dataset"]
    return {
        "candidate_graph_cache_entries": len(dataset._graphs),
        "base_graph_cache_entries": len(dataset.base._mol_cache),
        "relation_cache": context["relation_cache"].stats(),
        "candidate_pool_cache_entries": len(context["candidates"]._pool_cache),
    }


def _save_batch(batch: Any, *, output_root: Path) -> dict[str, Any]:
    import torch

    path = output_root / "selected_batch_cpu.pt"
    _require(not path.exists(), f"Refusing existing temporary batch payload: {path}")
    started = time.perf_counter()
    torch.save(batch, path)
    write_seconds = time.perf_counter() - started
    return {
        "path": str(path),
        "serialized_bytes": int(path.stat().st_size),
        "serialized_file_sha256": sha256_file(path),
        "write_seconds": write_seconds,
    }


def _strict_reload_release(path: Path, *, expected_sha: str) -> dict[str, Any]:
    import torch

    from SpecEmbedding.data.datasets_candidates import CandidateAlignmentBatch

    started = time.perf_counter()
    restored = torch.load(path, map_location="cpu", weights_only=False)
    reload_seconds = time.perf_counter() - started
    _require(isinstance(restored, CandidateAlignmentBatch),
             "CPU payload reload did not restore the production candidate batch type")
    _require(batch_sha256(restored) == expected_sha,
             "Strict CPU serialization reload changed the selected batch")
    _require(all(tensor.device.type == "cpu" for tensor in _all_tensors(restored)),
             "Strict reload moved a batch tensor off CPU")
    del restored
    gc.collect()
    after_reload_release = memory_snapshot("selected_batch_released_after_strict_reload")
    path.unlink()
    return {
        "path": str(path),
        "strict_reload_seconds": reload_seconds,
        "strict_reload_batch_sha256": expected_sha,
        "memory_after_reload_release": after_reload_release,
        "payload_removed_after_check": not path.exists(),
    }


def _run_window(context: Mapping[str, Any], *, batches: int, epoch: int) -> dict[str, Any]:
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
    from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler

    dataset = context["candidate_dataset"]
    dataset.set_epoch(epoch)
    sampler = MassBlockBatchSampler(context["masses"], batch_size=128, block_size=32, seed=42)
    sampler.epoch = epoch - 1
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0,
                        collate_fn=candidate_align_collate_fn)
    _require(loader.num_workers == 0, "Bounded full-train loader must have num_workers=0")
    iterator = iter(loader)
    records = []
    for position in range(batches):
        try:
            fetch_started = time.perf_counter()
            batch = next(iterator)
            fetch_seconds = time.perf_counter() - fetch_started
        except StopIteration:
            break
        counts = _batch_counts(batch)
        _require(counts["logical_queries"] == 128 and counts["negative_graphs"] == 128 * 16,
                 "Full-train window contains a batch outside the registered 128x16 protocol")
        records.append({
            "position": position,
            "fetch_seconds": fetch_seconds,
            "sampler_epoch": sampler.last_audit["epoch"],
            "counts": counts,
            "batch_sha256": batch_sha256(batch),
            "memory": memory_snapshot(f"window_batch_{position + 1}_held"),
            "cache_stats": _cache_stats(context),
        })
        del batch
        gc.collect()
        records[-1]["memory_after_release"] = memory_snapshot(f"window_batch_{position + 1}_released")
    del iterator, loader, sampler
    return {
        "bounded_batches": len(records),
        "full_training_queries": FULL_TRAIN_QUERIES,
        "fraction_of_full_epoch_queries": sum(row["counts"]["logical_queries"] for row in records)
        / FULL_TRAIN_QUERIES,
        "records": records,
        "limitation": "bounded RAM diagnostic window only; it does not shorten formal training",
    }


def run_ram_profile(
    *,
    output_root: str | Path,
    config_path: str | Path,
    source_manifest_path: str | Path,
    data_path: str | Path,
    candidate_training_input_path: str | Path,
    case: str,
    window_batches: int = 8,
    candidate_graph_cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Profile one registered case plus a small full-train loader window on CPU."""

    import torch

    from SpecEmbedding.utils.graphormer_chunk_probe import build_candidate_context

    _require(case in {"canonical", *TAIL_CASES}, "Selected case must be canonical, tail350 or tail391")
    _require(type(window_batches) is int and 0 <= window_batches <= 16,
             "RAM diagnostic window must contain between 0 and 16 full logical batches")
    root = Path(output_root).expanduser().resolve()
    _require(root.is_absolute() and not root.is_relative_to(Path("/home")),
             "RAM probe output must be absolute and outside /home")
    _require(not root.exists(), f"Refusing an existing RAM probe output root: {root}")
    data = Path(data_path).expanduser().resolve()
    candidate_input = Path(candidate_training_input_path).expanduser().resolve()
    config_file = Path(config_path).expanduser().resolve()
    manifest_file = Path(source_manifest_path).expanduser().resolve()
    _require(data.is_dir() and not data.is_relative_to(Path("/home")),
             "MassSpecGym input must be an external existing directory")
    _require(candidate_input.is_file() and not candidate_input.is_relative_to(Path("/home")),
             "Candidate training input must be an external existing file")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    rng_initialization = _seed_cpu_rng(42)
    _require(not torch.cuda.is_initialized(), "CPU RAM probe must not initialize CUDA")

    started = time.perf_counter()
    memory_records = [memory_snapshot("process_start_before_data_load")]
    legacy = _read_json(manifest_file)  # Small provenance only; never load prepared_inputs.pt.
    config_binding = _assert_generated_config_binding(config_file, legacy)
    _require(root == Path(str(config_binding["sidecar"]["ram_probe_output_root"])).expanduser().resolve(),
             "RAM probe output must use the generated config's dedicated profile-output path")
    config_value = config_binding["config"]
    input_binding = _verify_legacy_bindings(
        legacy, data_path=data, candidate_input=candidate_input,
        config_sidecar=config_binding["sidecar"],
    )
    _validate_config_against_legacy(
        config_value, legacy, expected_execution_settings=config_binding["execution_settings"],
    )
    if candidate_graph_cache_path is not None:
        _require(_get(config_value, "model", "type") == "graphormer",
                 "Candidate graph-cache profiling is restricted to the Graphormer model")
        _require(_get(config_value, "train", "align", "num_workers") == 0,
                 "Candidate graph-cache profiling requires train num_workers=0")
    try:
        from SpecEmbedding.utils.graphormer_relations import GraphormerRelationCache, GraphormerRelationSettings
        runtime = _get(config_value, "train", "align", "graphormer_relations")
        graph = _get(config_value, "model", "graphormer")
        relation_settings = GraphormerRelationSettings(
            max_distance=graph["max_distance"], max_degree=graph["max_degree"], max_hops=graph["max_hops"],
            backend=runtime["backend"], source_fingerprint=runtime["source_fingerprint"],
            schema_version=runtime["schema_version"],
        )
        relation_cache_probe = GraphormerRelationCache(relation_settings, max_bytes=runtime["cache_max_bytes"])
    except (KeyError, TypeError, ValueError) as error:
        raise RecoveryProbeError("Generated config cannot bind the current Graphormer relation implementation") from error
    current_fingerprint = relation_cache_probe.implementation_fingerprint
    _require(current_fingerprint == runtime["source_fingerprint"],
             "Config relation source fingerprint differs from the current graphormer_relations.py")
    relation_settings_raw = _relation_settings_for_profile(legacy, current_fingerprint)
    legacy_for_context = dict(legacy)
    legacy_for_context["relation_settings"] = relation_settings_raw
    current_sources_before = _current_source_bindings()
    dataset_manifest = data / "dataset_manifest.json"
    candidate_receipt_before = file_receipt(candidate_input)
    dataset_manifest_before = file_receipt(dataset_manifest)
    candidate_receipt_json = _read_json(candidate_input)
    provenance = candidate_receipt_json.get("provenance")
    _require(isinstance(provenance, Mapping), "Candidate receipt has no metadata provenance")
    candidate_metadata = Path(str(provenance.get("path", ""))).expanduser().resolve()
    candidate_metadata_before = file_receipt(candidate_metadata)
    _require(candidate_metadata_before["sha256"] == provenance.get("sha256"),
             "Candidate metadata file differs from its receipt SHA")
    _require(dataset_manifest_before["sha256"] == legacy.get("fulltrain_audit", {}).get("dataset_manifest_sha256"),
             "MassSpecGym manifest differs from the source A33 full-train audit")
    data_inputs_before = {
        "dataset_manifest": dataset_manifest_before,
        "train_pickle_stat": _input_stat(data / "train.pkl"),
        "val_pickle_stat": _input_stat(data / "val.pkl"),
        "candidate_training_input": candidate_receipt_before,
        "candidate_metadata": candidate_metadata_before,
    }
    root.mkdir(parents=True, exist_ok=False)
    (root / "scratch").mkdir()
    memory_records.append(memory_snapshot("before_full_train_context_build"))

    legacy_for_context["candidate_settings"] = copy.deepcopy(legacy["candidate_settings"])
    context = build_candidate_context(
        data_path=data,
        candidate_input=candidate_input,
        legacy=legacy_for_context,
        relation_cache_bytes=RELATION_CACHE_BYTES,
        base_graph_cache_size=int(legacy["base_graph_cache_size"]),
        candidate_graph_cache_path=candidate_graph_cache_path,
    )
    candidate_graph_cache_binding = context.get("candidate_graph_cache_binding")
    candidate_graph_cache_load_seconds = context.get("candidate_graph_cache_load_seconds", 0.0)
    if candidate_graph_cache_binding is not None:
        from SpecEmbedding.utils.candidate_graph_cache import verify_candidate_graph_cache_stable

        data_inputs_before["candidate_graph_cache"] = verify_candidate_graph_cache_stable(
            candidate_graph_cache_binding,
        )
    memory_records.append(memory_snapshot("full_train_context_ready"))
    audit = context["fulltrain_audit"]
    _require(audit.get("expected_epoch_counts") == {
        "train": FULL_TRAIN_QUERIES, "val": FULL_VALIDATION_QUERIES,
    }, "Fresh tokenization did not retain the full 194119/19423 train/validation denominators")
    _require(audit.get("formal_fulltrain") is True
             and audit.get("validation_exclusion_report", {}).get("query_indices") == EXPECTED_EXCLUSIONS,
             "Fresh data audit does not preserve formal full-train exclusions")
    _require(len(context["candidate_dataset"]) == FULL_TRAIN_QUERIES,
             "Production candidate dataset lost full train queries")

    selection, epoch = _case_selection(context, case)
    indices = [int(value) for value in selection["dataset_indices"]]
    dataset = context["candidate_dataset"]
    dataset.set_epoch(epoch)
    rng_before = _capture_cpu_rng()
    batch = _production_loader_batch(dataset, indices, epoch=epoch)
    rng_after_first = _capture_cpu_rng()
    selected_sha = batch_sha256(batch)
    selected_summary = _batch_counts(batch)
    _require(selected_summary["logical_queries"] == 128 and selected_summary["negative_graphs"] == 128 * 16,
             "Production loader changed the registered logical batch or negative budget")
    selected_memory = memory_snapshot("selected_case_batch_held")
    selected_inventory = _tensor_inventory(batch)
    selected_cache_stats = _cache_stats(context)
    serialization = _save_batch(batch, output_root=root / "scratch")
    del batch
    gc.collect()
    serialization["memory_after_first_release"] = memory_snapshot("selected_batch_released_after_save")
    memory_records.append(serialization["memory_after_first_release"])
    serialization.update(_strict_reload_release(Path(serialization["path"]), expected_sha=selected_sha))
    memory_records.append(serialization["memory_after_reload_release"])

    _restore_cpu_rng(rng_before)
    replay_batch = _production_loader_batch(dataset, indices, epoch=epoch)
    replay_post_rng = _capture_cpu_rng()
    replay_sha = batch_sha256(replay_batch)
    replay_memory = memory_snapshot("selected_case_rng_replay_batch_held")
    rng_comparison = _assert_replay_matches(selected_sha, replay_sha, rng_after_first, replay_post_rng)
    del replay_batch
    gc.collect()
    replay_release_memory = memory_snapshot("selected_case_rng_replay_batch_released")
    replay = {
        "first_batch_sha256": selected_sha,
        "replayed_batch_sha256": replay_sha,
        "same_batch": True,
        "first_post_rng_sha256": _cpu_rng_state_digests(rng_after_first),
        "replayed_post_rng_sha256": _cpu_rng_state_digests(replay_post_rng),
        "post_rng_stream_comparison": rng_comparison,
        "same_cpu_rng_state_after_replay": True,
        "first_pass_cache_stats": selected_cache_stats,
        "replay_cache_stats": _cache_stats(context),
        "memory_held": replay_memory,
        "memory_after_release": replay_release_memory,
        "scope": "same config, same num_workers=0 and same worker RNG state; not bitwise comparison to the old four-worker run",
    }
    memory_records.append(memory_snapshot("selected_case_batch_released"))

    window = _run_window(context, batches=window_batches, epoch=epoch)
    memory_records.append(memory_snapshot("bounded_full_train_loader_window_complete"))

    candidate_graph_cache_after = None
    if candidate_graph_cache_binding is not None:
        from SpecEmbedding.utils.candidate_graph_cache import verify_candidate_graph_cache_stable

        candidate_graph_cache_after = verify_candidate_graph_cache_stable(candidate_graph_cache_binding)

    cache_final = _cache_stats(context)
    data_before_release_memory = memory_snapshot("full_train_context_held_before_cache_release")
    dataset.base._mol_cache.clear()
    dataset._graphs.clear()
    context["relation_cache"].clear()
    memory_records.append(memory_snapshot("dataset_caches_cleared_context_still_held"))
    del dataset, context
    gc.collect()
    memory_records.append(memory_snapshot("full_train_context_released"))

    data_inputs_after = {
        "dataset_manifest": file_receipt(dataset_manifest),
        "train_pickle_stat": _input_stat(data / "train.pkl"),
        "val_pickle_stat": _input_stat(data / "val.pkl"),
        "candidate_training_input": file_receipt(candidate_input),
        "candidate_metadata": file_receipt(candidate_metadata),
    }
    if candidate_graph_cache_binding is not None:
        from SpecEmbedding.utils.candidate_graph_cache import verify_candidate_graph_cache_stable

        cache_after = verify_candidate_graph_cache_stable(candidate_graph_cache_binding)
        data_inputs_after["candidate_graph_cache"] = cache_after
    _require(data_inputs_after == data_inputs_before,
             "One or more input receipts or source-file stats changed during the bounded RAM probe")
    current_sources_after = _current_source_bindings()
    _require(current_sources_after == current_sources_before,
             "Active source changed while the bounded RAM probe was running")
    _require(not torch.cuda.is_initialized(), "CPU RAM probe unexpectedly initialized CUDA")
    output_manifest = {
        "schema_version": SCHEMA_VERSION,
        "state": "cpu_ram_profile_complete_nonformal",
        "formal_result": False,
        "formal_checkpoint_reusable": False,
        "test_evaluated": False,
        "model_constructed": False,
        "forward_or_training_performed": False,
        "cuda_initialized": False,
        "runtime_root": str(root),
        "elapsed_seconds": time.perf_counter() - started,
        "case": case,
        "selected_case": {
            "sampler": selection,
            "epoch": epoch,
            "full_training_queries": FULL_TRAIN_QUERIES,
            "full_validation_queries": FULL_VALIDATION_QUERIES,
            "actual_batch_sha256": selected_sha,
            "actual_batch_counts": selected_summary,
            "actual_batch_tensor_inventory": selected_inventory,
            "actual_relation_cache_bytes": RELATION_CACHE_BYTES,
            "memory_while_held": selected_memory,
            "cache_stats_after_first_pass": selected_cache_stats,
            "serialization_release_reload": serialization,
            "rng_replay": replay,
        },
        "fulltrain_audit": audit,
        "candidate_graph_cache_load_seconds": candidate_graph_cache_load_seconds,
        **({"candidate_graph_cache_binding": candidate_graph_cache_binding,
            "candidate_graph_cache_after": candidate_graph_cache_after}
           if candidate_graph_cache_binding is not None else {}),
        "bounded_full_train_loader_window": window,
        "memory_stages": memory_records,
        "cache_stats_before_release": cache_final,
        "memory_before_release": data_before_release_memory,
        "inputs_before": data_inputs_before,
        "inputs_after": data_inputs_after,
        "legacy_manifest": file_receipt(manifest_file),
        "legacy_source_binding": input_binding,
        "generated_config": config_binding["receipt"],
        "current_sources_before": current_sources_before,
        "current_sources_after": current_sources_after,
        "relation_source_fingerprint": current_fingerprint,
        "rng_initialization": rng_initialization,
        "resource_settings": {
            "train_num_workers": 0,
            "validation_num_workers": 0,
            "relation_cache_bytes_per_runtime": RELATION_CACHE_BYTES,
            "main_thread_count": torch.get_num_threads(),
            "inter_op_thread_count": torch.get_num_interop_threads(),
            "max_window_batches": 16,
            "candidate_graph_cache_configured_entries": int(legacy["candidate_settings"]["graph_cache_size"]),
            "base_graph_cache_configured_entries": int(legacy["base_graph_cache_size"]),
        },
        "limitations": [
            "CPU-only bounded RAM diagnostic; no real training, model forward, validation retrieval or CUDA.",
            "The inherited prepared_inputs payload is not opened or hashed; only its small source manifest is read.",
            "The bounded batch window does not change formal full-train or validation denominators.",
            "num_workers=0 retains the registered sampling and augmentation settings but may change RNG scheduling versus four workers.",
            "Tail cases are freshly reconstructed with this process's workerless RNG trajectory; old per-view atom shapes are not asserted.",
            "The bounded window may not fill the 10000-entry candidate/base graph caches, so its RSS peak is not a full-epoch peak guarantee.",
            "Process-tree RSS sums can count shared pages more than once; external run_with_memory_budget supervision remains authoritative for task RSS/headroom.",
        ],
    }
    path = root / "recovery_ram_manifest.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(output_manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return output_manifest
