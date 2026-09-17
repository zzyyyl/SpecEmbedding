#!/usr/bin/env python
"""Prepare and measure the A33 Graphormer resource preflight.

``prepare`` is CPU-only and builds one fixed full-train mass-sampler batch plus
the registered validation molecule inputs.  It also performs one bounded,
same-RNG-state warm replay to measure cache reuse; that replay is not a
cross-epoch hit-rate estimate.  ``measure`` requires an explicit
``cuda:N`` and ``SPECEMBEDDING_REQUIRE_CUDA=1``; it reuses the serialized CPU
batch and calls the production ``CandidateTrainerAlign.training_batch_loss``
for a bounded interleaved A12/A33 resource smoke.

The output is deliberately marked non-formal and is written only below the
dedicated external runtime root.  It does not read test data, evaluate labels,
or produce a checkpoint that can be used by formal training.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch

from SpecEmbedding.config import load_config
from SpecEmbedding.data.datasets_align import AlignGraphDataset
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset
from SpecEmbedding.data.tokenizer import Tokenizer
from SpecEmbedding.models_graphormer import normalize_graphormer_config
from SpecEmbedding.utils.candidate_training import read_candidate_training_input, validate_candidate_settings
from SpecEmbedding.utils.graphormer_probe import (
    FULL_TRAIN_QUERIES,
    MASS_BLOCK_SIZE,
    MASS_SAMPLER_SEED,
    PROBE_BATCH_SIZE,
    PROBE_EPOCH,
    PROBE_NEGATIVE_MAX,
    PROBE_SCHEMA_VERSION,
    build_probe_models,
    fixed_mass_sampler_first_batch,
    prepare_fixed_candidate_batch_with_replay,
    prepare_validation_molecule_batches_with_replay,
    relation_binding,
    require_external_runtime_root,
    require_strict_cuda,
    run_cuda_measurement,
    sha256_file,
    source_bindings,
    validate_complete_candidate_index,
    verify_source_bindings,
    write_json_new,
)
from SpecEmbedding.utils.graphormer_relations import GraphormerRelationCache, GraphormerRelationSettings
from SpecEmbedding.utils.mass_batching import molecular_exact_masses
from SpecEmbedding.utils.massspecgym_v15 import classified_full_spectra

_FORMAL_A12_AUGMENTATION = {
    "prob": 0.5,
    "removal_max": 0.2,
    "removal_intensity": 0.3,
    "rate_intensity": 0.15,
    "node_drop_rate": 0.1,
    "edge_mask_rate": 0.1,
    # A12's runtime snapshot predates this explicit spelling; the dataset's
    # validated default is the same effective independent-row policy.
    "edge_mask_mode": "independent_rows",
}
_FORMAL_A12_SPECTRUM = {
    "embedding_dim": 512,
    "n_head": 16,
    "n_layer": 4,
    "dim_feedward": 512,
    "dim_target": 512,
    "feedward_activation": "selu",
}


def _json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON mapping: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON mapping: {path}")
    return value


def _config_value(config, *names):
    value = config
    for name in names:
        value = getattr(value, name)
    return value


def _resolve_data_path(config, explicit: Path | None) -> Path:
    path = explicit if explicit is not None else Path(_config_value(config, "data", "data_path"))
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"MassSpecGym data directory does not exist: {path}")
    if path.is_relative_to(Path("/home")):
        raise ValueError("Probe data must be on external storage, not /home")
    return path


def _graph_config(path: Path) -> dict:
    graph = _json(path)
    return normalize_graphormer_config(graph)


def _parent_config(config) -> dict:
    parent = _config_value(config, "model").to_dict()
    parent["type"] = "gine"
    parent["mol_encoder"]["graph_policy"] = "rdkit_sanitized"
    return parent


def _validate_formal_a12_context(parent_config: dict, augment_config: dict) -> None:
    """Bind the probe to the original A12 data/spectrum execution path."""
    if not isinstance(parent_config, dict) or parent_config.get("spec_encoder") != _FORMAL_A12_SPECTRUM:
        raise ValueError("Graphormer probe requires the formal A12 spectrum encoder configuration")
    if not isinstance(augment_config, dict):
        raise ValueError("Graphormer probe requires the formal A12 augmentation configuration")
    effective = dict(augment_config)
    effective.setdefault("edge_mask_mode", "independent_rows")
    if effective != _FORMAL_A12_AUGMENTATION:
        raise ValueError("Graphormer probe requires the formal A12 augmentation configuration")


def _validate_formal_a12_candidate_settings(settings: dict) -> None:
    """Require the exact A12 natural-candidate budget and loss weight."""
    validate_candidate_settings(settings)
    if settings["negative_count"] != PROBE_NEGATIVE_MAX:
        raise ValueError("Graphormer probe requires exactly 16 natural negatives")
    if settings["loss_weight"] != 2.0:
        raise ValueError("Graphormer probe requires the formal A12 candidate loss weight 2.0")


def _expected_counts(config) -> dict[str, int]:
    result = _config_value(config, "fulltrain", "expected_counts").to_dict()
    if result != {"train": 194119, "val": 19429, "test": 17556}:
        raise ValueError(f"Probe requires the pinned v1.5 split counts, got {result}")
    return {key: int(value) for key, value in result.items()}


def _exclusions(config) -> list[int]:
    exclusions = list(_config_value(config, "fulltrain", "exclude_val_query_indices"))
    if exclusions != [7686, 7687, 7688, 8464, 8465, 8466]:
        raise ValueError(f"Probe requires the pinned validation exclusions, got {exclusions}")
    return exclusions


def _relation_settings(graph_config: dict, backend: str) -> GraphormerRelationSettings:
    return GraphormerRelationSettings(
        max_distance=graph_config["max_distance"],
        max_degree=graph_config["max_degree"],
        max_hops=graph_config["max_hops"],
        backend=backend,
    )


def _candidate_context(
    *,
    data_path: Path,
    candidate_input: Path,
    expected_counts: dict[str, int],
    exclusions: list[int],
    tokenizer_config: dict,
    parent_config: dict,
    graph_config: dict,
    augment_config: dict,
    relation_backend: str,
    relation_cache_bytes: int,
    base_graph_cache_size: int,
):
    receipt = _json(candidate_input)
    settings = receipt.get("settings")
    _validate_formal_a12_candidate_settings(settings)
    if not settings["enabled"]:
        raise ValueError("Graphormer probe requires enabled natural candidate supervision")
    if "sampling" in settings or "partition_correction" in settings:
        raise ValueError("Graphormer probe is bound to the original uniform natural-candidate recipe")
    _validate_formal_a12_context(parent_config, augment_config)
    candidates, observed_receipt, input_fingerprint = read_candidate_training_input(
        candidate_input, data_path, settings, expected_counts, exclusions,
    )
    index_report = validate_complete_candidate_index(candidates, expected_queries=FULL_TRAIN_QUERIES)
    classified, fulltrain_audit = classified_full_spectra(
        data_path, expected_counts, exclusions, Tokenizer(**tokenizer_config),
    )
    relation_settings = _relation_settings(graph_config, relation_backend)
    relation_cache = GraphormerRelationCache(relation_settings, max_bytes=relation_cache_bytes)
    train_dataset = AlignGraphDataset(
        data=classified["train_data"], keys=classified["train_keys"], n_views=1,
        is_augment=True, graph_cache_size=base_graph_cache_size, full_spectra=True,
        graph_policy=parent_config["mol_encoder"]["graph_policy"], augment_config=augment_config,
        graphormer_settings=relation_settings, graphormer_cache=relation_cache,
    )
    candidate_dataset = CandidateAlignDataset(
        train_dataset, candidates,
        dataset_manifest_sha256=observed_receipt["provenance"]["dataset_manifest_sha256"],
        negative_count=settings["negative_count"], seed=MASS_SAMPLER_SEED,
        graph_cache_size=settings["graph_cache_size"],
    )
    if len(candidate_dataset) != FULL_TRAIN_QUERIES:
        raise ValueError("Probe CandidateAlignDataset lost full training coverage")
    return {
        "candidate_dataset": candidate_dataset,
        "classified": classified,
        "fulltrain_audit": fulltrain_audit,
        "candidates": candidates,
        "candidate_settings": settings,
        "candidate_receipt": observed_receipt,
        "candidate_input_fingerprint": input_fingerprint,
        "index_report": index_report,
        "relation_settings": relation_settings,
        "relation_cache": relation_cache,
        "relation_binding": relation_binding(relation_cache),
    }


def _input_receipt(path: Path) -> dict:
    result = {"path": str(path.resolve())}
    if path.is_file():
        result["sha256"] = sha256_file(path)
        sidecar = path.with_suffix(".json")
        if sidecar != path and sidecar.is_file():
            result["sidecar"] = {"path": str(sidecar.resolve()), "sha256": sha256_file(sidecar)}
    elif path.is_dir():
        for name in ("manifest.json", "audit.json"):
            candidate = path / name
            if candidate.exists():
                result[name] = {"path": str(candidate.resolve()), "sha256": sha256_file(candidate)}
    else:
        raise ValueError(f"Probe input does not exist: {path}")
    return result


def _verify_input_receipt(manifest: dict, name: str) -> Path:
    expected = manifest["inputs"].get(name)
    if not isinstance(expected, dict) or "path" not in expected:
        raise ValueError(f"Probe manifest is missing the bound {name} input receipt")
    path = Path(expected["path"])
    if _input_receipt(path) != expected:
        raise ValueError(f"Bound {name} input changed after CPU preparation")
    return path


def _prepare(args, config) -> None:
    runtime = require_external_runtime_root(args.runtime_root)
    if runtime.exists():
        raise ValueError(f"Refusing an existing probe runtime root: {runtime}")
    runtime.mkdir(parents=True, exist_ok=False)
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise ValueError(f"Probe configuration does not exist: {config_path}")
    data_path = _resolve_data_path(config, args.data_path)
    candidate_input = args.candidate_training_input.expanduser().resolve()
    if not candidate_input.is_file():
        raise ValueError(f"Candidate training receipt does not exist: {candidate_input}")
    validation_index = args.validation_index.expanduser().resolve()
    validation_graph_cache = args.validation_graph_cache.expanduser().resolve()
    graph_config = _graph_config(args.graphormer_config.expanduser().resolve())
    parent_config = _parent_config(config)
    expected_counts, exclusions = _expected_counts(config), _exclusions(config)
    tokenizer_config = _config_value(config, "data", "tokenizer").to_dict()
    augment_config = _config_value(config, "augmentation").to_dict()
    candidate_settings = _json(candidate_input)["settings"]
    context = _candidate_context(
        data_path=data_path, candidate_input=candidate_input, expected_counts=expected_counts,
        exclusions=exclusions, tokenizer_config=tokenizer_config, parent_config=parent_config,
        graph_config=graph_config, augment_config=augment_config,
        relation_backend=args.relation_backend, relation_cache_bytes=args.relation_cache_bytes,
        base_graph_cache_size=args.base_graph_cache_size,
    )
    smiles = [context["classified"]["train_data"][key][offset]["smiles"]
              for key, offset in context["candidate_dataset"].base._spectrum_indices]
    masses = molecular_exact_masses(smiles)
    query_indices = fixed_mass_sampler_first_batch(masses)
    torch.random.default_generator.manual_seed(MASS_SAMPLER_SEED)
    np.random.seed(MASS_SAMPLER_SEED)
    random.seed(MASS_SAMPLER_SEED)
    candidate_batch, candidate_report = prepare_fixed_candidate_batch_with_replay(
        context["candidate_dataset"], query_indices, epoch=PROBE_EPOCH,
    )
    # Keep validation relation preparation independent from the training cache:
    # the validation cold pass must start empty, just as the formal train/val
    # datasets use separate cache instances.
    validation_relation_cache = GraphormerRelationCache(
        context["relation_settings"], max_bytes=args.relation_cache_bytes,
    )
    validation_relation_binding = relation_binding(validation_relation_cache)
    if validation_relation_binding != context["relation_binding"]:
        raise ValueError("Training and validation relation bindings differ")
    eval_batch, tail_batch, validation_report = prepare_validation_molecule_batches_with_replay(
        validation_index, validation_graph_cache, data_path,
        expected_counts=expected_counts, exclusions=exclusions, tokenizer_config=tokenizer_config,
        relation_settings=context["relation_settings"], relation_cache=validation_relation_cache,
    )
    validation_cache_before = validation_report["relation_cache"]["before"]
    if any(validation_cache_before[name] != 0 for name in ("entries", "bytes_used", "hits", "misses")):
        raise ValueError("Validation relation cold pass did not start with an empty cache")
    source_binding = source_bindings()
    prepared_relation_binding = context["relation_binding"]
    prepared = runtime / "prepared_inputs.pt"
    torch.save({
        "candidate_batch": candidate_batch,
        "eval_batch": eval_batch,
        "tail_batch": tail_batch,
        "relation_binding": prepared_relation_binding,
    }, prepared)
    manifest = {
        "schema_version": PROBE_SCHEMA_VERSION,
        "state": "prepared",
        "formal_result": False,
        "test_evaluated": False,
        "formal_checkpoint_reusable": False,
        "runtime_root": str(runtime),
        "prepared_inputs": {"path": str(prepared), "sha256": sha256_file(prepared)},
        "source_bindings": source_binding,
        "params_sha256": source_binding["params_sha256"],
        "inputs": {
            "config": _input_receipt(config_path),
            "data_path": str(data_path),
            "candidate_training_input": _input_receipt(candidate_input),
            "validation_index": _input_receipt(validation_index),
            "validation_graph_cache": _input_receipt(validation_graph_cache),
            "graphormer_config": _input_receipt(args.graphormer_config.expanduser().resolve()),
        },
        "expected_counts": expected_counts,
        "exclude_val_query_indices": exclusions,
        "tokenizer_config": tokenizer_config,
        "augmentation_config": augment_config,
        "parent_model_config": parent_config,
        "graphormer_config": graph_config,
        "fulltrain_audit": context["fulltrain_audit"],
        "candidate_settings": candidate_settings,
        "relation_settings": context["relation_settings"].as_dict(),
        "relation_binding": prepared_relation_binding,
        "validation_relation_binding": validation_relation_binding,
        "relation_cache_bytes": args.relation_cache_bytes,
        "base_graph_cache_size": args.base_graph_cache_size,
        "probe_registration": {
            "mass_sampler_seed": MASS_SAMPLER_SEED,
            "mass_block_size": MASS_BLOCK_SIZE,
            "logical_batch": PROBE_BATCH_SIZE,
            "negative_max": PROBE_NEGATIVE_MAX,
            "epoch": PROBE_EPOCH,
            "tail_molecule_index": 88261,
            "tail_node_count": 309,
            "tail_batch_size": 512,
            "eval_molecule_batch": 512,
        },
        "candidate_index": context["index_report"],
        "candidate_batch": candidate_report,
        "validation_molecule_batches": validation_report,
        "input_sha256": {"candidate_receipt": sha256_file(candidate_input)},
    }
    write_json_new(runtime / "probe_manifest.json", manifest)
    print(json.dumps({"state": "prepared", "runtime_root": str(runtime),
                      "candidate_batch": candidate_report["batch"],
                      "prepared_inputs": str(prepared)}, indent=2))


def _measure(args) -> None:
    runtime = require_external_runtime_root(args.runtime_root, must_exist=True)
    manifest_path = runtime / "probe_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing CPU preparation manifest: {manifest_path}")
    manifest = _json(manifest_path)
    if (manifest.get("schema_version") != PROBE_SCHEMA_VERSION
            or manifest.get("state") != "prepared"
            or manifest.get("formal_checkpoint_reusable") is not False):
        raise ValueError("Probe manifest is not a non-formal prepared input")
    source_binding = verify_source_bindings(manifest.get("source_bindings"))
    if manifest.get("params_sha256") != source_binding["params_sha256"]:
        raise ValueError("Probe params binding differs from the CPU preparation manifest")
    prepared = Path(manifest["prepared_inputs"]["path"])
    if sha256_file(prepared) != manifest["prepared_inputs"]["sha256"]:
        raise ValueError("Prepared probe input fingerprint changed")
    report_path = runtime / "resource_report.json"
    if report_path.exists():
        raise ValueError(f"Refusing an existing probe result: {report_path}")
    device = require_strict_cuda(args.device)
    candidate_input = _verify_input_receipt(manifest, "candidate_training_input")
    for input_name in ("config", "validation_index", "validation_graph_cache", "graphormer_config"):
        _verify_input_receipt(manifest, input_name)
    payload = torch.load(prepared, map_location="cpu", weights_only=False)
    if (payload.get("relation_binding") != manifest.get("relation_binding")
            or manifest.get("validation_relation_binding") != manifest.get("relation_binding")):
        raise ValueError("Prepared relations differ from their manifest implementation binding")
    candidate_batch, eval_batch, tail_batch = payload["candidate_batch"], payload["eval_batch"], payload["tail_batch"]
    if (int(eval_batch.num_graphs) != manifest["probe_registration"]["eval_molecule_batch"]
            or int(tail_batch.num_graphs) != manifest["probe_registration"]["tail_batch_size"]):
        raise ValueError("Prepared validation molecule batches differ from their registered sizes")
    from SpecEmbedding.utils.graphormer_probe import summarize_candidate_batch

    batch_summary = summarize_candidate_batch(candidate_batch)
    if batch_summary.as_dict() != manifest["candidate_batch"]["batch"]:
        raise ValueError("Prepared candidate batch counts differ from its CPU manifest")
    config_parent = manifest["parent_model_config"]
    graph_config = manifest["graphormer_config"]
    data_path = require_external_runtime_root(manifest["inputs"]["data_path"], must_exist=True)
    context = _candidate_context(
        data_path=data_path, candidate_input=candidate_input,
        expected_counts=manifest["expected_counts"], exclusions=manifest["exclude_val_query_indices"],
        tokenizer_config=manifest["tokenizer_config"], parent_config=config_parent,
        graph_config=graph_config, augment_config=manifest["augmentation_config"],
        relation_backend=manifest["relation_settings"]["backend"],
        relation_cache_bytes=manifest["relation_cache_bytes"],
        base_graph_cache_size=manifest["base_graph_cache_size"],
    )
    if context["fulltrain_audit"] != manifest.get("fulltrain_audit"):
        raise ValueError("Fresh full-train audit differs from the CPU preparation manifest")
    if context["relation_binding"] != manifest.get("relation_binding"):
        raise ValueError("Graphormer relation implementation/backend changed after CPU preparation")
    a12, a33, model_report = build_probe_models(
        config_parent, graph_config, construction_seed=manifest["probe_registration"]["mass_sampler_seed"],
    )
    trainer_dirs = (runtime / "trainer_a12", runtime / "trainer_a33")
    if any(path.exists() for path in trainer_dirs):
        raise ValueError("Refusing existing probe trainer directories")
    from SpecEmbedding.utils.graphormer_probe import _new_trainer

    trainer_a12 = _new_trainer(a12, context["candidate_dataset"],
                               device, trainer_dirs[0], manifest["candidate_settings"]["loss_weight"])
    trainer_a33 = _new_trainer(a33, context["candidate_dataset"],
                               device, trainer_dirs[1], manifest["candidate_settings"]["loss_weight"])
    cuda_report = run_cuda_measurement(
        a12=a12, a33=a33, trainer_a12=trainer_a12, trainer_a33=trainer_a33,
        candidate_batch=candidate_batch, eval_batch=eval_batch, tail_batch=tail_batch,
        device=device, lr=1e-4, weight_decay=1e-4,
        warmup_steps=args.warmup_steps, measure_steps=args.measure_steps,
        seed=manifest["probe_registration"]["mass_sampler_seed"],
    )
    report = {
        "schema_version": PROBE_SCHEMA_VERSION,
        "state": cuda_report["state"],
        "mode": "strict_cuda_measurement",
        "formal_result": False,
        "test_evaluated": False,
        "formal_checkpoint_reusable": False,
        "runtime_root": str(runtime),
        "manifest_sha256": sha256_file(manifest_path),
        "prepared_inputs": manifest["prepared_inputs"],
        "source_bindings": source_binding,
        "params_sha256": source_binding["params_sha256"],
        "relation_binding": manifest["relation_binding"],
        "candidate_index": context["index_report"],
        "model": model_report,
        "measurement": cuda_report,
        "settings": {"warmup_steps": args.warmup_steps, "measure_steps": args.measure_steps,
                      "lr": 1e-4, "weight_decay": 1e-4, "clip_norm": 1.0,
                      "logical_batch": PROBE_BATCH_SIZE, "negative_budget": PROBE_NEGATIVE_MAX},
    }
    write_json_new(report_path, report)
    print(json.dumps({"state": report["state"], "runtime_root": str(runtime),
                      "report": str(report_path)}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "measure"), required=True)
    parser.add_argument("--runtime-root", type=Path, required=True,
                        help="New external runtime root for prepare; existing prepared root for measure")
    parser.add_argument("--config", type=Path, default=Path("params.yaml"),
                        help="Base project config used only by CPU preparation")
    parser.add_argument("--data-path", type=Path,
                        help="External MassSpecGym v1.5 directory; defaults to config.data.data_path")
    parser.add_argument("--candidate-training-input", type=Path,
                        help="Verified full natural-candidate receipt used by CPU preparation")
    parser.add_argument("--validation-index", type=Path,
                        help="Audited full validation index used by CPU preparation")
    parser.add_argument("--validation-graph-cache", type=Path,
                        help="Audited full validation graph cache used by CPU preparation")
    parser.add_argument("--graphormer-config", type=Path,
                        help="JSON file with the complete strict A33 Graphormer configuration")
    parser.add_argument("--relation-backend", choices=("numba", "python"), default="numba")
    parser.add_argument("--relation-cache-bytes", type=int, default=256 * 1024 * 1024)
    parser.add_argument("--base-graph-cache-size", type=int, default=10_000)
    parser.add_argument("--device", help="Strict explicit cuda:N device for measure mode")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--measure-steps", type=int, default=2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.mode == "prepare":
        required = (args.candidate_training_input, args.validation_index,
                    args.validation_graph_cache, args.graphormer_config)
        if any(value is None for value in required):
            parser.error("prepare requires candidate input, validation index/cache, and Graphormer JSON")
        if args.device is not None:
            parser.error("prepare is CPU-only and does not accept --device")
        if args.relation_cache_bytes < 0 or args.base_graph_cache_size < 0:
            parser.error("cache sizes must be non-negative")
        config = load_config(args.config)
        _prepare(args, config)
    else:
        if args.device is None:
            parser.error("measure requires explicit --device cuda:N")
        if args.warmup_steps < 0 or args.measure_steps <= 0:
            parser.error("warmup-steps must be non-negative and measure-steps must be positive")
        _measure(args)


if __name__ == "__main__":
    main()
