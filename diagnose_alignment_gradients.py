#!/usr/bin/env python
"""Prepare or run the fixed A12 epoch-22 alignment gradient diagnostic.

``--prepare`` reads only the MassSpecGym train split and persists eight exact
batch inputs plus natural-candidate metadata.  ``--run`` requires an explicit
``cuda:N`` device, loads the audited formal checkpoint, and computes gradients
with autograd only; it never owns an optimizer or updates parameters.  This
entry point is a diagnostic, not a training command and has no CPU fallback.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from SpecEmbedding.utils.alignment_gradient_diagnostic import (
    H2_BATCH_SIZE,
    H2_BATCH_STARTS,
    H2_EPOCH,
    H2_NEGATIVE_COUNT,
    H2_SEED,
    H2_TRAIN_QUERIES,
    GradientBatch,
    file_binding,
    load_prepared_batches,
    load_train_only_candidate_input,
    prepare_fixed_batches,
    run_gradient_diagnostic,
    validate_formal_prepared_batches,
    validate_formal_protocol,
    write_json_exclusive,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="prepare train-only fixed inputs")
    mode.add_argument("--run", action="store_true", help="run the no-update diagnostic on prepared inputs")
    parser.add_argument("--output-dir", required=True, help="fresh output directory for this operation")
    parser.add_argument("--prepared-dir", help="existing output from --prepare (required by --run)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--candidate-input", required=True,
                        help="audited candidate_training_input.json; its train metadata is resolved from provenance")
    parser.add_argument("--graph-cache", required=True, help="audited train molecule graph cache directory")
    parser.add_argument("--data-path", required=True, help="MassSpecGym prepared data directory")
    parser.add_argument("--query-order", required=True, help="A12 stage2 epoch-22 raw train order .npy")
    parser.add_argument("--params", required=True, help="the explicitly pinned YAML configuration")
    parser.add_argument("--source-root", required=True, help="fixed source root used by the operation")
    parser.add_argument("--source-commit", required=True, help="expected fixed source git commit")
    parser.add_argument("--device", help="explicit cuda:N for --run")
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--candidate-input-sha256", required=True)
    parser.add_argument("--graph-cache-manifest-sha256", required=True)
    parser.add_argument("--graph-cache-audit-sha256", required=True)
    parser.add_argument("--dataset-manifest-sha256", required=True)
    parser.add_argument("--query-order-sha256", required=True)
    parser.add_argument("--manifest-sha256", help="expected prepared manifest SHA for --run")
    return parser


def _record(path: str | Path, expected: str, name: str) -> dict[str, Any]:
    result = file_binding(path)
    if result["sha256"] != expected or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"{name} SHA-256 differs from the explicit binding")
    return result


def _read_yaml(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    binding = file_binding(path)
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Pinned params YAML must contain a mapping")
    after = file_binding(path)
    if binding != after:
        raise ValueError("Pinned params changed while being read")
    return payload, binding


def _nested(mapping: dict[str, Any], *keys: str) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            raise ValueError("Pinned params is missing " + ".".join(keys))
        current = current[key]
    return current


def _protocol(params: dict[str, Any]) -> dict[str, Any]:
    fulltrain = _nested(params, "fulltrain")
    v15 = _nested(fulltrain, "v15")
    expected = _nested(fulltrain, "expected_counts")
    exclusions = _nested(fulltrain, "exclude_val_query_indices")
    if expected.get("train") != 194119 or expected.get("val") != 19429 or expected.get("test") != 17556:
        raise ValueError("H2 diagnostic requires the audited MassSpecGym v1.5 split counts")
    if list(exclusions) != [7686, 7687, 7688, 8464, 8465, 8466]:
        raise ValueError("H2 diagnostic requires the registered six validation exclusions")
    if v15.get("graph_policy") != "rdkit_sanitized" or v15.get("alignment_seed") != H2_SEED:
        raise ValueError("H2 diagnostic requires the audited v15 graph and alignment settings")
    protocol = validate_formal_protocol(
        seed=H2_SEED,
        epoch=H2_EPOCH,
        batch_size=H2_BATCH_SIZE,
        batch_starts=H2_BATCH_STARTS,
        negative_count=H2_NEGATIVE_COUNT,
        graph_augmentation=False,
        spectrum_augmentation=False,
        eval_mode=True,
    )
    protocol.update({
        "expected_epoch_counts": {"train": 194119, "val": 19423},
        "raw_expected_epoch_counts": {"train": 194119, "val": 19429, "test": 17556},
        "exclude_val_query_indices": list(exclusions),
        "tokenizer_config": dict(_nested(params, "data", "tokenizer")),
        "candidate_loss_weight": 2.0,
    })
    if protocol["tokenizer_config"].get("max_len") != 100:
        raise ValueError("H2 diagnostic requires the shared max_len=100 tokenizer")
    return protocol


def _source_binding(root: str | Path, commit: str) -> dict[str, Any]:
    source = Path(root).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Source root is not a directory: {source}")
    if Path(__file__).resolve() != source / "diagnose_alignment_gradients.py":
        raise ValueError("Formal entry must be executed from the explicitly bound source root")
    try:
        actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"],
                                         text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Source root is not a readable git checkout") from error
    if actual != commit:
        raise ValueError("Fixed source commit differs from the explicit binding")
    if status.strip():
        raise ValueError("Formal source root is not a clean fixed checkout")
    relative = (
        "diagnose_alignment_gradients.py",
        "SpecEmbedding/utils/alignment_gradient_diagnostic.py",
        "SpecEmbedding/loss_align.py",
        "SpecEmbedding/loss_candidates.py",
        "SpecEmbedding/models_align.py",
        "SpecEmbedding/models_fingerprint.py",
        "SpecEmbedding/models_graph_fingerprint.py",
        "SpecEmbedding/models_precursor_delta.py",
        "SpecEmbedding/utils/fulltrain.py",
        "SpecEmbedding/utils/formal_alignment.py",
        "SpecEmbedding/utils/training_candidates.py",
        "SpecEmbedding/utils/molecule_graph_cache.py",
        "SpecEmbedding/utils/providers.py",
        "SpecEmbedding/utils/adduct_alignment_inputs.py",
        "SpecEmbedding/utils/spectrum_auxiliary_inputs.py",
        "SpecEmbedding/utils/spectrum_pretraining.py",
        "SpecEmbedding/config.py",
        "SpecEmbedding/data/datasets_align.py",
        "SpecEmbedding/data/datasets_adduct.py",
        "SpecEmbedding/data/tokenizer.py",
        "SpecEmbedding/data/datasets.py",
        "SpecEmbedding/data/const.py",
        "SpecEmbedding/type.py",
        "SpecEmbedding/data/graph_utils.py",
        "SpecEmbedding/models.py",
        "src/data/__init__.py",
        "src/data/base.py",
        "src/data/MassSpecGym.py",
        "src/data/GNPS.py",
        "src/data/MassBank.py",
        "src/data/MoNA.py",
        "src/data/NPLIB1.py",
    )
    files = {}
    for name in relative:
        path = source / name
        if not path.is_file():
            raise ValueError(f"Required diagnostic source is missing: {path}")
        files[name] = file_binding(path)
    diagnostic_module = sys.modules.get("SpecEmbedding.utils.alignment_gradient_diagnostic")
    if diagnostic_module is None or Path(diagnostic_module.__file__).resolve() != source / relative[1]:
        raise ValueError("Diagnostic imports did not resolve from the explicitly bound source root")
    return {"root": str(source), "commit": actual, "clean": True, "files": files}


def _common_bindings(args: argparse.Namespace, params_binding: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    graph_root = Path(args.graph_cache).expanduser().resolve()
    graph_manifest = file_binding(graph_root / "manifest.json")
    graph_audit = file_binding(graph_root / "audit.json")
    if graph_manifest["sha256"] != args.graph_cache_manifest_sha256:
        raise ValueError("Train graph-cache manifest SHA differs from the explicit binding")
    if graph_audit["sha256"] != args.graph_cache_audit_sha256:
        raise ValueError("Train graph-cache audit SHA differs from the explicit binding")
    return {
        "checkpoint": _record(args.checkpoint, args.checkpoint_sha256, "checkpoint"),
        "selection": _record(args.selection, args.selection_sha256, "selection"),
        "candidate_input": _record(args.candidate_input, args.candidate_input_sha256, "candidate input"),
        "dataset_manifest": _record(Path(args.data_path) / "dataset_manifest.json", args.dataset_manifest_sha256,
                                     "dataset manifest"),
        "query_order": _record(args.query_order, args.query_order_sha256, "query order"),
        "graph_cache": {"directory": str(graph_root), "manifest": graph_manifest, "audit": graph_audit},
        "params": params_binding,
        "source": source,
    }


def _assert_bindings_stable(bindings: dict[str, Any]) -> None:
    for name, record in bindings.items():
        if name in ("source",):
            for relative, source_record in record["files"].items():
                if file_binding(source_record["path"]) != source_record:
                    raise ValueError(f"Bound source changed during diagnostic: {relative}")
        elif name == "graph_cache":
            if file_binding(Path(record["directory"]) / "manifest.json") != record["manifest"]:
                raise ValueError("Bound train graph-cache manifest changed during diagnostic")
            if file_binding(Path(record["directory"]) / "audit.json") != record["audit"]:
                raise ValueError("Bound train graph-cache audit changed during diagnostic")
            for file_record in record.get("files", {}).values():
                if file_binding(file_record["path"]) != file_record:
                    raise ValueError(f"Bound train graph-cache payload changed: {file_record['path']}")
        elif name == "candidate_sources":
            for source_name, source_record in record.items():
                if file_binding(source_record["path"]) != source_record:
                    raise ValueError(f"Bound candidate source changed during diagnostic: {source_name}")
        elif file_binding(record["path"]) != record:
            raise ValueError(f"Bound input changed during diagnostic: {name}")


def _selection_protocol_check(args: argparse.Namespace, protocol: dict[str, Any]) -> dict[str, Any]:
    selection_path = Path(args.selection).expanduser().resolve()
    expected_selection_path = Path(args.checkpoint).expanduser().resolve().parent / "alignment_selection.json"
    if selection_path != expected_selection_path:
        raise ValueError("Selection path must be the receipt used by the checkpoint loader")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict) or selection.get("checkpoint_sha256") != args.checkpoint_sha256:
        raise ValueError("Selection does not bind the explicitly selected checkpoint")
    declared_checkpoint = selection.get("checkpoint")
    if declared_checkpoint is not None and Path(declared_checkpoint).expanduser().resolve() != Path(args.checkpoint).expanduser().resolve():
        raise ValueError("Selection checkpoint path differs from the explicit checkpoint")
    if selection.get("seed") != H2_SEED:
        raise ValueError("Selection seed differs from the fixed H2 seed")
    stages = selection.get("stages", {})
    stage2 = stages.get("stage2", {}) if isinstance(stages, dict) else {}
    selected = selection.get("selected_epoch")
    if selected is None:
        selected = stage2.get("best_epoch")
    if selected != H2_EPOCH or stage2.get("best_epoch", selected) != H2_EPOCH:
        raise ValueError("Selection does not bind the fixed A12 epoch-22 checkpoint")
    model_config = selection.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Selection lacks the formal model configuration")
    audit = selection.get("fulltrain_audit")
    if not isinstance(audit, dict) or audit.get("formal_fulltrain") is not True:
        raise ValueError("Selection lacks the completed formal full-train audit")
    if audit.get("expected_epoch_counts") != protocol["expected_epoch_counts"]:
        raise ValueError("Selection full-train counts differ from H2 protocol")
    snapshot_tokenizer = selection.get("config_snapshot", {}).get("data", {}).get("tokenizer")
    if snapshot_tokenizer != protocol["tokenizer_config"]:
        raise ValueError("Selection tokenizer configuration differs from the explicit params binding")
    training = selection.get("training_config")
    if not isinstance(training, dict) or training.get("candidate_supervision") != {
            "enabled": True, "negative_count": 16, "loss_weight": 2.0,
            "pool_cache_size": 128, "graph_cache_size": 10000}:
        raise ValueError("Selection candidate-supervision settings differ from the fixed H2 protocol")
    return selection


def _graph_payload_bindings(root: str | Path, receipt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cache_root = Path(root).expanduser().resolve()
    return {
        name: {
            "path": str((cache_root / record["filename"]).resolve()),
            "bytes": int(record["bytes"]),
            "sha256": str(record["sha256"]),
        }
        for name, record in receipt["files"].items()
    }


def _prepare(args: argparse.Namespace) -> dict[str, Any]:
    params, params_binding = _read_yaml(args.params)
    protocol = _protocol(params)
    source = _source_binding(args.source_root, args.source_commit)
    bindings = _common_bindings(args, params_binding, source)
    selection = _selection_protocol_check(args, protocol)
    query_order = np.load(args.query_order, allow_pickle=False)
    if query_order.ndim != 1 or query_order.dtype.kind not in "iu":
        raise ValueError("A12 query order must be a one-dimensional integer array")
    from SpecEmbedding.data.datasets_align import AlignGraphDataset
    from SpecEmbedding.data.tokenizer import Tokenizer
    from SpecEmbedding.utils.molecule_graph_cache import graph_cache_provenance, load_graph_cache
    from SpecEmbedding.utils.providers import get_provider

    data_path = Path(args.data_path).expanduser().resolve()
    candidate_settings = selection["training_config"]["candidate_supervision"]
    candidates, candidate_receipt, candidate_aux = load_train_only_candidate_input(
        args.candidate_input, data_path, settings=candidate_settings, expected_train_queries=H2_TRAIN_QUERIES,
        expected_dataset_manifest_sha256=args.dataset_manifest_sha256,
        pool_cache_size=int(candidate_settings["pool_cache_size"]),
    )
    graph_provenance = graph_cache_provenance(
        candidates.metadata["mol_smiles"], index_sha256=candidates.provenance["sha256"],
        dataset_manifest_sha256=args.dataset_manifest_sha256,
    )
    graph_store, graph_receipt = load_graph_cache(candidates.metadata["mol_smiles"], args.graph_cache, graph_provenance)
    del graph_store, candidate_receipt
    bindings["candidate_sources"] = candidate_aux["bindings"]
    bindings["graph_cache"]["provenance"] = graph_provenance
    bindings["graph_cache"]["files"] = _graph_payload_bindings(args.graph_cache, graph_receipt)
    provider = get_provider("massspecgym", data_path)
    train_raw = provider.load_data(mode="train")
    if len(train_raw) != H2_TRAIN_QUERIES:
        raise ValueError("Train source does not contain all 194119 raw queries")
    tokenizer = Tokenizer(**protocol["tokenizer_config"])
    # Use the same full-spectrum, no-augmentation dataset semantics as formal
    # alignment training, but build it from train records only.  The mapping
    # below restores the original provider order because AlignGraphDataset
    # groups spectra by SMILES internally.
    train_sequences = tokenizer.tokenize_sequence(train_raw)
    train_data: dict[str, list[Any]] = {}
    train_raw_by_smiles: dict[str, list[int]] = {}
    for raw_index, (raw, sequence) in enumerate(zip(train_raw, train_sequences, strict=True)):
        smiles = raw.get("smiles")
        if not isinstance(smiles, str) or sequence["smiles"] != smiles:
            raise ValueError("Tokenizer changed a train target SMILES")
        train_data.setdefault(smiles, []).append(sequence)
        train_raw_by_smiles.setdefault(smiles, []).append(raw_index)
    model_config = selection["model_config"]
    graph_policy = model_config.get("mol_encoder", {}).get("graph_policy")
    if graph_policy != "rdkit_sanitized":
        raise ValueError("Formal fixed-input preparation requires the audited rdkit_sanitized graph policy")
    train_dataset = AlignGraphDataset(
        data=train_data,
        keys=np.asarray(list(train_data), dtype=object),
        n_views=1,
        is_augment=False,
        graph_cache_size=0,
        full_spectra=True,
        graph_policy=graph_policy,
    )
    raw_to_dataset: dict[int, int] = {}
    for dataset_index, (smiles, offset) in enumerate(train_dataset._spectrum_indices):
        raw_indices_for_smiles = train_raw_by_smiles[smiles]
        raw_to_dataset[raw_indices_for_smiles[offset]] = dataset_index
    if len(raw_to_dataset) != H2_TRAIN_QUERIES or len(train_dataset) != H2_TRAIN_QUERIES:
        raise ValueError("Full-spectrum train dataset does not cover the complete raw query order")

    def batch_loader(raw_indices: np.ndarray) -> dict[str, Any]:
        mz, intensity, mask, labels, identities, target_smiles, positive_molecules = [], [], [], [], [], [], []
        for raw_index in raw_indices.tolist():
            raw = train_raw[int(raw_index)]
            sequence, sequence_label = train_dataset.full_spectrum_item(raw_to_dataset[int(raw_index)])
            identity = raw.get("identity_2d")
            if not isinstance(identity, str) or len(identity) != 14:
                raise ValueError("Train source lacks an audited 2D identity")
            if sequence_label != raw.get("smiles") or sequence["smiles"] != raw.get("smiles"):
                raise ValueError("Tokenizer changed the train target SMILES")
            row = int(candidates.metadata["query_target_rows"][int(raw_index)])
            row_indices = np.asarray(candidates.metadata["candidate_indices"][row])
            row_positive = np.asarray(candidates.metadata["positive_mask"][row], dtype=np.bool_)
            matches = [int(index) for index, is_positive in zip(row_indices, row_positive, strict=True)
                       if is_positive and int(index) >= 0
                       and str(candidates.metadata["mol_smiles"][int(index)]) == str(raw.get("smiles"))]
            if len(matches) != 1:
                raise ValueError("Train query does not have one exact-SMILES positive in audited positive_mask")
            if candidates.metadata["mol_identity_2d"][matches[0]] != identity:
                raise ValueError("Train query positive identity differs from candidate metadata")
            mz.append(np.asarray(sequence["mz"], dtype=np.float32))
            intensity.append(np.asarray(sequence["intensity"], dtype=np.float32))
            mask.append(np.asarray(sequence["mask"], dtype=np.bool_))
            labels.append(identity)
            identities.append(identity)
            target_smiles.append(str(raw.get("smiles")))
            positive_molecules.append(matches[0])
        return {"mz": np.stack(mz), "intensity": np.stack(intensity), "mask": np.stack(mask),
                "labels": np.asarray(labels, dtype=str), "positive_identity_2d": tuple(identities),
                "target_smiles": tuple(target_smiles),
                "positive_molecule_indices": np.asarray(positive_molecules, dtype=np.int32)}

    prepared = prepare_fixed_batches(
        args.output_dir,
        candidate_index=candidates,
        query_order=query_order,
        batch_loader=batch_loader,
        bindings=bindings,
        protocol=protocol,
        expected_query_count=H2_TRAIN_QUERIES,
    )
    _assert_bindings_stable(bindings)
    return prepared


def _build_formal_batches(args: argparse.Namespace, arrays: list[dict[str, np.ndarray]], candidates: Any,
                          graph_store: Any) -> list[GradientBatch]:
    from torch_geometric.data import Batch

    metadata = candidates.metadata
    result: list[GradientBatch] = []
    for item in arrays:
        raw = item["raw_query_indices"].astype(np.int64, copy=False)
        positive_molecules = item["positive_molecule_indices"].astype(np.int64, copy=False)
        negative_molecules = item["candidate_indices"].astype(np.int64, copy=False)
        ptr = torch.from_numpy(item["negative_ptr"].astype(np.int64, copy=True)).to(torch.long)
        expected_positive: list[int] = []
        for query in raw:
            row = int(metadata["query_target_rows"][int(query)])
            row_indices = np.asarray(metadata["candidate_indices"][row])
            row_positive = np.asarray(metadata["positive_mask"][row], dtype=np.bool_)
            matches = [int(index) for index, is_positive in zip(row_indices, row_positive, strict=True)
                       if is_positive and int(index) >= 0
                       and str(metadata["mol_smiles"][int(index)]) == str(item["target_smiles"][len(expected_positive)])]
            if len(matches) != 1:
                raise ValueError("Prepared positive is not uniquely identified by audited positive_mask and SMILES")
            expected_positive.append(matches[0])
        if not np.array_equal(positive_molecules, np.asarray(expected_positive, dtype=np.int32)):
            raise ValueError("Prepared positive molecule mapping differs from current candidate metadata")
        sampled = []
        sampled_pos = []
        sampled_ids: list[str] = []
        for offset, query in enumerate(raw):
            sample = candidates.sample(int(query), negative_count=H2_NEGATIVE_COUNT, seed=H2_SEED, epoch=H2_EPOCH)
            sampled.extend(int(value) for value in sample.molecule_indices)
            sampled_pos.extend(int(value) for value in sample.source_positions)
            sampled_ids.extend(str(value) for value in sample.identity_2d)
            start, end = int(ptr[offset]), int(ptr[offset + 1])
            count = end - start
            expected_molecules = sampled[-count:] if count else []
            expected_positions = sampled_pos[-count:] if count else []
            expected_ids = sampled_ids[-count:] if count else []
            if (negative_molecules[start:end].tolist() != expected_molecules
                    or item["source_positions"][start:end].astype(np.int64).tolist() != expected_positions
                    or item["negative_identity_2d"][start:end].tolist() != expected_ids):
                raise ValueError("Prepared candidate sample differs from deterministic epoch-22 sampling")
        positive_graphs = [graph_store[int(index)].clone() for index in positive_molecules]
        negative_graphs = [graph_store[int(index)].clone() for index in negative_molecules]
        positive_batch = Batch.from_data_list(positive_graphs)
        negative_batch = Batch.from_data_list(negative_graphs) if negative_graphs else None
        result.append(GradientBatch(
            spec_mz=torch.from_numpy(item["mz"].astype(np.float32, copy=True)),
            spec_intensity=torch.from_numpy(item["intensity"].astype(np.float32, copy=True)),
            spec_mask=torch.from_numpy(item["mask"].astype(np.bool_, copy=True)),
            molecules=positive_batch,
            negative_graphs=negative_batch,
            labels=tuple(str(value) for value in item["labels"].tolist()),
            negative_ptr=ptr,
            raw_query_indices=raw,
            candidate_indices=item["candidate_indices"],
            source_positions=item["source_positions"],
            negative_identity_2d=tuple(str(value) for value in item["negative_identity_2d"].tolist()),
            positive_identity_2d=tuple(str(value) for value in item["positive_identity_2d"].tolist()),
        ))
    return result


def _write_raw_forward_observations(
    output_dir: str | Path,
    observations: list[dict[str, np.ndarray]],
    *,
    bindings: dict[str, Any],
    prepared_manifest: dict[str, Any],
    model_state_sha256: str,
) -> dict[str, Any]:
    """Persist raw per-batch logits outside the JSON summary."""

    root = Path(output_dir).expanduser().resolve()
    records: list[dict[str, Any]] = []
    for batch_number, observation in enumerate(observations):
        required = {"raw_query_indices", "in_batch_logits", "positive_mask", "candidate_logits", "candidate_ptr"}
        if set(observation) != required:
            raise ValueError("Raw gradient observation has an unexpected array set")
        raw = np.asarray(observation["raw_query_indices"])
        in_batch = np.asarray(observation["in_batch_logits"])
        positive_mask = np.asarray(observation["positive_mask"])
        candidate_logits = np.asarray(observation["candidate_logits"])
        candidate_ptr = np.asarray(observation["candidate_ptr"])
        if (raw.ndim != 1 or raw.dtype != np.int64 or in_batch.shape != (len(raw), len(raw))
                or in_batch.dtype != np.float32 or positive_mask.shape != in_batch.shape
                or positive_mask.dtype != np.bool_ or candidate_logits.ndim != 1
                or candidate_logits.dtype != np.float32 or candidate_ptr.shape != (len(raw) + 1,)
                or candidate_ptr.dtype != np.int64 or candidate_ptr[0] != 0
                or np.any(candidate_ptr[1:] < candidate_ptr[:-1])
                or int(candidate_ptr[-1]) != len(candidate_logits)
                or not np.isfinite(in_batch).all() or not np.isfinite(candidate_logits).all()):
            raise ValueError("Raw gradient observation arrays are malformed or non-finite")
        expected_artifacts = prepared_manifest.get("artifacts", ())
        if batch_number >= len(expected_artifacts):
            raise ValueError("Raw gradient observations exceed prepared batch artifacts")
        with np.load(expected_artifacts[batch_number]["path"], allow_pickle=False) as prepared:
            expected_raw = np.asarray(prepared["raw_query_indices"], dtype=np.int64)
        if not np.array_equal(raw, expected_raw):
            raise ValueError("Raw gradient observation query order differs from its prepared batch")
        path = root / f"forward_batch_{batch_number:02d}.npz"
        if path.exists():
            raise FileExistsError(f"Raw gradient observation already exists: {path}")
        np.savez(
            path,
            raw_query_indices=raw,
            in_batch_logits=in_batch,
            positive_mask=positive_mask,
            candidate_logits=candidate_logits,
            candidate_ptr=candidate_ptr,
        )
        records.append({
            "batch_index": batch_number,
            "query_count": len(raw),
            "in_batch_logits": {"dtype": str(in_batch.dtype), "shape": list(in_batch.shape)},
            "positive_mask": {"dtype": str(positive_mask.dtype), "shape": list(positive_mask.shape)},
            "candidate_logits": {"dtype": str(candidate_logits.dtype), "shape": list(candidate_logits.shape),
                                 "layout": "CSR, positive logit at each row's first position"},
            "candidate_ptr": {"dtype": str(candidate_ptr.dtype), "shape": list(candidate_ptr.shape)},
            "file": file_binding(path),
        })
    prepared_binding = {
        "manifest": prepared_manifest.get("manifest"),
        "query_order_artifact": prepared_manifest.get("query_order_artifact"),
        "batch_artifacts": prepared_manifest.get("artifacts"),
    }
    manifest = {
        "schema_version": 1,
        "state": "complete_h2_raw_forward_observations",
        "source_batch_order": "A12 stage2 epoch-22 full-training MassBlockBatchSampler order",
        "model_state_sha256": model_state_sha256,
        "input_bindings": bindings,
        "prepared_input_binding": prepared_binding,
        "arrays": records,
    }
    manifest_path = root / "raw_forward_observations.json"
    return write_json_exclusive(manifest_path, manifest)


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.device is None or not args.device.startswith("cuda:") or os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") != "1":
        raise ValueError("Formal H2 run requires SPECEMBEDDING_REQUIRE_CUDA=1 and an explicit cuda:N device")
    device = torch.device(args.device)
    if device.index is None or not torch.cuda.is_available():
        raise RuntimeError("Requested formal H2 cuda:N device is unavailable")
    params, params_binding = _read_yaml(args.params)
    protocol = _protocol(params)
    source = _source_binding(args.source_root, args.source_commit)
    bindings = _common_bindings(args, params_binding, source)
    selection = _selection_protocol_check(args, protocol)
    if args.manifest_sha256 is None:
        raise ValueError("--manifest-sha256 is required for a formal run")
    from SpecEmbedding.utils.molecule_graph_cache import graph_cache_provenance, load_graph_cache
    prepared_manifest, arrays = load_prepared_batches(args.prepared_dir, expected_manifest_sha256=args.manifest_sha256)
    validate_formal_prepared_batches(prepared_manifest, arrays, protocol)
    candidate_settings = selection["training_config"]["candidate_supervision"]
    candidates, candidate_receipt, candidate_aux = load_train_only_candidate_input(
        args.candidate_input, args.data_path, settings=candidate_settings, expected_train_queries=H2_TRAIN_QUERIES,
        expected_dataset_manifest_sha256=args.dataset_manifest_sha256,
        pool_cache_size=int(candidate_settings["pool_cache_size"]),
    )
    graph_provenance = graph_cache_provenance(
        candidates.metadata["mol_smiles"], index_sha256=candidates.provenance["sha256"],
        dataset_manifest_sha256=args.dataset_manifest_sha256,
    )
    graph_store, graph_receipt = load_graph_cache(candidates.metadata["mol_smiles"], args.graph_cache, graph_provenance)
    bindings["candidate_sources"] = candidate_aux["bindings"]
    bindings["graph_cache"]["provenance"] = graph_provenance
    bindings["graph_cache"]["files"] = _graph_payload_bindings(args.graph_cache, graph_receipt)
    if prepared_manifest.get("bindings") != bindings:
        raise ValueError("Prepared fixed-input bindings differ from the current formal run bindings")
    if prepared_manifest.get("protocol") != protocol:
        raise ValueError("Prepared fixed-input protocol differs from the current formal protocol")
    _assert_bindings_stable(bindings)
    from SpecEmbedding.utils.formal_alignment import load_formal_alignment

    # The selection's audited input_outputs are passed to formal construction;
    # this verifies the full split provenance without loading validation/test
    # records into the diagnostic process.
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    dataset_outputs = selection["fulltrain_audit"]["input_outputs"]
    model, _, model_receipt = load_formal_alignment(
        args.checkpoint,
        device,
        dataset_outputs=dataset_outputs,
        dataset_manifest_sha256=args.dataset_manifest_sha256,
        tokenizer_config=protocol["tokenizer_config"],
        expected_counts=protocol["expected_epoch_counts"],
        exclusions=protocol["exclude_val_query_indices"],
    )
    model_config = model_receipt["model_config"]
    if (model_receipt["model_type"] != "gine" or "graph_global_context" in model_config
            or "spectrum_auxiliary" in model_config
            or "adduct_conditioning" in model_config.get("spec_encoder", {})):
        raise ValueError("Formal H2 diagnostic lacks an audited input binding for this model variant")
    if any(not parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Formal H2 checkpoint construction does not expose all stage-2 parameters as trainable")
    model_receipt["stage2_all_parameters_trainable"] = True
    del candidate_receipt, graph_receipt
    batches = _build_formal_batches(args, arrays, candidates, graph_store)
    try:
        result, observations = run_gradient_diagnostic(
            model,
            batches,
            device=device,
            protocol=protocol,
            candidate_loss_weight=float(protocol["candidate_loss_weight"]),
            return_observations=True,
        )
    except BaseException as error:
        # Preserve the distinction between model construction/input validation
        # failures and a failure after the first shared forward.
        setattr(error, "h2_forward_attempted", True)
        raise
    result["model_receipt"] = model_receipt
    result["bindings"] = bindings
    result["prepared_manifest"] = prepared_manifest.get("manifest", file_binding(Path(args.prepared_dir) / "manifest.json"))
    result["raw_forward_observations"] = _write_raw_forward_observations(
        args.output_dir,
        observations,
        bindings=bindings,
        prepared_manifest=prepared_manifest,
        model_state_sha256=result["state_sha256_before"],
    )
    _assert_bindings_stable(bindings)
    if file_binding(Path(args.prepared_dir) / "manifest.json") != result["prepared_manifest"]:
        raise ValueError("Prepared manifest changed during the formal diagnostic")
    for artifact in prepared_manifest["artifacts"]:
        if file_binding(artifact["path"]) != artifact:
            raise ValueError("Prepared batch changed during the formal diagnostic")
    if file_binding(prepared_manifest["query_order_artifact"]["path"]) != prepared_manifest["query_order_artifact"]:
        raise ValueError("Prepared query order changed during the formal diagnostic")
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = Path(args.output_dir).expanduser().resolve()
    result: dict[str, Any] | None = None
    owned_output = False
    try:
        if args.run:
            # Claim before formal model construction/any GPU forward.  A failed
            # run keeps this owned directory and receives a failure receipt.
            if output.exists():
                raise FileExistsError(f"Diagnostic output already exists: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.mkdir()
            owned_output = True
        result = _prepare(args) if args.prepare else _run(args)
        write_json_exclusive(output / "receipt.json", result)
        print(json.dumps({"state": result.get("state"), "output": str(output)}, sort_keys=True))
        return 0
    except BaseException as error:
        output = Path(args.output_dir).expanduser().resolve()
        if args.run and owned_output and output.is_dir() and not (output / "receipt.json").exists():
            try:
                write_json_exclusive(output / "failure.json", {
                    "state": "failed_h2_gradient_diagnostic",
                    "forward_attempted": bool(result is not None or getattr(error, "h2_forward_attempted", False)),
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
            except (OSError, FileExistsError):
                pass
        print(f"alignment gradient diagnostic failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
