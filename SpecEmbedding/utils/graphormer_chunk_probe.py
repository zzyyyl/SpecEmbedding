"""CPU preparation for the A33 chunked Graphormer resource probe.

This module deliberately stops before model construction and forward.  It
reconstructs the exact natural-candidate batches used by the registered
``MassBlockBatchSampler`` and records enough information for a later CUDA
resource measurement to prove that the input was not shortened or manually
augmented.  The old dense probe remains a separate protocol and its payload is
only inherited through the fingerprints recorded in its own manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch_geometric.data import Batch

from SpecEmbedding.data.datasets_candidates import (
    CandidateAlignDataset,
    CandidateAlignmentBatch,
)
from SpecEmbedding.utils.graphormer_execution import (
    GraphormerExecutionSettings,
    plan_graph_batch_chunks,
)
from SpecEmbedding.utils.graphormer_relations import (
    GraphormerRelationCache,
    GraphormerRelationSettings,
)
from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler, molecular_exact_masses

CHUNK_PROBE_SCHEMA_VERSION = "a33-graphormer-chunk-probe-v1"
LEGACY_PROBE_SCHEMA_VERSION = 2
FULL_TRAIN_QUERIES = 194_119
TRAIN_BATCH_SIZE = 128
NEGATIVE_COUNT = 16
MASS_BLOCK_SIZE = 32
MASS_SAMPLER_SEED = 42
RESOURCE_REPLAY_SEED = 42
TRAINING_GRAPH_COUNT = 5_711_753
NODE_PTR_DTYPE = np.dtype("<i8")
LEGACY_WORKTREE = Path("/data1/zyl/repos/SpecEmbedding-a33-graphormer-20260916")

TAIL_CASES: dict[str, dict[str, int]] = {
    "tail391": {
        "raw_query_index": 87_688,
        "dataset_epoch": 9,
        "candidate_index": 955_539,
        "original_node_count": 391,
    },
    "tail350": {
        "raw_query_index": 113_311,
        "dataset_epoch": 1,
        "candidate_index": 1_651_890,
        "original_node_count": 350,
    },
}

EXECUTION_PRESET = {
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

_CURRENT_SOURCE_RELATIVE_PATHS = {
    "chunk_probe_module": "SpecEmbedding/utils/graphormer_chunk_probe.py",
    "chunk_probe_entry": "probe_graphormer_chunk_resources.py",
    "graphormer_execution": "SpecEmbedding/utils/graphormer_execution.py",
    "graphormer_model": "SpecEmbedding/models_graphormer.py",
    "graphormer_relations": "SpecEmbedding/utils/graphormer_relations.py",
    "graphormer_probe": "SpecEmbedding/utils/graphormer_probe.py",
    "datasets_align": "SpecEmbedding/data/datasets_align.py",
    "datasets_candidates": "SpecEmbedding/data/datasets_candidates.py",
    "candidate_graph_cache": "SpecEmbedding/utils/candidate_graph_cache.py",
    "candidate_training": "SpecEmbedding/utils/candidate_training.py",
    "training_candidates": "SpecEmbedding/utils/training_candidates.py",
    "mass_batching": "SpecEmbedding/utils/mass_batching.py",
    "massspecgym_v15": "SpecEmbedding/utils/massspecgym_v15.py",
    "trainer_candidates": "SpecEmbedding/trainer/trainer_candidates.py",
}


class ChunkProbeError(ValueError):
    """Raised when a chunk probe input or provenance binding is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ChunkProbeError(message)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ChunkProbeError(f"Cannot read JSON mapping: {path}") from error
    _require(isinstance(value, dict), f"Expected a JSON mapping: {path}")
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def file_receipt(path: str | Path) -> dict[str, Any]:
    """Return a content receipt for one file without following directory trees."""

    path = Path(path).expanduser().resolve()
    _require(path.is_file(), f"Required input file does not exist: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def directory_receipt(path: str | Path, names: Sequence[str]) -> dict[str, Any]:
    """Receipt only the explicitly audited small files in a cache directory."""

    path = Path(path).expanduser().resolve()
    _require(path.is_dir(), f"Required input directory does not exist: {path}")
    result: dict[str, Any] = {"path": str(path), "files": {}}
    for name in names:
        result["files"][name] = file_receipt(path / name)
    return result


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _source_receipt(path: Path) -> dict[str, Any]:
    return file_receipt(path)


def current_source_bindings(*, include_entry: bool = True) -> dict[str, Any]:
    """Fingerprint the active source used to make new relations and batches."""

    root = _repository_root()
    files = {}
    for name, relative in _CURRENT_SOURCE_RELATIVE_PATHS.items():
        if not include_entry and name == "chunk_probe_entry":
            continue
        files[name] = _source_receipt((root / relative).resolve())
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ChunkProbeError("Cannot resolve the active source git commit") from error
    _require(len(commit) == 40, "Active source git commit is not a full SHA")
    return {"repository": str(root), "git_commit": commit, "files": files}


def _legacy_source_bindings(
    manifest: Mapping[str, Any], *, require_original_worktree: bool = True
) -> dict[str, Any]:
    source = manifest.get("source_bindings")
    _require(isinstance(source, Mapping), "Legacy probe manifest has no source_bindings")
    files = source.get("files")
    _require(isinstance(files, Mapping) and files, "Legacy source_bindings.files is incomplete")
    all_paths: list[Path] = []
    verified: dict[str, Any] = {"files": {}}
    for name, receipt in files.items():
        _require(isinstance(receipt, Mapping), f"Legacy source receipt {name!r} is invalid")
        path = Path(str(receipt.get("path", ""))).expanduser().resolve()
        expected = str(receipt.get("sha256", ""))
        _require(len(expected) == 64, f"Legacy source receipt {name!r} has no SHA-256")
        actual = _source_receipt(path)
        _require(actual["sha256"] == expected, f"Legacy source changed: {path}")
        all_paths.append(path)
        verified["files"][str(name)] = actual
    params = source.get("params")
    _require(isinstance(params, Mapping), "Legacy source_bindings has no params receipt")
    params_path = Path(str(params.get("path", ""))).expanduser().resolve()
    params_expected = str(params.get("sha256", ""))
    params_actual = _source_receipt(params_path)
    _require(params_actual["sha256"] == params_expected, f"Legacy params changed: {params_path}")
    all_paths.append(params_path)
    if require_original_worktree:
        for path in all_paths:
            _require(
                path.is_relative_to(LEGACY_WORKTREE),
                "Legacy source must be verified from the manifest's original 93ce2e1 worktree",
            )
        _require(
            all(path.is_relative_to(LEGACY_WORKTREE) for path in all_paths),
            "Legacy source receipts do not share the original fixed worktree",
        )
    verified["params"] = params_actual
    verified["params_sha256"] = params_actual["sha256"]
    verified["worktree"] = str(LEGACY_WORKTREE if require_original_worktree else all_paths[0].parents[0])
    return verified


def verify_legacy_source_bindings(
    manifest: Mapping[str, Any],
    *,
    legacy_request_path: str | Path | None = None,
    require_original_worktree: bool = True,
) -> dict[str, Any]:
    """Verify old source files against the old manifest, never current checkout."""

    verified = _legacy_source_bindings(manifest, require_original_worktree=require_original_worktree)
    if legacy_request_path is not None:
        request = _json(legacy_request_path)
        source = request.get("source")
        _require(isinstance(source, Mapping), "Legacy launch request has no source mapping")
        _require(Path(str(source.get("path", ""))).expanduser().resolve() == LEGACY_WORKTREE,
                 "Legacy launch request does not identify the original worktree")
        _require(str(source.get("commit", "")).startswith("93ce2e1"),
                 "Legacy launch request is not bound to source commit 93ce2e1")
        verified["launch_request"] = file_receipt(legacy_request_path)
        verified["launch_request_commit"] = str(source["commit"])
    return verified


def _input_receipt_from_manifest(receipt: Mapping[str, Any]) -> dict[str, Any]:
    _require(isinstance(receipt, Mapping), "Input receipt is not a mapping")
    path = Path(str(receipt.get("path", ""))).expanduser().resolve()
    actual = file_receipt(path)
    _require(actual["sha256"] == receipt.get("sha256"), f"Bound input changed: {path}")
    return actual


def _load_legacy_payload(
    manifest_path: str | Path,
    prepared_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load and structurally validate the inherited old CPU payload."""

    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = _json(manifest_path)
    _require(manifest.get("schema_version") == LEGACY_PROBE_SCHEMA_VERSION,
             "Inherited probe manifest has an unsupported schema")
    _require(manifest.get("state") == "prepared" and manifest.get("formal_result") is False
             and manifest.get("test_evaluated") is False,
             "Inherited probe manifest is not a non-formal prepared payload")
    _require(manifest.get("formal_checkpoint_reusable") is False,
             "Inherited probe payload must not be a formal checkpoint input")
    bound = manifest.get("prepared_inputs")
    _require(isinstance(bound, Mapping), "Legacy manifest has no prepared_inputs binding")
    prepared_path = Path(prepared_path).expanduser().resolve()
    _require(prepared_path == Path(str(bound.get("path", ""))).expanduser().resolve(),
             "CLI prepared payload differs from the legacy manifest")
    prepared_receipt = file_receipt(prepared_path)
    _require(prepared_receipt["sha256"] == bound.get("sha256"),
             "Inherited prepared payload fingerprint changed")
    source = verify_legacy_source_bindings(manifest)
    try:
        payload = torch.load(prepared_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        raise ChunkProbeError(f"Cannot load inherited prepared payload: {prepared_path}") from error
    _require(isinstance(payload, dict), "Inherited prepared payload is not a mapping")
    for key in ("candidate_batch", "eval_batch", "tail_batch", "relation_binding"):
        _require(key in payload, f"Inherited prepared payload misses {key!r}")
    _require(isinstance(payload["candidate_batch"], CandidateAlignmentBatch),
             "Inherited candidate payload is not CandidateAlignmentBatch")
    for key in ("eval_batch", "tail_batch"):
        _require(isinstance(payload[key], Batch), f"Inherited {key} is not a PyG Batch")
    _require(payload["candidate_batch"].negative_graphs is not None,
             "Inherited candidate payload has no negative graphs")
    summary = candidate_batch_summary(payload["candidate_batch"])
    _require(summary["logical_queries"] == TRAIN_BATCH_SIZE
             and summary["negative_graphs"] == TRAIN_BATCH_SIZE * NEGATIVE_COUNT,
             "Inherited candidate payload does not contain the registered 128x16 batch")
    _require(int(payload["eval_batch"].num_graphs) == 512
             and int(payload["tail_batch"].num_graphs) == 512,
             "Inherited validation payload does not contain both 512-graph batches")
    _require(payload["relation_binding"] == manifest.get("relation_binding"),
             "Inherited payload relation binding differs from its manifest")
    _require(manifest.get("validation_relation_binding") == manifest.get("relation_binding"),
             "Inherited validation relation binding differs from the candidate binding")
    return manifest, payload, {
        "manifest": file_receipt(manifest_path),
        "prepared_inputs": prepared_receipt,
        "source_bindings": source,
    }


def candidate_batch_summary(batch: CandidateAlignmentBatch) -> dict[str, Any]:
    """Summarize a candidate batch without moving or changing its tensors."""

    _require(isinstance(batch, CandidateAlignmentBatch), "Expected CandidateAlignmentBatch")
    ptr = batch.negative_ptr
    _require(isinstance(ptr, torch.Tensor) and ptr.device.type == "cpu" and ptr.dtype == torch.long
             and ptr.ndim == 1 and ptr.numel() >= 2, "Candidate negative_ptr must be CPU int64")
    _require(int(ptr[0]) == 0, "Candidate negative_ptr must start at zero")
    counts = ptr[1:] - ptr[:-1]
    _require(bool((counts >= 0).all()), "Candidate negative_ptr is not monotone")
    _require(int(ptr.numel() - 1) == TRAIN_BATCH_SIZE,
             f"Candidate batch must contain exactly {TRAIN_BATCH_SIZE} logical queries")
    negative_graphs = batch.negative_graphs
    observed = 0 if negative_graphs is None else int(negative_graphs.num_graphs)
    _require(observed == int(counts.sum()), "Candidate graph count differs from negative_ptr")
    _require(int(ptr[-1]) == observed, "Candidate negative_ptr does not end at the graph count")
    positive = batch.anchor[3]
    positive_count = int(positive.num_graphs)
    _require(positive_count == ptr.numel() - 1, "Positive graph count differs from logical queries")
    _require(isinstance(batch.raw_query_indices, torch.Tensor)
             and batch.raw_query_indices.device.type == "cpu"
             and int(batch.raw_query_indices.numel()) == ptr.numel() - 1,
             "Candidate raw query metadata count differs from logical queries")
    _require(int(batch.candidate_indices.numel()) == observed
             and int(batch.source_positions.numel()) == observed
             and batch.candidate_indices.device.type == "cpu"
             and batch.source_positions.device.type == "cpu",
             "Candidate metadata count differs from negative graphs")
    return {
        "logical_queries": int(ptr.numel() - 1),
        "positive_graphs": positive_count,
        "negative_graphs": observed,
        "total_molecule_graphs": positive_count + observed,
        "negative_min": int(counts.min()),
        "negative_max": int(counts.max()),
        "negative_mean": float(counts.float().mean()),
    }


def _batch_node_counts(batch: Batch) -> list[int]:
    _require(isinstance(batch, Batch), "Expected PyG Batch")
    ptr = getattr(batch, "ptr", None)
    x = getattr(batch, "x", None)
    _require(isinstance(ptr, torch.Tensor) and ptr.device.type == "cpu" and ptr.ndim == 1,
             "PyG batch must contain a CPU pointer")
    _require(isinstance(x, torch.Tensor) and x.device.type == "cpu" and ptr.numel() >= 2,
             "PyG batch must contain CPU node features")
    values = [int(value) for value in ptr.tolist()]
    _require(values[0] == 0 and values[-1] == int(x.shape[0])
             and all(stop > start for start, stop in zip(values[:-1], values[1:], strict=True)),
             "PyG batch pointer is invalid")
    return [stop - start for start, stop in zip(values[:-1], values[1:], strict=True)]


def _span_plan(batch: Batch, settings: GraphormerExecutionSettings) -> dict[str, Any]:
    counts = _batch_node_counts(batch)
    spans = plan_graph_batch_chunks(batch, settings, node_counts=counts)
    detail = []
    for start, stop in spans:
        span_counts = counts[start:stop]
        detail.append({
            "start": start,
            "stop": stop,
            "graphs": stop - start,
            "nodes": int(sum(span_counts)),
            "max_nodes": int(max(span_counts)),
            "padded_pairs": int((stop - start) * (max(span_counts) + 1) ** 2),
            "node_counts_sha256": _sha256_value(span_counts),
        })
    return {
        "graphs": len(counts),
        "nodes": int(sum(counts)),
        "min_nodes": int(min(counts)),
        "max_nodes": int(max(counts)),
        "node_counts_sha256": _sha256_value(counts),
        "spans": detail,
        "order": "input",
    }


def batch_execution_plan(batch: CandidateAlignmentBatch, settings: GraphormerExecutionSettings) -> dict[str, Any]:
    """Record chunk plans for positive and negative graphs in original order."""

    _require(isinstance(batch, CandidateAlignmentBatch), "Expected CandidateAlignmentBatch")
    return {
        "positive": _span_plan(batch.anchor[3], settings),
        "negative": _span_plan(batch.negative_graphs, settings),
    }


def molecule_batch_execution_plan(batch: Batch, settings: GraphormerExecutionSettings) -> dict[str, Any]:
    return {"molecules": _span_plan(batch, settings)}


def _rng_state_digest() -> dict[str, str]:
    torch_state = torch.random.get_rng_state().numpy().tobytes()
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    return {
        "torch": hashlib.sha256(torch_state).hexdigest(),
        "numpy": _sha256_value((numpy_state[0], numpy_state[1].tolist(), numpy_state[2:])),
        "python": _sha256_value(python_state),
    }


def seed_cpu_replay(seed: int = RESOURCE_REPLAY_SEED) -> dict[str, Any]:
    _require(isinstance(seed, int) and seed >= 0, "Resource replay seed must be non-negative")
    torch.random.default_generator.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return {"seed": seed, "after_seed": _rng_state_digest()}


def _dataset_cache_clear(dataset: CandidateAlignDataset) -> None:
    base = dataset.base
    graphs = getattr(dataset, "_graphs", None)
    if hasattr(graphs, "clear"):
        graphs.clear()
    mol_cache = getattr(base, "_mol_cache", None)
    if hasattr(mol_cache, "clear"):
        mol_cache.clear()
    relation_cache = getattr(base, "graphormer_cache", None)
    if relation_cache is not None:
        relation_cache.clear()


def _sampler_batch(
    masses: np.ndarray,
    raw_query_indices: np.ndarray,
    *,
    raw_query_index: int,
    dataset_epoch: int,
    batch_size: int = TRAIN_BATCH_SIZE,
    block_size: int = MASS_BLOCK_SIZE,
    seed: int = MASS_SAMPLER_SEED,
    expected_queries: int = FULL_TRAIN_QUERIES,
) -> dict[str, Any]:
    values = np.asarray(masses, dtype=np.float64)
    raw = np.asarray(raw_query_indices, dtype=np.int64)
    _require(isinstance(expected_queries, int) and expected_queries > 0,
             "Mass sampler expected query count must be positive")
    _require(values.ndim == 1 and len(values) == expected_queries,
             f"Mass sampler requires all {expected_queries} masses")
    _require(raw.shape == values.shape and len(np.unique(raw)) == len(raw)
             and np.array_equal(np.sort(raw), np.arange(expected_queries, dtype=np.int64)),
             "Candidate dataset raw query mapping is not a full permutation")
    _require(isinstance(dataset_epoch, int) and dataset_epoch >= 1, "Dataset epoch must be >=1")
    matches = np.flatnonzero(raw == int(raw_query_index))
    _require(len(matches) == 1, f"Raw query {raw_query_index} is not uniquely mapped")
    local_target = int(matches[0])
    sampler = MassBlockBatchSampler(values, batch_size=batch_size, block_size=block_size, seed=seed)
    sampler.epoch = dataset_epoch - 1
    sampler_epoch_before = sampler.epoch
    target_batch = None
    batch_position = None
    iterator = iter(sampler)
    for index, batch in enumerate(iterator):
        if local_target in batch:
            target_batch = [int(value) for value in batch]
            batch_position = index
            break
    _require(target_batch is not None, f"Sampler did not emit raw query {raw_query_index}")
    _require(sampler.last_audit is not None and sampler.last_audit["epoch"] == dataset_epoch,
             "Mass sampler internal epoch does not match dataset epoch")
    raw_batch = [int(raw[value]) for value in target_batch]
    return {
        "dataset_epoch": dataset_epoch,
        "sampler_epoch_before_iter": sampler_epoch_before,
        "sampler_audit": dict(sampler.last_audit),
        "batch_position": int(batch_position),
        "target_local_index": local_target,
        "target_raw_query_index": int(raw_query_index),
        "dataset_indices": target_batch,
        "raw_query_indices": raw_batch,
        "raw_query_indices_sha256": _sha256_value(raw_batch),
        "query_order": "MassBlockBatchSampler sort/tie/roll/block shuffle; input order preserved thereafter",
    }


def _node_ptr_view(node_ptr_path: Path, graph_count: int) -> np.memmap:
    _require(node_ptr_path.is_file(), f"node_ptr does not exist: {node_ptr_path}")
    _require(node_ptr_path.stat().st_size == (graph_count + 1) * NODE_PTR_DTYPE.itemsize,
             "node_ptr size does not match the audited full graph count")
    return np.memmap(node_ptr_path, dtype=NODE_PTR_DTYPE, mode="r", shape=(graph_count + 1,))


def verify_tail_evidence(
    receipt_path: str | Path,
    verification_path: str | Path,
    candidate_metadata_path: str | Path,
    node_ptr_path: str | Path,
    graph_cache_path: str | Path,
) -> dict[str, Any]:
    """Verify inherited tail evidence and selected graph pointer values."""

    receipt_path = Path(receipt_path).expanduser().resolve()
    verification_path = Path(verification_path).expanduser().resolve()
    receipt = _json(receipt_path)
    verification = _json(verification_path)
    _require(receipt.get("state") == "complete_train_graph_tail_diagnostic",
             "Tail receipt is not the verified diagnostic state")
    _require(verification.get("state") == "verified_train_graph_tail_diagnostic",
             "Tail root verification has an unexpected state")
    _require(verification.get("receipt_sha256") == sha256_file(receipt_path),
             "Tail root verification does not bind the receipt SHA")
    for field, expected in (
        ("all_tail_graphs_eligible_and_sampled_within_registered_horizon", True),
        ("formal_training_performed", False),
        ("gpu_used", False),
        ("fresh_full_graph_audit_performed", False),
    ):
        _require(verification.get(field) is expected, f"Tail verification field {field!r} is invalid")
    _require(int(verification.get("candidate_graphs", -1)) == TRAINING_GRAPH_COUNT,
             "Tail verification is bound to a different candidate graph count")
    node_summary = receipt.get("node_ptr_summary")
    _require(isinstance(node_summary, Mapping), "Tail receipt has no node_ptr summary")
    _require(int(node_summary.get("graph_count", -1)) == TRAINING_GRAPH_COUNT,
             "Tail receipt graph count differs from the full candidate graph count")
    node_ptr = Path(node_ptr_path).expanduser().resolve()
    graph_cache = Path(graph_cache_path).expanduser().resolve()
    cache_files = directory_receipt(
        graph_cache, ("manifest.json", "audit.json", "inputs.json", "preparation.json", "node_ptr.bin")
    )
    bindings = receipt.get("input_bindings", {}).get("critical_fingerprints_after", {})
    _require(isinstance(bindings, Mapping), "Tail receipt has no critical input fingerprints")
    metadata = file_receipt(candidate_metadata_path)
    _require(metadata["sha256"] == bindings.get("candidate_metadata", {}).get("sha256"),
             "Candidate metadata does not match tail evidence")
    graph_node_binding = bindings.get("graph_node_ptr")
    _require(isinstance(graph_node_binding, Mapping), "Tail receipt has no node_ptr binding")
    _require(node_ptr == Path(str(graph_node_binding.get("path", ""))).expanduser().resolve(),
             "CLI node_ptr differs from tail evidence")
    _require(file_receipt(node_ptr)["sha256"] == graph_node_binding.get("sha256"),
             "Candidate node_ptr SHA differs from tail evidence")
    expected_cache = {}
    for name, receipt_name in (
        ("manifest", "graph_manifest"),
        ("audit", "graph_audit"),
        ("inputs", "graph_inputs"),
        ("preparation", "graph_preparation"),
    ):
        expected = bindings.get(receipt_name)
        _require(isinstance(expected, Mapping), f"Tail receipt misses {receipt_name} binding")
        actual = cache_files["files"][f"{name}.json"]
        _require(actual["sha256"] == expected.get("sha256"), f"Tail cache {name} changed")
        expected_cache[name] = actual
    ptr = _node_ptr_view(node_ptr, TRAINING_GRAPH_COUNT)
    records = receipt.get("tail_analysis", {}).get("records")
    _require(isinstance(records, list), "Tail receipt has no tail records")
    result_cases: dict[str, Any] = {}
    for name, case in TAIL_CASES.items():
        matches = [record for record in records if record.get("candidate_index") == case["candidate_index"]]
        _require(len(matches) == 1, f"Tail receipt does not have unique {name} record")
        record = matches[0]
        _require(int(record.get("node_count", -1)) == case["original_node_count"],
                 f"Tail {name} node count differs from receipt")
        raw = str(case["raw_query_index"])
        exposure = record.get("sampling_exposure", {})
        first = exposure.get("first_graph_sampled_epoch_by_raw_query", {})
        _require(int(first.get(raw, -1)) == case["dataset_epoch"],
                 f"Tail {name} sampler epoch differs from receipt")
        _require(case["raw_query_index"] in record.get("raw_query_indices", []),
                 f"Tail {name} raw query is absent from its receipt record")
        row_details = record.get("row_details")
        _require(isinstance(row_details, list) and row_details,
                 f"Tail {name} has no row-level identity audit")
        eligible_details = [
            detail for detail in row_details
            if isinstance(detail, Mapping) and detail.get("candidate_identity_is_eligible_negative") is True
        ]
        _require(eligible_details,
                 f"Tail {name} has no audited eligible negative candidate")
        for detail in eligible_details:
            _require(detail.get("identity_filter_status") == "eligible_negative_2d_identity",
                     f"Tail {name} identity eligibility is not the audited 2D rule")
        start, stop = int(ptr[case["candidate_index"]]), int(ptr[case["candidate_index"] + 1])
        _require(stop > start and stop - start == case["original_node_count"],
                 f"Tail {name} node_ptr value differs from receipt")
        result_cases[name] = {
            "candidate_index": case["candidate_index"],
            "raw_query_index": case["raw_query_index"],
            "dataset_epoch": case["dataset_epoch"],
            "original_node_count": case["original_node_count"],
            "receipt_record": record,
            "node_ptr_span": [start, stop],
        }
    return {
        "schema": "inherited_d33_tail_diagnostic_v1",
        "receipt": file_receipt(receipt_path),
        "root_verification": file_receipt(verification_path),
        "candidate_metadata": metadata,
        "node_ptr": file_receipt(node_ptr),
        "graph_cache": {"path": str(graph_cache), "files": expected_cache},
        "verification": {
            "candidate_graphs": TRAINING_GRAPH_COUNT,
            "tail_graphs": int(verification["tail_graphs"]),
            "all_tail_graphs_eligible_and_sampled": True,
        },
        "cases": result_cases,
    }


def _verify_execution_config(path: Path) -> tuple[GraphormerExecutionSettings, dict[str, Any]]:
    value = _json(path)
    _require(value == EXECUTION_PRESET, "Execution config differs from the registered A33 chunk preset")
    settings = GraphormerExecutionSettings.from_dict(value)
    return settings, {"path": str(path.resolve()), "sha256": sha256_file(path), "settings": settings.as_dict()}


def _verify_legacy_input_paths(
    legacy: Mapping[str, Any],
    *,
    data_path: Path,
    candidate_input: Path,
    graphormer_config_path: Path,
    old_config_path: Path,
    candidate_metadata_path: Path,
) -> dict[str, Any]:
    inputs = legacy.get("inputs")
    _require(isinstance(inputs, Mapping), "Legacy manifest has no input bindings")
    bound_candidate = inputs.get("candidate_training_input")
    _require(isinstance(bound_candidate, Mapping), "Legacy candidate input binding is missing")
    _require(candidate_input == Path(str(bound_candidate["path"])).expanduser().resolve(),
             "Candidate input path differs from inherited manifest")
    _require(file_receipt(candidate_input)["sha256"] == bound_candidate.get("sha256"),
             "Candidate input changed from inherited manifest")
    bound_graph = inputs.get("graphormer_config")
    _require(isinstance(bound_graph, Mapping), "Legacy Graphormer config binding is missing")
    _require(graphormer_config_path == Path(str(bound_graph["path"])).expanduser().resolve(),
             "Graphormer config path differs from inherited manifest")
    _require(file_receipt(graphormer_config_path)["sha256"] == bound_graph.get("sha256"),
             "Graphormer config changed from inherited manifest")
    bound_config = inputs.get("config")
    _require(isinstance(bound_config, Mapping), "Legacy probe config binding is missing")
    _require(old_config_path == Path(str(bound_config["path"])).expanduser().resolve(),
             "Probe config path differs from inherited manifest")
    _require(file_receipt(old_config_path)["sha256"] == bound_config.get("sha256"),
             "Probe config changed from inherited manifest")
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - PyYAML is a project dependency
        raise ChunkProbeError("PyYAML is required to validate the inherited probe configuration") from error
    try:
        config_value = yaml.safe_load(old_config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ChunkProbeError(f"Cannot read inherited probe configuration: {old_config_path}") from error
    _require(isinstance(config_value, Mapping), "Inherited probe configuration is not a mapping")
    _require(config_value.get("model") == legacy.get("parent_model_config"),
             "Inherited probe model configuration differs from its manifest")
    _require(config_value.get("augmentation") == legacy.get("augmentation_config"),
             "Inherited probe augmentation differs from its manifest")
    data_config = config_value.get("data")
    _require(isinstance(data_config, Mapping)
             and data_config.get("tokenizer") == legacy.get("tokenizer_config"),
             "Inherited probe tokenizer configuration differs from its manifest")
    fulltrain_config = config_value.get("fulltrain")
    _require(isinstance(fulltrain_config, Mapping)
             and fulltrain_config.get("expected_counts") == legacy.get("expected_counts")
             and fulltrain_config.get("exclude_val_query_indices") == legacy.get("exclude_val_query_indices"),
             "Inherited probe full-train settings differ from its manifest")
    bound_data = Path(str(inputs.get("data_path", ""))).expanduser().resolve()
    _require(data_path == bound_data, "Data directory differs from inherited manifest")
    dataset_manifest = file_receipt(data_path / "dataset_manifest.json")
    expected_dataset_manifest = legacy.get("fulltrain_audit", {}).get("dataset_manifest_sha256")
    _require(dataset_manifest["sha256"] == expected_dataset_manifest,
             "Dataset manifest changed from inherited full-train audit")
    candidate_receipt = _json(candidate_input)
    provenance = candidate_receipt.get("provenance")
    _require(isinstance(provenance, Mapping), "Candidate input has no provenance")
    _require(Path(str(provenance.get("path", ""))).expanduser().resolve() == candidate_metadata_path,
             "Candidate metadata path differs from candidate receipt")
    metadata = file_receipt(candidate_metadata_path)
    _require(metadata["sha256"] == provenance.get("sha256"), "Candidate metadata SHA differs from receipt")
    return {
        "data_path": str(data_path),
        "dataset_manifest": dataset_manifest,
        "candidate_training_input": file_receipt(candidate_input),
        "candidate_metadata": metadata,
        "graphormer_config": file_receipt(graphormer_config_path),
        "probe_config": file_receipt(old_config_path),
    }


def build_candidate_context(
    *,
    data_path: Path,
    candidate_input: Path,
    legacy: Mapping[str, Any],
    relation_cache_bytes: int,
    base_graph_cache_size: int,
    candidate_graph_cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the production candidate dataset directly from lower-level APIs."""

    from SpecEmbedding.data.datasets_align import AlignGraphDataset
    from SpecEmbedding.data.tokenizer import Tokenizer
    from SpecEmbedding.utils.candidate_training import read_candidate_training_input
    from SpecEmbedding.utils.graphormer_probe import validate_complete_candidate_index
    from SpecEmbedding.utils.massspecgym_v15 import classified_full_spectra

    expected_counts = legacy.get("expected_counts")
    exclusions = legacy.get("exclude_val_query_indices")
    tokenizer_config = legacy.get("tokenizer_config")
    parent_config = legacy.get("parent_model_config")
    augment_config = legacy.get("augmentation_config")
    candidate_settings = legacy.get("candidate_settings")
    relation_settings_raw = legacy.get("relation_settings")
    _require(expected_counts == {"train": 194119, "val": 19429, "test": 17556},
             "Inherited manifest is not bound to MassSpecGym v1.5 full counts")
    _require(exclusions == [7686, 7687, 7688, 8464, 8465, 8466],
             "Inherited manifest validation exclusions changed")
    _require(isinstance(tokenizer_config, Mapping) and isinstance(parent_config, Mapping)
             and isinstance(augment_config, Mapping) and isinstance(candidate_settings, Mapping),
             "Inherited data/model configuration is incomplete")
    _require(candidate_settings == {
        "enabled": True, "negative_count": NEGATIVE_COUNT, "loss_weight": 2.0,
        "pool_cache_size": 128, "graph_cache_size": 10000,
    }, "Chunk probe requires the registered A12 natural-candidate settings")
    _require(augment_config.get("edge_mask_mode", "independent_rows") == "independent_rows",
             "Chunk probe requires the registered independent-row augmentation")
    _require(isinstance(relation_settings_raw, Mapping), "Inherited relation settings are missing")
    relation_settings = GraphormerRelationSettings(**dict(relation_settings_raw))
    candidates, candidate_receipt, candidate_fingerprint = read_candidate_training_input(
        candidate_input, data_path, dict(candidate_settings), dict(expected_counts), list(exclusions)
    )
    index_report = validate_complete_candidate_index(candidates, expected_queries=FULL_TRAIN_QUERIES)
    _require(candidate_receipt.get("settings") == dict(candidate_settings),
             "Candidate receipt settings changed during preparation")
    classified, fulltrain_audit = classified_full_spectra(
        data_path, dict(expected_counts), list(exclusions), Tokenizer(**dict(tokenizer_config))
    )
    relation_cache = GraphormerRelationCache(relation_settings, max_bytes=relation_cache_bytes)
    negative_graph_cache = None
    negative_graph_cache_binding = None
    candidate_graph_cache_load_seconds = 0.0
    if candidate_graph_cache_path is not None:
        from SpecEmbedding.utils.candidate_graph_cache import load_candidate_graph_cache

        graph_cache_load_started = time.perf_counter()
        negative_graph_cache, negative_graph_cache_binding = load_candidate_graph_cache(
            candidates, candidate_graph_cache_path,
        )
        candidate_graph_cache_load_seconds = time.perf_counter() - graph_cache_load_started
    train_dataset = AlignGraphDataset(
        data=classified["train_data"],
        keys=classified["train_keys"],
        n_views=1,
        is_augment=True,
        graph_cache_size=base_graph_cache_size,
        full_spectra=True,
        graph_policy=parent_config["mol_encoder"]["graph_policy"],
        augment_config=dict(augment_config),
        graphormer_settings=relation_settings,
        graphormer_cache=relation_cache,
    )
    candidate_dataset = CandidateAlignDataset(
        train_dataset,
        candidates,
        dataset_manifest_sha256=candidate_receipt["provenance"]["dataset_manifest_sha256"],
        negative_count=NEGATIVE_COUNT,
        seed=MASS_SAMPLER_SEED,
        graph_cache_size=int(candidate_settings["graph_cache_size"]),
        negative_graph_cache=negative_graph_cache,
    )
    _require(len(candidate_dataset) == FULL_TRAIN_QUERIES,
             "Candidate dataset does not cover all full-train queries")
    smiles = [
        classified["train_data"][key][offset]["smiles"]
        for key, offset in candidate_dataset.base._spectrum_indices
    ]
    masses = molecular_exact_masses(smiles)
    result = {
        "candidate_dataset": candidate_dataset,
        "candidates": candidates,
        "candidate_receipt": candidate_receipt,
        "candidate_fingerprint": candidate_fingerprint,
        "index_report": index_report,
        "classified": classified,
        "fulltrain_audit": fulltrain_audit,
        "masses": masses,
        "relation_settings": relation_settings,
        "relation_cache": relation_cache,
        "relation_binding": {
            "settings": relation_settings.as_config_dict(),
            "implementation_fingerprint": relation_cache.implementation_fingerprint,
            "backend_version": relation_settings.as_dict()["backend_version"],
        },
        "expected_counts": dict(expected_counts),
        "exclusions": list(exclusions),
        "candidate_settings": dict(candidate_settings),
        "base_graph_cache_size": int(base_graph_cache_size),
        "relation_cache_bytes": int(relation_cache_bytes),
        "candidate_graph_cache_load_seconds": candidate_graph_cache_load_seconds,
    }
    if negative_graph_cache_binding is not None:
        result["candidate_graph_cache_binding"] = negative_graph_cache_binding
    return result


def _case_batch_report(
    *,
    batch: CandidateAlignmentBatch,
    sampler: Mapping[str, Any],
    dataset: CandidateAlignDataset,
    node_ptr: np.memmap,
    case: Mapping[str, int],
    settings: GraphormerExecutionSettings,
    replay_seed: int,
    rng_before: Mapping[str, str],
    rng_after: Mapping[str, str],
    prepare_report: Mapping[str, Any],
) -> dict[str, Any]:
    summary = candidate_batch_summary(batch)
    raw_batch = [int(v) for v in batch.raw_query_indices.tolist()]
    dataset_indices = [int(v) for v in sampler["dataset_indices"]]
    _require(raw_batch == [int(dataset.raw_query_indices[v]) for v in dataset_indices],
             "Prepared batch raw query order differs from sampler order")
    negative_ptr = [int(v) for v in batch.negative_ptr.tolist()]
    candidate_indices = [int(v) for v in batch.candidate_indices.tolist()]
    source_positions = [int(v) for v in batch.source_positions.tolist()]
    expected_candidates: list[int] = []
    expected_positions: list[int] = []
    for local_index, start, stop in zip(dataset_indices, negative_ptr[:-1], negative_ptr[1:], strict=True):
        raw_query = int(dataset.raw_query_indices[local_index])
        sampled = dataset.candidates.sample(
            raw_query, negative_count=NEGATIVE_COUNT, seed=dataset.seed, epoch=int(case["dataset_epoch"])
        )
        expected_candidates.extend(int(v) for v in sampled.molecule_indices)
        expected_positions.extend(int(v) for v in sampled.source_positions)
        _require(0 < stop - start <= NEGATIVE_COUNT,
                 "Natural candidate sampler returned an invalid negative count")
        _require(stop - start == len(sampled.molecule_indices),
                 "Candidate negative_ptr does not match the natural sample for one query")
    _require(candidate_indices == expected_candidates and source_positions == expected_positions,
             "Prepared negatives differ from the natural TrainingCandidateIndex sampler")
    positive_actual_counts = _batch_node_counts(batch.anchor[3])
    positive_original_counts = []
    metadata = dataset.candidates.metadata
    raw_to_position = getattr(dataset.candidates, "_raw_to_position", {})
    for raw_query in raw_batch:
        _require(raw_query in raw_to_position, "Prepared query is absent from candidate metadata")
        row = int(metadata["query_target_rows"][raw_to_position[raw_query]])
        positive_ids = metadata["candidate_indices"][row][metadata["positive_mask"][row]]
        _require(len(positive_ids) == 1, "Candidate metadata does not have one positive molecule")
        molecule = int(positive_ids[0])
        _require(0 <= molecule < TRAINING_GRAPH_COUNT, "Positive candidate exceeds full graph cache")
        positive_original_counts.append(int(node_ptr[molecule + 1] - node_ptr[molecule]))
    original_counts = []
    for molecule in candidate_indices:
        _require(0 <= molecule < TRAINING_GRAPH_COUNT, "Candidate index exceeds full graph cache")
        original_counts.append(int(node_ptr[molecule + 1] - node_ptr[molecule]))
    actual_counts = _batch_node_counts(batch.negative_graphs)
    target_offsets = [
        index for index, value in enumerate(candidate_indices) if value == int(case["candidate_index"])
    ]
    _require(target_offsets, "Registered tail candidate was not naturally sampled in the selected batch")
    _require(all(original_counts[index] == int(case["original_node_count"]) for index in target_offsets),
             "Naturally sampled tail candidate node_ptr count differs from receipt")
    target_actual_counts = [actual_counts[index] for index in target_offsets]
    return {
        "state": "prepared_cpu_nonformal_diagnostic",
        "formal_result": False,
        "test_evaluated": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "replay": {
            "seed": replay_seed,
            "streams": ("torch_cpu", "numpy", "python"),
            "rng_before": dict(rng_before),
            "rng_after_cold_and_warm_replay": dict(rng_after),
            "warm_scope": "manual same-RNG same-batch replay; not a cross-epoch cache-rate estimate",
            "same_batch_data_and_sampling": bool(prepare_report.get("warm_replay", {}).get(
                "same_batch_data_and_sampling", False)),
            "rng_restored_after_warm": bool(prepare_report.get("warm_replay", {}).get(
                "rng_restored_after_warm", False)),
        },
        "sampler": dict(sampler),
        "batch_summary": summary,
        "raw_query_indices": raw_batch,
        "dataset_indices": dataset_indices,
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "negative_ptr": negative_ptr,
        "positive_original_node_counts": positive_original_counts,
        "positive_actual_augmented_node_counts": positive_actual_counts,
        "original_node_counts": original_counts,
        "actual_augmented_node_counts": actual_counts,
        "tail_candidate_positions": target_offsets,
        "tail_original_node_counts": [original_counts[index] for index in target_offsets],
        "tail_actual_augmented_node_counts": target_actual_counts,
        "batch_sha256": _batch_digest(batch),
        "chunk_plan": batch_execution_plan(batch, settings),
        "relation_cache": dict(prepare_report.get("relation_cache", {})),
        "candidate_graph_cache_entries": prepare_report.get("candidate_graph_cache_entries"),
        "base_graph_cache_entries": prepare_report.get("base_graph_cache_entries"),
        "original_order": "sampler batch order and flattened candidate order retained; no manual graph injection",
    }


def _batch_digest(value: Any) -> str:
    """Stable digest for the prepared CPU batch and its PyG tensors."""

    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if item is None:
            digest.update(b"none;")
        elif isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor;" + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, CandidateAlignmentBatch):
            digest.update(b"candidate;")
            update(item.anchor)
            update(item.negative_graphs)
            update(item.negative_ptr)
            update(item.raw_query_indices)
            update(item.candidate_indices)
            update(item.source_positions)
            update(item.adduct_ids)
            update(item.collision_energy)
            update(item.collision_energy_known)
        elif isinstance(item, Batch):
            digest.update(b"batch;")
            for key in sorted(item.keys()):
                digest.update(str(key).encode())
                update(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(b"sequence;" + str(len(item)).encode())
            for entry in item:
                update(entry)
        elif isinstance(item, (bool, int, float, str)):
            digest.update(type(item).__name__.encode() + _canonical_json(item).encode())
        else:
            raise ChunkProbeError(f"Unsupported batch digest value: {type(item)!r}")

    update(value)
    return digest.hexdigest()


def _save_torch_new(path: Path, value: Any) -> dict[str, Any]:
    _require(not path.exists(), f"Refusing to overwrite prepared case: {path}")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    _require(not temporary.exists(), f"Temporary output already exists: {temporary}")
    try:
        torch.save(value, temporary)
        with temporary.open("ab") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        # A hard link publishes the already-fsynced file without the target
        # clobber race of os.replace.  The output root is new and exclusive;
        # an existing target therefore fails closed even if another process
        # races this prepare invocation.
        os.link(temporary, path)
        temporary.unlink()
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return file_receipt(path)


def write_json_new(path: str | Path, value: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(path)
    _require(not path.exists(), f"Refusing to overwrite output: {path}")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    _require(not temporary.exists(), f"Temporary output already exists: {temporary}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Publish without replacing an existing result.  ``os.link`` is
        # atomic for the same output filesystem and leaves the temporary file
        # available for cleanup if a concurrent writer won the race.
        os.link(temporary, path)
        temporary.unlink()
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return file_receipt(path)


def _verify_graphormer_config(path: Path, legacy: Mapping[str, Any]) -> dict[str, Any]:
    from SpecEmbedding.models_graphormer import normalize_graphormer_config

    value = _json(path)
    normalized = normalize_graphormer_config(value)
    _require(normalized == legacy.get("graphormer_config"),
             "Graphormer model configuration differs from inherited probe manifest")
    return {"path": str(path), "sha256": sha256_file(path), "settings": normalized}


def prepare_chunk_probe(
    *,
    output_root: str | Path,
    old_manifest_path: str | Path,
    old_prepared_inputs_path: str | Path,
    tail_receipt_path: str | Path,
    tail_verification_path: str | Path,
    candidate_metadata_path: str | Path,
    node_ptr_path: str | Path,
    training_graph_cache_path: str | Path,
    data_path: str | Path,
    candidate_training_input_path: str | Path,
    old_probe_config_path: str | Path,
    graphormer_config_path: str | Path,
    execution_config_path: str | Path,
    legacy_request_path: str | Path | None = None,
    replay_seed: int = RESOURCE_REPLAY_SEED,
) -> dict[str, Any]:
    """Prepare canonical and real tail batches below a new, empty output root."""

    output_root = Path(output_root).expanduser().resolve()
    _require(output_root.is_absolute() and not output_root.is_relative_to(Path("/home")),
             "Chunk probe output must be an absolute external-storage or /tmp path")
    _require(not output_root.exists(), f"Refusing an existing chunk probe output root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    started = time.time()
    try:
        old_manifest_path = Path(old_manifest_path).expanduser().resolve()
        old_prepared_inputs_path = Path(old_prepared_inputs_path).expanduser().resolve()
        data_path = Path(data_path).expanduser().resolve()
        candidate_training_input_path = Path(candidate_training_input_path).expanduser().resolve()
        candidate_metadata_path = Path(candidate_metadata_path).expanduser().resolve()
        graphormer_config_path = Path(graphormer_config_path).expanduser().resolve()
        old_probe_config_path = Path(old_probe_config_path).expanduser().resolve()
        execution_config_path = Path(execution_config_path).expanduser().resolve()
        node_ptr_path = Path(node_ptr_path).expanduser().resolve()
        training_graph_cache_path = Path(training_graph_cache_path).expanduser().resolve()
        for path in (data_path, candidate_training_input_path, candidate_metadata_path, graphormer_config_path,
                     old_probe_config_path, execution_config_path, node_ptr_path, training_graph_cache_path):
            _require(not path.is_relative_to(Path("/home")), f"Input must not come from /home: {path}")
        legacy, inherited_payload, inherited_receipts = _load_legacy_payload(
            old_manifest_path, old_prepared_inputs_path
        )
        if legacy_request_path is not None:
            inherited_receipts["source_bindings"] = verify_legacy_source_bindings(
                legacy, legacy_request_path=legacy_request_path
            )
        input_receipts_before = _verify_legacy_input_paths(
            legacy,
            data_path=data_path,
            candidate_input=candidate_training_input_path,
            graphormer_config_path=graphormer_config_path,
            old_config_path=old_probe_config_path,
            candidate_metadata_path=candidate_metadata_path,
        )
        tail_evidence = verify_tail_evidence(
            tail_receipt_path,
            tail_verification_path,
            candidate_metadata_path,
            node_ptr_path,
            training_graph_cache_path,
        )
        execution, execution_receipt = _verify_execution_config(execution_config_path)
        graph_config_receipt = _verify_graphormer_config(graphormer_config_path, legacy)
        current_sources = current_source_bindings()
        _require(replay_seed == RESOURCE_REPLAY_SEED,
                 f"Resource replay seed is fixed at {RESOURCE_REPLAY_SEED}; refusing drift")
        context = build_candidate_context(
            data_path=data_path,
            candidate_input=candidate_training_input_path,
            legacy=legacy,
            relation_cache_bytes=int(legacy["relation_cache_bytes"]),
            base_graph_cache_size=int(legacy["base_graph_cache_size"]),
        )
        _require(context["relation_binding"] == legacy.get("relation_binding"),
                 "Prepared relation implementation differs from the inherited legacy binding")
        _require(context["relation_binding"] == inherited_payload.get("relation_binding"),
                 "Prepared relation implementation differs from the inherited payload binding")
        _require(context["fulltrain_audit"] == legacy.get("fulltrain_audit"),
                 "Fresh full-train audit differs from the inherited legacy audit")
        node_ptr = _node_ptr_view(node_ptr_path, TRAINING_GRAPH_COUNT)
        canonical_candidate = inherited_payload["candidate_batch"]
        canonical_eval = inherited_payload["eval_batch"]
        canonical_tail = inherited_payload["tail_batch"]
        canonical_report = {
            "candidate": {
                "payload_sha256": _batch_digest(canonical_candidate),
                "summary": candidate_batch_summary(canonical_candidate),
                "chunk_plan": batch_execution_plan(canonical_candidate, execution),
                "source": "inherited legacy prepared_inputs.pt; read-only",
            },
            "validation_eval": {
                "summary": {"graphs": int(canonical_eval.num_graphs)},
                "chunk_plan": molecule_batch_execution_plan(canonical_eval, execution),
                "source": "inherited legacy prepared_inputs.pt; read-only",
            },
            "validation_tail": {
                "summary": {"graphs": int(canonical_tail.num_graphs)},
                "chunk_plan": molecule_batch_execution_plan(canonical_tail, execution),
                "source": "inherited legacy prepared_inputs.pt; read-only",
            },
        }
        cases: dict[str, Any] = {}
        dataset = context["candidate_dataset"]
        raw_mapping = np.asarray(dataset.raw_query_indices, dtype=np.int64)
        for name, case in TAIL_CASES.items():
            _dataset_cache_clear(dataset)
            sampler = _sampler_batch(
                context["masses"], raw_mapping,
                raw_query_index=case["raw_query_index"], dataset_epoch=case["dataset_epoch"],
            )
            sampled = context["candidates"].sample(
                case["raw_query_index"], negative_count=NEGATIVE_COUNT,
                seed=MASS_SAMPLER_SEED, epoch=case["dataset_epoch"],
            )
            _require(case["candidate_index"] in [int(v) for v in sampled.molecule_indices],
                     f"Registered {name} candidate is not a natural negative for its target query")
            seed_cpu_replay(replay_seed)
            rng_before = _rng_state_digest()
            from SpecEmbedding.utils.graphormer_probe import prepare_fixed_candidate_batch_with_replay

            batch, prepare_report = prepare_fixed_candidate_batch_with_replay(
                dataset, sampler["dataset_indices"], epoch=case["dataset_epoch"],
                expected_queries=FULL_TRAIN_QUERIES, max_negatives=NEGATIVE_COUNT,
            )
            rng_after = _rng_state_digest()
            case_report = _case_batch_report(
                batch=batch,
                sampler=sampler,
                dataset=dataset,
                node_ptr=node_ptr,
                case=case,
                settings=execution,
                replay_seed=replay_seed,
                rng_before=rng_before,
                rng_after=rng_after,
                prepare_report=prepare_report,
            )
            payload_path = output_root / f"{name}.pt"
            payload_receipt = _save_torch_new(payload_path, {
                "schema_version": CHUNK_PROBE_SCHEMA_VERSION,
                "state": "prepared_cpu_nonformal_diagnostic",
                "formal_checkpoint_reusable": False,
                "case": name,
                "batch": batch,
                "sampler": sampler,
                "execution": execution.as_dict(),
                "relation_binding": context["relation_binding"],
            })
            case_report["payload"] = payload_receipt
            case_report["tail_evidence"] = tail_evidence["cases"][name]
            cases[name] = case_report
        input_receipts_after = _verify_legacy_input_paths(
            legacy,
            data_path=data_path,
            candidate_input=candidate_training_input_path,
            graphormer_config_path=graphormer_config_path,
            old_config_path=old_probe_config_path,
            candidate_metadata_path=candidate_metadata_path,
        )
        _require(input_receipts_before == input_receipts_after,
                 "Bound source/data/candidate inputs changed during CPU preparation")
        legacy_source_after = verify_legacy_source_bindings(
            legacy, legacy_request_path=legacy_request_path
        ) if legacy_request_path is not None else verify_legacy_source_bindings(legacy)
        inherited_after = {
            "manifest": file_receipt(old_manifest_path),
            "prepared_inputs": file_receipt(old_prepared_inputs_path),
        }
        _require(inherited_after == {
            "manifest": inherited_receipts["manifest"],
            "prepared_inputs": inherited_receipts["prepared_inputs"],
        }, "Inherited legacy manifest or payload changed during CPU preparation")
        tail_evidence_after = verify_tail_evidence(
            tail_receipt_path,
            tail_verification_path,
            candidate_metadata_path,
            node_ptr_path,
            training_graph_cache_path,
        )
        execution_after, execution_receipt_after = _verify_execution_config(execution_config_path)
        graph_config_receipt_after = _verify_graphormer_config(graphormer_config_path, legacy)
        current_sources_after = current_source_bindings()
        _require(legacy_source_after == inherited_receipts["source_bindings"],
                 "Legacy source changed during CPU preparation")
        _require(tail_evidence_after == tail_evidence,
                 "Tail receipt, node_ptr, or graph-cache binding changed during CPU preparation")
        _require(execution_after.as_dict() == execution.as_dict()
                 and execution_receipt_after == execution_receipt,
                 "Execution config changed during CPU preparation")
        _require(graph_config_receipt_after == graph_config_receipt,
                 "Graphormer config changed during CPU preparation")
        _require(current_sources_after == current_sources,
                 "Active source changed during CPU preparation")
        relation_binding_after = {
            "settings": context["relation_settings"].as_config_dict(),
            "implementation_fingerprint": context["relation_cache"].implementation_fingerprint,
            "backend_version": context["relation_settings"].as_dict()["backend_version"],
        }
        _require(relation_binding_after == context["relation_binding"],
                 "Relation implementation binding became inconsistent during CPU preparation")
        manifest = {
            "schema_version": CHUNK_PROBE_SCHEMA_VERSION,
            "state": "prepared_cpu_nonformal_diagnostic",
            "formal_result": False,
            "test_evaluated": False,
            "formal_checkpoint_reusable": False,
            "model_forward_performed": False,
            "gpu_used": False,
            "runtime_root": str(output_root),
            "source_bindings": current_sources,
            "legacy_source_bindings": inherited_receipts["source_bindings"],
            "inherited_legacy_probe": inherited_receipts,
            "inputs": {
                **input_receipts_before,
                "old_manifest": inherited_receipts["manifest"],
                "old_prepared_inputs": inherited_receipts["prepared_inputs"],
                "tail_receipt": file_receipt(tail_receipt_path),
                "tail_root_verification": file_receipt(tail_verification_path),
                "node_ptr": file_receipt(node_ptr_path),
                "training_graph_cache": tail_evidence["graph_cache"],
                "execution_config": execution_receipt,
                "old_probe_config": file_receipt(old_probe_config_path),
                "graphormer_config": graph_config_receipt,
            },
            "input_fingerprints": {
                "before": {
                    "legacy_source_bindings": inherited_receipts["source_bindings"],
                    "legacy_payload": {
                        "manifest": inherited_receipts["manifest"],
                        "prepared_inputs": inherited_receipts["prepared_inputs"],
                    },
                    "inputs": input_receipts_before,
                    "tail_evidence": tail_evidence,
                    "execution_config": execution_receipt,
                    "relation_binding": context["relation_binding"],
                    "graphormer_config": graph_config_receipt,
                    "active_source_bindings": current_sources,
                },
                "after": {
                    "legacy_source_bindings": legacy_source_after,
                    "legacy_payload": inherited_after,
                    "inputs": input_receipts_after,
                    "tail_evidence": tail_evidence_after,
                    "execution_config": execution_receipt_after,
                    "relation_binding": relation_binding_after,
                    "graphormer_config": graph_config_receipt_after,
                    "active_source_bindings": current_sources_after,
                },
            },
            "protocol": {
                "dataset": "MassSpecGym v1.5",
                "expected_counts": context["expected_counts"],
                "validation_exclusions": context["exclusions"],
                "full_train_queries": FULL_TRAIN_QUERIES,
                "candidate_type": "mass",
                "candidate_pool": "top-256 natural candidates",
                "forcing": False,
                "negative_count": NEGATIVE_COUNT,
                "batch_size": TRAIN_BATCH_SIZE,
                "mass_block_size": MASS_BLOCK_SIZE,
                "mass_sampler_seed": MASS_SAMPLER_SEED,
                "replay_seed": replay_seed,
            },
            "execution": execution.as_dict(),
            "candidate_settings": context["candidate_settings"],
            "relation_settings": context["relation_settings"].as_dict(),
            "relation_binding": context["relation_binding"],
            "candidate_index": context["index_report"],
            "fulltrain_audit": context["fulltrain_audit"],
            "tail_evidence": tail_evidence,
            "canonical_inherited": canonical_report,
            "cases": cases,
            "limitations": [
                "CPU resource preparation only; no real model forward, CUDA, training, test evaluation, or checkpoint.",
                "Canonical 128x16 and both validation batches are inherited read-only from the legacy probe payload.",
                "Tail batches are exact sampler/manual RNG replays for resource diagnosis, not historical training RNG traces.",
                "Original node counts come from the verified graph-cache node_ptr; augmentation may delete nodes.",
                "A later CUDA measurement must perform its own checkpoint/no-checkpoint gradient and RNG validation.",
            ],
            "created_unix": started,
        }
        write_json_new(output_root / "probe_manifest.json", manifest)
        return manifest
    except Exception as error:
        failure = {
            "schema_version": CHUNK_PROBE_SCHEMA_VERSION,
            "state": "prepare_failed",
            "formal_result": False,
            "model_forward_performed": False,
            "gpu_used": False,
            "runtime_root": str(output_root),
            "error_type": type(error).__name__,
            "error": str(error),
            "created_unix": started,
        }
        if not (output_root / "failure.json").exists():
            write_json_new(output_root / "failure.json", failure)
        raise


__all__ = [
    "CHUNK_PROBE_SCHEMA_VERSION",
    "EXECUTION_PRESET",
    "FULL_TRAIN_QUERIES",
    "MASS_BLOCK_SIZE",
    "MASS_SAMPLER_SEED",
    "NEGATIVE_COUNT",
    "RESOURCE_REPLAY_SEED",
    "TAIL_CASES",
    "TRAIN_BATCH_SIZE",
    "ChunkProbeError",
    "batch_execution_plan",
    "build_candidate_context",
    "candidate_batch_summary",
    "current_source_bindings",
    "file_receipt",
    "molecule_batch_execution_plan",
    "prepare_chunk_probe",
    "sha256_file",
    "verify_legacy_source_bindings",
    "verify_tail_evidence",
    "write_json_new",
]
