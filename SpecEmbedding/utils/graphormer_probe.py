"""A33 Graphormer resource-preflight helpers.

The preflight is deliberately separate from formal training.  CPU preparation
uses the audited full natural-candidate dataset and its existing collator; the
CUDA phase reuses the serialized prepared batch and calls
``CandidateTrainerAlign.training_batch_loss``.  The resulting report is a
resource smoke only: it never evaluates test labels and never produces a
formal checkpoint input.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from SpecEmbedding.data.datasets_candidates import (
    CandidateAlignDataset,
    CandidateAlignmentBatch,
    candidate_align_collate_fn,
)
from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
from SpecEmbedding.models_graphormer import GraphormerAlignmentModel, normalize_graphormer_config
from SpecEmbedding.models_precursor_delta import build_spectrum_encoder
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils.graphormer_execution import (
    GraphormerExecutionSettings,
    normalize_graphormer_execution,
)
from SpecEmbedding.utils.graphormer_relations import (
    GraphormerRelationCache,
    GraphormerRelationSettings,
    prepare_graph,
)
from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler
from SpecEmbedding.utils.retrieval_validation import (
    load_validation_graph_cache,
    load_validation_index,
)

PROBE_SCHEMA_VERSION = 2
FULL_TRAIN_QUERIES = 194_119
PROBE_BATCH_SIZE = 128
PROBE_NEGATIVE_MAX = 16
MASS_SAMPLER_SEED = 42
MASS_BLOCK_SIZE = 32
PROBE_EPOCH = 1
TAIL_MOLECULE_INDEX = 88_261
TAIL_NODE_COUNT = 309
EVAL_MOLECULE_BATCH = 512
_GRAPHORMER_RELATION_FIELDS = (
    "gr_node_ids", "gr_num_nodes", "gr_degree", "gr_distance",
    "gr_in_degree", "gr_out_degree", "gr_path_edges", "gr_path_length",
)

# These are the source files that define the prepared batch and its execution
# path.  A CPU-prepared ``.pt`` file is only useful with the exact same code
# and base configuration that produced it; keeping this list here gives the
# measure phase one fail-closed binding instead of relying on the caller's
# current checkout by convention.
_PROBE_SOURCE_RELATIVE_PATHS = {
    "probe_entry": "probe_graphormer_resources.py",
    "probe_module": "SpecEmbedding/utils/graphormer_probe.py",
    "graphormer_relations": "SpecEmbedding/utils/graphormer_relations.py",
    "graphormer_model": "SpecEmbedding/models_graphormer.py",
    "datasets_align": "SpecEmbedding/data/datasets_align.py",
    "datasets_candidates": "SpecEmbedding/data/datasets_candidates.py",
    "trainer_candidates": "SpecEmbedding/trainer/trainer_candidates.py",
}


@dataclass(frozen=True)
class ProbeBatchSummary:
    """Counts bound to one prepared natural-candidate batch."""

    logical_queries: int
    positive_graphs: int
    negative_graphs: int
    total_molecule_graphs: int
    negative_min: int
    negative_max: int
    negative_mean: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "logical_queries": self.logical_queries,
            "positive_graphs": self.positive_graphs,
            "negative_graphs": self.negative_graphs,
            "total_molecule_graphs": self.total_molecule_graphs,
            "negative_min": self.negative_min,
            "negative_max": self.negative_max,
            "negative_mean": self.negative_mean,
        }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repository_root() -> Path:
    """Resolve the repository root for a fixed source worktree."""
    return Path(__file__).resolve().parents[2]


def source_bindings() -> dict[str, Any]:
    """Return hashes for every source module used by the resource probe.

    The returned mapping is serialized in the CPU preparation manifest.  It is
    intentionally computed from the active source worktree at each call so a
    later ``measure`` invocation cannot silently reuse prepared relations after
    an implementation or parameter change.
    """
    root = _repository_root()
    files: dict[str, dict[str, str]] = {}
    for name, relative in _PROBE_SOURCE_RELATIVE_PATHS.items():
        path = (root / relative).resolve()
        _require(path.is_file(), f"Probe source binding is missing: {path}")
        files[name] = {"path": str(path), "sha256": sha256_file(path)}
    params = (root / "params.yaml").resolve()
    _require(params.is_file(), f"Probe source binding is missing: {params}")
    params_receipt = {"path": str(params), "sha256": sha256_file(params)}
    return {
        "files": files,
        "params": params_receipt,
        "params_sha256": params_receipt["sha256"],
    }


def verify_source_bindings(expected: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a prepared manifest against the current source worktree."""
    if not isinstance(expected, Mapping):
        raise ValueError("Probe manifest is missing source bindings")
    current = source_bindings()
    if dict(expected) != current:
        raise ValueError("Probe source or params binding changed after CPU preparation")
    return current


def relation_binding(cache: GraphormerRelationCache) -> dict[str, Any]:
    """Return the implementation/provenance binding for prepared relations."""
    settings = cache.settings
    settings_receipt = settings.as_dict()
    return {
        "settings": settings.as_config_dict(),
        "implementation_fingerprint": cache.implementation_fingerprint,
        "backend_version": settings_receipt["backend_version"],
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def require_external_runtime_root(path: str | Path, *, must_exist: bool = False) -> Path:
    """Require a dedicated absolute runtime outside ``/home``.

    The check is intentionally independent of the formal runner's storage
    environment.  A probe must not accidentally write its serialized graphs or
    report into a source checkout or an existing formal output directory.
    """

    root = Path(path).expanduser().resolve()
    _require(root.is_absolute(), "Probe runtime root must be an absolute path")
    _require(not root.is_relative_to(Path("/home")),
             "Probe runtime must be external to /home; use /data1 or /tmp")
    if must_exist:
        _require(root.is_dir(), f"Probe runtime root does not exist: {root}")
    return root


def validate_complete_candidate_index(index, *, expected_queries: int = FULL_TRAIN_QUERIES) -> dict[str, Any]:
    """Fail closed unless the full 194119-query natural index is present."""

    from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

    _require(isinstance(index, TrainingCandidateIndex), "Probe requires a verified TrainingCandidateIndex")
    _require(len(index) == expected_queries,
             f"Probe candidate index must contain {expected_queries} queries, got {len(index)}")
    metadata = index.metadata
    raw = np.asarray(metadata.get("raw_query_indices"))
    _require(raw.ndim == 1 and raw.dtype.kind in "iu" and np.array_equal(raw, np.arange(expected_queries)),
             "Probe candidate index must preserve every raw training query in order")
    query_rows = np.asarray(metadata.get("query_target_rows"))
    candidate_indices = np.asarray(metadata.get("candidate_indices"))
    source_positions = np.asarray(metadata.get("source_positions"))
    positive_mask = np.asarray(metadata.get("positive_mask"))
    _require(query_rows.ndim == 1 and query_rows.dtype.kind in "iu" and len(query_rows) == expected_queries,
             "Probe candidate index has an incomplete query-to-target mapping")
    _require(candidate_indices.ndim == 2 and candidate_indices.shape[0] > 0,
             "Probe candidate index has an incomplete candidate matrix")
    _require(np.all((query_rows >= 0) & (query_rows < candidate_indices.shape[0]))
             and np.array_equal(np.unique(query_rows), np.arange(candidate_indices.shape[0])),
             "Probe candidate index does not cover every target row")
    _require(source_positions.shape == positive_mask.shape == candidate_indices.shape,
             "Probe candidate index candidate/source/positive shapes differ")
    _require(candidate_indices.shape[1] <= 256, "Probe candidate index exceeds the fixed top-256 protocol")
    _require(candidate_indices.dtype.kind in "iu" and source_positions.dtype.kind in "iu"
             and positive_mask.dtype == np.bool_, "Probe candidate index arrays have invalid dtypes")
    _require(np.all((candidate_indices >= -1) & (candidate_indices < len(metadata["mol_smiles"])))
             and not positive_mask[candidate_indices < 0].any()
             and np.all(source_positions[candidate_indices < 0] == -1),
             "Probe candidate index contains invalid padding or molecule IDs")
    return {
        "queries": expected_queries,
        "target_rows": int(candidate_indices.shape[0]),
        "candidate_width": int(candidate_indices.shape[1]),
        "molecules": len(metadata["mol_smiles"]),
        "candidate_entries": int(np.count_nonzero(candidate_indices >= 0)),
        "positive_queries": int(np.count_nonzero(positive_mask[query_rows].any(axis=1))),
        "raw_query_indices_sha256": _sha256_bytes(raw.astype("<i8", copy=False).tobytes()),
    }


def fixed_mass_sampler_first_batch(
    masses,
    *,
    batch_size: int = PROBE_BATCH_SIZE,
    block_size: int = MASS_BLOCK_SIZE,
    seed: int = MASS_SAMPLER_SEED,
    expected_queries: int = FULL_TRAIN_QUERIES,
) -> list[int]:
    """Return the first batch of the registered full-train mass sampler."""

    values = np.asarray(masses, dtype=np.float64)
    _require(values.shape == (expected_queries,),
             f"Mass sampler must receive all {expected_queries} training masses")
    sampler = MassBlockBatchSampler(values, batch_size=batch_size, block_size=block_size, seed=seed)
    first = next(iter(sampler))
    _require(len(first) == batch_size, "The registered first mass batch is incomplete")
    _require(len(set(first)) == batch_size and all(0 <= int(index) < expected_queries for index in first),
             "The registered first mass batch duplicated or lost a training query")
    return [int(index) for index in first]


def summarize_candidate_batch(
    batch: CandidateAlignmentBatch,
    *,
    expected_queries: int = PROBE_BATCH_SIZE,
    max_negatives: int = PROBE_NEGATIVE_MAX,
) -> ProbeBatchSummary:
    """Count candidates without changing the logical query batch size."""

    _require(isinstance(batch, CandidateAlignmentBatch), "Probe requires CandidateAlignmentBatch")
    _require(isinstance(batch.negative_ptr, torch.Tensor) and batch.negative_ptr.dtype == torch.long,
             "Probe candidate pointers must be CPU int64")
    _require(batch.negative_ptr.device.type == "cpu" and batch.negative_ptr.ndim == 1,
             "Probe candidate pointers must remain on CPU")
    _require(isinstance(batch.candidate_indices, torch.Tensor)
             and isinstance(batch.source_positions, torch.Tensor)
             and batch.candidate_indices.device.type == "cpu"
             and batch.source_positions.device.type == "cpu",
             "Probe candidate metadata must remain on CPU")
    queries = int(batch.negative_ptr.numel() - 1)
    _require(queries == expected_queries, f"Probe logical batch must contain {expected_queries} queries")
    counts = batch.negative_ptr[1:] - batch.negative_ptr[:-1]
    _require(bool((counts >= 0).all()), "Probe candidate pointers are not monotone")
    _require(int(counts.max()) <= max_negatives,
             f"Probe candidate batch has more than {max_negatives} negatives for one query")
    _require(int(batch.candidate_indices.numel()) == int(counts.sum())
             and int(batch.source_positions.numel()) == int(counts.sum()),
             "Probe candidate metadata does not match flattened negative graphs")
    molecules = batch.anchor[3]
    positive_graphs = int(molecules.num_graphs) if hasattr(molecules, "num_graphs") else len(molecules)
    negative_graphs = int(counts.sum())
    negative_payload = batch.negative_graphs
    observed_negative_graphs = (0 if negative_payload is None
                                else int(negative_payload.num_graphs)
                                if hasattr(negative_payload, "num_graphs") else len(negative_payload))
    _require(observed_negative_graphs == negative_graphs,
             "Probe negative graph count differs from flattened candidate metadata")
    _require(positive_graphs == expected_queries,
             "Probe positive graph count differs from the logical query batch")
    return ProbeBatchSummary(
        logical_queries=queries,
        positive_graphs=positive_graphs,
        negative_graphs=negative_graphs,
        total_molecule_graphs=positive_graphs + negative_graphs,
        negative_min=int(counts.min()),
        negative_max=int(counts.max()),
        negative_mean=float(counts.float().mean()),
    )


def _relation_cache_report(cache: GraphormerRelationCache, before: Mapping[str, Any]) -> dict[str, Any]:
    after = cache.stats()
    return {
        "before": dict(before),
        "after": dict(after),
        "lookups": int(after["hits"] + after["misses"] - before["hits"] - before["misses"]),
        "hits": int(after["hits"] - before["hits"]),
        "misses": int(after["misses"] - before["misses"]),
        "bytes_used": int(after["bytes_used"]),
        "entries": int(after["entries"]),
    }


def _capture_rng_state() -> tuple[torch.Tensor, tuple, tuple]:
    """Capture the three RNG streams used by the production CPU data path."""

    return (
        torch.random.get_rng_state().clone(),
        copy.deepcopy(np.random.get_state()),
        copy.deepcopy(random.getstate()),
    )


def _restore_rng_state(state: tuple[torch.Tensor, tuple, tuple]) -> None:
    """Restore a state returned by :func:`_capture_rng_state`."""

    torch.random.set_rng_state(state[0].clone())
    np.random.set_state(copy.deepcopy(state[1]))
    random.setstate(copy.deepcopy(state[2]))


def _rng_states_equal(left: tuple[torch.Tensor, tuple, tuple], right: tuple[torch.Tensor, tuple, tuple]) -> bool:
    """Compare Torch, NumPy and Python RNG states without advancing them."""

    return bool(
        torch.equal(left[0], right[0])
        and left[1][0] == right[1][0]
        and np.array_equal(left[1][1], right[1][1])
        and left[1][2:] == right[1][2:]
        and left[2] == right[2]
    )


def _update_batch_digest(digest: Any, value: Any) -> None:
    """Hash every tensor/attribute in a prepared batch, including PyG metadata."""

    if value is None:
        digest.update(b"none;")
        return
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor;")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"ndarray;")
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
        digest.update(array.tobytes())
        return
    if isinstance(value, CandidateAlignmentBatch):
        digest.update(b"candidate_alignment_batch;")
        for item in fields(value):
            digest.update(item.name.encode("utf-8"))
            _update_batch_digest(digest, getattr(value, item.name))
        return
    if isinstance(value, Batch):
        digest.update(b"pyg_batch;")
        for name in sorted(value.keys()):
            digest.update(name.encode("utf-8"))
            _update_batch_digest(digest, value[name])
        return
    if isinstance(value, (tuple, list)):
        digest.update(b"sequence;")
        digest.update(str(len(value)).encode("ascii"))
        for item in value:
            _update_batch_digest(digest, item)
        return
    if isinstance(value, (bool, int, float, str)):
        digest.update(type(value).__name__.encode("ascii"))
        digest.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return
    raise TypeError(f"Unsupported prepared-batch value for digest: {type(value)!r}")


def prepared_batch_sha256(value: Any) -> str:
    """Return a digest of all data and sampling metadata in a prepared batch."""

    digest = hashlib.sha256()
    _update_batch_digest(digest, value)
    return digest.hexdigest()


def _replay_report(cold: Mapping[str, Any], warm: Mapping[str, Any], *, cold_digest: str,
                   warm_digest: str, rng_before_equal: bool, rng_after_equal: bool,
                   rng_restored: bool, scope: str) -> dict[str, Any]:
    """Keep warm replay accounting compact and explicit about its limited scope."""

    return {
        "scope": scope,
        "same_batch_data_and_sampling": cold_digest == warm_digest,
        "cold_batch_sha256": cold_digest,
        "warm_batch_sha256": warm_digest,
        "rng_before_equal": rng_before_equal,
        "rng_after_cold_equal": rng_after_equal,
        "rng_restored_after_warm": rng_restored,
        "cold_cpu_prepare_seconds": cold["cpu_prepare_seconds"],
        "warm_cpu_prepare_seconds": warm["cpu_prepare_seconds"],
        "cold_relation_cache": cold.get("relation_cache"),
        "warm_relation_cache": warm.get("relation_cache"),
        "cold_candidate_graph_cache_entries": cold.get("candidate_graph_cache_entries"),
        "warm_candidate_graph_cache_entries": warm.get("candidate_graph_cache_entries"),
        "cold_base_graph_cache_entries": cold.get("base_graph_cache_entries"),
        "warm_base_graph_cache_entries": warm.get("base_graph_cache_entries"),
    }


def prepare_fixed_candidate_batch_with_replay(
    dataset: CandidateAlignDataset,
    query_indices: list[int],
    *,
    epoch: int = PROBE_EPOCH,
    expected_queries: int = FULL_TRAIN_QUERIES,
    max_negatives: int = PROBE_NEGATIVE_MAX,
) -> tuple[CandidateAlignmentBatch, dict[str, Any]]:
    """Prepare one cold batch and replay it with exactly the same RNG state.

    The returned batch is the first (cold) pass.  The second pass only measures
    a manually repeated view, so its hit rate is not a cross-epoch cache-rate
    estimate.  Restoring the post-cold state leaves the caller's RNG stream as
    though only the production preparation had run.
    """

    before = _capture_rng_state()
    cold_batch, cold = prepare_fixed_candidate_batch(
        dataset, query_indices, epoch=epoch, expected_queries=expected_queries,
        max_negatives=max_negatives,
    )
    after_cold = _capture_rng_state()
    _restore_rng_state(before)
    before_warm = _capture_rng_state()
    warm_batch, warm = prepare_fixed_candidate_batch(
        dataset, query_indices, epoch=epoch, expected_queries=expected_queries,
        max_negatives=max_negatives,
    )
    after_warm = _capture_rng_state()
    _restore_rng_state(after_cold)
    restored = _capture_rng_state()
    cold_digest = prepared_batch_sha256(cold_batch)
    warm_digest = prepared_batch_sha256(warm_batch)
    replay = _replay_report(
        cold, warm, cold_digest=cold_digest, warm_digest=warm_digest,
        rng_before_equal=_rng_states_equal(before, before_warm),
        rng_after_equal=_rng_states_equal(after_cold, after_warm),
        rng_restored=_rng_states_equal(after_cold, restored),
        scope="manual same-augmentation-view replay; not a cross-epoch hit-rate estimate",
    )
    _require(replay["same_batch_data_and_sampling"], "Candidate warm replay changed prepared batch data or sampling")
    _require(replay["rng_after_cold_equal"], "Candidate warm replay changed the post-cold RNG state")
    _require(replay["rng_restored_after_warm"], "Candidate warm replay failed to restore the post-cold RNG state")
    cold = dict(cold)
    cold["batch_sha256"] = cold_digest
    cold["warm_replay"] = replay
    return cold_batch, cold


def prepare_fixed_candidate_batch(
    dataset: CandidateAlignDataset,
    query_indices: list[int],
    *,
    epoch: int = PROBE_EPOCH,
    expected_queries: int = FULL_TRAIN_QUERIES,
    max_negatives: int = PROBE_NEGATIVE_MAX,
) -> tuple[CandidateAlignmentBatch, dict[str, Any]]:
    """Prepare one registered candidate batch through the production dataset/collator."""

    _require(isinstance(dataset, CandidateAlignDataset), "Probe preparation requires CandidateAlignDataset")
    _require(len(dataset) == expected_queries, "Probe dataset does not cover the complete train split")
    _require(len(query_indices) == PROBE_BATCH_SIZE, "Probe requires exactly one full logical batch")
    _require(len(set(query_indices)) == len(query_indices), "Probe query batch is duplicated")
    _require(all(0 <= int(index) < len(dataset) for index in query_indices),
             "Probe query batch contains an out-of-range dataset index")
    dataset.set_epoch(epoch)
    relation_cache = getattr(dataset.base, "graphormer_cache", None)
    cache_before = None if relation_cache is None else relation_cache.stats()
    started = time.perf_counter()
    examples = [dataset[int(index)] for index in query_indices]
    batch = candidate_align_collate_fn(examples)
    elapsed = time.perf_counter() - started
    summary = summarize_candidate_batch(batch, max_negatives=max_negatives)
    report = {
        "cpu_prepare_seconds": elapsed,
        "query_indices": [int(index) for index in query_indices],
        "query_indices_sha256": _sha256_bytes(np.asarray(query_indices, dtype="<i8").tobytes()),
        "batch": summary.as_dict(),
        "candidate_graph_cache_entries": len(getattr(dataset, "_graphs", {})),
        "base_graph_cache_entries": len(getattr(dataset.base, "_mol_cache", {})),
    }
    if relation_cache is not None:
        report["relation_cache"] = _relation_cache_report(relation_cache, cache_before)
    return batch, report


def prepare_validation_molecule_batches(
    index_path: str | Path,
    graph_cache_path: str | Path,
    data_path: str | Path,
    *,
    expected_counts: Mapping[str, int],
    exclusions: list[int],
    tokenizer_config: Mapping[str, Any],
    relation_settings: GraphormerRelationSettings,
    relation_cache: GraphormerRelationCache,
) -> tuple[Batch, Batch, dict[str, Any]]:
    """Prepare the fixed first 512 validation molecules and the registered 309-node tail."""

    index = load_validation_index(index_path, data_path, expected_counts, exclusions, tokenizer_config)
    graph_cache, graph_receipt = load_validation_graph_cache(index_path, index, graph_cache_path)
    _require(len(index["mol_smiles"]) >= EVAL_MOLECULE_BATCH,
             "Validation molecule index is smaller than the fixed 512-molecule batch")
    _require(len(index["mol_smiles"]) > TAIL_MOLECULE_INDEX,
             "Validation molecule index is missing the registered high-size tail")
    arrays = graph_cache._open()
    node_counts = np.diff(arrays["node_ptr"])
    max_index = int(np.argmax(node_counts))
    max_nodes = int(node_counts[max_index])
    _require(max_index == TAIL_MOLECULE_INDEX and max_nodes == TAIL_NODE_COUNT,
             "Validation graph cache does not match the registered 309-node tail at index 88261")
    tail_start = (TAIL_MOLECULE_INDEX // EVAL_MOLECULE_BATCH) * EVAL_MOLECULE_BATCH
    tail_stop = tail_start + EVAL_MOLECULE_BATCH
    _require(tail_stop <= len(index["mol_smiles"]),
             "Validation molecule index is missing the complete 512-molecule high-size batch")
    tail_counts = node_counts[tail_start:tail_stop]
    _require(int(tail_counts.max()) == TAIL_NODE_COUNT
             and int(tail_start + int(np.argmax(tail_counts))) == TAIL_MOLECULE_INDEX,
             "Registered high-size molecule is not inside the measured 512-molecule batch")

    cache_before = relation_cache.stats()
    started = time.perf_counter()
    eval_graphs = [prepare_graph(graph_cache[index], cache=relation_cache, settings=relation_settings)
                   for index in range(EVAL_MOLECULE_BATCH)]
    tail_graphs = [prepare_graph(graph_cache[index], cache=relation_cache, settings=relation_settings)
                   for index in range(tail_start, tail_stop)]
    elapsed = time.perf_counter() - started
    eval_batch = Batch.from_data_list(eval_graphs)
    tail_batch = Batch.from_data_list(tail_graphs)
    return eval_batch, tail_batch, {
        "cpu_prepare_seconds": elapsed,
        "molecules": len(index["mol_smiles"]),
        "eval_batch_size": EVAL_MOLECULE_BATCH,
        "eval_indices": [0, EVAL_MOLECULE_BATCH - 1],
        "tail_batch_size": EVAL_MOLECULE_BATCH,
        "tail_indices": [tail_start, tail_stop - 1],
        "tail_index": TAIL_MOLECULE_INDEX,
        "tail_nodes": TAIL_NODE_COUNT,
        "tail_batch_max_nodes": int(tail_counts.max()),
        "graph_cache": graph_receipt,
        "relation_cache": _relation_cache_report(relation_cache, cache_before),
    }


def prepare_validation_molecule_batches_with_replay(
    index_path: str | Path,
    graph_cache_path: str | Path,
    data_path: str | Path,
    *,
    expected_counts: Mapping[str, int],
    exclusions: list[int],
    tokenizer_config: Mapping[str, Any],
    relation_settings: GraphormerRelationSettings,
    relation_cache: GraphormerRelationCache,
) -> tuple[Batch, Batch, dict[str, Any]]:
    """Measure a deterministic validation preparation and one warm replay.

    Validation relations are canonical and deterministic; the replay still
    checks every serialized batch field and all three RNG streams.  The first
    pass remains the only batch saved by the caller.  The replay is an
    explicitly repeated same-view measurement, not a cross-epoch hit-rate
    estimate, and the caller's post-cold RNG state is restored before return.
    """

    before = _capture_rng_state()
    cold_eval, cold_tail, cold = prepare_validation_molecule_batches(
        index_path, graph_cache_path, data_path, expected_counts=expected_counts,
        exclusions=exclusions, tokenizer_config=tokenizer_config,
        relation_settings=relation_settings, relation_cache=relation_cache,
    )
    after_cold = _capture_rng_state()
    _restore_rng_state(before)
    before_warm = _capture_rng_state()
    warm_eval, warm_tail, warm = prepare_validation_molecule_batches(
        index_path, graph_cache_path, data_path, expected_counts=expected_counts,
        exclusions=exclusions, tokenizer_config=tokenizer_config,
        relation_settings=relation_settings, relation_cache=relation_cache,
    )
    after_warm = _capture_rng_state()
    _restore_rng_state(after_cold)
    restored = _capture_rng_state()
    cold_digest = prepared_batch_sha256((cold_eval, cold_tail))
    warm_digest = prepared_batch_sha256((warm_eval, warm_tail))
    replay = {
        "scope": "manual same-canonical-view replay; not a cross-epoch hit-rate estimate",
        "same_batch_data_and_sampling": cold_digest == warm_digest,
        "cold_batch_sha256": cold_digest,
        "warm_batch_sha256": warm_digest,
        "rng_before_equal": _rng_states_equal(before, before_warm),
        "rng_after_cold_equal": _rng_states_equal(after_cold, after_warm),
        "rng_restored_after_warm": _rng_states_equal(after_cold, restored),
        "cold_cpu_prepare_seconds": cold["cpu_prepare_seconds"],
        "warm_cpu_prepare_seconds": warm["cpu_prepare_seconds"],
        "cold_relation_cache": cold["relation_cache"],
        "warm_relation_cache": warm["relation_cache"],
    }
    _require(replay["same_batch_data_and_sampling"], "Validation warm replay changed prepared batch data")
    _require(replay["rng_before_equal"], "Validation warm replay started with a different RNG state")
    _require(replay["rng_after_cold_equal"], "Validation warm replay changed the post-cold RNG state")
    _require(replay["rng_restored_after_warm"], "Validation warm replay failed to restore the post-cold RNG state")
    cold = dict(cold)
    cold["batch_sha256"] = cold_digest
    cold["warm_replay"] = replay
    return cold_eval, cold_tail, cold


def _build_a12_model(parent: Mapping[str, Any]) -> SpecMolAlignModel:
    molecule_config = {key: value for key, value in parent["mol_encoder"].items() if key != "graph_policy"}
    molecule = GINEEncoder(**molecule_config)
    spectrum = build_spectrum_encoder(parent["spec_encoder"])
    align = parent["align"]
    return SpecMolAlignModel(
        spec_encoder=spectrum,
        mol_encoder=molecule,
        spec_dim=parent["spec_encoder"]["dim_target"],
        hidden_dim=align["final_dim"],
        final_dim=align["final_dim"],
        dropout_rate=align["dropout_rate"],
        tau=align["tau"],
        spectrum_conditioning=parent.get("spectrum_conditioning"),
        inbatch_sigmoid=parent.get("inbatch_sigmoid"),
    )


def _canonical_execution(value: Mapping[str, Any] | GraphormerExecutionSettings | None) -> dict[str, Any] | None:
    """Canonicalize optional chunk execution without changing the legacy path."""

    if value is None:
        return None
    if isinstance(value, GraphormerExecutionSettings):
        return value.as_dict()
    return normalize_graphormer_execution(value)


def _bound_execution(model: Any) -> dict[str, Any] | None:
    value = getattr(model, "graphormer_execution", None)
    if value is None:
        return None
    if isinstance(value, GraphormerExecutionSettings):
        return value.as_dict()
    return _canonical_execution(value)


def _execution_measurement_metadata(
    execution: dict[str, Any], *, include_validation: bool = True
) -> dict[str, Any]:
    """Describe the dense A12 control and chunked A33 on shared inputs.

    Validation is an explicit resource-measurement choice.  The historical
    path measures it, while tail-only resource cases can opt out without
    claiming that the validation batches were encoded.
    """

    metadata = {
        "schema_version": execution["schema_version"],
        "a12": {"mode": "dense_reference", "settings": None},
        "a33": {"mode": "chunked_graphormer", "settings": execution},
        "same_candidate_batch": True,
        "logical_batch_and_negative_budget_unchanged": True,
    }
    if include_validation:
        metadata["same_validation_batches"] = True
    else:
        metadata["validation_measurement"] = {
            "state": "skipped",
            "reason": "include_validation=False; validation batches were not encoded",
        }
    return metadata


def _state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def build_probe_models(
    parent_model_config: Mapping[str, Any],
    graphormer_config: Mapping[str, Any],
    *,
    construction_seed: int = MASS_SAMPLER_SEED,
    graphormer_execution: Mapping[str, Any] | GraphormerExecutionSettings | None = None,
) -> tuple[SpecMolAlignModel, GraphormerAlignmentModel, dict[str, Any]]:
    """Construct A12/A33 with identical fresh shared tensors."""

    parent = copy.deepcopy(dict(parent_model_config))
    parent["type"] = "gine"
    parent.setdefault("mol_encoder", {})["graph_policy"] = "rdkit_sanitized"
    graph_settings = normalize_graphormer_config(dict(graphormer_config), parent_mol_config=parent["mol_encoder"])
    execution = _canonical_execution(graphormer_execution)
    torch.random.default_generator.manual_seed(construction_seed)
    a12 = _build_a12_model(parent)
    reference_state = a12.state_dict()
    torch.random.default_generator.manual_seed(construction_seed)
    a33 = GraphormerAlignmentModel(
        parent_model_config=parent,
        graphormer_config=graph_settings,
        graphormer_execution=execution,
    )
    candidate_state = a33.state_dict()
    shared = {}
    for name, value in reference_state.items():
        if name.startswith("mol_encoder."):
            continue
        _require(name in candidate_state and torch.equal(value, candidate_state[name]),
                 f"A12/A33 shared initialization differs at {name}")
        shared[name] = value
    _require(shared, "A12/A33 shared initialization is empty")
    report = {
        "construction_seed": construction_seed,
        "shared_parameter_count": int(sum(value.numel() for value in shared.values())),
        "shared_state_tensor_sha256": _state_sha256(shared),
        "a12_parameter_count": int(sum(value.numel() for value in a12.parameters())),
        "a33_parameter_count": int(sum(value.numel() for value in a33.parameters())),
        "graphormer": graph_settings,
    }
    if execution is not None:
        report["graphormer_execution"] = execution
    return a12, a33, report


def _trainer_probe_state(trainer: CandidateTrainerAlign, *, epoch: int = PROBE_EPOCH) -> None:
    """Initialize the same accounting fields that ``train_epoch`` initializes."""

    _require(type(epoch) is int and epoch >= 1, "Probe candidate epoch must be a positive integer")
    import hashlib as _hashlib

    dataset = trainer.train_loader.dataset
    trainer._candidate_seen = torch.zeros(len(dataset), dtype=torch.long)
    trainer._candidate_counts = torch.zeros(len(dataset), dtype=torch.long)
    trainer._candidate_sample_hash = _hashlib.sha256()
    trainer._candidate_loss_sum = 0.0
    trainer._candidate_query_order = []
    trainer._candidate_batch_sizes = []
    trainer._adduct_order_hash = _hashlib.sha256()
    trainer._condition_order_hash = _hashlib.sha256()
    trainer._partition_order_hash = _hashlib.sha256()
    trainer._distillation_loss_sum = 0.0
    trainer._active_stage_name = "resource_probe"
    trainer._active_epoch = epoch


def _seed_probe(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def require_strict_cuda(device: str | torch.device) -> torch.device:
    """Reject CPU fallback and implicit CUDA device selection for measurement."""

    requested = torch.device(device)
    _require(requested.type == "cuda" and requested.index is not None,
             "Graphormer resource measurement requires explicit cuda:N")
    if os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") != "1":
        raise RuntimeError("Graphormer resource measurement requires SPECEMBEDDING_REQUIRE_CUDA=1")
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable for explicit {requested}")
    if requested.index >= torch.cuda.device_count():
        raise RuntimeError(f"Explicit {requested} is outside the visible CUDA device list")
    torch.cuda.set_device(requested)
    return requested


def _without_graphormer_relations(graph_batch: Batch) -> Batch:
    """Drop CPU-prepared Graphormer-only fields for the GINE control path."""

    for name in _GRAPHORMER_RELATION_FIELDS:
        if hasattr(graph_batch, name):
            del graph_batch[name]
    return graph_batch


def _move_candidate_batch(
    batch: CandidateAlignmentBatch,
    device: torch.device,
    *,
    keep_graphormer_relations: bool,
) -> CandidateAlignmentBatch:
    moved = copy.deepcopy(batch)
    mz, intensity, mask, molecules, labels = moved.anchor
    if not keep_graphormer_relations:
        molecules = _without_graphormer_relations(molecules)
    moved.anchor = (mz.to(device), intensity.to(device), mask.to(device), molecules.to(device), labels)
    if moved.negative_graphs is None:
        raise ValueError("Probe candidate batch has no negative graphs")
    if not keep_graphormer_relations:
        moved.negative_graphs = _without_graphormer_relations(moved.negative_graphs)
    moved.negative_graphs = moved.negative_graphs.to(device)
    return moved


def _new_trainer(model, dataset: CandidateAlignDataset, device: torch.device, save_dir: Path, loss_weight: float):
    loader = DataLoader(dataset, batch_size=PROBE_BATCH_SIZE, shuffle=False, drop_last=False,
                        num_workers=0, collate_fn=candidate_align_collate_fn)
    return CandidateTrainerAlign(
        model, loader, [], device, save_dir=str(save_dir), record_resources=False,
        candidate_loss_weight=loss_weight,
    )


def _reset_model_and_optimizer(model, initial_state, *, lr: float, weight_decay: float, seed: int,
                               device: torch.device, trainer: CandidateTrainerAlign,
                               candidate_epoch: int = PROBE_EPOCH):
    model.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    _seed_probe(seed, device)
    _trainer_probe_state(trainer, epoch=candidate_epoch)
    return optimizer


def _audit_model_parameters_finite(model) -> None:
    """Check updated parameters after the timed optimizer step.

    ``bool(torch.isfinite(parameter).all())`` synchronizes the CUDA stream for
    every parameter tensor.  It remains a required safety audit, but it is
    deliberately kept outside ``compute_seconds`` so the reported step time
    measures forward/backward/clip/optimizer work rather than hundreds of
    host-device synchronization points.
    """
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise RuntimeError(f"Probe optimizer step produced a non-finite model parameter: {name}")


def _run_cuda_train_step(
    model,
    trainer: CandidateTrainerAlign,
    batch: CandidateAlignmentBatch,
    initial_state,
    *,
    device: torch.device,
    lr: float,
    weight_decay: float,
    seed: int,
    clip_norm: float = 1.0,
    candidate_epoch: int = PROBE_EPOCH,
) -> dict[str, Any]:
    """Run exactly one formal candidate loss/clip/AdamW step on CUDA."""

    optimizer = _reset_model_and_optimizer(
        model, initial_state, lr=lr, weight_decay=weight_decay, seed=seed, device=device, trainer=trainer,
        candidate_epoch=candidate_epoch,
    )
    model.train()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    transfer_start = time.perf_counter()
    try:
        moved = _move_candidate_batch(
            batch, device, keep_graphormer_relations=isinstance(model, GraphormerAlignmentModel),
        )
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError as error:
        torch.cuda.synchronize(device)
        return {
            "state": "oom",
            "failure": str(error),
            "device": str(device),
            "logical_queries": PROBE_BATCH_SIZE,
            "negative_policy": "unchanged; no retry or batch reduction",
            "transfer_seconds": time.perf_counter() - transfer_start,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    except RuntimeError as error:
        torch.cuda.synchronize(device)
        return {
            "state": "failed",
            "failure": str(error),
            "device": str(device),
            "logical_queries": PROBE_BATCH_SIZE,
            "negative_policy": "unchanged; no retry or batch reduction",
            "transfer_seconds": time.perf_counter() - transfer_start,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    transfer_seconds = time.perf_counter() - transfer_start
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    try:
        optimizer.zero_grad(set_to_none=True)
        loss, query_count = trainer.training_batch_loss(moved)
        if query_count != PROBE_BATCH_SIZE or not torch.isfinite(loss):
            raise RuntimeError("Probe candidate step produced an invalid loss/query count")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=clip_norm, error_if_nonfinite=True,
        )
        optimizer.step()
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError as error:
        torch.cuda.synchronize(device)
        return {
            "state": "oom",
            "failure": str(error),
            "device": str(device),
            "logical_queries": PROBE_BATCH_SIZE,
            "negative_policy": "unchanged; no retry or batch reduction",
            "transfer_seconds": transfer_seconds,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    except RuntimeError as error:
        torch.cuda.synchronize(device)
        return {
            "state": "failed",
            "failure": str(error),
            "device": str(device),
            "logical_queries": PROBE_BATCH_SIZE,
            "negative_policy": "unchanged; no retry or batch reduction",
            "transfer_seconds": transfer_seconds,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    compute_seconds = time.perf_counter() - started
    audit_started = time.perf_counter()
    try:
        _audit_model_parameters_finite(model)
    except torch.cuda.OutOfMemoryError as error:
        torch.cuda.synchronize(device)
        return {
            "state": "oom",
            "failure": str(error),
            "device": str(device),
            "logical_queries": PROBE_BATCH_SIZE,
            "negative_policy": "unchanged; no retry or batch reduction",
            "transfer_seconds": transfer_seconds,
            "compute_seconds": compute_seconds,
            "audit_seconds": time.perf_counter() - audit_started,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    except RuntimeError as error:
        return {
            "state": "failed",
            "failure": str(error),
            "device": str(device),
            "logical_queries": PROBE_BATCH_SIZE,
            "negative_policy": "unchanged; no retry or batch reduction",
            "transfer_seconds": transfer_seconds,
            "compute_seconds": compute_seconds,
            "audit_seconds": time.perf_counter() - audit_started,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    audit_seconds = time.perf_counter() - audit_started
    return {
        "state": "complete",
        "device": str(device),
        "logical_queries": PROBE_BATCH_SIZE,
        "loss": float(loss.detach().cpu()),
        "clip_norm": float(gradient_norm.detach().cpu()),
        "transfer_seconds": transfer_seconds,
        "compute_seconds": compute_seconds,
        "audit_seconds": audit_seconds,
        "cuda_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "cuda_reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def _run_cuda_molecule_encoding(model, batch: Batch, tail: Batch, initial_state, *, device: torch.device,
                                seed: int, execution: dict[str, Any] | None = None) -> dict[str, Any]:
    model.load_state_dict(initial_state, strict=True)
    _seed_probe(seed, device)
    model.eval()
    result = {"state": "complete", "device": str(device), "molecules": int(batch.num_graphs),
              "tail_batch_size": int(tail.num_graphs),
              "tail_index": TAIL_MOLECULE_INDEX, "tail_nodes": TAIL_NODE_COUNT}
    if execution is not None:
        result["execution"] = execution
    for name, value in (("eval_batch", batch), ("tail", tail)):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        transfer_started = time.perf_counter()
        try:
            moved = copy.deepcopy(value)
            if not isinstance(model, GraphormerAlignmentModel):
                moved = _without_graphormer_relations(moved)
            moved = moved.to(device)
            torch.cuda.synchronize(device)
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.synchronize(device)
            result.update({"state": "oom", "failure": str(error), "failed_input": name,
                           "transfer_seconds": time.perf_counter() - transfer_started,
                           "negative_policy": "unchanged; no retry or batch reduction"})
            return result
        except RuntimeError as error:
            torch.cuda.synchronize(device)
            result.update({"state": "failed", "failure": str(error), "failed_input": name,
                           "transfer_seconds": time.perf_counter() - transfer_started,
                           "negative_policy": "unchanged; no retry or batch reduction"})
            return result
        transfer_seconds = time.perf_counter() - transfer_started
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                encoded = model.encode_mol(moved, normalize=True)
            torch.cuda.synchronize(device)
            if not bool(torch.isfinite(encoded).all()):
                raise RuntimeError(f"Non-finite {name} molecule encoding")
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.synchronize(device)
            result.update({"state": "oom", "failure": str(error), "failed_input": name,
                           "negative_policy": "unchanged; no retry or batch reduction"})
            return result
        except RuntimeError as error:
            torch.cuda.synchronize(device)
            result.update({"state": "failed", "failure": str(error), "failed_input": name,
                           "negative_policy": "unchanged; no retry or batch reduction"})
            return result
        result[name] = {
            "graphs": int(encoded.shape[0]),
            "embedding_dim": int(encoded.shape[1]),
            "transfer_seconds": transfer_seconds,
            "seconds": time.perf_counter() - started,
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    return result


def _aggregate_steps(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"state": "skipped", "steps": [], "failures": []}
    complete = [row for row in records if row.get("state") == "complete"]
    failures = [row for row in records if row.get("state") != "complete"]
    if not complete:
        return {"state": "failed", "steps": records, "failures": failures}
    numeric = (
        "compute_seconds", "audit_seconds", "transfer_seconds",
        "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes",
    )
    summary = {
        name: {"mean": float(np.mean([row[name] for row in complete])),
               "min": float(np.min([row[name] for row in complete])),
               "max": float(np.max([row[name] for row in complete]))}
        for name in numeric if all(name in row for row in complete)
    }
    return {"state": "complete" if not failures else "partial_failure", "steps": records,
            "complete_steps": len(complete), "failures": failures, "summary": summary}


def run_cuda_measurement(
    *,
    a12,
    a33,
    trainer_a12: CandidateTrainerAlign,
    trainer_a33: CandidateTrainerAlign,
    candidate_batch: CandidateAlignmentBatch,
    eval_batch: Batch,
    tail_batch: Batch,
    device: str | torch.device,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    warmup_steps: int = 1,
    measure_steps: int = 2,
    seed: int = MASS_SAMPLER_SEED,
    candidate_epoch: int = PROBE_EPOCH,
    execution: Mapping[str, Any] | GraphormerExecutionSettings | None = None,
    include_validation: bool = True,
) -> dict[str, Any]:
    """Interleave bounded cold/warmup/steady CUDA measurements for A12/A33.

    ``include_validation`` defaults to the historical behavior.  Setting it
    to ``False`` leaves every candidate training step unchanged and skips the
    independent validation molecule encodings explicitly; this is intended
    for tail-only resource cases.
    """

    device = require_strict_cuda(device)
    for name, value in (("warmup_steps", warmup_steps), ("measure_steps", measure_steps)):
        _require(type(value) is int and value >= 0, f"{name} must be a non-negative integer")
    _require(type(candidate_epoch) is int and candidate_epoch >= 1,
             "candidate_epoch must be a positive integer")
    _require(type(include_validation) is bool, "include_validation must be a boolean")
    _require(measure_steps > 0, "measure_steps must be positive")
    batch_summary = summarize_candidate_batch(candidate_batch)
    models = {"a12": a12, "a33": a33}
    trainers = {"a12": trainer_a12, "a33": trainer_a33}
    execution = _canonical_execution(execution)
    if execution is not None:
        _require(execution["enabled"], "CUDA measurement execution settings must enable chunking")
        _require(isinstance(a33, GraphormerAlignmentModel),
                 "Chunked CUDA measurement requires a Graphormer A33 model")
        if _bound_execution(a33) != execution:
            raise ValueError("Chunked execution settings differ from the constructed A33 model")
    elif isinstance(a33, GraphormerAlignmentModel) and _bound_execution(a33) is not None:
        raise ValueError("A33 has opt-in chunked execution; pass the bound execution settings explicitly")
    execution_metadata = (
        None
        if execution is None
        else _execution_measurement_metadata(execution, include_validation=include_validation)
    )
    initial = {name: {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
               for name, model in models.items()}
    records = {name: {"cold": [], "warmup_reset": [], "reset_step_steady": []} for name in models}
    sequence = [("cold", 1), ("warmup_reset", warmup_steps), ("reset_step_steady", measure_steps)]
    for phase, count in sequence:
        for iteration in range(count):
            for offset, name in enumerate(("a12", "a33")):
                row = _run_cuda_train_step(
                    models[name], trainers[name], candidate_batch, initial[name], device=device,
                    lr=lr, weight_decay=weight_decay, seed=seed + iteration,
                    candidate_epoch=candidate_epoch,
                )
                row["phase"] = phase
                row["iteration"] = iteration
                if execution_metadata is not None or candidate_epoch != PROBE_EPOCH:
                    row["candidate_epoch"] = candidate_epoch
                records[name][phase].append(row)
                if row["state"] != "complete":
                    aggregate = {
                        name: {phase: _aggregate_steps(rows) for phase, rows in phases.items()}
                        for name, phases in records.items()
                    }
                    result = {
                        "state": "failed",
                        "device": str(device),
                        "logical_batch": batch_summary.as_dict(),
                        "variants": aggregate,
                        "failure": {"variant": name, "phase": phase, "iteration": iteration,
                                    "step": row},
                        "independent_molecule_encoding": {
                            "state": "not_run",
                            "reason": "training step failed; measurement stops at first failure",
                        },
                        "optimizer_state_policy": (
                            "new AdamW optimizer for every reset step; reset_step_steady is not a continuous "
                            "optimizer-state measurement"
                        ),
                        "formal_result": False,
                        "test_evaluated": False,
                        "formal_checkpoint_reusable": False,
                    }
                    if execution_metadata is not None:
                        result["execution"] = execution_metadata
                    if not include_validation:
                        result["validation_measurement"] = {
                            "state": "skipped",
                            "reason": "include_validation=False; validation batches were not encoded",
                        }
                    if candidate_epoch != PROBE_EPOCH:
                        result["candidate_epoch"] = candidate_epoch
                    return result
    aggregate = {
        name: {phase: _aggregate_steps(rows) for phase, rows in phases.items()}
        for name, phases in records.items()
    }
    molecule_failure = None
    if include_validation:
        molecule = {}
        for name in ("a12", "a33"):
            if molecule_failure is not None:
                molecule[name] = {
                    "state": "not_run",
                    "reason": "earlier molecule encoding failed; measurement stops at first failure",
                }
                continue
            molecule[name] = _run_cuda_molecule_encoding(
                models[name], eval_batch, tail_batch, initial[name], device=device, seed=seed + 100,
                execution=execution if name == "a33" else None,
            )
            if molecule[name].get("state") != "complete":
                molecule_failure = {
                    "variant": name,
                    "phase": "independent_molecule_encoding",
                    "step": molecule[name],
                }
    else:
        molecule = {
            name: {
                "state": "skipped",
                "reason": "include_validation=False; validation batches were not encoded",
            }
            for name in models
        }
    training_ok = all(
        aggregate[name][phase]["state"] in {"complete", "skipped"}
        for name in aggregate for phase in ("cold", "warmup_reset", "reset_step_steady")
    )
    molecule_ok = (
        True if not include_validation
        else all(values.get("state") == "complete" for values in molecule.values())
    )
    result = {
        "state": "complete" if training_ok and molecule_ok else "partial_failure",
        "device": str(device),
        "logical_batch": batch_summary.as_dict(),
        "variants": aggregate,
        "independent_molecule_encoding": molecule,
        "optimizer_state_policy": (
            "new AdamW optimizer for every reset step; reset_step_steady is not a continuous "
            "optimizer-state measurement"
        ),
        "formal_result": False,
        "test_evaluated": False,
        "formal_checkpoint_reusable": False,
    }
    if execution_metadata is not None:
        result["execution"] = execution_metadata
    if not include_validation:
        result["validation_measurement"] = {
            "state": "skipped",
            "reason": "include_validation=False; validation batches were not encoded",
        }
    if candidate_epoch != PROBE_EPOCH:
        result["candidate_epoch"] = candidate_epoch
    if molecule_failure is not None:
        result["failure"] = molecule_failure
    return result


def write_json_new(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    _require(not path.exists(), f"Refusing to overwrite probe artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


__all__ = [
    "EVAL_MOLECULE_BATCH",
    "FULL_TRAIN_QUERIES",
    "MASS_BLOCK_SIZE",
    "MASS_SAMPLER_SEED",
    "PROBE_BATCH_SIZE",
    "PROBE_EPOCH",
    "PROBE_NEGATIVE_MAX",
    "PROBE_SCHEMA_VERSION",
    "TAIL_MOLECULE_INDEX",
    "TAIL_NODE_COUNT",
    "ProbeBatchSummary",
    "build_probe_models",
    "fixed_mass_sampler_first_batch",
    "prepare_fixed_candidate_batch",
    "prepare_fixed_candidate_batch_with_replay",
    "prepare_validation_molecule_batches",
    "prepare_validation_molecule_batches_with_replay",
    "prepared_batch_sha256",
    "require_external_runtime_root",
    "require_strict_cuda",
    "run_cuda_measurement",
    "sha256_file",
    "summarize_candidate_batch",
    "validate_complete_candidate_index",
    "write_json_new",
]
