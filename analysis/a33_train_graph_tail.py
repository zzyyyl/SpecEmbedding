"""Audit the complete D33 train graph tail and its real negative sampling exposure.

This is a read-only CPU diagnostic.  It reuses the independently verified train
candidate metadata and graph-cache receipts, then inspects only the serialized
``node_ptr`` and candidate arrays.  It does not rebuild graphs, run RDKit, or
perform model inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from SpecEmbedding.utils import training_candidates
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

DEFAULT_GRAPH_CACHE = Path(
    "/data1/zyl/SpecEmbedding/graph_cache/"
    "massspecgym_v15_train_candidates_20260912_topk256"
)
DEFAULT_METADATA = Path(
    "/data1/zyl/SpecEmbedding/audits/train_candidate_feasibility_20260909/"
    "candidate_training_metadata_topk256.pkl"
)
DEFAULT_OUTPUT = Path(
    "/data1/zyl/SpecEmbedding/audits/optimization_a33_graphormer_20260916/train_graph_tail"
)

EXPECTED_METADATA_SHA256 = "da003b6b022310a1875ba770046436c5efb497415f1a79fb106a5ed93f429163"
EXPECTED_DATASET_MANIFEST_SHA256 = "967bed53ade38b1a8581138c43f382eb9f907996d927a95057d7f9d68f7c5678"
EXPECTED_MOLECULES = 5_711_753
EXPECTED_TRAIN_QUERIES = 194_119
EXPECTED_TARGET_ROWS = 25_046
EXPECTED_CANDIDATE_ENTRIES = 6_350_650
EXPECTED_CANDIDATE_WIDTH = 256
TAIL_THRESHOLDS = (128, 256, 309)
EXPECTED_TAIL_COUNTS = {128: 14, 256: 5, 309: 4}
EXPECTED_MAX_NODES = 391
SAMPLING_SEED = 42
SAMPLING_EPOCHS = 100
SAMPLING_NEGATIVE_COUNT = 16
STATIC_ATTENTION_BATCH = 2_048
STATIC_ATTENTION_HEADS = 8
STATIC_ATTENTION_VALUE_BYTES = 4


def sha256_file(path: Path) -> str:
    """Return a file digest without loading the file into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSON receipt: {path}")
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON receipt must be an object: {path}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _fingerprint(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def summarize_node_ptr(node_ptr: np.ndarray, thresholds: Iterable[int] = TAIL_THRESHOLDS) -> dict[str, Any]:
    """Summarize graph node counts and return strict ``> threshold`` tails.

    ``node_ptr`` is expected to be the complete graph-cache pointer array.  A
    graph's node count is ``node_ptr[i + 1] - node_ptr[i]`` and its index is
    therefore the corresponding candidate index.
    """

    values = np.asarray(node_ptr)
    _require(values.ndim == 1 and values.size >= 2, "node_ptr must be a one-dimensional pointer array")
    _require(values.dtype.kind in "iu", f"node_ptr must have an integer dtype, got {values.dtype}")
    _require(int(values[0]) == 0, "node_ptr must start at zero")
    node_counts = np.diff(values)
    _require(bool(np.all(node_counts > 0)), "node_ptr must be strictly increasing")
    result: dict[str, Any] = {
        "dtype": str(values.dtype),
        "pointer_shape": [int(values.size)],
        "graph_count": int(node_counts.size),
        "first_pointer": int(values[0]),
        "last_pointer": int(values[-1]),
        "node_count": {
            "min": int(node_counts.min()),
            "mean": float(node_counts.mean()),
            "p95": float(np.percentile(node_counts, 95)),
            "p99": float(np.percentile(node_counts, 99)),
            "max": int(node_counts.max()),
            "max_index_0based": int(np.argmax(node_counts)),
            "max_index_1based": int(np.argmax(node_counts) + 1),
        },
        "thresholds": {},
    }
    for threshold in thresholds:
        threshold = int(threshold)
        indices = np.flatnonzero(node_counts > threshold)
        result["thresholds"][str(threshold)] = {
            "operator": ">",
            "threshold": threshold,
            "count": int(indices.size),
            "indices_0based": [int(index) for index in indices],
            "node_counts": [int(node_counts[index]) for index in indices],
        }
    return result


def _validate_fixed_node_tail(summary: dict[str, Any]) -> None:
    _require(summary["graph_count"] == EXPECTED_MOLECULES, "node_ptr graph count differs from D33 inventory")
    counts = summary["node_count"]
    _require(counts["max"] == EXPECTED_MAX_NODES, "node_ptr maximum differs from the bound D33 inventory")
    for threshold, expected in EXPECTED_TAIL_COUNTS.items():
        actual = summary["thresholds"][str(threshold)]["count"]
        _require(actual == expected, f"node_ptr >{threshold} count differs: {actual} != {expected}")


def static_attention_bias_estimate(
    max_nodes: int,
    *,
    batch_size: int = STATIC_ATTENTION_BATCH,
    heads: int = STATIC_ATTENTION_HEADS,
    value_bytes: int = STATIC_ATTENTION_VALUE_BYTES,
) -> dict[str, Any]:
    """Estimate Graphormer attention-bias buffer sizes from tensor shapes only.

    The estimate models one ``bias_flat`` allocation and the second contiguous
    allocation created after permutation.  It excludes attention activations,
    parameters, gradients, graph relations, and all other runtime memory.
    """

    _require(max_nodes >= 1 and batch_size >= 1 and heads >= 1 and value_bytes >= 1, "invalid static estimate dimensions")
    tokens = max_nodes + 1
    one = int(batch_size) * tokens * tokens * int(heads) * int(value_bytes)
    two = 2 * one
    gib = 1024**3
    return {
        "is_static_shape_estimate": True,
        "not_measured_peak": True,
        "batch_size": int(batch_size),
        "max_nodes": int(max_nodes),
        "tokens_including_graph_token": int(tokens),
        "heads": int(heads),
        "dtype": "float32",
        "value_bytes": int(value_bytes),
        "bias_shape": [int(batch_size), int(tokens), int(tokens), int(heads)],
        "one_bias_allocation_bytes": one,
        "one_bias_allocation_gib": float(one / gib),
        "bias_flat_plus_permuted_contiguous_bytes": two,
        "bias_flat_plus_permuted_contiguous_gib": float(two / gib),
        "allocation_model": "bias_flat plus permute.contiguous; excludes attention activations",
        "caveat": "max_nodes comes from the original graph cache; augmentation may reduce N and this is not a measured training peak",
    }


def _validate_metadata_shape(
    metadata: dict[str, Any],
    *,
    expected_molecules: int | None = None,
    expected_target_rows: int | None = None,
    expected_queries: int | None = None,
    expected_width: int | None = None,
) -> dict[str, Any]:
    _require(metadata.get("split") == "train", "candidate metadata split must be train")
    _require(metadata.get("candidate_type") == "mass", "candidate metadata type must be mass")
    _require(metadata.get("forcing") is False, "candidate metadata must have forcing=false")
    mol_smiles = metadata.get("mol_smiles")
    mol_keys = metadata.get("mol_identity_2d")
    target_keys = metadata.get("target_identity_2d")
    candidate_indices = np.asarray(metadata.get("candidate_indices"))
    source_positions = np.asarray(metadata.get("source_positions"))
    positive_mask = np.asarray(metadata.get("positive_mask"))
    query_target_rows = np.asarray(metadata.get("query_target_rows"))
    raw_query_indices = np.asarray(metadata.get("raw_query_indices"))
    molecule_count = len(mol_smiles) if isinstance(mol_smiles, list) else -1
    target_row_count = len(target_keys) if isinstance(target_keys, list) else -1
    _require(isinstance(mol_smiles, list) and (expected_molecules is None or molecule_count == expected_molecules), "candidate molecule count mismatch")
    _require(isinstance(mol_keys, list) and len(mol_keys) == molecule_count, "candidate identity count mismatch")
    _require(isinstance(target_keys, list) and (expected_target_rows is None or target_row_count == expected_target_rows), "target-row count mismatch")
    if expected_width is None:
        _require(candidate_indices.ndim == 2 and 0 < candidate_indices.shape[1] <= EXPECTED_CANDIDATE_WIDTH, "candidate matrix width mismatch")
    else:
        _require(candidate_indices.shape == (target_row_count, expected_width), "candidate matrix shape mismatch")
    _require(source_positions.shape == candidate_indices.shape, "source-position matrix shape mismatch")
    _require(positive_mask.shape == candidate_indices.shape and positive_mask.dtype == np.bool_, "positive-mask shape/dtype mismatch")
    query_count = len(query_target_rows)
    if expected_queries is not None:
        _require(query_target_rows.shape == (expected_queries,), "query-target mapping count mismatch")
        _require(raw_query_indices.shape == (expected_queries,), "raw-query mapping count mismatch")
    else:
        _require(query_target_rows.ndim == raw_query_indices.ndim == 1, "query mapping arrays must be one-dimensional")
    _require(raw_query_indices.dtype.kind in "iu" and len(np.unique(raw_query_indices)) == query_count, "raw-query IDs are not unique integers")
    _require(query_target_rows.dtype.kind in "iu", "query-target rows must be integer")
    _require(bool(np.all((query_target_rows >= 0) & (query_target_rows < target_row_count))), "query-target row is out of range")
    return {
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "query_target_rows": query_target_rows,
        "raw_query_indices": raw_query_indices,
        "mol_keys": mol_keys,
        "target_keys": target_keys,
        "mol_smiles": mol_smiles,
    }


def _sampling_exposure(
    index: TrainingCandidateIndex,
    *,
    molecule_index: int,
    row_to_queries: dict[int, list[int]],
    candidate_identity: str,
    target_keys: list[str],
    epochs: int = SAMPLING_EPOCHS,
    seed: int = SAMPLING_SEED,
    negative_count: int = SAMPLING_NEGATIVE_COUNT,
) -> dict[str, Any]:
    """Run the production sampler for each affected query and retain first hits."""

    first_graph_hit: dict[str, int | None] = {}
    first_identity_hit: dict[str, int | None] = {}
    valid_calls = 0
    for row, raw_queries in row_to_queries.items():
        groups = index._negative_groups(row)
        matching = [entries for key, entries in groups if key == candidate_identity]
        high_is_negative = bool(matching)
        for raw_query in raw_queries:
            graph_epoch: int | None = None
            identity_epoch: int | None = None
            for epoch in range(1, epochs + 1):
                sampled = index.sample(raw_query, negative_count=negative_count, seed=seed, epoch=epoch)
                _require(
                    all(key != target_keys[row] for key in sampled.identity_2d),
                    "production sampler returned a target 2D identity",
                )
                valid_calls += 1
                if high_is_negative and identity_epoch is None and candidate_identity in sampled.identity_2d:
                    identity_epoch = epoch
                if graph_epoch is None and molecule_index in sampled.molecule_indices.tolist():
                    graph_epoch = epoch
            key = str(int(raw_query))
            first_graph_hit[key] = graph_epoch
            first_identity_hit[key] = identity_epoch
    graph_hits = [raw for raw, epoch in first_graph_hit.items() if epoch is not None]
    identity_hits = [raw for raw, epoch in first_identity_hit.items() if epoch is not None]
    return {
        "seed": int(seed),
        "epochs_checked": [1, int(epochs)],
        "negative_count": int(negative_count),
        "sampler": "TrainingCandidateIndex.sample",
        "valid_sampler_calls": int(valid_calls),
        "first_graph_sampled_epoch_by_raw_query": first_graph_hit,
        "first_identity_sampled_epoch_by_raw_query": first_identity_hit,
        "graph_sampled_raw_queries": [int(raw) for raw in sorted(graph_hits, key=int)],
        "identity_sampled_raw_queries": [int(raw) for raw in sorted(identity_hits, key=int)],
    }


def analyze_tail(
    metadata: dict[str, Any],
    node_ptr: np.ndarray,
    *,
    sampler: TrainingCandidateIndex | None = None,
    epochs: int = SAMPLING_EPOCHS,
    seed: int = SAMPLING_SEED,
    negative_count: int = SAMPLING_NEGATIVE_COUNT,
) -> dict[str, Any]:
    """Map every graph-tail molecule to verified candidate rows and queries."""

    fields = _validate_metadata_shape(metadata)
    node_counts = np.diff(np.asarray(node_ptr))
    _require(len(node_counts) == len(fields["mol_smiles"]), "node_ptr and metadata molecule inventories differ")
    if sampler is None:
        sampler = TrainingCandidateIndex(metadata, {}, pool_cache_size=10_000)
    qrows = fields["query_target_rows"]
    raw_queries = fields["raw_query_indices"]
    tail_indices = np.flatnonzero(node_counts > TAIL_THRESHOLDS[0])
    records: list[dict[str, Any]] = []
    union_rows: set[int] = set()
    union_queries: set[int] = set()
    for candidate_index in tail_indices:
        candidate_index = int(candidate_index)
        occurrences = np.argwhere(fields["candidate_indices"] == candidate_index)
        _require(len(occurrences) > 0, f"tail molecule {candidate_index} is absent from candidate matrix")
        row_ids = sorted({int(row) for row, _ in occurrences})
        row_to_queries = {
            row: [int(raw_queries[position]) for position in np.flatnonzero(qrows == row)]
            for row in row_ids
        }
        union_rows.update(row_ids)
        union_queries.update(query for queries in row_to_queries.values() for query in queries)
        candidate_identity = fields["mol_keys"][candidate_index]
        positive_occurrences = int(
            fields["positive_mask"][occurrences[:, 0], occurrences[:, 1]].sum()
        )
        row_details: list[dict[str, Any]] = []
        for row in row_ids:
            groups = sampler._negative_groups(row)
            matching = [entries for key, entries in groups if key == candidate_identity]
            candidate_occurrences = occurrences[occurrences[:, 0] == row]
            row_details.append(
                {
                    "target_row": row,
                    "raw_query_indices": row_to_queries[row],
                    "raw_query_count": len(row_to_queries[row]),
                    "candidate_pool_entries": int(np.count_nonzero(fields["candidate_indices"][row] >= 0)),
                    "target_identity_2d": fields["target_keys"][row],
                    "positive_occurrences": int(
                        fields["positive_mask"][candidate_occurrences[:, 0], candidate_occurrences[:, 1]].sum()
                    ),
                    "negative_occurrences": int(len(candidate_occurrences))
                    - int(fields["positive_mask"][candidate_occurrences[:, 0], candidate_occurrences[:, 1]].sum()),
                    "negative_group_count": len(groups),
                    "candidate_identity_negative_group_entries": sum(len(entries) for entries in matching),
                    "candidate_identity_is_eligible_negative": bool(matching),
                    "identity_filter_status": (
                        "eligible_negative_2d_identity" if matching else "excluded_by_target_2d_identity"
                    ),
                }
            )
        sampling = _sampling_exposure(
            sampler,
            molecule_index=candidate_index,
            row_to_queries=row_to_queries,
            candidate_identity=candidate_identity,
            target_keys=fields["target_keys"],
            epochs=epochs,
            seed=seed,
            negative_count=negative_count,
        )
        records.append(
            {
                "candidate_index": candidate_index,
                "node_count": int(node_counts[candidate_index]),
                "identity_2d": candidate_identity,
                "candidate_matrix_occurrences": int(len(occurrences)),
                "target_rows": row_ids,
                "raw_query_indices": sorted(union_query for queries in row_to_queries.values() for union_query in queries),
                "raw_query_count": sum(len(queries) for queries in row_to_queries.values()),
                "positive_occurrences": positive_occurrences,
                "negative_occurrences": int(len(occurrences)) - positive_occurrences,
                "row_details": row_details,
                "sampling_exposure": sampling,
            }
        )
    return {
        "tail_threshold": TAIL_THRESHOLDS[0],
        "candidate_count": len(records),
        "union_target_rows": len(union_rows),
        "union_raw_queries": len(union_queries),
        "records": records,
    }


def _bind_inputs(graph_cache: Path, metadata_path: Path) -> tuple[dict[str, Any], dict[str, Any], np.memmap]:
    graph_cache = graph_cache.expanduser().resolve()
    metadata_path = metadata_path.expanduser().resolve()
    manifest_path = graph_cache / "manifest.json"
    audit_path = graph_cache / "audit.json"
    preparation_path = graph_cache / "preparation.json"
    inputs_path = graph_cache / "inputs.json"
    receipt_path = metadata_path.parent / "receipt.json"
    verification_path = metadata_path.parent / "verification.json"
    metadata_fingerprint = _fingerprint(metadata_path)
    receipt_fingerprint = _fingerprint(receipt_path)
    verification_fingerprint = _fingerprint(verification_path)
    manifest_fingerprint = _fingerprint(manifest_path)
    audit_fingerprint = _fingerprint(audit_path)
    preparation_fingerprint = _fingerprint(preparation_path)
    inputs_fingerprint = _fingerprint(inputs_path)
    default_node_path = graph_cache / "node_ptr.bin"
    node_fingerprint = _fingerprint(default_node_path)
    manifest = _load_json(manifest_path)
    audit = _load_json(audit_path)
    preparation = _load_json(preparation_path)
    inputs = _load_json(inputs_path)
    manifest_digest = manifest_fingerprint["sha256"]
    audit_digest = audit_fingerprint["sha256"]
    _require(audit.get("state") == "complete_full_graph_tensor_audit", "graph-cache audit is not complete")
    _require(preparation.get("state") == "complete_train_graph_cache_preparation", "graph-cache preparation is not complete")
    _require(preparation.get("graph_cache", {}).get("manifest_sha256") == manifest_digest, "preparation/manifest digest mismatch")
    _require(preparation.get("graph_cache", {}).get("audit_sha256") == audit_digest, "preparation/audit digest mismatch")
    _require(audit.get("manifest_sha256") == manifest_digest, "audit/manifest digest mismatch")
    provenance = manifest.get("provenance")
    _require(isinstance(provenance, dict), "graph-cache provenance is missing")
    _require(audit.get("provenance") == provenance, "audit provenance differs from manifest")
    _require(preparation.get("graph_cache", {}).get("provenance") == provenance, "preparation provenance differs from manifest")
    _require(inputs.get("provenance") == provenance, "inputs provenance differs from manifest")
    _require(provenance.get("index_sha256") == EXPECTED_METADATA_SHA256, "graph-cache candidate index digest mismatch")
    _require(provenance.get("dataset_manifest_sha256") == EXPECTED_DATASET_MANIFEST_SHA256, "graph-cache dataset digest mismatch")
    _require(provenance.get("molecules") == EXPECTED_MOLECULES, "graph-cache molecule count mismatch")
    _require(audit.get("audited_molecules") == EXPECTED_MOLECULES, "graph-cache audit molecule count mismatch")
    node_entry = manifest.get("files", {}).get("node_ptr")
    _require(isinstance(node_entry, dict), "manifest node_ptr entry is missing")
    node_path = graph_cache / str(node_entry.get("filename"))
    _require(node_path.resolve().parent == graph_cache, "node_ptr path escapes graph-cache directory")
    _require(node_path == default_node_path, "node_ptr filename differs from the bound D33 cache")
    _require(node_entry.get("dtype") == "<i8", "node_ptr dtype differs from the bound cache")
    _require(node_entry.get("shape") == [EXPECTED_MOLECULES + 1], "node_ptr shape differs from the bound cache")
    _require(node_path.stat().st_size == node_entry.get("bytes"), "node_ptr byte count differs from manifest")
    node_digest = node_fingerprint["sha256"]
    _require(node_digest == node_entry.get("sha256"), "node_ptr digest differs from manifest")

    candidate_digest = metadata_fingerprint["sha256"]
    candidate_receipt = _load_json(receipt_path)
    candidate_verification = _load_json(verification_path)
    receipt_digest = receipt_fingerprint["sha256"]
    _require(candidate_digest == EXPECTED_METADATA_SHA256, "candidate metadata digest mismatch")
    _require(candidate_receipt.get("state") == "complete", "candidate metadata receipt is not complete")
    _require(candidate_verification.get("state") == "verified", "candidate metadata verification is not complete")
    _require(candidate_receipt.get("metadata_file") == metadata_path.name, "candidate receipt metadata filename mismatch")
    _require(candidate_receipt.get("metadata_bytes") == metadata_path.stat().st_size, "candidate receipt metadata size mismatch")
    _require(candidate_receipt.get("dataset_manifest_sha256") == EXPECTED_DATASET_MANIFEST_SHA256, "candidate receipt dataset digest mismatch")
    _require(candidate_receipt.get("metadata_sha256") == candidate_digest, "candidate receipt metadata digest mismatch")
    _require(candidate_verification.get("metadata_sha256") == candidate_digest, "candidate verification metadata digest mismatch")
    _require(candidate_verification.get("receipt_sha256") == receipt_digest, "candidate receipt digest mismatch")
    _require(candidate_verification.get("raw_queries_compared") == EXPECTED_TRAIN_QUERIES, "candidate verification query count mismatch")
    _require(candidate_verification.get("target_rows_compared") == EXPECTED_TARGET_ROWS, "candidate verification target-row count mismatch")
    _require(candidate_verification.get("candidate_entries_compared") == EXPECTED_CANDIDATE_ENTRIES, "candidate verification entry count mismatch")
    _require(candidate_verification.get("positive_mask_matches_identity_and_exact_source_target") is True, "candidate positive-mask verification is incomplete")
    _require(candidate_verification.get("candidate_source_order_and_graph_exclusions_match") is True, "candidate source-order verification is incomplete")
    _require(candidate_verification.get("heldout_labels_in_training_metadata") is False, "candidate verification contains heldout labels")
    binding = preparation.get("candidate_binding", {})
    _require(binding.get("metadata_sha256") == candidate_digest, "preparation candidate binding mismatch")
    _require(binding.get("candidate_type") == "mass" and binding.get("split") == "train", "preparation candidate binding protocol mismatch")
    _require(binding.get("forcing") is False, "preparation candidate binding forcing mismatch")
    observed = binding.get("observed", {})
    _require(observed.get("queries") == EXPECTED_TRAIN_QUERIES, "candidate binding query count mismatch")
    _require(observed.get("target_rows") == EXPECTED_TARGET_ROWS, "candidate binding target-row count mismatch")
    _require(observed.get("candidate_strings") == EXPECTED_MOLECULES, "candidate binding molecule count mismatch")
    _require(observed.get("candidate_entries") == EXPECTED_CANDIDATE_ENTRIES, "candidate binding entry count mismatch")
    with metadata_path.open("rb") as handle:
        metadata = pickle.load(handle)
    _require(isinstance(metadata, dict), "candidate metadata must be a dictionary")
    _validate_metadata_shape(
        metadata,
        expected_molecules=EXPECTED_MOLECULES,
        expected_target_rows=EXPECTED_TARGET_ROWS,
        expected_queries=EXPECTED_TRAIN_QUERIES,
        expected_width=EXPECTED_CANDIDATE_WIDTH,
    )
    node_ptr = np.memmap(node_path, mode="r", dtype="<i8", shape=(EXPECTED_MOLECULES + 1,))
    graph_binding = {
        "directory": str(graph_cache),
        "manifest": manifest_fingerprint,
        "audit": audit_fingerprint,
        "preparation": preparation_fingerprint,
        "inputs": inputs_fingerprint,
        "node_ptr": {**node_fingerprint, "declared": node_entry},
        "manifest_state": manifest.get("state"),
        "audit_state": audit.get("state"),
        "preparation_state": preparation.get("state"),
        "provenance": provenance,
    }
    metadata_binding = {
        "metadata": metadata_fingerprint,
        "receipt": {**receipt_fingerprint, "state": candidate_receipt.get("state")},
        "verification": {**verification_fingerprint, "state": candidate_verification.get("state")},
        "candidate_binding": binding,
        "verification_summary": {
            key: candidate_verification.get(key)
            for key in (
                "raw_queries_compared",
                "target_rows_compared",
                "candidate_entries_compared",
                "positive_mask_matches_identity_and_exact_source_target",
                "candidate_source_order_and_graph_exclusions_match",
                "heldout_labels_in_training_metadata",
            )
        },
    }
    critical_fingerprints = {
        "graph_manifest": manifest_fingerprint,
        "graph_audit": audit_fingerprint,
        "graph_preparation": preparation_fingerprint,
        "graph_inputs": inputs_fingerprint,
        "graph_node_ptr": node_fingerprint,
        "candidate_metadata": metadata_fingerprint,
        "candidate_receipt": receipt_fingerprint,
        "candidate_verification": verification_fingerprint,
    }
    return {
        "graph_cache": graph_binding,
        "metadata": metadata_binding,
        "critical_fingerprints_before": critical_fingerprints,
    }, metadata, node_ptr


def _recheck_critical_inputs(bindings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    before = bindings.get("critical_fingerprints_before")
    _require(isinstance(before, dict) and before, "critical input fingerprints are missing")
    after = {
        name: _fingerprint(Path(fingerprint["path"]))
        for name, fingerprint in before.items()
    }
    _require(after == before, "a bound graph or metadata input changed during the diagnostic")
    return after


def _write_exclusive(output: Path, receipt: dict[str, Any], source_sha256: str) -> None:
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing diagnostic output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    receipt_bytes = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    for name, content in (
        ("receipt.json", receipt_bytes),
        ("executed_source_sha256.txt", f"{source_sha256}\n"),
    ):
        final_path = output / name
        temporary_path = output / f".{name}.tmp-{os.getpid()}"
        with temporary_path.open("x", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if final_path.exists():
            raise FileExistsError(f"Refusing to replace diagnostic file owned by another writer: {final_path}")
        os.replace(temporary_path, final_path)


def run_diagnostic(
    *,
    graph_cache: Path = DEFAULT_GRAPH_CACHE,
    metadata_path: Path = DEFAULT_METADATA,
    output: Path | None = None,
    write_output: bool = False,
    epochs: int = SAMPLING_EPOCHS,
    seed: int = SAMPLING_SEED,
    negative_count: int = SAMPLING_NEGATIVE_COUNT,
) -> dict[str, Any]:
    """Run the bounded diagnostic and optionally write its exclusive receipt."""

    _require(seed == SAMPLING_SEED, "D33 tail diagnostic requires seed=42")
    _require(epochs == SAMPLING_EPOCHS, "D33 tail diagnostic requires epochs=1..100")
    _require(negative_count == SAMPLING_NEGATIVE_COUNT, "D33 tail diagnostic requires negative_count=16")
    source_path = Path(__file__).resolve()
    sampler_path = Path(training_candidates.__file__).resolve()
    source_before = _fingerprint(source_path)
    sampler_before = _fingerprint(sampler_path)
    bindings, metadata, node_ptr = _bind_inputs(graph_cache, metadata_path)
    node_summary = summarize_node_ptr(node_ptr)
    _validate_fixed_node_tail(node_summary)
    sampler = TrainingCandidateIndex(metadata, {"sha256": EXPECTED_METADATA_SHA256}, pool_cache_size=10_000)
    tail = analyze_tail(
        metadata,
        node_ptr,
        sampler=sampler,
        epochs=epochs,
        seed=seed,
        negative_count=negative_count,
    )
    bindings["critical_fingerprints_after"] = _recheck_critical_inputs(bindings)
    source_after = _fingerprint(source_path)
    sampler_after = _fingerprint(sampler_path)
    _require(source_after == source_before, "executed diagnostic source changed during the run")
    _require(sampler_after == sampler_before, "TrainingCandidateIndex source changed during the run")
    receipt = {
        "schema_version": 1,
        "state": "complete_train_graph_tail_diagnostic",
        "diagnostic": "D33 complete train graph node tail and actual TrainingCandidateIndex negative exposure",
        "cpu_only": True,
        "model_forward_performed": False,
        "rdkit_performed": False,
        "gpu_used": False,
        "source": {
            "executed_script": {
                **source_before,
                "sha256_before": source_before["sha256"],
                "sha256_after": source_after["sha256"],
            },
            "sampler_module": {
                **sampler_before,
                "sha256_before": sampler_before["sha256"],
                "sha256_after": sampler_after["sha256"],
            },
        },
        "input_bindings": bindings,
        "node_ptr_summary": node_summary,
        "tail_analysis": tail,
        "sampling_protocol": {
            "seed": SAMPLING_SEED,
            "epochs": [1, SAMPLING_EPOCHS],
            "negative_count": SAMPLING_NEGATIVE_COUNT,
            "source": "verified candidate metadata; no source-order or malicious batch construction",
        },
        "static_attention_bias_estimate": static_attention_bias_estimate(node_summary["node_count"]["max"]),
        "limitations": [
            "The complete metadata and graph-cache preparation/verification receipts are inherited; this script is not a fresh full source audit.",
            "The node count is from the original graph cache. Actual augmentation may delete nodes, so this is not an augmented-batch peak-memory measurement.",
            "First-hit sampling is a seed=42 diagnostic over actual metadata-linked raw queries, not a training result or a guarantee for every future random stream.",
        ],
    }
    if write_output:
        if output is None:
            output = DEFAULT_OUTPUT
        _write_exclusive(output, receipt, source_before["sha256"])
    return receipt


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-cache", type=Path, default=DEFAULT_GRAPH_CACHE)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    receipt = run_diagnostic(
        graph_cache=args.graph_cache,
        metadata_path=args.metadata,
        output=args.output,
        write_output=True,
    )
    print(json.dumps({"state": receipt["state"], "output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
