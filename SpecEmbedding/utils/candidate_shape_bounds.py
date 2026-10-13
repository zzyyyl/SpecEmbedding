"""Bound natural candidate graph sizes without changing training sampling.

This module intentionally has only standard-library imports at module load.
The guarded CLI imports RDKit/PyTorch only after checking the active process
limits and installing its in-process deadline.
"""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

DEFAULT_NEGATIVE_COUNT = 16
DEFAULT_BATCH_SIZE = 128
EXPECTED_QUERIES = 194_119
EXPECTED_TARGET_ROWS = 25_046
EXPECTED_CANDIDATE_WIDTH = 256
MAX_WALL_SECONDS = 900
GIB = 1024**3
EXPECTED_MAIN_AS_BYTES = 16 * GIB
EXPECTED_MAIN_DATA_BYTES = 8 * GIB
EXPECTED_TASK_RSS_BYTES = 8 * GIB
MIN_HOST_AVAILABLE_BYTES = 128 * GIB
EXPECTED_PREPARE_MANIFEST_PATH = (
    "/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/"
    "prepared_inputs_02/prepare_manifest.json"
)
EXPECTED_PREPARE_MANIFEST_SHA256 = "64825fb8adf66b0ceba9abb13d6f91f684ccfc3e729fe30f0032d622ffcd8f8a"
EXPECTED_A12_SELECTION_PATH = (
    "/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/"
    "alignment42_topk256/alignment_selection.json"
)
EXPECTED_A12_SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"
EXPECTED_A12_RUNTIME_PATH = (
    "/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/runtime_params.yaml"
)
EXPECTED_A12_RUNTIME_SHA256 = "4eb0dbc35245f01703c1ea4255ea0d1eb5ebbb6a43d0caf3dd76afa30cbec81d"
EXPECTED_A12_DATA_PATH = (
    "/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/data/MassSpecGym"
)
EXPECTED_CANDIDATE_INPUT_PATH = (
    "/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/candidate_training_input.json"
)
EXPECTED_CANDIDATE_INPUT_SHA256 = "a549ee78948faeeddc9c1f12bbd583567bf3c58be85840cc8241fd4ef24feb04"
EXPECTED_CANDIDATE_METADATA_PATH = (
    "/data1/zyl/SpecEmbedding/audits/train_candidate_feasibility_20260909/"
    "candidate_training_metadata_topk256.pkl"
)
EXPECTED_CANDIDATE_METADATA_SHA256 = "da003b6b022310a1875ba770046436c5efb497415f1a79fb106a5ed93f429163"
EXPECTED_DATASET_MANIFEST_SHA256 = "967bed53ade38b1a8581138c43f382eb9f907996d927a95057d7f9d68f7c5678"
EXPECTED_FULL_INDEX = {
    "candidate_entries": 6_350_650,
    "candidate_width": 256,
    "molecules": 5_711_753,
    "positive_queries": 194_119,
    "queries": 194_119,
    "raw_query_indices_sha256": "e5476d78fcc72f3c77e8c6df2f153e13e4df2c664fec01ec29781fd98a059714",
    "target_rows": 25_046,
}

SOURCE_BOUND_FILES = (
    "train_align.py",
    "diagnose_candidate_shape_bounds.py",
    "SpecEmbedding/utils/candidate_shape_bounds.py",
    "SpecEmbedding/utils/candidate_training.py",
    "SpecEmbedding/utils/training_candidates.py",
    "SpecEmbedding/utils/mass_batching.py",
    "SpecEmbedding/utils/graphormer_probe.py",
    "SpecEmbedding/data/datasets_candidates.py",
    "SpecEmbedding/data/graph_utils.py",
    "SpecEmbedding/utils/task_memory_budget.py",
    "SpecEmbedding/utils/pairwise_resource_probe.py",
)


class ShapeBoundsError(RuntimeError):
    """Raised when a shape bound or its source binding is incomplete."""


@dataclass(frozen=True)
class CandidateGraphSpec:
    raw_query_index: int
    target_row: int
    role: str
    candidate_index: int | None
    source_position: int | None
    identity_2d: str
    smiles: str
    smiles_length: int
    node_upper_bound: int


@dataclass(frozen=True)
class TargetRowShapeBound:
    target_row: int
    target_smiles_length: int
    distinct_negative_identities: int
    selected_negative_group_lengths: tuple[int, ...]
    node_upper_bound: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ShapeBoundsError(message)


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ShapeBoundsError(f"{label} must be a non-negative integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ShapeBoundsError(f"{label} must be a non-negative integer") from error
    if result < 0 or result != value:
        raise ShapeBoundsError(f"{label} must be a non-negative integer")
    return result


def _validate_negative_count(negative_count: int) -> int:
    value = _nonnegative_integer(negative_count, "negative_count")
    if value <= 0:
        raise ShapeBoundsError("negative_count must be positive")
    return value


def _validate_row_metadata(metadata: Mapping[str, Any], row: int) -> tuple[str, str, Sequence[Any], Sequence[Any]]:
    try:
        target_smiles = metadata["target_smiles"][row]
        target_identity = metadata["target_identity_2d"][row]
        molecule_indices = metadata["candidate_indices"][row]
        source_positions = metadata["source_positions"][row]
    except (KeyError, IndexError, TypeError) as error:
        raise ShapeBoundsError(f"Candidate target row {row} is incomplete") from error
    if not isinstance(target_smiles, str) or not target_smiles:
        raise ShapeBoundsError(f"Target row {row} has no target SMILES")
    if not isinstance(target_identity, str) or not target_identity:
        raise ShapeBoundsError(f"Target row {row} has no 2D identity")
    if len(molecule_indices) != len(source_positions):
        raise ShapeBoundsError(f"Candidate/source-position widths differ at target row {row}")
    return target_smiles, target_identity, molecule_indices, source_positions


def _negative_group_representatives(
    metadata: Mapping[str, Any], row: int,
) -> tuple[str, str, list[tuple[str, int, int, int]]]:
    """Return one longest source string for each non-target identity group.

    Tuples contain (identity, candidate index, source position, string length).
    At most one record per candidate-pool identity is retained for this row.
    """

    target_smiles, target_identity, molecule_indices, source_positions = _validate_row_metadata(metadata, row)
    all_smiles = metadata.get("mol_smiles")
    all_identities = metadata.get("mol_identity_2d")
    if all_smiles is None or all_identities is None or len(all_smiles) != len(all_identities):
        raise ShapeBoundsError("Candidate molecule inventory or identity inventory is incomplete")

    groups: dict[str, tuple[int, int, int]] = {}
    for molecule_value, position_value in zip(molecule_indices, source_positions, strict=True):
        molecule_index = int(molecule_value)
        if molecule_index < 0:
            continue
        source_position = int(position_value)
        if molecule_index >= len(all_smiles):
            raise ShapeBoundsError(f"Candidate index {molecule_index} is outside the molecule inventory")
        identity = all_identities[molecule_index]
        smiles = all_smiles[molecule_index]
        if not isinstance(identity, str) or not identity:
            raise ShapeBoundsError(f"Candidate {molecule_index} has no 2D identity")
        if not isinstance(smiles, str) or not smiles:
            raise ShapeBoundsError(f"Candidate {molecule_index} has no SMILES string")
        if identity == target_identity:
            continue
        length = len(smiles)
        previous = groups.get(identity)
        current = (molecule_index, source_position, length)
        if previous is None or (length, -molecule_index, -source_position) > (
            previous[2], -previous[0], -previous[1]
        ):
            groups[identity] = current

    representatives = [
        (identity, molecule_index, source_position, length)
        for identity, (molecule_index, source_position, length) in groups.items()
    ]
    representatives.sort(key=lambda item: (-item[3], item[0], item[1], item[2]))
    return target_smiles, target_identity, representatives


def target_row_shape_bound(
    metadata: Mapping[str, Any], row: int, *, negative_count: int = DEFAULT_NEGATIVE_COUNT,
) -> TargetRowShapeBound:
    """Compute a strict node-count upper bound for one target row.

    Each graph has at most one atom per SMILES code point. The negative term
    uses the longest string in each distinct non-positive 2D identity group,
    then sums the largest ``negative_count`` groups. This bounds every natural
    sample of up to that many distinct negative identities, including a
    shortest-pool query.
    """

    budget = _validate_negative_count(negative_count)
    target_smiles, _target_identity, groups = _negative_group_representatives(metadata, row)
    chosen = groups[:budget]
    target_length = len(target_smiles)
    lengths = tuple(item[3] for item in chosen)
    return TargetRowShapeBound(
        target_row=int(row),
        target_smiles_length=target_length,
        distinct_negative_identities=len(groups),
        selected_negative_group_lengths=lengths,
        node_upper_bound=target_length + sum(lengths),
    )


def all_target_row_shape_bounds(
    metadata: Mapping[str, Any], *, negative_count: int = DEFAULT_NEGATIVE_COUNT,
) -> tuple[int, ...]:
    """Scan each unique target row once and retain only its scalar node bound."""

    targets = metadata.get("target_smiles")
    query_rows = metadata.get("query_target_rows")
    if targets is None or query_rows is None:
        raise ShapeBoundsError("Candidate metadata is missing target rows or raw-query mappings")
    rows = len(targets)
    if rows == 0:
        raise ShapeBoundsError("Candidate metadata has no target rows")
    if len(metadata.get("target_identity_2d", ())) != rows:
        raise ShapeBoundsError("Target SMILES and target identity inventories differ")
    bounds = tuple(
        target_row_shape_bound(metadata, row, negative_count=negative_count).node_upper_bound
        for row in range(rows)
    )
    if not bounds or any(value <= 0 for value in bounds):
        raise ShapeBoundsError("Candidate target-row bounds must be positive")
    return bounds


def map_row_bounds_to_queries(row_bounds: Sequence[int], query_target_rows: Sequence[Any]) -> tuple[int, ...]:
    """Map row-level bounds back onto every raw query, retaining repeated rows."""

    if len(row_bounds) == 0 or len(query_target_rows) == 0:
        raise ShapeBoundsError("Cannot map empty target-row/query inventories")
    mapped = []
    for query, row_value in enumerate(query_target_rows):
        row = _nonnegative_integer(row_value, f"query_target_rows[{query}]")
        if row >= len(row_bounds):
            raise ShapeBoundsError(f"Query {query} maps outside the target-row inventory")
        mapped.append(int(row_bounds[row]))
    return tuple(mapped)


def hash_integer_sequence(values: Iterable[int]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(struct.pack("<q", int(value)))
    return digest.hexdigest()


def validate_dataset_to_raw_query_order(
    dataset_to_raw_query_indices: Sequence[Any],
    *,
    expected_queries: int,
    expected_sha256: Any,
) -> str:
    """Verify the complete dataset-index to raw-query permutation and receipt hash."""

    query_count = _nonnegative_integer(expected_queries, "expected_queries")
    _require(query_count > 0 and len(dataset_to_raw_query_indices) == query_count,
             "Dataset-to-raw query order does not cover the complete training split")
    _require(isinstance(expected_sha256, str) and len(expected_sha256) == 64,
             "Candidate-training receipt has no canonical dataset-to-raw query hash")
    seen = bytearray(query_count)
    digest = hashlib.sha256()
    for dataset_index, raw_value in enumerate(dataset_to_raw_query_indices):
        raw_query = _nonnegative_integer(raw_value, f"dataset_to_raw_query_indices[{dataset_index}]")
        if raw_query >= query_count or seen[raw_query]:
            raise ShapeBoundsError("Dataset-to-raw query order is not a complete permutation")
        seen[raw_query] = 1
        digest.update(struct.pack("<q", raw_query))
    if not all(seen):
        raise ShapeBoundsError("Dataset-to-raw query order omits raw queries")
    observed_sha256 = digest.hexdigest()
    _require(observed_sha256 == expected_sha256,
             "Dataset-to-raw query order differs from candidate-training receipt SHA")
    return observed_sha256


def reorder_raw_query_values_for_dataset(
    raw_query_values: Sequence[Any], dataset_to_raw_query_indices: Sequence[Any]
) -> tuple[Any, ...]:
    """Place raw-query-indexed values in the formal candidate dataset order."""

    if len(raw_query_values) != len(dataset_to_raw_query_indices):
        raise ShapeBoundsError("Raw query values and dataset-to-raw mapping have different lengths")
    reordered = []
    for dataset_index, raw_value in enumerate(dataset_to_raw_query_indices):
        raw_query = _nonnegative_integer(raw_value, f"dataset_to_raw_query_indices[{dataset_index}]")
        if raw_query >= len(raw_query_values):
            raise ShapeBoundsError(f"Dataset-to-raw mapping points outside the raw query inventory: {raw_query}")
        reordered.append(raw_query_values[raw_query])
    return tuple(reordered)


def arbitrary_batch_node_upper_bound(query_bounds: Sequence[int], *, batch_size: int = DEFAULT_BATCH_SIZE) -> dict[str, Any]:
    """Return the order-independent top-B query bound, not an observed batch."""

    size = _validate_negative_count(batch_size)
    if len(query_bounds) == 0:
        raise ShapeBoundsError("Cannot compute a batch bound for an empty query inventory")
    count = min(size, len(query_bounds))
    indices = sorted(range(len(query_bounds)), key=lambda index: (-int(query_bounds[index]), index))[:count]
    return {
        "scope": "order-independent sum of the largest per-query bounds; not an observed sampler batch",
        "logical_queries": count,
        "node_upper_bound": sum(int(query_bounds[index]) for index in indices),
        "raw_query_indices": indices,
        "per_query_node_upper_bounds": [int(query_bounds[index]) for index in indices],
    }


def largest_bound_sampler_batch(
    query_bounds: Sequence[int],
    batches: Iterable[Sequence[Any]],
    *,
    expected_queries: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Find the highest-bound batch in one complete sampler order.

    ``query_bounds`` and returned ``dataset_indices`` use the sampler's input
    order. Convert the selected indices to raw query IDs before source-indexed
    graph work.
    """

    query_count = _nonnegative_integer(expected_queries, "expected_queries")
    size = _validate_negative_count(batch_size)
    if query_count <= 0 or len(query_bounds) != query_count:
        raise ShapeBoundsError("Sampler query count differs from the complete query-bound inventory")
    seen = bytearray(query_count)
    seen_count = 0
    best: dict[str, Any] | None = None
    for batch_number, dataset_batch in enumerate(batches):
        batch = [
            _nonnegative_integer(value, f"sampler batch {batch_number} dataset index")
            for value in dataset_batch
        ]
        expected_size = min(size, query_count - seen_count)
        if len(batch) != expected_size:
            raise ShapeBoundsError(
                f"Sampler batch {batch_number} has {len(batch)} queries; expected {expected_size}"
            )
        if len(set(batch)) != len(batch):
            raise ShapeBoundsError(f"Sampler batch {batch_number} contains duplicate queries")
        for dataset_index in batch:
            if dataset_index >= query_count or seen[dataset_index]:
                raise ShapeBoundsError(
                    f"Sampler lost/duplicated/out-of-range dataset index {dataset_index}"
                )
            seen[dataset_index] = 1
        seen_count += len(batch)
        score = sum(int(query_bounds[dataset_index]) for dataset_index in batch)
        if best is None or score > best["node_upper_bound"]:
            best = {
                "sampler_batch_index": batch_number,
                "logical_queries": len(batch),
                "node_upper_bound": score,
                "dataset_indices": batch,
                "per_query_node_upper_bounds": [
                    int(query_bounds[dataset_index]) for dataset_index in batch
                ],
            }
    if seen_count != query_count or not all(seen) or best is None:
        raise ShapeBoundsError(f"Sampler covered {seen_count}/{query_count} distinct queries")
    return best


def map_sampler_batch_to_raw_queries(
    selected_batch: Mapping[str, Any], dataset_to_raw_query_indices: Sequence[Any]
) -> dict[str, Any]:
    """Attach raw source IDs to a sampler batch while retaining dataset IDs."""

    dataset_indices = selected_batch.get("dataset_indices")
    if not isinstance(dataset_indices, Sequence) or isinstance(dataset_indices, (str, bytes)):
        raise ShapeBoundsError("Selected sampler batch has no dataset-index list")
    raw_query_indices = []
    for position, dataset_value in enumerate(dataset_indices):
        dataset_index = _nonnegative_integer(dataset_value, f"selected dataset index {position}")
        if dataset_index >= len(dataset_to_raw_query_indices):
            raise ShapeBoundsError(f"Selected dataset index is outside the verified mapping: {dataset_index}")
        raw_query = _nonnegative_integer(
            dataset_to_raw_query_indices[dataset_index], f"dataset_to_raw_query_indices[{dataset_index}]"
        )
        raw_query_indices.append(raw_query)
    if len(set(dataset_indices)) != len(dataset_indices) or len(set(raw_query_indices)) != len(raw_query_indices):
        raise ShapeBoundsError("Selected sampler batch contains duplicate query indices")
    return {
        **dict(selected_batch),
        "dataset_indices": [int(value) for value in dataset_indices],
        "raw_query_indices": raw_query_indices,
    }


def row_stress_graph_specs(
    metadata: Mapping[str, Any],
    row: int,
    raw_query_index: int,
    *,
    negative_count: int = DEFAULT_NEGATIVE_COUNT,
) -> tuple[CandidateGraphSpec, ...]:
    """Pick the target and longest source string from each of up to N identities."""

    budget = _validate_negative_count(negative_count)
    target_smiles, target_identity, groups = _negative_group_representatives(metadata, row)
    target = CandidateGraphSpec(
        raw_query_index=int(raw_query_index),
        target_row=int(row),
        role="positive",
        candidate_index=None,
        source_position=None,
        identity_2d=target_identity,
        smiles=target_smiles,
        smiles_length=len(target_smiles),
        node_upper_bound=len(target_smiles),
    )
    negatives = tuple(
        CandidateGraphSpec(
            raw_query_index=int(raw_query_index),
            target_row=int(row),
            role="negative",
            candidate_index=candidate_index,
            source_position=source_position,
            identity_2d=identity,
            smiles=metadata["mol_smiles"][candidate_index],
            smiles_length=length,
            node_upper_bound=length,
        )
        for identity, candidate_index, source_position, length in groups[:budget]
    )
    return (target, *negatives)


def actual_batch_graph_shape_summary(
    metadata: Mapping[str, Any],
    raw_query_indices: Sequence[int],
    graph_counter: Callable[[str], tuple[int, int]],
    *,
    negative_count: int = DEFAULT_NEGATIVE_COUNT,
    progress_check: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Count real unaugmented graph tensors for a bounded resource-only batch.

    ``graph_counter`` must parse with the production graph builder and return
    ``(node_count, directed_edge_count)``. Counts are obtained from graph
    tensors; SMILES lengths are used only for the separately reported upper
    bound and the simple-graph theoretical edge ceiling.
    """

    query_rows = metadata.get("query_target_rows")
    if query_rows is None:
        raise ShapeBoundsError("Candidate metadata is missing query-to-target rows")
    if len(raw_query_indices) == 0:
        raise ShapeBoundsError("Cannot count an empty stress batch")

    graph_count = 0
    positive_count = 0
    negative_count_total = 0
    total_nodes = 0
    total_edges = 0
    sum_smiles_node_bounds = 0
    simple_graph_edge_ceiling = 0
    maximum_nodes: dict[str, Any] | None = None
    maximum_edges: dict[str, Any] | None = None
    node_histogram: dict[int, int] = {}
    edge_histogram: dict[int, int] = {}
    negatives_per_query: list[int] = []

    for raw_value in raw_query_indices:
        raw_query = _nonnegative_integer(raw_value, "raw query index")
        if raw_query >= len(query_rows):
            raise ShapeBoundsError(f"Stress-batch query {raw_query} is outside the full index")
        row = _nonnegative_integer(query_rows[raw_query], f"query_target_rows[{raw_query}]")
        specs = row_stress_graph_specs(metadata, row, raw_query, negative_count=negative_count)
        negatives_per_query.append(len(specs) - 1)
        for spec in specs:
            nodes, edges = graph_counter(spec.smiles)
            nodes = _nonnegative_integer(nodes, "production graph node count")
            edges = _nonnegative_integer(edges, "production graph directed-edge count")
            _require(nodes > 0, "Production graph builder returned an empty molecule")
            _require(nodes <= spec.smiles_length,
                     "Observed production graph has more atoms than the strict SMILES-length bound")
            edge_ceiling = spec.smiles_length * (spec.smiles_length - 1)
            _require(edges <= edge_ceiling,
                     "Observed directed edges exceed the simple-graph theoretical SMILES-length ceiling")

            graph_count += 1
            positive_count += int(spec.role == "positive")
            negative_count_total += int(spec.role == "negative")
            total_nodes += nodes
            total_edges += edges
            sum_smiles_node_bounds += spec.smiles_length
            simple_graph_edge_ceiling += edge_ceiling
            node_histogram[nodes] = node_histogram.get(nodes, 0) + 1
            edge_histogram[edges] = edge_histogram.get(edges, 0) + 1
            record = {
                "raw_query_index": spec.raw_query_index,
                "target_row": spec.target_row,
                "role": spec.role,
                "candidate_index": spec.candidate_index,
                "source_position": spec.source_position,
                "identity_2d": spec.identity_2d,
                "smiles_length": spec.smiles_length,
                "nodes": nodes,
                "directed_edges": edges,
            }
            if maximum_nodes is None or (nodes, -graph_count) > (maximum_nodes["nodes"], -maximum_nodes["graph_position"]):
                maximum_nodes = {**record, "graph_position": graph_count - 1}
            if maximum_edges is None or (edges, -graph_count) > (
                maximum_edges["directed_edges"], -maximum_edges["graph_position"]
            ):
                maximum_edges = {**record, "graph_position": graph_count - 1}
            if progress_check is not None and graph_count % 64 == 0:
                progress_check(graph_count)

    if progress_check is not None:
        progress_check(graph_count)
    return {
        "scope": (
            "CPU resource-only materialization of the longest-string representative per selected negative identity; "
            "one epoch-1 mass-sampler batch, not a proven global maximum and never used by training"
        ),
        "logical_queries": len(raw_query_indices),
        "positive_graphs": positive_count,
        "negative_graphs": negative_count_total,
        "total_graphs": graph_count,
        "maximum_graphs_for_B128_N16": DEFAULT_BATCH_SIZE * (DEFAULT_NEGATIVE_COUNT + 1),
        "negative_graphs_per_query": {
            "minimum": min(negatives_per_query),
            "maximum": max(negatives_per_query),
            "mean": sum(negatives_per_query) / len(negatives_per_query),
        },
        "actual_unaugmented_graph_tensor_counts": {
            "total_nodes": total_nodes,
            "total_directed_edges": total_edges,
            "maximum_nodes_in_one_graph": maximum_nodes,
            "maximum_directed_edges_in_one_graph": maximum_edges,
            "node_count_histogram": {str(key): node_histogram[key] for key in sorted(node_histogram)},
            "directed_edge_count_histogram": {str(key): edge_histogram[key] for key in sorted(edge_histogram)},
        },
        "string_length_node_upper_bound_for_this_batch": sum_smiles_node_bounds,
        "simple_graph_directed_edge_theoretical_ceiling_for_this_batch": simple_graph_edge_ceiling,
        "theoretical_edge_ceiling_slack": simple_graph_edge_ceiling - total_edges,
        "graph_policy": "rdkit_sanitized; no Chem.AddHs; unaugmented production smiles_to_graph tensors",
        "edge_ceiling_note": (
            "N(N-1) is only the directed-edge ceiling for a simple molecular graph with at most N atoms; "
            "it is not an edge estimate inferred from SMILES length. Actual edges above are counted from tensors."
        ),
    }


def file_receipt(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ShapeBoundsError(f"Expected an input file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(source), "bytes": source.stat().st_size, "sha256": digest.hexdigest()}


def validate_fixed_prepare_manifest(manifest_path: str | Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Bind the CLI to the reviewed prepare02 manifest and actual A12 parent."""

    path = Path(manifest_path).expanduser().resolve(strict=True)
    _require(str(path) == EXPECTED_PREPARE_MANIFEST_PATH,
             "Shape diagnostic is pinned to the reviewed prepare_inputs_02 manifest path")
    receipt = file_receipt(path)
    _require(receipt["sha256"] == EXPECTED_PREPARE_MANIFEST_SHA256,
             "Reviewed prepare_inputs_02 manifest SHA changed")
    _require(manifest.get("schema_version") == 1
             and manifest.get("scope") == "resource_smoke_only; no formal training, model result, promotion, or validation acceptance",
             "prepare_inputs_02 manifest schema/scope differs from the reviewed resource-only receipt")
    _require(manifest.get("data_path") == EXPECTED_A12_DATA_PATH
             and manifest.get("candidate_input") == EXPECTED_CANDIDATE_INPUT_PATH
             and manifest.get("candidate_input_fingerprint") == {
                 "path": EXPECTED_CANDIDATE_INPUT_PATH,
                 "sha256": EXPECTED_CANDIDATE_INPUT_SHA256,
             }, "prepare_inputs_02 no longer binds the actual A12 data/candidate input")
    parent = manifest.get("parent")
    selection_binding = parent.get("selection") if isinstance(parent, Mapping) else None
    runtime_binding = parent.get("runtime") if isinstance(parent, Mapping) else None
    _require(isinstance(selection_binding, Mapping) and isinstance(runtime_binding, Mapping)
             and selection_binding.get("path") == EXPECTED_A12_SELECTION_PATH
             and selection_binding.get("sha256") == EXPECTED_A12_SELECTION_SHA256
             and runtime_binding.get("path") == EXPECTED_A12_RUNTIME_PATH
             and runtime_binding.get("sha256") == EXPECTED_A12_RUNTIME_SHA256,
             "prepare_inputs_02 A12 selection/runtime bindings differ from the reviewed parent")
    inputs = manifest.get("inputs")
    candidate_source = inputs.get("candidate_source") if isinstance(inputs, Mapping) else None
    dataset_inputs = inputs.get("dataset") if isinstance(inputs, Mapping) else None
    metadata_binding = candidate_source.get("metadata") if isinstance(candidate_source, Mapping) else None
    dataset_manifest_binding = (
        dataset_inputs.get("dataset_manifest.json") if isinstance(dataset_inputs, Mapping) else None
    )
    _require(isinstance(metadata_binding, Mapping) and isinstance(dataset_manifest_binding, Mapping)
             and metadata_binding.get("path")
             == EXPECTED_CANDIDATE_METADATA_PATH
             and metadata_binding.get("sha256")
             == EXPECTED_CANDIDATE_METADATA_SHA256
             and dataset_manifest_binding.get("sha256")
             == EXPECTED_DATASET_MANIFEST_SHA256,
             "prepare_inputs_02 candidate metadata or dataset manifest fingerprint changed")
    _require(manifest.get("fresh_data_audit", {}).get("dataset_manifest_sha256")
             == EXPECTED_DATASET_MANIFEST_SHA256
             and manifest.get("full_index") == EXPECTED_FULL_INDEX,
             "prepare_inputs_02 full-index or dataset binding differs from the reviewed A12 source")
    return receipt


def require_new_output_directory(path: str | Path, *, require_data1: bool = True) -> Path:
    output = Path(path).expanduser().resolve()
    if not output.is_absolute():
        raise ShapeBoundsError("Diagnostic output path must be absolute")
    if require_data1 and not output.is_relative_to(Path("/data1")):
        raise ShapeBoundsError("Diagnostic output must be a new directory under /data1")
    output.mkdir(parents=True, exist_ok=False)
    return output


def validate_guard_report(
    report: Mapping[str, Any],
    *,
    expected_as_bytes: int = EXPECTED_MAIN_AS_BYTES,
    expected_data_bytes: int = EXPECTED_MAIN_DATA_BYTES,
    max_rss_bytes: int = EXPECTED_TASK_RSS_BYTES,
) -> dict[str, Any]:
    """Require exact protected main limits and current RSS before heavy work."""

    if report.get("protocol") != "1" or report.get("limits_verified") is not True:
        raise ShapeBoundsError("The accepted production memory protocol is not active and verified")
    as_limits = report.get("rlimit_as_bytes")
    data_limits = report.get("rlimit_data_bytes")
    memory = report.get("process_memory_bytes")
    if not isinstance(as_limits, Mapping) or not isinstance(data_limits, Mapping) or not isinstance(memory, Mapping):
        raise ShapeBoundsError("Protected memory readback is incomplete")
    if any(as_limits.get(key) != expected_as_bytes for key in ("soft", "hard", "registered")):
        raise ShapeBoundsError("Active RLIMIT_AS differs from the authorized 16 GiB main limit")
    if any(data_limits.get(key) != expected_data_bytes for key in ("soft", "hard", "registered")):
        raise ShapeBoundsError("Active RLIMIT_DATA differs from the authorized 8 GiB main limit")
    rss = memory.get("rss")
    if type(rss) is not int or rss <= 0 or rss > max_rss_bytes:
        raise ShapeBoundsError("Current process RSS exceeds or cannot be checked against the 8 GiB task stop")
    return {
        "protocol": "1",
        "pid": report.get("pid"),
        "session_id": report.get("session_id"),
        "limits_verified": True,
        "main_as_bytes": expected_as_bytes,
        "main_data_bytes": expected_data_bytes,
        "current_rss_bytes": rss,
        "task_rss_stop_bytes": max_rss_bytes,
    }


def validate_manifest_selection_bindings(
    manifest: Mapping[str, Any],
    selection: Mapping[str, Any],
    runtime: Mapping[str, Any],
    candidate_input: Mapping[str, Any],
    *,
    manifest_path: str | Path,
    selection_path: str | Path,
    runtime_path: str | Path,
    candidate_input_path: str | Path,
    data_path: str | Path,
) -> dict[str, Any]:
    """Check the prepared-input, parent-selection and actual A12 data bindings."""

    prepared_path = Path(manifest_path).expanduser().resolve(strict=True)
    selection_receipt = file_receipt(selection_path)
    runtime_receipt = file_receipt(runtime_path)
    candidate_receipt = file_receipt(candidate_input_path)
    expected_parent = manifest.get("parent")
    _require(isinstance(expected_parent, Mapping), "Prepared manifest is missing its parent binding")
    _require(str(prepared_path.parent) == manifest.get("runtime_root"),
             "Prepared manifest runtime_root differs from its actual directory")
    _require(expected_parent.get("selection") == selection_receipt,
             "A12 selection file differs from the prepare02 pinned path/size/SHA")
    _require(expected_parent.get("runtime") == runtime_receipt,
             "A12 runtime file differs from the prepare02 pinned path/size/SHA")
    _require(Path(str(manifest.get("parent", {}).get("selection", {}).get("path"))).resolve()
             == Path(selection_path).expanduser().resolve(), "Selection path differs from prepare02")
    _require(Path(str(manifest.get("parent", {}).get("runtime", {}).get("path"))).resolve()
             == Path(runtime_path).expanduser().resolve(), "Runtime path differs from prepare02")
    _require(manifest.get("candidate_input") == candidate_receipt["path"],
             "Candidate input path differs from prepare02")
    _require(manifest.get("candidate_input_fingerprint") == {
        "path": candidate_receipt["path"], "sha256": candidate_receipt["sha256"]
    }, "Candidate input receipt differs from prepare02")
    inputs = manifest.get("inputs")
    _require(isinstance(inputs, Mapping) and inputs.get("candidate_input_receipt") == candidate_receipt,
             "Candidate input file receipt differs from prepare02")
    selection_input = selection.get("candidate_training_input")
    _require(isinstance(selection_input, Mapping)
             and selection_input.get("path") == candidate_receipt["path"]
             and selection_input.get("sha256") == candidate_receipt["sha256"],
             "A12 selection is bound to a different candidate-training input")

    actual_data_path = Path(data_path).expanduser().resolve(strict=True)
    _require(actual_data_path.is_dir(), "Bound A12 MassSpecGym data directory is missing")
    _require(manifest.get("data_path") == str(actual_data_path)
             and selection.get("data_path") == str(actual_data_path),
             "The actual A12 selection/data path differs from prepare02")
    _require(runtime == selection.get("config_snapshot"),
             "A12 runtime YAML differs from the configuration snapshot in its selection")
    receipt = candidate_input
    _require(receipt.get("state") == "verified_training_candidates"
             and receipt.get("schema_version") == 1,
             "Candidate-training input receipt has an unsupported state or schema")
    source = receipt.get("provenance")
    source_receipts = inputs.get("candidate_source")
    _require(isinstance(source, Mapping) and isinstance(source_receipts, Mapping),
             "Candidate source metadata binding is incomplete")
    metadata_receipt = source_receipts.get("metadata")
    _require(isinstance(metadata_receipt, Mapping)
             and source.get("path") == metadata_receipt.get("path")
             and source.get("sha256") == metadata_receipt.get("sha256"),
             "Candidate metadata path/SHA differs from prepare02")
    _require(Path(str(metadata_receipt["path"])).stat().st_size == metadata_receipt.get("bytes"),
             "Candidate metadata byte size differs from prepare02")
    _require(receipt.get("provenance", {}).get("dataset_manifest_sha256")
             == manifest.get("fresh_data_audit", {}).get("dataset_manifest_sha256"),
             "Candidate receipt and prepared data manifest fingerprints differ")

    return {
        "prepare_manifest": file_receipt(prepared_path),
        "a12_selection": selection_receipt,
        "a12_runtime": runtime_receipt,
        "candidate_input_receipt": candidate_receipt,
        "candidate_metadata_expected": dict(metadata_receipt),
        "data_path": str(actual_data_path),
        "dataset_manifest_expected_sha256": manifest["fresh_data_audit"]["dataset_manifest_sha256"],
        "runtime_config_data_path_not_used": runtime.get("data", {}).get("data_path"),
    }


def validate_parent_recipe(selection: Mapping[str, Any], runtime: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the canonical A12 fulltrain/train-align recipe and its bounds."""

    fulltrain = runtime.get("fulltrain")
    training = runtime.get("train")
    model = runtime.get("model")
    _require(isinstance(fulltrain, Mapping), "A12 fulltrain settings are missing at the canonical root layer")
    _require(isinstance(training, Mapping) and isinstance(training.get("align"), Mapping),
             "A12 train.align settings are incomplete")
    _require(isinstance(model, Mapping) and isinstance(model.get("mol_encoder"), Mapping),
             "A12 molecule encoder settings are incomplete")
    expected_counts = fulltrain.get("expected_counts")
    exclusions = fulltrain.get("exclude_val_query_indices")
    _require(isinstance(expected_counts, Mapping)
             and expected_counts.get("train") == EXPECTED_QUERIES
             and expected_counts.get("val") == 19_429
             and expected_counts.get("test") == 17_556,
             "A12 canonical fulltrain.expected_counts differ from the complete split")
    expected_exclusions = manifest.get("fresh_data_audit", {}).get("validation_exclusion_report", {}).get("query_indices")
    _require(isinstance(exclusions, list) and exclusions == expected_exclusions
             and selection.get("exclude_val_query_indices") == exclusions,
             "A12 canonical fulltrain validation exclusions differ from prepare02")
    _require(fulltrain.get("candidate_types") == ["mass"], "A12 training candidate type is not mass")

    align = training["align"]
    candidate_settings = align.get("candidate_supervision")
    _require(align.get("batch_size") == DEFAULT_BATCH_SIZE
             and align.get("batching") == "mass_blocks"
             and align.get("mass_block_size") == 32,
             "A12 training batch/sampler settings differ from B128 mass-blocks32")
    _require(isinstance(candidate_settings, Mapping)
             and candidate_settings.get("enabled") is True
             and candidate_settings.get("negative_count") == DEFAULT_NEGATIVE_COUNT,
             "A12 natural candidate supervision is not enabled with 16 negatives")
    _require(model["mol_encoder"].get("graph_policy") == "rdkit_sanitized",
             "A12 graph policy differs from rdkit_sanitized")
    _require(selection.get("fulltrain_audit", {}).get("dataset_manifest_sha256")
             == manifest.get("fresh_data_audit", {}).get("dataset_manifest_sha256"),
             "A12 selection audit is not bound to the prepared dataset manifest")
    epochs = selection.get("fulltrain_audit", {}).get("epochs")
    _require(isinstance(epochs, list) and epochs and epochs[0].get("epoch") == 1,
             "A12 selection lacks the registered epoch-1 full-train sampler audit")
    return {
        "expected_counts": dict(expected_counts),
        "validation_exclusions": list(exclusions),
        "candidate_settings": dict(candidate_settings),
        "batch_size": DEFAULT_BATCH_SIZE,
        "sampler": "mass_blocks",
        "block_size": 32,
        "sampler_seed": 42,
        "graph_policy": "rdkit_sanitized",
        "registered_epoch1_batching_audit": epochs[0]["batching"],
    }


def validate_loaded_candidate_index(
    index: Any,
    index_summary: Mapping[str, Any],
    input_fingerprint: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Match the loaded, source-verified index to prepare02 receipts and counts."""

    _require(manifest.get("full_index") == EXPECTED_FULL_INDEX
             and dict(index_summary) == EXPECTED_FULL_INDEX,
             "Loaded complete candidate index differs from the prepare02 full-index receipt")
    provenance = getattr(index, "provenance", None)
    metadata = getattr(index, "metadata", None)
    _require(isinstance(provenance, Mapping) and isinstance(metadata, Mapping),
             "Loaded candidate index has no verified provenance/metadata")
    inputs = manifest["inputs"]
    expected_candidate = inputs["candidate_input_receipt"]
    _require(dict(input_fingerprint) == {
        "path": expected_candidate["path"], "sha256": expected_candidate["sha256"]
    }, "Loaded candidate-input fingerprint differs from prepare02")
    source = inputs["candidate_source"]
    _require(provenance.get("path") == source["metadata"]["path"]
             and provenance.get("sha256") == source["metadata"]["sha256"]
             and provenance.get("receipt_sha256") == source["receipt.json"]["sha256"]
             and provenance.get("verification_sha256") == source["verification.json"]["sha256"],
             "Loaded candidate metadata/receipt/verification SHA differs from prepare02")
    data_inputs = inputs["dataset"]
    _require(metadata.get("source_data_manifest_sha256")
             == manifest["fresh_data_audit"]["dataset_manifest_sha256"]
             == data_inputs["dataset_manifest.json"]["sha256"]
             == EXPECTED_DATASET_MANIFEST_SHA256,
             "Loaded candidate index and dataset manifest differ from prepare02")
    _require(provenance.get("sha256") == EXPECTED_CANDIDATE_METADATA_SHA256
             and metadata.get("source_train_sha256") == data_inputs["train.pkl"]["sha256"]
             and metadata.get("source_candidates_sha256") == data_inputs["candidates_mass.pkl"]["sha256"],
             "Loaded candidate source split hashes differ from prepare02")
    _require(metadata.get("graph_policy") == "rdkit_sanitized"
             and metadata.get("candidate_type") == "mass"
             and metadata.get("split") == "train"
             and metadata.get("forcing") is False,
             "Loaded candidate metadata differs from the A12 natural mass protocol")
    return {
        "full_index": dict(index_summary),
        "candidate_input": dict(input_fingerprint),
        "metadata": dict(source["metadata"]),
        "source_receipt": dict(source["receipt.json"]),
        "source_verification": dict(source["verification.json"]),
        "dataset_manifest_sha256": metadata["source_data_manifest_sha256"],
        "train_sha256": metadata["source_train_sha256"],
        "candidates_mass_sha256": metadata["source_candidates_sha256"],
        "natural_no_forcing_mass_index": True,
    }


def verify_dataset_manifest_inputs(manifest: Mapping[str, Any], data_path: str | Path) -> dict[str, Any]:
    """Cross-check prepare02 dataset file receipts against its pinned manifest."""

    root = Path(data_path).expanduser().resolve(strict=True)
    expected = manifest.get("inputs", {}).get("dataset")
    if not isinstance(expected, Mapping):
        raise ShapeBoundsError("prepare02 dataset file receipts are missing")
    manifest_receipt = expected.get("dataset_manifest.json")
    if not isinstance(manifest_receipt, Mapping):
        raise ShapeBoundsError("prepare02 dataset manifest receipt is missing")
    actual_manifest = file_receipt(root / "dataset_manifest.json")
    _require(actual_manifest == manifest_receipt,
             "Actual dataset_manifest.json differs from the prepare02 path/size/SHA receipt")
    # The dataset manifest is small and already fingerprinted. Its hashes bind
    # all full-split source files before read_candidate_training_input reloads
    # and independently validates their complete contents.
    import json

    dataset_manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    outputs = dataset_manifest.get("outputs")
    _require(isinstance(outputs, Mapping), "Dataset manifest has no output receipt mapping")
    fresh_outputs = manifest.get("fresh_data_audit", {}).get("input_outputs", {})
    for name in ("train.pkl", "val.pkl", "test.pkl", "candidates_mass.pkl"):
        expected_file = expected.get(name)
        if expected_file is None:
            expected_file = fresh_outputs.get(name)
        internal = outputs.get(name)
        _require(isinstance(expected_file, Mapping) and isinstance(internal, Mapping)
                 and expected_file.get("sha256") == internal.get("sha256"),
                 f"Dataset source hash differs from prepare02: {name}")
        _require(str((root / name).resolve()) == expected_file.get("path", str((root / name).resolve())),
                 f"Dataset source path differs from prepare02: {name}")
        if "bytes" in expected_file:
            _require((root / name).stat().st_size == expected_file["bytes"],
                     f"Dataset source size differs from prepare02: {name}")
    invalid_graph = expected.get("invalid_graph_mass.jsonl")
    rejection = dataset_manifest.get("candidate_audits", {}).get("mass", {}).get("graph_rejections")
    _require(isinstance(invalid_graph, Mapping) and isinstance(rejection, Mapping)
             and rejection.get("file") == "invalid_graph_mass.jsonl"
             and rejection.get("sha256") == invalid_graph.get("sha256")
             and invalid_graph.get("path") == str((root / "invalid_graph_mass.jsonl").resolve())
             and (root / "invalid_graph_mass.jsonl").stat().st_size == invalid_graph.get("bytes"),
             "Mass graph-rejection input differs from prepare02")
    return {
        "dataset_manifest": actual_manifest,
        "source_receipts_checked": ["train.pkl", "val.pkl", "test.pkl", "candidates_mass.pkl",
                                     "invalid_graph_mass.jsonl"],
    }


def capture_source_bindings(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve(strict=True)
    result = {}
    for relative in SOURCE_BOUND_FILES:
        receipt = file_receipt(root / relative)
        result[relative] = receipt
    return result


def write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    import json

    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with Path(path).open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def update_json_owned(path: str | Path, payload: Mapping[str, Any]) -> None:
    import json

    target = Path(path)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with temporary.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def read_host_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) != 3 or fields[2] != "kB" or not fields[1].isdigit():
                raise ShapeBoundsError("Malformed MemAvailable entry in /proc/meminfo")
            return int(fields[1]) * 1024
    raise ShapeBoundsError("MemAvailable is absent from /proc/meminfo")


def read_owned_child_pids(pid: int | None = None) -> tuple[int, ...]:
    actual_pid = os.getpid() if pid is None else _nonnegative_integer(pid, "pid")
    path = Path(f"/proc/{actual_pid}/task/{actual_pid}/children")
    try:
        raw = path.read_text(encoding="ascii").strip()
    except OSError as error:
        raise ShapeBoundsError(f"Cannot verify process child list: {error}") from error
    if not raw:
        return ()
    try:
        return tuple(int(item, 10) for item in raw.split())
    except ValueError as error:
        raise ShapeBoundsError("Malformed process child list") from error


def validate_host_and_children(available_bytes: int, children: Sequence[int], *,
                               minimum_available_bytes: int = MIN_HOST_AVAILABLE_BYTES) -> dict[str, Any]:
    available = _nonnegative_integer(available_bytes, "MemAvailable")
    if available < minimum_available_bytes:
        raise ShapeBoundsError("Host MemAvailable is below the authorized 128 GiB headroom")
    if children:
        raise ShapeBoundsError(f"CPU shape diagnostic unexpectedly owns child processes: {list(children)}")
    return {
        "mem_available_bytes": available,
        "minimum_mem_available_bytes": minimum_available_bytes,
        "owned_child_processes": list(children),
        "owned_child_processes_verified_empty": True,
    }
