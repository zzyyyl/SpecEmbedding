"""Deterministic, memory-bounded Graphormer batch execution.

The execution settings in this module are a runtime contract.  They do not
change the Graphormer architecture or the candidate loss: a batch is split
only while the molecular tower is being evaluated and the resulting rows are
concatenated in their input order before the loss is computed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import torch
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import Batch

EXECUTION_SCHEMA_VERSION = "graphormer-execution-v1"
EXECUTION_FIELDS = frozenset({
    "schema_version",
    "enabled",
    "chunking",
    "max_graphs",
    "max_padded_pairs",
    "activation_checkpoint",
    "use_reentrant",
    "preserve_rng_state",
    "device_anchor",
    "graph_order",
    "relation_slice",
    "over_budget",
})


def _require_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _as_mapping(settings: Mapping | object) -> Mapping:
    if hasattr(settings, "to_dict"):
        settings = settings.to_dict()
    if not isinstance(settings, Mapping):
        raise ValueError("Graphormer execution settings must be a mapping")
    return settings


@dataclass(frozen=True)
class GraphormerExecutionSettings:
    """Strict runtime settings for the opt-in chunked Graphormer path.

    An absent configuration means the historical dense path.  Once a mapping
    is supplied, every field is required so a formal checkpoint cannot inherit
    a PyTorch or launcher default silently.
    """

    schema_version: str
    enabled: bool
    chunking: str
    max_graphs: int
    max_padded_pairs: int
    activation_checkpoint: bool
    use_reentrant: bool
    preserve_rng_state: bool
    device_anchor: str
    graph_order: str
    relation_slice: str
    over_budget: str

    @classmethod
    def from_dict(cls, settings: Mapping | object) -> "GraphormerExecutionSettings":
        raw = dict(_as_mapping(settings))
        unknown = set(raw) - EXECUTION_FIELDS
        missing = EXECUTION_FIELDS - set(raw)
        if unknown:
            raise ValueError(f"Unknown Graphormer execution settings: {sorted(unknown)!r}")
        if missing:
            raise ValueError(f"Incomplete Graphormer execution settings; missing {sorted(missing)!r}")

        bool_fields = (
            "enabled", "activation_checkpoint", "use_reentrant", "preserve_rng_state"
        )
        for field in bool_fields:
            if type(raw[field]) is not bool:
                raise ValueError(f"Graphormer execution {field} must be a boolean")
        if raw["schema_version"] != EXECUTION_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported Graphormer execution schema: {raw['schema_version']!r}"
            )
        if raw["chunking"] != "greedy_contiguous":
            raise ValueError("Graphormer execution requires greedy_contiguous chunking")
        if raw["device_anchor"] != "chunk_x":
            raise ValueError("Graphormer checkpointing requires the chunk_x device anchor")
        if raw["graph_order"] != "input":
            raise ValueError("Graphormer execution must preserve input graph order")
        if raw["relation_slice"] != "packed_contiguous_v1":
            raise ValueError("Graphormer execution requires the packed contiguous relation slice protocol")
        if raw["over_budget"] != "fail":
            raise ValueError("Graphormer execution must fail when one graph exceeds its pair budget")
        if raw["use_reentrant"]:
            raise ValueError("Graphormer execution requires use_reentrant=False")
        if raw["activation_checkpoint"] and not raw["preserve_rng_state"]:
            raise ValueError("Activation checkpointing requires preserve_rng_state=True")
        return cls(
            schema_version=raw["schema_version"],
            enabled=raw["enabled"],
            chunking=raw["chunking"],
            max_graphs=_require_positive_int(raw["max_graphs"], "max_graphs"),
            max_padded_pairs=_require_positive_int(raw["max_padded_pairs"], "max_padded_pairs"),
            activation_checkpoint=raw["activation_checkpoint"],
            use_reentrant=raw["use_reentrant"],
            preserve_rng_state=raw["preserve_rng_state"],
            device_anchor=raw["device_anchor"],
            graph_order=raw["graph_order"],
            relation_slice=raw["relation_slice"],
            over_budget=raw["over_budget"],
        )

    def as_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "enabled": self.enabled,
            "chunking": self.chunking,
            "max_graphs": self.max_graphs,
            "max_padded_pairs": self.max_padded_pairs,
            "activation_checkpoint": self.activation_checkpoint,
            "use_reentrant": self.use_reentrant,
            "preserve_rng_state": self.preserve_rng_state,
            "device_anchor": self.device_anchor,
            "graph_order": self.graph_order,
            "relation_slice": self.relation_slice,
            "over_budget": self.over_budget,
        }


def normalize_graphormer_execution(settings: Mapping | object | None) -> dict | None:
    """Canonicalize an optional execution block for model metadata."""

    if settings is None:
        return None
    return GraphormerExecutionSettings.from_dict(settings).as_dict()


def _batch_node_counts(batch: Batch) -> list[int]:
    ptr = getattr(batch, "ptr", None)
    if not isinstance(ptr, torch.Tensor) or ptr.ndim != 1 or ptr.numel() < 2:
        raise ValueError("Graphormer chunking requires a PyG Batch with a graph pointer")
    ptr_values = ptr.detach().cpu().tolist()
    if ptr_values[0] != 0 or any(
        not isinstance(value, int) or value < ptr_values[index - 1]
        for index, value in enumerate(ptr_values[1:], start=1)
    ):
        raise ValueError("Graphormer batch pointer is not monotonic")
    counts = [int(stop - start) for start, stop in zip(ptr_values[:-1], ptr_values[1:], strict=True)]
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("Graphormer chunking requires nonempty graphs")
    x = getattr(batch, "x", None)
    if not isinstance(x, torch.Tensor) or x.ndim < 1 or ptr_values[-1] != x.shape[0]:
        raise ValueError("Graphormer batch pointer does not cover the node tensor")
    return counts


def plan_graph_batch_chunks(
    batch: Batch,
    settings: GraphormerExecutionSettings | Mapping,
    *,
    node_counts: list[int] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return original-order half-open graph spans under the two fixed caps."""

    if not isinstance(settings, GraphormerExecutionSettings):
        settings = GraphormerExecutionSettings.from_dict(settings)
    if not isinstance(batch, Batch):
        raise ValueError("Graphormer chunking requires a torch_geometric.data.Batch")
    counts = _batch_node_counts(batch) if node_counts is None else list(node_counts)
    x = getattr(batch, "x", None)
    if (not isinstance(x, torch.Tensor) or not counts
            or any(type(count) is not int or count <= 0 for count in counts)
            or sum(counts) != int(x.shape[0])):
        raise ValueError("Graphormer chunk node counts do not cover the batch")
    if not settings.enabled:
        return ((0, int(batch.num_graphs)),)
    if len(counts) != batch.num_graphs:
        raise ValueError("Graphormer chunk node counts differ from the batch graph count")
    spans: list[tuple[int, int]] = []
    start = 0
    max_nodes = 0
    for index, count in enumerate(counts):
        proposed_max = max(max_nodes, count)
        proposed_graphs = index - start + 1
        padded_pairs = proposed_graphs * (proposed_max + 1) ** 2
        if proposed_graphs > settings.max_graphs or padded_pairs > settings.max_padded_pairs:
            if index == start:
                raise ValueError(
                    "Graphormer execution cannot fit one graph under max_padded_pairs"
                )
            spans.append((start, index))
            start = index
            max_nodes = count
            if (max_nodes + 1) ** 2 > settings.max_padded_pairs:
                raise ValueError(
                    "Graphormer execution cannot fit one graph under max_padded_pairs"
                )
        else:
            max_nodes = proposed_max
    spans.append((start, len(counts)))
    return tuple(spans)


def _slice_offsets(batch: Batch) -> dict[str, list[int]]:
    """Copy all PyG per-graph offsets once, before any device-side slicing."""

    raw_slices = getattr(batch, "_slice_dict", None)
    if not isinstance(raw_slices, Mapping):
        raise ValueError("Graphormer chunking requires PyG batch slice metadata")
    offsets = {}
    for key, values in raw_slices.items():
        if not isinstance(values, torch.Tensor) or values.ndim != 1:
            raise ValueError(f"Graphormer batch slice metadata for {key!r} is invalid")
        offsets[key] = [int(value) for value in values.detach().cpu().tolist()]
    return offsets


def _chunk_batch(
    batch: Batch,
    start: int,
    stop: int,
    counts: list[int],
    slice_offsets: Mapping[str, list[int]],
) -> Batch:
    """Build a chunk by slicing packed tensor ranges without graph re-collation."""

    original_graphs = len(counts)
    if start < 0 or stop > original_graphs or start >= stop:
        raise ValueError("Graphormer chunk span is out of range")
    if set(slice_offsets) != set(batch._slice_dict):
        raise ValueError("Graphormer batch slice metadata changed during chunking")
    node_start = sum(counts[:start])
    node_stop = node_start + sum(counts[start:stop])
    chunk = Batch()
    chunk_slices: dict[str, torch.Tensor] = {}
    chunk_incs: dict[str, torch.Tensor] = {}
    for key in batch.keys():
        if key in {"batch", "ptr"}:
            continue
        value = batch[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Graphormer packed chunk does not support non-tensor field {key!r}")
        if key not in slice_offsets:
            raise ValueError(f"Graphormer batch is missing slice metadata for {key!r}")
        offsets = slice_offsets[key]
        if len(offsets) != original_graphs + 1:
            raise ValueError(f"Graphormer slice metadata for {key!r} has the wrong graph count")
        field_start, field_stop = offsets[start], offsets[stop]
        cat_dim = batch.__cat_dim__(key, value)
        if cat_dim is None:
            raise ValueError(f"Graphormer packed field {key!r} has no concatenation dimension")
        if cat_dim < 0:
            cat_dim += value.ndim
        if cat_dim < 0 or cat_dim >= value.ndim or field_stop < field_start:
            raise ValueError(f"Graphormer packed field {key!r} has invalid slice bounds")
        selected = value.narrow(cat_dim, field_start, field_stop - field_start)
        if key == "edge_index":
            selected = selected - node_start
        setattr(chunk, key, selected)
        chunk_slices[key] = torch.tensor(
            [offsets[index] - field_start for index in range(start, stop + 1)],
            dtype=torch.long,
            device="cpu",
        )
        if key == "edge_index":
            relative_node_offsets = [0]
            relative_node_offsets.extend(
                sum(counts[start:index + 1]) for index in range(start, stop - 1)
            )
            chunk_incs[key] = torch.tensor(
                relative_node_offsets, dtype=torch.long, device="cpu"
            )
        else:
            original_incs = getattr(batch, "_inc_dict", {}).get(key)
            if isinstance(original_incs, torch.Tensor) and original_incs.numel() == original_graphs:
                chunk_incs[key] = original_incs[start:stop].detach().cpu().clone()
            else:
                chunk_incs[key] = torch.zeros(stop - start, dtype=torch.long, device="cpu")
    if not isinstance(batch.batch, torch.Tensor) or batch.batch.ndim != 1:
        raise ValueError("Graphormer chunking requires the PyG node assignment vector")
    chunk.batch = batch.batch.narrow(0, node_start, node_stop - node_start) - start
    chunk.ptr = batch.ptr[start:stop + 1] - batch.ptr[start]
    chunk._num_graphs = stop - start
    chunk._slice_dict = chunk_slices
    chunk._inc_dict = chunk_incs
    return chunk


def encode_graph_batch_in_chunks(
    batch: Batch,
    encode_fn: Callable[[Batch], torch.Tensor],
    *,
    settings: GraphormerExecutionSettings | Mapping,
    device: torch.device | str | None = None,
    checkpoint_active: bool = False,
) -> torch.Tensor:
    """Encode a PyG batch in fixed-order chunks and concatenate graph rows.

    ``encode_fn`` must encode only the supplied chunk.  When checkpointing is
    active, the chunk is moved before the checkpoint closure and ``chunk.x`` is
    passed as an explicit tensor argument so PyTorch can preserve the RNG state
    of the actual CUDA device.  The closure captures an immutable chunk and
    never performs a device transfer or graph preparation during recompute.
    """

    if not isinstance(settings, GraphormerExecutionSettings):
        settings = GraphormerExecutionSettings.from_dict(settings)
    if not settings.enabled:
        return encode_fn(batch)
    if not isinstance(batch, Batch):
        raise ValueError("Graphormer chunking requires a torch_geometric.data.Batch")
    counts = _batch_node_counts(batch)
    spans = plan_graph_batch_chunks(batch, settings, node_counts=counts)
    slice_offsets = _slice_offsets(batch)
    output_chunks: list[torch.Tensor] = []
    for start, stop in spans:
        chunk = _chunk_batch(batch, start, stop, counts, slice_offsets)
        if device is not None:
            chunk = chunk.to(device)
        if checkpoint_active:
            if not settings.activation_checkpoint:
                raise ValueError("checkpoint_active requires activation_checkpoint=True")
            if not isinstance(chunk.x, torch.Tensor):
                raise ValueError("Graphormer checkpointing requires chunk.x")

            def run_chunk(_device_anchor: torch.Tensor, *, captured_chunk=chunk) -> torch.Tensor:
                del _device_anchor
                return encode_fn(captured_chunk)

            output = checkpoint(
                run_chunk,
                chunk.x,
                use_reentrant=settings.use_reentrant,
                preserve_rng_state=settings.preserve_rng_state,
            )
        else:
            output = encode_fn(chunk)
        if not isinstance(output, torch.Tensor) or output.ndim != 2:
            raise ValueError("Graphormer chunk encoder must return a rank-2 tensor")
        if output.shape[0] != stop - start:
            raise ValueError("Graphormer chunk encoder returned the wrong graph count")
        output_chunks.append(output)
    return torch.cat(output_chunks, dim=0)


__all__ = [
    "EXECUTION_FIELDS",
    "EXECUTION_SCHEMA_VERSION",
    "GraphormerExecutionSettings",
    "encode_graph_batch_in_chunks",
    "normalize_graphormer_execution",
    "plan_graph_batch_chunks",
]
