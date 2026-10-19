"""Deterministic Graphormer relations for augmented PyG molecular graphs.

This module deliberately operates after molecular graph augmentation.  A
caller that removes nodes must attach ``stable_node_ids`` before reindexing so
that shortest-path tie breaking remains tied to the original molecule rather
than to an arbitrary augmented local ordering.  ``prepare_graph`` never
consumes a random number and never mutates the input ``Data`` object.

The returned relation fields are flat along their first dimension so that
``torch_geometric.data.Batch.from_data_list`` concatenates them per graph:

``gr_node_ids`` / ``gr_in_degree`` / ``gr_out_degree``: ``[N]``
``gr_degree``: ``[N, 2]`` compatibility view ``[in_degree, out_degree]``
``gr_distance`` / ``gr_path_length``: ``[N * N]``
``gr_path_edges``: ``[N * N, max_hops, 3]``

Bond features are stored as one-based integer categories, with zero reserved
for path padding.  The three columns correspond to the three existing
``edge_attr`` columns.  The relation cache stores CPU tensors and is bounded
by their byte size; it has no disk persistence by design.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import InitVar, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch_geometric.data import Data

RELATION_SCHEMA_VERSION = "graphormer-relations-v1"
DEFAULT_CACHE_BYTES = 256 * 1024 * 1024
RELATION_BACKENDS = ("numba", "python")
_RELATION_CONFIG_FIELDS = frozenset({
    "max_distance", "max_degree", "max_hops", "backend", "source_fingerprint", "schema_version",
})
_RELATION_PROVENANCE_FIELDS = frozenset({"backend_version"})

try:  # Numba is an existing specembedding dependency; do not install/fallback silently.
    import numba
except ImportError:  # pragma: no cover - exercised by dependency validation, not CI
    numba = None


def _backend_version(backend: str) -> str:
    if backend == "python":
        return "builtin"
    if numba is None:
        raise RuntimeError("numba backend requested but numba is unavailable")
    return str(numba.__version__)


if numba is not None:

    @numba.njit(cache=False, nogil=True)
    def _numba_relation_kernel(
        indptr,
        adjacency_targets,
        adjacency_edges,
        edge_attr,
        num_nodes,
        max_distance,
        max_hops,
        distance_overflow,
        distance_unreachable,
    ):
        """Compiled directed BFS and predecessor expansion.

        CSR neighbors are already sorted by (source, stable target) by the
        Python validation wrapper.  Keeping the tie policy outside this
        kernel makes the compiled loop independent of Python object lists
        while retaining the exact oracle order.
        """
        pair_count = num_nodes * num_nodes
        distances = np.empty(pair_count, dtype=np.int16)
        path_lengths = np.zeros(pair_count, dtype=np.int16)
        path_edges = np.zeros((pair_count, max_hops, 3), dtype=np.int16)
        distance = np.empty(num_nodes, dtype=np.int64)
        parent_node = np.empty(num_nodes, dtype=np.int64)
        parent_edge = np.empty(num_nodes, dtype=np.int64)
        queue = np.empty(num_nodes, dtype=np.int64)

        for source in range(num_nodes):
            distance.fill(-1)
            parent_node.fill(-1)
            parent_edge.fill(-1)
            distance[source] = 0
            queue_head = 0
            queue_tail = 1
            queue[0] = source
            while queue_head < queue_tail:
                current = queue[queue_head]
                queue_head += 1
                for adjacency_index in range(indptr[current], indptr[current + 1]):
                    target = adjacency_targets[adjacency_index]
                    if distance[target] != -1:
                        continue
                    distance[target] = distance[current] + 1
                    parent_node[target] = current
                    parent_edge[target] = adjacency_edges[adjacency_index]
                    queue[queue_tail] = target
                    queue_tail += 1

            row_start = source * num_nodes
            for target in range(num_nodes):
                slot = row_start + target
                shortest = distance[target]
                if shortest < 0:
                    distances[slot] = distance_unreachable
                    continue
                if shortest <= max_distance:
                    distances[slot] = shortest
                else:
                    distances[slot] = distance_overflow
                path_length = shortest if shortest < max_hops else max_hops
                path_lengths[slot] = path_length
                cursor = target
                for offset in range(shortest):
                    edge_number = parent_edge[cursor]
                    position = shortest - 1 - offset
                    if position < max_hops:
                        path_edges[slot, position, 0] = edge_attr[edge_number, 0] + 1
                        path_edges[slot, position, 1] = edge_attr[edge_number, 1] + 1
                        path_edges[slot, position, 2] = edge_attr[edge_number, 2] + 1
                    cursor = parent_node[cursor]
        return distances, path_lengths, path_edges

else:  # pragma: no cover - only reached in an invalid dependency environment

    def _numba_relation_kernel(*_args, **_kwargs):
        raise RuntimeError("Graphormer relation backend='numba' requires numba")


@dataclass(frozen=True)
class GraphormerRelationSettings:
    """Discrete relation bucket settings.

    ``max_distance`` and ``max_degree`` are inclusive exact-value limits.
    Their next two codes are reserved for overflow and padding/unreachable as
    documented by the properties below.  ``max_hops`` controls how many
    shortest-path edge rows are materialized; the distance relation retains
    the full shortest-path distance independently.
    """

    max_distance: int = 128
    max_degree: int = 128
    max_hops: int = 10
    backend: str = "numba"
    source_fingerprint: str | None = None
    schema_version: str = RELATION_SCHEMA_VERSION
    # This is read-only environment provenance, rather than an effective
    # relation setting.  InitVar lets a serialized ``as_dict`` payload be
    # passed back to the constructor while keeping equality/configuration
    # comparisons independent of the host's derived backend version.
    backend_version: InitVar[str | None] = None

    def __post_init__(self, backend_version: str | None) -> None:
        for name in ("max_distance", "max_degree", "max_hops"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_distance + 3 > np.iinfo(np.int16).max:
            raise ValueError("max_distance is too large for the compact int16 relation schema")
        if self.max_degree + 2 > np.iinfo(np.int16).max:
            raise ValueError("max_degree is too large for the compact int16 relation schema")
        if self.max_hops > np.iinfo(np.int16).max:
            raise ValueError("max_hops is too large for the compact int16 relation schema")
        if self.backend not in RELATION_BACKENDS:
            raise ValueError(f"backend must be one of {RELATION_BACKENDS!r}")
        if self.backend == "numba" and numba is None:
            raise RuntimeError(
                "Graphormer relation backend='numba' requires numba in the specembedding environment; "
                "set backend='python' only for an explicit diagnostic/oracle run"
            )
        current_backend_version = _backend_version(self.backend)
        if backend_version is not None:
            if not isinstance(backend_version, str) or not backend_version:
                raise TypeError("backend_version provenance must be a non-empty string or None")
            if backend_version != current_backend_version:
                raise ValueError(
                    "Graphormer relation backend_version provenance differs from the loaded backend: "
                    f"recorded {backend_version!r}, current {current_backend_version!r}"
                )
        if self.schema_version != RELATION_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported relation schema {self.schema_version!r}; "
                f"expected {RELATION_SCHEMA_VERSION!r}"
            )
        if self.source_fingerprint is not None and not isinstance(self.source_fingerprint, str):
            raise TypeError("source_fingerprint must be a string or None")

    @property
    def distance_overflow(self) -> int:
        return self.max_distance + 1

    @property
    def distance_unreachable(self) -> int:
        return self.max_distance + 2

    @property
    def distance_padding(self) -> int:
        return self.max_distance + 3

    @property
    def degree_overflow(self) -> int:
        return self.max_degree + 1

    @property
    def degree_padding(self) -> int:
        return self.max_degree + 2

    @property
    def path_length_overflow(self) -> int:
        """Reserved code for callers that pad a path-length tensor.

        A prepared graph stores the number of materialized hops (capped at
        ``max_hops``), so a reachable path longer than the budget does not
        use this code.  The full distance relation remains available for that
        distinction.
        """
        return self.max_hops + 1

    @property
    def path_length_unreachable(self) -> int:
        # Zero is also the self-pair value.  The separate distance relation
        # carries the unreachable distinction; no path edges are present in
        # either case.
        return 0

    @property
    def path_length_padding(self) -> int:
        return self.max_hops + 2

    def as_config_dict(self) -> dict[str, Any]:
        """Return only effective relation settings, excluding environment provenance."""
        return {
            "max_distance": self.max_distance,
            "max_degree": self.max_degree,
            "max_hops": self.max_hops,
            "backend": self.backend,
            "source_fingerprint": self.source_fingerprint,
            "schema_version": self.schema_version,
        }

    def as_dict(self) -> dict[str, Any]:
        """Return settings plus derived backend provenance for auditable receipts.

        ``backend_version`` is intentionally not a model/configuration knob.
        It is checked when this mapping is passed back to the constructor, so
        an environment drift fails closed instead of being silently ignored.
        """
        return {
            **self.as_config_dict(),
            "backend_version": _backend_version(self.backend),
        }


def _coerce_settings(settings: GraphormerRelationSettings | Mapping[str, Any] | None) -> GraphormerRelationSettings:
    if settings is None:
        return GraphormerRelationSettings()
    if isinstance(settings, GraphormerRelationSettings):
        return settings
    if not isinstance(settings, Mapping):
        raise TypeError("settings must be GraphormerRelationSettings, a mapping, or None")
    allowed = _RELATION_CONFIG_FIELDS | _RELATION_PROVENANCE_FIELDS
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"Unknown Graphormer relation settings: {sorted(unknown)!r}")
    return GraphormerRelationSettings(**dict(settings))


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Encode a tensor with dtype/shape metadata for a stable content hash."""
    value = tensor.detach().cpu().contiguous()
    header = json.dumps(
        {"dtype": str(value.dtype), "shape": list(value.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return len(header).to_bytes(8, "little") + header + value.numpy().tobytes(order="C")


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    return repr(value)


def _implementation_fingerprint() -> str:
    source = Path(__file__).read_bytes()
    try:
        import rdkit

        rdkit_version = getattr(rdkit, "__version__", "unknown")
    except ImportError:
        rdkit_version = "unavailable"
    digest = hashlib.sha256()
    digest.update(source)
    digest.update(str(rdkit_version).encode("utf-8"))
    digest.update(RELATION_SCHEMA_VERSION.encode("utf-8"))
    return digest.hexdigest()


def _graph_source(data: Data) -> dict[str, Any]:
    """Return original-source provenance, excluding transient augmentation labels."""
    result: dict[str, Any] = {}
    for name in (
        "gr_source_fingerprint",
        "source_fingerprint",
        "original_graph_source",
    ):
        if hasattr(data, name):
            result[name] = _jsonable(getattr(data, name))
    # Some loaders use graph_source for a persistent source path.  The two
    # transient labels below are deliberately ignored so a no-op augmentation
    # can reuse the same relation entry as the canonical graph.
    if not result and hasattr(data, "graph_source"):
        value = _jsonable(getattr(data, "graph_source"))
        if value not in {"canonical", "augmented", "augmentation", "augmented_graph"}:
            result["graph_source"] = value
    if not result:
        result["original_graph_source"] = "unspecified"
    return result


def _augmentation_marker(data: Data) -> Any:
    for name in ("gr_graph_source", "graph_source", "augmentation_source"):
        if hasattr(data, name):
            return _jsonable(getattr(data, name))
    return None


def _stable_ids(data: Data, num_nodes: int) -> tuple[torch.Tensor, bool]:
    names = ("stable_node_ids", "gr_node_ids", "node_ids")
    present = [(name, getattr(data, name)) for name in names if hasattr(data, name)]
    if present:
        first_name, first_value = present[0]
        if not isinstance(first_value, torch.Tensor):
            raise TypeError(f"{first_name} must be a torch.Tensor")
        if first_value.device.type != "cpu":
            raise ValueError(f"{first_name} must be a CPU tensor")
        ids = first_value.detach()
        if ids.ndim != 1 or ids.numel() != num_nodes or ids.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError(f"{first_name} must be an integer tensor with shape [{num_nodes}]")
        if ids.dtype != torch.long:
            ids = ids.to(dtype=torch.long)
        for name, value in present[1:]:
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
                raise ValueError("stable node ID aliases must be CPU tensors")
            if not torch.equal(ids, value.detach().to(dtype=torch.long)):
                raise ValueError("stable node ID aliases disagree")
        if np.unique(ids.numpy()).size != num_nodes:
            raise ValueError("stable node IDs must be unique")
        return ids, True

    marker = _augmentation_marker(data)
    if marker in {"augmented", "augmentation", "augmented_graph"}:
        raise ValueError("augmented graphs must carry stable_node_ids before relation preparation")
    return torch.arange(num_nodes, dtype=torch.long), False


def _validate_graph(data: Data) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    if not isinstance(data, Data):
        raise TypeError("data must be a torch_geometric.data.Data object")
    if not hasattr(data, "x") or not isinstance(data.x, torch.Tensor) or data.x.ndim < 1:
        raise ValueError("data.x must be a tensor with a node dimension")
    num_nodes = int(data.x.shape[0])
    if num_nodes <= 0:
        raise ValueError("relation preparation requires at least one node")
    for name in ("x", "edge_index", "edge_attr"):
        value = getattr(data, name, None)
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            raise ValueError(f"{name} must be a CPU tensor for relation preparation")
    if not hasattr(data, "edge_index") or not isinstance(data.edge_index, torch.Tensor):
        raise ValueError("data.edge_index is required")
    edge_index = data.edge_index.detach()
    if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("edge_index must be an integer tensor with shape [2, E]")
    if edge_index.dtype != torch.long:
        edge_index = edge_index.to(dtype=torch.long)
    edge_count = int(edge_index.shape[1])
    edge_index_np = edge_index.numpy()
    if edge_count and (int(edge_index_np.min()) < 0 or int(edge_index_np.max()) >= num_nodes):
        raise ValueError("edge_index contains a node outside data.x")
    if not hasattr(data, "edge_attr") or not isinstance(data.edge_attr, torch.Tensor):
        raise ValueError("data.edge_attr with three discrete columns is required")
    edge_attr = data.edge_attr.detach()
    if edge_attr.ndim != 2 or edge_attr.shape != (edge_count, 3):
        raise ValueError("edge_attr must have shape [E, 3]")
    if edge_attr.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("edge_attr must be an integer tensor")
    if edge_attr.dtype != torch.long:
        edge_attr = edge_attr.to(dtype=torch.long)
    edge_attr_np = edge_attr.numpy()
    if edge_count and int(edge_attr_np.min()) < 0:
        raise ValueError("edge_attr categories must be non-negative")
    if edge_count and int(edge_attr_np.max()) + 1 > np.iinfo(np.int16).max:
        raise ValueError("edge_attr categories are too large for compact int16 path relations")
    stable_ids, had_explicit_ids = _stable_ids(data, num_nodes)
    if edge_count > 1:
        stable_ids_np = stable_ids.numpy()
        pairs = np.column_stack((stable_ids_np[edge_index_np[0]], stable_ids_np[edge_index_np[1]]))
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        sorted_pairs = pairs[order]
        duplicate = np.all(sorted_pairs[1:] == sorted_pairs[:-1], axis=1)
        if bool(duplicate.any()):
            duplicate_pair = tuple(int(value) for value in sorted_pairs[1:][duplicate][0])
            raise ValueError(f"duplicate directed edge for stable IDs {duplicate_pair!r}")
    return edge_index, edge_attr, stable_ids, data.x.detach(), had_explicit_ids


def _cache_key(
    data: Data,
    settings: GraphormerRelationSettings,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    stable_ids: torch.Tensor,
    x: torch.Tensor,
    implementation_fingerprint: str,
) -> str:
    digest = hashlib.sha256()
    header = {
        "schema": settings.schema_version,
        "implementation": implementation_fingerprint,
        "settings": settings.as_dict(),
        "source": _graph_source(data),
    }
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for tensor in (x, edge_index, edge_attr, stable_ids):
        digest.update(_tensor_bytes(tensor))
    return digest.hexdigest()


@dataclass
class _RelationEntry:
    tensors: dict[str, torch.Tensor]
    nbytes: int


def _clone_relations(tensors: Mapping[str, torch.Tensor], device: torch.device | None = None) -> dict[str, torch.Tensor]:
    return {
        name: value.clone().to(device=device) if device is not None else value.clone()
        for name, value in tensors.items()
    }


def _relation_nbytes(tensors: Mapping[str, torch.Tensor]) -> int:
    return sum(int(value.numel()) * int(value.element_size()) for value in tensors.values())


class GraphormerRelationCache:
    """A byte-bounded in-memory LRU for deterministic graph relations."""

    def __init__(
        self,
        settings: GraphormerRelationSettings | Mapping[str, Any] | None = None,
        max_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        self.settings = _coerce_settings(settings)
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        self.max_bytes = max_bytes
        # Pin the source/RDKit binding when this cache is constructed.  A
        # cache lookup therefore does not reread this module on every graph;
        # a newly constructed cache after a code change receives a new hash.
        self.implementation_fingerprint = _implementation_fingerprint()
        self._entries: OrderedDict[str, _RelationEntry] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.oversized = 0

    @property
    def bytes_used(self) -> int:
        return self._bytes

    @property
    def entries(self) -> int:
        return len(self._entries)

    def stats(self) -> dict[str, int | float]:
        lookups = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "bytes_used": self._bytes,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "oversized": self.oversized,
            "hit_rate": self.hits / lookups if lookups else 0.0,
        }

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0

    def get(self, key: str) -> dict[str, torch.Tensor] | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return _clone_relations(entry.tensors)

    def put(self, key: str, tensors: Mapping[str, torch.Tensor]) -> None:
        # Check the retained payload size before materializing the cache copy.
        # In particular, a zero/small cache must not transiently duplicate one
        # large relation tensor merely to reject it immediately afterward.
        nbytes = _relation_nbytes(tensors)
        if self.max_bytes == 0 or nbytes > self.max_bytes:
            self.oversized += int(nbytes > self.max_bytes)
            return
        frozen = {name: value.detach().cpu().contiguous().clone() for name, value in tensors.items()}
        old = self._entries.pop(key, None)
        if old is not None:
            self._bytes -= old.nbytes
        self._entries[key] = _RelationEntry(frozen, nbytes)
        self._bytes += nbytes
        while self._bytes > self.max_bytes and self._entries:
            _, evicted = self._entries.popitem(last=False)
            self._bytes -= evicted.nbytes
            self.evictions += 1

    def __len__(self) -> int:
        return len(self._entries)


def _build_relations_python(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    stable_ids: torch.Tensor,
    settings: GraphormerRelationSettings,
) -> dict[str, torch.Tensor]:
    """Build all relations using CPU arrays and one BFS per source node.

    The previous implementation assembled one Python list of Torch values for
    every ordered node pair.  This routine keeps graph topology in compact
    NumPy arrays, reuses BFS work buffers, and writes the output tensors into
    preallocated ``int16`` arrays.  A path still requires a short predecessor
    walk, but it no longer performs per-hop tensor indexing or constructs a
    nested tensor from Python lists at the end.
    """
    num_nodes = int(stable_ids.numel())
    edge_index_np = edge_index.numpy()
    edge_attr_np = edge_attr.numpy()
    stable_ids_np = stable_ids.numpy()
    sources = edge_index_np[0]
    targets = edge_index_np[1]

    incoming = np.bincount(targets, minlength=num_nodes).astype(np.int64, copy=False)
    outgoing = np.bincount(sources, minlength=num_nodes).astype(np.int64, copy=False)
    incoming = np.minimum(incoming, settings.degree_overflow).astype(np.int16, copy=False)
    outgoing = np.minimum(outgoing, settings.degree_overflow).astype(np.int16, copy=False)

    adjacency: list[list[tuple[int, int, int]]] = [[] for _ in range(num_nodes)]
    for edge_number in range(int(edge_index_np.shape[1])):
        source = int(sources[edge_number])
        target = int(targets[edge_number])
        adjacency[source].append((int(stable_ids_np[target]), target, edge_number))
    for neighbors in adjacency:
        neighbors.sort(key=lambda item: item[0])

    pair_count = num_nodes * num_nodes
    distances = np.empty(pair_count, dtype=np.int16)
    path_lengths = np.zeros(pair_count, dtype=np.int16)
    path_rows = np.zeros((pair_count, settings.max_hops, 3), dtype=np.int16)
    distance_work = np.empty(num_nodes, dtype=np.int32)
    parent_node = np.empty(num_nodes, dtype=np.int32)
    parent_edge = np.empty(num_nodes, dtype=np.int32)
    queue = np.empty(num_nodes, dtype=np.int32)
    # ``all_path_edges[target, hop]`` is filled in source->target order by
    # vectorized predecessor walks below.  The temporary is only N*N int32;
    # the retained relation itself remains int16.
    all_path_edges = np.empty((num_nodes, num_nodes), dtype=np.int32)
    target_nodes = np.arange(num_nodes, dtype=np.int32)

    for source in range(num_nodes):
        distance_work.fill(-1)
        parent_node.fill(-1)
        parent_edge.fill(-1)
        distance_work[source] = 0
        queue[0] = source
        queue_head = 0
        queue_tail = 1
        while queue_head < queue_tail:
            current = int(queue[queue_head])
            queue_head += 1
            for _, target, edge_number in adjacency[current]:
                if distance_work[target] != -1:
                    continue
                distance_work[target] = distance_work[current] + 1
                parent_node[target] = current
                parent_edge[target] = edge_number
                queue[queue_tail] = target
                queue_tail += 1

        # Walk every predecessor chain together.  At iteration ``step``, the
        # current node for each target is exactly ``step`` hops closer to the
        # source, so its parent edge lands at the distance-indexed position.
        # This preserves the complete path prefix needed when max_hops is
        # smaller than the true distance without a Python loop per pair.
        all_path_edges.fill(-1)
        current = target_nodes.copy()
        for _ in range(max(num_nodes - 1, 1)):
            current_distance = distance_work[current]
            valid = current_distance > 0
            if not bool(valid.any()):
                break
            target_indices = target_nodes[valid]
            current_indices = current[valid]
            all_path_edges[target_indices, current_distance[valid] - 1] = parent_edge[current_indices]
            current[valid] = parent_node[current_indices]

        start = source * num_nodes
        stop = start + num_nodes
        distance_codes = np.where(
            distance_work < 0,
            settings.distance_unreachable,
            np.minimum(distance_work, settings.distance_overflow),
        ).astype(np.int16, copy=False)
        distances[start:stop] = distance_codes
        path_lengths[start:stop] = np.where(
            distance_work > 0,
            np.minimum(distance_work, settings.max_hops),
            0,
        ).astype(np.int16, copy=False)

        retained_width = min(settings.max_hops, num_nodes)
        retained_indices = all_path_edges[:, :retained_width]
        valid_path = retained_indices >= 0
        if edge_attr_np.shape[0]:
            safe_indices = np.where(valid_path, retained_indices, 0)
            encoded = (edge_attr_np[safe_indices] + 1).astype(np.int16, copy=False)
            encoded[~valid_path] = 0
        else:
            encoded = np.zeros((num_nodes, retained_width, 3), dtype=np.int16)
        path_rows[start:stop, :retained_width] = encoded

    return {
        "gr_node_ids": torch.from_numpy(stable_ids_np.copy()),
        "gr_in_degree": torch.from_numpy(incoming.copy()),
        "gr_out_degree": torch.from_numpy(outgoing.copy()),
        # The explicit views above are useful to callers that consume the
        # two directions separately.  The packed view is kept for the A33
        # encoder and remains a normal dim-0 PyG batch field.
        "gr_degree": torch.from_numpy(np.stack((incoming, outgoing), axis=-1)),
        "gr_distance": torch.from_numpy(distances),
        "gr_path_edges": torch.from_numpy(path_rows),
        "gr_path_length": torch.from_numpy(path_lengths),
    }


def _build_relations_numba(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    stable_ids: torch.Tensor,
    settings: GraphormerRelationSettings,
) -> dict[str, torch.Tensor]:
    """Run the same relation algorithm in the explicitly selected Numba backend."""
    if numba is None:
        raise RuntimeError("Graphormer relation backend='numba' requires numba")
    num_nodes = int(stable_ids.numel())
    edge_index_np = edge_index.numpy()
    edge_attr_np = edge_attr.numpy()
    stable_ids_np = stable_ids.numpy()
    edge_count = int(edge_index_np.shape[1])
    sources = edge_index_np[0]
    targets = edge_index_np[1]

    if edge_count:
        edge_numbers = np.arange(edge_count, dtype=np.int64)
        order = np.lexsort((edge_numbers, targets, stable_ids_np[targets], sources))
        sorted_sources = sources[order]
        sorted_targets = targets[order].astype(np.int64, copy=False)
        sorted_edges = order.astype(np.int64, copy=False)
        counts = np.bincount(sorted_sources, minlength=num_nodes)
    else:
        sorted_targets = np.empty(0, dtype=np.int64)
        sorted_edges = np.empty(0, dtype=np.int64)
        counts = np.zeros(num_nodes, dtype=np.int64)
    indptr = np.empty(num_nodes + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])

    incoming = np.bincount(targets, minlength=num_nodes).astype(np.int64, copy=False)
    outgoing = np.bincount(sources, minlength=num_nodes).astype(np.int64, copy=False)
    incoming = np.minimum(incoming, settings.degree_overflow).astype(np.int16, copy=False)
    outgoing = np.minimum(outgoing, settings.degree_overflow).astype(np.int16, copy=False)
    distances, path_lengths, path_edges = _numba_relation_kernel(
        indptr,
        sorted_targets,
        sorted_edges,
        edge_attr_np,
        num_nodes,
        settings.max_distance,
        settings.max_hops,
        settings.distance_overflow,
        settings.distance_unreachable,
    )
    return {
        "gr_node_ids": torch.from_numpy(stable_ids_np.copy()),
        "gr_in_degree": torch.from_numpy(incoming.copy()),
        "gr_out_degree": torch.from_numpy(outgoing.copy()),
        "gr_degree": torch.from_numpy(np.stack((incoming, outgoing), axis=-1)),
        "gr_distance": torch.from_numpy(distances),
        "gr_path_edges": torch.from_numpy(path_edges),
        "gr_path_length": torch.from_numpy(path_lengths),
    }


def _build_relations(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    stable_ids: torch.Tensor,
    settings: GraphormerRelationSettings,
) -> dict[str, torch.Tensor]:
    if settings.backend == "numba":
        return _build_relations_numba(edge_index, edge_attr, stable_ids, settings)
    if settings.backend == "python":
        return _build_relations_python(edge_index, edge_attr, stable_ids, settings)
    raise ValueError(f"Unsupported relation backend {settings.backend!r}")


def prepare_graph(
    data: Data,
    cache: GraphormerRelationCache | None = None,
    settings: GraphormerRelationSettings | Mapping[str, Any] | None = None,
) -> Data:
    """Clone ``data`` and attach deterministic Graphormer relation fields.

    If ``cache`` is supplied its settings must exactly match ``settings`` (or,
    when settings is omitted, the cache's settings).  The original input is
    not modified.  The returned relation tensors are moved to the input
    graph's feature device while the cache itself retains CPU copies.
    """
    if settings is None and cache is not None:
        normalized = cache.settings
    else:
        normalized = _coerce_settings(settings)
    if cache is not None and cache.settings != normalized:
        raise ValueError("Graphormer relation cache settings do not match request")

    edge_index, edge_attr, stable_ids, x, _ = _validate_graph(data)
    key = None
    if cache is not None:
        key = _cache_key(
            data,
            normalized,
            edge_index,
            edge_attr,
            stable_ids,
            x,
            cache.implementation_fingerprint,
        )
        relations = cache.get(key)
    else:
        relations = None
    if relations is None:
        relations = _build_relations(edge_index, edge_attr, stable_ids, normalized)
        if cache is not None and key is not None:
            cache.put(key, relations)

    result = data.clone()
    device = data.x.device if isinstance(data.x, torch.Tensor) else None
    for name, value in _clone_relations(relations, device=device).items():
        setattr(result, name, value)
    return result


__all__ = [
    "DEFAULT_CACHE_BYTES",
    "GraphormerRelationCache",
    "GraphormerRelationSettings",
    "RELATION_SCHEMA_VERSION",
    "prepare_graph",
]
