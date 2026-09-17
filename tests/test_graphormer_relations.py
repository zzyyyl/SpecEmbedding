from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

import SpecEmbedding.utils.graphormer_relations as relation_module
from SpecEmbedding.utils.graphormer_relations import (
    GraphormerRelationCache,
    GraphormerRelationSettings,
    prepare_graph,
)


def _graph(
    *,
    node_count: int,
    edges: list[tuple[int, int]],
    stable_ids: list[int] | None = None,
    edge_values: list[list[int]] | None = None,
    source: str | None = None,
) -> Data:
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    if not edges:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    if edge_values is None:
        edge_values = [[0, 0, 0] for _ in edges]
    edge_attr = torch.tensor(edge_values, dtype=torch.long).reshape(len(edges), 3)
    graph = Data(
        x=torch.arange(node_count * 2, dtype=torch.long).reshape(node_count, 2),
        edge_index=edge_index,
        edge_attr=edge_attr,
    )
    if stable_ids is not None:
        graph.stable_node_ids = torch.tensor(stable_ids, dtype=torch.long)
    if source is not None:
        graph.gr_graph_source = source
    return graph


def test_directed_bfs_degree_and_bond_path_encoding() -> None:
    graph = _graph(
        node_count=3,
        edges=[(0, 1), (1, 2), (0, 2)],
        edge_values=[[0, 1, 0], [3, 0, 1], [2, 1, 1]],
    )
    result = prepare_graph(graph)

    assert result.gr_node_ids.tolist() == [0, 1, 2]
    assert result.gr_in_degree.tolist() == [0, 1, 2]
    assert result.gr_out_degree.tolist() == [2, 1, 0]
    assert result.gr_degree.tolist() == [[0, 2], [1, 1], [2, 0]]
    assert result.gr_distance.dtype == torch.int16
    assert result.gr_path_edges.dtype == torch.int16
    assert result.gr_path_length.dtype == torch.int16
    distance = result.gr_distance.reshape(3, 3)
    assert distance.tolist() == [[0, 1, 1], [130, 0, 1], [130, 130, 0]]
    assert result.gr_path_length.reshape(3, 3).tolist() == [
        [0, 1, 1], [0, 0, 1], [0, 0, 0]
    ]
    paths = result.gr_path_edges.reshape(3, 3, 10, 3)
    assert paths[0, 1, 0].tolist() == [1, 2, 1]
    # The direct edge wins over the two-hop route.
    assert paths[0, 2, 0].tolist() == [3, 2, 2]
    assert paths[0, 2, 1].tolist() == [0, 0, 0]
    assert torch.equal(graph.edge_index, torch.tensor([[0, 1, 0], [1, 2, 2]]))
    assert not hasattr(graph, "gr_distance")


def test_equal_shortest_paths_use_stable_neighbor_order() -> None:
    # Local rows intentionally put the stable-id-30 route before stable-id-10.
    graph = _graph(
        node_count=4,
        edges=[(0, 2), (2, 3), (0, 1), (1, 3)],
        stable_ids=[20, 10, 30, 40],
        edge_values=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
    )
    result = prepare_graph(graph)
    paths = result.gr_path_edges.reshape(4, 4, 10, 3)
    # Stable node 20 -> stable node 10 -> stable node 40 is selected.
    assert paths[0, 3, 0].tolist() == [3, 1, 1]
    assert paths[0, 3, 1].tolist() == [4, 1, 1]


def test_singleton_isolated_and_disconnected_graphs() -> None:
    singleton = prepare_graph(_graph(node_count=1, edges=[]))
    assert singleton.gr_distance.tolist() == [0]
    assert singleton.gr_path_length.tolist() == [0]
    assert singleton.gr_path_edges.shape == (1, 10, 3)
    assert singleton.gr_in_degree.tolist() == [0]

    disconnected = prepare_graph(_graph(node_count=2, edges=[]))
    assert disconnected.gr_distance.reshape(2, 2).tolist() == [[0, 130], [130, 0]]
    assert disconnected.gr_path_length.reshape(2, 2).tolist() == [
        [0, 0], [0, 0]
    ]
    assert torch.count_nonzero(disconnected.gr_path_edges) == 0


def test_distance_and_degree_overflow_buckets() -> None:
    settings = GraphormerRelationSettings(max_distance=1, max_degree=1, max_hops=2)
    graph = _graph(node_count=4, edges=[(0, 1), (0, 2), (2, 3)])
    result = prepare_graph(graph, settings=settings)
    assert result.gr_out_degree.tolist() == [settings.degree_overflow, 0, 1, 0]
    assert result.gr_distance.reshape(4, 4)[0].tolist() == [0, 1, 1, settings.distance_overflow]
    # The first two rows of a longer path are retained while distance is overflow.
    path = result.gr_path_edges.reshape(4, 4, 2, 3)[0, 3]
    assert path.tolist() == [[1, 1, 1], [1, 1, 1]]
    assert result.gr_path_length.reshape(4, 4)[0, 3].item() == settings.max_hops


def test_settings_receipt_roundtrip_separates_config_from_backend_provenance() -> None:
    settings = GraphormerRelationSettings(
        max_distance=4,
        max_degree=3,
        max_hops=2,
        backend="python",
        source_fingerprint="a" * 64,
    )
    receipt = settings.as_dict()

    assert receipt["backend_version"] == "builtin"
    assert set(settings.as_config_dict()) == {
        "max_distance", "max_degree", "max_hops", "backend", "source_fingerprint", "schema_version",
    }
    assert "backend_version" not in settings.as_config_dict()
    assert GraphormerRelationSettings(**receipt) == settings
    assert relation_module._coerce_settings(receipt) == settings

    with pytest.raises(ValueError, match="backend_version provenance"):
        GraphormerRelationSettings(**{**receipt, "backend_version": "stale"})
    with pytest.raises(ValueError, match="backend_version provenance"):
        relation_module._coerce_settings({**receipt, "backend_version": "stale"})


def test_settings_reject_backend_provenance_drift_after_environment_change(monkeypatch) -> None:
    settings = GraphormerRelationSettings(backend="python")
    receipt = settings.as_dict()
    monkeypatch.setattr(relation_module, "_backend_version", lambda backend: "changed")

    with pytest.raises(ValueError, match="backend_version provenance"):
        GraphormerRelationSettings(**receipt)


def test_numba_backend_matches_independent_python_oracle() -> None:
    graph = _graph(
        node_count=7,
        edges=[(0, 2), (2, 4), (0, 1), (1, 4), (4, 5), (5, 6), (6, 4)],
        stable_ids=[40, 5, 30, 20, 10, 60, 50],
        edge_values=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
    )
    common = {"max_distance": 4, "max_degree": 2, "max_hops": 3}
    compiled = prepare_graph(graph, settings=GraphormerRelationSettings(**common, backend="numba"))
    oracle = prepare_graph(graph, settings=GraphormerRelationSettings(**common, backend="python"))
    for name in ("gr_node_ids", "gr_in_degree", "gr_out_degree", "gr_degree", "gr_distance", "gr_path_edges", "gr_path_length"):
        assert torch.equal(getattr(compiled, name), getattr(oracle, name)), name


def test_large_309_graph_keeps_compact_shapes_and_buckets() -> None:
    node_count = 309
    forward_edges = [(index, index + 1) for index in range(node_count - 1)]
    edges = forward_edges + [(target, source) for source, target in forward_edges]
    result = prepare_graph(_graph(node_count=node_count, edges=edges))
    assert result.gr_distance.shape == (node_count * node_count,)
    assert result.gr_path_edges.shape == (node_count * node_count, 10, 3)
    assert result.gr_distance.reshape(node_count, node_count)[0, -1].item() == 129
    assert result.gr_path_length.reshape(node_count, node_count)[0, -1].item() == 10
    assert result.gr_path_edges.dtype == torch.int16


def test_duplicate_ids_and_directed_edges_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        prepare_graph(_graph(node_count=2, edges=[(0, 1)], stable_ids=[5, 5]))
    with pytest.raises(ValueError, match="duplicate directed edge"):
        prepare_graph(_graph(node_count=2, edges=[(0, 1), (0, 1)]))
    with pytest.raises(ValueError, match="augmented graphs"):
        prepare_graph(_graph(node_count=2, edges=[(0, 1)], source="augmented"))


def test_reordering_nodes_preserves_stable_pair_relations() -> None:
    original = _graph(
        node_count=3,
        edges=[(0, 1), (1, 2), (0, 2)],
        stable_ids=[20, 10, 30],
        edge_values=[[0, 0, 0], [1, 0, 0], [2, 0, 0]],
    )
    permutation = [2, 0, 1]
    inverse = {old: new for new, old in enumerate(permutation)}
    reordered_edges = [(inverse[source], inverse[target]) for source, target in [(0, 1), (1, 2), (0, 2)]]
    reordered = _graph(
        node_count=3,
        edges=reordered_edges,
        stable_ids=[original.stable_node_ids[index].item() for index in permutation],
        edge_values=[[0, 0, 0], [1, 0, 0], [2, 0, 0]],
    )
    reordered.x = original.x[permutation]
    left = prepare_graph(original)
    right = prepare_graph(reordered)

    def pair_map(value: torch.Tensor) -> dict[tuple[int, int], int]:
        ids = value.gr_node_ids.tolist()
        matrix = value.gr_distance.reshape(3, 3)
        return {(ids[i], ids[j]): int(matrix[i, j]) for i in range(3) for j in range(3)}

    assert pair_map(left) == pair_map(right)


def test_cache_is_bounded_and_does_not_consume_rng() -> None:
    graph = _graph(node_count=3, edges=[(0, 1), (1, 2)])
    cache = GraphormerRelationCache(max_bytes=10_000)
    torch.manual_seed(77)
    np.random.seed(77)
    torch_state = torch.random.get_rng_state()
    np_state = copy.deepcopy(np.random.get_state())
    first = prepare_graph(graph, cache=cache)
    assert cache.stats()["misses"] == 1
    after_miss_torch = torch.random.get_rng_state()
    after_miss_numpy = np.random.get_state()
    second = prepare_graph(graph, cache=cache)
    assert cache.stats()["hits"] == 1
    assert torch.equal(torch_state, after_miss_torch)
    assert np.array_equal(np_state[1], after_miss_numpy[1])
    assert torch.equal(first.gr_distance, second.gr_distance)
    assert first is not second

    tiny = GraphormerRelationCache(max_bytes=1)
    prepare_graph(graph, cache=tiny)
    assert tiny.entries == 0
    assert tiny.stats()["oversized"] == 1


def test_cache_reuses_same_graph_across_transient_augmentation_labels() -> None:
    graph = _graph(node_count=2, edges=[(0, 1)], source="canonical")
    augmented = graph.clone()
    augmented.gr_graph_source = "augmented"
    augmented.stable_node_ids = torch.tensor([0, 1], dtype=torch.long)
    cache = GraphormerRelationCache()
    prepare_graph(graph, cache=cache)
    prepare_graph(augmented, cache=cache)
    assert cache.stats()["misses"] == 1
    assert cache.stats()["hits"] == 1
    source_variant = graph.clone()
    source_variant.original_graph_source = "different-source"
    prepare_graph(source_variant, cache=cache)
    assert cache.stats()["misses"] == 2
    with pytest.raises(ValueError, match="settings"):
        prepare_graph(graph, cache=cache, settings=GraphormerRelationSettings(max_hops=2))


def test_cache_implementation_binding_invalidates_existing_entries(monkeypatch) -> None:
    graph = _graph(node_count=2, edges=[(0, 1)])
    cache = GraphormerRelationCache()
    prepare_graph(graph, cache=cache)
    assert cache.stats()["hits"] == 0 and cache.stats()["misses"] == 1
    old_fingerprint = cache.implementation_fingerprint
    monkeypatch.setattr(relation_module, "_implementation_fingerprint", lambda: "changed-source")
    replacement = GraphormerRelationCache()
    assert replacement.implementation_fingerprint != old_fingerprint
    cache.implementation_fingerprint = replacement.implementation_fingerprint
    prepare_graph(graph, cache=cache)
    assert cache.stats()["misses"] == 2


def test_pyg_batch_concatenates_relation_fields_without_index_increment() -> None:
    first = prepare_graph(_graph(node_count=2, edges=[(0, 1)], stable_ids=[100, 101]))
    second = prepare_graph(_graph(node_count=1, edges=[], stable_ids=[200]))
    batch = Batch.from_data_list([first, second])
    assert batch.gr_node_ids.tolist() == [100, 101, 200]
    assert batch.gr_in_degree.tolist() == [0, 1, 0]
    assert batch.gr_degree.tolist() == [[0, 1], [1, 0], [0, 0]]
    assert batch.gr_distance.numel() == 2 * 2 + 1
    assert batch.gr_path_edges.shape == (5, 10, 3)
    assert batch.gr_path_length.numel() == 5
    assert batch.edge_index.tolist() == [[0], [1]]
    assert batch.ptr.tolist() == [0, 2, 3]


@pytest.mark.parametrize(
    "graph, message",
    [
        (_graph(node_count=0, edges=[]), "at least one node"),
        (Data(x=torch.zeros((1, 1), dtype=torch.long), edge_index=torch.zeros((2, 1), dtype=torch.long), edge_attr=torch.zeros((1, 2), dtype=torch.long)), "shape"),
    ],
)
def test_invalid_graph_inputs_fail_early(graph: Data, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        prepare_graph(graph)


def test_settings_mapping_rejects_unknown_fields_including_provenance_typos() -> None:
    with pytest.raises(ValueError, match="Unknown Graphormer relation settings"):
        relation_module._coerce_settings({"backend_verison": "builtin"})
