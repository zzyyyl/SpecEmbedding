import copy

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from SpecEmbedding.config import load_config
from SpecEmbedding.data.datasets_align import AlignGraphDataset
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset
from SpecEmbedding.data.graph_utils import smiles_to_graph
from SpecEmbedding.models_align import GINEEncoder
from SpecEmbedding.utils.graph_augmentation import sample_edge_mask


def _augmentation(*, mode=None, node_drop_rate=0.0, edge_mask_rate=0.5):
    result = {
        "prob": 1.0,
        "removal_max": 0.0,
        "removal_intensity": 0.0,
        "rate_intensity": 0.0,
        "node_drop_rate": node_drop_rate,
        "edge_mask_rate": edge_mask_rate,
    }
    if mode is not None:
        result["edge_mask_mode"] = mode
    return result


def _dataset(config):
    sequence = {
        "mz": np.array([100.0, 20.0], dtype=np.float32),
        "intensity": np.array([1.0, 0.5], dtype=np.float32),
        "mask": np.array([False, False]),
        "smiles": "CCO",
    }
    return AlignGraphDataset(
        data={"target": [sequence]},
        keys=["target"],
        n_views=1,
        is_augment=True,
        full_spectra=True,
        graph_policy="rdkit_sanitized",
        augment_config=config,
    )


def _assert_reciprocal_edge_features(graph):
    rows = {}
    for row, (source, target) in enumerate(graph.edge_index.t().tolist()):
        rows[(source, target)] = None if graph.edge_attr is None else graph.edge_attr[row].clone()
    for (source, target), features in rows.items():
        assert (target, source) in rows
        reverse = rows[(target, source)]
        if features is None:
            assert reverse is None
        else:
            torch.testing.assert_close(features, reverse)


def _permuted_graph():
    # The three reciprocal pairs are deliberately interleaved and reversed.
    edge_index = torch.tensor([[2, 1, 3, 2, 0, 1], [3, 0, 2, 1, 1, 2]], dtype=torch.long)
    edge_attr = torch.tensor([[30, 1], [10, 1], [30, 1], [20, 0], [10, 1], [20, 0]], dtype=torch.long)
    return Data(x=torch.arange(24, dtype=torch.long).view(4, 6), edge_index=edge_index, edge_attr=edge_attr)


def _historical_legacy_aug(graph, *, node_drop_rate, edge_mask_rate):
    """Independent oracle copied from the pre-A30 augmentation formula."""
    augmented = graph.clone()
    if node_drop_rate > 0:
        num_nodes = augmented.x.size(0)
        if num_nodes > 1:
            node_mask = torch.rand(num_nodes) < (1 - node_drop_rate)
            if not node_mask.any():
                node_mask[np.random.randint(0, num_nodes)] = True
            augmented.x = augmented.x[node_mask]
            if hasattr(augmented, "node_mass"):
                augmented.node_mass = augmented.node_mass[node_mask]
            assoc = torch.full((num_nodes,), -1, dtype=torch.long)
            assoc[node_mask] = torch.arange(node_mask.sum())
            row, col = augmented.edge_index
            edge_keep = node_mask[row] & node_mask[col]
            augmented.edge_index = assoc[augmented.edge_index[:, edge_keep]]
            if augmented.edge_attr is not None:
                augmented.edge_attr = augmented.edge_attr[edge_keep]
    if edge_mask_rate > 0 and augmented.edge_index.size(1) > 0:
        edge_keep = torch.rand(augmented.edge_index.size(1)) < (1 - edge_mask_rate)
        augmented.edge_index = augmented.edge_index[:, edge_keep]
        if augmented.edge_attr is not None:
            augmented.edge_attr = augmented.edge_attr[edge_keep]
    return augmented


def _assert_numpy_rng_equal(left, right):
    assert left[0] == right[0] and left[2:] == right[2:]
    assert np.array_equal(left[1], right[1])


def _pair_mask_oracle(edge_index, draws, edge_mask_rate):
    keys = sorted({tuple(sorted((int(source), int(target)))) for source, target in edge_index.t().tolist()})
    decisions = {key: bool(draws[index] < 1 - edge_mask_rate) for index, key in enumerate(keys)}
    return torch.tensor(
        [decisions[tuple(sorted((int(source), int(target))))]
         for source, target in edge_index.t().tolist()],
        dtype=torch.bool,
    )


def test_missing_edge_mask_mode_matches_historical_formula_and_rng():
    graph = smiles_to_graph("CCO", graph_policy="rdkit_sanitized")
    config = _augmentation(mode=None, node_drop_rate=0.5, edge_mask_rate=0.5)
    dataset = _dataset(config)
    seed = 417

    torch.manual_seed(seed)
    np.random.seed(seed)
    expected = _historical_legacy_aug(graph, node_drop_rate=0.5, edge_mask_rate=0.5)
    expected_torch_rng = torch.get_rng_state()
    expected_numpy_rng = np.random.get_state()
    torch.manual_seed(seed)
    np.random.seed(seed)
    actual = dataset.aug_mol(graph)
    actual_torch_rng = torch.get_rng_state()
    actual_numpy_rng = np.random.get_state()

    assert torch.equal(expected.x, actual.x)
    assert torch.equal(expected.edge_index, actual.edge_index)
    assert torch.equal(expected.edge_attr, actual.edge_attr)
    assert torch.equal(expected_torch_rng, actual_torch_rng)
    _assert_numpy_rng_equal(expected_numpy_rng, actual_numpy_rng)


def test_explicit_independent_rows_still_matches_historical_formula():
    graph = smiles_to_graph("CCO", graph_policy="rdkit_sanitized")
    dataset = _dataset(_augmentation(mode="independent_rows", node_drop_rate=0.5, edge_mask_rate=0.5))
    seed = 417
    torch.manual_seed(seed)
    np.random.seed(seed)
    expected = _historical_legacy_aug(graph, node_drop_rate=0.5, edge_mask_rate=0.5)
    torch.manual_seed(seed)
    np.random.seed(seed)
    actual = dataset.aug_mol(graph)
    assert torch.equal(expected.x, actual.x)
    assert torch.equal(expected.edge_index, actual.edge_index)
    assert torch.equal(expected.edge_attr, actual.edge_attr)


def test_bond_pairs_follow_fixed_per_bond_decision_oracle_after_row_permutation():
    graph = _permuted_graph()
    edge_mask_rate = 0.5
    seed = 7
    torch.manual_seed(seed)
    draws = torch.rand(graph.edge_index.size(1))
    expected_mask = _pair_mask_oracle(graph.edge_index, draws, edge_mask_rate)

    torch.manual_seed(seed)
    actual_mask = sample_edge_mask(graph.edge_index, graph.edge_attr, edge_mask_rate, "bond_pairs")
    assert torch.equal(actual_mask, expected_mask)

    dataset = _dataset(_augmentation(mode="bond_pairs", edge_mask_rate=edge_mask_rate))
    torch.manual_seed(seed)
    augmented = dataset.aug_mol(graph)
    assert torch.equal(augmented.edge_index, graph.edge_index[:, expected_mask])
    assert torch.equal(augmented.edge_attr, graph.edge_attr[expected_mask])
    _assert_reciprocal_edge_features(augmented)
    assert graph.edge_index.shape == (2, 6)
    assert graph.edge_attr.shape == (6, 2)


def test_node_filter_runs_before_pair_validation_and_preserves_reciprocity():
    dataset = _dataset(_augmentation(mode="bond_pairs", node_drop_rate=0.5))
    graph = _permuted_graph()
    original = copy.deepcopy(graph)
    torch.manual_seed(13)
    augmented = dataset.aug_mol(graph)
    _assert_reciprocal_edge_features(augmented)
    assert torch.equal(graph.x, original.x)
    assert torch.equal(graph.edge_index, original.edge_index)
    assert torch.equal(graph.edge_attr, original.edge_attr)


@pytest.mark.parametrize(
    "edge_index,edge_attr",
    [
        (torch.tensor([[0], [1]], dtype=torch.long), torch.tensor([[1, 0, 0]], dtype=torch.long)),
        (torch.tensor([[0, 0], [1, 1]], dtype=torch.long), torch.tensor([[1, 0, 0], [1, 0, 0]])),
        (torch.tensor([[0, 1], [1, 0]], dtype=torch.long), torch.tensor([[1, 0, 0], [2, 0, 0]])),
    ],
)
def test_bond_pair_mode_rejects_missing_duplicate_or_inconsistent_rows(edge_index, edge_attr):
    dataset = _dataset(_augmentation(mode="bond_pairs"))
    graph = Data(x=torch.zeros(2, 6, dtype=torch.long), edge_index=edge_index, edge_attr=edge_attr)
    with pytest.raises(ValueError, match="bond-pair"):
        dataset.aug_mol(graph)


def test_unknown_edge_mask_mode_is_rejected_when_dataset_is_built():
    with pytest.raises(ValueError, match="edge_mask_mode"):
        _dataset(_augmentation(mode="unknown"))


def test_unknown_edge_mask_mode_is_rejected_when_config_is_loaded(tmp_path):
    path = tmp_path / "unknown_mode.yaml"
    path.write_text("storage:\n  root: null\naugmentation:\n  edge_mask_mode: unknown\n")
    with pytest.raises(ValueError, match="edge_mask_mode"):
        load_config(path)


@pytest.mark.parametrize("mode", [None, "independent_rows", "bond_pairs"])
def test_zero_edge_mask_rate_consumes_no_torch_random_values(mode):
    graph = smiles_to_graph("CCO", graph_policy="rdkit_sanitized")
    dataset = _dataset(_augmentation(mode=mode, edge_mask_rate=0.0))
    torch.manual_seed(123)
    before = torch.get_rng_state()
    dataset.aug_mol(graph)
    after = torch.get_rng_state()
    assert torch.equal(before, after)


def test_empty_edges_single_node_and_full_edge_drop_are_safe_for_gine_forward():
    dataset = _dataset(_augmentation(mode="bond_pairs", edge_mask_rate=1.0))
    graph = smiles_to_graph("CCO", graph_policy="rdkit_sanitized")
    torch.manual_seed(3)
    augmented = dataset.aug_mol(graph)
    assert augmented.edge_index.shape == (2, 0)
    assert augmented.edge_attr.shape == (0, 3)

    single = smiles_to_graph("C", graph_policy="rdkit_sanitized")
    single_augmented = dataset.aug_mol(single)
    assert single_augmented.x.shape[0] == 1
    assert single_augmented.edge_index.shape == (2, 0)
    batch = Batch.from_data_list([augmented, single_augmented])
    model = GINEEncoder(emb_dim=8, n_layers=2, dropout_rate=0.0, size_feature_dim=4)
    output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.graph_size_features)
    assert output.shape == (2, 8) and torch.isfinite(output).all()


def test_candidate_positive_and_negative_paths_use_the_same_pair_mode(monkeypatch):
    from tests.test_candidate_alignment import candidate_dataset

    source = candidate_dataset(monkeypatch, augment=False)
    base = AlignGraphDataset(
        data=copy.deepcopy(source.base._data),
        keys=source.base._keys,
        n_views=1,
        is_augment=True,
        full_spectra=True,
        graph_policy="rdkit_sanitized",
        graph_cache_size=2,
        augment_config=_augmentation(mode="bond_pairs"),
    )
    candidate = CandidateAlignDataset(
        base,
        source.candidates,
        dataset_manifest_sha256="a" * 64,
        negative_count=16,
        seed=42,
        graph_cache_size=1,
    )
    candidate.set_epoch(1)
    original = copy.deepcopy(candidate._graph(4))
    example = candidate[1]

    _assert_reciprocal_edge_features(example.anchor[3][0])
    for graph in example.negative_graphs:
        _assert_reciprocal_edge_features(graph)
    cached = candidate._graph(4)
    assert torch.equal(cached.edge_index, original.edge_index)
    assert torch.equal(cached.edge_attr, original.edge_attr)
