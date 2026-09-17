"""CPU synthetic coverage for the isolated A33 Graphormer molecular tower."""

import copy

import pytest
import torch
from torch_geometric.data import Batch, Data

from SpecEmbedding.data.graph_utils import ATOM_FEATURES, BOND_FEATURES
from SpecEmbedding.models_align import GINEEncoder
from SpecEmbedding.models_graphormer import (
    DISTANCE_PADDING,
    DISTANCE_UNREACHABLE,
    GraphormerAlignmentModel,
    GraphormerEncoder,
)


def _relations(node_count, *, directed=False):
    distance = torch.full((node_count, node_count), DISTANCE_UNREACHABLE, dtype=torch.long)
    distance.fill_diagonal_(0)
    path = torch.zeros((node_count, node_count, 3, len(BOND_FEATURES)), dtype=torch.long)
    length = torch.zeros((node_count, node_count), dtype=torch.long)
    degree = torch.zeros((node_count, 2), dtype=torch.long)
    node_ids = torch.arange(node_count, dtype=torch.long)
    if node_count > 1:
        # An intentionally directed relation tests that the model consumes the
        # prepared directed shortest-path tensor without symmetrizing it.
        edges = [(0, 1)] if directed else [(0, 1), (1, 0)]
        for source, target in edges:
            distance[source, target] = 1
            length[source, target] = 1
            path[source, target, 0] = torch.tensor([1, 1, 1])
            degree[source, 1] += 1
            degree[target, 0] += 1
    # The remainder is a real padded hop/path row.  It must not contribute to
    # either the distance or path bias.
    path[:, :, 1:] = 0
    return node_ids, torch.tensor([node_count]), degree, distance.reshape(-1), path.reshape(-1, 3, len(BOND_FEATURES)), length.reshape(-1)


def _graph(node_count, *, directed=False, atom_offset=0):
    x = torch.zeros((node_count, len(ATOM_FEATURES)), dtype=torch.long)
    x[:, 0] = atom_offset % len(ATOM_FEATURES["symbol"])
    if node_count > 1:
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_attr = torch.tensor([[0, 0, 0], [0, 0, 0]], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(BOND_FEATURES)), dtype=torch.long)
    node_ids, counts, degree, distance, path, length = _relations(node_count, directed=directed)
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        graph_size_features=torch.tensor([float(node_count), 0.0]),
        gr_node_ids=node_ids,
        gr_num_nodes=counts,
        gr_degree=degree,
        gr_distance=distance,
        gr_path_edges=path,
        gr_path_length=length,
    )


def _batch(*graphs):
    return Batch.from_data_list(list(graphs))


def _encoder():
    return GraphormerEncoder(
        hidden_dim=16,
        n_layers=2,
        n_heads=4,
        ffn_dim=32,
        dropout_rate=0.0,
        size_feature_dim=4,
        max_distance=128,
        max_degree=128,
        max_hops=3,
        initialization_seed=33042,
    )


def test_graph_isolation_and_padding_are_invariant():
    model = _encoder().eval()
    one = _batch(_graph(2, atom_offset=1))
    two = _batch(_graph(2, atom_offset=1), _graph(1, atom_offset=2))
    with torch.inference_mode():
        alone = model(one.x, one.edge_index, one.edge_attr, one.batch, one.graph_size_features,
                      gr_node_ids=one.gr_node_ids, gr_num_nodes=one.gr_num_nodes,
                      gr_degree=one.gr_degree, gr_distance=one.gr_distance,
                      gr_path_edges=one.gr_path_edges, gr_path_length=one.gr_path_length)
        combined = model(two.x, two.edge_index, two.edge_attr, two.batch, two.graph_size_features,
                         gr_node_ids=two.gr_node_ids, gr_num_nodes=two.gr_num_nodes,
                         gr_degree=two.gr_degree, gr_distance=two.gr_distance,
                         gr_path_edges=two.gr_path_edges, gr_path_length=two.gr_path_length)
    torch.testing.assert_close(alone[0], combined[0], rtol=0, atol=1e-6)


def test_directed_and_isolated_graph_relations_are_accepted():
    model = _encoder().eval()
    graph = _batch(_graph(1), _graph(2, directed=True))
    with torch.inference_mode():
        output = model(graph.x, graph.edge_index, graph.edge_attr, graph.batch, graph.graph_size_features,
                       gr_node_ids=graph.gr_node_ids, gr_num_nodes=graph.gr_num_nodes,
                       gr_degree=graph.gr_degree, gr_distance=graph.gr_distance,
                       gr_path_edges=graph.gr_path_edges, gr_path_length=graph.gr_path_length)
    assert output.shape == (2, 16)
    assert torch.isfinite(output).all()


def test_distance_and_path_bias_have_independent_reference_terms():
    model = _encoder().eval()
    _, _, _, distance, path, length = _relations(2)
    path = path.reshape(-1, 3, 3)
    length = length.reshape(-1)
    distance = distance.reshape(2, 2)
    with torch.no_grad():
        distance_bias = model.distance_embedding(distance).permute(2, 0, 1)
        path_bias = model._path_bias(path, length).reshape(2, 2, 4).permute(2, 0, 1)
    assert distance_bias.shape == path_bias.shape == (4, 2, 2)
    assert torch.isfinite(distance_bias).all() and torch.isfinite(path_bias).all()
    assert not torch.equal(distance_bias, path_bias)
    padded = torch.zeros_like(path)
    assert torch.equal(model._path_bias(padded, length), torch.zeros_like(model._path_bias(padded, length)))
    assert DISTANCE_PADDING not in distance
    assert torch.count_nonzero(model.distance_embedding.weight[model.distance_padding]) == 0
    assert all(torch.count_nonzero(embedding.weight[0]) == 0 for embedding in model.bond_path_embeddings)


def test_bias_matches_independent_hop_reference_and_virtual_token_terms():
    model = _encoder().eval()
    node_count = 4
    distance = torch.full((node_count, node_count), DISTANCE_UNREACHABLE, dtype=torch.long)
    distance.fill_diagonal_(0)
    path = torch.zeros((node_count, node_count, model.max_hops, len(BOND_FEATURES)), dtype=torch.long)
    lengths = torch.zeros((node_count, node_count), dtype=torch.long)
    distance[0, 1], lengths[0, 1] = 1, 1
    path[0, 1, 0] = torch.tensor([1, 1, 1])
    distance[0, 2], lengths[0, 2] = 2, 2
    path[0, 2, 0] = torch.tensor([1, 2, 2])
    path[0, 2, 1] = torch.tensor([2, 1, 2])
    # A path longer than the materialized hop budget: the relation tensor
    # carries three hops while the independent reference divides by 3.
    distance[0, 3], lengths[0, 3] = 5, 4
    path[0, 3, 0] = torch.tensor([3, 2, 1])
    path[0, 3, 1] = torch.tensor([2, 2, 1])
    path[0, 3, 2] = torch.tensor([1, 2, 2])

    with torch.no_grad():
        model.distance_embedding.weight.zero_()
        model.graph_token_virtual_distance.copy_(torch.tensor([0.13, -0.27, 0.41, -0.59]))
        for feature_index, embedding in enumerate(model.bond_path_embeddings):
            embedding.weight.zero_()
            for category in range(1, embedding.num_embeddings):
                embedding.weight[category] = torch.tensor([
                    category + feature_index + 1,
                    2 * category + feature_index + 1,
                    -category - feature_index - 1,
                    3 * category - feature_index + 1,
                ], dtype=torch.float32)
        model.distance_embedding.weight[0] = torch.tensor([0.02, 0.03, 0.05, 0.07])
        model.distance_embedding.weight[1] = torch.tensor([0.11, 0.13, 0.17, 0.19])
        model.distance_embedding.weight[2] = torch.tensor([0.23, 0.29, 0.31, 0.37])
        model.distance_embedding.weight[DISTANCE_UNREACHABLE] = torch.tensor([0.43, 0.47, 0.53, 0.59])
        model.edge_dis_encoder.copy_(torch.tensor([
            [[1.0, 0.2, 0.1, 0.0], [0.0, 1.1, 0.3, 0.2], [0.1, 0.0, 0.9, 0.4], [0.2, 0.3, 0.0, 1.2]],
            [[0.8, 0.1, 0.2, 0.0], [0.3, 0.7, 0.0, 0.2], [0.0, 0.2, 1.3, 0.1], [0.1, 0.0, 0.4, 0.6]],
            [[1.2, 0.0, 0.1, 0.3], [0.2, 0.9, 0.2, 0.0], [0.0, 0.1, 0.8, 0.2], [0.4, 0.0, 0.3, 1.1]],
        ]))

    bias = model._make_attention_bias(
        distance.reshape(-1), path.reshape(-1, model.max_hops, len(BOND_FEATURES)), lengths.reshape(-1),
        torch.tensor([node_count]), [node_count], device=torch.device("cpu"), dtype=torch.float32,
    )[0]
    expected = torch.zeros((model.n_heads, node_count, node_count))
    for row in range(node_count):
        for column in range(node_count):
            expected[:, row, column] = model.distance_embedding(distance[row, column])
            path_term = torch.zeros(model.n_heads)
            for hop in range(model.max_hops):
                edge_term = sum(
                    (embedding(path[row, column, hop, feature]).detach()
                     for feature, embedding in enumerate(model.bond_path_embeddings)),
                    torch.zeros(model.n_heads),
                ) / len(model.bond_path_embeddings)
                path_term = path_term + edge_term @ model.edge_dis_encoder[hop].detach()
            path_term = path_term / max(1, min(int(lengths[row, column]), model.max_hops))
            expected[:, row, column] += path_term

    torch.testing.assert_close(bias[:, 1:, 1:], expected, rtol=0, atol=1e-6)
    virtual = model.graph_token_virtual_distance.detach()
    torch.testing.assert_close(bias[:, 0, 0], virtual, rtol=0, atol=0)
    torch.testing.assert_close(bias[:, 0, 1:], virtual[:, None].expand(-1, node_count), rtol=0, atol=0)
    torch.testing.assert_close(bias[:, 1:, 0], virtual[:, None].expand(-1, node_count), rtol=0, atol=0)


def test_nonzero_gradient_optimizer_step_and_state_reload():
    torch.manual_seed(17)
    model = _encoder()
    model.train()
    graph = _batch(_graph(2), _graph(1, atom_offset=2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = copy.deepcopy(model.state_dict())
    output = model(graph.x, graph.edge_index, graph.edge_attr, graph.batch, graph.graph_size_features,
                   gr_node_ids=graph.gr_node_ids, gr_num_nodes=graph.gr_num_nodes,
                   gr_degree=graph.gr_degree, gr_distance=graph.gr_distance,
                   gr_path_edges=graph.gr_path_edges, gr_path_length=graph.gr_path_length)
    loss = output.square().mean() + output.sum()
    loss.backward()
    required_paths = (
        "atom_embeddings.0.weight", "in_degree_embedding.weight", "out_degree_embedding.weight",
        "distance_embedding.weight", "bond_path_embeddings.0.weight", "edge_dis_encoder",
        "layers.0.qkv.weight", "graph_token",
    )
    for name in required_paths:
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all() and bool(gradient.abs().sum() > 0), name
    optimizer.step()
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
    restored = _encoder()
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    model.eval()
    with torch.inference_mode():
        original_output = model(graph.x, graph.edge_index, graph.edge_attr, graph.batch, graph.graph_size_features,
                                gr_node_ids=graph.gr_node_ids, gr_num_nodes=graph.gr_num_nodes,
                                gr_degree=graph.gr_degree, gr_distance=graph.gr_distance,
                                gr_path_edges=graph.gr_path_edges, gr_path_length=graph.gr_path_length)
        restored_output = restored(graph.x, graph.edge_index, graph.edge_attr, graph.batch, graph.graph_size_features,
                                   gr_node_ids=graph.gr_node_ids, gr_num_nodes=graph.gr_num_nodes,
                                   gr_degree=graph.gr_degree, gr_distance=graph.gr_distance,
                                   gr_path_edges=graph.gr_path_edges, gr_path_length=graph.gr_path_length)
    torch.testing.assert_close(original_output, restored_output, rtol=0, atol=0)


def test_alignment_metadata_and_molecular_encoding():
    parent = {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 8, "n_head": 2, "n_layer": 1, "dim_feedward": 8,
            "dim_target": 8, "feedward_activation": "gelu",
        },
        "mol_encoder": {
            "emb_dim": 8, "n_layers": 1, "dropout_rate": 0.0, "size_feature_dim": 4,
            "norm_type": "layernorm", "norm_eps": 1e-5, "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.2},
    }
    model = GraphormerAlignmentModel(parent_model_config=parent, graphormer_config={
        "hidden_dim": 8, "n_layers": 1, "n_heads": 2, "ffn_dim": 16,
        "dropout_rate": 0.0, "size_feature_dim": 4, "norm_type": "layernorm", "norm_eps": 1e-5,
        "max_distance": 128, "max_degree": 128, "max_hops": 3, "initialization_seed": 33042,
        "initialization_scheme": "graphormer_v1",
        "graph_policy": "rdkit_sanitized",
    }).eval()
    graph = _batch(_graph(2))
    with torch.inference_mode():
        output = model.encode_mol(graph)
    assert output.shape == (1, 8)
    metadata = model.construction_config()
    assert metadata["type"] == "graphormer"
    assert metadata["graphormer"]["max_hops"] == 3
    assert metadata["mol_encoder"]["graph_policy"] == "rdkit_sanitized"


def test_graphormer_constructor_preserves_fresh_a12_rng_and_non_molecule_state(monkeypatch):
    parent = {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 8, "n_head": 2, "n_layer": 1, "dim_feedward": 8,
            "dim_target": 8, "feedward_activation": "gelu",
        },
        "mol_encoder": {
            "emb_dim": 8, "n_layers": 1, "dropout_rate": 0.0, "size_feature_dim": 4,
            "norm_type": "layernorm", "norm_eps": 1e-5, "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.2},
    }
    graph_config = {
        "hidden_dim": 8, "n_layers": 1, "n_heads": 2, "ffn_dim": 16,
        "dropout_rate": 0.0, "size_feature_dim": 4, "norm_type": "layernorm", "norm_eps": 1e-5,
        "max_distance": 128, "max_degree": 128, "max_hops": 3, "initialization_seed": 33042,
        "initialization_scheme": "graphormer_v1",
        "graph_policy": "rdkit_sanitized",
    }

    def fresh_a12():
        from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
        from SpecEmbedding.models_precursor_delta import build_spectrum_encoder

        molecule = GINEEncoder(**{key: value for key, value in parent["mol_encoder"].items()
                                  if key != "graph_policy"})
        spectrum = build_spectrum_encoder(parent["spec_encoder"])
        return SpecMolAlignModel(
            spec_encoder=spectrum, mol_encoder=molecule,
            spec_dim=8, hidden_dim=8, final_dim=8, dropout_rate=0.0, tau=0.2,
        )

    def unexpected_cuda_seed(*_args, **_kwargs):
        raise AssertionError("Graphormer CPU initialization must not seed CUDA")

    torch.manual_seed(901)
    reference = fresh_a12()
    reference_rng = torch.random.get_rng_state()
    monkeypatch.setattr(torch.cuda, "manual_seed_all", unexpected_cuda_seed)
    torch.random.default_generator.manual_seed(901)
    candidate = GraphormerAlignmentModel(parent_model_config=parent, graphormer_config=graph_config)
    candidate_rng = torch.random.get_rng_state()
    assert torch.equal(reference_rng, candidate_rng)
    reference_state = reference.state_dict()
    candidate_state = candidate.state_dict()
    for name, value in reference_state.items():
        if not name.startswith("mol_encoder."):
            torch.testing.assert_close(value, candidate_state[name], rtol=0, atol=0)


def test_legacy_gine_path_remains_relation_free():
    encoder = GINEEncoder(emb_dim=8, n_layers=1, dropout_rate=0.0, size_feature_dim=4)
    graph = _batch(_graph(2))
    output = encoder(graph.x, graph.edge_index, graph.edge_attr, graph.batch, graph.graph_size_features)
    assert output.shape == (1, 8)


def test_noncontiguous_graph_batch_is_rejected_before_relation_scatter():
    model = _encoder().eval()
    graph = _batch(_graph(1), _graph(1, atom_offset=2))
    with pytest.raises(ValueError, match="contiguous"):
        model(graph.x, graph.edge_index, graph.edge_attr, torch.tensor([0, 2]),
              graph.graph_size_features, gr_node_ids=graph.gr_node_ids, gr_num_nodes=graph.gr_num_nodes,
              gr_degree=graph.gr_degree, gr_distance=graph.gr_distance,
              gr_path_edges=graph.gr_path_edges, gr_path_length=graph.gr_path_length)


@pytest.mark.parametrize("bad_name", ["gr_distance", "gr_path_edges", "gr_path_length", "gr_degree"])
def test_missing_relation_is_rejected(bad_name):
    model = _encoder().eval()
    graph = _batch(_graph(2))
    relations = {
        "gr_node_ids": graph.gr_node_ids,
        "gr_num_nodes": graph.gr_num_nodes,
        "gr_degree": graph.gr_degree,
        "gr_distance": graph.gr_distance,
        "gr_path_edges": graph.gr_path_edges,
        "gr_path_length": graph.gr_path_length,
    }
    relations[bad_name] = None
    with pytest.raises(ValueError, match="required"):
        model(graph.x, graph.edge_index, graph.edge_attr, graph.batch, graph.graph_size_features, **relations)
