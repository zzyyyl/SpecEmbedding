"""CPU synthetic checks for Graphormer checkpoint replay accounting."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch_geometric.data import Batch, Data

from SpecEmbedding.data.graph_utils import ATOM_FEATURES, BOND_FEATURES
from SpecEmbedding.models_graphormer import GraphormerAlignmentModel
from SpecEmbedding.utils.graphormer_cuda_replay import (
    GraphormerCheckpointReplayError,
    ReplayTolerances,
    _tensor_comparison,
    replay_checkpoint_pair,
    replay_graphormer_models,
    run_synthetic_graphormer_replay,
)


def _settings(*, checkpoint: bool = True, max_graphs: int = 2) -> dict:
    return {
        "schema_version": "graphormer-execution-v1",
        "enabled": True,
        "chunking": "greedy_contiguous",
        "max_graphs": max_graphs,
        "max_padded_pairs": 64,
        "activation_checkpoint": checkpoint,
        "use_reentrant": False,
        "preserve_rng_state": True,
        "device_anchor": "chunk_x",
        "graph_order": "input",
        "relation_slice": "packed_contiguous_v1",
        "over_budget": "fail",
    }


def _batch() -> Batch:
    graphs = []
    for count in (2, 1, 3, 2):
        x = torch.arange(count * 3, dtype=torch.float32).reshape(count, 3) / 10
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long) if count > 1 else torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.ones((edge_index.shape[1], 1), dtype=torch.float32)
        graphs.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr))
    return Batch.from_data_list(graphs)


class _SyntheticChunkEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(3, 5)
        self.dropout = nn.Dropout(0.35)

    def forward(self, chunk: Batch) -> torch.Tensor:
        values = self.dropout(torch.tanh(self.projection(chunk.x)))
        output = values.new_zeros((chunk.num_graphs, values.shape[1]))
        output.index_add_(0, chunk.batch, values)
        counts = torch.bincount(chunk.batch, minlength=chunk.num_graphs).to(values.dtype).unsqueeze(1)
        return output / counts


def _encode(model: nn.Module, chunk: Batch) -> torch.Tensor:
    return model(chunk)


def _loss(output: torch.Tensor) -> torch.Tensor:
    return (output.square().mean() + output[:, 0].mean() * 0.1)


def _graphormer_parent() -> dict:
    return {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 8,
            "dim_target": 8,
            "feedward_activation": "selu",
        },
        "mol_encoder": {
            "emb_dim": 8,
            "n_layers": 1,
            "dropout_rate": 0.2,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.2, "tau": 0.2},
    }


def _graphormer_config() -> dict:
    return {
        "hidden_dim": 8,
        "n_layers": 1,
        "n_heads": 2,
        "ffn_dim": 16,
        "dropout_rate": 0.2,
        "size_feature_dim": 4,
        "norm_type": "layernorm",
        "norm_eps": 1e-5,
        "max_distance": 4,
        "max_degree": 4,
        "max_hops": 2,
        "initialization_seed": 33042,
        "initialization_scheme": "graphormer_v1",
        "graph_policy": "rdkit_sanitized",
    }


def _graphormer_data(nodes: int) -> Data:
    x = torch.zeros((nodes, len(ATOM_FEATURES)), dtype=torch.long)
    x[:, 0] = 1
    if nodes > 1:
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_attr = torch.zeros((2, len(BOND_FEATURES)), dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(BOND_FEATURES)), dtype=torch.long)
    degree = torch.zeros((nodes, 2), dtype=torch.long)
    distance = torch.zeros((nodes, nodes), dtype=torch.long)
    path_edges = torch.zeros((nodes, nodes, 2, len(BOND_FEATURES)), dtype=torch.long)
    path_length = torch.zeros((nodes, nodes), dtype=torch.long)
    if nodes > 1:
        degree[0, 1] = 1
        degree[1, 0] = 1
        distance[0, 1] = distance[1, 0] = 1
        path_edges[0, 1, 0, 0] = path_edges[1, 0, 0, 0] = 1
        path_length[0, 1] = path_length[1, 0] = 1
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        graph_size_features=torch.tensor([float(nodes), 0.0]),
        gr_node_ids=torch.arange(nodes, dtype=torch.long),
        gr_num_nodes=torch.tensor([nodes], dtype=torch.long),
        gr_degree=degree,
        gr_in_degree=degree[:, 0],
        gr_out_degree=degree[:, 1],
        gr_distance=distance.reshape(-1),
        gr_path_edges=path_edges.reshape(-1, 2, len(BOND_FEATURES)),
        gr_path_length=path_length.reshape(-1),
    )


def test_production_graphormer_dense_encoder_replay_has_nonzero_dropout_and_grads() -> None:
    settings = _settings(max_graphs=2)
    reference = GraphormerAlignmentModel(
        parent_model_config=_graphormer_parent(), graphormer_config=_graphormer_config()
    )
    checkpointed = GraphormerAlignmentModel(
        parent_model_config=_graphormer_parent(), graphormer_config=_graphormer_config()
    )
    checkpointed.load_state_dict(copy.deepcopy(reference.state_dict()))
    batch = Batch.from_data_list([_graphormer_data(2), _graphormer_data(1), _graphormer_data(3)])
    report = replay_graphormer_models(
        reference_model=reference,
        checkpoint_model=checkpointed,
        batch=batch,
        loss_fn=_loss,
        settings=settings,
        device="cpu",
        seed=553,
        tolerances=ReplayTolerances(
            output_rtol=1e-5, output_atol=1e-6, loss_rtol=1e-5, loss_atol=1e-7,
            gradient_rtol=2e-5, gradient_atol=2e-6,
        ),
    )
    assert report["state"] == "complete"
    assert report["production_encoder"] == "GraphormerAlignmentModel._encode_mol_dense"
    assert report["nonzero_dropout_required"] is True
    assert max(report["dropout_probabilities"]["reference"]) > 0
    assert report["gradient_presence"]["reference_nonzero_tensors"] > 0
    assert report["chunk_plan"]["same"] is True
    assert report["chunk_plan"]["reference_spans"] == [[0, 2], [2, 3]]
    assert report["rng"]["forward_device_rng_consumed"] == {
        "reference": True,
        "checkpoint": True,
    }


def test_checkpoint_replay_compares_outputs_gradients_and_cpu_rng() -> None:
    reference = _SyntheticChunkEncoder()
    checkpointed = _SyntheticChunkEncoder()
    checkpointed.load_state_dict(copy.deepcopy(reference.state_dict()))
    report = replay_checkpoint_pair(
        reference_model=reference,
        checkpoint_model=checkpointed,
        batch=_batch(),
        encode_fn=_encode,
        loss_fn=_loss,
        settings=_settings(),
        device="cpu",
        seed=551,
        tolerances=ReplayTolerances(
            output_rtol=0.0, output_atol=0.0, loss_rtol=0.0, loss_atol=0.0,
            gradient_rtol=0.0, gradient_atol=0.0,
        ),
    )
    assert report["state"] == "complete"
    assert report["checks"] == {
        "same_chunk_layout": True,
        "outputs": True,
        "loss": True,
        "gradients": True,
        "rng_before": True,
        "rng_after_forward": True,
        "rng_after_backward": True,
    }
    assert report["rng"]["cuda_state_compared"] is False
    assert report["rng"]["forward_device_rng_consumed"] == {
        "reference": True,
        "checkpoint": True,
    }
    assert report["device_anchor"] == "chunk.x"
    assert report["settings"]["reference"]["max_graphs"] == report["settings"]["checkpoint"]["max_graphs"]
    assert report["settings"]["reference"]["activation_checkpoint"] is False
    assert report["settings"]["checkpoint"]["activation_checkpoint"] is True


def test_checkpoint_replay_rejects_different_initial_parameters() -> None:
    reference = _SyntheticChunkEncoder()
    checkpointed = _SyntheticChunkEncoder()
    with torch.no_grad():
        checkpointed.projection.bias[0] += 1
    with pytest.raises(ValueError, match="different initial parameter"):
        replay_checkpoint_pair(
            reference_model=reference,
            checkpoint_model=checkpointed,
            batch=_batch(),
            encode_fn=_encode,
            loss_fn=_loss,
            settings=_settings(),
        )


def test_checkpoint_replay_surfaces_failed_comparison_receipt() -> None:
    reference = _SyntheticChunkEncoder()
    checkpointed = _SyntheticChunkEncoder()
    checkpointed.load_state_dict(copy.deepcopy(reference.state_dict()))

    def altered_encode(model: nn.Module, chunk: Batch) -> torch.Tensor:
        output = model(chunk)
        if model is checkpointed:
            output = output + 0.25
        return output

    with pytest.raises(GraphormerCheckpointReplayError) as caught:
        replay_checkpoint_pair(
            reference_model=reference,
            checkpoint_model=checkpointed,
            batch=_batch(),
            encode_fn=altered_encode,
            loss_fn=_loss,
            settings=_settings(),
            seed=552,
        )
    assert caught.value.report["state"] == "failed"
    assert caught.value.report["checks"]["outputs"] is False
    assert caught.value.report["checks"]["gradients"] is False


def test_checkpoint_replay_rejects_disabled_or_invalid_tolerance() -> None:
    reference = _SyntheticChunkEncoder()
    checkpointed = _SyntheticChunkEncoder()
    checkpointed.load_state_dict(copy.deepcopy(reference.state_dict()))
    with pytest.raises(ValueError, match="enabled chunk execution"):
        replay_checkpoint_pair(
            reference_model=reference,
            checkpoint_model=checkpointed,
            batch=_batch(),
            encode_fn=_encode,
            loss_fn=_loss,
            settings={**_settings(), "enabled": False},
        )
    with pytest.raises(ValueError, match="non-negative"):
        ReplayTolerances(output_atol=-1)


def test_checkpoint_replay_rejects_all_zero_gradients() -> None:
    reference = _SyntheticChunkEncoder()
    checkpointed = _SyntheticChunkEncoder()
    checkpointed.load_state_dict(copy.deepcopy(reference.state_dict()))

    def zero_gradient_encode(model: nn.Module, chunk: Batch) -> torch.Tensor:
        output = model(chunk)
        return output.detach() + model.projection.weight.sum() * 0

    with pytest.raises(ValueError, match="at least one nonzero parameter gradient"):
        replay_checkpoint_pair(
            reference_model=reference,
            checkpoint_model=checkpointed,
            batch=_batch(),
            encode_fn=zero_gradient_encode,
            loss_fn=_loss,
            settings=_settings(),
        )


def test_replay_reports_json_safe_overflowed_relative_metric() -> None:
    comparison = _tensor_comparison(
        torch.tensor([1e308], dtype=torch.float64),
        torch.tensor([-1e308], dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )
    assert comparison["finite"] is True
    assert comparison["metrics_finite"] is False
    assert comparison["max_abs"] is None
    assert comparison["max_relative"] is None


def test_synthetic_graphormer_replay_requires_explicit_cuda_device() -> None:
    with pytest.raises(ValueError, match="requires an explicit cuda:N device"):
        run_synthetic_graphormer_replay(device="cpu")
    with pytest.raises(ValueError, match="requires an explicit cuda:N device"):
        run_synthetic_graphormer_replay(device="cuda")
