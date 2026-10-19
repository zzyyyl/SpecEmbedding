"""Synthetic coverage for the opt-in Graphormer memory execution path."""

import copy
import json

import pytest
import torch
from rdkit import rdBase
from torch_geometric.data import Batch, Data

from SpecEmbedding.data.graph_utils import ATOM_FEATURES, BOND_FEATURES
from SpecEmbedding.loss_align import ContrastiveAlignmentLoss
from SpecEmbedding.loss_candidates import candidate_alignment_loss
from SpecEmbedding.models_graphormer import GraphormerAlignmentModel
from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.utils.formal_alignment import (
    build_formal_alignment,
    formal_model_type,
    load_formal_alignment,
)
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.graphormer_execution import (
    GraphormerExecutionSettings,
    _batch_node_counts,
    _chunk_batch,
    _slice_offsets,
    encode_graph_batch_in_chunks,
    plan_graph_batch_chunks,
)


def _parent_config(*, dropout_rate=0.0):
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
            "dropout_rate": dropout_rate,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": dropout_rate, "tau": 0.2},
    }


def _graphormer_config(*, dropout_rate=0.0):
    return {
        "hidden_dim": 8,
        "n_layers": 1,
        "n_heads": 2,
        "ffn_dim": 16,
        "dropout_rate": dropout_rate,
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


def _execution(*, checkpoint=False, max_graphs=2, max_padded_pairs=50):
    return {
        "schema_version": "graphormer-execution-v1",
        "enabled": True,
        "chunking": "greedy_contiguous",
        "max_graphs": max_graphs,
        "max_padded_pairs": max_padded_pairs,
        "activation_checkpoint": checkpoint,
        "use_reentrant": False,
        "preserve_rng_state": True,
        "device_anchor": "chunk_x",
        "graph_order": "input",
        "relation_slice": "packed_contiguous_v1",
        "over_budget": "fail",
    }


def _graph(node_count: int, marker: int = 0) -> Data:
    x = torch.zeros((node_count, len(ATOM_FEATURES)), dtype=torch.long)
    x[:, 0] = marker % len(ATOM_FEATURES["symbol"])
    if node_count > 1:
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_attr = torch.zeros((2, len(BOND_FEATURES)), dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(BOND_FEATURES)), dtype=torch.long)
    distance = torch.ones((node_count, node_count), dtype=torch.long)
    distance.fill_diagonal_(0)
    path_edges = torch.zeros(
        (node_count, node_count, 2, len(BOND_FEATURES)), dtype=torch.long
    )
    path_length = torch.zeros((node_count, node_count), dtype=torch.long)
    degree = torch.zeros((node_count, 2), dtype=torch.long)
    if node_count > 1:
        degree[0, 1] = 1
        degree[1, 0] = 1
        path_length[0, 1] = 1
        path_length[1, 0] = 1
        path_edges[0, 1, 0] = 1
        path_edges[1, 0, 0] = 1
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        graph_size_features=torch.tensor([float(node_count), float(marker)]),
        gr_node_ids=torch.arange(node_count, dtype=torch.long),
        gr_num_nodes=torch.tensor([node_count], dtype=torch.long),
        gr_degree=degree,
        gr_in_degree=degree[:, 0],
        gr_out_degree=degree[:, 1],
        gr_distance=distance.reshape(-1),
        gr_path_edges=path_edges.reshape(-1, 2, len(BOND_FEATURES)),
        gr_path_length=path_length.reshape(-1),
    )


def _batch(*counts):
    return Batch.from_data_list([_graph(count, marker=index + 1) for index, count in enumerate(counts)])


def _model(*, dropout_rate=0.0, execution=None):
    return GraphormerAlignmentModel(
        parent_model_config=_parent_config(dropout_rate=dropout_rate),
        graphormer_config=_graphormer_config(dropout_rate=dropout_rate),
        graphormer_execution=execution,
    )


def _candidate_loss(model, positive, negative):
    spec = torch.tensor([
        [0.2, -0.4, 0.7, 0.5, -0.3, 0.1, 0.9, -0.8],
        [-0.1, 0.6, -0.5, 0.2, 0.8, -0.7, 0.4, 0.3],
        [0.5, 0.3, -0.2, 0.8, -0.6, 0.1, -0.4, 0.7],
        [-0.7, 0.1, 0.4, -0.5, 0.9, 0.2, 0.6, -0.3],
    ])
    positive_values = model.encode_mol(positive)
    negative_values = model.encode_mol(negative)
    scale = model.get_logit_scale()
    labels = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    trainer = type("SyntheticTrainer", (), {
        "_uses_inbatch_sigmoid": False,
        "criterion": ContrastiveAlignmentLoss(),
    })()
    base_loss, _ = TrainerAlign._inbatch_training_loss(
        trainer, spec, positive_values, scale, labels, batch=None
    )
    candidate_loss = candidate_alignment_loss(
        spec,
        positive_values,
        negative_values,
        torch.tensor([0, 2, 4, 6, 8], dtype=torch.long),
        scale,
    )
    loss = base_loss + 2.0 * candidate_loss
    loss.backward()
    return loss.detach(), base_loss.detach(), candidate_loss.detach(), positive_values.detach(), negative_values.detach(), {
        name: value.grad.detach().clone()
        for name, value in model.named_parameters()
        if value.grad is not None
    }


def test_chunk_plan_preserves_original_order_and_rejects_single_graph_over_budget(monkeypatch):
    batch = _batch(391, 391, 1)
    settings = GraphormerExecutionSettings.from_dict(_execution(max_graphs=2, max_padded_pairs=307328))
    assert plan_graph_batch_chunks(batch, settings) == ((0, 2), (2, 3))
    too_small = GraphormerExecutionSettings.from_dict(_execution(max_graphs=2, max_padded_pairs=1000))
    oversized = _batch(32)

    def marker_rows(chunk):
        return chunk.x[chunk.ptr[:-1], 0].to(torch.float32).unsqueeze(1)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("runtime chunking must use packed contiguous slices")

    monkeypatch.setattr(Batch, "get_example", forbidden)
    monkeypatch.setattr(Batch, "from_data_list", forbidden)
    values = encode_graph_batch_in_chunks(batch, marker_rows, settings=settings)
    assert values[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert sum(stop - start for start, stop in plan_graph_batch_chunks(batch, settings)) == batch.num_graphs

    with pytest.raises(ValueError, match="one graph"):
        plan_graph_batch_chunks(oversized, too_small)


def test_packed_contiguous_slice_matches_pyg_reference_for_relations_and_edges():
    batch = _batch(2, 3, 1)
    counts = _batch_node_counts(batch)
    chunk = _chunk_batch(batch, 1, 3, counts, _slice_offsets(batch))
    reference = Batch.from_data_list([batch.get_example(1), batch.get_example(2)])
    for key in set(reference.keys()) | {"batch", "ptr"}:
        assert key in chunk.keys()
        assert key in reference.keys()
        left, right = getattr(chunk, key), getattr(reference, key)
        assert torch.equal(left, right), key
    for index in range(chunk.num_graphs):
        actual, expected = chunk.get_example(index), reference.get_example(index)
        for key in actual.keys():
            assert torch.equal(actual[key], expected[key]), key


def test_dropout_off_chunked_encoding_and_candidate_loss_match_dense_gradients():
    dense = _model()
    chunked = _model(execution=_execution(checkpoint=False))
    chunked.load_state_dict(copy.deepcopy(dense.state_dict()))
    dense.train()
    chunked.train()
    positive = _batch(2, 4, 1, 3)
    negative = _batch(2, 3, 1, 4, 2, 1, 3, 4)
    dense_loss, dense_base, dense_candidate, dense_positive, dense_negative, dense_grads = _candidate_loss(
        dense, positive, negative
    )
    chunk_loss, chunk_base, chunk_candidate, chunk_positive, chunk_negative, chunk_grads = _candidate_loss(
        chunked, positive, negative
    )
    torch.testing.assert_close(chunk_positive, dense_positive, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chunk_negative, dense_negative, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chunk_base, dense_base, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chunk_candidate, dense_candidate, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(chunk_loss, dense_loss, rtol=1e-5, atol=1e-6)
    assert dense_grads.keys() == chunk_grads.keys()
    for name in dense_grads:
        torch.testing.assert_close(chunk_grads[name], dense_grads[name], rtol=3e-5, atol=3e-6)


def _dropout_run(model, positive, negative):
    torch.manual_seed(551)
    model.zero_grad(set_to_none=True)
    model.train()
    spec = torch.tensor([
        [0.2, -0.4, 0.7, 0.5, -0.3, 0.1, 0.9, -0.8],
        [-0.1, 0.6, -0.5, 0.2, 0.8, -0.7, 0.4, 0.3],
        [0.5, 0.3, -0.2, 0.8, -0.6, 0.1, -0.4, 0.7],
        [-0.7, 0.1, 0.4, -0.5, 0.9, 0.2, 0.6, -0.3],
    ])
    before = torch.random.get_rng_state()
    positive_values = model.encode_mol(positive)
    negative_values = model.encode_mol(negative)
    labels = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    trainer = type("SyntheticTrainer", (), {
        "_uses_inbatch_sigmoid": False,
        "criterion": ContrastiveAlignmentLoss(),
    })()
    base_loss, _ = TrainerAlign._inbatch_training_loss(
        trainer, spec, positive_values, model.get_logit_scale(), labels, batch=None
    )
    candidate_loss = candidate_alignment_loss(
        spec,
        positive_values,
        negative_values,
        torch.tensor([0, 2, 4, 6, 8], dtype=torch.long),
        model.get_logit_scale(),
    )
    loss = base_loss + 2.0 * candidate_loss
    after_forward = torch.random.get_rng_state()
    loss.backward()
    after_backward = torch.random.get_rng_state()
    grads = {name: value.grad.detach().clone() for name, value in model.named_parameters()
             if value.grad is not None}
    return (loss.detach(), base_loss.detach(), candidate_loss.detach(), positive_values.detach(), negative_values.detach(), grads,
            before, after_forward, after_backward)


def test_nonzero_dropout_checkpoint_replay_matches_same_chunk_reference_rng_and_gradients():
    reference = _model(dropout_rate=0.2, execution=_execution(checkpoint=False))
    checkpointed = _model(dropout_rate=0.2, execution=_execution(checkpoint=True))
    checkpointed.load_state_dict(copy.deepcopy(reference.state_dict()))
    positive = _batch(2, 4, 1, 3)
    negative = _batch(2, 3, 1, 4, 2, 1, 3, 4)
    expected = _dropout_run(reference, positive, negative)
    actual = _dropout_run(checkpointed, positive, negative)
    for index in range(5):
        torch.testing.assert_close(actual[index], expected[index], rtol=0, atol=0)
    assert torch.equal(actual[6], expected[6])
    assert torch.equal(actual[7], expected[7])
    assert torch.equal(actual[8], expected[8])
    assert actual[5].keys() == expected[5].keys()
    for name in expected[5]:
        torch.testing.assert_close(actual[5][name], expected[5][name], rtol=0, atol=0)


@pytest.mark.parametrize("checkpoint_enabled", [True, False], ids=["checkpoint-on", "checkpoint-off"])
def test_execution_metadata_is_strict_and_formal_checkpoint_reloads(tmp_path, checkpoint_enabled):
    definition = _parent_config()
    definition["type"] = "graphormer"
    definition["graphormer"] = _graphormer_config()
    definition["graphormer_execution"] = _execution(
        checkpoint=checkpoint_enabled, max_graphs=128, max_padded_pairs=1048576
    )
    model = build_formal_alignment(definition).eval()
    assert model.construction_config() == definition
    checkpoint = tmp_path / "best_model_stage2.pth"
    torch.save(model.state_dict(), checkpoint)
    protocol = {
        "dataset_outputs": {"train": "synthetic-train", "val": "synthetic-val"},
        "dataset_manifest_sha256": "a" * 64,
        "tokenizer_config": {"max_len": 4, "show_progress_bar": False},
        "expected_counts": {"train": 3, "val": 4},
        "exclusions": [],
    }
    selection = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "seed": 42,
        "graph_policy": "rdkit_sanitized",
        "rdkit_version": rdBase.rdkitVersion,
        "model_config": definition,
        "config_snapshot": {"model": definition, "data": {"tokenizer": protocol["tokenizer_config"]}},
        "exclude_val_query_indices": [],
        "fulltrain_audit": {
            "formal_fulltrain": True,
            "dataset_version": "1.5",
            "input_outputs": protocol["dataset_outputs"],
            "dataset_manifest_sha256": protocol["dataset_manifest_sha256"],
            "expected_epoch_counts": protocol["expected_counts"],
        },
    }
    (tmp_path / "alignment_selection.json").write_text(json.dumps(selection), encoding="utf-8")
    restored, _, receipt = load_formal_alignment(checkpoint, torch.device("cpu"), **protocol)
    assert receipt["model_config"]["graphormer_execution"] == definition["graphormer_execution"]
    assert restored.construction_config() == definition
    with pytest.raises(ValueError, match="Incomplete Graphormer execution"):
        GraphormerExecutionSettings.from_dict({"enabled": True})
    invalid = copy.deepcopy(definition)
    invalid["graphormer_execution"] = None
    with pytest.raises(ValueError, match="cannot be null"):
        formal_model_type(invalid)
    invalid = copy.deepcopy(definition)
    invalid["graphormer_execution"]["max_graphs"] = 2
    with pytest.raises(ValueError, match="max_graphs=128"):
        formal_model_type(invalid)
    invalid = copy.deepcopy(definition)
    invalid["graphormer_execution"]["activation_checkpoint"] = 0
    with pytest.raises(ValueError, match="activation_checkpoint must be a boolean"):
        formal_model_type(invalid)
    invalid = copy.deepcopy(definition)
    invalid["graphormer_execution"]["activation_checkpoint"] = False
    invalid["graphormer_execution"]["preserve_rng_state"] = False
    with pytest.raises(ValueError, match="preserve_rng_state=True"):
        formal_model_type(invalid)


def test_legacy_model_without_execution_block_keeps_dense_metadata():
    model = _model()
    assert model.graphormer_execution is None
    assert "graphormer_execution" not in model.construction_config()
