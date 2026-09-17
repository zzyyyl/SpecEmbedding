"""CPU integration checks for the opt-in A33 Graphormer data and reload path."""

import copy
import hashlib
import json
import pickle
import random

import numpy as np
import pytest
import torch
from rdkit import Chem, rdBase
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

import run_massspecgym_v15 as runner
from SpecEmbedding.config import ConfigObject
from SpecEmbedding.data.datasets_align import AlignGraphDataset
from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
from SpecEmbedding.data.graph_utils import smiles_to_graph
from SpecEmbedding.models_align import SpecMolAlignModel
from SpecEmbedding.models_graphormer import GraphormerAlignmentModel
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils.formal_alignment import (
    build_formal_alignment,
    formal_model_type,
    load_formal_alignment,
)
from SpecEmbedding.utils.graphormer_relations import (
    GraphormerRelationCache,
    GraphormerRelationSettings,
)
from SpecEmbedding.utils.grouped_retrieval_encoding import test_molecules as make_test_molecules
from SpecEmbedding.utils.grouped_retrieval_formal import _graphormer_relation_runtime
from SpecEmbedding.utils.retrieval_validation import AlignmentRetrievalValidator, StrictValidationMolecules
from tests.test_candidate_alignment import candidate_dataset as make_candidate_dataset
from train_align import _validate_graphormer_recipe


def _parent_config():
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
            "dropout_rate": 0.0,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.2},
    }


def _graphormer_config():
    result = _parent_config()
    result["type"] = "graphormer"
    result["graphormer"] = {
        "hidden_dim": 8,
        "n_layers": 1,
        "n_heads": 2,
        "ffn_dim": 16,
        "dropout_rate": 0.0,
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
    return result


def _relation_settings():
    return GraphormerRelationSettings(
        max_distance=4, max_degree=4, max_hops=2, backend="python"
    )


def _sequence(smiles):
    return {
        "mz": np.asarray([100.0, 20.0, 30.0, 0.0], dtype=np.float32),
        "intensity": np.asarray([2.0, 1.0, 0.5, 0.0], dtype=np.float32),
        "mask": np.asarray([False, False, False, True]),
        "smiles": smiles,
    }


def _identity(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)).split("-")[0]


def _candidate_trace(dataset):
    torch.manual_seed(1733)
    np.random.seed(1733)
    random.seed(1733)
    dataset.set_epoch(7)
    examples = [dataset[index] for index in range(len(dataset))]
    batch = candidate_align_collate_fn(examples)
    state = (torch.random.get_rng_state(), copy.deepcopy(np.random.get_state()), random.getstate())
    return examples, batch, state


def _assert_candidate_trace_equal(left, right):
    left_examples, left_batch, left_state = left
    right_examples, right_batch, right_state = right
    assert torch.equal(left_batch.raw_query_indices, right_batch.raw_query_indices)
    assert torch.equal(left_batch.candidate_indices, right_batch.candidate_indices)
    assert torch.equal(left_batch.source_positions, right_batch.source_positions)
    assert torch.equal(left_batch.negative_ptr, right_batch.negative_ptr)
    relation_fields = (
        "gr_node_ids", "gr_num_nodes", "gr_degree", "gr_in_degree", "gr_out_degree",
        "gr_distance", "gr_path_edges", "gr_path_length",
    )
    for left_anchor, right_anchor in zip(left_batch.anchor[:3], right_batch.anchor[:3], strict=True):
        assert torch.equal(left_anchor, right_anchor)
    assert torch.equal(left_batch.anchor[3].x, right_batch.anchor[3].x)
    assert torch.equal(left_batch.anchor[3].edge_index, right_batch.anchor[3].edge_index)
    assert torch.equal(left_batch.anchor[3].edge_attr, right_batch.anchor[3].edge_attr)
    assert torch.equal(left_batch.anchor[4], right_batch.anchor[4])
    for field in relation_fields:
        left_value = getattr(left_batch.anchor[3], field, None)
        right_value = getattr(right_batch.anchor[3], field, None)
        if left_value is not None and right_value is not None:
            assert torch.equal(left_value, right_value)
    assert torch.equal(left_batch.negative_graphs.x, right_batch.negative_graphs.x)
    assert torch.equal(left_batch.negative_graphs.edge_index, right_batch.negative_graphs.edge_index)
    assert torch.equal(left_batch.negative_graphs.edge_attr, right_batch.negative_graphs.edge_attr)
    for field in relation_fields:
        left_value = getattr(left_batch.negative_graphs, field, None)
        right_value = getattr(right_batch.negative_graphs, field, None)
        if left_value is not None and right_value is not None:
            assert torch.equal(left_value, right_value)
    for left_example, right_example in zip(left_examples, right_examples, strict=True):
        assert left_example.raw_query_index == right_example.raw_query_index
        assert np.array_equal(left_example.sample.molecule_indices, right_example.sample.molecule_indices)
        assert np.array_equal(left_example.sample.source_positions, right_example.sample.source_positions)
        assert left_example.sample.identity_2d == right_example.sample.identity_2d
        for left_graph, right_graph in zip(left_example.negative_graphs, right_example.negative_graphs, strict=True):
            assert torch.equal(left_graph.x, right_graph.x)
            assert torch.equal(left_graph.edge_index, right_graph.edge_index)
            assert torch.equal(left_graph.edge_attr, right_graph.edge_attr)
            for field in relation_fields:
                left_value = getattr(left_graph, field, None)
                right_value = getattr(right_graph, field, None)
                if left_value is not None and right_value is not None:
                    assert torch.equal(left_value, right_value)
    assert torch.equal(left_state[0], right_state[0])
    assert left_state[1][0] == right_state[1][0]
    assert np.array_equal(left_state[1][1], right_state[1][1])
    assert left_state[1][2:] == right_state[1][2:]
    assert left_state[2] == right_state[2]


def test_graphormer_construction_is_formal_and_preserves_cold_rng_stream():
    graphormer = _graphormer_config()
    torch.manual_seed(1234)
    graph_state = torch.random.get_rng_state()
    candidate = build_formal_alignment(graphormer)
    graph_after = torch.random.get_rng_state()

    torch.manual_seed(1234)
    parent = build_formal_alignment(_parent_config())
    parent_after = torch.random.get_rng_state()

    assert formal_model_type(graphormer) == "graphormer"
    assert isinstance(candidate, GraphormerAlignmentModel)
    assert candidate.construction_config() == graphormer
    assert torch.equal(graph_after, parent_after)
    assert not torch.equal(graph_state, graph_after)
    assert all(not name.startswith("mol_encoder.") or "graphormer" not in name
               for name in parent.state_dict())


def test_graphormer_relations_are_rng_free_and_mixed_augmented_batch_encodes():
    settings = _relation_settings()
    cache = GraphormerRelationCache(settings, max_bytes=1_000_000)
    molecule_key = _identity("CCO")
    dataset = AlignGraphDataset(
        data={molecule_key: [_sequence("CCO")]},
        keys=[molecule_key],
        n_views=1,
        is_augment=True,
        full_spectra=True,
        graph_policy="rdkit_sanitized",
        graphormer_settings=settings,
        graphormer_cache=cache,
        augment_config={
            "prob": 1.0,
            "node_drop_rate": 0.25,
            "edge_mask_rate": 0.2,
            "removal_max": 0.0,
            "removal_intensity": 0.0,
            "rate_intensity": 0.0,
        },
    )
    canonical_source = dataset.get_mol_graph(molecule_key, "CCO")
    torch.manual_seed(9)
    np.random.seed(9)
    random.seed(9)
    before_torch, before_numpy, before_python = (
        torch.random.get_rng_state(),
        copy.deepcopy(np.random.get_state()),
        random.getstate(),
    )
    canonical = dataset.prepare_mol_graph(canonical_source, augmented=False)
    after_torch, after_numpy, after_python = (
        torch.random.get_rng_state(),
        np.random.get_state(),
        random.getstate(),
    )
    assert torch.equal(before_torch, after_torch)
    assert np.array_equal(before_numpy[1], after_numpy[1])
    assert before_python == after_python

    np.random.seed(11)
    augmented = dataset.prepare_mol_graph(dataset.aug_mol(canonical_source), augmented=True)
    batch = Batch.from_data_list([canonical, augmented])
    assert batch.gr_distance.shape[0] == canonical.num_nodes**2 + augmented.num_nodes**2
    assert batch.gr_path_edges.shape[0] == batch.gr_distance.shape[0]
    assert batch.ptr.tolist() == [0, canonical.num_nodes, canonical.num_nodes + augmented.num_nodes]

    model = build_formal_alignment(_graphormer_config()).eval()
    with torch.inference_mode():
        values = model.encode_mol(batch, normalize=True)
    assert values.shape == (2, 8)
    assert torch.isfinite(values).all()


def test_relation_cache_and_validation_require_explicit_capacity_and_settings():
    settings = _relation_settings()
    cache = GraphormerRelationCache(settings, max_bytes=100_000)
    validation = StrictValidationMolecules(["CC", "CCO"], graphormer_settings=settings, graphormer_cache=cache)
    graph = validation[0]["graph"]
    assert graph.gr_distance.shape == (graph.num_nodes * graph.num_nodes,)
    with pytest.raises(ValueError, match="capacity"):
        StrictValidationMolecules(["CC"], graphormer_settings=settings)
    with pytest.raises(ValueError, match="explicit relation settings"):
        make_test_molecules({"mol_smiles": ["CC"]}, "graphormer", graph_cache=object())

    index = {
        "mol_smiles": ["CC"],
        "sequences": [_sequence("CC")],
        "candidate_indices": torch.tensor([[0]], dtype=torch.long),
        "positive_mask": torch.tensor([[True]]),
        "raw_query_indices": torch.tensor([0]),
    }
    settings_object = ConfigObject({"mol_batch_size": 1, "spec_batch_size": 1, "num_workers": 0, "top_k": [1]})
    validator = AlignmentRetrievalValidator(
        index, settings_object, graphormer_settings=settings, graphormer_cache=cache
    )
    assert validator.snapshot_metadata()["graphormer_relations"]["settings"]["backend"] == "python"


def test_grouped_formal_runtime_binds_relation_implementation_and_rejects_wrong_digest():
    settings = _relation_settings()
    probe = GraphormerRelationCache(settings, max_bytes=10_000)
    retrieval = {
        "graphormer_relations": {
            "backend": "python",
            "source_fingerprint": probe.implementation_fingerprint,
            "schema_version": settings.schema_version,
            "cache_max_bytes": 10_000,
        }
    }
    loaded_settings, loaded_cache, binding = _graphormer_relation_runtime(
        _graphormer_config(), retrieval
    )
    assert loaded_settings.as_config_dict() == {
        **settings.as_config_dict(), "source_fingerprint": probe.implementation_fingerprint,
    }
    assert loaded_cache.max_bytes == 10_000
    assert binding["implementation_fingerprint"] == probe.implementation_fingerprint
    retrieval["graphormer_relations"]["source_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="source_fingerprint"):
        _graphormer_relation_runtime(_graphormer_config(), retrieval)


def test_formal_graphormer_checkpoint_reloads_strictly_and_rejects_optional_spectrum_branch(tmp_path):
    definition = _graphormer_config()
    model = build_formal_alignment(definition).eval()
    checkpoint = tmp_path / "best_model_stage2.pth"
    torch.save(model.state_dict(), checkpoint)
    from SpecEmbedding.utils.fulltrain import sha256_file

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
    assert receipt["model_type"] == "graphormer"
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])

    invalid = copy.deepcopy(definition)
    invalid["spec_encoder"]["qk_norm"] = {"eps": 1e-6}
    with pytest.raises(ValueError, match="plain A12 spectrum|Incomplete formal"):
        formal_model_type(invalid)


def test_legacy_gine_fixture_without_graphormer_settings_keeps_historical_path():
    graph = smiles_to_graph("CC", graph_policy="rdkit_sanitized")
    legacy = AlignGraphDataset.__new__(AlignGraphDataset)
    legacy.augment_config = {
        "node_drop_rate": 0.0,
        "edge_mask_rate": 0.0,
        "edge_mask_mode": "independent_rows",
    }
    legacy.edge_mask_mode = "independent_rows"
    legacy.is_augment = False
    prepared = legacy.prepare_mol_graph(graph, augmented=False)
    assert not hasattr(prepared, "gr_distance")
    assert torch.equal(prepared.x, graph.x)


def test_graphormer_runner_recipe_cannot_be_relabelled_as_gine():
    definition = _graphormer_config()
    with pytest.raises(ValueError, match="Incomplete formal"):
        # This is the same strict construction check used after the runner
        # applies --molecule-input to its runtime model section.  A Graphormer
        # model cannot be silently labelled as the legacy GINE recipe.
        if runner.formal_model_type({**definition, "type": "gine"}) != "gine":
            raise AssertionError("unexpected model type")


def test_graphormer_recipe_guard_rejects_a12_protocol_drift():
    align = {"batching": "mass_blocks", "mass_block_size": 32, "batch_size": 128}
    candidate = {"enabled": True, "negative_count": 16, "loss_weight": 2.0}
    augmentation = {"edge_mask_mode": "independent_rows", "node_drop_rate": 0.1, "edge_mask_rate": 0.1}
    _validate_graphormer_recipe(
        batch_size=128, align_settings=align, candidate_settings=candidate,
        augmentation_settings=augmentation, score_pool_enabled=False,
    )
    for changed in (
        {**align, "batching": "random"},
        {**align, "mass_block_size": 16},
    ):
        with pytest.raises(ValueError, match="Graphormer requires"):
            _validate_graphormer_recipe(
                batch_size=128, align_settings=changed, candidate_settings=candidate,
                augmentation_settings=augmentation, score_pool_enabled=False,
            )
    with pytest.raises(ValueError, match="Graphormer requires"):
        _validate_graphormer_recipe(
            batch_size=128, align_settings=align,
            candidate_settings={**candidate, "negative_count": 8},
            augmentation_settings=augmentation, score_pool_enabled=False,
        )
    with pytest.raises(ValueError, match="Graphormer requires"):
        _validate_graphormer_recipe(
            batch_size=128, align_settings=align, candidate_settings=candidate,
            augmentation_settings={**augmentation, "edge_mask_mode": "bond_pairs"},
            score_pool_enabled=False,
        )


def test_graphormer_runner_scope_checks_final_train_validation_recipe():
    candidate = {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    }
    relation = {
        "backend": "numba",
        "source_fingerprint": "a" * 64,
        "schema_version": "graphormer-relations-v1",
        "cache_max_bytes": 1024,
    }
    runtime = {
        "augmentation": {"edge_mask_mode": "independent_rows", "node_drop_rate": 0.1, "edge_mask_rate": 0.1},
        "train": {"align": {
            "batching": "mass_blocks", "mass_block_size": 32, "batch_size": 128,
            "candidate_supervision": candidate, "score_pool_training": {"enabled": False},
            "weight_averaging": {"enabled": False}, "parent_initialization": {"enabled": False},
            "candidate_distillation": {"enabled": False}, "spectrum_initialization": None,
            "graphormer_relations": relation,
        }},
        "retrieval_validation": {"graphormer_relations": {**relation, "cache_max_bytes": 2048}},
    }
    runner._validate_graphormer_scope(
        runtime, molecule_input="graphormer", candidate_settings=candidate,
        score_pool_settings={"enabled": False},
    )
    broken = copy.deepcopy(runtime)
    broken["augmentation"]["edge_mask_mode"] = "bond_pairs"
    with pytest.raises(ValueError, match="independent_rows"):
        runner._validate_graphormer_scope(
            broken, molecule_input="graphormer", candidate_settings=candidate,
            score_pool_settings={"enabled": False},
        )
    broken = copy.deepcopy(runtime)
    broken["retrieval_validation"]["graphormer_relations"]["source_fingerprint"] = "b" * 64
    with pytest.raises(ValueError, match="settings differ"):
        runner._validate_graphormer_scope(
            broken, molecule_input="graphormer", candidate_settings=candidate,
            score_pool_settings={"enabled": False},
        )


def test_specmol_align_import_remains_available_for_legacy_fixtures():
    assert isinstance(build_formal_alignment(_parent_config()), SpecMolAlignModel)


def test_candidate_cache_cold_warm_disabled_and_pickle_epoch_preserve_rng_and_loss(monkeypatch, tmp_path):
    disabled = make_candidate_dataset(monkeypatch, augment=True)
    graphormer = make_candidate_dataset(monkeypatch, augment=True)
    zero_capacity = make_candidate_dataset(monkeypatch, augment=True)
    settings = _relation_settings()
    graphormer.base.graphormer_settings = settings
    graphormer.base.graphormer_cache = GraphormerRelationCache(settings, max_bytes=1_000_000)
    zero_capacity.base.graphormer_settings = settings
    zero_capacity.base.graphormer_cache = GraphormerRelationCache(settings, max_bytes=0)

    disabled_trace = _candidate_trace(disabled)
    cold_trace = _candidate_trace(graphormer)
    warm_trace = _candidate_trace(graphormer)
    zero_capacity_trace = _candidate_trace(zero_capacity)
    _assert_candidate_trace_equal(disabled_trace, cold_trace)
    _assert_candidate_trace_equal(cold_trace, warm_trace)
    _assert_candidate_trace_equal(cold_trace, zero_capacity_trace)

    restored = pickle.loads(pickle.dumps(graphormer))
    restored_trace = _candidate_trace(restored)
    _assert_candidate_trace_equal(cold_trace, restored_trace)

    # Exercise the production candidate path with Graphormer relations.  The
    # zero-capacity cache still prepares every relation; it only disables
    # retention, so loss equivalence covers cache cold/warm behavior rather
    # than a separate no-relations fallback.
    loss_definition = _graphormer_config()
    loss_definition["graphormer"]["dropout_rate"] = 0.2
    loss_definition["align"]["dropout_rate"] = 0.2
    reference_model = build_formal_alignment(loss_definition)
    reference_state = copy.deepcopy(reference_model.state_dict())

    def loss_and_gradients(dataset, batch, root):
        model = build_formal_alignment(loss_definition)
        model.load_state_dict(reference_state)
        loader = DataLoader(dataset, batch_size=len(dataset), collate_fn=candidate_align_collate_fn)
        trainer = CandidateTrainerAlign(
            model, loader, None, torch.device("cpu"), save_dir=str(root), candidate_loss_weight=1.0
        )
        trainer._candidate_seen = torch.zeros(len(dataset), dtype=torch.long)
        trainer._candidate_counts = torch.zeros(len(dataset), dtype=torch.long)
        trainer._candidate_sample_hash = hashlib.sha256()
        trainer._candidate_query_order = []
        trainer._candidate_batch_sizes = []
        trainer._candidate_loss_sum = 0.0
        trainer._distillation_loss_sum = 0.0
        trainer._adduct_order_hash = hashlib.sha256()
        trainer._condition_order_hash = hashlib.sha256()
        trainer._partition_order_hash = hashlib.sha256()
        torch.manual_seed(811)
        model.train()
        loss, count = trainer.training_batch_loss(batch)
        loss.backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        return loss.detach(), count, gradients

    cold_loss, cold_count, cold_gradients = loss_and_gradients(graphormer, cold_trace[1], tmp_path / "cold")
    warm_loss, warm_count, warm_gradients = loss_and_gradients(graphormer, warm_trace[1], tmp_path / "warm")
    zero_loss, zero_count, zero_gradients = loss_and_gradients(
        zero_capacity, zero_capacity_trace[1], tmp_path / "zero_capacity"
    )
    assert cold_count == warm_count == zero_count == len(cold_trace[0])
    assert torch.equal(cold_loss, warm_loss) and torch.equal(cold_loss, zero_loss)
    assert cold_gradients.keys() == warm_gradients.keys() == zero_gradients.keys()
    for name in cold_gradients:
        assert torch.equal(cold_gradients[name], warm_gradients[name])
        assert torch.equal(cold_gradients[name], zero_gradients[name])
