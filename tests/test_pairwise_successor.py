"""Configuration-only checks for the A34 successor recipe."""

import copy

import pytest
import yaml

from SpecEmbedding.utils.alignment_successor import (
    _A34_PAIRWISE_SETTINGS,
    pairwise_attention_successor_configuration,
)
from SpecEmbedding.utils.graph_augmentation import validate_edge_mask_mode

A12_MODEL = {
    "spec_encoder": {
        "embedding_dim": 512,
        "n_head": 16,
        "n_layer": 4,
        "dim_feedward": 512,
        "dim_target": 512,
        "feedward_activation": "selu",
    },
    "mol_encoder": {
        "emb_dim": 128,
        "n_layers": 4,
        "dropout_rate": 0.2,
        "size_feature_dim": 32,
        "norm_type": "layernorm",
        "norm_eps": 1e-5,
        "graph_policy": "rdkit_sanitized",
    },
    "align": {"final_dim": 512, "dropout_rate": 0.2, "tau": 0.07},
}
A12_ALIGN = {
    "metric_for_best": "validation_top1_then_mrr",
    "batching": "mass_blocks",
    "mass_block_size": 32,
    "batch_size": 128,
    "epochs_stage1": 50,
    "epochs_stage2": 100,
    "graph_cache_size": 10000,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "patience": 5,
    "num_workers": 4,
    "candidate_supervision": {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    },
}
A12_AUGMENTATION = {
    "prob": 0.5,
    "removal_max": 0.2,
    "removal_intensity": 0.3,
    "rate_intensity": 0.15,
    "node_drop_rate": 0.1,
    "edge_mask_rate": 0.1,
}
GPU_SETTINGS = {
    "min_free_mib": 12000,
    "max_utilization": 100,
    "poll_seconds": 30,
    "hold_seconds": 120,
}


def _a12_configuration():
    return {
        "general": {"seed": 42, "save_dir": "/tmp/a12-source/checkpoints"},
        "data": {
            "dataset_type": "massspecgym",
            "data_path": "/tmp/a12-source/data",
            "cache_path": "/tmp/a12-source/cache",
            "raw_path": "/tmp/a12-source/raw",
            "candidates_path": "/tmp/a12-source/candidates",
            "cid_smiles_path": "/tmp/a12-source/candidates/CID-SMILES",
            "pubchem_cache_path": "/tmp/a12-source/pubchem-cache",
            "tokenizer": {"max_len": 100, "show_progress_bar": True},
        },
        "augmentation": copy.deepcopy(A12_AUGMENTATION),
        "model": copy.deepcopy(A12_MODEL),
        "train": {
            "pretrain": {"batch_size": 512, "epochs": 50, "lr": 7.5e-5, "weight_decay": 0.1},
            "align": copy.deepcopy(A12_ALIGN),
        },
        "retrieval_validation": {"spec_batch_size": 128},
        "fulltrain": {
            "v15": {"alignment_seed": 42},
            "min_free_mib": 10000,
            "max_utilization": 100,
            "poll_seconds": 30,
            "hold_seconds": 120,
        },
        "storage": {"root": "/tmp/a12-source"},
    }


def _selection(runtime):
    return {
        "model_config": copy.deepcopy(runtime["model"]),
        "training_config": copy.deepcopy(runtime["train"]["align"]),
        "config_snapshot": {"augmentation": copy.deepcopy(runtime["augmentation"])},
    }


def _storage_template(tmp_path):
    root = tmp_path / "independent-a34-storage"
    return {
        "storage": {"root": str(root)},
        "general": {"save_dir": str(root / "runs/a34/checkpoints")},
        "data": {
            "data_path": str(root / "data"),
            "cache_path": str(root / "runtime/a34/cache"),
            "raw_path": str(root / "raw"),
            "candidates_path": str(root / "candidates"),
            "cid_smiles_path": str(root / "candidates/CID-SMILES"),
            "pubchem_cache_path": str(root / "runtime/a34/pubchem-cache"),
        },
    }


def _make_successor(runtime, selection, storage_template, gpu_settings=None, pair_settings=None):
    return pairwise_attention_successor_configuration(
        runtime,
        selection,
        _A34_PAIRWISE_SETTINGS if pair_settings is None else pair_settings,
        GPU_SETTINGS if gpu_settings is None else gpu_settings,
        storage_template=storage_template,
    )


def test_pairwise_successor_copies_a12_and_passes_train_align_guard(tmp_path):
    runtime = _a12_configuration()
    selection = _selection(runtime)
    storage_template = _storage_template(tmp_path)
    original_runtime = copy.deepcopy(runtime)
    successor = _make_successor(runtime, selection, storage_template)

    expected = copy.deepcopy(runtime)
    expected["model"]["spec_encoder"]["pairwise_attention"] = _A34_PAIRWISE_SETTINGS
    expected["augmentation"]["edge_mask_mode"] = "independent_rows"
    expected["fulltrain"].update(GPU_SETTINGS)
    expected["storage"] = storage_template["storage"]
    expected["general"]["save_dir"] = storage_template["general"]["save_dir"]
    expected["data"].update(storage_template["data"])
    assert successor == expected
    assert runtime == original_runtime
    assert successor["train"] == runtime["train"]
    assert successor["retrieval_validation"] == runtime["retrieval_validation"]
    assert successor["storage"]["root"] != runtime["storage"]["root"]
    assert all(value.startswith(storage_template["storage"]["root"]) for value in (
        successor["general"]["save_dir"], successor["data"]["data_path"],
        successor["data"]["cache_path"],
    ))

    from train_align import _validate_pairwise_attention_recipe

    align = successor["train"]["align"]
    assert _validate_pairwise_attention_recipe(
        model_settings=successor["model"],
        align_settings=align,
        batch_size=align["batch_size"],
        lr=align["lr"],
        seed=successor["general"]["seed"],
        expected_seed=successor["fulltrain"]["v15"]["alignment_seed"],
        retrieval_spec_batch_size=successor["retrieval_validation"]["spec_batch_size"],
        tokenizer_max_len=successor["data"]["tokenizer"]["max_len"],
        augmentation_settings=successor["augmentation"],
        formal_fulltrain=True,
        retrieval_bound=True,
        fresh_spectrum=True,
        fresh_alignment=True,
        candidate_input_bound=True,
        additional_mechanism=False,
        require_selection_metadata=False,
    )


def test_pairwise_successor_expands_only_the_historical_edge_mask_default(tmp_path):
    runtime = _a12_configuration()
    selection = _selection(runtime)
    storage_template = _storage_template(tmp_path)
    assert validate_edge_mask_mode(None) == validate_edge_mask_mode("independent_rows")

    explicit_runtime = copy.deepcopy(runtime)
    explicit_runtime["augmentation"]["edge_mask_mode"] = "independent_rows"
    explicit_selection = _selection(explicit_runtime)
    assert _make_successor(runtime, selection, storage_template) == _make_successor(
        explicit_runtime, explicit_selection, storage_template
    )

    incompatible_runtime = copy.deepcopy(runtime)
    incompatible_runtime["augmentation"]["edge_mask_mode"] = "bond_pairs"
    with pytest.raises(ValueError, match="A12 graph-augmentation behavior"):
        _make_successor(
            incompatible_runtime, _selection(incompatible_runtime), storage_template
        )


def test_pairwise_successor_rejects_extra_training_mechanisms(tmp_path):
    runtime = _a12_configuration()
    runtime["train"]["align"]["parent_initialization"] = {"enabled": True}
    selection = _selection(runtime)
    with pytest.raises(ValueError, match="unmodified A12 training recipe"):
        _make_successor(runtime, selection, _storage_template(tmp_path))


def test_pairwise_successor_revalidates_gpu_admission_without_weakening_it(tmp_path):
    runtime = _a12_configuration()
    selection = _selection(runtime)
    storage_template = _storage_template(tmp_path)
    successor = _make_successor(runtime, selection, storage_template)
    assert successor["fulltrain"]["min_free_mib"] == 12000

    weaker_policy = {**GPU_SETTINGS, "min_free_mib": 9999}
    with pytest.raises(ValueError, match="at least 10000 MiB per GPU"):
        _make_successor(runtime, selection, storage_template, gpu_settings=weaker_policy)


def test_pairwise_preset_is_explicit_and_inactive_by_default():
    with open("params.yaml", encoding="utf-8") as source:
        params = yaml.safe_load(source)

    assert params["pairwise_attention_encoder"] == _A34_PAIRWISE_SETTINGS
    assert "pairwise_attention" not in params["model"]["spec_encoder"]
