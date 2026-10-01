"""Tiny synthetic checks for the A34 alignment training protocol guard."""

from __future__ import annotations

import copy
from unittest.mock import Mock

import pytest

import train_align as entry
from SpecEmbedding.config import ConfigObject


def pairwise_model_settings() -> dict:
    return {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 512,
            "n_head": 16,
            "n_layer": 4,
            "dim_feedward": 512,
            "dim_target": 512,
            "feedward_activation": "selu",
            "pairwise_attention": {
                "fourier_dim": 8,
                "hidden_dim": 4,
                "min_wavelength": 0.1,
                "max_wavelength": 1000.0,
                "init_seed": 34042,
                "initialization": "zero_head_projection",
                "max_tokens": 100,
                "max_batch_size": 128,
            },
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


def alignment_settings() -> dict:
    return {
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "batch_size": 128,
        "batching": "mass_blocks",
        "mass_block_size": 32,
        "epochs_stage1": 50,
        "epochs_stage2": 100,
        "patience": 5,
        "metric_for_best": "validation_top1_then_mrr",
        "candidate_supervision": {
            "enabled": True,
            "negative_count": 16,
            "loss_weight": 2,
        },
    }


def full_selection_metadata() -> dict:
    exclusions = [7686, 7687, 7688, 8464, 8465, 8466]
    return {
        "dataset_type": "massspecgym",
        "exclude_val_query_indices": exclusions,
        "fulltrain_audit": {
            "formal_fulltrain": True,
            "formal_profile": False,
            "simulation_subset": None,
            "dataset_version": "1.5",
            "dataset_manifest_sha256": "a" * 64,
            "expected_epoch_counts": {"train": 194119, "val": 19423},
            "label_identity": "2D InChIKey connectivity",
            "validation_exclusion_report": {"query_indices": exclusions},
        },
    }


def augmentation_settings() -> dict:
    return {
        "prob": 0.5,
        "removal_max": 0.2,
        "removal_intensity": 0.3,
        "rate_intensity": 0.15,
        "node_drop_rate": 0.1,
        "edge_mask_rate": 0.1,
        "edge_mask_mode": "independent_rows",
    }


def retrieval_validator(spec_batch_size=128):
    validator = object.__new__(entry.AlignmentRetrievalValidator)
    validator.settings = {"spec_batch_size": spec_batch_size}
    return validator


def recipe_kwargs(**overrides):
    values = {
        "model_settings": pairwise_model_settings(),
        "align_settings": alignment_settings(),
        "batch_size": 128,
        "lr": 1e-4,
        "seed": 42,
        "expected_seed": 42,
        "retrieval_spec_batch_size": 128,
        "tokenizer_max_len": 100,
        "augmentation_settings": augmentation_settings(),
        "formal_fulltrain": True,
        "retrieval_bound": True,
        "fresh_spectrum": True,
        "fresh_alignment": True,
        "candidate_input_bound": True,
        "additional_mechanism": False,
        "selection_metadata": full_selection_metadata(),
    }
    values.update(overrides)
    return values


def test_pairwise_recipe_accepts_only_the_registered_fresh_protocol():
    assert entry._validate_pairwise_attention_recipe(**recipe_kwargs()) is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 64},
        {"lr": 2e-4},
        {"seed": 17},
        {"expected_seed": 43},
        {"retrieval_spec_batch_size": 129},
        {"formal_fulltrain": False},
        {"retrieval_bound": False},
        {"fresh_spectrum": False},
        {"fresh_alignment": False},
        {"candidate_input_bound": False},
        {"additional_mechanism": True},
        {"selection_metadata": None},
    ],
)
def test_pairwise_recipe_rejects_protocol_drift(overrides):
    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry._validate_pairwise_attention_recipe(**recipe_kwargs(**overrides))


def test_pairwise_recipe_rejects_sampling_and_oversized_spectrum_batch():
    sampled = alignment_settings()
    sampled["candidate_supervision"]["sampling"] = {"kind": "synthetic"}
    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry._validate_pairwise_attention_recipe(**recipe_kwargs(align_settings=sampled))

    oversized = pairwise_model_settings()
    oversized["spec_encoder"]["pairwise_attention"]["max_batch_size"] = 256
    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry._validate_pairwise_attention_recipe(**recipe_kwargs(model_settings=oversized))

    wrong_weight_decay = alignment_settings()
    wrong_weight_decay["weight_decay"] = 0.01
    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry._validate_pairwise_attention_recipe(**recipe_kwargs(align_settings=wrong_weight_decay))

    wrong_tau = pairwise_model_settings()
    wrong_tau["align"]["tau"] = 0.1
    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry._validate_pairwise_attention_recipe(**recipe_kwargs(model_settings=wrong_tau))

    wrong_augmentation = augmentation_settings()
    wrong_augmentation["edge_mask_rate"] = 0.2
    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry._validate_pairwise_attention_recipe(**recipe_kwargs(augmentation_settings=wrong_augmentation))


def test_legacy_model_does_not_activate_pairwise_recipe_guard():
    assert entry._validate_pairwise_attention_recipe(
        model_settings={"spec_encoder": {"embedding_dim": 8}},
        align_settings={},
        batch_size=2,
        lr=0.5,
        seed=4,
        expected_seed=42,
        retrieval_spec_batch_size=None,
        tokenizer_max_len=None,
        augmentation_settings=None,
        formal_fulltrain=False,
        retrieval_bound=False,
        fresh_spectrum=False,
        fresh_alignment=False,
        candidate_input_bound=False,
    ) is False


def test_direct_train_align_guard_runs_before_any_dataset_construction(monkeypatch, tmp_path):
    settings = {
        "model": pairwise_model_settings(),
        "train": {"align": alignment_settings()},
        "fulltrain": {"v15": {"alignment_seed": 42}},
        "augmentation": augmentation_settings(),
        "data": {"tokenizer": {"max_len": 100}},
    }
    monkeypatch.setattr(entry, "config", ConfigObject(settings))
    dataset_calls = []
    monkeypatch.setattr(entry, "CandidateAlignDataset", lambda *a, **k: dataset_calls.append("candidate"))

    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry.train_align(
            train_data={},
            train_keys=[],
            val_data={},
            val_keys=[],
            spec_encoder=None,
            batch_size=64,
            lr=1e-4,
            save_dir=str(tmp_path / "run"),
            seed=42,
            formal_fulltrain=True,
            retrieval_validator=retrieval_validator(),
            training_candidates=object(),
            candidate_input_receipt={},
            selection_metadata=full_selection_metadata(),
        )

    assert dataset_calls == []
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "direct_bindings",
    [
        {"formal_fulltrain": False, "retrieval_validator": retrieval_validator(),
         "selection_metadata": full_selection_metadata()},
        {"formal_fulltrain": True, "retrieval_validator": None,
         "selection_metadata": full_selection_metadata()},
        {"formal_fulltrain": True, "retrieval_validator": retrieval_validator(),
         "selection_metadata": {"dataset_type": "massspecgym"}},
        {"formal_fulltrain": True, "retrieval_validator": retrieval_validator(spec_batch_size=129),
         "selection_metadata": full_selection_metadata()},
    ],
)
def test_direct_train_align_requires_formal_retrieval_and_full_audit(monkeypatch, tmp_path, direct_bindings):
    settings = {
        "model": pairwise_model_settings(),
        "train": {"align": alignment_settings()},
        "fulltrain": {"v15": {"alignment_seed": 42}},
        "augmentation": augmentation_settings(),
        "data": {"tokenizer": {"max_len": 100}},
    }
    monkeypatch.setattr(entry, "config", ConfigObject(settings))
    with pytest.raises(ValueError, match="pairwise_attention requires"):
        entry.train_align(
            train_data={},
            train_keys=[],
            val_data={},
            val_keys=[],
            spec_encoder=None,
            batch_size=128,
            lr=1e-4,
            save_dir=str(tmp_path / "run"),
            seed=42,
            formal_fulltrain=direct_bindings["formal_fulltrain"],
            retrieval_validator=direct_bindings["retrieval_validator"],
            training_candidates=object(),
            candidate_input_receipt={},
            selection_metadata=direct_bindings["selection_metadata"],
        )
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("batch_size, retrieval_batch_size", [(64, 128), (128, 129)])
def test_cli_guard_rejects_before_loading_candidate_or_creating_output(
    monkeypatch, tmp_path, batch_size, retrieval_batch_size
):
    settings = copy.deepcopy(entry.config.to_dict())
    settings["model"] = pairwise_model_settings()
    settings["train"]["align"].update(alignment_settings())
    settings["train"]["align"]["parent_initialization"] = {"enabled": False}
    settings["augmentation"] = augmentation_settings()
    settings["retrieval_validation"]["spec_batch_size"] = retrieval_batch_size
    monkeypatch.setattr(entry, "config", ConfigObject(settings))
    candidate_reader = Mock(side_effect=AssertionError("candidate input must not be loaded"))
    monkeypatch.setattr(entry, "read_candidate_training_input", candidate_reader)
    save_path = tmp_path / "formal-run"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_align.py",
            "--dataset_type",
            "massspecgym",
            "--save_dir",
            str(save_path),
            "--batch_size",
            str(batch_size),
            "--seed",
            "42",
            "--formal-fulltrain",
            "--validation-index",
            str(tmp_path / "validation-index.json"),
            "--candidate-training-input",
            str(tmp_path / "natural-candidates.json"),
            "--exclude-val-query-indices",
            "7686",
            "7687",
            "7688",
            "8464",
            "8465",
            "8466",
        ],
    )

    with pytest.raises(SystemExit) as raised:
        entry.main()

    assert raised.value.code == 2
    candidate_reader.assert_not_called()
    assert not save_path.exists()
