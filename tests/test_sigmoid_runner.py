import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import run_massspecgym_v15 as runner
from SpecEmbedding.loss_align import LEGACY_INBATCH_LOSS


def _runtime_config(*, sigmoid=True):
    model = {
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
    align = {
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
    if sigmoid:
        model["inbatch_sigmoid"] = {
            "reduction": "positive_mean_negative_sum",
            "bias_initialization": "first_train_batch_root",
            "calibration_steps": 80,
        }
        align["inbatch_loss"] = "positive_mean_sigmoid"
    return {
        "general": {"seed": 42},
        "model": model,
        "train": {"align": align},
        "fulltrain": {
            "v15": {
                "graph_policy": "rdkit_sanitized",
                "alignment_seed": 42,
            },
            "candidate_types": ["mass"],
            "expected_counts": {"train": 194119, "val": 19429, "test": 17556},
            "exclude_val_query_indices": [7686, 7687, 7688, 8464, 8465, 8466],
        },
    }


def _args(tmp_path, **overrides):
    values = {
        "output_root": tmp_path,
        "source_dir": tmp_path / "sources",
        "legacy_tsv": tmp_path / "legacy.tsv",
        "gpu": 0,
        "device": "cuda:0",
        "gpus": None,
        "molecule_input": "gine",
        "optimize_alignment": True,
        "checkpoint_model_config": True,
        "prepared_data": tmp_path / "prepared",
        "prepared_validation_index": tmp_path / "validation.pt",
        "alignment_training_candidates": tmp_path / "candidate_input.json",
        "alignment_batching": None,
        "alignment_mol_augmentation": None,
        "baseline_checkpoint": tmp_path / "parent.pth",
        "validation_graph_cache": None,
        "spectrum_metadata_cache": None,
        "baseline_spectrum_metadata_cache": None,
        "spectrum_condition_cache": None,
        "baseline_spectrum_condition_cache": None,
        "spectrum_target_cache": None,
        "spectrum_pretraining_input": None,
        "prepared_spectrum_pretraining": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_legacy_config_keeps_implicit_objective_and_a29_fields_are_transparent(tmp_path):
    runtime = _runtime_config(sigmoid=False)
    loss, settings = runner._validate_a29_scope(_args(tmp_path), runtime)
    assert loss == LEGACY_INBATCH_LOSS
    assert settings is None
    assert "inbatch_sigmoid" not in runtime["model"]
    assert "inbatch_loss" not in runtime["train"]["align"]


def test_a29_binding_is_paired_and_runtime_fields_are_not_rewritten(tmp_path):
    runtime = _runtime_config()
    before = copy.deepcopy(runtime)
    loss, settings = runner._validate_a29_scope(_args(tmp_path), runtime)
    assert loss == "positive_mean_sigmoid"
    assert settings == before["model"]["inbatch_sigmoid"]
    assert runtime == before


def test_a29_commands_forward_complete_candidate_and_baseline_inputs(tmp_path):
    args = _args(tmp_path)
    stages = runner.commands(args)
    assert [stage["name"] for stage in stages] == [
        "import_v15", "import_validation", "baseline_validation", "alignment42",
    ]
    baseline = stages[2]["command"]
    alignment = stages[3]["command"]
    assert "--checkpoint-model-config" in baseline
    assert "--candidate-training-input" in alignment
    assert alignment[alignment.index("--candidate-training-input") + 1] == str(
        tmp_path / "candidate_training_input.json"
    )
    assert "--formal-fulltrain" in alignment
    assert "--validation-index" in alignment


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("optimize_alignment", False, "fresh formal alignment optimization"),
        ("molecule_input", "fingerprint", "plain GINE"),
        ("prepared_data", None, "prepared_data"),
        ("prepared_validation_index", None, "prepared_validation_index"),
        ("alignment_training_candidates", None, "alignment_training_candidates"),
        ("spectrum_metadata_cache", Path("metadata"), "metadata_cache"),
    ],
)
def test_a29_scope_rejects_incomplete_or_incompatible_modes(tmp_path, field, value, message):
    with pytest.raises(ValueError, match=message):
        runner._validate_a29_scope(_args(tmp_path, **{field: value}), _runtime_config())


@pytest.mark.parametrize("side", ["model", "train"])
def test_a29_binding_rejects_one_sided_activation(tmp_path, side):
    runtime = _runtime_config()
    if side == "model":
        runtime["train"]["align"].pop("inbatch_loss")
        expected = "train.align.inbatch_loss"
    else:
        runtime["model"].pop("inbatch_sigmoid")
        expected = "model.inbatch_sigmoid"
    with pytest.raises(ValueError, match=expected):
        runner._validate_a29_scope(_args(tmp_path), runtime)


def test_a29_binding_rejects_non_gine_model_tag(tmp_path):
    runtime = _runtime_config()
    runtime["model"]["type"] = "fingerprint"
    with pytest.raises(ValueError, match="plain GINE"):
        runner._validate_a29_scope(_args(tmp_path), runtime)


@pytest.mark.parametrize(
    "change",
    [
        lambda runtime: runtime["train"]["align"].update(
            score_pool_training={"enabled": True}
        ),
        lambda runtime: runtime["train"]["align"].update(
            weight_averaging={"enabled": True}
        ),
        lambda runtime: runtime.update(simulation_subset={"enabled": True}),
        lambda runtime: runtime["model"].update(spectrum_conditioning={}),
    ],
)
def test_a29_scope_rejects_registered_incompatible_features(tmp_path, change):
    runtime = _runtime_config()
    change(runtime)
    with pytest.raises(ValueError, match="A29|plain GINE|SWA|score-pool|simulation"):
        runner._validate_a29_scope(_args(tmp_path), runtime)


def test_params_only_exposes_an_inactive_a29_preset():
    params = yaml.safe_load((Path(__file__).parents[1] / "params.yaml").read_text())
    assert "inbatch_sigmoid" not in params["model"]
    assert "inbatch_loss" not in params["train"]["align"]
    assert params["inbatch_sigmoid_preset"] == {
        "reduction": "positive_mean_negative_sum",
        "bias_initialization": "first_train_batch_root",
        "calibration_steps": 80,
    }
