import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import SpecEmbedding.utils.a35_ce_sensitivity as ce_sensitivity
from SpecEmbedding.utils.a35_ce_sensitivity import (
    CONTROL_SCHEMA,
    DISPATCHER_COMMIT,
    FULL_DATASET_COUNTS,
    FULL_VALIDATION_QUERIES,
    SCIENTIFIC_COMMIT,
    VALIDATION_EXCLUSIONS,
    CESensitivityError,
    MedianKnownCEValidationSpectra,
    _control_descriptor,
    _metric_pair,
    derive_train_known_ce_median,
    median_override_arrays,
    validate_completion_audit,
)
from SpecEmbedding.utils.retrieval_validation import retrieval_metrics


class _Metadata:
    def __init__(self, values, known, *, split="train", provenance=None):
        self.collision_energy = np.asarray(values, dtype=np.float32)
        self.collision_energy_known = np.asarray(known, dtype=np.bool_)
        self.rows = []
        for value, is_known in zip(values, known, strict=True):
            self.rows.append({
                "collision_energy_known": bool(is_known),
                "collision_energy_raw": float(value) if is_known else None,
            })
        self.provenance = provenance or {"split": split}


class _Spectra:
    def __init__(self, values, known):
        self.collision_energy = np.asarray(values, dtype=np.float32)
        self.collision_energy_known = np.asarray(known, dtype=np.bool_)

    def __len__(self):
        return len(self.collision_energy)

    def __getitem__(self, index):
        return {
            "query": index,
            "collision_energy": float(self.collision_energy[index]),
            "collision_energy_known": bool(self.collision_energy_known[index]),
        }


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_record(path, digest):
    return {"path": str(path.resolve()), "sha256": digest}


def _completion_fixture(tmp_path):
    run_root = tmp_path / "run"
    stage_root = run_root / "alignment42_topk256"
    stage_root.mkdir(parents=True)
    manifest = run_root / "inputs_and_commands.json"
    source_config = tmp_path / "source_params.yaml"
    dataset_manifest = tmp_path / "dataset_manifest.json"
    config = tmp_path / "params_r2.yaml"
    index = tmp_path / "validation_index.pt"
    selection = stage_root / "alignment_selection.json"
    checkpoint = stage_root / "best_model_stage2.pth"
    candidate = tmp_path / "candidate_training_input.json"
    manifest_sha = _write(manifest, json.dumps({
        "git_commit": SCIENTIFIC_COMMIT, "device": "cuda:0", "gpu": 0,
    }))
    source_config_sha = _write(source_config, "source: fixed\n")
    dataset_manifest_sha = _write(dataset_manifest, "dataset: fixed\n")
    ce_settings = {
        "schema": "msalign_v2_ce_only_v1",
        "collision_energy_dim": 64,
        "collision_energy_encoding": "sinusoidal",
        "collision_energy_input": "raw_reported_float32",
        "collision_energy_scale_divisor": 100.0,
        "collision_energy_unknown_policy": "learned",
        "collision_energy_unknown_std": 0.02,
        "initialization_seed": 3500042,
    }
    model_config = {
        "spec_encoder": {
            "embedding_dim": 512, "n_head": 16, "n_layer": 4,
            "dim_feedward": 512, "dim_target": 512, "feedward_activation": "selu",
        },
        "mol_encoder": {
            "emb_dim": 128, "n_layers": 4, "dropout_rate": 0.2,
            "size_feature_dim": 32, "norm_type": "layernorm", "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 512, "dropout_rate": 0.2, "tau": 0.07},
        "spectrum_conditioning": ce_settings,
    }
    runtime_config = {
        "model": model_config,
        "data": {"tokenizer": {"max_len": 100, "show_progress_bar": False}},
        "fulltrain": {
            "expected_counts": FULL_DATASET_COUNTS,
            "exclude_val_query_indices": VALIDATION_EXCLUSIONS,
        },
        "retrieval_validation": {"top_k": [1, 5, 10, 20]},
    }
    config_sha = _write(config, yaml.safe_dump(runtime_config, sort_keys=False))
    index_sha = _write(index, "synthetic validation index")
    checkpoint_sha = _write(checkpoint, "synthetic selected checkpoint")
    baseline_checkpoint = tmp_path / "baseline_stage2.pth"
    baseline_sha = _write(baseline_checkpoint, "synthetic baseline checkpoint")
    candidate_sha = _write(candidate, json.dumps({
        "schema_version": 1, "state": "verified_training_candidates",
    }))

    condition_root = tmp_path / "condition_cache"
    condition_root.mkdir()
    condition_hashes = {
        name: _write(condition_root / name, f"{name} synthetic\n")
        for name in ("manifest.json", "audit.json", "train.json", "val.json")
    }
    source = {
        "schema_version": 1,
        "expected_counts": FULL_DATASET_COUNTS,
        "exclude_val_query_indices": VALIDATION_EXCLUSIONS,
        "tokenizer_config": runtime_config["data"]["tokenizer"],
        "settings": ce_settings,
        "dataset_manifest_sha256": "1" * 64,
        "collision_energy_source": "original_tsv_collision_energy_text_parsed_float64",
        "construction_sha256": "2" * 64,
        "split_sha256": "3" * 64,
        "versions": {"numpy": "2.0.0"},
    }
    condition_receipts = {
        split: {
            "directory": str(condition_root.resolve()),
            "split": split,
            "source": source,
            "manifest_sha256": condition_hashes["manifest.json"],
            "audit_sha256": condition_hashes["audit.json"],
            "payload_sha256": condition_hashes[f"{split}.json"],
        }
        for split in ("train", "val")
    }
    selection_document = {
        "seed": 42,
        "model_config": model_config,
        "candidate_training_input": _file_record(candidate, candidate_sha),
        "spectrum_condition_metadata": condition_receipts,
    }
    selection_sha = _write(selection, json.dumps(selection_document))

    graph_root = tmp_path / "graph_cache"
    graph_root.mkdir()
    graph_manifest_sha = _write(graph_root / "manifest.json", "graph manifest")
    graph_audit_sha = _write(graph_root / "audit.json", "graph audit")
    graph_receipt = {
        "directory": str(graph_root.resolve()),
        "manifest_sha256": graph_manifest_sha,
        "audit_sha256": graph_audit_sha,
        "provenance": {"dataset_manifest_sha256": "1" * 64},
        "files": {},
    }

    dispatch_receipt = tmp_path / "dispatch_receipt.json"
    dispatch_sha = _write(dispatch_receipt, '{"state":"complete"}\n')
    artifacts = {
        str(path.resolve()): digest
        for path, digest in (
            (manifest, manifest_sha), (config, config_sha), (index, index_sha),
            (selection, selection_sha), (checkpoint, checkpoint_sha), (candidate, candidate_sha),
            *((condition_root / name, digest) for name, digest in condition_hashes.items()),
        )
    }
    report = {
        "run": str(run_root.resolve()),
        "source_commit": SCIENTIFIC_COMMIT,
        "state": "complete_validation_audit",
        "selected_epoch": 7,
        "selected_metrics": {"top1": 0.1, "mrr": 0.2},
        "full_epoch_counts": {"train": 194119, "val": FULL_VALIDATION_QUERIES},
        "test_evaluated_by_this_audit": False,
        "validation_graph_cache": graph_receipt,
        "spectrum_condition_metadata": condition_receipts,
        "artifact_sha256": artifacts,
        "completion_evidence": {
            "schema": "a35-completion-audit-v1",
            "execution_mode": "a35_single_stage_dispatch",
            "runner_status_json_present": False,
            "promotion_performed": False,
            "test_used": False,
            "source_commits": {"scientific": SCIENTIFIC_COMMIT, "dispatcher": DISPATCHER_COMMIT},
            "derived_status_view_sha256": "2" * 64,
            "derived_status_evidence_sha256": {str(dispatch_receipt.resolve()): dispatch_sha},
            "gpu_binding": {
                "physical_index": 0, "gpu_uuid": "GPU-synthetic", "logical_device": "cuda:0",
                "min_free_mib": 10000, "max_utilization": 100,
                "poll_seconds": 30, "hold_seconds": 120,
                "state": "verified_same_physical_gpu",
            },
            "dispatch_stages": [],
            "bindings": {
                "run_root": str(run_root.resolve()),
                "manifest": _file_record(manifest, manifest_sha),
                "source_config": _file_record(source_config, source_config_sha),
                "runtime_config": _file_record(config, config_sha),
                "dataset_manifest": _file_record(dataset_manifest, dataset_manifest_sha),
                "validation_index": {**_file_record(index, index_sha), "queries": FULL_VALIDATION_QUERIES},
                "selection": _file_record(selection, selection_sha),
                "selected_checkpoint": {
                    **_file_record(checkpoint, checkpoint_sha), "selected_epoch": 7,
                },
                "baseline_checkpoint": _file_record(baseline_checkpoint, baseline_sha),
                "candidate_training_input": _file_record(candidate, candidate_sha),
                "validation_graph_cache": graph_receipt,
                "validation_fingerprint_cache": None,
                "training_fingerprint_cache": None,
                "spectrum_metadata": None,
                "spectrum_condition_metadata": condition_receipts,
                "candidate_training": None,
            },
        },
    }
    audit_path = tmp_path / "completion_audit.json"
    audit_path.write_text(json.dumps(report), encoding="utf-8")
    explicit = {
        "completion_audit_path": audit_path,
        "config_path": config,
        "validation_index_path": index,
        "selection_path": selection,
        "checkpoint_path": checkpoint,
        "condition_cache_path": condition_root,
        "graph_cache_path": graph_root,
    }
    return report, explicit


def test_train_raw_median_is_cast_once_after_float64_median_and_skips_unknown():
    raw_values = (0.047951187531071526, 0.047951190808671246, np.nan)
    metadata = _Metadata(raw_values, (True, True, False))
    metadata.provenance["split"] = "train"

    evidence = derive_train_known_ce_median(metadata)

    raw_median = float(np.median(np.asarray(raw_values[:2], dtype=np.float64)))
    float32_median = float(np.float32(raw_median))
    median_after_early_float32 = float(np.median(np.asarray(raw_values[:2], dtype=np.float32)))
    assert evidence["train_queries"] == 3
    assert evidence["train_known_queries"] == 2
    assert evidence["median_raw_float64"] == raw_median
    assert evidence["median_input_float32"] == float32_median
    assert float32_median != median_after_early_float32
    assert evidence["source"] == "canonical_train_cache_rows.collision_energy_raw_known_only"


def test_known_validation_only_replacement_keeps_unknown_and_source_immutable():
    values = np.asarray([12.0, np.nan, 30.0], dtype=np.float32)
    known = np.asarray([True, False, True], dtype=np.bool_)
    original_values, original_known = values.copy(), known.copy()

    controlled_values, controlled_known = median_override_arrays(values, known, np.float32(21.5))

    assert controlled_values.tolist()[0] == 21.5
    assert controlled_values.tolist()[2] == 21.5
    assert np.isnan(controlled_values[1])
    assert np.array_equal(controlled_known, known)
    assert not np.shares_memory(controlled_values, values)
    assert not np.shares_memory(controlled_known, known)
    assert np.array_equal(values, original_values, equal_nan=True)
    assert np.array_equal(known, original_known)


def test_dataset_wrapper_preserves_missing_mask_and_does_not_alias_base():
    base = _Spectra([10.0, np.nan, 40.0], [True, False, True])
    base_values, base_known = base.collision_energy.copy(), base.collision_energy_known.copy()

    controlled = MedianKnownCEValidationSpectra(base, 25.0)

    assert controlled[0]["collision_energy"] == 25.0
    assert controlled[0]["collision_energy_known"] is True
    assert np.isnan(controlled[1]["collision_energy"])
    assert controlled[1]["collision_energy_known"] is False
    assert controlled[2]["collision_energy"] == 25.0
    assert not np.shares_memory(controlled.collision_energy, base.collision_energy)
    assert not np.shares_memory(controlled.collision_energy_known, base.collision_energy_known)
    assert np.array_equal(base.collision_energy, base_values, equal_nan=True)
    assert np.array_equal(base.collision_energy_known, base_known)


def test_median_override_rejects_missing_values_that_are_not_nan_and_empty_known_mask():
    with pytest.raises(CESensitivityError, match="canonical known/missing"):
        median_override_arrays([1.0, 2.0], [True, False], 1.5)
    with pytest.raises(CESensitivityError, match="requires known validation CE"):
        median_override_arrays([np.nan], [False], 1.5)


def test_control_descriptor_is_explicit_and_detached_from_cache_provenance(tmp_path):
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    source = {"settings": {"schema": "ce-only"}}
    train = _Metadata([3.0], [True], split="train", provenance={
        "directory": str(cache_root.resolve()), "split": "train", "source": source,
        "manifest_sha256": "a" * 64, "audit_sha256": "b" * 64, "payload_sha256": "c" * 64,
    })
    val = _Metadata([4.0, np.nan], [True, False], split="val", provenance={
        "directory": str(cache_root.resolve()), "split": "val", "source": source,
        "manifest_sha256": "a" * 64, "audit_sha256": "b" * 64, "payload_sha256": "d" * 64,
    })
    before_train, before_val = json.loads(json.dumps(train.provenance)), json.loads(json.dumps(val.provenance))
    median = {"median_raw_float64": 3.0, "median_input_float32": 3.0}

    descriptor = _control_descriptor(
        median_evidence=median,
        train_metadata=train,
        validation_metadata=val,
        validation_mask=np.asarray([True, False]),
    )
    assert descriptor["schema"] == CONTROL_SCHEMA
    assert descriptor["intervention"].startswith("replace_known_validation")
    assert descriptor["validation_known_mask_unchanged"] is True
    descriptor["condition_cache_provenance"]["val"]["source"]["settings"]["schema"] = "mutated"
    assert train.provenance == before_train
    assert val.provenance == before_val


def test_metric_pair_reports_all_validation_and_known_ce_population():
    positive = torch.tensor([[True, False], [True, False], [False, True]])
    candidate_indices = torch.tensor([[0, 1], [0, 1], [0, 1]])
    base_scores = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]], dtype=torch.float32)
    control_scores = torch.tensor([[0.1, 0.9], [0.2, 0.8], [0.8, 0.2]], dtype=torch.float32)
    valid = candidate_indices >= 0
    _, base_ranks = retrieval_metrics(base_scores, positive, valid, (1, 2))
    _, control_ranks = retrieval_metrics(control_scores, positive, valid, (1, 2))
    pair = _metric_pair(
        {"scores": base_scores, "ranks": base_ranks},
        {"scores": control_scores, "ranks": control_ranks},
        {"positive_mask": positive, "candidate_indices": candidate_indices},
        np.asarray([True, False, True]),
        (1, 2),
    )
    assert pair["all_validation"]["queries"] == 3
    assert pair["known_ce_only"]["queries"] == 2
    assert "top1" in pair["all_validation"]["paired_delta_median_minus_original"]
    assert sum(pair["known_ce_only"]["paired_rank_reciprocal_transitions"].get(key, 0)
               for key in ("improved", "unchanged", "worsened")) == 2


def test_completed_audit_must_bind_selected_checkpoint_caches_and_dispatch_receipts(tmp_path):
    report, explicit = _completion_fixture(tmp_path)
    assert set(report["completion_evidence"]) == {
        "schema", "execution_mode", "runner_status_json_present", "derived_status_view_sha256",
        "derived_status_evidence_sha256", "source_commits", "gpu_binding", "dispatch_stages",
        "bindings", "test_used", "promotion_performed",
    }
    assert set(report["completion_evidence"]["bindings"]) == {
        "run_root", "manifest", "source_config", "runtime_config", "dataset_manifest",
        "validation_index", "selection", "selected_checkpoint", "baseline_checkpoint",
        "candidate_training_input", "validation_graph_cache", "validation_fingerprint_cache",
        "training_fingerprint_cache", "spectrum_metadata", "spectrum_condition_metadata",
        "candidate_training",
    }

    binding = validate_completion_audit(report, **explicit)

    assert binding["selected_epoch"] == 7
    assert binding["bindings"]["validation_index"]["queries"] == FULL_VALIDATION_QUERIES
    assert binding["bindings"]["selected_checkpoint"]["path"].endswith("best_model_stage2.pth")


def test_completed_audit_rejects_test_or_tampered_receipt(tmp_path):
    report, explicit = _completion_fixture(tmp_path)
    report["completion_evidence"]["test_used"] = True
    with pytest.raises(CESensitivityError, match="test data"):
        validate_completion_audit(report, **explicit)

    report, explicit = _completion_fixture(tmp_path / "second")
    report["completion_evidence"]["bindings"]["selected_checkpoint"]["sha256"] = "0" * 64
    with pytest.raises(CESensitivityError, match="selected checkpoint SHA"):
        validate_completion_audit(report, **explicit)


def test_completed_audit_rejects_explicit_context_from_another_run(tmp_path):
    report, explicit = _completion_fixture(tmp_path)
    other_config = tmp_path / "other_params.yaml"
    other_config.write_text("runtime: different\n", encoding="utf-8")
    explicit["config_path"] = other_config

    with pytest.raises(CESensitivityError, match="Explicit runtime config differs"):
        validate_completion_audit(report, **explicit)


def test_run_preflight_accepts_fixed_three_split_runtime_and_actual_completion_schema(
    tmp_path, monkeypatch,
):
    report, explicit = _completion_fixture(tmp_path / "audit_inputs")
    data_path = tmp_path / "data"
    data_path.mkdir()
    external_root = tmp_path / "external_storage"
    external_root.mkdir()
    monkeypatch.setattr(ce_sensitivity, "EXTERNAL_STORAGE_ROOT", external_root)

    raw_query_indices = [index for index in range(FULL_DATASET_COUNTS["val"])
                         if index not in set(VALIDATION_EXCLUSIONS)]
    index = {
        "sequences": [None] * FULL_VALIDATION_QUERIES,
        "raw_query_indices": raw_query_indices,
        "dataset_outputs": [],
        "dataset_manifest_sha256": "1" * 64,
    }
    observed = {"index_counts": None, "condition_counts": []}

    def load_index(_path, _data, expected_counts, exclusions, _tokenizer):
        observed["index_counts"] = dict(expected_counts)
        assert expected_counts == FULL_DATASET_COUNTS
        assert exclusions == VALIDATION_EXCLUSIONS
        return index

    monkeypatch.setattr(ce_sensitivity, "load_validation_index", load_index)
    monkeypatch.setattr(ce_sensitivity, "_index_binding", lambda path, _index: {
        "path": str(path), "receipt_sha256": "4" * 64,
        "sha256": "5" * 64, "queries": FULL_VALIDATION_QUERIES,
    })

    selection = json.loads(explicit["selection_path"].read_text(encoding="utf-8"))
    condition_receipts = selection["spectrum_condition_metadata"]

    def make_metadata(split):
        provenance = condition_receipts[split]
        if split == "train":
            values = np.asarray([10.0, 30.0, np.nan], dtype=np.float32)
            known = np.asarray([True, True, False], dtype=np.bool_)
        else:
            known = (np.arange(FULL_VALIDATION_QUERIES) % 2) == 0
            values = np.where(known, np.float32(20.0), np.nan).astype(np.float32)
        rows = [
            {
                "collision_energy_known": bool(is_known),
                "collision_energy_raw": float(value) if is_known else None,
            }
            for value, is_known in zip(values, known, strict=True)
        ]
        return SimpleNamespace(
            provenance=provenance,
            rows=rows,
            collision_energy=values,
            collision_energy_known=known,
        )

    def load_conditions(_data, _cache, split, *, expected_counts, exclusions,
                        tokenizer_config, settings, index=None):
        observed["condition_counts"].append(dict(expected_counts))
        assert expected_counts == FULL_DATASET_COUNTS
        assert exclusions == VALIDATION_EXCLUSIONS
        assert settings["schema"] == "msalign_v2_ce_only_v1"
        assert settings["collision_energy_dim"] == 64
        assert settings["collision_energy_input"] == "raw_reported_float32"
        assert settings["collision_energy_scale_divisor"] == 100.0
        assert settings["collision_energy_unknown_std"] == 0.02
        assert tokenizer_config["max_len"] == 100
        assert (index is not None) is (split == "val")
        return make_metadata(split)

    monkeypatch.setattr(ce_sensitivity, "load_spectrum_condition_cache", load_conditions)
    graph_receipt = report["validation_graph_cache"]
    monkeypatch.setattr(
        ce_sensitivity,
        "load_validation_graph_cache",
        lambda _index_path, _index, _cache: (object(), graph_receipt),
    )

    model = torch.nn.Linear(1, 1)
    model_receipt = {
        "checkpoint_sha256": report["completion_evidence"]["bindings"][
            "selected_checkpoint"]["sha256"],
        "spectrum_condition_metadata": condition_receipts,
    }

    def load_model(_path, device, *, dataset_outputs, dataset_manifest_sha256,
                   tokenizer_config, expected_counts, exclusions):
        assert str(device) == "cuda:0"
        assert dataset_outputs == index["dataset_outputs"]
        assert dataset_manifest_sha256 == index["dataset_manifest_sha256"]
        assert expected_counts == {"train": 194119, "val": FULL_VALIDATION_QUERIES}
        assert exclusions == VALIDATION_EXCLUSIONS
        return model, selection, model_receipt

    monkeypatch.setattr(ce_sensitivity, "load_formal_alignment", load_model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class ReachedValidatorBoundary(Exception):
        pass

    def validator_factory(*args, **kwargs):
        assert args[0] is index
        assert kwargs["spectrum_condition_metadata"].provenance == condition_receipts["val"]
        assert kwargs["graph_cache"] is not None
        raise ReachedValidatorBoundary

    monkeypatch.setattr(ce_sensitivity, "AlignmentRetrievalValidator", validator_factory)
    args = SimpleNamespace(
        completion_audit=explicit["completion_audit_path"],
        config=explicit["config_path"],
        data_path=data_path,
        index=explicit["validation_index_path"],
        selection=explicit["selection_path"],
        checkpoint=explicit["checkpoint_path"],
        spectrum_condition_cache=explicit["condition_cache_path"],
        graph_cache=explicit["graph_cache_path"],
        device="cuda:0",
        output=external_root / "ce_sensitivity",
    )
    monkeypatch.setenv("SPECEMBEDDING_REQUIRE_CUDA", "1")

    with pytest.raises(ReachedValidatorBoundary):
        ce_sensitivity.run_ce_sensitivity(args)

    assert observed["index_counts"] == FULL_DATASET_COUNTS
    assert observed["condition_counts"] == [FULL_DATASET_COUNTS, FULL_DATASET_COUNTS]
