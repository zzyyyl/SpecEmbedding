"""Synthetic CPU tests for the independent A24 subset audit."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import SpecEmbedding.utils.simulation_audit as audit
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, retrieval_metrics
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def _snapshot_fixture(tmp_path):
    index = {
        "protocol": PROTOCOL,
        "raw_query_indices": [11, 27, 44],
        "candidate_indices": torch.arange(4).repeat(3, 1),
        "positive_mask": torch.tensor([[False, True, False, False],
                                        [False, False, True, False],
                                        [True, False, False, False]]),
    }
    scores = torch.tensor([[0.1, 0.9, 0.2, 0.0],
                           [0.1, 0.2, 0.8, 0.0],
                           [0.7, 0.2, 0.1, 0.0]], dtype=torch.float32)
    metrics, ranks = retrieval_metrics(scores, index["positive_mask"], index["candidate_indices"] >= 0)
    snapshot = {
        "scores": scores,
        "ranks": ranks,
        "metrics": metrics,
        "protocol": PROTOCOL,
        "raw_query_indices": index["raw_query_indices"],
    }
    path = tmp_path / "snapshot.pt"
    torch.save(snapshot, path)
    return index, snapshot, path


def test_saved_score_snapshot_recomputes_and_missing_query_is_rejected(tmp_path):
    index, snapshot, path = _snapshot_fixture(tmp_path)
    observed = audit.audit_snapshot(path, index)
    assert observed["queries"] == 3
    damaged = copy.deepcopy(snapshot)
    damaged["raw_query_indices"] = [11, 27]
    torch.save(damaged, path)
    with pytest.raises(ValueError, match="query order/coverage"):
        audit.audit_snapshot(path, index)


def test_trajectory_rejects_wrong_selected_checkpoint_epoch(tmp_path):
    index, snapshot, _ = _snapshot_fixture(tmp_path)
    directory = tmp_path / "alignment42_topk256"
    (directory / "validation_retrieval").mkdir(parents=True)
    (directory / "candidate_stage2_epoch001.pth").write_bytes(b"candidate")
    # The trajectory helper only needs a valid tensor checkpoint; use the same
    # state for the selected and candidate files.
    state = {"weight": torch.tensor([1.0])}
    torch.save(state, directory / "candidate_stage2_epoch001.pth")
    torch.save(state, directory / "best_model_stage2.pth")
    snapshot_path = directory / "validation_retrieval" / "stage2_epoch001.pt"
    torch.save(snapshot, snapshot_path)
    metrics = audit.audit_snapshot(snapshot_path, index)
    history = [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.0, "seconds": 1.0,
                **metrics, "candidate_checkpoint": "candidate_stage2_epoch001.pth"}]
    stage = {
        "retrieval_history": history,
        "stop_epoch": 1,
        "best_epoch": 2,
        "best_val_loss": 1.0,
        "best_retrieval": history[0],
        "metric_for_best": "validation_top1_then_mrr",
        "patience": 5,
        "early_stopped": False,
        "configured_epochs": 1,
        "pareto_frontier": [{"epoch": 1, "checkpoint": "candidate_stage2_epoch001.pth",
                             "metrics": {key: history[0][key] for key in audit.METRICS}}],
    }
    with pytest.raises(ValueError, match="selected epoch"):
        audit.audit_trajectory(directory, index, stage, metrics)


def test_saved_validation_end_to_end_passes_then_rejects_resource_damage(tmp_path):
    index, snapshot, _ = _snapshot_fixture(tmp_path)
    directory = tmp_path / "alignment42_topk256"
    (directory / "validation_retrieval").mkdir(parents=True)
    state = {"weight": torch.tensor([1.0])}
    torch.save(state, directory / "candidate_stage2_epoch001.pth")
    torch.save(state, directory / "best_model_stage2.pth")
    torch.save(snapshot, directory / "validation_retrieval" / "stage2_epoch001.pt")
    metrics = audit.audit_snapshot(directory / "validation_retrieval" / "stage2_epoch001.pt", index)
    history = [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.0, "seconds": 1.0,
                **metrics, "candidate_checkpoint": "candidate_stage2_epoch001.pth"}]
    stage = {
        "retrieval_history": history, "stop_epoch": 1, "best_epoch": 1,
        "best_val_loss": 1.0, "best_retrieval": history[0],
        "metric_for_best": "validation_top1_then_mrr", "patience": 5,
        "early_stopped": False, "configured_epochs": 1,
        "pareto_frontier": [{"epoch": 1, "checkpoint": "candidate_stage2_epoch001.pth",
                             "metrics": {key: history[0][key] for key in audit.METRICS}}],
        "resource_profiles": [{
            "schema_version": 1, "stage": "stage2", "epoch": 1, "device": "cpu",
            "observed_queries": {"train": 5, "val": 3},
            "phase_seconds": {"train": 1.0, "contrastive_validation": 1.0,
                              "retrieval_validation": 1.0, "checkpoint_and_selection": 1.0},
            "epoch_seconds": 4.0, "train_queries_per_second": 5.0,
            "parameter_count": 1, "trainable_parameter_count": 1,
            "cpu_main_process_lifetime_peak_rss_bytes": 1,
            "cuda_peak_allocated_bytes": None, "cuda_peak_reserved_bytes": None,
        }],
    }
    (directory / "resources").mkdir()
    (directory / "resources" / "stage2_epoch001.json").write_text(
        json.dumps(stage["resource_profiles"][0])
    )
    report, _ = audit.audit_saved_validation(directory, index, stage, metrics,
                                             expected_counts={"train": 5, "val": 3}, device="cpu")
    assert report["selected_epoch"] == 1
    stage["resource_profiles"][0]["observed_queries"]["train"] = 4
    with pytest.raises(ValueError, match="timing/count/device"):
        audit.audit_saved_validation(directory, index, stage, metrics,
                                     expected_counts={"train": 5, "val": 3}, device="cpu")


def test_graph_cache_binding_uses_full_index_and_returns_receipt_and_snapshot_fingerprint(tmp_path, monkeypatch):
    dataset_sha = "d" * 64
    full_index = {"protocol": PROTOCOL, "dataset_manifest_sha256": dataset_sha,
                  "mol_smiles": ["CC", "CO"], "mol_identity_2d": ["A", "B"]}
    subset_index = {**full_index, "raw_query_indices": [9]}
    full_path = tmp_path / "full_validation.pt"
    subset_path = tmp_path / "subset_validation.pt"
    torch.save(full_index, full_path)
    torch.save(subset_index, subset_path)
    cache = tmp_path / "graph_cache"
    cache.mkdir()
    (cache / "manifest.json").write_text("manifest")
    (cache / "audit.json").write_text("audit")
    cache_file = cache / "x.bin"
    cache_file.write_bytes(b"x")
    provenance = {"index_sha256": audit._sha(full_path), "dataset_manifest_sha256": dataset_sha,
                  "molecules": 2}
    receipt = {"directory": str(cache.resolve()),
               "manifest_sha256": audit._sha(cache / "manifest.json"),
               "audit_sha256": audit._sha(cache / "audit.json"),
               "provenance": provenance,
               "files": {"x": {"filename": "x.bin", "sha256": audit._sha(cache_file)}}}
    observed = {}

    def fake_load(index_path, index, directory):
        observed["index_path"] = index_path
        observed["index"] = index
        observed["directory"] = directory
        return SimpleNamespace(root=cache, manifest={"provenance": provenance}), receipt

    import SpecEmbedding.utils.retrieval_validation as retrieval_validation
    monkeypatch.setattr(retrieval_validation, "load_validation_graph_cache", fake_load)
    monkeypatch.setattr(audit, "EXPECTED_VALIDATION_MOLECULES", 2)
    result = audit.audit_graph_cache_binding(
        {"validation_graph_cache": receipt}, subset_path, subset_index, dataset_sha,
        full_validation_index_path=full_path,
    )
    assert observed["index_path"] == full_path.resolve()
    assert observed["index"]["mol_smiles"] == full_index["mol_smiles"]
    assert result["receipt"] == receipt
    assert set(result["fingerprint"]) == {"directory", "manifest_sha256", "audit_sha256"}

    damaged = copy.deepcopy(receipt)
    damaged["provenance"]["index_sha256"] = audit._sha(subset_path)
    with pytest.raises(ValueError, match="full index"):
        audit.audit_graph_cache_binding(
            {"validation_graph_cache": damaged}, subset_path, subset_index, dataset_sha,
            full_validation_index_path=full_path,
        )


def _candidate_fixture():
    metadata = {
        "candidate_indices": np.asarray([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1, 2], [0, 1, 2]], dtype=np.int16),
        "positive_mask": np.asarray([[True, False, False], [False, True, False]], dtype=np.bool_),
        "query_target_rows": np.asarray([0, 1], dtype=np.int64),
        "raw_query_indices": np.asarray([10, 42], dtype=np.int64),
        "target_identity_2d": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
        "mol_identity_2d": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
    }
    return TrainingCandidateIndex(metadata, {}, pool_cache_size=4)


def test_negative_replay_detects_hash_tampering():
    index = _candidate_fixture()
    raw = [10, 42]
    observations = [audit.replay_negative_sample(index, query, epoch=1) for query in raw]
    report = audit.audit_negative_replay(index, observations, raw, epochs=1)
    assert report["state"] == "verified_full_negative_replay"
    observations[0]["sample_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash"):
        audit.audit_negative_replay(index, observations, raw, epochs=1)


def test_order_requires_noncontiguous_profile_ids_and_final_short_batch():
    expected = [3, 8, 14, 21, 29]
    result = audit.validate_observed_query_order([14, 3, 29, 8, 21], expected, batch_size=4)
    assert result["batch_sizes"] == [4, 1]
    assert result["last_batch_size"] == 1
    with pytest.raises(ValueError, match="query order"):
        audit.validate_observed_query_order([3, 8, 14, 21], expected, batch_size=4)


def _scope_fixture():
    train = [3, 8]
    val = [1, 4]
    manifest = {
        "profile": audit.PROFILE,
        "dataset_version": audit.DATASET_VERSION,
        "original_validation_exclusions": list(audit.VAL_EXCLUSIONS),
        "split_counts": dict(audit.FULL_COUNTS),
        "simulation_counts": dict(audit.SIMULATION_COUNTS),
        "eligible_counts": {"train": audit.ELIGIBLE_COUNTS["train"], "val": audit.ELIGIBLE_COUNTS["val"]},
        "raw_query_indices": {"train": train, "val": val, "test": [2]},
        "_path": "/tmp/simulation_subset.json",
    }
    runtime = {
        "simulation_subset": {
            "profile": audit.PROFILE,
            "manifest": manifest["_path"],
            "formal_profile": True,
            "formal_fulltrain": False,
            "training_scope": audit.EXPECTED_PROFILE_FLAGS["training_scope"],
        },
        "general": {"seed": 42},
        "augmentation": {"prob": 0.5},
        "model": {"synthetic": True},
        "data": {"tokenizer": {"max_len": 100}},
        "fulltrain": {"expected_counts": {"train": 99341, "val": 9728, "test": 17556},
                       "exclude_val_query_indices": []},
        "train": {"align": {"batch_size": 128, "batching": "mass_blocks", "mass_block_size": 32,
                              "candidate_supervision": {"enabled": True, "negative_count": 16,
                                                       "loss_weight": 2.0}}},
    }
    selection = {
        "seed": 42,
        "device": "cuda:0",
        "training_config": runtime["train"]["align"],
        "model_config": runtime["model"],
        "config_snapshot": {"augmentation": runtime["augmentation"], "data": runtime["data"],
                             "fulltrain": runtime["fulltrain"]},
        "exclude_val_query_indices": [],
        "fulltrain_audit": {
            "formal_fulltrain": False, "formal_profile": True,
            "profile": audit.PROFILE, "training_scope": audit.EXPECTED_PROFILE_FLAGS["training_scope"],
            "dataset_version": audit.DATASET_VERSION,
            "expected_epoch_counts": {"train": 99341, "val": 9728},
            "validation_exclusion_report": {
                "query_indices": list(audit.VAL_EXCLUSIONS),
                "eligible_source_query_indices": val,
            },
        },
    }
    return manifest, runtime, selection


def test_scope_binds_profile_flags_and_rejects_fulltrain_alias():
    manifest, runtime, selection = _scope_fixture()
    audit.validate_runtime_scope(runtime, manifest, validate_recipe=False)
    audit.validate_selection_scope(selection, manifest, runtime, validate_recipe=False)
    selection["fulltrain_audit"]["formal_fulltrain"] = True
    with pytest.raises(ValueError, match="formal_profile"):
        audit.validate_selection_scope(selection, manifest, runtime, validate_recipe=False)


def test_old_parent_counts_and_incomplete_status_are_rejected(tmp_path):
    root = tmp_path / "parent"
    (root / "alignment42_topk256").mkdir(parents=True)
    (root / "validation").mkdir()
    (root / "runtime_params.yaml").write_text(yaml.safe_dump({
        "fulltrain": {"expected_counts": {"train": 99341, "val": 9728, "test": 17556},
                       "exclude_val_query_indices": list(audit.VAL_EXCLUSIONS)},
    }))
    with pytest.raises(ValueError, match="full-loader counts"):
        audit.audit_parent_full_loader(root)
    with pytest.raises(ValueError, match="not complete"):
        audit._status_complete({"state": "running", "stages": []})


def test_status_requires_selected_subset_artifact_bindings(tmp_path):
    root = tmp_path / "run"
    alignment = root / "alignment42_topk256"
    alignment.mkdir(parents=True)
    checkpoint = alignment / "best_model_stage2.pth"
    selection = alignment / "alignment_selection.json"
    checkpoint.write_bytes(b"checkpoint")
    selection.write_text("{}")
    runtime = root / "runtime_params.yaml"
    runtime.write_text("seed: 42\n")
    evidence = {
        "checkpoint_sha256": audit._sha(checkpoint),
        "selection_sha256": audit._sha(selection),
        "expected_epoch_counts": {"train": audit.ELIGIBLE_COUNTS["train"],
                                   "val": audit.ELIGIBLE_COUNTS["val"]},
        "epochs": 1,
    }
    status = {
        "state": "complete", "runtime_config_sha256": audit._sha(runtime),
        "stages": [{"name": "simulation_alignment", "state": "complete", "audit": evidence}],
    }
    status_path = root / "status.json"
    status_path.write_text(json.dumps(status))
    assert audit._check_status(root, None, runtime)["state"] == "complete"
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="status evidence"):
        audit._check_status(root, status_path, runtime)


def test_old_full_metrics_cannot_be_used_as_fresh_subset_baseline():
    with pytest.raises(ValueError, match="9,728"):
        audit._metrics_from_receipt({"metrics": {"queries": 19423, **{key: 0.0 for key in audit.METRICS}}})


def test_initialization_digest_accepts_scalar_and_integer_buffers():
    digest = audit._state_dict_sha256({
        "scalar": torch.tensor(1.25),
        "integer_buffer": torch.tensor([1, 2, 3], dtype=torch.int64),
    })
    assert len(digest) == 64
