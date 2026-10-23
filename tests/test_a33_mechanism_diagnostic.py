import copy
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
import torch

from SpecEmbedding.utils import a33_mechanism_diagnostic as diagnostic
from SpecEmbedding.utils.a33_mechanism_diagnostic import (
    A12_AUDIT_RELATIVE,
    A12_AUDIT_SHA256,
    A12_CHECKPOINT_RELATIVE,
    A12_CHECKPOINT_SHA256,
    A12_SELECTION_SHA256,
    PRODUCER_COMMIT,
    PROTOCOL,
    QUERY_COUNT,
    QueryFeature,
    analyze_saved_scores,
    bind_fixed_features_to_index,
    compute_fixed_identity_strata,
    rank_snapshot,
    validate_fixed_a12_incumbent_decision,
    validate_public_completion_bindings,
)


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _feature(raw, identity, coverage, *, mz=150.0, peaks=8):
    return QueryFeature(
        raw_query=raw,
        molecule_index=raw,
        identity_2d=identity,
        coverage4=coverage,
        precursor_mz=mz,
        peaks=peaks,
        adduct="[M+H]+",
        instrument="Orbitrap",
    )


def _fixed_a12_finalization_fixture(storage_root: Path) -> dict:
    checkpoint = (storage_root / A12_CHECKPOINT_RELATIVE).resolve()
    return {
        "state": "complete_finalization",
        "incumbent": "A12",
        "decisions": {
            "a12": {
                "state": "final_decision",
                "review_parent": "A04",
                "promoted": True,
                "selected_epoch": 22,
                "run": str(checkpoint.parents[1]),
                "selected_checkpoint": str(checkpoint),
                "checkpoint_sha256": A12_CHECKPOINT_SHA256,
                "selection_sha256": A12_SELECTION_SHA256,
                "audit": str((storage_root / A12_AUDIT_RELATIVE).resolve()),
                "audit_sha256": A12_AUDIT_SHA256,
                "protocol": PROTOCOL,
                "split": "validation",
                "seed": 42,
                "queries": QUERY_COUNT,
                "test_used": False,
                "all_audited_candidate_review": {"test_used_for_decision": False},
                # Synthetic ranking fields prove the validator ignores old results.
                "metrics": {"top1": 0.99},
                "comparison": {"outcome": "synthetic"},
            },
            "a13": {"state": "final_decision", "promoted": False},
        },
    }


def test_fixed_a12_finalization_schema_is_bound_without_reusing_historical_ranks(tmp_path):
    decision = _fixed_a12_finalization_fixture(tmp_path)

    binding = validate_fixed_a12_incumbent_decision(decision, tmp_path)

    assert binding["decision_entry"] == "decisions.a12"
    assert binding["finalization_state"] == "complete_finalization"
    assert binding["incumbent"] == "A12"
    assert binding["state"] == "final_decision"
    assert binding["promoted"] is True
    assert binding["selected_epoch"] == 22
    assert binding["checkpoint_sha256"] == A12_CHECKPOINT_SHA256
    assert binding["selection_sha256"] == A12_SELECTION_SHA256
    assert binding["audit_sha256"] == A12_AUDIT_SHA256
    assert binding["split"] == "validation"
    assert binding["seed"] == 42
    assert binding["queries"] == QUERY_COUNT
    assert binding["test_used"] is False
    assert "metrics" not in binding
    assert "comparison" not in binding


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value.update(state="complete_decision"),
        lambda value: value.update(incumbent="A13"),
        lambda value: value["decisions"]["a12"].update(state="complete_decision"),
        lambda value: value["decisions"]["a12"].update(promoted=False),
        lambda value: value["decisions"]["a12"].update(selected_epoch=21),
        lambda value: value["decisions"]["a12"].update(checkpoint_sha256="0" * 64),
        lambda value: value["decisions"]["a12"].update(selection_sha256="0" * 64),
        lambda value: value["decisions"]["a12"].update(audit_sha256="0" * 64),
        lambda value: value["decisions"]["a12"].update(split="test"),
        lambda value: value["decisions"]["a12"].update(seed=43),
        lambda value: value["decisions"]["a12"].update(queries=QUERY_COUNT - 1),
        lambda value: value["decisions"]["a12"].update(test_used=True),
        lambda value: value["decisions"]["a12"]["all_audited_candidate_review"].update(
            test_used_for_decision=True
        ),
    ],
)
def test_fixed_a12_finalization_binding_rejects_schema_or_protocol_drift(tmp_path, mutate):
    decision = copy.deepcopy(_fixed_a12_finalization_fixture(tmp_path))
    mutate(decision)

    with pytest.raises(ValueError):
        validate_fixed_a12_incumbent_decision(decision, tmp_path)


def test_identity_balanced_fixed_strata_and_delta_interaction():
    features = [
        _feature(0, "a", 0.49),
        _feature(1, "a", 0.49),
        _feature(2, "b", 0.49),
        _feature(3, "c", 0.49),
        _feature(4, "d", 0.49),
        _feature(5, "e", 0.49),
        *[_feature(raw, identity, 0.5) for raw, identity in zip(range(6, 11), "fghij", strict=True)],
        _feature(11, "a", 0.5),
    ]
    fresh = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 1]
    selected = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]

    result = compute_fixed_identity_strata(features, fresh, selected)

    assert result["eligible_cells"] == 1
    assert result["covered_queries"] == 12
    assert result["covered_identities"] == 10
    assert result["cells"][0]["key"] == [1, 0, "[M+H]+", "Orbitrap"]
    assert result["cells"][0]["low_weight"] == pytest.approx(14.0 / 3.0)
    assert result["cells"][0]["high_weight"] == pytest.approx(16.0 / 3.0)
    assert result["weight_total"] == pytest.approx(14.0 / 3.0)
    assert result["delta_difference_low_minus_high"]["top1"] == pytest.approx(
        result["delta"]["low"]["top1"] - result["delta"]["high"]["top1"]
    )
    assert result["delta"]["low"]["top1"] > 0


def test_rank_snapshot_replays_cpu_argsort_and_rejects_saved_rank_mismatch():
    index = {
        "protocol": "fixed",
        "raw_query_indices": [10, 20],
        "candidate_indices": torch.tensor([[0, 1, 2, -1], [0, 1, 2, -1]], dtype=torch.int64),
        "positive_mask": torch.tensor([[True, False, False, False], [False, True, False, False]]),
    }
    scores = torch.tensor([[0.1, 0.4, 0.2, 0.0], [0.9, 0.8, 0.7, 0.0]], dtype=torch.float32)
    snapshot = {
        "protocol": "fixed",
        "raw_query_indices": [10, 20],
        "scores": scores,
        "ranks": torch.tensor([3, 2], dtype=torch.int64),
        "metrics": {"top1": 0.0, "top5": 1.0, "top10": 1.0, "top20": 1.0, "mrr": 5.0 / 12.0},
    }

    ranks, metrics = rank_snapshot(snapshot, index, label="synthetic")

    assert ranks == [3, 2]
    assert metrics["mrr"] == pytest.approx(5.0 / 12.0)
    snapshot["ranks"] = torch.tensor([2, 2], dtype=torch.int64)
    with pytest.raises(ValueError, match="saved ranks"):
        rank_snapshot(snapshot, index, label="synthetic")


def test_saved_score_analysis_reports_fixed_stratum_deltas_only():
    features = [_feature(raw, f"id-{raw}", 0.2) for raw in range(5)]
    features += [_feature(raw, f"id-{raw}", 0.8) for raw in range(5, 10)]
    raw_queries = [row.raw_query for row in features]
    index = {
        "protocol": "fixed",
        "raw_query_indices": raw_queries,
        "candidate_indices": torch.tensor([[row.molecule_index, row.molecule_index + 20]
                                             for row in features], dtype=torch.int64),
        "positive_mask": torch.tensor([[True, False] for _ in features], dtype=torch.bool),
        "mol_identity_2d": [f"id-{raw}" for raw in range(10)] + ["unused"] * 20,
        "sequences": [],
    }
    for row in features:
        mz = np.ones(100, dtype=np.float32)
        mz[0] = np.float32(row.precursor_mz)
        mask = np.ones(100, dtype=np.bool_)
        mask[1:9] = False
        index["sequences"].append({"mz": mz, "mask": mask})

    fresh_ranks = [2] * 5 + [1] * 5
    selected_ranks = [1] * 5 + [2] * 5

    def snapshot(ranks):
        scores = torch.tensor([[0.0, 1.0] if rank == 2 else [1.0, 0.0] for rank in ranks], dtype=torch.float32)
        metrics = {
            "top1": sum(rank == 1 for rank in ranks) / len(ranks),
            "top5": 1.0,
            "top10": 1.0,
            "top20": 1.0,
            "mrr": sum(1.0 / rank for rank in ranks) / len(ranks),
        }
        return {"protocol": "fixed", "raw_query_indices": raw_queries, "scores": scores,
                "ranks": torch.tensor(ranks, dtype=torch.int64), "metrics": metrics}

    binding = {
        "selected_epoch": 7,
        "selected_checkpoint_sha256": "a" * 64,
        "selected_metrics": snapshot(selected_ranks)["metrics"],
        "baseline_metrics": snapshot(fresh_ranks)["metrics"],
        "decision": {"outcome": "not_promoted"},
    }

    result = analyze_saved_scores(index, snapshot(fresh_ranks), snapshot(selected_ranks), features, binding)

    assert result["selected_epoch"] == 7
    assert result["full_query_metrics"]["selected_minus_fresh"]["top1"] == 0.0
    assert result["fixed_identity_balanced_strata"]["delta"]["low"]["top1"] == 1.0
    assert result["fixed_identity_balanced_strata"]["delta"]["high"]["top1"] == -1.0
    assert result["mechanism_interpretation"]["directional_pattern_supported"] is True
    assert result["promotion_decision"] == "not_promoted"
    assert result["promotion_changed"] is False


def test_fixed_identity_and_query_order_are_bound_to_validation_index():
    features = [QueryFeature(10, 4, "target-A", 0.2, 150.0, 8, "[M+H]+", "Orbitrap")]
    index = {
        "raw_query_indices": [10],
        "candidate_indices": torch.tensor([[4, -1]], dtype=torch.int64),
        "positive_mask": torch.tensor([[True, False]]),
        "mol_identity_2d": ["unused", "unused", "unused", "unused", "target-A"],
        "sequences": [{"mz": np.ones(100, dtype=np.float32), "mask": np.ones(100, dtype=np.bool_)}],
    }
    index["sequences"][0]["mz"][0] = np.float32(features[0].precursor_mz)
    index["sequences"][0]["mask"][1:9] = False

    bind_fixed_features_to_index(features, index)

    with pytest.raises(ValueError, match="query order"):
        bind_fixed_features_to_index([_feature(11, "target-A", 0.2)], index)
    index["mol_identity_2d"][4] = "wrong-target"
    with pytest.raises(ValueError, match="2D identity"):
        bind_fixed_features_to_index(features, index)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _public_audit_fixture(tmp_path):
    root = tmp_path.resolve()
    run = root / "experiments" / "a33"
    audit_path = root / "audits" / "public" / "receipt.json"
    decision_path = root / "audits" / "decision" / "decision.json"
    run.mkdir(parents=True)
    source_config = root / "source" / "params.yaml"
    source_config.parent.mkdir()
    source_config.write_text("fixed: true\n", encoding="utf-8")
    runtime_config = run / "runtime_params.yaml"
    runtime_config.write_text("fixed: true\n", encoding="utf-8")
    status_path = run / "status.json"
    manifest_path = run / "inputs_and_commands.json"
    baseline_receipt = run / "baseline_validation" / "metrics.json"
    index_path = run / "validation" / "mass_val_topk256.pt"
    selection_path = run / "alignment42_topk256" / "alignment_selection.json"
    checkpoint_path = run / "alignment42_topk256" / "best_model_stage2.pth"
    baseline_snapshot = run / "baseline_validation" / "baseline_epoch000.pt"
    selected_snapshot = run / "alignment42_topk256" / "validation_retrieval" / "stage2_epoch001.pt"
    for path, content in (
        (baseline_receipt, b"baseline receipt"),
        (index_path, b"index"),
        (checkpoint_path, b"selected checkpoint"),
        (baseline_snapshot, b"fresh baseline scores"),
        (selected_snapshot, b"selected scores"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    parent_checkpoint = root / A12_CHECKPOINT_RELATIVE
    parent_checkpoint.parent.mkdir(parents=True)
    parent_checkpoint.write_bytes(b"fixture parent; pinned by public audit SHA")
    metrics = {"top1": 0.1, "top5": 0.2, "top10": 0.3, "top20": 0.4, "mrr": 0.15}
    source_sha = _sha(source_config)
    runtime_sha = _sha(runtime_config)
    selected_sha = _sha(checkpoint_path)
    _write_json(status_path, {
        "state": "complete",
        "runtime_config_sha256": runtime_sha,
        "stages": [{"name": "alignment42", "state": "complete"}],
    })
    _write_json(manifest_path, {
        "git_commit": PRODUCER_COMMIT,
        "source_config": str(source_config),
        "source_config_sha256": source_sha,
        "inputs": {"baseline_checkpoint": {
            "path": str(parent_checkpoint), "sha256": A12_CHECKPOINT_SHA256,
        }},
    })
    _write_json(selection_path, {
        "checkpoint_sha256": selected_sha,
        "stages": {"stage2": {"best_epoch": 1}},
    })
    artifact_paths = (
        status_path, manifest_path, runtime_config, source_config, baseline_receipt,
        index_path, selection_path, checkpoint_path, baseline_snapshot, selected_snapshot,
    )
    artifacts = {str(path.resolve()): _sha(path) for path in artifact_paths}
    artifacts[str(parent_checkpoint.resolve())] = A12_CHECKPOINT_SHA256
    report = {
        "state": "complete_validation_audit",
        "test_evaluated_by_this_audit": False,
        "run": str(run.resolve()),
        "source_commit": PRODUCER_COMMIT,
        "protocol": PROTOCOL,
        "audit_versions": {"torch": version("torch"), "torchmetrics": "1.8.2"},
        "full_epoch_counts": {"train": 194119, "val": 19423},
        "selected_epoch": 1,
        "selected_metrics": metrics,
        "baseline_metrics": metrics,
        "artifact_sha256": artifacts,
    }
    _write_json(audit_path, report)
    decision = {
        "state": "complete_decision",
        "attempt": "A33",
        "split": "validation",
        "seed": 42,
        "protocol": PROTOCOL,
        "selected_epoch": 1,
        "selected_checkpoint_sha256": selected_sha,
        "selected_metrics": metrics,
        "fresh_parent_metrics": metrics,
        "outcome": "not_promoted",
        "evidence_sha256": {str(audit_path.resolve()): _sha(audit_path)},
    }
    _write_json(decision_path, decision)
    return root, run, audit_path, decision_path


def test_public_audit_and_frozen_decision_are_jointly_bound(tmp_path):
    root, run, audit_path, decision_path = _public_audit_fixture(tmp_path)

    binding = validate_public_completion_bindings(run, audit_path, decision_path, root)

    assert binding["selected_epoch"] == 1
    assert binding["selected_checkpoint_sha256"] == _sha(run / "alignment42_topk256" / "best_model_stage2.pth")
    assert binding["paths"]["baseline_snapshot"].name == "baseline_epoch000.pt"
    assert binding["decision"]["outcome"] == "not_promoted"
    assert binding["decision_sha256"] == _sha(decision_path)


def test_public_audit_binding_rejects_missing_frozen_outcome(tmp_path):
    root, run, audit_path, decision_path = _public_audit_fixture(tmp_path)
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision.pop("outcome")
    _write_json(decision_path, decision)

    with pytest.raises(ValueError, match="no explicit outcome"):
        validate_public_completion_bindings(run, audit_path, decision_path, root)


@pytest.mark.parametrize(
    ("target_name", "message"),
    [
        ("report", "Public audit report changed while it was being read"),
        ("decision", "Frozen decision changed while it was being read"),
    ],
)
def test_public_evidence_changed_during_read_is_rejected(tmp_path, monkeypatch, target_name, message):
    root, run, audit_path, decision_path = _public_audit_fixture(tmp_path)
    target = audit_path if target_name == "report" else decision_path
    original_read = diagnostic._read_json

    def mutate_after_read(path):
        result = original_read(path)
        if Path(path) == target:
            Path(path).write_bytes(Path(path).read_bytes() + b"\n")
        return result

    monkeypatch.setattr(diagnostic, "_read_json", mutate_after_read)
    with pytest.raises(ValueError, match=message):
        validate_public_completion_bindings(run, audit_path, decision_path, root)


def test_public_audit_binding_rejects_wrong_report_hash_or_decision_epoch(tmp_path):
    root, run, audit_path, decision_path = _public_audit_fixture(tmp_path)
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["evidence_sha256"][str(audit_path.resolve())] = "0" * 64
    _write_json(decision_path, decision)
    with pytest.raises(ValueError, match="exact public audit report"):
        validate_public_completion_bindings(run, audit_path, decision_path, root)

    decision["evidence_sha256"][str(audit_path.resolve())] = _sha(audit_path)
    decision["selected_epoch"] = 2
    _write_json(decision_path, decision)
    with pytest.raises(ValueError, match="selected another A33 epoch"):
        validate_public_completion_bindings(run, audit_path, decision_path, root)


def test_public_audit_binding_rejects_changed_score_index(tmp_path):
    root, run, audit_path, decision_path = _public_audit_fixture(tmp_path)
    index_path = run / "validation" / "mass_val_topk256.pt"
    index_path.write_bytes(b"changed after completion audit")

    with pytest.raises(ValueError, match="Public-audit artifact changed"):
        validate_public_completion_bindings(run, audit_path, decision_path, root)
