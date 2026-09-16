"""Synthetic validation of the opt-in A22 teacher input binding."""

import hashlib
import inspect
import json
from pathlib import Path

import pytest

import SpecEmbedding.utils.train_candidate_refresh as refresh
from measure_train_candidate_refresh import main


def _write(path: Path, value: bytes | str | dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, dict):
        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    elif isinstance(value, str):
        path.write_text(value, encoding="utf-8")
    else:
        path.write_bytes(value)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _teacher_fixture(tmp_path, monkeypatch):
    checkpoint = tmp_path / "alignment42_topk256" / "best_model_stage2.pth"
    selection = checkpoint.parent / "alignment_selection.json"
    decision = tmp_path / "decision.json"
    audit = tmp_path / "audit.json"
    metadata = tmp_path / "candidate_training_metadata.pkl"
    data_path = tmp_path / "MassSpecGym"
    dataset_manifest = data_path / "dataset_manifest.json"
    graph_cache = tmp_path / "graph_cache"
    graph_manifest = graph_cache / "manifest.json"
    graph_preparation = graph_cache / "preparation.json"
    graph_audit = graph_cache / "audit.json"

    checkpoint_sha = _write(checkpoint, b"synthetic A22 checkpoint")
    selection_sha = _write(
        selection,
        {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "config_snapshot": {
                "fulltrain": {
                    "candidate_types": ["mass"],
                    "exclude_val_query_indices": refresh.VAL_EXCLUSIONS,
                    "expected_counts": refresh.EXPECTED_COUNTS,
                    "v15": {"graph_policy": "rdkit_sanitized"},
                }
            },
        },
    )
    decision_sha = _write(
        decision,
        {
            "attempt": "A22",
            "full_epoch_counts": {"train": 194119, "val": 19423},
            "selected_checkpoint_sha256": checkpoint_sha,
            "selected_epoch": 28,
            "split": "validation",
            "state": "complete_decision",
            "test_used": False,
        },
    )
    audit_sha = _write(
        audit,
        {
            "full_epoch_counts": {"train": 194119, "val": 19423},
            "selected_epoch": 28,
            "state": "complete_validation_audit",
            "test_evaluated_by_this_audit": False,
        },
    )
    metadata_sha = _write(metadata, b"synthetic candidate metadata")
    dataset_sha = _write(dataset_manifest, b"synthetic dataset manifest")
    graph_manifest_sha = _write(graph_manifest, b"synthetic graph manifest")
    graph_preparation_sha = _write(graph_preparation, b"synthetic graph preparation")
    graph_audit_sha = _write(graph_audit, b"synthetic graph audit")

    monkeypatch.setattr(refresh, "TEACHER_CHECKPOINT_SHA256", checkpoint_sha)
    monkeypatch.setattr(refresh, "TEACHER_SELECTION_SHA256", selection_sha)
    monkeypatch.setattr(refresh, "TEACHER_DECISION_SHA256", decision_sha)
    monkeypatch.setattr(refresh, "TEACHER_AUDIT_SHA256", audit_sha)
    monkeypatch.setattr(refresh, "METADATA_SHA256", metadata_sha)
    monkeypatch.setattr(refresh, "DATASET_MANIFEST_SHA256", dataset_sha)
    monkeypatch.setattr(refresh, "TEACHER_GRAPH_MANIFEST_SHA256", graph_manifest_sha)
    monkeypatch.setattr(refresh, "TEACHER_GRAPH_PREPARATION_SHA256", graph_preparation_sha)
    monkeypatch.setattr(refresh, "TEACHER_GRAPH_AUDIT_SHA256", graph_audit_sha)

    binding = tmp_path / "teacher_binding.json"
    binding_sha = _write(
        binding,
        {
            "attempt": "A22",
            "candidate": {
                "candidate_type": "mass",
                "candidate_width": 256,
                "data_path": str(data_path.resolve()),
                "dataset_manifest": _record(dataset_manifest),
                "expected_counts": refresh.EXPECTED_COUNTS,
                "forcing": False,
                "graph_audit": _record(graph_audit),
                "graph_cache": str(graph_cache.resolve()),
                "graph_manifest": _record(graph_manifest),
                "graph_preparation": _record(graph_preparation),
                "metadata": _record(metadata),
                "query_count": 194119,
                "source_positions": ["raw_query_index", "query_target_row"],
                "split": "train",
                "target_pool_entries": 6350650,
                "target_pool_rows": 25046,
                "val_exclusions": refresh.VAL_EXCLUSIONS,
            },
            "schema_version": 1,
            "selected": {
                "audit": _record(audit),
                "checkpoint": _record(checkpoint),
                "decision": _record(decision),
                "selection": _record(selection),
            },
            "selected_epoch": 28,
            "split": "validation",
            "state": "complete_a22_teacher_binding",
            "test_used": False,
        },
    )
    return {
        "binding": binding,
        "binding_sha": binding_sha,
        "checkpoint": checkpoint,
        "selection": selection,
        "decision": decision,
        "audit": audit,
        "metadata": metadata,
        "data_path": data_path,
        "graph_cache": graph_cache,
    }


def test_teacher_binding_accepts_verified_epoch28_and_full_query_contract(tmp_path, monkeypatch):
    item = _teacher_fixture(tmp_path, monkeypatch)
    result = refresh._validate_teacher_binding(
        item["binding"],
        item["binding_sha"],
        checkpoint_path=item["checkpoint"],
        selection_path=item["selection"],
        decision_path=item["decision"],
        metadata_path=item["metadata"],
        data_path=item["data_path"],
        graph_cache=item["graph_cache"],
    )
    assert result["state"] == "complete_a22_teacher_binding"
    assert result["teacher"]["selected_epoch"] == 28
    assert result["teacher"]["test_used"] is False
    assert result["candidate"]["query_count"] == 194119
    assert result["candidate"]["candidate_width"] == 256
    assert result["candidate"]["source_positions"] == ["raw_query_index", "query_target_row"]


def test_teacher_binding_rejects_manifest_digest_or_epoch_change(tmp_path, monkeypatch):
    item = _teacher_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="manifest SHA-256 changed"):
        refresh._validate_teacher_binding(
            item["binding"], "0" * 64,
            checkpoint_path=item["checkpoint"], selection_path=item["selection"],
            decision_path=item["decision"], metadata_path=item["metadata"],
            data_path=item["data_path"], graph_cache=item["graph_cache"],
        )

    payload = json.loads(item["binding"].read_text(encoding="utf-8"))
    payload["selected_epoch"] = 27
    bad = tmp_path / "bad_teacher_binding.json"
    bad_sha = _write(bad, payload)
    with pytest.raises(ValueError, match="selected epoch"):
        refresh._validate_teacher_binding(
            bad, bad_sha,
            checkpoint_path=item["checkpoint"], selection_path=item["selection"],
            decision_path=item["decision"], metadata_path=item["metadata"],
            data_path=item["data_path"], graph_cache=item["graph_cache"],
        )


def test_prepare_api_is_opt_in_and_cli_requires_teacher_manifest_sha(tmp_path):
    parameter = inspect.signature(refresh.prepare_train_inputs).parameters["teacher_binding"]
    assert parameter.default is None
    with pytest.raises(SystemExit) as error:
        main([
            "--checkpoint", str(tmp_path / "checkpoint.pth"),
            "--metadata", str(tmp_path / "metadata.pkl"),
            "--data-path", str(tmp_path / "data"),
            "--graph-cache", str(tmp_path / "graph"),
            "--decision", str(tmp_path / "decision.json"),
            "--params", str(tmp_path / "params.yaml"),
            "--teacher-binding", str(tmp_path / "teacher_binding.json"),
            "--prepare-only", "--preflight-output", str(tmp_path / "preflight.json"),
        ])
    assert error.value.code == 2
