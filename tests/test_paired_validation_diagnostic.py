"""Synthetic CPU coverage for the paired validation rank diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import diagnose_paired_validation
from SpecEmbedding.utils.paired_validation_diagnostic import (
    audit_paired_rank_migration,
    load_completed_run,
    write_paired_validation_diagnostic,
)
from SpecEmbedding.utils.score_pool_diagnostics import VALIDATION_PROTOCOL


def _snapshot(ranks: list[int], *, target_rows: list[int], identities: list[str]):
    width = 25
    candidate_indices = np.tile(np.arange(width, dtype=np.int64), (len(ranks), 1))
    positive_mask = np.zeros((len(ranks), width), dtype=np.bool_)
    scores = np.full((len(ranks), width), -100.0, dtype=np.float32)
    for row, rank in enumerate(ranks):
        if rank == 0:
            scores[row] = np.linspace(1.0, -1.0, width, dtype=np.float32)
            continue
        positive_mask[row, 0] = True
        scores[row, 0] = 0.0
        if rank > 1:
            scores[row, 1:rank] = np.linspace(2.0, 1.0, rank - 1, dtype=np.float32)
    raw = np.arange(len(ranks), dtype=np.int64)
    index = {
        "protocol": VALIDATION_PROTOCOL,
        "candidate_indices": candidate_indices,
        "positive_mask": positive_mask,
        "raw_query_indices": raw,
        "query_target_rows": np.asarray(target_rows, dtype=np.int64),
        "target_identity_2d": identities,
    }
    snapshot = {
        "protocol": VALIDATION_PROTOCOL,
        "scores": scores,
        "raw_query_indices": raw.copy(),
    }
    return index, snapshot


def _record(path: Path, **extra):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path.resolve()), "sha256": digest, **extra}


def _binding(tmp_path: Path, *, selected_epoch: int = 2, selected_name: str | None = None):
    index_path = tmp_path / "mass_val_topk256.pt"
    fresh_path = tmp_path / "baseline_epoch000.pt"
    selected_path = tmp_path / (selected_name or f"stage2_epoch{selected_epoch:03d}.pt")
    for path, text in ((index_path, "index"), (fresh_path, "fresh"), (selected_path, "selected")):
        path.write_text(text, encoding="utf-8")
    return {
        "validation_index": _record(index_path),
        "fresh_snapshot": _record(fresh_path, epoch=0, kind="fresh_parent"),
        "selected_snapshot": _record(selected_path, epoch=selected_epoch, kind="selected"),
        "selected_epoch": selected_epoch,
        "seed": 42,
    }


def _fixture(tmp_path: Path):
    target_rows = [0, 0, 1, 2, 2, 2, 3, 4]
    identities = ["A" * 14, "B" * 14, "C" * 14, "D" * 14, "E" * 14]
    baseline_ranks = [1, 2, 21, 0, 1, 2, 21, 0]
    selected_ranks = [2, 1, 1, 0, 1, 3, 21, 0]
    index, baseline = _snapshot(baseline_ranks, target_rows=target_rows, identities=identities)
    _, selected = _snapshot(selected_ranks, target_rows=target_rows, identities=identities)
    return index, baseline, selected, _binding(tmp_path)


def test_identity_measurement_and_fresh_rank_groups_conserve_queries(tmp_path):
    index, baseline, selected, binding = _fixture(tmp_path)
    result = audit_paired_rank_migration(
        index, baseline, selected, binding=binding, expected_queries=8,
    )
    summary = result["summary"]
    assert summary["state"] == "complete_paired_validation_rank_diagnostic"
    assert summary["descriptive_not_causal"] is True
    assert summary["queries"] == 8
    assert summary["target_identities"] == 5
    assert summary["measurement_group_counts"] == {"single": 3, "multiple": 5}
    assert sum(row["n"] for row in summary["groups"].values()) == 8
    assert summary["overall"]["gained"]["top1"] == 2
    assert summary["overall"]["lost"]["top1"] == 1
    assert summary["fresh_rank_group_counts"]["invalid"] == 2
    assert summary["overall"]["baseline"]["top1"] == pytest.approx(2 / 8)
    assert summary["overall"]["baseline"]["top5"] == pytest.approx(4 / 8)
    assert summary["overall"]["baseline"]["top10"] == pytest.approx(4 / 8)
    assert summary["overall"]["baseline"]["top20"] == pytest.approx(4 / 8)
    assert summary["overall"]["baseline"]["mrr"] == pytest.approx((3 + 2 / 21) / 8)
    assert summary["overall"]["selected"]["top1"] == pytest.approx(3 / 8)
    assert summary["overall"]["selected"]["top5"] == pytest.approx(5 / 8)
    assert summary["overall"]["selected"]["top10"] == pytest.approx(5 / 8)
    assert summary["overall"]["selected"]["top20"] == pytest.approx(5 / 8)
    assert summary["overall"]["selected"]["mrr"] == pytest.approx((3.5 + 1 / 3 + 1 / 21) / 8)
    for metric in ("top1", "top5", "top10", "top20", "mrr"):
        contribution = sum(
            row["contribution"]["metric_delta_contribution"][metric]
            for row in summary["groups"].values()
            if row["contribution"]["metric_delta_contribution"][metric] is not None
        )
        assert contribution == pytest.approx(summary["overall"]["delta"][metric])
    assert set(result["per_query"]["group_key"]) <= set(summary["groups"])


def test_identity_groups_reconstruct_from_real_molecule_inventory_layout(tmp_path):
    target_rows = [0, 0, 1, 2, 2, 2, 3, 4]
    identities = ["A" * 14, "B" * 14, "C" * 14, "D" * 14, "E" * 14]
    baseline_ranks = [1, 2, 21, 3, 1, 2, 21, 4]
    selected_ranks = [2, 1, 1, 2, 1, 3, 21, 2]
    index, baseline = _snapshot(baseline_ranks, target_rows=target_rows, identities=identities)
    _, selected = _snapshot(selected_ranks, target_rows=target_rows, identities=identities)
    binding = _binding(tmp_path)
    row_identities = ["A" * 14, "A" * 14, "B" * 14, "C" * 14,
                      "C" * 14, "C" * 14, "D" * 14, "E" * 14]
    candidate_indices = index["candidate_indices"].copy()
    candidate_indices[:, 0] = np.arange(8, dtype=np.int64)
    index.pop("query_target_rows")
    index.pop("target_identity_2d")
    index["candidate_indices"] = candidate_indices
    index["mol_identity_2d"] = row_identities + ["Z" * 14] * (25 - len(row_identities))
    result = audit_paired_rank_migration(index, baseline, selected, binding=binding, expected_queries=8)
    assert result["summary"]["target_identity_source"] == "derived_from_first_positive_identity"
    assert result["summary"]["target_identities"] == 5
    assert result["summary"]["measurement_group_counts"] == {"single": 3, "multiple": 5}
    assert result["per_query"]["target_identity_2d"].tolist() == row_identities


def test_writer_preserves_input_sha_and_per_query_records(tmp_path):
    index, baseline, selected, binding = _fixture(tmp_path)
    result = audit_paired_rank_migration(index, baseline, selected, binding=binding, expected_queries=8)
    output = tmp_path / "paired"
    written = write_paired_validation_diagnostic(result, output)
    assert written["state"] == result["summary"]["state"]
    assert written["per_query_file"]["sha256"]
    saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert saved["raw_input_sha256"]["validation_index"] == binding["validation_index"]["sha256"]
    with np.load(output / "rank_migration_per_query.npz", allow_pickle=False) as arrays:
        assert arrays["group_key"].shape == (8,)
        assert arrays["fresh_rank_group"].tolist().count("invalid") == 2


def test_missing_identity_is_rejected(tmp_path):
    index, baseline, selected, binding = _fixture(tmp_path)
    index["target_identity_2d"][2] = ""
    with pytest.raises(ValueError, match="target identity"):
        audit_paired_rank_migration(index, baseline, selected, binding=binding, expected_queries=8)


def test_wrong_query_binding_is_rejected(tmp_path):
    index, baseline, selected, binding = _fixture(tmp_path)
    selected["raw_query_indices"] = selected["raw_query_indices"][::-1]
    with pytest.raises(ValueError, match="query order"):
        audit_paired_rank_migration(index, baseline, selected, binding=binding, expected_queries=8)


def test_wrong_index_shape_is_rejected(tmp_path):
    index, baseline, selected, binding = _fixture(tmp_path)
    index["candidate_indices"] = index["candidate_indices"][:, :-1]
    with pytest.raises(ValueError, match="shape"):
        audit_paired_rank_migration(index, baseline, selected, binding=binding, expected_queries=8)


def test_wrong_selected_epoch_is_rejected(tmp_path):
    index, baseline, selected, binding = _fixture(tmp_path)
    wrong_path = Path(binding["selected_snapshot"]["path"]).with_name("stage2_epoch003.pt")
    wrong_path.write_text("wrong epoch", encoding="utf-8")
    binding["selected_snapshot"] = _record(wrong_path, epoch=3, kind="selected")
    with pytest.raises(ValueError, match="selected_epoch"):
        audit_paired_rank_migration(index, baseline, selected, binding=binding, expected_queries=8)


def test_same_checkpoint_is_rejected(tmp_path):
    index, baseline, selected, binding = _fixture(tmp_path)
    binding["selected_snapshot"] = dict(binding["fresh_snapshot"])
    with pytest.raises(ValueError, match="different artifacts"):
        audit_paired_rank_migration(index, baseline, selected, binding=binding, expected_queries=8)


def test_cli_rejects_an_incomplete_optimization_audit(tmp_path, capsys):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "optimization_audit.json").write_text(
        json.dumps({"state": "running", "run": str(run_root.resolve())}), encoding="utf-8"
    )
    result = diagnose_paired_validation.main([str(run_root), "--output-dir", str(tmp_path / "output")])
    assert result == 2
    assert "complete_validation_audit" in capsys.readouterr().err


def _build_cli_run(tmp_path):
    n_queries = 19423
    run_root = tmp_path / "run"
    alignment = run_root / "alignment42_topk256"
    validation = run_root / "validation"
    baseline_dir = run_root / "baseline_validation"
    retrieval_dir = alignment / "validation_retrieval"
    for path in (alignment, validation, baseline_dir, retrieval_dir):
        path.mkdir(parents=True)
    candidate_indices = np.tile(np.asarray([0, 1], dtype=np.int64), (n_queries, 1))
    positive_mask = np.zeros((n_queries, 2), dtype=np.bool_)
    positive_mask[:, 0] = True
    raw = np.arange(n_queries, dtype=np.int64)
    index = {
        "protocol": VALIDATION_PROTOCOL,
        "candidate_indices": candidate_indices,
        "positive_mask": positive_mask,
        "raw_query_indices": raw,
        "query_target_rows": raw % 2,
        "target_identity_2d": ["A" * 14, "B" * 14],
    }
    snapshot = {
        "protocol": VALIDATION_PROTOCOL,
        "scores": np.asarray([[1.0, 0.0]], dtype=np.float32).repeat(n_queries, axis=0),
        "raw_query_indices": raw.copy(),
    }
    index_path = validation / "mass_val_topk256.pt"
    fresh_path = baseline_dir / "baseline_epoch000.pt"
    selected_path = retrieval_dir / "stage2_epoch002.pt"
    torch.save(index, index_path)
    torch.save(snapshot, fresh_path)
    torch.save(snapshot, selected_path)
    checkpoint = alignment / "best_model_stage2.pth"
    checkpoint.write_bytes(b"checkpoint")
    selection_path = alignment / "alignment_selection.json"
    selection = {
        "seed": 42,
        "device": "cuda:0",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "validation_index": {
            "path": str(index_path.resolve()),
            "sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        },
        "stages": {"stage2": {"best_epoch": 2}},
    }
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    artifact_hashes = {
        str(path.resolve()): digest(path)
        for path in (selection_path, checkpoint, index_path, fresh_path, selected_path)
    }
    audit_path = run_root / "optimization_audit.json"
    audit_path.write_text(json.dumps({
        "state": "complete_validation_audit",
        "run": str(run_root.resolve()),
        "full_epoch_counts": {"train": 194119, "val": n_queries},
        "selected_epoch": 2,
        "artifact_sha256": artifact_hashes,
        "inbatch_sigmoid": {
            "state": "complete_a29_sigmoid_audit",
            "selected_checkpoint": {
                "path": str(checkpoint.resolve()), "sha256": digest(checkpoint), "best_epoch": 2,
            },
        },
    }), encoding="utf-8")
    return {
        "run_root": run_root,
        "index": index_path,
        "selection": selection_path,
        "audit": audit_path,
    }


def test_cli_accepts_only_bound_full_validation_artifacts(tmp_path):
    artifacts = _build_cli_run(tmp_path)
    run_root = artifacts["run_root"]
    output = tmp_path / "paired_output"
    assert diagnose_paired_validation.main([str(run_root), "--output-dir", str(output)]) == 0
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert report["state"] == "complete_paired_validation_rank_diagnostic"
    assert report["formal_report_eligible"] is True
    assert report["queries"] == 19423


def test_cli_rejects_changed_index_sha(tmp_path):
    artifacts = _build_cli_run(tmp_path)
    path = artifacts["index"]
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="validation_index"):
        load_completed_run(artifacts["run_root"])


def test_cli_rejects_changed_selection_sha(tmp_path):
    artifacts = _build_cli_run(tmp_path)
    path = artifacts["selection"]
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="selection"):
        load_completed_run(artifacts["run_root"])


def test_cli_rejects_selection_best_epoch_mismatch(tmp_path):
    artifacts = _build_cli_run(tmp_path)
    selection_path = artifacts["selection"]
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selection["stages"]["stage2"]["best_epoch"] = 3
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    audit_path = artifacts["audit"]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["artifact_sha256"][str(selection_path.resolve())] = hashlib.sha256(
        selection_path.read_bytes()
    ).hexdigest()
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="best epoch"):
        load_completed_run(artifacts["run_root"])


def test_cli_refuses_to_overwrite_existing_output(tmp_path):
    artifacts = _build_cli_run(tmp_path)
    output = tmp_path / "paired_output"
    assert diagnose_paired_validation.main([
        str(artifacts["run_root"]), "--output-dir", str(output)
    ]) == 0
    before = (output / "summary.json").read_bytes()
    assert diagnose_paired_validation.main([
        str(artifacts["run_root"]), "--output-dir", str(output)
    ]) == 2
    assert (output / "summary.json").read_bytes() == before
