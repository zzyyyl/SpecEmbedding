from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import SpecEmbedding.utils.optimization_audit_recovery as recovery

COMMIT = "a" * 40


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _git_commit(root: Path) -> None:
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "audit@test.invalid"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Audit Test"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "--quiet", "-m", "fixture"], check=True)


def _source_binding(root: Path, relative_paths: tuple[str, ...], commit: str) -> dict:
    files = {}
    for relative in relative_paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
        files[str(path.resolve())] = _sha(path)
    return {"root": str(root.resolve()), "commit": commit, "files_sha256": files}


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    training_root = tmp_path / "fixed-training"
    audit_root = tmp_path / "fixed-audit"
    monkeypatch.setattr(recovery, "TRAINING_SOURCE_COMMIT", COMMIT)
    training = _source_binding(
        training_root,
        ("run_massspecgym_v15.py", "run_with_storage.py", "alignment_validation.py", "train_align.py"),
        COMMIT,
    )
    audit = _source_binding(
        audit_root,
        (
            "SpecEmbedding/utils/optimization_audit_recovery.py",
            "SpecEmbedding/utils/optimization_audit.py",
            "SpecEmbedding/utils/score_pool_audit.py",
            "audit_alignment_optimization.py",
        ),
        "b" * 40,
    )
    monkeypatch.setattr(
        recovery,
        "_git_head",
        lambda root, name: COMMIT if root.resolve() == training_root.resolve() else "b" * 40,
    )
    monkeypatch.setattr(recovery, "_git_blob_sha", lambda root, commit, path: _sha(path))

    run = tmp_path / "run"
    alignment = run / "alignment42_topk256"
    best = alignment / "best_model_stage2.pth"
    final = alignment / "final_aligned_model.pth"
    selection = alignment / "alignment_selection.json"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    final.write_bytes(b"final")
    history = [{"epoch": epoch} for epoch in range(1, 34)]
    full_epochs = [{"epoch": epoch, "train": 194119, "val": 19423} for epoch in range(1, 34)]
    _write(
        selection,
        {
            "seed": 42,
            "device": "cuda:0",
            "fulltrain_audit": {
                "formal_fulltrain": True,
                "dataset_version": "1.5",
                "expected_epoch_counts": {"train": 194119, "val": 19423},
                "epochs": full_epochs,
            },
            "stages": {
                "stage2": {
                    "stop_epoch": 33,
                    "best_epoch": 28,
                    "early_stopped": True,
                    "patience": 5,
                    "metric_for_best": "validation_top1_then_mrr",
                    "configured_epochs": 100,
                    "retrieval_history": history,
                }
            },
        },
    )
    status = {
        "state": "failed_or_interrupted",
        "error": "ValueError('Source model-state logit_scale differs from the recorded score scale')",
        "stages": [
            {"name": "import_v15", "state": "complete"},
            {"name": "import_validation", "state": "complete"},
            {"name": "baseline_validation", "state": "complete"},
            {"name": "alignment42", "state": "failed_or_interrupted"},
        ],
    }
    manifest = {"git_commit": COMMIT}
    status_path = run / "status.json"
    manifest_path = run / "inputs_and_commands.json"
    _write(status_path, status)
    _write(manifest_path, manifest)
    exit_path = tmp_path / "formal_exit.json"
    _write(
        exit_path,
        {
            "state": "formal_a22_child_exit",
            "status": "failed",
            "returncode": 1,
            "formal_output_exists": True,
            "formal_output": str(run),
            "source_git_commit": COMMIT,
            "source_files_sha256": {
                str(training_root / "run_massspecgym_v15.py"): training["files_sha256"][str((training_root / "run_massspecgym_v15.py").resolve())],
                str(training_root / "run_with_storage.py"): training["files_sha256"][str((training_root / "run_with_storage.py").resolve())],
            },
            "wrapper_argv": [
                str(training_root / "run_with_storage.py"),
                str(training_root / "run_massspecgym_v15.py"),
                "--output-root",
                str(run),
            ],
            "formal_argv": [str(training_root / "run_massspecgym_v15.py"), "--output-root", str(run)],
        },
    )
    log_path = tmp_path / "formal_launcher.log"
    log_path.write_text(
        "START alignment42\n"
        "Traceback (most recent call last):\n"
        "  run_massspecgym_v15.py execute audit_alignment\n"
        "  score_pool_audit.py _audit_refreshes\n"
        "ValueError: Source model-state logit_scale differs from the recorded score scale\n",
        encoding="utf-8",
    )
    evidence = tmp_path / "recovery-evidence.json"
    _write(
        evidence,
        {
            "schema_version": 1,
            "run": str(run.resolve()),
            "status": {"path": str(status_path.resolve()), "sha256": _sha(status_path)},
            "manifest": {"path": str(manifest_path.resolve()), "sha256": _sha(manifest_path)},
            "formal_exit": {"path": str(exit_path.resolve()), "sha256": _sha(exit_path)},
            "launcher_log": {"path": str(log_path.resolve()), "sha256": _sha(log_path)},
            "selection": {"path": str(selection.resolve()), "sha256": _sha(selection)},
            "best_checkpoint": {"path": str(best.resolve()), "sha256": _sha(best)},
            "final_checkpoint": {"path": str(final.resolve()), "sha256": _sha(final)},
            "training_source": training,
            "audit_source": audit,
        },
    )
    return run, evidence, tmp_path / "audit.json"


def test_recovery_requires_audit_success_before_writing(tmp_path, monkeypatch):
    run, evidence, output = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(recovery, "_audit_with_pinned_sources", lambda *args: {"state": "incomplete"})
    with pytest.raises(ValueError, match="complete_validation_audit"):
        recovery.recover_post_training_audit(run, output, evidence)
    assert not output.exists()


def test_recovery_preserves_failed_status_and_records_new_audit_source(tmp_path, monkeypatch):
    run, evidence, output = _fixture(tmp_path, monkeypatch)
    training_root = Path(json.loads(evidence.read_text())["training_source"]["root"])
    monkeypatch.setattr(
        recovery,
        "_audit_with_pinned_sources",
        lambda *args: {
            "state": "complete_validation_audit",
            "artifact_sha256": {str(training_root / "SpecEmbedding/utils/score_pool_refresh.py"): "a" * 64},
            "limits": [],
        },
    )
    result = recovery.recover_post_training_audit(run, output, evidence)
    assert result["state"] == "complete_validation_audit"
    assert result["runner_state"] == "runner_failed"
    assert result["recovery_kind"] == "posttrainrecover"
    assert result["original_status"]["state"] == "failed_or_interrupted"
    assert json.loads((run / "status.json").read_text())["state"] == "failed_or_interrupted"
    assert json.loads(output.read_text())["recovery_evidence"]["path"] == str(evidence.resolve())


def test_recovery_rejects_changed_status_before_audit(tmp_path, monkeypatch):
    run, evidence, output = _fixture(tmp_path, monkeypatch)
    (run / "status.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(recovery, "_audit_with_pinned_sources", pytest.fail)
    with pytest.raises(ValueError, match="original status changed or is missing"):
        recovery.recover_post_training_audit(run, output, evidence)
    assert not output.exists()


def test_failed_gate_requires_evidence_and_runs_real_completion_audit(tmp_path, monkeypatch):
    from tests.test_optimization_audit import completed_run

    run, _, selection = completed_run.__wrapped__(tmp_path / "full", monkeypatch)
    alignment = run / "alignment42_topk256"
    stage = selection["stages"]["stage2"]
    history = stage["retrieval_history"]
    full_epochs = selection["fulltrain_audit"]["epochs"]
    template_snapshot = torch.load(
        alignment / "validation_retrieval" / "stage2_epoch002.pt", map_location="cpu", weights_only=False
    )
    template_metrics = history[1].copy()
    for epoch in range(3, 8):
        snapshot = dict(template_snapshot)
        snapshot["raw_query_indices"] = list(template_snapshot["raw_query_indices"])
        torch.save(snapshot, alignment / "validation_retrieval" / f"stage2_epoch{epoch:03d}.pt")
        history.append({**template_metrics, "epoch": epoch, "candidate_checkpoint": "candidate_stage2_epoch002.pth"})
        full_epochs.append({"stage": "stage2", "epoch": epoch, "train": 7, "val": 5})
    stage.update(stop_epoch=7, configured_epochs=100, early_stopped=True, patience=5)
    selection["fulltrain_audit"]["epochs"] = full_epochs
    _write(run / "alignment42_topk256" / "alignment_selection.json", selection)
    final = alignment / "final_aligned_model.pth"
    final.write_bytes((alignment / "best_model_stage2.pth").read_bytes())

    status_path = run / "status.json"
    status = json.loads(status_path.read_text())
    status["state"] = "failed_or_interrupted"
    status["stages"][1]["name"] = "import_validation"
    status["stages"][-1]["state"] = "failed_or_interrupted"
    status["error"] = "ValueError('Source model-state logit_scale differs from the recorded score scale')"
    _write(status_path, status)
    manifest_path = run / "inputs_and_commands.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["git_commit"] = COMMIT
    _write(manifest_path, manifest)

    training_root = tmp_path / "full-training-source"
    audit_root = tmp_path / "full-audit-source"
    training = _source_binding(
        training_root,
        ("run_massspecgym_v15.py", "run_with_storage.py", "alignment_validation.py", "train_align.py"),
        COMMIT,
    )
    audit = _source_binding(
        audit_root,
        (
            "SpecEmbedding/utils/optimization_audit_recovery.py",
            "SpecEmbedding/utils/optimization_audit.py",
            "SpecEmbedding/utils/score_pool_audit.py",
            "audit_alignment_optimization.py",
        ),
        "b" * 40,
    )
    monkeypatch.setattr(recovery, "_git_head", lambda root, name: COMMIT if root == training_root else "b" * 40)
    monkeypatch.setattr(recovery, "_git_blob_sha", lambda root, commit, path: _sha(path))
    monkeypatch.setattr(recovery, "TRAINING_SOURCE_COMMIT", COMMIT)
    monkeypatch.setattr(
        recovery,
        "EXPECTED_STAGE_NAMES",
        ["import_v15", "prepare_validation", "baseline_validation", "alignment42"],
    )
    status["stages"][1]["name"] = "prepare_validation"
    _write(status_path, status)
    monkeypatch.setattr(recovery, "EXPECTED_STOP_EPOCH", 7)
    monkeypatch.setattr(recovery, "EXPECTED_BEST_EPOCH", 2)
    monkeypatch.setattr(recovery, "EXPECTED_TRAIN_QUERIES", 7)
    monkeypatch.setattr(recovery, "EXPECTED_VAL_QUERIES", 5)

    exit_path = tmp_path / "full-formal-exit.json"
    _write(
        exit_path,
        {
            "state": "formal_a22_child_exit", "status": "failed", "returncode": 1,
            "formal_output_exists": True, "source_git_commit": COMMIT,
            "source_files_sha256": {
                str(training_root / "run_massspecgym_v15.py"): training["files_sha256"][str((training_root / "run_massspecgym_v15.py").resolve())],
                str(training_root / "run_with_storage.py"): training["files_sha256"][str((training_root / "run_with_storage.py").resolve())],
            },
            "wrapper_argv": [str(training_root / "run_with_storage.py"), str(training_root / "run_massspecgym_v15.py"),
                             "--output-root", str(run)],
            "formal_argv": [str(training_root / "run_massspecgym_v15.py"), "--output-root", str(run)],
        },
    )
    log_path = tmp_path / "full-formal.log"
    log_path.write_text(
        "START alignment42\nTraceback (most recent call last):\n"
        "run_massspecgym_v15.py execute audit_alignment score_pool_audit.py _audit_refreshes\n"
        "ValueError: Source model-state logit_scale differs from the recorded score scale\n",
        encoding="utf-8",
    )
    evidence = tmp_path / "full-evidence.json"
    _write(
        evidence,
        {
            "schema_version": 1, "run": str(run.resolve()),
            "status": {"path": str(status_path.resolve()), "sha256": _sha(status_path)},
            "manifest": {"path": str(manifest_path.resolve()), "sha256": _sha(manifest_path)},
            "formal_exit": {"path": str(exit_path.resolve()), "sha256": _sha(exit_path)},
            "launcher_log": {"path": str(log_path.resolve()), "sha256": _sha(log_path)},
            "selection": {"path": str((alignment / "alignment_selection.json").resolve()),
                          "sha256": _sha(alignment / "alignment_selection.json")},
            "best_checkpoint": {"path": str((alignment / "best_model_stage2.pth").resolve()),
                                 "sha256": _sha(alignment / "best_model_stage2.pth")},
            "final_checkpoint": {"path": str(final.resolve()), "sha256": _sha(final)},
            "training_source": training, "audit_source": audit,
        },
    )

    from SpecEmbedding.utils.optimization_audit import audit_optimization_run

    with pytest.raises(ValueError, match="not complete"):
        audit_optimization_run(run)
    report = audit_optimization_run(run, recovery_evidence_path=evidence)
    assert report["state"] == "complete_validation_audit"
    assert json.loads(status_path.read_text())["state"] == "failed_or_interrupted"


def test_source_import_context_pins_audit_modules_and_training_dependencies(tmp_path):
    training_root = tmp_path / "training-source"
    audit_root = tmp_path / "audit-source"
    for relative, content in {
        "SpecEmbedding/__init__.py": "",
        "SpecEmbedding/utils/__init__.py": "",
        "SpecEmbedding/models_align.py": "ORIGIN = 'training-model'\n",
        "SpecEmbedding/utils/score_pool_refresh.py": "ORIGIN = 'training-refresh'\n",
        ".gitignore": "__pycache__/\n",
    }.items():
        path = training_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for relative, content in {
        "SpecEmbedding/utils/optimization_audit_recovery.py": "ORIGIN = 'audit-recovery'\n",
        "SpecEmbedding/utils/optimization_audit.py": (
            "from SpecEmbedding.models_align import ORIGIN as MODEL_ORIGIN\n"
            "from SpecEmbedding.utils.score_pool_refresh import ORIGIN as REFRESH_ORIGIN\n"
            "ORIGIN = 'audit-optimization'\n"
        ),
        "SpecEmbedding/utils/score_pool_audit.py": (
            "from SpecEmbedding.models_align import ORIGIN as MODEL_ORIGIN\n"
            "from SpecEmbedding.utils.score_pool_refresh import ORIGIN as REFRESH_ORIGIN\n"
            "ORIGIN = 'audit-scale'\n"
        ),
        "audit_alignment_optimization.py": "ORIGIN = 'audit-cli'\n",
        ".gitignore": "__pycache__/\n",
    }.items():
        path = audit_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git_commit(training_root)
    _git_commit(audit_root)

    original_path = list(sys.path)
    original_modules = {
        name: sys.modules.get(name)
        for name in (
            "SpecEmbedding",
            "SpecEmbedding.models_align",
            "SpecEmbedding.utils.score_pool_refresh",
            "SpecEmbedding.utils.optimization_audit_recovery",
            "SpecEmbedding.utils.optimization_audit",
            "SpecEmbedding.utils.score_pool_audit",
        )
    }
    with recovery._source_import_context(training_root, audit_root) as loaded:
        assert Path(loaded["SpecEmbedding.utils.optimization_audit_recovery"].__file__).resolve() == (
            audit_root / "SpecEmbedding/utils/optimization_audit_recovery.py"
        ).resolve()
        optimization = loaded["SpecEmbedding.utils.optimization_audit"]
        scale = loaded["SpecEmbedding.utils.score_pool_audit"]
        assert optimization.ORIGIN == "audit-optimization"
        assert scale.ORIGIN == "audit-scale"
        assert optimization.MODEL_ORIGIN == "training-model"
        assert optimization.REFRESH_ORIGIN == "training-refresh"
        assert scale.MODEL_ORIGIN == "training-model"
        assert scale.REFRESH_ORIGIN == "training-refresh"
        assert Path(sys.modules["SpecEmbedding.models_align"].__file__).resolve() == (
            training_root / "SpecEmbedding/models_align.py"
        ).resolve()
        assert Path(sys.modules["SpecEmbedding.utils.score_pool_refresh"].__file__).resolve() == (
            training_root / "SpecEmbedding/utils/score_pool_refresh.py"
        ).resolve()
    assert sys.path == original_path
    for name, module in original_modules.items():
        assert sys.modules.get(name) is module

    tracked_training = training_root / "SpecEmbedding/models_align.py"
    tracked_content = tracked_training.read_text(encoding="utf-8")
    tracked_training.write_text(tracked_content + "# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be clean"):
        with recovery._source_import_context(training_root, audit_root):
            raise AssertionError("dirty source should be rejected before import")
    tracked_training.write_text(tracked_content, encoding="utf-8")
    dirty_audit = audit_root / "untracked_audit_source.py"
    dirty_audit.write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be clean"):
        with recovery._source_import_context(training_root, audit_root):
            raise AssertionError("dirty source should be rejected before import")
    dirty_audit.unlink()
