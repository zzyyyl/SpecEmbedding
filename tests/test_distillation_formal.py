import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils.candidate_distillation_audit import (
    audit_continuation_run,
    audit_first_batch,
    validate_distillation_receipt,
)
from SpecEmbedding.utils.formal_alignment import _validate_continuation_selection
from SpecEmbedding.utils.weight_averaging import parameter_names_sha256


def test_runner_forwards_explicit_continuation_bindings_and_leaves_legacy_clean(tmp_path):
    import run_massspecgym_v15 as runner

    common = {
        "output_root": tmp_path,
        "source_dir": tmp_path / "source",
        "legacy_tsv": tmp_path / "legacy.tsv",
        "gpu": 0,
        "device": "cuda:0",
        "gpus": None,
        "optimize_alignment": True,
        "baseline_checkpoint": tmp_path / "parent.pth",
        "checkpoint_model_config": True,
        "prepared_data": tmp_path / "prepared",
        "prepared_validation_index": tmp_path / "validation.pt",
        "alignment_training_candidates": tmp_path / "candidate-input.json",
        "molecule_input": "gine",
    }
    legacy = runner.commands(SimpleNamespace(**common))
    legacy_alignment = next(stage for stage in legacy if stage["name"] == "alignment42")["command"]
    assert "--alignment-parent-checkpoint" not in legacy_alignment
    assert "--candidate-distillation-manifest" not in legacy_alignment

    args = SimpleNamespace(
        **common,
        alignment_parent_checkpoint=tmp_path / "parent.pth",
        alignment_parent_checkpoint_sha256="a" * 64,
        alignment_parent_selection=tmp_path / "parent-selection.json",
        alignment_parent_selection_sha256="b" * 64,
        candidate_distillation_manifest=tmp_path / "teachers.json",
        candidate_distillation_manifest_sha256="c" * 64,
    )
    stages = runner.commands(args)
    alignment = next(stage for stage in stages if stage["name"] == "alignment42")["command"]
    for flag, value in (
        ("--alignment-parent-checkpoint", args.alignment_parent_checkpoint),
        ("--alignment-parent-checkpoint-sha256", args.alignment_parent_checkpoint_sha256),
        ("--alignment-parent-selection", args.alignment_parent_selection),
        ("--alignment-parent-selection-sha256", args.alignment_parent_selection_sha256),
        ("--candidate-distillation-manifest", args.candidate_distillation_manifest),
        ("--candidate-distillation-manifest-sha256", args.candidate_distillation_manifest_sha256),
    ):
        assert alignment[alignment.index(flag) + 1] == str(value)
    assert alignment.count("--candidate-distillation-manifest") == 1


def test_runner_rejects_partial_explicit_parent_binding():
    import run_massspecgym_v15 as runner

    with pytest.raises(ValueError, match="All four alignment-parent"):
        runner._continuation_command_args(SimpleNamespace(
            alignment_parent_checkpoint=Path("/tmp/parent.pth"),
            alignment_parent_checkpoint_sha256=None,
            alignment_parent_selection=None,
            alignment_parent_selection_sha256=None,
            candidate_distillation_manifest=None,
        ))


def test_runner_rejects_partial_candidate_manifest_binding():
    import run_massspecgym_v15 as runner

    with pytest.raises(ValueError, match="manifest path and SHA"):
        runner._continuation_command_args(SimpleNamespace(
            alignment_parent_checkpoint=None,
            alignment_parent_checkpoint_sha256=None,
            alignment_parent_selection=None,
            alignment_parent_selection_sha256=None,
            candidate_distillation_manifest=Path("/tmp/teachers.json"),
            candidate_distillation_manifest_sha256=None,
        ))


def test_formal_continuation_receipt_checks_metadata_without_teacher_matrix_io(tmp_path):
    digest = _digest("a")
    parent_settings = {
        "enabled": True,
        "parent_checkpoint": str((tmp_path / "parent.pth").resolve()),
        "parent_checkpoint_sha256": digest,
        "parent_selection": str((tmp_path / "parent-selection.json").resolve()),
        "parent_selection_sha256": _digest("b"),
        "optimizer_reset": True,
    }
    parent_receipt = {
        "path": str((tmp_path / "initialization.json").resolve()),
        "sha256": _digest("c"),
        "state_dict_sha256": _digest("d"),
        "state_tensor_sha256": _digest("e"),
        "parameter_names": ["spec_proj.weight"],
        "parameter_names_sha256": _digest("f"),
        "parent_checkpoint_sha256": digest,
        "parent_selection_sha256": _digest("b"),
        "optimizer_reset": True,
        "scheduler_restored": False,
    }

    def teacher(checkpoint, source):
        return {
            "matrix_sha256": _digest("1"),
            "shape": [194119, 256],
            "dtype": "torch.float32",
            "raw_query_indices_sha256": _digest("2"),
            "candidate_indices_sha256": _digest("3"),
            "source_positions_sha256": _digest("4"),
            "candidate_metadata_sha256": _digest("5"),
            "checkpoint_sha256": checkpoint,
            "source_commit": source,
            "matrix_path": str((tmp_path / f"{source}.scores.bin").resolve()),
            "matrix_file_sha256": _digest("6"),
            "query_target_rows_sha256": _digest("7"),
            "query_binding_sha256": _digest("8"),
        }

    def chain(checkpoint, selection, measurement, source):
        return {
            "checkpoint": {"path": str((tmp_path / checkpoint).resolve()), "sha256": digest},
            "selection": {"path": str((tmp_path / selection).resolve()), "sha256": _digest("b")},
            "measurement": {"path": str((tmp_path / measurement).resolve()), "sha256": _digest("c")},
            "source_commit": source,
            "expected_checkpoint_sha256": digest,
        }

    a12 = teacher(_digest("1"), "source-a12")
    a22 = teacher(_digest("2"), "source-a22")
    # The formal loader validates the receipt schema and hashes but deliberately
    # does not require these teacher matrix/source files to be present at eval.
    a12_chain = chain("a12.pth", "a12-selection.json", "a12-measurement.json", "source-a12")
    a22_chain = chain("a22.pth", "a22-selection.json", "a22-measurement.json", "source-a22")
    a12_chain["checkpoint"]["sha256"] = a12["checkpoint_sha256"]
    a22_chain["checkpoint"]["sha256"] = a22["checkpoint_sha256"]
    a12_chain["expected_checkpoint_sha256"] = a12["checkpoint_sha256"]
    a22_chain["expected_checkpoint_sha256"] = a22["checkpoint_sha256"]
    receipt = {
        "tau": 0.07, "temperature": 2.0, "coefficient": 0.5,
        "teacher_a12": a12, "teacher_a22": a22,
        "provenance": {
            "candidate_metadata_sha256": _digest("5"),
            "dataset_manifest_sha256": _digest("9"),
            "graph_manifest_sha256": _digest("0"),
            "query_binding_sha256": _digest("8"),
            "source_positions_sha256": _digest("4"),
            "manifest_path": str((tmp_path / "manifest.json").resolve()),
            "manifest_sha256": _digest("a"),
            "teacher_a12": a12_chain,
            "teacher_a22": a22_chain,
        },
    }
    selection = {
        "training_config": {
            "parent_initialization": parent_settings,
            "candidate_distillation": {
                "enabled": True, "tau": 0.07, "temperature": 2.0, "coefficient": 0.5,
            },
        },
        "initialization": parent_receipt,
        "parent_initialization": parent_receipt,
        "candidate_distillation": receipt,
    }
    checked = _validate_continuation_selection(selection)
    assert checked["candidate_distillation"]["teacher_a12"]["shape"] == [194119, 256]


def test_formal_legacy_initialization_receipt_is_not_parent_metadata():
    selection = {
        "training_config": {"parent_initialization": {"enabled": False}},
        "initialization": {"state": "complete_random_initialization_audit"},
    }
    assert _validate_continuation_selection(selection) is None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(char: str) -> str:
    return char * 64


def _teacher(tmp_path: Path, name: str, checkpoint: str, *, queries=4, width=3):
    path = tmp_path / f"{name}.bin"
    path.write_bytes((name * 23).encode())
    return {
        "matrix_sha256": _digest(name[0]),
        "shape": [queries, width],
        "dtype": "torch.float32",
        "raw_query_indices_sha256": _digest("1"),
        "candidate_indices_sha256": _digest("2"),
        "source_positions_sha256": _digest("3"),
        "candidate_metadata_sha256": _digest("a"),
        "checkpoint_sha256": checkpoint,
        "source_commit": "teacher-source",
        "matrix_path": str(path),
        "matrix_file_sha256": _sha(path),
        "query_target_rows_sha256": _digest("4"),
        "query_binding_sha256": _digest("5"),
    }


def _receipt(tmp_path: Path, *, queries=4, width=3):
    a12 = _teacher(tmp_path, "a12", _digest("b"), queries=queries, width=width)
    a22 = _teacher(tmp_path, "a22", _digest("c"), queries=queries, width=width)
    return {
        "tau": 0.07,
        "temperature": 2.0,
        "coefficient": 0.5,
        "teacher_a12": a12,
        "teacher_a22": a22,
        "provenance": {
            "candidate_metadata_sha256": _digest("a"),
            "dataset_manifest_sha256": _digest("f"),
            "graph_manifest_sha256": _digest("d"),
            "query_binding_sha256": _digest("5"),
            "source_positions_sha256": _digest("3"),
        },
    }


def test_teacher_receipt_requires_both_distinct_files_and_sources(tmp_path):
    receipt = _receipt(tmp_path)
    receipt["teacher_a22"]["source_commit"] = "a22-source"
    checked = validate_distillation_receipt(
        receipt,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_queries=4,
        expected_width=3,
        expected_teacher_checkpoints=(_digest("b"), _digest("c")),
    )
    assert checked["teacher_a12"]["shape"] == [4, 3]
    assert checked["teacher_a22"]["source_commit"] == "a22-source"
    receipt["teacher_a22"]["matrix_file_sha256"] = _digest("e")
    with pytest.raises(ValueError, match="changed"):
        validate_distillation_receipt(
            receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_queries=4,
            expected_width=3,
            expected_teacher_checkpoints=(_digest("b"), _digest("c")),
        )


def test_teacher_receipt_requires_selected_teacher_selections_when_requested(tmp_path, monkeypatch):
    import SpecEmbedding.utils.candidate_distillation_audit as distillation_audit

    # The source-chain contract is exercised here; the separate D33 field
    # validator has its own real-schema coverage and is stubbed to keep this
    # selection-binding fixture small.
    monkeypatch.setattr(distillation_audit, "_validate_d33_measurement_source", lambda *args, **kwargs: None)
    receipt = _receipt(tmp_path)
    chain = {}
    selection_shas = []
    checkpoint_shas = []
    for name, teacher, selection_char in (
        ("teacher_a12", receipt["teacher_a12"], "d"),
        ("teacher_a22", receipt["teacher_a22"], "e"),
    ):
        checkpoint = tmp_path / f"{name}.pth"
        checkpoint.write_bytes(f"{name}-checkpoint".encode())
        checkpoint_sha = _sha(checkpoint)
        teacher["checkpoint_sha256"] = checkpoint_sha
        selection = tmp_path / f"{name}_selection.json"
        selection.write_text(json.dumps({
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "source_commit": teacher["source_commit"],
        }), encoding="utf-8")
        selection_sha = _sha(selection)
        measurement = tmp_path / f"{name}_measurement.json"
        measurement.write_text(json.dumps({"state": "complete_train_candidate_refresh_measurement"}), encoding="utf-8")
        chain[name] = {
            "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha},
            "selection": {"path": str(selection), "sha256": selection_sha},
            "measurement": {"path": str(measurement), "sha256": _sha(measurement)},
            "source_commit": teacher["source_commit"],
            "expected_checkpoint_sha256": checkpoint_sha,
        }
        selection_shas.append(selection_sha)
        checkpoint_shas.append(checkpoint_sha)
    receipt["provenance"].update(chain)
    checked = validate_distillation_receipt(
        receipt,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_queries=4,
        expected_width=3,
        expected_teacher_checkpoints=tuple(checkpoint_shas),
        expected_teacher_selection_shas=tuple(selection_shas),
    )
    assert checked["source_chain"]["teacher_a12"]["selection"]["sha256"] == selection_shas[0]
    selection_path = Path(receipt["provenance"]["teacher_a12"]["selection"]["path"])
    selection_path.write_text(json.dumps({
        "checkpoint": str(tmp_path / "teacher_a12.pth"),
        "checkpoint_sha256": checkpoint_shas[0],
        "source_commit": "wrong-teacher-source",
    }), encoding="utf-8")
    receipt["provenance"]["teacher_a12"]["selection"]["sha256"] = _sha(selection_path)
    selection_shas[0] = receipt["provenance"]["teacher_a12"]["selection"]["sha256"]
    with pytest.raises(ValueError, match="selection source commit"):
        validate_distillation_receipt(
            receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_queries=4,
            expected_width=3,
            expected_teacher_checkpoints=tuple(checkpoint_shas),
            expected_teacher_selection_shas=tuple(selection_shas),
        )
    selection_path.write_text(json.dumps({
        "checkpoint": str(tmp_path / "teacher_a12.pth"),
        "checkpoint_sha256": checkpoint_shas[0],
        "source_commit": "teacher-source",
    }), encoding="utf-8")
    receipt["provenance"]["teacher_a12"]["selection"]["sha256"] = _sha(selection_path)
    selection_shas[0] = receipt["provenance"]["teacher_a12"]["selection"]["sha256"]
    failed_measurement = Path(receipt["provenance"]["teacher_a12"]["measurement"]["path"])
    failed_measurement.write_text(json.dumps({"state": "failed"}), encoding="utf-8")
    receipt["provenance"]["teacher_a12"]["measurement"]["sha256"] = _sha(failed_measurement)
    with pytest.raises(ValueError, match="not a complete D33 train measurement"):
        validate_distillation_receipt(
            receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_queries=4,
            expected_width=3,
            expected_teacher_checkpoints=tuple(checkpoint_shas),
            expected_teacher_selection_shas=tuple(selection_shas),
        )
    failed_measurement.write_text(json.dumps({"state": "complete_train_candidate_refresh_measurement"}), encoding="utf-8")
    receipt["provenance"]["teacher_a12"]["measurement"]["sha256"] = _sha(failed_measurement)
    del receipt["provenance"]["teacher_a22"]
    with pytest.raises(ValueError, match="teacher selection SHA"):
        validate_distillation_receipt(
            receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_queries=4,
            expected_width=3,
            expected_teacher_checkpoints=tuple(checkpoint_shas),
            expected_teacher_selection_shas=tuple(selection_shas),
        )


def test_first_batch_npz_is_recomputed_independently(tmp_path):
    receipt = _receipt(tmp_path)
    raw = np.arange(4, dtype=np.int64)
    candidates = np.array([[10, 11, -1], [20, -1, -1], [30, 31, 32], [40, 41, -1]], dtype=np.int64)
    sources = np.array([[100, 101, -1], [200, -1, -1], [300, 301, 302], [400, 401, -1]], dtype=np.int64)
    mask = candidates >= 0
    pointer = np.array([0, 1, 1, 3, 4], dtype=np.int64)
    student_positive = np.array([.1, .2, .3, .4], dtype=np.float32)
    teacher_positive = np.array([.1, .1, .35, .5], dtype=np.float32)
    student_negative = np.array([.2, .4, .1, .25], dtype=np.float32)
    teacher_negative = np.array([.15, .3, .2, .2], dtype=np.float32)
    student = np.zeros((4, 3), dtype=np.float64)
    teacher = np.zeros_like(student)
    student[:, 0], teacher[:, 0] = student_positive, teacher_positive
    for row, (start, stop) in enumerate(zip(pointer[:-1], pointer[1:], strict=True)):
        count = int(stop - start)
        student[row, 1:count + 1] = student_negative[start:stop]
        teacher[row, 1:count + 1] = teacher_negative[start:stop]
    scale = .14
    def log_softmax(value):
        value = np.where(mask, value / scale, -np.inf)
        maximum = np.max(value, axis=1, keepdims=True)
        return value - maximum - np.log(np.exp(value - maximum).sum(axis=1, keepdims=True))
    teacher_log = log_softmax(teacher)
    student_log = log_softmax(student)
    log_ratio = np.zeros_like(teacher_log)
    np.subtract(teacher_log, student_log, out=log_ratio, where=mask)
    weighted_kl = float((np.exp(teacher_log) * log_ratio * mask).sum(axis=1).mean() * 2)
    npz_path = tmp_path / "first_train_batch.npz"
    np.savez(
        npz_path,
        raw_query_indices=raw,
        candidate_indices=candidates,
        source_positions=sources,
        candidate_mask=mask,
        negative_ptr=pointer,
        student_positive_cosines=student_positive,
        student_negative_cosines=student_negative,
        teacher_positive_cosines=teacher_positive,
        teacher_negative_cosines=teacher_negative,
        weighted_kl=np.asarray(weighted_kl),
    )
    json_path = tmp_path / "first_train_batch.json"
    payload = {
        "state": "complete_first_candidate_distillation_batch",
        "stage": "stage2",
        "epoch": 1,
        "queries": 4,
        "raw_query_indices": raw.tolist(),
        "candidate_distillation": receipt,
        "candidate_loss_weight": 2.0,
        "weighted_kl": weighted_kl,
        "npz": {"path": str(npz_path), "sha256": _sha(npz_path)},
    }
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    molecule_identity = np.asarray(["unused"] * 50, dtype=object)
    target_identity = np.asarray(["target-0", "target-1", "target-2", "target-3"], dtype=object)
    for molecule, identity in {
        10: "target-0", 11: "negative-0", 20: "target-1", 30: "target-2",
        31: "negative-2a", 32: "negative-2b", 40: "target-3", 41: "negative-3",
    }.items():
        molecule_identity[molecule] = identity
    candidate_metadata = {
        "raw_query_indices": raw,
        "query_target_rows": raw.copy(),
        "candidate_indices": candidates,
        "source_positions": sources,
        "positive_mask": np.column_stack((np.ones(4, dtype=bool), np.zeros((4, 2), dtype=bool))),
        "target_identity_2d": target_identity,
        "mol_identity_2d": molecule_identity,
    }
    report, hashes = audit_first_batch(
        json_path,
        expected_raw_query_indices=raw,
        expected_distillation_receipt=receipt,
        expected_candidate_metadata_sha256=_digest("a"),
        candidate_metadata=candidate_metadata,
        expected_batch_size=4,
        expected_queries=4,
        expected_width=3,
    )
    assert report["negative_samples"] == 4
    assert report["candidate_binding"]["negative_samples"] == 4
    assert report["independent_weighted_kl"] == pytest.approx(weighted_kl, abs=2e-6)
    assert str(npz_path) in hashes
    tampered = {name: value for name, value in np.load(npz_path, allow_pickle=False).items()}
    tampered["weighted_kl"] = np.asarray(weighted_kl + 1e-2)
    np.savez(npz_path, **tampered)
    payload["npz"]["sha256"] = _sha(npz_path)
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="NumPy recomputation"):
        audit_first_batch(
            json_path,
            expected_raw_query_indices=raw,
            expected_distillation_receipt=receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_batch_size=4,
            expected_queries=4,
            expected_width=3,
        )


def test_real_first_batch_producer_omits_npz_kl_but_auditor_uses_json(tmp_path):
    """Exercise the trainer writer and the auditor with its nine-key NPZ schema."""

    receipt = _receipt(tmp_path)
    raw = np.arange(4, dtype=np.int64)
    candidates = np.array([[10, 11, -1], [20, -1, -1], [30, 31, 32], [40, 41, -1]], dtype=np.int64)
    sources = np.array([[100, 101, -1], [200, -1, -1], [300, 301, 302], [400, 401, -1]], dtype=np.int64)
    mask = candidates >= 0
    pointer = np.array([0, 1, 1, 3, 4], dtype=np.int64)
    student_positive = np.array([.1, .2, .3, .4], dtype=np.float32)
    teacher_positive = np.array([.1, .1, .35, .5], dtype=np.float32)
    student_negative = np.array([.2, .4, .1, .25], dtype=np.float32)
    teacher_negative = np.array([.15, .3, .2, .2], dtype=np.float32)
    student = np.zeros((4, 3), dtype=np.float64)
    teacher = np.zeros_like(student)
    student[:, 0], teacher[:, 0] = student_positive, teacher_positive
    for row, (start, stop) in enumerate(zip(pointer[:-1], pointer[1:], strict=True)):
        count = int(stop - start)
        student[row, 1:count + 1] = student_negative[start:stop]
        teacher[row, 1:count + 1] = teacher_negative[start:stop]
    scale = .14
    def log_softmax(value):
        value = np.where(mask, value / scale, -np.inf)
        maximum = np.max(value, axis=1, keepdims=True)
        return value - maximum - np.log(np.exp(value - maximum).sum(axis=1, keepdims=True))
    teacher_log = log_softmax(teacher)
    student_log = log_softmax(student)
    log_ratio = np.zeros_like(teacher_log)
    np.subtract(teacher_log, student_log, out=log_ratio, where=mask)
    weighted_kl = float((np.exp(teacher_log) * log_ratio * mask).sum(axis=1).mean() * 2)

    class Receipt:
        def receipt(self):
            return receipt

    trainer = SimpleNamespace(
        candidate_distillation=Receipt(),
        _distillation_first_batch_receipt=None,
        _distillation_first_batch_data={
            "raw_query_indices": torch.as_tensor(raw),
            "candidate_indices": torch.as_tensor(candidates),
            "source_positions": torch.as_tensor(sources),
            "candidate_mask": torch.as_tensor(mask),
            "negative_ptr": torch.as_tensor(pointer),
            "student_positive_cosines": torch.as_tensor(student_positive),
            "student_negative_cosines": torch.as_tensor(student_negative),
            "teacher_positive_cosines": torch.as_tensor(teacher_positive),
            "teacher_negative_cosines": torch.as_tensor(teacher_negative),
            "weighted_kl": weighted_kl,
        },
        save_dir=str(tmp_path),
        _active_stage_name="stage2",
        _active_epoch=1,
        candidate_loss_weight=2.0,
    )
    CandidateTrainerAlign._write_distillation_first_batch(
        trainer,
        base_loss=torch.tensor(.1), candidate_loss=torch.tensor(.2), total_loss=torch.tensor(.7),
    )
    json_path = tmp_path / "candidate_distillation" / "first_train_batch.json"
    npz_path = tmp_path / "candidate_distillation" / "first_train_batch.npz"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as arrays:
        assert "weighted_kl" not in arrays.files

    molecule_identity = np.asarray(["unused"] * 50, dtype=object)
    target_identity = np.asarray(["target-0", "target-1", "target-2", "target-3"], dtype=object)
    for molecule, identity in {
        10: "target-0", 11: "negative-0", 20: "target-1", 30: "target-2",
        31: "negative-2a", 32: "negative-2b", 40: "target-3", 41: "negative-3",
    }.items():
        molecule_identity[molecule] = identity
    candidate_metadata = {
        "raw_query_indices": raw,
        "query_target_rows": raw.copy(),
        "candidate_indices": candidates,
        "source_positions": sources,
        "positive_mask": np.column_stack((np.ones(4, dtype=bool), np.zeros((4, 2), dtype=bool))),
        "target_identity_2d": target_identity,
        "mol_identity_2d": molecule_identity,
    }
    report, _ = audit_first_batch(
        json_path,
        expected_raw_query_indices=raw,
        expected_distillation_receipt=receipt,
        expected_candidate_metadata_sha256=_digest("a"),
        candidate_metadata=candidate_metadata,
        expected_batch_size=4,
        expected_queries=4,
        expected_width=3,
    )
    assert report["independent_weighted_kl"] == pytest.approx(weighted_kl, abs=2e-6)

    original_payload = dict(payload)
    payload.pop("weighted_kl")
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="first_batch.weighted_kl"):
        audit_first_batch(
            json_path,
            expected_raw_query_indices=raw,
            expected_distillation_receipt=receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_batch_size=4,
            expected_queries=4,
            expected_width=3,
        )
    payload = dict(original_payload)
    payload["weighted_kl"] = float("nan")
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="first_batch.weighted_kl"):
        audit_first_batch(
            json_path,
            expected_raw_query_indices=raw,
            expected_distillation_receipt=receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_batch_size=4,
            expected_queries=4,
            expected_width=3,
        )
    payload = dict(original_payload)
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    with np.load(npz_path, allow_pickle=False) as arrays:
        legacy_arrays = {name: arrays[name] for name in arrays.files}
    legacy_arrays["weighted_kl"] = np.asarray(weighted_kl)
    np.savez(npz_path, **legacy_arrays)
    payload["npz"]["sha256"] = _sha(npz_path)
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    audit_first_batch(
        json_path,
        expected_raw_query_indices=raw,
        expected_distillation_receipt=receipt,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_batch_size=4,
        expected_queries=4,
        expected_width=3,
    )
    legacy_arrays["weighted_kl"] = np.asarray(weighted_kl + 1e-2)
    np.savez(npz_path, **legacy_arrays)
    payload["npz"]["sha256"] = _sha(npz_path)
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON receipt or NumPy recomputation"):
        audit_first_batch(
            json_path,
            expected_raw_query_indices=raw,
            expected_distillation_receipt=receipt,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_batch_size=4,
            expected_queries=4,
            expected_width=3,
        )


def test_a31_continuation_receipts_are_complete_and_hard_only(tmp_path):
    parent_checkpoint = tmp_path / "a12_parent.pth"
    parent_checkpoint.write_bytes(b"parent-checkpoint")
    parent_checkpoint_sha = _sha(parent_checkpoint)
    parent_selection = tmp_path / "a12_selection.json"
    parent_selection.write_text(json.dumps({
        "checkpoint": str(parent_checkpoint),
        "checkpoint_sha256": parent_checkpoint_sha,
    }), encoding="utf-8")
    parent_selection_sha = _sha(parent_selection)
    initialization = tmp_path / "initialization.json"
    initialization.write_text(json.dumps({
        "state": "complete_parent_alignment_initialization",
        "inherited_weights": True,
        "optimizer_reset": True,
        "scheduler_restored": False,
        "parent_checkpoint": str(parent_checkpoint),
        "parent_checkpoint_sha256": parent_checkpoint_sha,
        "parent_selection": str(parent_selection),
        "parent_selection_sha256": parent_selection_sha,
    }), encoding="utf-8")
    optimizer = tmp_path / "optimizer.json"
    parameter_names = ["model.weight", "logit_scale"]
    optimizer.write_text(json.dumps({
        "state": "complete_fresh_stage2_optimizer_initialization",
        "optimizer": "AdamW",
        "optimizer_state_entries": 0,
        "scheduler": "CosineAnnealingLR",
        "scheduler_tmax": 100,
        "all_trainable": True,
        "scheduler_last_epoch": 0,
        "parameter_names": parameter_names,
        "parameter_names_sha256": parameter_names_sha256(parameter_names),
        "parameter_groups": [
            {"index": 0, "parameter_names": ["model.weight"], "lr": 1e-4, "weight_decay": 1e-4},
            {"index": 1, "parameter_names": ["logit_scale"], "lr": 1e-4, "weight_decay": 1e-4},
        ],
    }), encoding="utf-8")
    init_binding = {"path": str(initialization), "sha256": _sha(initialization)}
    selection = {
        "initialization": init_binding,
        "parent_initialization": dict(init_binding),
        "optimizer_initialization": {"path": str(optimizer), "sha256": _sha(optimizer)},
        "stages": {"stage2": {"candidate_training": {
            "epochs": [{"epoch": 1, "queries": 4, "unique_queries": 4}],
        }}},
    }
    settings = {
        "parent_initialization": {
            "enabled": True,
            "optimizer_reset": True,
            "parent_checkpoint_sha256": parent_checkpoint_sha,
            "parent_selection_sha256": parent_selection_sha,
        },
        "candidate_distillation": {
            "enabled": False,
            "tau": 0.07,
            "temperature": 2.0,
            "coefficient": 0.5,
        },
    }
    report, hashes = audit_continuation_run(
        tmp_path, selection, settings,
        expected_parent_checkpoint_sha256=parent_checkpoint_sha,
        expected_parent_selection_sha256=parent_selection_sha,
        expected_train_queries=4,
        expected_candidate_width=3,
    )
    assert report["state"] == "complete_a31_continuation_audit"
    assert str(parent_checkpoint) in hashes
    selection["stages"]["stage2"]["candidate_training"]["epochs"][0][
        "distillation_loss_query_mean"
    ] = 0.0
    with pytest.raises(ValueError, match="hard-only continuation"):
        audit_continuation_run(
            tmp_path, selection, settings,
            expected_parent_checkpoint_sha256=parent_checkpoint_sha,
            expected_parent_selection_sha256=parent_selection_sha,
            expected_train_queries=4,
            expected_candidate_width=3,
        )
