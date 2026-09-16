import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from SpecEmbedding.config import ConfigObject, config
from SpecEmbedding.data.datasets_align import align_collate_fn
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, candidate_align_collate_fn
from SpecEmbedding.trainer.trainer_candidates import (
    CandidateDistillation,
    CandidateTrainerAlign,
    validate_candidate_distillation_settings,
)
from SpecEmbedding.utils.candidate_distillation import (
    TeacherMatrixBinding,
    TeacherScoreLookup,
    tensor_sha256,
)
from SpecEmbedding.utils.candidate_distillation_inputs import read_candidate_distillation_manifest
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def _candidate_dataset_with_alias_positive_mask(monkeypatch):
    """Use the existing graph fixture, including its identity aliases."""

    from tests.test_candidate_alignment import candidate_dataset

    original = candidate_dataset(monkeypatch)
    metadata = {
        key: (value.copy() if isinstance(value, np.ndarray) else copy.deepcopy(value))
        for key, value in original.candidates.metadata.items()
    }
    provenance = {**original.candidates.provenance, "sha256": _digest("a")}
    candidates = TrainingCandidateIndex(metadata, provenance, pool_cache_size=1)
    return CandidateAlignDataset(
        original.base,
        candidates,
        dataset_manifest_sha256="a" * 64,
        negative_count=16,
        seed=42,
        graph_cache_size=1,
    )


def _synthetic_distillation(dataset):
    metadata = dataset.candidates.metadata
    raw = torch.as_tensor(np.array(metadata["raw_query_indices"], copy=True), dtype=torch.long)
    target_rows = torch.as_tensor(np.array(metadata["query_target_rows"], copy=True), dtype=torch.long)
    candidates = torch.as_tensor(np.array(metadata["candidate_indices"], copy=True), dtype=torch.long)[target_rows]
    sources = torch.as_tensor(np.array(metadata["source_positions"], copy=True), dtype=torch.long)[target_rows]
    mask = candidates.ge(0)
    raw_count, width = candidates.shape

    def make_lookup(offset, checkpoint):
        scores = torch.arange(raw_count * width, dtype=torch.float32).reshape(raw_count, width)
        scores = (scores + float(offset)) / 100.0
        binding = TeacherMatrixBinding(
            matrix_sha256=tensor_sha256(scores),
            shape=tuple(scores.shape),
            dtype=str(scores.dtype),
            raw_query_indices_sha256=tensor_sha256(raw),
            candidate_indices_sha256=tensor_sha256(candidates),
            source_positions_sha256=tensor_sha256(sources),
            candidate_metadata_sha256=_digest("a"),
            checkpoint_sha256=_digest(checkpoint),
            source_commit=f"synthetic-{checkpoint}",
        )
        return TeacherScoreLookup(
            scores,
            raw,
            candidates,
            sources,
            mask,
            binding,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_checkpoint_sha256=_digest(checkpoint),
            expected_source_commit=f"synthetic-{checkpoint}",
        )

    return CandidateDistillation(
        make_lookup(0.0, "b"),
        make_lookup(0.5, "c"),
        provenance={"state": "synthetic_candidate_distillation"},
    )


def _run_synthetic_candidate_fit(monkeypatch, tmp_path, *, distillation, initial_state, rng_state):
    from tests.test_candidate_alignment import small_model

    dataset = _candidate_dataset_with_alias_positive_mask(monkeypatch)
    loader = DataLoader(dataset, batch_size=2, collate_fn=candidate_align_collate_fn)
    val_loader = DataLoader(dataset.base, batch_size=2, collate_fn=align_collate_fn)
    model = small_model()
    model.load_state_dict(initial_state, strict=True)
    counts = {"alignment_forward": 0, "spec_tower": 0, "mol_tower": 0}
    handles = [
        model.register_forward_hook(lambda *_: counts.__setitem__(
            "alignment_forward", counts["alignment_forward"] + 1)),
        model.spec_encoder.register_forward_hook(lambda *_: counts.__setitem__(
            "spec_tower", counts["spec_tower"] + 1)),
        model.mol_encoder.register_forward_hook(lambda *_: counts.__setitem__(
            "mol_tower", counts["mol_tower"] + 1)),
    ]
    try:
        trainer = CandidateTrainerAlign(
            model,
            loader,
            val_loader,
            torch.device("cpu"),
            save_dir=str(tmp_path),
            candidate_loss_weight=2.0,
            candidate_distillation=distillation,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        torch.set_rng_state(rng_state.clone())
        trainer.fit(epochs=1, optimizer=optimizer, stage_name="stage2", patience=5)
    finally:
        for handle in handles:
            handle.remove()
    return trainer, model, counts, torch.get_rng_state().clone()


def _digest(value):
    return value * 64


def _lookup():
    scores = torch.tensor([[0.9, 0.2, -0.1], [0.7, 0.4, 0.0]], dtype=torch.float32)
    raw = torch.tensor([10, 11], dtype=torch.long)
    candidates = torch.tensor([[7, 4, 5], [8, 3, -1]], dtype=torch.long)
    sources = torch.tensor([[20, 21, 22], [30, 31, -1]], dtype=torch.long)
    mask = torch.tensor([[True, True, True], [True, True, False]])
    binding = TeacherMatrixBinding(
        matrix_sha256=tensor_sha256(scores),
        shape=tuple(scores.shape),
        dtype=str(scores.dtype),
        raw_query_indices_sha256=tensor_sha256(raw),
        candidate_indices_sha256=tensor_sha256(candidates),
        source_positions_sha256=tensor_sha256(sources),
        candidate_metadata_sha256=_digest("a"),
        checkpoint_sha256=_digest("b"),
        source_commit="synthetic",
    )
    return TeacherScoreLookup(
        scores, raw, candidates, sources, mask, binding,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_checkpoint_sha256=_digest("b"),
        expected_source_commit="synthetic",
    )


def test_real_candidate_fit_has_no_kd_forward_or_rng_side_effect(monkeypatch, tmp_path):
    """Exercise the trainer loop, rather than only its private KD helper."""

    from tests.test_candidate_alignment import small_model

    torch.manual_seed(7123)
    initial_model = small_model()
    initial_state = copy.deepcopy(initial_model.state_dict())
    initial_rng = torch.get_rng_state().clone()

    legacy, legacy_model, legacy_calls, legacy_rng = _run_synthetic_candidate_fit(
        monkeypatch,
        tmp_path / "legacy",
        distillation=None,
        initial_state=initial_state,
        rng_state=initial_rng,
    )
    a31_disabled, a31_model, a31_calls, a31_rng = _run_synthetic_candidate_fit(
        monkeypatch,
        tmp_path / "a31_disabled",
        distillation=None,
        initial_state=initial_state,
        rng_state=initial_rng,
    )
    assert legacy_calls == a31_calls == {
        "alignment_forward": 4,
        "spec_tower": 4,
        "mol_tower": 6,
    }
    assert torch.equal(legacy_rng, a31_rng)
    for name, value in legacy_model.state_dict().items():
        torch.testing.assert_close(value, a31_model.state_dict()[name], rtol=0, atol=0)
    assert legacy.stage_summaries["stage2"]["candidate_training"]["candidate_loss_weight"] == 2.0
    assert "distillation" not in legacy.stage_summaries["stage2"]["candidate_training"]

    teacher_dataset = _candidate_dataset_with_alias_positive_mask(monkeypatch)
    distillation = _synthetic_distillation(teacher_dataset)
    a32, a32_model, a32_calls, a32_rng = _run_synthetic_candidate_fit(
        monkeypatch,
        tmp_path / "a32",
        distillation=distillation,
        initial_state=initial_state,
        rng_state=initial_rng,
    )
    assert a32_calls == legacy_calls
    assert torch.equal(a32_rng, legacy_rng)
    for name, value in a32_model.state_dict().items():
        assert torch.isfinite(value).all()

    first = a32.stage_summaries["stage2"]["candidate_training"]["first_batch"]
    first_path = first["path"]
    payload = json.loads(Path(first_path).read_text(encoding="utf-8"))
    assert payload["state"] == "complete_first_candidate_distillation_batch"
    assert Path(payload["npz"]["path"]).is_file()
    assert payload["total_loss"] == pytest.approx(
        payload["base_loss"] + 2.0 * payload["candidate_loss"] + payload["weighted_kl"],
        abs=1e-7,
    )
    epoch = a32.stage_summaries["stage2"]["candidate_training"]["epochs"][0]
    assert math.isfinite(epoch["distillation_loss_query_mean"])
    assert epoch["distillation_loss_query_mean"] >= 0.0


def test_main_parses_parent_and_teacher_bindings_into_training(monkeypatch, tmp_path):
    import train_align as entry

    parent_checkpoint = tmp_path / "parent.pth"
    parent_checkpoint.write_bytes(b"synthetic-parent")
    parent_selection = tmp_path / "parent-selection.json"
    parent_selection.write_text("{}\n", encoding="utf-8")
    parent_checkpoint_sha = hashlib.sha256(parent_checkpoint.read_bytes()).hexdigest()
    parent_selection_sha = hashlib.sha256(parent_selection.read_bytes()).hexdigest()
    manifest = tmp_path / "teacher-manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    candidate_input = tmp_path / "candidate-input.json"
    candidate_input.write_text("{}\n", encoding="utf-8")
    validation_index = tmp_path / "validation-index.json"
    validation_index.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "main-output"
    parent = ConfigObject({
        "enabled": True,
        "parent_checkpoint": str(parent_checkpoint.resolve()),
        "parent_checkpoint_sha256": parent_checkpoint_sha,
        "parent_selection": str(parent_selection.resolve()),
        "parent_selection_sha256": parent_selection_sha,
        "optimizer_reset": True,
    })
    candidates = ConfigObject({
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    })
    distillation_config = ConfigObject({
        "enabled": True,
        "tau": 0.07,
        "temperature": 2.0,
        "coefficient": 0.5,
    })
    monkeypatch.setattr(config.train.align, "parent_initialization", parent)
    monkeypatch.setattr(config.train.align, "candidate_supervision", candidates)
    monkeypatch.setattr(config.train.align, "candidate_distillation", distillation_config)
    monkeypatch.setattr(config.train.align, "metric_for_best", "validation_top1_then_mrr")
    monkeypatch.setattr(config.model.mol_encoder, "graph_policy", "rdkit_sanitized")
    monkeypatch.setenv("SPECEMBEDDING_REQUIRE_CUDA", "1")

    classified = {"train_data": {}, "train_keys": [], "val_data": {}, "val_keys": []}
    fulltrain_audit = {"validation_exclusion_report": {"query_indices": [], "smiles": [], "keys": []}}
    teacher_binding = object()
    captured = {}

    def fake_train_align(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(state_dict=lambda: {})

    monkeypatch.setattr(entry, "read_candidate_training_input",
                        lambda *args, **kwargs: (object(), {"state": "synthetic"},
                                                 {"path": str(candidate_input), "sha256": "candidate"}))
    monkeypatch.setattr(entry, "read_candidate_distillation_manifest",
                        lambda *args, **kwargs: teacher_binding)
    monkeypatch.setattr(entry, "load_validation_index", lambda *args, **kwargs: {})
    monkeypatch.setattr(entry, "AlignmentRetrievalValidator", lambda *args, **kwargs: object())
    monkeypatch.setattr(entry, "classified_full_spectra", lambda *args, **kwargs: (classified, fulltrain_audit))
    monkeypatch.setattr(entry, "train_align", fake_train_align)
    monkeypatch.setattr(entry, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(entry, "startup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(entry, "set_seed", lambda *args, **kwargs: None)
    monkeypatch.setattr(entry, "resolve_device", lambda *args, **kwargs: torch.device("cpu"))
    monkeypatch.setattr(entry.torch, "save", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", [
        "train_align.py",
        "--save_dir", str(output),
        "--formal-fulltrain",
        "--device", "cuda:0",
        "--validation-index", str(validation_index),
        "--candidate-training-input", str(candidate_input),
        "--candidate-distillation-manifest", str(manifest),
        "--candidate-distillation-manifest-sha256", hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "--alignment-parent-checkpoint", str(parent_checkpoint),
        "--alignment-parent-checkpoint-sha256", parent_checkpoint_sha,
        "--alignment-parent-selection", str(parent_selection),
        "--alignment-parent-selection-sha256", parent_selection_sha,
        "--exclude-val-query-indices", "7686", "7687", "7688", "8464", "8465", "8466",
    ])

    entry.main()

    assert captured["alignment_initialization"] == parent.to_dict()
    assert captured["candidate_distillation"] is teacher_binding
    assert captured["selection_metadata"]["candidate_distillation_manifest"] == {
        "path": str(manifest.resolve()),
        "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }


def test_candidate_trainer_kd_reuses_existing_vectors_and_exact_source_bindings():
    lookup = _lookup()
    trainer = object.__new__(CandidateTrainerAlign)
    trainer.candidate_distillation = CandidateDistillation(lookup, lookup)
    trainer._raw_to_local_position = {10: 0, 11: 1}
    trainer._positive_candidate_indices = np.asarray([7, 8], dtype=np.int64)
    trainer._positive_source_positions = np.asarray([20, 30], dtype=np.int64)

    f_spec = torch.tensor([[1.0, 0.0], [0.8, 0.6]], requires_grad=True)
    f_positive = torch.tensor([[0.9, 0.1], [0.5, 0.5]], requires_grad=True)
    f_negative = torch.tensor([[0.0, 1.0], [-0.6, 0.8], [0.2, 0.98]], requires_grad=True)
    batch = SimpleNamespace(
        raw_query_indices=torch.tensor([10, 11], dtype=torch.long),
        negative_ptr=torch.tensor([0, 2, 3], dtype=torch.long),
        candidate_indices=torch.tensor([4, 5, 3], dtype=torch.long),
        source_positions=torch.tensor([21, 22, 31], dtype=torch.long),
    )

    loss = trainer._candidate_distillation_loss(f_spec, f_positive, f_negative, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert f_spec.grad is not None and torch.isfinite(f_spec.grad).all()
    assert f_positive.grad is not None and torch.isfinite(f_positive.grad).all()
    assert f_negative.grad is not None and torch.isfinite(f_negative.grad).all()


def test_candidate_distillation_rejects_wrong_positive_source_without_identity_fallback():
    lookup = _lookup()
    trainer = object.__new__(CandidateTrainerAlign)
    trainer.candidate_distillation = CandidateDistillation(lookup, lookup)
    trainer._raw_to_local_position = {10: 0}
    trainer._positive_candidate_indices = np.asarray([7], dtype=np.int64)
    trainer._positive_source_positions = np.asarray([999], dtype=np.int64)
    batch = SimpleNamespace(
        raw_query_indices=torch.tensor([10], dtype=torch.long),
        negative_ptr=torch.tensor([0, 1], dtype=torch.long),
        candidate_indices=torch.tensor([4], dtype=torch.long),
        source_positions=torch.tensor([21], dtype=torch.long),
    )
    f_spec = torch.tensor([[1.0, 0.0]])
    f_positive = torch.tensor([[1.0, 0.0]])
    f_negative = torch.tensor([[0.0, 1.0]])
    try:
        trainer._candidate_distillation_loss(f_spec, f_positive, f_negative, batch)
    except ValueError as error:
        assert "absent" in str(error)
    else:
        raise AssertionError("invalid positive source was silently replaced")


def test_candidate_distillation_config_gate_is_strict_and_fixed():
    assert validate_candidate_distillation_settings(None)["enabled"] is False
    assert validate_candidate_distillation_settings({
        "enabled": False, "tau": 0.07, "temperature": 2.0, "coefficient": 0.5,
    })["enabled"] is False
    with pytest.raises(ValueError, match="unknown candidate"):
        validate_candidate_distillation_settings({
            "enabled": False, "tau": 0.07, "temperature": 2.0,
            "coefficient": 0.5, "teacher": "must-not-be-read",
        })
    with pytest.raises(ValueError, match="fixes temperature"):
        validate_candidate_distillation_settings({
            "enabled": True, "tau": 0.07, "temperature": 3.0, "coefficient": 0.5,
        })


def _manifest_teacher(tmp_path, name, checkpoint, scores, raw, candidates, sources, target_rows):
    matrix_path = tmp_path / f"{name}.npy"
    np.save(matrix_path, scores, allow_pickle=False)
    file_sha = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    checkpoint_path = tmp_path / f"{name}.checkpoint"
    checkpoint_path.write_bytes(f"checkpoint-{name}-{checkpoint}".encode())
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    selection_path = tmp_path / f"{name}.selection.json"
    selection_path.write_text(json.dumps({
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
    }) + "\n", encoding="utf-8")
    selection_sha = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    measurement_path = tmp_path / f"{name}.measurement.json"
    measurement_path.write_text(json.dumps({"state": "synthetic_measurement", "teacher": name}) + "\n",
                                encoding="utf-8")
    measurement_sha = hashlib.sha256(measurement_path.read_bytes()).hexdigest()
    query_binding = torch.stack((raw, target_rows), dim=1)
    binding = TeacherMatrixBinding(
        matrix_sha256=tensor_sha256(scores),
        shape=tuple(scores.shape),
        dtype=str(scores.dtype),
        raw_query_indices_sha256=tensor_sha256(raw),
        candidate_indices_sha256=tensor_sha256(candidates),
        source_positions_sha256=tensor_sha256(sources),
        candidate_metadata_sha256=_digest("a"),
        checkpoint_sha256=checkpoint_sha,
        source_commit="synthetic-cli",
        matrix_path=str(matrix_path),
        matrix_file_sha256=file_sha,
        query_target_rows_sha256=tensor_sha256(target_rows),
        query_binding_sha256=tensor_sha256(query_binding),
    )
    return {
        "binding": binding.to_mapping(),
        "matrix": {"path": str(matrix_path), "sha256": file_sha, "format": "npy"},
        "checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_sha},
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "measurement": {"path": str(measurement_path), "sha256": measurement_sha},
        "expected_checkpoint_sha256": checkpoint_sha,
        "expected_selection_sha256": selection_sha,
        "expected_source_commit": "synthetic-cli",
    }


def test_cli_manifest_loads_two_teachers_against_candidate_source_order(tmp_path):
    raw = torch.tensor([10, 11], dtype=torch.long)
    target_rows = torch.tensor([0, 1], dtype=torch.long)
    candidates = torch.tensor([[7, 4, -1], [8, 3, 5]], dtype=torch.long)
    sources = torch.tensor([[20, 21, -1], [30, 31, 32]], dtype=torch.long)
    a12_scores = torch.tensor([[0.9, 0.2, 0.0], [0.7, 0.4, -0.1]], dtype=torch.float32)
    a22_scores = torch.tensor([[0.8, 0.1, 0.3], [0.6, 0.5, 0.2]], dtype=torch.float32)
    candidate_index = SimpleNamespace(
        metadata={
            "raw_query_indices": raw.numpy(),
            "query_target_rows": target_rows.numpy(),
            "candidate_indices": candidates.numpy(),
            "source_positions": sources.numpy(),
        },
        provenance={"sha256": _digest("a")},
    )
    query_binding = torch.stack((raw, target_rows), dim=1)
    manifest = {
        "state": "complete_candidate_distillation_manifest",
        "candidate_metadata_sha256": _digest("a"),
        "provenance": {
            "candidate_metadata_sha256": _digest("a"),
            "dataset_manifest_sha256": _digest("7"),
            "graph_manifest_sha256": _digest("d"),
            "query_binding_sha256": tensor_sha256(query_binding),
            "source_positions_sha256": tensor_sha256(sources),
        },
        "teacher_a12": _manifest_teacher(
            tmp_path, "a12", _digest("b"), a12_scores, raw, candidates, sources, target_rows
        ),
        "teacher_a22": _manifest_teacher(
            tmp_path, "a22", _digest("c"), a22_scores, raw, candidates, sources, target_rows
        ),
    }
    manifest_path = tmp_path / "teacher_manifest.json"
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    binding = read_candidate_distillation_manifest(
        manifest_path, candidate_index, expected_manifest_sha256=manifest_sha
    )
    observed = binding.teacher_a12.lookup(
        raw[:1], candidates[:1, :2], sources[:1, :2], torch.ones((1, 2), dtype=torch.bool)
    )
    assert np.allclose(observed.numpy(), np.asarray([[0.9, 0.2]], dtype=np.float32), atol=1e-7, rtol=0)
    assert binding.teacher_a22.binding.checkpoint_sha256 != binding.teacher_a12.binding.checkpoint_sha256
    assert binding.provenance["manifest_path"] == str(manifest_path.resolve())
    assert binding.provenance["manifest_sha256"] == manifest_sha
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch before loading"):
        read_candidate_distillation_manifest(
            manifest_path, candidate_index, expected_manifest_sha256="0" * 64
        )


def test_cli_manifest_rejects_matrix_rewrite_before_teacher_binding(tmp_path):
    raw = torch.tensor([10], dtype=torch.long)
    target_rows = torch.tensor([0], dtype=torch.long)
    candidates = torch.tensor([[7, 4]], dtype=torch.long)
    sources = torch.tensor([[20, 21]], dtype=torch.long)
    scores = torch.tensor([[0.9, 0.2]], dtype=torch.float32)
    candidate_index = SimpleNamespace(
        metadata={
            "raw_query_indices": raw.numpy(),
            "query_target_rows": target_rows.numpy(),
            "candidate_indices": candidates.numpy(),
            "source_positions": sources.numpy(),
        },
        provenance={"sha256": _digest("a")},
    )
    query_binding = torch.stack((raw, target_rows), dim=1)
    entry = _manifest_teacher(tmp_path, "teacher", _digest("b"), scores, raw, candidates, sources, target_rows)
    manifest = {
        "state": "complete_candidate_distillation_manifest",
        "candidate_metadata_sha256": _digest("a"),
        "provenance": {
            "candidate_metadata_sha256": _digest("a"),
            "dataset_manifest_sha256": _digest("7"),
            "graph_manifest_sha256": _digest("d"),
            "query_binding_sha256": tensor_sha256(query_binding),
            "source_positions_sha256": tensor_sha256(sources),
        },
        "teacher_a12": entry,
        "teacher_a22": entry,
    }
    # Make the two checkpoint bindings distinct while leaving the rewritten file stale.
    manifest["teacher_a22"] = json.loads(json.dumps(entry))
    manifest["teacher_a22"]["binding"]["checkpoint_sha256"] = _digest("c")
    manifest_path = tmp_path / "teacher_manifest.json"
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    (tmp_path / "teacher.npy").write_bytes(b"rewritten")
    with pytest.raises(ValueError, match="matrix changed"):
        read_candidate_distillation_manifest(manifest_path, candidate_index)
