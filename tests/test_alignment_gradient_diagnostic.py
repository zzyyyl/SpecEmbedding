"""CPU synthetic tests for the fixed-input alignment gradient diagnostic."""

from __future__ import annotations

import hashlib
import json
import pickle
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from SpecEmbedding.loss_align import ContrastiveAlignmentLoss
from SpecEmbedding.utils.alignment_gradient_diagnostic import (
    GradientBatch,
    compute_gradient_batch,
    contrastive_loss_components,
    file_binding,
    load_prepared_batches,
    load_train_only_candidate_input,
    model_state_digest,
    prepare_fixed_batches,
    preserve_diagnostic_state,
    run_gradient_diagnostic,
    validate_formal_protocol,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


class TinyAlignmentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.spec_encoder = nn.Linear(2, 4)
        self.spec_proj = nn.Linear(4, 3)
        self.mol_encoder = nn.Linear(2, 4)
        self.mol_proj = nn.Linear(4, 3)
        self.logit_scale = nn.Parameter(torch.tensor(0.3))

    def encode_spec(self, mz, intensity, mask, *, adduct_ids=None):
        del mask, adduct_ids
        return self.spec_proj(torch.tanh(self.spec_encoder(torch.stack((mz.mean(1), intensity.mean(1)), dim=1))))

    def encode_mol(self, molecules, normalize=False):
        result = self.mol_proj(torch.tanh(self.mol_encoder(molecules)))
        return torch.nn.functional.normalize(result, dim=-1) if normalize else result

    def get_logit_scale(self):
        return self.logit_scale.exp().clamp(max=100)


class SparseGradientModel(TinyAlignmentModel):
    """Synthetic model with one unused parameter and one candidate-only parameter."""

    def __init__(self):
        super().__init__()
        self.unused = nn.Parameter(torch.tensor(0.7))
        self.candidate_only = nn.Parameter(torch.tensor(0.2))

    def encode_mol(self, molecules, normalize=False):
        result = super().encode_mol(molecules, normalize=False)
        if molecules.shape[0] != 4:
            result = result + self.candidate_only
        return torch.nn.functional.normalize(result, dim=-1) if normalize else result


class NonFiniteAlignmentModel(TinyAlignmentModel):
    def encode_spec(self, mz, intensity, mask, *, adduct_ids=None):
        result = super().encode_spec(mz, intensity, mask, adduct_ids=adduct_ids)
        result = result.clone()
        result[0, 0] = float("nan")
        return result


def _batch() -> GradientBatch:
    batch_size = 4
    mz = torch.tensor([[1., 2.], [2., 1.], [3., 1.], [1., 3.]])
    intensity = torch.tensor([[.2, .8], [.7, .3], [.4, .6], [.9, .1]])
    molecule = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 1.]])
    negative = torch.tensor([[0., 1.], [1., 1.], [-1., 1.], [1., 0.], [0., -1.]])
    return GradientBatch(
        spec_mz=mz,
        spec_intensity=intensity,
        spec_mask=torch.zeros_like(mz, dtype=torch.bool),
        molecules=molecule,
        negative_graphs=negative,
        labels=("A", "A", "B", "C"),
        negative_ptr=torch.tensor([0, 2, 3, 5, 5]),
        raw_query_indices=np.arange(batch_size, dtype=np.int64),
        candidate_indices=np.asarray([2, 3, 4, 5, 6], dtype=np.int32),
        source_positions=np.asarray([0, 1, 0, 1, 0], dtype=np.int32),
        negative_identity_2d=("B", "C", "C", "D", "E"),
        positive_identity_2d=("A", "A", "B", "C"),
    )


def _empty_negative_batch() -> GradientBatch:
    batch = _batch()
    return GradientBatch(
        spec_mz=batch.spec_mz,
        spec_intensity=batch.spec_intensity,
        spec_mask=batch.spec_mask,
        molecules=batch.molecules,
        negative_graphs=torch.empty((0, 2)),
        labels=batch.labels,
        negative_ptr=torch.zeros(5, dtype=torch.long),
        raw_query_indices=batch.raw_query_indices,
        candidate_indices=np.empty(0, dtype=np.int32),
        source_positions=np.empty(0, dtype=np.int32),
        positive_identity_2d=batch.positive_identity_2d,
    )


def _tiny_protocol() -> dict:
    return {
        "seed": 42,
        "source_epoch": 22,
        "batch_size": 4,
        "batch_starts": [0],
        "negative_count": 3,
        "graph_augmentation": False,
        "spectrum_augmentation": False,
        "eval_mode": True,
    }


def _write_train_only_binding_fixture(root: Path) -> tuple[Path, Path, str, dict[str, Any]]:
    from SpecEmbedding.utils.training_candidates import SAMPLING_POLICY

    data_root = root / "data"
    metadata_root = root / "metadata"
    data_root.mkdir(parents=True)
    metadata_root.mkdir()
    train_path = data_root / "train.pkl"
    candidate_path = data_root / "candidates_mass.pkl"
    rejection_path = data_root / "invalid_graph_mass.jsonl"
    with train_path.open("wb") as handle:
        pickle.dump({"train": 1}, handle)
    with candidate_path.open("wb") as handle:
        pickle.dump({"C": ["N"]}, handle)
    rejection_path.write_text('{"target": "C", "rejected": []}\n', encoding="utf-8")
    dataset_manifest = {
        "outputs": {
            "train.pkl": {"sha256": file_binding(train_path)["sha256"]},
            "candidates_mass.pkl": {"sha256": file_binding(candidate_path)["sha256"]},
        },
        "candidate_audits": {
            "mass": {"graph_rejections": {
                "file": rejection_path.name, "sha256": file_binding(rejection_path)["sha256"]
            }}
        },
    }
    manifest_path = data_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(dataset_manifest), encoding="utf-8")
    manifest_binding = file_binding(manifest_path)
    metadata_path = metadata_root / "candidate_training_metadata.pkl"
    metadata = {
        "source_data_manifest_sha256": manifest_binding["sha256"],
        "source_train_sha256": file_binding(train_path)["sha256"],
        "source_candidates_sha256": file_binding(candidate_path)["sha256"],
        "raw_query_indices": np.asarray([0], dtype=np.int32),
    }
    with metadata_path.open("wb") as handle:
        pickle.dump(metadata, handle)
    metadata_binding = file_binding(metadata_path)
    preparation_path = metadata_root / "receipt.json"
    preparation = {
        "state": "complete",
        "metadata_file": metadata_path.name,
        "metadata_bytes": metadata_binding["bytes"],
        "metadata_sha256": metadata_binding["sha256"],
    }
    preparation_path.write_text(json.dumps(preparation), encoding="utf-8")
    preparation_binding = file_binding(preparation_path)
    verification_path = metadata_root / "verification.json"
    observed = {
        "queries": 1, "target_rows": 1, "candidate_entries": 1,
    }
    verification = {
        "state": "verified",
        "metadata_sha256": metadata_binding["sha256"],
        "receipt_sha256": preparation_binding["sha256"],
        "raw_queries_compared": 1,
        "target_rows_compared": 1,
        "candidate_entries_compared": 1,
        "positive_mask_matches_identity_and_exact_source_target": True,
        "candidate_source_order_and_graph_exclusions_match": True,
        "heldout_labels_in_training_metadata": False,
    }
    verification_path.write_text(json.dumps(verification), encoding="utf-8")
    verification_binding = file_binding(verification_path)
    settings = {
        "enabled": True, "negative_count": 16, "loss_weight": 2.0,
        "pool_cache_size": 128, "graph_cache_size": 10000,
    }
    provenance = {
        "path": str(metadata_path.resolve()),
        "sha256": metadata_binding["sha256"],
        "receipt_sha256": preparation_binding["sha256"],
        "verification_sha256": verification_binding["sha256"],
        "dataset_manifest_sha256": manifest_binding["sha256"],
        "observed": observed,
        "sampling_policy": SAMPLING_POLICY,
    }
    candidate_input_path = root / "candidate_training_input.json"
    candidate_input_path.write_text(
        json.dumps({"state": "complete", "settings": settings, "provenance": provenance}),
        encoding="utf-8",
    )
    return candidate_input_path, data_root, manifest_binding["sha256"], {
        "settings": settings, "metadata": metadata, "observed": observed,
    }


def test_in_batch_components_match_production_bidirectional_loss():
    torch.manual_seed(3)
    spec = torch.randn(4, 5)
    mol = torch.randn(4, 5)
    scale = torch.tensor(2.7)
    labels = torch.tensor([0, 0, 1, 2])
    components = contrastive_loss_components(spec, mol, scale, labels)
    expected = ContrastiveAlignmentLoss()(spec, mol, scale, labels)
    assert components["L_IB"].item() == pytest.approx(expected.item(), abs=0.0, rel=0.0)
    assert components["L_s2m"].dtype == spec.dtype
    assert components["L_m2s"].dtype == spec.dtype


def test_shared_forward_gradients_have_no_parameter_grad_or_update_and_restore_state():
    model = TinyAlignmentModel()
    model.train()
    batch = _batch()
    before = model_state_digest(model)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    result = run_gradient_diagnostic(model, [batch], device="cpu", protocol=_tiny_protocol())
    assert result["state"] == "complete_h2_gradient_diagnostic"
    assert result["state_sha256_before"] == before == result["state_sha256_after"]
    assert model.training is True
    assert random.getstate() == python_state
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy_state[0] and np.array_equal(after_numpy[1], numpy_state[1])
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert all(parameter.grad is None for parameter in model.parameters())
    row = result["batches"][0]
    assert row["losses"]["weighted_L_C"] == pytest.approx(2 * row["losses"]["L_C"])
    assert row["negative_identity_overlap_count"] == 3
    assert row["gradient"]["all_trainable"]["g_A12"]["parameter_count"] > 0
    assert row["gradient"]["cosines"]["g_IB_vs_g_C"] is not None


def test_compute_gradient_uses_candidate_loss_and_preserves_missing_gradient_accounting():
    model = TinyAlignmentModel()
    row = compute_gradient_batch(model, _batch(), "cpu")
    assert row["finite"] is True
    assert set(row["gradient"]["groups"]) >= {"spec_encoder", "spec_proj", "mol_encoder", "mol_proj", "logit_scale"}
    assert row["gradient"]["all_trainable"]["g_IB"]["missing_grad_parameters"] == []
    assert row["gradient"]["all_trainable"]["g_C"]["missing_grad_parameters"] == []
    assert row["candidate_score_quantiles"]["positive"]["min"] is not None
    assert row["candidate_score_quantiles"]["negative"]["max"] is not None
    assert row["candidate_query_loss_quantiles"]["median"] is not None
    assert set(row["gradient"]["layers"]) == {name for name, _ in model.named_parameters()}


def test_gradient_norm_and_cosine_match_independent_autograd_oracle():
    model = TinyAlignmentModel()
    batch = _batch()
    result = compute_gradient_batch(model, batch, "cpu")
    spec = model.encode_spec(batch.spec_mz, batch.spec_intensity, batch.spec_mask)
    positive = model.encode_mol(batch.molecules)
    negative = model.encode_mol(batch.negative_graphs)
    scale = model.get_logit_scale()
    spec_n = torch.nn.functional.normalize(spec, dim=-1)
    positive_n = torch.nn.functional.normalize(positive, dim=-1)
    negative_n = torch.nn.functional.normalize(negative, dim=-1)
    logits = spec_n @ positive_n.T * scale
    labels = list(batch.labels)
    mask = torch.tensor([[left == right for right in labels] for left in labels], dtype=torch.bool)
    log_probs = torch.log_softmax(logits, dim=1)
    ib_spec = (-(log_probs * mask).sum(1) / mask.sum(1)).mean()
    ib_mol = (-(torch.log_softmax(logits.T, dim=1) * mask.T).sum(1) / mask.T.sum(1)).mean()
    ib = (ib_spec + ib_mol) / 2
    rows = []
    for row in range(batch.batch_size):
        start, end = int(batch.negative_ptr[row]), int(batch.negative_ptr[row + 1])
        row_logits = torch.cat((
            (spec_n[row] * positive_n[row]).sum().reshape(1) * scale,
            (spec_n[row] * negative_n[start:end]).sum(dim=1) * scale,
        ))
        rows.append(torch.nn.functional.cross_entropy(
            row_logits.reshape(1, -1), torch.zeros(1, dtype=torch.long)
        ))
    candidate = torch.stack(rows).mean()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    ib_grads = torch.autograd.grad(ib, parameters, retain_graph=True, allow_unused=True)
    candidate_grads = torch.autograd.grad(candidate, parameters, allow_unused=True)
    ib_flat = torch.cat([
        (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
        for parameter, gradient in zip(parameters, ib_grads, strict=True)
    ]).to(torch.float64)
    candidate_flat = torch.cat([
        (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
        for parameter, gradient in zip(parameters, candidate_grads, strict=True)
    ]).to(torch.float64)
    assert result["losses"]["L_IB"] == pytest.approx(float(ib), abs=1e-7)
    assert result["losses"]["L_C"] == pytest.approx(float(candidate), abs=1e-7)
    assert result["gradient"]["all_trainable"]["g_IB"]["norm"] == pytest.approx(
        float(torch.linalg.vector_norm(ib_flat)), rel=1e-6
    )
    assert result["gradient"]["all_trainable"]["g_C"]["norm"] == pytest.approx(
        float(torch.linalg.vector_norm(candidate_flat)), rel=1e-6
    )
    expected_cosine = float(torch.dot(ib_flat, candidate_flat) / (
        torch.linalg.vector_norm(ib_flat) * torch.linalg.vector_norm(candidate_flat)
    ))
    assert result["gradient"]["cosines"]["g_IB_vs_g_C"] == pytest.approx(expected_cosine, rel=1e-6)


def test_missing_intersection_and_zero_gradient_conflict_accounting():
    model = SparseGradientModel()
    row = compute_gradient_batch(model, _batch(), "cpu")
    all_gradients = row["gradient"]["all_trainable"]
    assert "unused" in all_gradients["g_IB"]["missing_grad_parameters"]
    assert "candidate_only" in all_gradients["g_IB"]["missing_grad_parameters"]
    assert all_gradients["g_A12"]["missing_grad_parameters"] == ["unused"]

    zero_row = compute_gradient_batch(model, _empty_negative_batch(), "cpu")
    assert zero_row["gradient"]["all_trainable"]["g_C"]["norm"] == 0.0
    assert zero_row["gradient"]["cosines"]["g_IB_vs_g_C"] is None


def test_state_guard_rejects_grad_and_rng_mutation_and_restores_state():
    model = TinyAlignmentModel()
    model.train()
    before_torch = torch.random.get_rng_state()
    with pytest.raises(RuntimeError, match="Parameter.grad"):
        with preserve_diagnostic_state(model):
            next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
    assert all(parameter.grad is None for parameter in model.parameters())
    assert model.training is True

    with pytest.raises(RuntimeError, match="RNG"):
        with preserve_diagnostic_state(model):
            torch.rand(1)
    assert torch.equal(torch.random.get_rng_state(), before_torch)


def test_nonfinite_forward_cannot_produce_complete_diagnostic():
    with pytest.raises(ValueError, match="Non-finite"):
        run_gradient_diagnostic(
            NonFiniteAlignmentModel(), [_batch()], device="cpu", protocol=_tiny_protocol()
        )


def test_raw_forward_observations_are_separate_from_json_summary(tmp_path):
    import diagnose_alignment_gradients as entry

    summary, observations = compute_gradient_batch(
        TinyAlignmentModel(), _batch(), "cpu", return_observations=True
    )
    assert summary["finite"] is True
    assert observations["in_batch_logits"].dtype == np.float32
    assert observations["positive_mask"].dtype == np.bool_
    assert observations["candidate_logits"].dtype == np.float32
    assert observations["candidate_ptr"].dtype == np.int64
    assert observations["in_batch_logits"].shape == observations["positive_mask"].shape == (4, 4)
    assert observations["candidate_ptr"].tolist() == [0, 3, 5, 8, 9]
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    prepared_path = raw_root / "prepared_batch.npz"
    np.savez(prepared_path, raw_query_indices=observations["raw_query_indices"])
    prepared_binding = {
        "path": str(prepared_path.resolve()),
        "bytes": prepared_path.stat().st_size,
        "sha256": hashlib.sha256(prepared_path.read_bytes()).hexdigest(),
    }
    manifest_binding = entry._write_raw_forward_observations(
        raw_root,
        [observations],
        bindings={"synthetic_input": {"sha256": "a" * 64}},
        prepared_manifest={
            "manifest": {"path": "/tmp/manifest.json", "sha256": "b" * 64},
            "query_order_artifact": {"path": "/tmp/query_order.npy", "sha256": "c" * 64},
            "artifacts": [prepared_binding],
        },
        model_state_sha256="d" * 64,
    )
    assert manifest_binding["sha256"]


def test_formal_protocol_rejects_changed_fixed_settings_and_cuda_without_index():
    with pytest.raises(ValueError, match="registered"):
        validate_formal_protocol(seed=41, epoch=22, batch_size=128, batch_starts=(0,), negative_count=16,
                                 graph_augmentation=False, spectrum_augmentation=False, eval_mode=True)
    with pytest.raises(ValueError, match="eval mode"):
        validate_formal_protocol(seed=42, epoch=22, batch_size=128,
                                 batch_starts=(0, 24576, 49152, 73728, 98304, 122880, 147456, 193920),
                                 negative_count=16, graph_augmentation=True, spectrum_augmentation=False, eval_mode=True)
    with pytest.raises(ValueError, match="cuda:N"):
        compute_gradient_batch(TinyAlignmentModel(), _batch(), "cuda")


def test_cli_protocol_reads_pinned_v15_fulltrain_schema():
    import diagnose_alignment_gradients as entry

    params, _ = entry._read_yaml(Path(__file__).resolve().parents[1] / "params.yaml")
    protocol = entry._protocol(params)
    assert protocol["expected_epoch_counts"] == {"train": 194119, "val": 19423}
    assert protocol["raw_expected_epoch_counts"] == {"train": 194119, "val": 19429, "test": 17556}
    assert protocol["tokenizer_config"] == {"max_len": 100, "show_progress_bar": True}


def test_selection_path_must_match_checkpoint_loader_receipt(tmp_path):
    import diagnose_alignment_gradients as entry

    checkpoint = tmp_path / "alignment42_topk256" / "best_model_stage2.pth"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"synthetic")
    wrong_selection = tmp_path / "selection-copy.json"
    wrong_selection.write_text("{}", encoding="utf-8")
    args = SimpleNamespace(
        selection=str(wrong_selection),
        checkpoint=str(checkpoint),
        checkpoint_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="receipt used by the checkpoint loader"):
        entry._selection_protocol_check(args, _tiny_protocol())


def test_train_only_loader_binds_sources_and_never_reads_heldout_files(monkeypatch, tmp_path):
    import SpecEmbedding.utils.training_candidates as training_candidates

    candidate_input, data_root, manifest_sha, fixture = _write_train_only_binding_fixture(tmp_path)
    (data_root / "val.pkl").write_bytes(b"must not be opened")
    (data_root / "test.pkl").write_bytes(b"must not be opened")

    class FakeIndex:
        def __init__(self, metadata, provenance, *, pool_cache_size):
            self.metadata = metadata
            self.provenance = {**provenance, "sampling_policy": training_candidates.SAMPLING_POLICY}
            self.pool_cache_size = pool_cache_size

        def __len__(self):
            return len(self.metadata["raw_query_indices"])

    monkeypatch.setattr(training_candidates, "TrainingCandidateIndex", FakeIndex)
    monkeypatch.setattr(
        training_candidates,
        "validate_training_candidate_metadata",
        lambda metadata, raw, candidates, rejections, expected: fixture["observed"],
    )
    original_open = Path.open

    def reject_heldout_open(path, *args, **kwargs):
        if path.name in {"val.pkl", "test.pkl"}:
            raise AssertionError("train-only loader accessed a held-out split")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_heldout_open)
    index, receipt, auxiliary = load_train_only_candidate_input(
        candidate_input,
        data_root,
        settings=fixture["settings"],
        expected_train_queries=1,
        expected_dataset_manifest_sha256=manifest_sha,
        pool_cache_size=128,
    )
    assert len(index) == 1
    assert receipt["settings"] == fixture["settings"]
    assert auxiliary["observed"] == fixture["observed"]

    train_path = data_root / "train.pkl"
    train_path.write_bytes(b"changed-train")
    with pytest.raises(ValueError, match="manifest"):
        load_train_only_candidate_input(
            candidate_input,
            data_root,
            settings=fixture["settings"],
            expected_train_queries=1,
            expected_dataset_manifest_sha256=manifest_sha,
            pool_cache_size=128,
        )

    candidate_input_2, data_root_2, manifest_sha_2, fixture_2 = _write_train_only_binding_fixture(tmp_path / "candidate")
    (data_root_2 / "candidates_mass.pkl").write_bytes(b"changed-candidates")
    with pytest.raises(ValueError, match="manifest"):
        load_train_only_candidate_input(
            candidate_input_2,
            data_root_2,
            settings=fixture_2["settings"],
            expected_train_queries=1,
            expected_dataset_manifest_sha256=manifest_sha_2,
            pool_cache_size=128,
        )


def test_preparation_persists_only_explicit_train_batches_and_rejects_reuse(tmp_path):
    metadata = {
        "query_target_rows": np.arange(8, dtype=np.int32),
        "target_smiles": [f"C{i}" for i in range(8)],
        "target_identity_2d": [f"I{i:013d}" for i in range(8)],
        "mol_smiles": [f"C{i}" for i in range(8)] + [f"N{i}" for i in range(8)],
        "mol_identity_2d": [f"I{i:013d}" for i in range(8)] + [f"J{i:013d}" for i in range(8)],
        "candidate_indices": np.asarray([[i, 8 + i] for i in range(8)], dtype=np.int32),
        "source_positions": np.asarray([[0, 1] for _ in range(8)], dtype=np.int16),
        "positive_mask": np.asarray([[True, False] for _ in range(8)], dtype=np.bool_),
        "raw_query_indices": np.arange(8, dtype=np.int32),
    }
    index = TrainingCandidateIndex(metadata, {"sha256": "a" * 64}, pool_cache_size=1)
    protocol = _tiny_protocol()
    order = np.arange(8, dtype=np.int32)

    def loader(raw):
        return {
            "mz": np.ones((len(raw), 2), dtype=np.float32),
            "intensity": np.ones((len(raw), 2), dtype=np.float32),
            "mask": np.zeros((len(raw), 2), dtype=np.bool_),
            "labels": np.asarray([f"I{i:013d}" for i in raw], dtype=str),
            "positive_identity_2d": tuple(f"I{i:013d}" for i in raw),
            "target_smiles": tuple(f"C{i}" for i in raw),
            "positive_molecule_indices": np.asarray(raw, dtype=np.int32),
        }

    destination = tmp_path / "prepared"
    result = prepare_fixed_batches(destination, candidate_index=index, query_order=order, batch_loader=loader,
                                   bindings={"synthetic": {"sha256": "b" * 64}}, protocol=protocol,
                                   expected_query_count=8)
    assert result["state"] == "complete_fixed_train_batches"
    assert (destination / "manifest.json").is_file()
    manifest, loaded = load_prepared_batches(destination)
    assert manifest["manifest"] == file_binding(destination / "manifest.json")
    assert manifest["_loaded_query_order"].tolist() == order.tolist()
    assert manifest["query_order_artifact"]["sha256"]
    assert loaded[0]["target_smiles"].tolist() == ["C0", "C1", "C2", "C3"]
    loaded_item = loaded[0]
    loaded_batch_size = loaded_item["mz"].shape[0]
    loaded_batch = GradientBatch(
        spec_mz=torch.from_numpy(loaded_item["mz"]),
        spec_intensity=torch.from_numpy(loaded_item["intensity"]),
        spec_mask=torch.from_numpy(loaded_item["mask"]),
        molecules=torch.randn(loaded_batch_size, 2),
        negative_graphs=torch.randn(len(loaded_item["candidate_indices"]), 2),
        labels=tuple(loaded_item["labels"].tolist()),
        negative_ptr=torch.from_numpy(loaded_item["negative_ptr"]),
        raw_query_indices=loaded_item["raw_query_indices"],
        candidate_indices=loaded_item["candidate_indices"],
        source_positions=loaded_item["source_positions"],
        negative_identity_2d=tuple(loaded_item["negative_identity_2d"].tolist()),
        positive_identity_2d=tuple(loaded_item["positive_identity_2d"].tolist()),
    )
    run_result = run_gradient_diagnostic(
        model=TinyAlignmentModel(), batches=[loaded_batch], device="cpu", protocol=protocol
    )
    assert run_result["state"] == "complete_h2_gradient_diagnostic"
    with pytest.raises(FileExistsError):
        prepare_fixed_batches(destination, candidate_index=index, query_order=order, batch_loader=loader,
                               bindings={}, protocol=protocol, expected_query_count=8)


def test_cpu_rng_snapshot_does_not_query_uninitialized_cuda(monkeypatch):
    from SpecEmbedding.utils import alignment_gradient_diagnostic as diagnostic

    called = False

    def forbidden():
        nonlocal called
        called = True
        raise AssertionError("CUDA RNG must not be initialized for CPU diagnostics")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", forbidden)
    with diagnostic.preserve_diagnostic_state(TinyAlignmentModel()):
        pass
    assert called is False


def test_cli_run_rejects_existing_output_without_writing_failure(tmp_path):
    import diagnose_alignment_gradients as entry

    destination = tmp_path / "claimed"
    destination.mkdir()
    marker = destination / "owner.marker"
    marker.write_text("other-owner", encoding="utf-8")
    argv = [
        "--run", "--output-dir", str(destination), "--prepared-dir", str(tmp_path / "prepared"),
        "--checkpoint", str(tmp_path / "checkpoint"), "--selection", str(tmp_path / "selection"),
        "--candidate-input", str(tmp_path / "candidate"), "--graph-cache", str(tmp_path / "graph"),
        "--data-path", str(tmp_path / "data"), "--query-order", str(tmp_path / "order.npy"),
        "--params", str(tmp_path / "params.yaml"), "--source-root", str(tmp_path / "source"),
        "--source-commit", "a" * 40, "--checkpoint-sha256", "b" * 64,
        "--selection-sha256", "c" * 64, "--candidate-input-sha256", "d" * 64,
        "--graph-cache-manifest-sha256", "e" * 64, "--graph-cache-audit-sha256", "f" * 64,
        "--dataset-manifest-sha256", "0" * 64, "--query-order-sha256", "1" * 64,
        "--manifest-sha256", "2" * 64, "--device", "cuda:0",
    ]
    assert entry.main(argv) == 1
    assert marker.read_text(encoding="utf-8") == "other-owner"
    assert not (destination / "failure.json").exists()


def test_preparation_failure_keeps_owned_partial_receipt(tmp_path):
    metadata = {
        "query_target_rows": np.arange(8, dtype=np.int32),
        "raw_query_indices": np.arange(8, dtype=np.int32),
        "target_smiles": [f"C{i}" for i in range(8)],
        "target_identity_2d": [f"I{i:013d}" for i in range(8)],
        "mol_smiles": [f"C{i}" for i in range(8)] + [f"N{i}" for i in range(8)],
        "mol_identity_2d": [f"I{i:013d}" for i in range(8)] + [f"J{i:013d}" for i in range(8)],
        "candidate_indices": np.asarray([[i, 8 + i] for i in range(8)], dtype=np.int32),
        "source_positions": np.asarray([[0, 1] for _ in range(8)], dtype=np.int16),
        "positive_mask": np.asarray([[True, False] for _ in range(8)], dtype=np.bool_),
    }
    index = TrainingCandidateIndex(metadata, {"sha256": "a" * 64}, pool_cache_size=1)
    protocol = {**_tiny_protocol(), "batch_starts": [0, 4]}

    def failing_loader(raw):
        if int(raw[0]) == 4:
            raise RuntimeError("synthetic second batch failure")
        return {
            "mz": np.ones((len(raw), 2), dtype=np.float32),
            "intensity": np.ones((len(raw), 2), dtype=np.float32),
            "mask": np.zeros((len(raw), 2), dtype=np.bool_),
            "labels": np.asarray([f"I{i:013d}" for i in raw], dtype=str),
            "positive_identity_2d": tuple(f"I{i:013d}" for i in raw),
            "target_smiles": tuple(f"C{i}" for i in raw),
            "positive_molecule_indices": np.asarray(raw, dtype=np.int32),
        }

    destination = tmp_path / "failed-prepared"
    with pytest.raises(RuntimeError, match="synthetic second"):
        prepare_fixed_batches(destination, candidate_index=index, query_order=np.arange(8, dtype=np.int32),
                              batch_loader=failing_loader, bindings={}, protocol=protocol,
                              expected_query_count=8)
    failure = np.asarray((destination / "failure.json").read_text())
    assert "failed_fixed_train_preparation" in str(failure)
    assert "batch_00.npz" in {path.name for path in destination.iterdir()}
