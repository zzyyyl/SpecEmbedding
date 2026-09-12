"""Synthetic CPU checks for A22 refresh boundaries and state restoration."""

from __future__ import annotations

import hashlib
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from SpecEmbedding.data.datasets_align import align_collate_fn
from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
from SpecEmbedding.trainer.trainer_score_pool import (
    ScorePoolCandidateTrainerAlign,
    model_state_sha256,
    preserve_training_state,
)
from SpecEmbedding.utils.model_score_sampling import build_model_score_pool
from SpecEmbedding.utils.score_pool_training import (
    ScorePoolRefreshResult,
    ScorePoolTrainingIndex,
    write_score_pool,
)
from tests.test_candidate_alignment import candidate_dataset, small_model


def _pool_for(index, *, checkpoint_sha256, metadata_sha256, score_scale=5.0,
              source_epoch=5, start=6, end=10):
    ids = np.asarray(index.metadata["candidate_indices"])
    scores = np.full((len(index), ids.shape[1]), np.nan, dtype=np.float32)
    valid = ids >= 0
    for query in range(len(index)):
        row = int(index.metadata["query_target_rows"][query])
        scores[query, valid[row]] = np.linspace(0.1, 1.0, int(valid[row].sum()), dtype=np.float32)
        scores[query, valid[row]] += np.float32(query * 0.01)
    mask = valid[np.asarray(index.metadata["query_target_rows"], dtype=np.int64)].copy()
    return build_model_score_pool(
        index,
        scores,
        mask,
        np.asarray(index.metadata["raw_query_indices"], dtype=np.int32),
        np.asarray(index.metadata["query_target_rows"], dtype=np.int32),
        score_scale=score_scale,
        source_epoch=source_epoch,
        applicable_epoch_start=start,
        applicable_epoch_end=end,
        checkpoint_sha256=checkpoint_sha256,
        metadata_sha256=metadata_sha256,
        negative_count=16,
        top_pool_size=32,
        hard_count=8,
    )


def _trainer(monkeypatch, tmp_path, refresher, *, require_forward_receipt=False, pools=()):
    dataset = candidate_dataset(monkeypatch)
    source_index = dataset.candidates
    source_index.provenance["sha256"] = "d" * 64
    adapter = ScorePoolTrainingIndex(source_index, warmup_end=5, refresh_period=5, negative_count=16, pools=pools)
    dataset.candidates = adapter
    train_loader = DataLoader(dataset, batch_size=3, collate_fn=candidate_align_collate_fn)
    val_loader = DataLoader(dataset.base, batch_size=3, collate_fn=align_collate_fn)
    model = small_model()
    trainer = ScorePoolCandidateTrainerAlign(
        model,
        train_loader,
        val_loader,
        torch.device("cpu"),
        save_dir=str(tmp_path / "trainer"),
        candidate_loss_weight=0.5,
        score_pool_refresher=refresher,
        score_pool_refresh_root=tmp_path / "refresh",
        require_forward_receipt=require_forward_receipt,
    )
    return trainer, model, adapter


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strict_refresh_factory(root, damage=None):
    source = root / "source.py"
    source.write_text("source\n", encoding="utf-8")
    input_file = root / "input.bin"
    input_file.write_bytes(b"input")
    config_file = root / "params.yaml"
    config_file.write_text("synthetic: true\n", encoding="utf-8")

    def refresh(**kwargs):
        pool = _pool_for(
            refresh.index,
            checkpoint_sha256=kwargs["model_state_tensor_sha256"],
            metadata_sha256=kwargs["metadata_sha256"],
            score_scale=kwargs["score_scale"],
            source_epoch=kwargs["source_epoch"],
            start=kwargs["applicable_epoch_start"],
            end=kwargs["applicable_epoch_end"],
        )
        if damage == "missing_prediction":
            predicted = np.asarray(pool.predicted_counts).copy()
            predicted[0] -= 1
            pool = replace(pool, predicted_counts=predicted)
        pool_file = write_score_pool(pool, Path(kwargs["output_dir"]) / "score_pool.pkl")
        receipt = {
            "schema_version": 1,
            "state": "complete",
            "artifact_kind": "full_train_model_score_pool_refresh",
            "binding_kind": "canonical_model_state_tensor_sha256",
            "source_epoch": kwargs["source_epoch"],
            "applicable_epoch_start": kwargs["applicable_epoch_start"],
            "applicable_epoch_end": kwargs["applicable_epoch_end"],
            "model_state_tensor_sha256": kwargs["model_state_tensor_sha256"],
            "metadata_sha256": kwargs["metadata_sha256"],
            "pool_version": pool.pool_version,
            "score_scale": kwargs["score_scale"] if damage != "scale" else kwargs["score_scale"] + 1,
            "negative_count": pool.negative_count,
            "top_pool_size": pool.top_pool_size,
            "hard_count": pool.hard_count if damage != "hard" else pool.hard_count - 1,
            "device": "cpu",
            "source_files_sha256": {str(source): _sha(source)},
            "input_files_sha256": {str(input_file): _sha(input_file)},
            "config_path": str(config_file),
            "config_sha256": _sha(config_file),
            "pool_file": pool_file,
            "timing": {"total_seconds": 1.0},
            "peak_memory": {"max_reserved_bytes": 0},
        }
        if damage == "source":
            source.write_text("changed\n", encoding="utf-8")
        return ScorePoolRefreshResult(pool, receipt)

    refresh.index = None
    return refresh


def test_preloaded_pool_is_not_treated_as_this_trainer_refresh(monkeypatch, tmp_path):
    dataset = candidate_dataset(monkeypatch)
    source_index = dataset.candidates
    source_index.provenance["sha256"] = "d" * 64
    preloaded = _pool_for(source_index, checkpoint_sha256="c" * 64, metadata_sha256="d" * 64)
    called = []

    def refresh(**kwargs):
        called.append(kwargs)
        raise AssertionError("preloaded pool must not invoke the callback")

    trainer, _, adapter = _trainer(monkeypatch, tmp_path, refresh, pools=[preloaded])
    with pytest.raises(RuntimeError, match="preloaded"):
        trainer._refresh_before_epoch(6, "synthetic")
    assert called == []
    assert adapter.pool_for_epoch(6) is preloaded


def test_cpu_state_guard_does_not_initialize_uninitialized_cuda(monkeypatch):
    model = small_model()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all",
                        lambda: (_ for _ in ()).throw(AssertionError("CUDA RNG must not be initialized")))
    with preserve_training_state(model):
        assert model.training


def test_formal_receipt_binds_pool_file_sources_and_duplicate_boundary(monkeypatch, tmp_path):
    root = tmp_path / "formal"
    root.mkdir()
    callback = _strict_refresh_factory(root)
    trainer, _, adapter = _trainer(monkeypatch, root, callback, require_forward_receipt=True)
    callback.index = trainer.score_pool_index
    trainer._refresh_before_epoch(6, "synthetic")
    trainer._refresh_before_epoch(6, "synthetic")
    assert len(trainer.score_pool_refreshes) == 1
    assert adapter.pool_for_epoch(6) is not None


@pytest.mark.parametrize("damage", ["scale", "hard", "missing_prediction", "source"])
def test_formal_receipt_tampering_is_rejected(monkeypatch, tmp_path, damage):
    root = tmp_path / damage
    root.mkdir()
    callback = _strict_refresh_factory(root, damage=damage)
    trainer, _, adapter = _trainer(monkeypatch, root, callback, require_forward_receipt=True)
    callback.index = trainer.score_pool_index
    with pytest.raises((RuntimeError, ValueError), match="scale|hard|predicted|source changed|source SHA"):
        trainer._refresh_before_epoch(6, "synthetic")
    with pytest.raises(RuntimeError, match="No complete score pool"):
        adapter.pool_for_epoch(6)


def test_refresh_restores_rng_flags_and_training_uses_gradients(monkeypatch, tmp_path):
    observed = {}

    def refresh(**kwargs):
        model = kwargs["model"]
        observed["grad_enabled"] = torch.is_grad_enabled()
        observed["model_training_inside"] = model.training
        # Exercise every state that the refresh wrapper promises to restore.
        model.eval()
        random.random()
        np.random.random()
        torch.rand(1)
        return _pool_for(
            trainer.score_pool_index,
            checkpoint_sha256=kwargs["model_state_tensor_sha256"],
            metadata_sha256=kwargs["metadata_sha256"],
            score_scale=kwargs["score_scale"],
            source_epoch=kwargs["source_epoch"],
            start=kwargs["applicable_epoch_start"],
            end=kwargs["applicable_epoch_end"],
        )

    trainer, model, adapter = _trainer(monkeypatch, tmp_path, refresh)
    # Make the pre-refresh flags deliberately non-uniform; direct assignment
    # restoration must preserve the child exception after model.eval().
    model.train()
    model.spec_encoder.eval()
    model.mol_proj.train()
    flags_before = {id(module): module.training for module in model.modules()}
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state()

    trainer._refresh_before_epoch(6, "synthetic")
    assert observed == {"grad_enabled": False, "model_training_inside": False}
    assert {id(module): module.training for module in model.modules()} == flags_before
    assert random.getstate() == python_before
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy_before[0] and np.array_equal(after_numpy[1], numpy_before[1])
    assert after_numpy[2:] == numpy_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)
    assert adapter.pool_for_epoch(6) is not None

    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    trainer.train_epoch(torch.optim.AdamW(model.parameters(), lr=0.001), 6, "synthetic")
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_failed_refresh_restores_state_and_keeps_pool_uninstalled(monkeypatch, tmp_path):
    observed = {}

    def refresh(**kwargs):
        observed["inside"] = (kwargs["model"].training, torch.is_grad_enabled())
        kwargs["model"].eval()
        random.random()
        np.random.random()
        torch.rand(1)
        raise RuntimeError("synthetic scorer failure")

    trainer, model, adapter = _trainer(monkeypatch, tmp_path, refresh)
    model.train()
    model.spec_proj.eval()
    flags_before = {id(module): module.training for module in model.modules()}
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state()
    with pytest.raises(RuntimeError, match="synthetic scorer failure"):
        trainer._refresh_before_epoch(6, "synthetic")
    assert observed["inside"] == (False, False)
    assert {id(module): module.training for module in model.modules()} == flags_before
    assert random.getstate() == python_before
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy_before[0] and np.array_equal(after_numpy[1], numpy_before[1])
    assert after_numpy[2:] == numpy_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)
    with pytest.raises(RuntimeError, match="No complete score pool"):
        adapter.pool_for_epoch(6)
    failure = tmp_path / "refresh" / "source_epoch005_epochs006-010" / "refresh_failure.json"
    assert failure.is_file()
    assert trainer.score_pool_refresh_attempts[-1]["state"] == "failed"


def test_wrong_current_model_source_is_rejected_without_installing_pool(monkeypatch, tmp_path):
    def refresh(**kwargs):
        return _pool_for(
            trainer.score_pool_index,
            checkpoint_sha256="a" * 64,
            metadata_sha256=kwargs["metadata_sha256"],
            score_scale=kwargs["score_scale"],
            source_epoch=kwargs["source_epoch"],
            start=kwargs["applicable_epoch_start"],
            end=kwargs["applicable_epoch_end"],
        )

    trainer, model, adapter = _trainer(monkeypatch, tmp_path, refresh)
    before_sha = model_state_sha256(model)
    with pytest.raises(ValueError, match="checkpoint/state SHA"):
        trainer._refresh_before_epoch(6, "synthetic")
    with pytest.raises(RuntimeError, match="No complete score pool"):
        adapter.pool_for_epoch(6)
    assert before_sha == model_state_sha256(model)


def test_formal_refresh_requires_source_input_config_and_cost_receipt(monkeypatch, tmp_path):
    def refresh(**kwargs):
        pool = _pool_for(
            trainer.score_pool_index,
            checkpoint_sha256=kwargs["model_state_tensor_sha256"],
            metadata_sha256=kwargs["metadata_sha256"],
            score_scale=kwargs["score_scale"],
            source_epoch=kwargs["source_epoch"],
            start=kwargs["applicable_epoch_start"],
            end=kwargs["applicable_epoch_end"],
        )
        return pool

    trainer, _, adapter = _trainer(monkeypatch, tmp_path, refresh, require_forward_receipt=True)
    with pytest.raises(ValueError, match="required fields"):
        trainer._refresh_before_epoch(6, "synthetic")
    with pytest.raises(RuntimeError, match="No complete score pool"):
        adapter.pool_for_epoch(6)


def test_refresh_callback_cannot_be_used_as_a_cached_gradient_path(monkeypatch, tmp_path):
    calls = []

    def refresh(**kwargs):
        calls.append((kwargs["source_epoch"], kwargs["applicable_epoch_start"]))
        return _pool_for(
            trainer.score_pool_index,
            checkpoint_sha256=kwargs["model_state_tensor_sha256"],
            metadata_sha256=kwargs["metadata_sha256"],
            score_scale=kwargs["score_scale"],
            source_epoch=kwargs["source_epoch"],
            start=kwargs["applicable_epoch_start"],
            end=kwargs["applicable_epoch_end"],
        )

    trainer, model, adapter = _trainer(monkeypatch, tmp_path, refresh)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    trainer.train_epoch(optimizer, 1, "synthetic")
    assert calls == []
    with pytest.raises(RuntimeError, match="No complete score pool"):
        adapter.pool_for_epoch(6)
    # Refreshing is only a source-binding phase. Once a real pool is installed,
    # the normal CandidateTrainerAlign loss still performs the gradient update.
    trainer._refresh_before_epoch(6, "synthetic")
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    trainer.train_epoch(optimizer, 6, "synthetic")
    assert calls == [(5, 6)]
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
