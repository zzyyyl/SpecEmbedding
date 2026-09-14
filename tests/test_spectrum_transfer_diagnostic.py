from __future__ import annotations

import hashlib
import json
import random
import types

import numpy as np
import pytest
import torch

from SpecEmbedding.models import SiameseModel
from SpecEmbedding.utils.spectrum_transfer_diagnostic import (
    EXPECTED_SPECTRUM_FIELDS,
    DiagnosticError,
    _extract_spectrum_state,
    _fixed_pairs,
    _initialize_encode_device,
    _load_audit_inventory,
    _margin_stats,
    _model_spec_config,
    _new_directory,
    _preserve_rng_state,
    _stage_timing,
    _validate_model_dataset_binding,
    _validate_runtime_contract,
    capture_spectrum_batch,
)


def _small_model() -> SiameseModel:
    return SiameseModel(
        embedding_dim=4,
        n_head=2,
        n_layer=1,
        dim_feedward=4,
        dim_target=4,
        feedward_activation="selu",
        dropout=0.0,
        dropout_last_layer=False,
        norm_first=True,
    )


def _small_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mz = torch.tensor([[100.0, 50.0, 25.0], [200.0, 75.0, 0.0]], dtype=torch.float32)
    intensity = torch.tensor([[2.0, 1.0, 0.5], [2.0, 0.5, 0.0]], dtype=torch.float32)
    mask = torch.tensor([[False, False, False], [False, False, True]], dtype=torch.bool)
    return mz, intensity, mask


def _row(index: int, raw_index: int, identity: str, adduct: str | None, precursor: float,
         *, ce_known: bool = True) -> dict[str, object]:
    return {
        "query_index": index,
        "raw_query_index": raw_index,
        "identifier": f"q{raw_index}",
        "identity_2d": identity,
        "smiles": "C",
        "adduct_raw": adduct,
        "collision_energy_raw": 30.0 if ce_known else None,
        "collision_energy_known": ce_known,
        "precursor_mz": precursor,
        "sequence_sha256": "0" * 64,
    }


def test_hook_matches_independent_mean_pool_and_preserves_model_state_and_rng():
    model = _small_model()
    model.train()
    mz, intensity, mask = _small_inputs()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    before_rng = torch.get_rng_state().clone()
    before_training = {id(module): module.training for module in model.modules()}

    h, z = capture_spectrum_batch(model, mz, intensity, mask, require_cuda=False)

    model.eval()
    with torch.inference_mode():
        encoded = model.embedding(mz, intensity)
        encoded = model._encoder(encoded, src_key_padding_mask=mask)
        reference_h = (encoded * (~mask.unsqueeze(-1))).sum(dim=1) / (~mask).sum(dim=1, keepdim=True)
        reference_z = model(mz, intensity, mask)
    model.train()
    assert torch.allclose(h, reference_h, atol=1e-6, rtol=1e-6)
    assert torch.allclose(z, reference_z, atol=1e-6, rtol=1e-6)
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert all(torch.equal(model.state_dict()[key], value) for key, value in before.items())
    assert {id(module): module.training for module in model.modules()} == before_training


def test_hook_is_removed_when_decoder_forward_raises():
    model = _small_model()
    mz, intensity, mask = _small_inputs()
    original_forward = model._decoder.forward

    def fail(_self, _value):
        raise RuntimeError("synthetic decoder failure")

    model._decoder.forward = types.MethodType(fail, model._decoder)
    try:
        with pytest.raises(RuntimeError, match="synthetic decoder failure"):
            capture_spectrum_batch(model, mz, intensity, mask, require_cuda=False)
    finally:
        model._decoder.forward = original_forward
    assert len(model._decoder._forward_pre_hooks) == 0


def test_cpu_rng_preservation_does_not_initialize_cuda(monkeypatch):
    """CPU loading/capture must not query CUDA RNG state just because CUDA exists."""
    cuda_rng_calls = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def fail_get_rng_state_all():
        cuda_rng_calls.append("get")
        raise AssertionError("CPU diagnostic initialized CUDA RNG state")

    def fail_set_rng_state_all(_states):
        cuda_rng_calls.append("set")
        raise AssertionError("CPU diagnostic restored CUDA RNG state")

    monkeypatch.setattr(torch.cuda, "get_rng_state_all", fail_get_rng_state_all)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", fail_set_rng_state_all)

    with _preserve_rng_state():
        pass
    model = _small_model()
    mz, intensity, mask = _small_inputs()
    capture_spectrum_batch(model, mz, intensity, mask, require_cuda=False)
    assert cuda_rng_calls == []


def test_gpu_timing_synchronizes_before_wall_clock(monkeypatch):
    events = []
    clock_values = iter((12.5,))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 11)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: 22)
    monkeypatch.setattr("SpecEmbedding.utils.spectrum_transfer_diagnostic.time.monotonic",
                        lambda: (events.append("clock") or next(clock_values)))
    monkeypatch.setattr("SpecEmbedding.utils.spectrum_transfer_diagnostic._cpu_max_rss_bytes",
                        lambda: (events.append("rss") or 33))

    timing = _stage_timing(10.0, device=types.SimpleNamespace(type="cuda"))
    assert events == ["sync", "clock", "rss"]
    assert timing["wall_seconds"] == 2.5
    assert timing["process_max_rss_bytes"] == 33
    assert timing["cuda_peak_allocated_bytes"] == 11
    assert timing["cuda_peak_reserved_bytes"] == 22


def test_encode_device_is_initialized_before_peak_memory_reset(monkeypatch):
    events = []

    class FakeModel:
        def to(self, device):
            events.append(("to", device))
            return self

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats",
                        lambda device: events.append(("reset", device)))
    device = torch.device("cuda:0")

    model = _initialize_encode_device(FakeModel(), device)

    assert events == [("to", device), ("reset", device)]
    assert isinstance(model, FakeModel)


def test_nonfinite_input_is_rejected_before_forward():
    model = _small_model()
    mz, intensity, mask = _small_inputs()
    mz[0, 0] = float("nan")
    with pytest.raises(DiagnosticError, match="non-finite"):
        capture_spectrum_batch(model, mz, intensity, mask, require_cuda=False)


def test_zero_norm_rows_are_not_normalized_into_successful_margins():
    array = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    pairs = {
        "positive": np.asarray([1, 2, 0], dtype=np.int64),
        "negative": np.asarray([2, 1, 0], dtype=np.int64),
    }
    stats = _margin_stats(array, pairs, np.arange(3, dtype=np.int64))
    assert stats["pairable_queries"] == 3
    assert stats["zero_norm_anchor"] == 1
    assert stats["finite_margin_queries"] == 1


def test_fixed_pairs_are_split_local_identity_safe_and_tie_deterministic():
    train = [
        _row(0, 0, "A", "[M+H]+", 100.0),
        _row(1, 1, "A", "[M+H]+", 110.0),
        _row(2, 2, "B", "[M+H]+", 105.0),
        _row(3, 3, "C", "[M+H]+", 95.0),
        _row(4, 4, "D", "[M+Na]+", 200.0, ce_known=False),
    ]
    pairs = _fixed_pairs(train)
    assert pairs["positive"].tolist() == [1, 0, -1, -1, -1]
    # B and C are equidistant from A[0]; raw query 2 wins the tie.
    assert int(pairs["negative"][0]) == 2
    assert pairs["same_split"] is True
    assert pairs["singleton_queries"] == 3
    assert pairs["queries_without_positive"] == 3
    assert pairs["queries_without_negative"] == 1

    val = [_row(0, 100, "A", "[M+H]+", 100.0), _row(1, 101, "B", "[M+H]+", 101.0)]
    val_pairs = _fixed_pairs(val)
    assert val_pairs["negative"].tolist() == [1, 0]
    assert int(val_pairs["negative"][0]) != int(pairs["negative"][0])


def test_fixed_pairs_matches_independent_quadratic_oracle_on_small_repeated_masses():
    rng = random.Random(2601)
    rows = []
    for index in range(80):
        rows.append(_row(index, 1000 + index, f"id{rng.randrange(9)}",
                         rng.choice(("[M+H]+", "[M+Na]+", None)),
                         rng.choice((100.0, 101.0, 102.0, 105.0, 110.0))))
    observed = _fixed_pairs(rows)["negative"].tolist()
    expected = []
    for index, row in enumerate(rows):
        candidates = [candidate for candidate, other in enumerate(rows)
                      if candidate != index and other["adduct_raw"] == row["adduct_raw"]
                      and other["identity_2d"] != row["identity_2d"]]
        expected.append(min(candidates, key=lambda candidate: (
            abs(float(rows[candidate]["precursor_mz"]) - float(row["precursor_mz"])),
            int(rows[candidate]["raw_query_index"]))) if candidates else -1)
    assert observed == expected


def test_missing_metadata_and_wrong_downstream_prefix_are_rejected():
    bad = _row(0, 0, "A", "[M+H]+", 100.0)
    del bad["precursor_mz"]
    with pytest.raises(DiagnosticError, match="missing required fields"):
        _fixed_pairs([bad])

    with pytest.raises(DiagnosticError, match="exactly 60"):
        _extract_spectrum_state({"not_spec_encoder.weight": torch.ones(1)})


def test_model_config_requires_bound_legacy_adapter_or_complete_fields():
    core = dict(EXPECTED_SPECTRUM_FIELDS)
    with pytest.raises(DiagnosticError, match="requires a bound config_snapshot"):
        _model_spec_config(core)
    resolved = _model_spec_config(core, legacy_snapshot=core)
    assert resolved["_legacy_adapter"]["name"] == "historical_selection_spec_encoder_v1"
    assert resolved["dropout"] == 0.1


def test_nonselected_checkpoint_requires_audited_artifact_inventory(tmp_path):
    run = tmp_path / "run"
    checkpoint = run / "alignment" / "candidate.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"candidate")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps({
            "state": "complete_validation_audit",
            "test_evaluated_by_this_audit": False,
            "run": str(run),
            "artifact_sha256": {str(checkpoint.resolve()): digest},
        }),
        encoding="utf-8",
    )
    _, binding = _load_audit_inventory(receipt, checkpoint)
    assert binding[str(checkpoint.resolve())] == digest
    checkpoint.write_bytes(b"changed")
    with pytest.raises(DiagnosticError, match="changed"):
        _load_audit_inventory(receipt, checkpoint)


def test_failed_audit_receipt_is_rejected(tmp_path):
    run = tmp_path / "run"
    checkpoint = run / "alignment" / "candidate.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"candidate")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    receipt = tmp_path / "failed_receipt.json"
    receipt.write_text(json.dumps({
        "state": "failed",
        "test_evaluated_by_this_audit": False,
        "run": str(run),
        "artifact_sha256": {str(checkpoint.resolve()): digest},
    }), encoding="utf-8")
    with pytest.raises(DiagnosticError, match="complete_validation_audit"):
        _load_audit_inventory(receipt, checkpoint)


def test_existing_output_directory_is_rejected(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(DiagnosticError, match="reuse existing"):
        _new_directory(output)


def test_runtime_contract_rejects_direct_invocation(monkeypatch, tmp_path):
    monkeypatch.delenv("SPECEMBEDDING_STORAGE_ROOT", raising=False)
    monkeypatch.delenv("SPECEMBEDDING_RUNTIME_ROOT", raising=False)
    with pytest.raises(DiagnosticError, match="run_with_storage"):
        _validate_runtime_contract(tmp_path / "runtime", tmp_path / "output")


def test_model_dataset_binding_rejects_manifest_mismatch():
    receipt = {
        "dataset_binding": {
            "dataset_manifest_sha256": "a",
            "tokenizer_config": {"max_len": 100, "show_progress_bar": True},
            "split_counts": {"train": 194119, "val": 19429},
            "exclude_val_query_indices": [1],
        }
    }
    manifest = {
        "dataset_manifest_sha256": "b",
        "tokenizer_config": {"max_len": 100, "show_progress_bar": True},
        "split_counts": {"train": 194119, "val": 19429},
        "exclude_val_query_indices": [1],
    }
    with pytest.raises(DiagnosticError, match="different dataset manifests"):
        _validate_model_dataset_binding(receipt, manifest)
