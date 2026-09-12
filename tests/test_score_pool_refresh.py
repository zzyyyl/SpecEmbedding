"""CPU synthetic checks for the explicit full-train score refresh callback."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch
from torch import nn

from SpecEmbedding.utils.score_pool_refresh import (
    FullTrainScorePoolRefresher,
    _check_device,
    _timed_call,
    model_state_tensor_sha256,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

META_SHA = "a" * 64
IDENTITIES = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"]


def _index() -> TrainingCandidateIndex:
    metadata = {
        "candidate_indices": np.asarray([[0, 1, 2, -1], [1, 2, 3, -1]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1, 2, -1], [0, 1, 2, -1]], dtype=np.int16),
        "positive_mask": np.asarray([[True, False, False, False], [True, False, False, False]], dtype=np.bool_),
        "query_target_rows": np.asarray([0, 1, 0], dtype=np.int32),
        "raw_query_indices": np.arange(3, dtype=np.int32),
        "target_identity_2d": [IDENTITIES[0], IDENTITIES[1]],
        "mol_identity_2d": IDENTITIES,
        "mol_smiles": ["M0", "M1", "M2", "M3"],
    }
    return TrainingCandidateIndex(metadata, {"sha256": META_SHA}, pool_cache_size=2)


class _Molecules:
    def __len__(self):
        return 4

    def __getitem__(self, index):
        return {"indices": index, "mol_graph": torch.tensor(index, dtype=torch.float32)}


class _Spectra:
    def __init__(self, *, reorder=False, mutate=None):
        self.reorder = reorder
        self.mutate = mutate

    def __len__(self):
        return 3

    def __getitem__(self, index):
        if self.reorder:
            index = [1, 0, 2][index]
        return {
            "raw_query_index": index,
            "query_target_row": [0, 1, 0][index],
            "spec_mz": torch.tensor([float(index + 1), 0.0]),
            "spec_intensity": torch.tensor([1.0, 0.0]),
            "spec_mask": torch.tensor([True, False]),
        }


def _mol_collate(batch):
    return {
        "indices": torch.tensor([item["indices"] for item in batch], dtype=torch.int64),
        "mol_graph": torch.stack([item["mol_graph"] for item in batch]),
    }


def _spec_collate(batch):
    return {
        "raw_query_index": torch.tensor([item["raw_query_index"] for item in batch], dtype=torch.int64),
        "query_target_row": torch.tensor([item["query_target_row"] for item in batch], dtype=torch.int64),
        "spec_mz": torch.stack([item["spec_mz"] for item in batch]),
        "spec_intensity": torch.stack([item["spec_intensity"] for item in batch]),
        "spec_mask": torch.stack([item["spec_mask"] for item in batch]),
    }


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(2.0)))
        self.mutate_path = None
        self.spec_calls = 0

    def get_logit_scale(self):
        return self.logit_scale.exp().clamp(max=100)

    def encode_mol(self, graph, normalize=False):
        index = graph[:, 0] if graph.ndim == 2 else graph
        result = torch.stack((index + 1.0, 4.0 - index), dim=1)
        if self.mutate_path is not None:
            self.mutate_path.write_bytes(b"changed during forward")
            self.mutate_path = None
        return torch.nn.functional.normalize(result, dim=-1) if normalize else result

    def encode_spec(self, mz, intensity, mask, normalize=False, *, adduct_ids=None):
        del intensity, mask, adduct_ids
        self.spec_calls += 1
        value = mz[:, 0]
        result = torch.stack((value, 4.0 - value), dim=1)
        return torch.nn.functional.normalize(result, dim=-1) if normalize else result


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refresh(tmp_path, *, spectra=None, model=None):
    source = tmp_path / "source.py"
    source.write_text("source\n", encoding="utf-8")
    data = tmp_path / "input.bin"
    data.write_bytes(b"input")
    config = tmp_path / "params.yaml"
    config.write_text("synthetic: true\n", encoding="utf-8")
    output = tmp_path / "refresh"
    output.mkdir()
    refresher = FullTrainScorePoolRefresher(
        _index(), _Molecules(), spectra or _Spectra(), _mol_collate, _spec_collate,
        metadata_sha256=META_SHA,
        source_files_sha256={str(source): _sha(source)},
        input_files_sha256={str(data): _sha(data)},
        config_path=config,
        config_sha256=_sha(config),
        mol_batch_size=2,
        spec_batch_size=2,
        num_workers=0,
        negative_count=2,
        top_pool_size=2,
        hard_count=1,
        strict_cuda=False,
    )
    current_model = model or _Model()
    result = refresher.refresh(
        model=current_model,
        device="cpu",
        output_dir=output,
        source_epoch=5,
        applicable_epoch_start=6,
        applicable_epoch_end=10,
        model_state_tensor_sha256=model_state_tensor_sha256(current_model),
        metadata_sha256=META_SHA,
        score_scale=2.0,
    )
    return result, output


def test_full_train_cpu_refresh_preserves_order_builds_nonconstant_scores_and_receipt(tmp_path):
    model = _Model()
    result, output = _refresh(tmp_path, model=model)
    assert result.receipt["state"] == "complete"
    assert result.receipt["counts"]["molecules"] == 4
    assert result.receipt["counts"]["queries"] == 3
    assert result.receipt["counts"]["predicted_entries"] == 9
    assert result.receipt["device"] == "cpu"
    assert result.pool.predicted_counts.tolist() == [3, 3, 3]
    assert np.unique(result.pool.query_aggregates).size > 1
    # Three queries at a spectrum batch size of two must execute in two
    # batched spectrum forwards, rather than one H2D/matmul per query.
    assert model.spec_calls == 2
    assert result.receipt["bank_file"]["shape"] == [4, 2]
    assert result.receipt["bank_file"]["dtype"] == "<f4"
    assert result.receipt["bank_file"]["order"] == "C"
    assert result.receipt["scores_file"]["shape"] == [3, 4]
    assert result.receipt["prediction_mask_file"]["dtype"] == "|b1"
    assert result.receipt["query_binding_file"]["shape"] == [3, 2]
    assert result.receipt["gpu_event_seconds"] == {}
    timing = result.receipt["timing"]
    assert timing["candidate_bank_gather_seconds"] >= 0
    for name in (
        "molecule_bank_sha256_seconds",
        "candidate_scores_sha256_seconds",
        "prediction_mask_sha256_seconds",
        "query_binding_sha256_seconds",
    ):
        assert timing[name] >= 0
    assert all(np.isfinite(value) and value >= 0 for value in timing.values())
    assert result.receipt["total_wall_scope"] == "refresh_entry_to_final_artifact_sha256"
    assert (output / "forward_receipt.json").is_file()


def test_strict_cuda_requires_an_explicit_device_index():
    with pytest.raises(RuntimeError, match="explicit cuda:N"):
        _check_device(torch.device("cuda"), strict_cuda=True)


def test_cuda_timing_uses_strict_event_stream_api(monkeypatch):
    stream = object()
    calls = []

    class StrictEvent:
        def __init__(self, *, enable_timing):
            assert enable_timing is True
            self.recorded = False

        def record(self, received_stream):
            assert received_stream is stream
            self.recorded = True
            calls.append("record")

        def elapsed_time(self, end_event):
            assert self.recorded is True
            assert end_event.recorded is True
            calls.append("elapsed_time")
            return 12.5

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("sync", str(device))))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Event", StrictEvent)
    value, wall, gpu_seconds = _timed_call(lambda: 7, torch.device("cuda:0"))

    assert value == 7
    assert wall >= 0
    assert gpu_seconds == pytest.approx(0.0125)
    assert calls.count("record") == 2
    assert calls.count("elapsed_time") == 1


def test_refresh_rejects_query_reorder_and_source_change_during_forward(tmp_path):
    (tmp_path / "reordered").mkdir()
    with pytest.raises(ValueError, match="query order"):
        _refresh(tmp_path / "reordered", spectra=_Spectra(reorder=True))

    root = tmp_path / "changed"
    root.mkdir()
    model = _Model()
    source = root / "source.py"
    source.write_text("source\n", encoding="utf-8")
    model.mutate_path = source
    with pytest.raises(RuntimeError, match="source changed"):
        _refresh(root, model=model)
