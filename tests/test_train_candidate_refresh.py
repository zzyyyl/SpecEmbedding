"""Synthetic tests for the D33 train-only engineering measurement core."""

import json

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from SpecEmbedding.utils.train_candidate_refresh import (
    MeasurementFailure,
    PreparedTrainInputs,
    _claim_output,
    _load_params,
    _run_owned,
    _write_failure,
    run_measurement_core,
    run_train_candidate_refresh,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def synthetic_index():
    candidate_indices = np.asarray(
        [[0, 1, -1, -1], [1, 2, 3, -1], [0, 2, 3, -1]], dtype=np.int64
    )
    source_positions = np.asarray(
        [[0, 1, -1, -1], [0, 1, 2, -1], [0, 1, 2, -1]], dtype=np.int16
    )
    positive_mask = np.asarray(
        [[True, False, False, False], [True, False, False, False], [False, True, False, False]],
        dtype=np.bool_,
    )
    metadata = {
        "split": "train",
        "candidate_type": "mass",
        "forcing": False,
        "mol_smiles": ["C", "CC", "CCC", "CCCC"],
        "mol_identity_2d": ["A" * 14, "B" * 14, "C" * 14, "D" * 14],
        "target_smiles": ["C", "CC", "CCC"],
        "target_identity_2d": ["A" * 14, "B" * 14, "C" * 14],
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "raw_query_indices": np.arange(4, dtype=np.int64),
        "query_target_rows": np.asarray([2, 0, 1, 2], dtype=np.int64),
    }
    provenance = {"observed": {"queries": 4, "candidate_strings": 4, "candidate_entries": 8}}
    return TrainingCandidateIndex(metadata, provenance, pool_cache_size=1)


def synthetic_sequences():
    smiles = ["CCC", "C", "CC", "CCC"]
    return [
        {"mz": np.asarray([100.0 + 10.0 * index, 0.0], dtype=np.float32),
         "intensity": np.asarray([1.0, 0.0], dtype=np.float32),
         "mask": np.asarray([False, True]), "smiles": value,
         "raw_query_index": index, "query_target_row": [2, 0, 1, 2][index]}
        for index, value in enumerate(smiles)
    ]


class SyntheticMolecules(Dataset):
    def __init__(self, order=None):
        self.order = list(range(4)) if order is None else order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        graph = Data(
            x=torch.full((1, 6), self.order[index] + 1, dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long),
            edge_attr=torch.empty((0, 3), dtype=torch.long),
            graph_size_features=torch.tensor([0.69, 0.0], dtype=torch.float32),
        )
        return {"graph": graph, "original_idx": self.order[index]}


class SyntheticModel:
    def __init__(self, *, fail_on_spec_call=None):
        self.fail_on_spec_call = fail_on_spec_call
        self.spec_calls = 0

    def eval(self):
        return self

    def encode_mol(self, graph, normalize=True):
        values = graph.x[:, 0].float()
        return torch.stack((values, values * 2.0), dim=1)

    def encode_spec(self, mz, intensity, mask, normalize=True):
        self.spec_calls += 1
        if self.fail_on_spec_call == self.spec_calls:
            raise RuntimeError("synthetic spectrum forward failure")
        values = mz[:, 0] / 100.0
        return torch.stack((values, torch.ones_like(values)), dim=1)


def core_settings():
    return {"mol_batch_size": 2, "spec_batch_size": 2, "num_workers": 0, "final_dim": 2, "candidate_width": 4}


def test_cpu_synthetic_complete_preserves_query_mapping_and_padding(tmp_path):
    result = run_measurement_core(
        model=SyntheticModel(), device="cpu", index=synthetic_index(), sequences=synthetic_sequences(),
        molecules=SyntheticMolecules(), settings=core_settings(), output=tmp_path / "complete", strict_cuda=False,
    )
    assert result["progress"] == {
        "molecules_seen": 4, "molecule_batches": 2, "queries_seen": 4, "spectrum_batches": 2,
        "target_pool_entries": 8, "expanded_candidate_entries": 11, "finite_score_entries": 11,
        "forward_started": True,
    }
    scores = np.memmap(tmp_path / "complete" / "candidate_scores.float32.bin", dtype="<f4", mode="r", shape=(4, 4))
    assert np.isfinite(scores[:, :]).sum() == 11
    assert np.isnan(scores[0, 3]) and np.isnan(scores[1, 2:]).all()
    assert np.isnan(scores[2, 3]) and np.isnan(scores[3, 3])
    np.testing.assert_allclose(scores[0, :3], [3.0, 9.0, 12.0])
    np.testing.assert_allclose(scores[3, :3], [3.3, 9.9, 13.2])
    assert np.array_equal(np.fromfile(tmp_path / "complete" / "query_binding.raw_query_target_row.int64.bin", dtype="<i8").reshape(4, 2),
                          np.asarray([[0, 2], [1, 0], [2, 1], [3, 2]], dtype="<i8"))
    assert "core_total_wall_seconds" in result["timing"]
    assert "spectrum_output_flush" in result["timing"]
    assert not (tmp_path / "complete" / "failure.json").exists()


def test_production_core_rejects_cpu_before_claim(tmp_path):
    with pytest.raises(RuntimeError, match="explicit cuda:N"):
        run_measurement_core(
            model=SyntheticModel(), device="cpu", index=synthetic_index(), sequences=synthetic_sequences(),
            molecules=SyntheticMolecules(), settings=core_settings(), output=tmp_path / "reject", strict_cuda=True,
        )
    assert not (tmp_path / "reject").exists()


def test_existing_output_is_refused_without_touching_partial_artifacts(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "sentinel.bin"
    sentinel.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="existing or partial output"):
        run_measurement_core(
            model=SyntheticModel(), device="cpu", index=synthetic_index(), sequences=synthetic_sequences(),
            molecules=SyntheticMolecules(), settings=core_settings(), output=output, strict_cuda=False,
        )
    assert sentinel.read_bytes() == b"keep"
    assert not (output / "failure.json").exists()


def test_duplicate_molecule_loader_keeps_failure_and_does_not_mark_success(tmp_path):
    output = tmp_path / "duplicate"
    with pytest.raises(MeasurementFailure, match="unique complete source order"):
        run_measurement_core(
            model=SyntheticModel(), device="cpu", index=synthetic_index(), sequences=synthetic_sequences(),
            molecules=SyntheticMolecules([0, 0, 2, 3]), settings=core_settings(), output=output, strict_cuda=False,
        )
    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["state"] == "failed_before_model_forward"
    assert failure["measurement_complete"] is False
    assert not (output / "measurement.json").exists()


def test_spectrum_loader_rejects_same_smiles_measurement_reorder(tmp_path):
    sequences = synthetic_sequences()
    sequences[0], sequences[3] = sequences[3], sequences[0]
    output = tmp_path / "reordered_same_smiles"
    with pytest.raises(ValueError, match="sequence/query binding"):
        run_measurement_core(
            model=SyntheticModel(), device="cpu", index=synthetic_index(), sequences=sequences,
            molecules=SyntheticMolecules(), settings=core_settings(), output=output, strict_cuda=False,
        )
    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["state"] == "failed_before_model_forward"
    assert failure["progress"]["forward_started"] is False


def test_missing_query_is_retained_as_failure_before_forward(tmp_path):
    output = tmp_path / "missing_query"
    with pytest.raises(ValueError, match="sequence/query count mismatch"):
        run_measurement_core(
            model=SyntheticModel(), device="cpu", index=synthetic_index(),
            sequences=synthetic_sequences()[:-1], molecules=SyntheticMolecules(), settings=core_settings(),
            output=output, strict_cuda=False,
        )
    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["state"] == "failed_before_model_forward"
    assert failure["measurement_complete"] is False
    assert not (output / "measurement.json").exists()


def test_spectrum_failure_stops_later_batches_and_retains_partial_scores(tmp_path):
    output = tmp_path / "spectrum_failure"
    with pytest.raises(MeasurementFailure, match="synthetic spectrum forward failure"):
        run_measurement_core(
            model=SyntheticModel(fail_on_spec_call=2), device="cpu", index=synthetic_index(),
            sequences=synthetic_sequences(), molecules=SyntheticMolecules(), settings=core_settings(),
            output=output, strict_cuda=False,
        )
    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["state"] == "failed_after_model_forward"
    assert failure["progress"]["queries_seen"] == 2
    scores = np.memmap(output / "candidate_scores.float32.bin", dtype="<f4", mode="r", shape=(4, 4))
    assert np.isfinite(scores[0, :2]).all() and np.isnan(scores[2:]).all()
    assert not (output / "measurement.json").exists()


def test_source_change_quarantines_partial_measurement(tmp_path, monkeypatch):
    bound = tmp_path / "bound-input.bin"
    bound.write_bytes(b"fixed")
    prepared = PreparedTrainInputs(
        index=synthetic_index(), metadata=synthetic_index().metadata, sequences=synthetic_sequences(),
        molecules=SyntheticMolecules(), graph_receipt={}, graph_root=tmp_path, model_protocol={}, selection={},
        decision={}, input_paths={"bound": bound}, dependency_paths={"bound": bound},
        input_before={"bound": "a" * 64}, dependency_before={"bound": "a" * 64},
        dependency_versions_before={"python": "synthetic"},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh._hash_paths", lambda paths: {"bound": "b" * 64}
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh._dependency_versions", lambda: {"python": "synthetic"}
    )
    output = tmp_path / "source_changed"
    claim = _claim_output(output)
    output.mkdir()
    with pytest.raises(MeasurementFailure, match="changed during measurement") as caught:
        _run_owned(
            model=SyntheticModel(), model_receipt={"model_config": {"align": {"final_dim": 2}}},
            device=torch.device("cpu"), prepared=prepared, settings=core_settings(), output=output,
            claim=claim, strict_cuda=False,
        )
    error = caught.value
    _write_failure(
        output, claim, error, stage=error.stage, forward_started=error.forward_started,
        progress=error.progress, timing=error.timing, context={"artifacts": error.artifacts},
    )
    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["state"] == "failed_after_model_forward"
    assert "partial_files" in failure["artifacts"]
    assert not (output / "measurement.json").exists()


def test_finalize_failure_after_forward_keeps_forward_state(tmp_path, monkeypatch):
    bound = tmp_path / "bound-input.bin"
    bound.write_bytes(b"fixed")
    prepared = PreparedTrainInputs(
        index=synthetic_index(), metadata=synthetic_index().metadata, sequences=synthetic_sequences(),
        molecules=SyntheticMolecules(), graph_receipt={}, graph_root=tmp_path, model_protocol={}, selection={},
        decision={}, input_paths={"bound": bound}, dependency_paths={"bound": bound},
        input_before={"bound": "a" * 64}, dependency_before={"bound": "a" * 64},
        dependency_versions_before={"python": "synthetic"},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh._hash_paths", lambda paths: {"bound": "a" * 64}
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh._dependency_versions", lambda: {"python": "synthetic"}
    )
    original_write = __import__("SpecEmbedding.utils.train_candidate_refresh", fromlist=["_write_json_exclusive"])
    original_write = original_write._write_json_exclusive

    def fail_measurement(path, payload):
        if path.name == "measurement.json":
            raise OSError("synthetic final measurement write failure")
        return original_write(path, payload)

    monkeypatch.setattr("SpecEmbedding.utils.train_candidate_refresh._write_json_exclusive", fail_measurement)
    output = tmp_path / "finalize_failure"
    claim = _claim_output(output)
    output.mkdir()
    with pytest.raises(MeasurementFailure, match="final measurement write failure") as caught:
        _run_owned(
            model=SyntheticModel(), model_receipt={"model_config": {"align": {"final_dim": 2}}},
            device=torch.device("cpu"), prepared=prepared, settings=core_settings(), output=output,
            claim=claim, strict_cuda=False,
        )
    error = caught.value
    assert error.stage == "post_measurement_finalize"
    assert error.forward_started is True
    _write_failure(
        output, claim, error, stage=error.stage, forward_started=error.forward_started,
        progress=error.progress, timing=error.timing, context={"artifacts": error.artifacts},
    )
    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["state"] == "failed_after_model_forward"
    assert failure["model_forward_started"] is True
    assert failure["progress"]["queries_seen"] == 4


def test_params_require_fixed_d33_batching(tmp_path):
    params = tmp_path / "params.yaml"
    params.write_text(
        "retrieval_validation:\n"
        "  mol_batch_size: 1024\n"
        "  spec_batch_size: 128\n"
        "  num_workers: 4\n"
        "  top_k: [1, 5, 10, 20]\n",
        encoding="utf-8",
    )
    settings, receipt = _load_params(params)
    assert settings["mol_batch_size"] == 1024 and settings["spec_batch_size"] == 128
    assert receipt["path"] == str(params.resolve())


def test_production_wrapper_requires_cuda_before_real_input_access(tmp_path):
    with pytest.raises(RuntimeError, match="explicit cuda:N"):
        run_train_candidate_refresh(
            checkpoint=tmp_path / "checkpoint.pth", metadata_path=tmp_path / "metadata.pkl",
            data_path=tmp_path / "data", graph_cache=tmp_path / "graph-cache",
            decision_path=tmp_path / "decision.json", params_path=tmp_path / "params.yaml",
            device="cpu", output=tmp_path / "wrapper_reject",
        )
    assert not (tmp_path / "wrapper_reject").exists()
