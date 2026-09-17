"""Synthetic CPU checks for the A33 Graphormer resource probe.

These tests exercise input binding and report accounting only.  They do not
load MassSpecGym, run a model forward pass, or initialize CUDA.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

import SpecEmbedding.utils.graphormer_probe as probe_module
from probe_graphormer_resources import (
    _validate_formal_a12_candidate_settings,
    _validate_formal_a12_context,
)
from SpecEmbedding.data.datasets_candidates import CandidateAlignmentBatch
from SpecEmbedding.utils.graphormer_execution import GraphormerExecutionSettings
from SpecEmbedding.utils.graphormer_probe import (
    _aggregate_steps,
    _audit_model_parameters_finite,
    _move_candidate_batch,
    fixed_mass_sampler_first_batch,
    prepare_fixed_candidate_batch_with_replay,
    prepare_validation_molecule_batches_with_replay,
    require_external_runtime_root,
    require_strict_cuda,
    run_cuda_measurement,
    source_bindings,
    summarize_candidate_batch,
    validate_complete_candidate_index,
    verify_source_bindings,
    write_json_new,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def _candidate_index(query_count: int = 2) -> TrainingCandidateIndex:
    metadata = {
        "raw_query_indices": np.arange(query_count, dtype=np.int64),
        "query_target_rows": np.zeros(query_count, dtype=np.int64),
        "candidate_indices": np.asarray([[0, 1]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1]], dtype=np.int16),
        "positive_mask": np.asarray([[True, False]], dtype=np.bool_),
        "mol_smiles": ["C", "CC"],
    }
    return TrainingCandidateIndex(metadata, {}, pool_cache_size=1)


def _a12_candidate_settings() -> dict:
    return {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10_000,
    }


def _a12_parent_and_augmentation() -> tuple[dict, dict]:
    return (
        {"spec_encoder": {
            "embedding_dim": 512,
            "n_head": 16,
            "n_layer": 4,
            "dim_feedward": 512,
            "dim_target": 512,
            "feedward_activation": "selu",
        }},
        {
            "prob": 0.5,
            "removal_max": 0.2,
            "removal_intensity": 0.3,
            "rate_intensity": 0.15,
            "node_drop_rate": 0.1,
            "edge_mask_rate": 0.1,
            "edge_mask_mode": "independent_rows",
        },
    )


def _candidate_batch() -> CandidateAlignmentBatch:
    molecules = Batch.from_data_list([
        Data(x=torch.ones((2, 1)), gr_distance=torch.tensor([0], dtype=torch.long)),
        Data(x=torch.ones((1, 1)), gr_distance=torch.tensor([0], dtype=torch.long)),
        Data(x=torch.ones((3, 1)), gr_distance=torch.tensor([0], dtype=torch.long)),
    ])
    negatives = Batch.from_data_list([
        Data(x=torch.ones((1, 1)), gr_distance=torch.tensor([0], dtype=torch.long)) for _ in range(3)
    ])
    return CandidateAlignmentBatch(
        anchor=(
            torch.zeros((3, 2, 1)),
            torch.zeros((3, 2)),
            torch.ones((3, 2), dtype=torch.bool),
            molecules,
            torch.zeros(3, dtype=torch.long),
        ),
        negative_graphs=negatives,
        negative_ptr=torch.tensor([0, 2, 3, 3], dtype=torch.long),
        raw_query_indices=torch.arange(3, dtype=torch.long),
        candidate_indices=torch.tensor([4, 5, 6], dtype=torch.long),
        source_positions=torch.tensor([0, 1, 0], dtype=torch.long),
    )


def test_runtime_root_is_external_and_absolute(tmp_path: Path) -> None:
    root = require_external_runtime_root(tmp_path / "probe")
    assert root.is_absolute()
    with pytest.raises(ValueError, match="external"):
        require_external_runtime_root("/home/zyl/probe")
    with pytest.raises(ValueError, match="does not exist"):
        require_external_runtime_root(tmp_path / "missing", must_exist=True)


def test_strict_cuda_rejects_cpu_without_initializing_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPECEMBEDDING_REQUIRE_CUDA", raising=False)
    with pytest.raises(ValueError, match="explicit cuda:N"):
        require_strict_cuda("cpu")
    with pytest.raises(ValueError, match="explicit cuda:N"):
        require_strict_cuda("cuda")


def test_candidate_index_requires_complete_raw_order() -> None:
    report = validate_complete_candidate_index(_candidate_index(), expected_queries=2)
    assert report["queries"] == 2
    assert report["candidate_width"] == 2
    assert report["candidate_entries"] == 2
    assert report["positive_queries"] == 2
    with pytest.raises(ValueError, match="must contain 3 queries"):
        validate_complete_candidate_index(_candidate_index(), expected_queries=3)


def test_probe_requires_exact_a12_candidate_budget_and_weight() -> None:
    valid = _a12_candidate_settings()
    _validate_formal_a12_candidate_settings(valid)
    for key, value in (("negative_count", 15), ("negative_count", 17), ("loss_weight", 1.0)):
        invalid = valid.copy()
        invalid[key] = value
        with pytest.raises(ValueError, match="requires"):
            _validate_formal_a12_candidate_settings(invalid)


def test_probe_binds_original_a12_spectrum_and_effective_augmentation() -> None:
    parent, augmentation = _a12_parent_and_augmentation()
    _validate_formal_a12_context(parent, augmentation)
    # A12's historical snapshot omitted the newly explicit mode; the validated
    # dataset default is independent_rows and must remain accepted.
    legacy_augmentation = augmentation.copy()
    legacy_augmentation.pop("edge_mask_mode")
    _validate_formal_a12_context(parent, legacy_augmentation)
    bad_parent = {"spec_encoder": {**parent["spec_encoder"], "n_head": 8}}
    with pytest.raises(ValueError, match="spectrum"):
        _validate_formal_a12_context(bad_parent, augmentation)
    bad_augmentation = {**augmentation, "edge_mask_mode": "bond_pairs"}
    with pytest.raises(ValueError, match="augmentation"):
        _validate_formal_a12_context(parent, bad_augmentation)


def test_source_binding_rejects_module_drift() -> None:
    expected = source_bindings()
    assert verify_source_bindings(expected) == expected
    drifted = {
        **expected,
        "files": {
            **expected["files"],
            "graphormer_model": {
                **expected["files"]["graphormer_model"],
                "sha256": "0" * 64,
            },
        },
    }
    with pytest.raises(ValueError, match="source or params binding"):
        verify_source_bindings(drifted)


def test_fixed_mass_sampler_preserves_full_synthetic_batch() -> None:
    masses = np.linspace(100.0, 107.0, 8)
    first = fixed_mass_sampler_first_batch(
        masses, batch_size=4, block_size=2, seed=42, expected_queries=8,
    )
    assert len(first) == 4
    assert len(set(first)) == 4
    assert all(0 <= index < 8 for index in first)
    with pytest.raises(ValueError, match="all 8 training masses"):
        fixed_mass_sampler_first_batch(masses[:4], expected_queries=8)


def test_candidate_batch_summary_keeps_logical_queries_and_counts_negatives() -> None:
    summary = summarize_candidate_batch(_candidate_batch(), expected_queries=3, max_negatives=2)
    assert summary.as_dict() == {
        "logical_queries": 3,
        "positive_graphs": 3,
        "negative_graphs": 3,
        "total_molecule_graphs": 6,
        "negative_min": 0,
        "negative_max": 2,
        "negative_mean": 1.0,
    }


def test_candidate_batch_summary_rejects_budget_overflow() -> None:
    batch = _candidate_batch()
    batch.negative_ptr = torch.tensor([0, 3, 3, 3], dtype=torch.long)
    with pytest.raises(ValueError, match="more than 2 negatives"):
        summarize_candidate_batch(batch, expected_queries=3, max_negatives=2)


def test_gine_control_drops_graphormer_only_relation_payload() -> None:
    batch = _candidate_batch()
    kept = _move_candidate_batch(batch, torch.device("cpu"), keep_graphormer_relations=True)
    stripped = _move_candidate_batch(batch, torch.device("cpu"), keep_graphormer_relations=False)
    assert hasattr(kept.anchor[3], "gr_distance")
    assert hasattr(kept.negative_graphs, "gr_distance")
    assert not hasattr(stripped.anchor[3], "gr_distance")
    assert not hasattr(stripped.negative_graphs, "gr_distance")


def test_parameter_finite_audit_is_fail_closed() -> None:
    model = torch.nn.Linear(2, 1)
    _audit_model_parameters_finite(model)
    with torch.no_grad():
        model.bias.fill_(float("inf"))
    with pytest.raises(RuntimeError, match="non-finite model parameter"):
        _audit_model_parameters_finite(model)


def test_measurement_stops_at_first_failure_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    class Summary:
        @staticmethod
        def as_dict() -> dict:
            return {"logical_queries": 128}

    calls: list[str] = []

    def fail_once(model, trainer, batch, initial_state, **kwargs):
        calls.append("a12" if model is a12 else "a33")
        return {
            "state": "oom",
            "failure": "synthetic first failure",
            "negative_policy": "unchanged; no retry or batch reduction",
        }

    a12 = torch.nn.Linear(1, 1)
    a33 = torch.nn.Linear(1, 1)
    monkeypatch.setattr(probe_module, "require_strict_cuda", lambda device: torch.device("cpu"))
    monkeypatch.setattr(probe_module, "summarize_candidate_batch", lambda batch: Summary())
    monkeypatch.setattr(probe_module, "_run_cuda_train_step", fail_once)
    result = run_cuda_measurement(
        a12=a12,
        a33=a33,
        trainer_a12=object(),
        trainer_a33=object(),
        candidate_batch=object(),
        eval_batch=None,
        tail_batch=None,
        device="cuda:0",
        warmup_steps=2,
        measure_steps=2,
    )
    assert result["state"] == "failed"
    assert calls == ["a12"]
    assert result["failure"]["step"]["negative_policy"] == "unchanged; no retry or batch reduction"


def test_measurement_stops_molecule_validation_at_first_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class Summary:
        @staticmethod
        def as_dict() -> dict:
            return {"logical_queries": 128}

    train_calls: list[str] = []
    molecule_calls: list[str] = []

    def complete_step(model, trainer, batch, initial_state, **kwargs):
        train_calls.append("a12" if model is a12 else "a33")
        return {"state": "complete"}

    def fail_molecule(model, batch, tail, initial_state, **kwargs):
        molecule_calls.append("a12" if model is a12 else "a33")
        return {
            "state": "failed",
            "failure": "synthetic validation failure",
            "failed_input": "eval_batch",
        }

    a12 = torch.nn.Linear(1, 1)
    a33 = torch.nn.Linear(1, 1)
    monkeypatch.setattr(probe_module, "require_strict_cuda", lambda device: torch.device("cpu"))
    monkeypatch.setattr(probe_module, "summarize_candidate_batch", lambda batch: Summary())
    monkeypatch.setattr(probe_module, "_run_cuda_train_step", complete_step)
    monkeypatch.setattr(probe_module, "_run_cuda_molecule_encoding", fail_molecule)
    result = run_cuda_measurement(
        a12=a12,
        a33=a33,
        trainer_a12=object(),
        trainer_a33=object(),
        candidate_batch=object(),
        eval_batch=object(),
        tail_batch=object(),
        device="cuda:0",
        warmup_steps=0,
        measure_steps=1,
    )
    assert result["state"] == "partial_failure"
    assert train_calls == ["a12", "a33", "a12", "a33"]
    assert molecule_calls == ["a12"]
    assert result["independent_molecule_encoding"]["a33"]["state"] == "not_run"
    assert result["failure"]["variant"] == "a12"


def test_measurement_opt_in_reports_chunk_execution_and_candidate_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeGraphormer(torch.nn.Linear):
        def __init__(self):
            super().__init__(1, 1)
            self.graphormer_execution = GraphormerExecutionSettings.from_dict({
                "schema_version": "graphormer-execution-v1",
                "enabled": True,
                "chunking": "greedy_contiguous",
                "max_graphs": 2,
                "max_padded_pairs": 64,
                "activation_checkpoint": True,
                "use_reentrant": False,
                "preserve_rng_state": True,
                "device_anchor": "chunk_x",
                "graph_order": "input",
                "relation_slice": "packed_contiguous_v1",
                "over_budget": "fail",
            })

    execution = FakeGraphormer().graphormer_execution.as_dict()
    a12 = torch.nn.Linear(1, 1)
    a33 = FakeGraphormer()
    calls: list[tuple[str, int]] = []

    class Summary:
        @staticmethod
        def as_dict() -> dict:
            return {"logical_queries": 128}

    def complete_step(model, trainer, batch, initial_state, **kwargs):
        calls.append(("a33" if model is a33 else "a12", kwargs["candidate_epoch"]))
        return {"state": "complete"}

    def complete_molecule(model, batch, tail, initial_state, **kwargs):
        return {"state": "complete", "execution": kwargs.get("execution")}

    monkeypatch.setattr(probe_module, "GraphormerAlignmentModel", FakeGraphormer)
    monkeypatch.setattr(probe_module, "require_strict_cuda", lambda device: torch.device("cpu"))
    monkeypatch.setattr(probe_module, "summarize_candidate_batch", lambda batch: Summary())
    monkeypatch.setattr(probe_module, "_run_cuda_train_step", complete_step)
    monkeypatch.setattr(probe_module, "_run_cuda_molecule_encoding", complete_molecule)
    result = run_cuda_measurement(
        a12=a12,
        a33=a33,
        trainer_a12=object(),
        trainer_a33=object(),
        candidate_batch=object(),
        eval_batch=object(),
        tail_batch=object(),
        device="cuda:0",
        warmup_steps=0,
        measure_steps=1,
        candidate_epoch=9,
        execution=execution,
    )
    assert result["state"] == "complete"
    assert result["candidate_epoch"] == 9
    assert result["execution"]["a12"] == {"mode": "dense_reference", "settings": None}
    assert result["execution"]["a33"]["settings"] == execution
    assert result["execution"]["same_candidate_batch"] is True
    assert calls == [("a12", 9), ("a33", 9), ("a12", 9), ("a33", 9)]
    assert result["independent_molecule_encoding"]["a12"].get("execution") is None
    assert result["independent_molecule_encoding"]["a33"]["execution"] == execution
    with pytest.raises(ValueError, match="pass the bound execution settings"):
        run_cuda_measurement(
            a12=a12,
            a33=a33,
            trainer_a12=object(),
            trainer_a33=object(),
            candidate_batch=object(),
            eval_batch=object(),
            tail_batch=object(),
            device="cuda:0",
            warmup_steps=0,
            measure_steps=1,
        )


def test_measurement_legacy_result_omits_opt_in_execution_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class Summary:
        @staticmethod
        def as_dict() -> dict:
            return {"logical_queries": 128}

    def complete_step(*args, **kwargs):
        return {"state": "complete"}

    def complete_molecule(*args, **kwargs):
        return {"state": "complete"}

    a12 = torch.nn.Linear(1, 1)
    a33 = torch.nn.Linear(1, 1)
    monkeypatch.setattr(probe_module, "require_strict_cuda", lambda device: torch.device("cpu"))
    monkeypatch.setattr(probe_module, "summarize_candidate_batch", lambda batch: Summary())
    monkeypatch.setattr(probe_module, "_run_cuda_train_step", complete_step)
    monkeypatch.setattr(probe_module, "_run_cuda_molecule_encoding", complete_molecule)
    result = run_cuda_measurement(
        a12=a12,
        a33=a33,
        trainer_a12=object(),
        trainer_a33=object(),
        candidate_batch=object(),
        eval_batch=object(),
        tail_batch=object(),
        device="cuda:0",
        warmup_steps=0,
        measure_steps=1,
    )
    assert "execution" not in result
    assert "candidate_epoch" not in result


def test_measurement_can_skip_validation_with_explicit_report(monkeypatch: pytest.MonkeyPatch) -> None:
    class Summary:
        @staticmethod
        def as_dict() -> dict:
            return {"logical_queries": 128}

    train_calls: list[str] = []

    def complete_step(model, trainer, batch, initial_state, **kwargs):
        train_calls.append("a12" if model is a12 else "a33")
        return {"state": "complete"}

    def forbidden_molecule(*args, **kwargs):
        raise AssertionError("validation encoding must be skipped")

    a12 = torch.nn.Linear(1, 1)
    a33 = torch.nn.Linear(1, 1)
    monkeypatch.setattr(probe_module, "require_strict_cuda", lambda device: torch.device("cpu"))
    monkeypatch.setattr(probe_module, "summarize_candidate_batch", lambda batch: Summary())
    monkeypatch.setattr(probe_module, "_run_cuda_train_step", complete_step)
    monkeypatch.setattr(probe_module, "_run_cuda_molecule_encoding", forbidden_molecule)
    result = run_cuda_measurement(
        a12=a12,
        a33=a33,
        trainer_a12=object(),
        trainer_a33=object(),
        candidate_batch=object(),
        eval_batch=None,
        tail_batch=None,
        device="cuda:0",
        warmup_steps=0,
        measure_steps=1,
        include_validation=False,
    )
    assert result["state"] == "complete"
    assert len(train_calls) == 4
    assert result["validation_measurement"] == {
        "state": "skipped",
        "reason": "include_validation=False; validation batches were not encoded",
    }
    assert all(row["state"] == "skipped" for row in result["independent_molecule_encoding"].values())


def test_execution_metadata_does_not_claim_skipped_validation_was_measured() -> None:
    metadata = probe_module._execution_measurement_metadata(
        {"schema_version": "graphormer-execution-v1"}, include_validation=False
    )
    assert "same_validation_batches" not in metadata
    assert metadata["validation_measurement"]["state"] == "skipped"


def _consume_probe_rng() -> None:
    torch.rand(1)
    np.random.random()
    random.random()


def _rng_probe_next_values() -> tuple[torch.Tensor, float, float]:
    return torch.rand(3), float(np.random.random()), float(random.random())


def test_candidate_cpu_replay_is_same_view_and_restores_cold_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_prepare(*args, **kwargs):
        calls.append(1)
        _consume_probe_rng()
        return _candidate_batch(), {
            "cpu_prepare_seconds": 0.01 * len(calls),
            "relation_cache": {"hits": 1 if len(calls) == 2 else 0, "misses": 0},
            "candidate_graph_cache_entries": len(calls),
            "base_graph_cache_entries": len(calls),
        }

    monkeypatch.setattr(probe_module, "prepare_fixed_candidate_batch", fake_prepare)
    torch.manual_seed(901)
    np.random.seed(901)
    random.seed(901)
    _consume_probe_rng()
    expected = _rng_probe_next_values()
    torch.manual_seed(901)
    np.random.seed(901)
    random.seed(901)
    batch, report = prepare_fixed_candidate_batch_with_replay(object(), list(range(128)))
    actual = _rng_probe_next_values()
    assert calls == [1, 1]
    assert report["batch_sha256"] == report["warm_replay"]["cold_batch_sha256"]
    assert report["warm_replay"]["same_batch_data_and_sampling"] is True
    assert report["warm_replay"]["rng_before_equal"] is True
    assert report["warm_replay"]["rng_after_cold_equal"] is True
    assert report["warm_replay"]["rng_restored_after_warm"] is True
    assert torch.equal(batch.anchor[0], _candidate_batch().anchor[0])
    assert torch.equal(expected[0], actual[0])
    assert expected[1:] == actual[1:]
    assert len(probe_module.prepared_batch_sha256(torch.tensor(7))) == 64


def test_validation_cpu_replay_checks_all_batch_fields_and_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    eval_batch = _candidate_batch().anchor[3]
    tail_batch = _candidate_batch().negative_graphs

    def fake_prepare(*args, **kwargs):
        calls.append(1)
        _consume_probe_rng()
        return eval_batch, tail_batch, {
            "cpu_prepare_seconds": 0.02 * len(calls),
            "relation_cache": {"hits": 1 if len(calls) == 2 else 0, "misses": 0},
        }

    monkeypatch.setattr(probe_module, "prepare_validation_molecule_batches", fake_prepare)
    torch.manual_seed(902)
    np.random.seed(902)
    random.seed(902)
    _consume_probe_rng()
    expected = _rng_probe_next_values()
    torch.manual_seed(902)
    np.random.seed(902)
    random.seed(902)
    _, _, report = prepare_validation_molecule_batches_with_replay(
        "index", "graph-cache", "data", expected_counts={}, exclusions=[], tokenizer_config={},
        relation_settings=object(), relation_cache=object(),
    )
    actual = _rng_probe_next_values()
    assert calls == [1, 1]
    assert report["warm_replay"]["same_batch_data_and_sampling"] is True
    assert report["warm_replay"]["rng_before_equal"] is True
    assert report["warm_replay"]["rng_after_cold_equal"] is True
    assert report["warm_replay"]["rng_restored_after_warm"] is True
    assert expected[0].equal(actual[0])
    assert expected[1:] == actual[1:]


def test_aggregate_steps_preserves_oom_failure_without_retry() -> None:
    complete = {
        "state": "complete",
        "compute_seconds": 2.0,
        "audit_seconds": 0.25,
        "transfer_seconds": 0.5,
        "cuda_peak_allocated_bytes": 10.0,
        "cuda_peak_reserved_bytes": 20.0,
    }
    failure = {
        "state": "oom",
        "failure": "synthetic",
        "negative_policy": "unchanged; no retry or batch reduction",
    }
    report = _aggregate_steps([complete, failure])
    assert report["state"] == "partial_failure"
    assert report["complete_steps"] == 1
    assert report["failures"] == [failure]
    assert report["summary"]["compute_seconds"]["mean"] == 2.0
    assert report["summary"]["audit_seconds"]["mean"] == 0.25


def test_write_json_new_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "probe.json"
    write_json_new(output, {"state": "prepared"})
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        write_json_new(output, {"state": "changed"})
