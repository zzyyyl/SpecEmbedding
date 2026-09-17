from __future__ import annotations

import json
import weakref
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data

import SpecEmbedding.utils.graphormer_chunk_measure as measure_module
from SpecEmbedding.data.datasets_candidates import CandidateAlignmentBatch
from SpecEmbedding.utils.graphormer_chunk_measure import (
    CASE_NAMES,
    CHUNK_MEASURE_SCHEMA_VERSION,
    ChunkMeasureError,
    _fulltrain_audit,
    _invoke_measurement,
    _jsonable,
    _measurement_cost,
    _run_replay,
    _summary_and_counts,
    write_json_new,
)


def _graph(nodes: int) -> Data:
    return Data(
        x=torch.arange(nodes * 2, dtype=torch.float32).reshape(nodes, 2),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_attr=torch.empty((0, 3), dtype=torch.long),
    )


def _candidate_batch(counts: list[int]) -> CandidateAlignmentBatch:
    positives = Batch.from_data_list([_graph(2) for _ in range(len(counts))])
    negatives = Batch.from_data_list([
        _graph(nodes) for count in counts for nodes in range(2, 2 + count)
    ])
    ptr = torch.tensor([0, *torch.cumsum(torch.tensor(counts), dim=0).tolist()], dtype=torch.long)
    return CandidateAlignmentBatch(
        anchor=(
            torch.zeros(len(counts), 1),
            torch.zeros(len(counts), 1),
            torch.ones(len(counts), 1, dtype=torch.bool),
            positives,
            torch.arange(len(counts)),
        ),
        negative_graphs=negatives,
        negative_ptr=ptr,
        raw_query_indices=torch.arange(len(counts), dtype=torch.long),
        candidate_indices=torch.arange(sum(counts), dtype=torch.long),
        source_positions=torch.zeros(sum(counts), dtype=torch.long),
    )


def _step(value: float, peak: int) -> dict[str, object]:
    return {
        "state": "complete",
        "compute_seconds": value,
        "transfer_seconds": value / 10,
        "audit_seconds": value / 100,
        "cuda_peak_allocated_bytes": peak,
        "cuda_peak_reserved_bytes": peak * 2,
    }


def _measurement(a12_time: float = 1.0, a33_time: float = 1.5) -> dict[str, object]:
    def variant(value: float, peak: int) -> dict[str, object]:
        return {
            "cold": {"state": "complete", "steps": [_step(value, peak)]},
            "warmup_reset": {"state": "complete", "steps": [_step(value, peak)]},
            "reset_step_steady": {"state": "complete", "steps": [_step(value, peak), _step(value, peak)]},
        }

    return {
        "state": "complete",
        "logical_batch": {"logical_queries": 128, "negative_graphs": 2048},
        "variants": {"a12": variant(a12_time, 100), "a33": variant(a33_time, 150)},
    }


def test_natural_negative_budget_is_preserved() -> None:
    summary, counts = _summary_and_counts(_candidate_batch([1, 3, 2, *([1] * 125)]))
    assert summary["logical_queries"] == 128
    assert counts[:3] == [1, 3, 2]


def test_natural_negative_budget_rejects_zero_and_overflow() -> None:
    with pytest.raises(ChunkMeasureError, match="natural negative count"):
        _summary_and_counts(_candidate_batch([0, 2, *([1] * 126)]))
    with pytest.raises(ChunkMeasureError, match="natural negative count"):
        _summary_and_counts(_candidate_batch([17, 2, *([1] * 126)]))


def test_measurement_cost_reports_time_memory_and_gate() -> None:
    cost = _measurement_cost(_measurement())
    assert cost["a12"]["steps"] == 4
    assert cost["a33"]["peak_allocated_bytes"] == 150
    assert cost["cost_ratio"]["mean_compute_seconds"] == pytest.approx(1.5)
    assert cost["cost_gate"]["passed"] is True

    expensive = _measurement(a33_time=2.1)
    assert _measurement_cost(expensive)["cost_gate"]["status"] == "review_required"


def test_measurement_hook_receives_epoch_execution_and_validation_flag() -> None:
    observed: dict[str, object] = {}

    def runner(*, a12, a33, trainer_a12, trainer_a33, candidate_batch, eval_batch, tail_batch,
               device, lr, weight_decay, warmup_steps, measure_steps, seed, candidate_epoch,
               execution, include_validation):
        observed.update({
            "candidate_epoch": candidate_epoch,
            "execution": execution,
            "include_validation": include_validation,
            "device": device,
            "candidate_batch": candidate_batch,
            "eval_batch": eval_batch,
            "tail_batch": tail_batch,
        })
        return _measurement()

    result = _invoke_measurement(
        runner,
        models=("a12", "a33"),
        trainers=("t12", "t33"),
        candidate_batch="candidate",
        eval_batch="eval",
        tail_batch="tail",
        device=torch.device("cuda:0"),
        execution={"enabled": True},
        candidate_epoch=9,
        seed=42,
        lr=1e-4,
        weight_decay=1e-4,
        warmup_steps=1,
        measure_steps=2,
        include_validation=False,
    )
    assert result["state"] == "complete"
    assert observed["candidate_epoch"] == 9
    assert observed["include_validation"] is False
    assert observed["execution"] == {"enabled": True}


def test_old_measurement_hook_cannot_silently_validate_tail_case() -> None:
    def old_runner(*, a12, a33, trainer_a12, trainer_a33, candidate_batch, eval_batch, tail_batch,
                   device, lr, weight_decay, warmup_steps, measure_steps, seed, candidate_epoch, execution):
        return _measurement()

    with pytest.raises(ChunkMeasureError, match="include_validation"):
        _invoke_measurement(
            old_runner,
            models=("a12", "a33"),
            trainers=("t12", "t33"),
            candidate_batch="candidate",
            eval_batch=None,
            tail_batch=None,
            device=torch.device("cuda:0"),
            execution={"enabled": True},
            candidate_epoch=1,
            seed=42,
            lr=1e-4,
            weight_decay=1e-4,
            warmup_steps=1,
            measure_steps=2,
            include_validation=False,
        )


def test_replay_validates_production_rng_schema() -> None:
    observed: dict[str, object] = {}

    def replay(*, device, seed):
        observed.update({"device": device, "seed": seed})
        return {
            "state": "complete",
            "checks": {
                "same_chunk_layout": True,
                "outputs": True,
                "loss": True,
                "gradients": True,
                "rng_before": True,
                "rng_after_forward": True,
                "rng_after_backward": True,
            },
            "rng": {"cuda_state_compared": True},
            "synthetic": {"target_device_rng_check": True},
        }

    result = _run_replay(replay, device=torch.device("cuda:0"))
    assert result["state"] == "complete"
    assert observed == {"device": torch.device("cuda:0"), "seed": 553}


def test_replay_failure_keeps_structured_error_report() -> None:
    class ReplayFailure(RuntimeError):
        report = {"state": "failed", "checks": {"outputs": False}}

    def replay(*, device, seed):
        raise ReplayFailure("checkpoint mismatch")

    with pytest.raises(ChunkMeasureError) as caught:
        _run_replay(replay, device=torch.device("cuda:0"))
    assert caught.value.report == {"state": "failed", "checks": {"outputs": False}}


def test_measurement_releases_previous_case_models_before_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_dir = tmp_path / "prepared"
    manifest_dir.mkdir()
    manifest_path = manifest_dir / "probe_manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    graph_config = tmp_path / "graphormer.json"
    graph_config.write_text("{}\n", encoding="utf-8")
    runtime_root = manifest_dir
    execution = type("Execution", (), {"as_dict": lambda self: {"enabled": True}})()
    manifest = {"inputs": {}, "fulltrain_audit": {}, "relation_binding": {}, "candidate_settings": {}}
    verified = {
        "runtime_root": runtime_root,
        "manifest": manifest,
        "manifest_receipt": {"sha256": "a" * 64},
        "legacy": {"parent_model_config": {}},
        "execution": execution,
        "paths": {"graphormer_config": graph_config},
        "inherited_payload": {"eval_batch": object(), "tail_batch": object()},
        "batches": {name: object() for name in CASE_NAMES},
        "case_meta": {"reports": {name: {} for name in CASE_NAMES}},
        "source_bindings": {},
    }
    monkeypatch.setattr(measure_module, "validate_prepared_manifest", lambda *args, **kwargs: verified)
    monkeypatch.setattr(measure_module, "_verify_sampler_context", lambda *args, **kwargs: None)
    monkeypatch.setattr(measure_module, "_measurement_source_receipts", lambda *args, **kwargs: {"source": True})
    monkeypatch.setattr(
        measure_module,
        "_memory",
        lambda device: {"free_bytes": 20_000 * 1024 * 1024, "total_bytes": 30_000 * 1024 * 1024,
                         "free_mib": 20_000.0, "total_mib": 30_000.0, "minimum_free_mib": 10_000,
                         "admission_passed": True},
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    import SpecEmbedding.utils.graphormer_probe as probe_module

    monkeypatch.setattr(probe_module, "require_strict_cuda", lambda device: torch.device("cuda:0"))
    weak_models: list[weakref.ReferenceType[object]] = []
    build_count = 0

    class Model:
        pass

    def model_builder(*args, **kwargs):
        nonlocal build_count
        if weak_models:
            assert all(reference() is None for reference in weak_models)
        left, right = Model(), Model()
        weak_models[:] = [weakref.ref(left), weakref.ref(right)]
        build_count += 1
        return left, right, {"shared_state_tensor_sha256": "same"}

    def replay(**kwargs):
        return {
            "state": "complete",
            "checks": {key: True for key in ("same_chunk_layout", "outputs", "loss", "gradients",
                                              "rng_before", "rng_after_forward", "rng_after_backward")},
            "rng": {"cuda_state_compared": True},
            "synthetic": {"target_device_rng_check": True},
        }

    def measurement(**kwargs):
        result = _measurement()
        result["independent_molecule_encoding"] = {
            "a12": {"state": "complete"}, "a33": {"state": "complete"},
        }
        return result

    report = measure_module.measure_chunk_probe(
        manifest_path=manifest_path, device="cuda:0", output_root=tmp_path / "measure",
        context_builder=lambda checked: manifest, trainer_builder=lambda **kwargs: (object(), object()),
        model_builder=model_builder, replay_runner=replay, measurement_runner=measurement,
    )
    assert report["state"] == "complete"
    assert build_count == 3


def test_report_writer_refuses_overwrite_and_emits_strict_json(tmp_path: Path) -> None:
    path = tmp_path / "resource_report.json"
    receipt = write_json_new(path, {"schema_version": CHUNK_MEASURE_SCHEMA_VERSION, "value": float("inf")})
    assert receipt["path"] == str(path.resolve())
    assert json.loads(path.read_text(encoding="utf-8"))["value"] is None
    with pytest.raises(ChunkMeasureError, match="overwrite"):
        write_json_new(path, {"state": "second"})


def test_jsonable_preserves_boolean_audit_flags() -> None:
    value = _jsonable({"formal_result": False, "gpu_used": True, "nested": [False, True]})
    assert value == {"formal_result": False, "gpu_used": True, "nested": [False, True]}


def test_all_boolean_audit_flags_round_trip_as_json_booleans(tmp_path: Path) -> None:
    flags = {
        "formal_result": False,
        "test_evaluated": False,
        "formal_checkpoint_reusable": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "synthetic_checks_passed": True,
        "cuda_state_compared": True,
    }
    path = tmp_path / "flags.json"
    write_json_new(path, flags)
    round_trip = json.loads(path.read_text(encoding="utf-8"))
    for key in ("formal_result", "test_evaluated", "formal_checkpoint_reusable",
                "model_forward_performed", "gpu_used"):
        assert round_trip[key] is False
    assert round_trip["synthetic_checks_passed"] is True
    assert round_trip["cuda_state_compared"] is True


def test_fulltrain_audit_accepts_production_shape() -> None:
    audit = _fulltrain_audit({
        "fulltrain_audit": {
            "dataset_manifest_sha256": "a" * 64,
            "formal_fulltrain": True,
            "expected_epoch_counts": {"train": 194119, "val": 19423},
        }
    })
    assert audit["formal_fulltrain"] is True


def test_case_names_are_fixed() -> None:
    assert CASE_NAMES == ("canonical", "tail391", "tail350")
