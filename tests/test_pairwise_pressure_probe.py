from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from SpecEmbedding.utils import pairwise_pressure_probe as pressure


def _write_source(root: Path, relative: str, value: bytes) -> dict:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return {"path": str(path.resolve()), "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def _int64_hash(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


def test_source_rebinding_requires_identical_relative_bytes_and_records_paths(tmp_path):
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    bindings = {"root": str(old_root), "files": {}}
    for relative, content in (
        ("SpecEmbedding/core.py", b"fixed-core"),
        ("params.yaml", b"frozen-params"),
    ):
        bindings["files"][relative] = _write_source(old_root, relative, content)
        _write_source(new_root, relative, content)
    params = bindings["files"].pop("params.yaml")
    bindings["params"] = params

    receipt = pressure.compare_bound_source_tree(bindings, new_root)

    assert receipt["all_relative_files_match"] is True
    assert receipt["file_count_including_params"] == 2
    paths = {item["relative_path"]: item for item in receipt["path_compatibility"]}
    assert paths["SpecEmbedding/core.py"]["path_changed"] is True
    assert paths["params.yaml"]["path_changed"] is True
    assert paths["SpecEmbedding/core.py"]["old_path"] != paths["SpecEmbedding/core.py"]["new_path"]

    (new_root / "SpecEmbedding/core.py").write_bytes(b"modified-core")
    with pytest.raises(ValueError, match="changed"):
        pressure.compare_bound_source_tree(bindings, new_root)


def test_execution_root_must_be_the_frozen_r6_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pressure.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="8c891b4\n"),
    )
    with pytest.raises(ValueError, match="Expected frozen R6 commit"):
        pressure._verify_r6_commit(tmp_path)


def test_r3_pairwise_source_comment_change_fails_before_ast_compatibility(tmp_path):
    old_root = tmp_path / "r3-source"
    new_root = tmp_path / "current-source"
    receipts = {}
    core = (
        "MEMORY_PROTOCOL_ENV = 'x'\nSMILES_LENGTH_BINS = ()\nSMILES_TAIL_COUNT = 0\n"
        "def _proc_memory_bytes(): pass\n"
        "def _require(): pass\n"
        "def _active_memory_guard_report(): pass\n"
        "def _require_protected_launch(): pass\n"
        "def candidate_smiles_length_census(): pass\n"
        "def validate_guard_limits(): pass\n"
    )
    for relative in pressure.SHAPE_CODE_FILES:
        old_content = f"unchanged: {relative}\n".encode()
        current_content = old_content
        if relative == "SpecEmbedding/utils/pairwise_resource_probe.py":
            old_content = f"# R3 frozen comment\n{core}".encode()
            current_content = f"# changed comment only\n{core}".encode()
        receipts[relative] = _write_source(old_root, relative, old_content)
        _write_source(new_root, relative, current_content)
    old_pairwise_path = Path(receipts["SpecEmbedding/utils/pairwise_resource_probe.py"]["path"])
    old_pairwise_path.write_text(f"# edited old comment only\n{core}", encoding="utf-8")

    shape_result = {"source_and_input_bindings": {"source_files": receipts}}

    with pytest.raises(ValueError, match="Bound R3 original pairwise source changed"):
        pressure.validate_shape_source_compatibility(shape_result, new_root)


def test_cli_from_new_checkout_activates_r6_before_core_guard_import(tmp_path):
    checkout = tmp_path / "new-helper-checkout"
    source_root = tmp_path / "frozen-r6"
    helper_dir = checkout / "SpecEmbedding" / "utils"
    for root in (checkout, source_root):
        package = root / "SpecEmbedding"
        (package / "utils").mkdir(parents=True)
        (package / "__init__.py").write_text("\n", encoding="utf-8")
        (package / "utils" / "__init__.py").write_text("\n", encoding="utf-8")
    (checkout / "SpecEmbedding" / "utils" / "task_memory_budget.py").write_text(
        "SOURCE_ROOT = 'new-helper-checkout'\n", encoding="utf-8"
    )
    (source_root / "SpecEmbedding" / "utils" / "task_memory_budget.py").write_text(
        "SOURCE_ROOT = 'frozen-r6'\n", encoding="utf-8"
    )

    project_root = Path(__file__).resolve().parents[1]
    shutil.copyfile(
        project_root / "SpecEmbedding" / "utils" / "pairwise_pressure_probe.py",
        helper_dir / "pairwise_pressure_probe.py",
    )
    shutil.copyfile(project_root / "probe_pairwise_pressure.py", checkout / "probe_pairwise_pressure.py")
    script = """
import sys
from pathlib import Path
from probe_pairwise_pressure import _load_pressure_module

module = _load_pressure_module()
source_root = Path(sys.argv[1]).resolve()
module._verify_r6_commit = lambda root: 'synthetic-r6'

class Core:
    def _run_bounded_phase(self, label, seconds, function, **kwargs):
        from SpecEmbedding.utils import task_memory_budget
        assert task_memory_budget.SOURCE_ROOT == 'frozen-r6'
        print(Path(task_memory_budget.__file__).resolve())
        return {'state': 'contract-passed'}

module._load_core_from_root = lambda *args, **kwargs: Core()
result = module.run_pressure_probe(
    source_root=source_root, max_seconds=1, cpu_only=True, device_name=None,
    expected_gpu_uuid=None, memory_guard_output_dir=str(source_root / 'guard'),
)
assert result['state'] == 'contract-passed'
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(source_root)],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert Path(result.stdout.strip()).is_relative_to(source_root.resolve())


def test_pressure_deadline_dispatch_uses_real_bounded_wrapper_once(monkeypatch):
    import importlib.util
    import signal

    repo_root = Path(__file__).resolve().parents[1]
    bounded_core_path = repo_root / "SpecEmbedding/utils/pairwise_resource_probe.py"
    spec = importlib.util.spec_from_file_location("_pairwise_deadline_contract", bounded_core_path)
    assert spec is not None and spec.loader is not None
    bounded_core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bounded_core)

    monkeypatch.setattr(pressure, "_activate_source_root", lambda _root: None)
    monkeypatch.setattr(pressure, "_verify_r6_commit", lambda _root: pressure.EXPECTED_R6_COMMIT)

    def load_bounded_core(root: str | Path, *, module_name: str):
        assert Path(root).resolve() == repo_root
        assert module_name == "_a34_pressure_deadline_core"
        return bounded_core

    monkeypatch.setattr(pressure, "_load_core_from_root", load_bounded_core)
    observed = []

    def tiny_pressure_impl(
        *, prepare_manifest_path: str | Path, shape_result_path: str | Path,
        shape_status_path: str | Path, source_root: str | Path, output_root: str | Path,
        device_name: str | None, expected_gpu_uuid: str | None, max_seconds: int,
        cpu_only: bool, cpu_reference_path: str | Path | None,
        cpu_reference_sha256: str | None, memory_guard_output_dir: str | Path | None,
    ) -> dict[str, object]:
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert 0 < remaining <= max_seconds
        assert interval == 0
        result = {
            "deadline_seconds": max_seconds,
            "cpu_only": cpu_only,
            "device_name": device_name,
            "expected_gpu_uuid": expected_gpu_uuid,
            "memory_guard_output_dir": memory_guard_output_dir,
        }
        observed.append(result)
        return result

    monkeypatch.setattr(pressure, "_run_pressure_impl", tiny_pressure_impl)
    shared = {
        "prepare_manifest_path": "synthetic-prepare.json",
        "shape_result_path": "synthetic-shape.json",
        "shape_status_path": "synthetic-shape-status.json",
        "source_root": repo_root,
        "output_root": "synthetic-output",
        "cpu_reference_path": None,
        "cpu_reference_sha256": None,
    }

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    cpu_result = pressure.run_pressure_probe(
        **shared,
        device_name=None,
        expected_gpu_uuid=None,
        max_seconds=17,
        cpu_only=True,
        memory_guard_output_dir="synthetic-guard",
    )
    assert cpu_result["deadline_seconds"] == 17
    assert cpu_result["cpu_only"] is True
    assert observed[-1] == cpu_result
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)

    gpu_result = pressure.run_pressure_probe(
        **shared,
        device_name="cuda:0",
        expected_gpu_uuid="GPU-synthetic",
        max_seconds=19,
        cpu_only=False,
        memory_guard_output_dir=None,
    )
    assert gpu_result["deadline_seconds"] == 19
    assert gpu_result["cpu_only"] is False
    assert gpu_result["device_name"] == "cuda:0"
    assert observed[-1] == gpu_result
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def _write_cpu_reference_fixture(tmp_path: Path) -> tuple[Path, str, dict]:
    identity = {"pid": 1000, "starttime": 123456, "sid": 1000}
    guard_dir = tmp_path / "guard"
    guard_dir.mkdir()
    budget = {
        "main_as_bytes": 64 * pressure.TIB,
        "main_data_bytes": 32 * pressure.GIB,
        "task_rss_stop_bytes": 48 * pressure.GIB,
        "min_host_available_bytes": 321 * pressure.GIB,
        "max_owned_children": 4,
        "worker_data_bytes": 8 * pressure.GIB,
    }
    events = [
        {"event": "payload_exec_permitted", "pid": identity["pid"], "sid": identity["sid"],
         "starttime": identity["starttime"], "main_as_bytes": 64 * pressure.TIB,
         "main_data_bytes": 32 * pressure.GIB, "worker_data_bytes": 8 * pressure.GIB},
    ]
    for worker_id in range(4):
        events.append({
            "event": "worker_registered",
            "registration": {
                "pid": 2000 + worker_id,
                "starttime": 223456 + worker_id,
                "ppid": identity["pid"],
                "sid": identity["sid"],
                "role": "dataloader_worker",
                "rlimit_as": [64 * pressure.TIB, 64 * pressure.TIB],
                "rlimit_data": [8 * pressure.GIB, 8 * pressure.GIB],
                "vmdata_bytes": 3 * pressure.GIB,
                "vmsize_bytes": 6 * pressure.GIB,
            },
        })
    events_path = guard_dir / "events.jsonl"
    events_path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events), encoding="utf-8"
    )
    guard_receipt_path = guard_dir / "receipt.json"
    guard_receipt_path.write_text(json.dumps({
        "receipt_type": "process_boundary_terminal",
        "terminal_state": "completed",
        "payload_exit_code": 0,
        "cleanup_verified": True,
        "guards_intact": True,
        "cleanup_errors": [],
        "failure_reason": None,
        "sentinel_cleanup_verified": True,
        "sentinel_exit_code": 0,
        "budget": budget,
        "main_identity": {**identity, "ppid": 999, "state": "S"},
        "worker_registration_count": 4,
        "raw_artifacts": {"events": "events.jsonl"},
    }, sort_keys=True), encoding="utf-8")

    output = tmp_path / "cpu-pressure"
    output.mkdir()
    report_path = output / "pressure_report.json"
    report = {
        "schema_version": pressure.SCHEMA_VERSION,
        "state": pressure.CPU_ONLY_STATE,
        "formal_training": False,
        "promotion_eligible": False,
        "full_validation_completed": False,
        "cuda_runtime_queried": False,
        "cuda_allocations": False,
        "task_process_identity": identity,
        "memory_guard": {
            "receipt_path": str(guard_receipt_path),
            "receipt_expected_after_payload_exit": True,
        },
        "binding_fingerprints": {"config": "cfg-sha", "inputs": "data-sha"},
        "reconstructed_r3_shape": {"total_graphs": 2176},
        "cache_growth": {
            "batches": 32,
            "observation_phase": "cpu_only",
            "workers": [{"worker_id": index} for index in range(4)],
        },
    }
    report_path.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    report_receipt = pressure.file_receipt(report_path)
    (output / "status.json").write_text(json.dumps({
        "state": pressure.CPU_ONLY_STATE,
        "report": report_receipt,
    }, sort_keys=True), encoding="utf-8")
    return report_path, report_receipt["sha256"], report


def test_cpu_reference_requires_pinned_report_status_guard_and_worker_events(tmp_path):
    report_path, digest, report = _write_cpu_reference_fixture(tmp_path)

    observed, verification = pressure.validate_cpu_reference_report(report_path, digest)

    assert observed == report
    assert verification["memory_guard"]["terminal_state"] == "completed"
    assert verification["memory_guard"]["worker_registration_count"] == 4
    assert len(verification["memory_guard"]["registered_worker_identities"]) == 4
    with pytest.raises(ValueError, match="explicit pinned digest"):
        pressure.validate_cpu_reference_report(report_path, "0" * 64)


def test_cpu_reference_fails_closed_on_config_or_input_fingerprint_mismatch():
    report = {"binding_fingerprints": {"config": "cfg-sha", "inputs": "data-sha"}}

    pressure.validate_cpu_reference_fingerprints(report, report["binding_fingerprints"])
    with pytest.raises(ValueError, match="config fingerprint differs"):
        pressure.validate_cpu_reference_fingerprints(
            report, {"config": "different-config", "inputs": "data-sha"}
        )
    with pytest.raises(ValueError, match="input_receipts fingerprint differs"):
        pressure.validate_cpu_reference_fingerprints(
            {"binding_fingerprints": {"input_receipts": {"dataset": "old"}}},
            {"input_receipts": {"dataset": "new"}},
        )


def test_cpu_reference_rejects_unfinished_outer_guard(tmp_path):
    report_path, digest, _report = _write_cpu_reference_fixture(tmp_path)
    guard_path = tmp_path / "guard" / "receipt.json"
    guard = json.loads(guard_path.read_text(encoding="utf-8"))
    guard["terminal_state"] = "failed"
    guard_path.write_text(json.dumps(guard, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="not a successful terminal receipt"):
        pressure.validate_cpu_reference_report(report_path, digest)


def test_cpu_reference_guard_must_match_actual_task_identity(tmp_path):
    report_path, digest, _report = _write_cpu_reference_fixture(tmp_path)
    guard_path = tmp_path / "guard" / "receipt.json"
    guard = json.loads(guard_path.read_text(encoding="utf-8"))
    guard["main_identity"]["pid"] += 1
    guard_path.write_text(json.dumps(guard, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="PID/starttime/session"):
        pressure.validate_cpu_reference_report(report_path, digest)


def test_cpu_only_cli_does_not_require_device_or_uuid(monkeypatch, capsys, tmp_path):
    seen = {}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(pressure, "run_pressure_probe", lambda **kwargs: (
        seen.update(kwargs) or {
            "state": pressure.CPU_ONLY_STATE,
            "output_root": kwargs["output_root"],
            "elapsed_seconds": 12,
        }
    ))

    result = pressure.main([
        "--prepare-manifest", str(tmp_path / "prepare.json"),
        "--shape-result", str(tmp_path / "shape.json"),
        "--shape-status", str(tmp_path / "shape-status.json"),
        "--source-root", str(tmp_path),
        "--output-root", "/data1/pressure/cpu-only",
        "--cpu-only",
        "--memory-guard-output-dir", "/data1/pressure/cpu-guard",
    ])

    assert result == 0
    assert seen["device_name"] is None
    assert seen["expected_gpu_uuid"] is None
    assert seen["cpu_only"] is True
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert json.loads(capsys.readouterr().out)["state"] == pressure.CPU_ONLY_STATE


def test_cpu_only_pressure_path_emits_no_gpu_work(monkeypatch, tmp_path):
    import torch

    from SpecEmbedding.utils import candidate_training

    # _run_pressure_impl intentionally hides CUDA in this mode; restore the
    # test process environment after the contract test completes.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    source_root = tmp_path / "source"
    source_root.mkdir()
    output = tmp_path / "cpu-pressure"
    guard_output = tmp_path / "memory-guard"
    prepare_path = tmp_path / "prepare.json"
    shape_path = tmp_path / "shape.json"
    shape_status_path = tmp_path / "shape-status.json"
    runtime_path = tmp_path / "parent.yaml"
    selection_path = tmp_path / "selection.json"
    template_path = tmp_path / "template.yaml"
    candidate_path = tmp_path / "candidate.json"
    validation_index = tmp_path / "validation-index.json"
    for path in (runtime_path, selection_path, template_path, candidate_path, validation_index):
        path.write_text("{}\n", encoding="utf-8")
    selection_path.write_text("{}\n", encoding="utf-8")
    shape_path.write_text("{}\n", encoding="utf-8")
    shape_status_path.write_text("{}\n", encoding="utf-8")
    census = {
        "scope": "candidate_metadata_only",
        "candidate_count": 1,
        "maximum_string_length": 2,
        "maximum_candidate_index": 0,
        "length_histogram": {"2": 1},
        "longest_tail": [],
    }
    manifest = {
        "schema_version": 1,
        "state": "prepared_pending_measurement",
        "scope": "resource_smoke_only; no formal training, model result, promotion, or validation acceptance",
        "candidate_input": str(candidate_path),
        "candidate_input_fingerprint": "candidate-input-fingerprint",
        "fresh_data_audit": {"dataset_manifest_sha256": "dataset-manifest-sha"},
        "parent": {
            "runtime": {"path": str(runtime_path), "sha256": "runtime-sha"},
            "selection": {"path": str(selection_path), "sha256": "selection-sha"},
        },
        "successor": {"runtime_template": {"path": str(template_path)}},
        "full_validation_inputs": {"index_receipt": {"path": str(validation_index)}},
    }
    prepare_path.write_text(json.dumps(manifest), encoding="utf-8")
    shape_result = {"candidate_smiles_length_census": census}
    shape_path.write_text(json.dumps(shape_result), encoding="utf-8")
    candidates = SimpleNamespace(metadata={"mol_smiles": ["CC"]})
    dataset = SimpleNamespace(raw_query_indices=list(range(128)))
    context = {
        "candidate_input_fingerprint": "candidate-input-fingerprint",
        "data_audit": {"dataset_manifest_sha256": "dataset-manifest-sha"},
        "candidate_dataset": dataset,
        "candidates": candidates,
    }
    source_compatibility = {"r6": "same-source"}
    shape_compatibility = {"r3": "same-shape-source"}
    config_compatibility = {"config": "same-config"}
    inputs = {"dataset": {"sha256": "data-sha"}}
    guard_identity = {"pid": os.getpid(), "session_id": os.getsid(0)}
    resource_budget = {
        "memory_guard": guard_identity,
        "main_rlimit_as_bytes": [64 * pressure.TIB, 64 * pressure.TIB],
        "main_rlimit_data_bytes": [32 * pressure.GIB, 32 * pressure.GIB],
    }
    core = SimpleNamespace(
        SAMPLER_SEED=42,
        _validate_parent_recipe=lambda _runtime: ({"train": 1}, []),
        _load_production_context=lambda **_kwargs: context,
        candidate_smiles_length_census=lambda _smiles: census,
    )
    monkeypatch.setattr(pressure, "_validate_pressure_output", lambda _path: output)
    monkeypatch.setattr(pressure, "_validate_memory_guard_output", lambda _path: guard_output)
    monkeypatch.setattr(pressure, "_activate_source_root", lambda _root: None)
    monkeypatch.setattr(pressure, "_load_core_from_root", lambda *_args, **_kwargs: core)
    monkeypatch.setattr(pressure, "_pre_data_budget_check", lambda _core: resource_budget)
    monkeypatch.setattr(pressure, "_configure_single_thread", lambda: {"torch_intraop": 1, "torch_interop": 1})
    monkeypatch.setattr(pressure, "_source_and_config", lambda *_args: {
        "source_compatibility": source_compatibility,
        "shape_source_compatibility": shape_compatibility,
        "shape_configuration_compatibility": config_compatibility,
        "recipe": {"successor_model": {}},
    })
    monkeypatch.setattr(pressure, "_input_receipts", lambda *_args: inputs)
    monkeypatch.setattr(pressure, "_read_yaml", lambda _path: {"model": {}})
    monkeypatch.setattr(pressure, "validate_shape_status", lambda *args: {
        "result": pressure.file_receipt(shape_path),
        "status": pressure.file_receipt(shape_status_path),
    })
    monkeypatch.setattr(pressure, "verify_prepare_source_bindings", lambda *_args: source_compatibility)
    monkeypatch.setattr(pressure, "validate_shape_dataset_pairing", lambda *_args: {"verified": True})
    monkeypatch.setattr(candidate_training, "grouped_query_order", lambda _candidates: list(range(128)))
    longest = {"candidate_index": 0, "smiles_length": 2, "nodes": 2, "directed_edges": 2,
               "tensor_bytes": 32, "scope": "tiny synthetic graph"}
    monkeypatch.setattr(pressure, "_seeded_shape_stress_batch", lambda *_args: (
        object(), {"total_graphs": 2176}, {"longest_single_graph": longest},
    ))
    monkeypatch.setattr(pressure, "_rebuild_arbitrary_bound", lambda *_args: {"graphs": 2176})
    monkeypatch.setattr(pressure, "_make_sampler_batches", lambda *_args: ([[0] * 128], {"audit": "ok"}))
    monkeypatch.setattr(pressure, "_measure_cache_window", lambda *_args: {
        "batches": 1,
        "workers": [{"worker_id": index, "candidate_graph_cache": {"entries": 1}}
                    for index in range(4)],
        "scope": "synthetic CPU-only cache report",
    })
    monkeypatch.setattr(pressure, "_read_mem_available_bytes", lambda: 400 * pressure.GIB)
    monkeypatch.setattr(pressure, "_gpu_admission", lambda *_args: pytest.fail("CPU-only path queried GPU"))
    monkeypatch.setattr(pressure, "_encode_longest_graph", lambda *_args: pytest.fail("CPU-only path encoded on GPU"))
    for name in ("is_available", "device_count", "set_device", "synchronize", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, lambda *args, _name=name, **kwargs: pytest.fail(
            f"CPU-only path called torch.cuda.{_name}"
        ))

    report = pressure._run_pressure_impl(
        prepare_manifest_path=prepare_path,
        shape_result_path=shape_path,
        shape_status_path=shape_status_path,
        source_root=source_root,
        output_root=output,
        device_name=None,
        expected_gpu_uuid=None,
        max_seconds=120,
        cpu_only=True,
        memory_guard_output_dir=guard_output,
    )

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert report["state"] == pressure.CPU_ONLY_STATE
    assert report["cuda_runtime_queried"] is False
    assert report["cuda_allocations"] is False
    assert "models" not in report and "cuda_admission" not in report
    assert report["cache_growth"]["observation_phase"] == "cpu_only"
    assert report["memory_guard"]["receipt_expected_after_payload_exit"] is True


def test_gpu_pressure_reuses_cpu_cache_report_without_rerunning_cache_window(monkeypatch, tmp_path):
    import torch

    from SpecEmbedding.data import graph_utils
    from SpecEmbedding.utils import candidate_training, formal_alignment

    source_root = tmp_path / "source"
    source_root.mkdir()
    output = tmp_path / "gpu-pressure"
    prepare_path = tmp_path / "prepare.json"
    shape_path = tmp_path / "shape.json"
    shape_status_path = tmp_path / "shape-status.json"
    runtime_path = tmp_path / "parent.yaml"
    selection_path = tmp_path / "selection.json"
    template_path = tmp_path / "template.yaml"
    candidate_path = tmp_path / "candidate.json"
    validation_index = tmp_path / "validation-index.json"
    for path in (runtime_path, selection_path, template_path, candidate_path, validation_index):
        path.write_text("{}\n", encoding="utf-8")
    census = {
        "scope": "candidate_metadata_only",
        "candidate_count": 1,
        "maximum_string_length": 2,
        "maximum_candidate_index": 0,
        "length_histogram": {"2": 1},
        "longest_tail": [],
    }
    manifest = {
        "schema_version": 1,
        "state": "prepared_pending_measurement",
        "scope": "resource_smoke_only; no formal training, model result, promotion, or validation acceptance",
        "candidate_input": str(candidate_path),
        "candidate_input_fingerprint": "candidate-input-fingerprint",
        "fresh_data_audit": {"dataset_manifest_sha256": "dataset-manifest-sha"},
        "parent": {
            "runtime": {"path": str(runtime_path), "sha256": "runtime-sha"},
            "selection": {"path": str(selection_path), "sha256": "selection-sha"},
        },
        "successor": {"runtime_template": {"path": str(template_path)}},
        "full_validation_inputs": {"index_receipt": {"path": str(validation_index)}},
    }
    prepare_path.write_text(json.dumps(manifest), encoding="utf-8")
    shape_result = {"candidate_smiles_length_census": census}
    shape_path.write_text(json.dumps(shape_result), encoding="utf-8")
    shape_status_path.write_text("{}\n", encoding="utf-8")
    candidates = SimpleNamespace(metadata={"mol_smiles": ["CC"]})
    dataset = SimpleNamespace(raw_query_indices=list(range(128)))
    context = {
        "candidate_input_fingerprint": "candidate-input-fingerprint",
        "data_audit": {"dataset_manifest_sha256": "dataset-manifest-sha"},
        "candidate_dataset": dataset,
        "candidates": candidates,
    }
    source_compatibility = {"r6": "same-source"}
    shape_compatibility = {"r3": "same-shape-source"}
    config_compatibility = {"config": "same-config"}
    inputs = {"dataset": {"sha256": "data-sha"}}
    resource_budget = {"memory_guard": {"pid": os.getpid(), "session_id": os.getsid(0)}}
    core = SimpleNamespace(
        SAMPLER_SEED=42,
        _validate_parent_recipe=lambda _runtime: ({"train": 1}, []),
        _load_production_context=lambda **_kwargs: context,
        candidate_smiles_length_census=lambda _smiles: census,
        _seed_cpu=lambda _seed: None,
        validate_shared_initialization=lambda *_args: {"identical": True},
        _measure_variant=lambda **kwargs: {"name": kwargs["name"], "measured": True},
    )
    monkeypatch.setattr(pressure, "_validate_pressure_output", lambda _path: output)
    monkeypatch.setattr(pressure, "_activate_source_root", lambda _root: None)
    monkeypatch.setattr(pressure, "_load_core_from_root", lambda *_args, **_kwargs: core)
    monkeypatch.setattr(pressure, "_pre_data_budget_check", lambda _core: resource_budget)
    monkeypatch.setattr(pressure, "_configure_single_thread", lambda: {"torch_intraop": 1, "torch_interop": 1})
    monkeypatch.setattr(pressure, "_source_and_config", lambda *_args: {
        "source_compatibility": source_compatibility,
        "shape_source_compatibility": shape_compatibility,
        "shape_configuration_compatibility": config_compatibility,
        "recipe": {"successor_model": {}},
    })
    monkeypatch.setattr(pressure, "_input_receipts", lambda *_args: inputs)
    monkeypatch.setattr(pressure, "_read_yaml", lambda _path: {"model": {}})
    monkeypatch.setattr(pressure, "validate_shape_status", lambda *_args: {
        "result": pressure.file_receipt(shape_path),
        "status": pressure.file_receipt(shape_status_path),
        "state": "complete_candidate_shape_resource_diagnostic",
    })
    monkeypatch.setattr(pressure, "verify_prepare_source_bindings", lambda *_args: source_compatibility)
    monkeypatch.setattr(pressure, "validate_shape_dataset_pairing", lambda *_args: {"mapping": "same"})
    monkeypatch.setattr(candidate_training, "grouped_query_order", lambda _candidates: list(range(128)))
    longest = {
        "candidate_index": 0, "smiles_length": 2, "nodes": 2,
        "directed_edges": 2, "tensor_bytes": 32, "scope": "tiny synthetic graph",
    }
    rebuilt_shape = {"total_graphs": 2176}
    monkeypatch.setattr(pressure, "_seeded_shape_stress_batch", lambda *_args: (
        object(), rebuilt_shape, {"longest_single_graph": longest},
    ))
    arbitrary_bound = {"graphs": 2176}
    monkeypatch.setattr(pressure, "_rebuild_arbitrary_bound", lambda *_args: arbitrary_bound)
    monkeypatch.setattr(pressure, "_make_sampler_batches", lambda *_args: pytest.fail(
        "GPU reuse path regenerated the CPU cache sampler window"
    ))
    monkeypatch.setattr(pressure, "_measure_cache_window", lambda *_args: pytest.fail(
        "GPU reuse path reran the CPU cache-growth measurement"
    ))
    monkeypatch.setattr(pressure, "_read_mem_available_bytes", lambda: 400 * pressure.GIB)
    monkeypatch.setattr(pressure, "_gpu_admission", lambda *_args: {"admitted": True})
    monkeypatch.setattr(graph_utils, "smiles_to_graph", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(pressure, "_encode_longest_graph", lambda *_args: {"encoded": True})
    monkeypatch.setattr(
        formal_alignment,
        "build_formal_alignment",
        lambda _config: SimpleNamespace(state_dict=lambda: {}),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)

    reference_path, _old_digest, reference = _write_cpu_reference_fixture(tmp_path)
    reference.update({
        "binding_fingerprints": {
            "prepare_manifest": pressure.file_receipt(prepare_path),
            "shape_result": pressure.file_receipt(shape_path),
            "shape_status": pressure.file_receipt(shape_status_path),
            "source_and_shape_compatibility": source_compatibility,
            "shape_source_compatibility": shape_compatibility,
            "shape_configuration_compatibility": config_compatibility,
            "input_receipts": inputs,
            "helper_cli": {
                name: {key: receipt[key] for key in ("bytes", "sha256")}
                for name, receipt in (
                    ("helper", pressure.file_receipt(Path(pressure.__file__).resolve())),
                    ("cli", pressure.file_receipt(Path(pressure.__file__).resolve().parents[2]
                                                   / "probe_pairwise_pressure.py")),
                )
            },
        },
        "dataset_raw_pairing": {"mapping": "same"},
        "reconstructed_r3_shape": rebuilt_shape,
        "longest_single_graph": longest,
        "candidate_smiles_length_census": census,
        "arbitrary_b128_bound": arbitrary_bound,
    })
    reference["cache_growth"]["sampler_audit"] = {"audit": "same"}
    reference_path.write_text(json.dumps(reference, sort_keys=True), encoding="utf-8")
    reference_status = reference_path.parent / "status.json"
    reference_status.write_text(json.dumps({
        "state": pressure.CPU_ONLY_STATE,
        "report": pressure.file_receipt(reference_path),
    }, sort_keys=True), encoding="utf-8")
    reference_digest = pressure.sha256_file(reference_path)

    report = pressure._run_pressure_impl(
        prepare_manifest_path=prepare_path,
        shape_result_path=shape_path,
        shape_status_path=shape_status_path,
        source_root=source_root,
        output_root=output,
        device_name="cuda:0",
        expected_gpu_uuid="GPU-synthetic",
        max_seconds=120,
        cpu_reference_path=reference_path,
        cpu_reference_sha256=reference_digest,
    )

    assert report["cache_growth"]["observation_phase"] == "reused_cpu_reference"
    assert report["cache_growth"]["cache_window_rerun_in_gpu_phase"] is False
    assert len(report["models"]) == 2


def test_cli_prints_reported_output_root_directory(monkeypatch, capsys, tmp_path):
    output_root = str(tmp_path / "pressure-output")
    monkeypatch.setattr(
        pressure,
        "run_pressure_probe",
        lambda **kwargs: {
            "state": "complete_resource_only_pressure_probe",
            "output_root": output_root,
            "elapsed_seconds": 1.5,
        },
    )

    exit_code = pressure.main([
        "--prepare-manifest", "prepare.json",
        "--shape-result", "shape.json",
        "--shape-status", "shape-status.json",
        "--source-root", "R6",
        "--output-root", output_root,
        "--device", "cuda:0",
        "--expected-gpu-uuid", "GPU-test",
    ])

    printed = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert printed["output_root"] == output_root
    assert printed["output_root"].endswith("pressure-output")


def test_dataset_to_raw_query_pairs_are_a_full_permutation_and_match_shape_batch():
    dataset_to_raw = list(reversed(range(128)))
    selected_dataset = [127, 0, 64] + [
        index for index in range(128) if index not in {127, 0, 64}
    ]
    selected_raw = [dataset_to_raw[index] for index in selected_dataset]
    shape = {
        "row_shape_bounds": {
            "dataset_to_raw_query_sha256_le_int64": _int64_hash(dataset_to_raw),
        },
        "registered_epoch1_sampler": {
            "maximum_bound_batch": {
                "dataset_indices": selected_dataset,
                "raw_query_indices": selected_raw,
            },
        },
    }

    result = pressure.validate_shape_dataset_pairing(dataset_to_raw, shape)

    assert result["permutation_verified"] is True
    assert result["selected_batch_pairing_verified"] is True
    shape["registered_epoch1_sampler"]["maximum_bound_batch"]["raw_query_indices"][0] = 1000
    with pytest.raises(ValueError, match="pair differs"):
        pressure.validate_shape_dataset_pairing(dataset_to_raw, shape)


def test_shape_batch_contract_checks_padding_mask_and_exact_negative_budget():
    pressure.validate_stress_batch_contract(
        batch_size=128,
        token_width=100,
        mask_is_bool=True,
        all_masked_rows=0,
        negative_counts=[16] * 128,
    )

    with pytest.raises(ValueError, match="padding mask"):
        pressure.validate_stress_batch_contract(
            batch_size=128, token_width=100, mask_is_bool=False,
            all_masked_rows=0, negative_counts=[16] * 128,
        )
    with pytest.raises(ValueError, match="empty spectrum"):
        pressure.validate_stress_batch_contract(
            batch_size=128, token_width=100, mask_is_bool=True,
            all_masked_rows=1, negative_counts=[16] * 128,
        )
    with pytest.raises(ValueError, match="16 stress negatives"):
        pressure.validate_stress_batch_contract(
            batch_size=128, token_width=100, mask_is_bool=True,
            all_masked_rows=0, negative_counts=[16] * 127 + [15],
        )


def test_production_cpu_collate_accepts_small_and_empty_natural_negative_pools():
    import numpy as np
    import torch
    from torch_geometric.data import Data

    from SpecEmbedding.data.datasets_candidates import CandidateExample, candidate_align_collate_fn
    from SpecEmbedding.utils.graphormer_probe import summarize_candidate_batch
    from SpecEmbedding.utils.training_candidates import NegativeCandidates

    def graph(index):
        return Data(
            x=torch.tensor([[index + 1]], dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        )

    examples = []
    cursor = 0
    for raw_query, negative_count in enumerate((0, 3, 16)):
        anchor = (
            torch.zeros((1, 100), dtype=torch.float32),
            torch.zeros((1, 100), dtype=torch.float32),
            torch.zeros((1, 100), dtype=torch.bool),
            [graph(100 + raw_query)],
            [f"target-{raw_query}"],
        )
        molecule_indices = np.arange(cursor, cursor + negative_count, dtype=np.int32)
        source_positions = np.arange(negative_count, dtype=np.int16)
        identities = tuple(f"negative-{index}" for index in molecule_indices)
        sampled = NegativeCandidates(molecule_indices, source_positions, identities)
        negative_graphs = [graph(int(index)) for index in molecule_indices]
        examples.append(CandidateExample(anchor, negative_graphs, sampled, raw_query))
        cursor += negative_count

    batch = candidate_align_collate_fn(examples)
    report = summarize_candidate_batch(
        batch, expected_queries=3, max_negatives=16
    ).as_dict()
    observed_counts = (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()

    assert observed_counts == [0, 3, 16]
    assert report["logical_queries"] == 3
    assert report["negative_graphs"] == 19
    assert report["negative_min"] == 0
    assert report["negative_max"] == 16


def test_seeded_stress_rebuild_repeats_tiny_augmented_anchor(monkeypatch):
    import numpy as np

    from SpecEmbedding.data.datasets_align import AlignGraphDataset
    from SpecEmbedding.utils.pairwise_resource_probe import SAMPLER_SEED, _seed_cpu

    spectrum = {
        "mz": np.array([500, 100, 200, 300, 400, 600], dtype=np.float32),
        "intensity": np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32),
        "mask": np.zeros(6, dtype=np.bool_),
        "smiles": "CC",
    }
    base = AlignGraphDataset(
        data={"CC": [spectrum]},
        keys=np.array(["CC"], dtype=object),
        n_views=1,
        is_augment=True,
        augment_config={
            "prob": 1.0,
            "removal_max": 0.5,
            "removal_intensity": 0.95,
            "rate_intensity": 0.25,
            "node_drop_rate": 0.0,
            "edge_mask_rate": 0.0,
            "edge_mask_mode": "independent_rows",
        },
        full_spectra=True,
        graph_policy="rdkit_sanitized",
    )
    monkeypatch.setattr(
        pressure, "_shape_stress_batch", lambda context, _shape: context.full_spectrum_item(0)
    )
    core = SimpleNamespace(SAMPLER_SEED=SAMPLER_SEED, _seed_cpu=_seed_cpu)

    first, first_label = pressure._seeded_shape_stress_batch(core, base, {})
    second, second_label = pressure._seeded_shape_stress_batch(core, base, {})

    assert SAMPLER_SEED == 42
    assert first_label == second_label == "CC"
    for key in ("mz", "intensity", "mask"):
        assert np.array_equal(first[key], second[key])
    assert np.array_equal(first["mask"], np.array([False, False, False, False, True, True]))
    assert not np.array_equal(first["intensity"], spectrum["intensity"])


@dataclass
class _StressSpec:
    role: str
    candidate_index: int | None
    source_position: int | None
    identity_2d: str
    smiles: str
    smiles_length: int


def test_stress_specs_preserve_real_distinct_negative_2d_identities():
    valid = [
        _StressSpec("positive", None, None, "POSITIVE", "CC", 2),
        _StressSpec("negative", 11, 0, "NEG_A", "CCC", 3),
        _StressSpec("negative", 12, 1, "NEG_B", "CCCC", 4),
    ]
    pressure.validate_stress_identity_specs(valid, negative_count=2)

    duplicate_identity = [valid[0], valid[1], _StressSpec("negative", 13, 2, "NEG_A", "CCO", 3)]
    with pytest.raises(ValueError, match="duplicate"):
        pressure.validate_stress_identity_specs(duplicate_identity, negative_count=2)
    target_as_negative = [valid[0], valid[1], _StressSpec("negative", 13, 2, "POSITIVE", "CCO", 3)]
    with pytest.raises(ValueError, match="positive identity"):
        pressure.validate_stress_identity_specs(target_as_negative, negative_count=2)


class _FakeTensor:
    def __init__(self, elements: int, bytes_per_element: int):
        self.elements = elements
        self.bytes_per_element = bytes_per_element

    def numel(self):
        return self.elements

    def element_size(self):
        return self.bytes_per_element


class _FakeGraph:
    def __init__(self, elements: int):
        self.values = {"x": _FakeTensor(elements, 4), "edge_index": _FakeTensor(elements * 2, 8)}

    def to_dict(self):
        return self.values


class _FakeBaseDataset:
    def __init__(self):
        self.graph_cache_size = 0
        self._mol_cache = OrderedDict()

    def get_mol_graph(self, label, smiles=None):
        raise AssertionError("Positive graph cache path is not used by this synthetic test")


class _FakeLruDataset:
    def __init__(self, capacity: int):
        self.graph_cache_size = capacity
        self._graphs = OrderedDict()
        self.base = _FakeBaseDataset()

    def _graph(self, molecule: int):
        if molecule in self._graphs:
            graph = self._graphs.pop(molecule)
            self._graphs[molecule] = graph
            return graph
        graph = _FakeGraph(molecule)
        if self.graph_cache_size:
            self._graphs[molecule] = graph
            if len(self._graphs) > self.graph_cache_size:
                self._graphs.popitem(last=False)
        return graph


def test_cache_telemetry_tracks_tensor_bytes_hits_evictions_and_entry_cap():
    dataset = _FakeLruDataset(capacity=2)
    pressure.instrument_candidate_graph_cache(dataset)

    dataset._graph(1)
    dataset._graph(2)
    dataset._graph(1)
    dataset._graph(3)

    counters = dataset._pressure_cache_counters
    assert len(dataset._graphs) == 2
    assert counters["observed_max_entries"] == 2
    assert counters["hits"] == 1
    assert counters["misses"] == 3
    assert counters["evictions"] == 1
    assert counters["tensor_bytes"] == pressure.graph_tensor_bytes(dataset._graphs[1]) + pressure.graph_tensor_bytes(
        dataset._graphs[3]
    )
    assert counters["tensor_bytes"] > 0


def test_cache_sidecar_snapshot_reports_positive_graph_lru_separately():
    dataset = _FakeLruDataset(capacity=2)
    dataset.base.graph_cache_size = 2

    def get_mol_graph(label, smiles=None):
        key = label if smiles is None else (label, smiles)
        if key in dataset.base._mol_cache:
            graph = dataset.base._mol_cache.pop(key)
            dataset.base._mol_cache[key] = graph
            return graph
        graph = _FakeGraph(int(label))
        dataset.base._mol_cache[key] = graph
        if len(dataset.base._mol_cache) > dataset.base.graph_cache_size:
            dataset.base._mol_cache.popitem(last=False)
        return graph

    dataset.base.get_mol_graph = get_mol_graph
    pressure.instrument_candidate_graph_cache(dataset)
    dataset.base.get_mol_graph(1)
    dataset.base.get_mol_graph(2)
    dataset.base.get_mol_graph(1)
    dataset.base.get_mol_graph(3)

    snapshot = pressure._cache_snapshot(SimpleNamespace(inner=dataset), 0, 4, 4)

    assert snapshot["candidate_graph_cache"]["entries"] == 0
    assert snapshot["positive_graph_cache"]["entries"] == 2
    assert snapshot["positive_graph_cache"]["entry_cap"] == 2
    assert snapshot["positive_graph_cache"]["tensor_bytes"] == (
        pressure.graph_tensor_bytes(dataset.base._mol_cache[1])
        + pressure.graph_tensor_bytes(dataset.base._mol_cache[3])
    )
    assert snapshot["positive_graph_cache"]["hits"] == 1
    assert snapshot["positive_graph_cache"]["misses"] == 3
    assert snapshot["positive_graph_cache"]["evictions"] == 1


def test_reconstructed_graph_stats_and_arbitrary_bound_fail_closed_on_difference():
    expected = {
        "logical_queries": 128,
        "positive_graphs": 128,
        "negative_graphs": 2048,
        "total_graphs": 2176,
        "maximum_graphs_for_B128_N16": 2176,
        "actual_unaugmented_graph_tensor_counts": {"total_nodes": 114437, "total_directed_edges": 237562},
        "string_length_node_upper_bound_for_this_batch": 281200,
        "simple_graph_directed_edge_theoretical_ceiling_for_this_batch": 51181392,
        "graph_policy": "rdkit_sanitized; no Chem.AddHs; unaugmented production smiles_to_graph tensors",
    }
    assert pressure.compare_reconstructed_shape(expected, expected)["mismatches"] == []
    with pytest.raises(ValueError, match="exactly match"):
        pressure.compare_reconstructed_shape({**expected, "total_graphs": 2175}, expected)

    arbitrary = {"logical_queries": 128, "node_upper_bound": 509200,
                 "scope": "order-independent sum of largest query bounds"}
    summary = pressure.summarize_arbitrary_b128_bound(arbitrary)
    assert summary["simple_graph_directed_edge_ceiling"] == 509200 * 509199
    assert summary["materialized"] is False
    assert "not an observed" in summary["interpretation"]

