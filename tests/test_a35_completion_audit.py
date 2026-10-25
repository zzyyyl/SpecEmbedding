import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

import SpecEmbedding.utils.a35_completion_audit as completion
import SpecEmbedding.utils.a35_gpu_stage as gpu_stage
import SpecEmbedding.utils.optimization_audit as optimization_audit
from SpecEmbedding.utils.a35_ce_resource_probe import json_file_record
from SpecEmbedding.utils.retrieval_validation import PROTOCOL


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True))
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(path):
    return {"path": str(path.resolve()), "sha256": _sha(path)}


def _make_guard(audit_root, phase, gpu):
    guard_dir = audit_root / f"formal_{'baseline' if phase == 'baseline_validation' else 'alignment'}_guard_01"
    guard_dir.mkdir(parents=True)
    payload_pid = 8100 if phase == "baseline_validation" else 8200
    payload_start = 91000 if phase == "baseline_validation" else 92000
    supervisor_pid = payload_pid - 4
    guard = {
        "receipt_type": "process_boundary_terminal",
        "terminal_state": "completed",
        "payload_exit_code": 0,
        "cleanup_verified": True,
        "guards_intact": True,
        "exec_permitted": True,
        "training_completion_claim": False,
        "cleanup_errors": [],
        "sentinel_cleanup_verified": True,
        "sentinel_exit_code": 0,
        "main_identity": {"pid": payload_pid, "starttime": payload_start, "sid": payload_pid},
        "sentinel_status": {"main_pid": payload_pid, "main_starttime": payload_start},
        "supervisor_pid": supervisor_pid,
        "command_sha256": "a" * 64,
        "command_arg_count": 20,
        "worker_registration_count": 4 if phase == "baseline_validation" else 252,
        "budget": completion.MEMORY_BUDGET,
    }
    receipt_path = _write_json(guard_dir / "receipt.json", guard)
    root_receipt = {
        "guard_output_dir": str(guard_dir.resolve()),
        "runtime_root": str((audit_root / f"runtime_{phase}").resolve()),
    }
    stage_guard = {
        "path": str(receipt_path.resolve()),
        "sha256": _sha(receipt_path),
    }
    stage_guard_summary = {
        "cleanup_verified": True,
        "guards_intact": True,
        "payload_exit_code": 0,
        "terminal_state": "completed",
        "training_completion_claim": False,
    }
    stage_parts = {
        "payload": {"pid": payload_pid, "starttime": payload_start, "exit_code": 0},
        "supervisor": {"pid": supervisor_pid, "starttime": str(payload_start - 1), "exit_code": 0},
        "guard_receipt": stage_guard,
        "guard_terminal": stage_guard_summary,
        "guard_payload_command_sha256": "a" * 64,
        "guard_argv_sha256": "b" * 64,
        "claim": {"state": "released_after_guard_cleanup", "gpu_index": gpu["physical_index"],
                  "gpu_uuid": gpu["gpu_uuid"]},
        "admission": {
            "gpu_index": gpu["physical_index"],
            "gpu_uuid": gpu["gpu_uuid"],
            "thresholds": dict(gpu),
            "observed_state": {
                "index": gpu["physical_index"],
                "uuid": gpu["gpu_uuid"],
                "memory_free_mib": 24_206,
                "utilization_gpu_pct": 0,
            },
        },
    }
    return root_receipt, stage_parts, receipt_path


def _make_resource_audit(audit_root, gpu):
    resource_root = audit_root / "resource_probe_02"
    phase_root = resource_root / "phases"
    phase_root.mkdir(parents=True)
    stage_records = {}
    binding_records = {}
    for index, phase in enumerate(("measure", "full-validation")):
        pid = 7000 + index
        starttime = 17000 + index
        payload_sha = (str(index + 1) * 64)
        binding = {
            "schema": gpu_stage.GPU_BINDING_SCHEMA,
            "phase": phase,
            "pid": pid,
            "starttime": starttime,
            "resource_cli_sha256": payload_sha,
            "physical_index": gpu["physical_index"],
            "physical_uuid": gpu["gpu_uuid"],
            "logical_device": "cuda:0",
            **{key: gpu[key] for key in ("min_free_mib", "max_utilization", "poll_seconds", "hold_seconds")},
            "final_memory_free_mib": 24_206,
            "final_utilization_gpu_pct": 0,
        }
        binding_path = _write_json(phase_root / phase / "gpu_binding.json", binding)
        binding_record = json_file_record(binding_path)
        stage = {
            "phase": phase,
            "state": "complete",
            "payload_command_sha256": payload_sha,
            "guard_context": {"pid": pid, "starttime": starttime},
            "gpu_binding": binding_record,
        }
        stage_path = _write_json(phase_root / f"{phase}.json", stage)
        stage_records[phase] = {"stage": json_file_record(stage_path)}
        binding_records[phase] = binding_record
    audit = {
        "schema": gpu_stage.RESOURCE_SCHEMA,
        "state": "complete_resource_only_audit",
        "resource_acceptance": "passed_resource_only",
        "missing_or_unsealed_phases": [],
        "missing_external_deadline_receipts": [],
        "pending_reasons": [],
        "checks": {"all_phases_sealed": True},
        "scope": {
            "resource_only": True,
            "formal_training": False,
            "test_payload_loaded": False,
            "test_evaluated": False,
            "metrics_used_for_selection": False,
            "formal_checkpoint_written": False,
            "checkpoint_promotable": False,
        },
        "gpu_binding": {
            "state": "verified_same_physical_gpu",
            "physical_index": gpu["physical_index"],
            "gpu_uuid": gpu["gpu_uuid"],
            "logical_device": "cuda:0",
            "min_free_mib": gpu["min_free_mib"],
            "measure_receipt": binding_records["measure"],
            "full_validation_receipt": binding_records["full-validation"],
        },
        "phase_receipts": stage_records,
    }
    audit_path = _write_json(resource_root / "resource_audit.json", audit)
    return audit_path


@pytest.fixture
def synthetic_a35(tmp_path, monkeypatch):
    run_root = tmp_path / "run"
    audit_root = tmp_path / "audit"
    run_root.mkdir()
    audit_root.mkdir()
    source_root = tmp_path / "frozen_r2"
    dispatcher_root = tmp_path / "frozen_r7"
    source_root.mkdir()
    dispatcher_root.mkdir()
    source_config = _write_json(audit_root / "params_r2.json", {"synthetic": True})
    runtime = {
        "train": {"align": {"batch_size": 128}},
        "fulltrain": {
            "expected_counts": optimization_audit.EXPECTED_FULL_COUNTS,
            "exclude_val_query_indices": optimization_audit.EXPECTED_EXCLUSIONS,
        },
    }
    runtime_path = run_root / "runtime_params.yaml"
    runtime_path.write_text(yaml.safe_dump(runtime, sort_keys=True))
    index_path = run_root / "validation" / "mass_val_topk256.pt"
    index_path.parent.mkdir(parents=True)
    index_path.write_bytes(b"synthetic validation index bytes")
    dataset_root = run_root / "data" / "MassSpecGym"
    dataset_root.mkdir(parents=True)
    dataset_manifest_path = _write_json(dataset_root / "dataset_manifest.json", {"synthetic": True})
    checkpoint_parent = _write_json(tmp_path / "parent_checkpoint.pth", {"synthetic": True})
    candidate = {"synthetic": "full candidate input"}
    candidate_path = _write_json(run_root / "candidate_training_input.json", candidate)
    prepared = {
        "path": str((tmp_path / "prepared_validation.pt").resolve()),
        "sha256": _sha(index_path),
        "receipt_sha256": "c" * 64,
    }
    manifest = {
        "git_commit": completion.SCIENTIFIC_COMMIT,
        "device": "cuda:0",
        "gpu": 0,
        "source_config": str(source_config.resolve()),
        "source_config_sha256": _sha(source_config),
        "runtime_config": runtime,
        "prepared_validation": prepared,
        "candidate_training_input": candidate,
        "test_used": False,
        "inputs": {
            "baseline_checkpoint": {"path": str(checkpoint_parent.resolve()), "sha256": _sha(checkpoint_parent)},
            "prepared_validation_index": {"path": prepared["path"], "sha256": prepared["sha256"]},
        },
        "stages": [
            {"name": "baseline_validation", "command": ["python", str(source_root / "alignment_validation.py"), "--device", "cuda:0"]},
            {"name": "alignment42", "command": ["python", str(source_root / "train_align.py"), "--device", "cuda:0"]},
        ],
    }
    manifest_path = _write_json(run_root / "inputs_and_commands.json", manifest)
    manifest_sha = _sha(manifest_path)
    runtime_sha = _sha(runtime_path)
    source_binding = {
        "git_commit": completion.SCIENTIFIC_COMMIT,
        "worktree_clean": True,
        "source_config": {"path": str(source_config.resolve()), "bytes": source_config.stat().st_size,
                          "sha256": _sha(source_config)},
    }
    cpu_receipts = {}
    cpu_records = {}
    for phase in ("import_v15", "import_validation"):
        path = _write_json(run_root / "cpu_leaf_receipts" / f"{phase}.json", {
            "state": "complete",
            "phase": phase,
            "preflight": {"path": str(manifest_path.resolve()), "sha256": manifest_sha},
            "source_binding": source_binding,
            "result": {},
        })
        record = _record(path)
        cpu_receipts[phase] = (path, record["sha256"])
        cpu_records[phase] = record
    cpu_completion = {
        "state": "complete_cpu_input_import_no_training",
        "schema_version": 1,
        "manifest": {"path": str(manifest_path.resolve()), "sha256": manifest_sha},
        "source_binding": source_binding,
        "runtime_root": {"path": str((tmp_path / "cpu_runtime").resolve()), "isolated": True},
        "science_command_argv_sha256": "d" * 64,
        "stage_receipts": cpu_records,
        "artifacts": {
            "dataset": {"path": str(dataset_root.resolve()), "dataset_manifest_sha256": _sha(dataset_manifest_path)},
            "validation_index": {"path": str(index_path.resolve()), "sha256": _sha(index_path),
                                 "audit": {"queries": 19_423}},
            "runtime_config": {"path": str(runtime_path.resolve()), "semantic_manifest_match": True,
                               "sha256": runtime_sha},
            "candidate_training_input": {"path": str(candidate_path.resolve()), "semantic_manifest_match": True,
                                          "sha256": _sha(candidate_path)},
        },
        "test_data": "integrity/count verification only; no test metrics read",
        "checkpoint_loaded": False,
        "baseline_validation_started": False,
        "training_started": False,
        "test_metrics_read": False,
        "cuda_visible_devices": "",
        "torch_cuda_initialized": False,
    }
    _write_json(run_root / "formal_cpu_input_import_receipt.json", cpu_completion)

    gpu = {"physical_index": 1, "gpu_uuid": "GPU-a52199f5-d656-ff80-6b9c-489eecd7869f",
           **completion.GPU_SETTINGS}
    resource_path = _make_resource_audit(audit_root, gpu)
    equivalence_path = _write_json(audit_root / "compute_equivalence.json", {"state": "verified"})
    admission = {
        "schema": gpu_stage.ADMISSION_SCHEMA,
        "state": "authorized",
        "manifest": _record(manifest_path),
        "config": _record(source_config),
        "scientific_source": {"root": str(source_root.resolve()), "git_commit": completion.SCIENTIFIC_COMMIT},
        "dispatcher_source": {"root": str(dispatcher_root.resolve()), "git_commit": completion.DISPATCHER_COMMIT},
        "resource_audit": {"path": str(resource_path.resolve()), "sha256": _sha(resource_path)},
        "compute_equivalence": {"path": str(equivalence_path.resolve()), "sha256": _sha(equivalence_path)},
        "memory_budget": completion.MEMORY_BUDGET,
        "gpu_admission": gpu,
        "allowed_stages": list(gpu_stage.STAGES),
        "test_used": False,
    }
    admission_path = _write_json(audit_root / "formal_gpu_admission_01.json", admission)
    admission_sha = _sha(admission_path)
    resource_record = admission["resource_audit"]
    equivalence_record = admission["compute_equivalence"]
    manifest_record = _record(manifest_path)
    runtime_record = _record(runtime_path)
    source_record = _record(source_config)
    gpu_receipts = {}

    baseline_output = run_root / "baseline_validation"
    baseline_output.mkdir()
    baseline_metrics = _write_json(baseline_output / "metrics.json", {
        "metrics": {"queries": 19_423, "top1": 0.1, "top5": 0.2, "top10": 0.3, "top20": 0.4, "mrr": 0.2},
        "index_sha256": _sha(index_path),
        "checkpoint_sha256": _sha(checkpoint_parent),
    })
    baseline_snapshot = baseline_output / "baseline_epoch000.pt"
    baseline_snapshot.write_bytes(b"synthetic saved baseline score snapshot")

    def make_stage(phase, root_receipt, baseline_receipt=None):
        stage_dir = run_root / "stage_dispatch"
        stage_dir.mkdir(exist_ok=True)
        command = next(row["command"] for row in manifest["stages"] if row["name"] == phase)
        command_sha = gpu_stage._sha256_argv(command)
        started_path = stage_dir / f"{phase}.started.json"
        started = {
            "stage": phase, "state": "waiting_for_gpu", "run_root": str(run_root.resolve()),
            "stage_command": command, "stage_command_sha256": command_sha,
            "manifest": manifest_record, "runtime_config": runtime_record, "source_config": source_record,
            "scientific_source": admission["scientific_source"],
            "dispatcher_source": admission["dispatcher_source"],
            "admission": {"path": str(admission_path.resolve()), "sha256": admission_sha},
            "resource_audit": resource_record, "compute_equivalence": equivalence_record,
            "baseline_receipt": baseline_receipt,
        }
        _write_json(started_path, started)
        stage_output = run_root / ("baseline_validation" if phase == "baseline_validation" else "alignment42_topk256")
        if phase == "alignment42":
            stage_output.mkdir()
        root_receipt, stage_guard, guard_path = _make_guard(audit_root, phase, gpu)
        root_receipt.update({
            "state": "fresh_baseline_dispatched_not_completed" if phase == "baseline_validation"
            else "formal_alignment_dispatched_not_completed",
            "source_commit": completion.DISPATCHER_COMMIT,
            "scientific_source_commit": completion.SCIENTIFIC_COMMIT,
            "admission": str(admission_path.resolve()),
            "stage_dispatch": str((stage_dir / f"{phase}.json").resolve()),
            "formal_training_started": False if phase == "baseline_validation" else None,
            "test_used": False if phase == "alignment42" else None,
        })
        root_receipt.pop("formal_training_started", None) if phase != "baseline_validation" else None
        root_receipt.pop("test_used", None) if phase != "alignment42" else None
        stage = {
            "schema": gpu_stage.RUNTIME_SCHEMA,
            "stage": phase,
            "state": "guard_completed",
            "run_root": str(run_root.resolve()),
            "stage_output": str(stage_output.resolve()),
            "stage_output_present": True,
            "stage_audit": "pending_root_scientific_audit",
            "test_used": False,
            "logical_device": "cuda:0",
            "original_planned_physical_index": 0,
            "stage_command_sha256": command_sha,
            "manifest": manifest_record,
            "runtime_config": runtime_record,
            "source_config": source_record,
            "scientific_source": admission["scientific_source"],
            "dispatcher_source": admission["dispatcher_source"],
            "admission": stage_guard["admission"],
            "resource_audit": resource_record,
            "compute_equivalence": equivalence_record,
            "baseline_receipt": baseline_receipt,
            "cpu_import_receipts": cpu_records,
            **stage_guard,
        }
        stage_path = stage_dir / f"{phase}.json"
        _write_json(stage_path, stage)
        root_receipt["guard_output_dir"] = str(Path(root_receipt["guard_output_dir"]).resolve())
        root_receipt["runtime_root"] = str(Path(root_receipt["runtime_root"]).resolve())
        if phase == "baseline_validation":
            root_receipt["metrics"] = str(baseline_metrics.resolve())
        else:
            root_receipt["selection"] = str((run_root / "alignment42_topk256" / "alignment_selection.json").resolve())
        root_path = audit_root / ("formal_baseline_dispatch_01.json" if phase == "baseline_validation"
                                  else "formal_alignment_dispatch_01.json")
        _write_json(root_path, root_receipt)
        gpu_receipts[phase] = {"started": started_path, "stage": stage_path, "guard": guard_path}
        return root_receipt, stage_path

    root_baseline, baseline_stage_path = make_stage("baseline_validation", {}, None)
    baseline_report = {
        "schema": "a35-fresh-parent-scientific-audit-v1",
        "state": "verified",
        "protocol": PROTOCOL,
        "split": "val",
        "seed": 42,
        "runtime_config_sha256": runtime_sha,
        "test_used": False,
        "metrics": {"queries": 19_423},
        "checks": {key: True for key in completion.BASELINE_CHECKS},
        "evidence": {
            str(baseline_metrics): _sha(baseline_metrics),
            str(baseline_snapshot): _sha(baseline_snapshot),
            str(baseline_stage_path): _sha(baseline_stage_path),
            str(index_path): _sha(index_path),
            str(completion.A12_SELECTION_PATH): completion.A12_SELECTION_SHA256,
        },
    }
    baseline_audit_path = _write_json(audit_root / "baseline_scientific_audit_02.json", baseline_report)
    baseline_receipt = {
        "schema": gpu_stage.BASELINE_SCHEMA,
        "state": "verified",
        "run_root": str(run_root.resolve()),
        "manifest_sha256": manifest_sha,
        "config_sha256": _sha(source_config),
        "scientific_source_commit": completion.SCIENTIFIC_COMMIT,
        "stage": "baseline_validation",
        "baseline_checkpoint_sha256": _sha(checkpoint_parent),
        "validation_index_sha256": _sha(index_path),
        "output_record": {"path": str(baseline_metrics.resolve()), "sha256": _sha(baseline_metrics)},
        "audit_record": {"path": str(baseline_audit_path.resolve()), "sha256": _sha(baseline_audit_path)},
    }
    assert set(baseline_receipt) == gpu_stage.BASELINE_FIELDS
    baseline_receipt_path = _write_json(audit_root / "baseline_validation_audit_receipt_01.json", baseline_receipt)
    alignment_baseline_record = _record(baseline_receipt_path)
    make_stage("alignment42", {}, alignment_baseline_record)

    selected_checkpoint = _write_json(run_root / "alignment42_topk256" / "best_model_stage2.pth", {"weight": 1})
    selection_path = _write_json(run_root / "alignment42_topk256" / "alignment_selection.json", {
        "checkpoint_sha256": _sha(selected_checkpoint),
        "candidate_training_input": {"path": str(candidate_path.resolve()), "sha256": _sha(candidate_path)},
        "stages": {"stage2": {"best_epoch": 1}},
    })

    # The parent selection resides at a fixed external production path. Its
    # fixed SHA is checked; synthetic tests do not read or load that checkpoint.
    real_sha256_file = completion.sha256_file

    def synthetic_sha256_file(path):
        if Path(path) == completion.A12_SELECTION_PATH:
            return completion.A12_SELECTION_SHA256
        return real_sha256_file(path)

    monkeypatch.setattr(completion, "sha256_file", synthetic_sha256_file)
    monkeypatch.setattr(gpu_stage, "_verify_imported_input_contents", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        completion,
        "_verify_git_worktree",
        lambda root, commit, _label: {"root": str(Path(root)), "git_commit": commit, "clean": True},
    )
    fake_report = {
        "run": str(run_root.resolve()),
        "source_commit": completion.SCIENTIFIC_COMMIT,
        "state": "complete_validation_audit",
        "full_epoch_counts": {"train": 194_119, "val": 19_423},
        "selected_epoch": 1,
        "selected_metrics": {"top1": 0.1},
        "validation_graph_cache": None,
        "candidate_training": {"state": "verified_synthetic"},
        "artifact_sha256": {
            str(selection_path.resolve()): _sha(selection_path),
            str(selected_checkpoint.resolve()): _sha(selected_checkpoint),
            str(candidate_path.resolve()): _sha(candidate_path),
        },
        "test_evaluated_by_this_audit": False,
    }
    seen = {}

    def fake_core(run, *, derived_status_view=None, recovery_evidence_path=None):
        seen["run"] = Path(run).resolve()
        seen["status_view"] = copy.deepcopy(derived_status_view)
        seen["recovery_evidence_path"] = recovery_evidence_path
        return copy.deepcopy(fake_report)

    monkeypatch.setattr(optimization_audit, "_audit_optimization_run_core", fake_core)
    return {
        "run_root": run_root,
        "audit_root": audit_root,
        "manifest": manifest,
        "seen": seen,
        "fake_report": fake_report,
        "stage_paths": {phase: values["stage"] for phase, values in gpu_receipts.items()},
        "checkpoint_path": selected_checkpoint,
        "selection_path": selection_path,
    }


def test_a35_completion_uses_receipts_without_writing_status_and_binds_all_core_inputs(synthetic_a35):
    fixture = synthetic_a35
    report = completion.audit_a35_completion(fixture["run_root"], fixture["audit_root"])

    assert not (fixture["run_root"] / "status.json").exists()
    assert fixture["seen"]["recovery_evidence_path"] is None
    assert [stage["name"] for stage in fixture["seen"]["status_view"]["stages"]] == [
        "import_v15", "import_validation", "baseline_validation", "alignment42",
    ]
    assert report["completion_evidence"]["execution_mode"] == "a35_single_stage_dispatch"
    assert report["completion_evidence"]["source_commits"] == {
        "scientific": completion.SCIENTIFIC_COMMIT,
        "dispatcher": completion.DISPATCHER_COMMIT,
    }
    assert report["completion_evidence"]["gpu_binding"]["physical_index"] == 1
    assert report["completion_evidence"]["gpu_binding"]["logical_device"] == "cuda:0"
    assert report["completion_evidence"]["bindings"]["selected_checkpoint"]["selected_epoch"] == 1
    assert str(fixture["run_root"] / "status.json") not in report["artifact_sha256"]
    assert report["test_evaluated_by_this_audit"] is False


def test_a35_completion_rejects_missing_alignment_guard_receipt(synthetic_a35):
    fixture = synthetic_a35
    stage_path = fixture["stage_paths"]["alignment42"]
    stage = json.loads(stage_path.read_text())
    stage.pop("guard_receipt")
    _write_json(stage_path, stage)

    with pytest.raises(ValueError, match="guard terminal receipt"):
        completion.audit_a35_completion(fixture["run_root"], fixture["audit_root"])


@pytest.mark.parametrize("registration_count", [0, True])
def test_alignment_guard_rejects_missing_or_invalid_cumulative_registrations(
    synthetic_a35, registration_count,
):
    fixture = synthetic_a35
    stage_path = fixture["stage_paths"]["alignment42"]
    stage = json.loads(stage_path.read_text())
    guard_path = Path(stage["guard_receipt"]["path"])
    guard = json.loads(guard_path.read_text())
    guard["worker_registration_count"] = registration_count
    _write_json(guard_path, guard)
    stage["guard_receipt"]["sha256"] = _sha(guard_path)
    _write_json(stage_path, stage)

    with pytest.raises(ValueError, match="four-child memory budget"):
        completion.audit_a35_completion(fixture["run_root"], fixture["audit_root"])


def test_alignment_guard_rejects_a_budget_above_four_concurrent_children(synthetic_a35):
    fixture = synthetic_a35
    stage_path = fixture["stage_paths"]["alignment42"]
    stage = json.loads(stage_path.read_text())
    guard_path = Path(stage["guard_receipt"]["path"])
    guard = json.loads(guard_path.read_text())
    guard["budget"]["max_owned_children"] = 5
    _write_json(guard_path, guard)
    stage["guard_receipt"]["sha256"] = _sha(guard_path)
    _write_json(stage_path, stage)

    with pytest.raises(ValueError, match="four-child memory budget"):
        completion.audit_a35_completion(fixture["run_root"], fixture["audit_root"])


def test_a35_completion_rejects_split_gpu_or_uuid_mismatch(synthetic_a35):
    fixture = synthetic_a35
    stage_path = fixture["stage_paths"]["alignment42"]
    stage = json.loads(stage_path.read_text())
    stage["admission"]["gpu_uuid"] = "GPU-00000000-0000-0000-0000-000000000000"
    _write_json(stage_path, stage)

    with pytest.raises(ValueError, match="different physical GPU/UUID"):
        completion.audit_a35_completion(fixture["run_root"], fixture["audit_root"])


def test_a35_core_report_requires_full_counts_and_audited_selected_checkpoint(synthetic_a35):
    fixture = synthetic_a35
    selection = json.loads(fixture["selection_path"].read_text())
    selection_path = fixture["selection_path"]
    checkpoint_path = fixture["checkpoint_path"]
    candidate_path = fixture["run_root"] / "candidate_training_input.json"
    report = copy.deepcopy(fixture["fake_report"])
    report["full_epoch_counts"] = {"train": 194_118, "val": 19_423}
    with pytest.raises(ValueError, match="scientific completion audit"):
        completion._validate_core_report(fixture["run_root"], report, selection, selection_path,
                                         checkpoint_path, candidate_path, _sha(candidate_path))

    report = copy.deepcopy(fixture["fake_report"])
    report["artifact_sha256"].pop(str(checkpoint_path.resolve()))
    with pytest.raises(ValueError, match="selected checkpoint/selection/candidate"):
        completion._validate_core_report(fixture["run_root"], report, selection, selection_path,
                                         checkpoint_path, candidate_path, _sha(candidate_path))


def test_a35_core_report_rejects_a_missing_selected_checkpoint_file(synthetic_a35):
    fixture = synthetic_a35
    selection = json.loads(fixture["selection_path"].read_text())
    fixture["checkpoint_path"].unlink()
    with pytest.raises(ValueError, match="selected alignment checkpoint is missing"):
        completion._validate_core_report(
            fixture["run_root"], fixture["fake_report"], selection, fixture["selection_path"],
            fixture["checkpoint_path"], fixture["run_root"] / "candidate_training_input.json",
            _sha(fixture["run_root"] / "candidate_training_input.json"),
        )


def test_core_uses_only_the_in_memory_status_view_for_a35_dispatch(tmp_path, monkeypatch):
    run_root = tmp_path / "derived_status_run"
    run_root.mkdir()
    manifest_path = _write_json(run_root / "inputs_and_commands.json", {})
    status_view = {
        "state": "complete",
        "stages": [
            {"name": "import_v15", "state": "complete"},
            {"name": "import_validation", "state": "complete"},
            {"name": "baseline_validation", "state": "complete"},
            {"name": "alignment42", "state": "complete"},
        ],
    }
    fingerprinted = []

    def track_hash(path):
        fingerprinted.append(Path(path).resolve())
        return _sha(Path(path))

    class CoreReachedBeyondManifest(Exception):
        pass

    def stop_at_version(_name):
        raise CoreReachedBeyondManifest

    monkeypatch.setattr(optimization_audit, "sha256_file", track_hash)
    monkeypatch.setattr(optimization_audit, "version", stop_at_version)
    with pytest.raises(CoreReachedBeyondManifest):
        optimization_audit._audit_optimization_run_core(
            run_root, derived_status_view=status_view,
        )

    assert manifest_path.resolve() in fingerprinted
    assert (run_root / "status.json").resolve() not in fingerprinted
    assert not (run_root / "status.json").exists()


def test_core_rejects_recovery_evidence_with_an_a35_derived_view(tmp_path):
    with pytest.raises(ValueError, match="cannot be combined"):
        optimization_audit._audit_optimization_run_core(
            tmp_path, recovery_evidence_path=tmp_path / "recovery.json", derived_status_view={},
        )


def test_git_worktree_verification_requires_expected_clean_commit(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    import subprocess

    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Synthetic Test"], check=True)
    (root / "source.py").write_text("VALUE = 1\n")
    subprocess.run(["git", "-C", str(root), "add", "source.py"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "synthetic"], check=True)
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
    ).stdout.strip()

    assert completion._verify_git_worktree(root, commit, "synthetic") == {
        "root": str(root), "git_commit": commit, "clean": True,
    }
    with pytest.raises(ValueError, match="expected clean commit"):
        completion._verify_git_worktree(root, "0" * 40, "synthetic")
    (root / "untracked.py").write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="expected clean commit"):
        completion._verify_git_worktree(root, commit, "synthetic")


def test_completion_report_writer_refuses_run_root_and_existing_paths(tmp_path):
    run_root = tmp_path / "run"
    audit_root = tmp_path / "audit"
    run_root.mkdir()
    audit_root.mkdir()

    with pytest.raises(ValueError, match="outside the completed run"):
        completion.write_a35_completion_report(
            {"state": "synthetic"}, run_root / "report.json", run_root=run_root,
        )
    output_path = audit_root / "report.json"
    assert completion.write_a35_completion_report(
        {"state": "synthetic"}, output_path, run_root=run_root,
    ) == output_path
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        completion.write_a35_completion_report(
            {"state": "synthetic"}, output_path, run_root=run_root,
        )
