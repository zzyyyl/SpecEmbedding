from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from SpecEmbedding.utils.a35_gpu_stage import (
    MIB,
    StageDispatchError,
    StageRequest,
    _guard_commands,
    _resolve_gpu_transport,
    _sha256_argv,
    _stat_fingerprint,
    _validate_baseline_receipt,
    _validate_budget,
    _validate_compute_equivalence,
    _validate_gpu_admission,
    _validate_guard_terminal,
    _validate_resource_audit,
    _verify_imported_input_contents,
    _verify_live,
    run_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def _record(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _json_record(path: Path) -> dict[str, object]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _resource_gpu_fixture(tmp_path: Path):
    audit_path = tmp_path / "run" / "resource_audit.json"
    phase_root = audit_path.parent / "phases"
    phase_root.mkdir(parents=True)
    admission = {
        "physical_index": 1,
        "gpu_uuid": "GPU-22345678-1234-1234-1234-123456789abc",
        "min_free_mib": 24000,
        "max_utilization": 100,
        "poll_seconds": 30,
        "hold_seconds": 120,
    }
    phase_receipts = {}
    aggregate_receipts = {}
    for offset, phase in enumerate(("measure", "full-validation")):
        pid = 8200 + offset
        starttime = 9900 + offset
        cli_sha = ("a" if offset == 0 else "b") * 64
        binding_path = tmp_path / "run" / "guard" / phase / "gpu_binding.json"
        _write_json(binding_path, {
            "schema": "a35-gpu-binding-v1",
            "phase": phase,
            "pid": pid,
            "starttime": starttime,
            "resource_cli_sha256": cli_sha,
            "physical_index": admission["physical_index"],
            "physical_uuid": admission["gpu_uuid"],
            "logical_device": "cuda:0",
            "min_free_mib": admission["min_free_mib"],
            "max_utilization": admission["max_utilization"],
            "poll_seconds": admission["poll_seconds"],
            "hold_seconds": admission["hold_seconds"],
            "final_memory_free_mib": 24500,
            "final_utilization_gpu_pct": 2,
        })
        binding_record = _json_record(binding_path)
        stage_report_path = phase_root / f"{phase}.json"
        _write_json(stage_report_path, {
            "state": "complete",
            "phase": phase,
            "payload_command_sha256": cli_sha,
            "guard_context": {"pid": pid, "starttime": starttime},
            "gpu_binding": binding_record,
        })
        phase_receipts[phase] = {"stage": _json_record(stage_report_path)}
        aggregate_receipts["measure_receipt" if phase == "measure" else "full_validation_receipt"] = binding_record

    audit = {
        "schema": "a35-ce-resource-probe-v1",
        "state": "complete_resource_only_audit",
        "resource_acceptance": "passed_resource_only",
        "missing_or_unsealed_phases": [],
        "missing_external_deadline_receipts": [],
        "pending_reasons": [],
        "checks": {"all_three_phases": True, "guard_receipts": True, "gpu_binding": True},
        "scope": {
            "resource_only": True,
            "formal_training": False,
            "test_payload_loaded": False,
            "test_evaluated": False,
            "metrics_used_for_selection": False,
            "formal_checkpoint_written": False,
            "checkpoint_promotable": False,
        },
        "phase_receipts": phase_receipts,
        "gpu_binding": {
            "state": "verified_same_physical_gpu",
            "physical_index": admission["physical_index"],
            "gpu_uuid": admission["gpu_uuid"],
            "logical_device": "cuda:0",
            "min_free_mib": admission["min_free_mib"],
            **aggregate_receipts,
        },
    }
    _write_json(audit_path, audit)
    return audit_path, audit, admission


def _imported_inputs_fixture(tmp_path: Path):
    run_root = tmp_path / "run"
    data_root = run_root / "data" / "MassSpecGym"
    data_root.mkdir(parents=True)
    split_outputs = {}
    for name, payload in (("train.pkl", b"tiny train"), ("val.pkl", b"tiny val"), ("test.pkl", b"tiny test")):
        split_path = data_root / name
        split_path.write_bytes(payload)
        split_outputs[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
    target_audit = {"split_counts": {"train": 1, "val": 1, "test": 1}}
    dataset_manifest = data_root / "dataset_manifest.json"
    dataset_manifest_sha = _write_json(dataset_manifest, {"outputs": split_outputs, "target_audit": target_audit})

    source_index = tmp_path / "prepared" / "mass_val_topk256.pt"
    source_index.parent.mkdir()
    source_index.write_bytes(b"tiny validation index")
    validation_sha = hashlib.sha256(source_index.read_bytes()).hexdigest()
    validation_receipt = {
        "sha256": validation_sha,
        "protocol": "v1.5_mass_topk256",
        "dataset_manifest_sha256": dataset_manifest_sha,
        "queries": 1,
        "molecules": 1,
        "graph_rejections": 0,
        "positive_queries": 1,
        "multi_positive_queries": 0,
    }
    source_sidecar = source_index.with_suffix(".json")
    validation_receipt_sha = _write_json(source_sidecar, validation_receipt)
    prepared_validation = {
        "path": str(source_index),
        "receipt_sha256": validation_receipt_sha,
        **validation_receipt,
    }
    validation_path = run_root / "validation" / "mass_val_topk256.pt"
    validation_path.parent.mkdir(parents=True)
    validation_path.write_bytes(source_index.read_bytes())
    validation_sidecar_path = validation_path.with_suffix(".json")
    validation_sidecar_path.write_bytes(source_sidecar.read_bytes())

    candidate = {"schema_version": 1, "state": "verified_training_candidates", "settings": {"enabled": True}}
    candidate_path = run_root / "candidate_training_input.json"
    candidate_sha = _write_json(candidate_path, candidate)
    baseline_checkpoint = tmp_path / "baseline.pth"
    baseline_checkpoint.write_bytes(b"tiny baseline checkpoint")

    receipts = {}
    for phase, result in (
        ("import_v15", {"target_audit": target_audit}),
        ("import_validation", {
            "imported_validation": {**prepared_validation, "path": str(validation_path)},
            "audit": validation_receipt,
        }),
    ):
        receipt_path = run_root / "cpu_leaf_receipts" / f"{phase}.json"
        digest = _write_json(receipt_path, {
            "state": "complete",
            "phase": phase,
            "result": result,
        })
        receipts[phase] = (receipt_path, digest)

    manifest = {
        "prepared_input": {"directory": str(tmp_path / "prepared-data"), "manifest_sha256": dataset_manifest_sha},
        "prepared_validation": prepared_validation,
        "candidate_training_input": candidate,
        "inputs": {
            "baseline_checkpoint": {
                "path": str(baseline_checkpoint),
                "sha256": hashlib.sha256(baseline_checkpoint.read_bytes()).hexdigest(),
            },
            "prepared_validation_index": {"path": str(source_index), "sha256": validation_sha},
            "prepared_validation_receipt": {"path": str(source_sidecar), "sha256": validation_receipt_sha},
        },
    }
    manifest_path = run_root / "inputs_and_commands.json"
    manifest_sha = _write_json(manifest_path, manifest)
    _write_json(run_root / "formal_cpu_input_import_receipt.json", {
        "schema_version": 1,
        "state": "complete_cpu_input_import_no_training",
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "stage_receipts": {
            phase: {"path": str(path), "sha256": digest}
            for phase, (path, digest) in receipts.items()
        },
        "artifacts": {
            "candidate_training_input": {
                "path": str(candidate_path),
                "semantic_manifest_match": True,
                "sha256": candidate_sha,
            },
        },
    })
    return run_root, manifest, receipts, manifest_path, manifest_sha


def _budget() -> dict:
    return {
        "main_as_bytes": 2 * 1024 * MIB,
        "main_data_bytes": MIB,
        "task_rss_stop_bytes": 1536 * MIB,
        "min_host_available_bytes": MIB,
        "max_owned_children": 0,
        "worker_data_bytes": None,
    }


def test_memory_budget_and_gpu_thresholds_require_complete_explicit_values():
    assert _validate_budget(_budget()) == _budget()
    with pytest.raises(StageDispatchError, match="fields are incomplete"):
        _validate_budget({key: value for key, value in _budget().items() if key != "main_as_bytes"})
    bad = {**_budget(), "main_data_bytes": MIB + 1}
    with pytest.raises(StageDispatchError, match="whole MiB"):
        _validate_budget(bad)

    settings = {
        "physical_index": 0,
        "gpu_uuid": "GPU-12345678-1234-1234-1234-123456789abc",
        "min_free_mib": 16000,
        "max_utilization": 100,
        "poll_seconds": 30,
        "hold_seconds": 120,
    }
    assert _validate_gpu_admission(settings) == settings
    gpu1_settings = {**settings, "physical_index": 1}
    assert _validate_gpu_admission(gpu1_settings) == gpu1_settings
    with pytest.raises(StageDispatchError, match="thresholds are incomplete"):
        _validate_gpu_admission({key: value for key, value in settings.items() if key != "min_free_mib"})
    with pytest.raises(StageDispatchError, match="physical GPU 0 or 1"):
        _validate_gpu_admission({**settings, "physical_index": 2})


def test_gpu_transport_pins_selected_physical_index_to_admitted_uuid():
    gpu1_uuid = "GPU-22345678-1234-1234-1234-123456789abc"
    admission = {"physical_index": 1, "gpu_uuid": gpu1_uuid}
    assert _resolve_gpu_transport(lambda: {0: "GPU-12345678-1234-1234-1234-123456789abc", 1: gpu1_uuid},
                                  admission) == (1, gpu1_uuid, {"1": gpu1_uuid})
    with pytest.raises(StageDispatchError, match="Physical GPU 1 no longer matches"):
        _resolve_gpu_transport(lambda: {0: "GPU-12345678-1234-1234-1234-123456789abc", 1: "GPU-wrong"},
                               admission)


def test_resource_audit_and_compute_equivalence_are_hash_bound_and_fail_closed(tmp_path: Path):
    resource, value, gpu_admission = _resource_gpu_fixture(tmp_path)
    path, digest, value = _validate_resource_audit(_record(resource), gpu_admission)
    assert path == resource and digest == _record(resource)["sha256"]
    assert value["resource_acceptance"] == "passed_resource_only"

    equivalence = tmp_path / "compute_equivalence.json"
    _write_json(equivalence, {"state": "verified", "source_comparison": "synthetic fixture"})
    assert _validate_compute_equivalence(_record(equivalence))[2]["state"] == "verified"

    value["checks"]["guard_receipts"] = False
    _write_json(resource, value)
    with pytest.raises(StageDispatchError, match="checks are incomplete or false"):
        _validate_resource_audit(_record(resource), gpu_admission)
    with pytest.raises(StageDispatchError, match="SHA-256 changed"):
        _validate_compute_equivalence({"path": str(equivalence), "sha256": "0" * 64})


def test_resource_audit_rejects_gpu_identity_mismatch_and_bad_receipt_sha(tmp_path: Path):
    resource, audit, gpu_admission = _resource_gpu_fixture(tmp_path)
    audit["gpu_binding"]["physical_index"] = 0
    _write_json(resource, audit)
    with pytest.raises(StageDispatchError, match="GPU binding differs from root GPU admission"):
        _validate_resource_audit(_record(resource), gpu_admission)

    resource, audit, gpu_admission = _resource_gpu_fixture(tmp_path / "sha")
    audit["gpu_binding"]["measure_receipt"]["sha256"] = "0" * 64
    _write_json(resource, audit)
    with pytest.raises(StageDispatchError, match="GPU binding receipt SHA-256 changed"):
        _validate_resource_audit(_record(resource), gpu_admission)


def test_verify_live_rechecks_nested_resource_gpu_receipt_content(tmp_path: Path):
    resource, _, gpu_admission = _resource_gpu_fixture(tmp_path)
    equivalence = tmp_path / "compute_equivalence.json"
    _write_json(equivalence, {"state": "verified"})
    manifest = tmp_path / "inputs_and_commands.json"
    source_config = tmp_path / "params.yaml"
    runtime_config = tmp_path / "runtime_params.yaml"
    admission_path = tmp_path / "admission.json"
    for path, payload in (
        (manifest, b"manifest\n"),
        (source_config, b"source\n"),
        (runtime_config, b"runtime\n"),
        (admission_path, b"admission\n"),
    ):
        path.write_bytes(payload)
    scientific_root = tmp_path / "scientific"
    dispatcher_root = tmp_path / "dispatcher"
    scientific_root.mkdir()
    dispatcher_root.mkdir()
    binding = SimpleNamespace(
        request=SimpleNamespace(manifest_path=manifest, admission_path=admission_path),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        source_config_path=source_config,
        source_config_sha256=hashlib.sha256(source_config.read_bytes()).hexdigest(),
        runtime_config_path=runtime_config,
        runtime_config_sha256=hashlib.sha256(runtime_config.read_bytes()).hexdigest(),
        admission_sha256=hashlib.sha256(admission_path.read_bytes()).hexdigest(),
        scientific_root=scientific_root,
        manifest={"git_commit": "f" * 40},
        dispatcher_root=dispatcher_root,
        dispatcher_commit="e" * 40,
        cpu_receipts={},
        admission={
            "resource_audit": _record(resource),
            "compute_equivalence": _record(equivalence),
            "gpu_admission": gpu_admission,
        },
        baseline_receipt=None,
        input_stats={},
    )
    def git_identity(root: Path) -> tuple[str, bool]:
        return ("f" * 40 if root == scientific_root else "e" * 40, True)

    _verify_live(binding, before_start=False, git_identity=git_identity)

    receipt = tmp_path / "run" / "guard" / "measure" / "gpu_binding.json"
    original = receipt.read_bytes()
    tampered = original.replace(b'"physical_index": 1', b'"physical_index": 0')
    assert len(tampered) == len(original) and tampered != original
    receipt.write_bytes(tampered)
    with pytest.raises(StageDispatchError, match="GPU binding receipt SHA-256 changed"):
        _verify_live(binding, before_start=False, git_identity=git_identity)


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("dataset_manifest", "Imported dataset manifest content"),
        ("train", "Imported split train.pkl content"),
        ("validation_index", "Imported validation index content"),
        ("validation_sidecar", "Imported validation sidecar content"),
        ("candidate_training_input", "candidate_training_input.json semantics"),
        ("baseline_checkpoint", "Baseline checkpoint content"),
    ],
)
def test_imported_content_hashes_reject_same_stat_replacements(tmp_path: Path, target: str, message: str):
    run_root, manifest, receipts, manifest_path, manifest_sha = _imported_inputs_fixture(tmp_path)
    paths = {
        "dataset_manifest": run_root / "data" / "MassSpecGym" / "dataset_manifest.json",
        "train": run_root / "data" / "MassSpecGym" / "train.pkl",
        "validation_index": run_root / "validation" / "mass_val_topk256.pt",
        "validation_sidecar": run_root / "validation" / "mass_val_topk256.json",
        "candidate_training_input": run_root / "candidate_training_input.json",
        "baseline_checkpoint": Path(manifest["inputs"]["baseline_checkpoint"]["path"]),
    }
    path = paths[target]
    before = _stat_fingerprint(path)
    original = path.read_bytes()
    if target == "candidate_training_input":
        tampered = original.replace(b"verified_training_candidates", b"modified_training_candidates")
        assert len(tampered) == len(original)
    else:
        tampered = bytes([original[0] ^ 1]) + original[1:]
    path.write_bytes(tampered)
    os.utime(path, ns=(path.stat().st_atime_ns, before[3]))
    assert _stat_fingerprint(path) == before

    with pytest.raises(StageDispatchError, match=message):
        _verify_imported_input_contents(run_root, manifest, receipts, manifest_path, manifest_sha)


@pytest.mark.parametrize(
    ("record_path", "field", "value", "message"),
    [
        ("manifest", "sha256", "0" * 64, "bound to another manifest"),
        ("stage_receipts.import_v15", "sha256", "0" * 64, "does not bind the import_v15 receipt"),
        ("artifacts.candidate_training_input", "sha256", "0" * 64,
         "does not bind the candidate input bytes/semantics"),
        ("artifacts.candidate_training_input", "semantic_manifest_match", False,
         "does not bind the candidate input bytes/semantics"),
    ],
)
def test_formal_cpu_import_receipt_binds_actual_leaf_and_candidate_records(
    tmp_path: Path, record_path: str, field: str, value, message: str,
):
    run_root, manifest, receipts, manifest_path, manifest_sha = _imported_inputs_fixture(tmp_path)
    receipt_path = run_root / "formal_cpu_input_import_receipt.json"
    completion = json.loads(receipt_path.read_text(encoding="utf-8"))
    target = completion
    for component in record_path.split("."):
        target = target[component]
    target[field] = value
    _write_json(receipt_path, completion)

    with pytest.raises(StageDispatchError, match=message):
        _verify_imported_input_contents(run_root, manifest, receipts, manifest_path, manifest_sha)


def test_baseline_dependency_requires_external_receipt_and_exact_metrics_binding(tmp_path: Path):
    run_root = tmp_path / "run"
    (run_root / "baseline_validation").mkdir(parents=True)
    metrics = run_root / "baseline_validation" / "metrics.json"
    metrics.write_text('{"metrics":"synthetic"}\n', encoding="utf-8")
    audit = tmp_path / "baseline-audit.json"
    audit.write_text('{"state":"verified"}\n', encoding="utf-8")
    manifest_sha, config_sha = "1" * 64, "2" * 64
    checkpoint_sha, validation_sha = "3" * 64, "4" * 64
    receipt = {
        "schema": "a35-baseline-validation-audit-v1",
        "state": "verified",
        "run_root": str(run_root),
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "scientific_source_commit": "c2a4371bdc90df056b00ebbf929dba95ffe119e5",
        "stage": "baseline_validation",
        "baseline_checkpoint_sha256": checkpoint_sha,
        "validation_index_sha256": validation_sha,
        "output_record": _record(metrics),
        "audit_record": _record(audit),
    }
    receipt_path = tmp_path / "root-baseline-receipt.json"
    receipt_sha = _write_json(receipt_path, receipt)
    request = StageRequest(
        stage="alignment42", manifest_path=run_root / "inputs_and_commands.json",
        admission_path=tmp_path / "admission.json", admission_sha256="5" * 64,
        storage_root=tmp_path, runtime_root=tmp_path,
        guard_output_dir=tmp_path / "guard", baseline_receipt_path=receipt_path,
        baseline_receipt_sha256=receipt_sha,
    )
    manifest = {
        "git_commit": "c2a4371bdc90df056b00ebbf929dba95ffe119e5",
        "inputs": {
            "baseline_checkpoint": {"path": str(tmp_path / "baseline.pth"), "sha256": checkpoint_sha},
            "prepared_validation_index": {"path": str(tmp_path / "validation.pt"), "sha256": validation_sha},
        },
    }
    loaded, digest, records = _validate_baseline_receipt(
        request, run_root, manifest_sha, config_sha, manifest, run_root / "baseline_validation",
    )
    assert loaded["state"] == "verified" and digest == receipt_sha
    assert records["output_record"]["path"] == str(metrics)
    with pytest.raises(StageDispatchError, match="external binding"):
        _validate_baseline_receipt(
            StageRequest(**{**request.__dict__, "baseline_receipt_sha256": "0" * 64}),
            run_root, manifest_sha, config_sha, manifest, run_root / "baseline_validation",
        )


def test_guard_command_preserves_manifest_argv_and_registered_mib_values(tmp_path: Path):
    memory = _budget()
    command = ("/opt/python", "/fixed/source/train_align.py", "--device", "cuda:0")
    binding = SimpleNamespace(
        admission={"memory_budget": memory},
        dispatcher_root=tmp_path / "wrapper",
        request=SimpleNamespace(
            storage_root=tmp_path / "storage", runtime_root=tmp_path / "runtime",
            guard_output_dir=tmp_path / "guard",
        ),
        stage_command=command,
    )
    guard, payload, stage = _guard_commands(binding)
    assert payload == [
        sys.executable, str(tmp_path / "wrapper" / "run_with_storage.py"),
        "--storage-root", str(tmp_path / "storage"), "--runtime-root", str(tmp_path / "runtime"),
        "--", *command,
    ]
    assert stage == list(command)
    assert guard[1] == str(tmp_path / "wrapper" / "run_with_memory_budget.py")
    assert guard[-len(payload):] == payload
    assert guard[guard.index("--main-as-mib") + 1] == "2048"
    assert guard[guard.index("--main-data-mib") + 1] == "1"
    assert guard[guard.index("--task-rss-stop-mib") + 1] == "1536"
    assert _sha256_argv(stage) == hashlib.sha256(json.dumps(list(command), separators=(",", ":")).encode()).hexdigest()


def test_guard_receipt_must_prove_exact_supervisor_payload_and_cleanup(tmp_path: Path):
    guard_output = tmp_path / "guard"
    guard_output.mkdir()
    binding = SimpleNamespace(admission={"memory_budget": _budget()})
    payload = [sys.executable, "/fixed/run_with_storage.py", "--", sys.executable, "tiny.py"]
    receipt = {
        "receipt_type": "process_boundary_terminal",
        "terminal_state": "completed",
        "training_completion_claim": False,
        "payload_exit_code": 0,
        "cleanup_verified": True,
        "guards_intact": True,
        "failure_reason": None,
        "supervisor_pid": 101,
        "command_sha256": _sha256_argv(payload),
        "command_executable": payload[0],
        "command_arg_count": len(payload),
        "budget": _budget(),
        "main_identity": {"pid": 202, "starttime": 12345, "ppid": 101, "sid": 202},
    }
    _write_json(guard_output / "receipt.json", receipt)
    checked, digest = _validate_guard_terminal(binding, guard_output, payload, 101, "54321", 0)
    assert checked["main_identity"]["pid"] == 202
    assert digest == _record(guard_output / "receipt.json")["sha256"]
    receipt["cleanup_verified"] = False
    _write_json(guard_output / "receipt.json", receipt)
    with pytest.raises(StageDispatchError, match="exact successful guarded payload"):
        _validate_guard_terminal(binding, guard_output, payload, 101, "54321", 0)


def test_runner_lock_is_nonblocking_and_exclusive(tmp_path: Path):
    from SpecEmbedding.utils.a35_gpu_stage import _lock_run_root

    (tmp_path / ".runner.lock").write_text("", encoding="utf-8")
    fd = _lock_run_root(tmp_path)
    try:
        with pytest.raises(StageDispatchError, match="Cannot acquire"):
            _lock_run_root(tmp_path)
    finally:
        import fcntl
        import os

        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_dispatcher_refuses_missing_runroot_lock_before_any_gpu_or_child(tmp_path: Path):
    manifest_path = tmp_path / "inputs_and_commands.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    request = StageRequest(
        stage="baseline_validation", manifest_path=manifest_path,
        admission_path=tmp_path / "admission.json", admission_sha256="0" * 64,
        storage_root=tmp_path, runtime_root=tmp_path, guard_output_dir=tmp_path / "guard",
    )
    called = []
    with pytest.raises(StageDispatchError, match="regular .runner.lock"):
        run_stage(
            request, dispatcher_root=REPO_ROOT,
            api={"popen_with_claim": lambda *args, **kwargs: called.append((args, kwargs))},
        )
    assert called == []


def _fake_gpu_stage_binding(monkeypatch, tmp_path: Path, inventory: dict[int, str]):
    import SpecEmbedding.utils.a35_gpu_stage as stage_module

    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / ".runner.lock").write_text("", encoding="utf-8")
    manifest_path = run_root / "inputs_and_commands.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    admission_path = tmp_path / "admission.json"
    admission_path.write_text("{}\n", encoding="utf-8")
    storage_root = tmp_path / "storage"
    runtime_root = tmp_path / "runtime"
    storage_root.mkdir()
    runtime_root.mkdir()
    runtime_config = run_root / "runtime_params.yaml"
    runtime_config.write_text("model: synthetic\n", encoding="utf-8")

    gpu0_uuid = "GPU-12345678-1234-1234-1234-123456789abc"
    gpu1_uuid = "GPU-22345678-1234-1234-1234-123456789abc"
    gpu_admission = {
        "physical_index": 1, "gpu_uuid": gpu1_uuid, "min_free_mib": 24000,
        "max_utilization": 100, "poll_seconds": 30, "hold_seconds": 120,
    }
    stage_command = (sys.executable, str(tmp_path / "scientific" / "alignment_validation.py"), "--device", "cuda:0")
    request = StageRequest(
        stage="baseline_validation", manifest_path=manifest_path,
        admission_path=admission_path, admission_sha256="d" * 64,
        storage_root=storage_root, runtime_root=runtime_root,
        guard_output_dir=tmp_path / "guard-output",
    )
    stage_output = run_root / "baseline_validation"
    binding = SimpleNamespace(
        request=request,
        run_root=run_root,
        dispatcher_root=REPO_ROOT,
        dispatcher_commit="e" * 40,
        scientific_root=tmp_path / "scientific",
        manifest_sha256="a" * 64,
        source_config_path=tmp_path / "params.yaml",
        source_config_sha256="b" * 64,
        runtime_config_path=runtime_config,
        runtime_config_sha256="c" * 64,
        admission_sha256="d" * 64,
        admission={"memory_budget": _budget(), "gpu_admission": gpu_admission},
        manifest={"gpu": 0, "device": "cuda:0", "git_commit": "f" * 40},
        stage_command=stage_command,
        stage_command_sha256=_sha256_argv(stage_command),
        stage_output=stage_output,
        stage_output_metrics=None,
        input_stats={},
        cpu_receipts={},
        resource_audit={"path": str(tmp_path / "resource.json"), "sha256": "1" * 64},
        compute_equivalence={"path": str(tmp_path / "equivalence.json"), "sha256": "2" * 64},
        baseline_receipt=None,
        baseline_receipt_sha256=None,
        baseline_records={},
    )
    monkeypatch.setattr(stage_module, "validate_stage_request", lambda *_args, **_kwargs: binding)
    monkeypatch.setattr(stage_module, "_verify_live", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        stage_module, "_validate_guard_terminal",
        lambda *_args, **_kwargs: ({
            "main_identity": {"pid": 8124, "starttime": 1234},
            "terminal_state": "completed", "payload_exit_code": 0,
            "cleanup_verified": True, "guards_intact": True,
        }, "3" * 64),
    )

    class FakeClaim:
        def __init__(self):
            self.path = tmp_path / "claims" / "gpu1.lock"
            self.closed = False
            self.writes = []

        def write(self, payload):
            self.writes.append(dict(payload))

        def release(self, payload):
            self.write(payload)
            self.closed = True

    claim = FakeClaim()

    class FakeProcess:
        pid = 8123

        def wait(self):
            stage_output.mkdir()
            return 0

    process = FakeProcess()
    calls = {"wait": [], "spawn": []}
    gpu_state = {
        "index": 1, "uuid": gpu1_uuid, "memory_free_mib": 24000,
        "utilization_gpu_pct": 0,
    }

    def wait_for_stage(gpus, settings, pinned, claim_root, owner, **kwargs):
        calls["wait"].append({"gpus": list(gpus), "index": settings.physical_index,
                              "pinned": dict(pinned), "min_free_mib": settings.min_free_mib,
                              "owner": dict(owner)})
        kwargs["before_dispatch"]()
        return claim, gpu_state

    def spawn(argv, passed_claim, **kwargs):
        calls["spawn"].append({"argv": list(argv), "claim": passed_claim, "kwargs": kwargs})
        return process

    api = {
        "gpu_inventory": lambda: dict(inventory),
        "wait_for_any_gpu": lambda *_args, **_kwargs: pytest.fail("fake wait adapter should be used"),
        "wait_for_stage_gpu_claim": wait_for_stage,
        "gpu_snapshot": lambda *_args, **_kwargs: (gpu_state, "synthetic"),
        "popen_with_claim": spawn,
        "process_identity": lambda pid: {"pid": pid, "starttime": 9988, "state": "S"},
        "observed_exit_code": lambda _process: 0,
        "settle_controller_failure": lambda *_args, **_kwargs: pytest.fail("success fixture must not clean failure"),
    }
    return request, binding, api, calls, claim, gpu0_uuid, gpu1_uuid


def test_dispatcher_transports_physical_gpu1_as_uuid_mapped_logical_cuda0(monkeypatch, tmp_path: Path):
    gpu0_uuid = "GPU-12345678-1234-1234-1234-123456789abc"
    gpu1_uuid = "GPU-22345678-1234-1234-1234-123456789abc"
    request, binding, api, calls, claim, _gpu0_uuid, _gpu1_uuid = _fake_gpu_stage_binding(
        monkeypatch, tmp_path, {0: gpu0_uuid, 1: gpu1_uuid},
    )
    result = run_stage(
        request, dispatcher_root=REPO_ROOT, api=api,
        memory_available=lambda: 100 * MIB,
    )

    assert calls["wait"][0]["gpus"] == [1]
    assert calls["wait"][0]["index"] == 1
    assert calls["wait"][0]["pinned"] == {"1": gpu1_uuid}
    assert calls["wait"][0]["min_free_mib"] == 24000
    assert calls["spawn"][0]["claim"] is claim
    child_env = calls["spawn"][0]["kwargs"]["env"]
    assert child_env["CUDA_VISIBLE_DEVICES"] == gpu1_uuid
    assert child_env["SPECEMBEDDING_EXPECTED_CUDA_DEVICE"] == "cuda:0"
    assert calls["spawn"][0]["argv"][-len(binding.stage_command):] == list(binding.stage_command)
    assert binding.stage_command[-1] == "cuda:0"
    assert result["original_planned_physical_index"] == 0
    assert result["logical_device"] == "cuda:0"
    assert result["admission"]["gpu_index"] == result["claim"]["gpu_index"] == 1
    assert result["admission"]["gpu_uuid"] == result["claim"]["gpu_uuid"] == gpu1_uuid
    assert claim.writes[-1]["gpu_index"] == 1
    assert claim.writes[-1]["gpu_uuid"] == gpu1_uuid


def test_dispatcher_refuses_uuid_mismatch_for_admitted_physical_gpu1(monkeypatch, tmp_path: Path):
    request, _binding, api, calls, _claim, _gpu0_uuid, _gpu1_uuid = _fake_gpu_stage_binding(
        monkeypatch, tmp_path, {0: "GPU-12345678-1234-1234-1234-123456789abc",
                                1: "GPU-32345678-1234-1234-1234-123456789abc"},
    )
    with pytest.raises(StageDispatchError, match="Physical GPU 1 no longer matches"):
        run_stage(
            request, dispatcher_root=REPO_ROOT, api=api,
            memory_available=lambda: 100 * MIB,
        )
    assert calls["wait"] == []
    assert calls["spawn"] == []


def test_real_tiny_guard_execs_storage_wrapper_in_place_without_data_or_gpu(tmp_path: Path):
    """Exercise the existing memory supervisor and exact storage wrapper on a tiny payload."""
    marker = tmp_path / "payload-ran.json"
    runtime = tmp_path / "runtime"
    storage = tmp_path / "storage"
    storage.mkdir()
    wrapper = REPO_ROOT / "run_with_storage.py"
    payload_code = "import json,sys; open(sys.argv[1], 'w').write(json.dumps({'exec_pid': __import__('os').getpid()}))"
    harness = r"""
import runpy,sys,types
script,storage,runtime,python,code,marker = sys.argv[1:]
package=types.ModuleType('SpecEmbedding'); package.__path__=[]
utils=types.ModuleType('SpecEmbedding.utils'); utils.__path__=[]
config=types.ModuleType('SpecEmbedding.config'); config.config=types.SimpleNamespace()
storage_mod=types.ModuleType('SpecEmbedding.utils.storage')
from pathlib import Path
storage_mod.external_storage_root=lambda value: Path(value).resolve()
storage_mod.storage_environment=lambda root,runtime_root: {
 'SPECEMBEDDING_STORAGE_ROOT':str(root),
 'SPECEMBEDDING_DATA_ROOT':str(root/'data'),
 'SPECEMBEDDING_RUNTIME_ROOT':str(runtime_root),
}
sys.modules.update({'SpecEmbedding':package,'SpecEmbedding.utils':utils,
 'SpecEmbedding.config':config,'SpecEmbedding.utils.storage':storage_mod})
sys.argv=[script,'--storage-root',storage,'--runtime-root',runtime,'--',python,'-c',code,marker]
runpy.run_path(script,run_name='__main__')
"""
    wrapper_command = [sys.executable, "-c", harness, str(wrapper), str(storage), str(runtime),
                       sys.executable, payload_code, str(marker)]
    guard_output = tmp_path / "guard-output"
    request_path = tmp_path / "tiny-guard-request.json"
    request_path.write_text(json.dumps({
        "command": wrapper_command,
        "output_dir": str(guard_output),
        "budget": {
            "main_as_bytes": 2 * 1024 * MIB,
            "main_data_bytes": 1024 * MIB,
            "task_rss_stop_bytes": 1536 * MIB,
            "min_host_available_bytes": MIB,
            "max_owned_children": 0,
            "worker_data_bytes": None,
        },
    }), encoding="utf-8")
    controller_script = tmp_path / "tiny_guard_controller.py"
    controller_script.write_text(r"""
import importlib.util
import json
import sys
from pathlib import Path

module_path = Path(sys.argv[1])
request = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("tiny_task_memory_budget", module_path)
if spec is None or spec.loader is None:
    raise RuntimeError("could not load the existing task memory budget module")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
budget = module.MemoryBudget(**request["budget"])
receipt = module.run_supervised(request["command"], budget, request["output_dir"])
print(json.dumps(receipt, sort_keys=True))
""", encoding="utf-8")
    controller = subprocess.run(
        [sys.executable, "-I", str(controller_script),
         str(REPO_ROOT / "SpecEmbedding" / "utils" / "task_memory_budget.py"), str(request_path)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False,
    )
    assert controller.returncode == 0, (
        f"fresh stdlib guard controller failed: rc={controller.returncode}; "
        f"stdout={controller.stdout[-2000:]!r}; stderr={controller.stderr[-4000:]!r}"
    )
    receipt = json.loads(controller.stdout)
    assert receipt["terminal_state"] == "completed"
    assert receipt["payload_exit_code"] == 0
    assert receipt["cleanup_verified"] is True and receipt["guards_intact"] is True
    assert receipt["supervisor_limits"] == {
        "AS": [256 * MIB, 256 * MIB],
        "DATA": [128 * MIB, 128 * MIB],
    }
    disk_receipt = json.loads((guard_output / "receipt.json").read_text(encoding="utf-8"))
    assert disk_receipt["terminal_state"] == "completed"
    assert disk_receipt["main_identity"] == receipt["main_identity"]
    assert receipt["command_sha256"] == _sha256_argv(wrapper_command)
    assert json.loads(marker.read_text(encoding="utf-8"))["exec_pid"] == receipt["main_identity"]["pid"]
