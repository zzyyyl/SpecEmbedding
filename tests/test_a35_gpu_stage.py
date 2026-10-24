from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from SpecEmbedding.utils.a35_gpu_stage import (
    MIB,
    StageDispatchError,
    StageRequest,
    _guard_commands,
    _sha256_argv,
    _stat_fingerprint,
    _validate_baseline_receipt,
    _validate_budget,
    _validate_compute_equivalence,
    _validate_gpu_admission,
    _validate_guard_terminal,
    _validate_resource_audit,
    _verify_imported_input_contents,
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
    with pytest.raises(StageDispatchError, match="thresholds are incomplete"):
        _validate_gpu_admission({key: value for key, value in settings.items() if key != "min_free_mib"})
    with pytest.raises(StageDispatchError, match="physical GPU 0"):
        _validate_gpu_admission({**settings, "physical_index": 1})


def test_resource_audit_and_compute_equivalence_are_hash_bound_and_fail_closed(tmp_path: Path):
    resource = tmp_path / "resource_audit.json"
    _write_json(resource, {
        "schema": "a35-ce-resource-probe-v1",
        "state": "complete_resource_only_audit",
        "resource_acceptance": "passed_resource_only",
        "missing_or_unsealed_phases": [],
        "missing_external_deadline_receipts": [],
        "pending_reasons": [],
        "checks": {"all_three_phases": True, "guard_receipts": True},
        "scope": {
            "resource_only": True,
            "formal_training": False,
            "test_payload_loaded": False,
            "test_evaluated": False,
            "metrics_used_for_selection": False,
            "formal_checkpoint_written": False,
            "checkpoint_promotable": False,
        },
    })
    path, digest, value = _validate_resource_audit(_record(resource))
    assert path == resource and digest == _record(resource)["sha256"]
    assert value["resource_acceptance"] == "passed_resource_only"

    equivalence = tmp_path / "compute_equivalence.json"
    _write_json(equivalence, {"state": "verified", "source_comparison": "synthetic fixture"})
    assert _validate_compute_equivalence(_record(equivalence))[2]["state"] == "verified"

    value["checks"]["guard_receipts"] = False
    _write_json(resource, value)
    with pytest.raises(StageDispatchError, match="checks are incomplete or false"):
        _validate_resource_audit(_record(resource))
    with pytest.raises(StageDispatchError, match="SHA-256 changed"):
        _validate_compute_equivalence({"path": str(equivalence), "sha256": "0" * 64})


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


def test_real_tiny_guard_execs_storage_wrapper_in_place_without_data_or_gpu(tmp_path: Path):
    """Exercise the existing memory supervisor and exact storage wrapper on a tiny payload."""
    from SpecEmbedding.utils.task_memory_budget import MemoryBudget, run_supervised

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
    receipt = run_supervised(
        wrapper_command,
        MemoryBudget(
            main_as_bytes=2 * 1024 * MIB,
            main_data_bytes=1024 * MIB,
            task_rss_stop_bytes=1536 * MIB,
            min_host_available_bytes=MIB,
            max_owned_children=0,
            worker_data_bytes=None,
        ),
        tmp_path / "guard-output",
    )
    assert receipt["terminal_state"] == "completed"
    assert receipt["payload_exit_code"] == 0
    assert receipt["cleanup_verified"] is True and receipt["guards_intact"] is True
    assert receipt["command_sha256"] == _sha256_argv(wrapper_command)
    assert json.loads(marker.read_text(encoding="utf-8"))["exec_pid"] == receipt["main_identity"]["pid"]
