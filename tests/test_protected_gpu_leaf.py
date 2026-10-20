"""Synthetic checks for the single-PID protected A33 GPU leaf."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import SpecEmbedding.utils.protected_gpu_leaf as protected_leaf
from SpecEmbedding.utils.task_memory_budget import (
    MAIN_AS_ENV,
    MAIN_DATA_ENV,
    MAIN_PID_ENV,
    MAIN_SID_ENV,
    MAIN_STARTTIME_ENV,
    PROTOCOL_ENV,
    WORKER_DATA_ENV,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_UUID = "GPU-3a8a9017-988b-89b5-996c-9b353bb953f8"


def _argv_hash(argv: list[str]) -> str:
    encoded = json.dumps(argv, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _memory_environment(budget: dict[str, int]) -> dict[str, str]:
    stat_text = Path(f"/proc/{os.getpid()}/stat").read_text(encoding="ascii")
    close = stat_text.rfind(")")
    starttime = int(stat_text[close + 2 :].split()[19])
    return {
        PROTOCOL_ENV: "1",
        MAIN_PID_ENV: str(os.getpid()),
        MAIN_STARTTIME_ENV: str(starttime),
        MAIN_SID_ENV: str(os.getsid(0)),
        MAIN_AS_ENV: str(budget["main_as_bytes"]),
        MAIN_DATA_ENV: str(budget["main_data_bytes"]),
        WORKER_DATA_ENV: str(budget["worker_data_bytes"]),
    }


def _parent_command(
    source_root: Path,
    storage_root: Path,
    runtime_root: Path,
    config_path: Path,
    registration_path: Path,
    registration_sha: str,
    output_dir: Path,
    budget: dict[str, int],
) -> tuple[list[str], dict[str, str]]:
    mib = 1024**2
    python = str(Path(sys.executable).resolve())
    flags = [
        python,
        str(source_root / "run_with_memory_budget.py"),
        "--main-as-mib", str(budget["main_as_bytes"] // mib),
        "--main-data-mib", str(budget["main_data_bytes"] // mib),
        "--task-rss-stop-mib", str(budget["task_rss_stop_bytes"] // mib),
        "--min-host-memavailable-mib", str(budget["min_host_available_bytes"] // mib),
        "--max-owned-children", str(budget["max_owned_children"]),
        "--worker-data-mib", str(budget["worker_data_bytes"] // mib),
        "--output-dir", str(output_dir),
    ]
    wrapper = [
        python, str(source_root / "run_with_storage.py"),
        "--storage-root", str(storage_root), "--runtime-root", str(runtime_root), "--",
        python, str(source_root / "run_protected_gpu_leaf.py"),
        "--registration", str(registration_path), "--registration-sha256", registration_sha,
    ]
    env = {
        "SPECEMBEDDING_STORAGE_ROOT": str(storage_root),
        "SPECEMBEDDING_DATA_ROOT": str(storage_root),
        "SPECEMBEDDING_RUNTIME_ROOT": str(runtime_root),
        "SPECEMBEDDING_CONFIG": str(config_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return [*flags, "--", *wrapper], env


def test_memory_guard_identity_is_checked_before_registration_read(tmp_path: Path):
    missing_registration = tmp_path / "missing.json"
    with pytest.raises(protected_leaf.ProtectedLeafError, match="memory guard marker mismatch"):
        protected_leaf.run_protected_leaf(missing_registration, "0" * 64, environ={})


def test_parent_chain_requires_python_storage_adapter_and_exact_runtime_bindings(tmp_path: Path):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    runtime_root = storage_root / "runtime"
    runtime_root.mkdir()
    output_dir = storage_root / "memory_guard"
    output_dir.mkdir()
    config_path = runtime_root / "runtime_params.yaml"
    config_path.write_text("model: graphormer\n", encoding="utf-8")
    registration_path = tmp_path / "registration.json"
    registration_path.write_text("{}\n", encoding="utf-8")
    registration_sha = protected_leaf.sha256_file(registration_path)
    budget = protected_leaf.MEMORY_BUDGET
    cmdline, env = _parent_command(
        REPO_ROOT, storage_root, runtime_root, config_path, registration_path,
        registration_sha, output_dir, budget,
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(protected_leaf, "STORAGE_ROOT", storage_root)
    try:
        accepted = protected_leaf._verify_parent_command(
            registration_path, registration_sha, REPO_ROOT, {}, runtime_root, config_path,
            environ=env, cmdline=cmdline,
        )
        assert accepted["wrapper"] == cmdline[cmdline.index("--") + 1 :]

        without_adapter_python = list(cmdline)
        adapter_python = without_adapter_python.index("--") + 1 + 7
        del without_adapter_python[adapter_python]
        with pytest.raises(protected_leaf.ProtectedLeafError, match="Python registered adapter"):
            protected_leaf._verify_parent_command(
                registration_path, registration_sha, REPO_ROOT, {}, runtime_root, config_path,
                environ=env, cmdline=without_adapter_python,
            )

        wrong_config = {**env, "SPECEMBEDDING_CONFIG": str(runtime_root / "other.yaml")}
        with pytest.raises(protected_leaf.ProtectedLeafError, match="runtime config"):
            protected_leaf._verify_parent_command(
                registration_path, registration_sha, REPO_ROOT, {}, runtime_root, config_path,
                environ=wrong_config, cmdline=cmdline,
            )
    finally:
        monkeypatch.undo()


def test_training_leaf_requires_the_registered_candidate_graph_cache(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    source_root = tmp_path / "source"
    source_root.mkdir()
    cache_root = tmp_path / "graph-cache"
    output_path = run_root / "alignment42"
    argv = [
        sys.executable, str(source_root / "train_align.py"), "--device", "cuda:0",
        "--formal-fulltrain", "--seed", "42", "--candidate-graph-cache", str(cache_root),
        "--save_dir", str(output_path),
    ]
    manifest = {
        "runtime_config": {"model": {"type": "graphormer"}},
        "candidate_graph_cache": {"enabled": True, "directory": str(cache_root)},
        "stages": [{"name": "alignment42", "gpu": True, "command": argv}],
    }
    accepted, _ = protected_leaf._validate_stage(
        manifest, "alignment42", _argv_hash(argv), output_path, source_root, run_root,
    )
    assert accepted == argv

    missing_cache_argv = [item for item in argv if item not in {"--candidate-graph-cache", str(cache_root)}]
    manifest["stages"][0]["command"] = missing_cache_argv
    with pytest.raises(protected_leaf.ProtectedLeafError, match="audited graph cache"):
        protected_leaf._validate_stage(
            manifest, "alignment42", _argv_hash(missing_cache_argv), output_path, source_root, run_root,
        )


def test_admission_receipt_is_create_once_and_never_overwritten(tmp_path: Path):
    receipt = tmp_path / "admission.json"
    protected_leaf._write_exclusive_json(receipt, {"dispatch_id": "synthetic"})
    first = receipt.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        protected_leaf._write_exclusive_json(receipt, {"dispatch_id": "replacement"})
    assert receipt.read_text(encoding="utf-8") == first


def _write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return protected_leaf.sha256_file(path)


def test_registration_verifies_manifest_and_cpu_receipt_bindings(tmp_path: Path, monkeypatch):
    storage_root = tmp_path / "external"
    storage_root.mkdir()
    audit_root = storage_root / "audits" / "a33"
    audit_root.mkdir(parents=True)
    source_parent = tmp_path / "repos"
    source_root = source_parent / "SpecEmbedding"
    source_root.mkdir(parents=True)
    run_root = storage_root / "prepared-run"
    run_root.mkdir()
    runtime_root = storage_root / "runtime"
    runtime_root.mkdir()
    runtime_config_path = run_root / "runtime_params.yaml"
    runtime_config_path.write_text("model: graphormer\n", encoding="utf-8")
    source_config_path = run_root / "source.yaml"
    source_config_path.write_text("source: frozen\n", encoding="utf-8")
    checkpoint_path = run_root / "checkpoint.bin"
    checkpoint_path.write_bytes(b"synthetic-checkpoint")
    claim_root = storage_root / "audits" / "gpu_claims"
    claim_root.mkdir(parents=True)
    monkeypatch.setattr(protected_leaf, "STORAGE_ROOT", storage_root)
    monkeypatch.setattr(protected_leaf, "AUDIT_ROOT", audit_root)
    monkeypatch.setattr(protected_leaf, "SOURCE_PARENT", source_parent)
    monkeypatch.setattr(protected_leaf, "GPU_CLAIM_ROOT", claim_root)

    model_config = {"type": "graphormer", "hidden_dim": 32}
    runtime_profile = {
        "model": model_config,
        "train": {"align": {"num_workers": 0}},
    }
    input_receipt = {"checkpoint": {
        "path": str(checkpoint_path),
        "sha256": protected_leaf.sha256_file(checkpoint_path),
    }}
    output_path = run_root / "baseline-validation"
    commit = "a" * 40
    argv = [
        sys.executable, str(source_root / "alignment_validation.py"), "--device", "cuda:0",
        "--checkpoint-model-config", str(source_config_path), "--checkpoint", str(checkpoint_path),
        "--output", str(output_path),
    ]
    manifest = {
        "git_commit": commit,
        "source_config": str(source_config_path),
        "source_config_sha256": protected_leaf.sha256_file(source_config_path),
        "inputs": input_receipt,
        "runtime_config": runtime_profile,
        "stages": [
            {"name": name, "gpu": name in {"baseline_validation", "alignment42"},
             "command": argv if name == "baseline_validation" else ["synthetic"]}
            for name in ("import_v15", "import_validation", "baseline_validation", "alignment42")
        ],
    }
    manifest_path = run_root / "inputs_and_commands.json"
    manifest_sha = _write_json(manifest_path, manifest)
    cpu_root = run_root / "cpu_leaf_receipts"
    runtime_sha = protected_leaf.sha256_file(runtime_config_path)
    cpu_checks = {}
    for phase in protected_leaf.CPU_PHASES_BY_STAGE["baseline_validation"]:
        receipt = {"state": "complete", "phase": phase, "preflight": {"sha256": manifest_sha}}
        if phase == "preflight":
            receipt.update({
                "generated_artifacts": {"runtime_params.yaml": {
                    "path": str(runtime_config_path), "sha256": runtime_sha,
                }},
                "source_binding": {"git_commit": commit},
            })
        receipt_path = cpu_root / f"{phase}.json"
        cpu_checks[phase] = {"phase": phase, "sha256": _write_json(receipt_path, receipt)}

    ram_report_path = run_root / "ram06.json"
    _write_json(ram_report_path, {"model_construction_config": model_config})
    monkeypatch.setattr(
        protected_leaf, "_check_source_equivalence",
        lambda _source, _commit: {"state": "synthetic-equivalence"},
    )
    monkeypatch.setattr(
        protected_leaf, "_verify_cost_and_resource_proofs",
        lambda _registration: {"ram06": {"path": str(ram_report_path)}},
    )
    registration = {
        "schema_version": protected_leaf.SCHEMA_VERSION,
        "dispatch_id": "synthetic-a33-registration",
        "authorization": {"path": str(run_root / "authorization.json"), "sha256": "1" * 64},
        "source": {"root": str(source_root), "commit": commit,
                   "r6_equivalence": {"path": str(run_root / "equivalence.json"), "sha256": "2" * 64}},
        "runner": {
            "output_root": str(run_root), "runtime_root": str(runtime_root),
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "source_config": {"path": str(source_config_path),
                              "sha256": protected_leaf.sha256_file(source_config_path)},
            "runtime_config": {"path": str(runtime_config_path), "sha256": runtime_sha},
            "inputs": input_receipt,
        },
        "cpu_checks": cpu_checks,
        "resource_proof": {"ram06": {}, "root_verification": {}, "guard_receipts": {}},
        "leaf": {"stage": "baseline_validation", "argv_sha256": _argv_hash(argv),
                 "output_path": str(output_path)},
        "gpu": {
            "index": 0, "uuid": GPU_UUID, "min_free_mib": 20_000, "max_utilization": 100,
            "poll_seconds": 30, "hold_seconds": 120, "claim_root": str(claim_root),
        },
        "admission_receipt": str(audit_root / "admission.json"),
    }
    registration_path = audit_root / "registration.json"
    registration_sha = _write_json(registration_path, registration)

    validated = protected_leaf._validate_registration(registration, registration_path, registration_sha)
    assert validated["stage"] == "baseline_validation"
    assert set(validated["cpu_checks"]) == set(protected_leaf.CPU_PHASES_BY_STAGE["baseline_validation"])

    manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(protected_leaf.ProtectedLeafError, match="SHA-256 changed"):
        protected_leaf._validate_registration(registration, registration_path, registration_sha)
    _write_json(manifest_path, manifest)

    missing_check = json.loads(json.dumps(registration))
    missing_check["cpu_checks"].pop("import_validation")
    with pytest.raises(protected_leaf.ProtectedLeafError, match="CPU-check receipts"):
        protected_leaf._validate_registration(missing_check, registration_path, registration_sha)

    cpu_receipt = cpu_root / "import_validation.json"
    cpu_receipt.write_text(cpu_receipt.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(protected_leaf.ProtectedLeafError, match="CPU phase import_validation"):
        protected_leaf._validate_registration(registration, registration_path, registration_sha)


def test_resource_proofs_reject_guard_without_sentinel_cleanup(tmp_path: Path, monkeypatch):
    cost_path = tmp_path / "cost.json"
    ram_path = tmp_path / "ram06.json"
    root_path = tmp_path / "root-verification.json"
    cpu_path = tmp_path / "cpu-guard.json"
    gpu_path = tmp_path / "gpu-guard.json"
    cost_sha = _write_json(cost_path, {
        "state": "accepted_current_cost", "objective": protected_leaf.GOAL_OBJECTIVE,
        "goal_state": "active", "evidence_source": "get_goal tool receipt",
    })
    ram_sha = _write_json(ram_path, {
        "state": "complete_graphormer_full_phase_resource_measurement_nonformal",
        "formal_result": False, "test_used": False, "formal_checkpoint_reusable": False,
    })
    _write_json(root_path, {
        "state": "verified_complete_off_memory_phase_nonformal_not_training_admission",
        "phase_report_sha256": ram_sha, "source_commit": protected_leaf.R6_COMMIT,
        "checks": {"complete": True, "runtime": True},
    })
    monkeypatch.setattr(protected_leaf, "COST_RECEIPT", cost_path)
    monkeypatch.setattr(protected_leaf, "COST_RECEIPT_SHA256", cost_sha)
    monkeypatch.setattr(protected_leaf, "R6_REPORT", ram_path)
    monkeypatch.setattr(protected_leaf, "R6_REPORT_SHA256", ram_sha)
    monkeypatch.setattr(protected_leaf, "R6_VERIFICATION", root_path)
    expected_budgets = {
        "cpu": {**protected_leaf.MEMORY_BUDGET, "main_as_bytes": 32 * 1024**3},
        "gpu": {**protected_leaf.MEMORY_BUDGET, "main_as_bytes": 64 * 1024**4},
    }

    def write_guard(path: Path, budget: dict[str, int], sentinel_verified: bool) -> str:
        return _write_json(path, {
            "receipt_type": "process_boundary_terminal", "terminal_state": "completed",
            "payload_exit_code": 0, "cleanup_verified": True,
            "sentinel_cleanup_verified": sentinel_verified, "guards_intact": True,
            "budget": budget,
        })

    cpu_sha = write_guard(cpu_path, expected_budgets["cpu"], True)
    gpu_sha = write_guard(gpu_path, expected_budgets["gpu"], True)
    proof = {
        "authorization": {"path": str(cost_path), "sha256": cost_sha},
        "resource_proof": {
            "ram06": {"path": str(ram_path), "sha256": ram_sha},
            "root_verification": {"path": str(root_path), "sha256": protected_leaf.sha256_file(root_path)},
            "guard_receipts": {
                "cpu": {"path": str(cpu_path), "sha256": cpu_sha},
                "gpu": {"path": str(gpu_path), "sha256": gpu_sha},
            },
        },
    }
    verified = protected_leaf._verify_cost_and_resource_proofs(proof)
    assert verified["guard_receipts"]["gpu"]["terminal_state"] == "completed"

    bad_gpu_sha = write_guard(gpu_path, expected_budgets["gpu"], False)
    proof["resource_proof"]["guard_receipts"]["gpu"]["sha256"] = bad_gpu_sha
    with pytest.raises(protected_leaf.ProtectedLeafError, match="intact protections"):
        protected_leaf._verify_cost_and_resource_proofs(proof)


def test_full_wrapper_chain_execs_leaf_in_same_pid_with_inherited_gpu_claim(tmp_path: Path):
    storage_root = tmp_path / "external"
    storage_root.mkdir()
    runtime_root = storage_root / "runtime"
    runtime_root.mkdir()
    registration_path = tmp_path / "registration.json"
    registration_path.write_text('{"synthetic": true}\n', encoding="utf-8")
    registration_sha = protected_leaf.sha256_file(registration_path)
    runtime_config = runtime_root / "runtime_params.yaml"
    runtime_config.write_text("model: graphormer\n", encoding="utf-8")
    run_output = storage_root / "prepared-run"
    run_output.mkdir()
    leaf_output = run_output / "alignment42"
    claim_root = tmp_path / "gpu-claims"
    admission_path = tmp_path / "admission.json"
    leaf_result = tmp_path / "leaf-result.json"
    guard_output = storage_root / "memory-guard"

    budget = {
        "main_as_bytes": 16 * 1024**3,
        "main_data_bytes": 4 * 1024**3,
        "task_rss_stop_bytes": 4 * 1024**3,
        "min_host_available_bytes": 512 * 1024**2,
        "max_owned_children": 4,
        "worker_data_bytes": 1024 * 1024**2,
    }
    leaf_program = r"""
import fcntl, json, os
from pathlib import Path

claim_path = os.environ["A33_TEST_CLAIM_PATH"]
expected_pid = int(os.environ[os.environ["A33_TEST_MAIN_PID_ENV_NAME"]])
assert os.getpid() == expected_pid, (os.getpid(), expected_pid)
claim_fds = []
for entry in Path("/proc/self/fd").iterdir():
    try:
        if os.path.realpath(entry) == claim_path:
            claim_fds.append(int(entry.name))
    except OSError:
        pass
assert len(claim_fds) == 1, claim_fds
assert os.get_inheritable(claim_fds[0])
probe_fd = os.open(claim_path, os.O_RDWR)
try:
    try:
        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("GPU claim was not held across exec")
finally:
    os.close(probe_fd)
receipt = json.loads(Path(os.environ["A33_TEST_ADMISSION_PATH"]).read_text())
assert receipt["state"] == "exec_issued"
assert receipt["gpu"]["claim_fd_inheritable"] is True
Path(os.environ["A33_TEST_LEAF_RESULT"]).write_text(json.dumps({"pid": os.getpid(), "claim_fd": claim_fds[0]}))
"""
    argv = [sys.executable, "-c", leaf_program]
    validated = {
        "dispatch_id": "synthetic-wrapper-chain",
        "registration_path": str(registration_path),
        "registration_sha256": registration_sha,
        "source_root": str(REPO_ROOT),
        "source_commit": "a" * 40,
        "source_equivalence": {"state": "synthetic"},
        "runner_output_root": str(run_output),
        "manifest_path": str(run_output / "inputs_and_commands.json"),
        "manifest_sha256": "b" * 64,
        "runtime_root": str(runtime_root),
        "source_config": {"path": str(runtime_config), "sha256": "c" * 64},
        "runtime_config": {"path": str(runtime_config), "sha256": protected_leaf.sha256_file(runtime_config)},
        "input_records": [],
        "cpu_checks": {},
        "resource_proof": {},
        "stage": "baseline_validation",
        "stage_record": {"name": "baseline_validation"},
        "argv": argv,
        "argv_sha256": _argv_hash(argv),
        "output_path": str(leaf_output),
        "gpu": {"uuid": GPU_UUID},
        "claim_root": str(claim_root),
        "admission_receipt": str(admission_path),
    }
    case = {
        "storage_root": str(storage_root),
        "claim_root": str(claim_root),
        "gpu_uuid": GPU_UUID,
        "validated": validated,
        "memory_budget_bytes": budget,
        "leaf_result": str(leaf_result),
        "guard_output": str(guard_output),
        "claim_path": str(claim_root / "gpu0.lock"),
        "admission_path": str(admission_path),
    }
    case_path = tmp_path / "synthetic-case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    sitecustomize = tmp_path / "sitecustomize.py"
    sitecustomize.write_text(
        """
import json, os
from pathlib import Path

case_path = Path(os.environ["A33_TEST_CASE"])
case = json.loads(case_path.read_text())
original_commonpath = os.path.commonpath
synthetic_guard_output = str(Path(case["guard_output"]).resolve())
def commonpath_for_temporary_guard(paths):
    values = tuple(map(str, paths))
    if values == ("/data1", synthetic_guard_output):
        return "/data1"
    return original_commonpath(paths)
os.path.commonpath = commonpath_for_temporary_guard
import SpecEmbedding.utils.protected_gpu_leaf as module
from SpecEmbedding.utils.graphormer_probe_dispatch import GPUClaim
module.STORAGE_ROOT = Path(case["storage_root"])
module.MEMORY_BUDGET = case["memory_budget_bytes"]
def synthetic_registration(*_args):
    validated = dict(case["validated"])
    validated["claim_root"] = Path(validated["claim_root"])
    validated["admission_receipt"] = Path(validated["admission_receipt"])
    return validated
module._validate_registration = synthetic_registration
original_verify = module._verify_parent_command
def verify_for_small_synthetic_budget(*args, **kwargs):
    kwargs["guard_budget"] = case["memory_budget_bytes"]
    return original_verify(*args, **kwargs)
module._verify_parent_command = verify_for_small_synthetic_budget
def claim_synthetic_gpu(gpus, settings, pinned, claim_root, owner, **kwargs):
    claim = GPUClaim.try_acquire(Path(claim_root), 0, owner)
    try:
        kwargs["before_dispatch"]()
    except BaseException:
        claim.release({"state": "released_after_synthetic_preflight_failure"})
        raise
    return claim, {"index": 0, "uuid": case["gpu_uuid"], "memory_free_mib": 24000, "utilization_gpu_pct": 0}
module.wait_for_stage_gpu_claim = claim_synthetic_gpu
module.run_protected_leaf.__kwdefaults__["pin_pool_fn"] = lambda _indices: {"0": case["gpu_uuid"]}
""",
        encoding="utf-8",
    )

    pythonpath = os.pathsep.join((str(tmp_path), str(REPO_ROOT)))
    environment = os.environ.copy()
    environment.update({
        "A33_TEST_CASE": str(case_path),
        "A33_TEST_CLAIM_PATH": str(case["claim_path"]),
        "A33_TEST_ADMISSION_PATH": str(admission_path),
        "A33_TEST_LEAF_RESULT": str(leaf_result),
        "A33_TEST_MAIN_PID_ENV_NAME": MAIN_PID_ENV,
        "SPECEMBEDDING_CONFIG": str(runtime_config),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": pythonpath,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    environment.pop("SPECEMBEDDING_STORAGE_ROOT", None)
    environment.pop("SPECEMBEDDING_RUNTIME_ROOT", None)
    environment.pop("SPECEMBEDDING_DATA_ROOT", None)
    mib = 1024**2
    command = [
        sys.executable, str(REPO_ROOT / "run_with_memory_budget.py"),
        "--main-as-mib", str(budget["main_as_bytes"] // mib),
        "--main-data-mib", str(budget["main_data_bytes"] // mib),
        "--task-rss-stop-mib", str(budget["task_rss_stop_bytes"] // mib),
        "--min-host-memavailable-mib", str(budget["min_host_available_bytes"] // mib),
        "--max-owned-children", str(budget["max_owned_children"]),
        "--worker-data-mib", str(budget["worker_data_bytes"] // mib),
        "--output-dir", str(guard_output), "--",
        sys.executable, str(REPO_ROOT / "run_with_storage.py"),
        "--storage-root", str(storage_root), "--runtime-root", str(runtime_root), "--",
        sys.executable, str(REPO_ROOT / "run_protected_gpu_leaf.py"),
        "--registration", str(registration_path), "--registration-sha256", registration_sha,
    ]
    completed = subprocess.run(
        command, cwd=REPO_ROOT, env=environment, capture_output=True, text=True, timeout=180,
    )
    assert completed.returncode == 0, f"stdout={completed.stdout}\nstderr={completed.stderr}"
    leaf_receipt = json.loads(leaf_result.read_text(encoding="utf-8"))
    guard_receipt = json.loads((guard_output / "receipt.json").read_text(encoding="utf-8"))
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    assert leaf_receipt["pid"] == guard_receipt["main_identity"]["pid"]
    assert leaf_receipt["pid"] == admission["main_identity"]["pid"]
    assert guard_receipt["terminal_state"] == "completed"
    assert guard_receipt["payload_exit_code"] == 0
    assert guard_receipt["guards_intact"] is True
    assert guard_receipt["cleanup_verified"] is True
    assert guard_receipt["sentinel_cleanup_verified"] is True
    assert admission["gpu"]["claim_fd_inheritable"] is True
