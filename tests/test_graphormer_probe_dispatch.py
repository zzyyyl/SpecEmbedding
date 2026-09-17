"""Synthetic admission/dispatch checks for the A33 resource probe controller."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import SpecEmbedding.utils.graphormer_probe_dispatch as dispatch


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": _sha(path)}


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _source(path: Path) -> str:
    path.mkdir(parents=True)
    _write(path / "run_with_storage.py", """
import os
import sys

os.execvpe(sys.executable, [sys.executable, '-c', 'import time; time.sleep(2)'], os.environ)
""".lstrip())
    _write(path / "probe_graphormer_resources.py", "# synthetic fixed probe\n")
    subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "probe@test.invalid"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Probe Test"], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "--quiet", "-m", "fixture"], check=True)
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def request_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    storage = tmp_path / "storage"
    storage.mkdir()
    audit = storage / "audits" / "optimization_a33_graphormer_20260916"
    audit.mkdir(parents=True)
    claim_root = storage / "audits" / "gpu_claims"
    claim_root.mkdir(mode=0o700)
    source = tmp_path / "source"
    commit = _source(source)
    runtime = storage / "runtime" / "a33_graphormer"
    runtime.mkdir(parents=True)
    prepared = runtime / "prepared_inputs.pt"
    _write(prepared, "prepared CPU batch\n")

    graphormer = storage / "config" / "graphormer.json"
    probe_params = storage / "config" / "probe_params.yaml"
    params = storage / "config" / "params.yaml"
    _write(graphormer, '{"hidden_dim": 128}\n')
    _write(probe_params, "probe: true\n")
    _write(params, "model: graphormer\n")
    input_file = storage / "inputs" / "candidate_training_input.json"
    _write(input_file, '{"state": "complete"}\n')
    manifest_path = runtime / "probe_manifest.json"
    manifest = {
        "schema_version": 2,
        "state": "prepared",
        "formal_result": False,
        "test_evaluated": False,
        "formal_checkpoint_reusable": False,
        "runtime_root": str(runtime),
        "prepared_inputs": _record(prepared),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    monkeypatch.setattr(dispatch, "SOURCE_ROOT", source)
    monkeypatch.setattr(dispatch, "AUDIT_ROOT", audit)
    monkeypatch.setattr(dispatch, "STORAGE_ROOT", storage)
    monkeypatch.setattr(dispatch, "GPU_CLAIM_ROOT", claim_root)

    request_path = audit / "request.json"
    document = {
        "schema_version": 1,
        "audit_root": str(audit),
        "source": {"path": str(source), "commit": commit},
        "storage_root": str(storage),
        "runtime_root": str(runtime),
        "log_root": str(storage / "logs" / "a33_probe"),
        "output_root": str(storage / "outputs" / "a33_probe"),
        "controller_root": str(audit / "dispatch"),
        "gpu_claim_root": str(claim_root),
        "prepare_manifest": _record(manifest_path),
        "config_bindings": {
            "graphormer_config": _record(graphormer),
            "probe_params": _record(probe_params),
            "params": _record(params),
        },
        "input_bindings": {"candidate_training_input": _record(input_file)},
        "measure_argv": [
            sys.executable,
            str(source / "probe_graphormer_resources.py"),
            "--mode", "measure",
            "--runtime-root", str(runtime),
            "--device", "cuda:0",
        ],
    }
    request_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return {"request": request_path, "document": document, "runtime": runtime,
            "audit": audit, "claim_root": claim_root, "source": source,
            "manifest_sha": _sha(manifest_path)}


def _state(index: int, uuid: str | None = None) -> dict[str, Any]:
    return {
        "index": index,
        "uuid": uuid or f"GPU-{index}",
        "memory_free_mib": 24_000,
        "utilization_gpu_pct": 0,
    }


class _Process:
    def __init__(self, returncode: int) -> None:
        self.pid = os.getpid()
        self.returncode = returncode

    def wait(self) -> int:
        return self.returncode


def _admission(fake_calls: list[dict[str, Any]]):
    def pin(gpus):
        assert tuple(gpus) == (0, 1)
        return {"0": "GPU-0", "1": "GPU-1"}

    def wait(gpus, settings, pinned, **kwargs):
        fake_calls.append({"gpus": list(gpus), "settings": settings, "pinned": pinned})
        kwargs["before_select"]()
        return _state(0)

    def snapshot(device, **_kwargs):
        index = int(str(device).rsplit(":", 1)[1])
        return _state(index), "synthetic nvidia-smi\n"

    return pin, wait, snapshot


def test_validate_request_binds_clean_source_prepare_manifest_configs_and_inputs(request_fixture):
    binding = dispatch.validate_request(request_fixture["request"])
    assert binding.source_root == request_fixture["source"].resolve()
    assert binding.source_commit == request_fixture["document"]["source"]["commit"]
    assert binding.manifest_sha256 == request_fixture["manifest_sha"]
    assert binding.measure_argv[-1] == "cuda:0"


def test_dirty_source_and_changed_manifest_are_rejected(request_fixture):
    source = request_fixture["source"]
    dirty = source / "untracked.txt"
    _write(dirty, "dirty\n")
    with pytest.raises(dispatch.DispatchError, match="dirty"):
        dispatch.validate_request(request_fixture["request"])
    dirty.unlink()
    manifest = request_fixture["runtime"] / "probe_manifest.json"
    _write(manifest, manifest.read_text(encoding="utf-8") + "\n")
    with pytest.raises(dispatch.DispatchError, match="prepare_manifest|manifest"):
        dispatch.validate_request(request_fixture["request"])


def test_dispatch_holds_shared_claim_until_child_exit_and_verifies_completion(request_fixture):
    calls: list[dict[str, Any]] = []
    pin, wait, snapshot = _admission(calls)
    popen_calls: list[dict[str, Any]] = []

    def popen(command, **kwargs):
        popen_calls.append({"command": command, **kwargs})
        assert kwargs["shell"] is False
        assert len(kwargs["pass_fds"]) == 1
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-0"
        assert kwargs["env"]["SPECEMBEDDING_EXPECTED_CUDA_DEVICE"] == "cuda:0"
        assert kwargs["env"]["SPECEMBEDDING_EXPECTED_CUDA_UUID"] == "GPU-0"
        assert dispatch.GPUClaim.is_busy(request_fixture["claim_root"], 0)
        report = request_fixture["runtime"] / "resource_report.json"
        report.write_text(json.dumps({
            "state": "complete", "manifest_sha256": request_fixture["manifest_sha"],
        }) + "\n", encoding="utf-8")
        return _Process(0)

    assert dispatch.dispatch(request_fixture["request"], pin_pool_fn=pin,
                             wait_for_any_gpu_fn=wait, snapshot_fn=snapshot,
                             popen_factory=popen, sleep_fn=lambda _: pytest.fail("unexpected wait")) == 0
    assert len(calls) == 1
    assert len(popen_calls) == 1
    output = Path(request_fixture["document"]["output_root"])
    assert (output / "completed.json").is_file()
    assert (output / "exit.json").is_file()
    assert (request_fixture["audit"] / "dispatch" / "single_dispatch.lock").is_file()
    claim_record = json.loads((request_fixture["claim_root"] / "gpu0.lock").read_text())
    assert claim_record["state"] == "released"
    assert not dispatch.GPUClaim.is_busy(request_fixture["claim_root"], 0)


def test_nonzero_measure_exit_is_terminal_and_never_retried(request_fixture):
    calls: list[dict[str, Any]] = []
    pin, wait, snapshot = _admission(calls)

    def popen(_command, **_kwargs):
        return _Process(7)

    result = dispatch.dispatch(request_fixture["request"], pin_pool_fn=pin,
                               wait_for_any_gpu_fn=wait, snapshot_fn=snapshot,
                               popen_factory=popen, sleep_fn=lambda _: pytest.fail("retry"))
    assert result == 7
    assert len(calls) == 1
    output = Path(request_fixture["document"]["output_root"])
    assert not (output / "completed.json").exists()
    exit_record = json.loads((output / "exit.json").read_text())
    assert exit_record["state"] == "measure_failed"
    assert exit_record["child_exit_code"] == 7


def test_zero_exit_with_failed_or_missing_report_is_not_success(request_fixture):
    calls: list[dict[str, Any]] = []
    pin, wait, snapshot = _admission(calls)

    def popen(_command, **_kwargs):
        report = request_fixture["runtime"] / "resource_report.json"
        report.write_text(json.dumps({
            "state": "failed", "manifest_sha256": request_fixture["manifest_sha"],
        }) + "\n", encoding="utf-8")
        return _Process(0)

    result = dispatch.dispatch(request_fixture["request"], pin_pool_fn=pin,
                               wait_for_any_gpu_fn=wait, snapshot_fn=snapshot,
                               popen_factory=popen)
    assert result == 3
    assert not (Path(request_fixture["document"]["output_root"]) / "completed.json").exists()
    exit_record = json.loads((Path(request_fixture["document"]["output_root"]) / "exit.json").read_text())
    assert exit_record["state"] == "resource_report_failed"


def test_existing_output_or_dispatch_lock_rejects_before_gpu_admission(request_fixture):
    Path(request_fixture["document"]["output_root"]).mkdir(parents=True)
    with pytest.raises(dispatch.DispatchError, match="existing output_root"):
        dispatch.dispatch(request_fixture["request"], pin_pool_fn=lambda _: pytest.fail("GPU"))


def test_gpu_claim_uses_shared_nonblocking_flock_and_persists_file(tmp_path: Path):
    root = tmp_path / "gpu_claims"
    owner = {"request_sha256": "a" * 64}
    first = dispatch.GPUClaim.try_acquire(root, 0, owner)
    try:
        assert dispatch.GPUClaim.is_busy(root, 0)
        with pytest.raises(dispatch.ClaimBusy):
            dispatch.GPUClaim.try_acquire(root, 0, owner)
    finally:
        first.release({"state": "released", "gpu_index": 0})
    assert not dispatch.GPUClaim.is_busy(root, 0)
    assert (root / "gpu0.lock").is_file()


def test_controller_supervision_error_keeps_child_inherited_claim_until_exit(request_fixture):
    calls: list[dict[str, Any]] = []
    pin, wait, snapshot = _admission(calls)

    class UnobservedProcess:
        def __init__(self, process):
            self._process = process
            self.pid = process.pid

        def wait(self):
            raise KeyboardInterrupt("synthetic controller interruption")

        def poll(self):
            return self._process.poll()

    child_holder: list[subprocess.Popen] = []

    def popen(command, **kwargs):
        child = subprocess.Popen(
            command, cwd=kwargs["cwd"],
            env=kwargs["env"], stdout=kwargs["stdout"], stderr=kwargs["stderr"],
            pass_fds=kwargs["pass_fds"], close_fds=True,
        )
        child_holder.append(child)
        return UnobservedProcess(child)

    result = dispatch.dispatch(request_fixture["request"], pin_pool_fn=pin,
                               wait_for_any_gpu_fn=wait, snapshot_fn=snapshot,
                               popen_factory=popen)
    assert result == 1
    assert child_holder and dispatch.GPUClaim.is_busy(request_fixture["claim_root"], 0)
    claim_record = json.loads((request_fixture["claim_root"] / "gpu0.lock").read_text())
    assert claim_record["state"] == "claimed"
    exit_record = json.loads((Path(request_fixture["document"]["output_root"]) / "exit.json").read_text())
    assert exit_record["state"] == "supervision_failed_child_unknown"
    assert exit_record["claim_state"] == "inherited_child_fd"
    assert exit_record["claim_released"] is False

    # Let the inherited descriptor close naturally.  The controller never
    # sends a signal, restarts the command, or rewrites the shared claim.
    assert child_holder[0].wait() == 0
    for _ in range(20):
        if not dispatch.GPUClaim.is_busy(request_fixture["claim_root"], 0):
            break
        time.sleep(0.01)
    assert not dispatch.GPUClaim.is_busy(request_fixture["claim_root"], 0)
    claim_record = json.loads((request_fixture["claim_root"] / "gpu0.lock").read_text())
    assert claim_record["state"] == "claimed"
