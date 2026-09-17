"""Synthetic CPU checks for the opt-in staged GPU lease adapter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_massspecgym_v15 as runner
from SpecEmbedding.utils.gpu_stage_claim import (
    ClaimAdmissionRetry,
    ClaimBusy,
    GPUClaim,
    claim_and_recheck,
    guarded_snapshot,
    popen_with_claim,
    process_identity,
    settle_controller_failure,
    wait_for_stage_gpu_claim,
)

SETTINGS = SimpleNamespace(min_free_mib=10_000, max_utilization=100, poll_seconds=0.01)


def _state(index: int, *, free: int = 24_000, utilization: int = 0, uuid: str | None = None) -> dict:
    return {
        "index": index,
        "uuid": uuid or f"GPU-{index}",
        "memory_free_mib": free,
        "utilization_gpu_pct": utilization,
    }


def _snapshot(events: list[str], *, free: int = 24_000):
    def query(device: str, **_kwargs):
        index = int(device.rsplit(":", 1)[1])
        events.append(f"snapshot-{index}")
        return _state(index, free=free), ""

    return query


def _owner(tmp_path: Path) -> dict[str, str]:
    return {
        "schema_version": "1",
        "runner": "synthetic",
        "source_commit": "a" * 40,
        "stage": "synthetic",
        "controller_pid": str(os.getpid()),
    }


def test_guarded_snapshot_skips_a_claimed_card(tmp_path: Path):
    root = tmp_path / "claims"
    claim = GPUClaim.try_acquire(root, 0, _owner(tmp_path))
    calls: list[str] = []
    try:
        query = guarded_snapshot(_snapshot(calls), root, {"0": "GPU-0", "1": "GPU-1"}, allowed_indices=(0, 1))
        with pytest.raises(ClaimBusy):
            query("cuda:0")
        state, _ = query("cuda:1")
        assert state["index"] == 1
        assert calls == ["snapshot-1"]
    finally:
        claim.release({"state": "released"})


@pytest.mark.parametrize("requested", [(0,), (0, 1)])
def test_wait_claim_preflight_final_snapshot_order_supports_single_and_pool(tmp_path: Path, requested):
    root = tmp_path / "claims"
    pinned = {str(index): f"GPU-{index}" for index in requested}
    events: list[str] = []

    def waiter(gpus, _settings, _pinned, **kwargs):
        assert tuple(gpus) == requested
        assert "snapshot" in kwargs
        assert "before_select" not in kwargs
        kwargs["snapshot"](f"cuda:{requested[0]}")
        return _state(requested[0])

    def preflight():
        events.append("preflight")

    def snapshot(device: str, **_kwargs):
        events.append("final-snapshot" if _kwargs else "wait-snapshot")
        index = int(device.rsplit(":", 1)[1])
        return _state(index), ""

    claim, selected = wait_for_stage_gpu_claim(
        requested, SETTINGS, pinned, root, _owner(tmp_path),
        wait_for_any_gpu_fn=waiter, snapshot_fn=snapshot, before_dispatch=preflight,
        sleep=lambda _seconds: pytest.fail("unexpected admission retry"),
    )
    try:
        assert selected["index"] == requested[0]
        assert events == ["wait-snapshot", "preflight", "final-snapshot"]
        assert GPUClaim.is_busy(root, requested[0])
    finally:
        claim.release({"state": "released"})


def test_claim_and_recheck_releases_when_headroom_is_lost(tmp_path: Path):
    root = tmp_path / "claims"
    with pytest.raises(ClaimAdmissionRetry, match="lost headroom"):
        claim_and_recheck(
            root, 0, _owner(tmp_path), {"0": "GPU-0"}, SETTINGS,
            snapshot=_snapshot([], free=1),
        )
    assert not GPUClaim.is_busy(root, 0)


def test_real_child_inherits_claim_fd_and_nonzero_exit_is_terminal_without_retry(tmp_path: Path):
    root = tmp_path / "claims"
    claim = GPUClaim.try_acquire(root, 0, _owner(tmp_path))
    code = (
        "import fcntl, os, sys; path=sys.argv[2]; "
        "fd=os.open(path, os.O_RDWR); "
        "\ntry: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError: sys.exit(7)\n"
        "sys.exit(3)"
    )
    calls = []
    try:
        child = popen_with_claim(
            [sys.executable, "-c", code, str(claim.fd), str(claim.path)], claim,
            popen_factory=lambda *args, **kwargs: _recording_popen(calls, *args, **kwargs),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert child.wait() == 7
        assert calls == [1]
        claim.release({"state": "released", "child_exit_code": 7})
    finally:
        if not claim.closed:
            claim.release({"state": "released"})
    assert not GPUClaim.is_busy(root, 0)


def _recording_popen(calls, command, **kwargs):
    calls.append(1)
    assert kwargs["close_fds"] is True
    assert len(kwargs["pass_fds"]) == 1
    return subprocess.Popen(command, **kwargs)


def test_controller_failure_detaches_until_live_child_exits(tmp_path: Path):
    root = tmp_path / "claims"
    claim = GPUClaim.try_acquire(root, 0, _owner(tmp_path))
    child = popen_with_claim(
        [sys.executable, "-c", "import time; time.sleep(0.15)"], claim,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        outcome = settle_controller_failure(claim, child, _owner(tmp_path))
        assert outcome == {"claim_state": "inherited_child_fd", "claim_released": False, "child_exit_code": None}
        assert GPUClaim.is_busy(root, 0)
        assert child.wait() == 0
        for _ in range(50):
            if not GPUClaim.is_busy(root, 0):
                break
            time.sleep(0.01)
        assert not GPUClaim.is_busy(root, 0)
    finally:
        if child.poll() is None:
            child.wait()
        assert claim.closed


def test_claimed_runner_child_records_pid_starttime_and_no_retry_on_failure(tmp_path: Path, monkeypatch):
    claim = GPUClaim.try_acquire(tmp_path / "claims", 0, _owner(tmp_path))
    progress = {"gpu_selection": {"index": 0, "uuid": "GPU-0"}}
    status_path = tmp_path / "status.json"
    status = {"state": "running", "stages": [progress]}
    status_path.write_text("{}\n", encoding="utf-8")
    stage = {"name": "synthetic", "command": [sys.executable, "-c", "raise SystemExit(9)"], "gpu": True}
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    calls = []
    monkeypatch.setattr(
        runner, "popen_with_claim",
        lambda command, current_claim, **kwargs: (
            calls.append(command), popen_with_claim(command, current_claim, **kwargs)
        )[1],
    )
    with pytest.raises(subprocess.CalledProcessError) as error:
        runner._run_claimed_gpu_child(
            stage, claim, {}, tmp_path / "child.log", _owner(tmp_path), progress, status_path, status,
        )
    assert error.value.returncode == 9
    assert len(calls) == 1
    assert progress["gpu_child"]["pid"] > 0
    assert process_identity(progress["gpu_child"]["pid"])["pid"] == progress["gpu_child"]["pid"]
    assert progress["gpu_claim_lifecycle"][-1]["state"] == "released"
    assert not GPUClaim.is_busy(tmp_path / "claims", 0)


def test_v15_execute_claims_single_gpu_and_releases_after_direct_stage(tmp_path: Path, monkeypatch):
    claim_root = tmp_path / "claims"
    metrics_root = tmp_path / "baseline_validation"
    checkpoint_sha = "b" * 64
    command = [
        sys.executable, "-c",
        "import json, pathlib; p=pathlib.Path(%r); p.mkdir(parents=True); "
        "(p/'metrics.json').write_text(json.dumps(%r))" % (
            str(metrics_root), {
                "checkpoint_sha256": checkpoint_sha,
                "validation_graph_cache": None,
                "checkpoint_model": None,
                "spectrum_metadata": None,
                "spectrum_condition_metadata": None,
                "validation_fingerprint_cache": None,
            },
        ),
    ]
    manifest = {
        "git_commit": "c" * 40,
        "gpu_claim_root": str(claim_root),
        "runtime_config": runner.config.to_dict(),
        "inputs": {"baseline_checkpoint": {"sha256": checkpoint_sha}},
        "stages": [{"name": "baseline_validation", "gpu": True, "command": command}],
    }
    args = SimpleNamespace(
        gpu=0, gpus=None, device="cuda:0", output_root=tmp_path,
        gpu_claim_root=claim_root, optimize_alignment=True,
    )
    wait_calls = []

    def waiter(gpus, _settings, _pinned, **kwargs):
        wait_calls.append(tuple(gpus))
        state, _ = kwargs["snapshot"]("cuda:0")
        return state

    monkeypatch.setattr(runner, "gpu_inventory", lambda: {0: "GPU-0", 1: "GPU-1"})
    monkeypatch.setattr(runner, "gpu_snapshot", lambda device, **_kwargs: (_state(int(device[-1])), ""))
    monkeypatch.setattr(runner, "wait_for_any_gpu", waiter)
    monkeypatch.setattr(runner, "preflight", lambda _args: manifest)

    runner.execute(args, manifest)

    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    stage = status["stages"][0]
    assert wait_calls == [(0,)]
    assert stage["gpu_selection"]["uuid"] == "GPU-0"
    assert stage["gpu_child"]["pid"] > 0
    assert stage["gpu_claim_lifecycle"][-1]["state"] == "released"
    assert status["state"] == "complete"
    assert json.loads((claim_root / "gpu0.lock").read_text(encoding="utf-8"))["state"] == "released"
    assert not GPUClaim.is_busy(claim_root, 0)


def test_v15_controller_exception_detaches_unknown_direct_child(tmp_path: Path, monkeypatch):
    claim_root = tmp_path / "claims"
    claim = GPUClaim.try_acquire(claim_root, 0, _owner(tmp_path))
    child_holder = []
    original_popen = popen_with_claim

    class UnobservedProcess:
        def __init__(self, child):
            self.child = child
            self.pid = child.pid

        def wait(self):
            raise KeyboardInterrupt("synthetic controller interruption")

        def poll(self):
            return self.child.poll()

    def start(command, current_claim, **kwargs):
        child = original_popen(command, current_claim, **kwargs)
        child_holder.append(child)
        return UnobservedProcess(child)

    monkeypatch.setattr(runner, "popen_with_claim", start)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    progress = {"gpu_selection": {"index": 0, "uuid": "GPU-0"}}
    status_path = tmp_path / "status.json"
    status = {"state": "running", "stages": [progress]}
    status_path.write_text("{}\n", encoding="utf-8")
    stage = {"name": "synthetic", "command": [sys.executable, "-c", "import time; time.sleep(0.15)"], "gpu": True}
    try:
        with pytest.raises(KeyboardInterrupt):
            runner._run_claimed_gpu_child(
                stage, claim, {}, tmp_path / "child.log", _owner(tmp_path), progress, status_path, status,
            )
        assert progress["gpu_claim_lifecycle"][-1]["state"] == "inherited_child_fd"
        assert GPUClaim.is_busy(claim_root, 0)
        assert child_holder[0].wait() == 0
        for _ in range(50):
            if not GPUClaim.is_busy(claim_root, 0):
                break
            time.sleep(0.01)
        assert not GPUClaim.is_busy(claim_root, 0)
    finally:
        if child_holder and child_holder[0].poll() is None:
            child_holder[0].wait()


@pytest.mark.parametrize("gpu, optimize, message", [
    (0, False, "optimize-alignment"),
    (2, True, "GPU 0 and GPU 1"),
])
def test_v15_claim_root_rejects_unsupported_scope_before_input_work(tmp_path: Path, gpu, optimize, message):
    args = SimpleNamespace(
        gpu=gpu, gpus=None, gpu_claim_root=tmp_path / "claims", optimize_alignment=optimize,
        output_root=tmp_path,
    )
    with pytest.raises(ValueError, match=message):
        runner.preflight(args)
