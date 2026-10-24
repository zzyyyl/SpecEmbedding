from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from SpecEmbedding.utils import a35_phase_control as control


class ExecIntercept(Exception):
    pass


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _touch(path: Path, content: str = "synthetic\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _phase_inputs(tmp_path: Path, *, phase: str, mode: str, deadline: int = 10) -> dict:
    external = tmp_path / "external"
    external.mkdir()
    source = _touch(external / "source" / "probe_a35_ce_resources.py")
    config = _touch(external / "params.yaml", "model: synthetic\n")
    storage = external / "storage"
    storage.mkdir()
    run_root = external / "run"
    if phase != "prepare":
        (run_root / "phases").mkdir(parents=True)
    audit_root = external / "audit"
    audit_root.mkdir()
    receipt_dir = audit_root / "deadline_receipts"
    receipt_dir.mkdir()
    guard_parent = audit_root / "guard"
    guard_parent.mkdir()
    guard_output = guard_parent / phase
    command = [
        sys.executable,
        str(source),
        phase,
        "--config",
        str(config),
        "--run-root",
        str(run_root),
        "--guard-output-dir",
        str(guard_output),
        "--deadline-seconds",
        str(deadline),
    ]
    if phase == "prepare":
        for option, name in (
            ("--baseline-decision", "baseline-decision.json"),
            ("--baseline-audit", "baseline-audit.json"),
            ("--baseline-verification", "baseline-verification.json"),
        ):
            command.extend([option, str(_touch(external / name))])
    if mode == "gpu":
        command.extend(["--preflight-manifest", str(run_root / "preflight.json"), "--device", "cuda:0"])
    claim_root = external / "claims" if mode == "gpu" else None
    if claim_root is not None:
        claim_root.mkdir()
    return {
        "phase": phase,
        "mode": mode,
        "resource_cli": command,
        "storage_root": str(storage),
        "runtime_root": str(storage / "runtime"),
        "source_root": str(source.parent),
        "config_path": str(config),
        "guard_output_dir": str(guard_output),
        "deadline_receipt_path": str(receipt_dir / f"{phase}.json"),
        "deadline_seconds": deadline,
        "memory_budget": dict(control._PHASE_MEMORY_BUDGETS[phase]),
        "phase_report_path": str(run_root / "phases" / f"{phase}.json"),
        "claim_root": None if claim_root is None else str(claim_root),
        "gpu_uuid": None if mode == "cpu" else "GPU-synthetic-0",
        "external_root": external,
        "source_file": source,
        "config_file": config,
        "run_root": run_root,
    }


class FakeGuardProcess:
    def __init__(self, command, *, clock: FakeClock, timeout: bool, phase_mode: str, queue_delay: float = 0) -> None:
        self.command = list(command)
        self.pid = 54321
        self.returncode = None
        self.clock = clock
        self.timeout = timeout
        self.phase_mode = phase_mode
        self.queue_delay = queue_delay
        self.prepared = False
        self.queue_until = None
        self.phase_start = None
        self.request_path = Path(self.command[self.command.index("--adapter-request") + 1])
        self.request = json.loads(self.request_path.read_text(encoding="utf-8"))
        self.signal_received: list[int] = []

    def _write_marker(self, name: str, when: float) -> dict:
        value = {
            "name": name,
            "pid": 76543,
            "starttime": 998877,
            "command_sha256": self.request["resource_cli_sha256"],
            "monotonic_seconds": when,
        }
        path = Path(self.request["marker_paths"][name])
        path.parent.mkdir(parents=True, exist_ok=True)
        control._write_json_exclusive(path, value)
        return value

    def _prepare(self) -> None:
        self.prepared = True
        started = self.clock()
        payload = self._write_marker("payload_started", started)
        if self.phase_mode == "gpu":
            self._write_marker("admission_started", started + 0.01)
            if self.queue_delay:
                self.queue_until = started + self.queue_delay
                return
            phase_start = self._finish_gpu_admission(started + 0.02)
        else:
            phase_start = payload
        self.phase_start = phase_start

    def _finish_gpu_admission(self, admission_end: float) -> dict:
        self._write_marker("admission_completed", admission_end)
        phase_start = self._write_marker("compute_started", admission_end + 0.01)
        self.clock.now = max(self.clock.now, float(phase_start["monotonic_seconds"]))
        return phase_start

    def _write_guard_receipt(self, *, completed: bool) -> None:
        output = Path(self.request["guard_output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        guard = {
            "terminal_state": "completed" if completed else "failed",
            "payload_exit_code": 0 if completed else -signal.SIGTERM,
            "cleanup_verified": True,
            "guards_intact": completed,
            "supervisor_pid": self.pid,
            "command_sha256": self.request["guard_payload_command_sha256"],
            "main_identity": {"pid": 76543, "starttime": 998877},
        }
        control._write_json_exclusive(output / "receipt.json", guard)

    def poll(self):
        if not self.prepared:
            self._prepare()
        if self.phase_mode == "gpu" and self.queue_until is not None and self.clock() >= self.queue_until:
            self.phase_start = self._finish_gpu_admission(self.clock())
            self.queue_until = None
        if not self.timeout and self.returncode is None and (self.phase_mode == "cpu" or self.phase_start):
            self._write_report()
            self._write_guard_receipt(completed=True)
            self.returncode = 0
        return self.returncode

    def _write_report(self) -> None:
        report_path = Path(self.request["phase_report_path"])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        gpu_binding_record = None
        if self.phase_mode == "gpu":
            physical_indices = {
                "GPU-synthetic-0": 0,
                "GPU-synthetic-1": 1,
            }
            physical_uuid = self.request["gpu_uuid"]
            assert physical_uuid in physical_indices
            binding_path = Path(self.request["guard_output_dir"]) / "gpu_binding.json"
            control._write_json_exclusive(
                binding_path,
                {
                    "schema": "a35-gpu-binding-v1",
                    "phase": self.request["phase"],
                    "pid": 76543,
                    "starttime": 998877,
                    "resource_cli_sha256": self.request["resource_cli_sha256"],
                    "physical_index": physical_indices[physical_uuid],
                    "physical_uuid": physical_uuid,
                    "logical_device": "cuda:0",
                    "min_free_mib": 24000,
                    "max_utilization": 100,
                    "poll_seconds": 30,
                    "hold_seconds": 120,
                    "final_memory_free_mib": 24206,
                    "final_utilization_gpu_pct": 0,
                },
            )
            gpu_binding_record = {
                "path": str(binding_path.resolve()),
                "bytes": binding_path.stat().st_size,
                "sha256": control._sha256_file(binding_path, limit=4096),
            }
        report = {
            "phase": self.request["phase"],
            "state": "complete",
            "phase_deadline_seconds": self.request["deadline_seconds"],
            "guard_context": {"pid": 76543, "starttime": 998877},
            "payload_command": self.request["resource_cli"],
            "payload_command_sha256": control.sha256_json(self.request["resource_cli"]),
        }
        if gpu_binding_record is not None:
            report["gpu_binding"] = gpu_binding_record
        control._write_json_exclusive(report_path, report)

    def wait(self, timeout=None):
        if self.returncode is None:
            raise TimeoutError("synthetic guard has not terminated")
        return self.returncode

    def on_signal(self, fd: int, signum: int) -> None:
        assert fd == 91
        self.signal_received.append(signum)
        self._write_guard_receipt(completed=False)
        self.returncode = 1


def test_cpu_prepare_deadline_receipt_binds_marker_guard_and_actual_report(tmp_path, monkeypatch):
    values = _phase_inputs(tmp_path, phase="prepare", mode="cpu")
    assert not Path(values["run_root"]).exists()
    monkeypatch.setattr(control, "EXTERNAL_OUTPUT_ROOT", values["external_root"])
    clock = FakeClock()
    spawned = []

    def popen_factory(command, **kwargs):
        process = FakeGuardProcess(command, clock=clock, timeout=False, phase_mode="cpu")
        spawned.append(process)
        return process

    receipt = control.run_a35_resource_phase(
        **{key: value for key, value in values.items() if key not in {"external_root", "source_file", "config_file", "run_root"}},
        popen_factory=popen_factory,
        clock=clock,
        sleep=clock.sleep,
        identity_reader=lambda _pid: 445566,
        pidfd_open=lambda _pid, _flags: 91,
        pidfd_send=lambda _fd, _sig: pytest.fail("completed CPU phase must not be signalled"),
        controller_limits=None,
    )

    assert set(receipt) == {
        "schema", "phase", "state", "supervisor", "budget_seconds", "elapsed_monotonic_seconds", "timed_out",
        "completed_before_deadline", "phase_start_marker", "completed_monotonic_seconds",
        "admission_started_monotonic_seconds", "admission_completed_monotonic_seconds", "resource_cli",
        "guard_payload_command_sha256", "guard_receipt", "guard_terminal",
    }
    assert receipt["schema"] == control.SCHEMA
    assert receipt["phase"] == "prepare"
    assert receipt["state"] == "completed_before_deadline"
    assert receipt["phase_start_marker"]["name"] == "payload_started"
    assert receipt["phase_start_marker"]["sha256"] == hashlib.sha256(
        Path(receipt["phase_start_marker"]["path"]).read_bytes()
    ).hexdigest()
    assert receipt["guard_payload_command_sha256"] != receipt["resource_cli"]["command_sha256"]
    assert receipt["guard_terminal"] == {
        "terminal_state": "completed", "payload_exit_code": 0, "cleanup_verified": True, "guards_intact": True,
    }
    assert receipt["admission_started_monotonic_seconds"] is None
    assert receipt["elapsed_monotonic_seconds"] >= 0
    assert receipt["elapsed_monotonic_seconds"] < receipt["budget_seconds"]
    assert Path(values["run_root"]).is_dir()
    assert Path(values["run_root"], "phases").is_dir()


def test_gpu_phase_excludes_admission_time_and_uses_compute_marker(tmp_path, monkeypatch):
    values = _phase_inputs(tmp_path, phase="measure", mode="gpu")
    monkeypatch.setattr(control, "EXTERNAL_OUTPUT_ROOT", values["external_root"])
    clock = FakeClock()
    spawned = []

    def popen_factory(command, **kwargs):
        process = FakeGuardProcess(command, clock=clock, timeout=False, phase_mode="gpu")
        spawned.append(process)
        return process

    receipt = control.run_a35_resource_phase(
        **{key: value for key, value in values.items() if key not in {"external_root", "source_file", "config_file", "run_root"}},
        popen_factory=popen_factory,
        clock=clock,
        sleep=clock.sleep,
        identity_reader=lambda _pid: 445566,
        pidfd_open=lambda _pid, _flags: 91,
        pidfd_send=lambda _fd, _sig: pytest.fail("completed GPU phase must not be signalled"),
        controller_limits=None,
    )

    assert receipt["phase_start_marker"]["name"] == "compute_started"
    assert receipt["admission_started_monotonic_seconds"] < receipt["admission_completed_monotonic_seconds"]
    assert receipt["admission_completed_monotonic_seconds"] <= receipt["phase_start_marker"]["monotonic_seconds"]
    assert receipt["elapsed_monotonic_seconds"] >= 0
    assert receipt["elapsed_monotonic_seconds"] < receipt["budget_seconds"]
    assert spawned[0].signal_received == []


def test_gpu_queue_time_is_not_charged_to_compute_deadline(tmp_path, monkeypatch):
    values = _phase_inputs(tmp_path, phase="measure", mode="gpu", deadline=1)
    monkeypatch.setattr(control, "EXTERNAL_OUTPUT_ROOT", values["external_root"])
    clock = FakeClock()
    spawned = []

    def popen_factory(command, **kwargs):
        process = FakeGuardProcess(command, clock=clock, timeout=False, phase_mode="gpu", queue_delay=90)
        spawned.append(process)
        return process

    receipt = control.run_a35_resource_phase(
        **{key: value for key, value in values.items() if key not in {"external_root", "source_file", "config_file", "run_root"}},
        popen_factory=popen_factory,
        clock=clock,
        sleep=clock.sleep,
        identity_reader=lambda _pid: 445566,
        pidfd_open=lambda _pid, _flags: 91,
        pidfd_send=lambda _fd, _sig: pytest.fail("GPU queue must not be timed out"),
        controller_limits=None,
    )

    assert clock.now >= 190
    assert receipt["admission_started_monotonic_seconds"] < 190
    assert receipt["phase_start_marker"]["monotonic_seconds"] >= 190
    assert receipt["elapsed_monotonic_seconds"] < receipt["budget_seconds"]


def test_compute_deadline_sends_one_pidfd_sigterm_and_keeps_failure_receipt(tmp_path, monkeypatch):
    values = _phase_inputs(tmp_path, phase="prepare", mode="cpu", deadline=1)
    monkeypatch.setattr(control, "EXTERNAL_OUTPUT_ROOT", values["external_root"])
    clock = FakeClock()
    spawned = []

    def popen_factory(command, **kwargs):
        process = FakeGuardProcess(command, clock=clock, timeout=True, phase_mode="cpu")
        spawned.append(process)
        return process

    with pytest.raises(control.PhaseControlError, match="deadline"):
        control.run_a35_resource_phase(
            **{key: value for key, value in values.items() if key not in {"external_root", "source_file", "config_file", "run_root"}},
            popen_factory=popen_factory,
            clock=clock,
            sleep=clock.sleep,
            identity_reader=lambda _pid: 445566,
            pidfd_open=lambda _pid, _flags: 91,
            pidfd_send=lambda fd, signum: spawned[0].on_signal(fd, signum),
            cleanup_grace_seconds=2,
            startup_seconds=2,
            controller_limits=None,
        )

    process = spawned[0]
    failure = json.loads(Path(values["deadline_receipt_path"]).read_text(encoding="utf-8"))
    assert process.signal_received == [signal.SIGTERM]
    assert failure["state"] == "deadline_exceeded"
    assert failure["timed_out"] is True
    assert failure["completed_before_deadline"] is False
    assert failure["guard_terminal"]["cleanup_verified"] is True
    assert failure["phase_start_marker"]["name"] == "payload_started"


@pytest.mark.parametrize("failure_point", ["pidfd-open", "starttime"])
def test_startup_exception_recovers_owned_pidfd_pair_and_cleans_guard(tmp_path, monkeypatch, failure_point):
    values = _phase_inputs(tmp_path, phase="prepare", mode="cpu")
    monkeypatch.setattr(control, "EXTERNAL_OUTPUT_ROOT", values["external_root"])
    clock = FakeClock()
    spawned = []
    open_calls = 0
    identity_calls = 0
    signalled = []

    def popen_factory(command, **kwargs):
        process = FakeGuardProcess(command, clock=clock, timeout=True, phase_mode="cpu")
        spawned.append(process)
        return process

    def pidfd_open(_pid, _flags):
        nonlocal open_calls
        open_calls += 1
        if failure_point == "pidfd-open" and open_calls == 1:
            raise OSError("transient pidfd_open failure")
        return 91

    def identity_reader(_pid):
        nonlocal identity_calls
        identity_calls += 1
        if failure_point == "starttime" and identity_calls == 1:
            raise OSError("transient starttime failure")
        return 445566

    def pidfd_send(fd, signum):
        signalled.append(signum)
        spawned[0].on_signal(fd, signum)

    with pytest.raises(control.PhaseControlError, match="transient"):
        control.run_a35_resource_phase(
            **{
                key: value
                for key, value in values.items()
                if key not in {"external_root", "source_file", "config_file", "run_root"}
            },
            popen_factory=popen_factory,
            clock=clock,
            sleep=clock.sleep,
            identity_reader=identity_reader,
            pidfd_open=pidfd_open,
            pidfd_send=pidfd_send,
            cleanup_grace_seconds=2,
            controller_limits=None,
        )

    failure = json.loads(Path(values["deadline_receipt_path"]).read_text(encoding="utf-8"))
    assert signalled == [signal.SIGTERM]
    assert failure["supervisor"] == {"pid": spawned[0].pid, "starttime": 445566}
    assert failure["guard_terminal"]["cleanup_verified"] is True


def _adapter_request(tmp_path: Path, *, mode: str, gpu_uuid: str | None = None) -> tuple[Path, dict, Path]:
    values = _phase_inputs(tmp_path, phase="prepare" if mode == "cpu" else "measure", mode=mode)
    external = values["external_root"]
    guard = Path(values["guard_output_dir"])
    markers = guard / "phase_markers"
    guard.mkdir(parents=True)
    source = Path(values["source_file"])
    config = Path(values["config_file"])
    argv = values["resource_cli"]
    request = {
        "schema": "a35-phase-adapter-request-v1",
        "phase": values["phase"],
        "mode": mode,
        "resource_cli": argv,
        "resource_cli_sha256": control.sha256_json(argv),
        "source_root": str(source.parent),
        "resource_script": str(source),
        "resource_script_sha256": control._sha256_file(source),
        "config_path": str(config),
        "config_sha256": control._sha256_file(config),
        "storage_root": values["storage_root"],
        "runtime_root": values["runtime_root"],
        "guard_output_dir": str(guard),
        "phase_report_path": values["phase_report_path"],
        "deadline_seconds": values["deadline_seconds"],
        "guard_payload_command_sha256": "a" * 64,
        "marker_dir": str(markers),
        "marker_paths": {
            "payload_started": str(markers / "payload_started.json"),
            "admission_started": str(markers / "admission_started.json"),
            "admission_completed": str(markers / "admission_completed.json"),
            "compute_started": str(markers / "compute_started.json"),
        },
        "claim_root": None if mode == "cpu" else values["claim_root"],
        "gpu_uuid": None if mode == "cpu" else (gpu_uuid or values["gpu_uuid"]),
    }
    request_path = external / "adapter-request.json"
    control._write_json_exclusive(request_path, request)
    return request_path, request, markers


def test_cpu_adapter_writes_exclusive_payload_marker_and_execs_fixed_argv(tmp_path, monkeypatch):
    request_path, request, markers = _adapter_request(tmp_path, mode="cpu")
    monkeypatch.chdir(tmp_path)
    observed = {}

    def intercept_exec(executable, argv, env):
        observed.update(executable=executable, argv=list(argv), env=dict(env))
        raise ExecIntercept

    with pytest.raises(ExecIntercept):
        control.run_adapter_request(
            request_path,
            exec_fn=intercept_exec,
            clock=lambda: 123.5,
            expected_request_sha256=control._sha256_file(request_path),
        )

    marker = json.loads((markers / "payload_started.json").read_text(encoding="utf-8"))
    assert set(marker) == {"name", "pid", "starttime", "command_sha256", "monotonic_seconds"}
    assert marker["name"] == "payload_started"
    assert marker["command_sha256"] == request["resource_cli_sha256"]
    assert marker["monotonic_seconds"] == 123.5
    assert observed["argv"] == request["resource_cli"]
    assert observed["executable"] == sys.executable
    assert observed["env"]["SPECEMBEDDING_CONFIG"] == request["config_path"]


@pytest.mark.parametrize("physical_index", [0, 1])
def test_gpu_adapter_claims_uuid_and_keeps_claim_fd_inheritable_through_exec(tmp_path, monkeypatch, physical_index):
    expected_uuid = f"GPU-synthetic-{physical_index}"
    request_path, request, markers = _adapter_request(tmp_path, mode="gpu", gpu_uuid=expected_uuid)
    monkeypatch.chdir(tmp_path)
    claim_file = tmp_path / "claim.fd"
    fd = os.open(claim_file, os.O_RDWR | os.O_CREAT, 0o600)

    class FakeClaim:
        closed = False
        released = False

        def __init__(self):
            self.fd = fd
            self.index = physical_index

        def release(self, _payload=None):
            self.released = True
            self.closed = True
            os.close(self.fd)

    claim = FakeClaim()
    observed = {}

    def pin_physical_pool(gpus):
        observed["pin_indices"] = list(gpus)
        return {"0": "GPU-synthetic-0", "1": "GPU-synthetic-1"}

    def wait_claim(gpus, settings, pinned, claim_root, owner, *, wait_for_any_gpu_fn, snapshot_fn):
        observed.update(
            gpus=list(gpus),
            settings=(settings.min_free_mib, settings.max_utilization, settings.poll_seconds, settings.hold_seconds),
            pinned=dict(pinned),
            claim_root=claim_root,
            owner=dict(owner),
            wait_fn=wait_for_any_gpu_fn,
            snapshot_fn=snapshot_fn,
        )
        return claim, {
            "index": physical_index,
            "uuid": request["gpu_uuid"],
            "memory_free_mib": 24206,
            "utilization_gpu_pct": 0,
        }

    def intercept_exec(executable, argv, env):
        observed.update(executable=executable, argv=list(argv), env=dict(env), claim_inheritable=os.get_inheritable(fd))
        raise ExecIntercept

    with pytest.raises(ExecIntercept):
        control.run_adapter_request(
            request_path,
            exec_fn=intercept_exec,
            clock=lambda: 200.0,
            pin_pool_fn=pin_physical_pool,
            wait_for_stage_gpu_claim_fn=wait_claim,
            wait_for_any_gpu_fn=lambda *_a, **_kw: None,
            snapshot_fn=lambda *_a, **_kw: None,
            expected_request_sha256=control._sha256_file(request_path),
        )

    assert observed["pin_indices"] == [0, 1]
    assert observed["gpus"] == [physical_index]
    assert observed["settings"] == (24000, 100, 30, 120)
    assert observed["pinned"] == {str(physical_index): expected_uuid}
    assert observed["claim_root"] == request["claim_root"]
    assert observed["claim_inheritable"] is True
    assert observed["env"]["CUDA_VISIBLE_DEVICES"] == request["gpu_uuid"]
    assert observed["env"]["SPECEMBEDDING_EXPECTED_CUDA_DEVICE"] == "cuda:0"
    assert observed["env"]["SPECEMBEDDING_EXPECTED_CUDA_UUID"] == request["gpu_uuid"]
    binding = json.loads((Path(request["guard_output_dir"]) / "gpu_binding.json").read_text(encoding="utf-8"))
    assert binding["physical_index"] == physical_index
    assert binding["physical_uuid"] == request["gpu_uuid"]
    assert binding["logical_device"] == "cuda:0"
    assert binding["min_free_mib"] == 24000
    assert binding["final_memory_free_mib"] == 24206
    assert binding["resource_cli_sha256"] == request["resource_cli_sha256"]
    assert json.loads((markers / "compute_started.json").read_text(encoding="utf-8"))["name"] == "compute_started"
    assert claim.released is True  # The mocked exec raised; the production successful exec never returns here.


def test_gpu_adapter_pins_only_selected_card_for_public_pool_waiter(tmp_path, monkeypatch):
    from SpecEmbedding.utils.gpu_pool import wait_for_any_gpu
    from SpecEmbedding.utils.gpu_stage_claim import wait_for_stage_gpu_claim

    request_path, request, _markers = _adapter_request(
        tmp_path, mode="gpu", gpu_uuid="GPU-synthetic-1",
    )
    monkeypatch.chdir(tmp_path)
    Path(request["claim_root"]).chmod(0o700)
    clock = FakeClock()
    clock.now = 200.0
    slept = []
    observed = {}

    def snapshot(device, **_kwargs):
        observed.setdefault("snapshot_devices", []).append(device)
        assert device == "cuda:1"
        return {
            "index": 1,
            "uuid": "GPU-synthetic-1",
            "memory_free_mib": 24206,
            "utilization_gpu_pct": 0,
        }, "synthetic snapshot"

    def synthetic_sleep(seconds):
        slept.append(seconds)
        clock.sleep(seconds)

    def public_waiter(gpus, settings, pinned, *, snapshot):
        observed.update(
            gpus=list(gpus),
            pinned=dict(pinned),
            settings=(settings.min_free_mib, settings.max_utilization,
                      settings.poll_seconds, settings.hold_seconds),
        )
        return wait_for_any_gpu(
            gpus, settings, pinned,
            clock=clock, sleep=synthetic_sleep, snapshot=snapshot,
        )

    def intercept_exec(_executable, _argv, env):
        observed["env"] = dict(env)
        raise ExecIntercept

    with pytest.raises(ExecIntercept):
        control.run_adapter_request(
            request_path,
            exec_fn=intercept_exec,
            clock=clock,
            pin_pool_fn=lambda gpus: {"0": "GPU-synthetic-0", "1": "GPU-synthetic-1"},
            wait_for_stage_gpu_claim_fn=wait_for_stage_gpu_claim,
            wait_for_any_gpu_fn=public_waiter,
            snapshot_fn=snapshot,
            expected_request_sha256=control._sha256_file(request_path),
        )

    assert observed["gpus"] == [1]
    assert observed["pinned"] == {"1": "GPU-synthetic-1"}
    assert observed["settings"] == (24000, 100, 30, 120)
    assert slept == [30.0, 30.0, 30.0, 30.0]
    assert observed["snapshot_devices"]
    assert set(observed["snapshot_devices"]) == {"cuda:1"}
    assert observed["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-synthetic-1"
    assert observed["env"]["SPECEMBEDDING_EXPECTED_CUDA_DEVICE"] == "cuda:0"
    assert clock.now >= 320.0
    binding = json.loads((Path(request["guard_output_dir"]) / "gpu_binding.json").read_text(encoding="utf-8"))
    assert binding["physical_index"] == 1
    assert binding["physical_uuid"] == "GPU-synthetic-1"


def test_gpu_adapter_rejects_uuid_missing_from_physical_inventory(tmp_path):
    request_path, request, _markers = _adapter_request(
        tmp_path, mode="gpu", gpu_uuid="GPU-synthetic-absent",
    )
    with pytest.raises(control.PhaseControlError, match="absent or ambiguous"):
        control.run_adapter_request(
            request_path,
            exec_fn=lambda *_args: pytest.fail("unmapped GPU UUID must not exec"),
            pin_pool_fn=lambda _gpus: {"0": "GPU-synthetic-0", "1": "GPU-synthetic-1"},
            wait_for_stage_gpu_claim_fn=lambda *_args, **_kwargs: pytest.fail("UUID must be mapped before claim"),
            wait_for_any_gpu_fn=lambda *_args, **_kwargs: None,
            snapshot_fn=lambda *_args, **_kwargs: None,
            expected_request_sha256=control._sha256_file(request_path),
        )
    assert not (Path(request["guard_output_dir"]) / "gpu_binding.json").exists()


def test_adapter_rejects_request_changed_after_controller_binding(tmp_path):
    request_path, request, _markers = _adapter_request(tmp_path, mode="cpu")
    request["deadline_seconds"] += 1
    request_path.write_text(json.dumps(request), encoding="utf-8")

    with pytest.raises(control.PhaseControlError, match="SHA-256"):
        control.run_adapter_request(
            request_path,
            exec_fn=lambda *_args: pytest.fail("tampered adapter request must not exec"),
            expected_request_sha256="0" * 64,
        )


@pytest.mark.parametrize(
    "mutation",
    ["phase", "duplicate-config", "missing-baseline", "duplicate-baseline", "deadline-upper-bound"],
)
def test_resource_cli_rejects_phase_mismatch_and_duplicate_bound_options(tmp_path, monkeypatch, mutation):
    deadline = 3601 if mutation == "deadline-upper-bound" else 10
    values = _phase_inputs(tmp_path, phase="prepare", mode="cpu", deadline=deadline)
    monkeypatch.setattr(control, "EXTERNAL_OUTPUT_ROOT", values["external_root"])
    command = list(values["resource_cli"])
    expected_message = "phase|occur exactly once|baseline evidence|deadline"
    if mutation == "phase":
        command[2] = "measure"
    else:
        if mutation == "duplicate-config":
            command.extend(["--config", values["config_path"]])
        elif mutation in {"missing-baseline", "duplicate-baseline"}:
            option = "--baseline-verification"
            index = command.index(option)
            if mutation == "missing-baseline":
                del command[index : index + 2]
            else:
                command.extend([option, command[index + 1]])
        elif mutation == "deadline-upper-bound":
            pass
    values["resource_cli"] = command

    with pytest.raises(control.PhaseControlError, match=expected_message):
        control.run_a35_resource_phase(
            **{
                key: value
                for key, value in values.items()
                if key not in {"external_root", "source_file", "config_file", "run_root"}
            },
            popen_factory=lambda *_args, **_kwargs: pytest.fail("invalid argv must fail before Popen"),
            controller_limits=None,
        )


def test_phase_budget_is_pinned_before_guard_spawn(tmp_path, monkeypatch):
    values = _phase_inputs(tmp_path, phase="prepare", mode="cpu")
    monkeypatch.setattr(control, "EXTERNAL_OUTPUT_ROOT", values["external_root"])
    values["memory_budget"]["task_rss_stop_bytes"] += control.MIB

    with pytest.raises(control.PhaseControlError, match="registered prepare A35 phase profile"):
        control.run_a35_resource_phase(
            **{
                key: value
                for key, value in values.items()
                if key not in {"external_root", "source_file", "config_file", "run_root"}
            },
            popen_factory=lambda *_args, **_kwargs: pytest.fail("tampered budget must fail before Popen"),
            controller_limits=None,
        )


def _real_controller_case(tmp_path: Path, *, hang: bool, deadline: int) -> dict:
    external = tmp_path / "external"
    source_root = external / "source"
    source_root.mkdir(parents=True)
    config_path = _touch(external / "params.yaml", "model: synthetic\n")
    storage_root = external / "storage"
    storage_root.mkdir()
    audit_root = external / "audit"
    (audit_root / "guards").mkdir(parents=True)
    (audit_root / "deadlines").mkdir()
    run_root = external / "resource_probe"
    guard_output = audit_root / "guards" / "prepare"
    receipt_path = audit_root / "deadlines" / "prepare.json"
    script_path = _touch(
        source_root / "probe_a35_ce_resources.py",
        textwrap.dedent(
            """
            import hashlib
            import json
            import os
            import resource
            import signal
            import sys
            import time
            from pathlib import Path

            def flag(name):
                index = sys.argv.index(name)
                return sys.argv[index + 1]

            phase = sys.argv[1]
            run_root = Path(flag("--run-root"))
            deadline = int(flag("--deadline-seconds"))
            guard_output_dir = str(Path(flag("--guard-output-dir")).resolve())
            runtime_root = Path(os.environ["SPECEMBEDDING_RUNTIME_ROOT"])
            runtime_root.mkdir(parents=True, exist_ok=True)
            if "--hang" in sys.argv:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                while True:
                    time.sleep(0.1)

            raw_stat = Path(f"/proc/{os.getpid()}/stat").read_bytes()
            close = raw_stat.rfind(b")")
            starttime = int(raw_stat[close + 2 :].split()[19])
            argv = [sys.executable, sys.argv[0], *sys.argv[1:]]
            report = {
                "schema": "a35-resource-phase-v1",
                "phase": phase,
                "state": "complete",
                "run_root": str(run_root.resolve()),
                "guard_output_dir": guard_output_dir,
                "phase_deadline_seconds": deadline,
                "guard_context": {"pid": os.getpid(), "starttime": starttime, "session_id": os.getpid()},
                "payload_command": argv,
                "payload_command_sha256": hashlib.sha256(
                    json.dumps(argv, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                ).hexdigest(),
            }
            report_path = run_root / "phases" / f"{phase}.json"
            report_path.parent.mkdir(parents=True, exist_ok=False)
            with report_path.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, sort_keys=True)
            result = {
                "runtime_root": str(runtime_root),
                "rlimit_as": list(resource.getrlimit(resource.RLIMIT_AS)),
                "rlimit_data": list(resource.getrlimit(resource.RLIMIT_DATA)),
            }
            with (run_root / "tiny-payload.json").open("x", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True)
            """
        ),
    )
    repo_root = Path(__file__).resolve().parents[1]
    memory_runner_shim = _touch(
        external / "memory-runner-test-shim.py",
        textwrap.dedent(
            f"""
            import sys
            from pathlib import Path

            sys.path.insert(0, {str(repo_root)!r})
            import run_with_memory_budget

            run_with_memory_budget._production_output_path = lambda value: Path(value).expanduser().resolve()
            raise SystemExit(run_with_memory_budget.main())
            """
        ),
    )
    argv = [
        sys.executable,
        str(script_path),
        "prepare",
        "--config",
        str(config_path),
        "--run-root",
        str(run_root),
        "--guard-output-dir",
        str(guard_output),
        "--deadline-seconds",
        str(deadline),
    ]
    for option, name in (
        ("--baseline-decision", "baseline-decision.json"),
        ("--baseline-audit", "baseline-audit.json"),
        ("--baseline-verification", "baseline-verification.json"),
    ):
        argv.extend([option, str(_touch(external / name))])
    if hang:
        argv.append("--hang")
    return {
        "phase": "prepare",
        "mode": "cpu",
        "resource_cli": argv,
        "storage_root": str(storage_root),
        "runtime_root": str(storage_root / "runtime"),
        "source_root": str(source_root),
        "config_path": str(config_path),
        "guard_output_dir": str(guard_output),
        "deadline_receipt_path": str(receipt_path),
        "deadline_seconds": deadline,
        "memory_budget": {
            "main_as_bytes": 2048 * control.MIB,
            "main_data_bytes": 1024 * control.MIB,
            "task_rss_stop_bytes": 3072 * control.MIB,
            "min_host_available_bytes": 1 * control.MIB,
            "max_owned_children": 0,
            "worker_data_bytes": None,
        },
        "phase_report_path": str(run_root / "phases" / "prepare.json"),
        "run_root": str(run_root),
        "claim_root": None,
        "gpu_uuid": None,
        "external_output_root": str(external),
        "driver_result_path": str(external / "driver-result.json"),
        "memory_runner_shim": str(memory_runner_shim),
    }


def _run_real_controller(tmp_path: Path, *, hang: bool, deadline: int = 10) -> tuple[dict, dict]:
    values = _real_controller_case(tmp_path, hang=hang, deadline=deadline)
    request_path = Path(values["external_output_root"]) / "control-request.json"
    request_path.write_text(json.dumps(values), encoding="utf-8")
    driver = textwrap.dedent(
        """
        import json
        import resource
        import sys
        from pathlib import Path
        from SpecEmbedding.utils import a35_phase_control as control

        request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        external_root = Path(request.pop("external_output_root"))
        result_path = Path(request.pop("driver_result_path"))
        memory_runner_shim = Path(request.pop("memory_runner_shim"))
        request.pop("run_root")
        control.EXTERNAL_OUTPUT_ROOT = external_root
        test_budget = request["memory_budget"]
        control._PHASE_MEMORY_BUDGETS["prepare"] = test_budget
        request["memory_runner_path"] = str(memory_runner_shim)
        try:
            receipt = control.run_a35_resource_phase(**request)
            result = {"ok": True, "receipt": receipt}
        except control.PhaseControlError as error:
            result = {"ok": False, "error": str(error)}
        result["controller_rlimit_as"] = list(resource.getrlimit(resource.RLIMIT_AS))
        result["controller_rlimit_data"] = list(resource.getrlimit(resource.RLIMIT_DATA))
        result_path.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
        """
    )
    repo_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-c", driver, str(request_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=90,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(repo_root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        },
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads(Path(values["driver_result_path"]).read_text(encoding="utf-8"))
    return values, result


def test_real_cpu_phase_uses_guard_storage_adapter_and_caps_only_controller(tmp_path, monkeypatch):
    values, result = _run_real_controller(tmp_path, hang=False)
    assert result["ok"] is True, result
    assert result["controller_rlimit_as"] == [256 * control.MIB, 256 * control.MIB]
    assert result["controller_rlimit_data"] == [128 * control.MIB, 128 * control.MIB]
    tiny = json.loads((Path(values["run_root"]) / "tiny-payload.json").read_text(encoding="utf-8"))
    assert tiny["rlimit_as"] == [2048 * control.MIB, 2048 * control.MIB]
    assert tiny["rlimit_data"] == [1024 * control.MIB, 1024 * control.MIB]
    assert tiny["runtime_root"] == values["runtime_root"]
    receipt = json.loads(Path(values["deadline_receipt_path"]).read_text(encoding="utf-8"))
    assert receipt["state"] == "completed_before_deadline"
    assert receipt["guard_terminal"]["cleanup_verified"] is True
    from types import SimpleNamespace

    from SpecEmbedding.utils import a35_ce_resource_probe as probe

    monkeypatch.setattr(probe, "phase_budget", lambda _phase: values["memory_budget"])
    seal = probe.seal_phase(
        SimpleNamespace(
            phase="prepare",
            run_root=str(Path(values["phase_report_path"]).parent.parent),
            guard_output_dir=values["guard_output_dir"],
            deadline_receipt=values["deadline_receipt_path"],
        )
    )
    assert seal["deadline_binding"]["state"] == "verified_external_deadline_receipt"
    assert seal["deadline_binding"]["resource_cli"] == receipt["resource_cli"]


def test_real_cpu_deadline_uses_pidfd_and_waits_for_guard_cleanup(tmp_path):
    values, result = _run_real_controller(tmp_path, hang=True, deadline=2)
    assert result["ok"] is False
    assert "deadline" in result["error"].lower()
    failure = json.loads(Path(values["deadline_receipt_path"]).read_text(encoding="utf-8"))
    assert failure["state"] == "deadline_exceeded"
    assert failure["timed_out"] is True
    assert failure["guard_terminal"] is not None
    assert failure["guard_terminal"]["cleanup_verified"] is True
    assert failure["guard_terminal"]["payload_exit_code"] != 0
    assert result["controller_rlimit_as"] == [256 * control.MIB, 256 * control.MIB]
    assert result["controller_rlimit_data"] == [128 * control.MIB, 128 * control.MIB]
