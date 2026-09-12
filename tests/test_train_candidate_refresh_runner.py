"""Synthetic tests for the D33 one-shot GPU orchestration boundary."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from SpecEmbedding.utils.gpu_pool import wait_for_any_gpu
from SpecEmbedding.utils.train_candidate_refresh_runner import (
    EXPECTED_GPU_SETTINGS,
    BlockGuard,
    GPUSettings,
    GuardedGPUUnavailable,
    PreflightBinding,
    _claim_queue,
    _guard_snapshot_factory,
    _proc_identity,
    guard_status,
    load_gpu_settings,
    parse_block_guards,
    run_train_candidate_refresh_runner,
)


def _gpu_state(index: int):
    return {
        "index": index,
        "uuid": f"GPU-{index}",
        "utilization_gpu_pct": 0,
        "memory_free_mib": 24000,
    }


def _settings():
    return SimpleNamespace(**EXPECTED_GPU_SETTINGS)


def test_blocked_gpu_does_not_accumulate_hold_time(monkeypatch):
    elapsed = [0]
    guard = BlockGuard(gpu=0, pid=123, starttime="77")

    def identity(pid):
        return {"pid": str(pid), "state": "R", "starttime": "77"} if elapsed[0] < 20 else None

    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity", identity
    )

    def snapshot(device, **_kwargs):
        return _gpu_state(int(device.rsplit(":", 1)[1])), ""

    guarded = _guard_snapshot_factory((guard,), snapshot)
    original, _ = snapshot("cuda:0")
    with pytest.raises(GuardedGPUUnavailable, match="GPU 0 blocked by PID 123.*util=0% free=24000 MiB"):
        guarded("cuda:0")
    unchanged, _ = snapshot("cuda:0")
    assert unchanged == original

    def sleep(seconds):
        elapsed[0] += seconds

    settings = SimpleNamespace(min_free_mib=20_000, max_utilization=100, poll_seconds=10, hold_seconds=20)
    selected = wait_for_any_gpu(
        [0, 1], settings, {"0": "GPU-0", "1": "GPU-1"},
        snapshot=guarded,
        clock=lambda: elapsed[0], sleep=sleep,
    )
    assert selected["index"] == 1
    assert elapsed[0] == 20


@pytest.mark.parametrize(
    "identity,active",
    [
        ({"pid": "123", "state": "Z", "starttime": "77"}, False),
        ({"pid": "123", "state": "R", "starttime": "78"}, False),
        (None, False),
        ({"pid": "123", "state": "S", "starttime": "77"}, True),
    ],
)
def test_guard_rejects_zombie_and_pid_reuse(monkeypatch, identity, active):
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity", lambda _pid: identity
    )
    result = guard_status(BlockGuard(gpu=1, pid=123, starttime="77"))
    assert result["active"] is active


def test_proc_identity_rejects_permission_and_malformed_stat(monkeypatch):
    monkeypatch.setattr(
        Path, "read_text", lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError("denied")),
    )
    with pytest.raises(PermissionError, match="denied"):
        _proc_identity(123)

    monkeypatch.setattr(Path, "read_text", lambda *_args, **_kwargs: "not a proc stat")
    with pytest.raises(ValueError, match="Malformed /proc/123/stat"):
        _proc_identity(123)


def test_guard_parser_rejects_unknown_or_duplicate_gpu():
    assert parse_block_guards(["1:123:77"], [0, 1]) == (BlockGuard(1, 123, "77"),)
    with pytest.raises(ValueError, match="expected GPU:PID:STARTTIME"):
        parse_block_guards(["1:123"], [0, 1])
    with pytest.raises(ValueError, match="Invalid"):
        parse_block_guards(["2:123:77"], [0, 1])
    with pytest.raises(ValueError, match="Multiple"):
        parse_block_guards(["1:123:77", "1:124:88"], [0, 1])


def test_load_gpu_settings_uses_fixed_fulltrain_values(tmp_path):
    params = tmp_path / "gpu_params.yaml"
    params.write_text(
        "fulltrain:\n"
        "  min_free_mib: 10000\n"
        "  max_utilization: 100\n"
        "  poll_seconds: 30\n"
        "  hold_seconds: 120\n",
        encoding="utf-8",
    )
    assert load_gpu_settings(params) == GPUSettings(**EXPECTED_GPU_SETTINGS)
    params.write_text(params.read_text(encoding="utf-8").replace("10000", "9999"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="differ from the fixed protocol"):
        load_gpu_settings(params)


def test_claim_rejects_existing_output_and_claim_without_touching_sentinel(tmp_path):
    output = tmp_path / "queue"
    claim = _claim_queue(output)
    assert output.is_dir() and Path(claim["path"]).is_file()
    (output / "sentinel").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="existing or partial output"):
        _claim_queue(output)
    assert (output / "sentinel").read_text(encoding="utf-8") == "keep"

    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "sentinel").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="existing or partial output"):
        _claim_queue(existing)
    assert not (tmp_path / "existing.d33.runner.claim.json").exists()


def _fake_binding(tmp_path: Path) -> PreflightBinding:
    source = tmp_path / "fixed-source"
    source.mkdir()
    paths = {
        "checkpoint": tmp_path / "checkpoint.pth",
        "candidate_metadata": tmp_path / "metadata.pkl",
        "dataset_manifest": tmp_path / "data" / "dataset_manifest.json",
        "graph_preparation": tmp_path / "graph-cache" / "preparation.json",
        "decision": tmp_path / "decision.json",
        "params": tmp_path / "params.yaml",
    }
    dependency_paths = {"entry": source / "measure_train_candidate_refresh.py", "params": paths["params"]}
    return PreflightBinding(
        receipt_path=tmp_path / "preflight.json", receipt_sha256="r" * 64,
        source=source, source_commit="278a44493d5cb02d090d8e933a8a334949000049",
        input_paths=paths, input_sha256={key: "i" * 64 for key in paths},
        dependency_paths=dependency_paths, dependency_sha256={key: "d" * 64 for key in dependency_paths},
        entry=dependency_paths["entry"], checkpoint=paths["checkpoint"], metadata=paths["candidate_metadata"],
        data_path=paths["dataset_manifest"].parent, graph_cache=paths["graph_preparation"].parent,
        decision=paths["decision"], params=paths["params"],
    )


class _FakeChild:
    pid = 4567

    def __init__(self, return_code):
        self.returncode = return_code

    def wait(self):
        return self.returncode


@pytest.mark.parametrize("return_code", [0, 7])
def test_zero_exit_without_complete_receipt_and_nonzero_exit_are_failures(tmp_path, monkeypatch, return_code):
    binding = _fake_binding(tmp_path)
    settings = GPUSettings(**EXPECTED_GPU_SETTINGS)
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_preflight_binding", lambda *_args: binding
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_gpu_settings", lambda _path: settings
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.verify_binding",
        lambda _binding: {"source": {"clean": True}, "input_sha256": {}, "dependency_sha256": {}, "receipt_sha256": "r" * 64},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.pin_pool", lambda _gpus: {"0": "GPU-0", "1": "GPU-1"}
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.wait_for_any_gpu",
        lambda *_args, **_kwargs: {**_gpu_state(0), "name": "synthetic"},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity",
        lambda _pid: {"pid": "4567", "state": "R", "starttime": "88"},
    )
    seen = {}

    def fake_popen(command, **kwargs):
        seen["command"] = command
        seen["cwd"] = kwargs["cwd"]
        seen["env"] = kwargs["env"]
        return _FakeChild(return_code)

    with pytest.raises(RuntimeError, match="without a receipt|code 7"):
        run_train_candidate_refresh_runner(
            preflight_receipt=binding.receipt_path, source=binding.source, output=tmp_path / f"queue-{return_code}",
            gpus=[0, 1], popen_factory=fake_popen,
        )
    output = tmp_path / f"queue-{return_code}"
    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["child"]["exit_code"] == return_code
    assert status["command"][status["command"].index("--device") + 1] == "cuda:0"
    assert seen["cwd"] == str(binding.source)
    assert seen["env"]["SPECEMBEDDING_CONFIG"] == str(binding.params)
    assert seen["env"]["PYTHONPATH"] == str(binding.source)
    assert (output / "child.stderr.log").is_file()
    assert not (output / "measurement" / "measurement.json").exists()


def test_complete_child_receipt_is_required_for_success(tmp_path, monkeypatch):
    binding = _fake_binding(tmp_path)
    settings = GPUSettings(**EXPECTED_GPU_SETTINGS)
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_preflight_binding", lambda *_args: binding
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_gpu_settings", lambda _path: settings
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.verify_binding",
        lambda _binding: {"source": {"clean": True}, "input_sha256": {},
                          "dependency_sha256": {}, "receipt_sha256": "r" * 64},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.pin_pool", lambda _gpus: {"0": "GPU-0"}
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.wait_for_any_gpu",
        lambda *_args, **_kwargs: {**_gpu_state(0), "name": "synthetic"},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity",
        lambda _pid: {"pid": "4567", "state": "R", "starttime": "88"},
    )

    def fake_popen(command, **_kwargs):
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        (output / "measurement.json").write_text(
            json.dumps({
                "state": "complete_train_candidate_refresh_measurement",
                "measurement_complete": True,
            }) + "\n",
            encoding="utf-8",
        )
        return _FakeChild(0)

    status = run_train_candidate_refresh_runner(
        preflight_receipt=binding.receipt_path, source=binding.source,
        output=tmp_path / "complete", gpus=[0], popen_factory=fake_popen,
    )
    assert status["state"] == "complete"
    assert status["measurement_receipt"]["state"] == "complete_train_candidate_refresh_measurement"
    assert status["measurement_receipt"]["measurement_complete"] is True
    assert (tmp_path / "complete/status.json").is_file()


def test_child_identity_error_preserves_pid_and_waits_for_exit(tmp_path, monkeypatch):
    binding = _fake_binding(tmp_path)
    settings = GPUSettings(**EXPECTED_GPU_SETTINGS)
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_preflight_binding", lambda *_args: binding
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_gpu_settings", lambda _path: settings
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.verify_binding",
        lambda _binding: {"source": {"clean": True}, "input_sha256": {},
                          "dependency_sha256": {}, "receipt_sha256": "r" * 64},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.pin_pool", lambda _gpus: {"0": "GPU-0"}
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.wait_for_any_gpu",
        lambda *_args, **_kwargs: {**_gpu_state(0), "name": "synthetic"},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity",
        lambda _pid: (_ for _ in ()).throw(PermissionError("identity denied")),
    )

    class IdentityErrorChild:
        pid = 4567

        def __init__(self):
            self.wait_calls = 0
            self.saw_pid_before_wait = False

        def wait(self):
            self.wait_calls += 1
            payload = json.loads((tmp_path / "identity-error/status.json").read_text(encoding="utf-8"))
            self.saw_pid_before_wait = payload["child"]["pid"] == self.pid
            return 9

    child = IdentityErrorChild()

    def fake_popen(*_args, **_kwargs):
        return child

    with pytest.raises(RuntimeError, match="Cannot verify measurement child identity"):
        run_train_candidate_refresh_runner(
            preflight_receipt=binding.receipt_path, source=binding.source,
            output=tmp_path / "identity-error", gpus=[0], popen_factory=fake_popen,
        )
    status = json.loads((tmp_path / "identity-error/status.json").read_text(encoding="utf-8"))
    assert child.wait_calls == 1
    assert child.saw_pid_before_wait is True
    assert status["state"] == "failed"
    assert status["child"]["pid"] == child.pid
    assert status["child"]["identity_error"]["type"] == "PermissionError"
    assert status["child"]["exit_code"] == 9


def test_active_guard_on_other_gpu_does_not_block_selected_gpu(tmp_path, monkeypatch):
    binding = _fake_binding(tmp_path)
    settings = GPUSettings(min_free_mib=20_000, max_utilization=100, poll_seconds=1, hold_seconds=0)
    snapshots = []
    child_calls = []
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_preflight_binding", lambda *_args: binding
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_gpu_settings", lambda _path: settings
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.verify_binding",
        lambda _binding: {"source": {"clean": True}, "input_sha256": {},
                          "dependency_sha256": {}, "receipt_sha256": "r" * 64},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.pin_pool",
        lambda _gpus: {"0": "GPU-0", "1": "GPU-1"},
    )

    def identity(pid):
        if pid == 999:
            return {"pid": "999", "state": "R", "starttime": "77"}
        return {"pid": str(pid), "state": "R", "starttime": "88"}

    monkeypatch.setattr("SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity", identity)

    def snapshot(device, **_kwargs):
        index = int(device.rsplit(":", 1)[1])
        snapshots.append(index)
        return _gpu_state(index), ""

    monkeypatch.setattr("SpecEmbedding.utils.train_candidate_refresh_runner.gpu_snapshot", snapshot)

    def fake_popen(command, **_kwargs):
        child_calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        (output / "measurement.json").write_text(
            json.dumps({
                "state": "complete_train_candidate_refresh_measurement",
                "measurement_complete": True,
            }) + "\n",
            encoding="utf-8",
        )
        return _FakeChild(0)

    status = run_train_candidate_refresh_runner(
        preflight_receipt=binding.receipt_path, source=binding.source,
        output=tmp_path / "other-card-blocked", gpus=[0, 1],
        block_until_exit=["1:999:77"], popen_factory=fake_popen,
    )
    assert status["state"] == "complete"
    assert status["gpu_selection"]["index"] == 0
    assert len(child_calls) == 1
    assert status["guard_checks"]["before_wait"][0]["active"] is True
    assert all(index in {0, 1} for index in snapshots)
    assert status["guard_checks"]["after_wait"] == []


def test_guard_snapshot_error_does_not_replace_primary_failure(tmp_path, monkeypatch):
    binding = _fake_binding(tmp_path)
    settings = GPUSettings(**EXPECTED_GPU_SETTINGS)
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_preflight_binding", lambda *_args: binding
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_gpu_settings", lambda _path: settings
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.verify_binding",
        lambda _binding: {"source": {"clean": True}, "input_sha256": {},
                          "dependency_sha256": {}, "receipt_sha256": "r" * 64},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.pin_pool", lambda _gpus: {"0": "GPU-0"}
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity",
        lambda _pid: (_ for _ in ()).throw(PermissionError("guard read denied")),
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.wait_for_any_gpu",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("primary wait failure")),
    )

    with pytest.raises(RuntimeError, match="primary wait failure"):
        run_train_candidate_refresh_runner(
            preflight_receipt=binding.receipt_path, source=binding.source,
            output=tmp_path / "guard-error", gpus=[0], block_until_exit=["0:123:77"],
        )
    status = json.loads((tmp_path / "guard-error/status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["error"]["message"] == "primary wait failure"
    assert status["guard_checks"]["after_failure"][0]["reason"] == "guard_check_error"
    assert status["guard_checks"]["after_failure"][0]["error"]["type"] == "PermissionError"


def test_binding_change_after_child_is_failure_and_preserves_logs(tmp_path, monkeypatch):
    binding = _fake_binding(tmp_path)
    settings = GPUSettings(**EXPECTED_GPU_SETTINGS)
    calls = []
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_preflight_binding", lambda *_args: binding
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.load_gpu_settings", lambda _path: settings
    )

    def verify(_binding):
        calls.append(True)
        if len(calls) > 1:
            raise RuntimeError("synthetic bound input changed")
        return {"source": {"clean": True}, "input_sha256": {}, "dependency_sha256": {}, "receipt_sha256": "r" * 64}

    monkeypatch.setattr("SpecEmbedding.utils.train_candidate_refresh_runner.verify_binding", verify)
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.pin_pool", lambda _gpus: {"0": "GPU-0"}
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner.wait_for_any_gpu",
        lambda *_args, **_kwargs: {**_gpu_state(0), "name": "synthetic"},
    )
    monkeypatch.setattr(
        "SpecEmbedding.utils.train_candidate_refresh_runner._proc_identity",
        lambda _pid: {"pid": "4567", "state": "R", "starttime": "88"},
    )

    with pytest.raises(RuntimeError, match="bound input changed"):
        run_train_candidate_refresh_runner(
            preflight_receipt=binding.receipt_path, source=binding.source, output=tmp_path / "changed",
            gpus=[0], popen_factory=lambda *_args, **_kwargs: _FakeChild(0),
        )
    status = json.loads((tmp_path / "changed/status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert (tmp_path / "changed/child.stderr.log").is_file()
