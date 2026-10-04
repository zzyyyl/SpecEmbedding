from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import run_with_memory_limit as memory_cli
from SpecEmbedding.utils.task_memory_guard import (
    GuardError,
    _shared_path_reason,
    parse_proc_cgroup,
    read_process_identity,
    verify_memory_guard,
)

PID = os.getpid()
STARTTIME = 123456


def _stat_line() -> str:
    fields = ["S"] + ["0"] * 19
    fields[19] = str(STARTTIME)
    return f"{PID} (synthetic worker) " + " ".join(fields) + "\n"


def _stat_line_for(pid: int, comm: str, starttime: int) -> str:
    fields = ["S"] + ["0"] * 18 + [str(starttime)]
    return f"{pid} ({comm}) " + " ".join(fields) + "\n"


def _write(root: Path, relative: str, content: str) -> None:
    path = root / relative.lstrip("/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="ascii")


def _proc(root: Path, *, cgroup: str, mountinfo: str) -> None:
    _write(root, "self/stat", _stat_line())
    _write(root, "self/cgroup", cgroup)
    _write(root, "self/mountinfo", mountinfo)


def _v1_fixture(tmp_path: Path, *, shared: bool = False, with_v2: bool = False) -> tuple[Path, str]:
    mountpoint = tmp_path / "memory"
    mountinfo = f"29 23 0:26 / {mountpoint} rw,relatime - cgroup cgroup rw,memory\n"
    cgroup = "5:memory:/specembedding/task-01\n"
    if with_v2:
        unified = tmp_path / "unified"
        mountinfo += f"30 23 0:29 / {unified} rw,relatime - cgroup2 cgroup2 rw\n"
        cgroup += "0::/unrelated\n"
    _proc(tmp_path / "proc", cgroup=cgroup, mountinfo=mountinfo)
    for relative, ram, memsw in (
        ("", "500", "600"),
        ("specembedding", "500", "600"),
        ("specembedding/task-01", "100", "150"),
    ):
        directory = mountpoint / relative
        directory.mkdir(parents=True, exist_ok=True)
        _write(mountpoint, f"{relative}/memory.limit_in_bytes", f"{ram}\n")
        _write(mountpoint, f"{relative}/memory.memsw.limit_in_bytes", f"{memsw}\n")
        _write(mountpoint, f"{relative}/memory.use_hierarchy", "1\n")
        _write(mountpoint, f"{relative}/memory.oom_control", "oom_kill_disable 0\nunder_oom 0\n")
        pids = f"{PID}\n1234\n" if shared and relative == "specembedding/task-01" else f"{PID}\n"
        _write(mountpoint, f"{relative}/cgroup.procs", pids)
    return tmp_path / "proc", "/specembedding/task-01"


def _v2_fixture(tmp_path: Path) -> tuple[Path, str]:
    mountpoint = tmp_path / "unified"
    mountinfo = f"30 23 0:29 / {mountpoint} rw,relatime - cgroup2 cgroup2 rw\n"
    _proc(tmp_path / "proc", cgroup="0::/specembedding/task-02\n", mountinfo=mountinfo)
    for relative, ram, swap in (
        ("", "800", "400"),
        ("specembedding", "300", "200"),
        ("specembedding/task-02", "100", "50"),
    ):
        if relative:
            _write(mountpoint, f"{relative}/memory.max", f"{ram}\n")
            _write(mountpoint, f"{relative}/memory.swap.max", f"{swap}\n")
        _write(mountpoint, f"{relative}/cgroup.controllers", "cpu memory pids\n")
        _write(mountpoint, f"{relative}/cgroup.procs", f"{PID}\n")
        if relative:
            _write(mountpoint, f"{relative}/memory.events", "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n")
            _write(mountpoint, f"{relative}/memory.oom.group", "0\n")
    _write(mountpoint, "cgroup.subtree_control", "memory\n")
    _write(mountpoint, "specembedding/cgroup.subtree_control", "memory\n")
    return tmp_path / "proc", "/specembedding/task-02"


def test_v1_prefers_memory_controller_and_validates_memsw_hierarchy(tmp_path: Path) -> None:
    proc_root, expected = _v1_fixture(tmp_path, with_v2=True)

    report = verify_memory_guard(200, 100, expected, proc_root=proc_root, pid=PID)

    assert report["ok"] is True
    assert report["pid"] == PID
    assert report["starttime"] == STARTTIME
    assert report["cgroup"]["version"] == "v1"
    assert report["limits"]["effective"] == {
        "ram_limit_bytes": 100,
        "memsw_total_bytes": 150,
        "memsw_total_is_ram_plus_swap_budget": True,
    }


def test_v2_validates_memory_and_swap_at_each_ancestor(tmp_path: Path) -> None:
    proc_root, expected = _v2_fixture(tmp_path)

    report = verify_memory_guard(200, 100, expected, proc_root=proc_root, pid=PID)

    assert report["cgroup"]["version"] == "v2"
    assert report["limits"]["effective"] == {"ram_limit_bytes": 100, "swap_limit_bytes": 50}
    assert report["limits"]["safety"]["hierarchy"] == "implicit_v2_hierarchy"


def test_current_limit_above_budget_is_not_hidden_by_a_lower_ancestor(tmp_path: Path) -> None:
    proc_root, expected = _v1_fixture(tmp_path)
    _write(tmp_path / "memory", "specembedding/memory.limit_in_bytes", "25\n")

    with pytest.raises(GuardError, match="current v1 cgroup limit exceeds"):
        verify_memory_guard(50, 100, expected, proc_root=proc_root, pid=PID)


def test_existing_child_cgroup_is_not_called_dedicated(tmp_path: Path) -> None:
    proc_root, expected = _v2_fixture(tmp_path)
    child = tmp_path / "unified/specembedding/task-02/old-child"
    child.mkdir()

    with pytest.raises(GuardError, match="existing child cgroups"):
        verify_memory_guard(200, 100, expected, proc_root=proc_root, pid=PID)


def test_leaf_shared_path_rejection_keeps_dedicated_service_subgroups() -> None:
    assert _shared_path_reason("/user.slice/user-1010.slice/specembedding.service") is None
    assert _shared_path_reason("/user.slice/user-1010.slice") is not None
    assert _shared_path_reason("/user.slice/user-1010.slice/session-3.scope") is not None


def test_shared_current_group_is_rejected_and_does_not_start_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc_root, expected = _v1_fixture(tmp_path, shared=True)
    marker = tmp_path / "started"
    monkeypatch.setattr(
        memory_cli,
        "verify_memory_guard",
        lambda ram, swap, path: verify_memory_guard(ram, swap, path, proc_root=proc_root, pid=PID),
    )

    calls: list[tuple[list[str], object]] = []

    def fake_exec(file: str, argv: list[str], env: object) -> None:
        marker.write_text("started", encoding="ascii")
        calls.append((argv, env))

    result = memory_cli.main(
        [
            "--ram-bytes",
            "200",
            "--swap-bytes",
            "100",
            "--expected-cgroup",
            expected,
            "--",
            "marker-command",
        ],
        exec_fn=fake_exec,
    )

    assert result == memory_cli.FAILURE_EXIT_CODE
    assert calls == []
    assert not marker.exists()


def test_invalid_swap_budget_and_unlimited_current_limit_fail_closed(tmp_path: Path) -> None:
    proc_root, expected = _v1_fixture(tmp_path)
    with pytest.raises(GuardError, match="swap_bytes"):
        verify_memory_guard(200, -1, expected, proc_root=proc_root, pid=PID)

    _write(tmp_path / "memory", "specembedding/task-01/memory.limit_in_bytes", "max\n")
    with pytest.raises(GuardError, match="unlimited"):
        verify_memory_guard(200, 100, expected, proc_root=proc_root, pid=PID)


def test_v1_path_traversal_is_rejected_before_mount_resolution() -> None:
    with pytest.raises(GuardError, match="path traversal"):
        parse_proc_cgroup("5:memory:/specembedding/../task\n")


def test_exec_receives_exact_argv_and_inherited_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    proc_root, expected = _v2_fixture(tmp_path)
    monkeypatch.setenv("TASK_MEMORY_GUARD_TEST", "inherited")
    monkeypatch.setattr(
        memory_cli,
        "verify_memory_guard",
        lambda ram, swap, path: verify_memory_guard(ram, swap, path, proc_root=proc_root, pid=PID),
    )
    calls: list[tuple[str, list[str], object]] = []

    def fake_exec(file: str, argv: list[str], env: object) -> None:
        calls.append((file, argv, env))

    result = memory_cli.main(
        [
            "--ram-bytes",
            "200",
            "--swap-bytes",
            "100",
            "--expected-cgroup",
            expected,
            "--",
            "python",
            "-c",
            "print('worker')",
        ],
        exec_fn=fake_exec,
    )

    assert result == 0
    assert calls[0][0] == "python"
    assert calls[0][1] == ["python", "-c", "print('worker')"]
    assert calls[0][2]["TASK_MEMORY_GUARD_TEST"] == "inherited"
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["pid"] == PID
    assert receipt["status"] == "boundary_verified"
    assert receipt["execution"]["command_not_yet_executed"] is True
    assert receipt["command"]["argv"] == ["python", "-c", "print('worker')"]


def test_check_only_does_not_exec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    proc_root, expected = _v2_fixture(tmp_path)
    monkeypatch.setattr(
        memory_cli,
        "verify_memory_guard",
        lambda ram, swap, path: verify_memory_guard(ram, swap, path, proc_root=proc_root, pid=PID),
    )
    called = False

    def fake_exec(file: str, argv: list[str], env: object) -> None:
        nonlocal called
        called = True

    result = memory_cli.main(
        [
            "--ram-bytes",
            "200",
            "--swap-bytes",
            "100",
            "--expected-cgroup",
            expected,
            "--check-only",
        ],
        exec_fn=fake_exec,
    )

    assert result == 0
    assert called is False
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_process_identity_reads_requested_pid_and_handles_parentheses_in_comm(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    target_pid = os.getpid() + 10000
    _write(proc_root, "self/stat", _stat_line_for(os.getpid(), "self ) worker", 111111))
    _write(proc_root, f"{target_pid}/stat", _stat_line_for(target_pid, "child ) with spaces", 222222))

    self_identity = read_process_identity(proc_root)
    target_identity = read_process_identity(proc_root, pid=target_pid)

    assert self_identity.starttime == 111111
    assert target_identity.pid == target_pid
    assert target_identity.starttime == 222222


def test_process_identity_rejects_stat_for_a_different_pid(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    target_pid = os.getpid() + 10001
    _write(proc_root, f"{target_pid}/stat", _stat_line_for(target_pid + 1, "wrong process", 333333))

    with pytest.raises(GuardError, match="PID does not match"):
        read_process_identity(proc_root, pid=target_pid)
