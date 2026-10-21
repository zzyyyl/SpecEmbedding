"""Synthetic, bounded tests for the unprivileged task memory supervisor."""

from __future__ import annotations

import errno
import json
import os
import resource
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Optional

import pytest

import SpecEmbedding.utils.task_memory_budget as memory_budget
from SpecEmbedding.utils.task_memory_budget import (
    MIB,
    LinuxProcReader,
    MemoryBudgetError,
    OwnedProcess,
    ProcessGone,
    ProcessIdentity,
    _parse_positive_finite_limit,
    _pidfd_open,
    _send_pidfd_signal,
    _signal_owned,
    protect_current_worker,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _harness_source(
    output_dir: Path,
    command: list,
    *,
    main_as_mib: int = 64,
    main_data_mib: int = 16,
    task_rss_mib: int = 128,
    min_available_mib: int = 1,
    max_children: int = 0,
    worker_data_mib: Optional[int] = None,
    host_values: Optional[list] = None,
    worker_registration_grace_seconds: Optional[float] = None,
    pending_data_override_pid_file: Optional[Path] = None,
    inject_esrch_proc_scan_race: bool = False,
) -> str:
    budget_literal = "MemoryBudget(%d*MIB,%d*MIB,%d*MIB,%d*MIB,%d,%s)" % (
        main_as_mib,
        main_data_mib,
        task_rss_mib,
        min_available_mib,
        max_children,
        "%d*MIB" % worker_data_mib if worker_data_mib is not None else "None",
    )
    host_literal = repr(host_values) if host_values is not None else "None"
    source = textwrap.dedent(
        """
        import itertools, json
        from pathlib import Path
        import SpecEmbedding.utils.task_memory_budget as budget_module
        from SpecEmbedding.utils.task_memory_budget import MemoryBudget, MIB, run_supervised
        command = json.loads(%r)
        host_values = %s
        registration_grace_seconds = %r
        pending_data_override_pid_file = %r
        if registration_grace_seconds is not None:
            budget_module.WORKER_REGISTRATION_GRACE_SECONDS = registration_grace_seconds
        if pending_data_override_pid_file is not None:
            from dataclasses import replace
            original_read_process = budget_module.LinuxProcReader.read_process
            def read_process_with_illegal_pending_limit(reader, pid, include_pss=False):
                process = original_read_process(reader, pid, include_pss=include_pss)
                try:
                    target_pid = int(Path(pending_data_override_pid_file).read_text())
                except (OSError, ValueError):
                    return process
                if pid == target_pid:
                    illegal_limit = %d * MIB + 1
                    return replace(
                        process,
                        rlimit_data_soft=illegal_limit,
                        rlimit_data_hard=illegal_limit,
                    )
                return process
            budget_module.LinuxProcReader.read_process = read_process_with_illegal_pending_limit
        if host_values is None:
            host_reader = None
        else:
            values = iter(host_values)
            last = host_values[-1]
            host_reader = lambda: next(values, last)
        receipt = run_supervised(command, %s, Path(%r), host_memavailable_reader=host_reader)
        print(json.dumps(receipt, sort_keys=True))
        raise SystemExit(0 if receipt["terminal_state"] == "completed" else 1)
        """
        % (
            json.dumps(command),
            host_literal,
            worker_registration_grace_seconds,
            str(pending_data_override_pid_file) if pending_data_override_pid_file is not None else None,
            main_data_mib,
            budget_literal,
            str(output_dir),
        )
    )
    if inject_esrch_proc_scan_race:
        race_setup = textwrap.dedent(
            """
            import errno, os
            from pathlib import Path
            _vanished_pid = 987654321
            _original_listdir = os.listdir
            _original_read_text = Path.read_text
            def _listdir_with_vanished_pid(path):
                names = _original_listdir(path)
                if os.fspath(path) == "/proc" and str(_vanished_pid) not in names:
                    names.append(str(_vanished_pid))
                return names
            def _read_text_with_esrch(path, *args, **kwargs):
                if path == Path("/proc") / str(_vanished_pid) / "stat":
                    raise OSError(errno.ESRCH, "No such process")
                return _original_read_text(path, *args, **kwargs)
            os.listdir = _listdir_with_vanished_pid
            Path.read_text = _read_text_with_esrch
            """
        )
        source = source.replace("command = json.loads(", race_setup + "\ncommand = json.loads(", 1)
    return source


def _run_harness(
    output_dir: Path,
    payload: str,
    **kwargs,
) -> subprocess.CompletedProcess:
    source = _harness_source(
        output_dir,
        [sys.executable, "-c", payload],
        **kwargs,
    )
    return subprocess.run(
        [sys.executable, "-c", source],
        cwd=str(REPO_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
        check=False,
    )


def _fake_proc_stat(pid: int, ppid: int, sid: int, starttime: int, state: str = "S") -> str:
    fields = [state, str(ppid), str(pid), str(sid)] + ["0"] * 16
    fields[19] = str(starttime)
    return "%d (synthetic worker) %s\n" % (pid, " ".join(fields))


def _fake_proc_tree(root: Path) -> None:
    (root / "meminfo").write_text("MemAvailable: 123456 kB\n", encoding="ascii")
    pid_dir = root / "4242"
    pid_dir.mkdir()
    (pid_dir / "stat").write_text(_fake_proc_stat(4242, 1, 4242, 777), encoding="ascii")
    (pid_dir / "status").write_text(
        "Name:\tsynthetic\nVmRSS:\t2048 kB\nVmData:\t4096 kB\nVmSize:\t8192 kB\n",
        encoding="ascii",
    )
    (pid_dir / "limits").write_text(
        "Limit                     Soft Limit           Hard Limit           Units\n"
        "Max data size             16777216             16777216             bytes\n"
        "Max address space         67108864             67108864             bytes\n",
        encoding="ascii",
    )
    (pid_dir / "smaps_rollup").write_text("Rss: 2048 kB\nPss: 1024 kB\n", encoding="ascii")


def test_linux_proc_reader_captures_identity_limits_and_pss(tmp_path):
    _fake_proc_tree(tmp_path)
    reader = LinuxProcReader(str(tmp_path))

    process = reader.read_process(4242, include_pss=True)

    assert process.identity == ProcessIdentity(4242, 1, 4242, 777, "S")
    assert process.vmrss_bytes == 2 * 1024 * 1024
    assert process.vmdata_bytes == 4 * 1024 * 1024
    assert process.vmsize_bytes == 8 * 1024 * 1024
    assert process.rlimit_data_soft == process.rlimit_data_hard == 16 * MIB
    assert process.rlimit_as_soft == process.rlimit_as_hard == 64 * MIB
    assert process.pss_bytes == 1 * 1024 * 1024


def test_linux_proc_reader_skips_pid_vanishing_between_enumeration_and_stat_read(
    tmp_path, monkeypatch
):
    _fake_proc_tree(tmp_path)
    other_pid = 5151
    other_dir = tmp_path / str(other_pid)
    other_dir.mkdir()
    (other_dir / "stat").write_text(
        _fake_proc_stat(other_pid, 1, other_pid, 888), encoding="ascii"
    )
    reader = LinuxProcReader(str(tmp_path))
    raced_path = tmp_path / "4242" / "stat"
    original_read_text = Path.read_text

    def read_text_with_esrch(path, *args, **kwargs):
        if path == raced_path:
            raise OSError(errno.ESRCH, "No such process")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text_with_esrch)

    identities = reader.scan_identities()

    assert identities == {other_pid: ProcessIdentity(other_pid, 1, other_pid, 888, "S")}


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EPERM, errno.EIO])
def test_linux_proc_reader_fails_closed_on_non_gone_stat_errors(
    tmp_path, monkeypatch, error_number
):
    _fake_proc_tree(tmp_path)
    reader = LinuxProcReader(str(tmp_path))
    raced_path = tmp_path / "4242" / "stat"
    original_read_text = Path.read_text

    def read_text_with_error(path, *args, **kwargs):
        if path == raced_path:
            raise OSError(error_number, os.strerror(error_number))
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text_with_error)

    with pytest.raises(MemoryBudgetError, match="cannot read"):
        reader.scan_identities()


def test_linux_proc_reader_classifies_status_race_to_zombie_as_gone(tmp_path, monkeypatch):
    _fake_proc_tree(tmp_path)
    (tmp_path / "4242" / "status").write_text("Name:\tsynthetic\nVmRSS:\t2048 kB\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    zombie = ProcessIdentity(4242, 1, 4242, 777, "Z")
    identities = iter((live, zombie))
    calls = []

    def read_identity(pid):
        calls.append(pid)
        return next(identities)

    monkeypatch.setattr(reader, "read_identity", read_identity)

    with pytest.raises(ProcessGone):
        reader.read_process(4242)

    assert calls == [4242, 4242]


def test_linux_proc_reader_rechecks_all_missing_status_fields_until_recovered(tmp_path, monkeypatch):
    _fake_proc_tree(tmp_path)
    status_path = tmp_path / "4242" / "status"
    status_path.write_text("Name:\tsynthetic\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    calls = []

    def read_identity(pid):
        calls.append(pid)
        # The first identity check after the failed status read still proves
        # the same live process; make its next status read represent recovery.
        if len(calls) == 2:
            status_path.write_text(
                "Name:\tsynthetic\nVmRSS:\t2048 kB\nVmData:\t4096 kB\nVmSize:\t8192 kB\n",
                encoding="ascii",
            )
        return live

    monkeypatch.setattr(reader, "read_identity", read_identity)

    process = reader.read_process(4242)

    assert process.identity == live
    assert process.vmdata_bytes == 4 * MIB
    assert calls == [4242, 4242, 4242, 4242]


@pytest.mark.parametrize("terminal", ["zombie", "gone"])
def test_linux_proc_reader_classifies_retry_as_terminal_only_after_rechecking_identity(
    tmp_path, monkeypatch, terminal
):
    _fake_proc_tree(tmp_path)
    (tmp_path / "4242" / "status").write_text("Name:\tsynthetic\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    zombie = ProcessIdentity(4242, 1, 4242, 777, "Z")
    calls = []

    def read_identity(pid):
        calls.append(pid)
        if len(calls) < 3:
            return live
        if terminal == "gone":
            raise ProcessGone()
        return zombie

    monkeypatch.setattr(reader, "read_identity", read_identity)

    with pytest.raises(ProcessGone):
        reader.read_process(4242)

    assert calls == [4242, 4242, 4242]


def test_linux_proc_reader_keeps_missing_status_fields_as_live_failure(tmp_path, monkeypatch):
    _fake_proc_tree(tmp_path)
    (tmp_path / "4242" / "status").write_text("Name:\tsynthetic\nVmRSS:\t2048 kB\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    identities = iter((live, live))
    calls = []

    def read_identity(pid):
        calls.append(pid)
        return next(identities)

    monkeypatch.setattr(reader, "read_identity", read_identity)

    with pytest.raises(MemoryBudgetError, match="missing VmData, VmSize"):
        reader.read_process(4242)

    assert calls == [4242, 4242]


def test_linux_proc_reader_fails_if_all_missing_fields_persist_until_retry_deadline(
    tmp_path, monkeypatch
):
    _fake_proc_tree(tmp_path)
    (tmp_path / "4242" / "status").write_text("Name:\tsynthetic\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    monkeypatch.setattr(reader, "read_identity", lambda _pid: live)
    monkeypatch.setattr(memory_budget, "PROC_STATUS_RETRY_TIMEOUT_SECONDS", 0.025)
    monkeypatch.setattr(memory_budget, "PROC_STATUS_RETRY_INTERVAL_SECONDS", 0.005)
    started = time.monotonic()

    with pytest.raises(MemoryBudgetError, match="bounded status recheck"):
        reader.read_process(4242)

    assert time.monotonic() - started < 0.5


@pytest.mark.parametrize(
    ("recovered_status", "error_match"),
    [
        ("Name:\tsynthetic\nVmRSS:\t2048 kB\n", "missing VmData, VmSize"),
        ("Name:\tsynthetic\nVmRSS:\tinvalid kB\n", "invalid VmRSS"),
    ],
)
def test_linux_proc_reader_does_not_retry_partial_or_malformed_recovery(
    tmp_path, monkeypatch, recovered_status, error_match
):
    _fake_proc_tree(tmp_path)
    status_path = tmp_path / "4242" / "status"
    status_path.write_text("Name:\tsynthetic\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    calls = []

    def read_identity(pid):
        calls.append(pid)
        if len(calls) == 2:
            status_path.write_text(recovered_status, encoding="ascii")
        return live

    monkeypatch.setattr(reader, "read_identity", read_identity)

    with pytest.raises(MemoryBudgetError, match=error_match):
        reader.read_process(4242)

    assert calls == [4242, 4242, 4242, 4242]


def test_linux_proc_reader_rejects_identity_replacement_during_all_missing_retry(tmp_path, monkeypatch):
    _fake_proc_tree(tmp_path)
    (tmp_path / "4242" / "status").write_text("Name:\tsynthetic\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    replacement = ProcessIdentity(4242, 1, 4242, 778, "S")
    identities = iter((live, live, replacement))
    monkeypatch.setattr(reader, "read_identity", lambda _pid: next(identities))

    with pytest.raises(MemoryBudgetError, match="identity changed during bounded status recheck"):
        reader.read_process(4242)


def test_linux_proc_reader_fails_closed_if_identity_changes_during_bad_status(tmp_path, monkeypatch):
    _fake_proc_tree(tmp_path)
    (tmp_path / "4242" / "status").write_text("Name:\tsynthetic\nVmRSS:\t2048 kB\n", encoding="ascii")
    reader = LinuxProcReader(str(tmp_path))
    live = ProcessIdentity(4242, 1, 4242, 777, "S")
    replacement = ProcessIdentity(4242, 1, 4242, 778, "S")
    identities = iter((live, replacement))

    monkeypatch.setattr(reader, "read_identity", lambda _pid: next(identities))

    with pytest.raises(MemoryBudgetError, match="identity changed"):
        reader.read_process(4242)


@pytest.mark.skipif(not hasattr(os, "fork") or not Path("/proc").is_dir(), reason="Linux fork stress")
def test_linux_proc_reader_repeatedly_observes_real_fork_exit_transitions():
    reader = LinuxProcReader()
    for _ in range(32):
        read_fd, write_fd = os.pipe()
        child = os.fork()
        if child == 0:
            os.close(write_fd)
            os.read(read_fd, 1)
            os.close(read_fd)
            os._exit(0)
        os.close(read_fd)
        completed = False
        try:
            initial = reader.read_process(child)
            assert initial.identity.pid == child
            assert initial.identity.state != "Z"
            os.write(write_fd, b"x")
            os.close(write_fd)
            write_fd = -1
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                try:
                    snapshot = reader.read_process(child)
                except ProcessGone:
                    completed = True
                    break
                assert snapshot.identity.pid == child
                if snapshot.identity.state == "Z":
                    completed = True
                    break
            assert completed, "fork child did not reach a terminal /proc state"
        finally:
            if write_fd >= 0:
                os.close(write_fd)
            waited, status = os.waitpid(child, 0)
        assert waited == child
        assert os.waitstatus_to_exitcode(status) == 0


def test_positive_finite_rlimit_accepts_linux_finite_values_and_rejects_overflow():
    _parse_positive_finite_limit(64 * MIB, "synthetic")
    with pytest.raises(MemoryBudgetError, match="positive finite"):
        _parse_positive_finite_limit(0, "synthetic")
    with pytest.raises(MemoryBudgetError):
        _parse_positive_finite_limit(resource.RLIM_INFINITY, "synthetic")
    with pytest.raises(MemoryBudgetError, match="rlim_t range"):
        _parse_positive_finite_limit(1 << 128, "synthetic")


def test_cleanup_refuses_pid_reuse_without_signalling(monkeypatch):
    expected = ProcessIdentity(4242, 10, 4242, 777, "S")
    reused = ProcessIdentity(4242, 10, 4242, 778, "S")

    class ReusedPidProc:
        def read_identity(self, _pid):
            return reused

    called = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: called.append((pid, sig)))
    result = _signal_owned(
        OwnedProcess(expected, "dataloader_worker"),
        signal.SIGTERM,
        ReusedPidProc(),
        known_owned={expected.key()},
    )

    assert result == "pid-reused-or-identity-changed"
    assert called == []


def test_cleanup_treats_disappeared_identity_as_already_gone_without_signalling(monkeypatch):
    expected = ProcessIdentity(4242, 10, 4242, 777, "S")

    class GoneProc:
        def read_identity(self, _pid):
            raise ProcessGone()

    called = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: called.append((pid, sig)))

    result = _signal_owned(
        OwnedProcess(expected, "dataloader_worker"),
        signal.SIGTERM,
        GoneProc(),
        known_owned={expected.key()},
    )

    assert result == "already-gone"
    assert called == []


def test_partial_pidfd_api_refuses_nonatomic_pid_signal(monkeypatch):
    expected = ProcessIdentity(4242, 10, 4242, 777, "S")

    class StablePidProc:
        def read_identity(self, _pid):
            return expected

    monkeypatch.setattr(os, "pidfd_open", lambda _pid, _flags: 99, raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    monkeypatch.setattr(memory_budget, "_pidfd_send_signal_syscall_number", lambda: None)
    called = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: called.append((pid, sig)))

    result = _signal_owned(
        OwnedProcess(expected, "dataloader_worker"),
        signal.SIGTERM,
        StablePidProc(),
        known_owned={expected.key()},
    )

    assert result == "refused-incomplete-pidfd-support"
    assert called == []


def test_pidfd_send_only_capability_refuses_pid_signal(monkeypatch):
    expected = ProcessIdentity(4242, 10, 4242, 777, "S")

    class StablePidProc:
        def read_identity(self, _pid):
            return expected

    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    monkeypatch.setattr(memory_budget, "_pidfd_open_syscall_number", lambda: None)
    monkeypatch.setattr(memory_budget, "_pidfd_send_signal_syscall_number", lambda: 424)
    called = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: called.append((pid, sig)))

    result = _signal_owned(
        OwnedProcess(expected, "dataloader_worker"),
        signal.SIGTERM,
        StablePidProc(),
        known_owned={expected.key()},
    )

    assert result == "refused-incomplete-pidfd-support"
    assert called == []


def test_unknown_linux_arch_without_both_python_wrappers_fails_closed(monkeypatch):
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    monkeypatch.setattr(memory_budget, "_pidfd_open_syscall_number", lambda: None)
    monkeypatch.setattr(memory_budget, "_pidfd_send_signal_syscall_number", lambda: None)
    monkeypatch.setattr(memory_budget.sys, "platform", "linux")

    with pytest.raises(MemoryBudgetError, match="cannot verify atomic PIDFD support"):
        memory_budget._pidfd_atomic_support()


def test_pidfd_requirement_probes_atomic_signal_zero(monkeypatch):
    identity = ProcessIdentity(4242, 10, 4242, 777, "S")
    owned = OwnedProcess(identity, "main", pidfd=99)
    calls = []
    monkeypatch.setattr(memory_budget, "_pidfd_atomic_support", lambda: True)
    monkeypatch.setattr(
        memory_budget,
        "_send_pidfd_signal",
        lambda pidfd, sig: calls.append((pidfd, sig)),
    )

    memory_budget._require_pidfd_for_atomic_signal(owned, "main")

    assert calls == [(99, 0)]


def test_pidfd_requirement_fails_closed_when_signal_zero_probe_fails(monkeypatch):
    identity = ProcessIdentity(4242, 10, 4242, 777, "S")
    owned = OwnedProcess(identity, "main", pidfd=99)
    monkeypatch.setattr(memory_budget, "_pidfd_atomic_support", lambda: True)
    monkeypatch.setattr(
        memory_budget,
        "_send_pidfd_signal",
        lambda _pidfd, _sig: (_ for _ in ()).throw(OSError("ENOSYS")),
    )

    with pytest.raises(MemoryBudgetError, match="signal-0 probe failed"):
        memory_budget._require_pidfd_for_atomic_signal(owned, "main")


@pytest.mark.parametrize(
    ("after_open_error", "expected"),
    [
        (ProcessGone(), ProcessGone),
        (ProcessIdentity(4242, 10, 4242, 778, "S"), ProcessGone),
        (ProcessIdentity(4242, 10, 4242, 777, "S"), MemoryBudgetError),
    ],
    ids=("disappeared", "pid-reused", "still-live"),
)
def test_pidfd_open_esrch_rechecks_identity_before_classifying_gone(
    monkeypatch, after_open_error, expected
):
    identity = ProcessIdentity(4242, 10, 4242, 777, "S")
    reads = iter((identity, after_open_error))

    class SequencedProc:
        def read_identity(self, _pid):
            value = next(reads)
            if isinstance(value, BaseException):
                raise value
            return value

    monkeypatch.setattr(os, "pidfd_open", lambda _pid, _flags=0: 99, raising=False)
    monkeypatch.setattr(
        memory_budget,
        "_open_pidfd",
        lambda _pid: (_ for _ in ()).throw(ProcessLookupError(errno.ESRCH, "gone")),
    )

    with pytest.raises(expected):
        _pidfd_open(identity, SequencedProc())


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EPERM, errno.EIO, errno.ENOSYS])
def test_pidfd_open_non_esrch_errors_fail_closed(monkeypatch, error_number):
    identity = ProcessIdentity(4242, 10, 4242, 777, "S")

    class StableProc:
        reads = 0

        def read_identity(self, _pid):
            self.reads += 1
            return identity

    proc = StableProc()
    monkeypatch.setattr(os, "pidfd_open", lambda _pid, _flags=0: 99, raising=False)
    monkeypatch.setattr(
        memory_budget,
        "_open_pidfd",
        lambda _pid: (_ for _ in ()).throw(OSError(error_number, "injected")),
    )

    with pytest.raises(MemoryBudgetError, match="cannot open pidfd"):
        _pidfd_open(identity, proc)
    assert proc.reads == 1


def test_pidfd_open_closes_fd_when_identity_changes_after_open(monkeypatch):
    identity = ProcessIdentity(4242, 10, 4242, 777, "S")
    replacement = ProcessIdentity(4242, 10, 4242, 778, "S")
    reads = iter((identity, replacement))

    class SequencedProc:
        def read_identity(self, _pid):
            return next(reads)

    fd = os.open(os.devnull, os.O_RDONLY)
    monkeypatch.setattr(os, "pidfd_open", lambda _pid, _flags=0: 99, raising=False)
    monkeypatch.setattr(memory_budget, "_open_pidfd", lambda _pid: fd)

    with pytest.raises(ProcessGone, match="changed identity"):
        _pidfd_open(identity, SequencedProc())
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize(
    ("after_probe_error", "expected"),
    [
        (ProcessGone(), ProcessGone),
        (ProcessIdentity(4242, 10, 4242, 778, "S"), ProcessGone),
        (ProcessIdentity(4242, 10, 4242, 777, "S"), MemoryBudgetError),
    ],
    ids=("disappeared", "pid-reused", "still-live"),
)
def test_pidfd_signal_zero_esrch_rechecks_identity(monkeypatch, after_probe_error, expected):
    identity = ProcessIdentity(4242, 10, 4242, 777, "S")
    reads = iter((after_probe_error,))

    class SequencedProc:
        def read_identity(self, _pid):
            value = next(reads)
            if isinstance(value, BaseException):
                raise value
            return value

    monkeypatch.setattr(memory_budget, "_pidfd_atomic_support", lambda: True)
    monkeypatch.setattr(
        memory_budget,
        "_send_pidfd_signal",
        lambda _pidfd, _sig: (_ for _ in ()).throw(OSError(errno.ESRCH, "gone")),
    )

    with pytest.raises(expected):
        memory_budget._require_pidfd_for_atomic_signal(
            OwnedProcess(identity, "observed descendant", pidfd=99),
            "observed descendant",
            SequencedProc(),
        )


@pytest.mark.skipif(not hasattr(os, "fork") or not Path("/proc").is_dir(), reason="Linux fork stress")
def test_protected_payload_completes_while_forking_short_lived_children(tmp_path):
    payload = textwrap.dedent(
        """
        import os, time
        for _ in range(128):
            child = os.fork()
            if child == 0:
                time.sleep(0.003)
                os._exit(0)
            waited, status = os.waitpid(child, 0)
            if waited != child or os.waitstatus_to_exitcode(status) != 0:
                raise SystemExit(51)
        raise SystemExit(0)
        """
    )

    result = _run_harness(
        tmp_path / "short-lived-fork-stress",
        payload,
        max_children=1,
        worker_data_mib=8,
    )

    assert result.returncode == 0, result.stderr
    receipt = json.loads(
        (tmp_path / "short-lived-fork-stress" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "completed"
    assert receipt["payload_exit_code"] == 0
    assert receipt["cleanup_verified"] is True
    assert receipt["sentinel_cleanup_verified"] is True


def test_observed_descendant_gone_during_pidfd_registration_is_not_retained(tmp_path, monkeypatch):
    root = ProcessIdentity(100, 1, 100, 11, "S")
    child = ProcessIdentity(200, 100, 100, 22, "S")
    supervisor_identity = ProcessIdentity(101, 1, 100, 12, "S")
    sentinel_identity = ProcessIdentity(102, 101, 100, 13, "S")
    identities = {
        item.pid: item for item in (root, child, supervisor_identity, sentinel_identity)
    }

    class RaceProc:
        def scan_identities(self):
            return identities.copy()

        def read_identity(self, pid):
            if pid == child.pid:
                raise ProcessGone("synthetic child exit")
            return identities[pid]

        def read_process(self, pid, include_pss=False):
            identity = identities[pid]
            limits = {
                root.pid: (64 * MIB, 16 * MIB),
                supervisor_identity.pid: (128 * MIB, 64 * MIB),
                sentinel_identity.pid: (memory_budget.SENTINEL_AS_BYTES, memory_budget.SENTINEL_DATA_BYTES),
            }
            as_limit, data_limit = limits[pid]
            return memory_budget.ProcessSnapshot(
                identity, 1, 1, 1, as_limit, as_limit, data_limit, data_limit
            )

    supervisor = object.__new__(memory_budget._Supervisor)
    supervisor.root_owned = OwnedProcess(root, "main")
    supervisor.proc = RaceProc()
    supervisor.budget = memory_budget.MemoryBudget(
        64 * MIB, 16 * MIB, 128 * MIB, 1, 1, None
    )
    supervisor.registered = {}
    supervisor.observed_owned = {}
    supervisor.pending_since = {}
    supervisor._known_owned = set()
    supervisor._worker_registration_count = 0
    supervisor._supervisor_identity = supervisor_identity
    supervisor.sentinel_owned = OwnedProcess(sentinel_identity, "heartbeat_sentinel")
    supervisor.supervisor_limits = {"AS": [128 * MIB, 128 * MIB], "DATA": [64 * MIB, 64 * MIB]}
    supervisor.last_pss_at = time.monotonic()
    supervisor.started_monotonic = time.monotonic()
    supervisor.snapshots_path = tmp_path / "snapshots.jsonl"
    supervisor.events_path = tmp_path / "events.jsonl"
    supervisor.output_dir = tmp_path
    supervisor._check_sentinel = lambda: None
    supervisor._read_worker_registrations = lambda: None
    supervisor._check_host_headroom = lambda: 10**12
    supervisor._write_heartbeat = lambda _snapshot: None
    supervisor._event = lambda *_args, **_kwargs: None
    monkeypatch.setattr(
        memory_budget,
        "_pidfd_open",
        lambda identity, _proc: (_ for _ in ()).throw(ProcessGone("child exited"))
        if identity.pid == child.pid
        else None,
    )

    snapshot = supervisor._current_snapshot()

    assert snapshot["root_alive"] is True
    assert snapshot["owned_child_count"] == 0
    assert supervisor.observed_owned == {}


@pytest.mark.parametrize(
    ("open_error", "complete"),
    [(ProcessGone("child exited"), True), (MemoryBudgetError("EACCES"), False)],
    ids=("gone-child", "permission-error"),
)
def test_cleanup_discovery_classifies_only_proven_gone_pidfd_races(
    tmp_path, monkeypatch, open_error, complete
):
    root = ProcessIdentity(100, 1, 100, 11, "S")
    child = ProcessIdentity(200, 100, 100, 22, "S")

    class CleanupProc:
        def scan_identities(self):
            return {root.pid: root, child.pid: child}

    supervisor = object.__new__(memory_budget._Supervisor)
    supervisor.root_owned = OwnedProcess(root, "main")
    supervisor.registered = {}
    supervisor.observed_owned = {}
    supervisor.cleanup_discovered = {}
    supervisor.guard_errors = []
    supervisor.proc = CleanupProc()
    supervisor.budget = memory_budget.MemoryBudget(
        64 * MIB, 16 * MIB, 128 * MIB, 1, 1, None
    )
    supervisor.events_path = tmp_path / "events.jsonl"
    supervisor._event = lambda *_args, **_kwargs: None

    def fail_or_gone(identity, _proc):
        if identity.pid == child.pid:
            raise open_error
        return None

    monkeypatch.setattr(memory_budget, "_pidfd_open", fail_or_gone)

    found = supervisor._discover_for_cleanup()

    assert [item.identity.key() for item in found] == [root.key()]
    assert supervisor._cleanup_discovery_complete is complete
    if complete:
        assert supervisor.guard_errors == []
    else:
        assert any("cleanup process scan failed" in item for item in supervisor.guard_errors)


def test_pidfd_open_works_even_when_python_os_wrapper_is_missing(monkeypatch):
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    reader = LinuxProcReader()
    identity = reader.read_identity(os.getpid())

    pidfd = _pidfd_open(identity, reader)

    if pidfd is None:
        pytest.skip("kernel does not provide pidfd_open")
    try:
        assert pidfd >= 0
    finally:
        os.close(pidfd)


def test_pidfd_send_signal_zero_works_without_python_pidfd_wrappers(monkeypatch):
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    reader = LinuxProcReader()
    identity = reader.read_identity(os.getpid())
    pidfd = _pidfd_open(identity, reader)
    if pidfd is None:
        pytest.skip("kernel does not provide pidfd_open")
    try:
        _send_pidfd_signal(pidfd, 0)
    finally:
        os.close(pidfd)


def test_protect_current_worker_is_a_noop_without_launch_environment(monkeypatch):
    for key in (
        "SPECEMBED_MEMORY_BUDGET_PROTOCOL",
        "SPECEMBED_MEMORY_BUDGET_REGISTER_FD",
        "SPECEMBED_MEMORY_BUDGET_MAIN_PID",
        "SPECEMBED_MEMORY_BUDGET_MAIN_STARTTIME",
        "SPECEMBED_MEMORY_BUDGET_MAIN_SID",
        "SPECEMBED_MEMORY_BUDGET_MAIN_AS_LIMIT_BYTES",
        "SPECEMBED_MEMORY_BUDGET_MAIN_DATA_LIMIT_BYTES",
        "SPECEMBED_MEMORY_BUDGET_WORKER_DATA_LIMIT_BYTES",
    ):
        monkeypatch.delenv(key, raising=False)

    protect_current_worker()


def test_supervised_payload_inherits_finite_limits_and_gets_enomem(tmp_path):
    payload = textwrap.dedent(
        """
        import json, resource, sys
        as_limit = resource.getrlimit(resource.RLIMIT_AS)
        data_limit = resource.getrlimit(resource.RLIMIT_DATA)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
            raise SystemExit(31)
        except (ValueError, OSError):
            pass
        try:
            bytearray(12 * 1024 * 1024)
            allocated = True
        except MemoryError:
            allocated = False
        print(json.dumps({"as": as_limit, "data": data_limit, "allocation_succeeded": allocated}))
        raise SystemExit(0 if not allocated else 32)
        """
    )

    result = _run_harness(tmp_path / "limited", payload)

    assert result.returncode == 0, result.stderr
    receipt = json.loads((tmp_path / "limited" / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["terminal_state"] == "completed"
    assert receipt["cleanup_verified"] is True
    assert receipt["training_completion_claim"] is False
    assert receipt["payload_exit_code"] == 0
    payload_result = json.loads((tmp_path / "limited" / "stdout.log").read_text(encoding="utf-8"))
    assert payload_result["as"] == [64 * MIB, 64 * MIB]
    assert payload_result["data"] == [16 * MIB, 16 * MIB]
    assert payload_result["allocation_succeeded"] is False


def test_supervised_payload_completes_with_enumerate_to_stat_esrch_race(tmp_path):
    result = _run_harness(
        tmp_path / "esrch-stat-race",
        "print('payload completed')",
        inject_esrch_proc_scan_race=True,
    )

    assert result.returncode == 0, result.stderr
    receipt = json.loads(
        (tmp_path / "esrch-stat-race" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "completed"
    assert receipt["payload_exit_code"] == 0
    assert receipt["cleanup_verified"] is True
    assert receipt["cleanup_errors"] == []


def test_registered_worker_lowers_data_and_is_counted(tmp_path):
    payload = textwrap.dedent(
        """
        import multiprocessing, time
        from SpecEmbedding.utils.task_memory_budget import protect_current_worker
        def worker():
            protect_current_worker()
            time.sleep(1.4)
        context = multiprocessing.get_context("fork")
        child = context.Process(target=worker)
        child.start()
        child.join(5)
        if child.is_alive():
            child.terminate()
            child.join(1)
            raise SystemExit(41)
        raise SystemExit(child.exitcode or 0)
        """
    )

    result = _run_harness(
        tmp_path / "worker",
        payload,
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
    )

    assert result.returncode == 0, result.stderr
    receipt = json.loads((tmp_path / "worker" / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["terminal_state"] == "completed"
    assert receipt["worker_registration_count"] == 1
    snapshots = [
        json.loads(line)
        for line in (tmp_path / "worker" / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    process_records = [record for snapshot in snapshots for record in snapshot.get("processes", [])]
    worker_records = [record for record in process_records if record.get("role") == "dataloader_worker"]
    assert worker_records
    assert all(record["rlimit_data_soft"] == 40 * MIB for record in worker_records)


def test_pending_worker_with_exact_worker_limits_can_register(tmp_path):
    output_dir = tmp_path / "pending-worker-transition"
    marker = tmp_path / "worker-lowered-data"
    release = tmp_path / "allow-worker-registration"
    payload = textwrap.dedent(
        f"""
        import json, multiprocessing, resource, time
        from pathlib import Path
        from SpecEmbedding.utils.task_memory_budget import MIB, protect_current_worker

        output_dir = Path({str(output_dir)!r})
        marker = Path({str(marker)!r})
        release = Path({str(release)!r})
        worker_limits = (40 * MIB, 40 * MIB)

        def worker():
            original_setrlimit = resource.setrlimit
            def pause_after_worker_limit(resource_id, limits):
                original_setrlimit(resource_id, limits)
                if resource_id == resource.RLIMIT_DATA and tuple(limits) == worker_limits:
                    marker.write_text(str(__import__("os").getpid()))
                    deadline = time.monotonic() + 8
                    while not release.exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
            resource.setrlimit = pause_after_worker_limit
            protect_current_worker()

        child = multiprocessing.get_context("fork").Process(target=worker)
        child.start()
        deadline = time.monotonic() + 10
        transition_seen = False
        snapshots_path = output_dir / "snapshots.jsonl"
        while time.monotonic() < deadline:
            if snapshots_path.is_file():
                for line in snapshots_path.read_text(encoding="utf-8").splitlines():
                    try:
                        snapshot = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (
                        snapshot.get("guard_failure")
                        or not snapshot.get("processes")
                        or snapshot.get("owned_child_count") != 1
                        or snapshot.get("pending_worker_count") != 1
                    ):
                        continue
                    if any(
                        process.get("role") == "pending_worker_registration"
                        and process.get("rlimit_data_soft") == worker_limits[0]
                        and process.get("rlimit_data_hard") == worker_limits[1]
                        for process in snapshot["processes"]
                    ):
                        transition_seen = True
                        break
            if transition_seen:
                break
            time.sleep(0.02)
        release.write_text("register")
        child.join(8)
        if child.is_alive():
            child.kill()
            child.join(1)
            raise SystemExit(41)
        raise SystemExit(0 if transition_seen and child.exitcode == 0 else 42)
        """
    )

    result = _run_harness(
        output_dir,
        payload,
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
    )

    assert result.returncode == 0, result.stderr
    receipt = json.loads((output_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["terminal_state"] == "completed"
    assert receipt["worker_registration_count"] == 1
    snapshots = [
        json.loads(line)
        for line in (output_dir / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        not snapshot.get("guard_failure")
        and snapshot.get("owned_child_count") == 1
        and snapshot.get("pending_worker_count") == 1
        and any(
            process.get("role") == "pending_worker_registration"
            and process.get("rlimit_data_soft") == 40 * MIB
            and process.get("rlimit_data_hard") == 40 * MIB
            for process in snapshot.get("processes", [])
        )
        for snapshot in snapshots
    )


def test_pending_worker_with_mixed_data_limits_is_rejected(tmp_path):
    marker = tmp_path / "mixed-limits-ready"
    payload = textwrap.dedent(
        f"""
        import os, resource, time
        from pathlib import Path
        from SpecEmbedding.utils.task_memory_budget import MIB
        child = os.fork()
        if child == 0:
            resource.setrlimit(resource.RLIMIT_DATA, (40 * MIB, 48 * MIB))
            Path({str(marker)!r}).write_text(str(os.getpid()))
            time.sleep(60)
            os._exit(0)
        deadline = time.monotonic() + 8
        while not Path({str(marker)!r}).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(60)
        """
    )

    result = _run_harness(
        tmp_path / "mixed-worker-limits",
        payload,
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
    )

    assert result.returncode != 0
    receipt = json.loads(
        (tmp_path / "mixed-worker-limits" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "failed"
    assert "pending worker DATA limits" in receipt["failure_reason"]
    assert receipt["cleanup_verified"] is True


def test_pending_worker_reported_data_above_main_is_rejected(tmp_path):
    marker = tmp_path / "raised-limits-ready"
    payload = textwrap.dedent(
        f"""
        import os, time
        from pathlib import Path
        child = os.fork()
        if child == 0:
            Path({str(marker)!r}).write_text(str(os.getpid()))
            time.sleep(60)
            os._exit(0)
        deadline = time.monotonic() + 8
        while not Path({str(marker)!r}).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(60)
        """
    )

    # RLIMIT_DATA's inherited hard cap prevents a real unprivileged child from
    # raising above main, so inject that impossible /proc reading at the reader boundary.
    result = _run_harness(
        tmp_path / "raised-pending-data-limits",
        payload,
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
        pending_data_override_pid_file=marker,
    )

    assert result.returncode != 0
    receipt = json.loads(
        (tmp_path / "raised-pending-data-limits" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "failed"
    assert "pending worker DATA limits" in receipt["failure_reason"]
    assert receipt["cleanup_verified"] is True


def test_unregistered_child_still_expires_registration_deadline(tmp_path):
    payload = textwrap.dedent(
        """
        import multiprocessing, time
        child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(60,))
        child.start()
        time.sleep(60)
        """
    )

    result = _run_harness(
        tmp_path / "unregistered-child-timeout",
        payload,
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
        worker_registration_grace_seconds=0.2,
    )

    assert result.returncode != 0
    receipt = json.loads(
        (tmp_path / "unregistered-child-timeout" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "failed"
    assert "did not register its worker role before the grace deadline" in receipt["failure_reason"]
    assert receipt["cleanup_verified"] is True


def test_task_rss_threshold_stops_payload_and_preserves_trigger_snapshot(tmp_path):
    output_dir = tmp_path / "rss-stop"
    marker = tmp_path / "rss-allocation-started"
    payload = textwrap.dedent(
        """
        import os, time
        from pathlib import Path
        Path(%r).write_text(str(os.getpid()))
        allocation = bytearray(4 * 1024 * 1024)
        time.sleep(60)
        """
        % str(marker)
    )
    command = [sys.executable, "-c", payload]
    source = textwrap.dedent(
        """
        import json
        import os
        from dataclasses import replace
        from pathlib import Path
        from SpecEmbedding.utils.task_memory_budget import LinuxProcReader, MemoryBudget, MIB, run_supervised
        marker = Path(%r)
        main_command = json.loads(%r)
        class SyntheticRssReader(LinuxProcReader):
            def read_process(self, pid, include_pss=False):
                snapshot = super().read_process(pid, include_pss=include_pss)
                if snapshot.identity.pid == os.getpid() or (
                    snapshot.identity.ppid == os.getpid()
                    and snapshot.identity.sid != snapshot.identity.pid
                ):
                    return replace(snapshot, vmrss_bytes=8*MIB)
                if snapshot.identity.sid == snapshot.identity.pid and not marker.exists():
                    return replace(snapshot, vmrss_bytes=8*MIB)
                if marker.exists() and snapshot.identity.pid == int(marker.read_text()):
                    return replace(snapshot, vmrss_bytes=41*MIB)
                return snapshot
        receipt = run_supervised(
            main_command,
            MemoryBudget(64*MIB, 48*MIB, 40*MIB, 1*MIB, 0, None),
            Path(%r),
            proc_reader=SyntheticRssReader(),
        )
        print(json.dumps(receipt, sort_keys=True))
        raise SystemExit(0 if receipt["terminal_state"] == "completed" else 1)
        """
        % (str(marker), json.dumps(command), str(output_dir))
    )
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=str(REPO_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
        check=False,
    )

    assert result.returncode != 0
    receipt = json.loads((output_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["terminal_state"] == "failed"
    assert "task RSS sum" in receipt["failure_reason"]
    assert receipt["cleanup_verified"] is True
    snapshots = [
        json.loads(line)
        for line in (output_dir / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any("guard_failure" in item for item in snapshots)
    trigger = next(item for item in snapshots if item.get("task_rss_bytes", 0) > 40 * MIB)
    assert trigger["task_rss_bytes"] > trigger["budget"]["task_rss_stop_bytes"]
    assert "supervisor" in trigger["rss_accounting_roles"]
    assert "heartbeat_sentinel" in trigger["rss_accounting_roles"]
    assert trigger["processes"]


def test_unknown_child_is_rejected_and_cleaned_when_children_are_not_allowed(tmp_path):
    payload = textwrap.dedent(
        """
        import multiprocessing, time
        child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(60,))
        child.start()
        time.sleep(60)
        """
    )

    result = _run_harness(
        tmp_path / "unknown-child",
        payload,
        max_children=0,
    )

    assert result.returncode != 0
    receipt = json.loads((tmp_path / "unknown-child" / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["terminal_state"] == "failed"
    assert "owned child count" in receipt["failure_reason"]
    assert receipt["cleanup_verified"] is True


def test_observed_child_reparenting_fails_and_cleans_exact_identity(tmp_path):
    marker = tmp_path / "orphan-identity.json"
    payload = textwrap.dedent(
        """
        import json, os, time
        from pathlib import Path
        from SpecEmbedding.utils.task_memory_budget import LinuxProcReader
        child = os.fork()
        if child == 0:
            time.sleep(60)
            os._exit(0)
        identity = LinuxProcReader().read_identity(child)
        Path(%r).write_text(json.dumps({"pid": child, "starttime": identity.starttime}))
        time.sleep(3.5)
        """
        % str(marker)
    )

    result = _run_harness(
        tmp_path / "orphaned-child",
        payload,
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
    )

    assert result.returncode != 0
    receipt = json.loads(
        (tmp_path / "orphaned-child" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "failed"
    assert "detached from the payload tree" in receipt["failure_reason"]
    assert receipt["cleanup_verified"] is True
    child_info = json.loads(marker.read_text(encoding="utf-8"))
    reader = LinuxProcReader()
    try:
        child_identity = reader.read_identity(child_info["pid"])
        assert (
            child_identity.starttime != child_info["starttime"]
            or child_identity.state == "Z"
        )
    except ProcessGone:
        child_identity = None
    finally:
        if (
            child_identity is not None
            and child_identity.starttime == child_info["starttime"]
            and child_identity.state != "Z"
        ):
            _signal_owned(
                OwnedProcess(child_identity, "synthetic-test-child"),
                signal.SIGKILL,
                reader,
                known_owned={child_identity.key()},
            )


def test_worker_registration_failure_stops_payload(tmp_path):
    payload = textwrap.dedent(
        """
        import multiprocessing, os
        from SpecEmbedding.utils.task_memory_budget import WORKER_DATA_ENV, protect_current_worker
        os.environ.pop(WORKER_DATA_ENV)
        def worker():
            protect_current_worker()
        child = multiprocessing.get_context("fork").Process(target=worker)
        child.start()
        child.join(5)
        if child.is_alive():
            child.kill()
            child.join(1)
        """
    )

    result = _run_harness(
        tmp_path / "registration-failure",
        payload,
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
    )

    assert result.returncode != 0
    receipt = json.loads(
        (tmp_path / "registration-failure" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "failed"
    assert "reported protection failure" in receipt["failure_reason"]
    assert receipt["cleanup_verified"] is True


def test_host_headroom_failure_after_handshake_never_execs_payload(tmp_path):
    marker = tmp_path / "payload-ran"
    payload = "from pathlib import Path; Path(%r).write_text('ran')" % str(marker)
    result = _run_harness(
        tmp_path / "startup-failure",
        payload,
        host_values=[10**12, 0],
    )

    assert result.returncode != 0
    assert not marker.exists()
    receipt = json.loads(
        (tmp_path / "startup-failure" / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["terminal_state"] == "failed"
    assert receipt["exec_permitted"] is False
    assert receipt["cleanup_verified"] is True
    assert receipt["payload_exit_code"] not in (0, None)


@pytest.mark.parametrize("inject_esrch_proc_scan_race", [False, True])
def test_supervisor_signal_cleans_only_its_payload_and_writes_receipt(
    tmp_path, inject_esrch_proc_scan_race
):
    output_dir = tmp_path / "signal"
    marker = tmp_path / "payload.pid"
    payload = textwrap.dedent(
        """
        import os, time
        from pathlib import Path
        Path(%r).write_text(str(os.getpid()))
        time.sleep(60)
        """
        % str(marker)
    )
    harness = _harness_source(
        output_dir,
        [sys.executable, "-c", payload],
        inject_esrch_proc_scan_race=inject_esrch_proc_scan_race,
    )
    supervisor = subprocess.Popen(
        [sys.executable, "-c", harness],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        heartbeat = output_dir / "watchdog.heartbeat.json"
        while time.monotonic() < deadline and (
            not marker.exists() or not heartbeat.exists()
        ) and supervisor.poll() is None:
            time.sleep(0.05)
        assert marker.exists(), "bounded payload did not reach its startup marker"
        assert heartbeat.exists(), "watchdog did not write a heartbeat before signal cleanup"
        payload_pid = int(marker.read_text(encoding="ascii"))
        os.kill(supervisor.pid, signal.SIGTERM)
        assert supervisor.wait(timeout=10) != 0
        receipt = json.loads((output_dir / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["terminal_state"] == "failed"
        assert receipt["cleanup_verified"] is True
        assert receipt["payload_exit_code"] not in (0, None)
        assert "direct payload child did not reap before cleanup deadline" not in receipt[
            "cleanup_errors"
        ]
        assert receipt["failure_reason"] == "supervisor received SIGTERM"
        with pytest.raises(ProcessLookupError):
            os.kill(payload_pid, 0)
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait(timeout=5)


def test_watchdog_death_pdeathsig_stops_main_and_registered_worker(tmp_path):
    output_dir = tmp_path / "watchdog-death"
    main_marker = tmp_path / "main.pid"
    worker_marker = tmp_path / "worker.pid"
    payload = textwrap.dedent(
        """
        import multiprocessing, os, time
        from pathlib import Path
        from SpecEmbedding.utils.task_memory_budget import protect_current_worker
        def worker():
            protect_current_worker()
            Path(%r).write_text(str(os.getpid()))
            time.sleep(60)
        child = multiprocessing.get_context("fork").Process(target=worker)
        child.start()
        Path(%r).write_text(str(os.getpid()))
        time.sleep(60)
        """
        % (str(worker_marker), str(main_marker))
    )
    harness = _harness_source(
        output_dir,
        [sys.executable, "-c", payload],
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
    )
    supervisor = subprocess.Popen(
        [sys.executable, "-c", harness],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    reader = LinuxProcReader()
    identities = []
    try:
        heartbeat = output_dir / "watchdog.heartbeat.json"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (
            not main_marker.exists() or not worker_marker.exists() or not heartbeat.exists()
        ) and supervisor.poll() is None:
            time.sleep(0.05)
        assert main_marker.exists(), "main payload did not start"
        assert worker_marker.exists(), "worker did not register and start"
        assert heartbeat.exists(), "watchdog did not write a heartbeat"
        for marker in (main_marker, worker_marker):
            pid = int(marker.read_text(encoding="ascii"))
            identities.append(reader.read_identity(pid))
        supervisor_identity = reader.read_identity(supervisor.pid)
        main_pid = int(main_marker.read_text(encoding="ascii"))
        sentinel_candidates = [
            identity
            for identity in reader.scan_identities().values()
            if identity.ppid == supervisor_identity.pid and identity.pid != main_pid
        ]
        assert len(sentinel_candidates) == 1, "could not identify the dedicated heartbeat sentinel"
        identities.append(sentinel_candidates[0])
        supervisor.kill()
        supervisor.wait(timeout=5)
        deadline = time.monotonic() + 10
        remaining = set(identity.key() for identity in identities)
        while remaining and time.monotonic() < deadline:
            for identity in identities:
                if identity.key() not in remaining:
                    continue
                try:
                    current = reader.read_identity(identity.pid)
                except ProcessGone:
                    remaining.discard(identity.key())
                    continue
                if current.starttime != identity.starttime or current.state == "Z":
                    remaining.discard(identity.key())
            time.sleep(0.05)
        assert not remaining, "PDEATHSIG left a main or worker process alive"
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait(timeout=5)


def test_sigstop_watchdog_stale_heartbeat_kills_main_and_registered_worker(tmp_path):
    output_dir = tmp_path / "watchdog-stop"
    main_marker = tmp_path / "stopped-main.pid"
    worker_marker = tmp_path / "stopped-worker.pid"
    payload = textwrap.dedent(
        """
        import multiprocessing, os, time
        from pathlib import Path
        from SpecEmbedding.utils.task_memory_budget import protect_current_worker
        def worker():
            protect_current_worker()
            Path(%r).write_text(str(os.getpid()))
            time.sleep(60)
        child = multiprocessing.get_context("fork").Process(target=worker)
        child.start()
        Path(%r).write_text(str(os.getpid()))
        time.sleep(60)
        """
        % (str(worker_marker), str(main_marker))
    )
    harness = _harness_source(
        output_dir,
        [sys.executable, "-c", payload],
        main_data_mib=48,
        max_children=1,
        worker_data_mib=40,
    )
    supervisor = subprocess.Popen(
        [sys.executable, "-c", harness],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    reader = LinuxProcReader()
    supervisor_identity: Optional[ProcessIdentity] = None
    identities = []
    try:
        heartbeat = output_dir / "watchdog.heartbeat.json"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (
            not main_marker.exists() or not worker_marker.exists() or not heartbeat.exists()
        ) and supervisor.poll() is None:
            time.sleep(0.05)
        assert main_marker.exists(), "main payload did not start"
        assert worker_marker.exists(), "worker did not register and start"
        supervisor_identity = reader.read_identity(supervisor.pid)
        for marker in (main_marker, worker_marker):
            identities.append(reader.read_identity(int(marker.read_text(encoding="ascii"))))
        main_pid = identities[0].pid
        sentinel_candidates = [
            identity
            for identity in reader.scan_identities().values()
            if identity.ppid == supervisor_identity.pid and identity.pid != main_pid
        ]
        assert len(sentinel_candidates) == 1, "could not identify the dedicated heartbeat sentinel"
        sentinel_identity = sentinel_candidates[0]

        stopped_at = time.monotonic()
        os.kill(supervisor_identity.pid, signal.SIGSTOP)
        remaining = {identity.key() for identity in identities}
        deadline = stopped_at + 9.0
        while remaining and time.monotonic() < deadline:
            for identity in identities:
                if identity.key() not in remaining:
                    continue
                try:
                    current = reader.read_identity(identity.pid)
                except ProcessGone:
                    remaining.discard(identity.key())
                    continue
                if current.starttime != identity.starttime or current.state == "Z":
                    remaining.discard(identity.key())
            time.sleep(0.05)
        assert not remaining, "stale-heartbeat sentinel did not stop the payload tree in time"
        assert time.monotonic() - stopped_at < 9.0
        current_supervisor = reader.read_identity(supervisor_identity.pid)
        assert current_supervisor.starttime == supervisor_identity.starttime
        assert current_supervisor.state in ("T", "t"), "test supervisor was not still stopped"
        current_sentinel = reader.read_identity(sentinel_identity.pid)
        assert current_sentinel.starttime == sentinel_identity.starttime

        # Resume only the process whose PID/starttime was captured above.
        os.kill(supervisor_identity.pid, signal.SIGCONT)
        assert supervisor.wait(timeout=10) != 0
        receipt = json.loads((output_dir / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["terminal_state"] == "failed"
        assert receipt["cleanup_verified"] is True
        assert receipt["sentinel_cleanup_verified"] is True
        assert receipt["sentinel_status"]["state"] == "fail_closed"
        assert receipt["sentinel_status"]["reason"] == "heartbeat_stale"
        assert receipt["sentinel_status"]["signal_result"] == "signalled"
    finally:
        if supervisor.poll() is None:
            if supervisor_identity is not None:
                try:
                    current_supervisor = reader.read_identity(supervisor_identity.pid)
                except ProcessGone:
                    current_supervisor = None
                if (
                    current_supervisor is not None
                    and current_supervisor.starttime == supervisor_identity.starttime
                ):
                    if current_supervisor.state in ("T", "t"):
                        os.kill(supervisor_identity.pid, signal.SIGCONT)
                    os.kill(supervisor_identity.pid, signal.SIGTERM)
            else:
                supervisor.terminate()
            try:
                supervisor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                supervisor.kill()
                supervisor.wait(timeout=5)


def test_production_cli_rejects_output_outside_data1(tmp_path):
    from run_with_memory_budget import _production_output_path

    with pytest.raises(MemoryBudgetError, match="below /data1"):
        _production_output_path(tmp_path / "not-production")
