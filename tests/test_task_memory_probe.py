import signal

import pytest

import probe_task_memory
from SpecEmbedding.utils import task_memory_probe as probe

EXPECTED = "/system.slice/specembedding-memory-overlimit-20261004.service"
PARENT_IDENTITY = {"pid": 123, "starttime": 456}
CHILD_IDENTITY = {"pid": 124, "starttime": 789}


def _context(mode="overlimit"):
    expected = probe.EXPECTED_CGROUPS[mode]
    return {
        "mode": mode,
        "expected_cgroup": expected,
        "parent_identity": PARENT_IDENTITY,
        "parent_cgroup": expected,
        "version": "v1",
        "group_path": "/tmp/synthetic-memory-cgroup",
        "counters_before": {},
        "verified_limits": {},
    }


def test_cli_exposes_only_the_two_fixed_modes(monkeypatch):
    calls = []
    monkeypatch.setattr(probe_task_memory, "run_probe", lambda mode: calls.append(mode) or 0)

    assert probe_task_memory.main(["--mode", "inheritance"]) == 0
    assert calls == ["inheritance"]
    with pytest.raises(SystemExit):
        probe_task_memory.main(["--mode", "overlimit", "--allocation-bytes", "1"])
    assert calls == ["inheritance"]


def test_failed_boundary_refuses_before_fork_or_allocation(monkeypatch):
    events = []

    def fail_preflight(_mode):
        raise probe.ProbeError("synthetic boundary failure")

    monkeypatch.setattr(probe, "_preflight", fail_preflight)
    monkeypatch.setattr(probe, "_emit", lambda event, **fields: events.append((event, fields)))
    monkeypatch.setattr(probe.os, "fork", lambda: pytest.fail("fork must not be called"))
    monkeypatch.setattr(
        probe, "_touch_allocation_block", lambda _size: pytest.fail("allocation must not start")
    )

    assert probe.run_probe("overlimit") == probe.FAILURE_EXIT_CODE
    assert events[0][0] == "preflight_failed"
    assert events[0][1]["forked"] is False
    assert events[0][1]["allocation_started"] is False


def test_receipt_validation_retains_compact_actual_ancestor_limits(monkeypatch):
    mode = "overlimit"
    expected = probe.EXPECTED_CGROUPS[mode]
    pid = 123
    current = {
        "path": expected,
        "ram_limit_bytes": probe.RAM_BYTES,
        "memsw_total_bytes": probe.RAM_BYTES,
        "use_hierarchy": 1,
        "oom_kill_disable": 0,
    }
    ancestor = {
        "path": "/system.slice",
        "ram_limit_bytes": 256 * 1024 * 1024,
        "memsw_total_bytes": 256 * 1024 * 1024,
        "use_hierarchy": 1,
        "oom_kill_disable": 0,
    }
    limits = {
        "requested": {"ram_bytes": probe.RAM_BYTES, "swap_bytes": 0,
                      "memsw_total_bytes": probe.RAM_BYTES},
        "effective": {"ram_limit_bytes": probe.RAM_BYTES,
                      "memsw_total_bytes": probe.RAM_BYTES},
        "ancestors": [current, ancestor],
    }
    receipt = {
        "ok": True,
        "pid": pid,
        "starttime": 456,
        "cgroup": {
            "version": "v1",
            "path": expected,
            "expected_path": expected,
            "group_path": "/sys/fs/cgroup/memory/system.slice/probe.service",
            "processes": [pid],
            "child_cgroups": [],
            "dedicated": True,
        },
        "limits": limits,
    }
    monkeypatch.setattr(probe.os, "getpid", lambda: pid)
    monkeypatch.setattr(probe, "_identity_record", lambda _pid: PARENT_IDENTITY)
    monkeypatch.setattr(probe, "_memory_controller_membership", lambda _pid: ("v1", expected))

    context = probe._validate_receipt(receipt, mode)

    assert context["verified_limits"]["ancestors"] == [
        {
            "path": expected,
            "ram_limit_bytes": probe.RAM_BYTES,
            "memsw_total_bytes": probe.RAM_BYTES,
            "use_hierarchy": 1,
            "oom_kill_disable": 0,
        },
        {
            "path": "/system.slice",
            "ram_limit_bytes": 256 * 1024 * 1024,
            "memsw_total_bytes": 256 * 1024 * 1024,
            "use_hierarchy": 1,
            "oom_kill_disable": 0,
        },
    ]

    broken = dict(receipt)
    broken["limits"] = dict(limits)
    broken["limits"]["ancestors"] = [dict(current, memsw_total_bytes=probe.RAM_BYTES + 1), ancestor]
    with pytest.raises(probe.ProbeError, match="64 MiB RAM/memsw"):
        probe._validate_receipt(broken, mode)


def test_overlimit_allocator_has_a_fixed_96_mib_total_cap(monkeypatch):
    requested = []
    monkeypatch.setattr(probe.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(probe, "_touch_allocation_block", lambda size: requested.append(size) or bytearray(1))

    result, blocks = probe._allocate_payload("overlimit", deadline=100.0)

    assert result == {"status": "allocation_complete", "allocated_bytes": 96 * probe.BLOCK_BYTES}
    assert len(blocks) == 96
    assert len(requested) == 96
    assert set(requested) == {probe.BLOCK_BYTES}
    assert sum(requested) == probe.OVERLIMIT_BYTES


def test_allocator_stops_at_deadline_and_reports_memory_error(monkeypatch):
    clock = iter((0.0, 0.0, 10.0))
    touched = []
    monkeypatch.setattr(probe.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(probe, "_touch_allocation_block", lambda size: touched.append(size) or bytearray(1))

    deadline_result, blocks = probe._allocate_payload("overlimit", deadline=10.0)
    assert deadline_result == {"status": "deadline", "allocated_bytes": 2 * probe.BLOCK_BYTES}
    assert len(blocks) == 2
    assert len(touched) == 2

    touched.clear()

    def exhaust_on_third_block(size):
        touched.append(size)
        if len(touched) == 3:
            raise MemoryError("synthetic allocation failure")
        return bytearray(1)

    monkeypatch.setattr(probe.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(probe, "_touch_allocation_block", exhaust_on_third_block)
    memory_result, memory_blocks = probe._allocate_payload("overlimit", deadline=10.0)
    assert memory_result == {
        "status": "memory_error",
        "allocated_bytes": 2 * probe.BLOCK_BYTES,
        "in_progress_upper_bound_bytes": probe.BLOCK_BYTES,
    }
    assert len(memory_blocks) == 2


def test_alarm_timeout_preserves_completed_blocks_and_partial_upper_bound(monkeypatch):
    monkeypatch.setattr(probe.signal, "signal", lambda *_args: signal.SIG_DFL)
    monkeypatch.setattr(probe.signal, "setitimer", lambda *_args: (0.0, 0.0))

    def timed_allocator(_mode, _deadline, progress):
        progress["allocated_bytes"] = 5 * probe.BLOCK_BYTES
        progress["in_progress_upper_bound_bytes"] = probe.BLOCK_BYTES
        raise probe.ProbeTimeout("synthetic timer interruption")

    monkeypatch.setattr(probe, "_allocate_payload", timed_allocator)
    result, blocks = probe._allocate_with_deadline(
        "overlimit", deadline=probe.time.monotonic() + 1.0
    )

    assert result == {
        "status": "deadline",
        "allocated_bytes": 5 * probe.BLOCK_BYTES,
        "in_progress_upper_bound_bytes": probe.BLOCK_BYTES,
    }
    assert blocks == []
    assert result["allocated_bytes"] + result["in_progress_upper_bound_bytes"] <= probe.OVERLIMIT_BYTES


def test_child_identity_mismatch_fails_before_permit_gate(monkeypatch):
    context = _context()
    child = {
        "identity": CHILD_IDENTITY,
        "version": "v1",
        "path": "/system.slice/other.service",
    }
    report = {
        "event": "child_ready",
        "ok": True,
        "mode": "overlimit",
        "expected_cgroup": EXPECTED,
        "child": child,
        "parent": {"identity": PARENT_IDENTITY, "version": "v1", "path": EXPECTED},
    }
    monkeypatch.setattr(probe, "_controller_and_identity", lambda _pid: pytest.fail("must reject child report first"))
    monkeypatch.setattr(probe, "_allocate_payload", lambda *_args: pytest.fail("allocation must not start"))

    with pytest.raises(probe.ProbeError, match="child report is outside"):
        probe._confirm_child_before_permit(report, CHILD_IDENTITY["pid"], context)


def test_timeout_cleanup_signals_only_the_same_verified_child(monkeypatch):
    context = _context()
    signals = []
    monkeypatch.setattr(probe, "_waitpid_nonblocking", lambda _pid: None)
    monkeypatch.setattr(probe.os, "kill", lambda pid, sig: signals.append((pid, sig)))

    monkeypatch.setattr(probe, "_child_still_matches", lambda *_args: False)
    refused = probe._cleanup_child(
        CHILD_IDENTITY["pid"], CHILD_IDENTITY, context,
        deadline=probe.time.monotonic() + 100.0,
    )
    assert refused["status"] == "refused_identity_or_cgroup_mismatch"
    assert signals == []

    monkeypatch.setattr(probe, "_child_still_matches", lambda *_args: True)
    monkeypatch.setattr(probe, "_wait_until", lambda *_args: signal.SIGTERM)
    cleaned = probe._cleanup_child(
        CHILD_IDENTITY["pid"], CHILD_IDENTITY, context,
        deadline=probe.time.monotonic() + 100.0,
    )
    assert cleaned["status"] == "terminated"
    assert cleaned["signal_sent"] == "SIGTERM"
    assert signals == [(CHILD_IDENTITY["pid"], signal.SIGTERM)]


def test_parent_wait_reserves_cleanup_time_and_preserves_one_cleanup_receipt(monkeypatch):
    context = _context()
    ready = {"event": "child_ready", "ok": True}
    child_result = {"event": "child_finished", "status": "deadline", "allocated_bytes": 0}
    wait_receipt = {"kind": "signal", "signal": signal.SIGTERM}
    wait_calls = []
    cleanup_calls = []
    emitted = []
    reads = iter((ready, child_result))

    monkeypatch.setattr(probe, "_pipe_read_json", lambda *_args: next(reads))
    monkeypatch.setattr(probe, "_confirm_child_before_permit", lambda *_args: CHILD_IDENTITY)
    monkeypatch.setattr(probe.os, "write", lambda _fd, payload: len(payload))
    monkeypatch.setattr(probe.os, "close", lambda _fd: None)

    def wait_until(pid, deadline):
        wait_calls.append((pid, deadline))
        return None

    def cleanup(pid, identity, _context, deadline):
        cleanup_calls.append((pid, identity, deadline))
        return {"status": "terminated", "signal_sent": "SIGTERM", "wait": wait_receipt}

    monkeypatch.setattr(probe, "_wait_until", wait_until)
    monkeypatch.setattr(probe, "_cleanup_child", cleanup)
    monkeypatch.setattr(probe, "_counter_snapshot", lambda _context: {})
    monkeypatch.setattr(probe, "_preflight", lambda _mode: context.copy())
    monkeypatch.setattr(probe, "_emit", lambda event, **fields: emitted.append((event, fields)))
    monkeypatch.setattr(probe.time, "monotonic", lambda: 10.0)

    result = probe._run_parent_after_fork(
        "overlimit", context, CHILD_IDENTITY["pid"], 101, 102,
        allocation_deadline=15.0, cleanup_deadline=18.0, hard_deadline=20.0,
    )

    assert result == probe.FAILURE_EXIT_CODE
    assert wait_calls == [(CHILD_IDENTITY["pid"], 15.0)]
    assert cleanup_calls == [(CHILD_IDENTITY["pid"], CHILD_IDENTITY, 18.0)]
    outcome = [fields for event, fields in emitted if event == "probe_outcome"][-1]
    assert outcome["wait"] == wait_receipt
    assert outcome["cleanup"]["wait"] == wait_receipt


@pytest.mark.parametrize(
    ("mode", "result", "wait", "timed_out", "expected"),
    [
        (
            "overlimit",
            {"status": "allocation_complete", "allocated_bytes": probe.OVERLIMIT_BYTES},
            {"kind": "exit", "exit_code": 0},
            False,
            "overlimit_unexpected_survival",
        ),
        (
            "overlimit",
            None,
            {"kind": "signal", "signal": signal.SIGKILL},
            False,
            "child_signal_cause_unconfirmed",
        ),
        (
            "overlimit",
            {"status": "memory_error", "allocated_bytes": 2 * probe.BLOCK_BYTES},
            {"kind": "exit", "exit_code": probe.CHILD_MEMORY_ERROR_EXIT},
            False,
            "memory_error_without_kernel_signal",
        ),
        (
            "overlimit",
            {"status": "protocol_failure"},
            {"kind": "exit", "exit_code": probe.CHILD_PROTOCOL_EXIT},
            False,
            "protocol_failure",
        ),
        (
            "inheritance",
            {"status": "allocation_complete", "allocated_bytes": probe.INHERITANCE_BYTES},
            {"kind": "exit", "exit_code": 0},
            False,
            "inheritance_observed",
        ),
        ("overlimit", None, None, True, "timeout_cleanup_required"),
    ],
)
def test_outcome_classifier_keeps_distinct_nonpassing_results(
    mode, result, wait, timed_out, expected
):
    outcome = probe._classify_outcome(mode, result, wait, timed_out)
    assert outcome["status"] == expected
    assert outcome["exit_code"] == (0 if expected == "inheritance_observed" else probe.FAILURE_EXIT_CODE)
    if expected == "child_signal_cause_unconfirmed":
        assert outcome["cause_confirmed"] is False
        assert outcome["admin_review_required"] is True


def test_partial_pipe_setup_closes_already_open_descriptors(monkeypatch):
    context = _context()
    monkeypatch.setattr(probe, "_preflight", lambda _mode: context.copy())
    monkeypatch.setattr(probe, "_counter_snapshot", lambda _context: {})
    monkeypatch.setattr(probe, "_emit", lambda *_args, **_kwargs: None)
    real_pipe = probe.os.pipe
    opened = real_pipe()
    calls = iter((opened, OSError("synthetic second pipe failure")))

    def pipe_then_fail():
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(probe.os, "pipe", pipe_then_fail)
    monkeypatch.setattr(probe.os, "fork", lambda: pytest.fail("fork must not follow pipe failure"))

    assert probe.run_probe("overlimit") == probe.FAILURE_EXIT_CODE
    for fd in opened:
        with pytest.raises(OSError):
            probe.os.fstat(fd)


def test_pipe_json_framing_uses_a_small_bounded_record():
    read_fd, write_fd = probe.os.pipe()
    try:
        expected = {"event": "child_ready", "identity": CHILD_IDENTITY, "mode": "inheritance"}
        probe._pipe_write_json(write_fd, expected)
        probe.os.close(write_fd)
        write_fd = -1
        record = probe._pipe_read_json(read_fd, probe.time.monotonic() + 1.0)
    finally:
        probe.os.close(read_fd)
        if write_fd >= 0:
            probe.os.close(write_fd)

    assert record == expected


def test_fork_failure_closes_every_pipe(monkeypatch):
    context = _context()
    monkeypatch.setattr(probe, "_preflight", lambda _mode: context.copy())
    monkeypatch.setattr(probe, "_counter_snapshot", lambda _context: {})
    monkeypatch.setattr(probe, "_emit", lambda *_args, **_kwargs: None)
    real_pipe = probe.os.pipe
    opened = []

    def tracked_pipe():
        fds = real_pipe()
        opened.extend(fds)
        return fds

    monkeypatch.setattr(probe.os, "pipe", tracked_pipe)
    monkeypatch.setattr(probe.os, "fork", lambda: (_ for _ in ()).throw(OSError("synthetic fork failure")))
    monkeypatch.setattr(
        probe, "_touch_allocation_block", lambda _size: pytest.fail("allocation must not start")
    )

    assert probe.run_probe("overlimit") == probe.FAILURE_EXIT_CODE
    assert len(opened) == 4
    for fd in opened:
        with pytest.raises(OSError):
            probe.os.fstat(fd)
