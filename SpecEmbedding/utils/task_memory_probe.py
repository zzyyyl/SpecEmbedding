"""Bounded stdlib-only probes for administrator-created task memory cgroups.

This module never creates or changes a cgroup.  It accepts no caller-provided
paths or allocation sizes.  The overlimit result is evidence for administrator
review only: a signal, fail counter, or missing final record does not prove a
local OOM boundary passed.
"""

import json
import os
import select
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from SpecEmbedding.utils.task_memory_guard import (
    GuardError,
    parse_proc_cgroup,
    read_process_identity,
    verify_memory_guard,
)

RAM_BYTES = 64 * 1024 * 1024
SWAP_BYTES = 0
INHERITANCE_BYTES = 1 * 1024 * 1024
OVERLIMIT_BYTES = 96 * 1024 * 1024
BLOCK_BYTES = 1 * 1024 * 1024
MAX_WALL_SECONDS = 20.0
CLEANUP_RESERVE_SECONDS = 3.0
FINALIZE_RESERVE_SECONDS = 2.0
TERM_GRACE_SECONDS = 0.5
MAX_PIPE_JSON_BYTES = 8192
MAX_TEXT_BYTES = 1024
READ_CHUNK_BYTES = 4096
FAILURE_EXIT_CODE = 78
CHILD_PROTOCOL_EXIT = 70
CHILD_MEMORY_ERROR_EXIT = 71
CHILD_DEADLINE_EXIT = 72

EXPECTED_CGROUPS = {
    "inheritance": "/system.slice/specembedding-memory-inheritance-20261004.service",
    "overlimit": "/system.slice/specembedding-memory-overlimit-20261004.service",
}

_V1_COUNTERS = (
    "memory.usage_in_bytes",
    "memory.max_usage_in_bytes",
    "memory.failcnt",
    "memory.memsw.usage_in_bytes",
    "memory.memsw.max_usage_in_bytes",
    "memory.memsw.failcnt",
)
_OOM_CONTROL_KEYS = ("oom_kill_disable", "under_oom", "oom_kill")


class ProbeError(RuntimeError):
    """A fail-closed probe protocol or boundary error."""


class ProbeTimeout(ProbeError):
    """The probe reached its fixed internal wall-clock bound."""


def _short_text(value: Any) -> str:
    text = str(value).replace("\x00", "?").replace("\n", " ").replace("\r", " ")
    return text[:MAX_TEXT_BYTES]


def _emit(event: str, **values: Any) -> None:
    """Write one small, flushed journal-friendly JSON line."""

    record = {"event": event, "monotonic_seconds": round(time.monotonic(), 3)}
    record.update(values)
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if len(encoded.encode("ascii")) > MAX_PIPE_JSON_BYTES:
        record = {
            "event": "record_oversize",
            "monotonic_seconds": round(time.monotonic(), 3),
            "original_event": _short_text(event),
        }
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    sys.stdout.write(encoded + "\n")
    sys.stdout.flush()


def _read_bounded(path: Path, limit: int = 8192) -> str:
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ProbeError("bounded controller/proc read exceeded limit")
    return payload.decode("ascii")


def _memory_controller_membership(pid: int) -> Tuple[str, str]:
    if type(pid) is not int or pid <= 0:
        raise ProbeError("invalid process ID for cgroup membership")
    path = Path("/proc/self/cgroup") if pid == os.getpid() else Path("/proc") / str(pid) / "cgroup"
    entries = parse_proc_cgroup(_read_bounded(path, 65536))
    v1 = [entry for entry in entries if "memory" in entry.controllers]
    if len(v1) == 1:
        return "v1", v1[0].path
    if v1:
        raise ProbeError("ambiguous child memory-controller membership")
    v2 = [entry for entry in entries if entry.hierarchy == "0" and not entry.controllers]
    if len(v2) != 1:
        raise ProbeError("no unique child unified-cgroup membership")
    return "v2", v2[0].path


def _identity_record(pid: int) -> Dict[str, int]:
    identity = read_process_identity(pid=pid)
    return {"pid": int(identity.pid), "starttime": int(identity.starttime)}


def _require_int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise ProbeError("invalid " + label)
    return value


def _compact_verified_limits(limits: Dict[str, Any]) -> Dict[str, Any]:
    requested = limits.get("requested", {})
    effective = limits.get("effective", {})
    selected_requested = ("ram_bytes", "swap_bytes", "memsw_total_bytes")
    selected_effective = ("ram_limit_bytes", "swap_limit_bytes", "memsw_total_bytes")
    selected_ancestor = (
        "path",
        "ram_limit_bytes",
        "memsw_total_bytes",
        "use_hierarchy",
        "oom_kill_disable",
    )
    ancestors = []
    for record in limits.get("ancestors", [])[:8]:
        if isinstance(record, dict):
            ancestors.append({key: record[key] for key in selected_ancestor if key in record})
    return {
        "requested": {key: requested[key] for key in selected_requested if key in requested},
        "effective": {key: effective[key] for key in selected_effective if key in effective},
        "ancestors": ancestors,
    }


def _validate_receipt(receipt: Dict[str, Any], mode: str) -> Dict[str, Any]:
    expected = EXPECTED_CGROUPS[mode]
    pid = os.getpid()
    identity = _identity_record(pid)
    cgroup = receipt.get("cgroup")
    if (receipt.get("ok") is not True
            or _require_int(receipt.get("pid"), "guard PID") != pid
            or _require_int(receipt.get("starttime"), "guard starttime") != identity["starttime"]
            or not isinstance(cgroup, dict)
            or cgroup.get("path") != expected
            or cgroup.get("expected_path") != expected
            or cgroup.get("dedicated") is not True
            or cgroup.get("processes") != [pid]
            or cgroup.get("child_cgroups") != []):
        raise ProbeError("task_memory_guard did not verify the expected dedicated parent group")
    version = cgroup.get("version")
    if version != "v1":
        raise ProbeError("fixed Phase B systemd units require the v1 memory controller")
    current_version, current_path = _memory_controller_membership(pid)
    if current_version != version or current_path != expected:
        raise ProbeError("parent /proc membership differs from task_memory_guard receipt")

    limits = receipt.get("limits")
    if not isinstance(limits, dict):
        raise ProbeError("task_memory_guard receipt has no limits")
    requested = limits.get("requested")
    effective = limits.get("effective")
    ancestors = limits.get("ancestors")
    if not isinstance(requested, dict) or not isinstance(effective, dict) or not isinstance(ancestors, list) or not ancestors:
        raise ProbeError("task_memory_guard returned incomplete limit details")
    if len(ancestors) > 8:
        raise ProbeError("task_memory_guard returned too many ancestors for a bounded receipt")
    current = ancestors[0]
    if not isinstance(current, dict) or current.get("path") != expected:
        raise ProbeError("task_memory_guard current-group limit record is mismatched")
    if requested.get("ram_bytes") != RAM_BYTES or requested.get("swap_bytes") != SWAP_BYTES:
        raise ProbeError("task_memory_guard request differs from the fixed probe budget")
    if (requested.get("memsw_total_bytes") != RAM_BYTES
            or current.get("ram_limit_bytes") != RAM_BYTES
            or current.get("memsw_total_bytes") != RAM_BYTES
            or current.get("use_hierarchy") != 1
            or current.get("oom_kill_disable") != 0
            or effective.get("ram_limit_bytes") is None
            or effective.get("ram_limit_bytes") > RAM_BYTES
            or effective.get("memsw_total_bytes") is None
            or effective.get("memsw_total_bytes") > RAM_BYTES):
        raise ProbeError("v1 current group does not have the fixed 64 MiB RAM/memsw envelope")

    group_path = cgroup.get("group_path")
    if not isinstance(group_path, str) or not Path(group_path).is_absolute():
        raise ProbeError("task_memory_guard returned an invalid controller filesystem path")
    return {
        "mode": mode,
        "expected_cgroup": expected,
        "version": version,
        "parent_identity": identity,
        "parent_cgroup": current_path,
        "group_path": group_path,
        "verified_limits": _compact_verified_limits(limits),
    }


def _preflight(mode: str) -> Dict[str, Any]:
    expected = EXPECTED_CGROUPS[mode]
    receipt = verify_memory_guard(RAM_BYTES, SWAP_BYTES, expected)
    return _validate_receipt(receipt, mode)


def _read_integer(path: Path) -> Optional[int]:
    try:
        value = _read_bounded(path).strip()
        if not value.isdigit():
            return None
        return int(value, 10)
    except (OSError, UnicodeError, ProbeError, ValueError):
        return None


def _read_key_value_counters(path: Path, allowed: Tuple[str, ...]) -> Dict[str, Optional[int]]:
    values = dict((key, None) for key in allowed)
    try:
        lines = _read_bounded(path).splitlines()
    except (OSError, UnicodeError, ProbeError):
        return values
    for line in lines[:64]:
        parts = line.replace(":", " ").split()
        if len(parts) == 2 and parts[0] in values and parts[1].isdigit():
            values[parts[0]] = int(parts[1], 10)
    return values


def _counter_snapshot(context: Dict[str, Any]) -> Dict[str, Any]:
    group = Path(context["group_path"])
    version = context["version"]
    if version == "v1":
        values = dict((name, _read_integer(group / name)) for name in _V1_COUNTERS)
        values["memory.oom_control"] = _read_key_value_counters(
            group / "memory.oom_control", _OOM_CONTROL_KEYS
        )
        return values
    raise ProbeError("fixed Phase B counter snapshot requires the v1 memory controller")


def _counter_deltas(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, int]:
    changes = {}
    for key, after_value in after.items():
        before_value = before.get(key)
        if isinstance(after_value, dict) and isinstance(before_value, dict):
            for child_key, child_after in after_value.items():
                child_before = before_value.get(child_key)
                if (type(child_after) is int and type(child_before) is int):
                    changes[key + "." + child_key] = child_after - child_before
        elif type(after_value) is int and type(before_value) is int:
            changes[key] = after_value - before_value
    return changes


def _pipe_write_json(fd: int, record: Dict[str, Any]) -> None:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"
    if len(payload) > MAX_PIPE_JSON_BYTES:
        raise ProbeError("probe pipe JSON exceeds its fixed bound")
    offset = 0
    while offset < len(payload):
        offset += os.write(fd, payload[offset:])


def _pipe_read_json(fd: int, deadline: float) -> Optional[Dict[str, Any]]:
    payload = bytearray()
    while len(payload) <= MAX_PIPE_JSON_BYTES:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ProbeTimeout("probe pipe read reached the fixed deadline")
        ready, _writeable, _exceptional = select.select([fd], [], [], remaining)
        if not ready:
            raise ProbeTimeout("probe pipe read reached the fixed deadline")
        chunk = os.read(fd, min(READ_CHUNK_BYTES, MAX_PIPE_JSON_BYTES + 1 - len(payload)))
        if not chunk:
            if not payload:
                return None
            raise ProbeError("probe pipe ended inside a JSON record")
        payload.extend(chunk)
        if b"\n" in payload:
            line, separator, trailing = bytes(payload).partition(b"\n")
            if not separator or trailing or len(line) > MAX_PIPE_JSON_BYTES:
                raise ProbeError("probe pipe record framing is invalid")
            try:
                record = json.loads(line.decode("ascii"))
            except (UnicodeError, ValueError) as exc:
                raise ProbeError("probe pipe record is invalid JSON") from exc
            if not isinstance(record, dict):
                raise ProbeError("probe pipe record is not an object")
            return record
    raise ProbeError("probe pipe JSON exceeds its fixed bound")


def _child_wait_for_permit(fd: int, deadline: float) -> bool:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    ready, _writeable, _exceptional = select.select([fd], [], [], remaining)
    if not ready:
        return False
    return os.read(fd, 4) == b"GO\n"


def _controller_and_identity(pid: int) -> Dict[str, Any]:
    identity = _identity_record(pid)
    version, path = _memory_controller_membership(pid)
    return {"identity": identity, "version": version, "path": path}


def _child_report(mode: str, context: Dict[str, Any]) -> Dict[str, Any]:
    child = _controller_and_identity(os.getpid())
    parent_pid = os.getppid()
    parent = _controller_and_identity(parent_pid)
    return {
        "event": "child_ready",
        "ok": True,
        "mode": mode,
        "child": child,
        "parent": parent,
        "expected_cgroup": context["expected_cgroup"],
    }


def _page_size() -> int:
    try:
        value = int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        value = 4096
    return value if 0 < value <= BLOCK_BYTES else 4096


def _touch_allocation_block(size: int) -> bytearray:
    block = bytearray(size)
    step = _page_size()
    for offset in range(0, size, step):
        block[offset] = 0xA5
    return block


def _allocation_target(mode: str) -> int:
    if mode == "inheritance":
        return INHERITANCE_BYTES
    if mode == "overlimit":
        return OVERLIMIT_BYTES
    raise ProbeError("unknown probe mode")


def _allocate_payload(
    mode: str,
    deadline: float,
    progress: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Any], List[Any]]:
    target = _allocation_target(mode)
    blocks = []
    allocated = 0
    state = progress if progress is not None else {}
    state.update({"allocated_bytes": 0, "in_progress_upper_bound_bytes": 0})
    try:
        while allocated < target:
            if time.monotonic() >= deadline:
                return {"status": "deadline", "allocated_bytes": allocated}, blocks
            block_size = min(BLOCK_BYTES, target - allocated)
            state["in_progress_upper_bound_bytes"] = block_size
            block = _touch_allocation_block(block_size)
            blocks.append(block)
            allocated += block_size
            state["allocated_bytes"] = allocated
            state["in_progress_upper_bound_bytes"] = 0
    except MemoryError:
        possible = min(state["in_progress_upper_bound_bytes"], max(0, target - allocated))
        return {
            "status": "memory_error",
            "allocated_bytes": allocated,
            "in_progress_upper_bound_bytes": possible,
        }, blocks
    except ProbeTimeout:
        possible = min(state["in_progress_upper_bound_bytes"], max(0, target - allocated))
        return {
            "status": "deadline",
            "allocated_bytes": allocated,
            "in_progress_upper_bound_bytes": possible,
        }, blocks
    return {"status": "allocation_complete", "allocated_bytes": allocated}, blocks


def _alarm_deadline(_signum: int, _frame: Any) -> None:
    raise ProbeTimeout("child allocation reached the fixed deadline")


def _allocate_with_deadline(mode: str, deadline: float) -> Tuple[Dict[str, Any], List[Any]]:
    """Bound slow page touching with a child-local timer as well as loop checks."""

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return {"status": "deadline", "allocated_bytes": 0}, []
    progress = {"allocated_bytes": 0, "in_progress_upper_bound_bytes": 0}
    previous_handler = signal.signal(signal.SIGALRM, _alarm_deadline)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        return _allocate_payload(mode, deadline, progress)
    except ProbeTimeout:
        target = _allocation_target(mode)
        possible = min(
            progress["in_progress_upper_bound_bytes"],
            max(0, target - progress["allocated_bytes"]),
        )
        return {
            "status": "deadline",
            "allocated_bytes": progress["allocated_bytes"],
            "in_progress_upper_bound_bytes": possible,
        }, []
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _child_main(
    report_fd: int,
    permit_fd: int,
    mode: str,
    context: Dict[str, Any],
    allocation_deadline: float,
) -> int:
    blocks = []
    try:
        try:
            report = _child_report(mode, context)
        except Exception as exc:
            _pipe_write_json(report_fd, {
                "event": "child_ready", "ok": False, "error": _short_text(exc),
            })
            return CHILD_PROTOCOL_EXIT
        _pipe_write_json(report_fd, report)
        if not _child_wait_for_permit(permit_fd, allocation_deadline):
            _pipe_write_json(report_fd, {
                "event": "child_finished", "status": "protocol_not_permitted",
                "allocated_bytes": 0,
            })
            return CHILD_PROTOCOL_EXIT
        started = time.monotonic()
        allocation, blocks = _allocate_with_deadline(mode, allocation_deadline)
        allocation["elapsed_seconds"] = round(time.monotonic() - started, 3)
        allocation["event"] = "child_finished"
        allocation["counters_after_allocation"] = _counter_snapshot(context)
        _pipe_write_json(report_fd, allocation)
        if allocation["status"] == "allocation_complete":
            return 0
        if allocation["status"] == "memory_error":
            return CHILD_MEMORY_ERROR_EXIT
        return CHILD_DEADLINE_EXIT
    except BaseException as exc:
        try:
            _pipe_write_json(report_fd, {
                "event": "child_finished", "status": "protocol_failure",
                "error": _short_text(exc),
            })
        except BaseException:
            pass
        return CHILD_PROTOCOL_EXIT
    finally:
        try:
            os.close(report_fd)
        except OSError:
            pass
        try:
            os.close(permit_fd)
        except OSError:
            pass
        # Local references keep touched blocks alive until process exit.


def _confirm_child_before_permit(
    child_report: Dict[str, Any], child_pid: int, context: Dict[str, Any]
) -> Dict[str, int]:
    if (child_report.get("event") != "child_ready" or child_report.get("ok") is not True
            or child_report.get("mode") != context["mode"]
            or child_report.get("expected_cgroup") != context["expected_cgroup"]):
        raise ProbeError("child did not provide a valid pre-allocation identity report")
    child = child_report.get("child")
    reported_parent = child_report.get("parent")
    if not isinstance(child, dict) or not isinstance(reported_parent, dict):
        raise ProbeError("child identity report is incomplete")
    child_identity = child.get("identity")
    child_version = child.get("version")
    child_path = child.get("path")
    if (not isinstance(child_identity, dict)
            or type(child_identity.get("pid")) is not int
            or type(child_identity.get("starttime")) is not int
            or child_identity["pid"] != child_pid
            or child_version != context["version"]
            or child_path != context["expected_cgroup"]):
        raise ProbeError("child report is outside the expected memory-controller group")

    observed_parent = _controller_and_identity(os.getpid())
    observed_child = _controller_and_identity(child_pid)
    expected_parent = context["parent_identity"]
    if (observed_parent["identity"] != expected_parent
            or observed_parent["version"] != context["version"]
            or observed_parent["path"] != context["expected_cgroup"]
            or reported_parent != observed_parent
            or observed_child["identity"] != child_identity
            or observed_child["version"] != context["version"]
            or observed_child["path"] != context["expected_cgroup"]):
        raise ProbeError("parent/child identity or actual controller membership changed")
    return child_identity


def _status_record(status: int) -> Dict[str, Any]:
    if os.WIFEXITED(status):
        return {"kind": "exit", "exit_code": os.WEXITSTATUS(status)}
    if os.WIFSIGNALED(status):
        return {"kind": "signal", "signal": os.WTERMSIG(status)}
    return {"kind": "unknown_wait_status", "raw_status": int(status)}


def _waitpid_nonblocking(pid: int) -> Optional[int]:
    try:
        waited, status = os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        return None
    return status if waited == pid else None


def _wait_until(pid: int, deadline: float) -> Optional[int]:
    while time.monotonic() < deadline:
        status = _waitpid_nonblocking(pid)
        if status is not None:
            return status
        time.sleep(min(0.025, max(0.0, deadline - time.monotonic())))
    return _waitpid_nonblocking(pid)


def _child_still_matches(pid: int, starttime: int, expected_path: str, version: str) -> bool:
    try:
        identity = _identity_record(pid)
        observed_version, observed_path = _memory_controller_membership(pid)
    except Exception:
        return False
    return (identity == {"pid": pid, "starttime": starttime}
            and observed_version == version and observed_path == expected_path)


def _cleanup_child(
    pid: int,
    identity: Optional[Dict[str, int]],
    context: Dict[str, Any],
    deadline: float,
) -> Dict[str, Any]:
    status = _waitpid_nonblocking(pid)
    if status is not None:
        return {"status": "reaped_before_cleanup", "wait": _status_record(status)}
    if time.monotonic() >= deadline:
        return {"status": "cleanup_window_expired", "signal_sent": False}
    if not identity or not _child_still_matches(
        pid, identity.get("starttime", -1), context["expected_cgroup"], context["version"]
    ):
        return {"status": "refused_identity_or_cgroup_mismatch", "signal_sent": False}
    if time.monotonic() >= deadline:
        return {"status": "cleanup_window_expired", "signal_sent": False}
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return {"status": "term_failed", "signal_sent": False, "error": _short_text(exc)}
    term_deadline = min(deadline, time.monotonic() + TERM_GRACE_SECONDS)
    status = _wait_until(pid, term_deadline)
    if status is not None:
        return {"status": "terminated", "signal_sent": "SIGTERM", "wait": _status_record(status)}
    if time.monotonic() >= deadline:
        return {"status": "cleanup_deadline_reached", "signal_sent": "SIGTERM"}
    if not _child_still_matches(
        pid, identity.get("starttime", -1), context["expected_cgroup"], context["version"]
    ):
        return {"status": "refused_identity_or_cgroup_mismatch", "signal_sent": "SIGTERM"}
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError as exc:
        return {"status": "kill_failed", "signal_sent": "SIGTERM", "error": _short_text(exc)}
    status = _wait_until(pid, deadline)
    if status is None:
        return {"status": "child_not_reaped_before_deadline", "signal_sent": "SIGKILL"}
    return {"status": "terminated", "signal_sent": "SIGKILL", "wait": _status_record(status)}


def _classify_outcome(mode: str, child_result: Optional[Dict[str, Any]], wait: Optional[Dict[str, Any]], timed_out: bool) -> Dict[str, Any]:
    if timed_out:
        return {"status": "timeout_cleanup_required", "exit_code": FAILURE_EXIT_CODE}
    if wait is None:
        return {"status": "missing_child_exit_status", "exit_code": FAILURE_EXIT_CODE}
    if wait.get("kind") == "signal":
        return {
            "status": "child_signal_cause_unconfirmed",
            "signal": wait.get("signal"),
            "cause_confirmed": False,
            "admin_review_required": True,
            "exit_code": FAILURE_EXIT_CODE,
        }
    if wait.get("kind") != "exit":
        return {"status": "protocol_failure", "exit_code": FAILURE_EXIT_CODE}
    exit_code = wait.get("exit_code")
    result_status = child_result.get("status") if isinstance(child_result, dict) else None
    if result_status == "protocol_failure" or result_status == "protocol_not_permitted":
        return {"status": "protocol_failure", "exit_code": FAILURE_EXIT_CODE}
    if result_status == "memory_error":
        return {"status": "memory_error_without_kernel_signal", "exit_code": FAILURE_EXIT_CODE}
    if result_status == "deadline":
        return {"status": "internal_deadline_reached", "exit_code": FAILURE_EXIT_CODE}
    if mode == "inheritance":
        if (exit_code == 0 and result_status == "allocation_complete"
                and child_result.get("allocated_bytes") == INHERITANCE_BYTES):
            return {"status": "inheritance_observed", "inheritance_observed": True, "exit_code": 0}
        return {"status": "inheritance_probe_failed", "exit_code": FAILURE_EXIT_CODE}
    if exit_code == 0 and result_status == "allocation_complete":
        return {"status": "overlimit_unexpected_survival", "exit_code": FAILURE_EXIT_CODE}
    if exit_code == CHILD_MEMORY_ERROR_EXIT:
        return {"status": "memory_error_without_kernel_signal", "exit_code": FAILURE_EXIT_CODE}
    if exit_code == CHILD_DEADLINE_EXIT:
        return {"status": "internal_deadline_reached", "exit_code": FAILURE_EXIT_CODE}
    return {"status": "protocol_failure", "exit_code": FAILURE_EXIT_CODE}


def _run_parent_after_fork(
    mode: str,
    context: Dict[str, Any],
    pid: int,
    report_read: int,
    permit_write: int,
    allocation_deadline: float,
    cleanup_deadline: float,
    hard_deadline: float,
) -> int:
    child_identity = None
    child_result = None
    wait_status = None
    wait_record = None
    cleanup = None
    cleanup_attempted = False
    timed_out = False
    permit_sent = False
    protocol_failure = None
    try:
        ready = _pipe_read_json(report_read, allocation_deadline)
        if ready is None:
            raise ProbeError("child ended before its identity report")
        _emit("child_report", mode=mode, report=ready)
        child_identity = _confirm_child_before_permit(ready, pid, context)
        _emit("child_membership_confirmed", mode=mode, child=child_identity,
              cgroup=context["expected_cgroup"], version=context["version"])
        _emit("child_allocation_permit", mode=mode,
              payload_bytes=_allocation_target(mode), page_touching=True)
        if os.write(permit_write, b"GO\n") != 3:
            raise ProbeError("short child permit write")
        permit_sent = True
        child_result = _pipe_read_json(report_read, allocation_deadline)
        if child_result is not None:
            _emit("child_result", mode=mode, result=child_result)
        wait_status = _wait_until(pid, allocation_deadline)
        if wait_status is None:
            timed_out = True
            cleanup_attempted = True
            cleanup = _cleanup_child(pid, child_identity, context, cleanup_deadline)
            if isinstance(cleanup, dict) and isinstance(cleanup.get("wait"), dict):
                wait_record = cleanup["wait"]
    except ProbeTimeout as exc:
        timed_out = True
        protocol_failure = _short_text(exc)
    except (ProbeError, OSError, ValueError, KeyError, TypeError) as exc:
        protocol_failure = _short_text(exc)
    finally:
        for fd in (permit_write, report_read):
            try:
                os.close(fd)
            except OSError:
                pass

    if wait_status is None and wait_record is None and not cleanup_attempted:
        # EOF from the permit pipe tells a pre-permit child to exit without
        # allocating.  A verified child may be signalled only after a fresh
        # PID/starttime and same-controller-path check.
        short_deadline = min(cleanup_deadline, time.monotonic() + 0.5)
        wait_status = _wait_until(pid, short_deadline)
        if wait_status is None and child_identity is not None:
            cleanup_attempted = True
            cleanup = _cleanup_child(pid, child_identity, context, cleanup_deadline)
            if isinstance(cleanup, dict) and isinstance(cleanup.get("wait"), dict):
                wait_record = cleanup["wait"]
        if wait_status is None and wait_record is None and not permit_sent:
            cleanup = {"status": "not_reaped_unverified_child", "signal_sent": False}

    if wait_status is not None:
        wait_record = _status_record(wait_status)
    elif wait_record is None:
        wait_record = None
    after_counters = _counter_snapshot(context)
    postflight_limits = None
    if time.monotonic() < hard_deadline:
        try:
            postflight = _preflight(mode)
            parent_still_bound = postflight["parent_identity"] == context["parent_identity"]
            postflight_limits = postflight["verified_limits"]
        except Exception as exc:
            parent_still_bound = False
            protocol_failure = protocol_failure or _short_text(exc)
    else:
        parent_still_bound = False
        protocol_failure = protocol_failure or "postflight skipped at fixed wall-clock deadline"
    outcome = _classify_outcome(mode, child_result, wait_record, timed_out)
    if protocol_failure:
        outcome = {"status": "protocol_failure", "exit_code": FAILURE_EXIT_CODE}
    if not parent_still_bound and (wait_status is not None or wait_record is not None):
        outcome = {"status": "postflight_boundary_failure", "exit_code": FAILURE_EXIT_CODE}
    _emit("counters_after", mode=mode, counters=after_counters,
          delta=_counter_deltas(context["counters_before"], after_counters))
    _emit("probe_outcome", mode=mode, outcome=outcome, wait=wait_record,
          cleanup=cleanup, parent_still_bound=parent_still_bound,
          postflight_verified_limits=postflight_limits,
          admin_review_required=(mode == "overlimit" or outcome["exit_code"] != 0),
          kernel_limit_verified=False if mode == "overlimit" else None)
    return int(outcome["exit_code"])


def run_probe(mode: str) -> int:
    """Run one fixed Phase B mode after fail-closed boundary verification."""

    if mode not in EXPECTED_CGROUPS:
        _emit("probe_rejected", status="invalid_mode")
        return FAILURE_EXIT_CODE
    started = time.monotonic()
    hard_deadline = started + MAX_WALL_SECONDS
    cleanup_deadline = hard_deadline - FINALIZE_RESERVE_SECONDS
    allocation_deadline = cleanup_deadline - CLEANUP_RESERVE_SECONDS
    try:
        context = _preflight(mode)
        context["counters_before"] = _counter_snapshot(context)
    except (GuardError, ProbeError, OSError, ValueError, KeyError, TypeError) as exc:
        _emit("preflight_failed", mode=mode, expected_cgroup=EXPECTED_CGROUPS[mode],
              error=_short_text(exc), forked=False, allocation_started=False)
        return FAILURE_EXIT_CODE
    _emit("probe_started", mode=mode, parent=context["parent_identity"],
          memory_controller={"version": context["version"], "path": context["parent_cgroup"]},
          verified_limits=context["verified_limits"],
          expected_cgroup=context["expected_cgroup"], budget={"ram_bytes": RAM_BYTES,
          "memsw_total_bytes": RAM_BYTES, "independent_swap_cap": False})
    _emit("counters_before", mode=mode, counters=context["counters_before"])
    if time.monotonic() >= allocation_deadline:
        _emit("probe_outcome", mode=mode, outcome={"status": "pre_fork_deadline", "exit_code": FAILURE_EXIT_CODE},
              forked=False, allocation_started=False)
        return FAILURE_EXIT_CODE

    report_read = report_write = permit_read = permit_write = None
    try:
        report_read, report_write = os.pipe()
        permit_read, permit_write = os.pipe()
    except OSError as exc:
        for fd in (report_read, report_write, permit_read, permit_write):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        _emit("pipe_setup_failed", mode=mode, error=_short_text(exc), forked=False)
        return FAILURE_EXIT_CODE
    try:
        pid = os.fork()
    except OSError as exc:
        for fd in (report_read, report_write, permit_read, permit_write):
            try:
                os.close(fd)
            except OSError:
                pass
        _emit("fork_failed", mode=mode, error=_short_text(exc), allocation_started=False)
        return FAILURE_EXIT_CODE
    if pid == 0:
        try:
            os.close(report_read)
            os.close(permit_write)
            exit_code = _child_main(report_write, permit_read, mode, context, allocation_deadline)
        except BaseException:
            exit_code = CHILD_PROTOCOL_EXIT
        os._exit(exit_code)

    for fd in (report_write, permit_read):
        try:
            os.close(fd)
        except OSError:
            pass
    _emit("child_forked", mode=mode, child_pid=pid)
    return _run_parent_after_fork(
        mode, context, pid, report_read, permit_write, allocation_deadline,
        cleanup_deadline, hard_deadline
    )


__all__ = ["EXPECTED_CGROUPS", "FAILURE_EXIT_CODE", "run_probe"]
