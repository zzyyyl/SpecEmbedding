"""Unprivileged process-tree memory supervision for bounded task launches.

This module deliberately uses only the Python standard library.  It supplies
per-process RLIMIT_AS/RLIMIT_DATA, a strict Linux process-topology watchdog, and
best-effort task RSS/headroom termination.  It does not create a task-wide RAM
hard limit; cgroups remain the only supported task-wide hard-limit mechanism.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import resource
import secrets
import select
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

PROTOCOL_ENV = "SPECEMBED_MEMORY_BUDGET_PROTOCOL"
REGISTER_FD_ENV = "SPECEMBED_MEMORY_BUDGET_REGISTER_FD"
MAIN_PID_ENV = "SPECEMBED_MEMORY_BUDGET_MAIN_PID"
MAIN_STARTTIME_ENV = "SPECEMBED_MEMORY_BUDGET_MAIN_STARTTIME"
MAIN_SID_ENV = "SPECEMBED_MEMORY_BUDGET_MAIN_SID"
MAIN_AS_ENV = "SPECEMBED_MEMORY_BUDGET_MAIN_AS_LIMIT_BYTES"
MAIN_DATA_ENV = "SPECEMBED_MEMORY_BUDGET_MAIN_DATA_LIMIT_BYTES"
WORKER_DATA_ENV = "SPECEMBED_MEMORY_BUDGET_WORKER_DATA_LIMIT_BYTES"

_BOOTSTRAP_WORKER_DATA_ENV = "SPECEMBED_MEMORY_BUDGET_BOOTSTRAP_WORKER_DATA_BYTES"

MIB = 1024 * 1024
SUPERVISOR_AS_BYTES = 256 * MIB
SUPERVISOR_DATA_BYTES = 128 * MIB
POLL_INTERVAL_SECONDS = 1.0
STARTUP_TIMEOUT_SECONDS = 30.0
WORKER_REGISTRATION_GRACE_SECONDS = 30.0
TERM_GRACE_SECONDS = 1.0
KILL_GRACE_SECONDS = 2.0
MAX_REGISTRATION_LINE_BYTES = 4096
MAX_OWNED_CHILDREN = 256
PSS_INTERVAL_SECONDS = 10.0
SENTINEL_AS_BYTES = 64 * MIB
SENTINEL_DATA_BYTES = 32 * MIB
SENTINEL_STALE_SECONDS = 5.0
SENTINEL_POLL_SECONDS = 0.25
SENTINEL_STOP_TIMEOUT_SECONDS = 2.0
PROC_STATUS_RETRY_TIMEOUT_SECONDS = 0.25
PROC_STATUS_RETRY_INTERVAL_SECONDS = 0.01
_PROC_MEMORY_STATUS_FIELDS = frozenset(("VmRSS", "VmData", "VmSize"))
_PIDFD_OPEN_SYSCALL_BY_ARCH = {
    "x86_64": 434,
    "amd64": 434,
}
_PIDFD_SEND_SIGNAL_SYSCALL_BY_ARCH = {
    "x86_64": 424,
    "amd64": 424,
}


class MemoryBudgetError(RuntimeError):
    """Raised when the requested process-level protection cannot be verified."""


class ProcessGone(Exception):
    """A process disappeared during a /proc lookup."""


class _MissingProcStatusFields(MemoryBudgetError):
    def __init__(self, pid: int, missing: Iterable[str]) -> None:
        self.missing = frozenset(missing)
        super().__init__(
            "missing %s in live /proc/%d/status" % (", ".join(sorted(self.missing)), pid)
        )


@dataclass(frozen=True)
class MemoryBudget:
    main_as_bytes: int
    main_data_bytes: int
    task_rss_stop_bytes: int
    min_host_available_bytes: int
    max_owned_children: int
    worker_data_bytes: Optional[int]

    def validate(self) -> None:
        values = {
            "main_as_bytes": self.main_as_bytes,
            "main_data_bytes": self.main_data_bytes,
            "task_rss_stop_bytes": self.task_rss_stop_bytes,
            "min_host_available_bytes": self.min_host_available_bytes,
        }
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise MemoryBudgetError("%s must be a positive finite byte count" % name)
        _parse_positive_finite_limit(self.main_as_bytes, "main_as_bytes")
        _parse_positive_finite_limit(self.main_data_bytes, "main_data_bytes")
        if self.main_data_bytes > self.main_as_bytes:
            raise MemoryBudgetError("main DATA limit cannot exceed main AS limit")
        if (
            isinstance(self.max_owned_children, bool)
            or not isinstance(self.max_owned_children, int)
            or self.max_owned_children < 0
            or self.max_owned_children > MAX_OWNED_CHILDREN
        ):
            raise MemoryBudgetError(
                "max_owned_children must be between 0 and %d" % MAX_OWNED_CHILDREN
            )
        if self.max_owned_children:
            if self.worker_data_bytes is None:
                raise MemoryBudgetError("worker_data_bytes is required when children are allowed")
            if (
                isinstance(self.worker_data_bytes, bool)
                or not isinstance(self.worker_data_bytes, int)
                or self.worker_data_bytes <= 0
            ):
                raise MemoryBudgetError("worker_data_bytes must be a positive finite byte count")
            if self.worker_data_bytes > self.main_data_bytes:
                raise MemoryBudgetError("worker DATA limit cannot exceed main DATA limit")
        elif self.worker_data_bytes is not None:
            raise MemoryBudgetError("worker_data_bytes must be omitted when max_owned_children is 0")


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    ppid: int
    sid: int
    starttime: int
    state: str

    def key(self) -> Tuple[int, int]:
        return self.pid, self.starttime


@dataclass(frozen=True)
class ProcessSnapshot:
    identity: ProcessIdentity
    vmrss_bytes: int
    vmdata_bytes: int
    vmsize_bytes: int
    rlimit_as_soft: Optional[int]
    rlimit_as_hard: Optional[int]
    rlimit_data_soft: Optional[int]
    rlimit_data_hard: Optional[int]
    pss_bytes: Optional[int] = None
    pss_error: Optional[str] = None

    def as_json(self) -> Dict[str, Any]:
        result = asdict(self)
        result["identity"] = asdict(self.identity)
        return result


@dataclass
class OwnedProcess:
    identity: ProcessIdentity
    role: str
    pidfd: Optional[int] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_proc_stat(pid: int, raw: str) -> ProcessIdentity:
    right = raw.rfind(")")
    left = raw.find("(")
    if left < 0 or right < left:
        raise MemoryBudgetError("malformed /proc/%d/stat command field" % pid)
    fields = raw[right + 1 :].strip().split()
    # The remainder begins at field 3: state, ppid, pgrp, session, ... starttime.
    if len(fields) < 20:
        raise MemoryBudgetError("short /proc/%d/stat record" % pid)
    try:
        state = fields[0]
        ppid = int(fields[1], 10)
        sid = int(fields[3], 10)
        starttime = int(fields[19], 10)
    except (ValueError, IndexError) as error:
        raise MemoryBudgetError("invalid /proc/%d/stat identity fields" % pid) from error
    return ProcessIdentity(pid=pid, ppid=ppid, sid=sid, starttime=starttime, state=state)


def _parse_kb_status(raw: str, pid: int) -> Tuple[int, int, int]:
    values: Dict[str, int] = {}
    for line in raw.splitlines():
        key, separator, tail = line.partition(":")
        if not separator or key not in ("VmRSS", "VmData", "VmSize"):
            continue
        pieces = tail.split()
        if len(pieces) < 2 or pieces[1] != "kB":
            raise MemoryBudgetError("malformed %s in /proc/%d/status" % (key, pid))
        try:
            values[key] = int(pieces[0], 10) * 1024
        except ValueError as error:
            raise MemoryBudgetError("invalid %s in /proc/%d/status" % (key, pid)) from error
    missing = _PROC_MEMORY_STATUS_FIELDS.difference(values)
    if missing:
        raise _MissingProcStatusFields(pid, missing)
    return values["VmRSS"], values["VmData"], values["VmSize"]


def _parse_limit_value(value: str) -> Optional[int]:
    if value == "unlimited":
        return None
    try:
        return int(value, 10)
    except ValueError as error:
        raise MemoryBudgetError("invalid /proc/limits value %r" % value) from error


def _parse_proc_limits(raw: str, pid: int) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    rows: Dict[str, Tuple[Optional[int], Optional[int]]] = {}
    labels = {
        "Max address space": "as",
        "Max data size": "data",
    }
    for line in raw.splitlines():
        stripped = line.strip()
        for label, key in labels.items():
            if stripped.startswith(label):
                fields = stripped.split()
                if len(fields) < 5:
                    raise MemoryBudgetError("malformed %s in /proc/%d/limits" % (label, pid))
                rows[key] = (_parse_limit_value(fields[3]), _parse_limit_value(fields[4]))
                break
    if "as" not in rows or "data" not in rows:
        raise MemoryBudgetError("missing AS/DATA limits in live /proc/%d/limits" % pid)
    return rows["as"][0], rows["as"][1], rows["data"][0], rows["data"][1]


class LinuxProcReader:
    """Read Linux process facts. Tests may inject a separate fake reader into the API."""

    def __init__(self, proc_root: str = "/proc") -> None:
        self.proc_root = Path(proc_root)

    def read_identity(self, pid: int) -> ProcessIdentity:
        path = self.proc_root / str(pid) / "stat"
        try:
            raw = path.read_text(encoding="ascii")
        except FileNotFoundError as error:
            raise ProcessGone() from error
        except OSError as error:
            if error.errno == errno.ESRCH:
                raise ProcessGone() from error
            raise MemoryBudgetError("cannot read %s: %s" % (path, error)) from error
        identity = _parse_proc_stat(pid, raw)
        if identity.state == "Z":
            return identity
        return identity

    def _details_failure_is_terminal(
        self, pid: int, expected: ProcessIdentity, read_error: BaseException
    ) -> bool:
        """Recheck identity once before classifying an incomplete /proc read."""

        try:
            current = self.read_identity(pid)
        except ProcessGone:
            return True
        except MemoryBudgetError as identity_error:
            raise MemoryBudgetError(
                "cannot verify PID %d identity after incomplete /proc details read: %s"
                % (pid, identity_error)
            ) from read_error
        if current.key() != expected.key():
            raise MemoryBudgetError(
                "PID %d identity changed during incomplete /proc details read" % pid
            ) from read_error
        return current.state == "Z"

    def read_process(self, pid: int, include_pss: bool = False) -> ProcessSnapshot:
        identity_before = self.read_identity(pid)
        if identity_before.state == "Z":
            return ProcessSnapshot(identity_before, 0, 0, 0, None, None, None, None)
        base = self.proc_root / str(pid)
        retry_deadline: Optional[float] = None
        retried_missing_status = False
        while True:
            if retried_missing_status:
                current = self.read_identity(pid)
                if not _identity_matches(current, identity_before):
                    raise MemoryBudgetError(
                        "PID %d identity changed during bounded status recheck" % pid
                    )
                if current.state == "Z":
                    raise ProcessGone()
            try:
                status = (base / "status").read_text(encoding="ascii")
                vmrss, vmdata, vmsize = _parse_kb_status(status, pid)
                limits = (base / "limits").read_text(encoding="ascii")
                as_soft, as_hard, data_soft, data_hard = _parse_proc_limits(limits, pid)
            except _MissingProcStatusFields as error:
                if error.missing != _PROC_MEMORY_STATUS_FIELDS:
                    if self._details_failure_is_terminal(pid, identity_before, error):
                        raise ProcessGone() from error
                    raise
                if retry_deadline is None:
                    retry_deadline = time.monotonic() + PROC_STATUS_RETRY_TIMEOUT_SECONDS
                if self._details_failure_is_terminal(pid, identity_before, error):
                    raise ProcessGone() from error
                remaining = retry_deadline - time.monotonic()
                if remaining <= 0:
                    raise MemoryBudgetError(
                        "%s; all memory fields remained absent through the bounded status recheck"
                        % error
                    ) from error
                retried_missing_status = True
                time.sleep(min(PROC_STATUS_RETRY_INTERVAL_SECONDS, remaining))
                continue
            except (OSError, UnicodeError, MemoryBudgetError) as error:
                if self._details_failure_is_terminal(pid, identity_before, error):
                    raise ProcessGone() from error
                if isinstance(error, MemoryBudgetError):
                    raise
                raise MemoryBudgetError("cannot read live process %d details: %s" % (pid, error)) from error
            break
        pss_bytes = None
        pss_error = None
        if include_pss:
            try:
                smaps = (base / "smaps_rollup").read_text(encoding="ascii")
                for line in smaps.splitlines():
                    if line.startswith("Pss:"):
                        fields = line.split()
                        if len(fields) >= 2 and fields[2] == "kB":
                            pss_bytes = int(fields[1], 10) * 1024
                        break
                if pss_bytes is None:
                    pss_error = "Pss field missing"
            except (OSError, ValueError) as error:
                pss_error = str(error)
        identity_after = self.read_identity(pid)
        if identity_after.key() != identity_before.key():
            if retried_missing_status:
                raise MemoryBudgetError(
                    "PID %d identity changed while collecting metrics after bounded status recheck" % pid
                )
            raise ProcessGone()
        return ProcessSnapshot(
            identity=identity_after,
            vmrss_bytes=vmrss,
            vmdata_bytes=vmdata,
            vmsize_bytes=vmsize,
            rlimit_as_soft=as_soft,
            rlimit_as_hard=as_hard,
            rlimit_data_soft=data_soft,
            rlimit_data_hard=data_hard,
            pss_bytes=pss_bytes,
            pss_error=pss_error,
        )

    def scan_identities(self) -> Dict[int, ProcessIdentity]:
        try:
            names = os.listdir(str(self.proc_root))
        except OSError as error:
            raise MemoryBudgetError("cannot scan %s: %s" % (self.proc_root, error)) from error
        result: Dict[int, ProcessIdentity] = {}
        for name in names:
            if not name.isdigit():
                continue
            pid = int(name, 10)
            try:
                result[pid] = self.read_identity(pid)
            except ProcessGone:
                continue
        return result

    def memory_available_bytes(self) -> int:
        path = self.proc_root / "meminfo"
        try:
            raw = path.read_text(encoding="ascii")
        except OSError as error:
            raise MemoryBudgetError("cannot read host memory headroom: %s" % error) from error
        for line in raw.splitlines():
            if line.startswith("MemAvailable:"):
                fields = line.split()
                if len(fields) != 3 or fields[2] != "kB":
                    break
                try:
                    return int(fields[1], 10) * 1024
                except ValueError:
                    break
        raise MemoryBudgetError("MemAvailable is missing or malformed in %s" % path)


def _read_self_memory() -> Tuple[int, int, int]:
    reader = LinuxProcReader()
    snapshot = reader.read_process(os.getpid())
    return snapshot.vmrss_bytes, snapshot.vmdata_bytes, snapshot.vmsize_bytes


def _read_starttime(pid: int) -> int:
    return LinuxProcReader().read_identity(pid).starttime


def _set_pdeathsig(sig: int) -> None:
    """Set and read back Linux PR_SET_PDEATHSIG using libc only."""

    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    if prctl(1, ctypes.c_void_p(sig), 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    actual = ctypes.c_int()
    if prctl(2, ctypes.byref(actual), 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    if actual.value != sig:
        raise MemoryBudgetError("PDEATHSIG readback did not match the requested signal")


def _bootstrap_main() -> None:
    """Run in a tiny stdlib-only process before the fixed payload argv is exec'd."""

    handshake_fd: Optional[int] = None
    permit_fd: Optional[int] = None
    stage = "parse bootstrap arguments"
    args = sys.argv[1:]
    try:
        delimiter = args.index("--")
    except ValueError:
        os.write(2, b"memory budget bootstrap failure: command delimiter is missing\n")
        os._exit(120)
    header = args[:delimiter]
    command = args[delimiter + 1 :]
    if len(header) != 7 or not command:
        os.write(2, b"memory budget bootstrap failure: malformed bootstrap argv\n")
        os._exit(120)
    try:
        stage = "decode bootstrap limits and parent identity"
        handshake_fd = int(header[0], 10)
        permit_fd = int(header[1], 10)
        register_fd = int(header[2], 10)
        main_as = int(header[3], 10)
        main_data = int(header[4], 10)
        parent_pid = int(header[5], 10)
        parent_starttime = int(header[6], 10)
        stage = "verify supervisor identity"
        parent_now = os.getppid()
        if parent_now != parent_pid or _read_starttime(parent_pid) != parent_starttime:
            raise MemoryBudgetError("supervisor PID/starttime changed before PDEATHSIG setup")
        stage = "set SIGKILL parent-death signal"
        _set_pdeathsig(signal.SIGKILL)
        if os.getppid() != parent_pid or _read_starttime(parent_pid) != parent_starttime:
            raise MemoryBudgetError("supervisor exited during PDEATHSIG setup")
        stage = "apply finite main AS limit"
        resource.setrlimit(resource.RLIMIT_AS, (main_as, main_as))
        stage = "apply finite main DATA limit"
        resource.setrlimit(resource.RLIMIT_DATA, (main_data, main_data))
        stage = "read back finite main limits"
        if resource.getrlimit(resource.RLIMIT_AS) != (main_as, main_as):
            raise MemoryBudgetError("main AS limits did not read back exactly")
        if resource.getrlimit(resource.RLIMIT_DATA) != (main_data, main_data):
            raise MemoryBudgetError("main DATA limits did not read back exactly")
        stage = "prepare worker registration descriptor"
        os.set_blocking(register_fd, False)
        os.set_inheritable(register_fd, True)
        pid = os.getpid()
        stage = "read bootstrap process mappings"
        identity = LinuxProcReader().read_identity(pid)
        vmrss, vmdata, vmsize = _read_self_memory()
        handshake = {
            "pid": pid,
            "starttime": identity.starttime,
            "ppid": os.getppid(),
            "sid": os.getsid(0),
            "pdeathsig": signal.SIGKILL,
            "rlimit_as": list(resource.getrlimit(resource.RLIMIT_AS)),
            "rlimit_data": list(resource.getrlimit(resource.RLIMIT_DATA)),
            "vmrss_bytes": vmrss,
            "vmdata_bytes": vmdata,
            "vmsize_bytes": vmsize,
        }
        stage = "send and await bootstrap handshake"
        handshake_bytes = json.dumps(handshake, separators=(",", ":")).encode("ascii") + b"\n"
        if os.write(handshake_fd, handshake_bytes) != len(handshake_bytes):
            raise MemoryBudgetError("bootstrap handshake pipe write was incomplete")
        permit = os.read(permit_fd, 64)
        os.close(handshake_fd)
        os.close(permit_fd)
        handshake_fd = None
        permit_fd = None
        if permit != b"EXEC\n":
            raise MemoryBudgetError("supervisor did not permit payload exec")
        stage = "prepare fixed payload environment"
        environment = os.environ
        environment[PROTOCOL_ENV] = "1"
        environment[REGISTER_FD_ENV] = str(register_fd)
        environment[MAIN_PID_ENV] = str(pid)
        environment[MAIN_STARTTIME_ENV] = str(identity.starttime)
        environment[MAIN_SID_ENV] = str(pid)
        environment[MAIN_AS_ENV] = str(main_as)
        environment[MAIN_DATA_ENV] = str(main_data)
        environment.pop(WORKER_DATA_ENV, None)
        worker_data = environment.pop(_BOOTSTRAP_WORKER_DATA_ENV, "")
        if worker_data:
            environment[WORKER_DATA_ENV] = worker_data
        stage = "exec fixed payload argv"
        os.execvpe(command[0], command, environment)
    except BaseException as error:
        detail = "%s: %s: %s" % (stage, type(error).__name__, str(error)[:700])
        failure = json.dumps({"bootstrap_error": detail}, separators=(",", ":")).encode("ascii", "replace") + b"\n"
        if len(failure) > 1024:
            failure = b'{"bootstrap_error":"bootstrap failure detail exceeded bound"}\n'
        if handshake_fd is not None:
            try:
                os.write(handshake_fd, failure)
                os.close(handshake_fd)
            except OSError:
                pass
        if permit_fd is not None:
            try:
                os.close(permit_fd)
            except OSError:
                pass
        try:
            os.write(2, ("memory budget bootstrap failure: " + detail + "\n").encode("utf-8", "replace")[:1024])
        except OSError:
            pass
        os._exit(126)


def _bootstrap_code() -> str:
    module_path = Path(__file__).resolve()
    return "import runpy; runpy.run_path(%r)['_bootstrap_main']()" % str(module_path)


def _sentinel_code() -> str:
    module_path = Path(__file__).resolve()
    return "import runpy; runpy.run_path(%r)['_sentinel_main']()" % str(module_path)


def _sentinel_main() -> None:
    """Watch a bounded heartbeat and kill only the verified payload identity."""

    ready_fd: Optional[int] = None
    control_fd: Optional[int] = None
    payload_pidfd: Optional[int] = None
    status_path: Optional[Path] = None
    stage = "parse sentinel arguments"
    ready_sent = False
    exit_code = 126
    status: Dict[str, Any] = {}
    try:
        args = sys.argv[1:]
        if len(args) != 10:
            raise MemoryBudgetError("sentinel argv did not match the protocol")
        ready_fd = int(args[0], 10)
        control_fd = int(args[1], 10)
        heartbeat_path = Path(args[2])
        status_path = Path(args[3])
        token = args[4]
        supervisor_pid = int(args[5], 10)
        supervisor_starttime = int(args[6], 10)
        payload_pid = int(args[7], 10)
        payload_starttime = int(args[8], 10)
        stale_ns = int(args[9], 10)
        if not token or len(token) > 128 or stale_ns <= 0:
            raise MemoryBudgetError("sentinel token or stale deadline is invalid")
        stage = "verify supervisor parent identity"
        proc = LinuxProcReader()
        if os.getppid() != supervisor_pid or _read_starttime(supervisor_pid) != supervisor_starttime:
            raise MemoryBudgetError("sentinel supervisor PID/starttime changed before setup")
        stage = "set and read back SIGKILL parent-death signal"
        _set_pdeathsig(signal.SIGKILL)
        if os.getppid() != supervisor_pid or _read_starttime(supervisor_pid) != supervisor_starttime:
            raise MemoryBudgetError("supervisor exited during sentinel PDEATHSIG setup")
        stage = "check sentinel mapping before lowering limits"
        _, vmdata, vmsize = _read_self_memory()
        for resource_id, requested, label in (
            (resource.RLIMIT_AS, SENTINEL_AS_BYTES, "AS"),
            (resource.RLIMIT_DATA, SENTINEL_DATA_BYTES, "DATA"),
        ):
            _, inherited_hard = resource.getrlimit(resource_id)
            if inherited_hard != resource.RLIM_INFINITY and requested > inherited_hard:
                raise MemoryBudgetError("sentinel %s cap exceeds inherited hard limit" % label)
            mapped = vmsize if label == "AS" else vmdata
            if mapped > requested:
                raise MemoryBudgetError("sentinel current mappings exceed proposed %s cap" % label)
            resource.setrlimit(resource_id, (requested, requested))
            if resource.getrlimit(resource_id) != (requested, requested):
                raise MemoryBudgetError("sentinel %s cap failed exact readback" % label)
        stage = "verify payload PID/starttime and open pidfd"
        payload_identity = proc.read_identity(payload_pid)
        expected_payload = ProcessIdentity(payload_pid, supervisor_pid, payload_pid, payload_starttime, "S")
        if not _identity_matches(payload_identity, expected_payload):
            raise MemoryBudgetError("sentinel payload PID/starttime changed before readiness")
        payload_pidfd = _pidfd_open(payload_identity, proc)
        payload_owned = OwnedProcess(payload_identity, "main", payload_pidfd)
        _require_pidfd_for_atomic_signal(payload_owned, "payload watched by sentinel", proc)
        stage = "verify initial heartbeat"
        heartbeat = _read_sentinel_heartbeat(heartbeat_path)
        _validate_sentinel_heartbeat(
            heartbeat,
            token,
            supervisor_pid,
            supervisor_starttime,
            payload_pid,
            payload_starttime,
            time.monotonic_ns(),
        )
        sentinel_identity = proc.read_identity(os.getpid())
        sentinel_snapshot = proc.read_process(os.getpid())
        ready = {
            "pid": os.getpid(),
            "starttime": sentinel_identity.starttime,
            "ppid": os.getppid(),
            "sid": os.getsid(0),
            "rlimit_as": [sentinel_snapshot.rlimit_as_soft, sentinel_snapshot.rlimit_as_hard],
            "rlimit_data": [sentinel_snapshot.rlimit_data_soft, sentinel_snapshot.rlimit_data_hard],
            "vmdata_bytes": sentinel_snapshot.vmdata_bytes,
            "vmsize_bytes": sentinel_snapshot.vmsize_bytes,
            "pdeathsig": signal.SIGKILL,
        }
        stage = "send sentinel readiness handshake"
        raw_ready = json.dumps(ready, separators=(",", ":")).encode("ascii") + b"\n"
        if len(raw_ready) > 2048 or os.write(ready_fd, raw_ready) != len(raw_ready):
            raise MemoryBudgetError("sentinel readiness handshake was incomplete")
        os.close(ready_fd)
        ready_fd = None
        ready_sent = True
        os.set_blocking(control_fd, False)
        previous_sequence = -1
        previous_monotonic = 0
        while True:
            readable, _, _ = select.select([control_fd], [], [], SENTINEL_POLL_SECONDS)
            if readable:
                control = os.read(control_fd, 64)
                if control == b"STOP\n":
                    status = {
                        "state": "stopped",
                        "time": _now_iso(),
                        "sentinel_pid": os.getpid(),
                        "sentinel_starttime": sentinel_identity.starttime,
                        "main_pid": payload_pid,
                        "main_starttime": payload_starttime,
                    }
                    exit_code = 0
                    break
                raise MemoryBudgetError("sentinel received an invalid control message")
            stage = "verify supervisor identity while watching heartbeat"
            try:
                current_parent = proc.read_identity(supervisor_pid)
            except (ProcessGone, MemoryBudgetError):
                current_parent = None
            if (
                os.getppid() != supervisor_pid
                or current_parent is None
                or current_parent.starttime != supervisor_starttime
            ):
                reason = "supervisor_identity_changed"
            else:
                reason = ""
            try:
                heartbeat = _read_sentinel_heartbeat(heartbeat_path)
                _validate_sentinel_heartbeat(
                    heartbeat,
                    token,
                    supervisor_pid,
                    supervisor_starttime,
                    payload_pid,
                    payload_starttime,
                    time.monotonic_ns(),
                )
                sequence = int(heartbeat["sample_sequence"])
                beat_monotonic = int(heartbeat["monotonic_ns"])
                if sequence < previous_sequence or beat_monotonic < previous_monotonic:
                    raise MemoryBudgetError("heartbeat sequence or monotonic clock moved backwards")
                previous_sequence = sequence
                previous_monotonic = beat_monotonic
            except Exception as error:
                reason = reason or "invalid_heartbeat: %s" % str(error)[:300]
            else:
                if time.monotonic_ns() - beat_monotonic > stale_ns:
                    reason = reason or "heartbeat_stale"
            if reason:
                status = {
                    "state": "fail_closed",
                    "reason": reason,
                    "time": _now_iso(),
                    "sentinel_pid": os.getpid(),
                    "sentinel_starttime": sentinel_identity.starttime,
                    "main_pid": payload_pid,
                    "main_starttime": payload_starttime,
                    "signal_result": "pending",
                }
                _write_json(status_path, status, atomic=True)
                owned = OwnedProcess(payload_identity, "main", payload_pidfd)
                result = _signal_owned(owned, signal.SIGKILL, proc, known_owned={payload_identity.key()})
                status["signal_result"] = result
                _write_json(status_path, status, atomic=True)
                exit_code = 2
                break
        return
    except BaseException as error:
        detail = "%s: %s: %s" % (stage, type(error).__name__, str(error)[:500])
        status = {
            "state": "sentinel_error",
            "reason": detail,
            "time": _now_iso(),
            "sentinel_pid": os.getpid(),
        }
        if status_path is not None and ready_sent:
            try:
                _write_json(status_path, status, atomic=True)
            except OSError:
                pass
        raw_error = json.dumps({"sentinel_error": detail}, separators=(",", ":")).encode("ascii", "replace") + b"\n"
        if not ready_sent and ready_fd is not None:
            try:
                os.write(ready_fd, raw_error[:2048])
            except OSError:
                pass
        try:
            os.write(2, ("memory budget sentinel failure: " + detail + "\n").encode("utf-8", "replace")[:1024])
        except OSError:
            pass
        exit_code = 126
    finally:
        if status and status_path is not None:
            try:
                _write_json(status_path, status, atomic=True)
            except OSError:
                pass
        for fd in (ready_fd, control_fd, payload_pidfd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
    os._exit(exit_code)


def _read_sentinel_heartbeat(path: Path) -> Dict[str, Any]:
    try:
        with path.open("rb") as handle:
            raw = handle.read(4097)
    except OSError as error:
        raise MemoryBudgetError("cannot read watchdog heartbeat: %s" % error) from error
    if not raw or len(raw) > 4096:
        raise MemoryBudgetError("watchdog heartbeat is empty or oversized")
    try:
        heartbeat = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise MemoryBudgetError("watchdog heartbeat is malformed") from error
    expected_keys = {
        "time",
        "supervisor_pid",
        "supervisor_starttime",
        "main_pid",
        "main_starttime",
        "sample_sequence",
        "monotonic_ns",
        "token",
    }
    if not isinstance(heartbeat, dict) or set(heartbeat) != expected_keys:
        raise MemoryBudgetError("watchdog heartbeat fields do not match the protocol")
    return heartbeat


def _validate_sentinel_heartbeat(
    heartbeat: Mapping[str, Any],
    token: str,
    supervisor_pid: int,
    supervisor_starttime: int,
    payload_pid: int,
    payload_starttime: int,
    now_monotonic_ns: int,
) -> None:
    try:
        matches = (
            heartbeat["token"] == token
            and int(heartbeat["supervisor_pid"]) == supervisor_pid
            and int(heartbeat["supervisor_starttime"]) == supervisor_starttime
            and int(heartbeat["main_pid"]) == payload_pid
            and int(heartbeat["main_starttime"]) == payload_starttime
            and int(heartbeat["sample_sequence"]) >= 0
            and 0 < int(heartbeat["monotonic_ns"]) <= now_monotonic_ns + 1000000000
        )
    except (TypeError, ValueError, KeyError) as error:
        raise MemoryBudgetError("watchdog heartbeat values are invalid") from error
    if not matches:
        raise MemoryBudgetError("watchdog heartbeat identity/token does not match this task")


def _parse_positive_finite_limit(limit: int, name: str) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise MemoryBudgetError("%s must be a positive finite limit" % name)
    infinity = resource.RLIM_INFINITY
    if limit == infinity or (infinity >= 0 and limit >= infinity):
        raise MemoryBudgetError("%s must be finite" % name)
    rlim_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    max_finite_rlim = (1 << rlim_bits) - 2
    if limit > max_finite_rlim:
        raise MemoryBudgetError("%s is outside the finite rlim_t range" % name)


def _check_parent_can_lower_limits(main_as: int, main_data: int) -> None:
    for resource_id, requested, label in (
        (resource.RLIMIT_AS, main_as, "AS"),
        (resource.RLIMIT_DATA, main_data, "DATA"),
    ):
        _, hard = resource.getrlimit(resource_id)
        if hard != resource.RLIM_INFINITY and requested > hard:
            raise MemoryBudgetError(
                "requested main %s limit %d exceeds inherited hard limit %d" % (label, requested, hard)
            )


def _lower_supervisor_limits() -> Dict[str, List[Optional[int]]]:
    applied: Dict[str, List[Optional[int]]] = {}
    for resource_id, requested, label in (
        (resource.RLIMIT_AS, SUPERVISOR_AS_BYTES, "AS"),
        (resource.RLIMIT_DATA, SUPERVISOR_DATA_BYTES, "DATA"),
    ):
        _, hard = resource.getrlimit(resource_id)
        if hard != resource.RLIM_INFINITY and requested > hard:
            requested = hard
        current = LinuxProcReader().read_process(os.getpid())
        current_mapped = current.vmsize_bytes if label == "AS" else current.vmdata_bytes
        if current_mapped > requested:
            raise MemoryBudgetError(
                "supervisor current Vm%s %d bytes exceeds proposed hard limit %d bytes"
                % ("Size" if label == "AS" else "Data", current_mapped, requested)
            )
        resource.setrlimit(resource_id, (requested, requested))
        actual = resource.getrlimit(resource_id)
        if actual != (requested, requested):
            raise MemoryBudgetError("supervisor %s limit did not read back exactly" % label)
        applied[label] = [actual[0], actual[1]]
    return applied


def _identity_matches(actual: ProcessIdentity, expected: ProcessIdentity) -> bool:
    return actual.pid == expected.pid and actual.starttime == expected.starttime


def _pidfd_open_syscall_number() -> Optional[int]:
    if not sys.platform.startswith("linux") or not hasattr(os, "uname"):
        return None
    return _PIDFD_OPEN_SYSCALL_BY_ARCH.get(os.uname().machine.lower())


def _pidfd_send_signal_syscall_number() -> Optional[int]:
    if not sys.platform.startswith("linux") or not hasattr(os, "uname"):
        return None
    return _PIDFD_SEND_SIGNAL_SYSCALL_BY_ARCH.get(os.uname().machine.lower())


def _raw_syscall(number: int, *arguments: Any) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    syscall = libc.syscall
    syscall.restype = ctypes.c_long
    result = syscall(ctypes.c_long(number), *arguments)
    if result < 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    return int(result)


def _open_pidfd(pid: int) -> int:
    open_pidfd = getattr(os, "pidfd_open", None)
    if callable(open_pidfd):
        return open_pidfd(pid, 0)
    syscall_number = _pidfd_open_syscall_number()
    if syscall_number is None:
        raise OSError(errno.ENOSYS, "pidfd_open is unavailable on this runtime")
    return _raw_syscall(
        syscall_number,
        ctypes.c_int(pid),
        ctypes.c_uint(0),
    )


def _send_pidfd_signal(pidfd: int, sig: int) -> None:
    send_with_pidfd = getattr(signal, "pidfd_send_signal", None)
    if callable(send_with_pidfd):
        send_with_pidfd(pidfd, sig, None, 0)
        return
    syscall_number = _pidfd_send_signal_syscall_number()
    if syscall_number is None:
        raise OSError(errno.ENOSYS, "pidfd_send_signal is unavailable on this runtime")
    _raw_syscall(
        syscall_number,
        ctypes.c_int(pidfd),
        ctypes.c_int(sig),
        ctypes.c_void_p(),
        ctypes.c_uint(0),
    )


def _process_disappearance_error(error: OSError) -> bool:
    return isinstance(error, ProcessLookupError) or error.errno == errno.ESRCH


def _original_identity_is_gone(identity: ProcessIdentity, proc: LinuxProcReader) -> bool:
    """Confirm that an ESRCH race ended or replaced the originally observed process."""

    try:
        current = proc.read_identity(identity.pid)
    except ProcessGone:
        return True
    return not _identity_matches(current, identity) or current.state == "Z"


def _pidfd_open(identity: ProcessIdentity, proc: LinuxProcReader) -> Optional[int]:
    if not callable(getattr(os, "pidfd_open", None)) and _pidfd_open_syscall_number() is None:
        return None
    before = proc.read_identity(identity.pid)
    if not _identity_matches(before, identity) or before.state == "Z":
        raise ProcessGone("PID %d no longer has the observed identity" % identity.pid)
    try:
        fd = _open_pidfd(identity.pid)
    except OSError as error:
        if _process_disappearance_error(error):
            try:
                gone = _original_identity_is_gone(identity, proc)
            except MemoryBudgetError as verification_error:
                raise MemoryBudgetError(
                    "cannot reverify PID %d after pidfd_open ESRCH: %s"
                    % (identity.pid, verification_error)
                ) from error
            if gone:
                raise ProcessGone("PID %d exited or was reused during pidfd_open" % identity.pid) from error
            raise MemoryBudgetError(
                "pidfd_open returned ESRCH for still-live PID %d" % identity.pid
            ) from error
        raise MemoryBudgetError(
            "cannot open pidfd for PID %d: %s" % (identity.pid, error)
        ) from error

    try:
        after = proc.read_identity(identity.pid)
        if not _identity_matches(after, identity) or after.state == "Z":
            raise ProcessGone("PID %d changed identity during pidfd_open" % identity.pid)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return fd


def _pidfd_atomic_support() -> bool:
    """Return whether atomic PIDFD signaling is available, rejecting half support."""

    native_open = callable(getattr(os, "pidfd_open", None))
    native_send = callable(getattr(signal, "pidfd_send_signal", None))
    open_syscall = _pidfd_open_syscall_number()
    send_syscall = _pidfd_send_signal_syscall_number()
    can_open = native_open or open_syscall is not None
    can_signal = (
        native_send or send_syscall is not None
    )
    if can_open != can_signal:
        raise MemoryBudgetError("runtime has incomplete pidfd support; refusing racy PID signaling")
    if sys.platform.startswith("linux") and not can_open and not (native_open and native_send):
        raise MemoryBudgetError(
            "cannot verify atomic PIDFD support on this Linux architecture; "
            "refusing racy PID signaling"
        )
    return can_open and can_signal


def _require_pidfd_for_atomic_signal(
    owned: OwnedProcess, role: str, proc: Optional[LinuxProcReader] = None
) -> None:
    if not _pidfd_atomic_support():
        return
    if owned.pidfd is None:
        raise MemoryBudgetError(
            "could not open a pidfd for owned %s PID %d" % (role, owned.identity.pid)
        )
    try:
        _send_pidfd_signal(owned.pidfd, 0)
    except (OSError, ValueError) as error:
        if (
            isinstance(error, OSError)
            and _process_disappearance_error(error)
            and proc is not None
        ):
            try:
                gone = _original_identity_is_gone(owned.identity, proc)
            except MemoryBudgetError as verification_error:
                raise MemoryBudgetError(
                    "cannot reverify owned %s PID %d after pidfd signal-0 ESRCH: %s"
                    % (role, owned.identity.pid, verification_error)
                ) from error
            if gone:
                raise ProcessGone(
                    "owned %s PID %d exited or was reused during pidfd signal-0"
                    % (role, owned.identity.pid)
                ) from error
        raise MemoryBudgetError(
            "pidfd signal-0 probe failed for owned %s PID %d: %s"
            % (role, owned.identity.pid, error)
        ) from error


def _signal_owned(
    owned: OwnedProcess,
    sig: int,
    proc: LinuxProcReader,
    *,
    known_owned: Set[Tuple[int, int]],
) -> str:
    """Signal only a freshly revalidated identity that was previously owned."""

    if owned.identity.key() not in known_owned:
        return "refused-unowned"
    try:
        current = proc.read_identity(owned.identity.pid)
    except ProcessGone:
        return "already-gone"
    except MemoryBudgetError:
        return "identity-unreadable"
    if not _identity_matches(current, owned.identity):
        return "pid-reused-or-identity-changed"
    if current.state == "Z":
        return "already-gone"
    try:
        use_pidfd = _pidfd_atomic_support()
    except MemoryBudgetError:
        return "refused-incomplete-pidfd-support"
    try:
        if use_pidfd:
            if owned.pidfd is None:
                owned.pidfd = _pidfd_open(owned.identity, proc)
            if owned.pidfd is None:
                return "refused-pidfd-unavailable"
            _send_pidfd_signal(owned.pidfd, sig)
        else:
            # On interpreters without pidfd support, the immediate identity
            # read is the strongest available unprivileged guard.
            os.kill(owned.identity.pid, sig)
        return "signalled"
    except ProcessGone:
        return "already-gone"
    except ProcessLookupError as error:
        try:
            if _original_identity_is_gone(owned.identity, proc):
                return "already-gone"
        except MemoryBudgetError as verification_error:
            return "signal-error:cannot reverify identity after ESRCH: %s" % verification_error
        return "signal-error:%s" % error
    except MemoryBudgetError as error:
        return "signal-error:%s" % error
    except OSError as error:
        if _process_disappearance_error(error):
            try:
                if _original_identity_is_gone(owned.identity, proc):
                    return "already-gone"
            except MemoryBudgetError as verification_error:
                return "signal-error:cannot reverify identity after ESRCH: %s" % verification_error
        return "signal-error:%s" % error


def _write_json(path: Path, value: Mapping[str, Any], *, atomic: bool = False) -> None:
    target = path.with_suffix(path.suffix + ".tmp") if atomic else path
    with target.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        if atomic:
            os.fsync(handle.fileno())
    if atomic:
        os.replace(str(target), str(path))


def _append_json_line(path: Path, value: Mapping[str, Any], *, durable: bool = False) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, separators=(",", ":")))
        handle.write("\n")
        handle.flush()
        if durable:
            os.fsync(handle.fileno())


def _read_registration_messages(fd: int, buffer: bytearray) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    while True:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            break
        except OSError as error:
            if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                break
            raise MemoryBudgetError("cannot read worker registration pipe: %s" % error) from error
        if not chunk:
            break
        buffer.extend(chunk)
        while b"\n" in buffer:
            line, _, remainder = buffer.partition(b"\n")
            buffer[:] = remainder
            if not line or len(line) > MAX_REGISTRATION_LINE_BYTES:
                raise MemoryBudgetError("empty or oversized worker registration line")
            try:
                item = json.loads(line.decode("ascii"))
            except (UnicodeDecodeError, ValueError) as error:
                raise MemoryBudgetError("invalid worker registration JSON") from error
            if not isinstance(item, dict):
                raise MemoryBudgetError("worker registration must be a JSON object")
            messages.append(item)
        if len(buffer) > MAX_REGISTRATION_LINE_BYTES:
            raise MemoryBudgetError("worker registration line exceeded its bound")
    return messages


def _build_tree(
    identities: Mapping[int, ProcessIdentity],
    root: ProcessIdentity,
    registered: Mapping[Tuple[int, int], OwnedProcess],
) -> Tuple[Dict[Tuple[int, int], ProcessIdentity], List[ProcessIdentity]]:
    tree: Dict[Tuple[int, int], ProcessIdentity] = {}
    current_root = identities.get(root.pid)
    if current_root is not None and _identity_matches(current_root, root):
        tree[root.key()] = current_root
    # Previously registered workers remain owned if they were reparented after
    # the main process exited; their stable PID/starttime identity still applies.
    for key, owned in registered.items():
        current = identities.get(owned.identity.pid)
        if current is not None and _identity_matches(current, owned.identity):
            tree[key] = current
    changed = True
    while changed:
        changed = False
        parent_pids = {identity.pid for identity in tree.values()}
        for identity in identities.values():
            if identity.key() in tree or identity.state == "Z":
                continue
            if identity.ppid in parent_pids:
                tree[identity.key()] = identity
                changed = True
    unexpected_session = [
        identity
        for identity in tree.values()
        if identity.key() != root.key() and identity.sid != root.sid
    ]
    return tree, unexpected_session


def _parent_chain_reaches_root(
    identity: ProcessIdentity,
    identities: Mapping[int, ProcessIdentity],
    root: ProcessIdentity,
    registered: Mapping[Tuple[int, int], OwnedProcess],
) -> bool:
    if identity.key() == root.key():
        return True
    if identity.key() in registered:
        return True
    current = identity
    seen: Set[int] = set()
    while current.ppid not in seen and current.ppid in identities:
        seen.add(current.ppid)
        parent = identities[current.ppid]
        if parent.key() == root.key() or parent.key() in registered:
            return True
        current = parent
    return False


class _Supervisor:
    def __init__(
        self,
        command: Sequence[str],
        budget: MemoryBudget,
        output_dir: Path,
        *,
        proc: LinuxProcReader,
        host_memavailable: Optional[Callable[[], int]],
        startup_timeout_seconds: float = STARTUP_TIMEOUT_SECONDS,
    ) -> None:
        self.command = list(command)
        self.budget = budget
        self.output_dir = output_dir
        self.proc = proc
        self.host_memavailable = host_memavailable or proc.memory_available_bytes
        self.startup_timeout_seconds = startup_timeout_seconds
        self.proc_handle: Optional[subprocess.Popen] = None
        self.root_owned: Optional[OwnedProcess] = None
        self.registered: Dict[Tuple[int, int], OwnedProcess] = {}
        self.observed_owned: Dict[Tuple[int, int], OwnedProcess] = {}
        self.cleanup_discovered: Dict[Tuple[int, int], OwnedProcess] = {}
        self.pending_since: Dict[Tuple[int, int], float] = {}
        self.registration_buffer = bytearray()
        self.registration_read_fd: Optional[int] = None
        self.registration_write_fd: Optional[int] = None
        self.bootstrap_handshake_fd: Optional[int] = None
        self.supervisor_permit_fd: Optional[int] = None
        self.bootstrap_permit_fd: Optional[int] = None
        self.supervisor_handshake_fd: Optional[int] = None
        self.stdout_handle = None
        self.stderr_handle = None
        self.sentinel_handle: Optional[subprocess.Popen] = None
        self.sentinel_owned: Optional[OwnedProcess] = None
        self.sentinel_control_fd: Optional[int] = None
        self.sentinel_status: Optional[Dict[str, Any]] = None
        self.sentinel_exit_code: Optional[int] = None
        self.sentinel_cleanup_verified = False
        self.sentinel_status_path = output_dir / "sentinel.status.json"
        self.heartbeat_token = secrets.token_hex(24)
        self.stop_signal: Optional[int] = None
        self.signal_handlers: Dict[int, Any] = {}
        self.guard_errors: List[str] = []
        self.events_path = output_dir / "events.jsonl"
        self.snapshots_path = output_dir / "snapshots.jsonl"
        self.receipt_path = output_dir / "receipt.json"
        self.started_at = _now_iso()
        self.started_monotonic = time.monotonic()
        self.supervisor_limits: Dict[str, List[Optional[int]]] = {}
        self.payload_exit_code: Optional[int] = None
        self.last_pss_at = 0.0
        self.last_snapshot: Optional[Dict[str, Any]] = None
        self._known_owned: Set[Tuple[int, int]] = set()
        self._worker_registration_count = 0
        self._main_starttime: Optional[int] = None
        self._supervisor_identity: Optional[ProcessIdentity] = None
        self._exec_permitted = False

    def _event(self, name: str, *, durable: bool = False, **details: Any) -> None:
        _append_json_line(
            self.events_path,
            {"time": _now_iso(), "event": name, **details},
            durable=durable or bool(self.guard_errors or self.stop_signal is not None),
        )

    def _install_signal_handlers(self) -> None:
        def request_stop(signum: int, _frame: Any) -> None:
            self.stop_signal = signum

        for signum in (signal.SIGINT, signal.SIGTERM):
            self.signal_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)

    def _restore_signal_handlers(self) -> None:
        for signum, previous in self.signal_handlers.items():
            signal.signal(signum, previous)
        self.signal_handlers.clear()

    def _check_host_headroom(self) -> int:
        try:
            available = int(self.host_memavailable())
        except Exception as error:
            raise MemoryBudgetError("cannot read MemAvailable: %s" % error) from error
        if available < self.budget.min_host_available_bytes:
            raise MemoryBudgetError(
                "MemAvailable %d bytes is below required %d bytes"
                % (available, self.budget.min_host_available_bytes)
            )
        return available

    def _bootstrap_diagnostic(self) -> Optional[str]:
        path = self.output_dir / "stderr.log"
        try:
            if self.stderr_handle is not None:
                self.stderr_handle.flush()
            with path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 4096), os.SEEK_SET)
                tail = handle.read(4096).decode("utf-8", "replace")
        except OSError:
            return None
        prefix = "memory budget bootstrap failure:"
        for line in reversed(tail.splitlines()):
            if line.startswith(prefix):
                return line[:1024]
        return None

    def _validate_handshake(self, raw: bytes, expected_parent: ProcessIdentity) -> ProcessIdentity:
        try:
            message = json.loads(raw.decode("ascii"))
        except (UnicodeDecodeError, ValueError) as error:
            raise MemoryBudgetError("bootstrap returned malformed handshake JSON") from error
        required = {
            "pid",
            "starttime",
            "ppid",
            "sid",
            "pdeathsig",
            "rlimit_as",
            "rlimit_data",
            "vmrss_bytes",
            "vmdata_bytes",
            "vmsize_bytes",
        }
        if isinstance(message, dict) and "bootstrap_error" in message:
            raise MemoryBudgetError("bootstrap failed before exec: %s" % message["bootstrap_error"])
        if not isinstance(message, dict) or set(message) != required:
            raise MemoryBudgetError("bootstrap handshake fields do not match the protocol")
        pid = int(message["pid"])
        starttime = int(message["starttime"])
        identity = self.proc.read_identity(pid)
        if pid != self.proc_handle.pid or identity.starttime != starttime:
            raise MemoryBudgetError("bootstrap PID/starttime does not match its launched child")
        if int(message["ppid"]) != expected_parent.pid or identity.ppid != expected_parent.pid:
            raise MemoryBudgetError("bootstrap parent PID does not match the supervisor")
        if int(message["sid"]) != pid or identity.sid != pid:
            raise MemoryBudgetError("bootstrap did not start in its own session")
        if int(message["pdeathsig"]) != signal.SIGKILL:
            raise MemoryBudgetError("bootstrap PDEATHSIG did not read back as SIGKILL")
        if message["rlimit_as"] != [self.budget.main_as_bytes, self.budget.main_as_bytes]:
            raise MemoryBudgetError("bootstrap AS limits did not read back exactly")
        if message["rlimit_data"] != [self.budget.main_data_bytes, self.budget.main_data_bytes]:
            raise MemoryBudgetError("bootstrap DATA limits did not read back exactly")
        process = self.proc.read_process(pid)
        if process.rlimit_as_soft != self.budget.main_as_bytes or process.rlimit_as_hard != self.budget.main_as_bytes:
            raise MemoryBudgetError("/proc did not confirm bootstrap AS limits")
        if process.rlimit_data_soft != self.budget.main_data_bytes or process.rlimit_data_hard != self.budget.main_data_bytes:
            raise MemoryBudgetError("/proc did not confirm bootstrap DATA limits")
        if int(message["vmdata_bytes"]) > self.budget.main_data_bytes or process.vmdata_bytes > self.budget.main_data_bytes:
            raise MemoryBudgetError("bootstrap VmData already exceeds the DATA limit")
        if int(message["vmsize_bytes"]) > self.budget.main_as_bytes or process.vmsize_bytes > self.budget.main_as_bytes:
            raise MemoryBudgetError("bootstrap VmSize already exceeds the AS limit")
        if int(message["vmrss_bytes"]) > self.budget.task_rss_stop_bytes or process.vmrss_bytes > self.budget.task_rss_stop_bytes:
            raise MemoryBudgetError("bootstrap RSS already exceeds the task stop threshold")
        return identity

    def _launch(self) -> None:
        if self.stop_signal is not None:
            raise MemoryBudgetError("supervisor received a stop signal before launch")
        self._check_host_headroom()
        _check_parent_can_lower_limits(self.budget.main_as_bytes, self.budget.main_data_bytes)
        parent_identity = self.proc.read_identity(os.getpid())
        self._main_starttime = parent_identity.starttime
        self._supervisor_identity = parent_identity
        permit_read, permit_write = os.pipe()
        handshake_read, handshake_write = os.pipe()
        register_read, register_write = os.pipe()
        self.supervisor_permit_fd = permit_write
        self.bootstrap_permit_fd = permit_read
        self.supervisor_handshake_fd = handshake_read
        self.bootstrap_handshake_fd = handshake_write
        self.registration_read_fd = register_read
        self.registration_write_fd = register_write
        os.set_blocking(register_read, False)
        for fd in (permit_read, handshake_write, register_write):
            os.set_inheritable(fd, True)
        bootstrap_environment = os.environ.copy()
        bootstrap_environment.pop(_BOOTSTRAP_WORKER_DATA_ENV, None)
        if self.budget.worker_data_bytes is not None:
            bootstrap_environment[_BOOTSTRAP_WORKER_DATA_ENV] = str(self.budget.worker_data_bytes)
        command_hash_input = json.dumps(self.command, separators=(",", ":")).encode("utf-8")
        self._command_sha256 = __import__("hashlib").sha256(command_hash_input).hexdigest()
        self.stdout_handle = (self.output_dir / "stdout.log").open("wb")
        self.stderr_handle = (self.output_dir / "stderr.log").open("wb")
        argv = [
            sys.executable,
            "-I",
            "-c",
            _bootstrap_code(),
            str(handshake_write),
            str(permit_read),
            str(register_write),
            str(self.budget.main_as_bytes),
            str(self.budget.main_data_bytes),
            str(parent_identity.pid),
            str(parent_identity.starttime),
            "--",
        ] + self.command
        self.proc_handle = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=self.stdout_handle,
            stderr=self.stderr_handle,
            env=bootstrap_environment,
            shell=False,
            close_fds=True,
            pass_fds=(permit_read, handshake_write, register_write),
            start_new_session=True,
        )
        parent_identity_after = self.proc.read_identity(os.getpid())
        if parent_identity_after.key() != parent_identity.key():
            raise MemoryBudgetError("supervisor identity changed during bootstrap launch")
        deadline = time.monotonic() + self.startup_timeout_seconds
        bootstrap_identity: Optional[ProcessIdentity] = None
        while time.monotonic() < deadline:
            try:
                candidate = self.proc.read_identity(self.proc_handle.pid)
            except ProcessGone:
                if self.proc_handle.poll() is not None:
                    break
                time.sleep(0.02)
                continue
            if candidate.ppid != parent_identity.pid or candidate.sid != candidate.pid:
                raise MemoryBudgetError("bootstrap did not appear as a direct child in its own session")
            bootstrap_identity = candidate
            break
        if bootstrap_identity is None:
            raise MemoryBudgetError("could not verify bootstrap PID/starttime/session before handshake")
        self.root_owned = OwnedProcess(bootstrap_identity, "main")
        self._known_owned.add(bootstrap_identity.key())
        self.root_owned.pidfd = _pidfd_open(bootstrap_identity, self.proc)
        _require_pidfd_for_atomic_signal(self.root_owned, "main payload", self.proc)
        for fd_name in ("bootstrap_permit_fd", "bootstrap_handshake_fd", "registration_write_fd"):
            fd = getattr(self, fd_name)
            if fd is not None:
                os.close(fd)
                setattr(self, fd_name, None)
        readable, _, _ = select.select([handshake_read], [], [], self.startup_timeout_seconds)
        if not readable:
            raise MemoryBudgetError("bootstrap handshake timed out")
        try:
            raw = os.read(handshake_read, 8192)
        except OSError as error:
            raise MemoryBudgetError("bootstrap handshake read failed: %s" % error) from error
        if not raw.endswith(b"\n") or len(raw) > 8192:
            diagnostic = self._bootstrap_diagnostic()
            suffix = "; %s" % diagnostic if diagnostic else ""
            raise MemoryBudgetError("bootstrap handshake was incomplete or oversized%s" % suffix)
        self._check_host_headroom()
        root_identity = self._validate_handshake(raw[:-1], parent_identity)
        if not _identity_matches(root_identity, bootstrap_identity):
            raise MemoryBudgetError("bootstrap handshake identity changed after initial verification")
        if self.root_owned is None:
            raise MemoryBudgetError("bootstrap identity ownership was lost before handshake")
        # exec preserves PID/starttime; update the verified identity in place
        # so the already-open pidfd is not leaked or replaced unnecessarily.
        self.root_owned.identity = root_identity
        self._known_owned.add(root_identity.key())
        self.supervisor_limits = _lower_supervisor_limits()
        self._event("supervisor_limits_read_back", limits=self.supervisor_limits)
        initial_heartbeat = {
            "time": _now_iso(),
            "root_alive": True,
            "processes": [],
        }
        self._write_heartbeat(initial_heartbeat)
        self._launch_sentinel(root_identity, parent_identity)
        startup_snapshot = self._current_snapshot()
        self._event(
            "startup_task_rss_verified",
            task_rss_bytes=startup_snapshot["task_rss_bytes"],
            task_rss_stop_bytes=self.budget.task_rss_stop_bytes,
        )
        if self.stop_signal is not None:
            raise MemoryBudgetError("supervisor received a stop signal before payload exec")
        if permit_write != self.supervisor_permit_fd:
            raise MemoryBudgetError("supervisor permit descriptor identity changed")
        if os.write(permit_write, b"EXEC\n") != len(b"EXEC\n"):
            raise MemoryBudgetError("supervisor could not write the payload exec permit")
        os.close(permit_write)
        self.supervisor_permit_fd = None
        os.close(handshake_read)
        self.supervisor_handshake_fd = None
        self._exec_permitted = True
        self._event(
            "payload_exec_permitted",
            pid=root_identity.pid,
            starttime=root_identity.starttime,
            sid=root_identity.sid,
            main_as_bytes=self.budget.main_as_bytes,
            main_data_bytes=self.budget.main_data_bytes,
            worker_data_bytes=self.budget.worker_data_bytes,
            command_sha256=self._command_sha256,
        )

    def _launch_sentinel(
        self,
        payload_identity: ProcessIdentity,
        supervisor_identity: ProcessIdentity,
    ) -> None:
        ready_read, ready_write = os.pipe()
        control_read, control_write = os.pipe()
        os.set_inheritable(ready_write, True)
        os.set_inheritable(control_read, True)
        argv = [
            sys.executable,
            "-I",
            "-c",
            _sentinel_code(),
            str(ready_write),
            str(control_read),
            str(self.output_dir / "watchdog.heartbeat.json"),
            str(self.sentinel_status_path),
            self.heartbeat_token,
            str(supervisor_identity.pid),
            str(supervisor_identity.starttime),
            str(payload_identity.pid),
            str(payload_identity.starttime),
            str(int(SENTINEL_STALE_SECONDS * 1000000000)),
        ]
        try:
            self.sentinel_handle = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self.stderr_handle,
                shell=False,
                close_fds=True,
                pass_fds=(ready_write, control_read),
                start_new_session=False,
            )
            os.close(ready_write)
            ready_write = -1
            os.close(control_read)
            control_read = -1
            self.sentinel_control_fd = control_write
            control_write = -1
            deadline = time.monotonic() + self.startup_timeout_seconds
            sentinel_identity: Optional[ProcessIdentity] = None
            while time.monotonic() < deadline:
                try:
                    candidate = self.proc.read_identity(self.sentinel_handle.pid)
                except ProcessGone:
                    if self.sentinel_handle.poll() is not None:
                        break
                    time.sleep(0.02)
                    continue
                if candidate.ppid != supervisor_identity.pid or candidate.sid != supervisor_identity.sid:
                    raise MemoryBudgetError("sentinel is not a direct child in the supervisor session")
                sentinel_identity = candidate
                break
            if sentinel_identity is None:
                raise MemoryBudgetError("could not verify sentinel PID/starttime before readiness")
            self.sentinel_owned = OwnedProcess(sentinel_identity, "heartbeat_sentinel")
            self.sentinel_owned.pidfd = _pidfd_open(sentinel_identity, self.proc)
            _require_pidfd_for_atomic_signal(self.sentinel_owned, "heartbeat sentinel", self.proc)
            readable, _, _ = select.select([ready_read], [], [], self.startup_timeout_seconds)
            if not readable:
                raise MemoryBudgetError("heartbeat sentinel readiness timed out")
            raw = os.read(ready_read, 4096)
            if not raw.endswith(b"\n") or len(raw) > 4096:
                raise MemoryBudgetError("heartbeat sentinel readiness was incomplete or oversized")
            try:
                message = json.loads(raw.decode("ascii"))
            except (UnicodeDecodeError, ValueError) as error:
                raise MemoryBudgetError("heartbeat sentinel returned malformed readiness JSON") from error
            if isinstance(message, dict) and "sentinel_error" in message:
                raise MemoryBudgetError("heartbeat sentinel setup failed: %s" % message["sentinel_error"])
            expected_fields = {
                "pid",
                "starttime",
                "ppid",
                "sid",
                "rlimit_as",
                "rlimit_data",
                "vmdata_bytes",
                "vmsize_bytes",
                "pdeathsig",
            }
            if not isinstance(message, dict) or set(message) != expected_fields:
                raise MemoryBudgetError("heartbeat sentinel readiness fields do not match the protocol")
            actual_identity = self.proc.read_identity(sentinel_identity.pid)
            actual = self.proc.read_process(sentinel_identity.pid)
            if (
                int(message["pid"]) != sentinel_identity.pid
                or int(message["starttime"]) != sentinel_identity.starttime
                or actual_identity.starttime != sentinel_identity.starttime
                or int(message["ppid"]) != supervisor_identity.pid
                or actual_identity.ppid != supervisor_identity.pid
                or int(message["sid"]) != supervisor_identity.sid
                or actual_identity.sid != supervisor_identity.sid
            ):
                raise MemoryBudgetError("heartbeat sentinel PID/starttime/parent/session failed verification")
            if message["rlimit_as"] != [SENTINEL_AS_BYTES, SENTINEL_AS_BYTES]:
                raise MemoryBudgetError("heartbeat sentinel AS cap failed readiness verification")
            if message["rlimit_data"] != [SENTINEL_DATA_BYTES, SENTINEL_DATA_BYTES]:
                raise MemoryBudgetError("heartbeat sentinel DATA cap failed readiness verification")
            if (
                actual.rlimit_as_soft != SENTINEL_AS_BYTES
                or actual.rlimit_as_hard != SENTINEL_AS_BYTES
                or actual.rlimit_data_soft != SENTINEL_DATA_BYTES
                or actual.rlimit_data_hard != SENTINEL_DATA_BYTES
                or int(message["pdeathsig"]) != signal.SIGKILL
            ):
                raise MemoryBudgetError("heartbeat sentinel limits or PDEATHSIG did not read back")
            if (
                int(message["vmdata_bytes"]) > SENTINEL_DATA_BYTES
                or int(message["vmsize_bytes"]) > SENTINEL_AS_BYTES
                or actual.vmdata_bytes > SENTINEL_DATA_BYTES
                or actual.vmsize_bytes > SENTINEL_AS_BYTES
            ):
                raise MemoryBudgetError("heartbeat sentinel mappings exceed the verified caps")
            self._event(
                "heartbeat_sentinel_ready",
                pid=sentinel_identity.pid,
                starttime=sentinel_identity.starttime,
                sid=sentinel_identity.sid,
                as_limit_bytes=SENTINEL_AS_BYTES,
                data_limit_bytes=SENTINEL_DATA_BYTES,
                stale_after_seconds=SENTINEL_STALE_SECONDS,
            )
        finally:
            for fd in (ready_read, ready_write, control_read, control_write):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def _check_sentinel(self) -> None:
        if self.sentinel_handle is None or self.sentinel_owned is None:
            raise MemoryBudgetError("heartbeat sentinel was not verified before payload exec")
        code = self.sentinel_handle.poll()
        if code is not None:
            raise MemoryBudgetError("heartbeat sentinel exited unexpectedly with status %s" % code)
        current = self.proc.read_identity(self.sentinel_owned.identity.pid)
        if not _identity_matches(current, self.sentinel_owned.identity) or current.state == "Z":
            raise MemoryBudgetError("heartbeat sentinel identity disappeared or changed")

    def _stop_sentinel(self) -> bool:
        if self.sentinel_handle is None:
            self.sentinel_cleanup_verified = self.sentinel_owned is None
            return self.sentinel_cleanup_verified
        owned = self.sentinel_owned
        if self.sentinel_handle.poll() is None and self.sentinel_control_fd is not None:
            try:
                os.write(self.sentinel_control_fd, b"STOP\n")
            except OSError:
                pass
        if self.sentinel_control_fd is not None:
            try:
                os.close(self.sentinel_control_fd)
            except OSError:
                pass
            self.sentinel_control_fd = None
        try:
            self.sentinel_exit_code = self.sentinel_handle.wait(timeout=SENTINEL_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            if owned is not None:
                outcome = _signal_owned(
                    owned,
                    signal.SIGTERM,
                    self.proc,
                    known_owned={owned.identity.key()},
                )
                self._event("sentinel_stop_timeout", signal_result=outcome)
                try:
                    self.sentinel_exit_code = self.sentinel_handle.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    _signal_owned(
                        owned,
                        signal.SIGKILL,
                        self.proc,
                        known_owned={owned.identity.key()},
                    )
                    try:
                        self.sentinel_exit_code = self.sentinel_handle.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self.sentinel_exit_code = None
        try:
            raw = self.sentinel_status_path.read_bytes()
            if len(raw) <= 4096:
                item = json.loads(raw.decode("utf-8"))
                if isinstance(item, dict):
                    self.sentinel_status = item
        except (OSError, UnicodeDecodeError, ValueError):
            self.sentinel_status = None
        if owned is None:
            terminal = False
        else:
            terminal = self._terminal_or_gone(owned) is True
        self.sentinel_cleanup_verified = self.sentinel_exit_code is not None and terminal
        healthy_stop = (
            self.sentinel_exit_code == 0
            and self.sentinel_status is not None
            and self.sentinel_status.get("state") == "stopped"
        )
        self._event(
            "heartbeat_sentinel_stopped",
            exit_code=self.sentinel_exit_code,
            cleanup_verified=self.sentinel_cleanup_verified,
            status=self.sentinel_status,
            healthy_stop=healthy_stop,
            durable=True,
        )
        return self.sentinel_cleanup_verified and healthy_stop

    def _read_worker_registrations(self) -> None:
        if self.registration_read_fd is None:
            return
        for item in _read_registration_messages(self.registration_read_fd, self.registration_buffer):
            if item.get("event") == "registration_failed":
                raise MemoryBudgetError(
                    "worker %r reported protection failure: %s"
                    % (item.get("pid"), item.get("reason", "unspecified"))
                )
            expected_fields = {
                "pid",
                "starttime",
                "ppid",
                "sid",
                "role",
                "rlimit_as",
                "rlimit_data",
                "vmdata_bytes",
                "vmsize_bytes",
            }
            if set(item) != expected_fields:
                raise MemoryBudgetError("worker registration fields do not match the protocol")
            if item.get("role") != "dataloader_worker":
                raise MemoryBudgetError("worker used an unexpected role")
            pid = int(item["pid"])
            starttime = int(item["starttime"])
            sid = int(item["sid"])
            root = self.root_owned.identity if self.root_owned else None
            if root is None:
                raise MemoryBudgetError("worker registered before the main payload identity")
            if int(item["ppid"]) != root.pid or sid != root.sid:
                raise MemoryBudgetError("worker registered with an unexpected parent or session")
            if item["rlimit_as"] != [self.budget.main_as_bytes, self.budget.main_as_bytes]:
                raise MemoryBudgetError("worker AS limits did not match the main finite limit")
            expected_worker_data = self.budget.worker_data_bytes
            if expected_worker_data is None or item["rlimit_data"] != [expected_worker_data, expected_worker_data]:
                raise MemoryBudgetError("worker DATA limits did not match the configured limit")
            if int(item["vmdata_bytes"]) > expected_worker_data or int(item["vmsize_bytes"]) > self.budget.main_as_bytes:
                raise MemoryBudgetError("worker mapping exceeded its registered limits")
            identity = ProcessIdentity(pid, int(item["ppid"]), sid, starttime, "R")
            try:
                actual = self.proc.read_process(pid)
            except ProcessGone:
                # The worker may exit immediately after successfully registering.
                # Its bounded message still preserves its identity and limits.
                self._event("worker_registered_then_exited", registration=item)
                self._worker_registration_count += 1
                continue
            if not _identity_matches(actual.identity, identity):
                raise MemoryBudgetError("worker registration PID/starttime no longer matches /proc")
            if actual.identity.state == "Z":
                self._event("worker_registered_then_exited", registration=item)
                self._worker_registration_count += 1
                continue
            if actual.identity.ppid != root.pid or actual.identity.sid != root.sid:
                raise MemoryBudgetError("worker registration parent/session failed /proc verification")
            if actual.rlimit_as_soft != self.budget.main_as_bytes or actual.rlimit_as_hard != self.budget.main_as_bytes:
                raise MemoryBudgetError("worker AS limit failed /proc verification")
            if actual.rlimit_data_soft != expected_worker_data or actual.rlimit_data_hard != expected_worker_data:
                raise MemoryBudgetError("worker DATA limit failed /proc verification")
            key = identity.key()
            if key in self.registered:
                raise MemoryBudgetError("duplicate worker registration")
            worker_owned = OwnedProcess(identity, "dataloader_worker")
            try:
                worker_owned.pidfd = _pidfd_open(identity, self.proc)
                _require_pidfd_for_atomic_signal(worker_owned, "registered worker", self.proc)
            except ProcessGone:
                if worker_owned.pidfd is not None:
                    try:
                        os.close(worker_owned.pidfd)
                    except OSError:
                        pass
                self._event("worker_registered_then_exited", registration=item)
                self._worker_registration_count += 1
                continue
            self.registered[key] = worker_owned
            self._known_owned.add(key)
            self.pending_since.pop(key, None)
            self._worker_registration_count += 1
            self._event("worker_registered", registration=item)

    def _current_snapshot(self) -> Dict[str, Any]:
        if self.root_owned is None:
            raise MemoryBudgetError("no verified main process identity")
        self._check_sentinel()
        self._read_worker_registrations()
        identities = self.proc.scan_identities()
        for key, owned in list(self.registered.items()):
            current = identities.get(owned.identity.pid)
            if current is None or not _identity_matches(current, owned.identity) or current.state == "Z":
                if owned.pidfd is not None:
                    try:
                        os.close(owned.pidfd)
                    except OSError:
                        pass
                self.registered.pop(key, None)
                self._known_owned.discard(key)
        for key, owned in list(self.observed_owned.items()):
            current = identities.get(owned.identity.pid)
            if current is None or not _identity_matches(current, owned.identity) or current.state == "Z":
                if owned.pidfd is not None:
                    try:
                        os.close(owned.pidfd)
                    except OSError:
                        pass
                self.observed_owned.pop(key, None)
        current_root = identities.get(self.root_owned.identity.pid)
        if current_root is None:
            root_alive = False
        elif not _identity_matches(current_root, self.root_owned.identity):
            raise MemoryBudgetError("main PID was reused or its starttime changed")
        else:
            root_alive = current_root.state != "Z"
            if current_root.sid != self.root_owned.identity.sid:
                raise MemoryBudgetError("main process changed its session")
        tree, wrong_session = _build_tree(identities, self.root_owned.identity, self.registered)
        tree_keys = set(tree)
        for key, owned in self.observed_owned.items():
            current = identities.get(owned.identity.pid)
            if (
                current is not None
                and _identity_matches(current, owned.identity)
                and current.state != "Z"
                and key not in tree_keys
            ):
                raise MemoryBudgetError(
                    "previously observed task descendant detached from the payload tree"
                )
        live_descendant_count = sum(
            1
            for key, identity in tree.items()
            if key != self.root_owned.identity.key() and identity.state != "Z"
        )
        if live_descendant_count > self.budget.max_owned_children:
            raise MemoryBudgetError(
                "owned child count %d exceeds configured maximum %d"
                % (live_descendant_count, self.budget.max_owned_children)
            )
        # Retain every live unregistered descendant observed in /proc before
        # applying topology checks. If it reparents before cleanup, this exact
        # PID/starttime identity remains available for safe termination.
        for key, identity in list(tree.items()):
            if (
                key != self.root_owned.identity.key()
                and key not in self.registered
                and identity.state != "Z"
                and key not in self.observed_owned
            ):
                owned = OwnedProcess(identity, "observed_task_descendant")
                try:
                    owned.pidfd = _pidfd_open(identity, self.proc)
                    _require_pidfd_for_atomic_signal(owned, "observed descendant", self.proc)
                except ProcessGone:
                    if owned.pidfd is not None:
                        try:
                            os.close(owned.pidfd)
                        except OSError:
                            pass
                    tree.pop(key, None)
                    wrong_session = [item for item in wrong_session if item.key() != key]
                    self._event(
                        "observed_descendant_exited_during_pidfd_registration",
                        pid=identity.pid,
                        starttime=identity.starttime,
                    )
                    continue
                self.observed_owned[key] = owned
        if wrong_session:
            raise MemoryBudgetError("owned descendant changed session")
        descendants: Dict[Tuple[int, int], ProcessIdentity] = {
            key: identity for key, identity in tree.items() if key != self.root_owned.identity.key()
        }
        active_descendants: Dict[Tuple[int, int], ProcessIdentity] = {}
        pending_now: Set[Tuple[int, int]] = set()
        now = time.monotonic()
        for key, identity in descendants.items():
            if identity.state == "Z":
                continue
            if key in self.registered:
                if root_alive and identity.ppid != self.root_owned.identity.pid:
                    raise MemoryBudgetError("registered worker is no longer a direct child of the payload")
                active_descendants[key] = identity
                continue
            # Strict topology: only direct main children may register as workers.
            if identity.ppid != self.root_owned.identity.pid:
                raise MemoryBudgetError("unexpected helper descendant outside the registered worker role")
            pending_now.add(key)
            self.pending_since.setdefault(key, now)
            if now - self.pending_since[key] > WORKER_REGISTRATION_GRACE_SECONDS:
                raise MemoryBudgetError("child did not register its worker role before the grace deadline")
            active_descendants[key] = identity
        for key in list(self.pending_since):
            if key not in pending_now:
                self.pending_since.pop(key, None)
        if len(active_descendants) > self.budget.max_owned_children:
            raise MemoryBudgetError(
                "owned child count %d exceeds configured maximum %d"
                % (len(active_descendants), self.budget.max_owned_children)
            )
        if not root_alive and active_descendants:
            raise MemoryBudgetError("payload exited while registered descendants remained alive")
        current_refs: List[Tuple[ProcessIdentity, str]] = []
        if self._supervisor_identity is None or self.sentinel_owned is None:
            raise MemoryBudgetError("watchdog control-process identities are unavailable")
        current_refs.append((self._supervisor_identity, "supervisor"))
        current_refs.append((self.sentinel_owned.identity, "heartbeat_sentinel"))
        if root_alive:
            current_refs.append((current_root, "main"))
        for key, identity in active_descendants.items():
            role = "dataloader_worker" if key in self.registered else "pending_worker_registration"
            current_refs.append((identity, role))
        include_pss = time.monotonic() - self.last_pss_at >= PSS_INTERVAL_SECONDS
        if include_pss:
            self.last_pss_at = time.monotonic()
        records: List[Dict[str, Any]] = []
        rss_total = 0
        pss_total = 0
        pss_complete = True
        vmdata_total = 0
        watchdog_rss = 0
        for identity, role in current_refs:
            try:
                process = self.proc.read_process(identity.pid, include_pss=include_pss)
            except ProcessGone:
                continue
            if not _identity_matches(process.identity, identity):
                raise MemoryBudgetError("process PID/starttime changed while collecting metrics")
            if process.identity.state == "Z":
                continue
            if role == "supervisor":
                expected_as = int(self.supervisor_limits["AS"][0] or 0)
                expected_data = int(self.supervisor_limits["DATA"][0] or 0)
            elif role == "heartbeat_sentinel":
                expected_as = SENTINEL_AS_BYTES
                expected_data = SENTINEL_DATA_BYTES
            else:
                expected_as = self.budget.main_as_bytes
                expected_data = self.budget.main_data_bytes
                if role == "dataloader_worker":
                    expected_data = self.budget.worker_data_bytes or 0
                elif role == "pending_worker_registration":
                    pending_data_limits = (
                        process.rlimit_data_soft,
                        process.rlimit_data_hard,
                    )
                    allowed_pending_data_limits = {
                        (self.budget.main_data_bytes, self.budget.main_data_bytes)
                    }
                    if self.budget.worker_data_bytes is not None:
                        allowed_pending_data_limits.add(
                            (self.budget.worker_data_bytes, self.budget.worker_data_bytes)
                        )
                    if pending_data_limits not in allowed_pending_data_limits:
                        raise MemoryBudgetError(
                            "PID %d pending worker DATA limits are neither the exact main "
                            "nor worker budget" % identity.pid
                        )
                    expected_data = pending_data_limits[0]
            if process.rlimit_as_soft != expected_as or process.rlimit_as_hard != expected_as:
                raise MemoryBudgetError("PID %d AS limit disappeared or changed" % identity.pid)
            if process.rlimit_data_soft != expected_data or process.rlimit_data_hard != expected_data:
                raise MemoryBudgetError("PID %d DATA limit disappeared or changed" % identity.pid)
            if process.vmsize_bytes > expected_as:
                raise MemoryBudgetError("PID %d VmSize exceeded its AS limit" % identity.pid)
            if process.vmdata_bytes > expected_data:
                raise MemoryBudgetError("PID %d VmData exceeded its role DATA limit" % identity.pid)
            rss_total += process.vmrss_bytes
            if role in ("supervisor", "heartbeat_sentinel"):
                watchdog_rss += process.vmrss_bytes
            vmdata_total += process.vmdata_bytes
            if process.pss_bytes is None:
                pss_complete = False
            else:
                pss_total += process.pss_bytes
            record = process.as_json()
            record["role"] = role
            records.append(record)
        available = self._check_host_headroom()
        snapshot = {
            "time": _now_iso(),
            "elapsed_seconds": round(time.monotonic() - self.started_monotonic, 3),
            "root_alive": root_alive,
            "process_count": len(records),
            "owned_child_count": len(active_descendants),
            "pending_worker_count": len(pending_now),
            "registered_worker_count": len(self.registered),
            "registration_messages_total": self._worker_registration_count,
            "task_rss_bytes": rss_total,
            "watchdog_rss_bytes": watchdog_rss,
            "payload_tree_rss_bytes": rss_total - watchdog_rss,
            "rss_accounting_roles": [role for _, role in current_refs],
            "task_vmdata_bytes": vmdata_total,
            "task_pss_bytes": pss_total if pss_complete and include_pss else None,
            "pss_sampled": include_pss,
            "host_memavailable_bytes": available,
            "budget": {
                "task_rss_stop_bytes": self.budget.task_rss_stop_bytes,
                "min_host_available_bytes": self.budget.min_host_available_bytes,
                "max_owned_children": self.budget.max_owned_children,
                "main_as_bytes": self.budget.main_as_bytes,
                "main_data_bytes": self.budget.main_data_bytes,
                "worker_data_bytes": self.budget.worker_data_bytes,
            },
            "processes": records,
        }
        if rss_total > self.budget.task_rss_stop_bytes:
            failure = (
                "task RSS sum %d bytes exceeds stop threshold %d bytes"
                % (rss_total, self.budget.task_rss_stop_bytes)
            )
            snapshot["guard_failure"] = failure
            self.last_snapshot = snapshot
            _append_json_line(self.snapshots_path, snapshot, durable=True)
            raise MemoryBudgetError(failure)
        self.last_snapshot = snapshot
        _append_json_line(self.snapshots_path, snapshot)
        self._write_heartbeat(snapshot)
        return snapshot

    def _write_heartbeat(self, snapshot: Mapping[str, Any]) -> None:
        if self._supervisor_identity is None:
            raise MemoryBudgetError("cannot write heartbeat before supervisor identity verification")
        if self.root_owned is None:
            raise MemoryBudgetError("cannot write heartbeat before payload identity verification")
        _write_json(
            self.output_dir / "watchdog.heartbeat.json",
            {
                "time": snapshot["time"],
                "supervisor_pid": os.getpid(),
                "supervisor_starttime": self._supervisor_identity.starttime,
                "main_pid": self.root_owned.identity.pid,
                "main_starttime": self.root_owned.identity.starttime,
                "sample_sequence": self._snapshot_sequence,
                "monotonic_ns": time.monotonic_ns(),
                "token": self.heartbeat_token,
            },
            atomic=True,
        )
        self._snapshot_sequence += 1

    def _discover_for_cleanup(self) -> List[OwnedProcess]:
        result: Dict[Tuple[int, int], OwnedProcess] = {}
        if self.root_owned is not None:
            result[self.root_owned.identity.key()] = self.root_owned
        for key, owned in self.registered.items():
            result[key] = owned
        for key, owned in self.observed_owned.items():
            result[key] = owned
        for key, owned in self.cleanup_discovered.items():
            result[key] = owned
        scan_error_count = len(self.guard_errors)
        discovery_complete = True
        try:
            identities = self.proc.scan_identities()
            if self.root_owned is not None:
                tree, _ = _build_tree(identities, self.root_owned.identity, self.registered)
                descendant_cap = min(
                    MAX_OWNED_CHILDREN,
                    max(1, self.budget.max_owned_children + 1),
                )
                tracked_descendants = sum(
                    1 for key in result if key != self.root_owned.identity.key()
                )
                overflow: Dict[Tuple[int, int], ProcessIdentity] = {}
                for key, identity in tree.items():
                    if (
                        key == self.root_owned.identity.key()
                        or key in result
                        or identity.state == "Z"
                    ):
                        continue
                    if tracked_descendants < descendant_cap:
                        owned = OwnedProcess(identity, "discovered_task_descendant")
                        try:
                            owned.pidfd = _pidfd_open(identity, self.proc)
                        except ProcessGone:
                            self._event(
                                "cleanup_descendant_exited_during_pidfd_registration",
                                pid=identity.pid,
                                starttime=identity.starttime,
                            )
                            continue
                        result[key] = owned
                        self.cleanup_discovered[key] = owned
                        tracked_descendants += 1
                    else:
                        overflow[key] = identity
                if overflow:
                    self._event(
                        "cleanup_descendant_ledger_cap",
                        tracked_count=tracked_descendants,
                        overflow_count=len(overflow),
                        configured_max=self.budget.max_owned_children,
                        durable=True,
                    )
                    for key, identity in overflow.items():
                        owned = OwnedProcess(identity, "overflow_cleanup_descendant")
                        try:
                            outcome = _signal_owned(
                                owned,
                                signal.SIGKILL,
                                self.proc,
                                known_owned={key},
                            )
                        finally:
                            if owned.pidfd is not None:
                                try:
                                    os.close(owned.pidfd)
                                except OSError:
                                    pass
                                owned.pidfd = None
                        if outcome not in ("signalled", "already-gone"):
                            self.guard_errors.append(
                                "could not safely kill overflow descendant PID %d: %s"
                                % (identity.pid, outcome)
                            )
                            discovery_complete = False
                    deadline = time.monotonic() + KILL_GRACE_SECONDS
                    while time.monotonic() < deadline:
                        try:
                            current = self.proc.scan_identities()
                        except Exception as error:
                            self.guard_errors.append(
                                "overflow cleanup verification scan failed: %s" % error
                            )
                            discovery_complete = False
                            break
                        still_live = False
                        for identity in overflow.values():
                            observed = current.get(identity.pid)
                            if (
                                observed is not None
                                and _identity_matches(observed, identity)
                                and observed.state != "Z"
                            ):
                                still_live = True
                                break
                        if not still_live:
                            break
                        time.sleep(0.05)
                    else:
                        still_live = True
                    if still_live:
                        self.guard_errors.append(
                            "overflow descendants remained live after safe SIGKILL attempts"
                        )
                        discovery_complete = False
        except Exception as error:
            self.guard_errors.append("cleanup process scan failed: %s" % error)
            discovery_complete = False
        self._cleanup_discovery_complete = (
            discovery_complete and len(self.guard_errors) == scan_error_count
        )
        return list(result.values())

    def _terminal_or_gone(self, owned: OwnedProcess) -> Optional[bool]:
        try:
            current = self.proc.read_identity(owned.identity.pid)
        except ProcessGone:
            return True
        except MemoryBudgetError:
            return None
        if not _identity_matches(current, owned.identity):
            return True
        if current.state == "Z":
            return True
        return False

    def _cleanup(self, reason: str) -> bool:
        # Persist the last known evidence before sending any signal.
        if self.last_snapshot is not None:
            _append_json_line(
                self.snapshots_path,
                {"time": _now_iso(), "cleanup_trigger": reason, "last_guarded_snapshot": self.last_snapshot},
                durable=True,
            )
        self._event(
            "cleanup_started",
            reason=reason,
            known_identities=[
                list(key)
                for key in sorted(set(self._known_owned).union(self.observed_owned))
            ],
            durable=True,
        )
        if self.supervisor_permit_fd is not None and not self._exec_permitted:
            try:
                os.write(self.supervisor_permit_fd, b"ABORT\n")
            except OSError:
                pass
        owned = self._discover_for_cleanup()
        known = set(self._known_owned)
        for process in owned:
            known.add(process.identity.key())
        # Stop children first and the main process last.
        owned.sort(key=lambda item: (item.role == "main", item.identity.pid))
        signal_results: List[Dict[str, Any]] = []
        for process in owned:
            outcome = _signal_owned(process, signal.SIGTERM, self.proc, known_owned=known)
            signal_results.append({"pid": process.identity.pid, "starttime": process.identity.starttime, "signal": "TERM", "result": outcome})
        deadline = time.monotonic() + TERM_GRACE_SECONDS
        while time.monotonic() < deadline:
            states = [self._terminal_or_gone(process) for process in owned]
            if all(state is True for state in states):
                break
            time.sleep(0.05)
        for process in owned:
            state = self._terminal_or_gone(process)
            if state is True:
                continue
            outcome = _signal_owned(process, signal.SIGKILL, self.proc, known_owned=known)
            signal_results.append({"pid": process.identity.pid, "starttime": process.identity.starttime, "signal": "KILL", "result": outcome})
        deadline = time.monotonic() + KILL_GRACE_SECONDS
        while time.monotonic() < deadline:
            states = [self._terminal_or_gone(process) for process in owned]
            if all(state is True for state in states):
                break
            time.sleep(0.05)
        terminal_checks = [self._terminal_or_gone(process) for process in owned]
        cleanup_verified = bool(getattr(self, "_cleanup_discovery_complete", False)) and all(
            state is True for state in terminal_checks
        )
        if self.proc_handle is not None:
            try:
                self.payload_exit_code = self.proc_handle.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                cleanup_verified = False
                self.guard_errors.append("direct payload child did not reap before cleanup deadline")
        self._event(
            "cleanup_finished",
            reason=reason,
            cleanup_verified=cleanup_verified,
            signal_results=signal_results,
            terminal_checks=terminal_checks,
        )
        return cleanup_verified

    def _close_resources(self) -> None:
        for fd_name in (
            "bootstrap_handshake_fd",
            "supervisor_permit_fd",
            "bootstrap_permit_fd",
            "supervisor_handshake_fd",
            "registration_read_fd",
            "registration_write_fd",
            "sentinel_control_fd",
        ):
            fd = getattr(self, fd_name)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_name, None)
        for process in (
            [self.root_owned, self.sentinel_owned]
            + list(self.registered.values())
            + list(self.observed_owned.values())
            + list(self.cleanup_discovered.values())
        ):
            if process is not None and process.pidfd is not None:
                try:
                    os.close(process.pidfd)
                except OSError:
                    pass
                process.pidfd = None
        for handle_name in ("stdout_handle", "stderr_handle"):
            handle = getattr(self, handle_name)
            if handle is not None:
                try:
                    handle.flush()
                    os.fsync(handle.fileno())
                except OSError:
                    pass
                handle.close()
                setattr(self, handle_name, None)

    def run(self) -> Dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._snapshot_sequence = 0
        for path in (self.events_path, self.snapshots_path):
            path.touch(exist_ok=False)
        self._install_signal_handlers()
        failure_reason: Optional[str] = None
        cleanup_verified = True
        guards_intact = True
        try:
            self._launch()
            while True:
                if self.stop_signal is not None:
                    failure_reason = "supervisor received %s" % signal.Signals(self.stop_signal).name
                    guards_intact = False
                    break
                try:
                    snapshot = self._current_snapshot()
                except Exception as error:
                    failure_reason = "%s: %s" % (type(error).__name__, error)
                    guards_intact = False
                    if self.last_snapshot is not None:
                        _append_json_line(
                            self.snapshots_path,
                            {"time": _now_iso(), "guard_failure": failure_reason, "last_guarded_snapshot": self.last_snapshot},
                            durable=True,
                        )
                    self._event("guard_failure", reason=failure_reason)
                    break
                if not snapshot["root_alive"]:
                    try:
                        self.payload_exit_code = self.proc_handle.wait(timeout=0.2) if self.proc_handle else None
                    except subprocess.TimeoutExpired:
                        failure_reason = "payload process disappeared from /proc but did not exit"
                        guards_intact = False
                        break
                    if snapshot["owned_child_count"]:
                        failure_reason = "payload exited while owned child processes remained"
                        guards_intact = False
                    break
                if self.proc_handle is not None:
                    code = self.proc_handle.poll()
                    if code is not None:
                        self.payload_exit_code = code
                        # /proc may still list the reaped child workers for one scan;
                        # the next loop classifies any survivors before success.
                        continue
                time.sleep(POLL_INTERVAL_SECONDS)
        except BaseException as error:
            failure_reason = "%s: %s" % (type(error).__name__, error)
            guards_intact = False
            self._event("supervisor_exception", reason=failure_reason)
        finally:
            sentinel_healthy = self._stop_sentinel()
            if not sentinel_healthy:
                guards_intact = False
                status_reason = (
                    self.sentinel_status.get("reason")
                    if self.sentinel_status is not None
                    else "sentinel did not report a clean stop"
                )
                if failure_reason is None:
                    failure_reason = "heartbeat sentinel failed: %s" % status_reason
                elif "heartbeat sentinel" not in failure_reason:
                    failure_reason += "; heartbeat sentinel failed: %s" % status_reason
            if failure_reason is not None or self.payload_exit_code not in (None, 0):
                if failure_reason is None:
                    failure_reason = "payload exited with status %s" % self.payload_exit_code
                diagnostic = self._bootstrap_diagnostic()
                if diagnostic and diagnostic not in failure_reason:
                    failure_reason += "; %s" % diagnostic
                cleanup_verified = self._cleanup(failure_reason)
            elif self.payload_exit_code == 0:
                # A final scan confirms no descendants remain after successful exit.
                try:
                    self._read_worker_registrations()
                    if self.registration_buffer:
                        raise MemoryBudgetError("incomplete worker registration remained at task exit")
                    identities = self.proc.scan_identities()
                    tree, _ = _build_tree(identities, self.root_owned.identity, self.registered) if self.root_owned else ({}, [])
                    live = [item for item in tree.values() if item.key() != (self.root_owned.identity.key() if self.root_owned else (-1, -1)) and item.state != "Z"]
                    tracked = list(self.registered.values()) + list(self.observed_owned.values())
                    tree_keys = {item.key() for item in live}
                    for owned in tracked:
                        current = identities.get(owned.identity.pid)
                        if (
                            current is not None
                            and _identity_matches(current, owned.identity)
                            and current.state != "Z"
                            and owned.identity.key() not in tree_keys
                        ):
                            live.append(current)
                    if live:
                        guards_intact = False
                        failure_reason = "payload exited with live owned descendants"
                        cleanup_verified = self._cleanup(failure_reason)
                except Exception as error:
                    guards_intact = False
                    failure_reason = "final child cleanup verification failed: %s" % error
                    cleanup_verified = self._cleanup(failure_reason)
            self._restore_signal_handlers()
            self._close_resources()
        cleanup_verified = cleanup_verified and self.sentinel_cleanup_verified
        terminal_state = (
            "completed"
            if self.payload_exit_code == 0 and cleanup_verified and guards_intact and failure_reason is None
            else "failed"
        )
        receipt = {
            "receipt_type": "process_boundary_terminal",
            "terminal_state": terminal_state,
            "training_completion_claim": False,
            "payload_exit_code": self.payload_exit_code,
            "cleanup_verified": cleanup_verified,
            "guards_intact": guards_intact,
            "failure_reason": failure_reason,
            "cleanup_errors": list(self.guard_errors),
            "started_at": self.started_at,
            "finished_at": _now_iso(),
            "elapsed_seconds": round(time.monotonic() - self.started_monotonic, 3),
            "supervisor_pid": os.getpid(),
            "supervisor_limits": self.supervisor_limits,
            "main_identity": asdict(self.root_owned.identity) if self.root_owned else None,
            "sentinel_identity": asdict(self.sentinel_owned.identity) if self.sentinel_owned else None,
            "sentinel_status": self.sentinel_status,
            "sentinel_exit_code": self.sentinel_exit_code,
            "sentinel_cleanup_verified": self.sentinel_cleanup_verified,
            "sentinel_limits": {
                "AS": [SENTINEL_AS_BYTES, SENTINEL_AS_BYTES],
                "DATA": [SENTINEL_DATA_BYTES, SENTINEL_DATA_BYTES],
                "stale_after_seconds": SENTINEL_STALE_SECONDS,
                "poll_seconds": SENTINEL_POLL_SECONDS,
            },
            "main_pdeathsig": "SIGKILL",
            "worker_pdeathsig": "SIGKILL",
            "exec_permitted": self._exec_permitted,
            "command_sha256": getattr(self, "_command_sha256", None),
            "command_executable": self.command[0] if self.command else None,
            "command_arg_count": len(self.command),
            "budget": asdict(self.budget),
            "worker_registration_count": self._worker_registration_count,
            "rss_accounting_roles": [
                "supervisor",
                "heartbeat_sentinel",
                "main payload",
                "registered and pending descendants",
            ],
            "raw_artifacts": {
                "stdout": "stdout.log",
                "stderr": "stderr.log",
                "events": "events.jsonl",
                "snapshots": "snapshots.jsonl",
                "heartbeat": "watchdog.heartbeat.json",
                "sentinel_status": "sentinel.status.json",
            },
            "limitations": [
                "RLIMIT_AS/RLIMIT_DATA are per-process allocation limits, not a task-wide RAM hard cap.",
                "Task RSS polling includes the supervisor, heartbeat sentinel, main payload, and observed descendants, but can miss transient growth and file-cache/shared-mapping accounting; shared RSS is summed conservatively.",
                "Process topology is sampled from /proc at most once per second; a child that forks and reparents between samples may escape discovery unless it registered.",
                "PSS is a lower-frequency supplement and may be unavailable for individual processes.",
                "Only registered Linux fork workers are supported; spawn-based worker topologies fail closed, and single-process stages need no worker hook.",
            ],
        }
        _write_json(self.receipt_path, receipt, atomic=True)
        return receipt


def run_supervised(
    command: Sequence[str],
    budget: MemoryBudget,
    output_dir: os.PathLike[str] | str,
    *,
    proc_reader: Optional[LinuxProcReader] = None,
    host_memavailable_reader: Optional[Callable[[], int]] = None,
    startup_timeout_seconds: float = STARTUP_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Run one fixed argv under per-process limits and a task RSS watchdog.

    ``proc_reader`` and ``host_memavailable_reader`` are injectable for small
    synthetic tests. The production CLI never exposes those injection points.
    The API creates ``output_dir`` exactly once and refuses to overwrite it.
    """

    budget.validate()
    if not command or any(not isinstance(arg, str) for arg in command):
        raise MemoryBudgetError("command must be a non-empty sequence of strings")
    if not sys.platform.startswith("linux") or not Path("/proc").is_dir():
        raise MemoryBudgetError("task memory budget runner requires Linux /proc and prctl")
    reader = proc_reader or LinuxProcReader()
    supervisor = _Supervisor(
        command,
        budget,
        Path(output_dir),
        proc=reader,
        host_memavailable=host_memavailable_reader,
        startup_timeout_seconds=startup_timeout_seconds,
    )
    return supervisor.run()


def _worker_protocol_failure(fd: Optional[int], pid: int, starttime: Optional[int], reason: str) -> None:
    if fd is None:
        return
    message = {
        "event": "registration_failed",
        "pid": pid,
        "starttime": starttime,
        "role": "dataloader_worker",
        "reason": str(reason)[:1024],
    }
    raw = json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n"
    if len(raw) > MAX_REGISTRATION_LINE_BYTES:
        return
    try:
        os.write(fd, raw)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


_REGISTERED_WORKER_PIDS: Set[int] = set()


def protect_current_worker() -> None:
    """Lower and register the current forked data worker before it processes data.

    The call is intentionally a no-op outside a ``run_supervised`` payload.
    When the protocol environment is present, all safety failures propagate as
    ``MemoryBudgetError`` so a DataLoader cannot silently continue unprotected.
    """

    protocol = os.environ.get(PROTOCOL_ENV)
    if protocol is None:
        return
    fd: Optional[int] = None
    pid = os.getpid()
    starttime: Optional[int] = None
    try:
        if protocol != "1":
            raise MemoryBudgetError("unsupported memory-budget worker protocol %r" % protocol)
        register_fd_value = os.environ.get(REGISTER_FD_ENV)
        if register_fd_value is not None and register_fd_value.isdigit():
            fd = int(register_fd_value, 10)
        required = {
            REGISTER_FD_ENV: int,
            MAIN_PID_ENV: int,
            MAIN_STARTTIME_ENV: int,
            MAIN_SID_ENV: int,
            MAIN_AS_ENV: int,
            MAIN_DATA_ENV: int,
            WORKER_DATA_ENV: int,
        }
        values: Dict[str, int] = {}
        for key in required:
            raw = os.environ.get(key)
            if raw is None or not raw.isdigit():
                raise MemoryBudgetError("missing or invalid worker launch variable %s" % key)
            values[key] = int(raw, 10)
        fd = values[REGISTER_FD_ENV]
        main_pid = values[MAIN_PID_ENV]
        main_starttime = values[MAIN_STARTTIME_ENV]
        main_sid = values[MAIN_SID_ENV]
        main_as = values[MAIN_AS_ENV]
        main_data = values[MAIN_DATA_ENV]
        worker_data = values[WORKER_DATA_ENV]
        if pid == main_pid:
            raise MemoryBudgetError("protect_current_worker was called in the main payload process")
        if pid in _REGISTERED_WORKER_PIDS:
            return
        if main_sid != main_pid:
            raise MemoryBudgetError("launch session ID does not match the main payload PID")
        if worker_data <= 0 or worker_data > main_data:
            raise MemoryBudgetError("worker DATA limit is outside the inherited main budget")
        current_pid, current_ppid, current_sid, current_starttime = pid, os.getppid(), os.getsid(0), _read_starttime(pid)
        starttime = current_starttime
        if current_ppid != main_pid:
            raise MemoryBudgetError("worker is not a direct child of the original main payload")
        if current_sid != main_sid:
            raise MemoryBudgetError("worker is outside the original task session")
        if _read_starttime(main_pid) != main_starttime:
            raise MemoryBudgetError("main payload PID/starttime identity changed")
        actual_as = resource.getrlimit(resource.RLIMIT_AS)
        actual_data = resource.getrlimit(resource.RLIMIT_DATA)
        if actual_as != (main_as, main_as):
            raise MemoryBudgetError("worker did not inherit the exact finite main AS limit")
        if actual_data != (main_data, main_data):
            raise MemoryBudgetError("worker did not inherit the exact finite main DATA limit")
        _, vmdata, vmsize = _read_self_memory()
        if vmdata > worker_data:
            raise MemoryBudgetError("worker VmData already exceeds its requested DATA limit")
        if vmsize > main_as:
            raise MemoryBudgetError("worker VmSize already exceeds its inherited AS limit")
        _set_pdeathsig(signal.SIGKILL)
        if os.getppid() != main_pid or _read_starttime(main_pid) != main_starttime:
            raise MemoryBudgetError("main payload exited during worker protection setup")
        resource.setrlimit(resource.RLIMIT_DATA, (worker_data, worker_data))
        if resource.getrlimit(resource.RLIMIT_DATA) != (worker_data, worker_data):
            raise MemoryBudgetError("worker DATA limit did not read back exactly")
        _, vmdata_after, vmsize_after = _read_self_memory()
        if vmdata_after > worker_data or vmsize_after > main_as:
            raise MemoryBudgetError("worker mappings exceed the registered role limits")
        registration = {
            "pid": current_pid,
            "starttime": current_starttime,
            "ppid": main_pid,
            "sid": main_sid,
            "role": "dataloader_worker",
            "rlimit_as": list(resource.getrlimit(resource.RLIMIT_AS)),
            "rlimit_data": list(resource.getrlimit(resource.RLIMIT_DATA)),
            "vmdata_bytes": vmdata_after,
            "vmsize_bytes": vmsize_after,
        }
        raw = json.dumps(registration, separators=(",", ":")).encode("ascii") + b"\n"
        if len(raw) > MAX_REGISTRATION_LINE_BYTES:
            raise MemoryBudgetError("worker registration message exceeds its bound")
        written = os.write(fd, raw)
        if written != len(raw):
            raise MemoryBudgetError("worker registration write was incomplete")
        os.close(fd)
        _REGISTERED_WORKER_PIDS.add(pid)
    except BaseException as error:
        if fd is not None:
            _worker_protocol_failure(fd, pid, starttime, "%s: %s" % (type(error).__name__, error))
        if isinstance(error, MemoryBudgetError):
            raise
        raise MemoryBudgetError("worker memory protection failed: %s" % error) from error
