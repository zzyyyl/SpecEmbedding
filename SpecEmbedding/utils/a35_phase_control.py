"""Identity-bound deadline control for the three A35 resource-only phases."""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "a35-phase-deadline-receipt-v1"
PHASES = ("prepare", "measure", "full-validation")
MIB = 1024 * 1024
GIB = 1024 * MIB
TIB = 1024 * GIB
CONTROLLER_AS_LIMIT = 256 * MIB
CONTROLLER_DATA_LIMIT = 128 * MIB
_PHASE_DEADLINE_MAX = {"prepare": 3600, "measure": 7200, "full-validation": 7200}
_PHASE_MEMORY_BUDGETS: dict[str, dict[str, int | None]] = {
    "prepare": {
        "main_as_bytes": 16 * GIB,
        "main_data_bytes": 8 * GIB,
        "task_rss_stop_bytes": 48 * GIB,
        "min_host_available_bytes": 321 * GIB,
        "max_owned_children": 4,
        "worker_data_bytes": 8 * GIB,
    },
    "measure": {
        "main_as_bytes": 64 * TIB,
        "main_data_bytes": 32 * GIB,
        "task_rss_stop_bytes": 48 * GIB,
        "min_host_available_bytes": 321 * GIB,
        "max_owned_children": 4,
        "worker_data_bytes": 8 * GIB,
    },
    "full-validation": {
        "main_as_bytes": 64 * TIB,
        "main_data_bytes": 32 * GIB,
        "task_rss_stop_bytes": 48 * GIB,
        "min_host_available_bytes": 321 * GIB,
        "max_owned_children": 4,
        "worker_data_bytes": 8 * GIB,
    },
}
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_HASHED_FILE_BYTES = 32 * 1024 * 1024
ADAPTER_STARTUP_SECONDS = 30.0
CLEANUP_GRACE_SECONDS = 30.0
EXTERNAL_OUTPUT_ROOT = Path("/data1")
GPU_ADMISSION_MIN_FREE_MIB = 24_000
GPU_ADMISSION_MAX_UTILIZATION = 100
GPU_ADMISSION_POLL_SECONDS = 30
GPU_ADMISSION_HOLD_SECONDS = 120
_BUDGET_FIELDS = (
    "main_as_bytes",
    "main_data_bytes",
    "task_rss_stop_bytes",
    "min_host_available_bytes",
    "max_owned_children",
    "worker_data_bytes",
)


class PhaseControlError(RuntimeError):
    """A35 phase launch, deadline, identity, or cleanup verification failed."""


def _pidfd_api() -> tuple[Callable[[int, int], int], Callable[[int, int], None]]:
    """Adapt the audited task-memory pidfd helpers to controller signatures."""
    from SpecEmbedding.utils.task_memory_budget import (
        MemoryBudgetError,
        _open_pidfd,
        _pidfd_atomic_support,
        _send_pidfd_signal,
    )

    try:
        if not _pidfd_atomic_support():
            raise PhaseControlError("Atomic pidfd open/signal support is unavailable")
    except MemoryBudgetError as error:
        raise PhaseControlError(f"Atomic pidfd support is unavailable: {error}") from error
    probe_fd: int | None = None
    try:
        probe_fd = _open_pidfd(os.getpid())
        _send_pidfd_signal(probe_fd, 0)
    except OSError as error:
        raise PhaseControlError(f"Atomic pidfd self-check failed before supervisor launch: {error}") from error
    finally:
        if probe_fd is not None:
            os.close(probe_fd)

    def open_pidfd(pid: int, flags: int) -> int:
        if flags != 0:
            raise PhaseControlError("A35 supervisor pidfd requires flags=0")
        return _open_pidfd(pid)

    return open_pidfd, _send_pidfd_signal


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path, *, limit: int = MAX_HASHED_FILE_BYTES) -> str:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise PhaseControlError(f"File exceeds bounded read limit: {path}")
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, *, limit: int = MAX_JSON_BYTES) -> dict[str, Any]:
    if path.is_symlink():
        raise PhaseControlError(f"Refusing symlink JSON input: {path}")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise PhaseControlError(f"Expected bounded regular JSON file: {path}")
        chunks = bytearray()
        while len(chunks) <= limit:
            block = os.read(fd, min(65536, limit + 1 - len(chunks)))
            if not block:
                break
            chunks.extend(block)
        if len(chunks) > limit:
            raise PhaseControlError(f"JSON input exceeds bounded read limit: {path}")
    finally:
        os.close(fd)
    try:
        value = json.loads(chunks.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise PhaseControlError(f"Malformed JSON file: {path}") from error
    if not isinstance(value, dict):
        raise PhaseControlError(f"Expected a JSON object: {path}")
    return value


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > MAX_JSON_BYTES:
        raise PhaseControlError(f"Refusing oversized JSON output: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write while recording A35 phase evidence")
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _proc_starttime(pid: int) -> int:
    path = Path(f"/proc/{int(pid)}/stat")
    with path.open("rb") as handle:
        raw = handle.read(8193)
    if len(raw) > 8192:
        raise PhaseControlError(f"Unexpectedly large process identity file: {path}")
    close = raw.rfind(b")")
    if close < 0:
        raise PhaseControlError(f"Malformed process identity file: {path}")
    fields = raw[close + 2 :].split()
    if len(fields) <= 19 or not fields[19].isdigit():
        raise PhaseControlError(f"Missing process starttime: {path}")
    return int(fields[19], 10)


def _proc_memory_bytes() -> tuple[int, int]:
    """Read bounded VmSize/VmData values for fail-closed controller limits."""
    with Path("/proc/self/status").open("rb") as handle:
        raw = handle.read(65537)
    if len(raw) > 65536:
        raise PhaseControlError("Unexpectedly large /proc/self/status while limiting the controller")
    values: dict[str, int] = {}
    for line in raw.splitlines():
        key, separator, rest = line.partition(b":")
        if separator and key in {b"VmSize", b"VmData"}:
            fields = rest.split()
            if len(fields) != 2 or fields[1] != b"kB" or not fields[0].isdigit():
                raise PhaseControlError(f"Malformed {key.decode('ascii')} in /proc/self/status")
            values[key.decode("ascii")] = int(fields[0]) * 1024
    if set(values) != {"VmSize", "VmData"}:
        raise PhaseControlError("/proc/self/status omitted VmSize or VmData")
    return values["VmSize"], values["VmData"]


def _lower_controller_limits(as_bytes: int = CONTROLLER_AS_LIMIT, data_bytes: int = CONTROLLER_DATA_LIMIT) -> dict[str, int]:
    """Cap this controller after its guard child has inherited the larger limits."""
    if type(as_bytes) is not int or type(data_bytes) is not int or not 0 < data_bytes <= as_bytes:
        raise PhaseControlError("Invalid A35 controller AS/DATA limits")
    targets: list[tuple[int, int]] = []
    for which, limit in ((resource.RLIMIT_AS, as_bytes), (resource.RLIMIT_DATA, data_bytes)):
        _soft, hard = resource.getrlimit(which)
        effective = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
        targets.append((which, effective))
    as_target, data_target = targets[0][1], targets[1][1]
    vm_size, vm_data = _proc_memory_bytes()
    if vm_size > as_target or vm_data > data_target:
        raise PhaseControlError(
            "A35 controller already exceeds its requested limits "
            f"(VmSize={vm_size}, VmData={vm_data}, AS={as_target}, DATA={data_target}); refusing a false cap"
        )
    try:
        for which, effective in targets:
            resource.setrlimit(which, (effective, effective))
            if resource.getrlimit(which) != (effective, effective):
                raise PhaseControlError(f"Controller resource limit {which} did not read back exactly")
    except (OSError, ValueError) as error:
        raise PhaseControlError(f"Could not apply A35 controller AS/DATA limits: {error}") from error
    vm_size, vm_data = _proc_memory_bytes()
    if vm_size > as_target or vm_data > data_target:
        raise PhaseControlError(
            "A35 controller memory use exceeds its read-back cap "
            f"(VmSize={vm_size}, VmData={vm_data}, AS={as_target}, DATA={data_target})"
        )
    return {"as_bytes": as_target, "data_bytes": data_target}


def _absolute(path_value: str | os.PathLike[str], label: str, *, strict: bool = False) -> Path:
    raw = Path(path_value).expanduser()
    if not raw.is_absolute() or "\x00" in str(path_value):
        raise PhaseControlError(f"{label} must be an explicit absolute path")
    if raw.is_symlink():
        raise PhaseControlError(f"{label} cannot be a symlink: {raw}")
    try:
        resolved = raw.resolve(strict=strict)
    except OSError as error:
        raise PhaseControlError(f"Cannot resolve {label}: {raw}") from error
    return resolved


def _require_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise PhaseControlError(f"{label} must be an existing non-symlink file: {path}")


def _validate_budget(value: Mapping[str, Any]) -> dict[str, int | None]:
    if not isinstance(value, Mapping) or set(value) != set(_BUDGET_FIELDS):
        raise PhaseControlError("memory_budget fields do not match the task memory guard contract")
    result: dict[str, int | None] = {}
    for name in _BUDGET_FIELDS:
        item = value[name]
        if name == "worker_data_bytes" and item is None:
            result[name] = None
            continue
        if type(item) is not int or item < (0 if name == "max_owned_children" else 1):
            raise PhaseControlError(f"Invalid memory budget field: {name}")
        result[name] = item
    if result["max_owned_children"] > 0 and result["worker_data_bytes"] is None:
        raise PhaseControlError("worker_data_bytes is required when owned children are allowed")
    if result["max_owned_children"] == 0 and result["worker_data_bytes"] is not None:
        raise PhaseControlError("worker_data_bytes must be null when no owned children are allowed")
    for name in ("main_as_bytes", "main_data_bytes", "task_rss_stop_bytes", "min_host_available_bytes", "worker_data_bytes"):
        item = result[name]
        if item is not None and item % MIB:
            raise PhaseControlError(f"Memory budget {name} must be an integer MiB value")
    return result


def _validate_phase_budget(phase: str, value: Mapping[str, Any]) -> dict[str, int | None]:
    budget = _validate_budget(value)
    if budget != _PHASE_MEMORY_BUDGETS[phase]:
        raise PhaseControlError(f"memory_budget differs from the registered {phase} A35 phase profile")
    return budget


def _flag_value(argv: Sequence[str], name: str) -> str | None:
    values: list[str] = []
    for index, token in enumerate(argv):
        if token == name:
            if index + 1 >= len(argv):
                raise PhaseControlError(f"resource_cli option {name} is missing its value")
            values.append(argv[index + 1])
        elif token.startswith(name + "="):
            values.append(token[len(name) + 1 :])
    if len(values) > 1:
        raise PhaseControlError(f"resource_cli option {name} must occur exactly once")
    return values[0] if values else None


def _validate_resource_argv(
    argv: Sequence[str],
    *,
    phase: str,
    mode: str,
    source_root: Path,
    config_path: Path,
    guard_output_dir: Path,
    deadline_seconds: int,
    phase_report_path: Path,
) -> tuple[list[str], Path]:
    command = list(argv)
    if len(command) < 3 or any(not isinstance(item, str) or not item or "\x00" in item for item in command):
        raise PhaseControlError("resource_cli must be a complete, non-empty argv of strings")
    if Path(command[0]).resolve() != Path(sys.executable).resolve():
        raise PhaseControlError("resource_cli interpreter must be this explicit Python executable")
    script = _absolute(command[1], "resource_cli script", strict=True)
    if script != source_root / "probe_a35_ce_resources.py" or not script.is_file():
        raise PhaseControlError("resource_cli must use the canonical probe_a35_ce_resources.py under source_root")
    if command[2] != phase:
        raise PhaseControlError("resource_cli positional phase does not match the controller phase")
    if _flag_value(command[2:], "--config") != str(config_path):
        raise PhaseControlError("resource_cli --config differs from the explicit config path")
    if _flag_value(command[2:], "--guard-output-dir") != str(guard_output_dir):
        raise PhaseControlError("resource_cli --guard-output-dir differs from the guarded output path")
    if _flag_value(command[2:], "--deadline-seconds") != str(deadline_seconds):
        raise PhaseControlError("resource_cli deadline differs from the controller deadline")
    run_root_value = _flag_value(command[2:], "--run-root")
    if run_root_value is None:
        raise PhaseControlError("resource_cli lacks an explicit --run-root")
    run_root = _absolute(run_root_value, "resource_cli run root")
    expected_report = run_root / "phases" / f"{phase}.json"
    if expected_report != phase_report_path:
        raise PhaseControlError("phase_report_path is not the canonical report path for resource_cli --run-root")
    if mode == "gpu" and _flag_value(command[2:], "--device") != "cuda:0":
        raise PhaseControlError("GPU resource_cli must use explicit cuda:0")
    parent_evidence_flags = ("--baseline-decision", "--baseline-audit", "--baseline-verification")
    parent_evidence = {name: _flag_value(command[2:], name) for name in parent_evidence_flags}
    if phase == "prepare":
        if any(value is None for value in parent_evidence.values()):
            raise PhaseControlError("prepare resource_cli requires all fixed baseline evidence paths")
    elif any(value is not None for value in parent_evidence.values()):
        raise PhaseControlError("baseline evidence paths are only valid for the prepare phase")
    for name in (
        "--data-path",
        "--source-dir",
        "--legacy-tsv",
        "--candidate-training-input",
        "--validation-index",
        "--validation-graph-cache",
        "--baseline-checkpoint",
        "--baseline-decision",
        "--baseline-audit",
        "--baseline-verification",
        "--maxshape-training-graph-cache",
        "--preflight-manifest",
    ):
        value = _flag_value(command[2:], name)
        if value is not None and not Path(value).is_absolute():
            raise PhaseControlError(f"resource_cli {name} must be an explicit absolute path")
    return command, script


def _marker_value(name: str, *, pid: int, starttime: int, command_sha256: str, monotonic_seconds: float) -> dict[str, Any]:
    if not math.isfinite(monotonic_seconds) or monotonic_seconds < 0:
        raise PhaseControlError("Invalid monotonic marker time")
    return {
        "name": name,
        "pid": pid,
        "starttime": starttime,
        "command_sha256": command_sha256,
        "monotonic_seconds": monotonic_seconds,
    }


def _write_marker(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    _write_json_exclusive(path, value)
    return {**dict(value), "path": str(path), "sha256": _sha256_file(path, limit=MAX_JSON_BYTES)}


def _read_marker(path: Path, expected_name: str) -> dict[str, Any] | None:
    if not path.exists() and not path.is_symlink():
        return None
    value = _read_json(path, limit=4096)
    required = {"name", "pid", "starttime", "command_sha256", "monotonic_seconds"}
    if set(value) != required or value.get("name") != expected_name:
        raise PhaseControlError(f"Malformed {expected_name} marker: {path}")
    if type(value["pid"]) is not int or type(value["starttime"]) is not int:
        raise PhaseControlError(f"Invalid process identity in {expected_name} marker")
    if not isinstance(value["command_sha256"], str) or len(value["command_sha256"]) != 64:
        raise PhaseControlError(f"Invalid command hash in {expected_name} marker")
    when = value["monotonic_seconds"]
    if isinstance(when, bool) or not isinstance(when, (int, float)) or not math.isfinite(when) or when < 0:
        raise PhaseControlError(f"Invalid monotonic time in {expected_name} marker")
    return {**value, "path": str(path), "sha256": _sha256_file(path, limit=4096)}


def _write_failure_receipt(
    path: Path,
    *,
    phase: str,
    state: str,
    reason: str,
    timed_out: bool,
    supervisor: Mapping[str, Any] | None,
    budget_seconds: int,
    phase_start_marker: Mapping[str, Any] | None,
    completed_monotonic_seconds: float | None,
    admission_started_monotonic_seconds: float | None,
    admission_completed_monotonic_seconds: float | None,
    resource_cli: Mapping[str, Any] | None,
    guard_payload_command_sha256: str | None,
    guard_receipt: Mapping[str, Any] | None,
    guard_terminal: Mapping[str, Any] | None,
) -> None:
    started = None if phase_start_marker is None else phase_start_marker.get("monotonic_seconds")
    elapsed = None
    if isinstance(started, (int, float)) and completed_monotonic_seconds is not None:
        elapsed = max(0.0, completed_monotonic_seconds - float(started))
    receipt = {
        "schema": SCHEMA,
        "phase": phase,
        "state": state,
        "reason": reason[:2048],
        "timed_out": bool(timed_out),
        "completed_before_deadline": False,
        "supervisor": None if supervisor is None else dict(supervisor),
        "budget_seconds": budget_seconds,
        "elapsed_monotonic_seconds": elapsed,
        "phase_start_marker": None if phase_start_marker is None else dict(phase_start_marker),
        "completed_monotonic_seconds": completed_monotonic_seconds,
        "admission_started_monotonic_seconds": admission_started_monotonic_seconds,
        "admission_completed_monotonic_seconds": admission_completed_monotonic_seconds,
        "resource_cli": None if resource_cli is None else dict(resource_cli),
        "guard_payload_command_sha256": guard_payload_command_sha256,
        "guard_receipt": None if guard_receipt is None else dict(guard_receipt),
        "guard_terminal": None if guard_terminal is None else dict(guard_terminal),
    }
    _write_json_exclusive(path, receipt)


def _read_terminal_guard(path: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not path.exists() or path.is_symlink():
        return None, None
    try:
        raw = _read_json(path)
        record = {"path": str(path), "sha256": _sha256_file(path, limit=MAX_JSON_BYTES)}
    except (OSError, PhaseControlError):
        return None, None
    keys = ("terminal_state", "payload_exit_code", "cleanup_verified", "guards_intact")
    terminal = {key: raw.get(key) for key in keys}
    if not isinstance(terminal["terminal_state"], str):
        return record, None
    return record, terminal


def _verify_gpu_binding_file(
    path: Path,
    *,
    phase: str,
    pid: int,
    starttime: int,
    command_sha256: str,
    physical_index: int,
    physical_uuid: str,
) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise PhaseControlError("Guard-owned GPU binding receipt is missing or unsafe")
    value = _read_json(path, limit=4096)
    expected_keys = {
        "schema", "phase", "pid", "starttime", "resource_cli_sha256", "physical_index",
        "physical_uuid", "logical_device", "min_free_mib", "max_utilization", "poll_seconds",
        "hold_seconds", "final_memory_free_mib", "final_utilization_gpu_pct",
    }
    if set(value) != expected_keys:
        raise PhaseControlError("Guard-owned GPU binding receipt has an invalid schema")
    if (
        value.get("schema") != "a35-gpu-binding-v1"
        or value.get("phase") != phase
        or value.get("pid") != pid
        or value.get("starttime") != starttime
        or value.get("resource_cli_sha256") != command_sha256
        or value.get("physical_index") != physical_index
        or value.get("physical_uuid") != physical_uuid
        or value.get("logical_device") != "cuda:0"
        or type(value.get("pid")) is not int
        or type(value.get("starttime")) is not int
        or type(value.get("physical_index")) is not int
        or type(value.get("min_free_mib")) is not int
        or type(value.get("max_utilization")) is not int
        or type(value.get("poll_seconds")) is not int
        or type(value.get("hold_seconds")) is not int
        or value.get("min_free_mib") != GPU_ADMISSION_MIN_FREE_MIB
        or value.get("max_utilization") != GPU_ADMISSION_MAX_UTILIZATION
        or value.get("poll_seconds") != GPU_ADMISSION_POLL_SECONDS
        or value.get("hold_seconds") != GPU_ADMISSION_HOLD_SECONDS
        or type(value.get("final_memory_free_mib")) is not int
        or value["final_memory_free_mib"] < GPU_ADMISSION_MIN_FREE_MIB
        or type(value.get("final_utilization_gpu_pct")) is not int
        or not 0 <= value["final_utilization_gpu_pct"] <= GPU_ADMISSION_MAX_UTILIZATION
    ):
        raise PhaseControlError("Guard-owned GPU binding receipt differs from the admitted physical device")
    return {
        "path": str(path.resolve(strict=True)),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path, limit=4096),
    }


def _send_owned_sigterm(
    process: subprocess.Popen[Any],
    pidfd: int,
    expected_starttime: int,
    *,
    identity_reader: Callable[[int], int] = _proc_starttime,
    pidfd_send: Callable[[int, int], None] | None = None,
) -> None:
    if process.poll() is not None:
        return
    actual = identity_reader(process.pid)
    if actual != expected_starttime:
        raise PhaseControlError("supervisor PID/starttime changed before pidfd signal")
    send = pidfd_send or getattr(signal, "pidfd_send_signal", None)
    if send is None:
        raise PhaseControlError("pidfd_send_signal is unavailable; refusing PID-based signal fallback")
    send(pidfd, signal.SIGTERM)


def _wait_cleanup(
    process: subprocess.Popen[Any],
    *,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    grace_seconds: float = CLEANUP_GRACE_SECONDS,
) -> int | None:
    deadline = clock() + grace_seconds
    while process.poll() is None and clock() < deadline:
        sleep(min(0.1, max(0.0, deadline - clock())))
    code = process.poll()
    if code is None:
        return None
    return int(process.wait(timeout=0))


def _make_request(
    *,
    phase: str,
    mode: str,
    resource_cli: Sequence[str],
    storage_root: Path,
    runtime_root: Path,
    source_root: Path,
    config_path: Path,
    config_sha256: str,
    script_path: Path,
    script_sha256: str,
    guard_output_dir: Path,
    phase_report_path: Path,
    deadline_seconds: int,
    command_sha256: str,
    marker_dir: Path,
    claim_root: Path | None,
    gpu_uuid: str | None,
) -> dict[str, Any]:
    return {
        "schema": "a35-phase-adapter-request-v1",
        "phase": phase,
        "mode": mode,
        "resource_cli": list(resource_cli),
        "resource_cli_sha256": sha256_json(list(resource_cli)),
        "source_root": str(source_root),
        "resource_script": str(script_path),
        "resource_script_sha256": script_sha256,
        "config_path": str(config_path),
        "config_sha256": config_sha256,
        "storage_root": str(storage_root),
        "runtime_root": str(runtime_root),
        "guard_output_dir": str(guard_output_dir),
        "phase_report_path": str(phase_report_path),
        "deadline_seconds": deadline_seconds,
        "guard_payload_command_sha256": command_sha256,
        "marker_dir": str(marker_dir),
        "marker_paths": {
            "payload_started": str(marker_dir / "payload_started.json"),
            "admission_started": str(marker_dir / "admission_started.json"),
            "admission_completed": str(marker_dir / "admission_completed.json"),
            "compute_started": str(marker_dir / "compute_started.json"),
        },
        "claim_root": None if claim_root is None else str(claim_root),
        "gpu_uuid": gpu_uuid,
    }


def _validate_adapter_request(request: Mapping[str, Any]) -> tuple[list[str], Path, Path, Path, dict[str, Path]]:
    if set(request) != {
        "schema", "phase", "mode", "resource_cli", "resource_cli_sha256", "source_root", "resource_script",
        "resource_script_sha256", "config_path", "config_sha256", "storage_root", "runtime_root",
        "guard_output_dir", "phase_report_path", "deadline_seconds", "guard_payload_command_sha256",
        "marker_dir", "marker_paths", "claim_root", "gpu_uuid",
    } or request.get("schema") != "a35-phase-adapter-request-v1":
        raise PhaseControlError("Malformed A35 adapter request schema")
    phase, mode = request["phase"], request["mode"]
    if phase not in PHASES or mode not in {"cpu", "gpu"}:
        raise PhaseControlError("Invalid A35 adapter phase/mode")
    if (phase == "prepare") != (mode == "cpu"):
        raise PhaseControlError("Only prepare is CPU-admitted; measure and full-validation require GPU admission")
    deadline = request["deadline_seconds"]
    if type(deadline) is not int or not 1 <= deadline <= _PHASE_DEADLINE_MAX[phase]:
        raise PhaseControlError(f"Invalid {phase} adapter deadline")
    argv = request["resource_cli"]
    if not isinstance(argv, list) or len(argv) < 3 or sha256_json(argv) != request["resource_cli_sha256"]:
        raise PhaseControlError("Adapter resource argv/hash mismatch")
    source_root = _absolute(request["source_root"], "adapter source root", strict=True)
    script = _absolute(request["resource_script"], "adapter resource script", strict=True)
    if script != source_root / "probe_a35_ce_resources.py" or not script.is_file():
        raise PhaseControlError("Adapter resource script is not the canonical phase probe")
    if _sha256_file(script) != request["resource_script_sha256"]:
        raise PhaseControlError("Resource script changed after controller validation")
    config = _absolute(request["config_path"], "adapter config", strict=True)
    _require_file(config, "adapter config")
    if _sha256_file(config) != request["config_sha256"]:
        raise PhaseControlError("Resource config changed after controller validation")
    storage_root = _absolute(request["storage_root"], "adapter storage root", strict=True)
    runtime_root = _absolute(request["runtime_root"], "adapter runtime root")
    guard_output = _absolute(request["guard_output_dir"], "adapter guard output")
    report_path = _absolute(request["phase_report_path"], "adapter phase report")
    if not storage_root.is_dir() or not runtime_root.is_relative_to(storage_root):
        raise PhaseControlError("Adapter runtime root is not isolated below its external storage root")
    validated_argv, validated_script = _validate_resource_argv(
        argv,
        phase=phase,
        mode=mode,
        source_root=source_root,
        config_path=config,
        guard_output_dir=guard_output,
        deadline_seconds=deadline,
        phase_report_path=report_path,
    )
    if validated_argv != argv or validated_script != script:
        raise PhaseControlError("Adapter argv does not bind the verified source/config/phase")
    marker_dir = _absolute(request["marker_dir"], "adapter marker directory")
    if not marker_dir.is_relative_to(guard_output):
        raise PhaseControlError("Adapter markers must be inside the guard output directory")
    raw_paths = request["marker_paths"]
    if not isinstance(raw_paths, Mapping) or set(raw_paths) != {
        "payload_started", "admission_started", "admission_completed", "compute_started",
    }:
        raise PhaseControlError("Adapter marker paths are incomplete")
    marker_paths = {name: _absolute(value, f"{name} marker") for name, value in raw_paths.items()}
    expected_paths = {
        "payload_started": marker_dir / "payload_started.json",
        "admission_started": marker_dir / "admission_started.json",
        "admission_completed": marker_dir / "admission_completed.json",
        "compute_started": marker_dir / "compute_started.json",
    }
    if marker_paths != expected_paths:
        raise PhaseControlError("Adapter marker paths differ from the canonical guard-owned paths")
    if mode == "gpu":
        _absolute(request["claim_root"], "GPU claim root")
        if not isinstance(request["gpu_uuid"], str) or not request["gpu_uuid"].startswith("GPU-"):
            raise PhaseControlError("GPU adapter requires a physical GPU UUID")
    elif request["claim_root"] is not None or request["gpu_uuid"] is not None:
        raise PhaseControlError("CPU adapter must not receive a GPU claim or UUID")
    return list(argv), source_root, script, config, marker_paths


def run_adapter_request(
    request_path: str | os.PathLike[str],
    *,
    exec_fn: Callable[[str, list[str], Mapping[str, str]], Any] = os.execvpe,
    clock: Callable[[], float] = time.monotonic,
    pin_pool_fn: Callable[[Sequence[int]], Mapping[str, str]] | None = None,
    wait_for_stage_gpu_claim_fn: Callable[..., Any] | None = None,
    wait_for_any_gpu_fn: Callable[..., Any] | None = None,
    snapshot_fn: Callable[..., Any] | None = None,
    expected_request_sha256: str | None = None,
) -> None:
    """Write start/admission markers, then exec the actual resource CLI in place."""
    path = _absolute(request_path, "adapter request", strict=True)
    expected_hash = expected_request_sha256 or os.environ.get("A35_PHASE_ADAPTER_REQUEST_SHA256")
    if not isinstance(expected_hash, str) or _sha256_file(path, limit=MAX_JSON_BYTES) != expected_hash:
        raise PhaseControlError("Adapter request SHA-256 does not match the controller binding")
    request = _read_json(path)
    argv, source_root, script, config, marker_paths = _validate_adapter_request(request)
    phase, mode = request["phase"], request["mode"]
    pid = os.getpid()
    starttime = _proc_starttime(pid)
    command_sha = request["resource_cli_sha256"]
    marker_dir = Path(request["marker_dir"])
    marker_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    if not marker_dir.is_dir() or marker_dir.is_symlink():
        raise PhaseControlError("Unsafe A35 marker directory")

    env = os.environ.copy()
    env["SPECEMBEDDING_CONFIG"] = str(config)
    env["SPECEMBEDDING_STORAGE_ROOT"] = request["storage_root"]
    env["SPECEMBEDDING_DATA_ROOT"] = request["storage_root"]
    env["SPECEMBEDDING_RUNTIME_ROOT"] = request["runtime_root"]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("A35_PHASE_ADAPTER_REQUEST_SHA256", None)

    payload_started = _marker_value(
        "payload_started", pid=pid, starttime=starttime, command_sha256=command_sha, monotonic_seconds=clock(),
    )
    _write_marker(marker_paths["payload_started"], payload_started)
    if mode == "gpu":
        admission_start = _marker_value(
            "admission_started", pid=pid, starttime=starttime, command_sha256=command_sha, monotonic_seconds=clock(),
        )
        _write_marker(marker_paths["admission_started"], admission_start)
        if pin_pool_fn is None or wait_for_stage_gpu_claim_fn is None or wait_for_any_gpu_fn is None or snapshot_fn is None:
            from SpecEmbedding.utils.gpu import gpu_snapshot
            from SpecEmbedding.utils.gpu_pool import pin_pool, wait_for_any_gpu
            from SpecEmbedding.utils.gpu_stage_claim import wait_for_stage_gpu_claim

            pin_pool_fn = pin_pool if pin_pool_fn is None else pin_pool_fn
            wait_for_stage_gpu_claim_fn = (
                wait_for_stage_gpu_claim if wait_for_stage_gpu_claim_fn is None else wait_for_stage_gpu_claim_fn
            )
            wait_for_any_gpu_fn = wait_for_any_gpu if wait_for_any_gpu_fn is None else wait_for_any_gpu_fn
            snapshot_fn = gpu_snapshot if snapshot_fn is None else snapshot_fn
        inventory_pinned = dict(pin_pool_fn([0, 1]))
        expected_uuid = request["gpu_uuid"]
        if set(inventory_pinned) != {"0", "1"} or len(set(inventory_pinned.values())) != 2:
            raise PhaseControlError("Verified physical GPU inventory must contain unique GPU 0 and GPU 1 UUIDs")
        matching_indices = [int(index) for index, uuid in inventory_pinned.items() if uuid == expected_uuid]
        if len(matching_indices) != 1:
            raise PhaseControlError("Requested GPU UUID is absent or ambiguous in the verified physical inventory")
        physical_index = matching_indices[0]
        pinned = {str(physical_index): expected_uuid}
        from types import SimpleNamespace

        settings = SimpleNamespace(
            min_free_mib=GPU_ADMISSION_MIN_FREE_MIB,
            max_utilization=GPU_ADMISSION_MAX_UTILIZATION,
            poll_seconds=GPU_ADMISSION_POLL_SECONDS,
            hold_seconds=GPU_ADMISSION_HOLD_SECONDS,
        )
        owner = {
            "phase": phase,
            "pid": pid,
            "starttime": starttime,
            "resource_cli_sha256": command_sha,
        }
        claim, final_gpu = wait_for_stage_gpu_claim_fn(
            [physical_index],
            settings,
            pinned,
            request["claim_root"],
            owner,
            wait_for_any_gpu_fn=wait_for_any_gpu_fn,
            snapshot_fn=snapshot_fn,
        )
        if (
            type(claim.index) is not int
            or claim.index != physical_index
            or type(final_gpu.get("index")) is not int
            or final_gpu.get("index") != physical_index
            or final_gpu.get("uuid") != expected_uuid
            or type(final_gpu.get("memory_free_mib")) is not int
            or final_gpu["memory_free_mib"] < GPU_ADMISSION_MIN_FREE_MIB
            or type(final_gpu.get("utilization_gpu_pct")) is not int
            or not 0 <= final_gpu["utilization_gpu_pct"] <= GPU_ADMISSION_MAX_UTILIZATION
        ):
            if not claim.closed:
                claim.release({**owner, "state": "released_after_adapter_binding_failure"})
            raise PhaseControlError("GPU claim/final sample did not bind the requested physical GPU with required headroom")
        try:
            os.set_inheritable(claim.fd, True)
            if not os.get_inheritable(claim.fd):
                raise PhaseControlError("GPU claim descriptor is not inheritable across exec")
            env.update(
                CUDA_VISIBLE_DEVICES=expected_uuid,
                SPECEMBEDDING_REQUIRE_CUDA="1",
                SPECEMBEDDING_EXPECTED_CUDA_DEVICE="cuda:0",
                SPECEMBEDDING_EXPECTED_CUDA_UUID=expected_uuid,
            )
            gpu_binding = {
                "schema": "a35-gpu-binding-v1",
                "phase": phase,
                "pid": pid,
                "starttime": starttime,
                "resource_cli_sha256": command_sha,
                "physical_index": physical_index,
                "physical_uuid": expected_uuid,
                "logical_device": "cuda:0",
                "min_free_mib": GPU_ADMISSION_MIN_FREE_MIB,
                "max_utilization": GPU_ADMISSION_MAX_UTILIZATION,
                "poll_seconds": GPU_ADMISSION_POLL_SECONDS,
                "hold_seconds": GPU_ADMISSION_HOLD_SECONDS,
                "final_memory_free_mib": final_gpu["memory_free_mib"],
                "final_utilization_gpu_pct": final_gpu["utilization_gpu_pct"],
            }
            _write_json_exclusive(Path(request["guard_output_dir"]) / "gpu_binding.json", gpu_binding)
            admission_end = _marker_value(
                "admission_completed", pid=pid, starttime=starttime, command_sha256=command_sha, monotonic_seconds=clock(),
            )
            _write_marker(marker_paths["admission_completed"], admission_end)
            compute_start = _marker_value(
                "compute_started", pid=pid, starttime=starttime, command_sha256=command_sha, monotonic_seconds=clock(),
            )
            if compute_start["monotonic_seconds"] < admission_end["monotonic_seconds"]:
                raise PhaseControlError("GPU compute marker precedes completed admission")
            _write_marker(marker_paths["compute_started"], compute_start)
            os.chdir(source_root)
            exec_fn(argv[0], argv, env)
            raise PhaseControlError("execvpe returned without replacing the A35 adapter")
        except BaseException as error:
            if not claim.closed:
                claim.release({**owner, "state": "released_after_adapter_exec_failure", "error": repr(error)[:512]})
            raise
    os.chdir(source_root)
    exec_fn(argv[0], argv, env)
    raise PhaseControlError("execvpe returned without replacing the A35 adapter")


def run_a35_resource_phase(
    *,
    phase: str,
    mode: str,
    resource_cli: Sequence[str],
    storage_root: str | os.PathLike[str],
    runtime_root: str | os.PathLike[str],
    source_root: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    guard_output_dir: str | os.PathLike[str],
    deadline_receipt_path: str | os.PathLike[str],
    deadline_seconds: int,
    memory_budget: Mapping[str, Any],
    phase_report_path: str | os.PathLike[str],
    claim_root: str | os.PathLike[str] | None = None,
    gpu_uuid: str | None = None,
    popen_factory: Callable[..., subprocess.Popen[Any]] = subprocess.Popen,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    identity_reader: Callable[[int], int] = _proc_starttime,
    pidfd_open: Callable[[int, int], int] | None = None,
    pidfd_send: Callable[[int, int], None] | None = None,
    cleanup_grace_seconds: float = CLEANUP_GRACE_SECONDS,
    startup_seconds: float = ADAPTER_STARTUP_SECONDS,
    entry_path: str | os.PathLike[str] | None = None,
    memory_runner_path: str | os.PathLike[str] | None = None,
    storage_runner_path: str | os.PathLike[str] | None = None,
    controller_limits: tuple[int, int] | None = (CONTROLLER_AS_LIMIT, CONTROLLER_DATA_LIMIT),
) -> dict[str, Any]:
    """Run one fixed A35 resource CLI behind run_with_storage and memory guard.

    Deadline timing starts at `payload_started` for CPU preparation and at
    `compute_started` for GPU phases; GPU queue time has no finite timeout.
    """
    if phase not in PHASES or mode not in {"cpu", "gpu"}:
        raise PhaseControlError("Unknown A35 phase or admission mode")
    if (phase == "prepare") != (mode == "cpu"):
        raise PhaseControlError("A35 prepare is CPU; measure/full-validation require GPU admission")
    if type(deadline_seconds) is not int or not 1 <= deadline_seconds <= _PHASE_DEADLINE_MAX[phase]:
        raise PhaseControlError(f"{phase} deadline must be an explicit integer in [1, {_PHASE_DEADLINE_MAX[phase]}]")
    budget = _validate_phase_budget(phase, memory_budget)
    if not sys.platform.startswith("linux") or not Path("/proc").is_dir():
        raise PhaseControlError("A35 phase control requires Linux /proc")

    repo_root = Path(__file__).resolve().parents[2]
    entry = _absolute(entry_path or (repo_root / "run_a35_resource_phase.py"), "A35 adapter entry", strict=True)
    memory_runner = _absolute(memory_runner_path or (repo_root / "run_with_memory_budget.py"), "memory runner", strict=True)
    storage_runner = _absolute(storage_runner_path or (repo_root / "run_with_storage.py"), "storage runner", strict=True)
    source = _absolute(source_root, "source root", strict=True)
    storage = _absolute(storage_root, "storage root", strict=True)
    runtime = _absolute(runtime_root, "runtime root")
    config = _absolute(config_path, "config path", strict=True)
    guard_output = _absolute(guard_output_dir, "guard output directory")
    report_path = _absolute(phase_report_path, "phase report path")
    receipt_path = _absolute(deadline_receipt_path, "deadline receipt path")
    _require_file(config, "config")
    if not source.is_dir() or not storage.is_dir():
        raise PhaseControlError("source_root and storage_root must be existing directories")
    if not runtime.is_relative_to(storage):
        raise PhaseControlError("runtime_root must be a descendant of storage_root")
    if guard_output.exists() or guard_output.is_symlink():
        raise PhaseControlError("Refusing to reuse an existing guard output directory")
    try:
        external_root = EXTERNAL_OUTPUT_ROOT.resolve()
        if os.path.commonpath((str(external_root), str(guard_output))) != str(external_root) or guard_output == external_root:
            raise PhaseControlError(f"guard output directory must be a new descendant of {external_root}")
    except ValueError as error:
        raise PhaseControlError("guard output directory must be below /data1") from error
    if report_path.exists() or report_path.is_symlink() or receipt_path.exists() or receipt_path.is_symlink():
        raise PhaseControlError("Refusing to reuse an existing phase report or deadline receipt")
    if phase == "prepare":
        phase_run_root = report_path.parent.parent
        if phase_run_root.exists() or phase_run_root.is_symlink():
            raise PhaseControlError("prepare phase run root must be a fresh, not-yet-created output directory")
    elif not report_path.parent.is_dir():
        raise PhaseControlError("GPU phase report parent must already exist from successful preparation")
    if not receipt_path.parent.is_dir():
        raise PhaseControlError("deadline receipt parent must already exist outside the phase run root")
    command, resource_script = _validate_resource_argv(
        resource_cli,
        phase=phase,
        mode=mode,
        source_root=source,
        config_path=config,
        guard_output_dir=guard_output,
        deadline_seconds=deadline_seconds,
        phase_report_path=report_path,
    )
    if pidfd_open is None or pidfd_send is None:
        default_pidfd_open, default_pidfd_send = _pidfd_api()
        if pidfd_open is None:
            pidfd_open = default_pidfd_open
        if pidfd_send is None:
            pidfd_send = default_pidfd_send
    if not callable(pidfd_open) or not callable(pidfd_send):
        raise PhaseControlError("Atomic pidfd open/signal functions are required")
    if mode == "gpu":
        if claim_root is None or gpu_uuid is None:
            raise PhaseControlError("GPU phases require an explicit shared claim root and physical GPU UUID")
        claim_root_path = _absolute(claim_root, "GPU claim root")
        if not gpu_uuid.startswith("GPU-"):
            raise PhaseControlError("gpu_uuid must be the nvidia physical UUID")
    else:
        if claim_root is not None or gpu_uuid is not None:
            raise PhaseControlError("CPU preparation cannot receive GPU admission inputs")
        claim_root_path = None

    config_sha = _sha256_file(config)
    script_sha = _sha256_file(resource_script)
    marker_dir = guard_output / "phase_markers"
    marker_paths = {
        "payload_started": marker_dir / "payload_started.json",
        "admission_started": marker_dir / "admission_started.json",
        "admission_completed": marker_dir / "admission_completed.json",
        "compute_started": marker_dir / "compute_started.json",
    }
    request_dir = guard_output.parent
    request_dir.mkdir(parents=True, exist_ok=True)
    request_path = request_dir / f".{guard_output.name}.adapter-request.json"
    if request_path.exists() or request_path.is_symlink():
        raise PhaseControlError("Adapter request path already exists")

    # The request is rewritten with the exact wrapped guard argv hash below.
    provisional_request = _make_request(
        phase=phase,
        mode=mode,
        resource_cli=command,
        storage_root=storage,
        runtime_root=runtime,
        source_root=source,
        config_path=config,
        config_sha256=config_sha,
        script_path=resource_script,
        script_sha256=script_sha,
        guard_output_dir=guard_output,
        phase_report_path=report_path,
        deadline_seconds=deadline_seconds,
        command_sha256="0" * 64,
        marker_dir=marker_dir,
        claim_root=claim_root_path,
        gpu_uuid=gpu_uuid,
    )
    memory_runner_command = [
        sys.executable,
        str(memory_runner),
        "--main-as-mib", str(budget["main_as_bytes"] // MIB),
        "--main-data-mib", str(budget["main_data_bytes"] // MIB),
        "--task-rss-stop-mib", str(budget["task_rss_stop_bytes"] // MIB),
        "--min-host-memavailable-mib", str(budget["min_host_available_bytes"] // MIB),
        "--max-owned-children", str(budget["max_owned_children"]),
        "--output-dir", str(guard_output),
    ]
    if budget["worker_data_bytes"] is not None:
        memory_runner_command.extend(["--worker-data-mib", str(budget["worker_data_bytes"] // MIB)])
    adapter_command = [sys.executable, str(entry), "--adapter-request", str(request_path)]
    storage_payload = [
        sys.executable,
        str(storage_runner),
        "--storage-root", str(storage),
        "--runtime-root", str(runtime),
        "--",
        *adapter_command,
    ]
    guard_payload_sha = sha256_json(storage_payload)
    provisional_request["guard_payload_command_sha256"] = guard_payload_sha
    _write_json_exclusive(request_path, provisional_request)
    request_sha256 = _sha256_file(request_path, limit=MAX_JSON_BYTES)
    guard_command = [*memory_runner_command, "--", *storage_payload]

    env = os.environ.copy()
    env["SPECEMBEDDING_CONFIG"] = str(config)
    env["SPECEMBEDDING_STORAGE_ROOT"] = str(storage)
    env["SPECEMBEDDING_DATA_ROOT"] = str(storage)
    env["SPECEMBEDDING_RUNTIME_ROOT"] = str(runtime)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["A35_PHASE_ADAPTER_REQUEST_SHA256"] = request_sha256

    process: subprocess.Popen[Any] | None = None
    pidfd: int | None = None
    supervisor: dict[str, Any] | None = None
    phase_marker: dict[str, Any] | None = None
    admission_start_time: float | None = None
    admission_end_time: float | None = None
    resource_cli_record: dict[str, Any] | None = None
    guard_record: dict[str, Any] | None = None
    guard_terminal: dict[str, Any] | None = None
    completed: float | None = None
    timed_out = False
    failure_reason: str | None = None
    state = "phase_failed"
    launch_time = clock()
    phase_budget_end: float | None = None
    termination_requested = False

    try:
        process = popen_factory(
            guard_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(repo_root),
            env=env,
            shell=False,
            close_fds=True,
        )
        pidfd = pidfd_open(process.pid, 0)
        supervisor_starttime = identity_reader(process.pid)
        if type(supervisor_starttime) is not int or supervisor_starttime <= 0:
            raise PhaseControlError("Cannot verify spawned memory supervisor starttime")
        supervisor = {"pid": int(process.pid), "starttime": supervisor_starttime}
        if controller_limits is not None:
            if (
                not isinstance(controller_limits, tuple)
                or len(controller_limits) != 2
                or any(type(item) is not int for item in controller_limits)
            ):
                raise PhaseControlError("controller_limits must be an integer (AS, DATA) tuple or None")
            _lower_controller_limits(*controller_limits)

        poll_names = ("payload_started", "admission_started", "admission_completed", "compute_started")
        while True:
            now = clock()
            code = process.poll()
            try:
                found = {
                    name: _read_marker(marker_paths[name], name)
                    for name in poll_names
                    if (name == "payload_started" or mode == "gpu")
                }
            except (OSError, PhaseControlError) as error:
                failure_reason = f"invalid phase marker: {error}"
                break
            payload_marker = found.get("payload_started")
            if payload_marker is not None:
                if payload_marker["command_sha256"] != sha256_json(command):
                    failure_reason = "payload_started marker command hash differs from the resource CLI"
                    break
                if mode == "cpu":
                    phase_marker = payload_marker
                    phase_budget_end = float(phase_marker["monotonic_seconds"]) + deadline_seconds
                else:
                    admission = found.get("admission_started")
                    if admission is not None:
                        admission_start_time = float(admission["monotonic_seconds"])
                        if (admission["pid"], admission["starttime"], admission["command_sha256"]) != (
                            payload_marker["pid"], payload_marker["starttime"], payload_marker["command_sha256"],
                        ):
                            failure_reason = "GPU admission marker identity differs from payload_started"
                            break
                    admitted = found.get("admission_completed")
                    if admitted is not None:
                        admission_end_time = float(admitted["monotonic_seconds"])
                        if (admitted["pid"], admitted["starttime"], admitted["command_sha256"]) != (
                            payload_marker["pid"], payload_marker["starttime"], payload_marker["command_sha256"],
                        ):
                            failure_reason = "GPU admission completion identity differs from payload_started"
                            break
                    compute = found.get("compute_started")
                    if compute is not None:
                        if (compute["pid"], compute["starttime"], compute["command_sha256"]) != (
                            payload_marker["pid"], payload_marker["starttime"], payload_marker["command_sha256"],
                        ):
                            failure_reason = "compute_started marker identity differs from payload_started"
                            break
                        if admission_start_time is None or admission_end_time is None:
                            failure_reason = "GPU compute marker lacks complete admission timestamps"
                            break
                        if float(compute["monotonic_seconds"]) < admission_end_time or admission_end_time < admission_start_time:
                            failure_reason = "GPU admission/compute monotonic ordering is invalid"
                            break
                        phase_marker = compute
                        phase_budget_end = float(phase_marker["monotonic_seconds"]) + deadline_seconds

            if code is not None:
                completed = clock()
                if phase_marker is None:
                    failure_reason = "guarded payload exited before a valid compute-start marker"
                elif completed < float(phase_marker["monotonic_seconds"]):
                    failure_reason = "phase completion precedes its compute-start marker"
                elif completed >= (phase_budget_end or math.inf):
                    timed_out = True
                    state = "deadline_exceeded"
                    failure_reason = "resource phase completed at or after its compute deadline"
                break
            if payload_marker is None and now - launch_time >= startup_seconds:
                failure_reason = "adapter did not publish payload_started before startup deadline"
                break
            if mode == "gpu" and payload_marker is not None and admission_start_time is None:
                if now - float(payload_marker["monotonic_seconds"]) >= startup_seconds:
                    failure_reason = "GPU adapter did not begin admission after payload_started"
                    break
            if phase_budget_end is not None and now >= phase_budget_end:
                timed_out = True
                state = "deadline_exceeded"
                failure_reason = "A35 compute deadline expired"
                break
            sleep(0.1)

        if failure_reason is not None and process.poll() is None:
            try:
                _send_owned_sigterm(
                    process,
                    pidfd,
                    supervisor["starttime"],
                    identity_reader=identity_reader,
                    pidfd_send=pidfd_send,
                )
                termination_requested = True
                if _wait_cleanup(process, clock=clock, sleep=sleep, grace_seconds=cleanup_grace_seconds) is None:
                    raise PhaseControlError("memory guard did not exit within the cleanup grace period")
            except (OSError, PhaseControlError, subprocess.TimeoutExpired) as error:
                failure_reason += f"; could not verify pidfd cleanup request: {error}"

        code = process.poll()
        if code is not None:
            try:
                process.wait(timeout=0)
            except subprocess.TimeoutExpired:
                pass
        completed = clock() if completed is None else completed
        guard_record, guard_terminal = _read_terminal_guard(guard_output / "receipt.json")

        if failure_reason is None:
            if code != 0:
                failure_reason = f"memory guard exited with status {code}"
            elif phase_marker is None:
                failure_reason = "phase completed without a valid compute-start marker"
            elif completed < float(phase_marker["monotonic_seconds"]):
                failure_reason = "phase completion precedes its compute-start marker"
            elif completed - float(phase_marker["monotonic_seconds"]) >= deadline_seconds:
                timed_out = True
                state = "deadline_exceeded"
                failure_reason = "observed resource completion was not before the compute deadline"
            elif guard_record is None or guard_terminal is None:
                failure_reason = "memory guard terminal receipt is missing or malformed"

        if failure_reason is None:
            raw_guard = _read_json(guard_output / "receipt.json")
            if (
                raw_guard.get("terminal_state") != "completed"
                or raw_guard.get("payload_exit_code") != 0
                or raw_guard.get("cleanup_verified") is not True
                or raw_guard.get("guards_intact") is not True
                or raw_guard.get("supervisor_pid") != supervisor["pid"]
                or raw_guard.get("command_sha256") != guard_payload_sha
            ):
                failure_reason = "memory guard terminal receipt does not prove clean completion and exact wrapped argv"
            else:
                main_identity = raw_guard.get("main_identity")
                if not isinstance(main_identity, Mapping):
                    failure_reason = "memory guard terminal receipt lacks original payload identity"
                elif (
                    main_identity.get("pid") != phase_marker["pid"]
                    or main_identity.get("starttime") != phase_marker["starttime"]
                ):
                    failure_reason = "marker identity differs from the memory guard's original payload identity"

        if failure_reason is None:
            report = _read_json(report_path)
            report_argv = report.get("payload_command")
            report_hash = report.get("payload_command_sha256")
            guard_context = report.get("guard_context")
            if (
                report.get("phase") != phase
                or report.get("state") != "complete"
                or report.get("phase_deadline_seconds") != deadline_seconds
                or not isinstance(report_argv, list)
                or report_argv != command
                or report_hash != sha256_json(report_argv)
                or not isinstance(guard_context, Mapping)
                or guard_context.get("pid") != phase_marker["pid"]
                or guard_context.get("starttime") != phase_marker["starttime"]
                or report_hash != phase_marker["command_sha256"]
            ):
                failure_reason = "phase report does not bind the completed phase, payload identity, and actual resource argv"
            else:
                resource_cli_record = {
                    "pid": int(guard_context["pid"]),
                    "starttime": int(guard_context["starttime"]),
                    "command_sha256": str(report_hash),
                }
                if _sha256_file(resource_script) != script_sha or _sha256_file(config) != config_sha:
                    failure_reason = "resource source or config changed during the guarded phase"

        if failure_reason is None and mode == "gpu":
            try:
                gpu_binding_path = guard_output / "gpu_binding.json"
                gpu_binding_value = _read_json(gpu_binding_path, limit=4096)
                observed_physical_index = gpu_binding_value.get("physical_index")
                if type(observed_physical_index) is not int or observed_physical_index not in (0, 1):
                    raise PhaseControlError("Guard-owned GPU binding receipt has an invalid physical index")
                binding_record = _verify_gpu_binding_file(
                    gpu_binding_path,
                    phase=phase,
                    pid=phase_marker["pid"],
                    starttime=phase_marker["starttime"],
                    command_sha256=sha256_json(command),
                    physical_index=observed_physical_index,
                    physical_uuid=gpu_uuid,
                )
            except (OSError, PhaseControlError) as error:
                failure_reason = f"invalid guard-owned GPU binding receipt: {error}"
            else:
                if report.get("gpu_binding") != binding_record:
                    failure_reason = "phase report does not bind the guard-owned physical GPU receipt"

        if failure_reason is None and phase_marker is not None and supervisor is not None and guard_record is not None:
            elapsed = completed - float(phase_marker["monotonic_seconds"])
            success_terminal = {
                "terminal_state": "completed",
                "payload_exit_code": 0,
                "cleanup_verified": True,
                "guards_intact": True,
            }
            success = {
                "schema": SCHEMA,
                "phase": phase,
                "state": "completed_before_deadline",
                "supervisor": supervisor,
                "budget_seconds": deadline_seconds,
                "elapsed_monotonic_seconds": elapsed,
                "timed_out": False,
                "completed_before_deadline": True,
                "phase_start_marker": phase_marker,
                "completed_monotonic_seconds": completed,
                "admission_started_monotonic_seconds": admission_start_time,
                "admission_completed_monotonic_seconds": admission_end_time,
                "resource_cli": resource_cli_record,
                "guard_payload_command_sha256": guard_payload_sha,
                "guard_receipt": guard_record,
                "guard_terminal": success_terminal,
            }
            if not 0 <= elapsed < deadline_seconds:
                raise PhaseControlError("resource completion was not strictly before its compute deadline")
            _write_json_exclusive(receipt_path, success)
            return success

        if process.poll() is None:
            failure_reason = failure_reason or "phase controller stopped while its owned supervisor remained live"
        _write_failure_receipt(
            receipt_path,
            phase=phase,
            state=state,
            reason=failure_reason or "A35 phase did not complete",
            timed_out=timed_out,
            supervisor=supervisor,
            budget_seconds=deadline_seconds,
            phase_start_marker=phase_marker,
            completed_monotonic_seconds=completed,
            admission_started_monotonic_seconds=admission_start_time,
            admission_completed_monotonic_seconds=admission_end_time,
            resource_cli=resource_cli_record,
            guard_payload_command_sha256=guard_payload_sha,
            guard_receipt=guard_record,
            guard_terminal=guard_terminal,
        )
        raise PhaseControlError(failure_reason or "A35 resource phase failed")
    except BaseException as error:
        original_error = error
        cleanup_error: BaseException | None = None
        if process is not None and process.poll() is None:
            if pidfd is None:
                try:
                    opener = pidfd_open or getattr(os, "pidfd_open", None)
                    if opener is None:
                        raise PhaseControlError("pidfd_open is unavailable after the guard was started")
                    pidfd = opener(process.pid, 0)
                except BaseException as cleanup_failure:
                    cleanup_error = cleanup_failure
            if pidfd is not None and supervisor is None:
                try:
                    started = identity_reader(process.pid)
                    if type(started) is not int or started <= 0:
                        raise PhaseControlError("cannot recover a valid owned guard starttime")
                    supervisor = {"pid": int(process.pid), "starttime": started}
                except BaseException as cleanup_failure:
                    cleanup_error = cleanup_failure
            if pidfd is not None and supervisor is not None:
                try:
                    if not termination_requested:
                        _send_owned_sigterm(
                            process,
                            pidfd,
                            supervisor["starttime"],
                            identity_reader=identity_reader,
                            pidfd_send=pidfd_send,
                        )
                        termination_requested = True
                    if _wait_cleanup(process, clock=clock, sleep=sleep, grace_seconds=cleanup_grace_seconds) is None:
                        raise PhaseControlError("owned memory guard remained live after cleanup grace")
                except BaseException as cleanup_failure:
                    cleanup_error = cleanup_failure
            elif cleanup_error is None:
                cleanup_error = PhaseControlError(
                    "owned guard is live but no verified pidfd/starttime pair is available for cleanup"
                )

        failure_error: BaseException = original_error
        if not receipt_path.exists() and not receipt_path.is_symlink():
            completed = clock() if completed is None else completed
            guard_record, guard_terminal = _read_terminal_guard(guard_output / "receipt.json")
            reason = str(original_error)
            if cleanup_error is not None:
                reason += f"; owned guard cleanup could not be verified: {cleanup_error}"
            try:
                _write_failure_receipt(
                    receipt_path,
                    phase=phase,
                    state="deadline_exceeded" if timed_out else "phase_failed",
                    reason=reason,
                    timed_out=timed_out,
                    supervisor=supervisor,
                    budget_seconds=deadline_seconds,
                    phase_start_marker=phase_marker,
                    completed_monotonic_seconds=completed,
                    admission_started_monotonic_seconds=admission_start_time,
                    admission_completed_monotonic_seconds=admission_end_time,
                    resource_cli=resource_cli_record,
                    guard_payload_command_sha256=guard_payload_sha,
                    guard_receipt=guard_record,
                    guard_terminal=guard_terminal,
                )
            except OSError as receipt_error:
                reason += f"; failed to preserve a failure receipt: {receipt_error}"
            failure_error = PhaseControlError(reason)
        elif cleanup_error is not None:
            failure_error = PhaseControlError(
                f"{original_error}; owned guard cleanup could not be verified: {cleanup_error}"
            )
        if failure_error is original_error:
            raise
        raise failure_error from original_error
    finally:
        if pidfd is not None:
            try:
                os.close(pidfd)
            except OSError:
                pass


def controller_request_from_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a bounded explicit control request for the thin top-level CLI."""
    request_path = _absolute(path, "control request", strict=True)
    request = _read_json(request_path)
    expected = {
        "phase", "mode", "resource_cli", "storage_root", "runtime_root", "source_root", "config_path",
        "guard_output_dir", "deadline_receipt_path", "deadline_seconds", "memory_budget", "phase_report_path",
        "claim_root", "gpu_uuid",
    }
    if set(request) != expected:
        raise PhaseControlError("Control request fields do not match the A35 phase controller contract")
    return request


__all__ = [
    "PhaseControlError",
    "SCHEMA",
    "controller_request_from_json",
    "run_a35_resource_phase",
    "run_adapter_request",
    "sha256_json",
]
