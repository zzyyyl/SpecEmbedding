"""Guarded, resource-only validation for the A35 CE-conditioned GINE recipe.

This module deliberately owns no formal training or model-selection workflow.
Each expensive operation is a separate child of ``run_with_memory_budget.py``;
the caller seals the resulting process-boundary receipt after that child exits.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import resource
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

MIB = 1024 * 1024
GIB = 1024 * MIB
TIB = 1024 * GIB
AF_UNIX_PATH_MAX_BYTES = 108
MP_RESOURCE_SHARER_SUFFIX_BYTES = len(b"/pymp-") + 8 + len(b"/listener-") + 8
SCHEMA = "a35-ce-resource-probe-v1"
GPU_BINDING_SCHEMA = "a35-gpu-binding-v1"
GPU_ADMISSION_MIN_FREE_MIB = 24_000
GPU_ADMISSION_MAX_UTILIZATION = 100
GPU_ADMISSION_POLL_SECONDS = 30
GPU_ADMISSION_HOLD_SECONDS = 120
GPU_PHYSICAL_INDICES = (0, 1)
CUDA_MEMORY_REPORT_SCHEMA = "a35-cuda-memory-report-v1"
CANONICAL_STEP_TIMING_SCOPE = (
    "Two already-fetched natural batch128 optimizer steps; excludes DataLoader fetch and is not a complete epoch."
)
RESOURCE_TIMING_SCOPES = {
    "train_scan": "Full natural training-query DataLoader traversal and sampler/shape verification, including fetch.",
    "canonical_step_1": CANONICAL_STEP_TIMING_SCOPE,
    "canonical_step_2": CANONICAL_STEP_TIMING_SCOPE,
    "synthetic_pressure": "Representative maximum-shape archive load, pressure step, and CUDA synchronization.",
    "save_reload": "Resource-only model state save, strict reload verification, and CUDA synchronization.",
}
MEASURE_RESOURCE_TIMING_KEYS = (
    "train_scan", "canonical_step_1", "canonical_step_2", "synthetic_pressure", "save_reload",
)
PHASES = ("prepare", "measure", "full-validation")
EXPECTED_RAW_COUNTS = {"train": 194119, "val": 19429, "test": 17556}
EXPECTED_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]
EXPECTED_ELIGIBLE_COUNTS = {"train": 194119, "val": 19423}
A35_PARAMS_R2_SHA256 = "f5b479480b4cd6b0b0379ffa2258c54c3fadb3be18bb07777eb8ae58bf0e4fb1"
A12_PARENT_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
A12_PARENT_SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"
A12_FINAL_DECISION_SHA256 = "d1b0b1107dbb1dba9e2aaf766923f536b8e852addd2baca17f4439907add08dc"
A12_AUDIT_RECEIPT_SHA256 = "c6c5f8fcec134060328f8790ce7af912c613143d184731348607a37159b0fb6c"
A12_VERIFICATION_SHA256 = "4d86529e528cc2710813d61b5c281e73462432b45291bae0e5b67620e8975e8b"
CE_SETTINGS = {
    "schema": "msalign_v2_ce_only_v1",
    "collision_energy_dim": 64,
    "collision_energy_encoding": "sinusoidal",
    "collision_energy_input": "raw_reported_float32",
    "collision_energy_scale_divisor": 100.0,
    "collision_energy_unknown_policy": "learned",
    "collision_energy_unknown_std": 0.02,
    "initialization_seed": 3500042,
}
LOADER_PROTOCOL = {
    "batch_size": 128,
    "num_workers": 4,
    "prefetch_factor": 2,
    "pin_memory": False,
    "persistent_workers": False,
    "drop_last": False,
    "train_graph_cache_size": 10000,
    "negative_graph_cache_size": 10000,
    "candidate_pool_cache_size": 128,
    "negative_count": 16,
    "token_width": 100,
}
A12_ALIGN_RECIPE = {
    "metric_for_best": "validation_top1_then_mrr",
    "batching": "mass_blocks",
    "mass_block_size": 32,
    "batch_size": 128,
    "epochs_stage1": 50,
    "epochs_stage2": 100,
    "graph_cache_size": 10000,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "patience": 5,
    "num_workers": 4,
    "candidate_supervision": {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    },
}
A12_AUGMENTATION_RECIPE = {
    "prob": 0.5,
    "removal_max": 0.2,
    "removal_intensity": 0.3,
    "rate_intensity": 0.15,
    "node_drop_rate": 0.1,
    "edge_mask_rate": 0.1,
    "edge_mask_mode": "independent_rows",
}
A12_RETRIEVAL_RECIPE = {
    "spectrum_controls": {
        "permutation_seed": 42,
        "constant_mz": [100.0, 50.0],
        "constant_intensity": [2.0, 1.0],
    },
    "mol_batch_size": 1024,
    "spec_batch_size": 128,
    "num_workers": 4,
    "top_k": [1, 5, 10, 20],
}


class ProbeError(RuntimeError):
    """An invalid binding, guard, or resource-only acceptance condition."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProbeError(message)


def sha256_file(path: str | Path, *, chunk_size: int = 4 * MIB) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def json_file_record(path: str | Path) -> dict[str, Any]:
    supplied = Path(path).expanduser()
    require(not supplied.is_symlink(), f"Expected a non-symlink input file: {supplied}")
    resolved = supplied.resolve(strict=True)
    require(resolved.is_file(), f"Expected regular input file: {resolved}")
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}


def directory_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve(strict=True)
    require(resolved.is_dir() and not resolved.is_symlink(), f"Expected input directory: {resolved}")
    return {"path": str(resolved)}


def phase_budget(phase: str) -> dict[str, int | None]:
    """Exact user-authorized budget profile, in bytes, for the outer guard."""
    require(phase in PHASES, f"Unknown heavy phase: {phase}")
    if phase == "prepare":
        return {
            "main_as_bytes": 16 * GIB,
            "main_data_bytes": 8 * GIB,
            "task_rss_stop_bytes": 48 * GIB,
            "min_host_available_bytes": 321 * GIB,
            "max_owned_children": 4,
            "worker_data_bytes": 8 * GIB,
        }
    return {
        "main_as_bytes": 64 * TIB,
        "main_data_bytes": 32 * GIB,
        "task_rss_stop_bytes": 48 * GIB,
        "min_host_available_bytes": 321 * GIB,
        "max_owned_children": 4,
        "worker_data_bytes": 8 * GIB,
    }


def budget_from_guard_receipt(receipt: Mapping[str, Any]) -> dict[str, int | None]:
    raw = receipt.get("budget")
    require(isinstance(raw, Mapping), "Guard receipt lacks its exact budget binding")
    required = (
        "main_as_bytes", "main_data_bytes", "task_rss_stop_bytes", "min_host_available_bytes",
        "max_owned_children", "worker_data_bytes",
    )
    require(set(raw) == set(required), "Guard receipt budget fields do not match task_memory_budget schema")
    return {key: raw[key] for key in required}


def validate_guard_context(
    phase: str,
    *,
    environ: Mapping[str, str] | None = None,
    getrlimit: Callable[[int], tuple[int, int]] = resource.getrlimit,
    pid: int | None = None,
    identity_reader: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    """Fail closed unless this exact process has the expected active guard."""
    env = os.environ if environ is None else environ
    expected = phase_budget(phase)
    from SpecEmbedding.utils import task_memory_budget as guard

    require(env.get(guard.PROTOCOL_ENV), "Missing active process memory-budget protocol")
    main_pid = int(env.get(guard.MAIN_PID_ENV, "-1"))
    main_starttime = int(env.get(guard.MAIN_STARTTIME_ENV, "-1"))
    main_sid = int(env.get(guard.MAIN_SID_ENV, "-1"))
    actual_pid = os.getpid() if pid is None else pid
    require(main_pid == actual_pid, "Memory-budget main PID is not this phase process")
    if identity_reader is None:
        identity_reader = guard.LinuxProcReader().read_identity
    identity = identity_reader(actual_pid)
    require(identity.starttime == main_starttime and identity.sid == main_sid,
            "Memory-budget PID/starttime/session binding changed")
    require(identity.sid == actual_pid, "Guarded phase must run in its own process session")
    register_fd = int(env.get(guard.REGISTER_FD_ENV, "-1"))
    require(register_fd >= 0, "Guarded phase has no worker-registration channel")
    os.fstat(register_fd)
    actual_as = getrlimit(resource.RLIMIT_AS)
    actual_data = getrlimit(resource.RLIMIT_DATA)
    require(actual_as == (expected["main_as_bytes"], expected["main_as_bytes"]),
            "Current RLIMIT_AS differs from the registered phase budget")
    require(actual_data == (expected["main_data_bytes"], expected["main_data_bytes"]),
            "Current RLIMIT_DATA differs from the registered phase budget")
    require(int(env.get(guard.MAIN_AS_ENV, "-1")) == expected["main_as_bytes"],
            "Guard MAIN_AS binding differs from the registered phase budget")
    require(int(env.get(guard.MAIN_DATA_ENV, "-1")) == expected["main_data_bytes"],
            "Guard MAIN_DATA binding differs from the registered phase budget")
    require(int(env.get(guard.WORKER_DATA_ENV, "-1")) == expected["worker_data_bytes"],
            "Guard worker DATA binding differs from the registered phase budget")
    return {
        "phase": phase,
        "pid": actual_pid,
        "starttime": identity.starttime,
        "session_id": identity.sid,
        "register_fd_open": True,
        "rlimit_as": list(actual_as),
        "rlimit_data": list(actual_data),
        "budget": expected,
    }


@contextmanager
def bounded_deadline(seconds: int, *, maximum_seconds: int, phase: str):
    """Apply a cooperative SIGALRM deadline inside the phase process.

    This cannot bound interpreter shutdown if DataLoader cleanup blocks. The
    external identity-bound task supervisor must enforce the hard deadline and
    clean only this payload's registered children before a phase can be sealed.
    """
    require(type(seconds) is int and 1 <= seconds <= maximum_seconds,
            f"{phase} deadline must be an explicit integer between 1 and {maximum_seconds} seconds")
    require(hasattr(signal, "setitimer") and hasattr(signal, "ITIMER_REAL"),
            "This platform cannot enforce the requested phase deadline")

    class PhaseDeadlineExceeded(TimeoutError):
        pass

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def alarm(_signum, _frame):
        raise PhaseDeadlineExceeded(f"{phase} phase deadline of {seconds}s expired")

    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    require(not target.exists() and not target.is_symlink(), f"Refusing to overwrite {target}")
    encoded = (json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    with target.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    return json_file_record(target)


def write_progress(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Replace a small phase-progress receipt; never store epoch metrics or batches."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    require(not target.is_symlink(), f"Progress path cannot be a symlink: {target}")
    temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    require(not temp.exists() and not temp.is_symlink(), f"Progress temp path already exists: {temp}")
    encoded = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    with temp.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, target)


def _write_measure_progress(
    path: Path,
    resource_stage: str,
    *,
    completed_queries: int = 0,
    expected_queries: int = EXPECTED_ELIGIBLE_COUNTS["train"],
    batches_scanned: int = 0,
    resource_stage_timings: Mapping[str, Any] | None = None,
) -> None:
    payload = {
        "phase": "measure",
        "state": "running",
        "resource_stage": resource_stage,
        "completed_queries": completed_queries,
        "expected_queries": expected_queries,
        "batches_scanned": batches_scanned,
    }
    if resource_stage_timings is not None:
        payload["resource_stage_timings"] = dict(resource_stage_timings)
        payload["resource_timing_scopes"] = dict(RESOURCE_TIMING_SCOPES)
    write_progress(path, payload)


def _reset_cuda_peak_memory_tracking(torch: Any, device: Any) -> None:
    """Reset PyTorch allocator peaks only after explicitly selecting the phase device."""
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)


def _cuda_memory_report(torch: Any, device: Any) -> dict[str, Any]:
    """Capture process allocator peaks and one device-wide point-in-time sample."""
    torch.cuda.synchronize(device)
    allocated_current = int(torch.cuda.memory_allocated(device))
    allocated_peak = int(torch.cuda.max_memory_allocated(device))
    reserved_current = int(torch.cuda.memory_reserved(device))
    reserved_peak = int(torch.cuda.max_memory_reserved(device))
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    free_bytes = int(free_bytes)
    total_bytes = int(total_bytes)
    report = {
        "schema": CUDA_MEMORY_REPORT_SCHEMA,
        "torch_allocator": {
            "allocated_current_bytes": allocated_current,
            "allocated_peak_bytes": allocated_peak,
            "reserved_current_bytes": reserved_current,
            "reserved_peak_bytes": reserved_peak,
            "scope": "current_process_since_phase_start_peak_reset",
        },
        "device_sample": {
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
            "used_bytes": total_bytes - free_bytes,
            "sampled_at_monotonic_seconds": time.monotonic(),
            "scope": "point_in_time_device_wide_after_phase_end_synchronization",
        },
        "interpretation": {
            "torch_allocator_is_current_process": True,
            "peak_stats_reset_immediately_after_set_device": True,
            "device_sample_is_phase_peak": False,
            "device_sample_may_include_other_processes": True,
            "device_sample_includes_non_torch_allocations": True,
        },
    }
    require(_valid_cuda_memory_report(report), "CUDA memory APIs returned an inconsistent resource sample")
    return report


def _valid_cuda_memory_report(report: Any) -> bool:
    if not isinstance(report, Mapping) or set(report) != {
        "schema", "torch_allocator", "device_sample", "interpretation",
    } or report.get("schema") != CUDA_MEMORY_REPORT_SCHEMA:
        return False
    allocator = report.get("torch_allocator")
    sample = report.get("device_sample")
    interpretation = report.get("interpretation")
    if not isinstance(allocator, Mapping) or set(allocator) != {
        "allocated_current_bytes", "allocated_peak_bytes", "reserved_current_bytes",
        "reserved_peak_bytes", "scope",
    }:
        return False
    if not isinstance(sample, Mapping) or set(sample) != {
        "free_bytes", "total_bytes", "used_bytes", "sampled_at_monotonic_seconds", "scope",
    }:
        return False
    expected_interpretation = {
        "torch_allocator_is_current_process": True,
        "peak_stats_reset_immediately_after_set_device": True,
        "device_sample_is_phase_peak": False,
        "device_sample_may_include_other_processes": True,
        "device_sample_includes_non_torch_allocations": True,
    }
    if not isinstance(interpretation, Mapping) or dict(interpretation) != expected_interpretation:
        return False
    if allocator.get("scope") != "current_process_since_phase_start_peak_reset":
        return False
    if sample.get("scope") != "point_in_time_device_wide_after_phase_end_synchronization":
        return False
    allocator_fields = (
        "allocated_current_bytes", "allocated_peak_bytes", "reserved_current_bytes", "reserved_peak_bytes",
    )
    if any(type(allocator.get(key)) is not int or allocator[key] < 0 for key in allocator_fields):
        return False
    if (allocator["allocated_current_bytes"] > allocator["reserved_current_bytes"]
            or allocator["allocated_peak_bytes"] > allocator["reserved_peak_bytes"]
            or allocator["allocated_current_bytes"] > allocator["allocated_peak_bytes"]
            or allocator["reserved_current_bytes"] > allocator["reserved_peak_bytes"]):
        return False
    if any(type(sample.get(key)) is not int or sample[key] < 0
           for key in ("free_bytes", "total_bytes", "used_bytes")):
        return False
    sampled_at = sample.get("sampled_at_monotonic_seconds")
    if (type(sampled_at) not in (int, float) or not math.isfinite(float(sampled_at)) or sampled_at < 0
            or sample["total_bytes"] <= 0 or sample["free_bytes"] > sample["total_bytes"]
            or sample["used_bytes"] != sample["total_bytes"] - sample["free_bytes"]
            or sample["used_bytes"] < allocator["allocated_current_bytes"]
            or allocator["reserved_peak_bytes"] > sample["total_bytes"]):
        return False
    return True


def _valid_resource_stage_timings(value: Any, scopes: Any) -> bool:
    if (not isinstance(value, Mapping) or set(value) != set(MEASURE_RESOURCE_TIMING_KEYS)
            or not isinstance(scopes, Mapping) or dict(scopes) != RESOURCE_TIMING_SCOPES):
        return False
    records = []
    for key in MEASURE_RESOURCE_TIMING_KEYS:
        record = value.get(key)
        if not isinstance(record, Mapping) or set(record) != {
            "state", "started_monotonic_seconds", "completed_monotonic_seconds", "elapsed_seconds", "scope",
        } or record.get("state") != "complete" or record.get("scope") != RESOURCE_TIMING_SCOPES[key]:
            return False
        started = record.get("started_monotonic_seconds")
        completed = record.get("completed_monotonic_seconds")
        elapsed = record.get("elapsed_seconds")
        if any(type(item) not in (int, float) or not math.isfinite(float(item))
               for item in (started, completed, elapsed)):
            return False
        if started < 0 or completed < started or elapsed < 0:
            return False
        if not math.isclose(float(elapsed), float(completed) - float(started), rel_tol=1e-9, abs_tol=1e-6):
            return False
        records.append((float(started), float(completed)))
    return all(left[1] <= right[0] for left, right in zip(records, records[1:]))


def _valid_elapsed_seconds(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and value > 0


def _validate_gpu_binding_receipt(
    guard_output_dir: str | Path,
    *,
    phase: str,
    guard_context: Mapping[str, Any],
    payload_command_sha256: str,
    device: str,
    expected_uuid: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    supplied_dir = Path(guard_output_dir).expanduser()
    require(not supplied_dir.is_symlink(), "A35 GPU guard directory cannot be a symlink")
    guard_dir = supplied_dir.resolve(strict=True)
    require(guard_dir.is_dir(), "A35 GPU guard path is not a directory")
    receipt_path = guard_dir / "gpu_binding.json"
    require(not receipt_path.is_symlink() and receipt_path.is_file(),
            "A35 GPU binding receipt is missing or is a symlink")
    record = json_file_record(receipt_path)
    value = _read_json_object(receipt_path, "A35 guard-owned GPU binding receipt")
    required = {
        "schema", "phase", "pid", "starttime", "resource_cli_sha256", "physical_index",
        "physical_uuid", "logical_device", "min_free_mib", "max_utilization", "poll_seconds",
        "hold_seconds", "final_memory_free_mib", "final_utilization_gpu_pct",
    }
    require(set(value) == required, "A35 GPU binding receipt fields do not match its schema")
    physical_index = value.get("physical_index")
    physical_uuid = value.get("physical_uuid")
    require(
        value.get("schema") == GPU_BINDING_SCHEMA
        and value.get("phase") == phase
        and type(value.get("pid")) is int and value["pid"] == guard_context.get("pid")
        and type(value.get("starttime")) is int and value["starttime"] == guard_context.get("starttime")
        and value.get("resource_cli_sha256") == payload_command_sha256
        and type(physical_index) is int and physical_index in GPU_PHYSICAL_INDICES
        and isinstance(physical_uuid, str) and physical_uuid.startswith("GPU-")
        and (expected_uuid is None or physical_uuid == expected_uuid)
        and value.get("logical_device") == device == "cuda:0"
        and type(value.get("min_free_mib")) is int
        and value["min_free_mib"] == GPU_ADMISSION_MIN_FREE_MIB
        and type(value.get("max_utilization")) is int
        and value["max_utilization"] == GPU_ADMISSION_MAX_UTILIZATION
        and type(value.get("poll_seconds")) is int
        and value["poll_seconds"] == GPU_ADMISSION_POLL_SECONDS
        and type(value.get("hold_seconds")) is int
        and value["hold_seconds"] == GPU_ADMISSION_HOLD_SECONDS
        and type(value.get("final_memory_free_mib")) is int
        and value["final_memory_free_mib"] >= GPU_ADMISSION_MIN_FREE_MIB
        and type(value.get("final_utilization_gpu_pct")) is int
        and 0 <= value["final_utilization_gpu_pct"] <= GPU_ADMISSION_MAX_UTILIZATION,
        "A35 GPU binding receipt does not match the guarded CLI, physical UUID, cuda:0, or admission threshold",
    )
    return value, record


def _verify_stage_gpu_binding(stage: Mapping[str, Any], phase: str) -> dict[str, Any]:
    context = stage.get("guard_context")
    require(isinstance(context, Mapping), f"A35 {phase} stage lacks its guarded process identity")
    device = stage.get("device")
    value, record = _validate_gpu_binding_receipt(
        stage.get("guard_output_dir", ""),
        phase=phase,
        guard_context=context,
        payload_command_sha256=str(stage.get("payload_command_sha256", "")),
        device=str(device),
    )
    require(stage.get("gpu_binding") == record,
            f"A35 {phase} stage report does not bind its guard-owned GPU receipt")
    return value


def _resource_cli_identity() -> tuple[list[str], str]:
    command = [sys.executable, sys.argv[0], *sys.argv[1:]]
    return command, sha256_json(command)


def exclusive_output_root(path: str | Path, *, external_root: str | Path = "/data1") -> Path:
    root = Path(path).expanduser()
    require(root.is_absolute(), "A35 output root must be an absolute path")
    root = root.resolve()
    external = Path(external_root).resolve()
    require(root != external and root.is_relative_to(external),
            f"A35 output root must be a new descendant of external storage {external}")
    require(not root.exists() and not root.is_symlink(), f"A35 output root already exists: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    return root


def require_new_phase_file(path: str | Path) -> Path:
    target = Path(path)
    require(not target.exists() and not target.is_symlink(), f"Phase output already exists: {target}")
    return target


def _walk_file_records(value: Any):
    if isinstance(value, Mapping):
        path, digest = value.get("path"), value.get("sha256")
        if isinstance(path, str) and isinstance(digest, str) and len(digest) == 64:
            yield str(Path(path).expanduser().resolve()), digest
        for child in value.values():
            yield from _walk_file_records(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_file_records(child)


def validate_preflight_file_bindings(preflight: Mapping[str, Any], required: Mapping[str, str]) -> dict[str, Any]:
    observed = set(_walk_file_records(preflight))
    missing = sorted((str(Path(path).resolve()), digest) for path, digest in required.items()
                     if (str(Path(path).resolve()), digest) not in observed)
    require(not missing, f"Official run preflight does not bind required A35 inputs: {missing[:8]!r}")
    return {"required_binding_count": len(required), "matched_binding_count": len(required)}


def _find_unique_mapping(value: Any, key: str) -> Mapping[str, Any]:
    matches = []

    def visit(item):
        if isinstance(item, Mapping):
            if key in item and isinstance(item[key], Mapping):
                matches.append(item[key])
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    require(len(matches) == 1, f"Preflight must contain exactly one {key!r} mapping")
    return matches[0]


def _all_file_bindings(bindings: Mapping[str, Any]) -> dict[str, str]:
    records: dict[str, str] = {}
    for path, digest in _walk_file_records(bindings.get("files", {})):
        previous = records.get(path)
        require(previous in (None, digest), f"Conflicting SHA bindings for {path}")
        records[path] = digest
    return records


def verify_bound_files(bindings: Mapping[str, Any], *, exclude: set[str] | None = None) -> None:
    excluded = exclude or set()
    for path, digest in _all_file_bindings(bindings).items():
        if path in excluded:
            continue
        require(Path(path).is_file() and sha256_file(path) == digest,
                f"A35 bound input changed after prepare: {path}")


def _external_runtime_tmpdir() -> Path:
    storage_value = os.environ.get("SPECEMBEDDING_STORAGE_ROOT")
    runtime_value = os.environ.get("SPECEMBEDDING_RUNTIME_ROOT")
    require(bool(storage_value and runtime_value),
            "A35 GPU phases require run_with_storage.py and a dedicated external runtime root")
    from SpecEmbedding.utils.storage import external_storage_root, storage_environment

    storage_root = external_storage_root(storage_value)
    expected = storage_environment(storage_root, Path(runtime_value))
    mismatched = [name for name, value in expected.items() if os.environ.get(name) != value]
    require(not mismatched,
            f"A35 GPU phase storage environment differs from run_with_storage.py: {mismatched}")
    runtime_root = Path(expected["SPECEMBEDDING_RUNTIME_ROOT"]).resolve(strict=True)
    tmpdir = Path(expected["TMPDIR"]).resolve(strict=True)
    require(runtime_root.is_dir() and runtime_root.is_relative_to(storage_root)
            and runtime_root != storage_root and tmpdir.is_dir() and tmpdir.is_relative_to(runtime_root),
            "A35 GPU phase TMPDIR is not an existing child of its dedicated external runtime root")
    tmpdir_bytes = len(os.fsencode(str(tmpdir)))
    socket_path_bytes = tmpdir_bytes + MP_RESOURCE_SHARER_SUFFIX_BYTES
    require(socket_path_bytes < AF_UNIX_PATH_MAX_BYTES,
            "A35 GPU phase TMPDIR exceeds the Linux AF_UNIX resource-sharer path budget: "
            f"tmpdir={tmpdir_bytes} bytes, maximum socket={socket_path_bytes} bytes, "
            f"sun_path={AF_UNIX_PATH_MAX_BYTES} bytes; use a shorter external runtime root")
    return tmpdir


def _configure_runtime_dirs(run_root: Path, phase: str) -> None:
    external_tmpdir = _external_runtime_tmpdir() if phase in ("measure", "full-validation") else None
    runtime = run_root / "runtime" / phase
    runtime.mkdir(parents=True, exist_ok=False)
    for name, suffix in (
        ("TMPDIR", "tmp"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"),
        ("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib"),
    ):
        path = external_tmpdir if name == "TMPDIR" and external_tmpdir is not None else runtime / suffix
        if path != external_tmpdir:
            path.mkdir()
        os.environ[name] = str(path)
    import tempfile

    tempfile.tempdir = None
    effective_tmpdir = Path(tempfile.gettempdir()).resolve(strict=True)
    configured_tmpdir = Path(os.environ["TMPDIR"]).resolve(strict=True)
    require(effective_tmpdir == configured_tmpdir,
            "A35 runtime TMPDIR differs from Python's effective tempfile directory")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _new_guard_resource_workspace(guard_output_dir: str | Path) -> Path:
    guard_dir = Path(guard_output_dir).expanduser().resolve(strict=True)
    require(guard_dir.is_dir(), "A35 GPU guard output must be an existing directory")
    workspace = guard_dir / "resource_workspace"
    require(not workspace.exists() and not workspace.is_symlink(),
            f"A35 guard resource workspace already exists: {workspace}")
    workspace.mkdir(mode=0o700)
    return workspace


def _assert_json_equal_file(path: str | Path, expected: Mapping[str, Any], name: str) -> dict[str, Any]:
    file_path = Path(path).expanduser().resolve(strict=True)
    observed = json.loads(file_path.read_text(encoding="utf-8"))
    require(observed == dict(expected), f"{name} contents differ from freshly validated source")
    return json_file_record(file_path)


def _scan_graph_store_shape(store, *, progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Scan validated graph-cache pointer arrays in bounded chunks."""
    import numpy as np

    root = Path(store.root).resolve()
    manifest = store.manifest
    count = len(store)
    require(type(count) is int and count > 0, "Graph shape source is empty")
    for name in ("node_ptr", "edge_ptr"):
        entry = manifest["files"][name]
        require(entry["filename"] == f"{name}.bin" and entry["shape"] == [count + 1],
                f"Graph shape source has invalid {name} dimensions")
    node_ptr = np.memmap(root / "node_ptr.bin", mode="r", dtype="<i8", shape=(count + 1,))
    edge_ptr = np.memmap(root / "edge_ptr.bin", mode="r", dtype="<i8", shape=(count + 1,))
    require(int(node_ptr[0]) == 0 and int(edge_ptr[0]) == 0
            and int(node_ptr[-1]) == manifest["files"]["x"]["shape"][0]
            and int(edge_ptr[-1]) == manifest["files"]["edge_index"]["shape"][0],
            "Graph shape pointers do not cover their validated payloads")
    max_nodes, max_node_index = -1, -1
    max_edges, max_edge_index = -1, -1
    chunk_size = 1_000_000
    seen = 0
    for start in range(0, count, chunk_size):
        stop = min(count, start + chunk_size)
        nodes = np.diff(node_ptr[start:stop + 1])
        edges = np.diff(edge_ptr[start:stop + 1])
        require((nodes > 0).all() and (edges >= 0).all(), "Graph shape pointers contain invalid spans")
        ni, ei = int(nodes.argmax()), int(edges.argmax())
        if int(nodes[ni]) > max_nodes:
            max_nodes, max_node_index = int(nodes[ni]), start + ni
        if int(edges[ei]) > max_edges:
            max_edges, max_edge_index = int(edges[ei]), start + ei
        seen = stop
        if progress is not None:
            progress(seen, count)
    del node_ptr, edge_ptr
    require(seen == count and max_node_index >= 0 and max_edge_index >= 0,
            "Graph shape scan did not cover the complete cache")
    return {
        "state": "complete_full_graph_shape_scan",
        "molecules": count,
        "scanned_molecules": seen,
        "max_nodes": max_nodes,
        "max_nodes_molecule_index": max_node_index,
        "max_edges": max_edges,
        "max_edges_molecule_index": max_edge_index,
        "pointer_scan_chunk_size": chunk_size,
        "node_pointer_sha256": manifest["files"]["node_ptr"]["sha256"],
        "edge_pointer_sha256": manifest["files"]["edge_ptr"]["sha256"],
        "graph_cache_manifest_sha256": sha256_file(root / "manifest.json"),
        "graph_cache_audit_sha256": sha256_file(root / "audit.json"),
    }


def _serialize_max_shape_graphs(path: Path, node_graph, edge_graph) -> dict[str, Any]:
    import numpy as np

    with path.open("xb") as handle:
        np.savez(
            handle,
            node_x=node_graph.x.detach().cpu().numpy(),
            node_edge_index=node_graph.edge_index.detach().cpu().numpy(),
            node_edge_attr=node_graph.edge_attr.detach().cpu().numpy(),
            node_graph_size_features=node_graph.graph_size_features.detach().cpu().numpy(),
            edge_x=edge_graph.x.detach().cpu().numpy(),
            edge_edge_index=edge_graph.edge_index.detach().cpu().numpy(),
            edge_edge_attr=edge_graph.edge_attr.detach().cpu().numpy(),
            edge_graph_size_features=edge_graph.graph_size_features.detach().cpu().numpy(),
        )
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "format": "npz_allow_pickle_false",
        "node_graph": {"nodes": int(node_graph.x.shape[0]), "edges": int(node_graph.edge_index.shape[1])},
        "edge_graph": {"nodes": int(edge_graph.x.shape[0]), "edges": int(edge_graph.edge_index.shape[1])},
    }


def _shape_union(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    node_source = left if left["max_nodes"] >= right["max_nodes"] else right
    edge_source = left if left["max_edges"] >= right["max_edges"] else right
    return {
        "sources": [left, right],
        "max_nodes": node_source["max_nodes"],
        "max_nodes_source": node_source["source_name"],
        "max_nodes_molecule_index": node_source["max_nodes_molecule_index"],
        "max_edges": edge_source["max_edges"],
        "max_edges_source": edge_source["source_name"],
        "max_edges_molecule_index": edge_source["max_edges_molecule_index"],
        "coverage": "complete training candidate graph cache plus complete validation graph cache",
    }


def _conditions_files(
    root: Path, train_provenance: Mapping[str, Any], val_provenance: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    from SpecEmbedding.utils.spectrum_condition_metadata import condition_metadata_files

    root = root.resolve()
    require(
        train_provenance.get("directory") == str(root)
        and val_provenance.get("directory") == str(root),
        "Loaded condition provenance directory differs from the resource cache root",
    )
    return condition_metadata_files({
        "train": dict(train_provenance), "val": dict(val_provenance),
    }) | {
        "spectrum_condition_manifest": json_file_record(root / "manifest.json"),
        "spectrum_condition_audit": json_file_record(root / "audit.json"),
        "spectrum_condition_train_payload": json_file_record(root / "train.json"),
        "spectrum_condition_val_payload": json_file_record(root / "val.json"),
    }


def _config_values(config_path: Path):
    require(sha256_file(config_path) == A35_PARAMS_R2_SHA256,
            "A35 resource probe accepts only the reviewed external params_r2.yaml")
    from SpecEmbedding.config import load_config

    config = load_config(config_path)
    fulltrain = config.fulltrain.v15
    counts = config.fulltrain.expected_counts.to_dict()
    exclusions = list(config.fulltrain.exclude_val_query_indices)
    tokenizer_config = config.data.tokenizer.to_dict()
    require(counts == EXPECTED_RAW_COUNTS, "A35 requires the registered full MassSpecGym-v1.5 raw split counts")
    require(exclusions == EXPECTED_EXCLUSIONS, "A35 validation exclusions differ from the registered full split")
    require(tokenizer_config.get("max_len") == 100, "A35 requires the formal 100-token input width")
    settings = config.ce_only_spectrum_conditioning_encoder.to_dict()
    from SpecEmbedding.models_spectrum_conditioning import validate_spectrum_conditioning

    validate_spectrum_conditioning(settings)
    require(settings == CE_SETTINGS, "A35 CE settings differ from the pinned CE-only schema")
    return config, fulltrain, counts, exclusions, tokenizer_config, settings


def _profile_paths(run_root: Path) -> dict[str, Path]:
    return {
        "phases": run_root / "phases",
        "artifacts": run_root / "artifacts",
        "progress": run_root / "progress",
    }


def _stage_file(run_root: Path, phase: str) -> Path:
    return run_root / "phases" / f"{phase}.json"


def _stage_binding_file(run_root: Path, phase: str) -> Path:
    return run_root / "phases" / f"{phase}.guard_binding.json"


def _read_json_object(path: str | Path, name: str) -> dict[str, Any]:
    supplied = Path(path).expanduser()
    require(not supplied.is_symlink(), f"{name} cannot be a symlink: {supplied}")
    target = supplied.resolve(strict=True)
    require(target.is_file(), f"Missing {name}: {target}")
    payload = json.loads(target.read_text(encoding="utf-8"))
    require(isinstance(payload, dict), f"{name} must contain a JSON object")
    return payload


def _input_bindings(files: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for name, record in files.items():
        require(isinstance(record, Mapping) and isinstance(record.get("path"), str)
                and isinstance(record.get("sha256"), str) and len(record["sha256"]) == 64,
                f"Malformed input file binding: {name}")
        result[name] = {"path": str(Path(record["path"]).resolve()), "sha256": record["sha256"]}
    return result


def _pinned_file_record(path: str | Path, expected_sha256: str, name: str) -> dict[str, Any]:
    supplied = Path(path).expanduser()
    require(not supplied.is_symlink(), f"A12 {name} cannot be a symlink")
    resolved = supplied.resolve(strict=True)
    require(resolved.is_file() and sha256_file(resolved) == expected_sha256,
            f"A12 {name} does not match its fixed reviewed SHA-256")
    return json_file_record(resolved)


def _read_small_json(path: str | Path, name: str, *, maximum_bytes: int = 4 * MIB) -> dict[str, Any]:
    supplied = Path(path).expanduser()
    require(not supplied.is_symlink(), f"{name} cannot be a symlink")
    resolved = supplied.resolve(strict=True)
    require(resolved.is_file() and resolved.stat().st_size <= maximum_bytes,
            f"{name} must be a bounded regular JSON file")
    return _read_json_object(resolved, name)


def _validate_a12_parent_evidence(
    *,
    checkpoint_record: Mapping[str, Any],
    selection_record: Mapping[str, Any],
    selection: Mapping[str, Any],
    decision_path: str | Path,
    audit_path: str | Path,
    verification_path: str | Path,
    expected_hashes: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Pin A35 to the promoted A12 epoch-22 checkpoint and its final audit chain."""
    pins = expected_hashes or {
        "checkpoint": A12_PARENT_CHECKPOINT_SHA256,
        "selection": A12_PARENT_SELECTION_SHA256,
        "decision": A12_FINAL_DECISION_SHA256,
        "audit": A12_AUDIT_RECEIPT_SHA256,
        "verification": A12_VERIFICATION_SHA256,
    }
    required_pins = {"checkpoint", "selection", "decision", "audit", "verification"}
    require(set(pins) == required_pins and all(
        isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)
        for value in pins.values()
    ), "A12 parent evidence hash pins are malformed")
    require(checkpoint_record.get("sha256") == pins["checkpoint"]
            and selection_record.get("sha256") == pins["selection"],
            "A35 parent checkpoint or selection differs from the fixed A12 epoch-22 artifacts")
    decision_record = _pinned_file_record(decision_path, pins["decision"], "final decision")
    audit_record = _pinned_file_record(audit_path, pins["audit"], "validation audit receipt")
    verification_record = _pinned_file_record(verification_path, pins["verification"], "verification receipt")
    decision = _read_small_json(decision_record["path"], "A12 final decision")
    audit = _read_small_json(audit_record["path"], "A12 validation audit receipt")
    verification = _read_small_json(verification_record["path"], "A12 verification receipt")

    a12 = decision.get("decisions", {}).get("a12")
    require(decision.get("state") == "complete_finalization" and decision.get("incumbent") == "A12"
            and isinstance(a12, Mapping),
            "A12 parent is not the incumbent in the fixed final decision")
    expected_a12 = {
        "state": "final_decision",
        "promoted": True,
        "selected_epoch": 22,
        "selected_checkpoint": checkpoint_record.get("path"),
        "checkpoint_sha256": pins["checkpoint"],
        "selection_sha256": pins["selection"],
        "seed": 42,
        "split": "validation",
        "test_used": False,
        "audit": audit_record.get("path"),
        "audit_sha256": pins["audit"],
        "verification_sha256": pins["verification"],
    }
    require(all(a12.get(key) == value for key, value in expected_a12.items()),
            "A12 final decision does not bind the promoted epoch-22 checkpoint and validation audit")
    require(audit.get("state") == "complete_validation_audit" and audit.get("selected_epoch") == 22
            and audit.get("test_evaluated_by_this_audit") is False,
            "A12 parent audit is incomplete, selects another epoch, or evaluates test")
    strict = verification.get("strict_model_loading")
    require(verification.get("state") == "complete"
            and verification.get("scope") == "Post-audit full artifact hashes and strict CPU checkpoint construction; no training/test or promotion"
            and verification.get("receipt_sha256") == pins["audit"]
            and isinstance(strict, Mapping),
            "A12 strict construction verification is incomplete or belongs to another audit")
    require(strict.get("checkpoint") == checkpoint_record.get("path")
            and strict.get("checkpoint_sha256") == pins["checkpoint"]
            and strict.get("selection") == selection_record.get("path")
            and strict.get("selection_sha256") == pins["selection"]
            and strict.get("expected_epoch_counts") == EXPECTED_ELIGIBLE_COUNTS
            and strict.get("exclude_val_query_indices") == EXPECTED_EXCLUSIONS
            and strict.get("tokenizer_config") == {"max_len": 100, "show_progress_bar": True}
            and strict.get("model_type") == "gine"
            and strict.get("model_config") == selection.get("model_config"),
            "A12 strict CPU construction evidence differs from the selected checkpoint/selection")
    return {
        "decision": decision_record,
        "audit_receipt": audit_record,
        "verification": verification_record,
    }


def prepare_phase(args) -> dict[str, Any]:
    """Validate every pinned input and prepare/audit the complete CE metadata cache."""
    guard_context = validate_guard_context("prepare")
    run_root = exclusive_output_root(args.run_root)
    for directory in _profile_paths(run_root).values():
        directory.mkdir(mode=0o700, exist_ok=False)
    _configure_runtime_dirs(run_root, "prepare")
    progress_path = run_root / "progress" / "prepare.json"
    output_file = _stage_file(run_root, "prepare")
    started = time.monotonic()
    write_progress(progress_path, {"phase": "prepare", "state": "running", "completed": 0, "total": 7})
    with bounded_deadline(args.deadline_seconds, maximum_seconds=3600, phase="prepare"):
        from SpecEmbedding.utils.candidate_graph_cache import load_candidate_graph_cache
        from SpecEmbedding.utils.candidate_training import candidate_source_inputs, read_candidate_training_input
        from SpecEmbedding.utils.formal_alignment import formal_model_type, read_formal_alignment_checkpoint
        from SpecEmbedding.utils.fulltrain import sha256_file as fulltrain_sha256_file
        from SpecEmbedding.utils.massspecgym_v15 import prepared_source, verify_dataset
        from SpecEmbedding.utils.retrieval_validation import (
            load_validation_graph_cache,
            load_validation_index,
            prepared_validation_input,
        )
        from SpecEmbedding.utils.spectrum_condition_metadata import (
            audit_spectrum_condition_cache,
            load_spectrum_condition_cache,
            prepare_spectrum_condition_cache,
        )

        config_path = Path(args.config).expanduser().resolve(strict=True)
        config, fulltrain, raw_counts, exclusions, tokenizer_config, settings = _config_values(config_path)
        eligible_counts = {"train": raw_counts["train"], "val": raw_counts["val"] - len(exclusions)}
        require(eligible_counts == EXPECTED_ELIGIBLE_COUNTS, "A35 eligible query counts changed")
        data_path = Path(args.data_path).expanduser().resolve(strict=True)
        source_dir = Path(args.source_dir).expanduser().resolve(strict=True)
        legacy_tsv = Path(args.legacy_tsv).expanduser().resolve(strict=True)
        candidate_path = Path(args.candidate_training_input).expanduser().resolve(strict=True)
        validation_path = Path(args.validation_index).expanduser().resolve(strict=True)
        validation_cache_path = Path(args.validation_graph_cache).expanduser().resolve(strict=True)
        baseline_checkpoint = Path(args.baseline_checkpoint).expanduser().resolve(strict=True)
        baseline_checkpoint_record = _pinned_file_record(
            baseline_checkpoint, A12_PARENT_CHECKPOINT_SHA256, "parent checkpoint",
        )
        baseline_selection_path = baseline_checkpoint.parent / "alignment_selection.json"
        baseline_selection_record = _pinned_file_record(
            baseline_selection_path, A12_PARENT_SELECTION_SHA256, "parent selection",
        )
        progress = 1

        source_receipt = prepared_source(data_path, source_dir, legacy_tsv, fulltrain, raw_counts, exclusions)
        dataset_report = verify_dataset(data_path, raw_counts, exclusions)
        require(source_receipt["manifest_sha256"] == fulltrain_sha256_file(data_path / "dataset_manifest.json"),
                "Prepared dataset source receipt changed")
        file_bindings: dict[str, dict[str, Any]] = {
            "config": json_file_record(config_path),
            "legacy_tsv": json_file_record(legacy_tsv),
            "dataset_manifest": json_file_record(data_path / "dataset_manifest.json"),
        }
        for name in dataset_report["outputs"]:
            file_bindings[f"prepared_{name}"] = json_file_record(data_path / name)
        for source_name, source in dataset_report["sources"].items():
            file_bindings[f"raw_{source_name}"] = json_file_record(source["path"])
        progress = 2
        write_progress(progress_path, {"phase": "prepare", "state": "running", "completed": progress, "total": 7})

        candidate_settings = config.train.align.candidate_supervision.to_dict()
        candidate_settings["enabled"] = True
        from SpecEmbedding.utils.candidate_training import validate_candidate_settings

        validate_candidate_settings(candidate_settings)
        candidate_index, candidate_receipt, candidate_file = read_candidate_training_input(
            candidate_path, data_path, candidate_settings, raw_counts, exclusions,
        )
        require(candidate_receipt["state"] == "verified_training_candidates"
                and candidate_index.metadata.get("split") == "train"
                and candidate_index.metadata.get("candidate_type") == "mass"
                and candidate_index.metadata.get("forcing") is False,
                "A35 requires complete natural Mass training candidates with no forcing")
        require(len(candidate_index) == EXPECTED_ELIGIBLE_COUNTS["train"],
                "A35 candidate index does not cover all training queries")
        file_bindings["training_candidate_input"] = candidate_file
        for name, record in candidate_source_inputs(candidate_receipt).items():
            file_bindings[name] = json_file_record(record["path"])
            require(file_bindings[name]["sha256"] == record["sha256"], f"Candidate source changed: {name}")

        train_shape = None
        shape_archive_record = None
        shape_cache_binding = None
        max_node_graph = max_edge_graph = None
        if args.maxshape_training_graph_cache:
            shape_cache_path = Path(args.maxshape_training_graph_cache).expanduser().resolve(strict=True)
            store, shape_cache_binding = load_candidate_graph_cache(candidate_index, shape_cache_path)

            def train_shape_progress(completed, total):
                write_progress(progress_path, {
                    "phase": "prepare", "state": "running", "completed": 2,
                    "total": 7, "shape_scan": {"source": "complete_training_candidate_graph_cache",
                                                  "scanned": completed, "molecules": total},
                })

            raw_shape = _scan_graph_store_shape(store, progress=train_shape_progress)
            train_shape = {"source_name": "complete_training_candidate_graph_cache", **raw_shape}
            max_node_graph = store[raw_shape["max_nodes_molecule_index"]]
            max_edge_graph = store[raw_shape["max_edges_molecule_index"]]
            from SpecEmbedding.utils.candidate_graph_cache import (
                verify_candidate_graph_cache_stable as verify_cache_stable,
            )

            verify_cache_stable(shape_cache_binding)
            file_bindings["maxshape_training_graph_cache_manifest"] = json_file_record(shape_cache_path / "manifest.json")
            file_bindings["maxshape_training_graph_cache_audit"] = json_file_record(shape_cache_path / "audit.json")

        progress = 3
        write_progress(progress_path, {"phase": "prepare", "state": "running", "completed": progress, "total": 7})

        validation_receipt = prepared_validation_input(
            validation_path, data_path, raw_counts, exclusions, tokenizer_config,
        )
        validation_index = load_validation_index(
            validation_path, data_path, raw_counts, exclusions, tokenizer_config,
        )
        require(len(validation_index["raw_query_indices"]) == EXPECTED_ELIGIBLE_COUNTS["val"],
                "A35 prepared validation index does not contain all 19,423 eligible queries")
        validation_graph_cache, validation_cache_receipt = load_validation_graph_cache(
            validation_path, validation_index, validation_cache_path,
        )
        val_raw_shape = _scan_graph_store_shape(validation_graph_cache)
        val_shape = {"source_name": "complete_validation_graph_cache", **val_raw_shape}
        if train_shape is not None:
            shape_bounds = _shape_union(train_shape, val_shape)
            if train_shape["max_nodes"] >= val_shape["max_nodes"]:
                max_node_graph = max_node_graph
            else:
                max_node_graph = validation_graph_cache[val_shape["max_nodes_molecule_index"]]
            if train_shape["max_edges"] >= val_shape["max_edges"]:
                max_edge_graph = max_edge_graph
            else:
                max_edge_graph = validation_graph_cache[val_shape["max_edges_molecule_index"]]
            shape_archive = run_root / "artifacts" / "max_shape_graphs.npz"
            shape_archive_record = _serialize_max_shape_graphs(shape_archive, max_node_graph, max_edge_graph)
            shape_bounds["representative_graphs"] = shape_archive_record
            shape_bounds["source_bindings"] = {
                "training_candidate_graph_cache": shape_cache_binding,
                "validation_graph_cache": validation_cache_receipt,
            }
        else:
            shape_bounds = {
                "state": "pending_missing_complete_training_candidate_graph_cache",
                "validation_shape_only": val_shape,
                "required_for_pass": "full audited graph cache bound to the complete training candidate index",
            }
        file_bindings["validation_index"] = json_file_record(validation_path)
        file_bindings["validation_index_receipt"] = json_file_record(validation_path.with_suffix(".json"))
        file_bindings["validation_graph_manifest"] = json_file_record(validation_cache_path / "manifest.json")
        file_bindings["validation_graph_audit"] = json_file_record(validation_cache_path / "audit.json")
        progress = 4
        write_progress(progress_path, {"phase": "prepare", "state": "running", "completed": progress, "total": 7})

        selection, parent_receipt = read_formal_alignment_checkpoint(
            baseline_checkpoint,
            dataset_outputs=validation_index["dataset_outputs"],
            dataset_manifest_sha256=validation_index["dataset_manifest_sha256"],
            tokenizer_config=tokenizer_config,
            expected_counts=eligible_counts,
            exclusions=exclusions,
        )
        require(selection["seed"] == 42 and formal_model_type(selection["model_config"]) == "gine",
                "A35 parent must be the fresh A12 GINE seed-42 model family")
        require("spectrum_conditioning" not in selection["model_config"],
                "A35 A12 parent must not already contain spectrum conditioning")
        require(selection["model_config"].get("inbatch_sigmoid") is None,
                "A35 resource probe does not support an A29 in-batch-loss variant")
        file_bindings["baseline_checkpoint"] = baseline_checkpoint_record
        file_bindings["baseline_selection"] = baseline_selection_record
        require(file_bindings["baseline_checkpoint"]["sha256"] == parent_receipt["checkpoint_sha256"]
                and file_bindings["baseline_selection"]["sha256"] == parent_receipt["selection_sha256"],
                "A12 parent checkpoint/selection changed during verification")
        parent_evidence = _validate_a12_parent_evidence(
            checkpoint_record=baseline_checkpoint_record,
            selection_record=baseline_selection_record,
            selection=selection,
            decision_path=args.baseline_decision,
            audit_path=args.baseline_audit,
            verification_path=args.baseline_verification,
        )
        file_bindings.update({
            "baseline_decision": parent_evidence["decision"],
            "baseline_audit_receipt": parent_evidence["audit_receipt"],
            "baseline_verification": parent_evidence["verification"],
        })
        progress = 5
        write_progress(progress_path, {"phase": "prepare", "state": "running", "completed": progress, "total": 7})

        condition_root = run_root / "inputs" / "spectrum_condition_cache"
        condition_root.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
        prepare_spectrum_condition_cache(data_path, condition_root, raw_counts, exclusions,
                                         tokenizer_config, settings)
        audit_spectrum_condition_cache(data_path, condition_root, raw_counts, exclusions,
                                       tokenizer_config, settings)
        train_conditions = load_spectrum_condition_cache(
            data_path, condition_root, "train", raw_counts, exclusions, tokenizer_config, settings,
        )
        val_conditions = load_spectrum_condition_cache(
            data_path, condition_root, "val", raw_counts, exclusions, tokenizer_config, settings,
            index=validation_index,
        )
        condition_provenance = {
            "train": train_conditions.provenance,
            "val": val_conditions.provenance,
        }
        condition_file_bindings = _conditions_files(
            condition_root, train_conditions.provenance, val_conditions.provenance,
        )
        for name, record in condition_file_bindings.items():
            file_bindings[name] = record
        require(condition_provenance["train"]["source"]["settings"] == settings
                and condition_provenance["val"]["source"]["settings"] == settings,
                "A35 condition cache settings differ from the pinned CE-only schema")
        require(len(train_conditions.rows) == EXPECTED_ELIGIBLE_COUNTS["train"]
                and len(val_conditions.rows) == EXPECTED_ELIGIBLE_COUNTS["val"],
                "A35 condition cache is not complete for train and eligible validation")
        progress = 6
        write_progress(progress_path, {"phase": "prepare", "state": "running", "completed": progress, "total": 7})

        # The conditions cache and complete val binding are rechecked before writing
        # a single immutable prepare receipt. No checkpoint tensors are loaded here.
        condition_provenance_after = {
            "train": load_spectrum_condition_cache(
                data_path, condition_root, "train", raw_counts, exclusions, tokenizer_config, settings,
            ).provenance,
            "val": load_spectrum_condition_cache(
                data_path, condition_root, "val", raw_counts, exclusions, tokenizer_config, settings,
                index=validation_index,
            ).provenance,
        }
        require(condition_provenance_after == condition_provenance,
                "A35 CE condition provenance changed during prepare")
        if shape_cache_binding is not None:
            verify_cache_stable(shape_cache_binding)
        for name, record in file_bindings.items():
            require(sha256_file(record["path"]) == record["sha256"], f"Prepare input changed before receipt: {name}")
        elapsed = time.monotonic() - started
        bindings = {
            "schema": SCHEMA,
            "state": "complete_prepare_bindings",
            "run_root": str(run_root),
            "prepared_at_epoch_seconds": time.time(),
            "config_path": str(config_path),
            "config_sha256": file_bindings["config"]["sha256"],
            "dataset": {"prepared_source": source_receipt, "expected_raw_counts": raw_counts,
                        "expected_eligible_counts": eligible_counts, "exclusions": exclusions,
                        "tokenizer_config": tokenizer_config},
            "candidate_training": {
                "input": candidate_file,
                "settings": candidate_settings,
                "queries": len(candidate_index),
                "natural": True,
                "forcing": False,
                "source_inputs": candidate_source_inputs(candidate_receipt),
                "provenance": candidate_index.provenance,
            },
            "validation": {
                "index": validation_receipt,
                "graph_cache": validation_cache_receipt,
                "eligible_queries": len(validation_index["raw_query_indices"]),
                "graph_shape": val_shape,
            },
            "baseline_parent": {
                "checkpoint": parent_receipt["checkpoint"],
                "checkpoint_sha256": parent_receipt["checkpoint_sha256"],
                "selection": parent_receipt["selection"],
                "selection_sha256": parent_receipt["selection_sha256"],
                "model_type": parent_receipt["model_type"],
                "model_config": selection["model_config"],
                "seed": selection["seed"],
                "weights_loaded": False,
                "training_initialization": "fresh_seed_42_constructor_only",
                "promotion_evidence": parent_evidence,
            },
            "spectrum_conditions": {
                "settings": settings,
                "train": train_conditions.provenance,
                "val": val_conditions.provenance,
                "cache_directory": str(condition_root.resolve()),
            },
            "shape_bounds": shape_bounds,
            "shape_archive": shape_archive_record,
            "guard_expectation": {"phase": "prepare", "budget": phase_budget("prepare"),
                                  "minimum_worker_registrations": 0},
            "phase_deadline_seconds": args.deadline_seconds,
            "elapsed_seconds": elapsed,
            "files": _input_bindings(file_bindings),
            "probe_scope": {
                "resource_only": True, "test_payload_loaded": False, "test_evaluated": False,
                "training_started": False, "formal_checkpoint_written": False,
                "checkpoint_promotable": False, "selection_metrics_consumed": False,
            },
        }
        prepare_binding_record = write_json_exclusive(run_root / "bindings.json", bindings)
        prepare_report = {
            "schema": SCHEMA,
            "phase": "prepare",
            "state": "complete",
            "run_root": str(run_root),
            "guard_output_dir": str(Path(args.guard_output_dir).expanduser().resolve()),
            "guard_context": guard_context,
            "payload_command": [sys.executable, sys.argv[0], *sys.argv[1:]],
            "payload_command_sha256": sha256_json([sys.executable, sys.argv[0], *sys.argv[1:]]),
            "bindings": prepare_binding_record,
            "elapsed_seconds": elapsed,
            "phase_deadline_seconds": args.deadline_seconds,
            "training_started": False,
            "test_evaluated": False,
            "formal_checkpoint_written": False,
            "checkpoint_promotable": False,
        }
        write_json_exclusive(output_file, prepare_report)
        write_progress(progress_path, {"phase": "prepare", "state": "complete", "completed": 7, "total": 7})
        return prepare_report


def _verify_prepare_binding(
    run_root: Path, *, require_external_deadline: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bindings = _read_json_object(run_root / "bindings.json", "A35 prepare bindings")
    require(bindings.get("schema") == SCHEMA and bindings.get("state") == "complete_prepare_bindings"
            and Path(bindings.get("run_root", "")).resolve() == run_root.resolve(),
            "A35 prepare bindings have a different schema or root")
    require(bindings.get("config_sha256") == A35_PARAMS_R2_SHA256,
            "A35 prepare bindings are not pinned to the reviewed params_r2.yaml")
    parent = bindings.get("baseline_parent")
    promotion_evidence = parent.get("promotion_evidence") if isinstance(parent, Mapping) else None
    require(isinstance(promotion_evidence, Mapping),
            "A35 prepare bindings lack the fixed A12 promotion evidence chain")
    require(isinstance(parent, Mapping)
            and parent.get("checkpoint_sha256") == A12_PARENT_CHECKPOINT_SHA256
            and parent.get("selection_sha256") == A12_PARENT_SELECTION_SHA256
            and parent.get("seed") == 42 and parent.get("weights_loaded") is False
            and isinstance(promotion_evidence.get("decision"), Mapping)
            and promotion_evidence["decision"].get("sha256") == A12_FINAL_DECISION_SHA256
            and isinstance(promotion_evidence.get("audit_receipt"), Mapping)
            and promotion_evidence["audit_receipt"].get("sha256") == A12_AUDIT_RECEIPT_SHA256
            and isinstance(promotion_evidence.get("verification"), Mapping)
            and promotion_evidence["verification"].get("sha256") == A12_VERIFICATION_SHA256,
            "A35 prepare bindings do not identify the fixed promoted A12 epoch-22 parent")
    prepare_stage = _read_json_object(_stage_file(run_root, "prepare"), "A35 prepare phase")
    require(prepare_stage.get("state") == "complete" and prepare_stage.get("training_started") is False
            and prepare_stage.get("checkpoint_promotable") is False,
            "A35 prepare phase is incomplete or claims a training artifact")
    require(prepare_stage.get("bindings") == json_file_record(run_root / "bindings.json"),
            "A35 prepare phase does not bind the current immutable inputs manifest")
    prepare_stage, prepare_seal = _verify_sealed_phase(
        run_root, "prepare", require_external_deadline=require_external_deadline,
    )
    verify_bound_files(bindings)
    return bindings, prepare_seal


def _load_preflight(preflight_path: Path, bindings: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    require(bindings.get("config_sha256") == A35_PARAMS_R2_SHA256,
            "A35 preflight may consume only the reviewed params_r2.yaml source")
    preflight = _read_json_object(preflight_path, "official A35 run preflight")
    require(preflight.get("source_config") == bindings.get("config_path")
            and preflight.get("source_config_sha256") == bindings.get("config_sha256"),
            "Official preflight is not bound to the exact config used by A35 prepare")
    runtime = _find_unique_mapping(preflight, "runtime_config")
    require(isinstance(runtime.get("model"), Mapping) and isinstance(runtime.get("train"), Mapping)
            and isinstance(runtime.get("data"), Mapping),
            "Official A35 preflight runtime_config is incomplete")
    required_names = (
        "validation_index", "validation_index_receipt",
        "validation_graph_manifest", "validation_graph_audit", "baseline_checkpoint", "baseline_selection",
        "spectrum_condition_manifest", "spectrum_condition_audit",
        "spectrum_condition_train_payload", "spectrum_condition_val_payload",
    )
    file_records = bindings.get("files")
    require(isinstance(file_records, Mapping), "A35 prepare has no input file bindings")
    missing_names = [name for name in required_names if name not in file_records]
    require(not missing_names, f"A35 prepare lacks required preflight-bound files: {missing_names!r}")

    def bound_file(name: str) -> dict[str, str]:
        record = file_records.get(name)
        require(isinstance(record, Mapping) and isinstance(record.get("path"), str)
                and isinstance(record.get("sha256"), str) and len(record["sha256"]) == 64,
                f"A35 prepare has a malformed {name} file binding")
        path = Path(record["path"]).expanduser().resolve(strict=True)
        require(path.is_file() and str(path) == record["path"],
                f"A35 {name} binding must use its canonical regular-file path")
        return {"path": str(path), "sha256": record["sha256"]}

    dataset = bindings.get("dataset")
    require(isinstance(dataset, Mapping) and isinstance(dataset.get("prepared_source"), Mapping),
            "A35 prepare has no canonical prepared dataset source binding")
    prepared_source = dict(dataset["prepared_source"])
    require(preflight.get("prepared_input") == prepared_source,
            "Official preflight prepared_input differs from the A35 prepared dataset binding")
    require(set(prepared_source) == {"directory", "manifest_sha256"}
            and isinstance(prepared_source.get("directory"), str)
            and isinstance(prepared_source.get("manifest_sha256"), str)
            and len(prepared_source["manifest_sha256"]) == 64,
            "A35 prepared dataset source must bind exactly a directory and manifest SHA-256")
    prepared_directory = Path(prepared_source["directory"]).expanduser().resolve(strict=True)
    require(prepared_directory.is_dir() and str(prepared_directory) == prepared_source["directory"],
            "A35 prepared dataset directory is not canonical")
    manifest_record = bound_file("dataset_manifest")
    manifest_path = prepared_directory / "dataset_manifest.json"
    require(manifest_record["path"] == str(manifest_path.resolve(strict=True))
            and manifest_record["sha256"] == prepared_source["manifest_sha256"]
            and sha256_file(manifest_record["path"]) == manifest_record["sha256"],
            "A35 prepared dataset manifest differs from the canonical prepared_input binding")
    manifest = _read_small_json(manifest_record["path"], "A35 prepared dataset manifest")
    outputs = manifest.get("outputs")
    require(isinstance(outputs, Mapping), "A35 prepared dataset manifest has no outputs mapping")
    raw_counts = dataset.get("expected_raw_counts")
    require(isinstance(raw_counts, Mapping), "A35 prepared dataset binding has no raw split counts")
    for split in ("train", "val"):
        filename = f"{split}.pkl"
        output = outputs.get(filename)
        prepared_record = bound_file(f"prepared_{filename}")
        require(isinstance(output, Mapping)
                and prepared_record["path"] == str((prepared_directory / filename).resolve(strict=True))
                and output.get("sha256") == prepared_record["sha256"]
                and output.get("records") == raw_counts.get(split),
                f"A35 prepared dataset manifest output {filename} differs from its file/count binding")

    candidate = bindings.get("candidate_training")
    require(isinstance(candidate, Mapping), "A35 prepare has no verified candidate-training binding")
    candidate_file = bound_file("training_candidate_input")
    require(candidate.get("input") == candidate_file,
            "A35 candidate-training receipt path/hash differs from the prepared file binding")
    require(sha256_file(candidate_file["path"]) == candidate_file["sha256"],
            "A35 candidate-training input receipt changed after prepare")
    candidate_receipt = _read_small_json(candidate_file["path"], "A35 candidate-training input receipt")
    require(candidate_receipt.get("schema_version") == 1
            and candidate_receipt.get("state") == "verified_training_candidates"
            and preflight.get("candidate_training_input") == candidate_receipt,
            "Official preflight candidate_training_input differs from the full A35 source receipt")
    require(candidate.get("settings") == candidate_receipt.get("settings")
            and candidate.get("provenance") == candidate_receipt.get("provenance"),
            "A35 candidate-training settings/provenance differ from its full source receipt")
    try:
        align = runtime["train"]["align"]
        runtime_candidate_settings = align["candidate_supervision"]
    except (KeyError, TypeError) as error:
        raise ProbeError("Official preflight has no candidate supervision settings") from error
    require(runtime_candidate_settings == candidate_receipt.get("settings"),
            "Official preflight candidate settings differ from the verified A35 candidate receipt")
    from SpecEmbedding.utils.candidate_training import candidate_source_inputs

    source_inputs = candidate_source_inputs(candidate_receipt)
    expected_source_names = {
        "training_candidates", "training_candidate_preparation", "training_candidate_verification",
    }
    require(set(source_inputs) == expected_source_names
            and candidate.get("source_inputs") == source_inputs,
            "A35 candidate receipt must bind exactly its raw source, preparation receipt, and verification")
    for name, expected_record in source_inputs.items():
        require(bound_file(name) == expected_record,
                f"A35 {name} source binding differs from the candidate receipt provenance")

    inputs = preflight.get("inputs")
    require(isinstance(inputs, Mapping), "Official run preflight inputs must be a canonical mapping")
    required_paths = {bound_file(name)["path"]: bound_file(name)["sha256"] for name in required_names}
    required_paths.update({record["path"]: record["sha256"] for record in source_inputs.values()})
    check = validate_preflight_file_bindings(inputs, required_paths)
    check.update({"prepared_dataset_outputs": 2, "candidate_source_inputs": len(source_inputs)})
    return {"path": str(preflight_path.resolve()), "sha256": sha256_file(preflight_path)}, {
        "document": preflight,
        "runtime_config": runtime,
        "binding_check": check,
    }


def _runtime_alignment_settings(runtime: Mapping[str, Any]) -> dict[str, Any]:
    try:
        align = runtime["train"]["align"]
    except (KeyError, TypeError) as error:
        raise ProbeError("A35 preflight lacks train.align settings") from error
    require(isinstance(align, Mapping), "A35 runtime train.align must be a mapping")
    training = dict(align)
    expected_align_keys = set(A12_ALIGN_RECIPE) | {"score_pool_training"}
    require(set(training) == expected_align_keys,
            "A35 alignment runtime contains missing or unreviewed A12 training settings")
    core_align = {key: value for key, value in training.items() if key != "score_pool_training"}
    require(core_align == A12_ALIGN_RECIPE,
            "A35 alignment runtime must exactly inherit A12 mass_blocks/32, optimizer, epochs, patience and candidate recipe")
    score_pool = training.get("score_pool_training")
    require(isinstance(score_pool, Mapping) and score_pool.get("enabled") is False,
            "A35 cannot enable or omit the runner's disabled score-pool setting")
    general = runtime.get("general")
    require(isinstance(general, Mapping) and general.get("seed") == 42,
            "A35 runtime seed must remain the A12 seed 42")
    fulltrain = runtime.get("fulltrain")
    require(isinstance(fulltrain, Mapping)
            and fulltrain.get("expected_counts") == EXPECTED_RAW_COUNTS
            and fulltrain.get("exclude_val_query_indices") == EXPECTED_EXCLUSIONS
            and isinstance(fulltrain.get("v15"), Mapping)
            and fulltrain["v15"].get("alignment_seed") == 42,
            "A35 preflight changed the complete MassSpecGym-v1.5 split or alignment seed")
    require(runtime.get("augmentation") == A12_AUGMENTATION_RECIPE,
            "A35 augmentation differs from the inherited A12 recipe")
    require(runtime.get("data", {}).get("dataset_type") == "massspecgym"
            and runtime.get("data", {}).get("tokenizer") == {
                "max_len": LOADER_PROTOCOL["token_width"], "show_progress_bar": True,
            }, "A35 preflight changed the A12 MassSpecGym tokenizer/input recipe")
    require(runtime.get("retrieval_validation") == A12_RETRIEVAL_RECIPE,
            "A35 full-validation retrieval settings differ from the inherited A12 recipe")
    return training


def _assert_model_recipe(runtime: Mapping[str, Any], bindings: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    from SpecEmbedding.models_spectrum_conditioning import validate_spectrum_conditioning
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    model_config = copy.deepcopy(dict(runtime["model"]))
    settings = model_config.get("spectrum_conditioning")
    require(isinstance(settings, Mapping), "A35 preflight has no explicit CE-only model conditioning")
    settings = dict(settings)
    validate_spectrum_conditioning(settings)
    require(settings == CE_SETTINGS, "A35 preflight model CE schema differs from the pinned recipe")
    parent_config = copy.deepcopy(model_config)
    parent_config.pop("spectrum_conditioning")
    baseline = bindings["baseline_parent"]
    require(formal_model_type(model_config) == "gine" and formal_model_type(parent_config) == "gine"
            and parent_config == baseline["model_config"],
            "A35 changes more than the CE-only model branch relative to fresh A12 construction")
    require(baseline.get("weights_loaded") is False
            and baseline.get("training_initialization") == "fresh_seed_42_constructor_only",
            "A35 resource probe must construct fresh seed-42 weights, never parent-initialize")
    return model_config, parent_config


def _build_fresh_gine_alignment(model_config: Mapping[str, Any]):
    """Construct plain GINE in the same RNG-consuming order as formal train_align.

    ``train_align.train_align`` creates the molecule encoder first, then the
    spectrum encoder, then the alignment projections.  The generic
    ``build_formal_alignment`` helper evaluates those constructor expressions
    in a different order, so it cannot establish A12 fresh-initialization
    equivalence for this resource probe.
    """
    from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
    from SpecEmbedding.models_precursor_delta import build_spectrum_encoder
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    config = copy.deepcopy(dict(model_config))
    require(formal_model_type(config) == "gine",
            "A35 fresh-order constructor only accepts the reviewed plain-GINE recipe")
    molecule_config = {key: value for key, value in config["mol_encoder"].items()
                       if key != "graph_policy"}
    spec_config, align_config = config["spec_encoder"], config["align"]

    # Keep this order aligned with train_align.train_align's normal GINE path.
    molecule_encoder = GINEEncoder(**molecule_config)
    spectrum_encoder = build_spectrum_encoder(spec_config)
    return SpecMolAlignModel(
        spec_encoder=spectrum_encoder,
        mol_encoder=molecule_encoder,
        spec_dim=spec_config["dim_target"],
        hidden_dim=align_config["final_dim"],
        final_dim=align_config["final_dim"],
        dropout_rate=align_config["dropout_rate"],
        tau=align_config["tau"],
        spectrum_conditioning=config.get("spectrum_conditioning"),
        inbatch_sigmoid=config.get("inbatch_sigmoid"),
    )


def _preflight_recipe_binding(preflight_receipt: Mapping[str, Any], runtime: Mapping[str, Any], device: str):
    require(isinstance(preflight_receipt, Mapping)
            and isinstance(preflight_receipt.get("path"), str)
            and isinstance(preflight_receipt.get("sha256"), str)
            and len(preflight_receipt["sha256"]) == 64,
            "A35 phase lacks an exact preflight manifest binding")
    general = runtime.get("general")
    require(isinstance(general, Mapping) and general.get("device") == device,
            "A35 runtime recipe device differs from this guarded phase")
    return {
        "preflight": dict(preflight_receipt),
        "runtime_recipe_sha256": sha256_json(runtime),
        "device": device,
    }


def _require_same_preflight_recipe(reference: Mapping[str, Any], observed: Mapping[str, Any]) -> None:
    expected_fields = {"preflight", "runtime_recipe_sha256", "device"}
    require(set(reference) == expected_fields and set(observed) == expected_fields
            and dict(reference) == dict(observed),
            "A35 measure and full validation must use the same exact preflight manifest, runtime recipe, and device")


def _tensor_state_sha256(state: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _roundtrip_resource_model_state(model, path: Path) -> dict[str, Any]:
    """Save and strictly reload the non-promotable, weights-only probe state."""
    import torch

    state = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in model.state_dict().items()
    }
    state_sha = _tensor_state_sha256(state)
    with path.open("xb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    state_file = json_file_record(path)
    reloaded = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(reloaded, Mapping) and set(reloaded) == set(state)
            and all(torch.equal(reloaded[name], state[name]) for name in state),
            "A35 resource-only model state did not survive strict save/reload")
    model.load_state_dict(reloaded, strict=True)
    require(_tensor_state_sha256(model.state_dict()) == state_sha,
            "A35 resource-only model changed during strict state reload")
    return {
        "file": state_file,
        "tensor_state_sha256": state_sha,
        "strict_reload_equal": True,
        "resource_only": True,
        "formal_checkpoint": False,
        "promotable": False,
        "optimizer_state_saved": False,
    }


def _compare_fresh_initializations(parent_config: Mapping[str, Any], ce_config: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    torch.random.default_generator.manual_seed(42)
    parent = _build_fresh_gine_alignment(parent_config)
    torch.random.default_generator.manual_seed(42)
    conditioned = _build_fresh_gine_alignment(ce_config)
    parent_state, conditioned_state = parent.state_dict(), conditioned.state_dict()
    checked = 0
    for name, expected in parent_state.items():
        require(name in conditioned_state, f"A35 fresh model dropped A12 parameter {name}")
        actual = conditioned_state[name]
        if name == "spec_proj.0.weight":
            require(actual.ndim == expected.ndim == 2 and actual.shape[0] == expected.shape[0]
                    and actual.shape[1] > expected.shape[1],
                    "A35 spectrum projection did not widen the A12 first projection")
            require(torch.equal(actual[:, :expected.shape[1]], expected),
                    "A35 fresh construction changed copied A12 spectrum projection columns")
        else:
            require(actual.shape == expected.shape and torch.equal(actual, expected),
                    f"A35 fresh construction changed an A12 initialization tensor: {name}")
        checked += 1
    require(conditioned_state["spec_proj.0.bias"].shape == parent_state["spec_proj.0.bias"].shape
            and torch.equal(conditioned_state["spec_proj.0.bias"], parent_state["spec_proj.0.bias"]),
            "A35 did not preserve the A12 spectrum projection bias")
    extra = set(conditioned_state) - set(parent_state)
    require(extra == {"spectrum_conditioning.ce_unknown"},
            f"A35 added unexpected state outside its CE unknown vector: {sorted(extra)}")
    del parent
    return {
        "state": "complete_fresh_seed_initialization_comparison",
        "alignment_seed": 42,
        "parent_weights_loaded": False,
        "checked_parent_state_tensors": checked,
        "copied_projection_columns_equal": True,
        "projection_bias_equal": True,
        "only_new_state_key": "spectrum_conditioning.ce_unknown",
    }


def _shape_counts(graph_batch) -> tuple[int, int, int]:
    import torch

    graph_count = int(graph_batch.num_graphs)
    if graph_count == 0:
        return 0, 0, 0
    nodes = torch.bincount(graph_batch.batch, minlength=graph_count)
    if graph_batch.edge_index.numel():
        edge_graph = graph_batch.batch[graph_batch.edge_index[0]]
        edges = torch.bincount(edge_graph, minlength=graph_count)
    else:
        edges = torch.zeros(graph_count, dtype=torch.long)
    return int(nodes.max().item()), int(edges.max().item()), int(nodes.sum().item())


def _batch_shape_record(batch) -> dict[str, Any]:
    anchor = batch.anchor
    batch_size, token_width = map(int, anchor[0].shape)
    positive = anchor[3]
    negative = batch.negative_graphs
    counts = (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()
    require(batch_size == len(counts) and positive.num_graphs == batch_size,
            "A35 candidate batch lost its one-positive-per-query binding")
    require(all(0 <= count <= LOADER_PROTOCOL["negative_count"] for count in counts),
            "A35 natural training batch exceeds its 16-negative sampling budget")
    require(token_width == LOADER_PROTOCOL["token_width"], "A35 batch token width is not 100")
    positive_nodes, positive_edges, positive_total_nodes = _shape_counts(positive)
    if negative is None:
        negative_count, negative_nodes, negative_edges, negative_total_nodes = 0, 0, 0, 0
    else:
        negative_count = int(negative.num_graphs)
        negative_nodes, negative_edges, negative_total_nodes = _shape_counts(negative)
    require(negative_count == sum(counts),
            "A35 flattened negative graphs differ from per-query negative_ptr counts")
    valid_tokens = int((~anchor[2]).sum(dim=1).max().item())
    return {
        "queries": batch_size,
        "token_width": token_width,
        "maximum_valid_tokens_per_query": valid_tokens,
        "positive_graphs": int(positive.num_graphs),
        "negative_graphs": negative_count,
        "negative_count_min": min(counts),
        "negative_count_max": max(counts),
        "negative_count_histogram": _negative_count_histogram(counts),
        "positive_max_nodes": positive_nodes,
        "positive_max_edges": positive_edges,
        "positive_total_nodes": positive_total_nodes,
        "negative_max_nodes": negative_nodes,
        "negative_max_edges": negative_edges,
        "negative_total_nodes": negative_total_nodes,
        "combined_graphs": int(positive.num_graphs) + negative_count,
    }


def _negative_count_histogram(counts) -> dict[str, int]:
    budget = LOADER_PROTOCOL["negative_count"]
    histogram = {str(count): 0 for count in range(budget + 1)}
    for value in counts:
        count = int(value)
        require(0 <= count <= budget, "A35 sampled negative count exceeds its 16-negative budget")
        histogram[str(count)] += 1
    return histogram


def _sample_binding_bytes(raw_query: int, molecule_indices, source_positions) -> bytes:
    import numpy as np

    molecules = np.asarray(molecule_indices, dtype="<i8")
    positions = np.asarray(source_positions, dtype="<i8")
    require(molecules.ndim == 1 and positions.ndim == 1 and len(molecules) == len(positions),
            "A35 sampler binding arrays have inconsistent dimensions")
    return (np.asarray([int(raw_query), len(molecules)], dtype="<i8").tobytes()
            + molecules.tobytes() + positions.tobytes())


def _verify_natural_sampling_batch(
    batch, candidate_index, expected_digest, observed_digest,
) -> list[int]:
    import numpy as np

    raw_queries = batch.raw_query_indices.detach().cpu().numpy()
    candidate_indices = batch.candidate_indices.detach().cpu().numpy()
    source_positions = batch.source_positions.detach().cpu().numpy()
    pointers = batch.negative_ptr.detach().cpu().numpy()
    require(raw_queries.ndim == 1 and raw_queries.dtype.kind in "iu",
            "A35 batch raw query bindings are not an integer vector")
    require(candidate_indices.ndim == 1 and candidate_indices.dtype.kind in "iu"
            and source_positions.ndim == 1 and source_positions.dtype.kind in "iu",
            "A35 batch candidate indices/source positions are not integer vectors")
    require(pointers.ndim == 1 and pointers.dtype.kind in "iu"
            and len(pointers) == len(raw_queries) + 1 and pointers[0] == 0
            and np.all(pointers[1:] >= pointers[:-1]), "A35 batch negative_ptr is malformed")
    counts = np.diff(pointers).astype(np.int64).tolist()
    require(int(pointers[-1]) == len(candidate_indices) == len(source_positions),
            "A35 flattened candidate bindings differ from negative_ptr")
    require(all(0 <= count <= LOADER_PROTOCOL["negative_count"] for count in counts),
            "A35 natural training batch exceeds its 16-negative sampling budget")

    cursor = 0
    expected_counts = []
    for raw_query, count in zip(raw_queries.tolist(), counts, strict=True):
        sampled = candidate_index.sample(
            int(raw_query), negative_count=LOADER_PROTOCOL["negative_count"], seed=42, epoch=1,
        )
        expected_molecules = np.asarray(sampled.molecule_indices)
        expected_positions = np.asarray(sampled.source_positions)
        require(len(expected_molecules) == len(expected_positions) == count,
                "A35 batch negative count differs from TrainingCandidateIndex.sample")
        actual_molecules = candidate_indices[cursor:cursor + count]
        actual_positions = source_positions[cursor:cursor + count]
        require(np.array_equal(actual_molecules, expected_molecules)
                and np.array_equal(actual_positions, expected_positions),
                "A35 batch candidate indices/source positions differ from the natural sampler")
        expected_digest.update(_sample_binding_bytes(raw_query, expected_molecules, expected_positions))
        observed_digest.update(_sample_binding_bytes(raw_query, actual_molecules, actual_positions))
        expected_counts.append(count)
        cursor += count
    require(cursor == len(candidate_indices), "A35 natural sampler verification left unbound candidates")
    return expected_counts


def _valid_negative_count_histogram(value: Any, *, queries: int, total: int | None = None) -> bool:
    if not isinstance(value, Mapping):
        return False
    budget = LOADER_PROTOCOL["negative_count"]
    if set(value) != {str(count) for count in range(budget + 1)}:
        return False
    if any(type(value[str(count)]) is not int or value[str(count)] < 0 for count in range(budget + 1)):
        return False
    if sum(value.values()) != queries:
        return False
    weighted_total = sum(count * value[str(count)] for count in range(budget + 1))
    return total is None or weighted_total == total


def _valid_natural_sampling_evidence(train_scan: Mapping[str, Any]) -> bool:
    if not isinstance(train_scan, Mapping):
        return False
    evidence = train_scan.get("natural_sampling")
    if not isinstance(evidence, Mapping) or set(evidence) != {
        "state", "protocol", "negative_count_budget", "seed", "epoch",
        "candidate_index_sha256", "candidate_indices_and_source_positions_matched",
        "expected_all_query", "observed_all_query", "maximum_negative_count",
    }:
        return False
    if (evidence.get("state") != "verified_all_query_training_candidate_index_sample"
            or evidence.get("protocol") !=
            "TrainingCandidateIndex.sample(raw_query_index, negative_count=16, seed=42, epoch=1)"
            or type(evidence.get("negative_count_budget")) is not int
            or evidence.get("negative_count_budget") != LOADER_PROTOCOL["negative_count"]
            or type(evidence.get("seed")) is not int or evidence.get("seed") != 42
            or type(evidence.get("epoch")) is not int or evidence.get("epoch") != 1
            or evidence.get("candidate_index_sha256") != train_scan.get("candidate_index_sha256")
            or not isinstance(evidence.get("candidate_index_sha256"), str)
            or len(evidence["candidate_index_sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in evidence["candidate_index_sha256"])
            or evidence.get("candidate_indices_and_source_positions_matched") is not True):
        return False
    expected, observed = evidence.get("expected_all_query"), evidence.get("observed_all_query")
    required_summary = {"queries", "negative_graphs", "negative_count_histogram", "sample_binding_sha256"}
    if (not isinstance(expected, Mapping) or not isinstance(observed, Mapping)
            or set(expected) != required_summary or set(observed) != required_summary):
        return False
    queries = EXPECTED_ELIGIBLE_COUNTS["train"]
    for summary in (expected, observed):
        if (type(summary.get("queries")) is not int or summary["queries"] != queries
                or type(summary.get("negative_graphs")) is not int or summary["negative_graphs"] < 0
                or not _valid_negative_count_histogram(
                    summary.get("negative_count_histogram"), queries=queries,
                    total=summary.get("negative_graphs"),
                )):
            return False
        digest = summary.get("sample_binding_sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            return False
    if (expected["negative_graphs"] != observed["negative_graphs"]
            or expected["negative_count_histogram"] != observed["negative_count_histogram"]
            or expected["sample_binding_sha256"] != observed["sample_binding_sha256"]
            or expected["negative_graphs"] != train_scan.get("natural_negative_graphs")
            or type(evidence.get("maximum_negative_count")) is not int
            or evidence["maximum_negative_count"] != max(
                count for count in range(LOADER_PROTOCOL["negative_count"] + 1)
                if observed["negative_count_histogram"][str(count)] > 0
            )):
        return False
    return evidence["maximum_negative_count"] <= LOADER_PROTOCOL["negative_count"]


def _valid_canonical_training_steps(training_steps: Mapping[str, Any]) -> bool:
    if (not isinstance(training_steps, Mapping)
            or training_steps.get("state") != "complete_two_canonical_optimizer_steps"
            or type(training_steps.get("canonical_steps")) is not int
            or training_steps.get("canonical_steps") != 2
            or training_steps.get("canonical_batch_queries") != [128, 128]
            or any(type(value) is not int for value in training_steps.get("canonical_batch_queries", []))):
        return False
    totals = training_steps.get("canonical_batch_natural_negative_graphs")
    histograms = training_steps.get("canonical_batch_negative_count_histograms")
    if (not isinstance(totals, list) or len(totals) != 2 or not isinstance(histograms, list)
            or len(histograms) != 2):
        return False
    for total, histogram in zip(totals, histograms, strict=True):
        if (type(total) is not int or not 0 <= total <= 128 * LOADER_PROTOCOL["negative_count"]
                or not _valid_negative_count_histogram(histogram, queries=128, total=total)):
            return False
    return True


def _update_shape_maximum(maximum: dict[str, Any], record: Mapping[str, Any]) -> None:
    for key in ("maximum_valid_tokens_per_query", "positive_max_nodes", "positive_max_edges",
                "positive_total_nodes", "negative_max_nodes", "negative_max_edges", "negative_total_nodes",
                "combined_graphs"):
        maximum[key] = max(maximum.get(key, 0), int(record[key]))


def _make_conservative_graph(path: Path):
    import numpy as np
    import torch
    from torch_geometric.data import Data

    require(sha256_file(path) == json.loads((path.parent.parent / "bindings.json").read_text())["shape_archive"]["sha256"],
            "Maximum-shape representative graph archive changed")
    with np.load(path, allow_pickle=False) as archive:
        node_x = torch.as_tensor(archive["node_x"].copy(), dtype=torch.long)
        edge_edge_index = torch.as_tensor(archive["edge_edge_index"].copy(), dtype=torch.long)
        edge_edge_attr = torch.as_tensor(archive["edge_edge_attr"].copy(), dtype=torch.long)
        node_size = torch.as_tensor(archive["node_graph_size_features"].copy(), dtype=torch.float32)
    nodes = int(node_x.shape[0])
    require(nodes > 0 and edge_edge_attr.shape[0] == edge_edge_index.shape[1],
            "Maximum-shape graph archive has inconsistent dimensions")
    if edge_edge_index.numel():
        edge_edge_index = torch.remainder(edge_edge_index, nodes)
    return Data(x=node_x, edge_index=edge_edge_index, edge_attr=edge_edge_attr, graph_size_features=node_size)


def _pressure_step(model, trainer, optimizer, batch, graph, device) -> dict[str, Any]:
    import torch
    from torch_geometric.data import Batch

    from SpecEmbedding.data.datasets_adduct import forward_alignment_batch
    from SpecEmbedding.loss_candidates import candidate_alignment_loss

    queries = LOADER_PROTOCOL["batch_size"]
    negatives = queries * LOADER_PROTOCOL["negative_count"]
    positive_batch = Batch.from_data_list([graph] * queries)
    negative_batch = Batch.from_data_list([graph] * negatives)
    anchor = (batch.anchor[0], batch.anchor[1], batch.anchor[2], positive_batch, batch.anchor[4])
    (f_spec, f_positive, scale), labels, count = forward_alignment_batch(
        model, anchor, device,
        collision_energy=batch.collision_energy,
        collision_energy_known=batch.collision_energy_known,
    )
    require(count == queries and len(f_positive) == queries,
            "Maximum-shape pressure changed the logical query batch")
    f_negative = model.encode_mol(negative_batch.to(device))
    require(len(f_negative) == negatives, "Maximum-shape pressure did not encode 16 negatives/query")
    negative_ptr = torch.arange(0, negatives + 1, LOADER_PROTOCOL["negative_count"], dtype=torch.long)
    candidate_loss = candidate_alignment_loss(f_spec, f_positive, f_negative, negative_ptr, scale)
    base_loss, _ = trainer._inbatch_training_loss(f_spec, f_positive, scale, labels, batch)
    loss = base_loss + trainer.candidate_loss_weight * candidate_loss
    require(bool(torch.isfinite(loss)), "Maximum-shape resource-only loss is non-finite")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {
        "state": "complete_componentwise_conservative_shape_pressure_step",
        "queries": queries,
        "positive_graphs": queries,
        "negative_graphs": negatives,
        "synthetic_negatives_per_query": LOADER_PROTOCOL["negative_count"],
        "maxshape_graphs": queries + negatives,
        "graph_nodes_each": int(graph.x.shape[0]),
        "graph_edges_each": int(graph.edge_index.shape[1]),
        "optimizer_step": True,
        "loss_finite": True,
        "gradient_norm_finite": bool(torch.isfinite(torch.as_tensor(grad_norm))),
        "natural_candidate_semantics": False,
        "selection_data_used": False,
    }


def _init_candidate_trainer(model, train_loader, device, save_dir: Path, candidate_loss_weight: float):
    import hashlib

    import torch

    from SpecEmbedding.loss_align import LEGACY_INBATCH_LOSS
    from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign

    trainer = CandidateTrainerAlign(
        model, train_loader, [], device, str(save_dir),
        candidate_loss_weight=candidate_loss_weight,
        partition_correction=None,
        candidate_distillation=None,
        weight_averaging=None,
        inbatch_loss=LEGACY_INBATCH_LOSS,
    )
    count = len(train_loader.dataset)
    trainer._candidate_seen = torch.zeros(count, dtype=torch.long)
    trainer._candidate_counts = torch.zeros(count, dtype=torch.long)
    trainer._candidate_sample_hash = hashlib.sha256()
    trainer._candidate_loss_sum = 0.0
    trainer._candidate_query_order = []
    trainer._candidate_batch_sizes = []
    trainer._adduct_order_hash = hashlib.sha256()
    trainer._condition_order_hash = hashlib.sha256()
    trainer._partition_order_hash = hashlib.sha256()
    trainer._distillation_loss_sum = 0.0
    trainer._active_stage_name = "a35_resource_only"
    trainer._active_epoch = 1
    return trainer


def _make_training_loader(config, runtime: Mapping[str, Any], data_path: Path, candidate_index,
                          condition_metadata, run_root: Path):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_adduct import bind_candidate_spectrum_conditions
    from SpecEmbedding.data.datasets_align import AlignGraphDataset
    from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, candidate_align_collate_fn
    from SpecEmbedding.data.tokenizer import Tokenizer
    from SpecEmbedding.trainer.trainer import set_seed
    from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler, molecular_exact_masses
    from SpecEmbedding.utils.massspecgym_v15 import classified_full_spectra

    runtime_data = runtime["data"]
    tokenizer_settings = runtime_data["tokenizer"]
    tokenizer = Tokenizer(max_len=tokenizer_settings["max_len"], show_progress_bar=False)
    classified, fulltrain_receipt = classified_full_spectra(
        data_path, EXPECTED_RAW_COUNTS, EXPECTED_EXCLUSIONS, tokenizer,
    )
    require(fulltrain_receipt["formal_fulltrain"] is True
            and fulltrain_receipt["expected_epoch_counts"] == EXPECTED_ELIGIBLE_COUNTS,
            "A35 fresh tokenization did not cover the full training and eligible validation inputs")
    align_settings = runtime["train"]["align"]
    set_seed(42)
    base = AlignGraphDataset(
        classified["train_data"], np.asarray(classified["train_keys"], dtype=object),
        n_views=1, is_augment=True, augment_config=runtime["augmentation"],
        graph_cache_size=align_settings["graph_cache_size"], full_spectra=True,
        graph_policy="rdkit_sanitized",
    )
    candidate_settings = align_settings["candidate_supervision"]
    dataset = CandidateAlignDataset(
        base, candidate_index,
        dataset_manifest_sha256=fulltrain_receipt["dataset_manifest_sha256"],
        negative_count=candidate_settings["negative_count"],
        seed=42,
        graph_cache_size=candidate_settings["graph_cache_size"],
    )
    bind_candidate_spectrum_conditions(dataset, condition_metadata)
    loader_options = {
        "num_workers": LOADER_PROTOCOL["num_workers"],
        "collate_fn": candidate_align_collate_fn,
        "worker_init_fn": _protect_seed_worker,
        "prefetch_factor": LOADER_PROTOCOL["prefetch_factor"],
        "pin_memory": LOADER_PROTOCOL["pin_memory"],
        "persistent_workers": LOADER_PROTOCOL["persistent_workers"],
        "drop_last": LOADER_PROTOCOL["drop_last"],
        "multiprocessing_context": "fork",
    }
    batch_size = align_settings["batch_size"]
    if align_settings["batching"] == "random":
        generator = torch.Generator(device="cpu").manual_seed(42)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator, **loader_options)
        sampler_binding = {"scheme": "random", "seed": 42}
    elif align_settings["batching"] == "mass_blocks":
        raw_to_smiles = {
            int(raw): candidate_index.metadata["target_smiles"][int(row)]
            for raw, row in zip(candidate_index.metadata["raw_query_indices"],
                                candidate_index.metadata["query_target_rows"], strict=True)
        }
        ordered_smiles = [raw_to_smiles[int(raw)] for raw in dataset.raw_query_indices]
        masses = molecular_exact_masses(ordered_smiles)
        sampler = MassBlockBatchSampler(
            masses,
            batch_size=batch_size,
            block_size=align_settings["mass_block_size"],
            seed=42,
        )
        loader = DataLoader(dataset, batch_sampler=sampler, **loader_options)
        sampler_binding = {"scheme": "mass_blocks", "seed": 42,
                           "block_size": align_settings["mass_block_size"],
                           "mass_sha256": sampler.mass_sha256}
    else:
        raise ProbeError("A35 preflight selected an unsupported formal training sampler")
    require(loader.num_workers == LOADER_PROTOCOL["num_workers"]
            and loader.prefetch_factor == LOADER_PROTOCOL["prefetch_factor"]
            and loader.pin_memory is LOADER_PROTOCOL["pin_memory"]
            and loader.persistent_workers is LOADER_PROTOCOL["persistent_workers"]
            and loader.drop_last is LOADER_PROTOCOL["drop_last"],
            "Effective A35 training DataLoader differs from the registered bounded loader profile")
    return loader, dataset, fulltrain_receipt, sampler_binding


def _protect_seed_worker(_worker_id: int) -> None:
    import numpy as np
    import torch

    from SpecEmbedding.utils.task_memory_budget import protect_current_worker

    protect_current_worker()
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def _verify_condition_train_val(bindings: Mapping[str, Any], data_path: Path, validation_index):
    from SpecEmbedding.utils.spectrum_condition_metadata import load_spectrum_condition_cache

    records = bindings["spectrum_conditions"]
    settings = records["settings"]
    root = Path(records["cache_directory"])
    train = load_spectrum_condition_cache(
        data_path, root, "train", EXPECTED_RAW_COUNTS, EXPECTED_EXCLUSIONS,
        bindings["dataset"]["tokenizer_config"], settings,
    )
    val = load_spectrum_condition_cache(
        data_path, root, "val", EXPECTED_RAW_COUNTS, EXPECTED_EXCLUSIONS,
        bindings["dataset"]["tokenizer_config"], settings, index=validation_index,
    )
    require(train.provenance == records["train"] and val.provenance == records["val"],
            "A35 train/validation CE condition cache differs from the prepare receipt")
    return train, val


def measure_phase(args) -> dict[str, Any]:
    """Scan every training query and measure exact and conservative GINE batches."""
    guard_context = validate_guard_context("measure")
    require(args.device == "cuda:0", "A35 measurement must keep its immutable logical device cuda:0")
    payload_command, payload_command_sha256 = _resource_cli_identity()
    expected_gpu_uuid = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_UUID")
    require(isinstance(expected_gpu_uuid, str) and expected_gpu_uuid.startswith("GPU-"),
            "A35 measurement has no admitted physical GPU UUID")
    _gpu_binding, gpu_binding_record = _validate_gpu_binding_receipt(
        args.guard_output_dir,
        phase="measure",
        guard_context=guard_context,
        payload_command_sha256=payload_command_sha256,
        device=args.device,
        expected_uuid=expected_gpu_uuid,
    )
    run_root = Path(args.run_root).expanduser().resolve(strict=True)
    bindings, prepare_seal = _verify_prepare_binding(run_root)
    output_file = require_new_phase_file(_stage_file(run_root, "measure"))
    require(not (run_root / "artifacts" / "resource_only_model_state.pt").exists(),
            "Refusing an existing resource-only model state")
    preflight_path = Path(args.preflight_manifest).expanduser().resolve(strict=True)
    preflight_receipt, preflight = _load_preflight(preflight_path, bindings)
    runtime = preflight["runtime_config"]
    runtime_recipe_binding = _preflight_recipe_binding(preflight_receipt, runtime, args.device)
    align_settings = _runtime_alignment_settings(runtime)
    model_config, parent_model_config = _assert_model_recipe(runtime, bindings)
    workspace = _new_guard_resource_workspace(args.guard_output_dir)
    _configure_runtime_dirs(workspace, "measure")
    progress_path = workspace / "progress" / "measure.json"
    _write_measure_progress(progress_path, "measure_setup_started")
    started = time.monotonic()
    with bounded_deadline(args.deadline_seconds, maximum_seconds=7200, phase="measure"):
        import numpy as np
        import torch

        from SpecEmbedding.trainer.trainer import set_seed
        from SpecEmbedding.utils.candidate_training import read_candidate_training_input
        from SpecEmbedding.utils.retrieval_validation import load_validation_graph_cache, load_validation_index

        device_text = args.device
        require(device_text in ("cuda:0", "cuda:1"), "A35 measurement requires an explicit cuda:0 or cuda:1 device")
        require(torch.cuda.is_available(), "A35 GPU resource measurement cannot fall back to CPU")
        device = torch.device(device_text)
        _reset_cuda_peak_memory_tracking(torch, device)
        config, fulltrain, raw_counts, exclusions, tokenizer_config, settings = _config_values(
            Path(bindings["config_path"]),
        )
        require(settings == model_config["spectrum_conditioning"], "Config and preflight CE settings differ")
        data_path = Path(bindings["dataset"]["prepared_source"]["directory"]).resolve()
        candidate_input = Path(bindings["candidate_training"]["input"]["path"]).resolve()
        candidate_settings = dict(align_settings["candidate_supervision"])
        candidate_index, candidate_receipt, candidate_file = read_candidate_training_input(
            candidate_input, data_path, candidate_settings, raw_counts, exclusions,
        )
        require(candidate_file["sha256"] == bindings["candidate_training"]["input"]["sha256"],
                "Training candidate input changed after prepare")
        validation_path = Path(bindings["files"]["validation_index"]["path"])
        validation_cache_path = Path(bindings["validation"]["graph_cache"]["directory"])
        validation_index = load_validation_index(validation_path, data_path, raw_counts, exclusions, tokenizer_config)
        validation_graph_cache, validation_graph_receipt = load_validation_graph_cache(
            validation_path, validation_index, validation_cache_path,
        )
        require(validation_graph_receipt == bindings["validation"]["graph_cache"],
                "Validation graph cache differs from the prepare receipt")
        train_conditions, val_conditions = _verify_condition_train_val(bindings, data_path, validation_index)
        require(len(validation_index["raw_query_indices"]) == EXPECTED_ELIGIBLE_COUNTS["val"],
                "A35 full validation input is not 19,423 eligible queries")

        # A12 is constructed only as a seed-42 parameter-construction reference;
        # its selected checkpoint is never opened or loaded.
        initialization_comparison = _compare_fresh_initializations(parent_model_config, model_config)
        set_seed(42)
        model = _build_fresh_gine_alignment(model_config).to(device)
        require(getattr(model, "spectrum_conditioning", None) is not None
                and model.spectrum_conditioning.mode == "ce_only",
                "A35 resource model did not construct the CE-only branch")
        loader, dataset, fulltrain_receipt, sampler_binding = _make_training_loader(
            config, runtime, data_path, candidate_index, train_conditions, run_root,
        )
        training_loss_weight = float(align_settings["candidate_supervision"]["loss_weight"])
        trainer_dir = workspace / "artifacts" / "trainer_internal"
        trainer_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        trainer_dir.mkdir(mode=0o700, exist_ok=False)
        trainer = _init_candidate_trainer(model, loader, device, trainer_dir, training_loss_weight)
        trainer.device = device
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(align_settings["lr"]),
            weight_decay=float(align_settings["weight_decay"]),
        )
        dataset.set_epoch(1)
        coverage = np.zeros(len(dataset), dtype=np.bool_)
        raw_to_local = {int(raw): offset for offset, raw in enumerate(dataset.raw_query_indices)}
        first_batches = []
        shape_max = {}
        positive_graphs_seen = negative_graphs_seen = query_seen = batches_seen = 0
        natural_queries_verified = natural_expected_negative_graphs = 0
        expected_negative_histogram = _negative_count_histogram([])
        observed_negative_histogram = _negative_count_histogram([])
        expected_sample_digest = hashlib.sha256()
        observed_sample_digest = hashlib.sha256()
        max_batch_shape = None
        resource_stage_timings: dict[str, dict[str, Any]] = {}
        train_scan_started = time.monotonic()
        resource_stage_timings["train_scan"] = {
            "state": "running",
            "started_monotonic_seconds": train_scan_started,
            "scope": RESOURCE_TIMING_SCOPES["train_scan"],
        }
        _write_measure_progress(
            progress_path, "train_scan_started", completed_queries=0,
            expected_queries=len(dataset), batches_scanned=0,
            resource_stage_timings=resource_stage_timings,
        )
        for batch in loader:
            expected_counts = _verify_natural_sampling_batch(
                batch, candidate_index, expected_sample_digest, observed_sample_digest,
            )
            record = _batch_shape_record(batch)
            require(expected_counts == (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist(),
                    "A35 sampler replay and batch shape counts differ")
            raws = batch.raw_query_indices.numpy()
            positions = []
            for raw in raws.tolist():
                require(int(raw) in raw_to_local, "A35 training batch refers to a non-training raw query")
                positions.append(raw_to_local[int(raw)])
            require(not coverage[positions].any(), "A35 full train scan duplicated a query")
            coverage[positions] = True
            query_seen += record["queries"]
            positive_graphs_seen += record["positive_graphs"]
            negative_graphs_seen += record["negative_graphs"]
            natural_queries_verified += len(expected_counts)
            natural_expected_negative_graphs += sum(expected_counts)
            for count in expected_counts:
                expected_negative_histogram[str(count)] += 1
            for count, frequency in record["negative_count_histogram"].items():
                observed_negative_histogram[count] += frequency
            batches_seen += 1
            _update_shape_maximum(shape_max, record)
            if (max_batch_shape is None or
                    record["positive_total_nodes"] + record["negative_total_nodes"] >
                    max_batch_shape["positive_total_nodes"] + max_batch_shape["negative_total_nodes"]):
                max_batch_shape = dict(record)
            if len(first_batches) < 2:
                first_batches.append(batch)
            if query_seen % 4096 == 0 or query_seen == len(dataset):
                _write_measure_progress(
                    progress_path, "train_scan_running", completed_queries=query_seen,
                    expected_queries=len(dataset), batches_scanned=batches_seen,
                    resource_stage_timings=resource_stage_timings,
                )
        require(bool(coverage.all()) and query_seen == EXPECTED_ELIGIBLE_COUNTS["train"],
                "A35 resource scan did not visit every eligible training query exactly once")
        require(natural_queries_verified == query_seen
                and natural_expected_negative_graphs == negative_graphs_seen
                and expected_negative_histogram == observed_negative_histogram
                and expected_sample_digest.digest() == observed_sample_digest.digest()
                and _valid_negative_count_histogram(
                    expected_negative_histogram, queries=query_seen, total=natural_expected_negative_graphs,
                ), "A35 all-query natural sampler evidence differs from the observed training batches")
        require(len(first_batches) == 2 and all(int(batch.anchor[0].shape[0]) == 128 for batch in first_batches),
                "A35 needs two complete natural batch128 training steps")
        require(positive_graphs_seen == query_seen,
                "A35 training scan did not retain one positive graph per query")
        require(max_batch_shape is not None and shape_max.get("token_width", 100) == 100,
                "A35 full training scan has no maximum-shape record")
        train_scan_completed = time.monotonic()
        resource_stage_timings["train_scan"] = {
            "state": "complete",
            "started_monotonic_seconds": train_scan_started,
            "completed_monotonic_seconds": train_scan_completed,
            "elapsed_seconds": train_scan_completed - train_scan_started,
            "scope": RESOURCE_TIMING_SCOPES["train_scan"],
        }
        _write_measure_progress(
            progress_path, "natural_scan_complete", completed_queries=query_seen,
            expected_queries=query_seen, batches_scanned=batches_seen,
            resource_stage_timings=resource_stage_timings,
        )

        trainer._candidate_seen = torch.zeros(len(dataset), dtype=torch.long)
        trainer._candidate_counts = torch.zeros(len(dataset), dtype=torch.long)
        trainer._candidate_sample_hash = hashlib.sha256()
        trainer._candidate_loss_sum = 0.0
        trainer._candidate_query_order = []
        trainer._candidate_batch_sizes = []
        trainer._adduct_order_hash = hashlib.sha256()
        trainer._condition_order_hash = hashlib.sha256()
        trainer._partition_order_hash = hashlib.sha256()
        trainer._distillation_loss_sum = 0.0
        actual_step_losses = []
        _write_measure_progress(
            progress_path, "canonical_step_started", completed_queries=query_seen,
            expected_queries=query_seen, batches_scanned=batches_seen,
            resource_stage_timings=resource_stage_timings,
        )
        for step, batch in enumerate(first_batches, 1):
            step_key = f"canonical_step_{step}"
            step_started = time.monotonic()
            resource_stage_timings[step_key] = {
                "state": "running",
                "started_monotonic_seconds": step_started,
                "scope": RESOURCE_TIMING_SCOPES[step_key],
            }
            _write_measure_progress(
                progress_path, f"{step_key}_started", completed_queries=query_seen,
                expected_queries=query_seen, batches_scanned=batches_seen,
                resource_stage_timings=resource_stage_timings,
            )
            optimizer.zero_grad(set_to_none=True)
            loss, query_count = trainer.training_batch_loss(batch)
            require(query_count == 128 and bool(torch.isfinite(loss)),
                    "A35 canonical full-batch resource step was incomplete/non-finite")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            require(bool(torch.isfinite(torch.as_tensor(gradient_norm))),
                    "A35 canonical training step produced a non-finite gradient norm")
            actual_step_losses.append(float(loss.detach().cpu()))
            torch.cuda.synchronize(device)
            step_completed = time.monotonic()
            resource_stage_timings[step_key] = {
                "state": "complete",
                "started_monotonic_seconds": step_started,
                "completed_monotonic_seconds": step_completed,
                "elapsed_seconds": step_completed - step_started,
                "scope": RESOURCE_TIMING_SCOPES[step_key],
            }
            _write_measure_progress(
                progress_path, f"{step_key}_complete", completed_queries=query_seen,
                expected_queries=query_seen, batches_scanned=batches_seen,
                resource_stage_timings=resource_stage_timings,
            )
        require(len(actual_step_losses) == 2, "A35 canonical resource measurement did not perform two optimizer steps")
        torch.cuda.synchronize(device)
        _write_measure_progress(
            progress_path, "canonical_step_complete", completed_queries=query_seen,
            expected_queries=query_seen, batches_scanned=batches_seen,
            resource_stage_timings=resource_stage_timings,
        )

        shape_bounds = bindings["shape_bounds"]
        pressure_record = {"state": "pending", "reason": "No complete audited training-candidate graph-cache shape bound"}
        if shape_bounds.get("representative_graphs"):
            pressure_started = time.monotonic()
            resource_stage_timings["synthetic_pressure"] = {
                "state": "running",
                "started_monotonic_seconds": pressure_started,
                "scope": RESOURCE_TIMING_SCOPES["synthetic_pressure"],
            }
            _write_measure_progress(
                progress_path, "synthetic_pressure_started", completed_queries=query_seen,
                expected_queries=query_seen, batches_scanned=batches_seen,
                resource_stage_timings=resource_stage_timings,
            )
            archive_path = Path(shape_bounds["representative_graphs"]["path"])
            from torch_geometric.data import Data

            if sha256_file(archive_path) != shape_bounds["representative_graphs"]["sha256"]:
                raise ProbeError("Maximum-shape representative archive changed after prepare")
            with np.load(archive_path, allow_pickle=False) as archive:
                nodes_x = torch.as_tensor(archive["node_x"].copy(), dtype=torch.long)
                edges = torch.as_tensor(archive["edge_edge_index"].copy(), dtype=torch.long)
                edge_attr = torch.as_tensor(archive["edge_edge_attr"].copy(), dtype=torch.long)
                size_features = torch.as_tensor(archive["node_graph_size_features"].copy(), dtype=torch.float32)
            max_nodes = int(shape_bounds["max_nodes"])
            max_edges = int(shape_bounds["max_edges"])
            require(nodes_x.shape[0] == max_nodes and edges.shape[1] == max_edges
                    and edge_attr.shape[0] == max_edges,
                    "Maximum-shape archive dimensions differ from full-cache scan bounds")
            if edges.numel():
                edges = torch.remainder(edges, max_nodes)
            pressure_graph = Data(x=nodes_x, edge_index=edges, edge_attr=edge_attr,
                                  graph_size_features=size_features)
            model.train()
            pressure_record = _pressure_step(model, trainer, optimizer, first_batches[0], pressure_graph, device)
            torch.cuda.synchronize(device)
            pressure_record["bound"] = {"max_nodes": max_nodes, "max_edges": max_edges,
                                         "training_cache_molecules": shape_bounds["sources"][0]["molecules"],
                                         "validation_cache_molecules": shape_bounds["sources"][1]["molecules"],
                                         "construction": "componentwise maximum nodes/edges; edge indices reduced modulo max_nodes"}
            del pressure_graph
            pressure_completed = time.monotonic()
            resource_stage_timings["synthetic_pressure"] = {
                "state": "complete",
                "started_monotonic_seconds": pressure_started,
                "completed_monotonic_seconds": pressure_completed,
                "elapsed_seconds": pressure_completed - pressure_started,
                "scope": RESOURCE_TIMING_SCOPES["synthetic_pressure"],
            }
            _write_measure_progress(
                progress_path, "synthetic_pressure_complete", completed_queries=query_seen,
                expected_queries=query_seen, batches_scanned=batches_seen,
                resource_stage_timings=resource_stage_timings,
            )
        else:
            _write_measure_progress(
                progress_path, "synthetic_pressure_unavailable", completed_queries=query_seen,
                expected_queries=query_seen, batches_scanned=batches_seen,
                resource_stage_timings=resource_stage_timings,
            )

        # Round-trip only a resource-probe state dict; it carries no selection,
        # optimizer, epoch, or reusable formal checkpoint metadata.
        state_path = run_root / "artifacts" / "resource_only_model_state.pt"
        reload_started = time.monotonic()
        resource_stage_timings["save_reload"] = {
            "state": "running",
            "started_monotonic_seconds": reload_started,
            "scope": RESOURCE_TIMING_SCOPES["save_reload"],
        }
        _write_measure_progress(
            progress_path, "save_reload_started", completed_queries=query_seen,
            expected_queries=query_seen, batches_scanned=batches_seen,
            resource_stage_timings=resource_stage_timings,
        )
        resource_model_state = _roundtrip_resource_model_state(model, state_path)
        torch.cuda.synchronize(device)
        reload_completed = time.monotonic()
        resource_stage_timings["save_reload"] = {
            "state": "complete",
            "started_monotonic_seconds": reload_started,
            "completed_monotonic_seconds": reload_completed,
            "elapsed_seconds": reload_completed - reload_started,
            "scope": RESOURCE_TIMING_SCOPES["save_reload"],
        }
        _write_measure_progress(
            progress_path, "save_reload_complete", completed_queries=query_seen,
            expected_queries=query_seen, batches_scanned=batches_seen,
            resource_stage_timings=resource_stage_timings,
        )
        cuda_memory = _cuda_memory_report(torch, device)
        elapsed = time.monotonic() - started
        report = {
            "schema": SCHEMA,
            "phase": "measure",
            "state": "complete",
            "run_root": str(run_root),
            "guard_output_dir": str(Path(args.guard_output_dir).expanduser().resolve()),
            "resource_workspace": str(workspace),
            "guard_context": guard_context,
            "payload_command": payload_command,
            "payload_command_sha256": payload_command_sha256,
            "gpu_binding": gpu_binding_record,
            "preflight": preflight_receipt,
            "runtime_recipe_binding": runtime_recipe_binding,
            "preflight_bindings": preflight["binding_check"],
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "gpu_memory": cuda_memory,
            "resource_stage_timings": resource_stage_timings,
            "resource_timing_scopes": dict(RESOURCE_TIMING_SCOPES),
            "canonical_optimizer_step_scope": CANONICAL_STEP_TIMING_SCOPE,
            "loader_protocol": LOADER_PROTOCOL,
            "sampler": sampler_binding,
            "train_scan": {
                "state": "complete_full_training_query_scan",
                "sampling_epoch": 1,
                "seed": 42,
                "queries": query_seen,
                "unique_queries": int(coverage.sum()),
                "batches": batches_seen,
                "positive_graphs": positive_graphs_seen,
                "natural_negative_graphs": negative_graphs_seen,
                "negative_count_budget": LOADER_PROTOCOL["negative_count"],
                "natural_sampling": {
                    "state": "verified_all_query_training_candidate_index_sample",
                    "protocol": "TrainingCandidateIndex.sample(raw_query_index, negative_count=16, seed=42, epoch=1)",
                    "negative_count_budget": LOADER_PROTOCOL["negative_count"],
                    "seed": 42,
                    "epoch": 1,
                    "candidate_index_sha256": candidate_index.provenance["sha256"],
                    "candidate_indices_and_source_positions_matched": True,
                    "expected_all_query": {
                        "queries": natural_queries_verified,
                        "negative_graphs": natural_expected_negative_graphs,
                        "negative_count_histogram": expected_negative_histogram,
                        "sample_binding_sha256": expected_sample_digest.hexdigest(),
                    },
                    "observed_all_query": {
                        "queries": query_seen,
                        "negative_graphs": negative_graphs_seen,
                        "negative_count_histogram": observed_negative_histogram,
                        "sample_binding_sha256": observed_sample_digest.hexdigest(),
                    },
                    "maximum_negative_count": max(
                        count for count in range(LOADER_PROTOCOL["negative_count"] + 1)
                        if observed_negative_histogram[str(count)] > 0
                    ),
                },
                "actual_sampled_epoch_only": True,
                "does_not_bound_future_epoch_negative_draws": True,
                "maximum_batch_shape": max_batch_shape,
                "maximum_observed_shapes": shape_max,
                "maximum_valid_token_count": shape_max.get("maximum_valid_tokens_per_query"),
                "candidate_index_sha256": candidate_index.provenance["sha256"],
            },
            "shape_bounds": shape_bounds,
            "maximum_shape_pressure": pressure_record,
            "training_steps": {
                "state": "complete_two_canonical_optimizer_steps",
                "canonical_steps": 2,
                "canonical_batch_queries": [128, 128],
                "canonical_batch_natural_negative_graphs": [
                    int(batch.negative_ptr[-1]) for batch in first_batches
                ],
                "canonical_batch_negative_count_histograms": [
                    _negative_count_histogram(
                        (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist(),
                    ) for batch in first_batches
                ],
                "losses_resource_only": actual_step_losses,
                "stress_optimizer_steps": int(pressure_record.get("optimizer_step") is True),
                "no_epoch_metrics_or_selection": True,
            },
            "fresh_initialization_comparison": initialization_comparison,
            "resource_model_state": resource_model_state,
            "validation_prepared": {
                "eligible_queries": len(validation_index["raw_query_indices"]),
                "molecules": len(validation_index["mol_smiles"]),
                "graph_cache_manifest_sha256": validation_graph_receipt["manifest_sha256"],
                "condition_provenance": val_conditions.provenance,
                "full_validation_runs_in_separate_guarded_phase": True,
            },
            "phase_deadline_seconds": args.deadline_seconds,
            "elapsed_seconds": elapsed,
            "worker_registration_expectation": LOADER_PROTOCOL["num_workers"],
            "test_payload_loaded": False,
            "test_evaluated": False,
            "selection_metrics_consumed": False,
            "formal_checkpoint_written": False,
            "checkpoint_promotable": False,
        }
        write_json_exclusive(output_file, report)
        write_progress(progress_path, {"phase": "measure", "state": "complete",
                                       "completed_queries": query_seen, "expected_queries": query_seen,
                                       "batches_scanned": batches_seen,
                                       "resource_stage_timings": resource_stage_timings,
                                       "resource_timing_scopes": dict(RESOURCE_TIMING_SCOPES)})
        return report


def full_validation_phase(args) -> dict[str, Any]:
    """Freshly encode every validation molecule/query without writing ranks or scores."""
    guard_context = validate_guard_context("full-validation")
    require(args.device == "cuda:0", "A35 full validation must keep its immutable logical device cuda:0")
    payload_command, payload_command_sha256 = _resource_cli_identity()
    expected_gpu_uuid = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_UUID")
    require(isinstance(expected_gpu_uuid, str) and expected_gpu_uuid.startswith("GPU-"),
            "A35 full validation has no admitted physical GPU UUID")
    current_gpu_binding, gpu_binding_record = _validate_gpu_binding_receipt(
        args.guard_output_dir,
        phase="full-validation",
        guard_context=guard_context,
        payload_command_sha256=payload_command_sha256,
        device=args.device,
        expected_uuid=expected_gpu_uuid,
    )
    run_root = Path(args.run_root).expanduser().resolve(strict=True)
    bindings, _ = _verify_prepare_binding(run_root)
    measure_report, _measure_seal = _verify_sealed_phase(run_root, "measure")
    require(measure_report.get("state") == "complete"
            and measure_report.get("resource_model_state", {}).get("promotable") is False,
            "A35 measure phase has no complete resource-only model state")
    measure_gpu_binding = _verify_stage_gpu_binding(measure_report, "measure")
    require(
        measure_gpu_binding["physical_index"] == current_gpu_binding["physical_index"]
        and measure_gpu_binding["physical_uuid"] == current_gpu_binding["physical_uuid"],
        "A35 measure and full validation must use the same admitted physical GPU UUID",
    )
    output_file = require_new_phase_file(_stage_file(run_root, "full-validation"))
    workspace = _new_guard_resource_workspace(args.guard_output_dir)
    _configure_runtime_dirs(workspace, "full-validation")
    progress_path = workspace / "progress" / "full-validation.json"
    write_progress(progress_path, {"phase": "full-validation", "state": "running",
                                   "completed_queries": 0, "expected_queries": EXPECTED_ELIGIBLE_COUNTS["val"]})
    started = time.monotonic()
    with bounded_deadline(args.deadline_seconds, maximum_seconds=7200, phase="full-validation"):
        import torch

        from SpecEmbedding.utils.retrieval_validation import (
            AlignmentRetrievalValidator,
            load_validation_graph_cache,
            load_validation_index,
        )

        require(args.device in ("cuda:0", "cuda:1"),
                "A35 complete validation requires an explicit cuda:0 or cuda:1 device")
        require(torch.cuda.is_available(), "A35 full validation cannot fall back to CPU")
        device = torch.device(args.device)
        _reset_cuda_peak_memory_tracking(torch, device)
        preflight_receipt, preflight = _load_preflight(
            Path(args.preflight_manifest).expanduser().resolve(strict=True), bindings,
        )
        runtime = preflight["runtime_config"]
        _runtime_alignment_settings(runtime)
        model_config, _ = _assert_model_recipe(runtime, bindings)
        runtime_recipe_binding = _preflight_recipe_binding(preflight_receipt, runtime, args.device)
        measure_recipe_binding = measure_report.get("runtime_recipe_binding")
        require(isinstance(measure_recipe_binding, Mapping),
                "A35 measurement lacks the sealed preflight/runtime recipe binding")
        _require_same_preflight_recipe(measure_recipe_binding, runtime_recipe_binding)
        data_path = Path(bindings["dataset"]["prepared_source"]["directory"]).resolve()
        validation_path = Path(bindings["files"]["validation_index"]["path"])
        validation_index = load_validation_index(
            validation_path, data_path, EXPECTED_RAW_COUNTS, EXPECTED_EXCLUSIONS,
            bindings["dataset"]["tokenizer_config"],
        )
        require(len(validation_index["raw_query_indices"]) == EXPECTED_ELIGIBLE_COUNTS["val"],
                "A35 validation input does not contain exactly 19,423 eligible queries")
        validation_graph_cache, graph_receipt = load_validation_graph_cache(
            validation_path, validation_index,
            Path(bindings["validation"]["graph_cache"]["directory"]),
        )
        require(graph_receipt == bindings["validation"]["graph_cache"],
                "A35 validation graph cache changed after prepare")
        val_conditions = _verify_condition_train_val(bindings, data_path, validation_index)[1]
        state_path = Path(measure_report["resource_model_state"]["file"]["path"])
        require(sha256_file(state_path) == measure_report["resource_model_state"]["file"]["sha256"],
                "A35 resource-only model state changed before complete validation")
        model = _build_fresh_gine_alignment(model_config).to(device)
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        require(_tensor_state_sha256(model.state_dict()) == measure_report["resource_model_state"]["tensor_state_sha256"],
                "A35 validation model state differs from the measured resource-only state")
        retrieval_config = runtime["retrieval_validation"]
        require(retrieval_config.get("num_workers") == LOADER_PROTOCOL["num_workers"],
                "A35 validation changed its four molecule workers")
        retrieval_settings = SimpleNamespace(**dict(retrieval_config))
        validator = AlignmentRetrievalValidator(
            validation_index, retrieval_settings, output_dir=None,
            graph_cache=validation_graph_cache,
            spectrum_condition_metadata=val_conditions,
        )
        # This re-encodes all cached molecules and every eligible validation query.
        # Returned metrics are discarded and cannot enter selection or a checkpoint.
        metrics = validator(model, device, epoch=1, stage="resource_probe")
        require(isinstance(metrics, Mapping), "A35 complete validation returned no metrics receipt")
        require(validation_index["raw_query_indices"] == list(range(EXPECTED_RAW_COUNTS["val"]))
                or len(validation_index["raw_query_indices"]) == EXPECTED_ELIGIBLE_COUNTS["val"],
                "A35 complete validation query-order audit is invalid")
        cuda_memory = _cuda_memory_report(torch, device)
        elapsed = time.monotonic() - started
        report = {
            "schema": SCHEMA,
            "phase": "full-validation",
            "state": "complete",
            "run_root": str(run_root),
            "resource_workspace": str(workspace),
            "guard_output_dir": str(Path(args.guard_output_dir).expanduser().resolve()),
            "guard_context": guard_context,
            "payload_command": payload_command,
            "payload_command_sha256": payload_command_sha256,
            "gpu_binding": gpu_binding_record,
            "preflight": preflight_receipt,
            "runtime_recipe_binding": runtime_recipe_binding,
            "device": str(device),
            "gpu_memory": cuda_memory,
            "eligible_queries": len(validation_index["raw_query_indices"]),
            "expected_eligible_queries": EXPECTED_ELIGIBLE_COUNTS["val"],
            "molecules_freshly_encoded": len(validation_index["mol_smiles"]),
            "validation_graph_cache": graph_receipt,
            "spectrum_condition_provenance": val_conditions.provenance,
            "resource_model_state_sha256": measure_report["resource_model_state"]["file"]["sha256"],
            "validator_output_dir": None,
            "scores_or_ranks_written": False,
            "metrics_written_or_returned_for_selection": False,
            "metrics_keys_observed_only": sorted(str(key) for key in metrics),
            "selection_metrics_consumed": False,
            "test_payload_loaded": False,
            "test_evaluated": False,
            "checkpoint_written": False,
            "checkpoint_promotable": False,
            "worker_registration_expectation": LOADER_PROTOCOL["num_workers"],
            "phase_deadline_seconds": args.deadline_seconds,
            "elapsed_seconds": elapsed,
        }
        write_json_exclusive(output_file, report)
        write_progress(progress_path, {"phase": "full-validation", "state": "complete",
                                       "completed_queries": EXPECTED_ELIGIBLE_COUNTS["val"],
                                       "expected_queries": EXPECTED_ELIGIBLE_COUNTS["val"]})
        return report


def _scan_guard_snapshots(path: Path, *, max_file_bytes: int = 512 * MIB) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink(), f"Guard has no task-wide RSS snapshots: {path}")
    require(path.stat().st_size <= max_file_bytes, "Guard snapshots exceed the bounded audit read limit")
    count = 0
    peak_rss = peak_pss = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            require(isinstance(row, dict), "Malformed guard snapshot row")
            rss = row.get("task_rss_bytes")
            pss = row.get("task_pss_bytes")
            if type(rss) is int:
                peak_rss = rss if peak_rss is None else max(peak_rss, rss)
            if type(pss) is int:
                peak_pss = pss if peak_pss is None else max(peak_pss, pss)
            count += 1
    require(count > 0 and peak_rss is not None, "Guard snapshots contain no task-wide RSS measurements")
    return {"snapshot_rows": count, "peak_task_rss_bytes": peak_rss, "peak_task_pss_bytes": peak_pss,
            "snapshots": json_file_record(path)}


def validate_guard_terminal_receipt(
    phase: str,
    stage_report: Mapping[str, Any],
    guard_directory: str | Path,
) -> dict[str, Any]:
    supplied_directory = Path(guard_directory).expanduser()
    require(not supplied_directory.is_symlink(), "Outer task-memory guard directory cannot be a symlink")
    directory = supplied_directory.resolve(strict=True)
    require(stage_report.get("guard_output_dir") == str(directory),
            "Phase report names a different outer guard output directory")
    receipt_path = directory / "receipt.json"
    receipt = _read_json_object(receipt_path, f"{phase} task-memory guard receipt")
    context = stage_report.get("guard_context")
    identity = receipt.get("main_identity")
    require(isinstance(context, Mapping)
            and type(context.get("pid")) is int and context["pid"] > 0
            and type(context.get("starttime")) is int and context["starttime"] > 0
            and type(context.get("session_id")) is int and context["session_id"] == context["pid"]
            and isinstance(identity, Mapping) and {"pid", "starttime", "sid"} <= set(identity)
            and type(identity.get("pid")) is int and identity["pid"] == context["pid"]
            and type(identity.get("starttime")) is int and identity["starttime"] == context["starttime"]
            and type(identity.get("sid")) is int and identity["sid"] == context["session_id"],
            f"{phase} guard terminal receipt main identity differs from the resource CLI identity")
    expected = phase_budget(phase)
    require(receipt.get("receipt_type") == "process_boundary_terminal"
            and receipt.get("terminal_state") == "completed"
            and receipt.get("payload_exit_code") == 0
            and receipt.get("cleanup_verified") is True
            and receipt.get("guards_intact") is True
            and receipt.get("exec_permitted") is True
            and receipt.get("training_completion_claim") is False,
            f"{phase} outer guard did not report a clean resource-only completion")
    require(budget_from_guard_receipt(receipt) == expected,
            f"{phase} outer guard receipt records a different resource budget")
    command = stage_report.get("payload_command")
    payload_command_sha = stage_report.get("payload_command_sha256")
    require(isinstance(command, list) and command
            and payload_command_sha == sha256_json(command),
            f"{phase} resource CLI argv does not match its own payload command hash")
    guard_payload_command_sha = receipt.get("command_sha256")
    require(isinstance(guard_payload_command_sha, str) and len(guard_payload_command_sha) == 64,
            f"{phase} task-memory guard receipt has no command hash")
    minimum_workers = LOADER_PROTOCOL["num_workers"] if phase in ("measure", "full-validation") else 0
    require(type(receipt.get("worker_registration_count")) is int
            and receipt["worker_registration_count"] >= minimum_workers,
            f"{phase} guard did not observe the required protected DataLoader workers")
    memory = _scan_guard_snapshots(directory / "snapshots.jsonl")
    require(memory["peak_task_rss_bytes"] <= expected["task_rss_stop_bytes"],
            f"{phase} observed task RSS exceeds the configured stop threshold")
    return {
        "state": "verified_guard_terminal_receipt",
        "phase": phase,
        "guard_receipt": json_file_record(receipt_path),
        "guard_payload_command_sha256": guard_payload_command_sha,
        "payload_command_sha256": payload_command_sha,
        "budget": expected,
        "worker_registration_count": receipt["worker_registration_count"],
        "memory_observation": memory,
        "limitations": receipt.get("limitations"),
    }


def _verify_stage_preflight(stage: Mapping[str, Any], bindings: Mapping[str, Any]) -> dict[str, Any]:
    phase = stage.get("phase")
    require(phase in ("measure", "full-validation"), "Only GPU phases bind a formal A35 preflight")
    receipt = stage.get("preflight")
    require(isinstance(receipt, Mapping) and set(receipt) == {"path", "sha256"},
            f"A35 {phase} report lacks its preflight manifest binding")
    preflight_path = Path(str(receipt["path"])).expanduser()
    require(not preflight_path.is_symlink(), "A35 preflight manifest cannot be a symlink")
    preflight_path = preflight_path.resolve(strict=True)
    actual_record = {"path": str(preflight_path), "sha256": sha256_file(preflight_path)}
    require(actual_record == dict(receipt), f"A35 {phase} preflight manifest changed after execution")
    current_receipt, loaded = _load_preflight(preflight_path, bindings)
    runtime = loaded["runtime_config"]
    _runtime_alignment_settings(runtime)
    _assert_model_recipe(runtime, bindings)
    device = stage.get("device")
    recipe_binding = _preflight_recipe_binding(current_receipt, runtime, device)
    require(stage.get("runtime_recipe_binding") == recipe_binding,
            f"A35 {phase} stage report runtime recipe differs from its current preflight")
    return recipe_binding


def _verify_sealed_phase(
    run_root: Path,
    phase: str,
    *,
    require_external_deadline: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay every content and identity binding before trusting a phase seal."""
    require(phase in PHASES, f"Unknown sealed A35 phase: {phase}")
    root = run_root.resolve(strict=True)
    stage_path, seal_path = _stage_file(root, phase), _stage_binding_file(root, phase)
    stage = _read_json_object(stage_path, f"A35 {phase} stage report")
    seal = _read_json_object(seal_path, f"A35 {phase} phase seal")
    require(stage.get("schema") == SCHEMA and stage.get("phase") == phase
            and stage.get("state") == "complete" and stage.get("run_root") == str(root),
            f"A35 {phase} stage report is not a complete report for this run root")
    require(seal.get("schema") == SCHEMA and seal.get("state") == "verified_guard_terminal_receipt"
            and seal.get("phase") == phase and seal.get("run_root") == str(root),
            f"A35 {phase} seal has an invalid state, phase, schema, or run root")
    stage_record = json_file_record(stage_path)
    require(seal.get("phase_report") == stage_record,
            f"A35 {phase} stage report changed after it was sealed")

    guard_dir_text = stage.get("guard_output_dir")
    require(isinstance(guard_dir_text, str) and guard_dir_text,
            f"A35 {phase} stage report has no guard output directory")
    fresh_guard = validate_guard_terminal_receipt(phase, stage, guard_dir_text)
    guard_fields = (
        "guard_receipt", "guard_payload_command_sha256", "payload_command_sha256", "budget",
        "worker_registration_count", "memory_observation", "limitations",
    )
    require(all(seal.get(key) == fresh_guard.get(key) for key in guard_fields),
            f"A35 {phase} seal does not match its current task-memory guard receipt and snapshots")

    deadline = seal.get("deadline_binding")
    if isinstance(deadline, Mapping) and deadline.get("state") == "missing":
        require(set(deadline) == {"state", "reason"}
                and deadline.get("reason") == "No identity-bound external deadline receipt was supplied",
                f"A35 {phase} missing-deadline seal is malformed")
        require(not require_external_deadline,
                f"A35 {phase} has no required identity-bound external deadline receipt")
    else:
        require(isinstance(deadline, Mapping)
                and deadline.get("state") == "verified_external_deadline_receipt"
                and isinstance(deadline.get("receipt"), Mapping),
                f"A35 {phase} seal has no verified external deadline binding")
        receipt_record = deadline["receipt"]
        require(set(receipt_record) == {"path", "bytes", "sha256"},
                f"A35 {phase} deadline receipt record is malformed")
        deadline_path = Path(str(receipt_record["path"])).expanduser()
        require(not deadline_path.is_symlink(), "A35 external deadline receipt cannot be a symlink")
        require(json_file_record(deadline_path) == dict(receipt_record),
                f"A35 {phase} external deadline receipt changed after sealing")
        fresh_deadline = validate_deadline_receipt(
            phase, stage, guard_dir_text, deadline_path,
        )
        require(dict(deadline) == fresh_deadline,
                f"A35 {phase} seal does not match the current external deadline receipt")

    if phase in ("measure", "full-validation"):
        _verify_stage_preflight(stage, _read_json_object(root / "bindings.json", "A35 prepare bindings"))
        _verify_stage_gpu_binding(stage, phase)
    return stage, seal


def validate_deadline_receipt(
    phase: str,
    stage_report: Mapping[str, Any],
    guard_directory: str | Path,
    receipt_path: str | Path,
) -> dict[str, Any]:
    """Verify the external controller's identity-bound hard-deadline record."""
    require(phase in PHASES, f"Unknown phase for external deadline receipt: {phase}")
    supplied_path = Path(receipt_path).expanduser()
    require(not supplied_path.is_symlink(), "External deadline receipt cannot be a symlink")
    path = supplied_path.resolve(strict=True)
    require(path.is_file() and path.stat().st_size <= MIB,
            "External deadline receipt must be a small regular JSON file")
    receipt = _read_json_object(path, "A35 external phase-deadline receipt")
    required_keys = {
        "schema", "phase", "state", "supervisor", "budget_seconds", "elapsed_monotonic_seconds",
        "timed_out", "completed_before_deadline", "phase_start_marker", "completed_monotonic_seconds",
        "admission_started_monotonic_seconds", "admission_completed_monotonic_seconds", "resource_cli",
        "guard_payload_command_sha256", "guard_receipt", "guard_terminal",
    }
    require(set(receipt) == required_keys, "External deadline receipt fields do not match the A35 schema")
    require(receipt.get("schema") == "a35-phase-deadline-receipt-v1"
            and receipt.get("phase") == phase
            and receipt.get("state") == "completed_before_deadline"
            and receipt.get("timed_out") is False
            and receipt.get("completed_before_deadline") is True,
            "External supervisor did not attest completion before the A35 phase deadline")
    seconds = stage_report.get("phase_deadline_seconds")
    require(type(seconds) is int and seconds > 0 and receipt.get("budget_seconds") == seconds,
            "External deadline receipt uses a different phase deadline")
    elapsed = receipt.get("elapsed_monotonic_seconds")
    require(type(elapsed) in (int, float) and math.isfinite(float(elapsed)) and 0 <= elapsed < seconds,
            "External supervisor elapsed time is invalid or reached the deadline")
    expected_marker = "payload_started" if phase == "prepare" else "compute_started"
    marker = receipt.get("phase_start_marker")
    marker_keys = {"name", "path", "sha256", "pid", "starttime", "command_sha256", "monotonic_seconds"}
    require(isinstance(marker, Mapping) and set(marker) == marker_keys
            and marker.get("name") == expected_marker,
            "External deadline receipt uses a malformed or incorrect phase-start marker")
    marker_path_input = Path(str(marker.get("path"))).expanduser()
    require(not marker_path_input.is_symlink(), "A35 phase-start marker cannot be a symlink")
    marker_path = marker_path_input.resolve(strict=True)
    require(marker_path.is_file() and marker_path.stat().st_size <= MIB
            and marker.get("sha256") == sha256_file(marker_path),
            "External phase-start marker file is missing or its SHA-256 changed")
    marker_document = _read_json_object(marker_path, "A35 external phase-start marker")
    marker_document_keys = {"name", "pid", "starttime", "command_sha256", "monotonic_seconds"}
    require(set(marker_document) == marker_document_keys
            and all(marker_document[key] == marker[key] for key in marker_document_keys),
            "External phase-start marker content differs from its receipt binding")
    started = marker.get("monotonic_seconds")
    completed = receipt.get("completed_monotonic_seconds")
    require(type(started) in (int, float) and math.isfinite(float(started))
            and type(completed) in (int, float) and math.isfinite(float(completed))
            and completed >= started,
            "External phase start/completion monotonic markers are invalid")
    supervisor = receipt.get("supervisor")
    require(isinstance(supervisor, Mapping) and set(supervisor) == {"pid", "starttime"}
            and type(supervisor.get("pid")) is int and supervisor["pid"] > 0
            and type(supervisor.get("starttime")) is int and supervisor["starttime"] > 0,
            "External deadline receipt lacks a positive supervisor PID/starttime binding")

    payload = receipt.get("resource_cli")
    guard_context = stage_report.get("guard_context")
    command_sha = stage_report.get("payload_command_sha256")
    require(isinstance(payload, Mapping) and set(payload) == {"pid", "starttime", "command_sha256"}
            and isinstance(guard_context, Mapping)
            and type(payload.get("pid")) is int and payload["pid"] == guard_context.get("pid")
            and type(payload.get("starttime")) is int and payload["starttime"] == guard_context.get("starttime")
            and isinstance(command_sha, str) and command_sha == sha256_json(stage_report.get("payload_command"))
            and payload.get("command_sha256") == command_sha,
            "External deadline receipt is not bound to the actual resource CLI PID/starttime/argv")
    require(marker.get("pid") == payload["pid"] and marker.get("starttime") == payload["starttime"]
            and marker.get("command_sha256") == command_sha,
            "External phase-start marker is not bound to the actual resource CLI identity and argv")

    admission_started = receipt.get("admission_started_monotonic_seconds")
    admission_completed = receipt.get("admission_completed_monotonic_seconds")
    if phase == "prepare":
        require(admission_started is None and admission_completed is None,
                "CPU prepare phase must not claim GPU admission timing")
    else:
        require(type(admission_started) in (int, float) and math.isfinite(float(admission_started))
                and type(admission_completed) in (int, float) and math.isfinite(float(admission_completed))
                and admission_completed >= admission_started and started >= admission_completed,
                "GPU admission must finish before the A35 compute deadline starts")
    measured_elapsed = float(completed) - float(started)
    require(math.isclose(float(elapsed), measured_elapsed, rel_tol=1e-9, abs_tol=1e-6),
            "External deadline elapsed time is not the phase marker interval")
    require(measured_elapsed < seconds,
            "External supervisor elapsed time reached the configured phase deadline")

    supplied_guard_dir = Path(guard_directory).expanduser()
    require(not supplied_guard_dir.is_symlink(), "Outer task-memory guard directory cannot be a symlink")
    guard_dir = supplied_guard_dir.resolve(strict=True)
    supplied_guard_path = guard_dir / "receipt.json"
    require(not supplied_guard_path.is_symlink(), "Outer task-memory guard receipt cannot be a symlink")
    guard_path = supplied_guard_path.resolve(strict=True)
    guard_record = receipt.get("guard_receipt")
    require(isinstance(guard_record, Mapping) and set(guard_record) == {"path", "sha256"}
            and Path(str(guard_record.get("path"))).expanduser().resolve(strict=True) == guard_path
            and guard_record.get("sha256") == sha256_file(guard_path),
            "External deadline receipt is not bound to the actual task-memory guard receipt")
    guard = _read_json_object(guard_path, "A35 task-memory guard receipt")
    guard_payload_command_sha = receipt.get("guard_payload_command_sha256")
    require(isinstance(guard_payload_command_sha, str) and len(guard_payload_command_sha) == 64
            and guard_payload_command_sha == guard.get("command_sha256"),
            "External deadline receipt does not bind the task-memory supervisor command hash")
    expected_terminal = {
        "terminal_state": "completed",
        "payload_exit_code": 0,
        "cleanup_verified": True,
        "guards_intact": True,
    }
    require(receipt.get("guard_terminal") == expected_terminal
            and all(guard.get(key) == value for key, value in expected_terminal.items()),
            "External deadline receipt does not bind a clean zero-exit task-memory terminal state")
    return {
        "state": "verified_external_deadline_receipt",
        "phase": phase,
        "receipt": json_file_record(path),
        "supervisor": dict(supervisor),
        "budget_seconds": seconds,
        "elapsed_monotonic_seconds": float(elapsed),
        "timed_out": False,
        "completed_before_deadline": True,
        "phase_start_marker": dict(marker),
        "completed_monotonic_seconds": float(completed),
        "admission_started_monotonic_seconds": (
            None if admission_started is None else float(admission_started)
        ),
        "admission_completed_monotonic_seconds": (
            None if admission_completed is None else float(admission_completed)
        ),
        "guard_payload_command_sha256": guard_payload_command_sha,
        "resource_cli": dict(payload),
        "guard_receipt": dict(guard_record),
    }


def seal_phase(args) -> dict[str, Any]:
    phase = args.phase
    require(phase in PHASES, f"Unknown phase to seal: {phase}")
    run_root = Path(args.run_root).expanduser().resolve(strict=True)
    output = require_new_phase_file(_stage_binding_file(run_root, phase))
    stage = _read_json_object(_stage_file(run_root, phase), f"A35 {phase} phase")
    require(stage.get("state") == "complete" and stage.get("phase") == phase,
            f"A35 {phase} payload phase is incomplete")
    binding = validate_guard_terminal_receipt(phase, stage, args.guard_output_dir)
    deadline_receipt_path = getattr(args, "deadline_receipt", None)
    if deadline_receipt_path is None:
        deadline_binding = {
            "state": "missing",
            "reason": "No identity-bound external deadline receipt was supplied",
        }
    else:
        deadline_binding = validate_deadline_receipt(
            phase, stage, args.guard_output_dir, deadline_receipt_path,
        )
    result = {"schema": SCHEMA, **binding, "deadline_binding": deadline_binding, "run_root": str(run_root),
              "phase_report": json_file_record(_stage_file(run_root, phase))}
    write_json_exclusive(output, result)
    return result


def audit_resource_only(args) -> dict[str, Any]:
    run_root = Path(args.run_root).expanduser().resolve(strict=True)
    output = require_new_phase_file(run_root / "resource_audit.json")
    bindings, _ = _verify_prepare_binding(run_root, require_external_deadline=False)
    phase_reports = {}
    missing = []
    missing_deadlines = []
    for phase in PHASES:
        stage_path, seal_path = _stage_file(run_root, phase), _stage_binding_file(run_root, phase)
        if not stage_path.is_file() or not seal_path.is_file():
            missing.append(phase)
            missing_deadlines.append(phase)
            continue
        stage, seal = _verify_sealed_phase(
            run_root, phase, require_external_deadline=False,
        )
        deadline_binding = seal.get("deadline_binding")
        if not isinstance(deadline_binding, Mapping) or deadline_binding.get("state") != "verified_external_deadline_receipt":
            missing_deadlines.append(phase)
        phase_reports[phase] = {
            "stage": json_file_record(stage_path),
            "guard_binding": json_file_record(seal_path),
            "deadline_binding": deadline_binding,
            "runtime_recipe_binding": stage.get("runtime_recipe_binding"),
        }
        if phase in ("measure", "full-validation"):
            phase_reports[phase]["gpu_binding"] = _verify_stage_gpu_binding(stage, phase)
            phase_reports[phase]["gpu_binding_receipt"] = dict(stage["gpu_binding"])
    runtime_recipe_ok = False
    same_physical_gpu = False
    if "measure" not in missing and "full-validation" not in missing:
        measure_binding = phase_reports["measure"].get("runtime_recipe_binding")
        validation_binding = phase_reports["full-validation"].get("runtime_recipe_binding")
        require(isinstance(measure_binding, Mapping) and isinstance(validation_binding, Mapping),
                "A35 GPU phase reports lack exact runtime recipe bindings")
        _require_same_preflight_recipe(measure_binding, validation_binding)
        runtime_recipe_ok = True
        measure_gpu = phase_reports["measure"].get("gpu_binding")
        validation_gpu = phase_reports["full-validation"].get("gpu_binding")
        same_physical_gpu = (
            isinstance(measure_gpu, Mapping)
            and isinstance(validation_gpu, Mapping)
            and measure_gpu.get("physical_index") == validation_gpu.get("physical_index")
            and measure_gpu.get("physical_uuid") == validation_gpu.get("physical_uuid")
            and measure_gpu.get("logical_device") == validation_gpu.get("logical_device") == "cuda:0"
            and measure_gpu.get("min_free_mib") == validation_gpu.get("min_free_mib")
                == GPU_ADMISSION_MIN_FREE_MIB
        )
    gpu_binding = None
    if same_physical_gpu:
        measure_gpu = phase_reports["measure"]["gpu_binding"]
        gpu_binding = {
            "state": "verified_same_physical_gpu",
            "physical_index": measure_gpu["physical_index"],
            "gpu_uuid": measure_gpu["physical_uuid"],
            "logical_device": measure_gpu["logical_device"],
            "min_free_mib": measure_gpu["min_free_mib"],
            "measure_receipt": phase_reports["measure"]["gpu_binding_receipt"],
            "full_validation_receipt": phase_reports["full-validation"]["gpu_binding_receipt"],
        }
    measure = _read_json_object(_stage_file(run_root, "measure"), "A35 measure phase") if "measure" not in missing else {}
    full_validation = (_read_json_object(_stage_file(run_root, "full-validation"), "A35 full validation phase")
                       if "full-validation" not in missing else {})
    measure_gpu_memory_ok = _valid_cuda_memory_report(measure.get("gpu_memory"))
    validation_gpu_memory_ok = _valid_cuda_memory_report(full_validation.get("gpu_memory"))
    measure_resource_timings_ok = (
        _valid_resource_stage_timings(
            measure.get("resource_stage_timings"), measure.get("resource_timing_scopes"),
        )
        and measure.get("canonical_optimizer_step_scope") == CANONICAL_STEP_TIMING_SCOPE
    )
    phase_elapsed_ok = (
        _valid_elapsed_seconds(measure.get("elapsed_seconds"))
        and _valid_elapsed_seconds(full_validation.get("elapsed_seconds"))
    )
    shape_ok = (
        measure.get("shape_bounds", {}).get("coverage") ==
        "complete training candidate graph cache plus complete validation graph cache"
        and measure.get("maximum_shape_pressure", {}).get("state") ==
        "complete_componentwise_conservative_shape_pressure_step"
    )
    train_scan = measure.get("train_scan")
    training_steps = measure.get("training_steps")
    train_scan_ok = (
        isinstance(train_scan, Mapping)
        and train_scan.get("state") == "complete_full_training_query_scan"
        and type(train_scan.get("queries")) is int
        and train_scan.get("queries") == EXPECTED_ELIGIBLE_COUNTS["train"]
        and type(train_scan.get("unique_queries")) is int
        and train_scan.get("unique_queries") == EXPECTED_ELIGIBLE_COUNTS["train"]
        and type(train_scan.get("negative_count_budget")) is int
        and train_scan.get("negative_count_budget") == LOADER_PROTOCOL["negative_count"]
        and _valid_natural_sampling_evidence(train_scan)
        and _valid_canonical_training_steps(training_steps)
        and measure.get("resource_model_state", {}).get("strict_reload_equal") is True
        and measure.get("resource_model_state", {}).get("promotable") is False
    )
    validation_ok = (
        full_validation.get("state") == "complete"
        and full_validation.get("eligible_queries") == EXPECTED_ELIGIBLE_COUNTS["val"]
        and full_validation.get("scores_or_ranks_written") is False
        and full_validation.get("selection_metrics_consumed") is False
        and full_validation.get("test_evaluated") is False
    )
    deadlines_ok = not missing_deadlines
    passed = (
        not missing and deadlines_ok and runtime_recipe_ok and same_physical_gpu
        and measure_gpu_memory_ok and validation_gpu_memory_ok and measure_resource_timings_ok
        and phase_elapsed_ok and shape_ok and train_scan_ok and validation_ok
    )
    report = {
        "schema": SCHEMA,
        "state": "complete_resource_only_audit" if not missing and deadlines_ok else "incomplete_resource_only_audit",
        "resource_acceptance": "passed_resource_only" if passed else "pending",
        "run_root": str(run_root),
        "phase_receipts": phase_reports,
        "missing_or_unsealed_phases": missing,
        "missing_external_deadline_receipts": missing_deadlines,
        "checks": {
            "identity_bound_external_deadline_for_every_heavy_phase": deadlines_ok,
            "same_revalidated_preflight_and_runtime_recipe_for_gpu_phases": runtime_recipe_ok,
            "same_guarded_physical_gpu_uuid_for_both_gpu_phases": same_physical_gpu,
            "measure_cuda_allocator_peaks_and_device_memory_sample_valid": measure_gpu_memory_ok,
            "full_validation_cuda_allocator_peaks_and_device_memory_sample_valid": validation_gpu_memory_ok,
            "measure_monotonic_resource_stage_timings_valid": measure_resource_timings_ok,
            "measure_and_full_validation_elapsed_seconds_valid": phase_elapsed_ok,
            "complete_training_query_natural_sampler_evidence_and_two_canonical_steps": train_scan_ok,
            "complete_candidate_and_validation_shape_upper_bound_with_pressure": shape_ok,
            "complete_19423_query_fresh_validation": validation_ok,
        },
        "pending_reasons": [] if passed else [
            reason for condition, reason in (
                (not missing, f"Unsealed/missing phases: {missing}"),
                (deadlines_ok, f"Missing/invalid identity-bound external deadline receipts: {missing_deadlines}"),
                (runtime_recipe_ok, "Measure and full-validation do not share the same revalidated preflight/runtime recipe/device"),
                (same_physical_gpu, "Measure and full-validation did not bind the same physical GPU index and UUID"),
                (measure_gpu_memory_ok, "Measure phase lacks a numerically valid PyTorch allocator peak and device-wide current-memory sample"),
                (validation_gpu_memory_ok, "Full validation lacks a numerically valid PyTorch allocator peak and device-wide current-memory sample"),
                (measure_resource_timings_ok, "Measure phase lacks valid monotonic scan/step/pressure/save-reload timings or step-scope limits"),
                (phase_elapsed_ok, "Measure or full-validation phase elapsed time is missing or invalid"),
                (train_scan_ok, "Full train scan, budget-16 natural sampler evidence, two natural batch128 steps, or strict state roundtrip incomplete"),
                (shape_ok, "Complete graph-cache maximum shape proof and conservative pressure are missing"),
                (validation_ok, "Full fresh 19,423-query validation is incomplete or selection outputs exist"),
            ) if not condition
        ],
        "scope": {
            "resource_only": True,
            "formal_training": False,
            "test_payload_loaded": False,
            "test_evaluated": False,
            "metrics_used_for_selection": False,
            "formal_checkpoint_written": False,
            "checkpoint_promotable": False,
            "future_epoch_negative_draws_bounded_by_epoch1": False,
            "candidate_graph_cache_used_as_formal_training_input": False,
        },
        "limitations": [
            "The complete sampled training scan binds one fixed epoch only; it does not enumerate every future natural negative draw.",
            "Memory protection uses per-process RLIMIT_AS/RLIMIT_DATA plus task-wide RSS watchdog, not a hard task-wide RAM cap.",
            "The in-process SIGALRM is cooperative only; a hard phase bound requires the separately verified identity-bound external deadline receipt.",
            "A resource-only completion is not an A35 model result, selection, promotion, or formal-run authorization.",
        ],
        "bindings_sha256": sha256_file(run_root / "bindings.json"),
        "generated_at_epoch_seconds": time.time(),
    }
    if gpu_binding is not None:
        report["gpu_binding"] = gpu_binding
    write_json_exclusive(output, report)
    return report


def report_for_cli(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: result[key] for key in ("phase", "state", "run_root", "resource_acceptance") if key in result}

