"""Narrow CPU profiling wrapper for A33's existing full-train loader window.

Only ``DataLoader`` iterator ``next`` calls made inside the recovery probe's
``_run_window`` are profiled.  The surrounding context build, case/replay work,
batch receipts, snapshots and cleanup keep their existing behavior and run
outside the profiler.
"""

from __future__ import annotations

import cProfile
import hashlib
import json
import os
import pstats
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

SCHEMA_VERSION = 1
WINDOW_BATCHES = 8
TRAIN_QUERIES = 194_119
VALIDATION_QUERIES = 19_423
BATCH_SIZE = 128
NEGATIVE_COUNT = 16
RELATION_CACHE_BYTES = 64 * 1024 * 1024

GIB = 1024**3
MAIN_AS_BYTES = 32 * GIB
MAIN_DATA_BYTES = 16 * GIB
TASK_RSS_STOP_BYTES = 24 * GIB
MIN_HOST_MEMAVAILABLE_BYTES = 321 * GIB
MAX_OWNED_CHILDREN = 4
WORKER_DATA_BYTES = 8 * GIB

_PROFILE_LOCK = threading.Lock()
_TARGET_FUNCTIONS = {
    "smiles_to_graph",
    "get_atom_features",
    "get_bond_features",
    "_graph",
    "get_mol_graph",
    "aug_mol",
    "sample_edge_mask",
    "aug",
    "prepare_mol_graph",
    "prepare_graph",
    "_cache_key",
    "get",
    "put",
    "_build_relations",
    "_build_relations_python",
    "_build_relations_numba",
    "_numba_relation_kernel",
    "__getitem__",
    "candidate_align_collate_fn",
    "align_collate_fn",
    "make_candidate_batch",
    "from_data_list",
}
_TARGET_FILES = {
    "datasets.py",
    "datasets_align.py",
    "datasets_candidates.py",
    "graph_utils.py",
    "graph_augmentation.py",
    "graphormer_relations.py",
}


class GraphormerCPUProfileError(RuntimeError):
    """Raised when the A33 CPU profiling wrapper cannot preserve its contract."""


@dataclass
class ProfileCapture:
    profiler: cProfile.Profile
    profile_path: Path
    batches: list[dict[str, Any]]
    loader_count: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GraphormerCPUProfileError(message)


def _require_absent(path: str | Path, *, label: str = "output") -> Path:
    raw = Path(path).expanduser()
    _require(not raw.exists() and not raw.is_symlink(), f"Refusing existing {label}: {raw}")
    return raw.resolve(strict=False)


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _children(pid: int) -> tuple[int, ...]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        raw = path.read_text(encoding="ascii").strip()
    except OSError as error:
        raise GraphormerCPUProfileError(f"Cannot read process child list: {path}") from error
    try:
        return tuple(int(item, 10) for item in raw.split()) if raw else ()
    except ValueError as error:
        raise GraphormerCPUProfileError("Malformed process child list") from error


def _host_memavailable_bytes() -> int:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
    except OSError as error:
        raise GraphormerCPUProfileError("Cannot read /proc/meminfo") from error
    for line in lines:
        if line.startswith("MemAvailable:"):
            fields = line.split()
            _require(len(fields) >= 3 and fields[2] == "kB", "Unexpected MemAvailable format")
            return int(fields[1], 10) * 1024
    raise GraphormerCPUProfileError("MemAvailable is missing from /proc/meminfo")


def _verify_memory_guard() -> dict[str, Any]:
    from SpecEmbedding.utils.pairwise_resource_probe import _active_memory_guard_report
    from SpecEmbedding.utils.task_memory_budget import LinuxProcReader

    active = _active_memory_guard_report()
    _require(active["rlimit_as_bytes"]["registered"] == MAIN_AS_BYTES,
             "Active main-process AS budget must be exactly 32 GiB")
    _require(active["rlimit_data_bytes"]["registered"] == MAIN_DATA_BYTES,
             "Active main-process DATA budget must be exactly 16 GiB")
    pid = os.getpid()
    memavailable = _host_memavailable_bytes()
    _require(memavailable >= MIN_HOST_MEMAVAILABLE_BYTES,
             "Host MemAvailable is below the registered 321 GiB threshold")
    child_pids = _children(pid)
    _require(not child_pids, "CPU profiler payload unexpectedly owns child processes")
    parent = LinuxProcReader().read_identity(os.getppid())
    _require(parent.state != "Z", "Memory-budget supervisor is already a zombie")
    return {
        **active,
        "supervisor_identity": {"pid": parent.pid, "starttime": parent.starttime},
        "supervisor_registered_budget": {
            "task_rss_stop_bytes": TASK_RSS_STOP_BYTES,
            "min_host_memavailable_bytes": MIN_HOST_MEMAVAILABLE_BYTES,
            "max_owned_children": MAX_OWNED_CHILDREN,
            "worker_data_bytes": WORKER_DATA_BYTES,
        },
        "host_memavailable_bytes": memavailable,
        "owned_child_processes": list(child_pids),
        "continuous_rss_and_host_watchdog_scope": (
            "The dispatch receipt must bind these exact parent-supervisor arguments; the "
            "run_with_memory_budget.py parent provides continuous monitoring. The payload "
            "checks active main AS/DATA and headroom but does not enforce a task-wide hard limit."
        ),
    }


def _assert_supervisor_unchanged(guard: Mapping[str, Any]) -> None:
    from SpecEmbedding.utils.task_memory_budget import LinuxProcReader

    expected = guard["supervisor_identity"]
    observed = LinuxProcReader().read_identity(int(expected["pid"]))
    _require(
        observed.state != "Z" and observed.starttime == expected["starttime"],
        "Memory-budget supervisor identity changed during profiling",
    )


def _source_binding(recovery: Any) -> dict[str, Any]:
    source = recovery._current_source_bindings()
    _require(source.get("working_tree_clean") is True,
             "Profiler source worktree must be clean")
    files = dict(source["files"])
    root = Path(str(source["repository"]))
    files["cpu_profile_module"] = recovery.file_receipt(Path(__file__))
    entry = root / "profile_graphormer_cpu.py"
    files["cpu_profile_entry"] = recovery.file_receipt(entry)
    return {**source, "files": files, "profile_entry_path": str(entry)}


def _set_single_cpu_thread(torch: Any) -> dict[str, Any]:
    before = {
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
    }
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as error:
            raise GraphormerCPUProfileError("Cannot set Torch inter-op thread count to one") from error
    _require(torch.get_num_threads() == 1, "Torch intra-op thread count must be one")
    _require(torch.get_num_interop_threads() == 1, "Torch inter-op thread count must be one")
    _require(not torch.cuda.is_initialized(), "CPU profiler must not initialize CUDA")
    return {
        "before": before,
        "verified_intra_op_threads": 1,
        "verified_inter_op_threads": 1,
        "cuda_initialized": False,
    }


def _raw_query_hash(batch: Any) -> tuple[str, int, int]:
    import numpy as np

    raw = getattr(batch, "raw_query_indices", None)
    _require(raw is not None, "Profiled loader batch has no raw_query_indices")
    if hasattr(raw, "device"):
        _require(raw.device.type == "cpu", "CPU loader profile observed non-CPU query indices")
        raw = raw.detach().contiguous().numpy()
    values = np.asarray(raw)
    _require(values.ndim == 1 and values.dtype.kind in "iu", "Batch raw_query_indices must be a 1-D integer array")
    digest = hashlib.sha256(values.astype("<i8", copy=False).tobytes(order="C")).hexdigest()
    negative_ptr = getattr(batch, "negative_ptr", None)
    _require(negative_ptr is not None, "Profiled loader batch has no negative_ptr")
    if hasattr(negative_ptr, "device"):
        _require(negative_ptr.device.type == "cpu", "CPU loader profile observed non-CPU negative_ptr")
        negative_graphs = int(negative_ptr[-1].item())
    else:
        negative_graphs = int(np.asarray(negative_ptr).reshape(-1)[-1])
    return digest, int(values.size), negative_graphs


def _dump_profile_new(profiler: cProfile.Profile, path: Path) -> None:
    path = path.expanduser().resolve()
    _require(path.parent.is_dir(), f"Profile output parent must already exist: {path.parent}")
    _require(not path.exists(), f"Refusing to overwrite profile output: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    descriptor: int | None = None
    try:
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        descriptor = None
        profiler.dump_stats(str(temporary))
        os.link(temporary, path)
        os.unlink(temporary)
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


class _ProfiledIterator:
    def __init__(
        self,
        iterator: Any,
        *,
        profiler: cProfile.Profile,
        batch_receipts: list[dict[str, Any]],
        expected_batches: int,
    ) -> None:
        self._iterator = iterator
        self._profiler = profiler
        self._batch_receipts = batch_receipts
        self._expected_batches = expected_batches

    def __iter__(self):
        return self

    def __next__(self):
        _require(
            len(self._batch_receipts) < self._expected_batches,
            "Loader window attempted more next calls than its registered batch limit",
        )
        started = time.perf_counter()
        enabled = False
        try:
            self._profiler.enable()
            enabled = True
            batch = next(self._iterator)
        except BaseException as error:
            elapsed = time.perf_counter() - started
            if not isinstance(error, StopIteration):
                self._batch_receipts.append({
                    "position": len(self._batch_receipts),
                    "next_seconds": elapsed,
                    "state": "failed_next",
                    "error_type": type(error).__name__,
                })
            raise
        finally:
            if enabled:
                self._profiler.disable()
        elapsed = time.perf_counter() - started
        raw_hash, queries, negative_graphs = _raw_query_hash(batch)
        self._batch_receipts.append({
            "position": len(self._batch_receipts),
            "next_seconds": elapsed,
            "state": "complete",
            "raw_query_indices_sha256": raw_hash,
            "queries": queries,
            "negative_graphs": negative_graphs,
        })
        return batch


def profile_data_loader_window(
    window_callable: Callable[..., Any],
    *args: Any,
    expected_batches: int,
    profile_path: str | Path,
    **kwargs: Any,
) -> tuple[Any, ProfileCapture]:
    """Run a window callable while profiling only its workerless DataLoader ``next`` calls.

    The caller must supply an exclusive profile path whose parent already
    exists.  This lower-level API also supports small synthetic unit tests;
    the formal CLI uses the fixed eight-batch contract below.
    """

    _require(type(expected_batches) is int and expected_batches > 0, "expected_batches must be positive")
    profile_path = Path(profile_path).expanduser().resolve()
    _require(profile_path.parent.is_dir(), "Profile output parent must already exist")
    _require(not profile_path.exists(), f"Refusing to overwrite profile output: {profile_path}")

    try:
        import torch.utils.data as torch_data
    except ImportError as error:
        raise GraphormerCPUProfileError("Torch DataLoader is required for the A33 CPU profile") from error

    if not _PROFILE_LOCK.acquire(blocking=False):
        raise GraphormerCPUProfileError("Another DataLoader profile is active in this process")
    original_loader = torch_data.DataLoader
    profiler = cProfile.Profile()
    batch_receipts: list[dict[str, Any]] = []
    loader_count = 0
    iterator_count = 0

    class ProfiledDataLoader:
        def __init__(self, *loader_args: Any, **loader_kwargs: Any) -> None:
            nonlocal loader_count
            loader_count += 1
            _require(loader_count == 1, "Loader window constructed more than one DataLoader")
            _require(int(loader_kwargs.get("num_workers", 0)) == 0,
                     "Profiled DataLoader must use num_workers=0")
            self._inner = original_loader(*loader_args, **loader_kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __len__(self) -> int:
            return len(self._inner)

        def __iter__(self):
            nonlocal iterator_count
            iterator_count += 1
            _require(iterator_count == 1, "Profiled DataLoader may be iterated only once")
            return _ProfiledIterator(
                iter(self._inner),
                profiler=profiler,
                batch_receipts=batch_receipts,
                expected_batches=expected_batches,
            )

    error: BaseException | None = None
    result: Any = None
    try:
        torch_data.DataLoader = ProfiledDataLoader
        result = window_callable(*args, **kwargs)
        _require(loader_count == 1 and iterator_count == 1,
                 "Window did not use exactly one workerless DataLoader iterator")
        _require(len(batch_receipts) == expected_batches,
                 f"Window produced {len(batch_receipts)} batches; expected {expected_batches}")
    except BaseException as caught:
        error = caught
    finally:
        torch_data.DataLoader = original_loader
        _PROFILE_LOCK.release()
        try:
            _dump_profile_new(profiler, profile_path)
        except BaseException as dump_error:
            if error is None:
                raise
            if hasattr(error, "add_note"):
                error.add_note(f"Partial cProfile dump failed: {dump_error}")
    if error is not None:
        raise error
    return result, ProfileCapture(
        profiler=profiler,
        profile_path=profile_path,
        batches=batch_receipts,
        loader_count=loader_count,
    )


def _function_row(key: tuple[str, int, str], values: tuple[Any, ...]) -> dict[str, Any]:
    primitive_calls, total_calls, self_seconds, cumulative_seconds, _callers = values
    return {
        "file": key[0],
        "line": int(key[1]),
        "function": key[2],
        "primitive_calls": int(primitive_calls),
        "total_calls": int(total_calls),
        "self_seconds": float(self_seconds),
        "cumulative_seconds": float(cumulative_seconds),
    }


def pstats_summary(profile: cProfile.Profile, *, limit: int = 100) -> dict[str, Any]:
    _require(type(limit) is int and limit > 0, "pstats summary limit must be positive")
    stats = pstats.Stats(profile)
    rows = [_function_row(key, values) for key, values in stats.stats.items()]
    by_self = sorted(rows, key=lambda row: (-row["self_seconds"], row["file"], row["line"]))
    by_cumulative = sorted(rows, key=lambda row: (-row["cumulative_seconds"], row["file"], row["line"]))
    target_rows = [
        row for row in rows
        if row["function"] in _TARGET_FUNCTIONS and Path(row["file"]).name in _TARGET_FILES
    ]
    target_rows.sort(key=lambda row: (-row["cumulative_seconds"], row["file"], row["line"]))
    return {
        "profiled_python_function_count": len(rows),
        "top_by_self_seconds": by_self[:limit],
        "top_by_cumulative_seconds": by_cumulative[:limit],
        "target_functions": target_rows,
        "timing_semantics": (
            "cProfile self/cumulative time over profiled DataLoader next calls only; "
            "cumulative times are nested and must not be summed as disjoint shares."
        ),
    }


def _cache_delta(previous: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("candidate_graph_cache_entries", "base_graph_cache_entries", "candidate_pool_cache_entries"):
        before, after = int(previous[name]), int(current[name])
        result[name] = {"before": before, "after": after, "delta": after - before}
    previous_relation = previous["relation_cache"]
    current_relation = current["relation_cache"]
    relation: dict[str, Any] = {}
    for name in ("hits", "misses", "evictions", "oversized", "entries", "bytes_used"):
        before, after = int(previous_relation[name]), int(current_relation[name])
        relation[name] = {"before": before, "after": after, "delta": after - before}
    result["relation_cache"] = relation
    return result


def _bind_window_batches(
    window: Mapping[str, Any],
    capture: ProfileCapture,
    cache_before: Mapping[str, Any],
) -> list[dict[str, Any]]:
    records = window.get("records")
    _require(isinstance(records, list) and len(records) == WINDOW_BATCHES,
             "Recovery window records do not contain exactly eight batches")
    _require(window.get("bounded_batches") == WINDOW_BATCHES,
             "Recovery window bounded batch count differs from eight")
    _require(len(capture.batches) == WINDOW_BATCHES,
             "Profile capture does not contain exactly eight DataLoader next calls")
    linked: list[dict[str, Any]] = []
    previous_cache = dict(cache_before)
    for position, (profiled, record) in enumerate(zip(capture.batches, records, strict=True)):
        _require(profiled["position"] == position and record.get("position") == position,
                 "Profile and recovery window batch positions differ")
        counts = record.get("counts")
        _require(isinstance(counts, Mapping), "Recovery window batch counts are missing")
        _require(counts.get("logical_queries") == BATCH_SIZE,
                 "Profile window did not retain 128 queries per logical batch")
        _require(counts.get("negative_graphs") == BATCH_SIZE * NEGATIVE_COUNT,
                 "Profile window did not retain the registered 128x16 negative graphs")
        _require(profiled.get("queries") == BATCH_SIZE
                 and profiled.get("negative_graphs") == BATCH_SIZE * NEGATIVE_COUNT,
                 "Profiled DataLoader batch counts differ from the registered 128x16 protocol")
        cache_after = record.get("cache_stats")
        _require(isinstance(cache_after, Mapping), "Recovery window cache snapshot is missing")
        linked.append({
            "position": position,
            "next_seconds_with_cprofile_overhead": float(profiled["next_seconds"]),
            "counts": dict(counts),
            "raw_query_indices_sha256": profiled["raw_query_indices_sha256"],
            "batch_sha256": record.get("batch_sha256"),
            "cache_stats_after_batch": dict(cache_after),
            "cache_delta_from_previous_batch": _cache_delta(previous_cache, cache_after),
        })
        previous_cache = dict(cache_after)
    return linked


def _require_new_output_root(value: str | Path) -> Path:
    path = Path(value).expanduser()
    _require(path.is_absolute(), "Profile output root must be absolute")
    _require(path.is_relative_to(Path("/data1")) and path != Path("/data1"),
             "Profile output root must be a new child below /data1")
    resolved = _require_absent(path, label="profile output root")
    _require(resolved.is_relative_to(Path("/data1")) and resolved != Path("/data1"),
             "Resolved profile output root must remain below /data1")
    _require(resolved.parent.is_dir(), "Profile output parent must already exist")
    return resolved


def _write_failure(
    output_root: Path,
    error: BaseException,
    *,
    source_binding: Mapping[str, Any] | None,
    guard: Mapping[str, Any] | None,
    captures: list[ProfileCapture],
    partial_profile_path: Path,
) -> Path | None:
    profile_files = [
        str(capture.profile_path) for capture in captures if capture.profile_path.is_file()
    ]
    if partial_profile_path.is_file() and str(partial_profile_path) not in profile_files:
        profile_files.append(str(partial_profile_path))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "state": "failed_graphormer_cpu_profile_nonformal",
        "formal_result": False,
        "automatic_retry": False,
        "error_type": type(error).__name__,
        "error": str(error),
        "output_root": str(output_root),
        "source_binding": None if source_binding is None else dict(source_binding),
        "resource_guard": None if guard is None else dict(guard),
        "profiled_next_calls": sum(len(capture.batches) for capture in captures),
        "profile_files": profile_files,
    }
    if output_root.is_dir():
        target = output_root / "cpu_profile_failure.json"
    else:
        target = output_root.with_name(output_root.name + ".failure.json")
    try:
        _write_json_new(target, payload)
        return target
    except (FileExistsError, OSError):
        return None


def run_graphormer_cpu_profile(
    *,
    config_path: str | Path,
    source_manifest_path: str | Path,
    data_path: str | Path,
    candidate_training_input_path: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    """Run the existing canonical recovery profile with cProfile limited to eight loader fetches."""

    output = _require_new_output_root(output_root)
    source_binding: dict[str, Any] | None = None
    guard: dict[str, Any] | None = None
    captures: list[ProfileCapture] = []
    profile_path = output / "scratch" / "fulltrain_window_8.prof"
    try:
        from SpecEmbedding.utils import graphormer_recovery_probe as recovery

        source_binding = _source_binding(recovery)
        guard = _verify_memory_guard()

        import torch

        thread_receipt = _set_single_cpu_thread(torch)
        _require(not torch.cuda.is_initialized(), "CPU profiler must not initialize CUDA")

        original_window = recovery._run_window
        original_cache_stats = recovery._cache_stats
        window_cache_before: dict[str, Any] = {}
        capture_holder: list[ProfileCapture] = []

        def profiled_window(context: Mapping[str, Any], *, batches: int, epoch: int) -> dict[str, Any]:
            _require(batches == WINDOW_BATCHES, "Formal CPU profile is fixed to eight window batches")
            _require(torch.get_num_threads() == 1 and torch.get_num_interop_threads() == 1,
                     "Torch CPU thread counts changed before the profiled window")
            _require(not torch.cuda.is_initialized(), "CUDA initialized before the CPU profile window")
            _require(not _children(os.getpid()), "CPU profile unexpectedly owns children before its window")
            _assert_supervisor_unchanged(guard)
            _require(_host_memavailable_bytes() >= MIN_HOST_MEMAVAILABLE_BYTES,
                     "Host MemAvailable fell below the registered threshold before the profile window")
            window_cache_before.update(original_cache_stats(context))
            result, capture = profile_data_loader_window(
                original_window,
                context,
                batches=WINDOW_BATCHES,
                epoch=epoch,
                expected_batches=WINDOW_BATCHES,
                profile_path=profile_path,
            )
            captures.append(capture)
            capture_holder.append(capture)
            return result

        recovery._run_window = profiled_window
        try:
            report = recovery.run_ram_profile(
                output_root=output,
                config_path=config_path,
                source_manifest_path=source_manifest_path,
                data_path=data_path,
                candidate_training_input_path=candidate_training_input_path,
                case="canonical",
                window_batches=WINDOW_BATCHES,
            )
        finally:
            recovery._run_window = original_window
            _require(recovery._run_window is original_window,
                     "Recovery window function patch was not restored")

        _require(len(capture_holder) == 1, "Recovery profile did not execute exactly one 8-batch window")
        _require(report.get("fulltrain_audit", {}).get("expected_epoch_counts") == {
            "train": TRAIN_QUERIES,
            "val": VALIDATION_QUERIES,
        }, "Recovery profile train/validation denominators differ from 194119/19423")
        _require(report.get("resource_settings", {}).get("train_num_workers") == 0,
                 "Recovery profile changed the workerless training loader")
        _require(report.get("resource_settings", {}).get("main_thread_count") == 1
                 and report.get("resource_settings", {}).get("inter_op_thread_count") == 1,
                 "Recovery profile did not retain one Torch CPU thread")
        _require(report.get("resource_settings", {}).get("relation_cache_bytes_per_runtime") == RELATION_CACHE_BYTES,
                 "Recovery profile did not retain the registered 64 MiB relation cache")
        _require(report.get("selected_case", {}).get("actual_relation_cache_bytes") == RELATION_CACHE_BYTES,
                 "Recovery canonical case did not retain the registered 64 MiB relation cache")
        _require(report.get("case") == "canonical", "Recovery profile did not use the canonical case")

        window = report["bounded_full_train_loader_window"]
        capture = capture_holder[0]
        linked_batches = _bind_window_batches(window, capture, window_cache_before)
        _require(not torch.cuda.is_initialized(), "CPU profile unexpectedly initialized CUDA")
        _require(not _children(os.getpid()), "CPU profile unexpectedly retained child processes")
        _assert_supervisor_unchanged(guard)
        memavailable_after = _host_memavailable_bytes()
        _require(memavailable_after >= MIN_HOST_MEMAVAILABLE_BYTES,
                 "Host MemAvailable is below the registered threshold after profiling")

        recovery_manifest_path = output / "recovery_ram_manifest.json"
        profile_stats = pstats_summary(capture.profiler)
        source_after = _source_binding(recovery)
        _require(source_after == source_binding, "Profiler source/commit changed during the run")
        _require(report.get("current_sources_before", {}).get("git_commit") == source_binding["git_commit"]
                 and report.get("current_sources_after", {}).get("git_commit") == source_binding["git_commit"],
                 "Recovery probe source commit differs from profiler source commit")
        receipt = {
            "schema_version": SCHEMA_VERSION,
            "state": "complete_graphormer_cpu_profile_nonformal",
            "formal_result": False,
            "formal_checkpoint_reusable": False,
            "model_constructed": False,
            "forward_or_training_performed": False,
            "cuda_initialized": False,
            "case": "canonical",
            "fulltrain_queries": TRAIN_QUERIES,
            "fullvalidation_queries": VALIDATION_QUERIES,
            "window_batches": WINDOW_BATCHES,
            "logical_batch_size": BATCH_SIZE,
            "negative_count": NEGATIVE_COUNT,
            "negative_graphs_per_batch": BATCH_SIZE * NEGATIVE_COUNT,
            "train_num_workers": 0,
            "relation_cache_bytes": RELATION_CACHE_BYTES,
            "source_binding": source_binding,
            "resource_guard": {
                **guard,
                "host_memavailable_bytes_after": memavailable_after,
                "thread_settings": thread_receipt,
                "window_owned_child_processes": [],
            },
            "inputs": {
                "config": report["generated_config"],
                "source_manifest": report["legacy_manifest"],
                "data_directory": str(Path(data_path).expanduser().resolve()),
                "candidate_training_input": report["inputs_before"]["candidate_training_input"],
                "inherited_prepared_inputs_payload_opened": False,
            },
            "injection": {
                "mechanism": (
                    "During the existing recovery _run_window call only, torch.utils.data.DataLoader "
                    "was temporarily proxied. Its single workerless iterator wrapper enabled and "
                    "disabled one cProfile.Profile around each underlying next(iterator)."
                ),
                "recovery_window_symbol": "SpecEmbedding.utils.graphormer_recovery_probe._run_window",
                "extra_next_calls": 0,
                "extra_iterators": 0,
                "rng_seed_or_state_reset_by_wrapper": False,
                "patch_restored": True,
            },
            "window_semantics": {
                "cache_state": "warm-state sequential window after the existing canonical batch and same-worker RNG replay",
                "context_build_replay_hash_snapshot_and_gc_profiled": False,
                "window_queries": BATCH_SIZE * WINDOW_BATCHES,
                "fraction_of_full_train_queries": BATCH_SIZE * WINDOW_BATCHES / TRAIN_QUERIES,
                "full_epoch_extrapolation": False,
            },
            "profile_file": recovery.file_receipt(capture.profile_path),
            "profiled_next_wall_seconds_with_cprofile_overhead": sum(
                float(batch["next_seconds"]) for batch in capture.batches
            ),
            "window_batch_bindings": linked_batches,
            "pstats": profile_stats,
            "pstats_limitations": [
                "Cumulative function times are nested and must not be summed as disjoint percentages.",
                "cProfile reports Python call boundaries; RDKit C++ work is not internally split.",
                "Numba compiled relation-kernel internals are not split by cProfile; only Python wrapper/dispatcher time is visible.",
                "The first eight sequential mass-block batches are a bounded warm-state window, not a full-epoch sample guarantee.",
                "Per-next wall times include profiler enable/disable overhead and are diagnostic, not unprofiled throughput.",
            ],
            "recovery_profile": {
                "path": str(recovery_manifest_path),
                "bytes": recovery_manifest_path.stat().st_size,
                "sha256": recovery.sha256_file(recovery_manifest_path),
                "state": report["state"],
                "elapsed_seconds": report["elapsed_seconds"],
            },
            "elapsed_seconds_total_recovery_run": report["elapsed_seconds"],
            "limitations": [
                "Nonformal CPU implementation diagnostic only; no model, optimizer, training, retrieval validation or GPU.",
                "The wrapped recovery flow still performs its normal context construction, canonical case, replay, input/source checks and cleanup outside the cProfile window.",
                "The wrapper adds cProfile overhead only while fetching the eight loader batches; resource limits remain the external memory-budget supervisor's responsibility.",
            ],
        }
        receipt_path = output / "cpu_profile_receipt.json"
        _write_json_new(receipt_path, receipt)
        return receipt
    except BaseException as error:
        failure_path = _write_failure(
            output,
            error,
            source_binding=source_binding,
            guard=guard,
            captures=captures,
            partial_profile_path=profile_path,
        )
        if hasattr(error, "add_note") and failure_path is not None:
            error.add_note(f"CPU profile failure receipt: {failure_path}")
        raise


__all__ = [
    "GraphormerCPUProfileError",
    "ProfileCapture",
    "profile_data_loader_window",
    "pstats_summary",
    "run_graphormer_cpu_profile",
]
