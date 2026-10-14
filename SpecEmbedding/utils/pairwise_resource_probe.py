"""Controlled A34 pairwise-attention resource smoke; never a formal model run.

The prepare phase binds one full-source, fixed mass-block B128 natural-candidate
batch without serializing tensors.  The measure phase rebuilds that same batch,
checks every binding, and compares fresh A12-shaped GINE and A34 models on the
same augmentation and negative-graph payload.  A third, separately gated phase
may time full fresh validation passes only after the measured warm-step ratio is
at most 2x; it uses non-promotable random two-step smoke states and persists no
retrieval metrics.  All phases are intended to run under
``run_with_memory_budget.py``; this module does not wait for or claim a GPU.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import heapq
import json
import math
import multiprocessing
import os
import re
import signal
import subprocess
import threading
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

SCHEMA_VERSION = 1
STATE_PREPARED = "prepared_pending_measurement"
FULL_TRAIN_QUERIES = 194_119
RAW_VALIDATION_QUERIES = 19_429
VALIDATION_QUERIES = 19_423
VALIDATION_EXCLUSIONS = (7686, 7687, 7688, 8464, 8465, 8466)
PROBE_BATCH_SIZE = 128
PROBE_NEGATIVE_COUNT = 16
PROBE_MAX_TOKENS = 100
PROBE_EPOCH = 1
SAMPLER_SEED = 42
MEMORY_PROTOCOL_ENV = "SPECEMBED_MEMORY_BUDGET_PROTOCOL"
MAX_PHASE_SECONDS = 3_600
CUDA_COMPAT_TIMEOUT_SECONDS = 120
CUDA_COMPAT_MAX_TENSOR_BYTES = 32 * 1024 * 1024
SMILES_TAIL_COUNT = 10
SMILES_LENGTH_BINS = ((0, 50), (50, 100), (100, 200), (200, 500), (500, 1_000), (1_000, None))

GPU_POLICY_KEYS = ("min_free_mib", "max_utilization", "poll_seconds", "hold_seconds")

_SOURCE_FILES = (
    "train_align.py",
    "probe_pairwise_resources.py",
    "SpecEmbedding/utils/pairwise_resource_probe.py",
    "SpecEmbedding/config.py",
    "SpecEmbedding/data/datasets.py",
    "SpecEmbedding/data/datasets_align.py",
    "SpecEmbedding/data/datasets_candidates.py",
    "SpecEmbedding/data/datasets_eval.py",
    "SpecEmbedding/data/graph_utils.py",
    "SpecEmbedding/data/tokenizer.py",
    "SpecEmbedding/loss_align.py",
    "SpecEmbedding/models.py",
    "SpecEmbedding/models_align.py",
    "SpecEmbedding/models_pairwise.py",
    "SpecEmbedding/models_precursor_delta.py",
    "SpecEmbedding/trainer/trainer_align.py",
    "SpecEmbedding/trainer/trainer_candidates.py",
    "SpecEmbedding/utils/alignment_successor.py",
    "SpecEmbedding/utils/candidate_training.py",
    "SpecEmbedding/utils/formal_alignment.py",
    "SpecEmbedding/utils/graph_augmentation.py",
    "SpecEmbedding/utils/graphormer_probe.py",
    "SpecEmbedding/utils/mass_batching.py",
    "SpecEmbedding/utils/massspecgym_v15.py",
    "SpecEmbedding/utils/molecule_graph_cache.py",
    "SpecEmbedding/utils/retrieval_validation.py",
    "SpecEmbedding/utils/task_memory_budget.py",
    "SpecEmbedding/utils/training_candidates.py",
    "run_with_memory_budget.py",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class ProbeDeadlineExceeded(TimeoutError):
    """A preparation or measurement phase exceeded its explicit wall-clock bound."""


def _run_bounded_phase(phase: str, max_seconds: int, function: Callable[..., Any], **kwargs: Any) -> Any:
    """Run a phase under an in-process SIGALRM deadline without spawning a timer child."""
    _require(type(max_seconds) is int and 0 < max_seconds <= MAX_PHASE_SECONDS,
             f"{phase} --max-seconds must be between 1 and {MAX_PHASE_SECONDS}")
    _require(hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
             and hasattr(signal, "getitimer") and hasattr(signal, "ITIMER_REAL"),
             "Bounded resource phases require POSIX SIGALRM/setitimer")
    _require(threading.current_thread() is threading.main_thread(),
             "Bounded resource phases must run in the main thread")
    _require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0),
             "Cannot install the resource deadline over a pre-existing process timer")
    previous_handler = signal.getsignal(signal.SIGALRM)

    def on_deadline(_signum: int, _frame: Any) -> None:
        raise ProbeDeadlineExceeded(f"{phase} exceeded its {max_seconds}-second wall-clock limit")

    signal.signal(signal.SIGALRM, on_deadline)
    timer_installed = False
    try:
        signal.setitimer(signal.ITIMER_REAL, float(max_seconds))
        timer_installed = True
        return function(**kwargs)
    finally:
        try:
            if timer_installed:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
        finally:
            signal.signal(signal.SIGALRM, previous_handler)


def candidate_smiles_length_census(mol_smiles: Any) -> dict[str, Any]:
    """Summarize the full metadata string pool without constructing molecular graphs."""
    counts = {f"{lower}-{upper - 1}" if upper is not None else f"{lower}+": 0
              for lower, upper in SMILES_LENGTH_BINS}
    count = 0
    maximum_length = 0
    maximum_index = None
    longest: list[tuple[int, int, int]] = []
    for index, smiles in enumerate(mol_smiles):
        _require(isinstance(smiles, str) and bool(smiles),
                 f"Candidate molecule {index} must have a nonempty SMILES string")
        length = len(smiles)
        count += 1
        if length > maximum_length:
            maximum_length = length
            maximum_index = index
        for (lower, upper), name in zip(SMILES_LENGTH_BINS, counts, strict=True):
            if length >= lower and (upper is None or length < upper):
                counts[name] += 1
                break
        entry = (length, -index, index)
        if len(longest) < SMILES_TAIL_COUNT:
            heapq.heappush(longest, entry)
        elif entry > longest[0]:
            heapq.heapreplace(longest, entry)
    _require(count > 0, "Verified training candidate metadata has no molecule SMILES")
    return {
        "scope": "all verified training candidate SMILES strings; string length only, not graph atom/edge counts",
        "candidate_count": count,
        "maximum_string_length": maximum_length,
        "maximum_candidate_index": maximum_index,
        "length_histogram": counts,
        "longest_tail": [
            {"candidate_index": index, "string_length": length}
            for length, _negative_index, index in sorted(longest, key=lambda item: (-item[0], item[2]))
        ],
    }


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_receipt(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve(strict=True)
    _require(source.is_file(), f"Expected an input file: {source}")
    return {"path": str(source), "bytes": source.stat().st_size, "sha256": sha256_file(source)}


def require_external_root(path: str | Path, *, must_exist: bool = False) -> Path:
    root = Path(path).expanduser().resolve()
    _require(root.is_absolute(), "Probe root must be absolute")
    _require(not root.is_relative_to(Path("/home")), "Probe artifacts must be outside /home")
    if must_exist:
        _require(root.is_dir(), f"Probe root does not exist: {root}")
    return root


def require_new_directory(path: str | Path) -> Path:
    root = require_external_root(path)
    root.mkdir(parents=True, exist_ok=False)
    return root


def write_json_new(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with target.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def parse_explicit_cuda(value: str) -> tuple[str, int]:
    if not isinstance(value, str) or re.fullmatch(r"cuda:[0-9]+", value) is None:
        raise ValueError("Resource measurement requires an explicit cuda:N device")
    return value, int(value.split(":", 1)[1])


def validate_probe_dimensions(
    *, logical_queries: int, token_width: int, negative_min: int, negative_max: int,
) -> dict[str, int]:
    """Enforce registered B128/N100/16-negative smoke dimensions without scaling down."""
    _require(logical_queries == PROBE_BATCH_SIZE, "Resource smoke requires the complete logical B128 batch")
    _require(token_width == PROBE_MAX_TOKENS,
             "Resource smoke requires the production padded N100 spectrum width")
    _require(negative_min == PROBE_NEGATIVE_COUNT and negative_max == PROBE_NEGATIVE_COUNT,
             "Resource smoke requires 16 natural negatives for every selected query")
    return {
        "logical_queries": logical_queries,
        "token_width": token_width,
        "negative_min": negative_min,
        "negative_max": negative_max,
    }


def validate_full_validation_cost_gate(measurement: dict[str, Any]) -> dict[str, Any]:
    """Allow resource-only full validation only after a complete <=2x step screen."""
    _require(measurement.get("state") == "complete_resource_smoke_not_formal_result"
             and measurement.get("promotion_eligible") is False
             and measurement.get("full_training_completed") is False,
             "Full-validation resource phase requires a completed non-formal measurement")
    variants = measurement.get("variants")
    _require(isinstance(variants, dict) and set(variants) == {"a12_gine", "a34_pairwise"},
             "Full-validation resource phase requires both A12 and A34 variants")
    warm_seconds = {}
    for name, variant in variants.items():
        steps = variant.get("steps") if isinstance(variant, dict) else None
        _require(isinstance(steps, list) and len(steps) == 2
                 and [step.get("phase") for step in steps] == ["cold", "warm"],
                 f"{name} does not contain the registered cold/warm optimizer steps")
        seconds = steps[1].get("seconds")
        _require(isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0,
                 f"{name} warm optimizer-step time is invalid")
        warm_seconds[name] = float(seconds)
    ratio = warm_seconds["a34_pairwise"] / warm_seconds["a12_gine"]
    registered = measurement.get("step_cost_screen", {})
    _require(isinstance(registered, dict)
             and registered.get("over_two_x") is (ratio > 2.0)
             and isinstance(registered.get("warm_step_ratio_a34_over_a12"), (int, float))
             and math.isclose(float(registered["warm_step_ratio_a34_over_a12"]), ratio,
                              rel_tol=1e-12, abs_tol=1e-12),
             "Recorded warm-step cost gate differs from the measured optimizer steps")
    _require(ratio <= 2.0,
             "Full validation is deferred because A34 exceeds the 2x warm-step cost gate")
    return {
        "threshold_ratio": 2.0,
        "warm_step_ratio_a34_over_a12": ratio,
        "decision": "allowed_for_resource_only_full_validation",
        "warm_step_seconds": warm_seconds,
    }


def full_validation_settings(parent_runtime: dict[str, Any], runtime_template: dict[str, Any],
                             validation_inputs: dict[str, Any]) -> dict[str, Any]:
    """Keep the A12 validation settings intact and require its four guarded workers."""
    settings = parent_runtime.get("retrieval_validation")
    _require(isinstance(settings, dict) and settings == runtime_template.get("retrieval_validation"),
             "A34 changed the inherited A12 retrieval-validation settings")
    required = {"mol_batch_size", "spec_batch_size", "num_workers", "top_k"}
    _require(required <= set(settings), "A12 retrieval-validation settings are incomplete")
    _require(type(settings["mol_batch_size"]) is int and settings["mol_batch_size"] > 0
             and settings["num_workers"] == 4,
             "Full validation must retain the A12 four-worker molecule loader")
    _require(type(settings["spec_batch_size"]) is int
             and settings["spec_batch_size"] == validation_inputs.get("spec_batch_size") == PROBE_BATCH_SIZE,
             "Full validation must retain the registered B128 spectrum batch")
    _require(settings["top_k"] == [1, 5, 10, 20],
             "Full validation top-k settings differ from the inherited A12 evaluator")
    _require(parent_runtime.get("data", {}).get("tokenizer", {}).get("max_len") == PROBE_MAX_TOKENS,
             "Full validation tokenizer width differs from the fixed N100 protocol")
    return dict(settings)


def full_validation_inputs(*, queries: int, batch_size: int, max_tokens: int, top_k: int,
                           exclusions: list[int], measured_queries: int = 0) -> dict[str, Any]:
    _require(type(queries) is int and queries == VALIDATION_QUERIES,
             "Full validation input count must match the frozen 19,423-query split")
    _require(type(batch_size) is int and batch_size == PROBE_BATCH_SIZE,
             "Full validation input batch size must remain 128")
    _require(type(max_tokens) is int and max_tokens == PROBE_MAX_TOKENS,
             "Full validation input token cap must remain 100")
    _require(type(top_k) is int and top_k == 256, "Full validation input candidate pool must remain top-256")
    _require(exclusions == list(VALIDATION_EXCLUSIONS), "Validation exclusion list differs from A12")
    _require(type(measured_queries) is int and 0 <= measured_queries <= queries,
             "Invalid measured validation query count")
    complete = measured_queries == queries
    return {
        "queries": queries,
        "raw_queries": RAW_VALIDATION_QUERIES,
        "excluded_queries": exclusions,
        "spec_batch_size": batch_size,
        "max_tokens": max_tokens,
        "candidate_top_k": top_k,
        "expected_batches": math.ceil(queries / batch_size),
        "measured_queries": measured_queries,
        "full_pass_measured": complete,
        "acceptance": "full_pass_measured" if complete else "not_full_validation_acceptance",
        "required_follow_up": None if complete else "Root must run the complete fresh validation pass.",
    }


def shared_pairwise_key(parent_key: str) -> str:
    prefix = "spec_encoder."
    if parent_key.startswith(prefix):
        return prefix + "base." + parent_key[len(prefix):]
    return parent_key


def validate_shared_initialization(parent_state: dict[str, Any], pairwise_state: dict[str, Any]) -> dict[str, Any]:
    """Require bit-identical inherited A12 tensors in separately seeded fresh models."""
    _require(bool(parent_state), "Parent model state is empty")
    missing = []
    different = []
    for name, expected in parent_state.items():
        pair_name = shared_pairwise_key(name)
        observed = pairwise_state.get(pair_name)
        if observed is None:
            missing.append({"parent": name, "pairwise": pair_name})
        elif not hasattr(expected, "shape") or not hasattr(observed, "shape"):
            if expected != observed:
                different.append(name)
        elif expected.shape != observed.shape or expected.dtype != observed.dtype or not _tensor_equal(expected, observed):
            different.append(name)
    _require(not missing and not different,
             f"Fresh A12/A34 shared initialization differs: missing={len(missing)}, different={len(different)}")
    return {"shared_tensor_count": len(parent_state), "bit_identical": True,
            "mapping": "spec_encoder.* -> spec_encoder.base.*; other state keys unchanged"}


def _tensor_equal(left: Any, right: Any) -> bool:
    import torch

    return bool(torch.equal(left.detach().cpu(), right.detach().cpu()))


def measured_optimizer_step(
    model: Any,
    optimizer: Any,
    loss_and_count: Callable[[], tuple[Any, int]],
    *,
    synchronize: Callable[[], None] = lambda: None,
    clip_norm: float = 1.0,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Time one complete production loss/backward/clip/AdamW update."""
    import torch

    _require(math.isfinite(clip_norm) and clip_norm == 1.0,
             "A34 resource step must retain the A12 global gradient clip of 1.0")
    optimizer.zero_grad(set_to_none=True)
    synchronize()
    started = clock()
    loss, query_count = loss_and_count()
    if (not isinstance(loss, torch.Tensor) or loss.ndim != 0
            or not bool(torch.isfinite(loss.detach()))):
        raise ValueError("Production candidate loss must be one finite scalar tensor")
    if type(query_count) is not int or query_count != PROBE_BATCH_SIZE:
        raise ValueError("Production candidate loss did not process the complete B128 batch")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
    if not bool(torch.isfinite(torch.as_tensor(gradient_norm))):
        raise ValueError("Candidate gradient norm is not finite")
    optimizer.step()
    synchronize()
    elapsed = clock() - started
    if not math.isfinite(elapsed) or elapsed < 0:
        raise RuntimeError("Resource step clock returned an invalid duration")
    return {"seconds": elapsed, "loss": float(loss.detach().cpu()), "queries": query_count,
            "gradient_norm_before_clip": float(torch.as_tensor(gradient_norm).detach().cpu()),
            "clip_norm": clip_norm}


def source_bindings() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    files = {}
    for relative in _SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise ValueError(f"Probe source file is missing: {path}")
        files[relative] = file_receipt(path)
    params = file_receipt(root / "params.yaml")
    return {"root": str(root), "files": files, "params": params}


def verify_source_bindings(expected: dict[str, Any]) -> dict[str, Any]:
    current = source_bindings()
    _require(expected == current, "Source/params bindings changed after resource preparation")
    return current


def _read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Expected a YAML mapping: {path}")
    return value


def _read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Expected a JSON mapping: {path}")
    return value


def _require_protected_launch() -> dict[str, Any]:
    if not os.environ.get(MEMORY_PROTOCOL_ENV):
        raise RuntimeError(
            f"Refusing resource preparation/measurement without {MEMORY_PROTOCOL_ENV}; "
            "launch through the accepted memory-budget wrapper."
        )
    return _active_memory_guard_report()


def _proc_memory_bytes() -> dict[str, int]:
    fields = {"VmRSS:": "rss", "VmData:": "data", "VmSize:": "size"}
    observed = {}
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        name, separator, value = line.partition(":")
        if separator and name + ":" in fields:
            parts = value.split()
            _require(len(parts) == 2 and parts[1] == "kB" and parts[0].isdigit(),
                     f"Malformed /proc/self/status memory row: {name}")
            observed[fields[name + ":"]] = int(parts[0]) * 1024
    _require(set(observed) == set(fields.values()), "Missing VmRSS/VmData/VmSize in /proc/self/status")
    return observed


def validate_guard_limits(*, protocol: str, current_pid: int, current_sid: int, main_pid: int,
                          main_sid: int, expected_as_bytes: int, expected_data_bytes: int,
                          as_limits: tuple[int, int], data_limits: tuple[int, int],
                          process_memory: dict[str, int]) -> dict[str, Any]:
    """Require exact finite main-process AS/DATA limits and matching task identity."""
    _require(protocol == "1", "CUDA compatibility requires the active memory-budget protocol v1")
    _require(type(main_pid) is int and main_pid > 0 and current_pid == main_pid,
             "Current process does not match the registered memory-budget main PID")
    _require(type(main_sid) is int and main_sid == main_pid and current_sid == main_sid,
             "Current process does not match the registered memory-budget session ID")
    _require(type(expected_as_bytes) is int and expected_as_bytes > 0
             and type(expected_data_bytes) is int and expected_data_bytes > 0,
             "Memory-budget AS/DATA limits must be positive finite integers")
    _require(as_limits == (expected_as_bytes, expected_as_bytes),
             "Active RLIMIT_AS does not match the registered finite main-process budget")
    _require(data_limits == (expected_data_bytes, expected_data_bytes),
             "Active RLIMIT_DATA does not match the registered finite main-process budget")
    _require(process_memory.get("data", expected_data_bytes + 1) <= expected_data_bytes
             and process_memory.get("size", expected_as_bytes + 1) <= expected_as_bytes,
             "Current /proc VmData or VmSize already exceeds the registered process limit")
    return {
        "protocol": protocol,
        "pid": current_pid,
        "session_id": current_sid,
        "rlimit_as_bytes": {"soft": as_limits[0], "hard": as_limits[1], "registered": expected_as_bytes},
        "rlimit_data_bytes": {"soft": data_limits[0], "hard": data_limits[1], "registered": expected_data_bytes},
        "process_memory_bytes": process_memory,
        "limits_verified": True,
    }


def canonical_physical_gpu_uuid(value: Any, *, label: str = "GPU UUID") -> str:
    """Return the lower-case canonical UUID body for one physical GPU.

    Accept CUDA's full UUID with or without its ``GPU-`` display prefix. MIG
    identifiers, abbreviated IDs, and malformed strings are never physical
    GPU identities for this probe.
    """

    _require(isinstance(value, str), f"{label} must be a full physical GPU UUID string")
    raw = value.strip()
    _require(not raw.casefold().startswith("mig-"), f"{label} cannot be a MIG UUID")
    match = re.fullmatch(
        r"(?:GPU-)?([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
        raw,
        flags=re.IGNORECASE,
    )
    _require(match is not None, f"{label} must be a full physical GPU UUID, not a short ID")
    return match.group(1).casefold()


def validate_cuda_uuid_mapping(*, device_name: str, expected_gpu_uuid: str, observed_gpu_uuid: str,
                               visible_devices: str | None, visible_device_count: int) -> dict[str, Any]:
    """Bind an explicit CUDA logical index to its expected physical GPU UUID."""
    device_name, device_index = parse_explicit_cuda(device_name)
    expected_canonical = canonical_physical_gpu_uuid(
        expected_gpu_uuid, label="Expected physical GPU UUID"
    )
    observed_canonical = canonical_physical_gpu_uuid(
        observed_gpu_uuid, label="CUDA runtime physical GPU UUID"
    )
    _require(type(visible_device_count) is int and visible_device_count > 0
             and device_index < visible_device_count,
             f"Requested {device_name} is outside the CUDA-visible device count")
    _require(observed_canonical == expected_canonical,
             f"CUDA {device_name} resolved to UUID {observed_gpu_uuid}, expected {expected_gpu_uuid}")

    visible_token = None
    visible_token_canonical = None
    if visible_devices is not None:
        tokens = [token.strip() for token in visible_devices.split(",")]
        _require(all(tokens) and len(tokens) == visible_device_count,
                 "CUDA_VISIBLE_DEVICES entries do not match the runtime-visible device count")
        visible_token = tokens[device_index]
        if visible_token.isdigit():
            pass
        else:
            try:
                visible_token_canonical = canonical_physical_gpu_uuid(
                    visible_token, label="CUDA_VISIBLE_DEVICES physical UUID token"
                )
            except ValueError as error:
                raise ValueError(
                    f"CUDA_VISIBLE_DEVICES contains an invalid physical GPU UUID token: {error}"
                ) from error
            _require(visible_token_canonical == expected_canonical,
                     "CUDA_VISIBLE_DEVICES UUID token does not match the expected physical UUID")
    return {
        "requested_device": device_name,
        "logical_index": device_index,
        "visible_device_count": visible_device_count,
        "cuda_visible_devices": visible_devices,
        "visible_token": visible_token,
        "visible_token_canonical": visible_token_canonical,
        "expected_gpu_uuid": expected_gpu_uuid,
        "observed_gpu_uuid": observed_gpu_uuid,
        "expected_gpu_uuid_canonical": expected_canonical,
        "observed_gpu_uuid_canonical": observed_canonical,
        "canonical_gpu_uuid": expected_canonical,
        "verified": True,
    }


def validate_full_validation_variant_uuid(
    *, variant_uuid: Any, current_uuid: Any, recorded_canonical_uuid: Any = None
) -> dict[str, Any]:
    """Match a measured variant and current validation device across UUID spellings."""

    variant_canonical = canonical_physical_gpu_uuid(
        variant_uuid, label="Measured resource-smoke GPU UUID"
    )
    current_canonical = canonical_physical_gpu_uuid(
        current_uuid, label="Full-validation CUDA GPU UUID"
    )
    _require(recorded_canonical_uuid is None or recorded_canonical_uuid == variant_canonical,
             "Measured resource-smoke raw/canonical GPU UUID fields disagree")
    _require(variant_canonical == current_canonical,
             "Full-validation CUDA UUID differs from the measured resource-smoke UUID")
    return {
        "measured_gpu_uuid": variant_uuid,
        "measured_gpu_uuid_canonical": variant_canonical,
        "current_gpu_uuid": current_uuid,
        "current_gpu_uuid_canonical": current_canonical,
        "verified": True,
    }


def _active_memory_guard_report() -> dict[str, Any]:
    import resource

    from SpecEmbedding.utils.task_memory_budget import (
        MAIN_AS_ENV,
        MAIN_DATA_ENV,
        MAIN_PID_ENV,
        MAIN_SID_ENV,
        PROTOCOL_ENV,
    )

    def positive_env_integer(name: str) -> int:
        raw = os.environ.get(name)
        _require(raw is not None and raw.isdigit(), f"Missing or invalid protected-launch variable {name}")
        value = int(raw, 10)
        _require(value > 0, f"Protected-launch variable {name} must be positive")
        return value

    protocol = os.environ.get(PROTOCOL_ENV, "")
    return validate_guard_limits(
        protocol=protocol,
        current_pid=os.getpid(),
        current_sid=os.getsid(0),
        main_pid=positive_env_integer(MAIN_PID_ENV),
        main_sid=positive_env_integer(MAIN_SID_ENV),
        expected_as_bytes=positive_env_integer(MAIN_AS_ENV),
        expected_data_bytes=positive_env_integer(MAIN_DATA_ENV),
        as_limits=resource.getrlimit(resource.RLIMIT_AS),
        data_limits=resource.getrlimit(resource.RLIMIT_DATA),
        process_memory=_proc_memory_bytes(),
    )


def _cuda_compat_probe_impl(*, device_name: str, expected_gpu_uuid: str, output_root: str | Path) -> dict[str, Any]:
    """Run a tiny CUDA forward/backward check after verifying active memory limits."""
    memory_guard_before = _require_protected_launch()
    device_name, device_index = parse_explicit_cuda(device_name)
    root = require_external_root(output_root)
    _require(root.is_relative_to(Path("/data1")) and root != Path("/data1"),
             "CUDA compatibility output must be a new child below /data1")
    _require(not root.exists(), f"CUDA compatibility output already exists: {root}")
    import resource

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable for required resource device {device_name}; no CPU fallback")
    visible_count = torch.cuda.device_count()
    if device_index >= visible_count:
        raise RuntimeError(f"Requested CUDA device is outside the visible set: {device_name}")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    if torch.cuda.current_device() != device_index:
        raise RuntimeError("CUDA runtime selected a different logical device than requested")
    properties = torch.cuda.get_device_properties(device)
    observed_uuid = str(getattr(properties, "uuid", "unavailable"))
    uuid_mapping = validate_cuda_uuid_mapping(
        device_name=device_name,
        expected_gpu_uuid=expected_gpu_uuid,
        observed_gpu_uuid=observed_uuid,
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        visible_device_count=visible_count,
    )

    torch.cuda.synchronize(device)
    allocated_before = int(torch.cuda.memory_allocated(device))
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    inputs = torch.ones((128, 256), dtype=torch.float32, device=device)
    weight = torch.nn.Parameter(torch.full((256, 256), 0.01, dtype=torch.float32, device=device))
    bias = torch.nn.Parameter(torch.zeros((256,), dtype=torch.float32, device=device))
    output = torch.nn.functional.linear(inputs, weight, bias)
    loss = output.square().mean()
    loss.backward()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    tracked = [inputs, weight, bias, output, loss, weight.grad, bias.grad]
    tensor_payload_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tracked)
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    allocated_after = int(torch.cuda.memory_allocated(device))
    _require(tensor_payload_bytes <= CUDA_COMPAT_MAX_TENSOR_BYTES,
             "CUDA compatibility tensors exceeded the registered 32 MiB cap")
    _require(peak_allocated - allocated_before <= CUDA_COMPAT_MAX_TENSOR_BYTES,
             "CUDA compatibility allocator peak exceeded the registered 32 MiB cap")
    post_memory = _proc_memory_bytes()
    memory_guard_after = validate_guard_limits(
        protocol=memory_guard_before["protocol"], current_pid=os.getpid(), current_sid=os.getsid(0),
        main_pid=memory_guard_before["pid"], main_sid=memory_guard_before["session_id"],
        expected_as_bytes=memory_guard_before["rlimit_as_bytes"]["registered"],
        expected_data_bytes=memory_guard_before["rlimit_data_bytes"]["registered"],
        as_limits=resource.getrlimit(resource.RLIMIT_AS),
        data_limits=resource.getrlimit(resource.RLIMIT_DATA),
        process_memory=post_memory,
    )
    return {
        "schema_version": 1,
        "state": "complete_cuda_compatibility_check",
        "promotion_eligible": False,
        "formal_training_started": False,
        "device": uuid_mapping,
        "device_properties": {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "compute_capability": [int(properties.major), int(properties.minor)],
        },
        "torch_version": str(torch.__version__),
        "memory_guard": {"before_cuda": memory_guard_before, "after_cuda": memory_guard_after},
        "cuda_probe": {
            "operation": "tiny float32 linear forward/backward; no optimizer step",
            "shape": {"input": [128, 256], "weight": [256, 256], "output": [128, 256]},
            "tracked_tensor_payload_bytes": tensor_payload_bytes,
            "payload_cap_bytes": CUDA_COMPAT_MAX_TENSOR_BYTES,
            "seconds_synchronized": elapsed,
            "allocated_before_bytes": allocated_before,
            "allocated_after_bytes": allocated_after,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
        },
        "memory_process_before_cuda_bytes": memory_guard_before["process_memory_bytes"],
        "memory_process_after_cuda_bytes": post_memory,
        "wall_clock_bound_seconds": CUDA_COMPAT_TIMEOUT_SECONDS,
    }


def cuda_compat_probe(*, device_name: str, expected_gpu_uuid: str, output_root: str | Path) -> dict[str, Any]:
    """Run one protected CUDA compatibility check under a fixed 120-second bound."""
    report = _run_bounded_phase(
        "cuda-compat", CUDA_COMPAT_TIMEOUT_SECONDS, _cuda_compat_probe_impl,
        device_name=device_name, expected_gpu_uuid=expected_gpu_uuid, output_root=output_root,
    )
    root = require_external_root(output_root)
    report["output_root"] = str(root)
    root.mkdir(parents=True, exist_ok=False)
    write_json_new(root / "compatibility.json", report)
    return report


def _verify_successor_configuration(parent_runtime: dict[str, Any], selection: dict[str, Any],
                                    runtime_template: dict[str, Any]) -> dict[str, Any]:
    from SpecEmbedding.utils.alignment_successor import pairwise_attention_successor_configuration

    pairwise = runtime_template.get("model", {}).get("spec_encoder", {}).get("pairwise_attention")
    fulltrain = runtime_template.get("fulltrain", {})
    _require(isinstance(pairwise, dict), "Runtime template lacks explicit A34 pairwise settings")
    _require(set(GPU_POLICY_KEYS) <= set(fulltrain), "Runtime template lacks the explicit A12 GPU policy")
    gpu_settings = {key: fulltrain[key] for key in GPU_POLICY_KEYS}
    generated = pairwise_attention_successor_configuration(
        parent_runtime, selection, pairwise, gpu_settings, storage_template=runtime_template,
    )
    _require(generated == runtime_template,
             "Runtime template does not equal the canonical A12-to-A34 successor configuration")
    return generated


def _input_receipts(*, data_path: Path, candidate_input: Path, candidate_receipt: dict[str, Any],
                    validation_index: Path, validation_graph_cache: Path) -> dict[str, Any]:
    dataset_files = {
        name: file_receipt(data_path / name)
        for name in ("dataset_manifest.json", "train.pkl", "val.pkl", "candidates_mass.pkl", "invalid_graph_mass.jsonl")
    }
    candidate_source = Path(candidate_receipt["provenance"]["path"]).expanduser().resolve(strict=True)
    candidate_files = {"metadata": file_receipt(candidate_source)}
    for name in ("receipt.json", "verification.json"):
        sibling = candidate_source.parent / name
        candidate_files[name] = file_receipt(sibling)
    cache_root = validation_graph_cache.expanduser().resolve(strict=True)
    _require(cache_root.is_dir(), f"Validation graph cache must be a directory: {cache_root}")
    cache_receipts = {
        name: file_receipt(cache_root / name)
        for name in ("manifest.json", "audit.json")
    }
    return {
        "candidate_input_receipt": file_receipt(candidate_input),
        "candidate_source": candidate_files,
        "dataset": dataset_files,
        "validation_index": file_receipt(validation_index),
        "validation_index_sidecar": file_receipt(validation_index.with_suffix(".json")),
        "validation_graph_cache": {"path": str(cache_root), "receipts": cache_receipts,
                                    "tensor_payloads_loaded": False},
    }


def _verify_input_receipts(expected: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    current = _input_receipts(**kwargs)
    _require(current == expected, "A12 data, candidate, or validation input changed after preparation")
    return current


def _load_production_context(*, parent_runtime: dict[str, Any], selection: dict[str, Any],
                             candidate_input: Path, validation_index: Path,
                             expected_counts: dict[str, int], exclusions: list[int]):
    """Load full training candidates, verify the full validation index, and tokenize full splits."""
    import numpy as np

    from SpecEmbedding.data.datasets_align import AlignGraphDataset
    from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset
    from SpecEmbedding.data.tokenizer import Tokenizer
    from SpecEmbedding.utils.candidate_training import read_candidate_training_input
    from SpecEmbedding.utils.graphormer_probe import validate_complete_candidate_index
    from SpecEmbedding.utils.massspecgym_v15 import classified_full_spectra
    from SpecEmbedding.utils.retrieval_validation import prepared_validation_input

    data_value = selection.get("data_path")
    _require(isinstance(data_value, str) and Path(data_value).is_absolute(),
             "Selection must bind the actual absolute MassSpecGym data_path")
    data_path = Path(data_value).resolve(strict=True)
    parent_settings = parent_runtime["train"]["align"]["candidate_supervision"]
    candidates, observed_receipt, input_fingerprint = read_candidate_training_input(
        candidate_input, data_path, parent_settings, expected_counts, exclusions,
    )
    index_report = validate_complete_candidate_index(candidates, expected_queries=FULL_TRAIN_QUERIES)
    validation_index_report = prepared_validation_input(
        validation_index, data_path, expected_counts, exclusions, parent_runtime["data"]["tokenizer"],
    )
    _require(validation_index_report["queries"] == VALIDATION_QUERIES,
             "Prepared validation index did not cover the complete eligible query split")
    classified, data_audit = classified_full_spectra(
        data_path, expected_counts, exclusions, Tokenizer(**parent_runtime["data"]["tokenizer"]),
    )
    _require(data_audit["expected_epoch_counts"] == {"train": FULL_TRAIN_QUERIES, "val": VALIDATION_QUERIES},
             "Fresh tokenization did not cover the complete frozen train/validation split")
    if candidates.provenance.get("dataset_manifest_sha256") != data_audit["dataset_manifest_sha256"]:
        raise ValueError("Candidate metadata and actual selection.data_path have different manifests")
    augmentation = parent_runtime["augmentation"]
    model_config = parent_runtime["model"]
    align_settings = parent_runtime["train"]["align"]
    train_dataset = AlignGraphDataset(
        data=classified["train_data"], keys=classified["train_keys"], n_views=1,
        is_augment=True, graph_cache_size=align_settings["graph_cache_size"], full_spectra=True,
        graph_policy=model_config["mol_encoder"]["graph_policy"], augment_config=augmentation,
    )
    if len(train_dataset) != FULL_TRAIN_QUERIES:
        raise ValueError("Tokenized training dataset lost full query membership")
    dataset = CandidateAlignDataset(
        train_dataset, candidates,
        dataset_manifest_sha256=observed_receipt["provenance"]["dataset_manifest_sha256"],
        negative_count=parent_settings["negative_count"], seed=SAMPLER_SEED,
        graph_cache_size=parent_settings["graph_cache_size"],
    )
    if len(dataset) != FULL_TRAIN_QUERIES:
        raise ValueError("CandidateAlignDataset lost full query membership")
    target_rows = np.asarray(candidates.metadata["query_target_rows"], dtype=np.int64)
    target_smiles = candidates.metadata["target_smiles"]
    raw_masses = None
    return {
        "data_path": data_path,
        "candidate_dataset": dataset,
        "candidates": candidates,
        "candidate_receipt": observed_receipt,
        "candidate_input_fingerprint": input_fingerprint,
        "index_report": index_report,
        "validation_index_report": validation_index_report,
        "data_audit": data_audit,
        "classified": classified,
        "target_rows": target_rows,
        "target_smiles": target_smiles,
        "raw_masses": raw_masses,
    }


def _sequence_shape_report(context: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    dataset = context["candidate_dataset"]
    classified = context["classified"]
    train = classified["train_data"]
    train_records = []
    for dataset_position, (identity, offset) in enumerate(dataset.base._spectrum_indices):
        raw_query = int(dataset.raw_query_indices[dataset_position])
        item = train[identity][offset]
        mask = np.asarray(item["mask"], dtype=np.bool_)
        train_records.append((int((~mask).sum()), raw_query, int(mask.size)))
    val_records = [item for identity in classified["val_keys"] for item in classified["val_data"][identity]]
    val_shapes = [(int((~np.asarray(item["mask"], dtype=np.bool_)).sum()), int(np.asarray(item["mask"]).size))
                  for item in val_records]
    if len(train_records) != FULL_TRAIN_QUERIES or len(val_records) != VALIDATION_QUERIES:
        raise ValueError("Full train/validation token shape census has incomplete query coverage")
    train_max = max(train_records, key=lambda row: row[0])
    val_max = max(val_shapes, key=lambda row: row[0])
    width = max(row[2] for row in train_records)
    width = max(width, max(row[1] for row in val_shapes))
    _require(width <= PROBE_MAX_TOKENS, "Tokenized train/validation width exceeds A34 max_tokens=100")
    return {
        "full_train_queries_scanned": len(train_records),
        "full_validation_queries_scanned": len(val_records),
        "max_tensor_width": width,
        "max_valid_train_peaks": {"count": train_max[0], "raw_query_index": train_max[1]},
        "max_valid_validation_peaks": {"count": val_max[0], "filtered_query_position": val_shapes.index(val_max)},
        "graph_shape_scope": "Only natural positive/negative graphs in the declared smoke batch are constructed.",
    }


def _first_mass_batch(context: dict[str, Any]) -> list[int]:
    import numpy as np

    from SpecEmbedding.utils.graphormer_probe import fixed_mass_sampler_first_batch
    from SpecEmbedding.utils.mass_batching import molecular_exact_masses

    metadata = context["candidates"].metadata
    raw_query_to_row = np.asarray(metadata["query_target_rows"], dtype=np.int64)
    raw_target_smiles = [metadata["target_smiles"][int(row)] for row in raw_query_to_row]
    raw_masses = molecular_exact_masses(raw_target_smiles)
    dataset_masses = raw_masses[context["candidate_dataset"].raw_query_indices]
    indices = fixed_mass_sampler_first_batch(
        dataset_masses, batch_size=PROBE_BATCH_SIZE, block_size=32, seed=SAMPLER_SEED,
        expected_queries=FULL_TRAIN_QUERIES,
    )
    context["raw_masses"] = raw_masses
    return indices


def _seed_cpu(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)


def _worker_batch(dataset: Any, indices: list[int]) -> tuple[Any, float, dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
    from SpecEmbedding.utils.graphormer_probe import summarize_candidate_batch
    from train_align import seed_worker

    dataset.set_epoch(PROBE_EPOCH)
    generator = torch.Generator(device="cpu").manual_seed(SAMPLER_SEED)
    loader = DataLoader(
        dataset, batch_sampler=[indices], num_workers=4, prefetch_factor=2,
        persistent_workers=False, pin_memory=False, collate_fn=candidate_align_collate_fn,
        worker_init_fn=seed_worker, generator=generator,
    )
    started = time.perf_counter()
    iterator = iter(loader)
    batch = next(iterator)
    try:
        next(iterator)
    except StopIteration:
        pass
    del iterator
    elapsed = time.perf_counter() - started
    summary = summarize_candidate_batch(batch, expected_queries=PROBE_BATCH_SIZE,
                                        max_negatives=PROBE_NEGATIVE_COUNT).as_dict()
    validate_probe_dimensions(
        logical_queries=summary["logical_queries"], token_width=int(batch.anchor[0].shape[1]),
        negative_min=summary["negative_min"], negative_max=summary["negative_max"],
    )
    return batch, elapsed, summary


def _seed_as_loader_worker_zero(seed: int) -> int:
    """Recreate DataLoader's base seed and the train_align.seed_worker RNG setup."""
    import random

    import numpy as np
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    base_seed = int(torch.empty((), dtype=torch.int64).random_(generator=generator).item())
    worker_seed = base_seed % (2**32)
    torch.random.default_generator.manual_seed(base_seed)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    return base_seed


def _local_warm_replay(dataset: Any, indices: list[int]) -> dict[str, Any]:
    from SpecEmbedding.utils.graphormer_probe import prepare_fixed_candidate_batch_with_replay

    worker0_base_seed = _seed_as_loader_worker_zero(SAMPLER_SEED)
    started = time.perf_counter()
    batch, report = prepare_fixed_candidate_batch_with_replay(
        dataset, indices, epoch=PROBE_EPOCH, expected_queries=FULL_TRAIN_QUERIES,
        max_negatives=PROBE_NEGATIVE_COUNT,
    )
    return {"scope": "same-process cache replay; diagnostic only, not four-worker warm-cache timing",
            "worker0_base_seed": worker0_base_seed,
            "seconds": time.perf_counter() - started,
            "batch_sha256": _batch_sha256(batch), "report": report}


def _batch_sha256(batch: Any) -> str:
    from SpecEmbedding.utils.graphormer_probe import prepared_batch_sha256

    return prepared_batch_sha256(batch)


def _graph_shape_report(batch: Any) -> dict[str, Any]:
    """Report the largest observed graph in this selected batch without a full-library graph build."""
    graphs = []
    raw = batch.raw_query_indices.tolist()
    positive = batch.anchor[3]
    negative = batch.negative_graphs
    for role, payload in (("positive", positive), ("negative", negative)):
        if payload is None:
            continue
        ptr = payload.ptr.detach().cpu().tolist()
        edge_index = payload.edge_index.detach().cpu()
        edge_counts = [0] * (len(ptr) - 1)
        if edge_index.numel():
            graph_ids = payload.batch[edge_index[0]].detach().cpu().tolist()
            for graph_id in graph_ids:
                edge_counts[int(graph_id)] += 1
        for graph_position, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
            row = {"role": role, "graph_position": graph_position, "nodes": int(stop - start),
                   "directed_edges": edge_counts[graph_position]}
            if role == "positive":
                row["raw_query_index"] = int(raw[graph_position])
            else:
                query_position = next(i for i in range(len(raw))
                                      if int(batch.negative_ptr[i]) <= graph_position < int(batch.negative_ptr[i + 1]))
                flat_candidate = graph_position
                row.update({"raw_query_index": int(raw[query_position]),
                            "candidate_index": int(batch.candidate_indices[flat_candidate]),
                            "source_position": int(batch.source_positions[flat_candidate])})
            graphs.append(row)
    _require(bool(graphs), "Selected candidate batch contains no molecule graphs")
    max_nodes = max(graphs, key=lambda row: (row["nodes"], row["directed_edges"]))
    max_edges = max(graphs, key=lambda row: (row["directed_edges"], row["nodes"]))
    return {"molecule_graphs_observed": len(graphs), "largest_by_nodes": max_nodes,
            "largest_by_edges": max_edges,
            "scope": "worst observed only within this declared fixed smoke batch; no global molecule census"}


def _validate_parent_recipe(parent_runtime: dict[str, Any]) -> tuple[dict[str, int], list[int]]:
    fulltrain = parent_runtime["fulltrain"]
    counts = fulltrain["expected_counts"]
    exclusions = fulltrain["exclude_val_query_indices"]
    _require(counts == {"train": FULL_TRAIN_QUERIES, "val": RAW_VALIDATION_QUERIES,
                        "test": 17_556}, "A12 full split counts differ from the frozen A34 recipe")
    _require(exclusions == list(VALIDATION_EXCLUSIONS), "A12 validation exclusions differ from the frozen recipe")
    settings = parent_runtime["train"]["align"]
    candidate_settings = settings["candidate_supervision"]
    _require(settings["batching"] == "mass_blocks" and settings["mass_block_size"] == 32
             and settings["batch_size"] == PROBE_BATCH_SIZE and settings["num_workers"] == 4,
             "A12 training batch/worker recipe changed")
    _require(candidate_settings["enabled"] is True and candidate_settings["negative_count"] == PROBE_NEGATIVE_COUNT
             and candidate_settings["loss_weight"] == 2.0,
             "A12 natural candidate count/loss weight changed")
    _require(parent_runtime["data"]["tokenizer"]["max_len"] == PROBE_MAX_TOKENS,
             "A12 production tokenizer must retain its full N100 padded width")
    return counts, exclusions


def _prepare_probe_impl(*, parent_runtime_path: str | Path, selection_path: str | Path,
                        runtime_template_path: str | Path, candidate_input_path: str | Path,
                        validation_index_path: str | Path, validation_graph_cache_path: str | Path,
                        runtime_root: str | Path) -> dict[str, Any]:
    """Verify full inputs, then prepare and bind one declared B128 resource-smoke batch."""
    memory_guard_before = _require_protected_launch()
    root = require_external_root(runtime_root)
    _require(not root.exists(), f"Resource preparation output already exists: {root}")
    parent_path = Path(parent_runtime_path).expanduser().resolve(strict=True)
    selection_file = Path(selection_path).expanduser().resolve(strict=True)
    template_path = Path(runtime_template_path).expanduser().resolve(strict=True)
    candidate_input = Path(candidate_input_path).expanduser().resolve(strict=True)
    validation_index = Path(validation_index_path).expanduser().resolve(strict=True)
    validation_graph_cache = Path(validation_graph_cache_path).expanduser().resolve(strict=True)
    parent_runtime = _read_yaml(parent_path)
    selection = _read_json(selection_file)
    runtime_template = _read_yaml(template_path)
    generated_runtime = _verify_successor_configuration(parent_runtime, selection, runtime_template)
    expected_counts, exclusions = _validate_parent_recipe(parent_runtime)
    expected_counts = dict(expected_counts)

    data_value = selection.get("data_path")
    _require(isinstance(data_value, str) and Path(data_value).is_absolute(),
             "Selection must bind the actual absolute MassSpecGym data_path")
    selected_data_path = Path(data_value).resolve(strict=True)
    pre_context_inputs = _input_receipts(
        data_path=selected_data_path, candidate_input=candidate_input,
        candidate_receipt=_read_json(candidate_input), validation_index=validation_index,
        validation_graph_cache=validation_graph_cache,
    )

    context_started = time.perf_counter()
    context = _load_production_context(
        parent_runtime=parent_runtime, selection=selection, candidate_input=candidate_input,
        validation_index=validation_index,
        expected_counts=expected_counts, exclusions=exclusions,
    )
    production_context_seconds = time.perf_counter() - context_started
    _require(context["data_path"] == selected_data_path,
             "Loaded production context did not use selection.data_path")
    context["validation_index"] = validation_index
    context["validation_graph_cache"] = validation_graph_cache
    input_bindings = _input_receipts(
        data_path=context["data_path"], candidate_input=candidate_input,
        candidate_receipt=context["candidate_receipt"], validation_index=validation_index,
        validation_graph_cache=validation_graph_cache,
    )
    _require(input_bindings == pre_context_inputs, "A12 inputs changed during production context loading")
    validation_report = context["validation_index_report"]
    _require(validation_report["sha256"] == input_bindings["validation_index"]["sha256"]
             and validation_report["receipt_sha256"] == input_bindings["validation_index_sidecar"]["sha256"],
             "Full validation index report differs from its bound index/sidecar bytes")
    census_started = time.perf_counter()
    smiles_census = candidate_smiles_length_census(context["candidates"].metadata["mol_smiles"])
    smiles_census_seconds = time.perf_counter() - census_started
    sequence_shapes = _sequence_shape_report(context)
    indices = _first_mass_batch(context)
    _require(len(indices) == PROBE_BATCH_SIZE, "Mass-block sampler did not select a full B128 smoke batch")
    worker_batch, worker_seconds, summary = _worker_batch(context["candidate_dataset"], indices)
    worker_batch_sha = _batch_sha256(worker_batch)
    warm_replay = _local_warm_replay(context["candidate_dataset"], indices)
    graph_shapes = _graph_shape_report(worker_batch)

    source_receipts = source_bindings()
    final_inputs = _input_receipts(
        data_path=context["data_path"], candidate_input=candidate_input,
        candidate_receipt=context["candidate_receipt"], validation_index=validation_index,
        validation_graph_cache=validation_graph_cache,
    )
    _require(final_inputs == input_bindings, "A12 source inputs changed during preparation")
    _require(source_bindings() == source_receipts, "Probe source changed during preparation")
    memory_guard_after = _active_memory_guard_report()
    val = runtime_template["retrieval_validation"]
    validation_inputs = full_validation_inputs(
        queries=VALIDATION_QUERIES, batch_size=val["spec_batch_size"], max_tokens=100,
        top_k=256, exclusions=exclusions,
    )
    successor_digest = canonical_sha256(generated_runtime)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "state": STATE_PREPARED,
        "scope": "resource_smoke_only; no formal training, model result, promotion, or validation acceptance",
        "created_unix_seconds": int(time.time()),
        "runtime_root": str(root),
        "parent": {"runtime": file_receipt(parent_path), "selection": file_receipt(selection_file),
                   "model_config_sha256": canonical_sha256(parent_runtime["model"])},
        "successor": {"runtime_template": file_receipt(template_path),
                      "runtime_config_sha256": successor_digest,
                      "configuration_factory": "pairwise_attention_successor_configuration",
                      "model_config": generated_runtime["model"], "training_config": generated_runtime["train"]["align"]},
        "candidate_input": str(candidate_input),
        "candidate_input_fingerprint": context["candidate_input_fingerprint"],
        "data_path": str(context["data_path"]),
        "inputs": input_bindings,
        "source_bindings": source_receipts,
        "memory_guard": {"before_heavy_prepare_imports": memory_guard_before,
                         "after_prepare": memory_guard_after},
        "full_index": context["index_report"],
        "candidate_smiles_length_census": {
            **smiles_census,
            "census_seconds": smiles_census_seconds,
        },
        "full_validation_index": context["validation_index_report"],
        "fresh_data_audit": context["data_audit"],
        "smoke_batch": {
            "selection": "first full mass_blocks batch from complete 194119-query A12 mass sampler",
            "dataset_indices": indices,
            "dataset_indices_sha256": hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest(),
            "epoch": PROBE_EPOCH,
            "sampler_seed": SAMPLER_SEED,
            "batch_sha256": worker_batch_sha,
            "summary": summary,
            "dimensions": validate_probe_dimensions(
                logical_queries=summary["logical_queries"], token_width=int(worker_batch.anchor[0].shape[1]),
                negative_min=summary["negative_min"], negative_max=summary["negative_max"],
            ),
            "cpu_worker_preparation": {
                "seconds": worker_seconds, "num_workers": 4, "prefetch_factor": 2,
                "persistent_workers": False, "init_fn": "train_align.seed_worker",
                "purpose": "single declared resource-smoke batch; full dataset membership was validated first",
            },
            "production_context_build_seconds": production_context_seconds,
            "same_process_cache_replay": warm_replay,
            "sequence_shapes": sequence_shapes,
            "molecule_graph_shapes": graph_shapes,
        },
        "full_validation_inputs": {
            **validation_inputs,
            "index_receipt": input_bindings["validation_index"],
            "index_sidecar_receipt": input_bindings["validation_index_sidecar"],
            "validated_index_summary": validation_report,
            "graph_cache_receipts": input_bindings["validation_graph_cache"],
            "measurement": "not measured by the bounded train-step resource probe",
        },
        "measurement_policy": {
            "device": "explicit cuda:N only; no CPU fallback",
            "optimizer": "torch.optim.AdamW(lr=1e-4, weight_decay=1e-4)",
            "gradient_clip_norm": 1.0,
            "loss_path": "CandidateTrainerAlign.training_batch_loss (original bidirectional + natural candidate CE)",
            "candidate_loss_weight": 2.0,
            "gpu_wait_or_admission": "none; existing root dispatch gate owns admission",
            "ram_acceptance": "requires external wrapper/supervisor review; this probe is not cgroup-equivalent",
        },
    }
    root.mkdir(parents=True, exist_ok=False)
    write_json_new(root / "prepare_manifest.json", manifest)
    return manifest


def prepare_probe(*, parent_runtime_path: str | Path, selection_path: str | Path,
                  runtime_template_path: str | Path, candidate_input_path: str | Path,
                  validation_index_path: str | Path, validation_graph_cache_path: str | Path,
                  runtime_root: str | Path, max_seconds: int) -> dict[str, Any]:
    """Run one protected full-input preparation with an in-process deadline."""
    return _run_bounded_phase(
        "prepare", max_seconds, _prepare_probe_impl,
        parent_runtime_path=parent_runtime_path, selection_path=selection_path,
        runtime_template_path=runtime_template_path, candidate_input_path=candidate_input_path,
        validation_index_path=validation_index_path,
        validation_graph_cache_path=validation_graph_cache_path, runtime_root=runtime_root,
    )


def _move_candidate_batch(batch: Any, device: Any) -> Any:
    moved = copy.deepcopy(batch)
    mz, intensity, mask, molecules, labels = moved.anchor
    moved.anchor = (mz.to(device), intensity.to(device), mask.to(device), molecules.to(device), labels)
    if moved.negative_graphs is None:
        raise ValueError("Resource smoke requires natural negative molecule graphs")
    moved.negative_graphs = moved.negative_graphs.to(device)
    return moved


def _sync(device: Any) -> None:
    import torch

    torch.cuda.synchronize(device)


def _set_all_rng(seed: int, device: Any) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.set_device(device)


def _gpu_device_identity(device: Any) -> dict[str, Any]:
    import torch

    properties = torch.cuda.get_device_properties(device)
    raw_uuid = str(getattr(properties, "uuid", "unavailable"))
    identity = {
        "requested_device": str(device),
        "visible_device_index": int(device.index),
        "name": properties.name,
        "total_memory_bytes": int(properties.total_memory),
        "compute_capability": [int(properties.major), int(properties.minor)],
        "uuid": raw_uuid,
        "uuid_canonical": canonical_physical_gpu_uuid(
            raw_uuid, label="CUDA device properties UUID"
        ),
    }
    return identity


def _nvidia_smi_process_usage(device_uuid: str) -> dict[str, Any]:
    """Best-effort identity-scoped physical GPU process query; never waits for free capacity."""
    requested_uuid = device_uuid
    requested_canonical = (
        canonical_physical_gpu_uuid(device_uuid, label="nvidia-smi target GPU UUID")
        if device_uuid.strip() else None
    )
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=8,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"available": False, "reason": str(error), "processes": []}
    if result.returncode != 0:
        return {"available": False, "returncode": result.returncode,
                "stderr": result.stderr.strip()[:500], "processes": []}
    rows = []
    for line in result.stdout.splitlines():
        parts = [value.strip() for value in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            pid, memory = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        try:
            row_canonical = canonical_physical_gpu_uuid(
                parts[2], label="nvidia-smi process-row GPU UUID"
            )
        except ValueError:
            continue
        if requested_canonical is None or row_canonical == requested_canonical:
            rows.append({
                "pid": pid,
                "used_memory_mib": memory,
                "gpu_uuid": parts[2],
                "gpu_uuid_canonical": row_canonical,
            })
    return {"available": True, "current_pid": os.getpid(),
            "requested_gpu_uuid": requested_uuid,
            "requested_gpu_uuid_canonical": requested_canonical,
            "current_process_rows": [row for row in rows if row["pid"] == os.getpid()],
            "all_process_rows_on_device": rows}


def _initialize_candidate_trainer(model: Any, dataset: Any, device: Any, save_dir: Path):
    import hashlib

    import torch
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
    from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign

    loader = DataLoader(dataset, batch_size=PROBE_BATCH_SIZE, shuffle=False, drop_last=False,
                        num_workers=0, collate_fn=candidate_align_collate_fn)
    trainer = CandidateTrainerAlign(
        model, loader, [], device, save_dir=str(save_dir), record_resources=False,
        candidate_loss_weight=2.0,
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
    trainer._active_stage_name = "resource_probe"
    trainer._active_epoch = PROBE_EPOCH
    return trainer


def _save_reload_check(model: Any, model_config: dict[str, Any], path: Path) -> dict[str, Any]:
    import torch

    from SpecEmbedding.utils.formal_alignment import build_formal_alignment

    _sync(next(model.parameters()).device)
    started = time.perf_counter()
    torch.save(model.state_dict(), path)
    _sync(next(model.parameters()).device)
    save_seconds = time.perf_counter() - started
    checkpoint_sha = sha256_file(path)
    checkpoint_bytes = path.stat().st_size
    started = time.perf_counter()
    state = torch.load(path, map_location="cpu", weights_only=True)
    reloaded = build_formal_alignment(model_config)
    reloaded.load_state_dict(state, strict=True)
    reload_seconds = time.perf_counter() - started
    observed = reloaded.state_dict()
    original = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    exact = set(original) == set(observed) and all(torch.equal(original[name], observed[name]) for name in original)
    _require(exact, "Checkpoint save/reload changed the resource-smoke model state")
    return {"path": str(path.resolve()), "sha256": checkpoint_sha, "bytes": checkpoint_bytes,
            "save_seconds": save_seconds, "reload_seconds": reload_seconds,
            "strict_state_dict_reload_bit_identical": True, "promotion_eligible": False}


def _measure_variant(*, name: str, model_config: dict[str, Any], batch: Any, dataset: Any,
                     device: Any, output_dir: Path, source_state: dict[str, Any] | None = None) -> dict[str, Any]:
    import gc

    import torch

    from SpecEmbedding.utils.formal_alignment import build_formal_alignment

    _require(torch.device(device).type == "cuda", "Resource step cannot fall back to CPU")
    torch.cuda.empty_cache()
    _seed_cpu(SAMPLER_SEED)
    model = build_formal_alignment(model_config)
    if source_state is not None:
        model.load_state_dict(source_state, strict=True)
    model = model.to(device)
    model.train()
    trainer = _initialize_candidate_trainer(model, dataset, device, output_dir / f"{name}_trainer")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    torch.cuda.reset_peak_memory_stats(device)
    identity = _gpu_device_identity(device)
    nvidia_before = _nvidia_smi_process_usage(identity["uuid"])
    steps = []
    transfers = []
    for phase in ("cold", "warm"):
        _sync(device)
        started = time.perf_counter()
        moved = _move_candidate_batch(batch, device)
        _sync(device)
        transfer_seconds = time.perf_counter() - started
        transfers.append({"phase": phase, "seconds": transfer_seconds,
                          "scope": "deep copy of the fixed CPU batch plus blocking tensor/PyG transfer"})
        _set_all_rng(SAMPLER_SEED + len(steps), device)
        step = measured_optimizer_step(
            model, optimizer, partial(trainer.training_batch_loss, moved),
            synchronize=lambda: _sync(device), clip_norm=1.0,
        )
        step["phase"] = phase
        step["allocated_bytes_after_step"] = int(torch.cuda.memory_allocated(device))
        step["reserved_bytes_after_step"] = int(torch.cuda.memory_reserved(device))
        step["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        step["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
        steps.append(step)
        del moved
        gc.collect()
        _sync(device)
    checkpoint = _save_reload_check(model, model_config, output_dir / f"{name}_resource_smoke.pth")
    nvidia_after = _nvidia_smi_process_usage(identity["uuid"])
    result = {
        "variant": name,
        "device": identity,
        "nvidia_smi_before": nvidia_before,
        "nvidia_smi_after": nvidia_after,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-4,
                      "clip_norm": 1.0, "steps": 2},
        "loss": "CandidateTrainerAlign.training_batch_loss",
        "transfers": transfers,
        "steps": steps,
        "max_allocated_bytes": max(step["peak_allocated_bytes"] for step in steps),
        "max_reserved_bytes": max(step["peak_reserved_bytes"] for step in steps),
        "checkpoint": checkpoint,
    }
    del optimizer, trainer, model
    gc.collect()
    _sync(device)
    torch.cuda.empty_cache()
    return result


def _measure_probe_impl(*, runtime_root: str | Path, device_name: str) -> dict[str, Any]:
    """Rebuild the bound full inputs and perform only the registered CUDA resource smoke."""
    memory_guard_before = _require_protected_launch()
    device_name, device_index = parse_explicit_cuda(device_name)
    root = require_external_root(runtime_root, must_exist=True)
    manifest_path = root / "prepare_manifest.json"
    manifest = _read_json(manifest_path)
    _require(manifest.get("schema_version") == SCHEMA_VERSION and manifest.get("state") == STATE_PREPARED,
             "Unsupported or incomplete pairwise resource preparation")
    _require(not (root / "measurement").exists(), "Resource measurement already exists; refusing overwrite")
    verified_source_bindings = verify_source_bindings(manifest["source_bindings"])

    parent_path = Path(manifest["parent"]["runtime"]["path"])
    selection_path = Path(manifest["parent"]["selection"]["path"])
    template_path = Path(manifest["successor"]["runtime_template"]["path"])
    parent_runtime = _read_yaml(parent_path)
    selection = _read_json(selection_path)
    runtime_template = _read_yaml(template_path)
    generated_runtime = _verify_successor_configuration(parent_runtime, selection, runtime_template)
    _require(canonical_sha256(generated_runtime) == manifest["successor"]["runtime_config_sha256"],
             "Generated A34 successor configuration changed after prepare")
    counts, exclusions = _validate_parent_recipe(parent_runtime)
    candidate_input = Path(manifest["candidate_input"])
    validation_index = Path(manifest["full_validation_inputs"]["index_receipt"]["path"])
    validation_graph_cache = Path(manifest["full_validation_inputs"]["graph_cache_receipts"]["path"])
    data_value = selection.get("data_path")
    _require(isinstance(data_value, str) and Path(data_value).is_absolute(),
             "Selection must bind the actual absolute MassSpecGym data_path")
    selected_data_path = Path(data_value).resolve(strict=True)
    pre_context_inputs = _input_receipts(
        data_path=selected_data_path, candidate_input=candidate_input,
        candidate_receipt=_read_json(candidate_input), validation_index=validation_index,
        validation_graph_cache=validation_graph_cache,
    )
    _require(pre_context_inputs == manifest["inputs"], "A12 input files changed after prepare")
    context_started = time.perf_counter()
    context = _load_production_context(
        parent_runtime=parent_runtime, selection=selection, candidate_input=candidate_input,
        validation_index=validation_index,
        expected_counts=counts, exclusions=exclusions,
    )
    production_context_seconds = time.perf_counter() - context_started
    _require(context["data_path"] == selected_data_path,
             "Loaded production context did not use selection.data_path")
    _require(context["candidate_input_fingerprint"] == manifest["candidate_input_fingerprint"],
             "Loaded candidate input fingerprint changed after prepare")
    context["validation_index"] = validation_index
    context["validation_graph_cache"] = validation_graph_cache
    current_inputs = _input_receipts(
        data_path=context["data_path"], candidate_input=candidate_input,
        candidate_receipt=context["candidate_receipt"], validation_index=validation_index,
        validation_graph_cache=validation_graph_cache,
    )
    _require(current_inputs == pre_context_inputs, "A12 inputs changed during production context loading")
    validation_report = context["validation_index_report"]
    _require(validation_report == manifest["full_validation_inputs"]["validated_index_summary"],
             "Full validation index membership/receipt changed after prepare")
    census_started = time.perf_counter()
    smiles_census = candidate_smiles_length_census(context["candidates"].metadata["mol_smiles"])
    smiles_census_seconds = time.perf_counter() - census_started
    _require(smiles_census == {
        key: value for key, value in manifest["candidate_smiles_length_census"].items()
        if key != "census_seconds"
    }, "Full candidate SMILES string census changed after prepare")
    sequence_shapes = _sequence_shape_report(context)
    indices = _first_mass_batch(context)
    _require(indices == manifest["smoke_batch"]["dataset_indices"],
             "Full-index mass sampler selected a different declared smoke batch")
    batch, cpu_prepare_seconds, summary = _worker_batch(context["candidate_dataset"], indices)
    batch_sha = _batch_sha256(batch)
    _require(batch_sha == manifest["smoke_batch"]["batch_sha256"],
             "Rebuilt worker batch changed its data, augmentation, or negative metadata")
    warm_replay = _local_warm_replay(context["candidate_dataset"], indices)
    _require(warm_replay["batch_sha256"] == batch_sha,
             "Same-process warm replay changed the fixed logical batch")
    graph_shapes = _graph_shape_report(batch)
    _require(sequence_shapes == manifest["smoke_batch"]["sequence_shapes"],
             "Full train/validation sequence shape census changed")
    _require(graph_shapes == manifest["smoke_batch"]["molecule_graph_shapes"],
             "Selected positive/negative graph shapes changed")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable for required resource device {device_name}; no CPU fallback")
    if device_index >= torch.cuda.device_count():
        raise RuntimeError(f"Requested CUDA device is outside the visible set: {device_name}")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    measure_dir = root / "measurement"
    measure_dir.mkdir(exist_ok=False)

    from SpecEmbedding.utils.formal_alignment import build_formal_alignment

    _seed_cpu(SAMPLER_SEED)
    a12_model = build_formal_alignment(parent_runtime["model"])
    a12_state = {name: value.detach().cpu().clone() for name, value in a12_model.state_dict().items()}
    _seed_cpu(SAMPLER_SEED)
    a34_model = build_formal_alignment(generated_runtime["model"])
    a34_state = {name: value.detach().cpu().clone() for name, value in a34_model.state_dict().items()}
    shared_initialization = validate_shared_initialization(a12_state, a34_state)
    del a12_model, a34_model

    a12 = _measure_variant(name="a12_gine", model_config=parent_runtime["model"], batch=batch,
                           dataset=context["candidate_dataset"], device=device,
                           output_dir=measure_dir, source_state=a12_state)
    a34 = _measure_variant(name="a34_pairwise", model_config=generated_runtime["model"], batch=batch,
                           dataset=context["candidate_dataset"], device=device,
                           output_dir=measure_dir, source_state=a34_state)
    memory_guard_after = _active_memory_guard_report()
    final_inputs = _input_receipts(
        data_path=context["data_path"], candidate_input=candidate_input,
        candidate_receipt=context["candidate_receipt"], validation_index=validation_index,
        validation_graph_cache=validation_graph_cache,
    )
    _require(final_inputs == current_inputs, "A12 inputs changed during CUDA measurement")
    _require(verify_source_bindings(manifest["source_bindings"]) == verified_source_bindings,
             "Probe source changed during CUDA measurement")
    step_ratio = a34["steps"][1]["seconds"] / max(a12["steps"][1]["seconds"], 1e-12)
    measurement = {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_resource_smoke_not_formal_result",
        "runtime_root": str(root),
        "output_root": str(measure_dir),
        "promotion_eligible": False,
        "full_training_completed": False,
        "device": device_name,
        "prepare_manifest_sha256": sha256_file(manifest_path),
        "candidate_input_fingerprint": context["candidate_input_fingerprint"],
        "configuration_bindings": {
            "parent_model_sha256": canonical_sha256(parent_runtime["model"]),
            "successor_model_sha256": canonical_sha256(generated_runtime["model"]),
            "successor_runtime_sha256": manifest["successor"]["runtime_config_sha256"],
            "retrieval_validation_sha256": canonical_sha256(parent_runtime["retrieval_validation"]),
        },
        "source_bindings": verified_source_bindings,
        "memory_guard": {"before_heavy_measure_imports": memory_guard_before,
                         "after_cuda_measurement": memory_guard_after},
        "input_bindings": current_inputs,
        "smoke_batch": {"batch_sha256": batch_sha, "summary": summary,
                        "production_context_build_seconds": production_context_seconds,
                        "candidate_smiles_census_seconds": smiles_census_seconds,
                        "candidate_smiles_length_census": smiles_census,
                        "cpu_four_worker_prepare_seconds": cpu_prepare_seconds,
                        "same_process_cache_replay": warm_replay,
                        "sequence_shapes": sequence_shapes, "molecule_graph_shapes": graph_shapes},
        "shared_initialization": shared_initialization,
        "variants": {"a12_gine": a12, "a34_pairwise": a34},
        "step_cost_screen": {
            "warm_step_ratio_a34_over_a12": step_ratio,
            "over_two_x": step_ratio > 2.0,
            "interpretation": "single fixed-batch resource screen, not a full-epoch estimate",
            "decision": "defer pending a measured fix" if step_ratio > 2.0 else "not rejected by this step-only ratio",
        },
        "full_validation": {
            **manifest["full_validation_inputs"],
            "measured_queries": 0,
            "full_pass_measured": False,
            "acceptance": "not_full_validation_acceptance",
            "required_follow_up": "Root must run the complete fresh A34 and A12 validation pass before acceptance.",
        },
        "limits": [
            "Only one explicitly selected B128 mass-block batch was used; this is not training or a model result.",
            "Molecule graph maxima are worst observed in the selected smoke batch; the full-pool SMILES census reports string lengths only.",
            "CPU warm replay uses a same-process diagnostic; four-worker warm-cache behavior is not inferred.",
            "The root must complete full validation, save/reload phase budget, and process-tree RAM acceptance separately.",
        ],
    }
    write_json_new(measure_dir / "measurement.json", measurement)
    return measurement


def measure_probe(*, runtime_root: str | Path, device_name: str, max_seconds: int) -> dict[str, Any]:
    """Run one explicit-CUDA measurement with an in-process deadline."""
    return _run_bounded_phase(
        "measure", max_seconds, _measure_probe_impl,
        runtime_root=runtime_root, device_name=device_name,
    )


def _require_current_file_receipt(record: dict[str, Any], label: str) -> Path:
    _require(isinstance(record, dict) and isinstance(record.get("path"), str),
             f"Missing {label} file receipt")
    path = Path(record["path"]).expanduser().resolve(strict=True)
    _require(file_receipt(path) == record, f"{label} file changed after preparation/measurement")
    return path


def _full_validation_preflight(*, runtime_root: str | Path, output_root: str | Path,
                               device_name: str, expected_gpu_uuid: str) -> dict[str, Any]:
    memory_guard_before = _require_protected_launch()
    device_name, device_index = parse_explicit_cuda(device_name)
    root = require_external_root(runtime_root, must_exist=True)
    output = require_external_root(output_root)
    _require(output.is_relative_to(Path("/data1")) and output != Path("/data1"),
             "Full-validation resource output must be a new child below /data1")
    _require(not output.exists(), f"Full-validation resource output already exists: {output}")
    _require(not output.is_relative_to(root) and not root.is_relative_to(output),
             "Full-validation output must be separate from the prepared runtime root")

    manifest_path = root / "prepare_manifest.json"
    measurement_path = root / "measurement" / "measurement.json"
    manifest_receipt = file_receipt(manifest_path)
    measurement_receipt = file_receipt(measurement_path)
    manifest = _read_json(manifest_path)
    measurement = _read_json(measurement_path)
    _require(manifest.get("schema_version") == SCHEMA_VERSION
             and manifest.get("state") == STATE_PREPARED
             and manifest.get("runtime_root") == str(root),
             "Full-validation resource phase received an invalid preparation manifest")
    _require(measurement.get("schema_version") == SCHEMA_VERSION
             and measurement.get("state") == "complete_resource_smoke_not_formal_result"
             and measurement.get("runtime_root") == str(root)
             and measurement.get("output_root") == str(root / "measurement"),
             "Full-validation resource phase requires this runtime's completed measurement")
    cost_gate = validate_full_validation_cost_gate(measurement)
    _require(measurement.get("prepare_manifest_sha256") == manifest_receipt["sha256"],
             "Measurement is not bound to the current preparation manifest")
    _require(measurement.get("device") == device_name,
             "Full-validation CUDA device differs from the measured A12/A34 device")

    verified_source = verify_source_bindings(manifest["source_bindings"])
    _require(measurement.get("source_bindings") == verified_source,
             "Measurement and preparation source fingerprints differ")

    parent_path = _require_current_file_receipt(manifest["parent"]["runtime"], "A12 runtime")
    selection_path = _require_current_file_receipt(manifest["parent"]["selection"], "A12 selection")
    template_path = _require_current_file_receipt(
        manifest["successor"]["runtime_template"], "A34 runtime template",
    )
    parent_runtime = _read_yaml(parent_path)
    selection = _read_json(selection_path)
    runtime_template = _read_yaml(template_path)
    generated_runtime = _verify_successor_configuration(parent_runtime, selection, runtime_template)
    successor_sha = canonical_sha256(generated_runtime)
    _require(successor_sha == manifest["successor"]["runtime_config_sha256"],
             "A12-to-A34 runtime configuration changed after preparation")
    counts, exclusions = _validate_parent_recipe(parent_runtime)
    validation_inputs = manifest["full_validation_inputs"]
    validation_settings = full_validation_settings(parent_runtime, runtime_template, validation_inputs)
    configuration_bindings = {
        "parent_model_sha256": canonical_sha256(parent_runtime["model"]),
        "successor_model_sha256": canonical_sha256(generated_runtime["model"]),
        "successor_runtime_sha256": successor_sha,
        "retrieval_validation_sha256": canonical_sha256(parent_runtime["retrieval_validation"]),
    }
    _require(manifest["parent"]["model_config_sha256"] == configuration_bindings["parent_model_sha256"]
             and measurement.get("configuration_bindings") == configuration_bindings,
             "Measurement or preparation model/retrieval configuration SHA changed")

    data_value = selection.get("data_path")
    _require(isinstance(data_value, str) and Path(data_value).is_absolute()
             and manifest.get("data_path") == data_value,
             "Full validation must use the actual absolute selection.data_path")
    data_path = Path(data_value).resolve(strict=True)
    candidate_input = Path(manifest["candidate_input"]).expanduser().resolve(strict=True)
    index_record = validation_inputs["index_receipt"]
    cache_record = validation_inputs["graph_cache_receipts"]
    validation_index = Path(index_record["path"]).expanduser().resolve(strict=True)
    validation_graph_cache = Path(cache_record["path"]).expanduser().resolve(strict=True)
    current_inputs = _input_receipts(
        data_path=data_path, candidate_input=candidate_input,
        candidate_receipt=_read_json(candidate_input), validation_index=validation_index,
        validation_graph_cache=validation_graph_cache,
    )
    _require(current_inputs == manifest["inputs"] == measurement.get("input_bindings"),
             "A12 dataset, candidate, validation-index, or graph-cache inputs changed")
    _require(measurement.get("candidate_input_fingerprint") == manifest["candidate_input_fingerprint"],
             "Full candidate input fingerprint differs from the prepared and measured run")

    expected_checkpoints = {
        "a12_gine": "a12_gine_resource_smoke.pth",
        "a34_pairwise": "a34_pairwise_resource_smoke.pth",
    }
    measured_variants = measurement.get("variants")
    _require(isinstance(measured_variants, dict) and set(measured_variants) == set(expected_checkpoints),
             "Measurement is missing an A12 or A34 smoke checkpoint")
    checkpoint_paths: dict[str, Path] = {}
    for name, filename in expected_checkpoints.items():
        variant = measured_variants[name]
        checkpoint = variant.get("checkpoint") if isinstance(variant, dict) else None
        expected_path = (root / "measurement" / filename).resolve(strict=True)
        _require(isinstance(checkpoint, dict)
                 and Path(checkpoint.get("path", "")).resolve() == expected_path,
                 f"{name} checkpoint path is not the measured resource-smoke artifact")
        observed = file_receipt(expected_path)
        _require(observed == {"path": checkpoint["path"], "bytes": checkpoint["bytes"],
                              "sha256": checkpoint["sha256"]},
                 f"{name} resource-smoke checkpoint SHA/size changed")
        _require(checkpoint.get("promotion_eligible") is False
                 and checkpoint.get("strict_state_dict_reload_bit_identical") is True,
                 f"{name} checkpoint is not a verified non-promotable resource-smoke state")
        checkpoint_paths[name] = expected_path
        saved_seconds = checkpoint.get("save_seconds")
        prior_reload_seconds = checkpoint.get("reload_seconds")
        _require(all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
                     for value in (saved_seconds, prior_reload_seconds)),
                 f"{name} checkpoint save/reload timing receipt is invalid")

    observed_cost_report = file_receipt(measurement_path)
    _require(observed_cost_report == measurement_receipt,
             "Measurement receipt changed during full-validation preflight")
    return {
        "memory_guard_before": memory_guard_before,
        "device_name": device_name,
        "device_index": device_index,
        "expected_gpu_uuid": expected_gpu_uuid,
        "runtime_root": root,
        "output_root": output,
        "manifest_path": manifest_path,
        "manifest_receipt": manifest_receipt,
        "measurement_path": measurement_path,
        "measurement_receipt": measurement_receipt,
        "manifest": manifest,
        "measurement": measurement,
        "cost_gate": cost_gate,
        "source_bindings": verified_source,
        "parent_runtime": parent_runtime,
        "runtime_template": runtime_template,
        "generated_runtime": generated_runtime,
        "configuration_bindings": configuration_bindings,
        "counts": counts,
        "exclusions": exclusions,
        "validation_settings": validation_settings,
        "data_path": data_path,
        "candidate_input": candidate_input,
        "validation_index": validation_index,
        "validation_graph_cache": validation_graph_cache,
        "input_bindings": current_inputs,
        "checkpoint_paths": checkpoint_paths,
    }


def _resource_full_validation_variant(*, name: str, model_config: dict[str, Any], checkpoint_path: Path,
                                      checkpoint_receipt: dict[str, Any], validator: Any,
                                      device: Any, expected_molecules: int) -> dict[str, Any]:
    import gc

    import torch

    from SpecEmbedding.utils.formal_alignment import build_formal_alignment

    memory_before = _active_memory_guard_report()
    process_before = _proc_memory_bytes()
    started = time.perf_counter()
    model = build_formal_alignment(model_config)
    build_seconds = time.perf_counter() - started
    started = time.perf_counter()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    incompatibility = model.load_state_dict(state, strict=True)
    load_seconds = time.perf_counter() - started
    _require(not incompatibility.missing_keys and not incompatibility.unexpected_keys,
             f"{name} strict resource-checkpoint reload reported incompatible state keys")

    _sync(device)
    started = time.perf_counter()
    model = model.to(device)
    _sync(device)
    transfer_seconds = time.perf_counter() - started
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = int(torch.cuda.memory_allocated(device))
    reserved_before = int(torch.cuda.memory_reserved(device))
    process_before_validation = _proc_memory_bytes()
    guard_before_validation = _active_memory_guard_report()
    _sync(device)
    validation_started = time.perf_counter()
    metrics = validator(model, device, 0, "resource_full_validation")
    _sync(device)
    validation_seconds = time.perf_counter() - validation_started
    _require(isinstance(metrics, dict) and metrics.get("queries") == VALIDATION_QUERIES,
             f"{name} full validation did not encode the complete 19,423-query split")
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    allocated_after = int(torch.cuda.memory_allocated(device))
    reserved_after = int(torch.cuda.memory_reserved(device))
    process_after = _proc_memory_bytes()
    memory_after = _active_memory_guard_report()
    report = {
        "state": "complete_resource_only_full_validation",
        "variant": name,
        "checkpoint": {
            **checkpoint_receipt,
            "prior_save_seconds": checkpoint_receipt["save_seconds"],
            "prior_strict_reload_seconds": checkpoint_receipt["reload_seconds"],
            "full_validation_reload_strict": True,
        },
        "checkpoint_reload": {
            "model_build_cpu_seconds": build_seconds,
            "state_load_cpu_seconds": load_seconds,
            "model_transfer_seconds_synchronized": transfer_seconds,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        "full_validation": {
            "queries_encoded": int(metrics["queries"]),
            "molecules_encoded": expected_molecules,
            "seconds_synchronized": validation_seconds,
            "returned_retrieval_metrics_discarded": True,
            "scores_and_ranks_persisted": False,
        },
        "cuda_memory_bytes": {
            "allocated_before_validation": allocated_before,
            "reserved_before_validation": reserved_before,
            "allocated_after_validation": allocated_after,
            "reserved_after_validation": reserved_after,
            "peak_allocated_during_validation": peak_allocated,
            "peak_reserved_during_validation": peak_reserved,
        },
        "process_memory_before_checkpoint_bytes": process_before,
        "process_memory_before_validation_bytes": process_before_validation,
        "process_memory_after_validation_bytes": process_after,
        "memory_guard": {
            "before_checkpoint_reload": memory_before,
            "before_validation": guard_before_validation,
            "after_validation": memory_after,
        },
    }
    del state, model, metrics
    gc.collect()
    _sync(device)
    torch.cuda.empty_cache()
    return report


def _verify_validation_graph_cache_receipt(
    receipt: dict[str, Any], *, expected_directory: Path,
    expected_cache_files: dict[str, Any], expected_molecules: int,
) -> None:
    """Check the receipt contract returned by ``load_validation_graph_cache``."""
    manifest = expected_cache_files.get("manifest.json", {})
    audit = expected_cache_files.get("audit.json", {})
    provenance = receipt.get("provenance") if isinstance(receipt, dict) else None
    _require(isinstance(receipt, dict)
             and receipt.get("directory") == str(expected_directory)
             and receipt.get("manifest_sha256") == manifest.get("sha256")
             and receipt.get("audit_sha256") == audit.get("sha256")
             and isinstance(provenance, dict)
             and provenance.get("molecules") == expected_molecules,
             "Read-only audited validation graph cache differs from the prepared binding")


def _full_validation_probe_impl(*, runtime_root: str | Path, device_name: str,
                                expected_gpu_uuid: str, output_root: str | Path) -> dict[str, Any]:
    """Freshly encode the complete fixed validation inputs for both smoke states; persist costs only."""
    preflight = _full_validation_preflight(
        runtime_root=runtime_root, output_root=output_root,
        device_name=device_name, expected_gpu_uuid=expected_gpu_uuid,
    )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable for required resource device {preflight['device_name']}; no CPU fallback")
    if preflight["device_index"] >= torch.cuda.device_count():
        raise RuntimeError(f"Requested CUDA device is outside the visible set: {preflight['device_name']}")
    device = torch.device(preflight["device_name"])
    torch.cuda.set_device(device)
    _require(torch.cuda.current_device() == preflight["device_index"],
             "CUDA runtime selected a different logical validation device")
    identity = _gpu_device_identity(device)
    uuid_binding = validate_cuda_uuid_mapping(
        device_name=preflight["device_name"], expected_gpu_uuid=preflight["expected_gpu_uuid"],
        observed_gpu_uuid=identity["uuid"], visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        visible_device_count=torch.cuda.device_count(),
    )
    variant_uuid_bindings = []
    for variant_name, variant in preflight["measurement"]["variants"].items():
        variant_device = variant.get("device")
        _require(isinstance(variant_device, dict),
                 "Measured resource-smoke variant has no bound physical GPU identity")
        variant_uuid_binding = validate_full_validation_variant_uuid(
            variant_uuid=variant_device.get("uuid"),
            current_uuid=identity["uuid"],
            recorded_canonical_uuid=variant_device.get("uuid_canonical"),
        )
        variant_uuid_bindings.append({"variant": variant_name, **variant_uuid_binding})

    # Claim the output before expensive full-index/cache loading. A failed phase
    # leaves an empty new directory as evidence and is never silently retried.
    preflight["output_root"].mkdir(parents=True, exist_ok=False)

    from SpecEmbedding.utils.retrieval_validation import (
        AlignmentRetrievalValidator,
        _protect_retrieval_validation_worker,
        load_validation_graph_cache,
        load_validation_index,
        validation_index_receipt,
    )

    index_started = time.perf_counter()
    index = load_validation_index(
        preflight["validation_index"], preflight["data_path"],
        preflight["counts"], preflight["exclusions"],
        preflight["parent_runtime"]["data"]["tokenizer"],
    )
    expected_index_sidecar = validation_index_receipt(index, preflight["validation_index"])
    sidecar_path = preflight["validation_index"].with_suffix(".json")
    _require(_read_json(sidecar_path) == expected_index_sidecar,
             "Full validation index sidecar differs from the loaded complete index")
    index_report = {
        "path": str(preflight["validation_index"]),
        "receipt_sha256": sha256_file(sidecar_path),
        **expected_index_sidecar,
    }
    expected_index_report = preflight["manifest"]["full_validation_inputs"]["validated_index_summary"]
    _require(index_report == expected_index_report,
             "Full validation index membership/receipt differs from the prepared manifest")
    _require(index_report["queries"] == VALIDATION_QUERIES
             and index_report["molecules"] == 827_600
             and len(index["sequences"]) == VALIDATION_QUERIES,
             "Full validation index must contain 19,423 queries and 827,600 molecules")
    candidate_shape = tuple(int(value) for value in index["candidate_indices"].shape)
    _require(len(candidate_shape) == 2 and candidate_shape[0] == VALIDATION_QUERIES
             and 0 < candidate_shape[1] <= 256,
             "Full validation candidate matrix differs from the complete top-256 input")
    max_tokens = max(len(sequence["mz"]) for sequence in index["sequences"])
    _require(max_tokens <= PROBE_MAX_TOKENS,
             "Full validation sequence exceeds the registered N100 token width")
    index_seconds = time.perf_counter() - index_started

    graph_started = time.perf_counter()
    graph_cache, graph_cache_receipt = load_validation_graph_cache(
        preflight["validation_index"], index, preflight["validation_graph_cache"],
    )
    graph_seconds = time.perf_counter() - graph_started
    expected_cache_files = preflight["input_bindings"]["validation_graph_cache"]["receipts"]
    _verify_validation_graph_cache_receipt(
        graph_cache_receipt,
        expected_directory=preflight["validation_graph_cache"],
        expected_cache_files=expected_cache_files,
        expected_molecules=827_600,
    )

    validation_settings = SimpleNamespace(**preflight["validation_settings"])
    validator = AlignmentRetrievalValidator(index, validation_settings, graph_cache=graph_cache)
    probe_loader = validator.molecule_loader(torch.Generator(device="cpu").manual_seed(0))
    start_method = multiprocessing.get_start_method(allow_none=False)
    _require(start_method == "fork" and probe_loader.num_workers == 4
             and probe_loader.worker_init_fn is _protect_retrieval_validation_worker
             and probe_loader.batch_size == validation_settings.mol_batch_size,
             "Full validation did not retain the four-fork-worker protected molecule loader")
    del probe_loader

    checkpoint_save_reload = {
        name: {
            "save_seconds": preflight["measurement"]["variants"][name]["checkpoint"]["save_seconds"],
            "strict_reload_seconds": preflight["measurement"]["variants"][name]["checkpoint"]["reload_seconds"],
        }
        for name in ("a12_gine", "a34_pairwise")
    }
    validation_started = time.perf_counter()
    a12 = _resource_full_validation_variant(
        name="a12_gine_random_two_step", model_config=preflight["parent_runtime"]["model"],
        checkpoint_path=preflight["checkpoint_paths"]["a12_gine"],
        checkpoint_receipt=preflight["measurement"]["variants"]["a12_gine"]["checkpoint"],
        validator=validator, device=device, expected_molecules=len(index["mol_smiles"]),
    )
    a34 = _resource_full_validation_variant(
        name="a34_pairwise_random_two_step", model_config=preflight["generated_runtime"]["model"],
        checkpoint_path=preflight["checkpoint_paths"]["a34_pairwise"],
        checkpoint_receipt=preflight["measurement"]["variants"]["a34_pairwise"]["checkpoint"],
        validator=validator, device=device, expected_molecules=len(index["mol_smiles"]),
    )
    _sync(device)
    full_phase_seconds = time.perf_counter() - validation_started

    memory_guard_after = _active_memory_guard_report()
    final_inputs = _input_receipts(
        data_path=preflight["data_path"], candidate_input=preflight["candidate_input"],
        candidate_receipt=_read_json(preflight["candidate_input"]),
        validation_index=preflight["validation_index"],
        validation_graph_cache=preflight["validation_graph_cache"],
    )
    _require(final_inputs == preflight["input_bindings"],
             "Full validation source inputs changed while encoding")
    _require(verify_source_bindings(preflight["manifest"]["source_bindings"]) == preflight["source_bindings"],
             "Full validation source files changed while encoding")
    _require(file_receipt(preflight["manifest_path"]) == preflight["manifest_receipt"]
             and file_receipt(preflight["measurement_path"]) == preflight["measurement_receipt"],
             "Preparation or measurement receipt changed while encoding")
    for name, checkpoint_path in preflight["checkpoint_paths"].items():
        receipt = preflight["measurement"]["variants"][name]["checkpoint"]
        _require(file_receipt(checkpoint_path) == {
            "path": receipt["path"], "bytes": receipt["bytes"], "sha256": receipt["sha256"],
        }, f"{name} checkpoint changed during full validation")

    report = {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_resource_only_full_validation",
        "scope": "random two-step checkpoints; resource timing only; retrieval metrics intentionally discarded",
        "formal_model_result": False,
        "promotion_eligible": False,
        "used_for_checkpoint_selection": False,
        "test_evaluated": False,
        "device": {**uuid_binding, **identity},
        "measured_variant_uuid_bindings": variant_uuid_bindings,
        "runtime_root": str(preflight["runtime_root"]),
        "output_root": str(preflight["output_root"]),
        "prepare_manifest": preflight["manifest_receipt"],
        "measurement_receipt": preflight["measurement_receipt"],
        "source_bindings": preflight["source_bindings"],
        "input_bindings": final_inputs,
        "configuration_bindings": preflight["configuration_bindings"],
        "step_cost_gate": preflight["cost_gate"],
        "validation_inputs": {
            "index": index_report,
            "graph_cache": graph_cache_receipt,
            "queries": VALIDATION_QUERIES,
            "molecules": len(index["mol_smiles"]),
            "candidate_matrix_shape": list(candidate_shape),
            "max_sequence_tokens": max_tokens,
            "spectrum_batch_size": validation_settings.spec_batch_size,
            "molecule_batch_size": validation_settings.mol_batch_size,
            "molecule_workers": validation_settings.num_workers,
            "worker_start_method": start_method,
            "worker_init_callback": f"{_protect_retrieval_validation_worker.__module__}.{_protect_retrieval_validation_worker.__name__}",
            "top_k": list(validation_settings.top_k),
            "full_pass_measured": True,
            "formal_validation_acceptance": False,
        },
        "input_preparation_seconds": {
            "validation_index_load_and_verify": index_seconds,
            "readonly_graph_cache_verify": graph_seconds,
        },
        "checkpoint_save_reload_timings_from_step_measurement": checkpoint_save_reload,
        "full_validation_phase_seconds": full_phase_seconds,
        "variants": {"a12_gine": a12, "a34_pairwise": a34},
        "memory_guard_before_heavy_validation_imports": preflight["memory_guard_before"],
        "memory_guard_after_both_variants": memory_guard_after,
        "limits": [
            "Both complete passes freshly encoded the full 827,600-molecule cache and all 19,423 validation queries.",
            "The validator's retrieval metrics were computed internally but discarded; scores, ranks, and snapshots were not saved.",
            "The two checkpoints came from the bounded random two-step resource smoke and are not formal model checkpoints.",
            "This phase does not replace formal checkpoint validation, model selection, test evaluation, or process-tree RAM acceptance.",
        ],
    }
    write_json_new(preflight["output_root"] / "full_validation_resource.json", report)
    return report


def full_validation_probe(*, runtime_root: str | Path, device_name: str, expected_gpu_uuid: str,
                          output_root: str | Path, max_seconds: int) -> dict[str, Any]:
    """Run both full validation encoders under an explicit in-process wall-clock bound."""
    return _run_bounded_phase(
        "full-validation", max_seconds, _full_validation_probe_impl,
        runtime_root=runtime_root, device_name=device_name,
        expected_gpu_uuid=expected_gpu_uuid, output_root=output_root,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    prepare = subparsers.add_parser("prepare", help="bind full inputs and prepare one fixed B128 smoke batch")
    prepare.add_argument("--parent-runtime", required=True)
    prepare.add_argument("--selection", required=True)
    prepare.add_argument("--runtime-template", required=True,
                         help="canonical A34 runtime template produced by the successor configuration generator")
    prepare.add_argument("--candidate-input", required=True)
    prepare.add_argument("--validation-index", required=True)
    prepare.add_argument("--validation-graph-cache", required=True)
    prepare.add_argument("--runtime-root", required=True)
    prepare.add_argument("--max-seconds", type=int, required=True,
                         help=f"in-process wall-clock bound (maximum {MAX_PHASE_SECONDS})")
    measure = subparsers.add_parser("measure", help="revalidate prepared bindings and measure on explicit CUDA")
    measure.add_argument("--runtime-root", required=True)
    measure.add_argument("--device", required=True, help="explicit cuda:N; CPU fallback is forbidden")
    measure.add_argument("--max-seconds", type=int, required=True,
                         help=f"in-process wall-clock bound (maximum {MAX_PHASE_SECONDS})")
    compatibility = subparsers.add_parser(
        "cuda-compat", help="verify one protected explicit-CUDA UUID and a tiny forward/backward step"
    )
    compatibility.add_argument("--device", required=True, help="explicit cuda:N; CPU fallback is forbidden")
    compatibility.add_argument("--expected-gpu-uuid", required=True)
    compatibility.add_argument("--output-root", required=True,
                               help="new directory below /data1 for the compatibility receipt")
    full_validation = subparsers.add_parser(
        "full-validation",
        help="measure complete fresh A12/A34 validation resource costs on random two-step states",
    )
    full_validation.add_argument("--runtime-root", required=True)
    full_validation.add_argument("--device", required=True, help="explicit cuda:N; CPU fallback is forbidden")
    full_validation.add_argument("--expected-gpu-uuid", required=True)
    full_validation.add_argument("--output-root", required=True,
                                  help="new separate directory below /data1; existing output is rejected")
    full_validation.add_argument("--max-seconds", type=int, required=True,
                                  help=f"in-process wall-clock bound (maximum {MAX_PHASE_SECONDS})")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.phase == "prepare":
        report = prepare_probe(
            parent_runtime_path=args.parent_runtime, selection_path=args.selection,
            runtime_template_path=args.runtime_template, candidate_input_path=args.candidate_input,
            validation_index_path=args.validation_index,
            validation_graph_cache_path=args.validation_graph_cache, runtime_root=args.runtime_root,
            max_seconds=args.max_seconds,
        )
    elif args.phase == "measure":
        report = measure_probe(runtime_root=args.runtime_root, device_name=args.device,
                               max_seconds=args.max_seconds)
    elif args.phase == "cuda-compat":
        report = cuda_compat_probe(device_name=args.device, expected_gpu_uuid=args.expected_gpu_uuid,
                                   output_root=args.output_root)
    else:
        report = full_validation_probe(
            runtime_root=args.runtime_root, device_name=args.device,
            expected_gpu_uuid=args.expected_gpu_uuid, output_root=args.output_root,
            max_seconds=args.max_seconds,
        )
    print(json.dumps({"state": report["state"], "runtime_root": report.get("runtime_root"),
                      "output_root": report.get("output_root"), "device": report.get("device")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
