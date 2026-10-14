"""Bounded resource-only A34 pressure checks.

The probe composes the frozen production resource helpers. It does not own a
training path and its adversarial batch never changes the formal sampler.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1
GIB = 1024**3
TIB = 1024**4
MAX_WALL_SECONDS = 900
EXPECTED_BATCH_SIZE = 128
EXPECTED_NEGATIVES = 16
EXPECTED_TOKEN_WIDTH = 100
MAX_CACHE_BATCHES = 32
EXPECTED_WORKERS = 4
EXPECTED_GRAPH_CACHE_SIZE = 10_000
EXPECTED_R6_COMMIT = "e84f52c8a6c6d5b29fddb68baf4297d8612fb59e"
CPU_ONLY_STATE = "complete_cpu_resource_only_pressure"
PRE_REGISTERED_ESTIMATE = {
    "task_tree_ram_gib": [14, 24],
    "single_gpu_vram_gib": [8, 16],
    "elapsed_seconds": [180, MAX_WALL_SECONDS],
    "minimum_gpu_free_mib": 20_000,
}
CPU_ONLY_ESTIMATE = {
    "task_tree_ram_gib": [14, 24],
    "elapsed_seconds": [60, 300],
    "wall_clock_limit_seconds": MAX_WALL_SECONDS,
    "main_rlimit_as_tib": 64,
    "main_rlimit_data_gib": 32,
    "worker_rlimit_data_gib": 8,
    "task_tree_rss_stop_gib": 48,
    "minimum_host_available_gib": 321,
    "workers": EXPECTED_WORKERS,
    "prefetch_factor": 2,
    "torch_threads": 1,
}

SHAPE_CODE_FILES = (
    "diagnose_candidate_shape_bounds.py",
    "SpecEmbedding/data/datasets_candidates.py",
    "SpecEmbedding/data/graph_utils.py",
    "SpecEmbedding/utils/candidate_shape_bounds.py",
    "SpecEmbedding/utils/candidate_training.py",
    "SpecEmbedding/utils/graphormer_probe.py",
    "SpecEmbedding/utils/mass_batching.py",
    "SpecEmbedding/utils/pairwise_resource_probe.py",
    "SpecEmbedding/utils/task_memory_budget.py",
    "SpecEmbedding/utils/training_candidates.py",
    "train_align.py",
)
PAIRWISE_SHAPE_SYMBOLS = (
    "MEMORY_PROTOCOL_ENV",
    "SMILES_LENGTH_BINS",
    "SMILES_TAIL_COUNT",
    "_proc_memory_bytes",
    "_require",
    "_active_memory_guard_report",
    "_require_protected_launch",
    "candidate_smiles_length_census",
    "validate_guard_limits",
)
SHAPE_RESULT_KEYS = (
    "logical_queries",
    "positive_graphs",
    "negative_graphs",
    "total_graphs",
    "maximum_graphs_for_B128_N16",
    "actual_unaugmented_graph_tensor_counts",
    "string_length_node_upper_bound_for_this_batch",
    "simple_graph_directed_edge_theoretical_ceiling_for_this_batch",
    "graph_policy",
)

_WORKER_DATASET: Any = None
_WORKER_ID: int | None = None
_SIDECAR_ROOT: Path | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_receipt(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve(strict=True)
    _require(source.is_file(), f"Expected a bound file: {source}")
    return {"path": str(source), "bytes": source.stat().st_size, "sha256": sha256_file(source)}


def _validate_pressure_output(output_root: str | Path) -> Path:
    output = Path(output_root).expanduser().resolve()
    _require(output.is_absolute() and output.is_relative_to(Path("/data1")) and output != Path("/data1"),
             "Pressure output must be a new child directory under /data1")
    _require(not output.exists(), f"Refusing to overwrite pressure output: {output}")
    return output


def _validate_memory_guard_output(memory_guard_output_dir: str | Path) -> Path:
    output = Path(memory_guard_output_dir).expanduser().resolve()
    _require(output.is_absolute() and output.is_relative_to(Path("/data1"))
             and output != Path("/data1"),
             "Memory-guard output must be a dedicated child directory under /data1")
    return output


def _current_process_identity() -> dict[str, int]:
    raw = Path("/proc/self/stat").read_text(encoding="ascii")
    closing = raw.rfind(")")
    _require(closing >= 0, "Malformed /proc/self/stat: missing command terminator")
    fields = raw[closing + 2 :].split()
    _require(len(fields) > 19 and fields[19].isdigit(),
             "Malformed /proc/self/stat: missing process starttime")
    identity = {"pid": os.getpid(), "starttime": int(fields[19]), "sid": os.getsid(0)}
    _require(identity["pid"] > 0 and identity["starttime"] > 0 and identity["sid"] > 0,
             "Current protected process identity is invalid")
    return identity


def _same_digest_receipts(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(
        isinstance(left.get(key), Mapping)
        and isinstance(right.get(key), Mapping)
        and left[key].get("bytes") == right[key].get("bytes")
        and left[key].get("sha256") == right[key].get("sha256")
        for key in set(left) | set(right)
    ) and set(left) == set(right)


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        _require(bool(line.strip()), f"Empty memory-guard event at line {line_number}: {path}")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Malformed memory-guard event at line {line_number}: {path}") from error
        _require(isinstance(record, dict), f"Memory-guard event must be an object at line {line_number}")
        records.append(record)
    _require(bool(records), f"Memory-guard event log is empty: {path}")
    return records


def validate_supervisor_guard_receipt(
    receipt_path: str | Path, expected_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the completed outer memory guard and its four fork-worker registrations."""
    receipt_file = Path(receipt_path).expanduser().resolve(strict=True)
    receipt_before = file_receipt(receipt_file)
    receipt = _read_json(receipt_file)
    expected_budget = {
        "main_as_bytes": 64 * TIB,
        "main_data_bytes": 32 * GIB,
        "task_rss_stop_bytes": 48 * GIB,
        "min_host_available_bytes": 321 * GIB,
        "max_owned_children": EXPECTED_WORKERS,
        "worker_data_bytes": 8 * GIB,
    }
    _require(receipt.get("receipt_type") == "process_boundary_terminal"
             and receipt.get("terminal_state") == "completed"
             and receipt.get("payload_exit_code") == 0,
             "CPU reference memory-guard receipt is not a successful terminal receipt")
    _require(receipt.get("cleanup_verified") is True and receipt.get("guards_intact") is True
             and receipt.get("cleanup_errors") == [] and receipt.get("failure_reason") is None
             and receipt.get("sentinel_cleanup_verified") is True
             and receipt.get("sentinel_exit_code") == 0,
             "CPU reference memory guard did not verify limits and complete child/sentinel cleanup")
    _require(receipt.get("budget") == expected_budget,
             "CPU reference memory-guard budget differs from the registered pressure limits")
    identity = receipt.get("main_identity")
    _require(isinstance(identity, Mapping)
             and all(identity.get(key) == expected_identity.get(key) for key in ("pid", "starttime", "sid")),
             "CPU reference guard main PID/starttime/session differs from the pressure process")
    _require(receipt.get("worker_registration_count") == EXPECTED_WORKERS,
             "CPU reference memory guard did not register exactly four fork workers")
    artifact_names = receipt.get("raw_artifacts")
    _require(isinstance(artifact_names, Mapping) and artifact_names.get("events") == "events.jsonl",
             "CPU reference memory-guard receipt does not bind its raw worker event log")
    events_path = receipt_file.parent / artifact_names["events"]
    events_before = file_receipt(events_path)
    events = _read_json_lines(events_path)
    registrations = [event.get("registration") for event in events if event.get("event") == "worker_registered"]
    _require(len(registrations) == EXPECTED_WORKERS
             and all(isinstance(item, Mapping) for item in registrations),
             "CPU reference event log lacks exactly four worker registration records")
    observed_workers = set()
    for registration in registrations:
        _require(registration.get("role") == "dataloader_worker"
                 and registration.get("ppid") == expected_identity["pid"]
                 and registration.get("sid") == expected_identity["sid"]
                 and registration.get("rlimit_as") == [64 * TIB, 64 * TIB]
                 and registration.get("rlimit_data") == [8 * GIB, 8 * GIB]
                 and type(registration.get("pid")) is int and registration["pid"] > 0
                 and type(registration.get("starttime")) is int and registration["starttime"] > 0,
                 "CPU reference worker event differs from the observed fork-worker receipt contract")
        observed_workers.add((registration["pid"], registration["starttime"]))
    _require(len(observed_workers) == EXPECTED_WORKERS,
             "CPU reference worker event log repeats a worker identity")
    receipt_after = file_receipt(receipt_file)
    events_after = file_receipt(events_path)
    _require(receipt_after == receipt_before and events_after == events_before,
             "CPU reference guard receipt/events changed while being verified")
    return {
        "receipt": receipt_before,
        "events": events_before,
        "terminal_state": receipt["terminal_state"],
        "payload_exit_code": receipt["payload_exit_code"],
        "cleanup_verified": receipt["cleanup_verified"],
        "guards_intact": receipt["guards_intact"],
        "worker_registration_count": EXPECTED_WORKERS,
        "workers_exited_by_verified_cleanup": True,
        "registered_worker_identities": [
            {"pid": pid, "starttime": starttime} for pid, starttime in sorted(observed_workers)
        ],
    }


def validate_cpu_reference_report(
    report_path: str | Path, expected_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pin a completed CPU-only report, its internal status, and outer guard receipt."""
    path = Path(report_path).expanduser().resolve(strict=True)
    report_receipt = file_receipt(path)
    _require(isinstance(expected_sha256, str) and len(expected_sha256) == 64
             and all(character in "0123456789abcdef" for character in expected_sha256),
             "CPU reference SHA-256 must be a lowercase digest")
    _require(report_receipt["sha256"] == expected_sha256,
             "CPU reference report SHA-256 differs from the explicit pinned digest")
    report = _read_json(path)
    _require(report.get("schema_version") == SCHEMA_VERSION
             and report.get("state") == CPU_ONLY_STATE
             and report.get("formal_training") is False
             and report.get("promotion_eligible") is False
             and report.get("full_validation_completed") is False
             and report.get("cuda_runtime_queried") is False
             and report.get("cuda_allocations") is False
             and "models" not in report and "cuda_admission" not in report
             and "shared_parent_initialization" not in report,
             "CPU reference is not a completed CPU resource-only report")
    status_path = path.parent / "status.json"
    status_receipt = file_receipt(status_path)
    status = _read_json(status_path)
    _require(status.get("state") == CPU_ONLY_STATE and status.get("report") == report_receipt,
             "CPU reference status does not bind its completed report")
    process_identity = report.get("task_process_identity")
    _require(isinstance(process_identity, Mapping)
             and all(type(process_identity.get(key)) is int and process_identity[key] > 0
                     for key in ("pid", "starttime", "sid")),
             "CPU reference lacks its actual PID/starttime/session identity")
    guard = report.get("memory_guard")
    _require(isinstance(guard, Mapping)
             and guard.get("receipt_expected_after_payload_exit") is True
             and isinstance(guard.get("receipt_path"), str),
             "CPU reference does not bind the expected outer memory-guard terminal receipt")
    guard_receipt_path = Path(guard["receipt_path"]).expanduser().resolve(strict=True)
    guard_verification = validate_supervisor_guard_receipt(guard_receipt_path, process_identity)
    _require(isinstance(report.get("binding_fingerprints"), Mapping)
             and isinstance(report.get("reconstructed_r3_shape"), Mapping)
             and isinstance(report.get("cache_growth"), Mapping),
             "CPU reference is missing source/input/shape/cache fingerprints")
    cache = report["cache_growth"]
    _require(type(cache.get("batches")) is int and 0 < cache["batches"] <= MAX_CACHE_BATCHES
             and cache.get("observation_phase") == "cpu_only"
             and isinstance(cache.get("workers"), list)
             and len(cache["workers"]) == EXPECTED_WORKERS,
             "CPU reference cache report is incomplete or not from the CPU-only phase")
    _require(file_receipt(path) == report_receipt and file_receipt(status_path) == status_receipt,
             "CPU reference report/status changed while being verified")
    return report, {
        "report": report_receipt,
        "status": status_receipt,
        "memory_guard": guard_verification,
    }


def validate_cpu_reference_fingerprints(
    report: Mapping[str, Any], expected: Mapping[str, Any],
) -> None:
    observed = report.get("binding_fingerprints")
    _require(isinstance(observed, Mapping), "CPU reference has no binding fingerprint map")
    _require(set(observed) == set(expected), "CPU reference fingerprint sections are incomplete")
    for key in expected:
        if key == "helper_cli":
            _require(isinstance(observed[key], Mapping) and isinstance(expected[key], Mapping)
                     and _same_digest_receipts(observed[key], expected[key]),
                     "CPU reference helper/CLI SHA fingerprints differ")
        else:
            _require(observed[key] == expected[key],
                     f"CPU reference {key} fingerprint differs from the current R6 inputs/configuration")


def _verify_r6_commit(root: str | Path) -> str:
    """Require the prepared source tree and execution tree to be frozen R6."""
    base = Path(root).expanduser().resolve(strict=True)
    result = subprocess.run(
        ["git", "-C", str(base), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    commit = result.stdout.strip()
    _require(commit == EXPECTED_R6_COMMIT,
             f"Expected frozen R6 commit {EXPECTED_R6_COMMIT}, found {commit or '<empty>'}")
    return commit


def _source_receipt_map(bindings: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    files = bindings.get("files")
    _require(isinstance(files, Mapping) and files, "Source bindings have no file map")
    result: dict[str, dict[str, Any]] = {}
    for relative, receipt in files.items():
        _require(isinstance(relative, str) and not Path(relative).is_absolute(),
                 "Bound source key must be a relative path")
        _require(isinstance(receipt, Mapping), f"Malformed source receipt: {relative}")
        size, digest = receipt.get("bytes"), receipt.get("sha256")
        _require(type(size) is int and size >= 0, f"Malformed source byte count: {relative}")
        _require(isinstance(digest, str) and len(digest) == 64,
                 f"Malformed source digest: {relative}")
        result[relative] = {"bytes": size, "sha256": digest, "path": receipt.get("path")}
    params = bindings.get("params")
    _require(isinstance(params, Mapping) and type(params.get("bytes")) is int
             and isinstance(params.get("sha256"), str) and len(params["sha256"]) == 64,
             "Malformed params source receipt")
    result["params.yaml"] = {
        "bytes": params["bytes"], "sha256": params["sha256"], "path": params.get("path")
    }
    return result


def normalized_source_bindings(bindings: Mapping[str, Any], root: str | Path) -> dict[str, Any]:
    """Rebase only receipt paths; byte counts and hashes remain immutable."""
    base = Path(root).expanduser().resolve(strict=True)
    _require(base.is_dir(), f"Source root is not a directory: {base}")
    result = copy.deepcopy(dict(bindings))
    result["root"] = str(base)
    for relative, receipt in result["files"].items():
        receipt["path"] = str((base / relative).resolve())
    result["params"]["path"] = str((base / "params.yaml").resolve())
    return result


def compare_bound_source_tree(bindings: Mapping[str, Any], root: str | Path) -> dict[str, Any]:
    """Verify every frozen relative source receipt and return an explicit path map."""
    base = Path(root).expanduser().resolve(strict=True)
    entries = _source_receipt_map(bindings)
    mappings = []
    for relative, expected in sorted(entries.items()):
        current_path = base / relative
        observed = file_receipt(current_path)
        _require(observed["bytes"] == expected["bytes"] and observed["sha256"] == expected["sha256"],
                 f"Source/params bytes or SHA changed for {relative}")
        old_path = expected.get("path")
        _require(isinstance(old_path, str), f"Source receipt lacks its old path: {relative}")
        mappings.append({
            "relative_path": relative,
            "old_path": str(Path(old_path).resolve()),
            "new_path": str(current_path.resolve()),
            "bytes": observed["bytes"],
            "sha256": observed["sha256"],
            "path_changed": str(Path(old_path).resolve()) != str(current_path.resolve()),
        })
    return {
        "root": str(base),
        "all_relative_files_match": True,
        "file_count_including_params": len(mappings),
        "path_compatibility": mappings,
    }


def _load_core_from_root(source_root: str | Path, *, module_name: str) -> Any:
    root = Path(source_root).expanduser().resolve(strict=True)
    path = root / "SpecEmbedding/utils/pairwise_resource_probe.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    _require(spec is not None and spec.loader is not None, f"Cannot import bound core: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_prepare_source_bindings(manifest: Mapping[str, Any], current_root: str | Path) -> dict[str, Any]:
    """Use the production verifier, then prove any path-only rebinding explicitly."""
    bindings = manifest.get("source_bindings")
    _require(isinstance(bindings, Mapping), "R6 prepare manifest has no source_bindings")
    old_root = bindings.get("root")
    _require(isinstance(old_root, str), "R6 prepare source binding lacks its root")
    old_root_path = Path(old_root).expanduser().resolve(strict=True)
    old_commit = _verify_r6_commit(old_root_path)
    expected_core = _source_receipt_map(bindings)
    _require("SpecEmbedding/utils/pairwise_resource_probe.py" in expected_core,
             "R6 source binding omits pairwise_resource_probe.py")

    old_core = _load_core_from_root(old_root_path, module_name="_a34_pressure_old_bound_core")
    verified_old = old_core.verify_source_bindings(dict(bindings))
    _require(verified_old == dict(bindings),
             "Production verify_source_bindings did not return the exact R6 binding")

    new_root = Path(current_root).expanduser().resolve(strict=True)
    current_commit = _verify_r6_commit(new_root)
    compatibility = compare_bound_source_tree(bindings, new_root)
    current_core = _load_core_from_root(new_root, module_name="_a34_pressure_current_core")
    rebased = normalized_source_bindings(bindings, new_root)
    verified_current = current_core.verify_source_bindings(rebased)
    _require(verified_current == rebased,
             "Production verifier rejected the explicitly rebased current source tree")
    return {
        "production_old_manifest_verifier": "passed_without_mutating_manifest",
        "old_root": str(old_root_path),
        "old_bound_commit": old_commit,
        "current_root": str(new_root),
        "current_execution_commit": current_commit,
        "current_production_verifier": "passed_against_path_rebased_receipts",
        "compatibility": compatibility,
        "old_bindings_sha256": hashlib.sha256(
            json.dumps(dict(bindings), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def _ast_symbol_hash(path: Path, names: Sequence[str]) -> dict[str, str]:
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected = {}
    for node in tree.body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name):
                name = targets[0].id
        if name in names:
            selected[name] = hashlib.sha256(
                ast.dump(node, annotate_fields=True, include_attributes=False).encode("utf-8")
            ).hexdigest()
    _require(set(selected) == set(names), f"Missing required bound symbols in {path}")
    return selected


def validate_shape_source_compatibility(shape_result: Mapping[str, Any], current_root: str | Path) -> dict[str, Any]:
    """Require exact shape-code hashes; allow only proven irrelevant core-file drift."""
    source = shape_result.get("source_and_input_bindings")
    _require(isinstance(source, Mapping), "R3 shape result has no source/input bindings")
    old_files = source.get("source_files")
    _require(isinstance(old_files, Mapping), "R3 shape result has no source file receipts")
    root = Path(current_root).expanduser().resolve(strict=True)
    comparisons = []
    for relative in SHAPE_CODE_FILES:
        expected = old_files.get(relative)
        _require(isinstance(expected, Mapping), f"R3 shape result omits source file {relative}")
        observed = file_receipt(root / relative)
        if relative == "SpecEmbedding/utils/pairwise_resource_probe.py":
            old_path = Path(expected["path"]).expanduser().resolve(strict=True)
            old_receipt = file_receipt(old_path)
            _require(old_receipt["bytes"] == expected.get("bytes")
                     and old_receipt["sha256"] == expected.get("sha256"),
                     "Bound R3 original pairwise source changed before AST compatibility check")
            old_symbols = _ast_symbol_hash(old_path, PAIRWISE_SHAPE_SYMBOLS)
            new_symbols = _ast_symbol_hash(root / relative, PAIRWISE_SHAPE_SYMBOLS)
            _require(old_symbols == new_symbols,
                     "R3/R6 pairwise core changed a symbol used by the shape diagnostic")
            scope = "file_hash_changed; shape-callable AST hashes match exactly"
        else:
            _require(observed["bytes"] == expected.get("bytes")
                     and observed["sha256"] == expected.get("sha256"),
                     f"R3 shape-related source changed: {relative}")
            old_symbols = new_symbols = None
            scope = "exact_file_bytes_and_sha256"
        comparisons.append({
            "relative_path": relative,
            "old_path": str(Path(expected["path"]).resolve()),
            "new_path": observed["path"],
            "old_bytes": expected["bytes"],
            "new_bytes": observed["bytes"],
            "old_sha256": expected["sha256"],
            "new_sha256": observed["sha256"],
            "compatibility_scope": scope,
            "compatible_symbols": new_symbols,
        })
    return {"all_shape_sources_compatible": True, "comparisons": comparisons}


def validate_shape_status(
    shape_result_path: str | Path, shape_status_path: str | Path,
    shape_result: Mapping[str, Any], shape_status: Mapping[str, Any],
) -> dict[str, Any]:
    result_file = file_receipt(shape_result_path)
    status_file = file_receipt(shape_status_path)
    _require(shape_status.get("state") == "complete_candidate_shape_resource_diagnostic",
             "R3 shape status is not complete")
    _require(shape_status.get("result_sha256") == result_file["sha256"],
             "R3 shape status is not bound to result.json")
    expected_result = (Path(shape_status.get("output", "")).expanduser().resolve() / "result.json")
    _require(str(expected_result) == result_file["path"],
             "R3 shape status points to a different result file")
    _require(shape_result.get("state") == "complete_candidate_shape_resource_diagnostic",
             "R3 shape result is incomplete")
    return {"result": result_file, "status": status_file, "state": shape_status["state"]}


def validate_shape_dataset_pairing(
    dataset_to_raw: Sequence[Any], shape_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Recheck the R3 dataset-index/raw-query identity bridge against R6."""
    import struct

    _require(len(dataset_to_raw) > 0, "R6 candidate dataset has an empty raw-query mapping")
    seen = bytearray(len(dataset_to_raw))
    digest = hashlib.sha256()
    for dataset_index, raw_value in enumerate(dataset_to_raw):
        _require(type(raw_value) is int or getattr(raw_value, "dtype", None) is not None,
                 f"Invalid dataset-to-raw value at {dataset_index}")
        raw_query = int(raw_value)
        _require(0 <= raw_query < len(dataset_to_raw) and not seen[raw_query],
                 "R6 dataset-to-raw mapping is not a full permutation")
        seen[raw_query] = 1
        digest.update(struct.pack("<q", raw_query))
    _require(all(seen), "R6 dataset-to-raw mapping omits raw queries")
    observed_hash = digest.hexdigest()
    expected = shape_result.get("row_shape_bounds", {}).get("dataset_to_raw_query_sha256_le_int64")
    _require(isinstance(expected, str) and observed_hash == expected,
             "R6 dataset-to-raw mapping differs from the R3 shape binding")
    selected = shape_result.get("registered_epoch1_sampler", {}).get("maximum_bound_batch")
    _require(isinstance(selected, Mapping), "R3 shape result has no registered stress batch")
    dataset_indices, raw_indices = selected.get("dataset_indices"), selected.get("raw_query_indices")
    _require(isinstance(dataset_indices, list) and isinstance(raw_indices, list)
             and len(dataset_indices) == EXPECTED_BATCH_SIZE == len(raw_indices),
             "R3 stress batch lacks complete B128 dataset/raw identity lists")
    _require(len(set(dataset_indices)) == EXPECTED_BATCH_SIZE
             and len(set(raw_indices)) == EXPECTED_BATCH_SIZE,
             "R3 stress batch repeats a dataset or raw query identity")
    for dataset_index, raw_query in zip(dataset_indices, raw_indices, strict=True):
        _require(type(dataset_index) is int and type(raw_query) is int
                 and 0 <= dataset_index < len(dataset_to_raw)
                 and int(dataset_to_raw[dataset_index]) == raw_query,
                 "R3 stress batch dataset/raw query pair differs from the R6 production mapping")
    return {
        "dataset_to_raw_query_sha256_le_int64": observed_hash,
        "queries": len(dataset_to_raw),
        "permutation_verified": True,
        "selected_batch_pairing_verified": True,
        "selected_dataset_indices_sha256": hashlib.sha256(
            b"".join(struct.pack("<q", int(value)) for value in dataset_indices)
        ).hexdigest(),
    }


def validate_shape_configuration(shape_result: Mapping[str, Any], prepare_manifest: Mapping[str, Any],
                                 parent_runtime: Mapping[str, Any]) -> dict[str, Any]:
    recipe = shape_result.get("parent_recipe")
    _require(isinstance(recipe, Mapping), "R3 shape result has no parent recipe")
    align = parent_runtime.get("train", {}).get("align", {})
    settings = align.get("candidate_supervision", {})
    counts = parent_runtime.get("fulltrain", {}).get("expected_counts")
    expected_counts = {"train": 194_119, "val": 19_429, "test": 17_556}
    fresh_counts = prepare_manifest.get("fresh_data_audit", {}).get("expected_epoch_counts")
    _require(counts == expected_counts
             and fresh_counts == {"train": 194_119, "val": 19_423}
             and fresh_counts["val"] == counts["val"] - len(
                 prepare_manifest.get("fresh_data_audit", {}).get(
                     "validation_exclusion_report", {}
                 ).get("query_indices", [])
             ),
             "R6 fresh eligible epoch counts do not follow the bound raw split/exclusion recipe")
    _require(recipe.get("batch_size") == EXPECTED_BATCH_SIZE
             and recipe.get("block_size") == 32
             and recipe.get("sampler") == "mass_blocks"
             and recipe.get("sampler_seed") == 42
             and recipe.get("graph_policy") == "rdkit_sanitized"
             and recipe.get("candidate_settings") == settings
             and recipe.get("expected_counts") == expected_counts
             and recipe.get("validation_exclusions") == [7686, 7687, 7688, 8464, 8465, 8466],
             "R3 shape recipe differs from the R6 frozen parent dataset/configuration")
    source = shape_result.get("source_and_input_bindings", {})
    r6_inputs = prepare_manifest.get("inputs", {})
    old_candidate = source.get("candidate_input_receipt", {})
    new_candidate = r6_inputs.get("candidate_input_receipt", {})
    _require(isinstance(old_candidate, Mapping) and isinstance(new_candidate, Mapping)
             and old_candidate.get("sha256") == new_candidate.get("sha256"),
             "R3 shape and R6 preparation bind different candidate inputs")
    old_candidate_index = source.get("candidate_index", {})
    old_full_index = old_candidate_index.get("full_index") if isinstance(old_candidate_index, Mapping) else None
    _require(old_candidate_index.get("dataset_manifest_sha256")
             == prepare_manifest.get("fresh_data_audit", {}).get("dataset_manifest_sha256")
             and old_candidate_index.get("metadata", {}).get("sha256")
             == prepare_manifest.get("inputs", {}).get("candidate_source", {}).get("metadata", {}).get("sha256")
             and old_full_index == prepare_manifest.get("full_index"),
             "R3 shape and R6 preparation full candidate/dataset identity differs")
    _require(source.get("a12_runtime", {}).get("sha256")
             == prepare_manifest.get("parent", {}).get("runtime", {}).get("sha256")
             and source.get("a12_selection", {}).get("sha256")
             == prepare_manifest.get("parent", {}).get("selection", {}).get("sha256"),
             "R3 shape and R6 preparation do not share the frozen A12 runtime/selection")
    old_prepare_binding = source.get("prepare_manifest")
    _require(isinstance(old_prepare_binding, Mapping), "R3 shape result lacks its prepare manifest binding")
    old_prepare_path = Path(old_prepare_binding.get("path", "")).expanduser().resolve(strict=True)
    old_prepare_receipt = file_receipt(old_prepare_path)
    _require(old_prepare_receipt["bytes"] == old_prepare_binding.get("bytes")
             and old_prepare_receipt["sha256"] == old_prepare_binding.get("sha256"),
             "R3 shape prepare manifest no longer matches its recorded receipt")
    old_prepare = _read_json(old_prepare_path)
    old_model_sha = old_prepare.get("parent", {}).get("model_config_sha256")
    _require(isinstance(old_model_sha, str) and len(old_model_sha) == 64
             and old_model_sha == prepare_manifest.get("parent", {}).get("model_config_sha256"),
             "R3 shape and R6 prepare bind different A12 parent model configurations")
    _require(old_prepare.get("successor", {}).get("model_config")
             == prepare_manifest.get("successor", {}).get("model_config"),
             "R3 shape and R6 prepare bind different A34 model configurations")
    return {
        "dataset_config_model_and_input_compatible": True,
        "candidate_settings": dict(settings),
        "expected_counts": expected_counts,
        "candidate_input_sha256": old_candidate["sha256"],
        "dataset_manifest_sha256": old_candidate_index["dataset_manifest_sha256"],
        "candidate_metadata_sha256": old_candidate_index["metadata"]["sha256"],
        "full_index": old_full_index,
        "a12_runtime_sha256": source["a12_runtime"]["sha256"],
        "a12_selection_sha256": source["a12_selection"]["sha256"],
        "parent_model_config_sha256": old_model_sha,
        "shape_prepare_manifest": old_prepare_receipt,
    }


def compare_reconstructed_shape(observed: Mapping[str, Any], expected: Mapping[str, Any]) -> dict[str, Any]:
    mismatches = []
    for key in SHAPE_RESULT_KEYS:
        if observed.get(key) != expected.get(key):
            mismatches.append(key)
    _require(not mismatches, "Rebuilt R6 graph specs do not exactly match R3 shape fields: "
             + ", ".join(mismatches))
    return {"exact_fields_matched": list(SHAPE_RESULT_KEYS), "mismatches": []}


def summarize_arbitrary_b128_bound(bound: Mapping[str, Any]) -> dict[str, Any]:
    """Report the loose simple-graph ceiling without attempting to materialize it."""
    nodes = bound.get("node_upper_bound")
    _require(type(nodes) is int and nodes > 0, "Arbitrary B128 bound has no positive node total")
    return {
        "source_scope": bound.get("scope"),
        "logical_queries": bound.get("logical_queries"),
        "smiles_length_node_upper_bound": nodes,
        "simple_graph_directed_edge_ceiling": nodes * (nodes - 1),
        "materialized": False,
        "interpretation": (
            "order-independent sum of the 128 largest per-query SMILES atom bounds; "
            "not an observed or jointly sampled batch. N(N-1) is only a theoretical "
            "simple-graph ceiling, not a molecular-edge estimate."
        ),
    }


def _activate_source_root(root: str | Path) -> None:
    base = Path(root).expanduser().resolve(strict=True)
    existing = sys.modules.get("SpecEmbedding")
    if existing is not None:
        package_paths = [Path(item).resolve() for item in getattr(existing, "__path__", ())]
        _require(package_paths and package_paths[0] == (base / "SpecEmbedding").resolve(),
                 "A different SpecEmbedding package is already imported; refusing mixed worktree execution")
    resolved = str(base)
    sys.path[:] = [item for item in sys.path if str(Path(item or ".").resolve()) != resolved]
    sys.path.insert(0, resolved)


def _rebuild_arbitrary_bound(metadata: Mapping[str, Any], dataset: Any,
                             shape_result: Mapping[str, Any]) -> dict[str, Any]:
    from SpecEmbedding.utils.candidate_shape_bounds import (
        all_target_row_shape_bounds,
        arbitrary_batch_node_upper_bound,
        hash_integer_sequence,
        map_row_bounds_to_queries,
        reorder_raw_query_values_for_dataset,
        target_row_shape_bound,
    )

    row_bounds = all_target_row_shape_bounds(metadata, negative_count=EXPECTED_NEGATIVES)
    query_rows = metadata["query_target_rows"]
    query_bounds = map_row_bounds_to_queries(row_bounds, query_rows)
    dataset_bounds = reorder_raw_query_values_for_dataset(query_bounds, dataset.raw_query_indices)
    arbitrary = arbitrary_batch_node_upper_bound(query_bounds, batch_size=EXPECTED_BATCH_SIZE)
    expected = shape_result.get("arbitrary_b128_node_upper_bound")
    _require(isinstance(expected, Mapping) and dict(arbitrary) == dict(expected),
             "R6 arbitrary B128 SMILES node upper bound differs from the R3 report")
    old_hashes = shape_result.get("row_shape_bounds", {})
    max_query = min(range(len(query_bounds)), key=lambda index: (-query_bounds[index], index))
    max_row = min(range(len(row_bounds)), key=lambda index: (-row_bounds[index], index))
    row_detail = target_row_shape_bound(metadata, max_row, negative_count=EXPECTED_NEGATIVES)
    reconstructed = {
        "target_row_bounds_sha256_le_int64": hash_integer_sequence(row_bounds),
        "query_bounds_sha256_le_int64": hash_integer_sequence(query_bounds),
        "dataset_query_bounds_sha256_le_int64": hash_integer_sequence(dataset_bounds),
        "dataset_to_raw_query_sha256_le_int64": hash_integer_sequence(dataset.raw_query_indices),
        "target_rows_processed_once": len(row_bounds),
        "raw_queries_mapped": len(query_bounds),
        "queries_reusing_target_rows": len(query_rows) - len(set(int(value) for value in query_rows)),
        "maximum_per_query": {
            "raw_query_index": max_query,
            "strict_node_upper_bound": int(query_bounds[max_query]),
            "target_row": int(query_rows[max_query]),
        },
        "maximum_target_row": {
            "target_row": row_detail.target_row,
            "target_smiles_length": row_detail.target_smiles_length,
            "distinct_negative_identities": row_detail.distinct_negative_identities,
            "selected_negative_group_max_lengths": list(row_detail.selected_negative_group_lengths),
            "strict_node_upper_bound": row_detail.node_upper_bound,
        },
    }
    for key, value in reconstructed.items():
        _require(old_hashes.get(key) == value,
                 f"R6 recomputed all-query bound differs from R3 shape field {key}")
    return {**reconstructed, "arbitrary_b128": summarize_arbitrary_b128_bound(arbitrary)}


def graph_tensor_bytes(graph: Any) -> int:
    """Count tensor payload bytes stored in a PyG-like graph object."""
    total = 0
    values = graph.to_dict().values() if hasattr(graph, "to_dict") else (
        vars(graph).values() if hasattr(graph, "__dict__") else ()
    )
    stack = list(values)
    while stack:
        value = stack.pop()
        if isinstance(value, Mapping):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
        elif hasattr(value, "numel") and callable(value.numel) and hasattr(value, "element_size"):
            total += int(value.numel()) * int(value.element_size())
    return total


def validate_stress_batch_contract(*, batch_size: int, token_width: int, mask_is_bool: bool,
                                   all_masked_rows: int, negative_counts: Sequence[int]) -> None:
    _require(batch_size == EXPECTED_BATCH_SIZE, "Shape-pressure batch must retain logical B128")
    _require(token_width == EXPECTED_TOKEN_WIDTH, "Shape-pressure spectra must retain N100")
    _require(mask_is_bool and all_masked_rows == 0,
             "Shape-pressure batch has a malformed boolean padding mask or empty spectrum")
    _require(len(negative_counts) == EXPECTED_BATCH_SIZE
             and all(count == EXPECTED_NEGATIVES for count in negative_counts),
             "Shape-pressure batch must contain 16 stress negatives for each of 128 queries")


def validate_stress_identity_specs(specs: Sequence[Any], *, negative_count: int = EXPECTED_NEGATIVES) -> None:
    _require(len(specs) == negative_count + 1, "Stress row does not contain one positive and the full negative budget")
    positive = specs[0]
    _require(positive.role == "positive" and positive.candidate_index is None
             and positive.source_position is None and bool(positive.identity_2d),
             "Stress positive is missing its target 2D identity")
    identities = set()
    for position, spec in enumerate(specs[1:]):
        _require(spec.role == "negative" and type(spec.candidate_index) is int
                 and spec.candidate_index >= 0 and type(spec.source_position) is int
                 and spec.source_position >= 0 and isinstance(spec.identity_2d, str)
                 and bool(spec.identity_2d) and isinstance(spec.smiles, str) and bool(spec.smiles)
                 and spec.smiles_length == len(spec.smiles),
                 f"Stress negative {position} has malformed candidate/source identity")
        _require(spec.identity_2d != positive.identity_2d and spec.identity_2d not in identities,
                 "Stress negatives contain the positive identity or duplicate a 2D identity")
        identities.add(spec.identity_2d)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _cache_snapshot(dataset: Any, worker_id: int, batches: int, queries: int) -> dict[str, Any]:
    inner = dataset.inner
    candidate = {
        "entries": len(inner._graphs),
        "entry_cap": int(inner.graph_cache_size),
        "capacity_bounded": int(inner.graph_cache_size) > 0,
        "tensor_bytes": int(inner._pressure_cache_counters["tensor_bytes"]),
        "hits": int(inner._pressure_cache_counters["hits"]),
        "misses": int(inner._pressure_cache_counters["misses"]),
        "evictions": int(inner._pressure_cache_counters["evictions"]),
        "observed_max_entries": int(inner._pressure_cache_counters["observed_max_entries"]),
    }
    base_capacity = int(inner.base.graph_cache_size)
    positive_counters = inner._pressure_positive_cache_counters
    positive = {
        "entries": len(inner.base._mol_cache),
        "entry_cap": base_capacity if base_capacity > 0 else None,
        "capacity_bounded": base_capacity > 0 or base_capacity == 0,
        "cache_mode": "disabled" if base_capacity == 0 else (
            "bounded_lru" if base_capacity > 0 else "unbounded_lru"
        ),
        "tensor_bytes": int(positive_counters["tensor_bytes"]),
        "hits": int(positive_counters["hits"]),
        "misses": int(positive_counters["misses"]),
        "evictions": int(positive_counters["evictions"]),
        "observed_max_entries": int(positive_counters["observed_max_entries"]),
    }
    candidate["tensor_bytes_per_entry_mean"] = (
        candidate["tensor_bytes"] / candidate["entries"] if candidate["entries"] else None
    )
    positive["tensor_bytes_per_entry_mean"] = (
        positive["tensor_bytes"] / positive["entries"] if positive["entries"] else None
    )
    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "candidate_graph_cache": candidate,
        "positive_graph_cache": positive,
        "tensor_bytes_scope": (
            "per-worker graph tensor payload in the candidate negative LRU and AlignGraphDataset "
            "positive-graph LRU; excludes Python/LRU object overhead and allocator fragmentation"
        ),
        "batches_seen": batches,
        "queries_seen": queries,
    }


class _CacheObservedDataset:
    """Tiny map-style wrapper; all graph work remains in CandidateAlignDataset."""

    def __init__(self, inner: Any):
        self.inner = inner

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int) -> Any:
        return self.inner[index]


def _cache_worker_init(worker_id: int) -> None:
    global _WORKER_DATASET, _WORKER_ID
    import torch
    from torch.utils.data import get_worker_info

    from train_align import seed_worker

    seed_worker(worker_id)
    info = get_worker_info()
    _require(info is not None and isinstance(info.dataset, _CacheObservedDataset),
             "Cache telemetry worker did not receive its wrapped CandidateAlignDataset")
    _WORKER_DATASET = info.dataset
    _WORKER_ID = worker_id
    expected_data = 8 * GIB
    observed = resource.getrlimit(resource.RLIMIT_DATA)
    _require(observed == (expected_data, expected_data),
             "Cache worker RLIMIT_DATA differs from the registered 8 GiB budget")
    expected_as = 64 * TIB
    _require(resource.getrlimit(resource.RLIMIT_AS) == (expected_as, expected_as),
             "Cache worker RLIMIT_AS differs from the registered finite 64 TiB compatibility setting")
    _require(torch.get_num_threads() == 1, "Cache worker torch thread count must be one")
    _require(torch.get_num_interop_threads() == 1,
             "Cache worker torch inter-op thread count must be one")


def _cache_collate(examples: list[Any]) -> Any:
    from torch.utils.data import get_worker_info

    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn

    batch = candidate_align_collate_fn(examples)
    info = get_worker_info()
    _require(info is not None and _WORKER_DATASET is not None and _SIDECAR_ROOT is not None,
             "Cache sidecar collator ran outside an initialized worker")
    dataset = _WORKER_DATASET
    counters = dataset.inner._pressure_cache_counters
    counters["batches_seen"] += 1
    counters["queries_seen"] += int(batch.anchor[0].shape[0])
    _require(len(dataset.inner._graphs) <= dataset.inner.graph_cache_size,
             "Candidate graph LRU exceeded its configured entry cap")
    positive_cap = int(dataset.inner.base.graph_cache_size)
    _require(positive_cap <= 0 or len(dataset.inner.base._mol_cache) <= positive_cap,
             "AlignGraphDataset positive graph LRU exceeded its configured entry cap")
    sidecar = _cache_snapshot(dataset, int(_WORKER_ID), counters["batches_seen"], counters["queries_seen"])
    _write_json_atomic(_SIDECAR_ROOT / f"worker-{os.getpid()}.json", sidecar)
    return batch


def instrument_candidate_graph_cache(dataset: Any) -> None:
    """Observe both existing graph LRUs without changing capacity or policy."""
    cache = dataset._graphs
    _require(len(cache) == 0, "Cache growth observation must start from an empty worker LRU")
    _require(len(dataset.base._mol_cache) == 0,
             "Positive graph cache growth observation must start from an empty worker LRU")
    dataset._pressure_cache_counters = {
        "hits": 0, "misses": 0, "evictions": 0, "tensor_bytes": 0, "observed_max_entries": 0,
        "batches_seen": 0, "queries_seen": 0,
    }
    dataset._pressure_positive_cache_counters = {
        "hits": 0, "misses": 0, "evictions": 0, "tensor_bytes": 0, "observed_max_entries": 0,
    }
    original = dataset._graph

    def observed_graph(molecule: int) -> Any:
        present = molecule in dataset._graphs
        counters = dataset._pressure_cache_counters
        counters["hits" if present else "misses"] += 1
        evicted_bytes = 0
        capacity = int(dataset.graph_cache_size)
        will_evict = not present and capacity > 0 and len(dataset._graphs) >= capacity
        if will_evict:
            first_key = next(iter(dataset._graphs))
            evicted_bytes = graph_tensor_bytes(dataset._graphs[first_key])
        result = original(molecule)
        if not present and molecule in dataset._graphs:
            if will_evict:
                counters["evictions"] += 1
                counters["tensor_bytes"] -= evicted_bytes
            counters["tensor_bytes"] += graph_tensor_bytes(result)
            counters["observed_max_entries"] = max(
                counters["observed_max_entries"], len(dataset._graphs)
            )
        _require(len(dataset._graphs) <= capacity,
                 "Production candidate graph LRU exceeded its configured entry cap")
        return result

    dataset._graph = observed_graph

    base = dataset.base
    original_positive_graph = base.get_mol_graph

    def observed_positive_graph(label: Any, smiles: str | None = None) -> Any:
        key = label if smiles is None else (label, smiles)
        positive_cache = base._mol_cache
        capacity = int(base.graph_cache_size)
        present = capacity != 0 and key in positive_cache
        counters = dataset._pressure_positive_cache_counters
        counters["hits" if present else "misses"] += 1
        will_evict = not present and capacity > 0 and len(positive_cache) >= capacity
        evicted_bytes = (
            graph_tensor_bytes(positive_cache[next(iter(positive_cache))]) if will_evict else 0
        )
        result = original_positive_graph(label, smiles)
        if not present and capacity != 0 and key in positive_cache:
            if will_evict:
                counters["evictions"] += 1
                counters["tensor_bytes"] -= evicted_bytes
            counters["tensor_bytes"] += graph_tensor_bytes(result)
            counters["observed_max_entries"] = max(
                counters["observed_max_entries"], len(positive_cache)
            )
        _require(capacity <= 0 or len(positive_cache) <= capacity,
                 "Production positive graph LRU exceeded its configured entry cap")
        return result

    base.get_mol_graph = observed_positive_graph


def _worker_sidecars(root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(root.glob("worker-*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        _require(isinstance(value, dict) and value.get("pid") > 0,
                 f"Malformed worker cache sidecar: {path}")
        records.append(value)
    _require(len(records) == EXPECTED_WORKERS,
             f"Expected one cache sidecar from each of {EXPECTED_WORKERS} workers; got {len(records)}")
    _require(len({record["pid"] for record in records}) == EXPECTED_WORKERS
             and {record["worker_id"] for record in records} == set(range(EXPECTED_WORKERS)),
             "Cache sidecars do not represent four distinct worker processes")
    for record in records:
        candidate = record.get("candidate_graph_cache")
        positive = record.get("positive_graph_cache")
        _require(isinstance(candidate, Mapping) and isinstance(positive, Mapping),
                 "Worker cache sidecar omits one production graph LRU")
        _require(candidate["entries"] <= candidate["entry_cap"] == EXPECTED_GRAPH_CACHE_SIZE,
                 "Worker cache entry report exceeded or changed the configured LRU cap")
        _require(candidate["tensor_bytes"] >= 0 and positive["tensor_bytes"] >= 0
                 and record["batches_seen"] > 0,
                 "Worker cache byte/batch report is invalid")
        _require(positive["entry_cap"] is None or positive["entries"] <= positive["entry_cap"],
                 "Worker positive-graph cache exceeded its configured entry cap")
    return records


def _read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def _read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Expected YAML mapping: {path}")
    return value


def _pre_data_budget_check(core: Any) -> dict[str, Any]:
    guard = core._require_protected_launch()
    limits = guard.get("rlimit_as_bytes", {})
    data_limits = guard.get("rlimit_data_bytes", {})
    _require(limits.get("soft") == 64 * TIB == limits.get("hard"),
             "Pressure probe requires the registered finite 64 TiB RLIMIT_AS")
    _require(data_limits.get("soft") == 32 * GIB == data_limits.get("hard"),
             "Pressure probe requires the registered finite 32 GiB main RLIMIT_DATA")
    available = _read_mem_available_bytes()
    _require(available >= 321 * GIB,
             "Pressure probe requires at least 321 GiB host MemAvailable before data loading")
    return {
        "memory_guard": guard,
        "main_rlimit_as_bytes": [64 * TIB, 64 * TIB],
        "main_rlimit_data_bytes": [32 * GIB, 32 * GIB],
        "worker_rlimit_data_bytes": 8 * GIB,
        "task_tree_rss_stop_bytes": 48 * GIB,
        "minimum_host_available_bytes": 321 * GIB,
        "host_available_before_bytes": available,
        "task_tree_rss_scope": "existing accepted run_with_memory_budget user-space watcher",
    }


def _configure_single_thread() -> dict[str, Any]:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        _require(torch.get_num_interop_threads() == 1,
                 "Cannot lower torch inter-op threads before the pressure imports")
    _require(torch.get_num_threads() == torch.get_num_interop_threads() == 1,
             "Pressure probe CPU thread limits are not one")
    return {
        "environment": {name: os.environ[name] for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"
        )},
        "torch_intraop": torch.get_num_threads(),
        "torch_interop": torch.get_num_interop_threads(),
    }


def _read_mem_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        name, sep, raw = line.partition(":")
        if sep and name == "MemAvailable":
            parts = raw.split()
            _require(len(parts) == 2 and parts[1] == "kB" and parts[0].isdigit(),
                     "Malformed MemAvailable in /proc/meminfo")
            return int(parts[0]) * 1024
    raise ValueError("MemAvailable is missing from /proc/meminfo")


def _source_and_config(manifest: Mapping[str, Any], source_root: Path,
                       shape_result: Mapping[str, Any]) -> dict[str, Any]:
    source_receipt = verify_prepare_source_bindings(manifest, source_root)
    shape_sources = validate_shape_source_compatibility(shape_result, source_root)
    core = _load_core_from_root(source_root, module_name="_a34_pressure_execution_core")
    parent_path = Path(manifest["parent"]["runtime"]["path"]).expanduser().resolve(strict=True)
    selection_path = Path(manifest["parent"]["selection"]["path"]).expanduser().resolve(strict=True)
    runtime_template_path = Path(manifest["successor"]["runtime_template"]["path"]).expanduser().resolve(strict=True)
    parent_runtime = _read_yaml(parent_path)
    selection = _read_json(selection_path)
    runtime_template = _read_yaml(runtime_template_path)
    generated = core._verify_successor_configuration(parent_runtime, selection, runtime_template)
    _require(core.canonical_sha256(generated) == manifest["successor"]["runtime_config_sha256"],
             "R6 A34 generated model/config fingerprint changed after preparation")
    counts, exclusions = core._validate_parent_recipe(parent_runtime)
    config_receipt = validate_shape_configuration(shape_result, manifest, parent_runtime)
    input_receipts = manifest.get("inputs", {})
    for key in ("candidate_input_receipt", "candidate_source", "dataset"):
        _require(key in input_receipts, f"R6 prepare manifest input receipt is missing: {key}")
    return {
        "source_compatibility": source_receipt,
        "shape_source_compatibility": shape_sources,
        "shape_configuration_compatibility": config_receipt,
        "recipe": {"expected_counts": counts, "validation_exclusions": exclusions,
                   "successor_model": generated["model"]},
    }


def _input_receipts(core: Any, manifest: Mapping[str, Any]) -> dict[str, Any]:
    parent = manifest["parent"]
    selection = _read_json(parent["selection"]["path"])
    candidate_input = Path(manifest["candidate_input"]).expanduser().resolve(strict=True)
    validation_index = Path(manifest["full_validation_inputs"]["index_receipt"]["path"])
    graph_cache = Path(manifest["full_validation_inputs"]["graph_cache_receipts"]["path"])
    data_path = Path(selection["data_path"]).expanduser().resolve(strict=True)
    _require(file_receipt(parent["runtime"]["path"])["sha256"] == parent["runtime"]["sha256"]
             and file_receipt(parent["selection"]["path"])["sha256"] == parent["selection"]["sha256"],
             "Frozen A12 parent runtime/selection receipt changed")
    candidate_receipt = _read_json(candidate_input)
    observed = core._input_receipts(
        data_path=data_path, candidate_input=candidate_input,
        candidate_receipt=candidate_receipt, validation_index=validation_index,
        validation_graph_cache=graph_cache,
    )
    _require(observed == manifest["inputs"], "R6 data/candidate/validation inputs changed after preparation")
    return observed


def _shape_stress_batch(context: dict[str, Any],
                        shape_result: Mapping[str, Any]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    import numpy as np
    import torch

    from SpecEmbedding.data.datasets_candidates import CandidateExample, candidate_align_collate_fn
    from SpecEmbedding.data.graph_utils import smiles_to_graph
    from SpecEmbedding.utils.candidate_shape_bounds import (
        actual_batch_graph_shape_summary,
        row_stress_graph_specs,
    )
    from SpecEmbedding.utils.training_candidates import NegativeCandidates

    dataset = context["candidate_dataset"]
    metadata = context["candidates"].metadata
    sampler_batch = shape_result["registered_epoch1_sampler"]["maximum_bound_batch"]
    raw_queries = sampler_batch["raw_query_indices"]
    graph_cache: dict[str, Any] = {}

    def production_graph_counter(smiles: str, cache: dict[str, Any] = graph_cache) -> tuple[int, int]:
        graph = cache.get(smiles)
        if graph is None:
            graph = smiles_to_graph(smiles, graph_policy="rdkit_sanitized")
            cache[smiles] = graph
        _require(graph.x.device.type == "cpu" and graph.edge_index.device.type == "cpu",
                 "Pressure shape rebuild unexpectedly produced a non-CPU graph")
        return int(graph.x.shape[0]), int(graph.edge_index.shape[1])

    summary = actual_batch_graph_shape_summary(metadata, raw_queries, production_graph_counter,
                                               negative_count=EXPECTED_NEGATIVES)
    old_summary = shape_result["resource_only_stress_batch"]
    compare_reconstructed_shape(summary, old_summary)
    mapping = {int(raw): index for index, raw in enumerate(dataset.raw_query_indices)}
    examples = []
    for raw_query in raw_queries:
        index = mapping.get(int(raw_query))
        _require(index is not None, f"R3 stress raw query is absent from R6 dataset: {raw_query}")
        row = int(metadata["query_target_rows"][int(raw_query)])
        specs = row_stress_graph_specs(metadata, row, int(raw_query), negative_count=EXPECTED_NEGATIVES)
        validate_stress_identity_specs(specs)
        sequence, label = dataset.base.full_spectrum_item(index)
        positive_graph = graph_cache.get(specs[0].smiles)
        if positive_graph is None:
            positive_graph = smiles_to_graph(specs[0].smiles, graph_policy="rdkit_sanitized")
            graph_cache[specs[0].smiles] = positive_graph
        positive_graph = dataset.base.prepare_mol_graph(positive_graph, augmented=False)
        anchor = (
            torch.tensor(sequence["mz"], dtype=torch.float32).unsqueeze(0),
            torch.tensor(sequence["intensity"], dtype=torch.float32).unsqueeze(0),
            torch.tensor(sequence["mask"], dtype=torch.bool).unsqueeze(0),
            [positive_graph],
            [label],
        )

        negative_specs = specs[1:]
        negative_graphs = []
        molecule_ids = []
        source_positions = []
        identities = []
        for spec in negative_specs:
            _require(spec.candidate_index is not None and spec.source_position is not None,
                     "Shape stress negative is missing real candidate source identity")
            graph = graph_cache.get(spec.smiles)
            if graph is None:
                graph = smiles_to_graph(spec.smiles, graph_policy="rdkit_sanitized")
                graph_cache[spec.smiles] = graph
            negative_graphs.append(dataset.base.prepare_mol_graph(graph, augmented=False))
            molecule_ids.append(int(spec.candidate_index))
            source_positions.append(int(spec.source_position))
            identities.append(str(spec.identity_2d))
        sampled = NegativeCandidates(
            molecule_indices=np.asarray(molecule_ids, dtype=np.int32),
            source_positions=np.asarray(source_positions, dtype=np.int16),
            identity_2d=tuple(identities),
        )
        if hasattr(dataset, "spectrum_condition_metadata"):
            adduct_id = int(dataset.adduct_ids_by_dataset[index])
            collision_energy = float(dataset.collision_energy_by_dataset[index])
            collision_energy_known = bool(dataset.collision_energy_known_by_dataset[index])
        elif hasattr(dataset, "spectrum_metadata"):
            adduct_id = int(dataset.adduct_ids_by_dataset[index])
            collision_energy = collision_energy_known = None
        else:
            adduct_id = collision_energy = collision_energy_known = None
        examples.append(CandidateExample(anchor, negative_graphs, sampled, int(raw_query),
                                         adduct_id, collision_energy, collision_energy_known))

    batch = candidate_align_collate_fn(examples)
    del examples
    mask = batch.anchor[2]
    negative_counts = (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()
    validate_stress_batch_contract(
        batch_size=int(batch.anchor[0].shape[0]),
        token_width=int(batch.anchor[0].shape[1]),
        mask_is_bool=mask.dtype is torch.bool,
        all_masked_rows=int(mask.all(dim=1).sum().item()),
        negative_counts=[int(value) for value in negative_counts],
    )
    _require(int(batch.negative_graphs.num_graphs) == EXPECTED_BATCH_SIZE * EXPECTED_NEGATIVES,
             "Rebuilt resource-only batch lost a selected negative graph")
    _require(len(batch.candidate_indices) == len(batch.source_positions) == EXPECTED_BATCH_SIZE * EXPECTED_NEGATIVES,
             "Rebuilt resource-only graph source metadata has a different count")

    longest_census = shape_result["candidate_smiles_length_census"]
    longest_index = int(longest_census["maximum_candidate_index"])
    longest_smiles = metadata["mol_smiles"][longest_index]
    _require(len(longest_smiles) == longest_census["maximum_string_length"],
             "R6 longest candidate SMILES differs from the R3 string-only census")
    longest_graph = graph_cache.get(longest_smiles)
    if longest_graph is None:
        longest_graph = smiles_to_graph(longest_smiles, graph_policy="rdkit_sanitized")
        graph_cache[longest_smiles] = longest_graph
    longest_report = {
        "candidate_index": longest_index,
        "smiles_length": len(longest_smiles),
        "nodes": int(longest_graph.x.shape[0]),
        "directed_edges": int(longest_graph.edge_index.shape[1]),
        "tensor_bytes": graph_tensor_bytes(longest_graph),
        "scope": "one actual longest-string molecule; string census over candidate metadata, no full-library RDKit parse",
    }
    _require(longest_report["nodes"] <= longest_report["smiles_length"],
             "Longest-string graph violates the strict no-hydrogen atom bound")
    del graph_cache
    return batch, summary, {"longest_single_graph": longest_report}


def _seeded_shape_stress_batch(core: Any, context: dict[str, Any],
                               shape_result: Mapping[str, Any]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    core._seed_cpu(core.SAMPLER_SEED)
    return _shape_stress_batch(context, shape_result)


def _make_sampler_batches(context: dict[str, Any], shape_result: Mapping[str, Any],
                          maximum_batches: int) -> tuple[list[list[int]], dict[str, Any]]:
    import itertools

    import numpy as np

    from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler, molecular_exact_masses

    candidates = context["candidates"]
    metadata = candidates.metadata
    raw_rows = np.asarray(metadata["query_target_rows"], dtype=np.int64)
    raw_smiles = [metadata["target_smiles"][int(row)] for row in raw_rows]
    raw_masses = molecular_exact_masses(raw_smiles)
    dataset = context["candidate_dataset"]
    dataset_masses = raw_masses[dataset.raw_query_indices]
    sampler = MassBlockBatchSampler(dataset_masses, batch_size=EXPECTED_BATCH_SIZE,
                                    block_size=32, seed=42)
    batches = list(itertools.islice(iter(sampler), maximum_batches))
    expected = shape_result["registered_epoch1_sampler"]["audit"]
    observed = sampler.last_audit
    _require(isinstance(observed, Mapping) and dict(observed) == dict(expected),
             "R6 epoch-1 mass sampler order differs from the R3 registered full-order audit")
    _require(len(batches) == maximum_batches
             and all(len(batch) == EXPECTED_BATCH_SIZE for batch in batches),
             "Cache window does not contain the requested consecutive full B128 batches")
    return batches, dict(observed)


def _measure_cache_window(context: dict[str, Any], batches: list[list[int]], output_dir: Path) -> dict[str, Any]:
    import gc
    import multiprocessing

    import torch
    from torch.utils.data import DataLoader

    from SpecEmbedding.utils.graphormer_probe import summarize_candidate_batch

    _require(multiprocessing.get_start_method(allow_none=True) in (None, "fork"),
             "Pressure cache window requires the registered fork worker topology")
    _require(torch.get_num_threads() == 1, "Pressure cache window requires one torch CPU thread")
    dataset = context["candidate_dataset"]
    _require(dataset.graph_cache_size == EXPECTED_GRAPH_CACHE_SIZE,
             "R6 candidate graph cache capacity differs from the registered 10,000-entry LRU")
    _require(len(dataset._graphs) == 0, "Parent candidate cache is not empty before worker measurement")
    _require(len(dataset.base._mol_cache) == 0,
             "Parent positive-graph cache is not empty before worker measurement")
    instrument_candidate_graph_cache(dataset)
    sidecar_root = output_dir / "cache_workers"
    sidecar_root.mkdir(exist_ok=False)
    global _SIDECAR_ROOT
    _SIDECAR_ROOT = sidecar_root.resolve()
    dataset.set_epoch(1)
    loader = DataLoader(
        _CacheObservedDataset(dataset),
        batch_sampler=batches,
        num_workers=EXPECTED_WORKERS,
        prefetch_factor=2,
        persistent_workers=False,
        pin_memory=False,
        collate_fn=_cache_collate,
        worker_init_fn=_cache_worker_init,
        generator=torch.Generator(device="cpu").manual_seed(42),
        multiprocessing_context="fork",
    )
    count = 0
    negative_count_distribution = {str(value): 0 for value in range(EXPECTED_NEGATIVES + 1)}
    per_batch_negative_counts = []
    total_negative_graphs = 0
    started = time.perf_counter()
    for batch in loader:
        report = summarize_candidate_batch(batch, expected_queries=EXPECTED_BATCH_SIZE,
                                           max_negatives=EXPECTED_NEGATIVES).as_dict()
        negative_counts = [int(value) for value in
                           (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()]
        _require(report["logical_queries"] == EXPECTED_BATCH_SIZE
                 and len(negative_counts) == EXPECTED_BATCH_SIZE
                 and all(0 <= value <= EXPECTED_NEGATIVES for value in negative_counts),
                 "Cache window deviated from the formal B128/at-most-N16 sampling contract")
        batch_distribution = {str(value): 0 for value in range(EXPECTED_NEGATIVES + 1)}
        for value in negative_counts:
            batch_distribution[str(value)] += 1
        for key, value in batch_distribution.items():
            negative_count_distribution[key] += value
        batch_total = sum(negative_counts)
        total_negative_graphs += batch_total
        per_batch_negative_counts.append({
            "batch_index": count,
            "queries": EXPECTED_BATCH_SIZE,
            "negative_graphs": batch_total,
            "negative_min": min(negative_counts),
            "negative_max": max(negative_counts),
            "negative_count_distribution": batch_distribution,
        })
        count += 1
        del batch
    seconds = time.perf_counter() - started
    del loader
    gc.collect()
    workers = _worker_sidecars(sidecar_root)
    _require(count == len(batches) <= MAX_CACHE_BATCHES,
             "Cache observation exceeded its hard 32-batch window")
    _require(len(dataset._graphs) == 0,
             "Parent candidate graph cache was mistaken for the forked worker caches")
    _require(len(dataset.base._mol_cache) == 0,
             "Parent positive-graph cache was mistaken for the forked worker caches")
    return {
        "scope": "CPU resource-only cache growth over consecutive epoch-1 formal sampler batches",
        "batches": count,
        "logical_queries": count * EXPECTED_BATCH_SIZE,
        "negative_graphs": total_negative_graphs,
        "negative_count_contract": "natural pool size; each query contributes 0..16 negatives without forcing",
        "negative_count_distribution": negative_count_distribution,
        "per_batch_negative_counts": per_batch_negative_counts,
        "seconds": seconds,
        "workers": workers,
        "parent_dataset_cache_entries": len(dataset._graphs),
        "parent_positive_graph_cache_entries": len(dataset.base._mol_cache),
        "per_worker_entry_cap": EXPECTED_GRAPH_CACHE_SIZE,
        "cache_limits": {
            "candidate_negative_graph_lru": {
                "per_worker_entry_cap": EXPECTED_GRAPH_CACHE_SIZE,
                "hard_tensor_byte_cap": None,
            },
            "positive_graph_lru_by_worker": {
                str(record["worker_id"]): {
                    "mode": record["positive_graph_cache"]["cache_mode"],
                    "entry_cap": record["positive_graph_cache"]["entry_cap"],
                    "hard_tensor_byte_cap": None,
                }
                for record in workers
            },
        },
        "cache_filled_entry_cap_per_worker": {
            str(record["worker_id"]): (
                record["candidate_graph_cache"]["entries"]
                == record["candidate_graph_cache"]["entry_cap"]
            )
            for record in workers
        },
        "positive_cache_entries_by_worker": {
            str(record["worker_id"]): record["positive_graph_cache"]["entries"] for record in workers
        },
        "positive_cache_capacity_by_worker": {
            str(record["worker_id"]): record["positive_graph_cache"]["entry_cap"] for record in workers
        },
        "unfilled_cap_note": (
            "A worker that did not fill the configured LRU is reported as observed; "
            "the 32-batch window is not extended."
        ),
    }


def _gpu_admission(core: Any, device_name: str, expected_uuid: str) -> dict[str, Any]:
    import torch

    parsed, index = core.parse_explicit_cuda(device_name)
    _require(torch.cuda.is_available(), f"CUDA unavailable for {parsed}; CPU fallback is forbidden")
    _require(index < torch.cuda.device_count(), f"CUDA device is not visible: {parsed}")
    device = torch.device(parsed)
    torch.cuda.set_device(device)
    identity = core._gpu_device_identity(device)
    mapping = core.validate_cuda_uuid_mapping(
        device_name=parsed, expected_gpu_uuid=expected_uuid,
        observed_gpu_uuid=identity["uuid"],
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        visible_device_count=torch.cuda.device_count(),
    )
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    rows = []
    for line in result.stdout.splitlines():
        columns = [part.strip() for part in line.split(",")]
        _require(len(columns) == 3 and columns[1].isdigit() and columns[2].isdigit(),
                 "Malformed nvidia-smi free-memory admission output")
        rows.append({"uuid": columns[0], "free_mib": int(columns[1]), "utilization_percent": int(columns[2])})
    matching = [
        row for row in rows
        if core.canonical_physical_gpu_uuid(row["uuid"]) == mapping["expected_gpu_uuid_canonical"]
    ]
    _require(len(matching) == 1 and matching[0]["free_mib"] >= 20_000,
             "Expected physical GPU must expose at least 20,000 MiB free before pressure steps")
    return {"device": parsed, "identity": identity, "uuid_mapping": mapping, "admission": matching[0]}


def _encode_longest_graph(model_config: dict[str, Any], graph: Any, device: Any) -> dict[str, Any]:
    import gc

    import torch
    from torch_geometric.data import Batch

    from SpecEmbedding.utils.formal_alignment import build_formal_alignment

    model = build_formal_alignment(model_config).to(device)
    model.eval()
    cpu_batch = Batch.from_data_list([graph])
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    moved = cpu_batch.to(device)
    torch.cuda.synchronize(device)
    with torch.no_grad():
        embeddings = model.encode_mol(moved)
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    _require(embeddings.ndim == 2 and embeddings.shape[0] == 1,
             "Longest-string single-graph encode returned a malformed embedding")
    report = {
        "seconds": seconds,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "output_shape": list(embeddings.shape),
        "scope": "resource-only single-graph A34 molecule-tower forward; no score/selection use",
    }
    del embeddings, moved, cpu_batch, model
    gc.collect()
    torch.cuda.empty_cache()
    return report


def _run_pressure_impl(
    *, prepare_manifest_path: str | Path, shape_result_path: str | Path,
    shape_status_path: str | Path, source_root: str | Path, output_root: str | Path,
    device_name: str | None, expected_gpu_uuid: str | None, max_seconds: int,
    cpu_only: bool = False, cpu_reference_path: str | Path | None = None,
    cpu_reference_sha256: str | None = None,
    memory_guard_output_dir: str | Path | None = None,
) -> dict[str, Any]:
    _require(type(max_seconds) is int and 0 < max_seconds <= MAX_WALL_SECONDS,
             f"Pressure probe wall bound must be 1..{MAX_WALL_SECONDS} seconds")
    _require(type(cpu_only) is bool, "cpu_only must be an explicit boolean")
    if cpu_only:
        _require(device_name is None and expected_gpu_uuid is None,
                 "CPU-only pressure cannot accept a CUDA device or GPU UUID")
        _require(cpu_reference_path is None and cpu_reference_sha256 is None,
                 "CPU-only pressure cannot reuse a previous CPU reference")
        _require(memory_guard_output_dir is not None,
                 "CPU-only pressure requires the registered memory-guard output directory")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        _require(isinstance(device_name, str) and device_name.startswith("cuda:")
                 and isinstance(expected_gpu_uuid, str) and bool(expected_gpu_uuid.strip()),
                 "GPU pressure requires an explicit cuda:N device and physical GPU UUID")
        _require((cpu_reference_path is None) == (cpu_reference_sha256 is None),
                 "CPU reference path and explicit SHA-256 must be supplied together")
    prepare_path = Path(prepare_manifest_path).expanduser().resolve(strict=True)
    shape_path = Path(shape_result_path).expanduser().resolve(strict=True)
    shape_status_file = Path(shape_status_path).expanduser().resolve(strict=True)
    current_root = Path(source_root).expanduser().resolve(strict=True)
    prepare_receipt = file_receipt(prepare_path)
    output = _validate_pressure_output(output_root)
    guard_receipt_path = None
    if cpu_only:
        guard_root = _validate_memory_guard_output(memory_guard_output_dir)
        _require(guard_root != output and not guard_root.is_relative_to(output)
                 and not output.is_relative_to(guard_root),
                 "Pressure output and outer memory-guard output must be separate directories")
        guard_receipt_path = guard_root / "receipt.json"

    cpu_reference = None
    cpu_reference_verification = None
    if cpu_reference_path is not None:
        cpu_reference, cpu_reference_verification = validate_cpu_reference_report(
            cpu_reference_path, cpu_reference_sha256,
        )

    shape_result = _read_json(shape_path)
    shape_status = _read_json(shape_status_file)
    shape_status_receipt = validate_shape_status(shape_path, shape_status_file, shape_result, shape_status)
    prepare_manifest = _read_json(prepare_path)
    _require(prepare_manifest.get("schema_version") == 1
             and prepare_manifest.get("state") == "prepared_pending_measurement",
             "R6 input must be a completed CPU prepare manifest awaiting measurement")
    _require(prepare_manifest.get("scope") == (
        "resource_smoke_only; no formal training, model result, promotion, or validation acceptance"
    ), "R6 prepare manifest has an unexpected scope")
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "status.json"
    status = {
        "schema_version": SCHEMA_VERSION,
        "state": "running_cpu_resource_only_pressure" if cpu_only else "running",
        "prepare_manifest": file_receipt(prepare_path),
        "shape_result": shape_status_receipt["result"],
        "started_unix": time.time(),
        "max_seconds": max_seconds,
        "output_root": str(output),
        "cpu_reference": (cpu_reference_verification["report"]
                          if cpu_reference_verification is not None else None),
    }
    _write_json_atomic(status_path, status)
    started = time.perf_counter()
    try:
        # The helper may live in a newer checkout than the R6 execution core.
        # Select R6 before its memory guard imports any SpecEmbedding module.
        _activate_source_root(current_root)
        helper_path = Path(__file__).resolve()
        cli_path = helper_path.parents[2] / "probe_pairwise_pressure.py"
        own_sources_before = {"helper": file_receipt(helper_path), "cli": file_receipt(cli_path)}
        core = _load_core_from_root(current_root, module_name="_a34_pressure_budget_core")
        resource_budget = _pre_data_budget_check(core)
        thread_budget = _configure_single_thread()
        source_and_config = _source_and_config(prepare_manifest, current_root, shape_result)
        _require(file_receipt(prepare_path) == prepare_receipt,
                 "R6 prepare manifest changed while compatibility checks were running")
        core = _load_core_from_root(current_root, module_name="_a34_pressure_execution_core")
        input_receipts = _input_receipts(core, prepare_manifest)
        helper_cli_fingerprints = {
            name: {"bytes": receipt["bytes"], "sha256": receipt["sha256"]}
            for name, receipt in own_sources_before.items()
        }
        binding_fingerprints = {
            "prepare_manifest": prepare_receipt,
            "shape_result": shape_status_receipt["result"],
            "shape_status": shape_status_receipt["status"],
            "source_and_shape_compatibility": source_and_config["source_compatibility"],
            "shape_source_compatibility": source_and_config["shape_source_compatibility"],
            "shape_configuration_compatibility": source_and_config["shape_configuration_compatibility"],
            "input_receipts": input_receipts,
            "helper_cli": helper_cli_fingerprints,
        }
        if cpu_reference is not None:
            validate_cpu_reference_fingerprints(cpu_reference, binding_fingerprints)
        parent_runtime = _read_yaml(prepare_manifest["parent"]["runtime"]["path"])
        selection = _read_json(prepare_manifest["parent"]["selection"]["path"])
        counts, exclusions = core._validate_parent_recipe(parent_runtime)
        candidate_input = Path(prepare_manifest["candidate_input"]).expanduser().resolve(strict=True)
        validation_index = Path(prepare_manifest["full_validation_inputs"]["index_receipt"]["path"])
        context_started = time.perf_counter()
        context = core._load_production_context(
            parent_runtime=parent_runtime, selection=selection, candidate_input=candidate_input,
            validation_index=validation_index, expected_counts=counts, exclusions=exclusions,
        )
        context_seconds = time.perf_counter() - context_started
        _require(context["candidate_input_fingerprint"] == prepare_manifest["candidate_input_fingerprint"],
                 "R6 production context loaded a different candidate input")
        _require(context["data_audit"]["dataset_manifest_sha256"]
                 == prepare_manifest["fresh_data_audit"]["dataset_manifest_sha256"],
                 "R6 production context loaded a different dataset manifest")
        observed_inputs = _input_receipts(core, prepare_manifest)
        _require(observed_inputs == input_receipts, "R6 input receipts changed during context construction")
        candidates = context["candidates"]
        from SpecEmbedding.utils.candidate_training import grouped_query_order

        expected_mapping = grouped_query_order(candidates)
        _require(list(map(int, expected_mapping)) == list(map(int, context["candidate_dataset"].raw_query_indices)),
                 "R6 CandidateAlignDataset no longer preserves the validated grouped raw-query order")
        pairing = validate_shape_dataset_pairing(context["candidate_dataset"].raw_query_indices, shape_result)
        shape_batch, rebuilt_shape, longest = _seeded_shape_stress_batch(core, context, shape_result)
        if cpu_reference is not None:
            _require(cpu_reference.get("dataset_raw_pairing") == pairing,
                     "CPU reference dataset-to-raw query pairing differs from this fresh R6 context")
            _require(cpu_reference.get("reconstructed_r3_shape") == rebuilt_shape,
                     "CPU reference rebuilt graph layout differs from this fresh R3 shape reconstruction")
            _require(cpu_reference.get("longest_single_graph") == longest["longest_single_graph"],
                     "CPU reference longest-SMILES graph stats differ from this fresh R6 reconstruction")
        candidate_smiles_census = core.candidate_smiles_length_census(candidates.metadata["mol_smiles"])
        expected_census = shape_result["candidate_smiles_length_census"]
        census_keys = ("scope", "candidate_count", "maximum_string_length", "maximum_candidate_index",
                       "length_histogram", "longest_tail")
        _require(all(candidate_smiles_census.get(key) == expected_census.get(key) for key in census_keys),
                 "R6 candidate SMILES length-only census differs from the R3 artifact")
        if cpu_reference is not None:
            _require(cpu_reference.get("candidate_smiles_length_census")
                     == {key: candidate_smiles_census[key] for key in census_keys},
                     "CPU reference candidate SMILES length census differs from this fresh R6 context")
        arbitrary_bound = _rebuild_arbitrary_bound(candidates.metadata, context["candidate_dataset"],
                                                   shape_result)
        if cpu_reference is not None:
            _require(cpu_reference.get("arbitrary_b128_bound") == arbitrary_bound,
                     "CPU reference arbitrary B128 bound differs from this fresh R6 metadata rebuild")
            cache_report = copy.deepcopy(cpu_reference["cache_growth"])
            cache_report.update({
                "cpu_observation_phase": "cpu_only",
                "observation_phase": "reused_cpu_reference",
                "cache_window_rerun_in_gpu_phase": False,
                "cpu_reference_report": cpu_reference_verification["report"],
                "cpu_reference_memory_guard": cpu_reference_verification["memory_guard"],
            })
            sampler_audit = cache_report["sampler_audit"]
        else:
            cache_batches, sampler_audit = _make_sampler_batches(context, shape_result, MAX_CACHE_BATCHES)
            cache = _measure_cache_window(context, cache_batches, output)
            cache_report = {**cache, "sampler_audit": sampler_audit, "observation_phase": (
                "cpu_only" if cpu_only else "same_pressure_process_before_gpu"
            ), "cache_window_rerun_in_gpu_phase": False}
        memory_after_cache = _read_mem_available_bytes()
        _require(memory_after_cache >= 321 * GIB,
                 "Host MemAvailable dropped below the registered headroom before CUDA measurement")

        if cpu_only:
            del shape_batch, context
            final_inputs = _input_receipts(core, prepare_manifest)
            _require(final_inputs == input_receipts,
                     "Bound R6 data/candidate inputs changed during CPU pressure diagnostics")
            final_source_compatibility = verify_prepare_source_bindings(prepare_manifest, current_root)
            _require(final_source_compatibility == source_and_config["source_compatibility"],
                     "R6 source bindings changed during CPU pressure diagnostics")
            final_shape_status = validate_shape_status(
                shape_path, shape_status_file, shape_result, shape_status
            )
            _require(final_shape_status == shape_status_receipt,
                     "R3 shape artifact or status changed during CPU pressure diagnostics")
            _require(file_receipt(prepare_path) == prepare_receipt,
                     "R6 prepare manifest changed during CPU pressure diagnostics")
            final_resources = _pre_data_budget_check(core)
            own_sources_after = {"helper": file_receipt(helper_path), "cli": file_receipt(cli_path)}
            _require(own_sources_after == own_sources_before,
                     "Pressure helper/CLI changed during CPU diagnostics")
            task_identity = _current_process_identity()
            guard_identity = resource_budget["memory_guard"]
            _require(task_identity["pid"] == guard_identity.get("pid")
                     and task_identity["sid"] == guard_identity.get("session_id"),
                     "CPU pressure PID/session differs from the active protected-launch identity")
            report = {
                "schema_version": SCHEMA_VERSION,
                "state": CPU_ONLY_STATE,
                "formal_training": False,
                "promotion_eligible": False,
                "full_validation_completed": False,
                "cuda_runtime_queried": False,
                "cuda_allocations": False,
                "cuda_visible_devices": "",
                "scope": (
                    "CPU resource-only diagnostics: fresh R3 adversarial B128/N16 shape reconstruction, "
                    "longest-SMILES graph stats, and at most 32 natural-sampler cache batches; "
                    "no model, weights, score, or training result"
                ),
                "output_root": str(output),
                "prepare_manifest": prepare_receipt,
                "shape_result": shape_status_receipt["result"],
                "shape_status": shape_status_receipt["status"],
                "helper_and_cli_bindings": own_sources_before,
                "binding_fingerprints": binding_fingerprints,
                "resource_budget_before": resource_budget,
                "resource_budget_after": final_resources,
                "thread_budget": thread_budget,
                "pre_registered_cpu_resource_estimate": CPU_ONLY_ESTIMATE,
                "task_process_identity": task_identity,
                "memory_guard": {
                    "receipt_path": str(guard_receipt_path),
                    "receipt_expected_after_payload_exit": True,
                    "validation_contract": (
                        "The subsequent GPU phase requires the completed outer wrapper receipt and events; "
                        "the CPU payload cannot observe its supervisor's post-exit terminal receipt."
                    ),
                },
                "source_and_shape_compatibility": source_and_config["source_compatibility"],
                "shape_source_compatibility": source_and_config["shape_source_compatibility"],
                "shape_dataset_config_compatibility": source_and_config["shape_configuration_compatibility"],
                "input_receipts": input_receipts,
                "dataset_raw_pairing": pairing,
                "production_context_seconds": context_seconds,
                "reconstructed_r3_shape": rebuilt_shape,
                "candidate_smiles_length_census": {
                    key: candidate_smiles_census[key] for key in census_keys
                },
                "arbitrary_b128_bound": arbitrary_bound,
                "longest_single_graph": longest["longest_single_graph"],
                "cache_growth": {
                    **cache_report,
                    "sampler_audit": sampler_audit,
                    "host_available_after_bytes": memory_after_cache,
                    "observation_phase": "cpu_only",
                },
                "resource_only_notes": [
                    "The stress shape and longest molecule are rebuilt from the freshly loaded R6 data.",
                    "The shape batch is discarded before writing the CPU-only report; no model or checkpoint is built.",
                    "The cache window uses at most 32 consecutive formal sampler batches with natural 0..16 negatives.",
                    "This report contains no CUDA measurement and is not a model result or promotion signal.",
                ],
                "elapsed_seconds": time.perf_counter() - started,
                "completed_unix": time.time(),
            }
            _write_json_atomic(output / "pressure_report.json", report)
            status.update(state=CPU_ONLY_STATE, report=file_receipt(output / "pressure_report.json"),
                          completed_unix=time.time())
            _write_json_atomic(status_path, status)
            return report

        cuda = _gpu_admission(core, device_name, expected_gpu_uuid)
        import torch

        device = torch.device(device_name)
        longest_graph = None
        from SpecEmbedding.data.graph_utils import smiles_to_graph

        metadata = context["candidates"].metadata
        longest_graph = smiles_to_graph(
            metadata["mol_smiles"][longest["longest_single_graph"]["candidate_index"]],
            graph_policy="rdkit_sanitized",
        )
        longest_encode = _encode_longest_graph(
            source_and_config["recipe"]["successor_model"], longest_graph, device
        )
        del longest_graph
        model_config_a12 = parent_runtime["model"]
        model_config_a34 = source_and_config["recipe"]["successor_model"]
        from SpecEmbedding.utils.formal_alignment import build_formal_alignment

        core._seed_cpu(core.SAMPLER_SEED)
        a12_init = build_formal_alignment(model_config_a12)
        a12_state = {name: value.detach().cpu().clone() for name, value in a12_init.state_dict().items()}
        core._seed_cpu(core.SAMPLER_SEED)
        a34_init = build_formal_alignment(model_config_a34)
        a34_state = {name: value.detach().cpu().clone() for name, value in a34_init.state_dict().items()}
        shared_initialization = core.validate_shared_initialization(a12_state, a34_state)
        del a12_init, a34_init
        measured = {}
        for name, model_config, state in (
            ("a12_gine_shape_pressure", model_config_a12, a12_state),
            ("a34_pairwise_shape_pressure", model_config_a34, a34_state),
        ):
            measured[name] = core._measure_variant(
                name=name, model_config=model_config, batch=shape_batch,
                dataset=context["candidate_dataset"], device=device,
                output_dir=output, source_state=state,
            )
        del shape_batch, context
        torch.cuda.synchronize(device)
        final_inputs = _input_receipts(core, prepare_manifest)
        _require(final_inputs == input_receipts, "Bound R6 data/candidate inputs changed during pressure measurement")
        final_source_compatibility = verify_prepare_source_bindings(prepare_manifest, current_root)
        _require(final_source_compatibility == source_and_config["source_compatibility"],
                 "R6 source bindings changed during pressure measurement")
        final_shape_status = validate_shape_status(
            shape_path, shape_status_file, shape_result, shape_status
        )
        _require(final_shape_status == shape_status_receipt,
                 "R3 shape artifact or status changed during pressure measurement")
        _require(file_receipt(prepare_path) == prepare_receipt,
                 "R6 prepare manifest changed during pressure measurement")
        final_resources = _pre_data_budget_check(core)
        own_sources_after = {"helper": file_receipt(helper_path), "cli": file_receipt(cli_path)}
        _require(own_sources_after == own_sources_before,
                 "Pressure helper/CLI changed during execution")
        if cpu_reference_path is not None:
            final_cpu_reference, final_cpu_verification = validate_cpu_reference_report(
                cpu_reference_path, cpu_reference_sha256,
            )
            _require(final_cpu_reference == cpu_reference
                     and final_cpu_verification == cpu_reference_verification,
                     "CPU reference report/status/guard receipts changed during GPU measurement")
        report = {
            "schema_version": SCHEMA_VERSION,
            "state": "complete_resource_only_pressure_probe",
            "formal_training": False,
            "promotion_eligible": False,
            "full_validation_completed": False,
            "scope": (
                "R3-reconstructed resource-only adversarial B128/N16 selected shape batch; "
                "not formal negative sampling and never used by training"
            ),
            "output_root": str(output),
            "prepare_manifest": prepare_receipt,
            "shape_result": shape_status_receipt["result"],
            "shape_status": shape_status_receipt["status"],
            "helper_and_cli_bindings": own_sources_before,
            "binding_fingerprints": binding_fingerprints,
            "resource_budget_before": resource_budget,
            "resource_budget_after": final_resources,
            "thread_budget": thread_budget,
            "pre_registered_resource_estimate": PRE_REGISTERED_ESTIMATE,
            "source_and_shape_compatibility": source_and_config["source_compatibility"],
            "shape_source_compatibility": source_and_config["shape_source_compatibility"],
            "shape_dataset_config_compatibility": source_and_config["shape_configuration_compatibility"],
            "dataset_raw_pairing": pairing,
            "production_context_seconds": context_seconds,
            "reconstructed_r3_shape": rebuilt_shape,
            "candidate_smiles_length_census": {
                key: candidate_smiles_census[key] for key in census_keys
            },
            "arbitrary_b128_bound": arbitrary_bound,
            "longest_single_graph": {**longest["longest_single_graph"], "cuda_encode": longest_encode},
            "cache_growth": {
                **cache_report,
                "sampler_audit": sampler_audit,
                "host_available_before_cuda_bytes": memory_after_cache,
            },
            "cpu_reference": cpu_reference_verification,
            "cuda_admission": cuda,
            "shared_parent_initialization": shared_initialization,
            "models": measured,
            "resource_only_notes": [
                "The 2176 graph batch uses longest-string representatives per selected 2D negative identity.",
                "It is an adversarial resource-only graph layout, not the formal sampler's random negatives.",
                "The longest-string molecule is measured separately as one graph.",
                "The 32-batch cache observation reports worker LRUs and does not infer cache state from the parent dataset.",
            ],
            "elapsed_seconds": time.perf_counter() - started,
            "completed_unix": time.time(),
        }
        _write_json_atomic(output / "pressure_report.json", report)
        status.update(state="complete", report=file_receipt(output / "pressure_report.json"),
                      completed_unix=time.time())
        _write_json_atomic(status_path, status)
        return report
    except BaseException as error:
        status.update(
            state="failed",
            error={"type": type(error).__name__, "message": str(error)},
            elapsed_seconds=time.perf_counter() - started,
            failed_unix=time.time(),
        )
        _write_json_atomic(status_path, status)
        raise


def run_pressure_probe(**kwargs: Any) -> dict[str, Any]:
    """Run the CPU-only or complete GPU pressure scope under the fixed deadline."""
    from functools import partial

    max_seconds = kwargs.pop("max_seconds", MAX_WALL_SECONDS)
    _require(type(max_seconds) is int and 0 < max_seconds <= MAX_WALL_SECONDS,
             f"Pressure probe wall bound must be 1..{MAX_WALL_SECONDS} seconds")
    cpu_only = kwargs.get("cpu_only", False)
    _require(type(cpu_only) is bool, "cpu_only must be an explicit boolean")
    if cpu_only:
        _require(kwargs.get("device_name") is None and kwargs.get("expected_gpu_uuid") is None,
                 "CPU-only pressure cannot accept a CUDA device or GPU UUID")
        _require(kwargs.get("cpu_reference_path") is None
                 and kwargs.get("cpu_reference_sha256") is None,
                 "CPU-only pressure cannot reuse a previous CPU reference")
        _require(kwargs.get("memory_guard_output_dir") is not None,
                 "CPU-only pressure requires the registered memory-guard output directory")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        _require(isinstance(kwargs.get("device_name"), str)
                 and kwargs["device_name"].startswith("cuda:")
                 and isinstance(kwargs.get("expected_gpu_uuid"), str)
                 and bool(kwargs["expected_gpu_uuid"].strip()),
                 "GPU pressure requires an explicit cuda:N device and physical GPU UUID")
        _require((kwargs.get("cpu_reference_path") is None)
                 == (kwargs.get("cpu_reference_sha256") is None),
                 "CPU reference path and explicit SHA-256 must be supplied together")
    _verify_r6_commit(kwargs["source_root"])
    _activate_source_root(kwargs["source_root"])
    core = _load_core_from_root(kwargs["source_root"], module_name="_a34_pressure_deadline_core")
    return core._run_bounded_phase(
        "A34 pressure probe", max_seconds,
        partial(_run_pressure_impl, max_seconds=max_seconds), **kwargs,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-manifest", required=True)
    parser.add_argument("--shape-result", required=True)
    parser.add_argument("--shape-status", required=True)
    parser.add_argument("--source-root", required=True,
                        help="R6 execution worktree; its core hashes are checked against the prepare manifest")
    parser.add_argument("--output-root", required=True, help="new dedicated output directory below /data1")
    parser.add_argument("--cpu-only", action="store_true",
                        help="run CPU shape/cache diagnostics only; no CUDA runtime query or model construction")
    parser.add_argument("--device", help="explicit cuda:N; required for GPU pressure")
    parser.add_argument("--expected-gpu-uuid", help="full physical GPU UUID; required for GPU pressure")
    parser.add_argument("--memory-guard-output-dir",
                        help="outer run_with_memory_budget output directory; required by --cpu-only")
    parser.add_argument("--cpu-reference", help="completed CPU-only pressure_report.json to validate and reuse")
    parser.add_argument("--cpu-reference-sha256",
                        help="explicit SHA-256 pin for --cpu-reference; required when using a CPU reference")
    parser.add_argument("--max-seconds", type=int, default=MAX_WALL_SECONDS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cpu_only:
        if args.device is not None or args.expected_gpu_uuid is not None:
            parser.error("--cpu-only does not accept --device or --expected-gpu-uuid")
        if args.cpu_reference is not None or args.cpu_reference_sha256 is not None:
            parser.error("--cpu-only cannot consume --cpu-reference")
        if args.memory_guard_output_dir is None:
            parser.error("--cpu-only requires --memory-guard-output-dir")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        if args.device is None or not args.device.startswith("cuda:"):
            parser.error("GPU pressure requires an explicit --device cuda:N")
        if args.expected_gpu_uuid is None:
            parser.error("GPU pressure requires --expected-gpu-uuid")
        if (args.cpu_reference is None) != (args.cpu_reference_sha256 is None):
            parser.error("--cpu-reference and --cpu-reference-sha256 must be supplied together")
    report = run_pressure_probe(
        prepare_manifest_path=args.prepare_manifest,
        shape_result_path=args.shape_result,
        shape_status_path=args.shape_status,
        source_root=args.source_root,
        output_root=args.output_root,
        device_name=args.device,
        expected_gpu_uuid=args.expected_gpu_uuid,
        max_seconds=args.max_seconds,
        cpu_only=args.cpu_only,
        cpu_reference_path=args.cpu_reference,
        cpu_reference_sha256=args.cpu_reference_sha256,
        memory_guard_output_dir=args.memory_guard_output_dir,
    )
    print(json.dumps({"state": report["state"], "output_root": report["output_root"],
                      "elapsed_seconds": report["elapsed_seconds"]}, sort_keys=True))
    return 0


__all__ = [
    "compare_bound_source_tree",
    "compare_reconstructed_shape",
    "file_receipt",
    "graph_tensor_bytes",
    "instrument_candidate_graph_cache",
    "normalized_source_bindings",
    "run_pressure_probe",
    "sha256_file",
    "validate_shape_configuration",
    "validate_shape_dataset_pairing",
    "validate_shape_source_compatibility",
    "validate_stress_batch_contract",
    "verify_prepare_source_bindings",
]
