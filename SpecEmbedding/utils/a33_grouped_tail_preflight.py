"""Read-only Graphormer tail preflight for the grouped MassSpecGym v1.5 test set.

The scan stage reads small JSON metadata and streams the test graph-cache offset
arrays.  The CUDA stage reloads only the checkpoint named by the selection
freeze, verifies the complete formal input/cache/source binding, prepares the
chosen real molecule batches through the same dataset/collate/model encode path
as grouped retrieval, and discards embeddings without scoring candidates.

Both CLI stages require the existing run_with_storage.py environment and the
run_with_memory_budget.py supervisor protocol.  They do not implement a memory
guard themselves; the supervisor receipt is written after this process exits.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import stat
import time
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "a33-grouped-test-graphormer-tail-preflight-v1"
FORMAL_TEST_QUERIES = 17_556
FORMAL_MOLECULE_BATCH_SIZE = 512
_RESOURCE_TIE_BREAK_FIELDS = (
    "max_chunk_padded_pairs",
    "max_chunk_nodes",
    "max_chunk_edges",
    "nodes",
    "edges",
    "max_graph_nodes",
    "max_chunk_graphs",
)
_SHA256_CHARS = frozenset("0123456789abcdef")
_HASH_BLOCK_BYTES = 4 * 1024 * 1024


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and not (set(value) - _SHA256_CHARS)


def _sha256_value(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def sha256_file(path: str | Path, *, block_size: int = _HASH_BLOCK_BYTES) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON metadata: {path}") from error
    _require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _file_record(path: Path, digest: str | None = None) -> dict[str, Any]:
    info = path.stat()
    return {
        "path": str(path.resolve()),
        "sha256": digest,
        "size_bytes": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "inode": info.st_ino,
    }


def _git_directory(source_root: Path) -> Path:
    marker = source_root / ".git"
    _require(marker.exists(), f"Formal source is not a Git worktree: {source_root}")
    if marker.is_dir():
        return marker.resolve()
    raw = marker.read_text(encoding="utf-8").strip()
    prefix, separator, value = raw.partition(":")
    _require(separator and prefix == "gitdir" and value.strip(),
             f"Malformed linked-worktree .git file: {marker}")
    directory = Path(value.strip())
    if not directory.is_absolute():
        directory = marker.parent / directory
    return directory.resolve()


def _git_commit_without_subprocess(source_root: Path) -> str:
    """Read the checked-out commit directly so a zero-child guard stays intact."""

    git_dir = _git_directory(source_root)
    common_dir = git_dir
    common_dir_path = git_dir / "commondir"
    if common_dir_path.is_file():
        common_value = common_dir_path.read_text(encoding="utf-8").strip()
        common_dir = Path(common_value)
        if not common_dir.is_absolute():
            common_dir = git_dir / common_dir
        common_dir = common_dir.resolve()
    head_path = git_dir / "HEAD"
    head = head_path.read_text(encoding="ascii").strip()
    if isinstance(head, str) and len(head) in {40, 64} and not (set(head) - _SHA256_CHARS):
        return head
    prefix, separator, reference = head.partition(" ")
    _require(separator and prefix == "ref:" and reference.startswith("refs/"),
             f"Malformed Git HEAD in {git_dir}")
    candidates = [git_dir / reference]
    if common_dir != git_dir:
        candidates.append(common_dir / reference)
    for candidate in candidates:
        if candidate.is_file():
            value = candidate.read_text(encoding="ascii").strip()
            _require(isinstance(value, str) and len(value) in {40, 64}
                     and not (set(value) - _SHA256_CHARS), f"Malformed Git ref: {candidate}")
            return value
    packed_candidates = [git_dir / "packed-refs"]
    if common_dir != git_dir:
        packed_candidates.append(common_dir / "packed-refs")
    for packed in packed_candidates:
        if not packed.is_file():
            continue
        for line in packed.read_text(encoding="ascii").splitlines():
            if not line or line.startswith(("#", "^")):
                continue
            value, separator, name = line.partition(" ")
            if separator and name == reference:
                _require(isinstance(value, str) and len(value) in {40, 64}
                         and not (set(value) - _SHA256_CHARS), f"Malformed packed Git ref: {packed}")
                return value
    raise ValueError(f"Cannot resolve checked-out Git ref {reference!r} in {git_dir}")


def _is_below(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def validate_output_storage_context(
    *,
    output_dir: str | Path,
    runtime_root: str | Path,
    memory_supervisor_output_dir: str | Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Require external, distinct storage paths installed by run_with_storage.py."""

    env = os.environ if environ is None else environ
    storage_value = env.get("SPECEMBEDDING_STORAGE_ROOT")
    runtime_value = env.get("SPECEMBEDDING_RUNTIME_ROOT")
    _require(bool(storage_value and runtime_value),
             "run_with_storage.py must set SPECEMBEDDING_STORAGE_ROOT and SPECEMBEDDING_RUNTIME_ROOT")
    storage = Path(storage_value).expanduser().resolve()
    runtime = Path(runtime_value).expanduser().resolve()
    requested_runtime = Path(runtime_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    supervisor = Path(memory_supervisor_output_dir).expanduser().resolve()
    _require(runtime == requested_runtime, "--runtime-root differs from run_with_storage.py environment")
    _require(storage.is_absolute() and str(storage).startswith("/data1/"),
             "A33 tail preflight storage must be below the external /data1 root")
    _require(runtime != storage and _is_below(runtime, storage),
             "Runtime root must be a dedicated child of the external storage root")
    _require(output != storage and _is_below(output, storage),
             "Audit output must be a new directory below external storage")
    _require(not _is_below(output, runtime) and not _is_below(runtime, output),
             "Audit output must remain separate from the runtime cache root")
    _require(supervisor != storage and _is_below(supervisor, storage),
             "Memory supervisor output must be below external storage")
    _require(not _is_below(supervisor, runtime) and not _is_below(runtime, supervisor)
             and not _is_below(supervisor, output) and not _is_below(output, supervisor),
             "Memory supervisor output, runtime cache and audit output must be separate")
    _require(runtime.is_dir(), f"Runtime root is not available: {runtime}")
    _require(supervisor.is_dir(), f"Memory supervisor output directory is not available: {supervisor}")
    _require(not output.exists(), f"Refusing an existing A33 tail audit output: {output}")
    return {
        "storage_root": str(storage),
        "runtime_root": str(runtime),
        "memory_supervisor_output_dir": str(supervisor),
        "memory_supervisor_receipt": str(supervisor / "receipt.json"),
        "audit_output_dir": str(output),
    }


def _supervised_helper_data_limit(env: Mapping[str, Any], main_data_bytes: int) -> int | None:
    """Parse the optional per-helper RLIMIT_DATA budget, independent of DataLoader workers."""

    from SpecEmbedding.utils.task_memory_budget import WORKER_DATA_ENV

    if WORKER_DATA_ENV not in env:
        return None
    raw_limit = env[WORKER_DATA_ENV]
    _require(isinstance(raw_limit, str) and raw_limit.isascii() and raw_limit.isdecimal(),
             "Supervisor helper DATA limit must be a positive decimal integer")
    try:
        limit = int(raw_limit, 10)
    except ValueError as error:
        raise ValueError("Supervisor helper DATA limit must be a positive decimal integer") from error
    _require(limit > 0, "Supervisor helper DATA limit must be positive")
    _require(limit <= main_data_bytes,
             "Supervisor helper DATA limit cannot exceed the main process DATA limit")
    return limit


def _require_zero_dataloader_workers(settings: Any, *, source: str) -> None:
    _require(isinstance(settings, Mapping) and type(settings.get("num_workers")) is int
             and settings["num_workers"] == 0,
             f"{source} must bind DataLoader num_workers=0; supervisor helper budgets are separate")


def verify_outer_memory_guard(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Verify process limits and optional helper budgets from the active supervisor."""

    from SpecEmbedding.utils.task_memory_budget import (
        MAIN_AS_ENV,
        MAIN_DATA_ENV,
        MAIN_PID_ENV,
        MAIN_SID_ENV,
        MAIN_STARTTIME_ENV,
        PROTOCOL_ENV,
        REGISTER_FD_ENV,
        WORKER_DATA_ENV,
    )
    from SpecEmbedding.utils.task_memory_guard import read_process_identity

    env = os.environ if environ is None else environ
    _require(env.get(PROTOCOL_ENV) == "1", "run_with_memory_budget.py protocol marker is absent")
    pid = os.getpid()
    identity = read_process_identity()
    _require(identity.pid == pid, "Current PID identity differs from /proc")
    _require(env.get(MAIN_PID_ENV) == str(pid), "Memory supervisor PID marker does not match this process")
    _require(env.get(MAIN_STARTTIME_ENV) == str(identity.starttime),
             "Memory supervisor starttime marker does not match this process")
    sid = os.getsid(0)
    _require(env.get(MAIN_SID_ENV) == str(sid),
             "Memory supervisor session marker does not match this process")

    try:
        expected_as = int(env[MAIN_AS_ENV], 10)
        expected_data = int(env[MAIN_DATA_ENV], 10)
        register_fd = int(env[REGISTER_FD_ENV], 10)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Memory supervisor limits or registration descriptor are missing") from error
    _require(expected_as > 0 and expected_data > 0 and expected_data <= expected_as,
             "Memory supervisor AS/DATA limits are invalid")
    helper_data_limit = _supervised_helper_data_limit(env, expected_data)
    _require(resource.getrlimit(resource.RLIMIT_AS) == (expected_as, expected_as),
             "Current RLIMIT_AS differs from the supervisor's finite payload limit")
    _require(resource.getrlimit(resource.RLIMIT_DATA) == (expected_data, expected_data),
             "Current RLIMIT_DATA differs from the supervisor's finite payload limit")
    try:
        descriptor_stat = os.fstat(register_fd)
    except OSError as error:
        raise ValueError("Memory supervisor registration descriptor is not live") from error
    _require(stat.S_ISFIFO(descriptor_stat.st_mode),
             "Memory supervisor registration descriptor is not a pipe")
    return {
        "protocol": "run_with_memory_budget.py-v1",
        "pid": pid,
        "starttime": identity.starttime,
        "sid": sid,
        "rlimit_as_bytes": [expected_as, expected_as],
        "rlimit_data_bytes": [expected_data, expected_data],
        "registration_pipe_fd": register_fd,
        "supervised_helper_data_limit_bytes": helper_data_limit,
        "supervised_helper_data_limit_env": WORKER_DATA_ENV if helper_data_limit is not None else None,
        "supervised_helper_data_limit_scope": (
            "per supervised helper process RLIMIT_DATA; not a DataLoader worker count"
        ),
        "data_loader_worker_count_verified_by_guard": False,
        "task_rss_source": "external run_with_memory_budget.py supervisor; terminal receipt is written after this process exits",
    }


def _process_rss_snapshot() -> dict[str, int]:
    """Return this process's Linux VmRSS/VmHWM; the outer supervisor owns task RSS."""

    values: dict[str, int] = {}
    try:
        lines = Path("/proc/self/status").read_text(encoding="ascii").splitlines()
    except OSError as error:
        raise ValueError("Cannot read /proc/self/status for process RSS evidence") from error
    for line in lines:
        key, separator, tail = line.partition(":")
        if not separator or key not in {"VmRSS", "VmHWM"}:
            continue
        parts = tail.split()
        _require(len(parts) >= 2 and parts[1] == "kB", f"Malformed {key} in /proc/self/status")
        values[key] = int(parts[0], 10) * 1024
    _require(set(values) == {"VmRSS", "VmHWM"}, "RSS fields are missing from /proc/self/status")
    return {"rss_bytes": values["VmRSS"], "hwm_bytes": values["VmHWM"]}


def _canonical_source_binding(expected_source_commit: str, cli_source_path: str | Path | None) -> dict[str, Any]:
    from SpecEmbedding import models_graphormer
    from SpecEmbedding.data import datasets_eval, graph_utils
    from SpecEmbedding.utils import (
        graphormer_execution,
        graphormer_relations,
        grouped_retrieval_encoding,
        molecule_graph_cache,
        retrieval_validation,
    )
    from SpecEmbedding.utils import grouped_retrieval_formal as formal
    from SpecEmbedding.utils.grouped_retrieval_prediction import evaluator_provenance

    formal_path = Path(formal.__file__).resolve()
    source_root = formal_path.parents[2]
    commit = _git_commit_without_subprocess(source_root)
    _require(commit == expected_source_commit,
             f"Formal source commit differs from the expected fixed source: {commit}")
    formal_receipt = formal.formal_source_provenance()
    evaluator_receipt = evaluator_provenance()
    runtime_sources = {
        "grouped_retrieval_formal": formal_path,
        "graphormer_execution": Path(graphormer_execution.__file__).resolve(),
        "graphormer_relations": Path(graphormer_relations.__file__).resolve(),
        "models_graphormer": Path(models_graphormer.__file__).resolve(),
        "grouped_retrieval_encoding": Path(grouped_retrieval_encoding.__file__).resolve(),
        "retrieval_validation": Path(retrieval_validation.__file__).resolve(),
        "molecule_graph_cache": Path(molecule_graph_cache.__file__).resolve(),
        "datasets_eval": Path(datasets_eval.__file__).resolve(),
        "graph_utils": Path(graph_utils.__file__).resolve(),
    }
    helper_path = Path(__file__).resolve()
    _require(cli_source_path is not None,
             "A33 tail preflight CLI path is required for a complete source binding")
    binding: dict[str, Any] = {
        "formal_source_root": str(source_root),
        "formal_source_commit": commit,
        "formal_source": formal_receipt,
        "evaluator_source": evaluator_receipt,
        "runtime_source_files": {
            name: _file_record(path, sha256_file(path)) for name, path in runtime_sources.items()
        },
        "preflight_logic": _file_record(helper_path, sha256_file(helper_path)),
    }
    if cli_source_path is not None:
        cli_path = Path(cli_source_path).resolve()
        binding["preflight_cli"] = _file_record(cli_path, sha256_file(cli_path))
    return binding


def _validate_input_metadata(
    *, input_dir: str | Path, manifest_path: str | Path, candidate_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from SpecEmbedding.utils.grouped_retrieval import validate_query_manifest

    _require(candidate_type in {"mass", "formula"}, "Candidate type must be mass or formula")
    input_root = Path(input_dir).expanduser().resolve()
    index_path = input_root / "index.pt"
    receipt_path = input_root / "receipt.json"
    manifest_path = Path(manifest_path).expanduser().resolve()
    _require(index_path.is_file(), f"Formal input index is missing: {index_path}")
    _require(receipt_path.is_file() and manifest_path.is_file(), "Input receipt or test query manifest is missing")
    index_stat_before = _stat_signature(index_path)
    receipt_sha = sha256_file(receipt_path)
    receipt = _read_json(receipt_path)
    manifest_sha = sha256_file(manifest_path)
    manifest = _read_json(manifest_path)
    validate_query_manifest(manifest)
    query_count = len(manifest.get("queries", []))
    _require(receipt.get("state") == "complete_test_index_no_model_predictions"
             and receipt.get("split") == "test" and receipt.get("candidate_type") == candidate_type,
             "Grouped test input receipt has the wrong state, split or candidate protocol")
    _require(receipt.get("queries") == FORMAL_TEST_QUERIES and query_count == FORMAL_TEST_QUERIES,
             "Grouped test input must retain all 17,556 official test queries")
    _require(receipt.get("query_manifest_sha256") == manifest_sha,
             "Input receipt is not bound to the supplied official query manifest")
    _require(receipt.get("forcing") is False and receipt.get("limit") == 0
             and receipt.get("excluded_test_queries") == [] and receipt.get("test_used_for_selection") is False,
             "Grouped test input violates the full no-forcing/no-exclusion protocol")
    _require(_valid_sha256(receipt.get("index_sha256")), "Input receipt lacks its declared index SHA-256")
    _require(type(receipt.get("molecules")) is int and receipt["molecules"] > 0,
             "Input receipt lacks the eligible molecule count")
    input_sources = receipt.get("input_sha256")
    _require(isinstance(input_sources, dict) and input_sources,
             "Input receipt lacks its source file fingerprints")
    _require(all(isinstance(path, str) and Path(path).is_absolute() and _valid_sha256(digest)
                 for path, digest in input_sources.items()),
             "Input receipt contains malformed source file fingerprints")
    dataset_entries = [(path, digest) for path, digest in input_sources.items()
                       if Path(path).name == "dataset_manifest.json"]
    _require(len(dataset_entries) == 1, "Input receipt must bind exactly one dataset_manifest.json")
    index_stat_after = _stat_signature(index_path)
    _require(index_stat_before == index_stat_after, "Input index metadata changed during receipt scan")
    return receipt, {
        "input_dir": str(input_root),
        "index": _file_record(index_path),
        "index_sha256_declared": receipt["index_sha256"],
        "index_sha256_verified_by_scan": False,
        "index_stat_signature": list(index_stat_after),
        "receipt": {"path": str(receipt_path), "sha256": receipt_sha},
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "queries": query_count},
        "dataset_manifest_sha256_declared": dataset_entries[0][1],
        "candidate_type": candidate_type,
        "molecules": receipt["molecules"],
    }


def _validate_graph_cache_metadata(
    *, graph_cache: str | Path, input_receipt: Mapping[str, Any], input_metadata: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    from SpecEmbedding.utils import molecule_graph_cache as graph_cache_module

    root = Path(graph_cache).expanduser().resolve()
    manifest_path, audit_path = root / "manifest.json", root / "audit.json"
    _require(manifest_path.is_file() and audit_path.is_file(), "Test graph cache manifest/audit is missing")
    manifest_sha, audit_sha = sha256_file(manifest_path), sha256_file(audit_path)
    manifest, audit = _read_json(manifest_path), _read_json(audit_path)
    provenance = manifest.get("provenance")
    _require(manifest.get("schema_version") == graph_cache_module.SCHEMA
             and manifest.get("state") == "built_pending_full_audit",
             "Test graph cache manifest schema/state is not the audited formal cache schema")
    _require(manifest.get("cache_source_sha256") == sha256_file(Path(graph_cache_module.__file__)),
             "Test graph cache builder source differs from the loaded formal source")
    _require(audit.get("state") == "complete_full_graph_tensor_audit"
             and audit.get("manifest_sha256") == manifest_sha
             and audit.get("provenance") == provenance
             and audit.get("audited_molecules") == input_receipt.get("molecules"),
             "Test graph cache audit is missing, stale or bound to another input")
    _require(isinstance(provenance, dict)
             and provenance.get("index_sha256") == input_receipt.get("index_sha256")
             and provenance.get("dataset_manifest_sha256") == input_metadata.get("dataset_manifest_sha256_declared")
             and provenance.get("molecules") == input_receipt.get("molecules")
             and provenance.get("graph_policy") == "rdkit_sanitized",
             "Test graph cache provenance differs from the fixed input receipt")
    files = manifest.get("files")
    _require(isinstance(files, dict) and set(files) == set(graph_cache_module.DTYPES),
             "Test graph cache manifest has an incomplete binary file set")
    import numpy as np

    for name, expected_dtype in graph_cache_module.DTYPES.items():
        entry = files.get(name)
        _require(isinstance(entry, dict) and entry.get("filename") == f"{name}.bin"
                 and entry.get("dtype") == expected_dtype and _valid_sha256(entry.get("sha256")),
                 f"Malformed graph cache manifest entry: {name}")
        shape = entry.get("shape")
        _require(isinstance(shape, list) and all(type(value) is int and value >= 0 for value in shape),
                 f"Malformed graph cache shape: {name}")
        expected_bytes = math.prod(shape) * np.dtype(expected_dtype).itemsize
        path = root / entry["filename"]
        _require(path.is_file() and path.stat().st_size == entry.get("bytes") == expected_bytes,
                 f"Graph cache file size differs from its manifest: {path}")
    molecule_count = int(input_receipt["molecules"])
    node_entry, edge_entry = files["node_ptr"], files["edge_ptr"]
    _require(node_entry["dtype"] == "<i8" and node_entry["shape"] == [molecule_count + 1],
             "Test node_ptr must be the complete little-endian int64 molecule offset vector")
    _require(edge_entry["dtype"] == "<i8" and edge_entry["shape"] == [molecule_count + 1],
             "Test edge_ptr must be the complete little-endian int64 molecule offset vector")
    _require(files["x"]["shape"][1:] == [6] and files["edge_index"]["shape"][1:] == [2]
             and files["edge_attr"]["shape"][1:] == [3]
             and files["graph_size_features"]["shape"] == [molecule_count, 2],
             "Test graph cache tensor dimensions differ from the formal molecule graph schema")
    for name, endpoint in (("node_ptr", files["x"]["shape"][0]),
                           ("edge_ptr", files["edge_index"]["shape"][0])):
        _require(type(endpoint) is int and endpoint >= 0, f"Invalid graph cache endpoint for {name}")
    _require(files["edge_index"]["shape"][0] == files["edge_attr"]["shape"][0],
             "Graph cache edge_index/edge_attr lengths differ")
    return manifest, {
        "directory": str(root),
        "manifest": _file_record(manifest_path, manifest_sha),
        "audit": _file_record(audit_path, audit_sha),
        "provenance": provenance,
        "offset_files": {
            name: {"path": str((root / files[name]["filename"]).resolve()),
                   "shape": files[name]["shape"], "dtype": files[name]["dtype"],
                   "bytes": files[name]["bytes"], "sha256_declared": files[name]["sha256"]}
            for name in ("node_ptr", "edge_ptr")
        },
        "all_cache_file_hashes_verified_by_scan": False,
    }, root / node_entry["filename"], root / edge_entry["filename"]


def _metadata_batch_plan(counts: list[int], execution_settings: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    """Run the production greedy planner on a metadata-only PyG Batch."""

    import torch
    from torch_geometric.data import Batch

    from SpecEmbedding.utils.graphormer_execution import (
        GraphormerExecutionSettings,
        plan_graph_batch_chunks,
    )

    pointer = [0]
    for count in counts:
        pointer.append(pointer[-1] + count)
    batch = Batch()
    # A zero-width tensor preserves only the required node-count shape; it does
    # not allocate or construct any molecule graph/node feature payload.
    batch.x = torch.empty((pointer[-1], 0), dtype=torch.uint8)
    batch.ptr = torch.tensor(pointer, dtype=torch.long, device="cpu")
    batch._num_graphs = len(counts)
    settings = GraphormerExecutionSettings.from_dict(dict(execution_settings))
    return plan_graph_batch_chunks(batch, settings, node_counts=counts)


def _chunk_summaries(
    node_counts: list[int], edge_counts: list[int], spans: tuple[tuple[int, int], ...], *, n_heads: int,
) -> list[dict[str, Any]]:
    chunks = []
    for start, stop in spans:
        nodes = node_counts[start:stop]
        edges = edge_counts[start:stop]
        max_nodes = max(nodes)
        graph_count = stop - start
        padded_pairs = graph_count * (max_nodes + 1) ** 2
        chunks.append({
            "start": start,
            "stop": stop,
            "graphs": graph_count,
            "nodes": sum(nodes),
            "edges": sum(edges),
            "max_nodes": max_nodes,
            "sum_squared_nodes": sum(value * value for value in nodes),
            "padded_pairs": padded_pairs,
            "attention_bias_single_buffer_bytes_fp32": padded_pairs * n_heads * 4,
            "node_counts_sha256": _sha256_value(nodes),
            "edge_counts_sha256": _sha256_value(edges),
        })
    return chunks


def _batch_summary(
    *, batch_index: int, global_start: int, node_counts: list[int], edge_counts: list[int],
    execution_settings: Mapping[str, Any], n_heads: int,
) -> dict[str, Any]:
    _require(len(node_counts) == len(edge_counts) and bool(node_counts), "Empty or inconsistent test molecule batch")
    summary: dict[str, Any] = {
        "batch_index": batch_index,
        "graph_index_start": global_start,
        "graph_index_stop": global_start + len(node_counts),
        "graphs": len(node_counts),
        "nodes": sum(node_counts),
        "edges": sum(edge_counts),
        "min_graph_nodes": min(node_counts),
        "max_graph_nodes": max(node_counts),
        "max_graph_index": global_start + node_counts.index(max(node_counts)),
        "node_counts_sha256": _sha256_value(node_counts),
        "edge_counts_sha256": _sha256_value(edge_counts),
    }
    maximum_nodes = max(node_counts)
    settings = dict(execution_settings)
    if (maximum_nodes + 1) ** 2 > settings["max_padded_pairs"]:
        summary.update(
            chunk_plan=[],
            over_budget_graph_index=summary["max_graph_index"],
            over_budget_graph_nodes=maximum_nodes,
            over_budget_single_graph_padded_pairs=(maximum_nodes + 1) ** 2,
        )
        return summary
    spans = _metadata_batch_plan(node_counts, settings)
    chunks = _chunk_summaries(node_counts, edge_counts, spans, n_heads=n_heads)
    _require(chunks and all(chunk["graphs"] <= settings["max_graphs"]
                            and chunk["padded_pairs"] <= settings["max_padded_pairs"] for chunk in chunks),
             "Production Graphormer planner returned a span outside its fixed caps")
    summary["chunk_plan"] = chunks
    summary["max_chunk_padded_pairs"] = max(chunk["padded_pairs"] for chunk in chunks)
    summary["max_chunk_nodes"] = max(chunk["nodes"] for chunk in chunks)
    summary["max_chunk_edges"] = max(chunk["edges"] for chunk in chunks)
    summary["max_chunk_graphs"] = max(chunk["graphs"] for chunk in chunks)
    return summary


def _resource_tie_break_key(batch: Mapping[str, Any]) -> tuple[int, ...]:
    """Prefer the most resource-heavy batch among equal maxima; scan order breaks full ties."""

    # An over-budget batch has no valid greedy chunk summary. Keep absent chunk
    # dimensions below valid chunks instead of treating a single graph as a chunk.
    return tuple(int(batch.get(name, 0)) for name in _RESOURCE_TIE_BREAK_FIELDS)


def scan_offset_arrays(
    node_ptr_path: str | Path,
    edge_ptr_path: str | Path,
    *,
    molecule_count: int,
    x_node_count: int,
    edge_count: int,
    node_ptr_sha256: str,
    edge_ptr_sha256: str,
    execution_settings: Mapping[str, Any],
    molecule_batch_size: int = FORMAL_MOLECULE_BATCH_SIZE,
    n_heads: int,
) -> dict[str, Any]:
    """Hash/scan read-only offset arrays in formal-order 512-molecule batches."""

    import numpy as np

    _require(type(molecule_count) is int and molecule_count > 0, "Molecule count must be positive")
    _require(type(molecule_batch_size) is int and molecule_batch_size == FORMAL_MOLECULE_BATCH_SIZE,
             "A33 formal Graphormer test tail scan requires mol_batch_size=512")
    _require(type(n_heads) is int and n_heads > 0, "Graphormer head count must be positive")
    _require(_valid_sha256(node_ptr_sha256) and _valid_sha256(edge_ptr_sha256),
             "Offset-array manifest SHA-256 values are malformed")
    node_path, edge_path = Path(node_ptr_path).resolve(), Path(edge_ptr_path).resolve()
    node_before, edge_before = _stat_signature(node_path), _stat_signature(edge_path)
    _require(node_before[2] == (molecule_count + 1) * 8
             and edge_before[2] == (molecule_count + 1) * 8,
             "Offset-array byte lengths differ from the complete int64 test molecule index")
    node_hash, edge_hash = sha256_file(node_path), sha256_file(edge_path)
    _require(node_hash == node_ptr_sha256 and edge_hash == edge_ptr_sha256,
             "Test graph-cache offset bytes differ from their fixed manifest hashes")
    node_ptr = np.memmap(node_path, dtype="<i8", mode="r", shape=(molecule_count + 1,))
    edge_ptr = np.memmap(edge_path, dtype="<i8", mode="r", shape=(molecule_count + 1,))
    _require(int(node_ptr[0]) == 0 and int(edge_ptr[0]) == 0,
             "Test graph-cache offsets must start at zero")
    _require(int(node_ptr[-1]) == x_node_count and int(edge_ptr[-1]) == edge_count,
             "Test graph-cache offset endpoints differ from graph tensor manifests")

    execution = dict(execution_settings)
    _require(execution.get("enabled") is True, "Selected Graphormer execution chunking must be enabled")
    plan_digest = hashlib.sha256()
    critical_candidates: dict[str, dict[str, Any]] = {}
    maxima: dict[str, int | None] = {
        "max_graph_nodes": None,
        "max_batch_nodes": None,
        "max_batch_edges": None,
        "max_chunk_padded_pairs": None,
        "max_chunk_nodes": None,
        "max_chunk_edges": None,
        "max_chunk_graphs": None,
    }
    maxima_tie_counts = {name: 0 for name in maxima}
    global_min_nodes: int | None = None
    global_max_nodes: int | None = None
    global_max_graph_index: int | None = None
    over_budget_graph_count = 0
    worst_over_budget: dict[str, int] | None = None
    batch_count = 0

    def retain(metric: str, value: int, batch: dict[str, Any]) -> None:
        tie_breaker_key = _resource_tie_break_key(batch)
        current = maxima[metric]
        if current is None or value > current:
            maxima[metric] = value
            maxima_tie_counts[metric] = 1
            critical_candidates[metric] = {
                "batch": batch,
                "tie_breaker_key": list(tie_breaker_key),
            }
        elif value == current:
            maxima_tie_counts[metric] += 1
            selected = critical_candidates[metric]
            if tie_breaker_key > tuple(selected["tie_breaker_key"]):
                critical_candidates[metric] = {
                    "batch": batch,
                    "tie_breaker_key": list(tie_breaker_key),
                }

    for batch_index, start in enumerate(range(0, molecule_count, molecule_batch_size)):
        stop = min(start + molecule_batch_size, molecule_count)
        node_offsets = np.asarray(node_ptr[start:stop + 1], dtype=np.int64)
        edge_offsets = np.asarray(edge_ptr[start:stop + 1], dtype=np.int64)
        node_counts_array = np.diff(node_offsets)
        edge_counts_array = np.diff(edge_offsets)
        _require(bool((node_counts_array > 0).all()) and bool((edge_counts_array >= 0).all()),
                 "Test graph-cache offsets are not monotonic")
        node_counts = [int(value) for value in node_counts_array]
        edge_counts = [int(value) for value in edge_counts_array]
        batch = _batch_summary(
            batch_index=batch_index, global_start=start, node_counts=node_counts, edge_counts=edge_counts,
            execution_settings=execution, n_heads=n_heads,
        )
        batch_count += 1
        batch_min = batch["min_graph_nodes"]
        batch_max = batch["max_graph_nodes"]
        global_min_nodes = batch_min if global_min_nodes is None else min(global_min_nodes, batch_min)
        if global_max_nodes is None or batch_max > global_max_nodes:
            global_max_nodes = batch_max
            global_max_graph_index = batch["max_graph_index"]
        for metric, value in (
            ("max_graph_nodes", batch_max),
            ("max_batch_nodes", batch["nodes"]),
            ("max_batch_edges", batch["edges"]),
        ):
            retain(metric, value, batch)
        if "over_budget_graph_index" in batch:
            over_budget_graph_count += int(((node_counts_array + 1) ** 2 > execution["max_padded_pairs"]).sum())
            value = batch["over_budget_single_graph_padded_pairs"]
            if worst_over_budget is None or value > worst_over_budget["single_graph_padded_pairs"]:
                worst_over_budget = {
                    "graph_index": batch["over_budget_graph_index"],
                    "graph_nodes": batch["over_budget_graph_nodes"],
                    "single_graph_padded_pairs": value,
                }
        else:
            for metric in (
                "max_chunk_padded_pairs", "max_chunk_nodes", "max_chunk_edges", "max_chunk_graphs",
            ):
                retain(metric, batch[metric], batch)
        plan_digest.update(json.dumps(batch, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        plan_digest.update(b"\n")

    node_after, edge_after = _stat_signature(node_path), _stat_signature(edge_path)
    _require(node_before == node_after and edge_before == edge_after,
             "Test graph-cache offset files changed during the read-only scan")
    _require(sha256_file(node_path) == node_hash and sha256_file(edge_path) == edge_hash,
             "Test graph-cache offset files changed after the scan")
    critical_by_batch: dict[int, dict[str, Any]] = {}
    critical_batch_selection: dict[str, dict[str, Any]] = {}
    for metric, selected in critical_candidates.items():
        batch = selected["batch"]
        stored = critical_by_batch.setdefault(batch["batch_index"], {**batch, "critical_reasons": []})
        stored["critical_reasons"].append(metric)
        critical_batch_selection[metric] = {
            "maximum": maxima[metric],
            "tied_formal_batch_count": maxima_tie_counts[metric],
            "selected_batch_index": batch["batch_index"],
            "tie_breaker_key": selected["tie_breaker_key"],
        }
    tail_start = ((molecule_count - 1) // molecule_batch_size) * molecule_batch_size
    tail_index = batch_count - 1
    tail_record = None
    if tail_index in critical_by_batch:
        tail_record = critical_by_batch[tail_index]
    else:
        start = tail_start
        stop = molecule_count
        node_counts = [int(v) for v in np.diff(np.asarray(node_ptr[start:stop + 1], dtype=np.int64))]
        edge_counts = [int(v) for v in np.diff(np.asarray(edge_ptr[start:stop + 1], dtype=np.int64))]
        tail_record = _batch_summary(
            batch_index=tail_index, global_start=start, node_counts=node_counts, edge_counts=edge_counts,
            execution_settings=execution, n_heads=n_heads,
        )
        tail_record["critical_reasons"] = []
        critical_by_batch[tail_index] = tail_record
    if "last_molecule_batch" not in tail_record["critical_reasons"]:
        tail_record["critical_reasons"].append("last_molecule_batch")

    for batch in critical_by_batch.values():
        batch["critical_reasons"].sort()
    critical_batches = [critical_by_batch[key] for key in sorted(critical_by_batch)]
    _require(maxima["max_graph_nodes"] == global_max_nodes,
             "Recorded maximum graph size differs from the full ordered scan")
    _require(len(critical_batches) <= len(maxima) + 1,
             "Critical batch receipt exceeded one representative per resource maximum plus the tail")
    del node_ptr, edge_ptr
    return {
        "state": "blocked_single_graph_exceeds_pair_budget" if over_budget_graph_count else "complete_scan",
        "molecule_count": molecule_count,
        "molecule_batch_size": molecule_batch_size,
        "batch_count": batch_count,
        "node_count_min": global_min_nodes,
        "node_count_max": global_max_nodes,
        "node_count_max_graph_index": global_max_graph_index,
        "maxima": maxima,
        "maxima_tie_counts": maxima_tie_counts,
        "maxima_tie_count_unit": "formal_order_molecule_batches",
        "critical_batch_selection_by_metric": critical_batch_selection,
        "maxima_scope": (
            "max_graph_nodes and max_batch_* cover every formal-order batch; max_chunk_* cover batches "
            "with a valid production greedy chunk plan. Any over-budget graph blocks CUDA measurement."
        ),
        "over_budget_graph_count": over_budget_graph_count,
        "worst_over_budget_graph": worst_over_budget,
        "full_order_batch_plan_sha256": plan_digest.hexdigest(),
        "node_ptr": {"path": str(node_path), "sha256": node_hash, "read_only_scan": True},
        "edge_ptr": {"path": str(edge_path), "sha256": edge_hash, "read_only_scan": True},
        "execution_settings": execution,
        "critical_batches": critical_batches,
        "critical_selection": {
            "rule": "one actual batch representative per registered maximum plus the actual final formal-order batch",
            "tie_breaker_fields_in_order": list(_RESOURCE_TIE_BREAK_FIELDS),
            "tie_breaker_order": "lexicographically largest resource tuple",
            "fully_equal_tie": "earliest formal-order batch",
            "all_tied_batches_enumerated": False,
            "actual_final_batch_always_retained": True,
            "oom_guarantee": False,
        },
        "attention_bias_bytes_note": "Per-chunk single fp32 attention-bias allocation only; not a total VRAM estimate or OOM guarantee.",
    }


def _load_scan_binding(
    *, checkpoint: str | Path, input_dir: str | Path, manifest_path: str | Path,
    selection_freeze: str | Path, params_path: str | Path, graph_cache: str | Path,
    candidate_type: str, expected_source_commit: str, cli_source_path: str | Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    from SpecEmbedding.utils import grouped_retrieval_formal as formal
    from SpecEmbedding.utils.formal_alignment import formal_model_type

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    selection_path = checkpoint_path.parent / "alignment_selection.json"
    _require(checkpoint_path.is_file() and selection_path.is_file(),
             "Selected checkpoint or sibling alignment_selection.json is missing")
    checkpoint_before = _stat_signature(checkpoint_path)
    checkpoint_started = time.perf_counter()
    checkpoint_sha = sha256_file(checkpoint_path)
    checkpoint_hash_seconds = time.perf_counter() - checkpoint_started
    _require(_stat_signature(checkpoint_path) == checkpoint_before,
             "Selected checkpoint changed while its SHA-256 was streamed")
    selection_sha = sha256_file(selection_path)
    selection = _read_json(selection_path)
    _require(selection.get("checkpoint_sha256") == checkpoint_sha,
             "Selected checkpoint file SHA-256 differs from alignment_selection.json")
    model_config = selection.get("model_config")
    _require(isinstance(model_config, dict) and formal_model_type(model_config) == "graphormer",
             "Tail preflight only accepts the selected formal Graphormer checkpoint")
    freeze_receipt, freeze_payload = formal.validate_selection_freeze(
        selection_freeze, checkpoint_sha256=checkpoint_sha, selection_path=selection_path,
        model_config=model_config,
    )
    freeze_path = Path(selection_freeze).expanduser().resolve()
    params_settings, params_receipt = formal.load_retrieval_settings(params_path)
    _require(params_settings["mol_batch_size"] == FORMAL_MOLECULE_BATCH_SIZE,
             "Pinned A33 retrieval params must retain mol_batch_size=512")
    _require_zero_dataloader_workers(params_settings, source="Pinned retrieval params")
    graphormer_settings = model_config.get("graphormer_execution")
    _require(isinstance(graphormer_settings, dict) and graphormer_settings.get("enabled") is True,
             "Selected Graphormer checkpoint lacks its enabled chunk execution settings")
    relation_settings, relation_cache, relation_binding = formal._graphormer_relation_runtime(
        model_config, params_settings,
    )
    _require(relation_settings is not None and relation_cache is not None and relation_binding is not None,
             "Selected Graphormer checkpoint lacks pinned relation settings")
    _require(selection.get("graphormer_relations") == relation_binding,
             "Selected checkpoint relation binding differs from the pinned evaluator settings")

    input_receipt, input_metadata = _validate_input_metadata(
        input_dir=input_dir, manifest_path=manifest_path, candidate_type=candidate_type,
    )
    graph_manifest, graph_metadata, node_ptr_path, edge_ptr_path = _validate_graph_cache_metadata(
        graph_cache=graph_cache, input_receipt=input_receipt, input_metadata=input_metadata,
    )
    source_binding = _canonical_source_binding(expected_source_commit, cli_source_path)
    _require(sha256_file(selection_path) == selection_sha
             and sha256_file(freeze_path) == freeze_receipt["sha256"],
             "Selection or freeze changed while scan bindings were prepared")
    return (
        {
            "checkpoint": _file_record(checkpoint_path, checkpoint_sha),
            "checkpoint_sha256_verified": True,
            "checkpoint_hash_seconds": checkpoint_hash_seconds,
            "selection": {"path": str(selection_path), "sha256": selection_sha},
            "freeze": freeze_receipt,
            "freeze_payload": freeze_payload,
            "model_config": model_config,
            "graphormer_relations": relation_binding,
            "model_type": "graphormer",
            "source": source_binding,
        },
        {"receipt_payload": input_receipt, **input_metadata},
        {"manifest_payload": graph_manifest, **graph_metadata},
        {"settings": params_settings, "receipt": params_receipt},
        {"node_ptr_path": node_ptr_path, "edge_ptr_path": edge_ptr_path},
    )


def scan_grouped_test_tail(
    *, checkpoint: str | Path, input_dir: str | Path, manifest_path: str | Path,
    selection_freeze: str | Path, params_path: str | Path, graph_cache: str | Path,
    candidate_type: str, expected_source_commit: str, cli_source_path: str | Path | None = None,
    output_dir: str | Path, runtime_root: str | Path, memory_supervisor_output_dir: str | Path,
) -> dict[str, Any]:
    """Create a metadata-only scan receipt.  This function does not load index.pt."""

    wall_started = time.perf_counter()
    guard = verify_outer_memory_guard()
    storage = validate_output_storage_context(
        output_dir=output_dir, runtime_root=runtime_root,
        memory_supervisor_output_dir=memory_supervisor_output_dir,
    )
    binding_started = time.perf_counter()
    model, inputs, graph_cache_binding, params, offset_paths = _load_scan_binding(
        checkpoint=checkpoint, input_dir=input_dir, manifest_path=manifest_path,
        selection_freeze=selection_freeze, params_path=params_path, graph_cache=graph_cache,
        candidate_type=candidate_type, expected_source_commit=expected_source_commit,
        cli_source_path=cli_source_path,
    )
    binding_seconds = time.perf_counter() - binding_started
    scan_started = time.perf_counter()
    graph_config = model["model_config"]["graphormer"]
    plan = scan_offset_arrays(
        offset_paths["node_ptr_path"], offset_paths["edge_ptr_path"],
        molecule_count=inputs["molecules"],
        x_node_count=graph_cache_binding["manifest_payload"]["files"]["x"]["shape"][0],
        edge_count=graph_cache_binding["manifest_payload"]["files"]["edge_index"]["shape"][0],
        node_ptr_sha256=graph_cache_binding["manifest_payload"]["files"]["node_ptr"]["sha256"],
        edge_ptr_sha256=graph_cache_binding["manifest_payload"]["files"]["edge_ptr"]["sha256"],
        execution_settings=model["model_config"]["graphormer_execution"],
        molecule_batch_size=params["settings"]["mol_batch_size"],
        n_heads=graph_config["n_heads"],
    )
    scan_seconds = time.perf_counter() - scan_started
    _require(sha256_file(model["checkpoint"]["path"]) == model["checkpoint"]["sha256"],
             "Selected checkpoint changed after the scan")
    _require(sha256_file(model["selection"]["path"]) == model["selection"]["sha256"]
             and sha256_file(model["freeze"]["path"]) == model["freeze"]["sha256"],
             "Selected checkpoint selection/freeze changed during the scan")
    _require(sha256_file(params["receipt"]["path"]) == params["receipt"]["sha256"],
             "Pinned retrieval params changed during the scan")
    _require(_stat_signature(Path(inputs["index"]["path"])) == tuple(inputs["index_stat_signature"]),
             "Test index metadata changed during the graph-offset scan")
    _require(sha256_file(inputs["receipt"]["path"]) == inputs["receipt"]["sha256"]
             and sha256_file(inputs["manifest"]["path"]) == inputs["manifest"]["sha256"],
             "Test input receipt or manifest changed during the scan")
    _require(sha256_file(graph_cache_binding["manifest"]["path"])
             == graph_cache_binding["manifest"]["sha256"]
             and sha256_file(graph_cache_binding["audit"]["path"])
             == graph_cache_binding["audit"]["sha256"],
             "Test graph cache manifest/audit changed during the scan")
    _require(_canonical_source_binding(expected_source_commit, cli_source_path) == model["source"],
             "Formal/preflight source fingerprints changed during the scan")
    process_rss = _process_rss_snapshot()
    state = plan["state"]
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "stage": "scan",
        "state": state,
        "preflight_only": True,
        "formal_result": False,
        "test_used_for_selection": False,
        "retrieval_scores_written": False,
        "rankings_written": False,
        "candidate_type": candidate_type,
        "source_commit_expected": expected_source_commit,
        "source": model["source"],
        "checkpoint": model["checkpoint"],
        "checkpoint_sha256_verified_by_streaming_hash": model["checkpoint_sha256_verified"],
        "selection": model["selection"],
        "selection_freeze": model["freeze"],
        "input": inputs,
        "graph_cache": graph_cache_binding,
        "params": params,
        "graphormer_model_config": model["model_config"]["graphormer"],
        "graphormer_execution": model["model_config"]["graphormer_execution"],
        "graphormer_relations": model["graphormer_relations"],
        "plan": plan,
        "resource_context": {
            "outer_memory_guard": guard,
            "storage": storage,
            "process_rss_source": "/proc/self/status VmRSS/VmHWM (current process only)",
            "process_rss": process_rss,
            "task_rss_source": guard["task_rss_source"],
            "task_rss_terminal_receipt": storage["memory_supervisor_receipt"],
        },
        "timings_seconds": {
            "checkpoint_stream_hash": model["checkpoint_hash_seconds"],
            "metadata_binding_and_validation": binding_seconds,
            "offset_hash_and_read_only_plan_scan": scan_seconds,
            "total": time.perf_counter() - wall_started,
        },
        "limitations": [
            "index.pt is bound to its preparation receipt but is not opened or content-hashed by scan; measure-cuda validates it through the formal loader",
            "non-offset graph tensor bytes are bound by manifest/audit declarations and are fully hashed by the formal loader before CUDA measurement",
            "single attention-bias allocation bytes are a shape diagnostic, not total VRAM or host RAM usage",
            "outer task-wide RSS/headroom evidence is in the linked run_with_memory_budget.py terminal receipt",
        ],
    }
    _require(state in {"complete_scan", "blocked_single_graph_exceeds_pair_budget"},
             "Unknown Graphormer scan terminal state")
    return receipt


def _validate_scan_receipt(
    *, scan_receipt_path: str | Path, expected_sha256: str, candidate_type: str,
    checkpoint: str | Path, input_dir: str | Path, manifest_path: str | Path,
    selection_freeze: str | Path, params_path: str | Path, graph_cache: str | Path,
    expected_source_commit: str,
) -> tuple[dict[str, Any], str]:
    path = Path(scan_receipt_path).expanduser().resolve()
    _require(_valid_sha256(expected_sha256), "Expected scan receipt SHA-256 is malformed")
    observed_sha = sha256_file(path)
    _require(observed_sha == expected_sha256, "Scan receipt SHA-256 differs from the reviewed digest")
    scan = _read_json(path)
    _require(scan.get("schema_version") == SCHEMA_VERSION and scan.get("stage") == "scan"
             and scan.get("state") == "complete_scan" and scan.get("preflight_only") is True,
             "Measure-cuda requires a complete, nonblocked A33 scan receipt")
    _require(scan.get("candidate_type") == candidate_type, "Scan receipt candidate protocol differs")
    paths = {
        "checkpoint": Path(checkpoint).expanduser().resolve(),
        "input_dir": Path(input_dir).expanduser().resolve(),
        "manifest": Path(manifest_path).expanduser().resolve(),
        "selection_freeze": Path(selection_freeze).expanduser().resolve(),
        "params": Path(params_path).expanduser().resolve(),
        "graph_cache": Path(graph_cache).expanduser().resolve(),
    }
    expected = {
        "checkpoint": scan["checkpoint"]["path"],
        "input_dir": scan["input"]["input_dir"],
        "manifest": scan["input"]["manifest"]["path"],
        "selection_freeze": scan["selection_freeze"]["path"],
        "params": scan["params"]["receipt"]["path"],
        "graph_cache": scan["graph_cache"]["directory"],
    }
    _require(all(str(paths[key]) == expected[key] for key in paths),
             "Measure-cuda paths differ from the immutable scan receipt")
    _require(scan.get("source_commit_expected") == expected_source_commit,
             "Measure-cuda expected source commit differs from the scan")
    _require(scan["input"].get("index_sha256_verified_by_scan") is False,
             "Unexpected scan index verification semantics")
    return scan, observed_sha


def _batch_from_formal_dataset(molecules: Any, indices: list[int], batch_size: int) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, Subset

    from SpecEmbedding.data.datasets_eval import mol_collate_fn

    loader = DataLoader(
        Subset(molecules, indices), batch_size=batch_size, num_workers=0, shuffle=False,
        generator=torch.Generator().manual_seed(0), collate_fn=mol_collate_fn,
    )
    iterator = iter(loader)
    try:
        batch = next(iterator)
    except StopIteration as error:
        raise ValueError("Formal test molecule loader returned an empty selected batch") from error
    try:
        next(iterator)
    except StopIteration:
        pass
    else:
        raise ValueError("Selected critical molecule indices unexpectedly span multiple formal batches")
    _require(batch is not None, "Formal audited molecule batch unexpectedly became empty")
    observed_ids = [int(value) for value in batch["indices"]]
    _require(observed_ids == indices, "Formal molecule loader changed the selected test graph order")
    return batch


def _actual_batch_summary(batch: Any, *, batch_index: int, global_start: int, settings: Any,
                          n_heads: int) -> dict[str, Any]:
    import numpy as np
    import torch

    graph = batch["mol_graph"]
    ptr = graph.ptr.detach().to(device="cpu").numpy()
    node_counts = [int(value) for value in np.diff(ptr)]
    edge_counts = [0] * len(node_counts)
    edge_index = graph.edge_index
    edge_slices = getattr(graph, "_slice_dict", {}).get("edge_index")
    _require(isinstance(edge_slices, torch.Tensor) and edge_slices.ndim == 1
             and edge_slices.numel() == len(node_counts) + 1,
             "Formal PyG batch lacks per-graph edge slice metadata")
    edge_offsets = edge_slices.detach().to(device="cpu").tolist()
    edge_counts = [int(stop - start) for start, stop in zip(edge_offsets[:-1], edge_offsets[1:], strict=True)]
    from SpecEmbedding.utils.graphormer_execution import plan_graph_batch_chunks

    spans = plan_graph_batch_chunks(graph, settings, node_counts=node_counts)
    actual = _batch_summary(
        batch_index=batch_index, global_start=global_start, node_counts=node_counts,
        edge_counts=edge_counts, execution_settings=settings.as_dict(), n_heads=n_heads,
    )
    _require(int(graph.x.shape[0]) == actual["nodes"] and int(edge_index.shape[1]) == actual["edges"],
             "Formal collated graph tensors differ from the scanned node/edge counts")
    actual["chunk_plan"] = _chunk_summaries(node_counts, edge_counts, spans, n_heads=n_heads)
    return actual


def _cuda_uuid(device: Any) -> tuple[str, dict[str, Any]]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    expected_uuid = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_UUID")
    _require(isinstance(expected_uuid, str) and expected_uuid.startswith("GPU-"),
             "CUDA measurement requires a pinned physical GPU UUID from the dispatch wrapper")
    logical_index = int(device.index)
    properties = __import__("torch").cuda.get_device_properties(device)
    property_uuid = getattr(properties, "uuid", None)
    if isinstance(property_uuid, bytes):
        property_uuid = property_uuid.decode("ascii", errors="strict")
    property_uuid = str(property_uuid) if property_uuid is not None else None
    if property_uuid is not None and not property_uuid.startswith("GPU-"):
        property_uuid = None
    if visible:
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        _require(len(tokens) > logical_index, "CUDA_VISIBLE_DEVICES does not include the requested logical device")
        token = tokens[logical_index]
        if token.startswith("GPU-"):
            observed_uuid = property_uuid or token
            _require(observed_uuid == token, "CUDA device UUID differs from the visible GPU UUID token")
            physical_index = None
        elif token.isdigit():
            physical_index = int(token)
            observed_uuid = property_uuid or expected_uuid
        else:
            raise ValueError("CUDA_VISIBLE_DEVICES must identify physical indices or GPU UUIDs")
    else:
        physical_index = logical_index
        observed_uuid = property_uuid or expected_uuid
    _require(isinstance(observed_uuid, str) and observed_uuid.startswith("GPU-"),
             "Cannot resolve the selected CUDA device to a physical GPU UUID")
    _require(expected_uuid == observed_uuid,
             "Selected CUDA UUID differs from the pinned dispatch UUID")
    return observed_uuid, {"logical_device": str(device), "physical_index": physical_index,
                           "uuid": observed_uuid, "cuda_visible_devices": visible}


def _model_version_fingerprint(model: Any) -> tuple[tuple[str, int], ...]:
    values = [(f"parameter:{name}", int(value._version)) for name, value in model.named_parameters()]
    values.extend((f"buffer:{name}", int(value._version)) for name, value in model.named_buffers())
    return tuple(values)


def _validate_runtime_matches_scan(runtime: Mapping[str, Any], scan: Mapping[str, Any]) -> None:
    """Require formal loading to reuse the checkpoint and inputs bound by the scan."""

    _require(runtime["model_kind"] == "graphormer"
             and runtime["checkpoint_sha256"] == scan["checkpoint"]["sha256"],
             "Formal runtime loaded another model type or checkpoint")
    binding = runtime["binding"]
    _require(binding["checkpoint"]["path"] == scan["checkpoint"]["path"]
             and binding["checkpoint"]["sha256"] == scan["checkpoint"]["sha256"]
             and binding["selection"] == scan["selection"]
             and runtime["freeze_receipt"] == scan["selection_freeze"]
             and binding["input_receipt"] == scan["input"]["receipt"],
             "Formal runtime selection/checkpoint/freeze/input receipt differs from the scan")
    _require(binding["index"]["path"] == scan["input"]["index"]["path"]
             and binding["index"]["sha256"] == scan["input"]["index_sha256_declared"],
             "Formal runtime index differs from the scan's declared input binding")
    _require(binding["manifest"]["path"] == scan["input"]["manifest"]["path"]
             and binding["manifest"]["sha256"] == scan["input"]["manifest"]["sha256"],
             "Formal runtime query manifest differs from the scan")
    _require(binding["params"] == scan["params"]["receipt"]
             and runtime["settings"] == scan["params"]["settings"],
             "Formal runtime params/settings differ from the exact scan binding")
    _require(runtime["source"] == scan["source"]["formal_source"]
             and runtime["evaluator"] == scan["source"]["evaluator_source"],
             "Formal model/evaluator source hashes differ from the scan")
    _require(binding["input_sources"] == scan["input"]["receipt_payload"]["input_sha256"],
             "Formal input source hashes differ from the scan's input receipt")
    _require(runtime["graphormer_binding"] == scan["graphormer_relations"],
             "Formal Graphormer relation-cache binding differs from the scan")


def measure_grouped_test_tail_cuda(
    *, scan_receipt_path: str | Path, scan_receipt_sha256: str,
    checkpoint: str | Path, input_dir: str | Path, manifest_path: str | Path,
    selection_freeze: str | Path, params_path: str | Path, graph_cache: str | Path,
    candidate_type: str, expected_source_commit: str, device_name: str,
    cli_source_path: str | Path | None = None, output_dir: str | Path,
    runtime_root: str | Path, memory_supervisor_output_dir: str | Path,
) -> dict[str, Any]:
    """Run eval/inference-only Graphormer molecule encodes for every critical batch."""

    wall_started = time.perf_counter()
    guard = verify_outer_memory_guard()
    storage = validate_output_storage_context(
        output_dir=output_dir, runtime_root=runtime_root,
        memory_supervisor_output_dir=memory_supervisor_output_dir,
    )
    _require(os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") == "1",
             "CUDA measurement requires the strict formal GPU launch marker")
    _require(os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_DEVICE") == device_name,
             "Requested CUDA device differs from the pinned dispatch device")
    _require(device_name.startswith("cuda:") and device_name.partition(":")[2].isdigit(),
             "CUDA measurement requires an explicit cuda:N device")
    import torch

    device = torch.device(device_name)
    _require(device.index is not None and torch.cuda.is_available()
             and device.index < torch.cuda.device_count(),
             "Requested CUDA device is unavailable; CPU fallback is forbidden")
    torch.cuda.set_device(device)
    cuda_uuid, gpu_identity = _cuda_uuid(device)
    rss_before = _process_rss_snapshot()
    scan, scan_sha = _validate_scan_receipt(
        scan_receipt_path=scan_receipt_path, expected_sha256=scan_receipt_sha256,
        candidate_type=candidate_type, checkpoint=checkpoint, input_dir=input_dir,
        manifest_path=manifest_path, selection_freeze=selection_freeze, params_path=params_path,
        graph_cache=graph_cache, expected_source_commit=expected_source_commit,
    )
    current_source = _canonical_source_binding(expected_source_commit, cli_source_path)
    _require(current_source["formal_source"] == scan["source"]["formal_source"]
             and current_source["evaluator_source"] == scan["source"]["evaluator_source"]
             and current_source["runtime_source_files"] == scan["source"]["runtime_source_files"],
             "Formal source/evaluator fingerprints changed since the scan")
    _require(current_source["preflight_logic"]["sha256"]
             == scan["source"]["preflight_logic"]["sha256"],
             "A33 preflight logic changed since the scan")
    if cli_source_path is not None:
        _require(current_source.get("preflight_cli", {}).get("sha256")
                 == scan["source"].get("preflight_cli", {}).get("sha256"),
                 "A33 preflight CLI changed since the scan")

    from SpecEmbedding.utils import grouped_retrieval_formal as formal
    from SpecEmbedding.utils.grouped_retrieval_encoding import test_molecules

    runtime_load_started = time.perf_counter()
    runtime = formal._load_runtime(
        checkpoint, input_dir, manifest_path, selection_freeze, device=device,
        graph_cache=graph_cache, params_path=params_path,
    )
    runtime_load_seconds = time.perf_counter() - runtime_load_started
    _validate_runtime_matches_scan(runtime, scan)
    model = runtime["model"]
    _require(not model.training and getattr(model, "graphormer_execution", None) is not None,
             "Loaded selected model is not in formal Graphormer eval mode")
    execution = model.graphormer_execution
    _require(execution.as_dict() == scan["graphormer_execution"],
             "Loaded Graphormer execution settings differ from the scan")
    graph_receipt = runtime["caches"].get("graph_receipt")
    _require(isinstance(graph_receipt, dict)
             and graph_receipt.get("manifest_sha256") == scan["graph_cache"]["manifest"]["sha256"]
             and graph_receipt.get("audit_sha256") == scan["graph_cache"]["audit"]["sha256"],
             "Formal runtime graph cache is not the test cache scanned earlier")
    molecules_started = time.perf_counter()
    molecules = test_molecules(
        runtime["index"], "graphormer", graph_cache=runtime["caches"]["graph"],
        graphormer_settings=runtime["graphormer_settings"],
        graphormer_cache=runtime["graphormer_cache"],
    )
    molecule_dataset_seconds = time.perf_counter() - molecules_started
    critical_batches = scan["plan"].get("critical_batches")
    _require(isinstance(critical_batches, list) and critical_batches,
             "Scan receipt has no selected worst-shape/final test batches")
    _require(runtime["settings"]["mol_batch_size"] == FORMAL_MOLECULE_BATCH_SIZE,
             "Formal runtime changed the fixed 512-molecule settings")
    _require_zero_dataloader_workers(runtime["settings"], source="Formal runtime")

    batch_measurements = []
    max_allocated = max_reserved = 0
    max_task_rss = rss_before["hwm_bytes"]
    for selected in critical_batches:
        indices = list(range(selected["graph_index_start"], selected["graph_index_stop"]))
        preparation_started = time.perf_counter()
        batch = _batch_from_formal_dataset(molecules, indices, runtime["settings"]["mol_batch_size"])
        batch_prepare_seconds = time.perf_counter() - preparation_started
        actual = _actual_batch_summary(
            batch, batch_index=selected["batch_index"], global_start=selected["graph_index_start"],
            settings=execution, n_heads=runtime["model_config"]["graphormer"]["n_heads"],
        )
        for key in ("graphs", "nodes", "edges", "max_graph_nodes", "node_counts_sha256", "edge_counts_sha256"):
            _require(actual[key] == selected[key], f"Loaded test batch differs from scan for {key}")
        actual_plan = actual["chunk_plan"]
        _require(len(actual_plan) == len(selected["chunk_plan"]),
                 "Formal Graphormer planner produced a different number of actual batch chunks")
        for planned, observed in zip(selected["chunk_plan"], actual_plan, strict=True):
            _require(planned == observed,
                     "Formal Graphormer chunk plan differs from the complete scanned batch plan")

        rss_after_prepare = _process_rss_snapshot()
        max_task_rss = max(max_task_rss, rss_after_prepare["hwm_bytes"])
        torch.cuda.synchronize(device)
        allocated_before = int(torch.cuda.memory_allocated(device))
        reserved_before = int(torch.cuda.memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
        started_event = torch.cuda.Event(enable_timing=True)
        ended_event = torch.cuda.Event(enable_timing=True)
        version_before = _model_version_fingerprint(model)
        forward_started = time.perf_counter()
        started_event.record()
        with torch.inference_mode():
            graph_device = batch["mol_graph"].to(device)
            encoded = model.encode_mol(graph_device, normalize=True)
        ended_event.record()
        torch.cuda.synchronize(device)
        forward_wall_seconds = time.perf_counter() - forward_started
        forward_cuda_seconds = float(started_event.elapsed_time(ended_event) / 1000.0)
        _require(isinstance(encoded, torch.Tensor) and encoded.ndim == 2
                 and tuple(encoded.shape) == (len(indices), runtime["final_dim"]),
                 "Selected checkpoint returned an unexpected molecule embedding shape")
        _require(encoded.device.type == "cuda" and not encoded.requires_grad,
                 "Tail encode escaped inference-only CUDA execution")
        version_after = _model_version_fingerprint(model)
        _require(version_before == version_after, "Selected model parameters/buffers changed during forward")
        _require(all(parameter.grad is None for parameter in model.parameters()),
                 "Unexpected parameter gradient appeared during inference-only forward")
        allocated_peak = int(torch.cuda.max_memory_allocated(device))
        reserved_peak = int(torch.cuda.max_memory_reserved(device))
        allocated_after = int(torch.cuda.memory_allocated(device))
        reserved_after = int(torch.cuda.memory_reserved(device))
        max_allocated = max(max_allocated, allocated_peak)
        max_reserved = max(max_reserved, reserved_peak)
        rss_after_forward = _process_rss_snapshot()
        max_task_rss = max(max_task_rss, rss_after_forward["hwm_bytes"])
        batch_measurements.append({
            "batch_index": selected["batch_index"],
            "graph_index_start": selected["graph_index_start"],
            "graph_index_stop": selected["graph_index_stop"],
            "critical_reasons": selected["critical_reasons"],
            "graphs": len(indices),
            "nodes": actual["nodes"],
            "edges": actual["edges"],
            "max_graph_nodes": actual["max_graph_nodes"],
            "chunk_plan": actual_plan,
            "batch_prepare_seconds_including_graphormer_relations": batch_prepare_seconds,
            "encode_path_wall_seconds_including_h2d_and_chunk_forwards": forward_wall_seconds,
            "encode_path_cuda_event_seconds_including_h2d_and_chunk_forwards": forward_cuda_seconds,
            "cuda_memory": {
                "allocated_before_bytes": allocated_before,
                "reserved_before_bytes": reserved_before,
                "peak_allocated_bytes": allocated_peak,
                "peak_reserved_bytes": reserved_peak,
                "allocated_after_bytes": allocated_after,
                "reserved_after_bytes": reserved_after,
            },
            "embedding_shape_only": list(encoded.shape),
            "embedding_values_written": False,
            "weights_updated": False,
            "optimizer_created": False,
            "backward_called": False,
            "scores_or_rankings_created": False,
        })
        del encoded, graph_device, batch

    post_binding_started = time.perf_counter()
    after_binding = formal._binding_fingerprints(
        runtime["index_path"], runtime["manifest_path"], runtime["input_receipt"], checkpoint,
        Path(checkpoint).resolve().parent / "alignment_selection.json", selection_freeze,
        settings_receipt=runtime["settings_receipt"], caches=runtime["caches"],
        source=formal.formal_source_provenance(), evaluator=formal.evaluator_provenance(),
        simulation_profile=runtime.get("simulation_profile"),
    )
    post_binding_seconds = time.perf_counter() - post_binding_started
    _require(after_binding == runtime["binding"],
             "Formal checkpoint/input/cache/source binding changed during the CUDA tail measurement")
    _require(_canonical_source_binding(expected_source_commit, cli_source_path) == current_source,
             "Formal/preflight source fingerprints changed during the CUDA tail measurement")
    rss_after = _process_rss_snapshot()
    max_task_rss = max(max_task_rss, rss_after["hwm_bytes"])
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "measure-cuda",
        "state": "complete_selected_checkpoint_forward_measurement",
        "preflight_only": True,
        "formal_result": False,
        "test_used_for_selection": False,
        "retrieval_scores_written": False,
        "rankings_written": False,
        "candidate_type": candidate_type,
        "scan_receipt": {"path": str(Path(scan_receipt_path).resolve()), "sha256": scan_sha},
        "checkpoint": runtime["binding"]["checkpoint"],
        "checkpoint_sha256_verified_by_formal_load": True,
        "selection": runtime["binding"]["selection"],
        "selection_freeze": runtime["freeze_receipt"],
        "input_binding": runtime["binding"],
        "source_commit_expected": expected_source_commit,
        "source": {
            "formal_source": runtime["source"],
            "evaluator_source": runtime["evaluator"],
            "preflight_logic": scan["source"]["preflight_logic"],
            "preflight_cli": scan["source"].get("preflight_cli"),
        },
        "device": {**gpu_identity, "uuid": cuda_uuid, "name": torch.cuda.get_device_name(device)},
        "settings": runtime["settings"],
        "graphormer_execution": execution.as_dict(),
        "critical_batches": batch_measurements,
        "cuda_memory_global_peak": {
            "allocated_bytes": max_allocated,
            "reserved_bytes": max_reserved,
            "scope": "maximum over measured critical test molecule batches after selected model load",
        },
        "host_memory": {
            "source": "/proc/self/status VmRSS/VmHWM for the single zero-worker payload process",
            "before_formal_load": rss_before,
            "after_measurement": rss_after,
            "observed_process_hwm_bytes": max_task_rss,
            "task_rss_source": guard["task_rss_source"],
            "task_rss_terminal_receipt": storage["memory_supervisor_receipt"],
            "task_rss_terminal_receipt_available_after_exit": True,
        },
        "resource_context": {"outer_memory_guard": guard, "storage": storage},
        "timings_seconds": {
            "formal_index_checkpoint_cache_model_load": runtime_load_seconds,
            "molecule_dataset_construction": molecule_dataset_seconds,
            "per_batch": [{
                "batch_index": row["batch_index"],
                "batch_prepare": row["batch_prepare_seconds_including_graphormer_relations"],
                "encode_wall": row["encode_path_wall_seconds_including_h2d_and_chunk_forwards"],
                "encode_cuda_event": row["encode_path_cuda_event_seconds_including_h2d_and_chunk_forwards"],
            } for row in batch_measurements],
            "post_measurement_full_binding_verification": post_binding_seconds,
            "total": time.perf_counter() - wall_started,
        },
        "execution_contract": {
            "model_eval": True,
            "torch_inference_mode": True,
            "optimizer_created": False,
            "backward_called": False,
            "weights_updated": False,
            "molecule_embeddings_persisted": False,
            "scores_created": False,
            "rankings_created": False,
            "batch_size_changed": False,
            "graphormer_pair_budget_changed": False,
            "cpu_fallback_or_retry": False,
        },
        "limitations": [
            "Only scan-selected critical test batches were forwarded; this is a resource preflight, not a complete prediction pass",
            "The scan receipt records the full offset-array plan hash and the measured critical shapes, not every batch row",
            "CUDA peak memory is specific to this device, current driver/runtime, relation cache, and loaded process state",
            "No measured peak is an OOM guarantee; external task RSS/headroom evidence is in the linked supervisor terminal receipt",
        ],
    }


def write_receipt(output_dir: str | Path, receipt: Mapping[str, Any]) -> Path:
    """Create a new standalone external audit directory and its exclusive receipt."""

    root = Path(output_dir).expanduser().resolve()
    _require(not root.exists(), f"Refusing an existing A33 tail audit output: {root}")
    root.mkdir(parents=True, exist_ok=False)
    path = root / "receipt.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(receipt), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return path


__all__ = [
    "FORMAL_MOLECULE_BATCH_SIZE",
    "FORMAL_TEST_QUERIES",
    "SCHEMA_VERSION",
    "measure_grouped_test_tail_cuda",
    "scan_grouped_test_tail",
    "scan_offset_arrays",
    "sha256_file",
    "validate_output_storage_context",
    "verify_outer_memory_guard",
    "write_receipt",
]
