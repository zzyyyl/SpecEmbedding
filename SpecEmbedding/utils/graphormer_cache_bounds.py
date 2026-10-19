"""Bounded, read-only size audit for the raw molecule graph cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
import time
from pathlib import Path
from typing import Any

FORMAL_TRAIN_MOLECULE_COUNT = 5_711_753
MAX_IO_CHUNK_BYTES = 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
HASH_CHUNK_BYTES = 1024 * 1024
SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")

_RAW_FILE_SCHEMA = {
    "x": ("x.bin", "|u1"),
    "edge_index": ("edge_index.bin", "<i4"),
    "edge_attr": ("edge_attr.bin", "|u1"),
    "graph_size_features": ("graph_size_features.bin", "<f4"),
    "node_ptr": ("node_ptr.bin", "<i8"),
    "edge_ptr": ("edge_ptr.bin", "<i8"),
}
_ITEMSIZE = {"|u1": 1, "<i4": 4, "<f4": 4, "<i8": 8}
_LRU_ENTRIES_PER_CACHE = 10_000
_LRU_CACHE_COUNT = 2
_POINTER_FILE_NAMES = {"node_ptr.bin", "edge_ptr.bin"}
_PAYLOAD_FILE_NAMES = {"x.bin", "edge_index.bin", "edge_attr.bin", "graph_size_features.bin"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _exact_int(value: Any, *, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _stat_fingerprint(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _lstat_regular_file(path: Path) -> tuple[int, int, int, int, int]:
    try:
        value = path.lstat()
    except OSError as exc:
        raise ValueError(f"Cannot stat input file {path.name}: {exc}") from exc
    _require(stat.S_ISREG(value.st_mode), f"Input must be a regular, non-symlink file: {path.name}")
    return _stat_fingerprint(value)


def _read_small_json(path: Path) -> tuple[bytes, dict[str, Any]]:
    before = _lstat_regular_file(path)
    try:
        with path.open("rb") as handle:
            _require(_stat_fingerprint(os.fstat(handle.fileno())) == before,
                     f"Input changed while opening {path.name}")
            raw = handle.read(MAX_METADATA_BYTES + 1)
            _require(len(raw) <= MAX_METADATA_BYTES,
                     f"Metadata file exceeds {MAX_METADATA_BYTES} bytes: {path.name}")
            _require(not handle.read(1), f"Metadata file exceeds {MAX_METADATA_BYTES} bytes: {path.name}")
            _require(_stat_fingerprint(os.fstat(handle.fileno())) == before
                     and _lstat_regular_file(path) == before,
                     f"Input changed while reading {path.name}")
    except OSError as exc:
        raise ValueError(f"Cannot read metadata file {path.name}: {exc}") from exc
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON metadata: {path.name}") from exc
    _require(isinstance(value, dict), f"Metadata root must be an object: {path.name}")
    return raw, value


def _fingerprint_file(path: Path) -> dict[str, Any]:
    """Hash a file using bounded reads and reject changes during that pass."""
    before = _lstat_regular_file(path)
    digest = hashlib.sha256()
    bytes_seen = 0
    try:
        with path.open("rb") as handle:
            _require(_stat_fingerprint(os.fstat(handle.fileno())) == before,
                     f"Input changed while opening {path.name}")
            while True:
                block = handle.read(HASH_CHUNK_BYTES)
                if not block:
                    break
                _require(len(block) <= HASH_CHUNK_BYTES, "Internal hash read exceeded its bound")
                digest.update(block)
                bytes_seen += len(block)
            _require(_stat_fingerprint(os.fstat(handle.fileno())) == before
                     and _lstat_regular_file(path) == before,
                     f"Input changed while hashing {path.name}")
    except OSError as exc:
        raise ValueError(f"Cannot hash input file {path.name}: {exc}") from exc
    _require(bytes_seen == before[2], f"Input size changed while hashing {path.name}")
    return {
        "size_bytes": bytes_seen,
        "sha256": digest.hexdigest(),
        "_stat_fingerprint": before,
    }


def _stat_file(path: Path) -> dict[str, Any]:
    """Capture size and stable filesystem identity without opening payload bytes."""
    fingerprint = _lstat_regular_file(path)
    return {"size_bytes": fingerprint[2], "_stat_fingerprint": fingerprint}


def _shape(entry: Any, *, name: str) -> list[int]:
    _require(isinstance(entry, dict), f"Missing graph cache file entry: {name}")
    shape = entry.get("shape")
    _require(isinstance(shape, list) and all(_exact_int(value) for value in shape),
             f"Invalid shape in graph cache manifest: {name}")
    return shape


def _validate_manifest(manifest: dict[str, Any], *, allow_synthetic_for_tests: bool) -> tuple[int, dict[str, Any]]:
    _require(type(manifest.get("schema_version")) is int
             and manifest.get("schema_version") == SCHEMA_VERSION
             and manifest.get("state") == "built_pending_full_audit",
             "Unsupported or incomplete graph cache manifest")
    provenance = manifest.get("provenance")
    _require(isinstance(provenance, dict), "Graph cache manifest is missing provenance")
    graph_count = provenance.get("molecules")
    _require(_exact_int(graph_count, minimum=1), "Invalid molecule count in graph cache provenance")
    if not allow_synthetic_for_tests:
        _require(graph_count == FORMAL_TRAIN_MOLECULE_COUNT,
                 f"Formal train graph cache must contain {FORMAL_TRAIN_MOLECULE_COUNT} molecules")
    _require(provenance.get("graph_policy") == "rdkit_sanitized",
             "Graph cache provenance must use graph_policy=rdkit_sanitized")
    _require(_valid_sha256(manifest.get("cache_source_sha256")),
             "Invalid graph cache source fingerprint in manifest")

    files = manifest.get("files")
    _require(isinstance(files, dict) and set(files) == set(_RAW_FILE_SCHEMA),
             "Graph cache manifest file set changed")
    for name, (filename, dtype) in _RAW_FILE_SCHEMA.items():
        entry = files[name]
        _require(isinstance(entry, dict) and entry.get("filename") == filename
                 and entry.get("dtype") == dtype and _exact_int(entry.get("bytes"))
                 and _valid_sha256(entry.get("sha256")),
                 f"Invalid graph cache file receipt: {name}")
        shape = _shape(entry, name=name)
        expected_rank = 1 if name.endswith("_ptr") else 2
        _require(len(shape) == expected_rank, f"Invalid graph cache shape rank: {name}")
        itemsize = _ITEMSIZE[dtype]
        expected_bytes = itemsize
        for dimension in shape:
            expected_bytes *= dimension
        _require(entry["bytes"] == expected_bytes,
                 f"Declared graph cache byte count does not match shape: {name}")

    shapes = {name: _shape(files[name], name=name) for name in _RAW_FILE_SCHEMA}
    _require(shapes["node_ptr"] == [graph_count + 1]
             and shapes["edge_ptr"] == [graph_count + 1],
             "node_ptr and edge_ptr must each have graph_count + 1 entries")
    _require(shapes["x"][0] > 0 and shapes["x"][1] == 6,
             "Graph cache x schema must be [total_nodes, 6]")
    _require(shapes["edge_index"][1] == 2 and shapes["edge_attr"][1] == 3
             and shapes["edge_index"][0] == shapes["edge_attr"][0],
             "Graph cache edge tensor schemas are inconsistent")
    _require(shapes["graph_size_features"] == [graph_count, 2],
             "Graph cache graph_size_features schema must be [graph_count, 2]")
    return graph_count, files


def _validate_audit(audit: dict[str, Any], *, manifest: dict[str, Any], manifest_sha256: str,
                    graph_count: int) -> None:
    _require(audit.get("state") == "complete_full_graph_tensor_audit",
             "Graph cache does not have a complete full tensor audit")
    _require(audit.get("manifest_sha256") == manifest_sha256,
             "Graph cache audit is bound to a different manifest")
    _require(audit.get("provenance") == manifest["provenance"],
             "Graph cache audit provenance does not match the manifest")
    _require(_exact_int(audit.get("audited_molecules"), minimum=1)
             and audit.get("audited_molecules") == graph_count,
             "Graph cache audit does not cover every molecule")


def _iter_int64_values(path: Path, *, expected_count: int, chunk_bytes: int):
    seen = 0
    try:
        with path.open("rb") as handle:
            while True:
                block = handle.read(chunk_bytes)
                if not block:
                    break
                _require(len(block) <= MAX_IO_CHUNK_BYTES and len(block) % 8 == 0,
                         f"Invalid bounded int64 block in {path.name}")
                for (value,) in struct.iter_unpack("<q", block):
                    seen += 1
                    yield value
    except OSError as exc:
        raise ValueError(f"Cannot scan pointer file {path.name}: {exc}") from exc
    _require(seen == expected_count,
             f"Pointer entry count mismatch in {path.name}: expected {expected_count}, saw {seen}")


def _scan_pointer_pairs(node_path: Path, edge_path: Path, *, graph_count: int,
                         total_nodes: int, total_edges: int, chunk_bytes: int) -> tuple[int, int, int]:
    _require(type(chunk_bytes) is int and 8 <= chunk_bytes <= MAX_IO_CHUNK_BYTES and chunk_bytes % 8 == 0,
             f"Pointer scan chunk must be a multiple of 8 between 8 and {MAX_IO_CHUNK_BYTES} bytes")
    node_values = _iter_int64_values(node_path, expected_count=graph_count + 1, chunk_bytes=chunk_bytes)
    edge_values = _iter_int64_values(edge_path, expected_count=graph_count + 1, chunk_bytes=chunk_bytes)
    sentinel = object()
    previous_node = previous_edge = None
    maximum_nodes = maximum_edges = maximum_payload = 0
    index = 0
    while True:
        node_offset = next(node_values, sentinel)
        edge_offset = next(edge_values, sentinel)
        if node_offset is sentinel and edge_offset is sentinel:
            break
        _require(node_offset is not sentinel and edge_offset is not sentinel,
                 "node_ptr and edge_ptr entry counts differ")
        if index == 0:
            _require(node_offset == edge_offset == 0,
                     "node_ptr and edge_ptr must both start at zero")
        else:
            node_count = node_offset - previous_node
            edge_count = edge_offset - previous_edge
            _require(node_count > 0, f"node_ptr must increase at graph {index - 1}")
            _require(edge_count >= 0, f"edge_ptr must be monotone at graph {index - 1}")
            maximum_nodes = max(maximum_nodes, node_count)
            maximum_edges = max(maximum_edges, edge_count)
            maximum_payload = max(maximum_payload, 48 * node_count + 40 * edge_count + 8)
        previous_node, previous_edge = node_offset, edge_offset
        index += 1

    _require(index == graph_count + 1, "Pointer scan did not cover graph_count + 1 entries")
    _require(previous_node == total_nodes,
             f"node_ptr terminal offset {previous_node} does not match x rows {total_nodes}")
    _require(previous_edge == total_edges,
             f"edge_ptr terminal offset {previous_edge} does not match edge tensor rows {total_edges}")
    return maximum_nodes, maximum_edges, maximum_payload


def _collect_fingerprints(root: Path, names: list[str]) -> dict[str, dict[str, Any]]:
    fingerprints = {}
    for name in names:
        path = root / name
        if name in _PAYLOAD_FILE_NAMES:
            fingerprints[name] = _stat_file(path)
        else:
            fingerprints[name] = _fingerprint_file(path)
    return fingerprints


def _public_file_receipts(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]],
                          files: dict[str, Any]) -> dict[str, dict[str, Any]]:
    receipts: dict[str, dict[str, Any]] = {}
    for name in before:
        first, last = before[name], after[name]
        _require(first == last, f"Graph cache input changed between before/after fingerprints: {name}")
        receipt: dict[str, Any] = {
            "size_bytes": first["size_bytes"],
            "fingerprint_stable_before_after": True,
        }
        raw_name = next((key for key, (filename, _) in _RAW_FILE_SCHEMA.items() if filename == name), None)
        if raw_name is not None:
            receipt["declared_size_bytes"] = files[raw_name]["bytes"]
            receipt["declared_sha256"] = files[raw_name]["sha256"]
        if name in _PAYLOAD_FILE_NAMES:
            receipt.update({
                "sha256": files[raw_name]["sha256"],
                "sha256_source": "manifest.json bound to complete_full_graph_tensor_audit",
                "fresh_sha256_verified": False,
            })
        else:
            receipt.update({
                "sha256": first["sha256"],
                "sha256_source": "fresh bounded SHA-256 before and after pointer scan",
                "fresh_sha256_verified": True,
            })
        receipts[name] = receipt
    return receipts


def scan_graph_cache_bounds(graph_cache_directory: str | os.PathLike[str], *,
                            allow_synthetic_for_tests: bool = False,
                            chunk_bytes: int = MAX_IO_CHUNK_BYTES) -> dict[str, Any]:
    """Verify a graph cache and scan its int64 offsets with bounded memory.

    ``allow_synthetic_for_tests`` is an explicit escape hatch for small synthetic
    fixtures. Formal probes must leave it false, which enforces the complete
    5,711,753-molecule train cache count.
    """
    _require(type(allow_synthetic_for_tests) is bool, "Synthetic test override must be a boolean")
    started = time.monotonic()
    root = Path(graph_cache_directory).expanduser().resolve(strict=True)
    _require(root.is_dir(), "--graph-cache must name a directory")
    manifest_raw, manifest = _read_small_json(root / "manifest.json")
    audit_raw, audit = _read_small_json(root / "audit.json")
    manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
    audit_sha256 = hashlib.sha256(audit_raw).hexdigest()
    graph_count, files = _validate_manifest(manifest, allow_synthetic_for_tests=allow_synthetic_for_tests)
    _validate_audit(audit, manifest=manifest, manifest_sha256=manifest_sha256, graph_count=graph_count)

    names = ["manifest.json", "audit.json"] + [entry[0] for entry in _RAW_FILE_SCHEMA.values()]
    before = _collect_fingerprints(root, names)
    _require(before["manifest.json"]["sha256"] == manifest_sha256
             and before["audit.json"]["sha256"] == audit_sha256,
             "Graph cache metadata changed while it was being loaded")
    for name, (filename, _) in _RAW_FILE_SCHEMA.items():
        observed = before[filename]
        declared = files[name]
        _require(observed["size_bytes"] == declared["bytes"],
                 f"Graph cache file size does not match manifest: {filename}")
        if filename in _POINTER_FILE_NAMES:
            _require(observed["sha256"] == declared["sha256"],
                     f"Graph cache pointer full SHA-256 does not match manifest: {filename}")

    shapes = {name: _shape(files[name], name=name) for name in _RAW_FILE_SCHEMA}
    maximum_nodes, maximum_edges, maximum_payload = _scan_pointer_pairs(
        root / "node_ptr.bin", root / "edge_ptr.bin", graph_count=graph_count,
        total_nodes=shapes["x"][0], total_edges=shapes["edge_index"][0], chunk_bytes=chunk_bytes)

    after = _collect_fingerprints(root, names)
    receipts = _public_file_receipts(before, after, files)
    _require(receipts["manifest.json"]["sha256"] == manifest_sha256
             and receipts["audit.json"]["sha256"] == audit_sha256,
             "Graph cache metadata changed during pointer scan")

    cache_payload_bound = maximum_payload * _LRU_ENTRIES_PER_CACHE * _LRU_CACHE_COUNT
    elapsed = time.monotonic() - started
    return {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_train_graph_cache_bounds",
        "formal_result": False,
        "synthetic_only": allow_synthetic_for_tests,
        "diagnostic_class": "nonformal_cpu_diagnostic",
        "cache_directory": str(root),
        "manifest_sha256": manifest_sha256,
        "audit_sha256": audit_sha256,
        "graph_count": graph_count,
        "node_ptr_sha256": receipts["node_ptr.bin"]["sha256"],
        "edge_ptr_sha256": receipts["edge_ptr.bin"]["sha256"],
        "max_nodes": maximum_nodes,
        "max_edges": maximum_edges,
        "max_raw_tensor_bytes": maximum_payload,
        "raw_tensor_cache_20000_bytes": cache_payload_bound,
        "raw_tensor_cache_10000_each_bytes": maximum_payload * _LRU_ENTRIES_PER_CACHE,
        "raw_tensor_payload_formula": "48 * N + 40 * E + 8; maximum evaluated per graph",
        "cache_schema": {
            name: {"dtype": files[name]["dtype"], "shape": shapes[name],
                  "bytes": files[name]["bytes"]}
            for name in _RAW_FILE_SCHEMA
        },
        "scan_chunk_bytes": chunk_bytes,
        "input_file_receipts": receipts,
        "before_after_fingerprint_match": True,
        "payload_sha256_policy": (
            "Payload SHA-256 values are inherited from manifest.json and its bound complete audit; "
            "payload bytes are not freshly read or rehashed by this probe."
        ),
        "limitations": [
            "The four tensor payload files are checked by schema, declared byte count, and before/after stat identity only; their contents are not read, decoded, or memory-mapped.",
            "Payload SHA-256 declarations are inherited from the manifest bound to the complete audit and are not freshly verified by this probe.",
            "The 20,000-entry estimate covers raw tensor payload bytes only; Python objects, allocator fragmentation, and container overhead are excluded.",
            "This receipt is a nonformal CPU diagnostic and does not establish a complete RSS hard bound.",
        ],
        "elapsed_seconds": elapsed,
    }


def write_graph_cache_bounds_probe(graph_cache_directory: str | os.PathLike[str],
                                   output_directory: str | os.PathLike[str], *,
                                   allow_synthetic_for_tests: bool = False,
                                   chunk_bytes: int = MAX_IO_CHUNK_BYTES) -> dict[str, Any]:
    """Scan a cache and write ``receipt.json`` into a new exclusive directory."""
    output = Path(output_directory).expanduser().resolve(strict=False)
    _require(not output.exists(), f"Refusing an existing output directory: {output}")
    cache = Path(graph_cache_directory).expanduser().resolve(strict=True)
    _require(output != cache and cache not in output.parents,
             "Output directory must not be the graph cache or inside it")
    receipt = scan_graph_cache_bounds(
        cache, allow_synthetic_for_tests=allow_synthetic_for_tests, chunk_bytes=chunk_bytes)
    output.mkdir(parents=True, exist_ok=False)
    try:
        with (output / "receipt.json").open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise ValueError(f"Cannot write new graph cache bounds receipt: {exc}") from exc
    return receipt


__all__ = [
    "FORMAL_TRAIN_MOLECULE_COUNT",
    "MAX_IO_CHUNK_BYTES",
    "scan_graph_cache_bounds",
    "write_graph_cache_bounds_probe",
]
