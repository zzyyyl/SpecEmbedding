"""Small stdlib-only fixtures for the bounded graph cache probe."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import SpecEmbedding.utils.graphormer_cache_bounds as bounds
from SpecEmbedding.utils.graphormer_cache_bounds import (
    MAX_IO_CHUNK_BYTES,
    scan_graph_cache_bounds,
    write_graph_cache_bounds_probe,
)

_RAW_SCHEMA = {
    "x": ("x.bin", "|u1", 1),
    "edge_index": ("edge_index.bin", "<i4", 4),
    "edge_attr": ("edge_attr.bin", "|u1", 1),
    "graph_size_features": ("graph_size_features.bin", "<f4", 4),
    "node_ptr": ("node_ptr.bin", "<i8", 8),
    "edge_ptr": ("edge_ptr.bin", "<i8", 8),
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _offsets(counts: list[int]) -> list[int]:
    result = [0]
    for count in counts:
        result.append(result[-1] + count)
    return result


def _write_cache(root: Path, *, node_counts: list[int] | None = None,
                 edge_counts: list[int] | None = None, x_rows_override: int | None = None,
                 audit_manifest_sha: str | None = None) -> dict:
    node_counts = node_counts or [1, 3, 2, 1, 4]
    edge_counts = edge_counts or [0, 2, 0, 1, 3]
    if len(node_counts) != len(edge_counts):
        raise ValueError("fixture graph count differs")
    graph_count = len(node_counts)
    node_total = sum(node_counts)
    edge_total = sum(edge_counts)
    x_rows = node_total if x_rows_override is None else x_rows_override

    # Payload contents are intentionally opaque bytes. The probe should verify
    # their declared size and hash without interpreting tensor values.
    payloads = {
        "x": bytes([0xFE]) * (x_rows * 6),
        "edge_index": bytes([0xFD]) * (edge_total * 2 * 4),
        "edge_attr": bytes([0xFC]) * (edge_total * 3),
        "graph_size_features": bytes([0xFB]) * (graph_count * 2 * 4),
        "node_ptr": b"".join(value.to_bytes(8, "little", signed=True) for value in _offsets(node_counts)),
        "edge_ptr": b"".join(value.to_bytes(8, "little", signed=True) for value in _offsets(edge_counts)),
    }
    provenance = {
        "molecules": graph_count,
        "molecule_order_sha256": "1" * 64,
        "index_sha256": "2" * 64,
        "dataset_manifest_sha256": "3" * 64,
        "graph_policy": "rdkit_sanitized",
        "graph_source_sha256": "4" * 64,
        "versions": {"rdkit": "synthetic", "torch": "synthetic", "torch-geometric": "synthetic"},
    }
    shapes = {
        "x": [x_rows, 6],
        "edge_index": [edge_total, 2],
        "edge_attr": [edge_total, 3],
        "graph_size_features": [graph_count, 2],
        "node_ptr": [graph_count + 1],
        "edge_ptr": [graph_count + 1],
    }
    files = {}
    for name, (filename, dtype, _) in _RAW_SCHEMA.items():
        path = root / filename
        path.write_bytes(payloads[name])
        files[name] = {
            "filename": filename,
            "dtype": dtype,
            "shape": shapes[name],
            "bytes": len(payloads[name]),
            "sha256": _sha(payloads[name]),
        }
    manifest = {
        "schema_version": 1,
        "state": "built_pending_full_audit",
        "provenance": provenance,
        "files": files,
        "build_seconds": 0.0,
        "cache_source_sha256": "5" * 64,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    (root / "manifest.json").write_bytes(manifest_bytes)
    audit = {
        "state": "complete_full_graph_tensor_audit",
        "manifest_sha256": audit_manifest_sha or _sha(manifest_bytes),
        "provenance": provenance,
        "audited_molecules": graph_count,
        "audit_seconds": 0.0,
    }
    (root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return manifest


class GraphormerCacheBoundsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _cache(self, name: str = "cache", **kwargs) -> Path:
        root = self.root / name
        root.mkdir()
        _write_cache(root, **kwargs)
        return root

    def test_cross_chunk_boundary_and_opaque_payloads(self) -> None:
        cache = self._cache()
        original_open = Path.open

        def forbid_payload_open(path: Path, *args, **kwargs):
            if path.name in {"x.bin", "edge_index.bin", "edge_attr.bin", "graph_size_features.bin"}:
                raise AssertionError(f"tensor payload must not be opened: {path.name}")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", new=forbid_payload_open):
            receipt = scan_graph_cache_bounds(cache, allow_synthetic_for_tests=True, chunk_bytes=16)

        self.assertEqual(receipt["state"], "complete_train_graph_cache_bounds")
        self.assertFalse(receipt["formal_result"])
        self.assertEqual(receipt["graph_count"], 5)
        self.assertTrue(receipt["synthetic_only"])
        self.assertEqual(receipt["max_nodes"], 4)
        self.assertEqual(receipt["max_edges"], 3)
        # Per-graph maximum is the last graph: 48*4 + 40*3 + 8 = 320.
        self.assertEqual(receipt["max_raw_tensor_bytes"], 320)
        self.assertEqual(receipt["raw_tensor_cache_20000_bytes"], 6_400_000)
        self.assertEqual(receipt["input_file_receipts"]["x.bin"]["sha256"],
                         receipt["input_file_receipts"]["x.bin"]["declared_sha256"])
        self.assertFalse(receipt["input_file_receipts"]["x.bin"]["fresh_sha256_verified"])
        self.assertTrue(receipt["input_file_receipts"]["node_ptr.bin"]["fresh_sha256_verified"])
        self.assertTrue(receipt["before_after_fingerprint_match"])
        self.assertEqual(receipt["scan_chunk_bytes"], 16)
        self.assertLessEqual(receipt["scan_chunk_bytes"], MAX_IO_CHUNK_BYTES)

    def test_rejects_duplicate_node_offset(self) -> None:
        cache = self._cache(node_counts=[1, 0, 2], edge_counts=[0, 0, 1])
        with self.assertRaisesRegex(ValueError, "node_ptr must increase"):
            scan_graph_cache_bounds(cache, allow_synthetic_for_tests=True, chunk_bytes=8)

    def test_rejects_negative_offset(self) -> None:
        cache = self._cache(node_counts=[1, -1, 2], edge_counts=[0, 0, 1])
        with self.assertRaisesRegex(ValueError, "node_ptr must increase"):
            scan_graph_cache_bounds(cache, allow_synthetic_for_tests=True, chunk_bytes=8)

    def test_rejects_terminal_offset_mismatch(self) -> None:
        cache = self._cache(x_rows_override=12)
        with self.assertRaisesRegex(ValueError, "terminal offset .* does not match x rows"):
            scan_graph_cache_bounds(cache, allow_synthetic_for_tests=True, chunk_bytes=24)

    def test_rejects_pointer_sha_mismatch(self) -> None:
        cache = self.root / "bad_pointer_sha"
        cache.mkdir()
        _write_cache(cache)
        pointer = cache / "node_ptr.bin"
        original = pointer.read_bytes()
        pointer.write_bytes(bytes([original[0] ^ 0x01]) + original[1:])
        with self.assertRaisesRegex(ValueError, "pointer full SHA-256 does not match manifest: node_ptr.bin"):
            scan_graph_cache_bounds(cache, allow_synthetic_for_tests=True)

    def test_rejects_audit_bound_to_wrong_manifest(self) -> None:
        cache = self.root / "bad_audit"
        cache.mkdir()
        _write_cache(cache, audit_manifest_sha="f" * 64)
        with self.assertRaisesRegex(ValueError, "audit is bound to a different manifest"):
            scan_graph_cache_bounds(cache, allow_synthetic_for_tests=True)

    def test_rejects_change_between_before_and_after_fingerprints(self) -> None:
        cache = self._cache()
        original_scan = bounds._scan_pointer_pairs

        def mutate_payload_after_scan(*args, **kwargs):
            result = original_scan(*args, **kwargs)
            path = cache / "x.bin"
            payload = path.read_bytes()
            path.write_bytes(payload + b"x")
            return result

        with patch.object(bounds, "_scan_pointer_pairs", side_effect=mutate_payload_after_scan):
            with self.assertRaisesRegex(ValueError, "changed between before/after fingerprints: x.bin"):
                scan_graph_cache_bounds(cache, allow_synthetic_for_tests=True)

    def test_rejects_synthetic_count_without_explicit_test_override(self) -> None:
        cache = self._cache()
        with self.assertRaisesRegex(ValueError, "Formal train graph cache must contain"):
            scan_graph_cache_bounds(cache)

    def test_output_directory_is_exclusive_and_receipt_is_written(self) -> None:
        cache = self._cache()
        existing = self.root / "existing"
        existing.mkdir()
        marker = existing / "keep.txt"
        marker.write_text("preserve", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Refusing an existing output directory"):
            write_graph_cache_bounds_probe(cache, existing, allow_synthetic_for_tests=True)
        self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

        output = self.root / "new_output"
        receipt = write_graph_cache_bounds_probe(
            cache, output, allow_synthetic_for_tests=True, chunk_bytes=16)
        saved = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["manifest_sha256"], receipt["manifest_sha256"])
        self.assertEqual(saved["raw_tensor_cache_20000_bytes"], 6_400_000)


if __name__ == "__main__":
    unittest.main()
