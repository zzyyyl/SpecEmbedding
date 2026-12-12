"""Small synthetic checks for the disk-backed structure vector bank."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from SpecEmbedding.utils.structure_library_vector_bank import (
    EMBEDDING_DIM,
    MANIFEST_BUDGET_BYTES,
    StructureLibraryVectorBank,
    build_structure_library_vector_bank,
)

MODEL_SHA = "a" * 64
SPEC_SHA = "b" * 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StructureLibraryVectorBankTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="vector-bank-")
        self.root = Path(self.temp.name)
        self.source = self.root / "source.sqlite"
        self.source.write_bytes(b"pinned synthetic source\n")
        self.output = self.root / "bank"
        self.output.mkdir()
        self.rows = ((1, "M0"), (3, "M1"), (9, "M2"), (12, "M3"))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def build(self, *, encode=None, rows=None, chunk_rows=2, max_disk_bytes=None):
        calls = []

        def default_encoder(smiles):
            calls.append(tuple(smiles))
            vectors = np.zeros((len(smiles), EMBEDDING_DIM), dtype=np.float32)
            for row, value in enumerate(smiles):
                vectors[row, int(value[1:])] = 1.0
            return vectors

        callback = default_encoder if encode is None else encode
        values = self.rows if rows is None else rows
        disk_budget = (
            len(values) * EMBEDDING_DIM * 4 + len(values) * 8 + MANIFEST_BUDGET_BYTES
            if max_disk_bytes is None
            else max_disk_bytes
        )
        receipt = build_structure_library_vector_bank(
            self.output, self.source, iter(values), callback,
            expected_row_count=len(values), expected_source_sha256=_sha(self.source),
            expected_model_sha256=MODEL_SHA, expected_encoder_spec_sha256=SPEC_SHA,
            chunk_rows=chunk_rows,
            max_disk_bytes=disk_budget,
        )
        return receipt, calls

    def reader(self, receipt, *, max_rows=3):
        return StructureLibraryVectorBank(
            self.output,
            expected_manifest_sha256=receipt["manifest_sha256"],
            expected_source_sha256=_sha(self.source),
            expected_model_sha256=MODEL_SHA,
            expected_encoder_spec_sha256=SPEC_SHA,
            expected_row_count=len(self.rows),
            max_read_rows=max_rows,
        )

    def test_bounded_chunk_build_and_requested_order_readback(self) -> None:
        receipt, calls = self.build()
        self.assertEqual(calls, [("M0", "M1"), ("M2", "M3")])
        with self.reader(receipt) as bank:
            vectors = bank.read_rows([12, 1, 9])
            self.assertEqual(vectors.dtype.str, "<f4")
            self.assertTrue(vectors.flags.c_contiguous)
            self.assertEqual(np.argmax(vectors, axis=1).tolist(), [3, 0, 2])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                bank.read_rows([1, 1])
            with self.assertRaisesRegex(KeyError, "absent"):
                bank.read_rows([1000])
            with self.assertRaisesRegex(ValueError, "limit"):
                bank.read_rows([1, 3, 9, 12])

    def test_invalid_encoder_output_leaves_no_manifest_or_data(self) -> None:
        def bad_encoder(smiles):
            return np.ones((len(smiles), EMBEDDING_DIM), dtype=np.float64)

        with self.assertRaisesRegex(ValueError, "float32"):
            self.build(encode=bad_encoder)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_disk_budget_rejected_before_encoding(self) -> None:
        calls = []

        def encoder(smiles):
            calls.append(smiles)
            return np.ones((len(smiles), EMBEDDING_DIM), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "max_disk_bytes"):
            self.build(encode=encoder, max_disk_bytes=1)
        self.assertEqual(calls, [])
        self.assertEqual(list(self.output.iterdir()), [])

    def test_preexisting_artifact_is_never_overwritten(self) -> None:
        vector_path = self.output / "molecule_vectors.f32"
        sentinel = b"preserve existing artifact"
        vector_path.write_bytes(sentinel)

        with self.assertRaises(FileExistsError):
            self.build()

        self.assertEqual(vector_path.read_bytes(), sentinel)
        self.assertEqual([path.name for path in self.output.iterdir()], [vector_path.name])

    def test_source_order_and_count_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly ascending"):
            self.build(rows=((3, "M0"), (2, "M1")))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_source_mutation_during_encode_fails_closed(self) -> None:
        calls = 0

        def mutating_encoder(smiles):
            nonlocal calls
            calls += 1
            if calls == 1:
                self.source.write_bytes(b"changed source\n")
            result = np.zeros((len(smiles), EMBEDDING_DIM), dtype=np.float32)
            result[:, 0] = 1.0
            return result

        with self.assertRaisesRegex(ValueError, "source file SHA-256 mismatch"):
            self.build(encode=mutating_encoder, chunk_rows=1)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_manifest_and_both_artifact_digests_are_enforced(self) -> None:
        receipt, _ = self.build()

        manifest_path = self.output / "manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest_path.write_bytes(manifest_bytes + b" ")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            self.reader(receipt)
        manifest_path.write_bytes(manifest_bytes)

        axis_path = self.output / "source_rows.i64"
        axis_bytes = bytearray(axis_path.read_bytes())
        axis_bytes[0] ^= 1
        axis_path.write_bytes(axis_bytes)
        with self.assertRaisesRegex(ValueError, "source_rows file SHA-256 mismatch"):
            self.reader(receipt)
        axis_bytes[0] ^= 1
        axis_path.write_bytes(axis_bytes)

        vector_path = self.output / "molecule_vectors.f32"
        payload = bytearray(vector_path.read_bytes())
        payload[0] ^= 1
        vector_path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.reader(receipt)


if __name__ == "__main__":
    unittest.main()
