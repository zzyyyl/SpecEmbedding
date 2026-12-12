"""Synthetic checks for bounded, digest-bound validation spectrum input."""

from __future__ import annotations

import csv
import hashlib
import importlib
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from SpecEmbedding.utils.structure_library_paired_scoring import ScoringQueryContext
from SpecEmbedding.utils.structure_library_validation_spectra import (
    SpectrumStreamIncompleteError,
    ValidationSpectrumError,
    open_validation_spectra,
)

FIELDS = [
    "identifier",
    "smiles",
    "formula",
    "fold",
    "precursor_mz",
    "adduct",
    "mzs",
    "intensities",
]
TRANSFORMS = {"[M+H]+": (1.0, -1.007276466621)}
BASE_ROWS = [
    ["train-0", "NONTARGET-TRAIN", "C2H6O", "train", "45.0", "[M+H]+", "20,30", "1,2"],
    ["excluded", "SECRET-LABEL-0", "C2H6O", "val", "101.007276466621", "[M+H]+", "10,20", "2,1"],
    ["q-1", "SECRET-LABEL-1\nTARGET-CONTINUATION", "C3H8O", "val", "101.007276466621", "[M+H]+", "10,20,30", "3,1,2"],
    ["test-0", "NONTARGET-TEST", "C3H8O", "test", "60.0", "[M+H]+", "40,50", "2,1"],
    ["q-2", "SECRET-LABEL-2", "C4H10O", "val", "151.007276466621", "[M+H]+", "50,75", "4,8"],
]


class _FakePeaks:
    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    @property
    def to_numpy(self) -> np.ndarray:
        return self._values


class _FakeSpectrum:
    """Narrow Matchms boundary double for these small tokenizer tests."""

    def __init__(self, *, mz, intensities, metadata, metadata_harmonization) -> None:
        if metadata_harmonization is not False:
            raise AssertionError("historical metadata harmonization must stay disabled")
        values = np.column_stack((np.asarray(mz), np.asarray(intensities)))
        self.peaks = _FakePeaks(values[np.argsort(values[:, 0], kind="stable")])
        self.metadata = dict(metadata)

    def get(self, key: str):
        return self.metadata.get(key)


@contextmanager
def tokenizer_with_fake_matchms():
    fake_matchms = types.ModuleType("matchms")
    fake_matchms.Spectrum = _FakeSpectrum
    fake_type = types.ModuleType("SpecEmbedding.type")
    fake_type.MetaData = dict
    fake_type.Peak = dict
    fake_type.TokenSequence = dict
    fake_const = types.ModuleType("SpecEmbedding.data.const")
    fake_const.SpecialToken = {"PAD": 0}
    replacements = {
        "matchms": fake_matchms,
        "SpecEmbedding.type": fake_type,
        "SpecEmbedding.data.const": fake_const,
    }
    original_tokenizer = sys.modules.pop("SpecEmbedding.data.tokenizer", None)
    package = sys.modules.get("SpecEmbedding.data")
    had_tokenizer_attr = package is not None and hasattr(package, "tokenizer")
    original_tokenizer_attr = getattr(package, "tokenizer", None) if package is not None else None
    try:
        with patch.dict(sys.modules, replacements):
            module = importlib.import_module("SpecEmbedding.data.tokenizer")
            yield module.Tokenizer
    finally:
        sys.modules.pop("SpecEmbedding.data.tokenizer", None)
        if original_tokenizer is not None:
            sys.modules["SpecEmbedding.data.tokenizer"] = original_tokenizer
        if package is not None:
            if had_tokenizer_attr:
                package.tokenizer = original_tokenizer_attr
            elif hasattr(package, "tokenizer"):
                delattr(package, "tokenizer")


def write_tsv(path: Path, rows: list[list[str]]) -> str:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contexts() -> tuple[ScoringQueryContext, ScoringQueryContext]:
    return (
        ScoringQueryContext("q-1", 1, 3, 100.0),
        ScoringQueryContext("q-2", 2, 5, 150.0),
    )


class ValidationSpectrumInputsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.path = self.directory / "MassSpecGym1.5.tsv"
        self.sha256 = write_tsv(self.path, BASE_ROWS)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def make_reader(self, **overrides):
        options = {
            "expected_sha256": self.sha256,
            "expected_total_source_rows": len(BASE_ROWS),
            "expected_raw_validation_rows": 3,
            "expected_query_ids": ("q-1", "q-2"),
            "excluded_validation_indices": (0,),
            "adduct_transforms": TRANSFORMS,
        }
        options.update(overrides)
        return open_validation_spectra(self.path, **options)

    def test_stream_binds_query_axes_and_emits_target_free_matchms_tokens(self) -> None:
        reader = self.make_reader()
        with reader:
            records = tuple(reader.iter_spectra(expected_contexts=iter(contexts())))

        self.assertEqual([record.query for record in records], list(contexts()))
        self.assertEqual([record.precursor_mz for record in records], [101.007276466621, 151.007276466621])
        self.assertEqual(records[0].mz.tolist(), [10.0, 20.0, 30.0])
        self.assertEqual(records[0].intensity.tolist(), [3.0, 1.0, 2.0])
        self.assertFalse(hasattr(records[0], "smiles"))
        self.assertEqual(
            reader.stats.source_rows if reader.stats is not None else None,
            len(BASE_ROWS),
        )
        self.assertEqual(reader.stats.raw_validation_rows if reader.stats is not None else None, 3)
        self.assertEqual(reader.stats.retained_validation_rows if reader.stats is not None else None, 2)
        self.assertEqual(reader.stats.excluded_validation_rows if reader.stats is not None else None, 1)
        self.assertEqual(reader.stats.sha256 if reader.stats is not None else None, self.sha256)

        with tokenizer_with_fake_matchms() as Tokenizer:
            safe_spectrum = records[0].to_matchms()
            self.assertIsNone(safe_spectrum.get("smiles"))
            labelled_spectrum = _FakeSpectrum(
                mz=records[0].mz,
                intensities=records[0].intensity,
                metadata={"precursor_mz": records[0].precursor_mz, "smiles": "SECRET-LABEL-1"},
                metadata_harmonization=False,
            )
            safe_tokens = Tokenizer(max_len=8, show_progress_bar=False).tokenize(safe_spectrum)
            labelled_tokens = Tokenizer(max_len=8, show_progress_bar=False).tokenize(labelled_spectrum)
            np.testing.assert_array_equal(safe_tokens["mz"], labelled_tokens["mz"])
            np.testing.assert_array_equal(safe_tokens["intensity"], labelled_tokens["intensity"])
            np.testing.assert_array_equal(safe_tokens["mask"], labelled_tokens["mask"])
            self.assertIsNone(safe_tokens["smiles"])

    def test_digest_mismatch_and_unexhausted_reader_fail_closed(self) -> None:
        bad_hash = self.make_reader(expected_sha256="0" * 64)
        with self.assertRaises(ValidationSpectrumError):
            with bad_hash:
                pass

        reader = self.make_reader()
        with self.assertRaises(SpectrumStreamIncompleteError):
            with reader:
                iterator = reader.iter_spectra()
                next(iterator)
                iterator.close()

    def test_row_counts_order_fold_and_context_binding_are_strict(self) -> None:
        wrong_order = self.make_reader(expected_query_ids=("q-2", "q-1"))
        with self.assertRaisesRegex(ValidationSpectrumError, "order/identifier"):
            with wrong_order:
                list(wrong_order.iter_spectra())

        missing_row = self.make_reader(expected_total_source_rows=len(BASE_ROWS) + 1)
        with self.assertRaisesRegex(ValidationSpectrumError, "source row count mismatch"):
            with missing_row:
                list(missing_row.iter_spectra())

        extra_rows = [row.copy() for row in BASE_ROWS]
        extra_rows.append(["train-extra", "IGNORED", "C2H6O", "train", "45", "[M+H]+", "10", "1"])
        self.sha256 = write_tsv(self.path, extra_rows)
        extra_source = self.make_reader()
        with self.assertRaisesRegex(ValidationSpectrumError, "extra source rows"):
            with extra_source:
                list(extra_source.iter_spectra())
        self.sha256 = write_tsv(self.path, BASE_ROWS)

        context_mismatch = contexts()[:-1] + (ScoringQueryContext("q-2", 2, 5, 149.0),)
        wrong_context = self.make_reader()
        with self.assertRaisesRegex(ValidationSpectrumError, "query context mismatch"):
            with wrong_context:
                list(wrong_context.iter_spectra(expected_contexts=context_mismatch))

        short_contexts = self.make_reader()
        with self.assertRaisesRegex(ValidationSpectrumError, "context stream ended early"):
            with short_contexts:
                list(short_contexts.iter_spectra(expected_contexts=contexts()[:1]))

        extra_contexts = self.make_reader()
        with self.assertRaisesRegex(ValidationSpectrumError, "context stream has extra"):
            with extra_contexts:
                list(extra_contexts.iter_spectra(expected_contexts=contexts() + (contexts()[0],)))

        wrong_fold = self.make_reader(validation_fold="validation")
        with self.assertRaisesRegex(ValidationSpectrumError, "raw validation row count mismatch"):
            with wrong_fold:
                list(wrong_fold.iter_spectra())

    def test_malformed_peaks_precursor_and_bounds_are_rejected(self) -> None:
        cases = (
            ("mzs", "10,not-a-number", "malformed numeric"),
            ("mzs", "10,", "empty value"),
            ("mzs", "nan,10", "non-finite"),
            ("mzs", "20,10,30", "sorted range"),
            ("intensities", "1", "mismatched m/z"),
            ("intensities", "0,0,0", "historical v1.5 range"),
        )
        for field, bad_value, message in cases:
            with self.subTest(field=field, bad_value=bad_value):
                rows = [row.copy() for row in BASE_ROWS]
                column_index = FIELDS.index(field)
                rows[2][column_index] = bad_value
                self.sha256 = write_tsv(self.path, rows)
                reader = self.make_reader()
                with self.assertRaisesRegex(ValidationSpectrumError, message):
                    with reader:
                        list(reader.iter_spectra())

        rows = [row.copy() for row in BASE_ROWS]
        rows[2][FIELDS.index("mzs")] = "1,2,3"
        self.sha256 = write_tsv(self.path, rows)
        too_many = self.make_reader(max_raw_peaks=2)
        with self.assertRaisesRegex(ValidationSpectrumError, "max_raw_peaks"):
            with too_many:
                list(too_many.iter_spectra())

        rows = [row.copy() for row in BASE_ROWS]
        rows[2][FIELDS.index("precursor_mz")] = "0"
        self.sha256 = write_tsv(self.path, rows)
        invalid_precursor = self.make_reader()
        with self.assertRaisesRegex(ValidationSpectrumError, "positive precursor_mz"):
            with invalid_precursor:
                list(invalid_precursor.iter_spectra())

        self.sha256 = write_tsv(self.path, BASE_ROWS)
        short_line_bound = self.make_reader(max_line_bytes=32)
        with self.assertRaisesRegex(ValidationSpectrumError, "max_line_bytes"):
            with short_line_bound:
                list(short_line_bound.iter_spectra())

    def test_expected_axes_and_exclusions_are_validated_before_reading(self) -> None:
        with self.assertRaisesRegex(ValueError, "retained IDs plus excluded indices"):
            self.make_reader(expected_raw_validation_rows=4)
        with self.assertRaisesRegex(ValueError, "outside raw validation"):
            self.make_reader(excluded_validation_indices=(3,))
        with self.assertRaisesRegex(ValueError, "duplicate identifiers"):
            self.make_reader(expected_query_ids=("q-1", "q-1"))


if __name__ == "__main__":
    unittest.main()
