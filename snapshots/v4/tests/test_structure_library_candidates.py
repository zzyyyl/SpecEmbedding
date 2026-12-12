"""Synthetic tests for the structure-library candidate core."""

import csv
import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from SpecEmbedding.utils.structure_library_candidates import (
    IneligibleSourceMassMismatch,
    MassWindow,
    SourceMassMismatchError,
    StructureLibraryIndex,
    TargetAudit,
    build_structure_library_index,
    structure_identity_2d,
)


class _FailingFuture:
    def result(self):
        raise RuntimeError("synthetic RDKit worker failure")

    def cancel(self):
        return True


class _FailingExecutor:
    def __init__(self, *, max_workers, mp_context):
        self.max_workers = max_workers
        self.mp_context = mp_context

    def submit(self, function, items):
        return _FailingFuture()

    def shutdown(self, *, wait, cancel_futures):
        return None


def _mass(smiles):
    return float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))


def _write_tsv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class MassWindowTests(unittest.TestCase):
    def test_closed_bounds_and_validation(self):
        window = MassWindow("q1", 100.0, 10.0)
        lower, upper = window.bounds
        self.assertTrue(window.contains(lower))
        self.assertTrue(window.contains(upper))
        self.assertFalse(window.contains(math.nextafter(lower, -math.inf)))
        self.assertFalse(window.contains(math.nextafter(upper, math.inf)))
        with self.assertRaises(ValueError):
            MassWindow("q2", 0.0, 10.0)


class StructureLibraryCandidateTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_full_scan_filters_known_ineligible_rows_and_deduplicates_in_order(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["catalog_smiles"], [
            {"catalog_smiles": "CCO"}, {"catalog_smiles": "OCC"},
            {"catalog_smiles": "CCN"}, {"catalog_smiles": "C[NH3+]"},
            {"catalog_smiles": "CC.O"}, {"catalog_smiles": "[13CH4]"},
        ])
        window = MassWindow("q", 46.0, 1_000_000.0)
        report = build_structure_library_index(
            tsv, database, smiles_column="catalog_smiles", query_windows=[window],
            target_audits=[TargetAudit("q", "CCO")], commit_rows=2,
        )
        parallel_database = self.root / "parallel.sqlite"
        parallel_report = build_structure_library_index(
            tsv,
            parallel_database,
            smiles_column="catalog_smiles",
            query_windows=[window],
            target_audits=[TargetAudit("q", "CCO")],
            commit_rows=2,
            rdkit_workers=2,
            rdkit_batch_rows=2,
            rdkit_prefetch_batches=2,
        )
        self.assertEqual(report.scan_mode, "full_rdkit_scan")
        self.assertEqual(report.candidate_source_rows, 3)
        self.assertEqual(report.known_ineligible_rows, 3)
        self.assertEqual(report.rdkit_workers, 0)
        self.assertEqual(report.rdkit_batch_rows, 1)
        self.assertEqual(report.rdkit_prefetch_batches, 0)
        self.assertEqual(report.rdkit_max_in_flight_rows, 1)
        self.assertEqual(parallel_report.rdkit_workers, 2)
        self.assertEqual(parallel_report.rdkit_batch_rows, 2)
        self.assertEqual(parallel_report.rdkit_prefetch_batches, 2)
        self.assertEqual(parallel_report.rdkit_max_in_flight_rows, 4)
        for field in (
            "source_rows",
            "parsed_rows",
            "skipped_smiles_parse_rows",
            "eligible_rows",
            "candidate_source_rows",
            "malformed_rows",
            "known_invalid_smiles_rows",
            "known_ineligible_rows",
            "unresolved_rows",
            "malformed_by_reason",
            "ineligible_by_reason",
            "invalid_source_mass_rows",
            "invalid_published_i14_rows",
            "published_i14_mismatch_rows",
            "source_mass_checks",
            "identity_kekule_retries",
            "candidate_pool_status",
            "target_coverage_status",
            "formal_ready",
        ):
            self.assertEqual(getattr(report, field), getattr(parallel_report, field), field)
        with StructureLibraryIndex(database) as index:
            candidates = list(index.iter_candidates(window))
            self.assertEqual([candidate.source_row for candidate in candidates], [0, 2])
            self.assertEqual(candidates[0].identity_2d, structure_identity_2d("CCO"))
            self.assertEqual(candidates[0].identity_2d, "LFQSCWFLJHTTHZ")
            self.assertEqual(candidates[0].formula, "C2H6O")
            coverage = index.target_coverage("q")
            self.assertTrue(coverage.present)
            self.assertTrue(coverage.eligible)
            self.assertTrue(coverage.in_window)
            self.assertEqual(coverage.library_present_count, 2)
            index.require_formal_coverage()
        with StructureLibraryIndex(parallel_database) as parallel_index:
            self.assertEqual(list(parallel_index.iter_candidates(window)), candidates)
            self.assertEqual(parallel_index.target_coverage("q"), coverage)
            parallel_index.require_formal_coverage()

    def test_worker_exception_fails_the_index_closed(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi"], [{"smi": "CCO"}])
        with patch(
            "SpecEmbedding.utils.structure_library_candidates.ProcessPoolExecutor",
            _FailingExecutor,
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic RDKit worker failure"):
                build_structure_library_index(
                    tsv,
                    database,
                    smiles_column="smi",
                    query_windows=[MassWindow("q", _mass("CCO"), 0.0)],
                    target_audits=[TargetAudit("q", "CCO")],
                    rdkit_workers=2,
                    rdkit_prefetch_batches=1,
                )
        with self.assertRaisesRegex(ValueError, "not complete: failed"):
            StructureLibraryIndex(database)

    def test_tsv_record_byte_limit_fails_closed(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        tsv.write_text("smi\n" + ("C" * 40) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source record exceeds 16 bytes"):
            build_structure_library_index(
                tsv,
                database,
                smiles_column="smi",
                query_windows=[MassWindow("q", _mass("CCO"), 0.0)],
                target_audits=[TargetAudit("q", "CCO")],
                max_source_row_bytes=16,
            )
        with self.assertRaisesRegex(ValueError, "not complete: failed"):
            StructureLibraryIndex(database)

    def test_tsv_field_character_limit_fails_closed(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        tsv.write_text("smi\nCCOCC\n", encoding="utf-8")
        with self.assertRaisesRegex(csv.Error, "field larger than field limit"):
            build_structure_library_index(
                tsv,
                database,
                smiles_column="smi",
                query_windows=[MassWindow("q", _mass("CCO"), 0.0)],
                target_audits=[TargetAudit("q", "CCO")],
                max_source_field_chars=4,
            )
        with self.assertRaisesRegex(ValueError, "not complete: failed"):
            StructureLibraryIndex(database)

    def test_old_serial_report_remains_readable_with_unrecorded_bounds(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi"], [{"smi": "CCO"}])
        build_structure_library_index(
            tsv,
            database,
            smiles_column="smi",
            query_windows=[MassWindow("q", _mass("CCO"), 0.0)],
            target_audits=[TargetAudit("q", "CCO")],
        )
        conn = sqlite3.connect(database)
        try:
            report_json = conn.execute(
                "SELECT value FROM metadata WHERE key='report_json'"
            ).fetchone()[0]
            report_data = json.loads(report_json)
            for key in (
                "rdkit_workers",
                "rdkit_batch_rows",
                "rdkit_prefetch_batches",
                "rdkit_max_in_flight_rows",
                "max_source_row_bytes",
                "max_source_field_chars",
                "ineligible_source_mass_mismatch_rows",
            ):
                report_data.pop(key)
            conn.execute("DROP TABLE ineligible_source_mass_mismatches")
            conn.execute(
                "UPDATE metadata SET value=? WHERE key='report_json'",
                (json.dumps(report_data, sort_keys=True),),
            )
            conn.commit()
        finally:
            conn.close()
        with StructureLibraryIndex(database) as index:
            self.assertEqual(index.report.rdkit_workers, 0)
            self.assertEqual(index.report.rdkit_batch_rows, 1)
            self.assertEqual(index.report.rdkit_prefetch_batches, 0)
            self.assertEqual(index.report.rdkit_max_in_flight_rows, 1)
            self.assertIsNone(index.report.max_source_row_bytes)
            self.assertIsNone(index.report.max_source_field_chars)
            self.assertEqual(index.report.ineligible_source_mass_mismatch_rows, 0)
            self.assertEqual(list(index.iter_ineligible_source_mass_mismatches()), [])

    def test_source_mass_retains_duplicate_identity_rows_for_each_window(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        exact = _mass("CCO")
        first_mass, second_mass = exact + 0.0001, exact + 0.0002
        key = structure_identity_2d("CCO")
        _write_tsv(tsv, ["smi", "pubchem_mass", "inchi_key_2D"], [
            {"smi": "CCO", "pubchem_mass": repr(first_mass), "inchi_key_2D": key},
            {"smi": "OCC", "pubchem_mass": repr(second_mass), "inchi_key_2D": key},
        ])
        first_window, second_window = MassWindow("q1", first_mass, 0.0), MassWindow("q2", second_mass, 0.0)
        report = build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="pubchem_mass",
            source_mass_tolerance_da=0.001, published_i14_column="inchi_key_2D",
            query_windows=[first_window, second_window],
            target_audits=[TargetAudit("q1", "CCO"), TargetAudit("q2", "OCC")], commit_rows=1,
        )
        parallel_report = build_structure_library_index(
            tsv,
            self.root / "parallel.sqlite",
            smiles_column="smi",
            mass_column="pubchem_mass",
            source_mass_tolerance_da=0.001,
            published_i14_column="inchi_key_2D",
            query_windows=[first_window, second_window],
            target_audits=[TargetAudit("q1", "CCO"), TargetAudit("q2", "OCC")],
            commit_rows=1,
            rdkit_workers=2,
            rdkit_batch_rows=1,
            rdkit_prefetch_batches=2,
        )
        self.assertEqual(report.scan_mode, "source_mass_prefilter")
        self.assertEqual(report.candidate_source_rows, 2)
        self.assertEqual(report.parsed_rows, parallel_report.parsed_rows)
        self.assertEqual(report.skipped_smiles_parse_rows, parallel_report.skipped_smiles_parse_rows)
        self.assertEqual(report.target_coverage_status, parallel_report.target_coverage_status)
        with StructureLibraryIndex(database) as index:
            first = list(index.iter_candidates(first_window))
            second = list(index.iter_candidates(second_window))
            self.assertEqual([candidate.source_row for candidate in first], [0])
            self.assertEqual([candidate.source_row for candidate in second], [1])
            self.assertEqual(first[0].identity_2d, second[0].identity_2d)
            first_coverage = index.target_coverage("q1")
            second_coverage = index.target_coverage("q2")
            index.require_formal_coverage()
        with StructureLibraryIndex(self.root / "parallel.sqlite") as parallel_index:
            self.assertEqual(list(parallel_index.iter_candidates(first_window)), first)
            self.assertEqual(list(parallel_index.iter_candidates(second_window)), second)
            self.assertEqual(parallel_index.target_coverage("q1"), first_coverage)
            self.assertEqual(parallel_index.target_coverage("q2"), second_coverage)
            parallel_index.require_formal_coverage()

    def test_missing_precursor_keeps_presence_and_eligibility_with_window_none(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi", "mass", "inchi_key_2D"], [{
            "smi": "CCO", "mass": repr(_mass("CCO")), "inchi_key_2D": structure_identity_2d("CCO"),
        }])
        indexed = MassWindow("another_query", _mass("CCO"), 0.0)
        report = build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="mass",
            source_mass_tolerance_da=0.00001, published_i14_column="inchi_key_2D",
            query_windows=[indexed], target_audits=[TargetAudit("missing_precursor", "CCO")],
        )
        with StructureLibraryIndex(database) as index:
            coverage = index.target_coverage("missing_precursor")
            self.assertTrue(coverage.present)
            self.assertTrue(coverage.eligible)
            self.assertFalse(coverage.has_mass_window)
            self.assertIsNone(coverage.in_window)
            self.assertIsNone(coverage.library_in_window_count)
            with self.assertRaises(KeyError):
                list(index.iter_candidates(MassWindow("missing_precursor", _mass("CCO"), 0.0)))
            with self.assertRaises(ValueError):
                list(index.iter_candidates(MassWindow("another_query", _mass("CCO"), 1.0)))
            index.require_formal_coverage()
        self.assertTrue(report.formal_ready)

    def test_target_audit_does_not_force_a_non_window_candidate(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi", "mass", "key"], [
            {"smi": "CCO", "mass": repr(_mass("CCO")), "key": structure_identity_2d("CCO")},
            {"smi": "CC", "mass": repr(_mass("CC")), "key": structure_identity_2d("CC")},
        ])
        window = MassWindow("q", _mass("CCO"), 0.0)
        build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="mass",
            source_mass_tolerance_da=0.00001, published_i14_column="key",
            query_windows=[window], target_audits=[TargetAudit("q", "CC")],
        )
        with StructureLibraryIndex(database) as index:
            self.assertEqual([c.smiles for c in index.iter_candidates(window)], ["CCO"])
            coverage = index.target_coverage("q")
            self.assertTrue(coverage.present)
            self.assertTrue(coverage.eligible)
            self.assertFalse(coverage.in_window)

    def test_invalid_published_key_is_recomputed_when_structure_is_valid(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi", "mass", "key"], [{
            "smi": "CCO", "mass": repr(_mass("CCO")), "key": "",
        }])
        window = MassWindow("q", _mass("CCO"), 0.0)
        report = build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="mass",
            source_mass_tolerance_da=0.00001, published_i14_column="key",
            query_windows=[window], target_audits=[TargetAudit("q", "CCO")],
        )
        self.assertEqual(report.invalid_published_i14_rows, 1)
        self.assertEqual(report.target_coverage_status, "complete")
        with StructureLibraryIndex(database) as index:
            self.assertTrue(index.target_coverage("q").present)
            index.require_formal_coverage()

    def test_target_key_hit_with_unparseable_structure_is_unknown(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi", "mass", "key"], [{
            "smi": "not-smiles", "mass": repr(_mass("CCO")), "key": structure_identity_2d("CCO"),
        }])
        report = build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="mass",
            source_mass_tolerance_da=0.00001, published_i14_column="key",
            query_windows=[MassWindow("q", _mass("CCO"), 0.0)],
            target_audits=[TargetAudit("q", "CCO")],
        )
        self.assertEqual(report.candidate_pool_status, "complete")
        self.assertEqual(report.target_coverage_status, "degraded")
        with StructureLibraryIndex(database) as index:
            coverage = index.target_coverage("q")
            self.assertFalse(coverage.present)
            self.assertTrue(coverage.coverage_unknown)
            with self.assertRaises(RuntimeError):
                index.require_formal_coverage()

    def test_short_source_rows_are_fail_closed(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        tsv.write_text("smi\tmass\tkey\nCCO\n", encoding="utf-8")
        report = build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="mass",
            source_mass_tolerance_da=0.00001, published_i14_column="key",
            query_windows=[MassWindow("q", _mass("CCO"), 10.0)],
            target_audits=[TargetAudit("q", "CCO")],
        )
        self.assertEqual(report.malformed_by_reason["short_tsv_row"], 1)
        self.assertEqual(report.candidate_pool_status, "degraded")
        with StructureLibraryIndex(database) as index:
            with self.assertRaises(RuntimeError):
                index.require_formal_coverage()

    def test_unparsable_rows_are_recorded_as_filtered_not_unresolved(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi", "mass", "key"], [
            {"smi": "not-smiles", "mass": "", "key": ""},
            {"smi": "C[NH3+]", "mass": "", "key": structure_identity_2d("C[NH3+]")},
        ])
        report = build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="mass",
            source_mass_tolerance_da=0.00001, published_i14_column="key",
            query_windows=[MassWindow("q", _mass("CCO"), 10.0)],
            target_audits=[TargetAudit("q", "CCO")],
        )
        self.assertEqual(report.known_invalid_smiles_rows, 1)
        self.assertEqual(report.known_ineligible_rows, 1)
        self.assertEqual(report.unresolved_rows, 0)
        self.assertTrue(report.formal_ready)

    def test_eligible_row_without_authoritative_mass_degrades_formal_coverage(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi", "mass", "key"], [{
            "smi": "CCO", "mass": "null", "key": structure_identity_2d("CCO"),
        }])
        report = build_structure_library_index(
            tsv, database, smiles_column="smi", mass_column="mass",
            source_mass_tolerance_da=0.00001, published_i14_column="key",
            query_windows=[MassWindow("q", _mass("CCO"), 10.0)],
            target_audits=[TargetAudit("q", "CCO")],
        )
        self.assertEqual(report.unresolved_rows, 1)
        self.assertEqual(report.candidate_pool_status, "degraded")
        with StructureLibraryIndex(database) as index:
            coverage = index.target_coverage("q")
            self.assertTrue(coverage.present)
            self.assertTrue(coverage.eligible)
            self.assertTrue(coverage.coverage_unknown)
            self.assertEqual(coverage.coverage_status, "degraded")
            with self.assertRaises(RuntimeError):
                index.require_formal_coverage()

    def test_source_mass_disagreement_fails_closed(self):
        tsv, database = self.root / "library.tsv", self.root / "index.sqlite"
        _write_tsv(tsv, ["smi", "mass", "key"], [{
            "smi": "CCO", "mass": repr(_mass("CCO") + 0.1), "key": structure_identity_2d("CCO"),
        }])
        with self.assertRaises(SourceMassMismatchError):
            build_structure_library_index(
                tsv, database, smiles_column="smi", mass_column="mass",
                source_mass_tolerance_da=0.00001, published_i14_column="key",
                query_windows=[MassWindow("q", _mass("CCO") + 0.1, 0.0)],
            )
        with self.assertRaisesRegex(ValueError, "not complete: failed"):
            StructureLibraryIndex(database)

        parallel_database = self.root / "parallel-index.sqlite"
        with self.assertRaises(SourceMassMismatchError):
            build_structure_library_index(
                tsv,
                parallel_database,
                smiles_column="smi",
                mass_column="mass",
                source_mass_tolerance_da=0.00001,
                published_i14_column="key",
                query_windows=[MassWindow("q", _mass("CCO") + 0.1, 0.0)],
                rdkit_workers=2,
                rdkit_prefetch_batches=1,
            )
        with self.assertRaisesRegex(ValueError, "not complete: failed"):
            StructureLibraryIndex(parallel_database)

    def test_ineligible_source_mass_discrepancy_is_audited_and_excluded(self):
        tsv = self.root / "library.tsv"
        database = self.root / "index.sqlite"
        parallel_database = self.root / "parallel-index.sqlite"
        smiles = "CC1CCNCC1.[Ra]"
        source_mass = 322.12330161600005
        exact_mass = _mass(smiles)
        identity = structure_identity_2d(smiles)
        self.assertAlmostEqual(exact_mass, 325.130202016, places=9)
        self.assertEqual(identity, "IKASZKXGJWZGIQ")
        _write_tsv(tsv, ["smi", "mass", "key"], [{
            "smi": smiles,
            "mass": repr(source_mass),
            "key": identity,
        }])
        window = MassWindow("q", source_mass, 0.0)
        build_options = {
            "smiles_column": "smi",
            "mass_column": "mass",
            "source_mass_tolerance_da": 0.00001,
            "published_i14_column": "key",
            "query_windows": [window],
            "target_audits": [TargetAudit("q", smiles)],
        }
        report = build_structure_library_index(tsv, database, **build_options)
        parallel_report = build_structure_library_index(
            tsv,
            parallel_database,
            **build_options,
            rdkit_workers=2,
            rdkit_batch_rows=1,
            rdkit_prefetch_batches=1,
        )
        expected_mismatch = IneligibleSourceMassMismatch(
            source_row=0,
            source_mass=source_mass,
            exact_mass=exact_mass,
            difference_da=abs(source_mass - exact_mass),
            ineligible_reason="multiple_components",
        )
        for field in (
            "source_rows",
            "parsed_rows",
            "skipped_smiles_parse_rows",
            "eligible_rows",
            "candidate_source_rows",
            "known_ineligible_rows",
            "unresolved_rows",
            "ineligible_by_reason",
            "published_i14_mismatch_rows",
            "source_mass_checks",
            "ineligible_source_mass_mismatch_rows",
            "candidate_pool_status",
            "target_coverage_status",
            "formal_ready",
        ):
            self.assertEqual(getattr(report, field), getattr(parallel_report, field), field)
        self.assertEqual(report.known_ineligible_rows, 1)
        self.assertEqual(report.ineligible_by_reason, {"multiple_components": 1})
        self.assertEqual(report.eligible_rows, 0)
        self.assertEqual(report.candidate_source_rows, 0)
        self.assertEqual(report.unresolved_rows, 0)
        self.assertEqual(report.source_mass_checks, 1)
        self.assertEqual(report.ineligible_source_mass_mismatch_rows, 1)
        self.assertEqual(report.published_i14_mismatch_rows, 0)
        self.assertTrue(report.formal_ready)

        with StructureLibraryIndex(database) as index:
            self.assertEqual(list(index.iter_candidates(window)), [])
            coverage = index.target_coverage("q")
            self.assertTrue(coverage.present)
            self.assertFalse(coverage.eligible)
            self.assertFalse(coverage.in_window)
            mismatch_rows = list(index.iter_ineligible_source_mass_mismatches())
            self.assertEqual(mismatch_rows, [expected_mismatch])
            index.require_formal_coverage()
        with StructureLibraryIndex(parallel_database) as parallel_index:
            self.assertEqual(list(parallel_index.iter_candidates(window)), [])
            self.assertEqual(parallel_index.target_coverage("q"), coverage)
            self.assertEqual(
                list(parallel_index.iter_ineligible_source_mass_mismatches()), mismatch_rows
            )
            parallel_index.require_formal_coverage()


if __name__ == "__main__":
    unittest.main()
