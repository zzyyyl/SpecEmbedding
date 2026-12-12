"""Synthetic tests for digest-bound structure-library candidate replay."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Dict, List

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from SpecEmbedding.utils.structure_library_candidates import structure_identity_2d
from SpecEmbedding.utils.structure_library_replay_inputs import (
    CoverageReplayError,
    ReplayCandidateKey,
    ReplayIncompleteError,
    open_structure_library_replay_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE = "analysis.compare_structure_library_coverage"
MASS_H = 1.007276


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class StructureLibraryReplayInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="structure-replay-inputs-")
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _make_sources(self) -> Dict[str, Path]:
        raw_path = self.root / "MassSpecGym1.5.tsv"
        cco_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCO")))
        ccn_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCN")))
        rows = [
            {
                "identifier": "q-match",
                "smiles": "CCO",
                "fold": "val",
                "precursor_mz": repr(cco_mass + MASS_H),
                "adduct": "[M+H]+",
            },
            {
                "identifier": "q-missed",
                "smiles": "CCN",
                "fold": "val",
                "precursor_mz": repr(ccn_mass + MASS_H),
                "adduct": "[M+H]+",
            },
            {
                "identifier": "q-no-mass",
                "smiles": "COC",
                "fold": "val",
                "precursor_mz": "",
                "adduct": "[M+Na]+",
            },
        ]
        with raw_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["identifier", "smiles", "fold", "precursor_mz", "adduct"],
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)

        official_path = self.root / "official_candidates.json"
        official_path.write_text(
            json.dumps(
                {
                    "CCO": ["CCC", "CCO", "OCC", "not-a-smiles"],
                    "CCN": ["CCC"],
                    "COC": ["COC"],
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        library_path = self.root / "library.tsv"
        library_rows = []
        for smiles in ("CCO", "OCC", "COC"):
            exact_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))
            library_rows.append(
                {
                    "smiles": smiles,
                    "mass": repr(exact_mass),
                    "inchi14": structure_identity_2d(smiles),
                }
            )
        with library_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["smiles", "mass", "inchi14"],
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(library_rows)
        return {"raw": raw_path, "official": official_path, "library": library_path}

    def _run_coverage(self) -> Path:
        sources = self._make_sources()
        output_root = self.root / "runs"
        output_root.mkdir()
        command: List[str] = [
            sys.executable,
            "-m",
            MODULE,
            "--raw-validation-tsv",
            str(sources["raw"]),
            "--expected-raw-validation-sha256",
            _sha256(sources["raw"]),
            "--official-candidate-json",
            str(sources["official"]),
            "--expected-official-candidate-sha256",
            _sha256(sources["official"]),
            "--structure-library-tsv",
            str(sources["library"]),
            "--expected-structure-library-sha256",
            _sha256(sources["library"]),
            "--output-root",
            str(output_root.resolve()),
            "--adduct-transform",
            "[M+H]+,1,-1.007276",
            "--adduct-transform",
            "[M+Na]+,1,-22.989218",
            "--ppm",
            "10",
            "--exclusions",
            "none",
            "--expected-raw-validation-rows",
            "3",
            "--expected-retained-validation-rows",
            "3",
            "--identifier-field",
            "identifier",
            "--target-smiles-field",
            "smiles",
            "--fold-field",
            "fold",
            "--precursor-mz-field",
            "precursor_mz",
            "--adduct-field",
            "adduct",
            "--validation-fold",
            "val",
            "--library-smiles-column",
            "smiles",
            "--library-mass-column",
            "mass",
            "--library-i14-column",
            "inchi14",
            "--library-source-mass-tolerance-da",
            "0.000001",
            "--sqlite-cache-mib",
            "4",
            "--commit-rows",
            "2",
            "--rdkit-workers",
            "0",
            "--rdkit-batch-rows",
            "2",
            "--rdkit-prefetch-batches",
            "2",
            "--max-source-row-bytes",
            "131072",
            "--max-source-field-chars",
            "65536",
            "--max-official-candidates-per-entry",
            "256",
        ]
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return Path(result.stdout.strip())

    @staticmethod
    def _summary_hash(run_dir: Path) -> str:
        return _sha256(run_dir / "summary.json")

    @staticmethod
    def _source_binding(path: Path) -> dict:
        info = path.stat()
        signature = {
            "device": info.st_dev,
            "inode": info.st_ino,
            "size_bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns,
        }
        return {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
            "size_bytes": info.st_size,
            "stat_before": signature,
            "stat_after": signature,
        }

    def _make_scoped_replay(self, run_dir: Path) -> str:
        """Convert a generated fixture into a synthetic approved scoped replay."""
        database_path = run_dir / "structure_library.sqlite"
        with closing(sqlite3.connect(database_path)) as connection, connection:
            report = json.loads(
                connection.execute("SELECT value FROM metadata WHERE key='report_json'").fetchone()[0]
            )
            report["candidate_pool_status"] = "degraded"
            report["formal_ready"] = False
            report["unresolved_rows"] = 1
            connection.execute(
                "UPDATE metadata SET value=? WHERE key='report_json'",
                (json.dumps(report, sort_keys=True),),
            )

        source_index = self.root / "recovery-input.sqlite"
        shutil.copyfile(database_path, source_index)
        recovery_audit = self.root / "recovery-audit.json"
        recovery_audit.write_text('{"audit":"synthetic"}\n', encoding="utf-8")
        source_bindings = {
            "recovery_index": self._source_binding(source_index),
            "recovery_audit": self._source_binding(recovery_audit),
        }
        recovery = {
            "schema_version": 1,
            "status": "complete",
            "policy": "bounded_source_mass_missing_exact_rdkit_recovery_v1",
            "coverage_scope": "verified_candidate_windows",
            "candidate_window_approved": True,
            "source_tsv_sha256": "",
            "original_index_sha256": source_bindings["recovery_index"]["sha256"],
            "unresolved_audit_sha256": source_bindings["recovery_audit"]["sha256"],
            "assay_sha256": source_bindings["recovery_audit"]["sha256"],
            "rdkit_version": report["rdkit_version"],
            "identity_policy": report["identity_policy"],
            "source_rows": report["source_rows"],
            "original_index_build": {
                key: report[key]
                for key in (
                    "scan_mode",
                    "source_rows",
                    "candidate_source_rows",
                    "unresolved_rows",
                    "query_windows_count",
                    "source_mass_tolerance_da",
                    "smiles_column",
                    "mass_column",
                    "published_i14_column",
                )
            },
            "audited_unresolved_source_rows": 1,
            "validated_rows": 1,
            "inserted_rows": [],
            "row_decisions": [
                {
                    "source_row": 2,
                    "target_link": False,
                    "disposition": "outside_registered_windows",
                }
            ],
            "target_links_affected": 0,
            "original_build_report_preserved": True,
            "historical_unresolved_and_malformed_tables_preserved": True,
            "global_completeness_limit": "Synthetic fixture; approval applies only to registered windows.",
        }
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        recovery["source_tsv_sha256"] = summary["sources"]["structure_library_tsv"]["sha256"]
        with closing(sqlite3.connect(database_path)) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES ('recovery_json',?)",
                (json.dumps(recovery, sort_keys=True),),
            )
            connection.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES ('coverage_scope',?)",
                ("verified_candidate_windows",),
            )
            connection.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES ('candidate_window_approved','true')"
            )
        summary["coverage_scope"] = "verified_candidate_windows"
        summary["library_index_report"] = report
        summary["index_recovery"] = recovery
        summary["sources"].update(source_bindings)

        query_path = run_dir / "query_coverage.tsv"
        with query_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fieldnames = list(reader.fieldnames or ())
            rows = list(reader)
        if "library_crosscheck_status" not in fieldnames:
            fieldnames.append("library_crosscheck_status")
        for row in rows:
            present_count = int(row["library_target_present_count"])
            eligible_count = int(row["library_target_eligible_count"])
            row["library_target_present"] = "true" if present_count else "unknown"
            row["library_target_eligible"] = "true" if eligible_count else "unknown"
            if row["neutral_mass_status"] != "valid":
                row["library_status"] = "unknown_no_mass_window"
                row["library_crosscheck_status"] = "not_applicable_no_mass_window"
            else:
                row["library_crosscheck_status"] = "verified_candidate_window"
                if row["library_target_in_window"] == "true":
                    row["library_status"] = "target_in_window"
                elif present_count == 0:
                    row["library_status"] = "not_in_window_library_presence_unknown"
                elif eligible_count == 0:
                    row["library_status"] = "not_in_window_library_eligibility_unknown"
                else:
                    row["library_status"] = "target_outside_window"
        with query_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        presence_true = sum(row["library_target_present"] == "true" for row in rows)
        eligibility_true = sum(row["library_target_eligible"] == "true" for row in rows)
        summary["comparison_counts"]["library_global_scope_counts"] = {
            "scope": "observed_indexed_rows_only",
            "observed_positive_count_semantics": "lower_bound",
            "presence": {
                "true": presence_true,
                "false": 0,
                "unknown": len(rows) - presence_true,
            },
            "eligibility": {
                "true": eligibility_true,
                "false": 0,
                "unknown": len(rows) - eligibility_true,
            },
        }

        recovery_metadata_path = run_dir / "recovery_metadata.json"
        recovery_metadata_path.write_text(
            json.dumps(recovery, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        summary["outputs"]["index_recovery_metadata"] = {
            "path": "recovery_metadata.json",
            "sha256": _sha256(recovery_metadata_path),
            "size_bytes": recovery_metadata_path.stat().st_size,
        }
        for key, path in (
            ("query_coverage", query_path),
            ("structure_library_index", database_path),
        ):
            summary["outputs"][key]["sha256"] = _sha256(path)
            summary["outputs"][key]["size_bytes"] = path.stat().st_size
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return _sha256(summary_path)

    @staticmethod
    def _resign_output(run_dir: Path, output_key: str, filename: str) -> str:
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        artifact_path = run_dir / filename
        summary["outputs"][output_key]["size_bytes"] = artifact_path.stat().st_size
        summary["outputs"][output_key]["sha256"] = _sha256(artifact_path)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return _sha256(summary_path)

    def test_streams_both_arms_in_validation_order_and_keeps_full_denominator(self) -> None:
        run_dir = self._run_coverage()
        expected_query_ids = ["q-match", "q-missed", "q-no-mass"]
        expected_summary_sha256 = self._summary_hash(run_dir)
        replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=expected_summary_sha256,
            expected_query_ids=expected_query_ids,
            sqlite_cache_mib=4,
        )

        observed = []
        resolved_shortlist_rows = None
        with replay:
            for query in replay.iter_queries():
                official = list(query.iter_official_candidates())
                library = list(query.iter_library_candidates())
                with self.assertRaisesRegex(ReplayIncompleteError, "already started"):
                    query.iter_library_candidate_keys()
                if query.query_id == "q-match":
                    target_identity = query.target_identity_2d
                    resolved_official = query.resolve_shortlist_smiles(
                        "official", ((target_identity, 1),)
                    )
                    resolved_library = query.resolve_shortlist_smiles(
                        "library", ((target_identity, 0),)
                    )
                    self.assertEqual(resolved_official[target_identity], "CCO")
                    self.assertEqual(resolved_library[target_identity], "CCO")
                    with self.assertRaisesRegex(CoverageReplayError, "first eligible I14 representative"):
                        query.resolve_shortlist_smiles("official", ((target_identity, 2),))
                    resolved_shortlist_rows = (resolved_official, resolved_library)
                observed.append((query, official, library))

        self.assertEqual([item[0].query_id for item in observed], expected_query_ids)
        self.assertEqual([item[0].validation_index for item in observed], [0, 1, 2])
        self.assertEqual(replay.manifest_binding.summary_sha256, expected_summary_sha256)
        self.assertEqual(replay.manifest_binding.retained_validation_rows, 3)

        matched, official, library = observed[0]
        self.assertEqual(matched.official_pool_status, "target_covered")
        self.assertEqual(matched.official_target_candidate_positions, (1, 2))
        self.assertEqual(
            [(candidate.source_position, candidate.smiles) for candidate in official],
            [(0, "CCC"), (1, "CCO")],
        )
        self.assertEqual(official[1].identity_2d, matched.target_identity_2d)
        self.assertEqual(official[1].source_position, matched.official_target_candidate_position)
        self.assertEqual(
            [(candidate.source_position, candidate.smiles) for candidate in library],
            [(0, "CCO"), (2, "COC")],
        )
        self.assertEqual(library[0].identity_2d, matched.target_identity_2d)
        self.assertTrue(matched.library_target_in_window)
        self.assertIsNotNone(resolved_shortlist_rows)
        assert resolved_shortlist_rows is not None
        self.assertEqual(resolved_shortlist_rows[0][matched.target_identity_2d], "CCO")
        self.assertEqual(resolved_shortlist_rows[1][matched.target_identity_2d], "CCO")

        missed, missed_official, missed_library = observed[1]
        self.assertFalse(missed.official_target_in_pool)
        self.assertEqual(missed_official[0].smiles, "CCC")
        self.assertFalse(missed.library_target_in_window)
        self.assertEqual(missed_library, [])

        no_mass, no_mass_official, no_mass_library = observed[2]
        self.assertIsNone(no_mass.neutral_mass)
        self.assertEqual(no_mass.library_status, "unknown_no_mass_window")
        self.assertEqual(no_mass_official[0].smiles, "COC")
        self.assertEqual(no_mass_library, [])
        self.assertEqual(
            replay.observed_comparison_counts["full_retained_validation_denominator"],
            3,
        )

    def test_key_only_library_stream_matches_full_rows_and_resolves_selected_smiles(self) -> None:
        run_dir = self._run_coverage()
        expected_query_ids = ["q-match", "q-missed", "q-no-mass"]
        expected_summary_sha256 = self._summary_hash(run_dir)
        full_by_query = {}
        full_replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=expected_summary_sha256,
            expected_query_ids=expected_query_ids,
            sqlite_cache_mib=4,
        )
        with full_replay:
            for query in full_replay.iter_queries():
                list(query.iter_official_candidates())
                full_by_query[query.query_id] = list(query.iter_library_candidates())

        key_replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=expected_summary_sha256,
            expected_query_ids=expected_query_ids,
            sqlite_cache_mib=4,
        )
        with key_replay:
            for query in key_replay.iter_queries():
                list(query.iter_official_candidates())
                keys = list(query.iter_library_candidate_keys())
                self.assertTrue(all(isinstance(key, ReplayCandidateKey) for key in keys))
                self.assertTrue(all(not hasattr(key, "smiles") for key in keys))
                self.assertEqual(
                    [(key.source_position, key.pool_position, key.identity_2d) for key in keys],
                    [
                        (candidate.source_position, candidate.pool_position, candidate.identity_2d)
                        for candidate in full_by_query[query.query_id]
                    ],
                )
                with self.assertRaisesRegex(ReplayIncompleteError, "already started"):
                    query.iter_library_candidates()
                if query.query_id == "q-match":
                    target = query.target_identity_2d
                    target_key = next(key for key in keys if key.identity_2d == target)
                    resolved = query.resolve_shortlist_smiles(
                        "library", ((target, target_key.source_position),)
                    )
                    self.assertEqual(resolved[target], "CCO")

        self.assertEqual(
            key_replay.observed_comparison_counts["full_retained_validation_denominator"],
            3,
        )

    def test_key_only_library_stream_is_single_use_and_must_be_exhausted(self) -> None:
        run_dir = self._run_coverage()
        replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=self._summary_hash(run_dir),
            expected_query_ids=["q-match", "q-missed", "q-no-mass"],
            sqlite_cache_mib=4,
        )
        with self.assertRaisesRegex(ReplayIncompleteError, "unconsumed candidate streams"):
            with replay:
                queries = replay.iter_queries()
                query = next(queries)
                list(query.iter_official_candidates())
                key_stream = query.iter_library_candidate_keys()
                next(key_stream)
                with self.assertRaisesRegex(ReplayIncompleteError, "already started"):
                    query.iter_library_candidates()
                next(queries)

    def test_verified_candidate_window_scope_accepts_degraded_origin_and_keeps_unknowns(self) -> None:
        run_dir = self._run_coverage()
        expected_summary_sha256 = self._make_scoped_replay(run_dir)
        replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=expected_summary_sha256,
            expected_query_ids=["q-match", "q-missed", "q-no-mass"],
            sqlite_cache_mib=4,
        )

        observed = {}
        with replay:
            self.assertEqual(replay.coverage_scope, "verified_candidate_windows")
            self.assertEqual(replay.manifest_binding.coverage_scope, "verified_candidate_windows")
            self.assertTrue(replay.manifest_binding.index_recovery["candidate_window_approved"])
            self.assertEqual(
                set(replay.manifest_binding.input_sha256),
                {
                    "raw_validation_tsv",
                    "official_candidate_json",
                    "structure_library_tsv",
                    "recovery_index",
                    "recovery_audit",
                },
            )
            self.assertIn("index_recovery_metadata", replay.manifest_binding.artifact_sha256)
            for query in replay.iter_queries():
                official = list(query.iter_official_candidates())
                library = list(query.iter_library_candidates())
                observed[query.query_id] = (query, official, library)

        matched = observed["q-match"][0]
        self.assertTrue(matched.library_target_in_window)
        self.assertTrue(matched._values["library_target_present"])
        self.assertTrue(matched._values["library_target_eligible"])
        self.assertEqual(matched.library_crosscheck_status, "verified_candidate_window")

        missed = observed["q-missed"][0]
        self.assertFalse(missed.library_target_in_window)
        self.assertIsNone(missed._values["library_target_present"])
        self.assertIsNone(missed._values["library_target_eligible"])
        self.assertEqual(missed.library_status, "not_in_window_library_presence_unknown")
        self.assertEqual(missed.library_crosscheck_status, "verified_candidate_window")

        no_mass = observed["q-no-mass"][0]
        self.assertIsNone(no_mass.library_target_in_window)
        self.assertTrue(no_mass._values["library_target_present"])
        self.assertTrue(no_mass._values["library_target_eligible"])
        self.assertEqual(no_mass.library_status, "unknown_no_mass_window")
        self.assertEqual(no_mass.library_crosscheck_status, "not_applicable_no_mass_window")

        global_counts = replay.observed_comparison_counts["library_global_scope_counts"]
        self.assertEqual(
            global_counts,
            {
                "scope": "observed_indexed_rows_only",
                "observed_positive_count_semantics": "lower_bound",
                "presence": {"true": 2, "false": 0, "unknown": 1},
                "eligibility": {"true": 2, "false": 0, "unknown": 1},
            },
        )

    def test_scoped_recovery_metadata_must_match_sqlite_receipt(self) -> None:
        run_dir = self._run_coverage()
        self._make_scoped_replay(run_dir)
        database_path = run_dir / "structure_library.sqlite"
        with closing(sqlite3.connect(database_path)) as connection, connection:
            recovery = json.loads(
                connection.execute("SELECT value FROM metadata WHERE key='recovery_json'").fetchone()[0]
            )
            recovery["candidate_window_approved"] = False
            connection.execute(
                "UPDATE metadata SET value=? WHERE key='recovery_json'",
                (json.dumps(recovery, sort_keys=True),),
            )
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["outputs"]["structure_library_index"]["sha256"] = _sha256(database_path)
        summary["outputs"]["structure_library_index"]["size_bytes"] = database_path.stat().st_size
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=self._summary_hash(run_dir),
            expected_query_ids=["q-match", "q-missed", "q-no-mass"],
            sqlite_cache_mib=4,
        )
        with self.assertRaisesRegex(CoverageReplayError, "SQLite recovery_json disagrees"):
            with replay:
                pass

    def test_scoped_receipt_must_match_recovery_source_bindings(self) -> None:
        run_dir = self._run_coverage()
        self._make_scoped_replay(run_dir)
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["index_recovery"]["original_index_sha256"] = "0" * 64
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(CoverageReplayError, "disagrees with its source binding"):
            open_structure_library_replay_inputs(
                run_dir,
                expected_summary_sha256=self._summary_hash(run_dir),
                expected_query_ids=["q-match", "q-missed", "q-no-mass"],
                sqlite_cache_mib=4,
            )

    def test_unrecognized_coverage_scope_is_rejected(self) -> None:
        run_dir = self._run_coverage()
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["coverage_scope"] = "global_identity_and_windows"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(CoverageReplayError, "unsupported coverage_scope"):
            open_structure_library_replay_inputs(
                run_dir,
                expected_summary_sha256=self._summary_hash(run_dir),
                expected_query_ids=["q-match", "q-missed", "q-no-mass"],
                sqlite_cache_mib=4,
            )

    def test_historical_formal_scope_still_uses_strict_index_guard(self) -> None:
        run_dir = self._run_coverage()
        database_path = run_dir / "structure_library.sqlite"
        with closing(sqlite3.connect(database_path)) as connection, connection:
            report = json.loads(
                connection.execute("SELECT value FROM metadata WHERE key='report_json'").fetchone()[0]
            )
            report["candidate_pool_status"] = "degraded"
            report["target_coverage_status"] = "degraded"
            report["formal_ready"] = False
            report["unresolved_rows"] = 1
            connection.execute(
                "UPDATE metadata SET value=? WHERE key='report_json'",
                (json.dumps(report, sort_keys=True),),
            )
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["outputs"]["structure_library_index"]["sha256"] = _sha256(database_path)
        summary["outputs"]["structure_library_index"]["size_bytes"] = database_path.stat().st_size
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=self._summary_hash(run_dir),
            expected_query_ids=["q-match", "q-missed", "q-no-mass"],
            sqlite_cache_mib=4,
        )
        with self.assertRaisesRegex(CoverageReplayError, "Formal coverage is unavailable"):
            with replay:
                pass

    def test_summary_digest_is_required_and_failure_receipt_is_rejected(self) -> None:
        run_dir = self._run_coverage()
        with self.assertRaisesRegex(CoverageReplayError, "SHA-256 mismatch for summary.json"):
            open_structure_library_replay_inputs(
                run_dir,
                expected_summary_sha256="0" * 64,
                expected_query_ids=["q-match", "q-missed", "q-no-mass"],
                sqlite_cache_mib=4,
            )

        (run_dir / "failure.json").write_text('{"status":"failed"}\n', encoding="utf-8")
        with self.assertRaisesRegex(CoverageReplayError, "failure receipt"):
            open_structure_library_replay_inputs(
                run_dir,
                expected_summary_sha256=self._summary_hash(run_dir),
                expected_query_ids=["q-match", "q-missed", "q-no-mass"],
                sqlite_cache_mib=4,
            )

    def test_artifact_digest_mismatch_fails_before_streaming(self) -> None:
        run_dir = self._run_coverage()
        path = run_dir / "official_pools.jsonl"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(CoverageReplayError, "SHA-256 mismatch for official_pools"):
            open_structure_library_replay_inputs(
                run_dir,
                expected_summary_sha256=self._summary_hash(run_dir),
                expected_query_ids=["q-match", "q-missed", "q-no-mass"],
                sqlite_cache_mib=4,
            )

    def test_query_bindings_and_artifact_paths_are_pinned(self) -> None:
        run_dir = self._run_coverage()
        with self.assertRaisesRegex(CoverageReplayError, "unexpected query ID"):
            open_structure_library_replay_inputs(
                run_dir,
                expected_summary_sha256=self._summary_hash(run_dir),
                expected_query_ids=["q-match", "wrong-query", "q-no-mass"],
                sqlite_cache_mib=4,
            )

        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["outputs"]["query_coverage"]["path"] = "../query_coverage.tsv"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(CoverageReplayError, "fixed filename"):
            open_structure_library_replay_inputs(
                run_dir,
                expected_summary_sha256=self._summary_hash(run_dir),
                expected_query_ids=["q-match", "q-missed", "q-no-mass"],
                sqlite_cache_mib=4,
            )

    def test_replay_rejects_a_resigned_pool_with_inconsistent_distinct_count(self) -> None:
        run_dir = self._run_coverage()
        path = run_dir / "official_pools.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        cco_record = next(record for record in records if record["source_key"] == "CCO")
        cco_record["candidates"][0]["identity_2d"] = None
        cco_record["candidates"][0]["graph_eligible"] = False
        path.write_text(
            "\n".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) for record in records)
            + "\n",
            encoding="utf-8",
        )
        expected_summary_sha256 = self._resign_output(run_dir, "official_pools", "official_pools.jsonl")
        replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=expected_summary_sha256,
            expected_query_ids=["q-match", "q-missed", "q-no-mass"],
            sqlite_cache_mib=4,
        )
        with self.assertRaisesRegex(CoverageReplayError, "official distinct count mismatch"):
            with replay:
                queries = replay.iter_queries()
                query = next(queries)
                list(query.iter_official_candidates())

    def test_unconsumed_arm_or_query_stream_is_not_a_successful_replay(self) -> None:
        run_dir = self._run_coverage()
        replay = open_structure_library_replay_inputs(
            run_dir,
            expected_summary_sha256=self._summary_hash(run_dir),
            expected_query_ids=["q-match", "q-missed", "q-no-mass"],
            sqlite_cache_mib=4,
        )
        with self.assertRaisesRegex(ReplayIncompleteError, "unconsumed candidate streams"):
            with replay:
                queries = replay.iter_queries()
                query = next(queries)
                list(query.iter_official_candidates())
                next(queries)


if __name__ == "__main__":
    unittest.main()
