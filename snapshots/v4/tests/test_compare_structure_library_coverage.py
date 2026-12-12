"""Synthetic CLI tests for the first-phase structure-library comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from SpecEmbedding.utils.structure_library_candidates import (
    MassWindow,
    StructureLibraryIndex,
    TargetAudit,
    build_structure_library_index,
    structure_identity_2d,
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


class CompareStructureLibraryCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="structure-coverage-cli-")
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _make_sources(self, *, corrupt_library_mass: bool = False) -> Dict[str, Path]:
        raw_path = self.root / "MassSpecGym1.5.tsv"
        cco_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCO")))
        ccn_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCN")))
        rows = [
            {"identifier": "q-match", "smiles": "CCO", "fold": "val",
             "precursor_mz": repr(cco_mass + MASS_H), "adduct": "[M+H]+"},
            {"identifier": "q-missed", "smiles": "CCN", "fold": "val",
             "precursor_mz": repr(ccn_mass + MASS_H), "adduct": "[M+H]+"},
            {"identifier": "q-no-mass", "smiles": "COC", "fold": "val",
             "precursor_mz": "", "adduct": "[M+Na]+"},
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
        for smiles in ("CCO", "COC"):
            exact_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))
            if corrupt_library_mass and smiles == "CCO":
                exact_mass += 1.0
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

        sources = {"raw": raw_path, "official": official_path, "library": library_path}
        self.assertLess(sum(path.stat().st_size for path in sources.values()), 1024 * 1024)
        return sources

    def _command(
        self,
        sources: Dict[str, Path],
        output_root: Path,
        *,
        wrong_raw_hash: bool = False,
        workers: int = 0,
        ppm: float = 10.0,
    ) -> List[str]:
        raw_hash = _sha256(sources["raw"])
        if wrong_raw_hash:
            raw_hash = "0" * 64
        return [
            sys.executable,
            "-m",
            MODULE,
            "--raw-validation-tsv", str(sources["raw"]),
            "--expected-raw-validation-sha256", raw_hash,
            "--official-candidate-json", str(sources["official"]),
            "--expected-official-candidate-sha256", _sha256(sources["official"]),
            "--structure-library-tsv", str(sources["library"]),
            "--expected-structure-library-sha256", _sha256(sources["library"]),
            "--output-root", str(output_root.resolve()),
            "--adduct-transform", "[M+H]+,1,-1.007276",
            "--adduct-transform", "[M+Na]+,1,-22.989218",
            "--ppm", str(ppm),
            "--exclusions", "none",
            "--expected-raw-validation-rows", "3",
            "--expected-retained-validation-rows", "3",
            "--identifier-field", "identifier",
            "--target-smiles-field", "smiles",
            "--fold-field", "fold",
            "--precursor-mz-field", "precursor_mz",
            "--adduct-field", "adduct",
            "--validation-fold", "val",
            "--library-smiles-column", "smiles",
            "--library-mass-column", "mass",
            "--library-i14-column", "inchi14",
            "--library-source-mass-tolerance-da", "0.000001",
            "--sqlite-cache-mib", "4",
            "--commit-rows", "2",
            "--rdkit-workers", str(workers),
            "--rdkit-batch-rows", "2",
            "--rdkit-prefetch-batches", "2",
            "--max-source-row-bytes", "131072",
            "--max-source-field-chars", "65536",
            "--max-official-candidates-per-entry", "256",
        ]

    def _run(
        self,
        sources: Dict[str, Path],
        *,
        wrong_raw_hash: bool = False,
        workers: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        output_root = self.root / "runs"
        output_root.mkdir(exist_ok=True)
        return subprocess.run(
            self._command(sources, output_root, wrong_raw_hash=wrong_raw_hash, workers=workers),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_normal_cli_preserves_full_denominator_and_both_candidate_arms(self) -> None:
        sources = self._make_sources()
        result = self._run(sources)
        self.assertEqual(result.returncode, 0, result.stderr)
        run_dir = Path(result.stdout.strip())
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["validation_counts"]["retained_validation_rows"], 3)
        self.assertEqual(summary["comparison_counts"]["full_retained_validation_denominator"], 3)
        self.assertEqual(summary["comparison_counts"]["official_original_slot_count_sum_per_query"], 6)
        self.assertEqual(summary["comparison_counts"]["official_eligible_distinct_i14_count_sum_per_query"], 4)
        self.assertEqual(
            summary["comparison_counts"]["library_target_in_window_counts"],
            {"true": 1, "false": 1, "unknown": 1},
        )
        self.assertEqual(
            summary["protocol"]["rdkit_execution"],
            {
                "workers": 0,
                "batch_rows": 1,
                "prefetch_batches": 0,
                "max_in_flight_rows": 1,
                "max_source_row_bytes": 131072,
                "max_source_field_chars": 65536,
            },
        )
        self.assertEqual(summary["library_index_report"]["rdkit_workers"], 0)

        with (run_dir / "query_coverage.tsv").open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual([row["validation_index"] for row in rows], ["0", "1", "2"])
        by_id = {row["query_id"]: row for row in rows}
        self.assertEqual(by_id["q-match"]["official_original_slot_count"], "4")
        self.assertEqual(by_id["q-match"]["official_eligible_distinct_i14_count"], "2")
        self.assertEqual(by_id["q-match"]["library_target_in_window"], "true")
        self.assertEqual(by_id["q-match"]["library_crosscheck_status"], "match")
        self.assertEqual(by_id["q-match"]["shared_candidate_identity_count"], "1")
        self.assertEqual(by_id["q-match"]["library_target_candidate_source_row"], "0")
        self.assertEqual(by_id["q-missed"]["official_pool_status"], "target_not_in_source_list")
        self.assertEqual(by_id["q-missed"]["library_status"], "target_not_in_library")
        self.assertEqual(by_id["q-no-mass"]["neutral_mass_status"], "missing_precursor_mz")
        self.assertEqual(by_id["q-no-mass"]["library_target_in_window"], "unknown")
        self.assertEqual(by_id["q-no-mass"]["library_distinct_i14_count"], "unknown")
        self.assertEqual(by_id["q-no-mass"]["library_target_present"], "true")

        pool_records = [
            json.loads(line)
            for line in (run_dir / "official_pools.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        cco_pool = next(record for record in pool_records if record["source_key"] == "CCO")
        self.assertEqual([candidate["source_position"] for candidate in cco_pool["candidates"]], [0, 1, 2, 3])
        self.assertEqual(cco_pool["target_candidate_positions"], [1, 2])
        self.assertEqual(cco_pool["eligible_distinct_i14_count"], 2)
        self.assertEqual(
            cco_pool["candidates"][1]["identity_2d"],
            by_id["q-match"]["target_identity_2d"],
        )
        self.assertIsNone(cco_pool["candidates"][3]["identity_2d"])

        with StructureLibraryIndex(run_dir / "structure_library.sqlite", sqlite_cache_mib=4) as index:
            index.require_formal_coverage()
            coverage = index.target_coverage("q-match")
            self.assertEqual(coverage.target_identity_2d, by_id["q-match"]["target_identity_2d"])
            window = MassWindow("q-match", float(by_id["q-match"]["neutral_mass"]), 10.0)
            self.assertEqual(len(list(index.iter_candidates(window))), 2)

        for source_name, key in (("raw", "raw_validation_tsv"), ("official", "official_candidate_json"),
                                 ("library", "structure_library_tsv")):
            self.assertEqual(summary["sources"][key]["sha256"], _sha256(sources[source_name]))
            self.assertEqual(summary["sources"][key]["stat_before"], summary["sources"][key]["stat_after"])
        self.assertEqual(set(summary["outputs"]), {"query_coverage", "official_pools", "structure_library_index"})
        output_paths = {
            "query_coverage": run_dir / "query_coverage.tsv",
            "official_pools": run_dir / "official_pools.jsonl",
            "structure_library_index": run_dir / "structure_library.sqlite",
        }
        for name, output_path in output_paths.items():
            self.assertEqual(summary["outputs"][name]["sha256"], _sha256(output_path))
            self.assertEqual(summary["outputs"][name]["size_bytes"], output_path.stat().st_size)

    def test_parallel_cli_keeps_semantic_outputs_and_records_bounds(self) -> None:
        sources = self._make_sources()
        serial_result = self._run(sources)
        parallel_result = self._run(sources, workers=2)
        self.assertEqual(serial_result.returncode, 0, serial_result.stderr)
        self.assertEqual(parallel_result.returncode, 0, parallel_result.stderr)
        serial_dir = Path(serial_result.stdout.strip())
        parallel_dir = Path(parallel_result.stdout.strip())
        serial_summary = json.loads((serial_dir / "summary.json").read_text(encoding="utf-8"))
        parallel_summary = json.loads((parallel_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(
            serial_summary["outputs"]["query_coverage"]["sha256"],
            parallel_summary["outputs"]["query_coverage"]["sha256"],
        )
        self.assertEqual(
            serial_summary["outputs"]["official_pools"]["sha256"],
            parallel_summary["outputs"]["official_pools"]["sha256"],
        )
        self.assertEqual(parallel_summary["library_index_report"]["rdkit_workers"], 2)
        self.assertEqual(parallel_summary["library_index_report"]["rdkit_batch_rows"], 2)
        self.assertEqual(parallel_summary["library_index_report"]["rdkit_prefetch_batches"], 2)
        self.assertEqual(parallel_summary["library_index_report"]["rdkit_max_in_flight_rows"], 4)
        self.assertEqual(
            parallel_summary["protocol"]["rdkit_execution"]["max_in_flight_rows"],
            4,
        )
        self.assertEqual(
            parallel_summary["library_index_report"]["malformed_by_reason"],
            serial_summary["library_index_report"]["malformed_by_reason"],
        )
        self.assertEqual(
            parallel_summary["library_index_report"]["ineligible_by_reason"],
            serial_summary["library_index_report"]["ineligible_by_reason"],
        )

    def test_checksum_failure_happens_before_run_directory_or_source_parsing(self) -> None:
        sources = self._make_sources()
        result = self._run(sources, wrong_raw_hash=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch for raw_validation_tsv", result.stderr)
        output_root = self.root / "runs"
        self.assertEqual(list(output_root.iterdir()), [])

    def test_verified_source_execution_failure_never_publishes_complete_summary(self) -> None:
        sources = self._make_sources(corrupt_library_mass=True)
        result = self._run(sources)
        self.assertNotEqual(result.returncode, 0)
        output_root = self.root / "runs"
        run_dirs = list(output_root.iterdir())
        self.assertEqual(len(run_dirs), 1)
        run_dir = run_dirs[0]
        self.assertFalse((run_dir / "summary.json").exists())
        failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["status"], "failed")
        self.assertTrue(failure["source_digests_verified"])
        self.assertEqual(failure["stage"], "structure_library_index")
        self.assertIn("Source mass mismatch", failure["error"])

    def test_audited_candidate_window_recovery_exports_scoped_truth(self) -> None:
        sources = self._make_sources()
        acid = Chem.MolFromSmiles("CC(=O)O")
        self.assertIsNotNone(acid)
        acid_mass = float(rdMolDescriptors.CalcExactMolWt(acid))
        acid_i14 = structure_identity_2d("CC(=O)O")
        with sources["library"].open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("smiles", "mass", "inchi14"),
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writerow({"smiles": "CC(=O)O", "mass": "", "inchi14": acid_i14})

        original_index = self.root / "degraded_original.sqlite"
        cco_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCO")))
        ccn_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCN")))
        windows = (
            MassWindow("q-match", cco_mass, 400000.0),
            MassWindow("q-missed", ccn_mass, 400000.0),
        )
        build_report = build_structure_library_index(
            sources["library"],
            original_index,
            smiles_column="smiles",
            mass_column="mass",
            published_i14_column="inchi14",
            source_mass_tolerance_da=0.000001,
            query_windows=windows,
            target_audits=(
                TargetAudit("q-match", "CCO"),
                TargetAudit("q-missed", "CCN"),
                TargetAudit("q-no-mass", "COC"),
            ),
            sqlite_cache_mib=4,
            commit_rows=2,
        )
        self.assertFalse(build_report.formal_ready)
        audit_row = {
            "source_row": 2,
            "reason": "eligible_structure_without_source_mass",
            "source_smiles": "CC(=O)O",
            "published_formula": str(rdMolDescriptors.CalcMolFormula(acid)),
            "published_mass_text": "",
            "published_i14": acid_i14,
            "rdkit_identity": acid_i14,
            "rdkit_exact_mass": acid_mass,
            "rdkit_formula": str(rdMolDescriptors.CalcMolFormula(acid)),
            "identity_retry": False,
            "identity_error": None,
            "structure_ineligible_reason": None,
            "screen_mass_value_or_rdkit_if_missing_in_union": True,
            "published_i14_is_target": False,
            "computed_i14_is_target": False,
        }
        audit_path = self.root / "unresolved_audit.json"
        audit_path.write_text(
            json.dumps(
                {
                    "source_rows": 3,
                    "unresolved": 1,
                    "rdkit_version": rdBase.rdkitVersion,
                    "categories": [
                        {
                            "reason": "eligible_structure_without_source_mass",
                            "ineligible": None,
                            "mass_in_union": True,
                            "count": 1,
                        }
                    ],
                    "published_i14_target_links": 0,
                    "computed_i14_target_links": 0,
                    "identity_failure_errors": {},
                    "rows": [audit_row],
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        output_root = self.root / "recovery_runs"
        output_root.mkdir()
        command = self._command(sources, output_root, ppm=400000.0)
        command.extend(
            [
                "--audited-candidate-window-recovery",
                "--recovery-index",
                str(original_index),
                "--expected-recovery-index-sha256",
                _sha256(original_index),
                "--recovery-audit",
                str(audit_path),
                "--expected-recovery-audit-sha256",
                _sha256(audit_path),
            ]
        )
        original_index_sha256 = _sha256(original_index)
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        run_dir = Path(result.stdout.strip())
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["coverage_scope"], "verified_candidate_windows")
        self.assertEqual(summary["library_index_report"], build_report.__dict__)
        self.assertFalse(summary["library_index_report"]["formal_ready"])
        self.assertEqual(summary["index_recovery"]["coverage_scope"], "verified_candidate_windows")
        self.assertTrue(summary["index_recovery"]["candidate_window_approved"])
        self.assertEqual(summary["index_recovery"]["original_index_sha256"], original_index_sha256)
        self.assertEqual(
            summary["outputs"]["index_recovery_metadata"]["sha256"],
            _sha256(run_dir / "recovery_metadata.json"),
        )
        self.assertEqual(
            json.loads((run_dir / "recovery_metadata.json").read_text(encoding="utf-8")),
            summary["index_recovery"],
        )
        self.assertEqual(
            summary["comparison_counts"]["library_global_scope_counts"],
            {
                "scope": "observed_indexed_rows_only",
                "observed_positive_count_semantics": "lower_bound",
                "presence": {"true": 2, "false": 0, "unknown": 1},
                "eligibility": {"true": 2, "false": 0, "unknown": 1},
            },
        )
        self.assertEqual(_sha256(original_index), original_index_sha256)
        with (run_dir / "query_coverage.tsv").open("r", encoding="utf-8", newline="") as handle:
            by_id = {row["query_id"]: row for row in csv.DictReader(handle, delimiter="\t")}
        self.assertEqual(by_id["q-match"]["library_target_in_window"], "true")
        self.assertEqual(by_id["q-match"]["library_crosscheck_status"], "verified_candidate_window")
        self.assertEqual(by_id["q-missed"]["library_target_in_window"], "false")
        self.assertEqual(by_id["q-missed"]["library_target_present"], "unknown")
        self.assertEqual(by_id["q-missed"]["library_target_eligible"], "unknown")
        self.assertEqual(by_id["q-missed"]["library_status"], "not_in_window_library_presence_unknown")
        self.assertEqual(by_id["q-no-mass"]["library_target_in_window"], "unknown")
        self.assertEqual(by_id["q-no-mass"]["library_target_present"], "true")

    def test_recovery_inputs_require_explicit_scope_switch_and_complete_hashes(self) -> None:
        sources = self._make_sources()
        output_root = self.root / "runs"
        output_root.mkdir()
        command = self._command(sources, output_root)
        command.append("--audited-candidate-window-recovery")
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("recovery-index", result.stderr)
        self.assertEqual(list(output_root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
