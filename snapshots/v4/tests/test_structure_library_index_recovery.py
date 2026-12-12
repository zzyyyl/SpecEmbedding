"""Synthetic fail-closed tests for the bounded source-mass index recovery."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from SpecEmbedding.utils.structure_library_candidates import (
    MassWindow,
    StructureLibraryIndex,
    TargetAudit,
    build_structure_library_index,
    structure_identity_2d,
)
from SpecEmbedding.utils.structure_library_index_recovery import recover_source_mass_index_rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(smiles: str) -> tuple[str, float, str]:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return (
        structure_identity_2d(smiles),
        float(rdMolDescriptors.CalcExactMolWt(mol)),
        str(rdMolDescriptors.CalcMolFormula(mol)),
    )


def write_source(
    path: Path,
    smiles_values: list[str],
    *,
    missing_i14_rows: set[int] = frozenset(),
) -> list[dict[str, str]]:
    rows = []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("smiles", "formula", "mass", "i14"), delimiter="\t")
        writer.writeheader()
        for index, smiles in enumerate(smiles_values):
            identity, _, formula = describe(smiles)
            row = {
                "smiles": smiles,
                "formula": formula,
                "mass": "",
                "i14": "" if index in missing_i14_rows else identity,
            }
            writer.writerow(row)
            rows.append(row)
    return rows


def make_audit_row(
    source_row: int,
    row: dict[str, str],
    windows: tuple[MassWindow, ...],
    *,
    identity_failure: bool = False,
) -> dict[str, object]:
    identity, exact_mass, formula = describe(row["smiles"])
    screen_mass = float(row["mass"]) if row["mass"].strip() else exact_mass
    return {
        "source_row": source_row,
        "reason": "identity_error" if identity_failure else "eligible_structure_without_source_mass",
        "source_smiles": row["smiles"],
        "published_formula": row["formula"],
        "published_mass_text": row["mass"],
        "published_i14": row["i14"],
        "rdkit_identity": None if identity_failure else identity,
        "rdkit_exact_mass": exact_mass,
        "rdkit_formula": formula,
        "identity_retry": False,
        "identity_error": "synthetic identity failure" if identity_failure else None,
        "structure_ineligible_reason": None,
        "screen_mass_value_or_rdkit_if_missing_in_union": any(window.contains(screen_mass) for window in windows),
        "published_i14_is_target": False,
        "computed_i14_is_target": False,
    }


class StructureLibraryIndexRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source.tsv"
        self.index = self.root / "original.sqlite"
        self.audit_path = self.root / "unresolved_rows.json"
        self.output = self.root / "recovery_output"
        self.output.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def build_inputs(
        self,
        smiles_values: list[str],
        *,
        identity_failure: bool = False,
        missing_i14_rows: set[int] = frozenset(),
    ):
        rows = write_source(self.source, smiles_values, missing_i14_rows=missing_i14_rows)
        target_smiles = "c1ccccc1"
        _, _, target_formula = describe(target_smiles)
        first_mass = describe(smiles_values[0])[1]
        windows = (MassWindow("q", first_mass, 2.0),)
        if identity_failure:
            original_to_inchikey = Chem.MolToInchiKey

            def fail_selected(mol):
                if Chem.MolToSmiles(mol) == "CCO":
                    raise RuntimeError("synthetic identity failure")
                return original_to_inchikey(mol)

            with patch.object(Chem, "MolToInchiKey", side_effect=fail_selected):
                report = build_structure_library_index(
                    self.source,
                    self.index,
                    smiles_column="smiles",
                    mass_column="mass",
                    published_i14_column="i14",
                    source_mass_tolerance_da=0.001,
                    query_windows=windows,
                    target_audits=(TargetAudit("q", target_smiles),),
                    sqlite_cache_mib=4,
                    commit_rows=2,
                )
        else:
            report = build_structure_library_index(
                self.source,
                self.index,
                smiles_column="smiles",
                mass_column="mass",
                published_i14_column="i14",
                source_mass_tolerance_da=0.001,
                query_windows=windows,
                target_audits=(TargetAudit("q", target_smiles),),
                sqlite_cache_mib=4,
                commit_rows=2,
            )
        audit_rows = [
            make_audit_row(index, row, windows, identity_failure=identity_failure)
            for index, row in enumerate(rows)
        ]
        categories = {}
        for row in audit_rows:
            key = (
                row["reason"],
                row["structure_ineligible_reason"],
                bool(row["screen_mass_value_or_rdkit_if_missing_in_union"]),
            )
            categories[key] = categories.get(key, 0) + 1
        audit = {
            "source_rows": len(rows),
            "unresolved": len(audit_rows),
            "rdkit_version": rdBase.rdkitVersion,
            "categories": [
                {"reason": reason, "ineligible": ineligible, "mass_in_union": in_union, "count": count}
                for (reason, ineligible, in_union), count in sorted(categories.items(), key=repr)
            ],
            "published_i14_target_links": sum(bool(row["published_i14_is_target"]) for row in audit_rows),
            "computed_i14_target_links": sum(bool(row["computed_i14_is_target"]) for row in audit_rows),
            "identity_failure_errors": {
                error: sum(row["identity_error"] == error for row in audit_rows)
                for error in {row["identity_error"] for row in audit_rows if row["identity_error"] is not None}
            },
            "rows": audit_rows,
        }
        self.audit_path.write_text(json.dumps(audit, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        self.assertEqual(report.unresolved_rows, len(rows))
        return report, windows, audit

    def recover(self):
        return recover_source_mass_index_rows(
            self.source,
            self.index,
            self.audit_path,
            self.output,
            expected_source_sha256=sha256(self.source),
            expected_index_sha256=sha256(self.index),
            expected_audit_sha256=sha256(self.audit_path),
        )

    def test_only_exact_mass_in_window_row_is_inserted_and_receipt_is_bound(self):
        report, window, audit = self.build_inputs(["CCO", "CCN"], missing_i14_rows={0})
        original_hash = sha256(self.index)
        receipt = self.recover()

        self.assertEqual(receipt["status"], "complete")
        self.assertTrue(receipt["candidate_window_approved"])
        self.assertEqual(receipt["coverage_scope"], "verified_candidate_windows")
        self.assertEqual(receipt["inserted_rows"], [0])
        self.assertEqual(receipt["target_links_affected"], 0)
        self.assertEqual(receipt["source_rows"], report.source_rows)
        self.assertEqual(receipt["audited_unresolved_source_rows"], audit["unresolved"])
        self.assertEqual(receipt["assay_sha256"], sha256(self.audit_path))
        self.assertEqual(sha256(self.index), original_hash)
        original_conn = sqlite3.connect(self.index)
        try:
            original_malformed_rows = original_conn.execute(
                "SELECT source_row, reason FROM malformed_rows ORDER BY source_row, reason"
            ).fetchall()
        finally:
            original_conn.close()

        recovered_index = self.output / "structure_library.sqlite"
        metadata_path = self.output / "recovery_metadata.json"
        metadata_bytes = metadata_path.read_bytes()
        self.assertEqual(json.loads(metadata_bytes), receipt)
        conn = sqlite3.connect(recovered_index)
        try:
            metadata = dict(conn.execute("SELECT key, value FROM metadata"))
            self.assertEqual(metadata["recovery_json"].encode("utf-8"), metadata_bytes)
            self.assertEqual(metadata["coverage_scope"], "verified_candidate_windows")
            self.assertEqual(metadata["candidate_window_approved"], "true")
            self.assertEqual(metadata["report_json"], json.dumps(report.__dict__, sort_keys=True))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM unresolved_rows").fetchone()[0], 2)
            self.assertEqual(
                conn.execute("SELECT source_row, reason FROM malformed_rows ORDER BY source_row, reason").fetchall(),
                original_malformed_rows,
            )
            candidates = conn.execute(
                "SELECT source_row, identity_2d, screening_mass, published_i14 "
                "FROM candidate_rows ORDER BY source_row"
            ).fetchall()
        finally:
            conn.close()
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0][0], 0)
        self.assertAlmostEqual(candidates[0][2], describe("CCO")[1])
        self.assertEqual(candidates[0][3], "")
        with StructureLibraryIndex(recovered_index, sqlite_cache_mib=4) as index:
            self.assertEqual([candidate.source_row for candidate in index.iter_candidates(window[0])], [0])

    def test_digest_failure_does_not_write_original_or_publish(self):
        self.build_inputs(["CCO"])
        original_hash = sha256(self.index)
        with self.assertRaisesRegex(ValueError, "diagnostic SHA-256"):
            recover_source_mass_index_rows(
                self.source,
                self.index,
                self.audit_path,
                self.output,
                expected_source_sha256=sha256(self.source),
                expected_index_sha256=sha256(self.index),
                expected_audit_sha256="0" * 64,
            )
        self.assertEqual(sha256(self.index), original_hash)
        self.assertFalse((self.output / "structure_library.sqlite").exists())
        self.assertFalse((self.output / "recovery_metadata.json").exists())
        self.assertEqual(list(self.output.iterdir()), [])

    def test_identity_failure_with_in_window_mass_fails_closed_without_publication(self):
        self.build_inputs(["CCO"], identity_failure=True)
        original_hash = sha256(self.index)
        original_audit = self.audit_path.read_bytes()
        original_conn = sqlite3.connect(self.index)
        try:
            original_db_rows = original_conn.execute(
                "SELECT source_row, reason FROM unresolved_rows ORDER BY source_row"
            ).fetchall()
        finally:
            original_conn.close()
        with patch.object(Chem, "MolToInchiKey", side_effect=RuntimeError("synthetic identity failure")):
            with self.assertRaisesRegex(ValueError, "identity failure intersects a registered mass window"):
                self.recover()
        self.assertEqual(sha256(self.index), original_hash)
        self.assertEqual(self.audit_path.read_bytes(), original_audit)
        conn = sqlite3.connect(self.index)
        try:
            unresolved = conn.execute(
                "SELECT source_row, reason FROM unresolved_rows ORDER BY source_row"
            ).fetchall()
            self.assertEqual(unresolved, original_db_rows)
            self.assertIsNone(conn.execute("SELECT value FROM metadata WHERE key='recovery_json'").fetchone())
        finally:
            conn.close()
        self.assertFalse((self.output / "structure_library.sqlite").exists())
        self.assertFalse((self.output / "recovery_metadata.json").exists())
        self.assertEqual(list(self.output.iterdir()), [])

    def test_zero_mass_is_allowed_only_for_identity_error_dummy_outside_windows(self):
        with self.source.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("smiles", "formula", "mass", "i14"), delimiter="\t")
            writer.writeheader()
            writer.writerow({"smiles": "*", "formula": "*", "mass": "0.0", "i14": ""})
        target_smiles = "c1ccccc1"
        window = MassWindow("q", describe("CCO")[1], 2.0)
        report = build_structure_library_index(
            self.source,
            self.index,
            smiles_column="smiles",
            mass_column="mass",
            published_i14_column="i14",
            source_mass_tolerance_da=0.001,
            query_windows=(window,),
            target_audits=(TargetAudit("q", target_smiles),),
            sqlite_cache_mib=4,
            commit_rows=1,
        )
        self.assertEqual(report.unresolved_rows, 1)
        audit_row = {
            "source_row": 0,
            "reason": "identity_error",
            "source_smiles": "*",
            "published_formula": "*",
            "published_mass_text": "0.0",
            "published_i14": None,
            "rdkit_identity": None,
            "rdkit_exact_mass": 0.0,
            "rdkit_formula": "*",
            "identity_retry": False,
            "identity_error": "ValueError: RDKit did not produce an InChIKey",
            "structure_ineligible_reason": None,
            "screen_mass_value_or_rdkit_if_missing_in_union": False,
            "published_i14_is_target": False,
            "computed_i14_is_target": False,
        }
        audit = {
            "source_rows": 1,
            "unresolved": 1,
            "rdkit_version": rdBase.rdkitVersion,
            "categories": [{
                "reason": "identity_error",
                "ineligible": None,
                "mass_in_union": False,
                "count": 1,
            }],
            "published_i14_target_links": 0,
            "computed_i14_target_links": 0,
            "identity_failure_errors": {audit_row["identity_error"]: 1},
            "rows": [audit_row],
        }
        self.audit_path.write_text(json.dumps(audit, sort_keys=True, separators=(",", ":")), encoding="utf-8")

        receipt = recover_source_mass_index_rows(
            self.source,
            self.index,
            self.audit_path,
            self.output,
            expected_source_sha256=sha256(self.source),
            expected_index_sha256=sha256(self.index),
            expected_audit_sha256=sha256(self.audit_path),
        )
        self.assertEqual(receipt["inserted_rows"], [])
        self.assertEqual(receipt["row_decisions"][0]["exact_mass"], 0.0)
        self.assertFalse(receipt["row_decisions"][0]["screen_mass_in_union"])
        conn = sqlite3.connect(self.output / "structure_library.sqlite")
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM candidate_rows").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM unresolved_rows").fetchone()[0], 1)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
