"""Synthetic tests for the digest-bound structure-library context audit."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from array import array
from contextlib import closing
from pathlib import Path

from SpecEmbedding.utils.structure_library_candidate_context import (
    CONTEXT_FIELDS,
    CandidateContextAuditError,
    _CandidateOrderFingerprint,
    _ContextSummary,
    _count_library_candidate_keys,
    _count_official_candidates,
    _encode_library_formula_rows,
    _formula_code_at,
    _verify_context_readback,
    iter_candidate_context,
)
from SpecEmbedding.utils.structure_library_replay_inputs import ReplayCandidate, ReplayCandidateKey
from SpecEmbedding.utils.structure_library_validation import ValidationBinding


def _record(
    query_id: str,
    target_id: str,
    *,
    official_count: int = 2,
    library_count: int | None = 2,
    shared_count: int | None = 1,
    present: bool | None = True,
    eligible: bool | None = True,
    in_window: bool | None = True,
    official_competitors: int = 1,
    library_competitors: int | None = 1,
) -> dict[str, object]:
    return dict(zip(
        CONTEXT_FIELDS,
        (
            query_id,
            target_id,
            official_count,
            library_count,
            shared_count,
            present,
            eligible,
            in_window,
            official_competitors,
            library_competitors,
        ),
        strict=True,
    ))


def _serialize_records(records: list[dict[str, object]]) -> bytes:
    return b"".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=False).encode("utf-8") + b"\n"
        for record in records
    )


def _binding(
    query_id: str = "q1",
    target_id: str = "TARGET-I14",
    neutral_mass: float | None = 46.0,
) -> ValidationBinding:
    return ValidationBinding(
        query_id=query_id,
        source_data_row=5,
        validation_index=0,
        target_smiles="CCO",
        target_canonical_smiles="CCO",
        target_identity_2d=target_id,
        precursor_mz=47.007276 if neutral_mass is not None else None,
        adduct="[M+H]+" if neutral_mass is not None else None,
        neutral_mass=neutral_mass,
        neutral_mass_status="valid" if neutral_mass is not None else "missing",
    )


class CandidateContextAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="candidate-context-")
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_library_formula_codes_use_zero_based_source_rows_and_reject_missing_or_upper_bound(self):
        database = self.root / "index.sqlite"
        with closing(sqlite3.connect(database)) as connection:
            with connection:
                connection.execute(
                    "CREATE TABLE candidate_rows (source_row INTEGER PRIMARY KEY, formula TEXT, smiles TEXT)"
                )
                connection.executemany(
                    "INSERT INTO candidate_rows VALUES (?, ?, ?)",
                    ((0, "C2H6O", "CCO"), (2, "C3H8O", "CCCO")),
                )

        codes, max_smiles_chars = _encode_library_formula_rows(
            database,
            {"C2H6O": 2},
            max_source_rows=3,
            expected_candidate_rows=2,
        )
        self.assertEqual(len(codes), 3)
        self.assertEqual(codes.itemsize, 2)
        self.assertEqual(list(codes), [2, 0, 1])
        self.assertEqual(max_smiles_chars, 4)
        self.assertEqual(_formula_code_at(codes, 0, query_id="q0"), 2)
        self.assertEqual(_formula_code_at(codes, 2, query_id="q2"), 1)
        with self.assertRaisesRegex(CandidateContextAuditError, "no formula encoding"):
            _formula_code_at(codes, 1, query_id="missing")
        with self.assertRaisesRegex(CandidateContextAuditError, "outside the encoded table"):
            _formula_code_at(codes, 3, query_id="upper-bound")

        invalid_database = self.root / "upper-bound.sqlite"
        with closing(sqlite3.connect(invalid_database)) as connection:
            with connection:
                connection.execute(
                    "CREATE TABLE candidate_rows (source_row INTEGER PRIMARY KEY, formula TEXT, smiles TEXT)"
                )
                connection.execute("INSERT INTO candidate_rows VALUES (3, 'C2H6O', 'CCO')")
        with self.assertRaisesRegex(CandidateContextAuditError, "outside 0..2"):
            _encode_library_formula_rows(
                invalid_database,
                {"C2H6O": 2},
                max_source_rows=3,
                expected_candidate_rows=1,
            )

    def test_official_and_library_counts_deduplicate_by_i14_and_count_formula_competitors(self):
        fingerprint = _CandidateOrderFingerprint("official")
        official_candidates = [
            ReplayCandidate(0, 0, "TARGET-I14", "CCO"),
            ReplayCandidate(2, 1, "COMPETITOR-I14", "COC"),
        ]
        official = _count_official_candidates(
            official_candidates,
            query_id="q1",
            target_id="TARGET-I14",
            target_formula_code=2,
            formula_codes={"C2H6O": 2},
            fingerprint=fingerprint,
        )
        self.assertEqual(official[:2], (2, 1))
        self.assertEqual(official[2], {"TARGET-I14", "COMPETITOR-I14"})

        library_fingerprint = _CandidateOrderFingerprint("library")
        library = _count_library_candidate_keys(
            [
                ReplayCandidateKey(0, 0, "COMPETITOR-I14"),
                ReplayCandidateKey(1, 1, "TARGET-I14"),
                ReplayCandidateKey(2, 2, "OTHER-I14"),
            ],
            query_id="q1",
            target_id="TARGET-I14",
            target_formula_code=2,
            official_ids=official[2],
            row_codes=array("H", [2, 2, 1]),
            fingerprint=library_fingerprint,
        )
        self.assertEqual(library, (3, 2, 1))

        with self.assertRaisesRegex(CandidateContextAuditError, "repeated an I14"):
            _count_official_candidates(
                [ReplayCandidate(0, 0, "DUPLICATE", "CCO"), ReplayCandidate(1, 1, "DUPLICATE", "CCO")],
                query_id="q-duplicate",
                target_id="TARGET-I14",
                target_formula_code=2,
                formula_codes={"C2H6O": 2},
                fingerprint=_CandidateOrderFingerprint("official"),
            )
        with self.assertRaisesRegex(CandidateContextAuditError, "repeated a shared I14"):
            _count_library_candidate_keys(
                [ReplayCandidateKey(0, 0, "COMPETITOR-I14"), ReplayCandidateKey(1, 1, "COMPETITOR-I14")],
                query_id="q-duplicate-library",
                target_id="TARGET-I14",
                target_formula_code=2,
                official_ids={"COMPETITOR-I14"},
                row_codes=array("H", [2, 2]),
                fingerprint=_CandidateOrderFingerprint("library"),
            )

    def test_candidate_pool_positions_must_start_at_zero_and_be_contiguous(self):
        with self.assertRaisesRegex(CandidateContextAuditError, "positions are not contiguous"):
            _count_official_candidates(
                [ReplayCandidate(0, 1, "A", "CCO")],
                query_id="q-official-position",
                target_id="TARGET-I14",
                target_formula_code=2,
                formula_codes={"C2H6O": 2},
                fingerprint=_CandidateOrderFingerprint("official"),
            )
        with self.assertRaisesRegex(CandidateContextAuditError, "positions are not contiguous"):
            _count_library_candidate_keys(
                [ReplayCandidateKey(0, 1, "A")],
                query_id="q-library-position",
                target_id="TARGET-I14",
                target_formula_code=2,
                official_ids=set(),
                row_codes=array("H", [2]),
                fingerprint=_CandidateOrderFingerprint("library"),
            )

    def test_candidate_order_fingerprint_is_deterministic_and_source_order_sensitive(self):
        def make_fingerprint(source_positions: tuple[int, int]) -> str:
            fingerprint = _CandidateOrderFingerprint("official")
            fingerprint.start_query(
                query_id="q1",
                target_id="TARGET-I14",
                validation_index=0,
                source_data_row=5,
                neutral_mass=46.0,
                ppm=10.0,
            )
            for pool_position, source_position in enumerate(source_positions):
                fingerprint.candidate(
                    pool_position=pool_position,
                    source_position=source_position,
                    identity_2d=f"I14-{source_position}",
                )
            fingerprint.end_query(2)
            return fingerprint.hexdigest()

        self.assertEqual(make_fingerprint((3, 8)), make_fingerprint((3, 8)))
        self.assertNotEqual(make_fingerprint((3, 8)), make_fingerprint((8, 3)))

    def test_context_iterator_checks_schema_count_digest_and_tampering(self):
        records = [_record("q1", "T1"), _record("q2", "T2", in_window=False)]
        context_path = self.root / "candidate_context.jsonl"
        raw = _serialize_records(records)
        context_path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        readback = list(iter_candidate_context(context_path, expected_sha256=digest, expected_query_count=2))
        self.assertEqual(readback, records)

        context_path.write_bytes(raw + _serialize_records([_record("q3", "T3")]))
        with self.assertRaisesRegex(CandidateContextAuditError, "more rows than expected|SHA-256"):
            list(iter_candidate_context(context_path, expected_sha256=digest, expected_query_count=2))

        context_path.write_bytes(_serialize_records([records[0], records[0]]))
        duplicate_digest = hashlib.sha256(context_path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(CandidateContextAuditError, "repeats query ID"):
            list(iter_candidate_context(context_path, expected_sha256=duplicate_digest, expected_query_count=2))

        reordered = dict(reversed(list(records[0].items())))
        context_path.write_text(json.dumps(reordered) + "\n", encoding="utf-8")
        reordered_digest = hashlib.sha256(context_path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(CandidateContextAuditError, "field order"):
            list(iter_candidate_context(context_path, expected_sha256=reordered_digest, expected_query_count=1))

    def test_independent_readback_binds_rows_and_summarizes_equal_target_weight(self):
        records = [
            _record("q1", "A", in_window=True),
            _record("q2", "A", in_window=True),
            _record("q3", "A", in_window=False),
            _record("q4", "B", in_window=False),
            _record(
                "q5",
                "C",
                library_count=None,
                shared_count=None,
                present=None,
                eligible=None,
                in_window=None,
                library_competitors=None,
            ),
        ]
        summary = _ContextSummary()
        for record in records:
            summary.add(record)
        result = summary.as_dict()
        coverage = result["target_identity_coverage"]
        self.assertEqual(coverage["target_i14_count"], 3)
        self.assertEqual(coverage["window_state_target_counts"]["partial_in_window"], 1)
        self.assertEqual(coverage["window_state_target_counts"]["none_in_window"], 1)
        self.assertEqual(coverage["window_state_target_counts"]["unknown_only"], 1)
        balanced = coverage["target_balanced_known_query_window_rate"]
        self.assertAlmostEqual(balanced["rate"], 1.0 / 3.0)
        self.assertEqual(balanced["known_target_i14_denominator"], 2)
        self.assertEqual(balanced["unknown_queries_excluded_from_within_target_rate"], 1)

        context_path = self.root / "readback.jsonl"
        bound_record = _record("q1", "TARGET-I14")
        raw = _serialize_records([bound_record])
        context_path.write_bytes(raw)
        digest, readback_summary = _verify_context_readback(
            context_path,
            expected_sha256=hashlib.sha256(raw).hexdigest(),
            bindings=[_binding()],
        )
        self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
        self.assertEqual(readback_summary["query_count"], 1)
        self.assertEqual(
            readback_summary["target_identity_coverage"]["window_state_target_counts"]["all_in_window"],
            1,
        )
        with self.assertRaisesRegex(CandidateContextAuditError, "query/target binding mismatch"):
            _verify_context_readback(
                context_path,
                expected_sha256=hashlib.sha256(raw).hexdigest(),
                bindings=[_binding(query_id="wrong")],
            )

    def test_empty_summary_reports_null_rates_and_all_zero_count_fields(self):
        summary = _ContextSummary().as_dict()
        self.assertEqual(summary["query_count"], 0)
        self.assertEqual(
            summary["candidate_and_competitor_counts"]["library_candidate_count"],
            {"queries_with_value": 0, "sum": 0, "median": None, "zero_queries": 0},
        )
        self.assertIsNone(
            summary["target_identity_coverage"]["target_balanced_known_query_window_rate"]["rate"]
        )


if __name__ == "__main__":
    unittest.main()
