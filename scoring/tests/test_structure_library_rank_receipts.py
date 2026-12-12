"""Synthetic receipt writer/readback checks for paired rank evidence."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType

from SpecEmbedding.utils.structure_library_paired_scoring import PairedScoringResult
from SpecEmbedding.utils.structure_library_rank_analysis import (
    ArmQueryObservation,
    ArmRankingObservation,
    CandidateCoverageRecord,
    PairedQueryObservation,
)
from SpecEmbedding.utils.structure_library_rank_receipts import (
    RankReceiptError,
    read_paired_rank_receipts,
    write_paired_rank_receipts,
)

I_A = "AAAAAAAAAAAAAA"
I_B = "BBBBBBBBBBBBBB"
I_C = "CCCCCCCCCCCCCC"
I_T = "TTTTTTTTTTTTTT"
CHECKPOINT_SHA = "1" * 64
COVERAGE_SHA = "2" * 64
RAW_SHA = "3" * 64
VECTOR_SHA = "4" * 64
QUERY_IDS = ("q-1", "q-2")


def _arm(
    query_id: str,
    *,
    candidate_count: int,
    target_in_pool: bool,
    base_rank: int | None,
    reranked_rank: int | None,
    base_ids: tuple[str, ...],
    reranked_ids: tuple[str, ...],
) -> ArmQueryObservation:
    return ArmQueryObservation(
        coverage=CandidateCoverageRecord(
            query_id=query_id,
            target_id=I_T,
            candidate_count=candidate_count,
            target_in_pool=target_in_pool,
        ),
        ranking=ArmRankingObservation(
            query_id=query_id,
            candidate_count=candidate_count,
            target_in_pool=target_in_pool,
            base_target_rank=base_rank,
            reranked_target_rank=reranked_rank,
            base_shortlist_ids=base_ids,
            reranked_shortlist_ids=reranked_ids,
        ),
    )


def _observations() -> tuple[PairedQueryObservation, PairedQueryObservation]:
    q1 = PairedQueryObservation(
        query_id="q-1",
        arms={
            "official": _arm(
                "q-1",
                candidate_count=4,
                target_in_pool=True,
                base_rank=3,
                reranked_rank=3,
                base_ids=(I_A, I_B),
                reranked_ids=(I_B, I_A),
            ),
            "library": _arm(
                "q-1",
                candidate_count=4,
                target_in_pool=True,
                base_rank=1,
                reranked_rank=2,
                base_ids=(I_T, I_A),
                reranked_ids=(I_A, I_T),
            ),
        },
    )
    q2 = PairedQueryObservation(
        query_id="q-2",
        arms={
            "official": _arm(
                "q-2",
                candidate_count=1,
                target_in_pool=False,
                base_rank=None,
                reranked_rank=None,
                base_ids=(I_C,),
                reranked_ids=(I_C,),
            ),
            "library": _arm(
                "q-2",
                candidate_count=1,
                target_in_pool=False,
                base_rank=None,
                reranked_rank=None,
                base_ids=(I_B,),
                reranked_ids=(I_B,),
            ),
        },
    )
    return q1, q2


class StructureLibraryRankReceiptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="rank-receipt-test-")
        self.root = Path(self.temporary_directory.name)
        self.receipt = self.root / "rank_receipts.jsonl"
        self.metadata = self.root / "rank_receipts.json"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write(self, rows):
        return write_paired_rank_receipts(
            rows,
            self.receipt,
            self.metadata,
            checkpoint_sha256=CHECKPOINT_SHA,
            coverage_summary_sha256=COVERAGE_SHA,
            raw_validation_tsv_sha256=RAW_SHA,
            vector_bank_manifest_sha256=VECTOR_SHA,
            shortlist_k=2,
            expected_query_ids=QUERY_IDS,
            selected_cutoff=1,
        )

    def _read(self):
        return read_paired_rank_receipts(
            self.receipt,
            self.metadata,
            checkpoint_sha256=CHECKPOINT_SHA,
            coverage_summary_sha256=COVERAGE_SHA,
            raw_validation_tsv_sha256=RAW_SHA,
            vector_bank_manifest_sha256=VECTOR_SHA,
            expected_shortlist_k=2,
            expected_query_ids=QUERY_IDS,
            expected_selected_cutoff=1,
        )

    def test_roundtrip_preserves_rank_evidence_and_recomputes_signed_contrast(self) -> None:
        q1, q2 = _observations()
        first = PairedScoringResult("q-1", q1, MappingProxyType({}), MappingProxyType({}))
        metadata = self._write((first, q2))

        lines = self.receipt.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        records = [json.loads(line) for line in lines]
        self.assertEqual([record["query_id"] for record in records], list(QUERY_IDS))
        self.assertEqual(
            records[0]["arms"]["library"]["ranking"]["base_shortlist_ids"],
            [I_T, I_A],
        )
        self.assertEqual(records[0]["arms"]["official"]["ranking"]["base_target_rank"], 3)
        self.assertEqual(records[0]["arms"]["official"]["ranking"]["reranked_target_rank"], 3)
        self.assertEqual(metadata["query_count"], 2)
        self.assertNotIn("query_audit", metadata["aggregate"])

        readback = self._read()
        aggregate = readback["aggregate"]
        contrast = aggregate["paired_full_denominator"]["paired_difference"]
        self.assertEqual(contrast["rerank_increment"]["recall_at_1"], -0.5)
        self.assertEqual(readback["receipt_sha256"], metadata["receipt_sha256"])

        with self.assertRaisesRegex(RankReceiptError, "input bindings"):
            read_paired_rank_receipts(
                self.receipt,
                self.metadata,
                checkpoint_sha256="9" * 64,
                coverage_summary_sha256=COVERAGE_SHA,
                raw_validation_tsv_sha256=RAW_SHA,
                vector_bank_manifest_sha256=VECTOR_SHA,
                expected_shortlist_k=2,
                expected_query_ids=QUERY_IDS,
            )

        with self.assertRaises(FileExistsError):
            self._write((q1, q2))

    def test_tampered_metadata_digest_and_truncated_jsonl_are_rejected(self) -> None:
        q1, q2 = _observations()
        self._write((q1, q2))
        receipt_bytes = self.receipt.read_bytes()
        metadata_bytes = self.metadata.read_bytes()

        changed_metadata = json.loads(metadata_bytes)
        changed_metadata["aggregate"]["paired_full_denominator"]["paired_difference"][
            "rerank_increment"
        ]["recall_at_1"] = 99.0
        self.metadata.write_text(json.dumps(changed_metadata), encoding="utf-8")
        with self.assertRaisesRegex(RankReceiptError, "signed contrasts"):
            self._read()
        self.metadata.write_bytes(metadata_bytes)

        self.receipt.write_bytes(receipt_bytes[:-6])
        with self.assertRaises(RankReceiptError):
            self._read()

    def test_incomplete_or_duplicate_input_never_publishes_success(self) -> None:
        q1, q2 = _observations()
        for rows in ((q1,), (q1, q1)):
            case_dir = self.root / f"case-{len(list(self.root.iterdir()))}"
            case_dir.mkdir()
            receipt = case_dir / "rank.jsonl"
            metadata = case_dir / "rank.json"
            with self.assertRaises(ValueError):
                write_paired_rank_receipts(
                    rows,
                    receipt,
                    metadata,
                    checkpoint_sha256=CHECKPOINT_SHA,
                    coverage_summary_sha256=COVERAGE_SHA,
                    raw_validation_tsv_sha256=RAW_SHA,
                    vector_bank_manifest_sha256=VECTOR_SHA,
                    shortlist_k=2,
                    expected_query_ids=QUERY_IDS,
                )
            self.assertFalse(receipt.exists())
            self.assertFalse(metadata.exists())
            self.assertEqual(list(case_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
