"""Synthetic tests for streaming base ranks and fixed-shortlist reranking."""

import unittest

from SpecEmbedding.utils.structure_library_shortlist import (
    BaseScoredCandidate,
    CandidateCountMismatchError,
    CandidateStreamError,
    ShortlistRerankError,
    TargetBaseScoreError,
    rank_and_rerank_query,
)


def _chunks(*chunks):
    for chunk in chunks:
        yield from chunk


class StructureLibraryShortlistTests(unittest.TestCase):
    def test_streaming_chunks_use_source_position_for_base_ties_and_keep_outside_rank(self):
        records = _chunks(
            [BaseScoredCandidate("A", 0, 3.0), BaseScoredCandidate("B", 1, 3.0)],
            [BaseScoredCandidate("C", 2, 5.0)],
            [BaseScoredCandidate("D", 3, 3.0)],
        )
        scorer_inputs = []

        def rerank(shortlist):
            scorer_inputs.append(shortlist)
            return [0.0, 1.0]

        result = rank_and_rerank_query(
            "q-outside",
            records,
            expected_candidate_count=4,
            target_id="B",
            target_base_score=3.0,
            shortlist_k=2,
            rerank_scorer=rerank,
        )

        self.assertEqual(scorer_inputs, [(('C', 5.0), ('A', 3.0))])
        self.assertEqual(result.candidate_count, result.expected_candidate_count)
        self.assertEqual(result.base_target_rank, 3)
        self.assertEqual(result.reranked_target_rank, 3)
        self.assertEqual(result.target_status, "outside_shortlist")
        self.assertEqual(result.base_shortlist_ids, ("C", "A"))
        self.assertEqual(result.reranked_shortlist_ids, ("A", "C"))
        self.assertNotIn("B", result.base_shortlist_ids)
        self.assertEqual(result.rerank_score_count, 2)

    def test_target_in_shortlist_can_move_only_within_fixed_k(self):
        records = _chunks(
            [BaseScoredCandidate("A", 4, 1.0)],
            [BaseScoredCandidate("B", 7, 1.0), BaseScoredCandidate("C", 9, 1.0)],
        )
        scorer_inputs = []

        def rerank(shortlist):
            scorer_inputs.append(shortlist)
            return [5.0, 8.0]

        result = rank_and_rerank_query(
            "q-inside",
            records,
            expected_candidate_count=3,
            target_id="B",
            target_base_score=1.0,
            shortlist_k=2,
            rerank_scorer=rerank,
        )

        self.assertEqual(scorer_inputs, [(('A', 1.0), ('B', 1.0))])
        self.assertEqual(result.base_target_rank, 2)
        self.assertEqual(result.reranked_target_rank, 1)
        self.assertEqual(result.target_status, "in_shortlist")
        self.assertEqual(result.base_shortlist_ids, ("A", "B"))
        self.assertEqual(result.reranked_shortlist_ids, ("B", "A"))
        self.assertEqual(
            [(item.candidate_id, item.source_position, item.base_score, item.replacement_score)
             for item in result.shortlist],
            [("A", 4, 1.0, 5.0), ("B", 7, 1.0, 8.0)],
        )

    def test_replacement_ties_also_use_original_source_position(self):
        result = rank_and_rerank_query(
            "q-rerank-ties",
            iter([
                BaseScoredCandidate("A", 10, 10.0),
                BaseScoredCandidate("B", 15, 9.0),
                BaseScoredCandidate("C", 20, 8.0),
            ]),
            expected_candidate_count=3,
            target_id="B",
            target_base_score=9.0,
            shortlist_k=3,
            rerank_scorer=lambda _shortlist: [3.0, 3.0, 5.0],
        )

        self.assertEqual(result.base_shortlist_ids, ("A", "B", "C"))
        self.assertEqual(result.reranked_shortlist_ids, ("C", "A", "B"))
        self.assertEqual(result.base_target_rank, 2)
        self.assertEqual(result.reranked_target_rank, 3)

    def test_absent_target_is_not_injected_and_has_explicit_none_ranks(self):
        scorer_inputs = []
        result = rank_and_rerank_query(
            "q-absent",
            iter([BaseScoredCandidate("A", 0, 1.0), BaseScoredCandidate("B", 3, 0.0)]),
            expected_candidate_count=2,
            target_id="MISSING",
            target_base_score=None,
            shortlist_k=1,
            rerank_scorer=lambda shortlist: scorer_inputs.append(shortlist) or [2.0],
        )

        self.assertFalse(result.target_in_pool)
        self.assertEqual(result.target_status, "absent")
        self.assertIsNone(result.base_target_rank)
        self.assertIsNone(result.reranked_target_rank)
        self.assertEqual(result.base_shortlist_ids, ("A",))
        self.assertNotIn("MISSING", result.base_shortlist_ids)
        self.assertEqual(scorer_inputs, [(('A', 1.0),)])

    def test_source_order_deduplication_contract_preserves_first_identity_position(self):
        # The raw library had duplicate identity A later in source order. The
        # upstream source-order deduplicator passes only A's first occurrence.
        result = rank_and_rerank_query(
            "q-deduped",
            iter([BaseScoredCandidate("A", 2, 2.0), BaseScoredCandidate("B", 5, 1.0)]),
            expected_candidate_count=2,
            target_id="A",
            target_base_score=2.0,
            shortlist_k=2,
            rerank_scorer=lambda shortlist: [score for _candidate_id, score in shortlist],
        )

        self.assertEqual([candidate.source_position for candidate in result.shortlist], [2, 5])
        self.assertEqual(result.base_target_rank, 1)
        self.assertEqual(result.reranked_target_rank, 1)

    def test_large_generator_is_consumed_once_with_only_fixed_k_sent_to_scorer(self):
        total = 20_000
        target_position = 12_345
        consumed = 0
        scorer_inputs = []

        def candidates():
            nonlocal consumed
            for position in range(total):
                consumed += 1
                yield BaseScoredCandidate(f"id-{position}", position, -float(position))

        result = rank_and_rerank_query(
            "q-large",
            candidates(),
            expected_candidate_count=total,
            target_id=f"id-{target_position}",
            target_base_score=-float(target_position),
            shortlist_k=8,
            rerank_scorer=lambda shortlist: scorer_inputs.append(shortlist) or [
                score for _candidate_id, score in shortlist
            ],
        )

        self.assertEqual(consumed, total)
        self.assertEqual(result.candidate_count, total)
        self.assertEqual(result.base_target_rank, target_position + 1)
        self.assertEqual(result.reranked_target_rank, target_position + 1)
        self.assertEqual(len(scorer_inputs), 1)
        self.assertEqual(len(scorer_inputs[0]), 8)
        self.assertEqual(result.base_shortlist_ids, tuple(f"id-{i}" for i in range(8)))

    def test_candidate_record_counts_are_checked(self):
        with self.assertRaises(CandidateCountMismatchError) as fewer:
            rank_and_rerank_query(
                "q-fewer",
                iter([BaseScoredCandidate("A", 0, 1.0)]),
                expected_candidate_count=2,
                target_id="X",
                target_base_score=None,
                shortlist_k=1,
                rerank_scorer=lambda _shortlist: [1.0],
            )
        self.assertEqual(fewer.exception.observed_count, 1)

        with self.assertRaises(CandidateCountMismatchError) as more:
            rank_and_rerank_query(
                "q-more",
                iter([BaseScoredCandidate("A", 0, 1.0), BaseScoredCandidate("B", 1, 0.0)]),
                expected_candidate_count=1,
                target_id="X",
                target_base_score=None,
                shortlist_k=1,
                rerank_scorer=lambda _shortlist: [1.0],
            )
        self.assertEqual(more.exception.observed_count, 2)

    def test_target_score_must_be_supplied_and_match_the_stream(self):
        candidate = BaseScoredCandidate("TARGET", 0, 0.5)
        options = {
            "expected_candidate_count": 1,
            "target_id": "TARGET",
            "shortlist_k": 1,
            "rerank_scorer": lambda _shortlist: [1.0],
        }
        with self.assertRaises(TargetBaseScoreError):
            rank_and_rerank_query(
                "q-no-target-score", iter([candidate]), target_base_score=None, **options
            )
        with self.assertRaises(TargetBaseScoreError):
            rank_and_rerank_query(
                "q-wrong-target-score", iter([candidate]), target_base_score=0.4, **options
            )

    def test_duplicate_target_identity_is_rejected(self):
        with self.assertRaises(CandidateStreamError):
            rank_and_rerank_query(
                "q-duplicate-target",
                iter([
                    BaseScoredCandidate("TARGET", 0, 1.0),
                    BaseScoredCandidate("TARGET", 2, 0.0),
                ]),
                expected_candidate_count=2,
                target_id="TARGET",
                target_base_score=1.0,
                shortlist_k=2,
                rerank_scorer=lambda _shortlist: [1.0, 0.0],
            )

    def test_nonmonotone_positions_and_invalid_score_outputs_fail_explicitly(self):
        with self.assertRaises(CandidateStreamError):
            rank_and_rerank_query(
                "q-position-order",
                iter([BaseScoredCandidate("A", 2, 1.0), BaseScoredCandidate("B", 1, 0.0)]),
                expected_candidate_count=2,
                target_id="X",
                target_base_score=None,
                shortlist_k=1,
                rerank_scorer=lambda _shortlist: [1.0],
            )

        for bad_scores in ([float("nan")], [], [1.0, 0.0]):
            with self.subTest(bad_scores=bad_scores), self.assertRaises(ShortlistRerankError):
                rank_and_rerank_query(
                    "q-bad-rerank",
                    iter([BaseScoredCandidate("A", 0, 1.0)]),
                    expected_candidate_count=1,
                    target_id="X",
                    target_base_score=None,
                    shortlist_k=1,
                    rerank_scorer=lambda _shortlist, scores=bad_scores: scores,
                )

        def fail_scorer(_shortlist):
            raise RuntimeError("synthetic scorer failure")

        with self.assertRaises(ShortlistRerankError) as failure:
            rank_and_rerank_query(
                "q-scorer-exception",
                iter([BaseScoredCandidate("A", 0, 1.0)]),
                expected_candidate_count=1,
                target_id="X",
                target_base_score=None,
                shortlist_k=1,
                rerank_scorer=fail_scorer,
            )
        self.assertEqual(failure.exception.query_id, "q-scorer-exception")
        self.assertEqual(failure.exception.expected_score_count, 1)


if __name__ == "__main__":
    unittest.main()
