"""Synthetic contract tests for paired structure-library rank attribution."""

from __future__ import annotations

import unittest

from SpecEmbedding.utils.structure_library_rank_analysis import (
    ArmQueryObservation,
    ArmRankingObservation,
    CandidateCoverageRecord,
    PairedQueryObservation,
    evaluate_paired_rankings,
)


def arm_observation(
    query_id,
    arm,
    target_id,
    candidate_count,
    in_pool,
    base_rank,
    reranked_rank,
    base_shortlist,
    reranked_shortlist=None,
):
    if reranked_shortlist is None:
        reranked_shortlist = base_shortlist
    return ArmQueryObservation(
        coverage=CandidateCoverageRecord(
            query_id=query_id,
            target_id=target_id,
            candidate_count=candidate_count,
            target_in_pool=in_pool,
        ),
        ranking=ArmRankingObservation(
            query_id=query_id,
            candidate_count=candidate_count,
            target_in_pool=in_pool,
            base_target_rank=base_rank,
            reranked_target_rank=reranked_rank,
            base_shortlist_ids=tuple(base_shortlist),
            reranked_shortlist_ids=tuple(reranked_shortlist),
        ),
    )


def query(query_id, official, library):
    return PairedQueryObservation(query_id, {"official": official, "library": library})


def sample_rows():
    return [
        query(
            "q0",
            arm_observation("q0", "official", "t0", 10, True, 1, 3,
                            ("t0", "a", "b"), ("a", "b", "t0")),
            arm_observation("q0", "library", "t0", 8, True, 6, 6, ("x", "y", "z")),
        ),
        query(
            "q1",
            arm_observation("q1", "official", "t1", 5, False, None, None, ("a", "b", "c")),
            arm_observation("q1", "library", "t1", 5, True, 2, 1,
                            ("x", "t1", "z"), ("t1", "x", "z")),
        ),
        query(
            "q2",
            arm_observation("q2", "official", "t2", 9, True, 7, 7, ("a", "b", "c")),
            arm_observation("q2", "library", "t2", 9, True, 7, 7, ("x", "y", "z")),
        ),
        query(
            "q3",
            arm_observation("q3", "official", "t3", 4, True, 3, 1,
                            ("a", "b", "t3"), ("t3", "a", "b")),
            arm_observation("q3", "library", "t3", 4, True, 3, 2,
                            ("a", "b", "t3"), ("b", "t3", "a")),
        ),
        query(
            "q4",
            arm_observation("q4", "official", "t4", 6, True, 2, 2, ("a", "t4", "c")),
            arm_observation("q4", "library", "t4", 3, False, None, None, ("a", "b", "c")),
        ),
    ]


class PairedRankAnalysisTests(unittest.TestCase):
    def evaluate(self, rows=None, **kwargs):
        return evaluate_paired_rankings(
            (f"q{i}" for i in range(5)),
            sample_rows() if rows is None else rows,
            shortlist_k=3,
            selected_cutoff=1,
            expected_query_count=5,
            **kwargs,
        )

    def test_full_denominator_common_reach_and_rerank_increment(self):
        result = self.evaluate()
        self.assertEqual(result["query_count"], 5)
        self.assertEqual(result["arms"]["official"]["reachable_queries"], 4)
        self.assertEqual(result["arms"]["official"]["eligible_fraction"], 0.8)
        self.assertEqual(result["arms"]["official"]["base_full_denominator"]["recall_at_1"], 0.2)
        self.assertEqual(result["arms"]["official"]["base_full_denominator"]["recall_at_5"], 0.6)
        self.assertAlmostEqual(result["arms"]["official"]["base_full_denominator"]["mrr"],
                               (1 + 1 / 7 + 1 / 3 + 1 / 2) / 5)
        self.assertEqual(result["arms"]["official"]["rerank_increment_full_denominator"]["recall_at_1"], 0.0)
        self.assertAlmostEqual(result["arms"]["library"]["rerank_increment_full_denominator"]["recall_at_1"], 0.2)
        self.assertAlmostEqual(
            result["paired_full_denominator"]["paired_difference"]["rerank_increment"]["recall_at_1"],
            0.2,
        )
        self.assertEqual(result["both_arms_reachable"]["queries"], 3)
        self.assertEqual(result["both_arms_reachable"]["eligible_fraction"], 0.6)
        self.assertAlmostEqual(
            result["both_arms_reachable"]["paired_difference"]["rerank_increment"]["mrr"],
            1 / 18,
        )
        self.assertEqual(result["paired_difference_direction"], "library - official")
        self.assertIn("same target I14 identity", result["paired_target_identity"])

    def test_error_decomposition_uses_full_denominator_and_distinguishes_base_rerank(self):
        result = self.evaluate()
        official = result["arms"]["official"]["error_decomposition"]
        self.assertEqual(official["base"]["counts"], {
            "candidate_pool_unavailable": 0,
            "truth_not_in_candidate_pool": 1,
            "in_pool_outside_top_k": 1,
            "in_top_k_wrong_at_selected_cutoff": 2,
            "hit_at_selected_cutoff": 1,
        })
        self.assertEqual(sum(official["reranked"]["counts"].values()), 5)
        self.assertEqual(official["reranked"]["counts"]["hit_at_selected_cutoff"], 1)
        self.assertEqual(official["base"]["fractions_of_full_denominator"]["hit_at_selected_cutoff"], 0.2)
        self.assertEqual(result["query_audit"][1]["arms"]["official"]["base_target_rank"], 0)
        self.assertEqual(result["query_audit"][1]["arms"]["official"]["base_error_bucket"],
                         "truth_not_in_candidate_pool")
        transitions = result["arms"]["official"]["selected_cutoff_transitions"]["full_denominator"]["counts"]
        self.assertEqual(transitions["corrected_to_hit"], 1)
        self.assertEqual(transitions["changed_to_wrong"], 1)
        self.assertEqual(sum(transitions.values()), 5)

    def test_no_reachable_queries_produce_zero_numeric_metrics(self):
        rows = [
            query("q0", arm_observation("q0", "official", "t", 0, False, None, None, ()),
                  arm_observation("q0", "library", "t", None, False, None, None, ())),
        ]
        result = evaluate_paired_rankings(["q0"], rows, shortlist_k=2, expected_query_count=1)
        for arm in ("official", "library"):
            metrics = result["arms"][arm]["base_reachable_only"]
            self.assertEqual(metrics["n"], 0)
            self.assertEqual(metrics["recall_at_1"], 0.0)
            self.assertEqual(metrics["mrr"], 0.0)
        self.assertEqual(result["both_arms_reachable"]["eligible_fraction"], 0.0)
        self.assertEqual(result["both_arms_reachable"]["paired_difference"]["rerank_increment"]["mrr"], 0.0)
        self.assertEqual(
            result["arms"]["library"]["error_decomposition"]["base"]["counts"]["candidate_pool_unavailable"],
            1,
        )

    def test_rank_pool_and_target_shortlist_invariants_are_enforced(self):
        rows = sample_rows()
        original = rows[2]
        rows[2] = query(
            "q2",
            arm_observation("q2", "official", "t2", 5, True, 7, 7, ("a", "b", "c")),
            original.arms["library"],
        )
        with self.assertRaisesRegex(ValueError, "exceeds candidate pool"):
            self.evaluate(rows)

        rows = sample_rows()
        original = rows[0].arms["official"]
        bad = ArmQueryObservation(
            original.coverage,
            ArmRankingObservation("q0", 10, True, 1, 1, ("t0", "a", "b"), ("a", "t0", "b")),
        )
        rows[0] = query("q0", bad, rows[0].arms["library"])
        with self.assertRaisesRegex(ValueError, "reranked target rank disagrees"):
            self.evaluate(rows)

        rows = sample_rows()
        original = rows[0].arms["official"]
        bad = ArmQueryObservation(
            original.coverage,
            ArmRankingObservation("q0", 10, True, 1, 1, ("t0", "a", "b"), ("t0", "a", "x")),
        )
        rows[0] = query("q0", bad, rows[0].arms["library"])
        with self.assertRaisesRegex(ValueError, "changed fixed shortlist membership"):
            self.evaluate(rows)

    def test_outside_shortlist_target_must_keep_its_rank(self):
        rows = sample_rows()
        original = rows[0].arms["library"]
        bad = ArmQueryObservation(
            original.coverage,
            ArmRankingObservation("q0", 8, True, 6, 5, ("x", "y", "z"), ("x", "y", "z")),
        )
        rows[0] = query("q0", rows[0].arms["official"], bad)
        with self.assertRaisesRegex(ValueError, "outside fixed shortlist changed rank"):
            self.evaluate(rows)

    def test_coverage_metadata_must_match_rank_receipt(self):
        rows = sample_rows()
        original = rows[0].arms["official"]
        bad = ArmQueryObservation(
            CandidateCoverageRecord("q0", "t0", 11, True), original.ranking,
        )
        rows[0] = query("q0", bad, rows[0].arms["library"])
        with self.assertRaisesRegex(ValueError, "candidate_count mismatch"):
            self.evaluate(rows)

        rows = sample_rows()
        original = rows[0].arms["official"]
        bad = ArmQueryObservation(
            original.coverage,
            ArmRankingObservation("q0", True, True, 1, 1, ("t0", "a", "b"), ("t0", "a", "b")),
        )
        rows[0] = query("q0", bad, rows[0].arms["library"])
        with self.assertRaisesRegex(ValueError, "ranking candidate_count.*nonnegative integer"):
            self.evaluate(rows)

    def test_expected_ids_reject_duplicate_missing_extra_and_order_changes(self):
        rows = sample_rows()
        for invalid in (
            rows[:-1],
            rows + [PairedQueryObservation("extra", {})],
            rows + [None],
            [rows[0], rows[0], *rows[2:]],
            list(reversed(rows)),
        ):
            with self.subTest(rows=len(invalid)):
                with self.assertRaises(ValueError):
                    self.evaluate(invalid)
        with self.assertRaisesRegex(ValueError, "expected_query_ids contains duplicates"):
            evaluate_paired_rankings(["q0", "q0"], [], shortlist_k=3)
        with self.assertRaisesRegex(ValueError, "differs from expected_query_ids length"):
            evaluate_paired_rankings(["q0"], [], expected_query_count=2, shortlist_k=3)

    def test_each_query_row_requires_exactly_two_arms_and_same_target(self):
        row = sample_rows()[0]
        malformed = PairedQueryObservation("q0", {"official": row.arms["official"]})
        with self.assertRaisesRegex(ValueError, "arms must be exactly"):
            self.evaluate([malformed, *sample_rows()[1:]])
        first = row.arms["official"]
        other_target = arm_observation("q0", "library", "different", 8, True, 6, 6, ("x", "y", "z"))
        malformed = query("q0", first, other_target)
        with self.assertRaisesRegex(ValueError, "target identity differs"):
            self.evaluate([malformed, *sample_rows()[1:]])


if __name__ == "__main__":
    unittest.main()
