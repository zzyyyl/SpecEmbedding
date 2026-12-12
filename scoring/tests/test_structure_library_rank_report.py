"""Synthetic paired rank report checks for L02 delivery tables."""

from __future__ import annotations

import json
import unittest

from SpecEmbedding.utils.structure_library_rank_analysis import (
    ArmQueryObservation,
    ArmRankingObservation,
    CandidateCoverageRecord,
    PairedQueryObservation,
    evaluate_paired_rankings,
)
from SpecEmbedding.utils.structure_library_rank_report import build_structure_library_rank_report

TARGETS = {
    "q0": "AAAAAAAAAAAAAA",
    "q1": "AAAAAAAAAAAAAA",
    "q2": "AAAAAAAAAAAAAA",
    "q3": "BBBBBBBBBBBBBB",
    "q4": "CCCCCCCCCCCCCC",
    "q5": "DDDDDDDDDDDDDD",
}
QUERY_IDS = tuple(TARGETS)
SHORTLIST_K = 2


def _arm(query_id: str, arm: str, *, count: int, in_pool: bool,
         base_rank: int | None, reranked_rank: int | None) -> ArmQueryObservation:
    target = TARGETS[query_id]

    def shortlist(rank: int | None) -> tuple[str, ...]:
        size = min(SHORTLIST_K, count)
        candidates = [f"{query_id}-{arm}-candidate-{index}" for index in range(size)]
        if in_pool and rank is not None and rank <= SHORTLIST_K:
            values = [target, *candidates[:size - 1]]
            values.insert(rank - 1, values.pop(0))
        else:
            values = candidates
        return tuple(values)

    return ArmQueryObservation(
        coverage=CandidateCoverageRecord(query_id, target, count, in_pool),
        ranking=ArmRankingObservation(
            query_id=query_id,
            candidate_count=count,
            target_in_pool=in_pool,
            base_target_rank=base_rank,
            reranked_target_rank=reranked_rank,
            base_shortlist_ids=shortlist(base_rank),
            reranked_shortlist_ids=shortlist(reranked_rank),
        ),
    )


def _observation(query_id: str, official: tuple[int, bool, int | None, int | None],
                 library: tuple[int, bool, int | None, int | None]) -> PairedQueryObservation:
    return PairedQueryObservation(
        query_id,
        {
            "official": _arm(query_id, "official", count=official[0], in_pool=official[1],
                             base_rank=official[2], reranked_rank=official[3]),
            "library": _arm(query_id, "library", count=library[0], in_pool=library[1],
                            base_rank=library[2], reranked_rank=library[3]),
        },
    )


def _observations() -> list[PairedQueryObservation]:
    return [
        _observation("q0", (4, True, 1, 2), (8, True, 2, 1)),
        _observation("q1", (16, True, 2, 2), (17, True, 3, 3)),
        _observation("q2", (2, False, None, None), (2, False, None, None)),
        _observation("q3", (64, True, 2, 2), (64, True, 1, 2)),
        _observation("q4", (0, False, None, None), (10, False, None, None)),
        _observation("q5", (1025, True, 3, 3), (4097, False, None, None)),
    ]


def _context(query_id: str, official_count: int, library_count: int, shared: int,
             present: bool | None, eligible: bool | None, in_window: bool | None,
             official_competitors: int, library_competitors: int) -> dict[str, object]:
    return {
        "query_id": query_id,
        "target_id": TARGETS[query_id],
        "official_candidate_count": official_count,
        "library_candidate_count": library_count,
        "shared_candidate_identity_count": shared,
        "library_target_present": present,
        "library_target_eligible": eligible,
        "library_target_in_window": in_window,
        "official_same_formula_competitor_count": official_competitors,
        "library_same_formula_competitor_count": library_competitors,
    }


def _contexts() -> list[dict[str, object]]:
    return [
        _context("q0", 4, 8, 2, True, True, True, 2, 3),
        _context("q1", 16, 17, 4, True, True, True, 4, 5),
        _context("q2", 2, 2, 0, None, None, None, 1, 0),
        _context("q3", 64, 64, 16, True, True, True, 20, 19),
        _context("q4", 0, 10, 0, False, False, False, 0, 4),
        _context("q5", 1025, 4097, 256, True, True, False, 320, 320),
    ]


def _evaluator(observations: list[PairedQueryObservation] | None = None) -> dict[str, object]:
    return evaluate_paired_rankings(
        QUERY_IDS,
        _observations() if observations is None else observations,
        shortlist_k=SHORTLIST_K,
        expected_query_count=len(QUERY_IDS),
    )


def _report(contexts: list[dict[str, object]] | None = None,
            evaluator: dict[str, object] | None = None) -> dict[str, object]:
    return build_structure_library_rank_report(
        _evaluator() if evaluator is None else evaluator,
        _contexts() if contexts is None else contexts,
        candidate_context_source="synthetic coverage rows",
        evaluator_source="synthetic evaluator audit",
    )


class StructureLibraryRankReportTests(unittest.TestCase):
    def test_target_i14_weighting_uses_equal_target_then_equal_query_means(self) -> None:
        report = _report()
        full = report["scopes"]["full"]
        self.assertEqual(full["denominator"], 6)
        self.assertEqual(full["target_i14_count"], 4)
        self.assertEqual(full["target_query_counts"][TARGETS["q0"]], 3)
        query_gain = full["query_weighted"]["library_minus_official"]["gain"]["recall_at_1"]
        target_gain = full["target_i14_equal_weighted"]["library_minus_official"]["gain"]["recall_at_1"]
        self.assertAlmostEqual(query_gain, 1 / 6)
        self.assertAlmostEqual(target_gain, -1 / 12)

        common = report["scopes"]["both_arms_reachable"]
        self.assertEqual(common["denominator"], 3)
        self.assertEqual(common["target_i14_count"], 2)
        self.assertEqual(common["target_query_counts"][TARGETS["q0"]], 2)
        self.assertAlmostEqual(
            common["query_weighted"]["library_minus_official"]["gain"]["recall_at_1"],
            1 / 3,
        )
        self.assertAlmostEqual(
            common["target_i14_equal_weighted"]["library_minus_official"]["gain"]["recall_at_1"],
            0.0,
        )

    def test_error_decomposition_preserves_top1_changes_and_library_evidence(self) -> None:
        report = _report()
        full = report["scopes"]["full"]["error_decomposition"]
        official_transitions = full["arms"]["official"]["top1_transitions"]["counts"]
        library_transitions = full["arms"]["library"]["top1_transitions"]["counts"]
        self.assertEqual(official_transitions["lost_top1"], 1)
        self.assertEqual(official_transitions["corrected_to_top1"], 0)
        self.assertEqual(library_transitions["corrected_to_top1"], 1)
        self.assertEqual(library_transitions["lost_top1"], 1)
        self.assertEqual(sum(library_transitions.values()), 6)

        library = full["arms"]["library"]
        self.assertEqual(library["candidate_pool_state"]["counts"]["empty"], 0)
        self.assertEqual(library["rank_stage"]["base"]["counts"]["in_pool_outside_top_k"], 1)
        self.assertEqual(library["rank_stage"]["base"]["counts"]["entered_top_k_not_top1"], 1)
        miss_evidence = library["miss_evidence"]
        self.assertEqual(miss_evidence["denominator"], 3)
        self.assertEqual(miss_evidence["counts"]["library_presence_unknown"], 1)
        self.assertEqual(miss_evidence["counts"]["library_target_missing"], 1)
        self.assertEqual(miss_evidence["counts"]["library_target_outside_window"], 1)
        self.assertEqual(sum(miss_evidence["counts"].values()), 3)
        for arm in ("official", "library"):
            for stage in ("base", "reranked"):
                counts = full["arms"][arm]["rank_stage"][stage]["counts"]
                self.assertEqual(sum(counts.values()), full["denominator"])

    def test_strata_boundaries_unknowns_and_json_compatible_tables(self) -> None:
        report = _report()
        dimensions = report["stratification"]["dimensions"]

        def group(dimension: str, label: str) -> dict[str, object]:
            return next(row for row in dimensions[dimension] if row["label"] == label)

        self.assertEqual(group("official_candidate_count", "0")["scopes"]["full"]["denominator"], 1)
        self.assertEqual(group("official_candidate_count", "1–16")["scopes"]["full"]["denominator"], 3)
        self.assertEqual(group("official_candidate_count", "1025–4096")["scopes"]["full"]["denominator"], 1)
        self.assertEqual(group("library_candidate_count", "4097–16384")["scopes"]["full"]["denominator"], 1)
        self.assertEqual(group("shared_fraction_of_official_pool", "(0, 0.25]")["scopes"]["full"]["denominator"], 3)
        self.assertEqual(group("official_same_formula_competitor_count", "320+")["scopes"]["full"]["denominator"], 1)
        unknown = group("shared_fraction_of_official_pool", "unknown")
        self.assertEqual(unknown["scopes"]["full"]["denominator"], 1)
        self.assertEqual(unknown["scopes"]["full"]["query_weighted"]["arms"]["official"]["base"]["mrr"], 0.0)
        empty = group("official_candidate_count", "65–256")
        self.assertEqual(empty["scopes"]["full"]["denominator"], 0)
        self.assertIsNone(empty["scopes"]["full"]["query_weighted"]["arms"]["official"]["base"]["mrr"])

        self.assertIn("查库−官方增益差", report["markdown_tables"]["candidate_environment_comparison"])
        self.assertIn("library_target_missing", report["markdown_tables"]["error_decomposition"])
        json.dumps(report, allow_nan=False)

    def test_context_order_count_and_evidence_contradictions_are_rejected(self) -> None:
        contexts = _contexts()
        with self.assertRaisesRegex(ValueError, "order/query mismatch"):
            _report([contexts[1], contexts[0], *contexts[2:]])
        contexts = _contexts()
        contexts[0]["library_candidate_count"] = 9
        with self.assertRaisesRegex(ValueError, "differs from rank audit"):
            _report(contexts)
        contexts = _contexts()
        contexts[2]["library_target_present"] = False
        contexts[2]["library_target_in_window"] = True
        with self.assertRaisesRegex(ValueError, "in-window target evidence conflicts"):
            _report(contexts)
        with self.assertRaisesRegex(ValueError, "missing row"):
            _report(_contexts()[:-1])
        with self.assertRaisesRegex(ValueError, "beyond the evaluator denominator"):
            _report(_contexts() + [_contexts()[-1]])

    def test_unavailable_pool_remains_separate_from_known_library_absence(self) -> None:
        query_id = "unavailable"
        target_id = "FFFFFFFFFFFFFF"
        observation = PairedQueryObservation(
            query_id,
            {
                "official": ArmQueryObservation(
                    CandidateCoverageRecord(query_id, target_id, 1, False),
                    ArmRankingObservation(query_id, 1, False, None, None, ("other",), ("other",)),
                ),
                "library": ArmQueryObservation(
                    CandidateCoverageRecord(query_id, target_id, None, False),
                    ArmRankingObservation(query_id, None, False, None, None, (), ()),
                ),
            },
        )
        evaluator = evaluate_paired_rankings(
            [query_id], [observation], shortlist_k=2, expected_query_count=1,
        )
        context = {
            "query_id": query_id,
            "target_id": target_id,
            "official_candidate_count": 1,
            "library_candidate_count": None,
            "shared_candidate_identity_count": None,
            "library_target_present": None,
            "library_target_eligible": None,
            "library_target_in_window": None,
            "official_same_formula_competitor_count": 0,
            "library_same_formula_competitor_count": None,
        }
        report = build_structure_library_rank_report(
            evaluator,
            [context],
            candidate_context_source="synthetic unavailable context",
            evaluator_source="synthetic unavailable evaluator",
        )
        library = report["scopes"]["full"]["error_decomposition"]["arms"]["library"]
        self.assertEqual(library["candidate_pool_state"]["counts"]["unavailable"], 1)
        self.assertEqual(library["rank_stage"]["base"]["counts"]["candidate_pool_unavailable"], 1)
        self.assertEqual(library["miss_evidence"]["counts"]["library_presence_unknown"], 1)
        self.assertEqual(library["miss_evidence"]["counts"]["library_target_missing"], 0)

    def test_zero_common_denominator_is_null_not_a_fabricated_zero(self) -> None:
        query_ids = ("only",)
        target_id = "EEEEEEEEEEEEEE"
        audit = evaluate_paired_rankings(
            query_ids,
            [PairedQueryObservation(
                "only",
                {
                    "official": ArmQueryObservation(
                        CandidateCoverageRecord("only", target_id, 2, False),
                        ArmRankingObservation("only", 2, False, None, None, ("a", "b"), ("a", "b")),
                    ),
                    "library": ArmQueryObservation(
                        CandidateCoverageRecord("only", target_id, 2, False),
                        ArmRankingObservation("only", 2, False, None, None, ("c", "d"), ("c", "d")),
                    ),
                },
            )],
            shortlist_k=2,
            expected_query_count=1,
        )
        context = {
            "query_id": "only",
            "target_id": target_id,
            "official_candidate_count": 2,
            "library_candidate_count": 2,
            "shared_candidate_identity_count": 1,
            "library_target_present": None,
            "library_target_eligible": None,
            "library_target_in_window": None,
            "official_same_formula_competitor_count": 1,
            "library_same_formula_competitor_count": 1,
        }
        report = build_structure_library_rank_report(
            audit,
            [context],
            candidate_context_source="synthetic empty-common context",
            evaluator_source="synthetic empty-common evaluator",
        )
        common = report["scopes"]["both_arms_reachable"]
        self.assertEqual(common["denominator"], 0)
        self.assertIsNone(common["query_weighted"]["arms"]["official"]["base"]["recall_at_1"])
        transitions = common["error_decomposition"]["arms"]["official"]["top1_transitions"]
        self.assertIsNone(transitions["fractions"]["missed_both"])


if __name__ == "__main__":
    unittest.main()
