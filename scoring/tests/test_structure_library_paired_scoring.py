"""Bounded synthetic tests for paired candidate scoring and shortlist ranking."""

from __future__ import annotations

import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

from SpecEmbedding.utils.structure_library_paired_scoring import (
    PairedScoringError,
    ScoringQueryContext,
    SpoolCapacityError,
    iter_paired_scoring_results,
)
from SpecEmbedding.utils.structure_library_rank_analysis import (
    PairedQueryObservation,
)
from SpecEmbedding.utils.structure_library_replay_inputs import (
    ReplayCandidate,
    ReplayCandidateKey,
    ReplayQueryInput,
)
from SpecEmbedding.utils.structure_library_shortlist import ShortlistResult

RECORD_BYTES = 8 + 14 + 8
I_A = "AAAAAAAAAAAAAA"
I_B = "BBBBBBBBBBBBBB"
I_C = "CCCCCCCCCCCCCC"
I_T = "TTTTTTTTTTTTTT"
I_L = "LLLLLLLLLLLLLL"


def candidate(identity: str, source_position: int, pool_position: int, smiles: str) -> ReplayCandidate:
    return ReplayCandidate(
        source_position=source_position,
        pool_position=pool_position,
        identity_2d=identity,
        smiles=smiles,
    )


class FakeReplayQuery(ReplayQueryInput):
    """Small ReplayQueryInput double that records one-shot stream exhaustion."""

    def __init__(
        self,
        query_id: str,
        target_identity: str,
        *,
        official_status: str,
        official_failed_stage: str,
        official_candidates: Iterable[ReplayCandidate],
        official_target: bool,
        library_status: str,
        library_failed_stage: str,
        library_candidates: Iterable[ReplayCandidate],
        library_expected_count: int | None,
        library_target: bool | None,
        neutral_mass: float | None = 100.0,
    ) -> None:
        self._query_id = query_id
        self._target_identity = target_identity
        self._validation_index = 0
        self._source_data_row = 1001
        self._neutral_mass = neutral_mass
        self._official_status = official_status
        self._official_failed_stage = official_failed_stage
        self._official_candidates = tuple(official_candidates)
        self._official_target = official_target
        self._library_status = library_status
        self._library_failed_stage = library_failed_stage
        self._library_candidates = tuple(library_candidates)
        self._library_started = False
        self._library_expected_count = library_expected_count
        self._library_target = library_target
        self._official_expected_count = len(self._official_candidates)
        self._consumed = {"official": 0, "library": 0}
        self._yielded = {"official": 0, "library": 0}

    @property
    def query_id(self) -> str:
        return self._query_id

    @property
    def validation_index(self) -> int:
        return self._validation_index

    @property
    def source_data_row(self) -> int:
        return self._source_data_row

    @property
    def neutral_mass(self) -> float | None:
        return self._neutral_mass

    @property
    def target_identity_2d(self) -> str:
        return self._target_identity

    @property
    def official_pool_status(self) -> str:
        return self._official_status

    @property
    def official_failed_stage(self) -> str:
        return self._official_failed_stage

    @property
    def official_expected_distinct_count(self) -> int:
        return self._official_expected_count

    @property
    def official_target_in_pool(self) -> bool:
        return self._official_target

    @property
    def library_status(self) -> str:
        return self._library_status

    @property
    def library_failed_stage(self) -> str:
        return self._library_failed_stage

    @property
    def library_expected_distinct_count(self) -> int | None:
        return self._library_expected_count

    @property
    def library_target_in_window(self) -> bool | None:
        return self._library_target

    def _tracked(self, arm: str, values: tuple[ReplayCandidate, ...]):
        for value in values:
            self._yielded[arm] += 1
            yield value
        self._consumed[arm] += 1

    def _tracked_library_keys(self):
        for value in self._library_candidates:
            self._yielded["library"] += 1
            yield ReplayCandidateKey(
                source_position=value.source_position,
                pool_position=value.pool_position,
                identity_2d=value.identity_2d,
            )
        self._consumed["library"] += 1

    def iter_official_candidates(self):
        if self._consumed["official"] or self._yielded["official"]:
            raise RuntimeError("official stream started twice")
        return self._tracked("official", self._official_candidates)

    def iter_library_candidates(self):
        if self._library_started:
            raise RuntimeError("library stream started twice")
        self._library_started = True
        return self._tracked("library", self._library_candidates)

    def iter_library_candidate_keys(self):
        if self._library_started:
            raise RuntimeError("library stream started twice")
        self._library_started = True
        return self._tracked_library_keys()


class StructureLibraryPairedScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="paired-score-test-")
        self.root = Path(self.tempdir.name)
        self.spool = self.root / "external-spool"
        self.spool.mkdir()

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _query(
        self,
        query_id: str,
        *,
        target: str = I_T,
        official_status: str = "target_not_in_source_list",
        official_failed_stage: str = "none",
        official_candidates: Iterable[ReplayCandidate] = (),
        official_target: bool = False,
        library_status: str = "target_outside_window",
        library_failed_stage: str = "mass_window",
        library_candidates: Iterable[ReplayCandidate] = (),
        library_expected_count: int | None = 0,
        library_target: bool | None = False,
        neutral_mass: float | None = 100.0,
    ) -> FakeReplayQuery:
        return FakeReplayQuery(
            query_id,
            target,
            official_status=official_status,
            official_failed_stage=official_failed_stage,
            official_candidates=official_candidates,
            official_target=official_target,
            library_status=library_status,
            library_failed_stage=library_failed_stage,
            library_candidates=library_candidates,
            library_expected_count=library_expected_count,
            library_target=library_target,
            neutral_mass=neutral_mass,
        )

    def _callbacks(
        self,
        scores: Mapping[str, Mapping[str, float]],
        *,
        chunk_limit: int,
        replacements: Mapping[str, Mapping[str, float]] | None = None,
        resolver_calls: list[tuple[str, str, tuple[tuple[str, int], ...]]] | None = None,
        reranker_calls: list[tuple[str, str, tuple[tuple[str, int, float], ...]]] | None = None,
        expect_library_keys: bool = False,
    ):
        prepare_calls: list[str] = []
        score_calls: list[tuple[str, tuple[str, ...]]] = []
        seen_scores: Counter[tuple[str, str]] = Counter()

        def prepare_query(query: ScoringQueryContext):
            if not isinstance(query, ScoringQueryContext):
                raise AssertionError("query prep received a non-scoring context")
            if hasattr(query, "target_identity_2d") or hasattr(query, "target_smiles"):
                raise AssertionError("query prep received target labels")
            prepare_calls.append(query.query_id)

            def score_chunk(arm: str, chunk: tuple[ReplayCandidate | ReplayCandidateKey, ...]):
                if len(chunk) > chunk_limit:
                    raise AssertionError("chunk exceeded configured bound")
                if expect_library_keys and arm == "library":
                    if not all(
                        isinstance(candidate, ReplayCandidateKey) and not hasattr(candidate, "smiles")
                        for candidate in chunk
                    ):
                        raise AssertionError("key-only library scorer received a full candidate payload")
                if arm == "official" and not all(isinstance(candidate, ReplayCandidate) for candidate in chunk):
                    raise AssertionError("official scorer did not receive full candidates")
                ids = tuple(candidate.identity_2d for candidate in chunk)
                score_calls.append((arm, ids))
                output = []
                for identity in ids:
                    seen_scores[(arm, identity)] += 1
                    output.append(scores[arm][identity])
                return output

            return score_chunk

        def resolve_smiles(query: ReplayQueryInput, arm: str, keys: tuple[tuple[str, int], ...]):
            if resolver_calls is not None:
                resolver_calls.append((query.query_id, arm, keys))
            return {identity: f"{arm}:{identity}:{position}" for identity, position in keys}

        def rerank(
            query: ScoringQueryContext,
            arm: str,
            records: tuple[tuple[str, int, float], ...],
            smiles: Mapping[str, str],
        ):
            if hasattr(query, "target_identity_2d") or hasattr(query, "target_smiles"):
                raise AssertionError("reranker received target labels")
            if reranker_calls is not None:
                reranker_calls.append((query.query_id, arm, records))
            if set(smiles) != {record[0] for record in records}:
                raise AssertionError("reranker received SMILES outside its shortlist")
            if replacements is None:
                return [record[2] for record in records]
            return [replacements[arm][record[0]] for record in records]

        return prepare_query, resolve_smiles, rerank, prepare_calls, score_calls, seen_scores

    def _run(
        self,
        queries,
        callbacks,
        *,
        chunk_size: int = 2,
        shortlist_k: int = 256,
        max_spool_bytes: int = 4096,
        library_candidate_mode: str = "full",
    ):
        prepare, resolve, rerank, *_ = callbacks
        return list(
            iter_paired_scoring_results(
                queries,
                prepare_query=prepare,
                resolve_shortlist_smiles=resolve,
                rerank_shortlist=rerank,
                spool_directory=self.spool,
                max_spool_bytes=max_spool_bytes,
                chunk_size=chunk_size,
                shortlist_k=shortlist_k,
                library_candidate_mode=library_candidate_mode,
            )
        )

    def test_one_pass_chunking_late_target_and_position_aware_shortlist(self) -> None:
        query = self._query(
            "q-late",
            official_status="target_covered",
            official_candidates=[
                candidate(I_A, 5, 0, "SMILES-A"),
                candidate(I_B, 20, 1, "SMILES-B"),
                candidate(I_T, 35, 2, "SMILES-T"),
            ],
            official_target=True,
            library_candidates=[candidate(I_L, 2, 0, "SMILES-L")],
            library_expected_count=1,
            library_target=False,
        )
        resolver_calls = []
        reranker_calls = []
        callbacks = self._callbacks(
            {
                "official": {I_A: 0.9, I_B: 0.9, I_T: 0.8},
                "library": {I_L: 0.3},
            },
            chunk_limit=2,
            replacements={"official": {I_A: 0.2, I_B: 0.8}, "library": {I_L: 0.3}},
            resolver_calls=resolver_calls,
            reranker_calls=reranker_calls,
        )
        results = self._run([query], callbacks, chunk_size=2, shortlist_k=2)
        result = results[0]

        self.assertIsInstance(result.observation, PairedQueryObservation)
        self.assertEqual(result.query_id, "q-late")
        self.assertEqual(callbacks[3], ["q-late"])
        self.assertEqual(query._consumed, {"official": 1, "library": 1})
        self.assertEqual(callbacks[5], Counter({("official", I_A): 1, ("official", I_B): 1,
                                                ("official", I_T): 1, ("library", I_L): 1}))
        self.assertEqual(callbacks[4], [("official", (I_A, I_B)), ("official", (I_T,)),
                                        ("library", (I_L,))])

        official_result = result.shortlists["official"]
        self.assertIsInstance(official_result, ShortlistResult)
        assert official_result is not None
        self.assertEqual(official_result.candidate_count, 3)
        self.assertEqual(official_result.base_target_rank, 3)
        self.assertEqual(official_result.reranked_target_rank, 3)
        self.assertEqual(official_result.base_shortlist_ids, (I_A, I_B))
        self.assertEqual(official_result.reranked_shortlist_ids, (I_B, I_A))
        self.assertEqual(
            [(item.candidate_id, item.source_position) for item in official_result.shortlist],
            [(I_A, 5), (I_B, 20)],
        )
        self.assertEqual(resolver_calls[0], ("q-late", "official", ((I_A, 5), (I_B, 20))))
        self.assertEqual(
            reranker_calls[0][2],
            ((I_A, 5, 0.9), (I_B, 20, 0.9)),
        )
        self.assertEqual(
            result.observation.arms["official"].ranking.base_target_rank,
            3,
        )
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_key_only_library_scoring_matches_full_reference(self) -> None:
        library_candidates = [
            candidate(I_L, 2, 0, "SMILES-L"),
            candidate(I_A, 8, 1, "SMILES-A"),
            candidate(I_B, 15, 2, "SMILES-B"),
        ]
        scores = {
            "official": {I_A: 0.2},
            "library": {I_L: 0.3, I_A: 0.8, I_B: 0.4},
        }

        def make_query() -> FakeReplayQuery:
            return self._query(
                "q-key-only",
                official_candidates=[candidate(I_A, 0, 0, "OFFICIAL-A")],
                official_target=False,
                library_candidates=library_candidates,
                library_expected_count=3,
                library_target=False,
            )

        full_query = make_query()
        full_resolver_calls = []
        full_callbacks = self._callbacks(
            scores,
            chunk_limit=2,
            resolver_calls=full_resolver_calls,
        )
        full_result = self._run([full_query], full_callbacks, chunk_size=2, shortlist_k=2)[0]

        keys_query = make_query()
        key_resolver_calls = []
        key_callbacks = self._callbacks(
            scores,
            chunk_limit=2,
            resolver_calls=key_resolver_calls,
            expect_library_keys=True,
        )
        keys_result = self._run(
            [keys_query],
            key_callbacks,
            chunk_size=2,
            shortlist_k=2,
            library_candidate_mode="keys_only",
        )[0]

        self.assertEqual(keys_result.observation, full_result.observation)
        self.assertEqual(dict(keys_result.shortlists), dict(full_result.shortlists))
        self.assertEqual(dict(keys_result.arm_status), dict(full_result.arm_status))
        self.assertEqual(key_resolver_calls, full_resolver_calls)
        self.assertEqual(key_callbacks[4], full_callbacks[4])
        self.assertEqual(key_callbacks[5], full_callbacks[5])
        self.assertEqual(keys_query._consumed, {"official": 1, "library": 1})
        self.assertEqual(full_query._consumed, {"official": 1, "library": 1})
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_unknown_missing_and_valid_empty_pools_remain_distinct_without_forcing(self) -> None:
        empty = self._query(
            "q-empty",
            official_status="empty_source_list",
            official_candidates=(),
            official_target=False,
            library_status="target_outside_window",
            library_candidates=(),
            library_expected_count=0,
            library_target=False,
        )
        unknown = self._query(
            "q-unknown",
            official_status="target_not_in_source_list",
            official_candidates=[candidate(I_A, 3, 0, "SMILES-A")],
            official_target=False,
            library_status="unknown_no_mass_window",
            library_failed_stage="neutral_mass_conversion",
            library_candidates=(),
            library_expected_count=None,
            library_target=None,
            neutral_mass=None,
        )
        missing = self._query(
            "q-missing-source",
            official_status="missing_source_key",
            official_failed_stage="official_source_key",
            official_candidates=(),
            official_target=False,
            library_status="target_outside_window",
            library_candidates=[candidate(I_L, 10, 0, "SMILES-L")],
            library_expected_count=1,
            library_target=False,
        )
        callbacks = self._callbacks(
            {
                "official": {I_A: 0.5},
                "library": {I_L: 0.4},
            },
            chunk_limit=1,
        )
        results = self._run([empty, unknown, missing], callbacks, chunk_size=1, shortlist_k=1)

        empty_official = results[0].observation.arms["official"]
        self.assertEqual(empty_official.coverage.candidate_count, 0)
        self.assertEqual(empty_official.ranking.candidate_count, 0)
        self.assertEqual(results[0].shortlists["official"].candidate_count, 0)

        unknown_observation = results[1].observation.arms["library"]
        self.assertIsNone(unknown_observation.coverage.candidate_count)
        self.assertIsNone(unknown_observation.ranking.candidate_count)
        self.assertIsNone(results[1].shortlists["library"])
        self.assertEqual(unknown._consumed["library"], 1)
        absent_official = results[1].observation.arms["official"].ranking
        self.assertFalse(absent_official.target_in_pool)
        self.assertIsNone(absent_official.base_target_rank)
        self.assertNotIn(I_T, absent_official.base_shortlist_ids)

        missing_observation = results[2].observation.arms["official"]
        self.assertIsNone(missing_observation.coverage.candidate_count)
        self.assertIsNone(missing_observation.ranking.candidate_count)
        self.assertEqual(results[2].arm_status["official"].failed_stage, "official_source_key")
        self.assertEqual(missing._consumed, {"official": 1, "library": 1})
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_inferred_spool_limit_fails_before_query_preparation_or_scoring(self) -> None:
        query = self._query(
            "q-too-large",
            official_candidates=[candidate(I_A, 1, 0, "A"), candidate(I_B, 2, 1, "B")],
            official_target=False,
        )
        callbacks = self._callbacks({"official": {I_A: 0.2, I_B: 0.1}, "library": {}}, chunk_limit=1)
        prepare, resolve, rerank, prepare_calls, score_calls, _ = callbacks
        stream = iter_paired_scoring_results(
            [query],
            prepare_query=prepare,
            resolve_shortlist_smiles=resolve,
            rerank_shortlist=rerank,
            spool_directory=self.spool,
            max_spool_bytes=2 * RECORD_BYTES - 1,
            chunk_size=1,
        )
        with self.assertRaisesRegex(SpoolCapacityError, "inferred spool size"):
            next(stream)
        self.assertEqual(prepare_calls, [])
        self.assertEqual(score_calls, [])
        self.assertEqual(query._consumed, {"official": 0, "library": 0})
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_score_validation_failure_cleans_partial_spool(self) -> None:
        query = self._query(
            "q-bad-score",
            official_candidates=[
                candidate(I_A, 1, 0, "A"),
                candidate(I_B, 2, 1, "B"),
                candidate(I_C, 3, 2, "C"),
            ],
            official_target=False,
        )
        prepare_calls = []
        scorer_calls = 0

        def prepare(current_query):
            nonlocal scorer_calls
            prepare_calls.append(current_query.query_id)

            def score(arm, chunk):
                nonlocal scorer_calls
                scorer_calls += 1
                return [0.5 if scorer_calls == 1 else math.nan for _ in chunk]

            return score

        stream = iter_paired_scoring_results(
            [query],
            prepare_query=prepare,
            resolve_shortlist_smiles=lambda _query, _arm, keys: {
                identity: f"SMILES-{identity}" for identity, _position in keys
            },
            rerank_shortlist=lambda _query, _arm, records, _smiles: [row[2] for row in records],
            spool_directory=self.spool,
            max_spool_bytes=1024,
            chunk_size=1,
            shortlist_k=2,
        )
        with self.assertRaisesRegex(PairedScoringError, "not finite"):
            next(stream)
        self.assertEqual(prepare_calls, ["q-bad-score"])
        self.assertEqual(scorer_calls, 2)
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_actual_candidate_count_and_chunk_output_count_are_checked(self) -> None:
        overlong = self._query(
            "q-overlong",
            official_candidates=[candidate(I_A, 1, 0, "A"), candidate(I_B, 2, 1, "B")],
            official_target=False,
        )
        overlong._official_expected_count = 1
        callbacks = self._callbacks({"official": {I_A: 0.5, I_B: 0.4}, "library": {}}, chunk_limit=2)
        with self.assertRaisesRegex(PairedScoringError, "exceeded expected count"):
            next(iter_paired_scoring_results(
                [overlong],
                prepare_query=callbacks[0],
                resolve_shortlist_smiles=callbacks[1],
                rerank_shortlist=callbacks[2],
                spool_directory=self.spool,
                max_spool_bytes=1024,
                chunk_size=2,
                shortlist_k=1,
            ))
        self.assertEqual(list(self.spool.iterdir()), [])

        short_output = self._query(
            "q-short-output",
            official_candidates=[candidate(I_A, 1, 0, "A"), candidate(I_B, 2, 1, "B")],
            official_target=False,
        )
        stream = iter_paired_scoring_results(
            [short_output],
            prepare_query=lambda _query: lambda _arm, _chunk: [0.5],
            resolve_shortlist_smiles=lambda _query, _arm, keys: {
                identity: f"SMILES-{identity}" for identity, _position in keys
            },
            rerank_shortlist=lambda _query, _arm, records, _smiles: [row[2] for row in records],
            spool_directory=self.spool,
            max_spool_bytes=1024,
            chunk_size=2,
            shortlist_k=1,
        )
        with self.assertRaisesRegex(PairedScoringError, "scores for a 2-candidate chunk"):
            next(stream)
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_empty_pool_rejects_a_none_row_instead_of_treating_it_as_eof(self) -> None:
        empty_with_bad_row = self._query(
            "q-empty-with-row",
            official_status="empty_source_list",
            official_candidates=(None,),
            official_target=False,
        )
        empty_with_bad_row._official_expected_count = 0
        callbacks = self._callbacks({"official": {}, "library": {}}, chunk_limit=1)
        with self.assertRaisesRegex(PairedScoringError, "exceeds its expected empty pool"):
            next(self._stream([empty_with_bad_row], callbacks))
        self.assertEqual(empty_with_bad_row._yielded["official"], 1)
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_unavailable_stream_fails_on_first_unexpected_row(self) -> None:
        invalid_unknown = self._query(
            "q-unknown-with-row",
            library_status="unknown_no_mass_window",
            library_failed_stage="neutral_mass_conversion",
            library_candidates=[candidate(I_L, 10, 0, "SMILES-L")],
            library_expected_count=None,
            library_target=None,
            neutral_mass=None,
        )
        callbacks = self._callbacks({"official": {}, "library": {I_L: 0.2}}, chunk_limit=1)
        with self.assertRaisesRegex(PairedScoringError, "unavailable candidate pool yielded"):
            next(self._stream([invalid_unknown], callbacks, library_candidate_mode="keys_only"))
        self.assertEqual(invalid_unknown._yielded["library"], 1)
        self.assertEqual(invalid_unknown._consumed["library"], 0)
        self.assertEqual(list(self.spool.iterdir()), [])

    def _stream(self, queries, callbacks, *, library_candidate_mode: str = "full"):
        prepare, resolve, rerank, *_ = callbacks
        return iter_paired_scoring_results(
            queries,
            prepare_query=prepare,
            resolve_shortlist_smiles=resolve,
            rerank_shortlist=rerank,
            spool_directory=self.spool,
            max_spool_bytes=4096,
            chunk_size=1,
            shortlist_k=1,
            library_candidate_mode=library_candidate_mode,
        )


if __name__ == "__main__":
    unittest.main()
