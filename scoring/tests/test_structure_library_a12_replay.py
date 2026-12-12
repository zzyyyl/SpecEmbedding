"""Synthetic integration checks for digest-bound paired A12 replay."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from SpecEmbedding.utils.structure_library_a12_replay import (
    A12ReplayBindingError,
    A12ReplayStreamError,
    iter_a12_mass_replay,
)
from SpecEmbedding.utils.structure_library_paired_scoring import PairedScoringError, ScoringQueryContext
from SpecEmbedding.utils.structure_library_replay_inputs import (
    ReplayCandidate,
    ReplayCandidateKey,
    ReplayQueryInput,
)

I_A = "AAAAAAAAAAAAAA"
I_T = "TTTTTTTTTTTTTT"
MODEL_SHA = "1" * 64
INDEX_SHA = "2" * 64
RAW_SHA = "3" * 64
SPEC_SHA = "4" * 64


def _unit_vector(first: float) -> np.ndarray:
    remainder = (1.0 - first * first) ** 0.5
    result = np.zeros((512,), dtype=np.float32)
    result[0] = first
    result[1] = remainder
    return result


class _Query(ReplayQueryInput):
    def __init__(self, *, neutral_mass: float | None = 100.0) -> None:
        self._query_id = "q-a12"
        self._target_identity = I_T
        self._neutral_mass = neutral_mass
        self._official = (
            ReplayCandidate(0, 0, I_A, "OFFICIAL-A"),
            ReplayCandidate(1, 1, I_T, "OFFICIAL-T"),
        )
        self._library = (
            ReplayCandidateKey(10, 0, I_A),
            ReplayCandidateKey(20, 1, I_T),
        )
        self._official_used = False
        self._library_used = False
        self._official_exhausted = False
        self._library_exhausted = False

    @property
    def query_id(self) -> str:
        return self._query_id

    @property
    def validation_index(self) -> int:
        return 0

    @property
    def source_data_row(self) -> int:
        return 1

    @property
    def neutral_mass(self) -> float | None:
        return self._neutral_mass

    @property
    def target_identity_2d(self) -> str:
        return self._target_identity

    @property
    def official_pool_status(self) -> str:
        return "target_covered"

    @property
    def official_failed_stage(self) -> str:
        return "none"

    @property
    def official_expected_distinct_count(self) -> int:
        return len(self._official)

    @property
    def official_target_in_pool(self) -> bool:
        return True

    @property
    def library_status(self) -> str:
        return "target_in_window"

    @property
    def library_failed_stage(self) -> str:
        return "none"

    @property
    def library_expected_distinct_count(self) -> int:
        return len(self._library)

    @property
    def library_target_in_window(self) -> bool:
        return True

    def iter_official_candidates(self):
        if self._official_used:
            raise RuntimeError("official candidate stream reused")
        self._official_used = True
        yield from self._official
        self._official_exhausted = True

    def iter_library_candidate_keys(self):
        if self._library_used:
            raise RuntimeError("library key stream reused")
        self._library_used = True
        yield from self._library
        self._library_exhausted = True

    def iter_library_candidates(self):
        raise AssertionError("key-only library scoring must not request source SMILES")

    def resolve_shortlist_smiles(self, arm: str, source_keys):
        if arm == "official" and not self._official_exhausted:
            raise AssertionError("official shortlist resolution preceded stream exhaustion")
        if arm == "library" and not self._library_exhausted:
            raise AssertionError("library shortlist resolution preceded stream exhaustion")
        return {identity: f"SOURCE-{identity}" for identity, _ in source_keys}


class _Replay:
    def __init__(self, query: _Query) -> None:
        self.manifest_binding = SimpleNamespace(
            artifact_sha256={"structure_library_index": INDEX_SHA},
            input_sha256={"raw_validation_tsv": RAW_SHA},
        )
        self._query = query
        self._active = False
        self._finished = False

    def __enter__(self):
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._active = False
        if exc_type is None and not self._finished:
            raise RuntimeError("synthetic replay was not exhausted")
        return False

    def iter_queries(self):
        if not self._active:
            raise RuntimeError("replay stream used outside its context")
        yield self._query
        self._finished = True


class _SpectrumRecord:
    def __init__(self, query: ScoringQueryContext) -> None:
        self.query = query

    def to_matchms(self):
        return self


class _Spectra:
    def __init__(self, query: ScoringQueryContext, *, extra: bool = False) -> None:
        self.expected_sha256 = RAW_SHA
        self._records = [_SpectrumRecord(query)]
        if extra:
            self._records.append(_SpectrumRecord(query))
        self._active = False
        self._finished = False

    def __enter__(self):
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._active = False
        if exc_type is None and not self._finished:
            raise RuntimeError("synthetic spectra were not exhausted")
        return False

    def iter_spectra(self):
        if not self._active:
            raise RuntimeError("spectrum stream used outside its context")
        for record in self._records:
            yield record
        self._finished = True


class _Encoder:
    def __init__(self) -> None:
        self.binding_receipt = {"checkpoint_sha256": MODEL_SHA}
        self.limits = SimpleNamespace(max_graphs_per_batch=2)
        self.device = SimpleNamespace(type="cpu", index=None)
        self.molecule_calls: list[tuple[str, ...]] = []
        self.spectrum_calls = 0
        self._molecules = {
            "OFFICIAL-A": _unit_vector(0.9),
            "OFFICIAL-T": _unit_vector(0.8),
        }

    def encode_spectra(self, spectra):
        if len(spectra) != 1:
            raise AssertionError("one spectrum must be encoded for each paired query")
        self.spectrum_calls += 1
        return np.asarray([_unit_vector(1.0)], dtype=np.float32)

    def encode_molecule_chunk(self, smiles):
        ordered = tuple(smiles)
        self.molecule_calls.append(ordered)
        return np.asarray([self._molecules[value] for value in ordered], dtype=np.float32)

    def score_embeddings(self, spectrum, molecules):
        return np.asarray(molecules, dtype=np.float32) @ np.asarray(spectrum, dtype=np.float32)


class _LibraryBank:
    def __init__(self) -> None:
        self.expected_model_sha256 = MODEL_SHA
        self.expected_source_sha256 = INDEX_SHA
        self.expected_encoder_spec_sha256 = SPEC_SHA
        self.manifest = {"encoder_spec_sha256": SPEC_SHA}
        self.max_read_rows = 2
        self.reads: list[tuple[int, ...]] = []
        self._vectors = {
            10: _unit_vector(0.9),
            20: _unit_vector(0.8),
        }

    def read_rows(self, source_rows):
        rows = tuple(int(row) for row in source_rows)
        self.reads.append(rows)
        return np.asarray([self._vectors[row] for row in rows], dtype=np.float32)


class StructureLibraryA12ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="a12-replay-test-")
        self.spool = Path(self.temporary_directory.name)
        self.context = ScoringQueryContext("q-a12", 0, 1, 100.0)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _run(self, *, extra_spectrum: bool = False, neutral_mass: float | None = 100.0):
        query = _Query(neutral_mass=neutral_mass)
        return iter_a12_mass_replay(
            _Replay(query),
            _Spectra(
                ScoringQueryContext("q-a12", 0, 1, neutral_mass),
                extra=extra_spectrum,
            ),
            _Encoder(),
            _LibraryBank(),
            expected_encoder_spec_sha256=SPEC_SHA,
            spool_directory=str(self.spool),
            max_spool_bytes=4096,
            chunk_size=2,
            shortlist_k=2,
        )

    def test_paired_streams_use_exact_official_smiles_and_library_vectors(self) -> None:
        encoder = _Encoder()
        bank = _LibraryBank()
        query = _Query()
        replay = _Replay(query)
        spectra = _Spectra(self.context)
        mass_calls: list[tuple[float, tuple[tuple[str, float], ...], dict[str, str]]] = []

        def mass_rerank(observed_mass, shortlist, source_smiles):
            mass_calls.append((observed_mass, tuple(shortlist), dict(source_smiles)))
            return tuple(1.0 if identity == I_T else 0.0 for identity, _ in shortlist)

        with patch(
            "SpecEmbedding.utils.structure_library_a12_replay.score_mass_consistent_shortlist",
            side_effect=mass_rerank,
        ):
            results = list(
                iter_a12_mass_replay(
                    replay,
                    spectra,
                    encoder,
                    bank,
                    expected_encoder_spec_sha256=SPEC_SHA,
                    spool_directory=str(self.spool),
                    max_spool_bytes=4096,
                    chunk_size=2,
                    shortlist_k=2,
                )
            )

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result.query_id, "q-a12")
        self.assertEqual(result.shortlists["official"].target_id, I_T)
        self.assertEqual(result.shortlists["library"].target_id, I_T)
        self.assertEqual(result.shortlists["official"].base_target_rank, 2)
        self.assertEqual(result.shortlists["library"].base_target_rank, 2)
        self.assertEqual(result.shortlists["official"].reranked_target_rank, 1)
        self.assertEqual(result.shortlists["library"].reranked_target_rank, 1)
        self.assertEqual(encoder.molecule_calls, [("OFFICIAL-A", "OFFICIAL-T")])
        self.assertEqual(bank.reads, [(10, 20)])
        self.assertEqual(encoder.spectrum_calls, 1)
        self.assertEqual([call[0] for call in mass_calls], [100.0, 100.0])
        self.assertEqual([tuple(identity for identity, _ in call[1]) for call in mass_calls],
                         [(I_A, I_T), (I_A, I_T)])
        self.assertTrue(query._official_used)
        self.assertTrue(query._library_used)
        self.assertTrue(query._official_exhausted)
        self.assertTrue(query._library_exhausted)

    def test_artifact_binding_and_stream_exhaustion_fail_closed(self) -> None:
        replay = _Replay(_Query())
        spectra = _Spectra(self.context)
        encoder = _Encoder()
        bank = _LibraryBank()
        bank.expected_source_sha256 = "9" * 64
        with self.assertRaisesRegex(A12ReplayBindingError, "source SHA-256"):
            iter_a12_mass_replay(
                replay,
                spectra,
                encoder,
                bank,
                expected_encoder_spec_sha256=SPEC_SHA,
                spool_directory=str(self.spool),
                max_spool_bytes=4096,
                chunk_size=2,
            )

        with patch(
            "SpecEmbedding.utils.structure_library_a12_replay.score_mass_consistent_shortlist",
            return_value=(0.0, 0.0),
        ):
            with self.assertRaisesRegex(A12ReplayStreamError, "extra retained row"):
                list(self._run(extra_spectrum=True))

    def test_missing_observed_mass_is_explicitly_rejected(self) -> None:
        with self.assertRaisesRegex(PairedScoringError, "no observed neutral mass"):
            list(self._run(neutral_mass=None))


if __name__ == "__main__":
    unittest.main()
