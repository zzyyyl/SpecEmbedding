from __future__ import annotations

import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import rdBase


class _SyntheticPeaks:
    def __init__(self):
        self.mz = np.asarray([75.0, 101.0, 151.0], dtype=np.float32)
        self.intensities = np.asarray([10.0, 4.0, 1.0], dtype=np.float32)

    @property
    def to_numpy(self):
        return np.column_stack((self.mz, self.intensities))


class _SyntheticSpectrum:
    def __init__(self, smiles="CC", *, scale=1.0):
        self.peaks = _SyntheticPeaks()
        self.peaks.intensities *= scale
        self.metadata = {"precursor_mz": 200.0, "smiles": smiles}

    def get(self, key):
        return self.metadata.get(key)


def _load_adapter_module():
    module_name = "SpecEmbedding.utils.structure_library_a12"
    if "matchms" in sys.modules:
        return importlib.import_module(module_name)
    matchms_stub = types.ModuleType("matchms")
    matchms_stub.Spectrum = _SyntheticSpectrum
    had_matchms = "matchms" in sys.modules
    previous_matchms = sys.modules.get("matchms")
    sys.modules["matchms"] = matchms_stub
    try:
        return importlib.import_module(module_name)
    finally:
        if had_matchms:
            sys.modules["matchms"] = previous_matchms
        else:
            sys.modules.pop("matchms", None)


a12 = _load_adapter_module()
shortlist = importlib.import_module("SpecEmbedding.utils.structure_library_shortlist")
BaseScoredCandidate = shortlist.BaseScoredCandidate
rank_and_rerank_query = shortlist.rank_and_rerank_query


def _limits(**overrides):
    values = {
        "max_spectra_per_batch": 8,
        "max_raw_peaks_per_spectrum": 128,
        "max_graphs_per_batch": 8,
        "max_nodes_per_graph": 32,
        "max_nodes_per_batch": 128,
        "max_edges_per_batch": 256,
        "max_smiles_chars": 256,
        "max_reference_pairs": 8,
    }
    values.update(overrides)
    return a12.A12EncodingLimits(**values)


def _spectrum(smiles="CC", *, scale=1.0):
    return _SyntheticSpectrum(smiles, scale=scale)


class _SyntheticModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def encode_spec(self, mz, intensity, mask, *, normalize):
        vector = torch.zeros((len(mz), a12.A12_EMBEDDING_DIM), device=mz.device)
        vector[:, 0] = (mz.masked_fill(mask, 0).sum(dim=1) / 1000.0) + 1.0
        vector[:, 1] = (intensity.masked_fill(mask, 0).sum(dim=1) / 20.0) + 1.0
        return F.normalize(vector * self.weight, dim=-1) if normalize else vector * self.weight

    def encode_mol(self, graph, *, normalize):
        size = graph.graph_size_features.reshape(-1, 2)
        vector = torch.zeros((len(size), a12.A12_EMBEDDING_DIM), device=size.device)
        vector[:, 0] = size[:, 0] + 1.0
        vector[:, 1] = size[:, 1] + 1.0
        for graph_index in range(len(size)):
            vector[graph_index, 2] = graph.x[graph.batch == graph_index, 0].float().sum()
        return F.normalize(vector * self.weight, dim=-1) if normalize else vector * self.weight


def _adapter(*, model=None, limits=None):
    return a12.A12FrozenEncoder(
        model or _SyntheticModel(),
        device=torch.device("cpu"),
        limits=limits or _limits(),
        binding_receipt={"synthetic": True},
    )


def _selection(checkpoint_path):
    model_config = json.loads(json.dumps(a12.FROZEN_A12_MODEL_CONFIG))
    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": a12.A12_CHECKPOINT_SHA256,
        "seed": a12.A12_SEED,
        "stages": {"stage2": {"best_epoch": a12.A12_BEST_EPOCH}},
        "model_config": model_config,
        "config_snapshot": {
            "model": json.loads(json.dumps(model_config)),
            "data": {"tokenizer": {"max_len": 100, "show_progress_bar": True}},
        },
        "graph_policy": "rdkit_sanitized",
        "rdkit_version": rdBase.rdkitVersion,
    }


class StructureLibraryA12Tests(unittest.TestCase):
    def test_load_binds_hashes_selection_fields_and_safe_strict_state(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best_model_stage2.pth"
            selection_path = Path(directory) / "alignment_selection.json"
            checkpoint.write_bytes(b"synthetic checkpoint bytes")
            selection_path.write_text(json.dumps(_selection(checkpoint)), encoding="utf-8")
            observed_load = {}

            def fake_sha256_file(path):
                return (a12.A12_CHECKPOINT_SHA256 if Path(path).name == checkpoint.name
                        else a12.A12_SELECTION_SHA256)

            def safe_load(path, *, map_location, weights_only):
                observed_load.update(path=path, map_location=map_location, weights_only=weights_only)
                return {"weight": torch.tensor(2.0)}

            binding = a12.A12ExpectedBinding(
                checkpoint_sha256=a12.A12_CHECKPOINT_SHA256,
                selection_sha256=a12.A12_SELECTION_SHA256,
                seed=42,
                best_epoch=22,
            )
            with (patch.object(a12, "sha256_file", side_effect=fake_sha256_file),
                  patch.object(a12, "build_formal_alignment", side_effect=lambda _config: _SyntheticModel()),
                  patch.object(torch, "load", side_effect=safe_load)):
                adapter = a12.A12FrozenEncoder.load(
                    checkpoint,
                    device="cpu",
                    expected=binding,
                    limits=_limits(),
                )

            self.assertEqual(observed_load, {"path": checkpoint.resolve(), "map_location": "cpu", "weights_only": True})
            self.assertEqual(adapter.model.weight.item(), 2.0)
            self.assertFalse(adapter.model.training)
            self.assertEqual(adapter.binding_receipt["best_epoch"], 22)
            self.assertEqual(adapter.binding_receipt["model_config"], a12.FROZEN_A12_MODEL_CONFIG)

    def test_selection_config_mismatch_fails_closed(self):
        mutations = (
            lambda value: value.update(seed=True),
            lambda value: value["stages"]["stage2"].update(best_epoch=21),
            lambda value: value["model_config"]["mol_encoder"].update(n_layers=3),
            lambda value: value["config_snapshot"]["data"]["tokenizer"].update(max_len=99),
            lambda value: value.update(graph_policy="legacy_raw"),
        )
        binding = a12.A12ExpectedBinding(a12.A12_CHECKPOINT_SHA256, a12.A12_SELECTION_SHA256, 42, 22)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best_model_stage2.pth"
            checkpoint.touch()
            for mutate in mutations:
                with self.subTest(mutation=mutate):
                    selection = _selection(checkpoint)
                    mutate(selection)
                    with self.assertRaises(a12.A12BindingError):
                        a12._validate_selection(selection, binding, checkpoint_path=checkpoint)

    def test_historical_tokenizer_and_sanitized_graphs_return_normalized_ordered_vectors(self):
        adapter = _adapter()
        spec = adapter.encode_spectra([_spectrum("CC"), _spectrum("CO")])
        molecules = adapter.encode_molecule_chunk(["C", "CC", "CO"])

        self.assertEqual(tuple(spec.shape), (2, 512))
        self.assertEqual(tuple(molecules.shape), (3, 512))
        self.assertEqual(spec.dtype, torch.float32)
        self.assertEqual(molecules.dtype, torch.float32)
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(spec, dim=1), torch.ones(2), atol=1e-6))
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(molecules, dim=1), torch.ones(3), atol=1e-6))
        self.assertFalse(torch.equal(molecules[0], molecules[1]))
        self.assertFalse(torch.equal(molecules[1], molecules[2]))

    def test_graph_and_batch_limits_fail_without_dropping_rows(self):
        with self.assertRaisesRegex(a12.A12BatchError, "limit is 1"):
            _adapter(limits=_limits(max_graphs_per_batch=1)).encode_molecule_chunk(["C", "CC"])
        with self.assertRaisesRegex(a12.A12GraphError, "per-graph limit"):
            _adapter(limits=_limits(max_nodes_per_graph=1)).encode_molecule_chunk(["CC"])
        with self.assertRaisesRegex(a12.A12BatchError, "total-node limit"):
            _adapter(limits=_limits(max_nodes_per_batch=2)).encode_molecule_chunk(["C", "CC"])
        with self.assertRaisesRegex(a12.A12GraphError, "construction failed"):
            _adapter().encode_molecule_chunk(["not-a-smiles("])

    def test_fixed_shortlist_adapter_uses_exact_source_smiles_mapping(self):
        adapter = _adapter()
        target = "target-2D"
        rows = [
            BaseScoredCandidate("candidate-a-2D", 0, 0.8),
            BaseScoredCandidate("candidate-b-2D", 1, 0.7),
            BaseScoredCandidate(target, 2, 0.6),
        ]
        source_smiles = {
            "candidate-a-2D": "C",
            "candidate-b-2D": "CC",
            target: "CO",
        }
        scorer = adapter.fixed_shortlist_scorer_for_spectrum(_spectrum(), source_smiles)
        result = rank_and_rerank_query(
            "query-1",
            rows,
            expected_candidate_count=3,
            target_id=target,
            target_base_score=0.6,
            shortlist_k=2,
            rerank_scorer=scorer,
        )

        self.assertEqual(result.rerank_score_count, 2)
        self.assertEqual(result.base_shortlist_ids, ("candidate-a-2D", "candidate-b-2D"))
        self.assertEqual(result.reranked_target_rank, 3)

    def test_reference_pair_check_requires_explicit_tolerance_and_reports_only_given_pairs(self):
        adapter = _adapter()
        spectrum = _spectrum()
        spectrum_embedding = adapter.encode_spectra([spectrum])
        molecule_embedding = adapter.encode_molecule_chunk(["CC"])
        expected = float(adapter.score_paired_embeddings(spectrum_embedding, molecule_embedding)[0])
        report = adapter.check_score_compatibility_pairs(
            [a12.A12ScoreReference(spectrum, "CC", expected, "synthetic-pair")],
            absolute_tolerance=1e-7,
            relative_tolerance=0.0,
        )

        self.assertTrue(report.passed)
        self.assertEqual(report.pair_count, 1)
        self.assertEqual(report.pairs[0].label, "synthetic-pair")
        self.assertEqual(report.maximum_absolute_error, 0.0)
        exact = adapter.check_score_compatibility_pairs(
            [a12.A12ScoreReference(spectrum, "CC", expected, "exact-pair")],
            absolute_tolerance=0.0,
            relative_tolerance=0.0,
        )
        mismatch = adapter.check_score_compatibility_pairs(
            [a12.A12ScoreReference(spectrum, "CC", expected + 0.001, "mismatched-pair")],
            absolute_tolerance=0.0,
            relative_tolerance=0.0,
        )
        self.assertTrue(exact.passed)
        self.assertFalse(mismatch.passed)


if __name__ == "__main__":
    unittest.main()
