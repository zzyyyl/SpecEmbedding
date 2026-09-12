"""Synthetic CPU checks for the A22 alignment input binding."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import SpecEmbedding.utils.score_pool_alignment_inputs as inputs
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.score_pool_alignment_inputs import (
    DEFAULT_SCORE_POOL_SETTINGS,
    build_score_pool_alignment_input,
    read_score_pool_alignment_input,
    score_pool_source_inputs,
    validate_score_pool_settings,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

TOKENIZER_CONFIG = {"max_len": 4, "show_progress_bar": False}


def _candidate_index(tmp_path):
    metadata = {
        "candidate_indices": np.asarray([[0, 1, 2], [1, 2, -1]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1, 2], [0, 1, -1]], dtype=np.int16),
        "positive_mask": np.asarray([[True, False, False], [True, False, False]], dtype=np.bool_),
        "query_target_rows": np.asarray([0, 1], dtype=np.int32),
        "raw_query_indices": np.arange(2, dtype=np.int32),
        "target_identity_2d": ["A" * 14, "B" * 14],
        "target_smiles": ["CCO", "CCN"],
        "mol_identity_2d": ["A" * 14, "B" * 14, "C" * 14],
        "mol_smiles": ["CCO", "CCN", "CCC"],
    }
    return TrainingCandidateIndex(
        metadata,
        {
            "path": str(tmp_path / "candidate.pkl"),
            "sha256": "a" * 64,
            "receipt_sha256": "b" * 64,
            "verification_sha256": "c" * 64,
            "dataset_manifest_sha256": "d" * 64,
        },
        pool_cache_size=2,
    )


def _data_path(tmp_path):
    data_path = tmp_path / "data"
    data_path.mkdir()
    outputs = {}
    for name in ("train.pkl", "val.pkl", "test.pkl", "candidates_mass.pkl", "candidates_formula.pkl"):
        payload = name.encode("utf-8")
        (data_path / name).write_bytes(payload)
        outputs[name] = {"sha256": sha256_file(data_path / name)}
    audits = {}
    for name in ("invalid_graph_mass.jsonl", "identity_retry_mass.jsonl"):
        (data_path / name).write_text("", encoding="utf-8")
        audits[name] = {"file": name, "sha256": sha256_file(data_path / name)}
    manifest = {"outputs": outputs, "candidate_audits": {"mass": {
        "graph_rejections": audits["invalid_graph_mass.jsonl"],
        "identity_retries": audits["identity_retry_mass.jsonl"],
    }}}
    (data_path / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return data_path


def _candidate_receipt(index):
    metadata = index.metadata
    keys = np.asarray([metadata["target_identity_2d"][int(row)] for row in metadata["query_target_rows"]])
    order = np.argsort(keys, kind="stable").astype(np.int64)
    return {
        "settings": {
            "enabled": True,
            "negative_count": 16,
            "loss_weight": 2.0,
            "pool_cache_size": 2,
            "graph_cache_size": 4,
        },
        "provenance": dict(index.provenance),
        "dataset_to_raw_query_sha256": hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
    }


def _graph_receipt(tmp_path, index):
    directory = tmp_path / "graph-cache"
    directory.mkdir()
    return {
        "directory": str(directory),
        "manifest_sha256": "f" * 64,
        "audit_sha256": "0" * 64,
        "provenance": {
            "index_sha256": "a" * 64,
            "dataset_manifest_sha256": "d" * 64,
            "graph_source_sha256": "1" * 64,
            "molecule_order_sha256": "2" * 64,
            "graph_policy": "rdkit_sanitized",
        },
        "files": {"x": {"filename": "x.bin", "sha256": "3" * 64}},
    }


def test_score_pool_settings_are_exact_and_disabled_by_default():
    enabled = {**DEFAULT_SCORE_POOL_SETTINGS, "enabled": True}
    assert validate_score_pool_settings(enabled) == enabled
    with pytest.raises(ValueError, match="exactly"):
        validate_score_pool_settings({"enabled": True})
    with pytest.raises(ValueError, match="hard_count"):
        validate_score_pool_settings({**enabled, "hard_count": 33, "top_pool_size": 32})


def test_build_and_read_bind_candidate_manifest_and_graph_cache(monkeypatch, tmp_path):
    index = _candidate_index(tmp_path)
    candidate = _candidate_receipt(index)
    data_path = _data_path(tmp_path)
    manifest_sha = sha256_file(data_path / "dataset_manifest.json")
    index.provenance["dataset_manifest_sha256"] = manifest_sha
    candidate["provenance"]["dataset_manifest_sha256"] = manifest_sha
    graph = _graph_receipt(tmp_path, index)
    graph["provenance"]["dataset_manifest_sha256"] = manifest_sha
    monkeypatch.setattr(inputs, "_expected_graph_receipt", lambda *_: (object(), graph))
    settings = {**DEFAULT_SCORE_POOL_SETTINGS, "enabled": True}

    receipt = build_score_pool_alignment_input(
        index, candidate, data_path=data_path, graph_cache_path=tmp_path / "unused", settings=settings,
        tokenizer_config=TOKENIZER_CONFIG,
    )
    assert receipt["state"] == "verified_score_pool_alignment_inputs"
    assert receipt["settings"] == settings
    assert receipt["candidate_training"]["provenance"] == candidate["provenance"]
    assert score_pool_source_inputs(receipt)["score_pool_dataset_manifest"]["sha256"] == manifest_sha

    input_path = tmp_path / "score_pool_training_input.json"
    input_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    loaded, fingerprint = read_score_pool_alignment_input(
        input_path, index, candidate, data_path=data_path,
        candidate_settings=candidate["settings"], settings=settings, tokenizer_config=TOKENIZER_CONFIG,
    )
    assert loaded.training_candidates.warmup_end == 5
    assert loaded.training_candidates.refresh_period == 5
    assert loaded.training_candidates.negative_count == 16
    assert fingerprint["sha256"] == sha256_file(input_path)


def test_score_pool_input_rejects_legacy_sampling_and_tampered_receipt(monkeypatch, tmp_path):
    index = _candidate_index(tmp_path)
    candidate = _candidate_receipt(index)
    data_path = _data_path(tmp_path)
    manifest_sha = sha256_file(data_path / "dataset_manifest.json")
    index.provenance["dataset_manifest_sha256"] = manifest_sha
    candidate["provenance"]["dataset_manifest_sha256"] = manifest_sha
    graph = _graph_receipt(tmp_path, index)
    graph["provenance"]["dataset_manifest_sha256"] = manifest_sha
    monkeypatch.setattr(inputs, "_expected_graph_receipt", lambda *_: (object(), graph))
    settings = {**DEFAULT_SCORE_POOL_SETTINGS, "enabled": True}
    receipt = build_score_pool_alignment_input(
        index, candidate, data_path=data_path, graph_cache_path=tmp_path / "unused", settings=settings,
        tokenizer_config=TOKENIZER_CONFIG,
    )
    input_path = tmp_path / "score_pool_training_input.json"
    input_path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="structural"):
        read_score_pool_alignment_input(
            input_path, index, {**candidate, "settings": {**candidate["settings"], "sampling": {}}},
            data_path=data_path, candidate_settings={**candidate["settings"], "sampling": {}}, settings=settings,
            tokenizer_config=TOKENIZER_CONFIG,
        )
    input_path.write_text(json.dumps({**receipt, "forcing": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forced positives"):
        read_score_pool_alignment_input(
            input_path, index, candidate, data_path=data_path,
            candidate_settings=candidate["settings"], settings=settings, tokenizer_config=TOKENIZER_CONFIG,
        )


def test_spectrum_refresh_view_reorders_grouped_dataset_into_raw_order(tmp_path):
    identities = ["A" * 14, "B" * 14]
    metadata = {
        "candidate_indices": np.asarray([[0, 1], [1, 0], [0, 1]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1], [0, 1], [1, 0]], dtype=np.int16),
        "positive_mask": np.asarray([[True, False], [True, False], [True, False]], dtype=np.bool_),
        "query_target_rows": np.asarray([0, 1, 0], dtype=np.int32),
        "raw_query_indices": np.arange(3, dtype=np.int32),
        "target_identity_2d": identities,
        "target_smiles": ["AA", "BB"],
        "mol_identity_2d": [identities[0], identities[1]],
        "mol_smiles": ["AA", "BB"],
    }
    index = TrainingCandidateIndex(metadata, {"sha256": "a" * 64}, pool_cache_size=2)

    def sequence(value, smiles):
        return {"mz": np.asarray([value], dtype=np.float32), "intensity": np.asarray([1], dtype=np.float32),
                "mask": np.asarray([False]), "smiles": smiles}

    grouped = type("Grouped", (), {})()
    grouped._data = {identities[0]: [sequence(10, "AA"), sequence(30, "AA")],
                     identities[1]: [sequence(20, "BB")]}
    grouped._spectrum_indices = [(identities[0], 0), (identities[0], 1), (identities[1], 0)]
    view = inputs._SpectrumScoreDataset(grouped, index)
    assert view._spectrum_indices == [(identities[0], 0), (identities[1], 0), (identities[0], 1)]
    assert [int(view[i]["raw_query_index"]) for i in range(3)] == [0, 1, 2]
    assert [int(view[i]["query_target_row"]) for i in range(3)] == [0, 1, 0]
    assert [float(view[i]["spec_mz"][0]) for i in range(3)] == [10.0, 20.0, 30.0]
    batch = inputs._spectrum_score_collate([view[i] for i in range(3)])
    assert batch["smiles"] == ["AA", "BB", "AA"]
