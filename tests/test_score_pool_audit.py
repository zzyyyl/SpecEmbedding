"""Synthetic CPU checks for the independent A22 completion audit."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from SpecEmbedding.utils.model_score_sampling import build_model_score_pool
from SpecEmbedding.utils.score_pool_alignment_inputs import DEFAULT_SCORE_POOL_SETTINGS
from SpecEmbedding.utils.score_pool_audit import (
    _audit_forward_files,
    _replay_candidate_epochs,
)
from SpecEmbedding.utils.score_pool_training import ScorePoolTrainingIndex, write_score_pool
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

IDENTITIES = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC",
              "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE", "FFFFFFFFFFFFFF"]
SCORE_SETTINGS = {**DEFAULT_SCORE_POOL_SETTINGS, "enabled": True}


def _index(tmp_path) -> TrainingCandidateIndex:
    metadata = {
        "candidate_indices": np.asarray([[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, -1, -1]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, -1, -1]], dtype=np.int16),
        "positive_mask": np.asarray([[True, False, False, False, False, False],
                                      [True, False, False, False, False, False]], dtype=np.bool_),
        "query_target_rows": np.asarray([0, 1, 0], dtype=np.int32),
        "raw_query_indices": np.arange(3, dtype=np.int32),
        "target_identity_2d": [IDENTITIES[0], IDENTITIES[2]],
        "target_smiles": ["M0", "M2"],
        "mol_identity_2d": IDENTITIES,
        "mol_smiles": [f"M{i}" for i in range(6)],
    }
    return TrainingCandidateIndex(metadata, {
        "path": str(tmp_path / "candidate.pkl"),
        "sha256": "d" * 64,
        "receipt_sha256": "e" * 64,
        "verification_sha256": "f" * 64,
        "dataset_manifest_sha256": "a" * 64,
    }, pool_cache_size=2)


def _pool(index, *, source_epoch=5, start=6, end=10, checkpoint="c" * 64):
    ids = np.asarray(index.metadata["candidate_indices"])
    scores = np.full((len(index), ids.shape[1]), np.nan, dtype=np.float32)
    valid = ids >= 0
    rows = np.asarray(index.metadata["query_target_rows"], dtype=np.int64)
    for query, row in enumerate(rows):
        scores[query, valid[row]] = np.linspace(.1, 1., int(valid[row].sum()), dtype=np.float32) + query * .01
    mask = valid[rows].copy()
    return build_model_score_pool(
        index, scores, mask, np.arange(len(index), dtype=np.int32), rows.astype(np.int32),
        score_scale=2., source_epoch=source_epoch, applicable_epoch_start=start,
        applicable_epoch_end=end, checkpoint_sha256=checkpoint,
        metadata_sha256=index.provenance["sha256"], negative_count=16,
        top_pool_size=32, hard_count=8,
    )


def _epoch_record(adapter, base, epoch, order, batch_sizes, seed=42):
    observed = hashlib.sha256()
    counts = np.zeros(len(adapter), dtype=np.int64)
    cursor = 0
    for size in batch_sizes:
        queries = order[cursor:cursor + size]
        cursor += size
        molecules, positions, ptr = [], [], [0]
        for query in queries.tolist():
            sample = adapter.sample(query, negative_count=16, seed=seed, epoch=epoch)
            if epoch <= 5:
                assert np.array_equal(sample.molecule_indices, base.sample(
                    query, negative_count=16, seed=seed, epoch=epoch).molecule_indices)
            counts[query] = len(sample.molecule_indices)
            molecules.extend(sample.molecule_indices.tolist())
            positions.extend(sample.source_positions.tolist())
            ptr.append(len(molecules))
        for values in (queries, ptr, molecules, positions):
            observed.update(len(values).to_bytes(8, "little"))
            observed.update(np.asarray(values, dtype="<i8").tobytes())
    return {
        "stage": "stage2", "epoch": epoch, "seed": seed, "queries": len(adapter),
        "unique_queries": len(adapter), "negative_samples": int(counts.sum()),
        "minimum_negatives": int(counts.min()), "maximum_negatives": int(counts.max()),
        "queries_without_negatives": int((counts == 0).sum()),
        "candidate_loss_query_mean": 1., "observed_query_sample_order_sha256": observed.hexdigest(),
        "batch_sizes": batch_sizes,
    }


def test_completion_replays_uniform_warmup_and_score_pool_epochs(tmp_path):
    base = _index(tmp_path)
    pool = _pool(base)
    pool_record = write_score_pool(pool, tmp_path / "score_pool.pkl")
    pool_binding = {
        "directory": str(tmp_path),
        "file": pool_record,
        "pool_version": pool.pool_version,
        "source_epoch": pool.source_epoch,
        "applicable_epoch_start": pool.applicable_epoch_start,
        "applicable_epoch_end": pool.applicable_epoch_end,
        "checkpoint_sha256": pool.checkpoint_sha256,
        "metadata_sha256": pool.metadata_sha256,
        "score_scale": pool.score_scale,
        "negative_count": pool.negative_count,
        "top_pool_size": pool.top_pool_size,
        "hard_count": pool.hard_count,
    }
    generator = ScorePoolTrainingIndex(base, warmup_end=5, refresh_period=5,
                                       negative_count=16, top_pool_size=32, hard_count=8)
    records = []
    order = np.asarray([2, 0, 1], dtype=np.int64)
    for epoch in range(1, 7):
        if epoch == 6:
            generator.install_pool(pool)
        records.append(_epoch_record(generator, base, epoch, order, [2, 1]))
    directory = tmp_path / "alignment"
    (directory / "candidate_training").mkdir(parents=True)
    for record in records:
        stem = directory / "candidate_training" / f"stage2_epoch{record['epoch']:03d}"
        np.save(stem.with_suffix(".npy"), order, allow_pickle=False)
        record["query_order_file"] = stem.with_suffix(".npy").name
        record["query_order_sha256"] = hashlib.sha256(stem.with_suffix(".npy").read_bytes()).hexdigest()
        stem.with_suffix(".json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    expected_data = {
        **ScorePoolTrainingIndex(base, warmup_end=5, refresh_period=5,
                                 negative_count=16, top_pool_size=32, hard_count=8).provenance,
        "negative_count": 16, "seed": 42, "graph_cache_size": 2,
        "dataset_to_raw_query_sha256": "trace",
        "negative_graph_augmentation": "Same probability/node/edge settings as training positive graphs",
    }
    stage = {
        "stop_epoch": 6,
        "candidate_training": {
            "loss": "baseline_bidirectional_inbatch_plus_per_query_candidate_ce",
            "candidate_loss_weight": 2., "data": expected_data, "epochs": records,
        },
    }
    # The private replay helper receives the already verified candidate index;
    # this test isolates epoch/hash semantics from the full on-disk input audit.
    report = _replay_candidate_epochs(
        directory, stage, ScorePoolTrainingIndex(base, warmup_end=5, refresh_period=5,
                                                 negative_count=16, top_pool_size=32, hard_count=8),
        base, {"enabled": True, "negative_count": 16, "loss_weight": 2.,
               "pool_cache_size": 2, "graph_cache_size": 2}, SCORE_SETTINGS,
        42, 2, {}, {6: pool_binding}, fingerprint_cache=None, graph_fingerprint=False,
        spectrum_metadata=None,
    )
    assert report["state"] == "verified_full_candidate_replay"
    assert report["warmup_uniform_replayed"] and report["score_pool_sampling_replayed"]
    damaged = json.loads((directory / "candidate_training/stage2_epoch006.json").read_text())
    damaged["observed_query_sample_order_sha256"] = "0" * 64
    (directory / "candidate_training/stage2_epoch006.json").write_text(json.dumps(damaged) + "\n")
    stage["candidate_training"]["epochs"][5] = damaged
    with pytest.raises(ValueError, match="hash replay"):
        _replay_candidate_epochs(
            directory, stage, ScorePoolTrainingIndex(base, warmup_end=5, refresh_period=5,
                                                     negative_count=16, top_pool_size=32, hard_count=8),
            base, {"enabled": True, "negative_count": 16, "loss_weight": 2.,
                   "pool_cache_size": 2, "graph_cache_size": 2}, SCORE_SETTINGS,
            42, 2, {}, {6: pool_binding}, fingerprint_cache=None, graph_fingerprint=False,
            spectrum_metadata=None,
        )


def test_completion_rebuilds_full_score_matrix_and_pool(tmp_path):
    from tests.test_score_pool_refresh import _refresh

    result, output = _refresh(tmp_path)
    # Consume the callback's persisted receipt, rather than reconstructing a
    # receipt in the test.  This exercises the actual float32 artifact and
    # binding schema emitted by FullTrainScorePoolRefresher.
    receipt = json.loads((output / "forward_receipt.json").read_text(encoding="utf-8"))
    assert receipt["bank_file"]["shape"] == [4, 2]
    assert receipt["scores_file"]["shape"] == [3, 4]
    assert receipt["prediction_mask_file"]["shape"] == [3, 4]
    assert receipt["query_binding_file"]["shape"] == [3, 2]
    index = __import__("tests.test_score_pool_refresh", fromlist=["_index"])._index()
    hashes = {}
    pool = _audit_forward_files(output, receipt, index, {
        "negative_count": 2, "top_pool_size": 2, "hard_count": 1,
    }, hashes)
    assert pool.pool_version == result.pool.pool_version
    assert str(output / "scores.float32.bin") in hashes
