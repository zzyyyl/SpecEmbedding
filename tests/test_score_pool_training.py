"""Synthetic CPU checks for the A22 score-pool training binding."""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest

from SpecEmbedding.utils.model_score_sampling import build_model_score_pool
from SpecEmbedding.utils.score_pool_training import (
    ScorePoolTrainingIndex,
    read_score_pool,
    validate_score_pool_binding,
    write_score_pool,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

CHECKPOINT = "c" * 64
METADATA = "d" * 64


def make_index() -> TrainingCandidateIndex:
    identities = ["A" * 14, "A" * 14, "B" * 14, "C" * 14, "D" * 14, "E" * 14]
    candidate_indices = np.asarray(
        [[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, -1, -1]], dtype=np.int32
    )
    source_positions = np.asarray(
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, -1, -1]], dtype=np.int16
    )
    positive_mask = np.asarray(
        [[True, True, False, False, False, False], [True, False, False, False, False, False]],
        dtype=np.bool_,
    )
    metadata = {
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "query_target_rows": np.asarray([0, 1, 0], dtype=np.int32),
        "raw_query_indices": np.arange(3, dtype=np.int32),
        "target_identity_2d": ["A" * 14, "B" * 14],
        "mol_identity_2d": identities,
    }
    return TrainingCandidateIndex(
        metadata,
        {"sha256": METADATA, "dataset_manifest_sha256": "e" * 64},
        pool_cache_size=2,
    )


def make_pool(index: TrainingCandidateIndex, *, source_epoch: int = 5,
              start: int = 6, end: int = 10, metadata_sha: str = METADATA,
              checkpoint_sha: str = CHECKPOINT):
    scores = np.asarray(
        [[0.1, 0.2, 2.0, 1.0, 0.5, -0.5],
         [2.0, 1.0, 0.5, -0.5, np.nan, np.nan],
         [0.1, 0.2, -0.5, 1.0, 2.0, 0.5]],
        dtype=np.float32,
    )
    mask = np.isfinite(scores)
    return build_model_score_pool(
        index,
        scores,
        mask,
        np.arange(3, dtype=np.int32),
        np.asarray([0, 1, 0], dtype=np.int32),
        score_scale=2.0,
        source_epoch=source_epoch,
        applicable_epoch_start=start,
        applicable_epoch_end=end,
        checkpoint_sha256=checkpoint_sha,
        metadata_sha256=metadata_sha,
        negative_count=2,
        top_pool_size=2,
        hard_count=1,
    )


def assert_same_sample(left, right):
    assert np.array_equal(left.molecule_indices, right.molecule_indices)
    assert np.array_equal(left.source_positions, right.source_positions)
    assert left.identity_2d == right.identity_2d


def test_warmup_delegates_exact_source_order_sampling_and_later_missing_pool_fails():
    index = make_index()
    adapter = ScorePoolTrainingIndex(index, warmup_end=5, refresh_period=5, negative_count=2,
                                     top_pool_size=2, hard_count=1)
    for epoch in range(1, 6):
        for query in range(len(index)):
            assert_same_sample(
                adapter.sample(query, negative_count=2, seed=37, epoch=epoch),
                index.sample(query, negative_count=2, seed=37, epoch=epoch),
            )
    with pytest.raises(RuntimeError, match="No complete score pool"):
        adapter.sample(0, negative_count=2, seed=37, epoch=6)


def test_refresh_intervals_are_contiguous_and_fail_closed_at_the_boundary():
    index = make_index()
    adapter = ScorePoolTrainingIndex(index, warmup_end=5, refresh_period=5, negative_count=2,
                                     top_pool_size=2, hard_count=1)
    first = make_pool(index)
    binding = adapter.install_pool(first)
    assert binding["source_epoch"] == 5
    assert adapter.pool_for_epoch(6) is first and adapter.pool_for_epoch(10) is first
    with pytest.raises(RuntimeError, match="No complete score pool"):
        adapter.pool_for_epoch(11)
    second = make_pool(index, source_epoch=10, start=11, end=15, checkpoint_sha="f" * 64)
    adapter.install_pool(second)
    assert adapter.pool_for_epoch(11) is second
    with pytest.raises(RuntimeError, match="expired"):
        adapter.pool_for_epoch(6)
    with pytest.raises(ValueError, match="validity|source epoch"):
        adapter.install_pool(make_pool(index, source_epoch=20, start=21, end=25, checkpoint_sha="a" * 64))
    with pytest.raises(ValueError, match="refresh period"):
        adapter.install_pool(make_pool(index, source_epoch=15, start=16, end=21, checkpoint_sha="b" * 64))


def test_wrong_metadata_and_partial_artifacts_are_rejected(tmp_path):
    index = make_index()
    pool = make_pool(index)
    assert validate_score_pool_binding(pool, index)["state"] == "complete"
    with pytest.raises(ValueError, match="metadata SHA"):
        validate_score_pool_binding(pool, index, expected_metadata_sha256="a" * 64)
    with pytest.raises(ValueError, match="checkpoint/state SHA"):
        validate_score_pool_binding(pool, index, expected_checkpoint_sha256="a" * 64)

    path = tmp_path / "pool.pkl"
    record = write_score_pool(pool, path)
    assert record["bytes"] == path.stat().st_size and len(record["sha256"]) == 64
    loaded = read_score_pool(
        path,
        expected_metadata_sha256=METADATA,
        expected_checkpoint_sha256=CHECKPOINT,
        expected_source_epoch=5,
        expected_applicable_epoch_start=6,
        expected_applicable_epoch_end=10,
    )
    assert loaded.pool_version == pool.pool_version
    with pytest.raises(FileExistsError):
        write_score_pool(pool, path)
    partial = tmp_path / "partial.pkl"
    partial.write_bytes(path.read_bytes()[:17])
    with pytest.raises(ValueError, match="partial or malformed"):
        read_score_pool(partial)


def test_binding_requires_complete_prediction_and_stable_file_receipt(tmp_path):
    index = make_index()
    pool = make_pool(index)
    damaged_counts = np.asarray(pool.predicted_counts).copy()
    damaged_counts[0] -= 1
    damaged = replace(pool, predicted_counts=damaged_counts)
    with pytest.raises(ValueError, match="predicted counts"):
        validate_score_pool_binding(damaged, index)
    with pytest.raises(ValueError, match="score scale"):
        validate_score_pool_binding(pool, index, expected_score_scale=3.0)
    path = tmp_path / "pool.pkl"
    record = write_score_pool(pool, path)
    with pytest.raises(ValueError, match="artifact SHA"):
        read_score_pool(path, expected_file_sha256="a" * 64, expected_file_bytes=record["bytes"])


def test_adapter_preserves_readonly_pool_and_pickle_roundtrip(tmp_path):
    index = make_index()
    pool = make_pool(index)
    path = tmp_path / "pool.pkl"
    write_score_pool(pool, path)
    loaded = read_score_pool(path, expected_metadata_sha256=METADATA)
    adapter = ScorePoolTrainingIndex(index, warmup_end=5, refresh_period=5, negative_count=2,
                                     top_pool_size=2, hard_count=1, pools=[loaded])
    assert adapter.provenance["sha256"] == METADATA
    assert adapter.sampling_binding(5)["mode"] == "source_order_uniform"
    assert adapter.sampling_binding(6)["mode"] == "model_score_pool"
    restored = pickle.loads(pickle.dumps(adapter))
    assert_same_sample(
        restored.sample(0, negative_count=2, seed=13, epoch=6),
        adapter.sample(0, negative_count=2, seed=13, epoch=6),
    )
    with pytest.raises(ValueError):
        loaded.query_aggregates[0] = 1.0
