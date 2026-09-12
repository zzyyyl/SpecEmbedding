"""Synthetic CPU checks for the immutable D31 model-score sampling pool."""

from __future__ import annotations

import copy
import math
import multiprocessing

import numpy as np
import pytest

from SpecEmbedding.utils.model_score_sampling import build_model_score_pool
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

CHECKPOINT_SHA = "c" * 64
METADATA_SHA = "d" * 64


def key(index: int) -> str:
    """Return a deterministic 14-letter identity for a synthetic molecule."""
    chars = []
    value = index
    for _ in range(14):
        chars.append(chr(ord("A") + value % 26))
        value //= 26
    return "".join(reversed(chars))


def make_index(candidate_rows: list[list[int]], target_rows: list[int], mol_identity: list[str]) -> TrainingCandidateIndex:
    width = max(len(row) for row in candidate_rows)
    ids = np.full((len(candidate_rows), width), -1, dtype=np.int32)
    positions = np.full((len(candidate_rows), width), -1, dtype=np.int16)
    for row, values in enumerate(candidate_rows):
        for column, molecule in enumerate(values):
            if molecule >= 0:
                ids[row, column] = molecule
                positions[row, column] = column
    targets = [mol_identity[row[0]] for row in candidate_rows]
    positive = np.zeros_like(ids, dtype=np.bool_)
    for row in range(len(candidate_rows)):
        valid = ids[row] >= 0
        positive[row, valid] = np.asarray(
            [mol_identity[int(molecule)] == targets[row] for molecule in ids[row, valid]], dtype=np.bool_
        )
    metadata = {
        "candidate_indices": ids,
        "source_positions": positions,
        "positive_mask": positive,
        "query_target_rows": np.asarray(target_rows, dtype=np.int32),
        "raw_query_indices": np.arange(len(target_rows), dtype=np.int32),
        "target_identity_2d": targets,
        "mol_identity_2d": mol_identity,
    }
    return TrainingCandidateIndex(metadata, {"sha256": METADATA_SHA}, pool_cache_size=2)


def large_fixture() -> tuple[TrainingCandidateIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    identities = [key(index) for index in range(42)]
    identities[0] = "A" * 14
    identities[1] = identities[0]
    identities[2] = "B" * 14
    identities[3] = identities[2]
    row_a = [*range(40), -1, -1]
    row_b = [2, 3, *range(4, 42), -1, -1]
    index = make_index([row_a, row_a, row_b, row_b], [0, 0, 1, 1], identities)
    scores = np.full((4, 42), np.nan, dtype=np.float32)
    scores[0, :40] = np.linspace(-2.0, 2.0, 40)
    scores[0, 2:4] = [3.0, 1.0]
    scores[0, 4] = 5.0
    scores[0, 5] = 4.0
    scores[1, :40] = scores[0, :40]
    scores[1, 4] = -5.0
    scores[1, 5] = 6.0
    scores[2, :40] = np.linspace(2.0, -2.0, 40)
    scores[2, 0:2] = [4.0, 3.0]
    scores[3, :40] = scores[2, :40]
    scores[3, 10] = 7.0
    mask = np.zeros((4, 42), dtype=np.bool_)
    mask[:, :40] = True
    return index, scores, mask, np.arange(4, dtype=np.int32), np.asarray([0, 0, 1, 1], dtype=np.int32)


def build_fixture(**overrides):
    index, scores, mask, raw_queries, target_rows = large_fixture()
    options = {
        "index": index,
        "scores": scores,
        "prediction_mask": mask,
        "raw_query_indices": raw_queries,
        "query_target_rows": target_rows,
        "score_scale": 2.0,
        "source_epoch": 5,
        "applicable_epoch_start": 6,
        "applicable_epoch_end": 10,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "metadata_sha256": METADATA_SHA,
        **overrides,
    }
    return build_model_score_pool(**options), options


def reference_row(index: TrainingCandidateIndex, scores: np.ndarray, query: int, scale: float):
    metadata = index.metadata
    row = int(metadata["query_target_rows"][query])
    identities = metadata["mol_identity_2d"]
    target = metadata["target_identity_2d"][row]
    valid_columns = np.flatnonzero(metadata["candidate_indices"][row] >= 0)
    grouped = {}
    for column in valid_columns:
        molecule = int(metadata["candidate_indices"][row, column])
        identity = identities[molecule]
        if identity != target:
            grouped.setdefault(identity, []).append((molecule, int(metadata["source_positions"][row, column]), float(scores[query, column])))
    groups = []
    for identity in sorted(grouped):
        entries = grouped[identity]
        scaled = np.asarray([np.float32(entry[2]) for entry in entries], dtype=np.float64) * scale
        maximum = np.max(scaled)
        aggregate = float(maximum + math.log(float(np.mean(np.exp(scaled - maximum), dtype=np.float64))))
        groups.append((identity, aggregate, entries))
    ranked = sorted(range(len(groups)), key=lambda group: (-groups[group][1], groups[group][0]))
    return groups, ranked


def reference_sample_for_query(index, scores, query, *, seed, epoch, negative_count, top_pool_size, hard_count, scale):
    groups, ranked = reference_row(index, scores, query, scale)
    available = len(groups)
    target_count = min(negative_count, available)
    if target_count == 0:
        return (), (), ()
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, query]))
    ranked_top = np.asarray(ranked[:min(top_pool_size, available)], dtype=np.int64)
    hard_take = min(hard_count, target_count, len(ranked_top))
    selected = np.asarray(rng.choice(ranked_top, size=hard_take, replace=False), dtype=np.int64)
    selected_mask = np.zeros(available, dtype=np.bool_)
    selected_mask[selected] = True
    remaining = np.flatnonzero(~selected_mask)
    fill_count = target_count - len(selected)
    if fill_count:
        selected = np.concatenate((selected, rng.choice(remaining, size=fill_count, replace=False)))
    selected = np.asarray(rng.permutation(selected), dtype=np.int64)
    molecules, positions, identities = [], [], []
    for group_index in selected.tolist():
        identity, _, entries = groups[int(group_index)]
        entry = int(rng.integers(len(entries)))
        molecules.append(entries[entry][0])
        positions.append(entries[entry][1])
        identities.append(identity)
    return tuple(molecules), tuple(positions), tuple(identities)


def _spawn_pool_worker(pool, connection):
    result = pool.sample(
        0, negative_count=pool.negative_count, seed=13,
        epoch=pool.applicable_epoch_start, pool_version=pool.pool_version,
    )
    connection.send({
        "pool_version": pool.pool_version,
        "state": pool.receipt["state"],
        "aggregates_readonly": not pool.query_aggregates.flags.writeable,
        "sample_size": len(result.molecule_indices),
    })
    connection.close()


def test_alias_aggregation_tie_break_and_independent_reference_match():
    pool, options = build_fixture()
    groups, ranked = reference_row(options["index"], options["scores"], 0, options["score_scale"])
    row = pool.row(0)
    assert row.ranked_group_indices == tuple(ranked)
    assert row.ranked_identities == tuple(groups[index][0] for index in ranked)
    alias = next(group for group in row.groups if group.identity_2d == "B" * 14)
    assert alias.entry_count == 2
    expected = next(group[1] for group in groups if group[0] == "B" * 14)
    assert alias.aggregate_log_mean_exp == pytest.approx(expected)
    expected_sample = reference_sample_for_query(
        options["index"], options["scores"], 0, seed=19, epoch=6,
        negative_count=16, top_pool_size=32, hard_count=8, scale=2.0,
    )
    actual = pool.sample(0, negative_count=16, seed=19, epoch=6, pool_version=pool.pool_version)
    assert tuple(actual.molecule_indices.tolist()) == expected_sample[0]
    assert tuple(actual.source_positions.tolist()) == expected_sample[1]
    assert actual.identity_2d == expected_sample[2]


def test_same_target_rows_use_their_own_spectrum_scores():
    pool, _ = build_fixture()
    assert pool.row(0).target_row == pool.row(1).target_row == 0
    assert pool.row(0).ranked_identities != pool.row(1).ranked_identities
    first = pool.sample(0, negative_count=16, seed=4, epoch=6, pool_version=pool.pool_version)
    second = pool.sample(1, negative_count=16, seed=4, epoch=6, pool_version=pool.pool_version)
    assert first.identity_2d != second.identity_2d


def test_empty_and_small_negative_pools_keep_queries_without_forcing():
    identities = ["A" * 14, "A" * 14, "B" * 14, "C" * 14]
    index = make_index([[0, 1], [0, 1, 2, 3]], [0, 1], identities)
    scores = np.asarray([[1.0, 0.5, np.nan, np.nan], [0.0, 0.0, 1.0, -1.0]], dtype=np.float32)
    mask = np.asarray([[True, True, False, False], [True, True, True, True]], dtype=np.bool_)
    pool = build_model_score_pool(
        index, scores, mask, np.arange(2, dtype=np.int32), np.asarray([0, 1], dtype=np.int32),
        score_scale=1.0, source_epoch=0, applicable_epoch_start=1, applicable_epoch_end=1,
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
    )
    empty = pool.sample(0, negative_count=16, seed=2, epoch=1, pool_version=pool.pool_version)
    small = pool.sample(1, negative_count=16, seed=2, epoch=1, pool_version=pool.pool_version)
    assert len(empty.molecule_indices) == 0
    assert len(small.molecule_indices) == 2
    assert set(small.identity_2d) == {"B" * 14, "C" * 14}


def test_full_pool_includes_unselected_top32_and_alias_source_choices():
    pool, _ = build_fixture()
    row = pool.row(0)
    seen = set()
    alias_positions = set()
    for seed in range(300):
        result = pool.sample(0, negative_count=16, seed=seed, epoch=6, pool_version=pool.pool_version)
        seen.update(result.identity_2d)
        alias_positions.update(
            int(position) for identity, position in zip(result.identity_2d, result.source_positions.tolist(), strict=True)
            if identity == "B" * 14
        )
        assert len(result.identity_2d) == len(set(result.identity_2d))
    assert any(identity not in row.ranked_identities[:32] for identity in seen)
    assert alias_positions == {2, 3}


def test_sampling_is_deterministic_and_does_not_mutate_global_numpy_rng():
    pool, _ = build_fixture()
    np.random.seed(71)
    before = np.random.get_state()
    first = pool.sample(0, negative_count=16, seed=42, epoch=6, pool_version=pool.pool_version)
    after = np.random.get_state()
    second = pool.sample(0, negative_count=16, seed=42, epoch=6, pool_version=pool.pool_version)
    assert all(np.array_equal(left, right) for left, right in zip(before, after, strict=True))
    assert np.array_equal(first.molecule_indices, second.molecule_indices)
    assert np.array_equal(first.source_positions, second.source_positions)
    assert first.identity_2d == second.identity_2d


def test_pool_and_sample_outputs_are_immutable_and_receipt_is_bound():
    pool, _ = build_fixture()
    assert pool.receipt["pool_version"] == pool.pool_version
    assert pool.receipt["source_epoch"] == 5
    assert pool.receipt["artifact_kind"] == "static_score_pool_construction"
    assert pool.receipt["forward_source_verified"] is False
    assert pool.receipt["checkpoint_sha256_binding_only"] is True
    with pytest.raises(TypeError):
        pool.receipt["state"] = "changed"
    result = pool.sample(0, negative_count=16, seed=3, epoch=6, pool_version=pool.pool_version)
    assert not result.molecule_indices.flags.writeable
    assert not result.source_positions.flags.writeable
    with pytest.raises(ValueError):
        result.molecule_indices[0] = 0


@pytest.mark.parametrize("change", [
    "raw_query_indices", "target_rows", "score_shape", "valid_mask", "valid_nan", "padding_value", "padding_mask",
    "metadata_sha", "checkpoint_sha", "bad_identity",
])
def test_incomplete_or_mismatched_score_bindings_are_rejected(change):
    pool, options = build_fixture()
    del pool
    changed = copy.deepcopy(options)
    if change == "raw_query_indices":
        changed["raw_query_indices"] = changed["raw_query_indices"][::-1]
    elif change == "target_rows":
        changed["query_target_rows"] = changed["query_target_rows"].copy()
        changed["query_target_rows"][1] = 1
    elif change == "score_shape":
        changed["scores"] = changed["scores"][:-1]
    elif change == "valid_mask":
        changed["prediction_mask"] = changed["prediction_mask"].copy()
        changed["prediction_mask"][0, 10] = False
    elif change == "valid_nan":
        changed["scores"] = changed["scores"].copy()
        changed["scores"][0, 10] = np.nan
    elif change == "padding_value":
        changed["scores"] = changed["scores"].copy()
        changed["scores"][0, 40] = 0.0
    elif change == "padding_mask":
        changed["prediction_mask"] = changed["prediction_mask"].copy()
        changed["prediction_mask"][0, 40] = True
    elif change == "metadata_sha":
        changed["metadata_sha256"] = "e" * 64
    elif change == "checkpoint_sha":
        changed["checkpoint_sha256"] = "not-a-sha"
    else:
        metadata = copy.deepcopy(changed["index"].metadata)
        metadata["mol_identity_2d"] = list(metadata["mol_identity_2d"])
        metadata["mol_identity_2d"][4] = "bad"
        changed["index"] = TrainingCandidateIndex(metadata, {"sha256": METADATA_SHA}, pool_cache_size=2)
    with pytest.raises(ValueError):
        build_model_score_pool(**changed)


def test_stale_pool_version_epoch_and_budget_are_rejected():
    pool, _ = build_fixture()
    with pytest.raises(ValueError, match="pool version"):
        pool.sample(0, negative_count=16, seed=1, epoch=6, pool_version="0" * 64)
    with pytest.raises(ValueError, match="validity interval"):
        pool.sample(0, negative_count=16, seed=1, epoch=11, pool_version=pool.pool_version)
    with pytest.raises(ValueError, match="budget"):
        pool.sample(0, negative_count=17, seed=1, epoch=6, pool_version=pool.pool_version)


def test_epoch_binding_requires_completed_source_before_explicit_future_interval():
    pool, _ = build_fixture()
    for epoch in range(6, 11):
        result = pool.sample(0, negative_count=16, seed=1, epoch=epoch, pool_version=pool.pool_version)
        assert len(result.identity_2d) == 16
    for epoch in (5, 11):
        with pytest.raises(ValueError, match="validity interval"):
            pool.sample(0, negative_count=16, seed=1, epoch=epoch, pool_version=pool.pool_version)


def test_epoch_interval_must_be_explicit_and_source_epoch_may_be_zero():
    _, options = build_fixture()
    missing = dict(options)
    missing.pop("applicable_epoch_start")
    missing.pop("applicable_epoch_end")
    with pytest.raises(ValueError, match="must be explicit"):
        build_model_score_pool(**missing)

    index = make_index([[0, 1, 2]], [0], ["A" * 14, "A" * 14, "B" * 14])
    scores = np.asarray([[1.0, 0.5, -1.0]], dtype=np.float32)
    mask = np.ones_like(scores, dtype=np.bool_)
    pool = build_model_score_pool(
        index, scores, mask, np.asarray([0], dtype=np.int32), np.asarray([0], dtype=np.int32),
        score_scale=1.0, source_epoch=0, applicable_epoch_start=1, applicable_epoch_end=2,
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
    )
    assert pool.source_epoch == 0


@pytest.mark.parametrize("dtype", [np.float16, np.float64])
def test_non_float32_scores_are_rejected_without_coercion(dtype):
    _, options = build_fixture()
    changed = dict(options)
    changed["scores"] = np.asarray(options["scores"], dtype=dtype)
    with pytest.raises(ValueError, match="exactly NumPy float32"):
        build_model_score_pool(**changed)


@pytest.mark.parametrize("field", ["negative_count", "top_pool_size"])
def test_negative_identity_budget_is_bounded_at_255(field):
    index, scores, mask, raw_queries, target_rows = large_fixture()
    options = {
        "index": index,
        "scores": scores,
        "prediction_mask": mask,
        "raw_query_indices": raw_queries,
        "query_target_rows": target_rows,
        "score_scale": 2.0,
        "source_epoch": 5,
        "applicable_epoch_start": 6,
        "applicable_epoch_end": 10,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "metadata_sha256": METADATA_SHA,
        field: 256,
    }
    with pytest.raises(ValueError, match="255-identity"):
        build_model_score_pool(**options)


def test_source_positions_are_checked_after_safe_signed_cast():
    index = make_index([[0, 1, 2]], [0], ["A" * 14, "A" * 14, "B" * 14])
    scores = np.asarray([[1.0, 0.5, -1.0]], dtype=np.float32)
    mask = np.ones_like(scores, dtype=np.bool_)
    raw_queries = np.asarray([0], dtype=np.int32)
    target_rows = np.asarray([0], dtype=np.int32)
    metadata = copy.deepcopy(index.metadata)
    metadata["source_positions"] = np.asarray([[0, 2, 1]], dtype=np.uint8)
    # A true descending position must fail after conversion to signed int64;
    # unsigned subtraction could otherwise wrap the -1 difference.
    changed_index = TrainingCandidateIndex(metadata, {"sha256": METADATA_SHA}, pool_cache_size=2)
    with pytest.raises(ValueError, match="source positions"):
        build_model_score_pool(
            changed_index, scores, mask, raw_queries, target_rows,
            score_scale=2.0, source_epoch=5, applicable_epoch_start=6, applicable_epoch_end=10,
            checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
        )


def test_shared_layout_is_compact_and_query_rows_remain_query_specific():
    pool, _ = build_fixture()
    # The two queries sharing target row zero share layout/member storage but
    # keep distinct aggregate/ranking arrays for their different spectra.
    assert pool.query_group_offsets[1] - pool.query_group_offsets[0] == 37
    assert pool.query_group_offsets[2] - pool.query_group_offsets[1] == 37
    assert pool.query_group_offsets[3] - pool.query_group_offsets[2] == 37
    assert pool.target_group_offsets[3] - pool.target_group_offsets[2] == 38
    assert not np.array_equal(
        pool.query_aggregates[pool.query_group_offsets[0]:pool.query_group_offsets[1]],
        pool.query_aggregates[pool.query_group_offsets[1]:pool.query_group_offsets[2]],
    )
    assert pool.receipt["compact_storage_bytes"] > 0
    assert pool.receipt["storage_measurement"].startswith("compact NumPy")


def _shared_target_fixture(query_count: int):
    identities = ["A" * 14, "A" * 14, "B" * 14, "B" * 14, "C" * 14, "D" * 14]
    target_rows = np.arange(query_count, dtype=np.int32) % 2
    index = make_index([[0, 1, 2, 4], [2, 3, 0, 5]], target_rows.tolist(), identities)
    scores = np.full((query_count, 4), np.nan, dtype=np.float32)
    for query, row in enumerate(target_rows.tolist()):
        scores[query] = np.asarray(
            [0.25 + query, 0.5 - row, 2.0 - query * 0.01, -1.0 + row], dtype=np.float32
        )
    mask = np.ones_like(scores, dtype=np.bool_)
    return index, scores, mask, target_rows


def test_shared_layout_size_is_independent_of_query_count_and_binding_grows():
    small_index, small_scores, small_mask, small_rows = _shared_target_fixture(6)
    large_index, large_scores, large_mask, large_rows = _shared_target_fixture(18)
    small = build_model_score_pool(
        small_index, small_scores, small_mask, np.arange(6, dtype=np.int32), small_rows,
        score_scale=1.0, source_epoch=0, applicable_epoch_start=1, applicable_epoch_end=2,
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
    )
    large = build_model_score_pool(
        large_index, large_scores, large_mask, np.arange(18, dtype=np.int32), large_rows,
        score_scale=1.0, source_epoch=0, applicable_epoch_start=1, applicable_epoch_end=2,
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
    )
    np.testing.assert_array_equal(small.target_group_offsets, large.target_group_offsets)
    np.testing.assert_array_equal(small.group_identity_ids, large.group_identity_ids)
    np.testing.assert_array_equal(small.group_member_offsets, large.group_member_offsets)
    np.testing.assert_array_equal(small.member_columns, large.member_columns)
    assert len(large.raw_query_indices) == 3 * len(small.raw_query_indices)
    assert len(large.query_group_offsets) == len(large.raw_query_indices) + 1
    assert large.receipt["query_numpy_bytes"] > small.receipt["query_numpy_bytes"]
    assert large.row(7).raw_query_index == 7
    assert large.row(7).target_row == int(large_rows[7])


def test_query_chunk_boundary_1023_1024_matches_independent_reference_sorting():
    index, scores, mask, _ = _shared_target_fixture(1025)
    all_zero = np.zeros(1025, dtype=np.int32)
    index = make_index([[0, 1, 2, 4], [2, 3, 0, 5]], all_zero.tolist(), index.metadata["mol_identity_2d"])
    pool = build_model_score_pool(
        index, scores, mask, np.arange(1025, dtype=np.int32), all_zero,
        score_scale=1.0, source_epoch=0, applicable_epoch_start=1, applicable_epoch_end=2,
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
    )
    for query in (1023, 1024):
        groups, ranked = reference_row(index, scores, query, 1.0)
        row = pool.row(query)
        assert row.ranked_group_indices == tuple(ranked)
        assert row.ranked_identities == tuple(groups[group][0] for group in ranked)


def test_exact_ties_use_canonical_identity_order_independent_of_source_order():
    identities = ["A" * 14, "A" * 14, "B" * 14, "C" * 14, "D" * 14]
    index = make_index([[0, 3, 2, 4]], [0], identities)
    scores = np.asarray([[0.0, 5.0, 5.0, 5.0]], dtype=np.float32)
    mask = np.ones_like(scores, dtype=np.bool_)
    pool = build_model_score_pool(
        index, scores, mask, np.asarray([0], dtype=np.int32), np.asarray([0], dtype=np.int32),
        score_scale=1.0, source_epoch=0, applicable_epoch_start=1, applicable_epoch_end=1,
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
    )
    assert pool.row(0).ranked_identities == ("B" * 14, "C" * 14, "D" * 14)


def test_large_scale_alias_logmeanexp_matches_independent_stable_reference():
    identities = ["A" * 14, "A" * 14, "B" * 14, "B" * 14]
    index = make_index([[0, 1, 2, 3]], [0], identities)
    scores = np.asarray([[0.0, 0.0, 100.0, 99.0]], dtype=np.float32)
    mask = np.ones_like(scores, dtype=np.bool_)
    pool = build_model_score_pool(
        index, scores, mask, np.asarray([0], dtype=np.int32), np.asarray([0], dtype=np.int32),
        score_scale=1000.0, source_epoch=0, applicable_epoch_start=1, applicable_epoch_end=1,
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=METADATA_SHA,
    )
    expected = 100.0 * 1000.0 + math.log((math.exp(0.0) + math.exp(-1000.0)) / 2.0)
    actual = next(group.aggregate_log_mean_exp for group in pool.row(0).groups if group.identity_2d == "B" * 14)
    assert actual == pytest.approx(expected)


def test_pool_roundtrips_through_real_spawn_and_keeps_readonly_binding():
    pool, _ = build_fixture()
    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe()
    process = context.Process(target=_spawn_pool_worker, args=(pool, child_connection))
    result = None
    try:
        process.start()
        child_connection.close()
        assert parent_connection.poll(10), "spawn worker did not return within 10 seconds"
        result = parent_connection.recv()
    finally:
        child_connection.close()
        parent_connection.close()
        if process.pid is not None:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
    assert process.exitcode == 0
    assert result == {
        "pool_version": pool.pool_version,
        "state": "complete",
        "aggregates_readonly": True,
        "sample_size": 16,
    }
