"""Synthetic checks for the bounded A33 train graph-tail diagnostic."""

import numpy as np

from analysis.a33_train_graph_tail import analyze_tail, static_attention_bias_estimate, summarize_node_ptr
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def _metadata():
    key_a, key_b, key_c = "A" * 14, "B" * 14, "C" * 14
    candidate_indices = np.full((3, 4), -1, dtype=np.int32)
    candidate_indices[0] = [0, 1, 2, 4]
    candidate_indices[1] = [1, 2, 4, -1]
    candidate_indices[2] = [2, 3, 4, -1]
    source_positions = np.where(candidate_indices >= 0, np.arange(4, dtype=np.int16), -1).astype(np.int16)
    positive_mask = np.zeros((3, 4), dtype=np.bool_)
    positive_mask[0, 0] = True
    positive_mask[1, 0] = True
    positive_mask[2, 0] = True
    return {
        "split": "train",
        "candidate_type": "mass",
        "forcing": False,
        "mol_smiles": ["m0", "m1", "m2", "m3", "m4"],
        "mol_identity_2d": [key_a, key_b, key_c, "D" * 14, "E" * 14],
        "target_identity_2d": [key_a, key_b, key_c],
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "query_target_rows": np.asarray([0, 1, 0, 2], dtype=np.int32),
        "raw_query_indices": np.asarray([10, 11, 12, 13], dtype=np.int32),
    }


def test_node_ptr_tail_uses_strict_threshold_and_candidate_index():
    summary = summarize_node_ptr(np.asarray([0, 2, 130, 260, 261], dtype=np.int64), thresholds=(128, 256))
    assert summary["node_count"]["min"] == 1
    assert summary["node_count"]["max"] == 130
    assert summary["node_count"]["max_index_0based"] == 2
    assert summary["thresholds"]["128"]["indices_0based"] == [2]
    assert summary["thresholds"]["256"]["indices_0based"] == []


def test_tail_mapping_marks_negative_identity_and_preserves_raw_query_ids():
    metadata = _metadata()
    index = TrainingCandidateIndex(metadata, {}, pool_cache_size=8)
    node_ptr = np.asarray([0, 1, 2, 3, 4, 134], dtype=np.int64)
    report = analyze_tail(metadata, node_ptr, sampler=index, epochs=1, seed=42, negative_count=3)
    assert report["candidate_count"] == 1
    record = report["records"][0]
    assert record["candidate_index"] == 4
    assert record["target_rows"] == [0, 1, 2]
    assert record["raw_query_indices"] == [10, 11, 12, 13]
    assert record["positive_occurrences"] == 0
    assert all(row["candidate_identity_is_eligible_negative"] for row in record["row_details"])
    assert all(row["identity_filter_status"] == "eligible_negative_2d_identity" for row in record["row_details"])
    assert record["sampling_exposure"]["graph_sampled_raw_queries"] == [10, 11, 12, 13]


def test_static_attention_estimate_is_explicitly_not_a_measured_peak():
    estimate = static_attention_bias_estimate(391, batch_size=2048, heads=8)
    assert estimate["bias_shape"] == [2048, 392, 392, 8]
    assert estimate["one_bias_allocation_gib"] == 9.37890625
    assert estimate["bias_flat_plus_permuted_contiguous_gib"] == 18.7578125
    assert estimate["is_static_shape_estimate"] is True
    assert estimate["not_measured_peak"] is True
