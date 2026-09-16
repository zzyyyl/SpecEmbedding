from __future__ import annotations

import json

import numpy as np
import pytest

from SpecEmbedding.utils.moe_routeability import (
    EXPECTED_CONDITIONS,
    EXPECTED_DATASET_MANIFEST_SHA256,
    EXPECTED_VAL_GRAPH_AUDIT_SHA256,
    EXPECTED_VAL_GRAPH_MANIFEST_SHA256,
    EXPECTED_VAL_METADATA_SHA256,
    EXPECTED_VAL_SCORE_SHA256,
    DiagnosticInputError,
    SplitRows,
    _condition_center,
    _load_validation_metadata,
    _load_validation_scores,
    _prepare_output,
    _profile,
    _record,
    _save_outputs,
    identity_margins,
    run_routeability_core,
    spearman,
)


def _rows(count: int, *, raw: np.ndarray | None = None) -> SplitRows:
    if raw is None:
        raw = np.arange(count, dtype=np.int64)
    identities = np.asarray(["A", "A", "B", "C"][:count], dtype="U8")
    conditions = np.asarray(["ce_known|adduct_H", "ce_known|adduct_H", "ce_missing|adduct_H", "ce_missing|adduct_H"][:count], dtype="U32")
    return SplitRows(raw, identities, conditions, tuple({"raw_query_index": int(i)} for i in raw))


def _fixture(count: int = 4):
    z = np.asarray([[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99]], dtype=np.float32)[:count]
    scores = np.asarray([
        [0.8, 0.8, 0.1, 0.0],
        [0.7, 0.7, 0.2, 0.0],
        [0.6, 0.1, 0.6, 0.0],
        [0.5, 0.2, 0.5, 0.0],
    ], dtype=np.float32)[:count]
    positives = np.asarray([
        [True, True, False, False],
        [True, True, False, False],
        [False, False, True, True],
        [False, False, True, True],
    ], dtype=bool)[:count]
    valid = np.ones_like(positives)
    return z, scores, positives, valid


def test_identity_margin_merges_aliases_and_marks_missing_rows() -> None:
    scores = np.asarray([[0.2, 0.8, 0.4, 0.8], [0.4, 0.3, 0.2, 0.1], [0.8, 0.7, 0.6, 0.5]], dtype=np.float32)
    positives = np.asarray([[True, True, False, False], [False, False, False, False], [True, True, True, True]])
    valid = np.ones_like(positives)
    margins, target_missing, negative_missing = identity_margins(scores, positives, valid)
    assert margins[0] == pytest.approx(0.0)
    assert np.isnan(margins[1]) and target_missing[1]
    assert np.isnan(margins[2]) and negative_missing[2]


def test_identity_margin_tie_and_padding_are_bound() -> None:
    scores = np.asarray([[0.5, 0.4, 0.2, np.nan]], dtype=np.float32)
    positives = np.asarray([[True, False, False, False]])
    valid = np.asarray([[True, True, True, False]])
    margins, target_missing, negative_missing = identity_margins(scores, positives, valid)
    assert margins[0] == pytest.approx(0.1)
    assert not target_missing[0] and not negative_missing[0]
    tie_scores = np.asarray([[0.5, 0.5, 0.2, np.nan]], dtype=np.float32)
    tie_margin, _, _ = identity_margins(tie_scores, positives, valid)
    assert tie_margin[0] == pytest.approx(0.0)
    with pytest.raises(DiagnosticInputError):
        identity_margins(np.nan_to_num(scores, nan=0), positives, valid)


def test_spearman_rejects_constant_profiles() -> None:
    assert spearman([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]) is None
    assert spearman([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)


def test_identity_weighted_condition_centering_uses_frequency_inverse() -> None:
    margins = np.asarray([0.0, 10.0, 2.0], dtype=np.float64)
    conditions = np.asarray(["g", "g", "g"], dtype="U1")
    weights = np.asarray([0.5, 0.5, 1.0], dtype=np.float64)
    centered, means = _condition_center(margins, conditions, weights)
    assert means["g"] == pytest.approx(3.5)
    np.testing.assert_allclose(centered, np.asarray([-3.5, 6.5, -1.5]))
    profile = _profile(centered, np.asarray([0, 0, 1]), weights)
    assert profile["profile"][0] == pytest.approx(1.5)
    assert profile["profile"][1] == pytest.approx(-1.5)


def test_fixed_core_is_reproducible_and_handles_multi_positive_rows() -> None:
    train_z, train_scores, train_positive, train_valid = _fixture()
    val_z, val_scores, val_positive, val_valid = _fixture()
    train = _rows(4)
    val = _rows(4)
    first, arrays_first = run_routeability_core(
        train_z, val_z, train, val, train_scores, train_positive, train_valid,
        val_scores, val_positive, val_valid,
    )
    second, arrays_second = run_routeability_core(
        train_z, val_z, train, val, train_scores, train_positive, train_valid,
        val_scores, val_positive, val_valid,
    )
    np.testing.assert_array_equal(arrays_first["centers"], arrays_second["centers"])
    np.testing.assert_array_equal(arrays_first["route"], arrays_second["route"])
    assert first["algorithm"]["k"] == 4
    assert first["test_used"] is False


def test_core_rejects_wrong_or_missing_query_order() -> None:
    train_z, train_scores, train_positive, train_valid = _fixture()
    bad = _rows(4, raw=np.asarray([0, 1, 3, 4], dtype=np.int64))
    with pytest.raises(DiagnosticInputError):
        run_routeability_core(
            train_z, train_z, bad, _rows(4), train_scores, train_positive, train_valid,
            train_scores, train_positive, train_valid,
        )


def test_output_directory_is_exclusive(tmp_path) -> None:
    output = tmp_path / "routeability"
    output.mkdir()
    with pytest.raises(DiagnosticInputError):
        _prepare_output(output)


def test_fixed_condition_partition_and_output_receipt_are_end_to_end_bound(tmp_path) -> None:
    assert EXPECTED_CONDITIONS == {
        "ce_known|adduct_[M+H]+", "ce_missing|adduct_[M+H]+",
        "ce_known|adduct_[M+Na]+", "ce_missing|adduct_[M+Na]+",
    }
    z, scores, positives, valid = _fixture()
    rows = _rows(4)
    report, arrays = run_routeability_core(z, z, rows, rows, scores, positives, valid, scores, positives, valid)
    input_path = tmp_path / "input.json"
    source_path = tmp_path / "source.py"
    input_path.write_text("input\n", encoding="utf-8")
    source_path.write_text("source\n", encoding="utf-8")
    output = tmp_path / "output"
    _prepare_output(output)
    _save_outputs(
        output, report, arrays,
        {"input": _record(input_path)}, {"source": _record(source_path)}, 0.0,
    )
    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert set(receipt["output_records"]) == {"centers.npy", "per_query.npz", "per_query.csv", "report.json"}
    for record in receipt["output_records"].values():
        assert record["bytes"] > 0 and len(record["sha256"]) == 64
    assert "receipt.json" not in receipt["output_records"]


def test_output_write_rejects_changed_input_before_creating_artifacts(tmp_path) -> None:
    z, scores, positives, valid = _fixture()
    rows = _rows(4)
    report, arrays = run_routeability_core(z, z, rows, rows, scores, positives, valid, scores, positives, valid)
    input_path = tmp_path / "input.json"
    source_path = tmp_path / "source.py"
    input_path.write_text("before\n", encoding="utf-8")
    source_path.write_text("source\n", encoding="utf-8")
    input_record = _record(input_path)
    input_path.write_text("tampered\n", encoding="utf-8")
    output = tmp_path / "output"
    _prepare_output(output)
    with pytest.raises(DiagnosticInputError):
        _save_outputs(output, report, arrays, {"input": input_record}, {"source": _record(source_path)}, 0.0)
    assert not (output / "centers.npy").exists()


def test_validation_artifacts_bind_by_sha_and_allow_path_migration(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    count, width = 19423, 256
    raw = np.arange(count, dtype=np.int64)
    candidate_indices = np.full((count, width), -1, dtype=np.int64)
    source_positions = np.full((count, width), -1, dtype=np.int64)
    positive_mask = np.zeros((count, width), dtype=bool)
    candidate_indices[:, 0] = 0
    source_positions[:, 0] = 0
    positive_mask[:, 0] = True
    metadata = {
        "schema_version": 1,
        "dataset_manifest_sha256": EXPECTED_DATASET_MANIFEST_SHA256,
        "raw_query_indices": raw,
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "mol_identity_2d": ["A"],
        "source_query_count": 19429,
        "excluded_query_indices": [7686, 7687, 7688, 8464, 8465, 8466],
    }
    score_payload = {
        "schema_version": 1,
        "scores": np.zeros((count, width), dtype=np.float32),
        "raw_query_indices": raw,
        "protocol": "v1.5 train/val only",
        "validation_graph_cache": {
            "manifest_sha256": EXPECTED_VAL_GRAPH_MANIFEST_SHA256,
            "audit_sha256": EXPECTED_VAL_GRAPH_AUDIT_SHA256,
        },
    }
    original_metadata_sha = EXPECTED_VAL_METADATA_SHA256
    original_score_sha = EXPECTED_VAL_SCORE_SHA256
    migrated = tmp_path / "moved" / "validation_artifacts"
    migrated.mkdir(parents=True)
    metadata_path = migrated / "mass_val_topk256.pt"
    score_path = migrated / "stage2_epoch022.pt"
    torch.save(metadata, metadata_path)
    torch.save(score_payload, score_path)
    metadata_sha = _record(metadata_path)["sha256"]
    score_sha = _record(score_path)["sha256"]
    monkeypatch.setattr("SpecEmbedding.utils.moe_routeability.EXPECTED_VAL_METADATA_SHA256", metadata_sha)
    monkeypatch.setattr("SpecEmbedding.utils.moe_routeability.EXPECTED_VAL_SCORE_SHA256", score_sha)
    loaded_metadata, _ = _load_validation_metadata(metadata_path, raw, np.full(count, "A", dtype="U1"))
    loaded_scores, _ = _load_validation_scores(score_path, raw, loaded_metadata["candidate_indices"] >= 0)
    assert loaded_metadata["candidate_indices"].shape == (count, width)
    assert loaded_scores.shape == (count, width)
    assert np.isnan(loaded_scores[:, 1:]).all()

    tampered = migrated / "tampered.pt"
    tampered.write_bytes(score_path.read_bytes() + b"tampered")
    monkeypatch.setattr("SpecEmbedding.utils.moe_routeability.EXPECTED_VAL_SCORE_SHA256", score_sha)
    with pytest.raises(DiagnosticInputError):
        _load_validation_scores(tampered, raw, loaded_metadata["candidate_indices"] >= 0)
    assert original_metadata_sha != metadata_sha or original_score_sha != score_sha
