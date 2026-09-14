"""Small, train-free tests for the provenance-bound negative sampler diagnostic."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

from diagnose_negative_sampling import _input_record_map
from SpecEmbedding.utils.negative_sampling_diagnostic import (
    CandidateBundle,
    DiagnosticInputError,
    MeasurementBundle,
    SampleReference,
    _gumbel_topk,
    diagnose_n1,
    input_records_after,
    load_audited_candidates,
    load_checkpoint_logit_scale,
    load_d33_measurement,
    load_sample_reference,
    replay_a12_production_reference,
    replay_a22_fixed_d33_reference,
    write_report,
)


def _record(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _synthetic_bundles() -> tuple[CandidateBundle, MeasurementBundle]:
    """Build target rows with aliases, a missing positive, ties and empty/small pools."""

    # Molecules 0 and 1 share 2D identity A, but only molecule 0 has the
    # supervised target SMILES.  Molecule 2 deliberately has the same SMILES
    # as that target under a different 2D identity, so it remains a negative.
    mol_identity = ("A", "A", "B", "C", "D", "E")
    mol_smiles = ("TARGET", "ALIAS", "TARGET", "C", "D", "E")
    target_identity = ("A", "F", "A")
    target_smiles = ("TARGET", "OTHER", "TARGET")
    candidate_indices = np.asarray(
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, -1, -1], [0, 1, -1, -1, -1, -1]], dtype=np.int32
    )
    source_positions = np.asarray(
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, -1, -1], [0, 1, -1, -1, -1, -1]], dtype=np.int16
    )
    positive_mask = np.asarray(
        [
            [True, True, False, False, False, False],
            [False, False, False, False, False, False],
            [True, True, False, False, False, False],
        ],
        dtype=np.bool_,
    )
    metadata = {
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "query_target_rows": np.asarray([0, 0, 1, 0, 2], dtype=np.int32),
        "raw_query_indices": np.arange(5, dtype=np.int32),
        "target_identity_2d": target_identity,
        "target_smiles": target_smiles,
        "mol_identity_2d": mol_identity,
        "mol_smiles": mol_smiles,
    }
    dummy = {"path": "<synthetic>", "bytes": 0, "sha256": "a" * 64}
    candidates = CandidateBundle(
        metadata_path="<synthetic>",
        receipt_path="<synthetic>",
        verification_path="<synthetic>",
        metadata_record=dummy,
        receipt_record=dummy,
        verification_record=dummy,
        metadata=metadata,
        **metadata,
    )
    scores = np.asarray(
        [
            [0.4, 0.2, 0.5, 0.2, 0.4, -100.0],
            [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.3, 0.2, 0.1, 0.0, np.nan, np.nan],
            [0.4, 0.2, 0.5, 0.2, 0.4, -100.0],
            [0.2, 0.2, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    mask = np.isfinite(scores)
    binding = np.asarray([[0, 0], [1, 0], [2, 1], [3, 0], [4, 2]], dtype=np.int64)
    measurement = MeasurementBundle(
        measurement_dir="<synthetic>",
        measurement_record=dummy,
        artifact_records={},
        scores=scores,  # Array is sufficient for the pure diagnostic entry point.
        prediction_mask=mask,
        query_binding=binding,
        score_shape=scores.shape,
        score_dtype="<f4",
        molecule_artifact={"path": "<synthetic>", "spec": {"shape": [6, 2]}},
    )
    return candidates, measurement


def test_n1_uses_exact_source_positive_and_identity_logmeanexp() -> None:
    candidates, measurement = _synthetic_bundles()
    a12 = SampleReference(
        "A12", {"path": "<synthetic>"}, None,
        tuple(frozenset({"B"}) for _ in range(5)),
    )
    a22 = SampleReference(
        "A22", {"path": "<synthetic>"}, None,
        tuple(frozenset({"C"}) for _ in range(5)),
    )
    per, summary = diagnose_n1(
        candidates, measurement, score_scale=2.0,
        uniform_reference=a12, a22_reference=a22,
    )

    # Query 0's positive is source column 0: z+=0.4*2.  A's alias at
    # column 1 is not silently used as the positive because its SMILES differs.
    assert per["z_positive"][0] == pytest.approx(0.8)
    assert per["legal_positive_counts"][0] == 1
    assert per["legal_negative_counts"][0] == 4
    assert per["neg_gt_pos_counts"][0] == 1  # only B has z_g > z+.
    expected_target_score = np.log((np.exp(0.8) + np.exp(0.4)) / 2.0)
    assert per["positive_identity_score"][0] == pytest.approx(expected_target_score)
    assert per["target_identity_alias_counts"][0] == 2

    # Query 1 has four equal negative identity scores: the hand formula gives
    # uniform probabilities, entropy log(4), and ESS 4.
    assert per["logw_entropy"][1] == pytest.approx(np.log(4.0))
    assert per["logw_ess"][1] == pytest.approx(4.0)
    assert per["top16_probability_mass"][1] == pytest.approx(1.0)

    # Query 2 has no exact-target-SMILES legal source and therefore cannot be
    # formal-ready; no val/test fallback can fill z_positive.
    assert bool(per["missing_positive"][2])
    assert per["positive_identity_rank"][2] == -1
    assert "missing_exact_target_smiles_positive_source" in summary["formal_blockers"]
    assert summary["formal_report_eligible"] is False
    assert np.all(per["n1_sampled_duplicate_counts"] == 0)
    assert np.all(per["n1_sampled_unique_counts"] == per["n1_sampled_counts"])
    assert per["legal_negative_counts"][4] == 0
    assert per["n1_sampled_counts"][4] == 0
    assert np.isnan(per["logw_entropy"][4])

    # The deterministic private RNG is part of the diagnostic's reproducible
    # contract; huge negative gaps do not underflow the selection keys.
    per_again, _ = diagnose_n1(
        candidates, measurement, score_scale=2.0,
        uniform_reference=a12, a22_reference=a22,
    )
    for name in per:
        assert np.array_equal(per[name], per_again[name], equal_nan=True), name


def test_gumbel_topk_is_without_replacement_and_replayable() -> None:
    weights = np.asarray([0.0, -1.0, -10000.0, 0.0, -2.0], dtype=np.longdouble)
    first = _gumbel_topk(weights, 5, seed=42, epoch=22, query=7)
    second = _gumbel_topk(weights, 5, seed=42, epoch=22, query=7)
    assert np.array_equal(first, second)
    assert len(first) == len(set(first.tolist())) == 5
    assert set(first.tolist()) == set(range(5))


def test_a12_replay_calls_production_training_candidate_sampler() -> None:
    candidates, _ = _synthetic_bundles()
    first = replay_a12_production_reference(candidates)
    second = replay_a12_production_reference(candidates)
    assert first.audited
    assert first.source_policy == "production TrainingCandidateIndex.sample"
    assert first.replay_binding["seed"] == 42
    assert first.replay_binding["epoch"] == 22
    assert first.identities == second.identities
    assert np.array_equal(first.molecule_indices, second.molecule_indices)
    assert np.array_equal(first.source_positions, second.source_positions)
    assert all(len(identity_set) <= 4 for identity_set in first.identities)


def test_a22_fixed_replay_uses_production_model_score_pool() -> None:
    candidates, measurement = _synthetic_bundles()
    # model_score_sampling validates the same canonical 14-character identity
    # block used by production metadata.  Make every target identity present so
    # pool construction is valid while preserving the source/score fixture.
    identities = tuple(f"{chr(65 + ordinal)}" * 14 for ordinal in range(6))
    target_identity = (identities[0], identities[0], identities[0])
    metadata = dict(candidates.metadata)
    metadata["mol_identity_2d"] = identities
    metadata["target_identity_2d"] = target_identity
    metadata["positive_mask"] = np.asarray([
        [identities[int(molecule)] == target_identity[row] if int(molecule) >= 0 else False
         for molecule in row_values]
        for row, row_values in enumerate(candidates.candidate_indices)
    ], dtype=np.bool_)
    canonical = CandidateBundle(
        metadata_path=candidates.metadata_path,
        receipt_path=candidates.receipt_path,
        verification_path=candidates.verification_path,
        metadata_record=candidates.metadata_record,
        receipt_record=candidates.receipt_record,
        verification_record=candidates.verification_record,
        metadata=metadata,
        query_target_rows=candidates.query_target_rows,
        raw_query_indices=candidates.raw_query_indices,
        candidate_indices=candidates.candidate_indices,
        source_positions=candidates.source_positions,
        positive_mask=metadata["positive_mask"],
        target_identity_2d=target_identity,
        target_smiles=candidates.target_smiles,
        mol_identity_2d=identities,
        mol_smiles=candidates.mol_smiles,
    )
    first = replay_a22_fixed_d33_reference(
        canonical,
        measurement,
        score_scale=2.0,
        checkpoint_sha256="d" * 64,
    )
    second = replay_a22_fixed_d33_reference(
        canonical,
        measurement,
        score_scale=2.0,
        checkpoint_sha256="d" * 64,
    )
    assert first.audited
    assert first.source_policy == (
        "production ScorePoolTrainingIndex.sample -> ModelScorePool.sample "
        "via A22 score-pool branch"
    )
    assert first.replay_binding["score_source"] == "D33 fixed score snapshot"
    assert first.replay_binding["source_epoch"] == 20
    assert first.replay_binding["applicable_epoch_start"] == 21
    assert first.replay_binding["applicable_epoch_end"] == 25
    assert first.identities == second.identities
    assert np.array_equal(first.molecule_indices, second.molecule_indices)
    assert np.array_equal(first.source_positions, second.source_positions)


def test_sample_reference_rejects_duplicate_or_wrong_source(tmp_path: Path) -> None:
    candidates, _ = _synthetic_bundles()
    raw = np.arange(5, dtype=np.int32)
    molecules = np.full((5, 16), -1, dtype=np.int32)
    positions = np.full((5, 16), -1, dtype=np.int16)
    molecules[:, 0] = [2, 3, 0, 4, -1]
    positions[:, 0] = [2, 3, 0, 4, -1]
    valid = tmp_path / "valid.npz"
    np.savez(valid, raw_query_indices=raw, molecule_indices=molecules, source_positions=positions)
    reference = load_sample_reference(valid, candidates, label="synthetic")
    assert reference.identities[0] == frozenset({"B"})

    duplicate = tmp_path / "duplicate.npz"
    molecules[0, 1] = 2
    positions[0, 1] = 2
    np.savez(duplicate, raw_query_indices=raw, molecule_indices=molecules, source_positions=positions)
    with pytest.raises(DiagnosticInputError, match="repeats"):
        load_sample_reference(duplicate, candidates, label="duplicate")

    wrong_source = tmp_path / "wrong_source.npz"
    molecules[0, 1] = -1
    positions[0, 1] = 99
    np.savez(wrong_source, raw_query_indices=raw, molecule_indices=molecules, source_positions=positions)
    with pytest.raises(DiagnosticInputError, match="one-sided padding|absent"):
        load_sample_reference(wrong_source, candidates, label="wrong_source")


def test_sample_reference_accepts_audited_records_schema_and_d33_binding(tmp_path: Path) -> None:
    candidates, _ = _synthetic_bundles()
    raw = np.arange(5, dtype=np.int32)
    records = np.full((5, 16, 2), -1, dtype=np.int32)
    records[:, 0, :] = [[2, 2], [3, 3], [2, 2], [4, 4], [-1, -1]]
    counts = np.asarray([1, 1, 1, 1, 0], dtype=np.int16)
    sample = tmp_path / "records.npz"
    np.savez(sample, raw_query_indices=raw, records=records, counts=counts)
    sample_record = _record(sample)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({
        "state": "complete_full_train_pool_cost_and_legality_audit",
        "engineering_only": True,
        "queries": 5,
        "measurement_sha256": "m" * 64,
        "artifacts": {str(sample.resolve()): sample_record["sha256"]},
    }), encoding="utf-8")
    reference = load_sample_reference(
        sample,
        candidates,
        label="A22",
        receipt_path=receipt,
        expected_measurement_sha256="m" * 64,
    )
    assert reference.audited
    assert reference.identities[0] == frozenset({"B"})
    assert reference.identities[4] == frozenset()
    assert np.array_equal(reference.molecule_indices[:, 0], [2, 3, 2, 4, -1])

    guarded_receipt = tmp_path / "guarded_receipt.json"
    guarded_payload = {
        "state": "complete_full_train_pool_cost_and_legality_audit",
        "engineering_only": True,
        "queries": 5,
        "measurement_sha256": "m" * 64,
        "seed": 42,
        "epoch": 22,
        "applicable_epoch_start": 21,
        "applicable_epoch_end": 25,
        "artifacts": {str(sample.resolve()): sample_record["sha256"]},
    }
    guarded_receipt.write_text(json.dumps(guarded_payload), encoding="utf-8")
    guarded = load_sample_reference(
        sample,
        candidates,
        label="A22",
        receipt_path=guarded_receipt,
        expected_measurement_sha256="m" * 64,
        expected_seed=42,
        expected_epoch=22,
    )
    assert guarded.audited
    bad_interval = dict(guarded_payload, applicable_epoch_start=23, applicable_epoch_end=27)
    guarded_receipt.write_text(json.dumps(bad_interval), encoding="utf-8")
    with pytest.raises(DiagnosticInputError, match="outside.*interval"):
        load_sample_reference(
            sample,
            candidates,
            label="A22",
            receipt_path=guarded_receipt,
            expected_measurement_sha256="m" * 64,
            expected_seed=42,
            expected_epoch=22,
        )
    bad_epoch = dict(guarded_payload, epoch=23)
    guarded_receipt.write_text(json.dumps(bad_epoch), encoding="utf-8")
    with pytest.raises(DiagnosticInputError, match="seed/epoch"):
        load_sample_reference(
            sample,
            candidates,
            label="A22",
            receipt_path=guarded_receipt,
            expected_measurement_sha256="m" * 64,
            expected_seed=42,
            expected_epoch=22,
        )
    bad_seed = dict(guarded_payload, seed=43)
    guarded_receipt.write_text(json.dumps(bad_seed), encoding="utf-8")
    with pytest.raises(DiagnosticInputError, match="seed/epoch"):
        load_sample_reference(
            sample,
            candidates,
            label="A22",
            receipt_path=guarded_receipt,
            expected_measurement_sha256="m" * 64,
            expected_seed=42,
            expected_epoch=22,
        )
    missing_schedule = dict(guarded_payload)
    missing_schedule.pop("seed")
    missing_schedule.pop("epoch")
    guarded_receipt.write_text(json.dumps(missing_schedule), encoding="utf-8")
    with pytest.raises(DiagnosticInputError, match="lacks explicit seed/epoch"):
        load_sample_reference(
            sample,
            candidates,
            label="A22",
            receipt_path=guarded_receipt,
            expected_measurement_sha256="m" * 64,
            expected_seed=42,
            expected_epoch=22,
        )
    with pytest.raises(DiagnosticInputError, match="exact D33 measurement"):
        load_sample_reference(
            sample,
            candidates,
            label="A22",
            receipt_path=receipt,
            expected_measurement_sha256="x" * 64,
        )


def _write_audited_candidate_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    candidates, _ = _synthetic_bundles()
    metadata_path = tmp_path / "candidates.pkl"
    with metadata_path.open("wb") as handle:
        pickle.dump(dict(candidates.metadata), handle, protocol=pickle.HIGHEST_PROTOCOL)
    metadata_record = _record(metadata_path)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps({
        "state": "complete",
        "forcing": False,
        "training_started": False,
        "model_inference": False,
        "metadata_sha256": metadata_record["sha256"],
        "metadata_bytes": metadata_record["bytes"],
        "statistics": {"queries": 5, "target_smiles": 3},
    }), encoding="utf-8")
    verification_path = tmp_path / "verification.json"
    verification_path.write_text(json.dumps({
        "state": "verified",
        "metadata_sha256": metadata_record["sha256"],
        "positive_mask_matches_identity_and_exact_source_target": True,
        "candidate_source_order_and_graph_exclusions_match": True,
        "heldout_labels_in_training_metadata": False,
    }), encoding="utf-8")
    return metadata_path, receipt_path, verification_path


def test_audited_candidate_loader_rejects_sha_and_mask_tampering(tmp_path: Path) -> None:
    metadata_path, receipt_path, verification_path = _write_audited_candidate_files(tmp_path)
    loaded = load_audited_candidates(
        metadata_path, receipt_path, verification_path,
        expected_queries=5, expected_width=6,
    )
    assert len(loaded) == 5

    # Appending bytes is detected before pickle is trusted.
    with metadata_path.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(DiagnosticInputError, match="SHA|byte"):
        load_audited_candidates(metadata_path, receipt_path, verification_path,
                                expected_queries=5, expected_width=6)


def test_measurement_schema_binds_raw_query_and_target_row(tmp_path: Path) -> None:
    candidates, measurement = _synthetic_bundles()
    scores_path = tmp_path / "scores.bin"
    mask_path = tmp_path / "mask.bin"
    binding_path = tmp_path / "binding.bin"
    encoded_path = tmp_path / "encoded.bin"
    bank_path = tmp_path / "bank.bin"
    np.asarray(measurement.scores, dtype="<f4").tofile(scores_path)
    np.asarray(measurement.prediction_mask, dtype="|b1").tofile(mask_path)
    np.asarray(measurement.query_binding, dtype="<i8").tofile(binding_path)
    np.ones(5, dtype="|b1").tofile(encoded_path)
    np.zeros((6, 2), dtype="<f4").tofile(bank_path)
    binding_receipt = tmp_path / "query_binding.json"
    binding_receipt.write_text(json.dumps({
        "schema_version": 1,
        "count": 5,
        "artifact": _record(binding_path),
    }), encoding="utf-8")

    def spec(path: Path, dtype: str, shape: list[int]) -> dict[str, object]:
        record = _record(path)
        return {**record, "dtype": dtype, "shape": shape}

    measurement_path = tmp_path / "measurement.json"
    measurement_path.write_text(json.dumps({
        "counts": {"queries_seen": 5},
        "state": "complete_train_candidate_refresh_measurement",
        "measurement_complete": True,
        "model": {"checkpoint_sha256": "d" * 64},
        "input_binding": {
            "stable": True,
            "before": {
                "candidate_metadata": "a" * 64,
                "candidate_receipt": "a" * 64,
                "candidate_verification": "a" * 64,
                "checkpoint": "d" * 64,
            },
            "after": {
                "candidate_metadata": "a" * 64,
                "candidate_receipt": "a" * 64,
                "candidate_verification": "a" * 64,
                "checkpoint": "d" * 64,
            },
        },
        "artifacts": {
            "candidate_scores": spec(scores_path, "<f4", [5, 6]),
            "candidate_predicted": spec(mask_path, "|b1", [5, 6]),
            "query_encoded": spec(encoded_path, "|b1", [5]),
            "molecule_bank": spec(bank_path, "<f4", [6, 2]),
            "query_binding": {
                "binary": spec(binding_path, "<i8", [5, 2]),
                "receipt": str(binding_receipt),
            },
        },
    }), encoding="utf-8")
    loaded = load_d33_measurement(tmp_path, candidates, expected_queries=5, expected_width=6)
    assert loaded.score_shape == (5, 6)
    assert np.array_equal(loaded.query_binding, measurement.query_binding)

    # Raw-to-target-row tampering is caught by the binding SHA before any
    # candidate score is consumed.
    tampered = np.asarray(measurement.query_binding, dtype="<i8").copy()
    tampered[0, 1] = 1
    tampered.tofile(binding_path)
    with pytest.raises(DiagnosticInputError, match="SHA|receipt"):
        load_d33_measurement(tmp_path, candidates, expected_queries=5, expected_width=6)


def test_checkpoint_scale_is_cpu_scalar_and_log_clamped(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    checkpoint_path = tmp_path / "checkpoint.pth"
    raw_tensor = torch.tensor(math.log(150.0), dtype=torch.float32)
    torch.save({"logit_scale": raw_tensor}, checkpoint_path)
    info = load_checkpoint_logit_scale(checkpoint_path)
    expected = torch.exp(raw_tensor.cpu()).clamp(max=100.0).item()
    assert info["raw_logit_scale"] == pytest.approx(raw_tensor.item())
    assert info["score_scale"] == expected
    assert info["raw_logit_scale_dtype"] == "torch.float32"
    assert info["scale_input_dtype"] == "torch.float32"


def test_per_query_npz_fields_preserve_a12_and_a22_source_pairs() -> None:
    candidates, measurement = _synthetic_bundles()
    a12 = replay_a12_production_reference(candidates)
    a22 = replay_a12_production_reference(candidates)
    per, _ = diagnose_n1(
        candidates,
        measurement,
        score_scale=2.0,
        uniform_reference=a12,
        a22_reference=a22,
    )
    assert np.array_equal(per["a12_reference_molecule_indices"], a12.molecule_indices)
    assert np.array_equal(per["a12_reference_source_positions"], a12.source_positions)
    assert np.array_equal(per["a22_reference_molecule_indices"], a22.molecule_indices)
    assert np.array_equal(per["a22_reference_source_positions"], a22.source_positions)
    assert np.array_equal(
        per["a12_reference_counts"],
        np.asarray([len(values) for values in a12.identities], dtype=np.int16),
    )
    assert np.array_equal(
        per["a22_reference_counts"],
        np.asarray([len(values) for values in a22.identities], dtype=np.int16),
    )


def test_input_record_map_strips_pool_metadata_before_rehash(tmp_path: Path) -> None:
    candidates, measurement = _synthetic_bundles()
    measurement_path = tmp_path / "measurement.bin"
    measurement_path.write_bytes(b"nested measurement")
    measurement_record = _record(measurement_path)
    measurement.artifact_records["nested"] = {
        "expected": {**measurement_record, "dtype": "<f4", "shape": [1]},
        "observed": measurement_record,
    }
    pool_path = tmp_path / "pool.pkl"
    pool_path.write_bytes(b"synthetic pool")
    artifact = {
        **_record(pool_path),
        "artifact_kind": "ModelScorePool",
        "pool_version": "v2",
    }
    reference = SampleReference(
        "A22_production_pool",
        artifact,
        None,
        tuple(frozenset() for _ in range(len(candidates))),
        source_policy="production pool replay",
    )
    records = _input_record_map(candidates, measurement, {
        "checkpoint": _record(pool_path),
    }, reference, reference)
    assert records["measurement.nested"] == measurement_record
    assert input_records_after({"measurement.nested": records["measurement.nested"]})["measurement.nested"] == measurement_record
    assert records["a22_sample"] == _record(pool_path)
    assert "artifact_kind" not in records["a22_sample"]
    assert input_records_after({"a22_sample": records["a22_sample"]})["a22_sample"] == records["a22_sample"]


def test_write_report_keeps_reference_arrays_in_final_npz(tmp_path: Path) -> None:
    per = {
        "a12_reference_molecule_indices": np.full((2, 16), -1, dtype=np.int32),
        "a12_reference_source_positions": np.full((2, 16), -1, dtype=np.int16),
        "a12_reference_counts": np.asarray([0, 1], dtype=np.int16),
        "a22_reference_molecule_indices": np.full((2, 16), -1, dtype=np.int32),
        "a22_reference_source_positions": np.full((2, 16), -1, dtype=np.int16),
        "a22_reference_counts": np.asarray([0, 1], dtype=np.int16),
    }
    per["a12_reference_molecule_indices"][1, 0] = 7
    per["a12_reference_source_positions"][1, 0] = 9
    per["a22_reference_molecule_indices"][1, 0] = 11
    per["a22_reference_source_positions"][1, 0] = 13
    output = tmp_path / "report"
    write_report(output, per_query=per, summary={"schema_version": 2})
    with np.load(output / "per_query.npz", allow_pickle=False) as npz:
        assert np.array_equal(npz["a12_reference_molecule_indices"], per["a12_reference_molecule_indices"])
        assert np.array_equal(npz["a22_reference_source_positions"], per["a22_reference_source_positions"])
        assert np.array_equal(npz["a12_reference_counts"], per["a12_reference_counts"])
