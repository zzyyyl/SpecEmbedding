"""Synthetic CPU checks for the A22 score-pool diagnostics."""

from __future__ import annotations

import copy
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch

from SpecEmbedding.utils.model_score_sampling import build_model_score_pool
from SpecEmbedding.utils.score_pool_diagnostics import (
    audit_rank_migration,
    diagnose_score_pool,
    validate_completed_audit,
    validate_forward_receipt,
    validate_selection_binding,
    write_migration_diagnostic,
    write_partition_diagnostic,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

CHECKPOINT = "c" * 64
METADATA = "d" * 64


def _index() -> TrainingCandidateIndex:
    identities = ["A" * 14, "A" * 14, "B" * 14, "B" * 14, "C" * 14, "D" * 14, "E" * 14]
    candidate_indices = np.asarray(
        [
            [0, 1, 2, 3, 4, 5, 6],
            [2, 3, 4, 5, 6, -1, -1],
            [4, -1, -1, -1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    source_positions = np.asarray(
        [
            [0, 1, 2, 3, 4, 5, 6],
            [0, 1, 2, 3, 4, -1, -1],
            [0, -1, -1, -1, -1, -1, -1],
        ],
        dtype=np.int16,
    )
    positive_mask = np.asarray(
        [
            [True, True, False, False, False, False, False],
            [True, True, False, False, False, False, False],
            [True, False, False, False, False, False, False],
        ],
        dtype=np.bool_,
    )
    metadata = {
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "query_target_rows": np.asarray([0, 1, 0, 2], dtype=np.int32),
        "raw_query_indices": np.arange(4, dtype=np.int32),
        "target_identity_2d": ["A" * 14, "B" * 14, "C" * 14],
        "mol_identity_2d": identities,
    }
    return TrainingCandidateIndex(
        metadata,
        {"sha256": METADATA, "dataset_manifest_sha256": "e" * 64},
        pool_cache_size=4,
    )


def _pool(index: TrainingCandidateIndex):
    scores = np.asarray(
        [
            [0.1, 0.2, 2.0, 1.0, 0.5, -0.5, 1.5],
            [2.0, 1.0, 0.5, -0.5, 1.5, np.nan, np.nan],
            [0.1, 0.2, 2.0, 1.0, 0.5, -0.5, 1.5],
            [0.1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    return build_model_score_pool(
        index,
        scores,
        np.isfinite(scores),
        np.arange(4, dtype=np.int32),
        np.asarray([0, 1, 0, 2], dtype=np.int32),
        score_scale=2.0,
        source_epoch=5,
        applicable_epoch_start=6,
        applicable_epoch_end=10,
        checkpoint_sha256=CHECKPOINT,
        metadata_sha256=METADATA,
        negative_count=4,
        top_pool_size=3,
        hard_count=2,
    )


def _five_negative_index() -> TrainingCandidateIndex:
    metadata = {
        "candidate_indices": np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int16),
        "positive_mask": np.asarray([[True, True, False, False, False, False, False, False]], dtype=np.bool_),
        "query_target_rows": np.asarray([0], dtype=np.int32),
        "raw_query_indices": np.asarray([0], dtype=np.int32),
        "target_identity_2d": ["A" * 14],
        "mol_identity_2d": ["A" * 14, "A" * 14, "B" * 14, "C" * 14,
                            "D" * 14, "E" * 14, "E" * 14, "F" * 14],
    }
    return TrainingCandidateIndex(
        metadata,
        {"sha256": METADATA, "dataset_manifest_sha256": "e" * 64},
        pool_cache_size=1,
    )


def test_nontrivial_hard_complement_expectations_and_alias_order():
    index = _five_negative_index()
    scores = np.asarray([[0.0, 0.0, 5.0, 4.0, 3.0, 2.0, 0.5, 1.0]], dtype=np.float32)
    pool = build_model_score_pool(
        index,
        scores,
        np.isfinite(scores),
        np.asarray([0], dtype=np.int32),
        np.asarray([0], dtype=np.int32),
        score_scale=1.0,
        source_epoch=5,
        applicable_epoch_start=6,
        applicable_epoch_end=10,
        checkpoint_sha256=CHECKPOINT,
        metadata_sha256=METADATA,
        negative_count=3,
        top_pool_size=2,
        hard_count=1,
    )
    row = pool.row(0)
    assert row.negative_identity_count == 5
    assert row.ranked_identities[:2] == ("B" * 14, "C" * 14)
    alias = next(group for group in row.groups if group.identity_2d == "E" * 14)
    expected_alias = np.log(np.mean(np.exp(np.asarray([2.0, 0.5], dtype=np.float64))))
    assert alias.aggregate_log_mean_exp == pytest.approx(expected_alias, rel=1e-7)
    assert tuple(row.groups[int(i)].identity_2d for i in row.ranked_group_indices) == row.ranked_identities

    # Independently enumerate every one-hard plus two-complement outcome.
    outcomes = []
    top = {0, 1}
    for hard in sorted(top):
        complement = [candidate for candidate in range(5) if candidate != hard]
        for fill in combinations(complement, 2):
            outcomes.append(len({hard, *fill} & top))
    assert len(outcomes) == 2 * 6
    assert np.mean(outcomes) == pytest.approx(1.5)

    result = diagnose_score_pool(
        index,
        pool,
        selected_epoch=6,
        seed=1,
        refresh_period=5,
        expected_train_queries=1,
        expected_negative_count=3,
        expected_top_pool_size=2,
        expected_hard_count=1,
    )
    arrays = result["per_query"]
    assert arrays["score_actual_top_count"].tolist() == [2]
    assert arrays["score_realized_top_fraction"].tolist() == [pytest.approx(2 / 3)]
    expected_weights = np.exp(np.asarray([5.0, 4.0, 3.0, expected_alias, 1.0]) - 5.0)
    expected_weights /= expected_weights.sum()
    hard_mass = float(np.mean(expected_weights[:2]))
    expected_mixed_mass = hard_mass + (2 / 4) * (1.0 - hard_mass)
    enumerated_masses = []
    for hard in sorted(top):
        complement = [candidate for candidate in range(5) if candidate != hard]
        for fill in combinations(complement, 2):
            chosen = {hard, *fill}
            enumerated_masses.append(float(expected_weights[list(chosen)].sum()))
    assert np.mean(enumerated_masses) == pytest.approx(expected_mixed_mass)
    assert arrays["score_expected_top_fraction"].tolist() == [pytest.approx(0.5)]
    sampled = pool.sample(0, negative_count=3, seed=1, epoch=6, pool_version=pool.pool_version)
    assert set(sampled.identity_2d) & set(row.ranked_identities[:2]) == set(row.ranked_identities[:2])
    rank_by_identity = {identity: rank for rank, identity in enumerate(row.ranked_identities)}
    realized_mass = sum(expected_weights[rank_by_identity[identity]] for identity in sampled.identity_2d)
    assert arrays["score_expected_partition_mass"].tolist() == [pytest.approx(np.mean(enumerated_masses))]
    assert arrays["score_realized_partition_mass"].tolist() == [pytest.approx(realized_mass)]


def test_partition_uses_alias_mean_exp_positive_exclusion_and_keeps_empty_query():
    index = _index()
    pool = _pool(index)
    row = pool.row(0)
    assert "A" * 14 not in {group.identity_2d for group in row.groups}
    alias = next(group for group in row.groups if group.identity_2d == "B" * 14)
    expected = np.log(np.mean(np.exp(np.asarray([2.0, 1.0], dtype=np.float64) * 2.0)))
    assert alias.aggregate_log_mean_exp == pytest.approx(expected, rel=1e-6)
    assert alias.aggregate_log_mean_exp != pytest.approx(np.log(np.sum(np.exp([4.0, 2.0]))))

    result = diagnose_score_pool(
        index,
        pool,
        selected_epoch=6,
        refresh_period=5,
        expected_train_queries=4,
        expected_negative_count=4,
        expected_top_pool_size=3,
        expected_hard_count=2,
    )
    summary = result["summary"]
    arrays = result["per_query"]
    assert summary["state"] == "complete_score_pool_mechanism_diagnostic"
    assert summary["defined_queries"] == 3
    assert summary["no_negative_queries"] == 1
    assert arrays["no_negative_mask"].tolist() == [False, False, False, True]
    assert np.isnan(arrays["score_realized_top_fraction"][3])
    assert summary["expected_values_note"].startswith("Analytic expectations")


def test_warmup_selected_checkpoint_is_na_and_later_pool_is_not_borrowed():
    index = _index()
    pool = _pool(index)
    result = diagnose_score_pool(index, None, selected_epoch=5, expected_train_queries=4)
    assert result["summary"]["state"] == "not_applicable_selected_epoch_warmup"
    assert result["summary"]["formal_report_eligible"] is False
    with pytest.raises(ValueError, match="borrowed"):
        diagnose_score_pool(index, pool, selected_epoch=5, expected_train_queries=4)
    with pytest.raises(ValueError, match="outside"):
        diagnose_score_pool(index, pool, selected_epoch=11, expected_train_queries=4)
    with pytest.raises(ValueError, match="wrong score-pool refresh interval"):
        diagnose_score_pool(index, pool, selected_epoch=6, refresh_period=4, expected_train_queries=4)


def _validation_fixture():
    width = 21
    candidate = np.full((4, width), -1, dtype=np.int32)
    positive = np.zeros((4, width), dtype=np.bool_)
    candidate[0, :3] = [0, 1, 2]
    candidate[1, :3] = [0, 1, 2]
    candidate[2, :width] = np.arange(width)
    candidate[3, 0] = 0
    positive[0, 0] = True
    positive[1, 0] = True
    positive[2, -1] = True
    raw = np.arange(4, dtype=np.int64)
    baseline = np.full((4, width), np.nan, dtype=np.float32)
    selected = np.full((4, width), np.nan, dtype=np.float32)
    baseline[0, :3] = [2.0, 1.0, 0.0]
    selected[0, :3] = [1.0, 2.0, 0.0]
    baseline[1, :3] = [1.0, 2.0, 0.0]
    selected[1, :3] = [3.0, 1.0, 0.0]
    baseline[2] = np.arange(width, 0, -1, dtype=np.float32)
    selected[2] = np.arange(width, dtype=np.float32)
    baseline[3, 0] = selected[3, 0] = 1.0
    return (
        {"candidate_indices": candidate, "positive_mask": positive, "raw_query_indices": raw,
         "query_target_rows": np.asarray([0, 1, 2, 3], dtype=np.int64),
         "target_identity_2d": ["A" * 14, "A" * 14, "U" * 14, "A" * 14],
         "mol_identity_2d": ["A" * 14] * 20 + ["U" * 14],
         "protocol": "v1.5 source candidate order; 2D InChIKey; audited graph exclusions; torchmetrics 1.8.2 CPU argsort descending"},
        {"scores": baseline, "raw_query_indices": raw, "protocol": "v1.5 source candidate order; 2D InChIKey; audited graph exclusions; torchmetrics 1.8.2 CPU argsort descending"},
        {"scores": selected, "raw_query_indices": raw, "protocol": "v1.5 source candidate order; 2D InChIKey; audited graph exclusions; torchmetrics 1.8.2 CPU argsort descending"},
    )


def test_rank_migration_replays_stable_false_argsort_and_conserves_queries(tmp_path):
    index, baseline, selected = _validation_fixture()
    result = audit_rank_migration(index, baseline, selected, expected_queries=4)
    summary = result["summary"]
    arrays = result["per_query"]
    assert summary["conservation"] is True
    assert sum(summary["baseline_counts"].values()) == 4
    assert arrays["top1_gained"].tolist() == [False, True, True, False]
    assert arrays["top1_lost"].tolist() == [True, False, False, False]
    assert arrays["selected_rank"].tolist() == [2, 1, 1, 0]
    assert "target_identity_balanced" in summary["rank_population"]
    formal_result = audit_rank_migration(
        index,
        baseline,
        selected,
        expected_queries=4,
        binding={"formal_source": "synthetic-completion-audit"},
    )
    assert formal_result["summary"]["invalid_rank_queries"] == 1
    assert formal_result["summary"]["formal_report_eligible"] is False
    assert formal_result["summary"]["state"] == "rank_migration_replayed_with_invalid_rows"
    official_shape = dict(index)
    official_shape.pop("query_target_rows")
    official_shape.pop("target_identity_2d")
    derived = audit_rank_migration(official_shape, baseline, selected, expected_queries=4)
    assert derived["summary"]["target_identity_source"] == "derived_from_first_positive_identity"
    assert derived["summary"]["query_target_rows_available"] is False
    assert derived["summary"]["target_identity_missing_queries"] == 1
    assert derived["per_query"]["query_target_rows"].tolist() == [-1, -1, -1, -1]
    assert derived["per_query"]["target_identity_2d"].tolist() == ["A" * 14, "A" * 14, "U" * 14, ""]
    written = write_migration_diagnostic(result, tmp_path / "migration")
    with np.load(written["per_query_file"]["path"]) as saved:
        assert saved["selected_rank"].tolist() == [2, 1, 1, 0]

    tie = dict(baseline)
    tie_scores = np.array(baseline["scores"], copy=True)
    tie_scores[0, :3] = [2.0, 2.0, 0.0]
    tie["scores"] = tie_scores
    tie_result = audit_rank_migration(index, tie, tie, expected_queries=4)
    order = torch.argsort(torch.tensor([2.0, 2.0, 0.0]), descending=True, stable=False)
    expected_tie_rank = int(torch.nonzero(torch.tensor([True, False, False])[order]).flatten()[0]) + 1
    assert tie_result["per_query"]["baseline_rank"][0] == expected_tie_rank


def test_rank_migration_rejects_duplicate_or_reordered_snapshot_binding():
    index, baseline, selected = _validation_fixture()
    bad = dict(selected)
    bad["raw_query_indices"] = np.asarray([0, 1, 3, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="order/coverage"):
        audit_rank_migration(index, baseline, bad, expected_queries=4)
    bad_index = dict(index)
    bad_index["raw_query_indices"] = np.asarray([0, 1, 1, 3], dtype=np.int64)
    with pytest.raises(ValueError, match="duplicates"):
        audit_rank_migration(bad_index, baseline, selected, expected_queries=4)
    bad_float = dict(selected)
    bad_float["raw_query_indices"] = np.asarray([0.0, 1.0, 2.0, 3.5], dtype=np.float64)
    with pytest.raises(ValueError, match="integer array"):
        audit_rank_migration(index, baseline, bad_float, expected_queries=4)


def test_formal_selection_and_completed_audit_bindings_reject_changes(tmp_path):
    checkpoint = tmp_path / "best_model_stage2.pth"
    checkpoint.write_bytes(b"selected checkpoint")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    selection = tmp_path / "alignment_selection.json"
    selection.write_text(json.dumps({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "seed": 42,
        "stages": {"stage2": {"best_epoch": 10}},
    }), encoding="utf-8")
    selected = validate_selection_binding(selection, checkpoint, selected_epoch=10)
    assert selected["checkpoint_binding_kind"] == "checkpoint_file_sha256"
    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="checkpoint SHA"):
        validate_selection_binding(selection, checkpoint, selected_epoch=10)

    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"state": "running"}), encoding="utf-8")
    with pytest.raises(ValueError, match="completed"):
        validate_completed_audit(audit, expected_queries=4)


def test_synthetic_forward_receipt_requires_full_binding_but_allows_explicit_cpu(tmp_path):
    from tests.test_score_pool_refresh import _refresh

    result, output = _refresh(tmp_path)
    receipt = validate_forward_receipt(
        output / "forward_receipt.json",
        result.pool,
        output / "score_pool.pkl",
        expected_device_prefix="cpu",
        expected_query_count=3,
    )
    assert receipt["state"] == "complete"
    assert receipt["pool_file"]["sha256"] == result.receipt["pool_file"]["sha256"]


def test_partition_writer_refuses_existing_output(tmp_path):
    result = diagnose_score_pool(_index(), _pool(_index()), selected_epoch=6, expected_train_queries=4)
    output = tmp_path / "partition"
    write_partition_diagnostic(result, output)
    with pytest.raises(FileExistsError):
        write_partition_diagnostic(result, output)


def test_cli_consumes_real_refresh_writer_and_completion_audit(tmp_path, monkeypatch):
    """Exercise the diagnostic entry point with the existing production tiny run."""

    from torch.utils.data import DataLoader

    import SpecEmbedding.utils.score_pool_alignment_inputs as score_inputs_io
    import SpecEmbedding.utils.training_candidates as training_candidates_io
    from SpecEmbedding.data.datasets_align import AlignGraphDataset, align_collate_fn
    from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, candidate_align_collate_fn
    from SpecEmbedding.trainer.trainer_score_pool import ScorePoolCandidateTrainerAlign
    from SpecEmbedding.utils.candidate_training import build_candidate_training_input
    from SpecEmbedding.utils.fulltrain import sha256_file
    from SpecEmbedding.utils.score_pool_alignment_inputs import (
        DEFAULT_SCORE_POOL_SETTINGS,
        build_score_pool_alignment_input,
        score_pool_source_inputs,
    )
    from SpecEmbedding.utils.score_pool_audit import _expected_source_files, audit_score_pool_training
    from SpecEmbedding.utils.score_pool_refresh import FullTrainScorePoolRefresher
    from SpecEmbedding.utils.score_pool_training import ScorePoolTrainingIndex
    from tests.test_candidate_alignment import candidate_dataset, small_model
    from tests.test_score_pool_end_to_end import (
        GRAPH_POLICY,
        IDENTITY_POLICY,
        TOKENIZER_CONFIG,
        _graph_receipt,
        _molecule_collate,
        _MoleculeDataset,
        _spectrum_collate,
        _SpectrumDataset,
        _write_candidate_metadata,
        _write_data_sources,
    )

    source_dataset = candidate_dataset(monkeypatch)
    metadata = copy.deepcopy(source_dataset.candidates.metadata)
    raw = [
        {"smiles": metadata["target_smiles"][int(row)],
         "identity_2d": metadata["target_identity_2d"][int(row)]}
        for row in metadata["query_target_rows"]
    ]
    source = {"CCO": ["CCO", "OCC", "CC", "C(C)", "CCC"], "CC": ["CC", "C(C)"]}
    data_path, manifest_sha = _write_data_sources(tmp_path, metadata, raw=raw, source=source)
    metadata_path, candidate_settings = _write_candidate_metadata(tmp_path, metadata, manifest_sha)
    report = {
        "outputs": {name: {"sha256": sha256_file(data_path / name)}
                    for name in ("train.pkl", "candidates_mass.pkl")},
        "candidate_audits": {"mass": {
            "graph_rejections": {"sha256": sha256_file(data_path / "invalid_graph_mass.jsonl")},
            "identity_retries": {"sha256": sha256_file(data_path / "identity_retry_mass.jsonl")},
        }},
        "identity_policy": IDENTITY_POLICY,
        "graph_policy": GRAPH_POLICY,
    }

    def synthetic_verify(data_path_arg, expected_counts, exclusions):
        assert Path(data_path_arg).resolve() == data_path.resolve()
        assert expected_counts["train"] == 3 and exclusions == []
        observed = copy.deepcopy(report)
        observed["candidate_audits"]["mass"]["graph_rejections"]["file"] = "invalid_graph_mass.jsonl"
        observed["candidate_audits"]["mass"]["identity_retries"]["file"] = "identity_retry_mass.jsonl"
        return observed

    monkeypatch.setattr(training_candidates_io, "verify_dataset", synthetic_verify)
    counts = {"train": 3}
    base_index, candidate_receipt = build_candidate_training_input(
        metadata_path, data_path,
        {**candidate_settings, "negative_count": 16}, counts, [],
    )
    candidate_input = tmp_path / "candidate_training_input.json"
    candidate_input.write_text(json.dumps(candidate_receipt, sort_keys=True) + "\n", encoding="utf-8")
    graph_receipt = _graph_receipt(tmp_path, base_index, manifest_sha)
    monkeypatch.setattr(score_inputs_io, "_expected_graph_receipt", lambda *_: (object(), graph_receipt))
    score_settings = {
        **DEFAULT_SCORE_POOL_SETTINGS,
        "enabled": True,
        "spec_batch_size": 2,
        "mol_batch_size": 2,
        "num_workers": 0,
    }
    score_receipt = build_score_pool_alignment_input(
        base_index, candidate_receipt, data_path=data_path,
        graph_cache_path=Path(graph_receipt["directory"]), settings=score_settings,
        tokenizer_config=TOKENIZER_CONFIG,
    )
    score_input = tmp_path / "score_pool_training_input.json"
    score_input.write_text(json.dumps(score_receipt, sort_keys=True) + "\n", encoding="utf-8")
    score_receipt = json.loads(score_input.read_text(encoding="utf-8"))

    ordered_base = AlignGraphDataset(
        data=copy.deepcopy(source_dataset.base._data),
        keys=sorted(metadata["target_identity_2d"]), full_spectra=True, n_views=1,
        is_augment=False, graph_cache_size=2, graph_policy=GRAPH_POLICY,
        augment_config=copy.deepcopy(source_dataset.base.augment_config),
    )
    adapter = ScorePoolTrainingIndex(
        base_index, warmup_end=5, refresh_period=5,
        negative_count=16, top_pool_size=32, hard_count=8,
    )
    training_dataset = CandidateAlignDataset(
        ordered_base, adapter, dataset_manifest_sha256=manifest_sha,
        negative_count=16, seed=42, graph_cache_size=1,
    )
    run_dir = tmp_path / "run"
    stage_dir = run_dir / "stage2"
    stage_dir.mkdir(parents=True)
    config_path = run_dir / "runtime_params.yaml"
    config_path.write_text("score_pool: synthetic\n", encoding="utf-8")
    input_files = {item["path"]: item["sha256"] for item in score_pool_source_inputs(score_receipt).values()}
    input_files[str(score_input.resolve())] = sha256_file(score_input)
    refresher = FullTrainScorePoolRefresher(
        base_index, _MoleculeDataset(ordered_base, metadata), _SpectrumDataset(ordered_base, metadata),
        _molecule_collate, _spectrum_collate, metadata_sha256=base_index.provenance["sha256"],
        source_files_sha256=_expected_source_files(), input_files_sha256=input_files,
        config_path=config_path, config_sha256=sha256_file(config_path), mol_batch_size=2,
        spec_batch_size=2, num_workers=0, negative_count=16, top_pool_size=32, hard_count=8,
        strict_cuda=False,
    )
    model = small_model()
    trainer = ScorePoolCandidateTrainerAlign(
        model,
        DataLoader(training_dataset, batch_size=3, shuffle=False, collate_fn=candidate_align_collate_fn),
        DataLoader(ordered_base, batch_size=3, shuffle=False, collate_fn=align_collate_fn),
        torch.device("cpu"), save_dir=str(stage_dir), candidate_loss_weight=2.0,
        score_pool_refresher=refresher, score_pool_refresh_root=run_dir / "score_pool_refresh",
        require_forward_receipt=True,
    )
    trainer.expected_epoch_counts = {"train": 3, "val": 3}
    trainer.fit(epochs=7, optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
                stage_name="stage2", patience=10)
    stage = trainer.stage_summaries["stage2"]
    audited, _ = audit_score_pool_training(
        stage_dir, stage, candidate_input, candidate_settings, seed=42, batch_size=3,
        data_path=data_path, counts=counts, exclusions=[], score_pool_input_path=score_input,
        score_pool_settings=score_settings, runtime_config_path=config_path,
        runtime_config_sha256=sha256_file(config_path), tokenizer_config=TOKENIZER_CONFIG,
    )
    assert audited["state"] == "verified_full_score_pool_replay"
    audit_path = tmp_path / "completion_audit.json"
    audit_path.write_text(json.dumps(audited, sort_keys=True) + "\n", encoding="utf-8")
    checkpoint = run_dir / "best_model_stage2.pth"
    checkpoint.write_bytes(b"synthetic selected checkpoint")
    selection = run_dir / "alignment_selection.json"
    selection.write_text(json.dumps({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "seed": 42,
        "stages": {"stage2": {"best_epoch": 6}},
    }, sort_keys=True) + "\n", encoding="utf-8")
    settings_path = tmp_path / "candidate_settings.json"
    settings_path.write_text(json.dumps(candidate_settings, sort_keys=True) + "\n", encoding="utf-8")
    forward = run_dir / "score_pool_refresh" / "source_epoch005_epochs006-010" / "forward_receipt.json"
    pool = forward.parent / "score_pool.pkl"

    from diagnose_score_pool_training import main

    output = tmp_path / "diagnostic"
    assert main([
        "--mode", "partition", "--output-dir", str(output),
        "--candidate-input", str(candidate_input), "--candidate-settings", str(settings_path),
        "--data-path", str(data_path), "--score-pool-input", str(score_input),
        "--pool-file", str(pool), "--forward-receipt", str(forward),
        "--audit-receipt", str(audit_path), "--selection", str(selection),
        "--selected-checkpoint", str(checkpoint), "--selected-epoch", "6",
        "--expected-device-prefix", "cpu", "--expected-train-queries", "3",
        "--expected-val-queries", "3", "--expected-test-queries", "0", "--val-exclusions", "",
    ]) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["state"] == "complete_score_pool_mechanism_diagnostic"
    assert summary["formal_report_eligible"] is False
    assert summary["binding"]["execution_mode"] == "synthetic_cpu"


def test_cli_migration_reads_real_snapshots_and_rejects_cross_run_or_bad_selection(
    tmp_path, monkeypatch, capsys
):
    """Exercise the migration mode with writer-shaped snapshots and a wrapped audit."""

    import diagnose_score_pool_training as diagnostic_cli
    from SpecEmbedding.utils.fulltrain import sha256_file
    from SpecEmbedding.utils.retrieval_validation import PROTOCOL, retrieval_metrics

    index, baseline_source, selected_source = _validation_fixture()
    run = tmp_path / "run"
    baseline_path = run / "baseline_validation" / "baseline_epoch000.pt"
    selected_path = run / "alignment42_topk256" / "validation_retrieval" / "stage2_epoch006.pt"
    checkpoint_path = run / "alignment42_topk256" / "best_model_stage2.pth"
    selection_path = run / "alignment42_topk256" / "alignment_selection.json"
    for path in (baseline_path, selected_path, checkpoint_path, selection_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    (run / "data" / "MassSpecGym").mkdir(parents=True)
    (run / "data" / "MassSpecGym" / "dataset_manifest.json").write_text("{\"synthetic\":true}\n", encoding="utf-8")
    (run / "status.json").write_text("{\"state\":\"complete\"}\n", encoding="utf-8")
    checkpoint_path.write_bytes(b"synthetic selected checkpoint")
    selection_path.write_text(json.dumps({
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "seed": 42,
        "stages": {"stage2": {"best_epoch": 6}},
    }, sort_keys=True) + "\n", encoding="utf-8")

    def write_snapshot(path, source):
        scores = torch.from_numpy(np.asarray(source["scores"], dtype=np.float32))
        candidate = torch.from_numpy(np.asarray(index["candidate_indices"], dtype=np.int64))
        positive = torch.from_numpy(np.asarray(index["positive_mask"], dtype=np.bool_))
        metrics, ranks = retrieval_metrics(scores, positive, candidate >= 0)
        torch.save({
            "metrics": metrics,
            "ranks": ranks,
            "scores": scores,
            "raw_query_indices": torch.from_numpy(np.asarray(source["raw_query_indices"], dtype=np.int64)),
            "protocol": PROTOCOL,
        }, path)

    write_snapshot(baseline_path, baseline_source)
    write_snapshot(selected_path, selected_source)

    validation_index_path = run / "validation" / "mass_val_topk256.pt"
    validation_index_path.parent.mkdir(parents=True)
    torch.save(index, validation_index_path)
    validation_receipt_path = validation_index_path.with_suffix(".json")
    validation_receipt_path.write_text(json.dumps({"sha256": sha256_file(validation_index_path)}) + "\n", encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}\n", encoding="utf-8")
    candidate_input = run / "candidate_training_input.json"
    candidate_input.write_text("{}\n", encoding="utf-8")
    score_input = run / "score_pool_training_input.json"
    score_settings = {
        "enabled": True,
        "warmup_end": 5,
        "refresh_period": 5,
        "negative_count": 16,
        "top_pool_size": 32,
        "hard_count": 8,
        "score_scale": "model_logit_scale",
        "require_forward_receipt": True,
    }
    score_payload = {
        "state": "verified_score_pool_alignment_inputs",
        "queries": 4,
        "forcing": False,
        "settings": score_settings,
    }
    score_input.write_text(json.dumps(score_payload, sort_keys=True) + "\n", encoding="utf-8")
    audit_nested = {
        "state": "verified_full_score_pool_replay",
        "epochs": 7,
        "queries_per_epoch": 4,
        "warmup_end": 5,
        "refresh_period": 5,
        "refresh_count": 1,
        "historical_pools_preserved": True,
        "full_score_artifacts_replayed": True,
        "full_score_forward_replayed": False,
        "model_forward_replayed": False,
        "candidate_training": {"input_provenance": {"seed": 42}},
        "input_provenance": score_payload,
    }
    artifacts = [
        selection_path, checkpoint_path, candidate_input, score_input,
        baseline_path, selected_path, validation_index_path, validation_receipt_path,
    ]
    audit_payload = {
        "state": "complete_validation_audit",
        "test_evaluated_by_this_audit": False,
        "selected_epoch": 6,
        "score_pool_training": audit_nested,
        "artifact_sha256": {str(path.resolve()): sha256_file(path) for path in artifacts},
    }
    audit_path = tmp_path / "completion_audit.json"
    audit_path.write_text(json.dumps(audit_payload, sort_keys=True) + "\n", encoding="utf-8")

    monkeypatch.setattr(diagnostic_cli, "load_validation_index", lambda *args: index)
    common = [
        "--mode", "migration", "--candidate-input", str(candidate_input),
        "--output-dir", str(tmp_path / "migration_ok"),
        "--audit-receipt", str(audit_path), "--selection", str(selection_path),
        "--selected-checkpoint", str(checkpoint_path), "--selected-epoch", "6",
        "--score-pool-input", str(score_input),
        "--fresh-snapshot", str(baseline_path), "--selected-snapshot", str(selected_path),
        "--validation-index", str(validation_index_path),
        "--validation-data-path", str(run / "data" / "MassSpecGym"),
        "--validation-tokenizer-config", str(tokenizer_path),
        "--expected-device-prefix", "cpu", "--expected-train-queries", "4",
        "--expected-validation-queries", "4", "--expected-val-queries", "4",
        "--expected-test-queries", "0", "--val-exclusions", "",
    ]
    assert diagnostic_cli.main(common) == 0
    migration_summary = json.loads(
        (tmp_path / "migration_ok" / "summary.json").read_text(encoding="utf-8")
    )
    assert migration_summary["state"] == "rank_migration_replayed_with_invalid_rows"
    assert migration_summary["formal_report_eligible"] is False

    bad_selection = tmp_path / "bad_selection.json"
    bad_selection_payload = json.loads(selection_path.read_text(encoding="utf-8"))
    bad_selection_payload["checkpoint_sha256"] = "0" * 64
    bad_selection.write_text(json.dumps(bad_selection_payload, sort_keys=True) + "\n", encoding="utf-8")
    audit_payload["artifact_sha256"][str(bad_selection.resolve())] = sha256_file(bad_selection)
    audit_path.write_text(json.dumps(audit_payload, sort_keys=True) + "\n", encoding="utf-8")
    bad_selection_args = list(common)
    bad_selection_args[bad_selection_args.index("--output-dir") + 1] = str(tmp_path / "migration_bad_selection")
    bad_selection_args[bad_selection_args.index("--selection") + 1] = str(bad_selection)
    assert diagnostic_cli.main(bad_selection_args) == 2
    capsys.readouterr()

    unlisted_selection = tmp_path / "unlisted_same_epoch_selection.json"
    unlisted_selection.write_text(selection_path.read_text(encoding="utf-8"), encoding="utf-8")
    unlisted_args = list(common)
    unlisted_args[unlisted_args.index("--output-dir") + 1] = str(tmp_path / "migration_unlisted_selection")
    unlisted_args[unlisted_args.index("--selection") + 1] = str(unlisted_selection)
    assert diagnostic_cli.main(unlisted_args) == 2
    assert "Completion audit does not bind diagnostic artifact" in capsys.readouterr().err

    other_run = tmp_path / "other_run"
    (other_run / "data").mkdir(parents=True)
    (other_run / "status.json").write_text("{\"state\":\"complete\"}\n", encoding="utf-8")
    other_selected = other_run / "alignment42_topk256" / "validation_retrieval" / "stage2_epoch006.pt"
    other_selected.parent.mkdir(parents=True)
    other_selected.write_bytes(selected_path.read_bytes())
    audit_payload["artifact_sha256"][str(other_selected.resolve())] = sha256_file(other_selected)
    audit_path.write_text(json.dumps(audit_payload, sort_keys=True) + "\n", encoding="utf-8")
    cross_run_args = list(common)
    cross_run_args[cross_run_args.index("--output-dir") + 1] = str(tmp_path / "migration_cross_run")
    cross_run_args[cross_run_args.index("--selected-snapshot") + 1] = str(other_selected)
    assert diagnostic_cli.main(cross_run_args) == 2
