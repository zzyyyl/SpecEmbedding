"""Synthetic worker-boundary coverage for the A22 score-pool refresh.

The training loader uses Linux's real default ``fork`` workers, while the
full-train score refresh loader explicitly uses ``spawn`` workers.  The
fixture remains small and CPU-only, but the refresh is installed by the main
process at the epoch-5/epoch-6 boundary before the training iterator creates
its workers.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import SpecEmbedding.utils.score_pool_alignment_inputs as score_inputs_io
import SpecEmbedding.utils.training_candidates as training_candidates_io
from SpecEmbedding.data.datasets_align import AlignGraphDataset, align_collate_fn
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, candidate_align_collate_fn
from SpecEmbedding.trainer.trainer_score_pool import ScorePoolCandidateTrainerAlign
from SpecEmbedding.utils.candidate_training import build_candidate_training_input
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
    _sha,
    _spectrum_collate,
    _SpectrumDataset,
    _write_candidate_metadata,
    _write_data_sources,
)


def _build_worker_fixture(monkeypatch, root: Path):
    """Build the same tiny bound inputs as the end-to-end audit test.

    The helper is local to this worker test so its assertions can set all
    worker counts to four without changing the established serial fixture.
    Every dataset and collate callable passed to a loader remains a top-level
    symbol, which is required by the real spawn context.
    """

    source_dataset = candidate_dataset(monkeypatch)
    metadata = copy.deepcopy(source_dataset.candidates.metadata)
    raw = [
        {
            "smiles": metadata["target_smiles"][int(row)],
            "identity_2d": metadata["target_identity_2d"][int(row)],
        }
        for row in metadata["query_target_rows"]
    ]
    source = {
        "CCO": ["CCO", "OCC", "CC", "C(C)", "CCC"],
        "CC": ["CC", "C(C)"],
    }
    data_path, manifest_sha = _write_data_sources(root, metadata, raw=raw, source=source)
    metadata_path, candidate_settings = _write_candidate_metadata(root, metadata, manifest_sha)

    report = {
        "outputs": {
            name: {"sha256": _sha(data_path / name)}
            for name in ("train.pkl", "candidates_mass.pkl")
        },
        "candidate_audits": {
            "mass": {
                "graph_rejections": {"sha256": _sha(data_path / "invalid_graph_mass.jsonl")},
                "identity_retries": {"sha256": _sha(data_path / "identity_retry_mass.jsonl")},
            }
        },
        "identity_policy": IDENTITY_POLICY,
        "graph_policy": GRAPH_POLICY,
    }

    def synthetic_verify_dataset(data_path_arg, expected_counts, exclusions):
        assert Path(data_path_arg).resolve() == data_path.resolve()
        assert expected_counts == {"train": 3}
        assert exclusions == []
        result = copy.deepcopy(report)
        result["candidate_audits"]["mass"]["graph_rejections"]["file"] = "invalid_graph_mass.jsonl"
        result["candidate_audits"]["mass"]["identity_retries"]["file"] = "identity_retry_mass.jsonl"
        return result

    monkeypatch.setattr(training_candidates_io, "verify_dataset", synthetic_verify_dataset)
    counts = {"train": 3}
    base_index, candidate_receipt = build_candidate_training_input(
        metadata_path,
        data_path,
        candidate_settings,
        counts,
        [],
    )
    candidate_input_path = root / "candidate_training_input.json"
    candidate_input_path.write_text(json.dumps(candidate_receipt, sort_keys=True) + "\n", encoding="utf-8")

    graph_receipt = _graph_receipt(root, base_index, manifest_sha)
    fake_graph_cache = object()
    monkeypatch.setattr(score_inputs_io, "_expected_graph_receipt", lambda *_: (fake_graph_cache, graph_receipt))
    score_settings = {
        **DEFAULT_SCORE_POOL_SETTINGS,
        "enabled": True,
        "spec_batch_size": 2,
        "mol_batch_size": 2,
        "num_workers": 4,
    }
    score_receipt = build_score_pool_alignment_input(
        base_index,
        candidate_receipt,
        data_path=data_path,
        graph_cache_path=Path(graph_receipt["directory"]),
        settings=score_settings,
        tokenizer_config=TOKENIZER_CONFIG,
    )
    score_input_path = root / "score_pool_training_input.json"
    score_input_path.write_text(json.dumps(score_receipt, sort_keys=True) + "\n", encoding="utf-8")
    score_receipt = json.loads(score_input_path.read_text(encoding="utf-8"))

    ordered_keys = sorted(metadata["target_identity_2d"])
    ordered_base = AlignGraphDataset(
        data=copy.deepcopy(source_dataset.base._data),
        keys=ordered_keys,
        full_spectra=True,
        n_views=1,
        is_augment=False,
        graph_cache_size=2,
        graph_policy=GRAPH_POLICY,
        augment_config=copy.deepcopy(source_dataset.base.augment_config),
    )
    adapter = ScorePoolTrainingIndex(
        base_index,
        warmup_end=5,
        refresh_period=5,
        negative_count=16,
        top_pool_size=32,
        hard_count=8,
    )
    training_dataset = CandidateAlignDataset(
        ordered_base,
        adapter,
        dataset_manifest_sha256=manifest_sha,
        negative_count=16,
        seed=42,
        graph_cache_size=1,
    )
    run_dir = root / "run"
    stage_dir = run_dir / "stage2"
    stage_dir.mkdir(parents=True)
    config_path = run_dir / "runtime_params.yaml"
    config_path.write_text("score_pool: synthetic\n", encoding="utf-8")
    input_files = {
        item["path"]: item["sha256"] for item in score_pool_source_inputs(score_receipt).values()
    }
    input_files[str(score_input_path.resolve())] = _sha(score_input_path)
    refresher = FullTrainScorePoolRefresher(
        base_index,
        _MoleculeDataset(ordered_base, metadata),
        _SpectrumDataset(ordered_base, metadata),
        _molecule_collate,
        _spectrum_collate,
        metadata_sha256=base_index.provenance["sha256"],
        source_files_sha256=_expected_source_files(),
        input_files_sha256=input_files,
        config_path=config_path,
        config_sha256=_sha(config_path),
        mol_batch_size=2,
        spec_batch_size=2,
        num_workers=4,
        negative_count=16,
        top_pool_size=32,
        hard_count=8,
        strict_cuda=False,
    )
    return {
        "base_index": base_index,
        "candidate_input_path": candidate_input_path,
        "candidate_settings": candidate_settings,
        "config_path": config_path,
        "counts": counts,
        "data_path": data_path,
        "manifest_sha": manifest_sha,
        "metadata": metadata,
        "ordered_base": ordered_base,
        "refresher": refresher,
        "run_dir": run_dir,
        "score_input_path": score_input_path,
        "score_receipt": score_receipt,
        "score_settings": score_settings,
        "stage_dir": stage_dir,
        "training_dataset": training_dataset,
    }


def test_fork_training_and_spawn_refresh_workers_see_pool(monkeypatch, tmp_path):
    fixture = _build_worker_fixture(monkeypatch, tmp_path)
    assert torch.multiprocessing.get_start_method() == "fork"
    train_loader = DataLoader(
        fixture["training_dataset"],
        batch_size=3,
        shuffle=False,
        num_workers=4,
        persistent_workers=False,
        generator=torch.Generator(device="cpu").manual_seed(0),
        collate_fn=candidate_align_collate_fn,
    )
    val_loader = DataLoader(
        fixture["ordered_base"],
        batch_size=3,
        shuffle=False,
        num_workers=0,
        collate_fn=align_collate_fn,
    )
    assert train_loader.num_workers == 4
    assert train_loader.persistent_workers is False
    assert fixture["refresher"].num_workers == 4

    model = small_model()
    trainer = ScorePoolCandidateTrainerAlign(
        model,
        train_loader,
        val_loader,
        torch.device("cpu"),
        save_dir=str(fixture["stage_dir"]),
        candidate_loss_weight=2.0,
        score_pool_refresher=fixture["refresher"],
        score_pool_refresh_root=fixture["run_dir"] / "score_pool_refresh",
        require_forward_receipt=True,
    )
    trainer.expected_epoch_counts = {"train": 3, "val": 3}
    trainer.fit(
        epochs=7,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        stage_name="stage2",
        patience=10,
    )

    stage = trainer.stage_summaries["stage2"]
    epochs = stage["candidate_training"]["epochs"]
    assert [record["epoch"] for record in epochs] == list(range(1, 8))
    refreshes = stage["score_pool_training"]["refreshes"]
    assert len(refreshes) == 1
    refresh = refreshes[0]
    assert refresh["source_epoch"] == 5
    assert refresh["applicable_epoch_start"] == 6
    assert refresh["applicable_epoch_end"] == 10

    # The epoch-6 iterator is only constructible after the main process has
    # installed this pool.  Successful execution of the real fork training
    # workers therefore checks visibility across that process boundary.
    pool6 = trainer.score_pool_index.pool_for_epoch(6)
    pool7 = trainer.score_pool_index.pool_for_epoch(7)
    assert pool6 is not None
    assert pool7 is not None
    assert pool6.receipt["pool_version"] == pool7.receipt["pool_version"]
    assert Path(refresh["installed_receipt"]["path"]).is_file()

    forward_receipt_path = (
        fixture["run_dir"]
        / "score_pool_refresh"
        / "source_epoch005_epochs006-010"
        / "forward_receipt.json"
    )
    forward_receipt = json.loads(forward_receipt_path.read_text(encoding="utf-8"))
    assert forward_receipt["state"] == "complete"
    assert forward_receipt["source_epoch"] == 5
    assert forward_receipt["applicable_epoch_start"] == 6
    assert forward_receipt["applicable_epoch_end"] == 10
    assert forward_receipt["model_state_tensor_sha256"] == refresh["model_state_tensor_sha256"]
    assert forward_receipt["score_scale"] == refresh["score_scale"]

    audited, hashes = audit_score_pool_training(
        fixture["stage_dir"],
        stage,
        fixture["candidate_input_path"],
        fixture["candidate_settings"],
        seed=42,
        batch_size=3,
        data_path=fixture["data_path"],
        counts=fixture["counts"],
        exclusions=[],
        score_pool_input_path=fixture["score_input_path"],
        score_pool_settings=fixture["score_settings"],
        runtime_config_path=fixture["config_path"],
        runtime_config_sha256=_sha(fixture["config_path"]),
        tokenizer_config=TOKENIZER_CONFIG,
    )
    assert audited["state"] == "verified_full_score_pool_replay"
    assert audited["epochs"] == 7
    assert audited["refresh_count"] == 1
    assert audited["candidate_training"]["warmup_uniform_replayed"] is True
    assert audited["candidate_training"]["score_pool_sampling_replayed"] is True
    assert str(fixture["score_input_path"].resolve()) in hashes
