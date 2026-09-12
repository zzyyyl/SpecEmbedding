"""Synthetic end-to-end audit for one complete A22 score-pool boundary.

This test uses the real candidate trainer, refresh callback, artifact writers,
and independent completion auditor.  Only the large MassSpecGym verifier and
graph-cache loader are replaced with tiny file-backed equivalents; all source
and artifact bindings still use the real SHA checks.
"""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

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

TOKENIZER_CONFIG = {"max_len": 4, "show_progress_bar": False}
IDENTITY_POLICY = "inchi_key_2d"
GRAPH_POLICY = "rdkit_sanitized"


def _sha(path: Path) -> str:
    return sha256_file(path)


def _write_data_sources(root: Path, metadata: dict, *, raw: list[dict], source: dict[str, list[str]]) -> tuple[Path, str]:
    data_path = root / "data" / "MassSpecGym"
    data_path.mkdir(parents=True)
    train_path = data_path / "train.pkl"
    candidates_path = data_path / "candidates_mass.pkl"
    train_path.write_bytes(pickle.dumps(raw, protocol=pickle.HIGHEST_PROTOCOL))
    candidates_path.write_bytes(pickle.dumps(source, protocol=pickle.HIGHEST_PROTOCOL))
    graph_rejections = data_path / "invalid_graph_mass.jsonl"
    identity_retries = data_path / "identity_retry_mass.jsonl"
    graph_rejections.write_text("", encoding="utf-8")
    identity_retries.write_text("", encoding="utf-8")
    outputs = {
        "train.pkl": {"sha256": _sha(train_path)},
        "candidates_mass.pkl": {"sha256": _sha(candidates_path)},
    }
    candidate_audits = {
        "mass": {
            "graph_rejections": {"file": graph_rejections.name, "sha256": _sha(graph_rejections)},
            "identity_retries": {"file": identity_retries.name, "sha256": _sha(identity_retries)},
        }
    }
    manifest = {
        "outputs": outputs,
        "candidate_audits": candidate_audits,
        "identity_policy": IDENTITY_POLICY,
        "graph_policy": GRAPH_POLICY,
    }
    manifest_path = data_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    manifest_sha = _sha(manifest_path)
    metadata.update({
        "source_data_manifest_sha256": manifest_sha,
        "source_train_sha256": outputs["train.pkl"]["sha256"],
        "source_candidates_sha256": outputs["candidates_mass.pkl"]["sha256"],
        "identity_policy": IDENTITY_POLICY,
        "graph_policy": GRAPH_POLICY,
    })
    return data_path, manifest_sha


def _write_candidate_metadata(root: Path, metadata: dict, manifest_sha: str) -> tuple[Path, dict]:
    directory = root / "candidate"
    directory.mkdir(parents=True)
    metadata_path = directory / "candidate_metadata.pkl"
    metadata_path.write_bytes(pickle.dumps(metadata, protocol=pickle.HIGHEST_PROTOCOL))
    metadata_sha = _sha(metadata_path)
    receipt_path = directory / "receipt.json"
    receipt = {
        "state": "complete",
        "metadata_file": metadata_path.name,
        "metadata_bytes": metadata_path.stat().st_size,
        "metadata_sha256": metadata_sha,
        "dataset_manifest_sha256": manifest_sha,
    }
    receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
    receipt_sha = _sha(receipt_path)
    verification_path = directory / "verification.json"
    verification = {
        "state": "verified",
        "metadata_sha256": metadata_sha,
        "receipt_sha256": receipt_sha,
        "raw_queries_compared": 3,
        "target_rows_compared": 2,
        "candidate_entries_compared": 7,
        "positive_mask_matches_identity_and_exact_source_target": True,
        "candidate_source_order_and_graph_exclusions_match": True,
        "heldout_labels_in_training_metadata": False,
    }
    verification_path.write_text(json.dumps(verification, sort_keys=True) + "\n", encoding="utf-8")
    candidate_settings = {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 2,
        "graph_cache_size": 1,
    }
    return metadata_path, candidate_settings


def _graph_receipt(root: Path, index, manifest_sha: str) -> dict:
    directory = root / "graph-cache"
    directory.mkdir()
    manifest = directory / "manifest.json"
    audit = directory / "audit.json"
    graph = directory / "graphs.bin"
    manifest.write_bytes(b"synthetic graph manifest\n")
    audit.write_bytes(b"synthetic graph audit\n")
    graph.write_bytes(b"synthetic graph payload\n")
    return {
        "directory": str(directory),
        "manifest_sha256": _sha(manifest),
        "audit_sha256": _sha(audit),
        "provenance": {
            "index_sha256": index.provenance["sha256"],
            "dataset_manifest_sha256": manifest_sha,
            "graph_source_sha256": "1" * 64,
            "molecule_order_sha256": "2" * 64,
            "graph_policy": GRAPH_POLICY,
        },
        "files": {"graphs": {"filename": graph.name, "sha256": _sha(graph)}},
    }


class _MoleculeDataset:
    def __init__(self, base, metadata):
        self.base = base
        self.metadata = metadata

    def __len__(self):
        return len(self.metadata["mol_smiles"])

    def __getitem__(self, index):
        index = int(index)
        graph = self.base.get_mol_graph(
            self.metadata["mol_identity_2d"][index], self.metadata["mol_smiles"][index]
        )
        return {"indices": index, "mol_graph": graph.clone()}


def _molecule_collate(batch):
    return {
        "indices": torch.tensor([item["indices"] for item in batch], dtype=torch.long),
        "mol_graph": Batch.from_data_list([item["mol_graph"] for item in batch]),
    }


class _SpectrumDataset:
    def __init__(self, base, metadata):
        self.base = base
        self.metadata = metadata
        self._items = []
        offsets = {}
        for raw_index, row in enumerate(metadata["query_target_rows"]):
            row = int(row)
            offset = offsets.get(row, 0)
            offsets[row] = offset + 1
            key = metadata["target_identity_2d"][row]
            self._items.append((raw_index, row, base._data[key][offset]))

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        raw_index, row, sequence = self._items[int(index)]
        return {
            "raw_query_index": raw_index,
            "query_target_row": row,
            "smiles": sequence["smiles"],
            "spec_mz": torch.as_tensor(sequence["mz"], dtype=torch.float32),
            "spec_intensity": torch.as_tensor(sequence["intensity"], dtype=torch.float32),
            "spec_mask": torch.as_tensor(sequence["mask"], dtype=torch.bool),
        }


def _spectrum_collate(batch):
    return {
        "raw_query_index": torch.tensor([item["raw_query_index"] for item in batch], dtype=torch.long),
        "query_target_row": torch.tensor([item["query_target_row"] for item in batch], dtype=torch.long),
        "smiles": [item["smiles"] for item in batch],
        "spec_mz": torch.stack([item["spec_mz"] for item in batch]),
        "spec_intensity": torch.stack([item["spec_intensity"] for item in batch]),
        "spec_mask": torch.stack([item["spec_mask"] for item in batch]),
    }


def test_real_refresh_trainer_and_independent_audit_cover_warmup_boundary(monkeypatch, tmp_path):
    source_dataset = candidate_dataset(monkeypatch)
    metadata = copy.deepcopy(source_dataset.candidates.metadata)
    raw = [
        {"smiles": metadata["target_smiles"][int(row)], "identity_2d": metadata["target_identity_2d"][int(row)]}
        for row in metadata["query_target_rows"]
    ]
    source = {
        "CCO": ["CCO", "OCC", "CC", "C(C)", "CCC"],
        "CC": ["CC", "C(C)"],
    }
    data_path, manifest_sha = _write_data_sources(tmp_path, metadata, raw=raw, source=source)
    metadata_path, candidate_settings = _write_candidate_metadata(tmp_path, metadata, manifest_sha)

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
        metadata_path, data_path, candidate_settings, counts, [],
    )
    candidate_input_path = tmp_path / "candidate_training_input.json"
    candidate_input_path.write_text(json.dumps(candidate_receipt, sort_keys=True) + "\n", encoding="utf-8")

    graph_receipt = _graph_receipt(tmp_path, base_index, manifest_sha)
    fake_graph_cache = object()
    monkeypatch.setattr(score_inputs_io, "_expected_graph_receipt", lambda *_: (fake_graph_cache, graph_receipt))
    score_settings = {
        **DEFAULT_SCORE_POOL_SETTINGS,
        "enabled": True,
        "spec_batch_size": 2,
        "mol_batch_size": 2,
        "num_workers": 0,
    }
    score_receipt = build_score_pool_alignment_input(
        base_index,
        candidate_receipt,
        data_path=data_path,
        graph_cache_path=Path(graph_receipt["directory"]),
        settings=score_settings,
        tokenizer_config=TOKENIZER_CONFIG,
    )
    score_input_path = tmp_path / "score_pool_training_input.json"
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
        base_index, warmup_end=5, refresh_period=5, negative_count=16, top_pool_size=32, hard_count=8,
    )
    training_dataset = CandidateAlignDataset(
        ordered_base,
        adapter,
        dataset_manifest_sha256=manifest_sha,
        negative_count=16,
        seed=42,
        graph_cache_size=1,
    )

    run_dir = tmp_path / "run"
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
        num_workers=0,
        negative_count=16,
        top_pool_size=32,
        hard_count=8,
        strict_cuda=False,
    )
    model = small_model()
    train_loader = DataLoader(training_dataset, batch_size=3, shuffle=False, collate_fn=candidate_align_collate_fn)
    val_loader = DataLoader(ordered_base, batch_size=3, shuffle=False, collate_fn=align_collate_fn)
    trainer = ScorePoolCandidateTrainerAlign(
        model,
        train_loader,
        val_loader,
        torch.device("cpu"),
        save_dir=str(stage_dir),
        candidate_loss_weight=2.0,
        score_pool_refresher=refresher,
        score_pool_refresh_root=run_dir / "score_pool_refresh",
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
    assert len(stage["candidate_training"]["epochs"]) == 7
    assert [record["epoch"] for record in stage["candidate_training"]["epochs"]] == list(range(1, 8))
    assert len(stage["score_pool_training"]["refreshes"]) == 1
    attempt = stage["score_pool_training"]["refreshes"][0]
    assert attempt["source_epoch"] == 5
    assert attempt["applicable_epoch_start"] == 6
    assert attempt["applicable_epoch_end"] == 10
    assert trainer.score_pool_index.pool_for_epoch(6) is not None
    assert trainer.score_pool_index.pool_for_epoch(7) is not None

    forward_receipt_path = run_dir / "score_pool_refresh" / "source_epoch005_epochs006-010" / "forward_receipt.json"
    forward_receipt = json.loads(forward_receipt_path.read_text(encoding="utf-8"))
    assert forward_receipt["model_state_tensor_sha256"] == attempt["model_state_tensor_sha256"]
    assert forward_receipt["score_scale"] == attempt["score_scale"]
    assert forward_receipt["state"] == "complete"
    assert Path(attempt["installed_receipt"]["path"]).is_file()

    audited, hashes = audit_score_pool_training(
        stage_dir,
        stage,
        candidate_input_path,
        candidate_settings,
        seed=42,
        batch_size=3,
        data_path=data_path,
        counts=counts,
        exclusions=[],
        score_pool_input_path=score_input_path,
        score_pool_settings=score_settings,
        runtime_config_path=config_path,
        runtime_config_sha256=_sha(config_path),
        tokenizer_config=TOKENIZER_CONFIG,
    )
    assert audited["state"] == "verified_full_score_pool_replay"
    assert audited["epochs"] == 7
    assert audited["refresh_count"] == 1
    assert audited["candidate_training"]["warmup_uniform_replayed"] is True
    assert audited["candidate_training"]["score_pool_sampling_replayed"] is True
    assert str(score_input_path.resolve()) in hashes
