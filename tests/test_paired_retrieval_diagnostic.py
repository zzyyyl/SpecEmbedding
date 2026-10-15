"""Synthetic CPU coverage for the saved-score paired retrieval diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from SpecEmbedding.utils.massspecgym_v15 import identity
from SpecEmbedding.utils.paired_retrieval_diagnostic import (
    audit_paired_retrieval_margins,
    write_paired_retrieval_diagnostic,
)
from SpecEmbedding.utils.retrieval_validation import (
    PROTOCOL,
    AlignmentRetrievalValidator,
    build_validation_index,
    retrieval_metrics,
    tensor_sha256,
)


def _file_record(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _fixture(tmp_path: Path):
    index_path = tmp_path / "validation_index.pt"
    fresh_path = tmp_path / "baseline_epoch000.pt"
    selected_path = tmp_path / "stage2_epoch003.pt"
    parent_checkpoint_path = tmp_path / "parent_checkpoint.pth"
    selected_checkpoint_path = tmp_path / "selected_checkpoint.pth"
    for path, payload in (
        (index_path, b"synthetic index"),
        (fresh_path, b"synthetic parent score snapshot"),
        (selected_path, b"synthetic selected score snapshot"),
        (parent_checkpoint_path, b"synthetic parent checkpoint"),
        (selected_checkpoint_path, b"synthetic selected checkpoint"),
    ):
        path.write_bytes(payload)

    candidate_indices = torch.tensor(
        [
            [0, 1, 2, 3, -1],
            [1, 3, -1, -1, -1],
            [0, 2, -1, -1, -1],
            [0, 1, -1, -1, -1],
        ],
        dtype=torch.long,
    )
    source_positions = torch.tensor(
        [
            [0, 1, 3, 4, -1],
            [0, 2, -1, -1, -1],
            [1, 5, -1, -1, -1],
            [2, 4, -1, -1, -1],
        ],
        dtype=torch.long,
    )
    positive_mask = torch.tensor(
        [
            [True, False, True, False, False],
            [False, False, False, False, False],
            [True, True, False, False, False],
            [True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    raw_query_indices = torch.tensor([4, 7, 10, 12], dtype=torch.long)
    validation_index = {
        "protocol": PROTOCOL,
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "raw_query_indices": raw_query_indices,
        "mol_smiles": ("target", "wrong", "target_alias", "other"),
        "mol_identity_2d": ("TARGET", "WRONG", "TARGET", "OTHER"),
        "query_target_identity_2d": ("TARGET", "MISSING", "TARGET", "TARGET"),
        "sequences": [
            {"smiles": "target"},
            {"smiles": "absent"},
            {"smiles": "target_alias"},
            {"smiles": "target"},
        ],
    }

    parent_scores = torch.tensor(
        [
            [0.6, 0.9, 0.5, 0.4, 99.0],
            [0.2, 0.8, 99.0, 99.0, 99.0],
            [0.4, 0.7, 99.0, 99.0, 99.0],
            [0.5, 0.5, 99.0, 99.0, 99.0],
        ],
        dtype=torch.float32,
    )
    selected_scores = torch.tensor(
        [
            [0.95, 0.3, 0.8, 0.2, -99.0],
            [0.1, 0.6, -99.0, -99.0, -99.0],
            [0.4, 0.4, -99.0, -99.0, -99.0],
            [0.5, 0.5, -99.0, -99.0, -99.0],
        ],
        dtype=torch.float32,
    )
    valid = candidate_indices >= 0
    parent_metrics, parent_ranks = retrieval_metrics(parent_scores, positive_mask, valid)
    selected_metrics, selected_ranks = retrieval_metrics(selected_scores, positive_mask, valid)

    index_sha = _file_record(index_path)["sha256"]

    def snapshot(path: Path, scores: torch.Tensor, ranks: torch.Tensor, checkpoint_sha: str, epoch: int):
        return {
            "protocol": PROTOCOL,
            "scores": scores,
            "ranks": ranks,
            "raw_query_indices": raw_query_indices,
            "validation_index_binding": {"sha256": index_sha},
            "retrieval_binding": {
                "queries": len(raw_query_indices),
                "raw_query_indices_sha256": tensor_sha256(raw_query_indices),
                "candidate_indices_sha256": tensor_sha256(candidate_indices),
                "positive_mask_sha256": tensor_sha256(positive_mask),
                "scores_sha256": tensor_sha256(scores),
                "ranks_sha256": tensor_sha256(ranks),
            },
        }

    parent_checkpoint = _file_record(parent_checkpoint_path)
    selected_checkpoint = _file_record(selected_checkpoint_path)
    binding = {
        "selected_epoch": 3,
        "seed": 42,
        "score_scale_config": {
            "parent": {
                "temperature": 1.0,
                "normalization": "none",
                "score_transform": "identity",
                "scale_controlled": True,
            },
            "selected": {
                "temperature": 1.0,
                "normalization": "none",
                "score_transform": "identity",
                "scale_controlled": True,
            },
        },
        "validation_index": _file_record(index_path),
        "fresh_snapshot": {
            **_file_record(fresh_path),
            "epoch": 0,
            "checkpoint_sha256": parent_checkpoint["sha256"],
        },
        "selected_snapshot": {
            **_file_record(selected_path),
            "epoch": 3,
            "checkpoint_sha256": selected_checkpoint["sha256"],
        },
        "parent_checkpoint": parent_checkpoint,
        "selected_checkpoint": selected_checkpoint,
    }
    return {
        "index": validation_index,
        "fresh": snapshot(fresh_path, parent_scores, parent_ranks, parent_checkpoint["sha256"], 0),
        "selected": snapshot(selected_path, selected_scores, selected_ranks, selected_checkpoint["sha256"], 3),
        "binding": binding,
        "parent_ranks": parent_ranks,
        "selected_ranks": selected_ranks,
        "parent_metrics": parent_metrics,
        "selected_metrics": selected_metrics,
    }


def test_paired_margin_rows_keep_aliases_missing_candidates_padding_and_ties(tmp_path, monkeypatch):
    inputs = _fixture(tmp_path)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("must not load a model/checkpoint"))

    result = audit_paired_retrieval_margins(
        inputs["index"], inputs["fresh"], inputs["selected"],
        binding=inputs["binding"], expected_queries=4,
    )

    rows = result["per_query"]
    assert len(rows) == result["summary"]["queries"] == 4
    assert [row["raw_query_index"] for row in rows] == [4, 7, 10, 12]

    # Both identity aliases are positives; the largest identity score supplies
    # the margin, while the exact target SMILES score remains its own field.
    assert rows[0]["target_identity_2d"] == "TARGET"
    assert rows[0]["parent_target_identity_max_score"] == pytest.approx(0.6)
    assert rows[0]["parent_max_wrong_identity_score"] == pytest.approx(0.9)
    assert rows[0]["parent_margin"] == pytest.approx(-0.3)
    assert rows[0]["selected_target_identity_max_score"] == pytest.approx(0.95)
    assert rows[0]["selected_max_wrong_identity_score"] == pytest.approx(0.3)
    assert rows[0]["selected_margin"] == pytest.approx(0.65)
    assert rows[0]["exact_target_smiles_score_parent"] == pytest.approx(0.6)
    assert rows[0]["exact_target_smiles_score_selected"] == pytest.approx(0.95)
    assert rows[0]["top1_transition"] == "gained"
    assert rows[0]["rank_delta_selected_minus_parent"] == -1

    # The target is not in this candidate pool. It remains in the denominator,
    # reports the strongest wrong identity, and leaves the margin undefined.
    assert rows[1]["target_identity_2d"] == "MISSING"
    assert rows[1]["selected_target_identity_max_score"] is None
    assert rows[1]["selected_max_wrong_identity_score"] == pytest.approx(0.6)
    assert rows[1]["selected_margin"] is None
    assert rows[1]["selected_margin_undefined_reason"] == "target_identity_missing_from_candidate_pool"
    assert rows[1]["selected_rank"] == 0

    # With only target-identity aliases there is no wrong-identity candidate.
    assert rows[2]["selected_target_identity_max_score"] == pytest.approx(0.4)
    assert rows[2]["selected_max_wrong_identity_score"] is None
    assert rows[2]["selected_margin"] is None
    assert rows[2]["selected_margin_undefined_reason"] == "no_wrong_identity_candidate"

    # Padding scores are deliberately extreme and must not enter the margin.
    # A tie between the positive and negative score keeps the exact saved-score
    # rank returned by retrieval_metrics/audit_rank_migration.
    assert rows[3]["parent_rank"] == int(inputs["parent_ranks"][3])
    assert rows[3]["selected_rank"] == int(inputs["selected_ranks"][3])
    assert rows[3]["selected_margin"] == pytest.approx(0.0)
    assert rows[3]["selected_rank"] in {1, 2}
    assert result["summary"]["margin_counts"] == {
        "parent_defined": 2,
        "selected_defined": 2,
        "paired_defined": 2,
    }
    assert result["summary"]["selection_or_promotion"] is False
    assert result["summary"]["margin_comparability"]["raw_margin_delta_comparable"] is True


def test_paired_margin_rejects_query_order_and_candidate_binding_mismatch(tmp_path):
    inputs = _fixture(tmp_path)
    bad_fresh = dict(inputs["fresh"])
    bad_fresh["raw_query_indices"] = torch.tensor([7, 4, 10, 12], dtype=torch.long)
    bad_fresh["retrieval_binding"] = dict(bad_fresh["retrieval_binding"])
    bad_fresh["retrieval_binding"]["raw_query_indices_sha256"] = tensor_sha256(
        bad_fresh["raw_query_indices"]
    )
    with pytest.raises(ValueError, match="query order/coverage"):
        audit_paired_retrieval_margins(
            inputs["index"], bad_fresh, inputs["selected"],
            binding=inputs["binding"], expected_queries=4,
        )

    bad_index = dict(inputs["index"])
    changed_candidates = inputs["index"]["candidate_indices"].clone()
    changed_candidates[0, 0], changed_candidates[0, 2] = (
        changed_candidates[0, 2].clone(), changed_candidates[0, 0].clone()
    )
    bad_index["candidate_indices"] = changed_candidates
    # Keep labels and source positions untouched to make this a clean candidate
    # binding mismatch rather than an independently malformed index.
    with pytest.raises(ValueError, match="candidate_indices_sha256"):
        audit_paired_retrieval_margins(
            bad_index, inputs["fresh"], inputs["selected"],
            binding=inputs["binding"], expected_queries=4,
        )


def test_paired_margin_rejects_wrong_checkpoint_sha_binding(tmp_path):
    inputs = _fixture(tmp_path)
    wrong_binding = dict(inputs["binding"])
    wrong_binding["parent_checkpoint"] = dict(wrong_binding["parent_checkpoint"])
    wrong_binding["parent_checkpoint"]["sha256"] = "0" * 64

    with pytest.raises(ValueError, match="parent_checkpoint artifact fingerprint changed"):
        audit_paired_retrieval_margins(
            inputs["index"], inputs["fresh"], inputs["selected"],
            binding=wrong_binding, expected_queries=4,
        )


def test_writer_emits_full_jsonl_and_exclusive_sha_receipt(tmp_path):
    inputs = _fixture(tmp_path)
    result = audit_paired_retrieval_margins(
        inputs["index"], inputs["fresh"], inputs["selected"],
        binding=inputs["binding"], expected_queries=4,
    )

    output = tmp_path / "diagnostic"
    receipt = write_paired_retrieval_diagnostic(result, output)
    records = [json.loads(line) for line in (output / "per_query.jsonl").read_text().splitlines()]
    assert len(records) == 4
    assert receipt["per_query_file"]["sha256"] == hashlib.sha256(
        (output / "per_query.jsonl").read_bytes()
    ).hexdigest()
    saved_summary = json.loads((output / "summary.json").read_text())
    assert saved_summary["per_query_file"]["rows"] == 4
    assert receipt["summary_file"]["sha256"] == hashlib.sha256(
        (output / "summary.json").read_bytes()
    ).hexdigest()
    with pytest.raises(FileExistsError):
        write_paired_retrieval_diagnostic(result, output)


class _TinyProductionPathModel:
    """Deterministic encoder stub for exercising the real validator save path."""

    def __init__(self, variant: int):
        self.variant = variant
        self.molecule_batches = 0
        self.spectrum_batches = 0

    def eval(self):
        return self

    def encode_mol(self, graphs, *, normalize=True):
        self.molecule_batches += 1
        vectors = torch.stack([
            graphs.x[int(start):int(end)].float().mean(dim=0)
            for start, end in zip(graphs.ptr[:-1], graphs.ptr[1:], strict=True)
        ])
        return F.normalize(vectors + 0.1, dim=-1) if normalize else vectors + 0.1

    def encode_spec(self, mz, intensity, mask, *, normalize=True):
        self.spectrum_batches += 1
        valid = ~mask
        safe_mz = mz.masked_fill(~valid, 0.0)
        safe_intensity = intensity.masked_fill(~valid, 0.0)
        count = valid.sum(dim=1).clamp_min(1)
        vectors = torch.stack([
            safe_intensity.sum(dim=1),
            (safe_mz * safe_intensity).sum(dim=1) / 100.0,
            safe_mz.sum(dim=1) / count / 100.0,
            mz[:, 0] / 100.0,
            intensity[:, 0],
            torch.ones(len(mz), dtype=mz.dtype, device=mz.device),
        ], dim=1)
        vectors = torch.roll(vectors, shifts=self.variant, dims=1)
        return F.normalize(vectors, dim=-1) if normalize else vectors


def _production_spectrum(smiles: str):
    from matchms import Spectrum

    return Spectrum(
        mz=np.asarray([30.0, 40.0], dtype=np.float32),
        intensities=np.asarray([0.3, 1.0], dtype=np.float32),
        metadata={"smiles": smiles, "precursor_mz": 80.0, "identity_2d": identity(smiles)},
        metadata_harmonization=False,
    )


def test_production_index_and_validator_bind_diagnostic_scores_without_extra_encoding(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        raw = [_production_spectrum(value) for value in ("CCO", "CCN", "CCCC")]
        candidates = {
            "CCO": ["CCC", "OCC", "CCO"],
            "CCN": ["CCC"],
            "CCCC": ["CCO", "CCCC"],
        }
        index = build_validation_index(
            raw,
            candidates,
            exclusions=[],
            rejections={},
            tokenizer_config={"max_len": 4, "show_progress_bar": False},
        )
        assert index["protocol"] == PROTOCOL
        assert index["candidate_indices"].shape == (3, 3)
        assert index["positive_mask"][0].tolist() == [False, True, True]

        index_path = tmp_path / "validation_index.pt"
        torch.save(index, index_path)
        index_record = _file_record(index_path)
        output_dir = tmp_path / "validator_snapshots"
        output_dir.mkdir()
        settings = SimpleNamespace(
            mol_batch_size=4,
            spec_batch_size=2,
            num_workers=0,
            top_k=(1, 5, 10, 20),
        )

        def run_validator(stage: str, epoch: int, variant: int):
            checkpoint_path = tmp_path / f"{stage}_checkpoint.bin"
            checkpoint_path.write_bytes(f"synthetic checkpoint state {stage}".encode())
            checkpoint = _file_record(checkpoint_path)
            state_sha = hashlib.sha256(f"synthetic tensor state {variant}".encode()).hexdigest()
            validator = AlignmentRetrievalValidator(
                index,
                settings,
                output_dir,
                index_binding={"sha256": index_record["sha256"]},
            )
            validator.bind_model_state(
                state_sha,
                checkpoint_kind="synthetic",
                epoch=epoch,
                artifact=str(checkpoint_path),
            )
            model = _TinyProductionPathModel(variant)
            validator(model, "cpu", epoch, stage)
            snapshot_path = output_dir / f"{stage}_epoch{epoch:03d}.pt"
            snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
            return snapshot_path, snapshot, checkpoint, state_sha, model

        fresh_path, fresh, parent_checkpoint, parent_state_sha, parent_model = run_validator(
            "baseline", 0, 0
        )
        selected_path, selected, selected_checkpoint, selected_state_sha, selected_model = run_validator(
            "stage2", 3, 1
        )

        for snapshot in (fresh, selected):
            retrieval_binding = snapshot["retrieval_binding"]
            assert retrieval_binding["candidate_indices_sha256"] == tensor_sha256(index["candidate_indices"])
            assert retrieval_binding["positive_mask_sha256"] == tensor_sha256(index["positive_mask"])
            assert retrieval_binding["scores_sha256"] == tensor_sha256(snapshot["scores"])
            assert retrieval_binding["ranks_sha256"] == tensor_sha256(snapshot["ranks"])
            assert retrieval_binding["queries"] == 3
            assert snapshot["protocol"] == PROTOCOL
            assert snapshot["validation_index_binding"]["sha256"] == index_record["sha256"]

        encode_counts_before_diagnostic = (
            parent_model.molecule_batches,
            parent_model.spectrum_batches,
            selected_model.molecule_batches,
            selected_model.spectrum_batches,
        )
        binding = {
            "selected_epoch": 3,
            "seed": 42,
            "score_scale_config": {
                "parent": {
                    "temperature": 1.0,
                    "normalization": "l2",
                    "score_transform": "dot",
                    "scale_controlled": True,
                },
                "selected": {
                    "temperature": 1.0,
                    "normalization": "l2",
                    "score_transform": "dot",
                    "scale_controlled": True,
                },
            },
            "validation_index": index_record,
            "fresh_snapshot": {
                **_file_record(fresh_path),
                "epoch": 0,
                "checkpoint_sha256": parent_checkpoint["sha256"],
            },
            "selected_snapshot": {
                **_file_record(selected_path),
                "epoch": 3,
                "checkpoint_sha256": selected_checkpoint["sha256"],
            },
            "parent_checkpoint": {
                **parent_checkpoint,
                "state_tensor_sha256": parent_state_sha,
            },
            "selected_checkpoint": {
                **selected_checkpoint,
                "state_tensor_sha256": selected_state_sha,
            },
        }
        result = audit_paired_retrieval_margins(
            index, fresh, selected, binding=binding, expected_queries=3
        )

        assert len(result["per_query"]) == 3
        assert [row["raw_query_index"] for row in result["per_query"]] == [0, 1, 2]
        assert result["summary"]["requires_completed_independent_audit"] is True
        assert result["summary"]["checkpoint_association_independently_proven_here"] is False
        assert result["summary"]["selection_or_promotion"] is False
        assert encode_counts_before_diagnostic == (
            parent_model.molecule_batches,
            parent_model.spectrum_batches,
            selected_model.molecule_batches,
            selected_model.spectrum_batches,
        )
    finally:
        torch.set_num_threads(old_threads)
