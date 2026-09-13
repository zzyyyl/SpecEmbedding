"""Integration checks for the A23 formal bridge and fail-closed audit gates.

The bridge tests use a complete synthetic parent contract under ``tmp_path``.
They never depend on a local A12 installation, execute the child runner, load
a checkpoint for inference, or read a test prediction.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

import diagnose_weight_averaging_terminal as terminal
import run_weight_averaged_alignment as runner
from SpecEmbedding.utils import optimization_audit as audit
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, tensor_sha256
from SpecEmbedding.utils.weight_averaging import state_tensor_sha256


def _sha(path):
    return runner.sha256_file(Path(path))


def _synthetic_parent(tmp_path):
    parent_root = tmp_path / "parent"
    alignment = parent_root / "alignment42_topk256"
    alignment.mkdir(parents=True)
    source_dir = tmp_path / "raw_source"
    source_dir.mkdir()
    source_tsv = source_dir / "MassSpecGym1.5.tsv"
    legacy_tsv = source_dir / "legacy.tsv"
    source_tsv.write_bytes(b"synthetic massspecgym v1.5 source\n")
    legacy_tsv.write_bytes(b"synthetic legacy source\n")
    prepared_data = tmp_path / "prepared_data"
    prepared_data.mkdir()
    prepared_index = tmp_path / "prepared_validation.pt"
    prepared_index.write_bytes(b"synthetic validation index\n")
    graph_cache = tmp_path / "validation_graph_cache"
    graph_cache.mkdir()
    candidate = tmp_path / "candidate_training_metadata.pkl"
    candidate.write_bytes(b"synthetic natural candidate metadata\n")
    checkpoint = alignment / "best_model_stage2.pth"
    checkpoint.write_bytes(b"synthetic selected checkpoint\n")

    runtime = {
        "general": {
            "seed": 42, "device": "cuda:0", "save_dir": str(parent_root / "checkpoints"),
        },
        "data": {
            "cache_path": str(parent_root / "a12_cache"),
            "pubchem_cache_path": str(parent_root / "a12_pubchem"),
        },
        "model": {
            "type": "gine",
            "mol_encoder": {"graph_policy": "rdkit_sanitized"},
        },
        "train": {
            "align": {
                "batch_size": 128,
                "batching": "mass_blocks",
                "mass_block_size": 32,
                "metric_for_best": "validation_top1_then_mrr",
                "candidate_supervision": {
                    "enabled": True,
                    "negative_count": 16,
                    "loss_weight": 2.0,
                    "pool_cache_size": 128,
                    "graph_cache_size": 10000,
                },
            },
        },
        "fulltrain": {
            "expected_counts": {"train": 194119, "val": 19429, "test": 17556},
            "exclude_val_query_indices": [7686, 7687, 7688, 8464, 8465, 8466],
            "v15": {"alignment_seed": 42},
        },
    }
    runtime_path = parent_root / "runtime_params.yaml"
    runtime_path.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")

    selection = {
        "checkpoint_sha256": _sha(checkpoint),
        "fulltrain_audit": {"formal_fulltrain": True},
        "training_config": runtime["train"]["align"],
        "model_config": runtime["model"],
    }
    selection_path = alignment / "alignment_selection.json"
    selection_path.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest = {
        "git_commit": "synthetic-parent-source",
        "runtime_config": runtime,
        "prepared_input": {"directory": str(prepared_data)},
        "prepared_validation": {"path": str(prepared_index)},
        "validation_graph_cache": {"directory": str(graph_cache)},
        "inputs": {
            "MassSpecGym1.5.tsv": {"path": str(source_tsv), "sha256": _sha(source_tsv)},
            "legacy_tsv": {"path": str(legacy_tsv), "sha256": _sha(legacy_tsv)},
            "training_candidates": {"path": str(candidate), "sha256": _sha(candidate)},
        },
    }
    manifest_path = parent_root / "inputs_and_commands.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    audit_path = tmp_path / "a12_audit.json"
    audit_payload = {
        "run": str(parent_root),
        "source_commit": "synthetic-parent-source",
        "state": "complete_validation_audit",
        "selected_epoch": 22,
        "full_epoch_counts": {"train": 194119, "val": 19423},
        "training_batching": "mass_blocks",
        "test_evaluated_by_this_audit": False,
        "candidate_training": {
            "state": "verified_full_candidate_replay",
            "queries_per_epoch": 194119,
            "negative_sampling_replayed": True,
        },
    }
    audit_path.write_text(json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    decision_path = tmp_path / "a12_decision.json"
    decision_payload = {
        "state": "complete_finalization",
        "decisions": {
            "a12": {
                "state": "final_decision",
                "run": str(parent_root),
                "promoted": True,
                "selected_epoch": 22,
                "checkpoint_sha256": _sha(checkpoint),
                "selection_sha256": _sha(selection_path),
                "audit": str(audit_path),
                "audit_sha256": _sha(audit_path),
                "test_used": False,
                "all_audited_candidate_review": {"test_used_for_decision": False},
            },
        },
    }
    decision_path.write_text(json.dumps(decision_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "root": parent_root,
        "runtime": runtime,
        "checkpoint": checkpoint,
        "checkpoint_sha256": _sha(checkpoint),
        "selection": selection_path,
        "selection_sha256": _sha(selection_path),
        "audit": audit_path,
        "audit_sha256": _sha(audit_path),
        "decision": decision_path,
        "decision_sha256": _sha(decision_path),
        "prepared_data": prepared_data,
        "graph_cache": graph_cache,
    }


def _patch_identity(monkeypatch, bundle):
    monkeypatch.setattr(runner, "A12_CHECKPOINT_SHA256", bundle["checkpoint_sha256"])
    monkeypatch.setattr(runner, "A12_SELECTION_SHA256", bundle["selection_sha256"])
    monkeypatch.setattr(runner, "A12_AUDIT_SHA256", bundle["audit_sha256"])
    monkeypatch.setattr(runner, "A12_DECISION_SHA256", bundle["decision_sha256"])
    monkeypatch.setattr(runner, "A12_SOURCE_COMMIT", "synthetic-parent-source")


def _formal_args(config_path, output, bundle):
    return runner._resolved(runner._parser().parse_args([
        "--config", str(config_path), "--fresh-parent-output", str(bundle["root"]),
        "--parent-audit", str(bundle["audit"]), "--parent-decision", str(bundle["decision"]),
        "--output", str(output), "--device", "cuda:0", "--gpu", "0",
    ]))


def _a23_config(tmp_path, bundle, runtime_root):
    config = copy.deepcopy(bundle["runtime"])
    config["general"]["save_dir"] = str(tmp_path / "checkpoints")
    independent_runtime = runtime_root / "a23_integration_test"
    config["data"]["cache_path"] = str(independent_runtime / "train_cache")
    config["data"]["pubchem_cache_path"] = str(independent_runtime / "pubchem_cache")
    config["train"]["align"]["weight_averaging"] = {
        "enabled": True, "stage": "stage2", "window_size": 5,
    }
    path = tmp_path / "params_a23.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path, config


def test_formal_preflight_uses_complete_runner_and_pinned_parent(tmp_path, monkeypatch):
    bundle = _synthetic_parent(tmp_path)
    runtime_root = tmp_path / "runtime_root"
    config_path, config = _a23_config(tmp_path, bundle, runtime_root)
    monkeypatch.setenv("SPECEMBEDDING_RUNTIME_ROOT", str(runtime_root))
    _patch_identity(monkeypatch, bundle)
    child_manifest = {
        "git_commit": "a23-test-source",
        "source_config": str(config_path),
        "source_config_sha256": runner.sha256_file(config_path),
        "runtime_config": copy.deepcopy(config),
        "prepared_input": {"directory": str(bundle["prepared_data"])},
        "inputs": {
            "baseline_checkpoint": {
                "path": str(bundle["checkpoint"]),
                "sha256": bundle["checkpoint_sha256"],
            },
        },
        "device": "cuda:0", "gpu_pool": {"0": "GPU-test-0"},
        "validation_graph_cache": {"directory": str(bundle["graph_cache"])},
        "prepared_validation": {"queries": 19423},
    }

    def fake_run(command, **kwargs):
        assert str(command[1]).endswith("run_massspecgym_v15.py")
        assert "train_align.py" not in " ".join(map(str, command))
        assert "--gpus" in command and "--gpu" not in command
        assert command[-1] == "--dry-run"
        return SimpleNamespace(returncode=0, stdout=json.dumps(child_manifest), stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner, "_git_receipt", lambda: {
        "root": str(runner.ROOT), "commit": "a23-test-source", "status": "",
    })
    manifest, command, _ = runner._build_formal_preflight(
        _formal_args(config_path, tmp_path / "formal", bundle)
    )

    assert command[1].endswith("run_massspecgym_v15.py")
    assert manifest["parent"]["root"] == str(bundle["root"])
    assert manifest["parent"]["checkpoint_sha256"] == bundle["checkpoint_sha256"]
    assert manifest["parent"]["selection_sha256"] == bundle["selection_sha256"]
    assert manifest["parent"]["a12_audit_sha256"] == bundle["audit_sha256"]
    assert manifest["parent"]["a12_decision_sha256"] == bundle["decision_sha256"]
    assert manifest["formal_runner"]["inputs"]["baseline_checkpoint"]["sha256"] == bundle["checkpoint_sha256"]

    cli_output = tmp_path / "cli_formal"
    assert runner.main([
        "--config", str(config_path), "--fresh-parent-output", str(bundle["root"]),
        "--parent-audit", str(bundle["audit"]), "--parent-decision", str(bundle["decision"]),
        "--output", str(cli_output), "--device", "cuda:0", "--gpu", "0",
        "--write-preflight",
    ]) == 0
    assert (cli_output.parent / f"{cli_output.name}.preflight.json").is_file()


def test_formal_preflight_rejects_scientific_recipe_mutation(tmp_path, monkeypatch):
    bundle = _synthetic_parent(tmp_path)
    runtime_root = tmp_path / "runtime_root"
    config_path, config = _a23_config(tmp_path, bundle, runtime_root)
    monkeypatch.setenv("SPECEMBEDDING_RUNTIME_ROOT", str(runtime_root))
    _patch_identity(monkeypatch, bundle)
    config["train"]["align"]["candidate_supervision"]["loss_weight"] = 1.0
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate CE|runtime differs"):
        runner._build_formal_preflight(_formal_args(config_path, tmp_path / "reject", bundle))


def test_selected_checkpoint_must_contain_the_recorded_mean(tmp_path):
    mean_state = {"weight": torch.tensor([2.0]), "logit_scale": torch.tensor(2.0)}
    raw_state = {"weight": torch.tensor([1.0]), "logit_scale": torch.tensor(1.0)}
    path = tmp_path / "best_model_stage2.pth"
    torch.save(raw_state, path)
    with pytest.raises(ValueError, match="fixed-window mean state"):
        audit._verify_weight_averaged_selected_checkpoint(
            path, state_tensor_sha256(mean_state), runner.sha256_file(path),
        )


def _snapshot_payload(index, expected_index, state_sha, artifact):
    scores = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float32)
    ranks = torch.tensor([1, 1], dtype=torch.int64)
    return {
        "protocol": PROTOCOL,
        "validation_index_binding": expected_index,
        "model_state_binding": {
            "state_tensor_sha256": state_sha, "checkpoint_kind": "fixed_window_mean",
            "epoch": 1, "artifact": artifact,
        },
        "raw_query_indices": list(index["raw_query_indices"]),
        "scores": scores, "ranks": ranks,
        "metrics": {"queries": 2},
        "retrieval_binding": {
            "queries": 2,
            "raw_query_indices_sha256": tensor_sha256(index["raw_query_indices"]),
            "candidate_indices_sha256": tensor_sha256(index["candidate_indices"]),
            "positive_mask_sha256": tensor_sha256(index["positive_mask"]),
            "scores_sha256": tensor_sha256(scores), "ranks_sha256": tensor_sha256(ranks),
        },
    }


def test_validation_snapshot_rejects_metadata_index_mismatch(tmp_path):
    index = {
        "protocol": PROTOCOL, "raw_query_indices": [0, 1],
        "candidate_indices": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        "positive_mask": torch.tensor([[True, False], [False, True]]),
    }
    expected_index = {"path": "/tmp/validation.pt", "sha256": "a" * 64}
    path = tmp_path / "validation.pt"
    torch.save(_snapshot_payload(index, expected_index, "b" * 64, "validation_retrieval/stage2_epoch001.pt"), path)
    payload = audit._audit_weight_averaged_snapshot(
        path, index, expected_index, "b" * 64,
        kind="fixed_window_mean", epoch=1, artifact="validation_retrieval/stage2_epoch001.pt",
    )
    assert payload["metrics"]["queries"] == 2
    bad = _snapshot_payload(index, {"path": "/tmp/other.pt", "sha256": "c" * 64},
                            "b" * 64, "validation_retrieval/stage2_epoch001.pt")
    torch.save(bad, path)
    with pytest.raises(ValueError, match="index binding"):
        audit._audit_weight_averaged_snapshot(
            path, index, expected_index, "b" * 64,
            kind="fixed_window_mean", epoch=1, artifact="validation_retrieval/stage2_epoch001.pt",
        )


def test_fake_incomplete_original_audit_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "audit_optimization_run", lambda _run: {
        "state": "incomplete", "test_evaluated_by_this_audit": False,
    })
    with pytest.raises(ValueError, match="Underlying optimization audit"):
        audit.audit_weight_averaged_optimization_run(tmp_path)


def test_terminal_top1_flips_ignore_uncovered_queries():
    assert terminal.top1_hit_flips([0, 1, 2], [0, 1, 1]) == 1
    assert terminal.top1_hit_flips([0, 0], [0, 0]) == 0
