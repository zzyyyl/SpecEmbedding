import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import torch
import yaml

import run_massspecgym_v15 as runner
from SpecEmbedding.config import ConfigObject, config
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import prepare_dataset, prepared_source, write_json
from SpecEmbedding.utils.retrieval_validation import (
    prepare_validation_index,
    prepared_validation_input,
    validation_index_receipt,
)

_GUARD = {
    "limits_verified": True,
    "rlimit_as_bytes": {"registered": 64 * 1024**4},
    "rlimit_data_bytes": {"registered": 32 * 1024**3},
}
_SOURCE = {"git_commit": "synthetic", "worktree_clean": True, "files": {},
           "source_config": {"path": "/tmp/params.yaml", "bytes": 1, "sha256": "c" * 64}}


def _tiny_prepared_bundle(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    rows = []
    for index, (fold, smiles) in enumerate(
        [("train", "CCO"), ("train", "CCN"), ("val", "CCC"), ("val", "CO"), ("test", "CN")]
    ):
        rows.append({
            "identifier": f"ID{index}", "fold": fold, "smiles": smiles, "mzs": "10,20",
            "intensities": "0.5,1", "precursor_mz": 50.0, "parent_mass": 49.0,
            "collision_energy": 10.0,
        })
    frame = pd.DataFrame(rows)
    (source / "MassSpecGym1.5.tsv").write_text(frame.to_csv(sep="\t", index=False))
    legacy = tmp_path / "legacy.tsv"
    legacy.write_text(frame.to_csv(sep="\t", index=False))
    candidates = {smiles: [smiles] for smiles in frame["smiles"].unique()}
    for kind in ("mass", "formula"):
        (source / f"MassSpecGym1.5_retrieval_candidates_{kind}.json").write_text(json.dumps(candidates))
    expected = {"train": 2, "val": 2, "test": 1}
    exclusions = [1]
    settings = ConfigObject({
        "sources": {path.name: sha256_file(path) for path in source.iterdir()},
        "graph_policy": "rdkit_sanitized", "audit_workers": 1,
    })
    prepared = tmp_path / "prepared"
    prepare_dataset(source, legacy, prepared, settings, expected, exclusions)
    prepared_binding = prepared_source(prepared, source, legacy, settings, expected, exclusions)
    index_path = tmp_path / "prepared_validation" / "mass_val_topk256.pt"
    index_path.parent.mkdir()
    tokenizer = config.data.tokenizer.to_dict()
    index = prepare_validation_index(prepared, expected, exclusions, tokenizer, workers=1)
    torch.save(index, index_path)
    write_json(index_path.with_suffix(".json"), validation_index_receipt(index, index_path))
    validation_binding = prepared_validation_input(index_path, prepared, expected, exclusions, tokenizer)
    return prepared, index_path, prepared_binding, validation_binding, expected, exclusions


def _runtime_config(*, metric="validation_top1_then_mrr"):
    return {
        "model": {"type": "gine"},
        "train": {"align": {
            "metric_for_best": metric,
            "candidate_supervision": {"enabled": True},
            "score_pool_training": {"enabled": False},
        }},
        "augmentation": {"prob": 0.0},
    }


def _manifest(prepared_binding=None, validation_binding=None, *, metric="validation_top1_then_mrr"):
    return {
        "git_commit": "synthetic",
        "source_config": "/tmp/params.yaml",
        "source_config_sha256": "c" * 64,
        "runtime_config": _runtime_config(metric=metric),
        "candidate_training_input": {
            "schema_version": 1,
            "settings": {"pool_size": 4, "candidate_order": "natural"},
            "provenance": {"sha256": "d" * 64, "source": "synthetic"},
        },
        "inputs": {"baseline_checkpoint": {"path": "/tmp/baseline.pth", "sha256": "b" * 64}},
        "prepared_input": prepared_binding,
        "prepared_validation": validation_binding,
        "validation_graph_cache": None,
        "stages": [{"name": name} for name in (
            "import_v15", "import_validation", "baseline_validation", "alignment42",
        )],
    }


def _cli_args(tmp_path, phase, manifest_sha256=None, *, prepared_data=None, validation_index=None):
    args = [
        "--source-dir", str(tmp_path / "source"), "--legacy-tsv", str(tmp_path / "legacy.tsv"),
        "--output-root", str(tmp_path / "run"), "--gpu", "0", "--device", "cuda:0",
        "--optimize-alignment", "--baseline-checkpoint", str(tmp_path / "baseline.pth"),
        "--molecule-input", "gine", "--prepared-data", str(prepared_data or tmp_path / "prepared"),
        "--prepared-validation-index", str(validation_index or tmp_path / "prepared_validation/mass_val_topk256.pt"),
        "--alignment-training-candidates", str(tmp_path / "candidates.json"),
        "--cpu-leaf-phase", phase,
    ]
    if manifest_sha256 is not None:
        args += ["--cpu-leaf-manifest-sha256", manifest_sha256]
    return args


def _install_synthetic_bindings(monkeypatch, manifest):
    monkeypatch.setattr(runner, "_cpu_leaf_guard_report", lambda: dict(_GUARD))
    monkeypatch.setattr(runner, "_cpu_leaf_source_binding", lambda _manifest=None: dict(_SOURCE))
    monkeypatch.setattr(runner, "preflight", lambda _args: manifest)


def _small_counts_config(monkeypatch, expected, exclusions):
    settings = config.to_dict()
    settings["fulltrain"]["expected_counts"] = expected
    settings["fulltrain"]["exclude_val_query_indices"] = exclusions
    monkeypatch.setattr(runner, "config", ConfigObject(settings))


def _write_manifest(output_root, manifest):
    output_root.mkdir(parents=True)
    path = output_root / "inputs_and_commands.json"
    write_json(path, manifest)
    return sha256_file(path)


def test_cpu_leaf_import_phases_call_real_importers_and_refuse_reuse(tmp_path, monkeypatch):
    prepared, index_path, prepared_binding, validation_binding, expected, exclusions = _tiny_prepared_bundle(tmp_path)
    _small_counts_config(monkeypatch, expected, exclusions)
    output_root = tmp_path / "run"
    manifest = _manifest(prepared_binding, validation_binding)
    manifest_sha = _write_manifest(output_root, manifest)
    _install_synthetic_bindings(monkeypatch, manifest)

    with patch.object(runner, "execute", side_effect=AssertionError("CPU leaf dispatched execute")), \
         patch.object(runner, "wait_for_gpu", side_effect=AssertionError("CPU leaf queried a GPU")), \
         patch.object(runner, "gpu_inventory", side_effect=AssertionError("CPU leaf queried GPU inventory")), \
         patch.object(torch.cuda, "is_available", side_effect=AssertionError("CPU leaf queried CUDA")), \
         patch.object(torch.cuda, "device_count", side_effect=AssertionError("CPU leaf queried CUDA")), \
         patch.object(runner.subprocess, "run", side_effect=AssertionError("CPU leaf spawned a stage")):
        assert runner.main(_cli_args(tmp_path, "preflight", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path) + ["--write-preflight"]) == 0
        assert runner.main(_cli_args(tmp_path, "import_v15", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0
        assert (output_root / "data/MassSpecGym/dataset_manifest.json").is_file()
        first = json.loads((output_root / "cpu_leaf_receipts/import_v15.json").read_text())
        assert first["state"] == "complete"
        assert first["preflight"]["sha256"] == manifest_sha

        assert runner.main(_cli_args(tmp_path, "import_validation", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0
        copied = output_root / "validation/mass_val_topk256.pt"
        assert copied.is_file()
        second = json.loads((output_root / "cpu_leaf_receipts/import_validation.json").read_text())
        assert second["state"] == "complete"
        assert second["result"]["audit"]["queries"] == 1

        previous = second["completed_at"]
        with pytest.raises(FileExistsError, match="existing CPU leaf phase receipt"):
            runner.main(_cli_args(tmp_path, "import_validation", manifest_sha, prepared_data=prepared,
                                  validation_index=index_path))
        assert json.loads((output_root / "cpu_leaf_receipts/import_validation.json").read_text())["completed_at"] == previous

    reused_root = tmp_path / "reuse_existing_output"
    reused_output = reused_root / "run"
    reused_manifest = _manifest(prepared_binding, validation_binding)
    reused_sha = _write_manifest(reused_output, reused_manifest)
    (reused_output / "data/MassSpecGym").mkdir(parents=True)
    _install_synthetic_bindings(monkeypatch, reused_manifest)
    with pytest.raises(FileExistsError, match="overwrite imported v1.5 dataset"):
        runner.main(_cli_args(reused_root, "import_v15", reused_sha, prepared_data=prepared,
                              validation_index=index_path))
    assert json.loads((reused_output / "cpu_leaf_receipts/import_v15.json").read_text())["state"] == "failed"


def test_cpu_leaf_preflight_phase_writes_bound_manifest_without_dispatch(tmp_path, monkeypatch):
    manifest = _manifest()
    _install_synthetic_bindings(monkeypatch, manifest)
    with patch.object(runner, "execute", side_effect=AssertionError("CPU leaf dispatched execute")):
        assert runner.main(_cli_args(tmp_path, "preflight") + ["--write-preflight"]) == 0
    output_root = tmp_path / "run"
    manifest_path = output_root / "inputs_and_commands.json"
    receipt = json.loads((output_root / "cpu_leaf_receipts/preflight.json").read_text())
    assert manifest_path.is_file()
    assert receipt["state"] == "complete"
    assert receipt["preflight"]["sha256"] == sha256_file(manifest_path)
    expected_runtime = yaml.safe_dump(manifest["runtime_config"], sort_keys=False).encode("utf-8")
    expected_candidates = (json.dumps(manifest["candidate_training_input"], ensure_ascii=False, indent=2)
                          + "\n").encode("utf-8")
    runtime_path = output_root / "runtime_params.yaml"
    candidates_path = output_root / "candidate_training_input.json"
    assert runtime_path.read_bytes() == expected_runtime
    assert candidates_path.read_bytes() == expected_candidates
    expected_artifacts = {
        "runtime_params.yaml": {"path": str(runtime_path), "bytes": len(expected_runtime),
                                 "sha256": sha256_file(runtime_path)},
        "candidate_training_input.json": {"path": str(candidates_path), "bytes": len(expected_candidates),
                                           "sha256": sha256_file(candidates_path)},
    }
    assert receipt["generated_artifacts"] == expected_artifacts

    changed = _manifest()
    changed_root = tmp_path / "existing_artifact/run"
    changed_sha = _write_manifest(changed_root, changed)
    (changed_root / "runtime_params.yaml").write_text("existing\n")
    _install_synthetic_bindings(monkeypatch, changed)
    with pytest.raises(FileExistsError, match="overwrite CPU leaf preflight artifact"):
        runner.main(_cli_args(tmp_path / "existing_artifact", "preflight", changed_sha))


def test_preflight_reload_preserves_runtime_and_candidate_bytes_across_import_phase(tmp_path, monkeypatch):
    prepared, index_path, prepared_binding, validation_binding, expected, exclusions = _tiny_prepared_bundle(tmp_path)
    _small_counts_config(monkeypatch, expected, exclusions)
    manifest = _manifest(prepared_binding, validation_binding)
    manifest["runtime_config"]["model"].update({"z_model_option": 2, "a_model_option": 1})
    manifest["runtime_config"]["train"]["align"].update({"z_nested_option": 2, "a_nested_option": 1})
    _install_synthetic_bindings(monkeypatch, manifest)

    with patch.object(runner, "execute", side_effect=AssertionError("CPU leaf dispatched execute")), \
         patch.object(runner, "wait_for_gpu", side_effect=AssertionError("CPU leaf queried a GPU")), \
         patch.object(runner, "gpu_inventory", side_effect=AssertionError("CPU leaf queried GPU inventory")), \
         patch.object(torch.cuda, "is_available", side_effect=AssertionError("CPU leaf queried CUDA")), \
         patch.object(torch.cuda, "device_count", side_effect=AssertionError("CPU leaf queried CUDA")), \
         patch.object(runner.subprocess, "run", side_effect=AssertionError("CPU leaf spawned a stage")):
        assert runner.main(_cli_args(tmp_path, "preflight", prepared_data=prepared,
                                     validation_index=index_path)) == 0

        output_root = tmp_path / "run"
        manifest_path = output_root / "inputs_and_commands.json"
        reloaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert list(reloaded_manifest["runtime_config"]) == ["model", "train", "augmentation"]
        assert list(reloaded_manifest["runtime_config"]["model"]) == ["type", "z_model_option", "a_model_option"]
        assert list(reloaded_manifest["candidate_training_input"]) == ["schema_version", "settings", "provenance"]
        assert list(reloaded_manifest["candidate_training_input"]["settings"]) == ["pool_size", "candidate_order"]

        manifest_sha = sha256_file(manifest_path)
        runtime_path = output_root / "runtime_params.yaml"
        candidates_path = output_root / "candidate_training_input.json"
        runtime_bytes = yaml.safe_dump(reloaded_manifest["runtime_config"], sort_keys=False).encode("utf-8")
        candidate_bytes = (json.dumps(reloaded_manifest["candidate_training_input"],
                                      ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        assert runtime_path.read_bytes() == runtime_bytes
        assert candidates_path.read_bytes() == candidate_bytes

        assert runner.main(_cli_args(tmp_path, "import_v15", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0

    imported = json.loads((output_root / "cpu_leaf_receipts/import_v15.json").read_text())
    assert imported["state"] == "complete"
    assert imported["generated_artifacts"]["runtime_params.yaml"]["sha256"] == sha256_file(runtime_path)
    assert imported["generated_artifacts"]["candidate_training_input.json"]["sha256"] == sha256_file(candidates_path)


def test_cpu_leaf_guard_and_manifest_bindings_fail_closed_without_gpu_dispatch(tmp_path, monkeypatch):
    manifest = _manifest()
    output_root = tmp_path / "run"
    manifest_sha = _write_manifest(output_root, manifest)
    monkeypatch.delenv("SPECEMBED_MEMORY_BUDGET_PROTOCOL", raising=False)
    preflight = patch.object(runner, "preflight", side_effect=AssertionError("preflight ran before guard"))
    with preflight:
        with pytest.raises(RuntimeError, match="accepted memory-budget wrapper"):
            runner.main(_cli_args(tmp_path, "audit_baseline", manifest_sha))
    assert not (output_root / "cpu_leaf_receipts").exists()

    from SpecEmbedding.utils import pairwise_resource_probe
    from SpecEmbedding.utils.task_memory_budget import MAIN_STARTTIME_ENV

    monkeypatch.setenv(MAIN_STARTTIME_ENV, runner.process_identity(os.getpid())["starttime"])
    monkeypatch.setattr(pairwise_resource_probe, "_require_protected_launch", lambda: dict(_GUARD))
    assert runner._cpu_leaf_guard_report() == _GUARD
    monkeypatch.setattr(pairwise_resource_probe, "_require_protected_launch", lambda: {
        "limits_verified": True,
        "rlimit_as_bytes": {"registered": 16 * 1024**3},
        "rlimit_data_bytes": {"registered": 4 * 1024**3},
    })
    with pytest.raises(RuntimeError, match="64 TiB AS / 32 GiB DATA"):
        runner._cpu_leaf_guard_report()

    _install_synthetic_bindings(monkeypatch, manifest)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        runner.main(_cli_args(tmp_path, "audit_baseline", "0" * 64))
    assert json.loads((output_root / "cpu_leaf_receipts/audit_baseline.json").read_text())["state"] == "failed"


def test_cpu_leaf_audits_preserve_selection_guards_and_pipeline_commands(tmp_path, monkeypatch):
    manifest = _manifest()
    output_root = tmp_path / "run"
    manifest_sha = _write_manifest(output_root, manifest)
    _install_synthetic_bindings(monkeypatch, manifest)
    assert runner.main(_cli_args(tmp_path, "preflight", manifest_sha) + ["--write-preflight"]) == 0
    metrics_path = output_root / "baseline_validation/metrics.json"
    metrics_path.parent.mkdir()
    metrics_path.write_text(json.dumps({
        "checkpoint_sha256": "b" * 64, "validation_graph_cache": None,
        "checkpoint_model": None, "spectrum_metadata": None,
        "spectrum_condition_metadata": None, "validation_fingerprint_cache": None,
    }))
    assert runner.main(_cli_args(tmp_path, "audit_baseline", manifest_sha)) == 0
    assert json.loads((output_root / "cpu_leaf_receipts/audit_baseline.json").read_text())["state"] == "complete"

    selection_path = output_root / "alignment42_topk256/alignment_selection.json"
    selection_path.parent.mkdir()
    selection_path.write_text(json.dumps({
        "model_config": manifest["runtime_config"]["model"],
        "stages": {"stage2": {"metric_for_best": "validation_top1_then_mrr",
                               "best_retrieval": {"queries": config.fulltrain.expected_counts.val
                                   - len(config.fulltrain.exclude_val_query_indices)}}},
        "validation_graph_cache": None,
    }))
    from SpecEmbedding.utils import fingerprint_alignment_inputs

    monkeypatch.setattr(fingerprint_alignment_inputs, "audit_model_fingerprint_inputs", lambda *_args: (None, {}))
    monkeypatch.setattr(runner, "audit_alignment", lambda *_args: {"verified": True})
    assert runner.main(_cli_args(tmp_path, "audit_alignment", manifest_sha)) == 0
    selection_receipt = json.loads((output_root / "cpu_leaf_receipts/audit_alignment.json").read_text())
    assert selection_receipt["state"] == "complete"
    assert selection_receipt["result"]["retrieval_selection"]["metric_for_best"] == "validation_top1_then_mrr"

    bad_root = tmp_path / "bad_selection"
    bad_manifest = _manifest()
    bad_sha = _write_manifest(bad_root / "run", bad_manifest)
    _install_synthetic_bindings(monkeypatch, bad_manifest)
    assert runner.main(_cli_args(bad_root, "preflight", bad_sha) + ["--write-preflight"]) == 0
    bad_selection_path = bad_root / "run/alignment42_topk256/alignment_selection.json"
    bad_selection_path.parent.mkdir()
    bad_selection_path.write_text(json.dumps({
        "model_config": bad_manifest["runtime_config"]["model"],
        "stages": {"stage2": {"metric_for_best": "mrr",
                               "best_retrieval": {"queries": config.fulltrain.expected_counts.val
                                   - len(config.fulltrain.exclude_val_query_indices)}}},
        "validation_graph_cache": None,
    }))
    with pytest.raises(ValueError, match="checkpoint-selection audit failed"):
        runner.main(_cli_args(bad_root, "audit_alignment", bad_sha))
    assert json.loads((bad_root / "run/cpu_leaf_receipts/audit_alignment.json").read_text())["state"] == "failed"

    args = SimpleNamespace(
        output_root=tmp_path / "commands", source_dir=tmp_path / "source", legacy_tsv=tmp_path / "legacy.tsv",
        gpu=0, device="cuda:0", gpus=None, prepared_data=tmp_path / "prepared",
        prepared_validation_index=tmp_path / "validation.pt", alignment_training_candidates=tmp_path / "candidates.json",
        optimize_alignment=True, baseline_checkpoint=tmp_path / "baseline.pth", molecule_input="gine",
    )
    stages = runner.commands(args)
    assert [stage["name"] for stage in stages] == [
        "import_v15", "import_validation", "baseline_validation", "alignment42",
    ]
    assert "--formal-fulltrain" in stages[-1]["command"]
    assert "--candidate-training-input" in stages[-1]["command"]

    wrong_metric = _manifest(metric="mrr")
    with pytest.raises(ValueError, match="outside.*A34 scope"):
        runner._validate_cpu_leaf_manifest_scope(wrong_metric)


def test_pre_dispatch_checks_revalidate_generated_artifacts_and_imports_without_dispatch(tmp_path, monkeypatch):
    prepared, index_path, prepared_binding, validation_binding, expected, exclusions = _tiny_prepared_bundle(tmp_path)
    _small_counts_config(monkeypatch, expected, exclusions)
    output_root = tmp_path / "run"
    manifest = _manifest(prepared_binding, validation_binding)
    manifest_sha = _write_manifest(output_root, manifest)
    _install_synthetic_bindings(monkeypatch, manifest)

    no_dispatch = (
        patch.object(runner, "execute", side_effect=AssertionError("pre-dispatch check dispatched execute")),
        patch.object(runner, "wait_for_gpu", side_effect=AssertionError("pre-dispatch check queried a GPU")),
        patch.object(runner, "gpu_inventory", side_effect=AssertionError("pre-dispatch check queried GPU inventory")),
        patch.object(torch.cuda, "is_available", side_effect=AssertionError("pre-dispatch check queried CUDA")),
        patch.object(torch.cuda, "device_count", side_effect=AssertionError("pre-dispatch check queried CUDA")),
        patch.object(runner.subprocess, "run", side_effect=AssertionError("pre-dispatch check spawned a stage")),
    )
    with no_dispatch[0], no_dispatch[1], no_dispatch[2], no_dispatch[3], no_dispatch[4], no_dispatch[5]:
        assert runner.main(_cli_args(tmp_path, "preflight", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0
        artifacts = runner._verify_cpu_leaf_generated_artifacts(SimpleNamespace(output_root=output_root), manifest)
        for name in artifacts:
            path = output_root / name
            original = path.read_bytes()
            path.write_bytes(original + b"tampered")
            with pytest.raises(ValueError, match="bytes differ from preflight"):
                runner._verify_cpu_leaf_generated_artifacts(SimpleNamespace(output_root=output_root), manifest)
            path.write_bytes(original)

        assert runner.main(_cli_args(tmp_path, "import_v15", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0
        assert runner.main(_cli_args(tmp_path, "import_validation", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0
        assert runner.main(_cli_args(tmp_path, "check_before_baseline", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0
        metrics_path = output_root / "baseline_validation/metrics.json"
        metrics_path.parent.mkdir()
        metrics_path.write_text(json.dumps({
            "checkpoint_sha256": "b" * 64, "validation_graph_cache": None,
            "checkpoint_model": None, "spectrum_metadata": None,
            "spectrum_condition_metadata": None, "validation_fingerprint_cache": None,
        }))
        assert runner.main(_cli_args(tmp_path, "audit_baseline", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0
        assert runner.main(_cli_args(tmp_path, "check_before_alignment", manifest_sha, prepared_data=prepared,
                                     validation_index=index_path)) == 0

    for phase in ("check_before_baseline", "check_before_alignment"):
        receipt = json.loads((output_root / "cpu_leaf_receipts" / f"{phase}.json").read_text())
        assert receipt["state"] == "complete"
        assert receipt["result"]["prepared_input"]["manifest_sha256"] == prepared_binding["manifest_sha256"]
        assert receipt["result"]["prepared_validation"]["sha256"] == validation_binding["sha256"]
    alignment_check = json.loads((output_root / "cpu_leaf_receipts/check_before_alignment.json").read_text())
    assert alignment_check["result"]["baseline_validation"]["checkpoint_sha256"] == "b" * 64
