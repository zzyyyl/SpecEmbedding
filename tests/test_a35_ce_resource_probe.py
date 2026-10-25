from __future__ import annotations

import copy
import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from SpecEmbedding.utils import a35_ce_resource_probe as probe


def _runtime_alignment():
    return {
        "general": {"seed": 42, "device": "cuda:0"},
        "train": {
            "align": {**copy.deepcopy(probe.A12_ALIGN_RECIPE), "score_pool_training": {"enabled": False}},
        },
        "augmentation": copy.deepcopy(probe.A12_AUGMENTATION_RECIPE),
        "data": {"dataset_type": "massspecgym", "tokenizer": {"max_len": 100, "show_progress_bar": True}},
        "fulltrain": {
            "expected_counts": probe.EXPECTED_RAW_COUNTS,
            "exclude_val_query_indices": probe.EXPECTED_EXCLUSIONS,
            "v15": {"alignment_seed": 42},
        },
        "retrieval_validation": copy.deepcopy(probe.A12_RETRIEVAL_RECIPE),
    }


def _tiny_parent_model_config():
    return {
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 16,
            "dim_target": 8,
            "feedward_activation": "relu",
        },
        "mol_encoder": {
            "emb_dim": 8,
            "n_layers": 2,
            "dropout_rate": 0.0,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.07},
    }


def _canonical_preflight_fixture(tmp_path, *, runtime=None):
    """Build the small runner-shaped preflight and its A35 prepare bindings."""
    from SpecEmbedding.utils.candidate_training import candidate_source_inputs

    config_path = tmp_path / "params.yaml"
    config_path.write_text("model: synthetic\n", encoding="utf-8")
    config_record = probe.json_file_record(config_path)
    prepared_dir = tmp_path / "prepared" / "MassSpecGym"
    prepared_dir.mkdir(parents=True)

    def write_bytes(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return {"path": str(path.resolve()), "sha256": probe.sha256_file(path)}

    prepared_files = {
        "train.pkl": write_bytes(prepared_dir / "train.pkl", b"synthetic train payload"),
        "val.pkl": write_bytes(prepared_dir / "val.pkl", b"synthetic val payload"),
    }
    manifest_path = prepared_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps({
        "outputs": {
            name: {
                "sha256": record["sha256"],
                "records": probe.EXPECTED_RAW_COUNTS[Path(name).stem],
            }
            for name, record in prepared_files.items()
        },
    }), encoding="utf-8")
    manifest_record = {
        "path": str(manifest_path.resolve()), "sha256": probe.sha256_file(manifest_path),
    }
    prepared_source = {
        "directory": str(prepared_dir.resolve()), "manifest_sha256": manifest_record["sha256"],
    }

    source_dir = tmp_path / "candidate-sources"
    raw_candidate = write_bytes(source_dir / "training_candidates.pkl", b"synthetic candidate source")
    preparation = write_bytes(source_dir / "receipt.json", b'{"state":"synthetic-preparation"}')
    verification = write_bytes(source_dir / "verification.json", b'{"state":"synthetic-verification"}')
    candidate_settings = copy.deepcopy(probe.A12_ALIGN_RECIPE["candidate_supervision"])
    candidate_receipt = {
        "schema_version": 1,
        "state": "verified_training_candidates",
        "settings": candidate_settings,
        "provenance": {
            "path": raw_candidate["path"],
            "sha256": raw_candidate["sha256"],
            "receipt_sha256": preparation["sha256"],
            "verification_sha256": verification["sha256"],
            "dataset_manifest_sha256": manifest_record["sha256"],
        },
        "dataset_to_raw_query_sha256": "d" * 64,
    }
    candidate_path = tmp_path / "candidate_training_input.json"
    candidate_path.write_text(json.dumps(candidate_receipt), encoding="utf-8")
    candidate_file = {
        "path": str(candidate_path.resolve()), "sha256": probe.sha256_file(candidate_path),
    }
    source_inputs = candidate_source_inputs(candidate_receipt)

    files = {
        "dataset_manifest": manifest_record,
        "prepared_train.pkl": prepared_files["train.pkl"],
        "prepared_val.pkl": prepared_files["val.pkl"],
        "training_candidate_input": candidate_file,
        **source_inputs,
    }
    canonical_inputs = copy.deepcopy(source_inputs)
    for name in (
        "validation_index", "validation_index_receipt", "validation_graph_manifest",
        "validation_graph_audit", "baseline_checkpoint", "baseline_selection",
        "spectrum_condition_manifest", "spectrum_condition_audit",
        "spectrum_condition_train_payload", "spectrum_condition_val_payload",
    ):
        record = write_bytes(tmp_path / "official-inputs" / f"{name}.json", f"{{\"name\":\"{name}\"}}".encode())
        files[name] = record
        canonical_inputs[name] = record

    prepared_runtime = copy.deepcopy(runtime if runtime is not None else _runtime_alignment())
    prepared_runtime.setdefault("model", {})
    preflight = {
        "source_config": config_record["path"],
        "source_config_sha256": config_record["sha256"],
        "runtime_config": prepared_runtime,
        "prepared_input": copy.deepcopy(prepared_source),
        "candidate_training_input": copy.deepcopy(candidate_receipt),
        "inputs": canonical_inputs,
    }
    preflight_path = tmp_path / "preflight.json"
    preflight_path.write_text(json.dumps(preflight), encoding="utf-8")
    bindings = {
        "config_path": config_record["path"],
        "config_sha256": config_record["sha256"],
        "dataset": {
            "prepared_source": prepared_source,
            "expected_raw_counts": copy.deepcopy(probe.EXPECTED_RAW_COUNTS),
        },
        "candidate_training": {
            "input": candidate_file,
            "settings": candidate_settings,
            "queries": probe.EXPECTED_ELIGIBLE_COUNTS["train"],
            "natural": True,
            "forcing": False,
            "source_inputs": source_inputs,
            "provenance": candidate_receipt["provenance"],
        },
        "files": files,
    }
    return config_path, preflight_path, preflight, bindings


def test_phase_budgets_are_exact_and_phase_specific():
    prepare = probe.phase_budget("prepare")
    measure = probe.phase_budget("measure")
    validation = probe.phase_budget("full-validation")

    assert prepare == {
        "main_as_bytes": 16 * probe.GIB,
        "main_data_bytes": 8 * probe.GIB,
        "task_rss_stop_bytes": 48 * probe.GIB,
        "min_host_available_bytes": 321 * probe.GIB,
        "max_owned_children": 4,
        "worker_data_bytes": 8 * probe.GIB,
    }
    assert measure == validation
    assert measure["main_as_bytes"] == 64 * probe.TIB
    assert measure["main_data_bytes"] == 32 * probe.GIB
    assert measure["task_rss_stop_bytes"] == prepare["task_rss_stop_bytes"]
    with pytest.raises(probe.ProbeError, match="Unknown heavy phase"):
        probe.phase_budget("cpu-leaf")


@pytest.mark.parametrize(
    ("operation", "handler_name", "target_phase"),
    [
        ("prepare", "prepare_phase", None),
        ("measure", "measure_phase", None),
        ("full-validation", "full_validation_phase", None),
        ("seal", "seal_phase", "full-validation"),
        ("audit", "audit_resource_only", None),
    ],
)
def test_cli_main_dispatches_operation_without_overwriting_seal_target(
    tmp_path, monkeypatch, capsys, operation, handler_name, target_phase,
):
    import probe_a35_ce_resources as cli

    config = tmp_path / "params.yaml"
    config.write_text("synthetic config\n", encoding="utf-8")
    run_root = tmp_path / "run"
    argv = [operation, "--config", str(config), "--run-root", str(run_root)]
    if operation == "prepare":
        for option, value in (
            ("--data-path", tmp_path / "data"),
            ("--source-dir", tmp_path / "source"),
            ("--legacy-tsv", tmp_path / "legacy.tsv"),
            ("--candidate-training-input", tmp_path / "candidate.pkl"),
            ("--validation-index", tmp_path / "validation.pt"),
            ("--validation-graph-cache", tmp_path / "validation-graphs"),
            ("--baseline-checkpoint", tmp_path / "parent.pth"),
            ("--baseline-decision", tmp_path / "decision.json"),
            ("--baseline-audit", tmp_path / "audit.json"),
            ("--baseline-verification", tmp_path / "verification.json"),
            ("--maxshape-training-graph-cache", tmp_path / "train-graphs"),
            ("--deadline-seconds", "600"),
            ("--guard-output-dir", tmp_path / "prepare-guard"),
        ):
            argv.extend((option, str(value)))
    elif operation in ("measure", "full-validation"):
        argv.extend((
            "--preflight-manifest", str(tmp_path / "preflight.json"),
            "--device", "cuda:0",
            "--deadline-seconds", "600",
            "--guard-output-dir", str(tmp_path / f"{operation}-guard"),
        ))
    elif operation == "seal":
        argv.extend((
            "--phase", target_phase,
            "--guard-output-dir", str(tmp_path / "seal-guard"),
        ))

    calls = []

    def stub(name):
        def dispatch(args):
            calls.append((name, args))
            return {"dispatched": name}
        return dispatch

    for name in (
        "prepare_phase", "measure_phase", "full_validation_phase", "seal_phase", "audit_resource_only",
    ):
        monkeypatch.setattr(probe, name, stub(name))

    monkeypatch.setenv("SPECEMBEDDING_CONFIG", "cli-test-config-will-be-restored")
    assert cli.main(argv) == 0
    capsys.readouterr()
    assert len(calls) == 1
    assert calls[0][0] == handler_name
    args = calls[0][1]
    assert args.operation == operation
    assert os.environ["SPECEMBEDDING_CONFIG"] == str(config.resolve())
    if operation == "seal":
        assert args.target_phase == target_phase
        assert args.phase == target_phase
    else:
        assert not hasattr(args, "phase")


def test_guard_context_binds_process_limits_and_worker_budget(monkeypatch):
    from SpecEmbedding.utils import task_memory_budget as guard

    read_fd, write_fd = os.pipe()
    try:
        budget = probe.phase_budget("prepare")
        pid = 8675
        environment = {
            guard.PROTOCOL_ENV: "1",
            guard.MAIN_PID_ENV: str(pid),
            guard.MAIN_STARTTIME_ENV: "123456",
            guard.MAIN_SID_ENV: str(pid),
            guard.REGISTER_FD_ENV: str(read_fd),
            guard.MAIN_AS_ENV: str(budget["main_as_bytes"]),
            guard.MAIN_DATA_ENV: str(budget["main_data_bytes"]),
            guard.WORKER_DATA_ENV: str(budget["worker_data_bytes"]),
        }
        limits = {
            resource.RLIMIT_AS: (budget["main_as_bytes"], budget["main_as_bytes"]),
            resource.RLIMIT_DATA: (budget["main_data_bytes"], budget["main_data_bytes"]),
        }
        identity = SimpleNamespace(starttime=123456, sid=pid)
        result = probe.validate_guard_context(
            "prepare",
            environ=environment,
            getrlimit=limits.__getitem__,
            pid=pid,
            identity_reader=lambda observed_pid: identity if observed_pid == pid else None,
        )
        assert result["register_fd_open"] is True
        assert result["budget"] == budget

        environment[guard.MAIN_DATA_ENV] = str(16 * probe.GIB)
        with pytest.raises(probe.ProbeError, match="MAIN_DATA binding"):
            probe.validate_guard_context(
                "prepare",
                environ=environment,
                getrlimit=limits.__getitem__,
                pid=pid,
                identity_reader=lambda _pid: identity,
            )
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_explicit_deadline_rejects_missing_or_oversized_bounds():
    with pytest.raises(probe.ProbeError, match="explicit integer"):
        with probe.bounded_deadline(0, maximum_seconds=3600, phase="prepare"):
            pytest.fail("invalid phase deadline was accepted")
    with pytest.raises(probe.ProbeError, match="explicit integer"):
        with probe.bounded_deadline(3601, maximum_seconds=3600, phase="prepare"):
            pytest.fail("oversized phase deadline was accepted")
    with probe.bounded_deadline(1, maximum_seconds=3600, phase="prepare"):
        pass


def test_exclusive_json_artifact_refuses_overwrite(tmp_path):
    artifact = tmp_path / "phase.json"
    record = probe.write_json_exclusive(artifact, {"state": "complete", "count": 2})
    assert record["sha256"] == probe.sha256_file(artifact)
    assert json.loads(artifact.read_text()) == {"state": "complete", "count": 2}
    with pytest.raises(probe.ProbeError, match="Refusing to overwrite"):
        probe.write_json_exclusive(artifact, {"state": "replacement"})
    assert json.loads(artifact.read_text())["count"] == 2


def test_preflight_binding_accepts_runner_canonical_records(tmp_path, monkeypatch):
    _, preflight_path, _, bindings = _canonical_preflight_fixture(tmp_path)
    monkeypatch.setattr(probe, "A35_PARAMS_R2_SHA256", bindings["config_sha256"])

    _, loaded = probe._load_preflight(preflight_path, bindings)
    assert loaded["binding_check"]["matched_binding_count"] == 13
    assert loaded["binding_check"]["prepared_dataset_outputs"] == 2
    assert loaded["binding_check"]["candidate_source_inputs"] == 3

    del bindings["files"]["validation_index_receipt"]
    with pytest.raises(probe.ProbeError, match="lacks required preflight-bound files"):
        probe._load_preflight(preflight_path, bindings)


@pytest.mark.parametrize(
    "tamper",
    ("prepared_directory", "manifest_output", "candidate_receipt", "candidate_settings", "candidate_source_hash"),
)
def test_preflight_rejects_noncanonical_dataset_and_candidate_bindings(tmp_path, monkeypatch, tamper):
    _, preflight_path, preflight, bindings = _canonical_preflight_fixture(tmp_path)
    monkeypatch.setattr(probe, "A35_PARAMS_R2_SHA256", bindings["config_sha256"])

    if tamper == "prepared_directory":
        wrong_directory = tmp_path / "wrong-prepared-directory"
        wrong_directory.mkdir()
        preflight["prepared_input"]["directory"] = str(wrong_directory.resolve())
        expected_message = "prepared_input differs"
    elif tamper == "manifest_output":
        manifest_record = bindings["files"]["dataset_manifest"]
        manifest_path = Path(manifest_record["path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["outputs"]["train.pkl"]["sha256"] = "f" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        manifest_record["sha256"] = probe.sha256_file(manifest_path)
        bindings["dataset"]["prepared_source"]["manifest_sha256"] = manifest_record["sha256"]
        preflight["prepared_input"]["manifest_sha256"] = manifest_record["sha256"]
        expected_message = "manifest output train.pkl"
    elif tamper == "candidate_receipt":
        preflight["candidate_training_input"]["dataset_to_raw_query_sha256"] = "e" * 64
        expected_message = "candidate_training_input differs"
    elif tamper == "candidate_settings":
        preflight["runtime_config"]["train"]["align"]["candidate_supervision"]["loss_weight"] = 9.0
        expected_message = "candidate settings differ"
    else:
        preflight["inputs"]["training_candidates"]["sha256"] = "e" * 64
        expected_message = "does not bind required A35 inputs"

    preflight_path.write_text(json.dumps(preflight), encoding="utf-8")
    with pytest.raises(probe.ProbeError, match=expected_message):
        probe._load_preflight(preflight_path, bindings)


def test_runtime_recipe_keeps_full_batch_worker_cache_and_negatives():
    align = probe._runtime_alignment_settings(_runtime_alignment())
    assert align["candidate_supervision"]["negative_count"] == 16
    assert align["num_workers"] == 4
    runtime = _runtime_alignment()
    for changes in (
        {"batching": "random"},
        {"mass_block_size": 16},
        {"lr": 2e-4},
        {"weight_decay": 2e-4},
        {"epochs_stage2": 99},
        {"patience": 6},
    ):
        altered = copy.deepcopy(runtime)
        altered["train"]["align"].update(changes)
        with pytest.raises(probe.ProbeError, match="exactly inherit A12"):
            probe._runtime_alignment_settings(altered)

    altered = copy.deepcopy(runtime)
    altered["augmentation"]["edge_mask_rate"] = 0.2
    with pytest.raises(probe.ProbeError, match="augmentation differs"):
        probe._runtime_alignment_settings(altered)

    invalid = _runtime_alignment()
    invalid["train"]["align"]["candidate_supervision"]["negative_count"] = 8
    with pytest.raises(probe.ProbeError, match="exactly inherit A12"):
        probe._runtime_alignment_settings(invalid)

    invalid = _runtime_alignment()
    invalid["train"]["align"]["score_pool_training"]["enabled"] = True
    with pytest.raises(probe.ProbeError, match="cannot enable"):
        probe._runtime_alignment_settings(invalid)


def test_cross_phase_runtime_binding_requires_same_preflight_manifest_recipe_and_device():
    reference = {
        "preflight": {"path": "/tmp/preflight.json", "sha256": "a" * 64},
        "runtime_recipe_sha256": "b" * 64,
        "device": "cuda:0",
    }
    probe._require_same_preflight_recipe(reference, dict(reference))
    for field, value in (
        ("preflight", {"path": "/tmp/other.json", "sha256": "a" * 64}),
        ("runtime_recipe_sha256", "c" * 64),
        ("device", "cuda:1"),
    ):
        changed = {**reference, field: value}
        with pytest.raises(probe.ProbeError, match="same exact preflight"):
            probe._require_same_preflight_recipe(reference, changed)


def test_stage_preflight_revalidates_manifest_runtime_and_source_hash(tmp_path, monkeypatch):
    parent_model = _tiny_parent_model_config()
    runtime = _runtime_alignment()
    runtime["model"] = {**parent_model, "spectrum_conditioning": dict(probe.CE_SETTINGS)}
    config_path, preflight_path, preflight, bindings = _canonical_preflight_fixture(
        tmp_path, runtime=runtime,
    )
    monkeypatch.setattr(probe, "A35_PARAMS_R2_SHA256", bindings["config_sha256"])
    preflight_record = probe.json_file_record(preflight_path)
    bindings["baseline_parent"] = {
        "model_config": parent_model,
        "weights_loaded": False,
        "training_initialization": "fresh_seed_42_constructor_only",
    }
    stage = {
        "phase": "measure",
        "device": "cuda:0",
        "preflight": {"path": preflight_record["path"], "sha256": preflight_record["sha256"]},
        "runtime_recipe_binding": probe._preflight_recipe_binding(
            {"path": preflight_record["path"], "sha256": preflight_record["sha256"]},
            runtime, "cuda:0",
        ),
    }
    assert probe._verify_stage_preflight(stage, bindings) == stage["runtime_recipe_binding"]

    preflight["runtime_config"]["unreviewed_setting"] = True
    preflight_path.write_text(json.dumps(preflight))
    preflight_record = probe.json_file_record(preflight_path)
    stage["preflight"] = {"path": preflight_record["path"], "sha256": preflight_record["sha256"]}
    with pytest.raises(probe.ProbeError, match="runtime recipe differs"):
        probe._verify_stage_preflight(stage, bindings)


def test_shape_union_takes_independent_maxima_and_names_both_sources():
    train = {
        "source_name": "complete_training_candidate_graph_cache",
        "max_nodes": 391,
        "max_edges": 800,
        "max_nodes_molecule_index": 7,
        "max_edges_molecule_index": 12,
    }
    validation = {
        "source_name": "complete_validation_graph_cache",
        "max_nodes": 200,
        "max_edges": 1100,
        "max_nodes_molecule_index": 4,
        "max_edges_molecule_index": 99,
    }
    union = probe._shape_union(train, validation)
    assert union["max_nodes"] == 391
    assert union["max_nodes_source"] == train["source_name"]
    assert union["max_edges"] == 1100
    assert union["max_edges_source"] == validation["source_name"]
    assert union["coverage"] == "complete training candidate graph cache plus complete validation graph cache"


def test_condition_file_bindings_use_public_loaded_provenance(tmp_path, monkeypatch):
    import hashlib
    import pickle

    import numpy as np
    from matchms import Spectrum

    import SpecEmbedding.utils.spectrum_condition_metadata as metadata_module
    from SpecEmbedding.utils.massspecgym_v15 import identity
    from SpecEmbedding.utils.spectrum_condition_metadata import (
        audit_spectrum_condition_cache,
        load_spectrum_condition_cache,
        prepare_spectrum_condition_cache,
    )

    data = tmp_path / "data"
    cache = tmp_path / "condition-cache"
    data.mkdir()
    smiles = ("CCO", "CC", "CCC")
    condition_rows = (("[M+H]+", "30.0"), ("[M+Na]+", ""), ("[M+H]+", "0.0"))
    spectra = [
        Spectrum(
            mz=np.asarray([30.0, 40.0], dtype=np.float32),
            intensities=np.asarray([0.3, 1.0], dtype=np.float32),
            metadata={
                "smiles": smile,
                "precursor_mz": 80.0,
                "identity_2d": identity(smile),
                "identifier": f"q{index}",
                "adduct": adduct,
                "collision_energy": collision_energy,
            },
            metadata_harmonization=False,
        )
        for index, (smile, (adduct, collision_energy)) in enumerate(
            zip(smiles, condition_rows, strict=True)
        )
    ]
    for split in ("train", "val"):
        with (data / f"{split}.pkl").open("wb") as handle:
            pickle.dump(spectra, handle)

    source_tsv = data / "MassSpecGym1.5.tsv"
    with source_tsv.open("w", encoding="utf-8") as handle:
        handle.write("identifier\tfold\tadduct\tcollision_energy\n")
        for split in ("train", "val"):
            for index, (adduct, collision_energy) in enumerate(condition_rows):
                handle.write(f"q{index}\t{split}\t{adduct}\t{collision_energy}\n")
    source_sha = hashlib.sha256(source_tsv.read_bytes()).hexdigest()
    (data / "dataset_manifest.json").write_text(json.dumps({
        "sources": {"MassSpecGym1.5.tsv": {"path": str(source_tsv), "sha256": source_sha}},
    }), encoding="utf-8")

    # The full MassSpecGym inventory is outside this tiny fixture; all public
    # condition-cache preparation, audit, and load validation remains real.
    monkeypatch.setattr(metadata_module, "verify_dataset", lambda *_args: {})
    expected_counts = {"train": 3, "val": 3, "test": 0}
    exclusions = [1]
    tokenizer_config = {"max_len": 8, "show_progress_bar": False}
    settings = copy.deepcopy(probe.CE_SETTINGS)
    prepare_spectrum_condition_cache(
        data, cache, expected_counts, exclusions, tokenizer_config, settings,
    )
    audit_spectrum_condition_cache(
        data, cache, expected_counts, exclusions, tokenizer_config, settings,
    )
    train = load_spectrum_condition_cache(
        data, cache, "train", expected_counts, exclusions, tokenizer_config, settings,
    )
    val = load_spectrum_condition_cache(
        data, cache, "val", expected_counts, exclusions, tokenizer_config, settings,
    )

    # The serialized schema has no provenance field. Provenance is attached by
    # the public loader after it validates the complete cache binding.
    for split in ("train", "val"):
        payload = json.loads((cache / f"{split}.json").read_text(encoding="utf-8"))
        assert payload["split"] == split
        assert "provenance" not in payload
    records = probe._conditions_files(cache, train.provenance, val.provenance)
    assert records["spectrum_condition_metadata_train.json"] == {
        "path": str((cache / "train.json").resolve()),
        "sha256": train.provenance["payload_sha256"],
    }
    assert records["spectrum_condition_metadata_val.json"] == {
        "path": str((cache / "val.json").resolve()),
        "sha256": val.provenance["payload_sha256"],
    }
    assert records["spectrum_condition_train_payload"]["sha256"] == train.provenance["payload_sha256"]
    assert records["spectrum_condition_val_payload"]["sha256"] == val.provenance["payload_sha256"]
    with pytest.raises(probe.ProbeError, match="provenance directory differs"):
        probe._conditions_files(tmp_path / "wrong-cache", train.provenance, val.provenance)


def _synthetic_guard_dir(root, phase, pid, starttime):
    guard_dir = root / "guards" / phase
    guard_dir.mkdir(parents=True)
    guard = {
        "receipt_type": "process_boundary_terminal",
        "terminal_state": "completed",
        "payload_exit_code": 0,
        "cleanup_verified": True,
        "guards_intact": True,
        "exec_permitted": True,
        "training_completion_claim": False,
        "main_identity": {"pid": pid, "starttime": starttime, "sid": pid, "ppid": 1, "state": "S"},
        "command_sha256": "a" * 64,
        "budget": probe.phase_budget(phase),
        "worker_registration_count": 0 if phase == "prepare" else 4,
        "limitations": ["synthetic fixture"],
    }
    (guard_dir / "receipt.json").write_text(json.dumps(guard))
    (guard_dir / "snapshots.jsonl").write_text(json.dumps({
        "task_rss_bytes": probe.GIB,
        "task_pss_bytes": probe.GIB // 2,
    }) + "\n")
    return guard_dir, guard


def _synthetic_deadline(root, phase, stage, guard_dir, guard):
    command_sha = stage["payload_command_sha256"]
    cli = stage["guard_context"]
    started = 1000.0
    marker_content = {
        "name": "payload_started" if phase == "prepare" else "compute_started",
        "pid": cli["pid"],
        "starttime": cli["starttime"],
        "command_sha256": command_sha,
        "monotonic_seconds": started,
    }
    marker_path = root / f"{phase}.marker.json"
    marker_path.write_text(json.dumps(marker_content))
    marker = {
        **marker_content,
        "path": str(marker_path.resolve()),
        "sha256": probe.sha256_file(marker_path),
    }
    guard_path = guard_dir / "receipt.json"
    receipt = {
        "schema": "a35-phase-deadline-receipt-v1",
        "phase": phase,
        "state": "completed_before_deadline",
        "supervisor": {"pid": cli["pid"] + 100, "starttime": cli["starttime"] + 100},
        "budget_seconds": stage["phase_deadline_seconds"],
        "elapsed_monotonic_seconds": 5.0,
        "timed_out": False,
        "completed_before_deadline": True,
        "phase_start_marker": marker,
        "completed_monotonic_seconds": started + 5.0,
        "admission_started_monotonic_seconds": None if phase == "prepare" else 700.0,
        "admission_completed_monotonic_seconds": None if phase == "prepare" else 999.0,
        "resource_cli": {
            "pid": cli["pid"], "starttime": cli["starttime"], "command_sha256": command_sha,
        },
        "guard_payload_command_sha256": guard["command_sha256"],
        "guard_receipt": {"path": str(guard_path.resolve()), "sha256": probe.sha256_file(guard_path)},
        "guard_terminal": {
            "terminal_state": "completed",
            "payload_exit_code": 0,
            "cleanup_verified": True,
            "guards_intact": True,
        },
    }
    path = root / f"{phase}.deadline.json"
    path.write_text(json.dumps(receipt))
    return path


def _synthetic_gpu_binding(guard_dir, phase, pid, starttime, command_sha, *, physical_index=0):
    value = {
        "schema": probe.GPU_BINDING_SCHEMA,
        "phase": phase,
        "pid": pid,
        "starttime": starttime,
        "resource_cli_sha256": command_sha,
        "physical_index": physical_index,
        "physical_uuid": f"GPU-synthetic-{physical_index}",
        "logical_device": "cuda:0",
        "min_free_mib": probe.GPU_ADMISSION_MIN_FREE_MIB,
        "max_utilization": probe.GPU_ADMISSION_MAX_UTILIZATION,
        "poll_seconds": probe.GPU_ADMISSION_POLL_SECONDS,
        "hold_seconds": probe.GPU_ADMISSION_HOLD_SECONDS,
        "final_memory_free_mib": 24206,
        "final_utilization_gpu_pct": 0,
    }
    return probe.write_json_exclusive(guard_dir / "gpu_binding.json", value)


def _synthetic_cuda_memory_report():
    return {
        "schema": probe.CUDA_MEMORY_REPORT_SCHEMA,
        "torch_allocator": {
            "allocated_current_bytes": 4 * probe.GIB,
            "allocated_peak_bytes": 5 * probe.GIB,
            "reserved_current_bytes": 5 * probe.GIB,
            "reserved_peak_bytes": 6 * probe.GIB,
            "scope": "current_process_since_phase_start_peak_reset",
        },
        "device_sample": {
            "free_bytes": 8 * probe.GIB,
            "total_bytes": 16 * probe.GIB,
            "used_bytes": 8 * probe.GIB,
            "sampled_at_monotonic_seconds": 1000.5,
            "scope": "point_in_time_device_wide_after_phase_end_synchronization",
        },
        "interpretation": {
            "torch_allocator_is_current_process": True,
            "peak_stats_reset_immediately_after_set_device": True,
            "device_sample_is_phase_peak": False,
            "device_sample_may_include_other_processes": True,
            "device_sample_includes_non_torch_allocations": True,
        },
    }


def _synthetic_resource_stage_timings():
    intervals = {
        "train_scan": (100.0, 200.0),
        "canonical_step_1": (200.0, 202.0),
        "canonical_step_2": (202.0, 204.0),
        "synthetic_pressure": (204.0, 210.0),
        "save_reload": (210.0, 211.0),
    }
    return {
        key: {
            "state": "complete",
            "started_monotonic_seconds": started,
            "completed_monotonic_seconds": completed,
            "elapsed_seconds": completed - started,
            "scope": probe.RESOURCE_TIMING_SCOPES[key],
        }
        for key, (started, completed) in intervals.items()
    }


def _synthetic_sealed_phase(
    root, phase, *, bindings_record=None, runtime_binding=None, deadline=False, extras=None,
    physical_index=0,
):
    pid, starttime = 4100 + probe.PHASES.index(phase), 91000 + probe.PHASES.index(phase)
    guard_dir, guard = _synthetic_guard_dir(root, phase, pid, starttime)
    command = ["python", "probe_a35_ce_resources.py", phase]
    stage = {
        "schema": probe.SCHEMA,
        "phase": phase,
        "state": "complete",
        "run_root": str(root.resolve()),
        "guard_output_dir": str(guard_dir.resolve()),
        "guard_context": {"pid": pid, "starttime": starttime, "session_id": pid},
        "payload_command": command,
        "payload_command_sha256": probe.sha256_json(command),
    }
    if phase == "prepare":
        stage.update({"training_started": False, "checkpoint_promotable": False, "bindings": bindings_record})
    else:
        gpu_binding = _synthetic_gpu_binding(
            guard_dir, phase, pid, starttime, stage["payload_command_sha256"],
            physical_index=physical_index,
        )
        stage.update({
            "device": "cuda:0",
            "gpu_memory": _synthetic_cuda_memory_report(),
            "elapsed_seconds": 5.0,
            "preflight": {"path": str(root / "unused-preflight.json"), "sha256": "b" * 64},
            "runtime_recipe_binding": runtime_binding,
            "phase_deadline_seconds": 600,
            "gpu_binding": gpu_binding,
        })
        if phase == "measure":
            stage.update({
                "resource_stage_timings": _synthetic_resource_stage_timings(),
                "resource_timing_scopes": dict(probe.RESOURCE_TIMING_SCOPES),
                "canonical_optimizer_step_scope": probe.CANONICAL_STEP_TIMING_SCOPE,
            })
    if extras:
        stage.update(extras)
    stage_path = probe._stage_file(root, phase)
    probe.write_json_exclusive(stage_path, stage)
    deadline_path = _synthetic_deadline(root, phase, stage, guard_dir, guard) if deadline else None
    seal_args = SimpleNamespace(
        phase=phase,
        run_root=str(root),
        guard_output_dir=str(guard_dir),
        deadline_receipt=None if deadline_path is None else str(deadline_path),
    )
    probe.seal_phase(seal_args)
    return stage_path, guard_dir, deadline_path


def _synthetic_bindings(root):
    return {
        "schema": probe.SCHEMA,
        "state": "complete_prepare_bindings",
        "run_root": str(root.resolve()),
        "config_sha256": probe.A35_PARAMS_R2_SHA256,
        "files": {},
        "baseline_parent": {
            "checkpoint_sha256": probe.A12_PARENT_CHECKPOINT_SHA256,
            "selection_sha256": probe.A12_PARENT_SELECTION_SHA256,
            "seed": 42,
            "weights_loaded": False,
            "promotion_evidence": {
                "decision": {"sha256": probe.A12_FINAL_DECISION_SHA256},
                "audit_receipt": {"sha256": probe.A12_AUDIT_RECEIPT_SHA256},
                "verification": {"sha256": probe.A12_VERIFICATION_SHA256},
            },
        },
    }


def test_audit_stays_pending_without_all_sealed_phases(tmp_path):
    root = tmp_path / "resource-run"
    (root / "phases").mkdir(parents=True)
    bindings = _synthetic_bindings(root)
    bindings_path = root / "bindings.json"
    probe.write_json_exclusive(bindings_path, bindings)
    _synthetic_sealed_phase(
        root, "prepare", bindings_record=probe.json_file_record(bindings_path),
    )

    report = probe.audit_resource_only(SimpleNamespace(run_root=str(root)))
    assert report["resource_acceptance"] == "pending"
    assert report["missing_or_unsealed_phases"] == ["measure", "full-validation"]
    assert report["missing_external_deadline_receipts"] == list(probe.PHASES)
    assert report["scope"]["formal_training"] is False
    assert (root / "resource_audit.json").is_file()


def _deadline_receipt_files(tmp_path, *, phase="prepare"):
    guard_dir = tmp_path / "outer-guard"
    guard_dir.mkdir()
    guard = {
        "receipt_type": "process_boundary_terminal",
        "terminal_state": "completed",
        "payload_exit_code": 0,
        "cleanup_verified": True,
        "guards_intact": True,
        "exec_permitted": True,
        "training_completion_claim": False,
        "main_identity": {"pid": 4321, "starttime": 98765, "sid": 4321, "ppid": 1, "state": "S"},
        "command_sha256": "a" * 64,
        "budget": probe.phase_budget(phase),
        "worker_registration_count": 0 if phase == "prepare" else 4,
    }
    guard_path = guard_dir / "receipt.json"
    guard_path.write_text(json.dumps(guard))
    payload_command = ["python", "probe_a35_ce_resources.py", phase]
    payload_id = {"pid": 4321, "starttime": 98765}
    stage = {
        "phase_deadline_seconds": 600,
        "payload_command": payload_command,
        "payload_command_sha256": probe.sha256_json(payload_command),
        "guard_output_dir": str(guard_dir.resolve()),
        "guard_context": {**payload_id, "session_id": payload_id["pid"]},
        "device": "cpu" if phase == "prepare" else "cuda:0",
    }
    start = 1000.0
    admission_start = None if phase == "prepare" else 700.0
    admission_end = None if phase == "prepare" else 999.0
    marker_content = {
        "name": "payload_started" if phase == "prepare" else "compute_started",
        **payload_id,
        "command_sha256": stage["payload_command_sha256"],
        "monotonic_seconds": start,
    }
    marker_path = tmp_path / "phase_started.json"
    marker_path.write_text(json.dumps(marker_content))
    marker = {
        **marker_content,
        "path": str(marker_path.resolve()),
        "sha256": probe.sha256_file(marker_path),
    }
    receipt = {
        "schema": "a35-phase-deadline-receipt-v1",
        "phase": phase,
        "state": "completed_before_deadline",
        "supervisor": {"pid": 8123, "starttime": 23456},
        "budget_seconds": 600,
        "elapsed_monotonic_seconds": 5.0,
        "timed_out": False,
        "completed_before_deadline": True,
        "phase_start_marker": marker,
        "completed_monotonic_seconds": start + 5,
        "admission_started_monotonic_seconds": admission_start,
        "admission_completed_monotonic_seconds": admission_end,
        "resource_cli": {**payload_id, "command_sha256": stage["payload_command_sha256"]},
        "guard_payload_command_sha256": guard["command_sha256"],
        "guard_receipt": {"path": str(guard_path.resolve()), "sha256": probe.sha256_file(guard_path)},
        "guard_terminal": {
            "terminal_state": "completed",
            "payload_exit_code": 0,
            "cleanup_verified": True,
            "guards_intact": True,
        },
    }
    receipt_path = tmp_path / "deadline.json"
    receipt_path.write_text(json.dumps(receipt))
    return phase, stage, guard_dir, receipt_path, receipt


def test_deadline_receipt_binds_cli_identity_outer_guard_and_budget(tmp_path):
    phase, stage, guard_dir, receipt_path, receipt = _deadline_receipt_files(tmp_path)
    verified = probe.validate_deadline_receipt(phase, stage, guard_dir, receipt_path)
    assert verified["state"] == "verified_external_deadline_receipt"
    assert verified["resource_cli"]["pid"] == stage["guard_context"]["pid"]
    assert verified["guard_payload_command_sha256"] == receipt["guard_payload_command_sha256"]
    assert verified["phase_start_marker"]["monotonic_seconds"] == 1000


def test_deadline_receipt_excludes_gpu_queue_from_compute_budget(tmp_path):
    phase, stage, guard_dir, receipt_path, receipt = _deadline_receipt_files(tmp_path, phase="measure")
    verified = probe.validate_deadline_receipt(phase, stage, guard_dir, receipt_path)
    assert verified["phase_start_marker"]["name"] == "compute_started"
    assert verified["phase_start_marker"]["monotonic_seconds"] == 1000
    assert verified["admission_started_monotonic_seconds"] == 700
    assert verified["admission_completed_monotonic_seconds"] == 999

    receipt["phase_start_marker"]["monotonic_seconds"] = 998
    marker_content = {
        key: receipt["phase_start_marker"][key]
        for key in ("name", "pid", "starttime", "command_sha256", "monotonic_seconds")
    }
    marker_path = Path(receipt["phase_start_marker"]["path"])
    marker_path.write_text(json.dumps(marker_content))
    receipt["phase_start_marker"]["sha256"] = probe.sha256_file(marker_path)
    receipt["completed_monotonic_seconds"] = 1003
    receipt["elapsed_monotonic_seconds"] = 5
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(probe.ProbeError, match="admission must finish"):
        probe.validate_deadline_receipt(phase, stage, guard_dir, receipt_path)


def test_deadline_receipt_rejects_timeout_and_guard_command_mismatch(tmp_path):
    phase, stage, guard_dir, receipt_path, receipt = _deadline_receipt_files(tmp_path)
    receipt["timed_out"] = True
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(probe.ProbeError, match="completion before"):
        probe.validate_deadline_receipt(phase, stage, guard_dir, receipt_path)

    receipt["timed_out"] = False
    receipt["guard_payload_command_sha256"] = "b" * 64
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(probe.ProbeError, match="supervisor command hash"):
        probe.validate_deadline_receipt(phase, stage, guard_dir, receipt_path)


@pytest.mark.parametrize("field,value", [("pid", 9999), ("starttime", 11111), ("sid", 9999)])
def test_guard_terminal_receipt_rejects_a_different_main_identity(tmp_path, field, value):
    phase, stage, guard_dir, _receipt_path, _receipt = _deadline_receipt_files(tmp_path)
    (guard_dir / "snapshots.jsonl").write_text(json.dumps({
        "task_rss_bytes": probe.GIB,
        "task_pss_bytes": probe.GIB // 2,
    }) + "\n")
    guard = json.loads((guard_dir / "receipt.json").read_text())
    guard["main_identity"][field] = value
    (guard_dir / "receipt.json").write_text(json.dumps(guard))
    with pytest.raises(probe.ProbeError, match="main identity differs"):
        probe.validate_guard_terminal_receipt(phase, stage, guard_dir)


def _synthetic_complete_audit_run(
    root, monkeypatch, *, validation_gpu_index=0, invalid_gpu_memory_phase=None,
):
    (root / "phases").mkdir(parents=True)
    bindings = _synthetic_bindings(root)
    bindings_path = root / "bindings.json"
    probe.write_json_exclusive(bindings_path, bindings)
    _synthetic_sealed_phase(
        root, "prepare", bindings_record=probe.json_file_record(bindings_path), deadline=True,
        extras={"phase_deadline_seconds": 3600},
    )
    runtime_binding = {
        "preflight": {"path": str(root / "preflight.json"), "sha256": "b" * 64},
        "runtime_recipe_sha256": "c" * 64,
        "device": "cuda:0",
    }
    monkeypatch.setattr(
        probe, "_verify_stage_preflight", lambda stage, _bindings: stage["runtime_recipe_binding"],
    )
    train_queries = probe.EXPECTED_ELIGIBLE_COUNTS["train"]
    full_histogram = {str(count): int(count == 16) * train_queries for count in range(17)}
    natural_sampling = {
        "state": "verified_all_query_training_candidate_index_sample",
        "protocol": "TrainingCandidateIndex.sample(raw_query_index, negative_count=16, seed=42, epoch=1)",
        "negative_count_budget": 16,
        "seed": 42,
        "epoch": 1,
        "candidate_index_sha256": "b" * 64,
        "candidate_indices_and_source_positions_matched": True,
        "expected_all_query": {
            "queries": train_queries,
            "negative_graphs": train_queries * 16,
            "negative_count_histogram": full_histogram,
            "sample_binding_sha256": "a" * 64,
        },
        "observed_all_query": {
            "queries": train_queries,
            "negative_graphs": train_queries * 16,
            "negative_count_histogram": full_histogram,
            "sample_binding_sha256": "a" * 64,
        },
        "maximum_negative_count": 16,
    }
    batch_histogram = {str(count): int(count == 16) * 128 for count in range(17)}
    measure_extras = {
        "resource_stage_timings": _synthetic_resource_stage_timings(),
        "resource_timing_scopes": dict(probe.RESOURCE_TIMING_SCOPES),
        "canonical_optimizer_step_scope": probe.CANONICAL_STEP_TIMING_SCOPE,
        "shape_bounds": {
            "coverage": "complete training candidate graph cache plus complete validation graph cache",
        },
        "maximum_shape_pressure": {"state": "complete_componentwise_conservative_shape_pressure_step"},
        "train_scan": {
            "state": "complete_full_training_query_scan",
            "queries": train_queries,
            "unique_queries": train_queries,
            "negative_count_budget": 16,
            "natural_negative_graphs": train_queries * 16,
            "candidate_index_sha256": "b" * 64,
            "natural_sampling": natural_sampling,
        },
        "training_steps": {
            "state": "complete_two_canonical_optimizer_steps",
            "canonical_steps": 2,
            "canonical_batch_queries": [128, 128],
            "canonical_batch_natural_negative_graphs": [2048, 2048],
            "canonical_batch_negative_count_histograms": [batch_histogram, batch_histogram],
        },
        "resource_model_state": {"strict_reload_equal": True, "promotable": False},
    }
    measure_gpu_memory = _synthetic_cuda_memory_report()
    invalid_memory = None
    if invalid_gpu_memory_phase == "measure":
        measure_gpu_memory = None
    elif invalid_gpu_memory_phase == "full-validation":
        invalid_memory = _synthetic_cuda_memory_report()
        invalid_memory["device_sample"]["free_bytes"] = invalid_memory["device_sample"]["total_bytes"] + 1
    measure_extras["gpu_memory"] = measure_gpu_memory
    _synthetic_sealed_phase(
        root, "measure", runtime_binding=runtime_binding, deadline=True, extras=measure_extras,
    )
    validation_extras = {
        "gpu_memory": _synthetic_cuda_memory_report(),
        "eligible_queries": probe.EXPECTED_ELIGIBLE_COUNTS["val"],
        "scores_or_ranks_written": False,
        "selection_metrics_consumed": False,
        "test_evaluated": False,
    }
    if invalid_gpu_memory_phase == "full-validation":
        validation_extras["gpu_memory"] = invalid_memory
    _synthetic_sealed_phase(
        root, "full-validation", runtime_binding=runtime_binding, deadline=True, extras=validation_extras,
        physical_index=validation_gpu_index,
    )
    return root


@pytest.mark.parametrize("artifact", ["stage", "guard", "deadline", "gpu-binding"])
def test_audit_replays_sealed_artifacts_and_rejects_replacement(tmp_path, monkeypatch, artifact):
    root = _synthetic_complete_audit_run(tmp_path / "replay-run", monkeypatch)
    measure_stage = probe._stage_file(root, "measure")
    measure_seal = probe._stage_binding_file(root, "measure")
    seal = json.loads(measure_seal.read_text())
    if artifact == "stage":
        stage = json.loads(measure_stage.read_text())
        stage["elapsed_seconds"] = 999.0
        measure_stage.write_text(json.dumps(stage))
    elif artifact == "guard":
        guard_path = Path(seal["guard_receipt"]["path"])
        guard = json.loads(guard_path.read_text())
        guard["command_sha256"] = "d" * 64
        guard_path.write_text(json.dumps(guard))
    elif artifact == "deadline":
        deadline_path = Path(seal["deadline_binding"]["receipt"]["path"])
        deadline = json.loads(deadline_path.read_text())
        deadline["elapsed_monotonic_seconds"] = 4.0
        deadline_path.write_text(json.dumps(deadline))
    else:
        gpu_binding_path = Path(json.loads(measure_stage.read_text())["gpu_binding"]["path"])
        gpu_binding = json.loads(gpu_binding_path.read_text())
        gpu_binding["min_free_mib"] = 23000
        gpu_binding_path.write_text(json.dumps(gpu_binding))
    with pytest.raises(probe.ProbeError):
        probe.audit_resource_only(SimpleNamespace(run_root=str(root)))


def test_audit_accepts_complete_natural_sampler_count_evidence(tmp_path, monkeypatch):
    root = _synthetic_complete_audit_run(tmp_path / "complete-run", monkeypatch)
    report = probe.audit_resource_only(SimpleNamespace(run_root=str(root)))
    assert report["resource_acceptance"] == "passed_resource_only", report["pending_reasons"]
    assert report["checks"]["complete_training_query_natural_sampler_evidence_and_two_canonical_steps"] is True
    assert report["checks"]["same_guarded_physical_gpu_uuid_for_both_gpu_phases"] is True
    assert report["gpu_binding"]["physical_index"] == 0
    assert report["gpu_binding"]["gpu_uuid"] == "GPU-synthetic-0"
    assert report["gpu_binding"]["min_free_mib"] == 24000
    assert report["checks"]["measure_cuda_allocator_peaks_and_device_memory_sample_valid"] is True
    assert report["checks"]["full_validation_cuda_allocator_peaks_and_device_memory_sample_valid"] is True
    assert report["checks"]["measure_monotonic_resource_stage_timings_valid"] is True
    assert report["checks"]["measure_and_full_validation_elapsed_seconds_valid"] is True


@pytest.mark.parametrize("phase", ["measure", "full-validation"])
def test_audit_stays_pending_without_valid_cuda_memory_stats(tmp_path, monkeypatch, phase):
    root = _synthetic_complete_audit_run(
        tmp_path / f"missing-gpu-memory-{phase}", monkeypatch, invalid_gpu_memory_phase=phase,
    )
    report = probe.audit_resource_only(SimpleNamespace(run_root=str(root)))
    assert report["resource_acceptance"] == "pending"
    check = (
        "measure_cuda_allocator_peaks_and_device_memory_sample_valid"
        if phase == "measure" else "full_validation_cuda_allocator_peaks_and_device_memory_sample_valid"
    )
    assert report["checks"][check] is False
    assert any("memory sample" in reason for reason in report["pending_reasons"])


def test_audit_stays_pending_when_gpu_phases_bind_different_physical_cards(tmp_path, monkeypatch):
    root = _synthetic_complete_audit_run(
        tmp_path / "different-gpus", monkeypatch, validation_gpu_index=1,
    )
    report = probe.audit_resource_only(SimpleNamespace(run_root=str(root)))
    assert report["resource_acceptance"] == "pending"
    assert report["checks"]["same_guarded_physical_gpu_uuid_for_both_gpu_phases"] is False
    assert "gpu_binding" not in report
    assert any("same physical GPU" in reason for reason in report["pending_reasons"])


def test_gpu_binding_receipt_requires_exact_threshold_and_cuda_transport(tmp_path):
    guard_dir = tmp_path / "gpu-guard"
    guard_dir.mkdir()
    command_sha = "f" * 64
    context = {"pid": 4567, "starttime": 89012, "session_id": 4567}
    _synthetic_gpu_binding(
        guard_dir, "measure", context["pid"], context["starttime"], command_sha,
        physical_index=1,
    )
    receipt, record = probe._validate_gpu_binding_receipt(
        guard_dir,
        phase="measure",
        guard_context=context,
        payload_command_sha256=command_sha,
        device="cuda:0",
        expected_uuid="GPU-synthetic-1",
    )
    assert receipt["physical_index"] == 1
    assert receipt["physical_uuid"] == "GPU-synthetic-1"
    assert receipt["logical_device"] == "cuda:0"
    assert receipt["min_free_mib"] == 24000
    assert record["sha256"] == probe.sha256_file(guard_dir / "gpu_binding.json")

    receipt["min_free_mib"] = 23000
    (guard_dir / "gpu_binding.json").write_text(json.dumps(receipt))
    with pytest.raises(probe.ProbeError, match="admission threshold"):
        probe._validate_gpu_binding_receipt(
            guard_dir,
            phase="measure",
            guard_context=context,
            payload_command_sha256=command_sha,
            device="cuda:0",
            expected_uuid="GPU-synthetic-1",
        )


def test_cuda_memory_report_resets_peaks_after_device_selection_and_separates_sample_scopes():
    events = []

    class FakeCuda:
        @staticmethod
        def set_device(device):
            events.append(("set_device", str(device)))

        @staticmethod
        def reset_peak_memory_stats(device):
            events.append(("reset_peak_memory_stats", str(device)))

        @staticmethod
        def synchronize(device):
            events.append(("synchronize", str(device)))

        @staticmethod
        def memory_allocated(device):
            assert str(device) == "cuda:0"
            return 400

        @staticmethod
        def max_memory_allocated(device):
            assert str(device) == "cuda:0"
            return 700

        @staticmethod
        def memory_reserved(device):
            assert str(device) == "cuda:0"
            return 600

        @staticmethod
        def max_memory_reserved(device):
            assert str(device) == "cuda:0"
            return 900

        @staticmethod
        def mem_get_info(device):
            assert str(device) == "cuda:0"
            return 6000, 10000

    fake_torch = SimpleNamespace(cuda=FakeCuda)
    probe._reset_cuda_peak_memory_tracking(fake_torch, "cuda:0")
    report = probe._cuda_memory_report(fake_torch, "cuda:0")

    assert events == [
        ("set_device", "cuda:0"),
        ("reset_peak_memory_stats", "cuda:0"),
        ("synchronize", "cuda:0"),
    ]
    assert report["torch_allocator"] == {
        "allocated_current_bytes": 400,
        "allocated_peak_bytes": 700,
        "reserved_current_bytes": 600,
        "reserved_peak_bytes": 900,
        "scope": "current_process_since_phase_start_peak_reset",
    }
    assert report["device_sample"]["used_bytes"] == 4000
    assert report["device_sample"]["scope"] == "point_in_time_device_wide_after_phase_end_synchronization"
    assert report["interpretation"]["device_sample_is_phase_peak"] is False
    assert report["interpretation"]["device_sample_may_include_other_processes"] is True
    assert probe._valid_cuda_memory_report(report) is True


def test_audit_rejects_inconsistent_natural_count_histogram_and_budget():
    queries = probe.EXPECTED_ELIGIBLE_COUNTS["train"]
    histogram = {str(count): int(count == 16) * queries for count in range(17)}
    summary = {
        "queries": queries,
        "negative_graphs": queries * 16,
        "negative_count_histogram": histogram.copy(),
        "sample_binding_sha256": "a" * 64,
    }
    scan = {
        "natural_negative_graphs": queries * 16,
        "candidate_index_sha256": "b" * 64,
        "natural_sampling": {
            "state": "verified_all_query_training_candidate_index_sample",
            "protocol": "TrainingCandidateIndex.sample(raw_query_index, negative_count=16, seed=42, epoch=1)",
            "negative_count_budget": 16,
            "seed": 42,
            "epoch": 1,
            "candidate_index_sha256": "b" * 64,
            "candidate_indices_and_source_positions_matched": True,
            "expected_all_query": copy.deepcopy(summary),
            "observed_all_query": copy.deepcopy(summary),
            "maximum_negative_count": 16,
        },
    }
    assert probe._valid_natural_sampling_evidence(scan)

    scan["natural_sampling"]["expected_all_query"]["negative_count_histogram"]["15"] = 1
    scan["natural_sampling"]["expected_all_query"]["negative_count_histogram"]["16"] -= 1
    assert not probe._valid_natural_sampling_evidence(scan)

    scan["natural_sampling"]["expected_all_query"] = copy.deepcopy(summary)
    scan["natural_sampling"]["maximum_negative_count"] = 17
    assert not probe._valid_natural_sampling_evidence(scan)


def test_cli_imports_resource_utility_without_importing_torch():
    script = Path(__file__).resolve().parents[1] / "probe_a35_ce_resources.py"
    command = [
        sys.executable,
        "-c",
        "import sys; import SpecEmbedding.utils.a35_ce_resource_probe; "
        "assert 'torch' not in sys.modules",
    ]
    result = subprocess.run(command, cwd=script.parent, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def _synthetic_natural_sampling_batch():
    import numpy as np
    import torch

    from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

    pool_sizes = [1, 3, 0, 16]
    query_count = len(pool_sizes)
    row_width = 1 + max(pool_sizes)
    candidate_indices = np.full((query_count, row_width), -1, dtype=np.int32)
    source_positions = np.full((query_count, row_width), -1, dtype=np.int16)
    positive_mask = np.zeros((query_count, row_width), dtype=np.bool_)
    target_identities = [f"target-{query}" for query in range(query_count)]
    molecule_identities = list(target_identities)
    molecule_smiles = ["C"] * query_count
    next_molecule = query_count
    for query, pool_size in enumerate(pool_sizes):
        candidate_indices[query, 0] = query
        source_positions[query, 0] = 5
        positive_mask[query, 0] = True
        for offset in range(pool_size):
            candidate_indices[query, offset + 1] = next_molecule
            source_positions[query, offset + 1] = offset + 10
            molecule_identities.append(f"negative-{next_molecule}")
            molecule_smiles.append("C")
            next_molecule += 1
    for array in (candidate_indices, source_positions, positive_mask):
        array.setflags(write=False)
    raw_queries = np.asarray([101, 102, 103, 104], dtype=np.int64)
    query_target_rows = np.arange(query_count, dtype=np.int32)
    query_target_rows.setflags(write=False)
    raw_queries.setflags(write=False)
    candidate_index = TrainingCandidateIndex(
        {
            "graph_policy": "rdkit_sanitized",
            "target_smiles": ["C"] * query_count,
            "target_identity_2d": target_identities,
            "mol_smiles": molecule_smiles,
            "mol_identity_2d": molecule_identities,
            "candidate_indices": candidate_indices,
            "source_positions": source_positions,
            "positive_mask": positive_mask,
            "query_target_rows": query_target_rows,
            "raw_query_indices": raw_queries,
        },
        {"dataset_manifest_sha256": "d" * 64},
        pool_cache_size=128,
    )
    samples = [
        candidate_index.sample(raw, negative_count=16, seed=42, epoch=1)
        for raw in raw_queries.tolist()
    ]
    sampled_counts = [len(sample.molecule_indices) for sample in samples]
    molecule_bindings = np.concatenate([sample.molecule_indices for sample in samples])
    position_bindings = np.concatenate([sample.source_positions for sample in samples])
    pointers = np.asarray([0, *np.cumsum(sampled_counts).tolist()], dtype=np.int64)
    return candidate_index, SimpleNamespace(
        raw_query_indices=torch.as_tensor(raw_queries.copy()),
        candidate_indices=torch.as_tensor(molecule_bindings.copy()),
        source_positions=torch.as_tensor(position_bindings.copy()),
        negative_ptr=torch.as_tensor(pointers),
    )


def test_a35_natural_sampler_replays_small_and_empty_pools():
    import hashlib

    import torch
    from torch_geometric.data import Batch, Data

    candidate_index, batch = _synthetic_natural_sampling_batch()
    expected_digest = hashlib.sha256()
    observed_digest = hashlib.sha256()
    assert probe._verify_natural_sampling_batch(
        batch, candidate_index, expected_digest, observed_digest,
    ) == [1, 3, 0, 16]
    assert expected_digest.digest() == observed_digest.digest()

    def graph():
        return Data(x=torch.ones((1, 1), dtype=torch.long), edge_index=torch.empty((2, 0), dtype=torch.long))

    batch.anchor = (
        torch.zeros((4, 100)), None, torch.zeros((4, 100), dtype=torch.bool),
        Batch.from_data_list([graph() for _ in range(4)]), None,
    )
    batch.negative_graphs = Batch.from_data_list([graph() for _ in range(20)])
    shape = probe._batch_shape_record(batch)
    expected_histogram = {str(count): 0 for count in range(17)}
    expected_histogram.update({"0": 1, "1": 1, "3": 1, "16": 1})
    assert shape["negative_graphs"] == 20
    assert shape["negative_count_min"] == 0 and shape["negative_count_max"] == 16
    assert shape["negative_count_histogram"] == expected_histogram


def test_a35_natural_sampler_rejects_wrong_per_query_count():
    import hashlib

    import torch

    candidate_index, batch = _synthetic_natural_sampling_batch()
    batch.negative_ptr = torch.as_tensor([0, 1, 4, 4, 19])
    batch.candidate_indices = batch.candidate_indices[:-1]
    batch.source_positions = batch.source_positions[:-1]
    with pytest.raises(probe.ProbeError, match="differs from TrainingCandidateIndex.sample"):
        probe._verify_natural_sampling_batch(
            batch, candidate_index, hashlib.sha256(), hashlib.sha256(),
        )


def test_a35_gpu_resource_workspace_is_guard_scoped_and_must_be_fresh(tmp_path):
    guard_dir = tmp_path / "guard02"
    guard_dir.mkdir()
    workspace = probe._new_guard_resource_workspace(guard_dir)
    assert workspace == guard_dir / "resource_workspace"
    assert workspace.is_dir()
    with pytest.raises(probe.ProbeError, match="workspace already exists"):
        probe._new_guard_resource_workspace(guard_dir)


def _set_external_runtime_environment(monkeypatch, storage_root: Path, runtime_root: Path) -> dict[str, str]:
    from SpecEmbedding.utils.storage import storage_environment

    environment = storage_environment(storage_root, runtime_root)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
        if name not in {
            "SPECEMBEDDING_STORAGE_ROOT", "SPECEMBEDDING_DATA_ROOT", "SPECEMBEDDING_RUNTIME_ROOT",
        }:
            Path(value).mkdir(parents=True, exist_ok=True)
    return environment


@pytest.mark.parametrize("phase", ["measure", "full-validation"])
def test_a35_gpu_runtime_keeps_temp_socket_under_short_external_root(monkeypatch, phase):
    import tempfile as tempfile_module

    monkeypatch.setattr(tempfile_module, "tempdir", None)
    with tempfile.TemporaryDirectory(prefix="a35-", dir="/tmp") as temporary:
        base = Path(temporary)
        storage_root = base / "storage"
        storage_root.mkdir()
        runtime_root = storage_root / "runtime" / "short"
        environment = _set_external_runtime_environment(monkeypatch, storage_root, runtime_root)
        guard_dir = base / "guard"
        guard_dir.mkdir()
        workspace = probe._new_guard_resource_workspace(guard_dir)

        probe._configure_runtime_dirs(workspace, phase)

        expected_tmpdir = Path(environment["TMPDIR"]).resolve()
        assert Path(os.environ["TMPDIR"]).resolve() == expected_tmpdir
        assert Path(tempfile_module.gettempdir()).resolve() == expected_tmpdir
        assert expected_tmpdir.is_relative_to(runtime_root.resolve())
        phase_runtime = workspace / "runtime" / phase
        assert (phase_runtime / "torch").is_dir()
        assert (phase_runtime / "xdg").is_dir()
        assert (phase_runtime / "numba").is_dir()
        assert (phase_runtime / "matplotlib").is_dir()
        assert not (phase_runtime / "tmp").exists()


def test_a35_gpu_runtime_rejects_old_length_external_tmpdir_before_phase_setup(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="a35-", dir="/tmp") as temporary:
        base = Path(temporary)
        storage_root = base / "storage"
        storage_root.mkdir()
        runtime_prefix = storage_root / "runtime"
        tmpdir_bytes = 83
        component_bytes = tmpdir_bytes - len(os.fsencode(str(runtime_prefix))) - 1 - len(os.fsencode("/tmp"))
        assert component_bytes > 0
        runtime_root = runtime_prefix / ("x" * component_bytes)
        environment = _set_external_runtime_environment(monkeypatch, storage_root, runtime_root)
        assert len(os.fsencode(environment["TMPDIR"])) == tmpdir_bytes

        workspace = base / "guard" / "resource_workspace"
        workspace.mkdir(parents=True)
        with pytest.raises(probe.ProbeError, match="AF_UNIX resource-sharer path budget"):
            probe._configure_runtime_dirs(workspace, "full-validation")
        assert not (workspace / "runtime" / "full-validation").exists()


def test_a35_full_validation_uses_new_guard_workspace_and_preserves_old_runtime(
    monkeypatch,
):
    import tempfile as tempfile_module

    monkeypatch.setattr(tempfile_module, "tempdir", None)
    with tempfile.TemporaryDirectory(prefix="a35-", dir="/tmp") as temporary:
        base = Path(temporary)
        storage_root = base / "storage"
        storage_root.mkdir()
        runtime_root = storage_root / "runtime" / "a35fv02"
        environment = _set_external_runtime_environment(monkeypatch, storage_root, runtime_root)

        run_root = base / "run"
        old_runtime = run_root / "runtime" / "full-validation"
        old_runtime.mkdir(parents=True)
        old_runtime_marker = old_runtime / "failed-attempt.marker"
        old_runtime_marker.write_text("preserve old failed attempt\n", encoding="utf-8")
        old_progress = run_root / "progress" / "full-validation.json"
        old_progress.parent.mkdir(parents=True)
        old_progress.write_text('{"state":"old-failed-attempt"}\n', encoding="utf-8")
        old_progress_bytes = old_progress.read_bytes()
        old_runtime_bytes = old_runtime_marker.read_bytes()
        guard_dir = base / "guard04"
        guard_dir.mkdir()

        guard_context = {"pid": 4321, "starttime": 123456, "session_id": 4321}
        gpu_binding = {"physical_index": 1, "physical_uuid": "GPU-synthetic-1"}
        measure_report = {
            "state": "complete",
            "resource_model_state": {"promotable": False},
        }
        monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_UUID", "GPU-synthetic-1")
        monkeypatch.setattr(probe, "validate_guard_context", lambda _phase: guard_context)
        monkeypatch.setattr(probe, "_resource_cli_identity", lambda: (["synthetic"], "a" * 64))
        monkeypatch.setattr(
            probe,
            "_validate_gpu_binding_receipt",
            lambda *_args, **_kwargs: (gpu_binding, {"path": "synthetic", "sha256": "b" * 64}),
        )
        monkeypatch.setattr(probe, "_verify_prepare_binding", lambda _root: ({}, {}))
        monkeypatch.setattr(
            probe, "_verify_sealed_phase", lambda _root, _phase: (measure_report, {}),
        )
        monkeypatch.setattr(probe, "_verify_stage_gpu_binding", lambda _stage, _phase: gpu_binding)

        class StopBeforeCompute(RuntimeError):
            pass

        class StopAtDeadlineEntry:
            def __enter__(self):
                raise StopBeforeCompute

            def __exit__(self, exc_type, exc, traceback):
                return False

        monkeypatch.setattr(
            probe, "bounded_deadline", lambda *_args, **_kwargs: StopAtDeadlineEntry(),
        )
        args = SimpleNamespace(
            device="cuda:0",
            run_root=str(run_root),
            guard_output_dir=str(guard_dir),
            preflight_manifest=str(base / "unused-preflight.json"),
            deadline_seconds=10,
        )

        with pytest.raises(StopBeforeCompute):
            probe.full_validation_phase(args)

        workspace = guard_dir / "resource_workspace"
        phase_runtime = workspace / "runtime" / "full-validation"
        progress = workspace / "progress" / "full-validation.json"
        assert phase_runtime.is_dir()
        assert progress.is_file()
        assert Path(tempfile_module.gettempdir()).resolve() == Path(environment["TMPDIR"]).resolve()
        assert not (phase_runtime / "tmp").exists()
        assert old_runtime_marker.read_bytes() == old_runtime_bytes
        assert old_progress.read_bytes() == old_progress_bytes
        assert not probe._stage_file(run_root, "full-validation").exists()

        with pytest.raises(probe.ProbeError, match="workspace already exists"):
            probe.full_validation_phase(args)


def test_a35_measure_hashlib_uses_module_scope_before_scan():
    import ast
    import inspect

    function = ast.parse(inspect.getsource(probe.measure_phase)).body[0]
    local_hashlib_imports = [
        alias.name
        for node in ast.walk(function)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "hashlib"
    ] + [
        node.module
        for node in ast.walk(function)
        if isinstance(node, ast.ImportFrom) and node.module == "hashlib"
    ]
    assert local_hashlib_imports == []


def test_a35_measure_progress_records_resource_stages_in_one_guard_workspace_file(tmp_path):
    import ast
    import inspect

    guard_workspace = tmp_path / "measure-guard" / "resource_workspace"
    progress_path = guard_workspace / "progress" / "measure.json"
    timings = _synthetic_resource_stage_timings()
    required_stages = [
        "train_scan_started",
        "natural_scan_complete",
        "canonical_step_started",
        "canonical_step_complete",
        "synthetic_pressure_started",
        "synthetic_pressure_complete",
        "save_reload_started",
        "save_reload_complete",
    ]
    for stage in required_stages:
        probe._write_measure_progress(
            progress_path, stage, completed_queries=194119, expected_queries=194119, batches_scanned=1517,
            resource_stage_timings=timings,
        )
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    assert progress == {
        "phase": "measure",
        "state": "running",
        "resource_stage": "save_reload_complete",
        "completed_queries": 194119,
        "expected_queries": 194119,
        "batches_scanned": 1517,
        "resource_stage_timings": timings,
        "resource_timing_scopes": probe.RESOURCE_TIMING_SCOPES,
    }
    assert progress_path == guard_workspace / "progress" / "measure.json"

    class StageCalls(ast.NodeVisitor):
        def __init__(self):
            self.values = []

        def visit_Call(self, node):
            if (isinstance(node.func, ast.Name) and node.func.id == "_write_measure_progress"
                    and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)):
                self.values.append(node.args[1].value)
            self.generic_visit(node)

    tree = ast.parse(inspect.getsource(probe.measure_phase))
    calls = StageCalls()
    calls.visit(tree)
    stage_positions = [calls.values.index(stage) for stage in required_stages]
    assert stage_positions == sorted(stage_positions)


def test_a35_cpu_synthetic_candidate_trainer_pressure_and_reload_contract(tmp_path, monkeypatch):
    """Exercise shared GINE-probe call contracts on a fully synthetic CPU batch."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_adduct import bind_candidate_spectrum_conditions
    from SpecEmbedding.data.datasets_align import AlignGraphDataset
    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
    from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
    from SpecEmbedding.utils.spectrum_condition_metadata import (
        SpectrumConditionMetadata,
        sequence_sha256,
    )
    from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

    class TinyCEModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.spectrum_conditioning = SimpleNamespace(mode="ce_only")
            self.spec_projection = torch.nn.Linear(2, 8)
            self.ce_projection = torch.nn.Linear(2, 8)
            self.mol_projection = torch.nn.Linear(1, 8)
            self.logit_scale = torch.nn.Parameter(torch.tensor(1.0))

        def encode_mol(self, graphs):
            batch = graphs.batch
            node_values = graphs.x[:, :1].to(dtype=torch.float32)
            pooled = node_values.new_zeros((graphs.num_graphs, 1))
            pooled.index_add_(0, batch, node_values)
            counts = torch.bincount(batch, minlength=graphs.num_graphs).to(dtype=torch.float32).clamp_min(1)
            pooled = pooled / counts.unsqueeze(1)
            return self.mol_projection(pooled)

        def forward(self, mz, intensity, mask, graphs, *, collision_energy, collision_energy_known):
            valid = (~mask).to(dtype=mz.dtype)
            counts = valid.sum(dim=1).clamp_min(1)
            mz_mean = (mz * valid).sum(dim=1) / counts
            intensity_mean = (intensity * valid).sum(dim=1) / counts
            spec = self.spec_projection(torch.stack((mz_mean / 200.0, intensity_mean), dim=1))
            ce = torch.nan_to_num(collision_energy, nan=0.0) / 100.0
            ce_features = torch.stack((ce, collision_energy_known.to(dtype=ce.dtype)), dim=1)
            spec = spec + self.ce_projection(ce_features)
            return spec, self.encode_mol(graphs), self.get_logit_scale()

        def get_logit_scale(self):
            return self.logit_scale.exp().clamp(max=100)

    query_count = 128
    target_smiles = "CCO"
    manifest_sha = "c" * 64
    negative_smiles = ["C" * atoms for atoms in range(1, 17)]
    molecule_smiles = [target_smiles, *negative_smiles]
    candidate_metadata = {
        "graph_policy": "rdkit_sanitized",
        "target_smiles": [target_smiles],
        "target_identity_2d": ["target-identity"],
        "mol_smiles": molecule_smiles,
        "mol_identity_2d": ["target-identity", *(f"negative-{i}" for i in range(16))],
        "candidate_indices": np.arange(17, dtype=np.int32).reshape(1, -1),
        "source_positions": np.arange(17, dtype=np.int16).reshape(1, -1),
        "positive_mask": np.asarray([[True, *([False] * 16)]], dtype=np.bool_),
        "query_target_rows": np.zeros(query_count, dtype=np.int32),
        "raw_query_indices": np.arange(query_count, dtype=np.int32),
    }
    candidates = TrainingCandidateIndex(
        candidate_metadata,
        {"dataset_manifest_sha256": manifest_sha},
        pool_cache_size=128,
    )

    def sequence(index):
        return {
            "mz": np.asarray([100.0 + index % 7, 40.0, 20.0], dtype=np.float32),
            "intensity": np.asarray([1.0, 0.5, 0.25], dtype=np.float32),
            "mask": np.asarray([False, False, False], dtype=np.bool_),
            "smiles": target_smiles,
        }

    sequences = [sequence(index) for index in range(query_count)]
    base = AlignGraphDataset(
        data={"target-identity": sequences},
        keys=["target-identity"],
        n_views=1,
        is_augment=False,
        full_spectra=True,
        graph_cache_size=1,
        graph_policy="rdkit_sanitized",
        augment_config={
            "prob": 0.0,
            "node_drop_rate": 0.0,
            "edge_mask_rate": 0.0,
            "removal_max": 0.0,
            "removal_intensity": 0.0,
            "rate_intensity": 0.0,
        },
    )
    from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset

    dataset = CandidateAlignDataset(
        base,
        candidates,
        dataset_manifest_sha256=manifest_sha,
        negative_count=16,
        seed=42,
        graph_cache_size=16,
    )
    condition_rows = [
        {
            "raw_query_index": index,
            "identity_2d": "target-identity",
            "smiles": target_smiles,
            "sequence_sha256": sequence_sha256(sequences[index]),
            "adduct_id": 0,
            "collision_energy_input_float32": 35.0,
            "collision_energy_known": True,
        }
        for index in range(query_count)
    ]
    condition_metadata = SpectrumConditionMetadata(
        {"split": "train", "rows": condition_rows},
        {"source": {"dataset_manifest_sha256": manifest_sha}},
    )
    bind_candidate_spectrum_conditions(dataset, condition_metadata)
    dataset.set_epoch(1)
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        collate_fn=candidate_align_collate_fn,
    )
    batch = next(iter(loader))
    assert len(batch.raw_query_indices) == 128
    assert torch.equal(batch.negative_ptr[1:] - batch.negative_ptr[:-1], torch.full((128,), 16))
    assert batch.collision_energy.dtype is torch.float32
    assert batch.collision_energy_known.dtype is torch.bool

    model = TinyCEModel()
    trainer = probe._init_candidate_trainer(
        model, loader, torch.device("cpu"), tmp_path / "trainer", candidate_loss_weight=2.0,
    )
    assert isinstance(trainer, CandidateTrainerAlign)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss, count = trainer.training_batch_loss(batch)
        assert count == 128 and torch.isfinite(loss)
        loss.backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
        optimizer.step()

    from SpecEmbedding.data.graph_utils import smiles_to_graph

    pressure_graph = smiles_to_graph("C" * 24, graph_policy="rdkit_sanitized")
    pressure = probe._pressure_step(model, trainer, optimizer, batch, pressure_graph, torch.device("cpu"))
    assert pressure["state"] == "complete_componentwise_conservative_shape_pressure_step"
    assert pressure["queries"] == 128 and pressure["negative_graphs"] == 128 * 16
    assert pressure["synthetic_negatives_per_query"] == 16
    assert pressure["optimizer_step"] is True and pressure["gradient_norm_finite"] is True

    before_reload = {name: value.detach().clone() for name, value in model.state_dict().items()}
    original_load = torch.load

    def perturb_then_load(*args, **kwargs):
        with torch.no_grad():
            model.logit_scale.add_(1.0)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", perturb_then_load)
    state = probe._roundtrip_resource_model_state(model, tmp_path / "resource_only_state.pt")
    assert state["strict_reload_equal"] is True
    assert state["resource_only"] is True and state["formal_checkpoint"] is False
    assert state["promotable"] is False and state["optimizer_state_saved"] is False
    assert all(torch.equal(model.state_dict()[name], value) for name, value in before_reload.items())


def test_a35_synthetic_shape_store_scan_and_npz_archive_contract(tmp_path):
    import hashlib

    import numpy as np
    import torch
    from torch_geometric.data import Data

    class TinyShapeStore:
        def __init__(self, root, graphs):
            self.root = root
            self.graphs = graphs
            self.manifest = {
                "files": {
                    "node_ptr": {"filename": "node_ptr.bin", "shape": [3]},
                    "edge_ptr": {"filename": "edge_ptr.bin", "shape": [3]},
                    "x": {"shape": [8, 9]},
                    "edge_index": {"shape": [10, 2]},
                },
            }

        def __len__(self):
            return len(self.graphs)

        def __getitem__(self, index):
            return self.graphs[index]

    root = tmp_path / "shape-store"
    root.mkdir()
    node_ptr_path, edge_ptr_path = root / "node_ptr.bin", root / "edge_ptr.bin"
    np.asarray([0, 5, 8], dtype="<i8").tofile(node_ptr_path)
    np.asarray([0, 2, 10], dtype="<i8").tofile(edge_ptr_path)
    (root / "manifest.json").write_text("{}", encoding="utf-8")
    (root / "audit.json").write_text("{}", encoding="utf-8")

    def graph(nodes, edges):
        edge_index = torch.zeros((2, edges), dtype=torch.long)
        if edges:
            edge_index[1] = torch.arange(edges, dtype=torch.long) % nodes
        return Data(
            x=torch.ones((nodes, 9), dtype=torch.long),
            edge_index=edge_index,
            edge_attr=torch.ones((edges, 3), dtype=torch.long),
            graph_size_features=torch.zeros(4, dtype=torch.float32),
        )

    store = TinyShapeStore(root, [graph(5, 2), graph(3, 8)])
    store.manifest["files"]["node_ptr"]["sha256"] = hashlib.sha256(node_ptr_path.read_bytes()).hexdigest()
    store.manifest["files"]["edge_ptr"]["sha256"] = hashlib.sha256(edge_ptr_path.read_bytes()).hexdigest()
    bounds = probe._scan_graph_store_shape(store)
    assert bounds["state"] == "complete_full_graph_shape_scan"
    assert bounds["molecules"] == bounds["scanned_molecules"] == 2
    assert bounds["max_nodes"] == 5 and bounds["max_nodes_molecule_index"] == 0
    assert bounds["max_edges"] == 8 and bounds["max_edges_molecule_index"] == 1

    archive_path = tmp_path / "max_shape_graphs.npz"
    receipt = probe._serialize_max_shape_graphs(archive_path, store[0], store[1])
    assert receipt["format"] == "npz_allow_pickle_false"
    with np.load(archive_path, allow_pickle=False) as arrays:
        assert arrays["node_x"].shape == (5, 9)
        assert arrays["edge_edge_index"].shape == (2, 8)
        assert arrays["edge_edge_attr"].shape == (8, 3)


def test_a35_recipe_accepts_exact_a12_model_dict_and_rejects_added_type_tag():
    parent = {
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 16,
            "dim_target": 8,
            "feedward_activation": "relu",
        },
        "mol_encoder": {
            "emb_dim": 8,
            "n_layers": 2,
            "dropout_rate": 0.0,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.07},
    }
    runtime = {"model": {**parent, "spectrum_conditioning": dict(probe.CE_SETTINGS)}}
    bindings = {
        "baseline_parent": {
            "model_config": parent,
            "weights_loaded": False,
            "training_initialization": "fresh_seed_42_constructor_only",
        },
    }
    model, stripped = probe._assert_model_recipe(runtime, bindings)
    assert stripped == parent
    assert model["spectrum_conditioning"] == probe.CE_SETTINGS

    tagged_parent = {**parent, "type": "gine"}
    tagged_runtime = {"model": {**tagged_parent, "spectrum_conditioning": dict(probe.CE_SETTINGS)}}
    with pytest.raises(probe.ProbeError, match="changes more than the CE-only"):
        probe._assert_model_recipe(tagged_runtime, bindings)


def test_fresh_model_comparison_follows_formal_molecule_then_spectrum_rng_order(monkeypatch):
    import SpecEmbedding.models_align as align_module
    import SpecEmbedding.models_precursor_delta as spectrum_module

    parent = {
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 16,
            "dim_target": 8,
            "feedward_activation": "relu",
        },
        "mol_encoder": {
            "emb_dim": 8,
            "n_layers": 2,
            "dropout_rate": 0.0,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.07},
    }
    conditioned = {**parent, "spectrum_conditioning": dict(probe.CE_SETTINGS)}
    events = []
    original_gine = align_module.GINEEncoder
    original_spec_builder = spectrum_module.build_spectrum_encoder
    original_alignment_model = align_module.SpecMolAlignModel

    def record_gine(*args, **kwargs):
        events.append("molecule")
        return original_gine(*args, **kwargs)

    def record_spectrum(config):
        events.append("spectrum")
        return original_spec_builder(config)

    class RecordingAlignmentModel(original_alignment_model):
        def __init__(self, *args, **kwargs):
            events.append("alignment")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(align_module, "GINEEncoder", record_gine)
    monkeypatch.setattr(spectrum_module, "build_spectrum_encoder", record_spectrum)
    monkeypatch.setattr(align_module, "SpecMolAlignModel", RecordingAlignmentModel)

    comparison = probe._compare_fresh_initializations(parent, conditioned)
    assert events == ["molecule", "spectrum", "alignment"] * 2
    assert comparison["state"] == "complete_fresh_seed_initialization_comparison"
    assert comparison["parent_weights_loaded"] is False
    assert comparison["copied_projection_columns_equal"] is True
    assert comparison["projection_bias_equal"] is True


def test_a12_parent_evidence_binds_fixed_promotion_audit_and_verification(tmp_path):
    model_config = {
        "spec_encoder": {"embedding_dim": 8},
        "mol_encoder": {"emb_dim": 8},
        "align": {"final_dim": 8},
    }
    checkpoint_path = str((tmp_path / "best_model_stage2.pth").resolve())
    selection_path = str((tmp_path / "alignment_selection.json").resolve())
    checkpoint_sha = "1" * 64
    selection_sha = "2" * 64
    checkpoint_record = {"path": checkpoint_path, "sha256": checkpoint_sha}
    selection_record = {"path": selection_path, "sha256": selection_sha}
    selection = {"model_config": model_config}

    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps({
        "state": "complete_validation_audit",
        "selected_epoch": 22,
        "test_evaluated_by_this_audit": False,
    }))
    audit_sha = probe.sha256_file(audit_path)
    verification_path = tmp_path / "verification.json"
    verification_path.write_text(json.dumps({
        "state": "complete",
        "scope": "Post-audit full artifact hashes and strict CPU checkpoint construction; no training/test or promotion",
        "receipt_sha256": audit_sha,
        "strict_model_loading": {
            "checkpoint": checkpoint_path,
            "checkpoint_sha256": checkpoint_sha,
            "selection": selection_path,
            "selection_sha256": selection_sha,
            "expected_epoch_counts": probe.EXPECTED_ELIGIBLE_COUNTS,
            "exclude_val_query_indices": probe.EXPECTED_EXCLUSIONS,
            "tokenizer_config": {"max_len": 100, "show_progress_bar": True},
            "model_type": "gine",
            "model_config": model_config,
        },
    }))
    verification_sha = probe.sha256_file(verification_path)
    decision_path = tmp_path / "decision.json"
    decision = {
        "state": "complete_finalization",
        "incumbent": "A12",
        "decisions": {
            "a12": {
                "state": "final_decision",
                "promoted": True,
                "selected_epoch": 22,
                "selected_checkpoint": checkpoint_path,
                "checkpoint_sha256": checkpoint_sha,
                "selection_sha256": selection_sha,
                "seed": 42,
                "split": "validation",
                "test_used": False,
                "audit": str(audit_path.resolve()),
                "audit_sha256": audit_sha,
                "verification_sha256": verification_sha,
            },
        },
    }
    decision_path.write_text(json.dumps(decision))
    pins = {
        "checkpoint": checkpoint_sha,
        "selection": selection_sha,
        "decision": probe.sha256_file(decision_path),
        "audit": audit_sha,
        "verification": verification_sha,
    }
    evidence = probe._validate_a12_parent_evidence(
        checkpoint_record=checkpoint_record,
        selection_record=selection_record,
        selection=selection,
        decision_path=decision_path,
        audit_path=audit_path,
        verification_path=verification_path,
        expected_hashes=pins,
    )
    assert evidence["decision"]["sha256"] == pins["decision"]
    assert evidence["audit_receipt"]["sha256"] == pins["audit"]

    decision["decisions"]["a12"]["selected_epoch"] = 23
    decision_path.write_text(json.dumps(decision))
    pins["decision"] = probe.sha256_file(decision_path)
    with pytest.raises(probe.ProbeError, match="final decision does not bind"):
        probe._validate_a12_parent_evidence(
            checkpoint_record=checkpoint_record,
            selection_record=selection_record,
            selection=selection,
            decision_path=decision_path,
            audit_path=audit_path,
            verification_path=verification_path,
            expected_hashes=pins,
        )

