"""Validate A35 dispatch evidence, then run the existing scientific completion audit."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping

import yaml

from SpecEmbedding.utils import a35_gpu_stage, optimization_audit
from SpecEmbedding.utils.fulltrain import sha256_file

SCHEMA = "a35-completion-audit-v1"
SCIENTIFIC_COMMIT = "c2a4371bdc90df056b00ebbf929dba95ffe119e5"
DISPATCHER_COMMIT = "28829abb6855497159cd5f4c695bbe9aad37bd8c"
A12_SELECTION_SHA256 = optimization_audit.A12_SELECTION_SHA256
A12_SELECTION_PATH = Path(
    "/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256"
    "/alignment42_topk256/alignment_selection.json"
)
GPU_SETTINGS = {
    "min_free_mib": 24_000,
    "max_utilization": 100,
    "poll_seconds": 30,
    "hold_seconds": 120,
}
MEMORY_BUDGET = {
    "main_as_bytes": 64 * 1024**4,
    "main_data_bytes": 32 * 1024**3,
    "task_rss_stop_bytes": 48 * 1024**3,
    "min_host_available_bytes": 321 * 1024**3,
    "max_owned_children": 4,
    "worker_data_bytes": 8 * 1024**3,
}
BASELINE_CHECKS = {
    "saved_score_ranks_and_metrics_reconstructed",
    "full_eligible_query_order",
    "full_candidate_molecule_encoding",
    "checkpoint_selection_config_and_input_fingerprints",
    "guard_terminal_clean",
    "no_CE_in_parent",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _json(path: Path, label: str) -> dict[str, Any]:
    _require(not path.is_symlink() and path.is_file(), f"Missing or unsafe {label}: {path}")
    _require(path.stat().st_size <= a35_gpu_stage.MAX_JSON_BYTES, f"{label} exceeds the bounded JSON size")
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"{label} must be a JSON object")
    return value


def _file_record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def _digest(value: Any, label: str) -> str:
    _require(isinstance(value, str) and len(value) == 64
             and not set(value) - set("0123456789abcdef"), f"Invalid {label} SHA-256")
    return value


def _record(value: Any, label: str, *, path: Path | None = None) -> dict[str, str]:
    _require(isinstance(value, Mapping) and set(value) == {"path", "sha256"},
             f"{label} must contain exactly path and sha256")
    _require(isinstance(value["path"], str), f"{label} path must be a string")
    supplied_path = Path(value["path"])
    _require(supplied_path.is_absolute() and not supplied_path.is_symlink(),
             f"{label} path must be absolute and non-symlink")
    observed = {"path": str(supplied_path.resolve()), "sha256": _digest(value["sha256"], label)}
    _require(path is None or observed["path"] == str(path.resolve()), f"{label} points to another file")
    actual_path = Path(observed["path"])
    _require(not actual_path.is_symlink() and actual_path.is_file(), f"{label} file is missing or unsafe")
    _require(sha256_file(actual_path) == observed["sha256"], f"{label} file SHA-256 mismatch")
    return observed


def _canonical_digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _verify_git_worktree(root: str | Path, expected_commit: str, label: str) -> dict[str, Any]:
    source_root = Path(root).expanduser()
    _require(source_root.is_absolute() and source_root.resolve(strict=True) == source_root
             and source_root.is_dir(), f"{label} source root is missing, noncanonical, or unsafe")
    try:
        head = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(source_root), "status", "--porcelain=v1", "--untracked-files=all"],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Cannot verify the {label} git worktree: {error}") from error
    _require(head == expected_commit and status == "",
             f"{label} source worktree is not the expected clean commit")
    return {"root": str(source_root), "git_commit": head, "clean": True}


def _load_inputs(run_root: Path) -> dict[str, Any]:
    status_path = run_root / "status.json"
    _require(not status_path.exists() and not status_path.is_symlink(),
             "A35 dispatch audit requires the runner status.json to remain absent")
    manifest_path = run_root / "inputs_and_commands.json"
    manifest = _json(manifest_path, "A35 manifest")
    manifest_sha = sha256_file(manifest_path)
    _require(manifest.get("git_commit") == SCIENTIFIC_COMMIT
             and manifest.get("device") == "cuda:0" and manifest.get("gpu") == 0,
             "A35 manifest is not bound to frozen R2 / logical cuda:0 / planned physical GPU 0")
    runtime_path = run_root / "runtime_params.yaml"
    _require(not runtime_path.is_symlink() and runtime_path.is_file(), "A35 runtime config is missing or unsafe")
    runtime_sha = sha256_file(runtime_path)
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    _require(runtime == manifest.get("runtime_config"), "A35 runtime config differs from the manifest")
    source_value = manifest.get("source_config")
    _require(isinstance(source_value, str), "A35 original source config path is missing")
    source_path = Path(source_value)
    _require(source_path.is_absolute() and not source_path.is_symlink() and source_path.is_file(),
             "A35 original source config is missing or unsafe")
    source_sha = _digest(manifest.get("source_config_sha256"), "A35 source config")
    _require(sha256_file(source_path) == source_sha, "A35 source config differs from its manifest SHA")

    fulltrain = runtime.get("fulltrain", {})
    _require(fulltrain.get("expected_counts") == optimization_audit.EXPECTED_FULL_COUNTS
             and fulltrain.get("exclude_val_query_indices") == optimization_audit.EXPECTED_EXCLUSIONS,
             "A35 runtime does not contain the full v1.5 train/validation/test counts and exclusions")
    _require(runtime.get("train", {}).get("align", {}).get("batch_size") == 128,
             "A35 runtime batch size differs from the frozen full-training protocol")
    _require(not manifest.get("test_used", False), "A35 manifest reports test use")

    dataset_manifest_path = run_root / "data" / "MassSpecGym" / "dataset_manifest.json"
    index_path = run_root / "validation" / "mass_val_topk256.pt"
    candidate_path = run_root / "candidate_training_input.json"
    _require(candidate_path.is_file() and not candidate_path.is_symlink(),
             "A35 full candidate-training input is missing or unsafe")
    candidate_sha = sha256_file(candidate_path)
    candidate = _json(candidate_path, "A35 candidate training input")
    _require(candidate == manifest.get("candidate_training_input"),
             "A35 candidate-training input differs semantically from the manifest")
    _require(dataset_manifest_path.is_file() and index_path.is_file(),
             "A35 imported dataset manifest or validation index is missing")
    prepared = manifest.get("prepared_validation")
    inputs = manifest.get("inputs")
    _require(isinstance(prepared, Mapping) and isinstance(inputs, Mapping),
             "A35 manifest lacks the prepared validation index binding")
    index_sha = _digest(prepared.get("sha256"), "A35 validation index")
    _require(sha256_file(index_path) == index_sha, "A35 validation index differs from the imported index SHA")
    _require(inputs.get("prepared_validation_index") == {"path": prepared.get("path"), "sha256": index_sha},
             "A35 manifest validation index input record is inconsistent")
    return {
        "manifest_path": manifest_path,
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "runtime_path": runtime_path,
        "runtime": runtime,
        "runtime_sha256": runtime_sha,
        "source_path": source_path.resolve(),
        "source_sha256": source_sha,
        "dataset_manifest_path": dataset_manifest_path,
        "index_path": index_path,
        "index_sha256": index_sha,
        "candidate_path": candidate_path,
        "candidate_sha256": candidate_sha,
        "candidate": candidate,
    }


def _validate_a12_baseline(run_root: Path, audit_root: Path, inputs: Mapping[str, Any],
                           evidence_hashes: dict[str, str]) -> dict[str, Any]:
    receipt_path = audit_root / "baseline_validation_audit_receipt_01.json"
    receipt = _json(receipt_path, "A35 baseline validation audit receipt")
    _require(set(receipt) == a35_gpu_stage.BASELINE_FIELDS
             and receipt.get("schema") == a35_gpu_stage.BASELINE_SCHEMA
             and receipt.get("state") == "verified"
             and receipt.get("run_root") == str(run_root)
             and receipt.get("manifest_sha256") == inputs["manifest_sha256"]
             and receipt.get("config_sha256") == inputs["source_sha256"]
             and receipt.get("scientific_source_commit") == SCIENTIFIC_COMMIT
             and receipt.get("stage") == "baseline_validation",
             "A35 root-issued baseline receipt is not the exact verified R2 receipt")
    manifest = inputs["manifest"]
    baseline_input = manifest.get("inputs", {}).get("baseline_checkpoint")
    _require(isinstance(baseline_input, Mapping)
             and receipt.get("baseline_checkpoint_sha256") == baseline_input.get("sha256")
             and receipt.get("validation_index_sha256") == inputs["index_sha256"],
             "A35 baseline receipt checkpoint/index binding differs from the manifest")
    output_path = run_root / "baseline_validation" / "metrics.json"
    output_record = _record(receipt.get("output_record"), "A35 baseline metrics receipt", path=output_path)
    audit_path = audit_root / "baseline_scientific_audit_02.json"
    audit_record = _record(receipt.get("audit_record"), "A35 baseline scientific-audit receipt", path=audit_path)
    _require(output_record == receipt["output_record"] and audit_record == receipt["audit_record"],
             "A35 baseline receipt paths must be canonical")
    metrics = _json(output_path, "A35 baseline metrics")
    _require(metrics.get("metrics", {}).get("queries") == 19_423
             and metrics.get("index_sha256") == inputs["index_sha256"]
             and metrics.get("checkpoint_sha256") == baseline_input.get("sha256"),
             "A35 baseline metrics do not cover the full eligible validation set/checkpoint")

    scientific = _json(audit_path, "A12 fresh baseline scientific audit")
    checks = scientific.get("checks")
    _require(scientific.get("schema") == "a35-fresh-parent-scientific-audit-v1"
             and scientific.get("state") == "verified"
             and scientific.get("split") == "val"
             and scientific.get("seed") == 42
             and scientific.get("runtime_config_sha256") == inputs["runtime_sha256"]
             and scientific.get("test_used") is False
             and scientific.get("protocol") == optimization_audit.PROTOCOL
             and scientific.get("metrics", {}).get("queries") == 19_423
             and isinstance(checks, Mapping)
             and set(checks) == BASELINE_CHECKS
             and all(value is True for value in checks.values()),
             "A12 fresh scientific baseline receipt is incomplete, stale, or includes test use")
    report_evidence = scientific.get("evidence")
    baseline_snapshot = run_root / "baseline_validation" / "baseline_epoch000.pt"
    stage_path = run_root / "stage_dispatch" / "baseline_validation.json"
    expected_evidence = {
        str(output_path): output_record["sha256"],
        str(baseline_snapshot): None,
        str(stage_path): None,
        str(inputs["index_path"]): inputs["index_sha256"],
        str(A12_SELECTION_PATH): A12_SELECTION_SHA256,
    }
    _require(isinstance(report_evidence, Mapping) and set(report_evidence) == set(expected_evidence),
             "A12 fresh scientific audit evidence inventory is incomplete or unexpected")
    for evidence_path, expected_sha in expected_evidence.items():
        if expected_sha is None:
            file_path = Path(evidence_path)
            _require(file_path.is_file() and not file_path.is_symlink(),
                     f"A12 fresh scientific evidence is missing: {file_path}")
            expected_sha = sha256_file(file_path)
        _require(report_evidence.get(evidence_path) == expected_sha,
                 f"A12 fresh scientific evidence SHA differs: {evidence_path}")
        evidence_hashes[evidence_path] = expected_sha
    parent_sha = sha256_file(A12_SELECTION_PATH)
    _require(parent_sha == A12_SELECTION_SHA256,
             "A12 parent selection no longer matches its fixed fresh-parent fingerprint")
    evidence_hashes[str(receipt_path)] = sha256_file(receipt_path)
    evidence_hashes[str(audit_path)] = audit_record["sha256"]
    evidence_hashes[str(output_path)] = output_record["sha256"]
    return {"receipt_path": receipt_path, "receipt": receipt, "audit_path": audit_path,
            "audit": scientific, "output_path": output_path, "metrics": metrics}


def _validate_cpu_imports(run_root: Path, inputs: Mapping[str, Any],
                          evidence_hashes: dict[str, str]) -> dict[str, Any]:
    manifest_path = inputs["manifest_path"]
    source_path = inputs["source_path"]
    receipts = a35_gpu_stage._import_receipts(
        run_root, manifest_path, inputs["manifest_sha256"], source_path,
        inputs["source_sha256"], SCIENTIFIC_COMMIT,
    )
    a35_gpu_stage._verify_imported_input_contents(
        run_root, inputs["manifest"], receipts, manifest_path, inputs["manifest_sha256"],
    )
    record = _json(run_root / "formal_cpu_input_import_receipt.json", "A35 formal CPU import receipt")
    _require(record.get("state") == "complete_cpu_input_import_no_training"
             and record.get("schema_version") == 1
             and record.get("manifest") == {"path": str(manifest_path), "sha256": inputs["manifest_sha256"]},
             "A35 CPU import completion receipt is incomplete or bound elsewhere")
    source_binding = record.get("source_binding")
    expected_source_binding = {
        "git_commit": SCIENTIFIC_COMMIT,
        "worktree_clean": True,
        "source_config": {
            "path": str(inputs["source_path"]),
            "bytes": inputs["source_path"].stat().st_size,
            "sha256": inputs["source_sha256"],
        },
    }
    runtime_root = record.get("runtime_root")
    artifacts = record.get("artifacts")
    _require(source_binding == expected_source_binding
             and isinstance(runtime_root, Mapping)
             and runtime_root.get("isolated") is True
             and Path(runtime_root.get("path", "")).is_absolute()
             and isinstance(artifacts, Mapping),
             "A35 CPU import receipt is not bound to clean R2 or an isolated runtime")
    validation_artifact = artifacts.get("validation_index")
    runtime_artifact = artifacts.get("runtime_config")
    candidate_artifact = artifacts.get("candidate_training_input")
    dataset_artifact = artifacts.get("dataset")
    _require(isinstance(validation_artifact, Mapping)
             and validation_artifact.get("path") == str(run_root / "validation" / "mass_val_topk256.pt")
             and validation_artifact.get("sha256") == inputs["index_sha256"]
             and validation_artifact.get("audit", {}).get("queries") == 19_423
             and isinstance(runtime_artifact, Mapping)
             and runtime_artifact.get("path") == str(inputs["runtime_path"])
             and runtime_artifact.get("sha256") == inputs["runtime_sha256"]
             and runtime_artifact.get("semantic_manifest_match") is True
             and isinstance(candidate_artifact, Mapping)
             and candidate_artifact.get("path") == str(inputs["candidate_path"])
             and candidate_artifact.get("sha256") == inputs["candidate_sha256"]
             and candidate_artifact.get("semantic_manifest_match") is True
             and isinstance(dataset_artifact, Mapping)
             and dataset_artifact.get("path") == str(run_root / "data" / "MassSpecGym")
             and dataset_artifact.get("dataset_manifest_sha256") == sha256_file(inputs["dataset_manifest_path"]),
             "A35 CPU import receipt does not bind the full dataset/index/runtime/candidate inputs")
    _require(record.get("test_data") == "integrity/count verification only; no test metrics read"
             and record.get("checkpoint_loaded") is False
             and record.get("baseline_validation_started") is False
             and record.get("training_started") is False
             and record.get("test_metrics_read") is False
             and record.get("cuda_visible_devices") == ""
             and record.get("torch_cuda_initialized") is False,
             "A35 CPU input import receipt reports a protected operation or test use")
    stage_records = record.get("stage_receipts")
    _require(isinstance(stage_records, Mapping) and set(stage_records) == set(receipts),
             "A35 CPU import receipt lacks both completed CPU leaf receipts")
    normalized: dict[str, dict[str, str]] = {}
    for phase, (path, digest) in receipts.items():
        supplied = _record(stage_records.get(phase), f"A35 {phase} CPU import receipt", path=path)
        _require(supplied["sha256"] == digest, f"A35 CPU import receipt differs for {phase}")
        normalized[phase] = supplied
        evidence_hashes[str(path)] = digest
    evidence_hashes[str(run_root / "formal_cpu_input_import_receipt.json")] = sha256_file(
        run_root / "formal_cpu_input_import_receipt.json")
    return {"completion": record, "stage_receipts": normalized}


def _validate_guard(stage: Mapping[str, Any], dispatch_root: Mapping[str, Any],
                    *, phase: str, expected_budget: Mapping[str, Any], gpu: Mapping[str, Any],
                    audit_root: Path, evidence_hashes: dict[str, str]) -> dict[str, Any]:
    guard_dir = Path(dispatch_root.get("guard_output_dir", ""))
    _require(guard_dir.is_absolute() and guard_dir.resolve() == guard_dir
             and guard_dir.is_relative_to(audit_root), f"{phase} guard output is outside the A35 audit root")
    guard_path = guard_dir / "receipt.json"
    guard_record = _record(stage.get("guard_receipt"), f"{phase} guard terminal receipt", path=guard_path)
    guard = _json(guard_path, f"{phase} process-boundary guard receipt")
    worker_registrations = guard.get("worker_registration_count")
    registration_count_valid = (
        type(worker_registrations) is int
        and (worker_registrations == 4 if phase == "baseline_validation" else worker_registrations >= 4)
    )
    _require(guard.get("receipt_type") == "process_boundary_terminal"
             and guard.get("terminal_state") == "completed"
             and guard.get("payload_exit_code") == 0
             and guard.get("exec_permitted") is True
             and guard.get("cleanup_verified") is True
             and guard.get("guards_intact") is True
             and guard.get("sentinel_cleanup_verified") is True
             and guard.get("sentinel_exit_code") == 0
             and guard.get("training_completion_claim") is False
             and guard.get("cleanup_errors") == []
             and registration_count_valid
             and guard.get("budget") == dict(expected_budget),
             f"{phase} guard did not complete with the admitted four-child memory budget")
    _require(guard.get("command_sha256") == stage.get("guard_payload_command_sha256")
             and isinstance(guard.get("command_arg_count"), int)
             and guard["command_arg_count"] > 0,
             f"{phase} guard command does not match the dispatcher receipt")
    payload = stage.get("payload")
    main = guard.get("main_identity")
    _require(isinstance(payload, Mapping) and isinstance(main, Mapping)
             and type(main.get("pid")) is int and main["pid"] > 0
             and type(main.get("starttime")) is int and main["starttime"] > 0
             and payload.get("exit_code") == 0
             and payload.get("pid") == main.get("pid")
             and str(payload.get("starttime")) == str(main.get("starttime")),
             f"{phase} guard payload identity/exit differs from its terminal receipt")
    supervisor = stage.get("supervisor")
    _require(isinstance(supervisor, Mapping)
             and type(supervisor.get("pid")) is int and supervisor["pid"] > 0
             and str(supervisor.get("starttime", "")).isdigit()
             and supervisor.get("exit_code") == 0
             and supervisor.get("pid") == guard.get("supervisor_pid"),
             f"{phase} guard supervisor did not exit cleanly")
    sentinel = guard.get("sentinel_status")
    _require(isinstance(sentinel, Mapping)
             and sentinel.get("main_pid") == main["pid"]
             and str(sentinel.get("main_starttime")) == str(main["starttime"]),
             f"{phase} sentinel receipt does not bind the payload PID/starttime")
    terminal = stage.get("guard_terminal")
    _require(terminal == {
        "cleanup_verified": True,
        "guards_intact": True,
        "payload_exit_code": 0,
        "terminal_state": "completed",
        "training_completion_claim": False,
    }, f"{phase} dispatcher guard summary differs from the terminal receipt")
    admission = stage.get("admission")
    _require(isinstance(admission, Mapping), f"{phase} dispatcher receipt lacks its admitted GPU sample")
    thresholds = admission.get("thresholds")
    _require(thresholds == dict(gpu), f"{phase} selected device thresholds differ from admission")
    claim = stage.get("claim")
    _require(isinstance(claim, Mapping)
             and claim.get("state") == "released_after_guard_cleanup"
             and claim.get("gpu_index") == gpu["physical_index"]
             and claim.get("gpu_uuid") == gpu["gpu_uuid"],
             f"{phase} GPU claim was not released after cleanup on the admitted device")
    evidence_hashes[str(guard_path)] = guard_record["sha256"]
    return {"path": str(guard_path), "sha256": guard_record["sha256"], "receipt": guard}


def _validate_stages(run_root: Path, audit_root: Path, inputs: Mapping[str, Any],
                     admission_path: Path, admission_sha: str, gpu: Mapping[str, Any],
                     memory_budget: Mapping[str, Any], cpu_receipts: Mapping[str, Any],
                     baseline: Mapping[str, Any], resource_path: Path, resource_sha: str,
                     equivalence_path: Path, equivalence_sha: str,
                     scientific_source: Mapping[str, Any], dispatcher_source: Mapping[str, Any],
                     evidence_hashes: dict[str, str]) -> dict[str, Any]:

    manifest = inputs["manifest"]
    stages = manifest.get("stages")
    _require(isinstance(stages, list), "A35 manifest stage list is missing")
    expected_commands = {row.get("name"): row.get("command") for row in stages if isinstance(row, Mapping)}
    stage_results: dict[str, Any] = {}
    gpu_identities = []
    for phase in ("baseline_validation", "alignment42"):
        root_receipt_path = audit_root / (
            "formal_baseline_dispatch_01.json" if phase == "baseline_validation"
            else "formal_alignment_dispatch_01.json"
        )
        root_receipt = _json(root_receipt_path, f"A35 root {phase} dispatch receipt")
        expected_root_state = ("fresh_baseline_dispatched_not_completed" if phase == "baseline_validation"
                               else "formal_alignment_dispatched_not_completed")
        expected_root_flags = (
            root_receipt.get("formal_training_started") is False
            if phase == "baseline_validation"
            else root_receipt.get("test_used") is False
        )
        _require(root_receipt.get("state") == expected_root_state
                 and root_receipt.get("source_commit") == DISPATCHER_COMMIT
                 and root_receipt.get("scientific_source_commit") == SCIENTIFIC_COMMIT
                 and root_receipt.get("admission") == str(admission_path)
                 and expected_root_flags,
                 f"A35 root {phase} dispatch receipt is not the expected R2/R7 single-stage launch")
        started_path = run_root / "stage_dispatch" / f"{phase}.started.json"
        stage_path = run_root / "stage_dispatch" / f"{phase}.json"
        failure_path = run_root / "stage_dispatch" / f"{phase}.failure.json"
        _require(not failure_path.exists() and not failure_path.is_symlink(),
                 f"A35 {phase} has a failure receipt")
        started = _json(started_path, f"A35 {phase} started receipt")
        stage = _json(stage_path, f"A35 {phase} completed receipt")
        _require(root_receipt.get("stage_dispatch") == str(stage_path)
                 and root_receipt.get("guard_output_dir") == str(Path(root_receipt["guard_output_dir"]))
                 and root_receipt.get("runtime_root")
                 and Path(root_receipt["runtime_root"]).is_absolute(),
                 f"A35 root {phase} receipt points to another stage or runtime")
        _require(started.get("stage") == phase
                 and started.get("state") in {"waiting_for_gpu", "starting", "running"}
                 and started.get("run_root") == str(run_root)
                 and started.get("stage_command") == expected_commands.get(phase)
                 and stage.get("stage") == phase
                 and stage.get("state") == "guard_completed"
                 and stage.get("schema") == a35_gpu_stage.RUNTIME_SCHEMA
                 and stage.get("run_root") == str(run_root)
                 and stage.get("stage_output") == str(run_root / (
                     "baseline_validation" if phase == "baseline_validation" else "alignment42_topk256"))
                 and stage.get("stage_output_present") is True
                 and stage.get("stage_audit") == "pending_root_scientific_audit"
                 and stage.get("test_used") is False
                 and stage.get("logical_device") == "cuda:0"
                 and stage.get("original_planned_physical_index") == 0,
                 f"A35 {phase} stage did not complete its exact guarded manifest command")
        expected_command_sha = a35_gpu_stage._sha256_argv(expected_commands[phase])
        _require(started.get("stage_command_sha256") == expected_command_sha
                 and stage.get("stage_command_sha256") == expected_command_sha,
                 f"A35 {phase} command differs from the pinned manifest argv")
        expected_stage_source = {"git_commit": scientific_source["git_commit"],
                                 "root": scientific_source["root"]}
        for key, expected in (
            ("manifest", _file_record(inputs["manifest_path"])),
            ("runtime_config", _file_record(inputs["runtime_path"])),
            ("source_config", _file_record(inputs["source_path"])),
            ("scientific_source", expected_stage_source),
        ):
            _require(started.get(key) == expected and stage.get(key) == expected,
                     f"A35 {phase} {key} binding differs from the manifest or fixed source")
        stage_dispatcher_source = stage.get("dispatcher_source")
        started_dispatcher_source = started.get("dispatcher_source")
        _require(isinstance(stage_dispatcher_source, Mapping)
                 and isinstance(started_dispatcher_source, Mapping)
                 and dict(stage_dispatcher_source) == dict(dispatcher_source)
                 and dict(started_dispatcher_source) == dict(dispatcher_source)
                 and dispatcher_source.get("git_commit") == DISPATCHER_COMMIT,
                 f"A35 {phase} dispatcher source differs from frozen R7")
        start_admission = _record(started.get("admission"), f"A35 {phase} start admission",
                                  path=admission_path)
        _require(start_admission["sha256"] == admission_sha
                 and started.get("resource_audit") == {"path": str(resource_path), "sha256": resource_sha}
                 and stage.get("resource_audit") == {"path": str(resource_path), "sha256": resource_sha}
                 and started.get("compute_equivalence") == {"path": str(equivalence_path), "sha256": equivalence_sha}
                 and stage.get("compute_equivalence") == {"path": str(equivalence_path), "sha256": equivalence_sha},
                 f"A35 {phase} is not bound to the admitted resource/equivalence receipts")
        _require(stage.get("cpu_import_receipts") == cpu_receipts,
                 f"A35 {phase} does not bind both completed CPU input imports")
        if phase == "baseline_validation":
            _require(root_receipt.get("metrics") == str(baseline["output_path"])
                     and started.get("baseline_receipt") is None and stage.get("baseline_receipt") is None,
                     "A35 baseline dispatch differs from its root-issued metrics receipt")
        else:
            baseline_record = {"path": str(baseline["receipt_path"]),
                               "sha256": sha256_file(baseline["receipt_path"])}
            _require(root_receipt.get("selection") == str(run_root / "alignment42_topk256" / "alignment_selection.json")
                     and started.get("baseline_receipt") == baseline_record
                     and stage.get("baseline_receipt") == baseline_record,
                     "A35 alignment dispatch is not bound to the verified baseline receipt/selection path")

        admission_state = stage.get("admission")
        _require(isinstance(admission_state, Mapping)
                 and admission_state.get("gpu_index") == gpu["physical_index"]
                 and admission_state.get("gpu_uuid") == gpu["gpu_uuid"]
                 and admission_state.get("thresholds") == dict(gpu),
                 f"A35 {phase} dispatched on a different physical GPU/UUID or threshold")
        observed = admission_state.get("observed_state")
        _require(isinstance(observed, Mapping)
                 and observed.get("index") == gpu["physical_index"]
                 and observed.get("uuid") == gpu["gpu_uuid"]
                 and type(observed.get("memory_free_mib")) is int
                 and observed["memory_free_mib"] >= gpu["min_free_mib"]
                 and type(observed.get("utilization_gpu_pct")) is int
                 and 0 <= observed["utilization_gpu_pct"] <= gpu["max_utilization"],
                 f"A35 {phase} admission sample is outside the registered GPU thresholds")
        gpu_identities.append((admission_state["gpu_index"], admission_state["gpu_uuid"],
                               stage.get("logical_device"), admission_state["thresholds"]))
        guard_result = _validate_guard(stage, root_receipt, phase=phase,
                                       expected_budget=memory_budget, gpu=gpu,
                                       audit_root=audit_root, evidence_hashes=evidence_hashes)
        root_receipt_sha = sha256_file(root_receipt_path)
        stage_sha = sha256_file(stage_path)
        started_sha = sha256_file(started_path)
        evidence_hashes[str(root_receipt_path)] = root_receipt_sha
        evidence_hashes[str(stage_path)] = stage_sha
        evidence_hashes[str(started_path)] = started_sha
        stage_results[phase] = {"path": str(stage_path), "sha256": stage_sha,
                                "started": {"path": str(started_path), "sha256": started_sha},
                                "guard": guard_result}
    _require(gpu_identities[0] == gpu_identities[1],
             "A35 baseline and full-training dispatches used different physical GPU UUIDs")
    evidence_hashes[str(admission_path)] = admission_sha
    return stage_results


def _validate_core_report(run_root: Path, report: Mapping[str, Any], selection: Mapping[str, Any],
                          selection_path: Path, checkpoint_path: Path,
                          candidate_path: Path, candidate_sha: str) -> dict[str, Any]:
    _require(selection_path.is_file() and not selection_path.is_symlink(),
             "A35 final alignment selection receipt is missing or unsafe")
    _require(checkpoint_path.is_file() and not checkpoint_path.is_symlink(),
             "A35 selected alignment checkpoint is missing or unsafe")
    selection_sha = sha256_file(selection_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    expected_candidate = {"path": str(candidate_path), "sha256": candidate_sha}
    artifact_hashes = report.get("artifact_sha256")
    selected_epoch = selection.get("stages", {}).get("stage2", {}).get("best_epoch")
    expected_counts = {
        "train": optimization_audit.EXPECTED_FULL_COUNTS["train"],
        "val": optimization_audit.EXPECTED_FULL_COUNTS["val"] - len(optimization_audit.EXPECTED_EXCLUSIONS),
    }
    _require(selection.get("checkpoint_sha256") == checkpoint_sha
             and selection.get("candidate_training_input") == expected_candidate
             and isinstance(artifact_hashes, Mapping)
             and artifact_hashes.get(str(selection_path)) == selection_sha
             and artifact_hashes.get(str(checkpoint_path)) == checkpoint_sha
             and artifact_hashes.get(str(candidate_path)) == candidate_sha,
             "A35 core audit did not bind the final selected checkpoint/selection/candidate input")
    _require(report.get("state") == "complete_validation_audit"
             and report.get("run") == str(run_root)
             and report.get("source_commit") == SCIENTIFIC_COMMIT
             and report.get("full_epoch_counts") == expected_counts
             and type(selected_epoch) is int and selected_epoch > 0
             and report.get("selected_epoch") == selected_epoch
             and report.get("test_evaluated_by_this_audit") is False
             and "status.json" not in artifact_hashes
             and str(run_root / "status.json") not in artifact_hashes,
             "A35 base scientific completion audit is incomplete or contains a status/test claim")
    return {"selection_sha256": selection_sha, "checkpoint_sha256": checkpoint_sha,
            "selected_epoch": selected_epoch, "full_epoch_counts": expected_counts}


def audit_a35_completion(run_root: str | Path, audit_root: str | Path) -> dict[str, Any]:
    """Fail closed on A35 dispatch evidence, then execute the full existing audit in memory."""

    run_root = Path(run_root).expanduser().resolve(strict=True)
    audit_root = Path(audit_root).expanduser().resolve(strict=True)
    _require(run_root.is_dir() and audit_root.is_dir(), "A35 run and audit roots must be existing directories")
    inputs = _load_inputs(run_root)
    evidence_hashes: dict[str, str] = {}

    admission_path = audit_root / "formal_gpu_admission_01.json"
    admission = _json(admission_path, "A35 formal GPU admission")
    admission_sha = sha256_file(admission_path)
    _require(set(admission) == a35_gpu_stage.ADMISSION_FIELDS
             and admission.get("schema") == a35_gpu_stage.ADMISSION_SCHEMA
             and admission.get("state") == "authorized"
             and admission.get("test_used") is False
             and admission.get("allowed_stages") == list(a35_gpu_stage.STAGES),
             "A35 GPU admission is incomplete or does not authorize exactly both fixed stages")
    _require(admission.get("manifest") == _file_record(inputs["manifest_path"])
             and admission.get("config") == _file_record(inputs["source_path"]),
             "A35 GPU admission manifest/source config differs from current run inputs")
    scientific_source = admission.get("scientific_source")
    dispatcher_source = admission.get("dispatcher_source")
    _require(isinstance(scientific_source, Mapping)
             and scientific_source.get("git_commit") == SCIENTIFIC_COMMIT
             and Path(scientific_source.get("root", "")).is_absolute()
             and isinstance(dispatcher_source, Mapping)
             and dispatcher_source.get("git_commit") == DISPATCHER_COMMIT
             and Path(dispatcher_source.get("root", "")).is_absolute(),
             "A35 admission does not distinguish frozen scientific R2 from dispatcher R7")
    scientific_worktree = _verify_git_worktree(
        scientific_source["root"], SCIENTIFIC_COMMIT, "scientific R2",
    )
    dispatcher_worktree = _verify_git_worktree(
        dispatcher_source["root"], DISPATCHER_COMMIT, "dispatcher R7",
    )
    memory_budget = a35_gpu_stage._validate_budget(admission.get("memory_budget"))
    _require(memory_budget == MEMORY_BUDGET, "A35 admission memory budget differs from the accepted full-stage budget")
    gpu = a35_gpu_stage._validate_gpu_admission(admission.get("gpu_admission"))
    _require(gpu == {"physical_index": gpu["physical_index"], "gpu_uuid": gpu["gpu_uuid"], **GPU_SETTINGS},
             "A35 admission GPU threshold differs from the accepted 24,000 MiB queue gate")
    resource_path, resource_sha, _ = a35_gpu_stage._validate_resource_audit(
        admission.get("resource_audit"), gpu,
    )
    equivalence_path, equivalence_sha, equivalence = a35_gpu_stage._validate_compute_equivalence(
        admission.get("compute_equivalence"),
    )
    _require(equivalence.get("state") == "verified", "A35 compute-equivalence receipt is not verified")
    evidence_hashes[str(admission_path)] = admission_sha
    evidence_hashes[str(resource_path)] = resource_sha
    evidence_hashes[str(equivalence_path)] = equivalence_sha

    cpu_import = _validate_cpu_imports(run_root, inputs, evidence_hashes)
    baseline = _validate_a12_baseline(run_root, audit_root, inputs, evidence_hashes)
    stage_results = _validate_stages(
        run_root, audit_root, inputs, admission_path, admission_sha, gpu, memory_budget,
        cpu_import["stage_receipts"], baseline, resource_path, resource_sha,
        equivalence_path, equivalence_sha, scientific_source, dispatcher_source, evidence_hashes,
    )

    prepared = inputs["manifest"]["prepared_validation"]
    index_path = run_root / "validation" / "mass_val_topk256.pt"
    derived_status = {
        "state": "complete",
        "runtime_config_sha256": inputs["runtime_sha256"],
        "candidate_training_input_sha256": inputs["candidate_sha256"],
        "stages": [
            {"name": "import_v15", "state": "complete"},
            {"name": "import_validation", "state": "complete",
             "audit": {"sha256": inputs["index_sha256"]},
             "imported_validation": {**dict(prepared), "path": str(index_path)}},
            {"name": "baseline_validation", "state": "complete"},
            {"name": "alignment42", "state": "complete"},
        ],
    }
    status_view_sha = _canonical_digest(derived_status)
    report = optimization_audit._audit_optimization_run_core(
        run_root, derived_status_view=derived_status,
    )
    selection_path = run_root / "alignment42_topk256" / "alignment_selection.json"
    checkpoint_path = run_root / "alignment42_topk256" / "best_model_stage2.pth"
    selection = _json(selection_path, "A35 final alignment selection")
    core_binding = _validate_core_report(
        run_root, report, selection, selection_path, checkpoint_path,
        inputs["candidate_path"], inputs["candidate_sha256"],
    )
    selection_sha = core_binding["selection_sha256"]
    checkpoint_sha = core_binding["checkpoint_sha256"]
    selection_candidate = selection["candidate_training_input"]

    report["completion_evidence"] = {
        "schema": SCHEMA,
        "execution_mode": "a35_single_stage_dispatch",
        "runner_status_json_present": False,
        "derived_status_view_sha256": status_view_sha,
        "derived_status_evidence_sha256": dict(sorted(evidence_hashes.items())),
        "source_commits": {"scientific": SCIENTIFIC_COMMIT, "dispatcher": DISPATCHER_COMMIT},
        "source_worktrees": {"scientific": scientific_worktree, "dispatcher": dispatcher_worktree},
        "gpu_binding": {
            "physical_index": gpu["physical_index"],
            "gpu_uuid": gpu["gpu_uuid"],
            "logical_device": "cuda:0",
            "min_free_mib": gpu["min_free_mib"],
            "max_utilization": gpu["max_utilization"],
            "poll_seconds": gpu["poll_seconds"],
            "hold_seconds": gpu["hold_seconds"],
            "state": "verified_same_physical_gpu",
        },
        "dispatch_stages": stage_results,
        "bindings": {
            "run_root": str(run_root),
            "manifest": _file_record(inputs["manifest_path"]),
            "source_config": _file_record(inputs["source_path"]),
            "runtime_config": _file_record(inputs["runtime_path"]),
            "dataset_manifest": _file_record(inputs["dataset_manifest_path"]),
            "validation_index": {**_file_record(inputs["index_path"]), "queries": 19_423},
            "selection": {"path": str(selection_path), "sha256": selection_sha},
            "selected_checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_sha,
                                     "selected_epoch": report["selected_epoch"]},
            "baseline_checkpoint": dict(inputs["manifest"]["inputs"]["baseline_checkpoint"]),
            "candidate_training_input": dict(selection_candidate),
            "validation_graph_cache": report.get("validation_graph_cache"),
            "validation_fingerprint_cache": selection.get("validation_fingerprint_cache"),
            "training_fingerprint_cache": selection.get("training_fingerprint_cache"),
            "spectrum_metadata": report.get("spectrum_metadata"),
            "spectrum_condition_metadata": report.get("spectrum_condition_metadata"),
            "candidate_training": report.get("candidate_training"),
        },
        "test_used": False,
        "promotion_performed": False,
    }
    return report


def write_a35_completion_report(
    report: Mapping[str, Any], output_path: str | Path, *, run_root: str | Path,
) -> Path:
    """Write one new audit report outside the completed run, without overwriting."""

    target = Path(output_path).expanduser()
    _require(target.is_absolute(), "A35 completion report output must be an absolute path")
    resolved_run_root = Path(run_root).expanduser().resolve(strict=True)
    _require(target.resolve(strict=False) == target,
             "A35 completion report output must not traverse a symlink")
    _require(not target.is_relative_to(resolved_run_root),
             "A35 completion report must remain outside the completed run")
    _require(not target.exists() and not target.is_symlink(), f"Refusing to overwrite A35 audit output: {target}")
    _require(target.parent.is_dir() and not target.parent.is_symlink(),
             "A35 completion output parent must be an existing regular directory")
    payload = (json.dumps(dict(report), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return target
