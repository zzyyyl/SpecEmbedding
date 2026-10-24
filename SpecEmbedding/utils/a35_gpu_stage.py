"""Single-stage, guarded A35 GPU dispatch for the fixed v1.5 manifest."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

MIB = 1024 * 1024
MAX_JSON_BYTES = 4 * MIB
ADMISSION_SCHEMA = "a35-gpu-stage-admission-v1"
BASELINE_SCHEMA = "a35-baseline-validation-audit-v1"
RUNTIME_SCHEMA = "a35-single-gpu-stage-runtime-v1"
RESOURCE_SCHEMA = "a35-ce-resource-probe-v1"
GPU_BINDING_SCHEMA = "a35-gpu-binding-v1"
GPU_BINDING_FIELDS = {
    "schema", "phase", "pid", "starttime", "resource_cli_sha256", "physical_index",
    "physical_uuid", "logical_device", "min_free_mib", "max_utilization", "poll_seconds",
    "hold_seconds", "final_memory_free_mib", "final_utilization_gpu_pct",
}
SCIENTIFIC_COMMIT = "c2a4371bdc90df056b00ebbf929dba95ffe119e5"
STAGES = ("baseline_validation", "alignment42")
MEMORY_FIELDS = (
    "main_as_bytes",
    "main_data_bytes",
    "task_rss_stop_bytes",
    "min_host_available_bytes",
    "max_owned_children",
    "worker_data_bytes",
)
ADMISSION_FIELDS = {
    "schema",
    "state",
    "manifest",
    "config",
    "scientific_source",
    "dispatcher_source",
    "resource_audit",
    "compute_equivalence",
    "memory_budget",
    "gpu_admission",
    "allowed_stages",
    "test_used",
}
BASELINE_FIELDS = {
    "schema",
    "state",
    "run_root",
    "manifest_sha256",
    "config_sha256",
    "scientific_source_commit",
    "stage",
    "baseline_checkpoint_sha256",
    "validation_index_sha256",
    "output_record",
    "audit_record",
}


class StageDispatchError(RuntimeError):
    """A failed A35 single-stage preflight or guarded execution."""


@dataclass(frozen=True)
class StageRequest:
    stage: str
    manifest_path: Path
    admission_path: Path
    admission_sha256: str
    storage_root: Path
    runtime_root: Path
    guard_output_dir: Path
    baseline_receipt_path: Path | None = None
    baseline_receipt_sha256: str | None = None


@dataclass(frozen=True)
class StageBinding:
    request: StageRequest
    run_root: Path
    dispatcher_root: Path
    dispatcher_commit: str
    scientific_root: Path
    manifest_sha256: str
    source_config_path: Path
    source_config_sha256: str
    runtime_config_path: Path
    runtime_config_sha256: str
    admission_sha256: str
    admission: Mapping[str, Any]
    manifest: Mapping[str, Any]
    stage_command: tuple[str, ...]
    stage_command_sha256: str
    stage_output: Path
    stage_output_metrics: Path | None
    input_stats: Mapping[str, tuple[int, int, int, int]]
    cpu_receipts: Mapping[str, tuple[Path, str]]
    resource_audit: Mapping[str, Any]
    compute_equivalence: Mapping[str, Any]
    baseline_receipt: Mapping[str, Any] | None
    baseline_receipt_sha256: str | None
    baseline_records: Mapping[str, Mapping[str, str]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_argv(argv: Sequence[str]) -> str:
    encoded = json.dumps(list(argv), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path, name: str, *, max_bytes: int = MAX_JSON_BYTES) -> dict[str, Any]:
    supplied = Path(path).expanduser()
    if supplied.is_symlink():
        raise StageDispatchError(f"{name} cannot be a symlink: {supplied}")
    try:
        resolved = supplied.resolve(strict=True)
        info = resolved.stat()
    except OSError as error:
        raise StageDispatchError(f"Cannot inspect {name}: {supplied}: {error}") from error
    if not resolved.is_file() or info.st_size <= 0 or info.st_size > max_bytes:
        raise StageDispatchError(f"{name} is not a bounded, nonempty regular file: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise StageDispatchError(f"Cannot parse {name}: {resolved}: {error}") from error
    if not isinstance(payload, dict):
        raise StageDispatchError(f"{name} must contain a JSON object")
    return payload


def _require_digest(value: Any, label: str) -> str:
    if (not isinstance(value, str) or len(value) != 64 or value.lower() != value
            or re.fullmatch(r"[0-9a-f]{64}", value) is None):
        raise StageDispatchError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _resolve_regular(path_value: Any, label: str, *, directory: bool | None = None) -> Path:
    if not isinstance(path_value, (str, os.PathLike)) or not path_value:
        raise StageDispatchError(f"{label} must be a nonempty absolute path")
    path = Path(path_value).expanduser()
    if not path.is_absolute() or path.is_symlink():
        raise StageDispatchError(f"{label} must be absolute and not a symlink: {path}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise StageDispatchError(f"{label} does not exist: {path}") from error
    if directory is True and not resolved.is_dir():
        raise StageDispatchError(f"{label} is not a directory: {resolved}")
    if directory is False and not resolved.is_file():
        raise StageDispatchError(f"{label} is not a regular file: {resolved}")
    return resolved


def _require_new_path(path: Path, label: str) -> None:
    if path.exists() or path.is_symlink():
        raise StageDispatchError(f"Refusing existing {label}: {path}")


def _git_identity(root: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.PIPE, timeout=10,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root, text=True, stderr=subprocess.PIPE, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise StageDispatchError(f"Cannot verify fixed source worktree {root}: {error}") from error
    return commit, not status


def _file_record(value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise StageDispatchError(f"{label} must contain exactly path and sha256")
    path = _resolve_regular(value["path"], f"{label}.path", directory=False)
    digest = _require_digest(value["sha256"], f"{label}.sha256")
    if _sha256_file(path) != digest:
        raise StageDispatchError(f"{label} SHA-256 changed: {path}")
    return path, digest


def _json_file_record(value: Any, label: str) -> tuple[Path, str, dict[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise StageDispatchError(f"{label} must contain exactly path, bytes, and sha256")
    path = _resolve_regular(value["path"], f"{label}.path", directory=False)
    if value["path"] != str(path):
        raise StageDispatchError(f"{label}.path must be canonical: {path}")
    if type(value["bytes"]) is not int or value["bytes"] <= 0:
        raise StageDispatchError(f"{label}.bytes must be a positive integer")
    digest = _require_digest(value["sha256"], f"{label}.sha256")
    try:
        size_before = path.stat().st_size
    except OSError as error:
        raise StageDispatchError(f"Cannot inspect {label}: {path}: {error}") from error
    if size_before > MAX_JSON_BYTES:
        raise StageDispatchError(f"{label} exceeds the bounded JSON size: {path}")
    if size_before != value["bytes"]:
        raise StageDispatchError(f"{label} byte count changed: {path}")
    if _sha256_file(path) != digest:
        raise StageDispatchError(f"{label} SHA-256 changed: {path}")
    if path.stat().st_size != size_before:
        raise StageDispatchError(f"{label} changed while being verified: {path}")
    return path, digest, {"path": str(path), "bytes": size_before, "sha256": digest}


def _validate_resource_gpu_binding(
    audit_path: Path,
    audit: Mapping[str, Any],
    gpu_admission: Mapping[str, Any],
) -> None:
    aggregate = audit.get("gpu_binding")
    aggregate_fields = {
        "state", "physical_index", "gpu_uuid", "logical_device", "min_free_mib",
        "measure_receipt", "full_validation_receipt",
    }
    if not isinstance(aggregate, Mapping) or set(aggregate) != aggregate_fields:
        raise StageDispatchError("A35 resource audit lacks the exact GPU binding aggregate")
    if (type(aggregate.get("physical_index")) is not int
            or type(aggregate.get("min_free_mib")) is not int):
        raise StageDispatchError("A35 resource audit GPU identity fields must be integers")
    expected_identity = {
        "state": "verified_same_physical_gpu",
        "physical_index": gpu_admission["physical_index"],
        "gpu_uuid": gpu_admission["gpu_uuid"],
        "logical_device": "cuda:0",
        "min_free_mib": gpu_admission["min_free_mib"],
    }
    if any(aggregate.get(key) != value for key, value in expected_identity.items()):
        raise StageDispatchError("A35 resource audit GPU binding differs from root GPU admission")

    phase_receipts = audit.get("phase_receipts")
    if not isinstance(phase_receipts, Mapping):
        raise StageDispatchError("A35 resource audit lacks phase report bindings")
    for phase, aggregate_record_name in (
        ("measure", "measure_receipt"),
        ("full-validation", "full_validation_receipt"),
    ):
        phase_entry = phase_receipts.get(phase)
        stage_record = phase_entry.get("stage") if isinstance(phase_entry, Mapping) else None
        stage_path, _, _ = _json_file_record(
            stage_record, f"A35 {phase} stage report",
        )
        expected_stage_path = audit_path.parent / "phases" / f"{phase}.json"
        if stage_path != expected_stage_path:
            raise StageDispatchError(f"A35 {phase} stage report is outside its canonical phase path")
        stage_report = _read_json(stage_path, f"A35 {phase} stage report")
        if stage_report.get("state") != "complete" or stage_report.get("phase") != phase:
            raise StageDispatchError(f"A35 {phase} stage report is incomplete or mislabelled")

        aggregate_record = aggregate.get(aggregate_record_name)
        binding_path, _, normalized_binding_record = _json_file_record(
            aggregate_record, f"A35 {phase} GPU binding receipt",
        )
        if binding_path.name != "gpu_binding.json":
            raise StageDispatchError(f"A35 {phase} GPU receipt has a noncanonical filename")
        if stage_report.get("gpu_binding") != normalized_binding_record:
            raise StageDispatchError(f"A35 {phase} stage report does not bind its GPU receipt")
        receipt = _read_json(binding_path, f"A35 {phase} GPU binding receipt")
        if set(receipt) != GPU_BINDING_FIELDS or receipt.get("schema") != GPU_BINDING_SCHEMA:
            raise StageDispatchError(f"A35 {phase} GPU binding receipt fields or schema are invalid")
        context = stage_report.get("guard_context")
        if not isinstance(context, Mapping):
            raise StageDispatchError(f"A35 {phase} stage report lacks guard identity")
        if type(context.get("pid")) is not int or type(context.get("starttime")) is not int:
            raise StageDispatchError(f"A35 {phase} stage report guard identity is invalid")
        if (receipt.get("phase") != phase
                or type(receipt.get("pid")) is not int or receipt["pid"] <= 0
                or type(receipt.get("starttime")) is not int or receipt["starttime"] <= 0
                or receipt.get("pid") != context.get("pid")
                or receipt.get("starttime") != context.get("starttime")):
            raise StageDispatchError(f"A35 {phase} GPU receipt differs from its guard identity")
        for field in (
            "physical_index", "min_free_mib", "max_utilization", "poll_seconds", "hold_seconds",
            "final_memory_free_mib", "final_utilization_gpu_pct",
        ):
            if type(receipt.get(field)) is not int:
                raise StageDispatchError(f"A35 {phase} GPU receipt {field} must be an integer")
        cli_digest = _require_digest(receipt.get("resource_cli_sha256"), f"A35 {phase} resource CLI SHA")
        if cli_digest != _require_digest(
            stage_report.get("payload_command_sha256"), f"A35 {phase} stage CLI SHA",
        ):
            raise StageDispatchError(f"A35 {phase} GPU receipt differs from its resource CLI")
        if (receipt.get("physical_index") != expected_identity["physical_index"]
                or receipt.get("physical_uuid") != expected_identity["gpu_uuid"]
                or receipt.get("logical_device") != "cuda:0"
                or receipt.get("min_free_mib") != gpu_admission["min_free_mib"]
                or receipt.get("max_utilization") != gpu_admission["max_utilization"]
                or receipt.get("poll_seconds") != gpu_admission["poll_seconds"]
                or receipt.get("hold_seconds") != gpu_admission["hold_seconds"]):
            raise StageDispatchError(f"A35 {phase} GPU receipt differs from root-admitted GPU identity or thresholds")
        memory_free = receipt.get("final_memory_free_mib")
        utilization = receipt.get("final_utilization_gpu_pct")
        if (type(memory_free) is not int or memory_free < gpu_admission["min_free_mib"]
                or type(utilization) is not int or not 0 <= utilization <= gpu_admission["max_utilization"]):
            raise StageDispatchError(f"A35 {phase} final GPU sample is outside admitted thresholds")


def _validate_resource_audit(
    record: Any,
    gpu_admission: Mapping[str, Any],
) -> tuple[Path, str, dict[str, Any]]:
    path, digest = _file_record(record, "resource_audit")
    audit = _read_json(path, "A35 resource-only audit")
    if (audit.get("schema") != RESOURCE_SCHEMA
            or audit.get("state") != "complete_resource_only_audit"
            or audit.get("resource_acceptance") != "passed_resource_only"
            or audit.get("missing_or_unsealed_phases") != []
            or audit.get("missing_external_deadline_receipts") != []
            or audit.get("pending_reasons") != []):
        raise StageDispatchError("A35 resource-only audit has not passed all sealed phases")
    checks, scope = audit.get("checks"), audit.get("scope")
    if not isinstance(checks, Mapping) or not checks or any(value is not True for value in checks.values()):
        raise StageDispatchError("A35 resource-only audit checks are incomplete or false")
    if not isinstance(scope, Mapping) or scope.get("resource_only") is not True:
        raise StageDispatchError("A35 resource audit is not resource-only")
    forbidden_true = (
        "formal_training", "test_payload_loaded", "test_evaluated", "metrics_used_for_selection",
        "formal_checkpoint_written", "checkpoint_promotable",
    )
    if any(scope.get(key) is not False for key in forbidden_true):
        raise StageDispatchError("A35 resource-only audit scope contains a formal or test action")
    _validate_resource_gpu_binding(path, audit, gpu_admission)
    return path, digest, audit


def _validate_compute_equivalence(record: Any) -> tuple[Path, str, dict[str, Any]]:
    path, digest = _file_record(record, "compute_equivalence")
    equivalence = _read_json(path, "A35 compute equivalence receipt")
    if equivalence.get("state") != "verified":
        raise StageDispatchError("A35 scientific source/loader equivalence is not verified")
    return path, digest, equivalence


def _validate_budget(value: Any) -> dict[str, int | None]:
    if not isinstance(value, Mapping) or set(value) != set(MEMORY_FIELDS):
        raise StageDispatchError("Admission memory_budget fields are incomplete")
    result: dict[str, int | None] = {}
    for field in MEMORY_FIELDS:
        item = value[field]
        if field == "worker_data_bytes" and item is None:
            result[field] = None
            continue
        if type(item) is not int or item < 0 or (field != "max_owned_children" and item == 0):
            raise StageDispatchError(f"Admission memory_budget.{field} is invalid")
        if field != "max_owned_children" and item % MIB:
            raise StageDispatchError(f"Admission memory_budget.{field} must be a whole MiB value")
        result[field] = item
    if (result["max_owned_children"] > 0) != (result["worker_data_bytes"] is not None):
        raise StageDispatchError("Admission worker DATA budget does not match its child limit")
    return result


def _validate_gpu_admission(value: Any) -> dict[str, Any]:
    fields = {"physical_index", "gpu_uuid", "min_free_mib", "max_utilization", "poll_seconds", "hold_seconds"}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise StageDispatchError("Admission GPU thresholds are incomplete")
    if type(value["physical_index"]) is not int or value["physical_index"] not in (0, 1):
        raise StageDispatchError("A35 stage dispatcher supports only physical GPU 0 or 1")
    if not isinstance(value["gpu_uuid"], str) or re.fullmatch(r"GPU-[A-Fa-f0-9-]+", value["gpu_uuid"]) is None:
        raise StageDispatchError("Admission GPU UUID is invalid")
    for field in ("min_free_mib", "poll_seconds"):
        if type(value[field]) is not int or value[field] <= 0:
            raise StageDispatchError(f"Admission GPU threshold {field} must be positive")
    if type(value["max_utilization"]) is not int or not 0 <= value["max_utilization"] <= 100:
        raise StageDispatchError("Admission max_utilization must be in [0, 100]")
    if type(value["hold_seconds"]) is not int or value["hold_seconds"] < 0:
        raise StageDispatchError("Admission hold_seconds must be nonnegative")
    return dict(value)


def _resolve_gpu_transport(
    gpu_inventory: Callable[[], Mapping[int, str]],
    gpu_admission: Mapping[str, Any],
) -> tuple[int, str, dict[str, str]]:
    """Bind the physical transport index to the root-admitted UUID."""

    physical_index = gpu_admission["physical_index"]
    gpu_uuid = gpu_admission["gpu_uuid"]
    inventory = gpu_inventory()
    if inventory.get(physical_index) != gpu_uuid:
        raise StageDispatchError(
            f"Physical GPU {physical_index} no longer matches the root-admitted UUID"
        )
    return physical_index, gpu_uuid, {str(physical_index): gpu_uuid}


def _argv_flag(argv: Sequence[str], flag: str) -> str:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise StageDispatchError(f"Stage argv must contain exactly one value for {flag}")
    return argv[positions[0] + 1]


def _stat_fingerprint(path: Path, *, directory: bool = False) -> tuple[int, int, int, int]:
    if path.is_symlink():
        raise StageDispatchError(f"Bound input cannot be a symlink: {path}")
    try:
        info = path.stat()
    except OSError as error:
        raise StageDispatchError(f"Required prepared input is missing: {path}") from error
    if directory and not path.is_dir():
        raise StageDispatchError(f"Required prepared input is not a directory: {path}")
    if not directory and not path.is_file():
        raise StageDispatchError(f"Required prepared input is not a regular file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _require_content_sha(path: Path, expected: Any, label: str) -> str:
    expected_sha = _require_digest(expected, f"{label} SHA-256")
    _stat_fingerprint(path)
    observed_sha = _sha256_file(path)
    if observed_sha != expected_sha:
        raise StageDispatchError(f"{label} content differs from its pinned SHA-256: {path}")
    return observed_sha


def _import_receipts(run_root: Path, manifest_path: Path, manifest_sha: str,
                     source_config: Path, source_config_sha: str,
                     scientific_commit: str) -> dict[str, tuple[Path, str]]:
    result: dict[str, tuple[Path, str]] = {}
    for phase in ("import_v15", "import_validation"):
        path = run_root / "cpu_leaf_receipts" / f"{phase}.json"
        receipt = _read_json(path, f"CPU import receipt {phase}")
        preflight = receipt.get("preflight")
        source = receipt.get("source_binding")
        if (receipt.get("state") != "complete" or receipt.get("phase") != phase
                or not isinstance(preflight, Mapping)
                or preflight.get("path") != str(manifest_path)
                or preflight.get("sha256") != manifest_sha
                or not isinstance(source, Mapping)
                or source.get("git_commit") != scientific_commit
                or source.get("worktree_clean") is not True
                or source.get("source_config") != {
                    "path": str(source_config),
                    "bytes": source_config.stat().st_size,
                    "sha256": source_config_sha,
                }):
            raise StageDispatchError(f"CPU import receipt {phase} is incomplete or bound elsewhere")
        result[phase] = (path, _sha256_file(path))
    return result


def _verify_imported_input_contents(
    run_root: Path,
    manifest: Mapping[str, Any],
    cpu_receipts: Mapping[str, tuple[Path, str]],
    manifest_path: Path,
    manifest_sha256: str,
) -> None:
    """Recheck imported payload bytes against preflight and CPU import completion receipts."""

    if set(cpu_receipts) != {"import_v15", "import_validation"}:
        raise StageDispatchError("Both completed CPU import receipts are required for content verification")
    expected_manifest_path = run_root / "inputs_and_commands.json"
    if manifest_path != expected_manifest_path:
        raise StageDispatchError("CPU input import receipt must bind the canonical runroot manifest")
    _require_content_sha(manifest_path, manifest_sha256, "Bound run manifest")

    data_root = run_root / "data" / "MassSpecGym"
    data_manifest_path = data_root / "dataset_manifest.json"
    prepared_input = manifest.get("prepared_input")
    if not isinstance(prepared_input, Mapping):
        raise StageDispatchError("Manifest lacks the prepared v1.5 dataset binding")
    _require_content_sha(
        data_manifest_path, prepared_input.get("manifest_sha256"), "Imported dataset manifest",
    )
    data_manifest = _read_json(data_manifest_path, "imported v1.5 dataset manifest")
    outputs = data_manifest.get("outputs")
    if not isinstance(outputs, Mapping):
        raise StageDispatchError("Imported dataset manifest lacks its output hash inventory")
    for split in ("train", "val", "test"):
        name = f"{split}.pkl"
        output = outputs.get(name)
        if not isinstance(output, Mapping):
            raise StageDispatchError(f"Imported dataset manifest lacks its pinned {name} hash")
        _require_content_sha(data_root / name, output.get("sha256"), f"Imported split {name}")

    candidate_path = run_root / "candidate_training_input.json"
    expected_candidate = manifest.get("candidate_training_input")
    if not isinstance(expected_candidate, Mapping):
        raise StageDispatchError("Manifest lacks its candidate training input binding")
    candidate = _read_json(candidate_path, "imported candidate training input")
    if candidate != expected_candidate:
        raise StageDispatchError("candidate_training_input.json semantics differ from the manifest")
    candidate_sha = _sha256_file(candidate_path)

    completion_path = run_root / "formal_cpu_input_import_receipt.json"
    completion = _read_json(completion_path, "formal CPU input import completion receipt")
    completion_manifest = completion.get("manifest")
    if (completion.get("state") != "complete_cpu_input_import_no_training"
            or not isinstance(completion_manifest, Mapping)
            or set(completion_manifest) != {"path", "sha256"}
            or completion_manifest.get("path") != str(manifest_path)
            or completion_manifest.get("sha256") != manifest_sha256):
        raise StageDispatchError("Formal CPU input import receipt is incomplete or bound to another manifest")
    completion_stages = completion.get("stage_receipts")
    if not isinstance(completion_stages, Mapping) or set(completion_stages) != set(cpu_receipts):
        raise StageDispatchError("Formal CPU input import receipt lacks the two completed stage bindings")
    for phase, (receipt_path, receipt_sha) in cpu_receipts.items():
        stage_record = completion_stages.get(phase)
        if (not isinstance(stage_record, Mapping)
                or set(stage_record) != {"path", "sha256"}
                or stage_record.get("path") != str(receipt_path)
                or stage_record.get("sha256") != receipt_sha):
            raise StageDispatchError(f"Formal CPU input import receipt does not bind the {phase} receipt")
    artifacts = completion.get("artifacts")
    candidate_artifact = artifacts.get("candidate_training_input") if isinstance(artifacts, Mapping) else None
    if (not isinstance(candidate_artifact, Mapping)
            or set(candidate_artifact) != {"path", "semantic_manifest_match", "sha256"}
            or candidate_artifact.get("path") != str(candidate_path)
            or candidate_artifact.get("semantic_manifest_match") is not True
            or candidate_artifact.get("sha256") != candidate_sha):
        raise StageDispatchError("Formal CPU input import receipt does not bind the candidate input bytes/semantics")

    receipts: dict[str, dict[str, Any]] = {}
    for phase, (path, expected_receipt_sha) in cpu_receipts.items():
        if _sha256_file(path) != expected_receipt_sha:
            raise StageDispatchError(f"CPU import receipt changed during content verification: {phase}")
        receipt = _read_json(path, f"CPU import receipt {phase}")
        result = receipt.get("result")
        if not isinstance(result, Mapping):
            raise StageDispatchError(f"CPU import receipt {phase} lacks its completed result")
        receipts[phase] = dict(result)

    target_audit = data_manifest.get("target_audit")
    if (not isinstance(target_audit, Mapping)
            or receipts["import_v15"].get("target_audit") != target_audit):
        raise StageDispatchError("Imported dataset differs from its completed import_v15 receipt")

    prepared_validation = manifest.get("prepared_validation")
    inputs = manifest.get("inputs")
    if not isinstance(prepared_validation, Mapping) or not isinstance(inputs, Mapping):
        raise StageDispatchError("Manifest lacks its prepared validation-index binding")
    validation_sha = _require_digest(prepared_validation.get("sha256"), "prepared validation index SHA")
    validation_receipt_sha = _require_digest(
        prepared_validation.get("receipt_sha256"), "prepared validation sidecar SHA",
    )
    source_index = prepared_validation.get("path")
    if not isinstance(source_index, str) or not Path(source_index).is_absolute():
        raise StageDispatchError("Prepared validation index path is not absolute")
    index_input = inputs.get("prepared_validation_index")
    sidecar_input = inputs.get("prepared_validation_receipt")
    if (not isinstance(index_input, Mapping) or set(index_input) != {"path", "sha256"}
            or index_input.get("path") != source_index or index_input.get("sha256") != validation_sha
            or not isinstance(sidecar_input, Mapping) or set(sidecar_input) != {"path", "sha256"}
            or sidecar_input.get("path") != str(Path(source_index).with_suffix(".json"))
            or sidecar_input.get("sha256") != validation_receipt_sha):
        raise StageDispatchError("Prepared validation index/sidecar differ from their manifest input records")

    validation_path = run_root / "validation" / "mass_val_topk256.pt"
    validation_sidecar_path = validation_path.with_suffix(".json")
    _require_content_sha(validation_path, validation_sha, "Imported validation index")
    _require_content_sha(validation_sidecar_path, validation_receipt_sha, "Imported validation sidecar")
    validation_sidecar = _read_json(validation_sidecar_path, "imported validation-index sidecar")
    expected_sidecar = {
        key: value for key, value in prepared_validation.items()
        if key not in {"path", "receipt_sha256"}
    }
    if validation_sidecar != expected_sidecar:
        raise StageDispatchError("Imported validation sidecar semantics differ from the prepared index receipt")
    expected_imported = {**dict(prepared_validation), "path": str(validation_path)}
    validation_result = receipts["import_validation"].get("imported_validation")
    if (validation_result != expected_imported
            or receipts["import_validation"].get("audit") != validation_sidecar):
        raise StageDispatchError("Imported validation index differs from its completed import_validation receipt")

    baseline_checkpoint = inputs.get("baseline_checkpoint")
    if not isinstance(baseline_checkpoint, Mapping) or set(baseline_checkpoint) != {"path", "sha256"}:
        raise StageDispatchError("Manifest lacks its exact baseline checkpoint path/SHA binding")
    checkpoint_path = _resolve_regular(baseline_checkpoint.get("path"), "baseline checkpoint", directory=False)
    if str(checkpoint_path) != baseline_checkpoint.get("path"):
        raise StageDispatchError("Baseline checkpoint path is not canonical")
    _require_content_sha(checkpoint_path, baseline_checkpoint.get("sha256"), "Baseline checkpoint")


def _validate_baseline_receipt(
    request: StageRequest,
    run_root: Path,
    manifest_sha: str,
    source_config_sha: str,
    manifest: Mapping[str, Any],
    stage_output: Path,
) -> tuple[dict[str, Any], str, dict[str, Mapping[str, str]]]:
    if request.baseline_receipt_path is None or request.baseline_receipt_sha256 is None:
        raise StageDispatchError("alignment42 requires the root-issued baseline validation audit receipt and SHA")
    expected_receipt_sha = _require_digest(request.baseline_receipt_sha256, "baseline receipt SHA")
    path = _resolve_regular(request.baseline_receipt_path, "baseline receipt", directory=False)
    receipt_sha = _sha256_file(path)
    if receipt_sha != expected_receipt_sha:
        raise StageDispatchError("Baseline validation receipt SHA differs from its external binding")
    receipt = _read_json(path, "root baseline validation audit")
    if set(receipt) != BASELINE_FIELDS:
        raise StageDispatchError("Root baseline receipt fields do not match the fixed schema")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, Mapping):
        raise StageDispatchError("Manifest lacks input fingerprints")
    checkpoint = inputs.get("baseline_checkpoint")
    validation = inputs.get("prepared_validation_index")
    if not isinstance(checkpoint, Mapping) or not isinstance(validation, Mapping):
        raise StageDispatchError("Manifest lacks baseline checkpoint or validation-index bindings")
    if (receipt.get("schema") != BASELINE_SCHEMA or receipt.get("state") != "verified"
            or receipt.get("run_root") != str(run_root)
            or receipt.get("manifest_sha256") != manifest_sha
            or receipt.get("config_sha256") != source_config_sha
            or receipt.get("scientific_source_commit") != manifest.get("git_commit")
            or receipt.get("stage") != "baseline_validation"
            or receipt.get("baseline_checkpoint_sha256") != checkpoint.get("sha256")
            or receipt.get("validation_index_sha256") != validation.get("sha256")):
        raise StageDispatchError("Root baseline receipt is not bound to this run/manifest/config/source")
    output = receipt.get("output_record")
    audit = receipt.get("audit_record")
    if not isinstance(output, Mapping) or set(output) != {"path", "sha256"}:
        raise StageDispatchError("Root baseline receipt lacks its exact metrics output record")
    if not isinstance(audit, Mapping) or set(audit) != {"path", "sha256"}:
        raise StageDispatchError("Root baseline receipt lacks its exact scientific audit record")
    metrics_path = _resolve_regular(output["path"], "baseline metrics", directory=False)
    if metrics_path != stage_output / "metrics.json" or _sha256_file(metrics_path) != output["sha256"]:
        raise StageDispatchError("Baseline metrics differ from the root-issued receipt")
    audit_path = _resolve_regular(audit["path"], "baseline scientific audit", directory=False)
    _require_digest(audit["sha256"], "baseline audit SHA")
    if _sha256_file(audit_path) != audit["sha256"]:
        raise StageDispatchError("Baseline scientific audit differs from the root-issued receipt")
    return receipt, receipt_sha, {"output_record": dict(output), "audit_record": dict(audit)}


def validate_stage_request(
    request: StageRequest,
    *,
    dispatcher_root: Path,
    git_identity: Callable[[Path], tuple[str, bool]] = _git_identity,
) -> StageBinding:
    """Verify bounded receipts, fixed sources, imports, and one manifest stage."""

    if request.stage not in STAGES:
        raise StageDispatchError(f"Only one of {STAGES} may be dispatched")
    dispatcher_root = _resolve_regular(str(dispatcher_root), "dispatcher source root", directory=True)
    run_root = request.manifest_path.expanduser().resolve(strict=True).parent
    manifest_path = _resolve_regular(str(request.manifest_path), "manifest", directory=False)
    if run_root != manifest_path.parent:
        raise StageDispatchError("Manifest must live directly in run_root")
    if not run_root.is_relative_to(Path("/data1")):
        raise StageDispatchError("Formal run_root must remain below /data1")
    manifest_sha = _sha256_file(manifest_path)
    manifest = _read_json(manifest_path, "v1.5 stage manifest")
    if (manifest.get("git_commit") != SCIENTIFIC_COMMIT
            or manifest.get("device") != "cuda:0" or manifest.get("gpu") != 0):
        raise StageDispatchError(
            "Manifest differs from the fixed A35 scientific source or original planned physical GPU 0 / cuda:0"
        )
    admission_path = _resolve_regular(request.admission_path, "GPU admission receipt", directory=False)
    admission_sha = _require_digest(request.admission_sha256, "GPU admission receipt SHA")
    if _sha256_file(admission_path) != admission_sha:
        raise StageDispatchError("GPU admission receipt SHA differs from its external binding")
    admission = _read_json(admission_path, "root GPU admission receipt")
    if set(admission) != ADMISSION_FIELDS:
        raise StageDispatchError("Root GPU admission receipt fields do not match the fixed schema")
    if (admission.get("schema") != ADMISSION_SCHEMA or admission.get("state") != "authorized"
            or admission.get("test_used") is not False
            or not isinstance(admission.get("allowed_stages"), list)
            or set(admission["allowed_stages"]) != set(STAGES)
            or request.stage not in admission["allowed_stages"]):
        raise StageDispatchError("Root GPU admission does not authorize this single formal stage")
    manifest_record = admission.get("manifest")
    config_record = admission.get("config")
    if (not isinstance(manifest_record, Mapping) or set(manifest_record) != {"path", "sha256"}
            or manifest_record.get("path") != str(manifest_path)
            or manifest_record.get("sha256") != manifest_sha):
        raise StageDispatchError("Admission receipt is bound to a different preflight manifest")
    source_config_path = _resolve_regular(manifest.get("source_config"), "source config", directory=False)
    source_config_sha = _require_digest(manifest.get("source_config_sha256"), "manifest source_config_sha256")
    if _sha256_file(source_config_path) != source_config_sha:
        raise StageDispatchError("Source config no longer matches its manifest fingerprint")
    if (not isinstance(config_record, Mapping) or set(config_record) != {"path", "sha256"}
            or config_record.get("path") != str(source_config_path)
            or config_record.get("sha256") != source_config_sha):
        raise StageDispatchError("Admission receipt is bound to a different original source config")
    scientific_record = admission.get("scientific_source")
    dispatcher_record = admission.get("dispatcher_source")
    if not isinstance(scientific_record, Mapping) or "root" not in scientific_record:
        raise StageDispatchError("Admission receipt lacks its scientific source root")
    source_root = _resolve_regular(scientific_record["root"], "scientific source root", directory=True)
    if (not isinstance(scientific_record, Mapping) or set(scientific_record) != {"root", "git_commit"}
            or scientific_record.get("root") != str(source_root)
            or scientific_record.get("git_commit") != manifest.get("git_commit")):
        raise StageDispatchError("Admission scientific source binding differs from the manifest")
    if (not isinstance(dispatcher_record, Mapping) or set(dispatcher_record) != {"root", "git_commit"}
            or dispatcher_record.get("root") != str(dispatcher_root)):
        raise StageDispatchError("Admission receipt is bound to a different dispatcher worktree")
    dispatcher_commit, dispatcher_clean = git_identity(dispatcher_root)
    if dispatcher_record.get("git_commit") != dispatcher_commit or not dispatcher_clean:
        raise StageDispatchError("Dispatcher source is not the clean, fixed admitted worktree")
    source_commit, source_clean = git_identity(source_root)
    if source_commit != manifest.get("git_commit") or not source_clean:
        raise StageDispatchError("Scientific source is not the clean manifest-bound worktree")

    _validate_budget(admission.get("memory_budget"))
    gpu_admission = _validate_gpu_admission(admission.get("gpu_admission"))
    resource_path, resource_sha, resource_audit = _validate_resource_audit(
        admission.get("resource_audit"), gpu_admission,
    )
    equivalence_path, equivalence_sha, equivalence = _validate_compute_equivalence(admission.get("compute_equivalence"))
    runtime_config_path = run_root / "runtime_params.yaml"
    if runtime_config_path.is_symlink() or not runtime_config_path.is_file():
        raise StageDispatchError("Protected CPU preparation did not create runtime_params.yaml")
    if runtime_config_path.stat().st_size > MAX_JSON_BYTES:
        raise StageDispatchError("runtime_params.yaml exceeds the bounded configuration size")
    try:
        import yaml
    except ImportError as error:
        raise StageDispatchError(f"PyYAML is required to validate runtime_params.yaml: {error}") from error
    try:
        runtime_config = yaml.safe_load(runtime_config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise StageDispatchError(f"Cannot parse protected runtime_params.yaml: {error}") from error
    if runtime_config != manifest.get("runtime_config"):
        raise StageDispatchError("runtime_params.yaml differs semantically from the manifest runtime_config")
    runtime_sha = _sha256_file(runtime_config_path)

    storage_root = _resolve_regular(str(request.storage_root), "external storage root", directory=True)
    runtime_root = _resolve_regular(str(request.runtime_root), "runtime cache root", directory=True)
    if not storage_root.is_relative_to(Path("/data1")) or not run_root.is_relative_to(storage_root):
        raise StageDispatchError("run_root must be below the explicit external storage root")
    if not runtime_root.is_relative_to(storage_root):
        raise StageDispatchError("runtime cache root must be below the external storage root")
    guard_output = request.guard_output_dir.expanduser().resolve(strict=False)
    if guard_output != request.guard_output_dir.expanduser():
        raise StageDispatchError("Memory guard output path must already be canonical")
    if not guard_output.is_absolute() or not guard_output.is_relative_to(Path("/data1")):
        raise StageDispatchError("Memory guard output must be a fresh absolute directory below /data1")
    _require_new_path(guard_output, "memory guard output directory")
    if not guard_output.parent.is_dir() or guard_output.parent.is_symlink():
        raise StageDispatchError("Memory guard output parent must be an existing regular directory")

    stages = manifest.get("stages")
    if not isinstance(stages, list):
        raise StageDispatchError("Manifest stages must be a list")
    selected = [item for item in stages if isinstance(item, Mapping) and item.get("name") == request.stage]
    if len(selected) != 1 or selected[0].get("gpu") is not True:
        raise StageDispatchError("Manifest must contain exactly one GPU stage with the requested name")
    command = selected[0].get("command")
    if not isinstance(command, list) or len(command) < 3 or any(not isinstance(item, str) for item in command):
        raise StageDispatchError("Manifest stage command is not a complete string argv")
    if not Path(command[0]).is_absolute() or not Path(command[0]).is_file():
        raise StageDispatchError("Manifest stage Python interpreter is missing or not absolute")
    expected_script = "alignment_validation.py" if request.stage == "baseline_validation" else "train_align.py"
    stage_script = Path(command[1])
    if (not stage_script.is_absolute() or stage_script.name != expected_script
            or stage_script.is_symlink() or stage_script.resolve(strict=True) != source_root / expected_script):
        raise StageDispatchError("Manifest stage entrypoint does not match its fixed scientific source")
    if not stage_script.is_file():
        raise StageDispatchError("Manifest scientific stage entrypoint is missing")
    if _argv_flag(command, "--device") != "cuda:0":
        raise StageDispatchError("Manifest stage must use explicit logical cuda:0")
    data_dir = run_root / "data" / "MassSpecGym"
    validation_index = run_root / "validation" / "mass_val_topk256.pt"
    dataset_manifest = data_dir / "dataset_manifest.json"
    candidate_input = run_root / "candidate_training_input.json"
    if _argv_flag(command, "--data-path" if request.stage == "baseline_validation" else "--data_path") != str(data_dir):
        raise StageDispatchError("Manifest stage data path differs from the imported v1.5 dataset")
    raw_inputs = manifest.get("inputs")
    if not isinstance(raw_inputs, Mapping):
        raise StageDispatchError("Manifest lacks its input fingerprint mapping")
    checkpoint_record = raw_inputs.get("baseline_checkpoint")
    if not isinstance(checkpoint_record, Mapping) or set(checkpoint_record) != {"path", "sha256"}:
        raise StageDispatchError("Manifest lacks its exact baseline checkpoint path/SHA binding")
    checkpoint_path = _resolve_regular(checkpoint_record.get("path"), "baseline checkpoint", directory=False)
    if str(checkpoint_path) != checkpoint_record.get("path"):
        raise StageDispatchError("Baseline checkpoint path is not canonical")
    input_stats: dict[str, tuple[int, int, int, int]] = {
        "dataset_directory": _stat_fingerprint(data_dir, directory=True),
        "dataset_manifest": _stat_fingerprint(dataset_manifest),
        "validation_index": _stat_fingerprint(validation_index),
        "candidate_training_input": _stat_fingerprint(candidate_input),
        "baseline_checkpoint": _stat_fingerprint(checkpoint_path),
    }
    if request.stage == "baseline_validation":
        if _argv_flag(command, "--index") != str(validation_index):
            raise StageDispatchError("Baseline command is not bound to the imported validation index")
        checkpoint = _argv_flag(command, "--checkpoint")
        if checkpoint_record.get("path") != checkpoint:
            raise StageDispatchError("Baseline checkpoint command differs from its manifest fingerprint")
        stage_output = Path(_argv_flag(command, "--output"))
        if stage_output != run_root / "baseline_validation":
            raise StageDispatchError("Baseline output directory differs from the fixed runroot path")
        metrics_path = None
    else:
        if (_argv_flag(command, "--validation-index") != str(validation_index)
                or _argv_flag(command, "--candidate-training-input") != str(candidate_input)):
            raise StageDispatchError("alignment42 is not bound to the imported validation/candidate inputs")
        stage_output = Path(_argv_flag(command, "--save_dir"))
        if stage_output != run_root / "alignment42_topk256":
            raise StageDispatchError("alignment42 output directory differs from the fixed runroot path")
        metrics_path = None
    stage_output = stage_output.expanduser()
    _require_new_path(stage_output, f"{request.stage} output directory")
    manifest_path_check = run_root / "inputs_and_commands.json"
    if manifest_path != manifest_path_check:
        raise StageDispatchError("Bound manifest must use the canonical runroot filename")
    if (run_root / "status.json").exists() or (run_root / "status.json").is_symlink():
        raise StageDispatchError("The full v1.5 runner already has a status file; refusing mixed dispatch")

    cpu_receipts = _import_receipts(
        run_root, manifest_path, manifest_sha, source_config_path, source_config_sha,
        str(manifest.get("git_commit")),
    )
    _verify_imported_input_contents(run_root, manifest, cpu_receipts, manifest_path, manifest_sha)
    baseline_receipt = None
    baseline_receipt_sha = None
    baseline_records: dict[str, Mapping[str, str]] = {}
    if request.stage == "alignment42":
        baseline_receipt, baseline_receipt_sha, baseline_records = _validate_baseline_receipt(
            request, run_root, manifest_sha, source_config_sha, manifest,
            run_root / "baseline_validation",
        )
    elif request.baseline_receipt_path is not None or request.baseline_receipt_sha256 is not None:
        raise StageDispatchError("baseline_validation must not be given a completed-baseline dependency receipt")

    return StageBinding(
        request=request,
        run_root=run_root,
        dispatcher_root=dispatcher_root,
        dispatcher_commit=dispatcher_commit,
        scientific_root=source_root,
        manifest_sha256=manifest_sha,
        source_config_path=source_config_path,
        source_config_sha256=source_config_sha,
        runtime_config_path=runtime_config_path.resolve(),
        runtime_config_sha256=runtime_sha,
        admission_sha256=admission_sha,
        admission=admission,
        manifest=manifest,
        stage_command=tuple(command),
        stage_command_sha256=_sha256_argv(command),
        stage_output=stage_output,
        stage_output_metrics=metrics_path,
        input_stats=input_stats,
        cpu_receipts=cpu_receipts,
        resource_audit={"path": str(resource_path), "sha256": resource_sha},
        compute_equivalence={"path": str(equivalence_path), "sha256": equivalence_sha},
        baseline_receipt=baseline_receipt,
        baseline_receipt_sha256=baseline_receipt_sha,
        baseline_records=baseline_records,
    )


def _memory_available_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                values = line.split()
                if len(values) >= 3 and values[2] == "kB":
                    return int(values[1]) * 1024
    except (OSError, UnicodeError, ValueError) as error:
        raise StageDispatchError(f"Cannot read host MemAvailable: {error}") from error
    raise StageDispatchError("/proc/meminfo does not contain MemAvailable")


def _lock_run_root(run_root: Path) -> int:
    path = run_root / ".runner.lock"
    if path.is_symlink() or not path.is_file():
        raise StageDispatchError("Expected existing regular .runner.lock from protected CPU preparation")
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd: int | None = None
    try:
        fd = os.open(path, flags)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise StageDispatchError("Unsafe runroot .runner.lock ownership or type")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if fd is not None:
            os.close(fd)
        raise StageDispatchError(f"Cannot acquire runroot .runner.lock: {error}") from error
    except BaseException:
        if fd is not None:
            os.close(fd)
        raise
    return fd


def _write_exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise StageDispatchError(f"Receipt parent is not a regular directory: {path.parent}")
    encoded = (json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def _write_receipt(path: Path, payload: Mapping[str, Any]) -> None:
    _write_exclusive_json(path, payload)


def _gpu_api() -> dict[str, Any]:
    from SpecEmbedding.utils.gpu import gpu_inventory, gpu_snapshot
    from SpecEmbedding.utils.gpu_pool import wait_for_any_gpu
    from SpecEmbedding.utils.gpu_stage_claim import (
        observed_exit_code,
        popen_with_claim,
        process_identity,
        settle_controller_failure,
        wait_for_stage_gpu_claim,
    )

    return {
        "gpu_inventory": gpu_inventory,
        "gpu_snapshot": gpu_snapshot,
        "wait_for_any_gpu": wait_for_any_gpu,
        "wait_for_stage_gpu_claim": wait_for_stage_gpu_claim,
        "popen_with_claim": popen_with_claim,
        "process_identity": process_identity,
        "observed_exit_code": observed_exit_code,
        "settle_controller_failure": settle_controller_failure,
    }


def _verify_live(
    binding: StageBinding,
    *,
    before_start: bool,
    git_identity: Callable[[Path], tuple[str, bool]],
    verify_imported_content: bool = False,
) -> None:
    if _sha256_file(binding.request.manifest_path) != binding.manifest_sha256:
        raise StageDispatchError("Stage manifest changed during GPU admission/dispatch")
    if _sha256_file(binding.source_config_path) != binding.source_config_sha256:
        raise StageDispatchError("Original source config changed during GPU admission/dispatch")
    if _sha256_file(binding.runtime_config_path) != binding.runtime_config_sha256:
        raise StageDispatchError("runtime_params.yaml changed during GPU admission/dispatch")
    if _sha256_file(binding.request.admission_path) != binding.admission_sha256:
        raise StageDispatchError("Root GPU admission receipt changed during dispatch")
    expected_commit, clean = git_identity(binding.scientific_root)
    if expected_commit != binding.manifest.get("git_commit") or not clean:
        raise StageDispatchError("Scientific source worktree changed during dispatch")
    wrapper_commit, wrapper_clean = git_identity(binding.dispatcher_root)
    if wrapper_commit != binding.dispatcher_commit or not wrapper_clean:
        raise StageDispatchError("Dispatcher source worktree changed during dispatch")
    for phase, (path, digest) in binding.cpu_receipts.items():
        if _sha256_file(path) != digest:
            raise StageDispatchError(f"CPU import receipt changed during dispatch: {phase}")
    resource_record = binding.admission["resource_audit"]
    _validate_resource_audit(
        resource_record,
        _validate_gpu_admission(binding.admission.get("gpu_admission")),
    )
    _file_record(binding.admission["compute_equivalence"], "compute_equivalence")
    if binding.baseline_receipt is not None:
        if request_baseline := binding.request.baseline_receipt_path:
            if _sha256_file(request_baseline) != binding.baseline_receipt_sha256:
                raise StageDispatchError("Baseline dependency audit receipt changed during dispatch")
        for name, record in binding.baseline_records.items():
            _file_record(record, f"baseline {name}")
    for name, fingerprint in binding.input_stats.items():
        path = {
            "dataset_directory": binding.run_root / "data" / "MassSpecGym",
            "dataset_manifest": binding.run_root / "data" / "MassSpecGym" / "dataset_manifest.json",
            "validation_index": binding.run_root / "validation" / "mass_val_topk256.pt",
            "candidate_training_input": binding.run_root / "candidate_training_input.json",
            "baseline_checkpoint": Path(binding.manifest["inputs"]["baseline_checkpoint"]["path"]),
        }[name]
        if _stat_fingerprint(path, directory=(name == "dataset_directory")) != fingerprint:
            raise StageDispatchError(f"Prepared input identity changed during dispatch: {name}")
    if verify_imported_content:
        _verify_imported_input_contents(
            binding.run_root, binding.manifest, binding.cpu_receipts,
            binding.run_root / "inputs_and_commands.json", binding.manifest_sha256,
        )
    if before_start:
        if binding.stage_output.exists() or binding.stage_output.is_symlink():
            raise StageDispatchError(f"Stage output appeared before dispatch: {binding.stage_output}")
        if binding.request.guard_output_dir.exists() or binding.request.guard_output_dir.is_symlink():
            raise StageDispatchError(f"Memory guard output appeared before dispatch: {binding.request.guard_output_dir}")
        if _memory_available_bytes() < binding.admission["memory_budget"]["min_host_available_bytes"]:
            raise StageDispatchError("Host MemAvailable is below the root-registered stage minimum")


def _guard_commands(binding: StageBinding) -> tuple[list[str], list[str], list[str]]:
    budget = binding.admission["memory_budget"]
    guard_payload = [
        sys.executable,
        str(binding.dispatcher_root / "run_with_storage.py"),
        "--storage-root", str(binding.request.storage_root.resolve()),
        "--runtime-root", str(binding.request.runtime_root.resolve()),
        "--",
        *binding.stage_command,
    ]
    guard_argv = [
        sys.executable,
        str(binding.dispatcher_root / "run_with_memory_budget.py"),
        "--main-as-mib", str(budget["main_as_bytes"] // MIB),
        "--main-data-mib", str(budget["main_data_bytes"] // MIB),
        "--task-rss-stop-mib", str(budget["task_rss_stop_bytes"] // MIB),
        "--min-host-memavailable-mib", str(budget["min_host_available_bytes"] // MIB),
        "--max-owned-children", str(budget["max_owned_children"]),
    ]
    if budget["worker_data_bytes"] is not None:
        guard_argv.extend(("--worker-data-mib", str(budget["worker_data_bytes"] // MIB)))
    guard_argv.extend(("--output-dir", str(binding.request.guard_output_dir), "--", *guard_payload))
    return guard_argv, guard_payload, list(binding.stage_command)


def _child_environment(binding: StageBinding, gpu_uuid: str) -> dict[str, str]:
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
        "SPECEMBEDDING_REQUIRE_CUDA": "1",
        "SPECEMBEDDING_EXPECTED_CUDA_DEVICE": "cuda:0",
        "SPECEMBEDDING_EXPECTED_CUDA_UUID": gpu_uuid,
        "SPECEMBEDDING_CONFIG": str(binding.runtime_config_path),
        "PYTHONPATH": os.pathsep.join((str(binding.scientific_root), str(binding.dispatcher_root))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _record_base(binding: StageBinding, state: str) -> dict[str, Any]:
    return {
        "schema": RUNTIME_SCHEMA,
        "state": state,
        "stage": binding.request.stage,
        "run_root": str(binding.run_root),
        "manifest": {"path": str(binding.request.manifest_path.resolve()), "sha256": binding.manifest_sha256},
        "source_config": {"path": str(binding.source_config_path), "sha256": binding.source_config_sha256},
        "runtime_config": {"path": str(binding.runtime_config_path), "sha256": binding.runtime_config_sha256},
        "admission": {"path": str(binding.request.admission_path.resolve()), "sha256": binding.admission_sha256},
        "resource_audit": dict(binding.resource_audit),
        "compute_equivalence": dict(binding.compute_equivalence),
        "baseline_receipt": (
            {"path": str(binding.request.baseline_receipt_path.resolve()), "sha256": binding.baseline_receipt_sha256}
            if binding.baseline_receipt is not None and binding.request.baseline_receipt_path is not None else None
        ),
        "scientific_source": {
            "root": str(binding.scientific_root),
            "git_commit": binding.manifest.get("git_commit"),
        },
        "original_planned_physical_index": binding.manifest.get("gpu"),
        "logical_device": binding.manifest.get("device"),
        "dispatcher_source": {"root": str(binding.dispatcher_root), "git_commit": binding.dispatcher_commit},
        "stage_command_sha256": binding.stage_command_sha256,
        "stage_output": str(binding.stage_output),
        "test_used": False,
    }


def _validate_guard_terminal(
    binding: StageBinding,
    guard_output: Path,
    guard_payload: Sequence[str],
    supervisor_pid: int,
    supervisor_starttime: str,
    supervisor_exit: int,
) -> tuple[dict[str, Any], str]:
    receipt_path = guard_output / "receipt.json"
    receipt = _read_json(receipt_path, "task memory guard terminal receipt")
    expected_budget = {
        "main_as_bytes": binding.admission["memory_budget"]["main_as_bytes"],
        "main_data_bytes": binding.admission["memory_budget"]["main_data_bytes"],
        "task_rss_stop_bytes": binding.admission["memory_budget"]["task_rss_stop_bytes"],
        "min_host_available_bytes": binding.admission["memory_budget"]["min_host_available_bytes"],
        "max_owned_children": binding.admission["memory_budget"]["max_owned_children"],
        "worker_data_bytes": binding.admission["memory_budget"]["worker_data_bytes"],
    }
    identity = receipt.get("main_identity")
    if (supervisor_exit != 0 or receipt.get("receipt_type") != "process_boundary_terminal"
            or receipt.get("terminal_state") != "completed"
            or receipt.get("training_completion_claim") is not False
            or receipt.get("payload_exit_code") != 0
            or receipt.get("cleanup_verified") is not True
            or receipt.get("guards_intact") is not True
            or receipt.get("failure_reason") is not None
            or receipt.get("supervisor_pid") != supervisor_pid
            or receipt.get("command_sha256") != _sha256_argv(guard_payload)
            or receipt.get("command_executable") != guard_payload[0]
            or receipt.get("command_arg_count") != len(guard_payload)
            or receipt.get("budget") != expected_budget
            or not isinstance(identity, Mapping)
            or type(identity.get("pid")) is not int
            or type(identity.get("starttime")) is not int
            or identity.get("ppid") != supervisor_pid
            or identity.get("sid") != identity.get("pid")):
        raise StageDispatchError("Guard terminal receipt does not prove the exact successful guarded payload")
    return receipt, _sha256_file(receipt_path)


def _wait_for_supervisor_identity(api: Mapping[str, Any], process: Any) -> dict[str, Any]:
    deadline = time.monotonic() + 2.0
    last: dict[str, Any] = {"pid": int(process.pid), "state": None, "starttime": None}
    while time.monotonic() < deadline:
        last = dict(api["process_identity"](process.pid))
        if last.get("pid") == process.pid and isinstance(last.get("starttime"), (int, str)):
            return last
        if process.poll() is not None:
            break
        time.sleep(0.02)
    raise StageDispatchError(f"Could not verify supervisor PID/starttime before waiting: {last}")


def run_stage(
    request: StageRequest,
    *,
    dispatcher_root: Path,
    api: Mapping[str, Any] | None = None,
    git_identity: Callable[[Path], tuple[str, bool]] = _git_identity,
    memory_available: Callable[[], int] = _memory_available_bytes,
) -> dict[str, Any]:
    """Run one admitted manifest GPU stage under claim, memory guard and storage wrapper."""

    lock_fd: int | None = None
    claim = None
    process = None
    started_path: Path | None = None
    result_path: Path | None = None
    binding: StageBinding | None = None
    start_time = time.monotonic()
    supervisor_identity: Mapping[str, Any] | None = None
    guard_payload: list[str] = []
    guard_argv: list[str] = []
    claim_state: dict[str, Any] = {"state": "not_acquired"}
    try:
        run_root = request.manifest_path.expanduser().resolve(strict=True).parent
        lock_fd = _lock_run_root(run_root)
        binding = validate_stage_request(request, dispatcher_root=dispatcher_root, git_identity=git_identity)
        if memory_available() < binding.admission["memory_budget"]["min_host_available_bytes"]:
            raise StageDispatchError("Host MemAvailable is below the root-registered stage minimum")
        receipt_dir = binding.run_root / "stage_dispatch"
        if receipt_dir.is_symlink() or (receipt_dir.exists() and not receipt_dir.is_dir()):
            raise StageDispatchError("stage_dispatch must be a regular directory")
        receipt_dir.mkdir(parents=True, exist_ok=True)
        started_path = receipt_dir / f"{request.stage}.started.json"
        result_path = receipt_dir / f"{request.stage}.json"
        failure_path = receipt_dir / f"{request.stage}.failure.json"
        for candidate in (started_path, result_path, failure_path):
            _require_new_path(candidate, "single-stage dispatch receipt")
        _verify_live(binding, before_start=True, git_identity=git_identity)
        started_record = _record_base(binding, "waiting_for_gpu")
        started_record.update({"started_at": _utc_now(), "stage_command": list(binding.stage_command)})
        _write_exclusive_json(started_path, started_record)

        gpu_api = dict(_gpu_api() if api is None else api)
        settings = type("GPUThresholds", (), binding.admission["gpu_admission"])()
        physical_gpu_index, gpu_uuid, pinned = _resolve_gpu_transport(
            gpu_api["gpu_inventory"], binding.admission["gpu_admission"],
        )
        owner = {
            "runner": "run_a35_gpu_stage",
            "stage": request.stage,
            "controller_pid": os.getpid(),
            "run_root": str(binding.run_root),
            "manifest_sha256": binding.manifest_sha256,
            "stage_command_sha256": binding.stage_command_sha256,
        }

        def before_dispatch() -> None:
            _verify_live(
                binding, before_start=True, git_identity=git_identity, verify_imported_content=True,
            )
            if memory_available() < binding.admission["memory_budget"]["min_host_available_bytes"]:
                raise StageDispatchError("Host MemAvailable fell below the registered minimum while awaiting GPU")

        claim, gpu_state = gpu_api["wait_for_stage_gpu_claim"](
            [physical_gpu_index], settings, pinned, Path("/data1/zyl/SpecEmbedding/audits/gpu_claims"), owner,
            wait_for_any_gpu_fn=gpu_api["wait_for_any_gpu"],
            snapshot_fn=gpu_api["gpu_snapshot"],
            before_dispatch=before_dispatch,
        )
        claim_state = {
            "state": "claimed", "gpu_index": physical_gpu_index, "gpu_uuid": gpu_uuid,
            "path": str(claim.path),
        }
        _verify_live(binding, before_start=True, git_identity=git_identity)
        guard_argv, guard_payload, stage_argv = _guard_commands(binding)
        child_env = _child_environment(binding, gpu_uuid)
        launch_log = receipt_dir / f"{request.stage}.guard-launch.log"
        if launch_log.exists() or launch_log.is_symlink():
            raise StageDispatchError(f"Refusing existing guard launch log: {launch_log}")
        with launch_log.open("xb") as handle:
            process = gpu_api["popen_with_claim"](
                guard_argv,
                claim,
                cwd=str(binding.dispatcher_root),
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                shell=False,
            )
        supervisor_identity = _wait_for_supervisor_identity(gpu_api, process)
        claim.write({
            **owner,
            "state": "running_guarded_stage",
            "gpu_index": physical_gpu_index,
            "gpu_uuid": gpu_uuid,
            "supervisor_pid": process.pid,
            "supervisor_starttime": supervisor_identity["starttime"],
        })
        # No dispatcher deadline is imposed: GPU wait is unbounded and the
        # admitted formal stage runs to its guard's terminal cleanup.
        supervisor_exit = int(process.wait())
        _verify_live(binding, before_start=False, git_identity=git_identity)
        guard_receipt, guard_sha = _validate_guard_terminal(
            binding, request.guard_output_dir, guard_payload,
            process.pid, str(supervisor_identity["starttime"]), supervisor_exit,
        )
        if not binding.stage_output.is_dir() or binding.stage_output.is_symlink():
            raise StageDispatchError("Guard completed but the expected stage output directory is absent")
        payload_identity = guard_receipt["main_identity"]
        payload = {
            "pid": payload_identity["pid"],
            "starttime": payload_identity["starttime"],
            "exit_code": guard_receipt["payload_exit_code"],
        }
        claim.release({**owner, "state": "released_after_guard_cleanup", "gpu_index": physical_gpu_index,
                       "gpu_uuid": gpu_uuid,
                       "supervisor_pid": process.pid, "supervisor_exit_code": supervisor_exit})
        claim_state = {
            "state": "released_after_guard_cleanup", "gpu_index": physical_gpu_index, "gpu_uuid": gpu_uuid,
        }
        result = _record_base(binding, "guard_completed")
        result.update({
            "started_at": started_record["started_at"],
            "completed_at": _utc_now(),
            "elapsed_seconds": round(time.monotonic() - start_time, 3),
            "admission": {
                "gpu_index": physical_gpu_index,
                "gpu_uuid": gpu_uuid,
                "observed_state": dict(gpu_state),
                "thresholds": dict(binding.admission["gpu_admission"]),
            },
            "cpu_import_receipts": {
                name: {"path": str(path), "sha256": digest}
                for name, (path, digest) in binding.cpu_receipts.items()
            },
            "stage_command_sha256": _sha256_argv(stage_argv),
            "guard_payload_command_sha256": _sha256_argv(guard_payload),
            "guard_argv_sha256": _sha256_argv(guard_argv),
            "stage_output_present": True,
            "supervisor": {
                "pid": process.pid,
                "starttime": supervisor_identity["starttime"],
                "exit_code": supervisor_exit,
            },
            "payload": payload,
            "guard_receipt": {"path": str(request.guard_output_dir / "receipt.json"), "sha256": guard_sha},
            "guard_terminal": {
                "terminal_state": guard_receipt["terminal_state"],
                "payload_exit_code": guard_receipt["payload_exit_code"],
                "cleanup_verified": guard_receipt["cleanup_verified"],
                "guards_intact": guard_receipt["guards_intact"],
                "training_completion_claim": False,
            },
            "claim": {
                "state": "released_after_guard_cleanup", "gpu_index": physical_gpu_index, "gpu_uuid": gpu_uuid,
            },
            "stage_audit": "pending_root_scientific_audit",
        })
        _write_receipt(result_path, result)
        return result
    except BaseException as error:
        if claim is not None and not claim.closed:
            if process is None:
                claim.release({"runner": "run_a35_gpu_stage", "stage": request.stage,
                               "state": "released_before_child", "error": repr(error)[:1000]})
                claim_state = {"state": "released_before_child", "gpu_index": physical_gpu_index}
            else:
                outcome = gpu_api["settle_controller_failure"](claim, process, {
                    "runner": "run_a35_gpu_stage", "stage": request.stage,
                    "supervisor_pid": process.pid, "error": repr(error)[:1000],
                })
                claim_state = dict(outcome)
        if binding is not None and started_path is not None and result_path is not None:
            failure_path = result_path.with_name(result_path.stem + ".failure.json")
            if not failure_path.exists() and not failure_path.is_symlink():
                failure = _record_base(binding, "guard_failed_or_interrupted")
                failure.update({
                    "failed_at": _utc_now(),
                    "error": {"type": type(error).__name__, "message": str(error)[:2000]},
                    "supervisor": ({
                        "pid": getattr(process, "pid", None),
                        "starttime": None if supervisor_identity is None else supervisor_identity.get("starttime"),
                        "observed_exit_code": None if process is None else gpu_api["observed_exit_code"](process),
                    }),
                    "claim": claim_state,
                })
                try:
                    _write_receipt(failure_path, failure)
                except (OSError, StageDispatchError):
                    pass
        raise
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)
