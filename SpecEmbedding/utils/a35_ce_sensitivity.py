"""Preregistered, validation-only CE median sensitivity for the selected A35 model.

This module does not train, select, or change model weights.  Its only
intervention replaces known validation collision-energy values with the
float32 representation of the median of known *raw* training collision-energy
values.  Missing validation values and their known-mask remain untouched.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import struct
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from SpecEmbedding.models_spectrum_conditioning import spectrum_conditioning_kind
from SpecEmbedding.utils.formal_alignment import load_formal_alignment
from SpecEmbedding.utils.optimization_audit import audit_snapshot
from SpecEmbedding.utils.retrieval_validation import (
    AlignmentRetrievalValidator,
    load_validation_graph_cache,
    load_validation_index,
    retrieval_metrics,
    tensor_sha256,
    validation_index_receipt,
)
from SpecEmbedding.utils.spectrum_condition_metadata import (
    condition_metadata_files,
    condition_model_settings,
    load_spectrum_condition_cache,
)
from SpecEmbedding.utils.weight_averaging import state_tensor_sha256

SCHEMA = "a35-ce-median-sensitivity-v1"
CONTROL_SCHEMA = "a35-ce-known-validation-median-control-v1"
SCIENTIFIC_COMMIT = "c2a4371bdc90df056b00ebbf929dba95ffe119e5"
DISPATCHER_COMMIT = "28829abb6855497159cd5f4c695bbe9aad37bd8c"
FULL_VALIDATION_QUERIES = 19423
FULL_DATASET_COUNTS = {"train": 194119, "val": 19429, "test": 17556}
VALIDATION_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]
EXTERNAL_STORAGE_ROOT = Path("/data1")


class CESensitivityError(RuntimeError):
    """A completed-audit, cache, intervention, or evaluation binding failed."""


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise CESensitivityError(message)


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_sha(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64 and value == value.lower()
            and not set(value) - set("0123456789abcdef"))


def _canonical_file(path: str | os.PathLike[str], label: str) -> Path:
    _require(isinstance(path, (str, os.PathLike)) and bool(path), f"{label} path is required")
    supplied = Path(path).expanduser()
    _require(supplied.is_absolute() and not supplied.is_symlink(), f"{label} must be absolute and not a symlink")
    try:
        resolved = supplied.resolve(strict=True)
    except OSError as error:
        raise CESensitivityError(f"{label} does not exist: {supplied}") from error
    _require(resolved.is_file(), f"{label} is not a regular file: {resolved}")
    return resolved


def _canonical_directory(path: str | os.PathLike[str], label: str) -> Path:
    _require(isinstance(path, (str, os.PathLike)) and bool(path), f"{label} path is required")
    supplied = Path(path).expanduser()
    _require(supplied.is_absolute() and not supplied.is_symlink(), f"{label} must be absolute and not a symlink")
    try:
        resolved = supplied.resolve(strict=True)
    except OSError as error:
        raise CESensitivityError(f"{label} does not exist: {supplied}") from error
    _require(resolved.is_dir(), f"{label} is not a directory: {resolved}")
    return resolved


def _file_binding(
    record: Any,
    label: str,
    artifact_sha256: Mapping[str, Any],
    *,
    extra_fields: tuple[str, ...] = (),
) -> tuple[Path, str]:
    _require(isinstance(record, Mapping) and set(record) == {"path", "sha256", *extra_fields},
             f"{label} must contain path, sha256, and only {extra_fields}")
    path = _canonical_file(record["path"], f"{label}.path")
    digest = record["sha256"]
    _require(_valid_sha(digest) and _sha256_file(path) == digest, f"{label} SHA-256 changed")
    _require(artifact_sha256.get(str(path)) == digest, f"{label} is absent from complete-audit artifact bindings")
    return path, digest


def _verify_digest_map(records: Any, label: str) -> dict[str, str]:
    _require(isinstance(records, Mapping) and records, f"{label} must be a nonempty path-to-SHA map")
    result: dict[str, str] = {}
    for raw_path, digest in records.items():
        path = _canonical_file(raw_path, f"{label} path")
        _require(_valid_sha(digest) and _sha256_file(path) == digest, f"{label} file changed: {path}")
        result[str(path)] = digest
    return result


def validate_completion_audit(
    report: Mapping[str, Any],
    *,
    completion_audit_path: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    validation_index_path: str | os.PathLike[str],
    selection_path: str | os.PathLike[str],
    checkpoint_path: str | os.PathLike[str],
    condition_cache_path: str | os.PathLike[str],
    graph_cache_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Fail closed unless the supplied report binds the finished A35 validation."""

    audit_path = _canonical_file(completion_audit_path, "completion audit")
    _require(isinstance(report, Mapping), "Completion audit must be a JSON object")
    _require(report.get("state") == "complete_validation_audit"
             and report.get("test_evaluated_by_this_audit") is False,
             "A complete validation-only scientific audit is required")
    _require(report.get("source_commit") == SCIENTIFIC_COMMIT,
             "Completion audit is not bound to the fixed R2 scientific source")
    artifact_sha256 = report.get("artifact_sha256")
    _require(isinstance(artifact_sha256, Mapping), "Completion audit has no artifact SHA map")

    evidence = report.get("completion_evidence")
    _require(isinstance(evidence, Mapping)
             and evidence.get("execution_mode") == "a35_single_stage_dispatch"
             and evidence.get("schema") == "a35-completion-audit-v1"
             and evidence.get("runner_status_json_present") is False
             and evidence.get("promotion_performed") is False,
             "Completion evidence does not identify the fixed A35 dispatcher")
    source_commits = evidence.get("source_commits")
    _require(source_commits == {"scientific": SCIENTIFIC_COMMIT, "dispatcher": DISPATCHER_COMMIT},
             "Completion evidence source commits differ from the fixed R2/R7 protocol")
    _require(_valid_sha(evidence.get("derived_status_view_sha256")),
             "Completion evidence lacks its derived dispatch-view digest")
    derived_evidence = _verify_digest_map(
        evidence.get("derived_status_evidence_sha256"), "completion dispatch evidence",
    )
    bindings = evidence.get("bindings")
    _require(isinstance(bindings, Mapping), "Completion evidence has no concrete input bindings")

    run_root = _canonical_directory(bindings.get("run_root"), "completed run root")
    report_run = report.get("run")
    _require(isinstance(report_run, str) and Path(report_run).expanduser().is_absolute()
             and Path(report_run).expanduser().resolve() == run_root,
             "Top-level audit run path differs from completion evidence")
    bound_config, config_sha = _file_binding(bindings.get("runtime_config"), "runtime config", artifact_sha256)
    bound_index, index_sha = _file_binding(
        bindings.get("validation_index"), "validation index", artifact_sha256, extra_fields=("queries",),
    )
    bound_selection, selection_sha = _file_binding(bindings.get("selection"), "selection", artifact_sha256)
    bound_checkpoint, checkpoint_sha = _file_binding(
        bindings.get("selected_checkpoint"), "selected checkpoint", artifact_sha256,
        extra_fields=("selected_epoch",),
    )
    bound_manifest, manifest_sha = _file_binding(bindings.get("manifest"), "run manifest", artifact_sha256)
    candidate_record = bindings.get("candidate_training_input")
    bound_candidate, candidate_sha = _file_binding(
        candidate_record, "candidate-training input", artifact_sha256,
    )
    _require(bindings.get("validation_index", {}).get("queries") == FULL_VALIDATION_QUERIES,
             "Completion audit does not bind the full 19,423-query validation index")
    _require(bindings.get("selected_checkpoint", {}).get("selected_epoch") == report.get("selected_epoch"),
             "Selected epoch differs between the completed audit and checkpoint binding")
    _require(type(report.get("selected_epoch")) is int and report["selected_epoch"] > 0,
             "Completed audit has an invalid selected epoch")

    explicit_paths = {
        "runtime config": (bound_config, config_path),
        "validation index": (bound_index, validation_index_path),
        "selection": (bound_selection, selection_path),
        "selected checkpoint": (bound_checkpoint, checkpoint_path),
    }
    for label, (bound, explicit) in explicit_paths.items():
        actual = _canonical_file(explicit, label)
        _require(actual == bound, f"Explicit {label} differs from the completed audit")

    _require(bound_selection == bound_checkpoint.parent / "alignment_selection.json"
             and bound_checkpoint.name == "best_model_stage2.pth"
             and bound_checkpoint.parent.name == "alignment42_topk256",
             "Only the fixed selected A35 validation checkpoint can be diagnosed")
    _require(bound_manifest.parent == run_root
             and bound_checkpoint.parent.parent == run_root
             and bound_config.is_file(),
             "Completion manifest/config path is inconsistent with the audited run")

    graph_binding = bindings.get("validation_graph_cache")
    _require(isinstance(graph_binding, Mapping), "A35 selected validation requires its audited graph-cache binding")
    graph_root = _canonical_directory(graph_binding.get("directory"), "validation graph cache")
    _require(graph_root == _canonical_directory(graph_cache_path, "explicit graph cache"),
             "Explicit graph cache differs from the complete-audit binding")
    _require(_valid_sha(graph_binding.get("manifest_sha256"))
             and _valid_sha(graph_binding.get("audit_sha256")),
             "Validation graph-cache receipt is malformed")
    top_graph = report.get("validation_graph_cache")
    _require(isinstance(top_graph, Mapping) and dict(top_graph) == dict(graph_binding),
             "Top-level graph-cache audit differs from completion evidence")

    condition_receipts = bindings.get("spectrum_condition_metadata")
    _require(isinstance(condition_receipts, Mapping) and set(condition_receipts) == {"train", "val"},
             "Completed A35 audit lacks both spectrum-condition cache receipts")
    _require(report.get("spectrum_condition_metadata") == condition_receipts,
             "Top-level CE-cache provenance differs from completion evidence")
    train_receipt, val_receipt = condition_receipts["train"], condition_receipts["val"]
    _require(isinstance(train_receipt, Mapping) and isinstance(val_receipt, Mapping)
             and train_receipt.get("split") == "train" and val_receipt.get("split") == "val"
             and train_receipt.get("directory") == val_receipt.get("directory"),
             "Train/validation CE receipts do not describe one shared cache")
    cache_root = _canonical_directory(train_receipt.get("directory"), "CE condition cache")
    _require(cache_root == _canonical_directory(condition_cache_path, "explicit CE condition cache"),
             "Explicit CE cache differs from the completed audit")

    for label, path, digest in (
        ("CE manifest", cache_root / "manifest.json", train_receipt.get("manifest_sha256")),
        ("CE audit", cache_root / "audit.json", train_receipt.get("audit_sha256")),
        ("CE train payload", cache_root / "train.json", train_receipt.get("payload_sha256")),
        ("CE validation payload", cache_root / "val.json", val_receipt.get("payload_sha256")),
    ):
        _require(_valid_sha(digest) and _sha256_file(path) == digest,
                 f"{label} changed since the complete validation audit")
        _require(artifact_sha256.get(str(path.resolve())) == digest,
                 f"{label} is absent from completed-audit artifact bindings")

    manifest_doc = json.loads(bound_manifest.read_text(encoding="utf-8"))
    _require(isinstance(manifest_doc, Mapping)
             and manifest_doc.get("git_commit") == SCIENTIFIC_COMMIT
             and manifest_doc.get("device") == "cuda:0"
             and manifest_doc.get("gpu") == 0,
             "Run manifest differs from the fixed A35 scientific source and planned device")
    _require(evidence.get("test_used") is False,
             "Completion evidence indicates test data were used")
    full_epoch_counts = report.get("full_epoch_counts")
    _require(isinstance(full_epoch_counts, Mapping)
             and full_epoch_counts.get("val") == FULL_VALIDATION_QUERIES,
             "Completed audit did not cover the full eligible validation split")
    _require(isinstance(report.get("selected_metrics"), Mapping), "Completed audit has no selected metrics")

    return {
        "audit_path": str(audit_path),
        "audit_sha256": _sha256_file(audit_path),
        "run_root": str(run_root),
        "selected_epoch": int(report["selected_epoch"]),
        "source_commits": dict(source_commits),
        "derived_status_view_sha256": evidence["derived_status_view_sha256"],
        "derived_status_evidence_sha256": derived_evidence,
        "bindings": {
            "manifest": {"path": str(bound_manifest), "sha256": manifest_sha},
            "runtime_config": {"path": str(bound_config), "sha256": config_sha},
            "validation_index": {"path": str(bound_index), "sha256": index_sha,
                                  "queries": FULL_VALIDATION_QUERIES},
            "selection": {"path": str(bound_selection), "sha256": selection_sha},
            "selected_checkpoint": {"path": str(bound_checkpoint), "sha256": checkpoint_sha,
                                    "selected_epoch": int(report["selected_epoch"])},
            "candidate_training_input": {"path": str(bound_candidate), "sha256": candidate_sha},
            "validation_graph_cache": copy.deepcopy(dict(graph_binding)),
            "spectrum_condition_metadata": copy.deepcopy(dict(condition_receipts)),
        },
        "artifact_sha256": dict(artifact_sha256),
    }


def _metadata_known_raw_values(metadata: Any, split: str) -> tuple[np.ndarray, np.ndarray]:
    provenance = getattr(metadata, "provenance", None)
    _require(isinstance(provenance, Mapping) and provenance.get("split") == split,
             f"Expected a validated {split} spectrum-condition cache")
    rows = getattr(metadata, "rows", None)
    known_array = np.asarray(getattr(metadata, "collision_energy_known", []), dtype=np.bool_)
    input_array = np.asarray(getattr(metadata, "collision_energy", []), dtype=np.float32)
    _require(isinstance(rows, list) and known_array.shape == input_array.shape == (len(rows),),
             f"{split} CE metadata arrays do not match their canonical rows")
    row_known: list[bool] = []
    raw_known: list[float] = []
    expected_input = np.full((len(rows),), np.nan, dtype=np.float32)
    for offset, row in enumerate(rows):
        _require(isinstance(row, Mapping) and type(row.get("collision_energy_known")) is bool,
                 f"Invalid {split} CE row at {offset}")
        known = row["collision_energy_known"]
        row_known.append(known)
        raw = row.get("collision_energy_raw")
        if known:
            _require(isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)),
                     f"Known {split} CE row has no finite raw value at {offset}")
            raw_known.append(float(raw))
            expected_input[offset] = np.float32(raw)
        else:
            _require(raw is None, f"Unknown {split} CE row contains an imputed raw value at {offset}")
    _require(np.array_equal(np.asarray(row_known, dtype=np.bool_), known_array),
             f"{split} CE mask differs from canonical cache rows")
    _require(np.array_equal(expected_input, input_array, equal_nan=True),
             f"{split} float32 CE model inputs differ from canonical raw rows")
    return np.asarray(raw_known, dtype=np.float64), known_array.copy()


def derive_train_known_ce_median(train_metadata: Any) -> dict[str, Any]:
    """Compute the preregistered median from known canonical raw train CE values."""

    raw, known = _metadata_known_raw_values(train_metadata, "train")
    _require(raw.size == int(known.sum()) and raw.size > 0,
             "Training CE cache contains no known raw collision energies")
    median64 = float(np.median(raw.astype(np.float64, copy=False)))
    median32 = np.float32(median64)
    _require(math.isfinite(median64) and np.isfinite(median32), "Training raw-CE median is non-finite")
    return {
        "source": "canonical_train_cache_rows.collision_energy_raw_known_only",
        "train_queries": int(len(train_metadata.rows)),
        "train_known_queries": int(raw.size),
        "raw_known_values_sha256": hashlib.sha256(raw.astype("<f8", copy=False).tobytes()).hexdigest(),
        "median_raw_float64": median64,
        "median_input_float32": float(median32),
        "median_input_float32_bits": struct.pack("<f", float(median32)).hex(),
    }


def median_override_arrays(
    collision_energy: Any,
    collision_energy_known: Any,
    median_input_float32: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return independent arrays with known CE replaced and unknowns preserved."""

    values = np.array(collision_energy, dtype=np.float32, copy=True)
    known = np.array(collision_energy_known, dtype=np.bool_, copy=True)
    median = np.float32(median_input_float32)
    _require(values.ndim == known.ndim == 1 and values.shape == known.shape and values.size > 0,
             "Validation CE values and mask must be nonempty aligned vectors")
    _require(bool(known.any()) and np.isfinite(median),
             "Median sensitivity requires known validation CE and a finite float32 median")
    _require(bool(np.isfinite(values[known]).all()) and bool(np.isnan(values[~known]).all()),
             "Validation CE values do not preserve canonical known/missing representation")
    values[known] = median
    _require(bool(np.all(values[known] == median)) and bool(np.isnan(values[~known]).all()),
             "Median override failed to preserve the known/missing CE semantics")
    return values, known


class MedianKnownCEValidationSpectra:
    """Dataset wrapper replacing only known validation CE; never mutates its base."""

    def __init__(self, base: Any, median_input_float32: float):
        self.base = base
        source_values = np.asarray(getattr(base, "collision_energy", []), dtype=np.float32)
        source_known = np.asarray(getattr(base, "collision_energy_known", []), dtype=np.bool_)
        self.collision_energy, self.collision_energy_known = median_override_arrays(
            source_values, source_known, median_input_float32,
        )
        _require(len(base) == len(self.collision_energy), "Validation spectra and CE arrays differ in length")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.base[index])
        item["collision_energy"] = float(self.collision_energy[index])
        item["collision_energy_known"] = bool(self.collision_energy_known[index])
        return item


def _control_descriptor(
    *,
    median_evidence: Mapping[str, Any],
    train_metadata: Any,
    validation_metadata: Any,
    validation_mask: np.ndarray,
) -> dict[str, Any]:
    train_provenance = copy.deepcopy(train_metadata.provenance)
    val_provenance = copy.deepcopy(validation_metadata.provenance)
    cache_files = condition_metadata_files({"train": train_provenance, "val": val_provenance})
    return {
        "schema": CONTROL_SCHEMA,
        "intervention": "replace_known_validation_collision_energy_with_train_known_raw_median",
        "known_validation_values_source": "training_known_collision_energy_raw_float64_median_cast_once_to_float32",
        "unknown_validation_values_source": "unchanged_original_missing_unknown_cache_value",
        "validation_known_mask_unchanged": True,
        "validation_known_mask_sha256": hashlib.sha256(validation_mask.astype(np.uint8).tobytes()).hexdigest(),
        "train_median_evidence": dict(median_evidence),
        "condition_cache_provenance": {"train": train_provenance, "val": val_provenance},
        "condition_cache_file_bindings": cache_files,
    }


def _control_arrays_sha256(values: np.ndarray, known: np.ndarray) -> dict[str, str]:
    return {
        "collision_energy_float32_sha256": hashlib.sha256(values.astype("<f4", copy=False).tobytes()).hexdigest(),
        "collision_energy_known_uint8_sha256": hashlib.sha256(known.astype(np.uint8, copy=False).tobytes()).hexdigest(),
    }


def _index_binding(index_path: Path, index: Mapping[str, Any]) -> dict[str, Any]:
    receipt_path = index_path.with_suffix(".json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = validation_index_receipt(index, index_path)
    _require(receipt == expected and expected["sha256"] == _sha256_file(index_path),
             "Validation-index sidecar receipt does not bind the loaded full index")
    return {"path": str(index_path), "receipt_sha256": _sha256_file(receipt_path), **expected}


def _metric_pair(
    baseline: Mapping[str, Any],
    controlled: Mapping[str, Any],
    index: Mapping[str, Any],
    known_mask: np.ndarray,
    top_k: tuple[int, ...],
) -> dict[str, Any]:
    known = torch.as_tensor(known_mask.copy(), dtype=torch.bool)
    positive = index["positive_mask"]
    valid = index["candidate_indices"] >= 0
    summaries: dict[str, Any] = {}
    for view, subset in (("all_validation", torch.ones_like(known)), ("known_ce_only", known)):
        _require(bool(subset.any()), f"{view} metric population is empty")
        metrics_by_arm: dict[str, dict[str, Any]] = {}
        ranks_by_arm: dict[str, torch.Tensor] = {}
        for name, snapshot in (("original", baseline), ("train_median_known_ce", controlled)):
            scores = snapshot["scores"]
            observed_metrics, observed_ranks = retrieval_metrics(
                scores[subset], positive[subset], valid[subset], top_k,
            )
            saved_ranks = snapshot["ranks"][subset]
            _require(torch.equal(observed_ranks, saved_ranks), f"{view} {name} saved ranks disagree with scores")
            metrics_by_arm[name] = observed_metrics
            ranks_by_arm[name] = observed_ranks
        base_reciprocal = torch.where(
            ranks_by_arm["original"] > 0,
            ranks_by_arm["original"].double().clamp_min(1).reciprocal(), 0,
        )
        control_reciprocal = torch.where(
            ranks_by_arm["train_median_known_ce"] > 0,
            ranks_by_arm["train_median_known_ce"].double().clamp_min(1).reciprocal(), 0,
        )
        reciprocal_delta = control_reciprocal - base_reciprocal
        summaries[view] = {
            "queries": int(subset.sum()),
            "original": metrics_by_arm["original"],
            "train_median_known_ce": metrics_by_arm["train_median_known_ce"],
            "paired_delta_median_minus_original": {
                key: metrics_by_arm["train_median_known_ce"][key] - metrics_by_arm["original"][key]
                for key in metrics_by_arm["original"]
                if isinstance(metrics_by_arm["original"][key], (int, float))
                and not isinstance(metrics_by_arm["original"][key], bool)
            },
            "paired_rank_reciprocal_transitions": {
                "improved": int((reciprocal_delta > 0).sum()),
                "unchanged": int((reciprocal_delta == 0).sum()),
                "worsened": int((reciprocal_delta < 0).sum()),
                "mean_reciprocal_rank_delta": float(reciprocal_delta.mean()),
            },
        }
    return summaries


def _cuda_memory_sample(device: torch.device) -> dict[str, int]:
    torch.cuda.synchronize(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    allocated = int(torch.cuda.memory_allocated(device))
    reserved = int(torch.cuda.memory_reserved(device))
    return {
        "current_process_allocated_bytes": allocated,
        "current_process_reserved_bytes": reserved,
        "current_process_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "current_process_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "device_point_sample_free_bytes": int(free_bytes),
        "device_point_sample_total_bytes": int(total_bytes),
        "device_point_sample_used_bytes": int(total_bytes - free_bytes),
    }


def _write_json_new(path: Path, document: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _namespace(value: Any) -> Any:
    if isinstance(value, Mapping):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


def _load_runtime_config(path: Path):
    try:
        import yaml

        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, TypeError) as error:
        raise CESensitivityError(f"Cannot load explicit A35 runtime config: {error}") from error
    _require(isinstance(document, Mapping), "A35 runtime config must be a mapping")
    required = {"model", "data", "fulltrain", "retrieval_validation"}
    _require(required <= set(document), f"A35 runtime config lacks {sorted(required - set(document))}")
    return document


def run_ce_sensitivity(args: Any) -> dict[str, Any]:
    """Run one fresh selected-checkpoint baseline and one known-CE median pass."""

    if not isinstance(args.device, str) or not args.device.startswith("cuda:"):
        raise CESensitivityError("Formal CE sensitivity requires an explicit cuda:N device")
    if os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") != "1" or not torch.cuda.is_available():
        raise CESensitivityError("Formal CE sensitivity requires the CUDA gate and an available CUDA runtime")

    audit_path = _canonical_file(args.completion_audit, "completion audit")
    config_path = _canonical_file(args.config, "runtime config")
    data_path = _canonical_directory(args.data_path, "MassSpecGym data root")
    index_path = _canonical_file(args.index, "validation index")
    selection_path = _canonical_file(args.selection, "selected checkpoint selection")
    checkpoint_path = _canonical_file(args.checkpoint, "selected checkpoint")
    condition_cache_path = _canonical_directory(args.spectrum_condition_cache, "CE condition cache")
    graph_cache_path = _canonical_directory(args.graph_cache, "validation graph cache")
    output_path = Path(args.output).expanduser()
    _require(output_path.is_absolute() and not output_path.exists() and not output_path.is_symlink(),
             "CE sensitivity output must be a new absolute directory")
    output_path = output_path.parent.resolve() / output_path.name
    _require(output_path.is_relative_to(EXTERNAL_STORAGE_ROOT),
             "CE sensitivity output must be under the external /data1 storage root")

    audit_document = json.loads(audit_path.read_text(encoding="utf-8"))
    audit_binding = validate_completion_audit(
        audit_document,
        completion_audit_path=audit_path,
        config_path=config_path,
        validation_index_path=index_path,
        selection_path=selection_path,
        checkpoint_path=checkpoint_path,
        condition_cache_path=condition_cache_path,
        graph_cache_path=graph_cache_path,
    )
    protected_inputs = (
        data_path, condition_cache_path, graph_cache_path,
        Path(audit_binding["run_root"]),
    )
    _require(all(not output_path.is_relative_to(root) and not root.is_relative_to(output_path)
                 for root in protected_inputs),
             "CE sensitivity output cannot be nested with data, caches, run, or audit inputs")
    runtime = _load_runtime_config(config_path)
    tokenizer_config = runtime["data"].get("tokenizer")
    expected_counts = runtime["fulltrain"].get("expected_counts")
    exclusions = runtime["fulltrain"].get("exclude_val_query_indices")
    _require(isinstance(tokenizer_config, Mapping)
             and isinstance(expected_counts, Mapping)
             and set(expected_counts) == set(FULL_DATASET_COUNTS)
             and all(type(expected_counts[key]) is int for key in FULL_DATASET_COUNTS)
             and dict(expected_counts) == FULL_DATASET_COUNTS
             and exclusions == VALIDATION_EXCLUSIONS,
             "Runtime config has incomplete validation data/tokenizer settings")
    _require(expected_counts["val"] - len(exclusions) == FULL_VALIDATION_QUERIES,
             "Runtime config does not describe the registered 19,423 validation queries")

    index = load_validation_index(index_path, data_path, dict(expected_counts), exclusions, dict(tokenizer_config))
    _require(len(index["sequences"]) == FULL_VALIDATION_QUERIES
             and index["raw_query_indices"] == [i for i in range(expected_counts["val"]) if i not in set(exclusions)],
             "Loaded validation index is not the full eligible query order")
    index_binding = _index_binding(index_path, index)

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    condition_settings = condition_model_settings(selection.get("model_config", {}))
    _require(condition_settings is not None and spectrum_conditioning_kind(condition_settings) == "ce_only",
             "CE sensitivity requires the selected CE-only A35 model")
    _require(selection.get("seed") == 42 and selection.get("model_config") == runtime["model"],
             "Selected checkpoint construction differs from the fixed runtime model "
             f"(seed={selection.get('seed')!r}, model_match={selection.get('model_config') == runtime['model']})")
    _require(selection.get("candidate_training_input") == audit_binding["bindings"]["candidate_training_input"],
             "Selected checkpoint candidate-training receipt differs from completed audit")
    report_conditions = audit_binding["bindings"]["spectrum_condition_metadata"]
    _require(selection.get("spectrum_condition_metadata") == report_conditions,
             "Selected checkpoint CE cache provenance differs from completed audit")

    condition_metadata = {
        split: load_spectrum_condition_cache(
            data_path, condition_cache_path, split,
            expected_counts=dict(expected_counts), exclusions=exclusions,
            tokenizer_config=dict(tokenizer_config), settings=condition_settings,
            index=index if split == "val" else None,
        )
        for split in ("train", "val")
    }
    condition_receipts = {split: item.provenance for split, item in condition_metadata.items()}
    _require(condition_receipts == report_conditions,
             "Loaded train/validation CE cache receipts differ from the completed audit")
    val_raw_known, val_known_mask = _metadata_known_raw_values(condition_metadata["val"], "val")
    _require(len(val_known_mask) == FULL_VALIDATION_QUERIES and val_raw_known.size > 0,
             "Validation cache has no known CE values or does not cover the full split")
    median_evidence = derive_train_known_ce_median(condition_metadata["train"])

    graph_cache, graph_receipt = load_validation_graph_cache(index_path, index, graph_cache_path)
    graph_binding = audit_binding["bindings"]["validation_graph_cache"]
    _require(all(graph_receipt.get(key) == graph_binding.get(key)
                 for key in ("directory", "manifest_sha256", "audit_sha256")),
             "Loaded validation graph cache differs from completed audit")
    settings = runtime["retrieval_validation"]
    expected_counts_for_model = {
        "train": int(expected_counts["train"]),
        "val": int(expected_counts["val"] - len(exclusions)),
    }
    device = torch.device(args.device)
    if device.index is None:
        raise CESensitivityError("CUDA device index must be explicit")
    model, loaded_selection, model_receipt = load_formal_alignment(
        checkpoint_path,
        device,
        dataset_outputs=index["dataset_outputs"],
        dataset_manifest_sha256=index["dataset_manifest_sha256"],
        tokenizer_config=dict(tokenizer_config),
        expected_counts=expected_counts_for_model,
        exclusions=exclusions,
    )
    _require(loaded_selection == selection and model_receipt["checkpoint_sha256"] == audit_binding["bindings"][
        "selected_checkpoint"]["sha256"], "Loaded model differs from the audited selected checkpoint")
    _require(model_receipt.get("spectrum_condition_metadata") == condition_receipts,
             "Loaded model receipt does not bind the audited CE source")
    # The public validator consumes the same retrieval settings as the formal
    # alignment path; restore the attribute-style object expected by its API.
    validation_settings = _namespace(settings)
    validator = AlignmentRetrievalValidator(
        index, validation_settings, graph_cache=graph_cache,
        spectrum_condition_metadata=condition_metadata["val"],
        index_binding=index_binding,
    )
    _require(validator.graph_cache_fingerprint is not None
             and all(validator.graph_cache_fingerprint.get(key) == graph_receipt.get(key)
                     for key in ("directory", "manifest_sha256", "audit_sha256")),
             "Validation encoder graph binding differs from the audited cache")

    train_provenance_before = copy.deepcopy(condition_metadata["train"].provenance)
    val_provenance_before = copy.deepcopy(condition_metadata["val"].provenance)
    condition_files = condition_metadata_files(condition_receipts)
    condition_file_hashes_before = {
        item["path"]: item["sha256"] for item in condition_files.values()
    }
    state_sha = state_tensor_sha256(model.state_dict())
    validator.bind_model_state(
        state_sha,
        checkpoint_kind="selected_checkpoint",
        epoch=audit_binding["selected_epoch"],
        artifact=str(checkpoint_path),
    )

    output_path.mkdir(parents=True, exist_ok=False)
    baseline_dir = output_path / "baseline"
    controlled_dir = output_path / "train_median_known_ce"
    baseline_dir.mkdir()
    baseline_path = baseline_dir / "selected_baseline_epoch000.pt"
    _require(not baseline_path.exists(), "Refusing an existing baseline score/rank snapshot")
    initial_memory = _cuda_memory_sample(device)

    def evaluate_once(stage: str, directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        validator.output_dir = directory
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        returned_metrics = validator(model, device, 0, stage)
        torch.cuda.synchronize(device)
        wall_seconds = time.monotonic() - started
        _require(math.isfinite(wall_seconds) and wall_seconds > 0,
                 f"{stage} full validation did not record a positive monotonic duration")
        snapshot_path = directory / f"{stage}_epoch000.pt"
        _require(snapshot_path.is_file(), f"{stage} did not write a complete per-query score/rank snapshot")
        memory = _cuda_memory_sample(device)
        snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
        _require(snapshot.get("protocol") == index["protocol"]
                 and snapshot.get("raw_query_indices") == index["raw_query_indices"],
                 f"{stage} snapshot does not cover the original full validation query order")
        expected_control = validator.control_metadata
        audit_snapshot(
            snapshot_path, index,
            expected_spectrum_control=expected_control,
            expected_graph_cache=validator.graph_cache_fingerprint,
            expected_spectrum_condition_metadata=condition_metadata["val"].provenance,
        )
        expected_retrieval_binding = {
            "queries": len(index["raw_query_indices"]),
            "raw_query_indices_sha256": tensor_sha256(index["raw_query_indices"]),
            "candidate_indices_sha256": tensor_sha256(index["candidate_indices"]),
            "positive_mask_sha256": tensor_sha256(index["positive_mask"]),
            "scores_sha256": tensor_sha256(snapshot["scores"]),
            "ranks_sha256": tensor_sha256(snapshot["ranks"]),
        }
        _require(snapshot.get("retrieval_binding") == expected_retrieval_binding,
                 f"{stage} snapshot retrieval hash binding differs from the audited fixed index")
        _require(returned_metrics.get("queries") == FULL_VALIDATION_QUERIES,
                 f"{stage} evaluator did not score the full validation set")
        phase = {
            "wall_seconds": wall_seconds,
            "validator_seconds": float(returned_metrics["seconds"]),
            "cuda_memory": memory,
            "device": str(device),
            "snapshot": {
                "path": str(snapshot_path),
                "sha256": _sha256_file(snapshot_path),
                "scores_sha256": expected_retrieval_binding["scores_sha256"],
                "ranks_sha256": expected_retrieval_binding["ranks_sha256"],
                "retrieval_binding": copy.deepcopy(snapshot.get("retrieval_binding")),
                "model_state_binding": copy.deepcopy(snapshot.get("model_state_binding")),
                "spectrum_control": copy.deepcopy(snapshot.get("spectrum_control")),
                "spectrum_condition_metadata": copy.deepcopy(snapshot.get("spectrum_condition_metadata")),
                "validation_graph_cache": copy.deepcopy(snapshot.get("validation_graph_cache")),
            },
        }
        return snapshot, phase

    validator.control_metadata = None
    baseline_snapshot, baseline_phase = evaluate_once("selected_baseline", baseline_dir)
    _require(state_tensor_sha256(model.state_dict()) == state_sha,
             "Model state changed during original validation evaluation")

    gc.collect()
    torch.cuda.empty_cache()
    control_descriptor = _control_descriptor(
        median_evidence=median_evidence,
        train_metadata=condition_metadata["train"],
        validation_metadata=condition_metadata["val"],
        validation_mask=val_known_mask,
    )
    controlled_spectra = MedianKnownCEValidationSpectra(
        validator.spectra, float(median_evidence["median_input_float32"]),
    )
    _require(not np.shares_memory(controlled_spectra.collision_energy, validator.spectra.collision_energy)
             and not np.shares_memory(controlled_spectra.collision_energy_known,
                                      validator.spectra.collision_energy_known),
             "Median-control arrays alias the original validation cache arrays")
    controlled_arrays_evidence = _control_arrays_sha256(
        controlled_spectra.collision_energy, controlled_spectra.collision_energy_known,
    )
    controlled_dir.mkdir()
    validator.output_dir = controlled_dir
    validator.spectra = controlled_spectra
    validator.control_metadata = {
        **control_descriptor,
        "controlled_validation_arrays": controlled_arrays_evidence,
    }
    controlled_snapshot, controlled_phase = evaluate_once("train_median_known_ce", controlled_dir)
    _require(state_tensor_sha256(model.state_dict()) == state_sha,
             "Model state changed during median-control validation evaluation")
    _require(train_provenance_before == condition_metadata["train"].provenance
             and val_provenance_before == condition_metadata["val"].provenance,
             "Condition cache provenance was mutated during sensitivity evaluation")
    for path, digest in condition_file_hashes_before.items():
        _require(_sha256_file(path) == digest, f"Original CE cache file changed during evaluation: {path}")

    baseline_binding = baseline_snapshot.get("retrieval_binding", {})
    controlled_binding = controlled_snapshot.get("retrieval_binding", {})
    shared_binding_keys = ("queries", "raw_query_indices_sha256", "candidate_indices_sha256",
                           "positive_mask_sha256")
    _require(all(baseline_binding.get(key) == controlled_binding.get(key) for key in shared_binding_keys),
             "Baseline and median-control runs did not use identical queries/candidates/labels")
    baseline_state_binding = baseline_snapshot.get("model_state_binding")
    controlled_state_binding = controlled_snapshot.get("model_state_binding")
    _require(baseline_state_binding == controlled_state_binding
             and baseline_state_binding.get("state_tensor_sha256") == state_sha
             and baseline_state_binding.get("checkpoint_kind") == "selected_checkpoint"
             and baseline_state_binding.get("artifact") == str(checkpoint_path)
             and controlled_state_binding.get("epoch") == audit_binding["selected_epoch"],
             "Baseline and control were not scored by the same selected checkpoint state")

    metric_pairs = _metric_pair(
        baseline_snapshot, controlled_snapshot, index, val_known_mask,
        tuple(validation_settings.top_k),
    )
    output = {
        "schema": SCHEMA,
        "state": "complete_validation_ce_sensitivity",
        "purpose": "single preregistered validation sensitivity; not model selection",
        "split": "val",
        "queries": FULL_VALIDATION_QUERIES,
        "test_evaluated": False,
        "used_for_checkpoint_selection": False,
        "weights_changed": False,
        "checkpoint": audit_binding["bindings"]["selected_checkpoint"],
        "selection": audit_binding["bindings"]["selection"],
        "completion_audit": {
            "path": audit_binding["audit_path"],
            "sha256": audit_binding["audit_sha256"],
            "state": audit_document["state"],
            "selected_epoch": audit_binding["selected_epoch"],
            "source_commits": audit_binding["source_commits"],
            "derived_status_view_sha256": audit_binding["derived_status_view_sha256"],
        },
        "input_bindings": {
            "runtime_config": audit_binding["bindings"]["runtime_config"],
            "validation_index": index_binding,
            "validation_graph_cache": graph_receipt,
            "spectrum_condition_metadata": condition_receipts,
            "condition_cache_file_sha256": condition_file_hashes_before,
            "selected_model_state_tensor_sha256": state_sha,
        },
        "resources": {"device_initial_memory_sample": initial_memory},
        "intervention": {
            "median": median_evidence,
            "validation_known_queries": int(val_known_mask.sum()),
            "validation_unknown_queries": int((~val_known_mask).sum()),
            "unknown_collision_energy_values_preserved_as_nan": bool(
                np.isnan(controlled_spectra.collision_energy[~val_known_mask]).all()
            ),
            "known_mask_preserved": bool(np.array_equal(
                controlled_spectra.collision_energy_known, val_known_mask,
            )),
            "original_cache_values_preserved": True,
            "control_descriptor": control_descriptor,
            "controlled_validation_arrays": controlled_arrays_evidence,
        },
        "evaluation": {
            "candidate_indices_sha256": baseline_binding["candidate_indices_sha256"],
            "positive_mask_sha256": baseline_binding["positive_mask_sha256"],
            "raw_query_indices_sha256": baseline_binding["raw_query_indices_sha256"],
            "top_k": list(validation_settings.top_k),
            "paired_metrics": metric_pairs,
        },
        "phases": {
            "original_validation_ce": baseline_phase,
            "known_validation_ce_replaced_by_train_median": controlled_phase,
            "model_loaded_once_and_reused": True,
            "cuda_cache_cleared_between_passes": True,
            "validation_molecule_embeddings_recomputed_per_pass": True,
        },
    }
    _require(_sha256_file(audit_path) == audit_binding["audit_sha256"],
             "Completion audit changed while the diagnostic ran")
    for name, record in audit_binding["bindings"].items():
        if name in {"manifest", "runtime_config", "validation_index", "selection",
                    "selected_checkpoint", "candidate_training_input"}:
            _require(_sha256_file(record["path"]) == record["sha256"],
                     f"Completed-audit input changed during sensitivity evaluation: {name}")
    graph_cache_after, graph_receipt_after = load_validation_graph_cache(
        index_path, index, graph_cache_path,
    )
    del graph_cache_after
    _require(graph_receipt_after == graph_receipt,
             "Validation graph cache changed during sensitivity evaluation")
    _require(_verify_digest_map(
        audit_document["completion_evidence"]["derived_status_evidence_sha256"],
        "completion dispatch evidence after evaluation",
    ) == audit_binding["derived_status_evidence_sha256"],
             "Completion dispatch evidence changed during sensitivity evaluation")
    _write_json_new(output_path / "diagnostic.json", output)
    return output


