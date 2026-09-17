"""Fail-closed CUDA measurement adapter for the prepared A33 chunk probe.

``graphormer_chunk_probe`` owns CPU sampling and serialized batches.  This
module only verifies that payload, constructs the existing A12/A33 model pair,
runs the synthetic checkpoint replay, and measures the three registered
cases.  GPU admission, process isolation, and the command line live in the
launcher; this module never creates a monitor, prepares a dataset, retries, or
starts formal training.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from SpecEmbedding.data.datasets_candidates import (
    CandidateAlignDataset,
    CandidateAlignmentBatch,
    candidate_align_collate_fn,
)
from SpecEmbedding.utils.graphormer_execution import GraphormerExecutionSettings

CHUNK_MEASURE_SCHEMA_VERSION = "a33-graphormer-chunk-measure-v1"
REPORT_SCHEMA_VERSION = CHUNK_MEASURE_SCHEMA_VERSION
CHUNK_PROBE_SCHEMA_VERSION = "a33-graphormer-chunk-probe-v1"
FULL_TRAIN_QUERIES = 194_119
TRAIN_BATCH_SIZE = 128
NEGATIVE_COUNT = 16
MEASUREMENT_SEED = 42
REPLAY_SEED = 553
CONSTRUCTION_SEED = 42
WARMUP_STEPS = 1
MEASURE_STEPS = 2
DEFAULT_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-4
MIN_FREE_MIB = 10_000
MAX_STEP_COST_RATIO = 2.0
RESOURCE_REPORT_NAME = "resource_report.json"
RESOURCE_FAILURE_NAME = "resource_failure.json"
CASE_NAMES = ("canonical", "tail391", "tail350")
TAIL_CASES: dict[str, dict[str, int]] = {
    "tail391": {"raw_query_index": 87_688, "dataset_epoch": 9,
                 "candidate_index": 955_539, "original_node_count": 391,
                 "augmented_node_count": 361},
    "tail350": {"raw_query_index": 113_311, "dataset_epoch": 1,
                 "candidate_index": 1_651_890, "original_node_count": 350,
                 "augmented_node_count": 350},
}


class ChunkMeasureError(ValueError):
    """Raised when prepared inputs or a resource measurement is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ChunkMeasureError(message)


def _path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def sha256_file(path: str | Path) -> str:
    resolved = _path(path)
    _require(resolved.is_file(), f"Required file does not exist: {resolved}")
    digest = hashlib.sha256()
    try:
        with resolved.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise ChunkMeasureError(f"Cannot read required file: {resolved}") from error
    return digest.hexdigest()


def file_receipt(path: str | Path) -> dict[str, Any]:
    resolved = _path(path)
    _require(resolved.is_file(), f"Required file does not exist: {resolved}")
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}


def _json(path: str | Path) -> dict[str, Any]:
    resolved = _path(path)
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ChunkMeasureError(f"Cannot read JSON mapping: {resolved}") from error
    _require(isinstance(value, dict), f"Expected a JSON object: {resolved}")
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, torch.Tensor):
        _require(value.numel() <= 4096, "Refusing to serialize a large tensor in a failure receipt")
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) or value is None:
        return value
    return str(value)


def write_json_new(path: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Write one strict JSON receipt and refuse every overwrite."""

    resolved = _path(path)
    _require(not resolved.exists() and not resolved.is_symlink(), f"Refusing to overwrite output: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f".{resolved.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(_jsonable(payload), handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, resolved)
        temporary.unlink()
    except FileExistsError as error:
        raise ChunkMeasureError(f"Refusing to overwrite output: {resolved}") from error
    except (OSError, TypeError, ValueError) as error:
        raise ChunkMeasureError(f"Cannot write JSON receipt: {resolved}") from error
    finally:
        if temporary.exists():
            temporary.unlink()
    return file_receipt(resolved)


def _receipt(value: Any, name: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a file receipt")
    raw_path, expected = value.get("path"), value.get("sha256")
    _require(isinstance(raw_path, str) and raw_path, f"{name}.path is missing")
    _require(isinstance(expected, str) and len(expected) == 64 and expected == expected.lower(),
             f"{name}.sha256 is invalid")
    resolved = _path(raw_path)
    actual = cache.get(str(resolved))
    if actual is None:
        actual = file_receipt(resolved)
        cache[str(resolved)] = actual
    _require(actual["sha256"] == expected, f"Prepared input changed: {resolved}")
    if "bytes" in value:
        _require(int(value["bytes"]) == actual["bytes"], f"Prepared input size changed: {resolved}")
    return actual


def _verify_receipts(value: Any, name: str, cache: dict[str, dict[str, Any]]) -> None:
    if isinstance(value, Mapping):
        if "path" in value and "sha256" in value:
            _receipt(value, name, cache)
            for key, child in value.items():
                if key not in {"path", "bytes", "sha256"}:
                    _verify_receipts(child, f"{name}.{key}", cache)
        else:
            for key, child in value.items():
                _verify_receipts(child, f"{name}.{key}", cache)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _verify_receipts(child, f"{name}[{index}]", cache)


def _input_paths(inputs: Mapping[str, Any]) -> dict[str, Path]:
    names = (
        "old_manifest", "old_prepared_inputs", "tail_receipt", "tail_root_verification",
        "node_ptr", "training_graph_cache", "execution_config", "old_probe_config",
        "graphormer_config", "candidate_training_input", "candidate_metadata", "dataset_manifest",
    )
    result: dict[str, Path] = {}
    for name in names:
        receipt = inputs.get(name)
        _require(isinstance(receipt, Mapping), f"Prepared manifest input receipt is missing: {name}")
        raw = receipt.get("path")
        _require(isinstance(raw, str) and raw, f"Prepared manifest input path is missing: {name}")
        result[name] = _path(raw)
    raw_data = inputs.get("data_path")
    _require(isinstance(raw_data, str) and raw_data, "Prepared manifest data_path is missing")
    result["data_path"] = _path(raw_data)
    return result


def _verify_source_bindings(
    manifest: Mapping[str, Any], paths: Mapping[str, Path], *,
    require_original_worktree: bool, legacy_request_path: str | Path | None,
) -> dict[str, Any]:
    """Verify source files at their prepared paths and overlap with active code.

    CPU preparation and CUDA measurement may use separate fixed worktrees.  A
    repository path or commit is therefore metadata; the shared computation
    files are the actual cross-worktree binding.
    """

    from SpecEmbedding.utils import graphormer_chunk_probe as chunk_probe

    expected = manifest.get("source_bindings")
    _require(isinstance(expected, Mapping), "Prepared manifest has no source bindings")
    expected_files = expected.get("files")
    _require(isinstance(expected_files, Mapping) and expected_files, "Prepared source files are incomplete")
    prepared_files: dict[str, Any] = {}
    cache: dict[str, dict[str, Any]] = {}
    for name, receipt in expected_files.items():
        prepared_files[str(name)] = _receipt(receipt, f"source_bindings.files.{name}", cache)
    try:
        active = chunk_probe.current_source_bindings()
    except (OSError, RuntimeError, ValueError) as error:
        raise ChunkMeasureError("Cannot resolve active source bindings") from error
    active_files = active.get("files") if isinstance(active, Mapping) else None
    _require(isinstance(active_files, Mapping), "Active source bindings have no files")
    overlap: dict[str, Any] = {}
    for name, prepared in prepared_files.items():
        current = active_files.get(name)
        _require(isinstance(current, Mapping), f"Active source is missing overlap file: {name}")
        _require(current.get("sha256") == prepared.get("sha256"), f"Overlapping source changed: {name}")
        overlap[name] = {"prepared": prepared, "active": dict(current)}

    inherited = manifest.get("inherited_legacy_probe")
    _require(isinstance(inherited, Mapping), "Prepared manifest has no inherited legacy receipt")
    old_receipt = inherited.get("manifest")
    _require(isinstance(old_receipt, Mapping), "Inherited legacy manifest receipt is missing")
    old_path = _path(str(old_receipt.get("path", "")))
    old_manifest = chunk_probe._json(old_path)
    legacy_binding = manifest.get("legacy_source_bindings")
    _require(isinstance(legacy_binding, Mapping), "Prepared manifest has no legacy source binding")
    bound_request = legacy_request_path
    if bound_request is None:
        launch = legacy_binding.get("launch_request")
        if isinstance(launch, Mapping) and isinstance(launch.get("path"), str):
            bound_request = launch["path"]
    try:
        legacy = chunk_probe.verify_legacy_source_bindings(
            old_manifest,
            legacy_request_path=bound_request,
            require_original_worktree=require_original_worktree,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise ChunkMeasureError("Inherited legacy source binding verification failed") from error
    _require(dict(manifest.get("legacy_source_bindings", {})) == legacy,
             "Inherited legacy source binding differs from prepared manifest")
    return {"prepared": {"repository": expected.get("repository"), "git_commit": expected.get("git_commit"),
                          "files": prepared_files},
            "active": active, "overlap": overlap, "legacy": legacy}


def _load_legacy(manifest: Mapping[str, Any], paths: Mapping[str, Path]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from SpecEmbedding.utils.graphormer_chunk_probe import _load_legacy_payload

    inherited = manifest.get("inherited_legacy_probe")
    _require(isinstance(inherited, Mapping), "Prepared manifest has no inherited legacy payload")
    old_manifest = inherited.get("manifest")
    old_payload = inherited.get("prepared_inputs")
    _require(isinstance(old_manifest, Mapping) and isinstance(old_payload, Mapping),
             "Inherited legacy payload receipts are incomplete")
    _require(paths["old_manifest"] == _path(str(old_manifest.get("path", ""))),
             "Manifest old_manifest path differs from inherited payload")
    _require(paths["old_prepared_inputs"] == _path(str(old_payload.get("path", ""))),
             "Manifest old_prepared_inputs path differs from inherited payload")
    try:
        legacy, payload, receipts = _load_legacy_payload(paths["old_manifest"], paths["old_prepared_inputs"])
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        raise ChunkMeasureError("Cannot verify inherited legacy prepared payload") from error
    _require(receipts["manifest"] == dict(old_manifest), "Legacy manifest receipt changed")
    _require(receipts["prepared_inputs"] == dict(old_payload), "Legacy prepared payload receipt changed")
    return legacy, payload, receipts


def _execution(path: Path) -> tuple[GraphormerExecutionSettings, dict[str, Any]]:
    from SpecEmbedding.utils.graphormer_chunk_probe import EXECUTION_PRESET

    value = _json(path)
    _require(value == EXECUTION_PRESET, "Execution config differs from registered A33 chunk settings")
    try:
        settings = GraphormerExecutionSettings.from_dict(value)
    except (TypeError, ValueError) as error:
        raise ChunkMeasureError("Registered A33 execution settings are invalid") from error
    return settings, {"path": str(path), "sha256": sha256_file(path), "settings": settings.as_dict()}


def _digest(batch: Any) -> str:
    from SpecEmbedding.utils.graphormer_chunk_probe import _batch_digest

    return str(_batch_digest(batch))


def _candidate_summary(batch: CandidateAlignmentBatch, *, exact_128x16: bool = False) -> tuple[dict[str, Any], list[int]]:
    from SpecEmbedding.utils.graphormer_chunk_probe import candidate_batch_summary

    _require(isinstance(batch, CandidateAlignmentBatch), "Prepared candidate payload is malformed")
    try:
        summary = candidate_batch_summary(batch)
    except (OSError, RuntimeError, ValueError) as error:
        raise ChunkMeasureError("Prepared candidate batch summary is invalid") from error
    counts = [int(value) for value in (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()]
    _require(summary["logical_queries"] == TRAIN_BATCH_SIZE,
             "Candidate measurement batch must contain exactly 128 queries")
    _require(counts and min(counts) >= 1 and max(counts) <= NEGATIVE_COUNT,
             "Candidate batch must retain each natural negative count in 1..16")
    if exact_128x16:
        _require(summary["negative_graphs"] == TRAIN_BATCH_SIZE * NEGATIVE_COUNT and
                 min(counts) == max(counts) == NEGATIVE_COUNT,
                 "Canonical candidate batch is not the registered 128x16 payload")
    raw = batch.raw_query_indices
    _require(raw.device.type == "cpu" and raw.dtype == torch.long and raw.ndim == 1 and
             len(set(int(value) for value in raw.tolist())) == TRAIN_BATCH_SIZE,
             "Candidate raw query mapping is not 128 unique CPU int64 values")
    return summary, counts


def _case_input(name: str, batch: CandidateAlignmentBatch, report: Mapping[str, Any] | None,
                payload: Mapping[str, Any] | None, *, epoch: int,
                tail: Mapping[str, int] | None = None) -> dict[str, Any]:
    summary, counts = _candidate_summary(batch, exact_128x16=name == "canonical")
    digest = _digest(batch)
    result: dict[str, Any] = {
        "case": name, "candidate_epoch": epoch, "batch_sha256": digest,
        "batch_summary": summary,
        "negative_counts": {"minimum": min(counts), "maximum": max(counts),
                             "total": sum(counts), "natural_budget": NEGATIVE_COUNT},
        "logical_queries": TRAIN_BATCH_SIZE,
        "augmentation": "inherited production independent-row augmentation; no graph injection",
    }
    if report is not None:
        result["prepared_case"] = dict(report)
        _require(report.get("state") == "prepared_cpu_nonformal_diagnostic",
                 f"Prepared {name} case is not a CPU diagnostic")
        for flag in ("formal_result", "test_evaluated", "model_forward_performed", "gpu_used"):
            _require(report.get(flag) is False, f"Prepared {name} case must mark {flag} false")
        _require(report.get("batch_summary") == summary, f"Prepared {name} batch summary changed")
        if report.get("batch_sha256") is not None:
            _require(report["batch_sha256"] == digest, f"Prepared {name} batch fingerprint changed")
        for key, actual in (
            ("raw_query_indices", [int(v) for v in batch.raw_query_indices.tolist()]),
            ("candidate_indices", [int(v) for v in batch.candidate_indices.tolist()]),
            ("source_positions", [int(v) for v in batch.source_positions.tolist()]),
            ("negative_ptr", [int(v) for v in batch.negative_ptr.tolist()]),
        ):
            _require(key in report and list(report[key]) == actual, f"Prepared {name} {key} changed")
        sampler = report.get("sampler")
        if sampler is not None:
            _require(isinstance(sampler, Mapping) and int(sampler.get("dataset_epoch", -1)) == epoch,
                     f"Prepared {name} sampler epoch differs from measurement epoch")
    if payload is not None and payload.get("execution") is not None:
        result["payload_execution"] = payload["execution"]
    if tail is not None:
        candidates = [int(v) for v in batch.candidate_indices.tolist()]
        _require(tail["candidate_index"] in candidates, f"Registered {name} candidate was not naturally sampled")
        positions = report.get("tail_candidate_positions") if report is not None else None
        _require(isinstance(positions, list) and positions == [candidates.index(tail["candidate_index"])],
                 f"Prepared {name} tail candidate position changed")
        result["tail"] = dict(tail)
    return result


def _validate_cases(
    manifest: Mapping[str, Any], payload: Mapping[str, Any], paths: Mapping[str, Path],
    execution: GraphormerExecutionSettings,
) -> tuple[dict[str, CandidateAlignmentBatch], dict[str, Any]]:
    from SpecEmbedding.utils.graphormer_chunk_probe import batch_execution_plan, molecule_batch_execution_plan

    case_reports = manifest.get("cases")
    _require(isinstance(case_reports, Mapping), "Prepared manifest has no case reports")
    canonical = payload.get("candidate_batch")
    _require(isinstance(canonical, CandidateAlignmentBatch), "Inherited canonical candidate batch is malformed")
    canonical_summary, _ = _candidate_summary(canonical, exact_128x16=True)
    canonical_plan = manifest.get("canonical_inherited")
    _require(isinstance(canonical_plan, Mapping), "Canonical inherited plans are missing")
    canonical_candidate_plan = canonical_plan.get("candidate")
    _require(isinstance(canonical_candidate_plan, Mapping), "Canonical inherited candidate plan is missing")
    _require(canonical_candidate_plan.get("summary") == canonical_summary,
             "Canonical inherited candidate summary changed")
    _require(canonical_candidate_plan.get("payload_sha256") == _digest(canonical),
             "Canonical inherited candidate payload fingerprint changed")
    for key in ("candidate", "validation_eval", "validation_tail"):
        _require(isinstance(canonical_plan.get(key), Mapping), f"Canonical inherited plan misses {key}")
    _require(int(payload["eval_batch"].num_graphs) == 512 and int(payload["tail_batch"].num_graphs) == 512,
             "Canonical validation payload must contain two 512-graph batches")
    _require(canonical_candidate_plan.get("chunk_plan") == batch_execution_plan(canonical, execution),
             "Canonical candidate chunk plan changed")
    _require(canonical_plan["validation_eval"].get("summary") == {"graphs": 512}
             and canonical_plan["validation_tail"].get("summary") == {"graphs": 512},
             "Canonical validation plan summaries changed")
    _require(canonical_plan["validation_eval"].get("chunk_plan") ==
             molecule_batch_execution_plan(payload["eval_batch"], execution),
             "Canonical evaluation chunk plan changed")
    _require(canonical_plan["validation_tail"].get("chunk_plan") ==
             molecule_batch_execution_plan(payload["tail_batch"], execution),
             "Canonical tail-validation chunk plan changed")
    result_reports: dict[str, Any] = {
        "canonical": _case_input("canonical", canonical, None, None, epoch=1),
    }
    result_reports["canonical"]["chunk_plan"] = canonical_candidate_plan["chunk_plan"]
    result_reports["canonical"]["validation_input_plans"] = {
        "eval": canonical_plan["validation_eval"]["chunk_plan"],
        "tail": canonical_plan["validation_tail"]["chunk_plan"],
    }
    batches: dict[str, CandidateAlignmentBatch] = {"canonical": canonical}
    for name, expected in TAIL_CASES.items():
        report = case_reports.get(name)
        _require(isinstance(report, Mapping), f"Prepared manifest has no {name} case")
        receipt = report.get("payload")
        _require(isinstance(receipt, Mapping), f"Prepared {name} payload receipt is missing")
        cache: dict[str, dict[str, Any]] = {}
        _receipt(receipt, f"cases.{name}.payload", cache)
        payload_path = _path(str(receipt.get("path", "")))
        try:
            with payload_path.open("rb"):
                tail_payload = torch.load(payload_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as error:
            raise ChunkMeasureError(f"Cannot load prepared {name} payload") from error
        _require(isinstance(tail_payload, Mapping) and tail_payload.get("schema_version") == CHUNK_PROBE_SCHEMA_VERSION,
                 f"Prepared {name} payload schema is invalid")
        _require(tail_payload.get("state") == "prepared_cpu_nonformal_diagnostic" and
                 tail_payload.get("formal_checkpoint_reusable") is False,
                 f"Prepared {name} payload is not a non-formal CPU diagnostic")
        _require(tail_payload.get("execution") == manifest.get("execution"),
                 f"Prepared {name} execution settings changed")
        _require(tail_payload.get("relation_binding") == manifest.get("relation_binding"),
                 f"Prepared {name} relation binding changed")
        batch = tail_payload.get("batch")
        _require(isinstance(batch, CandidateAlignmentBatch), f"Prepared {name} batch is malformed")
        _require(report.get("chunk_plan") == batch_execution_plan(batch, execution),
                 f"Prepared {name} chunk plan changed")
        sampler = tail_payload.get("sampler")
        _require(isinstance(sampler, Mapping) and int(sampler.get("dataset_epoch", -1)) == expected["dataset_epoch"] and
                 int(sampler.get("target_raw_query_index", -1)) == expected["raw_query_index"],
                 f"Prepared {name} sampler binding is invalid")
        raw_values = sampler.get("raw_query_indices")
        raw_digest = hashlib.sha256(json.dumps(raw_values, separators=(",", ":")).encode()).hexdigest()
        _require(sampler.get("raw_query_indices_sha256") == raw_digest,
                 f"Prepared {name} sampler raw-query fingerprint is invalid")
        _require(report.get("tail_original_node_counts") == [expected["original_node_count"]] and
                 report.get("tail_actual_augmented_node_counts") == [expected["augmented_node_count"]],
                 f"Prepared {name} tail augmentation counts changed")
        batches[name] = batch
        result_reports[name] = _case_input(name, batch, report, tail_payload,
                                           epoch=expected["dataset_epoch"], tail=expected)
        _require(isinstance(report.get("chunk_plan"), Mapping), f"Prepared {name} chunk plan is missing")
    return batches, {"reports": result_reports, "canonical_summary": canonical_summary}


def _verify_sampler_context(
    batches: Mapping[str, CandidateAlignmentBatch], case_meta: Mapping[str, Any], context: Mapping[str, Any]
) -> None:
    """Recheck each tail batch against the production sampler and epoch."""

    dataset = context.get("candidate_dataset")
    candidates = context.get("candidates")
    if not isinstance(dataset, CandidateAlignDataset) or candidates is None:
        raise ChunkMeasureError("Candidate context lacks the production sampler/index for revalidation")
    raw_mapping = np.asarray(dataset.raw_query_indices, dtype=np.int64)
    _require(raw_mapping.ndim == 1 and len(raw_mapping) == FULL_TRAIN_QUERIES,
             "Candidate context raw-query mapping is not the complete train split")
    for name in ("tail391", "tail350"):
        report = case_meta["reports"][name]["prepared_case"]
        sampler = report.get("sampler")
        _require(isinstance(sampler, Mapping), f"Prepared {name} sampler receipt is missing")
        indices = [int(value) for value in sampler.get("dataset_indices", [])]
        batch = batches[name]
        raw_batch = [int(value) for value in batch.raw_query_indices.tolist()]
        _require(indices and raw_batch == [int(raw_mapping[index]) for index in indices],
                 f"Prepared {name} sampler query order changed")
        ptr = [int(value) for value in batch.negative_ptr.tolist()]
        expected_candidates: list[int] = []
        expected_positions: list[int] = []
        epoch = TAIL_CASES[name]["dataset_epoch"]
        for local, start, stop in zip(indices, ptr[:-1], ptr[1:], strict=True):
            sampled = candidates.sample(
                int(raw_mapping[local]), negative_count=NEGATIVE_COUNT,
                seed=int(dataset.seed), epoch=epoch,
            )
            expected_candidates.extend(int(value) for value in sampled.molecule_indices)
            expected_positions.extend(int(value) for value in sampled.source_positions)
            _require(0 < stop - start <= NEGATIVE_COUNT, f"Prepared {name} has an invalid natural negative count")
        _require([int(value) for value in batch.candidate_indices.tolist()] == expected_candidates and
                 [int(value) for value in batch.source_positions.tolist()] == expected_positions,
                 f"Prepared {name} differs from the production natural sampler")


def validate_prepared_manifest(
    manifest_path: str | Path, *, require_original_worktree: bool = True,
    verify_files: bool = True, legacy_request_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read and verify a prepared A33 manifest without model/GPU activity."""

    manifest_path = _path(manifest_path)
    manifest = _json(manifest_path)
    _require(manifest.get("schema_version") == CHUNK_PROBE_SCHEMA_VERSION,
             "Unsupported A33 chunk probe manifest schema")
    _require(manifest.get("state") in {"prepared", "prepared_cpu_nonformal_diagnostic"},
             "A33 chunk probe manifest is not prepared")
    for key in ("formal_result", "test_evaluated", "formal_checkpoint_reusable", "model_forward_performed", "gpu_used"):
        _require(manifest.get(key) is False, f"Prepared manifest must mark {key} false")
    runtime_root = _path(str(manifest.get("runtime_root", "")))
    _require(runtime_root == manifest_path.parent and not runtime_root.is_relative_to(Path("/home")),
             "Prepared A33 runtime root must be an external manifest directory")
    inputs = manifest.get("inputs")
    _require(isinstance(inputs, Mapping), "Prepared manifest has no input bindings")
    paths = _input_paths(inputs)
    if verify_files:
        cache: dict[str, dict[str, Any]] = {}
        _verify_receipts(inputs, "inputs", cache)
        _verify_receipts(manifest.get("tail_evidence"), "tail_evidence", cache)
        _verify_receipts(manifest.get("inherited_legacy_probe"), "inherited_legacy_probe", cache)
    source = _verify_source_bindings(
        manifest, paths, require_original_worktree=require_original_worktree,
        legacy_request_path=legacy_request_path,
    )
    legacy, inherited_payload, inherited_receipts = _load_legacy(manifest, paths)
    # This rechecks the old manifest's candidate/config/data bindings against
    # their declared sources; it also verifies the dataset manifest SHA.
    from SpecEmbedding.utils import graphormer_chunk_probe as chunk_probe
    try:
        old_inputs = chunk_probe._verify_legacy_input_paths(
            legacy, data_path=paths["data_path"], candidate_input=paths["candidate_training_input"],
            graphormer_config_path=paths["graphormer_config"], old_config_path=paths["old_probe_config"],
            candidate_metadata_path=paths["candidate_metadata"],
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise ChunkMeasureError("Inherited raw input binding verification failed") from error
    execution, execution_receipt = _execution(paths["execution_config"])
    _require(manifest.get("execution") == execution.as_dict(), "Prepared execution settings changed")
    tail_evidence = chunk_probe.verify_tail_evidence(
        paths["tail_receipt"], paths["tail_root_verification"], paths["candidate_metadata"],
        paths["node_ptr"], paths["training_graph_cache"],
    )
    _require(tail_evidence == manifest.get("tail_evidence"), "Tail evidence changed from prepared manifest")
    manifest_fulltrain_audit = _fulltrain_audit(manifest)
    legacy_fulltrain_audit = _fulltrain_audit(legacy)
    _require(manifest_fulltrain_audit == legacy_fulltrain_audit,
             "Prepared and inherited full-train audits differ")
    batches, case_meta = _validate_cases(manifest, inherited_payload, paths, execution)
    return {
        "manifest_path": manifest_path, "manifest": manifest,
        "manifest_receipt": file_receipt(manifest_path), "runtime_root": runtime_root,
        "inputs": dict(inputs), "paths": paths, "source_bindings": source,
        "legacy": legacy, "inherited_payload": inherited_payload,
        "inherited_receipts": inherited_receipts, "old_input_bindings": old_inputs,
        "execution": execution, "execution_receipt": execution_receipt,
        "tail_evidence": tail_evidence, "batches": batches, "case_meta": case_meta,
        "fulltrain_audit": manifest_fulltrain_audit,
    }


def verify_prepared_manifest(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return validate_prepared_manifest(*args, **kwargs)


def _default_context(verified: Mapping[str, Any]) -> Mapping[str, Any]:
    from SpecEmbedding.utils.graphormer_chunk_probe import build_candidate_context

    legacy = verified["legacy"]
    paths = verified["paths"]
    try:
        result = build_candidate_context(
            data_path=paths["data_path"], candidate_input=paths["candidate_training_input"],
            legacy=legacy, relation_cache_bytes=int(legacy["relation_cache_bytes"]),
            base_graph_cache_size=int(legacy["base_graph_cache_size"]),
        )
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        raise ChunkMeasureError(f"candidate context builder failed: {error}") from error
    _require(isinstance(result, Mapping), "Candidate context builder returned a non-mapping")
    return result


def _default_trainers(models: tuple[Any, Any], context: Mapping[str, Any], device: torch.device,
                      runtime_root: Path, case: str) -> tuple[Any, Any]:
    dataset = context.get("candidate_dataset")
    _require(isinstance(dataset, CandidateAlignDataset), "Candidate context has no verified full-query dataset")
    from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
    trainers = []
    for name, model in zip(("a12", "a33"), models, strict=True):
        loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=False, drop_last=False,
                            num_workers=0, collate_fn=candidate_align_collate_fn)
        trainers.append(CandidateTrainerAlign(
            model, loader, [], device, save_dir=str(runtime_root / f"measure_{case}_{name}"),
            record_resources=False, candidate_loss_weight=2.0,
        ))
    return trainers[0], trainers[1]


def _default_replay() -> Callable[..., Any]:
    try:
        from SpecEmbedding.utils.graphormer_cuda_replay import run_synthetic_graphormer_replay
    except ImportError as error:
        raise ChunkMeasureError("Synthetic Graphormer replay hook is unavailable") from error
    return run_synthetic_graphormer_replay


def _run_replay(function: Callable[..., Any], *, device: torch.device) -> dict[str, Any]:
    """Run the dedicated small Graphormer replay before any real case."""

    try:
        result = function(device=device, seed=REPLAY_SEED)
    except Exception as error:
        report = getattr(error, "report", None)
        wrapped = ChunkMeasureError(f"Synthetic Graphormer replay failed: {error}")
        if isinstance(report, Mapping):
            wrapped.report = dict(report)
        raise wrapped from error
    if not isinstance(result, Mapping):
        raise ChunkMeasureError("Synthetic Graphormer replay did not return a mapping")
    if result.get("state") != "complete":
        wrapped = ChunkMeasureError("Synthetic Graphormer replay did not complete")
        wrapped.report = dict(result)
        raise wrapped
    checks = result.get("checks")
    if not isinstance(checks, Mapping):
        wrapped = ChunkMeasureError("Synthetic replay did not return checks")
        wrapped.report = dict(result)
        raise wrapped
    if not checks or not all(value is True for value in checks.values()):
        wrapped = ChunkMeasureError("Synthetic replay checks are incomplete or failed")
        wrapped.report = dict(result)
        raise wrapped
    for key in ("same_chunk_layout", "outputs", "loss", "gradients", "rng_before",
                "rng_after_forward", "rng_after_backward"):
        if key not in checks or checks[key] is not True:
            wrapped = ChunkMeasureError(f"Synthetic replay check failed: {key}")
            wrapped.report = dict(result)
            raise wrapped
    rng = result.get("rng")
    if not isinstance(rng, Mapping) or rng.get("cuda_state_compared") is not True:
        wrapped = ChunkMeasureError("Synthetic replay did not compare CUDA RNG state")
        wrapped.report = dict(result)
        raise wrapped
    synthetic = result.get("synthetic")
    if not isinstance(synthetic, Mapping) or synthetic.get("target_device_rng_check") is not True:
        wrapped = ChunkMeasureError("Synthetic replay did not pass target-device RNG check")
        wrapped.report = dict(result)
        raise wrapped
    return dict(result)


def _invoke_measurement(function: Callable[..., Any], *, models: tuple[Any, Any], trainers: tuple[Any, Any],
                         candidate_batch: CandidateAlignmentBatch, eval_batch: Any, tail_batch: Any,
                         device: torch.device, execution: GraphormerExecutionSettings,
                         candidate_epoch: int, seed: int, lr: float, weight_decay: float,
                         warmup_steps: int, measure_steps: int, include_validation: bool) -> dict[str, Any]:
    values = {
        "a12": models[0], "a33": models[1], "trainer_a12": trainers[0], "trainer_a33": trainers[1],
        "candidate_batch": candidate_batch, "eval_batch": eval_batch, "tail_batch": tail_batch,
        "device": device, "lr": lr, "weight_decay": weight_decay, "warmup_steps": warmup_steps,
        "measure_steps": measure_steps, "seed": seed, "candidate_epoch": candidate_epoch,
        "execution": execution, "include_validation": include_validation,
    }
    try:
        result = function(**values)
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        report = getattr(error, "report", None)
        if isinstance(report, Mapping):
            return {"state": "failed", "failure": str(error), "failure_report": dict(report)}
        raise ChunkMeasureError(f"run_cuda_measurement failed: {error}") from error
    _require(isinstance(result, Mapping), "run_cuda_measurement returned a non-mapping")
    return dict(result)


def _phase_cost(aggregate: Mapping[str, Any], phase: str, expected_steps: int) -> dict[str, Any]:
    _require(aggregate.get("state") == "complete", f"CUDA {phase} phase is incomplete")
    rows = [row for row in aggregate.get("steps", [])
            if isinstance(row, Mapping) and row.get("state") == "complete"]
    _require(len(rows) == expected_steps, f"CUDA {phase} phase has {len(rows)} complete steps; expected {expected_steps}")
    def mean(name: str) -> float:
        values = [float(row[name]) for row in rows if name in row]
        _require(len(values) == len(rows) and all(math.isfinite(v) and v >= 0 for v in values),
                 f"CUDA variant has invalid {name}")
        return float(np.mean(values))
    def maximum(name: str) -> int:
        values = [int(row[name]) for row in rows if name in row]
        _require(len(values) == len(rows) and all(v >= 0 for v in values), f"CUDA variant has invalid {name}")
        return max(values)
    return {"steps": len(rows), "mean_compute_seconds": mean("compute_seconds"),
            "mean_transfer_seconds": mean("transfer_seconds"), "mean_audit_seconds": mean("audit_seconds"),
            "peak_allocated_bytes": maximum("cuda_peak_allocated_bytes"),
            "peak_reserved_bytes": maximum("cuda_peak_reserved_bytes")}


def _variant_cost(variant: Mapping[str, Any]) -> dict[str, Any]:
    expected = {"cold": 1, "warmup_reset": 1, "reset_step_steady": 2}
    phases: dict[str, Any] = {}
    for phase, count in expected.items():
        aggregate = variant.get(phase)
        _require(isinstance(aggregate, Mapping), f"CUDA variant misses {phase} phase")
        phases[phase] = _phase_cost(aggregate, phase, count)
    return {
        "steps": int(sum(value["steps"] for value in phases.values())),
        "phases": phases,
        # Timing gates use reset_step_steady only.  Memory reports the maximum
        # over all three phases because cold allocation is also a resource risk.
        "mean_compute_seconds": phases["reset_step_steady"]["mean_compute_seconds"],
        "mean_transfer_seconds": phases["reset_step_steady"]["mean_transfer_seconds"],
        "mean_audit_seconds": phases["reset_step_steady"]["mean_audit_seconds"],
        "peak_allocated_bytes": max(value["peak_allocated_bytes"] for value in phases.values()),
        "peak_reserved_bytes": max(value["peak_reserved_bytes"] for value in phases.values()),
    }


def _cost(result: Mapping[str, Any]) -> dict[str, Any]:
    variants = result.get("variants")
    _require(isinstance(variants, Mapping) and isinstance(variants.get("a12"), Mapping)
             and isinstance(variants.get("a33"), Mapping), "CUDA result misses A12/A33 variants")
    a12, a33 = _variant_cost(variants["a12"]), _variant_cost(variants["a33"])
    def ratio(left: float | int, right: float | int) -> float | None:
        return None if float(right) == 0 else float(left) / float(right)
    timing = ratio(a33["mean_compute_seconds"], a12["mean_compute_seconds"])
    return {"a12": a12, "a33": a33,
            "cost_ratio": {"mean_compute_seconds": timing,
                            "peak_allocated_bytes": ratio(a33["peak_allocated_bytes"], a12["peak_allocated_bytes"]),
                            "peak_reserved_bytes": ratio(a33["peak_reserved_bytes"], a12["peak_reserved_bytes"])},
            "cost_gate": {"metric": "mean_compute_seconds_per_reset_step", "threshold_ratio": MAX_STEP_COST_RATIO,
                          "observed_ratio": timing, "passed": timing is not None and timing <= MAX_STEP_COST_RATIO,
                          "status": "pass" if timing is not None and timing <= MAX_STEP_COST_RATIO else "review_required",
                          "automatic_formal_training": False}}


def _measurement_cost(result: Mapping[str, Any]) -> dict[str, Any]:
    """Descriptive alias kept for small callers and tests."""

    return _cost(result)


def _summary_and_counts(batch: CandidateAlignmentBatch) -> tuple[dict[str, Any], list[int]]:
    """Return the natural negative summary used by the measurement adapter."""

    return _candidate_summary(batch)


def _fulltrain_audit(document: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the compact full-train audit without recomputing the dataset."""

    value = document.get("fulltrain_audit") if isinstance(document, Mapping) else None
    _require(isinstance(value, Mapping), "Prepared manifest has no full-train audit")
    _require(value.get("formal_fulltrain") is True, "Full-train audit is not formal_fulltrain")
    _require(isinstance(value.get("dataset_manifest_sha256"), str)
             and len(value["dataset_manifest_sha256"]) == 64,
             "Full-train audit has no dataset manifest fingerprint")
    expected = value.get("expected_counts")
    if expected is not None:
        _require(expected == {"train": 194119, "val": 19429, "test": 17556},
                 "Full-train audit counts are not MassSpecGym v1.5")
    else:
        counts = value.get("expected_epoch_counts")
        _require(isinstance(counts, Mapping) and int(counts.get("train", -1)) == FULL_TRAIN_QUERIES
                 and int(counts.get("val", -1)) == 19_423,
                 "Full-train audit has unexpected tokenized split counts")
    return dict(value)


def _memory(device: torch.device) -> dict[str, Any]:
    try:
        free, total = torch.cuda.mem_get_info(device)
    except (AttributeError, RuntimeError, TypeError) as error:
        raise ChunkMeasureError(f"Cannot read CUDA memory for {device}") from error
    free_mib = float(free) / (1024 * 1024)
    return {"free_bytes": int(free), "total_bytes": int(total), "free_mib": free_mib,
            "total_mib": float(total) / (1024 * 1024), "minimum_free_mib": MIN_FREE_MIB,
            "admission_passed": free_mib >= MIN_FREE_MIB,
            "source": "single snapshot; GPU admission and monitoring belong to launcher"}


def _validate_result(result: Mapping[str, Any], name: str, include_validation: bool) -> None:
    logical = result.get("logical_batch")
    _require(isinstance(logical, Mapping) and int(logical.get("logical_queries", -1)) == TRAIN_BATCH_SIZE,
             f"{name} measurement changed the 128-query batch")
    _require(int(logical.get("negative_graphs", -1)) <= TRAIN_BATCH_SIZE * NEGATIVE_COUNT,
             f"{name} measurement exceeded natural negative budget")
    if include_validation:
        molecule = result.get("independent_molecule_encoding")
        _require(isinstance(molecule, Mapping) and all(isinstance(molecule.get(key), Mapping)
                 and molecule[key].get("state") == "complete" for key in ("a12", "a33")),
                 "Canonical validation measurement is incomplete")


def _measurement_source_receipts(entry_path: str | Path | None) -> dict[str, Any]:
    """Freeze every measurement implementation input before CUDA starts."""

    root = Path(__file__).resolve().parents[2]
    paths = {
        "chunk_measure_module": Path(__file__).resolve(),
        "graphormer_probe": root / "SpecEmbedding/utils/graphormer_probe.py",
        "graphormer_cuda_replay": root / "SpecEmbedding/utils/graphormer_cuda_replay.py",
        "storage_wrapper": root / "run_with_storage.py",
    }
    if entry_path is None:
        paths["measurement_entry"] = root / "measure_graphormer_chunks.py"
    else:
        paths["measurement_entry"] = _path(entry_path)
    return {name: file_receipt(path) for name, path in paths.items()}


def measure_chunk_probe(
    *,
    manifest_path: str | Path,
    device: str | torch.device,
    output_root: str | Path,
    context_builder: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    trainer_builder: Callable[..., tuple[Any, Any]] | None = None,
    model_builder: Callable[..., tuple[Any, Any, Mapping[str, Any]]] | None = None,
    replay_runner: Callable[..., Any] | None = None,
    measurement_runner: Callable[..., Any] | None = None,
    source_entry_path: str | Path | None = None,
    legacy_request_path: str | Path | None = None,
    require_original_worktree: bool = True,
    warmup_steps: int = WARMUP_STEPS,
    measure_steps: int = MEASURE_STEPS,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    seed: int = MEASUREMENT_SEED,
    construction_seed: int = CONSTRUCTION_SEED,
) -> dict[str, Any]:
    """Measure canonical, tail391, and tail350 prepared batches once each."""

    started = time.time()
    manifest_path = _path(manifest_path)
    verified: dict[str, Any] | None = None
    replay_report: Mapping[str, Any] | None = None
    measurements: dict[str, Any] = {}
    stage, active_case = "load_manifest", None
    failure_path: Path | None = None
    source_before: dict[str, Any] | None = None
    measurement_root: Path | None = None
    try:
        measurement_root = _path(output_root)
        _require(measurement_root != manifest_path.parent,
                 "Measurement output_root must be separate from prepared runtime_root")
        _require(not measurement_root.is_relative_to(Path("/home")),
                 "Measurement output_root must be on external storage")
        _require(not measurement_root.exists() and not measurement_root.is_symlink(),
                 f"Refusing existing measurement output_root: {measurement_root}")
        measurement_root.mkdir(parents=True, exist_ok=False)
        failure_path = measurement_root / RESOURCE_FAILURE_NAME
        report_path = measurement_root / RESOURCE_REPORT_NAME
        _require(not report_path.exists() and not report_path.is_symlink(),
                 f"Refusing existing report: {report_path}")
        _require(not failure_path.exists() and not failure_path.is_symlink(),
                 f"Refusing existing failure: {failure_path}")
        verified = validate_prepared_manifest(
            manifest_path, require_original_worktree=require_original_worktree,
            legacy_request_path=legacy_request_path,
        )
        runtime_root = verified["runtime_root"]
        _require(measurement_root != runtime_root,
                 "Measurement output_root must be separate from prepared runtime_root")
        _require(type(warmup_steps) is int and warmup_steps == WARMUP_STEPS, "A33 requires exactly one warmup step")
        _require(type(measure_steps) is int and measure_steps == MEASURE_STEPS, "A33 requires exactly two measured steps")
        _require(type(seed) is int and seed == MEASUREMENT_SEED, "A33 measurement seed is fixed at 42")
        _require(type(lr) is float and lr == DEFAULT_LR, "A33 measurement learning rate is fixed at 1e-4")
        _require(type(weight_decay) is float and weight_decay == DEFAULT_WEIGHT_DECAY,
                 "A33 measurement weight decay is fixed at 1e-4")
        _require(type(construction_seed) is int and construction_seed == CONSTRUCTION_SEED,
                 "A33 construction seed is fixed at 42")
        from SpecEmbedding.utils.graphormer_probe import build_probe_models, require_strict_cuda, run_cuda_measurement
        model_builder = build_probe_models if model_builder is None else model_builder
        measurement_runner = run_cuda_measurement if measurement_runner is None else measurement_runner
        replay_runner = _default_replay() if replay_runner is None else replay_runner
        source_before = _measurement_source_receipts(source_entry_path)
        try:
            checked = require_strict_cuda(device)
        except (OSError, RuntimeError, ValueError) as error:
            raise ChunkMeasureError(f"Strict CUDA device check failed: {error}") from error
        _require(isinstance(checked, torch.device) and checked.type == "cuda" and checked.index is not None,
                 "Measurement requires explicit cuda:N")
        device_obj = checked
        memory_before = _memory(device_obj)
        legacy, execution = verified["legacy"], verified["execution"]
        graph_config = _json(verified["paths"]["graphormer_config"])

        stage = "synthetic_replay"
        replay_report = _run_replay(
            replay_runner, device=device_obj,
        )
        stage = "candidate_context"
        context = (context_builder or _default_context)(verified)
        _require(isinstance(context, Mapping), "Candidate context is not a mapping")
        manifest_document = verified["manifest"]
        for key in ("fulltrain_audit", "relation_binding", "candidate_settings"):
            _require(key in manifest_document, f"Prepared manifest has no {key}")
            _require(context.get(key) == manifest_document[key],
                     f"Fresh candidate context {key} differs from prepared manifest")
        _verify_sampler_context(verified["batches"], verified["case_meta"], context)
        stage = "build_models"
        built = model_builder(
            legacy["parent_model_config"], graph_config,
            construction_seed=construction_seed, graphormer_execution=execution,
        )
        _require(isinstance(built, tuple) and len(built) == 3, "build_probe_models returned an invalid tuple")
        a12, a33, build_report = built
        case_build = build_report
        _require(isinstance(build_report, Mapping), "build_probe_models returned no construction report")

        stage = "measure_cases"
        memory_cases_before = _memory(device_obj)
        previous_trainers: tuple[Any, Any] | None = None
        trainers: tuple[Any, Any] | None = None
        for name in CASE_NAMES:
            active_case = name
            if name != "canonical":
                # Release the previous case's trainer/model graph before
                # constructing the next identical initialization.
                del trainers, previous_trainers, built, case_build, a12, a33
                gc.collect()
                torch.cuda.empty_cache()
                built = model_builder(
                    legacy["parent_model_config"], graph_config,
                    construction_seed=construction_seed, graphormer_execution=execution,
                )
                _require(isinstance(built, tuple) and len(built) == 3, "Per-case model construction returned invalid tuple")
                a12, a33, case_build = built
                _require(isinstance(case_build, Mapping), "Per-case model construction returned no report")
                _require(case_build == build_report,
                         f"{name} initialization differs from canonical")
            if trainer_builder is None:
                trainers = _default_trainers((a12, a33), context, device_obj, measurement_root, name)
            else:
                try:
                    trainers = trainer_builder(
                        models=(a12, a33), context=context, device=device_obj,
                        runtime_root=measurement_root, case=name,
                    )
                except (OSError, RuntimeError, ValueError, TypeError) as error:
                    raise ChunkMeasureError(f"trainer builder failed: {error}") from error
            _require(isinstance(trainers, tuple) and len(trainers) == 2, "Trainer builder returned invalid tuple")
            previous_trainers = trainers
            include_validation = name == "canonical"
            inherited_payload = verified["inherited_payload"]
            measurement = _invoke_measurement(
                measurement_runner, models=(a12, a33), trainers=trainers,
                candidate_batch=verified["batches"][name],
                eval_batch=inherited_payload["eval_batch"] if include_validation else None,
                tail_batch=inherited_payload["tail_batch"] if include_validation else None,
                device=device_obj, execution=execution,
                candidate_epoch=1 if name == "canonical" else TAIL_CASES[name]["dataset_epoch"],
                seed=seed, lr=lr, weight_decay=weight_decay,
                warmup_steps=warmup_steps, measure_steps=measure_steps,
                include_validation=include_validation,
            )
            case_result = {"candidate_epoch": 1 if name == "canonical" else TAIL_CASES[name]["dataset_epoch"],
                           "include_validation": include_validation,
                           "input": verified["case_meta"]["reports"][name],
                           "measurement": measurement,
                           "validation_protocol": (
                               "one 512-molecule batch plus the 512-molecule batch containing the 309-node tail"
                               if include_validation else "omitted for tail case; candidate training step only")}
            measurements[name] = case_result
            # Keep the complete terminal runner payload, including OOM peak
            # memory and already completed phases, before stopping at the first
            # failed case.  The outer failure receipt then preserves it.
            if measurement.get("state") != "complete":
                raise ChunkMeasureError(f"{name} CUDA measurement failed: {measurement.get('state')}")
            _validate_result(measurement, name, include_validation)
            case_result["cost"] = _cost(measurement)
        stage = "final_input_recheck"
        final = validate_prepared_manifest(
            manifest_path, require_original_worktree=require_original_worktree,
            legacy_request_path=legacy_request_path,
        )
        _require(final["manifest_receipt"] == verified["manifest_receipt"], "Prepared manifest changed during measurement")
        memory_after = _memory(device_obj)
        source_after = _measurement_source_receipts(source_entry_path)
        _require(source_before == source_after, "Measurement source changed during CUDA execution")
        source = {**dict(verified["source_bindings"]), "measurement": source_before}
        resource_limits = {
            "gpu_admission": memory_before, "minimum_free_mib": MIN_FREE_MIB,
            "measured_before_cases": memory_cases_before, "measured_after_cases": memory_after,
            "cost_gate": {"threshold": MAX_STEP_COST_RATIO,
                           "cases": {name: measurements[name]["cost"]["cost_gate"] for name in CASE_NAMES},
                           "automatic_action": "report only; no formal training dispatch or retry"},
        }
        report = {
            "schema_version": CHUNK_MEASURE_SCHEMA_VERSION, "state": "complete",
            "formal_result": False, "test_evaluated": False, "formal_checkpoint_reusable": False,
            "model_forward_performed": True, "gpu_used": True,
            "manifest_path": str(manifest_path), "manifest_sha256": verified["manifest_receipt"]["sha256"],
            "runtime_root": str(runtime_root), "output_root": str(measurement_root), "device": str(device_obj),
            "execution": execution.as_dict(), "construction": dict(build_report),
            "synthetic_replay": dict(replay_report), "source_bindings": source,
            "inputs": verified["manifest"].get("inputs"), "fulltrain_audit": verified["manifest"].get("fulltrain_audit"),
            "protocol": verified["manifest"].get("protocol"),
            "candidate_settings": verified["manifest"].get("candidate_settings"),
            "relation_settings": verified["manifest"].get("relation_settings"), "cases": measurements,
            "resource_limits": resource_limits,
            "optimizer_state_policy": "cold=1, warmup_reset=1, reset_step_steady=2; each step restores initial parameters and creates a new AdamW optimizer; not continuous optimizer-state or training-throughput measurement",
            "limitations": [
                "Resource measurement only; no formal training, metric selection, test evaluation, or checkpoint.",
                "A12 remains dense and A33 is chunked on the same prepared candidate batch.",
                "Tail cases preserve natural sampler output and pass candidate_epoch 9 and 1.",
                "Synthetic replay checks same-chunk dropout output/loss/gradient/CUDA-RNG behavior only.",
                "Timing excludes CPU data loading and is not an end-to-end deployment latency claim.",
            ],
            "created_unix": started,
        }
        write_json_new(report_path, report)
        return report
    except Exception as error:
        error_report = getattr(error, "report", None)
        if replay_report is None and isinstance(error_report, Mapping):
            replay_report = dict(error_report)
        if verified is not None and failure_path is None:
            raise ChunkMeasureError(
                "A33 measurement failed without an independent output_root failure receipt"
            ) from error
        if failure_path is not None and not failure_path.exists() and not failure_path.is_symlink():
            failure = {
                "schema_version": CHUNK_MEASURE_SCHEMA_VERSION, "state": "measure_failed",
                "formal_result": False, "test_evaluated": False, "formal_checkpoint_reusable": False,
                "model_forward_performed": stage in {"synthetic_replay", "candidate_context", "measure_cases", "final_input_recheck"},
                "gpu_used": stage != "load_manifest", "manifest_path": str(manifest_path),
                "manifest_sha256": None if verified is None else verified["manifest_receipt"].get("sha256"),
                "runtime_root": None if verified is None else str(verified["runtime_root"]),
                "output_root": None if measurement_root is None else str(measurement_root),
                "source_bindings": source_before,
                "stage": stage, "case": active_case, "active_case": active_case,
                "error_type": type(error).__name__, "error": str(error),
                "failure_report": None if not isinstance(error_report, Mapping) else dict(error_report),
                "synthetic_replay": None if replay_report is None else dict(replay_report),
                "completed_cases": sorted(
                    name for name, case in measurements.items()
                    if isinstance(case, Mapping)
                    and isinstance(case.get("measurement"), Mapping)
                    and case["measurement"].get("state") == "complete"
                ),
                "partial_measurements": measurements, "created_unix": started,
            }
            try:
                write_json_new(failure_path, failure)
            except Exception:
                pass
        if isinstance(error, ChunkMeasureError):
            raise
        raise ChunkMeasureError(f"A33 chunk measurement failed at {stage}: {error}") from error


__all__ = [
    "CASE_NAMES", "CHUNK_MEASURE_SCHEMA_VERSION", "CHUNK_PROBE_SCHEMA_VERSION", "ChunkMeasureError",
    "DEFAULT_LR", "DEFAULT_WEIGHT_DECAY", "FULL_TRAIN_QUERIES", "MAX_STEP_COST_RATIO", "MEASURE_STEPS",
    "MIN_FREE_MIB", "NEGATIVE_COUNT", "REPORT_SCHEMA_VERSION", "RESOURCE_FAILURE_NAME", "RESOURCE_REPORT_NAME",
    "TAIL_CASES", "TRAIN_BATCH_SIZE", "WARMUP_STEPS", "MEASUREMENT_SEED", "REPLAY_SEED",
    "file_receipt", "measure_chunk_probe", "sha256_file",
    "validate_prepared_manifest", "verify_prepared_manifest", "write_json_new",
]
