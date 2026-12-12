"""Compare official MassSpecGym pools with an indexed precursor-mass library.

This first-phase comparison audits candidate availability only. It does not
load a model, score candidates, or change either arm's candidate identities.
All paths, hashes, protocol values, validation counts, and library columns must
be supplied explicitly; source files are streamed through SHA-256 before use.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
import uuid
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Dict, Mapping, Optional, Sequence, Tuple

from SpecEmbedding.utils.structure_library_candidates import (
    IDENTITY_POLICY as LIBRARY_IDENTITY_POLICY,
    MassWindow,
    StructureLibraryIndex,
    TargetAudit,
    build_structure_library_index,
)
from SpecEmbedding.utils.structure_library_validation import (
    IDENTITY_POLICY as OFFICIAL_IDENTITY_POLICY,
    OfficialCandidatePool,
    ValidationBinding,
    iter_official_validation_candidate_pools,
    load_validation_bindings,
)

MIB = 1024 * 1024
HASH_CHUNK_BYTES = 4 * MIB
_HANDLE_STAT_FIELDS = ("device", "inode", "size_bytes", "mtime_ns")
REQUIRED_ADDUCT_TRANSFORMS: Mapping[str, Tuple[float, float]] = {
    "[M+H]+": (1.0, -1.007276),
    "[M+Na]+": (1.0, -22.989218),
}
QUERY_FIELDS = (
    "validation_index",
    "source_data_row",
    "query_id",
    "target_smiles",
    "target_identity_2d",
    "precursor_mz",
    "adduct",
    "neutral_mass",
    "neutral_mass_status",
    "official_source_key",
    "official_pool_status",
    "official_failed_stage",
    "official_original_slot_count",
    "official_eligible_distinct_i14_count",
    "official_target_in_pool",
    "official_target_candidate_positions",
    "library_target_identity_2d",
    "library_target_present_count",
    "library_target_eligible_count",
    "library_target_present",
    "library_target_eligible",
    "target_structure_eligible",
    "library_target_in_window_count",
    "library_target_in_window",
    "library_distinct_i14_count",
    "library_target_candidate_position",
    "library_target_candidate_source_row",
    "shared_candidate_identity_count",
    "library_status",
    "library_failed_stage",
    "library_crosscheck_status",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stat_signature(path: Path) -> Dict[str, int]:
    info = path.stat()
    return {
        "device": int(info.st_dev),
        "inode": int(info.st_ino),
        "size_bytes": int(info.st_size),
        "mtime_ns": int(info.st_mtime_ns),
        "ctime_ns": int(info.st_ctime_ns),
    }


def _validate_sha256(value: str, label: str) -> str:
    normalized = value.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", normalized):
        raise ValueError(f"{label} must be a 64-character SHA-256 hex digest")
    return normalized


def _hash_input(path_value: str, expected_digest: str, label: str) -> Tuple[Path, Dict[str, Any]]:
    path = Path(path_value).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"{label} is not a regular file: {path}")
    before = _stat_signature(path)
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        opened_info = os.fstat(handle.fileno())
        opened = {
            "device": int(opened_info.st_dev),
            "inode": int(opened_info.st_ino),
            "size_bytes": int(opened_info.st_size),
            "mtime_ns": int(opened_info.st_mtime_ns),
        }
        if any(opened[key] != before[key] for key in _HANDLE_STAT_FIELDS):
            raise RuntimeError(f"{label} changed before hashing began")
        while True:
            block = handle.read(HASH_CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
            byte_count += len(block)
        after_handle = os.fstat(handle.fileno())
        after_handle_sig = {
            "device": int(after_handle.st_dev),
            "inode": int(after_handle.st_ino),
            "size_bytes": int(after_handle.st_size),
            "mtime_ns": int(after_handle.st_mtime_ns),
            "ctime_ns": int(after_handle.st_ctime_ns),
        }
    after_path = _stat_signature(path)
    handle_changed = any(
        after_handle_sig[key] != before[key]
        for key in _HANDLE_STAT_FIELDS
    )
    if handle_changed or before != after_path or byte_count != before["size_bytes"]:
        raise RuntimeError(
            f"{label} changed while its digest was being verified "
            f"(before={before}, handle_after={after_handle_sig}, path_after={after_path}, "
            f"bytes_read={byte_count})"
        )
    actual = digest.hexdigest()
    if actual != expected_digest:
        raise ValueError(
            f"SHA-256 mismatch for {label}: expected {expected_digest}, got {actual}"
        )
    return path, {
        "path": str(path),
        "sha256": actual,
        "expected_sha256": expected_digest,
        "size_bytes": byte_count,
        "stat_before": before,
    }


def _verify_sources_unchanged(sources: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    after: Dict[str, Dict[str, int]] = {}
    for label, record in sources.items():
        path = Path(str(record["path"]))
        current = _stat_signature(path)
        if current != record["stat_before"]:
            raise RuntimeError(f"{label} stat changed during coverage comparison")
        after[label] = current
    return after


def _parse_adduct_transform(value: str) -> Tuple[str, Tuple[float, float]]:
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "adduct transform must be LABEL,SCALE,OFFSET (for example '[M+H]+,1,-1.007276')"
        )
    label = parts[0].strip()
    try:
        scale, offset = float(parts[1]), float(parts[2])
    except ValueError as error:
        raise argparse.ArgumentTypeError("adduct scale and offset must be numeric") from error
    if not label or not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset):
        raise argparse.ArgumentTypeError("adduct label/scale/offset is invalid")
    return label, (scale, offset)


def _adduct_map(items: Sequence[Tuple[str, Tuple[float, float]]]) -> Dict[str, Tuple[float, float]]:
    result: Dict[str, Tuple[float, float]] = {}
    for label, transform in items:
        if label in result:
            raise ValueError(f"Duplicate adduct transform: {label}")
        result[label] = transform
    for label, pinned in REQUIRED_ADDUCT_TRANSFORMS.items():
        supplied = result.get(label)
        if supplied is None or not all(
            math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
            for left, right in zip(supplied, pinned, strict=True)
        ):
            raise ValueError(f"Explicit transform for {label} must equal {pinned}")
    return result


def _parse_exclusions(value: str) -> Tuple[int, ...]:
    stripped = value.strip().lower()
    if stripped in {"none", "no", "-"}:
        return ()
    try:
        indices = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise ValueError("exclusions must be `none` or comma-separated zero-based validation indices") from error
    if not indices or any(index < 0 for index in indices) or len(set(indices)) != len(indices):
        raise ValueError("exclusions must be unique nonnegative validation indices")
    return tuple(sorted(indices))


def _new_run_directory(output_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / f"structure_library_coverage_{stamp}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:8]}")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _hash_output(path: Path) -> Dict[str, Any]:
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(HASH_CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
            byte_count += len(block)
    return {"path": path.name, "size_bytes": byte_count, "sha256": digest.hexdigest()}


def _pool_failure_stage(pool: OfficialCandidatePool) -> str:
    return {
        "target_covered": "none",
        "missing_source_key": "official_source_key",
        "empty_source_list": "official_candidate_pool_empty",
        "target_not_in_source_list": "official_target_identity_absent",
    }[pool.status]


def _official_pool_record(pool: OfficialCandidatePool) -> Tuple[Dict[str, Any], set[str]]:
    eligible_i14 = {
        candidate.identity_2d
        for candidate in pool.candidates
        if candidate.graph_eligible and candidate.identity_2d is not None
    }
    record = {
        "canonical_source_key": pool.canonical_source_key,
        "source_key": pool.source_key,
        "query_ids": [binding.query_id for binding in pool.validation_bindings],
        "pool_status": pool.status,
        "original_slot_count": len(pool.candidates),
        "eligible_distinct_i14_count": len(eligible_i14),
        "target_candidate_positions": list(pool.target_candidate_positions),
        "candidates": [
            {
                "source_position": candidate.source_position,
                "smiles": candidate.smiles,
                "identity_2d": candidate.identity_2d,
                "graph_eligible": candidate.graph_eligible,
                "identity_retry": candidate.identity_retry,
            }
            for candidate in pool.candidates
        ],
    }
    return record, eligible_i14


def _read_official_identities(handle: BinaryIO, offset: int) -> set[str]:
    handle.seek(offset)
    raw_line = handle.readline()
    if not raw_line:
        raise RuntimeError("Official pool JSONL offset did not identify a record")
    record = json.loads(raw_line)
    return {
        str(candidate["identity_2d"])
        for candidate in record["candidates"]
        if candidate["graph_eligible"] and candidate["identity_2d"] is not None
    }


def _library_status(
    coverage: Any,
    has_window: bool,
    *,
    in_window: Optional[bool] = None,
    coverage_scope: str = "full_library_identity",
) -> Tuple[str, str]:
    if not has_window:
        return "unknown_no_mass_window", "neutral_mass_conversion"
    observed_in_window = coverage.in_window if in_window is None else in_window
    if observed_in_window:
        return "target_in_window", "none"
    if coverage_scope == "verified_candidate_windows":
        if coverage.library_present_count == 0:
            return "not_in_window_library_presence_unknown", "library_presence_unknown"
        if coverage.library_eligible_count == 0:
            return "not_in_window_library_eligibility_unknown", "structure_eligibility_unknown"
        return "target_outside_window", "mass_window"
    if not coverage.present:
        return "target_not_in_library", "library_presence"
    if not coverage.eligible:
        return "target_library_identity_ineligible", "structure_eligibility"
    return "target_outside_window", "mass_window"


def _tri(value: Optional[bool]) -> str:
    return "unknown" if value is None else ("true" if value else "false")


_CandidateWindowCacheKey = Tuple[float, float, Tuple[str, ...], str]
_CandidateWindowDiagnostics = Tuple[int, int, Optional[int], Optional[int]]
_COVERAGE_DIAGNOSTIC_CACHE_SIZE = 128


class _CoverageDiagnosticMemo:
    """Bounded per-run cache for four scalar candidate-window diagnostics."""

    def __init__(self, max_entries: int = _COVERAGE_DIAGNOSTIC_CACHE_SIZE) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: OrderedDict[_CandidateWindowCacheKey, _CandidateWindowDiagnostics] = OrderedDict()

    @staticmethod
    def key(
        window: MassWindow,
        official_ids: set[str],
        target_identity: str,
    ) -> _CandidateWindowCacheKey:
        lower, upper = window.bounds
        return lower, upper, tuple(sorted(official_ids)), target_identity

    def get(self, key: _CandidateWindowCacheKey) -> Optional[_CandidateWindowDiagnostics]:
        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        return value

    def put(self, key: _CandidateWindowCacheKey, value: _CandidateWindowDiagnostics) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        if len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)


def _candidate_window_diagnostics(
    index: StructureLibraryIndex,
    window: MassWindow,
    official_ids: set[str],
    target_identity: str,
    *,
    memo: Optional[_CoverageDiagnosticMemo],
) -> _CandidateWindowDiagnostics:
    key = None if memo is None else memo.key(window, official_ids, target_identity)
    if key is not None:
        cached = memo.get(key)
        if cached is not None:
            # A cache hit reuses diagnostics only; every query must still prove
            # that its own ID is registered with exactly these window bounds.
            index.validate_window_registration(window)
            return cached

    candidate_count = 0
    shared_count = 0
    target_position: Optional[int] = None
    target_source_row: Optional[int] = None
    for position, (source_row, identity_2d) in enumerate(index.iter_candidate_keys(window)):
        candidate_count += 1
        if identity_2d in official_ids:
            shared_count += 1
        if identity_2d == target_identity:
            if target_position is not None:
                raise RuntimeError(f"Indexed pool repeats target I14 identity for {window.query_id}")
            target_position = position
            target_source_row = source_row

    diagnostics = (candidate_count, shared_count, target_position, target_source_row)
    if memo is not None and key is not None:
        memo.put(key, diagnostics)
    return diagnostics


def _query_row(
    index: StructureLibraryIndex,
    binding: ValidationBinding,
    official: Mapping[str, Any],
    coverage: Any,
    *,
    window: Optional[MassWindow],
    official_handle: BinaryIO,
    official_offset: int,
    coverage_scope: str = "full_library_identity",
    diagnostic_memo: Optional[_CoverageDiagnosticMemo] = None,
) -> Dict[str, Any]:
    if coverage.target_identity_2d != binding.target_identity_2d:
        raise RuntimeError(
            f"SQLite target identity mismatch for {binding.query_id}: "
            f"{coverage.target_identity_2d} != {binding.target_identity_2d}"
        )
    if coverage.has_mass_window != (window is not None):
        raise RuntimeError(f"SQLite mass-window registration mismatch for {binding.query_id}")

    if window is None:
        if coverage.in_window is not None or coverage.library_in_window_count is not None:
            raise RuntimeError(f"Invalid precursor query has a published in-window value: {binding.query_id}")
        library_count: Any = "unknown"
        shared_count: Any = "unknown"
        target_position: Any = ""
        target_source_row: Any = ""
        crosscheck = "not_applicable_no_mass_window"
        target_in_window: Optional[bool] = None
    else:
        official_ids = _read_official_identities(official_handle, official_offset)
        if len(official_ids) != official["official_eligible_distinct_i14_count"]:
            raise RuntimeError(f"Official identity count changed during replay for {binding.query_id}")
        library_count, shared_count, target_position_value, target_source_row_value = (
            _candidate_window_diagnostics(
                index,
                window,
                official_ids,
                binding.target_identity_2d,
                memo=diagnostic_memo,
            )
        )
        target_matches = int(target_position_value is not None)
        target_position: Any = "" if target_position_value is None else target_position_value
        target_source_row: Any = "" if target_source_row_value is None else target_source_row_value
        if coverage_scope == "verified_candidate_windows":
            # The recovery receipt approves the streamed candidate window. The
            # original target-coverage counters remain immutable provenance and
            # do not include recovered candidate rows.
            target_in_window = target_matches > 0
            if coverage.in_window is None or coverage.in_window != target_in_window:
                raise RuntimeError(
                    f"Recovered candidate window disagrees with preserved target counters for {binding.query_id}"
                )
            if target_in_window and (
                coverage.library_present_count == 0 or coverage.library_eligible_count == 0
            ):
                raise RuntimeError(
                    f"Recovered target-window hit is absent from preserved global counters for {binding.query_id}"
                )
            crosscheck = "verified_candidate_window"
        else:
            target_in_window = coverage.in_window
            if target_in_window is None or target_in_window != (target_matches > 0):
                raise RuntimeError(
                    f"SQLite in-window truth disagrees with streamed candidate pool for {binding.query_id}"
                )
            crosscheck = "match"

    library_status, library_failed_stage = _library_status(
        coverage,
        window is not None,
        in_window=target_in_window,
        coverage_scope=coverage_scope,
    )
    if coverage_scope == "verified_candidate_windows":
        library_present: Optional[bool] = True if coverage.library_present_count > 0 else None
        library_eligible: Optional[bool] = True if coverage.library_eligible_count > 0 else None
    else:
        library_present = coverage.present
        library_eligible = coverage.eligible
    return {
        "validation_index": binding.validation_index,
        "source_data_row": binding.source_data_row,
        "query_id": binding.query_id,
        "target_smiles": binding.target_smiles,
        "target_identity_2d": binding.target_identity_2d,
        "precursor_mz": "" if binding.precursor_mz is None else format(binding.precursor_mz, ".17g"),
        "adduct": binding.adduct or "",
        "neutral_mass": "" if binding.neutral_mass is None else format(binding.neutral_mass, ".17g"),
        "neutral_mass_status": binding.neutral_mass_status,
        "official_source_key": official["official_source_key"] or "",
        "official_pool_status": official["official_pool_status"],
        "official_failed_stage": official["official_failed_stage"],
        "official_original_slot_count": official["official_original_slot_count"],
        "official_eligible_distinct_i14_count": official["official_eligible_distinct_i14_count"],
        "official_target_in_pool": _tri(official["official_target_in_pool"]),
        "official_target_candidate_positions": official["official_target_candidate_positions"],
        "library_target_identity_2d": coverage.target_identity_2d,
        "library_target_present_count": coverage.library_present_count,
        "library_target_eligible_count": coverage.library_eligible_count,
        "library_target_present": _tri(library_present),
        "library_target_eligible": _tri(library_eligible),
        "target_structure_eligible": _tri(coverage.target_eligible),
        "library_target_in_window_count": (
            "unknown"
            if window is None
            else coverage.library_in_window_count
        ),
        "library_target_in_window": _tri(target_in_window),
        "library_distinct_i14_count": library_count,
        "library_target_candidate_position": target_position,
        "library_target_candidate_source_row": target_source_row,
        "shared_candidate_identity_count": shared_count,
        "library_status": library_status,
        "library_failed_stage": library_failed_stage,
        "library_crosscheck_status": crosscheck,
    }


def _new_summary_counts() -> Dict[str, Any]:
    return {
        "query_count": 0,
        "official_covered": 0,
        "official_missed": 0,
        "official_pool_status": Counter(),
        "official_original_slots": 0,
        "official_eligible_distinct_i14": 0,
        "library_in_window": Counter(),
        "library_target_present": 0,
        "library_target_eligible": 0,
        "library_global_presence": Counter(),
        "library_global_eligibility": Counter(),
        "library_distinct_i14_queries": 0,
        "library_distinct_i14_sum": 0,
        "shared_identity_queries": 0,
        "shared_identity_sum": 0,
    }


def _add_summary_row(counts: Dict[str, Any], row: Mapping[str, Any]) -> None:
    counts["query_count"] += 1
    counts["official_covered"] += row["official_target_in_pool"] == "true"
    counts["official_missed"] += row["official_target_in_pool"] == "false"
    counts["official_pool_status"][str(row["official_pool_status"])] += 1
    counts["official_original_slots"] += int(row["official_original_slot_count"])
    counts["official_eligible_distinct_i14"] += int(row["official_eligible_distinct_i14_count"])
    counts["library_in_window"][str(row["library_target_in_window"])] += 1
    counts["library_target_present"] += row["library_target_present"] == "true"
    counts["library_target_eligible"] += row["library_target_eligible"] == "true"
    counts["library_global_presence"][str(row["library_target_present"])] += 1
    counts["library_global_eligibility"][str(row["library_target_eligible"])] += 1
    if row["library_distinct_i14_count"] != "unknown":
        counts["library_distinct_i14_queries"] += 1
        counts["library_distinct_i14_sum"] += int(row["library_distinct_i14_count"])
        counts["shared_identity_queries"] += 1
        counts["shared_identity_sum"] += int(row["shared_candidate_identity_count"])


def _finalize_summary_counts(
    counts: Mapping[str, Any], *, coverage_scope: str = "full_library_identity"
) -> Dict[str, Any]:
    in_window: Counter[str] = counts["library_in_window"]
    summary = {
        "full_retained_validation_denominator": counts["query_count"],
        "valid_neutral_mass_queries": counts["library_distinct_i14_queries"],
        "invalid_or_missing_neutral_mass_queries": in_window["unknown"],
        "official_target_covered_queries": counts["official_covered"],
        "official_target_missed_queries": counts["official_missed"],
        "official_pool_status_counts": dict(sorted(counts["official_pool_status"].items())),
        "official_original_slot_count_sum_per_query": counts["official_original_slots"],
        "official_eligible_distinct_i14_count_sum_per_query": counts["official_eligible_distinct_i14"],
        "library_target_in_window_counts": {
            "true": in_window["true"], "false": in_window["false"], "unknown": in_window["unknown"]
        },
        "library_target_present_queries": counts["library_target_present"],
        "library_target_eligible_queries": counts["library_target_eligible"],
        "library_distinct_i14_count_queries_with_window": counts["library_distinct_i14_queries"],
        "library_distinct_i14_count_sum_per_query": counts["library_distinct_i14_sum"],
        "shared_candidate_identity_count_queries_with_window": counts["shared_identity_queries"],
        "shared_candidate_identity_count_sum_per_query": counts["shared_identity_sum"],
    }
    if coverage_scope == "verified_candidate_windows":
        summary["library_global_scope_counts"] = {
            "scope": "observed_indexed_rows_only",
            "observed_positive_count_semantics": "lower_bound",
            "presence": {
                "true": counts["library_global_presence"]["true"],
                "false": counts["library_global_presence"]["false"],
                "unknown": counts["library_global_presence"]["unknown"],
            },
            "eligibility": {
                "true": counts["library_global_eligibility"]["true"],
                "false": counts["library_global_eligibility"]["false"],
                "unknown": counts["library_global_eligibility"]["unknown"],
            },
        }
    return summary


def compare_structure_library_coverage(args: argparse.Namespace) -> Path:
    """Run the comparison and return its new directory after summary publication."""

    transforms = _adduct_map(args.adduct_transform)
    if not math.isfinite(args.ppm) or args.ppm < 0:
        raise ValueError("ppm must be finite and nonnegative")
    if not math.isfinite(args.library_source_mass_tolerance_da) or args.library_source_mass_tolerance_da < 0:
        raise ValueError("library source-mass tolerance must be finite and nonnegative")
    if args.max_official_candidates_per_entry < 1 or args.max_official_candidates_per_entry > 256:
        raise ValueError("max-official-candidates-per-entry must be between 1 and 256")
    if args.sqlite_cache_mib < 1 or args.sqlite_cache_mib > 512:
        raise ValueError("sqlite-cache-mib must be between 1 and 512")
    if args.commit_rows < 1 or args.commit_rows > 250_000:
        raise ValueError("commit-rows must be between 1 and 250000")
    exclusions = _parse_exclusions(args.exclusions)
    if args.expected_raw_validation_rows <= 0 or args.expected_retained_validation_rows <= 0:
        raise ValueError("Expected raw and retained validation counts must be positive")
    if args.expected_retained_validation_rows != args.expected_raw_validation_rows - len(exclusions):
        raise ValueError("Expected retained validation rows must equal raw rows minus explicit exclusions")

    recovery_mode = bool(getattr(args, "audited_candidate_window_recovery", False))
    recovery_index_arg = getattr(args, "recovery_index", None)
    recovery_index_sha_arg = getattr(args, "expected_recovery_index_sha256", None)
    recovery_audit_arg = getattr(args, "recovery_audit", None)
    recovery_audit_sha_arg = getattr(args, "expected_recovery_audit_sha256", None)
    if recovery_mode:
        if not all((recovery_index_arg, recovery_index_sha_arg, recovery_audit_arg, recovery_audit_sha_arg)):
            raise ValueError(
                "audited candidate-window recovery requires recovery-index, its expected SHA-256, "
                "recovery-audit, and its expected SHA-256"
            )
    elif any((recovery_index_arg, recovery_index_sha_arg, recovery_audit_arg, recovery_audit_sha_arg)):
        raise ValueError(
            "recovery-index and recovery-audit inputs require --audited-candidate-window-recovery"
        )

    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute() or not output_root.is_dir():
        raise ValueError("output-root must be an existing absolute approved directory")
    output_root = output_root.resolve(strict=True)

    source_specs = (
        ("raw_validation_tsv", args.raw_validation_tsv, args.expected_raw_validation_sha256),
        ("official_candidate_json", args.official_candidate_json, args.expected_official_candidate_sha256),
        ("structure_library_tsv", args.structure_library_tsv, args.expected_structure_library_sha256),
    )
    verified: Dict[str, Dict[str, Any]] = {}
    paths: Dict[str, Path] = {}
    for label, value, expected in source_specs:
        expected_digest = _validate_sha256(expected, label + " expected SHA-256")
        paths[label], verified[label] = _hash_input(value, expected_digest, label)
    if recovery_mode:
        recovery_index_digest = _validate_sha256(
            recovery_index_sha_arg, "recovery index expected SHA-256"
        )
        recovery_audit_digest = _validate_sha256(
            recovery_audit_sha_arg, "recovery audit expected SHA-256"
        )
        paths["recovery_index"], verified["recovery_index"] = _hash_input(
            recovery_index_arg, recovery_index_digest, "recovery_index"
        )
        paths["recovery_audit"], verified["recovery_audit"] = _hash_input(
            recovery_audit_arg, recovery_audit_digest, "recovery_audit"
        )

    run_dir = _new_run_directory(output_root)
    stage = "validation_binding"
    try:
        loaded = load_validation_bindings(
            paths["raw_validation_tsv"],
            adduct_transforms=transforms,
            exclusions=exclusions,
            expected_raw_validation_rows=args.expected_raw_validation_rows,
            expected_retained_validation_rows=args.expected_retained_validation_rows,
            identifier_field=args.identifier_field,
            target_smiles_field=args.target_smiles_field,
            fold_field=args.fold_field,
            precursor_mz_field=args.precursor_mz_field,
            adduct_field=args.adduct_field,
            validation_fold=args.validation_fold,
        )
        windows_by_id = {
            row.query_id: MassWindow(row.query_id, row.neutral_mass, args.ppm)
            for row in loaded.rows
            if row.neutral_mass is not None
        }
        windows = tuple(windows_by_id.values())
        if not windows:
            raise ValueError("No retained validation query has a usable neutral-mass window")
        target_audits = (TargetAudit(row.query_id, row.target_smiles) for row in loaded.rows)

        stage = "structure_library_index"
        database_path = run_dir / "structure_library.sqlite"
        recovery_receipt: Optional[Dict[str, Any]] = None
        if recovery_mode:
            from SpecEmbedding.utils.structure_library_index_recovery import (
                recover_source_mass_index_rows,
            )

            stage = "audited_structure_library_recovery"
            with StructureLibraryIndex(
                paths["recovery_index"], sqlite_cache_mib=args.sqlite_cache_mib
            ) as original_index:
                build_report = original_index.report
                original_query_count = build_report.target_audit_queries
            if original_query_count != loaded.retained_validation_rows:
                raise RuntimeError(
                    "Recovery index target-audit count does not match retained validation denominator"
                )
            recovery_receipt = recover_source_mass_index_rows(
                paths["structure_library_tsv"],
                paths["recovery_index"],
                paths["recovery_audit"],
                run_dir,
                expected_source_sha256=verified["structure_library_tsv"]["sha256"],
                expected_index_sha256=verified["recovery_index"]["sha256"],
                expected_audit_sha256=verified["recovery_audit"]["sha256"],
            )
            if (
                recovery_receipt.get("status") != "complete"
                or recovery_receipt.get("coverage_scope") != "verified_candidate_windows"
                or recovery_receipt.get("candidate_window_approved") is not True
            ):
                raise RuntimeError("Recovery helper did not approve verified candidate-window coverage")
            metadata_path = run_dir / "recovery_metadata.json"
            metadata_matches = (
                metadata_path.is_file()
                and json.loads(metadata_path.read_text(encoding="utf-8")) == recovery_receipt
            )
            if not metadata_matches:
                raise RuntimeError("Recovery sidecar does not match the returned recovery receipt")
        else:
            build_report = build_structure_library_index(
                paths["structure_library_tsv"],
                database_path,
                smiles_column=args.library_smiles_column,
                mass_column=args.library_mass_column,
                published_i14_column=args.library_i14_column,
                source_mass_tolerance_da=args.library_source_mass_tolerance_da,
                query_windows=windows,
                target_audits=target_audits,
                sqlite_cache_mib=args.sqlite_cache_mib,
                commit_rows=args.commit_rows,
                rdkit_workers=args.rdkit_workers,
                rdkit_batch_rows=args.rdkit_batch_rows,
                rdkit_prefetch_batches=args.rdkit_prefetch_batches,
                max_source_row_bytes=args.max_source_row_bytes,
                max_source_field_chars=args.max_source_field_chars,
            )

        stage = "official_candidate_pools"
        official_path = run_dir / "official_pools.jsonl"
        official_by_source_key: Dict[str, Dict[str, Any]] = {}
        pool_count = 0
        with official_path.open("xb") as handle:
            for pool in iter_official_validation_candidate_pools(
                paths["official_candidate_json"],
                loaded.rows,
                max_candidates_per_entry=args.max_official_candidates_per_entry,
            ):
                record, eligible_i14 = _official_pool_record(pool)
                offset = handle.tell()
                encoded = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                handle.write(encoded)
                pool_count += 1
                for binding in pool.validation_bindings:
                    official_by_source_key[binding.target_smiles] = {
                        "official_source_key": pool.source_key,
                        "official_pool_status": pool.status,
                        "official_failed_stage": _pool_failure_stage(pool),
                        "official_original_slot_count": len(pool.candidates),
                        "official_eligible_distinct_i14_count": len(eligible_i14),
                        "official_target_in_pool": pool.target_covered,
                        "official_target_candidate_positions": json.dumps(
                            list(pool.target_candidate_positions), separators=(",", ":")
                        ),
                        "official_pool_jsonl_offset": offset,
                    }
        if len(official_by_source_key) != pool_count or any(
            binding.target_smiles not in official_by_source_key for binding in loaded.rows
        ):
            raise RuntimeError("Official candidate iterator did not return one pool per retained target key")

        stage = "coverage_crosscheck_and_query_export"
        query_path = run_dir / "query_coverage.tsv"
        comparison_counts = _new_summary_counts()
        diagnostic_memo = _CoverageDiagnosticMemo()
        with StructureLibraryIndex(database_path, sqlite_cache_mib=args.sqlite_cache_mib) as index:
            if recovery_mode:
                if (
                    recovery_receipt is None
                    or index.report != build_report
                ):
                    raise RuntimeError("Recovered SQLite did not preserve the original BuildReport")
            else:
                index.require_formal_coverage()
            if index.report.target_audit_queries != loaded.retained_validation_rows:
                raise RuntimeError("SQLite target-coverage query count does not match retained denominator")
            with official_path.open("rb") as official_handle, query_path.open(
                "x", encoding="utf-8", newline=""
            ) as query_handle:
                writer = csv.DictWriter(query_handle, fieldnames=QUERY_FIELDS, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                for binding in loaded.rows:
                    official = official_by_source_key[binding.target_smiles]
                    window = windows_by_id.get(binding.query_id)
                    coverage = index.target_coverage(binding.query_id)
                    row = _query_row(
                        index,
                        binding,
                        official,
                        coverage,
                        window=window,
                        official_handle=official_handle,
                        official_offset=official["official_pool_jsonl_offset"],
                        coverage_scope=(
                            "verified_candidate_windows" if recovery_mode else "full_library_identity"
                        ),
                        diagnostic_memo=diagnostic_memo,
                    )
                    writer.writerow(row)
                    _add_summary_row(comparison_counts, row)
            if comparison_counts["query_count"] != loaded.retained_validation_rows:
                raise RuntimeError("Query export row count does not match retained validation denominator")

        stage = "source_and_output_verification"
        outputs = {
            "query_coverage": _hash_output(query_path),
            "official_pools": _hash_output(official_path),
            "structure_library_index": _hash_output(database_path),
        }
        if recovery_mode:
            outputs["index_recovery_metadata"] = _hash_output(run_dir / "recovery_metadata.json")
        # Recheck source stats after hashing output artifacts and immediately before publication.
        source_stat_after = _verify_sources_unchanged(verified)
        summary = {
            "schema_version": 1,
            "status": "complete",
            "coverage_scope": (
                "verified_candidate_windows" if recovery_mode else "full_library_identity"
            ),
            "run_id": run_dir.name,
            "created_at": _utc_now(),
            "scope": "candidate coverage only; no model loading, scoring, or candidate generation beyond the configured source pools",
            "protocol": {
                "validation_fold": args.validation_fold,
                "adduct_transforms": {key: list(value) for key, value in sorted(transforms.items())},
                "ppm": args.ppm,
                "excluded_validation_indices": list(exclusions),
                "expected_raw_validation_rows": args.expected_raw_validation_rows,
                "expected_retained_validation_rows": args.expected_retained_validation_rows,
                "library_columns": {
                    "smiles": args.library_smiles_column,
                    "source_mass": args.library_mass_column,
                    "published_i14": args.library_i14_column,
                    "source_mass_tolerance_da": args.library_source_mass_tolerance_da,
                },
                "sqlite_cache_mib": args.sqlite_cache_mib,
                "commit_rows": args.commit_rows,
                "rdkit_execution": {
                    "workers": build_report.rdkit_workers,
                    "batch_rows": build_report.rdkit_batch_rows,
                    "prefetch_batches": build_report.rdkit_prefetch_batches,
                    "max_in_flight_rows": build_report.rdkit_max_in_flight_rows,
                    "max_source_row_bytes": build_report.max_source_row_bytes,
                    "max_source_field_chars": build_report.max_source_field_chars,
                },
                "max_official_candidates_per_entry": args.max_official_candidates_per_entry,
            },
            "validation_counts": {
                "raw_validation_rows": loaded.raw_validation_rows,
                "excluded_validation_rows": loaded.excluded_validation_rows,
                "retained_validation_rows": loaded.retained_validation_rows,
                "excluded_validation_indices": list(loaded.excluded_validation_indices),
                "neutral_mass_status_counts": dict(loaded.neutral_mass_status_counts),
            },
            "comparison_counts": _finalize_summary_counts(
                comparison_counts,
                coverage_scope=(
                    "verified_candidate_windows" if recovery_mode else "full_library_identity"
                ),
            ),
            "official_pool_records": pool_count,
            "library_index_report": build_report.__dict__,
            "identity_policies": {
                "official_candidates": OFFICIAL_IDENTITY_POLICY,
                "structure_library": LIBRARY_IDENTITY_POLICY,
                "shared_count_identity": "14-character InChIKey connectivity block",
            },
            "runtime": {"python": sys.version, "platform": platform.platform()},
            "sources": {
                label: {**record, "stat_after": source_stat_after[label]}
                for label, record in verified.items()
            },
            "outputs": outputs,
            "query_order": "ascending validation_index among retained validation rows",
            "official_pool_order": "one JSONL record per exact source key in source JSON order; missing keys follow validation order",
            "library_pool_order": "source_row ascending, earliest row per I14 identity inside the registered mass window",
            "memory_shape": (
                "Validation metadata and one compact metric/offset record per exact target source key are bounded by the loader row cap; "
                "official identities are held for one pool of at most 256 slots at a time, and the library pool is streamed from SQLite."
            ),
        }
        if recovery_mode:
            summary["index_recovery"] = recovery_receipt
        _write_json_atomic(run_dir / "summary.json", summary)
        return run_dir
    except BaseException as error:
        failure = {
            "schema_version": 1,
            "status": "failed",
            "stage": stage,
            "failed_at": _utc_now(),
            "error_type": type(error).__name__,
            "error": str(error),
            "source_digests_verified": True,
            "sources": verified,
        }
        try:
            _write_json_atomic(run_dir / "failure.json", failure)
        except OSError:
            pass
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-validation-tsv", required=True)
    parser.add_argument("--expected-raw-validation-sha256", required=True)
    parser.add_argument("--official-candidate-json", required=True)
    parser.add_argument("--expected-official-candidate-sha256", required=True)
    parser.add_argument("--structure-library-tsv", required=True)
    parser.add_argument("--expected-structure-library-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--adduct-transform", action="append", required=True, type=_parse_adduct_transform)
    parser.add_argument("--ppm", required=True, type=float)
    parser.add_argument("--exclusions", required=True, help="`none` or comma-separated zero-based validation indices")
    parser.add_argument("--expected-raw-validation-rows", required=True, type=int)
    parser.add_argument("--expected-retained-validation-rows", required=True, type=int)
    parser.add_argument("--identifier-field", required=True)
    parser.add_argument("--target-smiles-field", required=True)
    parser.add_argument("--fold-field", required=True)
    parser.add_argument("--precursor-mz-field", required=True)
    parser.add_argument("--adduct-field", required=True)
    parser.add_argument("--validation-fold", required=True)
    parser.add_argument("--library-smiles-column", required=True)
    parser.add_argument("--library-mass-column", required=True)
    parser.add_argument("--library-i14-column", required=True)
    parser.add_argument("--library-source-mass-tolerance-da", required=True, type=float)
    parser.add_argument(
        "--audited-candidate-window-recovery",
        action="store_true",
        help=(
            "Use separately audited unresolved-row recovery, scoped to the source index's "
            "registered candidate windows"
        ),
    )
    parser.add_argument("--recovery-index")
    parser.add_argument("--expected-recovery-index-sha256")
    parser.add_argument("--recovery-audit")
    parser.add_argument("--expected-recovery-audit-sha256")
    parser.add_argument("--sqlite-cache-mib", required=True, type=int)
    parser.add_argument("--commit-rows", required=True, type=int)
    parser.add_argument("--rdkit-workers", type=int, default=0,
                        help="RDKit process workers; 0 keeps the compatible serial path, maximum 4")
    parser.add_argument("--rdkit-batch-rows", type=int, default=256,
                        help="Maximum source rows per submitted chemistry batch")
    parser.add_argument("--rdkit-prefetch-batches", type=int, default=4,
                        help="Maximum submitted, not-yet-consumed batches")
    parser.add_argument("--max-source-row-bytes", type=int, default=131072,
                        help="Hard UTF-8 byte limit for a TSV header/data record")
    parser.add_argument("--max-source-field-chars", type=int, default=65536,
                        help="Hard character limit for a TSV field")
    parser.add_argument("--max-official-candidates-per-entry", required=True, type=int)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        run_dir = compare_structure_library_coverage(args)
    except Exception as error:
        print(f"coverage comparison failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(str(run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
