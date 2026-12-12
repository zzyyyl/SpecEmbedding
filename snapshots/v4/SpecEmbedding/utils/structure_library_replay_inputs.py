"""Read-only, digest-bound candidate streams from a completed coverage run.

The adapter restores the two candidate pools that were audited by
analysis.compare_structure_library_coverage. Official candidates retain their
raw JSONL positions and are reduced to the first graph-eligible representative
of each 2D identity. Library candidates remain a lazy SQLite query over the
registered mass window. Every retained query is yielded in validation order,
including rows whose arm could not form a candidate pool.

Callers score a candidate while consuming its arm stream and retain the score
when candidate.identity_2d equals query.target_identity_2d. Exhausting both
streams checks the observed distinct count and target coverage against the
published query row and SQLite target audit; this supplies the target score
without a second pool scan.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Iterator, Mapping

from SpecEmbedding.utils.structure_library_candidates import (
    MAX_SQLITE_CACHE_MIB,
    MassWindow,
    StructureLibraryIndex,
)

_SUMMARY_NAME = "summary.json"
_FAILURE_NAME = "failure.json"
_OUTPUTS = {
    "query_coverage": "query_coverage.tsv",
    "official_pools": "official_pools.jsonl",
    "structure_library_index": "structure_library.sqlite",
}
_SCOPED_COVERAGE_SCOPE = "verified_candidate_windows"
_LEGACY_COVERAGE_SCOPE = "full_library_identity"
_SCOPED_OUTPUTS = {
    **_OUTPUTS,
    "index_recovery_metadata": "recovery_metadata.json",
}
_LEGACY_SOURCE_KEYS = {
    "raw_validation_tsv",
    "official_candidate_json",
    "structure_library_tsv",
}
_SCOPED_SOURCE_KEYS = _LEGACY_SOURCE_KEYS | {"recovery_index", "recovery_audit"}
_EXPECTED_QUERY_ORDER = "ascending validation_index among retained validation rows"
_EXPECTED_OFFICIAL_ORDER = (
    "one JSONL record per exact source key in source JSON order; "
    "missing keys follow validation order"
)
_EXPECTED_LIBRARY_ORDER = (
    "source_row ascending, earliest row per I14 identity inside the registered mass window"
)
_REQUIRED_QUERY_FIELDS = {
    "validation_index",
    "source_data_row",
    "query_id",
    "target_smiles",
    "target_identity_2d",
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
    "library_target_in_window_count",
    "library_target_in_window",
    "library_distinct_i14_count",
    "library_target_candidate_position",
    "library_target_candidate_source_row",
    "shared_candidate_identity_count",
    "library_status",
    "library_failed_stage",
}
_SCOPED_REQUIRED_QUERY_FIELDS = _REQUIRED_QUERY_FIELDS | {"library_crosscheck_status"}
_TRI_VALUES = {"true": True, "false": False, "unknown": None}
_OFFICIAL_STATUSES = {
    "target_covered",
    "missing_source_key",
    "empty_source_list",
    "target_not_in_source_list",
}


class CoverageReplayError(ValueError):
    """Raised when a completed coverage artifact cannot be replayed safely."""


class ReplayIncompleteError(CoverageReplayError):
    """Raised when a query or candidate stream was not fully consumed."""


@dataclass(frozen=True)
class ReplayCandidate:
    """One eligible candidate, carrying its original source and pool positions."""

    source_position: int
    pool_position: int
    identity_2d: str
    smiles: str


@dataclass(frozen=True)
class ReplayCandidateKey:
    """Lightweight library candidate key without a materialized SMILES value."""

    source_position: int
    pool_position: int
    identity_2d: str


@dataclass(frozen=True)
class ReplayManifestBinding:
    """Immutable source and artifact identities bound to one coverage run."""

    run_id: str
    summary_sha256: str
    retained_validation_rows: int
    ppm: float
    input_paths: Mapping[str, str]
    input_sha256: Mapping[str, str]
    input_sizes_bytes: Mapping[str, int]
    artifact_sha256: Mapping[str, str]
    artifact_sizes_bytes: Mapping[str, int]
    identity_policies: Mapping[str, str]
    coverage_scope: str
    index_recovery: Mapping[str, Any] | None


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CoverageReplayError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _load_json(raw: str | bytes, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw, object_pairs_hook=_object_without_duplicate_keys)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise CoverageReplayError(f"invalid JSON in {label}: {error}") from error
    if not isinstance(value, dict):
        raise CoverageReplayError(f"{label} must contain a JSON object")
    return value


def _sha256_text(value: object, *, label: str) -> str:
    if not isinstance(value, str):
        raise CoverageReplayError(f"{label} must be a SHA-256 hex string")
    normalized = value.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", normalized):
        raise CoverageReplayError(f"{label} must be a SHA-256 hex string")
    return normalized


def _strict_int(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CoverageReplayError(f"{label} must be an integer >= {minimum}")
    return value


def _strict_float(value: object, *, label: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool):
        raise CoverageReplayError(f"{label} must be finite and >= {minimum}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise CoverageReplayError(f"{label} must be finite and >= {minimum}") from error
    if not math.isfinite(result) or result < minimum:
        raise CoverageReplayError(f"{label} must be finite and >= {minimum}")
    return result


def _file_signature(path: Path) -> dict[str, int]:
    info = path.stat()
    return {
        "device": int(info.st_dev),
        "inode": int(info.st_ino),
        "size_bytes": int(info.st_size),
        "mtime_ns": int(info.st_mtime_ns),
        "ctime_ns": int(info.st_ctime_ns),
    }


def _require_regular_file(path: Path, *, label: str) -> dict[str, int]:
    try:
        link_info = path.lstat()
    except FileNotFoundError as error:
        raise CoverageReplayError(f"missing {label}: {path}") from error
    if stat.S_ISLNK(link_info.st_mode) or not stat.S_ISREG(link_info.st_mode):
        raise CoverageReplayError(f"{label} must be a regular, non-symlink file: {path}")
    return _file_signature(path)


def _hash_regular_file(
    path: Path,
    *,
    expected_sha256: str | None,
    label: str,
) -> tuple[str, int, dict[str, int]]:
    signature = _require_regular_file(path, label=label)
    digest = hashlib.sha256()
    byte_count = 0
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            opened_signature = {
                "device": int(opened.st_dev),
                "inode": int(opened.st_ino),
                "size_bytes": int(opened.st_size),
                "mtime_ns": int(opened.st_mtime_ns),
            }
            if any(opened_signature[key] != signature[key] for key in opened_signature):
                raise CoverageReplayError(f"{label} changed before hashing began")
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                byte_count += len(block)
                digest.update(block)
            after_handle = os.fstat(handle.fileno())
            handle_signature = {
                "device": int(after_handle.st_dev),
                "inode": int(after_handle.st_ino),
                "size_bytes": int(after_handle.st_size),
                "mtime_ns": int(after_handle.st_mtime_ns),
                "ctime_ns": int(after_handle.st_ctime_ns),
            }
    except OSError as error:
        raise CoverageReplayError(f"could not hash {label}: {error}") from error

    after_path = _file_signature(path)
    comparable_handle_signature = {
        key: handle_signature[key] for key in ("device", "inode", "size_bytes", "mtime_ns")
    }
    comparable_path_signature = {
        key: signature[key] for key in ("device", "inode", "size_bytes", "mtime_ns")
    }
    if (
        comparable_handle_signature != comparable_path_signature
        or after_path != signature
        or byte_count != signature["size_bytes"]
    ):
        raise CoverageReplayError(f"{label} changed while its digest was being verified")
    actual = digest.hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise CoverageReplayError(
            f"SHA-256 mismatch for {label}: expected {expected_sha256}, got {actual}"
        )
    return actual, byte_count, signature


def _parse_tristate(value: object, *, label: str) -> bool | None:
    if not isinstance(value, str) or value not in _TRI_VALUES:
        raise CoverageReplayError(f"{label} must be one of true, false, unknown")
    return _TRI_VALUES[value]


def _parse_optional_int(value: object, *, label: str) -> int | None:
    if value == "unknown":
        return None
    if not isinstance(value, str) or not value.isdecimal():
        raise CoverageReplayError(f"{label} must be a nonnegative integer or unknown")
    return int(value)


def _parse_json_int_list(value: object, *, label: str) -> tuple[int, ...]:
    if not isinstance(value, str):
        raise CoverageReplayError(f"{label} must be a JSON array")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise CoverageReplayError(f"{label} is not valid JSON") from error
    if not isinstance(parsed, list):
        raise CoverageReplayError(f"{label} must be a JSON array")
    result: list[int] = []
    for item in parsed:
        result.append(_strict_int(item, label=label))
    if len(set(result)) != len(result) or result != sorted(result):
        raise CoverageReplayError(f"{label} must contain unique positions in source order")
    return tuple(result)


def _validate_expected_query_ids(values: Iterable[str]) -> tuple[str, ...]:
    try:
        query_ids = tuple(values)
    except TypeError as error:
        raise CoverageReplayError("expected_query_ids must be an iterable of strings") from error
    if not query_ids:
        raise CoverageReplayError("expected_query_ids must not be empty")
    if any(not isinstance(query_id, str) or not query_id.strip() for query_id in query_ids):
        raise CoverageReplayError("expected_query_ids must contain nonempty strings")
    if len(set(query_ids)) != len(query_ids):
        raise CoverageReplayError("expected_query_ids contains duplicates")
    return query_ids


class ReplayQueryInput:
    """Metadata and one-shot candidate streams for a retained query.

    Consume both arm streams before asking the query iterator for its next row.
    The streams are one-shot so the adapter can guarantee each query's full
    candidate denominator was checked exactly once.
    """

    def __init__(
        self,
        owner: StructureLibraryReplayInputs,
        values: Mapping[str, Any],
        official_offset: int,
    ) -> None:
        self._owner = owner
        self._values = dict(values)
        self._official_offset = official_offset
        self._official_started = False
        self._official_consumed = False
        self._library_started = False
        self._library_consumed = False

    @property
    def validation_index(self) -> int:
        return self._values["validation_index"]

    @property
    def source_data_row(self) -> int:
        return self._values["source_data_row"]

    @property
    def query_id(self) -> str:
        return self._values["query_id"]

    @property
    def target_smiles(self) -> str:
        return self._values["target_smiles"]

    @property
    def target_identity_2d(self) -> str:
        return self._values["target_identity_2d"]

    @property
    def neutral_mass(self) -> float | None:
        return self._values["neutral_mass"]

    @property
    def official_source_key(self) -> str | None:
        return self._values["official_source_key"]

    @property
    def official_pool_status(self) -> str:
        return self._values["official_pool_status"]

    @property
    def official_failed_stage(self) -> str:
        return self._values["official_failed_stage"]

    @property
    def official_original_slot_count(self) -> int:
        return self._values["official_original_slot_count"]

    @property
    def official_expected_distinct_count(self) -> int:
        return self._values["official_expected_distinct_count"]

    @property
    def official_target_in_pool(self) -> bool:
        return self._values["official_target_in_pool"]

    @property
    def official_target_candidate_positions(self) -> tuple[int, ...]:
        return self._values["official_target_candidate_positions"]

    @property
    def official_target_candidate_position(self) -> int | None:
        positions = self.official_target_candidate_positions
        return positions[0] if positions else None

    @property
    def library_status(self) -> str:
        return self._values["library_status"]

    @property
    def library_failed_stage(self) -> str:
        return self._values["library_failed_stage"]

    @property
    def library_target_in_window(self) -> bool | None:
        return self._values["library_target_in_window"]

    @property
    def library_expected_distinct_count(self) -> int | None:
        return self._values["library_expected_distinct_count"]

    @property
    def shared_candidate_identity_count(self) -> int | None:
        return self._values["shared_candidate_identity_count"]

    @property
    def library_target_candidate_position(self) -> int | None:
        return self._values["library_target_candidate_position"]

    @property
    def library_target_candidate_source_row(self) -> int | None:
        return self._values["library_target_candidate_source_row"]

    @property
    def library_target_present(self) -> bool | None:
        return self._values["library_target_present"]

    @property
    def library_target_eligible(self) -> bool | None:
        return self._values["library_target_eligible"]

    @property
    def library_target_present_count(self) -> int:
        return self._values["library_target_present_count"]

    @property
    def library_target_eligible_count(self) -> int:
        return self._values["library_target_eligible_count"]

    @property
    def library_crosscheck_status(self) -> str | None:
        return self._values["library_crosscheck_status"]

    def iter_official_candidates(self) -> Iterator[ReplayCandidate]:
        """Stream first eligible representatives in original JSON list order."""
        if self._official_started:
            raise ReplayIncompleteError(f"official stream already started for {self.query_id}")
        self._official_started = True
        return self._owner._iter_official_candidates(self)

    def iter_library_candidates(self) -> Iterator[ReplayCandidate]:
        """Stream the registered SQLite window in stable source-row order."""
        if self._library_started:
            raise ReplayIncompleteError(f"library stream already started for {self.query_id}")
        self._library_started = True
        return self._owner._iter_library_candidates(self, keys_only=False)

    def iter_library_candidate_keys(self) -> Iterator[ReplayCandidateKey]:
        """Stream library source positions and I14 keys without fetching SMILES.

        This is an explicit payload opt-in. It shares the same one-shot guard,
        target audit, count checks, and exhaustion requirement as the full
        candidate stream.
        """
        if self._library_started:
            raise ReplayIncompleteError(f"library stream already started for {self.query_id}")
        self._library_started = True
        return self._owner._iter_library_candidates(self, keys_only=True)

    def resolve_shortlist_smiles(
        self,
        arm: str,
        source_keys: Iterable[tuple[str, int]],
    ) -> Mapping[str, str]:
        """Resolve only selected source rows after this arm stream is exhausted."""
        return self._owner.resolve_shortlist_smiles(self, arm, source_keys)


class StructureLibraryReplayInputs:
    """Validated, read-only stream over a complete coverage output directory."""

    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        *,
        expected_summary_sha256: str,
        expected_query_ids: Iterable[str],
        sqlite_cache_mib: int = 64,
    ) -> None:
        if isinstance(sqlite_cache_mib, bool) or not isinstance(sqlite_cache_mib, int):
            raise ValueError("sqlite_cache_mib must be an integer")
        if not 1 <= sqlite_cache_mib <= MAX_SQLITE_CACHE_MIB:
            raise ValueError(f"sqlite_cache_mib must be between 1 and {MAX_SQLITE_CACHE_MIB}")

        self.expected_query_ids = _validate_expected_query_ids(expected_query_ids)
        self._expected_query_positions = {
            query_id: index for index, query_id in enumerate(self.expected_query_ids)
        }
        self._expected_summary_sha256 = _sha256_text(
            expected_summary_sha256, label="expected_summary_sha256"
        )
        input_path = Path(run_dir)
        try:
            run_info = input_path.lstat()
        except FileNotFoundError as error:
            raise CoverageReplayError(f"coverage run directory does not exist: {input_path}") from error
        if stat.S_ISLNK(run_info.st_mode) or not stat.S_ISDIR(run_info.st_mode):
            raise CoverageReplayError(f"coverage run path must be a real directory: {input_path}")
        self.run_dir = input_path.resolve(strict=True)
        self._failure_path = self.run_dir / _FAILURE_NAME
        if self._failure_path.exists() or self._failure_path.is_symlink():
            raise CoverageReplayError(f"coverage run has a failure receipt: {self._failure_path}")

        self._summary_path = self.run_dir / _SUMMARY_NAME
        self._summary, self._summary_sha256, self._artifact_signatures = self._load_and_verify_manifest()
        self._validate_summary()
        self._paths = {
            name: self.run_dir / filename for name, filename in self._output_filenames.items()
        }
        self._sqlite_cache_mib = sqlite_cache_mib
        self._offset_by_query: dict[str, int] = {}
        self._index_official_pool_records()

        retained = self._summary["validation_counts"]["retained_validation_rows"]
        if retained != len(self.expected_query_ids):
            raise CoverageReplayError(
                f"expected_query_ids has {len(self.expected_query_ids)} entries, "
                f"manifest retains {retained}"
            )
        if set(self._offset_by_query) != set(self.expected_query_ids):
            missing = set(self.expected_query_ids) - set(self._offset_by_query)
            extra = set(self._offset_by_query) - set(self.expected_query_ids)
            raise CoverageReplayError(
                f"official pool query binding mismatch: missing={len(missing)}, extra={len(extra)}"
            )

        self._index: StructureLibraryIndex | None = None
        self._entered = False
        self._finished = False
        self._query_iterator_started = False
        self._consumed_query_count = 0
        self._last_query: ReplayQueryInput | None = None
        self._observed = self._new_summary_counts()
        self._observed_comparison_counts: dict[str, Any] | None = None
        self._binding = self._make_binding()

    @property
    def manifest_binding(self) -> ReplayManifestBinding:
        """Return the immutable hashes and protocol identity for this replay."""
        return self._binding

    @property
    def coverage_scope(self) -> str:
        """Return the candidate-coverage scope accepted from the pinned manifest."""
        return self._coverage_scope

    @property
    def published_comparison_counts(self) -> Mapping[str, Any]:
        """Expose the summary counts pinned by the required summary digest."""
        return self._summary["comparison_counts"]

    @property
    def observed_comparison_counts(self) -> Mapping[str, Any]:
        """Return observed counts after successful full query-stream exhaustion."""
        if not self._finished:
            raise ReplayIncompleteError("comparison counts are final only after full stream exhaustion")
        assert self._observed_comparison_counts is not None
        return dict(self._observed_comparison_counts)

    def __enter__(self) -> StructureLibraryReplayInputs:
        if self._entered:
            raise ReplayIncompleteError("coverage replay context cannot be entered twice")
        self._verify_artifact_signatures()
        try:
            self._index = StructureLibraryIndex(
                self._paths["structure_library_index"],
                sqlite_cache_mib=self._sqlite_cache_mib,
            )
            if self._coverage_scope == _SCOPED_COVERAGE_SCOPE:
                self._validate_scoped_index_recovery()
            else:
                self._index.require_formal_coverage()
                if self._index._conn.execute(
                    "SELECT 1 FROM metadata WHERE key='recovery_json'"
                ).fetchone():
                    raise CoverageReplayError(
                        "legacy coverage scope cannot use an index with recovery metadata"
                    )
        except Exception as error:
            if self._index is not None:
                self._index.close()
                self._index = None
            index_kind = (
                "scoped recovery"
                if self._coverage_scope == _SCOPED_COVERAGE_SCOPE
                else "formal"
            )
            raise CoverageReplayError(
                f"cannot open {index_kind} library index read-only: {error}"
            ) from error
        if self._index.report.target_audit_queries != len(self.expected_query_ids):
            self._index.close()
            self._index = None
            raise CoverageReplayError("SQLite target-audit query count differs from the retained denominator")
        self._entered = True
        return self

    def _validate_scoped_index_recovery(self) -> None:
        if self._index is None:
            raise ReplayIncompleteError("scoped index is not open")
        metadata_rows = dict(self._index._conn.execute("SELECT key, value FROM metadata"))
        raw_recovery = metadata_rows.get("recovery_json")
        if raw_recovery is None:
            raise CoverageReplayError("scoped index lacks recovery_json metadata")
        index_recovery = _load_json(raw_recovery, label="SQLite recovery_json")
        if index_recovery != self._summary.get("index_recovery"):
            raise CoverageReplayError(
                "SQLite recovery_json disagrees with summary index_recovery"
            )
        if (
            index_recovery.get("coverage_scope") != _SCOPED_COVERAGE_SCOPE
            or index_recovery.get("candidate_window_approved") is not True
            or metadata_rows.get("coverage_scope") != _SCOPED_COVERAGE_SCOPE
            or metadata_rows.get("candidate_window_approved") != "true"
        ):
            raise CoverageReplayError("SQLite recovery metadata does not approve candidate windows")

        raw_report = metadata_rows.get("report_json")
        if raw_report is None:
            raise CoverageReplayError("scoped index lacks its original report_json metadata")
        index_report = _load_json(raw_report, label="SQLite report_json")
        if index_report != self._summary.get("library_index_report"):
            raise CoverageReplayError(
                "SQLite BuildReport differs from the summary's original degraded report"
            )
        if (
            self._index.report.formal_ready is not False
            or self._index.report.candidate_pool_status != "degraded"
            or self._index.report.scan_mode != "source_mass_prefilter"
            or self._index.report.unresolved_rows <= 0
        ):
            raise CoverageReplayError("scoped index is not backed by a degraded-origin BuildReport")

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            if exc_type is None:
                if not self._finished:
                    raise ReplayIncompleteError(
                        "coverage replay exited before every query and both arm streams were consumed"
                    )
                self._verify_artifact_signatures()
        finally:
            if self._index is not None:
                self._index.close()
                self._index = None
        return False

    def iter_queries(self) -> Iterator[ReplayQueryInput]:
        """Yield every query in the pinned validation order; usable once."""
        if not self._entered or self._index is None:
            raise ReplayIncompleteError("enter the replay context before iterating queries")
        if self._query_iterator_started:
            raise ReplayIncompleteError("query stream already started")
        self._query_iterator_started = True
        return self._iter_queries()

    def _load_and_verify_manifest(
        self,
    ) -> tuple[dict[str, Any], str, dict[str, dict[str, int]]]:
        summary_signature = _require_regular_file(self._summary_path, label="summary.json")
        summary_hash, _, summary_signature = _hash_regular_file(
            self._summary_path,
            expected_sha256=self._expected_summary_sha256,
            label="summary.json",
        )
        try:
            summary = _load_json(self._summary_path.read_bytes(), label="summary.json")
        except OSError as error:
            raise CoverageReplayError(f"could not read summary.json: {error}") from error
        if summary_signature != _file_signature(self._summary_path):
            raise CoverageReplayError("summary.json changed after its digest was verified")

        signatures = {"summary.json": summary_signature}
        scope = summary.get("coverage_scope")
        if scope is None or scope == _LEGACY_COVERAGE_SCOPE:
            self._coverage_scope = _LEGACY_COVERAGE_SCOPE
            self._output_filenames = dict(_OUTPUTS)
        elif scope == _SCOPED_COVERAGE_SCOPE:
            self._coverage_scope = _SCOPED_COVERAGE_SCOPE
            self._output_filenames = dict(_SCOPED_OUTPUTS)
        else:
            raise CoverageReplayError(f"unsupported coverage_scope: {scope!r}")
        outputs = summary.get("outputs")
        if not isinstance(outputs, dict) or set(outputs) != set(self._output_filenames):
            raise CoverageReplayError(
                f"summary outputs must contain exactly {sorted(self._output_filenames)}"
            )
        for key, filename in self._output_filenames.items():
            record = outputs[key]
            if not isinstance(record, dict):
                raise CoverageReplayError(f"summary output record {key!r} must be an object")
            if record.get("path") != filename:
                raise CoverageReplayError(
                    f"summary output {key!r} path must be the fixed filename {filename!r}"
                )
            expected_size = _strict_int(record.get("size_bytes"), label=f"{key} size_bytes")
            expected_hash = _sha256_text(record.get("sha256"), label=f"{key} sha256")
            path = self.run_dir / filename
            actual_hash, actual_size, signature = _hash_regular_file(
                path,
                expected_sha256=expected_hash,
                label=key,
            )
            if actual_size != expected_size:
                raise CoverageReplayError(
                    f"size mismatch for {key}: expected {expected_size}, got {actual_size}"
                )
            signatures[filename] = signature
            if actual_hash != expected_hash:
                raise CoverageReplayError(f"SHA-256 mismatch for {key}")
        return summary, summary_hash, signatures

    def _validate_summary(self) -> None:
        if self._summary.get("schema_version") != 1:
            raise CoverageReplayError("unsupported coverage summary schema_version")
        if self._summary.get("status") != "complete":
            raise CoverageReplayError("coverage summary status is not complete")
        if self._summary.get("run_id") != self.run_dir.name:
            raise CoverageReplayError("summary run_id does not match its containing directory")
        if self._summary.get("query_order") != _EXPECTED_QUERY_ORDER:
            raise CoverageReplayError("coverage summary query order is unsupported")
        if self._summary.get("official_pool_order") != _EXPECTED_OFFICIAL_ORDER:
            raise CoverageReplayError("coverage summary official pool order is unsupported")
        if self._summary.get("library_pool_order") != _EXPECTED_LIBRARY_ORDER:
            raise CoverageReplayError("coverage summary library pool order is unsupported")

        protocol = self._summary.get("protocol")
        counts = self._summary.get("validation_counts")
        comparison = self._summary.get("comparison_counts")
        if not isinstance(protocol, dict) or not isinstance(counts, dict) or not isinstance(comparison, dict):
            raise CoverageReplayError("coverage summary protocol and counts must be objects")
        raw_rows = _strict_int(
            counts.get("raw_validation_rows"), label="raw_validation_rows", minimum=1
        )
        retained_rows = _strict_int(
            counts.get("retained_validation_rows"), label="retained_validation_rows", minimum=1
        )
        expected_raw = _strict_int(
            protocol.get("expected_raw_validation_rows"), label="expected_raw_validation_rows", minimum=1
        )
        expected_retained = _strict_int(
            protocol.get("expected_retained_validation_rows"),
            label="expected_retained_validation_rows",
            minimum=1,
        )
        exclusions = protocol.get("excluded_validation_indices")
        count_exclusions = counts.get("excluded_validation_indices")
        if not isinstance(exclusions, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in exclusions
        ):
            raise CoverageReplayError("excluded_validation_indices must be an integer array")
        if exclusions != sorted(set(exclusions)) or any(value < 0 or value >= raw_rows for value in exclusions):
            raise CoverageReplayError("excluded_validation_indices must be sorted, unique, and in range")
        if count_exclusions != exclusions:
            raise CoverageReplayError("summary exclusion records disagree")
        if raw_rows != expected_raw or retained_rows != expected_retained:
            raise CoverageReplayError("summary validation counts disagree with the declared protocol")
        if retained_rows != raw_rows - len(exclusions):
            raise CoverageReplayError("retained validation count does not match exclusions")
        if comparison.get("full_retained_validation_denominator") != retained_rows:
            raise CoverageReplayError("comparison denominator differs from retained validation rows")

        self._ppm = _strict_float(protocol.get("ppm"), label="ppm")
        transforms = protocol.get("adduct_transforms")
        if not isinstance(transforms, dict) or not transforms:
            raise CoverageReplayError("adduct_transforms must be a nonempty object")
        for label, transform in transforms.items():
            if not isinstance(label, str) or not label or not isinstance(transform, list) or len(transform) != 2:
                raise CoverageReplayError("invalid adduct transform record")
            scale = _strict_float(transform[0], label=f"{label} scale")
            try:
                offset = float(transform[1])
            except (TypeError, ValueError, OverflowError) as error:
                raise CoverageReplayError(f"invalid adduct transform for {label}") from error
            if scale <= 0 or not math.isfinite(offset):
                raise CoverageReplayError(f"invalid adduct transform for {label}")
        identity_policies = self._summary.get("identity_policies")
        if not isinstance(identity_policies, dict) or not all(
            isinstance(identity_policies.get(key), str) and identity_policies[key]
            for key in ("official_candidates", "structure_library", "shared_count_identity")
        ):
            raise CoverageReplayError("coverage identity policies are incomplete")
        sources = self._summary.get("sources")
        required_sources = (
            _SCOPED_SOURCE_KEYS
            if self._coverage_scope == _SCOPED_COVERAGE_SCOPE
            else _LEGACY_SOURCE_KEYS
        )
        if not isinstance(sources, dict) or set(sources) != required_sources:
            raise CoverageReplayError("coverage summary has incomplete source bindings")
        for label, record in sources.items():
            if not isinstance(record, dict):
                raise CoverageReplayError(f"source binding {label!r} must be an object")
            if not isinstance(record.get("path"), str) or not record["path"]:
                raise CoverageReplayError(f"source binding {label!r} has no path")
            _sha256_text(record.get("sha256"), label=f"{label} sha256")
            _strict_int(record.get("size_bytes"), label=f"{label} size_bytes")
            if record.get("stat_before") != record.get("stat_after"):
                raise CoverageReplayError(f"source binding {label!r} changed during coverage construction")
        library_report = self._summary.get("library_index_report")
        if not isinstance(library_report, dict):
            raise CoverageReplayError("library index report must be an object")
        if self._coverage_scope == _SCOPED_COVERAGE_SCOPE:
            if (
                library_report.get("formal_ready") is not False
                or library_report.get("candidate_pool_status") != "degraded"
                or library_report.get("scan_mode") != "source_mass_prefilter"
                or _strict_int(
                    library_report.get("unresolved_rows"), label="library unresolved_rows"
                ) == 0
            ):
                raise CoverageReplayError("scoped replay requires the original degraded index report")
            recovery = self._summary.get("index_recovery")
            if not isinstance(recovery, dict):
                raise CoverageReplayError("scoped summary index_recovery must be an object")
            if (
                recovery.get("coverage_scope") != _SCOPED_COVERAGE_SCOPE
                or recovery.get("candidate_window_approved") is not True
            ):
                raise CoverageReplayError("scoped index recovery receipt is not approved")
            expected_source_hashes = {
                "source_tsv_sha256": sources["structure_library_tsv"]["sha256"],
                "original_index_sha256": sources["recovery_index"]["sha256"],
                "unresolved_audit_sha256": sources["recovery_audit"]["sha256"],
                "assay_sha256": sources["recovery_audit"]["sha256"],
            }
            for key, expected_hash in expected_source_hashes.items():
                if recovery.get(key) != expected_hash:
                    raise CoverageReplayError(
                        f"scoped recovery receipt {key} disagrees with its source binding"
                    )
            if (
                _strict_int(recovery.get("schema_version"), label="recovery schema_version") != 1
                or recovery.get("status") != "complete"
                or recovery.get("policy") != "bounded_source_mass_missing_exact_rdkit_recovery_v1"
                or recovery.get("original_build_report_preserved") is not True
                or recovery.get("historical_unresolved_and_malformed_tables_preserved") is not True
                or _strict_int(recovery.get("target_links_affected"), label="target_links_affected") != 0
                or _strict_int(recovery.get("source_rows"), label="recovery source_rows")
                != library_report.get("source_rows")
                or recovery.get("rdkit_version") != library_report.get("rdkit_version")
                or recovery.get("identity_policy") != library_report.get("identity_policy")
                or not isinstance(recovery.get("global_completeness_limit"), str)
                or not recovery["global_completeness_limit"].strip()
            ):
                raise CoverageReplayError("scoped recovery receipt provenance is incomplete")
            original_build = recovery.get("original_index_build")
            expected_original_build = {
                key: library_report.get(key)
                for key in (
                    "scan_mode",
                    "source_rows",
                    "candidate_source_rows",
                    "unresolved_rows",
                    "query_windows_count",
                    "source_mass_tolerance_da",
                    "smiles_column",
                    "mass_column",
                    "published_i14_column",
                )
            }
            if original_build != expected_original_build:
                raise CoverageReplayError("scoped recovery receipt does not match the original index build")
            decisions = recovery.get("row_decisions")
            if not isinstance(decisions, list):
                raise CoverageReplayError("scoped recovery receipt row_decisions must be an array")
            audited_rows = _strict_int(
                recovery.get("audited_unresolved_source_rows"),
                label="audited_unresolved_source_rows",
            )
            validated_rows = _strict_int(recovery.get("validated_rows"), label="validated_rows")
            if audited_rows != validated_rows or validated_rows != len(decisions):
                raise CoverageReplayError("scoped recovery row-decision count is inconsistent")
            decision_source_rows: set[int] = set()
            for decision in decisions:
                if not isinstance(decision, dict) or decision.get("target_link") is not False:
                    raise CoverageReplayError("scoped recovery row decision contains a target link")
                source_row = _strict_int(decision.get("source_row"), label="recovery decision source_row")
                if source_row in decision_source_rows:
                    raise CoverageReplayError("scoped recovery row_decisions contain duplicate source rows")
                decision_source_rows.add(source_row)
            inserted_rows = recovery.get("inserted_rows")
            if not isinstance(inserted_rows, list):
                raise CoverageReplayError("scoped recovery inserted_rows must be an array")
            inserted_source_rows = [
                _strict_int(value, label="recovery inserted source_row") for value in inserted_rows
            ]
            if (
                len(set(inserted_source_rows)) != len(inserted_source_rows)
                or not set(inserted_source_rows).issubset(decision_source_rows)
            ):
                raise CoverageReplayError("scoped recovery inserted rows disagree with its row decisions")
            sidecar = _load_json(
                (self.run_dir / _SCOPED_OUTPUTS["index_recovery_metadata"]).read_bytes(),
                label="recovery_metadata.json",
            )
            if sidecar != recovery:
                raise CoverageReplayError(
                    "recovery metadata artifact disagrees with summary index_recovery"
                )
            global_scope = comparison.get("library_global_scope_counts")
            if not isinstance(global_scope, dict) or set(global_scope) != {
                "scope",
                "observed_positive_count_semantics",
                "presence",
                "eligibility",
            }:
                raise CoverageReplayError("scoped comparison counts lack library_global_scope_counts")
            if (
                global_scope.get("scope") != "observed_indexed_rows_only"
                or global_scope.get("observed_positive_count_semantics") != "lower_bound"
            ):
                raise CoverageReplayError("scoped global count semantics are unsupported")
            for name in ("presence", "eligibility"):
                counts_for_property = global_scope.get(name)
                if (
                    not isinstance(counts_for_property, dict)
                    or set(counts_for_property) != {"true", "false", "unknown"}
                ):
                    raise CoverageReplayError(f"invalid scoped {name} count distribution")
                true_count = _strict_int(
                    counts_for_property.get("true"), label=f"library global {name} true"
                )
                false_count = _strict_int(
                    counts_for_property.get("false"), label=f"library global {name} false"
                )
                unknown_count = _strict_int(
                    counts_for_property.get("unknown"), label=f"library global {name} unknown"
                )
                if false_count != 0 or true_count + unknown_count != retained_rows:
                    raise CoverageReplayError(f"scoped {name} counts do not match the denominator")
        else:
            if library_report.get("formal_ready") is not True:
                raise CoverageReplayError("library index report is not formal-ready")
            if "index_recovery" in self._summary or "library_global_scope_counts" in comparison:
                raise CoverageReplayError("legacy scope must not contain scoped recovery metadata")
        if library_report.get("target_audit_queries") != retained_rows:
            raise CoverageReplayError("library target audit count differs from retained validation rows")
        self._excluded_indices = tuple(exclusions)
        self._raw_validation_rows = raw_rows
        self._retained_validation_rows = retained_rows
        self._official_pool_record_count = _strict_int(
            self._summary.get("official_pool_records"), label="official_pool_records", minimum=1
        )

    def _make_binding(self) -> ReplayManifestBinding:
        source_paths = {
            key: str(value["path"]) for key, value in self._summary["sources"].items()
        }
        source_hashes = {
            key: str(value["sha256"]) for key, value in self._summary["sources"].items()
        }
        source_sizes = {
            key: int(value["size_bytes"]) for key, value in self._summary["sources"].items()
        }
        artifact_hashes = {
            key: str(self._summary["outputs"][key]["sha256"])
            for key in self._output_filenames
        }
        artifact_sizes = {
            key: int(self._summary["outputs"][key]["size_bytes"])
            for key in self._output_filenames
        }
        policy_map = {
            key: str(value) for key, value in self._summary["identity_policies"].items()
        }
        return ReplayManifestBinding(
            run_id=str(self._summary["run_id"]),
            summary_sha256=self._summary_sha256,
            retained_validation_rows=self._retained_validation_rows,
            ppm=self._ppm,
            input_paths=MappingProxyType(source_paths),
            input_sha256=MappingProxyType(source_hashes),
            input_sizes_bytes=MappingProxyType(source_sizes),
            artifact_sha256=MappingProxyType(artifact_hashes),
            artifact_sizes_bytes=MappingProxyType(artifact_sizes),
            identity_policies=MappingProxyType(policy_map),
            coverage_scope=self._coverage_scope,
            index_recovery=(
                MappingProxyType(dict(self._summary["index_recovery"]))
                if self._coverage_scope == _SCOPED_COVERAGE_SCOPE
                else None
            ),
        )

    def _verify_artifact_signatures(self) -> None:
        for filename, original in self._artifact_signatures.items():
            path = self.run_dir / filename
            current = _require_regular_file(path, label=filename)
            if current != original:
                raise CoverageReplayError(f"verified artifact changed during replay: {filename}")

    def _index_official_pool_records(self) -> None:
        path = self.run_dir / _OUTPUTS["official_pools"]
        max_candidates = self._summary["protocol"].get("max_official_candidates_per_entry")
        max_candidates = _strict_int(max_candidates, label="max_official_candidates_per_entry", minimum=1)
        offset_map: dict[str, int] = {}
        seen_source_keys: set[str] = set()
        record_count = 0
        expected = set(self.expected_query_ids)
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    raise CoverageReplayError(f"blank JSONL record at byte offset {offset}")
                record = _load_json(line, label=f"official_pools.jsonl:{record_count}")
                query_ids = record.get("query_ids")
                candidates = record.get("candidates")
                if (
                    not isinstance(query_ids, list)
                    or not query_ids
                    or any(not isinstance(value, str) or not value.strip() for value in query_ids)
                    or len(set(query_ids)) != len(query_ids)
                ):
                    raise CoverageReplayError(f"invalid query_ids in official pool record {record_count}")
                if not isinstance(candidates, list) or len(candidates) > max_candidates:
                    raise CoverageReplayError(f"invalid candidates array in official pool record {record_count}")
                if not isinstance(record.get("canonical_source_key"), str):
                    raise CoverageReplayError(f"missing canonical_source_key in official pool record {record_count}")
                source_key = record.get("source_key")
                if source_key is not None and (not isinstance(source_key, str) or not source_key):
                    raise CoverageReplayError(f"invalid source_key in official pool record {record_count}")
                if source_key is not None:
                    if source_key in seen_source_keys:
                        raise CoverageReplayError(f"duplicate official source_key: {source_key!r}")
                    seen_source_keys.add(source_key)
                positions = self._expected_query_positions
                if any(query_id not in expected for query_id in query_ids):
                    raise CoverageReplayError(f"official pool record {record_count} has an unexpected query ID")
                if query_ids != sorted(query_ids, key=positions.__getitem__):
                    raise CoverageReplayError(f"official pool record {record_count} query IDs are out of validation order")
                for query_id in query_ids:
                    if query_id in offset_map:
                        raise CoverageReplayError(f"duplicate official pool binding for {query_id!r}")
                    offset_map[query_id] = offset
                record_count += 1
        if record_count != self._official_pool_record_count:
            raise CoverageReplayError(
                f"official pool record count mismatch: expected {self._official_pool_record_count}, "
                f"observed {record_count}"
            )
        self._offset_by_query = offset_map

    def _iter_queries(self) -> Iterator[ReplayQueryInput]:
        query_path = self.run_dir / _OUTPUTS["query_coverage"]
        excluded = set(self._excluded_indices)
        expected_indices = (index for index in range(self._raw_validation_rows) if index not in excluded)
        with query_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise CoverageReplayError("query_coverage.tsv has missing or duplicate header fields")
            required_fields = (
                _SCOPED_REQUIRED_QUERY_FIELDS
                if self._coverage_scope == _SCOPED_COVERAGE_SCOPE
                else _REQUIRED_QUERY_FIELDS
            )
            if not required_fields.issubset(reader.fieldnames):
                missing = sorted(required_fields - set(reader.fieldnames))
                raise CoverageReplayError(f"query_coverage.tsv is missing fields: {missing}")
            for ordinal, row in enumerate(reader):
                if self._last_query is not None:
                    self._require_query_consumed(self._last_query)
                    self._last_query = None
                if ordinal >= len(self.expected_query_ids):
                    raise CoverageReplayError("query_coverage.tsv contains more rows than the retained denominator")
                validation_index = _parse_tsv_int(
                    row.get("validation_index"), "<ordered query row>", "validation_index"
                )
                expected_index = next(expected_indices, None)
                if expected_index is None or validation_index != expected_index:
                    raise CoverageReplayError(
                        f"validation_index order mismatch at row {ordinal}: "
                        f"expected {expected_index}, got {validation_index}"
                    )
                expected_query_id = self.expected_query_ids[ordinal]
                if row.get("query_id") != expected_query_id:
                    raise CoverageReplayError(
                        f"query_id order mismatch at row {ordinal}: "
                        f"expected {expected_query_id!r}, got {row.get('query_id')!r}"
                    )
                values = self._parse_query_row(row, ordinal)
                offset = self._offset_by_query[values["query_id"]]
                query = ReplayQueryInput(self, values, offset)
                self._observe_query(values)
                self._last_query = query
                self._consumed_query_count += 1
                yield query

            if self._last_query is not None:
                self._require_query_consumed(self._last_query)
                self._last_query = None
        if self._consumed_query_count != self._retained_validation_rows:
            raise CoverageReplayError(
                f"query row count mismatch: expected {self._retained_validation_rows}, "
                f"observed {self._consumed_query_count}"
            )
        self._assert_summary_counts()
        self._verify_artifact_signatures()
        self._finished = True

    def _parse_query_row(self, row: Mapping[str | None, str | None], ordinal: int) -> dict[str, Any]:
        query_id = row.get("query_id")
        target_smiles = row.get("target_smiles")
        target_identity = row.get("target_identity_2d")
        if not isinstance(query_id, str) or not query_id.strip():
            raise CoverageReplayError(f"query row {ordinal} has an empty query_id")
        if not isinstance(target_smiles, str) or not target_smiles:
            raise CoverageReplayError(f"query row {ordinal} has an empty target SMILES")
        if not isinstance(target_identity, str) or not target_identity:
            raise CoverageReplayError(f"query row {ordinal} has an empty target identity")
        if row.get("library_target_identity_2d") != target_identity:
            raise CoverageReplayError(f"library target identity mismatch for {query_id}")
        validation_index = _parse_tsv_int(row.get("validation_index"), query_id, "validation_index")
        source_data_row = _parse_tsv_int(row.get("source_data_row"), query_id, "source_data_row")
        neutral_status = row.get("neutral_mass_status")
        mass_value = row.get("neutral_mass")
        if neutral_status == "valid":
            if not isinstance(mass_value, str) or not mass_value:
                raise CoverageReplayError(f"valid neutral mass is missing for {query_id}")
            try:
                neutral_mass = float(mass_value)
            except (TypeError, ValueError, OverflowError) as error:
                raise CoverageReplayError(f"invalid neutral mass for {query_id}") from error
            if not math.isfinite(neutral_mass) or neutral_mass <= 0:
                raise CoverageReplayError(f"invalid neutral mass for {query_id}")
        else:
            if mass_value:
                raise CoverageReplayError(f"query {query_id} has a mass despite status {neutral_status!r}")
            neutral_mass = None
        official_status = row.get("official_pool_status")
        if official_status not in _OFFICIAL_STATUSES:
            raise CoverageReplayError(f"unknown official pool status for {query_id}: {official_status!r}")
        official_target = _parse_tristate(row.get("official_target_in_pool"), label="official_target_in_pool")
        if official_target is None:
            raise CoverageReplayError(f"official target coverage is unknown for {query_id}")
        if (official_status == "target_covered") != official_target:
            raise CoverageReplayError(f"official status/target coverage disagree for {query_id}")
        official_slots = _parse_tsv_int(row.get("official_original_slot_count"), query_id, "official_original_slot_count")
        official_distinct = _parse_tsv_int(
            row.get("official_eligible_distinct_i14_count"),
            query_id,
            "official_eligible_distinct_i14_count",
        )
        target_positions = _parse_json_int_list(
            row.get("official_target_candidate_positions"), label="official_target_candidate_positions"
        )
        if any(position >= official_slots for position in target_positions):
            raise CoverageReplayError(f"official target position exceeds its source list for {query_id}")
        if bool(target_positions) != official_target:
            raise CoverageReplayError(f"official target positions disagree with coverage for {query_id}")
        official_key_raw = row.get("official_source_key")
        if official_key_raw is None:
            raise CoverageReplayError(f"official source key missing for {query_id}")
        official_source_key = official_key_raw or None

        library_target = _parse_tristate(row.get("library_target_in_window"), label="library_target_in_window")
        library_expected = _parse_optional_int(
            row.get("library_distinct_i14_count"), label="library_distinct_i14_count"
        )
        library_present_count = _parse_tsv_int(
            row.get("library_target_present_count"), query_id, "library_target_present_count"
        )
        library_eligible_count = _parse_tsv_int(
            row.get("library_target_eligible_count"), query_id, "library_target_eligible_count"
        )
        if library_eligible_count > library_present_count:
            raise CoverageReplayError(f"library eligible target count exceeds presence count for {query_id}")
        library_present = _parse_tristate(
            row.get("library_target_present"), label="library_target_present"
        )
        library_eligible = _parse_tristate(
            row.get("library_target_eligible"), label="library_target_eligible"
        )
        if self._coverage_scope == _SCOPED_COVERAGE_SCOPE:
            expected_present = True if library_present_count > 0 else None
            expected_eligible = True if library_eligible_count > 0 else None
            if library_present != expected_present or library_eligible != expected_eligible:
                raise CoverageReplayError(
                    f"scoped global target flags disagree with observed counts for {query_id}"
                )
        elif (
            library_present is not (library_present_count > 0)
            or library_eligible is not (library_eligible_count > 0)
        ):
            raise CoverageReplayError(f"library target flags disagree with counts for {query_id}")
        library_count_raw = row.get("library_target_in_window_count")
        if library_count_raw == "unknown":
            library_in_window_count = None
        else:
            library_in_window_count = _parse_tsv_int(
                library_count_raw, query_id, "library_target_in_window_count"
            )
        if neutral_mass is None:
            if library_target is not None or library_expected is not None or library_in_window_count is not None:
                raise CoverageReplayError(f"query without a mass window has library pool counts: {query_id}")
        else:
            if library_target is None or library_expected is None or library_in_window_count is None:
                raise CoverageReplayError(f"query with a mass window lacks library coverage counts: {query_id}")
        library_candidate_position = _parse_optional_tsv_int(
            row.get("library_target_candidate_position"), query_id, "library_target_candidate_position"
        )
        library_target_source_row = _parse_optional_tsv_int(
            row.get("library_target_candidate_source_row"),
            query_id,
            "library_target_candidate_source_row",
        )
        if (library_target is True) != (
            library_candidate_position is not None and library_target_source_row is not None
        ):
            raise CoverageReplayError(f"library target position disagrees with coverage for {query_id}")
        if library_target is False and (library_candidate_position is not None or library_target_source_row is not None):
            raise CoverageReplayError(f"library target positions are set for an absent target in {query_id}")
        if library_target is None and (
            library_candidate_position is not None or library_target_source_row is not None
        ):
            raise CoverageReplayError(f"library target positions are set without a mass window for {query_id}")
        if neutral_mass is not None and library_target != (library_in_window_count > 0):
            raise CoverageReplayError(f"library target/count coverage disagrees for {query_id}")
        if library_target is True and library_expected == 0:
            raise CoverageReplayError(f"library target is present in an empty pool for {query_id}")
        if library_target is True and (library_present_count == 0 or library_eligible_count == 0):
            raise CoverageReplayError(f"in-window target lacks observed global counts for {query_id}")
        library_status = row.get("library_status")
        if not isinstance(library_status, str) or not library_status:
            raise CoverageReplayError(f"library status is missing for {query_id}")
        library_crosscheck_status = row.get("library_crosscheck_status")
        if self._coverage_scope == _SCOPED_COVERAGE_SCOPE:
            if neutral_mass is None:
                expected_library_status = "unknown_no_mass_window"
                expected_crosscheck_status = "not_applicable_no_mass_window"
            elif library_target is True:
                expected_library_status = "target_in_window"
                expected_crosscheck_status = "verified_candidate_window"
            elif library_present_count == 0:
                expected_library_status = "not_in_window_library_presence_unknown"
                expected_crosscheck_status = "verified_candidate_window"
            elif library_eligible_count == 0:
                expected_library_status = "not_in_window_library_eligibility_unknown"
                expected_crosscheck_status = "verified_candidate_window"
            else:
                expected_library_status = "target_outside_window"
                expected_crosscheck_status = "verified_candidate_window"
            if library_status != expected_library_status:
                raise CoverageReplayError(
                    f"scoped library status disagrees with coverage for {query_id}: {library_status!r}"
                )
            if library_crosscheck_status != expected_crosscheck_status:
                raise CoverageReplayError(
                    f"scoped library crosscheck status disagrees with coverage for {query_id}"
                )
        elif library_crosscheck_status is not None:
            expected_crosscheck_status = (
                "not_applicable_no_mass_window" if neutral_mass is None else "match"
            )
            if library_crosscheck_status != expected_crosscheck_status:
                raise CoverageReplayError(
                    f"library crosscheck status disagrees with coverage for {query_id}"
                )
        shared_value = row.get("shared_candidate_identity_count")
        if neutral_mass is None:
            if shared_value != "unknown":
                raise CoverageReplayError(f"query without a mass window has a shared count: {query_id}")
            shared_count = None
        else:
            shared_count = _parse_tsv_int(
                shared_value, query_id, "shared_candidate_identity_count"
            )

        return {
            "validation_index": validation_index,
            "source_data_row": source_data_row,
            "query_id": query_id,
            "target_smiles": target_smiles,
            "target_identity_2d": target_identity,
            "neutral_mass": neutral_mass,
            "official_source_key": official_source_key,
            "official_pool_status": str(official_status),
            "official_failed_stage": str(row.get("official_failed_stage") or ""),
            "official_original_slot_count": official_slots,
            "official_expected_distinct_count": official_distinct,
            "official_target_in_pool": official_target,
            "official_target_candidate_positions": target_positions,
            "library_status": library_status,
            "library_crosscheck_status": library_crosscheck_status,
            "library_failed_stage": str(row.get("library_failed_stage") or ""),
            "library_target_in_window": library_target,
            "library_expected_distinct_count": library_expected,
            "library_target_candidate_position": library_candidate_position,
            "library_target_candidate_source_row": library_target_source_row,
            "library_target_present": library_present,
            "library_target_eligible": library_eligible,
            "library_target_present_count": library_present_count,
            "library_target_eligible_count": library_eligible_count,
            "library_in_window_count": library_in_window_count,
            "shared_candidate_identity_count": shared_count,
        }

    def _read_official_record(self, query: ReplayQueryInput) -> dict[str, Any]:
        path = self.run_dir / _OUTPUTS["official_pools"]
        try:
            with path.open("rb") as handle:
                handle.seek(query._official_offset)
                line = handle.readline()
        except OSError as error:
            raise CoverageReplayError(f"could not read official pool for {query.query_id}: {error}") from error
        if not line:
            raise CoverageReplayError(f"official pool offset is invalid for {query.query_id}")
        record = _load_json(line, label=f"official pool for {query.query_id}")
        query_ids = record.get("query_ids")
        if not isinstance(query_ids, list) or query.query_id not in query_ids:
            raise CoverageReplayError(f"official pool binding changed for {query.query_id}")
        if record.get("source_key") != query.official_source_key:
            raise CoverageReplayError(f"official source key mismatch for {query.query_id}")
        if record.get("pool_status") != query.official_pool_status:
            raise CoverageReplayError(f"official pool status mismatch for {query.query_id}")
        if record.get("original_slot_count") != query.official_original_slot_count:
            raise CoverageReplayError(f"official original slot count mismatch for {query.query_id}")
        if record.get("eligible_distinct_i14_count") != query.official_expected_distinct_count:
            raise CoverageReplayError(f"official distinct identity count mismatch for {query.query_id}")
        positions = record.get("target_candidate_positions")
        if not isinstance(positions, list) or tuple(
            _strict_int(value, label="official target position") for value in positions
        ) != query.official_target_candidate_positions:
            raise CoverageReplayError(f"official target positions mismatch for {query.query_id}")
        return record

    def resolve_shortlist_smiles(
        self,
        query: ReplayQueryInput,
        arm: str,
        source_keys: Iterable[tuple[str, int]],
    ) -> Mapping[str, str]:
        """Resolve exact SMILES for bounded shortlist source positions.

        The query object pins the raw source record and the SQLite query
        window. Selection comes only from ``arm`` and the requested
        ``(I14, source_position)`` keys. This method must follow complete
        consumption of that arm's candidate stream, which verifies the full
        denominator before a model uses these rows.
        """
        if not self._entered or self._index is None:
            raise ReplayIncompleteError("enter the replay context before resolving shortlist rows")
        if query._owner is not self or self._last_query is not query:
            raise ReplayIncompleteError("shortlist query is not the active bound query")
        if arm == "official":
            if not query._official_consumed:
                raise ReplayIncompleteError(f"official stream is not exhausted for {query.query_id}")
            expected_count = query.official_expected_distinct_count
        elif arm == "library":
            if not query._library_consumed:
                raise ReplayIncompleteError(f"library stream is not exhausted for {query.query_id}")
            expected_count = query.library_expected_distinct_count
        else:
            raise ValueError(f"unknown candidate arm: {arm!r}")

        try:
            requested = tuple(source_keys)
        except TypeError as error:
            raise ValueError("source_keys must be an iterable of (I14, source_position) pairs") from error
        identities: set[str] = set()
        positions: set[int] = set()
        for item in requested:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("each source key must be an (I14, source_position) pair")
            identity, position = item
            if not isinstance(identity, str) or not re.fullmatch(r"[A-Z]{14}", identity):
                raise ValueError("source key identity must be a 14-letter uppercase I14")
            if isinstance(position, bool) or not isinstance(position, int) or position < 0:
                raise ValueError("source position must be a nonnegative integer")
            if identity in identities or position in positions:
                raise ValueError("shortlist source keys must have unique identities and positions")
            identities.add(identity)
            positions.add(position)

        if expected_count is None:
            if requested:
                raise CoverageReplayError(
                    f"cannot resolve shortlist rows from unavailable {arm} pool for {query.query_id}"
                )
            return MappingProxyType({})
        if len(requested) > expected_count or (expected_count == 0 and requested):
            raise CoverageReplayError(
                f"shortlist source keys exceed the published {arm} candidate count for {query.query_id}"
            )
        if not requested:
            return MappingProxyType({})

        self._verify_artifact_signatures()
        if arm == "official":
            resolved = self._resolve_official_shortlist_smiles(query, requested)
        else:
            resolved = self._resolve_library_shortlist_smiles(query, requested)
        self._verify_artifact_signatures()
        return resolved

    def _resolve_official_shortlist_smiles(
        self,
        query: ReplayQueryInput,
        source_keys: tuple[tuple[str, int], ...],
    ) -> Mapping[str, str]:
        record = self._read_official_record(query)
        raw_candidates = record.get("candidates")
        if not isinstance(raw_candidates, list):
            raise CoverageReplayError(f"official candidate array is invalid for {query.query_id}")
        if len(raw_candidates) != query.official_original_slot_count:
            raise CoverageReplayError(f"official raw slot count mismatch for {query.query_id}")

        expected_positions = {identity: position for identity, position in source_keys}
        resolved: dict[str, str] = {}
        for expected_position, raw in enumerate(raw_candidates):
            if not isinstance(raw, dict):
                raise CoverageReplayError(f"official candidate record is invalid for {query.query_id}")
            if raw.get("source_position") != expected_position:
                raise CoverageReplayError(f"official raw positions changed for {query.query_id}")
            eligible = raw.get("graph_eligible")
            if not isinstance(eligible, bool):
                raise CoverageReplayError(f"official graph eligibility changed for {query.query_id}")
            if not eligible:
                continue
            identity = raw.get("identity_2d")
            if identity not in expected_positions or identity in resolved:
                continue
            if expected_positions[identity] != expected_position:
                raise CoverageReplayError(
                    f"official shortlist row is not the first eligible I14 representative for {query.query_id}"
                )
            smiles = raw.get("smiles")
            if not isinstance(smiles, str) or not smiles:
                raise CoverageReplayError(f"official shortlist SMILES is invalid for {query.query_id}")
            resolved[identity] = smiles

        if set(resolved) != set(expected_positions):
            raise CoverageReplayError(
                f"official shortlist source positions do not match the bound rows for {query.query_id}"
            )
        return MappingProxyType(resolved)

    def _resolve_library_shortlist_smiles(
        self,
        query: ReplayQueryInput,
        source_keys: tuple[tuple[str, int], ...],
    ) -> Mapping[str, str]:
        if query.neutral_mass is None:
            raise CoverageReplayError(f"query has no library mass window: {query.query_id}")
        assert self._index is not None
        window = MassWindow(query.query_id, query.neutral_mass, self._ppm)
        try:
            candidates = self._index.get_candidates_by_source_rows(
                window,
                tuple(position for _identity, position in source_keys),
            )
        except (KeyError, RuntimeError, ValueError) as error:
            raise CoverageReplayError(
                f"library shortlist source rows are not in the registered query window "
                f"for {query.query_id}: {error}"
            ) from error
        by_source_row = {candidate.source_row: candidate for candidate in candidates}
        resolved: dict[str, str] = {}
        for identity, position in source_keys:
            candidate = by_source_row.get(position)
            if candidate is None or candidate.identity_2d != identity:
                raise CoverageReplayError(
                    f"library shortlist I14/source row mismatch for {query.query_id} at row {position}"
                )
            resolved[identity] = candidate.smiles
        return MappingProxyType(resolved)

    def _iter_official_candidates(self, query: ReplayQueryInput) -> Iterator[ReplayCandidate]:
        record = self._read_official_record(query)
        raw_candidates = record.get("candidates")
        if not isinstance(raw_candidates, list):
            raise CoverageReplayError(f"official candidate array is invalid for {query.query_id}")
        if len(raw_candidates) != query.official_original_slot_count:
            raise CoverageReplayError(f"official raw slot count mismatch for {query.query_id}")
        first_by_identity: dict[str, int] = {}
        observed_target_positions: list[int] = []
        yielded = 0
        for expected_position, raw in enumerate(raw_candidates):
            if not isinstance(raw, dict):
                raise CoverageReplayError(f"official candidate record is invalid for {query.query_id}")
            position = _strict_int(raw.get("source_position"), label="official source_position")
            if position != expected_position:
                raise CoverageReplayError(f"official raw positions are not contiguous for {query.query_id}")
            smiles = raw.get("smiles")
            identity = raw.get("identity_2d")
            eligible = raw.get("graph_eligible")
            if not isinstance(smiles, str):
                raise CoverageReplayError(f"official candidate SMILES is invalid for {query.query_id}")
            if not isinstance(eligible, bool):
                raise CoverageReplayError(f"official graph eligibility is invalid for {query.query_id}")
            if eligible:
                if not isinstance(identity, str) or not identity:
                    raise CoverageReplayError(f"eligible official candidate lacks a 2D identity for {query.query_id}")
            elif identity is not None:
                raise CoverageReplayError(f"ineligible official candidate has a 2D identity for {query.query_id}")
            if identity == query.target_identity_2d:
                observed_target_positions.append(position)
            if not eligible or identity in first_by_identity:
                continue
            first_by_identity[identity] = position
            yield ReplayCandidate(
                source_position=position,
                pool_position=yielded,
                identity_2d=identity,
                smiles=smiles,
            )
            yielded += 1

        if tuple(observed_target_positions) != query.official_target_candidate_positions:
            raise CoverageReplayError(f"official target positions changed for {query.query_id}")
        if yielded != query.official_expected_distinct_count:
            raise CoverageReplayError(
                f"official distinct count mismatch for {query.query_id}: "
                f"expected {query.official_expected_distinct_count}, observed {yielded}"
            )
        target_found = query.target_identity_2d in first_by_identity
        if target_found != query.official_target_in_pool:
            raise CoverageReplayError(f"official target coverage mismatch for {query.query_id}")
        if target_found:
            expected_position = first_by_identity[query.target_identity_2d]
            if not query.official_target_candidate_positions or (
                expected_position != query.official_target_candidate_positions[0]
            ):
                raise CoverageReplayError(f"official target representative mismatch for {query.query_id}")
        query._official_consumed = True

    def _iter_library_candidates(
        self,
        query: ReplayQueryInput,
        *,
        keys_only: bool,
    ) -> Iterator[ReplayCandidate | ReplayCandidateKey]:
        if self._index is None:
            raise ReplayIncompleteError("library index is not open")
        coverage = self._index.target_coverage(query.query_id)
        if coverage.target_identity_2d != query.target_identity_2d:
            raise CoverageReplayError(f"SQLite target identity mismatch for {query.query_id}")
        if (
            coverage.library_present_count != query._values["library_target_present_count"]
            or coverage.library_eligible_count != query._values["library_target_eligible_count"]
        ):
            raise CoverageReplayError(f"SQLite observed global counts mismatch for {query.query_id}")
        if self._coverage_scope == _SCOPED_COVERAGE_SCOPE:
            expected_present = True if coverage.library_present_count > 0 else None
            expected_eligible = True if coverage.library_eligible_count > 0 else None
        else:
            expected_present = coverage.present
            expected_eligible = coverage.eligible
        if (
            expected_present != query.library_target_present
            or expected_eligible != query.library_target_eligible
        ):
            raise CoverageReplayError(f"SQLite library presence audit mismatch for {query.query_id}")
        if coverage.has_mass_window != (query.neutral_mass is not None):
            raise CoverageReplayError(f"SQLite mass-window presence mismatch for {query.query_id}")
        if query.neutral_mass is None:
            if (
                coverage.in_window is not None
                or coverage.library_in_window_count is not None
                or query.library_target_in_window is not None
                or query.library_expected_distinct_count is not None
            ):
                raise CoverageReplayError(f"query without a mass window has SQLite window data: {query.query_id}")
            query._library_consumed = True
            return
        if coverage.library_in_window_count is None:
            raise CoverageReplayError(f"SQLite window count is unknown for {query.query_id}")
        if coverage.library_in_window_count != query._values["library_in_window_count"]:
            raise CoverageReplayError(f"SQLite target-window count mismatch for {query.query_id}")
        if coverage.in_window != query.library_target_in_window:
            raise CoverageReplayError(f"SQLite target coverage mismatch for {query.query_id}")

        window = MassWindow(query.query_id, query.neutral_mass, self._ppm)
        observed_count = 0
        observed_target_position: int | None = None
        observed_target_source_row: int | None = None
        last_source_row: int | None = None
        # Both index queries share the same SQL representative GROUP BY. The
        # key-only path avoids fetching the SMILES payload for every pool row.
        candidate_rows = (
            self._index.iter_candidate_keys(window)
            if keys_only
            else self._index.iter_candidates(window)
        )
        for pool_position, candidate in enumerate(candidate_rows):
            if keys_only:
                source_row, identity_2d = candidate
                smiles = None
            else:
                source_row = candidate.source_row
                identity_2d = candidate.identity_2d
                smiles = candidate.smiles
            if last_source_row is not None and source_row <= last_source_row:
                raise CoverageReplayError(f"library source rows are not increasing for {query.query_id}")
            last_source_row = source_row
            if identity_2d == query.target_identity_2d:
                if observed_target_position is not None:
                    raise CoverageReplayError(f"library pool repeats its target identity for {query.query_id}")
                observed_target_position = pool_position
                observed_target_source_row = source_row
            if keys_only:
                yield ReplayCandidateKey(
                    source_position=source_row,
                    pool_position=pool_position,
                    identity_2d=identity_2d,
                )
            else:
                assert smiles is not None
                yield ReplayCandidate(
                    source_position=source_row,
                    pool_position=pool_position,
                    identity_2d=identity_2d,
                    smiles=smiles,
                )
            observed_count += 1

        if observed_count != query.library_expected_distinct_count:
            raise CoverageReplayError(
                f"library distinct count mismatch for {query.query_id}: "
                f"expected {query.library_expected_distinct_count}, observed {observed_count}"
            )
        target_found = observed_target_position is not None
        if target_found != query.library_target_in_window:
            raise CoverageReplayError(f"library target coverage mismatch for {query.query_id}")
        if (coverage.library_in_window_count > 0) != target_found:
            raise CoverageReplayError(f"SQLite indexed target count disagrees with its candidate stream for {query.query_id}")
        if (
            observed_target_position != query.library_target_candidate_position
            or observed_target_source_row != query.library_target_candidate_source_row
        ):
            raise CoverageReplayError(f"library target representative mismatch for {query.query_id}")
        query._library_consumed = True

    @staticmethod
    def _require_query_consumed(query: ReplayQueryInput) -> None:
        if not query._official_consumed or not query._library_consumed:
            unfinished = []
            if not query._official_consumed:
                unfinished.append("official")
            if not query._library_consumed:
                unfinished.append("library")
            raise ReplayIncompleteError(
                f"query {query.query_id} has unconsumed candidate streams: {', '.join(unfinished)}"
            )

    def _observe_query(self, values: Mapping[str, Any]) -> None:
        self._observed["query_count"] += 1
        self._observed["official_target_covered_queries"] += int(values["official_target_in_pool"])
        self._observed["official_target_missed_queries"] += int(not values["official_target_in_pool"])
        self._observed["official_pool_status_counts"][values["official_pool_status"]] += 1
        self._observed["official_original_slot_count_sum_per_query"] += values["official_original_slot_count"]
        self._observed["official_eligible_distinct_i14_count_sum_per_query"] += (
            values["official_expected_distinct_count"]
        )
        library_target = values["library_target_in_window"]
        tri = "unknown" if library_target is None else ("true" if library_target else "false")
        self._observed["library_target_in_window_counts"][tri] += 1
        self._observed["library_target_present_queries"] += int(values["library_target_present"] is True)
        self._observed["library_target_eligible_queries"] += int(values["library_target_eligible"] is True)
        self._observed["library_global_presence_counts"][
            "true" if values["library_target_present"] is True else "unknown"
        ] += 1
        self._observed["library_global_eligibility_counts"][
            "true" if values["library_target_eligible"] is True else "unknown"
        ] += 1
        if values["library_expected_distinct_count"] is not None:
            self._observed["library_distinct_i14_count_queries_with_window"] += 1
            self._observed["library_distinct_i14_count_sum_per_query"] += (
                values["library_expected_distinct_count"]
            )
            self._observed["shared_candidate_identity_count_queries_with_window"] += 1
            assert values["shared_candidate_identity_count"] is not None
            self._observed["shared_candidate_identity_count_sum_per_query"] += (
                values["shared_candidate_identity_count"]
            )

    @staticmethod
    def _new_summary_counts() -> dict[str, Any]:
        return {
            "query_count": 0,
            "official_target_covered_queries": 0,
            "official_target_missed_queries": 0,
            "official_pool_status_counts": Counter(),
            "official_original_slot_count_sum_per_query": 0,
            "official_eligible_distinct_i14_count_sum_per_query": 0,
            "library_target_in_window_counts": Counter(),
            "library_target_present_queries": 0,
            "library_target_eligible_queries": 0,
            "library_global_presence_counts": Counter(),
            "library_global_eligibility_counts": Counter(),
            "library_distinct_i14_count_queries_with_window": 0,
            "library_distinct_i14_count_sum_per_query": 0,
            "shared_candidate_identity_count_queries_with_window": 0,
            "shared_candidate_identity_count_sum_per_query": 0,
        }

    def _assert_summary_counts(self) -> None:
        observed = {
            "full_retained_validation_denominator": self._observed["query_count"],
            "valid_neutral_mass_queries": self._observed["library_distinct_i14_count_queries_with_window"],
            "invalid_or_missing_neutral_mass_queries": self._observed["library_target_in_window_counts"]["unknown"],
            "official_target_covered_queries": self._observed["official_target_covered_queries"],
            "official_target_missed_queries": self._observed["official_target_missed_queries"],
            "official_pool_status_counts": dict(sorted(self._observed["official_pool_status_counts"].items())),
            "official_original_slot_count_sum_per_query": (
                self._observed["official_original_slot_count_sum_per_query"]
            ),
            "official_eligible_distinct_i14_count_sum_per_query": (
                self._observed["official_eligible_distinct_i14_count_sum_per_query"]
            ),
            "library_target_in_window_counts": {
                tri: self._observed["library_target_in_window_counts"][tri]
                for tri in ("true", "false", "unknown")
            },
            "library_target_present_queries": self._observed["library_target_present_queries"],
            "library_target_eligible_queries": self._observed["library_target_eligible_queries"],
            "library_distinct_i14_count_queries_with_window": (
                self._observed["library_distinct_i14_count_queries_with_window"]
            ),
            "library_distinct_i14_count_sum_per_query": (
                self._observed["library_distinct_i14_count_sum_per_query"]
            ),
            "shared_candidate_identity_count_queries_with_window": (
                self._observed["shared_candidate_identity_count_queries_with_window"]
            ),
            "shared_candidate_identity_count_sum_per_query": (
                self._observed["shared_candidate_identity_count_sum_per_query"]
            ),
        }
        if self._coverage_scope == _SCOPED_COVERAGE_SCOPE:
            observed["library_global_scope_counts"] = {
                "scope": "observed_indexed_rows_only",
                "observed_positive_count_semantics": "lower_bound",
                "presence": {
                    "true": self._observed["library_global_presence_counts"]["true"],
                    "false": 0,
                    "unknown": self._observed["library_global_presence_counts"]["unknown"],
                },
                "eligibility": {
                    "true": self._observed["library_global_eligibility_counts"]["true"],
                    "false": 0,
                    "unknown": self._observed["library_global_eligibility_counts"]["unknown"],
                },
            }
        if observed != self._summary["comparison_counts"]:
            raise CoverageReplayError(
                "replayed query rows disagree with summary comparison_counts"
            )
        self._observed_comparison_counts = observed


def _parse_tsv_int(value: object, query_id: str, label: str) -> int:
    if not isinstance(value, str) or not value.isdecimal():
        raise CoverageReplayError(f"{label} is not a nonnegative integer for {query_id}")
    return int(value)


def _parse_optional_tsv_int(value: object, query_id: str, label: str) -> int | None:
    if value in (None, ""):
        return None
    return _parse_tsv_int(value, query_id, label)


def open_structure_library_replay_inputs(
    run_dir: str | os.PathLike[str],
    *,
    expected_summary_sha256: str,
    expected_query_ids: Iterable[str],
    sqlite_cache_mib: int = 64,
) -> StructureLibraryReplayInputs:
    """Prepare a digest-bound read-only replay context.

    expected_summary_sha256 must be supplied by the caller from a trusted
    receipt. Artifact paths are pinned to the three published filenames; this
    API accepts no output-path override and never writes to the run directory.
    The returned object must be used as a context manager and its query and arm
    streams must be fully exhausted.
    """
    return StructureLibraryReplayInputs(
        run_dir,
        expected_summary_sha256=expected_summary_sha256,
        expected_query_ids=expected_query_ids,
        sqlite_cache_mib=sqlite_cache_mib,
    )

