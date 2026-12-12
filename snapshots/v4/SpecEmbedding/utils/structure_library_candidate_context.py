"""Build a bounded, read-only L02 candidate-composition audit.

This module consumes the verified official and library candidate streams once.
It does not load a model or score candidates. Library formula labels are mapped
by original source row with a compact unsigned-short array; all published
counts are recomputed from the order-preserving replay iterators.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import struct
import tempfile
from array import array
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Iterator, Mapping, Sequence

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from SpecEmbedding.utils.structure_library_candidates import MassWindow
from SpecEmbedding.utils.structure_library_replay_inputs import (
    ReplayCandidate,
    ReplayCandidateKey,
    ReplayQueryInput,
    open_structure_library_replay_inputs,
)
from SpecEmbedding.utils.structure_library_validation import ValidationBinding, load_validation_bindings

RAW_VALIDATION_ROWS = 19_429
RETAINED_VALIDATION_ROWS = 19_423
EXCLUDED_VALIDATION_INDICES = (7_686, 7_687, 7_688, 8_464, 8_465, 8_466)
MAX_ORIGINAL_SOURCE_ROWS = 118_008_573
EXPECTED_PHYSICAL_CANDIDATE_ROWS = 17_618_971
L02_PPM = 10.0
L02_ADDUCT_TRANSFORMS = (
    ("[M+H]+", 1.0, -1.007276),
    ("[M+Na]+", 1.0, -22.989218),
)
REPLAY_SQLITE_CACHE_MIB = 63
FORMULA_SCAN_SQLITE_CACHE_MIB = 1
TOTAL_SQLITE_CACHE_MIB = REPLAY_SQLITE_CACHE_MIB + FORMULA_SCAN_SQLITE_CACHE_MIB
FORMULA_CACHE_MAXSIZE = 50_000
CONTEXT_FILE_NAME = "candidate_context.jsonl"
SUMMARY_FILE_NAME = "summary.json"
CONTEXT_SCHEMA_VERSION = 1
FINGERPRINT_PROTOCOL = "length_delimited_sha256_v1"
CONTEXT_FIELDS = (
    "query_id",
    "target_id",
    "official_candidate_count",
    "library_candidate_count",
    "shared_candidate_identity_count",
    "library_target_present",
    "library_target_eligible",
    "library_target_in_window",
    "official_same_formula_competitor_count",
    "library_same_formula_competitor_count",
)
_TRI_FIELDS = (
    "library_target_present",
    "library_target_eligible",
    "library_target_in_window",
)
_TRI_LABELS = ("true", "false", "unknown")
_TARGET_WINDOW_STATES = (
    "all_in_window",
    "partial_in_window",
    "none_in_window",
    "unknown_only",
    "in_window_with_unknown",
    "out_of_window_with_unknown",
)
_MAX_CONTEXT_LINE_BYTES = 16_384
_FILE_HASH_CHUNK_BYTES = 1_048_576
_FORMULA_CODE_OTHER = 1
_FORMULA_CODE_FIRST_TARGET = 2
_UINT16_MAX = 65_535
_CANDIDATE_ROWS_SQL = (
    "SELECT source_row, formula, length(smiles) "
    "FROM candidate_rows ORDER BY source_row"
)


class CandidateContextAuditError(ValueError):
    """Raised when the pinned inputs or replayed candidate context disagree."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CandidateContextAuditError(message)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_text(value: str, *, label: str) -> str:
    normalized = value.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", normalized):
        raise CandidateContextAuditError(f"{label} must be a 64-character SHA-256 hex digest")
    return normalized


def _file_signature(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return (
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns),
    )


def _hash_regular_file(path_value: str | os.PathLike[str], *, label: str) -> tuple[Path, str, int, tuple[int, int, int, int, int]]:
    path = Path(path_value).expanduser()
    try:
        before_info = path.lstat()
    except OSError as error:
        raise CandidateContextAuditError(f"could not inspect {label}: {error}") from error
    if stat.S_ISLNK(before_info.st_mode) or not stat.S_ISREG(before_info.st_mode):
        raise CandidateContextAuditError(f"{label} must be a regular, non-symlink file")
    resolved = path.resolve(strict=True)
    before = _file_signature(resolved)
    digest = hashlib.sha256()
    size = 0
    try:
        with resolved.open("rb") as handle:
            if _file_signature_from_stat(os.fstat(handle.fileno())) != before[:4]:
                raise CandidateContextAuditError(f"{label} changed before hashing")
            while chunk := handle.read(_FILE_HASH_CHUNK_BYTES):
                digest.update(chunk)
                size += len(chunk)
            if _file_signature_from_stat(os.fstat(handle.fileno())) != before[:4]:
                raise CandidateContextAuditError(f"{label} changed while hashing")
    except OSError as error:
        raise CandidateContextAuditError(f"could not hash {label}: {error}") from error
    after = _file_signature(resolved)
    if before != after or size != before[2]:
        raise CandidateContextAuditError(f"{label} changed during hashing")
    return resolved, digest.hexdigest(), size, after


def _file_signature_from_stat(info: os.stat_result) -> tuple[int, int, int, int]:
    return (
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_size),
        int(info.st_mtime_ns),
    )


@lru_cache(maxsize=FORMULA_CACHE_MAXSIZE)
def _formula_from_sanitized_smiles(smiles: str) -> str:
    if not isinstance(smiles, str) or not smiles:
        raise CandidateContextAuditError("candidate SMILES must be nonempty text")
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles, sanitize=True)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise CandidateContextAuditError("RDKit could not sanitize a replayed SMILES")
    try:
        formula = rdMolDescriptors.CalcMolFormula(molecule)
    except (RuntimeError, ValueError) as error:
        raise CandidateContextAuditError("RDKit could not calculate a sanitized molecular formula") from error
    if not isinstance(formula, str) or not formula:
        raise CandidateContextAuditError("RDKit returned an empty molecular formula")
    return formula


def _target_formula_codes(
    bindings: Sequence[ValidationBinding],
) -> tuple[dict[str, int], dict[str, int]]:
    formula_by_query = {
        binding.query_id: _formula_from_sanitized_smiles(binding.target_smiles)
        for binding in bindings
    }
    unique_formulas = sorted(set(formula_by_query.values()))
    formula_codes = {
        formula: _FORMULA_CODE_FIRST_TARGET + index
        for index, formula in enumerate(unique_formulas)
    }
    if formula_codes and max(formula_codes.values()) > _UINT16_MAX:
        raise CandidateContextAuditError("target formula code exceeds unsigned-short capacity")
    code_by_query = {
        query_id: formula_codes[formula]
        for query_id, formula in formula_by_query.items()
    }
    return formula_codes, code_by_query


def _encode_library_formula_rows(
    database_path: str | os.PathLike[str],
    formula_codes: Mapping[str, int],
    *,
    max_source_rows: int,
    expected_candidate_rows: int,
    sqlite_cache_mib: int = FORMULA_SCAN_SQLITE_CACHE_MIB,
) -> tuple[array, int]:
    """Map source-row number to target-formula code using one ordered SQLite scan."""
    if type(max_source_rows) is not int or max_source_rows <= 0:
        raise ValueError("max_source_rows must be a positive integer")
    if type(expected_candidate_rows) is not int or expected_candidate_rows < 0:
        raise ValueError("expected_candidate_rows must be a nonnegative integer")
    if sqlite_cache_mib != FORMULA_SCAN_SQLITE_CACHE_MIB:
        raise CandidateContextAuditError("formula scan cache is fixed at 1 MiB")
    if any(type(code) is not int or not 2 <= code <= _UINT16_MAX for code in formula_codes.values()):
        raise CandidateContextAuditError("target formula codes must fit unsigned-short values 2 and above")
    row_codes = array("H", [0]) * max_source_rows
    if row_codes.itemsize != 2:
        raise CandidateContextAuditError("array('H') must use exactly two bytes per source row")

    path = Path(database_path).expanduser().resolve(strict=True)
    uri = path.as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as error:
        raise CandidateContextAuditError(f"could not open candidate index read-only: {error}") from error
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute(f"PRAGMA cache_size = {-sqlite_cache_mib * 1024}")
        connection.execute("PRAGMA temp_store = FILE")
        if connection.execute("PRAGMA query_only").fetchone() != (1,):
            raise CandidateContextAuditError("formula index connection is not query-only")
        plan_rows = connection.execute(f"EXPLAIN QUERY PLAN {_CANDIDATE_ROWS_SQL}").fetchall()
        plan_text = " ".join(str(value) for row in plan_rows for value in row).upper()
        if "CANDIDATE_ROWS" not in plan_text or "USE TEMP B-TREE" in plan_text:
            raise CandidateContextAuditError("candidate formula scan is not a sequential source-row query")
        row_count = 0
        last_source_row = -1
        max_smiles_characters = 0
        cursor = connection.execute(_CANDIDATE_ROWS_SQL)
        try:
            for source_row, formula, smiles_length in cursor:
                if type(source_row) is not int or not 0 <= source_row < max_source_rows:
                    raise CandidateContextAuditError(
                        f"candidate source_row {source_row!r} is outside 0..{max_source_rows - 1}"
                    )
                if source_row <= last_source_row:
                    raise CandidateContextAuditError("SQLite candidate rows are not source-row ordered")
                if not isinstance(formula, str) or not formula:
                    raise CandidateContextAuditError(f"candidate row {source_row} has no formula")
                if type(smiles_length) is not int or smiles_length <= 0:
                    raise CandidateContextAuditError(f"candidate row {source_row} has invalid SMILES length")
                row_codes[source_row] = formula_codes.get(formula, _FORMULA_CODE_OTHER)
                last_source_row = source_row
                row_count += 1
                max_smiles_characters = max(max_smiles_characters, smiles_length)
        except sqlite3.Error as error:
            raise CandidateContextAuditError(f"candidate formula scan failed: {error}") from error
        finally:
            cursor.close()
        if row_count != expected_candidate_rows:
            raise CandidateContextAuditError(
                f"physical candidate row count mismatch: expected {expected_candidate_rows}, got {row_count}"
            )
        return row_codes, max_smiles_characters
    finally:
        connection.close()


def _formula_code_at(row_codes: array, source_row: int, *, query_id: str) -> int:
    if type(source_row) is not int or not 0 <= source_row < len(row_codes):
        raise CandidateContextAuditError(
            f"library source row {source_row!r} is outside the encoded table for {query_id}"
        )
    code = row_codes[source_row]
    if code == 0:
        raise CandidateContextAuditError(
            f"library source row {source_row} has no formula encoding for {query_id}"
        )
    return int(code)


class _CandidateOrderFingerprint:
    """Length-delimited hash over an arm's ordered query and candidate keys."""

    def __init__(self, arm: str) -> None:
        self._digest = hashlib.sha256()
        self._record("protocol", FINGERPRINT_PROTOCOL, arm)

    def _record(self, tag: str, *values: str) -> None:
        fields = (tag, *values)
        self._digest.update(struct.pack(">I", len(fields)))
        for value in fields:
            encoded = value.encode("utf-8")
            self._digest.update(struct.pack(">Q", len(encoded)))
            self._digest.update(encoded)

    def start_query(
        self,
        *,
        query_id: str,
        target_id: str,
        validation_index: int,
        source_data_row: int,
        neutral_mass: float | None,
        ppm: float,
    ) -> None:
        self._record(
            "query",
            query_id,
            target_id,
            str(validation_index),
            str(source_data_row),
            "none" if neutral_mass is None else float(neutral_mass).hex(),
            float(ppm).hex(),
        )
        if neutral_mass is None:
            self._record("window", "none", "none")
        else:
            window = MassWindow(query_id, neutral_mass, ppm)
            lower, upper = window.bounds
            self._record("window", lower.hex(), upper.hex())

    def candidate(self, *, pool_position: int, source_position: int, identity_2d: str) -> None:
        self._record("candidate", str(pool_position), str(source_position), identity_2d)

    def end_query(self, candidate_count: int) -> None:
        self._record("query_end", str(candidate_count))

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def _count_official_candidates(
    candidates: Iterable[ReplayCandidate],
    *,
    query_id: str,
    target_id: str,
    target_formula_code: int,
    formula_codes: Mapping[str, int],
    fingerprint: _CandidateOrderFingerprint,
) -> tuple[int, int, set[str], int]:
    seen_ids: set[str] = set()
    candidate_count = 0
    same_formula_competitors = 0
    max_smiles_characters = 0
    last_source_position = -1
    for expected_pool_position, candidate in enumerate(candidates):
        if candidate.pool_position != expected_pool_position:
            raise CandidateContextAuditError(f"official pool positions are not contiguous for {query_id}")
        if type(candidate.source_position) is not int or candidate.source_position <= last_source_position:
            raise CandidateContextAuditError(f"official source positions are not increasing for {query_id}")
        if not isinstance(candidate.identity_2d, str) or not candidate.identity_2d:
            raise CandidateContextAuditError(f"official candidate identity is empty for {query_id}")
        if candidate.identity_2d in seen_ids:
            raise CandidateContextAuditError(f"official iterator repeated an I14 identity for {query_id}")
        if not isinstance(candidate.smiles, str) or not candidate.smiles:
            raise CandidateContextAuditError(f"official candidate SMILES is empty for {query_id}")
        seen_ids.add(candidate.identity_2d)
        formula = _formula_from_sanitized_smiles(candidate.smiles)
        code = formula_codes.get(formula, _FORMULA_CODE_OTHER)
        if code == target_formula_code and candidate.identity_2d != target_id:
            same_formula_competitors += 1
        max_smiles_characters = max(max_smiles_characters, len(candidate.smiles))
        fingerprint.candidate(
            pool_position=expected_pool_position,
            source_position=candidate.source_position,
            identity_2d=candidate.identity_2d,
        )
        last_source_position = candidate.source_position
        candidate_count += 1
    return candidate_count, same_formula_competitors, seen_ids, max_smiles_characters


def _count_library_candidate_keys(
    candidates: Iterable[ReplayCandidateKey],
    *,
    query_id: str,
    target_id: str,
    target_formula_code: int,
    official_ids: set[str],
    row_codes: array,
    fingerprint: _CandidateOrderFingerprint,
) -> tuple[int, int, int]:
    candidate_count = 0
    shared_candidate_count = 0
    same_formula_competitors = 0
    shared_seen: set[str] = set()
    last_source_position = -1
    for expected_pool_position, candidate in enumerate(candidates):
        if candidate.pool_position != expected_pool_position:
            raise CandidateContextAuditError(f"library pool positions are not contiguous for {query_id}")
        if type(candidate.source_position) is not int or candidate.source_position <= last_source_position:
            raise CandidateContextAuditError(f"library source rows are not increasing for {query_id}")
        if not isinstance(candidate.identity_2d, str) or not candidate.identity_2d:
            raise CandidateContextAuditError(f"library candidate identity is empty for {query_id}")
        code = _formula_code_at(row_codes, candidate.source_position, query_id=query_id)
        if candidate.identity_2d in official_ids:
            if candidate.identity_2d in shared_seen:
                raise CandidateContextAuditError(f"library iterator repeated a shared I14 identity for {query_id}")
            shared_seen.add(candidate.identity_2d)
            shared_candidate_count += 1
        if code == target_formula_code and candidate.identity_2d != target_id:
            same_formula_competitors += 1
        fingerprint.candidate(
            pool_position=expected_pool_position,
            source_position=candidate.source_position,
            identity_2d=candidate.identity_2d,
        )
        last_source_position = candidate.source_position
        candidate_count += 1
    return candidate_count, shared_candidate_count, same_formula_competitors


def _verify_query_binding(query: ReplayQueryInput, binding: ValidationBinding) -> None:
    pairs = (
        (query.validation_index, binding.validation_index, "validation_index"),
        (query.source_data_row, binding.source_data_row, "source_data_row"),
        (query.query_id, binding.query_id, "query_id"),
        (query.target_smiles, binding.target_smiles, "target_smiles"),
        (query.target_identity_2d, binding.target_identity_2d, "target_identity_2d"),
        (query.neutral_mass, binding.neutral_mass, "neutral_mass"),
    )
    for observed, expected, field in pairs:
        if observed != expected:
            raise CandidateContextAuditError(
                f"raw validation binding {field} mismatch for {binding.query_id}"
            )


def _audit_query(
    query: ReplayQueryInput,
    binding: ValidationBinding,
    *,
    target_formula_code: int,
    formula_codes: Mapping[str, int],
    row_codes: array,
    ppm: float,
    fingerprints: Mapping[str, _CandidateOrderFingerprint],
) -> tuple[dict[str, object], int]:
    _verify_query_binding(query, binding)
    query_id = query.query_id
    target_id = query.target_identity_2d
    for fingerprint in fingerprints.values():
        fingerprint.start_query(
            query_id=query_id,
            target_id=target_id,
            validation_index=query.validation_index,
            source_data_row=query.source_data_row,
            neutral_mass=query.neutral_mass,
            ppm=ppm,
        )

    official_count, official_competitors, official_ids, official_max_smiles = _count_official_candidates(
        query.iter_official_candidates(),
        query_id=query_id,
        target_id=target_id,
        target_formula_code=target_formula_code,
        formula_codes=formula_codes,
        fingerprint=fingerprints["official"],
    )
    if official_count != query.official_expected_distinct_count:
        raise CandidateContextAuditError(f"official candidate count changed for {query_id}")
    if official_count > 256:
        raise CandidateContextAuditError(f"official pool exceeds the protocol maximum for {query_id}")

    library_count, shared_count, library_competitors = _count_library_candidate_keys(
        query.iter_library_candidate_keys(),
        query_id=query_id,
        target_id=target_id,
        target_formula_code=target_formula_code,
        official_ids=official_ids,
        row_codes=row_codes,
        fingerprint=fingerprints["library"],
    )
    expected_library_count = query.library_expected_distinct_count
    if expected_library_count is None:
        if query.neutral_mass is not None or library_count != 0:
            raise CandidateContextAuditError(f"library candidate count is unavailable unexpectedly for {query_id}")
        shared_value = None
        library_competitor_value = None
    else:
        if library_count != expected_library_count:
            raise CandidateContextAuditError(f"library candidate count changed for {query_id}")
        shared_value = shared_count
        library_competitor_value = library_competitors
        if query.shared_candidate_identity_count != shared_value:
            raise CandidateContextAuditError(f"recomputed I14 intersection differs from coverage for {query_id}")
    for arm, count in (("official", official_count), ("library", library_count)):
        fingerprints[arm].end_query(count)

    return {
        "query_id": query_id,
        "target_id": target_id,
        "official_candidate_count": official_count,
        "library_candidate_count": expected_library_count,
        "shared_candidate_identity_count": shared_value,
        "library_target_present": query.library_target_present,
        "library_target_eligible": query.library_target_eligible,
        "library_target_in_window": query.library_target_in_window,
        "official_same_formula_competitor_count": official_competitors,
        "library_same_formula_competitor_count": library_competitor_value,
    }, official_max_smiles


def _tri_label(value: bool | None) -> str:
    return "unknown" if value is None else "true" if value else "false"


def _nonnegative_int_or_none(value: object, *, label: str, allow_none: bool) -> int | None:
    if value is None and allow_none:
        return None
    if type(value) is not int or value < 0:
        raise CandidateContextAuditError(f"{label} must be a nonnegative integer")
    return value


def _validate_context_record(record: object, binding: ValidationBinding, index: int) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise CandidateContextAuditError(f"context row {index} must be an object")
    if tuple(record) != CONTEXT_FIELDS:
        raise CandidateContextAuditError(f"context row {index} has an unsupported field order or field set")
    if record["query_id"] != binding.query_id or record["target_id"] != binding.target_identity_2d:
        raise CandidateContextAuditError(f"context row {index} query/target binding mismatch")
    official_count = _nonnegative_int_or_none(
        record["official_candidate_count"], label=f"row {index} official_candidate_count", allow_none=False,
    )
    library_count = _nonnegative_int_or_none(
        record["library_candidate_count"], label=f"row {index} library_candidate_count", allow_none=True,
    )
    shared_count = _nonnegative_int_or_none(
        record["shared_candidate_identity_count"],
        label=f"row {index} shared_candidate_identity_count",
        allow_none=library_count is None,
    )
    official_competitors = _nonnegative_int_or_none(
        record["official_same_formula_competitor_count"],
        label=f"row {index} official_same_formula_competitor_count",
        allow_none=False,
    )
    library_competitors = _nonnegative_int_or_none(
        record["library_same_formula_competitor_count"],
        label=f"row {index} library_same_formula_competitor_count",
        allow_none=library_count is None,
    )
    if official_count is None or official_competitors is None:
        raise CandidateContextAuditError(f"official context values are unavailable at row {index}")
    if (library_count is None) != (binding.neutral_mass is None):
        raise CandidateContextAuditError(
            f"library count availability differs from the mass window for {binding.query_id}"
        )
    if library_count is None:
        if binding.neutral_mass is not None or shared_count is not None or library_competitors is not None:
            raise CandidateContextAuditError(f"library context is unexpectedly unavailable at row {index}")
    else:
        if shared_count is None or library_competitors is None:
            raise CandidateContextAuditError(f"library context counts are missing at row {index}")
        if shared_count > min(official_count, library_count):
            raise CandidateContextAuditError(f"shared I14 count exceeds a candidate pool at row {index}")
        if library_competitors > library_count:
            raise CandidateContextAuditError(f"library formula competitors exceed its pool at row {index}")
    if official_competitors > official_count:
        raise CandidateContextAuditError(f"official formula competitors exceed its pool at row {index}")

    normalized = dict(record)
    for field in _TRI_FIELDS:
        value = normalized[field]
        if value is not None and type(value) is not bool:
            raise CandidateContextAuditError(f"context row {index} {field} must be true, false, or null")
    if binding.neutral_mass is None and normalized["library_target_in_window"] is not None:
        raise CandidateContextAuditError(f"query without a mass window has in-window status at row {index}")
    if binding.neutral_mass is not None and type(normalized["library_target_in_window"]) is not bool:
        raise CandidateContextAuditError(f"query with a mass window lacks known in-window status at row {index}")
    if normalized["library_target_in_window"] is True:
        if library_count is None or library_count == 0:
            raise CandidateContextAuditError(f"in-window target has no library candidates at row {index}")
        if normalized["library_target_present"] is not True or normalized["library_target_eligible"] is not True:
            raise CandidateContextAuditError(f"in-window target lacks positive presence/eligibility at row {index}")
    return normalized


class _ContextSummary:
    def __init__(self) -> None:
        self.query_count = 0
        self._series: dict[str, list[int]] = {
            field: []
            for field in (
                "official_candidate_count",
                "library_candidate_count",
                "shared_candidate_identity_count",
                "official_same_formula_competitor_count",
                "library_same_formula_competitor_count",
            )
        }
        self._tri_counts = {field: Counter({label: 0 for label in _TRI_LABELS}) for field in _TRI_FIELDS}
        self._window_by_target: dict[str, Counter[str]] = defaultdict(Counter)

    def add(self, record: Mapping[str, Any]) -> None:
        self.query_count += 1
        for field in (
            "official_candidate_count",
            "library_candidate_count",
            "shared_candidate_identity_count",
            "official_same_formula_competitor_count",
            "library_same_formula_competitor_count",
        ):
            value = record[field]
            if value is not None:
                self._series[field].append(int(value))
        for field in _TRI_FIELDS:
            value = record[field]
            self._tri_counts[field][_tri_label(value)] += 1
        self._window_by_target[record["target_id"]][_tri_label(record["library_target_in_window"])] += 1

    def as_dict(self) -> dict[str, Any]:
        count_summaries: dict[str, Any] = {}
        for field, values in self._series.items():
            count_summaries[field] = {
                "queries_with_value": len(values),
                "sum": sum(values),
                "median": median(values) if values else None,
                "zero_queries": sum(value == 0 for value in values),
            }
        tri_counts = {
            field: {label: self._tri_counts[field][label] for label in _TRI_LABELS}
            for field in _TRI_FIELDS
        }
        target_states = Counter({state: 0 for state in _TARGET_WINDOW_STATES})
        known_target_rates: list[float] = []
        for counts in self._window_by_target.values():
            true_count = counts["true"]
            false_count = counts["false"]
            unknown_count = counts["unknown"]
            total = true_count + false_count + unknown_count
            if true_count == total:
                state = "all_in_window"
            elif false_count == total:
                state = "none_in_window"
            elif true_count == 0 and false_count == 0:
                state = "unknown_only"
            elif true_count > 0 and false_count > 0:
                state = "partial_in_window"
            elif true_count > 0:
                state = "in_window_with_unknown"
            else:
                state = "out_of_window_with_unknown"
            target_states[state] += 1
            known = true_count + false_count
            if known:
                known_target_rates.append(true_count / known)
        return {
            "query_count": self.query_count,
            "candidate_and_competitor_counts": count_summaries,
            "tri_state_query_counts": tri_counts,
            "target_identity_coverage": {
                "target_i14_count": len(self._window_by_target),
                "window_state_target_counts": {
                    state: target_states[state] for state in _TARGET_WINDOW_STATES
                },
                "target_balanced_known_query_window_rate": {
                    "rate": (
                        sum(known_target_rates) / len(known_target_rates)
                        if known_target_rates else None
                    ),
                    "known_target_i14_denominator": len(known_target_rates),
                    "unknown_only_target_i14_count": target_states["unknown_only"],
                    "unknown_queries_excluded_from_within_target_rate": tri_counts[
                        "library_target_in_window"
                    ]["unknown"],
                },
            },
        }


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CandidateContextAuditError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _verify_context_readback(
    context_path: Path,
    *,
    expected_sha256: str,
    bindings: Sequence[ValidationBinding],
) -> tuple[str, dict[str, Any]]:
    expected_digest = _sha256_text(expected_sha256, label="expected context SHA-256")
    digest = hashlib.sha256()
    summary = _ContextSummary()
    index = 0
    with context_path.open("rb") as handle:
        while True:
            line = handle.readline(_MAX_CONTEXT_LINE_BYTES + 1)
            if not line:
                break
            if len(line) > _MAX_CONTEXT_LINE_BYTES or not line.endswith(b"\n"):
                raise CandidateContextAuditError(f"context row {index} exceeds its bound or lacks a newline")
            digest.update(line)
            try:
                record = json.loads(line[:-1].decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CandidateContextAuditError(f"context row {index} is invalid JSON") from error
            if index >= len(bindings):
                raise CandidateContextAuditError("context JSONL has more rows than the validation denominator")
            normalized = _validate_context_record(record, bindings[index], index)
            summary.add(normalized)
            index += 1
    observed_digest = digest.hexdigest()
    if observed_digest != expected_digest:
        raise CandidateContextAuditError("context JSONL SHA-256 changed during independent readback")
    if index != len(bindings):
        raise CandidateContextAuditError(
            f"context JSONL row count mismatch: expected {len(bindings)}, observed {index}"
        )
    return observed_digest, summary.as_dict()


def _validate_context_record_shape(record: object, index: int) -> dict[str, Any]:
    if not isinstance(record, Mapping) or tuple(record) != CONTEXT_FIELDS:
        raise CandidateContextAuditError(f"context row {index} has an unsupported field order or field set")
    for field in ("query_id", "target_id"):
        if not isinstance(record[field], str) or not record[field]:
            raise CandidateContextAuditError(f"context row {index} {field} must be nonempty text")
    values: dict[str, int | None] = {}
    for field, allow_none in (
        ("official_candidate_count", False),
        ("library_candidate_count", True),
        ("shared_candidate_identity_count", True),
        ("official_same_formula_competitor_count", False),
        ("library_same_formula_competitor_count", True),
    ):
        values[field] = _nonnegative_int_or_none(
            record[field], label=f"row {index} {field}", allow_none=allow_none,
        )
    official_count = values["official_candidate_count"]
    library_count = values["library_candidate_count"]
    shared_count = values["shared_candidate_identity_count"]
    official_competitors = values["official_same_formula_competitor_count"]
    library_competitors = values["library_same_formula_competitor_count"]
    if official_count is None or official_count > 256 or official_competitors is None:
        raise CandidateContextAuditError(f"context row {index} has invalid official-pool counts")
    if official_competitors > official_count:
        raise CandidateContextAuditError(f"context row {index} official formula competitors exceed its pool")
    for field in _TRI_FIELDS:
        value = record[field]
        if value is not None and type(value) is not bool:
            raise CandidateContextAuditError(f"context row {index} {field} must be true, false, or null")
    if library_count is None:
        if (
            shared_count is not None
            or library_competitors is not None
            or record["library_target_in_window"] is not None
        ):
            raise CandidateContextAuditError(f"context row {index} has inconsistent unavailable library values")
    else:
        if shared_count is None or library_competitors is None:
            raise CandidateContextAuditError(f"context row {index} lacks available library counts")
        if shared_count > min(official_count, library_count):
            raise CandidateContextAuditError(f"context row {index} shared count exceeds a candidate pool")
        if library_competitors > library_count:
            raise CandidateContextAuditError(f"context row {index} library formula competitors exceed its pool")
        if type(record["library_target_in_window"]) is not bool:
            raise CandidateContextAuditError(f"context row {index} lacks known library window status")
    if record["library_target_in_window"] is True:
        if library_count is None or library_count == 0:
            raise CandidateContextAuditError(f"context row {index} marks an empty library as in-window")
        if record["library_target_present"] is not True or record["library_target_eligible"] is not True:
            raise CandidateContextAuditError(f"context row {index} in-window target lacks positive library evidence")
    return dict(record)


def iter_candidate_context(
    context_path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    expected_query_count: int = RETAINED_VALIDATION_ROWS,
) -> Iterator[dict[str, Any]]:
    """Yield a complete digest-bound JSONL context stream.

    The caller must exhaust the iterator; the final digest and exact row count
    are verified at end-of-stream.
    """
    expected_digest = _sha256_text(expected_sha256, label="expected context SHA-256")
    if type(expected_query_count) is not int or expected_query_count < 0:
        raise ValueError("expected_query_count must be a nonnegative integer")
    requested = Path(context_path).expanduser()
    try:
        initial_info = requested.lstat()
    except OSError as error:
        raise CandidateContextAuditError(f"could not inspect candidate context JSONL: {error}") from error
    if stat.S_ISLNK(initial_info.st_mode) or not stat.S_ISREG(initial_info.st_mode):
        raise CandidateContextAuditError("candidate context JSONL must be a regular, non-symlink file")
    path = requested.resolve(strict=True)
    signature = _file_signature(path)
    digest = hashlib.sha256()
    seen_queries: set[str] = set()
    row_count = 0
    try:
        with path.open("rb") as handle:
            if _file_signature_from_stat(os.fstat(handle.fileno())) != signature[:4]:
                raise CandidateContextAuditError("candidate context JSONL changed before reading")
            while True:
                line = handle.readline(_MAX_CONTEXT_LINE_BYTES + 1)
                if not line:
                    break
                if len(line) > _MAX_CONTEXT_LINE_BYTES or not line.endswith(b"\n"):
                    raise CandidateContextAuditError(
                        f"context row {row_count} exceeds its bound or lacks a newline"
                    )
                digest.update(line)
                try:
                    record = json.loads(line[:-1].decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise CandidateContextAuditError(f"context row {row_count} is invalid JSON") from error
                normalized = _validate_context_record_shape(record, row_count)
                query_id = normalized["query_id"]
                if query_id in seen_queries:
                    raise CandidateContextAuditError(f"candidate context repeats query ID {query_id!r}")
                seen_queries.add(query_id)
                row_count += 1
                if row_count > expected_query_count:
                    raise CandidateContextAuditError("candidate context has more rows than expected")
                yield normalized
            if _file_signature_from_stat(os.fstat(handle.fileno())) != signature[:4]:
                raise CandidateContextAuditError("candidate context JSONL changed while reading")
    except OSError as error:
        raise CandidateContextAuditError(f"could not read candidate context JSONL: {error}") from error
    if _file_signature(path) != signature:
        raise CandidateContextAuditError("candidate context JSONL changed after reading")
    if row_count != expected_query_count:
        raise CandidateContextAuditError(
            f"candidate context row count mismatch: expected {expected_query_count}, observed {row_count}"
        )
    if digest.hexdigest() != expected_digest:
        raise CandidateContextAuditError("candidate context JSONL SHA-256 differs from the expected digest")


def _reserve_output_directory(path_value: str | os.PathLike[str]) -> Path:
    requested = Path(path_value).expanduser()
    if not requested.is_absolute() or not requested.name or requested.name in {".", ".."}:
        raise CandidateContextAuditError("output_dir must be a new absolute directory path")
    try:
        parent_info = requested.parent.lstat()
    except OSError as error:
        raise CandidateContextAuditError(f"output_dir parent must already exist: {error}") from error
    if stat.S_ISLNK(parent_info.st_mode) or not stat.S_ISDIR(parent_info.st_mode):
        raise CandidateContextAuditError("output_dir parent must be an existing real directory")
    target = requested.parent.resolve(strict=True) / requested.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite candidate-context output directory: {target}")
    target.mkdir()
    return target


def _publish_summary(output_dir: Path, summary: Mapping[str, Any]) -> Path:
    target = output_dir / SUMMARY_FILE_NAME
    raw = json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    descriptor, name = tempfile.mkstemp(prefix=".summary-", suffix=".tmp", dir=output_dir)
    stage = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(stage, target)
        return target
    finally:
        stage.unlink(missing_ok=True)


def _read_validation_bindings(
    raw_validation_tsv: str | os.PathLike[str],
    *,
    expected_raw_validation_sha256: str,
) -> tuple[Path, str, int, tuple[ValidationBinding, ...]]:
    expected_sha = _sha256_text(expected_raw_validation_sha256, label="expected raw validation SHA-256")
    path, first_sha, first_size, first_signature = _hash_regular_file(
        raw_validation_tsv, label="raw validation TSV",
    )
    if first_sha != expected_sha:
        raise CandidateContextAuditError("raw validation TSV SHA-256 differs from the expected digest")
    transforms = {name: (scale, offset) for name, scale, offset in L02_ADDUCT_TRANSFORMS}
    loaded = load_validation_bindings(
        path,
        adduct_transforms=transforms,
        exclusions=EXCLUDED_VALIDATION_INDICES,
        expected_raw_validation_rows=RAW_VALIDATION_ROWS,
        expected_retained_validation_rows=RETAINED_VALIDATION_ROWS,
        validation_fold="val",
    )
    second_path, second_sha, second_size, second_signature = _hash_regular_file(
        path, label="raw validation TSV after binding",
    )
    if (
        second_path != path
        or second_sha != first_sha
        or second_size != first_size
        or second_signature != first_signature
    ):
        raise CandidateContextAuditError("raw validation TSV changed while bindings were loaded")
    if loaded.excluded_validation_indices != EXCLUDED_VALIDATION_INDICES:
        raise CandidateContextAuditError("raw validation exclusion indices differ from the L02 protocol")
    if loaded.retained_validation_rows != RETAINED_VALIDATION_ROWS:
        raise CandidateContextAuditError("raw validation retained denominator differs from the L02 protocol")
    return path, first_sha, first_size, loaded.rows


def _verify_manifest_binding(
    binding: Any,
    *,
    expected_summary_sha256: str,
    raw_validation_sha256: str,
) -> None:
    if binding.summary_sha256 != _sha256_text(expected_summary_sha256, label="expected summary SHA-256"):
        raise CandidateContextAuditError("coverage summary SHA-256 differs from the requested digest")
    if binding.coverage_scope != "verified_candidate_windows":
        raise CandidateContextAuditError("candidate-context audit requires verified_candidate_windows coverage")
    if binding.ppm != L02_PPM:
        raise CandidateContextAuditError("coverage ppm differs from the fixed L02 10 ppm protocol")
    if binding.input_sha256.get("raw_validation_tsv") != raw_validation_sha256:
        raise CandidateContextAuditError("raw validation TSV SHA-256 differs from the coverage manifest")
    if binding.identity_policies.get("shared_count_identity") != "14-character InChIKey connectivity block":
        raise CandidateContextAuditError("coverage manifest uses an unsupported shared I14 identity policy")
    if binding.identity_policies.get("official_candidates") != binding.identity_policies.get("structure_library"):
        raise CandidateContextAuditError("coverage arms use different structure identity policies")
    if not isinstance(binding.index_recovery, Mapping):
        raise CandidateContextAuditError("coverage manifest lacks verified candidate-window recovery metadata")
    source_rdkit_version = binding.index_recovery.get("rdkit_version")
    if not isinstance(source_rdkit_version, str) or source_rdkit_version != rdBase.rdkitVersion:
        raise CandidateContextAuditError(
            "current RDKit version differs from the pinned candidate-index recovery version"
        )


def _input_binding_record(
    manifest_binding: Any,
    *,
    raw_validation_sha256: str,
    raw_validation_size_bytes: int,
) -> dict[str, Any]:
    return {
        "coverage_run_id": manifest_binding.run_id,
        "coverage_summary_sha256": manifest_binding.summary_sha256,
        "coverage_artifact_sha256": dict(sorted(manifest_binding.artifact_sha256.items())),
        "raw_validation_tsv_sha256": raw_validation_sha256,
        "raw_validation_tsv_size_bytes": raw_validation_size_bytes,
        "validation_protocol": {
            "fold": "val",
            "adduct_transforms": {
                name: [scale, offset] for name, scale, offset in L02_ADDUCT_TRANSFORMS
            },
            "excluded_validation_indices": list(EXCLUDED_VALIDATION_INDICES),
            "expected_raw_validation_rows": RAW_VALIDATION_ROWS,
            "expected_retained_validation_rows": RETAINED_VALIDATION_ROWS,
            "neutral_mass_window_ppm": L02_PPM,
        },
        "identity_policies": dict(sorted(manifest_binding.identity_policies.items())),
        "rdkit_version": rdBase.rdkitVersion,
    }


def run_candidate_context_audit(
    *,
    coverage_run: str | os.PathLike[str],
    expected_summary_sha256: str,
    raw_validation_tsv: str | os.PathLike[str],
    expected_raw_validation_sha256: str,
    output_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Run the fixed L02 candidate-composition pass and publish readback-checked output."""
    expected_summary = _sha256_text(expected_summary_sha256, label="expected summary SHA-256")
    raw_path, raw_sha256, raw_size, bindings = _read_validation_bindings(
        raw_validation_tsv,
        expected_raw_validation_sha256=expected_raw_validation_sha256,
    )
    query_ids = tuple(binding.query_id for binding in bindings)
    if len(query_ids) != RETAINED_VALIDATION_ROWS:
        raise CandidateContextAuditError("retained query ID sequence differs from the fixed L02 denominator")
    output_target = Path(output_dir).expanduser()
    if not output_target.is_absolute() or output_target.exists() or output_target.is_symlink():
        raise FileExistsError(f"output directory must be a new absolute path: {output_target}")

    target_formula_codes, target_formula_code_by_query = _target_formula_codes(bindings)
    fingerprints = {
        arm: _CandidateOrderFingerprint(arm) for arm in ("official", "library")
    }
    generated_summary = _ContextSummary()
    max_official_smiles_characters = 0
    output_path: Path | None = None
    context_sha256: str | None = None
    formula_array_bytes: int | None = None
    library_max_smiles_characters: int | None = None
    input_binding: dict[str, Any] | None = None

    with open_structure_library_replay_inputs(
        coverage_run,
        expected_summary_sha256=expected_summary,
        expected_query_ids=query_ids,
        sqlite_cache_mib=REPLAY_SQLITE_CACHE_MIB,
    ) as replay:
        manifest_binding = replay.manifest_binding
        _verify_manifest_binding(
            manifest_binding,
            expected_summary_sha256=expected_summary,
            raw_validation_sha256=raw_sha256,
        )
        input_binding = _input_binding_record(
            manifest_binding,
            raw_validation_sha256=raw_sha256,
            raw_validation_size_bytes=raw_size,
        )
        row_codes, library_max_smiles_characters = _encode_library_formula_rows(
            replay.run_dir / "structure_library.sqlite",
            target_formula_codes,
            max_source_rows=MAX_ORIGINAL_SOURCE_ROWS,
            expected_candidate_rows=EXPECTED_PHYSICAL_CANDIDATE_ROWS,
            sqlite_cache_mib=FORMULA_SCAN_SQLITE_CACHE_MIB,
        )
        formula_array_bytes = len(row_codes) * row_codes.itemsize
        target_output_dir = _reserve_output_directory(output_target)
        context_path = target_output_dir / CONTEXT_FILE_NAME
        write_digest = hashlib.sha256()
        query_stream = replay.iter_queries()
        with context_path.open("xb") as handle:
            for index, binding in enumerate(bindings):
                try:
                    query = next(query_stream)
                except StopIteration as error:
                    raise CandidateContextAuditError(f"coverage replay is missing query row {index}") from error
                record, official_max = _audit_query(
                    query,
                    binding,
                    target_formula_code=target_formula_code_by_query[binding.query_id],
                    formula_codes=target_formula_codes,
                    row_codes=row_codes,
                    ppm=L02_PPM,
                    fingerprints=fingerprints,
                )
                max_official_smiles_characters = max(max_official_smiles_characters, official_max)
                line = json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8") + b"\n"
                if len(line) > _MAX_CONTEXT_LINE_BYTES:
                    raise CandidateContextAuditError(f"context row {index} exceeds its byte limit")
                handle.write(line)
                write_digest.update(line)
                generated_summary.add(record)
            sentinel = object()
            extra = next(query_stream, sentinel)
            if extra is not sentinel:
                raise CandidateContextAuditError("coverage replay has rows beyond the raw validation denominator")
            handle.flush()
            os.fsync(handle.fileno())
        output_path = context_path
        context_sha256 = write_digest.hexdigest()

        readback_sha256, readback_summary = _verify_context_readback(
            context_path,
            expected_sha256=context_sha256,
            bindings=bindings,
        )
        if readback_sha256 != context_sha256 or readback_summary != generated_summary.as_dict():
            raise CandidateContextAuditError("candidate context readback totals differ from the emitted rows")

    assert output_path is not None and context_sha256 is not None
    assert formula_array_bytes is not None and library_max_smiles_characters is not None
    assert input_binding is not None
    input_sha256 = hashlib.sha256(_canonical_json(input_binding)).hexdigest()
    summary: dict[str, Any] = {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "kind": "structure_library_candidate_context",
        "status": "complete",
        "query_count": len(bindings),
        "expected_query_count": RETAINED_VALIDATION_ROWS,
        "field_order": list(CONTEXT_FIELDS),
        "input_binding": input_binding,
        "input_sha256": input_sha256,
        "context_file": CONTEXT_FILE_NAME,
        "context_sha256": context_sha256,
        "candidate_order_fingerprint_protocol": {
            "name": FINGERPRINT_PROTOCOL,
            "encoding": "UTF-8 fields prefixed by uint64 big-endian byte length; records prefixed by uint32 field count",
            "includes": [
                "arm name",
                "query ID and target I14",
                "validation index and raw source row",
                "neutral-mass window center, ppm, lower and upper bounds",
                "ordered pool position, candidate source position and candidate I14",
                "per-query candidate count, including empty pools",
            ],
            "filesystem_paths_in_digest": False,
        },
        "candidate_order_fingerprints": {
            arm: fingerprints[arm].hexdigest() for arm in ("official", "library")
        },
        "candidate_context_summary": readback_summary,
        "candidate_formula_row_codes": {
            "sqlite_query": _CANDIDATE_ROWS_SQL,
            "source_row_limit": MAX_ORIGINAL_SOURCE_ROWS,
            "physical_candidate_rows": EXPECTED_PHYSICAL_CANDIDATE_ROWS,
            "encoding": {"missing": 0, "other_formula": 1, "target_formulas_start_at": 2},
            "target_formula_count": len(target_formula_codes),
            "array_typecode": "H",
            "array_itemsize_bytes": 2,
            "array_allocated_bytes": formula_array_bytes,
            "sqlite_cache_total_mib": TOTAL_SQLITE_CACHE_MIB,
        },
        "max_smiles_characters": {
            "official_candidates": max_official_smiles_characters,
            "library_candidate_rows": library_max_smiles_characters,
            "measurement": "Python string character count for official SMILES; SQLite length(smiles) for library rows; not graph node or edge count.",
        },
        "execution": {
            "process_workers": 0,
            "rdkit_calls_serial": True,
            "formula_smiles_cache_max_entries": FORMULA_CACHE_MAXSIZE,
            "sqlite_cache_mib": TOTAL_SQLITE_CACHE_MIB,
        },
    }
    summary_path = _publish_summary(output_path.parent, summary)
    summary_file_sha256 = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    return {
        "summary_path": str(summary_path),
        "summary_sha256": summary_file_sha256,
        "context_path": str(output_path),
        "context_sha256": context_sha256,
        "query_count": len(bindings),
        "input_sha256": input_sha256,
    }


__all__ = [
    "CandidateContextAuditError",
    "CONTEXT_FIELDS",
    "MAX_ORIGINAL_SOURCE_ROWS",
    "EXPECTED_PHYSICAL_CANDIDATE_ROWS",
    "iter_candidate_context",
    "_CandidateOrderFingerprint",
    "_ContextSummary",
    "_count_library_candidate_keys",
    "_encode_library_formula_rows",
    "_formula_code_at",
    "_verify_context_readback",
    "run_candidate_context_audit",
]
