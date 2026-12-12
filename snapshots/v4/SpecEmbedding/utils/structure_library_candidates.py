"""Stream a frozen structure TSV into a bounded, disk-backed mass-window index.

The index is deliberately limited to candidate generation and coverage. It does
not load spectrum vectors, score candidates, or choose a candidate cap. Source
row ordinals are zero-based among TSV data rows and define stable tie order.

For very large libraries, ``mass_column`` selects an explicit prefilter mode:
the configured source exact-mass column is authoritative for window membership,
and RDKit parses union-window hits, target-key hits, and rows with invalid or
missing source mass or I14. Each parsed row is
checked against the configured mass tolerance; its published key is never used
as candidate identity. Without ``mass_column``, every row is parsed and RDKit
mass is the screening axis. A full RDKit scan of a 118-million-row TSV may be
prohibitively slow. Both modes still read the TSV once. Parseable eligible rows
without an authoritative source mass remain unresolved; known invalid or
ineligible rows are recorded as filtered. Degraded input blocks the
formal-coverage guard.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
import multiprocessing
import os
import re
import sqlite3
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


SCHEMA_VERSION = 1
IDENTITY_POLICY = "standard_inchi_with_recorded_noncanonical_kekule_retry_v1"
MAX_SQLITE_CACHE_MIB = 512
MAX_COMMIT_ROWS = 250_000
MAX_RDKIT_WORKERS = 4
MAX_RDKIT_BATCH_ROWS = 2_048
MAX_RDKIT_PREFETCH_BATCHES = 8
MAX_SOURCE_ROW_BYTES = 1_048_576
MAX_SOURCE_FIELD_CHARS = 1_048_576
DEFAULT_RDKIT_BATCH_ROWS = 256
DEFAULT_RDKIT_PREFETCH_BATCHES = 4
DEFAULT_MAX_SOURCE_ROW_BYTES = 131_072
DEFAULT_MAX_SOURCE_FIELD_CHARS = 65_536
_I14_RE = re.compile(r"^([A-Za-z]{14})(?:-[A-Za-z]{10}-[A-Za-z])?$")
_CANDIDATE_REPRESENTATIVES_SQL = """
    SELECT identity_2d, MIN(source_row) AS source_row
    FROM candidate_rows INDEXED BY candidate_mass_identity_row_idx
    WHERE screening_mass >= ? AND screening_mass <= ?
    GROUP BY identity_2d
"""


class SourceMassMismatchError(ValueError):
    """A parsed row disagrees with the configured authoritative source mass."""


@dataclass(frozen=True)
class MassWindow:
    """One query's positive neutral-mass center and closed ppm window."""

    query_id: str
    neutral_mass: float
    ppm: float

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("query_id must be a nonempty string")
        try:
            neutral_mass = float(self.neutral_mass)
            ppm = float(self.ppm)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("neutral_mass and ppm must be numeric") from error
        if not math.isfinite(neutral_mass) or neutral_mass <= 0:
            raise ValueError("neutral_mass must be finite and positive")
        if not math.isfinite(ppm) or ppm < 0:
            raise ValueError("ppm must be finite and nonnegative")
        object.__setattr__(self, "neutral_mass", neutral_mass)
        object.__setattr__(self, "ppm", ppm)

    @property
    def bounds(self) -> tuple[float, float]:
        fraction = self.ppm / 1_000_000.0
        return self.neutral_mass * (1.0 - fraction), self.neutral_mass * (1.0 + fraction)

    def contains(self, mass: float) -> bool:
        if not math.isfinite(mass):
            return False
        lower, upper = self.bounds
        return lower <= mass <= upper


@dataclass(frozen=True)
class TargetAudit:
    """An evaluation label; query_id may lack a window when precursor is invalid."""

    query_id: str
    smiles: str


@dataclass(frozen=True)
class Candidate:
    source_row: int
    identity_2d: str
    smiles: str
    formula: str
    exact_mass: float
    screening_mass: float
    published_i14: str | None


@dataclass(frozen=True)
class IneligibleSourceMassMismatch:
    """A source-mass discrepancy for a structure excluded by eligibility policy."""

    source_row: int
    source_mass: float
    exact_mass: float
    difference_da: float
    ineligible_reason: str


@dataclass(frozen=True)
class TargetCoverage:
    """Coverage booleans; `in_window` is None when the query has no usable window."""
    query_id: str
    target_identity_2d: str
    target_exact_mass: float
    target_eligible: bool
    target_ineligible_reason: str | None
    has_mass_window: bool
    library_present_count: int
    library_eligible_count: int
    library_in_window_count: int | None
    coverage_status: str
    coverage_method: str
    coverage_unknown: bool

    @property
    def present(self) -> bool:
        return self.library_present_count > 0

    @property
    def eligible(self) -> bool:
        return self.library_eligible_count > 0

    @property
    def in_window(self) -> bool | None:
        if self.library_in_window_count is None:
            return None
        return self.library_in_window_count > 0


@dataclass(frozen=True)
class BuildReport:
    rdkit_version: str
    identity_policy: str
    scan_mode: str
    target_audit_method: str
    smiles_column: str
    mass_column: str | None
    published_i14_column: str | None
    source_mass_tolerance_da: float | None
    query_windows_count: int
    sqlite_cache_mib: int
    commit_rows: int
    source_rows: int
    parsed_rows: int
    skipped_smiles_parse_rows: int
    eligible_rows: int
    candidate_source_rows: int
    malformed_rows: int
    known_invalid_smiles_rows: int
    known_ineligible_rows: int
    unresolved_rows: int
    malformed_by_reason: Mapping[str, int]
    ineligible_by_reason: Mapping[str, int]
    invalid_source_mass_rows: int
    invalid_published_i14_rows: int
    published_i14_mismatch_rows: int
    source_mass_checks: int
    identity_kekule_retries: int
    target_audit_queries: int
    candidate_pool_status: str
    target_coverage_status: str
    formal_ready: bool
    # Defaults keep older report_json payloads readable. None means the older
    # build did not record a TSV byte/field bound.
    rdkit_workers: int = 0
    rdkit_batch_rows: int = 1
    rdkit_prefetch_batches: int = 0
    rdkit_max_in_flight_rows: int = 1
    max_source_row_bytes: int | None = None
    max_source_field_chars: int | None = None
    # Defaults keep older report_json payloads readable.
    ineligible_source_mass_mismatch_rows: int = 0


@dataclass(frozen=True)
class _TargetDescriptor:
    query_id: str
    identity_2d: str
    exact_mass: float
    formula: str
    eligible: bool
    ineligible_reason: str | None
    has_mass_window: bool


@dataclass(frozen=True)
class _ChemistryInput:
    """Small, picklable source payload for one independent RDKit operation."""

    source_row: int
    smiles: str


@dataclass(frozen=True)
class _ChemistryResult:
    """RDKit-only result; all counters and writes stay in the parent process."""

    source_row: int
    status: str
    identity: str | None = None
    identity_kekule_retry: bool = False
    exact_mass: float | None = None
    formula: str | None = None
    ineligible_reason: str | None = None


@dataclass(frozen=True)
class _SourceRowWork:
    """Parent-prepared source metadata paired with an optional worker result."""

    source_row: int
    extra_fields: bool
    short_row: bool
    smiles: str
    raw_i14: object
    published_i14: str | None
    screening_mass: float | None
    is_target_prefilter_hit: bool
    should_parse: bool


class _CsvFieldLimit:
    """Temporarily bound csv's process-global field parser limit."""

    def __init__(self, max_field_chars: int) -> None:
        self.max_field_chars = max_field_chars
        self._previous: int | None = None

    def __enter__(self) -> _CsvFieldLimit:
        self._previous = csv.field_size_limit()
        csv.field_size_limit(self.max_field_chars)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._previous is not None:
            csv.field_size_limit(self._previous)


class _BoundedUtf8Lines:
    """Bound each physical read and each logical TSV record before CSV parses it."""

    def __init__(self, binary_stream, max_record_bytes: int) -> None:
        self._stream = binary_stream
        self._max_record_bytes = max_record_bytes
        self._record_bytes = 0
        self._first_line = True

    def __iter__(self) -> _BoundedUtf8Lines:
        return self

    def begin_record(self) -> None:
        self._record_bytes = 0

    def __next__(self) -> str:
        remaining = self._max_record_bytes - self._record_bytes
        if remaining < 0:
            raise ValueError(f"TSV source record exceeds {self._max_record_bytes} bytes")
        raw_line = self._stream.readline(remaining + 1)
        if not raw_line:
            raise StopIteration
        if len(raw_line) > remaining:
            raise ValueError(f"TSV source record exceeds {self._max_record_bytes} bytes")
        self._record_bytes += len(raw_line)
        line = raw_line.decode("utf-8")
        if self._first_line:
            self._first_line = False
            if line.startswith("\ufeff"):
                line = line[1:]
        return line


def _validate_bounded_workers(
    *,
    rdkit_workers: int,
    rdkit_batch_rows: int,
    rdkit_prefetch_batches: int,
    max_source_row_bytes: int,
    max_source_field_chars: int,
) -> None:
    limits = (
        ("rdkit_workers", rdkit_workers, 0, MAX_RDKIT_WORKERS),
        ("rdkit_batch_rows", rdkit_batch_rows, 1, MAX_RDKIT_BATCH_ROWS),
        ("rdkit_prefetch_batches", rdkit_prefetch_batches, 1, MAX_RDKIT_PREFETCH_BATCHES),
        ("max_source_row_bytes", max_source_row_bytes, 1, MAX_SOURCE_ROW_BYTES),
        ("max_source_field_chars", max_source_field_chars, 1, MAX_SOURCE_FIELD_CHARS),
    )
    for name, value, minimum, maximum in limits:
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")


def _process_chemistry_item(item: _ChemistryInput) -> _ChemistryResult:
    """Run only chemistry operations in a worker; report outcomes without side effects."""
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(item.smiles)
    except Exception:
        mol = None
    if mol is None or mol.GetNumAtoms() == 0:
        return _ChemistryResult(item.source_row, "invalid_smiles")
    try:
        identity, retried = _identity_from_mol(mol)
    except Exception:
        return _ChemistryResult(item.source_row, "identity_error")
    try:
        exact_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
        formula = str(rdMolDescriptors.CalcMolFormula(mol))
        if not math.isfinite(exact_mass) or exact_mass <= 0 or not formula:
            raise ValueError("Invalid RDKit descriptors")
    except Exception:
        return _ChemistryResult(
            item.source_row, "descriptor_error", identity=identity,
            identity_kekule_retry=retried,
        )
    return _ChemistryResult(
        item.source_row,
        "ok",
        identity=identity,
        identity_kekule_retry=retried,
        exact_mass=exact_mass,
        formula=formula,
        ineligible_reason=_ineligible_reason(mol),
    )


def _process_chemistry_batch(items: Sequence[_ChemistryInput]) -> tuple[_ChemistryResult, ...]:
    """Process a bounded batch serially inside one process-pool task."""
    return tuple(_process_chemistry_item(item) for item in items)


def _iter_source_row_batches(
    reader: csv.DictReader,
    bounded_lines: _BoundedUtf8Lines,
    batch_rows: int,
) -> Iterator[list[tuple[int, dict[str | None, object]]]]:
    source_row = 0
    while True:
        batch: list[tuple[int, dict[str | None, object]]] = []
        while len(batch) < batch_rows:
            bounded_lines.begin_record()
            try:
                row = next(reader)
            except StopIteration:
                break
            batch.append((source_row, row))
            source_row += 1
        if not batch:
            return
        yield batch


def _prepare_source_row(
    source_row: int,
    row: dict[str | None, object],
    *,
    smiles_column: str,
    mass_column: str | None,
    published_i14_column: str | None,
    source_mass_mode: bool,
    ranges: list[tuple[float, float]],
    range_starts: list[float],
    target_i14_set: set[str],
) -> _SourceRowWork:
    raw_smiles = row.get(smiles_column)
    raw_i14 = row.get(published_i14_column) if published_i14_column else None
    published_i14 = _normalize_published_i14(raw_i14)
    screening_mass = _parse_source_mass(row.get(mass_column)) if source_mass_mode else None
    in_query_union = (
        screening_mass is not None and _in_any_range(screening_mass, ranges, range_starts)
    )
    is_target_prefilter_hit = source_mass_mode and published_i14 in target_i14_set
    invalid_i14_row = published_i14_column is not None and published_i14 is None
    should_parse = (
        not source_mass_mode or screening_mass is None or in_query_union
        or is_target_prefilter_hit or invalid_i14_row
    )
    smiles = raw_smiles.strip() if isinstance(raw_smiles, str) else ""
    return _SourceRowWork(
        source_row=source_row,
        extra_fields=None in row,
        short_row=any(value is None for key, value in row.items() if key is not None),
        smiles=smiles,
        raw_i14=raw_i14,
        published_i14=published_i14,
        screening_mass=screening_mass,
        is_target_prefilter_hit=is_target_prefilter_hit,
        should_parse=should_parse,
    )


def _identity_from_mol(mol: Chem.Mol) -> tuple[str, bool]:
    """Mirror massspecgym_v15.molecule_identity without its heavy imports."""
    retried = False
    try:
        with rdBase.BlockLogs():
            key = Chem.MolToInchiKey(mol)
    except Chem.KekulizeException:
        kekule = Chem.Mol(mol)
        Chem.Kekulize(kekule, clearAromaticFlags=True, canonical=False)
        with rdBase.BlockLogs():
            key = Chem.MolToInchiKey(kekule)
        retried = True
    if not key:
        raise ValueError("RDKit did not produce an InChIKey")
    block = key.split("-")[0].upper()
    if len(block) != 14 or not block.isalpha():
        raise ValueError("RDKit produced an invalid InChIKey connectivity block")
    return block, retried


def structure_identity_2d(smiles: str) -> str:
    """Return the standard RDKit 2D InChIKey connectivity block for SMILES."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid or empty SMILES")
    return _identity_from_mol(mol)[0]


def _ineligible_reason(mol: Chem.Mol) -> str | None:
    if len(Chem.GetMolFrags(mol)) != 1:
        return "multiple_components"
    if any(atom.GetIsotope() != 0 for atom in mol.GetAtoms()):
        return "isotope_labelled"
    if sum(atom.GetFormalCharge() for atom in mol.GetAtoms()) != 0:
        return "non_neutral"
    return None


def _normalize_published_i14(value: object) -> str | None:
    if value is None:
        return None
    match = _I14_RE.fullmatch(str(value).strip())
    return match.group(1).upper() if match else None


def _parse_source_mass(value: object) -> float | None:
    try:
        mass = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(mass) or mass <= 0:
        return None
    return mass


def _merge_window_bounds(windows: Iterable[MassWindow]) -> list[tuple[float, float]]:
    ranges = sorted(window.bounds for window in windows)
    merged: list[list[float]] = []
    for lower, upper in ranges:
        if merged and lower <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], upper)
        else:
            merged.append([lower, upper])
    return [(lower, upper) for lower, upper in merged]


def _in_any_range(mass: float, ranges: list[tuple[float, float]], starts: list[float]) -> bool:
    index = bisect.bisect_right(starts, mass) - 1
    return index >= 0 and mass <= ranges[index][1]


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", (key, value))


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE candidate_rows (
            source_row INTEGER PRIMARY KEY,
            identity_2d TEXT NOT NULL,
            smiles TEXT NOT NULL,
            formula TEXT NOT NULL,
            exact_mass REAL NOT NULL,
            screening_mass REAL NOT NULL,
            published_i14 TEXT
        );
        CREATE TABLE malformed_rows (
            source_row INTEGER NOT NULL,
            reason TEXT NOT NULL,
            PRIMARY KEY(source_row, reason)
        ) WITHOUT ROWID;
        CREATE TABLE identity_mismatches (
            source_row INTEGER PRIMARY KEY,
            published_i14 TEXT NOT NULL,
            computed_i14 TEXT NOT NULL
        );
        CREATE TABLE ineligible_source_mass_mismatches (
            source_row INTEGER PRIMARY KEY,
            source_mass REAL NOT NULL,
            exact_mass REAL NOT NULL,
            difference_da REAL NOT NULL,
            ineligible_reason TEXT NOT NULL
        );
        CREATE TABLE target_coverage (
            query_id TEXT PRIMARY KEY,
            target_identity_2d TEXT NOT NULL,
            target_exact_mass REAL NOT NULL,
            target_eligible INTEGER NOT NULL,
            target_ineligible_reason TEXT,
            has_mass_window INTEGER NOT NULL,
            library_present_count INTEGER NOT NULL DEFAULT 0,
            library_eligible_count INTEGER NOT NULL DEFAULT 0,
            library_in_window_count INTEGER,
            coverage_unknown INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE query_windows (
            query_id TEXT PRIMARY KEY,
            neutral_mass REAL NOT NULL,
            ppm REAL NOT NULL,
            lower_bound REAL NOT NULL,
            upper_bound REAL NOT NULL
        );
        CREATE TABLE unresolved_rows (
            source_row INTEGER PRIMARY KEY,
            reason TEXT NOT NULL
        );
        """
    )


def build_structure_library_index(
    tsv_path: str | os.PathLike[str],
    database_path: str | os.PathLike[str],
    *,
    smiles_column: str,
    query_windows: Iterable[MassWindow],
    published_i14_column: str | None = None,
    mass_column: str | None = None,
    source_mass_tolerance_da: float | None = None,
    target_audits: Iterable[TargetAudit] = (),
    sqlite_cache_mib: int = 64,
    commit_rows: int = 10_000,
    rdkit_workers: int = 0,
    rdkit_batch_rows: int = DEFAULT_RDKIT_BATCH_ROWS,
    rdkit_prefetch_batches: int = DEFAULT_RDKIT_PREFETCH_BATCHES,
    max_source_row_bytes: int = DEFAULT_MAX_SOURCE_ROW_BYTES,
    max_source_field_chars: int = DEFAULT_MAX_SOURCE_FIELD_CHARS,
) -> BuildReport:
    """Create a new SQLite candidate index from one fixed, configured TSV.

    The TSV is streamed once. The new database path must not already exist and
    is never replaced. ``target_audits`` only populate coverage counters; every
    eligible row in the query-window union enters the pool regardless of the
    target labels. In source-mass mode, the source mass is authoritative for
    screening and must agree with RDKit within the explicitly supplied Da
    tolerance for every parsed row. Published I14 values are normalized and
    compared for audit, but candidate identity always comes from RDKit.
    """
    windows = list(query_windows)
    if not windows:
        raise ValueError("At least one mass window is required")
    window_by_id: dict[str, MassWindow] = {}
    for window in windows:
        if window.query_id in window_by_id:
            raise ValueError(f"Duplicate query_id: {window.query_id}")
        window_by_id[window.query_id] = window
    if not isinstance(smiles_column, str) or not smiles_column:
        raise ValueError("smiles_column must be explicit and nonempty")
    if sqlite_cache_mib < 1 or sqlite_cache_mib > MAX_SQLITE_CACHE_MIB:
        raise ValueError(f"sqlite_cache_mib must be between 1 and {MAX_SQLITE_CACHE_MIB}")
    if commit_rows < 1 or commit_rows > MAX_COMMIT_ROWS:
        raise ValueError(f"commit_rows must be between 1 and {MAX_COMMIT_ROWS}")
    _validate_bounded_workers(
        rdkit_workers=rdkit_workers,
        rdkit_batch_rows=rdkit_batch_rows,
        rdkit_prefetch_batches=rdkit_prefetch_batches,
        max_source_row_bytes=max_source_row_bytes,
        max_source_field_chars=max_source_field_chars,
    )
    source_mass_mode = mass_column is not None
    if source_mass_mode:
        if not isinstance(mass_column, str) or not mass_column:
            raise ValueError("mass_column must be explicit and nonempty")
        if published_i14_column is None or not published_i14_column:
            raise ValueError("Source-mass mode requires an explicit published_i14_column")
        try:
            source_mass_tolerance_da = float(source_mass_tolerance_da)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Source-mass mode requires a finite nonnegative source_mass_tolerance_da") from error
        if not math.isfinite(source_mass_tolerance_da) or source_mass_tolerance_da < 0:
            raise ValueError("Source-mass mode requires a finite nonnegative source_mass_tolerance_da")
    elif source_mass_tolerance_da is not None:
        raise ValueError("source_mass_tolerance_da is only valid with mass_column")
    if published_i14_column is not None and (not isinstance(published_i14_column, str) or not published_i14_column):
        raise ValueError("published_i14_column must be nonempty when configured")
    selected_columns = {smiles_column}
    if mass_column is not None:
        selected_columns.add(mass_column)
    if published_i14_column is not None:
        selected_columns.add(published_i14_column)
    if len(selected_columns) != 1 + int(mass_column is not None) + int(published_i14_column is not None):
        raise ValueError("Configured TSV columns must have distinct names")

    targets = list(target_audits)
    target_by_id: dict[str, _TargetDescriptor] = {}
    targets_by_identity: dict[str, list[_TargetDescriptor]] = defaultdict(list)
    for target in targets:
        if target.query_id in target_by_id:
            raise ValueError(f"Duplicate target audit query_id: {target.query_id}")
        with rdBase.BlockLogs():
            target_mol = Chem.MolFromSmiles(target.smiles)
        if target_mol is None or target_mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid target SMILES for query {target.query_id}")
        target_key, _ = _identity_from_mol(target_mol)
        target_mass = float(rdMolDescriptors.CalcExactMolWt(target_mol))
        target_formula = rdMolDescriptors.CalcMolFormula(target_mol)
        if not math.isfinite(target_mass) or target_mass <= 0 or not target_formula:
            raise ValueError(f"Cannot describe target SMILES for query {target.query_id}")
        target_ineligible_reason = _ineligible_reason(target_mol)
        target = _TargetDescriptor(target.query_id, target_key, target_mass, target_formula,
                                   target_ineligible_reason is None, target_ineligible_reason,
                                   target.query_id in window_by_id)
        target_by_id[target.query_id] = target
        targets_by_identity[target.identity_2d].append(target)

    ranges = _merge_window_bounds(windows)
    range_starts = [lower for lower, _ in ranges]
    target_i14_set = set(targets_by_identity)
    scan_mode = "source_mass_prefilter" if source_mass_mode else "full_rdkit_scan"
    target_method = ("published_i14_prefilter_then_rdkit_identity_check" if source_mass_mode
                     else "full_rdkit_scan")

    source_path = Path(tsv_path)
    database = Path(database_path)
    if database.exists():
        raise FileExistsError(f"Refusing to replace existing candidate index: {database}")

    effective_batch_rows = rdkit_batch_rows if rdkit_workers else 1
    effective_prefetch_batches = rdkit_prefetch_batches if rdkit_workers else 0
    max_in_flight_rows = (
        effective_batch_rows * effective_prefetch_batches if rdkit_workers else 1
    )
    with _CsvFieldLimit(max_source_field_chars), source_path.open("rb") as source_file:
        bounded_lines = _BoundedUtf8Lines(source_file, max_source_row_bytes)
        bounded_lines.begin_record()
        reader = csv.DictReader(bounded_lines, delimiter="\t")
        headers = reader.fieldnames
        if not headers or len(headers) != len(set(headers)):
            raise ValueError("TSV header is missing or contains duplicate names")
        missing = sorted(selected_columns.difference(headers))
        if missing:
            raise ValueError(f"Configured TSV columns are missing: {missing}")
        database.parent.mkdir(parents=True, exist_ok=True)
        with database.open("xb"):
            pass
        conn = sqlite3.connect(database)
        conn.execute(f"PRAGMA cache_size = {-sqlite_cache_mib * 1024}")
        conn.execute("PRAGMA temp_store = FILE")
        conn.execute("PRAGMA synchronous = NORMAL")
        _create_schema(conn)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        _set_meta(conn, "build_status", "building")
        _set_meta(conn, "schema_version", str(SCHEMA_VERSION))
        _set_meta(conn, "rdkit_version", rdBase.rdkitVersion)
        _set_meta(conn, "identity_policy", IDENTITY_POLICY)
        _set_meta(conn, "scan_mode", scan_mode)
        _set_meta(conn, "target_audit_method", target_method)
        _set_meta(conn, "smiles_column", smiles_column)
        _set_meta(conn, "mass_column", mass_column or "")
        _set_meta(conn, "published_i14_column", published_i14_column or "")
        _set_meta(conn, "source_mass_tolerance_da", "" if source_mass_tolerance_da is None
                  else repr(source_mass_tolerance_da))
        for target in target_by_id.values():
            conn.execute(
                "INSERT INTO target_coverage(query_id, target_identity_2d, target_exact_mass, "
                "target_eligible, target_ineligible_reason, has_mass_window, library_in_window_count, "
                "coverage_unknown) VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
                (target.query_id, target.identity_2d, target.exact_mass, int(target.eligible),
                 target.ineligible_reason, int(target.has_mass_window), 0 if target.has_mass_window else None),
            )
        for window in windows:
            lower, upper = window.bounds
            conn.execute(
                "INSERT INTO query_windows(query_id, neutral_mass, ppm, lower_bound, upper_bound) "
                "VALUES (?, ?, ?, ?, ?)",
                (window.query_id, window.neutral_mass, window.ppm, lower, upper),
            )
        conn.commit()

        source_rows = parsed_rows = eligible_rows = candidate_rows = skipped_parse_rows = 0
        source_mass_checks = identity_retries = published_i14_mismatches = 0
        ineligible_source_mass_mismatch_rows = 0
        invalid_source_mass_rows = invalid_published_i14_rows = 0
        malformed_by_reason: Counter[str] = Counter()
        ineligible_by_reason: Counter[str] = Counter()
        target_counts: dict[str, list[int | None]] = {
            query_id: [0, 0, 0 if target.has_mass_window else None, 0]
            for query_id, target in target_by_id.items()
        }
        rows_since_commit = 0
        executor: ProcessPoolExecutor | None = None
        pending_batches: deque[tuple[list[_SourceRowWork], object]] = deque()

        def mark_malformed(row_index: int, reason: str) -> None:
            malformed_by_reason[reason] += 1
            conn.execute("INSERT OR IGNORE INTO malformed_rows(source_row, reason) VALUES (?, ?)",
                         (row_index, reason))

        def mark_unresolved(row_index: int, reason: str) -> None:
            conn.execute("INSERT OR IGNORE INTO unresolved_rows(source_row, reason) VALUES (?, ?)",
                         (row_index, reason))

        def prepare_batch(
            raw_batch: list[tuple[int, dict[str | None, object]]],
        ) -> tuple[list[_SourceRowWork], tuple[_ChemistryInput, ...]]:
            work_batch = [
                _prepare_source_row(
                    source_row,
                    row,
                    smiles_column=smiles_column,
                    mass_column=mass_column,
                    published_i14_column=published_i14_column,
                    source_mass_mode=source_mass_mode,
                    ranges=ranges,
                    range_starts=range_starts,
                    target_i14_set=target_i14_set,
                )
                for source_row, row in raw_batch
            ]
            chemistry_inputs = tuple(
                _ChemistryInput(work.source_row, work.smiles)
                for work in work_batch if work.should_parse and work.smiles
            )
            return work_batch, chemistry_inputs

        def check_results(
            chemistry_inputs: Sequence[_ChemistryInput],
            chemistry_results: Sequence[_ChemistryResult],
        ) -> dict[int, _ChemistryResult]:
            expected_rows = tuple(item.source_row for item in chemistry_inputs)
            actual_rows = tuple(result.source_row for result in chemistry_results)
            if actual_rows != expected_rows:
                raise RuntimeError("RDKit worker results do not match submitted source-row order")
            return {result.source_row: result for result in chemistry_results}

        def process_source_batch(
            work_batch: Sequence[_SourceRowWork],
            chemistry_results: Sequence[_ChemistryResult],
        ) -> None:
            nonlocal source_rows, parsed_rows, eligible_rows, candidate_rows, skipped_parse_rows
            nonlocal source_mass_checks, identity_retries, published_i14_mismatches
            nonlocal invalid_source_mass_rows, invalid_published_i14_rows, rows_since_commit
            nonlocal ineligible_source_mass_mismatch_rows
            chemistry_inputs = tuple(
                _ChemistryInput(work.source_row, work.smiles)
                for work in work_batch if work.should_parse and work.smiles
            )
            results_by_row = check_results(chemistry_inputs, chemistry_results)

            for work in work_batch:
                source_row = work.source_row
                rows_since_commit += 1
                source_rows += 1
                if work.extra_fields:
                    mark_malformed(source_row, "extra_tsv_fields")
                    mark_unresolved(source_row, "extra_tsv_fields")
                if work.short_row:
                    mark_malformed(source_row, "short_tsv_row")
                    mark_unresolved(source_row, "short_tsv_row")

                published_i14 = work.published_i14
                if published_i14_column and published_i14 is None:
                    invalid_published_i14_rows += 1
                    mark_malformed(source_row, "invalid_published_i14")
                screening_mass = work.screening_mass
                if source_mass_mode and screening_mass is None:
                    invalid_source_mass_rows += 1
                    mark_malformed(source_row, "invalid_source_mass")

                if not work.should_parse:
                    skipped_parse_rows += 1
                else:
                    parsed_rows += 1
                    if not work.smiles:
                        mark_malformed(source_row, "missing_smiles")
                        if work.is_target_prefilter_hit:
                            for target in targets_by_identity[published_i14]:
                                target_counts[target.query_id][3] = 1
                    else:
                        result = results_by_row[source_row]
                        if result.status == "invalid_smiles":
                            mark_malformed(source_row, "invalid_smiles")
                            if work.is_target_prefilter_hit:
                                for target in targets_by_identity[published_i14]:
                                    target_counts[target.query_id][3] = 1
                        elif result.status == "identity_error":
                            mark_malformed(source_row, "identity_error")
                            mark_unresolved(source_row, "identity_error")
                            if work.is_target_prefilter_hit:
                                for target in targets_by_identity[published_i14]:
                                    target_counts[target.query_id][3] = 1
                        elif result.status == "descriptor_error":
                            mark_malformed(source_row, "descriptor_error")
                            mark_unresolved(source_row, "descriptor_error")
                            if result.identity is None:
                                raise RuntimeError("RDKit worker omitted identity on descriptor failure")
                            identity_retries += int(result.identity_kekule_retry)
                            for target in targets_by_identity.get(result.identity, ()):
                                target_counts[target.query_id][3] = 1
                        elif result.status == "ok":
                            identity = result.identity
                            exact_mass = result.exact_mass
                            formula = result.formula
                            ineligible_reason = result.ineligible_reason
                            if identity is None or exact_mass is None or formula is None:
                                raise RuntimeError("RDKit worker returned an incomplete chemistry result")
                            identity_retries += int(result.identity_kekule_retry)

                            if source_mass_mode:
                                if screening_mass is not None:
                                    source_mass_checks += 1
                                    difference = abs(screening_mass - exact_mass)
                                    if difference > source_mass_tolerance_da:
                                        if ineligible_reason is None:
                                            raise SourceMassMismatchError(
                                                f"Source mass mismatch at data row {source_row}: "
                                                f"source={screening_mass:.12g}, RDKit={exact_mass:.12g}, "
                                                f"difference={difference:.12g} Da exceeds "
                                                f"{source_mass_tolerance_da:.12g} Da"
                                            )
                                        conn.execute(
                                            "INSERT INTO ineligible_source_mass_mismatches("
                                            "source_row, source_mass, exact_mass, difference_da, "
                                            "ineligible_reason) VALUES (?, ?, ?, ?, ?)",
                                            (source_row, screening_mass, exact_mass, difference,
                                             ineligible_reason),
                                        )
                                        ineligible_source_mass_mismatch_rows += 1
                            else:
                                screening_mass = exact_mass

                            if published_i14 is not None and published_i14 != identity:
                                published_i14_mismatches += 1
                                conn.execute(
                                    "INSERT INTO identity_mismatches(source_row, published_i14, computed_i14) "
                                    "VALUES (?, ?, ?)", (source_row, published_i14, identity),
                                )

                            if ineligible_reason is None:
                                eligible_rows += 1
                                if source_mass_mode and screening_mass is None:
                                    mark_unresolved(source_row, "eligible_structure_without_source_mass")
                            else:
                                ineligible_by_reason[ineligible_reason] += 1

                            for target in targets_by_identity.get(identity, ()):
                                counts = target_counts[target.query_id]
                                counts[0] += 1
                                if ineligible_reason is None:
                                    counts[1] += 1
                                    if counts[2] is not None:
                                        if screening_mass is None:
                                            counts[3] = 1
                                        elif window_by_id[target.query_id].contains(screening_mass):
                                            counts[2] += 1

                            if (ineligible_reason is None and screening_mass is not None
                                    and _in_any_range(screening_mass, ranges, range_starts)):
                                conn.execute(
                                    "INSERT INTO candidate_rows(source_row, identity_2d, smiles, formula, exact_mass, "
                                    "screening_mass, published_i14) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                    (source_row, identity, work.smiles, formula, exact_mass, screening_mass,
                                     str(work.raw_i14) if work.raw_i14 is not None else None),
                                )
                                candidate_rows += 1
                        else:
                            raise RuntimeError(f"RDKit worker returned unknown status: {result.status!r}")

                if rows_since_commit >= commit_rows:
                    conn.commit()
                    rows_since_commit = 0

        try:
            if rdkit_workers:
                executor = ProcessPoolExecutor(
                    max_workers=rdkit_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                )
            raw_batches = _iter_source_row_batches(reader, bounded_lines, effective_batch_rows)
            if executor is None:
                for raw_batch in raw_batches:
                    work_batch, chemistry_inputs = prepare_batch(raw_batch)
                    chemistry_results = _process_chemistry_batch(chemistry_inputs)
                    process_source_batch(work_batch, chemistry_results)
            else:
                for raw_batch in raw_batches:
                    work_batch, chemistry_inputs = prepare_batch(raw_batch)
                    future = executor.submit(_process_chemistry_batch, chemistry_inputs)
                    pending_batches.append((work_batch, future))
                    if len(pending_batches) >= effective_prefetch_batches:
                        ready_work, ready_future = pending_batches.popleft()
                        process_source_batch(ready_work, ready_future.result())
                while pending_batches:
                    ready_work, ready_future = pending_batches.popleft()
                    process_source_batch(ready_work, ready_future.result())

            conn.commit()
            conn.execute(
                "CREATE INDEX candidate_mass_identity_row_idx "
                "ON candidate_rows(screening_mass, identity_2d, source_row)"
            )
            for query_id, counts in target_counts.items():
                conn.execute(
                    "UPDATE target_coverage SET library_present_count=?, library_eligible_count=?, "
                    "library_in_window_count=?, coverage_unknown=? WHERE query_id=?",
                    (*counts, query_id),
                )

            malformed_rows = int(conn.execute("SELECT COUNT(DISTINCT source_row) FROM malformed_rows").fetchone()[0])
            unresolved_rows = int(conn.execute("SELECT COUNT(*) FROM unresolved_rows").fetchone()[0])
            known_invalid_smiles_rows = (
                malformed_by_reason.get("missing_smiles", 0)
                + malformed_by_reason.get("invalid_smiles", 0)
            )
            known_ineligible_rows = sum(ineligible_by_reason.values())
            candidate_pool_status = "degraded" if unresolved_rows else "complete"
            target_unknown = any(counts[3] for counts in target_counts.values())
            target_shape_or_identity_error = any(malformed_by_reason.get(name, 0) for name in (
                "identity_error", "descriptor_error", "short_tsv_row", "extra_tsv_fields",
            ))
            target_degraded = bool(target_unknown or target_shape_or_identity_error
                                   or (source_mass_mode and published_i14_mismatches))
            target_coverage_status = ("unavailable" if not targets else
                                      "degraded" if target_degraded else "complete")
            formal_ready = (bool(targets) and candidate_pool_status == "complete"
                            and target_coverage_status == "complete")
            report = BuildReport(
                rdkit_version=rdBase.rdkitVersion,
                identity_policy=IDENTITY_POLICY,
                scan_mode=scan_mode,
                target_audit_method=target_method,
                smiles_column=smiles_column,
                mass_column=mass_column,
                published_i14_column=published_i14_column,
                source_mass_tolerance_da=source_mass_tolerance_da,
                query_windows_count=len(windows),
                sqlite_cache_mib=sqlite_cache_mib,
                commit_rows=commit_rows,
                rdkit_workers=rdkit_workers,
                rdkit_batch_rows=effective_batch_rows,
                rdkit_prefetch_batches=effective_prefetch_batches,
                rdkit_max_in_flight_rows=max_in_flight_rows,
                max_source_row_bytes=max_source_row_bytes,
                max_source_field_chars=max_source_field_chars,
                source_rows=source_rows,
                parsed_rows=parsed_rows,
                skipped_smiles_parse_rows=skipped_parse_rows,
                eligible_rows=eligible_rows,
                candidate_source_rows=candidate_rows,
                malformed_rows=malformed_rows,
                known_invalid_smiles_rows=known_invalid_smiles_rows,
                known_ineligible_rows=known_ineligible_rows,
                unresolved_rows=unresolved_rows,
                malformed_by_reason=dict(sorted(malformed_by_reason.items())),
                ineligible_by_reason=dict(sorted(ineligible_by_reason.items())),
                invalid_source_mass_rows=invalid_source_mass_rows,
                invalid_published_i14_rows=invalid_published_i14_rows,
                published_i14_mismatch_rows=published_i14_mismatches,
                source_mass_checks=source_mass_checks,
                identity_kekule_retries=identity_retries,
                target_audit_queries=len(targets),
                candidate_pool_status=candidate_pool_status,
                target_coverage_status=target_coverage_status,
                formal_ready=formal_ready,
                ineligible_source_mass_mismatch_rows=ineligible_source_mass_mismatch_rows,
            )
            _set_meta(conn, "build_status", "complete")
            _set_meta(conn, "report_json", json.dumps(asdict(report), sort_keys=True))
            conn.commit()
            return report
        except Exception as error:
            conn.rollback()
            _set_meta(conn, "build_status", "failed")
            _set_meta(conn, "failure_type", type(error).__name__)
            _set_meta(conn, "failure_message", str(error))
            conn.commit()
            raise
        finally:
            if executor is not None:
                for _, future in pending_batches:
                    future.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
            conn.close()


class StructureLibraryIndex:
    """Read-only candidate and target-coverage access to a completed index."""

    def __init__(self, database_path: str | os.PathLike[str], *, sqlite_cache_mib: int = 64):
        if sqlite_cache_mib < 1 or sqlite_cache_mib > MAX_SQLITE_CACHE_MIB:
            raise ValueError(f"sqlite_cache_mib must be between 1 and {MAX_SQLITE_CACHE_MIB}")
        path = Path(database_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        uri = path.as_uri() + "?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True)
        self._conn.execute("PRAGMA query_only = ON")
        self._conn.execute(f"PRAGMA cache_size = {-sqlite_cache_mib * 1024}")
        self._conn.execute("PRAGMA temp_store = FILE")
        self._closed = False
        metadata = dict(self._conn.execute("SELECT key, value FROM metadata"))
        if metadata.get("build_status") != "complete":
            self.close()
            raise ValueError(f"Candidate index is not complete: {metadata.get('build_status', 'unknown')}")
        report_data = json.loads(metadata["report_json"])
        self.report = BuildReport(**report_data)

    def __enter__(self) -> StructureLibraryIndex:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._conn.close()
            self._closed = True

    def validate_window_registration(self, window: MassWindow) -> tuple[float, float]:
        """Verify a query's exact registered mass bounds and return them."""
        return self._registered_window_bounds(window)

    def iter_candidate_keys(self, window: MassWindow) -> Iterator[tuple[int, str]]:
        """Yield ``(source_row, identity_2d)`` representatives in source order.

        The source-mass index covers every selected field, so coverage-only
        consumers avoid fetching SMILES, formula, and exact-mass payloads by
        random primary-key lookups. The shared representative subquery is the
        same one used by :meth:`iter_candidates`.
        """
        lower, upper = self._registered_window_bounds(window)
        query = f"""
            SELECT source_row, identity_2d
            FROM ({_CANDIDATE_REPRESENTATIVES_SQL}) AS first_rows
            ORDER BY source_row
        """
        for source_row, identity_2d in self._conn.execute(query, (lower, upper)):
            yield int(source_row), str(identity_2d)

    def iter_candidates(self, window: MassWindow) -> Iterator[Candidate]:
        """Yield one candidate per RDKit connectivity ID in source-row order."""
        lower, upper = self._registered_window_bounds(window)
        query = f"""
            SELECT c.source_row, c.identity_2d, c.smiles, c.formula, c.exact_mass,
                   c.screening_mass, c.published_i14
            FROM ({_CANDIDATE_REPRESENTATIVES_SQL}) AS first_rows
            JOIN candidate_rows AS c ON c.source_row = first_rows.source_row
            ORDER BY c.source_row
        """
        cursor = self._conn.execute(query, (lower, upper))
        for row in cursor:
            yield Candidate(*row)

    def get_candidates_by_source_rows(
        self,
        window: MassWindow,
        source_rows: Iterable[int],
    ) -> tuple[Candidate, ...]:
        """Read selected rows without replaying a mass-window candidate pool.

        The primary-key lookup also checks each row's mass-window membership.
        Callers should supply source rows emitted by :meth:`iter_candidates`,
        which performs first-representative deduplication. Results preserve
        the caller's source-row order. The input is intended for bounded
        shortlists, not complete candidate pools.
        """
        requested = tuple(source_rows)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in requested):
            raise ValueError("source_rows must contain nonnegative integers")
        if len(set(requested)) != len(requested):
            raise ValueError("source_rows must be unique")
        if not requested:
            self._registered_window_bounds(window)
            return ()

        lower, upper = self._registered_window_bounds(window)
        selected: dict[int, Candidate] = {}
        max_rows_per_query = 400
        for offset in range(0, len(requested), max_rows_per_query):
            batch = requested[offset : offset + max_rows_per_query]
            placeholders = ",".join("?" for _ in batch)
            query = f"""
                SELECT c.source_row, c.identity_2d, c.smiles, c.formula, c.exact_mass,
                       c.screening_mass, c.published_i14
                FROM candidate_rows AS c
                WHERE c.source_row IN ({placeholders})
                  AND c.screening_mass >= ? AND c.screening_mass <= ?
                ORDER BY c.source_row
            """
            parameters = (*batch, lower, upper)
            for row in self._conn.execute(query, parameters):
                candidate = Candidate(*row)
                selected[candidate.source_row] = candidate

        missing = [source_row for source_row in requested if source_row not in selected]
        if missing:
            raise ValueError(
                f"source rows are outside query {window.query_id}'s mass window or absent: {missing[:5]}"
            )
        return tuple(selected[source_row] for source_row in requested)

    def _registered_window_bounds(self, window: MassWindow) -> tuple[float, float]:
        if self._closed:
            raise RuntimeError("Candidate index is closed")
        lower, upper = window.bounds
        registered = self._conn.execute(
            "SELECT neutral_mass, ppm, lower_bound, upper_bound FROM query_windows WHERE query_id=?",
            (window.query_id,),
        ).fetchone()
        if registered is None:
            raise KeyError(f"Query window was not indexed: {window.query_id}")
        if (window.neutral_mass, window.ppm, lower, upper) != tuple(float(value) for value in registered):
            raise ValueError(f"Query window does not match indexed bounds: {window.query_id}")
        return lower, upper

    def target_coverage(self, query_id: str) -> TargetCoverage:
        if self._closed:
            raise RuntimeError("Candidate index is closed")
        row = self._conn.execute(
            "SELECT query_id, target_identity_2d, target_exact_mass, target_eligible, "
            "target_ineligible_reason, has_mass_window, library_present_count, library_eligible_count, "
            "library_in_window_count, coverage_unknown FROM target_coverage WHERE query_id=?",
            (query_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"No target coverage record for query: {query_id}")
        return TargetCoverage(
            row[0], row[1], float(row[2]), bool(row[3]), row[4], bool(row[5]),
            int(row[6]), int(row[7]), None if row[8] is None else int(row[8]),
            self.report.target_coverage_status, self.report.target_audit_method, bool(row[9]),
        )

    def iter_ineligible_source_mass_mismatches(self) -> Iterator[IneligibleSourceMassMismatch]:
        """Yield disk-backed mass discrepancies for known ineligible source rows.

        Older indexes predate this additive audit table and yield no rows.
        """
        if self._closed:
            raise RuntimeError("Candidate index is closed")
        table = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='ineligible_source_mass_mismatches'"
        ).fetchone()
        if table is None:
            return
        cursor = self._conn.execute(
            "SELECT source_row, source_mass, exact_mass, difference_da, ineligible_reason "
            "FROM ineligible_source_mass_mismatches ORDER BY source_row"
        )
        for row in cursor:
            yield IneligibleSourceMassMismatch(
                int(row[0]), float(row[1]), float(row[2]), float(row[3]), row[4]
            )

    def require_formal_coverage(self) -> None:
        """Fail closed when pool or target coverage cannot be reported formally."""
        if not self.report.formal_ready:
            raise RuntimeError(
                "Formal coverage is unavailable: "
                f"candidate_pool_status={self.report.candidate_pool_status}, "
                f"target_coverage_status={self.report.target_coverage_status}, "
                f"target_audit_method={self.report.target_audit_method}"
            )
