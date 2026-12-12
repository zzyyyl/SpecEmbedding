"""Bounded input binding for MassSpecGym v1.5 validation candidate comparisons.

The TSV reader retains only validation labels and metadata. Neutral mass is
computed solely from the supplied precursor m/z and an explicit caller-owned
adduct transform. The official candidate reader streams the source JSON object
and yields one matched candidate pool at a time, preserving source order and
never inserting a target.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from rdkit import Chem, rdBase

from SpecEmbedding.utils.massspecgym_v15 import IDENTITY_POLICY as _IDENTITY_POLICY, molecule_identity

IDENTITY_POLICY = _IDENTITY_POLICY


DEFAULT_MAX_VALIDATION_ROWS = 25_000
DEFAULT_MAX_CSV_FIELD_CHARS = 1_000_000
DEFAULT_MAX_IDENTIFIER_CHARS = 1_024
DEFAULT_MAX_SMILES_CHARS = 4_096
DEFAULT_MAX_ADDUCT_CHARS = 256
DEFAULT_MAX_CANDIDATES_PER_ENTRY = 1_024
DEFAULT_MAX_JSON_STRING_CHARS = 16_384
DEFAULT_JSON_CHUNK_CHARS = 64 * 1024


@dataclass(frozen=True)
class ExcludedValidationRow:
    """A deliberately excluded row, retaining its original TSV coordinates."""

    query_id: str
    source_data_row: int
    validation_index: int


@dataclass(frozen=True)
class ValidationBinding:
    """One retained validation query and its independent evaluation label."""

    query_id: str
    source_data_row: int
    validation_index: int
    target_smiles: str
    target_canonical_smiles: str
    target_identity_2d: str
    precursor_mz: float | None
    adduct: str | None
    neutral_mass: float | None
    neutral_mass_status: str


@dataclass(frozen=True)
class ValidationBindingSet:
    """Bounded validation rows and count receipts from one TSV pass."""

    rows: tuple[ValidationBinding, ...]
    excluded_rows: tuple[ExcludedValidationRow, ...]
    raw_validation_rows: int
    retained_validation_rows: int
    excluded_validation_rows: int
    excluded_validation_indices: tuple[int, ...]
    neutral_mass_status_counts: Mapping[str, int]
    adduct_column_present: bool


@dataclass(frozen=True)
class OfficialCandidate:
    """One source-list element; source_position is the original zero-based slot."""

    source_position: int
    smiles: str
    identity_2d: str | None
    graph_eligible: bool
    identity_retry: bool = False


@dataclass(frozen=True)
class OfficialCandidatePool:
    """One canonical source key and its untouched official candidate ordering."""

    canonical_source_key: str
    source_key: str | None
    validation_bindings: tuple[ValidationBinding, ...]
    candidates: tuple[OfficialCandidate, ...]
    status: str
    target_candidate_positions: tuple[int, ...]
    duplicate_2d_identities: int
    duplicate_strings: int
    invalid_graph_entries: int

    @property
    def target_covered(self) -> bool:
        return bool(self.target_candidate_positions)


def normalize_query_identifier(value: object) -> str:
    """Normalize source identifiers by trimming TSV whitespace only."""

    if value is None:
        raise ValueError("Missing query identifier")
    normalized = str(value).strip()
    if not normalized:
        raise ValueError("Empty query identifier")
    return normalized


def _validate_adduct_transforms(
    transforms: Mapping[str, Sequence[float]],
) -> dict[str, tuple[float, float]]:
    """Validate explicit (scale, offset) neutral-mass transforms."""

    if not isinstance(transforms, Mapping):
        raise TypeError("adduct_transforms must be explicitly supplied as a mapping")
    validated: dict[str, tuple[float, float]] = {}
    for adduct, value in transforms.items():
        if not isinstance(adduct, str) or not adduct or adduct != adduct.strip():
            raise ValueError("Adduct transform keys must be non-empty trimmed strings")
        try:
            if isinstance(value, (str, bytes)) or len(value) != 2:
                raise ValueError(f"Adduct transform for {adduct!r} must be (scale, offset)")
            scale, offset = float(value[0]), float(value[1])
        except TypeError as error:
            raise ValueError(f"Adduct transform for {adduct!r} must be (scale, offset)") from error
        if not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset):
            raise ValueError(f"Invalid adduct transform for {adduct!r}")
        validated[adduct] = scale, offset
    return validated


def _derive_neutral_mass(
    precursor_value: object,
    adduct_value: object,
    transforms: Mapping[str, tuple[float, float]],
) -> tuple[float | None, str, float | None, str | None]:
    """Return mass, status, parsed precursor, and trimmed supplied adduct.

    A configured transform is exactly ``neutral_mass = scale * precursor_mz +
    offset``. This helper has no target-label input, so labels cannot affect
    mass generation.
    """

    precursor_text = "" if precursor_value is None else str(precursor_value).strip()
    if not precursor_text:
        return None, "missing_precursor_mz", None, _normalize_adduct(adduct_value)
    try:
        precursor_mz = float(precursor_text)
    except (TypeError, ValueError):
        return None, "invalid_precursor_mz", None, _normalize_adduct(adduct_value)
    if not math.isfinite(precursor_mz):
        return None, "invalid_precursor_mz", None, _normalize_adduct(adduct_value)
    if precursor_mz <= 0:
        return None, "invalid_precursor_mz", precursor_mz, _normalize_adduct(adduct_value)

    adduct = _normalize_adduct(adduct_value)
    if adduct is None:
        return None, "missing_adduct", precursor_mz, None
    if adduct not in transforms:
        return None, "unknown_adduct", precursor_mz, adduct
    scale, offset = transforms[adduct]
    neutral_mass = scale * precursor_mz + offset
    if not math.isfinite(neutral_mass) or neutral_mass <= 0:
        return None, "invalid_neutral_mass", precursor_mz, adduct
    return neutral_mass, "valid", precursor_mz, adduct


def _normalize_adduct(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _canonical_smiles(smiles: str, *, context: str) -> str:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES for {context}: {smiles!r}")
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot canonicalize SMILES for {context}: {smiles!r}") from error


def _target_properties(smiles: str, *, query_id: str) -> tuple[str, str]:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid validation target for {query_id!r}: {smiles!r}")
    try:
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        identity, _ = molecule_identity(mol)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot derive validation target identity for {query_id!r}") from error
    return canonical, identity


def load_validation_bindings(
    tsv_path: str | Path,
    *,
    adduct_transforms: Mapping[str, Sequence[float]],
    exclusions: Iterable[int] = (),
    expected_raw_validation_rows: int | None = None,
    expected_retained_validation_rows: int | None = None,
    max_validation_rows: int = DEFAULT_MAX_VALIDATION_ROWS,
    max_csv_field_chars: int = DEFAULT_MAX_CSV_FIELD_CHARS,
    max_columns: int = 128,
    max_identifier_chars: int = DEFAULT_MAX_IDENTIFIER_CHARS,
    max_smiles_chars: int = DEFAULT_MAX_SMILES_CHARS,
    max_adduct_chars: int = DEFAULT_MAX_ADDUCT_CHARS,
    identifier_field: str = "identifier",
    target_smiles_field: str = "smiles",
    fold_field: str = "fold",
    precursor_mz_field: str = "precursor_mz",
    adduct_field: str = "adduct",
    validation_fold: str = "val",
) -> ValidationBindingSet:
    """Read and bind only the requested fold from a TSV in one streaming pass.

    Validation indices are zero-based within all raw rows whose fold equals
    ``validation_fold``. ``source_data_row`` is one-based after the TSV header.
    Exclusions are explicit validation indices and are counted before removal.
    Optional expected counts turn known source totals into assertions.
    """

    if max_validation_rows <= 0 or max_columns <= 0 or min(
        max_csv_field_chars, max_identifier_chars, max_smiles_chars, max_adduct_chars
    ) <= 0:
        raise ValueError("All input bounds must be positive")
    if not validation_fold.strip():
        raise ValueError("validation_fold must be non-empty")
    transforms = _validate_adduct_transforms(adduct_transforms)
    exclusion_values = list(exclusions)
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in exclusion_values):
        raise ValueError("Validation exclusions must be non-negative integer indices")
    if len(set(exclusion_values)) != len(exclusion_values):
        raise ValueError("Duplicate validation exclusion indices")
    excluded_indices = tuple(sorted(exclusion_values))
    excluded_set = set(excluded_indices)

    bindings: list[ValidationBinding] = []
    excluded_rows: list[ExcludedValidationRow] = []
    seen_query_ids: set[str] = set()
    status_counts: Counter[str] = Counter()
    raw_validation_rows = 0

    old_field_limit = csv.field_size_limit()
    csv.field_size_limit(max_csv_field_chars)
    try:
        with Path(tsv_path).open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", strict=True)
            fields = reader.fieldnames
            if not fields or len(set(fields)) != len(fields):
                raise ValueError("TSV has missing or duplicate column names")
            if len(fields) > max_columns:
                raise ValueError(f"TSV column count exceeds the configured bound {max_columns}")
            required = {identifier_field, target_smiles_field, fold_field, precursor_mz_field}
            missing = sorted(required - set(fields))
            if missing:
                raise ValueError(f"TSV is missing required columns: {missing}")
            adduct_column_present = adduct_field in fields
            if not adduct_column_present:
                raise ValueError(f"TSV is missing configured adduct column {adduct_field!r}")

            for source_data_row, row in enumerate(reader, start=1):
                if None in row:
                    raise ValueError(f"TSV row {source_data_row} has more fields than its header")
                fold = row.get(fold_field)
                if fold is None:
                    raise ValueError(f"TSV row {source_data_row} has no fold value")
                if fold.strip() != validation_fold:
                    continue

                validation_index = raw_validation_rows
                raw_validation_rows += 1
                if raw_validation_rows > max_validation_rows:
                    raise ValueError(f"Validation rows exceed the configured bound {max_validation_rows}")
                query_id = normalize_query_identifier(row.get(identifier_field))
                if len(query_id) > max_identifier_chars:
                    raise ValueError(f"Query identifier exceeds the configured bound at TSV row {source_data_row}")
                if query_id in seen_query_ids:
                    raise ValueError(f"Duplicate normalized validation query identifier: {query_id!r}")
                seen_query_ids.add(query_id)

                if validation_index in excluded_set:
                    excluded_rows.append(ExcludedValidationRow(query_id, source_data_row, validation_index))
                    continue

                target_smiles = row.get(target_smiles_field) or ""
                if not target_smiles.strip():
                    raise ValueError(f"Missing target SMILES for validation query {query_id!r}")
                if len(target_smiles) > max_smiles_chars:
                    raise ValueError(f"Target SMILES exceeds the configured bound for {query_id!r}")
                canonical, identity = _target_properties(target_smiles, query_id=query_id)
                if len(canonical) > max_smiles_chars:
                    raise ValueError(f"Canonical target SMILES exceeds the configured bound for {query_id!r}")

                raw_adduct = row.get(adduct_field)
                normalized_adduct = _normalize_adduct(raw_adduct)
                if normalized_adduct is not None and len(normalized_adduct) > max_adduct_chars:
                    raise ValueError(f"Adduct exceeds the configured bound for {query_id!r}")
                neutral_mass, status, precursor_mz, normalized_adduct = _derive_neutral_mass(
                    row.get(precursor_mz_field), raw_adduct, transforms
                )
                status_counts[status] += 1
                bindings.append(
                    ValidationBinding(
                        query_id=query_id,
                        source_data_row=source_data_row,
                        validation_index=validation_index,
                        target_smiles=target_smiles,
                        target_canonical_smiles=canonical,
                        target_identity_2d=identity,
                        precursor_mz=precursor_mz,
                        adduct=normalized_adduct,
                        neutral_mass=neutral_mass,
                        neutral_mass_status=status,
                    )
                )
    finally:
        csv.field_size_limit(old_field_limit)

    if any(index >= raw_validation_rows for index in excluded_indices):
        raise ValueError("Validation exclusion index is outside the raw validation split")
    if expected_raw_validation_rows is not None and raw_validation_rows != expected_raw_validation_rows:
        raise ValueError(
            f"Raw validation row count mismatch: expected {expected_raw_validation_rows}, got {raw_validation_rows}"
        )
    expected_retained = raw_validation_rows - len(excluded_indices)
    if expected_retained_validation_rows is not None and len(bindings) != expected_retained_validation_rows:
        raise ValueError(
            "Retained validation row count mismatch: "
            f"expected {expected_retained_validation_rows}, got {len(bindings)}"
        )
    if len(excluded_rows) != len(excluded_indices) or len(bindings) != expected_retained:
        raise ValueError("Validation exclusion accounting is inconsistent")

    return ValidationBindingSet(
        rows=tuple(bindings),
        excluded_rows=tuple(excluded_rows),
        raw_validation_rows=raw_validation_rows,
        retained_validation_rows=len(bindings),
        excluded_validation_rows=len(excluded_rows),
        excluded_validation_indices=excluded_indices,
        neutral_mass_status_counts=dict(sorted(status_counts.items())),
        adduct_column_present=True,
    )


class _BoundedJsonCursor:
    """Small-token JSON cursor for a top-level object of string arrays."""

    def __init__(self, handle, *, chunk_chars: int, max_string_chars: int):
        if chunk_chars <= 0 or max_string_chars <= 0:
            raise ValueError("JSON parser bounds must be positive")
        self.handle = handle
        self.chunk_chars = chunk_chars
        self.max_string_chars = max_string_chars
        self.buffer = ""
        self.position = 0
        self.pending: str | None = None
        self.eof = False

    def _read_char(self) -> str | None:
        if self.position >= len(self.buffer):
            if self.eof:
                return None
            self.buffer = self.handle.read(self.chunk_chars)
            self.position = 0
            if not self.buffer:
                self.eof = True
                return None
        char = self.buffer[self.position]
        self.position += 1
        return char

    def peek(self) -> str | None:
        if self.pending is None:
            self.pending = self._read_char()
        return self.pending

    def get(self) -> str | None:
        if self.pending is not None:
            char = self.pending
            self.pending = None
            return char
        return self._read_char()

    def skip_whitespace(self) -> None:
        while (char := self.peek()) is not None and char in " \t\r\n":
            self.get()

    def expect(self, expected: str) -> None:
        actual = self.get()
        if actual != expected:
            raise ValueError(f"Malformed candidate JSON: expected {expected!r}, got {actual!r}")

    def read_string(self) -> str:
        self.expect('"')
        pieces: list[str] = []
        escaped = False
        length = 0
        while True:
            char = self.get()
            if char is None:
                raise ValueError("Malformed candidate JSON: unterminated string")
            if char == '"' and not escaped:
                break
            pieces.append(char)
            length += 1
            if length > self.max_string_chars:
                raise ValueError(f"Candidate JSON string exceeds bound {self.max_string_chars}")
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
        try:
            value = json.loads('"' + "".join(pieces) + '"')
        except json.JSONDecodeError as error:
            raise ValueError("Malformed escaped string in candidate JSON") from error
        if not isinstance(value, str):
            raise ValueError("Candidate JSON keys and values must be strings")
        return value


def _read_candidate_array(
    cursor: _BoundedJsonCursor,
    *,
    retain: bool,
    max_candidates_per_entry: int,
) -> tuple[str, ...] | None:
    cursor.skip_whitespace()
    cursor.expect("[")
    values: list[str] | None = [] if retain else None
    count = 0
    cursor.skip_whitespace()
    if cursor.peek() == "]":
        cursor.get()
        return tuple() if retain else None
    while True:
        cursor.skip_whitespace()
        if cursor.peek() != '"':
            raise ValueError("Official candidate values must be arrays of SMILES strings")
        value = cursor.read_string()
        count += 1
        if count > max_candidates_per_entry:
            raise ValueError(
                f"Official candidate entry exceeds the configured bound {max_candidates_per_entry}"
            )
        if values is not None:
            values.append(value)
        cursor.skip_whitespace()
        delimiter = cursor.get()
        if delimiter == "]":
            return tuple(values) if values is not None else None
        if delimiter != ",":
            raise ValueError("Malformed candidate JSON array delimiter")


def _candidate_record(source_position: int, smiles: str, *, canonical_source_key: str) -> OfficialCandidate:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return OfficialCandidate(source_position, smiles, None, False)
    try:
        identity, retried = molecule_identity(mol)
    except (RuntimeError, ValueError) as error:
        raise ValueError(
            f"Cannot determine 2D identity for official candidate at {canonical_source_key!r} "
            f"position {source_position}: {smiles!r}"
        ) from error
    return OfficialCandidate(source_position, smiles, identity, True, retried)


def _make_pool(
    canonical_key: str,
    source_key: str | None,
    bindings: tuple[ValidationBinding, ...],
    values: tuple[str, ...],
) -> OfficialCandidatePool:
    if not bindings:
        raise ValueError("Cannot bind an official candidate pool without validation labels")
    target_identities = {binding.target_identity_2d for binding in bindings}
    if len(target_identities) != 1:
        raise ValueError(f"Canonical target source key has inconsistent 2D labels: {canonical_key!r}")
    target_identity = next(iter(target_identities))
    candidates = tuple(
        _candidate_record(position, smiles, canonical_source_key=canonical_key)
        for position, smiles in enumerate(values)
    )
    valid_identities = [candidate.identity_2d for candidate in candidates if candidate.identity_2d is not None]
    target_positions = tuple(
        candidate.source_position
        for candidate in candidates
        if candidate.identity_2d == target_identity
    )
    if source_key is None:
        status = "missing_source_key"
    elif not candidates:
        status = "empty_source_list"
    elif target_positions:
        status = "target_covered"
    else:
        status = "target_not_in_source_list"
    return OfficialCandidatePool(
        canonical_source_key=canonical_key,
        source_key=source_key,
        validation_bindings=bindings,
        candidates=candidates,
        status=status,
        target_candidate_positions=target_positions,
        duplicate_2d_identities=len(valid_identities) - len(set(valid_identities)),
        duplicate_strings=len(values) - len(set(values)),
        invalid_graph_entries=sum(not candidate.graph_eligible for candidate in candidates),
    )


def iter_official_validation_candidate_pools(
    candidate_json_path: str | Path,
    validation_rows: Iterable[ValidationBinding],
    *,
    max_candidates_per_entry: int = DEFAULT_MAX_CANDIDATES_PER_ENTRY,
    max_json_string_chars: int = DEFAULT_MAX_JSON_STRING_CHARS,
    json_chunk_chars: int = DEFAULT_JSON_CHUNK_CHARS,
) -> Iterator[OfficialCandidatePool]:
    """Stream official pools matched by exact published target SMILES key.

    The source file must be a JSON object whose values are arrays of SMILES
    strings. At most one matched pool is retained by this iterator at a time.
    Candidate values keep their official positions, including duplicate and
    graph-ineligible entries. Missing keys, empty lists, and lists without the
    2D target identity are yielded as statuses; no positive is forced.

    Matched pools are yielded in JSON source-key order. Missing-key pools follow
    in first-validation-occurrence order. Callers should publish downstream
    outputs only after exhausting the iterator successfully, since malformed or
    duplicate matching keys can be detected later in the source stream. Canonical
    SMILES is checked for matched keys as an audit field, not used to merge keys.
    """

    if max_candidates_per_entry <= 0:
        raise ValueError("max_candidates_per_entry must be positive")
    grouped: dict[str, list[ValidationBinding]] = defaultdict(list)
    if not isinstance(validation_rows, Sequence):
        validation_rows = tuple(validation_rows)
    if len(validation_rows) > DEFAULT_MAX_VALIDATION_ROWS:
        raise ValueError("Validation bindings exceed the configured row bound")
    for binding in validation_rows:
        # The published file is keyed by its exact target SMILES strings.
        # Canonical SMILES is retained for auditing but never collapses keys:
        # distinct source strings may intentionally have different pools.
        grouped[binding.target_smiles].append(binding)
    if not grouped:
        raise ValueError("At least one retained validation row is required")
    bindings_by_key = {key: tuple(rows) for key, rows in grouped.items()}
    matched: set[str] = set()

    with Path(candidate_json_path).open("r", encoding="utf-8-sig", newline="") as handle:
        cursor = _BoundedJsonCursor(
            handle,
            chunk_chars=json_chunk_chars,
            max_string_chars=max_json_string_chars,
        )
        cursor.skip_whitespace()
        cursor.expect("{")
        cursor.skip_whitespace()
        if cursor.peek() != "}":
            while True:
                cursor.skip_whitespace()
                if cursor.peek() != '"':
                    raise ValueError("Official candidate source must be a JSON object with string keys")
                source_key = cursor.read_string()
                retain = source_key in bindings_by_key
                if retain and source_key in matched:
                    raise ValueError(f"Duplicate official candidate source key: {source_key!r}")
                canonical_key = None
                if retain:
                    canonical_key = _canonical_smiles(source_key, context="official candidate source key")
                    expected_canonical = bindings_by_key[source_key][0].target_canonical_smiles
                    if canonical_key != expected_canonical:
                        raise ValueError(f"Official source-key canonical audit mismatch: {source_key!r}")
                    assert canonical_key is not None
                cursor.skip_whitespace()
                cursor.expect(":")
                values = _read_candidate_array(
                    cursor,
                    retain=retain,
                    max_candidates_per_entry=max_candidates_per_entry,
                )
                if retain:
                    matched.add(source_key)
                    assert values is not None
                    yield _make_pool(canonical_key, source_key, bindings_by_key[source_key], values)

                cursor.skip_whitespace()
                delimiter = cursor.get()
                if delimiter == "}":
                    break
                if delimiter != ",":
                    raise ValueError("Malformed candidate JSON object delimiter")
                cursor.skip_whitespace()
        else:
            cursor.get()

        cursor.skip_whitespace()
        if cursor.peek() is not None:
            raise ValueError("Trailing content after official candidate JSON object")

    for source_key, bindings in bindings_by_key.items():
        if source_key not in matched:
            yield _make_pool(bindings[0].target_canonical_smiles, None, bindings, tuple())
