"""Forward-only, digest-bound raw spectra for validation replay.

The reader binds each retained validation spectrum to its raw MassSpecGym v1.5
TSV row. It keeps only one bounded peak array pair at a time and exposes no
target SMILES or other target text to the scoring path.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from SpecEmbedding.utils.structure_library_paired_scoring import ScoringQueryContext
from SpecEmbedding.utils.structure_library_validation import (
    _derive_neutral_mass,
    _validate_adduct_transforms,
    normalize_query_identifier,
)

DEFAULT_MAX_LINE_BYTES = 1_048_576
DEFAULT_MAX_RAW_PEAKS = 65_536
DEFAULT_MAX_COLUMNS = 128
DEFAULT_MAX_IDENTIFIER_CHARS = 1_024
DEFAULT_MAX_ADDUCT_CHARS = 256
_HASH_BLOCK_BYTES = 4 * 1024 * 1024
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")
_END_OF_STREAM = object()


class ValidationSpectrumError(ValueError):
    """A raw validation spectrum stream failed its binding or data checks."""


class SpectrumStreamIncompleteError(ValidationSpectrumError):
    """The raw source was not exhausted before a successful context exit."""


@dataclass(frozen=True)
class ValidationSpectrumInput:
    """One retained, label-free spectrum and its raw validation coordinates."""

    query: ScoringQueryContext
    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float

    def to_matchms(self):
        """Build a historical-compatible Spectrum without target metadata."""

        from matchms import Spectrum

        return Spectrum(
            mz=self.mz,
            intensities=self.intensity,
            metadata={"precursor_mz": self.precursor_mz},
            metadata_harmonization=False,
        )


@dataclass(frozen=True)
class ValidationSpectrumStats:
    """Exact row accounting available after successful source exhaustion."""

    source_rows: int
    raw_validation_rows: int
    retained_validation_rows: int
    excluded_validation_rows: int
    sha256: str


def _strict_int(value: object, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _strict_sha256(value: object) -> str:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError("expected_sha256 must be a 64-character SHA-256 hex digest")
    return value.lower()


def _file_signature(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns),
    )


def _same_open_file_state(
    handle_signature: tuple[int, int, int, int, int],
    path_signature: tuple[int, int, int, int, int],
) -> bool:
    """Compare stable file identity fields shared by Windows path/fd stats."""

    # Windows exposes creation-time data through stat on some Python builds;
    # compare the portable open-handle identity fields here and check the full
    # path signature separately before and after each pass.
    return handle_signature[:4] == path_signature[:4]


def _path_signature(path: Path, *, label: str) -> tuple[int, int, int, int, int]:
    try:
        link_info = path.lstat()
    except FileNotFoundError as error:
        raise ValidationSpectrumError(f"missing {label}: {path}") from error
    if stat.S_ISLNK(link_info.st_mode) or not stat.S_ISREG(link_info.st_mode):
        raise ValidationSpectrumError(f"{label} must be a regular, non-symlink file: {path}")
    return _file_signature(link_info)


def _hash_handle(handle) -> tuple[str, int, tuple[int, int, int, int, int]]:
    digest = hashlib.sha256()
    byte_count = 0
    while block := handle.read(_HASH_BLOCK_BYTES):
        byte_count += len(block)
        digest.update(block)
    return digest.hexdigest(), byte_count, _file_signature(os.fstat(handle.fileno()))


class _BoundedUtf8Lines:
    """Bound one logical TSV record while allowing quoted physical newlines."""

    def __init__(self, handle, *, max_record_bytes: int) -> None:
        self.handle = handle
        self.max_record_bytes = max_record_bytes
        self.record_bytes = 0
        self.digest = hashlib.sha256()
        self.byte_count = 0
        self.physical_lines = 0
        self.first_line = True

    def __iter__(self) -> _BoundedUtf8Lines:
        return self

    def begin_record(self) -> None:
        self.record_bytes = 0

    def __next__(self) -> str:
        remaining = self.max_record_bytes - self.record_bytes
        raw = self.handle.readline(remaining + 1)
        if not raw:
            raise StopIteration
        if len(raw) > remaining:
            raise ValidationSpectrumError(
                f"TSV logical record exceeds max_line_bytes={self.max_record_bytes}"
            )
        self.record_bytes += len(raw)
        self.digest.update(raw)
        self.byte_count += len(raw)
        self.physical_lines += 1
        try:
            line = raw.decode("utf-8-sig" if self.first_line else "utf-8")
        except UnicodeDecodeError as error:
            raise ValidationSpectrumError(
                f"TSV physical line {self.physical_lines} is not valid UTF-8"
            ) from error
        self.first_line = False
        return line


def _next_csv_row(reader, *, max_line_bytes: int, label: str) -> list[str] | None:
    """Apply a parser field cap only while one bounded record is decoded."""

    old_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max_line_bytes)
        try:
            return next(reader)
        except StopIteration:
            return None
        except csv.Error as error:
            raise ValidationSpectrumError(f"malformed TSV {label}: {error}") from error
    finally:
        csv.field_size_limit(old_limit)


def _parse_peak_array(value: object, *, field: str, query_id: str, max_peaks: int) -> np.ndarray:
    if not isinstance(value, str) or not value.strip():
        raise ValidationSpectrumError(f"query {query_id!r} has empty {field}")
    if value.count(",") + 1 > max_peaks:
        raise ValidationSpectrumError(
            f"query {query_id!r} exceeds max_raw_peaks={max_peaks} in {field}"
        )
    start = 0
    while start <= len(value):
        end = value.find(",", start)
        if end < 0:
            end = len(value)
        token = value[start:end].strip()
        if not token:
            raise ValidationSpectrumError(f"query {query_id!r} has an empty value in {field}")
        try:
            parsed = float(token)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValidationSpectrumError(
                f"query {query_id!r} has malformed numeric data in {field}"
            ) from error
        if not math.isfinite(parsed):
            raise ValidationSpectrumError(f"query {query_id!r} has non-finite {field}")
        if end == len(value):
            break
        start = end + 1

    # Keep the exact parser used by the historical v1.5 preparation path.
    array = np.fromstring(value, dtype=np.float64, sep=",")
    if array.size == 0 or not np.isfinite(array).all():
        raise ValidationSpectrumError(f"query {query_id!r} has invalid {field}")
    return array


class ValidationSpectrumInputs:
    """Context-managed, one-pass iterator over retained validation spectra."""

    def __init__(
        self,
        raw_tsv: str | os.PathLike[str],
        *,
        expected_sha256: str,
        expected_total_source_rows: int,
        expected_raw_validation_rows: int,
        expected_query_ids: Sequence[str],
        excluded_validation_indices: Iterable[int],
        adduct_transforms: Mapping[str, Sequence[float]],
        identifier_field: str = "identifier",
        fold_field: str = "fold",
        validation_fold: str = "val",
        precursor_mz_field: str = "precursor_mz",
        adduct_field: str = "adduct",
        spectrum_mz_field: str = "mzs",
        spectrum_intensity_field: str = "intensities",
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        max_raw_peaks: int = DEFAULT_MAX_RAW_PEAKS,
        max_columns: int = DEFAULT_MAX_COLUMNS,
        max_identifier_chars: int = DEFAULT_MAX_IDENTIFIER_CHARS,
        max_adduct_chars: int = DEFAULT_MAX_ADDUCT_CHARS,
    ) -> None:
        self.path = Path(raw_tsv)
        self.expected_sha256 = _strict_sha256(expected_sha256)
        self.expected_total_source_rows = _strict_int(
            expected_total_source_rows, name="expected_total_source_rows"
        )
        self.expected_raw_validation_rows = _strict_int(
            expected_raw_validation_rows, name="expected_raw_validation_rows"
        )
        self.max_line_bytes = _strict_int(max_line_bytes, name="max_line_bytes", minimum=1)
        self.max_raw_peaks = _strict_int(max_raw_peaks, name="max_raw_peaks", minimum=1)
        self.max_columns = _strict_int(max_columns, name="max_columns", minimum=1)
        self.max_identifier_chars = _strict_int(
            max_identifier_chars, name="max_identifier_chars", minimum=1
        )
        self.max_adduct_chars = _strict_int(max_adduct_chars, name="max_adduct_chars", minimum=1)
        if not isinstance(validation_fold, str) or not validation_fold.strip():
            raise ValueError("validation_fold must be a non-empty string")
        self.validation_fold = validation_fold.strip()
        self._fields = {
            "identifier": identifier_field,
            "fold": fold_field,
            "precursor_mz": precursor_mz_field,
            "adduct": adduct_field,
            "mz": spectrum_mz_field,
            "intensity": spectrum_intensity_field,
        }
        if any(not isinstance(name, str) or not name for name in self._fields.values()):
            raise ValueError("configured TSV field names must be non-empty strings")
        if len(set(self._fields.values())) != len(self._fields):
            raise ValueError("configured TSV field names must be distinct")
        self._adduct_transforms = _validate_adduct_transforms(adduct_transforms)

        raw_exclusions = list(excluded_validation_indices)
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in raw_exclusions
        ):
            raise ValueError("excluded_validation_indices must contain non-negative integers")
        if len(set(raw_exclusions)) != len(raw_exclusions):
            raise ValueError("excluded_validation_indices contains duplicates")
        self.excluded_validation_indices = tuple(sorted(raw_exclusions))
        if any(index >= self.expected_raw_validation_rows for index in self.excluded_validation_indices):
            raise ValueError("excluded_validation_indices contains an index outside raw validation")
        self._excluded_index_set = set(self.excluded_validation_indices)

        if isinstance(expected_query_ids, (str, bytes)):
            raise ValueError("expected_query_ids must be a sequence of identifiers")
        normalized_ids: list[str] = []
        for query_id in expected_query_ids:
            normalized = normalize_query_identifier(query_id)
            if len(normalized) > self.max_identifier_chars:
                raise ValueError("an expected query ID exceeds max_identifier_chars")
            normalized_ids.append(normalized)
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("expected_query_ids contains duplicate identifiers")
        if len(normalized_ids) + len(self.excluded_validation_indices) != self.expected_raw_validation_rows:
            raise ValueError(
                "expected raw validation rows must equal retained IDs plus excluded indices"
            )
        if self.expected_total_source_rows < self.expected_raw_validation_rows:
            raise ValueError("expected_total_source_rows is smaller than raw validation rows")
        self.expected_query_ids = tuple(normalized_ids)

        self._signature: tuple[int, int, int, int, int] | None = None
        self._handle = None
        self._active = False
        self._started = False
        self._complete = False
        self._stats: ValidationSpectrumStats | None = None

    @property
    def stats(self) -> ValidationSpectrumStats | None:
        """Return final exact counts after the iterator reaches validated EOF."""

        return self._stats

    def __enter__(self) -> ValidationSpectrumInputs:
        if self._active or self._started:
            raise ValidationSpectrumError("a validation spectrum reader can be entered only once")
        before_path = _path_signature(self.path, label="raw validation TSV")
        try:
            handle = self.path.open("rb")
        except OSError as error:
            raise ValidationSpectrumError(f"could not open raw validation TSV: {error}") from error
        try:
            opened_signature = _file_signature(os.fstat(handle.fileno()))
            if not _same_open_file_state(opened_signature, before_path):
                raise ValidationSpectrumError("raw validation TSV changed before opening")
            actual_sha256, byte_count, after_hash = _hash_handle(handle)
            if not _same_open_file_state(after_hash, before_path) or byte_count != before_path[2]:
                raise ValidationSpectrumError("raw validation TSV changed while hashing")
            after_path = _path_signature(self.path, label="raw validation TSV")
            if after_path != before_path:
                raise ValidationSpectrumError("raw validation TSV path changed while hashing")
            if actual_sha256 != self.expected_sha256:
                raise ValidationSpectrumError(
                    f"raw validation TSV SHA-256 mismatch: expected {self.expected_sha256}, "
                    f"got {actual_sha256}"
                )
            handle.seek(0)
        except BaseException:
            handle.close()
            raise
        self._signature = before_path
        self._handle = handle
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        handle = self._handle
        self._handle = None
        self._active = False
        if handle is not None:
            handle.close()
        if exc_type is None and not self._complete:
            raise SpectrumStreamIncompleteError(
                "validation spectrum stream exited before exact source exhaustion"
            )
        return False

    def iter_spectra(
        self,
        *,
        expected_contexts: Iterable[ScoringQueryContext] | None = None,
    ) -> Iterator[ValidationSpectrumInput]:
        """Yield retained spectra in source order and verify the final raw row.

        When supplied, ``expected_contexts`` is an ordered label-free replay
        axis. Every retained row must match its query ID, zero-based validation
        index, one-based source data row, and derived observed neutral mass.
        """

        if not self._active or self._handle is None:
            raise ValidationSpectrumError("use iter_spectra() inside a reader context")
        if self._started:
            raise ValidationSpectrumError("validation spectrum input is a single-use stream")
        self._started = True
        return self._iter_spectra(expected_contexts=expected_contexts)

    def _iter_spectra(
        self,
        *,
        expected_contexts: Iterable[ScoringQueryContext] | None,
    ) -> Iterator[ValidationSpectrumInput]:
        assert self._handle is not None
        assert self._signature is not None
        lines = _BoundedUtf8Lines(self._handle, max_record_bytes=self.max_line_bytes)
        reader = csv.reader(lines, delimiter="\t", strict=True)
        lines.begin_record()
        header = _next_csv_row(reader, max_line_bytes=self.max_line_bytes, label="header")
        if header is None:
            raise ValidationSpectrumError("raw validation TSV is empty")
        if not header or any(not name for name in header) or len(set(header)) != len(header):
            raise ValidationSpectrumError("raw validation TSV has missing or duplicate column names")
        if len(header) > self.max_columns:
            raise ValidationSpectrumError(f"raw validation TSV exceeds max_columns={self.max_columns}")
        missing = sorted(set(self._fields.values()) - set(header))
        if missing:
            raise ValidationSpectrumError(f"raw validation TSV is missing required columns: {missing}")
        field_index = {name: index for index, name in enumerate(header)}
        id_index = field_index[self._fields["identifier"]]
        fold_index = field_index[self._fields["fold"]]
        precursor_index = field_index[self._fields["precursor_mz"]]
        adduct_index = field_index[self._fields["adduct"]]
        mz_index = field_index[self._fields["mz"]]
        intensity_index = field_index[self._fields["intensity"]]

        contexts = iter(expected_contexts) if expected_contexts is not None else None
        source_rows = 0
        validation_rows = 0
        excluded_rows = 0
        retained_index = 0
        seen_validation_ids: set[str] = set()

        while True:
            lines.begin_record()
            row = _next_csv_row(reader, max_line_bytes=self.max_line_bytes, label="record")
            if row is None:
                break
            if not row:
                continue
            source_rows += 1
            if source_rows > self.expected_total_source_rows:
                raise ValidationSpectrumError("raw validation TSV has extra source rows")
            if len(row) != len(header):
                raise ValidationSpectrumError(
                    f"raw validation TSV data row {source_rows} has {len(row)} fields; "
                    f"expected {len(header)}"
                )
            fold_value = row[fold_index]
            if not fold_value.strip():
                raise ValidationSpectrumError(f"raw TSV data row {source_rows} has an empty fold")
            if fold_value.strip() != self.validation_fold:
                continue

            validation_index = validation_rows
            validation_rows += 1
            if validation_rows > self.expected_raw_validation_rows:
                raise ValidationSpectrumError("raw validation TSV has extra validation-fold rows")
            query_id = normalize_query_identifier(row[id_index])
            if len(query_id) > self.max_identifier_chars:
                raise ValidationSpectrumError(
                    f"query ID at source data row {source_rows} exceeds its configured bound"
                )
            if query_id in seen_validation_ids:
                raise ValidationSpectrumError(f"duplicate validation query ID: {query_id!r}")
            seen_validation_ids.add(query_id)

            if validation_index in self._excluded_index_set:
                excluded_rows += 1
                continue
            if retained_index >= len(self.expected_query_ids):
                raise ValidationSpectrumError("raw validation TSV yielded an unexpected retained query")
            expected_query_id = self.expected_query_ids[retained_index]
            if query_id != expected_query_id:
                raise ValidationSpectrumError(
                    f"validation query order/identifier mismatch at index {validation_index}: "
                    f"expected {expected_query_id!r}, got {query_id!r}"
                )

            neutral_mass, mass_status, precursor_mz, adduct = _derive_neutral_mass(
                row[precursor_index], row[adduct_index], self._adduct_transforms
            )
            if precursor_mz is None or not math.isfinite(precursor_mz) or precursor_mz <= 0:
                raise ValidationSpectrumError(
                    f"query {query_id!r} requires an explicit finite positive precursor_mz"
                )
            if adduct is not None and len(adduct) > self.max_adduct_chars:
                raise ValidationSpectrumError(f"query {query_id!r} exceeds max_adduct_chars")
            if mass_status == "invalid_neutral_mass":
                raise ValidationSpectrumError(f"query {query_id!r} has an invalid neutral mass")

            mz = _parse_peak_array(
                row[mz_index], field=self._fields["mz"], query_id=query_id, max_peaks=self.max_raw_peaks
            )
            intensity = _parse_peak_array(
                row[intensity_index],
                field=self._fields["intensity"],
                query_id=query_id,
                max_peaks=self.max_raw_peaks,
            )
            if mz.size != intensity.size:
                raise ValidationSpectrumError(
                    f"query {query_id!r} has mismatched m/z and intensity peak counts"
                )
            if np.any(mz[1:] < mz[:-1]):
                raise ValidationSpectrumError(
                    f"query {query_id!r} has m/z peaks outside Matchms's required sorted range"
                )
            if float(intensity.max()) <= 0:
                raise ValidationSpectrumError(
                    f"query {query_id!r} has intensities outside the historical v1.5 range"
                )

            query = ScoringQueryContext(
                query_id=query_id,
                validation_index=validation_index,
                source_data_row=source_rows,
                neutral_mass=neutral_mass,
            )
            if contexts is not None:
                expected_context = next(contexts, _END_OF_STREAM)
                if expected_context is _END_OF_STREAM:
                    raise ValidationSpectrumError("expected query context stream ended early")
                if not isinstance(expected_context, ScoringQueryContext):
                    raise ValidationSpectrumError(
                        "expected_contexts must yield ScoringQueryContext instances"
                    )
                if expected_context != query:
                    raise ValidationSpectrumError(
                        f"raw TSV query context mismatch for {query_id!r}: "
                        f"expected {expected_context!r}, got {query!r}"
                    )

            retained_index += 1
            # Drop the parsed TSV row before yielding so target text from
            # unrelated columns is not retained while the scorer runs.
            del row
            yield ValidationSpectrumInput(
                query=query,
                mz=mz,
                intensity=intensity,
                precursor_mz=precursor_mz,
            )

        if source_rows != self.expected_total_source_rows:
            raise ValidationSpectrumError(
                f"source row count mismatch: expected {self.expected_total_source_rows}, got {source_rows}"
            )
        if validation_rows != self.expected_raw_validation_rows:
            raise ValidationSpectrumError(
                "raw validation row count mismatch: "
                f"expected {self.expected_raw_validation_rows}, got {validation_rows}"
            )
        if excluded_rows != len(self.excluded_validation_indices):
            raise ValidationSpectrumError("excluded validation row accounting is inconsistent")
        if retained_index != len(self.expected_query_ids):
            raise ValidationSpectrumError(
                f"retained validation row count mismatch: expected {len(self.expected_query_ids)}, "
                f"got {retained_index}"
            )
        if contexts is not None and next(contexts, _END_OF_STREAM) is not _END_OF_STREAM:
            raise ValidationSpectrumError("expected query context stream has extra entries")

        stream_sha256 = lines.digest.hexdigest()
        if lines.byte_count != self._signature[2] or stream_sha256 != self.expected_sha256:
            raise ValidationSpectrumError("raw validation TSV bytes changed during spectrum replay")
        handle_signature = _file_signature(os.fstat(self._handle.fileno()))
        path_signature = _path_signature(self.path, label="raw validation TSV")
        if not _same_open_file_state(handle_signature, self._signature) or path_signature != self._signature:
            raise ValidationSpectrumError("raw validation TSV changed during spectrum replay")

        self._stats = ValidationSpectrumStats(
            source_rows=source_rows,
            raw_validation_rows=validation_rows,
            retained_validation_rows=retained_index,
            excluded_validation_rows=excluded_rows,
            sha256=stream_sha256,
        )
        self._complete = True


def open_validation_spectra(
    raw_tsv: str | os.PathLike[str],
    *,
    expected_sha256: str,
    expected_total_source_rows: int,
    expected_raw_validation_rows: int,
    expected_query_ids: Sequence[str],
    excluded_validation_indices: Iterable[int],
    adduct_transforms: Mapping[str, Sequence[float]],
    identifier_field: str = "identifier",
    fold_field: str = "fold",
    validation_fold: str = "val",
    precursor_mz_field: str = "precursor_mz",
    adduct_field: str = "adduct",
    spectrum_mz_field: str = "mzs",
    spectrum_intensity_field: str = "intensities",
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    max_raw_peaks: int = DEFAULT_MAX_RAW_PEAKS,
    max_columns: int = DEFAULT_MAX_COLUMNS,
    max_identifier_chars: int = DEFAULT_MAX_IDENTIFIER_CHARS,
    max_adduct_chars: int = DEFAULT_MAX_ADDUCT_CHARS,
) -> ValidationSpectrumInputs:
    """Create a bounded reader; use it as a context manager and exhaust it."""

    return ValidationSpectrumInputs(
        raw_tsv,
        expected_sha256=expected_sha256,
        expected_total_source_rows=expected_total_source_rows,
        expected_raw_validation_rows=expected_raw_validation_rows,
        expected_query_ids=expected_query_ids,
        excluded_validation_indices=excluded_validation_indices,
        adduct_transforms=adduct_transforms,
        identifier_field=identifier_field,
        fold_field=fold_field,
        validation_fold=validation_fold,
        precursor_mz_field=precursor_mz_field,
        adduct_field=adduct_field,
        spectrum_mz_field=spectrum_mz_field,
        spectrum_intensity_field=spectrum_intensity_field,
        max_line_bytes=max_line_bytes,
        max_raw_peaks=max_raw_peaks,
        max_columns=max_columns,
        max_identifier_chars=max_identifier_chars,
        max_adduct_chars=max_adduct_chars,
    )
