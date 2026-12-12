from __future__ import annotations

import argparse
import bisect
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, BinaryIO

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from SpecEmbedding.utils.structure_library_candidates import (
    MassWindow,
    _BoundedUtf8Lines,
    _identity_from_mol,
    _ineligible_reason,
    _merge_window_bounds,
    _parse_source_mass,
)


SOURCE_SIZE = 11_355_464_997
SOURCE_ROWS = 118_008_573
SOURCE_SHA256 = "435f66135f1d22c4dfe01611c97e55c1f7cf67ad1d5d74db40f43179864b7e60"
SOURCE_HEADER = ("smiles", "formula", "mass", "inchi_key_2D")
EXPECTED_UNRESOLVED = 51
EXPECTED_WINDOWS = 19_423
EXPECTED_TARGETS = 3_182
MAX_SOURCE_ROW_BYTES = 131_072


class HashingReader:
    """Hash the original TSV bytes as the bounded line reader consumes them."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def readline(self, size: int = -1) -> bytes:
        value = self._stream.readline(size)
        self.digest.update(value)
        self.bytes_read += len(value)
        return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(stat_result: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    )


def load_index_inputs(database: Path, expected_sha256: str) -> tuple[dict[int, str], list[MassWindow], set[str]]:
    initial = database.stat()
    if sha256_file(database) != expected_sha256:
        raise ValueError("Stage SQLite SHA-256 does not match the supplied digest")

    uri = f"{database.resolve().as_uri()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA cache_size=-4096")
        unresolved_rows = list(connection.execute(
            "SELECT source_row, reason FROM unresolved_rows ORDER BY source_row"
        ))
        window_rows = list(connection.execute(
            "SELECT query_id, neutral_mass, ppm FROM query_windows ORDER BY query_id"
        ))
        target_rows = list(connection.execute(
            "SELECT DISTINCT target_identity_2d FROM target_coverage ORDER BY target_identity_2d"
        ))
    finally:
        connection.close()
    final = database.stat()
    if file_identity(initial) != file_identity(final):
        raise ValueError("Stage SQLite changed during its read")

    unresolved = {int(source_row): str(reason) for source_row, reason in unresolved_rows}
    windows = [MassWindow(*row) for row in window_rows]
    targets = {str(row[0]) for row in target_rows}
    if (
        len(unresolved_rows) != EXPECTED_UNRESOLVED
        or len(unresolved) != EXPECTED_UNRESOLVED
        or len(windows) != EXPECTED_WINDOWS
        or len({window.query_id for window in windows}) != EXPECTED_WINDOWS
        or len(targets) != EXPECTED_TARGETS
        or any(not identity or len(identity) != 14 for identity in targets)
    ):
        raise ValueError("Stage SQLite has an unexpected v2 audit scope")
    return unresolved, windows, targets


def inspect_unresolved_rows(
    source: Path,
    expected_sha256: str,
    expected_index_sha256: str,
    database: Path,
) -> dict[str, Any]:
    unresolved, windows, target_ids = load_index_inputs(database, expected_index_sha256)
    ranges = _merge_window_bounds(windows)
    starts = [bounds[0] for bounds in ranges]

    initial = source.stat()
    if initial.st_size != SOURCE_SIZE:
        raise ValueError("PubChem source size does not match the pinned release")

    csv.field_size_limit(65_536)
    receipts: list[dict[str, object]] = []
    data_row = 0
    source_digest = hashlib.sha256()
    bytes_read = 0
    with source.open("rb", buffering=1024 * 1024) as raw_stream:
        hashing_reader = HashingReader(raw_stream)
        lines = _BoundedUtf8Lines(hashing_reader, MAX_SOURCE_ROW_BYTES)
        reader = csv.reader(lines, delimiter="\t", strict=True)
        names = tuple(next(reader))
        if names != SOURCE_HEADER:
            raise ValueError("PubChem source header does not match the pinned release")

        while True:
            lines.begin_record()
            values = next(reader, None)
            if values is None:
                break
            if not values:
                continue
            if len(values) != len(SOURCE_HEADER):
                raise ValueError(f"Unexpected source row shape at row {data_row}")

            reason = unresolved.get(data_row)
            if reason is not None:
                smiles, formula, published_mass, published_key = values
                with rdBase.BlockLogs():
                    molecule = Chem.MolFromSmiles(smiles)
                if molecule is None or not molecule.GetNumAtoms():
                    raise ValueError(f"Unexpectedly invalid parsed row {data_row}")

                eligibility_failure = _ineligible_reason(molecule)
                local_mass = float(rdMolDescriptors.CalcExactMolWt(molecule))
                mass = _parse_source_mass(published_mass)
                axis_mass = mass if mass is not None else local_mass
                interval = bisect.bisect_right(starts, axis_mass) - 1
                in_union = interval >= 0 and axis_mass <= ranges[interval][1]
                try:
                    key, retried = _identity_from_mol(molecule)
                    error = None
                except Exception as exc:
                    key, retried = None, False
                    error = f"{type(exc).__name__}: {exc}"

                if (reason == "identity_error") != (error is not None):
                    raise ValueError(f"Unable to reproduce the indexed identity error at row {data_row}")
                if reason == "eligible_structure_without_source_mass" and (
                    mass is not None or eligibility_failure is not None
                ):
                    raise ValueError(f"Unable to reproduce the indexed missing-mass reason at row {data_row}")

                receipts.append(
                    {
                        "source_row": data_row,
                        "reason": reason,
                        "source_smiles": smiles,
                        "published_formula": formula,
                        "published_mass_text": published_mass,
                        "published_i14": published_key,
                        "rdkit_identity": key,
                        "rdkit_exact_mass": local_mass,
                        "rdkit_formula": rdMolDescriptors.CalcMolFormula(molecule),
                        "identity_retry": retried,
                        "identity_error": error,
                        "structure_ineligible_reason": eligibility_failure,
                        "screen_mass_value_or_rdkit_if_missing_in_union": in_union,
                        "published_i14_is_target": published_key[:14].strip() in target_ids,
                        "computed_i14_is_target": key in target_ids,
                    }
                )
            data_row += 1

        source_digest = hashing_reader.digest
        bytes_read = hashing_reader.bytes_read
        final = source.stat()

    if data_row != SOURCE_ROWS:
        raise ValueError(f"PubChem source row count changed: expected {SOURCE_ROWS}, read {data_row}")
    if len(receipts) != len(unresolved):
        raise ValueError("Not all indexed unresolved rows were found during the source scan")
    if bytes_read != SOURCE_SIZE:
        raise ValueError(f"PubChem source byte count changed: expected {SOURCE_SIZE}, read {bytes_read}")
    if source_digest.hexdigest() != expected_sha256:
        raise ValueError("PubChem source SHA-256 does not match the pinned release")
    if file_identity(initial) != file_identity(final):
        raise ValueError("PubChem source file changed during the scan")

    categories = Counter(
        (record["reason"], record["structure_ineligible_reason"], record["screen_mass_value_or_rdkit_if_missing_in_union"])
        for record in receipts
    )
    return {
        "source_rows": data_row,
        "unresolved": len(receipts),
        "rdkit_version": rdBase.rdkitVersion,
        "categories": [
            {"reason": key[0], "ineligible": key[1], "mass_in_union": key[2], "count": count}
            for key, count in categories.items()
        ],
        "published_i14_target_links": sum(bool(record["published_i14_is_target"]) for record in receipts),
        "computed_i14_target_links": sum(bool(record["computed_i14_is_target"]) for record in receipts),
        "identity_failure_errors": dict(
            Counter(str(record["identity_error"]) for record in receipts if record["identity_error"])
        ),
        "rows": receipts,
    }


def write_exclusive_json(path: Path, result: dict[str, Any]) -> None:
    if not path.parent.is_dir():
        raise ValueError("Output parent directory must already exist")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".unresolved-diagnostic-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.link(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the pinned unresolved-row diagnostic for the fixed PubChem118M release."
    )
    parser.add_argument("--source-tsv", type=Path, required=True, help="Path to the byte-verified PubChem TSV")
    parser.add_argument("--stage-index", type=Path, required=True, help="Path to the read-only v2 stage SQLite index")
    parser.add_argument(
        "--expected-stage-index-sha256",
        required=True,
        help="SHA-256 already established by the independent stage-index receipt",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="New output path. Existing files are never replaced.",
    )
    parser.add_argument(
        "--expected-source-sha256",
        default=SOURCE_SHA256,
        help="Pinned PubChem release digest, defaulting to the published release receipt",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    expected_source_sha256 = arguments.expected_source_sha256.lower()
    expected_index_sha256 = arguments.expected_stage_index_sha256.lower()
    if expected_source_sha256 != SOURCE_SHA256:
        raise ValueError("Source SHA-256 must match the fixed PubChem118M release")
    for name, value in (("source", expected_source_sha256), ("stage index", expected_index_sha256)):
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"Expected {name} SHA-256 must contain 64 hexadecimal characters")

    result = inspect_unresolved_rows(
        arguments.source_tsv,
        expected_source_sha256,
        expected_index_sha256,
        arguments.stage_index,
    )
    write_exclusive_json(arguments.output_json, result)
    print(
        json.dumps(
            {
                "source_sha256": SOURCE_SHA256,
                "source_size": SOURCE_SIZE,
                "stage_sqlite_sha256": expected_index_sha256,
                "audit_summary": {key: value for key, value in result.items() if key != "rows"},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
