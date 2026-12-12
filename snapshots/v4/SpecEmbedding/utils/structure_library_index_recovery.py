"""Recover audited source-mass rows into a separately published index copy.

This helper is deliberately scoped to the unresolved rows recorded by a pinned
source-mass-prefilter build and its immutable diagnostic. It does not certify
that the global published-I14 prefilter found every possible library match.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Optional

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from SpecEmbedding.utils import structure_library_candidates as candidates

_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_AUDIT_BYTES = 4 * 1024 * 1024
_AUDIT_TOP_LEVEL_KEYS = {
    "source_rows",
    "unresolved",
    "rdkit_version",
    "categories",
    "published_i14_target_links",
    "computed_i14_target_links",
    "identity_failure_errors",
    "rows",
}
_AUDIT_ROW_KEYS = {
    "source_row",
    "reason",
    "source_smiles",
    "published_formula",
    "published_mass_text",
    "published_i14",
    "rdkit_identity",
    "rdkit_exact_mass",
    "rdkit_formula",
    "identity_retry",
    "identity_error",
    "structure_ineligible_reason",
    "screen_mass_value_or_rdkit_if_missing_in_union",
    "published_i14_is_target",
    "computed_i14_is_target",
}


@dataclass(frozen=True)
class _IndexContext:
    metadata: Mapping[str, str]
    report: Mapping[str, Any]
    report_json: str
    unresolved_rows: tuple[tuple[int, str], ...]
    windows: tuple[candidates.MassWindow, ...]
    target_i14s: frozenset[str]
    candidate_row_count: int
    historical_table_digests: Mapping[str, str]


class _HashingReader:
    """Forward ``readline`` while hashing exactly the bytes parsed by csv."""

    def __init__(self, handle: BinaryIO, digest: Any) -> None:
        self._handle = handle
        self._digest = digest

    def readline(self, size: int = -1) -> bytes:
        line = self._handle.readline(size)
        self._digest.update(line)
        return line


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _expected_digest(value: str, label: str) -> str:
    _require(isinstance(value, str) and len(value) == 64,
             f"{label} must be a 64-character SHA-256 digest")
    _require(not set(value.lower()) - set("0123456789abcdef"),
             f"{label} must contain only hexadecimal characters")
    return value.lower()


def _copy_file_with_digest(source: Path, destination: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as source_handle, destination.open("xb") as destination_handle:
        for block in iter(lambda: source_handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(block)
            destination_handle.write(block)
    return digest.hexdigest()


def _file_signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return int(stat.st_dev), int(stat.st_ino), int(stat.st_size), int(stat.st_mtime_ns)


def _normalize_text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _same_float(left: object, right: float, *, label: str, source_row: int) -> None:
    _require(
        type(left) in (int, float) and math.isfinite(float(left))
        and math.isclose(float(left), right, rel_tol=0.0, abs_tol=1e-9),
        f"audit {label} disagrees with independent recomputation at source_row {source_row}",
    )


def _table_digest(conn: sqlite3.Connection, query: str) -> str:
    digest = hashlib.sha256()
    for row in conn.execute(query):
        digest.update(json.dumps(tuple(row), separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _load_index_context(path: Path) -> _IndexContext:
    _require_no_sqlite_sidecars(path)
    conn = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        metadata = dict(conn.execute("SELECT key, value FROM metadata"))
        _require(metadata.get("build_status") == "complete",
                 "original source-mass index is not a completed build")
        _require(metadata.get("schema_version") == str(candidates.SCHEMA_VERSION),
                 "original index schema version is incompatible with recovery")
        _require(metadata.get("identity_policy") == candidates.IDENTITY_POLICY,
                 "original index identity policy differs from the current recovery policy")
        _require(metadata.get("scan_mode") == "source_mass_prefilter",
                 "recovery requires a source_mass_prefilter index")
        report_json = metadata.get("report_json")
        _require(isinstance(report_json, str) and report_json,
                 "original index metadata lacks report_json")
        try:
            report = json.loads(report_json)
        except json.JSONDecodeError as error:
            raise ValueError("original index report_json is invalid") from error
        _require(isinstance(report, dict), "original index report_json must be an object")

        for name in ("smiles_column", "mass_column", "published_i14_column"):
            _require(isinstance(report.get(name), str) and report[name],
                     f"original report lacks required {name}")
        _require(report.get("scan_mode") == "source_mass_prefilter",
                 "original report is not a source-mass-prefilter build")
        _require(report.get("identity_policy") == candidates.IDENTITY_POLICY,
                 "original report identity policy differs from the recovery implementation")
        _require(report.get("rdkit_version") == rdBase.rdkitVersion,
                 "installed RDKit version differs from the original index report")
        _require(metadata.get("rdkit_version") == report.get("rdkit_version"),
                 "original RDKit version metadata disagrees with report_json")
        for key in ("smiles_column", "mass_column", "published_i14_column"):
            _require(metadata.get(key) == report.get(key),
                     f"original {key} metadata disagrees with report_json")
        tolerance = report.get("source_mass_tolerance_da")
        _require(type(tolerance) in (int, float) and math.isfinite(float(tolerance)) and tolerance >= 0,
                 "original report lacks a valid source-mass tolerance")
        _require(metadata.get("source_mass_tolerance_da") == repr(float(tolerance)),
                 "original source-mass tolerance metadata disagrees with report_json")
        _require(type(report.get("source_rows")) is int and report["source_rows"] > 0,
                 "original report lacks a positive source_rows count")
        _require(type(report.get("unresolved_rows")) is int and report["unresolved_rows"] > 0,
                 "original report has no unresolved rows to recover")
        _require(report.get("candidate_pool_status") == "degraded" and report.get("formal_ready") is False,
                 "recovery input must be the strict degraded index that stopped formal export")

        unresolved = tuple(
            (int(source_row), str(reason))
            for source_row, reason in conn.execute(
                "SELECT source_row, reason FROM unresolved_rows ORDER BY source_row"
            )
        )
        _require(len(unresolved) == report["unresolved_rows"],
                 "unresolved_rows table count disagrees with the original report")
        _require(len({source_row for source_row, _ in unresolved}) == len(unresolved),
                 "unresolved_rows contains duplicate source rows")
        unresolved_ids = tuple(source_row for source_row, _ in unresolved)
        for offset in range(0, len(unresolved_ids), 400):
            batch = unresolved_ids[offset : offset + 400]
            placeholders = ",".join("?" for _ in batch)
            overlap = conn.execute(
                f"SELECT source_row FROM candidate_rows WHERE source_row IN ({placeholders}) LIMIT 1",
                batch,
            ).fetchone()
            _require(overlap is None,
                     f"unresolved source_row {overlap[0] if overlap else ''} already exists in candidate_rows")

        windows = tuple(
            candidates.MassWindow(str(query_id), float(neutral_mass), float(ppm))
            for query_id, neutral_mass, ppm in conn.execute(
                "SELECT query_id, neutral_mass, ppm FROM query_windows ORDER BY query_id"
            )
        )
        _require(len(windows) == report.get("query_windows_count"),
                 "query_windows table count disagrees with the original report")
        _require(bool(windows), "original index has no registered query windows")
        target_rows = tuple(
            str(row[0]) for row in conn.execute(
                "SELECT target_identity_2d FROM target_coverage ORDER BY query_id"
            )
        )
        _require(len(target_rows) == report.get("target_audit_queries"),
                 "target_coverage table count disagrees with the original report")
        _require(bool(target_rows), "recovery requires target coverage rows for the bound assay")
        normalized_target_i14s = tuple(candidates._normalize_published_i14(value) for value in target_rows)
        _require(all(identity is not None for identity in normalized_target_i14s),
                 "target_coverage contains an invalid target I14 identity")
        target_i14s = frozenset(identity for identity in normalized_target_i14s if identity is not None)
        candidate_row_count = int(conn.execute("SELECT COUNT(*) FROM candidate_rows").fetchone()[0])
        _require(candidate_row_count == report.get("candidate_source_rows"),
                 "candidate_rows table count disagrees with the original report")

        historical = {
            "unresolved_rows": _table_digest(
                conn, "SELECT source_row, reason FROM unresolved_rows ORDER BY source_row",
            ),
            "malformed_rows": _table_digest(
                conn, "SELECT source_row, reason FROM malformed_rows ORDER BY source_row, reason",
            ),
            "target_coverage": _table_digest(
                conn,
                "SELECT query_id, target_identity_2d, target_exact_mass, target_eligible, "
                "target_ineligible_reason, has_mass_window, library_present_count, "
                "library_eligible_count, library_in_window_count, coverage_unknown "
                "FROM target_coverage ORDER BY query_id",
            ),
        }
        return _IndexContext(
            metadata=metadata,
            report=report,
            report_json=report_json,
            unresolved_rows=unresolved,
            windows=windows,
            target_i14s=target_i14s,
            candidate_row_count=candidate_row_count,
            historical_table_digests=historical,
        )
    finally:
        conn.close()


def _require_no_sqlite_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        _require(not sidecar.exists(),
                 f"completed source index has an unbound SQLite sidecar: {sidecar.name}")


def _validate_audit(
    payload: bytes,
    expected_digest: str,
    context: _IndexContext,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    observed_digest = hashlib.sha256(payload).hexdigest()
    _require(observed_digest == expected_digest,
             "unresolved diagnostic SHA-256 does not match its pinned digest")
    try:
        audit = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("unresolved diagnostic is not valid UTF-8 JSON") from error
    _require(isinstance(audit, dict) and set(audit) == _AUDIT_TOP_LEVEL_KEYS,
             "unresolved diagnostic top-level shape is invalid")
    source_rows = context.report["source_rows"]
    unresolved_count = context.report["unresolved_rows"]
    _require(type(audit["source_rows"]) is int and audit["source_rows"] == source_rows,
             "unresolved diagnostic source_rows disagrees with the pinned index report")
    _require(type(audit["unresolved"]) is int and audit["unresolved"] == unresolved_count,
             "unresolved diagnostic unresolved count disagrees with the pinned index report")
    _require(audit["rdkit_version"] == context.report["rdkit_version"] == rdBase.rdkitVersion,
             "unresolved diagnostic RDKit version differs from the pinned index/runtime")
    _require(isinstance(audit["categories"], list), "unresolved diagnostic categories must be a list")
    for name in ("published_i14_target_links", "computed_i14_target_links"):
        _require(type(audit[name]) is int and audit[name] >= 0,
                 f"unresolved diagnostic {name} must be a nonnegative integer")
    _require(isinstance(audit["identity_failure_errors"], dict),
             "unresolved diagnostic identity_failure_errors must be an object")
    for name, count in audit["identity_failure_errors"].items():
        _require(isinstance(name, str) and type(count) is int and count > 0,
                 "unresolved diagnostic identity_failure_errors entries are invalid")
    rows = audit["rows"]
    _require(isinstance(rows, list) and len(rows) == unresolved_count,
             "unresolved diagnostic rows count disagrees with the pinned index report")
    pending_reasons = dict(context.unresolved_rows)
    audit_rows: dict[int, dict[str, Any]] = {}
    for row in rows:
        _require(isinstance(row, dict) and set(row) == _AUDIT_ROW_KEYS,
                 "unresolved diagnostic row shape is invalid")
        source_row = row["source_row"]
        _require(type(source_row) is int and source_row >= 0,
                 "unresolved diagnostic source_row must be a nonnegative integer")
        _require(source_row not in audit_rows, f"duplicate unresolved diagnostic source_row {source_row}")
        _require(source_row in pending_reasons,
                 f"diagnostic source_row {source_row} is absent from the pinned unresolved_rows table")
        _require(isinstance(row["reason"], str) and row["reason"] == pending_reasons[source_row],
                 f"diagnostic reason disagrees with unresolved_rows at source_row {source_row}")
        _require(isinstance(row["source_smiles"], str),
                 f"source_smiles must be text at source_row {source_row}")
        _require(row["published_formula"] is None or isinstance(row["published_formula"], str),
                 f"published_formula must be text or null at source_row {source_row}")
        for name in ("published_mass_text", "published_i14", "rdkit_identity", "identity_error",
                     "structure_ineligible_reason", "rdkit_formula"):
            _require(row[name] is None or isinstance(row[name], str),
                     f"{name} must be text or null at source_row {source_row}")
        _require(type(row["identity_retry"]) is bool,
                 f"identity_retry must be bool at source_row {source_row}")
        for name in ("published_i14_is_target", "computed_i14_is_target"):
            _require(type(row[name]) is bool, f"{name} must be bool at source_row {source_row}")
        mass = row["rdkit_exact_mass"]
        _require(type(mass) in (int, float) and math.isfinite(float(mass)) and float(mass) >= 0,
                 f"rdkit_exact_mass must be finite and nonnegative at source_row {source_row}")
        if float(mass) == 0:
            _require(
                row["rdkit_identity"] is None
                and isinstance(row["identity_error"], str)
                and bool(row["identity_error"].strip())
                and row["rdkit_formula"] == "*",
                f"zero exact mass is allowed only for a recorded dummy identity error at source_row {source_row}",
            )
        screen = row["screen_mass_value_or_rdkit_if_missing_in_union"]
        _require(type(screen) is bool,
                 f"screen_mass_value_or_rdkit_if_missing_in_union must be bool at source_row {source_row}")
        published_mass = candidates._parse_source_mass(row["published_mass_text"])
        independently_screened_mass = published_mass if published_mass is not None else float(mass)
        _require(
            screen is _mass_in_windows(independently_screened_mass, context.windows),
            f"diagnostic screening-window flag disagrees with source/RDKit mass at source_row {source_row}",
        )
        audit_rows[source_row] = row
    _require(set(audit_rows) == set(pending_reasons),
             "diagnostic source rows do not exactly match the pinned unresolved_rows set")
    observed_categories: Counter[tuple[str, Optional[str], bool]] = Counter()
    for row in audit_rows.values():
        observed_categories[(
            row["reason"],
            row["structure_ineligible_reason"],
            bool(row["screen_mass_value_or_rdkit_if_missing_in_union"]),
        )] += 1
    declared_categories: Counter[tuple[str, Optional[str], bool]] = Counter()
    for category in audit["categories"]:
        _require(isinstance(category, dict)
                 and set(category) == {"reason", "ineligible", "mass_in_union", "count"},
                 "unresolved diagnostic category shape is invalid")
        reason = category["reason"]
        ineligible = category["ineligible"]
        mass_in_union = category["mass_in_union"]
        count = category["count"]
        _require(isinstance(reason, str) and reason,
                 "diagnostic category reason must be nonempty text")
        _require(ineligible is None or isinstance(ineligible, str),
                 "diagnostic category ineligible must be text or null")
        _require(type(mass_in_union) is bool and type(count) is int and count > 0,
                 "diagnostic category mass_in_union/count values are invalid")
        key = (reason, ineligible, mass_in_union)
        _require(key not in declared_categories,
                 f"duplicate unresolved diagnostic category group: {key!r}")
        declared_categories[key] = count
    _require(declared_categories == observed_categories,
             "diagnostic categories disagree with row reason, eligibility, and registered-window evidence")
    row_published_links = sum(bool(row["published_i14_is_target"]) for row in audit_rows.values())
    row_computed_links = sum(bool(row["computed_i14_is_target"]) for row in audit_rows.values())
    row_identity_errors = Counter(
        row["identity_error"] for row in audit_rows.values() if row["identity_error"] is not None
    )
    _require(audit["published_i14_target_links"] == row_published_links == 0,
             "published_i14_target_links disagrees with row flags or is nonzero")
    _require(audit["computed_i14_target_links"] == row_computed_links == 0,
             "computed_i14_target_links disagrees with row flags or is nonzero")
    _require(audit["identity_failure_errors"] == dict(row_identity_errors),
             "identity_failure_errors disagrees with row-level identity errors")
    return audit, audit_rows


def _formula_column(headers: list[str]) -> Optional[str]:
    aliases = {"formula", "molecularformula", "molecular_formula", "published_formula"}
    matches = [header for header in headers if header.lower() in aliases]
    _require(len(matches) <= 1, "source TSV has ambiguous formula columns")
    return matches[0] if matches else None


def _stream_pending_source_rows(
    source_path: Path,
    expected_digest: str,
    context: _IndexContext,
    audit_rows: Mapping[int, Mapping[str, Any]],
) -> dict[int, dict[str, Optional[str]]]:
    digest = hashlib.sha256()
    before = _file_signature(source_path)
    pending = set(audit_rows)
    found: dict[int, dict[str, Optional[str]]] = {}
    report = context.report
    max_record_bytes = report.get("max_source_row_bytes")
    max_field_chars = report.get("max_source_field_chars")
    _require(type(max_record_bytes) is int and max_record_bytes > 0,
             "original report lacks a valid max_source_row_bytes bound")
    _require(type(max_field_chars) is int and max_field_chars > 0,
             "original report lacks a valid max_source_field_chars bound")

    with source_path.open("rb") as source_file:
        hashing_stream = _HashingReader(source_file, digest)
        with candidates._CsvFieldLimit(max_field_chars):
            bounded_lines = candidates._BoundedUtf8Lines(hashing_stream, max_record_bytes)
            bounded_lines.begin_record()
            reader = csv.DictReader(bounded_lines, delimiter="\t")
            headers = reader.fieldnames
            _require(bool(headers) and len(headers) == len(set(headers)),
                     "source TSV header is missing or contains duplicate names")
            required_columns = {
                report["smiles_column"], report["mass_column"], report["published_i14_column"],
            }
            _require(required_columns.issubset(set(headers)),
                     "source TSV header does not match the pinned index columns")
            formula_column = _formula_column(headers)
            source_rows = 0
            while True:
                bounded_lines.begin_record()
                try:
                    row = next(reader)
                except StopIteration:
                    break
                source_row = source_rows
                source_rows += 1
                if source_row not in pending:
                    continue
                _require(None not in row and not any(
                    value is None for key, value in row.items() if key is not None
                ), f"pending source row {source_row} has an unresolved TSV shape")
                audit = audit_rows[source_row]
                smiles = row.get(report["smiles_column"])
                _require(isinstance(smiles, str) and smiles.strip() == audit["source_smiles"].strip(),
                         f"diagnostic SMILES disagrees with source row {source_row}")
                raw_mass = row.get(report["mass_column"])
                _require(_normalize_text(raw_mass) == _normalize_text(audit["published_mass_text"]),
                         f"diagnostic published mass disagrees with source row {source_row}")
                raw_i14 = row.get(report["published_i14_column"])
                _require(
                    candidates._normalize_published_i14(raw_i14)
                    == candidates._normalize_published_i14(audit["published_i14"]),
                    f"diagnostic published I14 disagrees with source row {source_row}",
                )
                if formula_column is not None:
                    _require(
                        _normalize_text(row.get(formula_column))
                        == _normalize_text(audit["published_formula"]),
                        f"diagnostic published formula disagrees with source row {source_row}",
                    )
                found[source_row] = {
                    "smiles": smiles.strip(),
                    "mass_text": _normalize_text(raw_mass),
                    "published_i14": _normalize_text(raw_i14),
                    "published_i14_raw": raw_i14,
                }

    after = _file_signature(source_path)
    _require(before == after, "source TSV changed while streaming the pinned recovery rows")
    _require(source_rows == report["source_rows"],
             "source TSV row count differs from the pinned original index report")
    _require(digest.hexdigest() == expected_digest,
             "source TSV SHA-256 does not match its pinned digest")
    _require(set(found) == pending,
             "source TSV does not contain every pending source row from the unresolved audit")
    return found


def _recompute_row(source_row: int, smiles: str) -> dict[str, Any]:
    result = candidates._process_chemistry_item(candidates._ChemistryInput(source_row, smiles))
    _require(result.status in {"ok", "identity_error"},
             f"source_row {source_row} has unexpected RDKit status {result.status!r}")
    if result.status == "ok":
        _require(result.identity is not None and result.exact_mass is not None and result.formula is not None,
                 f"RDKit returned incomplete descriptors at source_row {source_row}")
        return {
            "identity": result.identity,
            "exact_mass": float(result.exact_mass),
            "formula": result.formula,
            "identity_retry": bool(result.identity_kekule_retry),
            "identity_error": None,
            "ineligible_reason": result.ineligible_reason,
            "dummy_structure": False,
        }

    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    _require(mol is not None and mol.GetNumAtoms() > 0,
             f"identity-error row no longer parses at source_row {source_row}")
    exact_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
    formula = str(rdMolDescriptors.CalcMolFormula(mol))
    dummy_structure = (
        mol.GetNumAtoms() == 1
        and mol.GetAtomWithIdx(0).GetAtomicNum() == 0
        and mol.GetAtomWithIdx(0).GetIsotope() == 0
        and mol.GetAtomWithIdx(0).GetFormalCharge() == 0
    )
    valid_identity_error_mass = exact_mass > 0 or (exact_mass == 0 and formula == "*" and dummy_structure)
    _require(math.isfinite(exact_mass) and valid_identity_error_mass and bool(formula),
             f"identity-error row has invalid descriptors at source_row {source_row}")
    return {
        "identity": None,
        "exact_mass": exact_mass,
        "formula": formula,
        "identity_retry": bool(result.identity_kekule_retry),
        "identity_error": result.status,
        "ineligible_reason": candidates._ineligible_reason(mol),
        "dummy_structure": dummy_structure,
    }


def _mass_in_windows(value: float, windows: tuple[candidates.MassWindow, ...]) -> bool:
    return any(window.contains(value) for window in windows)


def _validate_and_decide_rows(
    context: _IndexContext,
    audit_rows: Mapping[int, Mapping[str, Any]],
    source_rows: Mapping[int, Mapping[str, Optional[str]]],
) -> tuple[list[tuple[Any, ...]], list[dict[str, Any]]]:
    decisions: list[dict[str, Any]] = []
    inserts: list[tuple[Any, ...]] = []
    target_i14s = context.target_i14s
    tolerance = float(context.report["source_mass_tolerance_da"])
    unresolved_reason_by_id = dict(context.unresolved_rows)

    for source_row in sorted(audit_rows):
        audit = audit_rows[source_row]
        source = source_rows[source_row]
        chemistry = _recompute_row(source_row, str(source["smiles"]))
        _require(audit["rdkit_identity"] == chemistry["identity"],
                 f"diagnostic RDKit identity disagrees at source_row {source_row}")
        _same_float(audit["rdkit_exact_mass"], chemistry["exact_mass"],
                    label="rdkit_exact_mass", source_row=source_row)
        _require(audit["rdkit_formula"] == chemistry["formula"],
                 f"diagnostic RDKit formula disagrees at source_row {source_row}")
        _require(audit["structure_ineligible_reason"] == chemistry["ineligible_reason"],
                 f"diagnostic eligibility disagrees at source_row {source_row}")
        if chemistry["identity"] is not None:
            _require(audit["identity_retry"] == chemistry["identity_retry"],
                     f"diagnostic identity retry flag disagrees at source_row {source_row}")
            _require(audit["identity_error"] is None,
                     f"successful identity has an audit error at source_row {source_row}")
        else:
            _require(isinstance(audit["identity_error"], str) and audit["identity_error"].strip(),
                     f"failed identity lacks an explicit audit error at source_row {source_row}")
        _require(audit["reason"] == unresolved_reason_by_id[source_row],
                 f"unresolved reason changed at source_row {source_row}")

        source_mass_text = source["mass_text"]
        source_mass = candidates._parse_source_mass(source_mass_text)
        zero_source_mass = False
        if source_mass_text is not None and source_mass is None:
            try:
                raw_numeric_mass = float(source_mass_text)
            except (TypeError, ValueError, OverflowError):
                raw_numeric_mass = math.nan
            zero_source_mass = math.isfinite(raw_numeric_mass) and raw_numeric_mass == 0.0
            _require(zero_source_mass and chemistry["identity_error"] is not None
                     and chemistry["dummy_structure"] is True
                     and chemistry["exact_mass"] == 0.0 and chemistry["formula"] == "*",
                     f"source mass is malformed or invalid outside the verified dummy case at source_row {source_row}")
        exact_mass = float(chemistry["exact_mass"])
        screen_mass = source_mass if source_mass is not None else exact_mass
        screen_in_union = _mass_in_windows(screen_mass, context.windows)
        _require(audit["screen_mass_value_or_rdkit_if_missing_in_union"] is screen_in_union,
                 f"diagnostic screening-window flag disagrees at source_row {source_row}")

        published_i14 = candidates._normalize_published_i14(source["published_i14"])
        computed_i14 = chemistry["identity"]
        published_target = published_i14 in target_i14s if published_i14 is not None else False
        computed_target = computed_i14 in target_i14s if computed_i14 is not None else False
        _require(audit["published_i14_is_target"] is published_target,
                 f"published target-I14 audit flag is invalid at source_row {source_row}")
        _require(audit["computed_i14_is_target"] is computed_target,
                 f"computed target-I14 audit flag is invalid at source_row {source_row}")
        _require(not published_target and not computed_target,
                 f"pending source_row {source_row} affects a target I14 link")

        source_axis_mass = source_mass if source_mass is not None else (0.0 if zero_source_mass else None)
        source_in_union = _mass_in_windows(source_axis_mass, context.windows) if source_axis_mass is not None else None
        exact_in_union = _mass_in_windows(exact_mass, context.windows)
        _require(screen_in_union == (source_in_union if source_in_union is not None else exact_in_union),
                 f"screening-window axis is inconsistent at source_row {source_row}")

        status = "identity_error" if computed_i14 is None else "ok"
        insert = False
        if status == "identity_error":
            _require(audit["reason"] == "identity_error",
                     f"identity failure has the wrong unresolved reason at source_row {source_row}")
            _require(not screen_in_union and not exact_in_union,
                     f"identity failure intersects a registered mass window at source_row {source_row}")
            disposition = "identity_failure_outside_registered_windows"
        else:
            _require(chemistry["ineligible_reason"] is None,
                     f"unresolved recovery row is not structure-eligible at source_row {source_row}")
            _require(audit["reason"] == "eligible_structure_without_source_mass",
                     f"eligible resolved identity has the wrong unresolved reason at source_row {source_row}")
            if source_mass is None:
                if exact_in_union:
                    _require(published_i14 is None or published_i14 == computed_i14,
                             f"in-window exact-mass recovery has a published I14 mismatch at source_row {source_row}")
                    _require(not computed_target,
                             f"in-window recovery would add a target identity at source_row {source_row}")
                    insert = True
                    disposition = "inserted_exact_mass_recovery"
                else:
                    disposition = "outside_registered_windows"
            else:
                _require(abs(source_mass - exact_mass) <= tolerance,
                         f"source/RDKit mass disagreement exceeds tolerance at source_row {source_row}")
                _require(not source_in_union and not exact_in_union,
                         f"unresolved row with published mass intersects a registered window at "
                         f"source_row {source_row}")
                disposition = "outside_both_source_and_rdkit_windows"

        if insert:
            _require(source_mass is None and chemistry["ineligible_reason"] is None,
                     f"recovery insertion violates the missing-mass eligibility rule at source_row {source_row}")
            raw_i14 = source["published_i14_raw"]
            inserts.append((
                source_row,
                computed_i14,
                source["smiles"],
                chemistry["formula"],
                exact_mass,
                exact_mass,
                raw_i14,
            ))
        decisions.append({
            "source_row": source_row,
            "unresolved_reason": audit["reason"],
            "identity_status": status,
            "identity_retry": bool(chemistry["identity_retry"]),
            "published_i14": published_i14,
            "computed_i14": computed_i14,
            "exact_mass": exact_mass,
            "screen_mass": screen_mass,
            "screen_mass_in_union": screen_in_union,
            "source_mass_in_union": source_in_union,
            "rdkit_exact_mass_in_union": exact_in_union,
            "target_link": False,
            "disposition": disposition,
        })
    return inserts, decisions


def _prepare_recovered_copy(
    staged_index: Path,
    context: _IndexContext,
    inserts: list[tuple[Any, ...]],
    receipt: dict[str, Any],
) -> bytes:
    conn = sqlite3.connect(staged_index)
    try:
        cache_mib = int(context.report.get("sqlite_cache_mib", 64))
        _require(1 <= cache_mib <= candidates.MAX_SQLITE_CACHE_MIB,
                 "original report sqlite_cache_mib is outside the supported bounded range")
        conn.execute(f"PRAGMA cache_size = {-cache_mib * 1024}")
        conn.execute("PRAGMA temp_store = FILE")
        conn.execute("PRAGMA synchronous = FULL")
        _require(
            _table_digest(conn, "SELECT source_row, reason FROM unresolved_rows ORDER BY source_row")
            == context.historical_table_digests["unresolved_rows"],
            "staged copy unresolved_rows history differs from the original index",
        )
        _require(
            _table_digest(conn, "SELECT source_row, reason FROM malformed_rows ORDER BY source_row, reason")
            == context.historical_table_digests["malformed_rows"],
            "staged copy malformed_rows history differs from the original index",
        )
        _require(
            _table_digest(
                conn,
                "SELECT query_id, target_identity_2d, target_exact_mass, target_eligible, "
                "target_ineligible_reason, has_mass_window, library_present_count, "
                "library_eligible_count, library_in_window_count, coverage_unknown "
                "FROM target_coverage ORDER BY query_id",
            ) == context.historical_table_digests["target_coverage"],
            "staged copy target_coverage differs from the original index",
        )
        original_report = conn.execute("SELECT value FROM metadata WHERE key='report_json'").fetchone()
        _require(original_report is not None and original_report[0] == context.report_json,
                 "staged copy build report differs from the original index")
        source_rows_before = int(conn.execute("SELECT COUNT(*) FROM candidate_rows").fetchone()[0])
        _require(source_rows_before == context.candidate_row_count,
                 "staged copy candidate_rows count differs from the original index")
        unresolved_ids = {int(row[0]) for row in conn.execute("SELECT source_row FROM unresolved_rows")}
        if inserts:
            _require(all(int(row[0]) in unresolved_ids for row in inserts),
                     "recovery attempted to insert a source row outside unresolved_rows")
            for row in inserts:
                exists = conn.execute(
                    "SELECT 1 FROM candidate_rows WHERE source_row=?", (row[0],),
                ).fetchone()
                _require(exists is None, f"candidate row already exists for source_row {row[0]}")
            conn.executemany(
                "INSERT INTO candidate_rows(source_row, identity_2d, smiles, formula, exact_mass, "
                "screening_mass, published_i14) VALUES (?, ?, ?, ?, ?, ?, ?)",
                inserts,
            )

        receipt_bytes = json.dumps(
            receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        receipt_text = receipt_bytes.decode("utf-8")
        conn.execute("INSERT INTO metadata(key, value) VALUES ('recovery_json', ?)", (receipt_text,))
        conn.execute("INSERT INTO metadata(key, value) VALUES ('coverage_scope', ?)",
                     ("verified_candidate_windows",))
        conn.execute("INSERT INTO metadata(key, value) VALUES ('candidate_window_approved', 'true')")
        conn.commit()

        stored = dict(conn.execute(
            "SELECT key, value FROM metadata WHERE key IN "
            "('recovery_json','coverage_scope','candidate_window_approved')"
        ))
        _require(stored.get("recovery_json") == receipt_text,
                 "SQLite recovery_json does not match the sidecar receipt bytes")
        _require(stored.get("coverage_scope") == "verified_candidate_windows"
                 and stored.get("candidate_window_approved") == "true",
                 "SQLite recovery scope was not committed")
        _require(
            _table_digest(conn, "SELECT source_row, reason FROM unresolved_rows ORDER BY source_row")
            == context.historical_table_digests["unresolved_rows"],
            "recovery modified the historical unresolved_rows table",
        )
        _require(
            _table_digest(conn, "SELECT source_row, reason FROM malformed_rows ORDER BY source_row, reason")
            == context.historical_table_digests["malformed_rows"],
            "recovery modified the historical malformed_rows table",
        )
        _require(
            _table_digest(
                conn,
                "SELECT query_id, target_identity_2d, target_exact_mass, target_eligible, "
                "target_ineligible_reason, has_mass_window, library_present_count, "
                "library_eligible_count, library_in_window_count, coverage_unknown "
                "FROM target_coverage ORDER BY query_id",
            ) == context.historical_table_digests["target_coverage"],
            "recovery modified target coverage counters or target identities",
        )
        after_count = int(conn.execute("SELECT COUNT(*) FROM candidate_rows").fetchone()[0])
        _require(after_count == source_rows_before + len(inserts),
                 "recovered candidate_rows count does not match the inserted source rows")
        for row in inserts:
            stored_candidate = conn.execute(
                "SELECT identity_2d, smiles, formula, exact_mass, screening_mass, published_i14 "
                "FROM candidate_rows WHERE source_row=?", (row[0],),
            ).fetchone()
            _require(stored_candidate is not None and tuple(stored_candidate) == tuple(row[1:]),
                     f"recovered candidate row verification failed at source_row {row[0]}")
        return receipt_bytes
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def recover_source_mass_index_rows(
    source_tsv: str | os.PathLike[str],
    original_index: str | os.PathLike[str],
    unresolved_audit_json: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    expected_source_sha256: str,
    expected_index_sha256: str,
    expected_audit_sha256: str,
) -> dict[str, Any]:
    """Validate unresolved evidence and publish a separately recovered index copy.

    The output directory must already exist. This function creates only the
    new ``structure_library.sqlite`` and ``recovery_metadata.json`` artifacts;
    it refuses to overwrite either artifact. Query windows and target-I14
    labels are read from the pinned original index, while the audit digest also
    serves as the diagnostic/assay binding in the returned receipt.
    """

    source_path = Path(source_tsv).expanduser().resolve(strict=True)
    original_path = Path(original_index).expanduser().resolve(strict=True)
    audit_path = Path(unresolved_audit_json).expanduser().resolve(strict=True)
    output_path = Path(output_dir).expanduser().resolve(strict=True)
    _require(source_path.is_file(), f"source TSV is not a file: {source_path}")
    _require(original_path.is_file(), f"original index is not a file: {original_path}")
    _require(audit_path.is_file(), f"unresolved audit is not a file: {audit_path}")
    _require(output_path.is_dir(), f"output_dir must be an existing directory: {output_path}")
    expected_source = _expected_digest(expected_source_sha256, "expected_source_sha256")
    expected_index = _expected_digest(expected_index_sha256, "expected_index_sha256")
    expected_audit = _expected_digest(expected_audit_sha256, "expected_audit_sha256")

    final_index = output_path / "structure_library.sqlite"
    final_metadata = output_path / "recovery_metadata.json"
    _require(not final_index.exists() and not final_metadata.exists(),
             "recovery outputs already exist; refusing to overwrite")

    audit_size_before = audit_path.stat().st_size
    _require(audit_size_before <= _MAX_AUDIT_BYTES,
             f"unresolved diagnostic exceeds the {_MAX_AUDIT_BYTES}-byte recovery bound")
    audit_payload = audit_path.read_bytes()
    _require(len(audit_payload) == audit_size_before and audit_path.stat().st_size == audit_size_before,
             "unresolved diagnostic changed while it was read")
    _require(hashlib.sha256(audit_payload).hexdigest() == expected_audit,
             "unresolved diagnostic SHA-256 does not match its pinned digest")
    _require_no_sqlite_sidecars(original_path)
    staging_dir = Path(tempfile.mkdtemp(prefix=".structure_library_recovery_", dir=output_path))
    published_index = False
    published_metadata = False
    try:
        staged_index = staging_dir / "structure_library.sqlite"
        staged_metadata = staging_dir / "recovery_metadata.json"
        copied_index_digest = _copy_file_with_digest(original_path, staged_index)
        _require(copied_index_digest == expected_index,
                 "original index SHA-256 does not match its pinned digest")
        context = _load_index_context(staged_index)
        audit, audit_rows = _validate_audit(audit_payload, expected_audit, context)
        source_rows = _stream_pending_source_rows(source_path, expected_source, context, audit_rows)
        inserts, decisions = _validate_and_decide_rows(context, audit_rows, source_rows)

        receipt: dict[str, Any] = {
            "schema_version": 1,
            "status": "complete",
            "policy": "bounded_source_mass_missing_exact_rdkit_recovery_v1",
            "coverage_scope": "verified_candidate_windows",
            "candidate_window_approved": True,
            "source_tsv_sha256": expected_source,
            "original_index_sha256": expected_index,
            "unresolved_audit_sha256": expected_audit,
            "assay_sha256": expected_audit,
            "rdkit_version": audit["rdkit_version"],
            "identity_policy": candidates.IDENTITY_POLICY,
            "source_rows": context.report["source_rows"],
            "original_index_build": {
                "scan_mode": context.report["scan_mode"],
                "source_rows": context.report["source_rows"],
                "candidate_source_rows": context.report["candidate_source_rows"],
                "unresolved_rows": context.report["unresolved_rows"],
                "query_windows_count": context.report["query_windows_count"],
                "source_mass_tolerance_da": context.report["source_mass_tolerance_da"],
                "smiles_column": context.report["smiles_column"],
                "mass_column": context.report["mass_column"],
                "published_i14_column": context.report["published_i14_column"],
            },
            "audited_unresolved_source_rows": len(audit_rows),
            "validated_rows": len(decisions),
            "inserted_rows": [int(row[0]) for row in inserts],
            "row_decisions": decisions,
            "target_links_affected": 0,
            "original_build_report_preserved": True,
            "historical_unresolved_and_malformed_tables_preserved": True,
            "global_completeness_limit": (
                "The global published-I14 prefilter cannot certify absence outside the audited unresolved rows. "
                "Approval applies only to the query windows registered in the pinned original index."
            ),
        }
        receipt_bytes = _prepare_recovered_copy(staged_index, context, inserts, receipt)
        staged_metadata.write_bytes(receipt_bytes)

        # Same-filesystem hard links provide exclusive creation on both Windows
        # and POSIX. The SQLite receipt is the recovery commit record.
        os.link(staged_index, final_index)
        published_index = True
        os.link(staged_metadata, final_metadata)
        published_metadata = True
        staged_index.unlink()
        staged_metadata.unlink()
        staging_dir.rmdir()
        return receipt
    except BaseException:
        if published_metadata:
            final_metadata.unlink(missing_ok=True)
        if published_index:
            final_index.unlink(missing_ok=True)
        raise
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


__all__ = ["recover_source_mass_index_rows"]
