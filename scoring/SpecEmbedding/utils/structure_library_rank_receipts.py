"""Streaming, digest-bound JSONL receipts for paired structure rankings."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from SpecEmbedding.utils.structure_library_paired_scoring import PairedScoringResult
from SpecEmbedding.utils.structure_library_rank_analysis import (
    DEFAULT_ARM_NAMES,
    ArmQueryObservation,
    ArmRankingObservation,
    CandidateCoverageRecord,
    PairedQueryObservation,
    evaluate_paired_rankings,
)

_SCHEMA_VERSION = 1
_KIND = "paired_structure_library_rank_receipts"
_MAX_RECEIPT_LINE_BYTES = 1_048_576
_MAX_METADATA_BYTES = 16 * 1024 * 1024
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")
_INPUT_BINDING_KEYS = (
    "checkpoint_sha256",
    "coverage_summary_sha256",
    "raw_validation_tsv_sha256",
    "vector_bank_manifest_sha256",
)
_RECORD_KEYS = {"schema_version", "query_id", "arms"}
_ARM_KEYS = {"coverage", "ranking"}
_COVERAGE_KEYS = {"query_id", "target_id", "candidate_count", "target_in_pool"}
_RANKING_KEYS = {
    "query_id",
    "candidate_count",
    "target_in_pool",
    "base_target_rank",
    "reranked_target_rank",
    "base_shortlist_ids",
    "reranked_shortlist_ids",
}
_METADATA_KEYS = {
    "schema_version",
    "kind",
    "status",
    "receipt_file",
    "receipt_sha256",
    "input_binding",
    "shortlist_k",
    "selected_cutoff",
    "arm_order",
    "ordered_query_ids",
    "query_count",
    "aggregate",
}


class RankReceiptError(ValueError):
    """A rank receipt is malformed, incomplete, changed, or not bound."""


def _require_sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise RankReceiptError(f"{label} must be a 64-character SHA-256 digest")
    return value.lower()


def _validate_query_ids(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise RankReceiptError("expected_query_ids must be an iterable of query ID strings")
    try:
        query_ids = tuple(values)
    except TypeError as error:
        raise RankReceiptError("expected_query_ids must be an iterable of query ID strings") from error
    if not query_ids:
        raise RankReceiptError("expected_query_ids must not be empty")
    if any(not isinstance(value, str) or not value or len(value) > 1024 for value in query_ids):
        raise RankReceiptError("expected_query_ids must contain nonempty strings of at most 1024 characters")
    if len(set(query_ids)) != len(query_ids):
        raise RankReceiptError("expected_query_ids contains duplicates")
    return query_ids


def _validate_ids(values: object, *, label: str) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise RankReceiptError(f"{label} must be an ordered sequence of string IDs")
    result = tuple(values)
    if any(not isinstance(value, str) or not value or len(value) > 1024 for value in result):
        raise RankReceiptError(f"{label} must contain nonempty strings of at most 1024 characters")
    return result


def _positive_int(value: object, *, label: str) -> int:
    if type(value) is not int or value < 1:
        raise RankReceiptError(f"{label} must be a positive integer")
    return value


def _canonical_json(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise RankReceiptError(f"receipt contains a value that is not canonical JSON: {error}") from error


def _aggregate_summary(aggregate: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in aggregate.items() if key != "query_audit"}


def _extract_observation(value: object) -> PairedQueryObservation:
    if isinstance(value, PairedScoringResult):
        observation = value.observation
        if value.query_id != observation.query_id:
            raise RankReceiptError(
                f"PairedScoringResult query_id {value.query_id!r} differs from its observation"
            )
    elif isinstance(value, PairedQueryObservation):
        observation = value
    else:
        raise RankReceiptError(
            "rank receipt input must yield PairedScoringResult or PairedQueryObservation records"
        )
    if not isinstance(observation, PairedQueryObservation):
        raise RankReceiptError("PairedScoringResult observation is not a PairedQueryObservation")
    return observation


def _observation_record(observation: PairedQueryObservation) -> dict[str, object]:
    query_id = observation.query_id
    if not isinstance(query_id, str) or not query_id or len(query_id) > 1024:
        raise RankReceiptError("query_id must be a nonempty string of at most 1024 characters")
    if set(observation.arms) != set(DEFAULT_ARM_NAMES):
        raise RankReceiptError(
            f"query {query_id!r} arms must be exactly {DEFAULT_ARM_NAMES!r}"
        )
    arms: dict[str, object] = {}
    for arm_name in DEFAULT_ARM_NAMES:
        row = observation.arms[arm_name]
        if not isinstance(row, ArmQueryObservation):
            raise RankReceiptError(f"query {query_id!r}, arm {arm_name!r} has an invalid observation")
        coverage = row.coverage
        ranking = row.ranking
        for item, label in ((coverage, "coverage"), (ranking, "ranking")):
            if not isinstance(item.query_id, str) or item.query_id != query_id:
                raise RankReceiptError(
                    f"query {query_id!r}, arm {arm_name!r} {label} query_id differs"
                )
        if not isinstance(coverage.target_id, str) or not coverage.target_id:
            raise RankReceiptError(f"query {query_id!r}, arm {arm_name!r} target_id must be a string")
        base_ids = _validate_ids(
            ranking.base_shortlist_ids,
            label=f"query {query_id!r}, arm {arm_name!r} base shortlist",
        )
        reranked_ids = _validate_ids(
            ranking.reranked_shortlist_ids,
            label=f"query {query_id!r}, arm {arm_name!r} reranked shortlist",
        )
        arms[arm_name] = {
            "coverage": {
                "query_id": coverage.query_id,
                "target_id": coverage.target_id,
                "candidate_count": coverage.candidate_count,
                "target_in_pool": coverage.target_in_pool,
            },
            "ranking": {
                "query_id": ranking.query_id,
                "candidate_count": ranking.candidate_count,
                "target_in_pool": ranking.target_in_pool,
                "base_target_rank": ranking.base_target_rank,
                "reranked_target_rank": ranking.reranked_target_rank,
                "base_shortlist_ids": list(base_ids),
                "reranked_shortlist_ids": list(reranked_ids),
            },
        }
    return {"schema_version": _SCHEMA_VERSION, "query_id": query_id, "arms": arms}


def _target_path(value: str | os.PathLike[str], *, label: str) -> Path:
    path = Path(value).expanduser()
    if not path.name or path.name in {".", ".."}:
        raise RankReceiptError(f"{label} must name a file")
    try:
        parent_info = path.parent.lstat()
    except FileNotFoundError as error:
        raise RankReceiptError(f"{label} parent directory does not exist: {path.parent}") from error
    if stat.S_ISLNK(parent_info.st_mode) or not stat.S_ISDIR(parent_info.st_mode):
        raise RankReceiptError(f"{label} parent must be an existing real directory")
    target = path.parent.resolve(strict=True) / path.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to overwrite {label}: {target}")
    return target


def _stage_file(directory: Path, *, prefix: str) -> tuple[int, Path]:
    try:
        descriptor, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=directory)
    except OSError as error:
        raise RankReceiptError(f"could not create staged receipt file in {directory}: {error}") from error
    return descriptor, Path(name)


def _unlink_if_owned(target: Path, staged: Path) -> None:
    try:
        target_info = target.stat()
        staged_info = staged.stat()
    except FileNotFoundError:
        return
    if (target_info.st_dev, target_info.st_ino) == (staged_info.st_dev, staged_info.st_ino):
        target.unlink(missing_ok=True)


def write_paired_rank_receipts(
    observations: Iterable[PairedScoringResult | PairedQueryObservation],
    receipt_path: str | os.PathLike[str],
    metadata_path: str | os.PathLike[str],
    *,
    checkpoint_sha256: str,
    coverage_summary_sha256: str,
    raw_validation_tsv_sha256: str,
    vector_bank_manifest_sha256: str,
    shortlist_k: int,
    expected_query_ids: Iterable[str],
    selected_cutoff: int = 1,
) -> dict[str, object]:
    """Stream observations to JSONL and publish a validated aggregate receipt.

    Target files are created with no-overwrite hard links only after the full
    denominator and every observation have passed ``evaluate_paired_rankings``.
    The metadata file is published last and serves as the completion marker.
    """
    query_ids = _validate_query_ids(expected_query_ids)
    shortlist_k = _positive_int(shortlist_k, label="shortlist_k")
    selected_cutoff = _positive_int(selected_cutoff, label="selected_cutoff")
    if selected_cutoff > shortlist_k:
        raise RankReceiptError("selected_cutoff must not exceed shortlist_k")
    input_binding = {
        "checkpoint_sha256": _require_sha256(checkpoint_sha256, label="checkpoint_sha256"),
        "coverage_summary_sha256": _require_sha256(
            coverage_summary_sha256, label="coverage_summary_sha256"
        ),
        "raw_validation_tsv_sha256": _require_sha256(
            raw_validation_tsv_sha256, label="raw_validation_tsv_sha256"
        ),
        "vector_bank_manifest_sha256": _require_sha256(
            vector_bank_manifest_sha256, label="vector_bank_manifest_sha256"
        ),
    }
    receipt_target = _target_path(receipt_path, label="receipt_path")
    metadata_target = _target_path(metadata_path, label="metadata_path")
    if receipt_target == metadata_target:
        raise RankReceiptError("receipt_path and metadata_path must be different files")

    receipt_fd, receipt_stage = _stage_file(receipt_target.parent, prefix=".rank-receipt-")
    metadata_stage: Path | None = None
    metadata_fd: int | None = None
    receipt_published = False
    try:
        metadata_fd, metadata_stage = _stage_file(metadata_target.parent, prefix=".rank-metadata-")
        digest = hashlib.sha256()
        with os.fdopen(receipt_fd, "wb") as receipt_handle:
            receipt_fd = -1

            def serialized_observations() -> Iterator[PairedQueryObservation]:
                for value in observations:
                    observation = _extract_observation(value)
                    record = _observation_record(observation)
                    line = _canonical_json(record) + b"\n"
                    if len(line) > _MAX_RECEIPT_LINE_BYTES:
                        raise RankReceiptError(
                            f"query {observation.query_id!r} JSONL record exceeds "
                            f"{_MAX_RECEIPT_LINE_BYTES} bytes"
                        )
                    receipt_handle.write(line)
                    digest.update(line)
                    yield observation

            aggregate = evaluate_paired_rankings(
                query_ids,
                serialized_observations(),
                shortlist_k=shortlist_k,
                selected_cutoff=selected_cutoff,
                expected_query_count=len(query_ids),
                arm_names=DEFAULT_ARM_NAMES,
            )
            receipt_handle.flush()
            os.fsync(receipt_handle.fileno())

        receipt_sha256 = digest.hexdigest()
        metadata: dict[str, object] = {
            "schema_version": _SCHEMA_VERSION,
            "kind": _KIND,
            "status": "complete",
            "receipt_file": receipt_target.name,
            "receipt_sha256": receipt_sha256,
            "input_binding": input_binding,
            "shortlist_k": shortlist_k,
            "selected_cutoff": selected_cutoff,
            "arm_order": list(DEFAULT_ARM_NAMES),
            "ordered_query_ids": list(query_ids),
            "query_count": len(query_ids),
            "aggregate": _aggregate_summary(aggregate),
        }
        metadata_bytes = _canonical_json(metadata) + b"\n"
        if len(metadata_bytes) > _MAX_METADATA_BYTES:
            raise RankReceiptError(f"metadata exceeds {_MAX_METADATA_BYTES} bytes")
        assert metadata_fd is not None and metadata_stage is not None
        with os.fdopen(metadata_fd, "wb") as metadata_handle:
            metadata_fd = None
            metadata_handle.write(metadata_bytes)
            metadata_handle.flush()
            os.fsync(metadata_handle.fileno())

        # os.link provides an atomic no-overwrite publication on the same volume.
        os.link(receipt_stage, receipt_target)
        receipt_published = True
        os.link(metadata_stage, metadata_target)
        return metadata
    except BaseException:
        if receipt_published and metadata_stage is not None:
            _unlink_if_owned(receipt_target, receipt_stage)
        raise
    finally:
        if receipt_fd >= 0:
            os.close(receipt_fd)
        if metadata_fd is not None:
            os.close(metadata_fd)
        receipt_stage.unlink(missing_ok=True)
        if metadata_stage is not None:
            metadata_stage.unlink(missing_ok=True)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RankReceiptError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise RankReceiptError(f"non-finite JSON numeric constant {value!r} is not allowed")


def _parse_json(raw: bytes, *, label: str) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RankReceiptError(f"invalid UTF-8 JSON in {label}: {error}") from error


def _observation_from_record(value: object, *, line_number: int) -> PairedQueryObservation:
    if not isinstance(value, dict) or set(value) != _RECORD_KEYS:
        raise RankReceiptError(f"JSONL row {line_number} must contain exactly {_RECORD_KEYS!r}")
    if type(value["schema_version"]) is not int or value["schema_version"] != _SCHEMA_VERSION:
        raise RankReceiptError(f"JSONL row {line_number} has an unsupported schema_version")
    query_id = value["query_id"]
    if not isinstance(query_id, str) or not query_id or len(query_id) > 1024:
        raise RankReceiptError(f"JSONL row {line_number} has an invalid query_id")
    arms_raw = value["arms"]
    if not isinstance(arms_raw, dict) or set(arms_raw) != set(DEFAULT_ARM_NAMES):
        raise RankReceiptError(f"JSONL row {line_number} arms differ from {DEFAULT_ARM_NAMES!r}")

    arms: dict[str, ArmQueryObservation] = {}
    for arm_name in DEFAULT_ARM_NAMES:
        arm_raw = arms_raw[arm_name]
        if not isinstance(arm_raw, dict) or set(arm_raw) != _ARM_KEYS:
            raise RankReceiptError(f"JSONL row {line_number}, arm {arm_name!r} has invalid fields")
        coverage_raw = arm_raw["coverage"]
        ranking_raw = arm_raw["ranking"]
        if not isinstance(coverage_raw, dict) or set(coverage_raw) != _COVERAGE_KEYS:
            raise RankReceiptError(f"JSONL row {line_number}, arm {arm_name!r} coverage has invalid fields")
        if not isinstance(ranking_raw, dict) or set(ranking_raw) != _RANKING_KEYS:
            raise RankReceiptError(f"JSONL row {line_number}, arm {arm_name!r} ranking has invalid fields")
        for source, label in ((coverage_raw, "coverage"), (ranking_raw, "ranking")):
            if source["query_id"] != query_id:
                raise RankReceiptError(
                    f"JSONL row {line_number}, arm {arm_name!r} {label} query_id differs"
                )
        target_id = coverage_raw["target_id"]
        if not isinstance(target_id, str) or not target_id:
            raise RankReceiptError(f"JSONL row {line_number}, arm {arm_name!r} target_id is invalid")
        arms[arm_name] = ArmQueryObservation(
            coverage=CandidateCoverageRecord(
                query_id=query_id,
                target_id=target_id,
                candidate_count=coverage_raw["candidate_count"],
                target_in_pool=coverage_raw["target_in_pool"],
            ),
            ranking=ArmRankingObservation(
                query_id=query_id,
                candidate_count=ranking_raw["candidate_count"],
                target_in_pool=ranking_raw["target_in_pool"],
                base_target_rank=ranking_raw["base_target_rank"],
                reranked_target_rank=ranking_raw["reranked_target_rank"],
                base_shortlist_ids=ranking_raw["base_shortlist_ids"],
                reranked_shortlist_ids=ranking_raw["reranked_shortlist_ids"],
            ),
        )
    return PairedQueryObservation(query_id=query_id, arms=arms)


def _stable_regular_file(path: Path, *, label: str) -> tuple[int, int, int, int]:
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise RankReceiptError(f"{label} is missing: {path}") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RankReceiptError(f"{label} must be a regular nonsymlink file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _read_path(value: str | os.PathLike[str], *, label: str) -> Path:
    path = Path(value).expanduser()
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise RankReceiptError(f"{label} is missing: {path}") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RankReceiptError(f"{label} must be a regular nonsymlink file")
    return path.resolve(strict=True)


def _signature_matches(path: Path, expected: tuple[int, int, int, int], *, label: str) -> None:
    if _stable_regular_file(path, label=label) != expected:
        raise RankReceiptError(f"{label} changed while it was being read")


def _load_metadata(path: Path) -> dict[str, Any]:
    before = _stable_regular_file(path, label="metadata file")
    if before[2] > _MAX_METADATA_BYTES:
        raise RankReceiptError(f"metadata file exceeds {_MAX_METADATA_BYTES} bytes")
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            opened_signature = (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)
            if opened_signature != before:
                raise RankReceiptError("metadata file changed before it was opened")
            raw = handle.read(_MAX_METADATA_BYTES + 1)
            after = os.fstat(handle.fileno())
            after_signature = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    except OSError as error:
        raise RankReceiptError(f"could not read metadata file: {error}") from error
    if len(raw) > _MAX_METADATA_BYTES or after_signature != before:
        raise RankReceiptError("metadata file changed or exceeded its size limit")
    _signature_matches(path, before, label="metadata file")
    parsed = _parse_json(raw, label="metadata file")
    if not isinstance(parsed, dict) or set(parsed) != _METADATA_KEYS:
        raise RankReceiptError(f"metadata must contain exactly {_METADATA_KEYS!r}")
    return parsed


def read_paired_rank_receipts(
    receipt_path: str | os.PathLike[str],
    metadata_path: str | os.PathLike[str],
    *,
    checkpoint_sha256: str,
    coverage_summary_sha256: str,
    raw_validation_tsv_sha256: str,
    vector_bank_manifest_sha256: str,
    expected_shortlist_k: int,
    expected_query_ids: Iterable[str],
    expected_selected_cutoff: int = 1,
) -> dict[str, object]:
    """Verify bindings and replay the evaluator from one JSONL receipt pass."""
    query_ids = _validate_query_ids(expected_query_ids)
    shortlist_k = _positive_int(expected_shortlist_k, label="expected_shortlist_k")
    selected_cutoff = _positive_int(expected_selected_cutoff, label="expected_selected_cutoff")
    if selected_cutoff > shortlist_k:
        raise RankReceiptError("expected_selected_cutoff must not exceed expected_shortlist_k")
    expected_binding = {
        "checkpoint_sha256": _require_sha256(checkpoint_sha256, label="checkpoint_sha256"),
        "coverage_summary_sha256": _require_sha256(
            coverage_summary_sha256, label="coverage_summary_sha256"
        ),
        "raw_validation_tsv_sha256": _require_sha256(
            raw_validation_tsv_sha256, label="raw_validation_tsv_sha256"
        ),
        "vector_bank_manifest_sha256": _require_sha256(
            vector_bank_manifest_sha256, label="vector_bank_manifest_sha256"
        ),
    }
    receipt = _read_path(receipt_path, label="JSONL receipt")
    metadata_file = _read_path(metadata_path, label="metadata file")
    if receipt == metadata_file:
        raise RankReceiptError("receipt_path and metadata_path must be different files")
    metadata = _load_metadata(metadata_file)
    if (
        type(metadata["schema_version"]) is not int
        or metadata["schema_version"] != _SCHEMA_VERSION
        or metadata["kind"] != _KIND
    ):
        raise RankReceiptError("metadata schema or kind is unsupported")
    if metadata["status"] != "complete":
        raise RankReceiptError("metadata does not mark a complete receipt")
    if not isinstance(metadata["receipt_file"], str) or metadata["receipt_file"] != receipt.name:
        raise RankReceiptError("metadata receipt_file differs from the supplied receipt path")
    expected_receipt_sha256 = _require_sha256(metadata["receipt_sha256"], label="receipt_sha256")
    if metadata["input_binding"] != expected_binding:
        raise RankReceiptError("metadata input bindings differ from the caller-supplied digests")
    if (
        type(metadata["shortlist_k"]) is not int
        or type(metadata["selected_cutoff"]) is not int
        or metadata["shortlist_k"] != shortlist_k
        or metadata["selected_cutoff"] != selected_cutoff
    ):
        raise RankReceiptError("metadata shortlist K or selected cutoff differs from the caller")
    if metadata["arm_order"] != list(DEFAULT_ARM_NAMES):
        raise RankReceiptError("metadata arm order differs from the paired evaluator")
    if (
        not isinstance(metadata["ordered_query_ids"], list)
        or metadata["ordered_query_ids"] != list(query_ids)
    ):
        raise RankReceiptError("metadata ordered query IDs differ from the expected validation order")
    if type(metadata["query_count"]) is not int or metadata["query_count"] != len(query_ids):
        raise RankReceiptError("metadata query_count differs from the expected denominator")

    receipt_signature = _stable_regular_file(receipt, label="JSONL receipt")
    digest = hashlib.sha256()
    line_number = 0
    with receipt.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        opened_signature = (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)
        if opened_signature != receipt_signature:
            raise RankReceiptError("JSONL receipt changed before it was opened")

        def observations() -> Iterator[PairedQueryObservation]:
            nonlocal line_number
            while True:
                raw = handle.readline(_MAX_RECEIPT_LINE_BYTES + 1)
                if not raw:
                    break
                line_number += 1
                if len(raw) > _MAX_RECEIPT_LINE_BYTES:
                    raise RankReceiptError(
                        f"JSONL row {line_number} exceeds {_MAX_RECEIPT_LINE_BYTES} bytes"
                    )
                if not raw.endswith(b"\n"):
                    raise RankReceiptError(f"JSONL row {line_number} is not newline terminated")
                content = raw[:-1]
                if not content:
                    raise RankReceiptError(f"JSONL row {line_number} is empty")
                digest.update(raw)
                yield _observation_from_record(
                    _parse_json(content, label=f"JSONL row {line_number}"),
                    line_number=line_number,
                )

        aggregate = evaluate_paired_rankings(
            query_ids,
            observations(),
            shortlist_k=shortlist_k,
            selected_cutoff=selected_cutoff,
            expected_query_count=len(query_ids),
            arm_names=DEFAULT_ARM_NAMES,
        )
        after = os.fstat(handle.fileno())
        after_signature = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if after_signature != receipt_signature:
        raise RankReceiptError("JSONL receipt changed while it was being read")
    _signature_matches(receipt, receipt_signature, label="JSONL receipt")
    observed_receipt_sha256 = digest.hexdigest()
    if observed_receipt_sha256 != expected_receipt_sha256:
        raise RankReceiptError("JSONL receipt SHA-256 differs from its completion metadata")
    recomputed_summary = _aggregate_summary(aggregate)
    if _canonical_json(metadata["aggregate"]) != _canonical_json(recomputed_summary):
        raise RankReceiptError("stored aggregate metrics or signed contrasts differ from JSONL readback")
    return {
        "metadata": metadata,
        "aggregate": aggregate,
        "receipt_sha256": observed_receipt_sha256,
    }


__all__ = [
    "RankReceiptError",
    "read_paired_rank_receipts",
    "write_paired_rank_receipts",
]
