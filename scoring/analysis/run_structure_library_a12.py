"""Run the frozen A12 structure-library bank and paired replay.

This entry point only orchestrates the existing digest-bound A12, coverage,
spectrum, vector-bank, paired-scoring, and rank-receipt modules.  Formal
inference requires an explicit ``cuda:N`` device.  Host storage roots, memory
guards, resource admission, and budgets are supplied by the managed launcher.

The JSON config is intentionally explicit.  Its immutable ``protocol`` fields
must describe the full 19,423-query A12 validation axis, six fixed exclusions,
the v4 approved SQLite index, top-256, and the selected A12 seed-42 epoch-22
checkpoint.  ``limits`` and ``budgets`` have no defaults.  ``build-bank``
prints the vector-bank manifest digest; use that digest in the subsequent
replay/verify config as ``fingerprints.vector_bank_manifest_sha256``.

Example config shape (all paths and limits are placeholders, not defaults)::

    {
      "schema_version": 1,
      "paths": {
        "coverage_run_dir": "/storage/.../coverage_v4_run",
        "raw_validation_tsv": "/storage/.../MassSpecGym1.5.tsv",
        "official_candidate_json": "/storage/.../MassSpecGym1.5_retrieval_candidates_mass.json",
        "structure_library_tsv": "/storage/.../MassSpecGym_retrieval_molecules_pubchem_118M.tsv",
        "checkpoint": "/storage/.../alignment42_topk256/best_model_stage2.pth",
        "selection": "/storage/.../alignment42_topk256/alignment_selection.json",
        "runtime_params": "/storage/.../runtime_params.yaml",
        "storage_root": "/storage/.../l02_a12_run",
        "vector_bank_dir": "/storage/.../l02_a12_run/vector_bank",
        "spool_directory": "/storage/.../l02_a12_run/spool",
        "rank_receipt": "/storage/.../l02_a12_run/ranks.jsonl",
        "rank_metadata": "/storage/.../l02_a12_run/ranks.json"
      },
      "fingerprints": {
        "coverage_summary_sha256": "<trusted v4 summary digest>",
        "raw_validation_tsv_sha256": "50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a",
        "official_candidate_json_sha256": "9536a330cba24c399271364889119f90124579400dba14e9f78630c75c13c73a",
        "structure_library_tsv_sha256": "435f66135f1d22c4dfe01611c97e55c1f7cf67ad1d5d74db40f43179864b7e60",
        "structure_library_index_sha256": "<v4 summary SQLite digest>",
        "checkpoint_sha256": "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584",
        "selection_sha256": "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af",
        "runtime_params_sha256": "4eb0dbc35245f01703c1ea4255ea0d1eb5ebbb6a43d0caf3dd76afa30cbec81d",
        "encoder_spec_sha256": "<value printed by --show-spec-sha256>"
      },
      "protocol": {
        "expected_total_source_rows": 231104,
        "raw_validation_rows": 19429,
        "retained_validation_rows": 19423,
        "excluded_validation_indices": [7686, 7687, 7688, 8464, 8465, 8466],
        "shortlist_k": 256,
        "selected_cutoff": 1,
        "ppm": 10.0,
        "vector_bank_row_count": 17618971
      },
      "limits": {
        "sqlite_cache_mib": 64,
        "max_spectra_per_batch": 1,
        "max_raw_peaks_per_spectrum": 512,
        "max_graphs_per_batch": 32,
        "max_nodes_per_graph": 10000,
        "max_nodes_per_batch": 100000,
        "max_edges_per_batch": 500000,
        "max_smiles_chars": 65536,
        "max_reference_pairs": 1,
        "vector_chunk_rows": 32,
        "vector_max_read_rows": 32,
        "replay_chunk_size": 32,
        "max_line_bytes": 1048576,
        "max_columns": 128,
        "max_identifier_chars": 1024,
        "max_adduct_chars": 256
      },
      "budgets": {
        "max_vector_bank_disk_bytes": 40000000000,
        "max_replay_spool_bytes": 4000000
      }
    }

The numerical limits above only illustrate the schema; callers must replace
them with the reviewed limits and budgets for the actual managed run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from SpecEmbedding.utils.structure_library_a12_replay import (  # noqa: E402
    iter_a12_mass_replay,
)
from SpecEmbedding.utils.structure_library_a12_spec import (  # noqa: E402
    A12_BEST_EPOCH,
    A12_CHECKPOINT_SHA256,
    A12_EMBEDDING_DIM,
    A12_SEED,
    A12_SELECTION_SHA256,
    A12_TOKENIZER_MAX_LEN,
    FROZEN_A12_MODEL_CONFIG,
)
from SpecEmbedding.utils.structure_library_candidates import (  # noqa: E402
    StructureLibraryIndex,
)
from SpecEmbedding.utils.structure_library_paired_scoring import PairedScoringResult  # noqa: E402
from SpecEmbedding.utils.structure_library_rank_receipts import (  # noqa: E402
    read_paired_rank_receipts,
    write_paired_rank_receipts,
)
from SpecEmbedding.utils.structure_library_replay_inputs import (  # noqa: E402
    open_structure_library_replay_inputs,
)
from SpecEmbedding.utils.structure_library_validation_spectra import (  # noqa: E402
    open_validation_spectra,
)
from SpecEmbedding.utils.structure_library_vector_bank import (  # noqa: E402
    EMBEDDING_DIM,
    MANIFEST_BUDGET_BYTES,
    MANIFEST_FILENAME,
    MAX_CHUNK_ROWS,
    MAX_READ_ROWS,
    SOURCE_ROW_FILENAME,
    VECTOR_FILENAME,
    StructureLibraryVectorBank,
    build_structure_library_vector_bank,
)

EXPECTED_RAW_VALIDATION_SHA256 = "50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a"
EXPECTED_OFFICIAL_CANDIDATE_SHA256 = "9536a330cba24c399271364889119f90124579400dba14e9f78630c75c13c73a"
EXPECTED_STRUCTURE_LIBRARY_SHA256 = "435f66135f1d22c4dfe01611c97e55c1f7cf67ad1d5d74db40f43179864b7e60"
EXPECTED_RUNTIME_PARAMS_SHA256 = "4eb0dbc35245f01703c1ea4255ea0d1eb5ebbb6a43d0caf3dd76afa30cbec81d"
EXPECTED_RUNTIME_PARAMS_FILENAME = "runtime_params.yaml"
EXPECTED_TOTAL_SOURCE_ROWS = 231_104
EXPECTED_MAX_RAW_LINE_BYTES = 10_072
EXPECTED_MAX_RAW_PEAKS = 299
EXPECTED_RAW_VALIDATION_ROWS = 19_429
EXPECTED_RETAINED_VALIDATION_ROWS = 19_423
EXPECTED_EXCLUSIONS = (7686, 7687, 7688, 8464, 8465, 8466)
EXPECTED_ORIGINAL_LIBRARY_ROWS = 17_618_970
EXPECTED_RECOVERY_SOURCE_ROWS = (102_301_088,)
EXPECTED_LIBRARY_ROWS = 17_618_971
EXPECTED_SHORTLIST_K = 256
EXPECTED_SELECTED_CUTOFF = 1
EXPECTED_PPM = 10.0
EXPECTED_ADDUCT_TRANSFORMS = {
    "[M+H]+": (1.0, -1.007276),
    "[M+Na]+": (1.0, -22.989218),
}
_SUMMARY_NAME = "summary.json"
_QUERY_COVERAGE_NAME = "query_coverage.tsv"
_INDEX_NAME = "structure_library.sqlite"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_HASH_BLOCK_BYTES = 4 * 1024 * 1024
_MAX_SUMMARY_BYTES = 16 * 1024 * 1024
_PROTOCOL_KEYS = {
    "expected_total_source_rows",
    "raw_validation_rows",
    "retained_validation_rows",
    "excluded_validation_indices",
    "shortlist_k",
    "selected_cutoff",
    "ppm",
    "vector_bank_row_count",
}
_LIMIT_KEYS = {
    "sqlite_cache_mib",
    "max_spectra_per_batch",
    "max_raw_peaks_per_spectrum",
    "max_graphs_per_batch",
    "max_nodes_per_graph",
    "max_nodes_per_batch",
    "max_edges_per_batch",
    "max_smiles_chars",
    "max_reference_pairs",
    "vector_chunk_rows",
    "vector_max_read_rows",
    "replay_chunk_size",
    "max_line_bytes",
    "max_columns",
    "max_identifier_chars",
    "max_adduct_chars",
}
_BUDGET_KEYS = {"max_vector_bank_disk_bytes", "max_replay_spool_bytes"}
_CANDIDATE_CONTEXT_FIELDS = (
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
_PATH_KEYS_BASE = {
    "coverage_run_dir",
    "raw_validation_tsv",
    "official_candidate_json",
    "structure_library_tsv",
    "checkpoint",
    "selection",
    "runtime_params",
    "storage_root",
    "vector_bank_dir",
}
_PATH_KEYS_REPLAY = {"spool_directory", "rank_receipt", "rank_metadata"}
_PATH_KEYS_VERIFY = {"rank_receipt", "rank_metadata"}
_FINGERPRINT_KEYS_BASE = {
    "coverage_summary_sha256",
    "raw_validation_tsv_sha256",
    "official_candidate_json_sha256",
    "structure_library_tsv_sha256",
    "structure_library_index_sha256",
    "checkpoint_sha256",
    "selection_sha256",
    "runtime_params_sha256",
    "encoder_spec_sha256",
}
_FINGERPRINT_KEYS_BANK = _FINGERPRINT_KEYS_BASE | {"vector_bank_manifest_sha256"}


class A12RunnerError(ValueError):
    """A runner configuration or binding failed closed."""


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


_A12_ENCODER_SPEC = {
    "kind": "frozen_a12_molecule_encoder_spec",
    "version": 1,
    "checkpoint_sha256": A12_CHECKPOINT_SHA256,
    "selection_sha256": A12_SELECTION_SHA256,
    "runtime_params_sha256": EXPECTED_RUNTIME_PARAMS_SHA256,
    "seed": A12_SEED,
    "best_epoch": A12_BEST_EPOCH,
    "model_config": FROZEN_A12_MODEL_CONFIG,
    "spectrum_tokenizer": {
        "max_len": A12_TOKENIZER_MAX_LEN,
        "inputs": ["mz", "intensity", "mask"],
        "augmentation": "none",
    },
    "molecule_graph": {
        "policy": "rdkit_sanitized",
        "node_feature_columns": 6,
        "edge_feature_columns": 3,
        "graph_size_feature_columns": 2,
    },
    "embedding": {
        "dimension": A12_EMBEDDING_DIM,
        "dtype": "float32",
        "normalization": "l2",
    },
    "score": "unscaled_float32_dot_product",
}
EXPECTED_ENCODER_SPEC_SHA256 = hashlib.sha256(_canonical_json(_A12_ENCODER_SPEC)).hexdigest()


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise A12RunnerError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _parse_json_bytes(raw: bytes, *, label: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_object_without_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise A12RunnerError(f"{label} is not valid UTF-8 JSON: {error}") from error


def _require_mapping(value: object, *, label: str, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise A12RunnerError(f"{label} must be a JSON object")
    observed = set(value)
    missing = sorted(keys - observed)
    extra = sorted(observed - keys)
    if missing or extra:
        raise A12RunnerError(f"{label} key mismatch; missing={missing}, extra={extra}")
    return value


def _positive_int(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise A12RunnerError(f"{label} must be an explicitly supplied positive integer")
    return value


def _sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise A12RunnerError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _stat_signature(path: Path) -> tuple[int, int, int, int]:
    info = path.stat()
    return int(info.st_dev), int(info.st_ino), int(info.st_size), int(info.st_mtime_ns)


def _require_absolute_path(value: object, *, label: str) -> Path:
    if not isinstance(value, (str, os.PathLike)) or not os.fspath(value):
        raise A12RunnerError(f"{label} must be a nonempty absolute path")
    path = Path(value)
    if not path.is_absolute():
        raise A12RunnerError(f"{label} must be absolute")
    return path


def _require_regular_file(value: object, *, label: str) -> Path:
    path = _require_absolute_path(value, label=label)
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise A12RunnerError(f"{label} does not exist: {path}") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise A12RunnerError(f"{label} must be a regular non-symlink file: {path}")
    return path.resolve(strict=True)


def _require_real_directory(value: object, *, label: str) -> Path:
    path = _require_absolute_path(value, label=label)
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise A12RunnerError(f"{label} does not exist: {path}") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise A12RunnerError(f"{label} must be an existing real directory: {path}")
    return path.resolve(strict=True)


def _outside_repository(path: Path, *, label: str) -> None:
    try:
        path.resolve(strict=True).relative_to(REPOSITORY_ROOT)
    except ValueError:
        return
    raise A12RunnerError(f"{label} must be outside the repository: {path}")


def _under_root(path: Path, root: Path, *, label: str) -> None:
    try:
        path.resolve(strict=True).relative_to(root)
    except ValueError as error:
        raise A12RunnerError(f"{label} must be inside storage_root: {path}") from error


def _hash_regular_file(
    path: Path,
    *,
    expected_sha256: str,
    label: str,
    expected_size: int | None = None,
) -> tuple[str, int, tuple[int, int, int, int]]:
    """Hash a stable, regular file without following symlinks."""
    try:
        before_info = path.lstat()
    except FileNotFoundError as error:
        raise A12RunnerError(f"{label} does not exist: {path}") from error
    if stat.S_ISLNK(before_info.st_mode) or not stat.S_ISREG(before_info.st_mode):
        raise A12RunnerError(f"{label} must be a regular non-symlink file: {path}")
    before = _stat_signature(path)
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        opened_signature = (
            int(opened.st_dev), int(opened.st_ino), int(opened.st_size), int(opened.st_mtime_ns)
        )
        if opened_signature != before:
            raise A12RunnerError(f"{label} changed before hashing began")
        while True:
            block = handle.read(_HASH_BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
            byte_count += len(block)
        after_handle = os.fstat(handle.fileno())
        after_handle_signature = (
            int(after_handle.st_dev), int(after_handle.st_ino), int(after_handle.st_size),
            int(after_handle.st_mtime_ns),
        )
    after = _stat_signature(path)
    actual_sha256 = digest.hexdigest()
    if before != after_handle_signature or before != after or byte_count != before[2]:
        raise A12RunnerError(f"{label} changed while hashing")
    if actual_sha256 != expected_sha256:
        raise A12RunnerError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    if expected_size is not None and byte_count != expected_size:
        raise A12RunnerError(
            f"{label} byte count mismatch: expected {expected_size}, got {byte_count}"
        )
    return actual_sha256, byte_count, before


def _read_small_json(path: Path, *, expected_sha256: str, label: str) -> Mapping[str, Any]:
    path = _require_regular_file(str(path), label=label)
    if path.stat().st_size > _MAX_SUMMARY_BYTES:
        raise A12RunnerError(f"{label} exceeds {_MAX_SUMMARY_BYTES} bytes")
    before = _stat_signature(path)
    raw = path.read_bytes()
    after = _stat_signature(path)
    if before != after:
        raise A12RunnerError(f"{label} changed while being read")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise A12RunnerError(f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    payload = _parse_json_bytes(raw, label=label)
    if not isinstance(payload, Mapping):
        raise A12RunnerError(f"{label} must contain a JSON object")
    return payload


def _validate_config(raw: object, *, command: str) -> dict[str, Any]:
    if command not in {"build-bank", "replay", "verify", "report"}:
        raise A12RunnerError(f"unsupported command: {command}")
    if not isinstance(raw, Mapping):
        raise A12RunnerError("config must be a JSON object")
    _require_mapping(raw, label="config", keys={"schema_version", "paths", "fingerprints", "protocol", "limits", "budgets"})
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise A12RunnerError("unsupported config schema_version")

    required_paths = _PATH_KEYS_BASE | (
        _PATH_KEYS_REPLAY if command == "replay" else _PATH_KEYS_VERIFY if command in {"verify", "report"} else set()
    )
    paths_raw = _require_mapping(raw["paths"], label="paths", keys=required_paths)
    paths = {
        name: _require_absolute_path(paths_raw[name], label=f"paths.{name}")
        for name in required_paths
    }

    required_fingerprints = _FINGERPRINT_KEYS_BANK if command in {"replay", "verify", "report"} else _FINGERPRINT_KEYS_BASE
    fingerprints_raw = _require_mapping(
        raw["fingerprints"], label="fingerprints", keys=required_fingerprints
    )
    fingerprints = {
        name: _sha256(fingerprints_raw[name], label=f"fingerprints.{name}")
        for name in required_fingerprints
    }
    fixed_fingerprints = {
        "raw_validation_tsv_sha256": EXPECTED_RAW_VALIDATION_SHA256,
        "official_candidate_json_sha256": EXPECTED_OFFICIAL_CANDIDATE_SHA256,
        "structure_library_tsv_sha256": EXPECTED_STRUCTURE_LIBRARY_SHA256,
        "checkpoint_sha256": A12_CHECKPOINT_SHA256,
        "selection_sha256": A12_SELECTION_SHA256,
        "runtime_params_sha256": EXPECTED_RUNTIME_PARAMS_SHA256,
        "encoder_spec_sha256": EXPECTED_ENCODER_SPEC_SHA256,
    }
    for name, expected in fixed_fingerprints.items():
        if fingerprints[name] != expected:
            raise A12RunnerError(f"fingerprints.{name} is not the fixed L02/A12 artifact digest")

    protocol = dict(_require_mapping(raw["protocol"], label="protocol", keys=_PROTOCOL_KEYS))
    int_protocol = {
        "expected_total_source_rows": EXPECTED_TOTAL_SOURCE_ROWS,
        "raw_validation_rows": EXPECTED_RAW_VALIDATION_ROWS,
        "retained_validation_rows": EXPECTED_RETAINED_VALIDATION_ROWS,
        "shortlist_k": EXPECTED_SHORTLIST_K,
        "selected_cutoff": EXPECTED_SELECTED_CUTOFF,
        "vector_bank_row_count": EXPECTED_LIBRARY_ROWS,
    }
    for name, expected in int_protocol.items():
        observed = _positive_int(protocol[name], label=f"protocol.{name}")
        if expected is not None and observed != expected:
            raise A12RunnerError(f"protocol.{name} must be {expected}")
    if protocol["excluded_validation_indices"] != list(EXPECTED_EXCLUSIONS):
        raise A12RunnerError("protocol.excluded_validation_indices differs from the fixed A12 six-row exclusion set")
    if isinstance(protocol["ppm"], bool) or not isinstance(protocol["ppm"], (int, float)):
        raise A12RunnerError("protocol.ppm must be explicitly numeric")
    if float(protocol["ppm"]) != EXPECTED_PPM:
        raise A12RunnerError("protocol.ppm must be the fixed 10 ppm window")
    protocol["ppm"] = float(protocol["ppm"])

    limits = dict(_require_mapping(raw["limits"], label="limits", keys=_LIMIT_KEYS))
    for name, value in limits.items():
        limits[name] = _positive_int(value, label=f"limits.{name}")
    if limits["sqlite_cache_mib"] > 512:
        raise A12RunnerError("limits.sqlite_cache_mib exceeds the index reader maximum of 512 MiB")
    if limits["vector_chunk_rows"] > MAX_CHUNK_ROWS:
        raise A12RunnerError(f"limits.vector_chunk_rows exceeds {MAX_CHUNK_ROWS}")
    if limits["vector_max_read_rows"] > MAX_READ_ROWS:
        raise A12RunnerError(f"limits.vector_max_read_rows exceeds {MAX_READ_ROWS}")
    if limits["max_spectra_per_batch"] < 1:
        raise A12RunnerError("limits.max_spectra_per_batch must be positive")
    if limits["max_raw_peaks_per_spectrum"] < EXPECTED_MAX_RAW_PEAKS:
        raise A12RunnerError(
            f"limits.max_raw_peaks_per_spectrum must cover the observed {EXPECTED_MAX_RAW_PEAKS}-peak maximum"
        )
    if limits["max_line_bytes"] < EXPECTED_MAX_RAW_LINE_BYTES:
        raise A12RunnerError(
            f"limits.max_line_bytes must cover the observed {EXPECTED_MAX_RAW_LINE_BYTES}-byte maximum line"
        )
    if limits["vector_chunk_rows"] > limits["max_graphs_per_batch"]:
        raise A12RunnerError("vector chunk exceeds the configured A12 graph batch limit")
    if limits["replay_chunk_size"] > min(limits["max_graphs_per_batch"], limits["vector_max_read_rows"]):
        raise A12RunnerError("replay chunk exceeds the A12 graph or vector read limit")

    budgets = dict(_require_mapping(raw["budgets"], label="budgets", keys=_BUDGET_KEYS))
    for name, value in budgets.items():
        budgets[name] = _positive_int(value, label=f"budgets.{name}")
    vector_bytes = protocol["vector_bank_row_count"] * (EMBEDDING_DIM * 4 + 8)
    minimum_bank_bytes = vector_bytes + MANIFEST_BUDGET_BYTES
    if budgets["max_vector_bank_disk_bytes"] < minimum_bank_bytes:
        raise A12RunnerError(
            "budgets.max_vector_bank_disk_bytes is below the exact full vector-bank size plus manifest allowance"
        )

    storage_root = _require_real_directory(paths["storage_root"], label="paths.storage_root")
    _outside_repository(storage_root, label="paths.storage_root")
    paths["storage_root"] = storage_root
    for name in (
        "raw_validation_tsv", "official_candidate_json", "structure_library_tsv",
        "checkpoint", "selection", "runtime_params",
    ):
        paths[name] = _require_regular_file(paths[name], label=f"paths.{name}")
    paths["coverage_run_dir"] = _require_real_directory(paths["coverage_run_dir"], label="paths.coverage_run_dir")
    paths["vector_bank_dir"] = _require_real_directory(paths["vector_bank_dir"], label="paths.vector_bank_dir")
    _outside_repository(paths["vector_bank_dir"], label="paths.vector_bank_dir")
    _under_root(paths["vector_bank_dir"], storage_root, label="paths.vector_bank_dir")
    expected_selection = paths["checkpoint"].parent / "alignment_selection.json"
    if paths["selection"] != expected_selection.resolve(strict=True):
        raise A12RunnerError("paths.selection must be the checkpoint's sibling alignment_selection.json")
    expected_runtime_params = paths["checkpoint"].parent.parent / EXPECTED_RUNTIME_PARAMS_FILENAME
    if paths["runtime_params"] != expected_runtime_params.resolve(strict=True):
        raise A12RunnerError(
            "paths.runtime_params must be the fixed A12 run's parent runtime_params.yaml"
        )

    if command == "build-bank":
        if any(paths["vector_bank_dir"].iterdir()):
            raise A12RunnerError("build-bank requires a dedicated, empty vector_bank_dir")
    else:
        for name in (MANIFEST_FILENAME, VECTOR_FILENAME, SOURCE_ROW_FILENAME):
            artifact = paths["vector_bank_dir"] / name
            _require_regular_file(str(artifact), label=f"vector-bank {name}")
        lock = paths["vector_bank_dir"] / ".structure_library_vector_bank.lock"
        if lock.exists() or lock.is_symlink():
            raise A12RunnerError("vector bank has an active or stale build lock")

    if command in {"replay", "verify", "report"}:
        if command == "replay":
            paths["spool_directory"] = _require_real_directory(
                paths["spool_directory"], label="paths.spool_directory"
            )
        paths["rank_receipt"] = _require_absolute_path(paths["rank_receipt"], label="paths.rank_receipt")
        paths["rank_metadata"] = _require_absolute_path(paths["rank_metadata"], label="paths.rank_metadata")
        if command == "replay":
            _outside_repository(paths["spool_directory"], label="paths.spool_directory")
            _under_root(paths["spool_directory"], storage_root, label="paths.spool_directory")
            if paths["spool_directory"] == paths["rank_receipt"].parent or paths["spool_directory"] == paths["rank_metadata"].parent:
                raise A12RunnerError("spool_directory must be separate from rank-receipt output directories")
        if paths["rank_receipt"].resolve() == paths["rank_metadata"].resolve():
            raise A12RunnerError("rank_receipt and rank_metadata paths must differ")
        for name in ("rank_receipt", "rank_metadata"):
            parent = _require_real_directory(str(paths[name].parent), label=f"parent of paths.{name}")
            _outside_repository(parent, label=f"parent of paths.{name}")
            _under_root(parent, storage_root, label=f"parent of paths.{name}")
            if command == "replay" and (paths[name].exists() or paths[name].is_symlink()):
                raise A12RunnerError(f"refusing to overwrite existing {name}: {paths[name]}")
            if command in {"verify", "report"}:
                paths[name] = _require_regular_file(str(paths[name]), label=f"paths.{name}")
            else:
                paths[name] = parent / paths[name].name
        if command == "replay" and any(paths["spool_directory"].iterdir()):
            raise A12RunnerError("replay requires a dedicated, empty spool_directory")

    return {
        "schema_version": 1,
        "paths": paths,
        "fingerprints": fingerprints,
        "protocol": protocol,
        "limits": limits,
        "budgets": budgets,
    }


def load_config(path: str | os.PathLike[str], *, command: str) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    config_path = _require_regular_file(str(config_path), label="config file")
    if config_path.stat().st_size > _MAX_SUMMARY_BYTES:
        raise A12RunnerError("config file exceeds the bounded JSON size")
    raw = _parse_json_bytes(config_path.read_bytes(), label="config file")
    return _validate_config(raw, command=command)


def _verify_source_binding(
    summary: Mapping[str, Any], config: Mapping[str, Any], *, key: str, path_key: str, fingerprint_key: str
) -> None:
    sources = summary.get("sources")
    if not isinstance(sources, Mapping) or key not in sources or not isinstance(sources[key], Mapping):
        raise A12RunnerError(f"coverage summary lacks source binding {key!r}")
    source = sources[key]
    expected = config["fingerprints"][fingerprint_key]
    if source.get("sha256") != expected:
        raise A12RunnerError(f"coverage {key} SHA-256 differs from the explicitly supplied input digest")
    recorded_path_value = source.get("path")
    if not isinstance(recorded_path_value, str) or not recorded_path_value:
        raise A12RunnerError(f"coverage {key} source path is missing")
    recorded_path = Path(recorded_path_value)
    if not recorded_path.is_absolute():
        raise A12RunnerError(f"coverage {key} source path is not absolute")
    if recorded_path.resolve(strict=True) != config["paths"][path_key]:
        raise A12RunnerError(f"coverage {key} path differs from the explicitly supplied local input")
    if source.get("stat_before") != source.get("stat_after"):
        raise A12RunnerError(f"coverage {key} changed during the candidate-coverage run")


def _validate_recovered_candidate_row_count(
    report: Mapping[str, Any], recovery: Mapping[str, Any]
) -> int:
    """Bind the preserved v2 report count to the one audited v4 inserted row."""
    original_count = report.get("candidate_source_rows")
    inserted_rows = recovery.get("inserted_rows")
    decisions = recovery.get("row_decisions")
    if type(original_count) is not int or original_count != EXPECTED_ORIGINAL_LIBRARY_ROWS:
        raise A12RunnerError("v4 must preserve the original report count of 17,618,970 candidate rows")
    if not isinstance(inserted_rows, list) or tuple(inserted_rows) != EXPECTED_RECOVERY_SOURCE_ROWS:
        raise A12RunnerError("v4 recovery must add only the audited source row 102301088")
    if not isinstance(decisions, list):
        raise A12RunnerError("v4 recovery lacks its row-decision records")
    matching = [
        row for row in decisions
        if isinstance(row, Mapping) and row.get("source_row") in EXPECTED_RECOVERY_SOURCE_ROWS
    ]
    if len(matching) != 1:
        raise A12RunnerError("v4 recovery does not contain exactly one decision for its inserted source row")
    decision = matching[0]
    if (
        decision.get("disposition") != "inserted_exact_mass_recovery"
        or decision.get("identity_status") != "ok"
        or decision.get("rdkit_exact_mass_in_union") is not True
        or decision.get("target_link") is not False
    ):
        raise A12RunnerError("v4 inserted source row lacks its approved candidate-window evidence")
    observed_final_count = original_count + len(inserted_rows)
    if observed_final_count != EXPECTED_LIBRARY_ROWS:
        raise A12RunnerError("original report and recovery count do not equal the vector-bank row count")
    return observed_final_count


def read_ordered_query_axis(
    query_path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    raw_validation_rows: int,
    retained_validation_rows: int,
    excluded_validation_indices: Sequence[int],
) -> tuple[str, ...]:
    """Read a digest-bound query TSV and enforce the complete retained index axis."""
    path = _require_regular_file(str(Path(query_path)), label="query_coverage.tsv")
    _hash_regular_file(
        path,
        expected_sha256=expected_sha256,
        label="query_coverage.tsv",
        expected_size=expected_size_bytes,
    )
    excluded = tuple(excluded_validation_indices)
    if len(set(excluded)) != len(excluded) or tuple(sorted(excluded)) != excluded:
        raise A12RunnerError("excluded validation indices must be sorted and unique")
    if any(type(value) is not int or value < 0 or value >= raw_validation_rows for value in excluded):
        raise A12RunnerError("excluded validation indices fall outside the raw validation axis")
    expected_indices = (index for index in range(raw_validation_rows) if index not in set(excluded))
    query_ids: list[str] = []
    seen: set[str] = set()
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise A12RunnerError("query_coverage.tsv has a missing or duplicate header")
            if not {"validation_index", "query_id"}.issubset(reader.fieldnames):
                raise A12RunnerError("query_coverage.tsv lacks the ordered validation query axis")
            for ordinal, row in enumerate(reader):
                if ordinal >= retained_validation_rows:
                    raise A12RunnerError("query_coverage.tsv exceeds the retained denominator")
                raw_index = row.get("validation_index")
                try:
                    observed_index = int(raw_index) if raw_index is not None else -1
                except (TypeError, ValueError) as error:
                    raise A12RunnerError(f"invalid validation_index at query row {ordinal}") from error
                expected_index = next(expected_indices, None)
                if observed_index != expected_index:
                    raise A12RunnerError(
                        f"query axis order mismatch at row {ordinal}: expected {expected_index}, got {observed_index}"
                    )
                query_id = row.get("query_id")
                if not isinstance(query_id, str) or not query_id or query_id.strip() != query_id:
                    raise A12RunnerError(f"invalid query_id at retained validation row {ordinal}")
                if query_id in seen:
                    raise A12RunnerError(f"duplicate query_id in validation axis: {query_id!r}")
                seen.add(query_id)
                query_ids.append(query_id)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise A12RunnerError(f"could not read ordered query axis: {error}") from error
    if len(query_ids) != retained_validation_rows:
        raise A12RunnerError(
            f"query axis has {len(query_ids)} rows; expected {retained_validation_rows}"
        )
    _hash_regular_file(
        path,
        expected_sha256=expected_sha256,
        label="query_coverage.tsv after axis read",
        expected_size=expected_size_bytes,
    )
    return tuple(query_ids)


def _summary_and_query_ids(config: Mapping[str, Any]) -> tuple[Mapping[str, Any], str, tuple[str, ...], Path]:
    coverage_dir: Path = config["paths"]["coverage_run_dir"]
    summary_path = coverage_dir / _SUMMARY_NAME
    expected_summary_sha = config["fingerprints"]["coverage_summary_sha256"]
    summary = _read_small_json(summary_path, expected_sha256=expected_summary_sha, label="coverage summary")

    if summary.get("coverage_scope") != "verified_candidate_windows":
        raise A12RunnerError("L02 requires the v4 verified-candidate-window coverage scope")
    if summary.get("run_id") != coverage_dir.name:
        raise A12RunnerError("coverage summary run_id differs from its directory name")
    protocol = summary.get("protocol")
    counts = summary.get("validation_counts")
    outputs = summary.get("outputs")
    report = summary.get("library_index_report")
    recovery = summary.get("index_recovery")
    if not isinstance(protocol, Mapping) or not isinstance(counts, Mapping) or not isinstance(outputs, Mapping):
        raise A12RunnerError("coverage summary protocol, counts, or outputs are missing")
    if not isinstance(report, Mapping) or not isinstance(recovery, Mapping):
        raise A12RunnerError("coverage summary lacks the v4 library report or recovery receipt")
    if protocol.get("ppm") != EXPECTED_PPM:
        raise A12RunnerError("coverage summary is not bound to the fixed 10 ppm candidate window")
    expected_transforms = {name: list(value) for name, value in EXPECTED_ADDUCT_TRANSFORMS.items()}
    if protocol.get("adduct_transforms") != expected_transforms:
        raise A12RunnerError("coverage summary adduct transforms differ from the A12 validation protocol")
    if (
        protocol.get("expected_raw_validation_rows") != EXPECTED_RAW_VALIDATION_ROWS
        or protocol.get("expected_retained_validation_rows") != EXPECTED_RETAINED_VALIDATION_ROWS
        or protocol.get("excluded_validation_indices") != list(EXPECTED_EXCLUSIONS)
        or counts.get("raw_validation_rows") != EXPECTED_RAW_VALIDATION_ROWS
        or counts.get("retained_validation_rows") != EXPECTED_RETAINED_VALIDATION_ROWS
        or counts.get("excluded_validation_indices") != list(EXPECTED_EXCLUSIONS)
    ):
        raise A12RunnerError("coverage summary is not bound to the complete A12 19,423-query validation axis")
    recovered_row_count = _validate_recovered_candidate_row_count(report, recovery)
    if (
        recovered_row_count != EXPECTED_LIBRARY_ROWS
        or report.get("target_audit_queries") != EXPECTED_RETAINED_VALIDATION_ROWS
        or recovery.get("coverage_scope") != "verified_candidate_windows"
        or recovery.get("candidate_window_approved") is not True
        or recovery.get("status") != "complete"
        or recovery.get("source_tsv_sha256") != EXPECTED_STRUCTURE_LIBRARY_SHA256
    ):
        raise A12RunnerError("coverage summary does not describe the approved full v4 index")

    _verify_source_binding(
        summary, config, key="raw_validation_tsv", path_key="raw_validation_tsv",
        fingerprint_key="raw_validation_tsv_sha256",
    )
    _verify_source_binding(
        summary, config, key="official_candidate_json", path_key="official_candidate_json",
        fingerprint_key="official_candidate_json_sha256",
    )
    _verify_source_binding(
        summary, config, key="structure_library_tsv", path_key="structure_library_tsv",
        fingerprint_key="structure_library_tsv_sha256",
    )

    for name, expected_filename in (("query_coverage", _QUERY_COVERAGE_NAME), ("structure_library_index", _INDEX_NAME)):
        record = outputs.get(name)
        if not isinstance(record, Mapping) or record.get("path") != expected_filename:
            raise A12RunnerError(f"coverage summary output {name!r} has an unexpected path")
        _sha256(record.get("sha256"), label=f"coverage outputs.{name}.sha256")
        _positive_int(record.get("size_bytes"), label=f"coverage outputs.{name}.size_bytes")

    index_sha = outputs["structure_library_index"]["sha256"]
    if index_sha != config["fingerprints"]["structure_library_index_sha256"]:
        raise A12RunnerError("SQLite index SHA differs from its explicit fingerprint")
    query_path = coverage_dir / _QUERY_COVERAGE_NAME
    query_sha = outputs["query_coverage"]["sha256"]
    query_size = outputs["query_coverage"]["size_bytes"]
    query_ids = read_ordered_query_axis(
        query_path,
        expected_sha256=query_sha,
        expected_size_bytes=query_size,
        raw_validation_rows=EXPECTED_RAW_VALIDATION_ROWS,
        retained_validation_rows=EXPECTED_RETAINED_VALIDATION_ROWS,
        excluded_validation_indices=EXPECTED_EXCLUSIONS,
    )
    return summary, expected_summary_sha, query_ids, coverage_dir / _INDEX_NAME


def _prepare_replay_context(config: Mapping[str, Any]):
    summary, summary_sha, query_ids, index_path = _summary_and_query_ids(config)
    replay = open_structure_library_replay_inputs(
        config["paths"]["coverage_run_dir"],
        expected_summary_sha256=summary_sha,
        expected_query_ids=query_ids,
        sqlite_cache_mib=config["limits"]["sqlite_cache_mib"],
    )
    binding = replay.manifest_binding
    expected_bindings = {
        "structure_library_index": config["fingerprints"]["structure_library_index_sha256"],
    }
    for key, expected in expected_bindings.items():
        if binding.artifact_sha256.get(key) != expected:
            raise A12RunnerError(f"replay adapter {key} fingerprint differs from the explicit config")
    for key, expected in (
        ("raw_validation_tsv", config["fingerprints"]["raw_validation_tsv_sha256"]),
        ("official_candidate_json", config["fingerprints"]["official_candidate_json_sha256"]),
        ("structure_library_tsv", config["fingerprints"]["structure_library_tsv_sha256"]),
    ):
        if binding.input_sha256.get(key) != expected:
            raise A12RunnerError(f"replay adapter source {key} fingerprint differs from the explicit config")
    if binding.retained_validation_rows != EXPECTED_RETAINED_VALIDATION_ROWS:
        raise A12RunnerError("replay adapter retained query count differs from the fixed denominator")
    if replay.published_comparison_counts.get("full_retained_validation_denominator") != EXPECTED_RETAINED_VALIDATION_ROWS:
        raise A12RunnerError("coverage comparison denominator differs from the fixed query axis")
    return {
        "summary": summary,
        "summary_sha256": summary_sha,
        "query_ids": query_ids,
        "index_path": index_path,
        "replay": replay,
        "index_sha256": binding.artifact_sha256["structure_library_index"],
        "raw_validation_sha256": binding.input_sha256["raw_validation_tsv"],
    }


def _validate_v4_sqlite_index(bound: Mapping[str, Any], config: Mapping[str, Any]) -> StructureLibraryIndex:
    """Open the approved index read-only and compare its recovery receipt to the v4 summary."""
    index = StructureLibraryIndex(
        bound["index_path"],
        sqlite_cache_mib=config["limits"]["sqlite_cache_mib"],
    )
    try:
        summary = bound["summary"]
        metadata = dict(index._conn.execute("SELECT key, value FROM metadata"))
        if metadata.get("coverage_scope") != "verified_candidate_windows":
            raise A12RunnerError("SQLite index lacks the v4 verified-candidate-window scope")
        if metadata.get("candidate_window_approved") != "true":
            raise A12RunnerError("SQLite index recovery was not approved for candidate windows")
        try:
            recovered = json.loads(metadata["recovery_json"])
            stored_report = json.loads(metadata["report_json"])
        except (KeyError, json.JSONDecodeError) as error:
            raise A12RunnerError(f"SQLite index recovery metadata is missing or invalid: {error}") from error
        if recovered != summary.get("index_recovery"):
            raise A12RunnerError("SQLite recovery metadata differs from the digest-bound v4 summary")
        if stored_report != summary.get("library_index_report") or index.report.__dict__ != stored_report:
            raise A12RunnerError("SQLite BuildReport differs from the digest-bound v4 summary")
        if _validate_recovered_candidate_row_count(index.report.__dict__, recovered) != EXPECTED_LIBRARY_ROWS:
            raise A12RunnerError("v4 report and approved recovery rows do not bind to the full L02 vector bank")
        if index.report.target_audit_queries != EXPECTED_RETAINED_VALIDATION_ROWS:
            raise A12RunnerError("SQLite target-audit count differs from the complete validation denominator")
        if index._conn.execute("PRAGMA user_version").fetchone() != (1,):
            raise A12RunnerError("SQLite candidate index schema version is not 1")
        actual_rows = int(index._conn.execute("SELECT COUNT(*) FROM candidate_rows").fetchone()[0])
        if actual_rows != EXPECTED_LIBRARY_ROWS:
            raise A12RunnerError(
                f"SQLite candidate_rows has {actual_rows} rows; expected {EXPECTED_LIBRARY_ROWS}"
            )
        observed_inserted_rows = tuple(
            int(row[0])
            for row in index._conn.execute(
                "SELECT source_row FROM candidate_rows WHERE source_row=? ORDER BY source_row",
                EXPECTED_RECOVERY_SOURCE_ROWS,
            )
        )
        if observed_inserted_rows != EXPECTED_RECOVERY_SOURCE_ROWS:
            raise A12RunnerError("SQLite candidate_rows lacks the approved recovered source row")
    except BaseException:
        index.close()
        raise
    return index


def _iter_sqlite_source_rows(index: StructureLibraryIndex, *, expected_count: int) -> Iterator[tuple[int, str]]:
    """Yield every accepted original source row in strict zero-based source order."""
    cursor = index._conn.execute(
        "SELECT source_row, smiles FROM candidate_rows ORDER BY source_row ASC"
    )
    observed = 0
    previous = -1
    for raw_source_row, exact_smiles in cursor:
        if isinstance(raw_source_row, bool) or not isinstance(raw_source_row, int):
            raise A12RunnerError("SQLite source row is not an integer")
        source_row = int(raw_source_row)
        if source_row <= previous:
            raise A12RunnerError("SQLite source row order is not strictly ascending")
        if not isinstance(exact_smiles, str) or not exact_smiles:
            raise A12RunnerError(f"SQLite exact source SMILES is empty at source row {source_row}")
        previous = source_row
        observed += 1
        if observed > expected_count:
            raise A12RunnerError("SQLite source stream exceeded the fixed candidate-row denominator")
        yield source_row, exact_smiles
    if observed != expected_count:
        raise A12RunnerError(f"SQLite source stream ended at {observed}; expected {expected_count}")


def build_vector_bank_artifact(
    output_dir: str | os.PathLike[str],
    source_path: str | os.PathLike[str],
    source_rows: Iterable[tuple[int, str]],
    encoder: Any,
    *,
    expected_row_count: int,
    expected_source_sha256: str,
    expected_model_sha256: str,
    expected_encoder_spec_sha256: str,
    chunk_rows: int,
    max_disk_bytes: int,
) -> dict[str, Any]:
    """Adapt the frozen encoder to the existing bounded vector-bank builder."""
    def encode_chunk(smiles: tuple[str, ...]) -> np.ndarray:
        encoded = encoder.encode_molecule_chunk(smiles)
        if hasattr(encoded, "detach"):
            encoded = encoded.detach().cpu().numpy()
        result = np.asarray(encoded, dtype=np.float32, order="C")
        return result

    return build_structure_library_vector_bank(
        output_dir,
        source_path,
        source_rows,
        encode_chunk,
        expected_row_count=expected_row_count,
        expected_source_sha256=expected_source_sha256,
        expected_model_sha256=expected_model_sha256,
        expected_encoder_spec_sha256=expected_encoder_spec_sha256,
        chunk_rows=chunk_rows,
        max_disk_bytes=max_disk_bytes,
    )


def _encoding_limits(config: Mapping[str, Any]) -> Any:
    from SpecEmbedding.utils.structure_library_a12 import A12EncodingLimits

    limits = config["limits"]
    return A12EncodingLimits(
        max_spectra_per_batch=limits["max_spectra_per_batch"],
        max_raw_peaks_per_spectrum=limits["max_raw_peaks_per_spectrum"],
        max_graphs_per_batch=limits["max_graphs_per_batch"],
        max_nodes_per_graph=limits["max_nodes_per_graph"],
        max_nodes_per_batch=limits["max_nodes_per_batch"],
        max_edges_per_batch=limits["max_edges_per_batch"],
        max_smiles_chars=limits["max_smiles_chars"],
        max_reference_pairs=limits["max_reference_pairs"],
    )


def _load_frozen_encoder(config: Mapping[str, Any], *, device: str) -> Any:
    from SpecEmbedding.utils.structure_library_a12 import A12ExpectedBinding, A12FrozenEncoder

    _hash_regular_file(
        config["paths"]["runtime_params"],
        expected_sha256=config["fingerprints"]["runtime_params_sha256"],
        label="archived A12 runtime_params.yaml",
    )
    expected = A12ExpectedBinding(
        checkpoint_sha256=config["fingerprints"]["checkpoint_sha256"],
        selection_sha256=config["fingerprints"]["selection_sha256"],
        seed=A12_SEED,
        best_epoch=A12_BEST_EPOCH,
    )
    return A12FrozenEncoder.load(
        config["paths"]["checkpoint"],
        device=device,
        expected=expected,
        limits=_encoding_limits(config),
    )


def _require_formal_device(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"cuda:[0-9]+", value) is None:
        raise A12RunnerError("formal inference requires an explicit cuda:N device such as cuda:0")
    return value


def run_build_bank(config: Mapping[str, Any], *, device: str) -> dict[str, Any]:
    device = _require_formal_device(device)
    bound = _prepare_replay_context(config)
    index = _validate_v4_sqlite_index(bound, config)
    try:
        encoder = _load_frozen_encoder(config, device=device)
        receipt = build_vector_bank_artifact(
            config["paths"]["vector_bank_dir"],
            bound["index_path"],
            _iter_sqlite_source_rows(index, expected_count=EXPECTED_LIBRARY_ROWS),
            encoder,
            expected_row_count=EXPECTED_LIBRARY_ROWS,
            expected_source_sha256=bound["index_sha256"],
            expected_model_sha256=config["fingerprints"]["checkpoint_sha256"],
            expected_encoder_spec_sha256=config["fingerprints"]["encoder_spec_sha256"],
            chunk_rows=config["limits"]["vector_chunk_rows"],
            max_disk_bytes=config["budgets"]["max_vector_bank_disk_bytes"],
        )
    finally:
        index.close()
    return receipt


def _make_spectra_reader(config: Mapping[str, Any], bound: Mapping[str, Any]):
    limits = config["limits"]
    return open_validation_spectra(
        config["paths"]["raw_validation_tsv"],
        expected_sha256=bound["raw_validation_sha256"],
        expected_total_source_rows=config["protocol"]["expected_total_source_rows"],
        expected_raw_validation_rows=EXPECTED_RAW_VALIDATION_ROWS,
        expected_query_ids=bound["query_ids"],
        excluded_validation_indices=EXPECTED_EXCLUSIONS,
        adduct_transforms=EXPECTED_ADDUCT_TRANSFORMS,
        identifier_field="identifier",
        fold_field="fold",
        validation_fold="val",
        precursor_mz_field="precursor_mz",
        adduct_field="adduct",
        spectrum_mz_field="mzs",
        spectrum_intensity_field="intensities",
        max_line_bytes=limits["max_line_bytes"],
        max_raw_peaks=limits["max_raw_peaks_per_spectrum"],
        max_columns=limits["max_columns"],
        max_identifier_chars=limits["max_identifier_chars"],
        max_adduct_chars=limits["max_adduct_chars"],
    )


def persist_paired_replay(
    *,
    replay: Any,
    spectra: Any,
    encoder: Any,
    library_bank: Any,
    encoder_spec_sha256: str,
    spool_directory: str | os.PathLike[str],
    max_spool_bytes: int,
    chunk_size: int,
    shortlist_k: int,
    receipt_path: str | os.PathLike[str],
    metadata_path: str | os.PathLike[str],
    checkpoint_sha256: str,
    coverage_summary_sha256: str,
    raw_validation_tsv_sha256: str,
    vector_bank_manifest_sha256: str,
    expected_query_ids: Sequence[str],
    selected_cutoff: int,
) -> dict[str, object]:
    """Connect the A12 replay iterator to the atomic rank receipt writer."""
    observations: Iterable[PairedScoringResult] = iter_a12_mass_replay(
        replay,
        spectra,
        encoder,
        library_bank,
        expected_encoder_spec_sha256=encoder_spec_sha256,
        spool_directory=spool_directory,
        max_spool_bytes=max_spool_bytes,
        chunk_size=chunk_size,
        shortlist_k=shortlist_k,
    )
    return write_paired_rank_receipts(
        observations,
        receipt_path,
        metadata_path,
        checkpoint_sha256=checkpoint_sha256,
        coverage_summary_sha256=coverage_summary_sha256,
        raw_validation_tsv_sha256=raw_validation_tsv_sha256,
        vector_bank_manifest_sha256=vector_bank_manifest_sha256,
        shortlist_k=shortlist_k,
        expected_query_ids=expected_query_ids,
        selected_cutoff=selected_cutoff,
    )


def verify_rank_receipts(
    *,
    receipt_path: str | os.PathLike[str],
    metadata_path: str | os.PathLike[str],
    checkpoint_sha256: str,
    coverage_summary_sha256: str,
    raw_validation_tsv_sha256: str,
    vector_bank_manifest_sha256: str,
    shortlist_k: int,
    expected_query_ids: Sequence[str],
    selected_cutoff: int,
) -> dict[str, object]:
    """Independently recalculate aggregate metrics from the JSONL rank receipt."""
    return read_paired_rank_receipts(
        receipt_path,
        metadata_path,
        checkpoint_sha256=checkpoint_sha256,
        coverage_summary_sha256=coverage_summary_sha256,
        raw_validation_tsv_sha256=raw_validation_tsv_sha256,
        vector_bank_manifest_sha256=vector_bank_manifest_sha256,
        expected_shortlist_k=shortlist_k,
        expected_query_ids=expected_query_ids,
        expected_selected_cutoff=selected_cutoff,
    )


def run_replay(config: Mapping[str, Any], *, device: str) -> dict[str, object]:
    device = _require_formal_device(device)
    bound = _prepare_replay_context(config)
    index = _validate_v4_sqlite_index(bound, config)
    index.close()
    encoder = _load_frozen_encoder(config, device=device)
    spectra = _make_spectra_reader(config, bound)
    bank = StructureLibraryVectorBank(
        config["paths"]["vector_bank_dir"],
        expected_manifest_sha256=config["fingerprints"]["vector_bank_manifest_sha256"],
        expected_source_sha256=bound["index_sha256"],
        expected_model_sha256=config["fingerprints"]["checkpoint_sha256"],
        expected_encoder_spec_sha256=config["fingerprints"]["encoder_spec_sha256"],
        expected_row_count=EXPECTED_LIBRARY_ROWS,
        max_read_rows=config["limits"]["vector_max_read_rows"],
    )
    with bank:
        return persist_paired_replay(
            replay=bound["replay"],
            spectra=spectra,
            encoder=encoder,
            library_bank=bank,
            encoder_spec_sha256=config["fingerprints"]["encoder_spec_sha256"],
            spool_directory=config["paths"]["spool_directory"],
            max_spool_bytes=config["budgets"]["max_replay_spool_bytes"],
            chunk_size=config["limits"]["replay_chunk_size"],
            shortlist_k=EXPECTED_SHORTLIST_K,
            receipt_path=config["paths"]["rank_receipt"],
            metadata_path=config["paths"]["rank_metadata"],
            checkpoint_sha256=config["fingerprints"]["checkpoint_sha256"],
            coverage_summary_sha256=bound["summary_sha256"],
            raw_validation_tsv_sha256=bound["raw_validation_sha256"],
            vector_bank_manifest_sha256=config["fingerprints"]["vector_bank_manifest_sha256"],
            expected_query_ids=bound["query_ids"],
            selected_cutoff=EXPECTED_SELECTED_CUTOFF,
        )


def run_verify(config: Mapping[str, Any]) -> dict[str, object]:
    bound = _prepare_replay_context(config)
    index = _validate_v4_sqlite_index(bound, config)
    index.close()
    # This verifies the full disk-backed vector artifact SHA-256s and row axis.
    bank = StructureLibraryVectorBank(
        config["paths"]["vector_bank_dir"],
        expected_manifest_sha256=config["fingerprints"]["vector_bank_manifest_sha256"],
        expected_source_sha256=bound["index_sha256"],
        expected_model_sha256=config["fingerprints"]["checkpoint_sha256"],
        expected_encoder_spec_sha256=config["fingerprints"]["encoder_spec_sha256"],
        expected_row_count=EXPECTED_LIBRARY_ROWS,
        max_read_rows=config["limits"]["vector_max_read_rows"],
    )
    bank.close()
    _hash_regular_file(
        config["paths"]["raw_validation_tsv"],
        expected_sha256=config["fingerprints"]["raw_validation_tsv_sha256"],
        label="raw validation TSV",
    )
    _hash_regular_file(
        config["paths"]["checkpoint"],
        expected_sha256=config["fingerprints"]["checkpoint_sha256"],
        label="frozen A12 checkpoint",
    )
    _hash_regular_file(
        config["paths"]["selection"],
        expected_sha256=config["fingerprints"]["selection_sha256"],
        label="A12 selection record",
    )
    _hash_regular_file(
        config["paths"]["runtime_params"],
        expected_sha256=config["fingerprints"]["runtime_params_sha256"],
        label="archived A12 runtime_params.yaml",
    )
    return verify_rank_receipts(
        receipt_path=config["paths"]["rank_receipt"],
        metadata_path=config["paths"]["rank_metadata"],
        checkpoint_sha256=config["fingerprints"]["checkpoint_sha256"],
        coverage_summary_sha256=bound["summary_sha256"],
        raw_validation_tsv_sha256=bound["raw_validation_sha256"],
        vector_bank_manifest_sha256=config["fingerprints"]["vector_bank_manifest_sha256"],
        shortlist_k=EXPECTED_SHORTLIST_K,
        expected_query_ids=bound["query_ids"],
        selected_cutoff=EXPECTED_SELECTED_CUTOFF,
    )


def _validate_candidate_context_summary(
    summary: Mapping[str, Any],
    *,
    expected_coverage_summary_sha256: str,
    expected_raw_validation_sha256: str,
    expected_structure_library_index_sha256: str,
    expected_coverage_run_id: str,
    expected_query_count: int = EXPECTED_RETAINED_VALIDATION_ROWS,
) -> tuple[str, str]:
    """Validate the independently produced context receipt against this run."""
    if (
        type(summary.get("schema_version")) is not int
        or summary.get("schema_version") != 1
        or summary.get("kind") != "structure_library_candidate_context"
        or summary.get("status") != "complete"
    ):
        raise A12RunnerError("candidate-context summary schema, kind, or status is unsupported")
    if (
        type(summary.get("query_count")) is not int
        or summary["query_count"] != expected_query_count
        or type(summary.get("expected_query_count")) is not int
        or summary["expected_query_count"] != expected_query_count
    ):
        raise A12RunnerError("candidate-context summary does not cover the complete paired denominator")
    if summary.get("context_file") != "candidate_context.jsonl":
        raise A12RunnerError("candidate-context summary names an unsupported JSONL file")
    if summary.get("field_order") != list(_CANDIDATE_CONTEXT_FIELDS):
        raise A12RunnerError("candidate-context summary field order is unsupported")
    context_sha256 = _sha256(summary.get("context_sha256"), label="candidate-context JSONL SHA-256")
    input_binding = summary.get("input_binding")
    if not isinstance(input_binding, Mapping):
        raise A12RunnerError("candidate-context summary lacks its input binding")
    if input_binding.get("coverage_summary_sha256") != expected_coverage_summary_sha256:
        raise A12RunnerError("candidate-context coverage summary differs from the verified rank run")
    if input_binding.get("raw_validation_tsv_sha256") != expected_raw_validation_sha256:
        raise A12RunnerError("candidate-context raw validation TSV differs from the verified rank run")
    if input_binding.get("coverage_run_id") != expected_coverage_run_id:
        raise A12RunnerError("candidate-context coverage run ID differs from the selected coverage run")
    artifacts = input_binding.get("coverage_artifact_sha256")
    if not isinstance(artifacts, Mapping):
        raise A12RunnerError("candidate-context input binding lacks coverage artifact digests")
    if artifacts.get("structure_library_index") != expected_structure_library_index_sha256:
        raise A12RunnerError("candidate-context structure-library index differs from the verified vector bank")
    order_fingerprints = summary.get("candidate_order_fingerprints")
    if not isinstance(order_fingerprints, Mapping) or set(order_fingerprints) != {"official", "library"}:
        raise A12RunnerError("candidate-context summary lacks both ordered candidate-pool fingerprints")
    for name, digest in order_fingerprints.items():
        _sha256(digest, label=f"candidate_order_fingerprints.{name}")
    observed_input_sha256 = hashlib.sha256(_canonical_json(input_binding)).hexdigest()
    input_sha256 = _sha256(summary.get("input_sha256"), label="candidate-context input SHA-256")
    if input_sha256 != observed_input_sha256:
        raise A12RunnerError("candidate-context input SHA-256 does not match its binding object")
    return context_sha256, input_sha256


def _report_output_directory(value: str | os.PathLike[str], *, storage_root: Path) -> Path:
    requested = _require_absolute_path(str(value), label="--output-dir")
    parent = _require_real_directory(str(requested.parent), label="--output-dir parent")
    _outside_repository(parent, label="--output-dir parent")
    try:
        parent.relative_to(storage_root)
    except ValueError as error:
        raise A12RunnerError("--output-dir must be inside the configured storage_root") from error
    target = parent / requested.name
    if target.exists() or target.is_symlink():
        raise A12RunnerError(f"refusing to overwrite existing report output directory: {target}")
    target.mkdir()
    return target


def _write_new_report_file(path: Path, data: bytes) -> str:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor = os.open(path, flags, 0o600)
    digest = hashlib.sha256()
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        digest.update(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def run_report(
    config: Mapping[str, Any],
    *,
    context_run: str | os.PathLike[str],
    expected_context_summary_sha256: str,
    output_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Verify both result streams, then publish aggregate paired tables once."""
    verified = run_verify(config)
    coverage_summary, coverage_sha256, _query_ids, _index_path = _summary_and_query_ids(config)
    context_run_dir = _require_real_directory(str(context_run), label="--context-run")
    _outside_repository(context_run_dir, label="--context-run")
    _under_root(context_run_dir, config["paths"]["storage_root"], label="--context-run")
    summary_path = _require_regular_file(
        str(context_run_dir / "summary.json"), label="candidate-context summary"
    )
    candidate_summary = _read_small_json(
        summary_path,
        expected_sha256=_sha256(
            expected_context_summary_sha256,
            label="--expected-context-summary-sha256",
        ),
        label="candidate-context summary",
    )
    context_sha256, input_sha256 = _validate_candidate_context_summary(
        candidate_summary,
        expected_coverage_summary_sha256=coverage_sha256,
        expected_raw_validation_sha256=config["fingerprints"]["raw_validation_tsv_sha256"],
        expected_structure_library_index_sha256=config["fingerprints"]["structure_library_index_sha256"],
        expected_coverage_run_id=coverage_summary["run_id"],
    )
    context_name = candidate_summary["context_file"]
    context_path = _require_regular_file(
        str(summary_path.parent / context_name), label="candidate-context JSONL"
    )

    from SpecEmbedding.utils.structure_library_candidate_context import iter_candidate_context
    from SpecEmbedding.utils.structure_library_rank_report import build_structure_library_rank_report

    candidate_contexts = iter_candidate_context(
        context_path,
        expected_sha256=context_sha256,
        expected_query_count=EXPECTED_RETAINED_VALIDATION_ROWS,
    )
    report = build_structure_library_rank_report(
        verified,
        candidate_contexts,
        candidate_context_source=(
            f"{context_path.name} sha256={context_sha256}; "
            f"summary_sha256={expected_context_summary_sha256}"
        ),
        evaluator_source=(
            f"{config['paths']['rank_receipt'].name} sha256={verified['receipt_sha256']}; "
            f"coverage_summary_sha256={coverage_sha256}; "
            f"raw_validation_tsv_sha256={config['fingerprints']['raw_validation_tsv_sha256']}; "
            f"checkpoint_sha256={config['fingerprints']['checkpoint_sha256']}; "
            f"vector_bank_manifest_sha256={config['fingerprints']['vector_bank_manifest_sha256']}"
        ),
    )
    markdown_tables = report.get("markdown_tables")
    if not isinstance(markdown_tables, Mapping) or set(markdown_tables) != {
        "candidate_environment_comparison", "error_decomposition"
    }:
        raise A12RunnerError("rank-report module returned an unsupported Markdown table set")

    target_dir = _report_output_directory(output_dir, storage_root=config["paths"]["storage_root"])
    report_json = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    outputs = {
        "report.json": report_json,
        "candidate_environment_comparison.md": str(markdown_tables["candidate_environment_comparison"]).encode("utf-8"),
        "error_decomposition.md": str(markdown_tables["error_decomposition"]).encode("utf-8"),
    }
    output_hashes = {
        name: _write_new_report_file(target_dir / name, content)
        for name, content in outputs.items()
    }
    publication = {
        "schema_version": 1,
        "kind": "structure_library_a12_paired_rank_report",
        "status": "complete",
        "input_binding": {
            "candidate_context_summary_sha256": expected_context_summary_sha256,
            "candidate_context_input_sha256": input_sha256,
            "candidate_context_jsonl_sha256": context_sha256,
            "coverage_summary_sha256": coverage_sha256,
            "raw_validation_tsv_sha256": config["fingerprints"]["raw_validation_tsv_sha256"],
            "checkpoint_sha256": config["fingerprints"]["checkpoint_sha256"],
            "vector_bank_manifest_sha256": config["fingerprints"]["vector_bank_manifest_sha256"],
        },
        "query_count": report["query_count"],
        "denominators": report["denominators"],
        "shortlist_k": report["shortlist_k"],
        "files": output_hashes,
    }
    publication_raw = (json.dumps(publication, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    summary_sha256 = _write_new_report_file(target_dir / "summary.json", publication_raw)
    return {
        "status": "complete",
        "output_dir": str(target_dir),
        "summary_sha256": summary_sha256,
        "report_sha256": output_hashes["report.json"],
        "candidate_context_summary_sha256": expected_context_summary_sha256,
        "candidate_context_sha256": context_sha256,
        "receipt_sha256": verified["receipt_sha256"],
        "query_count": report["query_count"],
        "denominators": report["denominators"],
        "shortlist_k": report["shortlist_k"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-spec-sha256",
        action="store_true",
        help="print the frozen A12 encoder-spec SHA-256 and exit",
    )
    subparsers = parser.add_subparsers(dest="command")
    for command in ("build-bank", "replay"):
        child = subparsers.add_parser(command)
        child.add_argument("--config", required=True)
        child.add_argument("--device", required=True, help="formal inference device, for example cuda:0")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--config", required=True)
    report = subparsers.add_parser("report")
    report.add_argument("--config", required=True)
    report.add_argument("--context-run", required=True)
    report.add_argument("--expected-context-summary-sha256", required=True)
    report.add_argument("--output-dir", required=True)
    return parser


def _public_run_summary(command: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep stdout compact; the full ordered query axis stays in the bound files."""
    if command == "build-bank":
        return {
            "status": "complete",
            "kind": "structure_library_vector_bank",
            "manifest_sha256": result["manifest_sha256"],
            "source_sha256": result["source_sha256"],
            "model_sha256": result["model_sha256"],
            "encoder_spec_sha256": result["encoder_spec_sha256"],
            "row_count": result["row_count"],
            "files": result["files"],
        }
    if command == "report":
        return {key: result[key] for key in (
            "status", "output_dir", "summary_sha256", "report_sha256", "candidate_context_summary_sha256",
            "candidate_context_sha256", "receipt_sha256", "query_count", "denominators", "shortlist_k",
        )}
    metadata = result.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = result
    input_binding = result.get("input_binding")
    if not isinstance(input_binding, Mapping) and isinstance(metadata, Mapping):
        input_binding = metadata.get("input_binding")
    aggregate = metadata.get("aggregate") if isinstance(metadata, Mapping) else None
    if not isinstance(input_binding, Mapping) or not isinstance(aggregate, Mapping):
        raise A12RunnerError("rank-receipt result lacks its binding or aggregate summary")
    return {
        "status": "complete",
        "kind": metadata["kind"],
        "receipt_sha256": result.get("receipt_sha256", metadata.get("receipt_sha256")),
        "input_binding": dict(input_binding),
        "shortlist_k": metadata["shortlist_k"],
        "selected_cutoff": metadata["selected_cutoff"],
        "query_count": metadata["query_count"],
        "aggregate": dict(aggregate),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.show_spec_sha256:
        print(EXPECTED_ENCODER_SPEC_SHA256)
        return 0
    if args.command is None:
        parser.error("one of build-bank, replay, or verify is required")
    try:
        config = load_config(args.config, command=args.command)
        if args.command == "build-bank":
            result = run_build_bank(config, device=args.device)
        elif args.command == "replay":
            result = run_replay(config, device=args.device)
        elif args.command == "report":
            result = run_report(
                config,
                context_run=args.context_run,
                expected_context_summary_sha256=args.expected_context_summary_sha256,
                output_dir=args.output_dir,
            )
        else:
            result = run_verify(config)
        print(json.dumps(_public_run_summary(args.command, result), ensure_ascii=False, sort_keys=True, allow_nan=False))
        return 0
    except Exception as error:
        print(f"A12 structure-library {args.command} failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
