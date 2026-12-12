"""Stream normalized molecule embeddings into a pinned, disk-backed vector bank.

This module has no model or Torch imports. Callers provide an encoder callback
and bind its source, model, and encoder specification with explicit SHA-256
digests. The source axis permits bounded lookup in the original candidate
order without keeping a full-library array in memory.
"""

from __future__ import annotations

import hashlib
import json
import operator
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
EMBEDDING_DIM = 512
VECTOR_DTYPE = np.dtype("<f4")
SOURCE_ROW_DTYPE = np.dtype("<i8")
NORMALIZATION_ATOL = 1e-4
NORMALIZATION_RTOL = 1e-4
MAX_CHUNK_ROWS = 8_192
MAX_SMILES_CHARS = 65_536
MAX_CHUNK_SMILES_CHARS = 16 * 1024 * 1024
MAX_READ_ROWS = 16_384
AXIS_VALIDATION_CHUNK_ROWS = 1_048_576
HASH_CHUNK_BYTES = 4 * 1024 * 1024
MANIFEST_BUDGET_BYTES = 64 * 1024
VECTOR_FILENAME = "molecule_vectors.f32"
SOURCE_ROW_FILENAME = "source_rows.i64"
MANIFEST_FILENAME = "manifest.json"
LOCK_FILENAME = ".structure_library_vector_bank.lock"

EncodeSmiles = Callable[[tuple[str, ...]], np.ndarray]


def _validate_sha256(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a SHA-256 string")
    normalized = value.lower()
    if len(normalized) != 64 or any(character not in "0123456789abcdef" for character in normalized):
        raise ValueError(f"{name} must be a 64-character hexadecimal SHA-256 digest")
    return normalized


def _stat_signature(path: Path) -> dict[str, int]:
    info = path.stat()
    return {
        "device": int(info.st_dev),
        "inode": int(info.st_ino),
        "size_bytes": int(info.st_size),
        "mtime_ns": int(info.st_mtime_ns),
    }


def _hash_stable_file(path: Path, *, expected_sha256: str, name: str) -> dict[str, int]:
    if not path.is_file():
        raise ValueError(f"{name} is not a regular file: {path}")
    before = _stat_signature(path)
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        opened_before = {
            "device": int(opened.st_dev),
            "inode": int(opened.st_ino),
            "size_bytes": int(opened.st_size),
            "mtime_ns": int(opened.st_mtime_ns),
        }
        if opened_before != before:
            raise RuntimeError(f"{name} changed before hashing began")
        while True:
            block = handle.read(HASH_CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
            byte_count += len(block)
        after_handle = os.fstat(handle.fileno())
        opened_after = {
            "device": int(after_handle.st_dev),
            "inode": int(after_handle.st_ino),
            "size_bytes": int(after_handle.st_size),
            "mtime_ns": int(after_handle.st_mtime_ns),
        }
    after = _stat_signature(path)
    if before != opened_after or before != after or byte_count != before["size_bytes"]:
        raise RuntimeError(f"{name} changed while its SHA-256 was being verified")
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"{name} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}")
    return before


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(result)


def _temporary_path(directory: Path, prefix: str) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=directory)
    os.close(fd)
    return Path(raw_path)


def _write_json_file(path: Path, payload: dict[str, Any]) -> bytes:
    rendered = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    with path.open("wb") as handle:
        handle.write(rendered)
        handle.flush()
        os.fsync(handle.fileno())
    return rendered


def _write_chunk(
    vectors_handle: Any,
    rows_handle: Any,
    vectors_digest: Any,
    rows_digest: Any,
    source_rows: list[int],
    smiles: list[str],
    encode_smiles: EncodeSmiles,
) -> None:
    encoded = encode_smiles(tuple(smiles))
    if not isinstance(encoded, np.ndarray):
        raise TypeError("encode_smiles must return a NumPy array")
    expected_shape = (len(smiles), EMBEDDING_DIM)
    if encoded.shape != expected_shape or encoded.dtype != np.dtype(np.float32):
        raise ValueError(
            f"encoder output must be float32 with shape {expected_shape}, "
            f"got dtype={encoded.dtype}, shape={encoded.shape}"
        )
    if not encoded.flags.c_contiguous:
        raise ValueError("encoder output must be C-contiguous")
    if not np.isfinite(encoded).all():
        raise ValueError("encoder output contains non-finite values")
    norms = np.linalg.norm(encoded, axis=1)
    if not np.allclose(norms, 1.0, atol=NORMALIZATION_ATOL, rtol=NORMALIZATION_RTOL):
        raise ValueError("encoder output rows must be L2-normalized float32 vectors")

    vector_block = encoded.astype(VECTOR_DTYPE, copy=False)
    row_block = np.asarray(source_rows, dtype=SOURCE_ROW_DTYPE)
    vector_bytes = memoryview(vector_block).cast("B")
    row_bytes = memoryview(row_block).cast("B")
    vectors_handle.write(vector_bytes)
    rows_handle.write(row_bytes)
    vectors_digest.update(vector_bytes)
    rows_digest.update(row_bytes)


def build_structure_library_vector_bank(
    output_dir: str | os.PathLike[str],
    source_path: str | os.PathLike[str],
    source_rows: Iterable[tuple[int, str]],
    encode_smiles: EncodeSmiles,
    *,
    expected_row_count: int,
    expected_source_sha256: str,
    expected_model_sha256: str,
    expected_encoder_spec_sha256: str,
    chunk_rows: int,
    max_disk_bytes: int,
) -> dict[str, Any]:
    """Build a dense FP32 bank from a single ascending source-row stream.

    The caller-selected output directory must already exist. The source file is
    hashed and stat-pinned before and after the one-shot row stream. Final data
    files are published before the manifest, which is the success marker.
    Existing bank artifacts are never overwritten.
    """
    row_count = _positive_integer(expected_row_count, "expected_row_count")
    chunk_size = _positive_integer(chunk_rows, "chunk_rows")
    disk_budget = _positive_integer(max_disk_bytes, "max_disk_bytes")
    if chunk_size > MAX_CHUNK_ROWS:
        raise ValueError(f"chunk_rows must not exceed {MAX_CHUNK_ROWS}")
    if not callable(encode_smiles):
        raise TypeError("encode_smiles must be callable")

    source_sha256 = _validate_sha256(expected_source_sha256, "expected_source_sha256")
    model_sha256 = _validate_sha256(expected_model_sha256, "expected_model_sha256")
    encoder_spec_sha256 = _validate_sha256(expected_encoder_spec_sha256, "expected_encoder_spec_sha256")

    root = Path(output_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"output_dir must be an existing directory: {root}")
    vector_path = root / VECTOR_FILENAME
    source_row_path = root / SOURCE_ROW_FILENAME
    manifest_path = root / MANIFEST_FILENAME
    lock_path = root / LOCK_FILENAME
    if any(path.exists() for path in (vector_path, source_row_path, manifest_path, lock_path)):
        raise FileExistsError("output directory already contains a vector-bank artifact or active build lock")

    vector_bytes_expected = row_count * EMBEDDING_DIM * VECTOR_DTYPE.itemsize
    axis_bytes_expected = row_count * SOURCE_ROW_DTYPE.itemsize
    required_disk_bytes = vector_bytes_expected + axis_bytes_expected + MANIFEST_BUDGET_BYTES
    if required_disk_bytes > disk_budget:
        raise ValueError(
            f"vector bank requires {required_disk_bytes} bytes including manifest allowance; "
            f"max_disk_bytes is {disk_budget}"
        )
    free_bytes = shutil.disk_usage(root).free
    if required_disk_bytes > free_bytes:
        raise OSError(f"vector bank requires {required_disk_bytes} free bytes; only {free_bytes} are available")

    source_file = Path(source_path).expanduser().resolve(strict=True)
    source_signature_before = _hash_stable_file(
        source_file, expected_sha256=source_sha256, name="source file"
    )

    try:
        with lock_path.open("x", encoding="ascii") as lock_handle:
            lock_handle.write("structure_library_vector_bank\n")
            lock_handle.flush()
            os.fsync(lock_handle.fileno())
    except FileExistsError as error:
        raise FileExistsError(f"another vector-bank build owns {lock_path}") from error

    vector_temp: Path | None = None
    source_row_temp: Path | None = None
    manifest_temp: Path | None = None
    published_paths: list[Path] = []
    vectors_digest = hashlib.sha256()
    source_rows_digest = hashlib.sha256()
    previous_source_row = -1
    observed_rows = 0
    chunk_source_rows: list[int] = []
    chunk_smiles: list[str] = []
    chunk_smiles_chars = 0

    try:
        vector_temp = _temporary_path(root, ".molecule_vectors.")
        source_row_temp = _temporary_path(root, ".source_rows.")
        with vector_temp.open("wb") as vectors_handle, source_row_temp.open("wb") as rows_handle:
            for record in source_rows:
                if observed_rows >= row_count:
                    raise ValueError(f"source row iterator exceeded expected_row_count={row_count}")
                if not isinstance(record, (tuple, list)) or len(record) != 2:
                    raise ValueError("each source row must be a (source_row, exact_smiles) pair")
                raw_source_row, exact_smiles = record
                if isinstance(raw_source_row, bool):
                    raise ValueError("source_row values must be nonnegative strictly ascending integers")
                try:
                    source_row = operator.index(raw_source_row)
                except TypeError as error:
                    raise ValueError("source_row values must be nonnegative strictly ascending integers") from error
                source_row = int(source_row)
                if source_row < 0 or source_row > np.iinfo(np.int64).max or source_row <= previous_source_row:
                    raise ValueError("source_row values must be nonnegative and strictly ascending")
                if not isinstance(exact_smiles, str) or not exact_smiles:
                    raise ValueError(f"exact source SMILES must be nonempty text at source_row={source_row}")
                if len(exact_smiles) > MAX_SMILES_CHARS:
                    raise ValueError(f"exact source SMILES exceeds {MAX_SMILES_CHARS} characters")
                if chunk_smiles_chars + len(exact_smiles) > MAX_CHUNK_SMILES_CHARS:
                    raise ValueError("source SMILES chunk exceeds its bounded character budget")
                previous_source_row = source_row
                chunk_source_rows.append(source_row)
                chunk_smiles.append(exact_smiles)
                chunk_smiles_chars += len(exact_smiles)
                observed_rows += 1
                if len(chunk_smiles) == chunk_size:
                    _write_chunk(
                        vectors_handle,
                        rows_handle,
                        vectors_digest,
                        source_rows_digest,
                        chunk_source_rows,
                        chunk_smiles,
                        encode_smiles,
                    )
                    chunk_source_rows.clear()
                    chunk_smiles.clear()
                    chunk_smiles_chars = 0

            if observed_rows != row_count:
                raise ValueError(
                    f"source row iterator ended after {observed_rows} rows; expected {row_count}"
                )
            if chunk_smiles:
                _write_chunk(
                    vectors_handle,
                    rows_handle,
                    vectors_digest,
                    source_rows_digest,
                    chunk_source_rows,
                    chunk_smiles,
                    encode_smiles,
                )
            vectors_handle.flush()
            rows_handle.flush()
            os.fsync(vectors_handle.fileno())
            os.fsync(rows_handle.fileno())

        source_signature_after = _hash_stable_file(
            source_file, expected_sha256=source_sha256, name="source file"
        )
        if source_signature_before != source_signature_after:
            raise RuntimeError("source file stat changed during vector-bank build")

        observed_vector_bytes = vector_temp.stat().st_size
        observed_axis_bytes = source_row_temp.stat().st_size
        if observed_vector_bytes != vector_bytes_expected or observed_axis_bytes != axis_bytes_expected:
            raise RuntimeError("temporary vector-bank byte counts do not match the pinned row count")

        vector_file_record = {
            "filename": VECTOR_FILENAME,
            "sha256": vectors_digest.hexdigest(),
            "size_bytes": observed_vector_bytes,
            "dtype": VECTOR_DTYPE.str,
            "shape": [row_count, EMBEDDING_DIM],
            "order": "C",
        }
        source_row_file_record = {
            "filename": SOURCE_ROW_FILENAME,
            "sha256": source_rows_digest.hexdigest(),
            "size_bytes": observed_axis_bytes,
            "dtype": SOURCE_ROW_DTYPE.str,
            "shape": [row_count],
            "order": "C",
        }
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "kind": "structure_library_vector_bank",
            "status": "complete",
            "row_count": row_count,
            "embedding_dim": EMBEDDING_DIM,
            "source": {
                "path": str(source_file),
                "sha256": source_sha256,
                "stat_signature": source_signature_after,
            },
            "model_sha256": model_sha256,
            "encoder_spec_sha256": encoder_spec_sha256,
            "normalization": {
                "kind": "l2",
                "atol": NORMALIZATION_ATOL,
                "rtol": NORMALIZATION_RTOL,
            },
            "chunk_rows": chunk_size,
            "max_disk_bytes": disk_budget,
            "files": {
                "vectors": vector_file_record,
                "source_rows": source_row_file_record,
            },
        }
        manifest_temp = _temporary_path(root, ".manifest.")
        manifest_bytes = _write_json_file(manifest_temp, manifest)
        if len(manifest_bytes) > MANIFEST_BUDGET_BYTES:
            raise ValueError("vector-bank manifest exceeds its reserved disk allowance")

        os.rename(vector_temp, vector_path)
        published_paths.append(vector_path)
        os.rename(source_row_temp, source_row_path)
        published_paths.append(source_row_path)
        os.rename(manifest_temp, manifest_path)
        published_paths.append(manifest_path)

        return {
            "manifest_path": str(manifest_path),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "source_sha256": source_sha256,
            "model_sha256": model_sha256,
            "encoder_spec_sha256": encoder_spec_sha256,
            "row_count": row_count,
            "files": manifest["files"],
        }
    except BaseException:
        for path in (vector_temp, source_row_temp, manifest_temp, *published_paths):
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        raise
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _read_verified_manifest(
    path: Path,
    expected_sha256: str,
) -> tuple[dict[str, Any], str, dict[str, int]]:
    before = _stat_signature(path)
    if before["size_bytes"] > MANIFEST_BUDGET_BYTES:
        raise ValueError("vector-bank manifest exceeds its maximum size")
    digest = hashlib.sha256()
    payload = bytearray()
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        opened_signature = {
            "device": int(opened.st_dev),
            "inode": int(opened.st_ino),
            "size_bytes": int(opened.st_size),
            "mtime_ns": int(opened.st_mtime_ns),
        }
        if opened_signature != before:
            raise RuntimeError("manifest changed before reading began")
        while True:
            block = handle.read(HASH_CHUNK_BYTES)
            if not block:
                break
            payload.extend(block)
            digest.update(block)
        after_handle = os.fstat(handle.fileno())
        after_signature = {
            "device": int(after_handle.st_dev),
            "inode": int(after_handle.st_ino),
            "size_bytes": int(after_handle.st_size),
            "mtime_ns": int(after_handle.st_mtime_ns),
        }
    after = _stat_signature(path)
    actual = digest.hexdigest()
    if before != after_signature or before != after or actual != expected_sha256:
        raise ValueError("manifest changed or differs from its expected SHA-256")
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("manifest is not valid UTF-8 JSON") from error
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    return manifest, actual, before


class StructureLibraryVectorBank:
    """Validated read-only vector-bank access with bounded ordered gathers."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        *,
        expected_manifest_sha256: str,
        expected_source_sha256: str,
        expected_model_sha256: str,
        expected_encoder_spec_sha256: str,
        expected_row_count: int,
        max_read_rows: int,
    ) -> None:
        self.root = Path(output_dir).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError(f"output_dir must be a directory: {self.root}")
        self.expected_manifest_sha256 = _validate_sha256(
            expected_manifest_sha256, "expected_manifest_sha256"
        )
        self.expected_source_sha256 = _validate_sha256(expected_source_sha256, "expected_source_sha256")
        self.expected_model_sha256 = _validate_sha256(expected_model_sha256, "expected_model_sha256")
        self.expected_encoder_spec_sha256 = _validate_sha256(
            expected_encoder_spec_sha256, "expected_encoder_spec_sha256"
        )
        self.expected_row_count = _positive_integer(expected_row_count, "expected_row_count")
        self.max_read_rows = _positive_integer(max_read_rows, "max_read_rows")
        if self.max_read_rows > MAX_READ_ROWS:
            raise ValueError(f"max_read_rows must not exceed {MAX_READ_ROWS}")

        self.manifest_path = self.root / MANIFEST_FILENAME
        self.vector_path = self.root / VECTOR_FILENAME
        self.source_row_path = self.root / SOURCE_ROW_FILENAME
        self._vectors: np.memmap | None = None
        self._source_rows: np.memmap | None = None
        self._closed = False

        manifest, manifest_sha256, manifest_signature = _read_verified_manifest(
            self.manifest_path, self.expected_manifest_sha256
        )
        self.manifest = manifest
        self.manifest_sha256 = manifest_sha256
        self._signatures = {"manifest": manifest_signature}
        self._validate_manifest_bindings()
        file_records = manifest["files"]
        self._signatures["vectors"] = self._verify_file_record(
            self.vector_path, file_records["vectors"], "vectors"
        )
        self._signatures["source_rows"] = self._verify_file_record(
            self.source_row_path, file_records["source_rows"], "source_rows"
        )

        try:
            self._source_rows = np.memmap(
                self.source_row_path,
                dtype=SOURCE_ROW_DTYPE,
                mode="r",
                shape=(self.expected_row_count,),
                order="C",
            )
            self._vectors = np.memmap(
                self.vector_path,
                dtype=VECTOR_DTYPE,
                mode="r",
                shape=(self.expected_row_count, EMBEDDING_DIM),
                order="C",
            )
            self._validate_sorted_axis()
            self._assert_files_unchanged()
        except BaseException:
            self.close()
            raise

    def _validate_manifest_bindings(self) -> None:
        manifest = self.manifest
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported vector-bank manifest schema_version")
        if manifest.get("kind") != "structure_library_vector_bank" or manifest.get("status") != "complete":
            raise ValueError("manifest does not describe a complete structure-library vector bank")
        if type(manifest.get("row_count")) is not int or manifest["row_count"] != self.expected_row_count:
            raise ValueError("manifest row_count differs from the expected row count")
        if type(manifest.get("embedding_dim")) is not int or manifest["embedding_dim"] != EMBEDDING_DIM:
            raise ValueError("manifest embedding dimension is not 512")
        source = manifest.get("source")
        if not isinstance(source, dict) or source.get("sha256") != self.expected_source_sha256:
            raise ValueError("manifest source SHA differs from the expected source")
        if manifest.get("model_sha256") != self.expected_model_sha256:
            raise ValueError("manifest model SHA differs from the expected model")
        if manifest.get("encoder_spec_sha256") != self.expected_encoder_spec_sha256:
            raise ValueError("manifest encoder-spec SHA differs from the expected specification")
        normalization = manifest.get("normalization")
        if normalization != {
            "kind": "l2",
            "atol": NORMALIZATION_ATOL,
            "rtol": NORMALIZATION_RTOL,
        }:
            raise ValueError("manifest normalization rule differs from the vector-bank reader")
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != {"vectors", "source_rows"}:
            raise ValueError("manifest files must contain vectors and source_rows records")
        expected_files = {
            "vectors": {
                "filename": VECTOR_FILENAME,
                "dtype": VECTOR_DTYPE.str,
                "shape": [self.expected_row_count, EMBEDDING_DIM],
                "order": "C",
                "size_bytes": self.expected_row_count * EMBEDDING_DIM * VECTOR_DTYPE.itemsize,
            },
            "source_rows": {
                "filename": SOURCE_ROW_FILENAME,
                "dtype": SOURCE_ROW_DTYPE.str,
                "shape": [self.expected_row_count],
                "order": "C",
                "size_bytes": self.expected_row_count * SOURCE_ROW_DTYPE.itemsize,
            },
        }
        for name, expected in expected_files.items():
            record = files[name]
            if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
                raise ValueError(f"manifest {name} record has an unexpected dtype, shape, or order")

    @staticmethod
    def _verify_file_record(path: Path, record: Any, name: str) -> dict[str, int]:
        if not isinstance(record, dict):
            raise ValueError(f"manifest {name} record must be an object")
        if record.get("filename") != path.name:
            raise ValueError(f"manifest {name} filename is unexpected")
        if type(record.get("size_bytes")) is not int or not path.is_file():
            raise ValueError(f"vector-bank {name} file is missing or has an invalid size record")
        if path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"vector-bank {name} file size differs from its manifest")
        expected_sha256 = _validate_sha256(record.get("sha256"), f"{name} file SHA-256")
        return _hash_stable_file(
            path, expected_sha256=expected_sha256, name=f"vector-bank {name} file"
        )

    def _validate_sorted_axis(self) -> None:
        assert self._source_rows is not None
        previous: int | None = None
        for start in range(0, self.expected_row_count, AXIS_VALIDATION_CHUNK_ROWS):
            block = self._source_rows[start : start + AXIS_VALIDATION_CHUNK_ROWS]
            if len(block) and int(block[0]) < 0:
                raise ValueError("source row axis contains a negative row ID")
            if len(block) > 1 and np.any(block[1:] <= block[:-1]):
                raise ValueError(f"source row axis is not strictly ascending in rows starting at {start}")
            if len(block) and previous is not None and int(block[0]) <= previous:
                raise ValueError("source row axis is not strictly ascending across chunk boundaries")
            if len(block):
                previous = int(block[-1])

    def _assert_files_unchanged(self) -> None:
        if self._closed:
            raise RuntimeError("vector bank is closed")
        for name, path in (
            ("manifest", self.manifest_path),
            ("vectors", self.vector_path),
            ("source_rows", self.source_row_path),
        ):
            if _stat_signature(path) != self._signatures[name]:
                raise RuntimeError(f"vector-bank {name} file changed after validation")

    def read_rows(self, source_rows: Sequence[int] | np.ndarray) -> np.ndarray:
        """Gather a bounded set of source rows in the caller's requested order."""
        if self._closed:
            raise RuntimeError("vector bank is closed")
        if isinstance(source_rows, np.ndarray):
            if source_rows.ndim != 1:
                raise ValueError("source_rows must be one-dimensional")
            requested_values: Sequence[Any] = source_rows
        elif isinstance(source_rows, Sequence) and not isinstance(source_rows, (str, bytes)):
            requested_values = source_rows
        else:
            raise TypeError("source_rows must be a bounded sequence")
        if len(requested_values) > self.max_read_rows:
            raise ValueError(f"requested {len(requested_values)} rows; limit is {self.max_read_rows}")

        requested = np.empty((len(requested_values),), dtype=SOURCE_ROW_DTYPE)
        seen: set[int] = set()
        for position, value in enumerate(requested_values):
            if isinstance(value, bool):
                raise ValueError("source_rows must contain nonnegative unique integers")
            try:
                source_row = int(operator.index(value))
            except TypeError as error:
                raise ValueError("source_rows must contain nonnegative unique integers") from error
            if source_row < 0 or source_row > np.iinfo(np.int64).max:
                raise ValueError("source_rows must contain nonnegative unique int64 values")
            if source_row in seen:
                raise ValueError(f"duplicate requested source_row: {source_row}")
            seen.add(source_row)
            requested[position] = source_row

        self._assert_files_unchanged()
        assert self._source_rows is not None and self._vectors is not None
        if len(requested) == 0:
            return np.empty((0, EMBEDDING_DIM), dtype=VECTOR_DTYPE, order="C")
        positions = np.searchsorted(self._source_rows, requested, side="left")
        valid = positions < self.expected_row_count
        if not valid.all():
            missing = [int(requested[i]) for i in np.flatnonzero(~valid)]
            raise KeyError(f"requested source rows are absent from the bank: {missing[:8]}")
        observed = self._source_rows[positions]
        matches = observed == requested
        if not matches.all():
            missing = [int(requested[i]) for i in np.flatnonzero(~matches)]
            raise KeyError(f"requested source rows are absent from the bank: {missing[:8]}")

        result = np.asarray(self._vectors[positions])
        if result.dtype.str != VECTOR_DTYPE.str or result.shape != (len(requested), EMBEDDING_DIM):
            raise RuntimeError("vector-bank gather changed FP32 dtype or requested row shape")
        if not result.flags.c_contiguous:
            raise RuntimeError("vector-bank gather is not C-contiguous")
        if not np.isfinite(result).all():
            raise ValueError("vector-bank gather contains non-finite values")
        norms = np.linalg.norm(result, axis=1)
        if not np.allclose(norms, 1.0, atol=NORMALIZATION_ATOL, rtol=NORMALIZATION_RTOL):
            raise ValueError("vector-bank gather has precision drift or non-normalized rows")
        self._assert_files_unchanged()
        return result

    def close(self) -> None:
        for array_name in ("_vectors", "_source_rows"):
            array = getattr(self, array_name, None)
            if array is not None:
                mmap = getattr(array, "_mmap", None)
                if mmap is not None:
                    mmap.close()
                setattr(self, array_name, None)
        self._closed = True

    def __enter__(self) -> "StructureLibraryVectorBank":
        if self._closed:
            raise RuntimeError("vector bank is closed")
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "EMBEDDING_DIM",
    "StructureLibraryVectorBank",
    "build_structure_library_vector_bank",
]
