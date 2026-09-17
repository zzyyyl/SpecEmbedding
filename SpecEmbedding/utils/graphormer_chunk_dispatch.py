"""One-shot GPU admission for the A33 Graphormer chunk measurement.

The CPU preparation and the CUDA measurement have different lifetimes.  This
module only owns the boundary between them: it validates one immutable request,
waits for one GPU from the shared project claim pool, passes the claim file
descriptor through ``run_with_storage.py``, and records one terminal receipt.
There is deliberately no retry after the measurement child is started.

The request shape is intentionally small::

    {
      "schema_version": "a33-graphormer-chunk-dispatch-v1",
      "source": {"path": "/data1/zyl/repos/...", "commit": "<40 hex>"},
      "python": "/home/zyl/anaconda3/envs/specembedding/bin/python",
      "manifest": {"path": ".../prepared_manifest.json", "sha256": "<64 hex>"},
      "storage_root": "/data1/zyl/SpecEmbedding",
      "runtime_root": "/data1/zyl/SpecEmbedding/rt/...",
      "output_root": "/data1/zyl/SpecEmbedding/evaluations/...",
      "log_root": "/data1/zyl/SpecEmbedding/audits/.../logs",
      "controller_root": "/data1/zyl/SpecEmbedding/audits/.../controller",
      "gpu_claim_root": "/data1/zyl/SpecEmbedding/audits/gpu_claims",
      "gpu_pool": [0, 1],
      "gpu_uuids": {"0": "GPU-...", "1": "GPU-..."}
    }

``gpu_uuids`` is optional at validation time because ``pin_pool`` is the
authoritative live inventory; when present it must equal that inventory at
dispatch.  No learning or measurement hyperparameters are accepted in the
request.  They are fixed by the prepared CPU manifest and the public measure
entry point.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import time
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from SpecEmbedding.utils.gpu import gpu_snapshot
from SpecEmbedding.utils.gpu_pool import pin_pool, wait_for_any_gpu
from SpecEmbedding.utils.gpu_stage_claim import (
    GPUClaim,
    popen_with_claim,
    process_identity,
    settle_controller_failure,
    wait_for_stage_gpu_claim,
)

SCHEMA_VERSION = "a33-graphormer-chunk-dispatch-v1"
SOURCE_PARENT = Path("/data1/zyl/repos")
STORAGE_ROOT = Path("/data1/zyl/SpecEmbedding")
GPU_CLAIM_ROOT = STORAGE_ROOT / "audits" / "gpu_claims"
GPU_POOL = (0, 1)
GPU_SETTINGS = {
    "min_free_mib": 10_000,
    "max_utilization": 100,
    "poll_seconds": 30,
    "hold_seconds": 120,
}
MEASURE_ENTRY = "measure_graphormer_chunks.py"
STORAGE_WRAPPER = "run_with_storage.py"
MEASURE_MODULE = "SpecEmbedding/utils/graphormer_chunk_measure.py"
RESOURCE_REPORT_NAME = "resource_report.json"
RESOURCE_FAILURE_NAME = "resource_failure.json"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DEVICE = re.compile(r"^cuda:(\d+)$")


class ChunkDispatchError(RuntimeError):
    """Raised when a request or its one-shot execution is unsafe."""


@dataclass(frozen=True)
class GPUAdmissionSettings:
    min_free_mib: int
    max_utilization: int
    poll_seconds: int
    hold_seconds: int


@dataclass(frozen=True)
class ChunkDispatchRequest:
    request_path: Path
    request_sha256: str
    source_root: Path
    source_commit: str
    python: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: Mapping[str, Any]
    storage_root: Path
    runtime_root: Path
    output_root: Path
    log_root: Path
    controller_root: Path
    dispatch_lock: Path
    gpu_claim_root: Path
    gpu_pool: tuple[int, ...]
    requested_gpu_uuids: dict[str, str] | None
    input_bindings: dict[str, tuple[Path, str]]


class _PermanentDispatchLock:
    """A JSON receipt created with O_EXCL and retained forever."""

    def __init__(self, path: Path, fd: int) -> None:
        self.path = path
        self.fd = fd
        self.closed = False

    @classmethod
    def create(cls, path: Path, payload: Mapping[str, Any]) -> "_PermanentDispatchLock":
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _private_dir(path.parent)
        try:
            fd = os.open(
                path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
            )
        except FileExistsError as error:
            raise ChunkDispatchError(f"single dispatch already exists: {path}") from error
        except OSError as error:
            raise ChunkDispatchError(f"cannot create single dispatch receipt: {path}: {error}") from error
        lock = cls(path, fd)
        try:
            lock.write(payload)
        except BaseException:
            # A newly created lock is intentionally retained even if the
            # first payload write fails: a later invocation must not retry.
            try:
                os.close(fd)
            finally:
                lock.closed = True
            raise
        return lock

    def write(self, payload: Mapping[str, Any]) -> None:
        if self.closed:
            raise ChunkDispatchError(f"dispatch receipt is closed: {self.path}")
        encoded = (json.dumps(dict(payload), sort_keys=True, allow_nan=False) + "\n").encode()
        os.lseek(self.fd, 0, os.SEEK_SET)
        os.ftruncate(self.fd, 0)
        os.write(self.fd, encoded)
        os.fsync(self.fd)

    def close(self) -> None:
        if not self.closed:
            os.close(self.fd)
            self.closed = True


def sha256_file(path: str | Path) -> str:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file() or resolved.is_symlink():
        raise ChunkDispatchError(f"required regular file is missing: {resolved}")
    digest = hashlib.sha256()
    try:
        with resolved.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise ChunkDispatchError(f"cannot hash {resolved}: {error}") from error
    return digest.hexdigest()


def _file_record(path: Path, expected: str) -> tuple[Path, str]:
    if not isinstance(expected, str) or _SHA256.fullmatch(expected) is None:
        raise ChunkDispatchError(f"invalid SHA-256 for {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ChunkDispatchError(f"file binding changed: {path}")
    return path, actual


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ChunkDispatchError(f"cannot read {label}: {path}: {error}") from error
    if not isinstance(value, dict):
        raise ChunkDispatchError(f"{label} must be a JSON object: {path}")
    return value


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise ChunkDispatchError(f"receipt already exists: {path}") from error
    except (OSError, TypeError, ValueError) as error:
        raise ChunkDispatchError(f"cannot write receipt {path}: {error}") from error


def _write_json_replace(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except (OSError, TypeError, ValueError) as error:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise ChunkDispatchError(f"cannot update receipt {path}: {error}") from error


def _private_dir(path: Path) -> None:
    try:
        info = path.stat()
    except OSError as error:
        raise ChunkDispatchError(f"cannot inspect directory: {path}") from error
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ChunkDispatchError(f"directory must be private and user-owned: {path}")


def _absolute(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value) or any(char in value for char in "<>"):
        raise ChunkDispatchError(f"{name} must be a concrete absolute path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ChunkDispatchError(f"{name} must be absolute: {value!r}")
    try:
        return path.resolve()
    except OSError as error:
        raise ChunkDispatchError(f"cannot resolve {name}: {value!r}") from error


def _below(path: Path, root: Path, name: str) -> None:
    if path == Path(path.anchor) or path.is_relative_to(Path("/home")):
        raise ChunkDispatchError(f"{name} must be on external storage: {path}")
    if not path.is_relative_to(root):
        raise ChunkDispatchError(f"{name} must be below {root}: {path}")


def _require_absent(path: Path, name: str) -> None:
    if path.exists() or path.is_symlink():
        raise ChunkDispatchError(f"existing {name} is present: {path}")


def _git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ChunkDispatchError(f"source git check failed: {root}: {error}") from error
    return result.stdout.strip()


def _source(document: Mapping[str, Any]) -> tuple[Path, str]:
    raw = document.get("source")
    if not isinstance(raw, Mapping):
        raise ChunkDispatchError("request source binding is required")
    if "path" not in raw or ("commit" in raw and "fullcommit" in raw):
        raise ChunkDispatchError("source must contain path and exactly one full git revision")
    path = _absolute(raw.get("path"), "source.path")
    commit = raw.get("commit", raw.get("fullcommit"))
    if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
        raise ChunkDispatchError("source.commit must be a lowercase 40-character git revision")
    parent = SOURCE_PARENT.resolve()
    if not path.is_relative_to(parent):
        raise ChunkDispatchError(f"source must be a fixed worktree below {parent}: {path}")
    if not path.is_dir():
        raise ChunkDispatchError(f"source worktree is missing: {path}")
    if _git(path, "rev-parse", "HEAD") != commit:
        raise ChunkDispatchError("source HEAD differs from request")
    if _git(path, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ChunkDispatchError("source worktree is dirty")
    for relative in (STORAGE_WRAPPER, MEASURE_ENTRY, MEASURE_MODULE):
        if not (path / relative).is_file():
            raise ChunkDispatchError(f"fixed source entry is missing: {relative}")
    source_files = raw.get("files")
    if source_files is not None:
        if not isinstance(source_files, Mapping) or not source_files:
            raise ChunkDispatchError("source.files must be a nonempty mapping")
        for relative, record in source_files.items():
            if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ChunkDispatchError(f"invalid source file path: {relative!r}")
            if not isinstance(record, Mapping) or set(record) != {"sha256"}:
                raise ChunkDispatchError("source.files entries must contain exactly sha256")
            _file_record(path / relative, record["sha256"])
    return path, commit


def _record(value: Any, name: str) -> tuple[Path, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ChunkDispatchError(f"{name} must contain exactly path and sha256")
    return _file_record(_absolute(value["path"], f"{name}.path"), value["sha256"])


def _manifest(document: Mapping[str, Any]) -> tuple[Path, str, dict[str, Any]]:
    keys = [key for key in ("manifest", "cpu_manifest") if key in document]
    if len(keys) != 1:
        raise ChunkDispatchError("request must contain exactly one manifest binding")
    path, digest = _record(document[keys[0]], keys[0])
    manifest = _read_json(path, "prepared CPU manifest")
    if manifest.get("schema_version") != "a33-graphormer-chunk-probe-v1":
        raise ChunkDispatchError("prepared CPU manifest has an unexpected schema")
    if manifest.get("state") not in {"prepared", "prepared_cpu_nonformal_diagnostic"}:
        raise ChunkDispatchError("prepared CPU manifest is not complete")
    for key in ("formal_result", "test_evaluated", "formal_checkpoint_reusable", "model_forward_performed", "gpu_used"):
        if manifest.get(key) is not False:
            raise ChunkDispatchError(f"prepared CPU manifest must mark {key}=false")
    return path, digest, manifest


def _gpu_settings(document: Mapping[str, Any]) -> GPUAdmissionSettings:
    raw = document.get("gpu_settings")
    if raw is not None:
        if not isinstance(raw, Mapping) or set(raw) != set(GPU_SETTINGS):
            raise ChunkDispatchError("gpu_settings must contain the fixed four admission fields")
        if {key: raw[key] for key in GPU_SETTINGS} != GPU_SETTINGS:
            raise ChunkDispatchError("GPU admission settings differ from the fixed A33 protocol")
    return GPUAdmissionSettings(**GPU_SETTINGS)


def _gpu_pool(document: Mapping[str, Any]) -> tuple[tuple[int, ...], dict[str, str] | None]:
    raw = document.get("gpu_pool")
    if not isinstance(raw, list) or any(type(value) is not int for value in raw):
        raise ChunkDispatchError("gpu_pool must explicitly list physical GPU indices")
    pool = tuple(raw)
    if pool != GPU_POOL:
        raise ChunkDispatchError(f"gpu_pool must be exactly {list(GPU_POOL)}")
    aliases = [key for key in ("gpu_uuids", "pinned_gpu_uuids") if key in document]
    if len(aliases) > 1:
        raise ChunkDispatchError("request contains duplicate GPU UUID bindings")
    if not aliases:
        return pool, None
    raw_uuids = document[aliases[0]]
    if not isinstance(raw_uuids, Mapping):
        raise ChunkDispatchError("gpu_uuids must be a mapping")
    uuids = {str(key): value for key, value in raw_uuids.items()}
    if set(uuids) != {str(index) for index in GPU_POOL} or any(not isinstance(value, str) or not value for value in uuids.values()):
        raise ChunkDispatchError("gpu_uuids must contain unique nonempty UUIDs for GPUs 0 and 1")
    if len(set(uuids.values())) != len(uuids):
        raise ChunkDispatchError("gpu_uuids must contain unique UUIDs")
    return pool, uuids


def _bindings(document: Mapping[str, Any]) -> dict[str, tuple[Path, str]]:
    raw = document.get("input_bindings", {})
    if not isinstance(raw, Mapping):
        raise ChunkDispatchError("input_bindings must be a mapping")
    return {str(key): _record(value, f"input_bindings.{key}") for key, value in raw.items()}


def validate_request(
    request: Mapping[str, Any] | str | Path,
    *,
    request_path: str | Path | None = None,
    allow_existing_outputs: bool = False,
) -> ChunkDispatchRequest:
    """Validate a request and all static file/source bindings.

    This does not run the public CPU manifest validator.  Call
    :func:`preflight_request` before waiting for a GPU and again after claiming
    one.  ``allow_existing_outputs`` is only for the measurement child, after
    the controller has created its result/log directories.
    """

    if isinstance(request, (str, Path)):
        path = Path(request).expanduser().resolve()
        document = _read_json(path, "A33 chunk dispatch request")
    else:
        document = dict(request)
        path = Path(request_path).expanduser().resolve() if request_path is not None else Path("<in-memory-request>")
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ChunkDispatchError("unsupported A33 chunk dispatch schema")
    allowed = {
        "schema_version", "source", "python", "interpreter", "manifest", "cpu_manifest",
        "storage_root", "runtime_root", "output_root", "log_root", "controller_root",
        "gpu_claim_root", "gpu_pool", "gpu_uuids", "pinned_gpu_uuids", "gpu_settings",
        "input_bindings", "audit_root",
    }
    unknown = set(document) - allowed
    if unknown:
        raise ChunkDispatchError(f"unknown request fields: {sorted(unknown)!r}")

    source_root, source_commit = _source(document)
    python_keys = [key for key in ("python", "interpreter") if key in document]
    if len(python_keys) != 1:
        raise ChunkDispatchError("request must contain exactly one Python interpreter binding")
    python = _absolute(document[python_keys[0]], python_keys[0])
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ChunkDispatchError(f"Python interpreter is not executable: {python}")
    manifest_path, manifest_sha, manifest = _manifest(document)

    storage_root = _absolute(document.get("storage_root"), "storage_root")
    if storage_root != STORAGE_ROOT.resolve():
        raise ChunkDispatchError(f"storage_root is not the fixed external root: {storage_root}")
    if not storage_root.is_dir():
        raise ChunkDispatchError(f"storage_root is missing: {storage_root}")
    if document.get("audit_root") is not None:
        audit_root = _absolute(document["audit_root"], "audit_root")
        _below(audit_root, storage_root, "audit_root")
    runtime_root = _absolute(document.get("runtime_root"), "runtime_root")
    output_root = _absolute(document.get("output_root"), "output_root")
    log_root = _absolute(document.get("log_root"), "log_root")
    controller_root = _absolute(document.get("controller_root"), "controller_root")
    for name, value in (("runtime_root", runtime_root), ("output_root", output_root), ("log_root", log_root), ("controller_root", controller_root)):
        _below(value, storage_root, name)
    if len({runtime_root, output_root, log_root, controller_root}) != 4:
        raise ChunkDispatchError("runtime/output/log/controller roots must be distinct")
    if not allow_existing_outputs:
        for name, value in (("runtime_root", runtime_root), ("output_root", output_root), ("log_root", log_root), ("controller_root", controller_root)):
            _require_absent(value, name)
    else:
        # The wrapper has created runtime_root and the controller has created
        # log/controller roots.  The public measure entry creates output_root
        # atomically, so a child may legitimately arrive before that directory
        # exists (or after it exists with its report in progress).
        for name, value in (("runtime_root", runtime_root), ("log_root", log_root), ("controller_root", controller_root)):
            if not value.is_dir():
                raise ChunkDispatchError(f"child request root is missing: {name}: {value}")
        if output_root.exists() and not output_root.is_dir():
            raise ChunkDispatchError(f"child output_root is not a directory: {output_root}")

    claim_raw = document.get("gpu_claim_root")
    gpu_claim_root = _absolute(claim_raw, "gpu_claim_root")
    if gpu_claim_root != GPU_CLAIM_ROOT.resolve():
        raise ChunkDispatchError(f"gpu_claim_root is not the shared project claim root: {gpu_claim_root}")
    _below(gpu_claim_root, storage_root, "gpu_claim_root")
    pool, requested_uuids = _gpu_pool(document)
    _gpu_settings(document)
    input_bindings = _bindings(document)
    dispatch_lock = controller_root / "single_dispatch.lock"
    if not allow_existing_outputs:
        _require_absent(dispatch_lock, "single dispatch lock")
    request_sha = None if path.name == "<in-memory-request>" else sha256_file(path)
    return ChunkDispatchRequest(
        request_path=path,
        request_sha256=request_sha or ("0" * 64),
        source_root=source_root,
        source_commit=source_commit,
        python=python,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        manifest=manifest,
        storage_root=storage_root,
        runtime_root=runtime_root,
        output_root=output_root,
        log_root=log_root,
        controller_root=controller_root,
        dispatch_lock=dispatch_lock,
        gpu_claim_root=gpu_claim_root,
        gpu_pool=pool,
        requested_gpu_uuids=requested_uuids,
        input_bindings=input_bindings,
    )


def _default_manifest_validator(path: Path, *, source_root: Path | None = None) -> Mapping[str, Any]:
    try:
        module = import_module("SpecEmbedding.utils.graphormer_chunk_measure")
        validate_prepared_manifest = getattr(module, "validate_prepared_manifest")
    except (ImportError, ModuleNotFoundError) as error:
        raise ChunkDispatchError("graphormer chunk measure validator is unavailable") from error
    module_path = getattr(module, "__file__", None)
    if source_root is not None:
        if not isinstance(module_path, str) or not Path(module_path).resolve().is_relative_to(source_root):
            raise ChunkDispatchError("prepared manifest validator was imported outside the requested source worktree")
    try:
        return validate_prepared_manifest(path, require_original_worktree=True, verify_files=True)
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        raise ChunkDispatchError(f"prepared manifest preflight failed: {error}") from error


def preflight_request(
    binding: ChunkDispatchRequest,
    *,
    manifest_validator: Callable[[Path], Mapping[str, Any]] | None = None,
) -> Mapping[str, Any]:
    """Re-hash request inputs and invoke the public CPU manifest validator."""

    if binding.request_path.name != "<in-memory-request>" and sha256_file(binding.request_path) != binding.request_sha256:
        raise ChunkDispatchError("dispatch request changed during preflight")
    current_source, current_commit = _source({"source": {"path": str(binding.source_root), "commit": binding.source_commit}})
    if current_source != binding.source_root or current_commit != binding.source_commit:
        raise ChunkDispatchError("source binding changed during preflight")
    for name, (path, expected) in binding.input_bindings.items():
        _file_record(path, expected)
    _file_record(binding.manifest_path, binding.manifest_sha256)
    current_manifest = _read_json(binding.manifest_path, "prepared CPU manifest")
    if current_manifest != dict(binding.manifest):
        raise ChunkDispatchError("prepared CPU manifest contents changed during preflight")
    if manifest_validator is None:
        def validator(path: Path) -> Mapping[str, Any]:
            return _default_manifest_validator(path, source_root=binding.source_root)
    else:
        validator = manifest_validator
    try:
        result = validator(binding.manifest_path)
    except ChunkDispatchError:
        raise
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        raise ChunkDispatchError(f"prepared manifest validator failed: {error}") from error
    if not isinstance(result, Mapping):
        raise ChunkDispatchError("prepared manifest validator returned a non-mapping")
    receipt = result.get("manifest_receipt")
    if isinstance(receipt, Mapping) and receipt.get("sha256") != binding.manifest_sha256:
        raise ChunkDispatchError("prepared manifest validator returned a different manifest SHA")
    return result


def _pinned(value: Mapping[Any, Any]) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ChunkDispatchError("GPU inventory did not return a mapping")
    result = {str(key): str(item) for key, item in value.items()}
    expected = {str(index) for index in GPU_POOL}
    if set(result) != expected or any(not value for value in result.values()) or len(set(result.values())) != len(result):
        raise ChunkDispatchError("GPU inventory is not exactly physical GPUs 0 and 1")
    return result


def _state(value: Mapping[str, Any], pinned: Mapping[str, str], settings: GPUAdmissionSettings) -> dict[str, Any]:
    try:
        index = int(value["index"])
        uuid = str(value["uuid"])
        free = int(value["memory_free_mib"])
        utilization = int(value["utilization_gpu_pct"])
    except (KeyError, TypeError, ValueError) as error:
        raise ChunkDispatchError("GPU admission returned an invalid state") from error
    if index not in GPU_POOL or uuid != pinned.get(str(index)):
        raise ChunkDispatchError("GPU admission selected an unexpected physical GPU")
    if free < settings.min_free_mib or utilization > settings.max_utilization:
        raise ChunkDispatchError("selected GPU no longer satisfies fixed admission")
    return dict(value)


def _owner(binding: ChunkDispatchRequest) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "request_sha256": binding.request_sha256,
        "source_commit": binding.source_commit,
        "manifest_sha256": binding.manifest_sha256,
        "controller_pid": os.getpid(),
        "controller_identity": process_identity(os.getpid()),
    }


def _environment(binding: ChunkDispatchRequest, pinned: Mapping[str, str], selected: int) -> tuple[dict[str, str], str]:
    order = [pinned[str(index)] for index in binding.gpu_pool]
    try:
        logical = binding.gpu_pool.index(selected)
    except ValueError as error:
        raise ChunkDispatchError(f"selected GPU is outside request pool: {selected}") from error
    device = f"cuda:{logical}"
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment.pop("PYTHONPATH", None)
    environment.update({
        "CUDA_VISIBLE_DEVICES": ",".join(order),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "SPECEMBEDDING_REQUIRE_CUDA": "1",
        "SPECEMBEDDING_EXPECTED_CUDA_DEVICE": device,
        "SPECEMBEDDING_EXPECTED_CUDA_UUID": pinned[str(selected)],
        "PYTHONPATH": str(binding.source_root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    return environment, device


def _validate_measure_environment(binding: ChunkDispatchRequest, device: str) -> dict[str, Any]:
    """Validate the child-visible CUDA mapping created by :func:`_environment`."""

    match = _DEVICE.fullmatch(device)
    if match is None:
        raise ChunkDispatchError("measure device must be an explicit cuda:N")
    logical_index = int(match.group(1))
    if logical_index >= len(binding.gpu_pool):
        raise ChunkDispatchError("measure device is outside the two-GPU request pool")
    visible_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible = [item for item in visible_raw.split(",") if item]
    if len(visible) != len(binding.gpu_pool) or len(set(visible)) != len(visible):
        raise ChunkDispatchError("CUDA_VISIBLE_DEVICES does not expose the complete ordered GPU pool")
    expected_uuid = None
    uuid_source = "controller_environment_only"
    if binding.requested_gpu_uuids is not None:
        expected_visible = [binding.requested_gpu_uuids[str(index)] for index in binding.gpu_pool]
        if visible != expected_visible:
            raise ChunkDispatchError("CUDA_VISIBLE_DEVICES UUID order differs from the request binding")
        expected_uuid = binding.requested_gpu_uuids[str(binding.gpu_pool[logical_index])]
        uuid_source = "request.gpu_uuids"
    actual_uuid = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_UUID")
    if not actual_uuid:
        raise ChunkDispatchError("selected CUDA UUID environment binding is missing")
    if expected_uuid is not None and actual_uuid != expected_uuid:
        raise ChunkDispatchError("selected CUDA UUID differs from the logical device binding")
    expected_device = os.environ.get("SPECEMBEDDING_EXPECTED_CUDA_DEVICE")
    if expected_device != device:
        raise ChunkDispatchError("selected logical CUDA device differs from the environment binding")
    return {
        "device": device,
        "logical_index": logical_index,
        "visible_gpu_uuids": visible,
        "selected_uuid": actual_uuid,
        "expected_uuid": expected_uuid,
        "uuid_binding_source": uuid_source,
    }


def _wrapper_argv(binding: ChunkDispatchRequest, device: str) -> list[str]:
    return [
        str(binding.python),
        str(binding.source_root / STORAGE_WRAPPER),
        "--storage-root", str(binding.storage_root),
        "--runtime-root", str(binding.runtime_root),
        "--",
        str(binding.python),
        str(binding.source_root / MEASURE_ENTRY),
        "--request", str(binding.request_path),
        "--device", device,
        "--output-root", str(binding.output_root),
    ]


def _report_check(
    binding: ChunkDispatchRequest,
    *,
    device: str | None = None,
    selected_uuid: str | None = None,
) -> dict[str, Any]:
    path = binding.output_root / RESOURCE_REPORT_NAME
    if not path.is_file() or path.is_symlink():
        raise ChunkDispatchError(f"completed child did not produce {path}")
    report = _read_json(path, "resource measurement report")
    if report.get("state") != "complete":
        raise ChunkDispatchError(f"resource measurement report is not complete: {report.get('state')!r}")
    if report.get("schema_version") != "a33-graphormer-chunk-measure-v1":
        raise ChunkDispatchError("resource measurement report has an unexpected schema")
    for key, expected in (("formal_result", False), ("test_evaluated", False),
                          ("formal_checkpoint_reusable", False), ("model_forward_performed", True),
                          ("gpu_used", True)):
        if report.get(key) is not expected:
            raise ChunkDispatchError(f"resource measurement report has invalid {key}")
    if report.get("manifest_sha256") != binding.manifest_sha256:
        raise ChunkDispatchError("resource measurement report has a different manifest SHA")
    if _absolute(report.get("manifest_path"), "resource_report.manifest_path") != binding.manifest_path:
        raise ChunkDispatchError("resource measurement report points at a different manifest")
    if _absolute(report.get("output_root"), "resource_report.output_root") != binding.output_root:
        raise ChunkDispatchError("resource measurement report points at a different output root")
    if device is not None and report.get("device") != device:
        raise ChunkDispatchError("resource measurement report used a different logical device")
    if report.get("execution") != binding.manifest.get("execution"):
        raise ChunkDispatchError("resource measurement report execution differs from the prepared manifest")
    replay = report.get("synthetic_replay")
    if not isinstance(replay, Mapping):
        raise ChunkDispatchError("resource measurement report has no synthetic replay")
    checks = replay.get("checks")
    if not isinstance(checks, Mapping):
        raise ChunkDispatchError("synthetic replay has no checks")
    required_checks = ("same_chunk_layout", "outputs", "loss", "gradients", "rng_before",
                       "rng_after_forward", "rng_after_backward")
    if any(checks.get(key) is not True for key in required_checks):
        raise ChunkDispatchError("synthetic replay did not pass every required check")
    rng = replay.get("rng")
    if not isinstance(rng, Mapping) or rng.get("cuda_state_compared") is not True:
        raise ChunkDispatchError("synthetic replay did not compare the target CUDA RNG state")
    consumed = rng.get("forward_device_rng_consumed")
    if (not isinstance(consumed, Mapping) or consumed.get("reference") is not True
            or consumed.get("checkpoint") is not True):
        raise ChunkDispatchError("synthetic replay did not consume the target CUDA RNG in both paths")
    synthetic = replay.get("synthetic")
    if not isinstance(synthetic, Mapping) or synthetic.get("target_device_rng_check") is not True:
        raise ChunkDispatchError("synthetic replay did not consume the target-device RNG")
    cases = report.get("cases")
    if not isinstance(cases, Mapping) or set(cases) != {"canonical", "tail391", "tail350"}:
        raise ChunkDispatchError("resource measurement report does not contain all fixed cases")

    def expected_summary(name: str) -> Mapping[str, Any]:
        if name == "canonical":
            inherited = binding.manifest.get("canonical_inherited")
            candidate = inherited.get("candidate") if isinstance(inherited, Mapping) else None
        else:
            manifest_cases = binding.manifest.get("cases")
            candidate = manifest_cases.get(name) if isinstance(manifest_cases, Mapping) else None
        summary = candidate.get("batch_summary") if isinstance(candidate, Mapping) else None
        if not isinstance(summary, Mapping):
            # The canonical inherited payload uses ``summary`` while each
            # tail payload is recorded under ``batch_summary``.
            if name == "canonical" and isinstance(candidate, Mapping):
                summary = candidate.get("summary")
        required = ("logical_queries", "negative_graphs", "negative_min", "negative_max",
                    "negative_mean", "positive_graphs", "total_molecule_graphs")
        if (not isinstance(summary, Mapping)
                or any(key not in summary for key in required)):
            raise ChunkDispatchError(f"prepared manifest has no complete {name} candidate summary")
        for key in required:
            value = summary[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ChunkDispatchError(f"prepared manifest {name} summary has invalid {key}")
        if int(summary["logical_queries"]) != 128 or int(summary["negative_graphs"]) < 0:
            raise ChunkDispatchError(f"prepared manifest {name} summary has invalid query/negative count")
        return summary

    for name, case in cases.items():
        if not isinstance(case, Mapping) or not isinstance(case.get("measurement"), Mapping) or case["measurement"].get("state") != "complete":
            raise ChunkDispatchError(f"resource measurement case is incomplete: {name}")
        expected_epoch = 1 if name != "tail391" else 9
        if case.get("candidate_epoch") != expected_epoch:
            raise ChunkDispatchError(f"resource measurement case has wrong epoch: {name}")
        if case.get("include_validation") is not (name == "canonical"):
            raise ChunkDispatchError(f"resource measurement case has wrong validation flag: {name}")
        expected = expected_summary(name)
        input_record = case.get("input")
        if not isinstance(input_record, Mapping) or input_record.get("batch_summary") != dict(expected):
            raise ChunkDispatchError(f"resource measurement case is not bound to the prepared {name} summary")
        logical = case["measurement"].get("logical_batch")
        if not isinstance(logical, Mapping) or any(logical.get(key) != expected[key] for key in expected):
            raise ChunkDispatchError(f"resource measurement case changed the logical batch: {name}")
        if int(logical["negative_graphs"]) < 0:
            raise ChunkDispatchError(f"resource measurement case has a negative candidate count: {name}")
    if selected_uuid is not None:
        limits = report.get("resource_limits")
        admission = limits.get("gpu_admission", {}) if isinstance(limits, Mapping) else {}
        if not isinstance(admission, Mapping) or admission.get("uuid") not in {None, selected_uuid}:
            raise ChunkDispatchError("resource report GPU UUID differs from the claimed UUID")
    return report


def dispatch(
    request_path: str | Path,
    *,
    manifest_validator: Callable[[Path], Mapping[str, Any]] | None = None,
    pin_pool_fn: Callable[[Sequence[int]], Mapping[Any, Any]] | None = None,
    wait_for_stage_gpu_claim_fn: Callable[..., tuple[GPUClaim, dict[str, Any]]] | None = None,
    snapshot_fn: Callable[..., tuple[Mapping[str, Any], str]] | None = None,
    wait_for_any_gpu_fn: Callable[..., Mapping[str, Any]] | None = None,
    popen_factory: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> int:
    """Run exactly one claimed measurement child in the foreground."""

    path = Path(request_path).expanduser().resolve()
    document = _read_json(path, "A33 chunk dispatch request")
    binding = validate_request(document, request_path=path)
    pin_fn = pin_pool if pin_pool_fn is None else pin_pool_fn
    wait_claim_fn = wait_for_stage_gpu_claim if wait_for_stage_gpu_claim_fn is None else wait_for_stage_gpu_claim_fn
    snapshot = gpu_snapshot if snapshot_fn is None else snapshot_fn
    wait_any = wait_for_any_gpu if wait_for_any_gpu_fn is None else wait_for_any_gpu_fn
    popen = subprocess.Popen if popen_factory is None else popen_factory
    sleeper = time.sleep if sleep_fn is None else sleep_fn
    settings = _gpu_settings(document)

    def run_preflight() -> Mapping[str, Any]:
        if manifest_validator is None:
            # Keep the validator's import path bound to this request's fixed
            # source worktree.  Passing the bare function here would lose
            # that binding and could validate with the caller's checkout.
            return preflight_request(binding)
        return preflight_request(binding, manifest_validator=manifest_validator)

    # Input validation is deliberately before the controller lock and before
    # the GPU wait.  A bad manifest therefore cannot occupy a shared card.
    run_preflight()
    pinned = _pinned(pin_fn(binding.gpu_pool))
    if binding.requested_gpu_uuids is not None and pinned != binding.requested_gpu_uuids:
        raise ChunkDispatchError("live GPU UUID inventory differs from request")

    started = time.time()
    controller_root = binding.controller_root
    if controller_root.exists() or controller_root.is_symlink():
        raise ChunkDispatchError(f"existing controller_root is present: {controller_root}")
    controller_root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = _PermanentDispatchLock.create(binding.dispatch_lock, {
        **_owner(binding),
        "state": "created",
        "request": str(path),
        "created_at": started,
    })
    claim: GPUClaim | None = None
    child: Any = None
    child_exit: int | None = None
    child_confirmed = False
    claim_detached = False
    selected: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    state = "dispatch_failed"
    result_code = 2
    error_text: str | None = None
    stdout_path = binding.log_root / "measure.stdout.log"
    stderr_path = binding.log_root / "measure.stderr.log"
    start_path = binding.controller_root / "start.json"
    exit_path = binding.controller_root / "exit.json"
    admission_snapshots: list[dict[str, Any]] = []

    def live_preflight() -> None:
        run_preflight()

    try:
        # These three roots are still absent because validate_request ran with
        # the controller lock absent.  Create them exactly once after the
        # permanent lock is secured; a failed setup is never retried.
        binding.log_root.mkdir(mode=0o700, parents=True, exist_ok=False)
        _write_json_new(start_path, {
            **_owner(binding),
            "state": "waiting_for_gpu",
            "request": str(path),
            "gpu_pool": list(binding.gpu_pool),
            "gpu_settings": GPU_SETTINGS,
            "manifest_sha256": binding.manifest_sha256,
            "measure_pid": None,
            "measure_identity": None,
            "selected_physical_gpu": None,
            "selected_uuid": None,
            "device": None,
            "selected_state": None,
            "admission_snapshots": [],
            "started_at": started,
        })
        lock.write({**_owner(binding), "state": "waiting_for_gpu", "request": str(path)})
        live_preflight()

        owner = {**_owner(binding), "stage": "a33_graphormer_chunk_measure"}
        def recording_snapshot(device_name: str, **kwargs: Any):
            state_value, table = snapshot(device_name, **kwargs)
            admission_snapshots.append({
                "at": time.time(),
                "device": str(device_name),
                "state": dict(state_value),
            })
            return state_value, table

        claim, selected_state = wait_claim_fn(
            list(binding.gpu_pool),
            settings,
            pinned,
            binding.gpu_claim_root,
            owner,
            wait_for_any_gpu_fn=wait_any,
            snapshot_fn=recording_snapshot,
            before_dispatch=live_preflight,
            sleep=sleeper,
        )
        selected = _state(selected_state, pinned, settings)
        selected_index = int(selected["index"])
        environment, device = _environment(binding, pinned, selected_index)
        command = _wrapper_argv(binding, device)
        lock.write({
            **owner,
            "state": "gpu_claimed",
            "gpu_index": selected_index,
            "gpu_uuid": pinned[str(selected_index)],
            "device": device,
        })
        _write_json_replace(start_path, {
            **_owner(binding),
            "state": "starting",
            "request": str(path),
            "gpu_pool": list(binding.gpu_pool),
            "gpu_uuid_order": [pinned[str(index)] for index in binding.gpu_pool],
            "gpu_settings": GPU_SETTINGS,
            "manifest_sha256": binding.manifest_sha256,
            "selected_physical_gpu": selected_index,
            "selected_uuid": pinned[str(selected_index)],
            "device": device,
            "selected_state": selected,
            "admission_snapshots": admission_snapshots,
            "command": command,
            "environment": {
                key: environment[key]
                for key in ("CUDA_VISIBLE_DEVICES", "SPECEMBEDDING_REQUIRE_CUDA", "SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "SPECEMBEDDING_EXPECTED_CUDA_UUID")
            },
            "started_at": started,
            "admitted_at": time.time(),
        })
        stdout = stdout_path.open("x", encoding="utf-8")
        stderr = stderr_path.open("x", encoding="utf-8")
        with stdout, stderr:
            child = popen_with_claim(
                command,
                claim,
                popen_factory=popen,
                cwd=str(binding.source_root),
                env=environment,
                stdout=stdout,
                stderr=stderr,
                text=True,
                shell=False,
                start_new_session=True,
            )
            identity = process_identity(int(child.pid))
            claim.write({**owner, "state": "claimed", "gpu_index": selected_index,
                         "gpu_uuid": pinned[str(selected_index)], "measure_pid": int(child.pid),
                         "measure_identity": identity})
            _write_json_replace(start_path, {
                **_read_json(start_path, "start receipt"),
                "state": "started",
                "measure_pid": int(child.pid),
                "measure_identity": identity,
                "started_at": time.time(),
            })
            lock.write({**owner, "state": "running", "gpu_index": selected_index,
                        "gpu_uuid": pinned[str(selected_index)], "device": device,
                        "measure_pid": int(child.pid), "measure_identity": identity})
            child_exit = int(child.wait())
            child_confirmed = True

        # The claim remains held through input and result verification, and is
        # released only in the final block after the child is known dead.
        live_preflight()
        if child_exit != 0:
            state = "measure_failed"
            result_code = child_exit if child_exit and child_exit > 0 else 1
            error_text = f"measure child exited with code {child_exit}"
        else:
            try:
                report = _report_check(
                    binding,
                    device=None if selected is None else f"cuda:{binding.gpu_pool.index(int(selected['index']))}",
                    selected_uuid=None if selected is None else str(selected["uuid"]),
                )
            except ChunkDispatchError:
                state = "resource_report_failed"
                result_code = 3
                raise
            else:
                state = "completed"
                result_code = 0
    except BaseException as error:
        error_text = str(error) or type(error).__name__
        if child is not None and not child_confirmed:
            try:
                outcome = settle_controller_failure(claim, child, _owner(binding)) if claim is not None else {}
            except BaseException as settle_error:
                outcome = {"claim_state": "settle_failed", "claim_released": False,
                           "settle_error": repr(settle_error)}
            if outcome.get("claim_state") == "inherited_child_fd":
                claim_detached = True
                claim = None
                state = "possibly_dispatched_needs_inspection"
                result_code = 1
            elif outcome.get("claim_state") == "released" and outcome.get("child_exit_code") is not None:
                if outcome.get("child_exit_code") is not None:
                    child_exit = int(outcome["child_exit_code"])
                    child_confirmed = True
                claim = None
                state = "controller_failed_child_observed"
                result_code = 1
            else:
                # A failed settlement cannot establish that the child is dead.
                # Keep the inherited descriptor as the only safe lease owner;
                # never claim release or retry from this controller.
                if claim is not None and not claim.closed:
                    try:
                        claim.detach_controller_copy()
                    except BaseException:
                        pass
                claim = None
                claim_detached = True
                state = "possibly_dispatched_needs_inspection"
                result_code = 1
        elif state == "dispatch_failed":
            result_code = 2
    finally:
        if claim is not None:
            try:
                claim.release({
                    **_owner(binding),
                    "state": "released",
                    "gpu_index": None if selected is None else selected.get("index"),
                    "gpu_uuid": None if selected is None else selected.get("uuid"),
                    "measure_pid": None if child is None else getattr(child, "pid", None),
                    "child_exit_code": child_exit,
                })
            except BaseException as release_error:
                state = "claim_release_failed"
                result_code = 1
                error_text = error_text or str(release_error)
        exit_record = {
            **_owner(binding),
            "state": state,
            "request": str(path),
            "gpu_index": None if selected is None else selected.get("index"),
            "gpu_uuid": None if selected is None else selected.get("uuid"),
            "device": None if selected is None else f"cuda:{binding.gpu_pool.index(int(selected['index']))}",
            "selected_state": selected,
            "measure_pid": None if child is None else getattr(child, "pid", None),
            "measure_identity": None if child is None else process_identity(int(child.pid)),
            "child_exit_code": child_exit,
            "claim_state": "inherited_child_fd" if claim_detached else ("released" if claim is not None or child_confirmed else "not_acquired"),
            "claim_released": not claim_detached and (claim is not None or child_confirmed),
            "result_code": result_code,
            "manifest_sha256": binding.manifest_sha256,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "resource_report": str(binding.output_root / RESOURCE_REPORT_NAME),
            "resource_report_state": None if report is None else report.get("state"),
            "admission_snapshots": admission_snapshots,
            "finished_at": time.time(),
        }
        if error_text:
            exit_record["error"] = error_text
        try:
            _write_json_new(exit_path, exit_record)
            if state == "completed" and result_code == 0:
                _write_json_new(binding.controller_root / "completed.json", {
                    **exit_record,
                    "state": "completed",
                    "resource_report_verified": True,
                })
            lock.write({**_owner(binding), "state": state, "gpu_index": exit_record["gpu_index"],
                        "gpu_uuid": exit_record["gpu_uuid"], "measure_pid": exit_record["measure_pid"],
                        "child_exit_code": child_exit, "result_code": result_code,
                        "finished_at": exit_record["finished_at"]})
        except BaseException as receipt_error:
            # A receipt failure is never success, and the permanent lock is
            # retained for postmortem inspection.
            state = "receipt_write_failed"
            result_code = 1
            try:
                lock.write({**_owner(binding), "state": state, "error": repr(receipt_error)})
            except BaseException:
                pass
        finally:
            lock.close()
    return result_code


__all__ = [
    "ChunkDispatchError",
    "ChunkDispatchRequest",
    "GPUAdmissionSettings",
    "GPU_CLAIM_ROOT",
    "GPU_POOL",
    "GPU_SETTINGS",
    "MEASURE_ENTRY",
    "MEASURE_MODULE",
    "SCHEMA_VERSION",
    "SOURCE_PARENT",
    "STORAGE_ROOT",
    "dispatch",
    "preflight_request",
    "sha256_file",
    "validate_request",
]
