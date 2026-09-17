"""Single-use A33 Graphormer resource-probe admission and dispatch.

This module is a small controller around the already prepared
``probe_graphormer_resources.py`` command.  It verifies a frozen request,
waits for one eligible physical GPU, holds the project's shared ``gpuN.lock``
until the measure child exits, and records every terminal outcome.  The
controller does not import the probe entry point and never retries a measure
failure or an OOM.

The production request uses the following fields::

    {
      "schema_version": 1,
      "audit_root": "/data1/.../optimization_a33_graphormer_20260916",
      "source": {"path": "/data1/.../SpecEmbedding-a33-graphormer-20260916",
                 "commit": "<40 lowercase hex characters>"},
      "storage_root": "/data1/zyl/SpecEmbedding",
      "runtime_root": "/data1/zyl/SpecEmbedding/rt/a33_graphormer",
      "log_root": "<new external directory>",
      "output_root": "<new external directory>",
      "gpu_claim_root": "/data1/zyl/SpecEmbedding/audits/gpu_claims",
      "prepare_manifest": {"path": ".../probe_manifest.json",
                            "sha256": "<sha256>"},
      "config_bindings": {"probe_params": {"path": "...", "sha256": "..."},
                           "graphormer_config": {"path": "...", "sha256": "..."}},
      "input_bindings": {"candidate_training_input": {"path": "...", "sha256": "..."}},
      "measure_argv": ["<python>", "<source>/probe_graphormer_resources.py",
                        "--mode", "measure", "--runtime-root", "...",
                        "--device", "cuda:0"]
    }

``log_root`` and ``output_root`` must not exist when dispatch starts.  The
prepared runtime already exists and may contain the CPU preparation artifacts;
``resource_report.json`` must be absent.  The controller creates
``<audit_root>/dispatch/single_dispatch.lock`` with an exclusive create and
never removes it.  ``start.json``, ``exit.json`` and, on verified success,
``completed.json`` are written below ``output_root``; child stdout/stderr are
kept below ``log_root``.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from SpecEmbedding.utils.gpu import gpu_snapshot
from SpecEmbedding.utils.gpu_pool import pin_pool, wait_for_any_gpu

SOURCE_ROOT = Path("/data1/zyl/repos/SpecEmbedding-a33-graphormer-20260916")
AUDIT_ROOT = Path("/data1/zyl/SpecEmbedding/audits/optimization_a33_graphormer_20260916")
STORAGE_ROOT = Path("/data1/zyl/SpecEmbedding")
GPU_CLAIM_ROOT = STORAGE_ROOT / "audits" / "gpu_claims"
GPU_POOL = (0, 1)
GPU_SETTINGS = {
    "min_free_mib": 10_000,
    "max_utilization": 100,
    "poll_seconds": 30,
    "hold_seconds": 120,
}
SCHEMA_VERSION = 1
DISPATCH_DIR_NAME = "dispatch"
DISPATCH_LOCK_NAME = "single_dispatch.lock"
PREPARE_MANIFEST_NAME = "probe_manifest.json"
RESOURCE_REPORT_NAME = "resource_report.json"
PROBE_ENTRY_NAME = "probe_graphormer_resources.py"
STORAGE_WRAPPER_NAME = "run_with_storage.py"
PROBE_SCHEMA_VERSION = 2
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class DispatchError(RuntimeError):
    """A fail-closed request, admission, or child-execution error."""


class ClaimBusy(OSError):
    """A cooperating controller currently holds one physical GPU claim."""


@dataclass(frozen=True)
class GPUSettings:
    min_free_mib: int
    max_utilization: int
    poll_seconds: int
    hold_seconds: int


@dataclass(frozen=True)
class DispatchRequest:
    """Validated immutable bindings used during the complete dispatch."""

    request_path: Path
    request_sha256: str
    audit_root: Path
    source_root: Path
    source_commit: str
    storage_root: Path
    runtime_root: Path
    log_root: Path
    output_root: Path
    controller_root: Path
    dispatch_lock: Path
    gpu_claim_root: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: Mapping[str, Any]
    config_bindings: Mapping[str, tuple[Path, str]]
    input_bindings: Mapping[str, tuple[Path, str]]
    measure_argv: tuple[str, ...]

    @property
    def report_path(self) -> Path:
        return self.runtime_root / RESOURCE_REPORT_NAME


def sha256_file(path: str | Path) -> str:
    """Hash one existing regular file in bounded chunks."""

    path = Path(path)
    try:
        if not path.is_file():
            raise DispatchError(f"missing file binding: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except DispatchError:
        raise
    except (OSError, UnicodeError) as error:
        raise DispatchError(f"cannot hash file binding {path}: {error}") from error


def _proc_starttime(pid: int) -> str | None:
    """Read Linux starttime, distinguishing a missing process from PID reuse."""

    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, UnicodeError, ValueError):
        return None
    close = text.rfind(")")
    fields = text[close + 2 :].split() if close >= 0 else []
    return fields[19] if len(fields) > 19 and fields[19].isdigit() else None


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DispatchError(f"cannot read {name}: {path}: {error}") from error
    if not isinstance(value, dict):
        raise DispatchError(f"{name} must be a JSON object: {path}")
    return value


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    """Create a receipt exactly once; never overwrite another attempt's file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise DispatchError(f"receipt already exists: {path}") from error
    except (OSError, TypeError, ValueError) as error:
        raise DispatchError(f"cannot write receipt {path}: {error}") from error


def _write_json_replace(path: Path, payload: Mapping[str, Any]) -> None:
    """Update a receipt owned by this controller through an atomic replacement."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except (OSError, TypeError, ValueError) as error:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise DispatchError(f"cannot update receipt {path}: {error}") from error


def _resolve_path(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value or "$" in value or "<" in value or ">" in value:
        raise DispatchError(f"{name} must be a concrete absolute path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise DispatchError(f"{name} must be absolute: {value!r}")
    try:
        return path.resolve()
    except OSError as error:
        raise DispatchError(f"cannot resolve {name}: {value!r}: {error}") from error


def _sha_field(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise DispatchError(f"{name} must be a lowercase SHA-256")
    return value


def _record(value: Any, name: str) -> tuple[Path, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise DispatchError(f"{name} must contain exactly path and sha256")
    path = _resolve_path(value["path"], f"{name}.path")
    expected = _sha_field(value["sha256"], f"{name}.sha256")
    actual = sha256_file(path)
    if actual != expected:
        raise DispatchError(f"{name} changed: {path}")
    return path, actual


def _record_without_hash(value: Any, name: str) -> tuple[Path, str]:
    """Parse a receipt for a later live check without hashing it twice."""

    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise DispatchError(f"{name} must contain exactly path and sha256")
    path = _resolve_path(value["path"], f"{name}.path")
    return path, _sha_field(value["sha256"], f"{name}.sha256")


def _walk_file_records(value: Any, prefix: str = "manifest") -> Iterator[tuple[str, Path, str]]:
    """Yield nested path/SHA records from the prepared manifest."""

    if isinstance(value, Mapping):
        if "path" in value and "sha256" in value:
            path = _resolve_path(value["path"], f"{prefix}.path")
            yield prefix, path, _sha_field(value["sha256"], f"{prefix}.sha256")
            # ``_input_receipt`` may attach a sidecar record to the primary
            # file.  Keep walking extra fields so every immutable file in the
            # prepared manifest is checked, while avoiding path/SHA strings.
            for key, child in value.items():
                if key not in {"path", "sha256"}:
                    yield from _walk_file_records(child, f"{prefix}.{key}")
            return
        for key, child in value.items():
            yield from _walk_file_records(child, f"{prefix}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_file_records(child, f"{prefix}[{index}]")


def _verify_manifest_records(manifest: Mapping[str, Any]) -> None:
    for name, path, expected in _walk_file_records(manifest):
        actual = sha256_file(path)
        if actual != expected:
            raise DispatchError(f"prepared manifest binding changed: {name}: {path}")


def _external_path(path: Path, storage_root: Path, name: str) -> None:
    if path == Path(path.anchor) or path.is_relative_to(Path("/home")):
        raise DispatchError(f"{name} must be on external storage: {path}")
    if not path.is_relative_to(storage_root):
        raise DispatchError(f"{name} must be below storage_root {storage_root}: {path}")


def _private_directory(path: Path, *, create: bool = False) -> None:
    if create:
        try:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as error:
            raise DispatchError(f"cannot create private directory {path}: {error}") from error
    try:
        info = path.stat()
    except OSError as error:
        raise DispatchError(f"cannot inspect directory {path}: {error}") from error
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise DispatchError(f"directory is not private and owned: {path}")


def _git(source_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(["git", "-C", str(source_root), *args], check=True,
                                capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise DispatchError(f"git binding check failed in {source_root}: {error}") from error
    return result.stdout.strip()


def _source_fields(source: Mapping[str, Any]) -> tuple[Path, str]:
    raw_path = source.get("path", source.get("worktree"))
    path = _resolve_path(raw_path, "source.path")
    commit = source.get("commit")
    if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
        raise DispatchError("source.commit must be a lowercase 40-character git revision")
    return path, commit


def _verify_source(source: Mapping[str, Any]) -> tuple[Path, str]:
    path, commit = _source_fields(source)
    if path != SOURCE_ROOT.resolve():
        raise DispatchError(f"source path is not the fixed A33 worktree: {path}")
    if _git(path, "rev-parse", "HEAD") != commit:
        raise DispatchError("A33 source HEAD differs from request")
    if _git(path, "status", "--porcelain=v1", "--untracked-files=all"):
        raise DispatchError("A33 source worktree is dirty")
    for relative in (STORAGE_WRAPPER_NAME, PROBE_ENTRY_NAME):
        if not (path / relative).is_file():
            raise DispatchError(f"A33 source entry is missing: {relative}")
    return path, commit


def _binding_section(document: Mapping[str, Any], name: str, aliases: Sequence[str]) -> Mapping[str, Any]:
    found = [(alias, document[alias]) for alias in aliases if alias in document]
    if not found:
        raise DispatchError(f"request {name} are required")
    if len(found) > 1:
        raise DispatchError(f"request contains duplicate {name} sections")
    section = found[0][1]
    if not isinstance(section, Mapping) or not section:
        raise DispatchError(f"request {name} must be a nonempty mapping")
    return section


def _verify_bindings(section: Mapping[str, Any], name: str) -> dict[str, tuple[Path, str]]:
    result: dict[str, tuple[Path, str]] = {}
    for key, value in section.items():
        if not isinstance(key, str) or not key:
            raise DispatchError(f"{name} keys must be nonempty strings")
        result[key] = _record(value, f"{name}.{key}")
    return result


def _flag_value(argv: Sequence[str], flag: str) -> str:
    positions = [index for index, value in enumerate(argv) if value == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise DispatchError(f"measure_argv must contain one {flag} value")
    value = argv[positions[0] + 1]
    if not value:
        raise DispatchError(f"measure_argv {flag} value is empty")
    return value


def _canonical_argv_sha256(argv: Sequence[str]) -> str:
    encoded = json.dumps(list(argv), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verify_measure_argv(value: Any, source_root: Path, runtime_root: Path,
                         expected_hash: Any = None) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) < 2 or not all(isinstance(item, str) and item for item in value):
        raise DispatchError("measure_argv must be a nonempty string argv list")
    argv = tuple(value)
    if not Path(argv[0]).is_absolute():
        raise DispatchError("measure_argv[0] must be an absolute interpreter")
    if Path(argv[1]).expanduser().resolve() != source_root / PROBE_ENTRY_NAME:
        raise DispatchError("measure_argv must call the fixed probe entry point")
    if _flag_value(argv, "--mode") != "measure":
        raise DispatchError("measure_argv must use --mode measure")
    if _resolve_path(_flag_value(argv, "--runtime-root"), "measure_argv.runtime_root") != runtime_root:
        raise DispatchError("measure_argv runtime root differs from request")
    if _flag_value(argv, "--device") != "cuda:0":
        raise DispatchError("measure_argv must use logical cuda:0")
    if expected_hash is not None and _sha_field(expected_hash, "measure_argv_sha256") != _canonical_argv_sha256(argv):
        raise DispatchError("measure_argv SHA-256 differs from request")
    return argv


def _manifest_binding(document: Mapping[str, Any], runtime_root: Path) -> tuple[Path, str, Mapping[str, Any]]:
    raw = document.get("prepare_manifest", document.get("preflight"))
    if not isinstance(raw, Mapping):
        raise DispatchError("request prepare_manifest binding is required")
    manifest_path, manifest_sha = _record(raw, "prepare_manifest")
    expected_path = runtime_root / PREPARE_MANIFEST_NAME
    if manifest_path != expected_path:
        raise DispatchError(f"prepare manifest must be {expected_path}")
    manifest = _read_json(manifest_path, "prepared probe manifest")
    if (manifest.get("schema_version") != PROBE_SCHEMA_VERSION
            or manifest.get("state") != "prepared"):
        raise DispatchError("probe manifest is not a schema-v2 completed CPU preparation")
    if manifest.get("runtime_root") is not None:
        if _resolve_path(manifest["runtime_root"], "manifest.runtime_root") != runtime_root:
            raise DispatchError("probe manifest runtime root differs from request")
    for key in ("formal_result", "test_evaluated", "formal_checkpoint_reusable"):
        if manifest.get(key) is not False:
            raise DispatchError(f"probe manifest must mark {key} false")
    _verify_manifest_records(manifest)
    return manifest_path, manifest_sha, manifest


def _ensure_no_output(path: Path, name: str) -> None:
    if path.exists() or path.is_symlink():
        raise DispatchError(f"existing {name} is present: {path}")


def _controller_paths(audit_root: Path) -> tuple[Path, Path]:
    controller = audit_root / DISPATCH_DIR_NAME
    return controller, controller / DISPATCH_LOCK_NAME


def validate_request(request: Mapping[str, Any] | str | Path,
                     *, request_path: str | Path | None = None) -> DispatchRequest:
    """Validate all mutable bindings before any dispatch artifact is created."""

    if isinstance(request, (str, Path)):
        path = Path(request).expanduser().resolve()
        document = _read_json(path, "A33 launch request")
    else:
        document = dict(request)
        path = (Path(request_path).expanduser().resolve() if request_path is not None
                else Path("<in-memory-request>"))
    if document.get("schema_version") != SCHEMA_VERSION:
        raise DispatchError("unsupported A33 request schema")
    if not isinstance(document.get("source"), Mapping):
        raise DispatchError("request source binding is required")

    audit_root = _resolve_path(document.get("audit_root"), "audit_root")
    if audit_root != AUDIT_ROOT.resolve():
        raise DispatchError(f"audit_root is not the fixed A33 audit root: {audit_root}")
    storage_root = _resolve_path(document.get("storage_root"), "storage_root")
    if storage_root != STORAGE_ROOT.resolve():
        raise DispatchError(f"storage_root is not the fixed external root: {storage_root}")
    runtime_root = _resolve_path(document.get("runtime_root"), "runtime_root")
    _external_path(runtime_root, storage_root, "runtime_root")
    if not runtime_root.is_dir():
        raise DispatchError(f"prepared runtime root does not exist: {runtime_root}")
    log_root = _resolve_path(document.get("log_root"), "log_root")
    output_root = _resolve_path(document.get("output_root"), "output_root")
    for name, value in (("log_root", log_root), ("output_root", output_root)):
        _external_path(value, storage_root, name)
        _ensure_no_output(value, name)
    if log_root == output_root or log_root == runtime_root or output_root == runtime_root:
        raise DispatchError("runtime, log, and output roots must be distinct")

    controller_root, dispatch_lock = _controller_paths(audit_root)
    requested_controller = document.get("controller_root")
    if requested_controller is not None and _resolve_path(requested_controller, "controller_root") != controller_root:
        raise DispatchError("controller_root differs from the fixed A33 dispatch directory")
    requested_lock = document.get("dispatch_lock")
    if requested_lock is not None:
        lock_path = (_record_without_hash(requested_lock, "dispatch_lock")[0]
                     if isinstance(requested_lock, Mapping) else _resolve_path(requested_lock, "dispatch_lock"))
        if lock_path != dispatch_lock:
            raise DispatchError("dispatch_lock differs from the fixed A33 dispatch lock")
    _ensure_no_output(dispatch_lock, "single dispatch lock")

    requested_claim_root = document.get("gpu_claim_root", str(GPU_CLAIM_ROOT))
    gpu_claim_root = _resolve_path(requested_claim_root, "gpu_claim_root")
    if gpu_claim_root != GPU_CLAIM_ROOT.resolve():
        raise DispatchError("gpu_claim_root differs from the shared project GPU claim directory")
    _private_directory(gpu_claim_root)

    source_root, source_commit = _verify_source(document["source"])
    manifest_path, manifest_sha, manifest = _manifest_binding(document, runtime_root)
    config_section = _binding_section(document, "config_bindings", ("config_bindings", "configs"))
    input_section = _binding_section(document, "input_bindings", ("input_bindings", "inputs"))
    config_bindings = _verify_bindings(config_section, "config_bindings")
    input_bindings = _verify_bindings(input_section, "input_bindings")
    names = {name.lower() for name in config_bindings}
    if not any("graphormer" in name for name in names):
        raise DispatchError("config_bindings must include the Graphormer configuration")
    if not any("probe" in name or "param" in name for name in names):
        raise DispatchError("config_bindings must include the probe configuration")
    argv = _verify_measure_argv(document.get("measure_argv", document.get("measure_command")),
                                source_root, runtime_root, document.get("measure_argv_sha256"))
    _ensure_no_output(runtime_root / RESOURCE_REPORT_NAME, "existing resource report")
    if path.name != "<in-memory-request>" and not path.is_file():
        raise DispatchError(f"launch request does not exist: {path}")
    request_sha = sha256_file(path) if path.name != "<in-memory-request>" else "<in-memory-request>"
    return DispatchRequest(
        request_path=path,
        request_sha256=request_sha,
        audit_root=audit_root,
        source_root=source_root,
        source_commit=source_commit,
        storage_root=storage_root,
        runtime_root=runtime_root,
        log_root=log_root,
        output_root=output_root,
        controller_root=controller_root,
        dispatch_lock=dispatch_lock,
        gpu_claim_root=gpu_claim_root,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        manifest=manifest,
        config_bindings=config_bindings,
        input_bindings=input_bindings,
        measure_argv=argv,
    )


def _verify_live_bindings(binding: DispatchRequest, document: Mapping[str, Any], *, allow_report: bool = False) -> None:
    """Recheck all request-owned inputs immediately before/after child execution."""

    if binding.request_path.name != "<in-memory-request>":
        if sha256_file(binding.request_path) != binding.request_sha256:
            raise DispatchError("A33 launch request changed during dispatch")
    _verify_source(document["source"])
    for name, (path, expected) in (*binding.config_bindings.items(), *binding.input_bindings.items()):
        if sha256_file(path) != expected:
            raise DispatchError(f"A33 bound input changed during dispatch: {name}: {path}")
    manifest_sha = sha256_file(binding.manifest_path)
    if manifest_sha != binding.manifest_sha256:
        raise DispatchError("A33 prepare manifest changed during dispatch")
    current_manifest = _read_json(binding.manifest_path, "prepared probe manifest")
    if (current_manifest.get("schema_version") != PROBE_SCHEMA_VERSION
            or current_manifest.get("state") != "prepared"):
        raise DispatchError("A33 prepare manifest is no longer a schema-v2 prepared manifest")
    for key in ("formal_result", "test_evaluated", "formal_checkpoint_reusable"):
        if current_manifest.get(key) is not False:
            raise DispatchError(f"A33 prepare manifest must mark {key} false")
    _verify_manifest_records(current_manifest)
    if not allow_report and binding.report_path.exists():
        raise DispatchError(f"resource report appeared before measure completion: {binding.report_path}")


class GPUClaim:
    """Persistent per-physical-GPU flock shared with existing project runners."""

    def __init__(self, fd: int, path: Path, index: int) -> None:
        self.fd = fd
        self.path = path
        self.index = index
        self.closed = False
        self.released = False
        self.detached = False

    @staticmethod
    def _check_root(root: Path) -> None:
        _private_directory(root, create=True)

    @classmethod
    def try_acquire(cls, root: Path, index: int, owner: Mapping[str, Any]) -> "GPUClaim":
        if index not in GPU_POOL:
            raise DispatchError(f"GPU index is outside the fixed A33 pool: {index}")
        root = root.resolve()
        cls._check_root(root)
        path = root / f"gpu{index}.lock"
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except OSError as error:
            raise DispatchError(f"cannot open GPU claim {path}: {error}") from error
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077):
                raise DispatchError(f"unsafe GPU claim file: {path}")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(fd)
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise ClaimBusy from error
            raise DispatchError(f"cannot claim GPU {index}: {error}") from error
        except BaseException:
            os.close(fd)
            raise
        claim = cls(fd, path, index)
        try:
            claim.write({**dict(owner), "state": "claimed", "gpu_index": index})
        except BaseException:
            claim.release()
            raise
        return claim

    @classmethod
    def is_busy(cls, root: Path, index: int) -> bool:
        path = root.resolve() / f"gpu{index}.lock"
        if not path.exists():
            return False
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        except FileNotFoundError:
            return False
        except OSError as error:
            raise DispatchError(f"cannot inspect GPU claim {path}: {error}") from error
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno in (errno.EACCES, errno.EAGAIN):
                    return True
                raise DispatchError(f"cannot inspect GPU claim {path}: {error}") from error
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        finally:
            os.close(fd)

    def write(self, payload: Mapping[str, Any]) -> None:
        if self.closed:
            raise DispatchError(f"GPU claim is already released: {self.path}")
        encoded = (json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
        os.lseek(self.fd, 0, os.SEEK_SET)
        os.ftruncate(self.fd, 0)
        os.write(self.fd, encoded)
        os.fsync(self.fd)

    def release(self, payload: Mapping[str, Any] | None = None) -> None:
        if self.closed:
            return
        try:
            self.write(payload or {"state": "released", "gpu_index": self.index, "pid": os.getpid()})
        finally:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.closed = True
                self.released = True

    def detach_controller_copy(self) -> None:
        """Close only this process's fd and leave the child-held flock intact."""

        if self.closed:
            return
        os.close(self.fd)
        self.closed = True
        self.detached = True


class DispatchLock:
    """Exclusive persistent single-dispatch receipt; the path is never unlinked."""

    def __init__(self, fd: int, path: Path) -> None:
        self.fd = fd
        self.path = path
        self.closed = False

    @classmethod
    def create(cls, path: Path, payload: Mapping[str, Any]) -> "DispatchLock":
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            info = path.parent.stat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077):
                raise DispatchError(f"dispatch directory is not private and owned: {path.parent}")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except FileExistsError as error:
            raise DispatchError(f"single dispatch lock already exists: {path}") from error
        except DispatchError:
            raise
        except OSError as error:
            raise DispatchError(f"cannot create single dispatch lock {path}: {error}") from error
        lock = cls(fd, path)
        try:
            lock.write(payload)
        except BaseException:
            # Deliberately retain the newly created lock, even if recording fails.
            try:
                os.close(fd)
            finally:
                lock.closed = True
            raise
        return lock

    def write(self, payload: Mapping[str, Any]) -> None:
        if self.closed:
            raise DispatchError(f"dispatch lock is closed: {self.path}")
        encoded = (json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
        os.lseek(self.fd, 0, os.SEEK_SET)
        os.ftruncate(self.fd, 0)
        os.write(self.fd, encoded)
        os.fsync(self.fd)

    def close(self) -> None:
        if self.closed:
            return
        os.close(self.fd)
        self.closed = True


def _normalise_pinned(value: Mapping[Any, Any]) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise DispatchError("GPU inventory did not return a mapping")
    result = {str(key): str(item) for key, item in value.items()}
    expected = {str(index) for index in GPU_POOL}
    if set(result) != expected or len(set(result.values())) != len(expected):
        raise DispatchError("GPU UUID mapping is not exactly physical GPUs 0 and 1")
    return result


def _normalise_state(state: Mapping[str, Any], pinned: Mapping[str, str]) -> dict[str, Any]:
    try:
        index = int(state["index"])
        uuid = str(state["uuid"])
    except (KeyError, TypeError, ValueError) as error:
        raise DispatchError("GPU admission returned an invalid state") from error
    if index not in GPU_POOL or uuid != pinned.get(str(index)):
        raise DispatchError("GPU admission selected an unexpected physical GPU or UUID")
    if state.get("memory_free_mib", -1) < GPU_SETTINGS["min_free_mib"]:
        raise DispatchError("selected GPU no longer satisfies the memory admission")
    if state.get("utilization_gpu_pct", 101) > GPU_SETTINGS["max_utilization"]:
        raise DispatchError("selected GPU no longer satisfies the utilization admission")
    return dict(state)


def _wrapper_command(binding: DispatchRequest) -> list[str]:
    return [
        binding.measure_argv[0],
        str(binding.source_root / STORAGE_WRAPPER_NAME),
        "--storage-root", str(binding.storage_root),
        "--runtime-root", str(binding.runtime_root),
        "--",
        *binding.measure_argv,
    ]


def _child_environment(binding: DispatchRequest, uuid: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": uuid,
        "SPECEMBEDDING_REQUIRE_CUDA": "1",
        "SPECEMBEDDING_EXPECTED_CUDA_DEVICE": "cuda:0",
        "SPECEMBEDDING_EXPECTED_CUDA_UUID": uuid,
        "PYTHONPATH": str(binding.source_root),
        # Imports are from the fixed source worktree.  Bytecode written there
        # during the child would make an otherwise clean binding dirty before
        # the terminal receipt is checked.
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return environment


def _report_check(binding: DispatchRequest) -> dict[str, Any]:
    """Verify the probe terminal receipt without deciding any cost threshold."""

    if sha256_file(binding.manifest_path) != binding.manifest_sha256:
        raise DispatchError("prepare manifest changed before resource report verification")
    if not binding.report_path.is_file():
        raise DispatchError(f"missing resource report: {binding.report_path}")
    report = _read_json(binding.report_path, "resource report")
    if report.get("state") != "complete":
        raise DispatchError(f"resource report state is not complete: {report.get('state')!r}")
    if report.get("manifest_sha256") != binding.manifest_sha256:
        raise DispatchError("resource report does not bind the prepared manifest SHA-256")
    return report


def _owner(binding: DispatchRequest) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "request_sha256": binding.request_sha256,
        "source_commit": binding.source_commit,
        "manifest_sha256": binding.manifest_sha256,
        "dispatcher_pid": os.getpid(),
        "dispatcher_starttime": _proc_starttime(os.getpid()),
    }


def dispatch(
    request_path: str | Path,
    *,
    pin_pool_fn: Callable[[Sequence[int]], Mapping[Any, Any]] | None = None,
    wait_for_any_gpu_fn: Callable[..., Mapping[str, Any]] | None = None,
    snapshot_fn: Callable[..., tuple[Mapping[str, Any], str]] | None = None,
    popen_factory: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> int:
    """Admit and run one measure child in the foreground.

    The function has no timeout and no retry path after ``Popen`` starts.  A
    retry caused by a competing GPU claim or a failed final admission query is
    still part of resource admission; child OOM/failure is terminal.
    """

    path = Path(request_path).expanduser().resolve()
    document = _read_json(path, "A33 launch request")
    binding = validate_request(document, request_path=path)
    pin_pool_fn = pin_pool if pin_pool_fn is None else pin_pool_fn
    wait_for_any_gpu_fn = wait_for_any_gpu if wait_for_any_gpu_fn is None else wait_for_any_gpu_fn
    snapshot_fn = gpu_snapshot if snapshot_fn is None else snapshot_fn
    popen_factory = subprocess.Popen if popen_factory is None else popen_factory
    sleep_fn = time.sleep if sleep_fn is None else sleep_fn
    settings = GPUSettings(**GPU_SETTINGS)
    started_at = time.time()
    lock = DispatchLock.create(binding.dispatch_lock, {
        **_owner(binding), "state": "claimed", "request": str(path),
        "created_at": started_at,
    })
    claim: GPUClaim | None = None
    process: Any = None
    selected: dict[str, Any] | None = None
    child_exit: int | None = None
    measure_starttime: str | None = None
    child_confirmed_exited = False
    claim_detached = False
    result_code = 1
    terminal_state = "dispatch_failed"
    error_text: str | None = None
    report: dict[str, Any] | None = None
    wrapper = _wrapper_command(binding)
    stdout_path = binding.log_root / "measure.stdout.log"
    stderr_path = binding.log_root / "measure.stderr.log"
    start_path = binding.output_root / "start.json"
    exit_path = binding.output_root / "exit.json"
    start_record: dict[str, Any] = {
        **_owner(binding),
        "state": "waiting_for_gpu",
        "request": str(path),
        "measure_argv": list(binding.measure_argv),
        "wrapper_argv": wrapper,
        "cwd": str(binding.source_root),
        "gpu_pool": list(GPU_POOL),
        "gpu_settings": GPU_SETTINGS,
        "gpu_index": None,
        "gpu_uuid": None,
        "measure_pid": None,
        "measure_starttime": None,
        "started_at": started_at,
    }
    try:
        # The controller owns these directories from this point.  Their
        # nonexistence was checked before the permanent dispatch lock was made.
        binding.log_root.mkdir(mode=0o700, parents=True, exist_ok=False)
        binding.output_root.mkdir(mode=0o700, parents=True, exist_ok=False)
        _write_json_new(start_path, start_record)
        lock.write({**_owner(binding), "state": "waiting_for_gpu", "request": str(path)})

        pinned = _normalise_pinned(pin_pool_fn(GPU_POOL))

        def live_check() -> None:
            _verify_live_bindings(binding, document)

        def guarded_snapshot(device: str, **kwargs: Any):
            match = re.fullmatch(r"cuda:(\d+)", str(device))
            if match is None:
                raise DispatchError(f"invalid physical GPU device during admission: {device}")
            index = int(match.group(1))
            if index not in GPU_POOL or GPUClaim.is_busy(binding.gpu_claim_root, index):
                raise OSError(f"shared GPU claim is held for physical GPU {index}")
            state, table = snapshot_fn(device, **kwargs)
            if state.get("index") != index or state.get("uuid") != pinned[str(index)]:
                raise DispatchError(f"physical GPU {index} identity changed during admission")
            return state, table

        while True:
            live_check()
            selected = dict(wait_for_any_gpu_fn(
                list(GPU_POOL), settings, pinned, snapshot=guarded_snapshot, before_select=live_check,
            ))
            selected = _normalise_state(selected, pinned)
            index = int(selected["index"])
            try:
                claim = GPUClaim.try_acquire(binding.gpu_claim_root, index, _owner(binding))
            except ClaimBusy:
                # This is admission contention.  The child has not started, so
                # waiting again is safe and does not retry a probe measurement.
                sleep_fn(float(settings.poll_seconds))
                continue
            try:
                live_check()
                final, _ = snapshot_fn(f"cuda:{index}", timeout=10, include_table=False)
                # A card can lose headroom between the pool's final sample and
                # the claim.  Release it and continue admission; an identity
                # change remains fail-closed and is terminal.
                if final.get("index") != index or final.get("uuid") != pinned[str(index)]:
                    raise DispatchError(f"physical GPU {index} identity changed during final check")
                if (final.get("memory_free_mib", -1) < settings.min_free_mib
                        or final.get("utilization_gpu_pct", 101) > settings.max_utilization):
                    claim.release({**_owner(binding), "state": "released_after_finalcheck_headroom",
                                   "gpu_index": index, "gpu_uuid": pinned[str(index)]})
                    claim = None
                    sleep_fn(float(settings.poll_seconds))
                    continue
                final = _normalise_state(final, pinned)
            except (OSError, subprocess.SubprocessError) as admission_error:
                claim.release({**_owner(binding), "state": "released_after_finalcheck_failure",
                                "gpu_index": index, "error": repr(admission_error)})
                claim = None
                sleep_fn(float(settings.poll_seconds))
                continue
            except BaseException:
                claim.release({**_owner(binding), "state": "released_after_finalcheck_failure",
                                "gpu_index": index})
                claim = None
                raise
            selected = final
            break

        assert claim is not None and selected is not None
        lock.write({**_owner(binding), "state": "gpu_claimed", "gpu_index": selected["index"],
                    "gpu_uuid": selected["uuid"]})
        start_record.update({
            "state": "starting",
            "gpu_index": selected["index"],
            "gpu_uuid": selected["uuid"],
            "admitted_at": time.time(),
        })
        _write_json_replace(start_path, start_record)
        environment = _child_environment(binding, str(selected["uuid"]))
        claim.write({**_owner(binding), "state": "claimed", "gpu_index": selected["index"],
                     "gpu_uuid": selected["uuid"], "measure_pid": None})
        try:
            stdout_handle = stdout_path.open("x", encoding="utf-8")
        except OSError as error:
            raise DispatchError(f"cannot create measure logs: {error}") from error
        try:
            stderr_handle = stderr_path.open("x", encoding="utf-8")
        except OSError as error:
            stdout_handle.close()
            raise DispatchError(f"cannot create measure logs: {error}") from error
        with stdout_handle, stderr_handle:
            process = popen_factory(
                wrapper, cwd=str(binding.source_root), env=environment,
                stdout=stdout_handle, stderr=stderr_handle, text=True, shell=False,
                # The wrapper immediately execs the fixed measure command.
                # Keeping the claim fd inheritable makes an unexpected
                # controller exit fail closed: the child still owns the flock.
                close_fds=True,
                pass_fds=(claim.fd,),
            )
            pid = int(process.pid)
            measure_starttime = _proc_starttime(pid)
            claim.write({**_owner(binding), "state": "claimed", "gpu_index": selected["index"],
                         "gpu_uuid": selected["uuid"], "measure_pid": pid,
                         "measure_starttime": measure_starttime})
            start_record.update({"state": "started", "measure_pid": pid,
                                 "measure_starttime": measure_starttime, "started_at": time.time()})
            _write_json_replace(start_path, start_record)
            lock.write({**_owner(binding), "state": "running", "gpu_index": selected["index"],
                        "gpu_uuid": selected["uuid"], "measure_pid": pid,
                        "measure_starttime": measure_starttime})
            raw_child_exit = process.wait()
            child_confirmed_exited = True
            child_exit = int(raw_child_exit)

        # The child has terminated.  Check immutable bindings and the report
        # before releasing the claim; the report itself is never rewritten.
        _verify_live_bindings(binding, document, allow_report=True)
        if child_exit != 0:
            terminal_state = "measure_failed"
            result_code = child_exit if child_exit > 0 else 1
            error_text = f"measure child exited with code {child_exit}"
        else:
            try:
                report = _report_check(binding)
            except DispatchError as report_error:
                terminal_state = "resource_report_failed"
                result_code = 3
                error_text = str(report_error)
            else:
                terminal_state = "completed"
                result_code = 0
    except BaseException as error:
        if isinstance(error, DispatchError):
            error_text = str(error)
        else:
            error_text = f"{type(error).__name__}: {error}"
        if process is not None and not child_confirmed_exited:
            # Never terminate or restart an unobserved child.  ``poll`` is a
            # nonblocking observation: a real exit code permits normal claim
            # release, while None/exception means only the child can release
            # the inherited flock when it eventually exits.
            observed_exit: Any = None
            try:
                observed_exit = process.poll()
            except BaseException:
                observed_exit = None
            if observed_exit is not None:
                try:
                    child_exit = int(observed_exit)
                    child_confirmed_exited = True
                except (TypeError, ValueError):
                    child_exit = None
            if child_confirmed_exited:
                terminal_state = "supervision_failed_child_exited"
            else:
                terminal_state = "supervision_failed_child_unknown"
                if claim is not None:
                    try:
                        claim.detach_controller_copy()
                    finally:
                        # Even if close(2) reports an unusual error, do not
                        # fall through to release(): an inherited child fd is
                        # the only safe owner of an unknown live process.
                        claim = None
                        claim_detached = True
            result_code = 1
        elif terminal_state == "dispatch_failed":
            terminal_state = "dispatch_failed"
            result_code = 2
    finally:
        if claim is not None:
            try:
                claim.release({
                    **_owner(binding), "state": "released", "gpu_index": selected.get("index") if selected else None,
                    "gpu_uuid": selected.get("uuid") if selected else None,
                    "measure_pid": getattr(process, "pid", None),
                    "measure_starttime": measure_starttime,
                    "child_exit_code": child_exit,
                })
            except BaseException as release_error:
                if error_text is None:
                    error_text = f"GPU claim release failed: {release_error}"
                terminal_state = "claim_release_failed"
                result_code = 1
        exit_record = {
            **_owner(binding),
            "state": terminal_state,
            "request": str(path),
            "gpu_index": selected.get("index") if selected else None,
            "gpu_uuid": selected.get("uuid") if selected else None,
            "measure_pid": getattr(process, "pid", None),
            "measure_starttime": measure_starttime,
            "child_exit_code": child_exit,
            "claim_state": "inherited_child_fd" if claim_detached else (
                "released" if claim is not None or child_confirmed_exited else "not_acquired"
            ),
            "claim_released": not claim_detached and (claim is None or child_confirmed_exited),
            "exit_code": result_code,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "resource_report": str(binding.report_path),
            "resource_report_state": None if report is None else report.get("state"),
            "manifest_sha256": binding.manifest_sha256,
            "finished_at": time.time(),
        }
        if error_text is not None:
            exit_record["error"] = error_text
        try:
            if binding.output_root.is_dir():
                if exit_path.exists():
                    _write_json_replace(exit_path, exit_record)
                else:
                    _write_json_new(exit_path, exit_record)
                if terminal_state == "completed" and result_code == 0:
                    _write_json_new(binding.output_root / "completed.json", {
                        **exit_record, "state": "completed", "resource_report_verified": True,
                    })
        except BaseException as receipt_error:
            # Preserve the exit failure in the persistent lock when receipts
            # cannot be written.  A receipt failure can never become success.
            result_code = 1
            terminal_state = "receipt_write_failed"
            try:
                lock.write({**_owner(binding), "state": terminal_state, "error": repr(receipt_error)})
            except BaseException:
                pass
        try:
            lock.write({
                **_owner(binding), "state": terminal_state,
                "gpu_index": selected.get("index") if selected else None,
                "gpu_uuid": selected.get("uuid") if selected else None,
                "measure_pid": getattr(process, "pid", None),
                "child_exit_code": child_exit,
                "exit_code": result_code,
                "finished_at": time.time(),
            })
        finally:
            lock.close()
    return result_code


__all__ = [
    "AUDIT_ROOT", "DispatchError", "DispatchLock", "DispatchRequest", "GPUClaim", "GPUSettings",
    "GPU_CLAIM_ROOT", "GPU_POOL", "GPU_SETTINGS", "SOURCE_ROOT", "STORAGE_ROOT",
    "dispatch", "sha256_file", "validate_request",
]
