"""Serial, selection-frozen orchestration for grouped retrieval predictions.

This module only validates an immutable JSON plan and launches the fixed
``grouped_retrieval_evaluation.py`` command with explicit arguments.  It does
not import the predictor or any model/data implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from SpecEmbedding.utils.gpu import gpu_snapshot
from SpecEmbedding.utils.gpu_pool import pin_pool, pool_environment, wait_for_any_gpu
from SpecEmbedding.utils.storage import storage_environment
from SpecEmbedding.utils.train_candidate_refresh_runner import (
    BlockGuard,
    GuardedGPUUnavailable,
    _proc_identity,
    guard_status,
    parse_block_guards,
)

EXPECTED_PREDICTOR_COMMIT = "a6ada3dffb815feedc393fc90d5f74bdbef64511"
SCHEMA_VERSION = 1
CANDIDATE_TYPES = ("mass", "formula")
MODEL_TYPES = ("gine", "fingerprint", "gine_fingerprint")
MODEL_REQUIRED_CACHES = {
    "gine": ("graph",),
    "fingerprint": ("fingerprint",),
    "gine_fingerprint": ("graph", "fingerprint"),
}
GPU_POOL = (0, 1)
GPU_SETTINGS = {
    "min_free_mib": 10_000,
    "max_utilization": 100,
    "poll_seconds": 30,
    "hold_seconds": 120,
}
# Linux's AF_UNIX pathname field is 108 bytes including its trailing NUL.
# Python 3.12's spawn/resource-sharing listener uses eight-character random
# names for both tempfile components, making the visible suffix exactly 32
# bytes: ``/pymp-XXXXXXXX/listener-XXXXXXXX``.  Keep the usable pathname
# budget at 107 bytes so a stage fails before a worker can hang in bind().
AF_UNIX_PATH_MAX_BYTES = 107
MP_SOCKET_PATH_SUFFIX = "/pymp-XXXXXXXX/listener-XXXXXXXX"
MP_SOCKET_PATH_SUFFIX_BYTES = len(MP_SOCKET_PATH_SUFFIX.encode("ascii"))
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SHA40 = re.compile(r"^[0-9a-f]{40}$")


class BatchError(RuntimeError):
    """A fail-closed plan, admission, or child execution error."""


@dataclass(frozen=True)
class GPUSettings:
    min_free_mib: int
    max_utilization: int
    poll_seconds: int
    hold_seconds: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BatchError(message)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(value: Any, name: str) -> Path:
    _require(isinstance(value, (str, Path)) and str(value), f"{name} must be a non-empty path")
    path = Path(value).expanduser()
    _require(path.is_absolute(), f"{name} must be absolute")
    return path.resolve()


def _sha(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _SHA256.fullmatch(value) is not None,
             f"{name} must be a lowercase SHA-256")
    return value


def _commit(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _SHA40.fullmatch(value) is not None,
             f"{name} must be a lowercase commit SHA")
    return value


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BatchError(f"Cannot read {name}: {path}") from error
    _require(isinstance(value, dict), f"{name} must contain a JSON object")
    return value


def _record(value: Any, name: str) -> dict[str, Any]:
    _require(isinstance(value, Mapping) and set(value) == {"path", "sha256"},
             f"{name} must contain exactly path and sha256")
    path = _resolve(value["path"], f"{name}.path")
    digest = _sha(value["sha256"], f"{name}.sha256")
    _require(path.is_file(), f"{name} is missing: {path}")
    _require(sha256_file(path) == digest, f"{name} changed: {path}")
    return {"path": str(path), "sha256": digest}


def _inside(path: Path, root: Path, name: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise BatchError(f"{name} escapes its bound directory: {path}") from error


def _directory_files(value: Any, name: str, root: Path, required: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    _require(isinstance(value, Mapping) and set(value) == set(required),
             f"{name} must bind exactly {required}")
    result = {}
    for key in required:
        record = _record(value[key], f"{name}.{key}")
        path = Path(record["path"])
        _inside(path, root, f"{name}.{key}")
        result[key] = record
    return result


def _cache_binding(value: Any, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    _require(isinstance(value, Mapping) and set(value) == {"path", "files"},
             f"{name} must contain path and files")
    root = _resolve(value["path"], f"{name}.path")
    _require(root.is_dir(), f"{name} directory is missing: {root}")
    files = _directory_files(value["files"], f"{name}.files", root, ("manifest", "audit"))
    return {"path": str(root), "files": files}


def _validate_source(source: Any) -> dict[str, Any]:
    _require(isinstance(source, Mapping)
             and set(source) == {"root", "commit", "entry", "entry_sha256", "params"},
             "predictor must bind root, commit, entry, entry_sha256 and params")
    root = _resolve(source["root"], "predictor.root")
    entry = _resolve(source["entry"], "predictor.entry")
    _inside(entry, root, "predictor.entry")
    _require(entry.name == "grouped_retrieval_evaluation.py",
             "predictor.entry must be grouped_retrieval_evaluation.py")
    _require(entry.is_file(), f"predictor.entry is missing: {entry}")
    commit = _commit(source["commit"], "predictor.commit")
    _require(commit == EXPECTED_PREDICTOR_COMMIT,
             f"predictor.commit differs from fixed source: {commit}")
    entry_sha = _sha(source["entry_sha256"], "predictor.entry_sha256")
    _require(sha256_file(entry) == entry_sha, f"predictor.entry changed: {entry}")
    params = _record(source["params"], "predictor.params")
    return {"root": str(root), "commit": commit, "entry": str(entry),
            "entry_sha256": entry_sha, "params": params}


def _validate_inputs(value: Any) -> dict[str, Any]:
    _require(isinstance(value, Mapping) and set(value) == set(CANDIDATE_TYPES),
             "inputs must bind exactly mass and formula")
    result = {}
    for candidate_type in CANDIDATE_TYPES:
        item = value[candidate_type]
        _require(isinstance(item, Mapping) and set(item) == {"input_dir", "input_files", "caches"},
                 f"inputs.{candidate_type} has an invalid schema")
        input_dir = _resolve(item["input_dir"], f"inputs.{candidate_type}.input_dir")
        _require(input_dir.is_dir(), f"inputs.{candidate_type}.input_dir is missing: {input_dir}")
        input_files = _directory_files(item["input_files"], f"inputs.{candidate_type}.input_files",
                                       input_dir, ("index", "receipt"))
        _require(Path(input_files["index"]["path"]) == (input_dir / "index.pt").resolve(),
                 f"inputs.{candidate_type}.input_files.index must be input_dir/index.pt")
        _require(Path(input_files["receipt"]["path"]) == (input_dir / "receipt.json").resolve(),
                 f"inputs.{candidate_type}.input_files.receipt must be input_dir/receipt.json")
        caches = item["caches"]
        _require(isinstance(caches, Mapping) and set(caches) == {"graph", "fingerprint"},
                 f"inputs.{candidate_type}.caches has an invalid schema")
        result[candidate_type] = {
            "input_dir": str(input_dir), "input_files": input_files,
            "caches": {kind: _cache_binding(caches[kind], f"inputs.{candidate_type}.caches.{kind}")
                       for kind in ("graph", "fingerprint")},
        }
    return result


def _validate_models(value: Any) -> tuple[list[dict[str, Any]], set[str]]:
    _require(isinstance(value, list) and value, "models must be a non-empty list")
    rows = []
    ids = set()
    for raw in value:
        _require(isinstance(raw, Mapping)
                 and set(raw) == {"id", "model_type", "checkpoint", "selection", "selection_model_config"},
                 "each model must bind id, model_type, checkpoint, selection and selection_model_config")
        model_id = raw["id"]
        _require(isinstance(model_id, str) and _ID.fullmatch(model_id) is not None,
                 "model id is invalid")
        model_type = raw["model_type"]
        _require(model_type in MODEL_TYPES, f"model {model_id} has an unsupported model_type")
        model_config = raw["selection_model_config"]
        declared_type = model_config.get("type") if isinstance(model_config, Mapping) else None
        _require(isinstance(model_config, Mapping)
                 and (declared_type == model_type or (model_type == "gine" and declared_type is None)),
                 f"model {model_id} selection_model_config does not bind model_type")
        _require(model_id not in ids, f"duplicate model id: {model_id}")
        ids.add(model_id)
        checkpoint = _record(raw["checkpoint"], f"model {model_id} checkpoint")
        selection = _record(raw["selection"], f"model {model_id} selection")
        expected_selection = Path(checkpoint["path"]).parent / "alignment_selection.json"
        _require(Path(selection["path"]) == expected_selection.resolve(),
                 f"model {model_id} selection is not adjacent to its checkpoint")
        selection_payload = _read_json(Path(selection["path"]), f"model {model_id} selection")
        _require(selection_payload.get("model_config") == model_config,
                 f"model {model_id} selection model_config differs from the plan")
        rows.append({"id": model_id, "model_type": model_type, "checkpoint": checkpoint,
                     "selection": selection, "selection_model_config": dict(model_config)})
    return rows, ids


def _validate_comparisons(value: Any, ids: set[str]) -> list[dict[str, str]]:
    _require(isinstance(value, list), "comparisons must be a list")
    result = []
    seen = set()
    for raw in value:
        _require(isinstance(raw, Mapping) and set(raw) == {"candidate_model_id", "parent_model_id"},
                 "comparison must bind candidate_model_id and parent_model_id")
        candidate = raw["candidate_model_id"]
        parent = raw["parent_model_id"]
        _require(candidate in ids and parent in ids and candidate != parent,
                 "comparison model ids must be distinct members of models")
        _require(candidate not in seen, f"duplicate comparison candidate: {candidate}")
        seen.add(candidate)
        result.append({"candidate_model_id": candidate, "parent_model_id": parent})
    return result


def _validate_plan_document(document: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "schema_version", "kind", "predictor", "selection_freeze", "manifest", "inputs",
        "models", "comparisons", "storage", "output_root", "gpu_pool", "guards", "admission",
    }
    _require(set(document) == expected, "grouped retrieval plan has an unexpected schema")
    _require(document["schema_version"] == SCHEMA_VERSION
             and document["kind"] == "grouped_retrieval_batch_plan", "unsupported plan schema")
    source = _validate_source(document["predictor"])
    freeze = _record(document["selection_freeze"], "selection_freeze")
    manifest = _record(document["manifest"], "manifest")
    inputs = _validate_inputs(document["inputs"])
    models, ids = _validate_models(document["models"])
    for model in models:
        for candidate_type in CANDIDATE_TYPES:
            for cache_kind in MODEL_REQUIRED_CACHES[model["model_type"]]:
                _require(inputs[candidate_type]["caches"][cache_kind] is not None,
                         f"model {model['id']} requires {cache_kind} cache for {candidate_type}")
    comparisons = _validate_comparisons(document["comparisons"], ids)

    storage = document["storage"]
    _require(isinstance(storage, Mapping) and set(storage) == {"storage_root", "runtime_root"},
             "storage must bind storage_root and runtime_root")
    storage_root = _resolve(storage["storage_root"], "storage.storage_root")
    runtime_root = _resolve(storage["runtime_root"], "storage.runtime_root")
    _require(storage_root.is_dir(), f"storage root is missing: {storage_root}")
    _inside(runtime_root, storage_root, "storage.runtime_root")
    _require(runtime_root != storage_root, "storage.runtime_root must be dedicated")
    output_root = _resolve(document["output_root"], "output_root")
    _inside(output_root, storage_root, "output_root")
    _require(output_root != runtime_root and not output_root.is_relative_to(runtime_root)
             and not runtime_root.is_relative_to(output_root),
             "output_root must be separate from runtime_root")
    home = Path.home().resolve()
    _require(not output_root.is_relative_to(home) and not runtime_root.is_relative_to(home),
             "output and runtime roots must be outside the home directory")
    gpu_pool = document["gpu_pool"]
    _require(gpu_pool == list(GPU_POOL), "gpu_pool must be [0, 1] in priority order")
    try:
        guards = parse_block_guards(document["guards"], GPU_POOL)
    except (TypeError, ValueError) as error:
        raise BatchError(f"invalid explicit GPU guard list: {error}") from error
    admission = document["admission"]
    _require(admission == GPU_SETTINGS, "admission settings differ from the fixed 10000/100/30/120 protocol")
    _recorded = {
        "schema_version": SCHEMA_VERSION, "kind": document["kind"], "predictor": source,
        "selection_freeze": freeze, "manifest": manifest, "inputs": inputs, "models": models,
        "comparisons": comparisons, "storage": {"storage_root": str(storage_root), "runtime_root": str(runtime_root)},
        "output_root": str(output_root), "gpu_pool": list(GPU_POOL),
        "guards": [asdict(guard) for guard in guards], "admission": dict(GPU_SETTINGS),
    }
    return _recorded


def _git_source_state(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                                cwd=root, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise BatchError(f"Cannot inspect predictor source: {root}") from error
    _require(commit == EXPECTED_PREDICTOR_COMMIT, f"predictor source HEAD differs: {commit}")
    _require(not status.strip(), f"predictor source worktree is dirty: {root}")
    return {"path": str(root), "commit": commit, "clean": True}


def _verify_record(record: Mapping[str, Any], name: str) -> None:
    path = Path(record["path"])
    _require(path.is_file() and sha256_file(path) == record["sha256"], f"{name} changed: {path}")


def _verify_bindings(plan: Mapping[str, Any]) -> dict[str, Any]:
    source = plan["predictor"]
    root = Path(source["root"])
    source_state = _git_source_state(root)
    entry = Path(source["entry"])
    _require(sha256_file(entry) == source["entry_sha256"], f"predictor entry changed: {entry}")
    _verify_record(source["params"], "predictor params")
    _verify_record(plan["selection_freeze"], "selection freeze")
    _verify_record(plan["manifest"], "manifest")
    for model in plan["models"]:
        _verify_record(model["checkpoint"], f"model {model['id']} checkpoint")
        _verify_record(model["selection"], f"model {model['id']} selection")
    for candidate_type in CANDIDATE_TYPES:
        item = plan["inputs"][candidate_type]
        for name, record in item["input_files"].items():
            _verify_record(record, f"{candidate_type} input {name}")
        for cache_kind, cache in item["caches"].items():
            if cache is None:
                continue
            for name, record in cache["files"].items():
                _verify_record(record, f"{candidate_type} {cache_kind} cache {name}")
    return source_state


def _canonical_plan_hash(path: Path) -> str:
    try:
        return sha256_file(path)
    except OSError as error:
        raise BatchError(f"Cannot fingerprint plan: {path}") from error


def load_batch_plan(path: str | Path) -> dict[str, Any]:
    path = _resolve(path, "plan")
    _require(path.is_file(), f"plan does not exist: {path}")
    initial_sha = _canonical_plan_hash(path)
    document = _read_json(path, "plan")
    plan = _validate_plan_document(document)
    source_state = _verify_bindings(plan)
    final_sha = _canonical_plan_hash(path)
    _require(final_sha == initial_sha, f"plan changed during load: {path}")
    return {"path": str(path), "sha256": final_sha, "document": plan,
            "source_state": source_state}


def verify_plan_unchanged(binding: Mapping[str, Any]) -> None:
    path = Path(binding["path"])
    _require(_canonical_plan_hash(path) == binding["sha256"], f"plan changed during batch: {path}")
    _verify_bindings(binding["document"])


def _claim_output(plan: Mapping[str, Any]) -> dict[str, Any]:
    output = Path(plan["output_root"])
    runtime = Path(plan["storage"]["runtime_root"])
    lock = output.with_name(output.name + ".grouped.batch.lock.json")
    if os.path.lexists(output):
        raise FileExistsError(f"grouped retrieval batch refuses existing output: {output}")
    if os.path.lexists(lock):
        raise FileExistsError(f"grouped retrieval batch refuses existing lock: {lock}")
    if runtime.exists():
        raise FileExistsError(f"grouped retrieval batch refuses existing runtime root: {runtime}")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_payload = {"schema_version": 1, "kind": "grouped_retrieval_batch_lock",
                    "output": str(output), "runtime": str(runtime), "pid": os.getpid(),
                    "created_unix": time.time()}
    with lock.open("x", encoding="utf-8") as handle:
        json.dump(lock_payload, handle, sort_keys=True)
        handle.write("\n")
    try:
        output.mkdir(exist_ok=False)
        runtime.mkdir(parents=True, exist_ok=False)
    except BaseException:
        # Keep the lock as a durable failed claim; no other invocation may
        # reinterpret a partial output as resumable work.
        raise
    return {"output": output, "runtime": runtime, "lock": lock}


def _write_status(path: Path, status: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(status, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _guarded_snapshot(guards: tuple[BlockGuard, ...]) -> Callable[..., tuple[dict[str, Any], str]]:
    by_gpu = {guard.gpu: guard for guard in guards}

    def snapshot(device: str, **kwargs: Any) -> tuple[dict[str, Any], str]:
        state, table = gpu_snapshot(device, **kwargs)
        gpu = int(device.rsplit(":", 1)[1])
        guard = by_gpu.get(gpu)
        if guard is not None and guard_status(guard)["active"]:
            raise GuardedGPUUnavailable(
                f"GPU {gpu} blocked by PID {guard.pid} (starttime {guard.starttime})"
            )
        return state, table

    return snapshot


def _select_gpu(
    plan: Mapping[str, Any], binding: Mapping[str, Any], guards: tuple[BlockGuard, ...],
    *, pin_pool_fn: Callable[..., Mapping[str, str]], wait_for_any_gpu_fn: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    settings = GPUSettings(**plan["admission"])
    pinned = pin_pool_fn(GPU_POOL)

    def before_select() -> None:
        verify_plan_unchanged(binding)

    selected = wait_for_any_gpu_fn(
        list(GPU_POOL), settings, pinned, snapshot=_guarded_snapshot(guards), before_select=before_select,
    )
    index = int(selected["index"])
    _require(selected.get("uuid") == pinned.get(str(index)), "selected GPU UUID differs from pinned pool")
    guard = next((guard for guard in guards if guard.gpu == index), None)
    if guard is not None:
        _require(not guard_status(guard)["active"], f"GPU {index} became guarded before launch")
    return {"selected": dict(selected), "pinned": pinned,
            "guard": None if guard is None else asdict(guard)}


def _recheck_selected_gpu(
    gpu: Mapping[str, Any], plan: Mapping[str, Any], guards: tuple[BlockGuard, ...],
) -> dict[str, Any]:
    selected = gpu["selected"]
    index = int(selected["index"])
    pinned = gpu["pinned"]
    fresh, _ = _guarded_snapshot(guards)(f"cuda:{index}", timeout=10, include_table=False)
    _require(fresh.get("uuid") == pinned.get(str(index)),
             "selected GPU UUID changed before child launch")
    utilization = fresh.get("utilization_gpu_pct")
    free_mib = fresh.get("memory_free_mib")
    _require(isinstance(utilization, (int, float)) and isinstance(free_mib, (int, float)),
             "selected GPU final snapshot lacks admission metrics")
    _require(utilization <= plan["admission"]["max_utilization"]
             and free_mib >= plan["admission"]["min_free_mib"],
             "selected GPU no longer satisfies admission before child launch")
    return dict(fresh)


def _stage_environment(plan: Mapping[str, Any], source: Mapping[str, Any], runtime: Path,
                       *, gpu: Mapping[str, Any] | None,
                       ipc_tmpdir: Path | None = None) -> dict[str, str]:
    storage = Path(plan["storage"]["storage_root"])
    ipc_tmpdir = _stage_ipc_tmpdir(plan, runtime) if ipc_tmpdir is None else ipc_tmpdir
    _ipc_socket_budget(ipc_tmpdir)
    runtime.mkdir(parents=True, exist_ok=True)
    ipc_tmpdir.mkdir(parents=True, exist_ok=True)
    storage_vars = storage_environment(storage, runtime_root=runtime)
    # Keep the logical stage runtime for project caches and receipts, but use
    # a short directory inside the configured storage root for multiprocessing
    # AF_UNIX socket files.  The fixed predictor does not call storage_receipt;
    # this TMPDIR override is therefore batch-child IPC isolation only, while
    # all public storage variables still come from storage_environment.
    storage_vars["TMPDIR"] = str(ipc_tmpdir)
    for key, value in storage_vars.items():
        if key not in {"SPECEMBEDDING_STORAGE_ROOT", "SPECEMBEDDING_DATA_ROOT"}:
            Path(value).mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, **storage_vars}
    environment.update(
        PYTHONPATH=source["root"],
        SPECEMBEDDING_CONFIG=source["params"]["path"],
        PYTHONDONTWRITEBYTECODE="1",
    )
    if gpu is None:
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment.pop("SPECEMBEDDING_REQUIRE_CUDA", None)
        environment.pop("SPECEMBEDDING_EXPECTED_CUDA_DEVICE", None)
    else:
        environment = pool_environment(gpu["selected"], base=environment)
    return environment


def _stage_ipc_tmpdir(plan: Mapping[str, Any], runtime: Path) -> Path:
    """Return a stable short external directory for one stage's IPC files.

    The full stage runtime remains the auditable ``SPECEMBEDDING_RUNTIME_ROOT``
    and continues to hold project caches.  Only Python's temporary IPC files
    use this hashed child of the configured storage root; this avoids embedding
    model and candidate names in the AF_UNIX pathname while keeping batches
    inside the declared external storage boundary.
    """
    storage = Path(plan["storage"]["storage_root"]).resolve()
    stage = runtime.resolve()
    # Ten hex digits retain a stable 40-bit stage key while keeping the
    # parent/name overhead small enough for the 108-byte AF_UNIX budget.
    token = hashlib.sha256(f"{storage}\0{stage}".encode("utf-8")).hexdigest()[:10]
    return storage / ".ipc" / token


def _ipc_socket_budget(tmpdir: Path) -> dict[str, int]:
    """Validate and describe Python spawn's longest expected socket path."""
    tmpdir = Path(tmpdir)
    _require(tmpdir.is_absolute(), f"IPC TMPDIR must be absolute: {tmpdir}")
    tmpdir_bytes = len(os.fsencode(str(tmpdir)))
    socket_path_bytes = tmpdir_bytes + MP_SOCKET_PATH_SUFFIX_BYTES
    _require(
        socket_path_bytes <= AF_UNIX_PATH_MAX_BYTES,
        "AF_UNIX IPC path budget exceeded: "
        f"TMPDIR={tmpdir_bytes} bytes + suffix={MP_SOCKET_PATH_SUFFIX_BYTES} "
        f"bytes = {socket_path_bytes} > {AF_UNIX_PATH_MAX_BYTES}",
    )
    return {
        "tmpdir_bytes": tmpdir_bytes,
        "socket_suffix_bytes": MP_SOCKET_PATH_SUFFIX_BYTES,
        "max_socket_path_bytes": socket_path_bytes,
        "socket_path_limit_bytes": AF_UNIX_PATH_MAX_BYTES,
    }


def _command(source: Mapping[str, Any], operation: str, args: list[str]) -> list[str]:
    return [sys.executable, source["entry"], operation, *args]


def _cache_args(item: Mapping[str, Any], model_type: str) -> list[str]:
    args = []
    for kind, flag in (("graph", "--graph-cache"), ("fingerprint", "--fingerprint-cache")):
        if kind not in MODEL_REQUIRED_CACHES[model_type]:
            continue
        cache = item["caches"][kind]
        _require(cache is not None, f"{model_type} model lacks required {kind} cache")
        args.extend([flag, cache["path"]])
    return args


def _child_identity(pid: int) -> tuple[str | None, dict[str, Any] | None]:
    try:
        identity = _proc_identity(pid)
    except BaseException as error:
        return None, {"type": type(error).__name__, "message": str(error)}
    if identity is None:
        return None, {"type": "ProcessIdentityUnavailable", "message": "process exited before identity check"}
    return identity.get("starttime"), None


def _run_stage(
    *,
    binding: Mapping[str, Any],
    claim: Mapping[str, Any],
    status: dict[str, Any],
    name: str,
    command: list[str],
    artifact: Path,
    runtime: Path,
    gpu: Mapping[str, Any] | None,
    gpu_recheck: Callable[[], dict[str, Any]] | None,
    validator: Callable[[Path], dict[str, Any]],
    popen_factory: Callable[..., Any],
) -> dict[str, Any]:
    verify_plan_unchanged(binding)
    _require(not artifact.exists(), f"stage output already exists: {artifact}")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(claim["output"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace("/", "_")
    stdout_path = log_dir / f"{safe_name}.stdout.log"
    stderr_path = log_dir / f"{safe_name}.stderr.log"
    ipc_tmpdir = _stage_ipc_tmpdir(binding["document"], runtime)
    record: dict[str, Any] = {
        "name": name, "state": "starting", "started_unix": time.time(),
        "command": command, "cwd": binding["document"]["predictor"]["root"],
        "artifact": str(artifact), "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
        "runtime": str(runtime), "ipc_tmpdir": str(ipc_tmpdir),
    }
    if gpu is not None:
        record["gpu_selection"] = gpu
    status["stages"].append(record)
    _write_status(claim["status"], status)
    try:
        ipc_budget = _ipc_socket_budget(ipc_tmpdir)
        record["ipc_socket_budget"] = ipc_budget
        environment = _stage_environment(
            binding["document"], binding["document"]["predictor"], runtime,
            gpu=gpu, ipc_tmpdir=ipc_tmpdir,
        )
        record["environment"] = {key: environment[key] for key in (
            "CUDA_VISIBLE_DEVICES", "SPECEMBEDDING_REQUIRE_CUDA", "SPECEMBEDDING_EXPECTED_CUDA_DEVICE",
            "PYTHONPATH", "SPECEMBEDDING_CONFIG", "SPECEMBEDDING_RUNTIME_ROOT", "TMPDIR",
        ) if key in environment}
        _write_status(claim["status"], status)
        with stdout_path.open("x", encoding="utf-8") as stdout, stderr_path.open("x", encoding="utf-8") as stderr:
            if gpu_recheck is not None:
                verify_plan_unchanged(binding)
                record["gpu_final_check"] = gpu_recheck()
            child = popen_factory(command, cwd=record["cwd"], env=environment, stdout=stdout, stderr=stderr)
            record["pid"] = int(child.pid)
            starttime, identity_error = _child_identity(record["pid"])
            record["starttime"] = starttime
            if identity_error is not None:
                record["identity_error"] = identity_error
            record["state"] = "running"
            _write_status(claim["status"], status)
            returncode = child.wait()
        record["returncode"] = returncode
        record["completed_unix"] = time.time()
        _require(returncode == 0, f"stage {name} exited with code {returncode}")
        verify_plan_unchanged(binding)
        result = validator(artifact)
        record["state"] = "complete"
        record["receipt"] = result
        _write_status(claim["status"], status)
        return result
    except BaseException as error:
        record["state"] = "failed"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        record.setdefault("completed_unix", time.time())
        _write_status(claim["status"], status)
        raise


def _receipt_validator(expected_state: str, filename: str = "receipt.json") -> Callable[[Path], dict[str, Any]]:
    def validate(path: Path) -> dict[str, Any]:
        receipt = _read_json(path / filename, f"{expected_state} receipt")
        _require(receipt.get("state") == expected_state,
                 f"expected {expected_state}, got {receipt.get('state')!r}")
        return {"path": str((path / filename).resolve()), "sha256": sha256_file(path / filename),
                "state": expected_state}

    return validate


def _audit_validator(path: Path) -> dict[str, Any]:
    audit = _read_json(path / "audit.json", "independent CPU audit")
    _require(audit.get("state") == "complete_independent_cpu_replay_audit",
             f"independent CPU audit is incomplete: {audit.get('state')!r}")
    _require(audit.get("formal_report_eligible") is True,
             "independent CPU audit is not formal-report eligible")
    audit_sha = sha256_file(path / "audit.json")
    receipt = _read_json(path / "receipt.json", "independent CPU audit receipt")
    _require(receipt.get("state") == "complete_independent_cpu_replay_audit_receipt",
             f"independent CPU audit receipt is incomplete: {receipt.get('state')!r}")
    _require(receipt.get("audit_sha256") == audit_sha and receipt.get("formal_report_eligible") is True,
             "independent CPU audit receipt is not bound to its audit.json")
    return {"audit_path": str((path / "audit.json").resolve()), "audit_sha256": audit_sha,
            "receipt_path": str((path / "receipt.json").resolve()),
            "receipt_sha256": sha256_file(path / "receipt.json"),
            "state": audit["state"], "formal_report_eligible": True}


def _report_validator(path: Path) -> dict[str, Any]:
    receipt = _read_json(path / "receipt.json", "grouped summary")
    _require(receipt.get("state") == "complete_grouped_aggregation",
             f"grouped summary is incomplete: {receipt.get('state')!r}")
    return {"path": str((path / "receipt.json").resolve()), "sha256": sha256_file(path / "receipt.json"),
            "state": receipt["state"]}


def _compare_validator(path: Path) -> dict[str, Any]:
    receipt = _read_json(path / "paired_changes.json", "paired comparison")
    _require(receipt.get("state") == "complete_paired_comparison",
             f"paired comparison is incomplete: {receipt.get('state')!r}")
    return {"path": str((path / "paired_changes.json").resolve()), "sha256": sha256_file(path / "paired_changes.json"),
            "state": receipt["state"]}


def _model_root(output: Path, model_id: str) -> Path:
    return output / "models" / model_id


def _run_model(
    *, binding: Mapping[str, Any], claim: Mapping[str, Any], status: dict[str, Any], model: Mapping[str, Any],
    popen_factory: Callable[..., Any], guards: tuple[BlockGuard, ...],
    pin_pool_fn: Callable[..., Mapping[str, str]], wait_for_any_gpu_fn: Callable[..., Mapping[str, Any]],
) -> Path:
    plan = binding["document"]
    source = plan["predictor"]
    model_id = model["id"]
    model_type = model["model_type"]
    model_root = _model_root(claim["output"], model_id)
    prediction_dirs = {}
    for candidate_type in CANDIDATE_TYPES:
        item = plan["inputs"][candidate_type]
        stage_root = model_root / candidate_type
        preflight = stage_root / "preflight"
        prediction = stage_root / "prediction"
        audit = stage_root / "audit"
        common = [
            "--checkpoint", model["checkpoint"]["path"], "--input", item["input_dir"],
            "--index", item["input_files"]["index"]["path"],
            "--manifest", plan["manifest"]["path"], "--selection-freeze", plan["selection_freeze"]["path"],
            "--params", source["params"]["path"],
        ]
        cache_args = _cache_args(item, model_type)
        preflight_command = _command(source, "preflight", [*common, "--output", str(preflight), *cache_args])
        _run_stage(
            binding=binding, claim=claim, status=status, name=f"{model_id}/{candidate_type}/preflight",
            command=preflight_command, artifact=preflight, runtime=Path(plan["storage"]["runtime_root"]) / model_id / candidate_type / "preflight",
            gpu=None, gpu_recheck=None, validator=_receipt_validator("complete_formal_preflight"), popen_factory=popen_factory,
        )
        admission_name = f"{model_id}/{candidate_type}/gpu_admission"
        admission_record: dict[str, Any] = {
            "name": admission_name, "state": "running", "started_unix": time.time(),
            "settings": dict(plan["admission"]), "guards": [asdict(guard) for guard in guards],
        }
        status["stages"].append(admission_record)
        _write_status(claim["status"], status)
        try:
            gpu = _select_gpu(plan, binding, guards, pin_pool_fn=pin_pool_fn,
                              wait_for_any_gpu_fn=wait_for_any_gpu_fn)
        except BaseException as error:
            admission_record["state"] = "failed"
            admission_record["error"] = {"type": type(error).__name__, "message": str(error)}
            admission_record["completed_unix"] = time.time()
            _write_status(claim["status"], status)
            raise
        admission_record.update({"state": "complete", "completed_unix": time.time(), "selection": gpu})
        _write_status(claim["status"], status)
        predict_command = _command(
            source, "predict", [*common, "--device", "cuda:0", "--output", str(prediction), *cache_args]
        )
        _run_stage(
            binding=binding, claim=claim, status=status, name=f"{model_id}/{candidate_type}/predict",
            command=predict_command, artifact=prediction, runtime=Path(plan["storage"]["runtime_root"]) / model_id / candidate_type / "predict",
            gpu=gpu, gpu_recheck=lambda gpu=gpu: _recheck_selected_gpu(gpu, plan, guards),
            validator=_receipt_validator("complete_prediction_snapshot"), popen_factory=popen_factory,
        )
        audit_command = _command(source, "audit", [
            "--prediction", str(prediction), "--input", item["input_dir"],
            "--index", item["input_files"]["index"]["path"],
            "--manifest", plan["manifest"]["path"], "--output", str(audit),
        ])
        _run_stage(
            binding=binding, claim=claim, status=status, name=f"{model_id}/{candidate_type}/audit",
            command=audit_command, artifact=audit, runtime=Path(plan["storage"]["runtime_root"]) / model_id / candidate_type / "audit",
            gpu=None, gpu_recheck=None, validator=_audit_validator, popen_factory=popen_factory,
        )
        prediction_dirs[candidate_type] = prediction

    summary = model_root / "summary"
    summarize_command = _command(source, "summarize", [
        "--manifest", plan["manifest"]["path"],
        "--mass-predictions", str(prediction_dirs["mass"] / "records.jsonl"),
        "--formula-predictions", str(prediction_dirs["formula"] / "records.jsonl"),
        "--output", str(summary),
    ])
    _run_stage(
        binding=binding, claim=claim, status=status, name=f"{model_id}/summarize",
        command=summarize_command, artifact=summary, runtime=Path(plan["storage"]["runtime_root"]) / model_id / "summarize",
        gpu=None, gpu_recheck=None, validator=_report_validator, popen_factory=popen_factory,
    )
    return summary


def run_grouped_retrieval_batch(
    plan_path: str | Path,
    *,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    pin_pool_fn: Callable[..., Mapping[str, str]] = pin_pool,
    wait_for_any_gpu_fn: Callable[..., Mapping[str, Any]] = wait_for_any_gpu,
) -> dict[str, Any]:
    """Run one immutable serial grouped-retrieval batch.

    The injectable pool functions are only for synthetic CPU tests; production
    defaults use the real pool and UUID binding implementations.
    """
    binding = load_batch_plan(plan_path)
    claim = _claim_output(binding["document"])
    output = claim["output"]
    status_path = output / "status.json"
    claim["status"] = status_path
    status: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "kind": "grouped_retrieval_batch",
            "state": "running", "started_unix": time.time(), "runner_pid": os.getpid(),
            "output": str(output), "runtime_root": str(claim["runtime"]),
            "lock": str(claim["lock"]), "plan": {"path": binding["path"], "sha256": binding["sha256"]},
            "predictor": {"root": binding["document"]["predictor"]["root"],
                          "commit": binding["document"]["predictor"]["commit"]},
            "gpu_pool": list(GPU_POOL), "guards": binding["document"]["guards"],
            "admission": binding["document"]["admission"], "stages": [],
        }
    _write_status(status_path, status)
    guards = tuple(BlockGuard(**row) for row in binding["document"]["guards"])
    try:
        summaries = {}
        for model in binding["document"]["models"]:
            summaries[model["id"]] = str(_run_model(
                binding=binding, claim=claim, status=status, model=model,
                popen_factory=popen_factory, guards=guards,
                pin_pool_fn=pin_pool_fn, wait_for_any_gpu_fn=wait_for_any_gpu_fn,
            ))
        comparisons = {}
        source = binding["document"]["predictor"]
        for comparison in binding["document"]["comparisons"]:
            candidate = comparison["candidate_model_id"]
            parent = comparison["parent_model_id"]
            compare_output = output / "comparisons" / f"{candidate}__vs__{parent}"
            command = _command(source, "compare", [
                "--baseline", summaries[parent], "--candidate", summaries[candidate],
                "--output", str(compare_output),
            ])
            receipt = _run_stage(
                binding=binding, claim=claim, status=status,
                name=f"compare/{candidate}__vs__{parent}", command=command, artifact=compare_output,
                runtime=Path(binding["document"]["storage"]["runtime_root"]) / "comparisons" / f"{candidate}__vs__{parent}",
                gpu=None, gpu_recheck=None, validator=_compare_validator, popen_factory=popen_factory,
            )
            comparisons[f"{candidate}__vs__{parent}"] = receipt
        verify_plan_unchanged(binding)
        status.update({"state": "complete", "completed_unix": time.time(),
                       "summaries": summaries, "comparisons": comparisons})
        _write_status(status_path, status)
        return status
    except BaseException as error:
        status.update({"state": "failed", "failed_unix": time.time(),
                       "error": {"type": type(error).__name__, "message": str(error)}})
        _write_status(status_path, status)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        status = run_grouped_retrieval_batch(args.plan)
    except BaseException as error:
        print(f"grouped retrieval batch failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"state": status["state"], "output": status["output"],
                      "comparisons": status.get("comparisons", {})}, ensure_ascii=False, sort_keys=True))
    return 0


__all__ = [
    "BatchError", "EXPECTED_PREDICTOR_COMMIT", "GPU_SETTINGS", "load_batch_plan",
    "run_grouped_retrieval_batch", "sha256_file", "verify_plan_unchanged",
]


if __name__ == "__main__":
    raise SystemExit(main())
