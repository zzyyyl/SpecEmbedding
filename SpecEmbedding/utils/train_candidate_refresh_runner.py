"""One-shot D33 GPU admission and measurement orchestration.

This module is deliberately an orchestration boundary.  It does not import
the model or data stack, construct tensors, or run a forward pass.  The fixed
measurement source is launched as a child only after the completed CPU
preflight binding, clean source worktree, and final GPU/guard checks pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import yaml

from SpecEmbedding.utils.gpu import gpu_snapshot
from SpecEmbedding.utils.gpu_pool import pin_pool, pool_environment, wait_for_any_gpu

EXPECTED_SOURCE_COMMIT = "278a44493d5cb02d090d8e933a8a334949000049"
EXPECTED_PREFLIGHT_STATE = "complete_cpu_preflight_without_model"
# This is the completed, input-only CPU preflight that authorizes the fixed
# D33 source.  Binding the receipt itself prevents a structurally similar
# replacement receipt from changing the source/input allowlist between runs.
EXPECTED_PREFLIGHT_RECEIPT_SHA256 = "c5f0574ff80f99e8d3d41dc2dcf5b116da088ac533bf77926a26e8d1114fca14"
EXPECTED_GPU_SETTINGS = {
    "min_free_mib": 10_000,
    "max_utilization": 100,
    "poll_seconds": 30,
    "hold_seconds": 120,
}
MEASUREMENT_STATE = "complete_train_candidate_refresh_measurement"


class RunnerError(RuntimeError):
    """A fail-closed admission or child execution error."""


class GuardedGPUUnavailable(OSError):
    """A guarded physical GPU is unavailable for this pool sample."""


@dataclass(frozen=True)
class GPUSettings:
    min_free_mib: int
    max_utilization: int
    poll_seconds: int
    hold_seconds: int


@dataclass(frozen=True)
class BlockGuard:
    gpu: int
    pid: int
    starttime: str


@dataclass(frozen=True)
class PreflightBinding:
    receipt_path: Path
    receipt_sha256: str
    source: Path
    source_commit: str
    input_paths: dict[str, Path]
    input_sha256: dict[str, str]
    dependency_paths: dict[str, Path]
    dependency_sha256: dict[str, str]
    entry: Path
    checkpoint: Path
    metadata: Path
    data_path: Path
    graph_cache: Path
    decision: Path
    params: Path


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RunnerError(f"Cannot read JSON receipt: {path}: {error}") from error
    if not isinstance(payload, dict):
        raise RunnerError(f"JSON receipt must contain an object: {path}")
    return payload


def _path_map(payload: Mapping[str, Any], field: str) -> dict[str, Path]:
    values = payload.get(field)
    if not isinstance(values, dict) or not values:
        raise RunnerError(f"CPU preflight receipt lacks {field}")
    result = {}
    for name, value in values.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise RunnerError(f"CPU preflight {field} has a non-string entry")
        result[name] = _resolve(value)
    return result


def _sha_map(payload: Mapping[str, Any], field: str, paths: Mapping[str, Path]) -> dict[str, str]:
    values = payload.get(field)
    if not isinstance(values, dict) or set(values) != set(paths):
        raise RunnerError(f"CPU preflight {field} does not match its path map")
    result = {}
    for name, value in values.items():
        if not isinstance(value, str) or len(value) != 64 or value.lower() != value:
            raise RunnerError(f"CPU preflight {field}.{name} is not a lowercase SHA-256")
        try:
            int(value, 16)
        except ValueError as error:
            raise RunnerError(f"CPU preflight {field}.{name} is not hexadecimal") from error
        result[name] = value
    return result


def _required_path(paths: Mapping[str, Path], name: str, field: str) -> Path:
    try:
        return paths[name]
    except KeyError as error:
        raise RunnerError(f"CPU preflight {field} lacks required path {name}") from error


def load_preflight_binding(receipt_path: str | Path, source: str | Path) -> PreflightBinding:
    """Load and structurally validate the completed CPU preflight receipt."""

    receipt_path = _resolve(receipt_path)
    if not receipt_path.is_file():
        raise RunnerError(f"CPU preflight receipt does not exist: {receipt_path}")
    receipt_sha256 = _sha256_file(receipt_path)
    if receipt_sha256 != EXPECTED_PREFLIGHT_RECEIPT_SHA256:
        raise RunnerError(
            "CPU preflight receipt is not the completed D33 r2 binding: "
            f"{receipt_sha256}"
        )
    receipt = _read_json(receipt_path)
    if receipt.get("state") != EXPECTED_PREFLIGHT_STATE:
        raise RunnerError(f"CPU preflight is not complete: {receipt.get('state')!r}")
    if receipt.get("model_forward") is not False or receipt.get("test_evaluated") is not False:
        raise RunnerError("CPU preflight receipt is not input-only")

    source = _resolve(source)
    receipt_source = _resolve(receipt.get("source", ""))
    if source != receipt_source:
        raise RunnerError(f"Fixed source differs from CPU preflight: {source} != {receipt_source}")
    source_commit = receipt.get("source_commit")
    if source_commit != EXPECTED_SOURCE_COMMIT:
        raise RunnerError(f"Unexpected fixed measurement source commit: {source_commit!r}")

    input_paths = _path_map(receipt, "input_paths")
    input_sha256 = _sha_map(receipt, "input_sha256", input_paths)
    dependency_paths = _path_map(receipt, "dependency_paths")
    dependency_sha256 = _sha_map(receipt, "dependency_sha256", dependency_paths)
    entry = _required_path(dependency_paths, "entry", "dependency_paths")
    expected_entry = source / "measure_train_candidate_refresh.py"
    if entry != expected_entry:
        raise RunnerError(f"Fixed measurement entry differs from CPU preflight: {entry} != {expected_entry}")

    checkpoint = _required_path(input_paths, "checkpoint", "input_paths")
    metadata = _required_path(input_paths, "candidate_metadata", "input_paths")
    manifest = _required_path(input_paths, "dataset_manifest", "input_paths")
    graph_preparation = _required_path(input_paths, "graph_preparation", "input_paths")
    decision = _required_path(input_paths, "decision", "input_paths")
    params = _required_path(input_paths, "params", "input_paths")
    if manifest.name != "dataset_manifest.json" or graph_preparation.name != "preparation.json":
        raise RunnerError("CPU preflight input paths do not identify the fixed dataset/cache files")
    if params != _required_path(dependency_paths, "params", "dependency_paths"):
        raise RunnerError("CPU preflight params path is not shared by input and dependency bindings")
    if not entry.is_file():
        raise RunnerError(f"Fixed measurement entry is missing: {entry}")

    counts = receipt.get("counts", {})
    if counts.get("molecules") != 5_711_753 or counts.get("queries") != 194_119:
        raise RunnerError(f"CPU preflight counts do not match D33: {counts!r}")
    protocol = receipt.get("protocol", {})
    if protocol.get("candidate_binding", {}).get("candidate_type") != "mass":
        raise RunnerError("CPU preflight candidate protocol is not natural mass candidates")
    return PreflightBinding(
        receipt_path=receipt_path,
        receipt_sha256=receipt_sha256,
        source=source,
        source_commit=source_commit,
        input_paths=input_paths,
        input_sha256=input_sha256,
        dependency_paths=dependency_paths,
        dependency_sha256=dependency_sha256,
        entry=entry,
        checkpoint=checkpoint,
        metadata=metadata,
        data_path=manifest.parent,
        graph_cache=graph_preparation.parent,
        decision=decision,
        params=params,
    )


def load_gpu_settings(params_path: str | Path) -> GPUSettings:
    """Read the fixed admission thresholds from the bound YAML only."""

    params_path = _resolve(params_path)
    try:
        payload = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise RunnerError(f"Cannot read fixed GPU params: {params_path}: {error}") from error
    fulltrain = payload.get("fulltrain") if isinstance(payload, dict) else None
    if not isinstance(fulltrain, dict):
        raise RunnerError("Fixed params lacks fulltrain GPU admission settings")
    values = {name: fulltrain.get(name) for name in EXPECTED_GPU_SETTINGS}
    if values != EXPECTED_GPU_SETTINGS:
        raise RunnerError(f"GPU admission settings differ from the fixed protocol: {values!r}")
    return GPUSettings(**values)


def _source_state(source: Path) -> dict[str, Any]:
    commands = [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=all"],
    ]
    try:
        commit = subprocess.run(commands[0], cwd=source, capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(commands[1], cwd=source, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RunnerError(f"Cannot inspect fixed source worktree: {source}: {error}") from error
    if commit != EXPECTED_SOURCE_COMMIT:
        raise RunnerError(f"Fixed source commit changed: {commit!r}")
    if status.strip():
        raise RunnerError(f"Fixed source worktree is dirty: {status.strip()}")
    return {"path": str(source), "commit": commit, "clean": True, "commands": commands}


def _hash_binding(binding: PreflightBinding) -> dict[str, dict[str, str]]:
    def collect(paths: Mapping[str, Path], expected: Mapping[str, str], field: str) -> dict[str, str]:
        actual = {}
        for name, path in paths.items():
            if not path.is_file():
                raise RunnerError(f"Bound {field} disappeared: {name}: {path}")
            digest = _sha256_file(path)
            if digest != expected[name]:
                raise RunnerError(f"Bound {field} changed before/after dispatch: {name}")
            actual[name] = digest
        return actual

    return {
        "input_sha256": collect(binding.input_paths, binding.input_sha256, "input"),
        "dependency_sha256": collect(binding.dependency_paths, binding.dependency_sha256, "dependency"),
    }


def verify_binding(binding: PreflightBinding) -> dict[str, Any]:
    """Verify source cleanliness and every preflight-bound file."""

    source = _source_state(binding.source)
    hashes = _hash_binding(binding)
    receipt_sha = _sha256_file(binding.receipt_path)
    if receipt_sha != binding.receipt_sha256:
        raise RunnerError("CPU preflight receipt changed during dispatch")
    return {"source": source, **hashes, "receipt_sha256": receipt_sha}


def parse_block_guards(values: Iterable[str], gpus: Iterable[int]) -> tuple[BlockGuard, ...]:
    allowed = set(gpus)
    guards = []
    seen = set()
    for value in values:
        parts = value.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid --block-until-exit guard {value!r}; expected GPU:PID:STARTTIME")
        try:
            gpu, pid = int(parts[0]), int(parts[1])
        except ValueError as error:
            raise ValueError(f"Invalid --block-until-exit guard {value!r}") from error
        starttime = parts[2]
        if gpu not in allowed or gpu < 0 or pid <= 0 or not starttime.isdigit():
            raise ValueError(f"Invalid --block-until-exit guard {value!r}")
        if gpu in seen:
            raise ValueError(f"Multiple --block-until-exit guards for GPU {gpu}")
        seen.add(gpu)
        guards.append(BlockGuard(gpu, pid, starttime))
    return tuple(guards)


def _proc_identity(pid: int) -> dict[str, str] | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        # Permission and other read failures do not establish that the
        # process exited.  Let callers fail closed or let the GPU-pool query
        # treat this card as unavailable.
        raise
    closing = text.rfind(")")
    if closing < 0:
        raise ValueError(f"Malformed /proc/{pid}/stat: missing command terminator")
    fields = text[closing + 2 :].split()
    if len(fields) <= 19:
        raise ValueError(f"Malformed /proc/{pid}/stat: missing process fields")
    if len(fields[0]) != 1 or not fields[19].isdigit():
        raise ValueError(f"Malformed /proc/{pid}/stat: invalid state/starttime")
    return {"pid": str(pid), "state": fields[0], "starttime": fields[19]}


def guard_status(guard: BlockGuard) -> dict[str, Any]:
    identity = _proc_identity(guard.pid)
    active = bool(identity and identity["state"] != "Z" and identity["starttime"] == guard.starttime)
    reason = "active_matching_process" if active else "not_active_or_pid_reused"
    return {**asdict(guard), "active": active, "reason": reason, "observed": identity}


def _guard_snapshot_factory(
    guards: tuple[BlockGuard, ...], snapshot: Callable[..., tuple[dict[str, Any], str]],
) -> Callable[..., tuple[dict[str, Any], str]]:
    by_gpu = {guard.gpu: guard for guard in guards}

    def guarded_snapshot(device: str, **kwargs: Any) -> tuple[dict[str, Any], str]:
        state, table = snapshot(device, **kwargs)
        guard = by_gpu.get(int(device.rsplit(":", 1)[1]))
        if guard is not None and guard_status(guard)["active"]:
            raise GuardedGPUUnavailable(
                f"GPU {guard.gpu} blocked by PID {guard.pid} "
                f"(starttime {guard.starttime}); observed "
                f"util={state['utilization_gpu_pct']}% free={state['memory_free_mib']} MiB"
            )
        return state, table

    return guarded_snapshot


def _guard_snapshot(
    guards: tuple[BlockGuard, ...], *, tolerate_errors: bool = False,
) -> list[dict[str, Any]]:
    snapshots = []
    for guard in guards:
        try:
            snapshots.append(guard_status(guard))
        except BaseException as error:
            if not tolerate_errors:
                raise
            snapshots.append({
                **asdict(guard),
                "active": None,
                "reason": "guard_check_error",
                "observed": None,
                "error": {"type": type(error).__name__, "message": str(error)},
            })
    return snapshots


def _guard_status_for_gpu(guards: tuple[BlockGuard, ...], gpu: int) -> dict[str, Any] | None:
    for guard in guards:
        if guard.gpu == gpu:
            return guard_status(guard)
    return None


def _claim_queue(output: str | Path) -> dict[str, Any]:
    output = _resolve(output)
    if os.path.lexists(output):
        raise FileExistsError(f"D33 runner refuses an existing or partial output: {output}")
    claim_path = output.with_name(output.name + ".d33.runner.claim.json")
    if os.path.lexists(claim_path):
        raise FileExistsError(f"D33 runner refuses an existing output claim: {claim_path}")
    claim = {
        "schema_version": 1,
        "kind": "d33_train_candidate_refresh_runner",
        "output": str(output),
        "token": uuid.uuid4().hex,
        "pid": os.getpid(),
        "created_unix": time.time(),
    }
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    with claim_path.open("x", encoding="utf-8") as handle:
        json.dump(claim, handle, sort_keys=True)
        handle.write("\n")
    try:
        output.mkdir(exist_ok=False)
    except FileExistsError as error:
        # Do not write a failure/status file into a directory created by a
        # competing process.  The persistent claim records this failed race.
        raise FileExistsError(f"D33 runner lost output claim race: {output}") from error
    return {"path": claim_path, "output": output, "token": claim["token"], "pid": claim["pid"]}


def _claim_matches(claim: Mapping[str, Any]) -> bool:
    try:
        payload = _read_json(Path(claim["path"]))
    except (KeyError, RunnerError):
        return False
    return payload.get("output") == str(claim["output"]) and payload.get("token") == claim["token"]


def _persist_status(status: dict[str, Any], claim: Mapping[str, Any], *, initial: bool = False) -> None:
    if not _claim_matches(claim):
        raise RunnerError("D33 runner output claim is no longer owned")
    path = Path(claim["output"]) / "status.json"
    if initial:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(status, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
    else:
        path.write_text(json.dumps(status, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _persist_failure(status: dict[str, Any], claim: Mapping[str, Any], error: BaseException) -> None:
    status["state"] = "failed"
    status["error"] = {"type": type(error).__name__, "message": str(error)}
    status["failed_unix"] = time.time()
    try:
        _persist_status(status, claim)
        failure = Path(claim["output"]) / "failure.json"
        with failure.open("x", encoding="utf-8") as handle:
            json.dump({"state": "failed", "error": status["error"], "status": "status.json"},
                      handle, indent=2, sort_keys=True)
            handle.write("\n")
    except (OSError, RunnerError, TypeError, ValueError):
        # Preserve the original admission/child error.  A lost claim must
        # never cause writes into another process's output.
        return


def _measurement_command(binding: PreflightBinding, output: Path) -> list[str]:
    measurement_output = output / "measurement"
    return [
        sys.executable,
        str(binding.entry),
        "--checkpoint", str(binding.checkpoint),
        "--metadata", str(binding.metadata),
        "--data-path", str(binding.data_path),
        "--graph-cache", str(binding.graph_cache),
        "--decision", str(binding.decision),
        "--params", str(binding.params),
        "--device", "cuda:0",
        "--output", str(measurement_output),
    ]


def _measurement_receipt(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RunnerError(f"Measurement child exited without a receipt: {path}")
    receipt = _read_json(path)
    if receipt.get("state") != MEASUREMENT_STATE or receipt.get("measurement_complete") is not True:
        raise RunnerError(f"Measurement receipt is not complete: {receipt.get('state')!r}")
    return {
        "path": str(path),
        "state": receipt["state"],
        "measurement_complete": True,
        "sha256": _sha256_file(path),
    }


def run_train_candidate_refresh_runner(
    *,
    preflight_receipt: str | Path,
    source: str | Path,
    output: str | Path,
    gpus: Iterable[int] = (0, 1),
    block_until_exit: Iterable[str] = (),
    base_environment: Mapping[str, str] | None = None,
    popen_factory: Callable[..., Any] = subprocess.Popen,
) -> dict[str, Any]:
    """Admit and launch exactly one fixed D33 measurement child.

    The function never retries a selected child or reuses an output/claim.  A
    zero exit code without a complete measurement receipt is a failure.
    """

    gpus = tuple(gpus)
    if not gpus or any(type(gpu) is not int or gpu < 0 for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("D33 runner GPU list must contain distinct nonnegative integers")
    guards = parse_block_guards(block_until_exit, gpus)
    binding = load_preflight_binding(preflight_receipt, source)
    settings = load_gpu_settings(binding.params)
    bindings_before = verify_binding(binding)
    claim = _claim_queue(output)
    output = Path(claim["output"])
    measurement_output = output / "measurement"
    status: dict[str, Any] = {
        "schema_version": 1,
        "state": "claimed",
        "kind": "d33_train_candidate_refresh_runner",
        "started_unix": time.time(),
        "runner_pid": os.getpid(),
        "output": str(output),
        "claim": {"path": str(claim["path"]), "token": claim["token"], "pid": claim["pid"]},
        "preflight": {"path": str(binding.receipt_path), "sha256": binding.receipt_sha256},
        "source": {"path": str(binding.source), "commit": binding.source_commit},
        "params": {"path": str(binding.params), "sha256": binding.input_sha256["params"]},
        "settings": asdict(settings),
        "gpus": list(gpus),
        "guards": [asdict(guard) for guard in guards],
        "guard_checks": {"before_wait": _guard_snapshot(guards, tolerate_errors=True)},
        "bindings_before": bindings_before,
        "measurement_output": str(measurement_output),
        "stages": [],
    }
    _persist_status(status, claim, initial=True)
    try:
        pinned = pin_pool(gpus)
        status["pinned_pool"] = pinned
        status["stages"].append({"name": "gpu_wait", "state": "running", "started_unix": time.time()})
        _persist_status(status, claim)

        def before_select() -> None:
            verify_binding(binding)

        guarded_snapshot = _guard_snapshot_factory(guards, gpu_snapshot)
        selected = wait_for_any_gpu(
            list(gpus), settings, pinned, snapshot=guarded_snapshot, before_select=before_select,
        )
        selected_guard = _guard_status_for_gpu(guards, int(selected["index"]))
        status["guard_checks"]["after_wait"] = [] if selected_guard is None else [selected_guard]
        if selected_guard is not None and selected_guard["active"]:
            raise RunnerError(f"Guard is still active after GPU selection: GPU {selected_guard['gpu']}")
        if selected.get("uuid") != pinned.get(str(selected.get("index"))):
            raise RunnerError("Selected GPU UUID does not match the pinned pool")
        status["gpu_selection"] = {**selected, "device": "cuda:0"}
        status["stages"][-1].update(state="complete", completed_unix=time.time())
        _persist_status(status, claim)

        if measurement_output.exists():
            raise FileExistsError(f"D33 runner refuses an existing child measurement output: {measurement_output}")
        command = _measurement_command(binding, output)
        env = pool_environment(selected, base=dict(os.environ if base_environment is None else base_environment))
        # Do not inherit the launching worktree's module search path.  The
        # fixed source and its installed environment are the only code binding
        # for the measurement child.
        env["PYTHONPATH"] = str(binding.source)
        env["SPECEMBEDDING_CONFIG"] = str(binding.params)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        status["command"] = command
        status["command_shell"] = shlex.join(command)
        status["child_environment"] = {
            key: env[key] for key in ("CUDA_VISIBLE_DEVICES", "SPECEMBEDDING_REQUIRE_CUDA",
                                      "SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "SPECEMBEDDING_CONFIG",
                                      "PYTHONPATH", "PYTHONDONTWRITEBYTECODE") if key in env
        }
        status["stdout_log"] = str(output / "child.stdout.log")
        status["stderr_log"] = str(output / "child.stderr.log")
        status["stages"].append({"name": "measurement_child", "state": "starting", "started_unix": time.time()})
        _persist_status(status, claim)
        stdout_path = output / "child.stdout.log"
        stderr_path = output / "child.stderr.log"
        with stdout_path.open("x", encoding="utf-8") as stdout, stderr_path.open("x", encoding="utf-8") as stderr:
            child = popen_factory(command, cwd=str(binding.source), env=env, stdout=stdout, stderr=stderr)
            child_pid = int(child.pid)
            # Persist the PID before touching /proc.  A permission or format
            # failure must never make an already-started child untraceable.
            status["child"] = {"pid": child_pid}
            status["stages"][-1].update(state="running", started_unix=time.time())
            _persist_status(status, claim)
            identity_error = None
            try:
                child_identity = _proc_identity(child_pid)
            except BaseException as error:
                identity_error = error
                status["child"]["identity_error"] = {
                    "type": type(error).__name__, "message": str(error),
                }
            else:
                status["child"].update(
                    starttime=child_identity.get("starttime") if child_identity else None,
                    state_at_start=child_identity.get("state") if child_identity else None,
                )
            _persist_status(status, claim)
            try:
                return_code = child.wait()
            except BaseException as error:
                status["child"]["wait_error"] = {"type": type(error).__name__, "message": str(error)}
                raise
        status["child"]["exit_code"] = return_code
        status["stages"][-1].update(state="exited", completed_unix=time.time())
        receipt_path = measurement_output / "measurement.json"
        if receipt_path.is_file():
            try:
                payload = _read_json(receipt_path)
                status["measurement_receipt"] = {
                    "path": str(receipt_path), "state": payload.get("state"),
                    "measurement_complete": payload.get("measurement_complete"),
                    "sha256": _sha256_file(receipt_path),
                }
            except RunnerError as error:
                status["measurement_receipt"] = {"path": str(receipt_path), "state": "invalid",
                                                  "error": str(error)}
        else:
            status["measurement_receipt"] = {"path": str(receipt_path), "state": "missing"}
        try:
            bindings_after = verify_binding(binding)
        except BaseException as error:
            status["bindings_after_error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        status["bindings_after"] = bindings_after
        selected_guard = _guard_status_for_gpu(guards, int(status["gpu_selection"]["index"]))
        status["guard_checks"]["after_child"] = [] if selected_guard is None else [selected_guard]
        if identity_error is not None:
            raise RunnerError(
                "Cannot verify measurement child identity after launch: "
                f"{type(identity_error).__name__}: {identity_error}"
            ) from identity_error
        if return_code != 0:
            raise RunnerError(f"D33 measurement child exited with code {return_code}")
        measurement = _measurement_receipt(measurement_output / "measurement.json")
        status["measurement_receipt"] = measurement
        if selected_guard is not None and selected_guard["active"]:
            raise RunnerError(f"Guard became active during measurement: GPU {selected_guard['gpu']}")
        status["state"] = "complete"
        status["completed_unix"] = time.time()
        _persist_status(status, claim)
        return status
    except BaseException as error:
        status.setdefault("guard_checks", {})["after_failure"] = _guard_snapshot(guards, tolerate_errors=True)
        _persist_failure(status, claim, error)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-receipt", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--block-until-exit", action="append", default=[], metavar="GPU:PID:STARTTIME")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        status = run_train_candidate_refresh_runner(
            preflight_receipt=args.preflight_receipt, source=args.source, output=args.output,
            gpus=args.gpus, block_until_exit=args.block_until_exit,
        )
    except BaseException as error:
        print(f"D33 runner failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"state": status["state"], "output": status["output"],
                      "measurement_receipt": status.get("measurement_receipt")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
