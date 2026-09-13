"""Prepare or consume the one-shot A24 simulation subset run.

The default mode performs only the immutable CPU profile preflight.  The
explicit ``--execute-one-shot`` mode consumes that preflight once, then runs
fresh A12 validation, A24 alignment, and the CPU audit in order.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import logging
import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import yaml

from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.gpu import gpu_snapshot
from SpecEmbedding.utils.gpu_pool import pin_pool, pool_environment, wait_for_any_gpu
from SpecEmbedding.utils.simulation_subset import (
    PROFILE,
    VAL_EXCLUSIONS,
    bind_processed_dataset,
    load_simulation_training_candidates,
    make_profile_manifest,
    make_simulation_validation_index,
    validate_a12_recipe,
    write_profile_manifest,
    write_simulation_validation_index,
)
from SpecEmbedding.utils.storage import external_storage_root

ROOT = Path(__file__).resolve().parent
DEFAULT_STORAGE_ROOT = external_storage_root("/data1/${USER}/SpecEmbedding")
DEFAULT_VALIDATION_GRAPH_CACHE = (
    DEFAULT_STORAGE_ROOT / "graph_cache/massspecgym_v15_validation_20260909_topk256"
)
GPU_POOL = (1, 0)
GPU_SETTINGS = {
    "min_free_mib": 10_000,
    "max_utilization": 100,
    "poll_seconds": 30,
    "hold_seconds": 120,
}
A12_PARENT_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
LOCK_NAME = ".runner.lock"
EXECUTION_LOCK_NAME = ".execute.lock"
CLAIM_NAME = "runner_claim.json"
STATUS_NAME = "status.json"
FAILURE_NAME = "failure.json"


def _write_json_exclusive(path: Path, value: dict) -> str:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite existing A24 artifact: {path}")
        return sha256_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return sha256_file(path)


def _write_text_exclusive(path: Path, payload: str) -> str:
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite existing A24 artifact: {path}")
        return sha256_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return sha256_file(path)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _artifact(path: Path) -> dict[str, str]:
    path = path.resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def _graph_cache_receipt(path: Path) -> dict[str, Any]:
    path = path.resolve()
    manifest = path / "manifest.json"
    audit = path / "audit.json"
    if not path.is_dir() or not manifest.is_file() or not audit.is_file():
        raise FileNotFoundError(f"A24 audited validation graph cache is incomplete: {path}")
    manifest_payload = _read_json(manifest)
    audit_payload = _read_json(audit)
    if audit_payload.get("state") != "complete_full_graph_tensor_audit":
        raise ValueError(f"A24 validation graph cache audit is incomplete: {audit}")
    return {
        "directory": str(path),
        "manifest_sha256": sha256_file(manifest),
        "audit_sha256": sha256_file(audit),
        "provenance": manifest_payload.get("provenance"),
        "audited_molecules": audit_payload.get("audited_molecules"),
    }


def _git_command(source_root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=source_root, check=True,
        capture_output=True, text=True,
    )
    return result.stdout.strip()


def _git_commit(source_root: Path = ROOT) -> str:
    return _git_command(source_root, "rev-parse", "HEAD")


def _source_binding(source_root: Path) -> dict[str, Any]:
    """Return the source identity used by every child in this one-shot run.

    Preparation may be performed from a dirty development worktree so that a
    profile can be reviewed.  Formal execution checks the recorded worktree
    again and therefore requires the fixed, clean worktree created by the
    parent agent after this change is committed.
    """

    source_root = source_root.resolve()
    try:
        commit = _git_commit(source_root)
        status = _git_command(source_root, "status", "--porcelain=v1", "--untracked-files=all")
        return {
            "root": str(source_root),
            "git_commit": commit,
            "git_status": status,
            "clean": status == "",
        }
    except (OSError, subprocess.CalledProcessError) as error:
        # Synthetic CPU tests can use a temporary source directory.  Such a
        # binding is recorded as unverifiable and can never pass formal
        # execution unless the caller injects a source verifier.
        return {
            "root": str(source_root),
            "git_commit": None,
            "git_status": None,
            "clean": False,
            "verification_error": f"{type(error).__name__}: {error}",
        }


def _runtime_versions() -> dict[str, str]:
    """Record versions without initializing CUDA or constructing a model."""

    # Keep this representation identical to the CPU auditor's runtime probe;
    # the full ``sys.version`` string includes build/compiler details that are
    # not part of the protocol binding and would make a valid preflight fail
    # when the audit is run in the same environment.
    versions = {"python": sys.version.split()[0]}
    for package, label in (("torch", "torch"), ("torch-geometric", "torch-geometric"),
                           ("rdkit", "rdkit"), ("matchms", "matchms"),
                           ("torchmetrics", "torchmetrics")):
        try:
            versions[label] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[label] = "unavailable"
    return versions


def _source_files(source_root: Path) -> dict[str, dict[str, str]]:
    """Fingerprint every tracked or explicitly added Python/config source file."""

    try:
        names = _git_command(
            source_root, "ls-files", "-co", "--exclude-standard", "--",
            "*.py", "*.yaml", "*.yml", "*.toml",
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        names = [str(path.relative_to(source_root)) for suffix in ("*.py", "*.yaml", "*.yml", "*.toml")
                 for path in source_root.rglob(suffix)]
    result = {}
    for name in sorted(set(names)):
        path = (source_root / name).resolve()
        if path.is_file() and path.is_relative_to(source_root.resolve()):
            result[str(path)] = {"path": str(path), "sha256": sha256_file(path)}
    if not result:
        raise ValueError(f"A24 fixed source inventory is empty: {source_root}")
    return result


def _claim_output(output_root: Path, *, source: dict[str, Any]) -> dict[str, Any]:
    """Claim a new output root once and preserve the claim on every failure."""

    output_root = output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"A24 output root must be new and empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / LOCK_NAME
    token = uuid.uuid4().hex
    claim = {
        "schema_version": 1,
        "state": "claimed",
        "kind": "a24_simulation_one_shot",
        "output": str(output_root),
        "token": token,
        "pid": os.getpid(),
        "started_unix": time.time(),
        "source": source,
    }
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            json.dump(claim, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    except FileExistsError as error:
        raise FileExistsError(f"A24 output root is already claimed: {output_root}") from error
    claim["path"] = str(lock_path)
    claim["sha256"] = sha256_file(lock_path)
    _write_json_exclusive(output_root / CLAIM_NAME, claim)
    return claim


def _claim_runtime_root(runtime_root: Path) -> dict[str, Any]:
    runtime_root = runtime_root.resolve()
    if runtime_root.exists() and any(runtime_root.iterdir()):
        raise FileExistsError(f"A24 runtime root must be new and empty: {runtime_root}")
    runtime_root.mkdir(parents=True, exist_ok=True)
    lock_path = runtime_root / LOCK_NAME
    claim = {"schema_version": 1, "state": "claimed", "kind": "a24_simulation_runtime",
             "runtime_root": str(runtime_root), "pid": os.getpid(), "started_unix": time.time(),
             "token": uuid.uuid4().hex}
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            json.dump(claim, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    except FileExistsError as error:
        raise FileExistsError(f"A24 runtime root is already claimed: {runtime_root}") from error
    claim["path"] = str(lock_path)
    claim["sha256"] = sha256_file(lock_path)
    return claim


def _claim_execution(output_root: Path) -> dict[str, Any]:
    """Atomically consume a prepared run exactly once.

    The file is intentionally never removed, even after a failed child.  A
    second controller therefore fails before reading or mutating the first
    controller's status and never dispatches another GPU stage.
    """

    path = output_root.resolve() / EXECUTION_LOCK_NAME
    claim = {"schema_version": 1, "state": "execution_claimed",
             "output": str(output_root.resolve()), "pid": os.getpid(),
             "started_unix": time.time(), "token": uuid.uuid4().hex}
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(claim, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    except FileExistsError as error:
        raise FileExistsError(f"A24 prepared run has already been consumed: {output_root}") from error
    claim["path"] = str(path)
    claim["sha256"] = sha256_file(path)
    return claim


def _claim_matches(claim: Mapping[str, Any]) -> bool:
    path = Path(str(claim.get("path", "")))
    if not path.is_file():
        return False
    try:
        observed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return observed.get("token") == claim.get("token") and observed.get("output", observed.get("runtime_root")) == claim.get("output", claim.get("runtime_root"))


def _write_status(output_root: Path, status: dict[str, Any]) -> None:
    path = output_root / STATUS_NAME
    temporary = output_root / f".{STATUS_NAME}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_failure(output_root: Path, error: BaseException, *, status: dict[str, Any] | None = None) -> None:
    """Persist failure evidence while retaining all partial artifacts."""

    payload = {
        "state": "failed",
        "error": {"type": type(error).__name__, "message": str(error)},
        "failed_unix": time.time(),
    }
    if status is not None:
        status = copy.deepcopy(status)
        status.update(state="failed", error=payload["error"], failed_unix=payload["failed_unix"])
        try:
            _write_status(output_root, status)
        except OSError:
            pass
        payload["status"] = str((output_root / STATUS_NAME).resolve())
    path = output_root / FAILURE_NAME
    if not path.exists():
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass


def _source_root(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "source_root", ROOT)).resolve()


def _validate_a12_recipe(config: dict) -> None:
    validate_a12_recipe(config)


def _runtime_config(source: dict, args: argparse.Namespace, output_root: Path, runtime_root: Path) -> dict:
    _validate_a12_recipe(source)
    runtime = copy.deepcopy(source)
    storage_root = Path(args.storage_root).resolve()
    runtime.setdefault("storage", {})["root"] = str(storage_root)
    runtime.setdefault("general", {})["device"] = args.device
    runtime["general"]["save_dir"] = str((output_root / "alignment42_topk256").resolve())
    data = runtime.setdefault("data", {})
    # The profile consumes the audited MassSpecGym directory itself.  Do not
    # silently fall back to the shared /processed tree, whose records lack the
    # A12 identity/source binding used here.
    data["data_path"] = str(Path(args.data_path).resolve())
    data["cache_path"] = str((runtime_root / "train_cache").resolve())
    data["raw_path"] = str(Path(args.source_tsv).resolve().parents[2])
    data["candidates_path"] = str((runtime_root / "candidates").resolve())
    data["pubchem_cache_path"] = str((runtime_root / "pubchem_cache").resolve())
    fulltrain = runtime.setdefault("fulltrain", {})
    fulltrain["expected_counts"] = {"train": 99341, "val": 9728, "test": 17556}
    # The six original validation rows are removed before this profile's view is
    # built, so the profile sees no local exclusions. Their original positions
    # remain in simulation_subset.json and in the selection audit.
    fulltrain["exclude_val_query_indices"] = []
    runtime["simulation_subset"] = {
        "enabled": True,
        "profile": PROFILE,
        "formal_profile": True,
        "formal_fulltrain": False,
        "training_scope": "simulation_true_eligible_subset",
        "manifest": str((output_root / "simulation_subset.json").resolve()),
        "original_validation_exclusions": list(VAL_EXCLUSIONS),
        "full_test_count": 17556,
        "primary_test_simulation_true_count": 9954,
    }
    return runtime


def _launch_command(args: argparse.Namespace, output_root: Path, runtime_path: Path,
                    manifest_path: Path, candidate_receipt: Path, validation_index: Path,
                    source_root: Path | None = None) -> list[str]:
    source_root = ROOT if source_root is None else source_root
    return [
        sys.executable,
        str(source_root / "train_align_simulation.py"),
        "--profile-manifest", str(manifest_path),
        "--candidate-training-input", str(candidate_receipt),
        "--validation-index", str(validation_index),
        "--config", str(runtime_path),
        "--save-dir", str((output_root / "alignment42_topk256").resolve()),
        "--device", args.device,
        "--seed", "42",
        "--validation-graph-cache", str(Path(args.validation_graph_cache).resolve()),
    ]


def prepare(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).resolve()
    runtime_root = Path(args.runtime_root).resolve()
    if str(args.device) != "cuda:0":
        raise ValueError("A24 GPU pool runner requires logical device cuda:0")
    source_root = _source_root(args)
    source_binding = _source_binding(source_root)
    storage_root = external_storage_root(Path(args.storage_root).resolve())
    if not output_root.is_relative_to(storage_root):
        raise ValueError(f"A24 output root must be under external storage root: {output_root}")
    if not runtime_root.is_relative_to(storage_root) or runtime_root == storage_root:
        raise ValueError(f"A24 runtime root must be a dedicated child of external storage: {runtime_root}")
    if output_root == runtime_root or runtime_root.is_relative_to(output_root):
        raise ValueError("A24 output and runtime roots must be distinct")

    claim = _claim_output(output_root, source=source_binding)
    try:
        runtime_claim = _claim_runtime_root(runtime_root)
        source_config = Path(args.a12_config).resolve()
        source_config_bytes = source_config.read_bytes()
        source_config_dict = yaml.safe_load(source_config_bytes)
        if not isinstance(source_config_dict, dict):
            raise ValueError("A12 runtime config must be a YAML mapping")
        _validate_a12_recipe(source_config_dict)
        graph_cache = _graph_cache_receipt(Path(args.validation_graph_cache))
        source_files = _source_files(source_root)
        source_files_sha256 = {path: entry["sha256"] for path, entry in source_files.items()}
        runtime_versions = _runtime_versions()

        binding = bind_processed_dataset(args.data_path, args.source_tsv)
        manifest = make_profile_manifest(
            binding,
            source_tsv=args.source_tsv,
            data_path=args.data_path,
            candidate_metadata=args.candidate_metadata,
            validation_index=args.full_validation_index,
            output_root=output_root,
        )
        manifest_path = output_root / "simulation_subset.json"
        write_profile_manifest(manifest_path, manifest)

        candidate_settings = source_config_dict["train"]["align"]["candidate_supervision"]
        _, candidate_expected = load_simulation_training_candidates(
            manifest, candidate_settings, pool_cache_size=int(candidate_settings["pool_cache_size"])
        )
        candidate_receipt_path = output_root / "candidate_training_input.json"
        _write_json_exclusive(candidate_receipt_path, candidate_expected)

        validation_index_path = output_root / "validation" / "simulation_val.pt"
        validation_index = make_simulation_validation_index(
            manifest, args.data_path, source_config_dict["data"]["tokenizer"]
        )
        validation_receipt = write_simulation_validation_index(validation_index_path, validation_index, manifest)

        runtime = _runtime_config(source_config_dict, args, output_root, runtime_root)
        runtime_path = output_root / "runtime_params.yaml"
        runtime_yaml = yaml.safe_dump(runtime, sort_keys=False)
        _write_text_exclusive(runtime_path, runtime_yaml)
        command = _launch_command(args, output_root, runtime_path, manifest_path,
                                  candidate_receipt_path, validation_index_path, source_root)
        inputs_manifest = {
            "state": "complete_cpu_profile_prepare",
            "profile": PROFILE,
            "formal_profile": True,
            "formal_fulltrain": False,
            "training_scope": "simulation_true_eligible_subset",
            "runtime_config": runtime,
            "runtime_config_sha256": sha256_file(runtime_path),
            "source_config": str(source_config.resolve()),
            "source_config_sha256": hashlib.sha256(source_config_bytes).hexdigest(),
            "git_commit": source_binding.get("git_commit"),
            "source": source_binding,
            "source_commit": source_binding.get("git_commit"),
            "source_files": source_files,
            "source_files_sha256": source_files_sha256,
            "runtime_versions": runtime_versions,
            "validation_graph_cache": graph_cache,
            "inputs": {
                "source_tsv": _artifact(Path(args.source_tsv)),
                # The audit expects a fingerprintable file entry; the complete
                # directory inventory remains in the profile manifest.
                "processed_data": {
                    "path": str((Path(args.data_path).resolve() / "dataset_manifest.json")),
                    "sha256": sha256_file(Path(args.data_path).resolve() / "dataset_manifest.json"),
                    "root": str(Path(args.data_path).resolve()),
                },
                "candidate_metadata": _artifact(Path(args.candidate_metadata)),
                "full_validation_index": _artifact(Path(args.full_validation_index)),
                "profile_manifest": _artifact(manifest_path),
                "candidate_training_input": _artifact(candidate_receipt_path),
                "validation_index": _artifact(validation_index_path),
            },
            "launch": {
                "command": command,
                "wrapper": [sys.executable, str(source_root / "run_with_storage.py"),
                            "--storage-root", str(storage_root), "--runtime-root", str(runtime_root), "--"],
                "shell": "SPECEMBEDDING_CONFIG=" + str(runtime_path) + " " + shlex.join(command),
                "training_started": False,
                "test_started": False,
            },
        }
        inputs_path = output_root / "inputs_and_commands.json"
        inputs_sha = _write_json_exclusive(inputs_path, inputs_manifest)
        preflight = {
            "state": "complete_cpu_preflight_no_training",
            "profile": PROFILE,
            "formal_profile": True,
            "formal_fulltrain": False,
            "training_scope": "simulation_true_eligible_subset",
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "source_config": {"path": str(source_config), "sha256": hashlib.sha256(source_config_bytes).hexdigest()},
            "source": source_binding,
            "source_files": source_files,
            "source_files_sha256": source_files_sha256,
            "runtime_versions": runtime_versions,
            "runtime_config": {"path": str(runtime_path), "sha256": sha256_file(runtime_path)},
            "inputs_and_commands": {"path": str(inputs_path), "sha256": inputs_sha},
            "candidate_training_input": {"path": str(candidate_receipt_path), "sha256": sha256_file(candidate_receipt_path)},
            "validation_index": {"path": str(validation_index_path), "receipt": validation_receipt},
            "source_counts": binding["full_counts"],
            "simulation_counts": binding["simulation_counts"],
            "eligible_counts": manifest["eligible_counts"],
            "claim": claim,
            "runtime_claim": runtime_claim,
            "storage_root": str(storage_root),
            "validation_graph_cache": graph_cache,
            "launch": {
                "command": command,
                "shell": "SPECEMBEDDING_CONFIG=" + str(runtime_path) + " " + shlex.join(command),
                "gpu": "cuda:0",
                "training_started": False,
                "test_started": False,
            },
        }
        _write_json_exclusive(output_root / "preflight.json", preflight)
        status = {
            "schema_version": 1,
            "state": "prepared",
            "kind": "a24_simulation_one_shot",
            "profile": PROFILE,
            "formal_profile": True,
            "formal_fulltrain": False,
            "training_scope": "simulation_true_eligible_subset",
            "current_stage": "cpu_profile_prepare",
            "output_root": str(output_root),
            "runtime_root": str(runtime_root),
            "runtime_config_sha256": preflight["runtime_config"]["sha256"],
            "profile_manifest_sha256": preflight["manifest"]["sha256"],
            "source": source_binding,
            "claim": {"path": claim["path"], "token": claim["token"]},
            "stages": [{"name": "profile_prepare", "state": "complete",
                        "receipt": {"state": preflight["state"],
                                    "inputs_and_commands_sha256": inputs_sha}}],
            "test_started": False,
        }
        _write_status(output_root, status)
        return preflight
    except BaseException as error:
        _write_failure(output_root, error)
        raise


def _load_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Consume an independently completed CPU preflight exactly as written."""

    output_root = Path(args.output_root).resolve()
    path = output_root / "preflight.json"
    status_path = output_root / STATUS_NAME
    if not path.is_file() or not status_path.is_file():
        raise FileNotFoundError(f"A24 completed CPU preflight is missing: {output_root}")
    preflight = _read_json(path)
    if preflight.get("state") != "complete_cpu_preflight_no_training":
        raise RuntimeError("A24 existing preflight is not a completed CPU-only profile")
    status = _read_json(status_path)
    if status.get("state") != "prepared":
        raise RuntimeError("A24 existing output is not an unconsumed prepared profile")
    claim = preflight.get("claim")
    if not isinstance(claim, dict) or not _claim_matches(claim):
        raise RuntimeError("A24 existing preflight output claim is invalid")
    runtime_claim = preflight.get("runtime_claim")
    if not isinstance(runtime_claim, dict) or not _claim_matches(runtime_claim):
        raise RuntimeError("A24 existing preflight runtime claim is invalid")
    if status.get("claim", {}).get("token") != claim.get("token"):
        raise RuntimeError("A24 existing prepared status is bound to another claim")
    if preflight.get("inputs_and_commands", {}).get("sha256") != sha256_file(
            Path(preflight.get("inputs_and_commands", {}).get("path", ""))):
        raise RuntimeError("A24 existing inputs_and_commands receipt is stale")
    return preflight


def _require_execution_args(args: argparse.Namespace) -> None:
    if os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") != "1":
        raise RuntimeError("A24 one-shot execution requires SPECEMBEDDING_REQUIRE_CUDA=1")
    if str(args.device) != "cuda:0":
        raise ValueError("A24 pool execution requires logical device cuda:0")
    for name in ("parent_run", "parent_checkpoint"):
        if getattr(args, name, None) is None:
            raise ValueError(f"--{name.replace('_', '-')} is required with --execute-one-shot")
    if Path(args.parent_run).resolve() == Path(args.output_root).resolve():
        raise ValueError("A24 parent run must be independent of the new output root")
    if not Path(args.parent_checkpoint).is_file():
        raise FileNotFoundError(f"A24 parent checkpoint does not exist: {args.parent_checkpoint}")
    if sha256_file(Path(args.parent_checkpoint)) != A12_PARENT_CHECKPOINT_SHA256:
        raise ValueError("A24 parent checkpoint is not the registered A12 selected checkpoint")


def _verify_source_binding(preflight: dict[str, Any], source_root: Path) -> None:
    expected = preflight.get("source") or {}
    observed = _source_binding(source_root)
    if not expected.get("git_commit") or not expected.get("clean"):
        raise RuntimeError("A24 formal execution requires a clean fixed source worktree; development source is prepare-only")
    if observed.get("git_commit") != expected.get("git_commit") or not observed.get("clean"):
        raise RuntimeError("A24 fixed source worktree changed after CPU profile preparation")


def _verify_preflight_bindings(preflight: dict[str, Any], source_root: Path) -> None:
    """Recheck all mutable local bindings immediately before GPU selection."""

    runtime = preflight["runtime_config"]
    if sha256_file(Path(runtime["path"])) != runtime["sha256"]:
        raise RuntimeError("A24 runtime_params.yaml changed while waiting for GPU")
    source_config = preflight.get("source_config")
    if source_config and sha256_file(Path(source_config["path"])) != source_config["sha256"]:
        raise RuntimeError("A24 A12 source runtime config changed while waiting for GPU")
    for name, entry in _read_json(Path(preflight["inputs_and_commands"]["path"])).get("inputs", {}).items():
        path = Path(entry["path"])
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"A24 input changed while waiting for GPU: {name}")
    inputs_manifest = _read_json(Path(preflight["inputs_and_commands"]["path"]))
    for name, entry in inputs_manifest.get("source_files", {}).items():
        path = Path(entry["path"] if isinstance(entry, dict) else name)
        digest = entry["sha256"] if isinstance(entry, dict) else entry
        if sha256_file(path) != digest:
            raise RuntimeError(f"A24 fixed source file changed while waiting for GPU: {path}")
    for name, entry in (("manifest", preflight["manifest"]),
                        ("candidate_training_input", preflight["candidate_training_input"]),
                        ("validation_index", {"path": preflight["validation_index"]["path"],
                                               "sha256": preflight["validation_index"]["receipt"]["sha256"]})):
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError(f"A24 {name} changed while waiting for GPU")
    graph_cache = preflight.get("validation_graph_cache", {})
    if graph_cache:
        graph_dir = Path(graph_cache["directory"])
        for name in ("manifest", "audit"):
            path = graph_dir / f"{name}.json"
            if sha256_file(path) != graph_cache[f"{name}_sha256"]:
                raise RuntimeError(f"A24 validation graph cache {name} changed while waiting for GPU")
    _verify_source_binding(preflight, source_root)


def _gpu_settings() -> SimpleNamespace:
    return SimpleNamespace(**GPU_SETTINGS)


def _proc_starttime(pid: int) -> str | None:
    """Read a process starttime without treating a vanished child as failure."""

    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    close = text.rfind(")")
    if close < 0:
        return None
    fields = text[close + 2:].split()
    return fields[19] if len(fields) > 19 and fields[19].isdigit() else None


def _project_gpu_stage_pids(gpu: int, source_root: Path) -> list[dict[str, Any]]:
    """Find active same-user SpecEmbedding compute processes on one card.

    nvidia-smi only supplies PIDs.  We inspect argv/cwd after checking the
    process UID, so a process owned by another user is never examined beyond
    the PID needed to skip this card.  The result is read-only and is used as
    a second admission guard in addition to free memory/utilization.
    """

    query = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    result = []
    marker = str(source_root.resolve())
    for raw in query.stdout.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            pid = int(raw.split(",", 1)[0].strip())
        except ValueError:
            continue
        try:
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        uid_line = next((line for line in status.splitlines() if line.startswith("Uid:")), "")
        uid_values = uid_line.split()
        if len(uid_values) < 2 or uid_values[1] != str(os.getuid()):
            continue
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            cwd = str(Path(f"/proc/{pid}/cwd").resolve())
        except (OSError, UnicodeError):
            continue
        if marker not in argv and marker not in cwd and "SpecEmbedding" not in argv and "SpecEmbedding" not in cwd:
            continue
        result.append({"pid": pid, "starttime": _proc_starttime(pid), "argv": argv, "cwd": cwd})
    return result


def _guarded_gpu_snapshot(source_root: Path):
    def snapshot(device: str, **kwargs):
        state, text = gpu_snapshot(device, **kwargs)
        blocked = _project_gpu_stage_pids(int(state["index"]), source_root)
        if blocked:
            raise OSError(f"A24 GPU {state['index']} has active same-user SpecEmbedding stage: {blocked}")
        return state, text

    return snapshot


def _append_stage(status: dict[str, Any], output_root: Path, row: dict[str, Any]) -> dict[str, Any]:
    status["stages"].append(row)
    _write_status(output_root, status)
    return row


def _wait_for_stage_gpu(args: argparse.Namespace, preflight: dict[str, Any], status: dict[str, Any],
                        *, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Wait once for a UUID-pinned pool and return the logical child binding."""

    output_root = Path(args.output_root).resolve()
    source_root = _source_root(args)
    pinned = pin_pool(list(GPU_POOL))
    status.update(state="running", current_stage=name)
    row = {"name": name, "state": "waiting_gpu", "pool": list(GPU_POOL),
           "pinned_pool": pinned, "settings": dict(GPU_SETTINGS), "device": "cuda:0",
           "started_unix": time.time()}
    _append_stage(status, output_root, row)

    def before_select() -> None:
        _verify_preflight_bindings(preflight, source_root)
        parent_checkpoint = getattr(args, "parent_checkpoint", None)
        if parent_checkpoint is not None and sha256_file(Path(parent_checkpoint)) != A12_PARENT_CHECKPOINT_SHA256:
            raise RuntimeError("A24 registered A12 checkpoint changed while waiting for GPU")

    selected = wait_for_any_gpu(
        list(GPU_POOL), _gpu_settings(), pinned,
        snapshot=_guarded_gpu_snapshot(source_root), before_select=before_select,
    )
    index = int(selected.get("index", -1))
    if index not in GPU_POOL or selected.get("uuid") != pinned.get(str(index)):
        raise RuntimeError("Selected GPU is outside the pinned A24 pool")
    environment = pool_environment(selected, base=dict(os.environ))
    environment.update(
        SPECEMBEDDING_REQUIRE_CUDA="1",
        SPECEMBEDDING_EXPECTED_CUDA_DEVICE="cuda:0",
        # CUDA_VISIBLE_DEVICES is the UUID binding consumed by CUDA.  The
        # explicit copy makes the binding visible in stage receipts and child
        # diagnostics without allowing a physical index to leak into the child.
        SPECEMBEDDING_EXPECTED_CUDA_UUID=str(selected["uuid"]),
    )
    row.update({"state": "complete", "completed_unix": time.time(),
                "gpu_selection": {**selected, "device": "cuda:0"},
                "environment": {key: environment[key] for key in (
                    "CUDA_VISIBLE_DEVICES", "SPECEMBEDDING_REQUIRE_CUDA",
                    "SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "SPECEMBEDDING_EXPECTED_CUDA_UUID")}})
    _write_status(output_root, status)
    return selected, environment


def _wrapped_child_command(source_root: Path, args: argparse.Namespace, command: list[str],
                           runtime_subroot: Path) -> list[str]:
    return [sys.executable, str(source_root / "run_with_storage.py"),
            "--storage-root", str(Path(args.storage_root).resolve()),
            "--runtime-root", str(runtime_subroot.resolve()), "--", *command]


def _run_child(args: argparse.Namespace, *, source_root: Path, command: list[str],
               runtime_subroot: Path, environment: Mapping[str, str], log_name: str) -> dict[str, Any]:
    """Run one fixed child through the external-storage wrapper."""

    output_root = Path(args.output_root).resolve()
    logs = output_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    wrapped = _wrapped_child_command(source_root, args, command, runtime_subroot)
    child_env = dict(environment)
    child_env["PYTHONPATH"] = str(source_root)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["SPECEMBEDDING_REQUIRE_CUDA"] = "1"
    child_env["SPECEMBEDDING_EXPECTED_CUDA_DEVICE"] = "cuda:0"
    child_record_path = output_root / f"{log_name}.child.json"
    if child_record_path.exists():
        raise FileExistsError(f"A24 child identity receipt already exists: {child_record_path}")
    child_record: dict[str, Any] = {
        "state": "starting", "command": wrapped,
        "uuid": child_env.get("SPECEMBEDDING_EXPECTED_CUDA_UUID"),
        "device": child_env.get("SPECEMBEDDING_EXPECTED_CUDA_DEVICE"),
        "environment": {key: child_env.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "SPECEMBEDDING_REQUIRE_CUDA",
            "SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "SPECEMBEDDING_EXPECTED_CUDA_UUID")},
        "log": str((logs / f"{log_name}.log").resolve()),
    }
    with (logs / f"{log_name}.log").open("x", encoding="utf-8") as handle:
        child = subprocess.Popen(wrapped, cwd=source_root, env=child_env, stdout=handle,
                                 stderr=subprocess.STDOUT)
        child_record.update({"pid": int(child.pid), "starttime": _proc_starttime(int(child.pid)),
                             "state": "running"})
        child_record_path.write_text(json.dumps(child_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return_code = child.wait()
    child_record.update({"state": "complete" if return_code == 0 else "failed",
                         "returncode": int(return_code), "completed_unix": time.time()})
    child_record_path.write_text(json.dumps(child_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, wrapped)
    return {"command": wrapped, "child": child_record,
            "identity": {"path": str(child_record_path.resolve()), "sha256": sha256_file(child_record_path)}}


def _run_fresh_parent(args: argparse.Namespace, preflight: dict, *, selected: dict[str, Any],
                      environment: Mapping[str, str]) -> dict:
    """Launch the fresh A12 validation CLI after the first GPU admission."""

    output_root = Path(args.output_root).resolve()
    # The validation owner writes metrics.json and baseline_epoch000.pt
    # directly beneath this directory.  Keep the path aligned with its CLI
    # contract so the runner never creates an extra baseline_validation level.
    output = Path(args.fresh_parent_output).resolve() if args.fresh_parent_output else output_root / "baseline_validation"
    if output.exists():
        raise FileExistsError(f"Fresh A12 validation output must be new: {output}")
    source_root = _source_root(args)
    command = [
        sys.executable, str(source_root / "simulation_validation.py"),
        "--profile-manifest", preflight["manifest"]["path"],
        "--checkpoint", str(Path(args.parent_checkpoint).resolve()),
        "--runtime-config", preflight["runtime_config"]["path"],
        "--output", str(output), "--device", "cuda:0",
        "--validation-index", preflight["validation_index"]["path"],
    ]
    if args.validation_graph_cache is not None:
        command.extend(("--graph-cache", str(Path(args.validation_graph_cache).resolve())))
    child_environment = dict(environment)
    child_environment["SPECEMBEDDING_CONFIG"] = preflight["runtime_config"]["path"]
    child_run = _run_child(
        args, source_root=source_root, command=command,
        runtime_subroot=Path(args.runtime_root).resolve() / "fresh_parent_runtime",
        environment=child_environment, log_name="fresh_parent_validation",
    )
    metrics_path = output / "metrics.json"
    snapshot_path = output / "baseline_epoch000.pt"
    if not metrics_path.is_file() or not snapshot_path.is_file():
        raise RuntimeError("Fresh A12 validation returned without metrics and score snapshot")
    metrics = _read_json(metrics_path)
    return {
        "name": "fresh_parent",
        "state": "complete",
        "receipt": {
            "state": metrics.get("state"),
            "metrics": metrics.get("metrics"),
            "profile_manifest_sha256": metrics.get("profile_manifest_sha256"),
            "checkpoint_sha256": metrics.get("checkpoint_sha256"),
            "index_sha256": metrics.get("index_sha256"),
            "validation_index_sha256": metrics.get("validation_index_sha256"),
            "validation_graph_cache": metrics.get("validation_graph_cache"),
            "gpu_selection": {**selected, "device": "cuda:0"},
        },
        "outputs": {
            "root": {"path": str(output), "metrics_sha256": sha256_file(metrics_path)},
            "metrics": _artifact(metrics_path),
            "snapshot": _artifact(snapshot_path),
            "command": child_run["command"],
            "child": child_run["child"],
            "child_identity": child_run["identity"],
        },
    }


def _run_alignment(args: argparse.Namespace, preflight: dict, *, selected: dict[str, Any] | None = None,
                   environment: Mapping[str, str] | None = None) -> dict:
    """Run the explicit training wrapper after profile/fresh-parent binding."""

    command = list(preflight["launch"]["command"])
    source_root = _source_root(args)
    if selected is None:
        selected = {"index": 0, "uuid": os.environ.get("CUDA_VISIBLE_DEVICES", "unknown")}
    if environment is None:
        environment = dict(os.environ)
    else:
        environment = dict(environment)
    environment["SPECEMBEDDING_CONFIG"] = preflight["runtime_config"]["path"]
    child_run = _run_child(
        args, source_root=source_root, command=command,
        runtime_subroot=Path(args.runtime_root).resolve() / "alignment_runtime",
        environment=environment, log_name="alignment42",
    )

    alignment = Path(args.output_root).resolve() / "alignment42_topk256"
    receipt_path = alignment / "simulation_profile_receipt.json"
    selection_path = alignment / "alignment_selection.json"
    checkpoint_path = alignment / "best_model_stage2.pth"
    for path in (receipt_path, selection_path, checkpoint_path):
        if not path.is_file():
            raise RuntimeError(f"A24 training returned without required artifact: {path}")
    receipt = _read_json(receipt_path)
    selection = _read_json(selection_path)
    if receipt.get("state") != "complete_a24_alignment_pending_test":
        raise RuntimeError("A24 training receipt is not in the pending-audit state")
    stage2 = selection.get("stages", {}).get("stage2", {})
    return {
        "name": "alignment42",
        "state": "complete",
        "receipt": {
            "state": receipt["state"],
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "selection_sha256": receipt["selection_sha256"],
            "epochs": stage2.get("stop_epoch"),
            "gpu_selection": {**selected, "device": "cuda:0"},
        },
        "outputs": {
            "receipt": _artifact(receipt_path),
            "selection": _artifact(selection_path),
            "checkpoint": _artifact(checkpoint_path),
            "command": child_run["command"],
            "child": child_run["child"],
            "child_identity": child_run["identity"],
        },
    }


def _training_status(args: argparse.Namespace, preflight: dict, stages: list[dict]) -> dict:
    return {
        "state": "complete",
        "profile": PROFILE,
        "formal_profile": True,
        "formal_fulltrain": False,
        "training_scope": "simulation_true_eligible_subset",
        "runtime_config_sha256": preflight["runtime_config"]["sha256"],
        "profile_manifest_sha256": preflight["manifest"]["sha256"],
        "device": args.device,
        "test_started": False,
        "audit_pending": True,
        "audit_completed": False,
        "full_test_evaluated": False,
        "stages": stages,
    }


def execute_one_shot(args: argparse.Namespace, preflight: dict) -> dict:
    """Run profile preparation, fresh parent, training, and independent audit once.

    This is deliberately opt-in.  The default command remains CPU-only
    preparation; the caller must provide the strict CUDA environment and the
    immutable A12 parent paths before this function can launch any forward or
    training process.
    """

    output_root = Path(args.output_root).resolve()
    status_path = output_root / STATUS_NAME
    status: dict[str, Any] = {}
    execution_claimed = False
    try:
        _require_execution_args(args)
        preflight_path = output_root / "preflight.json"
        if not preflight_path.is_file():
            raise FileNotFoundError(f"A24 CPU profile preflight is missing: {preflight_path}")
        observed_preflight = _read_json(preflight_path)
        if observed_preflight != preflight:
            raise RuntimeError("A24 preflight argument does not match the immutable on-disk receipt")
        status = _read_json(status_path)
        claim = preflight.get("claim", {})
        if status.get("claim", {}).get("token") != claim.get("token") or not _claim_matches(claim):
            raise RuntimeError("A24 output claim is missing or no longer owned")
        if not _claim_matches(preflight.get("runtime_claim", {})):
            raise RuntimeError("A24 runtime claim is missing or no longer owned")
        if status.get("state") != "prepared":
            raise RuntimeError(f"A24 output is not a prepared one-shot: {status.get('state')!r}")
        execution_claim = _claim_execution(output_root)
        execution_claimed = True
        status.update(state="running", execution_claim={"path": execution_claim["path"],
                                                         "token": execution_claim["token"]})
        _write_status(output_root, status)
        _verify_source_binding(preflight, _source_root(args))
        if status.get("runtime_config_sha256") != preflight["runtime_config"]["sha256"]:
            raise RuntimeError("A24 prepared status is not bound to runtime_params.yaml")
        status.update({
            "parent_run": str(Path(args.parent_run).resolve()),
            "parent_checkpoint": {"path": str(Path(args.parent_checkpoint).resolve()),
                                  "sha256": A12_PARENT_CHECKPOINT_SHA256},
            "validation_index": preflight["validation_index"],
            "validation_graph_cache": preflight.get("validation_graph_cache"),
        })
        _write_status(output_root, status)

        stages = list(status.get("stages", []))
        selected_parent, parent_environment = _wait_for_stage_gpu(
            args, preflight, status, name="gpu_wait_fresh_parent"
        )
        parent_stage = {"name": "fresh_parent", "state": "running", "started_unix": time.time(),
                        "device": "cuda:0"}
        status.update(state="running", current_stage="fresh_parent")
        _append_stage(status, output_root, parent_stage)
        fresh_parent = _run_fresh_parent(
            args, preflight, selected=selected_parent, environment=parent_environment
        )
        parent_stage.clear()
        parent_stage.update(fresh_parent)
        parent_stage["completed_unix"] = time.time()
        status["fresh_parent"] = fresh_parent["receipt"]
        _write_status(output_root, status)

        selected_alignment, alignment_environment = _wait_for_stage_gpu(
            args, preflight, status, name="gpu_wait_alignment42"
        )
        alignment_stage = {"name": "alignment42", "state": "running", "started_unix": time.time(),
                           "device": "cuda:0"}
        status.update(state="running", current_stage="alignment42")
        _append_stage(status, output_root, alignment_stage)
        alignment = _run_alignment(
            args, preflight, selected=selected_alignment, environment=alignment_environment
        )
        alignment_stage.clear()
        alignment_stage.update(alignment)
        alignment_stage["completed_unix"] = time.time()
        status["alignment_checkpoint"] = alignment["receipt"]
        _write_status(output_root, status)
        stages = list(status["stages"])

        # The audit consumes a completed alignment status while the outer
        # runner remains in a prepared/CPU-audit transition.  This keeps the
        # audit's status schema independent from GPU queue bookkeeping.
        training_status = _training_status(args, preflight, stages)
        training_status_path = output_root / "training_status.json"
        _write_json_exclusive(training_status_path, training_status)

        from SpecEmbedding.utils.simulation_audit import audit_simulation_run

        audit_output = Path(args.audit_output).resolve() if args.audit_output else output_root / "simulation_audit.json"
        audit_stage = {"name": "simulation_audit", "state": "running", "started_unix": time.time()}
        status.update(state="running", current_stage="simulation_audit")
        _append_stage(status, output_root, audit_stage)
        audit_report = audit_simulation_run(
            output_root,
            profile_manifest=preflight["manifest"]["path"],
            runtime_config=preflight["runtime_config"]["path"],
            parent_run=args.parent_run,
            fresh_parent_index=preflight["validation_index"]["path"],
            fresh_parent_snapshot=fresh_parent["outputs"]["snapshot"]["path"],
            fresh_parent_metrics=fresh_parent["outputs"]["metrics"]["path"],
            status=training_status_path,
            output=audit_output,
        )
        audit_stage.clear()
        audit_stage.update({
            "name": "simulation_audit",
            "state": "complete",
            "receipt": {
                "state": audit_report["state"],
                "decision": audit_report["decision"],
                "selected_epoch": audit_report["selected_epoch"],
            },
            "outputs": {"audit": _artifact(audit_output)},
            "completed_unix": time.time(),
        })
        stages = stages + [audit_stage]
        final_status = _training_status(args, preflight, stages)
        final_status.update({
            "state": "complete",
            "current_stage": "complete",
            "decision": audit_report["decision"],
            "audit_completed": True,
            "audit_pending": False,
            "full_test_evaluated": False,
            "full_test_evaluator_required": True,
            "audit": _artifact(audit_output),
            "claim": {"path": claim["path"], "token": claim["token"]},
            "execution_claim": {"path": execution_claim["path"], "token": execution_claim["token"]},
        })
        _write_status(output_root, final_status)
        final_receipt = {
            "state": "complete_a24_simulation_one_shot",
            "profile": PROFILE,
            "formal_profile": True,
            "formal_fulltrain": False,
            "training_scope": "simulation_true_eligible_subset",
            "stages": stages,
            "status": _artifact(status_path),
            "training_status": _artifact(training_status_path),
            "audit": _artifact(audit_output),
            "decision": audit_report["decision"],
            "test_started": False,
            "full_test_evaluator_required": True,
            "claim": {"path": claim["path"], "token": claim["token"]},
        }
        receipt_path = output_root / "one_shot_receipt.json"
        _write_json_exclusive(receipt_path, final_receipt)
        return {"state": final_receipt["state"], "receipt": _artifact(receipt_path),
                "status": _artifact(status_path), "audit": audit_report}
    except BaseException as error:
        if execution_claimed:
            _write_failure(output_root, error, status=status or None)
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tsv", required=True, type=Path)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--candidate-metadata", required=True, type=Path)
    parser.add_argument("--full-validation-index", required=True, type=Path)
    parser.add_argument("--a12-config", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--storage-root", type=Path, default=DEFAULT_STORAGE_ROOT)
    parser.add_argument("--source-root", type=Path, default=ROOT,
                        help="Fixed clean worktree used for child commands")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--write-preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-one-shot", action="store_true",
                        help="After CPU preparation, run fresh parent, alignment, and CPU audit exactly once")
    parser.add_argument("--parent-run", type=Path,
                        help="Completed full A12 run root used for structural parent provenance")
    parser.add_argument("--parent-checkpoint", type=Path,
                        help="Fixed selected A12 checkpoint for the fresh 9,728-query parent validation")
    parser.add_argument("--fresh-parent-output", type=Path,
                        help="New output directory for the fresh A12 validation pass")
    parser.add_argument("--validation-graph-cache", type=Path, default=DEFAULT_VALIDATION_GRAPH_CACHE,
                        help="Read-only audited validation graph cache bound to the full A12 validation index")
    parser.add_argument("--audit-output", type=Path,
                        help="New JSON path for the independent A24 CPU audit")
    return parser.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler()])
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps({
            "profile": PROFILE,
            "source_root": str(Path(args.source_root).resolve()),
            "storage_root": str(Path(args.storage_root).resolve()),
            "validation_graph_cache": str(Path(args.validation_graph_cache).resolve()),
            "gpu_pool": list(GPU_POOL),
            "gpu_settings": dict(GPU_SETTINGS),
            "logical_device": "cuda:0",
            "stages": ["cpu_profile_prepare", "wait_gpu_fresh_parent", "fresh_a12_validation",
                       "wait_gpu_alignment", "a24_alignment42", "cpu_simulation_audit"],
            "write_preflight_required": True,
            "training_started": False,
            "test_started": False,
        }, ensure_ascii=False, indent=2))
        return
    existing_preflight = Path(args.output_root).resolve() / "preflight.json"
    if not args.write_preflight and not (args.execute_one_shot and existing_preflight.is_file()):
        raise SystemExit("A24 runner requires --write-preflight unless consuming a prepared profile with --execute-one-shot")
    preflight = None
    try:
        existing_preflight = Path(args.output_root).resolve() / "preflight.json"
        if args.execute_one_shot and existing_preflight.is_file():
            preflight = _load_preflight(args)
        else:
            preflight = prepare(args)
        if args.execute_one_shot:
            result = execute_one_shot(args, preflight)
            print(json.dumps({"state": result["state"], "receipt": result["receipt"],
                              "status": result["status"], "audit": result["audit"]},
                             ensure_ascii=False, indent=2))
        else:
            print(json.dumps(preflight, ensure_ascii=False, indent=2))
    except BaseException:
        # prepare()/execute_one_shot() persist detailed evidence only after
        # they own their respective single-use claim.  In particular, a
        # second execute attempt must leave the first run byte-for-byte intact.
        raise


if __name__ == "__main__":
    main()
