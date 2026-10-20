"""Fail-closed admission for one already-prepared A33 GPU leaf.

The adapter verifies immutable runner, source, resource, authorization, and
memory-guard receipts, then holds the shared physical-GPU claim while it
``execvpe``s the registered leaf in this PID.  It never imports torch, starts a
child process, creates model/data state, or retries a leaf failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

from SpecEmbedding.utils.gpu import gpu_snapshot
from SpecEmbedding.utils.gpu_pool import pin_pool, wait_for_any_gpu
from SpecEmbedding.utils.gpu_stage_claim import wait_for_stage_gpu_claim
from SpecEmbedding.utils.task_memory_budget import (
    MAIN_AS_ENV,
    MAIN_DATA_ENV,
    MAIN_PID_ENV,
    MAIN_SID_ENV,
    MAIN_STARTTIME_ENV,
    PROTOCOL_ENV,
    WORKER_DATA_ENV,
)

_USER = os.environ.get("USER")
if not _USER or _USER in {".", ".."} or "/" in _USER or "\x00" in _USER:
    raise RuntimeError("USER must name the account owning the external SpecEmbedding storage")
STORAGE_ROOT = Path("/data1") / _USER / "SpecEmbedding"
AUDIT_ROOT = STORAGE_ROOT / "audits/optimization_a33_formal_20261020"
SOURCE_PARENT = Path("/data1") / _USER / "repos"
GPU_CLAIM_ROOT = STORAGE_ROOT / "audits/gpu_claims"
R6_VERIFICATION = STORAGE_ROOT / "audits/optimization_a33_recovery_20261019/root_full_phase_verification_06.json"
R6_REPORT = STORAGE_ROOT / "audits/optimization_a33_recovery_20261019/full_phase_06/graphormer_phase_resource_manifest.json"
R6_COMMIT = "45164baba1918f084d5568393d0a202f89232713"
R6_REPORT_SHA256 = "ee293f3e6677038498f93f1896e16cb47939c94ae49028aaac7b85390530550a"
COST_RECEIPT = STORAGE_ROOT / "audits/optimization_a33_formal_20261020/cost_authorization_01.json"
COST_RECEIPT_SHA256 = "1da9f93ed8cd7b1f00b4793725e1368390fd0110ede0f5abe795bf3d7738ce7c"
GOAL_OBJECTIVE = "接受目前成本，启动A33训练，完成训练后进行评估并记录文档"
CLAIM_SETTINGS = {"min_free_mib": 20_000, "max_utilization": 100, "poll_seconds": 30, "hold_seconds": 120}
MEMORY_BUDGET = {
    "main_as_bytes": 64 * 1024**4,
    "main_data_bytes": 16 * 1024**3,
    "task_rss_stop_bytes": 24 * 1024**3,
    "min_host_available_bytes": 321 * 1024**3,
    "max_owned_children": 4,
    "worker_data_bytes": 8 * 1024**3,
}
CPU_PHASES_BY_STAGE = {
    "baseline_validation": ("preflight", "import_v15", "import_validation", "check_before_baseline"),
    "alignment42": (
        "preflight", "import_v15", "import_validation", "check_before_baseline",
        "audit_baseline", "check_before_alignment",
    ),
}
SCHEMA_VERSION = "a33-protected-gpu-leaf-v1"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
DISPATCH_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


class ProtectedLeafError(RuntimeError):
    """A registration or launch precondition failed; no leaf was started."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise ProtectedLeafError(f"{label} must be a lowercase SHA-256")
    return value


def _absolute_path(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value or "$" in value or "<" in value or ">" in value:
        raise ProtectedLeafError(f"{label} must be a concrete absolute path")
    supplied = Path(value).expanduser()
    if not supplied.is_absolute():
        raise ProtectedLeafError(f"{label} must be absolute")
    if supplied.is_symlink():
        raise ProtectedLeafError(f"{label} may not be a symlink")
    path = supplied
    return path.resolve()


def _record(value: Any, label: str) -> tuple[Path, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ProtectedLeafError(f"{label} must contain exactly path and sha256")
    path = _absolute_path(value["path"], f"{label}.path")
    expected = _canonical_sha(value["sha256"], f"{label}.sha256")
    _verify_file(path, expected, label)
    return path, expected


def _verify_file(path: Path, expected: str, label: str) -> None:
    try:
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise ProtectedLeafError(f"{label} is missing or its SHA-256 changed: {path}")
    except OSError as error:
        raise ProtectedLeafError(f"cannot verify {label}: {path}: {error}") from error


def _read_bound_json(value: Any, label: str) -> tuple[Path, str, dict[str, Any]]:
    path, digest = _record(value, label)
    try:
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ProtectedLeafError(f"{label} exceeds the bounded JSON receipt size")
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ProtectedLeafError(f"cannot read {label}: {error}") from error
    if not isinstance(document, dict):
        raise ProtectedLeafError(f"{label} must be a JSON object")
    return path, digest, document


def _git(source_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(source_root), *args], check=True, capture_output=True,
            text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ProtectedLeafError(f"cannot inspect fixed source worktree: {error}") from error
    return result.stdout.strip()


def _walk_input_records(value: Any, label: str = "inputs") -> list[tuple[str, Path, str, int | None]]:
    records: list[tuple[str, Path, str, int | None]] = []

    def visit(node: Any, key: str) -> None:
        if isinstance(node, Mapping):
            if "path" in node:
                if "sha256" not in node:
                    raise ProtectedLeafError(f"{key} contains a path without a SHA-256 binding")
                path = _absolute_path(node["path"], f"{key}.path")
                digest = _canonical_sha(node["sha256"], f"{key}.sha256")
                size = node.get("bytes", node.get("size_bytes"))
                if size is not None and (type(size) is not int or size < 0):
                    raise ProtectedLeafError(f"{key} has an invalid byte-count binding")
                records.append((key, path, digest, size))
                return
            for child_key, child_value in node.items():
                visit(child_value, f"{key}.{child_key}")
        elif isinstance(node, list):
            for index, child_value in enumerate(node):
                visit(child_value, f"{key}[{index}]")

    visit(value, label)
    if not records:
        raise ProtectedLeafError("prepared runner manifest contains no fixed input file receipts")
    unique: dict[Path, tuple[str, int | None]] = {}
    for label, path, digest, size in records:
        previous = unique.setdefault(path, (digest, size))
        if previous != (digest, size):
            raise ProtectedLeafError(f"conflicting input receipts for {path}: {label}")
    for label, path, digest, size in records:
        _verify_file(path, digest, label)
        if size is not None and path.stat().st_size != size:
            raise ProtectedLeafError(f"{label} byte count changed: {path}")
    return records


def _check_source_equivalence(source: Mapping[str, Any], expected_commit: str) -> dict[str, Any]:
    receipt_path, receipt_sha, receipt = _read_bound_json(source.get("r6_equivalence"), "R6 source equivalence")
    root = _absolute_path(source.get("root"), "source.root")
    commit = source.get("commit")
    if not root.is_relative_to(SOURCE_PARENT) or not root.is_dir() or COMMIT.fullmatch(str(commit)) is None:
        raise ProtectedLeafError(f"fixed source root/commit is malformed or outside {SOURCE_PARENT}")
    actual_commit = _git(root, "rev-parse", "HEAD")
    if actual_commit != commit or commit != expected_commit:
        raise ProtectedLeafError("fixed source commit differs from registration or equivalence receipt")
    if _git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ProtectedLeafError("fixed source worktree is dirty")
    if (receipt.get("state") != "verified_runtime_source_equivalence"
            or receipt.get("previous_commit") != R6_COMMIT
            or receipt.get("current_commit") != expected_commit
            or not isinstance(receipt.get("files"), dict)):
        raise ProtectedLeafError("R6 source equivalence receipt has an unexpected schema or commit")
    files = receipt["files"]
    required_r6_files = {
        "SpecEmbedding/config.py", "SpecEmbedding/data/datasets_align.py", "SpecEmbedding/data/datasets_candidates.py",
        "SpecEmbedding/data/tokenizer.py", "SpecEmbedding/models_graphormer.py",
        "SpecEmbedding/utils/candidate_graph_cache.py", "SpecEmbedding/utils/candidate_training.py",
        "SpecEmbedding/utils/graphormer_chunk_probe.py", "SpecEmbedding/utils/graphormer_execution.py",
        "SpecEmbedding/utils/graphormer_probe.py", "SpecEmbedding/utils/graphormer_recovery_probe.py",
        "SpecEmbedding/utils/graphormer_relations.py", "SpecEmbedding/utils/graphormer_runtime.py",
        "SpecEmbedding/utils/mass_batching.py", "SpecEmbedding/utils/massspecgym_v15.py",
        "SpecEmbedding/utils/storage.py", "SpecEmbedding/utils/training_candidates.py",
        "probe_graphormer_recovery.py", "run_with_storage.py", "train_align.py",
        "SpecEmbedding/models_align.py", "SpecEmbedding/data/graph_utils.py",
        "SpecEmbedding/trainer/trainer_candidates.py", "SpecEmbedding/utils/formal_alignment.py",
        "SpecEmbedding/utils/molecule_graph_cache.py", "SpecEmbedding/utils/retrieval_validation.py",
        "alignment_validation.py",
    }
    if not required_r6_files.issubset(files):
        raise ProtectedLeafError(f"source equivalence omits required forward dependencies: {sorted(required_r6_files - set(files))}")
    for relative, binding in files.items():
        if (not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts
                or not isinstance(binding, Mapping) or binding.get("identical") is not True):
            raise ProtectedLeafError(f"invalid source-equivalence file binding: {relative!r}")
        old_sha = _canonical_sha(binding.get("r6_sha256"), f"{relative}.r6_sha256")
        new_sha = _canonical_sha(binding.get("current_sha256"), f"{relative}.current_sha256")
        if old_sha != new_sha:
            raise ProtectedLeafError(f"R6 forward source changed: {relative}")
        _verify_file(root / relative, new_sha, f"equivalent source {relative}")
    return {"path": str(receipt_path), "sha256": receipt_sha, "state": receipt["state"],
            "previous_commit": receipt["previous_commit"], "current_commit": expected_commit,
            "file_count": len(files)}


def _check_memory_boundary(expected: Mapping[str, int], *, environ: Mapping[str, str] | None = None,
                           getrlimit: Callable[[int], tuple[int, int]] | None = None,
                           identity: Mapping[str, Any] | None = None) -> dict[str, Any]:
    env = os.environ if environ is None else environ
    limit_reader = resource.getrlimit if getrlimit is None else getrlimit
    current = os.getpid()
    try:
        stat_text = Path(f"/proc/{current}/stat").read_text(encoding="ascii")
        close = stat_text.rfind(")")
        fields = stat_text[close + 2 :].split() if close >= 0 else []
        actual_identity = {
            "pid": current,
            "sid": os.getsid(0),
            "starttime": int(fields[19]),
        }
    except (OSError, ValueError, IndexError) as error:
        raise ProtectedLeafError("cannot read this payload's Linux process identity") from error
    if identity is not None:
        actual_identity = dict(identity)
    required_env = {
        PROTOCOL_ENV: "1",
        MAIN_PID_ENV: str(actual_identity["pid"]),
        MAIN_STARTTIME_ENV: str(actual_identity["starttime"]),
        MAIN_SID_ENV: str(actual_identity["sid"]),
        MAIN_AS_ENV: str(expected["main_as_bytes"]),
        MAIN_DATA_ENV: str(expected["main_data_bytes"]),
        WORKER_DATA_ENV: str(expected["worker_data_bytes"]),
    }
    for key, value in required_env.items():
        if env.get(key) != value:
            raise ProtectedLeafError(f"memory guard marker mismatch for {key}")
    try:
        as_limits = limit_reader(resource.RLIMIT_AS)
        data_limits = limit_reader(resource.RLIMIT_DATA)
    except (OSError, ValueError) as error:
        raise ProtectedLeafError(f"cannot read active AS/DATA rlimits: {error}") from error
    if tuple(as_limits) != (expected["main_as_bytes"], expected["main_as_bytes"]):
        raise ProtectedLeafError(f"active AS rlimit differs from registered budget: {as_limits}")
    if tuple(data_limits) != (expected["main_data_bytes"], expected["main_data_bytes"]):
        raise ProtectedLeafError(f"active DATA rlimit differs from registered budget: {data_limits}")
    return {"identity": actual_identity, "rlimit_as": list(as_limits), "rlimit_data": list(data_limits),
            "worker_data_bytes": expected["worker_data_bytes"], "budget": dict(expected)}


def _verify_cost_and_resource_proofs(registration: Mapping[str, Any]) -> dict[str, Any]:
    authorization_path, authorization_sha, authorization = _read_bound_json(
        registration.get("authorization"), "cost authorization")
    if (authorization_path != COST_RECEIPT or authorization_sha != COST_RECEIPT_SHA256
            or authorization.get("state") != "accepted_current_cost"
            or authorization.get("objective") != GOAL_OBJECTIVE
            or authorization.get("goal_state") != "active"
            or not str(authorization.get("evidence_source", "")).startswith("get_goal tool")):
        raise ProtectedLeafError("cost authorization does not approve the active A33 objective")
    proof = registration.get("resource_proof")
    if not isinstance(proof, Mapping) or set(proof) != {"ram06", "root_verification", "guard_receipts"}:
        raise ProtectedLeafError("resource_proof must bind RAM-06, its root verification, and both guard receipts")
    ram_path, ram_sha, ram = _read_bound_json(proof["ram06"], "RAM-06 phase report")
    root_path, root_sha, root = _read_bound_json(proof["root_verification"], "R6 root verification")
    if (ram_path != R6_REPORT or ram_sha != R6_REPORT_SHA256
            or ram.get("state") != "complete_graphormer_full_phase_resource_measurement_nonformal"
            or ram.get("formal_result") is not False or ram.get("test_used") is not False
            or ram.get("formal_checkpoint_reusable") is not False):
        raise ProtectedLeafError("RAM-06 report is not the registered nonformal full-phase measurement")
    if (root_path != R6_VERIFICATION or root.get("state") != "verified_complete_off_memory_phase_nonformal_not_training_admission"
            or root.get("phase_report_sha256") != ram_sha or root.get("source_commit") != R6_COMMIT
            or not isinstance(root.get("checks"), dict) or not root["checks"]
            or any(value is not True for value in root["checks"].values())):
        raise ProtectedLeafError("root verification does not prove the exact R6 phase report")
    guards = proof["guard_receipts"]
    if not isinstance(guards, Mapping) or set(guards) != {"cpu", "gpu"}:
        raise ProtectedLeafError("resource proof must bind CPU and GPU guard receipts")
    guard_results: dict[str, Any] = {}
    for name, expected_as in (("cpu", 32 * 1024**3), ("gpu", 64 * 1024**4)):
        path, digest, receipt = _read_bound_json(guards[name], f"{name} resource guard")
        if (receipt.get("receipt_type") != "process_boundary_terminal"
                or receipt.get("terminal_state") != "completed" or receipt.get("payload_exit_code") != 0
                or receipt.get("cleanup_verified") is not True
                or receipt.get("sentinel_cleanup_verified") is not True
                or receipt.get("guards_intact") is not True):
            raise ProtectedLeafError(f"{name} resource guard did not complete with intact protections")
        expected_budget = {**MEMORY_BUDGET, "main_as_bytes": expected_as}
        if receipt.get("budget") != expected_budget:
            raise ProtectedLeafError(f"{name} resource guard budget differs from its registered phase budget")
        guard_results[name] = {"path": str(path), "sha256": digest, "terminal_state": "completed",
                               "budget": expected_budget}
    return {
        "authorization": {"path": str(authorization_path), "sha256": authorization_sha},
        "ram06": {"path": str(ram_path), "sha256": ram_sha, "state": ram["state"]},
        "root_verification": {"path": str(root_path), "sha256": root_sha, "state": root["state"]},
        "guard_receipts": guard_results,
    }


def _validate_stage(manifest: Mapping[str, Any], stage_name: str, expected_argv_sha: str,
                    output_path: Path, source_root: Path, runner_output: Path) -> tuple[list[str], dict[str, Any]]:
    if manifest.get("runtime_config", {}).get("model", {}).get("type") != "graphormer":
        raise ProtectedLeafError("registered runner manifest is not the strict A33 Graphormer profile")
    stages = manifest.get("stages")
    matches = [stage for stage in stages if isinstance(stage, Mapping) and stage.get("name") == stage_name]
    if len(matches) != 1 or matches[0].get("gpu") is not True:
        raise ProtectedLeafError("registered leaf must select one GPU stage from the prepared manifest")
    stage = dict(matches[0])
    argv = stage.get("command")
    if (not isinstance(argv, list) or not argv or any(not isinstance(value, str) or "\x00" in value for value in argv)
            or len(argv) < 3):
        raise ProtectedLeafError("manifest GPU-stage argv is malformed")
    encoded = json.dumps(argv, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    actual_argv_sha = hashlib.sha256(encoded).hexdigest()
    if actual_argv_sha != expected_argv_sha:
        raise ProtectedLeafError("stage argv SHA-256 differs from the explicit registration")
    if Path(argv[0]).resolve() != Path(sys.executable).resolve():
        raise ProtectedLeafError("leaf interpreter differs from the adapter runtime")
    expected_script = "alignment_validation.py" if stage_name == "baseline_validation" else "train_align.py"
    if Path(argv[1]).resolve() != (source_root / expected_script).resolve():
        raise ProtectedLeafError("GPU-stage script is outside the allowlisted fixed source worktree")
    if (argv.count("--device") != 1 or argv[argv.index("--device") + 1 : argv.index("--device") + 2] != ["cuda:0"]):
        raise ProtectedLeafError("formal leaf must use the explicit logical device cuda:0")
    if stage_name == "alignment42":
        if ("--formal-fulltrain" not in argv or argv.count("--seed") != 1 or "--seed" not in argv
                or argv[argv.index("--seed") + 1 : argv.index("--seed") + 2] != ["42"]
                or argv.count("--candidate-graph-cache") != 1):
            raise ProtectedLeafError("A33 leaf must use the full seed-42 training command and audited graph cache")
        cache = manifest.get("candidate_graph_cache", {})
        cache_path = cache.get("directory") if isinstance(cache, Mapping) else None
        cache_pos = argv.index("--candidate-graph-cache")
        if (not isinstance(cache_path, str) or argv[cache_pos + 1 : cache_pos + 2] != [cache_path]
                or cache.get("enabled") is not True):
            raise ProtectedLeafError("A33 command graph-cache path differs from its audited manifest binding")
        output_flag = "--save_dir"
    else:
        if "--checkpoint-model-config" not in argv or argv.count("--checkpoint") != 1:
            raise ProtectedLeafError("baseline validation must construct from its bound checkpoint configuration")
        output_flag = "--output"
    if argv.count(output_flag) != 1:
        raise ProtectedLeafError(f"GPU leaf has no registered {output_flag} output")
    observed_output = _absolute_path(argv[argv.index(output_flag) + 1], f"leaf.{output_flag}")
    if observed_output != output_path or not output_path.is_relative_to(runner_output):
        raise ProtectedLeafError("GPU leaf output differs from the new runner output binding")
    if output_path.exists() or output_path.is_symlink():
        raise ProtectedLeafError(f"refusing to overwrite existing GPU leaf output: {output_path}")
    return argv, stage


def _validate_registration(registration: Mapping[str, Any], registration_path: Path,
                           registration_sha256: str) -> dict[str, Any]:
    required = {
        "schema_version", "dispatch_id", "authorization", "source", "runner", "cpu_checks",
        "resource_proof", "leaf", "gpu", "admission_receipt",
    }
    if set(registration) != required or registration.get("schema_version") != SCHEMA_VERSION:
        raise ProtectedLeafError("protected-leaf registration schema is not exact")
    dispatch_id = registration.get("dispatch_id")
    if not isinstance(dispatch_id, str) or DISPATCH_ID.fullmatch(dispatch_id) is None:
        raise ProtectedLeafError("dispatch_id is malformed")
    if not registration_path.is_relative_to(AUDIT_ROOT):
        raise ProtectedLeafError("registration must be stored under the fixed A33 formal audit root")
    source = registration.get("source")
    if not isinstance(source, Mapping) or set(source) != {"root", "commit", "r6_equivalence"}:
        raise ProtectedLeafError("source binding must contain root, commit, and R6 equivalence")
    source_root = _absolute_path(source.get("root"), "source.root")
    source_proof = _check_source_equivalence(source, str(source.get("commit")))
    runner = registration.get("runner")
    runner_fields = {"output_root", "runtime_root", "manifest", "source_config", "runtime_config", "inputs"}
    if not isinstance(runner, Mapping) or set(runner) != runner_fields:
        raise ProtectedLeafError("runner binding schema is incomplete or has unknown fields")
    runner_output = _absolute_path(runner.get("output_root"), "runner.output_root")
    if not runner_output.is_relative_to(STORAGE_ROOT) or not runner_output.is_dir():
        raise ProtectedLeafError("runner.output_root must be an existing run directory under external storage")
    runtime_root = _absolute_path(runner.get("runtime_root"), "runner.runtime_root")
    if (not runtime_root.is_relative_to(STORAGE_ROOT) or runtime_root == STORAGE_ROOT
            or runtime_root == runner_output or runtime_root.is_relative_to(runner_output)
            or runner_output.is_relative_to(runtime_root) or runtime_root.is_symlink()
            or not runtime_root.is_dir()):
        raise ProtectedLeafError("runner.runtime_root must be an existing independent directory under external storage")
    manifest_path, manifest_sha, manifest = _read_bound_json(runner.get("manifest"), "runner manifest")
    if manifest_path != runner_output / "inputs_and_commands.json" or manifest.get("git_commit") != source["commit"]:
        raise ProtectedLeafError("runner manifest path or source commit differs from registration")
    stage_names = [stage.get("name") for stage in manifest.get("stages", []) if isinstance(stage, Mapping)]
    if stage_names != ["import_v15", "import_validation", "baseline_validation", "alignment42"]:
        raise ProtectedLeafError("runner manifest stages differ from the registered prepared A33 path")
    source_config_path, source_config_sha = _record(runner.get("source_config"), "source config")
    if (str(source_config_path) != manifest.get("source_config")
            or source_config_sha != manifest.get("source_config_sha256")):
        raise ProtectedLeafError("source config differs from the frozen runner manifest")
    runtime_config_path, runtime_config_sha = _record(runner.get("runtime_config"), "runtime config")
    if runtime_config_path != runner_output / "runtime_params.yaml":
        raise ProtectedLeafError("runtime config must be the CPU-prepared run/runtime_params.yaml")
    if runner.get("inputs") != manifest.get("inputs"):
        raise ProtectedLeafError("registered input receipts differ from the runner manifest")
    input_records = _walk_input_records(manifest.get("inputs"))
    leaf = registration.get("leaf")
    if not isinstance(leaf, Mapping) or set(leaf) != {"stage", "argv_sha256", "output_path"}:
        raise ProtectedLeafError("leaf binding must name one allowlisted stage, argv SHA, and output path")
    stage_name = leaf.get("stage")
    if stage_name not in CPU_PHASES_BY_STAGE:
        raise ProtectedLeafError("leaf stage is not an allowlisted A33 baseline or training leaf")
    if (manifest.get("runtime_config", {}).get("model", {}).get("type") != "graphormer"
            or manifest.get("runtime_config", {}).get("train", {}).get("align", {}).get("num_workers") != 0):
        raise ProtectedLeafError("runner runtime config is not the strict worker0 Graphormer profile")
    proofs = _verify_cost_and_resource_proofs(registration)
    ram_path = Path(proofs["ram06"]["path"])
    ram_report = json.loads(ram_path.read_text(encoding="utf-8"))
    model_config = manifest.get("runtime_config", {}).get("model")
    if ram_report.get("model_construction_config") != model_config:
        raise ProtectedLeafError("R6 model construction config differs from the registered runner model config")
    argv, stage = _validate_stage(
        manifest, stage_name, _canonical_sha(leaf.get("argv_sha256"), "leaf.argv_sha256"),
        _absolute_path(leaf.get("output_path"), "leaf.output_path"), source_root, runner_output,
    )
    cpu_checks = registration.get("cpu_checks")
    phases = CPU_PHASES_BY_STAGE[stage_name]
    if not isinstance(cpu_checks, Mapping) or set(cpu_checks) != set(phases):
        raise ProtectedLeafError("CPU-check receipts do not match the selected leaf stage")
    verified_cpu: dict[str, Any] = {}
    for phase in phases:
        entry = cpu_checks[phase]
        if not isinstance(entry, Mapping) or set(entry) != {"phase", "sha256"} or entry.get("phase") != phase:
            raise ProtectedLeafError(f"CPU check registration for {phase} is malformed")
        expected_sha = _canonical_sha(entry.get("sha256"), f"cpu_checks.{phase}.sha256")
        receipt_path = runner_output / "cpu_leaf_receipts" / f"{phase}.json"
        _verify_file(receipt_path, expected_sha, f"CPU phase {phase}")
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ProtectedLeafError(f"cannot read CPU receipt {phase}: {error}") from error
        if (receipt.get("state") != "complete" or receipt.get("phase") != phase
                or receipt.get("preflight", {}).get("sha256") != manifest_sha):
            raise ProtectedLeafError(f"CPU receipt {phase} is incomplete or bound to another manifest")
        verified_cpu[phase] = {"path": str(receipt_path), "sha256": expected_sha}
    preflight = json.loads((runner_output / "cpu_leaf_receipts/preflight.json").read_text(encoding="utf-8"))
    generated = preflight.get("generated_artifacts", {}).get("runtime_params.yaml", {})
    if (generated.get("path") != str(runtime_config_path) or generated.get("sha256") != runtime_config_sha):
        raise ProtectedLeafError("runtime config is not the exact generated CPU-preflight artifact")
    if preflight.get("source_binding", {}).get("git_commit") != source["commit"]:
        raise ProtectedLeafError("CPU preflight source binding differs from the clean source worktree")
    gpu = registration.get("gpu")
    expected_gpu = {
        "index": 0, "min_free_mib": 20_000, "max_utilization": 100,
        "poll_seconds": 30, "hold_seconds": 120,
        "claim_root": str(GPU_CLAIM_ROOT),
    }
    if not isinstance(gpu, Mapping) or set(gpu) != set(expected_gpu) | {"uuid"}:
        raise ProtectedLeafError("GPU claim settings must be an exact physical-GPU-0 registration")
    for key, value in expected_gpu.items():
        if gpu.get(key) != value:
            raise ProtectedLeafError(f"GPU setting differs from its fixed value: {key}")
    uuid = gpu.get("uuid")
    if not isinstance(uuid, str) or not re.fullmatch(r"GPU-[0-9A-Fa-f-]{20,}", uuid):
        raise ProtectedLeafError("GPU UUID must be a complete physical GPU UUID")
    claim_root = _absolute_path(gpu["claim_root"], "gpu.claim_root")
    if claim_root != GPU_CLAIM_ROOT or not claim_root.is_dir() or claim_root.is_symlink():
        raise ProtectedLeafError("shared A33 GPU claim root is missing or unsafe")
    receipt_path = _absolute_path(registration.get("admission_receipt"), "admission_receipt")
    if not receipt_path.is_relative_to(AUDIT_ROOT) or receipt_path.exists() or receipt_path.is_symlink():
        raise ProtectedLeafError("admission receipt must be a new file under the A33 formal audit root")
    if registration_path.exists() and sha256_file(registration_path) != registration_sha256:
        raise ProtectedLeafError("registration SHA changed during validation")
    return {
        "dispatch_id": dispatch_id,
        "registration_path": str(registration_path),
        "registration_sha256": registration_sha256,
        "source_root": str(source_root), "source_commit": source["commit"],
        "source_equivalence": source_proof,
        "runner_output_root": str(runner_output), "manifest_path": str(manifest_path),
        "runtime_root": runtime_root,
        "manifest_sha256": manifest_sha, "source_config": {"path": str(source_config_path), "sha256": source_config_sha},
        "runtime_config": {"path": str(runtime_config_path), "sha256": runtime_config_sha},
        "input_records": input_records, "cpu_checks": verified_cpu,
        "resource_proof": proofs, "stage": stage_name, "stage_record": stage,
        "argv": argv, "argv_sha256": leaf["argv_sha256"],
        "output_path": str(_absolute_path(leaf["output_path"], "leaf.output_path")),
        "gpu": dict(gpu), "claim_root": claim_root, "admission_receipt": receipt_path,
    }


def _verify_parent_command(registration_path: Path, registration_sha: str,
                           source_root: Path, memory: Mapping[str, Any],
                           runtime_root: Path, runtime_config: Path,
                           environ: Mapping[str, str] | None = None,
                           cmdline: list[str] | None = None,
                           guard_budget: Mapping[str, int] | None = None) -> dict[str, Any]:
    env = os.environ if environ is None else environ
    if cmdline is None:
        ppid = os.getppid()
        cmdline = Path(f"/proc/{ppid}/cmdline").read_bytes().decode("utf-8").rstrip("\0").split("\0")
    try:
        separator = cmdline.index("--")
        flags = cmdline[:separator]
        wrapper = cmdline[separator + 1 :]
    except ValueError as error:
        raise ProtectedLeafError("payload parent is not the registered memory-budget command") from error

    python = str(Path(sys.executable).resolve())
    budget = MEMORY_BUDGET if guard_budget is None else guard_budget
    if set(budget) != set(MEMORY_BUDGET):
        raise ProtectedLeafError("memory guard budget schema is incomplete")
    mib = 1024**2
    expected_flags = [
        python, str((source_root / "run_with_memory_budget.py").resolve()),
        "--main-as-mib", str(budget["main_as_bytes"] // mib),
        "--main-data-mib", str(budget["main_data_bytes"] // mib),
        "--task-rss-stop-mib", str(budget["task_rss_stop_bytes"] // mib),
        "--min-host-memavailable-mib", str(budget["min_host_available_bytes"] // mib),
        "--max-owned-children", str(budget["max_owned_children"]),
        "--worker-data-mib", str(budget["worker_data_bytes"] // mib), "--output-dir",
    ]
    normalized_flags = list(flags)
    if normalized_flags:
        normalized_flags[0] = str(Path(normalized_flags[0]).resolve())
    if (len(normalized_flags) != len(expected_flags) + 1
            or normalized_flags[:-1] != expected_flags or not normalized_flags[-1].startswith("/")):
        raise ProtectedLeafError("payload parent is not the exact registered A33 memory-budget command")
    memory_output = _absolute_path(normalized_flags[-1], "memory-budget output directory")
    if not memory_output.is_relative_to(STORAGE_ROOT):
        raise ProtectedLeafError("memory-budget output directory is outside external storage")

    runtime_root_env = env.get("SPECEMBEDDING_RUNTIME_ROOT")
    if not runtime_root_env or Path(runtime_root_env).resolve() != runtime_root or not runtime_root.is_dir():
        raise ProtectedLeafError("run_with_storage runtime root differs from its registration binding")
    if (env.get("SPECEMBEDDING_STORAGE_ROOT") != str(STORAGE_ROOT)
            or env.get("SPECEMBEDDING_DATA_ROOT") != str(STORAGE_ROOT)):
        raise ProtectedLeafError("run_with_storage external root environment differs from the fixed project root")
    if env.get("SPECEMBEDDING_CONFIG") != str(runtime_config):
        raise ProtectedLeafError("SPECEMBEDDING_CONFIG differs from the registered runtime config")
    if env.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise ProtectedLeafError("protected wrapper chain must set PYTHONDONTWRITEBYTECODE=1")

    expected_wrapper = [
        python, str((source_root / "run_with_storage.py").resolve()),
        "--storage-root", str(STORAGE_ROOT), "--runtime-root", str(runtime_root), "--",
        python, str((source_root / "run_protected_gpu_leaf.py").resolve()),
        "--registration", str(registration_path), "--registration-sha256", registration_sha,
    ]
    normalized_wrapper = list(wrapper)
    for interpreter_index in (0, 7):
        if len(normalized_wrapper) > interpreter_index:
            normalized_wrapper[interpreter_index] = str(Path(normalized_wrapper[interpreter_index]).resolve())
    if normalized_wrapper != expected_wrapper:
        raise ProtectedLeafError(
            "memory guard must directly wrap Python run_with_storage -> Python registered adapter argv"
        )
    expected_mib = {
        "--main-as-mib": expected_flags[3], "--main-data-mib": expected_flags[5],
        "--task-rss-stop-mib": expected_flags[7], "--min-host-memavailable-mib": expected_flags[9],
        "--max-owned-children": expected_flags[11], "--worker-data-mib": expected_flags[13],
    }
    return {"supervisor_pid": os.getppid(), "runtime_root": str(runtime_root),
            "wrapper": wrapper, "memory_budget_cli": expected_mib}


def _write_exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ProtectedLeafError("admission receipt parent may not be a symlink")
    encoded = (json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def run_protected_leaf(registration_path: str | Path, registration_sha256: str, *,
                       wait_for_any_gpu_fn: Callable[..., Mapping[str, Any]] = wait_for_any_gpu,
                       snapshot_fn: Callable[..., tuple[Mapping[str, Any], str]] = gpu_snapshot,
                       exec_fn: Callable[[str, list[str], Mapping[str, str]], Any] = os.execvpe,
                       pin_pool_fn: Callable[[list[int]], Mapping[str, str]] = pin_pool,
                       environ: Mapping[str, str] | None = None,
                       parent_cmdline: list[str] | None = None,
                       identity: Mapping[str, Any] | None = None,
                       getrlimit: Callable[[int], tuple[int, int]] | None = None) -> dict[str, Any]:
    """Verify a registration, wait/claim physical GPU 0, then directly exec its leaf.

    The injectable callables keep synthetic tests independent of real CUDA/GPU
    state.  The CLI exposes none of these test hooks.
    """
    memory = _check_memory_boundary(MEMORY_BUDGET, environ=environ, getrlimit=getrlimit, identity=identity)
    registration_path = _absolute_path(str(registration_path), "registration path")
    registration_sha256 = _canonical_sha(registration_sha256, "registration sha256")
    if registration_path.is_symlink() or not registration_path.is_file():
        raise ProtectedLeafError("registration must be an existing non-symlink JSON file")
    if sha256_file(registration_path) != registration_sha256:
        raise ProtectedLeafError("registration SHA-256 does not match the explicit CLI binding")
    try:
        registration = json.loads(registration_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ProtectedLeafError(f"cannot read registration: {error}") from error
    if not isinstance(registration, dict):
        raise ProtectedLeafError("registration must be a JSON object")
    validated = _validate_registration(registration, registration_path, registration_sha256)
    parent = _verify_parent_command(registration_path, registration_sha256,
                                    Path(validated["source_root"]), memory,
                                    Path(validated["runtime_root"]),
                                    Path(validated["runtime_config"]["path"]),
                                    environ=environ, cmdline=parent_cmdline)
    pinned = dict(pin_pool_fn([0]))
    if set(pinned) != {"0"} or pinned.get("0") != validated["gpu"]["uuid"]:
        raise ProtectedLeafError("physical GPU 0 UUID changed before admission")
    settings = SimpleNamespace(**CLAIM_SETTINGS)
    owner = {"dispatch_id": validated["dispatch_id"], "pid": os.getpid(),
             "registration_sha256": registration_sha256, "stage": validated["stage"]}

    def before_final_check() -> None:
        if sha256_file(registration_path) != registration_sha256:
            raise ProtectedLeafError("registration changed while waiting for GPU admission")
        _validate_registration(registration, registration_path, registration_sha256)
        _check_memory_boundary(MEMORY_BUDGET, environ=environ, getrlimit=getrlimit, identity=identity)
        _verify_parent_command(registration_path, registration_sha256,
                               Path(validated["source_root"]), memory,
                               Path(validated["runtime_root"]),
                               Path(validated["runtime_config"]["path"]),
                               environ=environ, cmdline=parent_cmdline)

    claim, final_gpu = wait_for_stage_gpu_claim(
        [0], settings, {"0": validated["gpu"]["uuid"]}, validated["claim_root"], owner,
        wait_for_any_gpu_fn=wait_for_any_gpu_fn,
        snapshot_fn=snapshot_fn,
        before_dispatch=before_final_check,
    )
    try:
        if claim.index != 0 or final_gpu.get("uuid") != validated["gpu"]["uuid"]:
            raise ProtectedLeafError("shared GPU claim did not bind physical GPU 0")
        os.set_inheritable(claim.fd, True)
        env = dict(os.environ if environ is None else environ)
        env.update({
            "SPECEMBEDDING_STORAGE_ROOT": str(STORAGE_ROOT),
            "SPECEMBEDDING_DATA_ROOT": str(STORAGE_ROOT),
            "SPECEMBEDDING_RUNTIME_ROOT": str(validated["runtime_root"]),
            "CUDA_VISIBLE_DEVICES": validated["gpu"]["uuid"],
            "SPECEMBEDDING_REQUIRE_CUDA": "1",
            "SPECEMBEDDING_EXPECTED_CUDA_DEVICE": "cuda:0",
            "SPECEMBEDDING_EXPECTED_CUDA_UUID": validated["gpu"]["uuid"],
            "SPECEMBEDDING_CONFIG": validated["runtime_config"]["path"],
        })
        receipt = {
            "schema_version": SCHEMA_VERSION, "state": "exec_issued",
            "dispatch_id": validated["dispatch_id"], "stage": validated["stage"],
            "argv_sha256": validated["argv_sha256"], "argv": validated["argv"],
            "main_identity": memory["identity"], "memory_guard": memory,
            "wrapper": parent, "source_commit": validated["source_commit"],
            "source_equivalence": validated["source_equivalence"],
            "manifest_sha256": validated["manifest_sha256"],
            "source_config": validated["source_config"], "runtime_config": validated["runtime_config"],
            "input_file_count": len(validated["input_records"]),
            "cpu_checks": validated["cpu_checks"], "resource_proof": validated["resource_proof"],
            "gpu": {"index": 0, "uuid": validated["gpu"]["uuid"],
                    "memory_free_mib": final_gpu.get("memory_free_mib"),
                    "utilization_gpu_pct": final_gpu.get("utilization_gpu_pct"),
                    "claim_path": str(claim.path), "claim_fd": claim.fd,
                    "claim_fd_inheritable": os.get_inheritable(claim.fd)},
            "output_path": validated["output_path"],
        }
        if receipt["gpu"]["claim_fd_inheritable"] is not True:
            raise ProtectedLeafError("shared GPU claim descriptor is not inheritable across exec")
        _write_exclusive_json(validated["admission_receipt"], receipt)
        os.chdir(validated["source_root"])
        exec_fn(validated["argv"][0], validated["argv"], env)
        raise ProtectedLeafError("execvpe returned without replacing the protected adapter")
    except BaseException as error:
        if not claim.closed:
            claim.release({**owner, "state": "released_after_adapter_failure", "error": repr(error)})
        raise


__all__ = ["ProtectedLeafError", "SCHEMA_VERSION", "run_protected_leaf"]
