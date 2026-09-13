"""Read-only recovery audit for a run whose post-training audit failed.

The normal optimization audit deliberately accepts only a completed runner
status.  A training process can nevertheless finish and persist all of its
selection artifacts before the runner's final audit raises an error.  This
module is the narrow, explicit escape hatch for that case.  It never edits
the failed run and it does not retry training or model inference.

The recovery receipt is an allowlisted, externally written JSON document.  It
binds the failed run, the wrapper exit and traceback, the selected checkpoint,
and two source roots.  The original source root supplies every normal
``SpecEmbedding`` dependency.  Only the two audit modules are loaded from the
separately pinned audit source root; their dependencies continue to resolve
from the original source root.  This keeps source paths recorded by the A22
refresh receipts unchanged while allowing a fixed audit-only repair.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

TRAINING_SOURCE_COMMIT = "9f7d4fad8db694569b1ae2fd59d4e74aad49d873"
RECOVERY_SCHEMA_VERSION = 1
EXPECTED_STAGE_NAMES = ["import_v15", "import_validation", "baseline_validation", "alignment42"]
EXPECTED_TRAIN_QUERIES = 194119
EXPECTED_VAL_QUERIES = 19423
EXPECTED_STOP_EPOCH = 33
EXPECTED_BEST_EPOCH = 28

_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_AUDIT_MODULES = {
    "SpecEmbedding.utils.optimization_audit_recovery": Path("SpecEmbedding/utils/optimization_audit_recovery.py"),
    "SpecEmbedding.utils.optimization_audit": Path("SpecEmbedding/utils/optimization_audit.py"),
    "SpecEmbedding.utils.score_pool_audit": Path("SpecEmbedding/utils/score_pool_audit.py"),
}
_AUDIT_SOURCE_FILES = (*_AUDIT_MODULES.values(), Path("audit_alignment_optimization.py"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _absolute(value: Any, name: str) -> Path:
    _require(isinstance(value, str) and value, f"{name} must be a non-empty path")
    path = Path(value).expanduser()
    _require(path.is_absolute(), f"{name} must be absolute")
    return path.resolve()


def _sha(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _HEX64.fullmatch(value) is not None,
             f"{name} must be a lowercase SHA-256 digest")
    return value


def _commit(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _HEX40.fullmatch(value) is not None,
             f"{name} must be a lowercase commit SHA")
    return value


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read {name}: {path}") from error
    _require(isinstance(value, dict), f"{name} must contain a JSON object")
    return value


def _recorded_file(record: Any, name: str, *, expected_path: Path | None = None) -> tuple[Path, str]:
    _require(isinstance(record, Mapping), f"{name} file record is missing")
    path = _absolute(record.get("path"), f"{name} path")
    if expected_path is not None:
        _require(path == expected_path.resolve(), f"{name} path is not bound to the run")
    expected_sha = _sha(record.get("sha256"), f"{name} SHA")
    _require(path.is_file() and sha256_file(path) == expected_sha, f"{name} changed or is missing")
    return path, expected_sha


def _inside(path: Path, root: Path, name: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{name} is outside its pinned source root: {path}") from error


def _source_files(source: Any, name: str, *, required: set[Path] | None = None) -> tuple[Path, str, dict[str, str]]:
    _require(isinstance(source, Mapping), f"{name} binding is missing")
    root = _absolute(source.get("root"), f"{name} root")
    _require(root.is_dir(), f"{name} root is missing: {root}")
    commit = _commit(source.get("commit"), f"{name} commit")
    files = source.get("files_sha256")
    _require(isinstance(files, Mapping) and files, f"{name} files_sha256 must be non-empty")
    observed: dict[str, str] = {}
    for raw_path, raw_sha in files.items():
        path = _absolute(raw_path, f"{name} source file path")
        _inside(path, root, name)
        _require(str(path) == raw_path, f"{name} source file path must be canonical")
        digest = _sha(raw_sha, f"{name} source file SHA")
        _require(path.is_file() and sha256_file(path) == digest,
                 f"{name} source file changed or is missing: {path}")
        _require(_git_blob_sha(root, commit, path) == digest,
                 f"{name} source file does not match its pinned commit: {path}")
        observed[str(path)] = digest
    if required is not None:
        for relative in required:
            path = (root / relative).resolve()
            _require(str(path) in observed, f"{name} does not pin required source file: {path}")
    return root, commit, observed


def _git_head(root: Path, name: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{name} root is not a readable git checkout: {root}") from error
    value = completed.stdout.strip()
    _require(_HEX40.fullmatch(value) is not None, f"{name} git HEAD is invalid")
    return value


def _assert_git_clean(root: Path, name: str) -> None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{name} root is not a readable git checkout: {root}") from error
    _require(not completed.stdout.strip(), f"{name} root must be clean before/after source import: {root}")


def _git_blob_sha(root: Path, commit: str, path: Path) -> str:
    relative = path.relative_to(root).as_posix()
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "show", f"{commit}:{relative}"],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{path} is not present in pinned source commit {commit}") from error
    return hashlib.sha256(completed.stdout).hexdigest()


def _validate_source_bindings(evidence: Mapping[str, Any]) -> dict[str, Any]:
    training_root, training_commit, training_files = _source_files(
        evidence.get("training_source"),
        "training source",
        required={Path("run_massspecgym_v15.py"), Path("run_with_storage.py"),
                  Path("alignment_validation.py"), Path("train_align.py")},
    )
    _require(training_commit == TRAINING_SOURCE_COMMIT,
             "training source commit differs from the fixed A22 source")
    _require(_git_head(training_root, "training source") == training_commit,
             "training source checkout HEAD differs from the recovery binding")

    audit_root, audit_commit, audit_files = _source_files(
        evidence.get("audit_source"),
        "audit source",
        required=_AUDIT_SOURCE_FILES,
    )
    _require(audit_root != training_root, "audit source must be a separate fixed checkout")
    _require(_git_head(audit_root, "audit source") == audit_commit,
             "audit source checkout HEAD differs from the recovery binding")
    return {
        "training_source": {"root": str(training_root), "commit": training_commit, "files_sha256": training_files},
        "audit_source": {"root": str(audit_root), "commit": audit_commit, "files_sha256": audit_files},
    }


def _validate_trace(log_path: Path) -> None:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise ValueError(f"Cannot read formal launcher log: {log_path}") from error
    required = (
        "START alignment42",
        "Traceback (most recent call last):",
        "run_massspecgym_v15.py",
        "audit_alignment",
        "score_pool_audit.py",
        "_audit_refreshes",
        "ValueError: Source model-state logit_scale differs from the recorded score scale",
    )
    for fragment in required:
        _require(fragment in text, f"formal launcher log does not prove the expected post-training audit failure: {fragment}")
    _require(text.index("START alignment42") < text.index("Traceback (most recent call last):"),
             "alignment42 traceback is not after the training stage start")


def _validate_failed_run(run: Path, evidence: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    _require(evidence.get("run") == str(run), "recovery evidence is bound to another run")
    status_path, status_sha = _recorded_file(
        evidence.get("status"), "original status", expected_path=run / "status.json"
    )
    manifest_path, manifest_sha = _recorded_file(
        evidence.get("manifest"), "run manifest", expected_path=run / "inputs_and_commands.json"
    )
    exit_path, exit_sha = _recorded_file(evidence.get("formal_exit"), "formal exit")
    log_path, log_sha = _recorded_file(evidence.get("launcher_log"), "formal launcher log")
    selection_path, selection_sha = _recorded_file(
        evidence.get("selection"), "alignment selection",
        expected_path=run / "alignment42_topk256" / "alignment_selection.json",
    )
    best_path, best_sha = _recorded_file(
        evidence.get("best_checkpoint"), "best checkpoint",
        expected_path=run / "alignment42_topk256" / "best_model_stage2.pth",
    )
    final_path, final_sha = _recorded_file(
        evidence.get("final_checkpoint"), "final checkpoint",
        expected_path=run / "alignment42_topk256" / "final_aligned_model.pth",
    )
    _require(not exit_path.is_relative_to(run) and not log_path.is_relative_to(run),
             "formal exit/log cannot be artifacts inside the failed run")

    status = _read_json(status_path, "original status")
    _require(status.get("state") == "failed_or_interrupted",
             "recovery requires the original failed_or_interrupted status")
    stages = status.get("stages")
    _require(isinstance(stages, list) and [stage.get("name") for stage in stages] == EXPECTED_STAGE_NAMES,
             "recovery status has an unexpected stage sequence")
    _require(all(stage.get("state") == "complete" for stage in stages[:3])
             and stages[-1].get("state") == "failed_or_interrupted",
             "only the final alignment42 stage may be failed")
    _require(status.get("error") == "ValueError('Source model-state logit_scale differs from the recorded score scale')",
             "original status does not preserve the exact post-training audit error")

    manifest = _read_json(manifest_path, "run manifest")
    _require(manifest.get("git_commit") == source["training_source"]["commit"],
             "run manifest source commit differs from the fixed training source")
    training_root = Path(source["training_source"]["root"])
    for stage in stages:
        command = stage.get("command")
        if command is None:
            continue
        _require(isinstance(command, list), "stage command receipt is invalid")
        scripts = [Path(item).resolve() for item in command
                   if isinstance(item, str) and item.endswith(".py") and Path(item).is_absolute()]
        _require(scripts and all(path.is_relative_to(training_root) for path in scripts),
                 "stage command imports a source file outside the pinned training root")

    formal_exit = _read_json(exit_path, "formal exit")
    _require(formal_exit.get("state") == "formal_a22_child_exit"
             and formal_exit.get("status") == "failed"
             and formal_exit.get("returncode") == 1
             and formal_exit.get("formal_output_exists") is True,
             "formal exit does not prove the failed A22 wrapper output")
    _require(formal_exit.get("source_git_commit") == source["training_source"]["commit"],
             "formal exit source commit differs from the fixed training source")
    formal_sources = formal_exit.get("source_files_sha256")
    training_sources = source["training_source"]["files_sha256"]
    _require(isinstance(formal_sources, Mapping) and formal_sources,
             "formal exit source file fingerprints are missing")
    _require(all(isinstance(path, str) and training_sources.get(str(Path(path).resolve())) == digest
                 for path, digest in formal_sources.items()),
             "formal exit source file fingerprints differ from the pinned training source")
    wrapper_argv = formal_exit.get("wrapper_argv")
    _require(isinstance(wrapper_argv, list)
             and any(Path(item).resolve() == Path(source["training_source"]["root"]) / "run_with_storage.py"
                     for item in wrapper_argv if isinstance(item, str))
             and any(Path(item).resolve() == Path(source["training_source"]["root"]) / "run_massspecgym_v15.py"
                     for item in wrapper_argv if isinstance(item, str)),
             "formal exit wrapper_argv does not identify the fixed A22 wrapper and runner")
    formal_argv = formal_exit.get("formal_argv")
    _require(isinstance(formal_argv, list)
             and any(Path(item).resolve() == Path(source["training_source"]["root"]) / "run_massspecgym_v15.py"
                     for item in formal_argv if isinstance(item, str)),
             "formal exit formal_argv does not identify the fixed A22 runner")
    for key in ("wrapper_argv", "formal_argv"):
        argv = formal_exit[key]
        _require("--output-root" in argv and len(argv) > argv.index("--output-root") + 1
                 and Path(argv[argv.index("--output-root") + 1]).resolve() == run,
                 f"formal exit {key} is not bound to this run output")

    _validate_trace(log_path)

    selection = _read_json(selection_path, "alignment selection")
    stage = selection.get("stages", {}).get("stage2")
    fulltrain = selection.get("fulltrain_audit")
    _require(isinstance(stage, Mapping) and isinstance(fulltrain, Mapping),
             "alignment selection lacks stage2/fulltrain evidence")
    _require(selection.get("seed") == 42 and str(selection.get("device", "")).startswith("cuda:"),
             "alignment selection seed/device binding is invalid")
    _require(fulltrain.get("formal_fulltrain") is True
             and fulltrain.get("dataset_version") == "1.5"
             and fulltrain.get("expected_epoch_counts") == {
                 "train": EXPECTED_TRAIN_QUERIES, "val": EXPECTED_VAL_QUERIES
             }, "alignment selection is not the pinned full MassSpecGym training")
    _require(stage.get("stop_epoch") == EXPECTED_STOP_EPOCH
             and stage.get("best_epoch") == EXPECTED_BEST_EPOCH
             and stage.get("early_stopped") is True
             and stage.get("patience") == 5
             and stage.get("metric_for_best") == "validation_top1_then_mrr"
             and stage.get("configured_epochs") == 100,
             "alignment selection does not satisfy the recorded 33-epoch early-stop rule")
    history = stage.get("retrieval_history")
    epochs = fulltrain.get("epochs")
    _require(isinstance(history, list)
             and [item.get("epoch") for item in history] == list(range(1, EXPECTED_STOP_EPOCH + 1)),
             "alignment retrieval history is not the complete 33-epoch trajectory")
    _require(isinstance(epochs, list)
             and [item.get("epoch") for item in epochs] == list(range(1, EXPECTED_STOP_EPOCH + 1))
             and all(item.get("train") == EXPECTED_TRAIN_QUERIES and item.get("val") == EXPECTED_VAL_QUERIES
                     for item in epochs),
             "fulltrain audit does not cover every query in all 33 epochs")
    return {
        "status": {"path": str(status_path), "sha256": status_sha, "state": status["state"]},
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "formal_exit": {"path": str(exit_path), "sha256": exit_sha},
        "launcher_log": {"path": str(log_path), "sha256": log_sha},
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "best_checkpoint": {"path": str(best_path), "sha256": best_sha},
        "final_checkpoint": {"path": str(final_path), "sha256": final_sha},
        "selection_summary": {
            "best_epoch": stage["best_epoch"], "stop_epoch": stage["stop_epoch"],
            "early_stopped": stage["early_stopped"], "full_epoch_counts": fulltrain["expected_epoch_counts"],
        },
    }


def validate_recovery_evidence(run: str | Path, evidence: str | Path) -> dict[str, Any]:
    """Validate one external recovery evidence file and return its gate binding."""

    run = Path(run).expanduser().resolve()
    evidence_path = Path(evidence).expanduser().resolve()
    _require(run.is_dir(), f"run directory is missing: {run}")
    _require(evidence_path.is_file(), f"recovery evidence is missing: {evidence_path}")
    _require(not evidence_path.is_relative_to(run), "recovery evidence must be external to the failed run")
    evidence_sha = sha256_file(evidence_path)
    document = _read_json(evidence_path, "recovery evidence")
    _require(document.get("schema_version") == RECOVERY_SCHEMA_VERSION,
             "unsupported recovery evidence schema")
    source = _validate_source_bindings(document)
    bindings = _validate_failed_run(run, document, source)
    return {
        "authorization": "posttrainrecover",
        "run": str(run),
        "evidence": {"path": str(evidence_path), "sha256": evidence_sha},
        "records": bindings,
        "sources": source,
    }


def _assert_recovery_binding_unchanged(binding: Mapping[str, Any]) -> None:
    records = binding["records"]
    for name in ("status", "manifest", "formal_exit", "launcher_log", "selection", "best_checkpoint", "final_checkpoint"):
        record = records[name]
        _require(sha256_file(Path(record["path"])) == record["sha256"],
                 f"recovery {name} changed during completion audit")
    evidence = binding["evidence"]
    _require(sha256_file(Path(evidence["path"])) == evidence["sha256"],
             "recovery evidence changed during completion audit")
    for source in binding["sources"].values():
        for path, digest in source["files_sha256"].items():
            _require(sha256_file(Path(path)) == digest,
                     f"recovery source file changed during completion audit: {path}")


@contextmanager
def _source_import_context(training_root: Path, audit_root: Path) -> Iterator[dict[str, Any]]:
    """Load one original package and the allowlisted audit modules in a clean context."""

    _assert_git_clean(training_root, "training source")
    _assert_git_clean(audit_root, "audit source")
    saved_modules = {name: module for name, module in sys.modules.items()
                     if name == "SpecEmbedding" or name.startswith("SpecEmbedding.")}
    saved_path = list(sys.path)
    try:
        for name in list(saved_modules):
            sys.modules.pop(name, None)
        package_path = training_root / "SpecEmbedding" / "__init__.py"
        _require(package_path.is_file(), f"training source package is missing: {package_path}")
        package_spec = importlib.util.spec_from_file_location(
            "SpecEmbedding", package_path, submodule_search_locations=[str(package_path.parent)]
        )
        _require(package_spec is not None and package_spec.loader is not None,
                 "cannot construct the fixed training source package loader")
        package = importlib.util.module_from_spec(package_spec)
        sys.modules["SpecEmbedding"] = package
        package_spec.loader.exec_module(package)
        sys.path.insert(0, str(training_root))

        loaded: dict[str, Any] = {}
        for name, relative in _AUDIT_MODULES.items():
            path = audit_root / relative
            spec = importlib.util.spec_from_file_location(name, path)
            _require(spec is not None and spec.loader is not None,
                     f"cannot construct the fixed audit source loader: {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        yield loaded
    finally:
        for name in list(sys.modules):
            if name == "SpecEmbedding" or name.startswith("SpecEmbedding."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        _assert_git_clean(training_root, "training source")
        _assert_git_clean(audit_root, "audit source")


def _audit_with_pinned_sources(run: Path, recovery_binding: Mapping[str, Any]) -> dict[str, Any]:
    source = recovery_binding["sources"]
    training_root = Path(source["training_source"]["root"])
    audit_root = Path(source["audit_source"]["root"])
    with _source_import_context(training_root, audit_root) as modules:
        result = modules["SpecEmbedding.utils.optimization_audit"].audit_optimization_run(
            run, recovery_evidence_path=recovery_binding["evidence"]["path"]
        )
        # The audit function returns only data.  Verify that every persisted
        # implementation path belongs to the original source root before the
        # context is torn down; this is the path-preservation guarantee.
        artifact_paths = result.get("artifact_sha256", {})
        _require(isinstance(artifact_paths, Mapping), "completion audit omitted its artifact hashes")
        source_paths = [Path(path).resolve() for path in artifact_paths if str(path).endswith(".py")]
        _require(source_paths and all(path.is_relative_to(training_root) for path in source_paths),
                 "completion audit imported a training/refresh module outside the fixed source root")
        result["audit_source_sha256"] = {
            str((audit_root / relative).resolve()): sha256_file(audit_root / relative)
            for relative in _AUDIT_SOURCE_FILES
        }
        result["training_source_root"] = str(training_root)
    return result


def recover_post_training_audit(run: str | Path, output: str | Path, evidence: str | Path) -> dict[str, Any]:
    """Perform the explicit post-training recovery audit and write one receipt."""

    run = Path(run).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    evidence_path = Path(evidence).expanduser().resolve()
    _require(run.is_dir(), f"run directory is missing: {run}")
    _require(not output.exists(), "Refusing an existing recovery audit output")
    _require(evidence_path.is_file(), f"recovery evidence is missing: {evidence_path}")
    _require(not evidence_path.is_relative_to(run), "recovery evidence must be external to the failed run")
    _require(not output.is_relative_to(run), "recovery audit output must be external to the failed run")
    _require(not output.is_relative_to(Path.home()), "recovery audit output must use external storage, not the home directory")
    recovery_binding = validate_recovery_evidence(run, evidence_path)
    # The status file is deliberately checked again after source validation so
    # a concurrent edit cannot turn a failed receipt into an unbound success.
    result = _audit_with_pinned_sources(run, recovery_binding)
    _require(result.get("state") == "complete_validation_audit",
             "full completion audit did not produce complete_validation_audit")
    _assert_recovery_binding_unchanged(recovery_binding)
    artifact_sha256 = result.setdefault("artifact_sha256", {})
    artifact_sha256[recovery_binding["evidence"]["path"]] = recovery_binding["evidence"]["sha256"]
    for name in ("status", "manifest", "formal_exit", "launcher_log", "selection", "best_checkpoint", "final_checkpoint"):
        record = recovery_binding["records"][name]
        artifact_sha256[record["path"]] = record["sha256"]
    for source_record in recovery_binding["sources"].values():
        for path, digest in source_record["files_sha256"].items():
            artifact_sha256[path] = digest
    result.update({
        "state": "complete_validation_audit",
        "runner_state": "runner_failed",
        "recovery_kind": "posttrainrecover",
        "original_status": recovery_binding["records"]["status"],
        "recovery_evidence": recovery_binding["evidence"],
        "recovery_bindings": recovery_binding,
        "limits": [*result.get("limits", []),
                   "Recovery preserves the original runner_failed status; it does not make the runner complete.",
                   "Only the explicit post-training recovery evidence path can authorize this audit."]
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return result


__all__ = ["recover_post_training_audit", "sha256_file", "validate_recovery_evidence"]
