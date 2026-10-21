"""Run the isolated A33 completion audit against an immutable producer run."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import resource
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
PRODUCER_COMMIT = "e9130a84536ce029e05b5c16d062dafa1d984182"
RESTART_PRODUCER_COMMIT = "829e6aa06eb2a44d5d4d1cd8915af99b0bc13d3b"
PIDFD_RESTART_PRODUCER_COMMIT = "7412b7def52e9f7887a2eba380b342e5f6ca81bd"
R6_COMMIT = "45164baba1918f084d5568393d0a202f89232713"
GPU_UUID = "GPU-3a8a9017-988b-89b5-996c-9b353bb953f8"
AUDIT_DIRECTORY = Path("audits/optimization_a33_formal_20261020")
RESTART_AUDIT_DIRECTORY = AUDIT_DIRECTORY / "restart_after_proc_fix_20261021"
PIDFD_RESTART_AUDIT_DIRECTORY = AUDIT_DIRECTORY / "restart_after_pidfd_fix_20261022"
GUARD_FIX_FILE = "SpecEmbedding/utils/task_memory_budget.py"
OLD_GUARD_SHA256 = "8f82465af579c91887548be7ec094bdec7011215029e4888904340ed5cf4bcf6"
RESTART_GUARD_SHA256 = "09c3d572318bd2fe97f939944723ce4c292871ea132bd78964b3a0d0e9360f6c"
PIDFD_RESTART_GUARD_SHA256 = "d694a440a0d4252af99269b0611dffe47c70dbd8f08594f832263b2cd3be7e49"
RESTART_GUARD_FIX_SHA256 = "683a84b3210ebf2ca305172d552d7c39355b2625f5c29f10c6fcbb0ac4503b6e"
RESTART_R6_EQUIVALENCE_SHA256 = "d085a519b4afe1561d27fa58058160265ffede3941e0bbbac61e4f82c267e425"
PIDFD_RESTART_GUARD_FIX_SHA256 = "8bd25b03549958a71f8a93a0fc2ea5dd27f19fdfb67a2389d26655e666710abe"
PIDFD_RESTART_R6_EQUIVALENCE_SHA256 = "fa39c8c0bdc439dcbf03682a2980ad1b6f52a746d498a1891adc1840483cdfbc"
RESTART_R6_PURPOSE = (
    "reuse R6 model resource evidence for unchanged forward, backward, graph, sampling and evaluation code; "
    "actual guard separately repaired"
)
RESTART_R6_EXCEPTIONS = (
    "run_massspecgym_v15.py: same reviewed formal orchestration/cache binding as original e913 producer",
    "new protected GPU admission entry/helper: unchanged from original e913 producer",
    "task_memory_budget.py: explicit separately validated ESRCH guard-only repair; not a forward dependency",
)
PIDFD_RESTART_R6_EXCEPTIONS = (
    "run_massspecgym_v15.py: same reviewed formal orchestration/cache binding as original e913 producer",
    "new protected GPU admission entry/helper: unchanged from original e913 producer",
    "task_memory_budget.py: explicit separately validated stat/pidfd disappearance race repair; not a forward dependency",
)
ORIGINAL_R6_EXCEPTIONS = (
    "run_massspecgym_v15.py: reviewed formal orchestration/cache binding only",
    "new protected GPU admission entry and helper: reviewed separately",
)
GUARD_FIX_SEMANTIC_CHANGE = (
    "Map ESRCH while reading proc stat to ProcessGone; no other errors, budgets, topology or cleanup changed"
)
GUARD_FIX_ROOT_VALIDATION = "44 tests/test_task_memory_budget.py passed; Ruff and git diff --check passed"
PIDFD_GUARD_FIX_SEMANTIC_CHANGE = (
    "Reverify original identity on pidfd open/probe/signal ESRCH; only proven exited/reused/zombie identities "
    "are gone; permissions and I/O errors still fail closed"
)
PIDFD_GUARD_FIX_ROOT_VALIDATION = (
    "59 tests/test_task_memory_budget.py passed; Ruff and git diff --check passed"
)
CPU_CHECK_PHASES = (
    "preflight", "import_v15", "import_validation", "check_before_baseline",
    "audit_baseline", "check_before_alignment",
)
CPU_BUDGET = {
    "main_as_bytes": 32 * 1024**3,
    "main_data_bytes": 16 * 1024**3,
    "task_rss_stop_bytes": 24 * 1024**3,
    "min_host_available_bytes": 321 * 1024**3,
    "max_owned_children": 4,
    "worker_data_bytes": 8 * 1024**3,
}
TRAINING_BUDGET = {
    "main_as_bytes": 64 * 1024**4,
    "main_data_bytes": 16 * 1024**3,
    "task_rss_stop_bytes": 24 * 1024**3,
    "min_host_available_bytes": 321 * 1024**3,
    "max_owned_children": 4,
    "worker_data_bytes": 8 * 1024**3,
}
AUDIT_SOURCE_FILES = {
    "SpecEmbedding/utils/candidate_training.py",
    "SpecEmbedding/utils/optimization_audit.py",
    "run_massspecgym_v15.py",
}
NEW_LEAF_FILE = "run_a33_completion_leaf.py"
NEW_AUDIT_ONLY_FILES = {NEW_LEAF_FILE, "SpecEmbedding/utils/a33_completion_leaf.py"}
SHA256_CHARS = frozenset("0123456789abcdef")


class CompletionLeafError(RuntimeError):
    """The producer, auditor, or protected audit launch did not verify."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CompletionLeafError(message)


def _producer_profile(commit: str) -> dict[str, Any]:
    if commit == PRODUCER_COMMIT:
        return {
            "name": "original_formal_run",
            "commit": PRODUCER_COMMIT,
            "audit_directory": AUDIT_DIRECTORY,
            "r6_current_commit": PRODUCER_COMMIT,
            "r6_receipt_sha256": None,
            "r6_purpose": None,
            "r6_exceptions": ORIGINAL_R6_EXCEPTIONS,
            "r6_file_count": None,
            "guard_fix": None,
            "live_start_states": ("R",),
            "guard_fix_exception": False,
        }
    restarted_profiles = {
        RESTART_PRODUCER_COMMIT: {
            "name": "restart_after_proc_fix_20261021",
            "audit_directory": RESTART_AUDIT_DIRECTORY,
            "live_start_states": ("R",),
            "r6_receipt_sha256": RESTART_R6_EQUIVALENCE_SHA256,
            "r6_exceptions": RESTART_R6_EXCEPTIONS,
            "guard_fix": {
                "receipt_sha256": RESTART_GUARD_FIX_SHA256,
                "receipt_state": "verified_exact_esrch_guard_fix_only",
                "parent_commit": PRODUCER_COMMIT,
                "main_fix_commit": "6a67516",
                "before_sha256": OLD_GUARD_SHA256,
                "after_sha256": RESTART_GUARD_SHA256,
                "semantic_change": GUARD_FIX_SEMANTIC_CHANGE,
                "root_validation": GUARD_FIX_ROOT_VALIDATION,
                "prior_failure": AUDIT_DIRECTORY / "root_alignment_failure_verification_01.json",
                "history": (
                    ("r6_sha256", R6_COMMIT, OLD_GUARD_SHA256),
                    ("original_producer_sha256", PRODUCER_COMMIT, OLD_GUARD_SHA256),
                    ("restart_producer_sha256", RESTART_PRODUCER_COMMIT, RESTART_GUARD_SHA256),
                ),
            },
        },
        PIDFD_RESTART_PRODUCER_COMMIT: {
            "name": "restart_after_pidfd_fix_20261022",
            "audit_directory": PIDFD_RESTART_AUDIT_DIRECTORY,
            "live_start_states": ("R", "S", "D"),
            "r6_receipt_sha256": PIDFD_RESTART_R6_EQUIVALENCE_SHA256,
            "r6_exceptions": PIDFD_RESTART_R6_EXCEPTIONS,
            "guard_fix": {
                "receipt_sha256": PIDFD_RESTART_GUARD_FIX_SHA256,
                "receipt_state": "verified_exact_pidfd_guard_fix_only",
                "parent_commit": RESTART_PRODUCER_COMMIT,
                "main_fix_commit": "edb9f43",
                "before_sha256": RESTART_GUARD_SHA256,
                "after_sha256": PIDFD_RESTART_GUARD_SHA256,
                "semantic_change": PIDFD_GUARD_FIX_SEMANTIC_CHANGE,
                "root_validation": PIDFD_GUARD_FIX_ROOT_VALIDATION,
                "prior_failure": RESTART_AUDIT_DIRECTORY / "baseline_root_failure_verification_01.json",
                "history": (
                    ("r6_sha256", R6_COMMIT, OLD_GUARD_SHA256),
                    ("original_producer_sha256", PRODUCER_COMMIT, OLD_GUARD_SHA256),
                    ("parent_producer_sha256", RESTART_PRODUCER_COMMIT, RESTART_GUARD_SHA256),
                    ("restart_producer_sha256", PIDFD_RESTART_PRODUCER_COMMIT, PIDFD_RESTART_GUARD_SHA256),
                ),
            },
        },
    }
    profile = restarted_profiles.get(commit)
    if profile is None:
        raise CompletionLeafError("producer commit is not an explicitly supported A33 source")
    return {
        "commit": commit,
        "audit_directory": profile["audit_directory"],
        "r6_current_commit": commit,
        "r6_receipt_sha256": profile["r6_receipt_sha256"],
        "r6_purpose": RESTART_R6_PURPOSE,
        "r6_exceptions": profile["r6_exceptions"],
        "r6_file_count": 207,
        "guard_fix": profile["guard_fix"],
        "live_start_states": profile["live_start_states"],
        "guard_fix_exception": True,
        "name": profile["name"],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_value(value: Any, label: str) -> str:
    _require(isinstance(value, str) and len(value) == 64 and not set(value) - SHA256_CHARS,
             f"{label} must be a lowercase SHA-256")
    return value


def _absolute_path(value: str | Path, label: str, *, must_exist: bool) -> Path:
    raw = str(value)
    _require(raw and "\x00" not in raw, f"{label} must be a concrete path")
    path = Path(raw).expanduser()
    _require(path.is_absolute(), f"{label} must be absolute")
    _require(not path.is_symlink(), f"{label} may not be a symlink")
    try:
        resolved = path.resolve(strict=must_exist)
    except FileNotFoundError as error:
        raise CompletionLeafError(f"{label} does not exist: {path}") from error
    except OSError as error:
        raise CompletionLeafError(f"{label} cannot be resolved: {error}") from error
    if must_exist:
        _require(resolved.exists(), f"{label} does not exist: {resolved}")
    return resolved


def _read_json(path: Path, *, expected_sha256: str | None = None, max_bytes: int = 64 * 1024**2) -> dict[str, Any]:
    _require(not path.is_symlink() and path.is_file(), f"JSON evidence is missing or a symlink: {path}")
    if expected_sha256 is not None:
        _require(_sha256_file(path) == expected_sha256, f"JSON evidence SHA-256 changed: {path}")
    _require(path.stat().st_size <= max_bytes, f"JSON evidence exceeds its size bound: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CompletionLeafError(f"cannot read JSON evidence {path}: {error}") from error
    _require(isinstance(value, dict), f"JSON evidence must contain an object: {path}")
    return value


def _git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True,
            text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise CompletionLeafError(f"cannot inspect source worktree {root}: {error}") from error
    return result.stdout.strip()


def _git_blob_sha256(root: Path, commit: str, relative_path: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "show", f"{commit}:{relative_path}"],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise CompletionLeafError(
            f"cannot inspect {relative_path} in source commit {commit}: {error}"
        ) from error
    return hashlib.sha256(result.stdout).hexdigest()


def _verify_restart_guard_git_binding(producer_root: Path, producer_commit: str) -> dict[str, str]:
    if producer_commit not in {RESTART_PRODUCER_COMMIT, PIDFD_RESTART_PRODUCER_COMMIT}:
        return {}
    profile = _producer_profile(producer_commit)
    guard_fix = profile["guard_fix"]
    if guard_fix is None:
        return {}
    verified: dict[str, str] = {}
    for key, commit, expected_sha in guard_fix["history"]:
        observed_sha = _git_blob_sha256(producer_root, commit, GUARD_FIX_FILE)
        _require(observed_sha == expected_sha,
                 "producer guard source does not match the separately verified guard-only repair")
        verified[key] = observed_sha
    return verified


def _verify_restart_guard_receipt(
    audit_root: Path,
    storage_root: Path,
    r6_receipt: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> tuple[Path, str, dict[str, Any]]:
    guard_fix = profile["guard_fix"]
    _require(isinstance(guard_fix, Mapping), "producer profile has no guard-fix proof binding")
    binding = r6_receipt.get("guard_fix")
    expected_path = audit_root / "guard_fix_source_verification_01.json"
    _require(isinstance(binding, Mapping) and set(binding) == {"path", "sha256"}
             and _absolute_path(binding.get("path"), "guard-fix source receipt", must_exist=True)
             == expected_path,
             "restart R6 proof does not bind its separate guard-fix receipt")
    digest = _sha256_value(binding.get("sha256"), "guard-fix source receipt SHA-256")
    _require(digest == guard_fix["receipt_sha256"],
             "guard-fix source receipt SHA-256 differs from the verified producer artifact")
    receipt = _read_json(expected_path, expected_sha256=digest, max_bytes=1024**2)
    prior_failure = (storage_root / guard_fix["prior_failure"]).resolve()
    expected = {
        "state": guard_fix["receipt_state"],
        "producer_commit": profile["commit"],
        "parent_producer_commit": guard_fix["parent_commit"],
        "main_fix_commit": guard_fix["main_fix_commit"],
        "guard_file": GUARD_FIX_FILE,
        "before_sha256": guard_fix["before_sha256"],
        "after_sha256": guard_fix["after_sha256"],
        "semantic_change": guard_fix["semantic_change"],
        "root_validation": guard_fix["root_validation"],
        "forward_model_training_and_evaluation_source_changed": False,
        "no_prior_model_weights_reused": True,
        "prior_failure": str(prior_failure),
    }
    _require(set(receipt) == set(expected)
             and all(receipt.get(key) == value for key, value in expected.items()),
             "guard-fix receipt does not prove the exact tested producer repair")
    _require(prior_failure.is_file() and not prior_failure.is_symlink(),
             "guard-fix receipt does not point to the retained prior failure verification")
    return expected_path, digest, receipt


def _verify_r6_equivalence_receipt(
    audit_root: Path,
    storage_root: Path,
    binding: Any,
    profile: Mapping[str, Any],
    expected_source_root: Path,
) -> tuple[Path, str, dict[str, Any], dict[str, Any] | None]:
    expected_path = audit_root / "source_equivalence_01.json"
    _require(isinstance(binding, Mapping) and set(binding) == {"path", "sha256"}
             and _absolute_path(binding.get("path"), "registered R6 equivalence receipt", must_exist=True)
             == expected_path,
             "registration R6 equivalence receipt path is not the fixed A33 source proof")
    digest = _sha256_value(binding.get("sha256"), "registered R6 equivalence SHA-256")
    guard_fix = profile["guard_fix"]
    if guard_fix is not None:
        _require(digest == profile["r6_receipt_sha256"],
                 "restart R6 source-equivalence SHA-256 differs from the verified artifact")
    receipt = _read_json(expected_path, expected_sha256=digest, max_bytes=1024**2)
    files = receipt.get("files")
    expected_fields = {"r6_sha256", "current_sha256", "identical"}
    _require(receipt.get("state") == "verified_runtime_source_equivalence"
             and receipt.get("previous_commit") == R6_COMMIT
             and receipt.get("current_commit") == profile["r6_current_commit"]
             and isinstance(files, Mapping) and files
             and all(isinstance(item, Mapping) and set(item) == expected_fields
                     and item.get("identical") is True
                     and item.get("r6_sha256") == item.get("current_sha256")
                     for item in files.values()),
             "registered R6 source-equivalence proof is incomplete or differs from the A33 producer")
    guard_proof = None
    if guard_fix is not None:
        _require(set(receipt) == {
            "state", "previous_commit", "current_commit", "current_source", "purpose",
            "not_full_epoch_measurement_or_model_result", "files", "exceptions", "guard_fix",
        }
                 and receipt.get("current_source") == str(expected_source_root)
                 and receipt.get("purpose") == profile["r6_purpose"]
                 and receipt.get("not_full_epoch_measurement_or_model_result") is True
                 and len(files) == profile["r6_file_count"] and GUARD_FIX_FILE not in files
                 and receipt.get("exceptions") == list(profile["r6_exceptions"]),
                 "restart R6 proof has an unexpected file count or exception scope")
        guard_path, guard_sha, guard_proof = _verify_restart_guard_receipt(
            audit_root, storage_root, receipt, profile,
        )
        guard_proof = {"path": str(guard_path), "sha256": guard_sha, "document": guard_proof}
    else:
        _require(receipt.get("exceptions") == list(profile["r6_exceptions"])
                 and receipt.get("guard_fix") is None,
                 "original producer R6 proof has unexpected exceptions or a guard-fix binding")
    return expected_path, digest, receipt, guard_proof


def _clean_commit(root_value: str | Path, expected_commit: str, label: str) -> Path:
    root = _absolute_path(root_value, f"{label} root", must_exist=True)
    _require(root.is_dir(), f"{label} root must be a directory")
    actual = _git(root, "rev-parse", "HEAD")
    _require(actual == expected_commit, f"{label} HEAD differs from its explicit commit")
    _require(not _git(root, "status", "--porcelain", "--untracked-files=all"),
             f"{label} worktree is dirty")
    return root


def _tracked_runtime_python(root: Path) -> set[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--", "*.py"],
            check=True, capture_output=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise CompletionLeafError(f"cannot enumerate runtime Python source under {root}: {error}") from error
    paths = {os.fsdecode(item) for item in result.stdout.split(b"\x00") if item}
    return {path for path in paths if not path.startswith("tests/")}


class _AuditCallKeywordNormalizer(ast.NodeTransformer):
    """Ignore only the selection/manifest keyword wiring changed for audits."""

    def _remove_binding_dict_keys(self, node: ast.AST) -> ast.AST:
        if isinstance(node, ast.Dict):
            pairs = []
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in {"selection", "manifest"}:
                    continue
                pairs.append((key, self._remove_binding_dict_keys(value)))
            node.keys = [key for key, _ in pairs]
            node.values = [value for _, value in pairs]
        for child_name, child in ast.iter_fields(node):
            if isinstance(child, ast.AST) and not isinstance(node, ast.Dict):
                setattr(node, child_name, self._remove_binding_dict_keys(child))
            elif isinstance(child, list) and not isinstance(node, ast.Dict):
                setattr(node, child_name, [
                    self._remove_binding_dict_keys(item) if isinstance(item, ast.AST) else item
                    for item in child
                ])
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "audit_candidate_training":
            node.keywords = [
                keyword for keyword in node.keywords
                if keyword.arg not in {"selection", "manifest"}
            ]
            node.keywords = [
                ast.keyword(arg=None, value=self._remove_binding_dict_keys(keyword.value))
                if keyword.arg is None else keyword
                for keyword in node.keywords
            ]
        return node


def _parse_source(path: Path) -> ast.Module:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeError, SyntaxError) as error:
        raise CompletionLeafError(f"cannot parse audit source {path}: {error}") from error


def _top_level_function(module: ast.Module, name: str, path: Path) -> ast.FunctionDef | ast.AsyncFunctionDef:
    functions = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == name]
    _require(len(functions) == 1, f"expected one {name} function in {path}")
    return functions[0]


class _RunnerAuditNormalizer(_AuditCallKeywordNormalizer):
    """Normalize only the manifest load relocation and audit binding arguments."""

    @staticmethod
    def _manifest_load(node: ast.AST) -> bool:
        valid_call = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "json"
            and node.func.attr == "loads"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Attribute)
            and node.args[0].func.attr == "read_text"
            and not node.args[0].args
            and not node.args[0].keywords
        )
        if not valid_call:
            return False
        source = node.args[0].func.value
        if isinstance(source, ast.Name):
            return source.id == "manifest_path"
        return (
            isinstance(source, ast.BinOp)
            and isinstance(source.left, ast.Attribute)
            and isinstance(source.left.value, ast.Name)
            and source.left.value.id == "args"
            and source.left.attr == "output_root"
            and isinstance(source.op, ast.Div)
            and isinstance(source.right, ast.Constant)
            and source.right.value == "inputs_and_commands.json"
        )

    def visit_Assign(self, node: ast.Assign) -> ast.AST | None:
        names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        if (names == {"manifest_path"} and isinstance(node.value, ast.BinOp)
                and isinstance(node.value.left, ast.Attribute)
                and isinstance(node.value.left.value, ast.Name)
                and node.value.left.value.id == "args"
                and node.value.left.attr == "output_root"
                and isinstance(node.value.op, ast.Div)
                and isinstance(node.value.right, ast.Constant)
                and node.value.right.value == "inputs_and_commands.json"):
            return None
        if names == {"manifest"} and self._manifest_load(node.value):
            return None
        return self.generic_visit(node)

    def visit_If(self, node: ast.If) -> ast.AST | None:
        call = node.test
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "manifest_path"
                and call.func.attr == "is_file"):
            _require(len(node.body) == 1 and not node.orelse
                     and isinstance(node.body[0], ast.Assign)
                     and {target.id for target in node.body[0].targets if isinstance(target, ast.Name)} == {"manifest"}
                     and self._manifest_load(node.body[0].value),
                     "manifest_path file check contains unexpected audit behavior")
            return None
        return self.generic_visit(node)


class _CandidateCacheAuditNormalizer(ast.NodeTransformer):
    """Remove the narrowly scoped cache proof additions before comparing old audit logic."""

    CACHE_NAMES = {
        "cache_declared", "candidate_graph_cache_binding", "candidate_graph_cache_hashes",
        "candidate_graph_cache_state", "cache_payload_paths",
    }

    @staticmethod
    def _target_names(target: ast.AST) -> set[str]:
        return {node.id for node in ast.walk(target) if isinstance(node, ast.Name)}

    def visit_Assign(self, node: ast.Assign) -> ast.AST | None:
        names = set().union(*(self._target_names(target) for target in node.targets))
        allowed = {
            frozenset({"cache_declared", "_"}),
            frozenset({"candidate_graph_cache_binding", "candidate_graph_cache_hashes",
                       "candidate_graph_cache_state"}),
            frozenset({"cache_payload_paths"}),
        }
        if names & self.CACHE_NAMES and frozenset(names) in allowed:
            return None
        return self.generic_visit(node)

    def visit_If(self, node: ast.If) -> ast.AST | None:
        if (isinstance(node.test, ast.Name) and node.test.id == "cache_declared"):
            _require(len(node.body) == 1 and not node.orelse and isinstance(node.body[0], ast.Raise)
                     and isinstance(node.body[0].exc, ast.Call)
                     and isinstance(node.body[0].exc.func, ast.Name)
                     and node.body[0].exc.func.id == "ValueError"
                     and len(node.body[0].exc.args) == 1
                     and isinstance(node.body[0].exc.args[0], ast.Constant)
                     and isinstance(node.body[0].exc.args[0].value, str),
                     "cache-only candidate audit branch has unexpected behavior")
            return None
        if (isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and len(node.test.comparators) == 1
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id in {"candidate_graph_cache_binding", "candidate_graph_cache_state"}
                and isinstance(node.test.ops[0], ast.IsNot)
                and isinstance(node.test.comparators[0], ast.Constant)
                and node.test.comparators[0].value is None):
            return None
        return self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        node.values = [value for value in node.values
                       if not isinstance(value, ast.Name) or value.id != "cache_declared"]
        node.values = [self.visit(value) for value in node.values]
        if len(node.values) == 1:
            return node.values[0]
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST | None:
        value = node.value
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "update" and value.args
                and isinstance(value.func.value, ast.Name) and value.func.value.id == "hashes"
                and len(value.args) == 1 and not value.keywords
                and isinstance(value.args[0], ast.Name)
                and value.args[0].id == "candidate_graph_cache_hashes"):
            return None
        return self.generic_visit(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        for generator in node.generators:
            generator.ifs = [condition for condition in generator.ifs if not (
                isinstance(condition, ast.Compare) and len(condition.ops) == 1
                and len(condition.comparators) == 1 and isinstance(condition.left, ast.Name)
                and condition.left.id == "path" and isinstance(condition.ops[0], ast.NotIn)
                and isinstance(condition.comparators[0], ast.Name)
                and condition.comparators[0].id == "cache_payload_paths"
            )]
        return self.generic_visit(node)


class _OptimizationAuditNormalizer(ast.NodeTransformer):
    """Normalize only selection/manifest kwargs moved out of score-pool kwargs."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if isinstance(node.func, ast.Name) and node.func.id == "audit_candidate_training":
            node.keywords = [keyword for keyword in node.keywords
                             if keyword.arg not in {"selection", "manifest"}]
            node.keywords = [
                ast.keyword(arg=None, value=_ContextDictKeyNormalizer().visit(keyword.value))
                if keyword.arg is None else keyword
                for keyword in node.keywords
            ]
        return self.generic_visit(node)


class _ContextDictKeyNormalizer(ast.NodeTransformer):
    def visit_Dict(self, node: ast.Dict) -> ast.AST:
        pairs = [(key, value) for key, value in zip(node.keys, node.values, strict=True)
                 if not (isinstance(key, ast.Constant) and key.value in {"selection", "manifest"})]
        node.keys = [key for key, _ in pairs]
        node.values = [self.visit(value) for _, value in pairs]
        return node


def _has_name(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(item, ast.Name) and item.id in names for item in ast.walk(node))


def _normalized_alignment_audit_source(path: Path) -> str:
    module = _parse_source(path)
    function = _top_level_function(module, "audit_alignment", path)
    original = function
    normalizer = _RunnerAuditNormalizer()
    function = normalizer.visit(function)
    module.body = [function if item is original else item for item in module.body]
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "audit_candidate_training"]
    _require(len(calls) == 1, f"expected one candidate audit handoff in {path}")
    return ast.dump(module, include_attributes=False)


def _normalized_candidate_training_source(path: Path, *, expected_helpers: frozenset[str]) -> str:
    module = _parse_source(path)
    original_helper_names = {"_candidate_graph_cache_declared", "_verify_candidate_graph_cache_audit"}
    functions = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    actual_helper_names = {node.name for node in functions} & original_helper_names
    _require(all(sum(node.name == name for node in functions) <= 1 for name in original_helper_names),
             f"candidate cache audit helper is duplicated in {path}")
    _require(actual_helper_names == set(expected_helpers),
             f"candidate cache audit helper declarations differ from their source role in {path}")
    module.body = [node for node in module.body
                   if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and node.name in original_helper_names)]
    function = _top_level_function(module, "audit_candidate_training", path)
    function = _CandidateCacheAuditNormalizer().visit(function)
    module.body = [function if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == "audit_candidate_training" else node for node in module.body]
    return ast.dump(module, include_attributes=False)


def _normalized_optimization_audit_source(path: Path) -> str:
    module = _parse_source(path)
    function = _top_level_function(module, "audit_optimization_run", path)
    function = _OptimizationAuditNormalizer().visit(function)
    module.body = [function if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == "audit_optimization_run" else node for node in module.body]
    return ast.dump(module, include_attributes=False)


def _verify_runtime_source_equivalence(
    producer_root: Path,
    auditor_root: Path,
    *,
    producer_commit: str,
    auditor_commit: str,
) -> dict[str, Any]:
    producer = _clean_commit(producer_root, producer_commit, "producer source")
    auditor = _clean_commit(auditor_root, auditor_commit, "auditor source")
    guard_fix_source = _verify_restart_guard_git_binding(producer, producer_commit)
    producer_files = _tracked_runtime_python(producer)
    auditor_files = _tracked_runtime_python(auditor)
    _require(producer_files.issubset(auditor_files)
             and auditor_files - producer_files == NEW_AUDIT_ONLY_FILES,
             "auditor source must add only the registered completion leaf and helper")
    for relative in sorted(producer_files | auditor_files):
        if relative in NEW_AUDIT_ONLY_FILES:
            _require(relative not in producer_files and relative in auditor_files,
                     f"new audit entry/helper has an unexpected producer binding: {relative}")
            continue
        _require(relative in producer_files and relative in auditor_files,
                 f"non-audit runtime source was added or removed: {relative}")
        producer_path = producer / relative
        auditor_path = auditor / relative
        _require(not producer_path.is_symlink() and not auditor_path.is_symlink(),
                 f"runtime source may not be a symlink: {relative}")
        if relative == "SpecEmbedding/utils/candidate_training.py":
            equal = (
                _normalized_candidate_training_source(producer_path, expected_helpers=frozenset())
                == _normalized_candidate_training_source(
                    auditor_path,
                    expected_helpers=frozenset({
                        "_candidate_graph_cache_declared",
                        "_verify_candidate_graph_cache_audit",
                    }),
                )
            )
            scope = "candidate_training.py differs outside the candidate graph-cache audit"
        elif relative == "SpecEmbedding/utils/optimization_audit.py":
            equal = (_normalized_optimization_audit_source(producer_path)
                     == _normalized_optimization_audit_source(auditor_path))
            scope = "optimization_audit.py differs outside audit_candidate_training context wiring"
        elif relative == "run_massspecgym_v15.py":
            equal = (_normalized_alignment_audit_source(producer_path)
                     == _normalized_alignment_audit_source(auditor_path))
            scope = "run_massspecgym_v15.py differs outside audit_alignment context wiring"
        else:
            equal = _sha256_file(producer_path) == _sha256_file(auditor_path)
            scope = f"non-audit runtime source differs between producer and auditor: {relative}"
        _require(equal, scope)
    missing = AUDIT_SOURCE_FILES - producer_files
    _require(not missing, f"required audit source is absent from both trees: {sorted(missing)}")
    return {
        "state": "verified_non_audit_runtime_source_equivalence",
        "producer_commit": producer_commit,
        "auditor_commit": auditor_commit,
        "runtime_python_files_compared": len(producer_files | auditor_files),
        "audit_source_files": sorted(AUDIT_SOURCE_FILES | NEW_AUDIT_ONLY_FILES),
        "new_audit_entry": NEW_LEAF_FILE,
        "runner_diff_scope": "audit_alignment manifest/context wiring only",
        "allowed_source_paths": sorted(AUDIT_SOURCE_FILES | NEW_AUDIT_ONLY_FILES),
        "guard_fix_source": guard_fix_source or None,
    }


def _parse_proc_stat(raw: str) -> dict[str, Any]:
    closing = raw.rfind(")")
    opening = raw.find("(")
    _require(opening > 0 and closing > opening and raw[:opening].strip().isdigit()
             and raw[opening + 1 : closing].strip(), "malformed Linux process stat")
    fields = raw[closing + 1 :].split()
    _require(len(fields) > 19,
             "Linux process stat is missing identity fields")
    try:
        return {
            "state": fields[0],
            "ppid": int(fields[1]),
            "sid": int(fields[3]),
            "starttime": int(fields[19]),
        }
    except ValueError as error:
        raise CompletionLeafError("Linux process stat contains invalid identity values") from error


def _positive_environment(env: Mapping[str, str], name: str) -> int:
    value = env.get(name, "")
    _require(value.isdigit() and int(value) > 0, f"missing or invalid memory guard variable {name}")
    return int(value)


def _verify_current_memory_boundary(
    *,
    env: Mapping[str, str] | None = None,
    pid: int | None = None,
    proc_root: Path = Path("/proc"),
    getrlimit=resource.getrlimit,
) -> dict[str, Any]:
    environment = os.environ if env is None else env
    current_pid = os.getpid() if pid is None else pid
    expected = {
        "SPECEMBED_MEMORY_BUDGET_PROTOCOL": "1",
        "SPECEMBED_MEMORY_BUDGET_MAIN_PID": str(current_pid),
        "SPECEMBED_MEMORY_BUDGET_MAIN_AS_LIMIT_BYTES": str(CPU_BUDGET["main_as_bytes"]),
        "SPECEMBED_MEMORY_BUDGET_MAIN_DATA_LIMIT_BYTES": str(CPU_BUDGET["main_data_bytes"]),
        "SPECEMBED_MEMORY_BUDGET_WORKER_DATA_LIMIT_BYTES": str(CPU_BUDGET["worker_data_bytes"]),
    }
    for name, value in expected.items():
        _require(environment.get(name) == value, f"memory budget marker mismatch for {name}")
    stat_path = proc_root / str(current_pid) / "stat"
    try:
        actual = _parse_proc_stat(stat_path.read_text(encoding="ascii"))
        as_limits = tuple(getrlimit(resource.RLIMIT_AS))
        data_limits = tuple(getrlimit(resource.RLIMIT_DATA))
    except (OSError, UnicodeError, ValueError) as error:
        raise CompletionLeafError(f"cannot verify active memory boundary: {error}") from error
    starttime = _positive_environment(environment, "SPECEMBED_MEMORY_BUDGET_MAIN_STARTTIME")
    sid = _positive_environment(environment, "SPECEMBED_MEMORY_BUDGET_MAIN_SID")
    _require(actual["starttime"] == starttime and actual["sid"] == sid == current_pid
             and os.getsid(0) == current_pid and actual["state"] != "Z",
             "main PID/starttime/SID/state differs from the protected task identity")
    _require(as_limits == (CPU_BUDGET["main_as_bytes"], CPU_BUDGET["main_as_bytes"]),
             "active RLIMIT_AS differs from the A33 CPU audit budget")
    _require(data_limits == (CPU_BUDGET["main_data_bytes"], CPU_BUDGET["main_data_bytes"]),
             "active RLIMIT_DATA differs from the A33 CPU audit budget")
    return {
        "identity": {"pid": current_pid, **actual},
        "rlimit_as": list(as_limits),
        "rlimit_data": list(data_limits),
        "budget": CPU_BUDGET,
    }


def _flag_value(argv: list[str], flag: str) -> str:
    positions = [index for index, item in enumerate(argv) if item == flag]
    _require(len(positions) == 1 and positions[0] + 1 < len(argv),
             f"protected launch must contain exactly one {flag}")
    return argv[positions[0] + 1]


def _read_cmdline(proc_root: Path, pid: int) -> list[str]:
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except OSError as error:
        raise CompletionLeafError(f"cannot verify protected parent command line for PID {pid}: {error}") from error
    _require(raw.endswith(b"\x00"), f"protected parent command line is incomplete for PID {pid}")
    try:
        values = [item.decode("utf-8") for item in raw.split(b"\x00") if item]
    except UnicodeDecodeError as error:
        raise CompletionLeafError("protected parent command line is not UTF-8") from error
    _require(values, "protected parent command line is empty")
    return values


def _verify_protected_wrapper_chain(
    argv: list[str], *,
    pid: int,
    ppid: int,
    proc_root: Path,
    environ: Mapping[str, str],
    auditor_root: Path,
    run_root: Path,
    output_root: Path,
    expected_leaf_args: list[str],
) -> dict[str, Any]:
    memory_command = _read_cmdline(proc_root, ppid)
    _require(len(memory_command) >= 3
             and Path(memory_command[0]).resolve() == Path(sys.executable).resolve()
             and Path(memory_command[1]).resolve() == (auditor_root / "run_with_memory_budget.py").resolve(),
             "leaf parent is not the fixed run_with_memory_budget.py supervisor")
    first_separator = [index for index, value in enumerate(memory_command) if value == "--"]
    _require(first_separator, "memory budget command is missing its payload separator")
    split_at = first_separator[0]
    memory_flags, payload = memory_command[2:split_at], memory_command[split_at + 1 :]
    expected_flags = {
        "--main-as-mib": "32768",
        "--main-data-mib": "16384",
        "--task-rss-stop-mib": "24576",
        "--min-host-memavailable-mib": str(321 * 1024),
        "--max-owned-children": "4",
        "--worker-data-mib": "8192",
    }
    for flag, value in expected_flags.items():
        _require(_flag_value(memory_flags, flag) == value,
                 f"outer memory wrapper has the wrong {flag} value")
    guard_output = _absolute_path(_flag_value(memory_flags, "--output-dir"),
                                  "memory guard output directory", must_exist=True)
    _require(len(payload) >= 4
             and Path(payload[0]).resolve() == Path(sys.executable).resolve()
             and Path(payload[1]).resolve() == (auditor_root / "run_with_storage.py").resolve(),
             "memory budget payload is not the fixed run_with_storage.py wrapper")
    storage_separators = [index for index, value in enumerate(payload) if value == "--"]
    _require(len(storage_separators) == 1, "storage wrapper must contain exactly one payload separator")
    storage_split = storage_separators[0]
    storage_flags, leaf_command = payload[2:storage_split], payload[storage_split + 1 :]
    storage_root = _absolute_path(_flag_value(storage_flags, "--storage-root"), "storage root", must_exist=True)
    runtime_root = _absolute_path(_flag_value(storage_flags, "--runtime-root"), "runtime root", must_exist=True)
    _require(storage_root != Path(storage_root.anchor) and runtime_root != storage_root
             and runtime_root.is_relative_to(storage_root),
             "run_with_storage must use a dedicated runtime directory under external storage")
    expected_leaf_command = [sys.executable, str(auditor_root / "run_a33_completion_leaf.py"), *expected_leaf_args]
    _require(len(leaf_command) == len(expected_leaf_command)
             and Path(leaf_command[0]).resolve() == Path(sys.executable).resolve()
             and Path(leaf_command[1]).resolve() == (auditor_root / "run_a33_completion_leaf.py").resolve()
             and leaf_command[2:] == expected_leaf_args,
             "protected storage payload does not exactly match this completion leaf invocation")
    _require(Path(argv[0]).resolve() == (auditor_root / "run_a33_completion_leaf.py").resolve()
             and argv[1:] == expected_leaf_args,
             "current argv differs from the memory supervisor's fixed completion leaf command")
    for key, value in {
        "SPECEMBEDDING_STORAGE_ROOT": str(storage_root),
        "SPECEMBEDDING_DATA_ROOT": str(storage_root),
        "SPECEMBEDDING_RUNTIME_ROOT": str(runtime_root),
    }.items():
        _require(environ.get(key) == value, f"run_with_storage environment mismatch for {key}")
    _require(run_root.is_relative_to(storage_root) and output_root.is_relative_to(storage_root)
             and guard_output.is_relative_to(storage_root),
             "run, audit output, and guard receipt must be under external storage")
    for left, right, label in (
        (run_root, runtime_root, "run and runtime roots"),
        (output_root, runtime_root, "audit output and runtime roots"),
    ):
        _require(not left.is_relative_to(right) and not right.is_relative_to(left),
                 f"{label} must be independent")
    return {
        "memory_supervisor": {"pid": ppid, "cmdline": memory_command},
        "memory_budget": {
            "main_as_bytes": CPU_BUDGET["main_as_bytes"],
            "main_data_bytes": CPU_BUDGET["main_data_bytes"],
            "task_rss_stop_bytes": CPU_BUDGET["task_rss_stop_bytes"],
            "min_host_available_bytes": CPU_BUDGET["min_host_available_bytes"],
            "max_owned_children": CPU_BUDGET["max_owned_children"],
            "worker_data_bytes": CPU_BUDGET["worker_data_bytes"],
        },
        "storage": {"root": str(storage_root), "runtime_root": str(runtime_root)},
        "guard_output_dir": str(guard_output),
    }


def _verify_host(expected_hostname: str) -> dict[str, Any]:
    actual = socket.gethostname()
    _require(expected_hostname == actual, "audit host differs from the recorded A33 training host")
    try:
        pid1 = _parse_proc_stat(Path("/proc/1/stat").read_text(encoding="ascii"))
        namespace_inode = Path("/proc/self/ns/pid").stat().st_ino
    except (OSError, UnicodeError) as error:
        raise CompletionLeafError(f"cannot verify host PID visibility: {error}") from error
    _require(pid1["state"] != "Z" and namespace_inode > 0,
             "host PID visibility check did not return a live PID 1 and PID namespace")
    return {
        "hostname": actual,
        "proc_root": "/proc",
        "pid1_visible": True,
        "pid_namespace_inode": namespace_inode,
        "visibility_basis": "explicit training hostname match and readable host /proc",
    }


def _verify_recorded_process_inactive(
    pid: Any,
    starttime: Any,
    *,
    proc_root: Path,
    hostname: str,
    label: str,
) -> dict[str, Any]:
    _require(type(pid) is int and pid > 0 and type(starttime) is int and starttime > 0,
             f"{label} PID/starttime binding is malformed")
    _require(isinstance(hostname, str) and hostname and hostname == socket.gethostname(),
             f"{label} process state may only be checked on the recorded host")
    stat_path = proc_root / str(pid) / "stat"
    try:
        current = _parse_proc_stat(stat_path.read_text(encoding="ascii"))
    except FileNotFoundError:
        return {"pid": pid, "starttime": starttime, "visibility": "visible_proc_pid_absent",
                "terminal": True, "hostname": hostname, "proc_root": str(proc_root), "label": label}
    except (OSError, UnicodeError) as error:
        raise CompletionLeafError(f"cannot verify {label} PID {pid} on the recorded host: {error}") from error
    if current["starttime"] != starttime:
        state = "pid_reused_with_different_starttime"
    elif current["state"] == "Z":
        state = "same_identity_zombie"
    else:
        raise CompletionLeafError(f"the {label} PID/starttime is still active")
    return {"pid": pid, "starttime": starttime, "visibility": state, "terminal": True,
            "observed_state": current["state"], "observed_starttime": current["starttime"],
            "hostname": hostname, "proc_root": str(proc_root), "label": label}


def _verify_training_main_inactive(
    receipt: Mapping[str, Any], *,
    proc_root: Path = Path("/proc"),
    hostname: str,
) -> dict[str, Any]:
    identity = receipt.get("main_identity")
    _require(isinstance(identity, Mapping)
             and set(identity) == {"pid", "ppid", "sid", "starttime", "state"},
             "training guard receipt has no complete main PID/starttime/SID identity")
    pid, starttime, sid = identity.get("pid"), identity.get("starttime"), identity.get("sid")
    _require(type(sid) is int and sid == pid,
             "training guard main PID/starttime/SID binding is malformed")
    proof = _verify_recorded_process_inactive(
        pid, starttime, proc_root=proc_root, hostname=hostname, label="A33 training main",
    )
    return {**proof, "sid": sid}


def _verify_training_guard(
    path: Path,
    expected_sha256: str,
    *,
    hostname: str,
    proc_root: Path = Path("/proc"),
) -> dict[str, Any]:
    digest = _sha256_value(expected_sha256, "training guard SHA-256")
    receipt = _read_json(path, expected_sha256=digest)
    _require(receipt.get("receipt_type") == "process_boundary_terminal"
             and receipt.get("terminal_state") == "completed"
             and receipt.get("payload_exit_code") == 0
             and receipt.get("cleanup_verified") is True
             and receipt.get("sentinel_cleanup_verified") is True
             and receipt.get("guards_intact") is True
             and receipt.get("sentinel_exit_code") == 0
             and receipt.get("exec_permitted") is True
             and receipt.get("main_pdeathsig") == "SIGKILL"
             and receipt.get("worker_pdeathsig") == "SIGKILL"
             and receipt.get("cleanup_errors") == [],
             "A33 training guard did not finish with exit 0 and every protection intact")
    _require(receipt.get("budget") == TRAINING_BUDGET,
             "A33 GPU training guard budget differs from the accepted full budget")
    _require(receipt.get("training_completion_claim") is False,
             "memory guard receipt must not substitute for runner training completion status")
    identity = receipt.get("main_identity")
    _require(isinstance(identity, Mapping) and identity.get("ppid") == receipt.get("supervisor_pid"),
             "A33 training guard main PID is not bound to its supervisor")
    inactive = _verify_training_main_inactive(receipt, proc_root=proc_root, hostname=hostname)
    return {
        "path": str(path), "sha256": digest, "terminal_state": receipt["terminal_state"],
        "payload_exit_code": receipt["payload_exit_code"], "budget": receipt["budget"],
        "main_identity": dict(identity), "main_process_inactive": inactive,
        "cleanup_verified": receipt["cleanup_verified"],
        "sentinel_cleanup_verified": receipt["sentinel_cleanup_verified"],
        "guards_intact": receipt["guards_intact"],
    }


def _verify_formal_terminal_chain(
    args: argparse.Namespace,
    *,
    storage_root: Path,
    hostname: str,
    proc_root: Path = Path("/proc"),
) -> dict[str, Any]:
    profile = _producer_profile(args.producer_source_commit)
    registration_path = _absolute_path(args.registration, "A33 registration", must_exist=True)
    audit_root = (storage_root / profile["audit_directory"]).resolve()
    _require(registration_path == audit_root / "alignment_registration_01.json",
             "completion leaf requires the registered A33 alignment_01 dispatch")
    registration_sha = _sha256_value(args.registration_sha256, "registration SHA-256")
    registration = _read_json(registration_path, expected_sha256=registration_sha)
    _require(registration.get("schema_version") == "a33-protected-gpu-leaf-v1"
             and registration.get("dispatch_id") == "alignment_01",
             "registration is not the single A33 alignment_01 leaf")

    expected_paths = {
        "launch": audit_root / "alignment_launch_01.json",
        "dispatch": audit_root / "alignment_dispatch_01.json",
        "admission": audit_root / "alignment_admission_01.json",
        "start_verification": audit_root / "root_alignment_start_verification_01.json",
        "terminal": audit_root / "alignment_terminal_01.json",
        "guard": audit_root / "alignment_guard_01" / "receipt.json",
    }
    launch_path = expected_paths["launch"]
    dispatch_path = expected_paths["dispatch"]
    admission_path = _absolute_path(registration.get("admission_receipt"), "registered admission receipt", must_exist=True)
    _require(admission_path == expected_paths["admission"], "registration admission path differs from the fixed A33 dispatch")
    terminal_path = _absolute_path(expected_paths["terminal"], "A33 terminal receipt", must_exist=True)
    terminal_sha = _sha256_value(args.terminal_sha256, "terminal receipt SHA-256")
    terminal = _read_json(terminal_path, expected_sha256=terminal_sha)
    launch = _read_json(launch_path)
    dispatch = _read_json(dispatch_path)
    admission = _read_json(admission_path)
    start = _read_json(expected_paths["start_verification"])
    _require(launch.get("state") == "registered_not_dispatched"
             and launch.get("stage") == "alignment42"
             and launch.get("registration") == {"path": str(registration_path), "sha256": registration_sha}
             and launch.get("source_commit") == profile["commit"],
             "launch receipt does not bind the fixed registration and producer")
    launch_sha = _sha256_file(launch_path)
    _require(dispatch.get("state") == "requested_not_completion"
             and dispatch.get("stage") == "alignment42"
             and dispatch.get("launch") == {"path": str(launch_path), "sha256": launch_sha}
             and type(dispatch.get("pid")) is int and dispatch["pid"] > 0
             and type(dispatch.get("starttime")) is int and dispatch["starttime"] > 0,
             "dispatch receipt does not bind its one-time launch request")
    dispatch_inactive = _verify_recorded_process_inactive(
        dispatch["pid"], dispatch["starttime"], proc_root=proc_root,
        hostname=hostname, label="A33 dispatch launcher",
    )

    runner = registration.get("runner")
    leaf = registration.get("leaf")
    source = registration.get("source")
    gpu = registration.get("gpu")
    _require(isinstance(runner, Mapping) and isinstance(leaf, Mapping) and isinstance(source, Mapping)
             and isinstance(gpu, Mapping), "registration is missing its source, runner, leaf, or GPU binding")
    manifest = runner.get("manifest")
    runtime = runner.get("runtime_config")
    source_config = runner.get("source_config")
    _require(isinstance(manifest, Mapping) and set(manifest) == {"path", "sha256"}
             and isinstance(runtime, Mapping) and set(runtime) == {"path", "sha256"}
             and isinstance(source_config, Mapping) and set(source_config) == {"path", "sha256"},
             "registration manifest or config binding is malformed")
    source_root = _absolute_path(source.get("root"), "registered producer source", must_exist=True)
    _require(isinstance(source.get("root"), str) and Path(source["root"]).is_absolute()
             and source.get("commit") == profile["commit"]
             and gpu.get("index") == 0
             and gpu.get("uuid") == GPU_UUID
             and gpu.get("min_free_mib") == 20_000
             and gpu.get("max_utilization") == 100
             and gpu.get("poll_seconds") == 30
             and gpu.get("hold_seconds") == 120
             and isinstance(runner.get("runtime_root"), str)
             and Path(runner["runtime_root"]).is_absolute(),
             "registration producer or runtime-root binding is malformed")
    claim_root = _absolute_path(gpu.get("claim_root"), "registered GPU claim root", must_exist=True)
    runtime_root = _absolute_path(runner.get("runtime_root"), "registered GPU runtime root", must_exist=True)
    _require(claim_root == (storage_root / "audits" / "gpu_claims").resolve()
             and runtime_root == audit_root / "alignment_runtime_01",
             "GPU claim or runtime root differs from the fixed isolated A33 paths")
    r6_binding = source.get("r6_equivalence")
    r6_receipt_path, r6_sha, r6_receipt, guard_fix_proof = _verify_r6_equivalence_receipt(
        audit_root, storage_root, r6_binding, profile, source_root,
    )
    main = admission.get("main_identity")
    admission_gpu = admission.get("gpu")
    _require(isinstance(admission_gpu, Mapping), "GPU admission has no complete device/claim record")
    _require(admission.get("state") == "exec_issued"
             and admission.get("dispatch_id") == "alignment_01"
             and admission.get("stage") == "alignment42"
             and admission.get("source_commit") == profile["commit"]
             and admission.get("manifest_sha256") == manifest.get("sha256")
             and admission.get("argv_sha256") == leaf.get("argv_sha256")
             and admission.get("output_path") == leaf.get("output_path")
             and admission.get("runtime_config") == runtime
             and admission.get("source_config") == source_config
             and isinstance(admission.get("argv"), list) and admission["argv"]
             and admission_gpu.get("index") == 0
             and admission_gpu.get("uuid") == gpu.get("uuid")
             and admission_gpu.get("claim_fd") == 3
             and admission_gpu.get("claim_fd_inheritable") is True
             and admission_gpu.get("claim_path")
             == str(Path(gpu.get("claim_root", "")) / "gpu0.lock")
             and type(admission_gpu.get("memory_free_mib")) is int
             and admission_gpu["memory_free_mib"] >= gpu.get("min_free_mib", 1)
             and type(admission_gpu.get("utilization_gpu_pct")) is int
             and admission_gpu["utilization_gpu_pct"] <= gpu.get("max_utilization", 0)
             and isinstance(main, Mapping)
             and type(main.get("pid")) is int and main["pid"] > 0
             and main.get("sid") == main.get("pid")
             and type(main.get("starttime")) is int and main["starttime"] > 0,
             "GPU admission does not match the registered alignment command and inputs")
    admission_sha = _sha256_file(admission_path)
    start_identity = start.get("identity")
    start_environment = start.get("selected_environment")
    _require(isinstance(start_identity, Mapping) and isinstance(start_environment, Mapping),
             "root start verification has no process or strict CUDA environment binding")
    _require(start.get("state") == "verified_formal_alignment_entry_running"
             and start.get("admission_sha256") == admission_sha
             and start_identity.get("pid") == main["pid"]
             and start_identity.get("starttime") == main["starttime"]
             and start_identity.get("state") in profile["live_start_states"]
             and start.get("argv") == admission.get("argv")
             and start.get("runtime_config_sha256") == runtime.get("sha256")
             and start_environment.get("CUDA_VISIBLE_DEVICES") == gpu.get("uuid")
             and start_environment.get("SPECEMBEDDING_CONFIG") == runtime.get("path")
             and start_environment.get("SPECEMBEDDING_RUNTIME_ROOT")
             == runner.get("runtime_root")
             and start_environment.get("SPECEMBEDDING_REQUIRE_CUDA") == "1"
             and start_environment.get("SPECEMBEDDING_EXPECTED_CUDA_DEVICE") == "cuda:0"
             and start_environment.get("SPECEMBEDDING_EXPECTED_CUDA_UUID") == gpu.get("uuid")
             and start.get("claim_fd_present") == [3]
             and start.get("formal_epoch_completion_not_yet_audited") is True
             and start.get("selected_checkpoint_not_yet_audited") is True,
             "root start verification does not bind the admitted live training PID")

    terminal_fields = {"state", "stage", "exit_code", "guard_receipt", "guard_receipt_sha256",
                       "formal_model_completion_audited"}
    guard_path = _absolute_path(terminal.get("guard_receipt"), "terminal guard receipt", must_exist=True)
    guard_sha = _sha256_value(terminal.get("guard_receipt_sha256"), "terminal guard receipt SHA-256")
    _require(set(terminal) == terminal_fields
             and terminal.get("state") == "leaf_exited_pending_completion_audit"
             and terminal.get("stage") == "alignment42"
             and terminal.get("exit_code") == 0
             and terminal.get("formal_model_completion_audited") is False
             and guard_path == expected_paths["guard"],
             "GPU terminal receipt is missing, failed, or claims an audit that has not run")
    guard = _verify_training_guard(guard_path, guard_sha, hostname=hostname, proc_root=proc_root)
    guarded_main = guard.get("main_identity", {})
    _require(guarded_main.get("pid") == main["pid"]
             and guarded_main.get("starttime") == main["starttime"]
             and guarded_main.get("sid") == main["sid"]
             and guard.get("main_process_inactive", {}).get("terminal") is True,
             "GPU guard terminal identity differs from the admitted training PID")
    inactive = _verify_training_main_inactive(
        {"main_identity": dict(guarded_main)}, proc_root=proc_root, hostname=hostname,
    )

    bound_files = {
        registration_path: registration_sha,
        r6_receipt_path: r6_sha,
        launch_path: launch_sha,
        dispatch_path: _sha256_file(dispatch_path),
        admission_path: admission_sha,
        expected_paths["start_verification"]: _sha256_file(expected_paths["start_verification"]),
        terminal_path: terminal_sha,
        guard_path: guard_sha,
    }
    if guard_fix_proof is not None:
        bound_files[Path(guard_fix_proof["path"])] = guard_fix_proof["sha256"]
    return {
        "registration": {"path": str(registration_path), "sha256": registration_sha},
        "launch": {"path": str(launch_path), "sha256": launch_sha},
        "dispatch": {"path": str(dispatch_path), "sha256": bound_files[dispatch_path],
                     "pid": dispatch["pid"], "starttime": dispatch["starttime"],
                     "process_inactive": dispatch_inactive},
        "admission": {"path": str(admission_path), "sha256": admission_sha,
                      "main_identity": dict(main), "argv": list(admission["argv"])},
        "start_verification": {"path": str(expected_paths["start_verification"]),
                               "sha256": bound_files[expected_paths["start_verification"]]},
        "terminal": {"path": str(terminal_path), "sha256": terminal_sha,
                     "state": terminal["state"], "exit_code": terminal["exit_code"]},
        "guard": guard,
        "source_equivalence": {
            "path": str(r6_receipt_path), "sha256": r6_sha,
            "guard_fix": guard_fix_proof,
        },
        "main_process_inactive": inactive,
        "_bound_files": {str(path): digest for path, digest in bound_files.items()},
        "_registration_document": registration,
    }


def _input_records(value: Any, label: str = "manifest.inputs") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def walk(node: Any, name: str) -> None:
        if isinstance(node, Mapping):
            if "path" in node:
                _require("sha256" in node, f"{name} has a path without a SHA-256")
                path = _absolute_path(node["path"], f"{name}.path", must_exist=True)
                digest = _sha256_value(node["sha256"], f"{name}.sha256")
                records.append({"name": name, "path": str(path), "sha256": digest,
                                "bytes": node.get("bytes", node.get("size_bytes"))})
                return
            for key, child in node.items():
                walk(child, f"{name}.{key}")
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, f"{name}[{index}]")

    walk(value, label)
    _require(records, "producer manifest contains no input file receipts")
    unique: dict[str, tuple[str, int | None]] = {}
    for item in records:
        path = item["path"]
        size = item["bytes"]
        _require(size is None or type(size) is int and size >= 0,
                 f"invalid size binding for {item['name']}")
        previous = unique.setdefault(path, (item["sha256"], size))
        _require(previous == (item["sha256"], size), f"conflicting input bindings for {path}")
    return records


def _verify_input_records(records: list[dict[str, Any]]) -> None:
    for record in records:
        path = Path(record["path"])
        _require(not path.is_symlink() and path.is_file(), f"manifest input is missing or a symlink: {path}")
        _require(_sha256_file(path) == record["sha256"], f"manifest input SHA-256 changed: {path}")
        if record["bytes"] is not None:
            _require(path.stat().st_size == record["bytes"], f"manifest input byte count changed: {path}")


def _verify_run_evidence(
    args: argparse.Namespace,
    registration: Mapping[str, Any],
    completion_chain: Mapping[str, Any],
) -> dict[str, Any]:
    run_root = _absolute_path(args.run_root, "producer run root", must_exist=True)
    _require(run_root.is_dir(), "producer run root must be a directory")
    profile = _producer_profile(args.producer_source_commit)
    producer_root = _clean_commit(args.producer_source_root, args.producer_source_commit, "producer source")
    source = registration.get("source")
    _require(isinstance(source, Mapping) and set(source) == {"root", "commit", "r6_equivalence"}
             and _absolute_path(source.get("root"), "registered producer source", must_exist=True) == producer_root
             and source.get("commit") == args.producer_source_commit,
             "producer source root/commit differs from the A33 registration")
    runner = registration.get("runner")
    _require(isinstance(runner, Mapping)
             and set(runner) == {"output_root", "manifest", "source_config", "runtime_config", "runtime_root", "inputs"},
             "registration runner binding has an unexpected schema")
    _require(_absolute_path(runner.get("output_root"), "registered runner output", must_exist=True) == run_root,
             "producer run root differs from the A33 registration")
    manifest_path = run_root / "inputs_and_commands.json"
    manifest_binding = runner.get("manifest")
    _require(isinstance(manifest_binding, Mapping) and set(manifest_binding) == {"path", "sha256"},
             "registration manifest binding is malformed")
    manifest_sha = _sha256_value(manifest_binding.get("sha256"), "registered manifest SHA-256")
    _require(args.manifest_sha256 == manifest_sha
             and _absolute_path(manifest_binding.get("path"), "registered manifest path", must_exist=True)
             == manifest_path,
             "CLI manifest binding differs from the A33 registration")
    manifest = _read_json(manifest_path, expected_sha256=manifest_sha)
    _require(manifest.get("git_commit") == args.producer_source_commit,
             "run manifest producer commit differs from the clean fixed worktree")
    source_config = runner.get("source_config")
    runtime_config = runner.get("runtime_config")
    _require(isinstance(source_config, Mapping) and set(source_config) == {"path", "sha256"}
             and isinstance(runtime_config, Mapping) and set(runtime_config) == {"path", "sha256"},
             "registration source/runtime config binding is malformed")
    source_path = _absolute_path(source_config.get("path"), "registered source config", must_exist=True)
    source_sha = _sha256_value(source_config.get("sha256"), "registered source-config SHA-256")
    _require(manifest.get("source_config") == str(source_path)
             and manifest.get("source_config_sha256") == source_sha
             and _sha256_file(source_path) == source_sha,
             "source config differs from the frozen runner manifest or registration")
    runtime_path = _absolute_path(runtime_config.get("path"), "registered runtime config", must_exist=True)
    runtime_sha = _sha256_value(runtime_config.get("sha256"), "registered runtime-config SHA-256")
    _require(runtime_path == _absolute_path(run_root / "runtime_params.yaml", "producer runtime config", must_exist=True),
             "registered runtime config is not the immutable run/runtime_params.yaml")
    configured_source = os.environ.get("SPECEMBEDDING_CONFIG")
    _require(configured_source is not None
             and _absolute_path(configured_source, "SPECEMBEDDING_CONFIG", must_exist=True) == runtime_path,
             "SPECEMBEDDING_CONFIG must be the exact registered training runtime config")
    status_path = run_root / "status.json"
    status = _read_json(status_path)
    _require(status.get("runtime_config_sha256") == runtime_sha and _sha256_file(runtime_path) == runtime_sha,
             "run runtime_params.yaml SHA-256 differs from registration or runner status")
    try:
        import yaml

        runtime_config = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, yaml.YAMLError) as error:
        raise CompletionLeafError(f"cannot read producer runtime config: {error}") from error
    _require(isinstance(runtime_config, dict) and runtime_config == manifest.get("runtime_config"),
             "runtime config differs from the pinned producer manifest")
    _require(runner.get("inputs") == manifest.get("inputs"),
             "registered run inputs differ from the pinned producer manifest")
    model_config = runtime_config.get("model")
    cache_profile = manifest.get("candidate_graph_cache")
    _require(isinstance(model_config, Mapping) and model_config.get("type") == "graphormer"
             and isinstance(cache_profile, Mapping) and cache_profile.get("enabled") is True,
             "producer run is not the A33 Graphormer candidate-cache profile")
    manifest_stages = manifest.get("stages")
    status_stages = status.get("stages")
    _require(status.get("state") == "running" and isinstance(manifest_stages, list)
             and isinstance(status_stages, list)
             and all(isinstance(item, Mapping) for item in manifest_stages + status_stages)
             and status.get("error") is None,
             "producer runner must remain in its registered alignment-complete-pending state")
    manifest_names = [item.get("name") for item in manifest_stages if isinstance(item, Mapping)]
    status_names = [item.get("name") for item in status_stages if isinstance(item, Mapping)]
    expected_stage_names = ["import_v15", "import_validation", "baseline_validation", "alignment42"]
    _require(manifest_names == expected_stage_names and status_names == expected_stage_names
             and [item.get("state") for item in status_stages] == ["complete", "complete", "complete", "running"],
             "producer status must have completed imports/baseline and one active alignment42 stage")
    alignment_stages = [item for item in manifest_stages if isinstance(item, Mapping)
                        and item.get("name") == "alignment42"]
    _require(len(alignment_stages) == 1 and alignment_stages[0].get("gpu") is True,
             "producer manifest does not bind exactly one formal alignment stage")
    command = alignment_stages[0].get("command")
    _require(isinstance(command, list) and command == completion_chain["admission"]["argv"]
             and len(command) > 1
             and Path(str(command[1])).resolve() == (producer_root / "train_align.py").resolve(),
             "manifest alignment command does not execute train_align.py from the fixed producer")
    leaf = registration.get("leaf")
    _require(isinstance(leaf, Mapping) and leaf.get("stage") == "alignment42"
             and _sha256_value(leaf.get("argv_sha256"), "registered alignment argv SHA-256")
             == hashlib.sha256(json.dumps(command, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
             and command.count("--save_dir") == 1
             and command.index("--save_dir") + 1 < len(command)
             and leaf.get("output_path") == command[command.index("--save_dir") + 1],
             "registered alignment command/output differs from the frozen manifest")

    cpu_checks = registration.get("cpu_checks")
    _require(isinstance(cpu_checks, Mapping) and set(cpu_checks) == set(CPU_CHECK_PHASES),
             "registration CPU receipts do not cover the full prepared baseline-to-alignment sequence")
    verified_cpu = {}
    for phase in CPU_CHECK_PHASES:
        item = cpu_checks[phase]
        _require(isinstance(item, Mapping) and set(item) == {"phase", "sha256"} and item.get("phase") == phase,
                 f"registered CPU check binding is malformed for {phase}")
        receipt_path = run_root / "cpu_leaf_receipts" / f"{phase}.json"
        digest = _sha256_value(item.get("sha256"), f"CPU check {phase} SHA-256")
        receipt = _read_json(receipt_path, expected_sha256=digest)
        preflight = receipt.get("preflight")
        _require(isinstance(preflight, Mapping)
                 and receipt.get("state") == "complete" and receipt.get("phase") == phase
                 and preflight.get("sha256") == manifest_sha,
                 f"CPU check {phase} is incomplete or bound to a different manifest")
        verified_cpu[phase] = {"path": str(receipt_path), "sha256": digest}
    records = _input_records(manifest.get("inputs"))
    _verify_input_records(records)
    return {
        "run_root": str(run_root),
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "source": {"root": str(producer_root), "commit": args.producer_source_commit,
                   "profile": profile["name"]},
        "source_config": {"path": str(source_path), "sha256": source_sha},
        "runtime_config": {"path": str(runtime_path), "sha256": runtime_sha},
        "status": {"path": str(status_path), "sha256": _sha256_file(status_path),
                   "state": status["state"], "stages": status_names,
                   "stage_states": [item.get("state") for item in status_stages]},
        "cpu_checks": verified_cpu,
        "completion_chain": {key: value for key, value in completion_chain.items() if not key.startswith("_")},
        "inputs": records,
        "manifest_document": manifest,
    }


def _write_receipt_exclusive(output_root: Path, receipt: dict[str, Any]) -> Path:
    output_root.mkdir(parents=True, exist_ok=False)
    path = output_root / "completion_audit_receipt.json"
    payload = (json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    return path


def run_completion_audit(args: argparse.Namespace, *, script_argv: list[str], script_path: Path) -> dict[str, str]:
    memory = _verify_current_memory_boundary()
    run_root = _absolute_path(args.run_root, "producer run root", must_exist=True)
    output_root = _absolute_path(args.output_root, "audit output root", must_exist=False)
    _require(not output_root.exists() and not output_root.is_symlink(),
             f"refusing to overwrite the audit output root: {output_root}")
    _require(run_root != output_root and not output_root.is_relative_to(run_root)
             and not run_root.is_relative_to(output_root),
             "audit output root must be independent from the producer run")

    wrapper = _verify_protected_wrapper_chain(
        [str(script_path.resolve()), *script_argv],
        pid=os.getpid(), ppid=os.getppid(), proc_root=Path("/proc"), environ=os.environ,
        auditor_root=ROOT, run_root=run_root, output_root=output_root, expected_leaf_args=script_argv,
    )
    _require(Path(args.auditor_source_root).resolve() == ROOT,
             "auditor source root differs from the executed completion leaf")
    auditor_root = _clean_commit(args.auditor_source_root, args.auditor_source_commit, "auditor source")
    host = _verify_host(args.expected_hostname)
    from SpecEmbedding.utils.storage import storage_environment

    storage_root = Path(wrapper["storage"]["root"])
    runtime_root = Path(wrapper["storage"]["runtime_root"])
    expected_storage_env = storage_environment(storage_root, runtime_root)
    _require(all(os.environ.get(key) == value for key, value in expected_storage_env.items()),
             "run_with_storage cache/temp environment differs from its registered roots")
    completion_chain = _verify_formal_terminal_chain(
        args, storage_root=storage_root, hostname=args.expected_hostname,
    )
    registration = completion_chain.pop("_registration_document")
    bound_files = completion_chain.pop("_bound_files")
    registered_gpu_runtime_root = _absolute_path(
        registration["runner"]["runtime_root"], "registered GPU runtime root", must_exist=True,
    )
    _require(runtime_root != registered_gpu_runtime_root
             and not runtime_root.is_relative_to(registered_gpu_runtime_root)
             and not registered_gpu_runtime_root.is_relative_to(runtime_root),
             "completion audit runtime must be independently rooted from the GPU training runtime")
    run_evidence = _verify_run_evidence(args, registration, completion_chain)
    source_equivalence = _verify_runtime_source_equivalence(
        Path(args.producer_source_root), auditor_root,
        producer_commit=args.producer_source_commit, auditor_commit=args.auditor_source_commit,
    )
    manifest = run_evidence.pop("manifest_document")
    from run_massspecgym_v15 import _audit_alignment_completion

    _require(Path(__import__("run_massspecgym_v15").ROOT).resolve() == auditor_root,
             "completion audit imported run_massspecgym_v15 from another source tree")
    audit_args = argparse.Namespace(output_root=run_root, device="cuda:0", optimize_alignment=True)
    alignment_audit, selection_audit = _audit_alignment_completion(audit_args, manifest)

    # Inputs are pinned before audit and checked again after it to close mutation races.
    _verify_input_records(run_evidence["inputs"])
    _require(_sha256_file(Path(run_evidence["manifest"]["path"])) == run_evidence["manifest"]["sha256"]
             and _sha256_file(Path(run_evidence["runtime_config"]["path"])) == run_evidence["runtime_config"]["sha256"]
             and _sha256_file(Path(run_evidence["status"]["path"])) == run_evidence["status"]["sha256"]
             and _sha256_file(Path(run_evidence["source_config"]["path"])) == run_evidence["source_config"]["sha256"],
             "producer manifest or config changed during completion audit")
    for evidence_path, expected_sha in bound_files.items():
        _require(_sha256_file(Path(evidence_path)) == expected_sha,
                 f"formal completion evidence changed during audit: {evidence_path}")
    final_terminal = _verify_training_main_inactive(
        {"main_identity": run_evidence["completion_chain"]["guard"]["main_identity"]},
        hostname=args.expected_hostname,
    )
    _require(final_terminal.get("terminal") is True,
             "A33 admitted training PID is not terminal after completion audit")
    final_dispatch = run_evidence["completion_chain"]["dispatch"]
    final_dispatch_terminal = _verify_recorded_process_inactive(
        final_dispatch["pid"], final_dispatch["starttime"], proc_root=Path("/proc"),
        hostname=args.expected_hostname, label="A33 dispatch launcher",
    )
    _require(final_dispatch_terminal.get("terminal") is True,
             "A33 dispatch launcher PID is not terminal after completion audit")
    _require(_git(auditor_root, "rev-parse", "HEAD") == args.auditor_source_commit
             and not _git(auditor_root, "status", "--porcelain", "--untracked-files=all")
             and _git(Path(args.producer_source_root), "rev-parse", "HEAD") == args.producer_source_commit
             and not _git(Path(args.producer_source_root), "status", "--porcelain", "--untracked-files=all"),
             "producer or auditor source changed during completion audit")
    receipt = {
        "schema_version": "a33-completion-audit-leaf-v1",
        "producer": run_evidence,
        "auditor": {
            "source_root": str(auditor_root),
            "commit": args.auditor_source_commit,
            "runtime_source_equivalence": source_equivalence,
        },
        "protected_leaf": {"memory": memory, "wrappers": wrapper, "host_visibility": host},
        "audit": {"alignment": alignment_audit, "selection": selection_audit},
    }
    receipt_path = _write_receipt_exclusive(output_root, receipt)
    return {
        "state": "complete_a33_alignment_completion_audit",
        "receipt": str(receipt_path),
        "sha256": _sha256_file(receipt_path),
    }
