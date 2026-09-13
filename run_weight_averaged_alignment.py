"""Fail-closed bridge from the registered A23 policy to the v1.5 runner.

Formal execution delegates preparation, baseline validation, alignment and
the run-directory contract to ``run_massspecgym_v15.py``.  This module only
binds the fixed-window policy and the audited A12 parent before that complete
runner is invoked.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
EXPECTED_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]
EXPECTED_COUNTS = {"train": 194119, "val": 19429, "test": 17556}
EXPECTED_ELIGIBLE = {"train": 194119, "val": 19423}
A12_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
A12_SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"
A12_AUDIT_SHA256 = "c6c5f8fcec134060328f8790ce7af912c613143d184731348607a37159b0fb6c"
A12_DECISION_SHA256 = "d1b0b1107dbb1dba9e2aaf766923f536b8e852addd2baca17f4439907add08dc"
A12_SOURCE_COMMIT = "e4b6ca5672d5741285cd62bde4d8693cea42101f"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Configuration is not a mapping: {path}")
    return value


def _git_receipt() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if status.strip():
        raise ValueError("A23 formal launch requires a clean fixed source worktree")
    return {"root": str(ROOT), "commit": commit, "status": status}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A23 fixed-window parameter-average alignment runner")
    parser.add_argument("--config", type=Path, required=True, help="Independent A23 params YAML")
    parser.add_argument("--data-path", type=Path,
                        help="Legacy direct-data path; formal runs derive the immutable prepared input from the parent")
    parser.add_argument("--validation-index", type=Path,
                        help="Legacy direct-index path; formal runs derive the immutable prepared index from the parent")
    parser.add_argument("--validation-graph-cache", type=Path)
    parser.add_argument("--candidate-training-input", type=Path,
                        help="Legacy candidate metadata path; formal runs derive the audited A12 candidate input")
    parser.add_argument("--fresh-parent-output", type=Path, required=True,
                        help="Completed fresh A12 optimization run or its validation directory")
    parser.add_argument("--parent-audit", type=Path, required=True,
                        help="Explicit completed A12 validation-audit receipt")
    parser.add_argument("--parent-decision", type=Path, required=True,
                        help="Explicit completed A12 final-decision receipt")
    parser.add_argument("--source-dir", type=Path,
                        help="Pinned MassSpecGym v1.5 raw source directory (optional when parent is a formal run)")
    parser.add_argument("--legacy-tsv", type=Path,
                        help="Pinned legacy MassSpecGym TSV (optional when parent is a formal run)")
    parser.add_argument("--prepared-data", type=Path,
                        help="Prepared complete MassSpecGym directory (optional when parent is a formal run)")
    parser.add_argument("--prepared-validation-index", type=Path,
                        help="Prepared complete validation index (optional when parent is a formal run)")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index for the formal runner")
    parser.add_argument("--output", type=Path, required=True, help="New formal optimization run directory")
    parser.add_argument("--device", required=True, choices=["cuda:0"], help="A23 is pinned to the visible cuda:0")
    parser.add_argument("--preflight", type=Path, help="Receipt path; defaults to <output>.preflight.json")
    parser.add_argument("--write-preflight", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Run the one bound train_align child")
    return parser


def _resolved(args: argparse.Namespace) -> argparse.Namespace:
    for name in ("config", "data_path", "validation_index", "validation_graph_cache", "candidate_training_input",
                 "fresh_parent_output", "parent_audit", "parent_decision", "source_dir", "legacy_tsv", "prepared_data", "prepared_validation_index",
                 "output", "preflight"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    if args.preflight is None:
        args.preflight = args.output.parent / f"{args.output.name}.preflight.json"
    return args


def _validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    model = raw.get("model")
    train = raw.get("train")
    align = train.get("align") if isinstance(train, dict) else None
    if not isinstance(model, dict) or not isinstance(align, dict):
        raise ValueError("A23 config must contain model and train.align mappings")
    averaging = align.get("weight_averaging")
    if averaging != {"enabled": True, "stage": "stage2", "window_size": 5}:
        raise ValueError("A23 config must explicitly enable the fixed stage2 window_size=5 policy")
    if model.get("type", "gine") != "gine" or set(model) - {"type", "spec_encoder", "mol_encoder", "align"}:
        raise ValueError("A23 is pinned to the original GINE double-tower model")
    if model.get("mol_encoder", {}).get("graph_policy") != "rdkit_sanitized":
        raise ValueError("A23 formal alignment requires rdkit_sanitized graphs")
    if raw.get("simulation_subset", {}).get("enabled", False):
        raise ValueError("A23 formal launch rejects simulation_subset profiles")
    fulltrain = raw.get("fulltrain", {})
    if fulltrain.get("v15", {}).get("alignment_seed") != 42:
        raise ValueError("A23 formal alignment requires seed 42")
    if fulltrain.get("expected_counts") != EXPECTED_COUNTS:
        raise ValueError("A23 expected fulltrain counts differ from the pinned v1.5 protocol")
    if fulltrain.get("exclude_val_query_indices") != EXPECTED_EXCLUSIONS:
        raise ValueError("A23 validation exclusions differ from the pinned v1.5 protocol")
    candidate = align.get("candidate_supervision", {})
    if (not isinstance(candidate, dict) or candidate.get("enabled") is not True
            or candidate.get("negative_count") != 16 or candidate.get("loss_weight") != 2):
        raise ValueError("A23 requires natural candidate CE with negative_count=16 and loss_weight=2")
    if align.get("batch_size") != 128 or align.get("batching") != "mass_blocks" or align.get("mass_block_size") != 32:
        raise ValueError("A23 requires the audited batch128 mass_blocks32 recipe")
    score_pool = align.get("score_pool_training", {})
    if isinstance(score_pool, dict) and score_pool.get("enabled", False):
        raise ValueError("A23 cannot combine score-pool training")
    if align.get("spectrum_initialization") is not None:
        raise ValueError("A23 must start both towers from fresh random initialization")
    forbidden = {"spectrum_auxiliary", "graph_global_context", "fingerprint_residual"}
    if forbidden.intersection(model):
        raise ValueError("A23 cannot combine auxiliary or alternate model branches")
    if align.get("metric_for_best") not in (None, "validation_top1_then_mrr"):
        raise ValueError("A23 requires top1-then-MRR retrieval selection")
    return {"model": model, "align": align, "expected_counts": EXPECTED_COUNTS,
            "eligible_counts": EXPECTED_ELIGIBLE, "exclusions": EXPECTED_EXCLUSIONS}


def _parent_bundle(parent_root: Path, audit_path: Path, decision_path: Path) -> dict[str, Any]:
    """Read only the selected A12 parent contract needed by the bridge."""

    parent_root = parent_root.expanduser().resolve()
    audit_path = audit_path.expanduser().resolve()
    decision_path = decision_path.expanduser().resolve()
    manifest_path = parent_root / "inputs_and_commands.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        alignment = parent_root / "alignment42_topk256"
        selection_path = alignment / "alignment_selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        checkpoint = alignment / "best_model_stage2.pth"
        if not checkpoint.is_file() or not selection_path.is_file():
            raise FileNotFoundError("Formal A12 parent is missing its selected checkpoint/selection")
        if (selection.get("checkpoint_sha256") != A12_CHECKPOINT_SHA256
                or selection.get("checkpoint_sha256") != sha256_file(checkpoint)
                or sha256_file(selection_path) != A12_SELECTION_SHA256):
            raise ValueError("A12 selected checkpoint changed after its selection receipt")
        if selection.get("fulltrain_audit", {}).get("formal_fulltrain") is not True:
            raise ValueError("A12 parent is not a formal full-training run")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        if (sha256_file(audit_path) != A12_AUDIT_SHA256
                or sha256_file(decision_path) != A12_DECISION_SHA256
                or audit.get("run") != str(parent_root)
                or audit.get("source_commit") != A12_SOURCE_COMMIT
                or audit.get("state") != "complete_validation_audit"
                or audit.get("selected_epoch") != 22
                or audit.get("full_epoch_counts") != EXPECTED_ELIGIBLE
                or audit.get("training_batching") != "mass_blocks"
                or audit.get("test_evaluated_by_this_audit") is not False
                or audit.get("candidate_training", {}).get("state") != "verified_full_candidate_replay"
                or audit.get("candidate_training", {}).get("queries_per_epoch") != EXPECTED_COUNTS["train"]
                or audit.get("candidate_training", {}).get("negative_sampling_replayed") is not True):
            raise ValueError("Pinned A12 completed audit is missing or does not match the formal parent")
        a12_decision = decision.get("decisions", {}).get("a12", {})
        if (decision.get("state") != "complete_finalization"
                or a12_decision.get("state") != "final_decision"
                or a12_decision.get("promoted") is not True
                or a12_decision.get("selected_epoch") != 22
                or a12_decision.get("checkpoint_sha256") != A12_CHECKPOINT_SHA256
                or a12_decision.get("selection_sha256") != A12_SELECTION_SHA256
                or a12_decision.get("audit") != str(audit_path)
                or a12_decision.get("audit_sha256") != A12_AUDIT_SHA256
                or a12_decision.get("test_used") is not False
                or a12_decision.get("all_audited_candidate_review", {}).get("test_used_for_decision") is not False):
            raise ValueError("Pinned A12 final decision is missing or out of scope")
        runtime_path = parent_root / "runtime_params.yaml"
        runtime = _load_yaml(runtime_path) if runtime_path.is_file() else manifest.get("runtime_config")
        if not isinstance(runtime, dict):
            raise ValueError("Formal A12 parent has no runtime configuration")
        if (manifest.get("git_commit") != A12_SOURCE_COMMIT
                or manifest.get("runtime_config") != runtime
                or selection.get("training_config") != runtime.get("train", {}).get("align")
                or selection.get("model_config") != runtime.get("model")
                or manifest.get("prepared_input", {}).get("directory") is None):
            raise ValueError("A12 manifest, runtime_params, and selected configuration are not identical")
        inputs = manifest.get("inputs", {})
        return {
            "kind": "formal_run", "root": parent_root, "manifest": manifest,
            "manifest_path": manifest_path, "manifest_sha256": sha256_file(manifest_path),
            "selection": selection, "selection_path": selection_path,
            "selection_sha256": sha256_file(selection_path), "checkpoint": checkpoint,
            "checkpoint_sha256": sha256_file(checkpoint), "runtime": runtime,
            "runtime_path": runtime_path, "inputs": inputs,
            "audit_path": audit_path, "audit_sha256": A12_AUDIT_SHA256,
            "decision_path": decision_path, "decision_sha256": A12_DECISION_SHA256,
        }
    metrics_path = parent_root / "metrics.json"
    snapshot_path = parent_root / "baseline_epoch000.pt"
    if not metrics_path.is_file() or not snapshot_path.is_file():
        raise FileNotFoundError("Fresh A12 parent must be a formal run or a complete validation directory")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "kind": "validation_directory", "root": parent_root,
        "metrics_path": metrics_path, "snapshot_path": snapshot_path,
        "metrics": metrics, "metrics_sha256": sha256_file(metrics_path),
        "snapshot_sha256": sha256_file(snapshot_path),
    }


def _derive_formal_inputs(args: argparse.Namespace, parent: dict[str, Any]) -> argparse.Namespace:
    """Fill immutable v1.5 paths from the audited parent manifest."""

    if parent["kind"] != "formal_run":
        missing = [name for name in ("source_dir", "legacy_tsv", "prepared_data", "prepared_validation_index")
                   if getattr(args, name) is None]
        if missing:
            raise ValueError("A formal A23 bridge needs an audited formal A12 parent or explicit " + ", ".join(missing))
        return args
    inputs = parent["inputs"]

    def input_path(name: str) -> Path:
        item = inputs.get(name)
        if not isinstance(item, dict) or not item.get("path"):
            raise ValueError(f"A12 parent manifest has no pinned input: {name}")
        return Path(item["path"]).resolve()

    prepared = parent["manifest"].get("prepared_input")
    prepared_validation = parent["manifest"].get("prepared_validation")
    graph = parent["manifest"].get("validation_graph_cache")
    candidates = inputs.get("training_candidates")
    args.source_dir = args.source_dir or input_path("MassSpecGym1.5.tsv").parent
    args.legacy_tsv = args.legacy_tsv or input_path("legacy_tsv")
    if args.prepared_data is None:
        if not isinstance(prepared, dict) or not prepared.get("directory"):
            raise ValueError("A12 parent has no prepared full dataset binding")
        args.prepared_data = Path(prepared["directory"]).resolve()
    if args.prepared_validation_index is None:
        if not isinstance(prepared_validation, dict) or not prepared_validation.get("path"):
            raise ValueError("A12 parent has no prepared validation index binding")
        args.prepared_validation_index = Path(prepared_validation["path"]).resolve()
    if args.validation_graph_cache is None:
        if not isinstance(graph, dict) or not graph.get("directory"):
            raise ValueError("A12 parent has no validation graph-cache binding")
        args.validation_graph_cache = Path(graph["directory"]).resolve()
    if args.candidate_training_input is None:
        if not isinstance(candidates, dict) or not candidates.get("path"):
            raise ValueError("A12 parent has no natural candidate metadata binding")
        args.candidate_training_input = Path(candidates["path"]).resolve()
    args.data_path = args.data_path or args.prepared_data
    return args


def _without_weight_averaging(raw: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(raw)
    align = value.get("train", {}).get("align", {})
    if isinstance(align, dict):
        align.pop("weight_averaging", None)
        if isinstance(align.get("score_pool_training"), dict) and not align["score_pool_training"].get("enabled", False):
            # The complete v1.5 runner materializes the inactive score-pool
            # default even when the pinned A12 runtime predates that field.
            align.pop("score_pool_training")
    # The formal runner writes its own save directory/device into the runtime
    # receipt.  These fields do not alter the A12 model or training recipe.
    if isinstance(value.get("general"), dict):
        value["general"].pop("save_dir", None)
        value["general"].pop("device", None)
    if isinstance(value.get("data"), dict):
        for key in ("cache_path", "pubchem_cache_path"):
            value["data"].pop(key, None)
    return value


def _validate_against_a12(raw: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    validated = _validate_config(raw)
    if parent["kind"] != "formal_run":
        return validated
    parent_runtime = parent["runtime"]
    if _without_weight_averaging(raw) != _without_weight_averaging(parent_runtime):
        raise ValueError("A23 runtime differs from the audited A12 recipe beyond weight_averaging")
    parent_align = parent_runtime.get("train", {}).get("align", {}).get("candidate_supervision")
    candidate = raw["train"]["align"]["candidate_supervision"]
    if candidate != parent_align:
        raise ValueError("A23 natural candidate CE settings differ from audited A12")
    if "sampling" in candidate or "partition_correction" in candidate:
        raise ValueError("A23 cannot add candidate sampling or partition correction")
    parent_data = parent_runtime.get("data", {})
    data = raw.get("data", {})
    for key in ("cache_path", "pubchem_cache_path"):
        path = data.get(key)
        old_path = parent_data.get(key)
        if (not isinstance(path, str) or not Path(path).is_absolute()
                or path == old_path or (isinstance(old_path, str) and path == old_path)):
            raise ValueError(f"A23 requires an independent writable runtime path for data.{key}")
    parent_model = parent["selection"].get("model_config")
    if parent_model is not None and raw.get("model") != parent_model:
        raise ValueError("A23 model construction differs from the selected A12 parent")
    return validated


def _formal_parent_checkpoint(parent: dict[str, Any]) -> Path:
    if parent["kind"] == "formal_run":
        return parent["checkpoint"]
    # A legacy validation directory is allowed only for the old CPU fixture;
    # production A23 must provide the formal selected A12 run.
    raise ValueError("Formal A23 execution requires the complete A12 optimization parent run")


def _build_formal_preflight(args: argparse.Namespace) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    if args.output.exists():
        raise FileExistsError(f"A23 formal output must be new: {args.output}")
    parent = _parent_bundle(args.fresh_parent_output, args.parent_audit, args.parent_decision)
    args = _derive_formal_inputs(args, parent)
    raw = _load_yaml(args.config)
    validated = _validate_against_a12(raw, parent)
    output_root = args.output.resolve()
    configured_runtime_root = os.environ.get("SPECEMBEDDING_RUNTIME_ROOT")
    runtime_roots = [] if configured_runtime_root is None else [Path(configured_runtime_root).expanduser().resolve()]
    for key in ("cache_path", "pubchem_cache_path"):
        cache_path = Path(raw["data"][key]).resolve()
        if not any(cache_path == root or root in cache_path.parents for root in (output_root, *runtime_roots)):
            raise ValueError(f"A23 data.{key} must be inside the independent runtime/output root")
    for name in ("source_dir", "legacy_tsv", "prepared_data", "prepared_validation_index",
                 "validation_graph_cache", "candidate_training_input"):
        value = getattr(args, name)
        if value is None or not value.exists():
            raise FileNotFoundError(f"A23 formal input is missing: {name}={value}")
    checkpoint = _formal_parent_checkpoint(parent)
    # The child is the existing complete v1.5 runner.  Its dry-run receipt is
    # authoritative for source/config/data/candidate/graph/runtime bindings.
    command = [sys.executable, str(ROOT / "run_massspecgym_v15.py"),
               "--source-dir", str(args.source_dir), "--legacy-tsv", str(args.legacy_tsv),
               "--output-root", str(args.output), "--gpus", str(args.gpu), "--device", args.device,
               "--prepared-data", str(args.prepared_data),
               "--prepared-validation-index", str(args.prepared_validation_index),
               "--validation-graph-cache", str(args.validation_graph_cache),
               "--optimize-alignment", "--baseline-checkpoint", str(checkpoint),
               "--checkpoint-model-config", "--alignment-training-candidates",
               str(args.candidate_training_input)]
    child_env = os.environ.copy()
    child_env["SPECEMBEDDING_CONFIG"] = str(args.config)
    child_env["SPECEMBEDDING_REQUIRE_CUDA"] = "1"
    child = subprocess.run([*command, "--dry-run"], cwd=ROOT, env=child_env,
                           check=False, capture_output=True, text=True)
    if child.returncode:
        raise RuntimeError(f"Complete v1.5 preflight failed: {child.stderr[-4000:]}")
    try:
        child_manifest = json.loads(child.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("Complete v1.5 preflight did not return JSON") from error
    child_runtime = child_manifest.get("runtime_config")
    if not isinstance(child_runtime, dict):
        raise ValueError("Complete v1.5 preflight returned no runtime configuration")
    if child_runtime.get("train", {}).get("align", {}).get("weight_averaging") != raw["train"]["align"]["weight_averaging"]:
        raise ValueError("Formal v1.5 runner did not bind A23 weight_averaging settings")
    if _without_weight_averaging(child_runtime) != _without_weight_averaging(raw):
        raise ValueError("Complete v1.5 runner changed the A12 scientific recipe")
    if (child_manifest.get("source_config") != str(args.config)
            or child_manifest.get("source_config_sha256") != sha256_file(args.config)):
        raise ValueError("Complete v1.5 runner did not bind the actual A23 source config")
    if child_manifest.get("prepared_input", {}).get("directory") != str(args.prepared_data):
        raise ValueError("Complete v1.5 runner changed the prepared full-data input")
    child_inputs = child_manifest.get("inputs", {})
    require_baseline = {
        "path": str(checkpoint),
        "sha256": sha256_file(checkpoint),
    }
    if child_inputs.get("baseline_checkpoint") != require_baseline:
        raise ValueError("Complete v1.5 runner did not bind the selected A12 checkpoint")
    gpu_pool = child_manifest.get("gpu_pool")
    if (child_manifest.get("device") != args.device or not isinstance(gpu_pool, dict)
            or set(gpu_pool) != {str(args.gpu)} or not isinstance(gpu_pool[str(args.gpu)], str)
            or not gpu_pool[str(args.gpu)]):
        raise ValueError("Complete v1.5 runner did not bind the requested physical GPU UUID")
    if child_manifest.get("validation_graph_cache", {}).get("directory") != str(args.validation_graph_cache):
        raise ValueError("Complete v1.5 runner changed the validation graph-cache binding")
    if child_manifest.get("prepared_validation", {}).get("queries") != EXPECTED_ELIGIBLE["val"]:
        raise ValueError("Complete v1.5 runner did not bind the complete eligible validation split")
    source = _git_receipt()
    if child_manifest.get("git_commit") != source.get("commit"):
        raise ValueError("Complete v1.5 runner and A23 bridge use different source commits")
    parent_binding = {
        "root": str(parent["root"]),
        "selection": str(parent.get("selection_path", "")),
        "selection_sha256": parent.get("selection_sha256"),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "a12_audit": str(parent.get("audit_path", "")),
        "a12_audit_sha256": parent.get("audit_sha256"),
        "a12_decision": str(parent.get("decision_path", "")),
        "a12_decision_sha256": parent.get("decision_sha256"),
    }
    manifest = {
        "schema_version": 3, "policy": "a23_fixed_window_parameter_average_formal_v15",
        "source": source, "config": validated, "parent": parent_binding,
        "formal_runner": child_manifest, "output": str(args.output), "device": args.device,
        "runtime_root": None if configured_runtime_root is None else str(runtime_roots[0]),
        "command": command, "environment": {
            "SPECEMBEDDING_CONFIG": str(args.config),
            "SPECEMBEDDING_REQUIRE_CUDA": "1",
            **({"SPECEMBEDDING_RUNTIME_ROOT": str(runtime_roots[0])} if runtime_roots else {}),
        },
        "expected_counts": EXPECTED_ELIGIBLE, "exclusions": EXPECTED_EXCLUSIONS,
        "test_evaluated": False,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return manifest, command, manifest["environment"]


def _write_or_verify(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError(f"Existing preflight receipt differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def main(argv: list[str] | None = None) -> int:
    args = _resolved(_parser().parse_args(argv))
    try:
        # The executable path is deliberately the complete v1.5 runner.  A
        # real command always binds the audited A12 parent and formal
        # run-directory contract before any child can start.
        manifest, command, environment = _build_formal_preflight(args)
        if args.write_preflight:
            _write_or_verify(args.preflight, manifest)
        print(json.dumps({"preflight": str(args.preflight), "manifest": manifest, "command": command},
                         indent=2, sort_keys=True))
        if not args.execute:
            return 0
        if not args.preflight.is_file():
            raise FileNotFoundError(f"--execute requires an existing preflight receipt: {args.preflight}")
        if json.loads(args.preflight.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Preflight receipt changed before execution")
        child_environment = os.environ.copy()
        child_environment.update(environment)
        result = subprocess.run(command, cwd=ROOT, env=child_environment, check=False)
        if result.returncode:
            return result.returncode
        # Preserve the bridge-level parent/config contract inside the formal
        # run before the public audit reads it.  The child manifest alone
        # cannot attest that the fixed A12 decision was the launch parent.
        _write_or_verify(args.output / "a23_bridge_preflight.json", manifest)
        from SpecEmbedding.utils.optimization_audit import audit_weight_averaged_optimization_run

        audit = audit_weight_averaged_optimization_run(args.output)
        _write_or_verify(args.output / "optimization_audit.json", audit)
        print(json.dumps({"state": "complete", "audit": audit}, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        print(f"A23 runner failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
