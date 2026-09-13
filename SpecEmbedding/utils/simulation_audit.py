"""Independent CPU audit for the A24 simulation=True alignment subset.

The production A24 entry point deliberately uses the existing complete-epoch
training mechanics while recording a different (registered) subset scope.  A
full optimization audit therefore cannot be reused by changing its guards:
this module composes its saved-score, trajectory, resource and metric helpers
with independent subset and parent bindings.

This module never evaluates a model and never opens a test prediction.  The
formal entry point audits only the 9,728-query validation view and the saved
training-source receipts needed to prove that the 99,341 training queries were
visited and sampled with the registered natural-candidate rule.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml

from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.optimization_audit import (
    METRICS,
    audit_resource_profiles,
    audit_snapshot,
    audit_trajectory,
    compare_metrics,
)
from SpecEmbedding.utils.retrieval_validation import PROTOCOL
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex, load_training_candidates

PROFILE = "massspecgym_v15_simulation_true_a24"
DATASET_VERSION = "1.5"
FULL_COUNTS = {"train": 194119, "val": 19429, "test": 17556}
SIMULATION_COUNTS = {"train": 99341, "val": 9734, "test": 9954}
ELIGIBLE_COUNTS = {"train": 99341, "val": 9728}
EXPECTED_VALIDATION_MOLECULES = 827600
VAL_EXCLUSIONS = (7686, 7687, 7688, 8464, 8465, 8466)
EXPECTED_SEED = 42
EXPECTED_BATCH_SIZE = 128
EXPECTED_NEGATIVE_COUNT = 16
A12_PARENT_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
EXPECTED_PROFILE_FLAGS = {
    "formal_fulltrain": False,
    "formal_profile": True,
    "training_scope": "simulation_true_eligible_subset",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _require(path.is_file(), f"Missing JSON audit artifact: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Audit JSON must be an object: {path}")
    return value


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _require(path.is_file(), f"Missing YAML audit artifact: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Audit YAML must be a mapping: {path}")
    return value


def _sha(path: str | Path) -> str:
    path = Path(path)
    _require(path.is_file(), f"Missing bound artifact: {path}")
    return sha256_file(path)


def _bound_path(entry: Any, *, name: str) -> tuple[Path, str]:
    _require(isinstance(entry, dict) and set(entry) >= {"path", "sha256"},
             f"{name} must contain path and sha256")
    path = Path(entry["path"]).resolve()
    digest = _sha(path)
    _require(digest == entry["sha256"], f"{name} fingerprint mismatch: {path}")
    return path, digest


def _int_ids(values: Iterable[int], *, name: str, expected: int | None = None) -> list[int]:
    result = [int(value) for value in values]
    _require(all(isinstance(value, int) and value >= 0 for value in result),
             f"{name} contains an invalid query ID")
    _require(len(result) == len(set(result)), f"{name} contains duplicate query IDs")
    _require(expected is None or len(result) == expected,
             f"{name} count differs: expected {expected}, observed {len(result)}")
    return result


def _raw_index_sha(values: Iterable[int]) -> str:
    return hashlib.sha256(np.asarray(list(values), dtype="<i8").tobytes()).hexdigest()


def _json_sha(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _record_artifact_hash(hashes: dict[str, str], path: str | Path, digest: str | None = None) -> None:
    """Record one file binding while rejecting conflicting duplicate claims."""

    resolved = Path(path).resolve()
    observed = _sha(resolved)
    expected = observed if digest is None else digest
    _require(observed == expected, f"Bound artifact fingerprint mismatch: {resolved}")
    prior = hashes.get(str(resolved))
    _require(prior is None or prior == expected,
             f"Conflicting fingerprints for bound artifact: {resolved}")
    hashes[str(resolved)] = expected


def _collect_bound_hashes(value: Any, hashes: dict[str, str]) -> None:
    """Collect and independently verify nested ``path``/``sha256`` bindings."""

    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            _record_artifact_hash(hashes, value["path"], value["sha256"])
        for key, child in value.items():
            # The map is populated by this collector; walking it while adding
            # entries would make the traversal self-mutating.
            if key != "artifact_sha256":
                _collect_bound_hashes(child, hashes)
    elif isinstance(value, list):
        for child in value:
            _collect_bound_hashes(child, hashes)


def _resolve_alignment_dir(run_root: str | Path) -> tuple[Path, Path]:
    root = Path(run_root).resolve()
    if root.name == "alignment42_topk256":
        return root.parent, root
    alignment = root / "alignment42_topk256"
    _require(alignment.is_dir(), f"Missing A24 alignment directory: {alignment}")
    return root, alignment


def _load_torch(path: str | Path) -> dict[str, Any]:
    value = torch.load(path, map_location="cpu", weights_only=False)
    _require(isinstance(value, dict), f"Torch audit artifact must be a mapping: {path}")
    return value


def _payload_equal(left: Any, right: Any) -> bool:
    """Compare a saved index payload without relying on object identity."""

    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and left.shape == right.shape and np.array_equal(left, right))
    if isinstance(left, dict) or isinstance(right, dict):
        return (isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys()
                and all(_payload_equal(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (isinstance(left, type(right)) and len(left) == len(right)
                and all(_payload_equal(a, b) for a, b in zip(left, right, strict=True)))
    return left == right


def _current_runtime_versions() -> dict[str, str]:
    """Return the versions that determine the CPU audit and graph protocol."""

    result = {"python": sys.version.split()[0]}
    for package, key in (("torch", "torch"), ("torch-geometric", "torch-geometric"),
                         ("rdkit", "rdkit"), ("matchms", "matchms"), ("torchmetrics", "torchmetrics")):
        try:
            result[key] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[key] = "unavailable"
    return result


def _audit_inputs_manifest(root: Path, runtime_path: Path, runtime: dict[str, Any]) -> dict[str, Any]:
    """Bind runner inputs, source commit/files and runtime versions."""

    path = root / "inputs_and_commands.json"
    manifest = _read_json(path)
    _require(manifest.get("runtime_config") == runtime,
             "A24 inputs_and_commands runtime differs from runtime_params.yaml")
    source_config = manifest.get("source_config")
    source_sha = manifest.get("source_config_sha256")
    _require(isinstance(source_config, str) and isinstance(source_sha, str),
             "A24 inputs_and_commands source config binding is incomplete")
    _require(_sha(source_config) == source_sha, "A24 source config fingerprint mismatch")
    _require(isinstance(manifest.get("git_commit"), str) and manifest["git_commit"],
             "A24 source commit binding is missing")
    versions = manifest.get("runtime_versions")
    version_keys = ("python", "torch", "torch-geometric", "rdkit", "matchms", "torchmetrics")
    _require(isinstance(versions, dict) and all(versions.get(key) for key in version_keys),
             "A24 runtime version binding is incomplete")
    current_versions = _current_runtime_versions()
    _require(versions == current_versions,
             f"A24 runtime versions differ from the audit environment: recorded={versions!r}, current={current_versions!r}")
    _require(current_versions["torchmetrics"] == "1.8.2",
             "A24 requires torchmetrics 1.8.2 for stable retrieval ranking")
    inputs = manifest.get("inputs")
    _require(isinstance(inputs, dict) and inputs, "A24 source input inventory is missing")
    fingerprints = {}
    for name, entry in inputs.items():
        path_entry, digest = _bound_path(entry, name=f"A24 input {name}")
        fingerprints[name] = {"path": str(path_entry), "sha256": digest}
    source_files = manifest.get("source_files")
    if source_files is None:
        source_files = manifest.get("source_files_sha256")
    _require(isinstance(source_files, dict) and source_files,
             "A24 source file inventory is missing")
    source_fingerprints = {}
    for name, entry in source_files.items():
        if isinstance(entry, dict):
            source_path, source_digest = _bound_path(entry, name=f"A24 source file {name}")
        else:
            _require(isinstance(name, str) and Path(name).is_absolute() and isinstance(entry, str),
                     f"A24 source file {name} must bind an absolute path and sha256")
            source_path, source_digest = Path(name).resolve(), entry
            _require(_sha(source_path) == source_digest,
                     f"A24 source file fingerprint mismatch: {source_path}")
        source_fingerprints[str(source_path)] = {"path": str(source_path), "sha256": source_digest}
    return {"path": str(path), "sha256": _sha(path), "source_config": {
        "path": str(Path(source_config).resolve()), "sha256": source_sha},
        "git_commit": manifest["git_commit"], "runtime_versions": versions,
        "runtime_versions_verified": current_versions,
        "source_files": source_fingerprints, "inputs": fingerprints,
        "runtime_config_sha256": _sha(runtime_path)}


def validate_profile_scope(manifest: dict[str, Any], *, require_indices: bool = True) -> dict[str, Any]:
    """Validate the immutable A24 fields without importing the training runner.

    The formal entry point additionally calls ``simulation_subset``'s source
    verifier.  Keeping this small structural check separate makes synthetic
    tests able to exercise scope rejection without manufacturing the complete
    231,104-row source inventory.
    """

    _require(isinstance(manifest, dict), "A24 profile manifest must be a mapping")
    _require(manifest.get("profile") == PROFILE, "Wrong A24 profile")
    _require(manifest.get("dataset_version") == DATASET_VERSION, "A24 dataset version changed")
    _require(manifest.get("original_validation_exclusions") == list(VAL_EXCLUSIONS),
             "A24 original validation exclusions changed")
    _require(manifest.get("split_counts") == FULL_COUNTS, "A24 full split counts changed")
    _require(manifest.get("simulation_counts") == SIMULATION_COUNTS,
             "A24 simulation counts changed")
    _require(manifest.get("eligible_counts", {}).get("train") == ELIGIBLE_COUNTS["train"],
             "A24 eligible training count changed")
    _require(manifest.get("eligible_counts", {}).get("val") == ELIGIBLE_COUNTS["val"],
             "A24 eligible validation count changed")
    indices = manifest.get("raw_query_indices")
    _require(isinstance(indices, dict), "A24 raw query index inventory is missing")
    if require_indices:
        train = _int_ids(indices.get("train", []), name="A24 train raw query indices",
                          expected=ELIGIBLE_COUNTS["train"])
        val = _int_ids(indices.get("val", []), name="A24 validation raw query indices",
                       expected=ELIGIBLE_COUNTS["val"])
        test = _int_ids(indices.get("test", []), name="A24 test raw query indices",
                        expected=SIMULATION_COUNTS["test"])
        _require(train == sorted(train) and val == sorted(val) and test == sorted(test),
                 "A24 raw query indices must preserve source order")
        _require(_raw_index_sha(train) == manifest.get("raw_query_indices_sha256", {}).get("train"),
                 "A24 training raw query fingerprint changed")
        _require(_raw_index_sha(val) == manifest.get("raw_query_indices_sha256", {}).get("val"),
                 "A24 validation raw query fingerprint changed")
        _require(_raw_index_sha(test) == manifest.get("raw_query_indices_sha256", {}).get("test"),
                 "A24 test raw query fingerprint changed")
        _require(not set(VAL_EXCLUSIONS) & set(val),
                 "A24 validation view still contains an original exclusion")
        return {"train": train, "val": val, "test": test}
    return {split: list(indices.get(split, [])) for split in ("train", "val", "test")}


def validate_runtime_scope(runtime: dict[str, Any], manifest: dict[str, Any], *, validate_recipe: bool = True) -> dict[str, Any]:
    """Bind runtime YAML to the subset flags and complete expected counts."""

    if validate_recipe:
        from SpecEmbedding.utils.simulation_subset import validate_a12_recipe

        validate_a12_recipe(runtime, profile_runtime=True)
    subset = runtime.get("simulation_subset")
    _require(isinstance(subset, dict), "Runtime has no simulation_subset binding")
    for key, value in EXPECTED_PROFILE_FLAGS.items():
        _require(subset.get(key) == value, f"Runtime {key} is not bound to A24")
    _require(subset.get("profile") == PROFILE and subset.get("manifest") == manifest["_path"],
             "Runtime profile manifest path differs from the bound manifest")
    _require(runtime.get("general", {}).get("seed") == EXPECTED_SEED,
             "A24 runtime seed is not 42")
    _require(runtime.get("fulltrain", {}).get("expected_counts") == {
        "train": ELIGIBLE_COUNTS["train"], "val": ELIGIBLE_COUNTS["val"], "test": FULL_COUNTS["test"]
    }, "A24 runtime counts changed")
    _require(runtime.get("fulltrain", {}).get("exclude_val_query_indices") == [],
             "A24 runtime must have no local validation exclusions")
    _require(runtime.get("train", {}).get("align", {}).get("batch_size") == EXPECTED_BATCH_SIZE,
             "A24 runtime batch size changed")
    align = runtime.get("train", {}).get("align", {})
    _require(align.get("batching") == "mass_blocks" and align.get("mass_block_size") == 32,
             "A24 runtime mass-block batching changed")
    candidate = align.get("candidate_supervision", {})
    _require(candidate.get("enabled") is True and candidate.get("negative_count") == EXPECTED_NEGATIVE_COUNT
             and candidate.get("loss_weight") == 2.0,
             "A24 natural candidate supervision changed")
    return {"profile": PROFILE, "counts": dict(runtime["fulltrain"]["expected_counts"]),
            "seed": EXPECTED_SEED, "formal_profile": True, "formal_fulltrain": False}


def _profile_manifest(path: str | Path) -> tuple[dict[str, Any], Path, str]:
    path = Path(path).resolve()
    manifest = _read_json(path)
    manifest["_path"] = str(path)
    validate_profile_scope(manifest)
    # This import is intentionally limited to the formal entry point.  It
    # verifies all source/code fingerprints but is never used to construct a
    # profile or to import a runner from the audit module.
    from SpecEmbedding.utils.simulation_subset import validate_profile_manifest

    validate_profile_manifest({key: value for key, value in manifest.items() if key != "_path"}, require_sources=True)
    return manifest, path, _sha(path)


def validate_selection_scope(selection: dict[str, Any], manifest: dict[str, Any], runtime: dict[str, Any], *,
                            validate_recipe: bool = True) -> dict[str, Any]:
    """Verify the A24 scope encoded in alignment_selection.json."""

    audit = selection.get("fulltrain_audit")
    _require(isinstance(audit, dict), "Selection is missing fulltrain_audit")
    _require(audit.get("formal_fulltrain") is False and audit.get("formal_profile") is True,
             "Selection scope must be formal_profile=True and formal_fulltrain=False")
    _require(audit.get("profile") == PROFILE and audit.get("training_scope") == EXPECTED_PROFILE_FLAGS["training_scope"],
             "Selection profile scope changed")
    _require(audit.get("dataset_version") == DATASET_VERSION,
             "Selection dataset version changed")
    _require(audit.get("expected_epoch_counts") == {
        "train": ELIGIBLE_COUNTS["train"], "val": ELIGIBLE_COUNTS["val"]
    }, "Selection epoch counts are not the A24 subset counts")
    _require(selection.get("seed") == EXPECTED_SEED and selection.get("exclude_val_query_indices") == [],
             "Selection seed or local exclusions changed")
    _require(isinstance(selection.get("device"), str) and selection["device"].startswith("cuda:"),
             "A24 formal alignment must record an explicit CUDA device")
    report = audit.get("validation_exclusion_report")
    _require(isinstance(report, dict), "Selection is missing original validation exclusion report")
    _require(report.get("query_indices") == list(VAL_EXCLUSIONS),
             "Selection lost the six original validation exclusions")
    _require(report.get("eligible_source_query_indices") == manifest["raw_query_indices"]["val"],
             "Selection validation source IDs differ from profile")
    _require(selection.get("training_config") == runtime.get("train", {}).get("align"),
             "Selection training configuration differs from runtime")
    _require(selection.get("model_config") == runtime.get("model"),
             "Selection model configuration differs from runtime")
    snapshot = selection.get("config_snapshot", {})
    _require(snapshot.get("augmentation") == runtime.get("augmentation"),
             "Selection augmentation differs from runtime")
    _require(snapshot.get("data", {}).get("tokenizer") == runtime.get("data", {}).get("tokenizer"),
             "Selection tokenizer configuration differs from runtime")
    _require(snapshot.get("fulltrain", {}).get("expected_counts") == runtime.get("fulltrain", {}).get("expected_counts"),
             "Selection fulltrain counts differ from runtime")
    validate_runtime_scope(runtime, manifest, validate_recipe=validate_recipe)
    return {"profile": PROFILE, "formal_fulltrain": False, "formal_profile": True,
            "training_scope": EXPECTED_PROFILE_FLAGS["training_scope"],
            "expected_epoch_counts": dict(audit["expected_epoch_counts"]),
            "original_validation_exclusions": list(VAL_EXCLUSIONS)}


def validate_epoch_receipts(audit: dict[str, Any], stage: dict[str, Any], runtime: dict[str, Any]) -> None:
    """Check every stage2 count, seed and mass-block mapping receipt."""

    align = runtime["train"]["align"]
    _require(stage.get("configured_epochs") == align["epochs_stage2"] == 100
             and stage.get("patience") == align["patience"] == 5
             and stage.get("metric_for_best") == "validation_top1_then_mrr",
             "A24 stage2 configured epochs/patience/selection rule changed")
    _require(audit.get("training_batching") == "mass_blocks", "A24 training batching receipt changed")
    epochs = audit.get("epochs")
    _require(isinstance(epochs, list) and len(epochs) == stage.get("stop_epoch"),
             "A24 fulltrain epoch receipts are incomplete")
    for number, epoch in enumerate(epochs, 1):
        _require({key: epoch.get(key) for key in ("stage", "epoch", "train", "val")} == {
            "stage": "stage2", "epoch": number, "train": ELIGIBLE_COUNTS["train"],
            "val": ELIGIBLE_COUNTS["val"]}, f"A24 epoch count receipt differs at epoch {number}")
        batching = epoch.get("batching")
        _require(isinstance(batching, dict)
                 and batching.get("scheme") == "mass_blocks"
                 and batching.get("epoch") == number
                 and batching.get("seed") == EXPECTED_SEED
                 and batching.get("queries") == ELIGIBLE_COUNTS["train"]
                 and batching.get("unique_queries") == ELIGIBLE_COUNTS["train"]
                 and batching.get("batch_size") == EXPECTED_BATCH_SIZE
                 and batching.get("block_size") == align["mass_block_size"]
                 and all(isinstance(batching.get(key), str) and len(batching[key]) == 64
                         and not set(batching[key]) - set("0123456789abcdef")
                         for key in ("mass_sha256", "order_sha256")),
                 f"A24 mass-block receipt differs at epoch {number}")


def _status_complete(status: dict[str, Any]) -> None:
    _require(status.get("state") == "complete", "A24 runner status is not complete")
    stages = status.get("stages")
    _require(isinstance(stages, list) and stages, "A24 runner stage receipt is missing")
    _require(all(isinstance(row, dict) and row.get("state") == "complete" for row in stages),
             "A24 runner has an incomplete stage")
    alignment_rows = [row for row in stages if row.get("name") in {"alignment42", "alignment", "simulation_alignment"}]
    _require(len(alignment_rows) == 1, "A24 runner has no unique completed alignment stage receipt")
    evidence = alignment_rows[0].get("audit") or alignment_rows[0].get("receipt") or alignment_rows[0].get("outputs")
    _require(isinstance(evidence, dict) and any(key in evidence for key in ("checkpoint_sha256", "selection_sha256", "epochs")),
             "A24 alignment stage lacks a substantive success receipt")


def _check_status(run_root: Path, explicit: str | Path | None, runtime_path: Path) -> dict[str, Any]:
    path = Path(explicit).resolve() if explicit else run_root / "status.json"
    status = _read_json(path)
    _status_complete(status)
    _require(status.get("runtime_config_sha256") == _sha(runtime_path),
             "A24 runner status is not bound to runtime_params.yaml")
    alignment_row = next(row for row in status["stages"]
                         if row.get("name") in {"alignment42", "alignment", "simulation_alignment"})
    alignment = run_root / "alignment42_topk256"
    checkpoint = alignment / "best_model_stage2.pth"
    selection = alignment / "alignment_selection.json"
    evidence = alignment_row.get("audit") or alignment_row.get("receipt") or alignment_row.get("outputs")
    _require(isinstance(evidence, dict)
             and evidence.get("checkpoint_sha256") == _sha(checkpoint)
             and evidence.get("selection_sha256") == _sha(selection)
             and isinstance(evidence.get("epochs"), int) and evidence["epochs"] > 0,
             "A24 alignment status evidence is not bound to the selected subset artifacts")
    return {"path": str(path), "sha256": _sha(path), "state": status["state"],
            "runtime_config_sha256": status["runtime_config_sha256"],
            "alignment_evidence": evidence,
            "stages": [{"name": row["name"], "state": row["state"]} for row in status["stages"]]}


def audit_parent_full_loader(parent_run: str | Path) -> dict[str, Any]:
    """Audit only the A12 full-loader binding needed as the parent reference.

    This intentionally does not load a parent score snapshot or any test
    prediction.  It proves the parent used 194119/19429/six exclusions; the
    actual comparison below is always made against a separate fresh 9,728-row
    parent snapshot and metrics receipt.
    """

    root, alignment = _resolve_alignment_dir(parent_run)
    runtime_path = root / "runtime_params.yaml"
    runtime = _read_yaml(runtime_path)
    fulltrain = runtime.get("fulltrain", {})
    _require(fulltrain.get("expected_counts") == FULL_COUNTS,
             "Parent A12 full-loader counts are not 194119/19429/17556")
    _require(fulltrain.get("exclude_val_query_indices") == list(VAL_EXCLUSIONS),
             "Parent A12 full-loader exclusions are not the six original rows")
    inputs_path = root / "inputs_and_commands.json"
    inputs = _read_json(inputs_path)
    _require(inputs.get("runtime_config") == runtime,
             "Parent A12 inputs_and_commands runtime differs from runtime_params.yaml")
    _require(isinstance(inputs.get("source_config"), str)
             and inputs.get("source_config_sha256") == _sha(inputs["source_config"]),
             "Parent A12 source config binding is stale")
    _require(inputs.get("git_commit") and isinstance(inputs.get("runtime_versions"), dict),
             "Parent A12 source/version binding is incomplete")
    input_hashes = {}
    for name, entry in inputs.get("inputs", {}).items():
        path, digest = _bound_path(entry, name=f"Parent A12 input {name}")
        input_hashes[name] = {"path": str(path), "sha256": digest}
    status_path = root / "status.json"
    status = _read_json(status_path)
    _status_complete(status)
    _require(status.get("runtime_config_sha256") == _sha(runtime_path),
             "Parent A12 status runtime config fingerprint is stale")
    index_path = root / "validation" / "mass_val_topk256.pt"
    _require(index_path.is_file(), f"Parent full validation index is missing: {index_path}")
    index = _load_torch(index_path)
    _require(index.get("protocol") == PROTOCOL, "Parent validation index protocol changed")
    raw = _int_ids(index.get("raw_query_indices", []), name="parent full validation raw IDs", expected=19423)
    _require(raw == [value for value in range(FULL_COUNTS["val"]) if value not in VAL_EXCLUSIONS],
             "Parent full validation index does not preserve the six exclusions")
    candidates = index.get("candidate_indices")
    labels = index.get("positive_mask")
    _require(isinstance(candidates, torch.Tensor) and isinstance(labels, torch.Tensor)
             and candidates.shape[0] == labels.shape[0] == 19423,
             "Parent full validation index has the wrong query count")
    selection_path = alignment / "alignment_selection.json"
    selection = _read_json(selection_path)
    audit = selection.get("fulltrain_audit", {})
    _require(audit.get("formal_fulltrain") is True and audit.get("expected_epoch_counts") == {
        "train": FULL_COUNTS["train"], "val": 19423
    }, "Parent selection is not the registered full A12 loader")
    _require(selection.get("exclude_val_query_indices") == list(VAL_EXCLUSIONS),
             "Parent selection exclusions differ from its full loader")
    checkpoint = Path(selection.get("checkpoint", alignment / "best_model_stage2.pth")).resolve()
    _require(checkpoint == (alignment / "best_model_stage2.pth").resolve(),
             "Parent A12 selected checkpoint path changed")
    checkpoint_sha = _sha(checkpoint)
    _require(checkpoint_sha == A12_PARENT_CHECKPOINT_SHA256,
             "Parent A12 selected checkpoint is not the fixed epoch-22 checkpoint")
    stage2 = selection.get("stages", {}).get("stage2", {})
    _require(stage2.get("best_epoch") == 22 and stage2.get("configured_epochs") == 100
             and stage2.get("patience") == 5
             and stage2.get("metric_for_best") == "validation_top1_then_mrr",
             "Parent A12 selected epoch/protocol differs from epoch 22")
    dataset_manifest_path = root / "data" / "MassSpecGym" / "dataset_manifest.json"
    dataset_manifest = _read_json(dataset_manifest_path)
    dataset_sha = _sha(dataset_manifest_path)
    _require(selection["fulltrain_audit"].get("dataset_manifest_sha256") == dataset_sha,
             "Parent A12 dataset manifest fingerprint differs from selection")
    from SpecEmbedding.utils.formal_alignment import read_formal_alignment_checkpoint

    _, checkpoint_model = read_formal_alignment_checkpoint(
        checkpoint,
        dataset_outputs=dataset_manifest.get("outputs"),
        dataset_manifest_sha256=dataset_sha,
        tokenizer_config=runtime.get("data", {}).get("tokenizer"),
        expected_counts={"train": FULL_COUNTS["train"], "val": 19423},
        exclusions=list(VAL_EXCLUSIONS),
    )
    return {
        "root": str(root),
        "inputs_and_commands": {"path": str(inputs_path), "sha256": _sha(inputs_path),
                                "source_config": inputs["source_config"],
                                "source_config_sha256": inputs["source_config_sha256"],
                                "git_commit": inputs["git_commit"],
                                "runtime_versions": inputs["runtime_versions"], "inputs": input_hashes},
        "status": {"path": str(status_path), "sha256": _sha(status_path),
                   "runtime_config_sha256": status["runtime_config_sha256"]},
        "runtime_config": {"path": str(runtime_path), "sha256": _sha(runtime_path)},
        "validation_index": {"path": str(index_path), "sha256": _sha(index_path), "queries": len(raw)},
        "selection": {"path": str(selection_path), "sha256": _sha(selection_path)},
        "checkpoint_model": checkpoint_model,
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha, "selected_epoch": 22},
        "dataset_manifest": {"path": str(dataset_manifest_path), "sha256": dataset_sha},
        "full_counts": dict(FULL_COUNTS),
        "effective_validation_queries": len(raw),
        "original_validation_exclusions": list(VAL_EXCLUSIONS),
        "test_predictions_read": False,
    }


def _metrics_from_receipt(value: dict[str, Any]) -> dict[str, float | int]:
    metrics = value.get("metrics", value)
    _require(isinstance(metrics, dict), "Fresh parent metrics receipt is malformed")
    required = {"queries", *METRICS}
    _require(required <= set(metrics), "Fresh parent metrics receipt is incomplete")
    _require(metrics["queries"] == ELIGIBLE_COUNTS["val"],
             "Fresh parent metrics must be bound to the 9,728-query subset")
    result: dict[str, float | int] = {"queries": int(metrics["queries"])}
    for key in METRICS:
        _require(isinstance(metrics[key], (float, int)) and math.isfinite(float(metrics[key])),
                 f"Fresh parent metric is not finite: {key}")
        result[key] = float(metrics[key])
    return result


def _graph_cache_artifact_hashes(receipt: dict[str, Any], hashes: dict[str, str]) -> None:
    """Add all immutable graph-cache files to the final post-audit hash pass."""

    directory = Path(receipt["directory"]).resolve()
    _record_artifact_hash(hashes, directory / "manifest.json", receipt["manifest_sha256"])
    _record_artifact_hash(hashes, directory / "audit.json", receipt["audit_sha256"])
    files = receipt.get("files")
    _require(isinstance(files, dict) and files, "Graph-cache receipt has no complete file inventory")
    for name, entry in files.items():
        _require(isinstance(entry, dict) and isinstance(entry.get("filename"), str)
                 and isinstance(entry.get("sha256"), str),
                 f"Graph-cache file receipt is incomplete: {name}")
        _record_artifact_hash(hashes, directory / entry["filename"], entry["sha256"])


def audit_graph_cache_binding(selection: dict[str, Any], index_path: str | Path, index: dict[str, Any],
                              dataset_manifest_sha256: str, *,
                              full_validation_index_path: str | Path) -> dict[str, Any] | None:
    """Audit a full-molecule graph cache and return its receipt plus snapshot fingerprint.

    A24 projects the query axis to 9,728 rows but keeps the complete 827,600
    molecule axis.  The cache was built against the original full validation
    index, so its provenance must be checked with that index SHA; the subset
    index is used only to verify that the molecule inventory is unchanged.
    """

    declared = selection.get("validation_graph_cache")
    if declared is None:
        return None
    _require(isinstance(declared, dict) and isinstance(declared.get("directory"), str)
             and isinstance(declared.get("provenance"), dict),
             "A24 graph cache binding is incomplete")
    from SpecEmbedding.utils.retrieval_validation import load_validation_graph_cache

    full_index_path = Path(full_validation_index_path).resolve()
    full_index = _load_torch(full_index_path)
    _require(full_index.get("protocol") == PROTOCOL
             and full_index.get("dataset_manifest_sha256") == dataset_manifest_sha256,
             "A24 graph-cache source index is not the audited full validation index")
    _require(isinstance(full_index.get("mol_smiles"), list)
             and len(full_index["mol_smiles"]) == EXPECTED_VALIDATION_MOLECULES
             and full_index.get("mol_smiles") == index.get("mol_smiles")
             and full_index.get("mol_identity_2d") == index.get("mol_identity_2d"),
             "A24 validation projection changed the graph-cache molecule inventory")
    full_index_sha = _sha(full_index_path)
    _require(declared["provenance"].get("index_sha256") == full_index_sha,
             "A24 graph-cache receipt is bound to the subset index instead of the full index")
    cache, receipt = load_validation_graph_cache(full_index_path, full_index, declared["directory"])
    provenance = cache.manifest["provenance"]
    _require(isinstance(receipt.get("files"), dict) and receipt["files"]
             and receipt == declared and provenance["dataset_manifest_sha256"] == dataset_manifest_sha256,
             "A24 graph-cache full receipt differs from the selected validation protocol")
    fingerprint = {"directory": str(cache.root),
                   "manifest_sha256": receipt["manifest_sha256"],
                   "audit_sha256": receipt["audit_sha256"]}
    return {"receipt": receipt, "fingerprint": fingerprint,
            "source_index": {"path": str(full_index_path), "sha256": full_index_sha},
            "molecules": len(full_index["mol_smiles"])}


def audit_saved_validation(alignment_dir: str | Path, index: dict[str, Any], stage: dict[str, Any],
                           baseline: dict[str, Any], *, expected_counts: dict[str, int], device: str,
                           expected_graph_cache: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compose saved-score trajectory and resource checks for a validation view."""

    trajectory = audit_trajectory(
        Path(alignment_dir), index, stage, baseline,
        expected_attention_pool=False, expected_graph_context=False,
        expected_spectrum_auxiliary=False, expected_graph_cache=expected_graph_cache,
        expected_fingerprint_cache=None, expected_spectrum_metadata=None,
    )
    resources, resource_hashes = audit_resource_profiles(
        alignment_dir, stage, expected_counts, device
    )
    _require(resources.get("state") == "verified", "Validation resource profiles are missing or incomplete")
    return trajectory, {"resource_measurements": resources, "artifact_sha256": resource_hashes}


def audit_fresh_parent_baseline(index_path: str | Path, snapshot_path: str | Path,
                                metrics_path: str | Path, expected_raw_query_indices: list[int], *,
                                manifest: dict[str, Any], parent_checkpoint_model: dict[str, Any],
                                expected_index_payload: dict[str, Any] | None = None,
                                expected_graph_cache: dict[str, Any] | None = None,
                                expected_graph_cache_receipt: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit the fresh A12 parent score/index pair on exactly the A24 val IDs."""

    index_path, snapshot_path, metrics_path = map(Path, (index_path, snapshot_path, metrics_path))
    index = _load_torch(index_path)
    _require(index.get("protocol") == PROTOCOL, "Fresh parent validation index protocol changed")
    raw = _int_ids(index.get("raw_query_indices", []), name="fresh parent validation raw IDs",
                   expected=ELIGIBLE_COUNTS["val"])
    _require(raw == expected_raw_query_indices,
             "Fresh parent baseline is not evaluated on the A24 validation IDs")
    index_sha = _sha(index_path)
    if expected_index_payload is not None:
        _require(_payload_equal(index, expected_index_payload),
                 "Fresh parent index payload differs from the selected-model validation index")
    index_receipt_path = index_path.with_suffix(".json")
    index_receipt = _read_json(index_receipt_path)
    _require(index_receipt.get("state") == "complete_simulation_validation_index"
             and index_receipt.get("profile") == PROFILE
             and index_receipt.get("path") == str(index_path.resolve())
             and index_receipt.get("sha256") == index_sha
             and index_receipt.get("manifest_binding_sha256") == manifest["binding_sha256"]
             and index_receipt.get("queries") == ELIGIBLE_COUNTS["val"]
             and index_receipt.get("raw_query_indices_sha256") == manifest["raw_query_indices_sha256"]["val"]
             and index_receipt.get("original_validation_exclusions") == list(VAL_EXCLUSIONS)
             and index_receipt.get("test_used_for_selection") is False,
             "Fresh parent validation index receipt is incomplete or uses test")
    metrics_receipt = _read_json(metrics_path)
    _require(metrics_receipt.get("profile") == PROFILE
             and metrics_receipt.get("index_sha256") == index_sha
             and metrics_receipt.get("seed") == EXPECTED_SEED
             and metrics_receipt.get("split") == "val"
             and metrics_receipt.get("test_evaluated") is False,
             "Fresh parent metrics scope is incomplete or uses test")
    _require(metrics_receipt.get("validation_graph_cache") == expected_graph_cache_receipt,
             "Fresh parent graph-cache receipt differs from selected validation protocol")
    _require(metrics_receipt.get("checkpoint_sha256") == A12_PARENT_CHECKPOINT_SHA256,
             "Fresh parent metrics use a checkpoint other than A12 epoch 22")
    _require(metrics_receipt.get("checkpoint_model") == parent_checkpoint_model,
             "Fresh parent metrics checkpoint_model differs from formal A12 receipt")
    _require(metrics_receipt.get("index_sha256") == index_sha,
             "Fresh parent metrics are bound to another validation index")
    metrics = _metrics_from_receipt(metrics_receipt)
    reconstructed = audit_snapshot(snapshot_path, index, expected_graph_cache=expected_graph_cache)
    for key in METRICS:
        _require(math.isclose(float(reconstructed[key]), float(metrics[key]), rel_tol=0, abs_tol=1e-12),
                 f"Fresh parent saved metrics disagree with scores: {key}")
    return {
        "index": {"path": str(index_path.resolve()), "sha256": index_sha, "queries": len(raw),
                  "receipt": {"path": str(index_receipt_path.resolve()), "sha256": _sha(index_receipt_path),
                              "payload": index_receipt}},
        "snapshot": {"path": str(snapshot_path.resolve()), "sha256": _sha(snapshot_path)},
        "metrics": metrics,
        "metrics_receipt": {"path": str(metrics_path.resolve()), "sha256": _sha(metrics_path),
                            "payload": metrics_receipt},
        "validation_graph_cache": expected_graph_cache_receipt,
        "validation_graph_cache_fingerprint": expected_graph_cache,
        "test_predictions_read": False,
    }


def validate_observed_query_order(order: Iterable[int], expected_raw_query_indices: Iterable[int],
                                  *, batch_size: int = EXPECTED_BATCH_SIZE) -> dict[str, Any]:
    """Require one complete non-contiguous raw-ID epoch, including its tail.

    The mass-block sampler is allowed to permute the profile IDs.  Completeness
    is therefore a multiset equality check, while the recorded order remains
    part of the independent negative-sampling hash.
    """

    observed = [int(value) for value in order]
    expected = [int(value) for value in expected_raw_query_indices]
    _require(len(observed) == len(set(observed)), "Observed training query order contains duplicates")
    _require(sorted(observed) == sorted(expected),
             "Observed training query order differs from profile.train raw IDs")
    tail = len(observed) % batch_size or batch_size
    batch_sizes = [batch_size] * (len(observed) // batch_size)
    if len(observed) % batch_size:
        batch_sizes.append(tail)
    return {"queries": len(observed), "unique_queries": len(set(observed)),
            "batch_size": batch_size, "batch_sizes": batch_sizes,
            "last_batch_size": tail, "drop_last": False,
            "order_sha256": hashlib.sha256(np.asarray(observed, dtype="<i8").tobytes()).hexdigest()}


def _sample_digest(raw_query_index: int, sample: Any) -> str:
    """Hash exactly the raw ID and natural negative arrays used by replay."""

    payload = {
        "raw_query_index": int(raw_query_index),
        "molecule_indices": np.asarray(sample.molecule_indices, dtype="<i8").tolist(),
        "source_positions": np.asarray(sample.source_positions, dtype="<i8").tolist(),
        "identity_2d": list(sample.identity_2d),
    }
    return _json_sha(payload)


def replay_negative_sample(index: TrainingCandidateIndex, raw_query_index: int, *, epoch: int,
                           seed: int = EXPECTED_SEED, negative_count: int = EXPECTED_NEGATIVE_COUNT) -> dict[str, Any]:
    """Replay one natural sample using the production TrainingCandidateIndex."""

    sample = index.sample(int(raw_query_index), negative_count=negative_count, seed=seed, epoch=epoch)
    return {"raw_query_index": int(raw_query_index), "epoch": int(epoch), "seed": int(seed),
            "negative_count": int(len(sample.molecule_indices)),
            "sample_sha256": _sample_digest(raw_query_index, sample),
            "molecule_indices": np.asarray(sample.molecule_indices, dtype="<i8").tolist(),
            "source_positions": np.asarray(sample.source_positions, dtype="<i8").tolist(),
            "identity_2d": list(sample.identity_2d)}


def audit_negative_replay(index: TrainingCandidateIndex, observations: list[dict[str, Any]],
                          expected_raw_query_indices: list[int], epochs: int,
                          *, seed: int = EXPECTED_SEED,
                          negative_count: int = EXPECTED_NEGATIVE_COUNT) -> dict[str, Any]:
    """Replay every query/epoch and compare the logged count and digest.

    The observation file may contain only ``epoch``, ``raw_query_index``,
    ``negative_count`` and ``sample_sha256``.  Arrays are accepted as an extra
    diagnostic but are also checked against the independent replay.
    """

    expected_keys = {(epoch, raw) for epoch in range(1, epochs + 1) for raw in expected_raw_query_indices}
    observed_keys = set()
    for row in observations:
        _require(isinstance(row, dict), "Negative replay observation must be an object")
        key = (int(row.get("epoch", 0)), int(row.get("raw_query_index", -1)))
        _require(key not in observed_keys, "Negative replay observation contains a duplicate query/epoch")
        observed_keys.add(key)
    _require(observed_keys == expected_keys, "Negative replay observations omit or add a query/epoch")
    counts: list[int] = []
    for row in observations:
        replayed = replay_negative_sample(index, row["raw_query_index"], epoch=int(row["epoch"]),
                                          seed=seed, negative_count=negative_count)
        _require(int(row.get("seed", seed)) == seed, "Negative replay seed changed")
        _require(int(row.get("negative_count", -1)) == replayed["negative_count"],
                 "Negative replay count differs from production sampler")
        _require(row.get("sample_sha256") == replayed["sample_sha256"],
                 "Negative replay hash differs from production sampler")
        for key in ("molecule_indices", "source_positions", "identity_2d"):
            if key in row:
                _require(row[key] == replayed[key], f"Negative replay {key} differs from production sampler")
        counts.append(replayed["negative_count"])
    return {"state": "verified_full_negative_replay", "epochs": epochs,
            "queries_per_epoch": len(expected_raw_query_indices),
            "observations": len(observations), "negative_count_budget": negative_count,
            "seed": seed, "minimum_negatives": min(counts) if counts else 0,
            "maximum_negatives": max(counts) if counts else 0,
            "total_negative_samples": sum(counts)}


def _load_observations(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    _require(path.is_file(), f"Missing negative replay observations: {path}")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    value = _read_json(path)
    rows = value.get("observations", value.get("rows"))
    _require(isinstance(rows, list), "Negative replay JSON must contain observations/rows")
    return rows


def _candidate_source_path(receipt: dict[str, Any], manifest: dict[str, Any]) -> Path:
    inventory = manifest["source_inventory"]["candidate_metadata"]["path"]
    declared = receipt.get("full_source_candidate_input", {}).get("path")
    if declared is None:
        declared = receipt.get("provenance", {}).get("path")
    _require(declared is not None and Path(declared).resolve() == Path(inventory).resolve(),
             "A24 candidate receipt is bound to a different full candidate metadata source")
    return Path(inventory).resolve()


def _build_subset_candidate_index(metadata_path: Path, manifest: dict[str, Any], receipt: dict[str, Any]) -> TrainingCandidateIndex:
    data_path = Path(manifest["source_inventory"]["processed"]["train"]["path"]).resolve().parent
    full = load_training_candidates(metadata_path, data_path, FULL_COUNTS, list(VAL_EXCLUSIONS), pool_cache_size=128)
    selected = np.asarray(manifest["raw_query_indices"]["train"], dtype=np.int64)
    full_raw = np.asarray(full.metadata["raw_query_indices"], dtype=np.int64)
    _require(np.array_equal(full_raw, np.arange(FULL_COUNTS["train"], dtype=np.int64)),
             "Full candidate source raw query order is not complete")
    _require(receipt.get("source_raw_query_indices") == selected.tolist(),
             "A24 candidate receipt does not preserve profile training IDs")
    metadata = dict(full.metadata)
    metadata["query_target_rows"] = np.asarray(full.metadata["query_target_rows"])[selected].copy()
    metadata["raw_query_indices"] = selected.copy()
    provenance = dict(full.provenance)
    provenance.update({"simulation_subset_profile": PROFILE,
                       "simulation_subset_manifest_sha256": manifest["binding_sha256"],
                       "source_raw_query_indices_sha256": manifest["raw_query_indices_sha256"]["train"],
                       "source_query_count": FULL_COUNTS["train"],
                       "subset_query_count": ELIGIBLE_COUNTS["train"]})
    return TrainingCandidateIndex(metadata, provenance, pool_cache_size=128)


def audit_candidate_training_replay(alignment_dir: str | Path, stage: dict[str, Any],
                                    manifest: dict[str, Any], candidate_receipt_path: str | Path,
                                    *, expected_settings: dict[str, Any]) -> dict[str, Any]:
    """Replay A24 candidate epoch files without the legacy full-run auditor."""

    receipt_path = Path(candidate_receipt_path).resolve()
    receipt = _read_json(receipt_path)
    _require(receipt.get("state") == "verified_simulation_training_candidates"
             and receipt.get("profile") == PROFILE
             and receipt.get("provenance", {}).get("simulation_subset_profile") == PROFILE
             and receipt.get("provenance", {}).get("simulation_subset_manifest_sha256") == manifest["binding_sha256"],
             "A24 candidate receipt is not bound to the completed simulation profile")
    _require(receipt.get("settings", {}).get("enabled") is True,
             "A24 candidate supervision receipt is disabled")
    _require(receipt.get("settings") == expected_settings,
             "A24 candidate receipt settings differ from runtime configuration")
    _require(receipt["settings"].get("negative_count") == EXPECTED_NEGATIVE_COUNT,
             "A24 candidate negative budget changed")
    metadata_path = _candidate_source_path(receipt, manifest)
    _require(receipt.get("full_source_candidate_input", {}).get("sha256") == _sha(metadata_path),
             "A24 candidate metadata fingerprint changed")
    index = _build_subset_candidate_index(metadata_path, manifest, receipt)
    records = stage.get("candidate_training", {}).get("epochs")
    _require(isinstance(records, list) and len(records) == stage.get("stop_epoch"),
             "Candidate epoch replay records are incomplete")
    candidate_record = stage.get("candidate_training", {})
    expected_provenance = {
        **receipt["provenance"], "negative_count": expected_settings["negative_count"],
        "seed": EXPECTED_SEED, "graph_cache_size": expected_settings["graph_cache_size"],
        "dataset_to_raw_query_sha256": receipt["dataset_to_raw_query_sha256"],
        "negative_graph_augmentation": "Same probability/node/edge settings as training positive graphs",
    }
    _require(candidate_record.get("loss") == "baseline_bidirectional_inbatch_plus_per_query_candidate_ce"
             and candidate_record.get("candidate_loss_weight") == expected_settings["loss_weight"]
             and candidate_record.get("data") == expected_provenance,
             "A24 candidate loss/provenance differs from runtime and receipt")
    profile_train = list(manifest["raw_query_indices"]["train"])
    alignment_dir = Path(alignment_dir)
    all_reports = []
    all_hashes = {}
    for epoch, saved in enumerate(records, 1):
        _require(saved.get("stage") == "stage2" and saved.get("epoch") == epoch,
                 "Candidate epoch numbering/stage changed")
        json_path = alignment_dir / "candidate_training" / f"stage2_epoch{epoch:03d}.json"
        order_path = alignment_dir / "candidate_training" / f"stage2_epoch{epoch:03d}.npy"
        _require(json_path.is_file() and order_path.is_file(),
                 f"Candidate epoch replay files are missing for epoch {epoch}")
        _require(_read_json(json_path) == saved, f"Candidate epoch receipt differs at epoch {epoch}")
        order = np.load(order_path, allow_pickle=False)
        _require(order.dtype == np.int64 and order.ndim == 1, f"Candidate query order dtype differs at epoch {epoch}")
        order_report = validate_observed_query_order(order.tolist(), profile_train)
        _require(saved.get("queries") == ELIGIBLE_COUNTS["train"]
                 and saved.get("unique_queries") == ELIGIBLE_COUNTS["train"],
                 f"Candidate query count differs at epoch {epoch}")
        _require(saved.get("batch_sizes") == order_report["batch_sizes"],
                 f"Candidate final batch was dropped or changed at epoch {epoch}")
        _require(saved.get("query_order_file") == order_path.name
                 and saved.get("query_order_sha256") == _sha(order_path),
                 f"Candidate query order receipt is stale at epoch {epoch}")
        observed_hash = hashlib.sha256()
        negative_counts = []
        for start in range(0, len(order), EXPECTED_BATCH_SIZE):
            queries = order[start:start + EXPECTED_BATCH_SIZE]
            molecules: list[int] = []
            positions: list[int] = []
            ptr = [0]
            for raw in queries.tolist():
                sample = index.sample(int(raw), negative_count=EXPECTED_NEGATIVE_COUNT,
                                      seed=EXPECTED_SEED, epoch=epoch)
                negative_counts.append(len(sample.molecule_indices))
                molecules.extend(np.asarray(sample.molecule_indices, dtype=np.int64).tolist())
                positions.extend(np.asarray(sample.source_positions, dtype=np.int64).tolist())
                ptr.append(len(molecules))
            for values in (queries, np.asarray(ptr, dtype=np.int64),
                           np.asarray(molecules, dtype=np.int64), np.asarray(positions, dtype=np.int64)):
                observed_hash.update(len(values).to_bytes(8, "little"))
                observed_hash.update(np.asarray(values, dtype="<i8").tobytes())
        expected = {
            "stage": "stage2", "epoch": epoch, "seed": EXPECTED_SEED,
            "queries": ELIGIBLE_COUNTS["train"], "unique_queries": ELIGIBLE_COUNTS["train"],
            "negative_samples": int(sum(negative_counts)),
            "minimum_negatives": int(min(negative_counts)),
            "maximum_negatives": int(max(negative_counts)),
            "queries_without_negatives": int(sum(value == 0 for value in negative_counts)),
            "batch_sizes": order_report["batch_sizes"],
            "observed_query_sample_order_sha256": observed_hash.hexdigest(),
        }
        for key, value in expected.items():
            _require(saved.get(key) == value, f"Candidate sampling receipt differs at epoch {epoch}: {key}")
        all_reports.append({"epoch": epoch, "order": order_report,
                            "negative_samples": expected["negative_samples"],
                            "minimum_negatives": expected["minimum_negatives"],
                            "maximum_negatives": expected["maximum_negatives"]})
        all_hashes[str(json_path)] = _sha(json_path)
        all_hashes[str(order_path)] = _sha(order_path)
    return {"state": "verified_full_subset_candidate_replay", "epochs": len(records),
            "queries_per_epoch": ELIGIBLE_COUNTS["train"], "negative_sampling_replayed": True,
            "epochs_report": all_reports, "artifact_sha256": all_hashes,
            "candidate_source": {"path": str(metadata_path), "sha256": _sha(metadata_path)}}


def _state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        _require(isinstance(value, torch.Tensor), f"Initialization state entry is not a tensor: {name}")
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        # ``logit_scale`` is a scalar parameter; ``view(uint8)`` rejects a
        # zero-dimensional tensor, while reshape preserves the production
        # byte order for scalars and non-scalars alike.
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _replay_random_initial_state(model_config: dict[str, Any], seed: int) -> str:
    """Reconstruct only the deterministic random initial tensors; never forward/train."""

    from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
    from SpecEmbedding.models_precursor_delta import build_spectrum_encoder

    molecule_config = {key: value for key, value in model_config["mol_encoder"].items()
                       if key != "graph_policy"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        molecule = GINEEncoder(**molecule_config)
        spectrum = build_spectrum_encoder(model_config["spec_encoder"])
        model = SpecMolAlignModel(
            spec_encoder=spectrum,
            mol_encoder=molecule,
            spec_dim=model_config["spec_encoder"]["dim_target"],
            hidden_dim=model_config["align"]["final_dim"],
            final_dim=model_config["align"]["final_dim"],
            dropout_rate=model_config["align"]["dropout_rate"],
            tau=model_config["align"]["tau"],
        )
        return _state_dict_sha256(model.state_dict())


def _check_initialization_receipt(alignment: Path, selection: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    path = alignment / "initialization_receipt.json"
    receipt = _read_json(path)
    _require(receipt.get("state") == "complete_random_initialization_audit"
             and receipt.get("profile") == PROFILE and receipt.get("seed") == EXPECTED_SEED,
             "A24 random initialization receipt is incomplete")
    _require(receipt.get("parent_checkpoint") is None and receipt.get("inherited_weights") is False,
             "A24 did not start from a fresh random initialization")
    _require(receipt.get("model_type") == "gine"
             and receipt.get("model_config") == selection.get("model_config")
             and receipt.get("construction") == ["GINEEncoder", "build_spectrum_encoder", "SpecMolAlignModel"]
             and isinstance(receipt.get("construction_order_note"), str)
             and receipt.get("state_dict_sha256") is not None
             and len(receipt["state_dict_sha256"]) == 64,
             "A24 initialization format/model construction receipt is incomplete")
    binding = selection.get("initialization")
    _require(isinstance(binding, dict) and binding.get("path") == str(path.resolve())
             and binding.get("sha256") == _sha(path)
             and isinstance(binding.get("state_dict_sha256"), str)
             and len(binding["state_dict_sha256"]) == 64, "Selection initialization binding is stale")
    _require(receipt.get("state_dict_sha256") == binding.get("state_dict_sha256"),
             "A24 initial state fingerprint differs from selection")
    replayed = _replay_random_initial_state(receipt["model_config"], EXPECTED_SEED)
    _require(replayed == receipt["state_dict_sha256"],
             "A24 random initialization state digest cannot be reproduced from seed/config")
    return {"path": str(path), "sha256": _sha(path), "state": receipt["state"],
            "state_dict_sha256": receipt["state_dict_sha256"], "replayed_state_dict_sha256": replayed}


def audit_simulation_run(run_root: str | Path, *, profile_manifest: str | Path,
                         runtime_config: str | Path, parent_run: str | Path,
                         fresh_parent_index: str | Path, fresh_parent_snapshot: str | Path,
                         fresh_parent_metrics: str | Path, status: str | Path | None = None,
                         output: str | Path | None = None) -> dict[str, Any]:
    """Run the complete CPU-only A24 validation audit.

    ``parent_run`` is used only for full-loader protocol verification.  The
    comparison baseline is always ``fresh_parent_*`` and must have 9,728
    queries bound to the exact subset index.
    """

    root, alignment = _resolve_alignment_dir(run_root)
    manifest, manifest_path, manifest_sha = _profile_manifest(profile_manifest)
    runtime_path = Path(runtime_config).resolve()
    runtime = _read_yaml(runtime_path)
    validate_runtime_scope(runtime, manifest)
    _require(Path(runtime["simulation_subset"]["manifest"]).resolve() == manifest_path,
             "Runtime simulation manifest path differs from supplied profile")
    selection_path = alignment / "alignment_selection.json"
    selection = _read_json(selection_path)
    validate_selection_scope(selection, manifest, runtime)
    inputs_report = _audit_inputs_manifest(root, runtime_path, runtime)
    status_report = _check_status(root, status, runtime_path)
    dataset_manifest_path, dataset_manifest_sha = _bound_path(
        manifest["source_inventory"]["dataset_manifest"], name="A24 dataset manifest"
    )
    dataset_manifest = _read_json(dataset_manifest_path)
    _require(selection["fulltrain_audit"].get("dataset_manifest_sha256") == dataset_manifest_sha,
             "A24 selection dataset manifest fingerprint differs from profile source")
    _require(selection["fulltrain_audit"].get("input_outputs") == dataset_manifest.get("outputs"),
             "A24 selection dataset outputs differ from profile source")

    profile_receipt_path = alignment / "simulation_profile_receipt.json"
    profile_receipt = _read_json(profile_receipt_path)
    _require(profile_receipt.get("state") == "complete_a24_alignment_pending_test"
             and profile_receipt.get("formal_profile") is True
             and profile_receipt.get("formal_fulltrain") is False
             and profile_receipt.get("training_scope") == EXPECTED_PROFILE_FLAGS["training_scope"],
             "A24 profile receipt is incomplete or has the wrong scope")
    _require(profile_receipt.get("test_started") is False and profile_receipt.get("formal_audit_pending") is True,
             "A24 audit cannot consume an output after test evaluation started")
    _require(profile_receipt.get("profile_manifest_sha256") == manifest_sha,
             "A24 profile receipt is bound to another manifest")
    _require(profile_receipt.get("selection_sha256") == _sha(selection_path),
             "A24 profile receipt selection fingerprint is stale")
    _require(profile_receipt.get("checkpoint") == str((alignment / "best_model_stage2.pth").resolve()),
             "A24 profile receipt checkpoint path is stale")
    profile_initialization = profile_receipt.get("initialization")
    selection_initialization = selection.get("initialization")
    _require(isinstance(profile_initialization, dict) and isinstance(selection_initialization, dict)
             and all(profile_initialization.get(key) == selection_initialization.get(key)
                     for key in ("path", "sha256", "state_dict_sha256")),
             "A24 profile receipt initialization binding differs from selection")
    checkpoint = alignment / "best_model_stage2.pth"
    _require(profile_receipt.get("checkpoint_sha256") == _sha(checkpoint)
             and selection.get("checkpoint_sha256") == _sha(checkpoint),
             "A24 selected checkpoint fingerprint is stale")
    initialization_report = _check_initialization_receipt(alignment, selection, manifest)

    index_entry = selection.get("validation_index")
    index_path, index_sha = _bound_path(index_entry, name="A24 selection validation index")
    index = _load_torch(index_path)
    expected_val = manifest["raw_query_indices"]["val"]
    _require(index.get("protocol") == PROTOCOL and index.get("raw_query_indices") == expected_val,
             "A24 validation index query mapping changed")
    _require(len(index["raw_query_indices"]) == ELIGIBLE_COUNTS["val"]
             and index.get("excluded_query_indices") == list(VAL_EXCLUSIONS),
             "A24 validation index does not bind the 9,728 eligible rows and six exclusions")
    _require(index.get("simulation_subset", {}).get("manifest_binding_sha256") == manifest["binding_sha256"],
             "A24 validation index profile binding changed")
    full_validation_index_path, full_validation_index_sha = _bound_path(
        manifest["full_validation_index"], name="A24 full validation graph-cache source index"
    )
    graph_cache_binding = audit_graph_cache_binding(
        selection, index_path, index, dataset_manifest_sha,
        full_validation_index_path=full_validation_index_path,
    )
    graph_cache_receipt = None if graph_cache_binding is None else graph_cache_binding["receipt"]
    graph_cache_fingerprint = None if graph_cache_binding is None else graph_cache_binding["fingerprint"]

    parent_report = audit_parent_full_loader(parent_run)
    fresh_parent = audit_fresh_parent_baseline(fresh_parent_index, fresh_parent_snapshot,
                                               fresh_parent_metrics, expected_val,
                                               manifest=manifest,
                                               parent_checkpoint_model=parent_report["checkpoint_model"],
                                               expected_index_payload=index,
                                               expected_graph_cache=graph_cache_fingerprint,
                                               expected_graph_cache_receipt=graph_cache_receipt)
    baseline = fresh_parent["metrics"]

    audit = selection["fulltrain_audit"]
    stage = selection.get("stages", {}).get("stage2")
    _require(isinstance(stage, dict), "A24 selection is missing stage2 trajectory")
    validate_epoch_receipts(audit, stage, runtime)

    trajectory, validation_report = audit_saved_validation(
        alignment, index, stage, baseline,
        expected_counts={"train": ELIGIBLE_COUNTS["train"], "val": ELIGIBLE_COUNTS["val"]},
        device=selection["device"], expected_graph_cache=graph_cache_fingerprint,
    )
    resource_report = validation_report["resource_measurements"]
    resource_hashes = validation_report["artifact_sha256"]

    candidate_entry = selection.get("candidate_training_input")
    candidate_path, candidate_sha = _bound_path(candidate_entry, name="A24 candidate training input")
    candidate_report = audit_candidate_training_replay(
        alignment, stage, manifest, candidate_path,
        expected_settings=runtime["train"]["align"]["candidate_supervision"],
    )
    comparison = compare_metrics(trajectory["selected_metrics"], baseline)
    # Keep the optimization_audit numeric outcome intact.  The A24 scope is
    # a separate review label and must not overwrite that numeric result.
    subset_review = {"scope": "subset_review_only", "numeric_outcome": comparison["outcome"],
                     "comparison": comparison}
    artifact_hashes: dict[str, str] = {
        str(selection_path.resolve()): _sha(selection_path),
        str(profile_receipt_path.resolve()): _sha(profile_receipt_path),
        str(checkpoint.resolve()): _sha(checkpoint),
        str(runtime_path): _sha(runtime_path),
        str(index_path.resolve()): index_sha,
        str(Path(fresh_parent_metrics).resolve()): _sha(fresh_parent_metrics),
        **resource_hashes,
        **trajectory["artifact_sha256"], **candidate_report["artifact_sha256"],
    }
    # The profile validator checked these sources once at load time; retain
    # their bindings so the final post-audit pass also rechecks the immutable
    # TSV, processed split files, candidate metadata and construction code.
    _collect_bound_hashes(manifest["source_inventory"], artifact_hashes)
    _collect_bound_hashes(manifest["full_validation_index"], artifact_hashes)
    report = {
        "state": "complete_a24_simulation_validation_audit",
        "subset_review_outcome": subset_review,
        "profile": PROFILE,
        "profile_scope": {"formal_fulltrain": False, "formal_profile": True,
                           "training_scope": EXPECTED_PROFILE_FLAGS["training_scope"],
                           "counts": dict(ELIGIBLE_COUNTS),
                           "original_validation_exclusions": list(VAL_EXCLUSIONS)},
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "runtime_config": {"path": str(runtime_path), "sha256": _sha(runtime_path)},
        "inputs_and_commands": inputs_report,
        "runner_status": status_report,
        "initialization": initialization_report,
        "parent_full_loader": parent_report,
        "fresh_parent_baseline": fresh_parent,
        "selected_epoch": trajectory["selected_epoch"],
        "selected_metrics": trajectory["selected_metrics"],
        "baseline_metrics": baseline,
        "trajectory": trajectory,
        "resource_measurements": resource_report,
        "candidate_training": candidate_report,
        "candidate_training_input": {"path": str(candidate_path), "sha256": candidate_sha},
        "validation_index": {"path": str(index_path), "sha256": index_sha,
                              "queries": ELIGIBLE_COUNTS["val"]},
        "full_validation_index": {"path": str(full_validation_index_path),
                                   "sha256": full_validation_index_sha},
        "validation_graph_cache": graph_cache_receipt,
        "validation_graph_cache_fingerprint": graph_cache_fingerprint,
        "validation_graph_cache_source": (None if graph_cache_binding is None else
                                           graph_cache_binding["source_index"]),
        "artifact_sha256": artifact_hashes,
        "test_evaluated_by_this_audit": False,
        "decision": "subset_review_only; no overall A12 promotion decision",
        "limits": [
            "Saved-score CPU validation audit; no model forward or training was run.",
            "The six original full-val exclusions remain bound in the subset manifest; local subset exclusions are empty.",
            "Parent full-loader counts are structural provenance only; all metric comparison uses the fresh 9,728-query parent pair.",
            "This audit never reads test predictions and cannot establish an official test result or overall promotion.",
        ],
    }
    # Re-walk all nested receipt and source bindings, including the parent and
    # fresh-baseline sidecars.  This makes the final check cover every input
    # and artifact that the report claims, rather than only the trajectory
    # files returned by optimization_audit.
    _collect_bound_hashes(report, artifact_hashes)
    _record_artifact_hash(artifact_hashes, full_validation_index_path, full_validation_index_sha)
    if graph_cache_binding is not None:
        _graph_cache_artifact_hashes(graph_cache_receipt, artifact_hashes)
    for path, digest in report["artifact_sha256"].items():
        _require(_sha(path) == digest, f"A24 audit artifact changed during audit: {path}")
    if output is not None:
        output = Path(output)
        _require(not output.exists(), f"Refusing to overwrite audit output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--profile-manifest", required=True, type=Path)
    parser.add_argument("--runtime-config", required=True, type=Path)
    parser.add_argument("--parent-run", required=True, type=Path)
    parser.add_argument("--fresh-parent-index", required=True, type=Path)
    parser.add_argument("--fresh-parent-snapshot", required=True, type=Path)
    parser.add_argument("--fresh-parent-metrics", required=True, type=Path)
    parser.add_argument("--status", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = audit_simulation_run(
        args.run_root, profile_manifest=args.profile_manifest, runtime_config=args.runtime_config,
        parent_run=args.parent_run, fresh_parent_index=args.fresh_parent_index,
        fresh_parent_snapshot=args.fresh_parent_snapshot, fresh_parent_metrics=args.fresh_parent_metrics,
        status=args.status, output=args.output,
    )
    print(json.dumps({"state": report["state"], "selected_epoch": report["selected_epoch"],
                      "subset_review_outcome": report["subset_review_outcome"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "A12_PARENT_CHECKPOINT_SHA256", "DATASET_VERSION", "ELIGIBLE_COUNTS", "EXPECTED_BATCH_SIZE", "EXPECTED_NEGATIVE_COUNT",
    "EXPECTED_SEED", "EXPECTED_VALIDATION_MOLECULES", "FULL_COUNTS", "PROFILE", "SIMULATION_COUNTS", "VAL_EXCLUSIONS",
    "audit_candidate_training_replay", "audit_fresh_parent_baseline", "audit_parent_full_loader",
    "audit_graph_cache_binding", "audit_negative_replay", "audit_saved_validation", "audit_simulation_run",
    "compare_metrics",
    "replay_negative_sample",
    "validate_observed_query_order", "validate_profile_scope", "validate_runtime_scope",
    "validate_selection_scope", "validate_epoch_receipts",
]
