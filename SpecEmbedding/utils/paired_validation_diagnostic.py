"""Paired validation rank diagnostics for a completed alignment audit.

The diagnostic reuses the saved-score CPU replay in
``score_pool_diagnostics.audit_rank_migration``.  It adds only a descriptive
partition by target 2D identity measurement count and fresh-parent rank.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from SpecEmbedding.utils.score_pool_diagnostics import audit_rank_migration, write_migration_diagnostic

SCHEMA_VERSION = "paired_validation_diagnostic_v1"
DEFAULT_VALIDATION_QUERIES = 19423
DEFAULT_SEED = 42
EXPECTED_FULL_COUNTS = {"train": 194119, "val": DEFAULT_VALIDATION_QUERIES}
_FRESH_PARENT_NAME = "baseline_epoch000.pt"
_SELECTED_SNAPSHOT_RE = re.compile(r"^stage2_epoch(?P<epoch>[0-9]{3})\.pt$")
_MEASUREMENT_GROUPS = ("single", "multiple")
_FRESH_RANK_GROUPS = ("rank1", "rank2_20", "rank_gt20", "invalid")
_METRICS = ("top1", "top5", "top10", "top20", "mrr")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    _require(path.is_file(), f"Missing diagnostic input artifact: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"Missing JSON artifact: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"JSON artifact is not an object: {path}")
    return value


def _bound_artifact(audit: Mapping[str, Any], path: Path, label: str) -> dict[str, Any]:
    path = path.expanduser().resolve()
    artifact_hashes = audit.get("artifact_sha256")
    _require(isinstance(artifact_hashes, Mapping), "Completion audit lacks artifact_sha256 bindings")
    expected = artifact_hashes.get(str(path))
    _require(isinstance(expected, str) and len(expected) == 64,
             f"Completion audit lacks the {label} binding")
    observed = _sha256_file(path)
    _require(observed == expected, f"Completion audit binding changed for {label}: {path}")
    return {"path": str(path), "sha256": observed, "bytes": path.stat().st_size}


def _load_torch_mapping(path: Path, label: str) -> dict[str, Any]:
    _require(path.is_file(), f"Missing {label}: {path}")
    value = torch.load(path, map_location="cpu", weights_only=False)
    _require(isinstance(value, Mapping), f"{label} is not a mapping: {path}")
    return dict(value)


def load_completed_run(run_root: str | Path) -> dict[str, Any]:
    """Load only the fixed validation artifacts bound by a completed audit."""

    root = Path(run_root).expanduser().resolve()
    audit_path = root / "optimization_audit.json"
    audit = _read_json(audit_path)
    _require(audit.get("state") == "complete_validation_audit",
             "Paired validation requires state=complete_validation_audit")
    _require(audit.get("run") == str(root), "Completion audit run root differs from the requested run_root")
    _require(audit.get("full_epoch_counts") == EXPECTED_FULL_COUNTS,
             "Completion audit does not bind the complete A29 train/validation counts")
    selected_epoch = audit.get("selected_epoch")
    _require(type(selected_epoch) is int and selected_epoch >= 1,
             "Completion audit lacks a valid selected epoch")
    sigmoid_audit = audit.get("inbatch_sigmoid")
    _require(isinstance(sigmoid_audit, Mapping)
             and sigmoid_audit.get("state") == "complete_a29_sigmoid_audit",
             "Completion audit lacks the complete A29 sigmoid audit")
    sigmoid_checkpoint = sigmoid_audit.get("selected_checkpoint")
    _require(isinstance(sigmoid_checkpoint, Mapping)
             and sigmoid_checkpoint.get("best_epoch") == selected_epoch,
             "A29 sigmoid audit selected epoch differs from the optimization selection")

    alignment = root / "alignment42_topk256"
    selection_path = alignment / "alignment_selection.json"
    checkpoint_path = alignment / "best_model_stage2.pth"
    index_path = root / "validation" / "mass_val_topk256.pt"
    fresh_path = root / "baseline_validation" / "baseline_epoch000.pt"
    selected_path = alignment / "validation_retrieval" / f"stage2_epoch{selected_epoch:03d}.pt"
    paths = {
        "selection": selection_path,
        "selected_checkpoint": checkpoint_path,
        "validation_index": index_path,
        "fresh_snapshot": fresh_path,
        "selected_snapshot": selected_path,
    }
    for label, path in paths.items():
        _require(path.resolve().is_relative_to(root), f"{label} escaped the requested run_root")
    bindings = {label: _bound_artifact(audit, path, label) for label, path in paths.items()}
    audit_binding = {
        "path": str(audit_path), "sha256": _sha256_file(audit_path), "bytes": audit_path.stat().st_size,
        "state": audit["state"],
    }

    selection = _read_json(selection_path)
    _require(selection.get("seed") == 42, "Selection is not the fixed single seed-42 run")
    _require(isinstance(selection.get("device"), str) and selection["device"].startswith("cuda:"),
             "Paired validation requires the completed formal CUDA selection")
    _require(selection.get("checkpoint") == bindings["selected_checkpoint"]["path"],
             "Selection checkpoint path differs from the fixed best checkpoint")
    _require(selection.get("checkpoint_sha256") == bindings["selected_checkpoint"]["sha256"],
             "Selection does not bind the fixed best checkpoint")
    stage2 = selection.get("stages", {}).get("stage2")
    _require(isinstance(stage2, Mapping) and stage2.get("best_epoch") == selected_epoch,
             "Selection stage2 best epoch differs from the completed audit")
    _require(selection.get("validation_index", {}).get("path") == bindings["validation_index"]["path"]
             and selection.get("validation_index", {}).get("sha256") == bindings["validation_index"]["sha256"],
             "Selection does not bind the fixed full validation index")
    _require(sigmoid_checkpoint.get("path") == bindings["selected_checkpoint"]["path"]
             and sigmoid_checkpoint.get("sha256") == bindings["selected_checkpoint"]["sha256"],
             "A29 sigmoid audit does not bind the selected checkpoint file")

    source_binding = {
        "run_root": str(root),
        "seed": selection["seed"],
        "formal_source": "verified_completed_optimization_audit_and_fresh_parent",
        "selected_epoch": selected_epoch,
        "validation_index": bindings["validation_index"],
        "fresh_snapshot": {**bindings["fresh_snapshot"], "epoch": 0, "kind": "fresh_parent"},
        "selected_snapshot": {**bindings["selected_snapshot"], "epoch": selected_epoch, "kind": "selected"},
        "selection": bindings["selection"],
        "selected_checkpoint": bindings["selected_checkpoint"],
        "completed_audit": audit_binding,
        "audit_artifact_sha256": dict(audit["artifact_sha256"]),
    }
    return {
        "run_root": root,
        "audit": audit,
        "selection": selection,
        "validation_index": _load_torch_mapping(index_path, "full validation index"),
        "fresh_snapshot": _load_torch_mapping(fresh_path, "fresh parent validation snapshot"),
        "selected_snapshot": _load_torch_mapping(selected_path, "selected validation snapshot"),
        "binding": source_binding,
    }


def _binding_record(binding: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = binding.get(name)
    _require(isinstance(value, Mapping), f"Missing {name} source binding")
    path_value = value.get("path")
    expected = value.get("sha256")
    _require(isinstance(path_value, str) and isinstance(expected, str)
             and len(expected) == 64 and not set(expected) - set("0123456789abcdef"),
             f"Malformed {name} source binding")
    path = Path(path_value).expanduser().resolve()
    observed = _sha256_file(path)
    _require(observed == expected, f"{name} source fingerprint changed: {path}")
    record = {"path": str(path), "sha256": observed, "bytes": path.stat().st_size}
    if "epoch" in value:
        record["epoch"] = value["epoch"]
    if "kind" in value:
        record["kind"] = value["kind"]
    return record


def _validate_source_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    _require(isinstance(binding, Mapping), "Paired validation diagnostic requires source bindings")
    normalized = dict(binding)
    for name in ("validation_index", "fresh_snapshot", "selected_snapshot"):
        normalized[name] = _binding_record(binding, name)
    fresh = normalized["fresh_snapshot"]
    selected = normalized["selected_snapshot"]
    _require(fresh["path"] != selected["path"],
             "Fresh parent and selected validation snapshots must be different artifacts")
    _require(Path(fresh["path"]).name == _FRESH_PARENT_NAME,
             "Fresh parent must be the same-run baseline_epoch000.pt snapshot")
    selected_match = _SELECTED_SNAPSHOT_RE.fullmatch(Path(selected["path"]).name)
    _require(selected_match is not None,
             "Selected validation snapshot must be a stage2_epochNNN.pt artifact")
    selected_epoch = binding.get("selected_epoch")
    _require(type(selected_epoch) is int and selected_epoch >= 1,
             "Paired validation binding lacks a positive selected_epoch")
    observed_epoch = int(selected_match.group("epoch"))
    _require(observed_epoch == selected_epoch,
             "Selected validation snapshot filename disagrees with selected_epoch")
    if "epoch" in selected:
        _require(selected["epoch"] == selected_epoch,
                 "Selected validation snapshot receipt has the wrong epoch")
    if "epoch" in fresh:
        _require(fresh["epoch"] == 0, "Fresh parent snapshot must have epoch zero")
    seed = binding.get("seed", DEFAULT_SEED)
    _require(type(seed) is int and seed == DEFAULT_SEED,
             "Paired validation diagnostic is fixed to the single seed-42 run")
    normalized["selected_epoch"] = selected_epoch
    normalized["seed"] = seed
    for optional in ("selection", "selected_checkpoint", "completed_audit"):
        if optional in binding:
            normalized[optional] = _binding_record(binding, optional)
    return normalized


def _rank_metrics(ranks: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    values = np.asarray(ranks, dtype=np.int64)[np.asarray(mask, dtype=np.bool_)]
    count = int(values.size)
    if count == 0:
        return {"n": 0, **{metric: None for metric in _METRICS}}
    result: dict[str, Any] = {"n": count}
    for metric, cutoff in (("top1", 1), ("top5", 5), ("top10", 10), ("top20", 20)):
        result[metric] = float(((values > 0) & (values <= cutoff)).mean())
    reciprocal = np.zeros(values.shape, dtype=np.float64)
    np.divide(1.0, values, out=reciprocal, where=values > 0)
    result["mrr"] = float(reciprocal.mean())
    return result


def _metric_delta(baseline: Mapping[str, Any], selected: Mapping[str, Any]) -> dict[str, Any]:
    return {
        metric: (None if baseline[metric] is None or selected[metric] is None
                 else float(selected[metric] - baseline[metric]))
        for metric in _METRICS
    }


def _rank_group(ranks: np.ndarray) -> np.ndarray:
    ranks = np.asarray(ranks, dtype=np.int64)
    labels = np.full(ranks.shape, "invalid", dtype="<U9")
    labels[ranks == 1] = "rank1"
    labels[(ranks >= 2) & (ranks <= 20)] = "rank2_20"
    labels[ranks > 20] = "rank_gt20"
    return labels


def _gain_loss(baseline: np.ndarray, selected: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    baseline = np.asarray(baseline, dtype=np.int64)
    selected = np.asarray(selected, dtype=np.int64)
    mask = np.asarray(mask, dtype=np.bool_)
    baseline_top1 = baseline == 1
    selected_top1 = selected == 1
    baseline_top20 = (baseline > 0) & (baseline <= 20)
    selected_top20 = (selected > 0) & (selected <= 20)
    return {
        "gained": {
            "top1": int((mask & selected_top1 & ~baseline_top1).sum()),
            "top20": int((mask & selected_top20 & ~baseline_top20).sum()),
        },
        "lost": {
            "top1": int((mask & baseline_top1 & ~selected_top1).sum()),
            "top20": int((mask & baseline_top20 & ~selected_top20).sum()),
        },
    }


def _contribution(
    baseline: np.ndarray,
    selected: np.ndarray,
    mask: np.ndarray,
    overall_gain_loss: Mapping[str, Any],
) -> dict[str, Any]:
    mask = np.asarray(mask, dtype=np.bool_)
    n = int(mask.sum())
    counts = _gain_loss(baseline, selected, mask)
    baseline_metrics = _rank_metrics(baseline, mask)
    selected_metrics = _rank_metrics(selected, mask)
    baseline_top1 = int((mask & (np.asarray(baseline) == 1)).sum())
    selected_top1 = int((mask & (np.asarray(selected) == 1)).sum())
    baseline_top20 = int((mask & (np.asarray(baseline) > 0) & (np.asarray(baseline) <= 20)).sum())
    selected_top20 = int((mask & (np.asarray(selected) > 0) & (np.asarray(selected) <= 20)).sum())

    def share(value: int, total: int) -> float | None:
        return None if total == 0 else float(value / total)

    return {
        "query_share": float(n / len(mask)),
        "baseline_top1_queries": baseline_top1,
        "selected_top1_queries": selected_top1,
        "baseline_top20_queries": baseline_top20,
        "selected_top20_queries": selected_top20,
        "delta_top1_queries": selected_top1 - baseline_top1,
        "delta_top20_queries": selected_top20 - baseline_top20,
        "metric_delta_contribution": {
            metric: (None if baseline_metrics[metric] is None or selected_metrics[metric] is None
                     else float((selected_metrics[metric] - baseline_metrics[metric]) * n / len(mask)))
            for metric in _METRICS
        },
        "top1_gained_share": share(counts["gained"]["top1"], overall_gain_loss["gained"]["top1"]),
        "top1_lost_share": share(counts["lost"]["top1"], overall_gain_loss["lost"]["top1"]),
        "top20_gained_share": share(counts["gained"]["top20"], overall_gain_loss["gained"]["top20"]),
        "top20_lost_share": share(counts["lost"]["top20"], overall_gain_loss["lost"]["top20"]),
    }


def audit_paired_rank_migration(
    validation_index: Mapping[str, Any],
    fresh_snapshot: Mapping[str, Any],
    selected_snapshot: Mapping[str, Any],
    *,
    binding: Mapping[str, Any],
    expected_queries: int | None = DEFAULT_VALIDATION_QUERIES,
) -> dict[str, Any]:
    """Replay one completed validation pair and partition its rank migration.

    ``fresh_snapshot`` is always the same-run ``baseline_epoch000.pt`` parent;
    ``selected_snapshot`` is the saved validation score artifact for the frozen
    selected stage-2 epoch.  No model is loaded or evaluated here.
    """

    source_binding = _validate_source_binding(binding)
    migration = audit_rank_migration(
        validation_index,
        fresh_snapshot,
        selected_snapshot,
        expected_queries=expected_queries,
        binding=source_binding,
    )
    migration_summary = migration["summary"]
    arrays = {key: np.asarray(value) for key, value in migration["per_query"].items()}
    target_ids = np.asarray(arrays["target_identity_2d"])
    _require(target_ids.ndim == 1 and target_ids.size == len(arrays["baseline_rank"]),
             "Validation target identity array has the wrong shape")
    _require(all(value is not None and str(value) != "" for value in target_ids.tolist()),
             "Validation target identity is missing for one or more queries")
    target_ids = np.asarray([str(value) for value in target_ids.tolist()], dtype="<U128")
    baseline_rank = np.asarray(arrays["baseline_rank"], dtype=np.int64)
    selected_rank = np.asarray(arrays["selected_rank"], dtype=np.int64)
    _require(baseline_rank.shape == selected_rank.shape == target_ids.shape,
             "Paired rank arrays and target identities have different lengths")
    _require(np.all(baseline_rank >= 0) and np.all(selected_rank >= 0),
             "Rank replay produced a negative rank")

    target_measurements = Counter(target_ids.tolist())
    measurement_count = np.asarray([target_measurements[value] for value in target_ids], dtype=np.int64)
    measurement_group = np.asarray(
        ["single" if count == 1 else "multiple" for count in measurement_count], dtype="<U8"
    )
    fresh_rank_group = _rank_group(baseline_rank)
    group_key = np.asarray(
        [f"{measurement}__fresh_{rank}" for measurement, rank in zip(measurement_group, fresh_rank_group, strict=True)],
        dtype="<U32",
    )
    overall_mask = np.ones(len(baseline_rank), dtype=np.bool_)
    overall_baseline = _rank_metrics(baseline_rank, overall_mask)
    overall_selected = _rank_metrics(selected_rank, overall_mask)
    overall_gain_loss = _gain_loss(baseline_rank, selected_rank, overall_mask)
    groups: dict[str, Any] = {}
    for measurement in _MEASUREMENT_GROUPS:
        for rank_group in _FRESH_RANK_GROUPS:
            key = f"{measurement}__fresh_{rank_group}"
            mask = (measurement_group == measurement) & (fresh_rank_group == rank_group)
            baseline_metrics = _rank_metrics(baseline_rank, mask)
            selected_metrics = _rank_metrics(selected_rank, mask)
            groups[key] = {
                "measurement_group": measurement,
                "fresh_rank_group": rank_group,
                "n": int(mask.sum()),
                "baseline": baseline_metrics,
                "selected": selected_metrics,
                "delta": _metric_delta(baseline_metrics, selected_metrics),
                **_gain_loss(baseline_rank, selected_rank, mask),
                "contribution": _contribution(
                    baseline_rank, selected_rank, mask, overall_gain_loss
                ),
            }

    group_count = sum(item["n"] for item in groups.values())
    _require(group_count == len(baseline_rank), "Paired validation groups do not conserve all queries")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_paired_validation_rank_diagnostic",
        "formal_report_eligible": bool(migration_summary.get("formal_report_eligible")),
        "descriptive_not_causal": True,
        "interpretation": "descriptive_not_causal",
        "queries": int(len(baseline_rank)),
        "seed": int(source_binding["seed"]),
        "seed_scope": "single_seed",
        "validation_only": True,
        "test_data_read": False,
        "model_inference": False,
        "training": False,
        "replay": "audit_rank_migration stable=False CPU saved-score replay",
        "selected_epoch": int(source_binding["selected_epoch"]),
        "target_identity_source": migration_summary.get("target_identity_source"),
        "target_identities": int(len(target_measurements)),
        "measurement_group_counts": {
            "single": int((measurement_group == "single").sum()),
            "multiple": int((measurement_group == "multiple").sum()),
        },
        "fresh_rank_group_counts": {
            rank_group: int((fresh_rank_group == rank_group).sum())
            for rank_group in _FRESH_RANK_GROUPS
        },
        "overall": {
            "n": int(len(baseline_rank)),
            "baseline": overall_baseline,
            "selected": overall_selected,
            "delta": _metric_delta(overall_baseline, overall_selected),
            **overall_gain_loss,
        },
        "groups": groups,
        "group_conservation": group_count == len(baseline_rank),
        "rank_replay_summary": {
            key: migration_summary[key] for key in (
                "state", "protocol", "target_identity_source", "query_target_rows_available",
                "target_identity_missing_queries", "baseline_counts", "selected_counts",
                "transition_matrix_rows_baseline_cols_selected", "invalid_rank_queries",
            )
        },
        "input_bindings": source_binding,
        "raw_input_sha256": {
            key: value["sha256"] for key, value in source_binding.items()
            if isinstance(value, Mapping) and isinstance(value.get("path"), str)
            and isinstance(value.get("sha256"), str)
        },
    }
    arrays.update({
        "target_identity_2d": target_ids,
        "measurement_count": measurement_count,
        "measurement_group": measurement_group,
        "fresh_rank_group": fresh_rank_group,
        "group_key": group_key,
    })
    return {"summary": summary, "per_query": arrays}


def write_paired_validation_diagnostic(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Write a paired report into a new directory using the existing writer."""

    return write_migration_diagnostic(result, output_dir)


__all__ = ["audit_paired_rank_migration", "load_completed_run", "write_paired_validation_diagnostic"]
