"""Recompute A33's fixed low/high graph-coverage mechanism comparison from saved scores."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from SpecEmbedding.utils.storage import external_storage_root, storage_environment, storage_path

PRODUCER_COMMIT = "7412b7def52e9f7887a2eba380b342e5f6ca81bd"
A12_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
A12_SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"
A12_AUDIT_SHA256 = "c6c5f8fcec134060328f8790ce7af912c613143d184731348607a37159b0fb6c"
A12_AUDIT_RELATIVE = "audits/optimization_a12_20260911/receipt.json"
A12_CHECKPOINT_RELATIVE = (
    "experiments/massspecgym_v15_opt_a12_20260911_topk256/"
    "alignment42_topk256/best_model_stage2.pth"
)
METRICS = ("top1", "top5", "top10", "top20", "mrr")
PEAK_BIN_UPPER_BOUNDS = (10, 30, 60, 99)
MIN_IDENTITIES_PER_SIDE = 5
QUERY_COUNT = 19423
PROTOCOL = (
    "v1.5 source candidate order; 2D InChIKey; audited graph exclusions; "
    "torchmetrics 1.8.2 CPU argsort descending"
)

FIXED_SOURCE_SHA256 = {
    "audits/validation_locality_a12_20260912/receipt.json":
        "3de7129a511d7da41bf239679d281925e6350f58d1ede1a7617dbf55a021a56f",
    "audits/validation_locality_a12_20260912/verification.json":
        "dd0599ff15ef69f9464110c2f4690a1991f5ab919dfc62a8ee803c122e7502f4",
    "audits/validation_locality_a12_20260912/inputs.json":
        "7d7a28dfe8414295f44930234ec9ece2edd869b40510b008c825146bb793c35b",
    "audits/validation_locality_a12_20260912/diagnose.py":
        "07315cac3b84f6f765b5663a40518451137cd94323f1396ec53aef64f800666d",
    "audits/validation_locality_a12_20260912/graphs.json":
        "9adb1c33e4062d80edd1152911a0aad2c9a45a7c2c08745c5bcef607bd48fc07",
    "audits/validation_locality_a12_20260912/queries.npy":
        "3f984400b7095a43c0f65fa2bdec65bb8488926d4215a4f59e842d2683dcf722",
    "audits/validation_locality_a12_20260912/strata.json":
        "a5b29863bdd228cf8ac2cdaa35145ccb91ded874ab7fa723a55b9d917838d93f",
    "audits/validation_locality_a12_20260912/sensitivity.json":
        "16d7f3d0b6e7ad17bfeb0ec7a7602bdef3f1fb4232a66bf0b9579c40c8c0e0f5",
    "audits/validation_locality_a12_20260912/sensitivity.py":
        "f62163bc8c68b9a16259d1f5c5fb57d326b36b026b6ad17c7de35b004f54b328",
    "audits/query_metadata_a04_e020_20260910/receipt.json":
        "61a93ebcfaf4b4728683b0a968505fbdee98e464b295827805703636722429cf",
    "audits/query_metadata_a04_e020_20260910/verification.json":
        "2df2dc7b0d22c8555f91129561ad3c052a1ebee84bea7397f501899b7c38eec5",
    "audits/query_metadata_a04_e020_20260910/train_validation_metadata.tsv":
        "67079f905cbbe63b85c21846d4b7cc2dcdd5671622ac24d988bb5b1ff55d7c33",
    "audits/optimization_a14_mechanism_20260912/summary.json":
        "06d29d47aa9cd070860be4e9bcca103735c2b3dd5464a3be8d3eccc559cbd96f",
    "audits/optimization_a14_mechanism_20260912/read_only_calculation.txt":
        "105b191cef519fa886a441d84dacc6ea1c281d8426eaded6a4f02883977298dd",
    "audits/optimization_a14_decision_20260912/decision.json":
        "e617eae48a479aa9ea1c6bb2cd86e4264de2b94e9bad35e061f372ef793a492c",
    "audits/optimization_a14_20260912/receipt.json":
        "5a33728c8416e64dacbf28c8c3ce1615eda657d204d57ea889685ee1e867ae13",
    "audits/optimization_a12_a13_decisions_20260911/decision.json":
        "d1b0b1107dbb1dba9e2aaf766923f536b8e852addd2baca17f4439907add08dc",
}


@dataclass(frozen=True)
class QueryFeature:
    raw_query: int
    molecule_index: int
    identity_2d: str
    coverage4: float
    precursor_mz: float
    peaks: int
    adduct: str
    instrument: str


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_fixed_a12_incumbent_decision(
    decision: Mapping[str, Any], storage_root: str | Path,
) -> dict[str, Any]:
    """Validate the pinned historical A12 finalization without importing its rank results."""

    root = Path(storage_root).expanduser().resolve()
    require(decision.get("state") == "complete_finalization" and decision.get("incumbent") == "A12",
            "Fixed A12/A13 decision does not identify the finalized A12 incumbent")
    decisions = decision.get("decisions")
    require(isinstance(decisions, Mapping), "Fixed A12/A13 finalization has no decision entries")
    a12 = decisions.get("a12")
    require(isinstance(a12, Mapping)
            and a12.get("state") == "final_decision"
            and a12.get("promoted") is True
            and type(a12.get("selected_epoch")) is int
            and a12.get("selected_epoch") == 22,
            "Fixed A12 entry is not the promoted final epoch-22 decision")

    checkpoint_path = (root / A12_CHECKPOINT_RELATIVE).resolve()
    run_path = checkpoint_path.parents[1]
    audit_path = (root / A12_AUDIT_RELATIVE).resolve()
    require(a12.get("checkpoint_sha256") == A12_CHECKPOINT_SHA256
            and a12.get("selection_sha256") == A12_SELECTION_SHA256
            and a12.get("audit_sha256") == A12_AUDIT_SHA256,
            "Fixed A12 checkpoint/selection/audit hashes differ from the pinned incumbent")
    require(a12.get("run") == str(run_path)
            and a12.get("selected_checkpoint") == str(checkpoint_path)
            and a12.get("audit") == str(audit_path),
            "Fixed A12 run/checkpoint/audit paths differ from the pinned incumbent")
    require(a12.get("split") == "validation"
            and type(a12.get("seed")) is int and a12.get("seed") == 42
            and type(a12.get("queries")) is int and a12.get("queries") == QUERY_COUNT
            and a12.get("protocol") == PROTOCOL
            and a12.get("review_parent") == "A04"
            and a12.get("test_used") is False,
            "Fixed A12 decision differs from its validation-only scientific protocol")
    candidate_review = a12.get("all_audited_candidate_review")
    require(isinstance(candidate_review, Mapping)
            and candidate_review.get("test_used_for_decision") is False,
            "Fixed A12 candidate review does not explicitly exclude test data")

    # Keep this summary provenance-only: historical metrics, ranks and comparisons
    # are deliberately not returned or consumed by the mechanism diagnostic.
    return {
        "decision_entry": "decisions.a12",
        "finalization_state": decision["state"],
        "incumbent": decision["incumbent"],
        "state": a12["state"],
        "promoted": a12["promoted"],
        "selected_epoch": a12["selected_epoch"],
        "run": str(run_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": A12_CHECKPOINT_SHA256,
        "selection_sha256": A12_SELECTION_SHA256,
        "audit": str(audit_path),
        "audit_sha256": A12_AUDIT_SHA256,
        "split": "validation",
        "seed": 42,
        "queries": QUERY_COUNT,
        "protocol": PROTOCOL,
        "review_parent": "A04",
        "test_used": False,
        "candidate_review_test_used_for_decision": False,
    }


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON artifact: {path}") from error
    require(isinstance(result, dict), f"JSON artifact must be an object: {path}")
    return result


def _sha256(value: Any, label: str) -> str:
    require(isinstance(value, str) and len(value) == 64
            and not set(value) - set("0123456789abcdef"), f"Malformed SHA-256: {label}")
    return value


def _report_artifact(report: Mapping[str, Any], path: Path, *, verify_bytes: bool = True) -> str:
    key = str(path.resolve())
    artifacts = report.get("artifact_sha256")
    require(isinstance(artifacts, Mapping) and key in artifacts,
            f"Public optimization audit does not bind {key}")
    digest = _sha256(artifacts[key], f"audit artifact {key}")
    if verify_bytes:
        require(path.is_file() and sha256_file(path) == digest,
                f"Public-audit artifact changed: {path}")
    return digest


def validate_public_completion_bindings(
    run_root: str | Path,
    audit_report_path: str | Path,
    decision_path: str | Path,
    storage_root: str | Path,
) -> dict[str, Any]:
    """Bind only the selected A33 and fresh-parent artifacts named by public evidence."""

    run = Path(run_root).resolve()
    report_path, decision_file = Path(audit_report_path).resolve(), Path(decision_path).resolve()
    root = external_storage_root(storage_root)
    require(run.is_relative_to(root), "A33 run root is outside the configured storage root")
    require(report_path.is_relative_to(root / "audits") and decision_file.is_relative_to(root / "audits"),
            "Public audit and frozen decision must be stored under the configured audits root")
    require(report_path.is_file() and decision_file.is_file(), "Missing public audit or frozen decision")
    report_sha = sha256_file(report_path)
    decision_sha = sha256_file(decision_file)
    report = _read_json(report_path)
    decision = _read_json(decision_file)
    require(sha256_file(report_path) == report_sha,
            "Public audit report changed while it was being read")
    require(sha256_file(decision_file) == decision_sha,
            "Frozen decision changed while it was being read")
    require(report.get("state") == "complete_validation_audit"
            and report.get("test_evaluated_by_this_audit") is False,
            "A33 public audit is not a completed validation-only audit")
    audit_versions = report.get("audit_versions")
    require(report.get("protocol") == PROTOCOL
            and isinstance(audit_versions, Mapping)
            and audit_versions.get("torch") == version("torch")
            and audit_versions.get("torchmetrics") == "1.8.2",
            "Public audit does not bind the fixed CPU argsort runtime")
    require(report.get("run") == str(run) and report.get("source_commit") == PRODUCER_COMMIT,
            "Public audit run or producer commit is not the fixed A33 R3 source")
    require(report.get("full_epoch_counts", {}).get("val") == QUERY_COUNT,
            "Public audit does not bind the complete 19,423-query validation split")
    require(decision.get("state") == "complete_decision" and decision.get("attempt") == "A33"
            and decision.get("split") == "validation" and decision.get("seed") == 42,
            "Frozen decision is not the A33 validation decision")
    decision_outcome = decision.get("outcome")
    require(isinstance(decision_outcome, str) and decision_outcome.strip(),
            "Frozen decision has no explicit outcome")
    require(decision.get("protocol") == report.get("protocol"),
            "Frozen decision and public audit protocols differ")
    evidence = decision.get("evidence_sha256")
    require(isinstance(evidence, Mapping)
            and evidence.get(str(report_path)) == report_sha,
            "Frozen decision does not bind this exact public audit report")
    require(decision.get("source_commit", PRODUCER_COMMIT) == PRODUCER_COMMIT,
            "Frozen decision names another producer commit")

    status_path = run / "status.json"
    manifest_path = run / "inputs_and_commands.json"
    runtime_path = run / "runtime_params.yaml"
    baseline_receipt_path = run / "baseline_validation" / "metrics.json"
    index_path = run / "validation" / "mass_val_topk256.pt"
    selection_path = run / "alignment42_topk256" / "alignment_selection.json"
    selected_checkpoint_path = run / "alignment42_topk256" / "best_model_stage2.pth"
    baseline_snapshot_path = run / "baseline_validation" / "baseline_epoch000.pt"

    for path in (status_path, manifest_path, runtime_path, baseline_receipt_path,
                 index_path, selection_path, selected_checkpoint_path, baseline_snapshot_path):
        _report_artifact(report, path)
    status = _read_json(status_path)
    manifest = _read_json(manifest_path)
    selection = _read_json(selection_path)
    require(status.get("state") == "complete"
            and all(stage.get("state") == "complete" for stage in status.get("stages", [])),
            "A33 runner status is not complete")
    require(manifest.get("git_commit") == PRODUCER_COMMIT,
            "A33 input manifest is bound to another producer commit")
    require(status.get("runtime_config_sha256") == _report_artifact(report, runtime_path),
            "A33 runtime configuration differs from the runner status")
    source_config = Path(manifest.get("source_config", "")).resolve()
    source_config_sha = _sha256(manifest.get("source_config_sha256"), "manifest source_config_sha256")
    require(source_config.is_file() and sha256_file(source_config) == source_config_sha
            and _report_artifact(report, source_config) == source_config_sha,
            "A33 source configuration is not bound by the public audit")

    baseline_binding = manifest.get("inputs", {}).get("baseline_checkpoint")
    expected_parent = (root / A12_CHECKPOINT_RELATIVE).resolve()
    require(isinstance(baseline_binding, Mapping)
            and Path(str(baseline_binding.get("path", ""))).resolve() == expected_parent
            and baseline_binding.get("sha256") == A12_CHECKPOINT_SHA256,
            "A33 fresh baseline is not bound to the fixed A12 parent checkpoint")
    require(_report_artifact(report, expected_parent, verify_bytes=False) == A12_CHECKPOINT_SHA256,
            "Public audit does not pin the fixed A12 parent checkpoint")

    selected_epoch = report.get("selected_epoch")
    require(type(selected_epoch) is int and selected_epoch > 0,
            "Public audit has no selected validation epoch")
    stage = selection.get("stages", {}).get("stage2", {})
    require(stage.get("best_epoch") == selected_epoch,
            "A33 selected epoch differs between audit and selection")
    selected_checkpoint_sha = _report_artifact(report, selected_checkpoint_path, verify_bytes=False)
    require(selection.get("checkpoint_sha256") == selected_checkpoint_sha
            and decision.get("selected_checkpoint_sha256") == selected_checkpoint_sha,
            "Selected checkpoint hash is not shared by selection, audit, and decision")
    require(decision.get("selected_epoch") == selected_epoch,
            "Frozen decision selected another A33 epoch")
    selected_metrics = report.get("selected_metrics")
    baseline_metrics = report.get("baseline_metrics")
    require(isinstance(selected_metrics, Mapping) and set(METRICS) <= set(selected_metrics)
            and decision.get("selected_metrics") == {key: selected_metrics[key] for key in METRICS},
            "Frozen decision selected metrics differ from the public audit")
    require(isinstance(baseline_metrics, Mapping) and set(METRICS) <= set(baseline_metrics)
            and decision.get("fresh_parent_metrics") == {key: baseline_metrics[key] for key in METRICS},
            "Frozen decision fresh-parent metrics differ from the public audit")

    selected_snapshot_path = (
        run / "alignment42_topk256" / "validation_retrieval" / f"stage2_epoch{selected_epoch:03d}.pt"
    )
    _report_artifact(report, selected_snapshot_path)
    return {
        "run_root": run,
        "audit_report_path": report_path,
        "audit_report_sha256": report_sha,
        "decision_path": decision_file,
        "decision_sha256": decision_sha,
        "report": report,
        "decision": decision,
        "manifest": manifest,
        "selection": selection,
        "selected_epoch": selected_epoch,
        "selected_checkpoint_sha256": selected_checkpoint_sha,
        "selected_metrics": {key: selected_metrics[key] for key in METRICS},
        "baseline_metrics": {key: baseline_metrics[key] for key in METRICS},
        "paths": {
            "status": status_path,
            "manifest": manifest_path,
            "runtime_config": runtime_path,
            "source_config": source_config,
            "baseline_receipt": baseline_receipt_path,
            "baseline_checkpoint": expected_parent,
            "validation_index": index_path,
            "baseline_snapshot": baseline_snapshot_path,
            "selection": selection_path,
            "selected_checkpoint": selected_checkpoint_path,
            "selected_snapshot": selected_snapshot_path,
        },
        "artifact_sha256": {
            name: _report_artifact(report, path, verify_bytes=name not in ("baseline_checkpoint", "selected_checkpoint"))
            for name, path in {
                "status": status_path,
                "manifest": manifest_path,
                "runtime_config": runtime_path,
                "source_config": source_config,
                "baseline_receipt": baseline_receipt_path,
                "baseline_checkpoint": expected_parent,
                "validation_index": index_path,
                "baseline_snapshot": baseline_snapshot_path,
                "selection": selection_path,
                "selected_checkpoint": selected_checkpoint_path,
                "selected_snapshot": selected_snapshot_path,
            }.items()
        },
    }


def _fixed_method_sources(storage_root: str | Path) -> dict[str, Any]:
    root = external_storage_root(storage_root)
    paths = {relative: storage_path(relative, root) for relative in FIXED_SOURCE_SHA256}
    hashes: dict[str, str] = {}
    for relative, path in paths.items():
        expected = FIXED_SOURCE_SHA256[relative]
        require(path.is_file() and sha256_file(path) == expected,
                f"Fixed A12/A14 method source changed: {path}")
        hashes[str(path)] = expected

    locality_root = root / "audits" / "validation_locality_a12_20260912"
    metadata_root = root / "audits" / "query_metadata_a04_e020_20260910"
    method_root = root / "audits" / "optimization_a14_mechanism_20260912"
    locality_receipt = _read_json(locality_root / "receipt.json")
    locality_verification = _read_json(locality_root / "verification.json")
    sensitivity = _read_json(locality_root / "sensitivity.json")
    metadata_receipt = _read_json(metadata_root / "receipt.json")
    metadata_verification = _read_json(metadata_root / "verification.json")
    method_summary = _read_json(method_root / "summary.json")
    method_decision = _read_json(root / "audits" / "optimization_a14_decision_20260912" / "decision.json")
    previous_a12_decision = _read_json(
        root / "audits" / "optimization_a12_a13_decisions_20260911" / "decision.json"
    )

    require(locality_receipt.get("state") == "complete_fixed_score_input_diagnostic"
            and locality_verification.get("state") == "complete_independent_readback"
            and locality_verification.get("receipt_sha256") == FIXED_SOURCE_SHA256[
                "audits/validation_locality_a12_20260912/receipt.json"
            ], "Fixed D30 A12 locality diagnostic receipt chain is incomplete")
    for name, digest in locality_receipt.get("files_sha256", {}).items():
        relative = f"audits/validation_locality_a12_20260912/{name}"
        require(relative in FIXED_SOURCE_SHA256 and digest == FIXED_SOURCE_SHA256[relative],
                f"D30 receipt has an unexpected fixed source binding: {name}")
    require(metadata_receipt.get("state") == "complete_full_metadata_and_fixed_score_audit"
            and metadata_verification.get("state") == "independent_serialized_artifact_checks_passed"
            and metadata_verification.get("receipt_sha256") == FIXED_SOURCE_SHA256[
                "audits/query_metadata_a04_e020_20260910/receipt.json"
            ]
            and metadata_receipt.get("output_sha256", {}).get("train_validation_metadata.tsv")
            == FIXED_SOURCE_SHA256[
                "audits/query_metadata_a04_e020_20260910/train_validation_metadata.tsv"
            ], "Fixed D14 query-metadata receipt chain is incomplete")
    require(sensitivity.get("state") == "complete_descriptive_sensitivity"
            and method_summary.get("state") == "complete_descriptive_mechanism_analysis",
            "Fixed A12/A14 mechanism method sources are not complete")
    rules = method_summary.get("rules", {})
    require(rules.get("coverage_split") == 0.5 and rules.get("mass_bin_da") == 100
            and rules.get("peak_bins") == list(PEAK_BIN_UPPER_BOUNDS)
            and rules.get("minimum_distinct_identities_each_side") == MIN_IDENTITIES_PER_SIDE
            and rules.get("query_weight") == "1 / complete-validation 2D target identity frequency"
            and rules.get("stratum_weight") == "min(sum low weights, sum high weights)",
            "A14 fixed strata rules differ from the established method")
    require(method_decision.get("state") == "complete_decision"
            and method_decision.get("attempt") == "A14"
            and method_decision.get("selected_epoch") == method_summary.get("selected_epoch"),
            "Fixed A14 decision does not match its mechanism summary")
    method_evidence = method_decision.get("evidence_sha256", {})
    for relative in (
        "audits/optimization_a14_mechanism_20260912/summary.json",
        "audits/optimization_a14_mechanism_20260912/read_only_calculation.txt",
        "audits/optimization_a14_20260912/receipt.json",
        "audits/optimization_a12_a13_decisions_20260911/decision.json",
    ):
        path = storage_path(relative, root)
        require(method_evidence.get(str(path)) == FIXED_SOURCE_SHA256[relative],
                f"Frozen A14 decision does not bind {relative}")
    a12_incumbent_binding = validate_fixed_a12_incumbent_decision(previous_a12_decision, root)
    for relative in (
        "audits/validation_locality_a12_20260912/queries.npy",
        "audits/validation_locality_a12_20260912/graphs.json",
        "audits/validation_locality_a12_20260912/sensitivity.json",
        "audits/query_metadata_a04_e020_20260910/train_validation_metadata.tsv",
    ):
        path = storage_path(relative, root)
        require(method_summary.get("input_sha256", {}).get(str(path)) == FIXED_SOURCE_SHA256[relative],
                f"A14 summary does not bind {relative}")

    # The fixed table also contains old A12 ranks; this diagnostic uses only its
    # query, target, coverage, mass, and peak metadata fields.
    query_rows = np.load(locality_root / "queries.npy", allow_pickle=False)
    required_fields = {"raw_query", "molecule_index", "coverage4", "precursor_mz", "peaks"}
    require(query_rows.dtype.names is not None and required_fields <= set(query_rows.dtype.names)
            and query_rows.ndim == 1 and len(query_rows) == locality_receipt.get("queries") == QUERY_COUNT,
            "Fixed A12 query-feature array has an unexpected schema or order")
    graphs_payload = json.loads((locality_root / "graphs.json").read_text(encoding="utf-8"))
    require(isinstance(graphs_payload, list), "Fixed A12 graph inventory is malformed")
    graphs: dict[int, dict[str, Any]] = {}
    for graph in graphs_payload:
        require(isinstance(graph, dict) and type(graph.get("molecule_index")) is int
                and isinstance(graph.get("identity_2d"), str), "Malformed fixed graph record")
        index = graph["molecule_index"]
        require(index not in graphs, "Duplicate molecule index in fixed graph inventory")
        graphs[index] = graph

    metadata_path = metadata_root / "train_validation_metadata.tsv"
    metadata: dict[int, dict[str, str]] = {}
    with metadata_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("split") != "val":
                continue
            raw_query = int(row["raw_query_index"])
            require(raw_query not in metadata, "Duplicate validation raw-query metadata")
            metadata[raw_query] = row

    require(len(metadata) == QUERY_COUNT and len(query_rows) == len(metadata),
            "Fixed A12 query features and D14 validation metadata differ in size")
    features: list[QueryFeature] = []
    seen_raw: set[int] = set()
    for row in query_rows:
        raw_query = int(row["raw_query"])
        molecule_index = int(row["molecule_index"])
        require(raw_query not in seen_raw and raw_query in metadata,
                "Fixed A12 query order is duplicate or absent from D14 metadata")
        seen_raw.add(raw_query)
        graph = graphs.get(molecule_index)
        meta = metadata[raw_query]
        require(graph is not None, "Fixed query target is absent from the graph identity map")
        precursor_mz = float(row["precursor_mz"])
        peaks = int(row["peaks"])
        coverage4 = float(row["coverage4"])
        require(math.isclose(coverage4, float(graph.get("coverage4", math.nan)), rel_tol=0, abs_tol=1e-15),
                "Fixed query coverage differs from its registered graph record")
        require(float(np.float32(float(meta["precursor_mz"]))) == precursor_mz
                and int(meta["tokens_including_precursor"]) == peaks + 1,
                "Fixed A12 query feature differs from D14 raw metadata")
        require(math.isfinite(coverage4) and 0.0 <= coverage4 <= 1.0
                and math.isfinite(precursor_mz) and precursor_mz > 0
                and 1 <= peaks <= PEAK_BIN_UPPER_BOUNDS[-1],
                "Fixed A12 coverage, precursor mass, or peak count is out of scope")
        features.append(QueryFeature(
            raw_query=raw_query,
            molecule_index=molecule_index,
            identity_2d=graph["identity_2d"],
            coverage4=coverage4,
            precursor_mz=precursor_mz,
            peaks=peaks,
            adduct=meta["adduct"],
            instrument=meta["instrument"],
        ))

    sensitivity_cells = sensitivity.get("results", {}).get(
        "identity_balanced_mass_peaks_adduct_instrument", {}
    )
    require(isinstance(sensitivity_cells, Mapping), "Fixed identity-balanced A14 strata are missing")
    _verify_reference_strata(features, sensitivity_cells, method_summary)
    return {
        "root": root,
        "bindings": hashes,
        "a12_incumbent_binding": a12_incumbent_binding,
        "features": features,
        "locality_receipt": locality_receipt,
        "method_summary": method_summary,
    }


def _cell_key(feature: QueryFeature) -> tuple[int, int, str, str]:
    peak_bin = next((i for i, upper in enumerate(PEAK_BIN_UPPER_BOUNDS) if feature.peaks <= upper), None)
    require(peak_bin is not None, "Peak count falls outside the four fixed bins")
    return (int(feature.precursor_mz // 100), peak_bin, feature.adduct, feature.instrument)


def _rank_metrics(ranks: Sequence[int], weights: Sequence[float] | None = None) -> dict[str, float]:
    require(len(ranks) > 0 and (weights is None or len(weights) == len(ranks)), "Cannot score an empty rank group")
    chosen_weights = [1.0] * len(ranks) if weights is None else [float(value) for value in weights]
    denominator = math.fsum(chosen_weights)
    require(denominator > 0 and all(math.isfinite(weight) and weight > 0 for weight in chosen_weights),
            "Rank weights must be finite and positive")
    return {
        **{
            f"top{k}": math.fsum(
                weight for rank, weight in zip(ranks, chosen_weights, strict=True) if 0 < rank <= k
            ) / denominator
            for k in (1, 5, 10, 20)
        },
        "mrr": math.fsum(
            weight / rank for rank, weight in zip(ranks, chosen_weights, strict=True) if rank > 0
        ) / denominator,
    }


def _verify_reference_strata(
    features: Sequence[QueryFeature], reference: Mapping[str, Any], method_summary: Mapping[str, Any]
) -> None:
    rows_by_key: dict[tuple[int, int, str, str], list[int]] = defaultdict(list)
    identities = [row.identity_2d for row in features]
    identity_counts = Counter(identities)
    for index, feature in enumerate(features):
        rows_by_key[_cell_key(feature)].append(index)
    observed: dict[tuple[int, int, str, str], dict[str, Any]] = {}
    for key, indices in rows_by_key.items():
        sides = ([i for i in indices if features[i].coverage4 < 0.5],
                 [i for i in indices if features[i].coverage4 >= 0.5])
        identity_sets = [{identities[i] for i in side} for side in sides]
        if min(map(len, identity_sets)) < MIN_IDENTITIES_PER_SIDE:
            continue
        weights = [[1.0 / identity_counts[identities[i]] for i in side] for side in sides]
        side_weights = [math.fsum(values) for values in weights]
        observed[key] = {
            "low_queries": len(sides[0]),
            "high_queries": len(sides[1]),
            "low_identities": len(identity_sets[0]),
            "high_identities": len(identity_sets[1]),
            "low_weight": side_weights[0],
            "high_weight": side_weights[1],
            "weight": min(side_weights),
        }
    reference_cells = reference.get("cells")
    require(isinstance(reference_cells, list), "Fixed D30 cell receipt has no cell list")
    expected: dict[tuple[int, int, str, str], Mapping[str, Any]] = {}
    for cell in reference_cells:
        key = tuple(cell.get("key", ()))
        require(len(key) == 4 and key not in expected, "Fixed D30 cell key is malformed or duplicated")
        expected[key] = cell
    require(set(observed) == set(expected), "Reconstructed fixed A14 cell membership changed")
    for key, value in observed.items():
        cell = expected[key]
        for field in ("low_queries", "high_queries", "low_identities", "high_identities"):
            require(value[field] == cell.get(field), f"Fixed A14 stratum {field} changed for {key}")
        for field in ("low_weight", "high_weight", "weight"):
            require(math.isclose(value[field], float(cell[field]), rel_tol=1e-12, abs_tol=1e-10),
                    f"Fixed A14 stratum {field} changed for {key}")
    covered = {index for key in observed for index in rows_by_key[key]}
    covered_identities = {identities[i] for i in covered}
    method_result = method_summary
    require(len(observed) == method_result.get("eligible_cells")
            and len(covered) == method_result.get("covered_queries")
            and len(covered_identities) == method_result.get("covered_identities"),
            "Fixed A14 strata summary counts differ from independently reconstructed membership")
    total_weight = math.fsum(cell["weight"] for cell in observed.values())
    require(math.isclose(total_weight, float(method_result.get("weight_total")), rel_tol=1e-12, abs_tol=1e-10),
            "Fixed A14 total stratum weight changed")


def bind_fixed_features_to_index(features: Sequence[QueryFeature], index: Mapping[str, Any]) -> None:
    """Require the fresh run to retain the D30 raw order, candidate index, identity and spectrum metadata."""

    raw_queries = index.get("raw_query_indices")
    require(isinstance(raw_queries, list)
            and raw_queries == [feature.raw_query for feature in features],
            "A33 validation index changed D30 query order or coverage")
    candidates, positives = index.get("candidate_indices"), index.get("positive_mask")
    require(isinstance(candidates, torch.Tensor) and isinstance(positives, torch.Tensor)
            and candidates.dtype == torch.int64 and positives.dtype == torch.bool
            and candidates.shape == positives.shape and candidates.shape[0] == len(features),
            "A33 validation index candidate/positive arrays are malformed")
    identities = index.get("mol_identity_2d")
    sequences = index.get("sequences")
    require(isinstance(identities, list) and isinstance(sequences, list)
            and len(sequences) == len(features), "A33 validation identity inventory is incomplete")
    for position, feature in enumerate(features):
        valid_positive_count = int(positives[position].sum().item())
        require(valid_positive_count == 1,
                f"A33 validation positive identity multiplicity changed at query {feature.raw_query}")
        molecule_index = int(candidates[position][positives[position]][0].item())
        require(molecule_index == feature.molecule_index
                and 0 <= molecule_index < len(identities)
                and identities[molecule_index] == feature.identity_2d,
                f"A33 target candidate or 2D identity changed at query {feature.raw_query}")
        sequence = sequences[position]
        require(isinstance(sequence, Mapping), "Malformed A33 validation spectrum sequence")
        mz = np.asarray(sequence.get("mz"))
        mask = np.asarray(sequence.get("mask"))
        require(mz.shape == mask.shape == (100,) and np.isfinite(mz).all()
                and float(np.float32(mz[0])) == feature.precursor_mz
                and int((~mask[1:]).sum()) == feature.peaks,
                f"A33 spectrum precursor or peak count changed at query {feature.raw_query}")


def rank_snapshot(snapshot: Mapping[str, Any], index: Mapping[str, Any], *, label: str) -> tuple[list[int], dict[str, float]]:
    require(snapshot.get("protocol") == index.get("protocol"), f"{label} snapshot protocol changed")
    require(snapshot.get("raw_query_indices") == index.get("raw_query_indices"),
            f"{label} snapshot query order changed")
    scores, candidates, positives = snapshot.get("scores"), index.get("candidate_indices"), index.get("positive_mask")
    require(isinstance(candidates, torch.Tensor) and isinstance(positives, torch.Tensor)
            and isinstance(scores, torch.Tensor) and scores.dtype == torch.float32
            and scores.shape == candidates.shape == positives.shape,
            f"{label} score matrix shape or dtype changed")
    valid = candidates >= 0
    require(bool(torch.isfinite(scores[valid]).all()) and not bool((positives & ~valid).any()),
            f"{label} has invalid scores or positive labels")
    require(bool((positives.sum(dim=1) == 1).all()), f"{label} validation queries do not have one positive")
    ranks = torch.empty(len(scores), dtype=torch.int64)
    for row in range(len(scores)):
        row_scores = scores[row, valid[row]]
        row_positives = positives[row, valid[row]]
        ordered = torch.argsort(row_scores, descending=True)
        ranks[row] = int(torch.nonzero(row_positives[ordered], as_tuple=False)[0].item()) + 1
    saved_ranks = snapshot.get("ranks")
    require(isinstance(saved_ranks, torch.Tensor) and saved_ranks.dtype == torch.int64
            and torch.equal(ranks, saved_ranks), f"{label} saved ranks differ from CPU argsort(scores)")
    metrics = _rank_metrics([int(value) for value in ranks.tolist()])
    saved_metrics = snapshot.get("metrics", {})
    for name, value in metrics.items():
        require(name in saved_metrics and math.isclose(float(saved_metrics[name]), value, rel_tol=0, abs_tol=1e-12),
                f"{label} saved {name} differs from recomputed scores")
    return [int(value) for value in ranks.tolist()], metrics


def compute_fixed_identity_strata(
    features: Sequence[QueryFeature], fresh_ranks: Sequence[int], selected_ranks: Sequence[int]
) -> dict[str, Any]:
    require(len(features) == len(fresh_ranks) == len(selected_ranks), "Mechanism vectors have different query counts")
    identity_counts = Counter(row.identity_2d for row in features)
    grouped: dict[tuple[int, int, str, str], list[int]] = defaultdict(list)
    for index, feature in enumerate(features):
        grouped[_cell_key(feature)].append(index)
    cells: list[dict[str, Any]] = []
    for key, members in sorted(grouped.items()):
        low = [i for i in members if features[i].coverage4 < 0.5]
        high = [i for i in members if features[i].coverage4 >= 0.5]
        low_ids = {features[i].identity_2d for i in low}
        high_ids = {features[i].identity_2d for i in high}
        if min(len(low_ids), len(high_ids)) < MIN_IDENTITIES_PER_SIDE:
            continue
        low_weights = [1.0 / identity_counts[features[i].identity_2d] for i in low]
        high_weights = [1.0 / identity_counts[features[i].identity_2d] for i in high]
        low_weight, high_weight = math.fsum(low_weights), math.fsum(high_weights)
        cell_weight = min(low_weight, high_weight)
        fresh = {
            "low": _rank_metrics([fresh_ranks[i] for i in low], low_weights),
            "high": _rank_metrics([fresh_ranks[i] for i in high], high_weights),
        }
        selected = {
            "low": _rank_metrics([selected_ranks[i] for i in low], low_weights),
            "high": _rank_metrics([selected_ranks[i] for i in high], high_weights),
        }
        delta = {
            side: {metric: selected[side][metric] - fresh[side][metric] for metric in METRICS}
            for side in ("low", "high")
        }
        cells.append({
            "key": list(key),
            "low_queries": len(low),
            "high_queries": len(high),
            "low_identities": len(low_ids),
            "high_identities": len(high_ids),
            "low_weight": low_weight,
            "high_weight": high_weight,
            "weight": cell_weight,
            "fresh_a12": fresh,
            "selected_a33": selected,
            "delta": delta,
        })
    require(cells, "No fixed identity-balanced low/high cells remain eligible")
    total_weight = math.fsum(cell["weight"] for cell in cells)
    aggregate = {
        model: {
            side: {
                metric: math.fsum(cell["weight"] * cell[model][side][metric] for cell in cells) / total_weight
                for metric in METRICS
            }
            for side in ("low", "high")
        }
        for model in ("fresh_a12", "selected_a33")
    }
    delta = {
        side: {metric: aggregate["selected_a33"][side][metric] - aggregate["fresh_a12"][side][metric]
               for metric in METRICS}
        for side in ("low", "high")
    }
    interaction = {metric: delta["low"][metric] - delta["high"][metric] for metric in METRICS}
    covered_indices = {
        index for cell in cells for index, feature in enumerate(features)
        if list(_cell_key(feature)) == cell["key"]
    }
    return {
        "eligible_cells": len(cells),
        "covered_queries": len(covered_indices),
        "covered_identities": len({features[index].identity_2d for index in covered_indices}),
        "weight_total": total_weight,
        "fresh_a12": aggregate["fresh_a12"],
        "selected_a33": aggregate["selected_a33"],
        "delta": delta,
        "delta_difference_low_minus_high": interaction,
        "cells": cells,
    }


def analyze_saved_scores(
    index: Mapping[str, Any],
    baseline_snapshot: Mapping[str, Any],
    selected_snapshot: Mapping[str, Any],
    features: Sequence[QueryFeature],
    audit_binding: Mapping[str, Any],
) -> dict[str, Any]:
    bind_fixed_features_to_index(features, index)
    fresh_ranks, fresh_metrics = rank_snapshot(baseline_snapshot, index, label="fresh A12 baseline")
    selected_ranks, selected_metrics = rank_snapshot(selected_snapshot, index, label="selected A33")
    for name, computed, expected in (
        ("fresh A12 baseline", fresh_metrics, audit_binding["baseline_metrics"]),
        ("selected A33", selected_metrics, audit_binding["selected_metrics"]),
    ):
        for metric in METRICS:
            require(math.isclose(computed[metric], float(expected[metric]), rel_tol=0, abs_tol=1e-12),
                    f"{name} metrics differ from the public completion audit: {metric}")
    full_delta = {metric: selected_metrics[metric] - fresh_metrics[metric] for metric in METRICS}
    strata = compute_fixed_identity_strata(features, fresh_ranks, selected_ranks)
    delta = strata["delta"]
    interaction = strata["delta_difference_low_minus_high"]
    mechanism = {
        "low_top1_and_mrr_improve": delta["low"]["top1"] > 0 and delta["low"]["mrr"] > 0,
        "low_gain_exceeds_high_gain_on_top1_and_mrr": (
            interaction["top1"] > 0 and interaction["mrr"] > 0
        ),
    }
    mechanism["directional_pattern_supported"] = all(mechanism.values())
    interpretation = (
        "The fixed low/high stratum pattern supports the preregistered directional observation; "
        "this is descriptive evidence, not a causal effect, and it does not change the frozen promotion decision."
        if mechanism["directional_pattern_supported"] else
        "The fixed low/high stratum pattern does not fully support the preregistered directional observation; "
        "this is descriptive evidence, not a causal effect, and it does not change the frozen promotion decision."
    )
    return {
        "state": "complete_a33_fixed_strata_mechanism_diagnostic",
        "scope": "Same complete 19,423-query validation order; saved fresh-parent and selected A33 scores only; no model forward, test read, epoch choice, or promotion change.",
        "selected_epoch": audit_binding["selected_epoch"],
        "selected_checkpoint_sha256": audit_binding["selected_checkpoint_sha256"],
        "queries": len(features),
        "full_query_metrics": {
            "fresh_a12": fresh_metrics,
            "selected_a33": selected_metrics,
            "selected_minus_fresh": full_delta,
        },
        "fixed_identity_balanced_strata": strata,
        "mechanism_interpretation": {**mechanism, "text": interpretation},
        "promotion_decision": audit_binding["decision"].get("outcome"),
        "promotion_changed": False,
    }


def _validate_cpu_storage_environment() -> Path:
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "A33 mechanism diagnostic requires CUDA_VISIBLE_DEVICES to be empty")
    require(os.environ.get("SPECEMBEDDING_REQUIRE_CUDA") == "0",
            "A33 mechanism diagnostic requires SPECEMBEDDING_REQUIRE_CUDA=0")
    root_value = os.environ.get("SPECEMBEDDING_STORAGE_ROOT")
    runtime_value = os.environ.get("SPECEMBEDDING_RUNTIME_ROOT")
    require(root_value is not None and runtime_value is not None,
            "A33 mechanism diagnostic must run through run_with_storage.py with a dedicated runtime root")
    root = external_storage_root(root_value)
    expected = storage_environment(root, runtime_value)
    require(all(os.environ.get(name) == value for name, value in expected.items()),
            "A33 mechanism diagnostic storage environment differs from run_with_storage.py")
    require(not torch.cuda.is_initialized(), "A33 mechanism diagnostic must not initialize CUDA")
    torch.set_num_threads(1)
    return root


def run_a33_mechanism_diagnostic(
    run_root: str | Path,
    audit_report_path: str | Path,
    decision_path: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    root = _validate_cpu_storage_environment()
    output = storage_path(output_root, root)
    run = Path(run_root).resolve()
    runtime = Path(os.environ["SPECEMBEDDING_RUNTIME_ROOT"]).resolve()
    require(output.is_relative_to(root / "audits") and not output.exists(),
            "A33 mechanism diagnostic requires a new, exclusive output directory under audits")
    require(not output.is_relative_to(run) and not run.is_relative_to(output),
            "Mechanism diagnostic output must be independent from the A33 run")
    require(not output.is_relative_to(runtime) and not runtime.is_relative_to(output),
            "Mechanism diagnostic output and runtime cache roots must be independent")
    binding = validate_public_completion_bindings(run, audit_report_path, decision_path, root)
    fixed = _fixed_method_sources(root)
    output.mkdir(parents=True, exist_ok=False)
    try:
        input_bindings = {
            **fixed["bindings"],
            str(binding["audit_report_path"]): binding["audit_report_sha256"],
            str(binding["decision_path"]): binding["decision_sha256"],
            **{str(path): digest for name, path in binding["paths"].items()
               if name not in ("baseline_checkpoint", "selected_checkpoint")
               for digest in (binding["artifact_sha256"][name],)},
        }
        with (output / "inputs.json").open("x", encoding="utf-8") as handle:
            json.dump({"state": "bound_before_diagnostic", "sha256": input_bindings,
                       "fixed_a12_incumbent": fixed["a12_incumbent_binding"]},
                      handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")

        index_before = sha256_file(binding["paths"]["validation_index"])
        baseline_before = sha256_file(binding["paths"]["baseline_snapshot"])
        selected_before = sha256_file(binding["paths"]["selected_snapshot"])
        require(index_before == binding["artifact_sha256"]["validation_index"]
                and baseline_before == binding["artifact_sha256"]["baseline_snapshot"]
                and selected_before == binding["artifact_sha256"]["selected_snapshot"],
                "A33 validation index or saved score snapshot changed before read")
        index = torch.load(binding["paths"]["validation_index"], map_location="cpu", weights_only=False)
        baseline_snapshot = torch.load(binding["paths"]["baseline_snapshot"], map_location="cpu", weights_only=False)
        selected_snapshot = torch.load(binding["paths"]["selected_snapshot"], map_location="cpu", weights_only=False)
        report = analyze_saved_scores(index, baseline_snapshot, selected_snapshot, fixed["features"], binding)
        require(sha256_file(binding["paths"]["validation_index"]) == index_before
                and sha256_file(binding["paths"]["baseline_snapshot"]) == baseline_before
                and sha256_file(binding["paths"]["selected_snapshot"]) == selected_before,
                "A33 validation index or saved score snapshot changed during analysis")
        for path_text, digest in input_bindings.items():
            require(sha256_file(path_text) == digest, f"Bound diagnostic input changed during analysis: {path_text}")
        report["bindings"] = {
            "run_root": str(binding["run_root"]),
            "producer_commit": PRODUCER_COMMIT,
            "public_audit": {"path": str(binding["audit_report_path"]),
                             "sha256": binding["audit_report_sha256"]},
            "frozen_decision": {"path": str(binding["decision_path"]),
                                "sha256": binding["decision_sha256"]},
            "fixed_a12_incumbent": fixed["a12_incumbent_binding"],
            "input_sha256": input_bindings,
            "fixed_method": "A14 identity-balanced D30 strata; A12 ranks are not reused",
        }
        with (output / "receipt.json").open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        return report
    except Exception as error:
        failure = {"state": "failed_a33_mechanism_diagnostic", "error": f"{type(error).__name__}: {error}"}
        with (output / "failure.json").open("x", encoding="utf-8") as handle:
            json.dump(failure, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        raise


__all__ = [
    "QueryFeature",
    "analyze_saved_scores",
    "bind_fixed_features_to_index",
    "compute_fixed_identity_strata",
    "rank_snapshot",
    "run_a33_mechanism_diagnostic",
    "validate_public_completion_bindings",
]
