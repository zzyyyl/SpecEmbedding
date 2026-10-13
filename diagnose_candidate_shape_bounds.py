#!/usr/bin/env python3
"""Run a protected CPU-only candidate graph shape diagnostic.

This is a bounded resource diagnostic, never a training data sampler or model
run. It validates the prepared-input/A12 bindings, scans one record per unique
target row, then materializes unaugmented RDKit graphs for the highest-bound
batch in one complete registered epoch-1 mass-block sampler order.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from SpecEmbedding.utils import candidate_shape_bounds as bounds

DEFAULT_PREPARE_MANIFEST = Path(bounds.EXPECTED_PREPARE_MANIFEST_PATH)


class DiagnosticDeadlineExceeded(TimeoutError):
    """Raised when the protected diagnostic reaches its internal deadline."""


def _read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise bounds.ShapeBoundsError(f"Expected a JSON object: {path}")
    return value


def _read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise bounds.ShapeBoundsError(f"Expected a YAML mapping: {path}")
    return value


def _protected_resource_snapshot() -> dict[str, Any]:
    # The existing verifier checks protocol, current PID/SID, exact RLIMIT_AS
    # and RLIMIT_DATA readback, and VmData/VmSize before this process imports
    # PyTorch, RDKit, or candidate metadata.
    from SpecEmbedding.utils.pairwise_resource_probe import _require_protected_launch

    guard_report = _require_protected_launch()
    guard = bounds.validate_guard_report(guard_report)
    host = bounds.validate_host_and_children(
        bounds.read_host_available_bytes(), bounds.read_owned_child_pids()
    )
    return {"memory_guard": guard, "host_and_children": host}


def _refresh_protected_resource_snapshot() -> dict[str, Any]:
    from SpecEmbedding.utils.pairwise_resource_probe import _active_memory_guard_report

    guard = bounds.validate_guard_report(_active_memory_guard_report())
    host = bounds.validate_host_and_children(
        bounds.read_host_available_bytes(), bounds.read_owned_child_pids()
    )
    return {"memory_guard": guard, "host_and_children": host}


def _production_graph_counter(smiles: str) -> tuple[int, int]:
    from SpecEmbedding.data.graph_utils import smiles_to_graph

    graph = smiles_to_graph(smiles, graph_policy="rdkit_sanitized")
    if graph.x.device.type != "cpu" or graph.edge_index.device.type != "cpu":
        raise bounds.ShapeBoundsError("Production graph builder returned a non-CPU tensor")
    nodes = int(graph.x.shape[0])
    directed_edges = int(graph.edge_index.shape[1])
    del graph
    return nodes, directed_edges


def _validate_candidate_smiles_census(metadata: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    from SpecEmbedding.utils.pairwise_resource_probe import candidate_smiles_length_census

    observed = candidate_smiles_length_census(metadata["mol_smiles"])
    expected = manifest.get("candidate_smiles_length_census")
    if not isinstance(expected, Mapping):
        raise bounds.ShapeBoundsError("prepare02 candidate SMILES census is missing")
    compared_keys = (
        "scope", "candidate_count", "maximum_string_length", "maximum_candidate_index",
        "length_histogram", "longest_tail",
    )
    if any(observed.get(key) != expected.get(key) for key in compared_keys):
        raise bounds.ShapeBoundsError("Loaded candidate SMILES length census differs from prepare02")
    return observed


def _validate_sampler_audit(observed: Mapping[str, Any], recipe: Mapping[str, Any]) -> None:
    expected = recipe.get("registered_epoch1_batching_audit")
    if not isinstance(expected, Mapping) or dict(observed) != dict(expected):
        raise bounds.ShapeBoundsError(
            "Reconstructed full-train mass sampler order differs from the registered A12 epoch-1 audit"
        )


def _run_diagnostic(args: argparse.Namespace, initial_resources: Mapping[str, Any]) -> dict[str, Any]:
    output_dir: Path | None = None
    status_path: Path | None = None
    started = time.monotonic()
    status_written = False
    try:
        output_dir = bounds.require_new_output_directory(args.output, require_data1=True)
        status_path = output_dir / "status.json"
        started_at = datetime.now(timezone.utc).isoformat()
        bounds.write_json_exclusive(status_path, {
            "state": "running",
            "scope": "protected CPU-only resource diagnostic; no training, model result, promotion, GPU, or child process",
            "started_at": started_at,
            "pid": os.getpid(),
            "max_seconds": args.max_seconds,
            "memory_guard_before_imports": initial_resources,
        })
        status_written = True

        manifest_path = Path(args.prepare_manifest).expanduser().resolve(strict=True)
        manifest = _read_json(manifest_path)
        prepare_manifest_receipt = bounds.validate_fixed_prepare_manifest(manifest_path, manifest)
        parent = manifest.get("parent")
        if not isinstance(parent, Mapping):
            raise bounds.ShapeBoundsError("prepare02 manifest has no A12 parent binding")
        selection_path = Path(args.selection or parent.get("selection", {}).get("path", "")).expanduser()
        runtime_path = Path(args.runtime or parent.get("runtime", {}).get("path", "")).expanduser()
        candidate_path = Path(args.candidate_input or manifest.get("candidate_input", "")).expanduser()
        data_path = Path(args.data_path or manifest.get("data_path", "")).expanduser()
        selection = _read_json(selection_path)
        runtime = _read_yaml(runtime_path)
        candidate_input = _read_json(candidate_path)

        input_bindings = bounds.validate_manifest_selection_bindings(
            manifest,
            selection,
            runtime,
            candidate_input,
            manifest_path=manifest_path,
            selection_path=selection_path,
            runtime_path=runtime_path,
            candidate_input_path=candidate_path,
            data_path=data_path,
        )
        recipe = bounds.validate_parent_recipe(selection, runtime, manifest)
        dataset_binding = bounds.verify_dataset_manifest_inputs(manifest, data_path)
        repo_root = Path(__file__).resolve().parent
        sources_before = bounds.capture_source_bindings(repo_root)

        # Heavy imports and complete metadata/source validation begin only after
        # protected main-process limits and host headroom have been read back.
        from SpecEmbedding.utils.candidate_training import grouped_query_order, read_candidate_training_input
        from SpecEmbedding.utils.graphormer_probe import validate_complete_candidate_index

        candidate_index, input_receipt, input_fingerprint = read_candidate_training_input(
            candidate_path,
            data_path,
            recipe["candidate_settings"],
            recipe["expected_counts"],
            recipe["validation_exclusions"],
        )
        full_index_summary = validate_complete_candidate_index(candidate_index)
        candidate_binding = bounds.validate_loaded_candidate_index(
            candidate_index,
            full_index_summary,
            input_fingerprint,
            manifest,
        )
        if input_receipt != candidate_input:
            raise bounds.ShapeBoundsError("Loaded candidate-training input receipt changed during verification")
        dataset_to_raw_query_indices = grouped_query_order(candidate_index)
        dataset_to_raw_query_sha256 = bounds.validate_dataset_to_raw_query_order(
            dataset_to_raw_query_indices,
            expected_queries=recipe["expected_counts"]["train"],
            expected_sha256=input_receipt.get("dataset_to_raw_query_sha256"),
        )
        resources_after_load = _refresh_protected_resource_snapshot()

        metadata = candidate_index.metadata
        smiles_census = _validate_candidate_smiles_census(metadata, manifest)
        row_bounds = bounds.all_target_row_shape_bounds(
            metadata, negative_count=recipe["candidate_settings"]["negative_count"]
        )
        query_rows = metadata["query_target_rows"]
        query_bounds = bounds.map_row_bounds_to_queries(row_bounds, query_rows)
        dataset_query_bounds = bounds.reorder_raw_query_values_for_dataset(
            query_bounds, dataset_to_raw_query_indices
        )
        dataset_query_rows = bounds.reorder_raw_query_values_for_dataset(
            query_rows, dataset_to_raw_query_indices
        )
        max_query_index = min(
            range(len(query_bounds)), key=lambda query: (-query_bounds[query], query)
        )
        max_target_row = min(range(len(row_bounds)), key=lambda row: (-row_bounds[row], row))
        max_row_detail = bounds.target_row_shape_bound(
            metadata,
            max_target_row,
            negative_count=recipe["candidate_settings"]["negative_count"],
        )
        arbitrary_b128 = bounds.arbitrary_batch_node_upper_bound(
            query_bounds, batch_size=recipe["batch_size"]
        )

        from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler, molecular_exact_masses

        query_smiles = [metadata["target_smiles"][int(row)] for row in dataset_query_rows]
        query_masses = molecular_exact_masses(query_smiles)
        del query_smiles
        sampler = MassBlockBatchSampler(
            query_masses,
            batch_size=recipe["batch_size"],
            block_size=recipe["block_size"],
            seed=recipe["sampler_seed"],
        )
        selected_dataset_batch = bounds.largest_bound_sampler_batch(
            dataset_query_bounds,
            iter(sampler),
            expected_queries=len(dataset_query_bounds),
            batch_size=recipe["batch_size"],
        )
        selected_batch = bounds.map_sampler_batch_to_raw_queries(
            selected_dataset_batch, dataset_to_raw_query_indices
        )
        sampler_audit = sampler.last_audit
        _validate_sampler_audit(sampler_audit, recipe)
        resources_before_graphs = _refresh_protected_resource_snapshot()
        progress_resources: list[dict[str, Any]] = []

        def progress_check(graphs_processed: int) -> None:
            snapshot = _refresh_protected_resource_snapshot()
            progress_resources.append({"graphs_processed": graphs_processed, **snapshot})

        actual_graphs = bounds.actual_batch_graph_shape_summary(
            metadata,
            selected_batch["raw_query_indices"],
            _production_graph_counter,
            negative_count=recipe["candidate_settings"]["negative_count"],
            progress_check=progress_check,
        )
        if actual_graphs["logical_queries"] != recipe["batch_size"]:
            raise bounds.ShapeBoundsError("Stress batch is not the complete registered B128")
        if actual_graphs["total_graphs"] > recipe["batch_size"] * (
            recipe["candidate_settings"]["negative_count"] + 1
        ):
            raise bounds.ShapeBoundsError("Stress batch exceeded the B128 × (1 + 16) graph cap")

        sources_after = bounds.capture_source_bindings(repo_root)
        if sources_after != sources_before:
            raise bounds.ShapeBoundsError("A source file changed while the diagnostic was running")
        resources_after = _refresh_protected_resource_snapshot()
        elapsed = time.monotonic() - started

        report = {
            "schema_version": 1,
            "state": "complete_candidate_shape_resource_diagnostic",
            "scope": (
                "CPU-only resource diagnostic; no training, altered sampling, GPU, CUDA probe, "
                "formal model result, or promotion"
            ),
            "source_and_input_bindings": {
                "reviewed_prepare_manifest": prepare_manifest_receipt,
                **input_bindings,
                "dataset_files": dataset_binding,
                "candidate_index": candidate_binding,
                "source_files": sources_after,
            },
            "parent_recipe": recipe,
            "runtime_data_path_note": (
                "The actual data input is selection.data_path and prepare02.data_path. "
                "The generic runtime data.data_path is recorded for audit but is not used to resolve data."
            ),
            "candidate_smiles_length_census": smiles_census,
            "row_shape_bounds": {
                "target_rows_processed_once": len(row_bounds),
                "raw_queries_mapped": len(query_bounds),
                "queries_reusing_target_rows": len(query_bounds) - len(row_bounds),
                "target_row_bounds_sha256_le_int64": bounds.hash_integer_sequence(row_bounds),
                "query_bounds_sha256_le_int64": bounds.hash_integer_sequence(query_bounds),
                "dataset_query_bounds_sha256_le_int64": bounds.hash_integer_sequence(dataset_query_bounds),
                "dataset_to_raw_query_sha256_le_int64": dataset_to_raw_query_sha256,
                "sampler_input_order": (
                    "candidate_training.grouped_query_order(candidate_index); stable 2D-identity grouping, "
                    "verified against candidate-training input receipt"
                ),
                "maximum_target_row": {
                    "target_row": max_row_detail.target_row,
                    "target_smiles_length": max_row_detail.target_smiles_length,
                    "distinct_negative_identities": max_row_detail.distinct_negative_identities,
                    "selected_negative_group_max_lengths": list(max_row_detail.selected_negative_group_lengths),
                    "strict_node_upper_bound": max_row_detail.node_upper_bound,
                },
                "maximum_per_query": {
                    "raw_query_index": max_query_index,
                    "target_row": int(query_rows[max_query_index]),
                    "strict_node_upper_bound": query_bounds[max_query_index],
                },
                "per_query_bound_definition": (
                    "len(target SMILES) + sum of the 16 largest per-identity maximum negative SMILES lengths; "
                    "uses at most one molecule per distinct non-target 2D identity"
                ),
                "strictness_note": (
                    "SMILES length is a strict atom-count upper bound for the current no-AddHs graph parser. "
                    "Graph augmentation only removes nodes/edges or masks edge features, so it cannot raise node count."
                ),
            },
            "arbitrary_b128_node_upper_bound": arbitrary_b128,
            "registered_epoch1_sampler": {
                "audit": sampler_audit,
                "maximum_bound_batch": selected_batch,
                "selection_scope": (
                    "Highest sum of strict query node bounds among all batches in one complete registered "
                    "epoch-1 mass_blocks order; not a global actual-shape maximum"
                ),
            },
            "resource_only_stress_batch": actual_graphs,
            "cpu_protection": {
                "initial": initial_resources,
                "after_complete_index_load": resources_after_load,
                "before_graph_materialization": resources_before_graphs,
                "graph_progress_readbacks": progress_resources,
                "after_diagnostic": resources_after,
                "wall_seconds": elapsed,
                "max_wall_seconds": args.max_seconds,
                "required_owned_child_limit": 0,
                "owned_child_limit_configuration_readback": (
                    "not exposed to payload; zero direct child PIDs are verified at each resource snapshot"
                ),
                "gpu_or_cuda_api_used": False,
            },
            "limitations": [
                "The selected batch is the highest-bound batch in one registered sampler order, not the global actual maximum across all sampler epochs.",
                "The 5.7M-candidate inventory was scanned as SMILES lengths only; no global RDKit graph inventory was built.",
                "A string-length bound is for nodes. Directed-edge measurements come from graph tensors; N(N-1) is only a loose simple-graph theoretical ceiling.",
                "This diagnostic does not measure CUDA memory, optimizer activations, full validation memory, or epoch training time.",
                "The stress batch is isolated resource evidence and never enters the formal training sampler or trajectory.",
            ],
        }
        bounds.write_json_exclusive(output_dir / "result.json", report)
        bounds.update_json_owned(status_path, {
            "state": report["state"],
            "scope": report["scope"],
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "result_sha256": bounds.file_receipt(output_dir / "result.json")["sha256"],
            "output": str(output_dir),
        })
        return report
    except BaseException as error:
        if output_dir is not None and status_path is not None and status_written:
            failure = {
                "state": "failed",
                "scope": "resource diagnostic; no automatic retry",
                "stopped_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            bounds.update_json_owned(status_path, failure)
            bounds.write_json_exclusive(output_dir / "failure.json", failure)
        raise


def _run_with_deadline(max_seconds: int, function: Any) -> Any:
    if type(max_seconds) is not int or not 0 < max_seconds <= bounds.MAX_WALL_SECONDS:
        raise bounds.ShapeBoundsError(f"--max-seconds must be between 1 and {bounds.MAX_WALL_SECONDS}")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise bounds.ShapeBoundsError("Refusing to replace an existing process wall-clock timer")
    previous_handler = signal.getsignal(signal.SIGALRM)

    def on_deadline(_signum: int, _frame: Any) -> None:
        raise DiagnosticDeadlineExceeded(f"candidate shape diagnostic exceeded {max_seconds} seconds")

    signal.signal(signal.SIGALRM, on_deadline)
    timer_installed = False
    try:
        signal.setitimer(signal.ITIMER_REAL, float(max_seconds))
        timer_installed = True
        return function()
    finally:
        try:
            if timer_installed:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
        finally:
            signal.signal(signal.SIGALRM, previous_handler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-manifest", type=Path, default=DEFAULT_PREPARE_MANIFEST)
    parser.add_argument("--selection", type=Path, help="Optional exact A12 selection override; must match prepare02")
    parser.add_argument("--runtime", type=Path, help="Optional exact A12 runtime YAML override; must match prepare02")
    parser.add_argument("--candidate-input", type=Path,
                        help="Optional exact candidate input override; must match prepare02 and A12 selection")
    parser.add_argument("--data-path", type=Path,
                        help="Optional actual A12 selection.data_path override; generic runtime YAML path is ignored")
    parser.add_argument("--output", type=Path, required=True,
                        help="New, non-existing /data1 directory for this resource-only diagnostic")
    parser.add_argument("--max-seconds", type=int, default=bounds.MAX_WALL_SECONDS,
                        help=f"Internal deadline in seconds (maximum {bounds.MAX_WALL_SECONDS})")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if type(args.max_seconds) is not int or not 0 < args.max_seconds <= bounds.MAX_WALL_SECONDS:
        raise bounds.ShapeBoundsError(f"--max-seconds must be between 1 and {bounds.MAX_WALL_SECONDS}")
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        raise bounds.ShapeBoundsError("Bounded CPU diagnostic requires POSIX SIGALRM/setitimer")
    if signal.getsignal(signal.SIGALRM) is None:
        raise bounds.ShapeBoundsError("Cannot install the internal diagnostic deadline")

    # This readback occurs before importing PyTorch/RDKit or reading candidate
    # metadata. The run wrapper's watchdog and process limits remain active.
    initial_resources = _protected_resource_snapshot()
    _run_with_deadline(args.max_seconds, lambda: _run_diagnostic(args, initial_resources))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
