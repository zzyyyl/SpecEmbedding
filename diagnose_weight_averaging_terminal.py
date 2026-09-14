"""Independent terminal raw-versus-mean diagnostic for a completed A23 run.

The diagnostic never changes selection.  Without ``--execute`` it only checks
the recorded trajectory and input bindings; with it, it forwards the last at
most five raw student checkpoints on the fixed full validation index and
rechecks the already saved mean scores on CPU without another mean forward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

EXPECTED_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]
EXPECTED_COUNTS = {"train": 194119, "val": 19429, "test": 17556}
EXPECTED_ELIGIBLE = {"train": 194119, "val": 19423}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def terminal_epochs(stop_epoch: int) -> list[int]:
    if type(stop_epoch) is not int or stop_epoch < 1:
        raise ValueError("A23 terminal diagnostic requires a positive completed epoch")
    return list(range(max(1, stop_epoch - 4), stop_epoch + 1))


def top1_hit_flips(previous, current) -> int:
    import torch

    previous = torch.as_tensor(previous, dtype=torch.long).reshape(-1)
    current = torch.as_tensor(current, dtype=torch.long).reshape(-1)
    if previous.shape != current.shape:
        raise ValueError("Adjacent rank arrays have different query counts")
    previous_hits = (previous > 0) & (previous <= 1)
    current_hits = (current > 0) & (current <= 1)
    return int((previous_hits != current_hits).sum().item())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A23 fixed terminal raw-versus-mean diagnostic")
    parser.add_argument("--config", type=Path,
                        help="Source config; formal runs use the immutable runtime_params.yaml when present")
    parser.add_argument("--output", type=Path, required=True, help="Completed A23 alignment output")
    parser.add_argument("--data-path", type=Path,
                        help="Legacy data path; formal runs use the run's imported data")
    parser.add_argument("--validation-index", type=Path,
                        help="Legacy index path; formal runs use the run's imported index")
    parser.add_argument("--validation-graph-cache", type=Path)
    parser.add_argument("--diagnostic-output", type=Path, required=True)
    parser.add_argument("--device", required=True, choices=["cuda:0"])
    parser.add_argument("--execute", action="store_true", help="Perform the terminal raw-checkpoint forward")
    return parser


def _resolve(args: argparse.Namespace) -> argparse.Namespace:
    for name in ("config", "output", "data_path", "validation_index", "validation_graph_cache", "diagnostic_output"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    return args


def _alignment_output(output: Path) -> Path:
    output = output.resolve()
    candidate = output / "alignment42_topk256"
    return candidate if (candidate / "alignment_selection.json").is_file() else output


def _read_selection(output: Path) -> tuple[dict[str, Any], dict[str, Any], list[int]]:
    output = _alignment_output(output)
    selection_path = output / "alignment_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    run_root = output.parent if output.name == "alignment42_topk256" else output
    audit_path = run_root / "optimization_audit.json"
    if not audit_path.is_file():
        raise ValueError("A23 terminal diagnosis requires the completed formal optimization audit")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (audit.get("state") != "complete_weight_averaged_validation_audit"
            or audit.get("scope") != "full_v15_weight_averaged"
            or audit.get("run") != str(run_root)
            or audit.get("test_evaluated_by_this_audit") is not False):
        raise ValueError("Formal optimization audit is incomplete or outside the A23 validation scope")
    artifact_hashes = audit.get("artifact_sha256", {})
    manifest_path = run_root / "inputs_and_commands.json"
    runtime_path = run_root / "runtime_params.yaml"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bound_paths = [runtime_path, output / "alignment_selection.json"]
    source_config = manifest.get("source_config")
    if source_config:
        bound_paths.append(Path(source_config).resolve())
    for bound_path in bound_paths:
        if (not bound_path.is_file()
                or artifact_hashes.get(str(bound_path.resolve())) != sha256_file(bound_path)):
            raise ValueError(f"Formal source/selection binding is stale: {bound_path}")
    if manifest.get("runtime_config") != yaml.safe_load(runtime_path.read_text(encoding="utf-8")):
        raise ValueError("Formal runtime configuration differs from the audited source")
    fulltrain = selection.get("fulltrain_audit")
    if (not isinstance(fulltrain, dict) or fulltrain.get("formal_fulltrain") is not True
            or fulltrain.get("formal_profile") is True or fulltrain.get("simulation_subset") is not None
            or fulltrain.get("expected_epoch_counts") != EXPECTED_ELIGIBLE):
        raise ValueError("Output is not an A23 original full-training run")
    stage = selection.get("stages", {}).get("stage2")
    averaging = stage.get("weight_averaging") if isinstance(stage, dict) else None
    if (not isinstance(averaging, dict) or averaging.get("enabled") is not True
            or averaging.get("stage") != "stage2" or averaging.get("window_size") != 5):
        raise ValueError("Output is not an enabled A23 fixed-window run")
    if (stage.get("metric_for_best") != "validation_top1_then_mrr"
            or stage.get("configured_epochs") != 100 or stage.get("patience") != 5):
        raise ValueError("A23 terminal diagnostic found a changed checkpoint-selection rule")
    stop_epoch = stage.get("stop_epoch")
    history = stage.get("retrieval_history")
    if not isinstance(history, list) or [row.get("epoch") for row in history] != list(range(1, stop_epoch + 1)):
        raise ValueError("A23 retrieval history is incomplete or has an orphan epoch")
    initialization = json.loads((output / "initialization_receipt.json").read_text(encoding="utf-8"))
    required = {
        "state": "complete_random_initialization_audit", "protocol": "full_v15",
        "formal_fulltrain": True, "formal_profile": False, "simulation_profile": None,
        "parent_checkpoint": None, "parent_selection": None, "inherited_weights": False,
        "pretrained_spec": None, "loaded_checkpoint_paths": [], "initialization_sources": [],
    }
    if any(initialization.get(key) != value for key, value in required.items()):
        raise ValueError("Initialization receipt does not prove a fresh full-protocol start")
    if (initialization.get("seed") != 42 or initialization.get("model_config") != selection.get("model_config")
            or not isinstance(initialization.get("state_dict_sha256"), str)
            or len(initialization["state_dict_sha256"]) != 64
            or not isinstance(initialization.get("state_tensor_sha256"), str)
            or len(initialization["state_tensor_sha256"]) != 64):
        raise ValueError("A23 initialization receipt has incomplete canonical state provenance")
    bound = selection.get("initialization", {})
    init_path = (output / "initialization_receipt.json").resolve()
    if (bound.get("path") != str(init_path) or bound.get("sha256") != sha256_file(init_path)
            or bound.get("state_dict_sha256") != initialization["state_dict_sha256"]
            or bound.get("state_tensor_sha256") != initialization["state_tensor_sha256"]):
        raise ValueError("A23 selection does not bind its initialization receipt")
    return selection, stage, terminal_epochs(stop_epoch)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _check_artifact_binding(payload: dict[str, Any], expected_index: dict[str, Any], canonical_index: dict[str, Any],
                            expected_queries: int, state_sha: str, kind: str, epoch: int, artifact_name: str) -> None:
    from SpecEmbedding.utils.retrieval_validation import tensor_sha256

    binding = payload.get("model_state_binding", {})
    if (binding.get("state_tensor_sha256") != state_sha or binding.get("checkpoint_kind") != kind
            or binding.get("epoch") != epoch or binding.get("artifact") != artifact_name):
        raise ValueError(f"{kind} validation model binding mismatch at epoch {epoch}")
    if payload.get("validation_index_binding") != expected_index:
        raise ValueError(f"Validation index binding mismatch at epoch {epoch}")
    metrics = payload.get("metrics", {})
    ranks, scores, raw_queries = payload.get("ranks"), payload.get("scores"), payload.get("raw_query_indices")
    retrieval = payload.get("retrieval_binding", {})
    if (metrics.get("queries") != expected_queries or len(ranks) != expected_queries
            or retrieval.get("queries") != expected_queries
            or retrieval.get("raw_query_indices_sha256") != tensor_sha256(raw_queries)
            or retrieval.get("raw_query_indices_sha256") != tensor_sha256(canonical_index["raw_query_indices"])
            or retrieval.get("candidate_indices_sha256") != tensor_sha256(canonical_index["candidate_indices"])
            or retrieval.get("positive_mask_sha256") != tensor_sha256(canonical_index["positive_mask"])
            or retrieval.get("scores_sha256") != tensor_sha256(scores)
            or retrieval.get("ranks_sha256") != tensor_sha256(ranks)):
        raise ValueError(f"Validation query/score binding mismatch at epoch {epoch}")


def _audit_saved_scores(payload: dict[str, Any], index: dict[str, Any]) -> dict[str, Any]:
    """Recompute ranks/metrics on CPU from an already saved score matrix."""

    import torch

    from SpecEmbedding.utils.retrieval_validation import retrieval_metrics

    metrics, ranks = retrieval_metrics(
        payload["scores"], index["positive_mask"], index["candidate_indices"] >= 0,
    )
    if not torch.equal(ranks, payload["ranks"]):
        raise ValueError("Saved validation ranks disagree with the CPU score replay")
    for key, value in metrics.items():
        if not math.isclose(value, payload["metrics"][key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Saved validation metric disagrees with CPU score replay: {key}")
    return metrics


def _relative_artifact_path(value: Any, field: str, *, basename: bool = False) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing terminal diagnostic {field}")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"Terminal diagnostic {field} must be a relative artifact path")
    if basename and path.name != value:
        raise ValueError(f"Terminal diagnostic {field} must be a file name")
    return path


def _load_terminal_weight_records(output: Path, epochs: list[int], history: dict[int, dict[str, Any]],
                                  state_audit: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Load producer receipts for fields omitted from the compact audit report.

    ``audit_weight_averaging`` validates each receipt but deliberately returns a
    compact record.  The terminal consumer needs the source and artifact fields
    from the original ``epochNNN.json`` receipt, so resolve and validate that
    contract before any optional model construction or GPU work.
    """

    audit_records = state_audit.get("records")
    if not isinstance(audit_records, list):
        raise ValueError("Weight-averaging audit has no compact records")
    weight_root = output / "weight_averaging" / "stage2"
    records: dict[int, dict[str, Any]] = {}
    expected_receipt_keys = {
        "schema_version", "policy", "stage", "epoch", "window_size", "source_epochs",
        "source_student_state_sha256", "source_student_artifact_sha256", "student_artifact",
        "student_artifact_sha256", "student_state_tensor_sha256", "mean_artifact", "mean_artifact_sha256",
        "mean_state_tensor_sha256", "parameter_names", "receipt_sha256", "accumulation_dtype",
    }
    for epoch in epochs:
        audit_index = epoch - 1
        if audit_index >= len(audit_records) or not isinstance(audit_records[audit_index], dict):
            raise ValueError(f"Weight-averaging audit has no record for terminal epoch {epoch}")
        audit_record = audit_records[audit_index]
        receipt_path = weight_root / f"epoch{epoch:03d}.json"
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ValueError(f"Missing weight-averaging receipt at epoch {epoch}") from error
        if not isinstance(receipt, dict) or set(receipt) != expected_receipt_keys:
            raise ValueError(f"Invalid terminal weight-averaging receipt schema at epoch {epoch}")
        if (receipt.get("epoch") != epoch or audit_record.get("epoch") != epoch
                or audit_record.get("mean_state_tensor_sha256") != receipt["mean_state_tensor_sha256"]
                or audit_record.get("source_epochs") != receipt["source_epochs"]):
            raise ValueError(f"Terminal weight-averaging receipt/audit binding mismatch at epoch {epoch}")
        source_hashes = receipt["source_student_state_sha256"]
        source_epochs = receipt["source_epochs"]
        if (not isinstance(source_hashes, list) or not source_hashes
                or not isinstance(source_epochs, list) or not source_epochs
                or source_epochs[-1] != epoch
                or source_hashes[-1] != receipt["student_state_tensor_sha256"]):
            raise ValueError(f"Invalid terminal student source binding at epoch {epoch}")
        student_name = _relative_artifact_path(receipt["student_artifact"], "student_artifact", basename=True)
        mean_name = _relative_artifact_path(receipt["mean_artifact"], "mean_artifact", basename=True)
        if not (weight_root / student_name).is_file() or not (weight_root / mean_name).is_file():
            raise ValueError(f"Missing terminal weight-averaging artifact at epoch {epoch}")

        history_record = history.get(epoch)
        if not isinstance(history_record, dict):
            raise ValueError(f"Missing retrieval history record at epoch {epoch}")
        mean_validation_name = _relative_artifact_path(
            history_record.get("mean_validation_artifact"), "mean_validation_artifact"
        )
        validation_name = _relative_artifact_path(history_record.get("validation_artifact"), "validation_artifact")
        if mean_validation_name != validation_name:
            raise ValueError(f"Mean/raw validation artifact binding differs at epoch {epoch}")
        if not (output / mean_validation_name).is_file():
            raise ValueError(f"Missing mean validation artifact at epoch {epoch}")
        records[epoch] = receipt
    return records


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    if args.diagnostic_output.exists():
        raise FileExistsError(f"Diagnostic output must be new: {args.diagnostic_output}")
    selection, stage, epochs = _read_selection(args.output)
    output = _alignment_output(args.output)
    run_root = output.parent if output.name == "alignment42_topk256" else output
    from SpecEmbedding.utils.weight_averaging import (
        audit_weight_averaging,
        parameter_names_sha256,
        state_tensor_sha256,
    )

    initialization = json.loads((output / "initialization_receipt.json").read_text(encoding="utf-8"))
    parameter_names = initialization.get("parameter_names")
    if (not isinstance(parameter_names, list) or not parameter_names
            or initialization.get("parameter_names_sha256") != parameter_names_sha256(parameter_names)):
        raise ValueError("A23 initialization receipt has no trusted model parameter-name binding")
    state_audit = audit_weight_averaging(
        output / "weight_averaging" / "stage2", expected_epochs=stage["stop_epoch"],
        expected_parameter_names=parameter_names,
    )
    history = {record["epoch"]: record for record in stage["retrieval_history"]}
    weight_records = _load_terminal_weight_records(output, epochs, history, state_audit)
    expected_index = selection.get("validation_index")
    if not isinstance(expected_index, dict):
        raise ValueError("Selection has no validation-index binding")
    if not args.execute:
        return {"schema_version": 1, "policy": "fixed_terminal_last_at_most_five_completed_epochs",
                "selection_used": False, "window_scanned": False, "epochs": epochs,
                "queries": EXPECTED_ELIGIBLE["val"], "state_audit": state_audit,
                "selection_sha256": sha256_file(output / "alignment_selection.json")}

    runtime_config_path = run_root / "runtime_params.yaml"
    config_path = runtime_config_path if runtime_config_path.is_file() else args.config
    if config_path is None:
        raise ValueError("Terminal execution needs runtime_params.yaml or --config")
    formal_audit = json.loads((run_root / "optimization_audit.json").read_text(encoding="utf-8"))
    artifact_hashes = formal_audit.get("artifact_sha256", {})
    for bound_path in (runtime_config_path, output / "alignment_selection.json"):
        if bound_path.is_file() and artifact_hashes.get(str(bound_path)) != sha256_file(bound_path):
            raise ValueError(f"Terminal source/selection binding is stale: {bound_path}")
    os.environ["SPECEMBEDDING_CONFIG"] = str(config_path)
    os.environ["SPECEMBEDDING_REQUIRE_CUDA"] = "1"
    import numpy as np
    import torch

    from SpecEmbedding.config import config
    from SpecEmbedding.utils.formal_alignment import build_formal_alignment
    from SpecEmbedding.utils.retrieval_validation import (
        AlignmentRetrievalValidator,
        load_validation_graph_cache,
        load_validation_index,
    )

    if config.model.to_dict() != selection["model_config"]:
        raise ValueError("A23 config model differs from the completed selection model")
    if config.fulltrain.expected_counts.to_dict() != EXPECTED_COUNTS:
        raise ValueError("A23 diagnostic expected fulltrain counts differ from the pinned protocol")
    if list(config.fulltrain.exclude_val_query_indices) != EXPECTED_EXCLUSIONS:
        raise ValueError("A23 diagnostic exclusions differ from the pinned protocol")
    index_path = (run_root / "validation" / "mass_val_topk256.pt"
                  if (run_root / "validation" / "mass_val_topk256.pt").is_file()
                  else args.validation_index)
    data_path = (run_root / "data" / "MassSpecGym"
                 if (run_root / "data" / "MassSpecGym").is_dir() else args.data_path)
    if index_path is None or data_path is None:
        raise ValueError("Terminal execution needs the formal run data/index or explicit legacy paths")
    expected_index = selection.get("validation_index")
    if (not isinstance(expected_index, dict) or expected_index.get("path") != str(index_path.resolve())
            or expected_index.get("sha256") != sha256_file(index_path)):
        raise ValueError("Terminal diagnostic index is not the selected formal run index")
    index = load_validation_index(index_path, data_path, EXPECTED_COUNTS, EXPECTED_EXCLUSIONS,
                                  config.data.tokenizer.to_dict())
    graph_cache = None
    graph_path = args.validation_graph_cache
    if graph_path is None and isinstance(selection.get("validation_graph_cache"), dict):
        directory = selection["validation_graph_cache"].get("directory")
        graph_path = Path(directory) if directory else None
    if graph_path is not None:
        graph_cache, graph_receipt = load_validation_graph_cache(index_path, index, graph_path)
        if graph_receipt != selection.get("validation_graph_cache"):
            raise ValueError("Terminal graph-cache binding differs from the selected formal run")
    expected_queries = EXPECTED_ELIGIBLE["val"]
    model = build_formal_alignment(selection["model_config"]).to(args.device).eval()
    args.diagnostic_output.mkdir(parents=True)
    validator = AlignmentRetrievalValidator(
        index, config.retrieval_validation, args.diagnostic_output / "raw_validation", graph_cache=graph_cache,
        index_binding=expected_index,
    )
    raw_ranks, mean_ranks, rows = [], [], []
    for epoch in epochs:
        record = history[epoch]
        weight_record = weight_records[epoch]
        weight_root = output / "weight_averaging" / "stage2"
        student_path = weight_root / weight_record["student_artifact"]
        student_payload = torch.load(student_path, map_location="cpu", weights_only=False)
        student_state = student_payload["state_dict"]
        student_sha = state_tensor_sha256(student_state)
        if (student_sha != weight_record["source_student_state_sha256"][-1]
                or student_sha != weight_record["student_state_tensor_sha256"]):
            raise ValueError(f"Terminal student state binding mismatch at epoch {epoch}")
        model.load_state_dict(student_state, strict=True)
        raw_artifact_name = f"raw_validation/raw_terminal_epoch{epoch:03d}.pt"
        validator.bind_model_state(student_sha, checkpoint_kind="student", epoch=epoch, artifact=raw_artifact_name)
        validator(model, torch.device(args.device), epoch, "raw_terminal")
        raw_path = args.diagnostic_output / raw_artifact_name
        raw_payload = torch.load(raw_path, map_location="cpu", weights_only=False)
        _check_artifact_binding(raw_payload, expected_index, index, expected_queries, student_sha, "student", epoch,
                                raw_artifact_name)
        raw_metrics = _audit_saved_scores(raw_payload, index)
        mean_name = record.get("mean_validation_artifact")
        if not isinstance(mean_name, str):
            raise ValueError(f"Missing mean validation artifact at epoch {epoch}")
        mean_path = output / mean_name
        mean_payload = torch.load(mean_path, map_location="cpu", weights_only=False)
        mean_sha = weight_record["mean_state_tensor_sha256"]
        _check_artifact_binding(mean_payload, expected_index, index, expected_queries, mean_sha, "fixed_window_mean", epoch,
                                mean_name)
        mean_model_name = weight_record["mean_artifact"]
        mean_model_path = weight_root / mean_model_name
        mean_model_payload = torch.load(mean_model_path, map_location="cpu", weights_only=False)
        if (mean_model_payload.get("kind") != "mean"
                or mean_model_payload.get("state_tensor_sha256") != mean_sha
                or state_tensor_sha256(mean_model_payload.get("state_dict", {})) != mean_sha):
            raise ValueError(f"Terminal mean model state binding mismatch at epoch {epoch}")
        model.load_state_dict(mean_model_payload["state_dict"], strict=True)
        mean_metrics = _audit_saved_scores(mean_payload, index)
        raw_rank = raw_payload["ranks"].to(dtype=torch.long)
        mean_rank = mean_payload["ranks"].to(dtype=torch.long)
        if raw_rank.shape != mean_rank.shape or len(raw_rank) != expected_queries:
            raise ValueError(f"Terminal rank shape mismatch at epoch {epoch}")
        raw_ranks.append(raw_rank.numpy())
        mean_ranks.append(mean_rank.numpy())
        rows.append({"epoch": epoch, "student_state_tensor_sha256": student_sha,
                     "mean_state_tensor_sha256": mean_sha, "mean_validation_artifact": str(mean_path),
                     "mean_validation_sha256": sha256_file(mean_path), "raw_metrics": raw_metrics,
                     "mean_metrics": mean_metrics,
                     "raw_vs_mean_top1_hit_flips": int((((raw_rank > 0) & (raw_rank <= 1))
                                                         != ((mean_rank > 0) & (mean_rank <= 1))).sum().item())})
    raw_array, mean_array = np.stack(raw_ranks), np.stack(mean_ranks)
    np.savez_compressed(args.diagnostic_output / "terminal_rank_comparison.npz", epochs=np.asarray(epochs),
                        raw_ranks=raw_array, mean_ranks=mean_array)
    adjacent = [{"from_epoch": epochs[i - 1], "to_epoch": epochs[i],
                 "raw_top1_hit_flips": top1_hit_flips(raw_array[i - 1], raw_array[i]),
                 "mean_top1_hit_flips": top1_hit_flips(mean_array[i - 1], mean_array[i])}
                for i in range(1, len(epochs))]
    return {"schema_version": 1, "policy": "fixed_terminal_last_at_most_five_completed_epochs",
            "selection_used": False, "window_scanned": False, "epochs": epochs,
            "queries": expected_queries, "rows": rows, "adjacent_epoch_top1_hit_flips": adjacent,
            "rank_comparison": "terminal_rank_comparison.npz", "state_audit": state_audit}


def main(argv: list[str] | None = None) -> int:
    args = _resolve(_parser().parse_args(argv))
    try:
        summary = run_diagnostic(args)
        args.diagnostic_output.mkdir(parents=True, exist_ok=True)
        _write_json(args.diagnostic_output / "summary.json", summary)
        print(json.dumps({"state": "complete", "summary": summary}, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        print(f"A23 terminal diagnostic failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
