"""Nonformal, full-phase RAM/VRAM measurement for the A33 Graphormer recipe.

This module is intentionally import-light.  The CLI binds CUDA visibility and
holds the shared per-GPU claim before importing the model/data stack or
initializing CUDA.  The public helpers below also support bounded synthetic
tests; synthetic mode is never available from the CLI.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

PHASE_SCHEMA_VERSION = "a33-graphormer-phase-probe-v1"
CHECKPOINT_AB_SCHEMA_VERSION = "a33-graphormer-checkpoint-ab-v1"
FULL_PHASE_COMPLETE_STATE = "complete_graphormer_full_phase_resource_measurement_nonformal"
CHECKPOINT_AB_COMPLETE_STATE = "complete_graphormer_checkpoint_ab_train_only_resource_measurement_nonformal"
FORMAL_TRAIN_QUERIES = 194_119
FORMAL_VALIDATION_QUERIES = 19_423
FORMAL_VALIDATION_MOLECULES = 827_600
FORMAL_TRAIN_BATCH_SIZE = 128
FORMAL_NEGATIVE_COUNT = 16
FORMAL_TRAIN_STEPS = 1_517
FORMAL_VALIDATION_STEPS = 152
FORMAL_MOLECULE_ENCODING_STEPS = 1_617
FORMAL_CASES = ("canonical", "tail350", "tail391")
POSITIVE_NEGATIVE_RAW_CACHE_BUDGET_BYTES = 1 << 30
TRAIN_CACHE_GRAPH_COUNT = 5_711_753
TRAIN_CACHE_MAX_NODES = 391
TRAIN_CACHE_MAX_EDGES = 420
TRAIN_CACHE_MAX_RAW_TENSOR_BYTES = 35_576
TRAIN_CACHE_RELATIVE = "graph_cache/massspecgym_v15_train_candidates_20260912_topk256"
GPU_CLAIM_ROOT = Path("/data1/zyl/SpecEmbedding/audits/gpu_claims")
GPU_INDEX = 0
GPU_MIN_FREE_MIB = 20_000
GPU_MAX_UTILIZATION = 100
GPU_POLL_SECONDS = 30
GPU_HOLD_SECONDS = 120


class PhaseProbeError(RuntimeError):
    """Raised when a phase binding, lifecycle check, or resource guard fails."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PhaseProbeError(message)


def _sha256_file(path: str | Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_receipt(path: str | Path) -> dict[str, Any]:
    value = Path(path).expanduser().resolve()
    stat = value.stat()
    _require(value.is_file(), f"Expected a regular input file: {value}")
    return {"path": str(value), "bytes": stat.st_size, "sha256": _sha256_file(value)}


def _stat_receipt(path: str | Path) -> dict[str, Any]:
    value = Path(path).expanduser().resolve()
    stat = value.stat()
    _require(value.is_file(), f"Expected a regular input file: {value}")
    return {
        "path": str(value), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino, "device": stat.st_dev,
    }


def _read_json(path: str | Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PhaseProbeError(f"Cannot read {label}: {path}: {error}") from error
    _require(isinstance(value, dict), f"{label} must be a JSON object")
    return value


def _receipt_matches(value: Any, actual: Mapping[str, Any], label: str) -> None:
    _require(isinstance(value, Mapping), f"Missing receipt for {label}")
    _require(value.get("path") == actual.get("path") and value.get("sha256") == actual.get("sha256"),
             f"{label} path or SHA-256 differs from its bound receipt")
    if "bytes" in value:
        _require(value["bytes"] == actual.get("bytes"), f"{label} byte count differs from its receipt")


def validate_cache_bounds_receipt(
    receipt_path: str | Path,
    *,
    expected_cache_directory: str | Path,
    allow_synthetic_for_tests: bool = False,
) -> dict[str, Any]:
    """Validate the independently generated, stdlib-only train-cache bounds receipt."""

    receipt_file = Path(receipt_path).expanduser().resolve()
    receipt = _read_json(receipt_file, "train graph-cache bounds receipt")
    _require(receipt.get("state") == "complete_train_graph_cache_bounds",
             "Train graph-cache bounds scan is incomplete")
    _require(receipt.get("formal_result") is False, "Graph-cache bounds must remain nonformal")
    if receipt.get("synthetic_only") is True:
        _require(allow_synthetic_for_tests, "Synthetic cache bounds cannot authorize a real-data phase")
    else:
        _require(receipt.get("synthetic_only") is False,
                 "Graph-cache bounds receipt must explicitly bind real inputs")
    cache_directory = Path(str(receipt.get("cache_directory", ""))).expanduser().resolve()
    expected = Path(expected_cache_directory).expanduser().resolve()
    _require(cache_directory == expected, "Bounds receipt is for a different train graph cache")
    _require(type(receipt.get("graph_count")) is int and receipt["graph_count"] > 0,
             "Bounds receipt has an invalid graph count")
    if not allow_synthetic_for_tests:
        _require(receipt["graph_count"] == TRAIN_CACHE_GRAPH_COUNT,
                 "Bounds receipt does not cover the complete registered 5,711,753-graph train cache")
    for key in ("manifest_sha256", "audit_sha256", "node_ptr_sha256", "edge_ptr_sha256"):
        digest = receipt.get(key)
        _require(isinstance(digest, str) and len(digest) == 64
                 and not (set(digest) - set("0123456789abcdef")),
                 f"Bounds receipt has an invalid {key}")
    for key in ("max_nodes", "max_edges", "max_raw_tensor_bytes", "raw_tensor_cache_20000_bytes"):
        _require(type(receipt.get(key)) is int and receipt[key] > 0,
                 f"Bounds receipt has an invalid {key}")
    raw_upper_bound = 48 * receipt["max_nodes"] + 40 * receipt["max_edges"] + 8
    _require(receipt["max_raw_tensor_bytes"] <= raw_upper_bound,
             "Per-graph raw tensor bound exceeds the conservative independent maxima")
    if not allow_synthetic_for_tests:
        _require(receipt.get("raw_tensor_payload_formula")
                 == "48 * N + 40 * E + 8; maximum evaluated per graph"
                 and receipt["max_nodes"] == TRAIN_CACHE_MAX_NODES
                 and receipt["max_edges"] == TRAIN_CACHE_MAX_EDGES
                 and receipt["max_raw_tensor_bytes"] == TRAIN_CACHE_MAX_RAW_TENSOR_BYTES,
                 "Bounds receipt differs from the reviewed complete-cache N/E/payload extrema")
    _require(receipt["raw_tensor_cache_20000_bytes"]
             == 20_000 * receipt["max_raw_tensor_bytes"],
             "20,000-entry raw graph tensor bound is inconsistent")
    input_receipts = receipt.get("input_file_receipts")
    _require(isinstance(input_receipts, Mapping), "Bounds receipt lacks input-file receipts")
    for name in ("manifest.json", "audit.json", "node_ptr.bin", "edge_ptr.bin"):
        item = input_receipts.get(name)
        _require(isinstance(item, Mapping), f"Bounds receipt lacks {name} input binding")
        if name in {"manifest.json", "audit.json", "node_ptr.bin", "edge_ptr.bin"}:
            _require(item.get("sha256_source") is not None or item.get("observed_sha256") is not None,
                     f"Bounds receipt lacks SHA provenance for {name}")
    return {"receipt": receipt, "receipt_file": _file_receipt(receipt_file)}


def _verify_bounds_source_files(bounds: Mapping[str, Any]) -> dict[str, Any]:
    """Recheck small receipts and ptr inputs; never open graph x/edge payloads."""

    receipt = bounds["receipt"]
    root = Path(receipt["cache_directory"]).resolve()
    manifest_path = root / "manifest.json"
    audit_path = root / "audit.json"
    _require(_sha256_file(manifest_path) == receipt["manifest_sha256"],
             "Train graph-cache manifest differs from the bounds scan")
    _require(_sha256_file(audit_path) == receipt["audit_sha256"],
             "Train graph-cache audit differs from the bounds scan")
    ptr_records = {}
    for name, digest_key in (("node_ptr.bin", "node_ptr_sha256"), ("edge_ptr.bin", "edge_ptr_sha256")):
        path = root / name
        _require(_sha256_file(path) == receipt[digest_key], f"Train graph-cache {name} differs from bounds scan")
        ptr_records[name] = _file_receipt(path)
    manifest = _read_json(manifest_path, "train graph-cache manifest")
    audit = _read_json(audit_path, "train graph-cache audit")
    _require(audit.get("state") == "complete_full_graph_tensor_audit"
             and audit.get("manifest_sha256") == receipt["manifest_sha256"]
             and audit.get("audited_molecules") == TRAIN_CACHE_GRAPH_COUNT,
             "Train graph-cache audit does not match the complete bounds scan")
    _require(manifest.get("state") == "built_pending_full_audit"
             and manifest.get("provenance", {}).get("molecules") == TRAIN_CACHE_GRAPH_COUNT,
             "Train graph-cache manifest has a different graph count")
    file_entries = manifest.get("files")
    _require(isinstance(file_entries, Mapping), "Train graph-cache manifest lacks file entries")
    for name in ("x", "edge_index", "edge_attr", "graph_size_features"):
        entry = file_entries.get(name)
        path = root / f"{name}.bin"
        _require(isinstance(entry, Mapping) and path.is_file()
                 and path.stat().st_size == entry.get("bytes"),
                 f"Train graph-cache payload stat changed for {name}; payload was not opened")
    return {"manifest": _file_receipt(manifest_path), "audit": _file_receipt(audit_path),
            "ptr_files": ptr_records, "payload_stat_only": True}


def _phase_source_receipts(source_root: str | Path, expected_commit: str) -> dict[str, Any]:
    root = Path(source_root).expanduser().resolve()
    _require(isinstance(expected_commit, str) and len(expected_commit) == 40
             and not (set(expected_commit) - set("0123456789abcdef")),
             "Phase source commit must be a lowercase full git SHA")
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True,
            text=True, timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise PhaseProbeError(f"Cannot verify fixed phase source checkout: {error}") from error
    _require(commit == expected_commit, "Phase source HEAD differs from the expected fixed commit")
    _require(not status, "Phase source worktree is not clean")
    _require(Path(__file__).resolve().is_relative_to(root),
             "Imported phase module is outside the expected fixed source worktree")
    relative_files = (
        "SpecEmbedding/utils/graphormer_phase_probe.py",
        "SpecEmbedding/utils/graphormer_recovery_probe.py",
        "probe_graphormer_phases.py",
    )
    files = {}
    for relative in relative_files:
        path = root / relative
        _require(path.is_file(), f"Fixed phase source file is missing: {relative}")
        files[relative] = _file_receipt(path)
    return {"repository": str(root), "git_commit": commit, "clean": True, "files": files}


def _runtime_snapshot(label: str, device: Any) -> dict[str, Any]:
    from SpecEmbedding.utils.graphormer_recovery_probe import memory_snapshot

    result = dict(memory_snapshot(label))
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        result["cuda"] = {
            "device": str(device),
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    else:
        result["cuda"] = {"initialized": bool(torch.cuda.is_initialized())}
    return result


def _all_tensors(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from _all_tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _all_tensors(child)
    else:
        keys = getattr(value, "keys", None)
        if callable(keys):
            for key in keys():
                try:
                    yield from _all_tensors(value[key])
                except (KeyError, TypeError):
                    continue


def _batch_summary(batch: Any) -> dict[str, Any]:
    tensors = list(_all_tensors(batch))
    shapes = sorted({tuple(int(size) for size in tensor.shape) for tensor in tensors})
    return {
        "queries": int(batch.anchor[0].shape[0]),
        "negative_graphs": int(batch.negative_ptr[-1]),
        "negative_counts": [int(value) for value in (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()],
        "raw_query_indices_sha256": hashlib.sha256(
            batch.raw_query_indices.detach().cpu().contiguous().numpy().astype("<i8").tobytes()
        ).hexdigest(),
        "tensor_count": len(tensors),
        "unique_tensor_shapes": [list(value) for value in shapes],
        "input_tensor_bytes": sum(int(t.numel()) * int(t.element_size()) for t in tensors),
    }


def _checkpoint_ab_chunk_plan(batch: Any, settings: Any) -> dict[str, Any]:
    from SpecEmbedding.utils.graphormer_execution import plan_graph_batch_chunks

    result: dict[str, Any] = {}
    for name, graph_batch in (("positive", batch.anchor[3]), ("negative", batch.negative_graphs)):
        _require(graph_batch is not None, f"Checkpoint A/B requires a {name} Graphormer batch")
        counts = (graph_batch.ptr[1:] - graph_batch.ptr[:-1]).detach().cpu().tolist()
        spans = plan_graph_batch_chunks(graph_batch, settings)
        chunks = [{
            "graphs": stop - start,
            "max_nodes_with_graph_token": max(counts[start:stop]) + 1,
            "padded_attention_pairs": (stop - start) * (max(counts[start:stop]) + 1) ** 2,
        } for start, stop in spans]
        result[name] = {
            "graphs": len(counts),
            "chunks": chunks,
            "padded_attention_pairs_total": sum(item["padded_attention_pairs"] for item in chunks),
        }
    return result


def _initialize_candidate_step_audit(trainer: Any) -> None:
    import hashlib

    import torch

    size = len(trainer.train_loader.dataset)
    trainer._candidate_seen = torch.zeros(size, dtype=torch.long)
    trainer._candidate_counts = torch.zeros(size, dtype=torch.long)
    trainer._candidate_sample_hash = hashlib.sha256()
    trainer._candidate_loss_sum = 0.0
    trainer._candidate_query_order = []
    trainer._candidate_batch_sizes = []
    trainer._adduct_order_hash = hashlib.sha256()
    trainer._condition_order_hash = hashlib.sha256()
    trainer._partition_order_hash = hashlib.sha256()
    trainer._distillation_loss_sum = 0.0
    trainer._active_stage_name = "a33_resource_only_phase_probe"
    trainer._active_epoch = 0


def _state_hash(state: Mapping[str, Any]) -> str:
    from SpecEmbedding.utils.weight_averaging import state_tensor_sha256

    return state_tensor_sha256(state)


def _run_one_production_step(trainer: Any, optimizer: Any, batch: Any, device: Any) -> dict[str, Any]:
    import torch

    model = trainer.model
    model.train()
    before_hash = _state_hash(model.state_dict())
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss, query_count = trainer.training_batch_loss(batch)
    _require(int(query_count) == int(batch.anchor[0].shape[0]),
             "Candidate production loss reported a different query count")
    _require(bool(torch.isfinite(loss).all()), "Candidate production loss is non-finite")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    trainer.after_backward(gradient_norm)
    finite_gradient_count = 0
    gradient_count = 0
    for parameter in model.parameters():
        if parameter.grad is not None:
            gradient_count += 1
            if bool(torch.isfinite(parameter.grad).all()):
                finite_gradient_count += 1
    _require(gradient_count > 0 and finite_gradient_count == gradient_count,
             "Candidate production step has missing or non-finite gradients")
    optimizer.step()
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    after_hash = _state_hash(model.state_dict())
    _require(before_hash != after_hash, "AdamW step did not update model parameters")
    return {
        "queries": int(query_count),
        "negative_graphs": int(batch.negative_ptr[-1]),
        "loss_finite": True,
        "resource_only_loss": float(loss.detach().cpu()),
        "gradient_tensors": gradient_count,
        "finite_gradient_tensors": finite_gradient_count,
        "gradient_norm_before_clip": float(torch.as_tensor(gradient_norm).detach().cpu()),
        "gradient_clip_max_norm": 1.0,
        "parameters_updated": True,
        "state_before_sha256": before_hash,
        "state_after_sha256": after_hash,
        "step_seconds": elapsed,
    }


class _CountingLoader:
    def __init__(self, loader: Any):
        self.loader = loader
        self.dataset = loader.dataset
        self.num_workers = loader.num_workers
        self.count = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.count = 0
        for batch in self.loader:
            self.count += len(batch[0])
            yield batch


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _replace_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def run_phase_lifecycle(
    *,
    context: Mapping[str, Any],
    model_config: Mapping[str, Any],
    train_settings: Mapping[str, Any],
    val_loader: Any,
    retrieval_validator: Any,
    validation_index_binding: Mapping[str, Any],
    validation_graph_binding: Mapping[str, Any],
    output_root: str | Path,
    device: Any,
    expected_train_queries: int,
    expected_val_queries: int,
    expected_validation_molecules: int,
    case_selector: Callable[[Mapping[str, Any], str], tuple[Mapping[str, Any], int]] | None = None,
    batch_loader: Callable[[Any, list[int], int], Any] | None = None,
    allow_synthetic_for_tests: bool = False,
) -> dict[str, Any]:
    """Run three production candidate steps, complete val/retrieval, and strict reload.

    Synthetic tests supply a real CandidateAlignDataset/model/validator with
    tiny dimensions and set ``allow_synthetic_for_tests`` explicitly.  The
    formal CLI never exposes that switch.
    """

    import torch
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
    from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
    from SpecEmbedding.utils.formal_alignment import build_formal_alignment
    from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler

    root = Path(output_root).expanduser().resolve()
    _require(root.is_dir(), "Phase lifecycle output root must already be exclusively claimed")
    _require(type(expected_train_queries) is int and expected_train_queries > 0,
             "Expected train-query denominator must be positive")
    _require(type(expected_val_queries) is int and expected_val_queries > 0,
             "Expected validation-query denominator must be positive")
    _require(type(expected_validation_molecules) is int and expected_validation_molecules > 0,
             "Expected validation molecule denominator must be positive")
    _require(len(context["candidate_dataset"]) == expected_train_queries,
             "Candidate dataset does not preserve the complete train-query denominator")
    audit_counts = context.get("fulltrain_audit", {}).get("expected_epoch_counts")
    if not allow_synthetic_for_tests:
        _require(expected_train_queries == FORMAL_TRAIN_QUERIES
                 and expected_val_queries == FORMAL_VALIDATION_QUERIES
                 and expected_validation_molecules == FORMAL_VALIDATION_MOLECULES,
                 "Formal phase must use the complete registered train/validation denominators")
        _require(audit_counts == {"train": FORMAL_TRAIN_QUERIES, "val": FORMAL_VALIDATION_QUERIES},
                 "Full-train tokenization audit differs from the registered 194119/19423 denominators")
    _require(len(val_loader.dataset) == expected_val_queries,
             "Contrastive validation dataset differs from its complete expected denominator")
    _require(int(len(retrieval_validator.index["mol_smiles"])) == expected_validation_molecules
             and int(len(retrieval_validator.index["sequences"])) == expected_val_queries,
             "Retrieval validator index differs from the bound full validation denominators")
    _require(getattr(val_loader, "num_workers", 0) == 0,
             "Contrastive validation must use the registered workerless loader")

    candidate_dataset = context["candidate_dataset"]
    candidate_dataset.set_epoch(1)
    sampler = MassBlockBatchSampler(
        context["masses"], batch_size=int(train_settings["batch_size"]),
        block_size=int(train_settings["mass_block_size"]), seed=42,
    )
    train_loader = DataLoader(
        candidate_dataset, batch_sampler=sampler, num_workers=0,
        collate_fn=candidate_align_collate_fn,
    )
    _require(train_loader.num_workers == 0 and not train_loader.drop_last,
             "Training measurement loader differs from the workerless full-data recipe")
    model = build_formal_alignment(dict(model_config)).to(device)
    construction_config = model.construction_config()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_settings["lr"]),
        weight_decay=float(train_settings["weight_decay"]),
    )
    counting_val_loader = _CountingLoader(val_loader)
    trainer = CandidateTrainerAlign(
        model=model,
        train_loader=train_loader,
        val_loader=counting_val_loader,
        device=torch.device(device),
        save_dir=str(root / "scratch" / "trainer"),
        candidate_loss_weight=float(context["candidate_settings"]["loss_weight"]),
        partition_correction=None,
    )
    _initialize_candidate_step_audit(trainer)
    lifecycle_started = time.perf_counter()
    memory_stages = [_runtime_snapshot("full_context_and_model_ready", device)]
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if case_selector is None:
        from SpecEmbedding.utils.graphormer_recovery_probe import _case_selection

        case_selector = _case_selection
    if batch_loader is None:
        from SpecEmbedding.utils.graphormer_recovery_probe import _production_loader_batch

        batch_loader = lambda dataset, indices, epoch: _production_loader_batch(  # noqa: E731
            dataset, indices, epoch=epoch,
        )
    case_results = []
    for case in FORMAL_CASES:
        selection, epoch = case_selector(context, case)
        indices = [int(index) for index in selection["dataset_indices"]]
        fetch_started = time.perf_counter()
        batch = batch_loader(candidate_dataset, indices, epoch)
        fetch_seconds = time.perf_counter() - fetch_started
        batch_info = _batch_summary(batch)
        if not allow_synthetic_for_tests:
            _require(batch_info["queries"] == FORMAL_TRAIN_BATCH_SIZE
                     and batch_info["negative_graphs"] == FORMAL_TRAIN_BATCH_SIZE * FORMAL_NEGATIVE_COUNT,
                     f"{case} changed logical batch or negative count")
        memory_stages.append(_runtime_snapshot(f"{case}_batch_held_before_step", device))
        step = _run_one_production_step(trainer, optimizer, batch, device)
        del batch
        gc.collect()
        memory_stages.append(_runtime_snapshot(f"{case}_batch_released_after_step", device))
        case_results.append({
            "case": case,
            "selection": dict(selection),
            "dataset_epoch": int(epoch),
            "batch": batch_info,
            "fetch_and_construct_batch_seconds": fetch_seconds,
            "step": step,
        })
        _replace_json(root / "phase_progress.json", {
            "schema_version": PHASE_SCHEMA_VERSION,
            "state": f"complete_{case}_step_nonformal",
            "formal_result": False,
            "completed_cases": [item["case"] for item in case_results],
        })

    model.eval()
    val_started = time.perf_counter()
    contrastive_loss = trainer.validate(epoch=0, stage_name="a33_resource_only")
    contrastive_seconds = time.perf_counter() - val_started
    _require(counting_val_loader.count == expected_val_queries,
             "Contrastive validation did not consume its full expected denominator")
    contrastive_queries_consumed = int(counting_val_loader.count)
    _require(bool(torch.isfinite(torch.tensor(float(contrastive_loss)))),
             "Contrastive validation returned non-finite loss")
    memory_stages.append(_runtime_snapshot("full_contrastive_validation_complete", device))

    retrieval_started = time.perf_counter()
    retrieval_metrics = retrieval_validator(
        model, torch.device(device), epoch=0, stage="a33_resource_only",
    )
    retrieval_seconds = time.perf_counter() - retrieval_started
    _require(isinstance(retrieval_metrics, Mapping) and "seconds" in retrieval_metrics,
             "Full retrieval validator did not return a completion receipt")
    retrieval_artifact = Path(retrieval_validator.output_dir) / "a33_resource_only_epoch000.pt"
    _require(retrieval_artifact.is_file(), "Full retrieval validator did not retain its resource-only artifact")
    retrieval_artifact_receipt = _file_receipt(retrieval_artifact)
    memory_stages.append(_runtime_snapshot("full_candidate_retrieval_complete", device))

    checkpoint_started = time.perf_counter()
    scratch = root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    checkpoint_path = scratch / "resource_only_graphormer_state.pt"
    construction_path = scratch / "resource_only_construction_config.json"
    state = model.state_dict()
    state_hash = _state_hash(state)
    with checkpoint_path.open("xb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    del state
    _write_json_new(construction_path, construction_config)
    memory_stages.append(_runtime_snapshot("checkpoint_saved_model_optimizer_context_held", device))

    reload_config = _read_json(construction_path, "scratch construction config")
    reloaded_model = build_formal_alignment(reload_config)
    reloaded_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    load_result = reloaded_model.load_state_dict(reloaded_state, strict=True)
    _require(not load_result.missing_keys and not load_result.unexpected_keys,
             "Strict scratch checkpoint reload reported missing or unexpected keys")
    reloaded_hash = _state_hash(reloaded_model.state_dict())
    _require(reloaded_hash == state_hash, "Strict scratch reload changed the full model state tensor hash")
    del reloaded_state, reloaded_model
    gc.collect()
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    memory_stages.append(_runtime_snapshot("strict_cpu_reload_released_original_model_optimizer_context_held", device))

    # Preserve original context/model/optimizer through both full validation and
    # strict reload; only now release per-dataset LRU/cache contents.
    candidate_dataset.base._mol_cache.clear()
    candidate_dataset._graphs.clear()
    context["relation_cache"].clear()
    val_dataset = counting_val_loader.dataset
    if getattr(val_dataset, "_mol_cache", None) is not None:
        val_dataset._mol_cache.clear()
    if getattr(val_dataset, "graphormer_cache", None) is not None:
        val_dataset.graphormer_cache.clear()
    del trainer, optimizer, model, train_loader, counting_val_loader, val_loader
    del retrieval_validator, candidate_dataset, context, val_dataset
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    memory_stages.append(_runtime_snapshot(
        "phase_local_model_optimizer_references_released_caller_context_retained", device,
    ))

    return {
        "schema_version": PHASE_SCHEMA_VERSION,
        "state": "complete_graphormer_full_phase_resource_measurement_nonformal",
        "formal_result": False,
        "formal_checkpoint_reusable": False,
        "test_used": False,
        "random_model_resource_only": True,
        "device": str(device),
        "denominators": {
            "full_train_queries": expected_train_queries,
            "full_validation_queries": expected_val_queries,
            "validation_candidate_molecules": expected_validation_molecules,
            "formal_train_batches_per_epoch": FORMAL_TRAIN_STEPS,
            "formal_contrastive_validation_batches": FORMAL_VALIDATION_STEPS,
            "formal_retrieval_molecule_batches": FORMAL_MOLECULE_ENCODING_STEPS,
        },
        "measured_train_steps": case_results,
        "contrastive_validation": {
            "queries_consumed": contrastive_queries_consumed,
            "complete": True,
            "loss_finite": True,
            "resource_only_loss": float(contrastive_loss),
            "seconds": contrastive_seconds,
        },
        "candidate_retrieval_validation": {
            "queries": expected_val_queries,
            "molecules": expected_validation_molecules,
            "complete": True,
            "seconds": retrieval_seconds,
            "resource_only_artifact": retrieval_artifact_receipt,
            "artifact_semantics": "random-model resource-only scores/ranks; not a model result or promotion input",
            "metrics_suppressed": True,
        },
        "checkpoint_reload": {
            "state_dict_path": str(checkpoint_path.resolve()),
            "construction_config_path": str(construction_path.resolve()),
            "state_tensor_sha256": state_hash,
            "strict_load": True,
            "reloaded_state_tensor_sha256": reloaded_hash,
            "extra_cpu_reload_peak_included": True,
            "seconds": checkpoint_seconds,
        },
        "validation_index_binding": dict(validation_index_binding),
        "validation_graph_binding": dict(validation_graph_binding),
        "model_construction_config": construction_config,
        "memory_stages": memory_stages,
        "phase_elapsed_seconds": time.perf_counter() - lifecycle_started,
        "limitations": [
            "Resource-only phase with scratch initialization and three registered complete candidate batches; this is not a full training epoch.",
            "Random-initialized/three-step model validation outputs are not a model result, checkpoint candidate, or promotion evidence.",
            "GPU elapsed time is a single end-to-end observation under the load recorded by the caller; it does not prove the historical 2x compute gate.",
            "Raw graph LRU tensor payload bounds exclude Python/PyG object/container and allocator overhead; external task RSS supervision remains authoritative.",
        ],
    }


def run_phase_checkpoint_ab_lifecycle(
    *,
    context: Mapping[str, Any],
    model_config: Mapping[str, Any],
    train_settings: Mapping[str, Any],
    output_root: str | Path,
    device: Any,
    expected_train_queries: int,
    case_selector: Callable[[Mapping[str, Any], str], tuple[Mapping[str, Any], int]] | None = None,
    batch_loader: Callable[[Any, list[int], int], Any] | None = None,
    progress_writer: Callable[[Mapping[str, Any]], None] | None = None,
    allow_synthetic_for_tests: bool = False,
) -> dict[str, Any]:
    """Compare checkpoint ON/OFF on three bound production batches, without validation."""
    import torch
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
    from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
    from SpecEmbedding.utils.formal_alignment import build_formal_alignment
    from SpecEmbedding.utils.graphormer_cuda_replay import (
        ReplayTolerances,
        _gradient_comparison,
        _tensor_comparison,
        _with_checkpoint,
    )
    from SpecEmbedding.utils.graphormer_probe import _capture_rng_state, _restore_rng_state, _rng_states_equal
    from SpecEmbedding.utils.graphormer_recovery_probe import (
        _case_selection,
        _cpu_rng_state_digests,
        _production_loader_batch,
        batch_sha256,
    )
    from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler

    root = Path(output_root).expanduser().resolve()
    dataset = context["candidate_dataset"]
    _require(root.is_dir() and (len(dataset) == expected_train_queries or allow_synthetic_for_tests),
             "Checkpoint A/B requires a claimed output and complete train denominator")
    if not allow_synthetic_for_tests:
        _require(expected_train_queries == FORMAL_TRAIN_QUERIES
                 and context.get("fulltrain_audit", {}).get("expected_epoch_counts")
                 == {"train": FORMAL_TRAIN_QUERIES, "val": FORMAL_VALIDATION_QUERIES}
                 and int(train_settings["batch_size"]) == FORMAL_TRAIN_BATCH_SIZE
                 and int(dataset.negative_count) == FORMAL_NEGATIVE_COUNT,
                 "Checkpoint A/B requires the registered full data/batch/negative protocol")
    sampler = MassBlockBatchSampler(
        context["masses"], batch_size=int(train_settings["batch_size"]),
        block_size=int(train_settings["mass_block_size"]), seed=42,
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0,
                        collate_fn=candidate_align_collate_fn)
    model = build_formal_alignment(dict(model_config)).to(device)
    base = model.graphormer_execution
    _require(base is not None and base.enabled and base.activation_checkpoint
             and base.max_graphs == 128 and base.max_padded_pairs == 1_048_576,
             "Checkpoint A/B requires chunk128/pairs1048576/checkpoint-on settings")
    on, off = _with_checkpoint(base, True), _with_checkpoint(base, False)
    changed = [key for key in on.as_dict() if on.as_dict()[key] != off.as_dict()[key]]
    _require(changed == ["activation_checkpoint"], "A/B must vary activation checkpointing alone")
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    initial_sha = _state_hash(initial)
    trainer_dir = root / "scratch" / "checkpoint_ab_trainer"
    trainer_dir.mkdir(parents=True, exist_ok=True)
    trainer = CandidateTrainerAlign(
        model=model, train_loader=loader, val_loader=loader, device=torch.device(device),
        save_dir=str(trainer_dir), candidate_loss_weight=float(context["candidate_settings"]["loss_weight"]),
        partition_correction=None,
    )
    device_obj = torch.device(device)
    tolerances = ReplayTolerances()
    select = _case_selection if case_selector is None else case_selector

    def rng_digest(state: tuple[Any, Any]) -> dict[str, str]:
        cpu_state = {"torch": state[0][0], "numpy": state[0][1], "python": state[0][2]}
        digest = _cpu_rng_state_digests(cpu_state)
        if state[1] is not None:
            digest["torch_cuda"] = hashlib.sha256(state[1].cpu().numpy().tobytes()).hexdigest()
        return digest

    def snapshot(optimizer: Any) -> dict[str, dict[str, Any]]:
        params = dict(model.named_parameters())
        names = {id(value): name for name, value in params.items()}
        return {
            "gradients": {name: None if value.grad is None else value.grad.detach().cpu().clone()
                          for name, value in params.items()},
            "parameters": {name: value.detach().cpu().clone() for name, value in params.items()},
            "optimizer_slots": {
                f"{names[id(parameter)]}/{slot}": value.detach().cpu().clone()
                for parameter, slots in optimizer.state.items() for slot, value in slots.items()
                if isinstance(value, torch.Tensor)
            },
        }

    def compare(left: Mapping[str, Any], right: Mapping[str, Any], rtol: float, atol: float) -> dict[str, Any]:
        result = _gradient_comparison(left, right, rtol=rtol, atol=atol)
        _require(result["passed"], "Checkpoint A/B tensor states exceed replay tolerance")
        rows = result["parameters"].values()
        hashable_left = {key: value for key, value in left.items() if value is not None}
        hashable_right = {key: value for key, value in right.items() if value is not None}
        return {
            "passed": True, "tensor_count": result["parameter_count"],
            "max_abs_error": max((row.get("max_abs", 0.0) or 0.0 for row in rows), default=0.0),
            "sha256_on": _state_hash(hashable_left), "sha256_off": _state_hash(hashable_right),
            "exact_hash_match": _state_hash(hashable_left) == _state_hash(hashable_right),
            "rtol": rtol, "atol": atol,
        }

    def run_variant(enabled: bool, batch: Any, case_rng: tuple[Any, Any], tag: str) -> dict[str, Any]:
        model.load_state_dict(initial, strict=True)
        model.graphormer_execution = on if enabled else off
        input_devices = {"positive": str(batch.anchor[3].x.device),
                         "negative": str(batch.negative_graphs.x.device)}
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(train_settings["lr"]),
            weight_decay=float(train_settings["weight_decay"]),
        )
        _initialize_candidate_step_audit(trainer)
        _restore_rng_state(case_rng[0])
        if case_rng[1] is not None:
            torch.cuda.set_rng_state(case_rng[1], device)
        before_rng = _capture_rng_state()
        before_cuda_rng = torch.cuda.get_rng_state(device) if device_obj.type == "cuda" else None
        _require(_rng_states_equal(before_rng, case_rng[0])
                 and (case_rng[1] is None or torch.equal(before_cuda_rng, case_rng[1])),
                 "Checkpoint A/B could not restore Python/NumPy/Torch RNG")
        baseline_allocated = baseline_reserved = None
        if device_obj.type == "cuda":
            torch.cuda.synchronize(device)
            baseline_allocated = int(torch.cuda.memory_allocated(device))
            baseline_reserved = int(torch.cuda.memory_reserved(device))
            torch.cuda.reset_peak_memory_stats(device)
        step = _run_one_production_step(trainer, optimizer, batch, device)
        memory = _runtime_snapshot(tag, device)
        if baseline_allocated is not None:
            memory["cuda"].update({
                "step_start_allocated_bytes": baseline_allocated,
                "step_start_reserved_bytes": baseline_reserved,
            })
        after_rng = (
            _capture_rng_state(),
            torch.cuda.get_rng_state(device).clone() if device_obj.type == "cuda" else None,
        )
        state = snapshot(optimizer)
        _require(step["state_before_sha256"] == initial_sha,
                 "Checkpoint A/B step did not start from common weights")
        _require(batch_sha256(batch) == batch_digest,
                 "Production trainer changed checkpoint A/B batch contents")
        del optimizer
        return {
            "step": step, "memory": memory, "state": state, "rng_after": after_rng,
            "input_graph_devices_before": input_devices,
            "input_graph_devices_after": {"positive": str(batch.anchor[3].x.device),
                                          "negative": str(batch.negative_graphs.x.device)},
        }

    lifecycle_started = time.perf_counter()
    cases, seconds, completed_steps = [], {"checkpoint_on": [], "checkpoint_off": []}, 0
    for case in FORMAL_CASES:
        selection, epoch = select(context, case)
        indices = list(map(int, selection["dataset_indices"]))
        fetch_started = time.perf_counter()
        batch = (_production_loader_batch(dataset, indices, epoch=epoch) if batch_loader is None
                 else batch_loader(dataset, indices, epoch))
        fetch_seconds = time.perf_counter() - fetch_started
        batch_info = _batch_summary(batch)
        if not allow_synthetic_for_tests:
            _require(batch_info["queries"] == FORMAL_TRAIN_BATCH_SIZE
                     and batch_info["negative_graphs"] == FORMAL_TRAIN_BATCH_SIZE * FORMAL_NEGATIVE_COUNT,
                     f"{case} does not have the registered 128x16 batch")
        batch_digest = batch_sha256(batch)
        chunks = _checkpoint_ab_chunk_plan(batch, base)
        case_rng = (_capture_rng_state(),
                    torch.cuda.get_rng_state(device).clone() if device_obj.type == "cuda" else None)
        pairs = []
        for repeat in range(3):
            warmup = repeat == 0
            order = (True, False) if repeat != 2 else (False, True)
            runs = {enabled: run_variant(
                enabled, batch, case_rng, f"checkpoint_{'on' if enabled else 'off'}_{case}_{repeat}",
            ) for enabled in order}
            left, right = runs[True], runs[False]
            post_rng_equal = (_rng_states_equal(left["rng_after"][0], right["rng_after"][0])
                              and (left["rng_after"][1] is None
                                   or torch.equal(left["rng_after"][1], right["rng_after"][1])))
            _require(post_rng_equal, "Checkpoint A/B post-step Python/NumPy/Torch RNG states differ")
            loss = _tensor_comparison(
                torch.tensor(left["step"]["resource_only_loss"]),
                torch.tensor(right["step"]["resource_only_loss"]),
                rtol=tolerances.loss_rtol, atol=tolerances.loss_atol,
            )
            _require(loss["passed"], "Checkpoint A/B loss differs beyond replay tolerance")
            checks = {
                "loss": loss,
                "clipped_gradients": compare(left["state"]["gradients"], right["state"]["gradients"],
                                             tolerances.gradient_rtol, tolerances.gradient_atol),
                "updated_parameters": compare(left["state"]["parameters"], right["state"]["parameters"],
                                              tolerances.gradient_rtol, tolerances.gradient_atol),
                "optimizer_slots": compare(left["state"]["optimizer_slots"], right["state"]["optimizer_slots"],
                                           tolerances.gradient_rtol, tolerances.gradient_atol),
                "post_rng_exact_match": True,
                "post_rng_sha256_on": rng_digest(left["rng_after"]),
                "post_rng_sha256_off": rng_digest(right["rng_after"]),
            }
            for key, run in (("checkpoint_on", left), ("checkpoint_off", right)):
                run.pop("state")
                run.pop("rng_after")
                run["batch_sha256"] = batch_digest
                run["initial_state_sha256"] = initial_sha
                run["rng_before_sha256"] = rng_digest(case_rng)
                if not warmup:
                    seconds[key].append(run["step"]["step_seconds"])
            completed_steps += 2
            pairs.append({"repeat": repeat, "warmup": warmup, "checkpoint_on": left,
                          "checkpoint_off": right, "comparison": checks})
            if progress_writer is not None:
                progress_writer({"schema_version": CHECKPOINT_AB_SCHEMA_VERSION,
                                 "state": "checkpoint_ab_training_pair_complete_nonformal",
                                 "formal_result": False, "completed_steps": completed_steps,
                                 "total_steps": 18, "case": case, "repeat": repeat})
        cases.append({"case": case, "selection": dict(selection), "dataset_epoch": int(epoch),
                      "batch": batch_info, "batch_sha256": batch_digest, "fetch_seconds": fetch_seconds,
                      "chunk_plan": chunks, "pairs": pairs})
        del batch
        gc.collect()

    model.graphormer_execution = base
    base_construction_config = model.construction_config()
    return {
        "schema_version": CHECKPOINT_AB_SCHEMA_VERSION, "state": CHECKPOINT_AB_COMPLETE_STATE,
        "formal_result": False, "full_phase_ram_gate_passed": False,
        "formal_checkpoint_reusable": False, "test_used": False,
        "synthetic_only": allow_synthetic_for_tests,
        "random_model_resource_only": True, "training_only": True,
        "full_validation_runtime_built": False, "device": str(device),
        "full_train_queries": expected_train_queries, "formal_train_steps_per_epoch": FORMAL_TRAIN_STEPS,
        "training_steps": 18, "warmup_steps": 6, "timed_steps": 12,
        "changed_execution_fields": changed, "initial_model_state_sha256": initial_sha,
        "model_construction_config": {
            "base": base_construction_config,
            "checkpoint_on": on.as_dict(), "checkpoint_off": off.as_dict(),
        },
        "tolerances": tolerances.as_dict(),
        "timing_semantics": "Synchronized production loss/backward/clip/AdamW; hashes and comparisons excluded.",
        "memory_semantics": (
            "Step-start allocated/reserved baselines include resident inputs; allocated peak is reset per step. "
            "Reserved memory is allocator high-water and may carry over between variants; no empty_cache call."
        ),
        "timing": {key: {"step_seconds": values, "mean_step_seconds": sum(values) / len(values)}
                   for key, values in seconds.items()},
        "measured_cases": cases,
        "phase_elapsed_seconds": time.perf_counter() - lifecycle_started,
        "limitations": ["Training-only resource comparison; no validation/retrieval/checkpoint acceptance.",
                        "Random weights are not model-quality or promotion evidence.",
                        "Measured OFF batches do not establish full-run memory bounds."],
    }



def _target_cache_coverage(
    context: Mapping[str, Any],
    candidate_bounds: Mapping[str, Any],
) -> dict[str, Any]:
    """Measure exact positive-SMILES coverage and bound missing raw positive graphs.

    Candidate-cache ptr bounds cover the negative-graph LRU. Positive target
    graphs live in a separate base-dataset LRU, so targets absent from the
    candidate molecule list must be constructed one at a time to extend the
    raw tensor bound. No missing graph is retained in the dataset cache here.
    """

    import gc
    import time

    from SpecEmbedding.data.graph_utils import smiles_to_graph

    dataset = context["candidate_dataset"]
    metadata = dataset.candidates.metadata
    targets = [
        context["classified"]["train_data"][key][offset]["smiles"]
        for key, offset in dataset.base._spectrum_indices
    ]
    _require(len(targets) == len(dataset), "Training positive target list differs from full train query count")
    pending = set(targets)
    unique_targets = len(pending)
    for smiles in metadata["mol_smiles"]:
        pending.discard(smiles)
        if not pending:
            break
    missing_count = len(pending)
    base_max_raw_bytes = int(candidate_bounds["max_raw_tensor_bytes"])
    missing_max_nodes = 0
    missing_max_edges = 0
    missing_max_raw_bytes = 0
    missing_started = time.perf_counter()
    graph_policy = dataset.base.graph_policy
    _require(graph_policy == metadata.get("graph_policy") == "rdkit_sanitized",
             "Positive graph policy differs from the audited candidate cache")
    for index, smiles in enumerate(sorted(pending), start=1):
        graph = smiles_to_graph(smiles, graph_policy=graph_policy)
        nodes = int(graph.x.shape[0])
        edges = int(graph.edge_index.shape[1])
        raw_bytes = 48 * nodes + 40 * edges + 8
        missing_max_nodes = max(missing_max_nodes, nodes)
        missing_max_edges = max(missing_max_edges, edges)
        missing_max_raw_bytes = max(missing_max_raw_bytes, raw_bytes)
        del graph
        if index % 256 == 0:
            gc.collect()
    if missing_count:
        gc.collect()
    candidate_cache_raw_max = base_max_raw_bytes
    combined_raw_max = max(candidate_cache_raw_max, missing_max_raw_bytes)
    return {
        "train_targets": len(targets),
        "unique_target_smiles": unique_targets,
        "candidate_molecule_count": len(metadata["mol_smiles"]),
        "all_target_smiles_in_candidate_cache": missing_count == 0,
        "missing_unique_target_smiles": missing_count,
        "missing_target_graphs_constructed_and_released": missing_count,
        "missing_target_graph_max_nodes": missing_max_nodes,
        "missing_target_graph_max_directed_edges": missing_max_edges,
        "missing_target_graph_max_raw_tensor_bytes": missing_max_raw_bytes,
        "missing_target_graph_construction_seconds": time.perf_counter() - missing_started,
        "candidate_cache_max_raw_tensor_bytes_per_graph": candidate_cache_raw_max,
        "combined_positive_negative_max_raw_tensor_bytes_per_graph": combined_raw_max,
        "combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes": 20_000 * combined_raw_max,
        "combined_positive_negative_20000_entry_raw_tensor_upper_bound_gib": (
            20_000 * combined_raw_max / (1024 ** 3)
        ),
        "method": (
            "scan candidate mol_smiles once against a set of unique train targets; construct each missing "
            "sanitized positive graph one at a time and release it before the next"
        ),
    }


def _enforce_target_cache_raw_payload_budget(
    target_coverage: Mapping[str, Any],
    budget_bytes: int = POSITIVE_NEGATIVE_RAW_CACHE_BUDGET_BYTES,
) -> dict[str, Any]:
    """Fail closed when the conservative combined raw-graph LRU bound exceeds budget."""

    _require(isinstance(target_coverage, Mapping), "Target graph-cache coverage must be a mapping")
    _require(type(budget_bytes) is int and budget_bytes > 0,
             "Raw graph-cache payload budget must be a positive integer")
    observed = target_coverage.get("combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes")
    _require(type(observed) is int and observed > 0,
             "Target graph-cache coverage has no valid combined raw-tensor upper bound")
    _require(observed <= budget_bytes,
             "Combined positive/negative 20,000-entry raw graph-cache upper bound exceeds the "
             f"registered {budget_bytes}-byte budget: {observed} bytes")
    return {
        "state": "within_budget",
        "budget_bytes": budget_bytes,
        "estimated_upper_bound_bytes": observed,
        "remaining_bytes": budget_bytes - observed,
        "scope": "raw tensor payload only; Python/PyG containers and allocator overhead are additional",
    }


def _check_legacy_input_receipt(legacy: Mapping[str, Any], name: str, path: Path) -> dict[str, Any]:
    inputs = legacy.get("inputs")
    _require(isinstance(inputs, Mapping), "Legacy manifest lacks input receipts")
    expected = inputs.get(name)
    actual = _file_receipt(path)
    _receipt_matches(expected, actual, f"legacy {name}")
    return actual


def _formal_phase_inputs(
    *,
    config_path: str | Path,
    legacy_manifest_path: str | Path,
    data_path: str | Path,
    candidate_training_input_path: str | Path,
    validation_index_path: str | Path,
    validation_graph_cache_path: str | Path,
    train_graph_cache_path: str | Path,
    cache_bounds_receipt_path: str | Path,
    allow_test_source: bool = False,
) -> dict[str, Any]:
    from SpecEmbedding.utils.graphormer_recovery_probe import (
        _current_source_bindings,
        _input_stat,
        file_receipt,
        load_verified_recovery_bindings,
    )

    bindings = load_verified_recovery_bindings(
        config_path,
        legacy_manifest_path,
        data_path,
        candidate_training_input_path,
        allow_test_source=allow_test_source,
    )
    legacy = bindings["legacy"]
    data = Path(data_path).expanduser().resolve()
    candidate = Path(candidate_training_input_path).expanduser().resolve()
    validation_index = Path(validation_index_path).expanduser().resolve()
    validation_graph = Path(validation_graph_cache_path).expanduser().resolve()
    train_graph = Path(train_graph_cache_path).expanduser().resolve()
    if not allow_test_source:
        _require(train_graph == (Path("/data1/zyl/SpecEmbedding") / TRAIN_CACHE_RELATIVE).resolve(),
                 "Phase must use the audited full MassSpecGym train candidate graph cache")
    legacy_val_index = _check_legacy_input_receipt(legacy, "validation_index", validation_index)
    expected_index_receipt = legacy.get("inputs", {}).get("validation_index", {})
    sidecar = validation_index.with_suffix(".json")
    _require(sidecar.is_file(), "Validation index sidecar is missing")
    sidecar_actual = file_receipt(sidecar)
    _require(isinstance(expected_index_receipt, Mapping)
             and isinstance(expected_index_receipt.get("sidecar"), Mapping),
             "Legacy manifest does not separately bind the validation index sidecar")
    _receipt_matches(expected_index_receipt["sidecar"], sidecar_actual,
                     "legacy validation index sidecar")
    graph_input = legacy.get("inputs", {}).get("validation_graph_cache")
    _require(isinstance(graph_input, Mapping)
             and Path(str(graph_input.get("path", ""))).expanduser().resolve() == validation_graph,
             "Validation graph cache path differs from the legacy source manifest")
    graph_manifest = file_receipt(validation_graph / "manifest.json")
    graph_audit = file_receipt(validation_graph / "audit.json")
    _receipt_matches(graph_input.get("manifest.json"), graph_manifest,
                     "legacy validation graph-cache manifest")
    _receipt_matches(graph_input.get("audit.json"), graph_audit,
                     "legacy validation graph-cache audit")
    bounds = validate_cache_bounds_receipt(
        cache_bounds_receipt_path, expected_cache_directory=train_graph,
        allow_synthetic_for_tests=allow_test_source,
    )
    bounds_files = _verify_bounds_source_files(bounds)
    candidate_receipt = _read_json(candidate, "candidate training input receipt")
    provenance = candidate_receipt.get("provenance")
    _require(isinstance(provenance, Mapping) and isinstance(provenance.get("path"), str),
             "Candidate training input lacks its metadata provenance path")
    candidate_metadata = Path(provenance["path"]).expanduser().resolve()
    candidate_metadata_receipt = file_receipt(candidate_metadata)
    _require(candidate_metadata_receipt["sha256"] == provenance.get("sha256"),
             "Candidate metadata input differs from its declared SHA-256")
    input_receipts = {
        "dataset_manifest": file_receipt(data / "dataset_manifest.json"),
        "train_pickle_stat": _input_stat(data / "train.pkl"),
        "val_pickle_stat": _input_stat(data / "val.pkl"),
        "candidate_training_input": file_receipt(candidate),
        "candidate_metadata": candidate_metadata_receipt,
        "validation_index": legacy_val_index,
        "validation_index_sidecar": sidecar_actual,
        "validation_graph_manifest": graph_manifest,
        "validation_graph_audit": graph_audit,
        "cache_bounds_receipt": bounds["receipt_file"],
        "cache_bounds_files": bounds_files,
        "train_graph_cache_directory": str(train_graph),
    }
    return {
        **bindings,
        "validation_index_path": validation_index,
        "validation_graph_cache_path": validation_graph,
        "train_graph_cache_path": train_graph,
        "cache_bounds": bounds,
        "input_receipts": input_receipts,
        "current_profile_sources": _current_source_bindings(allow_test_source=allow_test_source),
    }


def _verify_inputs_stable(before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    _require(before == after, "A phase source/input receipt or stat changed while running")


def _build_validation_runtime(
    inputs: Mapping[str, Any], output_root: Path, classified: Mapping[str, Any], fulltrain_audit: Mapping[str, Any],
) -> dict[str, Any]:
    from torch.utils.data import DataLoader

    from SpecEmbedding.data.datasets_align import AlignGraphDataset, align_collate_fn
    from SpecEmbedding.utils.graphormer_runtime import graphormer_relation_runtime_from_configured
    from SpecEmbedding.utils.molecule_graph_cache import graph_cache_provenance, load_graph_cache
    from SpecEmbedding.utils.retrieval_validation import (
        AlignmentRetrievalValidator,
        load_validation_index,
        validation_index_receipt,
    )

    config = inputs["config"]
    legacy = inputs["legacy"]
    data_path = Path(inputs["data_path"])
    index_path = inputs["validation_index_path"]
    graph_path = inputs["validation_graph_cache_path"]
    expected_counts = legacy["expected_counts"]
    exclusions = legacy["exclude_val_query_indices"]
    tokenizer = config["data"]["tokenizer"]
    index = load_validation_index(index_path, data_path, expected_counts, exclusions, tokenizer)
    index_summary = validation_index_receipt(index, index_path)
    _require(index_summary["queries"] == FORMAL_VALIDATION_QUERIES
             and index_summary["molecules"] == FORMAL_VALIDATION_MOLECULES,
             "Fresh validation index differs from the registered 19,423/827,600 denominators")
    index_sidecar = _read_json(index_path.with_suffix(".json"), "validation index sidecar")
    _require(index_sidecar.get("sha256") == index_summary["sha256"],
             "Validation index sidecar SHA differs from the loaded index")
    index_binding = {
        "index": index_summary,
        "index_sidecar": inputs["input_receipts"]["validation_index_sidecar"],
        "raw_query_indices_sha256": _tensor_sha256(index["raw_query_indices"]),
        "candidate_indices_sha256": _tensor_sha256(index["candidate_indices"]),
        "positive_mask_sha256": _tensor_sha256(index["positive_mask"]),
        "molecule_order_sha256": _molecule_order_sha256(index["mol_smiles"]),
        "identity_policy": index.get("identity_policy"),
        "dataset_manifest_sha256": index["dataset_manifest_sha256"],
        "source": "complete official-compatible validation index; validation only, no test inputs",
    }
    provenance = graph_cache_provenance(
        index["mol_smiles"], index_sha256=index_summary["sha256"],
        dataset_manifest_sha256=index["dataset_manifest_sha256"],
    )
    graph_cache, graph_binding = load_graph_cache(index["mol_smiles"], graph_path, provenance)
    _receipt_matches(legacy["inputs"]["validation_graph_cache"].get("manifest.json"),
                     {"path": str(graph_path / "manifest.json"),
                      "sha256": graph_binding["manifest_sha256"],
                      "bytes": (graph_path / "manifest.json").stat().st_size},
                     "loaded validation graph-cache manifest")
    _receipt_matches(legacy["inputs"]["validation_graph_cache"].get("audit.json"),
                     {"path": str(graph_path / "audit.json"),
                      "sha256": graph_binding["audit_sha256"],
                      "bytes": (graph_path / "audit.json").stat().st_size},
                     "loaded validation graph-cache audit")

    _require(fulltrain_audit.get("expected_epoch_counts") == {
        "train": FORMAL_TRAIN_QUERIES, "val": FORMAL_VALIDATION_QUERIES,
    }, "Fresh validation/tokenization context does not preserve the formal full split")
    runtime = config["retrieval_validation"]["graphormer_relations"]
    relation_settings, relation_cache = graphormer_relation_runtime_from_configured(
        runtime, config["model"]["graphormer"], "retrieval_validation.graphormer_relations",
    )
    val_settings = dict(config["retrieval_validation"])
    val_settings.pop("graphormer_relations", None)
    retrieval_settings = SimpleNamespace(**val_settings)
    retrieval_dir = output_root / "scratch" / "resource_only_retrieval"
    retrieval_validator = AlignmentRetrievalValidator(
        index, retrieval_settings, retrieval_dir,
        graph_cache=graph_cache, index_binding=index_binding,
        graphormer_settings=relation_settings, graphormer_cache=relation_cache,
    )

    import random

    val_dataset = AlignGraphDataset(
        data=classified["val_data"], keys=classified["val_keys"], n_views=1,
        is_augment=False, graph_cache_size=int(config["train"]["align"]["graph_cache_size"]),
        full_spectra=True, graph_policy=config["model"]["mol_encoder"]["graph_policy"],
        augment_config=dict(config["augmentation"]), graphormer_settings=relation_settings,
        graphormer_cache=relation_cache,
    )
    _require(len(val_dataset) == FORMAL_VALIDATION_QUERIES,
             "Fresh alignment validation dataset differs from the full eligible validation denominator")
    random.Random(42).shuffle(val_dataset._spectrum_indices)
    val_loader = DataLoader(
        val_dataset, batch_size=int(config["train"]["align"]["batch_size"]),
        shuffle=False, num_workers=0, collate_fn=align_collate_fn,
    )
    return {
        "index": index, "index_binding": index_binding, "graph_cache": graph_cache,
        "graph_binding": graph_binding, "retrieval_validator": retrieval_validator,
        "val_loader": val_loader, "val_relation_cache": relation_cache,
        "classified": classified, "fulltrain_audit": fulltrain_audit,
    }


def _tensor_sha256(value: Any) -> str:
    import torch

    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _molecule_order_sha256(smiles: Any) -> str:
    from SpecEmbedding.utils.molecule_graph_cache import molecule_order_sha256

    return molecule_order_sha256(smiles)


def run_phase_profile(
    *,
    config_path: str | Path,
    legacy_manifest_path: str | Path,
    data_path: str | Path,
    candidate_training_input_path: str | Path,
    validation_index_path: str | Path,
    validation_graph_cache_path: str | Path,
    train_graph_cache_path: str | Path,
    cache_bounds_receipt_path: str | Path,
    output_root: str | Path,
    device: str,
    expected_source_root: str | Path,
    expected_source_commit: str,
    allow_test_source: bool = False,
    gpu_identity_proof: Mapping[str, Any] | None = None,
    candidate_graph_cache_path: str | Path | None = None,
    checkpoint_ab: bool = False,
    allow_synthetic_for_tests: bool = False,
) -> Path:
    """Execute one claimed GPU phase, preserving all partial scratch on failure."""

    from SpecEmbedding.utils.graphormer_chunk_probe import build_candidate_context
    from SpecEmbedding.utils.graphormer_recovery_probe import (
        _current_source_bindings,
        _input_stat,
        _relation_settings_for_profile,
        file_receipt,
    )
    from SpecEmbedding.utils.graphormer_runtime import graphormer_relation_runtime_from_configured

    output = Path(output_root).expanduser().resolve()
    phase_started = time.perf_counter()
    storage = Path("/data1/zyl/SpecEmbedding").resolve()
    _require(output.is_absolute() and output.is_relative_to(storage),
             "Phase output must be a new scratch directory under external /data1 storage")
    _require(not output.exists(), f"Refusing an existing/partial phase output: {output}")
    source_before = _phase_source_receipts(expected_source_root, expected_source_commit)
    inputs = _formal_phase_inputs(
        config_path=config_path,
        legacy_manifest_path=legacy_manifest_path,
        data_path=data_path,
        candidate_training_input_path=candidate_training_input_path,
        validation_index_path=validation_index_path,
        validation_graph_cache_path=validation_graph_cache_path,
        train_graph_cache_path=train_graph_cache_path,
        cache_bounds_receipt_path=cache_bounds_receipt_path,
        allow_test_source=allow_test_source,
    )
    generated_run_root = Path(str(inputs["config_binding"]["sidecar"]["run_root"])).resolve()
    _require(not output.is_relative_to(generated_run_root),
             "Phase scratch output must be separate from the generated recovery run root")
    output.mkdir(parents=True, exist_ok=False)
    (output / "scratch").mkdir()
    progress = output / "phase_progress.json"
    identity_proof = None if gpu_identity_proof is None else dict(gpu_identity_proof)

    def write_phase_progress(payload: Mapping[str, Any]) -> None:
        record = dict(payload)
        if identity_proof is not None:
            record["gpu_identity_proof"] = identity_proof
        _replace_json(progress, record)

    initial_progress = {
        "schema_version": PHASE_SCHEMA_VERSION,
        "state": ("checkpoint_ab_training_only_started_nonformal_resource_only" if checkpoint_ab
                  else "phase_started_nonformal_resource_only"),
        "formal_result": False,
        "test_used": False,
        "gpu_claim_held_by_payload": True,
        "candidate_graph_cache_enabled": candidate_graph_cache_path is not None,
    }
    if identity_proof is not None:
        initial_progress["gpu_identity_proof"] = identity_proof
    _write_json_new(progress, initial_progress)
    try:
        config = inputs["config"]
        legacy = inputs["legacy"]
        data = Path(data_path).expanduser().resolve()
        candidate_graph_cache_binding = None
        if candidate_graph_cache_path is not None:
            graph_path = Path(candidate_graph_cache_path).expanduser().resolve()
            _require(graph_path == Path(train_graph_cache_path).expanduser().resolve(),
                     "Candidate graph-cache opt-in must reuse the bound --train-graph-cache directory")
            _require(config["train"]["align"]["num_workers"] == 0,
                     "Candidate graph-cache phase requires train num_workers=0")
        candidate_path = Path(candidate_training_input_path).expanduser().resolve()
        dataset_manifest_before = file_receipt(data / "dataset_manifest.json")
        candidate_before = file_receipt(candidate_path)
        metadata_path = Path(_read_json(candidate_path, "candidate input")
                             .get("provenance", {}).get("path", "")).expanduser().resolve()
        metadata_before = file_receipt(metadata_path)
        train_pickle_before = _input_stat(data / "train.pkl")
        val_pickle_before = _input_stat(data / "val.pkl")
        bounds_source_before = _verify_bounds_source_files(inputs["cache_bounds"])
        _require(bounds_source_before == inputs["input_receipts"]["cache_bounds_files"],
                 "Train cache receipt files changed before phase context construction")

        import random

        import numpy as np
        import torch

        random.seed(42)
        np.random.seed(42)
        torch.random.default_generator.manual_seed(42)
        if torch.device(device).type == "cuda":
            torch.cuda.manual_seed(42)
            torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        train_runtime = config["train"]["align"]["graphormer_relations"]
        relation_settings, relation_cache = graphormer_relation_runtime_from_configured(
            train_runtime, config["model"]["graphormer"], "train.align.graphormer_relations",
        )
        legacy_for_context = dict(legacy)
        legacy_for_context["relation_settings"] = _relation_settings_for_profile(
            legacy, relation_cache.implementation_fingerprint,
        )
        prep_started = time.perf_counter()
        context = build_candidate_context(
            data_path=data,
            candidate_input=candidate_path,
            legacy=legacy_for_context,
            relation_cache_bytes=int(train_runtime["cache_max_bytes"]),
            base_graph_cache_size=int(config["train"]["align"]["graph_cache_size"]),
            candidate_graph_cache_path=candidate_graph_cache_path,
        )
        candidate_graph_cache_binding = context.get("candidate_graph_cache_binding")
        prep_seconds = time.perf_counter() - prep_started
        _require(context["relation_cache"].implementation_fingerprint
                 == relation_cache.implementation_fingerprint,
                 "Training relation cache fingerprint differs from the generated config")
        target_coverage = _target_cache_coverage(
            context, inputs["cache_bounds"]["receipt"],
        )
        write_phase_progress({
            "schema_version": PHASE_SCHEMA_VERSION,
            "state": "complete_target_graph_coverage_raw_cache_budget_check_pending_nonformal",
            "formal_result": False,
            "context_build_seconds": prep_seconds,
            "target_graph_cache_coverage": target_coverage,
            "raw_graph_cache_payload_budget_limit_bytes": POSITIVE_NEGATIVE_RAW_CACHE_BUDGET_BYTES,
            **({"candidate_graph_cache_binding": candidate_graph_cache_binding}
               if candidate_graph_cache_binding is not None else {}),
        })
        raw_cache_budget = _enforce_target_cache_raw_payload_budget(target_coverage)
        write_phase_progress({
            "schema_version": PHASE_SCHEMA_VERSION,
            "state": "complete_target_graph_coverage_within_raw_cache_budget_nonformal",
            "formal_result": False,
            "context_build_seconds": prep_seconds,
            "target_graph_cache_coverage": target_coverage,
            "raw_graph_cache_payload_budget": raw_cache_budget,
            **({"candidate_graph_cache_binding": candidate_graph_cache_binding}
               if candidate_graph_cache_binding is not None else {}),
        })
        runtime = None
        if checkpoint_ab:
            write_phase_progress({
                "schema_version": CHECKPOINT_AB_SCHEMA_VERSION,
                "state": "complete_training_context_no_validation_runtime_nonformal",
                "formal_result": False,
                "context_build_seconds": prep_seconds,
                "full_train_queries": len(context["candidate_dataset"]),
                "validation_runtime_built": False,
                "target_graph_cache_coverage": target_coverage,
                "raw_graph_cache_payload_budget": raw_cache_budget,
            })
            report = run_phase_checkpoint_ab_lifecycle(
                context=context, model_config=config["model"], train_settings=config["train"]["align"],
                output_root=output, device=device,
                expected_train_queries=(len(context["candidate_dataset"]) if allow_synthetic_for_tests
                                        else FORMAL_TRAIN_QUERIES),
                progress_writer=write_phase_progress,
                allow_synthetic_for_tests=allow_synthetic_for_tests,
            )
        else:
            runtime = _build_validation_runtime(
                inputs, output, context["classified"], context["fulltrain_audit"],
            )
            val_loader = runtime["val_loader"]
            write_phase_progress({
                "schema_version": PHASE_SCHEMA_VERSION,
                "state": "complete_context_and_validation_inputs_nonformal",
                "formal_result": False,
                "context_build_seconds": prep_seconds,
                "full_train_queries": len(context["candidate_dataset"]),
                "validation_queries": len(val_loader.dataset),
                "validation_molecules": len(runtime["index"]["mol_smiles"]),
                "target_graph_cache_coverage": target_coverage,
                "raw_graph_cache_payload_budget": raw_cache_budget,
            })
            report = run_phase_lifecycle(
                context=context, model_config=config["model"], train_settings=config["train"]["align"],
                val_loader=val_loader, retrieval_validator=runtime["retrieval_validator"],
                validation_index_binding=runtime["index_binding"],
                validation_graph_binding=runtime["graph_binding"], output_root=output, device=device,
                expected_train_queries=FORMAL_TRAIN_QUERIES,
                expected_val_queries=FORMAL_VALIDATION_QUERIES,
                expected_validation_molecules=FORMAL_VALIDATION_MOLECULES,
            )
        report["context_build_seconds"] = prep_seconds
        report["candidate_graph_cache_load_seconds"] = context.get("candidate_graph_cache_load_seconds", 0.0)
        report["target_graph_cache_coverage"] = target_coverage
        report["raw_graph_cache_payload_budget"] = raw_cache_budget
        if candidate_graph_cache_binding is not None:
            from SpecEmbedding.utils.candidate_graph_cache import verify_candidate_graph_cache_stable

            report["candidate_graph_cache_binding"] = candidate_graph_cache_binding
            report["candidate_graph_cache_after"] = verify_candidate_graph_cache_stable(
                candidate_graph_cache_binding,
            )
        report["train_graph_cache_bounds"] = {
            key: inputs["cache_bounds"]["receipt"].get(key)
            for key in ("cache_directory", "manifest_sha256", "audit_sha256", "graph_count",
                        "node_ptr_sha256", "edge_ptr_sha256", "max_nodes", "max_edges",
                        "max_raw_tensor_bytes", "raw_tensor_cache_20000_bytes")
        }
        report["train_graph_cache_bounds"]["candidate_negative_lru_raw_tensor_cache_20000_gib"] = (
            report["train_graph_cache_bounds"]["raw_tensor_cache_20000_bytes"] / (1024 ** 3)
        )
        report["train_graph_cache_bounds"]["positive_and_negative_lru_combined_max_raw_tensor_bytes_per_graph"] = (
            target_coverage["combined_positive_negative_max_raw_tensor_bytes_per_graph"]
        )
        report["train_graph_cache_bounds"]["positive_and_negative_lru_combined_raw_tensor_cache_20000_bytes"] = (
            target_coverage["combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes"]
        )
        report["train_graph_cache_bounds"]["positive_and_negative_lru_combined_raw_tensor_cache_20000_gib"] = (
            target_coverage["combined_positive_negative_20000_entry_raw_tensor_upper_bound_gib"]
        )
        report["train_graph_cache_bounds"]["positive_and_negative_lru_combined_max_nodes"] = max(
            int(inputs["cache_bounds"]["receipt"]["max_nodes"]),
            int(target_coverage["missing_target_graph_max_nodes"]),
        )
        report["train_graph_cache_bounds"]["positive_and_negative_lru_combined_max_directed_edges"] = max(
            int(inputs["cache_bounds"]["receipt"]["max_edges"]),
            int(target_coverage["missing_target_graph_max_directed_edges"]),
        )
        report["train_graph_cache_bounds"]["overhead_limit"] = (
            "Raw tensor bytes only; PyG/Python objects and allocator/native overhead are excluded. "
            "Reserve additional host-RAM margin based on measured task RSS."
        )
        report["inputs_before"] = inputs["input_receipts"]

        inputs_after = _formal_phase_inputs(
            config_path=config_path,
            legacy_manifest_path=legacy_manifest_path,
            data_path=data_path,
            candidate_training_input_path=candidate_training_input_path,
            validation_index_path=validation_index_path,
            validation_graph_cache_path=validation_graph_cache_path,
            train_graph_cache_path=train_graph_cache_path,
            cache_bounds_receipt_path=cache_bounds_receipt_path,
            allow_test_source=allow_test_source,
        )
        _verify_inputs_stable(inputs["input_receipts"], inputs_after["input_receipts"])
        _require(_current_source_bindings(allow_test_source=allow_test_source)
                 == inputs["current_profile_sources"],
                 "Pinned recovery profile sources changed during the phase measurement")
        source_after = _phase_source_receipts(expected_source_root, expected_source_commit)
        _require(source_after == source_before, "Phase source files/commit changed during measurement")
        _require(file_receipt(data / "dataset_manifest.json") == dataset_manifest_before
                 and file_receipt(candidate_path) == candidate_before
                 and file_receipt(metadata_path) == metadata_before
                 and _input_stat(data / "train.pkl") == train_pickle_before
                 and _input_stat(data / "val.pkl") == val_pickle_before,
                 "MassSpecGym/candidate inputs changed during the measured phase")
        report.update({
            "state": (CHECKPOINT_AB_COMPLETE_STATE if checkpoint_ab else FULL_PHASE_COMPLETE_STATE),
            "phase_source_before": source_before,
            "phase_source_after": source_after,
            "profile_source_before": inputs["current_profile_sources"],
            "profile_source_after": inputs_after["current_profile_sources"],
            "inputs_after": inputs_after["input_receipts"],
            "generated_config": inputs["config_binding"]["receipt"],
            "legacy_manifest": _file_receipt(legacy_manifest_path),
            "resource_settings": {
                "validation_runtime_built": not checkpoint_ab,
                "train_num_workers": 0,
                "contrastive_validation_num_workers": 0,
                "retrieval_validation_num_workers": int(config["retrieval_validation"]["num_workers"]),
                "train_relation_cache_bytes": int(config["train"]["align"]["graphormer_relations"]["cache_max_bytes"]),
                "validation_relation_cache_bytes": int(config["retrieval_validation"]["graphormer_relations"]["cache_max_bytes"]),
                "positive_and_negative_raw_graph_lru_entries": 20_000,
                "candidate_negative_graph_cache_enabled": candidate_graph_cache_binding is not None,
                "positive_and_negative_raw_graph_lru_payload_budget_bytes": (
                    raw_cache_budget["budget_bytes"]
                ),
                "positive_and_negative_raw_graph_lru_payload_upper_bound_bytes": (
                    raw_cache_budget["estimated_upper_bound_bytes"]
                ),
                "raw_graph_tensor_max_nodes_including_positive_targets": (
                    report["train_graph_cache_bounds"]["positive_and_negative_lru_combined_max_nodes"]
                ),
                "raw_graph_tensor_max_directed_edges_including_positive_targets": (
                    report["train_graph_cache_bounds"]["positive_and_negative_lru_combined_max_directed_edges"]
                ),
                "no_test_model_encoding_or_scoring": True,
                "test_file_bytes_may_be_hashed_by_shared_input_audit": True,
            },
            "formal_training_denominator": FORMAL_TRAIN_QUERIES,
            "formal_training_steps_per_epoch": FORMAL_TRAIN_STEPS,
            "formal_validation_denominator": None if checkpoint_ab else FORMAL_VALIDATION_QUERIES,
            "end_to_end_seconds_including_preflight": time.perf_counter() - phase_started,
        })
        # At this point the lifecycle has dropped its references. Remove the
        # caller's retained full context/index/cache bindings before the final
        # RSS snapshot; the checkpoints and score artifact remain on disk.
        if isinstance(context, dict):
            context["candidate_dataset"].base._mol_cache.clear()
            context["candidate_dataset"]._graphs.clear()
            context["relation_cache"].clear()
            context.clear()
        if runtime is not None:
            runtime["val_relation_cache"].clear()
        del runtime, context
        gc.collect()
        try:
            import torch

            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
        except (ImportError, RuntimeError):
            pass
        if not checkpoint_ab:
            report["memory_stages"].append(_runtime_snapshot("formal_caller_contexts_released", device))
        report_path = output / ("graphormer_checkpoint_ab_resource_manifest.json" if checkpoint_ab
                                else "graphormer_phase_resource_manifest.json")
        _write_json_new(report_path, report)
        write_phase_progress({
            "schema_version": PHASE_SCHEMA_VERSION,
            "state": report["state"],
            "formal_result": False,
            "report": str(report_path),
            "elapsed_seconds": report["phase_elapsed_seconds"],
            **({"completed_steps": report["training_steps"], "total_steps": report["training_steps"],
                "validation_runtime_built": False} if checkpoint_ab else {}),
        })
        return report_path
    except BaseException as error:
        failure_path = output / "phase_failure.json"
        if not failure_path.exists():
            _write_json_new(failure_path, {
                "schema_version": PHASE_SCHEMA_VERSION,
                "state": ("failed_or_interrupted_graphormer_checkpoint_ab_measurement" if checkpoint_ab
                          else "failed_or_interrupted_graphormer_phase_resource_measurement"),
                "formal_result": False,
                "error_type": type(error).__name__,
                "error": str(error),
                "partial_output_preserved": True,
                **({"gpu_identity_proof": identity_proof} if identity_proof is not None else {}),
            })
        raise


def _validate_runtime_gpu_uuid_mapping(
    *,
    device: str,
    expected_gpu_uuid: str,
    observed_gpu_uuid: Any,
    visible_devices: str | None,
    visible_device_count: int,
) -> dict[str, Any]:
    """Validate runtime UUID spellings through the already-tested shared helper."""

    from SpecEmbedding.utils.pairwise_resource_probe import validate_cuda_uuid_mapping

    observed_type = f"{type(observed_gpu_uuid).__module__}.{type(observed_gpu_uuid).__qualname__}"
    observed_repr = repr(observed_gpu_uuid)
    observed_uuid_bytes_hex = None
    if isinstance(observed_gpu_uuid, bytes):
        try:
            observed_text = observed_gpu_uuid.decode("ascii", errors="strict")
        except UnicodeDecodeError as error:
            raise PhaseProbeError(
                "CUDA runtime physical GPU UUID is not strict ASCII: "
                f"actual={observed_repr}, expected={expected_gpu_uuid!r}, type={observed_type}"
            ) from error
    elif isinstance(observed_gpu_uuid, str):
        observed_text = observed_gpu_uuid
    else:
        if observed_type != "torch._C._CUuuid":
            raise PhaseProbeError(
                "CUDA runtime physical GPU UUID has an unsupported value type: "
                f"actual={observed_repr}, expected={expected_gpu_uuid!r}, type={observed_type}"
            )
        import torch

        cuuuid_type = getattr(torch._C, "_CUuuid", None)
        if cuuuid_type is None or type(observed_gpu_uuid) is not cuuuid_type:
            raise PhaseProbeError(
                "CUDA runtime physical GPU UUID has an unsupported value type: "
                f"actual={observed_repr}, expected={expected_gpu_uuid!r}, type={observed_type}"
            )
        try:
            raw_vector = observed_gpu_uuid.bytes
            if isinstance(raw_vector, (bytes, bytearray)):
                raw_bytes = bytes(raw_vector)
            elif isinstance(raw_vector, (list, tuple)):
                if any(type(value) is not int or value < 0 or value > 255 for value in raw_vector):
                    raise ValueError("UUID bytes must be integer values in [0, 255]")
                raw_bytes = bytes(raw_vector)
            else:
                raise ValueError(
                    f"unexpected _CUuuid.bytes container type {type(raw_vector).__name__}"
                )
            if len(raw_bytes) != 16:
                raise ValueError(f"expected 16 UUID bytes, got {len(raw_bytes)}")
            observed_text = str(observed_gpu_uuid)
            string_bytes = uuid.UUID(observed_text).bytes
            if string_bytes != raw_bytes:
                raise ValueError(
                    "_CUuuid string and bytes expose different UUID byte sequences"
                )
            observed_uuid_bytes_hex = raw_bytes.hex()
        except (AttributeError, TypeError, ValueError) as error:
            raise PhaseProbeError(
                "CUDA runtime _CUuuid value is malformed: "
                f"actual={observed_repr}, expected={expected_gpu_uuid!r}, type={observed_type}: {error}"
            ) from error

    try:
        proof = validate_cuda_uuid_mapping(
            device_name=device,
            expected_gpu_uuid=expected_gpu_uuid,
            observed_gpu_uuid=observed_text,
            visible_devices=visible_devices,
            visible_device_count=visible_device_count,
        )
    except (TypeError, ValueError) as error:
        raise PhaseProbeError(
            "CUDA runtime physical GPU UUID validation failed: "
            f"actual={observed_repr}, expected={expected_gpu_uuid!r}, type={observed_type}: {error}"
        ) from error
    return {
        **proof,
        "observed_gpu_uuid_original_repr": observed_repr,
        "observed_gpu_uuid_raw_type": observed_type,
        "observed_gpu_uuid_value": observed_text,
        "observed_gpu_uuid_bytes_hex": observed_uuid_bytes_hex,
        "expected_gpu_uuid_value": expected_gpu_uuid,
    }


def validate_gpu_invocation(*, device: str, physical_gpu: int, gpu_uuid: str) -> None:
    _require(device == "cuda:0" and physical_gpu == GPU_INDEX,
             "A33 phase requires explicit physical GPU 0 bound as logical cuda:0")
    _validate_runtime_gpu_uuid_mapping(
        device=device,
        expected_gpu_uuid=gpu_uuid,
        observed_gpu_uuid=gpu_uuid,
        visible_devices=None,
        visible_device_count=1,
    )


def run_phase_cli(args: Any) -> Path:
    """CLI admission wrapper; owns the GPU claim until the payload returns."""

    validate_gpu_invocation(
        device=args.device, physical_gpu=args.physical_gpu, gpu_uuid=args.gpu_uuid,
    )
    from SpecEmbedding.utils.gpu import gpu_snapshot
    from SpecEmbedding.utils.gpu_pool import pin_pool, pool_environment, wait_for_any_gpu
    from SpecEmbedding.utils.gpu_stage_claim import wait_for_stage_gpu_claim

    pinned = pin_pool([GPU_INDEX])
    pinned_uuid = pinned[str(GPU_INDEX)]
    inventory_uuid_proof = _validate_runtime_gpu_uuid_mapping(
        device="cuda:0",
        expected_gpu_uuid=args.gpu_uuid,
        observed_gpu_uuid=pinned_uuid,
        visible_devices=None,
        visible_device_count=1,
    )
    environment = pool_environment({"uuid": pinned_uuid})
    os.environ.update(environment)
    settings = SimpleNamespace(
        min_free_mib=GPU_MIN_FREE_MIB,
        max_utilization=GPU_MAX_UTILIZATION,
        poll_seconds=GPU_POLL_SECONDS,
        hold_seconds=GPU_HOLD_SECONDS,
    )
    owner = {
        "kind": "a33_graphormer_phase_resource_probe",
        "state": "waiting_for_gpu",
        "gpu_index": GPU_INDEX,
        "gpu_uuid": pinned_uuid,
        "pid": os.getpid(),
        "output_root": str(Path(args.output_root).expanduser().resolve()),
    }
    phase_source_before_wait = _phase_source_receipts(args.phase_source_root, args.phase_source_commit)

    def final_input_and_source_check() -> None:
        _formal_phase_inputs(
            config_path=args.config,
            legacy_manifest_path=args.legacy_manifest,
            data_path=args.data,
            candidate_training_input_path=args.candidate_training_input,
            validation_index_path=args.validation_index,
            validation_graph_cache_path=args.validation_graph_cache,
            train_graph_cache_path=args.train_graph_cache,
            cache_bounds_receipt_path=args.cache_bounds_receipt,
        )
        _require(_phase_source_receipts(args.phase_source_root, args.phase_source_commit)
                 == phase_source_before_wait,
                 "Phase source changed while waiting for GPU admission")

    claim, final_state = wait_for_stage_gpu_claim(
        [GPU_INDEX], settings, pinned, GPU_CLAIM_ROOT, owner,
        wait_for_any_gpu_fn=wait_for_any_gpu,
        snapshot_fn=gpu_snapshot,
        before_dispatch=final_input_and_source_check,
    )
    try:
        import torch

        _require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                 "Pinned GPU UUID did not resolve to the single logical cuda:0 device")
        _require(torch.cuda.current_device() == 0, "Pinned GPU payload did not resolve as cuda:0")
        properties = torch.cuda.get_device_properties(0)
        runtime_uuid = getattr(properties, "uuid", None)
        runtime_uuid_source = "torch.cuda.get_device_properties.uuid"
        if runtime_uuid is None:
            runtime_uuid = gpu_snapshot("cuda:0", timeout=10, include_table=False)[0]["uuid"]
            runtime_uuid_source = "nvidia-smi fallback"
        runtime_uuid_proof = _validate_runtime_gpu_uuid_mapping(
            device="cuda:0",
            expected_gpu_uuid=pinned_uuid,
            observed_gpu_uuid=runtime_uuid,
            visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            visible_device_count=torch.cuda.device_count(),
        )
        runtime_uuid_proof["runtime_uuid_source"] = runtime_uuid_source
        gpu_identity_proof = {
            "physical_gpu": GPU_INDEX,
            "logical_device": "cuda:0",
            "gpu_uuid": pinned_uuid,
            "device_count_exactly_one": torch.cuda.device_count() == 1,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "inventory_uuid_proof": inventory_uuid_proof,
            "runtime_uuid_proof": runtime_uuid_proof,
        }
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        path = run_phase_profile(
            config_path=args.config,
            legacy_manifest_path=args.legacy_manifest,
            data_path=args.data,
            candidate_training_input_path=args.candidate_training_input,
            validation_index_path=args.validation_index,
            validation_graph_cache_path=args.validation_graph_cache,
            train_graph_cache_path=args.train_graph_cache,
            cache_bounds_receipt_path=args.cache_bounds_receipt,
            output_root=args.output_root,
            device="cuda:0",
            expected_source_root=args.phase_source_root,
            expected_source_commit=args.phase_source_commit,
            gpu_identity_proof=gpu_identity_proof,
            candidate_graph_cache_path=(args.train_graph_cache
                                         if getattr(args, "use_candidate_graph_cache", False) else None),
            checkpoint_ab=bool(getattr(args, "checkpoint_ab", False)),
        )
        report = _read_json(path, "completed phase resource report")
        expected_state = (CHECKPOINT_AB_COMPLETE_STATE if getattr(args, "checkpoint_ab", False)
                          else FULL_PHASE_COMPLETE_STATE)
        _require(report.get("state") == expected_state,
                 "Phase report state does not match the requested full-phase/checkpoint-A/B mode")
        report["gpu_admission"] = {
            "physical_gpu": GPU_INDEX,
            "logical_device": "cuda:0",
            "gpu_uuid": pinned_uuid,
            "inventory_uuid_proof": inventory_uuid_proof,
            "runtime_uuid_proof": runtime_uuid_proof,
            "claim_root": str(GPU_CLAIM_ROOT),
            "claim_retained_by_payload_until_exit": True,
            "settings": {
                "min_free_mib": GPU_MIN_FREE_MIB, "max_utilization": GPU_MAX_UTILIZATION,
                "poll_seconds": GPU_POLL_SECONDS, "hold_seconds": GPU_HOLD_SECONDS,
            },
            "final_admission_state": dict(final_state),
        }
        _replace_json(path, report)
        return path
    finally:
        claim.release({
            "kind": "a33_graphormer_phase_resource_probe",
            "state": "released_after_payload",
            "gpu_index": GPU_INDEX,
            "gpu_uuid": pinned_uuid,
            "pid": os.getpid(),
        })

