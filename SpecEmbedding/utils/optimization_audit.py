"""CPU audit of completed alignment optimization runs; never starts inference or training."""

import json
import logging
import math
import pickle
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml

from SpecEmbedding.loss_align import LEGACY_INBATCH_LOSS, resolve_inbatch_loss_binding
from SpecEmbedding.models_spectrum_conditioning import (
    CE_ONLY_INITIALIZATION_SEED_OFFSET,
    CE_ONLY_SCHEMA,
    CONDITION_INITIALIZATION_SEED_OFFSET,
    spectrum_conditioning_kind,
)
from SpecEmbedding.utils.adduct_alignment_inputs import (
    adduct_model_settings,
    audit_model_spectrum_metadata,
    load_spectrum_metadata,
    spectrum_metadata_files,
)
from SpecEmbedding.utils.candidate_distillation_audit import audit_continuation_run
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, load_validation_graph_cache, load_validation_index
from SpecEmbedding.utils.sigmoid_audit import audit_first_batch
from SpecEmbedding.utils.spectrum_auxiliary_audit import audit_model_spectrum_targets, audit_spectrum_auxiliary_training
from SpecEmbedding.utils.spectrum_condition_metadata import (
    audit_model_spectrum_conditions,
    condition_metadata_files,
    condition_model_settings,
    load_spectrum_condition_cache,
)
from SpecEmbedding.utils.training_resources import audit_resource_profiles
from SpecEmbedding.utils.weight_averaging import parameter_names_sha256

METRICS = ("top1", "top5", "top10", "top20", "mrr")
TOLERANCE = {key: .002 for key in METRICS}  # Top-k: 0.2 percentage points; MRR: 0.002 raw.
LEGACY_A01_COMMIT = "cba38a459fe438d29bc21bd19c54995f8d7e298e"
A12_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
A12_SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"
A12_AUDIT_SHA256 = "c6c5f8fcec134060328f8790ce7af912c613143d184731348607a37159b0fb6c"
A12_DECISION_SHA256 = "d1b0b1107dbb1dba9e2aaf766923f536b8e852addd2baca17f4439907add08dc"
A22_CHECKPOINT_SHA256 = "7141e5f95ff2f184f33d582d0f44d8168c9f76045c1c4a06acf932251ef2aecf"
A22_SELECTION_SHA256 = "d1a3033fd0a0aa6157acea677b045c82974d7b8315ec99a7df95d724406403c2"
EXPECTED_FULL_COUNTS = {"train": 194119, "val": 19429, "test": 17556}
EXPECTED_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_metrics(candidate, baseline):
    """Apply the predeclared validation tolerance; this is not a significance test."""
    delta = {key: candidate[key] - baseline[key] for key in METRICS}
    gains = [key for key in METRICS[:-1] if delta[key] > TOLERANCE[key] + 1e-12]
    losses = [key for key in METRICS if delta[key] < -TOLERANCE[key] - 1e-12]
    outcome = "eligible_for_incumbent_review" if gains and not losses else "tradeoff" if gains else "no_material_improvement"
    return {"delta_raw": delta, "topk_gains": gains, "material_regressions": losses, "outcome": outcome}


def audit_condition_initialization(run, selection):
    """Verify a schema-specific fresh condition constructor receipt and binding."""
    settings = condition_model_settings(selection.get("model_config", {}))
    if settings is None:
        return None, {}
    path = Path(run).resolve() / "alignment42_topk256" / "initialization_receipt.json"
    condition_kind = spectrum_conditioning_kind(settings)
    label = "CE-only" if condition_kind == "ce_only" else "A26"
    require(path.is_file(), f"{label} run has no random-initialization receipt")
    digest = sha256_file(path)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    require(receipt.get("state") == "complete_random_initialization_audit"
            and receipt.get("protocol") == "full_v15_conditioned"
            and receipt.get("formal_fulltrain") is True
            and receipt.get("formal_profile") is False
            and receipt.get("simulation_profile") is None
            and receipt.get("parent_checkpoint") is None
            and receipt.get("parent_selection") is None
            and receipt.get("inherited_weights") is False
            and receipt.get("pretrained_spec") is None
            and receipt.get("loaded_checkpoint_paths") == []
            and receipt.get("initialization_sources") == [],
            f"{label} initialization receipt is not an independent fresh full-protocol start")
    require(receipt.get("seed") == selection.get("seed") == 42
            and receipt.get("model_config") == selection.get("model_config"),
            f"{label} initialization model or seed differs from selected runtime")
    for key in ("state_dict_sha256", "state_tensor_sha256"):
        value = receipt.get(key)
        require(isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef"),
                f"{label} initialization {key} is malformed")
    names = receipt.get("parameter_names")
    require(isinstance(names, list) and all(isinstance(name, str) for name in names)
            and len(names) == len(set(names))
            and receipt.get("parameter_names_sha256") == parameter_names_sha256(names),
            f"{label} initialization parameter list is malformed")
    descriptor = receipt.get("condition_initialization")
    if condition_kind == "ce_only":
        expected_seed = selection["seed"] + CE_ONLY_INITIALIZATION_SEED_OFFSET
        require(isinstance(descriptor, dict)
                and descriptor.get("schema") == CE_ONLY_SCHEMA
                and descriptor.get("alignment_seed") == selection["seed"]
                and descriptor.get("initialization_seed") == settings["initialization_seed"] == expected_seed
                and descriptor.get("seed_rule") == "alignment_seed+3500000"
                and descriptor.get("stream") == "independent_cpu_generator_single_draw"
                and descriptor.get("distribution") == "normal_float32_std_0.02"
                and descriptor.get("unknown_std") == settings["collision_energy_unknown_std"] == 0.02
                and descriptor.get("draw_order") == ["ce_unknown"],
                "CE-only condition initialization stream receipt is incomplete")
        expected_features = 64
    else:
        expected_seed = selection["seed"] + CONDITION_INITIALIZATION_SEED_OFFSET
        require(isinstance(descriptor, dict)
                and descriptor.get("schema") == "global_spectrum_conditioning_v1"
                and descriptor.get("alignment_seed") == selection["seed"]
                and descriptor.get("initialization_seed") == settings["initialization_seed"] == expected_seed
                and descriptor.get("seed_rule") == "alignment_seed+2600000"
                and descriptor.get("stream") == "single_cpu_generator_sequential"
                and descriptor.get("distribution") == "standard_normal_float32"
                and descriptor.get("draw_order") == ["adduct_embedding.weight", "ce_unknown"],
                "A26 condition initialization stream receipt is incomplete")
        expected_features = settings["adduct_dim"] + settings["collision_energy_dim"]
    projection = descriptor.get("projection")
    require(isinstance(projection, dict)
            and projection.get("layer") == "spec_proj.0"
            and descriptor.get("condition_features") == expected_features
            and projection.get("added_input_features") == expected_features
            and projection.get("added_columns_zero") is True
            and projection.get("added_columns_nonzero") == 0
            and projection.get("bias_copied") is True,
            f"{label} added projection-column initialization receipt is incomplete")
    if condition_kind == "ce_only":
        spec_config = selection.get("model_config", {}).get("spec_encoder", {})
        require(projection.get("copied_input_features") == spec_config.get("dim_target")
                and "spectrum_conditioning.adduct_embedding.weight" not in names
                and "spectrum_conditioning.ce_unknown" in names,
                "CE-only initialization receipt has an adduct parameter or wrong copied projection width")
    binding = selection.get("initialization")
    require(isinstance(binding, dict)
            and binding.get("path") == str(path)
            and binding.get("sha256") == digest
            and binding.get("state_dict_sha256") == receipt["state_dict_sha256"]
            and binding.get("state_tensor_sha256") == receipt["state_tensor_sha256"]
            and binding.get("parameter_names") == names
            and binding.get("parameter_names_sha256") == receipt.get("parameter_names_sha256")
            and binding.get("condition_initialization") == descriptor,
            f"{label} selection does not bind its initialization receipt")
    return {
        "state": receipt["state"],
        "path": str(path),
        "sha256": digest,
        "state_dict_sha256": receipt["state_dict_sha256"],
        "state_tensor_sha256": receipt["state_tensor_sha256"],
        "condition_initialization": descriptor,
    }, {str(path): digest}


def audit_snapshot(path, index, *, expected_spectrum_control=None, expected_graph_cache=None,
                   expected_fingerprint_cache=None, expected_spectrum_metadata=None,
                   expected_spectrum_condition_metadata=None):
    """Independently reconstruct all ranks from saved float32 scores, including missing positives."""
    snapshot = torch.load(path, map_location="cpu", weights_only=False)
    require(snapshot.get("spectrum_control") == expected_spectrum_control, "Unexpected spectrum control in validation snapshot")
    require(snapshot.get("validation_graph_cache") == expected_graph_cache, "Unexpected graph cache in validation snapshot")
    require(snapshot.get("validation_fingerprint_cache") == expected_fingerprint_cache,
            "Unexpected fingerprint cache in validation snapshot")
    require(snapshot.get('spectrum_metadata') == expected_spectrum_metadata,
            'Unexpected adduct metadata in validation snapshot')
    require(snapshot.get('spectrum_condition_metadata') == expected_spectrum_condition_metadata,
            'Unexpected global spectrum condition metadata in validation snapshot')
    require(snapshot["protocol"] == index["protocol"] == PROTOCOL, "Snapshot protocol mismatch")
    require(snapshot["raw_query_indices"] == index["raw_query_indices"], "Snapshot query order/coverage mismatch")
    scores, labels = snapshot["scores"], index["positive_mask"]
    valid = index["candidate_indices"] >= 0
    require(scores.dtype == torch.float32 and scores.shape == labels.shape == valid.shape, "Snapshot score shape/dtype mismatch")
    require(bool(torch.isfinite(scores[valid]).all()) and not bool((labels & ~valid).any()), "Invalid scores or labels")
    ranks = torch.zeros(len(scores), dtype=torch.int64)
    stable_ranks = torch.zeros_like(ranks)
    for row in range(len(scores)):
        values, positive = scores[row, valid[row]], labels[row, valid[row]]
        if bool(positive.any()):
            for stable, output in ((False, ranks), (True, stable_ranks)):
                positions = torch.nonzero(positive[torch.argsort(values, descending=True, stable=stable)]).flatten()
                output[row] = positions[0] + 1
    require(snapshot["ranks"].dtype == torch.int64 and torch.equal(ranks, snapshot["ranks"]), "Saved ranks disagree with scores")
    n = len(ranks)
    require(n > 0, "Empty validation snapshot")
    covered = ranks > 0
    metrics = {"queries": n, "positive_queries": int(covered.sum()), "coverage": float(covered.float().mean())}
    for prefix, values in (("", ranks), ("stable_", stable_ranks)):
        for k in (1, 5, 10, 20):
            metrics[f"{prefix}top{k}"] = float(((values > 0) & (values <= k)).double().mean())
        metrics[f"{prefix}mrr"] = sum(1 / rank if rank else 0 for rank in values.tolist()) / n
    for key, value in metrics.items():
        require(math.isclose(value, snapshot["metrics"][key], rel_tol=0, abs_tol=1e-12), f"Saved metric mismatch: {key}")
    logging.info("Audited %s: all %s validation queries", Path(path).name, n)
    return metrics


def audit_trajectory(directory, index, stage, baseline, *, expected_graph_cache=None, expected_fingerprint_cache=None,
                     expected_attention_pool=False, expected_spectrum_metadata=None,
                     expected_spectrum_condition_metadata=None, expected_graph_context=False,
                     expected_spectrum_auxiliary=False):
    history = stage["retrieval_history"]
    require([row["epoch"] for row in history] == list(range(1, stage["stop_epoch"] + 1)), "Incomplete epoch trajectory")
    require(bool(history) and stage["metric_for_best"] == "validation_top1_then_mrr", "Wrong selection protocol")
    frontier = []
    hashes = {}
    best = None
    stale = 0
    for record in history:
        epoch = record["epoch"]
        path = directory / "validation_retrieval" / f"stage2_epoch{epoch:03d}.pt"
        metrics = audit_snapshot(path, index, expected_graph_cache=expected_graph_cache,
                                 expected_fingerprint_cache=expected_fingerprint_cache,
                                 expected_spectrum_metadata=expected_spectrum_metadata,
                                 expected_spectrum_condition_metadata=expected_spectrum_condition_metadata)
        hashes[str(path)] = sha256_file(path)
        for key, value in metrics.items():
            require(math.isclose(value, record[key], rel_tol=0, abs_tol=1e-12), f"Trajectory metric mismatch: epoch {epoch} {key}")
        require(all(math.isfinite(record[key]) for key in ("train_loss", "val_loss", "seconds")), "Non-finite trajectory loss/time")
        if best is None or (record["top1"], record["mrr"]) > (best["top1"], best["mrr"]):
            best, stale = record, 0
        else:
            stale += 1
        require(stale < stage["patience"] or epoch == stage["stop_epoch"], "Training continued after prescribed early stop")
        if not any(all(other[key] >= record[key] for key in METRICS) for other in frontier):
            frontier = [other for other in frontier if not all(record[key] >= other[key] for key in METRICS)]
            frontier.append(record)
    require(stage["best_epoch"] == best["epoch"] and stage["best_val_loss"] == best["val_loss"], "Wrong selected epoch/loss")
    require(stage["early_stopped"] == (stale >= stage["patience"]), "Early-stop flag mismatch")
    require(stage["early_stopped"] or stage["stop_epoch"] == stage["configured_epochs"], "Training stopped without completing its rule")
    for key in METRICS:
        require(stage["best_retrieval"][key] == best[key], "Selected metrics disagree with trajectory")
    require([row["epoch"] for row in stage["pareto_frontier"]] == [row["epoch"] for row in frontier], "Pareto frontier mismatch")
    for saved, record in zip(stage["pareto_frontier"], frontier, strict=True):
        filename = f"candidate_stage2_epoch{record['epoch']:03d}.pth"
        require(saved["checkpoint"] == record["candidate_checkpoint"] == filename, "Candidate checkpoint association mismatch")
        require(saved["metrics"] == {key: record[key] for key in METRICS}, "Candidate checkpoint metrics mismatch")
        path = directory / filename
        hashes[str(path)] = sha256_file(path)
    selected = torch.load(directory / "best_model_stage2.pth", map_location="cpu", weights_only=True)
    adduct = expected_spectrum_metadata is not None
    conditioned = expected_spectrum_condition_metadata is not None
    pool_prefix = 'spec_encoder.encoder.pool.' if adduct else 'spec_encoder.pool.'
    require(any(key.startswith(pool_prefix) for key in selected) == expected_attention_pool,
            'Attention pooling weights and explicit model configuration disagree')
    require(any(key.startswith('spec_encoder.conditioning.') for key in selected) == adduct,
            'Adduct weights and explicit input configuration disagree')
    require(any(key.startswith('spectrum_conditioning.') for key in selected) == conditioned,
            'Global spectrum condition weights and explicit input configuration disagree')
    if conditioned:
        condition_settings = expected_spectrum_condition_metadata.get('source', {}).get('settings')
        condition_kind = spectrum_conditioning_kind(condition_settings)
        has_adduct_embedding = any(key.startswith('spectrum_conditioning.adduct_embedding.') for key in selected)
        has_ce_unknown = 'spectrum_conditioning.ce_unknown' in selected
        if condition_kind == 'ce_only':
            require(not has_adduct_embedding and has_ce_unknown,
                    'CE-only checkpoint must contain only the CE unknown condition parameter')
        else:
            require(has_adduct_embedding and has_ce_unknown,
                    'A26 checkpoint is missing its adduct or CE condition parameter')
    require(any(key.startswith('mol_encoder.context_branches.') for key in selected) == expected_graph_context,
            'Graph context weights and explicit model configuration disagree')
    require(any(key.startswith('spectrum_auxiliary.') for key in selected) == expected_spectrum_auxiliary,
            'Spectrum auxiliary weights and explicit model configuration disagree')
    selected_candidate = directory / f"candidate_stage2_epoch{best['epoch']:03d}.pth"
    hashes[str(selected_candidate)] = sha256_file(selected_candidate)
    candidate = torch.load(selected_candidate, map_location="cpu", weights_only=True)
    require(selected.keys() == candidate.keys() and all(torch.equal(selected[key], candidate[key]) for key in selected),
            "Selected checkpoint tensors differ from the selected epoch candidate")
    loss_best = min(history, key=lambda row: row["val_loss"])
    return {"selected_epoch": best["epoch"], "selected_metrics": {key: best[key] for key in METRICS},
            "selected_vs_baseline": compare_metrics(best, baseline),
            "minimum_loss_epoch_in_observed_trajectory": loss_best["epoch"],
            "minimum_loss_metrics": {key: loss_best[key] for key in METRICS},
            "selected_vs_minimum_loss": compare_metrics(best, loss_best),
            "pareto_candidates": [{"epoch": row["epoch"], "metrics": {key: row[key] for key in METRICS},
                                   "vs_baseline": compare_metrics(row, baseline)} for row in frontier],
            "epochs": len(history), "total_retrieval_validation_seconds": sum(row["seconds"] for row in history),
            "artifact_sha256": hashes}


def _audit_a29_sigmoid_run(
    run, selection, expected, directory, stage, hashes, candidate_metadata, candidate_metadata_sha256
):
    """Audit actual A29 producer files against candidate metadata and order."""

    model_config = selection.get("model_config", {})
    training_config = selection.get("training_config", {})
    configured_loss, resolved_settings = resolve_inbatch_loss_binding(model_config, training_config)
    if configured_loss == LEGACY_INBATCH_LOSS:
        return None
    require(configured_loss == "positive_mean_sigmoid" and isinstance(resolved_settings, dict),
            "A29 loss binding is incomplete")
    model_settings = model_config.get("inbatch_sigmoid")
    require(model_settings == resolved_settings == {
        "reduction": "positive_mean_negative_sum",
        "bias_initialization": "first_train_batch_root",
        "calibration_steps": 80,
    }, "A29 model sigmoid settings differ from the frozen protocol")
    require(training_config.get("batch_size") == 128
            and training_config.get("batching") == "mass_blocks"
            and training_config.get("mass_block_size") == 32,
            "A29 batch protocol differs from A12")
    candidate_settings = training_config.get("candidate_supervision")
    require(isinstance(candidate_settings, dict)
            and candidate_settings.get("enabled") is True
            and candidate_settings.get("negative_count") == 16
            and candidate_settings.get("loss_weight") == 2,
            "A29 candidate CE protocol differs from A12")
    require(expected == {"train": 194119, "val": 19423},
            "A29 full-training denominator is incomplete")
    require(isinstance(candidate_metadata, dict), "A29 candidate metadata was not independently loaded")
    require(isinstance(candidate_metadata_sha256, str) and len(candidate_metadata_sha256) == 64
            and not set(candidate_metadata_sha256) - set("0123456789abcdef"),
            "A29 candidate metadata SHA is missing")
    for name in ("raw_query_indices", "query_target_rows", "target_identity_2d"):
        require(name in candidate_metadata, f"A29 candidate metadata lacks {name}")
    raw_all = np.asarray(candidate_metadata["raw_query_indices"])
    rows_all = np.asarray(candidate_metadata["query_target_rows"])
    require(raw_all.dtype.kind in "iu" and rows_all.dtype.kind in "iu"
            and raw_all.ndim == rows_all.ndim == 1 and raw_all.size == expected["train"]
            and np.array_equal(raw_all, np.arange(expected["train"], dtype=raw_all.dtype)),
            "A29 candidate metadata raw-query mapping is incomplete")

    candidate_record = stage.get("candidate_training")
    require(isinstance(candidate_record, dict), "A29 candidate training order is missing")
    candidate_epochs = candidate_record.get("epochs")
    require(isinstance(candidate_epochs, list) and candidate_epochs, "A29 candidate epoch order is missing")
    first_candidate = next((row for row in candidate_epochs if row.get("epoch") == 1), None)
    require(isinstance(first_candidate, dict), "A29 candidate epoch-1 order is missing")
    first_batch_sizes = first_candidate.get("batch_sizes")
    require(isinstance(first_batch_sizes, list)
            and first_batch_sizes
            and all(type(size) is int and size > 0 for size in first_batch_sizes)
            and sum(first_batch_sizes) == expected["train"]
            and first_batch_sizes[0] == 128,
            "A29 candidate epoch-1 batch sizes are not the bound batch-128 order")
    order_path = directory / "candidate_training" / str(first_candidate.get("query_order_file"))
    require(order_path.is_file(), "A29 candidate epoch-1 query order file is missing")
    order_digest = sha256_file(order_path)
    require(order_digest == first_candidate.get("query_order_sha256"),
            "A29 candidate epoch-1 query order SHA differs from its receipt")
    hashes[str(order_path)] = order_digest
    order = np.load(order_path, allow_pickle=False)
    require(order.dtype == np.int64 and order.shape == (expected["train"],)
            and np.array_equal(np.sort(order), np.arange(expected["train"], dtype=np.int64)),
            "A29 candidate epoch-1 query order is not a full permutation")
    calibration_dir = directory / "inbatch_sigmoid_calibration"
    calibration_path = calibration_dir / "calibration.json"
    npz_path = calibration_dir / "first_train_batch.npz"
    require(calibration_path.is_file() and npz_path.is_file(), "A29 first-batch calibration artifacts are missing")
    calibration_digest = sha256_file(calibration_path)
    npz_digest = sha256_file(npz_path)
    hashes[str(calibration_path)] = calibration_digest
    hashes[str(npz_path)] = npz_digest
    receipt = json.loads(calibration_path.read_text(encoding="utf-8"))
    require(isinstance(receipt.get("batch_size"), int) and receipt["batch_size"] > 0,
            "A29 first-batch size is missing")
    batch_size = receipt["batch_size"]
    require(batch_size == first_batch_sizes[0],
            "A29 calibration batch is not the first observed candidate batch")
    expected_first_raw = order[:batch_size]
    raw_to_position = {int(raw): pos for pos, raw in enumerate(raw_all.tolist())}
    require(all(int(raw) in raw_to_position for raw in expected_first_raw),
            "A29 first-batch raw query is absent from candidate metadata")
    positions = np.asarray([raw_to_position[int(raw)] for raw in expected_first_raw], dtype=np.int64)
    target_rows = rows_all[positions]
    target_ids = np.asarray(candidate_metadata["target_identity_2d"], dtype=object)[target_rows]
    expected_mask = target_ids[:, None] == target_ids[None, :]
    require(expected_mask.dtype == np.bool_ and expected_mask.shape == (batch_size, batch_size),
            "A29 independently reconstructed identity mask is invalid")
    top_sigmoid = selection.get("inbatch_sigmoid")
    require(isinstance(top_sigmoid, dict)
            and top_sigmoid.get("loss") == configured_loss
            and top_sigmoid.get("settings") == model_settings,
            "A29 selection is missing its top-level objective binding")
    top_calibration = top_sigmoid.get("calibration")
    require(isinstance(top_calibration, dict)
            and top_calibration.get("path") == str(calibration_path.resolve())
            and top_calibration.get("sha256") == calibration_digest,
            "A29 selection does not bind its calibration receipt")
    calibration = audit_first_batch(
        npz_path,
        calibration_path,
        expected_raw_query_indices=expected_first_raw,
        expected_positive_mask=expected_mask,
        expected_scale=float(torch.exp(torch.tensor(
            math.log(1.0 / float(model_config["align"]["tau"])), dtype=torch.float32
        )).clamp(max=100.0).item()),
    )
    require(calibration.get("formal_ready") is True,
            "Independent A29 first-batch NumPy audit is not formal-ready")

    stages = selection.get("stages")
    require(isinstance(stages, dict), "A29 selection has no stage summaries")
    stage_reports = {}
    for name, summary in stages.items():
        sigmoid_summary = summary.get("inbatch_sigmoid") if isinstance(summary, dict) else None
        if sigmoid_summary is None:
            continue
        require(isinstance(sigmoid_summary, dict)
                and sigmoid_summary.get("loss") == configured_loss
                and sigmoid_summary.get("settings") == model_settings,
                f"A29 {name} stage objective binding is incomplete")
        records = sigmoid_summary.get("epochs")
        require(isinstance(records, list)
                and [record.get("epoch") for record in records] == list(range(1, summary.get("stop_epoch", 0) + 1)),
                f"A29 {name} epoch audit is incomplete")
        checked = []
        for record in records:
            require(isinstance(record, dict)
                    and isinstance(record.get("path"), str)
                    and isinstance(record.get("sha256"), str),
                    f"A29 {name} epoch record lacks its producer file binding")
            epoch_path = Path(record["path"]).resolve()
            require(epoch_path.is_file(), f"A29 {name} epoch JSON is missing")
            epoch_digest = sha256_file(epoch_path)
            require(epoch_digest == record["sha256"], f"A29 {name} epoch JSON SHA differs from selection")
            file_record = json.loads(epoch_path.read_text(encoding="utf-8"))
            expected_file_record = {key: value for key, value in record.items() if key not in ("path", "sha256")}
            require(file_record == expected_file_record, f"A29 {name} epoch JSON differs from selection record")
            hashes[str(epoch_path)] = epoch_digest
            require(record.get("stage") == name
                    and record.get("queries") == expected["train"]
                    and isinstance(record.get("batches"), int) and record["batches"] > 0
                    and isinstance(record.get("positive_pairs"), int) and record["positive_pairs"] >= record["queries"]
                    and isinstance(record.get("negative_pairs"), int) and record["negative_pairs"] >= 0
                    and record.get("bias_calibrated") is True,
                    f"A29 {name} epoch coverage or calibration flag is invalid")
            if name == "stage2":
                candidate_epoch = next((row for row in candidate_epochs
                                         if row.get("epoch") == record.get("epoch")), None)
                require(isinstance(candidate_epoch, dict),
                        f"A29 {name} epoch lacks candidate batch order")
                batch_sizes = candidate_epoch.get("batch_sizes")
                require(isinstance(batch_sizes, list)
                        and all(type(size) is int and size > 0 for size in batch_sizes)
                        and sum(batch_sizes) == expected["train"]
                        and record["batches"] == len(batch_sizes),
                        f"A29 {name} epoch batching differs from candidate order")
                pair_count = sum(size * size for size in batch_sizes)
                require(record["positive_pairs"] + record["negative_pairs"] == pair_count,
                        f"A29 {name} epoch pair count differs from candidate batches")
            for key in ("loss", "positive_loss", "negative_loss", "positive_count_mean", "bias_start", "bias_end", "scale"):
                value = record.get(key)
                require(isinstance(value, (int, float))
                        and math.isfinite(float(value)),
                        f"A29 {name} epoch has a non-finite {key}")
            for key in ("loss", "positive_loss", "negative_loss"):
                require(float(record[key]) >= 0.0,
                        f"A29 {name} epoch has a negative {key}")
            require(math.isclose(float(record["positive_count_mean"]),
                                 float(record["positive_pairs"]) / record["queries"],
                                 rel_tol=0.0, abs_tol=1e-12),
                    f"A29 {name} positive-count mean differs from its pair count")
            positive_loss = float(record["positive_loss"])
            negative_loss = float(record["negative_loss"])
            loss = float(record["loss"])
            # The producer rounds P32 + N32 to float32 before converting each
            # batch scalar to Python float and aggregating.  eps32*(|P|+|N|)
            # is a conservative magnitude-scaled bound for that addition.
            loss_rounding_bound = float(np.finfo(np.float32).eps) * (
                abs(positive_loss) + abs(negative_loss))
            require(abs(loss - (positive_loss + negative_loss)) <= loss_rounding_bound,
                    f"A29 {name} loss components exceed the float32 rounding bound")
            require(record["positive_count_min"] >= 1
                    and record["positive_count_max"] >= record["positive_count_min"],
                    f"A29 {name} positive-count range is invalid")
            checked.append({key: record[key] for key in (
                "epoch", "queries", "batches", "positive_pairs", "negative_pairs",
                "bias_start", "bias_end", "scale")})
        stage_reports[name] = checked
    require(stage_reports, "A29 selection has no sigmoid epoch audit")

    selected_checkpoint = directory / "best_model_stage2.pth"
    state = torch.load(selected_checkpoint, map_location="cpu", weights_only=True)
    require(isinstance(state, dict)
            and isinstance(state.get("inbatch_bias"), torch.Tensor)
            and state["inbatch_bias"].dtype == torch.float32
            and state["inbatch_bias"].shape == torch.Size([])
            and torch.isfinite(state["inbatch_bias"]).all()
            and isinstance(state.get("inbatch_bias_calibrated"), torch.Tensor)
            and state["inbatch_bias_calibrated"].dtype == torch.bool
            and state["inbatch_bias_calibrated"].shape == torch.Size([])
            and bool(state["inbatch_bias_calibrated"].item()) is True,
            "A29 selected checkpoint has no calibrated sigmoid bias state")
    stage2_summary = stages.get("stage2")
    require(isinstance(stage2_summary, dict) and isinstance(stage2_summary.get("best_epoch"), int),
            "A29 stage2 selection lacks best_epoch")
    stage2_records = stage_reports.get("stage2")
    require(stage2_records is not None, "A29 stage2 has no sigmoid epoch audit")
    best_epoch = stage2_summary["best_epoch"]
    best_record = next((row for row in stage2_records if row["epoch"] == best_epoch), None)
    require(best_record is not None, "A29 selected best_epoch lacks a sigmoid record")
    state_bias = float(state["inbatch_bias"].item())
    require(state_bias == float(best_record["bias_end"]),
            "A29 selected checkpoint bias differs from stage2 best-epoch bias")
    checkpoint_digest = sha256_file(selected_checkpoint)
    require(selection.get("checkpoint_sha256") == checkpoint_digest,
            "A29 selected checkpoint SHA differs from selection")
    hashes[str(selected_checkpoint)] = checkpoint_digest
    return {
        "state": "complete_a29_sigmoid_audit",
        "objective": configured_loss,
        "settings": model_settings,
        "first_batch": calibration,
        "first_batch_binding": {
            "source": "candidate_training_epoch1_query_order_and_metadata",
            "raw_query_indices": expected_first_raw.tolist(),
            "candidate_metadata_sha256": candidate_metadata_sha256,
            "query_order_sha256": order_digest,
        },
        "epoch_records": stage_reports,
        "selected_checkpoint": {
            "path": str(selected_checkpoint.resolve()),
            "sha256": checkpoint_digest,
            "bias_float32": state_bias,
            "best_epoch": best_epoch,
            "calibrated": True,
        },
    }


def audit_optimization_run(run, *, recovery_evidence_path=None):
    """Audit a completed runner-managed optimization run."""

    return _audit_optimization_run_core(run, recovery_evidence_path=recovery_evidence_path)


def _audit_optimization_run_core(run, *, recovery_evidence_path=None, derived_status_view=None):
    """Run the original scientific audit with an optional private status view.

    Normal callers still read and fingerprint the runner's ``status.json``.
    The A35 completion adapter may provide a derived in-memory view only after
    independently validating its dispatch and guard receipts; that view is
    deliberately not added to the artifact fingerprint map as if it were a
    runner-written file.
    """
    run = Path(run).resolve()
    hashes = {}

    def fingerprint(path, expected=None):
        path = Path(path)
        digest = sha256_file(path)
        require(expected is None or digest == expected, f"Input fingerprint mismatch: {path}")
        hashes[str(path)] = digest
        return digest

    def read_json(path):
        fingerprint(path)
        return json.loads(Path(path).read_text())

    if derived_status_view is None:
        status = read_json(run / "status.json")
    else:
        require(recovery_evidence_path is None,
                "Derived status views cannot be combined with failed-run recovery")
        require(isinstance(derived_status_view, dict), "Derived status view must be an in-memory mapping")
        status = dict(derived_status_view)
    complete = status["state"] == "complete" and all(row["state"] == "complete" for row in status["stages"])
    if complete:
        require(recovery_evidence_path is None, "Recovery authorization is only valid for a failed run")
    else:
        require(recovery_evidence_path is not None,
                "Optimization run is not complete; refusing a completion audit")
        from SpecEmbedding.utils.optimization_audit_recovery import validate_recovery_evidence

        validate_recovery_evidence(run, recovery_evidence_path)
    require([row["name"] for row in status["stages"]] in (
        ["import_v15", "prepare_validation", "baseline_validation", "alignment42"],
        ["import_v15", "import_validation", "baseline_validation", "alignment42"],
        ["import_v15", "import_validation", "import_spectrum_pretraining", "baseline_validation", "alignment42"],
        ["prepare_v15", "prepare_validation", "baseline_validation", "alignment42"],
        ["import_v15", "import_validation", "spectrum_pretraining", "audit_spectrum_pretraining", "baseline_validation", "alignment42"]),
        "Unexpected optimization stages")
    manifest = read_json(run / "inputs_and_commands.json")
    audit_versions = {name: version(name) for name in ("torch", "torchmetrics")}
    require(audit_versions["torch"] == manifest["runtime_versions"]["torch"] and audit_versions["torchmetrics"] == "1.8.2",
            "Audit sorting dependencies differ from the pinned evaluation protocol")
    runtime_path = run / "runtime_params.yaml"
    fingerprint(runtime_path, status["runtime_config_sha256"])
    runtime = yaml.safe_load(runtime_path.read_text())
    require(runtime == manifest["runtime_config"], "Runtime configuration differs from preflight")
    fingerprint(manifest["source_config"], manifest["source_config_sha256"])
    for item in manifest["inputs"].values():
        fingerprint(item["path"], item["sha256"])
    settings, fulltrain = runtime["train"]["align"], runtime["fulltrain"]
    counts, exclusions = fulltrain["expected_counts"], fulltrain["exclude_val_query_indices"]
    expected = {"train": counts["train"], "val": counts["val"] - len(exclusions)}
    index_path = run / "validation" / "mass_val_topk256.pt"
    index = load_validation_index(index_path, run / "data" / "MassSpecGym", counts, exclusions, runtime["data"]["tokenizer"])
    index_sha = fingerprint(index_path, status["stages"][1]["audit"]["sha256"])
    if status["stages"][1]["name"] == "import_validation":
        prepared = manifest.get("prepared_validation")
        require(isinstance(prepared, dict), "Missing prepared validation input provenance")
        imported = status["stages"][1].get("imported_validation")
        require(imported == {**prepared, "path": str(index_path)} and prepared["sha256"] == index_sha,
                "Imported validation index differs from the pinned source")
        require(manifest["inputs"].get("prepared_validation_index") == {
                    "path": prepared["path"], "sha256": index_sha}
                and manifest["inputs"].get("prepared_validation_receipt") == {
                    "path": str(Path(prepared["path"]).with_suffix('.json')), "sha256": prepared["receipt_sha256"]},
                "Prepared validation input files differ from preflight")
        fingerprint(index_path.with_suffix('.json'), prepared["receipt_sha256"])
    else:
        require("prepared_validation" not in manifest, "Prepared validation was not imported")
    directory = run / "alignment42_topk256"
    selection = read_json(directory / "alignment_selection.json")
    fingerprint(directory / "best_model_stage2.pth", selection["checkpoint_sha256"])
    fingerprint(run / "data" / "MassSpecGym" / "dataset_manifest.json", index["dataset_manifest_sha256"])
    audit, stage = selection["fulltrain_audit"], selection["stages"]["stage2"]
    require(selection["training_config"] == settings and selection["model_config"] == runtime["model"], "Selected model/config mismatch")
    require(selection.get("config_snapshot", {}).get("augmentation") == runtime["augmentation"],
            "Training augmentation configuration differs from preflight")
    require(selection["seed"] == fulltrain["v15"]["alignment_seed"] == 42 and selection["device"] == manifest["device"]
            and selection["device"].startswith("cuda:") and selection["exclude_val_query_indices"] == exclusions,
            "Selected seed/device/exclusions mismatch")
    require(selection["validation_index"]["sha256"] == index_sha, "Training used another validation index")
    require(audit["formal_fulltrain"] and audit["dataset_version"] == "1.5" and audit["expected_epoch_counts"] == expected
            and audit["dataset_manifest_sha256"] == index["dataset_manifest_sha256"]
            and audit["input_outputs"] == index["dataset_outputs"], "Training input/coverage mismatch")
    require(len(audit["epochs"]) == stage["stop_epoch"], "Training epoch count mismatch")
    if manifest["git_commit"] == LEGACY_A01_COMMIT:
        # This immutable A01 version predates both fields and only implements random batching.
        require("batching" not in settings and "training_batching" not in audit, "Unexpected sampler fields in A01")
        batching = "random"
    else:
        batching = settings["batching"]
        require(audit["training_batching"] == batching, "Training batching mismatch")
    for number, record in enumerate(audit["epochs"], 1):
        require({key: record[key] for key in ("stage", "epoch", "train", "val")}
                == {"stage": "stage2", "epoch": number, **expected}, "Incomplete full-spectrum epoch")
        if batching == "mass_blocks":
            b = record["batching"]
            require(b["scheme"] == batching and b["epoch"] == number and b["seed"] == selection["seed"]
                    and b["queries"] == b["unique_queries"] == expected["train"] and b["batch_size"] == settings["batch_size"]
                    and b["block_size"] == settings["mass_block_size"]
                    and all(len(b[key]) == 64 and all(c in "0123456789abcdef" for c in b[key]) for key in ("mass_sha256", "order_sha256")),
                    "Invalid mass batching coverage/configuration receipt")
        else:
            require(batching == "random" and "batching" not in record, "Unexpected training batch audit")
    from SpecEmbedding.utils.candidate_training import audit_candidate_training, candidate_source_inputs
    candidate_path = run / "candidate_training_input.json"
    from SpecEmbedding.utils.fingerprint_alignment_inputs import (
        audit_model_fingerprint_inputs,
        audit_pinned_fingerprint_input,
    )
    fingerprint_report, fingerprint_hashes = audit_model_fingerprint_inputs(
        manifest, selection, run / 'data/MassSpecGym', index_path)
    hashes.update(fingerprint_hashes)
    metadata, metadata_receipts, metadata_hashes = audit_model_spectrum_metadata(
        manifest, selection, run / 'data/MassSpecGym', index)
    hashes.update(metadata_hashes)
    condition_metadata, condition_receipts, condition_hashes = audit_model_spectrum_conditions(
        manifest, selection, run / 'data/MassSpecGym', index)
    hashes.update(condition_hashes)
    condition_initialization, condition_initialization_hashes = audit_condition_initialization(run, selection)
    hashes.update(condition_initialization_hashes)
    candidate_input = candidate_path if candidate_path.exists() else None
    candidate_fingerprint = ({"path": str(candidate_path), "sha256": fingerprint(candidate_path)}
                             if candidate_input is not None else None)
    candidate_metadata_for_a29 = None
    candidate_metadata_sha_for_a29 = None
    require(selection.get("candidate_training_input") == candidate_fingerprint,
            "Candidate training receipt differs from the actual training input")
    a29_tagged = (
        selection.get("model_config", {}).get("inbatch_sigmoid") is not None
        or selection.get("training_config", {}).get("inbatch_loss") == "positive_mean_sigmoid"
    )
    if candidate_input is not None:
        receipt = json.loads(candidate_path.read_text())
        require(receipt == manifest.get("candidate_training_input")
                and status.get("candidate_training_input_sha256") == candidate_fingerprint["sha256"],
                "Candidate training input differs from preflight/status")
        require(all(manifest["inputs"].get(name) == item for name, item in candidate_source_inputs(receipt).items()),
                "Candidate sources differ from the pinned manifest")
    else:
        require("candidate_training_input" not in manifest and "candidate_training_input_sha256" not in status,
                "Missing candidate input from a pinned run")
    score_pool_settings = settings.get("score_pool_training")
    score_pool_enabled = isinstance(score_pool_settings, dict) and score_pool_settings.get("enabled")
    score_pool_report = None
    candidate_report, candidate_hashes = audit_candidate_training(
        directory, stage, candidate_input, settings.get("candidate_supervision"), selection["seed"],
        settings["batch_size"], run / "data" / "MassSpecGym", counts, exclusions,
        fingerprint_cache=selection.get('training_fingerprint_cache'),
        graph_fingerprint=selection['model_config'].get('type', 'gine') == 'gine_fingerprint',
        **({} if metadata is None else {'spectrum_metadata': metadata['train']}),
        **({} if condition_metadata is None else {'spectrum_condition_metadata': condition_metadata['train']}),
        selection=selection,
        manifest=manifest,
        **({
            "score_pool_settings": score_pool_settings,
            "score_pool_input_path": run / "score_pool_training_input.json",
            "status": status,
            "runtime_config_path": runtime_path,
            "runtime_config_sha256": status["runtime_config_sha256"],
            "tokenizer_config": runtime["data"]["tokenizer"],
        } if score_pool_enabled else {}),
    )
    if score_pool_enabled:
        score_pool_report = candidate_report
        candidate_report = score_pool_report["candidate_training"]
    hashes.update(candidate_hashes)
    if candidate_input is not None and a29_tagged:
        # The candidate audit above has already verified the source without
        # exposing its in-memory index.  Read only the audited pickle here so
        # the A29 first-batch mask can be rebuilt from source identities rather
        # than accepted from a producer-declared binding.
        candidate_provenance = receipt.get("provenance")
        require(isinstance(candidate_provenance, dict)
                and isinstance(candidate_provenance.get("path"), str)
                and isinstance(candidate_provenance.get("sha256"), str),
                "Candidate input provenance is incomplete for A29 mask reconstruction")
        candidate_metadata_path = Path(candidate_provenance["path"]).resolve()
        candidate_metadata_sha_for_a29 = fingerprint(
            candidate_metadata_path, candidate_provenance["sha256"])
        with candidate_metadata_path.open("rb") as handle:
            candidate_metadata_for_a29 = pickle.load(handle)
    target_cache, auxiliary_weight, target_hashes = audit_model_spectrum_targets(
        manifest, selection, run / 'data/MassSpecGym')
    hashes.update(target_hashes)
    auxiliary_report, auxiliary_hashes = audit_spectrum_auxiliary_training(directory, stage, target_cache, auxiliary_weight)
    hashes.update(auxiliary_hashes)
    from SpecEmbedding.utils.spectrum_pretraining import audit_optimization_pretraining
    initialization, initialization_hashes = audit_optimization_pretraining(run, manifest, selection, status)
    hashes.update(initialization_hashes)
    baseline_receipt = read_json(run / "baseline_validation" / "metrics.json")
    checkpoint_model = manifest.get('checkpoint_model')
    if fingerprint_report is not None:
        require(checkpoint_model is not None, 'Fingerprint optimization requires independently bound baseline construction')
    attention_pool = 'attention_pool' in selection['model_config'].get('spec_encoder', {})
    if attention_pool:
        require(checkpoint_model is not None, 'Attention pooling requires independently bound baseline construction')
    if metadata is not None:
        require(checkpoint_model is not None, 'Adduct conditioning requires independently bound baseline construction')
    if condition_metadata is not None:
        require(checkpoint_model is not None,
                'Global spectrum conditioning requires independently bound baseline construction')
    if target_cache is not None:
        require(checkpoint_model is not None, 'Spectrum auxiliary requires independently bound baseline construction')
    graph_context = 'graph_global_context' in selection['model_config']
    if graph_context:
        require(checkpoint_model is not None, 'Graph context requires independently bound baseline construction')
        require(candidate_input is not None and settings.get('candidate_supervision', {}).get('enabled') is True
                and candidate_report.get('state') == 'verified_full_candidate_replay',
                'Graph context requires audited full candidate supervision')
    if (fingerprint_report is not None or attention_pool or metadata is not None or condition_metadata is not None or graph_context
            or target_cache is not None or initialization is not None):
        from SpecEmbedding.utils.formal_alignment import load_formal_alignment
        restored, _, _ = load_formal_alignment(directory / 'best_model_stage2.pth', torch.device('cpu'),
                              dataset_outputs=index['dataset_outputs'], dataset_manifest_sha256=index['dataset_manifest_sha256'],
                              tokenizer_config=runtime['data']['tokenizer'], expected_counts=expected, exclusions=exclusions)
        if graph_context or condition_metadata is not None or target_cache is not None:
            for record in stage['pareto_frontier']:
                checkpoint = directory / f"candidate_stage2_epoch{record['epoch']:03d}.pth"
                fingerprint(checkpoint)
                restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
                require(sha256_file(checkpoint) == hashes[str(checkpoint)], 'Candidate changed during reload')
    require(baseline_receipt.get('checkpoint_model') == checkpoint_model,
            'Baseline model construction differs from preflight')
    if checkpoint_model is not None:
        from SpecEmbedding.utils.formal_alignment import read_formal_alignment_checkpoint
        parent_selection, verified_model = read_formal_alignment_checkpoint(
            manifest['inputs']['baseline_checkpoint']['path'], dataset_outputs=index['dataset_outputs'],
            dataset_manifest_sha256=index['dataset_manifest_sha256'], tokenizer_config=runtime['data']['tokenizer'],
            expected_counts=expected, exclusions=exclusions,
        )
        require(verified_model == checkpoint_model, 'Baseline model or shared protocol changed since preflight')
    baseline_metadata = manifest.get('baseline_spectrum_metadata')
    require(baseline_receipt.get('spectrum_metadata') == baseline_metadata, 'Baseline adduct metadata differs from preflight')
    baseline_adduct_settings = adduct_model_settings(checkpoint_model['model_config']) if checkpoint_model is not None else None
    require((baseline_adduct_settings is not None) == (baseline_metadata is not None),
            'Baseline adduct model and fixed inputs disagree')
    if baseline_metadata is not None:
        require(parent_selection.get('spectrum_metadata') == baseline_metadata, 'Baseline adduct checkpoint source changed')
        files = spectrum_metadata_files(baseline_metadata, 'baseline_spectrum_metadata')
        require(all(manifest['inputs'].get(name) == item for name, item in files.items()),
                'Baseline adduct input files differ from preflight')
        _, observed = load_spectrum_metadata(run / 'data/MassSpecGym', baseline_metadata['train']['directory'],
            counts=counts, exclusions=exclusions, tokenizer_config=runtime['data']['tokenizer'],
            settings=baseline_adduct_settings, index=index)
        require(observed == baseline_metadata, 'Baseline adduct input changed')
        for item in files.values():
            fingerprint(item['path'], item['sha256'])
    baseline_condition = manifest.get('baseline_spectrum_condition_metadata')
    require(baseline_receipt.get('spectrum_condition_metadata') == baseline_condition,
            'Baseline global spectrum condition metadata differs from preflight')
    baseline_condition_settings = (condition_model_settings(checkpoint_model['model_config'])
                                   if checkpoint_model is not None else None)
    require((baseline_condition_settings is not None) == (baseline_condition is not None),
            'Baseline global spectrum condition model and fixed inputs disagree')
    if baseline_condition is not None:
        require(checkpoint_model is not None
                and parent_selection.get('spectrum_condition_metadata') == baseline_condition,
                'Baseline global spectrum condition checkpoint source changed')
        files = condition_metadata_files(baseline_condition, 'baseline_spectrum_condition_metadata')
        require(all(manifest['inputs'].get(name) == item for name, item in files.items()),
                'Baseline global spectrum condition input files differ from preflight')
        observed = {}
        for split in ('train', 'val'):
            observed[split] = load_spectrum_condition_cache(
                run / 'data/MassSpecGym', baseline_condition[split]['directory'], split,
                expected_counts=counts, exclusions=exclusions, tokenizer_config=runtime['data']['tokenizer'],
                settings=baseline_condition_settings, index=index if split == 'val' else None)
        require({split: item.provenance for split, item in observed.items()} == baseline_condition,
                'Baseline global spectrum condition input changed')
        for item in files.values():
            fingerprint(item['path'], item['sha256'])
    baseline_fingerprint = manifest.get('baseline_fingerprint_input')
    baseline_fingerprint_cache = baseline_fingerprint['cache'] if baseline_fingerprint is not None else None
    if checkpoint_model is not None:
        require((checkpoint_model['model_type'] in ('fingerprint', 'gine_fingerprint')) == (baseline_fingerprint is not None),
                'Baseline model type and fixed fingerprint inputs disagree')
    require(baseline_receipt.get('validation_fingerprint_cache') == baseline_fingerprint_cache,
            'Baseline fingerprint cache differs from preflight')
    if baseline_fingerprint is not None:
        require(checkpoint_model is not None and checkpoint_model['model_type'] in ('fingerprint', 'gine_fingerprint')
                and parent_selection.get('validation_fingerprint_cache') == baseline_fingerprint_cache,
                'Baseline fingerprint inputs differ from its own selected model')
        hashes.update(audit_pinned_fingerprint_input(
            baseline_fingerprint, 'baseline_fingerprint', manifest, run / 'data/MassSpecGym', runtime,
            settings=baseline_fingerprint_cache['provenance']['options']))
    require(baseline_receipt["index_sha256"] == index_sha and baseline_receipt["protocol"] == PROTOCOL
            and baseline_receipt["checkpoint_sha256"] == manifest["inputs"]["baseline_checkpoint"]["sha256"], "Baseline provenance mismatch")
    baseline_path = run / "baseline_validation" / "baseline_epoch000.pt"
    graph_receipt = manifest.get('validation_graph_cache')
    fingerprint_model = runtime['model'].get('type', 'gine') == 'fingerprint'
    baseline_fingerprint_model = checkpoint_model is not None and checkpoint_model['model_type'] == 'fingerprint'
    require(selection.get('validation_graph_cache') == (None if fingerprint_model else graph_receipt)
            and baseline_receipt.get('validation_graph_cache') == (None if baseline_fingerprint_model else graph_receipt),
            'Validation graph cache differs between preflight, training and baseline')
    graph_fingerprint = None
    if graph_receipt is not None:
        _, verified_graph = load_validation_graph_cache(index_path, index, graph_receipt['directory'])
        require(verified_graph == graph_receipt, 'Validation graph cache changed since preflight')
        graph_fingerprint = {key: graph_receipt[key] for key in ('directory', 'manifest_sha256', 'audit_sha256')}
        graph_files = {entry['filename']: entry['sha256'] for entry in graph_receipt['files'].values()}
        graph_files.update({'manifest.json': graph_receipt['manifest_sha256'], 'audit.json': graph_receipt['audit_sha256']})
        for name, digest in graph_files.items():
            path = Path(graph_receipt['directory']) / name
            require(manifest['inputs'].get(f'validation_graph_{name}') == {'path': str(path), 'sha256': digest},
                    'Graph cache file was not pinned in preflight')
            fingerprint(path, digest)
    baseline = audit_snapshot(baseline_path, index, expected_graph_cache=None if baseline_fingerprint_model else graph_fingerprint,
                              expected_fingerprint_cache=baseline_fingerprint_cache,
                              expected_spectrum_metadata=None if baseline_metadata is None else baseline_metadata['val'],
                              expected_spectrum_condition_metadata=(
                                  None if baseline_condition is None else baseline_condition['val']))
    fingerprint(baseline_path)
    require(all(math.isclose(baseline[key], baseline_receipt["metrics"][key], rel_tol=0, abs_tol=1e-12) for key in baseline),
            "Baseline receipt metrics mismatch")
    report = audit_trajectory(directory, index, stage, baseline, expected_attention_pool=attention_pool,
                              expected_graph_context=graph_context,
                              expected_spectrum_auxiliary=target_cache is not None,
                              expected_graph_cache=None if fingerprint_model else graph_fingerprint,
                              expected_fingerprint_cache=selection.get('validation_fingerprint_cache'),
                              expected_spectrum_metadata=None if metadata_receipts is None else metadata_receipts['val'],
                              expected_spectrum_condition_metadata=(
                                  None if condition_receipts is None else condition_receipts['val']))
    a29_report = _audit_a29_sigmoid_run(
        run, selection, expected, directory, stage, hashes,
        candidate_metadata_for_a29, candidate_metadata_sha_for_a29,
    )
    continuation_report = None
    continuation_settings = settings.get("parent_initialization")
    if isinstance(continuation_settings, dict) and continuation_settings.get("enabled") is True:
        candidate_metadata_sha_for_continuation = None
        candidate_metadata_for_continuation = candidate_metadata_for_a29
        if candidate_input is not None:
            provenance = receipt.get("provenance")
            if isinstance(provenance, dict):
                candidate_metadata_sha_for_continuation = provenance.get("sha256")
                if candidate_metadata_for_continuation is None:
                    candidate_metadata_path = Path(provenance.get("path", "")).resolve()
                    require(candidate_metadata_path.is_file(),
                            "Continuation candidate metadata is missing")
                    require(fingerprint(candidate_metadata_path, candidate_metadata_sha_for_continuation),
                            "Continuation candidate metadata changed before first-batch audit")
                    with candidate_metadata_path.open("rb") as handle:
                        candidate_metadata_for_continuation = pickle.load(handle)
        continuation_report, continuation_hashes = audit_continuation_run(
            directory,
            selection,
            settings,
            expected_model_config=selection.get("model_config"),
            expected_parent_checkpoint_sha256=A12_CHECKPOINT_SHA256,
            expected_parent_selection_sha256=A12_SELECTION_SHA256,
            expected_candidate_metadata_sha256=candidate_metadata_sha_for_continuation,
            expected_candidate_metadata=candidate_metadata_for_continuation,
            expected_teacher_checkpoints=(A12_CHECKPOINT_SHA256, A22_CHECKPOINT_SHA256),
            expected_teacher_selection_shas=(A12_SELECTION_SHA256, A22_SELECTION_SHA256),
            expected_train_queries=expected["train"],
            expected_candidate_width=256,
        )
        hashes.update(continuation_hashes)
        from SpecEmbedding.utils.formal_alignment import load_formal_alignment
        _, _, continuation_formal_receipt = load_formal_alignment(
            directory / "best_model_stage2.pth", torch.device("cpu"),
            dataset_outputs=index["dataset_outputs"],
            dataset_manifest_sha256=index["dataset_manifest_sha256"],
            tokenizer_config=runtime["data"]["tokenizer"],
            expected_counts=expected, exclusions=exclusions,
        )
        continuation_report["formal_checkpoint_receipt"] = continuation_formal_receipt
    report['validation_graph_cache'] = graph_receipt
    resource_report, resource_hashes = audit_resource_profiles(directory, stage, expected, selection["device"])
    report["resource_measurements"] = resource_report
    report["candidate_training"] = candidate_report
    if score_pool_report is not None:
        report["score_pool_training"] = score_pool_report
    if fingerprint_report is not None:
        report['fingerprint_inputs'] = fingerprint_report
    if metadata_receipts is not None:
        report['spectrum_metadata'] = metadata_receipts
    if condition_receipts is not None:
        report['spectrum_condition_metadata'] = condition_receipts
    if condition_initialization is not None:
        report['spectrum_condition_initialization'] = condition_initialization
    if auxiliary_report is not None:
        report['spectrum_auxiliary'] = auxiliary_report
    if initialization is not None:
        report['spectrum_initialization'] = initialization
    if a29_report is not None:
        report['inbatch_sigmoid'] = a29_report
    if continuation_report is not None:
        report["candidate_continuation"] = continuation_report
    hashes.update(resource_hashes)
    report["artifact_sha256"].update(hashes)
    report.update(run=str(run), source_commit=manifest["git_commit"], protocol=PROTOCOL,
                  audit_versions=audit_versions,
                  full_epoch_counts=expected, training_batching=batching, baseline_metrics={key: baseline[key] for key in METRICS},
                  tolerance_raw=TOLERANCE, state="complete_validation_audit", test_evaluated_by_this_audit=False,
                  limits=["Saved-score CPU verification; not new model inference or an official-loader test result.",
                          "Comparison tolerances are engineering decisions, not statistical significance.",
                          "Loss-based selection is compared within the observed trajectory, not a counterfactual rerun.",
                          "Incumbent eligibility is advisory; no checkpoint, queue or paper is changed."])
    return report


def _audit_weight_averaged_snapshot(path, index, expected_index, state_sha, *, kind, epoch, artifact):
    """Check the saved mean validation payload and every binding it carries."""

    from SpecEmbedding.utils.retrieval_validation import tensor_sha256

    payload = torch.load(path, map_location="cpu", weights_only=False)
    require(isinstance(payload, dict), f"Validation artifact is not a mapping: {path}")
    require(payload.get("protocol") == index["protocol"] == PROTOCOL,
            f"Validation protocol mismatch: {path}")
    require(payload.get("validation_index_binding") == expected_index,
            f"Validation index binding mismatch: {path}")
    expected_model_binding = {
        "state_tensor_sha256": state_sha,
        "checkpoint_kind": kind,
        "epoch": epoch,
        "artifact": artifact,
    }
    require(payload.get("model_state_binding") == expected_model_binding,
            f"Mean model-state binding mismatch: {path}")
    raw_query_indices = payload.get("raw_query_indices")
    scores, ranks = payload.get("scores"), payload.get("ranks")
    require(list(raw_query_indices) == list(index["raw_query_indices"]),
            f"Validation query order mismatch: {path}")
    require(isinstance(scores, torch.Tensor) and isinstance(ranks, torch.Tensor)
            and scores.dtype == torch.float32 and ranks.dtype == torch.int64
            and tuple(scores.shape) == tuple(index["candidate_indices"].shape)
            and tuple(ranks.shape) == (len(index["raw_query_indices"]),),
            f"Validation score/rank shape mismatch: {path}")
    retrieval = payload.get("retrieval_binding")
    require(isinstance(retrieval, dict)
            and retrieval.get("queries") == len(index["raw_query_indices"])
            and retrieval.get("raw_query_indices_sha256") == tensor_sha256(raw_query_indices)
            and retrieval.get("raw_query_indices_sha256") == tensor_sha256(index["raw_query_indices"])
            and retrieval.get("candidate_indices_sha256") == tensor_sha256(index["candidate_indices"])
            and retrieval.get("positive_mask_sha256") == tensor_sha256(index["positive_mask"])
            and retrieval.get("scores_sha256") == tensor_sha256(scores)
            and retrieval.get("ranks_sha256") == tensor_sha256(ranks),
            f"Validation retrieval binding mismatch: {path}")
    require(payload.get("metrics", {}).get("queries") == len(index["raw_query_indices"]),
            f"Validation metric query count mismatch: {path}")
    return payload


def _verify_weight_averaged_selected_checkpoint(path, expected_state_sha, expected_file_sha):
    """Load the real selected checkpoint; self-reported mean digests are insufficient."""

    from SpecEmbedding.utils.weight_averaging import state_tensor_sha256

    path = Path(path)
    require(sha256_file(path) == expected_file_sha, "Selected checkpoint file fingerprint mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and state_tensor_sha256(state) == expected_state_sha,
            "Selected checkpoint is not the recorded fixed-window mean state")
    return state


def audit_weight_averaged_optimization_run(run):
    """Audit a completed A23 full run and its fixed rolling mean contract.

    The ordinary optimization audit remains the source of truth for the run
    contract, candidate replay, trajectory, selected checkpoint, validation
    index and resources.  This wrapper adds only the A23-specific evidence:
    the five-state window, the independently expected model parameter set,
    and a CPU reconstruction of the seed-42 fresh initialization.
    """

    run = Path(run).resolve()
    report = audit_optimization_run(run)
    require(report.get("state") == "complete_validation_audit"
            and report.get("test_evaluated_by_this_audit") is False,
            "Underlying optimization audit is incomplete or outside validation scope")
    bridge_path = run / "a23_bridge_preflight.json"
    require(bridge_path.is_file(), "A23 formal run has no bridge-level preflight receipt")
    bridge = json.loads(bridge_path.read_text(encoding="utf-8"))
    parent = bridge.get("parent")
    require(isinstance(parent, dict)
            and isinstance(parent.get("root"), str)
            and isinstance(parent.get("selection"), str)
            and parent.get("selection_sha256") == A12_SELECTION_SHA256
            and isinstance(parent.get("checkpoint"), str)
            and parent.get("checkpoint_sha256") == A12_CHECKPOINT_SHA256
            and isinstance(parent.get("a12_audit"), str)
            and parent.get("a12_audit_sha256") == A12_AUDIT_SHA256
            and isinstance(parent.get("a12_decision"), str)
            and parent.get("a12_decision_sha256") == A12_DECISION_SHA256,
            "A23 bridge does not bind the exact audited A12 parent")
    parent_root = Path(parent["root"]).resolve()
    parent_selection_path = Path(parent["selection"]).resolve()
    parent_checkpoint_path = Path(parent["checkpoint"]).resolve()
    parent_audit_path = Path(parent["a12_audit"]).resolve()
    parent_decision_path = Path(parent["a12_decision"]).resolve()
    require(parent_selection_path.is_file() and parent_checkpoint_path.is_file()
            and parent_audit_path.is_file() and parent_decision_path.is_file()
            and sha256_file(parent_audit_path) == A12_AUDIT_SHA256
            and sha256_file(parent_decision_path) == A12_DECISION_SHA256,
            "Pinned A12 audit or decision fingerprint changed")
    a12_audit = json.loads(parent_audit_path.read_text(encoding="utf-8"))
    a12_decision = json.loads(parent_decision_path.read_text(encoding="utf-8"))
    a12_final = a12_decision.get("decisions", {}).get("a12", {})
    require(a12_audit.get("run") == str(parent_root)
            and a12_audit.get("state") == "complete_validation_audit"
            and a12_audit.get("selected_epoch") == 22
            and a12_audit.get("full_epoch_counts") == {"train": 194119, "val": 19423}
            and a12_audit.get("test_evaluated_by_this_audit") is False
            and a12_final.get("promoted") is True
            and a12_final.get("run") == str(parent_root)
            and a12_final.get("selected_epoch") == 22
            and a12_final.get("checkpoint_sha256") == A12_CHECKPOINT_SHA256
            and a12_final.get("selection_sha256") == A12_SELECTION_SHA256
            and a12_final.get("audit") == str(parent_audit_path)
            and a12_final.get("audit_sha256") == A12_AUDIT_SHA256
            and a12_final.get("test_used") is False,
            "Pinned A12 audit/decision is incomplete or out of scope")
    manifest_path = run / "inputs_and_commands.json"
    runtime_path = run / "runtime_params.yaml"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    require(manifest.get("runtime_config") == runtime,
            "A23 runtime configuration differs from the formal child manifest")
    runtime_versions = manifest.get("runtime_versions", {})
    require(runtime_versions.get("python") == sys.version,
            "A23 runtime Python version differs from its formal receipt")
    for package in ("torch", "torchmetrics", "torch-geometric", "rdkit", "matchms"):
        require(runtime_versions.get(package) == version(package),
                f"A23 runtime package version differs: {package}")
    baseline_input = manifest.get("inputs", {}).get("baseline_checkpoint")
    require(baseline_input == {
        "path": str(parent_checkpoint_path),
        "sha256": A12_CHECKPOINT_SHA256,
    }, "A23 child manifest does not bind the selected A12 checkpoint")
    parent_selection = json.loads(parent_selection_path.read_text(encoding="utf-8"))
    require(parent_selection.get("checkpoint_sha256") == A12_CHECKPOINT_SHA256
            and parent_selection.get("selection_sha256", A12_SELECTION_SHA256) == A12_SELECTION_SHA256,
            "A12 selected parent receipt is not the pinned selection")
    require(parent_selection_path.parent == parent_root / "alignment42_topk256"
            and sha256_file(parent_selection_path) == A12_SELECTION_SHA256
            and sha256_file(parent_checkpoint_path) == A12_CHECKPOINT_SHA256,
            "A12 selected parent artifact changed after bridge preflight")
    settings = runtime.get("train", {}).get("align")
    require(isinstance(settings, dict), "A23 runtime has no alignment training configuration")
    require(runtime.get("fulltrain", {}).get("expected_counts") == EXPECTED_FULL_COUNTS
            and runtime.get("fulltrain", {}).get("exclude_val_query_indices") == EXPECTED_EXCLUSIONS
            and runtime.get("fulltrain", {}).get("v15", {}).get("alignment_seed") == 42,
            "A23 runtime is not the original full v1.5 protocol")
    simulation_subset = runtime.get("simulation_subset")
    require(not (isinstance(simulation_subset, dict) and simulation_subset.get("enabled", False)),
            "A23 formal audit cannot accept a simulation subset")
    candidate_settings = settings.get("candidate_supervision")
    require(candidate_settings == {
        "enabled": True, "negative_count": 16, "loss_weight": 2,
        "pool_cache_size": 128, "graph_cache_size": 10000,
    }, "A23 candidate CE settings differ from audited A12")
    require(settings.get("batch_size") == 128 and settings.get("batching") == "mass_blocks"
            and settings.get("mass_block_size") == 32 and settings.get("epochs_stage2") == 100
            and settings.get("patience") == 5 and settings.get("lr") == 1e-4
            and settings.get("weight_decay") == 1e-4 and settings.get("num_workers") == 4
            and settings.get("metric_for_best") == "validation_top1_then_mrr",
            "A23 runtime changed the registered full-training recipe")
    selection_path = run / "alignment42_topk256" / "alignment_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    require(selection.get("training_config") == runtime.get("train", {}).get("align")
            and selection.get("model_config") == runtime.get("model"),
            "A23 selection does not bind the actual formal runtime recipe")
    config_snapshot = selection.get("config_snapshot")
    require(isinstance(config_snapshot, dict)
            and config_snapshot.get("augmentation") == runtime.get("augmentation")
            and config_snapshot.get("data", {}).get("tokenizer") == runtime.get("data", {}).get("tokenizer"),
            "A23 selection snapshot changed augmentation or tokenizer inputs")
    a12_runtime_path = parent_root / "runtime_params.yaml"
    require(a12_runtime_path.is_file(), "A12 parent runtime configuration is missing")
    a12_runtime = yaml.safe_load(a12_runtime_path.read_text(encoding="utf-8"))
    require(runtime.get("model") == a12_runtime.get("model")
            and runtime.get("augmentation") == a12_runtime.get("augmentation")
            and runtime.get("data", {}).get("tokenizer") == a12_runtime.get("data", {}).get("tokenizer"),
            "A23 changed the audited A12 model, augmentation, or tokenizer recipe")
    require(selection.get("model_config") == parent_selection.get("model_config"),
            "A23 selected model differs from the pinned A12 model")
    a12_settings = dict(a12_runtime["train"]["align"])
    current_settings = dict(runtime["train"]["align"])
    current_settings.pop("weight_averaging", None)
    for recipe in (a12_settings, current_settings):
        if isinstance(recipe.get("score_pool_training"), dict) and not recipe["score_pool_training"].get("enabled", False):
            recipe.pop("score_pool_training")
    require(current_settings == a12_settings,
            "A23 changed an A12 scientific alignment setting beyond fixed averaging")
    fulltrain = selection.get("fulltrain_audit")
    require(isinstance(fulltrain, dict)
            and fulltrain.get("formal_fulltrain") is True
            and fulltrain.get("formal_profile") is not True
            and fulltrain.get("simulation_subset") is None
            and fulltrain.get("expected_epoch_counts") == {"train": 194119, "val": 19423},
            "A23 selection is not the original full-training protocol")
    index_path = run / "validation" / "mass_val_topk256.pt"
    index_binding = selection.get("validation_index")
    require(index_binding == {"path": str(index_path), "sha256": sha256_file(index_path)},
            "A23 selected validation index binding is stale")
    index = load_validation_index(index_path, run / "data" / "MassSpecGym", EXPECTED_FULL_COUNTS,
                                  EXPECTED_EXCLUSIONS, runtime["data"]["tokenizer"])
    stage = selection.get("stages", {}).get("stage2")
    require(isinstance(stage, dict), "A23 selection has no stage2 summary")
    settings = selection.get("training_config")
    require(isinstance(settings, dict), "A23 selection has no training configuration")
    require(settings.get("metric_for_best") == "validation_top1_then_mrr",
            "A23 selection is not retrieval-selected")
    require(settings.get("epochs_stage2") == 100 and settings.get("patience") == 5
            and stage.get("configured_epochs") == 100 and stage.get("patience") == 5,
            "A23 stage does not bind the registered 100-epoch/patience-5 rule")
    averaging = settings.get("weight_averaging")
    require(averaging == {"enabled": True, "stage": "stage2", "window_size": 5},
            "A23 selection does not bind the fixed stage2 five-epoch policy")
    summary = stage.get("weight_averaging")
    require(isinstance(summary, dict) and summary.get("enabled") is True
            and summary.get("stage") == "stage2" and summary.get("window_size") == 5,
            "A23 stage summary has no fixed-window receipt")
    require(selection.get("data_loader_rng") == {
        "train_seed": 42, "validation_seed": 42, "shared_generator": True,
        "validation_advances_shared_stream": True,
    }, "A23 shared DataLoader generator binding is missing or changed")

    from SpecEmbedding.utils.weight_averaging import (
        audit_weight_averaging,
        parameter_names_sha256,
        replay_a23_initialization,
    )

    init_path = run / "alignment42_topk256" / "initialization_receipt.json"
    initialization = json.loads(init_path.read_text(encoding="utf-8"))
    require(initialization.get("state") == "complete_random_initialization_audit"
            and initialization.get("protocol") == "full_v15"
            and initialization.get("formal_fulltrain") is True
            and initialization.get("formal_profile") is False
            and initialization.get("simulation_profile") is None
            and initialization.get("parent_checkpoint") is None
            and initialization.get("parent_selection") is None
            and initialization.get("inherited_weights") is False
            and initialization.get("pretrained_spec") is None
            and initialization.get("loaded_checkpoint_paths") == []
            and initialization.get("initialization_sources") == [],
            "A23 initialization receipt is not an independent fresh full-protocol start")
    require(initialization.get("seed") == 42
            and initialization.get("model_config") == selection.get("model_config"),
            "A23 initialization model or seed differs from selected runtime")
    replay = replay_a23_initialization(selection["model_config"], seed=42)
    for key in ("state_dict_sha256", "state_tensor_sha256", "parameter_names", "parameter_names_sha256"):
        require(initialization.get(key) == replay[key],
                f"A23 initialization {key} cannot be reproduced from seed/config")
    require(initialization.get("construction") == replay["construction"],
            "A23 initialization construction order changed")
    require(initialization.get("parameter_names_sha256") == parameter_names_sha256(replay["parameter_names"]),
            "A23 initialization parameter-name digest is invalid")
    binding = selection.get("initialization")
    require(isinstance(binding, dict)
            and binding.get("path") == str(init_path.resolve())
            and binding.get("sha256") == sha256_file(init_path)
            and binding.get("state_dict_sha256") == initialization["state_dict_sha256"]
            and binding.get("state_tensor_sha256") == initialization["state_tensor_sha256"]
            and binding.get("parameter_names") == initialization["parameter_names"]
            and binding.get("parameter_names_sha256") == initialization["parameter_names_sha256"],
            "A23 selection does not bind its initialization receipt")

    stop_epoch = stage.get("stop_epoch")
    require(type(stop_epoch) is int and stop_epoch > 0, "A23 stage has no completed epoch count")
    state_audit = audit_weight_averaging(
        run / "alignment42_topk256" / "weight_averaging" / "stage2",
        expected_epochs=stop_epoch,
        expected_parameter_names=replay["parameter_names"],
    )
    require(type(stage.get("best_epoch")) is int and 1 <= stage["best_epoch"] <= stop_epoch,
            "A23 selected epoch is outside the audited weight-averaging trajectory")
    selected_mean_sha = state_audit["records"][stage["best_epoch"] - 1]["mean_state_tensor_sha256"]
    _verify_weight_averaged_selected_checkpoint(
        run / "alignment42_topk256" / "best_model_stage2.pth",
        selected_mean_sha,
        selection.get("checkpoint_sha256"),
    )
    history = stage.get("retrieval_history")
    require(isinstance(history, list) and len(history) == stop_epoch,
            "A23 retrieval trajectory is incomplete")
    for epoch, row in enumerate(history, 1):
        require(row.get("checkpoint_kind") == "fixed_window_mean"
                and row.get("weight_averaging_epoch") == epoch
                and row.get("selection_state_tensor_sha256") == state_audit["records"][epoch - 1]["mean_state_tensor_sha256"],
                f"A23 epoch {epoch} does not select the recorded mean state")
        expected_artifact = f"validation_retrieval/stage2_epoch{epoch:03d}.pt"
        require(row.get("mean_validation_artifact") == expected_artifact
                and row.get("validation_artifact") == expected_artifact,
                f"A23 epoch {epoch} validation is not bound to its mean artifact")
        _audit_weight_averaged_snapshot(
            run / "alignment42_topk256" / expected_artifact,
            index,
            index_binding,
            state_audit["records"][epoch - 1]["mean_state_tensor_sha256"],
            kind="fixed_window_mean",
            epoch=epoch,
            artifact=expected_artifact,
        )
    require(stage.get("best_state_tensor_sha256") == state_audit["records"][stage["best_epoch"] - 1]["mean_state_tensor_sha256"],
            "A23 selected checkpoint is not the selected mean state")
    wa_root = run / "alignment42_topk256" / "weight_averaging" / "stage2"
    report["artifact_sha256"].update({
        str(path): sha256_file(path)
        for path in sorted(wa_root.iterdir()) if path.is_file()
    })
    report["artifact_sha256"][str(init_path)] = sha256_file(init_path)
    report["artifact_sha256"][str(bridge_path)] = sha256_file(bridge_path)
    report.update({
        "state": "complete_weight_averaged_validation_audit",
        "scope": "full_v15_weight_averaged",
        "weight_averaging": state_audit,
        "initialization_replay": {
            "seed": 42,
            "state_dict_sha256": replay["state_dict_sha256"],
            "state_tensor_sha256": replay["state_tensor_sha256"],
            "parameter_names_sha256": replay["parameter_names_sha256"],
            "parameter_count": len(replay["parameter_names"]),
        },
        "test_evaluated_by_this_audit": False,
    })
    return report
