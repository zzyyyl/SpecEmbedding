import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from SpecEmbedding.loss_align import POSITIVE_MEAN_SIGMOID_LOSS, positive_mean_sigmoid_components
from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.utils import optimization_audit
from SpecEmbedding.utils.fulltrain import sha256_file

TRAIN_QUERIES = 194119
FORMAL_COUNTS = {"train": 194119, "val": 19423}
SIGMOID_SETTINGS = {
    "reduction": "positive_mean_negative_sum",
    "bias_initialization": "first_train_batch_root",
    "calibration_steps": 80,
}
MODEL_CONFIG = {
    "type": "gine",
    "spec_encoder": {
        "embedding_dim": 512,
        "n_head": 16,
        "n_layer": 4,
        "dim_feedward": 512,
        "dim_target": 512,
        "feedward_activation": "selu",
    },
    "mol_encoder": {
        "emb_dim": 128,
        "n_layers": 4,
        "dropout_rate": 0.2,
        "size_feature_dim": 32,
        "norm_type": "layernorm",
        "norm_eps": 1e-5,
        "graph_policy": "rdkit_sanitized",
    },
    "align": {"final_dim": 512, "dropout_rate": 0.2, "tau": 0.07},
    "inbatch_sigmoid": dict(SIGMOID_SETTINGS),
}
TRAINING_CONFIG = {
    "metric_for_best": "validation_top1_then_mrr",
    "batching": "mass_blocks",
    "mass_block_size": 32,
    "batch_size": 128,
    "epochs_stage1": 50,
    "epochs_stage2": 100,
    "graph_cache_size": 10000,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "patience": 5,
    "num_workers": 0,
    "candidate_supervision": {
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    },
    "inbatch_loss": POSITIVE_MEAN_SIGMOID_LOSS,
}


class _SyntheticA29Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inbatch_sigmoid = dict(SIGMOID_SETTINGS)
        self.inbatch_bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.register_buffer("inbatch_bias_calibrated", torch.zeros((), dtype=torch.bool))
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))


def _batch_sizes():
    full_batches, tail = divmod(TRAIN_QUERIES, 128)
    return [128] * full_batches + ([tail] if tail else [])


def _producer_loss_components(batch_sizes):
    logits = torch.tensor(
        [[0.1234, -0.9876, 1.2345],
         [0.3456, -1.2345, 0.4567],
         [1.1111, 0.2222, -0.3333]],
        dtype=torch.float32,
    )
    positive_mask = torch.eye(3, dtype=torch.bool)
    components = positive_mean_sigmoid_components(
        logits, positive_mask, bias=torch.tensor(0.17, dtype=torch.float32)
    )
    assert all(components[key].dtype == torch.float32
               for key in ("loss", "positive_loss", "negative_loss"))
    per_batch = {
        key: float(components[key])
        for key in ("loss", "positive_loss", "negative_loss")
    }
    assert per_batch["loss"] != per_batch["positive_loss"] + per_batch["negative_loss"]
    sums = {key: 0.0 for key in per_batch}
    for size in batch_sizes:
        for key, value in per_batch.items():
            sums[key] += value * size
    return {key: value / TRAIN_QUERIES for key, value in sums.items()}


def _write_epoch_record(trainer, *, epoch, batch_sizes, bias_start, bias_end, scale):
    pair_count = sum(size * size for size in batch_sizes)
    positive_pairs = 0
    positive_counts = []
    offset = 0
    for size in batch_sizes:
        first_identity = (size + (offset % 2 == 0)) // 2
        second_identity = size - first_identity
        positive_pairs += first_identity * first_identity + second_identity * second_identity
        positive_counts.extend([first_identity] * first_identity)
        positive_counts.extend([second_identity] * second_identity)
        offset += size
    positive_histogram = {
        str(count): occurrences for count, occurrences in sorted(Counter(positive_counts).items())
    }
    loss_components = _producer_loss_components(batch_sizes)
    record = {
        "stage": "stage2",
        "epoch": epoch,
        "loss": loss_components["loss"],
        "positive_loss": loss_components["positive_loss"],
        "negative_loss": loss_components["negative_loss"],
        "positive_pairs": positive_pairs,
        "negative_pairs": pair_count - positive_pairs,
        "positive_count_min": min(positive_counts),
        "positive_count_max": max(positive_counts),
        "positive_count_mean": positive_pairs / TRAIN_QUERIES,
        "positive_count_histogram": positive_histogram,
        "old_softmax_positive_loss": 0.7,
        "old_softmax_positive_mass": 0.5,
        "old_softmax_positive_repulsion_s2m": 0.1,
        "old_softmax_positive_repulsion_m2s": 0.1,
        "bias_start": float(bias_start),
        "bias_end": float(bias_end),
        "bias_calibrated": True,
        "scale": float(scale),
        "batches": len(batch_sizes),
        "queries": TRAIN_QUERIES,
    }
    trainer._write_inbatch_epoch_audit(record)
    return record


def _build_completion(tmp_path):
    directory = tmp_path / "alignment42_topk256"
    directory.mkdir()
    order_directory = directory / "candidate_training"
    order_directory.mkdir()
    order = np.arange(TRAIN_QUERIES, dtype=np.int64)
    order_path = order_directory / "stage2_epoch001.npy"
    with order_path.open("wb") as handle:
        np.save(handle, order, allow_pickle=False)
    order_digest = sha256_file(order_path)
    batch_sizes = _batch_sizes()
    candidate_epochs = []
    for epoch in (1, 2):
        candidate_epochs.append({
            "stage": "stage2",
            "epoch": epoch,
            "seed": 42,
            "queries": TRAIN_QUERIES,
            "unique_queries": TRAIN_QUERIES,
            "negative_samples": 0,
            "minimum_negatives": 0,
            "maximum_negatives": 0,
            "queries_without_negatives": TRAIN_QUERIES,
            "candidate_loss_query_mean": 0.0,
            "observed_query_sample_order_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
            "batch_sizes": list(batch_sizes),
            "query_order_file": order_path.name,
            "query_order_sha256": order_digest,
        })

    model = _SyntheticA29Model()
    trainer = TrainerAlign(
        model,
        torch.utils.data.DataLoader([], batch_size=1),
        torch.utils.data.DataLoader([], batch_size=1),
        torch.device("cpu"),
        save_dir=str(directory),
        inbatch_loss=POSITIVE_MEAN_SIGMOID_LOSS,
    )
    logits = torch.linspace(-1.0, 1.0, steps=128 * 128, dtype=torch.float32).reshape(128, 128)
    first_target_rows = np.arange(128, dtype=np.int64) % 2
    first_mask = torch.from_numpy(first_target_rows[:, None] == first_target_rows[None, :])
    first_batch = SimpleNamespace(raw_query_indices=torch.from_numpy(order[:128].copy()))
    scale = torch.exp(model.logit_scale).clamp(max=100)
    trainer._calibrate_first_batch(logits, first_mask, scale, first_batch)
    bias = float(model.inbatch_bias.detach().item())
    epoch_records = [
        _write_epoch_record(trainer, epoch=1, batch_sizes=batch_sizes, bias_start=0.0, bias_end=bias, scale=scale),
        _write_epoch_record(trainer, epoch=2, batch_sizes=batch_sizes, bias_start=bias, bias_end=bias + 0.1, scale=scale),
    ]

    checkpoint = directory / "best_model_stage2.pth"
    torch.save({
        "inbatch_bias": model.inbatch_bias.detach().clone(),
        "inbatch_bias_calibrated": model.inbatch_bias_calibrated.detach().clone(),
    }, checkpoint)
    checkpoint_digest = sha256_file(checkpoint)
    calibration_path = directory / "inbatch_sigmoid_calibration" / "calibration.json"
    calibration_binding = {
        "path": str(calibration_path.resolve()),
        "sha256": sha256_file(calibration_path),
    }
    candidate_metadata = {
        "raw_query_indices": np.arange(TRAIN_QUERIES, dtype=np.int64),
        "query_target_rows": np.arange(TRAIN_QUERIES, dtype=np.int64) % 2,
        "target_identity_2d": ["A" * 14, "B" * 14],
    }
    stage2 = {
        "best_epoch": 1,
        "stop_epoch": 2,
        "inbatch_sigmoid": {
            "loss": POSITIVE_MEAN_SIGMOID_LOSS,
            "settings": dict(SIGMOID_SETTINGS),
            "epochs": epoch_records,
        },
        "candidate_training": {"epochs": candidate_epochs},
    }
    selection = {
        "model_config": copy.deepcopy(MODEL_CONFIG),
        "training_config": copy.deepcopy(TRAINING_CONFIG),
        "inbatch_sigmoid": {
            "loss": POSITIVE_MEAN_SIGMOID_LOSS,
            "settings": dict(SIGMOID_SETTINGS),
            "calibration": calibration_binding,
        },
        "stages": {"stage2": stage2},
        "checkpoint_sha256": checkpoint_digest,
    }
    return {
        "run": tmp_path,
        "selection": selection,
        "expected": dict(FORMAL_COUNTS),
        "directory": directory,
        "stage": stage2,
        "hashes": {},
        "candidate_metadata": candidate_metadata,
        "candidate_metadata_sha256": "b" * 64,
        "checkpoint": checkpoint,
    }


def _run_completion(artifacts):
    return optimization_audit._audit_a29_sigmoid_run(
        artifacts["run"],
        artifacts["selection"],
        artifacts["expected"],
        artifacts["directory"],
        artifacts["stage"],
        artifacts["hashes"],
        artifacts["candidate_metadata"],
        artifacts["candidate_metadata_sha256"],
    )


def test_a29_completion_audit_accepts_real_trainer_receipt_and_full_order(tmp_path):
    artifacts = _build_completion(tmp_path)
    report = _run_completion(artifacts)
    epoch = artifacts["stage"]["inbatch_sigmoid"]["epochs"][0]
    assert report["state"] == "complete_a29_sigmoid_audit"
    assert report["first_batch"]["formal_ready"] is True
    assert report["first_batch_binding"]["raw_query_indices"] == list(range(128))
    assert report["selected_checkpoint"]["best_epoch"] == 1
    assert epoch["positive_pairs"] == 12_421_593
    assert epoch["positive_count_min"] == 35
    assert epoch["positive_count_max"] == 64
    assert epoch["positive_count_histogram"] == {"35": 35, "36": 36, "64": 194_048}
    decomposition_error = abs(epoch["loss"] - (epoch["positive_loss"] + epoch["negative_loss"]))
    rounding_bound = float(np.finfo(np.float32).eps) * (
        abs(epoch["positive_loss"]) + abs(epoch["negative_loss"]))
    assert decomposition_error > 0.0
    assert decomposition_error <= rounding_bound


@pytest.mark.parametrize("tamper", ["first_batch_size", "epoch_pair_count", "selected_bias"])
def test_a29_completion_audit_rejects_producer_tampering(tmp_path, tamper):
    artifacts = _build_completion(tmp_path)
    selection = artifacts["selection"]
    if tamper == "first_batch_size":
        selection["stages"]["stage2"]["candidate_training"]["epochs"][0]["batch_sizes"][0] = 127
    elif tamper == "epoch_pair_count":
        record = selection["stages"]["stage2"]["inbatch_sigmoid"]["epochs"][0]
        epoch_path = Path(record["path"])
        payload = json.loads(epoch_path.read_text(encoding="utf-8"))
        payload["positive_pairs"] += 1
        payload["positive_count_mean"] = payload["positive_pairs"] / TRAIN_QUERIES
        epoch_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        record["positive_pairs"] = payload["positive_pairs"]
        record["positive_count_mean"] = payload["positive_count_mean"]
        record["sha256"] = sha256_file(epoch_path)
    else:
        checkpoint = artifacts["checkpoint"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state["inbatch_bias"] = state["inbatch_bias"] + 1.0
        torch.save(state, checkpoint)
        selection["checkpoint_sha256"] = sha256_file(checkpoint)
    with pytest.raises(ValueError):
        _run_completion(artifacts)


@pytest.mark.parametrize("tamper", ["loss_outside_rounding_bound", "loss_nan", "negative_loss"])
def test_a29_completion_rejects_invalid_loss_decomposition(tmp_path, tamper):
    artifacts = _build_completion(tmp_path)
    record = artifacts["selection"]["stages"]["stage2"]["inbatch_sigmoid"]["epochs"][0]
    epoch_path = Path(record["path"])
    payload = json.loads(epoch_path.read_text(encoding="utf-8"))
    if tamper == "loss_outside_rounding_bound":
        bound = float(np.finfo(np.float32).eps) * (
            abs(payload["positive_loss"]) + abs(payload["negative_loss"]))
        payload["loss"] = payload["positive_loss"] + payload["negative_loss"] + 2.0 * bound
    elif tamper == "loss_nan":
        payload["loss"] = float("nan")
    else:
        payload["negative_loss"] = -abs(payload["negative_loss"])
    epoch_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for key in ("loss", "positive_loss", "negative_loss"):
        if key in payload:
            record[key] = payload[key]
    record["sha256"] = sha256_file(epoch_path)
    with pytest.raises(ValueError):
        _run_completion(artifacts)
