import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from SpecEmbedding.loss_align import (
    POSITIVE_MEAN_SIGMOID_LOSS,
    calibrate_positive_mean_sigmoid_bias,
)
from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.utils.optimization_audit import _audit_a29_sigmoid_run
from SpecEmbedding.utils.sigmoid_audit import (
    audit_first_batch,
    build_report,
    calibrate_bias,
    evaluate,
)

SETTINGS = {
    "reduction": "positive_mean_negative_sum",
    "bias_initialization": "first_train_batch_root",
    "calibration_steps": 80,
}


class _DummyA29Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inbatch_sigmoid = dict(SETTINGS)
        self.inbatch_bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.register_buffer("inbatch_bias_calibrated", torch.zeros((), dtype=torch.bool))
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def get_logit_scale(self):
        return self.logit_scale.exp().clamp(max=100.0)


def _real_trainer_receipt(tmp_path):
    scores = torch.tensor(
        [[0.5, -0.3, 0.1, -0.2], [-0.4, 0.7, -0.2, 0.3],
         [0.2, -0.1, 0.9, -0.4], [0.1, 0.2, -0.5, 0.8]],
        dtype=torch.float32,
    )
    identities = np.asarray(["A" * 14, "A" * 14, "B" * 14, "C" * 14], dtype=object)
    mask = torch.from_numpy(identities[:, None] == identities[None, :])
    raw = np.asarray([17, 3, 42, 9], dtype=np.int64)
    model = _DummyA29Model()
    trainer = TrainerAlign(
        model,
        DataLoader([], batch_size=1),
        DataLoader([], batch_size=1),
        torch.device("cpu"),
        save_dir=str(tmp_path),
        inbatch_loss=POSITIVE_MEAN_SIGMOID_LOSS,
    )
    root, residual = calibrate_positive_mean_sigmoid_bias(scores, mask)
    with torch.no_grad():
        model.inbatch_bias.copy_(torch.tensor(root, dtype=torch.float32))
        model.inbatch_bias_calibrated.fill_(True)
    batch = SimpleNamespace(raw_query_indices=torch.from_numpy(raw))
    trainer._write_inbatch_calibration(
        scores, mask, model.get_logit_scale(), batch, root, residual
    )
    calibration_dir = tmp_path / "inbatch_sigmoid_calibration"
    return (
        calibration_dir / "first_train_batch.npz",
        calibration_dir / "calibration.json",
        raw,
        mask.numpy(),
        float(model.get_logit_scale().item()),
    )


def test_evaluate_all_positive_is_legal_but_calibration_requires_negative():
    scores = np.asarray([[1.0]], dtype=np.float32)
    mask = np.ones((1, 1), dtype=bool)
    result = evaluate(scores, mask, 0.0)
    assert result["negative_weight_total"] == 0.0
    with pytest.raises(ValueError, match="negative"):
        calibrate_bias(scores, mask)


def test_numpy_oracle_checks_pair_gradients_and_transpose():
    scores = np.asarray(
        [[1.0, 0.5, -1.0], [0.2, -0.4, 0.7], [-0.3, 0.8, 1.2]],
        dtype=np.float32,
    )
    mask = np.asarray(
        [[True, True, False], [True, True, False], [False, False, True]],
        dtype=bool,
    )
    report = build_report(scores, mask)
    assert report["checks"]["positive_weight_one_per_row"]
    assert report["checks"]["positive_gradient_nonpositive"]
    assert report["checks"]["negative_gradient_nonnegative"]
    assert report["transpose"]["total_loss_symmetric"]
    _, residual = calibrate_bias(scores, mask)
    assert abs(residual) < 1e-10


def test_real_trainer_receipt_round_trip_uses_independent_order_and_mask(tmp_path):
    npz_path, receipt_path, raw, mask, scale = _real_trainer_receipt(tmp_path)
    report = audit_first_batch(
        npz_path,
        receipt_path,
        expected_raw_query_indices=raw,
        expected_positive_mask=mask,
        expected_scale=scale,
    )
    assert report["formal_ready"] is True
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert "first_batch_binding" not in receipt
    assert "mask_binding" not in receipt
    assert receipt["npz"]["path"] == str(npz_path.resolve())


def test_audit_rejects_wrong_independent_order_or_identity_mask(tmp_path):
    npz_path, receipt_path, raw, mask, _ = _real_trainer_receipt(tmp_path)
    with pytest.raises(ValueError, match="epoch order"):
        audit_first_batch(
            npz_path,
            receipt_path,
            expected_raw_query_indices=raw[::-1].copy(),
            expected_positive_mask=mask,
        )
    wrong_mask = mask.copy()
    wrong_mask[0, 2] = wrong_mask[2, 0] = True
    with pytest.raises(ValueError, match="identity mask"):
        audit_first_batch(
            npz_path,
            receipt_path,
            expected_raw_query_indices=raw,
            expected_positive_mask=wrong_mask,
        )


def test_audit_requires_producer_applied_bias_and_residual(tmp_path):
    npz_path, receipt_path, raw, mask, _ = _real_trainer_receipt(tmp_path)
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    del payload["applied_residual_float64"]
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="applied_residual_float64"):
        audit_first_batch(
            npz_path,
            receipt_path,
            expected_raw_query_indices=raw,
            expected_positive_mask=mask,
        )


def test_legacy_average_positive_softmax_skips_a29_branch(tmp_path):
    selection = {"model_config": {}, "training_config": {}}
    assert _audit_a29_sigmoid_run(
        tmp_path, selection, {"train": 194119, "val": 19423},
        Path(tmp_path), {}, {}, None, None,
    ) is None
