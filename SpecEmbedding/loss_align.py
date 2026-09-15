"""Alignment objectives shared by legacy and A29 training paths."""

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

LEGACY_INBATCH_LOSS = "average_positive_softmax"
POSITIVE_MEAN_SIGMOID_LOSS = "positive_mean_sigmoid"
SIGMOID_REDUCTION = "positive_mean_negative_sum"
SIGMOID_BIAS_INITIALIZATION = "first_train_batch_root"
SIGMOID_CONFIG_FIELDS = {"reduction", "bias_initialization", "calibration_steps"}
SIGMOID_CALIBRATION_STEPS = 80


def validate_inbatch_sigmoid_settings(settings):
    """Validate the complete model-side construction record for A29."""
    if not isinstance(settings, Mapping) or set(settings) != SIGMOID_CONFIG_FIELDS:
        raise ValueError("inbatch_sigmoid requires reduction, bias_initialization and calibration_steps")
    if settings["reduction"] != SIGMOID_REDUCTION:
        raise ValueError("Unsupported inbatch sigmoid reduction")
    if settings["bias_initialization"] != SIGMOID_BIAS_INITIALIZATION:
        raise ValueError("Unsupported inbatch sigmoid bias initialization")
    steps = settings["calibration_steps"]
    if type(steps) is not int or steps != SIGMOID_CALIBRATION_STEPS:
        raise ValueError("inbatch sigmoid calibration_steps must be the registered value 80")
    return dict(settings)


def resolve_inbatch_loss_binding(model_config, align_config):
    """Resolve the old implicit objective or the explicitly paired A29 settings.

    Historical configs omitted both fields and must retain the exact legacy
    objective.  A new objective is valid only when both its model construction
    record and training selector are present; one-sided activation is rejected.
    """
    model_config = {} if model_config is None else dict(model_config)
    align_config = {} if align_config is None else dict(align_config)
    model_settings = model_config.get("inbatch_sigmoid")
    configured = align_config.get("inbatch_loss", LEGACY_INBATCH_LOSS)
    if configured not in (LEGACY_INBATCH_LOSS, POSITIVE_MEAN_SIGMOID_LOSS):
        raise ValueError(f"Unknown inbatch loss: {configured}")
    if configured == POSITIVE_MEAN_SIGMOID_LOSS:
        if model_settings is None:
            raise ValueError("positive_mean_sigmoid requires model.inbatch_sigmoid")
        return configured, validate_inbatch_sigmoid_settings(model_settings)
    if model_settings is not None:
        raise ValueError("model.inbatch_sigmoid requires train.align.inbatch_loss=positive_mean_sigmoid")
    return LEGACY_INBATCH_LOSS, None


def _validate_logits_and_mask(logits, positive_mask, *, require_negative=False):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError("Alignment logits must be a non-empty square tensor")
    if logits.shape[0] == 0:
        raise ValueError("Alignment logits must have a non-empty batch dimension")
    if not torch.is_floating_point(logits):
        raise ValueError("Alignment logits must be floating point")
    if not torch.isfinite(logits).all():
        raise ValueError("Alignment logits must be finite")
    if not isinstance(positive_mask, torch.Tensor) or positive_mask.shape != logits.shape:
        raise ValueError("Positive mask must have the same square shape as logits")
    if positive_mask.dtype != torch.bool:
        raise ValueError("Positive mask must be a bool tensor")
    if positive_mask.device != logits.device:
        raise ValueError("Positive mask and logits must be on the same device")
    if not torch.equal(positive_mask, positive_mask.T):
        raise ValueError("Positive mask must be symmetric")
    positive_counts = positive_mask.sum(dim=1)
    if torch.any(positive_counts == 0):
        raise ValueError("Every alignment row must contain at least one positive")
    if require_negative and not torch.any(~positive_mask):
        raise ValueError("Bias calibration requires at least one negative pair")
    return positive_mask, positive_counts


def positive_mean_sigmoid_components(logits, positive_mask, bias=0.0):
    """Return A29 loss components for one spectrum-to-molecule matrix.

    Positive entries are normalized per row so each query contributes one
    positive unit in total.  Negative entries retain unit weight, exactly as
    required by the registered ``positive_mean_negative_sum`` reduction.
    """
    positive_mask, positive_counts = _validate_logits_and_mask(logits, positive_mask)
    bias = torch.as_tensor(bias, dtype=logits.dtype, device=logits.device)
    if bias.numel() != 1 or not torch.isfinite(bias).all():
        raise ValueError("Sigmoid bias must be one finite scalar")
    positive = positive_mask.to(dtype=logits.dtype)
    negative = (~positive_mask).to(dtype=logits.dtype)
    shifted = logits + bias.reshape(())
    positive_weight = positive / positive_counts.to(dtype=logits.dtype).unsqueeze(1)
    positive_loss = (positive_weight * F.softplus(-shifted)).sum() / logits.shape[0]
    negative_loss = (negative * F.softplus(shifted)).sum() / logits.shape[0]
    return {
        "loss": positive_loss + negative_loss,
        "positive_loss": positive_loss,
        "negative_loss": negative_loss,
        "positive_pairs": int(positive_mask.sum().item()),
        "negative_pairs": int((~positive_mask).sum().item()),
        "positive_counts": positive_counts.detach(),
    }


def _finite(value):
    return bool(torch.isfinite(torch.tensor(value, dtype=torch.float64)).item())


def calibrate_positive_mean_sigmoid_bias(logits, positive_mask, *, steps=80):
    """Solve the detached float64 first-batch bias root without consuming RNG."""
    if isinstance(steps, bool) or type(steps) is not int or steps <= 0:
        raise ValueError("Calibration steps must be a positive integer")
    logits_cpu = torch.as_tensor(logits).detach().to(device="cpu", dtype=torch.float64)
    mask_cpu = torch.as_tensor(positive_mask).detach()
    if mask_cpu.dtype != torch.bool:
        raise ValueError("Positive mask must be a bool tensor")
    mask_cpu = mask_cpu.to(device="cpu")
    mask_cpu, positive_counts = _validate_logits_and_mask(logits_cpu, mask_cpu, require_negative=True)
    max_abs = float(logits_cpu.abs().max().item())
    lo = -(max_abs + 80.0)
    hi = max_abs + 80.0
    positive = mask_cpu.to(dtype=torch.float64)
    negative = (~mask_cpu).to(dtype=torch.float64)
    weights = positive / positive_counts.to(dtype=torch.float64).unsqueeze(1)

    def root(value):
        probability = torch.sigmoid(logits_cpu + value)
        return float((weights * (probability - 1.0) + negative * probability).sum().item())

    lo_value, hi_value = root(lo), root(hi)
    if not (_finite(lo_value) and _finite(hi_value)) or lo_value >= 0 or hi_value <= 0:
        raise ValueError("Sigmoid bias root is not bracketed by finite calibration bounds")
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        if root(mid) > 0:
            hi = mid
        else:
            lo = mid
    value = (lo + hi) / 2.0
    residual = root(value)
    if not _finite(value) or not _finite(residual):
        raise ValueError("Sigmoid bias calibration produced a non-finite result")
    return value, residual


class ContrastiveAlignmentLoss(nn.Module):
    """Legacy bidirectional loss or explicitly configured A29 sigmoid loss."""

    def __init__(self, inbatch_loss=LEGACY_INBATCH_LOSS):
        super().__init__()
        if inbatch_loss not in (LEGACY_INBATCH_LOSS, POSITIVE_MEAN_SIGMOID_LOSS):
            raise ValueError(f"Unknown inbatch loss: {inbatch_loss}")
        self.inbatch_loss = inbatch_loss

    def _build_positive_mask(self, labels, batch_size, device):
        if labels is None:
            return torch.eye(batch_size, dtype=torch.bool, device=device)

        if torch.is_tensor(labels):
            if labels.ndim != 1 or labels.size(0) != batch_size:
                raise ValueError("labels must be a 1D tensor with the same length as the batch")
            labels = labels.to(device)
            return labels[:, None] == labels[None, :]

        labels = list(labels)
        if len(labels) != batch_size:
            raise ValueError("labels must have the same length as the batch")
        return torch.tensor(
            [[left == right for right in labels] for left in labels],
            dtype=torch.bool,
            device=device,
        )

    @staticmethod
    def compute_logits(f_spec, f_mol, logit_scale, *, validate_finite=False):
        if f_spec.ndim != 2 or f_mol.ndim != 2 or f_spec.shape[0] != f_mol.shape[0]:
            raise ValueError("Alignment towers must provide equal-size two-dimensional batches")
        f_spec = F.normalize(f_spec, dim=-1)
        f_mol = F.normalize(f_mol, dim=-1)
        logits = torch.matmul(f_spec, f_mol.T) * logit_scale
        if validate_finite and not torch.isfinite(logits).all():
            raise ValueError("Alignment logits must be finite")
        return logits

    def _multi_positive_loss(self, logits, positive_mask):
        log_probs = F.log_softmax(logits, dim=1)
        positive_mask = positive_mask.to(dtype=log_probs.dtype)
        positive_counts = positive_mask.sum(dim=1).clamp_min(1)
        return (-(log_probs * positive_mask).sum(dim=1) / positive_counts).mean()

    def forward(self, f_spec, f_mol, logit_scale, labels=None, *, bias=None, logits=None,
                return_components=False):
        batch_size = f_spec.size(0)
        device = f_spec.device
        if logits is None:
            logits = self.compute_logits(
                f_spec, f_mol, logit_scale,
                validate_finite=self.inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS,
            )
        elif logits.shape != (batch_size, batch_size):
            raise ValueError("Precomputed alignment logits have the wrong shape")

        positive_mask = self._build_positive_mask(labels, batch_size, device)
        if self.inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS:
            if bias is None:
                raise ValueError("positive_mean_sigmoid requires the model bias")
            components = positive_mean_sigmoid_components(logits, positive_mask, bias)
            return (components["loss"], components) if return_components else components["loss"]

        loss_spec_to_mol = self._multi_positive_loss(logits, positive_mask)
        loss_mol_to_spec = self._multi_positive_loss(logits.T, positive_mask.T)
        loss = (loss_spec_to_mol + loss_mol_to_spec) / 2
        if return_components:
            return loss, {"loss": loss, "positive_loss": None, "negative_loss": None}
        return loss
