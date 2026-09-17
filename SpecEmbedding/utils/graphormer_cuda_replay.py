"""Independent checkpoint replay checks for the opt-in Graphormer path.

The checker is intentionally separate from the resource probe.  It executes a
small caller-supplied synthetic or prepared batch twice, using the same
contiguous chunk plan while changing only activation checkpointing.  A caller
supplies the dense molecular encoder and the scalar loss so this utility does
not duplicate the production candidate loss or alter a trainer.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch
from torch_geometric.data import Batch

from SpecEmbedding.data.graph_utils import smiles_to_graph
from SpecEmbedding.models_graphormer import GraphormerAlignmentModel
from SpecEmbedding.utils.graphormer_execution import (
    GraphormerExecutionSettings,
    encode_graph_batch_in_chunks,
    plan_graph_batch_chunks,
)
from SpecEmbedding.utils.graphormer_relations import GraphormerRelationSettings, prepare_graph

TensorEncoder = Callable[[torch.nn.Module, Batch], torch.Tensor]
LossFunction = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ReplayTolerances:
    """Explicit allclose tolerances used by a replay report."""

    output_rtol: float = 1e-5
    output_atol: float = 1e-6
    loss_rtol: float = 1e-5
    loss_atol: float = 1e-7
    gradient_rtol: float = 2e-5
    gradient_atol: float = 2e-6

    def __post_init__(self) -> None:
        for name, value in self.as_dict().items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Replay tolerance {name} must be finite")
            if value < 0:
                raise ValueError(f"Replay tolerance {name} must be non-negative")

    def as_dict(self) -> dict[str, float]:
        return {
            "output_rtol": float(self.output_rtol),
            "output_atol": float(self.output_atol),
            "loss_rtol": float(self.loss_rtol),
            "loss_atol": float(self.loss_atol),
            "gradient_rtol": float(self.gradient_rtol),
            "gradient_atol": float(self.gradient_atol),
        }


class GraphormerCheckpointReplayError(RuntimeError):
    """Raised when checkpoint replay does not satisfy the recorded checks."""

    def __init__(self, report: Mapping[str, Any]):
        self.report = dict(report)
        checks = self.report.get("checks", {})
        failed = [name for name, passed in checks.items() if passed is not True]
        detail = ", ".join(failed) if failed else str(self.report.get("failure", "unknown error"))
        super().__init__(f"Graphormer checkpoint replay failed: {detail}")


def _settings(value: GraphormerExecutionSettings | Mapping[str, Any]) -> GraphormerExecutionSettings:
    if isinstance(value, GraphormerExecutionSettings):
        return value
    return GraphormerExecutionSettings.from_dict(value)


def _with_checkpoint(settings: GraphormerExecutionSettings, enabled: bool) -> GraphormerExecutionSettings:
    values = settings.as_dict()
    values["activation_checkpoint"] = enabled
    return GraphormerExecutionSettings.from_dict(values)


def _explicit_device(value: torch.device | str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda":
        if device.index is None:
            raise ValueError("Graphormer replay requires an explicit cuda:N device")
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable for replay device {device}")
        if device.index >= torch.cuda.device_count():
            raise RuntimeError(f"Replay device {device} is outside the visible CUDA devices")
    elif device.type != "cpu":
        raise ValueError(f"Graphormer replay supports CPU or CUDA, got {device}")
    return device


def _seed(seed: int, device: torch.device) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Graphormer replay seed must be an integer")
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def _capture_rng(device: torch.device) -> dict[str, torch.Tensor | None]:
    return {
        "cpu": torch.random.get_rng_state().clone(),
        "cuda": torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None,
    }


def _rng_equal(left: Mapping[str, torch.Tensor | None], right: Mapping[str, torch.Tensor | None]) -> bool:
    if not torch.equal(left["cpu"], right["cpu"]):
        return False
    left_cuda, right_cuda = left["cuda"], right["cuda"]
    if left_cuda is None or right_cuda is None:
        return left_cuda is None and right_cuda is None
    return torch.equal(left_cuda, right_cuda)


def _device_rng_changed(
    before: Mapping[str, torch.Tensor | None],
    after: Mapping[str, torch.Tensor | None],
    device: torch.device,
) -> bool:
    """Report consumption on the device whose encoder actually ran."""

    key = "cuda" if device.type == "cuda" else "cpu"
    left, right = before[key], after[key]
    if left is None or right is None:
        return False
    return not torch.equal(left, right)


def _parameter_map(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}


def _validate_models(reference: torch.nn.Module, checkpointed: torch.nn.Module, device: torch.device) -> None:
    reference.to(device)
    checkpointed.to(device)
    reference_parameters = _parameter_map(reference)
    checkpoint_parameters = _parameter_map(checkpointed)
    if set(reference_parameters) != set(checkpoint_parameters):
        raise ValueError("Checkpoint replay models do not expose the same trainable parameters")
    for name in sorted(reference_parameters):
        left, right = reference_parameters[name], checkpoint_parameters[name]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"Checkpoint replay parameter schema differs at {name}")
        if not torch.equal(left.detach(), right.detach()):
            raise ValueError(f"Checkpoint replay models have different initial parameter values at {name}")


def _validate_batch(batch: Batch) -> None:
    if not isinstance(batch, Batch):
        raise ValueError("Graphormer replay requires a torch_geometric.data.Batch")
    if not isinstance(getattr(batch, "x", None), torch.Tensor) or batch.x.shape[0] == 0:
        raise ValueError("Graphormer replay batch must contain a nonempty x tensor")
    if not isinstance(getattr(batch, "ptr", None), torch.Tensor) or batch.ptr.ndim != 1:
        raise ValueError("Graphormer replay batch must contain PyG graph pointers")


def _run_once(
    model: torch.nn.Module,
    batch: Batch,
    encode_fn: TensorEncoder,
    loss_fn: LossFunction,
    settings: GraphormerExecutionSettings,
    *,
    checkpoint_active: bool,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    _seed(seed, device)
    model.zero_grad(set_to_none=True)
    model.train()
    before = _capture_rng(device)
    with torch.enable_grad():
        output = encode_graph_batch_in_chunks(
            batch,
            lambda chunk: encode_fn(model, chunk),
            settings=settings,
            device=device,
            checkpoint_active=checkpoint_active,
        )
        if output.ndim != 2 or not bool(torch.isfinite(output).all()):
            raise ValueError("Graphormer replay encoder returned a non-finite or non-matrix output")
        after_forward = _capture_rng(device)
        loss = loss_fn(output)
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("Graphormer replay loss must be one finite scalar tensor")
        loss.backward()
        after_backward = _capture_rng(device)

    gradients: dict[str, torch.Tensor | None] = {}
    for name, parameter in _parameter_map(model).items():
        gradients[name] = None if parameter.grad is None else parameter.grad.detach().cpu().clone()
    gradient_present = any(value is not None for value in gradients.values())
    nonzero_gradient_count = sum(
        value is not None and bool(torch.any(value != 0)) for value in gradients.values()
    )
    if not gradient_present or nonzero_gradient_count == 0:
        raise ValueError("Graphormer replay requires at least one nonzero parameter gradient")
    return {
        "output": output.detach().cpu().clone(),
        "loss": loss.detach().cpu().clone(),
        "gradients": gradients,
        "gradient_present": gradient_present,
        "nonzero_gradient_count": nonzero_gradient_count,
        "rng_before": before,
        "rng_after_forward": after_forward,
        "rng_after_backward": after_backward,
    }


def _tensor_comparison(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    shape_equal = tuple(left.shape) == tuple(right.shape)
    if not shape_equal:
        return {"passed": False, "shape_equal": False, "max_abs": None, "max_relative": None}
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    if not finite:
        return {
            "passed": False,
            "shape_equal": True,
            "finite": False,
            "metrics_finite": False,
            "max_abs": None,
            "max_relative": None,
            "rtol": float(rtol),
            "atol": float(atol),
        }
    # Compute diagnostics in float64.  A finite float32 pair can still make a
    # same-dtype subtraction or a tiny-denominator relative ratio overflow;
    # those metrics must remain JSON-safe and visibly distinct from input
    # finiteness.
    left_metric = left.to(dtype=torch.float64)
    right_metric = right.to(dtype=torch.float64)
    delta = (left_metric - right_metric).abs()
    scale = torch.maximum(left_metric.abs(), right_metric.abs())
    relative = delta / torch.clamp_min(scale, torch.finfo(torch.float64).tiny)
    metrics_finite = bool(torch.isfinite(delta).all() and torch.isfinite(relative).all())
    passed = finite and bool(torch.allclose(left, right, rtol=rtol, atol=atol))
    return {
        "passed": passed,
        "shape_equal": True,
        "finite": True,
        "metrics_finite": metrics_finite,
        "max_abs": float(delta.max()) if delta.numel() and bool(torch.isfinite(delta.max())) else None,
        "max_relative": (
            float(relative.max())
            if relative.numel() and bool(torch.isfinite(relative.max()))
            else None
        ),
        "rtol": float(rtol),
        "atol": float(atol),
    }


def _gradient_comparison(
    left: Mapping[str, torch.Tensor | None],
    right: Mapping[str, torch.Tensor | None],
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    names_equal = tuple(left) == tuple(right)
    rows: dict[str, Any] = {}
    passed = names_equal
    for name in left:
        if name not in right:
            passed = False
            rows[name] = {"passed": False, "reason": "missing checkpoint gradient"}
            continue
        left_gradient, right_gradient = left[name], right[name]
        if left_gradient is None or right_gradient is None:
            same = left_gradient is None and right_gradient is None
            rows[name] = {"passed": same, "both_none": same}
            passed = passed and same
            continue
        comparison = _tensor_comparison(left_gradient, right_gradient, rtol=rtol, atol=atol)
        rows[name] = comparison
        passed = passed and comparison["passed"]
    return {
        "passed": passed,
        "parameter_names_equal": names_equal,
        "parameter_count": len(left),
        "parameters": rows,
        "rtol": float(rtol),
        "atol": float(atol),
    }


def replay_checkpoint_pair(
    *,
    reference_model: torch.nn.Module,
    checkpoint_model: torch.nn.Module,
    batch: Batch,
    encode_fn: TensorEncoder,
    loss_fn: LossFunction,
    settings: GraphormerExecutionSettings | Mapping[str, Any],
    device: torch.device | str = "cpu",
    seed: int = 42,
    tolerances: ReplayTolerances | None = None,
) -> dict[str, Any]:
    """Compare dense and checkpointed execution on the same chunk layout.

    ``encode_fn`` receives ``(model, chunk)`` and must execute the dense
    molecular encoder for exactly that chunk.  This keeps the utility usable
    with the Graphormer model's private dense encoder while leaving candidate
    loss construction in the production trainer.  Both models are moved to
    ``device`` and must start with bit-identical trainable parameters.

    The function raises :class:`GraphormerCheckpointReplayError` after a
    completed comparison fails.  Its ``report`` attribute is a terminal,
    JSON-friendly failure receipt; input/protocol errors remain ordinary
    ``ValueError``/``RuntimeError`` failures.
    """

    _validate_batch(batch)
    device = _explicit_device(device)
    base_settings = _settings(settings)
    if not base_settings.enabled:
        raise ValueError("Graphormer checkpoint replay requires enabled chunk execution")
    reference_settings = _with_checkpoint(base_settings, False)
    checkpoint_settings = _with_checkpoint(base_settings, True)
    chunk_plan = plan_graph_batch_chunks(batch, reference_settings)
    tolerances = ReplayTolerances() if tolerances is None else tolerances
    if not isinstance(tolerances, ReplayTolerances):
        raise ValueError("Replay tolerances must be ReplayTolerances")
    if not callable(encode_fn) or not callable(loss_fn):
        raise ValueError("Graphormer replay requires callable encode_fn and loss_fn")
    _validate_models(reference_model, checkpoint_model, device)

    reference = _run_once(
        reference_model, batch, encode_fn, loss_fn, reference_settings,
        checkpoint_active=False, device=device, seed=seed,
    )
    checkpointed = _run_once(
        checkpoint_model, batch, encode_fn, loss_fn, checkpoint_settings,
        checkpoint_active=True, device=device, seed=seed,
    )
    output_check = _tensor_comparison(
        reference["output"], checkpointed["output"],
        rtol=tolerances.output_rtol, atol=tolerances.output_atol,
    )
    loss_check = _tensor_comparison(
        reference["loss"], checkpointed["loss"],
        rtol=tolerances.loss_rtol, atol=tolerances.loss_atol,
    )
    gradient_check = _gradient_comparison(
        reference["gradients"], checkpointed["gradients"],
        rtol=tolerances.gradient_rtol, atol=tolerances.gradient_atol,
    )
    rng_checks = {
        "before": _rng_equal(reference["rng_before"], checkpointed["rng_before"]),
        "after_forward": _rng_equal(reference["rng_after_forward"], checkpointed["rng_after_forward"]),
        "after_backward": _rng_equal(reference["rng_after_backward"], checkpointed["rng_after_backward"]),
        "cuda_state_compared": device.type == "cuda",
        "forward_device_rng_consumed": {
            "reference": _device_rng_changed(
                reference["rng_before"], reference["rng_after_forward"], device
            ),
            "checkpoint": _device_rng_changed(
                checkpointed["rng_before"], checkpointed["rng_after_forward"], device
            ),
        },
    }
    checks = {
        "same_chunk_layout": reference_settings.as_dict() | {"activation_checkpoint": None}
        == checkpoint_settings.as_dict() | {"activation_checkpoint": None},
        "outputs": output_check["passed"],
        "loss": loss_check["passed"],
        "gradients": gradient_check["passed"],
        "rng_before": rng_checks["before"],
        "rng_after_forward": rng_checks["after_forward"],
        "rng_after_backward": rng_checks["after_backward"],
    }
    report: dict[str, Any] = {
        "state": "complete" if all(checks.values()) else "failed",
        "device": str(device),
        "seed": seed,
        "device_anchor": "chunk.x",
        "settings": {
            "reference": reference_settings.as_dict(),
            "checkpoint": checkpoint_settings.as_dict(),
        },
        "chunk_plan": {
            "reference_spans": [list(span) for span in chunk_plan],
            "checkpoint_spans": [list(span) for span in chunk_plan],
            "same": True,
        },
        "tolerances": tolerances.as_dict(),
        "checks": checks,
        "outputs": output_check,
        "loss": loss_check,
        "gradients": gradient_check,
        "gradient_presence": {
            "reference": reference["gradient_present"],
            "checkpoint": checkpointed["gradient_present"],
            "reference_nonzero_tensors": reference["nonzero_gradient_count"],
            "checkpoint_nonzero_tensors": checkpointed["nonzero_gradient_count"],
        },
        "rng": rng_checks,
    }
    if report["state"] != "complete":
        raise GraphormerCheckpointReplayError(report)
    return report


def replay_graphormer_models(
    *,
    reference_model: torch.nn.Module,
    checkpoint_model: torch.nn.Module,
    batch: Batch,
    loss_fn: LossFunction,
    settings: GraphormerExecutionSettings | Mapping[str, Any],
    device: torch.device | str = "cpu",
    seed: int = 42,
    tolerances: ReplayTolerances | None = None,
    require_nonzero_dropout: bool = True,
) -> dict[str, Any]:
    """Replay the production Graphormer dense encoder on a synthetic batch.

    This entry point deliberately calls each model's production
    ``_encode_mol_dense`` method.  It is the direct hook for a small Graphormer
    resource probe; generic toy encoders should use :func:`replay_checkpoint_pair`.
    """

    for model, name in ((reference_model, "reference"), (checkpoint_model, "checkpoint")):
        if not callable(getattr(model, "_encode_mol_dense", None)):
            raise ValueError(f"Graphormer {name} model does not expose the production dense encoder")
    dropout_probabilities = {
        name: [float(module.p) for module in model.modules() if isinstance(module, torch.nn.Dropout)]
        for name, model in (("reference", reference_model), ("checkpoint", checkpoint_model))
    }
    if dropout_probabilities["reference"] != dropout_probabilities["checkpoint"]:
        raise ValueError("Graphormer replay models have different dropout module settings")
    if require_nonzero_dropout:
        if not dropout_probabilities["reference"] or max(dropout_probabilities["reference"]) <= 0:
            raise ValueError("Graphormer replay requires a nonzero training dropout module")

    def production_dense(model: torch.nn.Module, chunk: Batch) -> torch.Tensor:
        return model._encode_mol_dense(chunk)

    report = replay_checkpoint_pair(
        reference_model=reference_model,
        checkpoint_model=checkpoint_model,
        batch=batch,
        encode_fn=production_dense,
        loss_fn=loss_fn,
        settings=settings,
        device=device,
        seed=seed,
        tolerances=tolerances,
    )
    report["production_encoder"] = "GraphormerAlignmentModel._encode_mol_dense"
    report["nonzero_dropout_required"] = require_nonzero_dropout
    report["dropout_probabilities"] = dropout_probabilities
    return report


def run_synthetic_graphormer_replay(
    *,
    device: torch.device | str,
    seed: int = 553,
    tolerances: ReplayTolerances | None = None,
) -> dict[str, Any]:
    """Run the production Graphormer replay on a tiny, real CUDA batch.

    This is a resource-hook smoke test rather than a model benchmark.  It
    constructs two identical small Graphormer alignment models, prepares
    their relations through the production Python relation backend, and then
    compares dense and activation-checkpointed molecular encodings.  A
    concrete ``cuda:N`` is required so the target device's dropout RNG is
    measured without reseeding another visible GPU.
    """

    device = _explicit_device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("Synthetic Graphormer replay requires an explicit cuda:N device")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Graphormer replay seed must be an integer")

    parent_config = {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 8,
            "dim_target": 8,
            "feedward_activation": "selu",
        },
        "mol_encoder": {
            "emb_dim": 8,
            "n_layers": 1,
            "dropout_rate": 0.2,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.2, "tau": 0.2},
    }
    graphormer_config = {
        "hidden_dim": 8,
        "n_layers": 1,
        "n_heads": 2,
        "ffn_dim": 16,
        "dropout_rate": 0.2,
        "size_feature_dim": 4,
        "norm_type": "layernorm",
        "norm_eps": 1e-5,
        "max_distance": 4,
        "max_degree": 4,
        "max_hops": 2,
        "initialization_seed": 33042,
        "initialization_scheme": "graphormer_v1",
        "graph_policy": "rdkit_sanitized",
    }
    execution = GraphormerExecutionSettings.from_dict({
        "schema_version": "graphormer-execution-v1",
        "enabled": True,
        "chunking": "greedy_contiguous",
        "max_graphs": 2,
        "max_padded_pairs": 64,
        "activation_checkpoint": True,
        "use_reentrant": False,
        "preserve_rng_state": True,
        "device_anchor": "chunk_x",
        "graph_order": "input",
        "relation_slice": "packed_contiguous_v1",
        "over_budget": "fail",
    })
    relation_settings = GraphormerRelationSettings(
        max_distance=4,
        max_degree=4,
        max_hops=2,
        backend="python",
    )
    smiles = ("CC", "C", "CCC")
    graphs = [
        prepare_graph(smiles_to_graph(value, graph_policy="rdkit_sanitized"), settings=relation_settings)
        for value in smiles
    ]
    batch = Batch.from_data_list(graphs)

    # Construction is isolated from the caller's CPU RNG.  The replay itself
    # performs the per-device seed/reset immediately before each forward.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        reference_model = GraphormerAlignmentModel(
            parent_model_config=parent_config,
            graphormer_config=graphormer_config,
        )
        checkpoint_model = GraphormerAlignmentModel(
            parent_model_config=parent_config,
            graphormer_config=graphormer_config,
        )
        checkpoint_model.load_state_dict(copy.deepcopy(reference_model.state_dict()), strict=True)

    def loss_fn(output: torch.Tensor) -> torch.Tensor:
        return output.square().mean() + 0.1 * output[:, 0].mean()

    report = replay_graphormer_models(
        reference_model=reference_model,
        checkpoint_model=checkpoint_model,
        batch=batch,
        loss_fn=loss_fn,
        settings=execution,
        device=device,
        seed=seed,
        tolerances=tolerances,
        require_nonzero_dropout=True,
    )
    consumed = report["rng"]["forward_device_rng_consumed"]
    rng_passed = bool(consumed["reference"] and consumed["checkpoint"])
    synthetic_metadata = {
        "state": "complete" if rng_passed else "failed",
        "graph_smiles": list(smiles),
        "relation_backend": relation_settings.backend,
        "relation_settings": {
            "max_distance": relation_settings.max_distance,
            "max_degree": relation_settings.max_degree,
            "max_hops": relation_settings.max_hops,
        },
        "loss": "mean(output**2) + 0.1*mean(output[:, 0])",
        "target_device_rng_consumed_during_forward": consumed,
        "target_device_rng_check": rng_passed,
    }
    if not rng_passed:
        failed_report = dict(report)
        failed_report["state"] = "failed"
        failed_report["synthetic"] = synthetic_metadata
        failed_report["checks"] = dict(report["checks"])
        failed_report["checks"]["target_device_rng_consumed"] = False
        raise GraphormerCheckpointReplayError(failed_report)
    report["synthetic"] = synthetic_metadata
    return report


__all__ = [
    "GraphormerCheckpointReplayError",
    "ReplayTolerances",
    "replay_checkpoint_pair",
    "replay_graphormer_models",
    "run_synthetic_graphormer_replay",
]
