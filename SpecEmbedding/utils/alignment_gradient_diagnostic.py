"""Fixed-input, no-update gradient diagnostics for alignment training.

This module deliberately separates the diagnostic mathematics from the MassSpecGym
input reader.  The array/tensor helpers are useful for small CPU tests, while the
formal command-line entry point binds every prepared batch to the audited training
candidate source before it permits a model forward.  No helper in this module owns
an optimizer, calls ``backward`` or writes ``Parameter.grad``.

The formal protocol is the eight fixed A12 epoch-22 batches registered in the
gradient-alignment research memo.  A caller must pass the protocol values
explicitly; synthetic callers can use different values through the low-level
helpers, but their receipts are marked synthetic by the caller.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import random
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from SpecEmbedding.loss_align import ContrastiveAlignmentLoss
from SpecEmbedding.loss_candidates import candidate_alignment_loss

H2_SEED = 42
H2_EPOCH = 22
H2_BATCH_SIZE = 128
H2_NEGATIVE_COUNT = 16
H2_BATCH_STARTS = (0, 24576, 49152, 73728, 98304, 122880, 147456, 193920)
H2_TRAIN_QUERIES = 194119
H2_SOURCE_BATCH_ORDER = "A12 stage2 epoch-22 full-training MassBlockBatchSampler order"

SCHEMA_VERSION = 1
_SHA256_LENGTH = 64


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: str | Path) -> str:
    """Hash a file in bounded chunks without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_binding(path: str | Path) -> dict[str, Any]:
    """Return the stable path/size/SHA binding used in diagnostic receipts."""

    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return {"path": str(resolved), "bytes": stat.st_size, "sha256": sha256_file(resolved)}


def load_train_only_candidate_input(
    candidate_input_path: str | Path,
    data_path: str | Path,
    *,
    settings: Mapping[str, Any],
    expected_train_queries: int,
    expected_dataset_manifest_sha256: str,
    pool_cache_size: int,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Read the audited candidate receipt using train files only.

    ``load_training_candidates`` is intentionally not used here: its generic
    ``verify_dataset`` gate re-hashes validation/test payloads.  H2 only needs the
    already audited candidate provenance plus ``train.pkl``, ``candidates_mass.pkl``
    and ``invalid_graph_mass.jsonl``.  The same strict metadata validator and
    preparation/verification receipt fields are retained.
    """

    from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex, validate_training_candidate_metadata

    input_path = Path(candidate_input_path).expanduser().resolve()
    data_root = Path(data_path).expanduser().resolve()
    input_record = file_binding(input_path)
    receipt = json.loads(input_path.read_text(encoding="utf-8"))
    if receipt.get("settings") != dict(settings):
        raise ValueError("Candidate input configuration differs from the explicit formal candidate settings")
    provenance = receipt.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Candidate input lacks audited provenance")
    metadata_path = Path(provenance.get("path", "")).expanduser().resolve()
    preparation_path = metadata_path.parent / "receipt.json"
    verification_path = metadata_path.parent / "verification.json"
    metadata_record = file_binding(metadata_path)
    preparation_record = file_binding(preparation_path)
    verification_record = file_binding(verification_path)
    manifest_path = data_root / "dataset_manifest.json"
    manifest_record = file_binding(manifest_path)
    train_path = data_root / "train.pkl"
    candidate_path = data_root / "candidates_mass.pkl"
    rejection_path = data_root / "invalid_graph_mass.jsonl"
    train_record = file_binding(train_path)
    candidate_record = file_binding(candidate_path)
    rejection_record = file_binding(rejection_path)
    if manifest_record["sha256"] != expected_dataset_manifest_sha256:
        raise ValueError("Candidate data manifest differs from the explicit formal binding")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if preparation.get("state") != "complete" or verification.get("state") != "verified":
        raise ValueError("Candidate metadata preparation or verification is incomplete")
    if (preparation.get("metadata_file") != metadata_path.name
            or preparation.get("metadata_bytes") != metadata_record["bytes"]
            or preparation.get("metadata_sha256") != metadata_record["sha256"]
            or verification.get("metadata_sha256") != metadata_record["sha256"]
            or verification.get("receipt_sha256") != preparation_record["sha256"]):
        raise ValueError("Candidate metadata receipts do not bind the metadata and preparation bytes")
    outputs = manifest.get("outputs", {})
    for name, path, record in (
        ("train.pkl", train_path, train_record),
        ("candidates_mass.pkl", candidate_path, candidate_record),
    ):
        if outputs.get(name, {}).get("sha256") != record["sha256"]:
            raise ValueError(f"Train-only candidate source changed or is not in the audited manifest: {name}")
    expected_rejection = manifest.get("candidate_audits", {}).get("mass", {}).get("graph_rejections", {})
    if expected_rejection.get("file") != rejection_path.name or expected_rejection.get("sha256") != rejection_record["sha256"]:
        raise ValueError("Train graph rejection source is not bound by the audited manifest")
    with train_path.open("rb") as handle:
        raw = pickle.load(handle)
    with candidate_path.open("rb") as handle:
        source_candidates = pickle.load(handle)
    rejections: dict[str, Any] = {}
    for line in rejection_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        rejections[record["target"]] = record["rejected"]
    metadata = pickle.loads(metadata_path.read_bytes())
    observed = validate_training_candidate_metadata(metadata, raw, source_candidates, rejections, expected_train_queries)
    if verification.get("raw_queries_compared") != observed["queries"]:
        raise ValueError("Candidate verification query count differs from the train source")
    if verification.get("target_rows_compared") != observed["target_rows"]:
        raise ValueError("Candidate verification target count differs from the train source")
    if verification.get("candidate_entries_compared") != observed["candidate_entries"]:
        raise ValueError("Candidate verification entry count differs from the train source")
    if verification.get("positive_mask_matches_identity_and_exact_source_target") is not True:
        raise ValueError("Candidate verification did not cover identity/positive labels")
    if verification.get("candidate_source_order_and_graph_exclusions_match") is not True:
        raise ValueError("Candidate verification did not cover source order/graph exclusions")
    if verification.get("heldout_labels_in_training_metadata") is not False:
        raise ValueError("Candidate metadata contains held-out labels")
    if metadata.get("source_data_manifest_sha256") != manifest_record["sha256"]:
        raise ValueError("Candidate metadata is bound to a different data manifest")
    if metadata.get("source_train_sha256") != outputs["train.pkl"]["sha256"]:
        raise ValueError("Candidate metadata train source SHA differs from manifest")
    if metadata.get("source_candidates_sha256") != outputs["candidates_mass.pkl"]["sha256"]:
        raise ValueError("Candidate metadata candidate source SHA differs from manifest")
    index_provenance = {
        "path": str(metadata_path), "sha256": metadata_record["sha256"],
        "receipt_sha256": preparation_record["sha256"], "verification_sha256": verification_record["sha256"],
        "dataset_manifest_sha256": manifest_record["sha256"], "observed": observed,
    }
    index = TrainingCandidateIndex(metadata, index_provenance, pool_cache_size=pool_cache_size)
    if dict(receipt.get("provenance", {})) != index.provenance:
        raise ValueError("Candidate input provenance differs from the train-only reconstructed index")
    if file_binding(input_path) != input_record or file_binding(metadata_path) != metadata_record:
        raise ValueError("Candidate input changed while being read")
    for path, before in (
        (manifest_path, manifest_record),
        (preparation_path, preparation_record),
        (verification_path, verification_record),
        (train_path, train_record),
        (candidate_path, candidate_record),
        (rejection_path, rejection_record),
    ):
        if file_binding(path) != before:
            raise ValueError(f"Candidate source changed while being read: {path}")
    bindings = {
        "candidate_input": input_record,
        "candidate_metadata": metadata_record,
        "candidate_preparation": preparation_record,
        "candidate_verification": verification_record,
        "dataset_manifest": manifest_record,
        "train_source": train_record,
        "candidate_source": candidate_record,
        "train_graph_rejections": rejection_record,
    }
    return index, receipt, {"bindings": bindings, "metadata": metadata, "observed": observed}


def _stable_file_binding(path: str | Path, before: Mapping[str, Any] | None = None) -> dict[str, Any]:
    result = file_binding(path)
    if before is not None and dict(before) != result:
        raise ValueError(f"Input changed while it was being read: {result['path']}")
    return result


def validate_formal_protocol(
    *,
    seed: int,
    epoch: int,
    batch_size: int,
    batch_starts: Sequence[int],
    negative_count: int,
    graph_augmentation: bool,
    spectrum_augmentation: bool,
    eval_mode: bool,
) -> dict[str, Any]:
    """Validate the registered H2 protocol without silently changing settings."""

    if (seed, epoch, batch_size, negative_count) != (
        H2_SEED,
        H2_EPOCH,
        H2_BATCH_SIZE,
        H2_NEGATIVE_COUNT,
    ):
        raise ValueError("Formal H2 diagnostic requires the registered seed/epoch/batch/negative protocol")
    if tuple(int(value) for value in batch_starts) != H2_BATCH_STARTS:
        raise ValueError("Formal H2 diagnostic requires the eight registered batch starts")
    if graph_augmentation or spectrum_augmentation or not eval_mode:
        raise ValueError("Formal H2 diagnostic requires eval mode with both augmentations disabled")
    return {
        "seed": H2_SEED,
        "source_epoch": H2_EPOCH,
        "batch_size": H2_BATCH_SIZE,
        "batch_starts": list(H2_BATCH_STARTS),
        "negative_count": H2_NEGATIVE_COUNT,
        "graph_augmentation": False,
        "spectrum_augmentation": False,
        "eval_mode": True,
        "source_batch_order": H2_SOURCE_BATCH_ORDER,
        "formal_training": False,
        "optimizer": None,
        "parameter_update": False,
    }


@dataclass(frozen=True)
class GradientBatch:
    """One prepared batch, with candidate metadata kept beside model inputs.

    ``negative_embeddings`` is a CPU/synthetic escape hatch for tests and for
    callers that have already encoded a fixed graph fixture.  Formal execution
    uses ``negative_graphs`` and encodes them through the current model.
    """

    spec_mz: Tensor
    spec_intensity: Tensor
    spec_mask: Tensor
    molecules: Any
    labels: Tensor | Sequence[Any]
    negative_ptr: Tensor
    raw_query_indices: Tensor | np.ndarray | Sequence[int]
    candidate_indices: Tensor | np.ndarray | Sequence[int]
    source_positions: Tensor | np.ndarray | Sequence[int]
    negative_identity_2d: tuple[str, ...] = ()
    positive_identity_2d: tuple[str, ...] = ()
    negative_graphs: Any | None = None
    negative_embeddings: Tensor | None = None
    adduct_ids: Tensor | None = None
    collision_energy: Tensor | None = None
    collision_energy_known: Tensor | None = None

    def validate(self) -> None:
        tensors = (self.spec_mz, self.spec_intensity, self.spec_mask)
        if any(not isinstance(value, Tensor) for value in tensors):
            raise ValueError("Diagnostic batch spectrum inputs must be tensors")
        if self.spec_mz.ndim != 2 or self.spec_intensity.shape != self.spec_mz.shape:
            raise ValueError("Diagnostic batch spectrum arrays must have matching [batch,length] shape")
        if self.spec_mask.shape != self.spec_mz.shape or self.spec_mask.dtype != torch.bool:
            raise ValueError("Diagnostic batch mask must be boolean and match spectrum shape")
        batch = self.spec_mz.shape[0]
        if (self.collision_energy is None) != (self.collision_energy_known is None):
            raise ValueError("Diagnostic collision-energy values and known mask must be supplied together")
        if self.collision_energy is not None:
            if (not isinstance(self.collision_energy, Tensor) or self.collision_energy.ndim != 1
                    or self.collision_energy.shape[0] != batch or not self.collision_energy.is_floating_point()):
                raise ValueError("Diagnostic collision-energy values must be a floating batch vector")
            if (not isinstance(self.collision_energy_known, Tensor) or self.collision_energy_known.ndim != 1
                    or self.collision_energy_known.shape[0] != batch
                    or self.collision_energy_known.dtype is not torch.bool):
                raise ValueError("Diagnostic collision-energy known mask must be a boolean batch vector")
        if torch.is_tensor(self.labels):
            if self.labels.ndim != 1 or self.labels.shape[0] != batch:
                raise ValueError("Diagnostic labels must have one entry per query")
        elif len(self.labels) != batch:
            raise ValueError("Diagnostic labels must have one entry per query")
        if not isinstance(self.negative_ptr, Tensor) or self.negative_ptr.dtype != torch.long:
            raise ValueError("Diagnostic negative_ptr must be a torch.long CSR pointer")
        if self.negative_ptr.ndim != 1 or self.negative_ptr.numel() != batch + 1:
            raise ValueError("Diagnostic negative_ptr must have batch+1 entries")
        if int(self.negative_ptr[0]) != 0 or torch.any(self.negative_ptr[1:] < self.negative_ptr[:-1]):
            raise ValueError("Diagnostic negative_ptr must be nondecreasing and start at zero")
        flat_count = int(self.negative_ptr[-1])
        for name, value in (("candidate_indices", self.candidate_indices), ("source_positions", self.source_positions)):
            array = np.asarray(value)
            if array.ndim != 1 or len(array) != flat_count:
                raise ValueError(f"Diagnostic {name} must contain one entry per negative graph")
            if array.dtype.kind not in "iu":
                raise ValueError(f"Diagnostic {name} must contain integer positions")
        if self.negative_identity_2d and len(self.negative_identity_2d) != flat_count:
            raise ValueError("Diagnostic negative identities must match the flattened candidate count")
        if self.positive_identity_2d and len(self.positive_identity_2d) != batch:
            raise ValueError("Diagnostic positive identities must match the batch")
        if self.negative_embeddings is not None:
            if (not isinstance(self.negative_embeddings, Tensor) or self.negative_embeddings.ndim != 2
                    or self.negative_embeddings.shape[0] != flat_count):
                raise ValueError("Diagnostic negative embeddings must match negative_ptr")

    @property
    def batch_size(self) -> int:
        return int(self.spec_mz.shape[0])

    @property
    def negative_count(self) -> int:
        return int(self.negative_ptr[-1])


def _positive_mask(labels: Tensor | Sequence[Any], batch: int, device: torch.device) -> Tensor:
    criterion = ContrastiveAlignmentLoss()
    return criterion._build_positive_mask(labels, batch, device)


def contrastive_loss_components(
    f_spec: Tensor,
    f_mol: Tensor,
    logit_scale: Tensor | float,
    labels: Tensor | Sequence[Any] | None = None,
) -> dict[str, Tensor]:
    """Return the exact two directions used by ``ContrastiveAlignmentLoss``.

    The implementation intentionally uses the production criterion's positive-mask
    and multi-positive routines.  This keeps ``(L_s2m + L_m2s)/2`` bit-for-bit on
    the same float32 path as the training loss.
    """

    if not isinstance(f_spec, Tensor) or not isinstance(f_mol, Tensor) or f_spec.ndim != 2 or f_mol.ndim != 2:
        raise ValueError("Alignment features must be two-dimensional tensors")
    if f_spec.shape != f_mol.shape or f_spec.shape[0] == 0:
        raise ValueError("Alignment feature shapes must match and be nonempty")
    criterion = ContrastiveAlignmentLoss()
    spec = F.normalize(f_spec, dim=-1)
    mol = F.normalize(f_mol, dim=-1)
    logits = torch.matmul(spec, mol.T) * torch.as_tensor(logit_scale, device=f_spec.device, dtype=f_spec.dtype)
    mask = _positive_mask(labels, f_spec.shape[0], f_spec.device)
    loss_s2m = criterion._multi_positive_loss(logits, mask)
    loss_m2s = criterion._multi_positive_loss(logits.T, mask.T)
    return {
        "L_s2m": loss_s2m,
        "L_m2s": loss_m2s,
        "L_IB": (loss_s2m + loss_m2s) / 2,
        "logits": logits,
        "positive_mask": mask,
    }


def _as_device(value: str | torch.device) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and device.index is None:
        raise ValueError("Formal gradient diagnostic requires an explicit cuda:N device")
    return device


def _move_graph(value: Any, device: torch.device) -> Any:
    return value.to(device) if hasattr(value, "to") else value


def _model_scale(model: torch.nn.Module) -> Tensor:
    if hasattr(model, "get_logit_scale"):
        scale = model.get_logit_scale()
    elif hasattr(model, "logit_scale"):
        scale = model.logit_scale.exp().clamp(max=100)
    else:
        raise ValueError("Alignment model has no registered logit scale")
    if not isinstance(scale, Tensor) or scale.ndim != 0 or not torch.isfinite(scale) or bool(scale <= 0):
        raise ValueError("Alignment model logit scale is not a finite positive scalar")
    return scale


def forward_diagnostic_batch(model: torch.nn.Module, batch: GradientBatch, device: str | torch.device) -> dict[str, Tensor]:
    """Encode one batch once for all loss components.

    Positive spectrum/molecule encodings and the candidate negative encodings are
    produced once.  All losses below consume these returned tensors; no component
    performs a second model forward.
    """

    batch.validate()
    target_device = _as_device(device)
    mz = batch.spec_mz.to(target_device)
    intensity = batch.spec_intensity.to(target_device)
    mask = batch.spec_mask.to(target_device)
    adduct_ids = None if batch.adduct_ids is None else batch.adduct_ids.to(target_device)
    collision_energy = (None if batch.collision_energy is None
                        else batch.collision_energy.to(target_device))
    collision_energy_known = (None if batch.collision_energy_known is None
                              else batch.collision_energy_known.to(target_device))
    if hasattr(model, "encode_spec") and hasattr(model, "encode_mol"):
        kwargs = {} if adduct_ids is None else {"adduct_ids": adduct_ids}
        if collision_energy is not None:
            kwargs.update(collision_energy=collision_energy, collision_energy_known=collision_energy_known)
        f_spec = model.encode_spec(mz, intensity, mask, **kwargs)
        f_mol = model.encode_mol(_move_graph(batch.molecules, target_device))
        if batch.negative_embeddings is not None:
            f_negative = batch.negative_embeddings.to(target_device)
        elif batch.negative_graphs is not None:
            f_negative = model.encode_mol(_move_graph(batch.negative_graphs, target_device))
        else:
            f_negative = f_mol.new_empty((0, f_mol.shape[1]))
    else:
        kwargs = {} if adduct_ids is None else {"adduct_ids": adduct_ids}
        if collision_energy is not None:
            kwargs.update(collision_energy=collision_energy, collision_energy_known=collision_energy_known)
        result = model(mz, intensity, mask, _move_graph(batch.molecules, target_device), **kwargs)
        if not isinstance(result, (tuple, list)) or len(result) != 3:
            raise ValueError("Diagnostic model forward must return (spectrum, molecule, scale)")
        f_spec, f_mol, scale = result
        if batch.negative_embeddings is not None:
            f_negative = batch.negative_embeddings.to(target_device)
        elif batch.negative_graphs is not None and hasattr(model, "encode_mol"):
            f_negative = model.encode_mol(_move_graph(batch.negative_graphs, target_device))
        else:
            f_negative = f_mol.new_empty((0, f_mol.shape[1]))
        return {"f_spec": f_spec, "f_mol": f_mol, "f_negative": f_negative, "scale": scale}
    return {"f_spec": f_spec, "f_mol": f_mol, "f_negative": f_negative, "scale": _model_scale(model)}


def _parameter_groups(model: torch.nn.Module) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        "all_trainable": [],
        "spec_encoder": [],
        "spec_proj": [],
        "mol_encoder": [],
        "mol_proj": [],
        "logit_scale": [],
        "other_trainable": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        groups["all_trainable"].append((name, parameter))
        if name == "logit_scale" or name.startswith("logit_scale."):
            groups["logit_scale"].append((name, parameter))
        elif name.startswith("spec_encoder."):
            groups["spec_encoder"].append((name, parameter))
        elif name.startswith("spec_proj."):
            groups["spec_proj"].append((name, parameter))
        elif name.startswith("mol_encoder."):
            groups["mol_encoder"].append((name, parameter))
        elif name.startswith("mol_proj."):
            groups["mol_proj"].append((name, parameter))
        else:
            groups["other_trainable"].append((name, parameter))
    if not groups["all_trainable"]:
        raise ValueError("Diagnostic model has no trainable parameters")
    return groups


def _grad_tuple(
    loss: Tensor,
    parameters: Sequence[tuple[str, torch.nn.Parameter]],
    *,
    retain_graph: bool,
) -> tuple[dict[str, Tensor | None], list[str]]:
    values = torch.autograd.grad(
        loss,
        [parameter for _, parameter in parameters],
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    return {name: value.detach() if value is not None else None for (name, _), value in zip(parameters, values)}, [
        name for (name, _), value in zip(parameters, values) if value is None
    ]


def _flatten(
    values: Mapping[str, Tensor | None],
    parameters: Sequence[tuple[str, torch.nn.Parameter]],
) -> tuple[Tensor, list[str]]:
    chunks: list[Tensor] = []
    missing: list[str] = []
    for name, parameter in parameters:
        value = values.get(name)
        if value is None:
            missing.append(name)
            value = torch.zeros_like(parameter)
        chunks.append(value.reshape(-1))
    return torch.cat(chunks), missing


def _stats(vector: Tensor, *, parameter_count: int, missing: Sequence[str]) -> dict[str, Any]:
    value = vector.detach().to(dtype=torch.float64)
    norm = float(torch.linalg.vector_norm(value).item())
    return {
        "parameter_count": int(parameter_count),
        "missing_grad_parameters": list(missing),
        "nonzero_grad_values": int(torch.count_nonzero(value).item()),
        "norm": norm,
        "rms": norm / math.sqrt(parameter_count) if parameter_count else 0.0,
    }


def _cosine(left: Tensor, right: Tensor) -> float | None:
    a = left.detach().to(torch.float64).reshape(-1)
    b = right.detach().to(torch.float64).reshape(-1)
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if float(na) == 0.0 or float(nb) == 0.0:
        return None
    return float(torch.dot(a, b).div(na * nb).item())


def _quantiles(value: Tensor) -> dict[str, float | None]:
    finite = value.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
    finite = finite[torch.isfinite(finite)]
    if finite.numel() == 0:
        return {"min": None, "p25": None, "median": None, "p75": None, "max": None}
    points = torch.quantile(finite, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64, device="cpu"))
    return {key: float(item) for key, item in zip(("min", "p25", "median", "p75", "max"), points)}


def _candidate_score_parts(
    features: Mapping[str, Tensor],
    batch: GradientBatch,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return positive/negative scores, losses, and a CSR candidate-logit view.

    Keeping these streams separate is useful for the registered diagnosis: a
    single mixed score quantile cannot show whether candidate supervision is
    changing the positive or the natural-negative side of the objective.
    """

    spec = F.normalize(features["f_spec"], dim=-1)
    positive = F.normalize(features["f_mol"], dim=-1)
    negative = F.normalize(features["f_negative"], dim=-1)
    scale = features["scale"]
    positive_chunks: list[Tensor] = []
    negative_chunks: list[Tensor] = []
    query_losses: list[Tensor] = []
    candidate_chunks: list[Tensor] = []
    candidate_ptr = [0]
    for row in range(batch.batch_size):
        start, end = int(batch.negative_ptr[row]), int(batch.negative_ptr[row + 1])
        positive_score = (spec[row] * positive[row]).sum() * scale
        negative_scores = (negative[start:end] * spec[row]).sum(dim=-1) * scale
        positive_chunks.append(positive_score.reshape(1))
        negative_chunks.append(negative_scores)
        logits = torch.cat((positive_score.reshape(1), negative_scores))
        candidate_chunks.append(logits)
        candidate_ptr.append(candidate_ptr[-1] + int(logits.numel()))
        query_losses.append(-F.log_softmax(logits, dim=0)[0])
    if not positive_chunks:
        empty = spec.new_empty((0,))
        return empty, empty, empty, empty, torch.zeros(1, dtype=torch.long, device=spec.device)
    return (
        torch.cat(positive_chunks),
        torch.cat(negative_chunks),
        torch.stack(query_losses),
        torch.cat(candidate_chunks),
        torch.tensor(candidate_ptr, dtype=torch.long, device=spec.device),
    )


def _identity_overlap(batch: GradientBatch) -> int | None:
    if not batch.positive_identity_2d or not batch.negative_identity_2d:
        return None
    positive = set(batch.positive_identity_2d)
    return sum(identity in positive for identity in batch.negative_identity_2d)


def _identity_overlap_unique(batch: GradientBatch) -> int | None:
    if not batch.positive_identity_2d or not batch.negative_identity_2d:
        return None
    return len(set(batch.positive_identity_2d) & set(batch.negative_identity_2d))


def compute_gradient_batch(
    model: torch.nn.Module,
    batch: GradientBatch,
    device: str | torch.device,
    *,
    candidate_loss_weight: float = 2.0,
    return_observations: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute all fixed-input loss/gradient summaries without updating ``model``."""

    if not isinstance(candidate_loss_weight, (int, float)) or not math.isfinite(candidate_loss_weight):
        raise ValueError("candidate_loss_weight must be finite")
    features = forward_diagnostic_batch(model, batch, device)
    components = contrastive_loss_components(features["f_spec"], features["f_mol"], features["scale"], batch.labels)
    candidate = candidate_alignment_loss(
        features["f_spec"], features["f_mol"], features["f_negative"], batch.negative_ptr.to(features["f_spec"].device),
        features["scale"],
    )
    losses = {"L_s2m": components["L_s2m"], "L_m2s": components["L_m2s"], "L_IB": components["L_IB"], "L_C": candidate}
    losses["weighted_L_C"] = candidate * candidate_loss_weight
    if any(not torch.isfinite(value) for value in losses.values()):
        raise ValueError("Non-finite diagnostic loss")
    parameters = _parameter_groups(model)
    all_parameters = parameters["all_trainable"]
    gradient_values: dict[str, dict[str, Tensor | None]] = {}
    for position, (name, loss) in enumerate((
        ("g_s2m", losses["L_s2m"]),
        ("g_m2s", losses["L_m2s"]),
        ("g_IB", losses["L_IB"]),
        ("g_C", losses["L_C"]),
    )):
        gradient_values[name], _ = _grad_tuple(
            loss, all_parameters, retain_graph=position < 3
        )
    vectors: dict[str, Tensor] = {}
    missing_vectors: dict[str, list[str]] = {}
    for name, values in gradient_values.items():
        vectors[name], missing_vectors[name] = _flatten(values, all_parameters)
        if not torch.isfinite(vectors[name]).all():
            raise ValueError(f"Non-finite gradient in {name}")
    vectors["g_A12"] = vectors["g_IB"] + (candidate_loss_weight * vectors["g_C"])
    if not torch.isfinite(vectors["g_A12"]).all():
        raise ValueError("Non-finite gradient in g_A12")
    missing_vectors["g_A12"] = sorted(set(missing_vectors["g_IB"]) & set(missing_vectors["g_C"]))

    group_summaries: dict[str, Any] = {}
    # Build each subgroup directly from its parameter list.  Do not materialize a
    # Python index for every scalar in a nine-million-parameter formal model.
    for group_name, members in parameters.items():
        names = {name for name, _ in members}
        group_summaries[group_name] = {}
        if not members:
            group_summaries[group_name] = {
                grad_name: {"parameter_count": 0, "missing_grad_parameters": [], "nonzero_grad_values": 0,
                            "norm": 0.0, "rms": 0.0}
                for grad_name in vectors
            }
            group_summaries[group_name]["cosines"] = {
                "g_IB_vs_g_C": None, "g_s2m_vs_g_C": None,
                "g_m2s_vs_g_C": None, "g_s2m_vs_g_m2s": None, "g_IB_vs_g_A12": None,
            }
            continue
        group_vectors: dict[str, Tensor] = {}
        group_missing: dict[str, list[str]] = {}
        for grad_name in ("g_s2m", "g_m2s", "g_IB", "g_C"):
            group_vectors[grad_name], group_missing[grad_name] = _flatten(gradient_values[grad_name], members)
        group_vectors["g_A12"] = group_vectors["g_IB"] + candidate_loss_weight * group_vectors["g_C"]
        group_missing["g_A12"] = sorted(set(group_missing["g_IB"]) & set(group_missing["g_C"]))
        parameter_count = sum(parameter.numel() for _, parameter in members)
        for grad_name, group_vector in group_vectors.items():
            group_summaries[group_name][grad_name] = _stats(
                group_vector, parameter_count=parameter_count,
                missing=[name for name in group_missing[grad_name] if name in names],
            )
        group_summaries[group_name]["cosines"] = {
            "g_IB_vs_g_C": _cosine(group_vectors["g_IB"], group_vectors["g_C"]),
            "g_s2m_vs_g_C": _cosine(group_vectors["g_s2m"], group_vectors["g_C"]),
            "g_m2s_vs_g_C": _cosine(group_vectors["g_m2s"], group_vectors["g_C"]),
            "g_s2m_vs_g_m2s": _cosine(group_vectors["g_s2m"], group_vectors["g_m2s"]),
            "g_IB_vs_g_A12": _cosine(group_vectors["g_IB"], group_vectors["g_A12"]),
        }
    # Keep a per-parameter (layer) view without constructing one Python index
    # per scalar.  A formal model can have millions of values but only a small
    # number of parameter tensors.
    layer_summaries: dict[str, Any] = {}
    for parameter_name, parameter in all_parameters:
        layer_vectors: dict[str, Tensor] = {}
        layer_missing: dict[str, list[str]] = {}
        for grad_name in ("g_s2m", "g_m2s", "g_IB", "g_C"):
            value = gradient_values[grad_name].get(parameter_name)
            if value is None:
                layer_vectors[grad_name] = torch.zeros_like(parameter)
                layer_missing[grad_name] = [parameter_name]
            else:
                layer_vectors[grad_name] = value
                layer_missing[grad_name] = []
        layer_vectors["g_A12"] = layer_vectors["g_IB"] + candidate_loss_weight * layer_vectors["g_C"]
        layer_missing["g_A12"] = sorted(set(layer_missing["g_IB"]) & set(layer_missing["g_C"]))
        layer_summaries[parameter_name] = {
            grad_name: _stats(
                vector,
                parameter_count=parameter.numel(),
                missing=layer_missing[grad_name],
            )
            for grad_name, vector in layer_vectors.items()
        }
        layer_summaries[parameter_name]["cosines"] = {
            "g_IB_vs_g_C": _cosine(layer_vectors["g_IB"], layer_vectors["g_C"]),
            "g_s2m_vs_g_C": _cosine(layer_vectors["g_s2m"], layer_vectors["g_C"]),
            "g_m2s_vs_g_C": _cosine(layer_vectors["g_m2s"], layer_vectors["g_C"]),
            "g_s2m_vs_g_m2s": _cosine(layer_vectors["g_s2m"], layer_vectors["g_m2s"]),
            "g_IB_vs_g_A12": _cosine(layer_vectors["g_IB"], layer_vectors["g_A12"]),
        }
    all_summary = {
        name: _stats(vector, parameter_count=sum(parameter.numel() for _, parameter in all_parameters),
                     missing=missing_vectors[name])
        for name, vector in vectors.items()
    }
    all_summary["parameter_names"] = [name for name, _ in all_parameters]
    logit_scale_gradients: dict[str, list[float]] = {}
    for grad_name, values in gradient_values.items():
        logit_scale_gradients[grad_name] = [
            float(values[name].detach().reshape(-1)[index].to(torch.float64).item())
            if values[name] is not None else 0.0
            for name, parameter in parameters["logit_scale"]
            for index in range(parameter.numel())
        ]
    logit_ib, _ = _flatten(gradient_values["g_IB"], parameters["logit_scale"])
    logit_c, _ = _flatten(gradient_values["g_C"], parameters["logit_scale"])
    logit_a12 = logit_ib + candidate_loss_weight * logit_c
    logit_scale_gradients["g_A12"] = [float(value.detach().to(torch.float64).item()) for value in logit_a12]
    cosines = {
        "g_IB_vs_g_C": _cosine(vectors["g_IB"], vectors["g_C"]),
        "g_s2m_vs_g_C": _cosine(vectors["g_s2m"], vectors["g_C"]),
        "g_m2s_vs_g_C": _cosine(vectors["g_m2s"], vectors["g_C"]),
        "g_s2m_vs_g_m2s": _cosine(vectors["g_s2m"], vectors["g_m2s"]),
        "g_IB_vs_g_A12": _cosine(vectors["g_IB"], vectors["g_A12"]),
    }
    positive_scores, negative_scores, query_losses, candidate_logits, candidate_ptr = _candidate_score_parts(
        features, batch
    )
    if (not torch.isfinite(positive_scores).all() or not torch.isfinite(negative_scores).all()
            or not torch.isfinite(query_losses).all() or not torch.isfinite(components["logits"]).all()):
        raise ValueError("Non-finite diagnostic score")
    ptr = batch.negative_ptr.detach().cpu().tolist()
    per_query_negative_counts = [int(ptr[index + 1] - ptr[index]) for index in range(batch.batch_size)]
    summary = {
        "raw_query_indices": np.asarray(batch.raw_query_indices, dtype=np.int64).tolist(),
        "batch_size": batch.batch_size,
        "negative_counts": per_query_negative_counts,
        "negative_identity_overlap_count": _identity_overlap(batch),
        "negative_identity_overlap_unique_count": _identity_overlap_unique(batch),
        "losses": {name: float(value.detach().to(torch.float64).item()) for name, value in losses.items()},
        "candidate_score_quantiles": {
            "positive": _quantiles(positive_scores),
            "negative": _quantiles(negative_scores),
            "combined": _quantiles(torch.cat((positive_scores, negative_scores))),
        },
        "candidate_query_loss_quantiles": _quantiles(query_losses),
        "in_batch_score_quantiles": _quantiles(components["logits"]),
        "gradient": {"all_trainable": all_summary, "groups": group_summaries, "layers": layer_summaries,
                     "cosines": cosines,
                     "candidate_loss_weight": float(candidate_loss_weight),
                     "logit_scale_signed_gradients": logit_scale_gradients},
        "positive_identity_count": len(set(batch.positive_identity_2d)) if batch.positive_identity_2d else None,
        "negative_identity_count": len(set(batch.negative_identity_2d)) if batch.negative_identity_2d else None,
        "finite": all(math.isfinite(float(value)) for value in losses.values()),
    }
    if not return_observations:
        return summary
    observations = {
        "raw_query_indices": np.asarray(batch.raw_query_indices, dtype=np.int64),
        "in_batch_logits": components["logits"].detach().to(device="cpu", dtype=torch.float32).numpy(),
        "positive_mask": components["positive_mask"].detach().to(device="cpu", dtype=torch.bool).numpy(),
        "candidate_logits": candidate_logits.detach().to(device="cpu", dtype=torch.float32).numpy(),
        "candidate_ptr": candidate_ptr.detach().to(device="cpu", dtype=torch.int64).numpy(),
    }
    return summary, observations


def model_state_digest(model: torch.nn.Module) -> str:
    """Digest tensor values and metadata without retaining a second model copy."""

    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _rng_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.random.get_rng_state()}
    # ``is_available`` can be true while CUDA is not initialized.  Calling
    # get_rng_state_all in that state initializes every visible device, which is
    # forbidden for CPU preparation/audits.
    initialized = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    result["cuda_initialized"] = initialized
    if initialized:
        result["cuda"] = torch.cuda.get_rng_state_all()
    return result


def _restore_rng(snapshot: Mapping[str, Any]) -> None:
    random.setstate(snapshot["python"])
    np.random.set_state(snapshot["numpy"])
    torch.random.set_rng_state(snapshot["torch"])
    if snapshot.get("cuda_initialized"):
        torch.cuda.set_rng_state_all(snapshot["cuda"])


def _rng_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    if left["python"] != right["python"] or left["torch"].equal(right["torch"]) is False:
        return False
    left_numpy, right_numpy = left["numpy"], right["numpy"]
    if left_numpy[0] != right_numpy[0] or not np.array_equal(left_numpy[1], right_numpy[1]) \
            or left_numpy[2:] != right_numpy[2:]:
        return False
    if bool(left.get("cuda_initialized")) != bool(right.get("cuda_initialized")):
        return False
    if left.get("cuda_initialized"):
        return len(left["cuda"]) == len(right["cuda"]) and all(
            lhs.equal(rhs) for lhs, rhs in zip(left["cuda"], right["cuda"], strict=True)
        )
    return True


@contextmanager
def preserve_diagnostic_state(model: torch.nn.Module, *, set_eval: bool = True):
    """Restore module flags and RNG, and reject any parameter/state mutation."""

    flags = {module: module.training for module in model.modules()}
    before_state = model_state_digest(model)
    rng = _rng_snapshot()
    before_grads = {name: None if parameter.grad is None else parameter.grad.detach().clone()
                    for name, parameter in model.named_parameters()}
    state = {"state_sha256_before": before_state, "rng_changed": False, "grad_changed": False}
    try:
        if set_eval:
            model.eval()
        yield state
    finally:
        after_state = model_state_digest(model)
        after_rng = _rng_snapshot()
        state["rng_changed"] = not _rng_equal(rng, after_rng)
        grad_changed = False
        for name, parameter in model.named_parameters():
            previous = before_grads[name]
            current = parameter.grad
            if previous is None:
                grad_changed |= current is not None
            else:
                grad_changed |= current is None or not torch.equal(current, previous)
        state["grad_changed"] = grad_changed
        for module, training in flags.items():
            module.training = training
        _restore_rng(rng)
        if after_state != before_state:
            raise RuntimeError("Gradient diagnostic changed model parameters or buffers")
        if state["rng_changed"] or state["grad_changed"]:
            # Restore the caller's state before failing, but do not report a
            # successful no-update diagnostic after an unexpected mutation.
            for name, parameter in model.named_parameters():
                previous = before_grads[name]
                parameter.grad = None if previous is None else previous
            changed = []
            if state["rng_changed"]:
                changed.append("RNG")
            if state["grad_changed"]:
                changed.append("Parameter.grad")
            raise RuntimeError("Gradient diagnostic changed " + " and ".join(changed))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def write_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Write a JSON receipt only to a fresh path, then return its binding."""

    resolved = Path(path).expanduser().resolve()
    if resolved.exists():
        raise FileExistsError(f"Diagnostic output already exists: {resolved}")
    data = json.dumps(_jsonable(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(resolved, flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except BaseException:
        try:
            resolved.unlink()
        except OSError:
            pass
        raise
    return file_binding(resolved)


def _require_integer_array(value: Any, name: str, *, ndim: int = 1) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer NumPy array with ndim={ndim}")
    return array


def _batch_metadata_from_index(candidate_index: Any, raw_indices: np.ndarray, *, seed: int, epoch: int,
                               negative_count: int, positive_molecule_indices: np.ndarray,
                               target_values: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], np.ndarray]:
    """Sample and return the exact candidate metadata for a fixed raw-query batch."""

    metadata = getattr(candidate_index, "metadata", None)
    if not isinstance(metadata, Mapping):
        raise ValueError("Fixed-input preparation requires a verified TrainingCandidateIndex")
    rows = np.asarray(metadata["query_target_rows"])
    if rows.ndim != 1:
        raise ValueError("Candidate query_target_rows is malformed")
    mol_smiles = metadata.get("mol_smiles")
    target_smiles = metadata.get("target_smiles")
    target_ids = metadata.get("target_identity_2d")
    mol_ids = metadata.get("mol_identity_2d")
    if not all(isinstance(value, Sequence) for value in (mol_smiles, target_smiles, target_ids, mol_ids)):
        raise ValueError("Candidate metadata lacks fixed molecule/identity inventories")
    positive_molecules: list[int] = []
    flat_molecules: list[int] = []
    flat_positions: list[int] = []
    flat_identities: list[str] = []
    ptr = [0]
    for raw in raw_indices.tolist():
        raw = int(raw)
        if raw < 0 or raw >= len(candidate_index):
            raise ValueError("Fixed query index is outside the verified candidate input")
        row = int(rows[raw])
        positive = int(positive_molecule_indices[len(positive_molecules)])
        if positive < 0 or positive >= len(mol_smiles):
            raise ValueError("Fixed positive molecule index is outside the candidate inventory")
        row_candidates = np.asarray(metadata["candidate_indices"][row])
        row_positive = np.asarray(metadata["positive_mask"][row], dtype=np.bool_)
        matches = [int(index) for index, is_positive in zip(row_candidates, row_positive, strict=True)
                   if is_positive and int(index) >= 0 and str(mol_smiles[int(index)]) == str(target_values[len(positive_molecules)])]
        if len(matches) != 1 or matches[0] != positive:
            raise ValueError("Fixed positive must be the unique exact-SMILES entry in audited positive_mask")
        target_identity = str(metadata["target_identity_2d"][row])
        if str(mol_ids[positive]) != target_identity:
            raise ValueError("Fixed positive molecule identity differs from audited target identity")
        positive_molecules.append(positive)
        sampled = candidate_index.sample(raw, negative_count=negative_count, seed=seed, epoch=epoch)
        molecule_indices = np.asarray(sampled.molecule_indices)
        source_positions = np.asarray(sampled.source_positions)
        if molecule_indices.dtype.kind not in "iu" or source_positions.dtype.kind not in "iu":
            raise ValueError("Candidate sampler returned non-integer positions")
        if len(molecule_indices) != len(source_positions) or len(molecule_indices) != len(sampled.identity_2d):
            raise ValueError("Candidate sampler returned inconsistent negative metadata")
        flat_molecules.extend(int(value) for value in molecule_indices)
        flat_positions.extend(int(value) for value in source_positions)
        flat_identities.extend(str(value) for value in sampled.identity_2d)
        ptr.append(len(flat_molecules))
    return (
        np.asarray(positive_molecules, dtype=np.int32),
        np.asarray(flat_molecules, dtype=np.int32),
        np.asarray(flat_positions, dtype=np.int32),
        tuple(flat_identities),
        np.asarray(ptr, dtype=np.int64),
    )


def prepare_fixed_batches(
    output_dir: str | Path,
    *,
    candidate_index: Any,
    query_order: np.ndarray,
    batch_loader: Any,
    bindings: Mapping[str, Any],
    protocol: Mapping[str, Any],
    expected_query_count: int = H2_TRAIN_QUERIES,
) -> dict[str, Any]:
    """Persist the eight fixed training batches without loading validation/test data.

    ``batch_loader`` is deliberately injected: it receives a raw-query index array
    and must return a mapping with ``mz``, ``intensity``, ``mask``, ``labels``, and
    ``positive_identity_2d`` arrays.  The formal CLI supplies a train-only
    MassSpecGym tokenizer; tests can use a tiny source fixture without pretending it
    is a formal input.  Candidate identities/positions are always regenerated from
    the verified index here rather than accepted from the loader.
    """

    protocol = dict(protocol)
    starts = tuple(int(value) for value in protocol.get("batch_starts", ()))
    batch_size = int(protocol.get("batch_size", 0))
    seed = int(protocol.get("seed", -1))
    epoch = int(protocol.get("source_epoch", -1))
    negative_count = int(protocol.get("negative_count", -1))
    if expected_query_count == H2_TRAIN_QUERIES:
        validate_formal_protocol(seed=seed, epoch=epoch, batch_size=batch_size, batch_starts=starts,
                                 negative_count=negative_count,
                                 graph_augmentation=bool(protocol.get("graph_augmentation")),
                                 spectrum_augmentation=bool(protocol.get("spectrum_augmentation")),
                                 eval_mode=bool(protocol.get("eval_mode")))
    if batch_size <= 0 or negative_count <= 0 or not starts:
        raise ValueError("Fixed batch protocol has invalid size or negative budget")
    order = _require_integer_array(query_order, "query_order")
    if order.shape[0] != expected_query_count or np.unique(order).size != expected_query_count:
        raise ValueError("Fixed query order must be a complete permutation of the train split")
    if order.min(initial=0) < 0 or order.max(initial=-1) >= expected_query_count:
        raise ValueError("Fixed query order contains an out-of-range raw query")
    candidate_raw_order = _require_integer_array(candidate_index.metadata.get("raw_query_indices"), "candidate raw order")
    if (candidate_raw_order.shape != (expected_query_count,)
            or not np.array_equal(candidate_raw_order.astype(np.int64, copy=False),
                                  np.arange(expected_query_count, dtype=np.int64))):
        raise ValueError("Verified candidate input does not bind the canonical raw train-query order")
    for start in starts:
        if start < 0 or start + batch_size > len(order):
            raise ValueError("Fixed batch start is outside the complete query order")

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Fixed-input output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as error:
        raise FileExistsError(f"Fixed-input output was claimed by another process: {output}") from error
    artifacts: list[dict[str, Any]] = []
    try:
        query_order_path = output / "query_order.npy"
        with query_order_path.open("xb") as handle:
            np.save(handle, order.astype("<i8", copy=False), allow_pickle=False)
        query_order_artifact = file_binding(query_order_path)
        for batch_number, start in enumerate(starts):
            raw_indices = order[start:start + batch_size].astype(np.int64, copy=True)
            loaded = batch_loader(raw_indices.copy())
            if not isinstance(loaded, Mapping):
                raise ValueError("Fixed train batch loader must return a mapping")
            required = ("mz", "intensity", "mask", "labels", "positive_identity_2d", "target_smiles",
                        "positive_molecule_indices")
            if any(name not in loaded for name in required):
                raise ValueError("Fixed train batch loader omitted a required spectrum binding")
            mz = np.asarray(loaded["mz"])
            intensity = np.asarray(loaded["intensity"])
            mask = np.asarray(loaded["mask"])
            labels = np.asarray(loaded["labels"])
            positive_ids = tuple(str(value) for value in loaded["positive_identity_2d"])
            target_smiles = tuple(str(value) for value in loaded["target_smiles"])
            positive_molecule_indices = _require_integer_array(loaded["positive_molecule_indices"],
                                                               "positive_molecule_indices")
            if (mz.ndim != 2 or intensity.shape != mz.shape or mask.shape != mz.shape or mask.dtype != np.bool_
                    or mz.shape[0] != batch_size or labels.ndim != 1 or labels.shape[0] != batch_size
                    or len(positive_ids) != batch_size or len(target_smiles) != batch_size
                    or positive_molecule_indices.shape[0] != batch_size):
                raise ValueError("Fixed train batch loader returned malformed spectrum arrays")
            if mz.dtype != np.float32 or intensity.dtype != np.float32:
                raise ValueError("Fixed train spectrum arrays must remain float32")
            positive, negative, positions, identities, ptr = _batch_metadata_from_index(
                candidate_index, raw_indices, seed=seed, epoch=epoch, negative_count=negative_count,
                positive_molecule_indices=positive_molecule_indices, target_values=target_smiles,
            )
            positive_ids_from_index = tuple(str(candidate_index.metadata["target_identity_2d"][
                int(candidate_index.metadata["query_target_rows"][raw])]) for raw in raw_indices)
            if positive_ids != positive_ids_from_index:
                raise ValueError("Train spectrum identity mapping differs from candidate input")
            path = output / f"batch_{batch_number:02d}.npz"
            np.savez(
                path,
                raw_query_indices=raw_indices,
                mz=mz,
                intensity=intensity,
                mask=mask,
                labels=labels.astype(str),
                positive_identity_2d=np.asarray(positive_ids, dtype=str),
                target_smiles=np.asarray(target_smiles, dtype=str),
                positive_molecule_indices=positive,
                negative_ptr=ptr,
                candidate_indices=negative,
                source_positions=positions,
                negative_identity_2d=np.asarray(identities, dtype=str),
            )
            artifacts.append(file_binding(path))
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "state": "complete_fixed_train_batches",
            "formal_training": False,
            "source_split": "train",
            "provenance": "No validation or test records were loaded by this preparation function",
            "protocol": _jsonable(protocol),
            "expected_query_count": int(expected_query_count),
            "query_order_sha256": hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest(),
            "query_order_artifact": query_order_artifact,
            "bindings": _jsonable(bindings),
            "artifacts": artifacts,
        }
        manifest_path = output / "manifest.json"
        manifest["manifest"] = write_json_exclusive(manifest_path, manifest)
        return manifest
    except BaseException as error:
        failure = {"schema_version": SCHEMA_VERSION, "state": "failed_fixed_train_preparation",
                   "error_type": type(error).__name__, "error": str(error), "protocol": _jsonable(protocol),
                   "artifacts": artifacts}
        try:
            write_json_exclusive(output / "failure.json", failure)
        except (FileExistsError, OSError):
            pass
        raise


def load_prepared_batches(path: str | Path, *, expected_manifest_sha256: str | None = None) -> tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    """Load a prepared fixed-input directory and verify every file binding."""

    root = Path(path).expanduser().resolve()
    manifest_path = root / "manifest.json"
    before = file_binding(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    after = _stable_file_binding(manifest_path, before)
    # The binding is returned in memory and in downstream receipts.  It is
    # deliberately not written back into manifest.json: doing so would make
    # the manifest SHA self-referential.
    manifest["manifest"] = after
    if expected_manifest_sha256 is not None and after["sha256"] != expected_manifest_sha256:
        raise ValueError("Prepared manifest SHA differs from the supplied binding")
    if manifest.get("state") != "complete_fixed_train_batches" or manifest.get("source_split") != "train":
        raise ValueError("Prepared input is not a complete train-only fixed batch artifact")
    query_order_artifact = manifest.get("query_order_artifact")
    if not isinstance(query_order_artifact, Mapping):
        raise ValueError("Prepared input lacks the complete source query-order artifact")
    order_path = Path(query_order_artifact["path"]).expanduser().resolve()
    if file_binding(order_path) != dict(query_order_artifact):
        raise ValueError("Prepared query order changed or is not bound by the manifest")
    with order_path.open("rb") as handle:
        query_order = np.load(handle, allow_pickle=False)
    if query_order.ndim != 1 or query_order.dtype.kind not in "iu":
        raise ValueError("Prepared query order is not a one-dimensional integer array")
    expected_query_count = int(manifest.get("expected_query_count", -1))
    if (query_order.shape[0] != expected_query_count
            or np.unique(query_order).size != expected_query_count
            or hashlib.sha256(query_order.astype("<i8", copy=False).tobytes()).hexdigest()
            != manifest.get("query_order_sha256")):
        raise ValueError("Prepared query order is incomplete or has the wrong SHA")
    if file_binding(order_path) != dict(query_order_artifact):
        raise ValueError("Prepared query order changed while being read")
    # This private in-memory value lets the formal entry validate fixed slices
    # without serializing 194119 integers into manifest.json.
    manifest["_loaded_query_order"] = query_order.astype(np.int64, copy=False)
    loaded: list[dict[str, np.ndarray]] = []
    for artifact in manifest.get("artifacts", []):
        if not isinstance(artifact, Mapping):
            raise ValueError("Prepared artifact binding is malformed")
        path_record = file_binding(artifact["path"])
        if dict(path_record) != dict(artifact):
            raise ValueError(f"Prepared batch changed: {artifact.get('path')}")
        with np.load(path_record["path"], allow_pickle=False) as arrays:
            required = ("raw_query_indices", "mz", "intensity", "mask", "labels", "positive_identity_2d",
                        "target_smiles", "positive_molecule_indices", "negative_ptr", "candidate_indices",
                        "source_positions", "negative_identity_2d")
            if any(name not in arrays for name in required):
                raise ValueError("Prepared batch omitted required fixed-input arrays")
            loaded.append({name: np.array(arrays[name], copy=True) for name in required})
        if file_binding(path_record["path"]) != path_record:
            raise ValueError(f"Prepared batch changed while being read: {path_record['path']}")
    return manifest, loaded


def validate_formal_prepared_batches(
    manifest: Mapping[str, Any],
    arrays: Sequence[Mapping[str, np.ndarray]],
    protocol: Mapping[str, Any],
) -> None:
    """Validate the registered eight source-order slices before model loading."""

    validate_formal_protocol(
        seed=int(protocol.get("seed", -1)),
        epoch=int(protocol.get("source_epoch", -1)),
        batch_size=int(protocol.get("batch_size", -1)),
        batch_starts=protocol.get("batch_starts", ()),
        negative_count=int(protocol.get("negative_count", -1)),
        graph_augmentation=bool(protocol.get("graph_augmentation", True)),
        spectrum_augmentation=bool(protocol.get("spectrum_augmentation", True)),
        eval_mode=bool(protocol.get("eval_mode", False)),
    )
    if int(manifest.get("expected_query_count", -1)) != H2_TRAIN_QUERIES:
        raise ValueError("Formal prepared input must bind all 194119 train queries")
    if len(arrays) != len(H2_BATCH_STARTS) or len(manifest.get("artifacts", ())) != len(H2_BATCH_STARTS):
        raise ValueError("Formal prepared input must contain exactly eight fixed batch artifacts")
    order = manifest.get("_loaded_query_order")
    if not isinstance(order, np.ndarray) or order.shape != (H2_TRAIN_QUERIES,) or order.dtype.kind not in "iu":
        raise ValueError("Formal prepared input lacks the complete integer query order")
    if np.unique(order).size != H2_TRAIN_QUERIES:
        raise ValueError("Formal prepared query order is not unique")
    seen: list[int] = []
    for index, (start, item) in enumerate(zip(H2_BATCH_STARTS, arrays, strict=True)):
        raw = np.asarray(item.get("raw_query_indices"))
        if raw.ndim != 1 or raw.dtype.kind not in "iu" or raw.shape[0] != H2_BATCH_SIZE:
            raise ValueError(f"Formal prepared batch {index} has an invalid raw query array")
        expected = order[start:start + H2_BATCH_SIZE].astype(np.int64, copy=False)
        if not np.array_equal(raw.astype(np.int64, copy=False), expected):
            raise ValueError(f"Formal prepared batch {index} is not the registered source-order slice")
        seen.extend(int(value) for value in raw)
    if len(seen) != len(set(seen)):
        raise ValueError("Formal prepared batch slices contain duplicate raw queries")
    if any(value < 0 or value >= H2_TRAIN_QUERIES for value in seen):
        raise ValueError("Formal prepared batch contains an out-of-range raw query")


def run_gradient_diagnostic(
    model: torch.nn.Module,
    batches: Sequence[GradientBatch],
    *,
    device: str | torch.device,
    protocol: Mapping[str, Any],
    candidate_loss_weight: float = 2.0,
    return_observations: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    """Run only the supplied fixed batches under the no-update state guard."""

    target_device = _as_device(device)
    required = ("seed", "source_epoch", "batch_size", "batch_starts", "negative_count",
                "graph_augmentation", "spectrum_augmentation", "eval_mode")
    if any(key not in protocol for key in required):
        raise ValueError("Diagnostic protocol is missing explicit fixed-input fields")
    if not batches:
        raise ValueError("Gradient diagnostic requires at least one fixed batch")
    rows: list[dict[str, Any]] = []
    observations: list[dict[str, np.ndarray]] = []
    started = time.perf_counter()
    with preserve_diagnostic_state(model, set_eval=True) as state:
        for batch in batches:
            if batch.batch_size != int(protocol["batch_size"]):
                raise ValueError("Prepared batch size differs from the bound protocol")
            if any(count > int(protocol["negative_count"]) for count in np.diff(np.asarray(batch.negative_ptr.cpu()))):
                raise ValueError("Prepared batch exceeds the bound negative budget")
            computed = compute_gradient_batch(
                model, batch, target_device, candidate_loss_weight=candidate_loss_weight,
                return_observations=return_observations,
            )
            if return_observations:
                row, raw = computed
                rows.append(row)
                observations.append(raw)
            else:
                rows.append(computed)
    result = {
        "schema_version": SCHEMA_VERSION,
        "state": "complete_h2_gradient_diagnostic",
        "formal_training": False,
        "device": str(target_device),
        "protocol": _jsonable(protocol),
        "state_sha256_before": state["state_sha256_before"],
        "state_sha256_after": model_state_digest(model),
        "rng_changed_during_diagnostic": bool(state["rng_changed"]),
        "parameter_grad_changed_during_diagnostic": bool(state["grad_changed"]),
        "batches": rows,
        "batch_count": len(rows),
        "wall_seconds": time.perf_counter() - started,
        "optimizer_called": False,
        "parameter_update": False,
        "parameter_grad_written": False,
    }
    if return_observations:
        return result, observations
    return result


__all__ = [
    "GradientBatch", "H2_BATCH_SIZE", "H2_BATCH_STARTS", "H2_EPOCH", "H2_NEGATIVE_COUNT", "H2_SEED",
    "H2_TRAIN_QUERIES", "SCHEMA_VERSION", "compute_gradient_batch", "contrastive_loss_components",
    "file_binding", "forward_diagnostic_batch", "load_prepared_batches", "load_train_only_candidate_input",
    "model_state_digest",
    "preserve_diagnostic_state",
    "run_gradient_diagnostic", "sha256_file", "validate_formal_prepared_batches",
    "validate_formal_protocol", "write_json_exclusive",
]
